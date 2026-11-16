use std::sync::Arc;

use anyhow::{anyhow, ensure, Result};
use infr_core::WeightSource;

use super::{open_backend, SeamModel};
use crate::pipeline::{
    HostActivationRing, PipelinePlacement, PipelineScheduler, StageExecutor, StageSpec,
    VulkanStageRunner,
};
use crate::seam::{layer_scope::LayerScope, StageSession};

impl SeamModel {
    /// Load-time proof only: every routed bank in this stage was explicitly pinned.
    /// Automatic residency can be confirmed from the loaded backend after warmup.
    pub(crate) fn stage_experts_are_pinned(&self, layers: &std::ops::Range<usize>) -> Result<bool> {
        if self.cfg.moe.is_none() {
            return Ok(false);
        }
        let pinned = crate::seam::expert_placement::ResidentLayers::parse(
            &self.ecfg.paging.resident_layers,
            self.cfg.n_layer,
        )?;
        let mut found = false;
        for tensor in self.gguf.tensors() {
            if crate::seam::moe_role_of(&tensor.name).is_none() {
                continue;
            }
            if let Some(layer) =
                crate::seam::exps_layer(&tensor.name).filter(|l| layers.contains(l))
            {
                found = true;
                if !pinned.contains(layer) {
                    return Ok(false);
                }
            }
        }
        Ok(found)
    }

    /// CLI one-shot frontend for the same persistent coordinator available to service integrations.
    pub fn generate_stage_pipeline(
        self: &Arc<Self>,
        devices: Vec<usize>,
        prompt: &str,
        max_new: usize,
    ) -> Result<String> {
        let mut model = self.as_ref().clone();
        let mut config = (**self.engine_cfg()).clone();
        config.multi.pipeline = Some(devices);
        model.ecfg = Arc::new(config);
        let runtime = crate::pipeline::MoERuntime::open(model, 1, self.ecfg.device.ctx)?;
        let mut output = String::new();
        runtime.generate(
            prompt,
            max_new,
            &crate::sampling::RequestCtx::new(Default::default()),
            |piece| output.push_str(piece),
        )?;
        Ok(output)
    }

    /// Open a persistent resident layer stage with up to eight independent conversations.
    pub fn vulkan_pipeline_stage(
        self: &Arc<Self>,
        device: usize,
        spec: StageSpec,
        max_ctx: usize,
    ) -> Result<VulkanStageRunner> {
        self.vulkan_pipeline_stage_with_slots(device, spec, max_ctx, 8, None)
    }

    fn vulkan_pipeline_stage_with_slots(
        self: &Arc<Self>,
        device: usize,
        spec: StageSpec,
        max_ctx: usize,
        max_sessions: usize,
        opened: Option<infr_vulkan::VulkanBackend>,
    ) -> Result<VulkanStageRunner> {
        ensure!(
            max_ctx > 1 && max_ctx <= i32::MAX as usize && max_sessions > 0,
            "pipeline requires positive session capacity and a representable context"
        );
        ensure!(
            spec.total_layers == self.cfg.n_layer,
            "pipeline layer count differs from model"
        );
        let spec = StageSpec::new(spec.id.0, spec.layers, self.cfg.n_layer)?;
        ensure!(
            !self.cfg.diffusion_gemma,
            "diffusion generation uses a canvas instead of the autoregressive runtime"
        );
        ensure!(stage_inputs_are_local(&self.cfg, &spec.layers),
            "layer boundary requires per-layer embedding inputs or shared KV owned by another device");
        ensure!(
            !self.ecfg.spec.mtp,
            "multi-GPU stages do not yet support MTP"
        );
        ensure!(
            !self.ecfg.spec.lookup,
            "Lookup strategy has not yet been connected to staged execution"
        );
        ensure!(
            self.ecfg.multi.tensor_parallel.is_none() && self.ecfg.multi.expert_parallel.is_none(),
            "layer stages cannot be combined with tensor/expert parallel placement"
        );
        let backend = match opened {
            Some(backend) => backend,
            None => open_backend(Some(device), self.ecfg.clone())?,
        };
        tracing::info!(
            device,
            first_layer = spec.layers.start,
            end_layer = spec.layers.end,
            max_ctx,
            max_sessions,
            "opening multi-GPU stage with device-local weight placement and expert paging"
        );
        let batch_rows = if crate::seam::runner::stage_batch_supported(
            &backend, &self.gguf, &self.cfg, &self.ecfg,
        )? {
            8
        } else {
            1
        };
        Ok(VulkanStageRunner::new(
            self.clone(),
            backend,
            spec,
            max_ctx,
            max_sessions,
            batch_rows,
        ))
    }

    /// Manual layer pipeline. Stages share their weights across conversations, never across devices.
    pub fn vulkan_pipeline(
        self: &Arc<Self>,
        placement: PipelinePlacement,
        max_ctx: usize,
        max_sessions: usize,
        prefill_chunk: usize,
    ) -> Result<PipelineScheduler> {
        self.vulkan_pipeline_with_modules(
            placement,
            max_ctx,
            max_sessions,
            prefill_chunk,
            None,
            None,
        )
        .map(|(scheduler, _)| scheduler)
    }

    pub fn vulkan_pipeline_with_modules(
        self: &Arc<Self>,
        placement: PipelinePlacement,
        max_ctx: usize,
        max_sessions: usize,
        prefill_chunk: usize,
        embedding_device: Option<usize>,
        vision_device: Option<usize>,
    ) -> Result<(PipelineScheduler, crate::pipeline::PipelineModuleBackends)> {
        self.vulkan_pipeline_with_preopened(
            placement,
            max_ctx,
            max_sessions,
            prefill_chunk,
            embedding_device,
            vision_device,
            Vec::new(),
        )
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn vulkan_pipeline_with_preopened(
        self: &Arc<Self>,
        placement: PipelinePlacement,
        max_ctx: usize,
        max_sessions: usize,
        prefill_chunk: usize,
        embedding_device: Option<usize>,
        vision_device: Option<usize>,
        mut opened: Vec<(infr_vulkan::VulkanBackend, Arc<crate::seam::PlacementPins>)>,
    ) -> Result<(PipelineScheduler, crate::pipeline::PipelineModuleBackends)> {
        crate::pipeline::validate_stage_specs(&placement.stages, self.cfg.n_layer)?;
        ensure!(
            prefill_chunk > 0 && prefill_chunk <= crate::seam::ubatch_rows(&self.ecfg),
            "pipeline prefill chunk must fit the configured ubatch"
        );
        let counts = placement
            .stages
            .iter()
            .map(|s| s.layers.len())
            .collect::<Vec<_>>();
        let resident_layers = placement.resident_layers;
        let resident_rows = placement.resident_prefill_rows;
        let placement = PipelinePlacement::new(placement.devices, &counts, self.cfg.n_layer)?;
        ensure!(
            resident_rows.is_empty() || resident_rows.len() == placement.stages.len(),
            "automatic residency must have one Prefill hint per stage"
        );
        ensure!(
            resident_layers.iter().all(|&l| l < self.cfg.n_layer),
            "automatic residency contains an invalid layer"
        );
        let execution_model = if resident_layers.is_empty() {
            self.clone()
        } else {
            // Residency is a model-loader hint. Device/kernel/budget configuration is unchanged,
            // including an already opened primary; the existing binder consumes this exact mask.
            let mut model = self.as_ref().clone();
            let mut cfg = (**self.engine_cfg()).clone();
            let requested = crate::seam::expert_placement::ResidentLayers::parse(
                &cfg.paging.resident_layers,
                self.cfg.n_layer,
            )?;
            cfg.paging.resident_layers = (0..self.cfg.n_layer)
                .filter(|l| requested.contains(*l) || resident_layers.contains(l))
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
                .join(",");
            model.ecfg = Arc::new(cfg);
            Arc::new(model)
        };
        let slot_values = prefill_chunk
            .checked_mul(self.cfg.n_embd)
            .and_then(|n| {
                n.checked_mul(
                    1 + if self.cfg.qwen4exp || self.cfg.deepseek4 {
                        self.cfg.hc_mult
                    } else {
                        0
                    },
                )
            })
            .ok_or_else(|| anyhow!("pipeline activation size overflow"))?;
        let mut runners = Vec::<VulkanStageRunner>::new();
        let mut measured_chunk = prefill_chunk;
        let mut modules = crate::pipeline::PipelineModuleBackends::default();
        let multiple_devices = placement.devices.len() > 1;
        for (ordinal, (device, spec)) in placement
            .devices
            .into_iter()
            .zip(placement.stages)
            .enumerate()
        {
            let final_stage = spec.layers.end == self.cfg.n_layer;
            let initialized = opened
                .iter()
                .position(|(backend, _)| backend.device_index() == device)
                .map(|index| opened.remove(index));
            let (backend, pins) = match initialized {
                Some((backend, pins)) => {
                    ensure!(
                        backend.device_index() == device,
                        "preopened device differs from placement"
                    );
                    (Some(backend), Some(pins))
                }
                None => (None, None),
            };
            let mut runner = execution_model.vulkan_pipeline_stage_with_slots(
                device,
                spec,
                max_ctx,
                max_sessions,
                backend,
            )?;
            if let Some(pins) = pins {
                runner.use_placement_pins(pins);
            }
            if let Some(rows) = resident_rows.get(ordinal).copied().flatten() {
                ensure!(
                    rows > 0 && rows <= prefill_chunk,
                    "invalid automatic resident Prefill cap"
                );
                runner.cap_resident_prefill(rows);
            }
            ensure!(!multiple_devices || !runner.unified_memory(),
                "multi-GPU stage placement currently requires discrete GPUs; UMA needs one shared RAM allocator");
            if !final_stage {
                runner =
                    runner.with_outbound_host_ring(HostActivationRing::new(2, slot_values)?)?;
            }
            runners.push(runner);
        }
        for edge in 0..runners.len().saturating_sub(1) {
            let (prefix, suffix) = runners.split_at_mut(edge + 1);
            prefix[edge].connect(&mut suffix[0])?;
        }
        // Admit the bounded, persistent transport BEFORE expert caches consume the shared
        // process RAM target. Preparing it after warmup can reject even a tiny Decode ring
        // on an otherwise valid SSD-backed configuration. Each subsequent cache snapshot
        // includes these already-resident buffers, without changing the configured target.
        // Warmup publications are synthetic READY tickets: dropping their results retires
        // them safely, and no downstream worker needs to execute or acknowledge them.
        for runner in &mut runners {
            measured_chunk =
                measured_chunk.min(crate::with_profiling_suppressed(|| runner.warmup())?);
            let device = runner.device_index();
            if embedding_device == Some(device) {
                modules.embedding = Some(runner.module_backend(false)?);
            }
            if vision_device == Some(device) {
                modules.vision = Some(runner.module_backend(true)?);
            }
        }
        let actual_ctx = runners
            .iter()
            .map(VulkanStageRunner::max_ctx)
            .min()
            .unwrap_or(max_ctx);
        let executors = runners
            .into_iter()
            .map(|runner| Box::new(runner) as Box<dyn StageExecutor>)
            .collect();
        let mut scheduler =
            PipelineScheduler::with_limits(executors, 1, max_sessions, measured_chunk)?;
        scheduler.set_decode_batch_rows(self.ecfg.multi.pipeline_batch_rows)?;
        scheduler.set_context_limit(actual_ctx);
        Ok((scheduler, modules))
    }

    pub(crate) fn execute_vulkan_pipeline_stage(
        &self,
        backend: &infr_vulkan::VulkanBackend,
        spec: &StageSpec,
        runtime: &mut StageSession,
        history: &[u32],
        input: Option<crate::pipeline::ActivationFrame>,
        outbound: Option<&HostActivationRing>,
        max_ctx: usize,
        start: usize,
        rows: usize,
        decode: bool,
        sample: bool,
        peers: &mut [crate::seam::StagePeer],
        peer_outputs: &mut Vec<crate::pipeline::StagePayload>,
        mm: Option<&crate::seam::MropePlan>,
        transport: &crate::pipeline::DeviceStageTransport,
    ) -> Result<crate::pipeline::StagePayload> {
        let (binder, finish) = crate::seam::vulkan_moe_binder_scoped(
            backend,
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            runtime.state.is_none(),
            max_ctx,
            Some(LayerScope {
                layers: spec.layers.clone(),
                total_layers: self.cfg.n_layer,
            }),
        )?;
        crate::seam::runner::generate_dense_backend_stage(
            backend,
            &binder,
            finish.as_deref(),
            &self.gguf,
            &self.cfg,
            &self.ecfg,
            self.embd(),
            self.per_layer_embd.as_ref(),
            history,
            input,
            outbound,
            runtime,
            max_ctx,
            spec.layers.clone(),
            start,
            rows,
            decode,
            sample,
            peers,
            peer_outputs,
            mm,
            Some(crate::seam::runner::StageTransfer {
                backend,
                link: transport,
            }),
        )
    }
}

/// A partition may retain shared-KV layers when their producer stays on this same device.
/// No global architecture prohibition is needed for N=1 or for a valid shared tail.
pub(super) fn stage_inputs_are_local(c: &crate::Config, layers: &std::ops::Range<usize>) -> bool {
    (layers.start == 0 || c.n_embd_per_layer == 0)
        && layers
            .clone()
            .all(|layer| c.has_own_kv(layer) || layers.contains(&c.kv_src_layer(layer)))
}

#[cfg(test)]
mod boundary_tests {
    use super::*;
    #[test]
    fn shared_kv_tail_is_valid_only_with_its_producers_on_the_same_device() {
        let c = crate::Config {
            n_layer: 8,
            n_layer_kv_from_start: 6,
            ..Default::default()
        };
        assert!(stage_inputs_are_local(&c, &(0..8)));
        assert!(stage_inputs_are_local(&c, &(0..4)));
        assert!(stage_inputs_are_local(&c, &(4..8)));
        assert!(!stage_inputs_are_local(&c, &(6..8)));
    }
}
