use std::sync::Arc;

use anyhow::{anyhow, ensure, Result};

use super::{open_backend, SeamModel};
use crate::pipeline::{
    HostActivationRing, PipelinePlacement, PipelineScheduler, StageExecutor, StageSpec,
    VulkanStageRunner,
};
use crate::seam::{layer_scope::LayerScope, StageSession};

impl SeamModel {
    /// CLI one-shot frontend for the same persistent coordinator available to service integrations.
    pub fn generate_stage_pipeline(
        self: &Arc<Self>,
        devices: Vec<usize>,
        prompt: &str,
        max_new: usize,
    ) -> Result<String> {
        use crate::pipeline::{SessionId, SessionStatus};
        let tokens = self.encode(prompt)?;
        let required = tokens
            .len()
            .checked_add(max_new)
            .and_then(|n| n.checked_add(1))
            .ok_or_else(|| anyhow!("pipeline context size overflow"))?;
        let max_ctx = self
            .ecfg
            .device
            .ctx
            .map(|s| s.resolve(self.cfg.n_ctx_train as u64) as usize)
            .unwrap_or(required);
        ensure!(
            tokens.len() < max_ctx.saturating_sub(1),
            "prompt exceeds pipeline context {max_ctx}"
        );
        let max_new = max_new.min(max_ctx.saturating_sub(tokens.len() + 1));
        if max_new == 0 {
            return Ok(String::new());
        }
        let placement = self.plan_vulkan_pipeline(devices, max_ctx, 1)?;
        let chunk = crate::seam::ubatch_rows(&self.ecfg);
        let mut scheduler = self.vulkan_pipeline(placement, max_ctx, 1, chunk)?;
        let eos = if self.ecfg.sampling.ignore_eos {
            vec![]
        } else {
            let mut eos = self.cfg.eos_ids.clone();
            eos.push(self.cfg.eos);
            eos
        };
        scheduler.admit(SessionId(0), tokens, max_new, eos)?;
        scheduler.run_until_idle()?;
        if let Some(SessionStatus::Failed(error)) = scheduler.status(SessionId(0)) {
            return Err(anyhow!("pipeline generation: {error}"));
        }
        self.decode(
            scheduler
                .generated(SessionId(0))
                .ok_or_else(|| anyhow!("pipeline session missing"))?,
        )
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
        ensure!(
            spec.role() == crate::pipeline::StageRole::Only || self.cfg.n_embd_per_layer == 0,
            "this layer boundary also needs per-layer embedding inputs"
        );
        ensure!(
            spec.role() == crate::pipeline::StageRole::Only
                || self.cfg.n_layer_kv_from_start == self.cfg.n_layer,
            "stage execution does not yet transfer cross-layer shared KV"
        );
        ensure!(
            !self.ecfg.spec.mtp,
            "multi-GPU stages do not yet support MTP"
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
            None,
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
        mut opened: Option<(infr_vulkan::VulkanBackend, Arc<crate::seam::PlacementPins>)>,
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
        let placement = PipelinePlacement::new(placement.devices, &counts, self.cfg.n_layer)?;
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
        for (device, spec) in placement.devices.into_iter().zip(placement.stages) {
            let final_stage = spec.layers.end == self.cfg.n_layer;
            let initialized = opened.take();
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
            let mut runner = self.vulkan_pipeline_stage_with_slots(
                device,
                spec,
                max_ctx,
                max_sessions,
                backend,
            )?;
            if let Some(pins) = pins {
                runner.use_placement_pins(pins);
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
            measured_chunk = measured_chunk.min(runner.warmup()?);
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
