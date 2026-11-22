//! Request-facing coordination. Device queues stay on stage workers; clients only exchange tokens.

use std::collections::{HashMap, VecDeque};
use std::sync::{mpsc, Arc};
use std::thread::JoinHandle;
use std::time::Duration;

use anyhow::{anyhow, ensure, Result};

use super::{PipelineEvent, PipelinePlacement, PipelineScheduler, SessionId};
use crate::sampling::{RequestCtx, RequestSampling};
use crate::{GenStats, SeamModel};

enum Command {
    Submit {
        id: SessionId,
        tokens: Vec<u32>,
        max_new: usize,
        sampling: Arc<RequestSampling>,
        multimodal: Option<Arc<crate::seam::MropePlan>>,
        checkpoints: [Option<usize>; crate::seam::TURN_CHECKPOINT_COUNT],
        prefill_only: bool,
        cache_lane: Option<usize>,
        host_selector: Option<Arc<dyn super::HostTokenSelector>>,
        synthetic: bool,
        replies: mpsc::Sender<Reply>,
    },
    Cancel(SessionId),
    Acknowledge {
        session: SessionId,
        generated: usize,
        keep_going: bool,
    },
    ClearSessions {
        benchmark: bool,
        reply: mpsc::Sender<Result<()>>,
    },
    DeviceControl {
        stage: usize,
        request: super::RuntimeDeviceControl,
        reply: mpsc::Sender<Result<super::RuntimeDeviceReply>>,
    },
    Shutdown,
}

struct CommandSender {
    tx: mpsc::SyncSender<Command>,
    wake: mpsc::SyncSender<()>,
}
impl CommandSender {
    fn send(&self, command: Command) -> Result<()> {
        self.tx
            .send(command)
            .map_err(|_| anyhow!("runtime command queue closed"))?;
        let _ = self.wake.try_send(());
        Ok(())
    }
    fn try_send(&self, command: Command) -> Result<()> {
        self.tx
            .try_send(command)
            .map_err(|_| anyhow!("runtime command queue unavailable"))?;
        let _ = self.wake.try_send(());
        Ok(())
    }
}

pub(super) enum Reply {
    Sample {
        logits: Vec<f32>,
        selected: mpsc::SyncSender<Result<Option<u32>>>,
    },
    Cached(usize),
    Prefill(usize, usize),
    Token(u32),
    Done(GenStats),
    Failed(String),
}

struct Client {
    replies: mpsc::Sender<Reply>,
}

fn decode_budget(prompt: usize, requested: usize, context: usize) -> Result<usize> {
    ensure!(
        prompt > 0 && prompt < context,
        "prompt exceeds multi-device context {context}"
    );
    // Match the ordinary multi-slot backend: an omitted/large reply limit uses the remaining
    // context rather than rejecting an otherwise valid API request.
    Ok(requested.min(context.saturating_sub(prompt + 1)))
}

fn runtime_devices(
    configured: Option<&[usize]>,
    selected: Option<usize>,
    default: impl FnOnce() -> Result<usize>,
) -> Result<Vec<usize>> {
    if let Some(devices) = configured {
        ensure!(!devices.is_empty(), "runtime requires at least one device");
        ensure!(
            selected.is_none_or(|index| devices[0] == index),
            "preopened/selected device differs from the first configured runtime device"
        );
        Ok(devices.to_vec())
    } else {
        Ok(vec![match selected {
            Some(index) => index,
            None => default()?,
        }])
    }
}

/// A persistent multi-device service. At most eight active KV slots; excess requests queue without
/// allocating KV or uploading model weights again. One coordinator owns admission/cancellation.
pub struct MoERuntime {
    model: Arc<SeamModel>,
    tx: CommandSender,
    worker: Option<JoinHandle<()>>,
    next_id: std::sync::atomic::AtomicU64,
    max_ctx: usize,
    slots: usize,
    devices: usize,
    prefill_rows: usize,
}

impl MoERuntime {
    /// Start an already prepared fixed-placement executor pipeline. Device discovery,
    /// capability qualification and allocation belong to its backend-specific factories;
    /// admission, batching, delivery ACK and cancellation use the existing coordinator.
    pub fn from_prepared_scheduler(
        model: Arc<SeamModel>,
        scheduler: PipelineScheduler,
        slots: usize,
        max_ctx: usize,
    ) -> Result<Self> {
        ensure!((1..=8).contains(&slots), "runtime supports 1..=8 slots");
        ensure!(max_ctx > 1, "runtime context must exceed one token");
        Self::start(
            model,
            scheduler,
            super::PipelineModuleBackends::default(),
            slots,
            max_ctx,
        )
        .map(|(runtime, _)| runtime)
    }
    /// Canonical construction: omitted and explicit one-device lists both produce one
    /// worker owning 0..n_layer. N controls partition/edges, never the session scheduler.
    pub fn open(
        model: SeamModel,
        slots: usize,
        want_ctx: Option<infr_core::SizeSpec>,
    ) -> Result<Self> {
        Self::open_with_modules(Arc::new(model), slots, want_ctx, None, None)
            .map(|(runtime, _)| runtime)
    }

    pub fn open_with_modules(
        model: Arc<SeamModel>,
        slots: usize,
        want_ctx: Option<infr_core::SizeSpec>,
        embedding_device: Option<usize>,
        vision_device: Option<usize>,
    ) -> Result<(Self, super::PipelineModuleBackends)> {
        Self::open_selected(
            model,
            slots,
            want_ctx,
            embedding_device,
            vision_device,
            None,
            None,
        )
    }

    pub fn open_on(
        model: SeamModel,
        device: Option<usize>,
        slots: usize,
        want_ctx: Option<infr_core::SizeSpec>,
    ) -> Result<Self> {
        Self::open_selected(Arc::new(model), slots, want_ctx, None, None, device, None)
            .map(|(runtime, _)| runtime)
    }

    pub fn open_with_backend(
        model: SeamModel,
        slots: usize,
        want_ctx: Option<infr_core::SizeSpec>,
        backend: infr_vulkan::VulkanBackend,
    ) -> Result<Self> {
        Self::open_selected(
            Arc::new(model),
            slots,
            want_ctx,
            None,
            None,
            None,
            Some(backend),
        )
        .map(|(runtime, _)| runtime)
    }

    #[allow(clippy::too_many_arguments)]
    pub(crate) fn open_selected(
        model: Arc<SeamModel>,
        slots: usize,
        want_ctx: Option<infr_core::SizeSpec>,
        embedding_device: Option<usize>,
        vision_device: Option<usize>,
        device: Option<usize>,
        opened: Option<infr_vulkan::VulkanBackend>,
    ) -> Result<(Self, super::PipelineModuleBackends)> {
        use infr_core::backend::Backend;
        ensure!(
            (1..=8).contains(&slots),
            "runtime supports 1..=8 active sessions"
        );
        let ec = model.engine_cfg();
        let selected = opened
            .as_ref()
            .map(|backend| backend.device_index())
            .or(device);
        let devices = runtime_devices(ec.multi.pipeline.as_deref(), selected, || {
            infr_vulkan::VulkanBackend::enumerate_devices(ec)?
                .into_iter()
                .find(|device| device.is_default_pick)
                .map(|device| device.index)
                .ok_or_else(|| anyhow!("no selected Vulkan device"))
        })?;
        // Device count changes a partition, never the context-fitting algorithm or
        // backend preparation path. Keep opened instances/pins through final loading.
        let counts = ec.multi.pipeline_layers.trim();
        let provisional = if counts.is_empty()
            || counts.eq_ignore_ascii_case("auto")
            || counts.starts_with("auto-resident:")
        {
            PipelinePlacement::balanced(devices.clone(), model.config().n_layer)?
        } else {
            PipelinePlacement::from_counts_text(devices.clone(), counts, model.config().n_layer)?
        };
        let mut primary = opened;
        let mut opened = Vec::with_capacity(devices.len());
        let mut max_ctx = model.config().n_ctx_train;
        for (&index, spec) in devices.iter().zip(&provisional.stages) {
            let initialized = if primary.as_ref().is_some_and(|b| b.device_index() == index) {
                primary.take()
            } else {
                None
            };
            let backend = match initialized {
                Some(backend) => {
                    ensure!(
                        backend.device_index() == index,
                        "preopened device differs from runtime order"
                    );
                    backend
                }
                None => infr_vulkan::VulkanBackend::new_on_with(index, ec.clone())
                    .map_err(|error| anyhow!("open runtime device: {error}"))?,
            };
            let caps = backend.capabilities();
            let pins = Arc::new(crate::seam::PlacementPins::for_device_slots(
                slots,
                infr_vulkan::DeviceClass {
                    integrated: caps.integrated,
                    compute_units: caps.compute_units,
                },
            ));
            let _scope = crate::seam::PlacementScope::enter(pins.clone());
            let layers = crate::seam::layer_scope::LayerScope {
                layers: spec.layers.clone(),
                total_layers: spec.total_layers,
            };
            let context = model.vulkan_stage_ctx(&backend, slots, want_ctx, Some(&layers))?;
            // Explicit token counts retain the existing verbatim semantics, even above
            // the training window. Automatic/percentage values choose a shared fit.
            max_ctx = if opened.is_empty() {
                context
            } else {
                max_ctx.min(context)
            };
            opened.push((backend, pins));
        }
        ensure!(
            primary.is_none(),
            "preopened device is not part of the configured runtime"
        );
        let mut placement_probes = HashMap::new();
        let mut placement = model.plan_vulkan_pipeline_with_backends(
            devices.clone(),
            max_ctx,
            slots,
            &opened,
            &mut placement_probes,
        )?;
        // Automatic placement can change the provisional spans. Refit the selected
        // spans with the same function before any weights/state are allocated.
        if placement.stages != provisional.stages {
            let placed_context = max_ctx;
            for ((backend, pins), spec) in opened.iter().zip(&placement.stages) {
                let _scope = crate::seam::PlacementScope::enter(pins.clone());
                let layers = crate::seam::layer_scope::LayerScope {
                    layers: spec.layers.clone(),
                    total_layers: spec.total_layers,
                };
                max_ctx =
                    max_ctx.min(model.vulkan_stage_ctx(backend, slots, want_ctx, Some(&layers))?);
            }
            if max_ctx != placed_context {
                placement = model.plan_vulkan_pipeline_with_backends(
                    devices,
                    max_ctx,
                    slots,
                    &opened,
                    &mut placement_probes,
                )?;
            }
        }
        let (scheduler, modules) = model.vulkan_pipeline_with_preopened(
            placement,
            max_ctx,
            slots,
            crate::seam::ubatch_rows(ec),
            embedding_device,
            vision_device,
            opened,
        )?;
        Self::start(model, scheduler, modules, slots, max_ctx)
    }

    pub fn new(
        model: Arc<SeamModel>,
        placement: PipelinePlacement,
        slots: usize,
        max_ctx: usize,
    ) -> Result<Self> {
        Self::with_modules(model, placement, slots, max_ctx, None, None).map(|(engine, _)| engine)
    }

    pub fn with_modules(
        model: Arc<SeamModel>,
        placement: PipelinePlacement,
        slots: usize,
        max_ctx: usize,
        embedding_device: Option<usize>,
        vision_device: Option<usize>,
    ) -> Result<(Self, super::PipelineModuleBackends)> {
        ensure!(
            (1..=8).contains(&slots),
            "multi-device service supports 1..=8 slots"
        );
        ensure!(max_ctx > 1, "multi-device context must exceed one token");
        let chunk = crate::seam::ubatch_rows(model.engine_cfg());
        let (scheduler, modules) = model.vulkan_pipeline_with_modules(
            placement,
            max_ctx,
            slots,
            chunk,
            embedding_device,
            vision_device,
        )?;
        Self::start(model, scheduler, modules, slots, max_ctx)
    }

    fn start(
        model: Arc<SeamModel>,
        mut scheduler: PipelineScheduler,
        modules: super::PipelineModuleBackends,
        slots: usize,
        max_ctx: usize,
    ) -> Result<(Self, super::PipelineModuleBackends)> {
        let max_ctx = scheduler.context_limit().unwrap_or(max_ctx);
        let devices = scheduler.n_devices();
        let prefill_rows = scheduler.prefill_rows();
        scheduler.require_delivery_ack();
        scheduler.profile_cohorts(model.engine_cfg().prof.cohorts);
        let (tx, rx) = mpsc::sync_channel(64);
        let tx = CommandSender {
            tx,
            wake: scheduler.wake_sender(),
        };
        let eos = if model.engine_cfg().sampling.ignore_eos {
            Vec::new()
        } else {
            let mut ids = model.config().eos_ids.clone();
            ids.push(model.config().eos);
            ids
        };
        let worker = std::thread::Builder::new()
            .name("infr-multidevice".into())
            .spawn(move || coordinate(scheduler, rx, slots, eos))?;
        Ok((
            Self {
                model,
                tx,
                worker: Some(worker),
                next_id: std::sync::atomic::AtomicU64::new(0),
                max_ctx,
                slots,
                devices,
                prefill_rows,
            },
            modules,
        ))
    }

    pub fn model(&self) -> &Arc<SeamModel> {
        &self.model
    }
    pub fn max_ctx(&self) -> usize {
        self.max_ctx
    }
    pub fn n_slots(&self) -> usize {
        self.slots
    }

    pub fn n_devices(&self) -> usize {
        self.devices
    }
    pub fn prefill_rows(&self) -> usize {
        self.prefill_rows
    }

    pub fn clear_benchmark_slots(&self) -> Result<()> {
        self.reset_sessions(true)
    }

    pub fn reset_sessions(&self, benchmark: bool) -> Result<()> {
        let (reply, result) = mpsc::channel();
        self.tx
            .send(Command::ClearSessions { benchmark, reply })
            .map_err(|_| anyhow!("runtime coordinator stopped"))?;
        result
            .recv()
            .map_err(|_| anyhow!("runtime reset response closed"))?
    }

    fn device_control(
        &self,
        stage: usize,
        request: super::RuntimeDeviceControl,
    ) -> Result<super::RuntimeDeviceReply> {
        let (reply, result) = mpsc::channel();
        self.tx
            .send(Command::DeviceControl {
                stage,
                request,
                reply,
            })
            .map_err(|_| anyhow!("runtime coordinator stopped"))?;
        result
            .recv()
            .map_err(|_| anyhow!("runtime device-control response closed"))?
    }

    pub fn device_snapshot(&self, stage: usize) -> Result<super::RuntimeDeviceSnapshot> {
        match self.device_control(stage, super::RuntimeDeviceControl::Snapshot)? {
            super::RuntimeDeviceReply::Snapshot(snapshot) => Ok(*snapshot),
            _ => Err(anyhow!("invalid device snapshot response")),
        }
    }

    pub fn benchmark_configuration(&self) -> Result<serde_json::Value> {
        let mut stages = (0..self.devices)
            .map(|stage| {
                self.device_snapshot(stage).map(|snapshot| {
                    let mut configuration = snapshot.configuration;
                    configuration["physical_vram_total_bytes"] = snapshot.vram.total.into();
                    configuration["physical_vram_available_bytes"] = snapshot.vram.available.into();
                    configuration["physical_vram_available_is_live"] = snapshot.vram.live.into();
                    configuration["unified_memory"] = snapshot.vram.uma.into();
                    configuration
                })
            })
            .collect::<Result<Vec<_>>>()?;
        let mut primary = stages[0].clone();
        if stages.len() > 1 {
            let budget = stages.iter().try_fold(0u64, |sum, config| {
                sum.checked_add(config["actual_vram_budget_bytes"].as_u64()?)
            });
            primary["actual_vram_budget_bytes"] = serde_json::json!(budget);
            primary["actual_vram_budget_scope"] = "sum_backend_allocation_ceilings".into();
            for key in ["kv_type_k", "kv_type_v", "kv_layout"] {
                if stages.iter().any(|config| config[key] != primary[key]) {
                    primary[key] = serde_json::Value::Null;
                    primary["kv_unknown_reason"] = "device_shard_layouts_differ".into();
                }
            }
        }
        primary["runtime_device_count"] = self.devices.into();
        primary["runtime_stages"] = serde_json::Value::Array(std::mem::take(&mut stages));
        Ok(primary)
    }

    pub fn fork_module_backend(
        &self,
        stage: usize,
        vision: bool,
    ) -> Result<infr_vulkan::VulkanBackend> {
        match self.device_control(
            stage,
            if vision {
                super::RuntimeDeviceControl::Vision
            } else {
                super::RuntimeDeviceControl::Embedding
            },
        )? {
            super::RuntimeDeviceReply::Module(backend) => Ok(*backend),
            _ => Err(anyhow!("invalid module backend response")),
        }
    }

    pub fn generate(
        &self,
        prompt: &str,
        max_new: usize,
        request: &RequestCtx,
        on_piece: impl FnMut(&str),
    ) -> Result<GenStats> {
        self.generate_turn_with_checkpoints(prompt, Default::default(), max_new, request, on_piece)
    }

    pub fn generate_turn_with_checkpoints(
        &self,
        prompt: &str,
        prefixes: crate::seam::TurnCheckpointPrefixes<'_>,
        max_new: usize,
        request: &RequestCtx,
        on_piece: impl FnMut(&str),
    ) -> Result<GenStats> {
        self.generate_turn_constrained(prompt, prefixes, max_new, None, request, on_piece)
    }

    pub fn generate_turn_constrained(
        &self,
        prompt: &str,
        prefixes: crate::seam::TurnCheckpointPrefixes<'_>,
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        request: &RequestCtx,
        on_piece: impl FnMut(&str),
    ) -> Result<GenStats> {
        let tokens = self.model.encode(prompt)?;
        let checkpoints = self
            .model
            .turn_checkpoints(&tokens, prefixes)?
            .map_or([None; crate::seam::TURN_CHECKPOINT_COUNT], |checkpoint| {
                checkpoint.boundaries()
            });
        self.generate_tokens(
            tokens,
            None,
            checkpoints,
            max_new,
            request,
            on_piece,
            true,
            false,
            None,
            constraint,
            false,
            None,
        )
        .map(|(_, stats)| stats)
    }

    pub fn generate_benchmark_turn(
        &self,
        prompt: &str,
        max_new: usize,
        request: &RequestCtx,
    ) -> Result<GenStats> {
        let tokens = self.model.encode(prompt)?;
        let checkpoints = self
            .model
            .turn_checkpoints(
                &tokens,
                crate::seam::TurnCheckpointPrefixes::benchmark_frontier(),
            )?
            .map_or([None; crate::seam::TURN_CHECKPOINT_COUNT], |checkpoint| {
                checkpoint.boundaries()
            });
        self.generate_tokens(
            tokens,
            None,
            checkpoints,
            max_new,
            request,
            |_| {},
            false,
            false,
            None,
            None,
            false,
            None,
        )
        .map(|(_, stats)| stats)
    }

    /// Token-level frontend uses exactly the same admission, cache, sampling and delivery
    /// acknowledgements as API/conversation, without paying for streaming text decoding.
    pub(crate) fn generate_ids_stream(
        &self,
        tokens: Vec<u32>,
        max_new: usize,
        request: &RequestCtx,
        mut on_id: impl FnMut(u32),
    ) -> Result<(Vec<u32>, GenStats)> {
        self.generate_tokens(
            tokens,
            None,
            [None; 2],
            max_new,
            request,
            |_| {},
            false,
            false,
            None,
            None,
            false,
            Some(&mut on_id),
        )
    }

    pub fn generate_ids(
        &self,
        tokens: Vec<u32>,
        max_new: usize,
        request: &RequestCtx,
    ) -> Result<(Vec<u32>, GenStats)> {
        let checkpoint = tokens.len().checked_sub(1).filter(|&position| position > 0);
        self.generate_ids_at_checkpoints(tokens, [None, checkpoint], max_new, request)
    }

    pub(crate) fn generate_ids_at_checkpoints(
        &self,
        tokens: Vec<u32>,
        checkpoints: [Option<usize>; 2],
        max_new: usize,
        request: &RequestCtx,
    ) -> Result<(Vec<u32>, GenStats)> {
        self.generate_tokens(
            tokens,
            None,
            checkpoints,
            max_new,
            request,
            |_| {},
            false,
            false,
            None,
            None,
            false,
            None,
        )
    }

    pub fn prefill_ids(&self, tokens: Vec<u32>, request: &RequestCtx) -> Result<GenStats> {
        let checkpoint = tokens.len().checked_sub(1).filter(|&position| position > 0);
        self.prefill_ids_with_lane(tokens, [checkpoint, None], None, request)
    }

    pub fn seed_benchmark_tokens(&self, mut tokens: Vec<u32>) -> Result<()> {
        tokens.push(0); // one deliberately unfed frontier; no sampling/forward is requested
        self.generate_tokens(
            tokens,
            None,
            [None; 2],
            0,
            &RequestCtx::new(Default::default()),
            |_| {},
            false,
            true,
            None,
            None,
            true,
            None,
        )
        .map(|_| ())
    }

    pub fn prepare_benchmark_slots(
        &self,
        prompts: &[String],
        progress: Option<&[infr_core::GenerationProgressCallback]>,
    ) -> Result<Vec<GenStats>> {
        self.prepare_benchmark_slots_with_abort(prompts, progress, None)
    }

    pub fn prepare_benchmark_slots_with_abort(
        &self,
        prompts: &[String],
        progress: Option<&[infr_core::GenerationProgressCallback]>,
        abort: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<Vec<GenStats>> {
        ensure!(
            !prompts.is_empty() && prompts.len() <= self.slots,
            "invalid benchmark prompt count"
        );
        ensure!(
            progress.is_none_or(|callbacks| callbacks.len() == prompts.len()),
            "invalid benchmark progress callbacks"
        );
        prompts
            .iter()
            .enumerate()
            .map(|(lane, prompt)| {
                let tokens = self.model.encode(prompt)?;
                let end = tokens.len().checked_sub(1).filter(|&position| position > 0);
                let mut request = RequestCtx::new(RequestSampling::default())
                    .with_progress(progress.and_then(|callbacks| callbacks.get(lane).cloned()));
                if let Some(abort) = &abort {
                    request = request.with_external_abort(abort.clone());
                }
                self.prefill_ids_with_lane(tokens, [None, end], Some(lane), &request)
            })
            .collect()
    }

    pub fn prepare_benchmark_shared_slots(
        &self,
        background: &str,
        prompts: &[String],
        progress: Option<&[infr_core::GenerationProgressCallback]>,
    ) -> Result<Vec<GenStats>> {
        self.prepare_benchmark_shared_slots_with_abort(background, prompts, progress, None)
    }

    pub fn prepare_benchmark_shared_slots_with_abort(
        &self,
        background: &str,
        prompts: &[String],
        progress: Option<&[infr_core::GenerationProgressCallback]>,
        abort: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<Vec<GenStats>> {
        ensure!(
            !prompts.is_empty() && prompts.len() <= self.slots,
            "invalid shared benchmark prompt count"
        );
        ensure!(
            progress.is_none_or(|callbacks| callbacks.len() == prompts.len()),
            "invalid benchmark progress callbacks"
        );
        let base = self.model.encode(background)?;
        ensure!(base.len() > 1, "benchmark background is empty");
        let boundary = base.len() - 1;
        let tokens = prompts
            .iter()
            .map(|prompt| self.model.encode(prompt))
            .collect::<Result<Vec<_>>>()?;
        ensure!(
            tokens
                .iter()
                .all(|prompt| prompt.starts_with(&base[..boundary])),
            "benchmark question changed the shared prefix"
        );
        let mut request = RequestCtx::new(RequestSampling::default())
            .with_progress(progress.and_then(|callbacks| callbacks.first().cloned()));
        if let Some(abort) = &abort {
            request = request.with_external_abort(abort.clone());
        }
        let base_stats = self.prefill_ids(base, &request)?;
        let mut results = Vec::with_capacity(prompts.len());
        for (lane, tokens) in tokens.into_iter().enumerate() {
            let end = tokens.len().checked_sub(1).filter(|&position| position > 0);
            let mut question = RequestCtx::new(RequestSampling::default());
            if let Some(abort) = &abort {
                question = question.with_external_abort(abort.clone());
            }
            let stats =
                self.prefill_ids_with_lane(tokens, [Some(boundary), end], Some(lane), &question)?;
            results.push(if lane == 0 { base_stats } else { stats });
        }
        Ok(results)
    }

    fn prefill_ids_with_lane(
        &self,
        tokens: Vec<u32>,
        checkpoints: [Option<usize>; 2],
        lane: Option<usize>,
        request: &RequestCtx,
    ) -> Result<GenStats> {
        self.generate_tokens(
            tokens,
            None,
            checkpoints,
            0,
            request,
            |_| {},
            false,
            true,
            lane,
            None,
            false,
            None,
        )
        .map(|(_, stats)| stats)
    }

    pub fn generate_multimodal(
        &self,
        prompt: &str,
        images: Vec<crate::parallel::MultimodalEmbedding>,
        max_new: usize,
        request: &RequestCtx,
        on_piece: impl FnMut(&str),
    ) -> Result<GenStats> {
        self.generate_multimodal_turn(prompt, None, images, max_new, request, on_piece)
    }

    pub fn generate_multimodal_turn(
        &self,
        prompt: &str,
        stable_prefix: Option<&str>,
        images: Vec<crate::parallel::MultimodalEmbedding>,
        max_new: usize,
        request: &RequestCtx,
        on_piece: impl FnMut(&str),
    ) -> Result<GenStats> {
        if images.is_empty() {
            return self.generate_turn_with_checkpoints(
                prompt,
                crate::seam::TurnCheckpointPrefixes::edit(stable_prefix),
                max_new,
                request,
                on_piece,
            );
        }
        let image_pad = self
            .model
            .tokenizer()
            .token_to_id(if self.model.config().deepseek41.is_some() {
                "<｜deepseek_image｜>"
            } else {
                "<|image_pad|>"
            })
            .ok_or_else(|| anyhow!("model tokenizer has no image marker"))?;
        let raw = self.model.encode(prompt)?;
        let checkpoints = self
            .model
            .turn_checkpoints(
                &raw,
                crate::seam::TurnCheckpointPrefixes::edit(stable_prefix),
            )?
            .map_or([None; 2], |checkpoint| checkpoint.boundaries());
        let expand = if self.model.config().deepseek41.is_some() {
            crate::parallel::expand_linear_embedding_prompt
        } else {
            crate::parallel::expand_multimodal_prompt
        };
        let (tokens, plan) = expand(&raw, image_pad, images, self.model.config().n_embd)?;
        let checkpoints = checkpoints.map(|boundary| {
            boundary.map(|boundary| {
                let mut extra = 0;
                for span in &plan.spans {
                    let raw_position = span.start - extra;
                    if raw_position >= boundary {
                        break;
                    }
                    extra += span.n_tokens - 1;
                }
                boundary + extra
            })
        });
        self.generate_tokens(
            tokens,
            Some(Arc::new(plan)),
            checkpoints,
            max_new,
            request,
            on_piece,
            true,
            false,
            None,
            None,
            false,
            None,
        )
        .map(|(_, stats)| stats)
    }

    #[allow(clippy::too_many_arguments)]
    fn generate_tokens(
        &self,
        tokens: Vec<u32>,
        multimodal: Option<Arc<crate::seam::MropePlan>>,
        checkpoints: [Option<usize>; crate::seam::TURN_CHECKPOINT_COUNT],
        max_new: usize,
        request: &RequestCtx,
        mut on_piece: impl FnMut(&str),
        stream_text: bool,
        prefill_only: bool,
        cache_lane: Option<usize>,
        constraint: Option<&mut crate::grammar::Constraint>,
        synthetic: bool,
        mut on_id: Option<&mut dyn FnMut(u32)>,
    ) -> Result<(Vec<u32>, GenStats)> {
        let max_new = decode_budget(tokens.len(), max_new, self.max_ctx)?;
        let n_prompt = tokens.len();
        if max_new == 0 && !prefill_only {
            return Ok((Vec::new(), GenStats::default()));
        }
        let id = self
            .next_id
            .fetch_update(
                std::sync::atomic::Ordering::Relaxed,
                std::sync::atomic::Ordering::Relaxed,
                |id| id.checked_add(1),
            )
            .map(SessionId)
            .map_err(|_| anyhow!("multi-device request ID exhausted"))?;
        let (replies, rx) = mpsc::channel();
        let mut grammar = constraint.map(|constraint| {
            super::host_sampling::ConstrainedSampling::new(
                constraint,
                request,
                &self.model.engine_cfg().sampling,
            )
        });
        let host_selector = grammar.as_ref().map(|_| {
            Arc::new(super::host_sampling::ChannelSelector(replies.clone()))
                as Arc<dyn super::HostTokenSelector>
        });
        self.tx
            .send(Command::Submit {
                id,
                tokens,
                max_new,
                sampling: Arc::new(request.sampling().clone()),
                multimodal,
                checkpoints,
                prefill_only,
                cache_lane,
                host_selector,
                synthetic,
                replies,
            })
            .map_err(|_| anyhow!("multi-device coordinator stopped"))?;
        struct CancelOnDrop<'a> {
            tx: &'a CommandSender,
            id: SessionId,
            done: bool,
        }
        impl Drop for CancelOnDrop<'_> {
            fn drop(&mut self) {
                if !self.done {
                    let _ = self.tx.try_send(Command::Cancel(self.id));
                }
            }
        }
        let mut cancellation = CancelOnDrop {
            tx: &self.tx,
            id,
            done: false,
        };
        let mut grammar_eos = self.model.config().eos_ids.clone();
        if !grammar_eos.contains(&self.model.config().eos) {
            grammar_eos.push(self.model.config().eos);
        }
        let mut ids = Vec::new();
        let mut emitted = String::new();
        let mut decode_pending = Vec::new();
        let mut decode_printed = 0;
        let mut cached_tokens = 0usize;
        let completed_stats;
        // Optional aggregate only. The default path performs no per-token clock reads.
        let mut frontend_profile = self.model.engine_cfg().prof.stages.then_some([0u64; 2]);
        loop {
            if crate::sampling::abort_requested(Some(request)) {
                let _ = self.tx.try_send(Command::Cancel(id));
            }
            match rx.recv_timeout(Duration::from_millis(50)) {
                Ok(Reply::Sample { logits, selected }) => {
                    let choice = grammar
                        .as_mut()
                        .ok_or_else(|| anyhow!("unexpected host sampling request"))
                        .and_then(|grammar| grammar.select(logits, &grammar_eos));
                    selected
                        .send(choice)
                        .map_err(|_| anyhow!("device sampling request was withdrawn"))?;
                }
                Ok(Reply::Cached(tokens)) => cached_tokens = tokens,
                Ok(Reply::Prefill(completed, total)) => {
                    request.report_progress(infr_core::GenerationProgress {
                        phase: infr_core::GenerationPhase::Prefill,
                        prompt_tokens: total as u64,
                        cached_prompt_tokens: cached_tokens as u64,
                        prefill_tokens: completed.saturating_sub(cached_tokens) as u64,
                        completion_tokens: 0,
                        context_tokens: completed as u64,
                        context_limit: self.max_ctx as u64,
                    })
                }
                Ok(Reply::Token(token)) => {
                    ids.push(token);
                    if let Some(callback) = on_id.as_mut() {
                        callback(token);
                    }
                    request.report_progress(infr_core::GenerationProgress {
                        phase: infr_core::GenerationPhase::Decode,
                        prompt_tokens: n_prompt as u64,
                        cached_prompt_tokens: cached_tokens as u64,
                        prefill_tokens: n_prompt.saturating_sub(cached_tokens) as u64,
                        completion_tokens: ids.len() as u64,
                        context_tokens: (n_prompt + ids.len()) as u64,
                        context_limit: self.max_ctx as u64,
                    });
                    let profile_start = frontend_profile
                        .as_ref()
                        .map(|_| infr_core::timeline::clock_ns());
                    let mut callback_ns = 0u64;
                    if stream_text {
                        crate::util::stream_token(
                            self.model.tokenizer(),
                            &mut decode_pending,
                            &mut decode_printed,
                            token,
                            &mut |piece| {
                                let start = profile_start.map(|_| infr_core::timeline::clock_ns());
                                on_piece(piece);
                                emitted.push_str(piece);
                                if let Some(start) = start {
                                    callback_ns +=
                                        infr_core::timeline::clock_ns().saturating_sub(start);
                                }
                            },
                        );
                    }
                    if let (Some(totals), Some(start)) = (&mut frontend_profile, profile_start) {
                        totals[0] += infr_core::timeline::clock_ns()
                            .saturating_sub(start)
                            .saturating_sub(callback_ns);
                        totals[1] += callback_ns;
                    }
                    self.tx
                        .send(Command::Acknowledge {
                            session: id,
                            generated: ids.len(),
                            keep_going: !crate::sampling::abort_requested(Some(request)),
                        })
                        .map_err(|_| {
                            anyhow!("runtime coordinator stopped before token acknowledgement")
                        })?;
                }
                Ok(Reply::Done(stats)) => {
                    completed_stats = stats;
                    cancellation.done = true;
                    let text = stream_text.then(|| self.model.decode(&ids)).transpose()?;
                    if let Some(suffix) = text.as_ref().and_then(|text| text.strip_prefix(&emitted))
                    {
                        if !suffix.is_empty() {
                            on_piece(suffix);
                        }
                    }
                    break;
                }
                Ok(Reply::Failed(message)) => {
                    cancellation.done = true;
                    return Err(anyhow!(message));
                }
                Err(mpsc::RecvTimeoutError::Timeout) => continue,
                Err(mpsc::RecvTimeoutError::Disconnected) => {
                    return Err(anyhow!("multi-device response channel closed"))
                }
            }
        }
        if let Some([decode_ns, callback_ns]) = frontend_profile {
            use std::io::Write;
            let json = serde_json::json!({"session":id.0,"tokens":ids.len(),"decode_ns":decode_ns,"callback_ns":callback_ns});
            let _ = writeln!(std::io::stderr().lock(), "[prof:pipeline_frontend] {json}");
        }
        Ok((ids, completed_stats))
    }
}

impl Drop for MoERuntime {
    fn drop(&mut self) {
        let _ = self.tx.send(Command::Shutdown);
        if let Some(worker) = self.worker.take() {
            let _ = worker.join();
        }
    }
}

fn coordinate(
    mut scheduler: PipelineScheduler,
    commands: mpsc::Receiver<Command>,
    slots: usize,
    eos: Vec<u32>,
) {
    let mut clients = HashMap::<SessionId, Client>::new();
    let mut pending = VecDeque::<Command>::new();
    let mut shutdown = false;
    loop {
        if clients.is_empty() && pending.is_empty() && !shutdown {
            match commands.recv_timeout(Duration::from_secs(1)) {
                Ok(command) => pending.push_back(command),
                Err(mpsc::RecvTimeoutError::Timeout) => {
                    if let Err(error) = scheduler.maintain_idle() {
                        tracing::warn!(%error, "idle runtime maintenance unavailable");
                    }
                    continue;
                }
                Err(mpsc::RecvTimeoutError::Disconnected) => shutdown = true,
            }
        }
        while let Ok(command) = commands.try_recv() {
            pending.push_back(command);
        }
        let mut deferred = VecDeque::new();
        while let Some(command) = pending.pop_front() {
            match command {
                Command::Shutdown => shutdown = true,
                Command::ClearSessions { benchmark, reply } => {
                    let _ = reply.send(scheduler.clear_sessions(benchmark));
                }
                Command::DeviceControl {
                    stage,
                    request,
                    reply,
                } => {
                    let result = scheduler
                        .device_control(stage, request)
                        .map(|mut response| {
                            if let super::RuntimeDeviceReply::Snapshot(snapshot) = &mut response {
                                snapshot.configuration["actual_ubatch"] =
                                    scheduler.prefill_rows().into();
                            }
                            response
                        });
                    let _ = reply.send(result);
                }
                Command::Cancel(id) => {
                    let _ = scheduler.cancel(id);
                    deferred.retain(|command| {
                        if let Command::Submit {
                            id: queued,
                            replies,
                            ..
                        } = command
                        {
                            if *queued == id {
                                let _ = replies.send(Reply::Done(GenStats::default()));
                                return false;
                            }
                        }
                        true
                    });
                }
                Command::Acknowledge {
                    session,
                    generated,
                    keep_going,
                } => {
                    if let Err(error) = scheduler.acknowledge(session, generated, keep_going) {
                        if let Some(client) = clients.get(&session) {
                            let _ = client.replies.send(Reply::Failed(error.to_string()));
                        }
                        let _ = scheduler.cancel(session);
                    }
                }
                Command::Submit {
                    id,
                    tokens,
                    max_new,
                    sampling,
                    multimodal,
                    checkpoints,
                    prefill_only,
                    cache_lane,
                    host_selector,
                    synthetic,
                    replies,
                } if clients.len() < slots && !shutdown => {
                    let mut admission = if synthetic {
                        scheduler.admit_synthetic(id, tokens)
                    } else if prefill_only {
                        scheduler.admit_prefill_with_lane(id, tokens, checkpoints, cache_lane)
                    } else {
                        scheduler.admit_context_with_checkpoints(
                            id,
                            tokens,
                            max_new,
                            eos.clone(),
                            Some(sampling),
                            multimodal,
                            checkpoints,
                        )
                    };
                    if admission.is_ok() && host_selector.is_some() {
                        admission = scheduler.set_host_selector(id, host_selector);
                    }
                    match admission {
                        Ok(()) => {
                            clients.insert(id, Client { replies });
                        }
                        Err(error) => {
                            let _ = replies.send(Reply::Failed(error.to_string()));
                        }
                    }
                }
                Command::Submit { replies, .. } if shutdown => {
                    let _ = replies.send(Reply::Failed("multi-device service is stopping".into()));
                }
                Command::Submit { replies, .. } if deferred.len() >= 64 => {
                    let _ =
                        replies.send(Reply::Failed("multi-device request queue is full".into()));
                }
                command => deferred.push_back(command),
            }
        }
        pending = deferred;
        if shutdown {
            for id in clients.keys() {
                let _ = scheduler.cancel(*id);
            }
        }
        if clients.is_empty() && shutdown {
            break;
        }
        if clients.is_empty() {
            continue;
        }
        if let Some(wait) = scheduler.delivery_batch_wait() {
            scheduler.wait_for_work(wait);
            continue;
        }
        let advanced = scheduler.poll_step();
        if let Err(error) = &advanced {
            let message = format!("multi-device execution failed: {error:#}");
            for (_, client) in clients.drain() {
                let _ = client.replies.send(Reply::Failed(message.clone()));
            }
            for command in pending.drain(..) {
                if let Command::Submit { replies, .. } = command {
                    let _ = replies.send(Reply::Failed(message.clone()));
                }
            }
            break;
        }
        let events = scheduler.drain_events().collect::<Vec<_>>();
        for event in events {
            match event {
                PipelineEvent::Cached { session, tokens } => {
                    if let Some(client) = clients.get(&session) {
                        let _ = client.replies.send(Reply::Cached(tokens));
                    }
                }
                PipelineEvent::Prefill {
                    session,
                    completed,
                    total,
                } => {
                    if let Some(client) = clients.get(&session) {
                        let _ = client.replies.send(Reply::Prefill(completed, total));
                    }
                }
                PipelineEvent::Token { session, token, .. } => {
                    if clients
                        .get(&session)
                        .is_some_and(|client| client.replies.send(Reply::Token(token)).is_err())
                    {
                        let _ = scheduler.cancel(session);
                    }
                }
                PipelineEvent::Finished { session, .. } | PipelineEvent::Cancelled { session } => {
                    if let Some(client) = clients.remove(&session) {
                        let stats = scheduler.statistics(session).unwrap_or_default();
                        match scheduler.remove_session(session) {
                            Ok(()) => {
                                let _ = client.replies.send(Reply::Done(stats));
                            }
                            Err(error) => {
                                let _ = client.replies.send(Reply::Failed(error.to_string()));
                            }
                        }
                    }
                }
                PipelineEvent::Failed { session, message } => {
                    if let Some(client) = clients.remove(&session) {
                        let _ = client.replies.send(Reply::Failed(message));
                    }
                    let _ = scheduler.remove_session(session);
                }
            }
        }
        // All device work may be waiting for client ACK. Block on a command instead of
        // spinning, without preventing a new request or cancellation from waking us.
        if matches!(advanced, Ok(false)) && !clients.is_empty() {
            scheduler.wait_for_work(Duration::from_millis(50));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::pipeline::{SimulatedStage, StageExecutor, StageResult, StageSpec, StageTask};

    #[test]
    fn a_preopened_primary_never_collapses_the_configured_device_list() -> Result<()> {
        assert_eq!(runtime_devices(None, None, || Ok(3))?, vec![3]);
        assert_eq!(
            runtime_devices(Some(&[3]), Some(3), || panic!("default was queried"))?,
            vec![3]
        );
        assert_eq!(
            runtime_devices(Some(&[3, 7]), Some(3), || panic!("default was queried"))?,
            vec![3, 7]
        );
        assert!(runtime_devices(Some(&[3, 7]), Some(7), || Ok(0)).is_err());
        assert!(runtime_devices(Some(&[]), None, || Ok(0)).is_err());
        Ok(())
    }

    #[test]
    fn reply_budget_uses_remaining_context_without_overflow() {
        assert_eq!(decode_budget(3, usize::MAX, 8).unwrap(), 4);
        assert_eq!(decode_budget(3, 2, 8).unwrap(), 2);
        assert_eq!(decode_budget(7, 10, 8).unwrap(), 0);
        assert!(decode_budget(0, 1, 8).is_err());
        assert!(decode_budget(8, 1, 8).is_err());
        assert!(decode_budget(usize::MAX, 1, 8).is_err());
    }

    struct GatedStage {
        inner: SimulatedStage,
        gate: Option<mpsc::Receiver<()>>,
        entered: mpsc::Sender<()>,
    }
    impl StageExecutor for GatedStage {
        fn spec(&self) -> &StageSpec {
            self.inner.spec()
        }
        fn execute(&mut self, task: StageTask) -> Result<StageResult> {
            if let Some(gate) = self.gate.take() {
                self.entered.send(())?;
                gate.recv_timeout(Duration::from_secs(5))?;
            }
            self.inner.execute(task)
        }
        fn release_session(&mut self, id: SessionId) -> Result<()> {
            self.inner.release_session(id)
        }
    }
    #[test]
    fn queued_cancel_replies_once_and_next_request_reuses_the_slot() -> Result<()> {
        let (open, gate) = mpsc::channel();
        let (entered, ready) = mpsc::channel();
        let stage = GatedStage {
            inner: SimulatedStage::new(StageSpec::new(0, 0..2, 2)?, 8, 0, None)?,
            gate: Some(gate),
            entered,
        };
        let scheduler = PipelineScheduler::with_limits(vec![Box::new(stage)], 1, 1, 2)?;
        let (tx, commands) = mpsc::sync_channel(64);
        let worker = std::thread::spawn(move || coordinate(scheduler, commands, 1, Vec::new()));
        let submit = |id| {
            let (replies, rx) = mpsc::channel();
            tx.send(Command::Submit {
                id: SessionId(id),
                tokens: vec![1, 2, 3],
                max_new: 3,
                sampling: Arc::new(RequestSampling::default()),
                multimodal: None,
                checkpoints: [None; crate::seam::TURN_CHECKPOINT_COUNT],
                prefill_only: false,
                cache_lane: None,
                host_selector: None,
                synthetic: false,
                replies,
            })
            .unwrap();
            rx
        };
        let first = submit(1);
        ready.recv_timeout(Duration::from_secs(5))?;
        let cancelled = submit(2);
        let third = submit(3);
        tx.send(Command::Cancel(SessionId(2)))?;
        open.send(())?;
        assert!(matches!(
            cancelled.recv_timeout(Duration::from_secs(5))?,
            Reply::Done(_)
        ));
        for rx in [first, third] {
            let mut tokens = 0;
            loop {
                match rx.recv_timeout(Duration::from_secs(5))? {
                    Reply::Token(_) => tokens += 1,
                    Reply::Done(_) => break,
                    Reply::Failed(error) => panic!("{error}"),
                    Reply::Prefill(..) | Reply::Cached(_) => {}
                    Reply::Sample { .. } => panic!("unexpected host sampling request"),
                }
            }
            assert_eq!(tokens, 3);
        }
        tx.send(Command::Shutdown)?;
        worker.join().unwrap();
        Ok(())
    }
}

#[cfg(test)]
mod multiplex_tests {
    use super::*;
    use crate::pipeline::{
        Sequence, SimulatedStage, StageExecutor, StageResult, StageSpec, StageTask,
    };
    struct ObservedStage {
        inner: SimulatedStage,
        gate: Option<mpsc::Receiver<()>>,
        busy: mpsc::Sender<()>,
        early: mpsc::Sender<()>,
    }
    impl StageExecutor for ObservedStage {
        fn spec(&self) -> &StageSpec {
            self.inner.spec()
        }
        fn execute(&mut self, task: StageTask) -> Result<StageResult> {
            if self.spec().id.0 == 1 && task.session == SessionId(2) && task.sequence == Sequence(1)
            {
                self.busy.send(())?;
                self.gate
                    .take()
                    .unwrap()
                    .recv_timeout(Duration::from_secs(3))?;
            }
            if self.spec().id.0 == 0 && task.session == SessionId(1) && task.sequence == Sequence(2)
            {
                self.early.send(())?;
            }
            self.inner.execute(task)
        }
        fn release_session(&mut self, session: SessionId) -> Result<()> {
            self.inner.release_session(session)
        }
    }
    fn next_token(rx: &mpsc::Receiver<Reply>) -> Result<()> {
        loop {
            match rx.recv_timeout(Duration::from_secs(5))? {
                Reply::Token(_) => return Ok(()),
                Reply::Failed(error) => return Err(anyhow!(error)),
                Reply::Done(_) => return Err(anyhow!("finished before expected token")),
                _ => {}
            }
        }
    }
    #[test]
    fn delivered_token_ack_dispatches_on_a_free_device_while_another_is_still_busy() -> Result<()> {
        let (release, gate) = mpsc::channel();
        let (busy, entered) = mpsc::channel();
        let (early, dispatched) = mpsc::channel();
        let first = ObservedStage {
            inner: SimulatedStage::new(StageSpec::new(0, 0..1, 2)?, 8, 0, None)?,
            gate: None,
            busy: busy.clone(),
            early: early.clone(),
        };
        let second = ObservedStage {
            inner: SimulatedStage::new(StageSpec::new(1, 1..2, 2)?, 8, 0, None)?,
            gate: Some(gate),
            busy,
            early,
        };
        let mut scheduler =
            PipelineScheduler::with_limits(vec![Box::new(first), Box::new(second)], 1, 2, 4)?;
        scheduler.require_delivery_ack();
        let (tx, commands) = mpsc::sync_channel(64);
        let tx = CommandSender {
            tx,
            wake: scheduler.wake_sender(),
        };
        let worker = std::thread::spawn(move || coordinate(scheduler, commands, 2, Vec::new()));
        let submit = |id| {
            let (replies, rx) = mpsc::channel();
            tx.send(Command::Submit {
                id: SessionId(id),
                tokens: vec![1],
                max_new: 3,
                sampling: Arc::new(RequestSampling::default()),
                multimodal: None,
                checkpoints: [None; 2],
                prefill_only: false,
                cache_lane: None,
                host_selector: None,
                synthetic: false,
                replies,
            })
            .unwrap();
            rx
        };
        let a = submit(1);
        let b = submit(2);
        next_token(&a)?;
        next_token(&b)?;
        let ack = |session, generated| {
            tx.send(Command::Acknowledge {
                session: SessionId(session),
                generated,
                keep_going: true,
            })
            .unwrap()
        };
        ack(1, 1);
        ack(2, 1);
        next_token(&a)?;
        entered.recv_timeout(Duration::from_secs(2))?;
        ack(1, 2);
        let was_early = dispatched.recv_timeout(Duration::from_secs(1));
        release.send(())?;
        was_early.map_err(|_| anyhow!("ACK was blocked behind the unrelated busy device"))?;
        next_token(&b)?;
        ack(2, 2);
        next_token(&a)?;
        next_token(&b)?;
        tx.send(Command::Shutdown).unwrap();
        worker.join().expect("coordinator panicked");
        Ok(())
    }
}
