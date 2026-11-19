//! Compatibility surface for existing callers. Ordinary MoE always delegates to MoERuntime;
//! device count never selects its generation or admission implementation.
use super::{CompatibilityEngine, MultimodalEmbedding};
use crate::pipeline::MoERuntime;
use crate::sampling::{RequestCtx, RequestSampling};
use crate::seam::TurnCheckpointPrefixes;
use crate::{GenStats, SeamModel};
use anyhow::Result;

enum Engine {
    Common(MoERuntime),
    // Dense execution and the separately deferred MTP/Lookup strategy interfaces retain
    // their established implementation. Ordinary MoE has no architecture-specific arm.
    Compatibility(Box<CompatibilityEngine>),
}

pub struct ParallelSeam {
    engine: Engine,
}

pub(super) fn common_runtime(model: &SeamModel) -> bool {
    let config = model.engine_cfg();
    model.config().moe.is_some() && !config.spec.mtp && !config.spec.lookup
}

impl ParallelSeam {
    pub fn from_runtime(runtime: MoERuntime) -> Self {
        Self {
            engine: Engine::Common(runtime),
        }
    }
    pub fn new(
        model: SeamModel,
        slots: usize,
        context: Option<infr_core::SizeSpec>,
    ) -> Result<Self> {
        Self::new_on(None, model, slots, context)
    }

    pub fn new_on(
        device: Option<usize>,
        model: SeamModel,
        slots: usize,
        context: Option<infr_core::SizeSpec>,
    ) -> Result<Self> {
        let engine = if common_runtime(&model) {
            Engine::Common(MoERuntime::open_on(model, device, slots, context)?)
        } else {
            Engine::Compatibility(Box::new(CompatibilityEngine::new_on(
                device, model, slots, context,
            )?))
        };
        Ok(Self { engine })
    }

    pub fn new_with_backend(
        model: SeamModel,
        slots: usize,
        context: Option<infr_core::SizeSpec>,
        backend: infr_vulkan::VulkanBackend,
    ) -> Result<Self> {
        let engine = if common_runtime(&model) {
            Engine::Common(MoERuntime::open_with_backend(
                model, slots, context, backend,
            )?)
        } else {
            Engine::Compatibility(Box::new(CompatibilityEngine::new_with_backend(
                model, slots, context, backend,
            )?))
        };
        Ok(Self { engine })
    }

    pub fn model(&self) -> &SeamModel {
        match &self.engine {
            Engine::Common(runtime) => runtime.model(),
            Engine::Compatibility(engine) => engine.model(),
        }
    }

    pub fn n_slots(&self) -> usize {
        match &self.engine {
            Engine::Common(runtime) => runtime.n_slots(),
            Engine::Compatibility(engine) => engine.n_slots(),
        }
    }

    pub fn max_ctx(&self) -> usize {
        match &self.engine {
            Engine::Common(runtime) => runtime.max_ctx(),
            Engine::Compatibility(engine) => engine.max_ctx(),
        }
    }

    pub fn request_ctx(&self, sampling: RequestSampling) -> RequestCtx {
        match &self.engine {
            Engine::Common(_) => RequestCtx::new(sampling),
            Engine::Compatibility(engine) => engine.request_ctx(sampling),
        }
    }

    pub fn fork_embedding_backend(&self) -> Result<infr_vulkan::VulkanBackend> {
        match &self.engine {
            Engine::Common(runtime) => runtime.fork_module_backend(0, false),
            Engine::Compatibility(engine) => engine.fork_embedding_backend(),
        }
    }

    pub fn fork_vision_backend(&self) -> Result<infr_vulkan::VulkanBackend> {
        match &self.engine {
            Engine::Common(runtime) => runtime.fork_module_backend(0, true),
            Engine::Compatibility(engine) => engine.fork_vision_backend(),
        }
    }

    pub fn unified_vram_stats(&self) -> Option<infr_vulkan::unified::UnifiedVramStats> {
        match &self.engine {
            Engine::Common(runtime) => runtime.device_snapshot(0).ok()?.unified,
            Engine::Compatibility(engine) => engine.unified_vram_stats(),
        }
    }

    pub fn device_name(&self) -> String {
        match &self.engine {
            Engine::Common(runtime) => runtime
                .device_snapshot(0)
                .map(|snapshot| snapshot.name)
                .unwrap_or_else(|_| "Vulkan (unavailable)".into()),
            Engine::Compatibility(engine) => engine.device_name(),
        }
    }

    pub fn vram_info(&self) -> infr_vulkan::VramInfo {
        match &self.engine {
            Engine::Common(runtime) => runtime
                .device_snapshot(0)
                .map(|snapshot| snapshot.vram)
                .unwrap_or(infr_vulkan::VramInfo {
                    total: 0,
                    available: 0,
                    live: false,
                    uma: false,
                }),
            Engine::Compatibility(engine) => engine.vram_info(),
        }
    }

    pub fn weight_footprint(&self) -> Result<crate::WeightFootprint> {
        match &self.engine {
            Engine::Common(runtime) => Ok(runtime.device_snapshot(0)?.footprint),
            Engine::Compatibility(engine) => engine.weight_footprint(),
        }
    }

    pub fn benchmark_configuration(&self) -> serde_json::Value {
        match &self.engine {
            Engine::Common(runtime) => runtime.benchmark_configuration().unwrap_or_else(
                |error| serde_json::json!({"backend":"vulkan", "unknown_reason":error.to_string()}),
            ),
            Engine::Compatibility(engine) => engine.benchmark_configuration(),
        }
    }

    pub fn clear_benchmark_slots(&self) -> Result<()> {
        match &self.engine {
            Engine::Common(runtime) => runtime.clear_benchmark_slots(),
            Engine::Compatibility(engine) => engine.clear_benchmark_slots(),
        }
    }

    pub fn prepare_benchmark_slots(
        &self,
        prompts: &[String],
        progress: Option<&[infr_core::GenerationProgressCallback]>,
    ) -> Result<Vec<GenStats>> {
        match &self.engine {
            Engine::Common(runtime) => runtime.prepare_benchmark_slots(prompts, progress),
            Engine::Compatibility(engine) => engine.prepare_benchmark_slots(prompts, progress),
        }
    }

    pub fn prepare_benchmark_shared_slots(
        &self,
        background: &str,
        prompts: &[String],
        progress: Option<&[infr_core::GenerationProgressCallback]>,
    ) -> Result<Vec<GenStats>> {
        match &self.engine {
            Engine::Common(runtime) => {
                runtime.prepare_benchmark_shared_slots(background, prompts, progress)
            }
            Engine::Compatibility(engine) => {
                engine.prepare_benchmark_shared_slots(background, prompts, progress)
            }
        }
    }

    pub fn prepare_benchmark_slots_with_abort(
        &self,
        prompts: &[String],
        progress: Option<&[infr_core::GenerationProgressCallback]>,
        abort: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<Vec<GenStats>> {
        match &self.engine {
            Engine::Common(runtime) => {
                runtime.prepare_benchmark_slots_with_abort(prompts, progress, abort)
            }
            Engine::Compatibility(engine) => {
                engine.prepare_benchmark_slots_with_abort(prompts, progress, abort)
            }
        }
    }
    pub fn prepare_benchmark_shared_slots_with_abort(
        &self,
        background: &str,
        prompts: &[String],
        progress: Option<&[infr_core::GenerationProgressCallback]>,
        abort: Option<std::sync::Arc<std::sync::atomic::AtomicBool>>,
    ) -> Result<Vec<GenStats>> {
        match &self.engine {
            Engine::Common(runtime) => runtime
                .prepare_benchmark_shared_slots_with_abort(background, prompts, progress, abort),
            Engine::Compatibility(engine) => engine
                .prepare_benchmark_shared_slots_with_abort(background, prompts, progress, abort),
        }
    }

    pub fn generate_benchmark_turn(
        &self,
        prompt: &str,
        max_new: usize,
        request: &RequestCtx,
    ) -> Result<GenStats> {
        match &self.engine {
            Engine::Common(runtime) => runtime.generate_benchmark_turn(prompt, max_new, request),
            Engine::Compatibility(engine) => {
                engine.generate_benchmark_turn(prompt, max_new, request)
            }
        }
    }

    pub fn render_chat_messages(&self, messages: &[(&str, &str)]) -> Result<String> {
        self.model().render_chat_messages(messages)
    }

    pub fn generate(
        &self,
        prompt: &str,
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        request: &RequestCtx,
        on_piece: impl FnMut(&str),
    ) -> Result<GenStats> {
        self.generate_turn(prompt, None, max_new, constraint, request, on_piece)
    }

    pub fn generate_turn(
        &self,
        prompt: &str,
        stable_prefix: Option<&str>,
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        request: &RequestCtx,
        on_piece: impl FnMut(&str),
    ) -> Result<GenStats> {
        self.generate_turn_with_checkpoints(
            prompt,
            TurnCheckpointPrefixes::edit(stable_prefix),
            max_new,
            constraint,
            request,
            on_piece,
        )
    }

    pub fn generate_turn_with_checkpoints(
        &self,
        prompt: &str,
        checkpoints: TurnCheckpointPrefixes<'_>,
        max_new: usize,
        constraint: Option<&mut crate::grammar::Constraint>,
        request: &RequestCtx,
        on_piece: impl FnMut(&str),
    ) -> Result<GenStats> {
        match &self.engine {
            Engine::Common(runtime) => runtime.generate_turn_constrained(
                prompt,
                checkpoints,
                max_new,
                constraint,
                request,
                on_piece,
            ),
            Engine::Compatibility(engine) => engine.generate_turn_with_checkpoints(
                prompt,
                checkpoints,
                max_new,
                constraint,
                request,
                on_piece,
            ),
        }
    }

    pub fn generate_multimodal_turn(
        &self,
        prompt: &str,
        stable_prefix: Option<&str>,
        images: Vec<MultimodalEmbedding>,
        max_new: usize,
        request: &RequestCtx,
        on_piece: impl FnMut(&str),
    ) -> Result<GenStats> {
        match &self.engine {
            Engine::Common(runtime) => runtime.generate_multimodal_turn(
                prompt,
                stable_prefix,
                images,
                max_new,
                request,
                on_piece,
            ),
            Engine::Compatibility(engine) => engine.generate_multimodal_turn(
                prompt,
                stable_prefix,
                images,
                max_new,
                request,
                on_piece,
            ),
        }
    }
}
