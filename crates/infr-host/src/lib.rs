//! Shared desktop/APP model adapters and benchmark primitives. No launcher or process lifecycle.
use anyhow::Context;
use infr_core::config::Config;
use std::{path::Path, sync::Arc};
pub mod benchmark;
pub mod benchmark_hardware;
pub fn default_presence_penalty_for_arch(arch: Option<&str>) -> f32 {
    use infr_llama::arch::{QWEN35, QWEN35_MOE};
    match arch {
        Some(QWEN35) | Some(QWEN35_MOE) => 1.5,
        _ => 0.0,
    }
}

pub fn model_default_presence_penalty(gguf: &std::path::Path) -> f32 {
    let arch = infr_llama::arch::arch_of(gguf);
    let penalty = default_presence_penalty_for_arch(arch.as_deref());
    if penalty != 0.0 {
        tracing::info!(
            architecture = arch.as_deref().unwrap_or("unknown"),
            presence_penalty = penalty,
            "using model-recommended presence penalty when the API request omits it; an explicit value overrides"
        );
    }
    penalty
}

pub struct SeamGenerator {
    model: std::sync::Mutex<Box<dyn infr_llama::chat::ChatModel + Send>>,
    renderer: infr_llama::chat::OaiRenderer,
    watch: infr_llama::WeightWatch,
    default_presence_penalty: f32,
}

impl SeamGenerator {
    pub fn new(
        gguf_path: &Path,
        model: Box<dyn infr_llama::chat::ChatModel + Send>,
        cfg: Arc<Config>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            model: std::sync::Mutex::new(model),
            renderer: infr_llama::chat::OaiRenderer::open(gguf_path, cfg)?,
            watch: infr_llama::WeightWatch::open(gguf_path)?,
            default_presence_penalty: model_default_presence_penalty(gguf_path),
        })
    }
}

/// CONCURRENT: N KV slots on the Vulkan seam, round-robin on the GPU at token granularity — see
/// [`infr_llama::parallel::ParallelSeam`]. The `infr serve --parallel N` default path.
pub struct ParallelGenerator {
    pub engine: Arc<infr_llama::parallel::ParallelSeam>,
    vision: Option<Arc<infr_vision::NativeVisionEngine>>,
    renderer: infr_llama::chat::OaiRenderer,
    watch: infr_llama::WeightWatch,
    default_presence_penalty: f32,
}

pub struct EmbeddingGeneratorAdapter {
    pub model: Box<dyn infr_embedding::EmbeddingEngine>,
}

impl infr_server::EmbeddingGenerator for EmbeddingGeneratorAdapter {
    fn embed(&self, inputs: &[String]) -> anyhow::Result<infr_server::EmbeddingOutcome> {
        let outcome = self.model.embed(inputs)?;
        Ok(infr_server::EmbeddingOutcome {
            embeddings: outcome.embeddings,
            prompt_tokens: outcome.prompt_tokens,
        })
    }
}

impl ParallelGenerator {
    pub fn new(
        gguf_path: &Path,
        engine: infr_llama::parallel::ParallelSeam,
        vision: Option<Arc<infr_vision::NativeVisionEngine>>,
        cfg: Arc<Config>,
    ) -> anyhow::Result<Self> {
        Ok(Self {
            engine: Arc::new(engine),
            vision,
            renderer: infr_llama::chat::OaiRenderer::open(gguf_path, cfg)?,
            watch: infr_llama::WeightWatch::open(gguf_path)?,
            default_presence_penalty: model_default_presence_penalty(gguf_path),
        })
    }
}

/// The two things a serve backend must do, so the OpenAI wire logic (rendering, forced tool calls,
/// stop sequences, reasoning/content splitting) lives in ONE place — [`run_chat`] — instead of being
/// duplicated per backend.
pub trait GenBackend: Send + Sync {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer;

    /// This backend's weight-file watch, checked once per request in [`run_chat`]. Serving from a
    /// mapping whose file has been overwritten is how a process starts returning confident
    /// nonsense, so a served reply is worth one `fstat`.
    fn weights(&self) -> &infr_llama::WeightWatch;

    /// The reply budget for a request that names none: `sampling.max_new` (`INFR_MAX_NEW`,
    /// default 2048) off the config this backend's renderer was opened with. A trait method
    /// rather than a free function because the config is per-backend state — and the default
    /// body serves both generators, since both hold the same renderer (S8; `run_chat` used to
    /// read the `INFR_MAX_NEW` variable from the process environment here).
    fn max_new_default(&self) -> usize {
        self.renderer().engine_cfg().sampling.max_new
    }

    /// Model-family default for an omitted OpenAI `presence_penalty`. An explicit request value,
    /// including zero, always wins.
    fn default_presence_penalty(&self) -> f32;

    /// This sequence's own state: sampling config, abort latch, and (when the engine is
    /// multi-slot) its turn on the GPU baton.
    fn request_ctx(
        &self,
        sampling: infr_llama::sampling::RequestSampling,
    ) -> infr_llama::sampling::RequestCtx;

    fn generate(
        &self,
        prompt: &str,
        checkpoint_prefixes: infr_llama::seam::TurnCheckpointPrefixes<'_>,
        max_new: usize,
        constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats>;

    fn generate_multimodal(
        &self,
        _prompt: &str,
        _checkpoint_prefixes: infr_llama::seam::TurnCheckpointPrefixes<'_>,
        _images: &[String],
        _max_new: usize,
        _req: &infr_llama::sampling::RequestCtx,
        _on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        anyhow::bail!("this backend was not started with native vision support")
    }

    /// Drop the serialised session's persistent KV so the NEXT `generate` re-prefills from scratch.
    /// The forced-tool fallback calls this before its unconstrained retry so the retry can never
    /// inherit the constrained attempt's primed `<tool_call>` state. Default no-op: the multi-slot
    /// engine hands each request a fresh best-prefix slot, so there is nothing serialised to reset.
    fn reset(&self) {}
}

impl GenBackend for SeamGenerator {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer {
        &self.renderer
    }

    fn weights(&self) -> &infr_llama::WeightWatch {
        &self.watch
    }

    fn default_presence_penalty(&self) -> f32 {
        self.default_presence_penalty
    }

    fn request_ctx(
        &self,
        sampling: infr_llama::sampling::RequestSampling,
    ) -> infr_llama::sampling::RequestCtx {
        // No gate: this backend is serialised by the Mutex below, so there is never more than one
        // sequence on the GPU to take turns with.
        infr_llama::sampling::RequestCtx::new(sampling)
    }

    fn generate(
        &self,
        prompt: &str,
        checkpoint_prefixes: infr_llama::seam::TurnCheckpointPrefixes<'_>,
        max_new: usize,
        constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        let mut model = self.model.lock().expect("serve generator poisoned");
        model.generate_with_checkpoints(
            prompt,
            checkpoint_prefixes,
            max_new,
            constraint,
            Some(req),
            on_piece,
        )
    }

    fn reset(&self) {
        self.model
            .lock()
            .expect("serve generator poisoned")
            .reset_kv();
    }
}

impl GenBackend for ParallelGenerator {
    fn renderer(&self) -> &infr_llama::chat::OaiRenderer {
        &self.renderer
    }

    fn weights(&self) -> &infr_llama::WeightWatch {
        &self.watch
    }

    fn default_presence_penalty(&self) -> f32 {
        self.default_presence_penalty
    }

    fn request_ctx(
        &self,
        sampling: infr_llama::sampling::RequestSampling,
    ) -> infr_llama::sampling::RequestCtx {
        self.engine.request_ctx(sampling)
    }

    fn generate(
        &self,
        prompt: &str,
        checkpoint_prefixes: infr_llama::seam::TurnCheckpointPrefixes<'_>,
        max_new: usize,
        constraint: Option<&mut infr_llama::grammar::Constraint>,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        self.engine.generate_turn_with_checkpoints(
            prompt,
            checkpoint_prefixes,
            max_new,
            constraint,
            req,
            |p| on_piece(p),
        )
    }

    fn generate_multimodal(
        &self,
        prompt: &str,
        checkpoint_prefixes: infr_llama::seam::TurnCheckpointPrefixes<'_>,
        images: &[String],
        max_new: usize,
        req: &infr_llama::sampling::RequestCtx,
        on_piece: &mut dyn FnMut(&str),
    ) -> anyhow::Result<infr_llama::GenStats> {
        let vision = self
            .vision
            .as_ref()
            .context("this server was not started with --mmproj")?;
        let image_bytes = images
            .iter()
            .map(|image| infr_vision::decode_image_input(image))
            .collect::<anyhow::Result<Vec<_>>>()?;
        let embeddings = vision
            .encode_images(&image_bytes)?
            .into_iter()
            .map(|image| {
                Ok(infr_llama::parallel::MultimodalEmbedding {
                    values: match vision.image_token_span(&image)? {
                        Some(span) => Arc::new(span.values),
                        None => image.values,
                    },
                    grid_nx: image.grid_nx,
                    grid_ny: image.grid_ny,
                    fingerprint: image.fingerprint,
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        self.engine.generate_multimodal_turn(
            prompt,
            checkpoint_prefixes.edit,
            embeddings,
            max_new,
            req,
            |piece| on_piece(piece),
        )
    }
}

/// Map the validated request params onto the seam's per-request sampling scope. Temperature/top-k/
/// top-p stay `None` when absent and inherit the CLI defaults. Penalties use neutral defaults except
/// for a model-family recommendation supplied by the backend; an EXPLICIT request value always
/// overrides, including an explicit zero.
pub fn request_sampling(
    p: &infr_server::GenParams,
    default_presence_penalty: f32,
) -> infr_llama::sampling::RequestSampling {
    infr_llama::sampling::RequestSampling {
        temp: p.temperature,
        top_k: p.top_k,
        top_p: p.top_p,
        seed: p.seed,
        presence_penalty: p.presence_penalty.unwrap_or(default_presence_penalty),
        frequency_penalty: p.frequency_penalty.unwrap_or(0.0),
        repeat_penalty: p.repeat_penalty.unwrap_or(1.0),
        ..Default::default()
    }
}

impl infr_server::ChatGenerator for SeamGenerator {
    fn chat(
        &self,
        messages: &[infr_engine::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&str>,
        params: &infr_server::GenParams,
        cancel: &std::sync::Arc<std::sync::atomic::AtomicBool>,
        progress: Option<infr_core::GenerationProgressCallback>,
        on_delta: &mut dyn FnMut(infr_engine::Delta),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_chat(
            self,
            messages,
            tools,
            tool_choice,
            params,
            cancel,
            progress,
            on_delta,
        )
    }
}

impl infr_server::ChatGenerator for ParallelGenerator {
    fn chat(
        &self,
        messages: &[infr_engine::ChatMessage],
        tools: Option<&serde_json::Value>,
        tool_choice: Option<&str>,
        params: &infr_server::GenParams,
        cancel: &std::sync::Arc<std::sync::atomic::AtomicBool>,
        progress: Option<infr_core::GenerationProgressCallback>,
        on_delta: &mut dyn FnMut(infr_engine::Delta),
    ) -> anyhow::Result<infr_server::ChatOutcome> {
        run_chat(
            self,
            messages,
            tools,
            tool_choice,
            params,
            cancel,
            progress,
            on_delta,
        )
    }
}

/// Tool-call parsing is enabled only when the request offers at least one tool and has not
/// explicitly disabled calls with `tool_choice: "none"`.
pub fn tool_parsing_allowed(tools: Option<&serde_json::Value>, tool_choice: Option<&str>) -> bool {
    tools
        .and_then(serde_json::Value::as_array)
        .is_some_and(|tools| !tools.is_empty())
        && tool_choice != Some("none")
}

/// The OpenAI chat body, shared by every serve backend: render the conversation through the model's
/// own template, honour a FORCED tool_choice with an llguidance constraint, then stream the reply
/// through the reasoning/content/tool-call splitter with stop sequences applied to the raw text.
///
/// Backend-agnostic by construction — all the per-sequence state (sampling, RNG seed, penalties,
/// stop matcher, abort latch) is created HERE, per call, and handed to the backend explicitly. Two
/// concurrent calls therefore share nothing: that is what makes request A's `temperature` unable to
/// leak into request B (the old thread-local could not offer that guarantee once one thread stepped
/// several sequences).
#[allow(clippy::too_many_arguments)]
pub fn run_chat(
    be: &dyn GenBackend,
    messages: &[infr_engine::ChatMessage],
    tools: Option<&serde_json::Value>,
    tool_choice: Option<&str>,
    params: &infr_server::GenParams,
    cancel: &std::sync::Arc<std::sync::atomic::AtomicBool>,
    progress: Option<infr_core::GenerationProgressCallback>,
    on_delta: &mut dyn FnMut(infr_engine::Delta),
) -> anyhow::Result<infr_server::ChatOutcome> {
    {
        // Refuse before generating, not after: once the weight file has been overwritten under the
        // mapping this process cannot produce a trustworthy reply, and a served answer carries no
        // sign that anything was wrong. One `fstat` per request, on the request thread. See
        // `infr_gguf::watch` for what this can and cannot see.
        be.weights().check()?;
        // `tools` arrives already parsed (a borrowed Value) — no Value→string→Value round-trip.
        let (prompt, stable_prefix) = be.renderer().render_turn_with_options(
            messages,
            tools,
            &params.chat_template_options,
        )?;
        let images = messages
            .iter()
            .flat_map(|message| message.images.iter().cloned())
            .collect::<Vec<_>>();
        let reusable_prefix = images
            .is_empty()
            .then(|| {
                be.renderer().render_reusable_prefix_with_options(
                    messages,
                    tools,
                    &params.chat_template_options,
                )
            })
            .flatten()
            .filter(|prefix| prompt.starts_with(prefix));
        let edit_prefix = images
            .is_empty()
            .then(|| {
                be.renderer().render_latest_edit_prefix_with_options(
                    messages,
                    tools,
                    &params.chat_template_options,
                )
            })
            .flatten()
            .filter(|prefix| prompt.starts_with(prefix));
        let checkpoint_prefixes = infr_llama::seam::TurnCheckpointPrefixes {
            agent: reusable_prefix.as_deref(),
            edit: edit_prefix.as_deref().or(Some(stable_prefix.as_str())),
            ..Default::default()
        };
        if let Some(prefix) = reusable_prefix.as_deref() {
            tracing::debug!(
                prefix_bytes = prefix.len(),
                "using reusable agent instruction prefix for KV checkpoint"
            );
        }
        // The request's `max_tokens`/`max_completion_tokens` wins; `sampling.max_new`
        // (INFR_MAX_NEW, default 2048) is the server-side default for requests that don't set one.
        let max_new = params
            .max_tokens
            .map(|v| v as usize)
            .unwrap_or_else(|| be.max_new_default());
        // THIS sequence's own sampling (temperature/top_p/top_k/seed/penalties) + abort latch + GPU
        // turn. Owned by this call — not installed anywhere ambient — so it cannot be observed by,
        // or leak into, any other in-flight request.
        let req = be
            .request_ctx(request_sampling(params, be.default_presence_penalty()))
            .with_external_abort(cancel.clone())
            .with_progress(progress);
        // Forced tool_choice ("required"/named): grammar-constrain the call body (the same
        // llguidance machinery as the bespoke path — grammar::constrained_step runs inside the
        // seam decode). Prime the assistant turn with the <tool_call> opener and parse the
        // constrained JSON; on any failure fall back to unconstrained (mirrors LlamaGenerator).
        let forced_constraint = be.renderer().tool_constraint(tools, tool_choice)?;
        if !images.is_empty() && forced_constraint.is_some() {
            anyhow::bail!("forced tool calls are not supported together with image inputs yet");
        }
        if let Some(mut constraint) = forced_constraint {
            let primed = format!("{prompt}<tool_call>\n");
            let mut body = String::new();
            let mut tokens = (0u32, 0u32);
            let mut cached_tokens = 0u32;
            let emitted = match be.generate(
                &primed,
                checkpoint_prefixes,
                max_new,
                Some(&mut constraint),
                &req,
                &mut |p: &str| {
                    body.push_str(p);
                    // Client disconnected (server latched `cancel`): stop this constrained decode.
                    if cancel.load(std::sync::atomic::Ordering::Relaxed) {
                        req.abort();
                    }
                },
            ) {
                Ok(gstats) => {
                    tokens = (
                        gstats.n_prompt.saturating_add(gstats.n_cached) as u32,
                        gstats.n_gen as u32,
                    );
                    cached_tokens = gstats.n_cached as u32;
                    let body = body.trim().trim_end_matches("</tool_call>").trim();
                    match serde_json::from_str::<serde_json::Value>(body) {
                        Ok(val) => val.get("name").and_then(|v| v.as_str()).map(|name| {
                            let arguments = val
                                .get("arguments")
                                .cloned()
                                .unwrap_or(serde_json::json!({}));
                            on_delta(infr_engine::Delta::ToolCall {
                                name: name.to_string(),
                                arguments: serde_json::to_string(&arguments)
                                    .unwrap_or_else(|_| "{}".to_string()),
                            });
                        }),
                        Err(_) => None,
                    }
                    .is_some()
                }
                Err(e) => {
                    tracing::warn!("[tools] seam grammar-constrained generation failed ({e})");
                    false
                }
            };
            if emitted {
                return Ok(infr_server::ChatOutcome {
                    finish: infr_server::Finish::ToolCalls,
                    prompt_tokens: tokens.0,
                    cached_prompt_tokens: cached_tokens,
                    completion_tokens: tokens.1,
                });
            }
            // The constrained attempt advanced the serialised session past the primed `<tool_call>`
            // opener + the (unparseable) body. Reset it so the unconstrained retry below re-prefills
            // the clean `prompt` from scratch, instead of inheriting that divergent KV state and
            // relying on the seam's common-prefix rewind to unwind it. No-op on the multi-slot
            // engine (each request already gets a fresh best-prefix slot).
            be.reset();
            tracing::warn!(
                "[tools] forced tool call produced no parseable call; falling back to unconstrained"
            );
        }
        let mut stream = infr_engine::ChatStream::new(tool_parsing_allowed(tools, tool_choice));
        // Stop sequences run on the RAW decoded text, BEFORE the reasoning/tool splitter — so a
        // stop string that spans two tokens still fires, and a partial stop prefix is held back
        // instead of being streamed out (see `StopMatcher`). A hit latches an abort on THIS
        // sequence's own `RequestCtx`, which its decode loop polls after the current token. The
        // matcher and the latch are both per-call locals, so N concurrent requests each stop on
        // their OWN stop strings and nobody else's.
        let mut stops = infr_server::StopMatcher::new(params.stop.clone());
        let stats = {
            let od = &mut *on_delta;
            // Template-prefilled thinking (the PROMPT ends with the `<think>` opener): inject a
            // synthetic opener so the splitter emits the head as Reasoning deltas, mirroring
            // `Chat::turn` — run and serve expose thinking identically.
            if infr_engine::prompt_prefills_think(&prompt) {
                stream.push("<think>", &mut *od);
            }
            let mut on_piece = |piece: &str| {
                let safe = stops.push(piece);
                if !safe.is_empty() {
                    stream.push(&safe, &mut *od);
                }
                // A stop sequence hit OR a client disconnect (the server latched `cancel`) both
                // abort THIS sequence's decode at its next poll, freeing the GPU slot promptly.
                if stops.hit() || cancel.load(std::sync::atomic::Ordering::Relaxed) {
                    req.abort();
                }
            };
            let stats = if images.is_empty() {
                be.generate(
                    &prompt,
                    checkpoint_prefixes,
                    max_new,
                    None,
                    &req,
                    &mut on_piece,
                )?
            } else {
                be.generate_multimodal(
                    &prompt,
                    checkpoint_prefixes,
                    &images,
                    max_new,
                    &req,
                    &mut on_piece,
                )?
            };
            // No stop fired: whatever the matcher was holding back was never a stop prefix.
            let tail = stops.flush();
            if !tail.is_empty() {
                stream.push(&tail, &mut *od);
            }
            stats
        };
        stream.finish(on_delta);
        let finish = if stops.hit() {
            infr_server::Finish::Stop
        } else if stats.n_gen >= max_new {
            // The budget was exhausted (EOS would have broken the loop earlier).
            infr_server::Finish::Length
        } else {
            infr_server::Finish::Stop
        };
        Ok(infr_server::ChatOutcome {
            finish,
            prompt_tokens: stats.n_prompt.saturating_add(stats.n_cached) as u32,
            cached_prompt_tokens: stats.n_cached as u32,
            completion_tokens: stats.n_gen as u32,
        })
    }
}
