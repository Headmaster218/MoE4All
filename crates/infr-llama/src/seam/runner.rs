//! Backend-generic dense decode runner: builds the agnostic decode [`Graph`] per token/batch and
//! drives it through a [`Backend`]. This is the giant `generate_dense_backend` — the single
//! forward every entry point in `super` (CPU/Vulkan/Metal, one-shot/session/verify/denoise) funnels
//! through. Pure-move split of `seam.rs` — see `super` for the module overview.
use super::sc::{
    build_sc_embt, diffusion_self_cond, DenoiseCache, DenoiseReq, EbReduced, SelfCondWeights,
};
use super::segmented_kv::{PlaneKind, SegmentedKvLayout};
use super::token_delivery::ParallelTokenCallback;
use super::weights::{
    alloc_segmented_plane, AttnW, DeltaW, Dsv4CompressedW, Dsv4CompressorW, Dsv4IndexerW, Dsv4W,
    FfnW, HcTriple, IndexerW, KdaQkvW, KdaW, LayerHcW, LayerW, MixerW, MlaW, MoeSharedW,
    MtpDeltaCkpt, QsaW, QwenHcW, QwenLayerHcW, QwenMtpVerifyBuffers, QwenPleW, SeamKv, SeamWeights,
    SegmentedKvState, SessionStable, TurnRecurrentCkpt,
};
use super::{
    common_prefix_len, e2b_ipl_rows, kv_forces_static, BindWeight, ParallelSampledOutput,
    TurnCheckpoint, WBytes,
};
use crate::pipeline::{ActivationFrame, HostActivationRing, StagePayload};
use crate::seam::TokenEmbd;
use crate::{Config, EngineConfig, GenStats, PerLayerEmbd};
use anyhow::{anyhow, Context, Result as AResult};
use infr_core::backend::{
    Backend, Bindings, Buffer, BufferUsage, ExecutionLookahead, ExecutionStage, Plan,
};
use infr_core::graph::{
    Activation, AttnMask, Dsv4CacheFormat, Graph, HyperGates, MoePrefetchHint, Op, SequenceSpan,
};
use infr_core::tensor::{DType, TensorDesc, TensorId};
use infr_core::WeightSource;
use infr_gguf::Gguf;

fn decode_stages_enabled(be: &dyn Backend, mtp: bool) -> bool {
    // PLE is an optional CPU input, independent of expert storage. The Backend default
    // supplies ordered execution when a device cannot retain a staged forward.
    !mtp && !be.dense_paged()
}

fn execute_decode_stages(
    be: &dyn Backend,
    use_stages: bool,
    first: Option<ExecutionStage<'_>>,
    main: ExecutionStage<'_>,
    input_ready: &mut dyn FnMut(usize) -> infr_core::error::Result<()>,
    next: Option<(&dyn Plan, &Bindings, &[usize])>,
    next_stages: Option<ExecutionLookahead<'_>>,
) -> infr_core::error::Result<()> {
    match first {
        Some(first) if use_stages => {
            let stages = [first, main];
            if let Some(next) = next_stages.filter(|next| next.stages.len() == stages.len()) {
                be.execute_staged_lookahead(&stages, input_ready, Some(next))
            } else {
                be.execute_staged(&stages, input_ready, next)
            }
        }
        Some(first) => {
            // MTP retains its separate per-plan boundaries.
            input_ready(0)?;
            be.execute(first.plan, first.bindings)?;
            input_ready(1)?;
            be.execute_with_lookahead(main.plan, main.bindings, next)
        }
        None => {
            input_ready(0)?;
            be.execute_with_lookahead(main.plan, main.bindings, next)
        }
    }
}

/// Shared service token-row boundary, reached from ParallelSeam::run_token_group through
/// generate_dense_vulkan_parallel_sampled_session. Full-graph selection happens before this
/// call; only ordinary paged PLE splits enter staged preflight. MTP synchronization keeps its
/// per-plan boundaries even when it is requested through the per-call hidden-state capture.
#[allow(clippy::too_many_arguments)]
fn execute_parallel_token_forward(
    be: &dyn Backend,
    has_ple: bool,
    mtp: bool,
    first: Option<ExecutionStage<'_>>,
    main: ExecutionStage<'_>,
    input_ready: &mut dyn FnMut(usize) -> infr_core::error::Result<()>,
    next: Option<(&dyn Plan, &Bindings, &[usize])>,
    next_stages: Option<ExecutionLookahead<'_>>,
) -> infr_core::error::Result<()> {
    let staged_ple = has_ple && decode_stages_enabled(be, mtp);
    execute_decode_stages(be, staged_ple, first, main, input_ready, next, next_stages)
}

#[cfg(test)]
mod stage_tests;

mod device_decode;

/// Immediate consumer for Qwen3.8 target hidden rows produced by ordinary Prefill. The buffer is
/// borrowed only for this call, so implementations must finish any device work before returning.
/// Keeping the hook device-facing lets MTP prime reuse the normal Prefill graph without downloading
/// the four-stream residual to the host.
pub(crate) trait MtpPrefillHiddenSink {
    fn consume(
        &mut self,
        be: &dyn Backend,
        tokens: &[u32],
        target_hidden: &dyn Buffer,
        start_pos: usize,
        mrope: Option<&crate::seam::MropePlan>,
        shared: crate::mtp::SharedWeights<'_>,
    ) -> AResult<()>;
}

fn prefill_chunk_end(
    start: usize,
    end: usize,
    rows: usize,
    checkpoint_boundaries: &[Option<usize>; super::TURN_CHECKPOINT_COUNT],
) -> usize {
    let natural_end = start.saturating_add(rows).min(end);
    checkpoint_boundaries
        .iter()
        .flatten()
        .copied()
        .filter(|&boundary| start < boundary && boundary < natural_end)
        .min()
        .unwrap_or(natural_end)
}

fn prefill_runtime_candidates(
    c: &Config,
    ec: &EngineConfig,
    caps: &infr_core::backend::Capabilities,
    max_ctx: usize,
    target: usize,
    ring: bool,
    max_rows: usize,
    k_fmt: DType,
    v_fmt: DType,
) -> Vec<(usize, u64)> {
    let mut rows = vec![max_rows];
    if !super::user_pinned_ubatch(ec) {
        rows.extend(super::ubatch_fallbacks_below(max_rows));
    }
    rows.into_iter()
        .map(|rows| {
            // Only remove unused QSA width; preserve the other context-priced scratch and pads.
            let reserve = super::runtime_reserve_at(c, caps, max_ctx, ring, rows, k_fmt, v_fmt)
                .saturating_sub(super::qsa_indexer_scratch_bytes(c, max_ctx, rows))
                .saturating_add(super::qsa_indexer_scratch_bytes(
                    c,
                    target.min(max_ctx),
                    rows,
                ));
            (rows, reserve)
        })
        .collect()
}

fn prefill_uses_layer_ring(c: &Config, remaining: usize, ubatch: usize) -> bool {
    c.moe.as_ref().is_some_and(|moe| {
        remaining.min(ubatch).saturating_mul(moe.n_used) >= 3usize.saturating_mul(moe.n_expert)
    })
}

/// One immutable decision per layer, shared by upload, streaming groups and graph handles.
/// Mixed quantization or a routed-only layer must not disable another layer's legal fusion.
pub(crate) fn fuse_gu_decision(combined_gu: bool, g: &Gguf, c: &Config) -> Vec<bool> {
    (0..c.n_layer)
        .map(|l| {
            let dt = |s: &str| {
                let name = format!("blk.{l}.{s}");
                g.tensors().iter().find(|t| t.name == name).map(|t| t.dtype)
            };
            combined_gu && matching_projection_dtypes(&[dt("ffn_gate.weight"), dt("ffn_up.weight")])
        })
        .collect()
}

fn matching_projection_dtypes(dtypes: &[Option<DType>]) -> bool {
    dtypes
        .first()
        .is_some_and(|first| first.is_some() && dtypes.iter().all(|d| d == first))
}

/// Combined QKV per layer. Interleaved query/output-gate layouts keep their dedicated path.
/// Decode retains offset GEMVs; only Prefill uses the wide projection and split copies.
pub(crate) fn fuse_qkv_decision(
    combined_gu: bool,
    g: &Gguf,
    c: &Config,
    ec: &EngineConfig,
) -> Vec<bool> {
    (0..c.n_layer)
        .map(|l| {
            let dt = |s: &str| {
                let name = format!("blk.{l}.{s}");
                g.tensors().iter().find(|t| t.name == name).map(|t| t.dtype)
            };
            let q = dt("attn_q.weight");
            combined_gu
                && ec.kernels.qkv_fuse
                && !c.attn_out_gate
                && matching_projection_dtypes(&[q, dt("attn_k.weight"), dt("attn_v.weight")])
                && q.is_some_and(|d| {
                    infr_vulkan::linear::native_dense_supported(d) && d != DType::F16
                })
                && c.layer_head_dim(l) == c.head_dim
                && c.layer_n_kv(l) == c.n_kv
                && c.has_own_kv(l)
        })
        .collect()
}

/// Qwen3.8 QSA prepare fusion eligibility. The query and raw-key projections share one native
/// weight only when every QSA layer uses the same dtype for both tensors. Keeping this decision
/// session-wide makes the upload order and graph handles deterministic. The feature remains an
/// explicit A/B candidate until model-level throughput and token-identity validation are run.
fn qsa_prepare_pair_supported(query: Option<DType>, key: Option<DType>) -> bool {
    query.is_some()
        && query == key
        && query.is_some_and(infr_vulkan::linear::native_dense_supported)
}

fn fuse_qsa_prepare_decision(
    backend_support: bool,
    g: &Gguf,
    c: &Config,
    ec: &EngineConfig,
) -> bool {
    let mut layers = (0..c.n_layer).filter(|&l| c.is_qwen_hybrid_attn_layer(l));
    c.qwen4exp
        && backend_support
        && ec.kernels.vulkan.qsa_prepare_fused
        && layers.clone().next().is_some()
        && layers.all(|l| {
            let dtype = |suffix: &str| {
                let name = format!("blk.{l}.{suffix}");
                g.tensors().iter().find(|t| t.name == name).map(|t| t.dtype)
            };
            qsa_prepare_pair_supported(
                dtype("indexer.q_proj.weight"),
                dtype("indexer.k_proj.weight"),
            )
        })
}

/// Session-wide projection eligibility: keep the old F32 policy and independently gate Q8_0
/// by backend support and the measured dimensions. No model-name or architecture matching.
fn fuse_delta_ab_pairs_supported(
    enabled: bool,
    caps: &infr_core::backend::Capabilities,
    in_f: usize,
    out_f: usize,
    pairs: impl IntoIterator<Item = (Option<DType>, Option<DType>)>,
) -> bool {
    if !enabled || !(caps.linear_pair_f32 || caps.linear_pair_q8) {
        return false;
    }
    let mut found = false;
    for pair in pairs {
        match pair {
            (None, None) => {}
            (Some(DType::F32), Some(DType::F32)) if caps.linear_pair_f32 => found = true,
            (Some(DType::Q8_0), Some(DType::Q8_0))
                if caps.linear_pair_q8 && in_f == 2560 && out_f == 48 =>
            {
                found = true;
            }
            _ => return false,
        }
    }
    found
}

fn fuse_delta_ab_decision(
    caps: &infr_core::backend::Capabilities,
    g: &Gguf,
    c: &Config,
    ec: &EngineConfig,
) -> bool {
    let dtype = |layer: usize, suffix: &str| {
        let name = format!("blk.{layer}.{suffix}");
        g.tensors().iter().find(|t| t.name == name).map(|t| t.dtype)
    };
    fuse_delta_ab_pairs_supported(
        ec.kernels.delta_ab_fuse,
        caps,
        c.n_embd,
        c.q35_num_v_heads(),
        (0..c.n_layer).map(|layer| {
            (
                dtype(layer, "ssm_alpha.weight"),
                dtype(layer, "ssm_beta.weight"),
            )
        }),
    )
}

// Session eligibility already validated capabilities, dtypes and the Q8 shape. Preserve the
// original F32 row policy; multi-row Q8 must keep the original two Linear graph nodes.
fn delta_ab_pair_for_batch(fuse: bool, batch: usize, weight_dtype: DType) -> bool {
    fuse && (batch == 1 || weight_dtype == DType::F32)
}

/// Ling KDA normally uploads Q/K/V as one fused projection. The official Tiny Q4_K_M GGUF uses
/// Q4_K for Q/K and Q6_K for V; preserve both native formats by splitting only that layout into a
/// fused Q/K projection plus V. Q and K must still match because their packed two-bank fast path is
/// the compatibility boundary implemented below.
fn kda_qkv_is_fused(g: &Gguf, layer: usize) -> AResult<bool> {
    let dtype = |suffix: &str| {
        let name = format!("blk.{layer}.{suffix}");
        g.tensors()
            .iter()
            .find(|t| t.name == name)
            .map(|t| t.dtype)
            .ok_or_else(|| anyhow!("tensor not found: {name}"))
    };
    let q = dtype("attn_q.weight")?;
    let k = dtype("attn_k.weight")?;
    let v = dtype("attn_v.weight")?;
    if q != k {
        return Err(anyhow!(
            "Ling KDA layer {layer} requires matching Q/K dtypes, got {q:?} and {k:?}"
        ));
    }
    Ok(q == v)
}

/// Ling Flash GGUFs use `ssm_{f,g}.weight`; the official Tiny converter emits
/// `ssm_{f,g}_a.weight` for the same projection shapes. Resolve the compatibility alias without
/// changing the graph's weight order.
fn kda_projection_name(g: &Gguf, layer: usize, primary: &str, tiny_alias: &str) -> AResult<String> {
    for suffix in [primary, tiny_alias] {
        let name = format!("blk.{layer}.{suffix}");
        if g.tensors().iter().any(|t| t.name == name) {
            return Ok(name);
        }
    }
    Err(anyhow!(
        "tensor not found: blk.{layer}.{{{primary},{tiny_alias}}}"
    ))
}

/// Range-check externally-supplied token ids against the vocabulary BEFORE they index the
/// embedding table (`tok as usize * n_embd`). An out-of-vocab id would otherwise slice the table
/// out of bounds and panic; surface a clean error instead. Only caller-supplied ids (prompt,
/// denoise canvas) can be arbitrary — generated ids are always sampling/grammar-bounded to
/// `< vocab`, so the decode loop never needs this.
fn validate_token_ids(ids: &[u32], vocab: usize) -> AResult<()> {
    if let Some(&bad) = ids.iter().find(|&&t| t as usize >= vocab) {
        return Err(anyhow!(
            "token id {bad} out of range for vocab size {vocab}"
        ));
    }
    Ok(())
}

/// Which prompt/generated tokens' KV rows are materialized (resident) after a generation turn —
/// the token list recorded in `SeamKv::cached` for the next turn's prefix diff.
///
/// `cur` is the fed-token stream (`prompt` followed by the generated tokens; `cur[pos]` is the
/// token fed at absolute sequence position `pos`). `last_written` is the highest position whose
/// KV row was actually WRITTEN by a kept token this turn — `None` when nothing was fed (an empty
/// prompt, or a `max_new == 0` single-token prompt whose only token is the un-fed frontier).
///
/// Excluded by construction: the final sampled token (pushed to `out` but never fed back, so its
/// KV row does not exist), the `max_new == 0` frontier token (the decode loop breaks before
/// feeding it), and any grammar-forced tokens queued past the frontier that a break left un-fed.
/// Recording any of those would make the next turn's prefix reuse (`common_prefix_len == plen`,
/// `start = plen`) attend a stale/zero KV row and corrupt the output. Kept identical to the old
/// `prompt ++ out[..out.len()-1]` teardown on every run where that was already correct.
fn resident_after_gen(cur: &[u32], last_written: Option<usize>) -> Vec<u32> {
    match last_written {
        Some(p) => cur[..(p + 1).min(cur.len())].to_vec(),
        None => Vec::new(),
    }
}

fn lm_head_sampling_input(
    graph: &mut Graph,
    hidden: TensorId,
    batch: usize,
    logits_rows: usize,
    dim: usize,
) -> TensorId {
    assert!(logits_rows > 0 && logits_rows <= batch);
    if logits_rows == batch {
        return hidden;
    }
    // Prefill rows come first; only the contiguous sampling suffix belongs to the LM head.
    let suffix = graph.internal(TensorDesc::new(vec![logits_rows * dim], DType::F32));
    graph.push(Op::Copy {
        src: hidden,
        src_off: ((batch - logits_rows) * dim) as u32,
        dst: suffix,
        dst_off: 0,
        n: (logits_rows * dim) as u32,
    });
    suffix
}

fn parallel_lm_head_target(
    graph: &mut Graph,
    output: TensorId,
    rows: usize,
    vocab: usize,
    independent: bool,
) -> TensorId {
    if independent && rows > 4 {
        // Wide LM heads may use a 64-row tiled GEMM from five lanes onwards. Declare its
        // row geometry so the backend reserves padding before expert LUTs become frozen,
        // rather than allocating a large transient at the end of an already-pinned graph.
        graph.internal(TensorDesc::new(vec![rows, vocab], DType::F32))
    } else {
        output
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum ResidentFullGraphModel {
    /// The model has no host-produced data between L0 and L1, so Decode can enter the resident
    /// backend as one uninterrupted graph at every context length.
    NoHostInterlock,
    /// Host-gathered PLE input makes the automatic overlap choice context-sensitive.
    /// Preserve the existing short-context policy independently of model geometry.
    PleInterlock,
}

fn model_lookup_width(c: &Config) -> usize {
    if let Some(e) = c.deepseek41.as_ref().and_then(|l| l.engram.as_ref()) {
        e.layers.len() * e.heads_per_layer() * e.head_dim
    } else if c.qwen4exp {
        (c.ple_ngram_size - 1) * c.ple_heads_per_ngram * c.ple_head_dim
    } else {
        0
    }
}

fn submit_model_lookup(
    worker: &super::ple::PleWorker,
    c: &Config,
    tokens: &[u32],
    start: usize,
    rows: usize,
    mm: Option<&super::MropePlan>,
) -> AResult<super::ple::PleTicket> {
    if let Some(e) = c.deepseek41.as_ref().and_then(|l| l.engram.as_ref()) {
        worker.submit_engram(e, tokens, start, rows, mm)
    } else {
        worker.submit_range(tokens, start, rows, c.ple_ngram_size)
    }
}

fn resident_full_graph_model(c: &Config) -> Option<ResidentFullGraphModel> {
    c.moe.as_ref()?;
    if c.n_layer <= 1 {
        return None;
    }
    if (0..c.n_layer).any(|layer| c.is_ple_layer(layer)) {
        Some(ResidentFullGraphModel::PleInterlock)
    } else {
        Some(ResidentFullGraphModel::NoHostInterlock)
    }
}

fn resident_auto_submit_layers(
    c: &Config,
    full_graph: bool,
    context_tokens: usize,
    lanes: usize,
) -> usize {
    match resident_full_graph_model(c) {
        // Matched A/B favored two-layer lookahead for a single Qwen35 lane, while two active
        // lanes were neutral-to-negative. Full-graph execution remains enabled for both.
        Some(ResidentFullGraphModel::NoHostInterlock) if c.qwen35 && full_graph && lanes == 1 => 2,
        Some(ResidentFullGraphModel::PleInterlock) if context_tokens > 96 * 1024 => 2,
        _ => 1,
    }
}

fn resident_full_graph_decode(
    c: &Config,
    ec: &EngineConfig,
    backend: &str,
    lanes: usize,
    sample_from: usize,
    capture_hidden: bool,
    multimodal: bool,
    context_tokens: usize,
) -> bool {
    let Some(model) = resident_full_graph_model(c) else {
        return false;
    };
    let automatic = match model {
        ResidentFullGraphModel::NoHostInterlock => true,
        ResidentFullGraphModel::PleInterlock => context_tokens <= 96 * 1024,
    };
    ec.kernels
        .vulkan
        .decode_gpu_resident_full_graph
        .unwrap_or(automatic)
        && ec.kernels.vulkan.decode_gpu_resident
        && backend == "vulkan"
        && (1..=infr_vulkan::GPU_RESIDENT_MAX_ROWS).contains(&lanes)
        && sample_from == 0
        && !capture_hidden
        && !multimodal
        && !ec.spec.mtp
        && !ec.paging.expert_prefetch
        && ec.kernels.vulkan.cpu_miss_threads == 0
}

fn sampling_suffix_start(positions: &[usize], prompt_ends: &[usize]) -> AResult<usize> {
    if positions.len() != prompt_ends.len() {
        return Err(anyhow!(
            "parallel token step has {} positions and {} prompt ends",
            positions.len(),
            prompt_ends.len()
        ));
    }
    let start = positions
        .iter()
        .zip(prompt_ends)
        .position(|(&position, &end)| position + 1 >= end)
        .unwrap_or(positions.len());
    if positions[start..]
        .iter()
        .zip(&prompt_ends[start..])
        .any(|(&position, &end)| position + 1 < end)
    {
        return Err(anyhow!(
            "parallel token sampling rows are not a contiguous suffix"
        ));
    }
    Ok(start)
}

fn command_ahead_cohort_ready(positions: &[usize], prompt_ends: &[usize]) -> bool {
    (1..=infr_core::backend::MAX_DECODE_ROWS).contains(&positions.len())
        && positions.len() == prompt_ends.len()
        && positions.iter().zip(prompt_ends).all(|(&position, &end)| {
            position < u32::MAX as usize && position.checked_add(1).is_some_and(|next| next >= end)
        })
}

fn parallel_decode_should_stop(
    req: Option<&crate::sampling::RequestCtx>,
    stop_batch: bool,
    yield_requested: Option<&std::sync::atomic::AtomicBool>,
) -> bool {
    stop_batch
        || crate::sampling::abort_requested(req)
        || yield_requested
            .is_some_and(|requested| requested.load(std::sync::atomic::Ordering::Acquire))
}

/// Account for sampled ids once, emit no EOS, and resolve all ACKs before another forward.
/// Legacy callbacks keep their per-lane observation/delivery order for MTP and Lookup.
#[allow(clippy::too_many_arguments)]
fn deliver_parallel_token_step(
    cfg: &Config,
    ignore_eos: bool,
    sample_from: usize,
    next: &[u32],
    generated: &mut [Vec<u32>],
    curs: &mut [Vec<u32>],
    reasoning_guards: &mut [crate::sampling::Qwen4ReasoningEosGuard],
    on_token: &mut ParallelTokenCallback<'_>,
    req: Option<&crate::sampling::RequestCtx>,
    yield_requested: Option<&std::sync::atomic::AtomicBool>,
) -> bool {
    let mut visible = [(0usize, 0u32); infr_core::backend::MAX_DECODE_ROWS];
    let mut visible_len = 0;
    let mut stop_batch = false;
    for (row, &token) in next.iter().enumerate() {
        let lane = sample_from + row;
        generated[lane].push(token);
        reasoning_guards[lane].observe(cfg, token);
        let is_eos = !ignore_eos && (cfg.eos_ids.contains(&token) || token == cfg.eos);
        if is_eos {
            stop_batch = true;
            continue;
        }
        match &mut *on_token {
            ParallelTokenCallback::Legacy(deliver) => {
                if deliver(lane, token) {
                    curs[lane].push(token);
                } else {
                    stop_batch = true;
                }
            }
            ParallelTokenCallback::Batch(_) => {
                visible[visible_len] = (lane, token);
                visible_len += 1;
            }
        }
    }
    if let ParallelTokenCallback::Batch(deliver) = on_token {
        if visible_len > 0 {
            let visible = &visible[..visible_len];
            let accepted = deliver(visible);
            for &(lane, token) in visible {
                if accepted[lane] {
                    curs[lane].push(token);
                } else {
                    stop_batch = true;
                }
            }
        }
    }
    parallel_decode_should_stop(req, stop_batch, yield_requested)
}

#[cfg(test)]
#[path = "runner_token_delivery_tests.rs"]
mod token_delivery_tests;

/// Whether a contiguous slice of Qwen IMROPE rows is exactly representable by ordinary 1D RoPE.
/// The Vulkan 1D kernel receives the first position and advances it once per row, so both the
/// selected IMROPE plane and the row-to-row position sequence must agree with that layout.
fn mrope_rows_are_plain_rope(
    positions4: &[i32],
    start: usize,
    rows: usize,
    sections: [u32; 4],
    rope_pairs: usize,
) -> bool {
    let Some(end) = start.checked_add(rows) else {
        return false;
    };
    let Some(values_end) = end.checked_mul(4) else {
        return false;
    };
    if rows == 0 || rope_pairs == 0 || values_end > positions4.len() {
        return false;
    }
    let widths = sections.map(|value| value as usize);
    let section_total = widths.iter().sum::<usize>();
    if section_total == 0 {
        return false;
    }
    let first_t = positions4[start * 4];
    if first_t < 0 {
        return false;
    }
    for row_index in 0..rows {
        let base = (start + row_index) * 4;
        let row = &positions4[base..base + 4];
        let Ok(delta) = i32::try_from(row_index) else {
            return false;
        };
        if first_t.checked_add(delta) != Some(row[0]) {
            return false;
        }
        for pair in 0..rope_pairs {
            let sector = pair % section_total;
            let plane = if sector % 3 == 1 && sector < 3 * widths[1] {
                1
            } else if sector % 3 == 2 && sector < 3 * widths[2] {
                2
            } else if sector % 3 == 0 && sector < 3 * widths[0] {
                0
            } else {
                3
            };
            if row[plane] != row[0] {
                return false;
            }
        }
    }
    true
}

/// Use this fragment's physical/logical pair. A prefix before an image must not inherit the
/// eventual post-image offset; after image Prefill the difference stays fixed through Decode.
fn mrope_kv_position_offset(positions4: &[i32], token: usize) -> Option<i32> {
    let logical = *positions4.get(token.checked_mul(4)?)?;
    i32::try_from(token).ok()?.checked_sub(logical)
}

fn full_mrope_positions(
    plan: Option<&crate::seam::MropePlan>,
    _prompt_len: usize,
    max_ctx: usize,
) -> AResult<Vec<i32>> {
    let mut positions = Vec::with_capacity(max_ctx * 4);
    if let Some(plan) = plan {
        let plan_prompt_len = plan.prompt_pos4.len() / 4;
        if plan.prompt_pos4.len() % 4 != 0 || plan_prompt_len > max_ctx {
            return Err(anyhow!(
                "multimodal position table has {} values but the context holds only {max_ctx} tokens",
                plan.prompt_pos4.len(),
            ));
        }
        positions.extend_from_slice(&plan.prompt_pos4);
        for token in plan_prompt_len..max_ctx {
            let delta = i32::try_from(token - plan_prompt_len)
                .map_err(|_| anyhow!("multimodal context exceeds i32 position range"))?;
            let pos = plan
                .decode_base
                .checked_add(delta)
                .ok_or_else(|| anyhow!("multimodal decode position overflow"))?;
            positions.extend_from_slice(&[pos, pos, pos, 0]);
        }
    } else {
        for token in 0..max_ctx {
            let pos = i32::try_from(token)
                .map_err(|_| anyhow!("text context exceeds i32 position range"))?;
            positions.extend_from_slice(&[pos, pos, pos, 0]);
        }
    }
    Ok(positions)
}

fn mrope_token_position(plan: Option<&crate::seam::MropePlan>, token: usize) -> AResult<i32> {
    Ok(mrope_token_positions4(plan, token)?[0])
}

fn mrope_token_positions4(
    plan: Option<&crate::seam::MropePlan>,
    token: usize,
) -> AResult<[i32; 4]> {
    if plan.is_some_and(|p| p.has_linear_positions()) {
        let p = i32::try_from(token).map_err(|_| anyhow!("linear position overflow"))?;
        return Ok([p, p, p, 0]);
    }
    let Some(plan) = plan else {
        let position = i32::try_from(token).map_err(|_| anyhow!("text position exceeds i32"))?;
        return Ok([position, position, position, 0]);
    };
    let prompt_len = plan.prompt_pos4.len() / 4;
    if token < prompt_len {
        return Ok(plan.prompt_pos4[token * 4..token * 4 + 4]
            .try_into()
            .expect("validated multimodal position row"));
    }
    let delta = i32::try_from(token - prompt_len)
        .map_err(|_| anyhow!("multimodal decode position exceeds i32"))?;
    let position = plan
        .decode_base
        .checked_add(delta)
        .ok_or_else(|| anyhow!("multimodal decode position overflow"))?;
    Ok([position, position, position, 0])
}

fn allocate_parallel_prefill_rows(available: &[usize], ubatch: usize) -> Vec<usize> {
    let mut rows = vec![0; available.len()];
    let mut budget = ubatch.min(available.iter().sum());
    while budget > 0 {
        let active = available
            .iter()
            .zip(&rows)
            .filter(|&(available, used)| available > used)
            .count();
        if active == 0 {
            break;
        }
        let share = budget.div_ceil(active);
        let mut granted = 0;
        for (used, &available) in rows.iter_mut().zip(available) {
            if *used == available || granted == budget {
                continue;
            }
            let take = (available - *used).min(share).min(budget - granted);
            *used += take;
            granted += take;
        }
        debug_assert!(granted > 0);
        budget -= granted;
    }
    rows
}

/// Select the next QSA prefill lane. Large prefills intentionally run to completion one session
/// at a time; decode is not inserted between them because the pager ring and expert residency are
/// rebuilt at the prefill/decode boundary. Keeping one lane here also means prefill never needs the
/// Vulkan independent multi-session attention workspace.
fn parallel_prefill_group(
    cursors: &[usize],
    targets: &[usize],
    qsa_threshold: usize,
) -> Option<(bool, Vec<usize>)> {
    debug_assert_eq!(cursors.len(), targets.len());
    let lane = (0..cursors.len()).find(|&lane| cursors[lane] < targets[lane])?;
    let sparse = cursors[lane].saturating_add(1) > qsa_threshold;
    Some((sparse, vec![lane]))
}

fn parallel_prefill_progress(
    prompt_tokens: usize,
    cached_prompt_tokens: usize,
    context_tokens: usize,
    context_limit: usize,
) -> infr_core::GenerationProgress {
    infr_core::GenerationProgress {
        phase: infr_core::GenerationPhase::Prefill,
        prompt_tokens: prompt_tokens as u64,
        cached_prompt_tokens: cached_prompt_tokens as u64,
        prefill_tokens: context_tokens.saturating_sub(cached_prompt_tokens) as u64,
        completion_tokens: 0,
        context_tokens: context_tokens as u64,
        context_limit: context_limit as u64,
    }
}

fn dense_request_exceeds_capacity(
    prompt_tokens: usize,
    max_new_or_steps: usize,
    context_limit: usize,
    parallel_token_step: bool,
) -> bool {
    !parallel_token_step
        && prompt_tokens
            .saturating_add(max_new_or_steps)
            .saturating_add(1)
            > context_limit
}

/// Return the cached-prefix length only when a recurrent model can safely continue from its
/// existing state. An empty token cache is deliberately NOT reusable: `SeamKv::reset()` clears
/// the token bookkeeping but cannot synchronously clear device-side DeltaNet conv/S buffers, so
/// startup warmup or an explicit session reset may leave dirty recurrent state behind it.
fn recurrent_extension_start(cached: &[u32], prompt: &[u32]) -> Option<usize> {
    if cached.is_empty() {
        return None;
    }
    let pfx = common_prefix_len(cached, prompt);
    (pfx == cached.len() && pfx < prompt.len()).then_some(pfx)
}

#[derive(Clone, Copy)]
pub(crate) struct PreparedParallelPrompt {
    pub(crate) start: usize,
    pub(crate) checkpoint_boundaries: [Option<usize>; super::TURN_CHECKPOINT_COUNT],
}

/// Prepare one recurrent slot for a layer-synchronous prefill cohort. This mirrors the ordinary
/// runner's continuation/checkpoint/reset and SWA rewind rules, but finishes the slot-local
/// transaction before any shared activation batch is built.
fn prepare_parallel_prompt_state(
    be: &dyn Backend,
    c: &Config,
    ec: &EngineConfig,
    kv: &mut SeamKv,
    prompt: &[u32],
    turn_checkpoint: Option<TurnCheckpoint>,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<PreparedParallelPrompt> {
    if c.deepseek4 {
        // Packed compressor/indexer state has a live frontier, not an arbitrary rewindable
        // token LCP. A changed prompt must rebuild it before using this same runtime slot.
        let start = recurrent_extension_start(&kv.cached, prompt).unwrap_or(0);
        if start == 0 {
            let zeros = vec![0u8; 4 * 1024 * 1024];
            for layer in (0..c.n_layer).filter(|&layer| kv.owns_layer(layer)) {
                for buffer in [&kv.kbufs[layer], &kv.vbufs[layer]] {
                    for offset in (0..buffer.len_bytes()).step_by(zeros.len()) {
                        let bytes = zeros.len().min(buffer.len_bytes() - offset);
                        be.upload_range(buffer.as_ref(), offset, &zeros[..bytes])
                            .map_err(|error| anyhow!("reset packed runtime state: {error}"))?;
                    }
                }
            }
        }
        kv.cached.truncate(start);
        return Ok(PreparedParallelPrompt {
            start,
            checkpoint_boundaries: [None; super::TURN_CHECKPOINT_COUNT],
        });
    }
    let recurrent_model = c.qwen35 || c.qwen4exp || c.bailingmoe3;
    let live_turn_start = recurrent_model
        .then(|| recurrent_extension_start(&kv.cached, prompt))
        .flatten();
    let restored_turn_start = if recurrent_model && live_turn_start.is_none() {
        let _gp = req.and_then(|request| request.gate_pass());
        kv.restore_turn_recurrent(be, prompt)?
    } else {
        None
    };
    let mut start = if recurrent_model {
        if let Some(prefix) = live_turn_start.or(restored_turn_start) {
            prefix
        } else {
            for layer in 0..c.n_layer {
                if kv.owns_layer(layer) && c.is_recurrent_layer(layer) {
                    be.upload(
                        kv.kbufs[layer].as_ref(),
                        &vec![0; kv.kbufs[layer].len_bytes()],
                    )
                    .map_err(|error| anyhow!("{error}"))?;
                    be.upload(
                        kv.vbufs[layer].as_ref(),
                        &vec![0; kv.vbufs[layer].len_bytes()],
                    )
                    .map_err(|error| anyhow!("{error}"))?;
                }
            }
            if let Some(state) = kv.ple_state_buf.as_ref() {
                let zeros = vec![0u8; state.len_bytes()];
                be.upload(state.as_ref(), &zeros)
                    .map_err(|error| anyhow!("{error}"))?;
            }
            for checkpoint in kv.turn_recurrent_ckpts.iter_mut().flatten() {
                checkpoint.invalidate();
            }
            kv.cached.clear();
            0
        }
    } else {
        common_prefix_len(&kv.cached, prompt).min(prompt.len().saturating_sub(1))
    };

    if kv.kv_ring && start > 0 && start < kv.cached.len() {
        let safe = (0..c.n_layer)
            .filter(|&layer| c.is_swa_layer(layer))
            .map(|layer| crate::seam::kv_rows(c, layer, kv.max_ctx, true, ec))
            .filter(|&rows| rows < kv.max_ctx)
            .all(|rows| {
                let live_from = kv.cached.len().saturating_sub(rows);
                start.saturating_sub(c.swa_window) >= live_from
            });
        if !safe {
            start = 0;
        }
    }

    let mut checkpoint_boundaries = [None; super::TURN_CHECKPOINT_COUNT];
    if let Some(checkpoint) = turn_checkpoint {
        for (index, boundary) in checkpoint.boundaries().into_iter().enumerate() {
            let boundary = boundary.filter(|&boundary| {
                recurrent_model
                    && boundary > start
                    && boundary < prompt.len()
                    && boundary <= kv.max_ctx
            });
            checkpoint_boundaries[index] = boundary;
            if let Some(boundary) = boundary {
                TurnRecurrentCkpt::begin(
                    &mut kv.turn_recurrent_ckpts[index],
                    be,
                    c,
                    &kv.kbufs,
                    &kv.vbufs,
                    kv.ple_state_buf.as_deref(),
                    &prompt[..boundary],
                )?;
            }
        }
    }
    kv.cached.truncate(start);
    Ok(PreparedParallelPrompt {
        start,
        checkpoint_boundaries,
    })
}

/// Reconcile one checked-out Qwen3.8 slot with a new prompt before the scheduler chooses between
/// token-step prefill and the streaming prefill ring. Keeping this transaction outside either
/// execution primitive makes the 96-token policy depend on the real post-restore KV frontier.
pub(crate) fn prepare_parallel_prompt(
    be: &dyn Backend,
    c: &Config,
    ec: &EngineConfig,
    kv: &mut SeamKv,
    prompt: &[u32],
    turn_checkpoint: Option<TurnCheckpoint>,
) -> AResult<PreparedParallelPrompt> {
    prepare_parallel_prompt_state(be, c, ec, kv, prompt, turn_checkpoint, None)
}

/// Bind the per-layer IO + weights shared by EVERY decode/prefill/verify/denoise execution: the
/// gemma4 `rope_freqs` Input (when present), each layer's K/V cache pair, and the flat weight list
/// (declaration == upload order). Extracted so the four bind sites (denoise, verify, record-once,
/// per-token) can never drift — a forgotten bind here (e.g. `rope_freqs`) is a live unbound-Input
/// panic at execute. The caller still binds the per-site pieces (hidden/tok_ids, positions,
/// logits, sampling/h-tap/ipl/SC handles).
#[allow(clippy::type_complexity)]
fn bind_layer_io<'a>(
    b: &mut Bindings<'a>,
    h: &DecodeHandles,
    n_layer: usize,
    rf_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    yff_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    kbufs: &'a [Box<dyn Buffer>],
    vbufs: &'a [Box<dyn Buffer>],
    qsa_kbufs: &'a [Option<Box<dyn Buffer>>],
    qsa_cbufs: &'a [Option<Box<dyn Buffer>>],
    mrope_history_buf: &'a Option<std::sync::Arc<dyn Buffer>>,
    wbufs: &'a [Box<dyn Buffer>],
    qwen_wide_buf: &'a Option<Box<dyn Buffer>>,
    ple_embd_buf: &'a Option<Box<dyn Buffer>>,
    ple_state_buf: &'a Option<Box<dyn Buffer>>,
) {
    if let (Some(rid), Some((rb, _))) = (h.rope_freqs, rf_buf) {
        b.bind(rid, rb.as_ref());
    }
    if let (Some(yid), Some((yb, _))) = (h.yarn_ff, yff_buf) {
        b.bind(yid, yb.as_ref());
    }
    if let (Some(id), Some(buf)) = (h.mrope_history, mrope_history_buf) {
        b.bind(id, buf.as_ref());
    }
    for l in 0..n_layer {
        b.bind(h.k_cache[l], kbufs[l].as_ref());
        b.bind(h.v_cache[l], vbufs[l].as_ref());
        if let (Some(id), Some(buf)) = (h.qsa_k_cache[l], &qsa_kbufs[l]) {
            b.bind(id, buf.as_ref());
        }
        if let (Some(id), Some(buf)) = (h.qsa_block_cache[l], &qsa_cbufs[l]) {
            b.bind(id, buf.as_ref());
        }
    }
    for (i, wid) in h.weights.iter().enumerate() {
        b.bind(*wid, wbufs[i].as_ref());
    }
    if let (Some(id), Some(buf)) = (h.qwen_wide, qwen_wide_buf) {
        b.bind(id, buf.as_ref());
    }
    if let (Some(id), Some(buf)) = (h.ple_embd, ple_embd_buf) {
        b.bind(id, buf.as_ref());
    }
    if let (Some(id), Some(buf)) = (h.ple_state, ple_state_buf) {
        b.bind(id, buf.as_ref());
    }
}

fn bind_mtp_recurrent_traces<'a>(
    b: &mut Bindings<'a>,
    h: &DecodeHandles,
    checkpoint: &'a Option<MtpDeltaCkpt>,
) {
    let Some(checkpoint) = checkpoint.as_ref() else {
        debug_assert!(h.mtp_k_trace.iter().all(Option::is_none));
        debug_assert!(h.mtp_v_trace.iter().all(Option::is_none));
        debug_assert!(h.mtp_ple_trace.is_none());
        return;
    };
    for (i, &layer) in checkpoint.layers.iter().enumerate() {
        if let Some(id) = h.mtp_k_trace[layer] {
            b.bind(id, checkpoint.trace_kbufs[i].as_ref());
        }
        if let Some(id) = h.mtp_v_trace[layer] {
            b.bind(id, checkpoint.trace_vbufs[i].as_ref());
        }
    }
    if let (Some(id), Some(buffer)) = (h.mtp_ple_trace, checkpoint.trace_ple_state.as_deref()) {
        b.bind(id, buffer);
    }
}

#[allow(clippy::too_many_arguments)]
fn bind_parallel_layer_io<'a>(
    b: &mut Bindings<'a>,
    h: &DecodeHandles,
    n_layer: usize,
    rf_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    yff_buf: &'a Option<(Box<dyn Buffer>, usize)>,
    kbufs: &'a [Box<dyn Buffer>],
    vbufs: &'a [Box<dyn Buffer>],
    qsa_kbufs: &'a [Option<Box<dyn Buffer>>],
    qsa_cbufs: &'a [Option<Box<dyn Buffer>>],
    mrope_history_buf: &'a Option<std::sync::Arc<dyn Buffer>>,
    peer_mrope_history_bufs: Option<&'a [Box<dyn Buffer>]>,
    wbufs: &'a [Box<dyn Buffer>],
    primary_wide: &'a Option<Box<dyn Buffer>>,
    primary_ple_embd: &'a Option<Box<dyn Buffer>>,
    primary_ple_state: &'a Option<Box<dyn Buffer>>,
    wide: Option<&'a dyn Buffer>,
    ple_embd: Option<&'a dyn Buffer>,
    peers: &'a [SeamKv],
    lane_indices: Option<&[usize]>,
    independent_rows: bool,
) {
    bind_layer_io(
        b,
        h,
        n_layer,
        rf_buf,
        yff_buf,
        kbufs,
        vbufs,
        qsa_kbufs,
        qsa_cbufs,
        mrope_history_buf,
        wbufs,
        primary_wide,
        primary_ple_embd,
        primary_ple_state,
    );
    if let (Some(id), Some(buf)) = (h.qwen_wide, wide) {
        b.bind(id, buf);
    }
    if let (Some(id), Some(buf)) = (h.ple_embd, ple_embd) {
        b.bind(id, buf);
    }
    let all_lanes;
    let lanes = if let Some(indices) = lane_indices {
        indices
    } else {
        all_lanes = (0..peers.len() + 1).collect::<Vec<_>>();
        &all_lanes
    };
    if !independent_rows {
        assert_eq!(
            lanes.len(),
            1,
            "a shared-row binding requires exactly one sequence lane"
        );
    }
    if let (Some(id), Some(peer_buffers)) = (h.mrope_history, peer_mrope_history_bufs) {
        assert_eq!(
            peer_buffers.len(),
            peers.len(),
            "each peer lane needs one MRoPE history buffer"
        );
        let rows = lanes
            .iter()
            .map(|&lane| {
                if lane == 0 {
                    mrope_history_buf
                        .as_deref()
                        .expect("MRoPE handle requires primary history")
                } else {
                    peer_buffers[lane - 1].as_ref()
                }
            })
            .collect::<Vec<_>>();
        if independent_rows {
            b.bind_rows(id, rows);
        } else {
            b.bind(id, rows[0]);
        }
    }
    for layer in 0..n_layer {
        let mut k_rows: Vec<&dyn Buffer> = Vec::with_capacity(lanes.len());
        let mut v_rows: Vec<&dyn Buffer> = Vec::with_capacity(lanes.len());
        for &lane in lanes {
            if lane == 0 {
                k_rows.push(kbufs[layer].as_ref());
                v_rows.push(vbufs[layer].as_ref());
            } else {
                k_rows.push(peers[lane - 1].kbufs[layer].as_ref());
                v_rows.push(peers[lane - 1].vbufs[layer].as_ref());
            }
        }
        if independent_rows {
            b.bind_rows(h.k_cache[layer], k_rows);
            b.bind_rows(h.v_cache[layer], v_rows);
        } else {
            b.bind(h.k_cache[layer], k_rows[0]);
            b.bind(h.v_cache[layer], v_rows[0]);
        }

        if let Some(id) = h.qsa_k_cache[layer] {
            let mut rows: Vec<&dyn Buffer> = Vec::with_capacity(lanes.len());
            for &lane in lanes {
                rows.push(if lane == 0 {
                    qsa_kbufs[layer]
                        .as_deref()
                        .expect("QSA handle requires primary raw cache")
                } else {
                    peers[lane - 1].qsa_kbufs[layer]
                        .as_deref()
                        .expect("QSA handle requires peer raw cache")
                });
            }
            if independent_rows {
                b.bind_rows(id, rows);
            } else {
                b.bind(id, rows[0]);
            }
        }
        if let Some(id) = h.qsa_block_cache[layer] {
            let mut rows: Vec<&dyn Buffer> = Vec::with_capacity(lanes.len());
            for &lane in lanes {
                rows.push(if lane == 0 {
                    qsa_cbufs[layer]
                        .as_deref()
                        .expect("QSA handle requires primary block cache")
                } else {
                    peers[lane - 1].qsa_cbufs[layer]
                        .as_deref()
                        .expect("QSA handle requires peer block cache")
                });
            }
            if independent_rows {
                b.bind_rows(id, rows);
            } else {
                b.bind(id, rows[0]);
            }
        }
    }
    if let Some(id) = h.ple_state {
        let mut rows: Vec<&dyn Buffer> = Vec::with_capacity(lanes.len());
        for &lane in lanes {
            rows.push(if lane == 0 {
                primary_ple_state
                    .as_deref()
                    .expect("PLE handle requires primary state")
            } else {
                peers[lane - 1]
                    .ple_state_buf
                    .as_deref()
                    .expect("PLE handle requires peer state")
            });
        }
        if independent_rows {
            b.bind_rows(id, rows);
        } else {
            b.bind(id, rows[0]);
        }
    }
}

/// Compute the [`SessionStable`] derivations — the per-layer tensor scans + real `load_tensor_dequant`s
/// that are pure in `(backend caps, gguf, config, env)`. Run ONCE at cold session init (the result
/// is stashed in `SeamKv` and reused via `Arc` on warm calls / forks) instead of every request.
fn session_stable(
    be: &dyn Backend,
    g: &Gguf,
    c: &Config,
    ec: &EngineConfig,
) -> AResult<SessionStable> {
    // Capabilities are a per-backend invariant; query ONCE (each call clones an owned struct with a
    // heap `String name`) and read fields off the cached copy — this function otherwise queried the
    // backend 8× per build.
    let caps = be.capabilities();
    // Per-layer presence of an explicit V projection. gemma4 full-attention layers omit it (V = the
    // raw K projection); every layer of every other model has one.
    let has_wv: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            g.tensors()
                .iter()
                .any(|t| t.name == format!("blk.{l}.attn_v.weight"))
        })
        .collect();
    // gemma4 per-layer output scale (`layer_output_scale.weight`, a single scalar multiplying the
    // layer output before the next layer). Read host-side; applied as an `Op::Scale`. diffusion-
    // gemma ships TWO per-layer scalars (encoder for the prompt, decoder for the canvas); Phase 1
    // is the encoder-only causal prefill, so it reads `enc_layer_output_scale` — the decoder
    // scalar is unused until the canvas denoise graph (Phase 2+).
    let out_scale_name = if c.diffusion_gemma {
        "enc_layer_output_scale"
    } else {
        "layer_output_scale"
    };
    let out_scale: Vec<Option<f32>> = (0..c.n_layer)
        .map(|l| {
            let name = format!("blk.{l}.{out_scale_name}.weight");
            if g.tensors().iter().any(|t| t.name == name) {
                crate::load_tensor_dequant(g, &name)
                    .ok()
                    .and_then(|(v, _)| v.first().copied())
            } else {
                None
            }
        })
        .collect();
    // diffusion-gemma's DECODER per-layer scalar (`layer_output_scale`, the canvas-denoise twin
    // of `out_scale`'s encoder-named array above) — read unconditionally alongside it (both are
    // tiny [1]-tensors, negligible host cost) so the denoise graph (`build`'s `denoise` flag) can
    // select it without re-deriving the name. `None`/empty for every non-diffusion-gemma model
    // (never read there).
    let dec_out_scale: Vec<Option<f32>> = (0..c.n_layer)
        .map(|l| {
            let name = format!("blk.{l}.layer_output_scale.weight");
            if g.tensors().iter().any(|t| t.name == name) {
                crate::load_tensor_dequant(g, &name)
                    .ok()
                    .and_then(|(v, _)| v.first().copied())
            } else {
                None
            }
        })
        .collect();
    // gemma4 proportional-RoPE frequency divisors (`rope_freqs.weight`, `[rope_dim/2]`): applied on
    // full-attention layers only (SWA layers use plain RoPE). Bound as a per-step f32 Input.
    let rope_freqs: Option<Vec<f32>> =
        if c.gemma4 && g.tensors().iter().any(|t| t.name == "rope_freqs.weight") {
            Some(crate::load_tensor_dequant(g, "rope_freqs.weight").map(|(v, _)| v)?)
        } else {
            None
        };
    // DeepSeek V2+ YaRN per-pair frequency divisors (`qk_rope_dim/2` floats): the full
    // long-context ramp of `freq_scale = 1/factor` toward 1.0 below `corr_dim`, activated by
    // `rope.scaling.type == "yarn"` in the GGUF. Ported from llama.cpp's `ggml_rope_yarn`
    // (ggml/src/ggml-cpu/ops.cpp) with `yarn_ext_factor = 1.0` (llama-context.cpp) — the FULL
    // ramp applies at EVERY context length, not just past `n_ctx_train`. The ramp's `n_ctx_orig`
    // is `rope.scaling.original_context_length` (4096 for V2-Lite) — NOT `n_ctx_train`, which
    // this GGUF inflates to 163840. Bound as a per-step f32 Input exactly like `rope_freqs`.
    // `None` = plain rope (non-yarn models).
    let yarn_dim = if c.deepseek4 {
        c.rope_dim
    } else {
        c.qk_rope_dim
    };
    let yarn_theta = if c.deepseek4 {
        c.compress_rope_theta
    } else {
        c.rope_theta
    };
    let yarn_ff: Option<Vec<f32>> = if c.rope_scaling_yarn && yarn_dim > 0 {
        let n_rot = yarn_dim as f32;
        let n_ctx_orig = c.rope_scaling_orig_ctx as f32;
        let freq_scale = 1.0 / c.rope_scaling_factor;
        // corr_dim(n_rot): the dim below which the ramp is fully active — `ggml_rope_yarn_corr_dim`.
        let corr = |nr: f32| {
            n_rot * (n_ctx_orig / (nr * std::f32::consts::TAU)).ln() / (2.0 * yarn_theta.ln())
        };
        // The two ramp corners are `beta_fast`/`beta_slow` (`ggml_rope_yarn_corr_dims`), read
        // from the GGUF — V2-Lite happens to carry llama.cpp's own defaults.
        let start = (corr(c.rope_yarn_beta_fast).floor() as i64).clamp(0, (n_rot as i64) - 1);
        let end = (corr(c.rope_yarn_beta_slow).ceil() as i64).clamp(0, (n_rot as i64) - 1);
        let span = ((end - start) as f32).max(0.001);
        Some(
            (0..(n_rot as usize / 2))
                .map(|p| {
                    let ramp = 1.0 - (((p as f32) - start as f32) / span).clamp(0.0, 1.0);
                    let s = freq_scale + (1.0 - freq_scale) * ramp;
                    1.0 / s
                })
                .collect(),
        )
    } else {
        None
    };
    // Shared per-layer decisions: upload, handle declaration and streaming use the same plan.
    // Separate quantized layers retain their own dtypes; eligible neighbors still fuse.
    let fuse_gu = fuse_gu_decision(caps.combined_gu, g, c);
    let fuse_qkv = fuse_qkv_decision(caps.combined_gu, g, c, ec);
    let fuse_qsa_prepare = fuse_qsa_prepare_decision(caps.qsa_prepare, g, c, ec);
    let fuse_delta_ab = fuse_delta_ab_decision(&caps, g, c, ec);
    let fuse_qwen_hc_down_inject = caps.qwen_hc_down_inject && ec.kernels.qwen_hc_down_inject;
    let kda_qkv_fused = if c.bailingmoe3 {
        (0..c.n_layer)
            .map(|l| {
                if c.is_bailing_mla_layer(l) {
                    Ok(false)
                } else {
                    kda_qkv_is_fused(g, l)
                }
            })
            .collect::<AResult<Vec<_>>>()?
    } else {
        vec![false; c.n_layer]
    };
    // Batched-prefill eligibility for MoE: every layer's expert banks must have a dp4a-mmq kernel
    // (`MOE_MMQ_DTYPES`) — see the decode_start call site's comment for the full rationale.
    // Scanned over the layers that actually HOLD expert banks (`Config::is_moe_layer`), not every
    // layer: DeepSeek's leading `n_layer_dense_lead` blocks (and llama4's non-interleaved ones)
    // ship a plain `ffn_gate/up/down` and no `_exps` tensor at all, so an unfiltered scan looked
    // up a name that does not exist, read `None`, and disqualified the whole model — which is what
    // made every DeepSeek prefill run one token per submit (see the CHANGELOG entry for the
    // before/after prefill throughput that fixing it bought).
    let moe_mmq_ok = |d: Option<DType>| d.is_some_and(infr_core::tensor::moe_mmq_ok);
    let moe_batched_ok = c.moe.is_some() && {
        let dt = |n: String| g.tensors().iter().find(|t| t.name == n).map(|t| t.dtype);
        let moe_layers = || (0..c.n_layer).filter(|&l| c.is_moe_layer(l));
        // `all` over an EMPTY iterator is `true`, and this filter can be empty on a file whose
        // metadata disagrees with itself — `leading_dense_block_count >= block_count`, or an
        // interleave step past the last layer. That would enable batched expert prefill for a model
        // carrying no expert banks, so require at least one MoE layer to have been scanned. The
        // pre-filter `(0..n_layer)` scan could not be vacuous; this one can.
        moe_layers().next().is_some()
            && if c.dual_moe() {
                moe_layers().all(|l| {
                    moe_mmq_ok(dt(format!("blk.{l}.ffn_gate_up_exps.weight")))
                        && moe_mmq_ok(dt(format!("blk.{l}.ffn_down_exps.weight")))
                })
            } else {
                moe_layers().all(|l| {
                    moe_mmq_ok(dt(format!("blk.{l}.ffn_gate_exps.weight")))
                        && moe_mmq_ok(dt(format!("blk.{l}.ffn_up_exps.weight")))
                        && moe_mmq_ok(dt(format!("blk.{l}.ffn_down_exps.weight")))
                })
            }
    };
    Ok(SessionStable {
        has_wv,
        out_scale,
        dec_out_scale,
        rope_freqs,
        yarn_ff,
        fuse_gu,
        fuse_qkv,
        fuse_qsa_prepare,
        fuse_delta_ab,
        fuse_qwen_hc_down_inject,
        kda_qkv_fused,
        moe_batched_ok,
    })
}

/// Handles into one freshly-built decode graph that the driver re-binds each step.
#[derive(PartialEq, Eq)]
pub(super) struct DecodeHandles {
    hidden: TensorId,
    positions: TensorId,
    /// Per-execute `(T,H,W,E)` positions on multimodal builds.
    positions4: Option<TensorId>,
    image_rows: Option<TensorId>,
    hc_pre_input: Option<TensorId>,
    /// Full request position table shared by every QSA layer while materializing block keys.
    mrope_history: Option<TensorId>,
    rope_freqs: Option<TensorId>, // gemma4 proportional-RoPE divisors (full-attention layers)
    // DeepSeek V2+ YaRN per-pair frequency divisors (qk_rope_dim/2 floats): the graph Input the
    // driver binds `yff_buf` to (a per-step f32 Input like `rope_freqs`). `None` for non-yarn.
    yarn_ff: Option<TensorId>,
    // gemma4 E2B host-gathered per-layer TOKEN embedding rows `[n_layer*npl]` — the graph Input
    // the driver binds `ipl_buf` to; the GPU prologue turns this into the layer loop's actual
    // per-layer input vector (see `per_layer_inp` inside `build`).
    pl_tok_in: Option<TensorId>,
    // Phase-B perf: DiffusionGemma in-graph self-conditioning inputs/weight — `Some` only when
    // `build` was called with `gpu_sc: Some(true)` (see `build`'s doc). `sc_logits` is the
    // per-step Input (host-premultiplied previous canvas logits); `sc_embt` is the one-time
    // device weight bound from `SeamKv::sc_embt`, NOT from the ordinary `weights` upload loop.
    sc_logits: Option<TensorId>,
    sc_embt: Option<TensorId>,
    // Vulkan-only perf (`dyn_sc_scale`'s doc on `build`): the 1-element Input the SC subgraph's
    // `Op::Softmax` reads its scale from instead of a baked constant. `Some` only when `build` was
    // called with `gpu_sc: Some(true)` AND `dyn_sc_scale: true`; `None` otherwise (Metal's SC
    // subgraph, and every non-SC build) — mirrors `sc_logits`/`sc_embt`'s gating.
    temp_inv: Option<TensorId>,
    // `None` for headless builds (`logits_rows == 0` — the batched-prefill chunks, whose logits
    // nothing consumes); `Some` everywhere else.
    logits: Option<TensorId>,
    // MTP target hidden output. This normally covers the rows projected by the LM head; Qwen3.8
    // prompt prime deliberately taps every four-stream residual row while projecting only the
    // frontier. `Some` only when `build` was called with `h_tap: true`.
    h_out: Option<TensorId>,
    // GPU embed gather (`use_ids` on `build`): the I32 token-id Input the driver binds instead
    // of uploading embedded f32 rows into `hidden` (which is then an Internal fed by the
    // in-graph `Op::EmbedGather`). `None` on host-embed builds.
    tok_ids: Option<TensorId>,
    // GPU stochastic sampling (`gpu_sample` on `build`): the 1-float Input holding this step's
    // host-drawn uniform (see `Op::Sample`). `None` on greedy/host-sampled builds.
    u_in: Option<TensorId>,
    // GPU-resident greedy sampling (`gpu_argmax` on `build`): the `Op::Argmax` output — one u32
    // token id (as an f32-slot bit-pattern). The decode loop reads THIS back (4 bytes) instead of
    // the `[vocab]` logits. `None` when the build didn't append the op (sampling temp > 0, a
    // grammar constraint, or a multi-row logits build).
    tok_id: Option<TensorId>,
    penalty_io: Option<(TensorId, TensorId)>,
    // Qwen3.8's caller-owned four-stream residual and PLE inputs. The wide residual is shared by
    // the layer-0 and layer-1..end plans; PLE inputs exist only on a span containing the PLE layer.
    qwen_wide: Option<TensorId>,
    ple_embd: Option<TensorId>,
    ple_state: Option<TensorId>,
    k_cache: Vec<TensorId>,
    v_cache: Vec<TensorId>,
    mtp_k_trace: Vec<Option<TensorId>>,
    mtp_v_trace: Vec<Option<TensorId>>,
    mtp_ple_trace: Option<TensorId>,
    qsa_k_cache: Vec<Option<TensorId>>,
    qsa_block_cache: Vec<Option<TensorId>>,
    weights: Vec<TensorId>, // flat, in declaration == upload order
}

// A ready candidate may own commands recorded by execute_with_lookahead, even if EOS/ACK
// prevents its execution. Release it on the caller under the same gate as executed plans.
struct GatedDecodeCandidate<'a, T> {
    candidate: Option<T>,
    request: Option<&'a crate::sampling::RequestCtx>,
}

impl<T> Drop for GatedDecodeCandidate<'_, T> {
    fn drop(&mut self) {
        if self.candidate.is_some() {
            let _gate = self.request.and_then(|request| request.gate_pass());
            drop(self.candidate.take());
        }
    }
}

/// Counts are initialized from request-local CPU mirrors once per cohort. Thereafter only the
/// actual committed ids cross to the GPU; rebuilding/reordering a cohort starts from its mirrors.
struct GpuPenaltyBuffers {
    counts: Box<dyn Buffer>,
    control: Box<dyn Buffer>,
}

impl GpuPenaltyBuffers {
    fn new(
        be: &dyn Backend,
        vocab: usize,
        penalties: &[Option<&crate::sampling::Penalties>],
    ) -> AResult<Self> {
        let mut counts = vec![0f32; penalties.len() * vocab];
        for (row, penalty) in penalties.iter().enumerate() {
            if let Some(penalty) = penalty {
                penalty.write_counts(&mut counts[row * vocab..(row + 1) * vocab]);
            }
        }
        let buffers = Self {
            counts: be.alloc_uninit(counts.len() * 4, BufferUsage::Activations)?,
            control: be.alloc_uninit(penalties.len() * 16, BufferUsage::Staging)?,
        };
        be.upload(buffers.counts.as_ref(), bytemuck::cast_slice(&counts))?;
        buffers.upload(
            be,
            penalties
                .iter()
                .enumerate()
                .map(|(row, penalty)| Self::control_row(*penalty, None, row)),
        )?;
        Ok(buffers)
    }

    fn control_row(
        penalty: Option<&crate::sampling::Penalties>,
        previous: Option<u32>,
        row: usize,
    ) -> [u32; 4] {
        penalty.map_or([0, 0, previous.unwrap_or(u32::MAX), row as u32], |p| {
            p.gpu_control(previous, row)
        })
    }

    fn upload(&self, be: &dyn Backend, rows: impl Iterator<Item = [u32; 4]>) -> AResult<()> {
        let control = rows.collect::<Vec<_>>();
        if !control.is_empty() {
            be.upload(self.control.as_ref(), bytemuck::cast_slice(&control))?;
        }
        Ok(())
    }

    fn bind<'a>(&'a self, bindings: &mut Bindings<'a>, handles: &DecodeHandles) {
        if let Some((counts, control)) = handles.penalty_io {
            bindings.bind(counts, self.counts.as_ref());
            bindings.bind(control, self.control.as_ref());
        }
    }
}

/// One serve slot with every pool-external, session-lifetime allocation already materialized.
/// Segmented KV payload and LLM runtime buffers are attached only after the unified arena has been
/// sized from the device's then-current free room.
struct PendingSeamSlot {
    layers: Option<std::ops::Range<usize>>,
    kbufs: Vec<Option<Box<dyn Buffer>>>,
    vbufs: Vec<Option<Box<dyn Buffer>>>,
    qsa_kbufs: Vec<Option<Box<dyn Buffer>>>,
    qsa_cbufs: Vec<Option<Box<dyn Buffer>>>,
    hidden_buf: Box<dyn Buffer>,
    pos_buf: Box<dyn Buffer>,
    ipl_buf: Option<Box<dyn Buffer>>,
    logits_buf: Box<dyn Buffer>,
    ple_embd_buf: Option<Box<dyn Buffer>>,
    ple_state_buf: Option<Box<dyn Buffer>>,
    turn_recurrent_ckpts: [Option<TurnRecurrentCkpt>; super::TURN_CHECKPOINT_COUNT],
    mtp_delta_ckpt: Option<MtpDeltaCkpt>,
    mtp_verify_bufs: Option<QwenMtpVerifyBuffers>,
}

#[allow(clippy::too_many_arguments)]
fn allocate_pending_seam_slot(
    be: &dyn Backend,
    cfg: &Config,
    ec: &EngineConfig,
    want_ctx: usize,
    kv_ring: bool,
    k_fmt: DType,
    v_fmt: DType,
    segmented_layout: Option<&SegmentedKvLayout>,
    e2b: bool,
    gpu_ple: bool,
    checkpoint: bool,
    layers: Option<&std::ops::Range<usize>>,
) -> AResult<PendingSeamSlot> {
    let mut kbufs = Vec::with_capacity(cfg.n_layer);
    let mut vbufs = Vec::with_capacity(cfg.n_layer);
    let mut qsa_kbufs = Vec::with_capacity(cfg.n_layer);
    let mut qsa_cbufs = Vec::with_capacity(cfg.n_layer);
    for layer in 0..cfg.n_layer {
        if layers.is_some_and(|layers| !layers.contains(&layer)) {
            kbufs.push(Some(
                be.alloc(4, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?,
            ));
            vbufs.push(Some(
                be.alloc(4, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?,
            ));
            qsa_kbufs.push(None);
            qsa_cbufs.push(None);
            continue;
        }
        let (k_bytes, v_bytes) = super::layer_state_bytes(
            cfg,
            layer,
            want_ctx,
            kv_ring,
            super::ubatch_rows(ec),
            k_fmt,
            v_fmt,
        );
        let k_segmented =
            segmented_layout.is_some_and(|layout| layout.plane(layer, PlaneKind::K).is_some());
        kbufs.push(if k_segmented {
            Some(alloc_segmented_plane(
                be,
                segmented_layout.expect("segmented K has a layout"),
                layer,
                PlaneKind::K,
            )?)
        } else {
            Some(
                be.alloc(k_bytes, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        });
        let v_segmented =
            segmented_layout.is_some_and(|layout| layout.plane(layer, PlaneKind::V).is_some());
        vbufs.push(if v_segmented {
            Some(alloc_segmented_plane(
                be,
                segmented_layout.expect("segmented V has a layout"),
                layer,
                PlaneKind::V,
            )?)
        } else {
            Some(
                be.alloc(v_bytes, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        });

        let qsa_bytes = super::qsa_raw_cache_bytes(cfg, layer, want_ctx);
        qsa_kbufs.push(if qsa_bytes > 0 {
            Some(if let Some(layout) = segmented_layout {
                alloc_segmented_plane(be, layout, layer, PlaneKind::QsaRaw)?
            } else {
                be.alloc(qsa_bytes, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?
            })
        } else {
            None
        });
        let qsa_comp_bytes = super::qsa_block_cache_bytes(cfg, layer, want_ctx);
        qsa_cbufs.push(if qsa_comp_bytes > 0 {
            Some(if let Some(layout) = segmented_layout {
                alloc_segmented_plane(be, layout, layer, PlaneKind::QsaBlock)?
            } else {
                be.alloc(qsa_comp_bytes, BufferUsage::KvCache)
                    .map_err(|e| anyhow!("{e}"))?
            })
        } else {
            None
        });
    }

    let ple_state_buf = if (0..cfg.n_layer)
        .any(|l| cfg.is_ple_layer(l) && layers.is_none_or(|layers| layers.contains(&l)))
    {
        let hist = (cfg.ple_conv_kernel - 1) * cfg.ple_ngram_size;
        Some(
            be.alloc(hist * cfg.hc_mult * cfg.n_embd * 4, BufferUsage::KvCache)
                .map_err(|e| anyhow!("{e}"))?,
        )
    } else {
        None
    };
    let mut turn_recurrent_ckpts = std::array::from_fn(|_| None);
    if checkpoint && (cfg.qwen35 || cfg.qwen4exp || cfg.bailingmoe3) {
        for checkpoint in &mut turn_recurrent_ckpts {
            TurnRecurrentCkpt::begin_before_dynamic_kv(
                checkpoint,
                be,
                cfg,
                &kbufs,
                &vbufs,
                ple_state_buf.as_deref(),
                &[],
            )?;
        }
    }
    let mtp_delta_ckpt = if super::target_verify_enabled(cfg, ec) {
        MtpDeltaCkpt::allocate_before_dynamic_kv(
            be,
            cfg,
            &kbufs,
            &vbufs,
            ple_state_buf.as_deref(),
            crate::mtp::DRAFT_TOKENS.saturating_sub(1),
            ec.spec.mtp,
        )?
    } else {
        None
    };
    let mtp_verify_bufs = super::target_verify_enabled(cfg, ec)
        .then(|| QwenMtpVerifyBuffers::allocate(be, cfg))
        .transpose()?;

    let npl = cfg.n_embd_per_layer.max(1);
    let hidden_buf = be
        .alloc(cfg.n_embd * 4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    let pos_buf = be
        .alloc(4, BufferUsage::Staging)
        .map_err(|e| anyhow!("{e}"))?;
    let ipl_buf = if e2b && !gpu_ple {
        Some(
            be.alloc(cfg.n_layer * npl * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?,
        )
    } else {
        None
    };
    let logits_buf = be
        .alloc(cfg.vocab * 4, BufferUsage::Readback)
        .map_err(|e| anyhow!("{e}"))?;
    let ple_embd_buf = if model_lookup_width(cfg) > 0 {
        let lookup_width = model_lookup_width(cfg);
        Some(
            be.alloc(lookup_width * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?,
        )
    } else {
        None
    };

    Ok(PendingSeamSlot {
        layers: layers.cloned(),
        kbufs,
        vbufs,
        qsa_kbufs,
        qsa_cbufs,
        hidden_buf,
        pos_buf,
        ipl_buf,
        logits_buf,
        ple_embd_buf,
        ple_state_buf,
        turn_recurrent_ckpts,
        mtp_delta_ckpt,
        mtp_verify_bufs,
    })
}

#[allow(clippy::too_many_arguments)]
fn finish_pending_seam_slot(
    mut pending: PendingSeamSlot,
    be: &dyn Backend,
    cfg: &Config,
    weights: std::sync::Arc<SeamWeights>,
    stable: std::sync::Arc<SessionStable>,
    segmented_layout: Option<&SegmentedKvLayout>,
    k_fmt: DType,
    v_fmt: DType,
    want_ctx: usize,
    kv_ring: bool,
) -> AResult<SeamKv> {
    if let Some(layout) = segmented_layout {
        for layer in (0..cfg.n_layer).filter(|layer| {
            pending
                .layers
                .as_ref()
                .is_none_or(|layers| layers.contains(layer))
        }) {
            if pending.kbufs[layer].is_none() && layout.plane(layer, PlaneKind::K).is_some() {
                pending.kbufs[layer] =
                    Some(alloc_segmented_plane(be, layout, layer, PlaneKind::K)?);
            }
            if pending.vbufs[layer].is_none() && layout.plane(layer, PlaneKind::V).is_some() {
                pending.vbufs[layer] =
                    Some(alloc_segmented_plane(be, layout, layer, PlaneKind::V)?);
            }
            if pending.qsa_kbufs[layer].is_none()
                && super::qsa_raw_cache_bytes(cfg, layer, want_ctx) > 0
            {
                pending.qsa_kbufs[layer] =
                    Some(alloc_segmented_plane(be, layout, layer, PlaneKind::QsaRaw)?);
            }
            if pending.qsa_cbufs[layer].is_none()
                && super::qsa_block_cache_bytes(cfg, layer, want_ctx) > 0
            {
                pending.qsa_cbufs[layer] = Some(alloc_segmented_plane(
                    be,
                    layout,
                    layer,
                    PlaneKind::QsaBlock,
                )?);
            }
        }
    }
    let kbufs = pending
        .kbufs
        .into_iter()
        .enumerate()
        .map(|(layer, buffer)| {
            buffer.ok_or_else(|| anyhow!("layer {layer} K/state buffer was not allocated"))
        })
        .collect::<AResult<Vec<_>>>()?;
    let vbufs = pending
        .vbufs
        .into_iter()
        .enumerate()
        .map(|(layer, buffer)| {
            buffer.ok_or_else(|| anyhow!("layer {layer} V/state buffer was not allocated"))
        })
        .collect::<AResult<Vec<_>>>()?;

    Ok(SeamKv {
        weights,
        stable,
        kbufs,
        vbufs,
        qsa_kbufs: pending.qsa_kbufs,
        qsa_cbufs: pending.qsa_cbufs,
        segmented_kv: SegmentedKvState {
            enabled: segmented_layout.is_some(),
            committed_tokens: 0,
            layers: pending.layers,
        },
        k_fmt,
        v_fmt,
        hidden_buf: pending.hidden_buf,
        pos_buf: pending.pos_buf,
        ipl_buf: pending.ipl_buf,
        logits_buf: pending.logits_buf,
        qwen_wide_buf: if cfg.qwen4exp {
            Some(
                be.alloc(cfg.hc_mult * cfg.n_embd * 4, BufferUsage::Activations)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        } else {
            None
        },
        ple_embd_buf: pending.ple_embd_buf,
        ple_state_buf: pending.ple_state_buf,
        mtp_verify_bufs: pending.mtp_verify_bufs,
        max_ctx: want_ctx,
        kv_ring,
        cached: Vec::new(),
        denoise_cache: None,
        self_cond_w: None,
        sc_embt: None,
        sc_ping: None,
        sc_ping_write: 0,
        sc_temp_inv_buf: None,
        mtp_delta_ckpt: pending.mtp_delta_ckpt,
        turn_recurrent_ckpts: pending.turn_recurrent_ckpts,
        preallocated_siblings: Vec::new(),
    })
}

struct ParallelDecodeRequest<'a, 'callback> {
    prompts: &'a [Vec<u32>],
    prompt_ends: &'a [usize],
    checkpoint_boundaries: &'a [[Option<usize>; super::TURN_CHECKPOINT_COUNT]],
    mrope_plans: &'a [Option<&'a crate::seam::MropePlan>],
    peers: &'a mut [SeamKv],
    peer_outputs: &'a mut Vec<Vec<u32>>,
    prompt_secs: &'a mut Vec<f64>,
    decode_secs: &'a mut Vec<f64>,
    samplers: &'a mut [crate::sampling::ParallelSampler],
    reasoning_guards: &'a mut [crate::sampling::Qwen4ReasoningEosGuard],
    // The callback can borrow caller state longer than this request's local output buffers.
    on_token: ParallelTokenCallback<'callback>,
    yield_requested: Option<&'a std::sync::atomic::AtomicBool>,
    hidden: Option<&'a mut [Vec<f32>]>,
}

struct ParallelPrefillRequest<'a> {
    prompts: &'a [Vec<u32>],
    peers: &'a mut [SeamKv],
    prepared: &'a [PreparedParallelPrompt],
    peer_stats: &'a mut Vec<GenStats>,
    on_progress: Option<&'a dyn Fn(usize, infr_core::GenerationProgress)>,
}

fn bind_parallel_mtp_traces<'a>(
    bindings: &mut Bindings<'a>,
    handles: &DecodeHandles,
    primary: &'a Option<MtpDeltaCkpt>,
    peers: &'a [SeamKv],
) {
    let checkpoints = std::iter::once(primary.as_ref().expect("MTP primary checkpoint"))
        .chain(
            peers
                .iter()
                .map(|peer| peer.mtp_delta_ckpt.as_ref().expect("MTP peer checkpoint")),
        )
        .collect::<Vec<_>>();
    for layer in 0..handles.mtp_k_trace.len() {
        let Some(k_id) = handles.mtp_k_trace[layer] else {
            continue;
        };
        let v_id = handles.mtp_v_trace[layer].expect("paired MTP V trace");
        let k_rows = checkpoints
            .iter()
            .map(|ckpt| {
                let index = ckpt.layers.iter().position(|&item| item == layer).unwrap();
                ckpt.trace_kbufs[index].as_ref()
            })
            .collect::<Vec<_>>();
        let v_rows = checkpoints
            .iter()
            .map(|ckpt| {
                let index = ckpt.layers.iter().position(|&item| item == layer).unwrap();
                ckpt.trace_vbufs[index].as_ref()
            })
            .collect::<Vec<_>>();
        if peers.is_empty() {
            bindings.bind(k_id, k_rows[0]);
            bindings.bind(v_id, v_rows[0]);
        } else {
            bindings.bind_rows(k_id, k_rows);
            bindings.bind_rows(v_id, v_rows);
        }
    }
    if let Some(id) = handles.mtp_ple_trace {
        let rows = checkpoints
            .iter()
            .map(|ckpt| ckpt.trace_ple_state.as_deref().expect("MTP PLE trace"))
            .collect::<Vec<_>>();
        if peers.is_empty() {
            bindings.bind(id, rows[0]);
        } else {
            bindings.bind_rows(id, rows);
        }
    }
}

struct ParallelMtpVerifyRequest<'a> {
    feeds: &'a [Vec<u32>],
    mrope_plans: &'a [Option<&'a crate::seam::MropePlan>],
    peers: &'a mut [SeamKv],
    prepared: &'a [PreparedParallelPrompt],
    ids: &'a mut Vec<Vec<u32>>,
    logits: &'a mut Vec<Vec<f32>>,
    hidden: &'a mut Vec<Vec<f32>>,
    rows_per_lane: usize,
    want_hidden: bool,
}

pub(crate) struct StageSession {
    prefill_reserve: Option<u64>,
    pub(crate) prefill_admitted_rows: Option<usize>,
    checkpoint_boundaries: [Option<usize>; super::TURN_CHECKPOINT_COUNT],
    pub(crate) state: Option<SeamKv>,
    io: Option<StageIo>,
    pub(crate) sampler: crate::sampling::ParallelSampler,
    pub(crate) host_selector: Option<std::sync::Arc<dyn crate::pipeline::HostTokenSelector>>,
    pub(crate) reasoning: Option<crate::sampling::Qwen4ReasoningEosGuard>,
    pub(crate) mrope_cache: Option<std::sync::Arc<StageMrope>>,
}

pub(crate) struct StageMrope {
    identity: usize,
    positions: std::sync::Arc<Vec<i32>>,
    buffer: std::sync::Arc<dyn Buffer>,
}

struct StageIo {
    rows: usize,
    gpu_logits: bool,
    hidden: Box<dyn Buffer>,
    positions: Box<dyn Buffer>,
    positions4: Box<dyn Buffer>,
    tokens: Box<dyn Buffer>,
    wide: Option<Box<dyn Buffer>>,
    hc_pre: Option<Box<dyn Buffer>>,
    ple: Option<Box<dyn Buffer>>,
    id_out: Box<dyn Buffer>,
    uniforms: Box<dyn Buffer>,
    logits: Box<dyn Buffer>,
    prepared: Option<StagePrepared>,
    next: Option<StagePrepared>,
    penalties: Option<StagePenalties>,
}

struct StagePenalties {
    buffers: GpuPenaltyBuffers,
    owners: Vec<usize>,
    next_positions: Vec<usize>,
}

struct StagePrepared {
    layers: std::ops::Range<usize>,
    accumulator: Option<super::stage_prefill::Handles>,
    accumulator_shape: Option<(usize, usize)>,
    next_position: usize,
    positions: Vec<usize>,
    kv_position_offset: i32,
    owners: Vec<usize>,
    sample: bool,
    decode: bool,
    argmax: bool,
    stochastic: bool,
    sampling: Option<(u32, usize, u32)>,
    penalize: bool,
    plan: Box<dyn Plan>,
    handles: DecodeHandles,
    first: Option<(Box<dyn Plan>, DecodeHandles)>,
}

fn handles_stage_ple(c: &Config, layers: std::ops::Range<usize>) -> bool {
    if let Some(e) = c.deepseek41.as_ref().and_then(|l| l.engram.as_ref()) {
        e.layers.iter().any(|layer| layers.contains(layer))
    } else {
        c.qwen4exp && layers.into_iter().any(|l| c.is_ple_layer(l))
    }
}

impl StageSession {
    pub(crate) fn prepare_mrope(
        &mut self,
        be: &dyn Backend,
        plan: Option<&crate::seam::MropePlan>,
        max_ctx: usize,
    ) -> AResult<()> {
        if plan.is_some_and(|p| p.has_linear_positions()) {
            self.mrope_cache = None;
            return Ok(());
        }
        let identity = plan.map_or(0, |plan| plan as *const _ as usize);
        if self
            .mrope_cache
            .as_ref()
            .is_some_and(|cache| cache.identity == identity)
        {
            return Ok(());
        }
        // Plain sessions allocate this table only when joining a multimodal batch.
        if plan.is_none() && self.mrope_cache.is_none() {
            return Ok(());
        }
        self.prepare_mrope_table(be, plan, max_ctx)
    }

    pub(crate) fn prepare_mrope_table(
        &mut self,
        be: &dyn Backend,
        plan: Option<&crate::seam::MropePlan>,
        max_ctx: usize,
    ) -> AResult<()> {
        let identity = plan.map_or(0, |plan| plan as *const _ as usize);
        if self
            .mrope_cache
            .as_ref()
            .is_some_and(|cache| cache.identity == identity)
        {
            return Ok(());
        }
        let positions = full_mrope_positions(plan, 0, max_ctx)?;
        let buffer = be
            .alloc_uninit(positions.len() * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("stage MRoPE: {e}"))?;
        be.upload(buffer.as_ref(), bytemuck::cast_slice(&positions))
            .map_err(|e| anyhow!("stage MRoPE: {e}"))?;
        self.mrope_cache = Some(std::sync::Arc::new(StageMrope {
            identity,
            positions: std::sync::Arc::new(positions),
            buffer: std::sync::Arc::from(buffer),
        }));
        Ok(())
    }
    pub(crate) fn take_preallocated(&mut self, ec: &EngineConfig) -> Vec<Self> {
        self.state
            .as_mut()
            .map(|state| std::mem::take(&mut state.preallocated_siblings))
            .unwrap_or_default()
            .into_iter()
            .map(|state| {
                let mut slot = Self::new(ec);
                slot.state = Some(state);
                slot
            })
            .collect()
    }

    pub(crate) fn new(ec: &EngineConfig) -> Self {
        Self {
            prefill_reserve: None,
            prefill_admitted_rows: None,
            host_selector: None,
            checkpoint_boundaries: [None; super::TURN_CHECKPOINT_COUNT],
            state: None,
            io: None,
            reasoning: None,
            mrope_cache: None,
            sampler: crate::sampling::ParallelSampler::new(
                &crate::sampling::RequestCtx::new(Default::default()),
                &ec.sampling,
            ),
        }
    }

    pub(crate) fn fork(&self, be: &dyn Backend, c: &Config, ec: &EngineConfig) -> AResult<Self> {
        let mut fork = Self::new(ec);
        fork.state = Some(
            self.state
                .as_ref()
                .ok_or_else(|| anyhow!("stage has no initialized weights"))?
                .fork(be, c, ec)?,
        );
        Ok(fork)
    }

    pub(crate) fn clone_runtime_prefix(
        &mut self,
        be: &dyn Backend,
        c: &Config,
        ec: &EngineConfig,
        source: &Self,
        prompt: &[u32],
    ) -> AResult<()> {
        let source = source
            .state
            .as_ref()
            .ok_or_else(|| anyhow!("prefix source has no state"))?;
        let target = self
            .state
            .as_mut()
            .ok_or_else(|| anyhow!("prefix target has no state"))?;
        target.reset();
        let prefix = source
            .prefix_score(prompt)
            .min(prompt.len().saturating_sub(1));
        target.seed_runtime_from(be, c, ec, source, prefix)?;
        Ok(())
    }

    pub(crate) fn prepare_runtime_session(
        &mut self,
        be: &dyn Backend,
        c: &Config,
        ec: &EngineConfig,
        request: &crate::pipeline::SessionPreparation,
    ) -> AResult<crate::pipeline::PreparedSession> {
        self.park_runtime_io();
        let state = self
            .state
            .as_mut()
            .ok_or_else(|| anyhow!("runtime slot was not initialized"))?;
        if request.reset {
            state.reset();
        }
        if request.synthetic {
            state.set_synthetic_cached(
                be,
                c,
                request.prompt[..request.prompt.len() - 1].to_vec(),
            )?;
        }
        let prepared = prepare_parallel_prompt(
            be,
            c,
            ec,
            state,
            &request.prompt,
            Some(super::TurnCheckpoint::new(
                request.checkpoint_boundaries[0],
                request.checkpoint_boundaries[1],
            )),
        )?;
        self.checkpoint_boundaries = prepared.checkpoint_boundaries;
        self.host_selector = request.host_selector.clone();
        self.reasoning = Some(crate::sampling::Qwen4ReasoningEosGuard::from_prompt(
            c,
            &request.prompt,
        ));
        self.mrope_cache = None;
        Ok(crate::pipeline::PreparedSession {
            prefill_rows: None,
            cached_tokens: prepared.start,
            checkpoint_boundaries: prepared
                .checkpoint_boundaries
                .into_iter()
                .flatten()
                .collect(),
        })
    }

    pub(crate) fn runtime_prefill_limit(
        &self,
        be: &dyn Backend,
        g: &Gguf,
        c: &Config,
        ec: &EngineConfig,
    ) -> AResult<usize> {
        let cold = stage_prefill_rows(be, g, c, ec)?;
        Ok(
            if cold > 1 && c.moe.is_some() && self.state.as_ref().is_some_and(|s| !s.kv_ring) {
                super::prefill_ubatch_ceiling(ec)
            } else {
                cold
            },
        )
    }

    pub(crate) fn plan_runtime_prefill(
        &mut self,
        be: &dyn Backend,
        g: &Gguf,
        c: &Config,
        ec: &EngineConfig,
        prompt: usize,
        start: usize,
        chosen: Option<usize>,
        logical_rows: Option<usize>,
    ) -> AResult<Option<usize>> {
        let cold_rows = stage_prefill_rows(be, g, c, ec)?;
        let limit = self.runtime_prefill_limit(be, g, c, ec)?;
        let max_rows = chosen.unwrap_or(limit).min(limit);
        self.prefill_reserve = None;
        self.prefill_admitted_rows = None;
        if !prefill_uses_layer_ring(c, prompt.saturating_sub(start), max_rows) {
            // Small tails do not need a lane plan, and cannot use a load-only fallback
            // as permission to increase the row count without a capacity check.
            return Ok(Some(cold_rows.min(max_rows)));
        }
        let state = self
            .state
            .as_mut()
            .ok_or_else(|| anyhow!("Prefill admission has no state"))?;
        state.ensure_segmented_depth(be, c, prompt)?;
        let mut candidates = prefill_runtime_candidates(
            c,
            ec,
            &be.capabilities(),
            state.max_ctx,
            prompt,
            state.kv_ring,
            max_rows,
            state.k_fmt,
            state.v_fmt,
        );
        if max_rows > cold_rows && super::user_pinned_ubatch(ec) {
            // A pinned request may still have needed a physical load fallback. Try
            // recovering its taller rungs, but retain that proven floor if live KV
            // or another admitted client has consumed the temporary headroom.
            for rows in super::ubatch_fallbacks_below(max_rows)
                .into_iter()
                .filter(|&rows| rows >= cold_rows)
            {
                candidates.extend(prefill_runtime_candidates(
                    c,
                    ec,
                    &be.capabilities(),
                    state.max_ctx,
                    prompt,
                    state.kv_ring,
                    rows,
                    state.k_fmt,
                    state.v_fmt,
                ));
            }
        }
        if ec.device.resident_prefill_ubatch > 1
            && c.moe.is_some()
            && be.capabilities().graph_input_inplace
        {
            let layers = state.segmented_kv.layers.clone().unwrap_or(0..c.n_layer);
            let resident = !be.moe_paged() && !be.dense_paged();
            for (compute, reserve) in &mut candidates {
                let rows = logical_rows
                    .unwrap_or(*compute)
                    .min(prompt.saturating_sub(start));
                *reserve = reserve.saturating_add(super::stage_prefill::required_bytes(
                    c,
                    ec,
                    layers.clone(),
                    rows,
                    *compute,
                    resident,
                )?);
            }
        }
        let selected = be
            .prepare_prefill(&candidates)
            .map_err(|error| anyhow!("device Prefill admission: {error}"))?;
        let rows = selected.unwrap_or(cold_rows.min(max_rows));
        self.prefill_reserve = selected.and_then(|rows| {
            candidates
                .iter()
                .find_map(|&(candidate, reserve)| (candidate == rows).then_some(reserve))
        });
        self.prefill_admitted_rows = Some(rows);
        Ok(Some(rows))
    }

    pub(crate) fn release_execution_io(&mut self) {
        self.io.take();
    }

    pub(crate) fn capture_runtime_checkpoints(&mut self, be: &dyn Backend) -> AResult<()> {
        let Some(state) = self.state.as_mut() else {
            return Ok(());
        };
        for (index, boundary) in self.checkpoint_boundaries.iter_mut().enumerate() {
            if *boundary == Some(state.cached.len()) {
                if let Some(checkpoint) = state.turn_recurrent_ckpts[index].as_mut() {
                    checkpoint.snapshot_all(
                        be,
                        &state.kbufs,
                        &state.vbufs,
                        state.ple_state_buf.as_deref(),
                    )?;
                }
                *boundary = None;
            }
        }
        Ok(())
    }

    pub(crate) fn park_runtime_io(&mut self) {
        self.release_execution_io();
        self.prefill_reserve = None;
        self.prefill_admitted_rows = None;
        self.host_selector = None;
        self.checkpoint_boundaries.fill(None);
    }

    pub(crate) fn runtime_has_images(&self) -> bool {
        self.mrope_cache
            .as_ref()
            .is_some_and(|cache| cache.identity != 0)
    }

    pub(crate) fn reset(
        &mut self,
        be: &dyn Backend,
        c: &Config,
        layers: std::ops::Range<usize>,
        ec: &EngineConfig,
    ) -> AResult<()> {
        self.prefill_reserve = None;
        self.prefill_admitted_rows = None;
        // A replay advances its own position counter. A new request cannot inherit that tape.
        if let Some(io) = self.io.as_mut() {
            io.prepared.take();
            io.next.take();
        }
        if let Some(state) = self.state.as_mut() {
            for l in layers.filter(|&l| c.is_recurrent_layer(l)) {
                for buffer in [&state.kbufs[l], &state.vbufs[l]] {
                    be.upload(buffer.as_ref(), &vec![0; buffer.len_bytes()])
                        .map_err(|e| anyhow!("{e}"))?;
                }
            }
            if let Some(buffer) = &state.ple_state_buf {
                be.upload(buffer.as_ref(), &vec![0; buffer.len_bytes()])
                    .map_err(|e| anyhow!("{e}"))?;
            }
            state.reset();
        }
        self.sampler = Self::new(ec).sampler;
        self.host_selector = None;
        self.reasoning = None;
        self.mrope_cache = None;
        Ok(())
    }
}

/// Borrowed device execution view. Session ownership and scheduling live above this boundary.
/// A single device supplies 0..n_layer; a pipeline device supplies its owned interval.
struct StageForward<'a> {
    prefill_reserve: Option<u64>,
    prefill_compute_limit: usize,
    first: usize,
    end: usize,
    start: usize,
    rows: usize,
    decode: bool,
    sample: bool,
    input: Option<ActivationFrame>,
    outbound: Option<&'a HostActivationRing>,
    io: &'a mut Option<StageIo>,
    sampler: &'a mut crate::sampling::ParallelSampler,
    host_selector: Option<&'a dyn crate::pipeline::HostTokenSelector>,
    reasoning: &'a mut Option<crate::sampling::Qwen4ReasoningEosGuard>,
    output: &'a mut Option<StagePayload>,
    peers: &'a mut [DevicePeer<'a>],
    peer_outputs: &'a mut Vec<StagePayload>,
    mrope_cache: Option<&'a std::sync::Arc<StageMrope>>,
    transfer: Option<StageTransfer<'a>>,
}

pub(crate) struct StageTransfer<'a> {
    pub backend: &'a infr_vulkan::VulkanBackend,
    pub link: &'a crate::pipeline::DeviceStageTransport,
}

pub(crate) struct StagePeer {
    pub state: SeamKv,
    pub history: std::sync::Arc<Vec<u32>>,
    pub input: Option<ActivationFrame>,
    pub sampler: crate::sampling::ParallelSampler,
    pub host_selector: Option<std::sync::Arc<dyn crate::pipeline::HostTokenSelector>>,
    pub reasoning: Option<crate::sampling::Qwen4ReasoningEosGuard>,
    pub multimodal: Option<std::sync::Arc<crate::seam::MropePlan>>,
    pub mrope_cache: Option<std::sync::Arc<StageMrope>>,
}

struct DevicePeer<'a> {
    state: &'a mut SeamKv,
    history: &'a [u32],
    input: Option<ActivationFrame>,
    sampler: &'a mut crate::sampling::ParallelSampler,
    host_selector: Option<std::sync::Arc<dyn crate::pipeline::HostTokenSelector>>,
    reasoning: &'a mut Option<crate::sampling::Qwen4ReasoningEosGuard>,
    multimodal: Option<&'a crate::seam::MropePlan>,
    mrope_cache: Option<std::sync::Arc<StageMrope>>,
}

/// Stage-only entry: reuse current model kernels with explicit ownership and append-only state.
pub(crate) fn stage_batch_supported(
    be: &dyn Backend,
    g: &Gguf,
    c: &Config,
    ec: &EngineConfig,
) -> AResult<bool> {
    // Qualification concerns independent STATE rows, not whether the model may enter
    // the runtime. MLA/KDA/packed compressed-state lowerings currently consume one state
    // binding; the common worker executes those rows in order until row bindings exist.
    Ok(!c.deepseek4
        && !c.bailingmoe3
        && !(0..c.n_layer).any(|layer| c.is_mla_layer(layer))
        && (c.moe.is_none() || session_stable(be, g, c, ec)?.moe_batched_ok))
}

pub(crate) fn stage_prefill_rows(
    be: &dyn Backend,
    g: &Gguf,
    c: &Config,
    ec: &EngineConfig,
) -> AResult<usize> {
    // Sequence rows and independent conversations have different state semantics. An MLA
    // device can retain batched Prefill even while independent Decode uses ordered rows.
    Ok(
        if (!c.deepseek4 || c.deepseek41.is_some())
            && (c.moe.is_none() || session_stable(be, g, c, ec)?.moe_batched_ok)
        {
            crate::seam::ubatch_rows(ec)
        } else {
            1
        },
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_dense_backend_stage(
    be: &dyn Backend,
    bind: &BindWeight,
    finish_fixed: Option<&dyn Fn() -> AResult<()>>,
    g: &Gguf,
    c: &Config,
    ec: &EngineConfig,
    embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    history: &[u32],
    input: Option<ActivationFrame>,
    outbound: Option<&HostActivationRing>,
    session: &mut StageSession,
    max_ctx: usize,
    layers: std::ops::Range<usize>,
    start: usize,
    rows: usize,
    decode: bool,
    sample: bool,
    peers: &mut [StagePeer],
    peer_outputs: &mut Vec<StagePayload>,
    mm: Option<&crate::seam::MropePlan>,
    transfer: Option<StageTransfer<'_>>,
) -> AResult<StagePayload> {
    anyhow::ensure!(
        rows > 0 && start.checked_add(rows) == Some(history.len()),
        "invalid stage token range"
    );
    anyhow::ensure!(history.len() < max_ctx, "stage context capacity exhausted");
    anyhow::ensure!(
        session.state.as_ref().map_or(0, |state| state.cached.len()) == start,
        "stage state does not match append-only frontier"
    );
    anyhow::ensure!(
        session
            .state
            .as_ref()
            .is_none_or(|state| history.starts_with(&state.cached)),
        "stage history changed before the append-only frontier"
    );
    session.prepare_mrope(be, mm, max_ctx)?;
    anyhow::ensure!(
        peers.iter().all(|peer| {
            peer.state.cached.len() + 1 == peer.history.len()
                && peer.history.starts_with(&peer.state.cached)
        }),
        "stage peer history changed before the append-only frontier"
    );
    let mut peers = peers
        .iter_mut()
        .map(|peer| DevicePeer {
            state: &mut peer.state,
            history: &peer.history,
            input: peer.input.take(),
            sampler: &mut peer.sampler,
            host_selector: peer.host_selector.clone(),
            reasoning: &mut peer.reasoning,
            multimodal: peer.multimodal.as_deref(),
            mrope_cache: peer.mrope_cache.clone(),
        })
        .collect::<Vec<_>>();
    let mut output = None;
    let has_mrope = mm.is_some() || peers.iter().any(|peer| peer.multimodal.is_some());
    let mut stage = StageForward {
        prefill_reserve: session.prefill_reserve,
        prefill_compute_limit: session
            .prefill_admitted_rows
            .unwrap_or_else(|| super::ubatch_rows(ec)),
        first: layers.start,
        end: layers.end,
        start,
        rows,
        decode,
        sample,
        input,
        outbound,
        io: &mut session.io,
        sampler: &mut session.sampler,
        host_selector: session.host_selector.as_deref(),
        reasoning: &mut session.reasoning,
        output: &mut output,
        peers: &mut peers,
        peer_outputs,
        mrope_cache: session.mrope_cache.as_ref().filter(|_| has_mrope),
        transfer,
    };
    execute_device_forward(
        be,
        bind,
        finish_fixed,
        g,
        c,
        ec,
        embd,
        ple,
        history,
        &mut session.state,
        max_ctx,
        mm,
        &mut stage,
    )?;
    session.capture_runtime_checkpoints(be)?;
    output.ok_or_else(|| anyhow!("stage produced no result"))
}

/// The device-forward boundary shared by the local session manager and pipeline workers.
/// Callers validate their append-only history before entering; no session ownership is moved.
#[allow(clippy::too_many_arguments)]
fn execute_device_forward(
    be: &dyn Backend,
    bind: &BindWeight,
    finish_fixed: Option<&dyn Fn() -> AResult<()>>,
    g: &Gguf,
    c: &Config,
    ec: &EngineConfig,
    embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    history: &[u32],
    state: &mut Option<SeamKv>,
    max_ctx: usize,
    mm: Option<&crate::seam::MropePlan>,
    stage: &mut StageForward<'_>,
) -> AResult<()> {
    let start = stage.start;
    let result = generate_dense_backend_inner(
        be,
        bind,
        g,
        c,
        ec,
        embd,
        ple,
        history,
        0,
        |_| {},
        state,
        max_ctx,
        None, // constraint
        None, // verify
        None, // verify IDs
        None, // logits hook
        None, // hidden hook
        None, // denoise
        None, // turn checkpoint
        None, // request context
        finish_fixed,
        mm,
        None, // parallel decode
        None, // parallel prefill
        None, // parallel MTP
        Some(PreparedParallelPrompt {
            start,
            checkpoint_boundaries: [None; super::TURN_CHECKPOINT_COUNT],
        }),
        None,
        Some(&mut *stage),
    );
    if result.is_err() {
        // A split forward can mutate L0/recurrent state before a later input, transfer or
        // readback fails. Do not return the old logical prefix as reusable GPU state.
        if let Some(state) = state.as_mut() {
            state.reset();
        }
        for peer in stage.peers.iter_mut() {
            peer.state.reset();
        }
    }
    result?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_dense_backend(
    be: &dyn Backend,
    bind_weight: &BindWeight,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    on_token: impl FnMut(u32),
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    constraint: Option<&mut crate::grammar::Constraint>,
    verify: Option<&mut Vec<f32>>,
    verify_ids: Option<&mut Vec<u32>>,
    logits_out: Option<&mut Vec<f32>>,
    h_out: Option<&mut Vec<f32>>,
    denoise_req: Option<DenoiseReq>,
    turn_checkpoint: Option<TurnCheckpoint>,
    req: Option<&crate::sampling::RequestCtx>,
    finish_fixed_allocations: Option<&dyn Fn() -> AResult<()>>,
    mm: Option<&crate::seam::MropePlan>,
) -> AResult<(Vec<u32>, GenStats)> {
    generate_dense_backend_inner(
        be,
        bind_weight,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        prompt,
        max_new,
        on_token,
        state,
        want_ctx,
        constraint,
        verify,
        verify_ids,
        logits_out,
        h_out,
        denoise_req,
        turn_checkpoint,
        req,
        finish_fixed_allocations,
        mm,
        None,
        None,
        None,
        None,
        None,
        None,
    )
}

/// Continue one scheduler-prepared prompt through the ordinary chunked Prefill path. The prepared
/// start and checkpoint boundaries must be preserved: preparing twice would discard a restored
/// recurrent checkpoint, while dropping them would lose the next reusable turn checkpoints.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_dense_backend_prepared_prefill(
    be: &dyn Backend,
    bind_weight: &BindWeight,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    prepared: PreparedParallelPrompt,
) -> AResult<(Vec<u32>, GenStats)> {
    generate_dense_backend_inner(
        be,
        bind_weight,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        prompt,
        0,
        |_| {},
        state,
        want_ctx,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        Some(prepared),
        None,
        None,
    )
}

/// Prime Qwen3.8 through the ordinary chunked-Prefill path while streaming each completed target
/// hidden chunk directly to the detached MTP head. Only the frontier logits are returned; hidden
/// rows stay on the device and are consumed synchronously by `sink`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_dense_backend_mtp_prime(
    be: &dyn Backend,
    bind_weight: &BindWeight,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    prompt: &[u32],
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    logits: &mut Vec<f32>,
    sink: &mut dyn MtpPrefillHiddenSink,
    prepared: Option<PreparedParallelPrompt>,
    mm: Option<&crate::seam::MropePlan>,
    finish_fixed_allocations: Option<&dyn Fn() -> AResult<()>>,
) -> AResult<(Vec<u32>, GenStats)> {
    generate_dense_backend_inner(
        be,
        bind_weight,
        g,
        cfg,
        ec,
        token_embd,
        None,
        prompt,
        1,
        |_| {},
        state,
        want_ctx,
        None,
        None,
        None,
        Some(logits),
        None,
        None,
        None,
        None,
        finish_fixed_allocations,
        mm,
        None,
        None,
        None,
        prepared,
        Some(sink),
        None,
    )
}

/// Decode supported Qwen hybrid slots in one layer-synchronous graph while retaining independent
/// positions, recurrent/KV state and sampler state for every row. QSA and PLE remain Qwen3.8-only.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_dense_backend_parallel_sampled(
    be: &dyn Backend,
    bind_weight: &BindWeight,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompts: &[Vec<u32>],
    prompt_ends: &[usize],
    checkpoint_boundaries: &[[Option<usize>; super::TURN_CHECKPOINT_COUNT]],
    mrope_plans: &[Option<&crate::seam::MropePlan>],
    max_steps: usize,
    primary: &mut Option<SeamKv>,
    peers: &mut [SeamKv],
    want_ctx: usize,
    samplers: &mut [crate::sampling::ParallelSampler],
    reasoning_guards: &mut [crate::sampling::Qwen4ReasoningEosGuard],
    on_token: ParallelTokenCallback<'_>,
    yield_requested: Option<&std::sync::atomic::AtomicBool>,
    req: Option<&crate::sampling::RequestCtx>,
    capture_hidden: bool,
) -> AResult<ParallelSampledOutput> {
    if prompts.len() != peers.len() + 1
        || prompt_ends.len() != prompts.len()
        || checkpoint_boundaries.len() != prompts.len()
        || mrope_plans.len() != prompts.len()
        || samplers.len() != prompts.len()
        || reasoning_guards.len() != prompts.len()
    {
        return Err(anyhow!(
            "parallel token step has {} prompts, {} prompt ends, {} checkpoints, {} MRoPE plans, {} slots and {} samplers",
            prompts.len(),
            prompt_ends.len(),
            checkpoint_boundaries.len(),
            mrope_plans.len(),
            peers.len() + 1,
            samplers.len()
        ));
    }
    let mut peer_outputs = Vec::new();
    let mut prompt_secs = Vec::new();
    let mut decode_secs = Vec::new();
    let mut hidden = capture_hidden.then(|| vec![Vec::new(); prompts.len()]);
    let mut parallel = ParallelDecodeRequest {
        prompts,
        prompt_ends,
        checkpoint_boundaries,
        mrope_plans,
        peers,
        peer_outputs: &mut peer_outputs,
        prompt_secs: &mut prompt_secs,
        decode_secs: &mut decode_secs,
        samplers,
        reasoning_guards,
        on_token,
        yield_requested,
        hidden: hidden.as_deref_mut(),
    };
    let first = if let Some(result) = device_decode::try_generate(
        be,
        bind_weight,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        max_steps,
        primary,
        want_ctx,
        &mut parallel,
        req,
    ) {
        result?
    } else {
        generate_dense_backend_inner(
            be,
            bind_weight,
            g,
            cfg,
            ec,
            token_embd,
            ple,
            &prompts[0],
            max_steps,
            |_| {},
            primary,
            want_ctx,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            req,
            None,
            mrope_plans[0],
            Some(&mut parallel),
            None,
            None,
            None,
            None,
            None,
        )?
        .0
    };
    let mut outputs = Vec::with_capacity(prompts.len());
    outputs.push(first);
    outputs.append(&mut peer_outputs);
    Ok(ParallelSampledOutput {
        tokens: outputs,
        prompt_secs,
        decode_secs,
        hidden: hidden.unwrap_or_default(),
    })
}

/// Prefill independent Qwen3.8 sessions in shared layer-synchronous activation batches. Each
/// sequence retains its own absolute positions and persistent recurrent/KV state.
#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_dense_backend_parallel_prefill(
    be: &dyn Backend,
    bind_weight: &BindWeight,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompts: &[Vec<u32>],
    primary: &mut Option<SeamKv>,
    peers: &mut [SeamKv],
    want_ctx: usize,
    prepared: &[PreparedParallelPrompt],
    on_progress: Option<&dyn Fn(usize, infr_core::GenerationProgress)>,
    req: Option<&crate::sampling::RequestCtx>,
) -> AResult<Vec<GenStats>> {
    if prompts.len() != peers.len() + 1 || prepared.len() != prompts.len() {
        return Err(anyhow!(
            "parallel prefill has {} prompts, {} slots and {} prepared states",
            prompts.len(),
            peers.len() + 1,
            prepared.len()
        ));
    }
    let mut peer_stats = Vec::with_capacity(peers.len());
    let mut parallel = ParallelPrefillRequest {
        prompts,
        peers,
        prepared,
        peer_stats: &mut peer_stats,
        on_progress,
    };
    let (_, primary_stats) = generate_dense_backend_inner(
        be,
        bind_weight,
        g,
        cfg,
        ec,
        token_embd,
        ple,
        &prompts[0],
        0,
        |_| {},
        primary,
        want_ctx,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        req,
        None,
        None,
        None,
        Some(&mut parallel),
        None,
        None,
        None,
        None,
    )?;
    let mut stats = Vec::with_capacity(prompts.len());
    stats.push(primary_stats);
    stats.append(&mut peer_stats);
    Ok(stats)
}

/// The exact cold upload order, derived without reading tensor payloads. Placement and the
/// loader use this same plan, including rewrites and generated constants.
pub(super) struct ColdWeightPlan {
    pub groups: Vec<Vec<String>>,
    pub specs: Vec<super::WeightUploadSpec>,
    layer_has_epb: Vec<bool>,
    layer_fused_experts: Vec<bool>,
    mtp_lm_head_index: usize,
    mtp_token_embd_index: usize,
}

impl ColdWeightPlan {
    pub fn footprint(&self) -> AResult<crate::weights::WeightFootprint> {
        let mut fp = crate::weights::WeightFootprint {
            dense: 0,
            expert: 0,
        };
        for spec in &self.specs {
            let target = if spec.name.contains("_exps") {
                &mut fp.expert
            } else {
                &mut fp.dense
            };
            *target = target
                .checked_add(spec.bytes as u64)
                .ok_or_else(|| anyhow!("weight footprint overflow: {}", spec.name))?;
        }
        Ok(fp)
    }
}

fn gpu_embed_enabled(
    caps: &infr_core::Capabilities,
    g: &Gguf,
    c: &Config,
    ec: &EngineConfig,
) -> bool {
    caps.embed_gather
        && c.n_embd.is_multiple_of(32)
        && ec.spec.gpu_embed
        && g.tensors()
            .iter()
            .find(|t| t.name == "token_embd.weight")
            .is_some_and(|t| infr_vulkan::linear::embed_gather_supported(t.dtype))
}

fn gpu_ple_enabled(g: &Gguf, c: &Config, gpu_embed: bool) -> bool {
    gpu_embed
        && c.n_embd_per_layer > 0
        && (c.n_layer * c.n_embd_per_layer).is_multiple_of(32)
        && g.tensors()
            .iter()
            .find(|t| t.name == "per_layer_token_embd.weight")
            .is_some_and(|t| infr_vulkan::linear::embed_gather_supported(t.dtype))
}

pub(super) fn cold_weight_plan(
    g: &Gguf,
    c: &Config,
    caps: &infr_core::Capabilities,
    ec: &EngineConfig,
) -> AResult<ColdWeightPlan> {
    let ne = c.n_embd;
    let max_hd = c.max_head_dim();
    let gemma = c.gemma;
    let gemma4 = c.gemma4;
    let qk_norm = c.qk_norm;
    let e2b = c.n_embd_per_layer > 0;
    let gpu_embed = gpu_embed_enabled(caps, g, c, ec);
    let gpu_ple = gpu_ple_enabled(g, c, gpu_embed);
    let untied_lm = g.tensors().iter().any(|t| t.name == "output.weight");
    let has_wv: Vec<bool> = (0..c.n_layer)
        .map(|l| {
            g.tensors()
                .iter()
                .any(|t| t.name == format!("blk.{l}.attn_v.weight"))
        })
        .collect();
    let fuse_gu = fuse_gu_decision(caps.combined_gu, g, c);
    let fuse_qkv = fuse_qkv_decision(caps.combined_gu, g, c, ec);
    let fuse_qsa_prepare = fuse_qsa_prepare_decision(caps.qsa_prepare, g, c, ec);
    let kda_qkv_fused = (0..c.n_layer)
        .map(|l| {
            if c.bailingmoe3 && !c.is_bailing_mla_layer(l) {
                kda_qkv_is_fused(g, l)
            } else {
                Ok(false)
            }
        })
        .collect::<AResult<Vec<_>>>()?;
    let mut layer_has_epb = vec![false; c.n_layer];
    let mut layer_fused_experts = vec![false; c.n_layer];
    let mut weight_groups = Vec::<Vec<String>>::new();
    let wload_count = std::cell::Cell::new(0usize);
    let mut wload = |names: &[&str]| -> AResult<()> {
        weight_groups.push(names.iter().map(|name| (*name).to_owned()).collect());
        wload_count.set(wload_count.get() + 1);
        Ok(())
    };
    for l in 0..c.n_layer {
        let p = |s: &str| format!("blk.{l}.{s}");
        let fuse_gu = fuse_gu[l];
        let fuse_qkv = fuse_qkv[l];
        // qwen35 gated-DeltaNet linear-attention layer (see docs/qwen35.md): a wholly different
        // mixer, no q/k/v/qk_norm/attn_output/bias at all. `false` for every non-qwen35 model.
        let is_delta = (c.qwen35 || c.qwen4exp) && !c.is_qwen_hybrid_attn_layer(l);
        let is_mla = c.is_mla_layer(l);
        let is_kda = c.bailingmoe3 && !is_mla;
        // DeepSeek V4: neither MLA nor plain attention — single-head MQA KV, a low-rank grouped
        // output projection, attention sinks, hyper-connections and up to two compressor blocks
        // per layer. `false` for every other arch. See docs/deepseek.md § Stage 4.
        let is_dsv4 = c.deepseek4;
        if c.qwen4exp {
            for name in [
                "hc_attn_norm.weight",
                "hc_attn_down.weight",
                "hc_attn_up.weight",
                "hc_attn_inject.weight",
                "hc_ffn_norm.weight",
                "hc_ffn_down.weight",
                "hc_ffn_up.weight",
                "hc_ffn_inject.weight",
            ] {
                wload(&[&p(name)])?;
            }
        } else {
            wload(&[&p("attn_norm.weight")])?;
        }
        if is_mla {
            // MLA: wq_a → q_a_norm → wq_b (or wq for lite), wkv_a_mqa, kv_a_norm, wk_b, wv_b, wo.
            if !c.is_lite {
                wload(&[&p("attn_q_a.weight")])?;
                wload(&[&p("attn_q_a_norm.weight")])?;
            }
            wload(&[&p(if c.is_lite {
                "attn_q.weight"
            } else {
                "attn_q_b.weight"
            })])?;
            wload(&[&p("attn_kv_a_mqa.weight")])?;
            wload(&[&p("attn_kv_a_norm.weight")])?;
            wload(&[&p("attn_k_b.weight")])?;
            wload(&[&p("attn_v_b.weight")])?;
            if c.bailingmoe3 {
                wload(&[&p("attn_gate.weight")])?;
            }
            wload(&[&p("attn_output.weight")])?;
            if c.deepseek32 {
                // DeepSeek V3.2 lightning indexer (docs/deepseek.md § Stage 3), on EVERY
                // layer — `deepseek32.cpp::load_arch_tensors` creates these five outside the
                // dense-lead/MoE branch, so a dense-lead layer carries them too. `k_norm` is a
                // mean-centred LayerNorm, hence a bias tensor alongside the weight under the
                // one GGUF name (open question 8's shape, and the reason both are listed).
                wload(&[&p("indexer.k_norm.weight")])?;
                wload(&[&p("indexer.k_norm.bias")])?;
                wload(&[&p("indexer.proj.weight")])?;
                wload(&[&p("indexer.attn_k.weight")])?;
                wload(&[&p("indexer.attn_q_b.weight")])?;
            }
        } else if is_dsv4 {
            // `deepseek4.cpp::load_arch_tensors`, in its order. The Q path is deepseek2's LoRA
            // triple verbatim; everything after it is V4's own.
            wload(&[&p("attn_sinks.weight")])?;
            wload(&[&p("attn_q_a.weight")])?;
            wload(&[&p("attn_q_a_norm.weight")])?;
            wload(&[&p("attn_q_b.weight")])?;
            // ONE KV head for every query head (MQA): `attn_kv` is `[n_embd, head_dim]`, not a
            // per-head bank. `attn_kv_a_norm` is `LLM_TENSOR_ATTN_KV_NORM`, which shares its
            // on-disk name with deepseek2's `LLM_TENSOR_ATTN_KV_A_NORM` (docs/deepseek.md open
            // question 8) — two enum values, one string, and no way to tell them apart on disk.
            wload(&[&p("attn_kv.weight")])?;
            wload(&[&p("attn_kv_a_norm.weight")])?;
            // Low-rank GROUPED output projection: `wo_a` over `o_group_count` groups, then
            // `wo_b` back to n_embd. There is no single `attn_output` here.
            wload(&[&p("attn_output_a.weight")])?;
            wload(&[&p("attn_output_b.weight")])?;
            // Hyper-connections: one (fn, base, scale) triple wrapping the attention sublayer
            // and another wrapping the FFN. Both are per-layer and unconditional.
            for name in [
                "hc_attn_fn.weight",
                "hc_attn_base.weight",
                "hc_attn_scale.weight",
                "hc_ffn_fn.weight",
                "hc_ffn_base.weight",
                "hc_ffn_scale.weight",
            ] {
                wload(&[&p(name)])?;
            }
            // The per-layer compression ratio decides which tensors this layer HAS: 0 carries
            // no compressor at all, 4 and 128 carry the attention compressor, and 4 alone adds
            // the lightning indexer with its own compressor. `Config::from_gguf` has already
            // refused any other value, so these two comparisons cover every layer.
            if let Some(layout) = &c.deepseek41 {
                let role = &layout.layers[l];
                if role.writes_compressed_kv() {
                    wload(&[&p("attn_compressor_kv.weight")])?;
                    if role.ratio > 1 {
                        wload(&[&p("attn_compressor_gate.weight")])?;
                    }
                    wload(&[&p("attn_compressor_norm.weight")])?;
                    wload(&[&p("indexer.attn_k.weight")])?;
                    wload(&[&p("indexer.k_norm.weight")])?;
                }
                if role.runs_indexer() {
                    wload(&[&p("indexer.proj.weight")])?;
                    wload(&[&p("indexer.attn_q_b.weight")])?;
                }
                if layout
                    .engram
                    .as_ref()
                    .is_some_and(|e| e.layers.contains(&l))
                {
                    wload(&[&p("engram_kv.weight")])?;
                    wload(&[&p("engram_gate.weight")])?;
                }
            } else {
                let ratio = c.layer_compress_ratio(l);
                if ratio != 0 {
                    for name in [
                        "attn_compressor_kv.weight",
                        "attn_compressor_gate.weight",
                        "attn_compressor_ape.weight",
                        "attn_compressor_norm.weight",
                    ] {
                        wload(&[&p(name)])?;
                    }
                }
                if ratio == 4 {
                    // V4's indexer has no `attn_k` and no `k_norm`, unlike V3.2's: its keys come out
                    // of the compressor below, so `indexer_top_k` counts compressed BLOCKS.
                    for name in [
                        "indexer.proj.weight",
                        "indexer.attn_q_b.weight",
                        "indexer_compressor_kv.weight",
                        "indexer_compressor_gate.weight",
                        "indexer_compressor_ape.weight",
                        "indexer_compressor_norm.weight",
                    ] {
                        wload(&[&p(name)])?;
                    }
                }
            }
        } else if is_kda {
            if kda_qkv_fused[l] {
                wload(&[
                    &p("attn_q.weight"),
                    &p("attn_k.weight"),
                    &p("attn_v.weight"),
                ])?;
            } else {
                wload(&[&p("attn_q.weight"), &p("attn_k.weight")])?;
                wload(&[&p("attn_v.weight")])?;
            }
            wload(&[
                &p("ssm_conv1d_q.weight"),
                &p("ssm_conv1d_k.weight"),
                &p("ssm_conv1d_v.weight"),
            ])?;
            let forget = kda_projection_name(g, l, "ssm_f.weight", "ssm_f_a.weight")?;
            wload(&[&forget])?;
            wload(&[&p("ssm_beta.weight")])?;
            wload(&[&p("ssm_a")])?;
            wload(&[&p("ssm_dt.bias")])?;
            wload(&[&p("ssm_norm.weight")])?;
            let gate = kda_projection_name(g, l, "ssm_g.weight", "ssm_g_a.weight")?;
            wload(&[&gate])?;
            wload(&[&p("attn_output.weight")])?;
        } else if is_delta {
            wload(&[&p("attn_qkv.weight")])?;
            wload(&[&p("attn_gate.weight")])?;
            wload(&[&p("ssm_conv1d.weight")])?;
            wload(&[&p("ssm_alpha.weight")])?;
            wload(&[&p("ssm_beta.weight")])?;
            wload(&[&p("ssm_a")])?;
            wload(&[&p("ssm_dt.bias")])?;
            wload(&[&p("ssm_norm.weight")])?;
            wload(&[&p("ssm_out.weight")])?;
        } else if fuse_qkv {
            wload(&[
                &p("attn_q.weight"),
                &p("attn_k.weight"),
                &p("attn_v.weight"),
            ])?;
        } else {
            wload(&[&p("attn_q.weight")])?;
            wload(&[&p("attn_k.weight")])?;
            if has_wv[l] {
                wload(&[&p("attn_v.weight")])?;
            }
        }
        // Qwen2/2.5 q/k/v projection biases (small f32 [out_f] vectors). Loaded AFTER the q/k/v
        // weights so the upload order matches the `wpush` order below.
        if c.qkv_bias {
            wload(&[&p("attn_q.bias")])?;
            wload(&[&p("attn_k.bias")])?;
            wload(&[&p("attn_v.bias")])?;
        }
        if qk_norm && !is_delta && !is_mla && !is_kda {
            wload(&[&p("attn_q_norm.weight")])?;
            wload(&[&p("attn_k_norm.weight")])?;
        }
        // V4's output projection is the low-rank `attn_output_a`/`_b` pair loaded above; it has
        // no single `attn_output` tensor, so it is excluded here alongside MLA and DeltaNet.
        if !is_delta && !is_mla && !is_kda && !is_dsv4 {
            wload(&[&p("attn_output.weight")])?;
        }
        if c.qwen4exp && c.is_qwen_hybrid_attn_layer(l) {
            if fuse_qsa_prepare {
                wload(&[&p("indexer.k_norm.weight")])?;
                wload(&[&p("indexer.q_norm.weight")])?;
                wload(&[&p("indexer.q_proj.weight"), &p("indexer.k_proj.weight")])?;
            } else {
                for name in [
                    "indexer.k_norm.weight",
                    "indexer.k_proj.weight",
                    "indexer.q_norm.weight",
                    "indexer.q_proj.weight",
                ] {
                    wload(&[&p(name)])?;
                }
            }
        }
        if c.is_ple_layer(l) {
            for name in [
                "ple_key.weight",
                "ple_value.weight",
                "ple_norm_key.weight",
                "ple_norm_query.weight",
                "ple_norm_conv.weight",
                "ple_conv1d.weight",
            ] {
                wload(&[&p(name)])?;
            }
        }
        // bitnet SubLN: the attention-output RMSNorm sits BETWEEN the attention op and `wo` in
        // the graph, but load order is arbitrary as long as `wpush` mirrors it — kept right
        // after `attn_output` (its logical neighbor). `[n_embd]`, resident (small f32 norm).
        if c.sub_norm && !is_delta {
            wload(&[&p("attn_sub_norm.weight")])?;
        }
        if gemma {
            wload(&[&p("post_attention_norm.weight")])?;
        }
        // qwen35 names its post-mixer/pre-FFN norm `post_attention_norm.weight` on BOTH layer
        // kinds (not `ffn_norm.weight`) — same role (`lw.ffn_norm`), different tensor name.
        let ffn_norm_name = if c.qwen35 {
            "post_attention_norm.weight"
        } else {
            "ffn_norm.weight"
        };
        if !c.qwen4exp {
            wload(&[&p(ffn_norm_name)])?;
        }
        if c.dual_moe() {
            // Dual FFN: dense GeGLU (n_ff=2112) ∥ 128-expert MoE (fused gate_up_exps + a
            // per-expert down scale), summed — see docs/diffusion-gemma.md's FFN wiring. Shared
            // by diffusion-gemma and the autoregressive gemma4 MoE (26B-A4B); identical tensors.
            // `fuse_gu`: one concatenated [2*nff,ne] gate+up tensor (see the comment at its
            // definition) instead of two separate n_ff=2112 tensors.
            if fuse_gu {
                wload(&[&p("ffn_gate.weight"), &p("ffn_up.weight")])?;
            } else {
                wload(&[&p("ffn_gate.weight")])?;
                wload(&[&p("ffn_up.weight")])?;
            }
            wload(&[&p("ffn_down.weight")])?;
            wload(&[&p("post_ffw_norm_1.weight")])?;
            wload(&[&p("pre_ffw_norm_2.weight")])?;
            wload(&[&p("ffn_gate_inp.weight")])?;
            wload(&[&p("ffn_gate_inp.scale")])?;
            wload(&[&p("ffn_gate_up_exps.weight")])?;
            wload(&[&p("ffn_down_exps.weight")])?;
            wload(&[&p("ffn_down_exps.scale")])?;
            wload(&[&p("post_ffw_norm_2.weight")])?;
        } else if c.moe.is_some() && c.is_moe_layer(l) {
            // qwen3moe / qwen35moe / llama4 (MoE layer): router + stacked per-expert gate/up/
            // down banks. (llama4 interleaves dense layers on `moe_interleave_step`; those fall
            // through to the dense branches below — Scout's step==1 makes every layer MoE.)
            wload(&[&p("ffn_gate_inp.weight")])?;
            let fused = g
                .tensors()
                .iter()
                .any(|t| t.name == p("ffn_gate_up_exps.weight"));
            layer_fused_experts[l] = fused;
            if fused {
                wload(&[&p("ffn_gate_up_exps.weight")])?;
            } else {
                wload(&[&p("ffn_gate_exps.weight")])?;
                wload(&[&p("ffn_up_exps.weight")])?;
            }
            wload(&[&p("ffn_down_exps.weight")])?;
            if c.deepseek2 || c.bailingmoe3 {
                let ep_name = p("exp_probs_b.bias");
                if g.tensors().iter().any(|t| t.name == ep_name) {
                    wload(&[&ep_name])?;
                    layer_has_epb[l] = true;
                }
            }
            if c.deepseek4 {
                // Hash-routed MoE: the first `hash_layer_count` layers pick their experts from
                // a token-id → expert-id table INSTEAD of scoring the router bias, so the two
                // tensors are mutually exclusive per layer — `deepseek4.cpp` creates exactly
                // one of them. A V4 file is not optional about either (unlike deepseek2's
                // `exp_probs_b`, which the pre-V3 GGUFs simply do not have).
                if c.is_hash_moe_layer(l) {
                    wload(&[&p("ffn_gate_tid2eid.weight")])?;
                } else {
                    if c.deepseek41.is_some() {
                        wload(&[&p("exp_probs_b.bias"), &p("exp_probs_b_vl.bias")])?;
                    } else {
                        wload(&[&p("exp_probs_b.bias")])?;
                    }
                    layer_has_epb[l] = true;
                }
            }
            if c.shexp_ff > 0 {
                // Shared expert (qwen35moe / llama4): a dense SwiGLU FFN alongside the routed
                // bank. qwen35moe gates it by a per-token sigmoid (`ffn_gate_inp_shexp`); llama4
                // has no gate tensor and sums it in plain — see `FfnW::Moe`'s `shexp` field.
                if c.shexp_gated {
                    wload(&[&p("ffn_gate_inp_shexp.weight")])?;
                }
                wload(&[&p("ffn_gate_shexp.weight")])?;
                wload(&[&p("ffn_up_shexp.weight")])?;
                wload(&[&p("ffn_down_shexp.weight")])?;
            }
        } else if fuse_gu {
            wload(&[&p("ffn_gate.weight"), &p("ffn_up.weight")])?;
            wload(&[&p("ffn_down.weight")])?;
        } else {
            wload(&[&p("ffn_gate.weight")])?;
            wload(&[&p("ffn_up.weight")])?;
            wload(&[&p("ffn_down.weight")])?;
        }
        // bitnet SubLN: the FFN-intermediate RMSNorm (`[n_ff]`) applied BEFORE `ffn_down` in the
        // graph; loaded here to mirror the `wpush` order below. Only bitnet is dense-gated AND
        // `sub_norm`, so this never fires on a MoE/dual-FFN layer.
        if c.sub_norm {
            wload(&[&p("ffn_sub_norm.weight")])?;
        }
        if gemma {
            wload(&[&p("post_ffw_norm.weight")])?;
        }
        if e2b {
            // gemma4 E2B per-layer input-embedding application weights.
            wload(&[&p("inp_gate.weight")])?;
            wload(&[&p("proj.weight")])?;
            wload(&[&p("post_norm.weight")])?;
        }
    }
    // Qwen3.8's final grouped HC mixer replaces output_norm and is stored before the LM head.
    // Every other architecture keeps the original output_norm-first order exactly.
    if c.qwen4exp {
        for name in [
            "output_hc_norm.weight",
            "output_hc_down.weight",
            "output_hc_up.weight",
        ] {
            wload(&[name])?;
        }
    } else {
        wload(&["output_norm.weight"])?;
    }
    // LM head = `output.weight`, or (tied) the quantized `token_embd.weight` mapped from the
    // mmap and dequantized per-row by `Op::Linear` — same f32 values as the host embedding.
    let mtp_lm_head_index = wload_count.get();
    if g.tensors().iter().any(|t| t.name == "output.weight") {
        wload(&["output.weight"])?;
    } else {
        wload(&["token_embd.weight"])?;
    }
    // DeepSeek V4's hyper-connection HEAD: the model-level triple that collapses the `hc_mult`
    // parallel residual streams back to one vector before `output_norm`. Model-level, not
    // per-layer (`output_hc_*`, no `blk.` prefix) — same standing as `output_norm`/`output`
    // above, which is why they load here rather than in the layer loop.
    if c.deepseek4 && c.deepseek41.is_none() {
        wload(&["output_hc_fn.weight"])?;
        wload(&["output_hc_base.weight"])?;
        wload(&["output_hc_scale.weight"])?;
    }
    // GPU embed gather: untied models upload the quantized token_embd as one extra weight
    // slot (tied models reuse the lm_head slot above — same tensor). Order-sensitive:
    // mirrors `build`'s `w_embd` wpush, right after `w_lm`.
    let mut mtp_token_embd_index = mtp_lm_head_index;
    if gpu_embed && untied_lm {
        mtp_token_embd_index = wload_count.get();
        wload(&["token_embd.weight"])?;
    }
    // gemma4-E2B on-device per-layer gather: the (large, quantized) per-layer token
    // embedding table. Mirrors `build`'s `w_ple` wpush.
    if gpu_ple {
        wload(&["per_layer_token_embd.weight"])?;
    }
    // diffusion-gemma: top-level self-conditioning gated MLP. LOADED (occupies a weight-buffer
    // slot like any other tensor) but NOT READ by any Op this phase — Phase 1 is the
    // encoder-only causal prefill, which runs with self-conditioning permanently off (see
    // docs/diffusion-gemma.md); the canvas denoise graph (Phase 2+) is the first reader.
    // Loaded BEFORE the e2b block (mutually exclusive with it — no model is both) so the
    // `debug_assert_eq!` below, which indexes `wspecs` directly, isn't straddled by a later
    // `wload` call (the closure's mutable borrow of `wspecs` would conflict with that read).
    if c.diffusion_gemma {
        wload(&["self_cond_pre_norm.weight"])?;
        wload(&["self_cond_gate.weight"])?;
        wload(&["self_cond_up.weight"])?;
        wload(&["self_cond_down.weight"])?;
    }
    // gemma4 E2B: the per-layer input-embedding projection weights, native-uploaded like any
    // other weight (model_proj stays bf16 — the seam's native bf16 GEMV/GEMM reads it directly;
    // proj_norm is f32). The GPU graph prologue (in `build`, below) runs the GEMV + RMSNorm that
    // used to be a host loop. Declared here (in upload order) — `build` pushes the matching
    // handles right after `w_lm`/before `v_ones`.
    if e2b {
        wload(&["per_layer_model_proj.weight"])?;
        wload(&["per_layer_proj_norm.weight"])?;
        // Sanity-check the two uploads landed with the shapes the GPU prologue assumes
        // (model_proj is `[n_layer*npl, n_embd]`, proj_norm is `[npl]`).
    }
    let mut allocation_specs = weight_groups
        .iter()
        .map(|group| {
            let names: Vec<&str> = group.iter().map(String::as_str).collect();
            super::weight_upload::describe(c, g.tensors(), &names).map(|layout| layout.spec)
        })
        .collect::<AResult<Vec<_>>>()?;
    // Weightless normalization constants are ordinary resident allocations too, in the same
    // order as the uploads below. Include them so a missing allocation never steals a tail.
    for (enabled, name, elements) in [
        (gemma4, "@v_ones", max_hd),
        (c.dual_moe(), "@router_ones", ne),
        (c.kq_l2norm, "@qk_ones", c.head_dim),
        (c.deepseek4, "@hc_ones", c.hc_mult.saturating_mul(ne)),
        (
            c.deepseek41.is_some(),
            "@dsv41_pool_zeros",
            c.head_dim * c.compress_ratios.iter().copied().max().unwrap_or(1).max(1),
        ),
    ] {
        if enabled {
            allocation_specs.push(super::WeightUploadSpec {
                name: name.into(),
                bytes: elements
                    .checked_mul(4)
                    .ok_or_else(|| anyhow!("weight constant size overflow: {name}"))?,
                direct_mmap: false,
            });
        }
    }
    Ok(ColdWeightPlan {
        groups: weight_groups,
        specs: allocation_specs,
        layer_has_epb,
        layer_fused_experts,
        mtp_lm_head_index,
        mtp_token_embd_index,
    })
}

fn take_verify_hidden_rows(hidden: &mut Vec<f32>, rows: std::ops::Range<usize>) -> Vec<f32> {
    if rows.start == 0 && rows.end == hidden.len() {
        std::mem::take(hidden)
    } else {
        hidden[rows].to_vec()
    }
}

fn parallel_verify_rows(lengths: impl IntoIterator<Item = usize>) -> AResult<usize> {
    let mut lengths = lengths.into_iter();
    let rows = lengths
        .next()
        .ok_or_else(|| anyhow!("target Verify needs at least one lane"))?;
    anyhow::ensure!(
        (2..=crate::mtp::DRAFT_TOKENS).contains(&rows),
        "target Verify suffix width {rows} must be 2..=4"
    );
    anyhow::ensure!(
        lengths.all(|length| length == rows),
        "target Verify needs uniform suffix widths across lanes"
    );
    Ok(rows)
}

#[allow(clippy::too_many_arguments)]
pub(super) fn validate_parallel_target_verify(
    be: &dyn Backend,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    feeds: &[Vec<u32>],
    mrope_plans: &[Option<&crate::seam::MropePlan>],
    primary: &Option<SeamKv>,
    peers: &[SeamKv],
) -> AResult<usize> {
    anyhow::ensure!(
        super::target_verify_enabled(cfg, ec),
        "target Verify is unsupported or its exact recurrent trace settings are disabled"
    );
    anyhow::ensure!(
        be.name() == "vulkan"
            && be.capabilities().embed_gather
            && g.tensors()
                .iter()
                .find(|t| t.name == "token_embd.weight")
                .is_some_and(|t| infr_vulkan::linear::embed_gather_supported(t.dtype)),
        "target Verify requires supported GPU token embeddings"
    );
    anyhow::ensure!(
        !feeds.is_empty()
            && feeds.len() == mrope_plans.len()
            && feeds.len() == peers.len() + 1
            && primary.is_some(),
        "target Verify needs one initialized target per feed"
    );
    anyhow::ensure!(
        feeds.len() == 1 || cfg.supports_parallel_token_rows(),
        "parallel target Verify lanes need validated independent-row bindings"
    );
    anyhow::ensure!(
        !mrope_plans.iter().any(Option::is_some) || cfg.qwen35 || cfg.qwen4exp,
        "multimodal target Verify needs the Qwen position participant"
    );
    anyhow::ensure!(
        !mrope_plans.iter().any(Option::is_some) || mrope_plans[0].is_some(),
        "multimodal target Verify must place a multimodal lane first"
    );
    let primary = primary.as_ref().expect("checked warm primary");
    let mut lengths = Vec::with_capacity(feeds.len());
    for (lane, (feed, slot)) in feeds
        .iter()
        .zip(std::iter::once(primary).chain(peers))
        .enumerate()
    {
        let start = slot.cached_len();
        let rows = feed
            .len()
            .checked_sub(start)
            .ok_or_else(|| anyhow!("target Verify lane {lane} does not extend its target"))?;
        anyhow::ensure!(
            feed.len() <= slot.max_ctx()
                && feed.len() <= u32::MAX as usize
                && feed[..start] == slot.cached[..],
            "target Verify lane {lane} must extend its exact committed prefix within capacity"
        );
        validate_token_ids(feed, cfg.vocab)?;
        lengths.push(rows);
    }
    let rows = parallel_verify_rows(lengths)?;
    for slot in std::iter::once(primary).chain(peers) {
        slot.mtp_validate_delta_trace(rows)?;
    }
    let batch = rows
        .checked_mul(feeds.len())
        .filter(|&batch| batch <= u32::MAX as usize)
        .ok_or_else(|| anyhow!("target Verify batch size overflows"))?;
    let fixed = primary
        .mtp_verify_bufs
        .as_ref()
        .ok_or_else(|| anyhow!("target Verify has no preallocated fixed buffers"))?;
    anyhow::ensure!(
        fixed.ids.len_bytes() / 4 >= batch
            && fixed.positions.len_bytes() / 4 >= batch
            && fixed.positions4.len_bytes() / 16 >= batch
            && fixed.logits.len_bytes() / 4 / cfg.vocab.max(1) >= batch
            && fixed.h_out.len_bytes() / 4 / super::target_verify_hidden_width(cfg).max(1) >= batch,
        "target Verify fixed buffers cannot hold {batch} rows"
    );
    Ok(rows)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn generate_dense_backend_parallel_mtp_verify(
    be: &dyn Backend,
    bind_weight: &BindWeight,
    g: &Gguf,
    cfg: &Config,
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    feeds: &[Vec<u32>],
    mrope_plans: &[Option<&crate::seam::MropePlan>],
    primary: &mut Option<SeamKv>,
    peers: &mut [SeamKv],
    want_ctx: usize,
    ids: &mut Vec<Vec<u32>>,
    logits: &mut Vec<Vec<f32>>,
    hidden: &mut Vec<Vec<f32>>,
    want_hidden: bool,
) -> AResult<()> {
    let rows_per_lane =
        validate_parallel_target_verify(be, g, cfg, ec, feeds, mrope_plans, primary, peers)?;
    let prepared = std::iter::once(primary.as_ref().unwrap().cached_len())
        .chain(peers.iter().map(SeamKv::cached_len))
        .map(|start| PreparedParallelPrompt {
            start,
            checkpoint_boundaries: [None; super::TURN_CHECKPOINT_COUNT],
        })
        .collect::<Vec<_>>();
    let mut request = ParallelMtpVerifyRequest {
        feeds,
        mrope_plans,
        peers,
        prepared: &prepared,
        ids,
        logits,
        hidden,
        rows_per_lane,
        want_hidden,
    };
    generate_dense_backend_inner(
        be,
        bind_weight,
        g,
        cfg,
        ec,
        token_embd,
        None,
        &feeds[0],
        0,
        |_| {},
        primary,
        want_ctx,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        None,
        mrope_plans[0],
        None,
        None,
        Some(&mut request),
        None,
        None,
        None,
    )?;
    Ok(())
}

#[allow(clippy::too_many_arguments)]
#[cfg_attr(infr_profile, infr_prof::instrument)]
fn generate_dense_backend_inner(
    be: &dyn Backend,
    bind_weight: &BindWeight,
    g: &Gguf,
    cfg: &Config,
    // The ENGINE configuration this whole forward reads its knobs from — `kv.*`, `spec.*`,
    // `sampling.*`, `device.ubatch*`, `kernels.{qkv_fuse,gated_rmsnorm}` and the `prof.*`
    // diagnostics. BORROWED for the call (R6): every value it feeds is hoisted into a local
    // ABOVE the decode loop, so a token costs no field walk and certainly no clone.
    ec: &EngineConfig,
    token_embd: TokenEmbd<'_>,
    ple: Option<&PerLayerEmbd>,
    prompt: &[u32],
    max_new: usize,
    mut on_token: impl FnMut(u32),
    state: &mut Option<SeamKv>,
    want_ctx: usize,
    mut constraint: Option<&mut crate::grammar::Constraint>,
    verify: Option<&mut Vec<f32>>,
    // GPU-resident MTP verify accept (issue #31): when `Some` alongside `verify`, the VERIFY
    // branch appends a per-row `Op::Argmax` to the batched forward and downloads the m u32
    // greedy ids into this (leaving `verify`'s logits vec EMPTY — only m×4 bytes cross the bus,
    // not m×vocab×4). Falls back to the full-logits download (this vec left empty, `verify`
    // filled as before) when the backend lacks `Capabilities::argmax_rows`, when a grammar
    // constraint needs host logits, or under INFR_NO_GPU_ARGMAX / INFR_NO_GPU_MTP_ACCEPT (A/B).
    // The caller must handle both shapes (`ids.is_empty()` = host path). `None` everywhere but
    // the MTP driver's `run_verify`.
    verify_ids: Option<&mut Vec<u32>>,
    // Phase-1 DiffusionGemma validation hook: captures the LAST prompt token's raw logits (the
    // per-token loop's first `is_decode` row, i.e. the causal-prefill result) without disturbing
    // the sampled continuation. `None` everywhere else. Unlike `verify` (a batched m-row forward,
    // MoE-incompatible — see its guard below) this rides the existing rows==1 per-token loop, so
    // it works for MoE/diffusion-gemma models too.
    mut logits_out: Option<&mut Vec<f32>>,
    // MTP Phase 1 (issue #33, docs/mtp.md): captures the target hidden rows consumed by the MTP
    // head. Ordinary decode captures the frontier row and speculative VERIFY captures all rows.
    // Qwen3.8 prompt prime also captures all rows while projecting only its frontier through the
    // vocabulary head. `None` everywhere else (no extra op or download).
    mut h_out: Option<&mut Vec<f32>>,
    // Phase-2 DiffusionGemma canvas denoise (see `DenoiseReq`'s doc). `None` everywhere else.
    denoise_req: Option<DenoiseReq>,
    // Stable rendered-history boundary for the rolling recurrent conversation checkpoint.
    // `None` on bench, one-shot, MTP, diffusion, and every caller that does not own chat history.
    turn_checkpoint: Option<TurnCheckpoint>,
    // The in-flight SEQUENCE's own state (`infr serve`): its sampling overrides, its stop-sequence
    // abort latch, and its turn on the GPU baton.
    //
    // Explicitly per-SEQUENCE. This used to be
    // a `thread_local!`, which was only sound while one generation owned one thread; N concurrent
    // sequences make that wrong by construction — see `crate::sampling::RequestCtx`.
    //
    // `None` on every non-serve path (run / bench / every test / both goldens / MTP): sampling then
    // resolves purely from the env, no abort latch is polled, and no gate is taken — byte-for-byte
    // the pre-existing behavior.
    req: Option<&crate::sampling::RequestCtx>,
    // Vulkan paged-MoE cold loads defer their elastic arena until fixed allocations are resident.
    // Every other backend/path passes None; the hook is invoked exactly once before dynamic state.
    finish_fixed_allocations: Option<&dyn Fn() -> AResult<()>>,
    // Vision request plan. `None` keeps every existing text-only graph and upload unchanged.
    mm: Option<&crate::seam::MropePlan>,
    parallel_decode: Option<&mut ParallelDecodeRequest<'_, '_>>,
    mut parallel_prefill: Option<&mut ParallelPrefillRequest<'_>>,
    parallel_mtp_verify: Option<&mut ParallelMtpVerifyRequest<'_>>,
    prepared_single: Option<PreparedParallelPrompt>,
    mut mtp_prefill_sink: Option<&mut dyn MtpPrefillHiddenSink>,
    stage_forward: Option<&mut StageForward<'_>>,
) -> AResult<(Vec<u32>, GenStats)> {
    let c = cfg;
    let stage_span = stage_forward.as_ref().map(|s| s.first..s.end);
    let stage_decode = stage_forward.as_ref().is_some_and(|stage| stage.decode);
    let stage_scope = stage_span
        .clone()
        .map(|layers| super::layer_scope::LayerScope {
            layers,
            total_layers: c.n_layer,
        });
    let state_trace = ec.debug.state_trace;
    let expert_prefetch = c.qwen4exp && ec.paging.expert_prefetch;
    let state_was_cold = state.is_none();
    // Backend capabilities are a per-backend invariant; query ONCE (each call clones an owned
    // struct with a heap `String name`) and read fields off the cached copy below.
    let caps = be.capabilities();
    let (ne, nh) = (c.n_embd, c.n_head);
    // gemma4: per-layer SWA/full dims differ; size shared scratch + KV by the max over layers.
    let max_hd = c.max_head_dim();
    let max_kvrow = c.max_n_kv() * max_hd;
    let max_qrow = nh * max_hd;
    // DeepSeek2 MLA: per-layer dims are uniform (no SWA/full variation), but the max calc is for
    // uniform models anyway.
    let mla_key_len = if c.deepseek2 || c.bailingmoe3 {
        c.kv_lora_rank + c.qk_rope_dim
    } else {
        0
    };
    let mla_qhead = if c.deepseek2 || c.bailingmoe3 {
        c.head_k_mla + c.qk_rope_dim
    } else {
        0
    };
    let mla_qrow = nh * mla_qhead;
    let nff = c.n_ff; // max FFN width
    let gemma = c.gemma;
    let gemma4 = c.gemma4;
    let qk_norm = c.qk_norm;
    let act = if gemma {
        Activation::Gelu
    } else {
        Activation::Silu
    };
    // gemma4 E2B (gemma3n): per-layer input embeddings + KV-layer sharing.
    let e2b = c.n_embd_per_layer > 0;
    let npl = c.n_embd_per_layer;

    // Session-stable derivations (per-layer tensor scans + real dequants, all pure in
    // `(caps, g, c, env)`): computed ONCE at cold init, stashed in `SeamKv`, and reused via `Arc`
    // on every warm call / fork instead of re-running the O(n_layer × n_tensors) scans + the
    // gemma4/diffusion `load_tensor_dequant`s per request. `has_wv`/`out_scale`/`dec_out_scale`/
    // `rope_freqs`/`fuse_gu`/`fuse_qkv`/`moe_batched_ok` all live here — see `SessionStable`.
    let stable: std::sync::Arc<SessionStable> = match state.as_ref() {
        Some(kv) => std::sync::Arc::clone(&kv.stable),
        None => std::sync::Arc::new(session_stable(be, g, c, ec)?),
    };
    // Local views into the session-stable derivations (the code below reads these under their
    // original names; `rope_freqs` is read directly as `stable.rope_freqs` at its two sites).
    let has_wv = &stable.has_wv;
    let out_scale = &stable.out_scale;
    let dec_out_scale = &stable.dec_out_scale;
    let fuse_gu = &stable.fuse_gu;
    let fuse_qkv = &stable.fuse_qkv;
    let fuse_qsa_prepare = stable.fuse_qsa_prepare;
    let fuse_delta_ab = stable.fuse_delta_ab;
    let fuse_qwen_hc_down_inject = stable.fuse_qwen_hc_down_inject;
    let kda_qkv_fused = &stable.kda_qkv_fused;
    let moe_batched_ok = stable.moe_batched_ok;

    // qwen35 DeltaNet silu-gated RMSNorm fusion (decode op-fusion campaign): QkNorm's per-head
    // rmsnorm write is immediately read-after-write by the z-gate GatedAct — a real barrier on
    // backends that track hazards (Vulkan). `Op::GatedRmsNorm` collapses the pair into one
    // dispatch with bit-identical math (same reduction, elementwise gate multiply added on
    // store). `kernels.gated_rmsnorm` (`INFR_NO_GATED_RMSNORM`, inverted) forces the split form
    // for A/B (default = fuse).
    let fuse_gated_rmsnorm = caps.gated_rmsnorm && ec.kernels.gated_rmsnorm;

    // GPU embed gather (Op::EmbedGather, task #28): the host feeds token IDS (4 bytes each) and
    // the device gathers+dequantizes the embedding rows from the resident quantized table —
    // decode and prefill stop uploading f32 embedding rows entirely (a 512-token prefill chunk
    // was 4*n_embd*512 = ~8 MiB of host-embedded f32; now it's 2 KiB of ids). Tied-lm_head models
    // reuse the already-uploaded lm_head buffer (same tensor); untied models upload token_embd
    // once more (extra VRAM = its on-disk size). INFR_NO_GPU_EMBED forces the host path (A/B).
    let untied_lm = g.tensors().iter().any(|t| t.name == "output.weight");
    let gpu_embed = gpu_embed_enabled(&caps, g, c, ec);
    // DeepSeek V4 hash-routed MoE: `build` declares the token-id Input for its `Op::GatherI32`
    // selection gathers even when `gpu_embed` is false, so the decode loop uploads the id and the
    // binder binds it under this flag too. Mirrors `build`'s own `hash_gather` (which is per-SPAN;
    // V4 is only ever built as the whole model, see the assert there).
    let hash_ids = c.deepseek4 && (0..c.n_layer).any(|l| c.is_hash_moe_layer(l));
    // gemma4-E2B: gather the per-layer TOKEN embedding rows on-device too (the same
    // Op::EmbedGather, table = per_layer_token_embd, scale = sqrt(npl)) — the last host-side
    // per-token gather. Costs the quantized table's on-disk size in VRAM (uploaded once);
    // unlocks the chained decode for E2B (its host ipl gather was the stale-rows blocker).
    let gpu_ple = gpu_ple_enabled(g, c, gpu_embed);

    // KV cache dtype, chosen PER-SIDE (K and V independent, like llama's --cache-type-k /
    // --cache-type-v). Q8_0 stores 34 bytes / 32 elems — half the f16 footprint and bandwidth.
    //   INFR_KV_TYPE_K / INFR_KV_TYPE_V ∈ {f16, q8_0}  (per-side override)
    //   INFR_KV_Q8=1                                    legacy alias: any side not otherwise set → q8_0
    // Per-side KV dtype, chosen from INFR_KV_TYPE_K/V (llama's --cache-type-k/-v). The graph decl
    // carries the dtype and the env is stable for the process, so a warm session and its rebuilt
    // graphs always agree. Gates: Q8_0 needs each layer's KV row (n_kv*head_dim) 32-block-aligned and
    // a backend with the Q8 read/write (cpu/vulkan/metal). TurboQuant (turbo2/3/4) is WHT-rotated,
    // 128-elem blocks = head_dim slices, so it needs head_dim%128; it runs on cpu/vulkan/metal —
    // natively on CPU, through a dequant→f16 prepass on both GPUs. The mainline low-bit quants
    // (q4_0/q4_1/q5_0/q5_1/iq4_nl) + f32/bf16 run on those same three backends; the block quants
    // need 32-alignment. All of these are footprint knobs, not speed knobs — a prepass format
    // re-expands the whole prefix every token.
    // The 32-block layout gate. The placement estimator's own pin gate (`kv_q8_layout_ok`) is this
    // AND `!deepseek2`, so a pinned q8 can never be gated back to f16 here against an estimate that
    // priced it at q8; the MLA exclusion it adds is a kernel-dtype fact, applied below per backend
    // (`crate::seam::mla_kv_fmt`) rather than here, because the CPU's MLA arm reads every KV dtype.
    let kv_align_ok = crate::seam::kv_row_align_ok(c);
    let kv_q8_backend = matches!(be.name(), "metal" | "cpu" | "vulkan");
    // TurboQuant (turbo2/3/4): CPU + Vulkan + Metal (both GPUs use a dequant→f16 prepass); needs
    // head_dim % 128 (a WHT group is a 128-elem head_dim slice).
    let kv_turbo_ok = matches!(be.name(), "cpu" | "vulkan" | "metal")
        && (0..c.n_layer).all(|l| c.layer_head_dim(l).is_multiple_of(128));
    // Mainline low-bit block quants (q4_0/…/iq4_nl): CPU + Vulkan + Metal; need 32-block alignment.
    let blk_ok = matches!(be.name(), "cpu" | "vulkan" | "metal") && kv_align_ok;
    // Dense f32/bf16 KV: CPU + Vulkan + Metal. Vulkan/Metal store dense; f32 reads natively (its
    // own f32 attention), bf16 reads via a cast→f16 prepass.
    let dense_ok = matches!(be.name(), "cpu" | "vulkan" | "metal");
    // The requested format's NAME is parsed by the shared grammar (`infr_core::budget`, the same
    // table the placement estimator prices with); only the per-format CAPABILITY gates below are
    // the runner's, since they turn on this backend and this model's layout. A request that fails
    // its gate — or a name nothing recognizes — falls through to the default ladder exactly as
    // the old inline match did.
    // `want` is the config's already-parsed dtype (`budget::parse_kv_dtype`, applied once in the
    // env/file/CLI layer). A name nothing recognizes yields `None` here AND leaves `*_specified`
    // true, which is exactly today's split (§11 decision 8): it falls through to the ladder below
    // while still having suppressed auto-q8 up in the placement.
    let automatic_q8 =
        be.name() == "vulkan" && (crate::seam::kv_auto_q8() || crate::seam::kv_default_q8(c, ec));
    let parse_kv_fmt =
        |want: Option<DType>| -> DType {
            match want {
                Some(dt @ (DType::Turbo2 | DType::Turbo3 | DType::Turbo4)) if kv_turbo_ok => dt,
                Some(DType::Q8_0) if kv_align_ok && kv_q8_backend => DType::Q8_0,
                Some(
                    dt @ (DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::Iq4Nl),
                ) if blk_ok => dt,
                Some(dt @ (DType::Bf16 | DType::F32)) if dense_ok => dt,
                Some(DType::F16) => DType::F16,
                // unset/unknown/gated-out → legacy `kv.force_q8` alias (both sides q8) or f16.
                _ if ec.kv.force_q8 && kv_align_ok && kv_q8_backend => DType::Q8_0,
                // Vulkan's automatic Q8 choice. Backend and layout gates keep it out of CPU/Metal and
                // out of models whose cache rows cannot carry Q8_0 blocks.
                _ if automatic_q8 && kv_align_ok => DType::Q8_0,
                _ => DType::F16,
            }
        };
    let mut k_fmt = parse_kv_fmt(ec.kv.type_k);
    let mut v_fmt = parse_kv_fmt(ec.kv.type_v);
    // Metal's Q8 and F32 KV use native-read attention that reads BOTH sides as one dtype, so a
    // mixed request with q8/f32 on one side would misread the other — clamp those to coupled f16.
    // The prepass formats (block quants / bf16 / turbo) expand each side to its own f16 scratch, so
    // they compose freely with each other and with a native-f16 side (per-side, like Vulkan/CPU).
    if be.name() == "metal" && k_fmt != v_fmt {
        let native_read = |dt| matches!(dt, DType::Q8_0 | DType::F32);
        if native_read(k_fmt) || native_read(v_fmt) {
            k_fmt = DType::F16;
            v_fmt = DType::F16;
        }
    }
    // DeepSeek2 (MLA) on a GPU backend: the attention kernel reads the compressed KV row as f16
    // unconditionally, so the pair is forced to f16 — and a NAMED non-f16 format is refused here
    // rather than silently downgraded. `crate::seam::mla_kv_fmt` owns the rule and its argument.
    (k_fmt, v_fmt) = crate::seam::mla_kv_fmt(c, be.name(), ec, k_fmt, v_fmt)?;
    if c.qwen4exp
        && (!matches!(k_fmt, DType::F16 | DType::Q8_0)
            || !matches!(v_fmt, DType::F16 | DType::Q8_0))
    {
        return Err(anyhow!(
            "qwen4exp supports F16 and Q8_0 KV; got k={k_fmt:?}, v={v_fmt:?}"
        ));
    }

    // SWA ring KV: window layers allocate `min(want_ctx, window + ubatch)` rows and the backend
    // writes/reads position p at row `p % rows` (see `crate::seam::kv_rows` for the sizing and
    // the correctness argument, and `kv_ring_wanted` for the model/env gates). Requires the
    // backend's ring semantics (Vulkan + CPU; Metal indexes rows by position) and f16/q8 caches
    // on BOTH sides (the prepass formats keep full-context caches — documented scope gate).
    // Everything downstream (alloc, graph decl, rewind guard, fork/seed) derives from this ONE
    // flag; the env set is stable for the process, so warm sessions always recompute the same
    // value their buffers were sized with.
    let kv_ring = caps.kv_swa_ring
        && crate::seam::kv_ring_wanted(c, ec)
        && matches!(k_fmt, DType::F16 | DType::Q8_0)
        && matches!(v_fmt, DType::F16 | DType::Q8_0);

    // ── one-time session init: weights, KV cache, per-step IO (skipped when `state` is warm) ──
    if state.is_none() {
        // Every backend call below (alloc, upload) records into the shared Vulkan command pool, so
        // it must hold the GPU baton like any other step — see `StepGate`'s "correctness" note.
        // `infr serve` pre-forks its slots at startup, so a REQUEST never lands here; this is the
        // lazy `infr run` / CPU / Metal path, plus that startup fork itself.
        let _gp = req.and_then(|r| r.gate_pass());
        // Weight-load progress: opened HERE — the single weight-upload funnel every runner path
        // (CPU/Vulkan/Metal × one-shot/session/bench/serve) goes through — so no entry point can
        // load without it. The ticking lives in each backend's `alloc` (Weights/HostWeights);
        // backends without a display return a no-op scope. Guard drops when the init block ends.
        // ── upload weights in their NATIVE GGUF dtype (no host pre-dequant — the backend dequants
        //    lazily in `bytes_to_f32`, so a quant weight occupies ~quant size, not 8× f32). `wspecs`
        //    records each (dtype, numel) so `build` can declare the handle with the matching dtype; its
        //    order MUST equal the `g.weight()` order in `build` below. ──────────────────────────────────
        let mut wbufs: Vec<Box<dyn Buffer>> = Vec::new();
        let mut wspecs: Vec<(DType, usize)> = Vec::new();
        // Load one weight (zero-copy mmap slice — no alloc, no memcpy) or CONCATENATE several into
        // one owned buffer (the combined gate+up upload; same dtype, row-major concat of [nff, ne]
        // tensors = a valid [k*nff, ne] tensor). Records the native dtype + element count so
        // `build` declares the handle to match.
        // NEOX→NORM row permute (qwen2, `Config::permute_qk_neox`): qwen2's GGUF keeps attn_q/attn_k
        // in the HF rotate-half order (the converter only permutes llama-arch), but the no-qknorm
        // path's `Op::Rope` is the INTERLEAVED rotation. Reordering each head's rows at load —
        // new[2p] = old[p], new[2p+1] = old[p + rd/2], dims past rope_dim pass through — makes NORM
        // rope over the permuted projections equal NEOX over the originals (llama.cpp's convert-time
        // permute), with no kernel variant on any backend. Row reorder is quant-block-safe (blocks
        // run along the input dim, whole rows move). Returns the head count for a q/k tensor, or
        // None (no permute).
        let qk_perm_heads = |name: &str| -> Option<usize> {
            if !c.permute_qk_neox {
                return None;
            }
            if name.ends_with("attn_q.weight") || name.ends_with("attn_q.bias") {
                Some(c.n_head)
            } else if name.ends_with("attn_k.weight") || name.ends_with("attn_k.bias") {
                Some(c.n_kv)
            } else {
                None
            }
        };
        let permute_rows = |src: &[u8], heads: usize, row_b: usize| -> Vec<u8> {
            let (hd, rd) = (c.head_dim, c.rope_dim);
            let mut out = vec![0u8; src.len()];
            for h in 0..heads {
                for j in 0..hd {
                    let sj = if j < rd {
                        if j % 2 == 0 {
                            j / 2
                        } else {
                            j / 2 + rd / 2
                        }
                    } else {
                        j
                    };
                    let (d, s) = ((h * hd + j) * row_b, (h * hd + sj) * row_b);
                    out[d..d + row_b].copy_from_slice(&src[s..s + row_b]);
                }
            }
            out
        };
        // Enumerate the actual upload order once, before reading any weight payload. The very
        // same groups then drive upload; no independent architecture-specific size estimator.
        let weight_plan = cold_weight_plan(g, c, &caps, ec)?;
        let _weight_pb = be.weight_progress(Some(weight_plan.footprint()?.total()));
        let ColdWeightPlan {
            groups: weight_groups,
            specs: allocation_specs,
            layer_has_epb,
            layer_fused_experts,
            mtp_lm_head_index,
            mtp_token_embd_index,
        } = weight_plan;
        let mut allocation_batch = bind_weight.prepare(&allocation_specs)?;
        let mut wload = |names: &[&str]| -> AResult<()> {
            let info = |name: &str| {
                super::weight_upload::resolve(c, g.tensors(), name).map(|view| view.info)
            };
            let source_bytes = |name: &str| -> AResult<infr_gguf::TensorBytes> {
                let view = super::weight_upload::resolve(c, g.tensors(), name)?;
                let bytes = g.tensor_bytes_arc(&view.source_name)?;
                Ok(bytes.slice(view.source_offset..view.source_offset + view.info.nbytes)?)
            };
            // Bytes-per-row for the permute: a weight row is `n_embd` elements of the tensor's
            // dtype (block-aligned); a bias "row" is one f32.
            let row_bytes = |name: &str, dt: DType| -> usize {
                if name.ends_with(".bias") {
                    4
                } else {
                    infr_gguf::nbytes(dt, c.n_embd)
                }
            };
            let layout = super::weight_upload::describe(c, g.tensors(), names)?;
            if stage_scope
                .as_ref()
                .is_some_and(|scope| !scope.owns_weight(names[0]))
            {
                // Preserve the exact tensor index/descriptor, without touching unowned payloads.
                let (buffer, dtype) = bind_weight(
                    names[0],
                    WBytes::Owned(vec![0; 4]),
                    layout.dtype,
                    layout.numel,
                )?;
                wbufs.push(buffer);
                wspecs.push((dtype, layout.numel));
                return Ok(());
            }
            let (bytes, dt, numel) = if layout.rewrite == super::weight_upload::Rewrite::I2sF16 {
                // BitNet i2_s carries a per-TENSOR trailing f32 scale and an interleaved 128-group
                // packing (see `DType::I2S`) — neither composes with the per-row weight streaming
                // the seam does (permute_rows / row_bytes / the CPU Op::Linear all assume one quant
                // block per weight row, and the GPU has no i2_s kernel). Host-dequant to f16 ONCE
                // here; every downstream stage then treats it as a plain f16 weight. The f16
                // footprint (numel*2) is exactly what `weights::tensor_resident_bytes` already
                // prices for a non-`native_dense_supported` dtype, so the VRAM budget stays honest.
                let mut cat: Vec<u8> = Vec::new();
                let mut numel = 0usize;
                for name in names {
                    let i = info(name)?;
                    if i.dtype != DType::I2S {
                        return Err(anyhow!("wload concat dtype mismatch: {names:?}"));
                    }
                    numel += i.shape.iter().product::<usize>();
                    let tb = source_bytes(name)?;
                    let f32v = crate::dequant_block(DType::I2S, &tb).map_err(|e| anyhow!("{e}"))?;
                    let f16: Vec<u8> = f32v
                        .iter()
                        .flat_map(|&x| infr_gguf::dequant::f32_to_f16_sat(x).to_le_bytes())
                        .collect();
                    match qk_perm_heads(name) {
                        Some(heads) => cat.extend_from_slice(&permute_rows(
                            &f16,
                            heads,
                            row_bytes(name, DType::F16),
                        )),
                        None => cat.extend_from_slice(&f16),
                    }
                }
                (WBytes::Owned(cat), DType::F16, numel)
            } else if let [name] = names {
                let i = info(name)?;
                // MLA absorbed-form weights: the `mla` kernels (Vulkan/Metal) read wk_b/wv_b as
                // PLAIN f32, but GGUFs carry them quantized (Q5_0/Q4K on V2-Lite). Host-dequant to
                // f32 ONCE here — the same reason the I2S branch above dequants to f16 (no native
                // dequant kernel). Without this the kernel indexes ~1M floats into a ~1/5-size
                // quantized buffer → OOB GPU fault → device lost.
                if layout.rewrite == super::weight_upload::Rewrite::PleConvF32 {
                    let tb = source_bytes(name)?;
                    let src = crate::dequant_block(i.dtype, &tb).map_err(|e| anyhow!("{e}"))?;
                    let channels = c.hc_mult * c.n_embd;
                    let src_k = c.ple_conv_kernel;
                    let dst_k = (src_k - 1) * c.ple_ngram_size + 1;
                    if src.len() != channels * src_k {
                        return Err(anyhow!(
                            "{name}: {} values do not match {channels} channels x {src_k} taps",
                            src.len()
                        ));
                    }
                    let mut expanded = vec![0.0f32; channels * dst_k];
                    for ch in 0..channels {
                        for tap in 0..src_k {
                            expanded[ch * dst_k + tap * c.ple_ngram_size] = src[ch * src_k + tap];
                        }
                    }
                    let bytes = expanded.iter().flat_map(|&x| x.to_le_bytes()).collect();
                    (WBytes::Owned(bytes), DType::F32, expanded.len())
                } else if layout.rewrite == super::weight_upload::Rewrite::AbsorbedF32 {
                    let tb = source_bytes(name)?;
                    let numel = i.shape.iter().product();
                    let f32v = crate::dequant_block(i.dtype, &tb).map_err(|e| anyhow!("{e}"))?;
                    let bytes: Vec<u8> = f32v.iter().flat_map(|&x| x.to_le_bytes()).collect();
                    (WBytes::Owned(bytes), DType::F32, numel)
                } else {
                    let tb = source_bytes(name)?;
                    let numel = i.shape.iter().product();
                    match qk_perm_heads(name) {
                        Some(heads) => {
                            let rb = row_bytes(name, i.dtype);
                            (WBytes::Owned(permute_rows(&tb, heads, rb)), i.dtype, numel)
                        }
                        None => (WBytes::Mmap(tb), i.dtype, numel),
                    }
                }
            } else {
                // A fused group (qkv, gate+up). Its components are handed over as VIEWS, not as a
                // concatenated buffer: a binder that pages or streams the group registers their
                // file ranges and never wants the bytes, and materializing here would build — and
                // fault in — a multi-MiB copy per group only to drop it. `WBytes::materialize` joins
                // them for the binders that do read bytes.
                //
                // A permuted component (qwen2 q/k) is a load-time REWRITE with no on-disk form, so
                // any group containing one falls back to the owned concat.
                let mut parts = Vec::with_capacity(names.len());
                let mut numel = 0usize;
                let mut permuted = false;
                let dt = info(names[0])?.dtype;
                for name in names {
                    let i = info(name)?;
                    if i.dtype != dt {
                        return Err(anyhow!("wload concat dtype mismatch: {names:?}"));
                    }
                    numel += i.shape.iter().product::<usize>();
                    parts.push(source_bytes(name)?);
                    permuted |= qk_perm_heads(name).is_some();
                }
                if !permuted {
                    (WBytes::Concat(parts), dt, numel)
                } else {
                    let mut cat = Vec::new();
                    for (name, tb) in names.iter().zip(&parts) {
                        match qk_perm_heads(name) {
                            Some(heads) => {
                                cat.extend_from_slice(&permute_rows(tb, heads, row_bytes(name, dt)))
                            }
                            None => cat.extend_from_slice(tb),
                        }
                    }
                    (WBytes::Owned(cat), dt, numel)
                }
            };
            // bind_weight returns the EFFECTIVE dtype the buffer holds (the GPU binder may convert float
            // weights to f16), so the graph declares the handle to match what the backend will read.
            if (bytes.len(), dt, numel) != (layout.spec.bytes, layout.dtype, layout.numel) {
                return Err(anyhow!(
                    "weight upload layout drift for {}: planned {:?}, actual {:?}",
                    names[0],
                    (layout.spec.bytes, layout.dtype, layout.numel),
                    (bytes.len(), dt, numel)
                ));
            }
            let (buf, eff_dt) = bind_weight(names[0], bytes, dt, numel)
                .with_context(|| format!("bind fixed weight `{}`", names[0]))?;
            wbufs.push(buf);
            wspecs.push((eff_dt, numel));
            Ok(())
        };
        for group in &weight_groups {
            let names: Vec<&str> = group.iter().map(String::as_str).collect();
            wload(&names)?;
        }
        if e2b {
            debug_assert_eq!(wspecs[wspecs.len() - 2].1, c.n_layer * npl * ne);
            debug_assert_eq!(wspecs[wspecs.len() - 1].1, npl);
        }
        // gemma4 weightless per-head V-norm = `QkNorm` with a unit weight (out = x/rms). One ones-vector
        // of the max head dim serves every layer (a narrower layer reads its leading prefix).
        if gemma4 {
            let ones = vec![1.0f32; max_hd];
            let b = be
                .alloc(ones.len() * 4, BufferUsage::Weights)
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(b.as_ref(), bytemuck::cast_slice(&ones))
                .map_err(|e| anyhow!("{e}"))?;
            wbufs.push(b);
            wspecs.push((DType::F32, max_hd));
        }
        // dual-FFN MoE (diffusion-gemma / gemma4 26B-A4B): weightless FULL-WIDTH (ne-wide) RMSNorm
        // for the MoE router's own input (`rmsnorm_noscale(attn_out)`, see the graph-build wiring) —
        // a SEPARATE ones-vector from `v_ones` above (that one's per-HEAD width `max_hd`; this is
        // the whole residual width).
        if c.dual_moe() {
            let ones = vec![1.0f32; ne];
            let b = be
                .alloc(ones.len() * 4, BufferUsage::Weights)
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(b.as_ref(), bytemuck::cast_slice(&ones))
                .map_err(|e| anyhow!("{e}"))?;
            wbufs.push(b);
            wspecs.push((DType::F32, ne));
        }
        // llama4 `Llama4TextL2Norm`: a WEIGHTLESS per-head RMS/L2-norm on Q and K after rope (rope
        // layers only) = `QkNorm` with a unit weight. One `head_dim`-wide ones-vector serves every
        // rope layer (see the matching `qk_ones` handle in `build`).
        if c.kq_l2norm {
            let ones = vec![1.0f32; c.head_dim];
            let b = be
                .alloc(ones.len() * 4, BufferUsage::Weights)
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(b.as_ref(), bytemuck::cast_slice(&ones))
                .map_err(|e| anyhow!("{e}"))?;
            wbufs.push(b);
            wspecs.push((DType::F32, c.head_dim));
        }
        // DeepSeek V4: a weightless RMSNorm over the FLATTENED `hc_mult * n_embd` widened residual
        // row is what feeds every hyper-connection mixing matmul (llama.cpp calls bare
        // `ggml_rms_norm` there). `Op::RmsNorm` requires a weight, so — exactly like the three
        // ones-vectors above — one `hc_mult*n_embd`-wide vector of 1.0 serves all of them
        // (`x * s * 1.0 == x * s` in IEEE). See the matching `hc_ones` handle in `build`.
        if c.deepseek4 {
            let ones = vec![1.0f32; c.hc_mult * ne];
            let b = be
                .alloc(ones.len() * 4, BufferUsage::Weights)
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(b.as_ref(), bytemuck::cast_slice(&ones))
                .map_err(|e| anyhow!("{e}"))?;
            wbufs.push(b);
            wspecs.push((DType::F32, c.hc_mult * ne));
        }
        if c.deepseek41.is_some() {
            let zeros = vec![
                0.0f32;
                c.head_dim
                    * c.compress_ratios.iter().copied().max().unwrap_or(1).max(1)
            ];
            let b = be
                .alloc(zeros.len() * 4, BufferUsage::Weights)
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(b.as_ref(), bytemuck::cast_slice(&zeros))
                .map_err(|e| anyhow!("{e}"))?;
            wbufs.push(b);
            wspecs.push((DType::F32, zeros.len()));
        }
        if let Some(batch) = allocation_batch.as_mut() {
            batch
                .finish()
                .map_err(|e| anyhow!("finish fixed weight layout: {e}"))?;
        }
        drop(allocation_batch);
        // ── re-decide the context against what the device says is LEFT ───────────────────────
        // Every weight this session will hold is resident by now. Paged Vulkan sessions physically
        // escrow their predicted runtime workspace while those allocations land; release it before
        // the measured-room context clamp and exact KV/state allocations below. Other backends keep
        // the default no-op.
        let pager_deferred = finish_fixed_allocations.is_some();
        if !pager_deferred {
            be.finish_weight_load().map_err(|e| anyhow!("{e}"))?;
        }
        // A paged Qwen session reserves its maximum per-token state inside the unified elastic
        // arena. Its buffers therefore keep the requested logical extent and commit physical 32K
        // segments on demand; applying the flat-buffer live-room clamp would price those bytes a
        // second time. Every other session retains the existing measured clamp unchanged.
        let segmented_available = be.segmented_kv_available() || pager_deferred;
        let segmented_kv =
            crate::seam::segmented_kv_wanted(c, ec, kv_ring, k_fmt, v_fmt) && segmented_available;
        if stage_span.is_none()
            && ec.kv.dynamic
            && (c.qwen35 || c.qwen4exp)
            && !kv_ring
            && !ec.kv.overflow
            && segmented_available
            && !segmented_kv
        {
            tracing::info!(
                k_dtype = ?k_fmt,
                v_dtype = ?v_fmt,
                "dynamic KV currently requires Q8_0/Q8_0; using flat KV"
            );
        }
        let want_ctx = if segmented_kv || pager_deferred || stage_span.is_some() {
            want_ctx
        } else {
            crate::seam::reclamp_ctx_to_live_room(be, c, ec, want_ctx, k_fmt, v_fmt)
        };
        let segmented_layout = segmented_kv.then(|| {
            SegmentedKvLayout::for_qwen(c, want_ctx, k_fmt, v_fmt)
                .expect("Qwen hybrid models have segmented KV geometry")
        });

        // ── persistent KV cache buffers, sized per-layer (gemma4 SWA layers are narrower) and
        //    per-side (K and V pick their dtype independently) ────────────────────────────────
        // qwen35 DeltaNet layers have NO KV cache: `kbufs[l]`/`vbufs[l]` instead hold that layer's
        // conv-history state (`[(d_conv-1), conv_channels]` f32) and DeltaNet recurrent state
        // (`[n_vhead, head_k, head_v]` f32) — fixed-size (NOT `want_ctx`-scaled) and always f32
        // regardless of the session's chosen KV dtype (see `MixerW::DeltaNet` / the `build` closure).
        // DeepSeek2 MLA layers have ONE k_cache (key_length = kv_lora_rank + qk_rope_dim wide) per
        // token; V is an aliased prefix view — no separate v_cache.
        let mut kbufs: Vec<Option<Box<dyn Buffer>>> = Vec::new();
        let mut vbufs: Vec<Option<Box<dyn Buffer>>> = Vec::new();
        let mut qsa_kbufs: Vec<Option<Box<dyn Buffer>>> = Vec::new();
        let mut qsa_cbufs: Vec<Option<Box<dyn Buffer>>> = Vec::new();
        for l in 0..c.n_layer {
            if stage_span.as_ref().is_some_and(|span| !span.contains(&l)) {
                kbufs.push(Some(
                    be.alloc(4, BufferUsage::KvCache)
                        .map_err(|e| anyhow!("{e}"))?,
                ));
                vbufs.push(Some(
                    be.alloc(4, BufferUsage::KvCache)
                        .map_err(|e| anyhow!("{e}"))?,
                ));
                qsa_kbufs.push(None);
                qsa_cbufs.push(None);
                continue;
            }
            // The indexer cache MUST hold the whole context: `Op::LightningIndexer` masks causally
            // only, so position 0 stays eligible for every query row and a ring that had wrapped
            // would have overwritten it — every backend refuses `cap_rows < kv_len` rather than
            // score a row holding some other position. V3.2 declares no sliding window, so
            // `kv_rows` already returns `want_ctx` here; this is what keeps that true if the ring
            // gate ever widens, checked where the buffer is actually sized.
            let rows_l = crate::seam::kv_rows(c, l, want_ctx, kv_ring, ec);
            assert!(
                !c.deepseek32 || rows_l >= want_ctx,
                "deepseek32 layer {l}: the lightning indexer's KV cache was sized at {rows_l} rows \
                 for a {want_ctx}-token context — it must not ring, because the indexer's \
                 causal-only mask keeps position 0 eligible for every query"
            );

            // One sizing decision for allocation and budget accounting. On Attention/MLA layers
            // these are the two context-scaled cache sides; on Qwen3.5/3.6 DeltaNet layers they
            // are the fixed conv-history and recurrent-state buffers.
            let (k_bytes, v_bytes) = crate::seam::layer_state_bytes(
                c,
                l,
                want_ctx,
                kv_ring,
                crate::seam::ubatch_rows(ec),
                k_fmt,
                v_fmt,
            );
            let k_segmented = segmented_layout
                .as_ref()
                .is_some_and(|layout| layout.plane(l, PlaneKind::K).is_some());
            kbufs.push(if k_segmented {
                Some(alloc_segmented_plane(
                    be,
                    segmented_layout.as_ref().expect("segmented K has a layout"),
                    l,
                    PlaneKind::K,
                )?)
            } else {
                Some(
                    be.alloc(k_bytes, BufferUsage::KvCache)
                        .map_err(|e| anyhow!("{e}"))?,
                )
            });
            let v_segmented = segmented_layout
                .as_ref()
                .is_some_and(|layout| layout.plane(l, PlaneKind::V).is_some());
            vbufs.push(if v_segmented {
                Some(alloc_segmented_plane(
                    be,
                    segmented_layout.as_ref().expect("segmented V has a layout"),
                    l,
                    PlaneKind::V,
                )?)
            } else {
                Some(
                    be.alloc(v_bytes, BufferUsage::KvCache)
                        .map_err(|e| anyhow!("{e}"))?,
                )
            });
            let qsa_bytes = crate::seam::qsa_raw_cache_bytes(c, l, want_ctx);
            qsa_kbufs.push(if qsa_bytes > 0 {
                Some(if let Some(layout) = segmented_layout.as_ref() {
                    alloc_segmented_plane(be, layout, l, PlaneKind::QsaRaw)?
                } else {
                    be.alloc(qsa_bytes, BufferUsage::KvCache)
                        .map_err(|e| anyhow!("{e}"))?
                })
            } else {
                None
            });
            let qsa_comp_bytes = crate::seam::qsa_block_cache_bytes(c, l, want_ctx);
            qsa_cbufs.push(if qsa_comp_bytes > 0 {
                Some(if let Some(layout) = segmented_layout.as_ref() {
                    alloc_segmented_plane(be, layout, l, PlaneKind::QsaBlock)?
                } else {
                    be.alloc(qsa_comp_bytes, BufferUsage::KvCache)
                        .map_err(|e| anyhow!("{e}"))?
                })
            } else {
                None
            });
        }

        // Fixed recurrent state is a real owner, unlike the Expert filler. Place Qwen3.8's PLE
        // history and both conversation checkpoints before the deferred Vulkan arena too.
        let ple_state_buf = if (0..c.n_layer).any(|l| c.is_ple_layer(l))
            && stage_span
                .as_ref()
                .is_none_or(|s| s.clone().any(|l| c.is_ple_layer(l)))
        {
            let hist = (c.ple_conv_kernel - 1) * c.ple_ngram_size;
            let b = be
                .alloc(hist * c.hc_mult * ne * 4, BufferUsage::KvCache)
                .map_err(|e| anyhow!("{e}"))?;
            let zeros = vec![0u8; b.len_bytes()];
            be.upload(b.as_ref(), &zeros).map_err(|e| anyhow!("{e}"))?;
            Some(b)
        } else {
            None
        };
        let mut turn_recurrent_ckpts = std::array::from_fn(|_| None);
        // Runtime slots can receive a reusable prefix after cold warmup. Their checkpoint
        // storage is fixed-lifetime state and must precede expert-arena finalization too.
        if (turn_checkpoint.is_some() || stage_forward.is_some())
            && (c.qwen35 || c.qwen4exp || c.bailingmoe3)
        {
            for checkpoint in &mut turn_recurrent_ckpts {
                TurnRecurrentCkpt::begin_before_dynamic_kv(
                    checkpoint,
                    be,
                    c,
                    &kbufs,
                    &vbufs,
                    ple_state_buf.as_deref(),
                    &[],
                )?;
            }
        }
        let mtp_delta_ckpt = if super::target_verify_enabled(c, ec) {
            MtpDeltaCkpt::allocate_before_dynamic_kv(
                be,
                c,
                &kbufs,
                &vbufs,
                ple_state_buf.as_deref(),
                crate::mtp::DRAFT_TOKENS.saturating_sub(1),
                ec.spec.mtp,
            )?
        } else {
            None
        };

        // A paged serve engine must make every sibling slot's pool-external lifetime allocation
        // visible to the driver's live-budget query below. Their unified runtime storage is
        // attached only after that query creates the arena.
        let sibling_count = if pager_deferred {
            super::placement_slots().saturating_sub(1) as usize
        } else {
            0
        };
        let mut pending_siblings = Vec::with_capacity(sibling_count);
        for _ in 0..sibling_count {
            pending_siblings.push(allocate_pending_seam_slot(
                be,
                c,
                ec,
                want_ctx,
                kv_ring,
                k_fmt,
                v_fmt,
                segmented_layout.as_ref(),
                e2b,
                gpu_ple,
                turn_checkpoint.is_some() || stage_forward.is_some(),
                stage_span.as_ref(),
            )?);
        }

        // These persistent control buffers used to land after the measured arena had consumed the
        // remainder. Allocate the real objects now so the final live-room query sees them.
        let hidden_buf = be
            .alloc(ne * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let pos_buf = be
            .alloc(4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let rf_buf = match &stable.rope_freqs {
            Some(rf) => {
                let b = be
                    .alloc(rf.len() * 4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?;
                be.upload(b.as_ref(), bytemuck::cast_slice(rf))
                    .map_err(|e| anyhow!("{e}"))?;
                Some((b, rf.len()))
            }
            None => None,
        };
        let yff_buf = match &stable.yarn_ff {
            Some(yff) => {
                let b = be
                    .alloc(yff.len() * 4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?;
                be.upload(b.as_ref(), bytemuck::cast_slice(yff))
                    .map_err(|e| anyhow!("{e}"))?;
                Some((b, yff.len()))
            }
            None => None,
        };
        let ipl_buf = if e2b && !gpu_ple {
            Some(
                be.alloc(c.n_layer * npl * 4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        } else {
            None
        };
        let logits_buf = be
            .alloc(c.vocab * 4, BufferUsage::Readback)
            .map_err(|e| anyhow!("{e}"))?;
        let ple_embd_buf = if model_lookup_width(c) > 0 {
            let lookup_width = model_lookup_width(c);
            Some(
                be.alloc(lookup_width * 4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        } else {
            None
        };
        let mtp_verify_bufs = super::target_verify_enabled(c, ec)
            .then(|| {
                QwenMtpVerifyBuffers::allocate_rows(
                    be,
                    c,
                    crate::mtp::DRAFT_TOKENS * super::placement_slots() as usize,
                )
            })
            .transpose()?;

        if let Some(finish) = finish_fixed_allocations {
            finish()?;
            // The pager now exists and all deferred expert sources are registered, so the
            // established host-tier preload can run unchanged.
            be.finish_weight_load().map_err(|e| anyhow!("{e}"))?;
        }

        // Dynamic planes allocate only lightweight address-table handles here. Their 32K physical
        // segments are claimed lazily from the newly measured unified arena at context growth.
        if let Some(layout) = segmented_layout.as_ref() {
            for l in
                (0..c.n_layer).filter(|l| stage_span.as_ref().is_none_or(|span| span.contains(l)))
            {
                if kbufs[l].is_none() && layout.plane(l, PlaneKind::K).is_some() {
                    kbufs[l] = Some(alloc_segmented_plane(be, layout, l, PlaneKind::K)?);
                }
                if vbufs[l].is_none() && layout.plane(l, PlaneKind::V).is_some() {
                    vbufs[l] = Some(alloc_segmented_plane(be, layout, l, PlaneKind::V)?);
                }
                if qsa_kbufs[l].is_none() && crate::seam::qsa_raw_cache_bytes(c, l, want_ctx) > 0 {
                    qsa_kbufs[l] = Some(alloc_segmented_plane(be, layout, l, PlaneKind::QsaRaw)?);
                }
                if qsa_cbufs[l].is_none() && crate::seam::qsa_block_cache_bytes(c, l, want_ctx) > 0
                {
                    qsa_cbufs[l] = Some(alloc_segmented_plane(be, layout, l, PlaneKind::QsaBlock)?);
                }
            }
        }
        let kbufs: Vec<Box<dyn Buffer>> = kbufs
            .into_iter()
            .enumerate()
            .map(|(layer, buffer)| {
                buffer.ok_or_else(|| anyhow!("layer {layer} K/state buffer was not allocated"))
            })
            .collect::<AResult<_>>()?;
        let vbufs: Vec<Box<dyn Buffer>> = vbufs
            .into_iter()
            .enumerate()
            .map(|(layer, buffer)| {
                buffer.ok_or_else(|| anyhow!("layer {layer} V/state buffer was not allocated"))
            })
            .collect::<AResult<_>>()?;

        // VRAM-first KV overflow (`INFR_KV_OVERFLOW`): now that every per-layer/per-side KV buffer
        // is placed, let the backend log the resident-vs-spilled split once. No-op with the flag off.
        be.kv_overflow_report();

        // ── per-step IO buffers ────────────────────────────────────────────────────────
        // gemma4 E2B per-(token,layer) input vector `[n_layer*npl]`, recomputed + re-uploaded each step.
        // (Host path only — `gpu_ple` gathers it on-device from the resident table.)
        let qwen_wide_buf = if c.qwen4exp {
            Some(
                be.alloc(c.hc_mult * ne * 4, BufferUsage::Activations)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        } else {
            None
        };
        let ple_worker = if stage_span
            .as_ref()
            .is_none_or(|s| handles_stage_ple(c, s.clone()))
        {
            super::ple::PleWorker::new(g, c, ec.kernels.ple_single_parallel)?
                .map(std::sync::Arc::new)
        } else {
            None
        };
        let weights = std::sync::Arc::new(SeamWeights {
            wbufs,
            wspecs,
            rf_buf,
            yff_buf,
            layer_has_epb,
            layer_fused_experts,
            ple_worker,
            mtp_token_embd_index,
            mtp_lm_head_index,
        });
        let mut preallocated_siblings = Vec::with_capacity(pending_siblings.len());
        for pending in pending_siblings {
            preallocated_siblings.push(finish_pending_seam_slot(
                pending,
                be,
                c,
                std::sync::Arc::clone(&weights),
                std::sync::Arc::clone(&stable),
                segmented_layout.as_ref(),
                k_fmt,
                v_fmt,
                want_ctx,
                kv_ring,
            )?);
        }
        // Host DMA imports are optional aliases, but on WDDM they share finite driver allocation
        // capacity with real model buffers. Admit them only after the complete persistent session
        // shape exists; backends without such a lower tier keep the default no-op.
        be.finish_session_allocations()
            .map_err(|e| anyhow!("{e}"))?;
        *state = Some(SeamKv {
            weights,
            stable: std::sync::Arc::clone(&stable),
            kbufs,
            vbufs,
            qsa_kbufs,
            qsa_cbufs,
            segmented_kv: SegmentedKvState {
                enabled: segmented_kv,
                committed_tokens: 0,
                layers: stage_span.clone(),
            },
            k_fmt,
            v_fmt,
            hidden_buf,
            pos_buf,
            ipl_buf,
            logits_buf,
            qwen_wide_buf,
            ple_embd_buf,
            ple_state_buf,
            mtp_verify_bufs,
            max_ctx: want_ctx,
            kv_ring,
            cached: Vec::new(),
            denoise_cache: None,
            self_cond_w: None,
            sc_embt: None,
            sc_ping: None,
            sc_ping_write: 0,
            sc_temp_inv_buf: None,
            mtp_delta_ckpt,
            turn_recurrent_ckpts,
            preallocated_siblings,
        });
    }
    let parallel_prepared = if let Some(parallel) = parallel_prefill.as_deref_mut() {
        if !c.qwen4exp {
            return Err(anyhow!("parallel prefill currently supports qwen4exp only"));
        }
        if mm.is_some() {
            return Err(anyhow!(
                "parallel prefill does not yet support multimodal position rows"
            ));
        }
        if parallel.prompts.len() != parallel.peers.len() + 1
            || parallel.prepared.len() != parallel.prompts.len()
            || parallel.prompts.first().map(Vec::as_slice) != Some(prompt)
        {
            return Err(anyhow!("invalid parallel prefill request layout"));
        }
        for (lane, (tokens, capacity)) in parallel
            .prompts
            .iter()
            .zip(
                std::iter::once(state.as_ref().expect("seam state just initialized").max_ctx)
                    .chain(parallel.peers.iter().map(|slot| slot.max_ctx)),
            )
            .enumerate()
        {
            if tokens.is_empty() {
                return Err(anyhow!("parallel prefill lane {lane} has an empty prompt"));
            }
            validate_token_ids(tokens, c.vocab)?;
            if tokens.len() + 1 > capacity {
                return Err(anyhow!(
                    "parallel prefill lane {lane} prompt {} exceeds its KV capacity {capacity}",
                    tokens.len()
                ));
            }
        }
        Some(parallel.prepared.to_vec())
    } else if let Some(parallel) = parallel_mtp_verify.as_deref() {
        anyhow::ensure!(
            super::target_verify_supported(c)
                && parallel.feeds.len() == parallel.peers.len() + 1
                && parallel.mrope_plans.len() == parallel.feeds.len()
                && parallel.feeds.first().map(Vec::as_slice) == Some(prompt),
            "invalid parallel target Verify layout"
        );
        for (lane, (feed, slot)) in parallel
            .feeds
            .iter()
            .zip(std::iter::once(state.as_ref().unwrap()).chain(parallel.peers.iter()))
            .enumerate()
        {
            let start = parallel.prepared[lane].start;
            anyhow::ensure!(
                start == slot.cached_len()
                    && feed.len() == start + parallel.rows_per_lane
                    && feed[..start] == slot.cached[..]
                    && feed.len() <= slot.max_ctx(),
                "parallel Verify lane {lane} does not extend its committed target state"
            );
            validate_token_ids(feed, c.vocab)?;
        }
        Some(parallel.prepared.to_vec())
    } else {
        prepared_single.map(|prepared| vec![prepared])
    };
    // A live append-only recurrent state wins when the new prompt extends it exactly. Otherwise
    // try the last stable conversation checkpoint before taking the unchanged zero-reset path.
    // Restoration is device-side work, so concurrent serve takes the same GPU baton as a forward.
    let recurrent_model = c.qwen35 || c.qwen4exp || c.bailingmoe3;
    let cached_before_restore = state.as_ref().map_or(0, |kv| kv.cached.len());
    let common_before_restore = state_trace.then(|| {
        state
            .as_ref()
            .map_or(0, |kv| common_prefix_len(&kv.cached, prompt))
    });
    let live_turn_start = if parallel_prepared.is_some() {
        None
    } else {
        recurrent_model
            .then(|| {
                state
                    .as_ref()
                    .and_then(|kv| recurrent_extension_start(&kv.cached, prompt))
            })
            .flatten()
    };
    let checkpoint_attempted = parallel_prepared.is_none()
        && denoise_req.is_none()
        && recurrent_model
        && live_turn_start.is_none();
    let restored_turn_start = if checkpoint_attempted {
        let _gp = req.and_then(|r| r.gate_pass());
        state
            .as_mut()
            .expect("seam state just initialized")
            .restore_turn_recurrent(be, prompt)?
    } else {
        None
    };
    let mtp_trace = state.as_mut().and_then(SeamKv::mtp_take_delta_trace);
    let SeamKv {
        weights,
        // The session-stable derivations are already read via the `stable` local above (cloned
        // from this same Arc, or freshly computed on the cold path).
        stable: _,
        kbufs,
        vbufs,
        qsa_kbufs,
        qsa_cbufs,
        segmented_kv,
        k_fmt: _,
        v_fmt: _,
        hidden_buf,
        pos_buf,
        ipl_buf,
        logits_buf,
        qwen_wide_buf,
        ple_embd_buf,
        ple_state_buf,
        mtp_verify_bufs,
        max_ctx,
        cached,
        denoise_cache,
        self_cond_w,
        sc_embt,
        sc_ping,
        sc_ping_write,
        sc_temp_inv_buf,
        mtp_delta_ckpt,
        turn_recurrent_ckpts,
        preallocated_siblings: _,
        // The env-derived local `kv_ring` above is this same value on every call (stable env),
        // so the struct field is only read by fork/seed (which have no backend caps at hand).
        kv_ring: _,
    } = state.as_mut().expect("seam state just initialized");
    let segmented_kv_enabled = segmented_kv.enabled;
    let SeamWeights {
        wbufs,
        wspecs,
        rf_buf,
        yff_buf,
        layer_has_epb,
        layer_fused_experts,
        ple_worker,
        mtp_token_embd_index,
        mtp_lm_head_index,
        ..
    } = weights.as_ref();
    let mtp_token_embd_index = *mtp_token_embd_index;
    let mtp_lm_head_index = *mtp_lm_head_index;
    let max_ctx = *max_ctx;
    // In a parallel token call `max_new` is a step budget containing both the uncached prompt tail
    // and decode. Adding it to the full prompt would count that tail twice. The parallel branch
    // below validates every lane against its current cached depth instead.
    if dense_request_exceeds_capacity(prompt.len(), max_new, max_ctx, parallel_decode.is_some()) {
        return Err(anyhow!(
            "prompt {} + gen {} exceeds the session KV capacity {max_ctx}",
            prompt.len(),
            max_new
        ));
    }
    macro_rules! ensure_kv_depth {
        ($tokens:expr) => {
            segmented_kv.ensure_depth(
                be,
                c,
                max_ctx,
                k_fmt,
                v_fmt,
                &kbufs[..],
                &vbufs[..],
                &qsa_kbufs[..],
                &qsa_cbufs[..],
                $tokens,
            )?
        };
    }
    // Ordinary (non-denoise) generation needs a non-empty prompt (the `.min(prompt.len()-1)`
    // prefix-diff below would underflow on empty, and there'd be nothing to sample the first
    // token from), and every prompt id indexes the embedding table directly — range-check both
    // once here so an out-of-vocab id is a clean error, not an OOB slice panic. Denoise carries
    // no prompt (it validates its canvas separately below).
    if denoise_req.is_none() {
        if prompt.is_empty() {
            return Err(anyhow!("empty prompt: nothing to generate from"));
        }
        validate_token_ids(prompt, c.vocab)?;
    }
    // One request-scoped full-context position table lets every QSA layer materialize historical
    // block keys with the first token's true multimodal position, including the first sparse call
    // that compresses blocks from earlier prefill chunks. Future generated rows are deterministic
    // linear text positions, so fill them once now instead of mutating another persistent cache on
    // every decode step. Text-only calls allocate nothing.
    let staged_mrope = stage_forward.as_ref().and_then(|stage| stage.mrope_cache);
    let (mrope_history_buf, mrope_positions) = if let Some(cache) = staged_mrope {
        (Some(cache.buffer.clone()), Some(cache.positions.clone()))
    } else if let Some(plan) =
        mm.filter(|plan| c.deepseek41.is_some() && plan.has_linear_positions())
    {
        let plan_tokens = usize::try_from(plan.decode_base)
            .map_err(|_| anyhow!("negative linear prompt length"))?;
        plan.validate_embeddings(plan_tokens, Some(ne))?;
        if plan_tokens > max_ctx {
            return Err(anyhow!("linear image plan exceeds the context"));
        }
        // Keep image embedding replacement, but use the existing plain language RoPE inputs.
        // No multi-axis history table is allocated or uploaded for a 1D model.
        (None, None)
    } else if let Some(plan) = mm {
        if !(c.qwen4exp || c.qwen35) {
            return Err(anyhow!(
                "multimodal RoPE is currently supported only by qwen4exp and qwen35"
            ));
        }
        let plan_prompt_len = plan.prompt_pos4.len() / 4;
        if plan.prompt_pos4.len() % 4 != 0
            || plan_prompt_len > max_ctx
            || plan_prompt_len > prompt.len()
        {
            return Err(anyhow!(
                "multimodal position table has {} values for a {}-token sequence and {}-token context",
                plan.prompt_pos4.len(),
                prompt.len(),
                max_ctx,
            ));
        }
        if c.rope_sections.iter().sum::<u32>() == 0 {
            return Err(anyhow!("Qwen multimodal RoPE sections are empty"));
        }
        let mut previous_end = 0usize;
        for (index, span) in plan.spans.iter().enumerate() {
            let end = span
                .start
                .checked_add(span.n_tokens)
                .ok_or_else(|| anyhow!("image span #{index} overflows token indices"))?;
            if span.n_tokens == 0
                || span.start < previous_end
                || end > plan_prompt_len
                || end > prompt.len()
            {
                return Err(anyhow!(
                    "invalid image span #{index}: {}..{} for plan length {} and prompt length {}",
                    span.start,
                    end,
                    plan_prompt_len,
                    prompt.len()
                ));
            }
            if span.embeds.len() != span.n_tokens * ne {
                return Err(anyhow!(
                    "image span #{index} has {} embedding values, expected {}",
                    span.embeds.len(),
                    span.n_tokens * ne
                ));
            }
            previous_end = end;
        }
        if plan.decode_base < 0 {
            return Err(anyhow!(
                "multimodal decode base must be non-negative, got {}",
                plan.decode_base
            ));
        }
        let all_positions = full_mrope_positions(Some(plan), prompt.len(), max_ctx)?;
        let _gp = req.and_then(|r| r.gate_pass());
        let buffer = be
            .alloc_uninit(all_positions.len() * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("allocate multimodal QSA position table: {e}"))?;
        be.upload(buffer.as_ref(), bytemuck::cast_slice(&all_positions))
            .map_err(|e| anyhow!("upload multimodal QSA position table: {e}"))?;
        (
            Some(std::sync::Arc::<dyn Buffer>::from(buffer)),
            Some(std::sync::Arc::new(all_positions)),
        )
    } else {
        (None, None)
    };
    // Phase-2 DiffusionGemma denoise: capture the prompt length BEFORE the ordinary prefix-diff
    // logic below runs (a denoise call's `prompt`/`max_new` are empty/0 — see `DenoiseReq`'s
    // caller — so `start`/`cached` are left untouched: the `if denoise_req.is_some()` guard just
    // below makes both a no-op). `P` for the denoise graph is this, NOT `start`.
    let denoise_p = cached.len();
    // ChatSession-style prefix reuse: KV rows 0..start are already materialized for `cached`'s
    // shared prefix — prefill only the suffix. Always leave ≥1 prompt token to process so the
    // first generated token samples from fresh logits.
    //
    // qwen35's gated-DeltaNet recurrent state is an APPEND-ONLY summary, not a per-position cache —
    // it can't rewind to an arbitrary shared prefix the way a real KV cache can. So a turn reuses it
    // ONLY when `prompt` exactly EXTENDS `cached` (mirrors the old seam's `SeamState` rule); anything
    // else (divergent prompt, identical resend, first-ever call) zero-resets every DeltaNet layer's
    // conv/S state and re-prefills from scratch. Dense/attention models keep the generic
    // longest-common-prefix diff.
    let (start, state_path) = if let Some(prepared) = &parallel_prepared {
        (prepared[0].start, "parallel")
    } else if denoise_req.is_some() {
        // No-op: a denoise call never touches `cached` (it isn't part of the prompt/generation
        // token stream) — `cached.truncate(start)` below is then a truncate-to-current-length.
        (cached.len(), "denoise")
    } else if recurrent_model {
        if let Some(pfx) = live_turn_start {
            (pfx, "live")
        } else if let Some(pfx) = restored_turn_start {
            (pfx, "checkpoint")
        } else {
            // Non-extending prompt (divergent / identical resend / first-ever call): the append-only
            // recurrent state can't rewind to an arbitrary prefix, so zero every DeltaNet layer's
            // conv/S state and re-prefill from scratch. ALWAYS zero — a stateful backend's warmup
            // generation (CPU is a no-op, but Vulkan/Metal run a throwaway "Hi") dirties these
            // persistent buffers while leaving `cached` empty, so an `is_empty` guard here would
            // wrongly skip the reset and the first real prompt would inherit the warmup's state.
            let conv_elems = (c.ssm_d_conv - 1) * c.recurrent_conv_channels();
            let s_elems = c.recurrent_state_elems();
            for l in
                (0..c.n_layer).filter(|l| stage_span.as_ref().is_none_or(|span| span.contains(l)))
            {
                if c.is_recurrent_layer(l) {
                    be.upload(
                        kbufs[l].as_ref(),
                        bytemuck::cast_slice(&vec![0f32; conv_elems]),
                    )
                    .map_err(|e| anyhow!("{e}"))?;
                    be.upload(
                        vbufs[l].as_ref(),
                        bytemuck::cast_slice(&vec![0f32; s_elems]),
                    )
                    .map_err(|e| anyhow!("{e}"))?;
                }
            }
            if let Some(state) = ple_state_buf.as_ref() {
                let zeros = vec![0u8; state.len_bytes()];
                be.upload(state.as_ref(), &zeros)
                    .map_err(|e| anyhow!("{e}"))?;
            }
            // This cache is now being rebuilt for a different token stream. A checkpoint from
            // the old stream contains only recurrent/PLE state; restoring it later beside the
            // attention/QSA rows overwritten below would create a mixed, invalid model state.
            for ck in turn_recurrent_ckpts.iter_mut().flatten() {
                ck.invalidate();
            }
            cached.clear();
            (0, "reset")
        }
    } else {
        // `saturating_sub(1)` guards the empty-prompt underflow defensively; the early guard
        // above already rejects an empty non-denoise prompt, so for any real call this is the
        // plain `prompt.len() - 1` (leave ≥1 prompt token to sample the first logits from).
        (
            common_prefix_len(cached, prompt).min(prompt.len().saturating_sub(1)),
            "prefix",
        )
    };
    let start_before_ring = start;
    // Only a strict, newly processed prefix can become a checkpoint. If the hint is malformed,
    // tokenization did not preserve the rendered string prefix, or the state already lies past it,
    // leave the previous checkpoint intact and use the ordinary generation path.
    let mut turn_checkpoint_boundaries = [None; super::TURN_CHECKPOINT_COUNT];
    if let Some(prepared) = parallel_prepared.as_ref() {
        turn_checkpoint_boundaries = prepared[0].checkpoint_boundaries;
    } else if let Some(checkpoint) = turn_checkpoint {
        for (index, boundary) in checkpoint.boundaries().into_iter().enumerate() {
            turn_checkpoint_boundaries[index] = boundary.filter(|&boundary| {
                (c.qwen35 || c.qwen4exp || c.bailingmoe3)
                    && boundary > start
                    && boundary < prompt.len()
                    && boundary <= max_ctx
            });
        }
    }
    if parallel_prepared.is_none() {
        for (index, boundary) in turn_checkpoint_boundaries.into_iter().enumerate() {
            if let Some(boundary) = boundary {
                TurnRecurrentCkpt::begin(
                    &mut turn_recurrent_ckpts[index],
                    be,
                    c,
                    &kbufs[..],
                    &vbufs[..],
                    ple_state_buf.as_deref(),
                    &prompt[..boundary],
                )?;
            }
        }
    }
    // SWA ring rewind guard: a ring layer RETAINS only its last `rows_l` positions — rows for
    // positions older than `cached.len() - rows_l` were recycled by newer writes. Re-prefilling
    // from `start` attends positions `[start - window, start)` on window layers, so a rewind
    // deeper than the ring's retained tail would read recycled rows; fall back to a full
    // re-prefill (start = 0 — correctness over reuse; the full cache never hits this). Extending
    // turns (start == cached.len()) and the ≤1-token `.min(prompt.len()-1)` rewind stay safe:
    // rows_l - window >= ubatch >= 1.
    let start = if parallel_prepared.is_some() {
        start
    } else if kv_ring && start > 0 && start < cached.len() {
        let safe = (0..c.n_layer)
            .filter(|&l| c.is_swa_layer(l))
            .map(|l| crate::seam::kv_rows(c, l, max_ctx, true, ec))
            .filter(|&rows_l| rows_l < max_ctx) // a never-wrapping layer can't lose positions
            .all(|rows_l| {
                let live_from = cached.len().saturating_sub(rows_l);
                start.saturating_sub(c.swa_window) >= live_from
            });
        if safe {
            start
        } else {
            0
        }
    } else {
        start
    };
    if state_trace {
        let qsa_ratio = if c.qwen4exp {
            c.compress_ratios.iter().copied().max().unwrap_or(4).max(1)
        } else {
            1
        };
        tracing::warn!(
            "[state trace] cold_slot={} recurrent={} prompt={} cached_before={} common={} live_start={:?} checkpoint_attempted={} checkpoint_start={:?} path={} start_before_ring={} start={} checkpoint_boundaries={:?} kv_ring={} segmented_kv={} qsa_ratio={} start_mod_qsa={} prompt_mod_qsa={} start_mod_32k={} prompt_mod_32k={}",
            state_was_cold,
            recurrent_model,
            prompt.len(),
            cached_before_restore,
            common_before_restore.unwrap_or(0),
            live_turn_start,
            checkpoint_attempted,
            restored_turn_start,
            state_path,
            start_before_ring,
            start,
            turn_checkpoint_boundaries,
            kv_ring,
            segmented_kv_enabled,
            qsa_ratio,
            start % qsa_ratio,
            prompt.len() % qsa_ratio,
            start % 32_768,
            prompt.len() % 32_768,
        );
    }
    cached.truncate(start);

    // Build a forward graph for `batch` tokens starting at absolute position `start_pos`.
    // `batch = 1` is the normal decode path; `batch > 1` is the batched-prefill path.
    // Scratch tensors scale by `batch`; the LM head runs on the last `logits_rows` tokens —
    // 1 everywhere except speculative VERIFY, which needs the distribution after every
    // candidate (logits output = [logits_rows, vocab], logits_rows ∈ {0, 1, batch}).
    // `logits_rows == 0` builds a HEADLESS graph (no logits Output, no LM-head tail at all) —
    // the batched-prefill chunks, whose logits nothing consumes (task #27).
    // `denoise`: build the DiffusionGemma canvas-denoise variant of this layer stack instead of
    // the ordinary causal forward — see docs/diffusion-gemma.md's "Seam extensions". `batch` is the
    // canvas length C, `start_pos` the prompt length P (unchanged meaning: WriteKv still lands at
    // row P, Attention's kv_len is still `start_pos+batch` = P+C, positions are still bound
    // per-row P..P+C-1 by the caller) — ONLY the attention mask and the per-layer output scalar
    // change. Never true for any existing caller (all pass `false`).
    // `gpu_sc`: Phase-B/D perf, DiffusionGemma in-graph self-conditioning (see
    // docs/diffusion-gemma.md's Phase-B and the reference's `dg_canvas_embed`) — `None` for every
    // ordinary caller (CPU denoise included: it keeps the Phase-A host `diffusion_self_cond`
    // path, so `hidden` is already the fully-baked residual). `Some(sc_on)` from the Vulkan AND
    // Metal denoise call sites: `hidden` there holds the RAW scaled canvas embedding (no SC add, no
    // norm) and this flag additionally emits the SC subgraph (`sc_on == true`) and/or the
    // weightless canvas-embed post-norm (always, when `Some`) INSIDE the graph. Baked into the
    // cached plan (the `(cc,p,sc_on)` key — see `DenoiseCache`) rather than a runtime gate, so the
    // compiled graph never branches at execute time.
    // `h_tap` (MTP Phase 1, issue #33): also expose the LM-head input as a second graph Output
    // (`DecodeHandles::h_out`) — see that field's doc. `false` for every existing call site;
    // `true` only from the decode loop / speculative-VERIFY call sites below when the caller
    // passed `h_out: Some(_)` to `generate_dense_backend`.
    // `dyn_sc_scale` (Vulkan-only perf, docs/diffusion-gemma.md's Phase-B "sc round-trip"
    // elimination): only meaningful when `gpu_sc == Some(true)`. `true` declares an EXTRA 1-element
    // Input (`DecodeHandles::temp_inv`) and wires it as the SC subgraph's `Op::Softmax::scale_buf`
    // instead of baking `scale: 1.0` — the denoise call site uploads a 4-byte scalar there each
    // step instead of premultiplying + reuploading the whole `[batch, vocab]` `sc_logits_in`.
    // `false` for every other call site (Metal keeps the original host-premultiply path).
    // Sampling: greedy unless INFR_TEMP is set (the CLI sets chat defaults for run/serve; the
    // golden/parity tests pin INFR_TEMP=0 or leave it unset). Defined BEFORE `build` — the
    // GPU-sampling ops bake the sampler config into the graph.
    let sampler = stage_forward.as_ref().map_or_else(
        || crate::sampling::Sampler::resolve(req, &ec.sampling),
        |stage| stage.sampler.parameters(),
    );
    let mut rng = crate::sampling::resolve_seed(req, &ec.sampling);
    // Repetition penalties (`infr serve`'s presence/frequency/repeat request fields). `None` for
    // every non-serve caller AND for any request that leaves them at their neutral defaults — see
    // `Penalties::resolve`. Additive penalties can mutate the row on Vulkan; repeat-window
    // penalties and constrained/speculative paths retain host sampling.
    let mut penalties = crate::sampling::Penalties::resolve(req);
    let penalize = penalties.is_some();
    // Speculative verification keeps the existing host semantics: rejected drafts must not
    // enter generated-token counts. Repeat-window penalties likewise stay on the host.
    let gpu_penalty_backend = be.name() == "vulkan"
        && !ec.spec.mtp
        && verify.is_none()
        && parallel_mtp_verify.is_none()
        && mtp_prefill_sink.is_none()
        && denoise_req.is_none()
        && logits_out.is_none()
        && h_out.is_none();
    let gpu_penalty_graph = gpu_penalty_backend
        && (penalties
            .as_ref()
            .is_some_and(crate::sampling::Penalties::gpu_supported)
            || parallel_decode.as_ref().is_some_and(|p| {
                p.samplers.iter().any(|s| {
                    s.penalties()
                        .is_some_and(crate::sampling::Penalties::gpu_supported)
                })
            })
            || stage_forward.as_ref().is_some_and(|stage| {
                stage
                    .sampler
                    .penalties()
                    .is_some_and(crate::sampling::Penalties::gpu_supported)
                    || stage.peers.iter().any(|peer| {
                        peer.sampler
                            .penalties()
                            .is_some_and(crate::sampling::Penalties::gpu_supported)
                    })
            }));
    let host_penalty = penalize
        && !(gpu_penalty_backend
            && penalties
                .as_ref()
                .is_none_or(crate::sampling::Penalties::gpu_supported));
    // GPU-resident greedy sampling (`Op::Argmax` appended to the decode graph): only the 4-byte
    // token id is read back per step — the [vocab] logits stay in VRAM (downloaded only for the
    // one-time `logits_out` hook). Grammar-constrained decodes need host logits every step
    // (llguidance masking). INFR_NO_GPU_ARGMAX forces the host path (A/B).
    let gpu_argmax = (sampler.temp <= 0.0 || sampler.top_k == 1)
        && constraint.is_none()
        && !host_penalty
        && ec.spec.gpu_argmax;
    // GPU-resident stochastic sampling (`Op::Sample`): temperature + top-k + top-p ON the device,
    // inverse-CDF'd with a host-drawn uniform uploaded as 4 bytes/token — the host consumes the
    // SAME xorshift stream as the host sampler (`next_uniform`), so the two paths are
    // distribution-identical. Gate mirrors the kernel bound (2..=SAMPLE_KMAX); top_k == 0
    // (full-vocab) and grammar-constrained decodes keep the host path. INFR_NO_GPU_SAMPLE = A/B.
    let gpu_sample = !gpu_argmax
        && sampler.temp > 0.0
        && (2..=infr_vulkan::Recorder::SAMPLE_KMAX).contains(&sampler.top_k)
        && constraint.is_none()
        && !host_penalty
        && caps.gpu_sample
        && ec.spec.gpu_sample;

    // DeepSeek V4 shape facts that the graph emit assumes. Keep them after weight upload so every
    // tensor declared by a V4 GGUF is validated before graph construction.
    if c.deepseek4 {
        if c.head_dim != 512 || c.indexer_head_size != 128 {
            return Err(anyhow!(
                "arch=deepseek4 cache kernels require key_length=512 and \
                 attention.indexer.key_length=128; got {} and {}",
                c.head_dim,
                c.indexer_head_size
            ));
        }
        // Hash-routed layers: `Op::GatherI32` reads the token's row of `ffn_gate_tid2eid` and
        // `Op::MoeFfn::expert_ids` runs those experts. Two things the emit assumes and the file
        // could break, both checked here because the graph builder has no way to report them.
        //
        // The gather indexes the table by TOKEN ID with no clamp (`gather_i32.comp`, and the CPU
        // arm's bounds assert), so the table must have exactly one row per vocabulary entry — the
        // same contract `Op::EmbedGather` reads `token_embd` under.
        let n_used = c.moe.map_or(0, |m| m.n_used);
        for l in (0..c.n_layer).filter(|&l| c.is_hash_moe_layer(l)) {
            if !c.is_moe_layer(l) {
                return Err(anyhow!(
                    "arch=deepseek4 (DeepSeek V4) layer {l} is hash-routed but is not a MoE layer, \
                     so its `blk.{l}.ffn_gate_tid2eid` selection has no expert bank to select from"
                ));
            }
            let name = format!("blk.{l}.ffn_gate_tid2eid.weight");
            let want = n_used * c.vocab;
            let got = g
                .tensors()
                .iter()
                .find(|t| t.name == name)
                .map(|t| t.shape.iter().product::<usize>())
                .unwrap_or(0);
            if got != want {
                return Err(anyhow!(
                    "arch=deepseek4 (DeepSeek V4): `{name}` holds {got} entries, not \
                     expert_used_count*vocab = {n_used}*{} = {want}. The hash gather indexes it by \
                     TOKEN ID, so a table that is not one row per vocabulary entry would read the \
                     wrong row — or past the end.",
                    c.vocab,
                ));
            }
        }
        // The hyper-connection shape every backend's fixed-size per-token scratch is built for.
        // `Op::HyperConnectMix` asserts both on the host; catching them here names the GGUF key.
        if c.hc_mult == 0 || c.hc_mult > infr_core::graph::HYPER_CONNECT_MAX_MULT as usize {
            return Err(anyhow!(
                "arch=deepseek4: deepseek4.hyper_connection.count = {} is outside 1..={} — every \
                 backend holds a token's whole hc x hc Sinkhorn matrix in a fixed-size array.",
                c.hc_mult,
                infr_core::graph::HYPER_CONNECT_MAX_MULT,
            ));
        }
        if c.hc_sinkhorn_iters == 0 {
            return Err(anyhow!(
                "arch=deepseek4: deepseek4.hyper_connection.sinkhorn_iterations = 0 — the \
                 reference's loop still runs one normalisation over `src` at 0, a shape no config \
                 asks for and one no backend here reproduces."
            ));
        }
        // The `[nope | rope]` head split the three rope sites slice out.
        if c.rope_dim > c.head_dim {
            return Err(anyhow!(
                "arch=deepseek4: rope.dimension_count {} exceeds attention.key_length {} — V4's \
                 head is [nope | rope] with the rotated dims LAST, so the rope width cannot exceed \
                 the head.",
                c.rope_dim,
                c.head_dim,
            ));
        }
        // The grouped output projection's two divisibility facts, both of which would otherwise
        // surface as a wrong `w_off` rather than an error.
        if c.o_group_count == 0 || !(nh * c.head_dim).is_multiple_of(c.o_group_count) {
            return Err(anyhow!(
                "arch=deepseek4: attention.output_group_count {} must divide n_head*key_length {}",
                c.o_group_count,
                nh * c.head_dim,
            ));
        }
    }
    let parallel_mtp_rows = parallel_mtp_verify
        .as_ref()
        .map(|request| request.rows_per_lane);
    let stage_decode_template = stage_forward.is_some();
    let build = |batch: usize,
                 start_pos: usize,
                 logits_rows: usize,
                 denoise: bool,
                 gpu_sc: Option<bool>,
                 dyn_sc_scale: bool,
                 h_tap: bool,
                 gpu_argmax: bool,
                 gpu_sample: bool,
                 // build the graph input as TOKEN IDS + an in-graph EmbedGather (gpu_embed
                 // callers) instead of the host-embedded f32 `hidden` rows.
                 use_ids: bool,
                 // Sets `Graph::mtp_verify` — see that field's doc. `true` from ONLY the
                 // speculative-VERIFY call site below (this fn's `verify` param is `Some`);
                 // `false` from every other caller (decode loop, batched prefill, DG denoise).
                 mtp_verify: bool,
                 // Decode batch whose rows are independent sequences. Stateful handles are bound
                 // per row; stateless activations and MoE routing remain aggregated.
                 independent_rows: bool,
                 // Optional multi-row boundaries for independent sequences. `None` retains the
                 // one-row-per-sequence decode layout.
                 independent_spans: Option<&[SequenceSpan]>,
                 // LAYER SPAN: emit the ops for `span` only, and carry the residual stream in a
                 // caller-owned buffer instead of graph scratch — `hidden` becomes an `Input` the
                 // caller binds and the ops mutate in place, so a span that is not the whole model
                 // can be chained with the spans around it (`Capabilities::graph_input_inplace` is
                 // what makes that chaining real; the seam's layer-major prefill is the caller).
                 // `None` = the whole model with `hidden` as scratch — every other call site, and
                 // byte-identical to what they built before the parameter existed.
                 span: Option<std::ops::Range<usize>>|
     -> (Graph, DecodeHandles) {
        let (l_first, l_end) = match &span {
            Some(r) => (r.start, r.end),
            None => (0, c.n_layer),
        };
        // A partial span's last layer is not `output_norm`'s input, so an LM head over it would be
        // reading a half-computed residual stream. Every span caller is headless by construction
        // (batched prefill); this is the guard that keeps it that way.
        assert!(
            l_end == c.n_layer || logits_rows == 0,
            "a partial layer span cannot carry the LM head (logits_rows={logits_rows})"
        );
        // gemma4-E2B's layer loop reads `per_layer_inp`, which the PROLOGUE computes — a span that
        // skips the prologue has no way to hand it over (it is a whole `[batch, n_layer*npl]`
        // tensor, not part of the residual stream). E2B prefills token-by-token today and never
        // asks for a span; reject it here rather than emit a graph with an unbound read.
        assert!(
            l_first == 0 || !e2b,
            "gemma4-E2B cannot start a layer span past layer 0 (per_layer_inp is prologue-built)"
        );
        // The widened `[batch, hc_mult, n_embd]` residual stream lives in graph scratch and is
        // collapsed back to `[batch, n_embd]` only by the model head. A partial layer span carries
        // its residual in the caller's `hidden` buffer, which is `n_embd` wide — there is nowhere
        // to hand the other `hc_mult - 1` streams over. `decode_start`'s batched-prefill gate keeps
        // V4 off that path entirely (see it); this is the backstop.
        assert!(
            !c.deepseek4 || stage_decode_template || (l_first == 0 && l_end == c.n_layer),
            "deepseek4 cannot be built as a partial layer span ({l_first}..{l_end} of {}): the \
             hyper-connection residual is hc_mult streams wide and a span hands over one",
            c.n_layer
        );
        let mut g = Graph::new();
        g.mtp_verify = mtp_verify;
        g.independent_rows = independent_rows;
        if !mtp_verify
            && !denoise
            && (logits_rows > 0 || stage_decode)
            && batch <= infr_core::backend::MAX_DECODE_ROWS
        {
            let no_interlock_full_graph = (stage_decode_template
                || (use_ids && l_first == 0 && l_end == c.n_layer))
                && matches!(
                    resident_full_graph_model(c),
                    Some(ResidentFullGraphModel::NoHostInterlock)
                );
            g.resident_submit_layers = Some(resident_auto_submit_layers(
                c,
                no_interlock_full_graph,
                start_pos + batch,
                batch,
            ));
        }
        if stage_decode_template
            && batch == 1
            && !mtp_verify
            && !h_tap
            && (!c.deepseek4 || c.deepseek41.is_some())
        {
            g.retarget_single_decode = Some(start_pos as u32);
        }
        if independent_rows {
            g.retarget_independent_decode =
                stage_decode_template && !mtp_verify && !h_tap && !c.deepseek4;
            g.sequence_spans = independent_spans.map_or_else(
                || {
                    (0..batch)
                        .map(|row| SequenceSpan {
                            row_start: row as u32,
                            rows: 1,
                            start_pos: start_pos as u32,
                        })
                        .collect()
                },
                <[SequenceSpan]>::to_vec,
            );
            assert_eq!(
                g.sequence_spans
                    .iter()
                    .map(|span| span.rows as usize)
                    .sum::<usize>(),
                batch,
                "independent sequence spans must cover the activation batch"
            );
        }
        let max_visible = if independent_rows {
            g.sequence_spans
                .iter()
                .map(|span| span.start_pos as usize + span.rows as usize)
                .max()
                .unwrap_or(start_pos + batch)
        } else {
            start_pos + batch
        };
        let min_start = if independent_rows {
            g.sequence_spans
                .iter()
                .map(|span| span.start_pos as usize)
                .min()
                .unwrap_or(start_pos)
        } else {
            start_pos
        };
        // DiffusionGemma: force the per-execute STATIC path for every graph of this model (see
        // `Graph::no_decode_replay`). The record-once replay's `_dyn` kernels agree with the
        // static recording only to float-reassociation noise; the entropy-bound denoise loop
        // chaotically amplifies that noise on the ONE committed-prefix KV row the decode loop
        // writes per prefill call (the frontier token) into different accepted tokens — default
        // and `INFR_SEAM_NO_REPLAY=1` runs produced different text. Only the rows==1 decode
        // graph is ever replay-eligible anyway (batched prefill/denoise are rows>1), and DG has
        // no autoregressive decode loop — its per-prefill decode is exactly one token — so this
        // costs nothing while making both modes bit-identical.
        g.no_decode_replay = c.diffusion_gemma || c.qwen4exp;
        g.decode_kv_position_offset = mrope_positions.as_deref().map_or(0, |table| {
            mrope_kv_position_offset(table, start_pos).expect("validated multimodal position row")
        });
        let f32d = |n: usize| TensorDesc::new(vec![n], DType::F32);
        // KV cache dtype: f16 by default (halves memory vs f32, tightens CPU↔GPU parity); Q8_0
        // per-side when the runner enabled it (see `k_fmt`/`v_fmt` at the cache alloc). ONLY the
        // persistent caches take this dtype — the roped q16/k16 staging stays f16
        // (`qk_norm_rope`/`rope_f16` write f16; a Q8_0 decl there would lie to any backend that
        // trusts it, and the Vulkan kv-write peephole fuses on the f16 decl).
        let kd = |n: usize| TensorDesc::new(vec![n], k_fmt);
        let vd = |n: usize| TensorDesc::new(vec![n], v_fmt);
        let f16d = |n: usize| TensorDesc::new(vec![n], DType::F16);
        // DeepSeek V4 hash-routed MoE: every such layer gathers its expert selection from its own
        // `ffn_gate_tid2eid` table BY TOKEN ID, so the graph needs the ids whether or not the
        // EMBEDDING is gathered on-device — `gpu_embed` gates on a `token_embd` dtype the gather
        // kernels cover, which a model can fail while still being hash-routed. The ids Input is
        // therefore declared for either reason; only `use_ids` also makes `hidden` an Internal.
        let hash_gather = c.deepseek4 && (l_first..l_end).any(|l| c.is_hash_moe_layer(l));
        // A chunked batched prefill uploads HOST-EMBEDDED f32 rows into the buffer it would
        // otherwise bind to the ids (see the `PfChunk::input` bind), so there is nowhere to put
        // them on a `use_ids == false` span. `batched_prefill_ok` excludes V4 outright; this names
        // the reason at the point that depends on it.
        assert!(
            !hash_gather || use_ids || span.is_none() || stage_decode_template,
            "a hash-routed deepseek4 layer span cannot be built without the token-id input"
        );
        // GPU embed gather: `hidden` becomes an Internal computed by the Op::EmbedGather pushed
        // just before the first layer op (after the table weight handle is declared) — unless a
        // layer span asked for it in a caller-owned buffer, where the gather writes the Input.
        let tok_ids =
            (use_ids || hash_gather).then(|| g.input(TensorDesc::new(vec![batch], DType::I32)));
        let hidden = if use_ids && span.is_none() {
            g.internal(f32d(batch * ne))
        } else {
            g.input(f32d(batch * ne))
        };
        let positions = g.input(TensorDesc::new(vec![batch], DType::I32));
        // Generated/text-only IMROPE rows select the same logical T position in every active
        // frequency pair. Emit the ordinary RoPE op for those batches; image rows retain the 4D
        // op. QSA history remains 4D independently because old image blocks still need H/W.
        let max_rope_pairs = (l_first..l_end)
            .map(|layer| c.layer_rope_dim(layer) / 2)
            .max()
            .unwrap_or(c.rope_dim / 2)
            .max(c.rope_dim / 2);
        let positions4 = mrope_positions
            .as_deref()
            .is_some_and(|table| {
                !mrope_rows_are_plain_rope(table, start_pos, batch, c.rope_sections, max_rope_pairs)
            })
            .then(|| g.input(TensorDesc::new(vec![batch, 4], DType::I32)));
        let image_rows = (c.deepseek41.is_some() && mm.is_some())
            .then(|| g.input(TensorDesc::new(vec![batch], DType::I32)));
        let mrope_history = mrope_positions
            .as_ref()
            .map(|_| g.input(TensorDesc::new(vec![max_ctx, 4], DType::I32)));
        let qwen_wide = (c.qwen4exp || (c.deepseek4 && stage_decode_template))
            .then(|| g.input(f32d(batch * c.hc_mult * ne)));
        let span_has_ple = (c.qwen4exp && (l_first..l_end).any(|l| c.is_ple_layer(l)))
            || c.deepseek41
                .as_ref()
                .and_then(|l| l.engram.as_ref())
                .is_some_and(|e| e.layers.iter().any(|l| (l_first..l_end).contains(l)));
        let ple_embd = span_has_ple.then(|| g.input(f32d(batch * model_lookup_width(c))));
        let ple_state = (span_has_ple && c.qwen4exp).then(|| {
            let hist = (c.ple_conv_kernel - 1) * c.ple_ngram_size;
            g.input(f32d(hist * c.hc_mult * ne))
        });
        let trace_recurrent = mtp_verify
            && mtp_trace.is_some_and(|(rows, _)| rows == batch || parallel_mtp_rows == Some(rows));
        let mtp_trace_rows = mtp_trace.map_or(0, |(_, trace_rows)| trace_rows);
        let mtp_ple_trace = (trace_recurrent && span_has_ple).then(|| {
            let hist = (c.ple_conv_kernel - 1) * c.ple_ngram_size;
            g.input(f32d(mtp_trace_rows * hist * c.hc_mult * ne))
        });
        let rope_freqs = rf_buf.as_ref().map(|(_, n)| g.input(f32d(*n)));
        // DeepSeek V2+ YaRN per-pair frequency divisors (qk_rope_dim/2 floats) — a per-step f32
        // Input like `rope_freqs` (uploaded once into `yff_buf`, rebound every execute).
        let yarn_ff = yff_buf.as_ref().map(|(_, n)| g.input(f32d(*n)));
        // gemma4 E2B per-(token,layer) TOKEN embedding rows `[batch, n_layer*npl]` — host-gathered
        // + dequanted (the big `per_layer_token_embd` table stays off-VRAM, gathered per token).
        // The full `per_layer_inp` consumed by the layer loop is computed from this on the GPU
        // (model_proj GEMV + RMSNorm), further down, once its weights are declared.
        // On-device per-layer gather (`gpu_ple` + a token-ids build): the rows become an
        // Internal filled by an Op::EmbedGather from the resident table — `pl_gathered` marks
        // that the driver must NOT bind it (DecodeHandles.pl_tok_in goes out as None).
        let pl_gathered = use_ids && gpu_ple;
        let pl_tok_in = if e2b {
            Some(if pl_gathered {
                g.internal(f32d(batch * c.n_layer * npl))
            } else {
                g.input(f32d(batch * c.n_layer * npl))
            })
        } else {
            None
        };
        // Phase-B perf: previous-step canvas logits `[batch, vocab]`, premultiplied by temp_inv on
        // the HOST before upload (keeps `Op::Softmax`'s `scale` a constant 1.0 across steps whose
        // temp_inv legitimately changes, so this same plan replays — see the denoise call site).
        let sc_logits_in = if gpu_sc == Some(true) {
            Some(g.input(f32d(batch * c.vocab)))
        } else {
            None
        };
        // Vulkan-only perf: the SC softmax's per-step temperature divisor, read from a 4-byte
        // device buffer instead of baked into the plan (see `dyn_sc_scale`'s doc above and
        // `Op::Softmax::scale_buf`). `None` keeps the SC subgraph's Softmax at the original
        // `scale: 1.0` (host-premultiplied `sc_logits_in` — Metal's path).
        let temp_inv_id = if gpu_sc == Some(true) && dyn_sc_scale {
            Some(g.input(f32d(1)))
        } else {
            None
        };
        // qwen35 DeltaNet layers have no KV cache — `k_cache[l]`/`v_cache[l]` instead declare that
        // layer's conv-state / DeltaNet-S-state Inputs (see the matching alloc in
        // `generate_dense_backend` and `MixerW::DeltaNet`'s use of them below).
        let mut k_cache = Vec::new();
        let mut v_cache = Vec::new();
        let mut mtp_k_trace = Vec::new();
        let mut mtp_v_trace = Vec::new();
        let mut qsa_k_cache = Vec::new();
        let mut qsa_block_cache = Vec::new();
        for l in 0..c.n_layer {
            if stage_span.as_ref().is_some_and(|span| !span.contains(&l)) {
                k_cache.push(g.input(f32d(1)));
                v_cache.push(g.input(f32d(1)));
                mtp_k_trace.push(None);
                mtp_v_trace.push(None);
                qsa_k_cache.push(None);
                qsa_block_cache.push(None);
                continue;
            }
            if c.is_recurrent_layer(l) {
                let conv_elems = (c.ssm_d_conv - 1) * c.recurrent_conv_channels();
                let s_elems = c.recurrent_state_elems();
                k_cache.push(g.input(f32d(conv_elems)));
                v_cache.push(g.input(f32d(s_elems)));
                mtp_k_trace
                    .push(trace_recurrent.then(|| g.input(f32d(mtp_trace_rows * conv_elems))));
                mtp_v_trace.push(trace_recurrent.then(|| g.input(f32d(mtp_trace_rows * s_elems))));
                qsa_k_cache.push(None);
                qsa_block_cache.push(None);
                continue;
            }
            if c.deepseek4 {
                let layout = crate::seam::dsv4_layer_layout(c, l, max_ctx);
                k_cache.push(g.input(TensorDesc::new(
                    vec![layout.raw_bytes.div_ceil(4)],
                    DType::U32,
                )));
                v_cache.push(g.input(TensorDesc::new(
                    vec![layout.state_bytes.div_ceil(4)],
                    DType::U32,
                )));
                mtp_k_trace.push(None);
                mtp_v_trace.push(None);
                qsa_k_cache.push(None);
                qsa_block_cache.push(None);
                continue;
            }
            // Declared rows MUST equal the allocation above — same widths from the same helper
            // (`crate::seam::kv_row_elems`, MLA's compressed K row and placeholder V included):
            // every backend derives the ring's row capacity from this declared element count
            // (row = pos % (numel / row_width)).
            let (k_row, v_row) = crate::seam::kv_row_elems(c, l);
            let rows_l = crate::seam::kv_rows(c, l, max_ctx, kv_ring, ec);
            k_cache.push(g.input(kd(crate::seam::kv_side_elems(rows_l * k_row))));
            v_cache.push(g.input(vd(crate::seam::kv_side_elems(rows_l * v_row))));
            mtp_k_trace.push(None);
            mtp_v_trace.push(None);
            qsa_k_cache.push(
                (crate::seam::qsa_raw_cache_bytes(c, l, max_ctx) > 0)
                    .then(|| g.input(f16d(max_ctx * c.indexer_head_size))),
            );
            qsa_block_cache.push(
                (crate::seam::qsa_block_cache_bytes(c, l, max_ctx) > 0).then(|| {
                    let ratio = c.layer_compress_ratio(l).max(1);
                    g.input(f32d((max_ctx / ratio).max(1) * c.indexer_head_size))
                }),
            );
        }

        // Weights — declared in the SAME order as the upload loop, pulling (dtype, numel) from
        // `wspecs` so each handle carries its native GGUF dtype (the backend dequants on read).
        // `wpush` records the handle in the flat `weights` list (for binding) and returns it.
        let mut weights: Vec<TensorId> = Vec::new();
        let mut wi = 0usize;
        let mut wpush = |g: &mut Graph, weights: &mut Vec<TensorId>| -> TensorId {
            let (dt, n) = wspecs[wi];
            wi += 1;
            let id = g.weight(TensorDesc::new(vec![n], dt));
            weights.push(id);
            id
        };
        let mut lw: Vec<LayerW> = Vec::new();
        for l in 0..c.n_layer {
            let fuse_gu = fuse_gu[l];
            let fuse_qkv = fuse_qkv[l];
            // Qwen3.8 stores both gated-residual mixers before the layer's token-mixer weights.
            // Their norm tensors also serve as harmless placeholders for LayerW's generic norm
            // fields; the qwen4 graph branch performs grouped normalization itself.
            let qwen_hc = c.qwen4exp.then(|| QwenLayerHcW {
                attn: QwenHcW {
                    norm: wpush(&mut g, &mut weights),
                    down: wpush(&mut g, &mut weights),
                    up: wpush(&mut g, &mut weights),
                    inject: Some(wpush(&mut g, &mut weights)),
                },
                ffn: QwenHcW {
                    norm: wpush(&mut g, &mut weights),
                    down: wpush(&mut g, &mut weights),
                    up: wpush(&mut g, &mut weights),
                    inject: Some(wpush(&mut g, &mut weights)),
                },
            });
            let attn_norm = if let Some(hc) = &qwen_hc {
                hc.attn.norm
            } else {
                wpush(&mut g, &mut weights)
            };
            // qwen35 gated-DeltaNet layer: 9 mixer weights, no q/k/v/qk_norm/bias/wo at all (mirrors
            // the `wload` skip above). `is_delta` is `false` for every non-qwen35 model.
            let is_delta = (c.qwen35 || c.qwen4exp) && !c.is_qwen_hybrid_attn_layer(l);
            let is_mla = c.is_mla_layer(l);
            let is_kda = c.bailingmoe3 && !is_mla;
            let mixer = if c.deepseek4 {
                // EXACT order of `wload`'s `is_dsv4` arm — `wpush` consumes `wspecs` sequentially,
                // so one handle out of place binds every later weight in the model one buffer off,
                // silently. The two hyper-connection triples are pushed right after `wo_b` for the
                // same reason (they upload there), even though they are not mixer weights.
                MixerW::Dsv4(Dsv4W {
                    sinks: wpush(&mut g, &mut weights),
                    wq_a: wpush(&mut g, &mut weights),
                    q_a_norm: wpush(&mut g, &mut weights),
                    wq_b: wpush(&mut g, &mut weights),
                    wkv: wpush(&mut g, &mut weights),
                    wkv_norm: wpush(&mut g, &mut weights),
                    wo_a: wpush(&mut g, &mut weights),
                    wo_b: wpush(&mut g, &mut weights),
                })
            } else if is_mla {
                let (wq_a, q_a_norm) = if c.is_lite {
                    (None, None)
                } else {
                    (
                        Some(wpush(&mut g, &mut weights)),
                        Some(wpush(&mut g, &mut weights)),
                    )
                };
                let wq_b = wpush(&mut g, &mut weights);
                let wkv_a_mqa = wpush(&mut g, &mut weights);
                let kv_a_norm = wpush(&mut g, &mut weights);
                let wk_b = wpush(&mut g, &mut weights);
                let wv_b = wpush(&mut g, &mut weights);
                let gate = c.bailingmoe3.then(|| wpush(&mut g, &mut weights));
                let wo = wpush(&mut g, &mut weights);
                // DeepSeek V3.2's five lightning-indexer slots, in the SAME order as the `wload`
                // arm above — `wpush` consumes `wspecs` SEQUENTIALLY, so a missing or reordered
                // declaration here would bind every later weight in the layer one buffer off,
                // silently.
                let indexer = c.deepseek32.then(|| IndexerW {
                    k_norm: wpush(&mut g, &mut weights),
                    k_norm_b: wpush(&mut g, &mut weights),
                    proj: wpush(&mut g, &mut weights),
                    attn_k: wpush(&mut g, &mut weights),
                    attn_q_b: wpush(&mut g, &mut weights),
                });
                MixerW::Mla(MlaW {
                    wq_a,
                    q_a_norm,
                    wq_b,
                    wkv_a_mqa,
                    kv_a_norm,
                    wk_b,
                    wv_b,
                    wo,
                    gate,
                    indexer,
                })
            } else if is_kda {
                let qkv = if kda_qkv_fused[l] {
                    KdaQkvW::Fused(wpush(&mut g, &mut weights))
                } else {
                    KdaQkvW::QkV {
                        qk: wpush(&mut g, &mut weights),
                        v: wpush(&mut g, &mut weights),
                    }
                };
                MixerW::Kda(KdaW {
                    qkv,
                    conv: wpush(&mut g, &mut weights),
                    forget: wpush(&mut g, &mut weights),
                    beta: wpush(&mut g, &mut weights),
                    a: wpush(&mut g, &mut weights),
                    dt_bias: wpush(&mut g, &mut weights),
                    norm: wpush(&mut g, &mut weights),
                    gate: wpush(&mut g, &mut weights),
                    out: wpush(&mut g, &mut weights),
                })
            } else if is_delta {
                let qkv = wpush(&mut g, &mut weights);
                let gate = wpush(&mut g, &mut weights);
                let conv1d = wpush(&mut g, &mut weights);
                let alpha = wpush(&mut g, &mut weights);
                let beta = wpush(&mut g, &mut weights);
                let ssm_a = wpush(&mut g, &mut weights);
                let dt_bias = wpush(&mut g, &mut weights);
                let ssm_norm = wpush(&mut g, &mut weights);
                let out = wpush(&mut g, &mut weights);
                MixerW::DeltaNet(DeltaW {
                    qkv,
                    gate,
                    conv1d,
                    alpha,
                    beta,
                    ssm_a,
                    dt_bias,
                    ssm_norm,
                    out,
                })
            } else {
                // Fused QKV: ONE concatenated weight handle serves q/k/v (the builder bakes each
                // projection's `w_off` slice); split form declares three.
                let (wq, wk, wv) = if fuse_qkv {
                    let wqkv = wpush(&mut g, &mut weights);
                    (wqkv, wqkv, Some(wqkv))
                } else {
                    let wq = wpush(&mut g, &mut weights);
                    let wk = wpush(&mut g, &mut weights);
                    let wv = if has_wv[l] {
                        Some(wpush(&mut g, &mut weights))
                    } else {
                        None
                    };
                    (wq, wk, wv)
                };
                // Qwen2 q/k/v biases — pushed here to match the `wload` order (after the q/k/v
                // weights, before qk_norm). Always three separate handles (they add to the SPLIT
                // q/k/v buffers, independent of whether the weights were fused).
                let (qb, kb, vb) = if c.qkv_bias {
                    (
                        Some(wpush(&mut g, &mut weights)),
                        Some(wpush(&mut g, &mut weights)),
                        Some(wpush(&mut g, &mut weights)),
                    )
                } else {
                    (None, None, None)
                };
                let (q_norm, k_norm) = if qk_norm {
                    (
                        Some(wpush(&mut g, &mut weights)),
                        Some(wpush(&mut g, &mut weights)),
                    )
                } else {
                    (None, None)
                };
                let wo = wpush(&mut g, &mut weights);
                let qsa = (c.qwen4exp && c.is_qwen_hybrid_attn_layer(l)).then(|| {
                    let k_norm = wpush(&mut g, &mut weights);
                    if fuse_qsa_prepare {
                        let q_norm = wpush(&mut g, &mut weights);
                        let qk_proj = wpush(&mut g, &mut weights);
                        QsaW {
                            k_norm,
                            k_proj: qk_proj,
                            q_norm,
                            q_proj: qk_proj,
                            fused_prepare: true,
                        }
                    } else {
                        QsaW {
                            k_norm,
                            k_proj: wpush(&mut g, &mut weights),
                            q_norm: wpush(&mut g, &mut weights),
                            q_proj: wpush(&mut g, &mut weights),
                            fused_prepare: false,
                        }
                    }
                });
                MixerW::Attn(AttnW {
                    wq,
                    wk,
                    wv,
                    qb,
                    kb,
                    vb,
                    q_norm,
                    k_norm,
                    wo,
                    qsa,
                })
            };
            // DeepSeek V4's two hyper-connection triples, in `wload`'s order: attn `(fn, base,
            // scale)` then ffn `(fn, base, scale)`.
            let hc = c.deepseek4.then(|| LayerHcW {
                attn: HcTriple {
                    w_fn: wpush(&mut g, &mut weights),
                    base: wpush(&mut g, &mut weights),
                    scale: wpush(&mut g, &mut weights),
                },
                ffn: HcTriple {
                    w_fn: wpush(&mut g, &mut weights),
                    base: wpush(&mut g, &mut weights),
                    scale: wpush(&mut g, &mut weights),
                },
            });
            let dsv4_compressed =
                if c.deepseek4 && c.deepseek41.is_none() && c.layer_compress_ratio(l) != 0 {
                    let attention = Dsv4CompressorW {
                        wkv: wpush(&mut g, &mut weights),
                        wgate: wpush(&mut g, &mut weights),
                        ape: wpush(&mut g, &mut weights),
                        norm: wpush(&mut g, &mut weights),
                    };
                    let indexer = (c.layer_compress_ratio(l) == 4).then(|| Dsv4IndexerW {
                        proj: wpush(&mut g, &mut weights),
                        q_b: wpush(&mut g, &mut weights),
                        compressor: Dsv4CompressorW {
                            wkv: wpush(&mut g, &mut weights),
                            wgate: wpush(&mut g, &mut weights),
                            ape: wpush(&mut g, &mut weights),
                            norm: wpush(&mut g, &mut weights),
                        },
                    });
                    Some(Dsv4CompressedW { attention, indexer })
                } else {
                    None
                };
            let dsv41 = c.deepseek41.as_ref().map(|layout| {
                let role = &layout.layers[l];
                let compressor = role.writes_compressed_kv().then(|| {
                    (
                        wpush(&mut g, &mut weights),
                        (role.ratio > 1).then(|| wpush(&mut g, &mut weights)),
                        wpush(&mut g, &mut weights),
                    )
                });
                let index_key = role
                    .writes_compressed_kv()
                    .then(|| (wpush(&mut g, &mut weights), wpush(&mut g, &mut weights)));
                let index_query = role
                    .runs_indexer()
                    .then(|| (wpush(&mut g, &mut weights), wpush(&mut g, &mut weights)));
                let engram = layout
                    .engram
                    .as_ref()
                    .is_some_and(|e| e.layers.contains(&l))
                    .then(|| (wpush(&mut g, &mut weights), wpush(&mut g, &mut weights)));
                super::weights::Dsv41LayerW {
                    compressor,
                    index_key,
                    index_query,
                    engram,
                }
            });
            let ple = c.is_ple_layer(l).then(|| QwenPleW {
                key: wpush(&mut g, &mut weights),
                value: wpush(&mut g, &mut weights),
                norm_key: wpush(&mut g, &mut weights),
                norm_query: wpush(&mut g, &mut weights),
                norm_conv: wpush(&mut g, &mut weights),
                conv: wpush(&mut g, &mut weights),
            });
            // bitnet SubLN attention-output norm — mirrors the `wload` push right after
            // `attn_output.weight` (loaded under the same `c.sub_norm && !is_delta` gate; bitnet
            // has no DeltaNet layers, so `is_delta` is always false there).
            let attn_sub_norm = if c.sub_norm && !is_delta {
                Some(wpush(&mut g, &mut weights))
            } else {
                None
            };
            let post_attn = if gemma {
                Some(wpush(&mut g, &mut weights))
            } else {
                None
            };
            let ffn_norm = if let Some(hc) = &qwen_hc {
                hc.ffn.norm
            } else {
                wpush(&mut g, &mut weights)
            };
            let ffn = if c.dual_moe() {
                let d_gate = wpush(&mut g, &mut weights);
                // fused: `d_up` is the SAME handle as `d_gate` (one concatenated upload, see the
                // matching `wload` above) — never separately read; mirrors `FfnW::Moe`'s
                // `up_exps: gate_up_exps` pattern for the same reason.
                let d_up = if fuse_gu {
                    d_gate
                } else {
                    wpush(&mut g, &mut weights)
                };
                FfnW::DiffusionMoe {
                    d_gate,
                    d_up,
                    fused_gu: fuse_gu,
                    d_down: wpush(&mut g, &mut weights),
                    d_post_norm: wpush(&mut g, &mut weights),
                    m_pre_norm: wpush(&mut g, &mut weights),
                    router: wpush(&mut g, &mut weights),
                    router_scale: wpush(&mut g, &mut weights),
                    gate_up_exps: wpush(&mut g, &mut weights),
                    down_exps: wpush(&mut g, &mut weights),
                    down_scale: wpush(&mut g, &mut weights),
                    m_post_norm: wpush(&mut g, &mut weights),
                }
            } else if c.moe.is_some() && c.is_moe_layer(l) {
                let router = wpush(&mut g, &mut weights);
                let gate_exps = wpush(&mut g, &mut weights);
                let fused_gate_up = layer_fused_experts[l];
                let up_exps = if fused_gate_up {
                    gate_exps
                } else {
                    wpush(&mut g, &mut weights)
                };
                FfnW::Moe {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps: wpush(&mut g, &mut weights),
                    fused_gate_up,
                    // ONE slot, two possible tensors: `wload`'s deepseek4 arm uploads
                    // `ffn_gate_tid2eid.weight` on a hash-routed layer and `exp_probs_b.bias` on
                    // every other, exclusively — so exactly one handle is pushed here, in that
                    // slot, or every later weight in the model binds one buffer off.
                    exp_probs_b: if layer_has_epb[l] {
                        Some(wpush(&mut g, &mut weights))
                    } else {
                        None
                    },
                    tid2eid: if c.is_hash_moe_layer(l) {
                        Some(wpush(&mut g, &mut weights))
                    } else {
                        None
                    },
                    shexp: if c.shexp_ff > 0 {
                        // Order MUST mirror the `wload` above: `gate_inp` (qwen35moe only) precedes
                        // the gate/up/down. llama4 has no gate tensor (`gate_inp = None`).
                        let gate_inp = if c.shexp_gated {
                            Some(wpush(&mut g, &mut weights))
                        } else {
                            None
                        };
                        Some(MoeSharedW {
                            gate_inp,
                            wgate: wpush(&mut g, &mut weights),
                            wup: wpush(&mut g, &mut weights),
                            wdown: wpush(&mut g, &mut weights),
                        })
                    } else {
                        None
                    },
                }
            } else if fuse_gu {
                FfnW::DenseFused {
                    wgu: wpush(&mut g, &mut weights),
                    wdown: wpush(&mut g, &mut weights),
                }
            } else {
                FfnW::Dense {
                    wgate: wpush(&mut g, &mut weights),
                    wup: wpush(&mut g, &mut weights),
                    wdown: wpush(&mut g, &mut weights),
                }
            };
            // bitnet SubLN FFN-intermediate norm — mirrors the `wload` push right after `ffn_down`.
            let ffn_sub_norm = if c.sub_norm {
                Some(wpush(&mut g, &mut weights))
            } else {
                None
            };
            let post_ffw = if gemma {
                Some(wpush(&mut g, &mut weights))
            } else {
                None
            };
            let (pl_inp_gate, pl_proj, pl_post_norm) = if e2b {
                (
                    Some(wpush(&mut g, &mut weights)),
                    Some(wpush(&mut g, &mut weights)),
                    Some(wpush(&mut g, &mut weights)),
                )
            } else {
                (None, None, None)
            };
            lw.push(LayerW {
                attn_norm,
                mixer,
                hc,
                qwen_hc,
                ple,
                dsv4_compressed,
                dsv41,
                attn_sub_norm,
                post_attn,
                ffn_norm,
                ffn,
                ffn_sub_norm,
                post_ffw,
                pl_inp_gate,
                pl_proj,
                pl_post_norm,
            });
        }
        // Qwen3.8 executes layer 0 and layers 1..end as separate graphs around the CPU PLE
        // hand-off. Keep an explicit directory so layer 0 can still name layer 1's router and
        // expert banks; it stays empty for prefill and every architecture without the validated
        // one-layer-ahead predictor.
        type PrefetchTarget = (TensorId, TensorId, TensorId, TensorId, bool);
        let prefetch_targets: Vec<Option<PrefetchTarget>> = if expert_prefetch && batch == 1 {
            lw.iter()
                .map(|layer| match &layer.ffn {
                    FfnW::Moe {
                        router,
                        gate_exps,
                        up_exps,
                        down_exps,
                        fused_gate_up,
                        ..
                    } => Some((*router, *gate_exps, *up_exps, *down_exps, *fused_gate_up)),
                    _ => None,
                })
                .collect()
        } else {
            Vec::new()
        };
        let qwen_hc_head = c.qwen4exp.then(|| QwenHcW {
            norm: wpush(&mut g, &mut weights),
            down: wpush(&mut g, &mut weights),
            up: wpush(&mut g, &mut weights),
            inject: None,
        });
        let w_out_norm = if let Some(hc) = &qwen_hc_head {
            hc.norm
        } else {
            wpush(&mut g, &mut weights)
        };
        let w_lm = wpush(&mut g, &mut weights);
        // DeepSeek V4's hyper-connection HEAD triple (`output_hc_fn/base/scale`) — model-level, and
        // uploaded right after the lm_head, so declared right after it too. `output_hc_fn` is
        // `{hc_dim, hc}` rather than `{hc_dim, (2+hc)*hc}`: the head has no sublayer to wrap, so
        // its `mixes` IS the `pre` chunk and `Op::HyperConnectMix { gates: None }` reads it at the
        // same `scale[0]`/`base[0..hc]` indices.
        let hc_head = (c.deepseek4 && c.deepseek41.is_none()).then(|| HcTriple {
            w_fn: wpush(&mut g, &mut weights),
            base: wpush(&mut g, &mut weights),
            scale: wpush(&mut g, &mut weights),
        });
        // GPU embed gather table: tied-lm_head models read the w_lm slot (same tensor); untied
        // models declare the extra upload here (mirrors the wload order).
        // Declarations MIRROR THE UPLOADS (generation-gated `gpu_embed`/`gpu_ple`, NOT the
        // per-build `use_ids`): wpush consumes wspecs sequentially, so a use_ids=false build
        // (MTP verify, DG denoise) must still declare every uploaded slot or every later
        // weight handle binds one buffer off.
        let w_embd = if gpu_embed && untied_lm {
            Some(wpush(&mut g, &mut weights))
        } else if gpu_embed {
            Some(w_lm) // tied: the lm_head slot IS the token_embd table
        } else {
            None
        };
        let w_ple = if gpu_ple {
            Some(wpush(&mut g, &mut weights))
        } else {
            None
        };
        // diffusion-gemma: self-conditioning gated-MLP handles — declared to match `wload`'s
        // upload order (right after lm_head, before the e2b projection weights). Read by the
        // in-graph SC subgraph below when `gpu_sc == Some(true)`; harmlessly unread otherwise
        // (every other build, including the CPU denoise path, which computes SC on the
        // host — see `diffusion_self_cond`).
        let (sc_pre_norm_id, sc_gate_id, sc_up_id, sc_down_id) = if c.diffusion_gemma {
            (
                Some(wpush(&mut g, &mut weights)),
                Some(wpush(&mut g, &mut weights)),
                Some(wpush(&mut g, &mut weights)),
                Some(wpush(&mut g, &mut weights)),
            )
        } else {
            (None, None, None, None)
        };
        // Phase-B perf: the SC soft-embedding weight — `token_embd` dequantized + TRANSPOSED to
        // f16 `[n_embd, n_vocab]` (row e holds embedding dim e across every vocab token; the
        // reference's `sc_embT` / `dg_ensure_sc_embT`). NOT a GGUF tensor (`wpush` doesn't cover
        // it) — built once on the host from the already-dequantized `token_embd` and bound
        // separately by the denoise call site (see `SeamKv::sc_embt`).
        let sc_embt_id = if gpu_sc == Some(true) {
            Some(g.weight(TensorDesc::new(vec![c.vocab * ne], DType::F16)))
        } else {
            None
        };
        // gemma4 E2B per-layer input-embedding projection weights — declared here to match the
        // `wload` upload order (right after lm_head/self_cond, before the gemma4 V-norm ones-vector).
        let (mp_w, pn_w) = if e2b {
            (
                Some(wpush(&mut g, &mut weights)),
                Some(wpush(&mut g, &mut weights)),
            )
        } else {
            (None, None)
        };
        let v_ones = if gemma4 {
            Some(wpush(&mut g, &mut weights))
        } else {
            None
        };
        // dual-FFN MoE (diffusion-gemma / gemma4 26B-A4B): weightless full-width (ne) RMSNorm
        // ones-vector for the MoE router's own input — see the matching upload in
        // `generate_dense_backend`'s init block.
        let router_ones = if c.dual_moe() {
            Some(wpush(&mut g, &mut weights))
        } else {
            None
        };
        // llama4 weightless per-head Q/K L2-norm ones-vector (`head_dim`-wide) — upload order
        // matches the `if c.kq_l2norm` block above.
        let qk_ones = if c.kq_l2norm {
            Some(wpush(&mut g, &mut weights))
        } else {
            None
        };
        // DeepSeek V4's `hc_mult*n_embd`-wide ones-vector for the weightless RMSNorm that feeds
        // every hyper-connection mixing matmul — upload order matches the `if c.deepseek4` block
        // at the end of the weight loop above.
        let hc_ones = if c.deepseek4 {
            Some(wpush(&mut g, &mut weights))
        } else {
            None
        };
        let dsv41_pool_zeros = c.deepseek41.as_ref().map(|_| wpush(&mut g, &mut weights));
        // `logits_rows == 0` (task #27): a HEADLESS graph — the chunked batched-prefill path,
        // whose per-chunk logits nothing ever consumes (the sampler reads the decode loop's own
        // fresh logits for the LAST prompt token; earlier rows' logits were always discarded).
        // No logits Output is declared and the whole LM-head tail (output_norm RmsNorm over the
        // chunk, last-row Copy, vocab-wide Linear, Softcap, sampling ops) is skipped — the
        // graph's effect is purely its KV writes.
        let logits = (logits_rows > 0).then(|| g.output(f32d(c.vocab * logits_rows)));

        // scratch (sized to the per-layer max × batch; ops reallocate dst, so these are upper bounds)
        let hn = g.internal(f32d(batch * ne));
        let q = g.internal(f32d(batch * max_qrow));
        let k = g.internal(f32d(batch * max_kvrow));
        let v = g.internal(f32d(batch * max_kvrow));
        // QkNorm+RoPE writes f16 (the GPU `qk_norm_rope` is f32-in→f16-out, can't be in place; the GPU
        // attention reads f16 q). q16/k16 hold the f16 normed+roped q/k for the q/k-norm (qwen3/gemma)
        // path; the llama RoPE-only path stays in f32 q/k. Free on the CPU (its store is f32 regardless).
        let q16 = g.internal(f16d(batch * max_qrow));
        let k16 = g.internal(f16d(batch * max_kvrow));
        let attn = g.internal(f32d(batch * max_qrow));
        // Qwen3.8 QSA scratch. Index rows are independent in batched Prefill; scalar decode keeps
        // using the compact gathered K/V buffers below.
        let qsa_ratio = if c.qwen4exp {
            c.compress_ratios.iter().copied().max().unwrap_or(4).max(1)
        } else {
            1
        };
        let (qsa_raw_k, qsa_q, qsa_q16, qsa_indices, qsa_gather_k, qsa_gather_v) = if c.qwen4exp {
            let max_rows = c.indexer_top_k.saturating_add(qsa_ratio - 1);
            let q_width = c.indexer_n_head * c.indexer_head_size;
            let qsa_q = g.internal(f32d(
                batch * (q_width + usize::from(fuse_qsa_prepare) * c.indexer_head_size),
            ));
            let qsa_raw_k = if fuse_qsa_prepare {
                qsa_q
            } else {
                g.internal(f32d(batch * c.indexer_head_size))
            };
            (
                qsa_raw_k,
                qsa_q,
                g.internal(f16d(batch * q_width)),
                g.internal(TensorDesc::new(
                    vec![batch * (c.indexer_top_k / qsa_ratio).max(1)],
                    DType::I32,
                )),
                g.internal(f16d(max_rows * max_kvrow.max(1))),
                g.internal(f16d(max_rows * max_kvrow.max(1))),
            )
        } else {
            // These aliases are never read on another architecture. Keeping them out of the
            // graph entirely preserves every pre-QSA graph's tensor and allocation layout.
            (k, q, q16, positions, k16, k16)
        };
        // DeepSeek2 MLA scratch: mla_q (f32 query with [nope|rope] per head, roped by the kernel),
        // mla_k16 (f32 K row staging; cast to f16 only at WriteKv — raw wkv_a_mqa outputs exceed f16 max before RMSNorm), mla_kv_cmpr (f32 latent for norm), mla_rope (f32 k_pe).
        let mla_q = if mla_qrow > 0 {
            Some(g.internal(f32d(batch * mla_qrow)))
        } else {
            None
        };
        let mla_k16 = if mla_key_len > 0 {
            Some(g.internal(f32d(batch * mla_key_len)))
        } else {
            None
        };
        let mla_kv_cmpr = if c.deepseek2 || c.bailingmoe3 {
            Some(g.internal(f32d(batch * c.kv_lora_rank)))
        } else {
            None
        };
        let mla_rope = if c.deepseek2 || c.bailingmoe3 {
            Some(g.internal(f32d(batch * c.qk_rope_dim)))
        } else {
            None
        };
        // DeepSeek V4 scratch (docs/deepseek.md § Stage 4), all f32 and all `.max(1)`-guarded so a
        // non-V4 model (`hc_mult`/`o_lora_rank`/… all 0) still gets valid, harmlessly-tiny
        // allocations — the same convention as the E2B/qwen35 scratch above.
        //
        //   hcr[0..2]  [batch, hc_mult*n_embd]  the widened residual stream, PING-PONGED: every
        //              output element of `Op::HyperConnectPost` reads every `src` stream of its
        //              `residual`, so it cannot run in place. Each layer wraps exactly TWO
        //              sublayers, so the parity returns to `hcr[0]` at every layer boundary and
        //              the pair is a fixed a→b→a per layer rather than a running index.
        //   hc_normed  [batch, hc_mult*n_embd]  weightless RMSNorm of the stream, the mix input
        //   hc_mixes   [batch, (2+hc)*hc]       the mixing matmul's output (wrapping form)
        //   hc_hmixes  [batch, hc]              ditto for the model head (`gates: None`)
        //   hc_pre / hc_post   [batch, hc]      collapse weights / per-stream output gates
        //   hc_comb    [batch, hc, hc]          Sinkhorn-normalised mixing matrix
        let hcw = c.hc_mult * ne;
        let (hcr, hc_normed) = if c.deepseek4 {
            (
                [
                    qwen_wide.unwrap_or_else(|| g.internal(f32d(batch * hcw.max(1)))),
                    g.internal(f32d(batch * hcw.max(1))),
                ],
                g.internal(f32d(batch * hcw.max(1))),
            )
        } else {
            // Preserve one TensorId per logical scratch without reserving DSV4's large buffers on
            // Qwen3.8. Keeping architecture-specific values distinct also makes future graph
            // changes less likely to turn an idle alias into a live overwrite.
            (
                [g.internal(f32d(1)), g.internal(f32d(1))],
                g.internal(f32d(1)),
            )
        };
        let hc_mixes = g.internal(f32d(batch * ((2 + c.hc_mult) * c.hc_mult).max(1)));
        let hc_hmixes = g.internal(f32d(batch * c.hc_mult.max(1)));
        let hc_pre_input = (c.deepseek41.is_some() && stage_decode_template)
            .then(|| g.input(f32d(batch * c.hc_mult)));
        let hc_pre = hc_pre_input.unwrap_or_else(|| g.internal(f32d(batch * c.hc_mult.max(1))));
        let hc_lag = g.internal(f32d(if c.deepseek41.is_some() {
            batch * c.hc_mult
        } else {
            1
        }));
        let hc_post = g.internal(f32d(batch * c.hc_mult.max(1)));
        let hc_comb = g.internal(f32d(batch * (c.hc_mult * c.hc_mult).max(1)));
        //   d4_qa      [batch, q_lora_rank]     the normed low-rank query intermediate
        //   d4_kv      [batch, head_dim]        the single MQA key/value row
        //   d4_rq      [batch, max(n_head,indexer_n_head)*rope_dim] shared rope-tail scratch
        //   d4_rkv     [batch, rope_dim]        the rope tail of the kv row
        //   d4_xg      [batch, hd_g]            one output-projection group's slice of `attn`
        //   d4_og      [batch, o_lora_rank]     that group's low-rank output
        //   d4_oa      [batch, o_group_count*o_lora_rank]  all groups' outputs, concatenated
        let d4_qa = g.internal(f32d(batch * c.q_lora_rank.max(1)));
        let (d4_kv, d4_rq, d4_rkv) = if c.deepseek4 {
            (
                g.internal(f32d(batch * c.head_dim.max(1))),
                g.internal(f32d(batch * (nh.max(c.indexer_n_head) * c.rope_dim).max(1))),
                g.internal(f32d(batch * c.rope_dim.max(1))),
            )
        } else {
            (
                g.internal(f32d(1)),
                g.internal(f32d(1)),
                g.internal(f32d(1)),
            )
        };
        // `o_group_count` is 0 on every non-V4 model (and refused as 0 on a V4 one), so this is
        // the harmless-allocation guard the rest of this block uses, not a real division.
        let d4_hdg = (nh * c.head_dim).checked_div(c.o_group_count).unwrap_or(0);
        let d4_xg = g.internal(f32d(batch * d4_hdg.max(1)));
        let d4_og = g.internal(f32d(batch * c.o_lora_rank.max(1)));
        let d4_oa = g.internal(f32d(batch * (c.o_group_count * c.o_lora_rank).max(1)));
        // Compressed-tier scratch. V4 remains on the deliberately scalar (batch==1) path, so one
        // set is reused serially by all 43 layers. HCA can expose ctx/128 rows; CSA is capped by
        // the block indexer's top-k. The gathered f16 K=V list feeds the existing sink-aware
        // attention op, preserving one shared softmax across raw and compressed rows.
        let d4_comp_values = g.internal(f32d((2 * c.head_dim).max(1)));
        let d4_comp_scores = g.internal(f32d((2 * c.head_dim).max(1)));
        let d4_comp = g.internal(f32d(c.head_dim.max(1)));
        let d4_lid_values = g.internal(f32d((2 * c.indexer_head_size).max(1)));
        let d4_lid_scores = g.internal(f32d((2 * c.indexer_head_size).max(1)));
        let d4_lid = g.internal(f32d(c.indexer_head_size.max(1)));
        let d4_ix_q = g.internal(f32d((c.indexer_n_head * c.indexer_head_size).max(1)));
        let d4_ix_q4 = g.internal(TensorDesc::new(
            vec![(c.indexer_n_head * crate::seam::DSV4_MXFP4_ROW_BYTES)
                .max(4)
                .div_ceil(4)],
            DType::U32,
        ));
        let d4_ix_w = g.internal(f32d(c.indexer_n_head.max(1)));
        let d4_visible4 = (start_pos + batch) / 4;
        let d4_top_k = c.indexer_top_k.min(d4_visible4);
        let d4_ix_topk = g.internal(TensorDesc::new(vec![d4_top_k.max(1)], DType::I32));
        let d4_raw_rows = (start_pos + batch).min(c.swa_window.max(1));
        let d4_hca_rows = (start_pos + batch) / 128;
        let d4_comp_selected = d4_hca_rows.max(d4_top_k);
        let d4_gather_rows = d4_raw_rows + d4_comp_selected;
        let d4_gather = if c.deepseek4 {
            g.internal(f16d((d4_gather_rows * c.head_dim).max(1)))
        } else {
            g.internal(f16d(1))
        };
        // deepseek32 lightning-indexer scratch. All f32: the k row is LayerNormed (so it never
        // leaves f16 range) but staying f32 also keeps the `Rope → WriteKv` peephole off it —
        // that fusion only fires on an f16 rope dst, and its fused kernels have no NEOX build.
        //   ix_q    [batch, indexer_n_head * indexer_head_size]  queries, roped in place
        //   ix_k    [batch, indexer_head_size]                   the ONE shared key row (MQA)
        //   ix_w    [batch, indexer_n_head]                      per-head weights (indexer_proj·x)
        //   ix_topk [batch, top_k]                               i32 selected key indices
        //   ix_mask [batch, kv_len]                              additive score mask for Op::Mla
        // `ix_topk`/`ix_mask` are sized by the SELECTION, so they scale with the context, not with
        // the model: `batch * kv_len` f32 is the mask's whole cost (see `Op::TopkMask`).
        let ix_top_k = c.indexer_top_k.min(start_pos + batch);
        let (ix_q, ix_k, ix_w, ix_topk, ix_mask) = if c.deepseek32 {
            (
                Some(g.internal(f32d(batch * c.indexer_n_head * c.indexer_head_size))),
                Some(g.internal(f32d(batch * c.indexer_head_size))),
                Some(g.internal(f32d(batch * c.indexer_n_head))),
                Some(g.internal(TensorDesc::new(vec![batch * ix_top_k], DType::I32))),
                Some(g.internal(f32d(batch * (start_pos + batch)))),
            )
        } else {
            (None, None, None, None, None)
        };
        // Fused-QKV prefill staging: the wide GEMM writes [batch, qrow+2·kvrow] here, then three
        // CopyStrided ops split it into q/k/v. Decode (batch==1) skips it (offset GEMVs).
        let qkvbuf = if fuse_qkv[l_first..l_end].iter().any(|&v| v) && batch > 1 {
            Some(g.internal(f32d(batch * (max_qrow + 2 * max_kvrow))))
        } else {
            None
        };
        // Mixed layers reuse GU's prefix as gate and activate the separate up in place.
        // GatedAct reads/writes the same up element, so all plans retain three-nff total scratch
        // (including actbuf), matching dense_act_reserve_at rather than adding a fourth buffer.
        let any_gu = fuse_gu[l_first..l_end].iter().any(|&v| v);
        let all_gu = fuse_gu[l_first..l_end].iter().all(|&v| v);
        let actbuf = g.internal(f32d(batch * nff));
        let (gbuf, ubuf, gubuf) = if any_gu {
            let gu = g.internal(f32d(batch * 2 * nff));
            (gu, if all_gu { gu } else { actbuf }, gu)
        } else {
            let gb = g.internal(f32d(batch * nff));
            let ub = g.internal(f32d(batch * nff));
            (gb, ub, gb)
        };
        let sub = g.internal(f32d(batch * ne));
        // E2B per-layer embed scratch: gate `[npl]` and projected `[ne]`.
        let (plg, plp) = if e2b {
            (
                g.internal(f32d(batch * npl.max(1))),
                g.internal(f32d(batch * ne)),
            )
        } else {
            (g.internal(f32d(1)), g.internal(f32d(1)))
        };

        // diffusion-gemma dual-FFN scratch (see docs/diffusion-gemma.md's FFN wiring): the dense
        // branch's own output (`d_out`, before summing with the MoE branch), the router's own
        // input row (`router_tmp` — a DIFFERENT normalization of `attn_out` than either FFN
        // branch reads), the MoE branch's input (`moe_in`) and raw output (`moe_out`). `d_out` and
        // `moe_out` are also used by ordinary MoE layers with a shared expert; only `router_tmp`
        // and `moe_in` are exclusive to dual-MoE.
        let dual = c.dual_moe();
        let shared_expert = lw.iter().any(|layer| layer.ffn.has_shared_expert());
        // `d_out` and `moe_out` are also the dense-shared/routed branch outputs for ordinary MoE
        // layers with a shared expert (Qwen3.8, Qwen3.6 MoE and Llama 4), not DiffusionGemma-only
        // scratch. Both must remain full rows whenever `FfnW::Moe::shexp` is present.
        let branch_outputs = dual || shared_expert;
        let d_out = g.internal(f32d(if branch_outputs { batch * ne } else { 1 }));
        let router_tmp = g.internal(f32d(if dual { batch * ne } else { 1 }));
        let moe_in = g.internal(f32d(if dual { batch * ne } else { 1 }));
        let moe_out = g.internal(f32d(if branch_outputs { batch * ne } else { 1 }));
        // qwen35moe shared-expert gate scratch: one raw (pre-sigmoid) logit per token, the
        // `Op::Linear(out_f=1)` output that `Op::MoeSharedExpertAdd` sigmoids — see its doc.
        // Harmlessly allocated (but unused) on every other arch, like the scratch above.
        let shexp_gate = g.internal(f32d(batch));

        // qwen35 attention out-gate scratch (the interleaved q+gate trap — see docs/qwen35.md):
        // `qg` holds the RAW `attn_q` projection (`[batch, nh*2*hd]`, q and gate interleaved per
        // head); `gate_a` holds the split-out gate, packed like `q` (`[batch, nh*hd]`), consumed by
        // the post-attention `GatedAct(Sigmoid)`. Unused (but harmlessly allocated) on every other
        // arch, exactly like the E2B scratch above.
        let qg = g.internal(f32d(batch * max_qrow * 2));
        let _gate_a = g.internal(f32d(batch * max_qrow));

        // qwen35 gated-DeltaNet mixer scratch (see docs/qwen35.md), reused across every DeltaNet
        // layer exactly like `hn`/`sub` above (qwen35's SSM dims are uniform across layers, unlike
        // gemma4's per-layer varying attention dims). `.max(1)`-guarded so a non-qwen35 model (every
        // q35_* dim is 0) still gets a valid, harmlessly-tiny allocation.
        let q35_cc = c.q35_conv_channels();
        let q35_di = c.ssm_d_inner;
        let q35_nk = c.q35_num_k_heads();
        let q35_kd = c.q35_head_k_dim();
        let q35_nv = c.q35_num_v_heads();
        let q35_vd = c.q35_head_v_dim();
        let q35_keydim = q35_nk * q35_kd;
        // Keep the recurrent mixer's simultaneously-live rows distinct. The layer-major graph can
        // split around routed-expert work, so reusing HC or attention TensorIds here is not merely
        // a byte-range alias: it changes the boundary/liveness identity seen by the pipeline.
        let dn_qkvbuf = g.internal(f32d(batch * q35_cc.max(1)));
        let dn_zbuf = g.internal(f32d(batch * q35_di.max(1)));
        let dn_convout = g.internal(f32d(batch * q35_cc.max(1)));
        let q35_vdim = q35_nv * q35_vd;
        let dn_qbuf = g.internal(f32d(batch * q35_keydim.max(1)));
        let dn_kbuf = g.internal(f32d(batch * q35_keydim.max(1)));
        let dn_vbuf = g.internal(f32d(batch * q35_vdim.max(1)));
        let dn_bbuf = g.internal(f32d(batch * q35_nv.max(1)));
        let dn_abuf = g.internal(f32d(batch * q35_nv.max(1)));
        let dn_out = g.internal(f32d(batch * q35_vdim.max(1)));
        // Ling KDA adds a vector forget projection, while its MLA layers add one gate scalar per
        // head. Both are shared scratch across mutually-exclusive layer mixer arms.
        let kda_forget = if c.bailingmoe3 {
            g.internal(f32d(batch * c.ssm_d_inner.max(1)))
        } else {
            g.internal(f32d(1))
        };
        let mla_gate = g.internal(f32d(batch * c.n_head.max(1)));

        // Qwen3.8 HC/PLE scratch. The wide residual itself is caller-owned (`qwen_wide`); these
        // buffers are reused serially by each layer and by both HC modules in that layer.
        let qwen_alt = g.internal(f32d(batch * hcw.max(1)));
        let qwen_normed = g.internal(f32d(batch * hcw.max(1)));
        let qwen_low = g.internal(f32d(batch * c.hc_low_rank.max(1)));
        let qwen_gate = g.internal(f32d(batch * hcw.max(1)));
        let qwen_inject = g.internal(f32d(batch * c.hc_mult.max(1)));
        let ple_key = g.internal(f32d(batch * hcw.max(1)));
        let ple_query = g.internal(f32d(batch * hcw.max(1)));
        let ple_gated = g.internal(f32d(batch * hcw.max(1)));
        let ple_conv = g.internal(f32d(batch * hcw.max(1)));

        let eps = c.rms_eps;

        // DeepSeek V4 hyper-connection WRAP-PRE: everything between the widened residual `res` and
        // the single `[batch, n_embd]` vector `dst` a sublayer consumes.
        //
        //   normed = rmsnorm(res flattened to hc_mult*n_embd)     (weightless — `hc_ones`)
        //   mixes  = normed · triple.fn                            [(2+hc)*hc]
        //   (pre, post, comb) = HyperConnectMix(mixes, scale, base)
        //   dst    = Σ_h res[·, h, ·] * pre[·, h]
        //
        // `post`/`comb` stay in `hc_post`/`hc_comb` for the matching `Op::HyperConnectPost` that
        // closes this wrap. The two wraps of a layer are strictly sequential (attention's Post runs
        // before the FFN's Mix overwrites them), which is what lets one pair of buffers serve both.
        let hc_wrap_pre = |g: &mut Graph,
                           t: &HcTriple,
                           res: TensorId,
                           dst: TensorId,
                           collapse: Option<TensorId>| {
            let ones = hc_ones.expect("deepseek4 build always declares hc_ones");
            g.push(Op::RmsNorm {
                x: res,
                weight: ones,
                dst: hc_normed,
                rows: batch as u32,
                dim: hcw as u32,
                eps,
            });
            g.push(Op::Linear {
                x: hc_normed,
                weight: t.w_fn,
                dst: hc_mixes,
                m: batch as u32,
                in_f: hcw as u32,
                out_f: ((2 + c.hc_mult) * c.hc_mult) as u32,
                w_off: 0,
            });
            g.push(Op::HyperConnectMix {
                mixes: hc_mixes,
                scale: t.scale,
                base: t.base,
                pre: hc_pre,
                gates: Some(HyperGates {
                    post: hc_post,
                    comb: hc_comb,
                }),
                rows: batch as u32,
                hc: c.hc_mult as u32,
                eps: c.hc_eps,
                n_iter: c.hc_sinkhorn_iters as u32,
            });
            if let Some(collapse) = collapse {
                g.push(Op::HyperConnectPre {
                    x: res,
                    weights: collapse,
                    dst,
                    rows: batch as u32,
                    hc: c.hc_mult as u32,
                    n_embd: ne as u32,
                });
            }
        };
        let qwen_hc_mix =
            |g: &mut Graph,
             t: &QwenHcW,
             res: TensorId,
             dst: TensorId,
             injection: Option<(TensorId, TensorId, TensorId)>| {
                if let Some((residual, block, gate)) = injection {
                    g.push(Op::QwenHcInjectNorm {
                        residual,
                        block,
                        gate,
                        norm: t.norm,
                        residual_dst: res,
                        normed_dst: qwen_normed,
                        rows: batch as u32,
                        hc: c.hc_mult as u32,
                        n_embd: ne as u32,
                        eps,
                    });
                } else {
                    g.push(Op::QwenHcNorm {
                        x: res,
                        norm: t.norm,
                        dst: qwen_normed,
                        rows: batch as u32,
                        hc: c.hc_mult as u32,
                        n_embd: ne as u32,
                        eps,
                    });
                }
                let inject = t.inject;
                let fused_down_inject = fuse_qwen_hc_down_inject
                    && (batch == 1
                        || ((2..=4).contains(&batch)
                            && inject.is_some_and(|id| g.desc(id).dtype == DType::Q8_0)))
                    && inject.is_some_and(|inject| {
                        g.desc(t.down).dtype == DType::Q8_0
                            && matches!(g.desc(inject).dtype, DType::F32 | DType::Q8_0)
                            && hcw.is_multiple_of(32)
                    });
                if let Some(inject) = inject.filter(|_| fused_down_inject) {
                    g.push(Op::QwenHcDownInject {
                        x: qwen_normed,
                        down_weight: t.down,
                        inject_weight: inject,
                        low_dst: qwen_low,
                        inject_dst: qwen_inject,
                        rows: batch as u32,
                        in_f: hcw as u32,
                        low_rank: c.hc_low_rank as u32,
                        hc: c.hc_mult as u32,
                        silu_scale: 1.0 / c.hc_mult as f32,
                    });
                } else {
                    g.push(Op::Linear {
                        x: qwen_normed,
                        weight: t.down,
                        dst: qwen_low,
                        m: batch as u32,
                        in_f: hcw as u32,
                        out_f: c.hc_low_rank as u32,
                        w_off: 0,
                    });
                    g.push(Op::Silu {
                        x: qwen_low,
                        dst: qwen_low,
                        n: (batch * c.hc_low_rank) as u32,
                        scale: 1.0 / c.hc_mult as f32,
                    });
                }
                g.push(Op::Linear {
                    x: qwen_low,
                    weight: t.up,
                    dst: qwen_gate,
                    m: batch as u32,
                    in_f: c.hc_low_rank as u32,
                    out_f: hcw as u32,
                    w_off: 0,
                });
                g.push(Op::QwenHcMix {
                    x: qwen_normed,
                    gate: qwen_gate,
                    dst,
                    rows: batch as u32,
                    hc: c.hc_mult as u32,
                    n_embd: ne as u32,
                });
                if let Some(inject) = inject.filter(|_| !fused_down_inject) {
                    g.push(Op::Linear {
                        x: qwen_normed,
                        weight: inject,
                        dst: qwen_inject,
                        m: batch as u32,
                        in_f: hcw as u32,
                        out_f: c.hc_mult as u32,
                        w_off: 0,
                    });
                }
            };

        // Everything from here to the layer loop is the PROLOGUE: it produces the layer stack's
        // input from the token ids, so it belongs to the span that starts at layer 0. A later span
        // reads the residual stream the earlier one left in the bound `hidden` buffer instead.
        let prologue = l_first == 0;
        // GPU embed gather: materialize `hidden` from the token ids ON the device — the first op
        // of the graph, so every consumer below is unchanged. Bakes Gemma's sqrt(n_embd) scale.
        if let (Some(ids), Some(tbl), true) = (tok_ids, w_embd, prologue) {
            g.push(Op::EmbedGather {
                ids,
                table: tbl,
                dst: hidden,
                rows: batch as u32,
                ne: ne as u32,
                scale: if gemma { (ne as f32).sqrt() } else { 1.0 },
            });
        }
        // gemma4-E2B: the per-layer token rows from the resident table — same gather, same ids,
        // scale = sqrt(npl) (mirrors the host `e2b_ipl_rows`).
        if pl_gathered && prologue {
            if let (Some(ids), Some(tbl), Some(dst)) = (tok_ids, w_ple, pl_tok_in) {
                g.push(Op::EmbedGather {
                    ids,
                    table: tbl,
                    dst,
                    rows: batch as u32,
                    ne: (c.n_layer * npl) as u32,
                    scale: (npl as f32).sqrt(),
                });
            }
        }

        // gemma4 E2B prologue: compute the full per-(token,layer) input vector `per_layer_inp`
        // ([batch, n_layer*npl]) that the layer loop below consumes, on the GPU — matches
        // llama.cpp's split (host: gather+dequant the per-layer token embedding row; GPU: the
        // model_proj GEMV + RMSNorm + combine). `hidden` here is already the scaled token
        // embedding (`emb = token_embd[tok] * embed_scale`), so it IS the `emb` the host version
        // used to dot against `model_proj`.
        let per_layer_inp =
            if let (Some(mp_w), Some(pn_w), Some(pl_tok_in)) = (mp_w, pn_w, pl_tok_in) {
                let nlnpl = c.n_layer * npl;
                let acc = g.internal(f32d(batch * nlnpl));
                g.push(Op::Linear {
                    x: hidden,
                    weight: mp_w,
                    dst: acc,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: nlnpl as u32,
                    w_off: 0,
                });
                g.push(Op::Scale {
                    x: acc,
                    dst: acc,
                    s: 1.0 / (ne as f32).sqrt(),
                    n: (batch * nlnpl) as u32,
                });
                let normed = g.internal(f32d(batch * nlnpl));
                g.push(Op::RmsNorm {
                    x: acc,
                    weight: pn_w,
                    dst: normed,
                    rows: (batch * c.n_layer) as u32,
                    dim: npl as u32,
                    eps,
                });
                let ipl = g.internal(f32d(batch * nlnpl));
                g.push(Op::Add {
                    a: normed,
                    b: pl_tok_in,
                    dst: ipl,
                    n: (batch * nlnpl) as u32,
                });
                g.push(Op::Scale {
                    x: ipl,
                    dst: ipl,
                    s: 1.0 / 2f32.sqrt(),
                    n: (batch * nlnpl) as u32,
                });
                Some(ipl)
            } else {
                None
            };

        // Phase-B perf: DiffusionGemma in-graph canvas embedding (ported from the reference's
        // `dg_canvas_embed` in diffusion-gemma.cpp — see docs/diffusion-gemma.md's Phase-B).
        // `hidden` at this point holds ONLY the raw scaled canvas embedding
        // (`embed(tok)·√n_embd`, no SC add, no norm — the host caller uploads exactly that
        // instead of the Phase-A fully-baked residual). Runs BEFORE the layer loop below, which
        // reads/mutates `hidden` in place exactly as every other caller's — no change needed
        // there.
        if let (Some(sc_on), true) = (gpu_sc, prologue) {
            if sc_on {
                let sc_logits_in =
                    sc_logits_in.expect("gpu_sc(true) plan always declares sc_logits_in");
                let sc_embt = sc_embt_id.expect("gpu_sc(true) plan always declares sc_embt_id");
                let (sc_pre_norm_id, sc_gate_id, sc_up_id, sc_down_id) = (
                    sc_pre_norm_id.expect("diffusion-gemma always declares sc_pre_norm_id"),
                    sc_gate_id.expect("diffusion-gemma always declares sc_gate_id"),
                    sc_up_id.expect("diffusion-gemma always declares sc_up_id"),
                    sc_down_id.expect("diffusion-gemma always declares sc_down_id"),
                );
                let vocab = c.vocab;
                // probs = softmax(sc_logits * scale). `dyn_sc_scale`: `scale_buf` reads temp_inv
                // from a device buffer per step (Vulkan) — `scale: 1.0` below is then ignored.
                // Otherwise temp_inv was already applied on the host, so `scale: 1.0` is the real
                // value (see `sc_logits_in`'s doc / Metal's path).
                let probs = g.internal(f32d(batch * vocab));
                g.push(Op::Softmax {
                    x: sc_logits_in,
                    dst: probs,
                    rows: batch as u32,
                    dim: vocab as u32,
                    scale: 1.0,
                    scale_buf: temp_inv_id,
                });
                // soft = (probs @ sc_embT) * sqrt(n_embd) — sc_embT is [n_embd, n_vocab]
                // (Op::Linear's `weight: [out_f, in_f]` convention), so this is exactly the
                // reference's `ggml_mul_mat(sc_embT, probs)`.
                let soft = g.internal(f32d(batch * ne));
                g.push(Op::Linear {
                    x: probs,
                    weight: sc_embt,
                    dst: soft,
                    m: batch as u32,
                    in_f: vocab as u32,
                    out_f: ne as u32,
                    w_off: 0,
                });
                g.push(Op::Scale {
                    x: soft,
                    dst: soft,
                    s: (ne as f32).sqrt(),
                    n: (batch * ne) as u32,
                });
                // sc_pre_norm: a NORMAL (weighted) rmsnorm — unlike the canvas embedding's
                // weightless one below.
                let sc_normed = g.internal(f32d(batch * ne));
                g.push(Op::RmsNorm {
                    x: soft,
                    weight: sc_pre_norm_id,
                    dst: sc_normed,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps,
                });
                // Gated-GELU MLP: down(gelu_tanh(gate·normed) * (up·normed)).
                let sc_g = g.internal(f32d(batch * nff));
                let sc_u = g.internal(f32d(batch * nff));
                g.push(Op::Linear {
                    x: sc_normed,
                    weight: sc_gate_id,
                    dst: sc_g,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: nff as u32,
                    w_off: 0,
                });
                g.push(Op::Linear {
                    x: sc_normed,
                    weight: sc_up_id,
                    dst: sc_u,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: nff as u32,
                    w_off: 0,
                });
                let sc_act = g.internal(f32d(batch * nff));
                g.push(Op::GatedAct {
                    gate: sc_g,
                    up: sc_u,
                    dst: sc_act,
                    rows: batch as u32,
                    nff: nff as u32,
                    act: Activation::Gelu,
                    up_off: 0,
                    up_stride: 0,
                    gate_stride: 0,
                    gate_block_width: 0,
                    swiglu_clamp: None,
                });
                let sc_sig = g.internal(f32d(batch * ne));
                g.push(Op::Linear {
                    x: sc_act,
                    weight: sc_down_id,
                    dst: sc_sig,
                    m: batch as u32,
                    in_f: nff as u32,
                    out_f: ne as u32,
                    w_off: 0,
                });
                g.push(Op::Add {
                    a: hidden,
                    b: sc_sig,
                    dst: hidden,
                    n: (batch * ne) as u32,
                });
            }
            // weightless canvas-embed post-norm (no scale weight — matches `dg_canvas_embed`
            // exactly). Reuses `router_ones` (the same ne-wide ones vector diffusion-gemma
            // already declares for the MoE router's weightless norm) instead of a new weight.
            let ones =
                router_ones.expect("diffusion-gemma gpu_sc build always declares router_ones");
            g.push(Op::RmsNorm {
                x: hidden,
                weight: ones,
                dst: hidden,
                rows: batch as u32,
                dim: ne as u32,
                eps,
            });
        }

        // DeepSeek V4: WIDEN the embedding into the `hc_mult` parallel residual streams the layer
        // stack carries. Every stream starts as a copy of `hidden`; the model head collapses them
        // back into `hidden` after the last layer.
        //
        // **This replication is an ASSUMPTION, not a transcription** — `docs/deepseek.md` § Stage 4
        // was written from `llama-kv-cache-dsv4.cpp` and `deepseek4.cpp`'s attention/HC/MoE blocks,
        // and neither it nor `docs/backlog.md` § B-DSV4-WIRING records how the reference seeds the
        // widened stream. Replicating the input across streams is what the hyper-connections
        // formulation calls for and what makes the head's collapse a partition of unity at depth 0;
        // it is recorded as unverified in `docs/backlog.md` § B-DSV4-HC.
        if c.deepseek4 && prologue {
            for h in 0..c.hc_mult {
                g.push(Op::CopyStrided {
                    src: hidden,
                    src_off: 0,
                    src_stride: ne as u32,
                    dst: hcr[0],
                    dst_off: (h * ne) as u32,
                    dst_stride: hcw as u32,
                    rows: batch as u32,
                    n: ne as u32,
                });
            }
        }
        if c.qwen4exp && prologue {
            let wide = qwen_wide.expect("qwen4exp build always declares qwen_wide");
            for h in 0..c.hc_mult {
                g.push(Op::CopyStrided {
                    src: hidden,
                    src_off: 0,
                    src_stride: ne as u32,
                    dst: wide,
                    dst_off: (h * ne) as u32,
                    dst_stride: hcw as u32,
                    rows: batch as u32,
                    n: ne as u32,
                });
            }
        }

        let mut dsv41_selections = vec![None; c.n_layer];
        let mut dsv41_candidates = None;
        let mut dsv41_attention_scratch = super::deepseek41_graph::Scratch::default();
        for (l, lw) in lw.iter().enumerate().take(l_end).skip(l_first) {
            let fuse_qkv = fuse_qkv[l];
            if let Some((projection, gate)) = lw.dsv41.as_ref().and_then(|w| w.engram) {
                let e = c.deepseek41.as_ref().unwrap().engram.as_ref().unwrap();
                let site = e.layers.iter().position(|&site| site == l).unwrap();
                let width = e.heads_per_layer() * e.head_dim;
                let input = g.internal(TensorDesc::new(vec![batch, width], DType::F32));
                g.push(Op::Copy {
                    src: ple_embd.expect("Engram lookup rows"),
                    src_off: (site * batch * width) as u32,
                    dst: input,
                    dst_off: 0,
                    n: (batch * width) as u32,
                });
                let kv = g.internal(TensorDesc::new(vec![batch, c.hc_mult + 1, ne], DType::F32));
                g.push(Op::Linear {
                    x: input,
                    weight: projection,
                    dst: kv,
                    m: batch as u32,
                    in_f: width as u32,
                    out_f: ((c.hc_mult + 1) * ne) as u32,
                    w_off: 0,
                });
                g.push(Op::NormalizedLookupInject {
                    x: hcr[0],
                    kv,
                    weight: gate,
                    token_mask: image_rows,
                    invert_mask: true,
                    dst: hcr[0],
                    rows: batch as u32,
                    hc: c.hc_mult as u32,
                    dim: ne as u32,
                    eps: c.rms_eps,
                });
            }
            if let Some(pw) = &lw.ple {
                let wide = qwen_wide.expect("a qwen4exp PLE layer needs qwen_wide");
                let embd = ple_embd.expect("a qwen4exp PLE layer needs ple_embd");
                let state = ple_state.expect("a qwen4exp PLE layer needs ple_state");
                let ple_in = (c.ple_ngram_size - 1) * c.ple_heads_per_ngram * c.ple_head_dim;
                g.push(Op::Linear {
                    x: embd,
                    weight: pw.key,
                    dst: ple_key,
                    m: batch as u32,
                    in_f: ple_in as u32,
                    out_f: hcw as u32,
                    w_off: 0,
                });
                g.push(Op::Linear {
                    x: embd,
                    weight: pw.value,
                    dst: hn,
                    m: batch as u32,
                    in_f: ple_in as u32,
                    out_f: ne as u32,
                    w_off: 0,
                });
                g.push(Op::QwenHcNorm {
                    x: ple_key,
                    norm: pw.norm_key,
                    dst: ple_key,
                    rows: batch as u32,
                    hc: c.hc_mult as u32,
                    n_embd: ne as u32,
                    eps,
                });
                g.push(Op::QwenHcNorm {
                    x: wide,
                    norm: pw.norm_query,
                    dst: ple_query,
                    rows: batch as u32,
                    hc: c.hc_mult as u32,
                    n_embd: ne as u32,
                    eps,
                });
                g.push(Op::QwenPleGate {
                    key: ple_key,
                    query: ple_query,
                    value: hn,
                    dst: ple_gated,
                    rows: batch as u32,
                    hc: c.hc_mult as u32,
                    n_embd: ne as u32,
                });
                // Preserve the unnormalised gated value for the residual add; ple_key is dead
                // after the gate reduction and can hold the convolution input.
                g.push(Op::QwenHcNorm {
                    x: ple_gated,
                    norm: pw.norm_conv,
                    dst: ple_key,
                    rows: batch as u32,
                    hc: c.hc_mult as u32,
                    n_embd: ne as u32,
                    eps,
                });
                g.push(Op::Conv1dSilu {
                    x: ple_key,
                    weight: pw.conv,
                    state,
                    state_trace: mtp_ple_trace,
                    dst: ple_conv,
                    rows: batch as u32,
                    channels: hcw as u32,
                    kernel: ((c.ple_conv_kernel - 1) * c.ple_ngram_size + 1) as u32,
                });
                g.push(Op::Add {
                    a: wide,
                    b: ple_gated,
                    dst: qwen_alt,
                    n: (batch * hcw) as u32,
                });
                g.push(Op::Add {
                    a: qwen_alt,
                    b: ple_conv,
                    dst: wide,
                    n: (batch * hcw) as u32,
                });
            }
            // Per-layer dims (gemma4 SWA vs full; uniform for every other model).
            let hd = c.layer_head_dim(l);
            let nkv = c.layer_n_kv(l);
            let kvrow = nkv * hd;
            let qrow = nh * hd;
            let nff_l = c.layer_n_ff(l);
            let theta = c.layer_rope_theta(l); // gemma dual-rope (SWA 1e4 / full 1e6); uniform else
            let rope_dim = c.layer_rope_dim(l);
            // EVERY deepseek4 layer is sliding-window (`set_swa_pattern(0)`) — never `Causal`.
            let swa = (gemma || c.deepseek4) && c.is_swa_layer(l);
            // llama4 iRoPE: NoPE (global) layers skip rope entirely; rope (local) layers apply a
            // weightless per-head L2-norm to Q/K AFTER rope (`Llama4TextL2Norm`). `l2norm` is the
            // ones-vector handle on llama4 rope layers, `None` on NoPE layers and every other model.
            let nope = c.is_nope_layer(l);
            let l2norm = if nope { None } else { qk_ones };
            // DiffusionGemma canvas denoise (docs/diffusion-gemma.md): every canvas query attends
            // the SAME fixed bidirectional range `[lo, kv_len)` — `lo = 0` on full-attention
            // layers (every prompt + canvas key visible), `lo = max(0, P-(n_swa-1))` on SWA
            // layers (only the last `n_swa-1` prompt positions, but every canvas key — canvas
            // keys live in `[P, kv_len)` ⊆ `[lo, kv_len)` on both layer types since `lo <= P`).
            // `start_pos` IS `P` here (the denoise batch starts right after the cached prompt).
            let mask = if denoise {
                let lo = if swa {
                    start_pos.saturating_sub(c.swa_window.saturating_sub(1))
                } else {
                    0
                };
                AttnMask::Canvas { lo }
            } else if swa {
                AttnMask::SlidingWindow(c.swa_window)
            } else {
                AttnMask::Causal
            };
            // gemma4: attn scale 1.0 (QK-norm controls magnitude); everyone else 1/√hd.
            let scale = if gemma4 {
                1.0
            } else {
                1.0 / (hd as f32).sqrt()
            };
            // gemma4 proportional-RoPE applies only on full-attention layers.
            let layer_ff = if gemma4 && !swa { rope_freqs } else { None };
            // DeepSeek V4 / Ling per-layer SwiGLU clamps: `swiglu_clamp_exp[il]` on the routed
            // experts and `swiglu_clamp_shexp[il]` on the shared one. Ling Tiny stores zeroes
            // because its GGUF omits both optional keys. `infr_core::graph::swiglu_clamp` owns the
            // `limit > 1e-6` disabled gate; passing a non-clamping layer's raw 0.0 through as
            // `Some(0.0)` would clamp that whole FFN to zero. `None` for every other arch.
            let (clamp_exp, clamp_shexp) = if c.deepseek4 || c.bailingmoe3 {
                (
                    infr_core::graph::swiglu_clamp(c.swiglu_clamp_exp[l]),
                    infr_core::graph::swiglu_clamp(c.swiglu_clamp_shexp[l]),
                )
            } else {
                (None, None)
            };
            // attn input norm. DeepSeek V4 reads the widened residual through its attention
            // hyper-connection wrap instead of reading `hidden` directly: the wrap collapses the
            // `hc_mult` streams into `hn`, and `attn_norm` then normalises that.
            let attn_in = if let Some(hcl) = &lw.qwen_hc {
                let wide = qwen_wide.expect("qwen4exp layer needs qwen_wide");
                qwen_hc_mix(&mut g, &hcl.attn, wide, hn, None);
                hn
            } else if let Some(hcl) = &lw.hc {
                let collapse = if c.deepseek41.is_some() {
                    if l == 0 {
                        None
                    } else {
                        g.push(Op::Copy {
                            src: hc_pre,
                            src_off: 0,
                            dst: hc_lag,
                            dst_off: 0,
                            n: (batch * c.hc_mult) as u32,
                        });
                        Some(hc_lag)
                    }
                } else {
                    Some(hc_pre)
                };
                hc_wrap_pre(&mut g, &hcl.attn, hcr[0], hn, collapse);
                if c.deepseek41.is_some() && l == 0 {
                    // Initial pre is one-hot, selecting stream 0, including any prior lookup injection.
                    g.push(Op::CopyStrided {
                        src: hcr[0],
                        src_off: 0,
                        src_stride: hcw as u32,
                        dst: hn,
                        dst_off: 0,
                        dst_stride: ne as u32,
                        rows: batch as u32,
                        n: ne as u32,
                    });
                }
                hn
            } else {
                hidden
            };
            if lw.qwen_hc.is_none() {
                g.push(Op::RmsNorm {
                    x: attn_in,
                    weight: lw.attn_norm,
                    dst: hn,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps,
                });
            }
            // gemma4 E2B KV-layer sharing: shared layers compute Q only and attend to an earlier
            // layer's cache. `own_kv`/`kv_src` are `true`/`l` for every layer of a non-sharing model.
            let own_kv = c.has_own_kv(l);
            let kv_src = c.kv_src_layer(l);
            if let MixerW::DeltaNet(dw) = &lw.mixer {
                // gated-DeltaNet linear attention (see docs/qwen35.md) — no KV cache; the
                // recurrent state lives in `k_cache[l]`/`v_cache[l]` (repurposed as
                // conv_state/s_state, see the matching alloc in `generate_dense_backend`).
                g.push(Op::Linear {
                    x: hn,
                    weight: dw.qkv,
                    dst: dn_qkvbuf,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: q35_cc as u32,
                    w_off: 0,
                });
                g.push(Op::Linear {
                    x: hn,
                    weight: dw.gate,
                    dst: dn_zbuf,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: q35_di as u32,
                    w_off: 0,
                });
                g.push(Op::Conv1dSilu {
                    x: dn_qkvbuf,
                    weight: dw.conv1d,
                    state: k_cache[l],
                    state_trace: mtp_k_trace[l],
                    dst: dn_convout,
                    rows: batch as u32,
                    channels: q35_cc as u32,
                    kernel: c.ssm_d_conv as u32,
                });
                // Strided DeltaNet: on Vulkan single-token decode, q/k/v read directly from
                // conv_out, skipping 3 CopyStrided dispatches per layer.  Keep the backend gate
                // here: CPU/Metal do not lower the Vulkan-only interleaved kernel and must retain
                // their packed q/k/v buffers even though the shared config default is enabled.
                let delta_strided =
                    batch == 1 && be.name() == "vulkan" && ec.kernels.vulkan.delta_strided;
                if !delta_strided {
                    g.push(Op::CopyStrided {
                        src: dn_convout,
                        src_off: 0,
                        src_stride: q35_cc as u32,
                        dst: dn_qbuf,
                        dst_off: 0,
                        dst_stride: q35_keydim as u32,
                        rows: batch as u32,
                        n: q35_keydim as u32,
                    });
                    g.push(Op::CopyStrided {
                        src: dn_convout,
                        src_off: q35_keydim as u32,
                        src_stride: q35_cc as u32,
                        dst: dn_kbuf,
                        dst_off: 0,
                        dst_stride: q35_keydim as u32,
                        rows: batch as u32,
                        n: q35_keydim as u32,
                    });
                    g.push(Op::CopyStrided {
                        src: dn_convout,
                        src_off: (2 * q35_keydim) as u32,
                        src_stride: q35_cc as u32,
                        dst: dn_vbuf,
                        dst_off: 0,
                        dst_stride: (q35_nv * q35_vd) as u32,
                        rows: batch as u32,
                        n: (q35_nv * q35_vd) as u32,
                    });
                }
                if delta_ab_pair_for_batch(fuse_delta_ab, batch, g.desc(dw.beta).dtype) {
                    g.push(Op::LinearPair {
                        x: hn,
                        weight_a: dw.beta,
                        weight_b: dw.alpha,
                        dst_a: dn_bbuf,
                        dst_b: dn_abuf,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: q35_nv as u32,
                    });
                } else {
                    g.push(Op::Linear {
                        x: hn,
                        weight: dw.beta,
                        dst: dn_bbuf,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: q35_nv as u32,
                        w_off: 0,
                    });
                    g.push(Op::Linear {
                        x: hn,
                        weight: dw.alpha,
                        dst: dn_abuf,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: q35_nv as u32,
                        w_off: 0,
                    });
                }
                let (q_src, k_src, v_src) = if delta_strided {
                    (dn_convout, dn_convout, dn_convout)
                } else {
                    (dn_qbuf, dn_kbuf, dn_vbuf)
                };
                g.push(Op::DeltaNet {
                    q: q_src,
                    k: k_src,
                    v: v_src,
                    b: dn_bbuf,
                    a: dn_abuf,
                    a_coef: dw.ssm_a,
                    dt_bias: dw.dt_bias,
                    state: v_cache[l],
                    state_trace: mtp_v_trace[l],
                    dst: dn_out,
                    rows: batch as u32,
                    n_vhead: q35_nv as u32,
                    n_khead: q35_nk as u32,
                    head_k: q35_kd as u32,
                    head_v: q35_vd as u32,
                    eps: 1e-6,
                    src_stride: 0,
                });
                // Gated RMSNorm per v-head: qwen35 uses SiLU and qwen4exp uses Sigmoid. Fuse the
                // norm and gate into one dispatch when supported, removing the split form's
                // read-after-write hazard on `dn_out`.
                if fuse_gated_rmsnorm {
                    g.push(Op::GatedRmsNorm {
                        x: dn_out,
                        weight: dw.ssm_norm,
                        gate: dn_zbuf,
                        dst: dn_out,
                        rows: batch as u32,
                        n_head: q35_nv as u32,
                        head_dim: q35_vd as u32,
                        eps,
                        act: if c.qwen4exp {
                            Activation::Sigmoid
                        } else {
                            Activation::Silu
                        },
                    });
                } else {
                    g.push(Op::QkNorm {
                        x: dn_out,
                        weight: Some(dw.ssm_norm),
                        dst: dn_out,
                        rows: batch as u32,
                        n_head: q35_nv as u32,
                        head_dim: q35_vd as u32,
                        eps,
                        x_stride: 0,
                    });
                    g.push(Op::GatedAct {
                        gate: dn_zbuf,
                        up: dn_out,
                        dst: dn_out,
                        rows: batch as u32,
                        nff: (q35_nv * q35_vd) as u32,
                        act: if c.qwen4exp {
                            Activation::Sigmoid
                        } else {
                            Activation::Silu
                        },
                        up_off: 0,
                        up_stride: 0,
                        gate_stride: 0,
                        gate_block_width: 0,
                        swiglu_clamp: None,
                    });
                }
                g.push(Op::Linear {
                    x: dn_out,
                    weight: dw.out,
                    dst: sub,
                    m: batch as u32,
                    in_f: q35_di as u32,
                    out_f: ne as u32,
                    w_off: 0,
                });
                // DeltaNet's residual contribution is already in `sub` — skip the attention-only
                // code below (query/key/value projections, RoPE, Attention, o-proj) entirely.
            } else if let MixerW::Kda(kw) = &lw.mixer {
                let inner = c.n_head * c.kda_head_dim;
                let packed = 3 * inner;
                match kw.qkv {
                    KdaQkvW::Fused(weight) => g.push(Op::Linear {
                        x: hn,
                        weight,
                        dst: dn_qkvbuf,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: packed as u32,
                        w_off: 0,
                    }),
                    KdaQkvW::QkV { qk, v } => {
                        // Tiny Q4_K_M keeps Q/K and V in their native Q4_K/Q6_K formats. Reuse
                        // `dn_convout` and `kda_forget` as temporary projection buffers; both are
                        // overwritten only after these two copies have packed the convolution input.
                        g.push(Op::Linear {
                            x: hn,
                            weight: qk,
                            dst: dn_convout,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: (2 * inner) as u32,
                            w_off: 0,
                        });
                        g.push(Op::Linear {
                            x: hn,
                            weight: v,
                            dst: kda_forget,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: inner as u32,
                            w_off: 0,
                        });
                        g.push(Op::CopyStrided {
                            src: dn_convout,
                            src_off: 0,
                            src_stride: (2 * inner) as u32,
                            dst: dn_qkvbuf,
                            dst_off: 0,
                            dst_stride: packed as u32,
                            rows: batch as u32,
                            n: (2 * inner) as u32,
                        });
                        g.push(Op::CopyStrided {
                            src: kda_forget,
                            src_off: 0,
                            src_stride: inner as u32,
                            dst: dn_qkvbuf,
                            dst_off: (2 * inner) as u32,
                            dst_stride: packed as u32,
                            rows: batch as u32,
                            n: inner as u32,
                        });
                    }
                }
                g.push(Op::Conv1dSilu {
                    x: dn_qkvbuf,
                    weight: kw.conv,
                    state: k_cache[l],
                    state_trace: None,
                    dst: dn_convout,
                    rows: batch as u32,
                    channels: packed as u32,
                    kernel: c.ssm_d_conv as u32,
                });
                g.push(Op::Linear {
                    x: hn,
                    weight: kw.forget,
                    dst: kda_forget,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: inner as u32,
                    w_off: 0,
                });
                g.push(Op::Linear {
                    x: hn,
                    weight: kw.beta,
                    dst: dn_bbuf,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: c.n_head as u32,
                    w_off: 0,
                });
                g.push(Op::Kda {
                    qkv: dn_convout,
                    forget: kda_forget,
                    beta: dn_bbuf,
                    a: kw.a,
                    dt_bias: kw.dt_bias,
                    state: v_cache[l],
                    dst: dn_out,
                    rows: batch as u32,
                    n_head: c.n_head as u32,
                    head_dim: c.kda_head_dim as u32,
                    eps,
                    lower_bound: c.kda_gate_lower_bound,
                });
                g.push(Op::Linear {
                    x: hn,
                    weight: kw.gate,
                    dst: dn_zbuf,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: inner as u32,
                    w_off: 0,
                });
                g.push(Op::QkNorm {
                    x: dn_out,
                    weight: Some(kw.norm),
                    dst: dn_out,
                    rows: batch as u32,
                    n_head: c.n_head as u32,
                    head_dim: c.kda_head_dim as u32,
                    eps,
                    x_stride: 0,
                });
                g.push(Op::GatedAct {
                    gate: dn_zbuf,
                    up: dn_out,
                    dst: dn_out,
                    rows: batch as u32,
                    nff: inner as u32,
                    act: Activation::Sigmoid,
                    up_off: 0,
                    up_stride: 0,
                    gate_stride: 0,
                    gate_block_width: 0,
                    swiglu_clamp: None,
                });
                g.push(Op::Linear {
                    x: dn_out,
                    weight: kw.out,
                    dst: sub,
                    m: batch as u32,
                    in_f: inner as u32,
                    out_f: ne as u32,
                    w_off: 0,
                });
            } else if let MixerW::Dsv4(mw) = &lw.mixer {
                if c.deepseek41.is_some() {
                    super::deepseek41_graph::attention(
                        &mut g,
                        c,
                        l,
                        mw,
                        lw.dsv41.as_ref().expect("V4.1 layer weights"),
                        hn,
                        sub,
                        positions,
                        &k_cache,
                        &v_cache,
                        dsv41_pool_zeros.expect("V4.1 pool constants"),
                        yarn_ff,
                        batch,
                        start_pos,
                        max_ctx,
                        &mut dsv41_selections,
                        &mut dsv41_candidates,
                        &mut dsv41_attention_scratch,
                    );
                } else {
                    // DeepSeek V4 raw SWA plus optional ratio-4 CSA/indexer or ratio-128 HCA tier.
                    let hd4 = c.head_dim as u32; // MQA: one KV head of this width serves every q head
                    let rd = c.rope_dim as u32;
                    let qrow4 = (nh as u32) * hd4;
                    let qlr = c.q_lora_rank as u32;
                    let ogc = c.o_group_count as u32;
                    let olr = c.o_lora_rank as u32;
                    let hdg = qrow4 / ogc;
                    let ratio4 = c.layer_compress_ratio(l) as u32;
                    let layout4 = crate::seam::dsv4_layer_layout(c, l, max_ctx);
                    // Ratio-0 layers rope PLAIN: `deepseek4.cpp` passes `freq_scale = 1`,
                    // `ext_factor = 0` and both betas 0 there, so there is no YaRN ramp and no mscale
                    // — only the compressed tiers use `compress_rope_theta` with YaRN. That is also
                    // what makes the `backward` de-rope below an exact inverse of the forward rope
                    // (`Op::Rope::backward`'s doc: ggml's forward-then-back scales by mscale², and V4
                    // cancels mscale to 1 at every one of its rope call sites).
                    let theta4 = if ratio4 == 0 {
                        c.rope_theta
                    } else {
                        c.compress_rope_theta
                    };
                    let ff4 = (ratio4 != 0).then_some(yarn_ff).flatten();

                    // Q: wq_a → q_a_norm → wq_b, then a WEIGHTLESS per-head RMS norm (bare
                    // `ggml_rms_norm` after the reshape to [head_dim, n_head, n_tokens] — there is no
                    // `attn_q_norm` tensor in a V4 file, which is why `Op::QkNorm` takes `None`).
                    g.push(Op::Linear {
                        x: hn,
                        weight: mw.wq_a,
                        dst: d4_qa,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: qlr,
                        w_off: 0,
                    });
                    g.push(Op::RmsNorm {
                        x: d4_qa,
                        weight: mw.q_a_norm,
                        dst: d4_qa,
                        rows: batch as u32,
                        dim: qlr,
                        eps,
                    });
                    g.push(Op::Linear {
                        x: d4_qa,
                        weight: mw.wq_b,
                        dst: q,
                        m: batch as u32,
                        in_f: qlr,
                        out_f: qrow4,
                        w_off: 0,
                    });
                    g.push(Op::QkNorm {
                        x: q,
                        weight: None,
                        dst: q,
                        rows: batch as u32,
                        n_head: nh as u32,
                        head_dim: hd4,
                        eps,
                        x_stride: 0,
                    });
                    // Rope the head's TAIL. `Op::Rope` rotates `[0, rope_dim)` of each head and passes
                    // the rest through, so the roped slice is extracted, rotated and written back —
                    // the same dance the MLA arm does for `k_pe`, in ONE `CopyStrided` each way: with
                    // `rows = batch*n_head` and `src_stride = head_dim`, row `b*n_head+h` is exactly
                    // head `h` of token `b`, and `src_off = nope` lands on its rope tail. The packed
                    // `[batch, n_head, rope_dim]` result is then a plain `n_head`-head rope row.
                    let rope_tail = |g: &mut Graph,
                                     x: TensorId,
                                     pack: TensorId,
                                     heads: u32,
                                     head_dim: u32,
                                     rope_dim: u32,
                                     theta: f32,
                                     freq_factors: Option<TensorId>,
                                     back| {
                        let nope = head_dim - rope_dim;
                        g.push(Op::CopyStrided {
                            src: x,
                            src_off: nope,
                            src_stride: head_dim,
                            dst: pack,
                            dst_off: 0,
                            dst_stride: rope_dim,
                            rows: (batch as u32) * heads,
                            n: rope_dim,
                        });
                        g.push(Op::Rope {
                            x: pack,
                            positions,
                            dst: pack,
                            rows: batch as u32,
                            n_head: heads,
                            head_dim: rope_dim,
                            rope_dim,
                            theta,
                            freq_factors,
                            x_stride: 0,
                            // NORM (interleaved pairs) — `llama_model::rope_type` puts DEEPSEEK4 in
                            // the NORM group, and V4's indexer does NOT inherit V3.2's NEOX override
                            // (docs/deepseek.md § Stage 4, "Two corrections").
                            neox: false,
                            backward: back,
                        });
                        g.push(Op::CopyStrided {
                            src: pack,
                            src_off: 0,
                            src_stride: rope_dim,
                            dst: x,
                            dst_off: nope,
                            dst_stride: head_dim,
                            rows: (batch as u32) * heads,
                            n: rope_dim,
                        });
                    };
                    if rd > 0 {
                        rope_tail(&mut g, q, d4_rq, nh as u32, hd4, rd, theta4, ff4, false);
                    }

                    // KV: ONE head for the whole layer (`attn_kv` is `[n_embd, head_dim]`), RMS-normed
                    // over the full row, then roped on the same tail. Written to BOTH cache sides —
                    // V4's attention is `build_attn_mha(q, k_all, k_all, …)`, so V IS K; see
                    // `crate::seam::kv_row_elems` for why they are two buffers here rather than one.
                    g.push(Op::Linear {
                        x: hn,
                        weight: mw.wkv,
                        dst: d4_kv,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: hd4,
                        w_off: 0,
                    });
                    g.push(Op::RmsNorm {
                        x: d4_kv,
                        weight: mw.wkv_norm,
                        dst: d4_kv,
                        rows: batch as u32,
                        dim: hd4,
                        eps,
                    });
                    if rd > 0 {
                        rope_tail(&mut g, d4_kv, d4_rkv, 1, hd4, rd, theta4, ff4, false);
                    }
                    debug_assert_eq!(batch, 1, "DeepSeek V4 currently builds scalar forwards");
                    g.push(Op::Dsv4CacheWrite {
                        src: d4_kv,
                        cache: k_cache[l],
                        rows: 1,
                        row: (start_pos % layout4.raw_rows) as u32,
                        cache_off: 0,
                        format: Dsv4CacheFormat::Fp8Kv,
                    });

                    let mut compressed_indices = None;
                    let mut compressed_selected = 0usize;
                    if ratio4 != 0 {
                        let cw = lw
                            .dsv4_compressed
                            .as_ref()
                            .expect("compressed V4 layer without compressor weights");
                        let overlap = ratio4 == 4;
                        let comp_width = if overlap { 2 * hd4 } else { hd4 };
                        g.push(Op::Linear {
                            x: hn,
                            weight: cw.attention.wkv,
                            dst: d4_comp_values,
                            m: 1,
                            in_f: ne as u32,
                            out_f: comp_width,
                            w_off: 0,
                        });
                        g.push(Op::Linear {
                            x: hn,
                            weight: cw.attention.wgate,
                            dst: d4_comp_scores,
                            m: 1,
                            in_f: ne as u32,
                            out_f: comp_width,
                            w_off: 0,
                        });
                        g.push(Op::Dsv4Compress {
                            rows: 1,
                            positions: None,
                            values: d4_comp_values,
                            scores: d4_comp_scores,
                            ape: cw.attention.ape,
                            norm: cw.attention.norm,
                            freq_factors: yarn_ff,
                            state: v_cache[l],
                            dst: d4_comp,
                            state_values_off: layout4.state_values_off as u32,
                            state_scores_off: layout4.state_scores_off as u32,
                            pos: start_pos as u32,
                            ratio: ratio4,
                            dim: hd4,
                            rope_dim: rd,
                            theta: c.compress_rope_theta,
                            eps,
                            overlap,
                        });
                        if (start_pos + 1).is_multiple_of(ratio4 as usize) {
                            g.push(Op::Dsv4CacheWrite {
                                src: d4_comp,
                                cache: v_cache[l],
                                rows: 1,
                                row: (start_pos / ratio4 as usize) as u32,
                                cache_off: layout4.comp_off as u32,
                                format: Dsv4CacheFormat::Fp8Kv,
                            });
                        }

                        let visible = (start_pos + 1) / ratio4 as usize;
                        if ratio4 == 4 {
                            let iw = cw
                                .indexer
                                .as_ref()
                                .expect("ratio-4 V4 layer without indexer weights");
                            let ix_hd = c.indexer_head_size as u32;
                            let ix_width = 2 * ix_hd;
                            g.push(Op::Linear {
                                x: hn,
                                weight: iw.compressor.wkv,
                                dst: d4_lid_values,
                                m: 1,
                                in_f: ne as u32,
                                out_f: ix_width,
                                w_off: 0,
                            });
                            g.push(Op::Linear {
                                x: hn,
                                weight: iw.compressor.wgate,
                                dst: d4_lid_scores,
                                m: 1,
                                in_f: ne as u32,
                                out_f: ix_width,
                                w_off: 0,
                            });
                            g.push(Op::Dsv4Compress {
                                rows: 1,
                                positions: None,
                                values: d4_lid_values,
                                scores: d4_lid_scores,
                                ape: iw.compressor.ape,
                                norm: iw.compressor.norm,
                                freq_factors: yarn_ff,
                                state: v_cache[l],
                                dst: d4_lid,
                                state_values_off: layout4.lid_state_values_off as u32,
                                state_scores_off: layout4.lid_state_scores_off as u32,
                                pos: start_pos as u32,
                                ratio: ratio4,
                                dim: ix_hd,
                                rope_dim: rd,
                                theta: c.compress_rope_theta,
                                eps,
                                overlap: true,
                            });
                            if (start_pos + 1).is_multiple_of(ratio4 as usize) {
                                g.push(Op::Dsv4CacheWrite {
                                    src: d4_lid,
                                    cache: v_cache[l],
                                    rows: 1,
                                    row: (start_pos / ratio4 as usize) as u32,
                                    cache_off: layout4.lid_off as u32,
                                    format: Dsv4CacheFormat::Mxfp4,
                                });
                            }
                            compressed_selected = visible.min(c.indexer_top_k);
                            if visible > c.indexer_top_k {
                                g.push(Op::Linear {
                                    x: d4_qa,
                                    weight: iw.q_b,
                                    dst: d4_ix_q,
                                    m: 1,
                                    in_f: qlr,
                                    out_f: (c.indexer_n_head * c.indexer_head_size) as u32,
                                    w_off: 0,
                                });
                                if rd > 0 {
                                    rope_tail(
                                        &mut g,
                                        d4_ix_q,
                                        d4_rq,
                                        c.indexer_n_head as u32,
                                        ix_hd,
                                        rd,
                                        c.compress_rope_theta,
                                        yarn_ff,
                                        false,
                                    );
                                }
                                g.push(Op::Dsv4CacheWrite {
                                    src: d4_ix_q,
                                    cache: d4_ix_q4,
                                    rows: c.indexer_n_head as u32,
                                    row: 0,
                                    cache_off: 0,
                                    format: Dsv4CacheFormat::Mxfp4,
                                });
                                g.push(Op::Linear {
                                    x: hn,
                                    weight: iw.proj,
                                    dst: d4_ix_w,
                                    m: 1,
                                    in_f: ne as u32,
                                    out_f: c.indexer_n_head as u32,
                                    w_off: 0,
                                });
                                g.push(Op::Dsv4Indexer {
                                    q: d4_ix_q4,
                                    k_cache: v_cache[l],
                                    weights: d4_ix_w,
                                    dst: d4_ix_topk,
                                    cache_off: layout4.lid_off as u32,
                                    kv_len: visible as u32,
                                    n_head: c.indexer_n_head as u32,
                                    head_dim: ix_hd,
                                    top_k: compressed_selected as u32,
                                    scale: 1.0
                                        / ((c.indexer_n_head * c.indexer_head_size) as f32).sqrt(),
                                });
                                compressed_indices = Some(d4_ix_topk);
                            }
                        } else {
                            compressed_selected = visible;
                        }
                    }

                    let raw_live = (start_pos + 1).min(layout4.raw_rows);
                    let gathered = raw_live + compressed_selected;
                    g.push(Op::Dsv4Gather {
                        raw_cache: k_cache[l],
                        comp_cache: v_cache[l],
                        indices: compressed_indices,
                        dst: d4_gather,
                        comp_off: layout4.comp_off as u32,
                        pos: start_pos as u32,
                        visible: ((start_pos + 1) / (ratio4 as usize).max(1)) as u32,
                        selected: compressed_selected as u32,
                        head_dim: hd4,
                        raw_window: layout4.raw_rows as u32,
                    });
                    // The attention kernels read an **f16** q (`q16`), so the normed+roped f32 query is
                    // cast into it exactly as llama4's NoPE layer casts its unroped one — `Op::Copy`,
                    // whose lowering does the f32→f16 conversion. The rope itself has to stay on the
                    // f32 buffer: Vulkan's `backward` rope build is f32-out only, and the de-rope reads
                    // the ATTENTION OUTPUT, not this.
                    g.push(Op::Copy {
                        src: q,
                        src_off: 0,
                        dst: q16,
                        dst_off: 0,
                        n: (batch as u32) * qrow4,
                    });
                    g.push(Op::Attention {
                        q: q16,
                        k_cache: d4_gather,
                        v_cache: d4_gather,
                        dst: attn,
                        rows: batch as u32,
                        kv_len: gathered as u32,
                        n_head: nh as u32,
                        n_kv: 1,
                        head_dim: hd4,
                        // Plain 1/√head_dim at all three of V4's attention call sites — none of
                        // stage 2's mscale² games.
                        scale: 1.0 / (c.head_dim as f32).sqrt(),
                        mask: AttnMask::Causal,
                        pos: gathered.saturating_sub(1) as u32,
                        sinks: Some(mw.sinks),
                    });
                    // DE-ROPE the attention output's rope slice, per head, by the QUERY position —
                    // `ggml_rope_ext_back` at the same theta and layout as the forward q rope. Nothing
                    // else in the DeepSeek family rotates backwards.
                    if rd > 0 {
                        rope_tail(&mut g, attn, d4_rq, nh as u32, hd4, rd, theta4, ff4, true);
                    }
                    // Grouped low-rank output projection. `wo_a` read as `{hd_g, o_lora_rank,
                    // o_group_count}`: group `g` takes input columns `[g*hd_g, (g+1)*hd_g)` of the
                    // concatenated heads against weight rows `[g*o_lora_rank, (g+1)*o_lora_rank)`
                    // (`w_off`, which is row-aligned because it is a whole multiple of `hd_g == in_f`)
                    // and lands in output columns `[g*o_lora_rank, …)`. Then one `wo_b` back to n_embd.
                    for grp in 0..ogc {
                        g.push(Op::CopyStrided {
                            src: attn,
                            src_off: grp * hdg,
                            src_stride: qrow4,
                            dst: d4_xg,
                            dst_off: 0,
                            dst_stride: hdg,
                            rows: batch as u32,
                            n: hdg,
                        });
                        g.push(Op::Linear {
                            x: d4_xg,
                            weight: mw.wo_a,
                            dst: d4_og,
                            m: batch as u32,
                            in_f: hdg,
                            out_f: olr,
                            w_off: grp * olr * hdg,
                        });
                        g.push(Op::CopyStrided {
                            src: d4_og,
                            src_off: 0,
                            src_stride: olr,
                            dst: d4_oa,
                            dst_off: grp * olr,
                            dst_stride: ogc * olr,
                            rows: batch as u32,
                            n: olr,
                        });
                    }
                    g.push(Op::Linear {
                        x: d4_oa,
                        weight: mw.wo_b,
                        dst: sub,
                        m: batch as u32,
                        in_f: ogc * olr,
                        out_f: ne as u32,
                        w_off: 0,
                    });
                    // `sub` is the attention sublayer's output; the hyper-connection POST below closes
                    // the wrap in place of the usual residual add.
                }
            } else if let MixerW::Mla(mw) = &lw.mixer {
                // DeepSeek V2+ MLA — absorbed form. Scratch tensors declared above.
                let mla_q = mla_q.expect("deepseek2 model without mla_q scratch");
                let mla_k16 = mla_k16.expect("deepseek2 model without mla_k16 scratch");
                let kv_cmpr = mla_kv_cmpr.expect("deepseek2 model without mla_kv_cmpr scratch");
                let kv_rope = mla_rope.expect("deepseek2 model without mla_rope scratch");
                let key_len = (c.kv_lora_rank + c.qk_rope_dim) as u32;
                let qk_nope = c.head_k_mla as u32;
                let qk_rope = c.qk_rope_dim as u32;
                let q_head_dim = qk_nope + qk_rope;
                let qrow = (c.n_head as u32) * q_head_dim;
                let kv_lora = c.kv_lora_rank as u32;
                let v_hd = c.v_head_dim as u32;

                // Q: wq_a (opt) → RMSNorm → wq_b (or wq for lite).
                if let (Some(wq_a), Some(qan)) = (mw.wq_a, mw.q_a_norm) {
                    g.push(Op::Linear {
                        x: hn,
                        weight: wq_a,
                        dst: attn,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: c.q_lora_rank as u32,
                        w_off: 0,
                    });
                    g.push(Op::RmsNorm {
                        x: attn,
                        weight: qan,
                        dst: attn,
                        rows: batch as u32,
                        dim: c.q_lora_rank as u32,
                        eps,
                    });
                    g.push(Op::Linear {
                        x: attn,
                        weight: mw.wq_b,
                        dst: mla_q,
                        m: batch as u32,
                        in_f: c.q_lora_rank as u32,
                        out_f: qrow,
                        w_off: 0,
                    });
                } else {
                    g.push(Op::Linear {
                        x: hn,
                        weight: mw.wq_b,
                        dst: mla_q,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: qrow,
                        w_off: 0,
                    });
                }

                // ── deepseek32's lightning indexer ────────────────────────────────────────
                // Runs on EVERY layer, between q_a_norm and the MLA attention, and decides which
                // keys that layer's attention may see. `deepseek32.cpp`'s `// lightning indexer`
                // block, in its order: queries off the same normed low-rank `qr` that `wq_b`
                // consumes (`attn`, which `Op::Mla` only overwrites later), keys and per-head
                // weights off the attn-normed input (`hn` — llama.cpp's `cur`).
                //
                // `key_mask` is `None` for deepseek2, which attends every causally-eligible key.
                // The emit reads `mw.indexer`, NOT `c.deepseek32`: a V3.2 model whose indexer
                // weights were not captured therefore takes the `else` below and FAILS loudly,
                // instead of quietly running the deepseek2 graph over every key.
                let key_mask = match &mw.indexer {
                    None => {
                        assert!(
                            !c.deepseek32,
                            "deepseek32 model reached the MLA emit with no lightning-indexer \
                             weights captured — running the deepseek2 graph here would attend \
                             every key instead of the indexer's top-k. See docs/deepseek.md § \
                             Stage 3."
                        );
                        None
                    }
                    Some(ix) => {
                        let ix_q = ix_q.expect("deepseek32 model without ix_q scratch");
                        let ix_k = ix_k.expect("deepseek32 model without ix_k scratch");
                        let ix_w = ix_w.expect("deepseek32 model without ix_w scratch");
                        let ix_topk = ix_topk.expect("deepseek32 model without ix_topk scratch");
                        let ix_mask = ix_mask.expect("deepseek32 model without ix_mask scratch");
                        let ix_nh = c.indexer_n_head as u32;
                        let ix_hd = c.indexer_head_size as u32;
                        let kv_len = (start_pos + batch) as u32;
                        // The indexer head is `[rope | nope]` — rope FIRST, the OPPOSITE of the
                        // MLA head's `[nope | rope]`. That is why both ropes below are a plain
                        // `Op::Rope` over the head's leading `qk_rope` dims with no offset and no
                        // split: the op rotates `[0, rope_dim)` of each `head_dim`-wide head and
                        // passes the tail through. llama.cpp writes the nope view's offset as
                        // `row_size(nope)` where the layout means `row_size(rope)`; the two
                        // coincide only because V3.2 has nope == rope == 64. This port takes the
                        // layout ("rope occupies the head's first `n_rot` dims") and so does not
                        // depend on that coincidence — `synthetic_deepseek32_indexer_head_is_rope_
                        // then_nope` runs it at nope != rope, where the two readings differ.
                        assert!(
                            c.indexer_head_size > c.qk_rope_dim,
                            "deepseek32 indexer head_size {} must exceed the rope width {} — the \
                             head is [rope | nope] and there has to be a nope part",
                            c.indexer_head_size,
                            c.qk_rope_dim
                        );
                        // indexer_k = LayerNorm(indexer_attn_k · x), rope'd, then cached. ONE key
                        // row per token, shared by every indexer query head (MQA).
                        g.push(Op::Linear {
                            x: hn,
                            weight: ix.attn_k,
                            dst: ix_k,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: ix_hd,
                            w_off: 0,
                        });
                        // A real mean-centred LayerNorm WITH bias (`Op::LayerNorm`), on its own
                        // hardcoded 1e-6 epsilon — not the GGUF's RMS epsilon. The only non-RMS
                        // norm in the DeepSeek family.
                        g.push(Op::LayerNorm {
                            x: ix_k,
                            weight: ix.k_norm,
                            bias: ix.k_norm_b,
                            dst: ix_k,
                            rows: batch as u32,
                            dim: ix_hd,
                            eps: c.norm_eps,
                        });
                        // NEOX, hardcoded in `deepseek32.cpp` (`LLAMA_ROPE_TYPE_NEOX`), while the
                        // MLA q_pe/k_pe rope a few lines below stays NORM. Same width, same
                        // frequencies, same YaRN divisors — different element pairing.
                        g.push(Op::Rope {
                            x: ix_k,
                            positions,
                            dst: ix_k,
                            rows: batch as u32,
                            n_head: 1,
                            head_dim: ix_hd,
                            rope_dim: qk_rope,
                            theta,
                            freq_factors: yarn_ff,
                            x_stride: 0,
                            neox: true,
                            backward: false,
                        });
                        // The indexer's own KV cache — a SECOND per-token cache alongside the
                        // 576-wide MLA one, carried on the V side this arch leaves unused (see
                        // `crate::seam::kv_row_elems`). Written before the scoring reads it.
                        g.push(Op::WriteKv {
                            src: ix_k,
                            cache: v_cache[l],
                            rows: batch as u32,
                            row_stride: ix_hd,
                            pos: start_pos as u32,
                        });
                        // indexer_q = indexer_attn_q_b · qr, same `[rope | nope]` head, same NEOX
                        // rope. Not cached — queries never are.
                        g.push(Op::Linear {
                            x: attn,
                            weight: ix.attn_q_b,
                            dst: ix_q,
                            m: batch as u32,
                            in_f: c.q_lora_rank as u32,
                            out_f: ix_nh * ix_hd,
                            w_off: 0,
                        });
                        g.push(Op::Rope {
                            x: ix_q,
                            positions,
                            dst: ix_q,
                            rows: batch as u32,
                            n_head: ix_nh,
                            head_dim: ix_hd,
                            rope_dim: qk_rope,
                            theta,
                            freq_factors: yarn_ff,
                            x_stride: 0,
                            neox: true,
                            backward: false,
                        });
                        // Per-head weights `w[t, h]`, UNSCALED — `Op::LightningIndexer` applies
                        // the `1/sqrt(head_dim * n_head)` normaliser to the WEIGHT, which is where
                        // llama.cpp folds it too ("pre-scale weights to avoid scaling operations
                        // on huge indexer_score tensor").
                        g.push(Op::Linear {
                            x: hn,
                            weight: ix.proj,
                            dst: ix_w,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: ix_nh,
                            w_off: 0,
                        });
                        g.push(Op::LightningIndexer {
                            q: ix_q,
                            k_cache: v_cache[l],
                            weights: ix_w,
                            dst: ix_topk,
                            rows: batch as u32,
                            kv_len,
                            n_head: ix_nh,
                            head_dim: ix_hd,
                            top_k: ix_top_k as u32,
                            scale: 1.0 / ((ix_hd * ix_nh) as f32).sqrt(),
                            pos: start_pos as u32,
                        });
                        // Expand the indices into the additive `-inf`-outside-top-k score mask the
                        // MLA kernels add. llama.cpp materialises the same mask and runs DENSE
                        // attention over the full n_kv — the FLOP saving is not taken, only the
                        // numerics are faithful (docs/deepseek.md § "How top-k feeds attention").
                        g.push(Op::TopkMask {
                            idx: ix_topk,
                            dst: ix_mask,
                            rows: batch as u32,
                            kv_len,
                            top_k: ix_top_k as u32,
                        });
                        Some(ix_mask)
                    }
                };

                // KV: wkv_a_mqa → mla_k16 (f32). Split into kv_cmpr and k_pe, norm+rope, reassemble.
                g.push(Op::Linear {
                    x: hn,
                    weight: mw.wkv_a_mqa,
                    dst: mla_k16,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: key_len,
                    w_off: 0,
                });
                // Extract kv_cmpr (first kv_lora columns), norm it.
                g.push(Op::CopyStrided {
                    src: mla_k16,
                    src_off: 0,
                    src_stride: key_len,
                    dst: kv_cmpr,
                    dst_off: 0,
                    dst_stride: kv_lora,
                    rows: batch as u32,
                    n: kv_lora,
                });
                g.push(Op::RmsNorm {
                    x: kv_cmpr,
                    weight: mw.kv_a_norm,
                    dst: kv_cmpr,
                    rows: batch as u32,
                    dim: kv_lora,
                    eps,
                });
                // Copy normed kv_cmpr back.
                g.push(Op::CopyStrided {
                    src: kv_cmpr,
                    src_off: 0,
                    src_stride: kv_lora,
                    dst: mla_k16,
                    dst_off: 0,
                    dst_stride: key_len,
                    rows: batch as u32,
                    n: kv_lora,
                });
                // Extract k_pe (last qk_rope columns), rope it.
                g.push(Op::CopyStrided {
                    src: mla_k16,
                    src_off: kv_lora,
                    src_stride: key_len,
                    dst: kv_rope,
                    dst_off: 0,
                    dst_stride: qk_rope,
                    rows: batch as u32,
                    n: qk_rope,
                });
                g.push(Op::Rope {
                    x: kv_rope,
                    positions,
                    dst: kv_rope,
                    rows: batch as u32,
                    n_head: 1,
                    head_dim: qk_rope,
                    rope_dim: qk_rope,
                    theta,
                    freq_factors: yarn_ff,
                    x_stride: 0,
                    // NORM (interleaved pairs) — DeepSeek's main rope, and NOT the NEOX one the
                    // indexer above hardcodes. All five DeepSeek arches report
                    // `LLAMA_ROPE_TYPE_NORM` from `llama_model_rope_type`.
                    neox: false,
                    backward: false,
                });
                // Copy roped k_pe back.
                g.push(Op::CopyStrided {
                    src: kv_rope,
                    src_off: 0,
                    src_stride: qk_rope,
                    dst: mla_k16,
                    dst_off: kv_lora,
                    dst_stride: key_len,
                    rows: batch as u32,
                    n: qk_rope,
                });
                // WriteKv.
                g.push(Op::WriteKv {
                    src: mla_k16,
                    cache: k_cache[l],
                    rows: batch as u32,
                    row_stride: key_len,
                    pos: start_pos as u32,
                });

                // MLA attention (the kernel handles q_pe rope internally).
                // YaRN mscale² adjustment (llama.cpp `src/models/deepseek2.cpp`, applied as a
                // CONSTANT whenever yarn scaling is on — not gated on context length): the
                // interpolated frequencies soften the attention, so the score is boosted by
                // `mscale²` where `mscale = attn_factor_org * (1 + 0.1*log_mul*ln(1/freq_scale))`
                // and `attn_factor_org = yarn_attn_factor * (1 + 0.1*ln(1/freq_scale))` with
                // `yarn_attn_factor = 1/(1 + 0.1*ln(1/freq_scale))` when log_mul != 0 (so
                // attn_factor_org = 1.0 for the GGUF's log_mul = 0.707). The rope vector mscale
                // is folded in here (both q_pe and k_pe get the same vector scale → a score-level
                // square); the kernels only need the frequency divisors. The GGUF's
                // `rope.scaling.attn_factor` multiplies `attn_factor` BEFORE `attn_factor_org` is
                // recovered from it, matching llama-context.cpp's
                // `cparams.yarn_attn_factor *= hparams.rope_attn_factor`. Plain (non-yarn) MLA has
                // `freq_scale = 1`, so the same expression collapses to `attn_factor²/sqrt(...)`.
                let mla_scale = if c.rope_scaling_yarn {
                    // fs_inv = ln(1/freq_scale) = ln(factor) — NOT ln(1/factor) (that is the
                    // negative; the GGUF's factor=40 gives +ln 40 = +3.6889).
                    let fs_inv = c.rope_scaling_factor.ln();
                    let yarn_attn_factor = if c.rope_yarn_log_mul != 0.0 {
                        1.0 / (1.0 + 0.1 * fs_inv)
                    } else {
                        1.0
                    };
                    let attn_factor = yarn_attn_factor * c.rope_attn_factor;
                    let attn_factor_org = attn_factor * (1.0 + 0.1 * fs_inv);
                    let mscale = attn_factor_org * (1.0 + 0.1 * c.rope_yarn_log_mul * fs_inv);
                    mscale * mscale / ((qk_nope + qk_rope) as f32).sqrt()
                } else {
                    let mscale = c.rope_attn_factor;
                    mscale * mscale / ((qk_nope + qk_rope) as f32).sqrt()
                };
                g.push(Op::Mla {
                    q: mla_q,
                    k_cache: k_cache[l],
                    wk_b: mw.wk_b,
                    wv_b: mw.wv_b,
                    dst: attn,
                    rows: batch as u32,
                    kv_len: (start_pos + batch) as u32,
                    n_head: c.n_head as u32,
                    q_head_dim,
                    kv_lora_rank: kv_lora,
                    qk_nope_dim: qk_nope,
                    qk_rope_dim: qk_rope,
                    v_head_dim: v_hd,
                    scale: mla_scale,
                    mask,
                    pos: start_pos as u32,
                    theta,
                    freq_factors: yarn_ff,
                    key_bias: key_mask,
                });
                if let Some(gate_w) = mw.gate {
                    g.push(Op::Linear {
                        x: hn,
                        weight: gate_w,
                        dst: mla_gate,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: c.n_head as u32,
                        w_off: 0,
                    });
                    g.push(Op::HeadwiseSigmoidMul {
                        x: attn,
                        gate: mla_gate,
                        dst: attn,
                        rows: batch as u32,
                        n_head: c.n_head as u32,
                        head_dim: v_hd,
                    });
                }
                // wo projection into `sub`. The residual add is NOT emitted here: every mixer arm
                // leaves its sublayer output in `sub` and the shared tail below closes the wrap
                // (`hidden += sub`, or the hyper-connection POST for V4). Pushing one here too
                // added the attention output to the residual stream TWICE on every DeepSeek2
                // layer, which cost V2-Lite's next-token distribution 0.33 probability cosine
                // against llama.cpp at a ten-token prompt. Guarded by
                // `synthetic_deepseek2_attention_enters_the_residual_once`.
                g.push(Op::Linear {
                    x: attn,
                    weight: mw.wo,
                    dst: sub,
                    m: batch as u32,
                    in_f: (c.n_head as u32) * v_hd,
                    out_f: ne as u32,
                    w_off: 0,
                });
                // Skip the standard attention code below (q/k/v, RoPE, Attn, o-proj).
                // Continue to FFN.
            } else {
                let MixerW::Attn(aw) = &lw.mixer else {
                    unreachable!("qwen35 DeltaNet handled above")
                };
                if let Some(qkv) = qkvbuf.filter(|_| fuse_qkv) {
                    // Fused QKV (prefill): ONE wide GEMM over the concatenated weight — the separate
                    // q/k/v GEMMs are narrow-n and underfill the GPU — then split rows into q/k/v.
                    let stride = (qrow + 2 * kvrow) as u32;
                    g.push(Op::Linear {
                        x: hn,
                        weight: aw.wq,
                        dst: qkv,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: stride,
                        w_off: 0,
                    });
                    for (dst, off, n) in [
                        (q, 0u32, qrow as u32),
                        (k, qrow as u32, kvrow as u32),
                        (v, (qrow + kvrow) as u32, kvrow as u32),
                    ] {
                        g.push(Op::CopyStrided {
                            src: qkv,
                            src_off: off,
                            src_stride: stride,
                            dst,
                            dst_off: 0,
                            dst_stride: n,
                            rows: batch as u32,
                            n,
                        });
                    }
                } else if fuse_qkv {
                    // Fused QKV (decode): three offset GEMVs into the concatenated weight — the same
                    // dispatch count as the split form, no staging copies.
                    for (dst, off, n) in [
                        (q, 0usize, qrow),
                        (k, qrow * ne, kvrow),
                        (v, (qrow + kvrow) * ne, kvrow),
                    ] {
                        g.push(Op::Linear {
                            x: hn,
                            weight: aw.wq,
                            dst,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: n as u32,
                            w_off: off as u32,
                        });
                    }
                } else if c.attn_out_gate {
                    // qwen35 attention layers pack q + a SIGMOID output gate INTERLEAVED per head in
                    // `attn_q` (`[h0 q(hd) | h0 gate(hd) | h1 q | h1 gate | …]`, NOT two contiguous
                    // blocks — see docs/qwen35.md). Project into `qg` (width 2*qrow) then split each
                    // head's two halves into the packed `q` / `gate_a` scratch.
                    g.push(Op::Linear {
                        x: hn,
                        weight: aw.wq,
                        dst: qg,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: (qrow * 2) as u32,
                        w_off: 0,
                    });
                    // qwen35 attn_out_gate: QkNormRope reads q from qg with stride,
                    // GatedAct(sigmoid) reads gate from qg with stride.
                    // No CopyStrided needed — both ops consume qg directly.
                } else {
                    g.push(Op::Linear {
                        x: hn,
                        weight: aw.wq,
                        dst: q,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: qrow as u32,
                        w_off: 0,
                    });
                }
                // Qwen2 q-bias: `q += qb` after the projection (all three projection paths converge on
                // `q` here), before RoPE. `Wx + b`.
                if let Some(qb) = aw.qb {
                    g.push(Op::AddBias {
                        x: q,
                        bias: qb,
                        dst: q,
                        rows: batch as u32,
                        n: qrow as u32,
                    });
                }
                if own_kv {
                    if !fuse_qkv {
                        g.push(Op::Linear {
                            x: hn,
                            weight: aw.wk,
                            dst: k,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: kvrow as u32,
                            w_off: 0,
                        });
                        // V projection, or (gemma4 full layers) V = the raw K projection, copied BEFORE
                        // K is QK-normed + RoPE'd.
                        match aw.wv {
                            Some(wv) => g.push(Op::Linear {
                                x: hn,
                                weight: wv,
                                dst: v,
                                m: batch as u32,
                                in_f: ne as u32,
                                out_f: kvrow as u32,
                                w_off: 0,
                            }),
                            None => g.push(Op::Copy {
                                src: k,
                                src_off: 0,
                                dst: v,
                                dst_off: 0,
                                n: (batch * kvrow) as u32,
                            }),
                        }
                    }
                    // Qwen2 k/v-bias: `k += kb`, `v += vb` after the projections (here q/k/v are all
                    // materialized in every path — fused prefill/decode projected k/v above, the split
                    // form just did), BEFORE the K RoPE and the V-norm/WriteKv. Emitted before the K
                    // QkNormRope so that op stays adjacent to its WriteKv (see below).
                    if let Some(kb) = aw.kb {
                        g.push(Op::AddBias {
                            x: k,
                            bias: kb,
                            dst: k,
                            rows: batch as u32,
                            n: kvrow as u32,
                        });
                    }
                    if let Some(vb) = aw.vb {
                        g.push(Op::AddBias {
                            x: v,
                            bias: vb,
                            dst: v,
                            rows: batch as u32,
                            n: kvrow as u32,
                        });
                    }
                    // gemma4 weightless per-head RMSNorm on V (= x/rms) before caching. Emitted BEFORE
                    // the K QkNormRope so that op stays ADJACENT to its WriteKv — the Vulkan adapter's
                    // kv_write_peephole only fuses an immediately-following pair, and the record-once
                    // decode path REQUIRES the K write fused (a standalone f16 WriteKv has no dyn
                    // kernel). V only depends on the raw K projection, so the order is free.
                    if let Some(ones) = v_ones {
                        g.push(Op::QkNorm {
                            x: v,
                            weight: Some(ones),
                            dst: v,
                            rows: batch as u32,
                            n_head: nkv as u32,
                            head_dim: hd as u32,
                            eps,
                            x_stride: 0,
                        });
                    }
                    // K: fused QkNorm+RoPE (qwen3/gemma) → f16 `k16`, else RoPE alone (llama) in-place f32.
                    let k_write = match aw.k_norm {
                        Some(kn) => {
                            if let Some(pos4) = positions4 {
                                g.push(Op::QkNormMrope {
                                    x: k,
                                    weight: kn,
                                    positions4: pos4,
                                    dst: k16,
                                    rows: batch as u32,
                                    n_head: nkv as u32,
                                    head_dim: hd as u32,
                                    rope_dim: rope_dim as u32,
                                    theta,
                                    eps,
                                    sections: c.rope_sections,
                                    x_stride: 0,
                                });
                            } else {
                                g.push(Op::QkNormRope {
                                    x: k,
                                    weight: kn,
                                    positions,
                                    dst: k16,
                                    rows: batch as u32,
                                    n_head: nkv as u32,
                                    head_dim: hd as u32,
                                    rope_dim: rope_dim as u32,
                                    theta,
                                    eps,
                                    freq_factors: layer_ff,
                                    x_stride: 0,
                                });
                            }
                            k16
                        }
                        None if nope => {
                            // llama4 NoPE (global) layer: NO rope, NO L2-norm — the reference
                            // caches the RAW K projection. `Op::Copy` is a value-preserving cast
                            // here (CPU stores every buffer as f32 regardless of declared dtype,
                            // so this is a no-op there; Vulkan's WriteKv/attention kernels require
                            // the f16 scratch, and the adapter's `Op::Copy` lowering casts f32→f16
                            // instead of a raw byte copy when src/dst dtypes differ).
                            g.push(Op::Copy {
                                src: k,
                                src_off: 0,
                                dst: k16,
                                dst_off: 0,
                                n: (batch * nkv * hd) as u32,
                            });
                            k16
                        }
                        None => {
                            // llama (no k-norm): interleaved RoPE straight to the f16 scratch — the
                            // same fused shape as the qk-norm path, so the Vulkan peephole redirects
                            // the write into the KV cache and the decode replays via rope_f16_dyn.
                            g.push(Op::Rope {
                                x: k,
                                positions,
                                dst: k16,
                                rows: batch as u32,
                                n_head: nkv as u32,
                                head_dim: hd as u32,
                                rope_dim: rope_dim as u32,
                                theta,
                                freq_factors: layer_ff,
                                x_stride: 0,
                                // llama-family NORM (interleaved) rope. `Config::permute_qk_neox`
                                // is what makes this reproduce NEOX for a rotate-half GGUF.
                                neox: false,
                                backward: false,
                            });
                            // llama4 rope layer: weightless per-head L2-norm on the roped K.
                            if let Some(ones) = l2norm {
                                g.push(Op::QkNorm {
                                    x: k16,
                                    weight: Some(ones),
                                    dst: k16,
                                    rows: batch as u32,
                                    n_head: nkv as u32,
                                    head_dim: hd as u32,
                                    eps,
                                    x_stride: 0,
                                });
                            }
                            k16
                        }
                    };
                    g.push(Op::WriteKv {
                        src: k_write,
                        cache: k_cache[l],
                        rows: batch as u32,
                        row_stride: kvrow as u32,
                        pos: start_pos as u32,
                    });
                    g.push(Op::WriteKv {
                        src: v,
                        cache: v_cache[l],
                        rows: batch as u32,
                        row_stride: kvrow as u32,
                        pos: start_pos as u32,
                    });
                }
                // Q: fused QkNorm+RoPE (qwen3/gemma) → f16 `q16`, else RoPE alone (llama) in-place f32.
                let q_attn = match aw.q_norm {
                    Some(qn) => {
                        // Interleaved q+g buffer: skip CopyStrided, QkNormRope reads from qg with stride.
                        let (q_src, q_stride) = if c.attn_out_gate {
                            (qg, (nh * 2 * hd) as u32)
                        } else {
                            (q, 0)
                        };
                        if let Some(pos4) = positions4 {
                            g.push(Op::QkNormMrope {
                                x: q_src,
                                weight: qn,
                                positions4: pos4,
                                dst: q16,
                                rows: batch as u32,
                                n_head: nh as u32,
                                head_dim: hd as u32,
                                rope_dim: rope_dim as u32,
                                theta,
                                eps,
                                sections: c.rope_sections,
                                x_stride: q_stride,
                            });
                        } else {
                            g.push(Op::QkNormRope {
                                x: q_src,
                                weight: qn,
                                positions,
                                dst: q16,
                                rows: batch as u32,
                                n_head: nh as u32,
                                head_dim: hd as u32,
                                rope_dim: rope_dim as u32,
                                theta,
                                eps,
                                freq_factors: layer_ff,
                                x_stride: q_stride,
                            });
                        }
                        q16
                    }
                    None if nope => {
                        // llama4 NoPE (global) layer: Q is UNROPED — cast the raw f32 projection
                        // into q16 the same way K does above (`Op::Copy`, value-preserving; see
                        // its doc there). The reference multiplies Q by an attention-temperature
                        // scale here; that scale is EXACTLY 1.0 below the 8192-token chunk size,
                        // so it is a no-op in infr's CPU-testable regime — see the `llama4` arch
                        // note for the long-context follow-up.
                        g.push(Op::Copy {
                            src: q,
                            src_off: 0,
                            dst: q16,
                            dst_off: 0,
                            n: (batch * nh * hd) as u32,
                        });
                        q16
                    }
                    None => {
                        // llama: Q roped to the f16 scratch (the attention kernels read f16 q).
                        g.push(Op::Rope {
                            x: q,
                            positions,
                            dst: q16,
                            rows: batch as u32,
                            n_head: nh as u32,
                            head_dim: hd as u32,
                            rope_dim: rope_dim as u32,
                            theta,
                            freq_factors: layer_ff,
                            x_stride: 0,
                            neox: false,
                            backward: false,
                        });
                        // llama4 rope layer: weightless per-head L2-norm on the roped Q.
                        if let Some(ones) = l2norm {
                            g.push(Op::QkNorm {
                                x: q16,
                                weight: Some(ones),
                                dst: q16,
                                rows: batch as u32,
                                n_head: nh as u32,
                                head_dim: hd as u32,
                                eps,
                                x_stride: 0,
                            });
                        }
                        q16
                    }
                };
                let qsa_query = if let Some(qw) = aw.qsa {
                    let cache = qsa_k_cache[l]
                        .expect("a qwen4exp full-attention layer declares a QSA key cache");
                    let block_cache = qsa_block_cache[l]
                        .expect("a qwen4exp full-attention layer declares a QSA block cache");
                    if qw.fused_prepare {
                        let q_width = c.indexer_n_head * c.indexer_head_size;
                        g.push(Op::Linear {
                            x: hn,
                            weight: qw.q_proj,
                            dst: qsa_q,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: (q_width + c.indexer_head_size) as u32,
                            w_off: 0,
                        });
                        g.push(Op::QsaPrepare {
                            qk: qsa_q,
                            q_norm: qw.q_norm,
                            positions,
                            positions4,
                            k_cache: cache,
                            q_dst: qsa_q16,
                            rows: batch as u32,
                            n_head: c.indexer_n_head as u32,
                            head_dim: c.indexer_head_size as u32,
                            rope_dim: c.rope_dim as u32,
                            theta,
                            eps,
                            sections: c.rope_sections,
                            pos: start_pos as u32,
                        });
                    } else {
                        g.push(Op::Linear {
                            x: hn,
                            weight: qw.k_proj,
                            dst: qsa_raw_k,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: c.indexer_head_size as u32,
                            w_off: 0,
                        });
                        g.push(Op::WriteKv {
                            src: qsa_raw_k,
                            cache,
                            rows: batch as u32,
                            row_stride: c.indexer_head_size as u32,
                            pos: start_pos as u32,
                        });
                        g.push(Op::Linear {
                            x: hn,
                            weight: qw.q_proj,
                            dst: qsa_q,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: (c.indexer_n_head * c.indexer_head_size) as u32,
                            w_off: 0,
                        });
                        if let Some(pos4) = positions4 {
                            g.push(Op::QkNormMrope {
                                x: qsa_q,
                                weight: qw.q_norm,
                                positions4: pos4,
                                dst: qsa_q16,
                                rows: batch as u32,
                                n_head: c.indexer_n_head as u32,
                                head_dim: c.indexer_head_size as u32,
                                rope_dim: c.rope_dim as u32,
                                theta,
                                eps,
                                sections: c.rope_sections,
                                x_stride: 0,
                            });
                        } else {
                            g.push(Op::QkNormRope {
                                x: qsa_q,
                                weight: qw.q_norm,
                                positions,
                                dst: qsa_q16,
                                rows: batch as u32,
                                n_head: c.indexer_n_head as u32,
                                head_dim: c.indexer_head_size as u32,
                                rope_dim: c.rope_dim as u32,
                                theta,
                                eps,
                                freq_factors: layer_ff,
                                x_stride: 0,
                            });
                        }
                    }
                    Some((qsa_q16, cache, block_cache, qw.k_norm))
                } else {
                    None
                };
                let visible = max_visible;
                let qsa_threshold = c.indexer_top_k + qsa_ratio - 1;
                // A crossing batch stays whole: QsaIndexer emits chronological identity indices
                // for dense-prefix rows, then exact top-k indices once each row becomes sparse.
                let batched_qsa = batch > 1 && qsa_query.is_some() && visible > qsa_threshold;
                if batched_qsa {
                    let (ix_q, ix_k, ix_blocks, ix_norm) = qsa_query.expect("batched QSA query");
                    let selected = c.indexer_top_k / qsa_ratio;
                    g.push(Op::QsaIndexer {
                        q: ix_q,
                        k_cache: ix_k,
                        block_cache: ix_blocks,
                        k_norm: ix_norm,
                        positions4: mrope_history,
                        dst: qsa_indices,
                        rows: batch as u32,
                        kv_len: visible as u32,
                        compress_from: if min_start <= qsa_threshold {
                            0
                        } else {
                            (min_start / qsa_ratio) as u32
                        },
                        n_head: c.indexer_n_head as u32,
                        head_dim: c.indexer_head_size as u32,
                        top_blocks: selected as u32,
                        ratio: qsa_ratio as u32,
                        rope_dim: c.rope_dim as u32,
                        theta,
                        eps,
                        scale: 1.0 / (c.indexer_head_size as f32).sqrt(),
                        sections: c.rope_sections,
                    });
                    g.push(Op::QsaBatchAttention {
                        q: q_attn,
                        k_cache: k_cache[kv_src],
                        v_cache: v_cache[kv_src],
                        indices: qsa_indices,
                        dst: attn,
                        rows: batch as u32,
                        kv_len: visible as u32,
                        n_head: nh as u32,
                        n_kv: nkv as u32,
                        head_dim: hd as u32,
                        top_blocks: selected as u32,
                        ratio: qsa_ratio as u32,
                        scale,
                    });
                } else {
                    let (attn_k, attn_v, attn_len, attn_pos) =
                        if let Some((ix_q, ix_k, ix_blocks, ix_norm)) =
                            qsa_query.filter(|_| visible > qsa_threshold)
                        {
                            debug_assert_eq!(batch, 1);
                            let complete = visible / qsa_ratio;
                            let tail = visible % qsa_ratio;
                            let selected = (c.indexer_top_k / qsa_ratio).min(complete);
                            g.push(Op::QsaIndexer {
                                q: ix_q,
                                k_cache: ix_k,
                                block_cache: ix_blocks,
                                k_norm: ix_norm,
                                positions4: mrope_history,
                                dst: qsa_indices,
                                rows: 1,
                                kv_len: visible as u32,
                                compress_from: if start_pos <= qsa_threshold {
                                    0
                                } else {
                                    (start_pos / qsa_ratio) as u32
                                },
                                n_head: c.indexer_n_head as u32,
                                head_dim: c.indexer_head_size as u32,
                                top_blocks: selected as u32,
                                ratio: qsa_ratio as u32,
                                rope_dim: c.rope_dim as u32,
                                theta,
                                eps,
                                scale: 1.0 / (c.indexer_head_size as f32).sqrt(),
                                sections: c.rope_sections,
                            });
                            g.push(Op::QsaGather {
                                k_cache: k_cache[kv_src],
                                v_cache: v_cache[kv_src],
                                indices: qsa_indices,
                                k_dst: qsa_gather_k,
                                v_dst: qsa_gather_v,
                                selected_blocks: selected as u32,
                                complete_blocks: complete as u32,
                                tail: tail as u32,
                                ratio: qsa_ratio as u32,
                                row_elems: kvrow as u32,
                            });
                            let gathered = selected * qsa_ratio + tail;
                            (qsa_gather_k, qsa_gather_v, gathered, gathered - 1)
                        } else {
                            (k_cache[kv_src], v_cache[kv_src], visible, start_pos)
                        };
                    g.push(Op::Attention {
                        q: q_attn,
                        k_cache: attn_k,
                        v_cache: attn_v,
                        dst: attn,
                        rows: batch as u32,
                        kv_len: attn_len as u32,
                        n_head: nh as u32,
                        n_kv: nkv as u32,
                        head_dim: hd as u32,
                        scale,
                        mask,
                        pos: attn_pos as u32,
                        sinks: None,
                    });
                }
                // qwen35: per-head SIGMOID output gate applied to the attention output BEFORE the
                // o-projection (`gate_a` was split out of the interleaved `attn_q` projection above).
                if c.attn_out_gate {
                    g.push(Op::GatedAct {
                        gate: qg, // read gate directly from interleaved q+g buffer
                        up: attn,
                        dst: attn,
                        rows: batch as u32,
                        nff: qrow as u32,
                        act: Activation::Sigmoid,
                        up_off: 0,
                        up_stride: 0,
                        gate_stride: (nh * 2 * hd) as u32, // per-row stride in qg
                        gate_block_width: (2 * hd) as u32, // query+gate block per head
                        swiglu_clamp: None,
                    });
                }
                // bitnet SubLN: RMSNorm the concatenated-heads attention output (`attn`, width
                // `qrow` = n_head*head_dim = n_embd) BEFORE the o-projection — matches llama.cpp's
                // `build_bitnet` (`attn_sub_norm` applied to `cur` right before `build_lora_mm(wo)`).
                if let Some(asn) = lw.attn_sub_norm {
                    g.push(Op::RmsNorm {
                        x: attn,
                        weight: asn,
                        dst: attn,
                        rows: batch as u32,
                        dim: qrow as u32,
                        eps,
                    });
                }
                g.push(Op::Linear {
                    x: attn,
                    weight: aw.wo,
                    dst: sub,
                    m: batch as u32,
                    in_f: qrow as u32,
                    out_f: ne as u32,
                    w_off: 0,
                });
            } // else (MixerW::Attn) — matches the `if let MixerW::DeltaNet` above
              // gemma sandwich: post-attention norm on the sublayer output BEFORE the residual add.
            if let Some(pa) = lw.post_attn {
                g.push(Op::RmsNorm {
                    x: sub,
                    weight: pa,
                    dst: sub,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps,
                });
            }
            // DeepSeek V4: `x = x + f(x)` is replaced by the hyper-connection POST, which writes
            // the sublayer output back across ALL `hc_mult` streams while mixing them among
            // themselves. It cannot run in place — every output element reads every `src` stream of
            // `residual` — so the widened stream ping-pongs `hcr[0] -> hcr[1]` here and
            // `hcr[1] -> hcr[0]` at the FFN tail below, returning to `hcr[0]` at each layer
            // boundary. The FFN's own wrap then collapses the NEW stream into `hn`.
            if let Some(hcl) = &lw.qwen_hc {
                let wide = qwen_wide.expect("qwen4exp layer needs qwen_wide");
                qwen_hc_mix(
                    &mut g,
                    &hcl.ffn,
                    qwen_alt,
                    hn,
                    Some((wide, sub, qwen_inject)),
                );
            } else if let Some(hcl) = &lw.hc {
                g.push(Op::HyperConnectPost {
                    x: sub,
                    residual: hcr[0],
                    post: hc_post,
                    comb: hc_comb,
                    dst: hcr[1],
                    rows: batch as u32,
                    hc: c.hc_mult as u32,
                    n_embd: ne as u32,
                });
                let collapse = if c.deepseek41.is_some() {
                    g.push(Op::Copy {
                        src: hc_pre,
                        src_off: 0,
                        dst: hc_lag,
                        dst_off: 0,
                        n: (batch * c.hc_mult) as u32,
                    });
                    hc_lag
                } else {
                    hc_pre
                };
                hc_wrap_pre(&mut g, &hcl.ffn, hcr[1], hn, Some(collapse));
                g.push(Op::RmsNorm {
                    x: hn,
                    weight: lw.ffn_norm,
                    dst: hn,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps,
                });
            } else {
                g.push(Op::Add {
                    a: hidden,
                    b: sub,
                    dst: hidden,
                    n: (batch * ne) as u32,
                });
                // ffn
                g.push(Op::RmsNorm {
                    x: hidden,
                    weight: lw.ffn_norm,
                    dst: hn,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps,
                });
            }
            match lw.ffn {
                FfnW::DenseFused { wgu, wdown } => {
                    g.push(Op::Linear {
                        x: hn,
                        weight: wgu,
                        dst: gubuf,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: (2 * nff_l) as u32,
                        w_off: 0,
                    });
                    g.push(Op::GatedActFused {
                        gu: gubuf,
                        dst: actbuf,
                        rows: batch as u32,
                        nff: nff_l as u32,
                        act,
                        swiglu_clamp: None,
                    });
                    // bitnet SubLN: RMSNorm the FFN intermediate (`actbuf`, width `nff_l`) BEFORE
                    // the down projection — matches llama.cpp `build_bitnet`'s `ffn_sub_norm`.
                    if let Some(fsn) = lw.ffn_sub_norm {
                        g.push(Op::RmsNorm {
                            x: actbuf,
                            weight: fsn,
                            dst: actbuf,
                            rows: batch as u32,
                            dim: nff_l as u32,
                            eps,
                        });
                    }
                    g.push(Op::Linear {
                        x: actbuf,
                        weight: wdown,
                        dst: sub,
                        m: batch as u32,
                        in_f: nff_l as u32,
                        out_f: ne as u32,
                        w_off: 0,
                    });
                }
                FfnW::Dense { wgate, wup, wdown } => {
                    g.push(Op::Linear {
                        x: hn,
                        weight: wgate,
                        dst: gbuf,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: nff_l as u32,
                        w_off: 0,
                    });
                    g.push(Op::Linear {
                        x: hn,
                        weight: wup,
                        dst: ubuf,
                        m: batch as u32,
                        in_f: ne as u32,
                        out_f: nff_l as u32,
                        w_off: 0,
                    });
                    g.push(Op::GatedAct {
                        gate: gbuf,
                        up: ubuf,
                        dst: actbuf,
                        rows: batch as u32,
                        nff: nff_l as u32,
                        act,
                        up_off: 0,
                        up_stride: 0,
                        gate_stride: 0,
                        gate_block_width: 0,
                        swiglu_clamp: None,
                    });
                    // bitnet SubLN: RMSNorm the FFN intermediate BEFORE the down projection (see the
                    // `FfnW::DenseFused` arm above; same `ffn_sub_norm` from llama.cpp `build_bitnet`).
                    if let Some(fsn) = lw.ffn_sub_norm {
                        g.push(Op::RmsNorm {
                            x: actbuf,
                            weight: fsn,
                            dst: actbuf,
                            rows: batch as u32,
                            dim: nff_l as u32,
                            eps,
                        });
                    }
                    g.push(Op::Linear {
                        x: actbuf,
                        weight: wdown,
                        dst: sub,
                        m: batch as u32,
                        in_f: nff_l as u32,
                        out_f: ne as u32,
                        w_off: 0,
                    });
                }
                FfnW::Moe {
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    fused_gate_up,
                    exp_probs_b,
                    tid2eid,
                    shexp,
                } => {
                    let mc = c.moe.expect("moe layer without MoeConfig");
                    // With a shared expert, the routed branch lands in `moe_out` and
                    // `Op::MoeSharedExpertAdd` combines it into `sub` below; with none (qwen3moe)
                    // it writes `sub` directly, unchanged from before this arm grew a `shexp` field.
                    let moe_dst = if shexp.is_some() { moe_out } else { sub };
                    // DeepSeek V4 hash routing: this layer's experts are the token's row of
                    // `ffn_gate_tid2eid`, not the router's top-k. `Op::GatherI32` reads that row
                    // out of the I32 table by TOKEN ID — llama.cpp's
                    // `ggml_get_rows(layer.ffn_gate_tid2eid, inp_tokens)` — into the
                    // `[batch, n_used]` selection `Op::MoeFfn::expert_ids` consumes. `exp_probs_b`
                    // is `None` on such a layer by construction (the file carries one tensor or the
                    // other), which is also what the op requires: a bias only ranks a selection
                    // nothing is ranking here.
                    let expert_ids = tid2eid.map(|table| {
                        let ids = tok_ids.expect(
                            "a hash-routed layer declares the token-id input (hash_gather)",
                        );
                        let sel = g.internal(TensorDesc::new(vec![batch, mc.n_used], DType::I32));
                        g.push(Op::GatherI32 {
                            ids,
                            table,
                            dst: sel,
                            rows: batch as u32,
                            ne: mc.n_used as u32,
                        });
                        sel
                    });
                    let exp_probs_b = if let (Some(bank), Some(ids)) = (exp_probs_b, image_rows) {
                        let selected =
                            g.internal(TensorDesc::new(vec![batch, mc.n_expert], DType::F32));
                        g.push(Op::EmbedGather {
                            ids,
                            table: bank,
                            dst: selected,
                            rows: batch as u32,
                            ne: mc.n_expert as u32,
                            scale: 1.0,
                        });
                        Some(selected)
                    } else {
                        exp_probs_b
                    };
                    let source_op = g.ops.len();
                    g.push(Op::MoeFfn {
                        x: hn,
                        router_x: hn, // qwen3moe/qwen35moe: router reads the SAME normed input as the experts
                        router,
                        gate_exps,
                        up_exps,
                        down_exps,
                        down_scale: None,
                        fused_gate_up,
                        dst: moe_dst,
                        ne: ne as u32,
                        n_expert: mc.n_expert as u32,
                        n_used: mc.n_used as u32,
                        n_ff_exp: mc.n_ff_exp as u32,
                        scale: mc.scale,
                        act, // qwen3moe/qwen35moe/llama4: SwiGLU (act == Silu)
                        gating: mc.gating,
                        norm_w: mc.norm_w,
                        weight_before: mc.weight_before,
                        ep_band: None, // set per-rank by ExpertParallelBackend's lowering
                        exp_probs_b,
                        n_expert_groups: mc.n_expert_groups,
                        n_expert_groups_used: mc.n_expert_groups_used,
                        swiglu_clamp: clamp_exp,
                        // `Some` only on a DeepSeek V4 hash-routed layer (see the gather above);
                        // `None` everywhere else, which is the router's own top-k.
                        expert_ids,
                    });
                    if let Some(Some((
                        target_router,
                        target_gate_exps,
                        target_up_exps,
                        target_down_exps,
                        target_fused_gate_up,
                    ))) = prefetch_targets.get(l + 1)
                    {
                        g.moe_prefetch_hints.push(MoePrefetchHint {
                            source_op,
                            source_layer: l as u32,
                            target_layer: (l + 1) as u32,
                            target_router: *target_router,
                            target_gate_exps: *target_gate_exps,
                            target_up_exps: *target_up_exps,
                            target_down_exps: *target_down_exps,
                            target_fused_gate_up: *target_fused_gate_up,
                            target_n_expert: mc.n_expert as u32,
                            target_qsa: c.is_qwen_hybrid_attn_layer(l + 1),
                            context_tokens: start_pos.saturating_add(batch).min(u32::MAX as usize)
                                as u32,
                        });
                    }
                    if let Some(MoeSharedW {
                        gate_inp,
                        wgate,
                        wup,
                        wdown,
                    }) = shexp
                    {
                        // Shared expert (qwen35moe / llama4): a dense SwiGLU FFN on the SAME input
                        // (`hn`) as the routed bank, summed with the routed output. Width is
                        // `shexp_ff` — NOT `nff_l` (llama4's dense `feed_forward_length` is WIDER
                        // than a shared expert; qwen35moe's `nff_l` happens to equal `shexp_ff`).
                        // `fuse_gu` is always false here (no dense `ffn_gate.weight` to fuse), so
                        // `gbuf`/`ubuf`/`actbuf` are the plain scratch (sized to `n_ff >= shexp_ff`),
                        // exactly like `FfnW::Dense` above.
                        let sff = c.shexp_ff as u32;
                        // qwen35moe only: per-token sigmoid gate logit (`Op::Linear` out_f=1).
                        // llama4's shared expert has no gate — it's summed in plain (`Op::Add`).
                        if let Some(gi) = gate_inp {
                            g.push(Op::Linear {
                                x: hn,
                                weight: gi,
                                dst: shexp_gate,
                                m: batch as u32,
                                in_f: ne as u32,
                                out_f: 1,
                                w_off: 0,
                            });
                        }
                        g.push(Op::Linear {
                            x: hn,
                            weight: wgate,
                            dst: gbuf,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: sff,
                            w_off: 0,
                        });
                        g.push(Op::Linear {
                            x: hn,
                            weight: wup,
                            dst: ubuf,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: sff,
                            w_off: 0,
                        });
                        g.push(Op::GatedAct {
                            gate: gbuf,
                            up: ubuf,
                            dst: actbuf,
                            rows: batch as u32,
                            nff: sff,
                            act,
                            up_off: 0,
                            up_stride: 0,
                            gate_stride: 0,
                            gate_block_width: 0,
                            swiglu_clamp: clamp_shexp,
                        });
                        g.push(Op::Linear {
                            x: actbuf,
                            weight: wdown,
                            dst: d_out,
                            m: batch as u32,
                            in_f: sff,
                            out_f: ne as u32,
                            w_off: 0,
                        });
                        if gate_inp.is_some() {
                            // qwen35moe: `moe_out + sigmoid(gate) · shexp`.
                            g.push(Op::MoeSharedExpertAdd {
                                moe: moe_out,
                                shexp: d_out,
                                gate: shexp_gate,
                                dst: sub,
                                rows: batch as u32,
                                n: ne as u32,
                            });
                        } else {
                            // llama4: `moe_out + shexp` (plain sum, no gate).
                            g.push(Op::Add {
                                a: moe_out,
                                b: d_out,
                                dst: sub,
                                n: (batch * ne) as u32,
                            });
                        }
                    }
                }
                FfnW::DiffusionMoe {
                    d_gate,
                    d_up,
                    fused_gu,
                    d_down,
                    d_post_norm,
                    m_pre_norm,
                    router,
                    router_scale,
                    gate_up_exps,
                    down_exps,
                    down_scale,
                    m_post_norm,
                } => {
                    let mc = c.moe.expect("diffusion-gemma layer without MoeConfig");
                    let shared_start = g.ops.len();
                    // Dense branch (the "shared expert"): GELU-par gate/up/down on `hn` (already
                    // ffn_norm(attn_out) from above), then its own post-norm. `act` is Gelu here —
                    // gemma implies it (see the `act` computation above). `fused_gu`: one wide
                    // [ne -> 2*nff] GEMM + `GatedActFused` instead of two n_ff=2112 GEMMs that
                    // clear no warp-tile gate on their own (see `fuse_gu`'s definition comment).
                    if fused_gu {
                        g.push(Op::Linear {
                            x: hn,
                            weight: d_gate,
                            dst: gubuf,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: (2 * nff_l) as u32,
                            w_off: 0,
                        });
                        g.push(Op::GatedActFused {
                            gu: gubuf,
                            dst: actbuf,
                            rows: batch as u32,
                            nff: nff_l as u32,
                            act,
                            swiglu_clamp: None,
                        });
                    } else {
                        g.push(Op::Linear {
                            x: hn,
                            weight: d_gate,
                            dst: gbuf,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: nff_l as u32,
                            w_off: 0,
                        });
                        g.push(Op::Linear {
                            x: hn,
                            weight: d_up,
                            dst: ubuf,
                            m: batch as u32,
                            in_f: ne as u32,
                            out_f: nff_l as u32,
                            w_off: 0,
                        });
                        g.push(Op::GatedAct {
                            gate: gbuf,
                            up: ubuf,
                            dst: actbuf,
                            rows: batch as u32,
                            nff: nff_l as u32,
                            act,
                            up_off: 0,
                            up_stride: 0,
                            gate_stride: 0,
                            gate_block_width: 0,
                            swiglu_clamp: None,
                        });
                    }
                    g.push(Op::Linear {
                        x: actbuf,
                        weight: d_down,
                        dst: d_out,
                        m: batch as u32,
                        in_f: nff_l as u32,
                        out_f: ne as u32,
                        w_off: 0,
                    });
                    g.push(Op::RmsNorm {
                        x: d_out,
                        weight: d_post_norm,
                        dst: d_out,
                        rows: batch as u32,
                        dim: ne as u32,
                        eps,
                    });
                    // Keep the independent dense branch adjacent to its routed sibling.
                    // The common paged scheduler runs it with hits while misses are moving;
                    // CPU/non-paged execution retains the same independent mathematical DAG.
                    let shared_ops = if batch == 1
                        || (independent_rows
                            && g.sequence_spans.len() == batch
                            && g.sequence_spans.iter().all(|span| span.rows == 1))
                    {
                        g.ops.split_off(shared_start)
                    } else {
                        Vec::new()
                    };
                    // Router's OWN input: rmsnorm_noscale(attn_out) · 1/√ne · ffn_gate_inp.scale —
                    // reads the UNNORMED post-attention residual `hidden`, NOT `hn` (neither FFN
                    // branch's normed input). `router_ones` is the weightless full-width RMSNorm
                    // (see its upload next to `v_ones`).
                    let ones = router_ones.expect("diffusion-gemma layer without router_ones");
                    g.push(Op::RmsNorm {
                        x: hidden,
                        weight: ones,
                        dst: router_tmp,
                        rows: batch as u32,
                        dim: ne as u32,
                        eps,
                    });
                    g.push(Op::Scale {
                        x: router_tmp,
                        dst: router_tmp,
                        s: 1.0 / (ne as f32).sqrt(),
                        n: (batch * ne) as u32,
                    });
                    g.push(Op::MulVec {
                        x: router_tmp,
                        vec: router_scale,
                        dst: router_tmp,
                        rows: batch as u32,
                        n: ne as u32,
                    });
                    // MoE branch input: pre_ffw_norm_2(attn_out) — also reads `hidden`, a THIRD
                    // independent normalization of the same residual.
                    g.push(Op::RmsNorm {
                        x: hidden,
                        weight: m_pre_norm,
                        dst: moe_in,
                        rows: batch as u32,
                        dim: ne as u32,
                        eps,
                    });
                    g.push(Op::MoeFfn {
                        x: moe_in,
                        router_x: router_tmp,
                        router,
                        gate_exps: gate_up_exps,
                        up_exps: gate_up_exps, // fused: same handle as gate_exps, never read
                        down_exps,
                        down_scale: Some(down_scale),
                        fused_gate_up: true,
                        dst: moe_out,
                        ne: ne as u32,
                        n_expert: mc.n_expert as u32,
                        n_used: mc.n_used as u32,
                        n_ff_exp: mc.n_ff_exp as u32,
                        scale: mc.scale,
                        act,
                        gating: mc.gating,
                        norm_w: mc.norm_w,
                        weight_before: mc.weight_before,
                        ep_band: None, // diffusion-gemma is not an EP arch (Vulkan single-device)
                        exp_probs_b: None,
                        n_expert_groups: 0,
                        n_expert_groups_used: 0,
                        swiglu_clamp: None,
                        expert_ids: None,
                    });
                    g.ops.extend(shared_ops);
                    g.push(Op::RmsNorm {
                        x: moe_out,
                        weight: m_post_norm,
                        dst: moe_out,
                        rows: batch as u32,
                        dim: ne as u32,
                        eps,
                    });
                    // out = post_ffw_norm(dense + moe) + attn_out — the sum lands in `sub`; the
                    // shared `post_ffw_norm` (`lw.post_ffw`, generic below) and residual add are
                    // the SAME code every gemma layer already runs.
                    g.push(Op::Add {
                        a: d_out,
                        b: moe_out,
                        dst: sub,
                        n: (batch * ne) as u32,
                    });
                }
            }
            if let Some(pf) = lw.post_ffw {
                g.push(Op::RmsNorm {
                    x: sub,
                    weight: pf,
                    dst: sub,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps,
                });
            }
            if lw.qwen_hc.is_some() {
                let wide = qwen_wide.expect("qwen4exp layer needs qwen_wide");
                g.push(Op::QwenHcInject {
                    residual: qwen_alt,
                    block: sub,
                    gate: qwen_inject,
                    dst: wide,
                    rows: batch as u32,
                    hc: c.hc_mult as u32,
                    n_embd: ne as u32,
                });
            } else if lw.hc.is_some() {
                // Close the FFN wrap, ping-ponging back to `hcr[0]` — the stream the NEXT layer's
                // attention wrap (and, after the last layer, the model head) reads.
                g.push(Op::HyperConnectPost {
                    x: sub,
                    residual: hcr[1],
                    post: hc_post,
                    comb: hc_comb,
                    dst: hcr[0],
                    rows: batch as u32,
                    hc: c.hc_mult as u32,
                    n_embd: ne as u32,
                });
            } else {
                g.push(Op::Add {
                    a: hidden,
                    b: sub,
                    dst: hidden,
                    n: (batch * ne) as u32,
                });
            }
            // gemma4 E2B per-layer input embedding (gemma3n): mix this layer's input vector into
            // `hidden` after the FFN residual. `g = gelu(inp_gate·hidden) * inp_per_layer[l]`,
            // `p = post_norm(proj·g)`, `hidden += p`.
            if let (Some(gate_w), Some(proj_w), Some(post_norm), Some(ipl)) =
                (lw.pl_inp_gate, lw.pl_proj, lw.pl_post_norm, per_layer_inp)
            {
                g.push(Op::Linear {
                    x: hidden,
                    weight: gate_w,
                    dst: plg,
                    m: batch as u32,
                    in_f: ne as u32,
                    out_f: npl as u32,
                    w_off: 0,
                });
                // gelu(plg) * ipl[r, l*npl .. l*npl+npl] — read the layer-l slice directly from
                // the [batch, n_layer*npl] buffer via per-row stride, without a CopyStrided dispatch.
                g.push(Op::GatedAct {
                    gate: plg,
                    up: ipl,
                    dst: plg,
                    rows: batch as u32,
                    nff: npl as u32,
                    act: Activation::Gelu,
                    up_off: (l * npl) as u32,
                    up_stride: (c.n_layer * npl) as u32,
                    gate_stride: 0,
                    gate_block_width: 0,
                    swiglu_clamp: None,
                });
                g.push(Op::Linear {
                    x: plg,
                    weight: proj_w,
                    dst: plp,
                    m: batch as u32,
                    in_f: npl as u32,
                    out_f: ne as u32,
                    w_off: 0,
                });
                // fused RMSNorm + Add: hidden += rmsnorm(plp, post_norm)
                g.push(Op::RmsNormAdd {
                    x: plp,
                    weight: post_norm,
                    dst: hidden,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps,
                });
            }
            // gemma4: scale the whole layer output by the per-layer scalar before the next layer.
            // DiffusionGemma denoise reads the DECODER scalar (`layer_output_scale`) instead of
            // the encoder one baked into `out_scale` for every other diffusion-gemma phase (the
            // causal prompt prefill) — see docs/diffusion-gemma.md.
            let layer_scale = if denoise {
                dec_out_scale[l]
            } else {
                out_scale[l]
            };
            if let Some(s) = layer_scale {
                g.push(Op::Scale {
                    x: hidden,
                    dst: hidden,
                    s,
                    n: (batch * ne) as u32,
                });
            }
        }
        // DeepSeek V4's hyper-connection HEAD: collapse the `hc_mult` streams back into `hidden`,
        // which the LM-head tail below then reads exactly as every other arch does. `build_hc_head`
        // is `Op::HyperConnectMix { gates: None }` + `Op::HyperConnectPre` — its `output_hc_fn` is
        // `{hc_dim, hc}`, so its `mixes` IS the `pre` chunk, read at the same `scale[0]` /
        // `base[0..hc]` indices the wrapping form uses.
        if c.deepseek41.is_some() && l_end == c.n_layer {
            g.push(Op::HyperConnectPre {
                x: hcr[0],
                weights: hc_pre,
                dst: hidden,
                rows: batch as u32,
                hc: c.hc_mult as u32,
                n_embd: ne as u32,
            });
        }
        if let Some(t) = hc_head.as_ref().filter(|_| l_end == c.n_layer) {
            let ones = hc_ones.expect("deepseek4 build always declares hc_ones");
            g.push(Op::RmsNorm {
                x: hcr[0],
                weight: ones,
                dst: hc_normed,
                rows: batch as u32,
                dim: hcw as u32,
                eps,
            });
            g.push(Op::Linear {
                x: hc_normed,
                weight: t.w_fn,
                dst: hc_hmixes,
                m: batch as u32,
                in_f: hcw as u32,
                out_f: c.hc_mult as u32,
                w_off: 0,
            });
            g.push(Op::HyperConnectMix {
                mixes: hc_hmixes,
                scale: t.scale,
                base: t.base,
                pre: hc_pre,
                gates: None,
                rows: batch as u32,
                hc: c.hc_mult as u32,
                eps: c.hc_eps,
                n_iter: c.hc_sinkhorn_iters as u32,
            });
            g.push(Op::HyperConnectPre {
                x: hcr[0],
                weights: hc_pre,
                dst: hidden,
                rows: batch as u32,
                hc: c.hc_mult as u32,
                n_embd: ne as u32,
            });
        }
        if l_end == c.n_layer {
            if let Some(t) = &qwen_hc_head {
                let wide = qwen_wide.expect("qwen4exp model head needs qwen_wide");
                qwen_hc_mix(&mut g, t, wide, hn, None);
            }
        }
        // LM-head tail — skipped entirely for headless builds (`logits_rows == 0`, the batched
        // prefill chunks: see `logits`' declaration above).
        let mut penalty_io = None;
        let (h_out, tok_id, u_in) = if let Some(logits) = logits {
            if !c.qwen4exp {
                g.push(Op::RmsNorm {
                    x: hidden,
                    weight: w_out_norm,
                    dst: hn,
                    rows: batch as u32,
                    dim: ne as u32,
                    eps,
                });
            }
            let lm_in = lm_head_sampling_input(&mut g, hn, batch, logits_rows, ne);
            // MTP Phase 1 (issue #33): `lm_in` IS the tap target — exactly the rows `logits` is about
            // to be computed from, one op earlier (the reference's `res->t_h_nextn`, captured right
            // after `output_norm` in `qwen35.cpp`). A plain Copy into a fresh Output, so this never
            // disturbs `lm_in`'s existing consumer (the `Op::Linear` below).
            let h_out = if h_tap {
                // Qwen3.8's detached MTP layer consumes the four-stream residual before the
                // model head collapses it. Other MTP architectures consume the LM-head input.
                let h_width = if c.qwen4exp { c.hc_mult * ne } else { ne };
                let h_rows = if c.qwen4exp { batch } else { logits_rows };
                let h_src = if c.qwen4exp {
                    qwen_wide.expect("qwen4exp MTP tap needs qwen_wide")
                } else {
                    lm_in
                };
                let ho = g.output(f32d(h_width * h_rows));
                g.push(Op::Copy {
                    src: h_src,
                    src_off: ((batch - h_rows) * h_width) as u32,
                    dst: ho,
                    dst_off: 0,
                    n: (h_width * h_rows) as u32,
                });
                Some(ho)
            } else {
                None
            };
            let lm_logits = parallel_lm_head_target(
                &mut g,
                logits,
                logits_rows,
                c.vocab,
                independent_rows && !mtp_verify,
            );
            g.push(Op::Linear {
                x: lm_in,
                weight: w_lm,
                dst: lm_logits,
                m: logits_rows as u32,
                in_f: ne as u32,
                out_f: c.vocab as u32,
                w_off: 0,
            });
            if lm_logits != logits {
                g.push(Op::Copy {
                    src: lm_logits,
                    src_off: 0,
                    dst: logits,
                    dst_off: 0,
                    n: (logits_rows * c.vocab) as u32,
                });
            }
            if c.final_softcap > 0.0 {
                g.push(Op::Softcap {
                    x: logits,
                    dst: logits,
                    cap: c.final_softcap,
                    n: (c.vocab * logits_rows) as u32,
                });
            }
            // GPU-resident sampling: pick the token ON the device so only the 4-byte id crosses
            // back to the host (the [vocab] logits stay in VRAM). Appended last so it reads the
            // final (softcapped) logits. Greedy = Op::Argmax; stochastic = Op::Sample with the
            // host-drawn uniform read from the 1-float `u_in` Input. `logits_rows > 1` with
            // `gpu_argmax` is the MTP speculative-verify accept (issue #31): one per-row argmax,
            // m ids read back instead of m×vocab logits.
            if gpu_penalty_graph && !mtp_verify && !denoise && (gpu_argmax || gpu_sample) {
                let counts = g.input(f32d(batch * c.vocab));
                let control = g.input(f32d(logits_rows * 4));
                g.push(Op::SamplingPenalty {
                    x: logits,
                    counts,
                    control,
                    n: c.vocab as u32,
                    rows: logits_rows as u32,
                });
                penalty_io = Some((counts, control));
            }
            let (tok_id, u_in) = if gpu_argmax {
                let tid = g.output(f32d(logits_rows));
                g.push(Op::Argmax {
                    x: logits,
                    dst: tid,
                    n: c.vocab as u32,
                    rows: logits_rows as u32,
                });
                (Some(tid), None)
            } else if gpu_sample && logits_rows > 0 {
                let uin = g.input(f32d(logits_rows));
                let tid = g.output(f32d(logits_rows));
                g.push(Op::Sample {
                    x: logits,
                    u: uin,
                    dst: tid,
                    n: c.vocab as u32,
                    rows: logits_rows as u32,
                    top_k: sampler.top_k as u32,
                    temp: sampler.temp,
                    top_p: sampler.top_p,
                });
                (Some(tid), Some(uin))
            } else {
                (None, None)
            };
            (h_out, tok_id, u_in)
        } else {
            (None, None, None)
        };
        (
            g,
            DecodeHandles {
                hidden,
                positions,
                positions4,
                image_rows,
                hc_pre_input,
                mrope_history,
                rope_freqs,
                yarn_ff,
                pl_tok_in: if pl_gathered { None } else { pl_tok_in },
                sc_logits: sc_logits_in,
                sc_embt: sc_embt_id,
                temp_inv: temp_inv_id,
                logits,
                h_out,
                tok_ids,
                u_in,
                tok_id,
                penalty_io,
                qwen_wide,
                ple_embd,
                ple_state,
                k_cache,
                v_cache,
                mtp_k_trace,
                mtp_v_trace,
                mtp_ple_trace,
                qsa_k_cache,
                qsa_block_cache,
                weights,
            },
        )
    };

    // ── layer-synchronous multi-session prefill ─────────────────────────────────────────────
    if let (Some(prepared), Some(parallel)) = (parallel_prepared.as_ref(), parallel_prefill) {
        if !gpu_embed {
            return Err(anyhow!("parallel prefill requires Vulkan GPU embedding"));
        }
        let lanes = parallel.prompts.len();
        let starts = prepared.iter().map(|lane| lane.start).collect::<Vec<_>>();
        let targets = parallel
            .prompts
            .iter()
            .map(|tokens| tokens.len().saturating_sub(1))
            .collect::<Vec<_>>();
        let mut cursors = starts.clone();
        let max_ubatch = crate::seam::ubatch_rows(ec).max(lanes);
        let mut planned_group = Vec::new();
        let mut ubatch = max_ubatch;
        let mut prefill_runtime_reserve = None;
        let ple_row = (c.ple_ngram_size - 1) * c.ple_heads_per_ngram * c.ple_head_dim;
        let qsa_ratio = c.compress_ratios.iter().copied().max().unwrap_or(4).max(1);
        let qsa_threshold = c.indexer_top_k + qsa_ratio - 1;
        for lane in 0..lanes {
            let progress = parallel_prefill_progress(
                parallel.prompts[lane].len(),
                starts[lane],
                cursors[lane],
                max_ctx,
            );
            if lane == 0 {
                if let Some(request) = req {
                    request.report_progress(progress);
                }
            }
            if let Some(on_progress) = parallel.on_progress {
                on_progress(lane, progress);
            }
        }
        let t0 = std::time::Instant::now();

        while let Some((sparse, prefill_lanes)) =
            parallel_prefill_group(&cursors, &targets, qsa_threshold)
        {
            if crate::sampling::abort_requested(req) {
                break;
            }
            let timeline_positions = prefill_lanes
                .iter()
                .map(|&lane| cursors[lane])
                .collect::<Vec<_>>();
            let _timeline_prefill_chunk = infr_core::timeline::begin_step(&timeline_positions);
            let timeline_gate_wait = infr_core::timeline::span("prefill_gate_wait");
            let _gp = req.and_then(|request| request.gate_pass());
            drop(timeline_gate_wait);
            let timeline_plan = infr_core::timeline::span("prefill_plan");
            // Prefill may borrow every uncommitted future KV segment. Materialize the selected
            // slot's complete prompt depth before its first chunk so the ring is built around the
            // exact live footprint. Other slots remain at their current committed depth until the
            // serial scheduler selects them; their first growth retires and rebuilds the ring.
            for &lane in &prefill_lanes {
                if lane == 0 {
                    ensure_kv_depth!(targets[lane]);
                } else {
                    parallel.peers[lane - 1].ensure_segmented_depth(be, c, targets[lane])?;
                }
            }
            let prefill_target = prefill_lanes
                .iter()
                .map(|&lane| targets[lane] + 1)
                .max()
                .unwrap_or(1);
            let remaining = prefill_lanes
                .iter()
                .map(|&lane| targets[lane].saturating_sub(cursors[lane]))
                .sum();
            if be.moe_paged()
                && planned_group != prefill_lanes
                && prefill_uses_layer_ring(c, remaining, max_ubatch)
            {
                let candidates = prefill_runtime_candidates(
                    c,
                    ec,
                    &caps,
                    max_ctx,
                    prefill_target,
                    kv_ring,
                    max_ubatch,
                    k_fmt,
                    v_fmt,
                );
                let selected = be.prepare_prefill(&candidates)?;
                ubatch = selected.unwrap_or(max_ubatch).max(prefill_lanes.len());
                prefill_runtime_reserve = selected.and_then(|rows| {
                    candidates
                        .iter()
                        .find(|&&(candidate, _)| candidate == rows)
                        .map(|&(_, reserve)| reserve)
                });
                planned_group.clone_from(&prefill_lanes);
            }
            let final_ranges = prefill_lanes
                .iter()
                .map(|&lane| {
                    let begin = cursors[lane];
                    let mut end = targets[lane];
                    if !sparse {
                        end = end.min(qsa_threshold);
                    }
                    if let Some(boundary) = prepared[lane]
                        .checkpoint_boundaries
                        .iter()
                        .flatten()
                        .copied()
                        .filter(|&boundary| begin < boundary)
                        .min()
                    {
                        end = end.min(boundary);
                    }
                    begin..end
                })
                .collect::<Vec<_>>();
            let row_counts = allocate_parallel_prefill_rows(
                &final_ranges
                    .iter()
                    .map(|range| range.len())
                    .collect::<Vec<_>>(),
                ubatch,
            );
            let mut prefill_ranges = Vec::with_capacity(prefill_lanes.len());
            for ((&lane, final_range), rows) in
                prefill_lanes.iter().zip(final_ranges).zip(row_counts)
            {
                let end = final_range.start + rows;
                if end <= final_range.start {
                    return Err(anyhow!(
                        "parallel prefill lane {lane} made no progress at position {}",
                        final_range.start
                    ));
                }
                prefill_ranges.push(final_range.start..end);
            }
            let batch_lanes = prefill_lanes.clone();
            let ranges = prefill_ranges.clone();
            let mut cursors_after = cursors.clone();
            for (&lane, range) in prefill_lanes.iter().zip(&prefill_ranges) {
                cursors_after[lane] = range.end;
            }
            let prefill_next_chunk = ec.paging.prefill_cross_chunk
                && parallel_prefill_group(&cursors_after, &targets, qsa_threshold).is_some_and(
                    |(_, next_lanes)| next_lanes.iter().all(|lane| prefill_lanes.contains(lane)),
                );
            let mut spans = Vec::with_capacity(batch_lanes.len());
            let mut row_start = 0usize;
            for range in &ranges {
                let rows = range.len();
                spans.push(SequenceSpan {
                    row_start: row_start as u32,
                    rows: rows as u32,
                    start_pos: range.start as u32,
                });
                row_start += rows;
            }
            let batch = row_start;
            // One active lane is an ordinary contiguous sequence, even though it arrived through
            // the parallel scheduler. Keeping it on the single-sequence graph also preserves the
            // sparse-QSA gather path used by a final one-row prefill tail.
            let independent_rows = batch_lanes.len() > 1;
            for (&lane, range) in batch_lanes.iter().zip(&ranges) {
                if lane == 0 {
                    ensure_kv_depth!(range.end);
                } else {
                    parallel.peers[lane - 1].ensure_segmented_depth(be, c, range.end)?;
                }
            }
            drop(timeline_plan);

            let timeline_materialize = infr_core::timeline::span("prefill_materialize");
            let mut ids = Vec::with_capacity(batch);
            let mut positions = Vec::with_capacity(batch);
            let worker = ple_worker
                .as_ref()
                .ok_or_else(|| anyhow!("qwen4exp session has no PLE worker"))?;
            let mut tickets = Vec::with_capacity(batch_lanes.len());
            for (&lane, range) in batch_lanes.iter().zip(&ranges) {
                ids.extend(
                    parallel.prompts[lane][range.clone()]
                        .iter()
                        .map(|&token| token as i32),
                );
                positions.extend((range.start..range.end).map(|position| position as i32));
                tickets.push(worker.submit_range(
                    &parallel.prompts[lane],
                    range.start,
                    range.len(),
                    c.ple_ngram_size,
                )?);
            }

            let ids_buf = be
                .alloc(batch * 4, BufferUsage::Staging)
                .map_err(|error| anyhow!("{error}"))?;
            let pos_batch = be
                .alloc(batch * 4, BufferUsage::Staging)
                .map_err(|error| anyhow!("{error}"))?;
            let hidden_batch = be
                .alloc_uninit(batch * ne * 4, BufferUsage::Activations)
                .map_err(|error| anyhow!("{error}"))?;
            let wide_batch = be
                .alloc_uninit(batch * c.hc_mult * ne * 4, BufferUsage::Activations)
                .map_err(|error| anyhow!("{error}"))?;
            let ple_batch = be
                .alloc(batch * ple_row * 4, BufferUsage::Staging)
                .map_err(|error| anyhow!("{error}"))?;
            be.upload(ids_buf.as_ref(), bytemuck::cast_slice(&ids))
                .map_err(|error| anyhow!("{error}"))?;
            be.upload(pos_batch.as_ref(), bytemuck::cast_slice(&positions))
                .map_err(|error| anyhow!("{error}"))?;
            drop(timeline_materialize);

            let timeline_l0_build = infr_core::timeline::span("prefill_l0_build");
            let (mut g0, h0) = build(
                batch,
                ranges[0].start,
                0,
                false,
                None,
                false,
                false,
                false,
                false,
                true,
                false,
                independent_rows,
                independent_rows.then_some(spans.as_slice()),
                Some(0..1),
            );
            g0.prefill_target_tokens = Some(prefill_target);
            g0.prefill_runtime_reserve_bytes = prefill_runtime_reserve;
            drop(timeline_l0_build);
            let timeline_l0_compile = infr_core::timeline::span("prefill_l0_compile");
            let plan0 = be.compile(&g0).map_err(|error| anyhow!("{error}"))?;
            drop(timeline_l0_compile);
            let timeline_l0_bind = infr_core::timeline::span("prefill_l0_bind");
            let mut bindings0 = Bindings::new();
            bindings0.bind(
                h0.tok_ids.expect("GPU embedding needs token ids"),
                ids_buf.as_ref(),
            );
            bindings0.bind(h0.hidden, hidden_batch.as_ref());
            bindings0.bind(h0.positions, pos_batch.as_ref());
            bind_parallel_layer_io(
                &mut bindings0,
                &h0,
                c.n_layer,
                rf_buf,
                yff_buf,
                &kbufs[..],
                &vbufs[..],
                &qsa_kbufs[..],
                &qsa_cbufs[..],
                &mrope_history_buf,
                None,
                &wbufs[..],
                qwen_wide_buf,
                ple_embd_buf,
                ple_state_buf,
                Some(wide_batch.as_ref()),
                None,
                &*parallel.peers,
                Some(&batch_lanes),
                independent_rows,
            );
            drop(timeline_l0_bind);
            let timeline_l0_execute = infr_core::timeline::span("prefill_l0_execute");
            be.execute(plan0.as_ref(), &bindings0)
                .map_err(|error| anyhow!("{error}"))?;
            drop(timeline_l0_execute);

            let timeline_ple_wait = infr_core::timeline::span("prefill_ple_wait");
            let mut ple_rows = Vec::with_capacity(batch * ple_row);
            for (ticket, range) in tickets.into_iter().zip(&ranges) {
                let rows = ticket.wait()?;
                let expected = range.len() * ple_row;
                if rows.len() != expected {
                    return Err(anyhow!(
                        "parallel PLE produced {} values, expected {expected}",
                        rows.len()
                    ));
                }
                ple_rows.extend_from_slice(rows.as_slice());
            }
            drop(timeline_ple_wait);
            let timeline_ple_upload = infr_core::timeline::span("prefill_ple_upload");
            be.upload(ple_batch.as_ref(), bytemuck::cast_slice(&ple_rows))
                .map_err(|error| anyhow!("{error}"))?;
            drop(timeline_ple_upload);

            let timeline_main_build = infr_core::timeline::span("prefill_main_build");
            let (mut g1, h1) = build(
                batch,
                ranges[0].start,
                0,
                false,
                None,
                false,
                false,
                false,
                false,
                false,
                false,
                independent_rows,
                independent_rows.then_some(spans.as_slice()),
                Some(1..c.n_layer),
            );
            g1.prefill_next_chunk = prefill_next_chunk;
            g1.prefill_target_tokens = Some(prefill_target);
            g1.prefill_runtime_reserve_bytes = prefill_runtime_reserve;
            drop(timeline_main_build);
            let timeline_main_compile = infr_core::timeline::span("prefill_main_compile");
            let plan1 = be.compile(&g1).map_err(|error| anyhow!("{error}"))?;
            drop(timeline_main_compile);
            let timeline_main_bind = infr_core::timeline::span("prefill_main_bind");
            let mut bindings1 = Bindings::new();
            bindings1.bind(h1.hidden, hidden_batch.as_ref());
            bindings1.bind(h1.positions, pos_batch.as_ref());
            bind_parallel_layer_io(
                &mut bindings1,
                &h1,
                c.n_layer,
                rf_buf,
                yff_buf,
                &kbufs[..],
                &vbufs[..],
                &qsa_kbufs[..],
                &qsa_cbufs[..],
                &mrope_history_buf,
                None,
                &wbufs[..],
                qwen_wide_buf,
                ple_embd_buf,
                ple_state_buf,
                Some(wide_batch.as_ref()),
                Some(ple_batch.as_ref()),
                &*parallel.peers,
                Some(&batch_lanes),
                independent_rows,
            );
            drop(timeline_main_bind);
            let timeline_main_execute = infr_core::timeline::span("prefill_main_execute");
            be.execute(plan1.as_ref(), &bindings1)
                .map_err(|error| anyhow!("{error}"))?;
            drop(timeline_main_execute);

            let timeline_tail = infr_core::timeline::span("prefill_tail");
            for (&lane, range) in prefill_lanes.iter().zip(&prefill_ranges) {
                cursors[lane] = range.end;
                for (index, boundary) in prepared[lane].checkpoint_boundaries.iter().enumerate() {
                    if Some(range.end) == *boundary {
                        if lane == 0 {
                            if let Some(checkpoint) = turn_recurrent_ckpts[index].as_mut() {
                                checkpoint.snapshot_all(
                                    be,
                                    &kbufs[..],
                                    &vbufs[..],
                                    ple_state_buf.as_deref(),
                                )?;
                            }
                        } else {
                            let slot = &mut parallel.peers[lane - 1];
                            if let Some(checkpoint) = slot.turn_recurrent_ckpts[index].as_mut() {
                                checkpoint.snapshot_all(
                                    be,
                                    &slot.kbufs,
                                    &slot.vbufs,
                                    slot.ple_state_buf.as_deref(),
                                )?;
                            }
                        }
                    }
                }
            }
            for lane in 0..lanes {
                if starts[lane] < targets[lane] {
                    let progress = parallel_prefill_progress(
                        parallel.prompts[lane].len(),
                        starts[lane],
                        cursors[lane],
                        max_ctx,
                    );
                    if lane == 0 {
                        if let Some(request) = req {
                            request.report_progress(progress);
                        }
                    }
                    if let Some(on_progress) = parallel.on_progress {
                        on_progress(lane, progress);
                    }
                }
            }
            drop(timeline_tail);
        }

        let elapsed = t0.elapsed().as_secs_f64();
        if cursors[0] == targets[0] {
            *cached = parallel.prompts[0][..targets[0]].to_vec();
        }
        for lane in 1..lanes {
            if cursors[lane] == targets[lane] {
                parallel.peers[lane - 1].cached = parallel.prompts[lane][..targets[lane]].to_vec();
            }
        }
        let stats = (0..lanes)
            .map(|lane| GenStats {
                n_prompt: parallel.prompts[lane].len() - starts[lane],
                n_cached: starts[lane],
                prompt_secs: elapsed,
                n_gen: 0,
                decode_secs: 0.0,
            })
            .collect::<Vec<_>>();
        parallel.peer_stats.extend(stats.iter().skip(1).cloned());
        return Ok((Vec::new(), stats[0]));
    }

    if let Some(stage) = stage_forward {
        let logical_layers = stage.first..stage.end;
        let logical_start = stage.start;
        let logical_rows = stage.rows;
        let logical_sample = stage.sample;
        let logical_prompt = prompt;
        let tiled = !stage.decode
            && c.deepseek41.is_none()
            && logical_rows > 1
            && ec.device.resident_prefill_ubatch > 1
            && c.moe.is_some()
            && moe_batched_ok
            && caps.graph_input_inplace
            && c.n_embd_per_layer == 0;
        let unsplit = crate::pipeline::prefill::Step {
            layers: logical_layers.clone(),
            rows: 0..logical_rows,
        };
        // Decode does not parse the placement mask, query the pager or allocate a tile plan.
        let plan = tiled
            .then(|| {
                super::stage_prefill::plan(
                    c,
                    ec,
                    logical_layers.clone(),
                    logical_rows,
                    stage.prefill_compute_limit,
                    !be.moe_paged() && !be.dense_paged(),
                )
            })
            .transpose()?;
        let steps = plan
            .as_deref()
            .unwrap_or_else(|| std::slice::from_ref(&unsplit));
        let accumulate =
            super::stage_prefill::needs_block(steps, logical_layers.clone(), c.n_layer);
        let block = accumulate
            .then(|| {
                super::stage_prefill::Block::new(
                    be,
                    logical_rows,
                    ne,
                    if c.qwen4exp || c.deepseek4 {
                        c.hc_mult * ne
                    } else {
                        0
                    },
                )
            })
            .transpose()?;
        if let (Some(block), Some(input)) = (&block, &stage.input) {
            block.upload(be, input)?;
        }
        for (step_index, step) in steps.iter().enumerate() {
            stage.first = step.layers.start;
            stage.end = step.layers.end;
            stage.start = logical_start + step.rows.start;
            stage.rows = step.rows.len();
            let final_step = step_index + 1 == steps.len();
            stage.sample = logical_sample && final_step;
            let prompt = &logical_prompt[..stage.start + stage.rows];
            let lanes = stage.peers.len() + 1;
            anyhow::ensure!(
                (1..=8).contains(&lanes),
                "stage decode supports 1..=8 lanes"
            );
            anyhow::ensure!(
                lanes == 1 || stage.rows == 1,
                "only Decode rows may be coalesced across stage sessions"
            );
            let rows = if lanes == 1 { stage.rows } else { lanes };
            let mut stage_measure = crate::pipeline::profile::StageMeasure::new(
                ec.prof.stages,
                "stage_runner",
                stage.first,
                stage.end,
                stage.start,
                rows,
            );
            let first = stage.first == 0;
            let last = stage.end == c.n_layer;
            let sample = last && stage.sample;
            let image_rows = first
                && mm.is_some_and(|plan| {
                    plan.spans.iter().any(|span| {
                        span.start < prompt.len() && span.start + span.n_tokens > stage.start
                    })
                });
            let use_ids = first && gpu_embed && !image_rows;
            let independent = lanes > 1;
            let positions = std::iter::once(stage.start)
                .chain(stage.peers.iter().map(|peer| peer.history.len() - 1))
                .collect::<Vec<_>>();
            let penalty_ok = |penalty: Option<&crate::sampling::Penalties>| {
                penalty.is_none()
                    || (rows == lanes
                        && gpu_penalty_backend
                        && penalty.is_some_and(crate::sampling::Penalties::gpu_supported))
            };
            let stage_argmax = sample
                && stage.host_selector.is_none()
                && stage.peers.iter().all(|peer| peer.host_selector.is_none())
                && caps.argmax_rows
                && ec.spec.gpu_argmax
                && stage.sampler.can_gpu_argmax()
                && penalty_ok(stage.sampler.penalties())
                && stage.peers.iter().all(|peer| {
                    peer.sampler.can_gpu_argmax() && penalty_ok(peer.sampler.penalties())
                });
            let stage_stochastic = sample
                && stage.host_selector.is_none()
                && stage.peers.iter().all(|peer| peer.host_selector.is_none())
                && !stage_argmax
                && caps.gpu_sample
                && (lanes == 1 || caps.sample_rows)
                && ec.spec.gpu_sample
                && (2..=infr_vulkan::Recorder::SAMPLE_KMAX).contains(&sampler.top_k)
                && stage.sampler.can_gpu_sample_with(sampler)
                && penalty_ok(stage.sampler.penalties())
                && stage.peers.iter().all(|peer| {
                    peer.sampler.can_gpu_sample_with(sampler)
                        && penalty_ok(peer.sampler.penalties())
                });
            let stage_gpu_penalties = gpu_penalty_graph && (stage_argmax || stage_stochastic);
            let stage_sampling = stage_stochastic.then_some((
                sampler.temp.to_bits(),
                sampler.top_k,
                sampler.top_p.to_bits(),
            ));
            // GPU sampling consumes the complete vocabulary on the device. Keep only the
            // selected IDs host-visible; CPU sampling still uses directly readable logits.
            let gpu_logits = stage_argmax || stage_stochastic;
            if stage.io.as_ref().is_none_or(|io| {
                io.rows != rows
                    || io.gpu_logits != gpu_logits
                    || io.ple.is_some() != handles_stage_ple(c, stage.first..stage.end)
            }) {
                // Previous execution is drained. Retire its recordings and IO before requesting
                // the replacement, rather than transiently keeping two Prefill-sized sets live.
                stage.io.take();
                let alloc =
                    |bytes, usage| be.alloc(bytes, usage).map_err(|e| anyhow!("stage IO: {e}"));
                *stage.io = Some(StageIo {
                    rows,
                    gpu_logits,
                    hidden: alloc(rows * ne * 4, BufferUsage::Activations)?,
                    positions: alloc(rows * 4, BufferUsage::Staging)?,
                    positions4: alloc(rows * 16, BufferUsage::Staging)?,
                    tokens: alloc(rows * 4, BufferUsage::Staging)?,
                    wide: (c.qwen4exp || c.deepseek4)
                        .then(|| alloc(rows * c.hc_mult * ne * 4, BufferUsage::Activations))
                        .transpose()?,
                    hc_pre: c
                        .deepseek41
                        .as_ref()
                        .map(|_| alloc(rows * c.hc_mult * 4, BufferUsage::Activations))
                        .transpose()?,
                    ple: handles_stage_ple(c, stage.first..stage.end)
                        .then(|| alloc(rows * model_lookup_width(c) * 4, BufferUsage::Staging))
                        .transpose()?,
                    id_out: alloc(lanes * 4, BufferUsage::Readback)?,
                    uniforms: alloc(64.max(lanes) * 4, BufferUsage::Staging)?,
                    logits: alloc(
                        lanes * c.vocab * 4,
                        if gpu_logits {
                            BufferUsage::Activations
                        } else {
                            BufferUsage::Readback
                        },
                    )?,
                    prepared: None,
                    next: None,
                    penalties: None,
                });
            }
            let io = stage.io.as_mut().expect("stage IO initialized");
            ensure_kv_depth!(prompt.len());
            for peer in stage.peers.iter_mut() {
                anyhow::ensure!(
                    peer.state.cached.len() + 1 == peer.history.len(),
                    "stage peer frontier changed"
                );
                peer.state
                    .ensure_segmented_depth(be, c, peer.history.len())?;
            }
            let row_positions = if independent {
                positions.clone()
            } else {
                (stage.start..prompt.len()).collect()
            };
            let position_plans = std::iter::once(mm)
                .chain(stage.peers.iter().map(|peer| peer.multimodal))
                .collect::<Vec<_>>();
            let position_values = row_positions
                .iter()
                .enumerate()
                .map(|(row, &p)| {
                    mrope_token_position(position_plans[if independent { row } else { 0 }], p)
                })
                .collect::<AResult<Vec<_>>>()?;
            let position4 = if c.deepseek41.is_some() {
                row_positions
                    .iter()
                    .enumerate()
                    .map(|(row, &position)| {
                        position_plans[if independent { row } else { 0 }]
                            .map(|p| p.image_rows(position, 1).map(|v| i32::from(v[0])))
                            .transpose()
                            .map(|v| v.unwrap_or(0))
                    })
                    .collect::<AResult<Vec<_>>>()?
            } else {
                row_positions
                    .iter()
                    .enumerate()
                    .map(|(row, &p)| {
                        mrope_token_positions4(position_plans[if independent { row } else { 0 }], p)
                    })
                    .collect::<AResult<Vec<_>>>()?
                    .into_iter()
                    .flatten()
                    .collect::<Vec<_>>()
            };
            be.upload(io.positions4.as_ref(), bytemuck::cast_slice(&position4))
                .map_err(|e| anyhow!("stage MRoPE rows: {e}"))?;
            be.upload(
                io.positions.as_ref(),
                bytemuck::cast_slice(&position_values),
            )
            .map_err(|e| anyhow!("{e}"))?;
            stage_measure.mark("stage_io_positions");
            let tokens = if independent {
                std::iter::once(*prompt.last().unwrap())
                    .chain(stage.peers.iter().map(|peer| *peer.history.last().unwrap()))
                    .collect::<Vec<_>>()
            } else {
                prompt[stage.start..].to_vec()
            };
            let mut activation_imports = Vec::new();
            if first {
                if use_ids {
                    be.upload(io.tokens.as_ref(), bytemuck::cast_slice(&tokens))
                        .map_err(|e| anyhow!("{e}"))?;
                } else {
                    let scale = if gemma { (ne as f32).sqrt() } else { 1.0 };
                    let mut hidden = if mm.is_some() {
                        token_embd.gather_rows(&tokens, ne)?
                    } else {
                        let embedding = token_embd.get()?;
                        tokens
                            .iter()
                            .flat_map(|&token| {
                                embedding[token as usize * ne..(token as usize + 1) * ne]
                                    .iter()
                                    .copied()
                            })
                            .collect::<Vec<_>>()
                    };
                    if scale != 1.0 {
                        for x in &mut hidden {
                            *x *= scale;
                        }
                    }
                    if let Some(plan) = mm {
                        for span in &plan.spans {
                            let begin = span.start.max(stage.start);
                            let end = (span.start + span.n_tokens).min(prompt.len());
                            if begin < end {
                                hidden[(begin - stage.start) * ne..(end - stage.start) * ne]
                                    .copy_from_slice(
                                        &span.embeds
                                            [(begin - span.start) * ne..(end - span.start) * ne],
                                    );
                            }
                        }
                    }
                    be.upload(io.hidden.as_ref(), bytemuck::cast_slice(&hidden))
                        .map_err(|e| anyhow!("{e}"))?;
                }
            } else if block.is_none() {
                let inputs = std::iter::once(stage.input.as_ref())
                    .chain(stage.peers.iter().map(|peer| peer.input.as_ref()))
                    .map(|frame| frame.ok_or_else(|| anyhow!("stage input missing")))
                    .collect::<AResult<Vec<_>>>()?;
                let mut row = 0usize;
                for frame in inputs {
                    let residual_bytes = frame.rows() * ne * 4;
                    if let Some(ticket) = frame.device_ticket() {
                        let transfer = stage.transfer.as_ref().ok_or_else(|| {
                            anyhow!("device activation has no receiving endpoint")
                        })?;
                        let receiver = transfer
                            .link
                            .inbound
                            .as_ref()
                            .ok_or_else(|| anyhow!("device activation link is absent"))?;
                        let mut parts = vec![(io.hidden.as_ref(), row * ne * 4, residual_bytes)];
                        if let Some(wide) = &io.wide {
                            parts.push((
                                wide.as_ref(),
                                row * c.hc_mult * ne * 4,
                                frame.rows() * c.hc_mult * ne * 4,
                            ));
                        }
                        let _ = receiver;
                        if let Some(pre) = &io.hc_pre {
                            parts.push((
                                pre.as_ref(),
                                row * c.hc_mult * 4,
                                frame.rows() * c.hc_mult * 4,
                            ));
                        }
                        activation_imports.push((ticket.clone(), parts));
                    } else {
                        be.upload_range(
                            io.hidden.as_ref(),
                            row * ne * 4,
                            bytemuck::cast_slice(frame.residual()),
                        )
                        .map_err(|e| anyhow!("{e}"))?;
                        if let Some(wide) = &io.wide {
                            be.upload_range(
                                wide.as_ref(),
                                row * c.hc_mult * ne * 4,
                                bytemuck::cast_slice(
                                    &frame
                                        .wide_residual()
                                        .ok_or_else(|| anyhow!("HC stage input missing"))?
                                        [..frame.rows() * c.hc_mult * ne],
                                ),
                            )
                            .map_err(|e| anyhow!("{e}"))?;
                            if let Some(pre) = &io.hc_pre {
                                let values = frame.wide_residual().unwrap();
                                be.upload_range(
                                    pre.as_ref(),
                                    row * c.hc_mult * 4,
                                    bytemuck::cast_slice(&values[frame.rows() * c.hc_mult * ne..]),
                                )
                                .map_err(|e| anyhow!("stage HC pre input: {e}"))?;
                            }
                        }
                    }
                    row += frame.rows();
                }
            }
            stage_measure.mark("stage_activation_input");
            // Submit CPU work before preparing or executing L0. Only its dependent stage waits.
            let mut ple_ticket = if io.ple.is_some() {
                let worker = ple_worker
                    .as_ref()
                    .ok_or_else(|| anyhow!("stage PLE worker missing"))?;
                // Use the same source-sorted gather as normal Prefill and independent Decode.
                // Per-token jobs serialize the worker channel before any device work can start,
                // repeat table reads/dequantization and retain one output allocation per row.
                Some(if c.deepseek41.is_some() {
                    anyhow::ensure!(
                        lanes == 1,
                        "V4.1 independent lookup rows are not yet qualified"
                    );
                    submit_model_lookup(worker, c, prompt, stage.start, stage.rows, mm)?
                } else if independent {
                    worker.submit_batch(
                        std::iter::once((prompt, stage.start)).chain(
                            stage
                                .peers
                                .iter()
                                .map(|peer| (peer.history, peer.history.len() - 1)),
                        ),
                        c.ple_ngram_size,
                    )?
                } else {
                    worker.submit_range(prompt, stage.start, stage.rows, c.ple_ngram_size)?
                })
            } else {
                None
            };
            if stage_gpu_penalties {
                let owners = std::iter::once(
                    kbufs[stage.first].as_ref() as *const dyn Buffer as *const () as usize
                )
                .chain(stage.peers.iter().map(|peer| {
                    peer.state.kbufs[stage.first].as_ref() as *const dyn Buffer as *const ()
                        as usize
                }))
                .collect::<Vec<_>>();
                let continuing = io.penalties.as_ref().is_some_and(|cached| {
                    cached.owners == owners && cached.next_positions == positions
                });
                if !continuing {
                    let penalties = std::iter::once(stage.sampler.penalties())
                        .chain(stage.peers.iter().map(|peer| peer.sampler.penalties()))
                        .collect::<Vec<_>>();
                    io.penalties = Some(StagePenalties {
                        buffers: GpuPenaltyBuffers::new(be, c.vocab, &penalties)?,
                        owners,
                        next_positions: Vec::new(),
                    });
                }
                let cached = io.penalties.as_mut().unwrap();
                let penalties = std::iter::once(stage.sampler.penalties())
                    .chain(stage.peers.iter().map(|peer| peer.sampler.penalties()));
                cached.buffers.upload(
                    be,
                    penalties.enumerate().map(|(lane, penalty)| {
                        GpuPenaltyBuffers::control_row(
                            penalty,
                            continuing.then_some(tokens[lane]),
                            lane,
                        )
                    }),
                )?;
                cached.next_positions = positions.iter().map(|position| position + 1).collect();
            }
            let full_graph = stage.decode
                && stage.rows == 1
                && resident_full_graph_decode(
                    c,
                    ec,
                    be.name(),
                    lanes,
                    0,
                    false,
                    position_plans.iter().any(Option::is_some),
                    positions.iter().copied().max().unwrap_or(0) + 1,
                );
            let split_ple = first && io.ple.is_some() && stage.end > 1 && !full_graph;
            stage_measure.mark("stage_penalties_ple_submit");
            // The first layer may be recurrent: growing an Attention plane later in the interval
            // need not replace that layer's buffers. Include committed KV depth in the owner key so
            // even a record-once dense tape is rebuilt at segment growth, not just resident prefixes.
            let owners = [
                kbufs[stage.first].as_ref() as *const dyn Buffer as *const () as usize,
                vbufs[stage.first].as_ref() as *const dyn Buffer as *const () as usize,
                segmented_kv.committed_tokens,
            ]
            .into_iter()
            .chain(stage.peers.iter().flat_map(|peer| {
                [
                    peer.state.kbufs[stage.first].as_ref() as *const dyn Buffer as *const ()
                        as usize,
                    peer.state.vbufs[stage.first].as_ref() as *const dyn Buffer as *const ()
                        as usize,
                    peer.state.segmented_kv.committed_tokens,
                ]
            }))
            .collect::<Vec<_>>();
            let matches = |prepared: &StagePrepared| {
                prepared.layers == (stage.first..stage.end)
                    && prepared.kv_position_offset == mrope_positions.as_deref().map_or(0, |table| {
                        mrope_kv_position_offset(table, positions[0]).expect("validated stage position")
                    })
                    // A one-row multimodal Prefill can cross between plain and 4D RoPE.
                    // Decode is ordinary text and keeps its fixed offset and replay tape.
                    && (stage.decode || mm.is_none() || prepared.positions == positions)
                    && prepared.accumulator_shape
                        == block.as_ref().map(|b| (b.rows, step.rows.start))
                    && prepared.sample == sample
                    && prepared.decode == stage.decode
                    && prepared.argmax == stage_argmax
                    && prepared.stochastic == stage_stochastic
                    && prepared.sampling == stage_sampling
                    && prepared.penalize == stage_gpu_penalties
                    && prepared.first.is_some() == split_ple
            };
            let prepare = |positions: &[usize]| -> AResult<StagePrepared> {
                let spans = independent.then(|| {
                    positions
                        .iter()
                        .enumerate()
                        .map(|(row, &position)| SequenceSpan {
                            row_start: row as u32,
                            rows: 1,
                            start_pos: position as u32,
                        })
                        .collect::<Vec<_>>()
                });
                let first = if split_ple {
                    let (graph, handles) = build(
                        rows,
                        positions[0],
                        0,
                        false,
                        None,
                        false,
                        false,
                        false,
                        false,
                        use_ids,
                        false,
                        independent,
                        spans.as_deref(),
                        Some(0..1),
                    );
                    let plan = be
                        .compile(&graph)
                        .map_err(|e| anyhow!("device L0 compile: {e}"))?;
                    plan.prepare()
                        .map_err(|e| anyhow!("device L0 prepare: {e}"))?;
                    Some((plan, handles))
                } else {
                    None
                };
                let (mut graph, handles) = build(
                    rows,
                    positions[0],
                    if sample { lanes } else { 0 },
                    false,
                    None,
                    false,
                    false,
                    stage_argmax,
                    stage_stochastic,
                    use_ids && !split_ple,
                    false,
                    independent,
                    spans.as_deref(),
                    Some(if split_ple { 1 } else { stage.first }..stage.end),
                );
                if stage.rows > 1 {
                    graph.prefill_runtime_reserve_bytes = stage.prefill_reserve;
                }
                let accumulator = block.as_ref().map(|block| {
                    block.attach(
                        &mut graph,
                        handles.hidden,
                        handles.qwen_wide,
                        step.rows.clone(),
                        stage.first != 0,
                        !last,
                    )
                });
                let plan = be
                    .compile(&graph)
                    .map_err(|e| anyhow!("device compile: {e}"))?;
                plan.prepare().map_err(|e| anyhow!("device prepare: {e}"))?;
                Ok(StagePrepared {
                    layers: stage.first..stage.end,
                    accumulator,
                    accumulator_shape: block.as_ref().map(|b| (b.rows, step.rows.start)),
                    decode: stage.decode,
                    next_position: positions[0],
                    positions: positions.to_vec(),
                    kv_position_offset: graph.decode_kv_position_offset,
                    owners: owners.clone(),
                    sample,
                    argmax: stage_argmax,
                    stochastic: stage_stochastic,
                    sampling: stage_sampling,
                    penalize: stage_gpu_penalties,
                    plan,
                    handles,
                    first,
                })
            };
            let retarget = |prepared: &mut StagePrepared, positions: &[usize]| -> AResult<bool> {
                if !matches(prepared) {
                    return Ok(false);
                }
                // Do not invalidate an already-recorded next-step packet for delta == 0.
                if prepared.positions == positions && prepared.owners == owners {
                    return Ok(true);
                }
                if independent || rows == 1 {
                    let first_ready = match prepared.first.as_mut() {
                        Some((plan, _)) => plan.retarget_independent_decode(positions)?,
                        None => true,
                    };
                    if first_ready && prepared.plan.retarget_independent_decode(positions)? {
                        prepared.positions = positions.to_vec();
                        prepared.owners = owners.clone();
                        return Ok(true);
                    }
                }
                if !independent
                    && rows == 1
                    && prepared.owners == owners
                    && prepared.next_position == positions[0]
                    && prepared.plan.dynamic_positions()
                    && prepared
                        .first
                        .as_ref()
                        .is_none_or(|(plan, _)| plan.dynamic_positions())
                {
                    return Ok(true);
                }
                Ok(false)
            };
            let next_ready = io.next.as_ref().is_some_and(|next| {
                matches(next) && next.owners == owners && next.positions == positions
            });
            let mut recycle = None;
            let reusable = if next_ready {
                recycle = io.prepared.take();
                io.prepared = io.next.take();
                true
            } else {
                io.next.take();
                match io.prepared.as_mut() {
                    Some(prepared) => retarget(prepared, &positions)?,
                    None => false,
                }
            };
            stage_measure.reused(reusable);
            if !reusable {
                recycle = io.prepared.take();
                // A changed packed-cache shape or owner retires obsolete scratch before
                // replacement; ordinary one-row graphs retarget across group boundaries.
                if c.deepseek41.is_some() {
                    drop(recycle.take());
                }
                io.prepared = Some(prepare(&positions)?);
            }
            // A future packet only records commands. Slot/position/resource guards still authorize
            // its eventual use, after ACK, activation delivery and any required KV growth.
            let next_positions = positions
                .iter()
                .map(|p| p.checked_add(1))
                .collect::<Option<Vec<_>>>();
            let committed = std::iter::once(if segmented_kv.enabled {
                segmented_kv.committed_tokens
            } else {
                max_ctx
            })
            .chain(stage.peers.iter().map(|peer| {
                if peer.state.segmented_kv.enabled {
                    peer.state.segmented_kv.committed_tokens
                } else {
                    peer.state.max_ctx
                }
            }))
            .collect::<Vec<_>>();
            let command_ahead = stage.decode
                && stage.rows == 1
                && ec.device.decode_prepare_ahead
                && ec.device.decode_command_ahead
                && be.supports_async_compile()
                && be.supports_execution_lookahead()
                && !io.prepared.as_ref().unwrap().plan.dynamic_positions();
            if let Some(next_positions) = next_positions.filter(|next| {
                command_ahead
                    && next
                        .iter()
                        .zip(&committed)
                        .all(|(&position, &depth)| position < depth)
            }) {
                let future = (|| -> AResult<StagePrepared> {
                    if let Some(mut previous) = recycle.take() {
                        if retarget(&mut previous, &next_positions)? {
                            return Ok(previous);
                        }
                    }
                    prepare(&next_positions)
                })();
                // An unused next-step error cannot invalidate the current result/EOS. A required
                // next step prepares normally and reports its own error before execution.
                match future {
                    Ok(future) => io.next = Some(future),
                    Err(error) => {
                        tracing::debug!(%error, "optional device Decode preparation unavailable")
                    }
                }
            }
            let prepared = io.prepared.as_mut().expect("stage plan prepared");
            stage_measure.mark("stage_graph_compile");
            if stage_stochastic {
                let mut uniforms = vec![0f32; 64.max(lanes)];
                let slot = if prepared.plan.dynamic_positions() {
                    stage.start & 63
                } else {
                    0
                };
                uniforms[slot] = stage.sampler.next_uniform();
                for (lane, peer) in stage.peers.iter_mut().enumerate() {
                    uniforms[lane + 1] = peer.sampler.next_uniform();
                }
                be.upload(io.uniforms.as_ref(), bytemuck::cast_slice(&uniforms))
                    .map_err(|e| anyhow!("{e}"))?;
            }
            let bind = |handles: &DecodeHandles| {
                let mut bindings = Bindings::new();
                bindings.bind(handles.hidden, io.hidden.as_ref());
                bindings.bind(handles.positions, io.positions.as_ref());
                if let Some(id) = handles.image_rows {
                    bindings.bind(id, io.positions4.as_ref());
                }
                if let (Some(id), Some(buffer)) = (handles.hc_pre_input, io.hc_pre.as_ref()) {
                    bindings.bind(id, buffer.as_ref());
                }
                if let Some(id) = handles.positions4 {
                    bindings.bind(id, io.positions4.as_ref());
                }
                if let Some(id) = handles.tok_ids {
                    bindings.bind(id, io.tokens.as_ref());
                }
                bind_layer_io(
                    &mut bindings,
                    handles,
                    c.n_layer,
                    rf_buf,
                    yff_buf,
                    kbufs,
                    vbufs,
                    qsa_kbufs,
                    qsa_cbufs,
                    &mrope_history_buf,
                    wbufs,
                    &io.wide,
                    &io.ple,
                    ple_state_buf,
                );
                if independent {
                    if let Some(id) = handles.mrope_history {
                        bindings.bind_rows(
                            id,
                            std::iter::once(
                                mrope_history_buf
                                    .as_deref()
                                    .expect("primary MRoPE cache exists"),
                            )
                            .chain(stage.peers.iter().map(|peer| {
                                peer.mrope_cache
                                    .as_ref()
                                    .expect("peer MRoPE table exists")
                                    .buffer
                                    .as_ref()
                            }))
                            .collect(),
                        );
                    }
                    for layer in stage.first..stage.end {
                        bindings.bind_rows(
                            handles.k_cache[layer],
                            std::iter::once(kbufs[layer].as_ref())
                                .chain(
                                    stage
                                        .peers
                                        .iter()
                                        .map(|peer| peer.state.kbufs[layer].as_ref()),
                                )
                                .collect(),
                        );
                        bindings.bind_rows(
                            handles.v_cache[layer],
                            std::iter::once(vbufs[layer].as_ref())
                                .chain(
                                    stage
                                        .peers
                                        .iter()
                                        .map(|peer| peer.state.vbufs[layer].as_ref()),
                                )
                                .collect(),
                        );
                        for (id, primary, compressed) in [
                            (
                                handles.qsa_k_cache[layer],
                                qsa_kbufs[layer].as_deref(),
                                false,
                            ),
                            (
                                handles.qsa_block_cache[layer],
                                qsa_cbufs[layer].as_deref(),
                                true,
                            ),
                        ] {
                            if let Some(id) = id {
                                let mut buffers = vec![primary.expect("QSA stage cache exists")];
                                for peer in stage.peers.iter() {
                                    buffers.push(
                                        if compressed {
                                            peer.state.qsa_cbufs[layer].as_deref()
                                        } else {
                                            peer.state.qsa_kbufs[layer].as_deref()
                                        }
                                        .expect("peer QSA cache exists"),
                                    );
                                }
                                bindings.bind_rows(id, buffers);
                            }
                        }
                    }
                    if let Some(id) = handles.ple_state {
                        bindings.bind_rows(
                            id,
                            std::iter::once(ple_state_buf.as_deref().expect("PLE state exists"))
                                .chain(stage.peers.iter().map(|peer| {
                                    peer.state
                                        .ple_state_buf
                                        .as_deref()
                                        .expect("peer PLE state exists")
                                }))
                                .collect(),
                        );
                    }
                }
                if let Some(id) = handles.logits {
                    bindings.bind(id, io.logits.as_ref());
                }
                if let Some(id) = handles.tok_id {
                    bindings.bind(id, io.id_out.as_ref());
                }
                if let Some(id) = handles.u_in {
                    bindings.bind(id, io.uniforms.as_ref());
                }
                if stage_gpu_penalties {
                    io.penalties
                        .as_ref()
                        .unwrap()
                        .buffers
                        .bind(&mut bindings, handles);
                }
                bindings
            };
            let mut main_bindings = bind(&prepared.handles);
            if let (Some(block), Some(handles)) = (&block, prepared.accumulator) {
                block.bind(&mut main_bindings, handles);
            }
            let first_bindings = prepared.first.as_ref().map(|(_, handles)| bind(handles));
            let future = io.next.as_ref().map(|next| {
                (
                    next,
                    bind(&next.handles),
                    next.first.as_ref().map(|(_, handles)| bind(handles)),
                )
            });
            let row_len = model_lookup_width(c);
            let mut upload_ple = || -> infr_core::error::Result<()> {
                if let Some(buffer) = &io.ple {
                    let wait_trace = infr_core::timeline::span("stage_PLE_wait");
                    let values = ple_ticket
                        .take()
                        .ok_or_else(|| {
                            infr_core::error::Error::Backend(
                                "stage PLE input consumed twice".into(),
                            )
                        })?
                        .wait()
                        .map_err(|e| infr_core::error::Error::Backend(e.to_string()))?;
                    if values.len() != rows * row_len {
                        return Err(infr_core::error::Error::Backend(
                            "invalid stage PLE row batch".into(),
                        ));
                    }
                    drop(wait_trace);
                    let _upload = infr_core::timeline::span("stage_PLE_upload");
                    be.upload(buffer.as_ref(), bytemuck::cast_slice(values.as_slice()))?;
                }
                Ok(())
            };
            let mut activation_writes = Vec::new();
            if !last && stage.rows == 1 && block.is_none() {
                if let Some(transfer) = &stage.transfer {
                    if let Some(sender) = &transfer.link.outbound {
                        for lane in 0..lanes {
                            let mut parts = vec![(io.hidden.as_ref(), lane * ne * 4, ne * 4)];
                            if let Some(wide) = &io.wide {
                                parts.push((
                                    wide.as_ref(),
                                    lane * c.hc_mult * ne * 4,
                                    c.hc_mult * ne * 4,
                                ));
                            }
                            if let Some(pre) = &io.hc_pre {
                                parts.push((pre.as_ref(), lane * c.hc_mult * 4, c.hc_mult * 4));
                            }
                            let sequence = transfer
                                .link
                                .sequence
                                .fetch_update(
                                    std::sync::atomic::Ordering::Relaxed,
                                    std::sync::atomic::Ordering::Relaxed,
                                    |n| n.checked_add(1),
                                )
                                .map_err(|_| anyhow!("activation sequence exhausted"))?;
                            activation_writes.push(infr_vulkan::activation_link::ActivationWrite {
                                sender,
                                sequence,
                                parts,
                            });
                        }
                    }
                }
            }
            stage_measure.mark("stage_bindings");
            let mut execute = || -> infr_core::error::Result<()> {
                let first = prepared
                    .first
                    .as_ref()
                    .zip(first_bindings.as_ref())
                    .map(|((plan, _), bindings)| ExecutionStage::new(plan.as_ref(), bindings));
                let input_stage = usize::from(first.is_some());
                let future_stages = future.as_ref().map(|(next, main, first)| {
                    let mut stages = Vec::with_capacity(2);
                    if let Some(((plan, _), bindings)) = next.first.as_ref().zip(first.as_ref()) {
                        stages.push(ExecutionStage::new(plan.as_ref(), bindings));
                    }
                    stages.push(ExecutionStage::new(next.plan.as_ref(), main));
                    stages
                });
                let next = future.as_ref().map(|(next, bindings, _)| {
                    (next.plan.as_ref(), bindings, next.positions.as_slice())
                });
                let next_stages = future_stages
                    .as_deref()
                    .zip(future.as_ref())
                    .map(|(stages, (next, _, _))| ExecutionLookahead::new(stages, &next.positions));
                let independent_inputs = prepared.handles.ple_embd.into_iter().collect::<Vec<_>>();
                let mut main = ExecutionStage::new(prepared.plan.as_ref(), &main_bindings);
                if first.is_some() && !independent_inputs.is_empty() {
                    main = main.with_independent_host_inputs(&independent_inputs);
                }
                execute_decode_stages(
                    be,
                    decode_stages_enabled(be, false),
                    first,
                    main,
                    &mut |index| {
                        if index == input_stage {
                            upload_ple()?;
                        }
                        Ok(())
                    },
                    next,
                    next_stages,
                )
            };
            let outgoing_tickets = if let Some(transfer) = &stage.transfer {
                let reads = activation_imports
                    .iter()
                    .map(|(ticket, parts)| {
                        Ok(infr_vulkan::activation_link::ActivationRead {
                            receiver: transfer
                                .link
                                .inbound
                                .as_ref()
                                .ok_or_else(|| anyhow!("activation receiver absent"))?,
                            ticket,
                            parts: parts.clone(),
                        })
                    })
                    .collect::<AResult<Vec<_>>>()?;
                infr_vulkan::activation_link::execute_activation_batch(
                    transfer.backend,
                    &reads,
                    &activation_writes,
                    execute,
                )
                .map_err(|e| anyhow!("stage activation execution: {e}"))?
                .1
            } else {
                execute().map_err(|e| anyhow!("stage execution: {e}"))?;
                Vec::new()
            };
            drop(activation_writes);
            drop(activation_imports);
            prepared.next_position = stage.start + stage.rows;
            stage_measure.mark("stage_backend_execute");
            if !final_step {
                continue;
            }
            let output_rows = block.as_ref().map_or(rows, |b| b.rows);
            let output_hidden = block
                .as_ref()
                .map_or(io.hidden.as_ref(), |b| b.hidden.as_ref());
            let output_wide = block
                .as_ref()
                .map_or(io.wide.as_deref(), |b| b.wide.as_deref());
            let mut outputs = Vec::with_capacity(lanes);
            if last && sample {
                let mut sampled_ids = vec![0u32; lanes];
                if stage_argmax || stage_stochastic {
                    be.download(
                        io.id_out.as_ref(),
                        bytemuck::cast_slice_mut(&mut sampled_ids),
                    )
                    .map_err(|e| anyhow!("stage tokens: {e}"))?;
                }
                for lane in 0..lanes {
                    let (history, position, sampler, reasoning, host_selector) = if lane == 0 {
                        (
                            prompt,
                            stage.start,
                            &mut *stage.sampler,
                            &mut *stage.reasoning,
                            stage.host_selector,
                        )
                    } else {
                        let peer = &mut stage.peers[lane - 1];
                        (
                            peer.history,
                            positions[lane],
                            &mut *peer.sampler,
                            &mut *peer.reasoning,
                            peer.host_selector.as_deref(),
                        )
                    };
                    let guard = reasoning.get_or_insert_with(|| {
                        crate::sampling::Qwen4ReasoningEosGuard::from_prompt(
                            c,
                            &history[..position],
                        )
                    });
                    for &token in &history[position..] {
                        guard.observe(c, token);
                    }
                    let gpu = stage_argmax || stage_stochastic;
                    let mut token = if gpu {
                        crate::sampling::ensure_sampled_token(
                            sampled_ids[lane],
                            c.vocab,
                            "pipeline GPU sample",
                        )?
                    } else {
                        0
                    };
                    if !gpu || guard.blocks(c, token, ec.sampling.ignore_eos) {
                        let mut logits = vec![0f32; c.vocab];
                        be.download_range(
                            io.logits.as_ref(),
                            lane * c.vocab * 4,
                            bytemuck::cast_slice_mut(&mut logits),
                        )
                        .map_err(|e| anyhow!("stage logits: {e}"))?;
                        crate::sampling::ensure_finite_logits(&logits, "pipeline stage")?;
                        if !ec.sampling.ignore_eos {
                            guard.mask_eos(c, &mut logits);
                        }
                        if let Some(selector) = host_selector {
                            if let Some(token) = selector.select(logits)? {
                                let token = crate::sampling::ensure_sampled_token(
                                    token,
                                    c.vocab,
                                    "host token selection",
                                )?;
                                sampler.observe(token);
                                outputs.push(StagePayload::Token(token));
                            } else {
                                outputs.push(StagePayload::Stopped);
                            }
                            continue;
                        }
                        token = if stage_gpu_penalties {
                            let token = sampler.sample_penalized(&logits);
                            sampler.observe(token);
                            token
                        } else {
                            sampler.sample(&mut logits)
                        };
                    } else {
                        sampler.observe(token);
                    }
                    outputs.push(StagePayload::Token(token));
                }
            } else if last {
                be.sync().map_err(|e| anyhow!("stage prefill fence: {e}"))?;
                outputs.push(StagePayload::Prefilled);
            } else if stage.rows == 1
                && stage
                    .transfer
                    .as_ref()
                    .is_some_and(|transfer| transfer.link.outbound.is_some())
            {
                anyhow::ensure!(
                    outgoing_tickets.len() == lanes,
                    "stage activation ticket count mismatch"
                );
                for ticket in outgoing_tickets {
                    outputs.push(StagePayload::Activations(ActivationFrame::from_device(
                        1,
                        ne,
                        io.wide.as_ref().map(|_| c.stage_sideband_width()),
                        ticket,
                    )?));
                }
            } else if let Some(ring) = stage.outbound.filter(|_| lanes == 1) {
                let wide_len = if c.qwen4exp || c.deepseek4 {
                    output_rows * c.stage_sideband_width()
                } else {
                    0
                };
                let mut frame = ring.acquire_frame(output_rows, ne, wide_len)?;
                be.download(
                    output_hidden,
                    bytemuck::cast_slice_mut(frame.residual_mut()),
                )
                .map_err(|e| anyhow!("stage residual: {e}"))?;
                if let Some(wide) = output_wide {
                    let main_len = output_rows * c.hc_mult * ne;
                    be.download(
                        wide,
                        bytemuck::cast_slice_mut(
                            &mut frame.wide_residual_mut().unwrap()[..main_len],
                        ),
                    )
                    .map_err(|e| anyhow!("stage HC: {e}"))?;
                    if let Some(pre) = &io.hc_pre {
                        be.download(
                            pre.as_ref(),
                            bytemuck::cast_slice_mut(
                                &mut frame.wide_residual_mut().unwrap()[main_len..],
                            ),
                        )
                        .map_err(|e| anyhow!("stage HC pre: {e}"))?;
                    }
                }
                outputs.push(StagePayload::Activations(ActivationFrame::from_host(
                    frame,
                )?));
            } else {
                let mut residual = vec![0f32; output_rows * ne];
                be.download(output_hidden, bytemuck::cast_slice_mut(&mut residual))
                    .map_err(|e| anyhow!("stage residual: {e}"))?;
                let wide = if let Some(wide) = output_wide {
                    let main_len = output_rows * c.hc_mult * ne;
                    let mut values = vec![0f32; output_rows * c.stage_sideband_width()];
                    be.download(wide, bytemuck::cast_slice_mut(&mut values[..main_len]))
                        .map_err(|e| anyhow!("stage HC: {e}"))?;
                    if let Some(pre) = &io.hc_pre {
                        be.download(
                            pre.as_ref(),
                            bytemuck::cast_slice_mut(&mut values[main_len..]),
                        )
                        .map_err(|e| anyhow!("stage HC pre: {e}"))?;
                    }
                    Some(values)
                } else {
                    None
                };
                for lane in 0..lanes {
                    let (begin, end) = if independent {
                        (lane, lane + 1)
                    } else {
                        (0, output_rows)
                    };
                    let hidden = residual[begin * ne..end * ne].to_vec();
                    let hc = wide.as_ref().map(|values| {
                        let mut side =
                            values[begin * c.hc_mult * ne..end * c.hc_mult * ne].to_vec();
                        if c.deepseek41.is_some() {
                            let base = output_rows * c.hc_mult * ne;
                            side.extend_from_slice(
                                &values[base + begin * c.hc_mult..base + end * c.hc_mult],
                            );
                        }
                        side
                    });
                    outputs.push(StagePayload::Activations(ActivationFrame::new(
                        end - begin,
                        ne,
                        hidden,
                        hc,
                    )?));
                }
            }
            stage_measure.mark(if last && sample {
                "stage_sampling_readback"
            } else {
                "stage_activation_publish"
            });
            cached.truncate(logical_start);
            cached.extend_from_slice(&logical_prompt[logical_start..]);
            for peer in stage.peers.iter_mut() {
                peer.state
                    .cached
                    .push(*peer.history.last().expect("validated nonempty peer"));
            }
            let mut outputs = outputs.into_iter();
            *stage.output = outputs.next();
            stage.peer_outputs.extend(outputs);
            if stage.rows > 1 && stage.sample {
                // The final Prefill chunk has published its host activation frame or sampled ID.
                // Other sessions may still be prefilling before Decode is admitted. Keep their KV,
                // not large per-session HC/PLE IO and its recordings, throughout that wait.
                stage.io.take();
                stage_measure.mark("stage_prefill_io_retire");
            }
        }
        stage.first = logical_layers.start;
        stage.end = logical_layers.end;
        stage.start = logical_start;
        stage.rows = logical_rows;
        stage.sample = logical_sample;
        return Ok((Vec::new(), GenStats::default()));
    }

    // ── Phase-2 DiffusionGemma canvas denoise (see `DenoiseReq`'s doc) ───────────────────────
    // ONE forward over the C canvas rows, reusing the session's already-prefilled prompt KV
    // (rows 0..P, P = `denoise_p`). Mirrors the VERIFY early-return below (batched multi-row
    // forward, LM head on every row) but with the canvas embedding/mask/decoder-scalar wiring.
    if let Some(req) = denoise_req {
        if !c.diffusion_gemma {
            return Err(anyhow!(
                "canvas denoise forward: diffusion-gemma models only"
            ));
        }
        // Phase-A/B perf: per-step timing, gated on INFR_PROF_STAGES=1 (stderr, one line/step).
        // Phase A found `sc` was ~85% of every step (the host SC matvec); Phase B moved that
        // in-graph on Vulkan, so `sc` now reports only the (cheap) host prep — embed gather, and
        // the temp_inv premultiply on the gpu_sc path — while `exec` absorbs the SC math itself.
        let time_diffusion = ec.prof.stages;
        let canvas = req.canvas_tokens;
        // Canvas ids index the embedding table (`tok * n_embd`) below — range-check once so an
        // out-of-vocab id is a clean error, not an OOB slice panic.
        validate_token_ids(canvas, c.vocab)?;
        let cc = canvas.len();
        let p = denoise_p;
        if p + cc > max_ctx {
            return Err(anyhow!(
                "denoise: prompt {p} + canvas {cc} exceeds the session KV capacity {max_ctx}"
            ));
        }
        // Phase-B perf: in-graph self-conditioning on Vulkan (see docs/diffusion-gemma.md's
        // Phase-B and the reference's `dg_canvas_embed`) — Phase D widened this to Metal too:
        // `Op::Softmax`'s wide kernel handles the [C, vocab] shape unmodified (a plain grid-stride
        // loop, no row/dim limit) and `sc_embT`'s `DType::F16` weight already flows through
        // Metal's ordinary non-quant `Op::Linear` path (`weight_buf` dequant-caches it to f32 —
        // functionally correct, just not the dedicated native-f16 GEMV a quant weight would get;
        // see `weight_buf`'s VRAM-budget guard for the failure mode if it doesn't fit). CPU alone
        // keeps the Phase-A host path (`diffusion_self_cond` + host weightless norm) below.
        let gpu_sc = matches!(be.name(), "vulkan" | "metal");
        let sc_on = req.sc_logits.is_some();
        // The plan shape only varies with SC on the gpu_sc path (CPU's graph never changes;
        // `sc_on` there is purely a host-side input difference) — see `DenoiseCache::sc`'s doc.
        let plan_sc = gpu_sc && sc_on;
        // Perf (Vulkan only — docs/diffusion-gemma.md's Phase-B "sc round-trip" elimination): a
        // session-persistent ping-pong pair of GPU buffers (`SeamKv::sc_ping`) stands in for
        // `DenoiseCache`'s per-plan `logits_buf`/`sc_logits_buf`. The previous call's LM-head
        // output is ALREADY resident in one of the pair (it's the very buffer that call
        // downloaded from), so this call's self-conditioning softmax reads it directly instead of
        // the host premultiplying and reuploading the whole `[cc, vocab]` array — see `sc_ping`'s
        // doc and `dyn_sc_scale`'s doc on `build`. Metal keeps the original host-premultiply path
        // (unverified hardware, out of scope here); CPU never reaches `plan_sc` at all.
        let use_ping = be.name() == "vulkan";
        let dyn_sc = plan_sc && use_ping;
        if use_ping && sc_ping.is_none() {
            let bytes = cc * c.vocab * 4;
            *sc_ping = Some([
                be.alloc(bytes, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
                be.alloc(bytes, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
            ]);
            *sc_temp_inv_buf = Some(
                be.alloc(4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
            );
            if plan_sc {
                // Defensive seed: this is the FIRST denoise call ever on this slot and it ALREADY
                // wants self-conditioning, so the ping slot we're about to read from is freshly
                // zero-initialized, not real data. Every actual caller (`diffusion_generate`'s
                // `denoise_block`) resets `sc_logits` to `None` at the start of every block, so
                // production traffic never takes this branch past the very first call ever — seed
                // it once from the host slice the caller gave us so a hypothetical caller that
                // DOESN'T reset stays correct too.
                let read_idx = 1 - *sc_ping_write;
                be.upload(
                    sc_ping.as_ref().expect("just allocated")[read_idx].as_ref(),
                    bytemuck::cast_slice(req.sc_logits.expect("plan_sc implies sc_on")),
                )
                .map_err(|e| anyhow!("{e}"))?;
            }
        }

        let t_sc0 = std::time::Instant::now();
        // 1. Canvas embedding: e = embed(tok)·√n_embd. diffusion-gemma is always gemma-family, so
        // `embed_scale` is always √n_embd — computed locally (the "── drive ──" section below
        // defines its own copy for the ordinary decode loop, unreached by this early return). On
        // the gpu_sc path this is ALL of `hidden_host` — the SC add + weightless norm run IN-GRAPH
        // instead (see `build`'s SC subgraph); on CPU it's completed below exactly as Phase A.
        let embed_scale = if gemma { (ne as f32).sqrt() } else { 1.0 };
        let mut hidden_host: Vec<f32> = Vec::with_capacity(cc * ne);
        let token_embd = token_embd.get()?; // host embed gather → materialize the table
        for &tok in canvas {
            let base = tok as usize * ne;
            hidden_host.extend(token_embd[base..base + ne].iter().map(|&x| x * embed_scale));
        }
        // Per-step host-premultiplied previous canvas logits for the Metal `gpu_sc` path — `Some`
        // only when `plan_sc && !dyn_sc` (populated below); declared here so it outlives the
        // upload further down. Vulkan's `dyn_sc` path never populates this — see `use_ping`'s doc.
        let mut sc_logits_host: Option<Vec<f32>> = None;
        if let Some(sc_logits) = req.sc_logits {
            // Perf slice 3: on the Vulkan `dyn_sc` ping path the VALUES here are never read (the
            // previous step's raw logits are already GPU-resident in `sc_ping` — see `use_ping`'s
            // doc), so `sc_logits` may be a placeholder slice when the GPU reducer produced the
            // previous step's outcome (no full `[C,vocab]` host buffer to hand back). Only
            // enforce the real shape where the values actually get read below.
            if !dyn_sc && sc_logits.len() != cc * c.vocab {
                return Err(anyhow!(
                    "denoise: sc_logits length {} != {cc}*{} (canvas rows * vocab)",
                    sc_logits.len(),
                    c.vocab
                ));
            }
            if gpu_sc {
                if !dyn_sc {
                    // Premultiply by temp_inv on the HOST (one pass over cc*vocab floats,
                    // threaded) so the in-graph `Op::Softmax`'s `scale` stays a CONSTANT 1.0
                    // across steps whose temp_inv legitimately changes — see `sc_logits_in`'s doc
                    // in `build`. Metal only now: Vulkan's `dyn_sc` path skips this entirely (the
                    // previous step's RAW logits are already GPU-resident in `sc_ping` and the
                    // scale rides `sc_temp_inv_buf` instead — see the bind section below).
                    use rayon::prelude::*;
                    let mut scaled = vec![0f32; sc_logits.len()];
                    scaled
                        .par_iter_mut()
                        .zip(sc_logits.par_iter())
                        .for_each(|(d, &s)| *d = s * req.temp_inv);
                    sc_logits_host = Some(scaled);
                }
            } else {
                // Phase-A host path (CPU only now), unchanged.
                // Phase-A perf: dequantize the self-cond MLP weights ONCE per session, not once
                // per call — `diffusion_self_cond` used to re-run four `load_tensor_dequant`s
                // every step.
                if self_cond_w.is_none() {
                    let (pre_norm, _) = crate::load_tensor_dequant(g, "self_cond_pre_norm.weight")?;
                    let (gate_w, _) = crate::load_tensor_dequant(g, "self_cond_gate.weight")?; // [nff, ne]
                    let (up_w, _) = crate::load_tensor_dequant(g, "self_cond_up.weight")?; // [nff, ne]
                    let (down_w, _) = crate::load_tensor_dequant(g, "self_cond_down.weight")?; // [ne, nff]
                                                                                               // One-time f16 conversion of the embedding table (see `SelfCondWeights::emb16`).
                    let mut emb16 = vec![0u16; token_embd.len()];
                    {
                        use rayon::prelude::*;
                        emb16
                            .par_chunks_mut(1 << 16)
                            .zip(token_embd.par_chunks(1 << 16))
                            .for_each(|(dst, src)| {
                                for (d, &v) in dst.iter_mut().zip(src) {
                                    *d = half::f16::from_f32(v).to_bits();
                                }
                            });
                    }
                    *self_cond_w = Some(std::sync::Arc::new(SelfCondWeights {
                        pre_norm,
                        gate_w,
                        up_w,
                        down_w,
                        emb16,
                    }));
                }
                let scw = self_cond_w.as_ref().expect("just populated above");
                let sc_sig = diffusion_self_cond(scw, c, sc_logits, req.temp_inv, cc)?;
                for (h, s) in hidden_host.iter_mut().zip(sc_sig.iter()) {
                    *h += s;
                }
            }
        }
        if !gpu_sc {
            // Phase-A host weightless canvas-embed norm (CPU only now — the gpu_sc path applies
            // this IN-GRAPH for both the sc-on and no-sc plans, see `build`).
            for row in hidden_host.chunks_mut(ne) {
                let ms: f32 = row.iter().map(|&x| x * x).sum::<f32>() / ne as f32;
                let inv = 1.0 / (ms + c.rms_eps).sqrt();
                for v in row.iter_mut() {
                    *v *= inv;
                }
            }
        }
        let sc_secs = t_sc0.elapsed().as_secs_f64();
        let dn_positions: Vec<i32> = (p as i32..(p + cc) as i32).collect();

        // Phase-A/B perf: cache the compiled plan + its staging buffers across denoise() calls,
        // keyed by (cc, p, sc) — see `DenoiseCache`'s doc. A hit skips `build`+`compile`+N `alloc`s
        // entirely; a miss (first call, a block boundary, a resized canvas, or an SC on/off
        // transition on the gpu_sc path) rebuilds once and the NEXT call on this key hits.
        let t_build0 = std::time::Instant::now();
        let stale = match denoise_cache {
            Some(dcache) => dcache.cc != cc || dcache.p != p || dcache.sc != plan_sc,
            None => true,
        };
        if stale {
            // 2/3/4. Per-layer forward: the decoder-scalar / Canvas-mask denoise variant of
            // `build`; 5. logits over ALL C rows (logits_rows = cc).
            let (dg, dh) = build(
                cc,
                p,
                cc,
                true,
                if gpu_sc { Some(plan_sc) } else { None },
                dyn_sc,
                false, // MTP h-tap: diffusion-gemma denoise never taps
                false, // gpu_argmax: denoise samples via the EB reducer, not Op::Argmax
                false, // gpu_sample: same
                false, // use_ids: the canvas rows are soft-embeds, not token ids
                false, // mtp_verify: DG denoise is never an MTP-verify batch
                false, // independent_rows: one session with several sequence rows
                None,  // independent spans
                None,  // span: the whole model in one graph
            );
            let plan = be.compile(&dg).map_err(|e| anyhow!("{e}"))?;
            let hidden_buf = be
                .alloc(cc * ne * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?;
            let pos_buf = be
                .alloc(cc * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?;
            // Vulkan: the output lives in the session-level `sc_ping` pair instead (see its doc)
            // — no per-plan logits_buf to allocate. Metal/CPU keep the original per-plan buffer.
            let logits_buf = if use_ping {
                None
            } else {
                Some(
                    be.alloc(cc * c.vocab * 4, BufferUsage::Staging)
                        .map_err(|e| anyhow!("{e}"))?,
                )
            };
            let sc_logits_buf = if plan_sc && !dyn_sc {
                Some(
                    be.alloc(cc * c.vocab * 4, BufferUsage::Staging)
                        .map_err(|e| anyhow!("{e}"))?,
                )
            } else {
                None
            };
            *denoise_cache = Some(DenoiseCache {
                cc,
                p,
                sc: plan_sc,
                plan,
                dh,
                hidden_buf,
                pos_buf,
                logits_buf,
                sc_logits_buf,
            });
        }
        let build_secs = t_build0.elapsed().as_secs_f64();

        // Phase-B perf: ensure the one-time SC soft-embedding weight (Vulkan + SC only) — lazy,
        // built ONCE per session (shared across forked slots — see `SeamKv::sc_embt`) from the
        // already-dequantized `token_embd`.
        if plan_sc && sc_embt.is_none() {
            let t_embt0 = std::time::Instant::now();
            *sc_embt = Some(build_sc_embt(be, token_embd, ne, c.vocab)?);
            tracing::info!(
                "[diffusion denoise] built the SC soft-embedding weight ({:.0} MiB) in {:.2}s",
                (ne * c.vocab * 2) as f64 / (1u64 << 20) as f64,
                t_embt0.elapsed().as_secs_f64()
            );
        }

        let dcache = denoise_cache.as_ref().expect("just ensured present above");

        be.upload(
            dcache.hidden_buf.as_ref(),
            bytemuck::cast_slice(&hidden_host),
        )
        .map_err(|e| anyhow!("{e}"))?;
        be.upload(dcache.pos_buf.as_ref(), bytemuck::cast_slice(&dn_positions))
            .map_err(|e| anyhow!("{e}"))?;
        let mut db = Bindings::new();
        db.bind(dcache.dh.hidden, dcache.hidden_buf.as_ref());
        db.bind(dcache.dh.positions, dcache.pos_buf.as_ref());
        bind_layer_io(
            &mut db,
            &dcache.dh,
            c.n_layer,
            rf_buf,
            yff_buf,
            &kbufs[..],
            &vbufs[..],
            &qsa_kbufs[..],
            &qsa_cbufs[..],
            &mrope_history_buf,
            &wbufs[..],
            qwen_wide_buf,
            ple_embd_buf,
            ple_state_buf,
        );
        if plan_sc {
            if dyn_sc {
                // Vulkan perf: the SC input is the OTHER ping slot (this call's write target is
                // the opposite one — see `sc_ping`'s doc) — already GPU-resident, no upload. Only
                // the 4-byte temp_inv scalar moves host->device this step.
                let ping = sc_ping.as_ref().expect("allocated above");
                let read_idx = 1 - *sc_ping_write;
                let temp_inv_buf = sc_temp_inv_buf.as_ref().expect("allocated above");
                be.upload(temp_inv_buf.as_ref(), &req.temp_inv.to_le_bytes())
                    .map_err(|e| anyhow!("{e}"))?;
                db.bind(
                    dcache
                        .dh
                        .sc_logits
                        .expect("plan_sc plan declares sc_logits"),
                    ping[read_idx].as_ref(),
                );
                db.bind(
                    dcache.dh.temp_inv.expect("dyn_sc plan declares temp_inv"),
                    temp_inv_buf.as_ref(),
                );
            } else {
                // Metal: original host-premultiply-and-upload path, unchanged.
                let sc_logits_host = sc_logits_host
                    .as_ref()
                    .expect("plan_sc && !dyn_sc implies sc_logits_host is Some");
                let sc_logits_buf = dcache
                    .sc_logits_buf
                    .as_ref()
                    .expect("plan_sc && !dyn_sc plan always allocates sc_logits_buf");
                be.upload(sc_logits_buf.as_ref(), bytemuck::cast_slice(sc_logits_host))
                    .map_err(|e| anyhow!("{e}"))?;
                db.bind(
                    dcache
                        .dh
                        .sc_logits
                        .expect("plan_sc plan declares sc_logits"),
                    sc_logits_buf.as_ref(),
                );
            }
            db.bind(
                dcache.dh.sc_embt.expect("plan_sc plan declares sc_embt"),
                sc_embt.as_ref().expect("ensured present above").as_ref(),
            );
        }
        // Vulkan: the ping slot THIS call writes into — the opposite of the one just bound above
        // as SC input (when `plan_sc`), or simply the current write slot on a non-SC step. Metal/
        // CPU keep the per-plan `logits_buf`.
        let logits_out_buf: &dyn Buffer = if use_ping {
            sc_ping.as_ref().expect("allocated above")[*sc_ping_write].as_ref()
        } else {
            dcache
                .logits_buf
                .as_ref()
                .expect("non-ping path always allocates logits_buf")
                .as_ref()
        };
        db.bind(
            dcache.dh.logits.expect("denoise build has logits"),
            logits_out_buf,
        );
        let t_exec0 = std::time::Instant::now();
        be.execute(dcache.plan.as_ref(), &db)
            .map_err(|e| anyhow!("{e}"))?;
        let exec_secs = t_exec0.elapsed().as_secs_f64();

        let t_dl0 = std::time::Instant::now();
        // Perf slice 3 (docs/diffusion-gemma.md): try the GPU entropy-bound sampler reducer on
        // THIS step's freshly-written logits before falling back to the full `[cc, vocab]`
        // download — see `EbReduced`'s doc. `req.u` is `None` for CPU/Metal (they never reach
        // this branch's Vulkan-only `use_ping` path anyway) and for Vulkan callers that opt out.
        let mut reduced_now: Option<EbReduced> = None;
        if let Some(u_host) = req.u {
            if u_host.len() != cc {
                return Err(anyhow!(
                    "denoise: u length {} != {cc} (canvas rows)",
                    u_host.len()
                ));
            }
            let u_buf = be
                .alloc(cc * 4, BufferUsage::Staging)
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(u_buf.as_ref(), bytemuck::cast_slice(u_host))
                .map_err(|e| anyhow!("{e}"))?;
            let argmax_buf = be
                .alloc(cc * 4, BufferUsage::Readback)
                .map_err(|e| anyhow!("{e}"))?;
            let entropy_buf = be
                .alloc(cc * 4, BufferUsage::Readback)
                .map_err(|e| anyhow!("{e}"))?;
            let sampled_buf = be
                .alloc(cc * 4, BufferUsage::Readback)
                .map_err(|e| anyhow!("{e}"))?;
            let ok = be
                .eb_sample_reduce(
                    logits_out_buf,
                    u_buf.as_ref(),
                    cc,
                    c.vocab,
                    req.sample_temp_inv,
                    argmax_buf.as_ref(),
                    entropy_buf.as_ref(),
                    sampled_buf.as_ref(),
                )
                .map_err(|e| anyhow!("{e}"))?;
            if ok {
                let mut argmax = vec![0u32; cc];
                be.download(argmax_buf.as_ref(), bytemuck::cast_slice_mut(&mut argmax))
                    .map_err(|e| anyhow!("{e}"))?;
                let mut entropy = vec![0f32; cc];
                be.download(entropy_buf.as_ref(), bytemuck::cast_slice_mut(&mut entropy))
                    .map_err(|e| anyhow!("{e}"))?;
                let mut sampled = vec![0u32; cc];
                be.download(sampled_buf.as_ref(), bytemuck::cast_slice_mut(&mut sampled))
                    .map_err(|e| anyhow!("{e}"))?;
                reduced_now = Some(EbReduced {
                    argmax,
                    entropy,
                    sampled,
                });
            }
        }
        if reduced_now.is_none() {
            req.out_logits.resize(cc * c.vocab, 0.0);
            be.download(logits_out_buf, bytemuck::cast_slice_mut(req.out_logits))
                .map_err(|e| anyhow!("{e}"))?;
        }
        *req.reduced = reduced_now;
        let dl_secs = t_dl0.elapsed().as_secs_f64();
        // Vulkan: flip which ping slot is "write" vs "read" for the NEXT call — this call's output
        // (just downloaded above) becomes the next call's self-conditioning input, already
        // GPU-resident (see `sc_ping`'s doc).
        if use_ping {
            *sc_ping_write = 1 - *sc_ping_write;
        }
        if time_diffusion {
            tracing::info!(
                "[diffusion denoise] sc={sc_secs:.3}s build={build_secs:.3}s exec={exec_secs:.3}s dl={dl_secs:.3}s total={:.3}s",
                sc_secs + build_secs + exec_secs + dl_secs,
            );
        }
        // `cached`/`start` were left untouched above (the canvas isn't part of the prompt/gen
        // token stream) — the prompt-KV rows 0..P stay exactly as the prior prefill call left
        // them, so the NEXT denoise call (same or different canvas) re-overwrites rows P..P+C
        // again, and a later real prefill still resumes from P.
        return Ok((
            Vec::new(),
            GenStats {
                n_prompt: 0,
                n_cached: 0,
                prompt_secs: sc_secs + build_secs + exec_secs + dl_secs,
                n_gen: 0,
                decode_secs: 0.0,
            },
        ));
    }

    // ── speculative VERIFY ──────────────────────────────────────────────────────────
    // One batched forward over the un-cached suffix with the LM head on every VERIFY row. Qwen3.8
    // prompt prime uses the same trunk path but requests only the frontier logits while retaining
    // every hidden row for detached-head catch-up.
    // The suffix-prefill contract doubles as the accept/rollback mechanism: the caller
    // truncates its committed token list and the next call's prefix diff overwrites the
    // stale KV rows. Dense non-E2B models only (mirrors the batched-prefill guard).
    if let Some(parallel) = parallel_mtp_verify {
        let lanes = parallel.feeds.len();
        let has_multimodal_lane = parallel.mrope_plans.iter().any(Option::is_some);
        anyhow::ensure!(
            has_multimodal_lane == mm.is_some(),
            "a multimodal parallel MTP cohort must place a multimodal lane first"
        );
        let rows_per_lane = parallel.rows_per_lane;
        let batch = lanes * rows_per_lane;
        anyhow::ensure!(
            mtp_trace == Some((rows_per_lane, rows_per_lane - 1)),
            "primary target Verify recurrent trace was not armed for {rows_per_lane} rows"
        );
        for (lane, peer) in parallel.peers.iter_mut().enumerate() {
            anyhow::ensure!(
                peer.mtp_take_delta_trace() == mtp_trace,
                "parallel MTP lane {} recurrent trace was not armed",
                lane + 1
            );
        }
        let fixed = mtp_verify_bufs
            .as_ref()
            .ok_or_else(|| anyhow!("parallel MTP VERIFY has no fixed buffers"))?;
        anyhow::ensure!(
            fixed.ids.len_bytes() >= batch * 4
                && fixed.positions4.len_bytes() >= batch * 4 * 4
                && fixed.h_out.len_bytes() >= batch * super::target_verify_hidden_width(c) * 4,
            "parallel MTP VERIFY primary slot lacks {batch}-row fixed buffers"
        );
        let h_width = super::target_verify_hidden_width(c);
        let ple_row = super::target_verify_ple_row(c);
        let has_ple = ple_row > 0;
        let mut ids = Vec::with_capacity(batch);
        let mut positions = Vec::with_capacity(batch);
        let mut positions4 = Vec::with_capacity(batch * 4);
        let mut spans = Vec::with_capacity(lanes);
        let mut tickets = Vec::with_capacity(lanes);
        let peer_mrope_history_bufs = if has_multimodal_lane {
            let mut buffers = Vec::with_capacity(lanes.saturating_sub(1));
            for (feed, plan) in parallel.feeds[1..].iter().zip(&parallel.mrope_plans[1..]) {
                let positions = full_mrope_positions(*plan, feed.len(), max_ctx)?;
                let buffer = be
                    .alloc_uninit(positions.len() * 4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("allocate parallel MTP MRoPE history: {e}"))?;
                be.upload(buffer.as_ref(), bytemuck::cast_slice(&positions))
                    .map_err(|e| anyhow!("upload parallel MTP MRoPE history: {e}"))?;
                buffers.push(buffer);
            }
            Some(buffers)
        } else {
            None
        };
        let worker = if has_ple {
            Some(
                ple_worker
                    .as_ref()
                    .ok_or_else(|| anyhow!("parallel target Verify has no PLE worker"))?,
            )
        } else {
            None
        };
        for lane in 0..lanes {
            let start_pos = parallel.prepared[lane].start;
            let end = start_pos + rows_per_lane;
            if lane == 0 {
                ensure_kv_depth!(end);
            } else {
                parallel.peers[lane - 1].ensure_segmented_depth(be, c, end)?;
            }
            ids.extend(
                parallel.feeds[lane][start_pos..end]
                    .iter()
                    .map(|&id| id as i32),
            );
            for position in start_pos..end {
                let row = mrope_token_positions4(parallel.mrope_plans[lane], position)?;
                positions.push(row[0]);
                positions4.extend_from_slice(&row);
            }
            spans.push(SequenceSpan {
                row_start: (lane * rows_per_lane) as u32,
                rows: rows_per_lane as u32,
                start_pos: start_pos as u32,
            });
            if let Some(worker) = worker {
                tickets.push(worker.submit_range(
                    &parallel.feeds[lane],
                    start_pos,
                    rows_per_lane,
                    c.ple_ngram_size,
                )?);
            }
        }
        be.upload(fixed.ids.as_ref(), bytemuck::cast_slice(&ids))
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(fixed.positions.as_ref(), bytemuck::cast_slice(&positions))
            .map_err(|e| anyhow!("{e}"))?;
        if has_multimodal_lane {
            be.upload(fixed.positions4.as_ref(), bytemuck::cast_slice(&positions4))
                .map_err(|e| anyhow!("{e}"))?;
        }
        let independent = lanes > 1;
        let spans = independent.then_some(spans.as_slice());
        if has_ple {
            let (g0, h0) = build(
                batch,
                parallel.prepared[0].start,
                0,
                false,
                None,
                false,
                false,
                false,
                false,
                true,
                true,
                independent,
                spans,
                Some(0..1),
            );
            let plan0 = be.compile(&g0).map_err(|e| anyhow!("{e}"))?;
            let mut bindings0 = Bindings::new();
            bindings0.bind(h0.tok_ids.expect("MTP GPU embedding"), fixed.ids.as_ref());
            bindings0.bind(h0.hidden, fixed.hidden.as_ref());
            bindings0.bind(h0.positions, fixed.positions.as_ref());
            if let Some(id) = h0.positions4 {
                bindings0.bind(id, fixed.positions4.as_ref());
            }
            bind_parallel_layer_io(
                &mut bindings0,
                &h0,
                c.n_layer,
                rf_buf,
                yff_buf,
                &kbufs[..],
                &vbufs[..],
                &qsa_kbufs[..],
                &qsa_cbufs[..],
                &mrope_history_buf,
                peer_mrope_history_bufs.as_deref(),
                &wbufs[..],
                qwen_wide_buf,
                ple_embd_buf,
                ple_state_buf,
                Some(fixed.wide.as_ref()),
                None,
                &*parallel.peers,
                None,
                independent,
            );
            bind_parallel_mtp_traces(&mut bindings0, &h0, mtp_delta_ckpt, parallel.peers);
            be.execute(plan0.as_ref(), &bindings0)
                .map_err(|e| anyhow!("{e}"))?;

            let mut ple_rows = Vec::with_capacity(batch * ple_row);
            for ticket in tickets {
                let rows = ticket.wait()?;
                ple_rows.extend_from_slice(rows.as_slice());
            }
            anyhow::ensure!(
                ple_rows.len() == batch * ple_row,
                "parallel MTP PLE produced {} rows, expected {batch}",
                ple_rows.len() / ple_row
            );
            be.upload(fixed.ple.as_ref(), bytemuck::cast_slice(&ple_rows))
                .map_err(|e| anyhow!("{e}"))?;
        }
        let gpu_ids = caps.argmax_rows && ec.spec.gpu_argmax && ec.spec.gpu_mtp_accept;
        let (g1, h1) = build(
            batch,
            parallel.prepared[0].start,
            batch,
            false,
            None,
            false,
            parallel.want_hidden,
            gpu_ids,
            false,
            !has_ple,
            true,
            independent,
            spans,
            if has_ple { Some(1..c.n_layer) } else { None },
        );
        let plan1 = be.compile(&g1).map_err(|e| anyhow!("{e}"))?;
        let mut bindings1 = Bindings::new();
        if let Some(id) = h1.tok_ids {
            bindings1.bind(id, fixed.ids.as_ref());
        }
        bindings1.bind(h1.hidden, fixed.hidden.as_ref());
        bindings1.bind(h1.positions, fixed.positions.as_ref());
        if let Some(id) = h1.positions4 {
            bindings1.bind(id, fixed.positions4.as_ref());
        }
        bind_parallel_layer_io(
            &mut bindings1,
            &h1,
            c.n_layer,
            rf_buf,
            yff_buf,
            &kbufs[..],
            &vbufs[..],
            &qsa_kbufs[..],
            &qsa_cbufs[..],
            &mrope_history_buf,
            peer_mrope_history_bufs.as_deref(),
            &wbufs[..],
            qwen_wide_buf,
            ple_embd_buf,
            ple_state_buf,
            Some(fixed.wide.as_ref()),
            has_ple.then_some(fixed.ple.as_ref()),
            &*parallel.peers,
            None,
            independent,
        );
        bind_parallel_mtp_traces(&mut bindings1, &h1, mtp_delta_ckpt, parallel.peers);
        bindings1.bind(h1.logits.expect("MTP VERIFY logits"), fixed.logits.as_ref());
        if let Some(id) = h1.h_out {
            bindings1.bind(id, fixed.h_out.as_ref());
        }
        if let Some(id) = h1.tok_id {
            bindings1.bind(id, fixed.out_ids.as_ref());
        }
        be.execute(plan1.as_ref(), &bindings1)
            .map_err(|e| anyhow!("{e}"))?;
        let mut all_ids = vec![0u32; batch];
        let mut all_logits = Vec::new();
        if gpu_ids {
            be.download(
                fixed.out_ids.as_ref(),
                bytemuck::cast_slice_mut(&mut all_ids),
            )
            .map_err(|e| anyhow!("{e}"))?;
            if c.qwen4_think_start.is_some()
                && all_ids
                    .iter()
                    .any(|id| *id == c.eos || c.eos_ids.contains(id))
            {
                all_logits.resize(batch * c.vocab, 0.0);
                be.download(
                    fixed.logits.as_ref(),
                    bytemuck::cast_slice_mut(&mut all_logits),
                )
                .map_err(|e| anyhow!("{e}"))?;
            }
        } else {
            all_logits.resize(batch * c.vocab, 0.0);
            be.download(
                fixed.logits.as_ref(),
                bytemuck::cast_slice_mut(&mut all_logits),
            )
            .map_err(|e| anyhow!("{e}"))?;
            for (row, id) in all_ids.iter_mut().enumerate() {
                *id = crate::mtp::argmax_row(&all_logits[row * c.vocab..(row + 1) * c.vocab])?;
            }
        }
        for (row, id) in all_ids.iter_mut().enumerate() {
            *id = crate::sampling::ensure_sampled_token(
                *id,
                c.vocab,
                &format!("parallel MTP verify row {row}"),
            )?;
        }
        for row in 0..(all_logits.len() / c.vocab) {
            crate::sampling::ensure_finite_logits(
                &all_logits[row * c.vocab..(row + 1) * c.vocab],
                &format!("parallel MTP verify logits row {row}"),
            )?;
        }
        let mut all_hidden = Vec::new();
        if parallel.want_hidden {
            all_hidden.resize(batch * h_width, 0.0f32);
            be.download(
                fixed.h_out.as_ref(),
                bytemuck::cast_slice_mut(&mut all_hidden),
            )
            .map_err(|e| anyhow!("{e}"))?;
        }
        parallel.ids.clear();
        parallel.logits.clear();
        parallel.hidden.clear();
        for lane in 0..lanes {
            let row = lane * rows_per_lane;
            parallel
                .ids
                .push(all_ids[row..row + rows_per_lane].to_vec());
            parallel.logits.push(if all_logits.is_empty() {
                Vec::new()
            } else {
                all_logits[row * c.vocab..(row + rows_per_lane) * c.vocab].to_vec()
            });
            parallel.hidden.push(if parallel.want_hidden {
                take_verify_hidden_rows(
                    &mut all_hidden,
                    row * h_width..(row + rows_per_lane) * h_width,
                )
            } else {
                Vec::new()
            });
        }
        cached.extend_from_slice(&parallel.feeds[0][parallel.prepared[0].start..]);
        for (lane, peer) in parallel.peers.iter_mut().enumerate() {
            peer.cached
                .extend_from_slice(&parallel.feeds[lane + 1][parallel.prepared[lane + 1].start..]);
        }
        return Ok((Vec::new(), GenStats::default()));
    }

    if let Some(out_logits) = verify {
        if c.qwen4exp {
            if !gpu_embed {
                return Err(anyhow!(
                    "Qwen3.8 MTP verify requires the backend's GPU embedding gather"
                ));
            }
            let verify_t0 = std::time::Instant::now();
            let m = prompt.len() - start;
            let logits_rows = m;
            if let Some((verify_rows, _)) = mtp_trace {
                anyhow::ensure!(
                    verify_rows == m,
                    "Qwen3.8 MTP recurrent trace armed for {verify_rows} rows, VERIFY has {m}"
                );
            }
            let h_width = c.hc_mult * ne;
            let ple_row = (c.ple_ngram_size - 1) * c.ple_heads_per_ngram * c.ple_head_dim;
            let ids = prompt[start..]
                .iter()
                .map(|&token| token as i32)
                .collect::<Vec<_>>();
            let positions = (start..start + m)
                .map(|position| mrope_token_position(mm, position))
                .collect::<AResult<Vec<_>>>()?;
            let visual_ranges = mm
                .map(|plan| {
                    plan.spans
                        .iter()
                        .filter_map(|span| {
                            let lo = span.start.max(start);
                            let hi = (span.start + span.n_tokens).min(start + m);
                            (lo < hi).then_some((span, lo, hi))
                        })
                        .collect::<Vec<_>>()
                })
                .unwrap_or_default();
            let has_visual_rows = !visual_ranges.is_empty();
            let ticket = ple_worker
                .as_ref()
                .ok_or_else(|| anyhow!("qwen4exp session has no PLE worker"))?
                .submit_range(prompt, start, m, c.ple_ngram_size)?;

            let want_h = h_out.is_some();
            let gpu_verify_ids = verify_ids.is_some()
                && constraint.is_none()
                && caps.argmax_rows
                && ec.spec.gpu_argmax
                && ec.spec.gpu_mtp_accept;
            let overlap_ple = ec.spec.mtp_ple_overlap && c.n_layer > 1;
            let fixed = (m <= crate::mtp::DRAFT_TOKENS)
                .then_some(mtp_verify_bufs.as_ref())
                .flatten();
            let ids_owned = fixed
                .is_none()
                .then(|| be.alloc(m * 4, BufferUsage::Staging))
                .transpose()
                .map_err(|e| anyhow!("{e}"))?;
            let pos_owned = fixed
                .is_none()
                .then(|| be.alloc(m * 4, BufferUsage::Staging))
                .transpose()
                .map_err(|e| anyhow!("{e}"))?;
            let pos4_owned = (mm.is_some() && fixed.is_none())
                .then(|| be.alloc(m * 4 * 4, BufferUsage::Staging))
                .transpose()
                .map_err(|e| anyhow!("{e}"))?;
            let hidden_owned = ((overlap_ple || has_visual_rows) && fixed.is_none())
                .then(|| be.alloc_uninit(m * ne * 4, BufferUsage::Activations))
                .transpose()
                .map_err(|e| anyhow!("{e}"))?;
            let wide_owned = fixed
                .is_none()
                .then(|| be.alloc_uninit(m * h_width * 4, BufferUsage::Activations))
                .transpose()
                .map_err(|e| anyhow!("{e}"))?;
            let ple_owned = fixed
                .is_none()
                .then(|| be.alloc(m * ple_row * 4, BufferUsage::Staging))
                .transpose()
                .map_err(|e| anyhow!("{e}"))?;
            let logits_owned = fixed
                .is_none()
                .then(|| be.alloc(logits_rows * c.vocab * 4, BufferUsage::Staging))
                .transpose()
                .map_err(|e| anyhow!("{e}"))?;
            let h_owned = (want_h && fixed.is_none())
                .then(|| be.alloc(m * h_width * 4, BufferUsage::Readback))
                .transpose()
                .map_err(|e| anyhow!("{e}"))?;
            let out_ids_owned = (gpu_verify_ids && fixed.is_none())
                .then(|| be.alloc(logits_rows * 4, BufferUsage::Readback))
                .transpose()
                .map_err(|e| anyhow!("{e}"))?;
            let ids_buf = fixed
                .map(|bufs| bufs.ids.as_ref())
                .or(ids_owned.as_deref())
                .expect("fixed or temporary MTP ids buffer");
            let pos_buf = fixed
                .map(|bufs| bufs.positions.as_ref())
                .or(pos_owned.as_deref())
                .expect("fixed or temporary MTP position buffer");
            let pos4_buf = mm.map(|_| {
                fixed
                    .map(|bufs| bufs.positions4.as_ref())
                    .or(pos4_owned.as_deref())
                    .expect("fixed or temporary MTP MRoPE position buffer")
            });
            let hidden_verify_buf = (overlap_ple || has_visual_rows).then(|| {
                fixed
                    .map(|bufs| bufs.hidden.as_ref())
                    .or(hidden_owned.as_deref())
                    .expect("fixed or temporary MTP hidden buffer")
            });
            let wide_buf = fixed
                .map(|bufs| bufs.wide.as_ref())
                .or(wide_owned.as_deref())
                .expect("fixed or temporary MTP wide buffer");
            let ple_buf = fixed
                .map(|bufs| bufs.ple.as_ref())
                .or(ple_owned.as_deref())
                .expect("fixed or temporary MTP PLE buffer");
            let logits_buf = fixed
                .map(|bufs| bufs.logits.as_ref())
                .or(logits_owned.as_deref())
                .expect("fixed or temporary MTP logits buffer");
            let h_buf = want_h.then(|| {
                fixed
                    .map(|bufs| bufs.h_out.as_ref())
                    .or(h_owned.as_deref())
                    .expect("fixed or temporary MTP hidden output buffer")
            });
            let out_ids_buf = gpu_verify_ids.then(|| {
                fixed
                    .map(|bufs| bufs.out_ids.as_ref())
                    .or(out_ids_owned.as_deref())
                    .expect("fixed or temporary MTP id output buffer")
            });
            be.upload(ids_buf, bytemuck::cast_slice(&ids))
                .map_err(|e| anyhow!("{e}"))?;
            be.upload(pos_buf, bytemuck::cast_slice(&positions))
                .map_err(|e| anyhow!("{e}"))?;
            if let (Some(table), Some(buffer)) = (mrope_positions.as_deref(), pos4_buf) {
                be.upload(
                    buffer,
                    bytemuck::cast_slice(&table[start * 4..(start + m) * 4]),
                )
                .map_err(|e| anyhow!("{e}"))?;
            }
            if has_visual_rows {
                let hidden = hidden_verify_buf.expect("visual MTP prime has an embedding buffer");
                let mut embed_graph = Graph::new();
                let embed_ids = embed_graph.input(TensorDesc::new(vec![m], DType::I32));
                let (embed_dtype, embed_numel) = wspecs[mtp_token_embd_index];
                let embed_table =
                    embed_graph.weight(TensorDesc::new(vec![embed_numel], embed_dtype));
                let embed_out = embed_graph.output(TensorDesc::new(vec![m * ne], DType::F32));
                embed_graph.push(Op::EmbedGather {
                    ids: embed_ids,
                    table: embed_table,
                    dst: embed_out,
                    rows: m as u32,
                    ne: ne as u32,
                    scale: 1.0,
                });
                let embed_plan = be.compile(&embed_graph).map_err(|e| anyhow!("{e}"))?;
                let mut embed_bindings = Bindings::new();
                embed_bindings.bind(embed_ids, ids_buf);
                embed_bindings.bind(embed_table, wbufs[mtp_token_embd_index].as_ref());
                embed_bindings.bind(embed_out, hidden);
                be.execute(embed_plan.as_ref(), &embed_bindings)
                    .map_err(|e| anyhow!("{e}"))?;
                for (span, lo, hi) in visual_ranges {
                    let source_start = (lo - span.start) * ne;
                    let source_end = (hi - span.start) * ne;
                    be.upload_range(
                        hidden,
                        (lo - start) * ne * 4,
                        bytemuck::cast_slice(&span.embeds[source_start..source_end]),
                    )
                    .map_err(|e| anyhow!("{e}"))?;
                }
            }
            ensure_kv_depth!(start + m);
            let vf_alloc = verify_t0.elapsed();
            let mut vf_build = std::time::Duration::ZERO;
            let mut vf_exec = std::time::Duration::ZERO;

            if overlap_ple {
                let vf_t0 = std::time::Instant::now();
                let (vg0, vh0) = build(
                    m,
                    start,
                    0,
                    false,
                    None,
                    false,
                    false,
                    false,
                    false,
                    !has_visual_rows,
                    true,
                    false,
                    None,
                    Some(0..1),
                );
                let vplan0 = be.compile(&vg0).map_err(|e| anyhow!("{e}"))?;
                let mut vb0 = Bindings::new();
                if has_visual_rows {
                    vb0.bind(
                        vh0.hidden,
                        hidden_verify_buf.expect("visual MTP prime has a hidden buffer"),
                    );
                } else {
                    vb0.bind(vh0.tok_ids.expect("GPU embedding needs token ids"), ids_buf);
                    vb0.bind(
                        vh0.hidden,
                        hidden_verify_buf.expect("PLE overlap has a hidden buffer"),
                    );
                }
                vb0.bind(vh0.positions, pos_buf);
                if let (Some(id), Some(buffer)) = (vh0.positions4, pos4_buf) {
                    vb0.bind(id, buffer);
                }
                bind_layer_io(
                    &mut vb0,
                    &vh0,
                    c.n_layer,
                    rf_buf,
                    yff_buf,
                    &kbufs[..],
                    &vbufs[..],
                    &qsa_kbufs[..],
                    &qsa_cbufs[..],
                    &mrope_history_buf,
                    &wbufs[..],
                    qwen_wide_buf,
                    ple_embd_buf,
                    ple_state_buf,
                );
                vb0.bind(
                    vh0.qwen_wide.expect("Qwen VERIFY head has a wide residual"),
                    wide_buf,
                );
                bind_mtp_recurrent_traces(&mut vb0, &vh0, mtp_delta_ckpt);
                vf_build += vf_t0.elapsed();
                let vf_t0 = std::time::Instant::now();
                be.execute(vplan0.as_ref(), &vb0)
                    .map_err(|e| anyhow!("{e}"))?;
                vf_exec += vf_t0.elapsed();
            }

            let vf_t0 = std::time::Instant::now();
            // With overlap enabled, layer 0 has already initialized hidden/wide state while the
            // PLE worker gathered these rows. The tail starts at the first PLE-bearing layer.
            let (vg, vh) = build(
                m,
                start,
                logits_rows,
                false,
                None,
                false,
                want_h,
                gpu_verify_ids,
                false,
                !overlap_ple && !has_visual_rows,
                true,
                false,
                None,
                overlap_ple.then_some(1..c.n_layer),
            );
            let vplan = be.compile(&vg).map_err(|e| anyhow!("{e}"))?;
            let mut vb = Bindings::new();
            if overlap_ple || has_visual_rows {
                vb.bind(
                    vh.hidden,
                    hidden_verify_buf.expect("MTP verify has a prepared hidden buffer"),
                );
            } else {
                vb.bind(vh.tok_ids.expect("GPU embedding needs token ids"), ids_buf);
            }
            vb.bind(vh.positions, pos_buf);
            if let (Some(id), Some(buffer)) = (vh.positions4, pos4_buf) {
                vb.bind(id, buffer);
            }
            bind_layer_io(
                &mut vb,
                &vh,
                c.n_layer,
                rf_buf,
                yff_buf,
                &kbufs[..],
                &vbufs[..],
                &qsa_kbufs[..],
                &qsa_cbufs[..],
                &mrope_history_buf,
                &wbufs[..],
                qwen_wide_buf,
                ple_embd_buf,
                ple_state_buf,
            );
            vb.bind(
                vh.qwen_wide.expect("Qwen VERIFY has a wide residual"),
                wide_buf,
            );
            vb.bind(vh.ple_embd.expect("Qwen VERIFY has PLE input"), ple_buf);
            bind_mtp_recurrent_traces(&mut vb, &vh, mtp_delta_ckpt);
            vb.bind(vh.logits.expect("verify build has logits"), logits_buf);
            if let (Some(id), Some(buf)) = (vh.tok_id, out_ids_buf) {
                vb.bind(id, buf);
            }
            if let (Some(id), Some(buf)) = (vh.h_out, h_buf) {
                vb.bind(id, buf);
            }
            vf_build += vf_t0.elapsed();
            // Graph preparation and binding do not read PLE contents. Let the worker finish
            // during that CPU work, then validate and upload before the first tail execution.
            let vf_t0 = std::time::Instant::now();
            let ple_rows = ticket.wait()?;
            if ple_rows.len() != m * ple_row {
                return Err(anyhow!(
                    "qwen4exp verify PLE produced {} values, expected {}",
                    ple_rows.len(),
                    m * ple_row
                ));
            }
            be.upload(ple_buf, bytemuck::cast_slice(ple_rows.as_slice()))
                .map_err(|e| anyhow!("{e}"))?;

            let vf_ple = vf_t0.elapsed();

            let vf_t0 = std::time::Instant::now();
            be.execute(vplan.as_ref(), &vb)
                .map_err(|e| anyhow!("{e}"))?;
            vf_exec += vf_t0.elapsed();
            let vf_t0 = std::time::Instant::now();

            if let (Some(out_ids), Some(buf)) = (verify_ids, out_ids_buf) {
                out_ids.resize(logits_rows, 0);
                be.download(buf, bytemuck::cast_slice_mut(out_ids))
                    .map_err(|e| anyhow!("{e}"))?;
                if c.qwen4_think_start.is_some()
                    && out_ids
                        .iter()
                        .any(|id| *id == c.eos || c.eos_ids.contains(id))
                {
                    out_logits.resize(logits_rows * c.vocab, 0.0);
                    be.download(logits_buf, bytemuck::cast_slice_mut(out_logits))
                        .map_err(|e| anyhow!("{e}"))?;
                }
            } else {
                out_logits.resize(logits_rows * c.vocab, 0.0);
                be.download(logits_buf, bytemuck::cast_slice_mut(out_logits))
                    .map_err(|e| anyhow!("{e}"))?;
            }
            if let (Some(out), Some(buf)) = (h_out.take(), h_buf) {
                out.resize(m * h_width, 0.0);
                be.download(buf, bytemuck::cast_slice_mut(out))
                    .map_err(|e| anyhow!("{e}"))?;
            }
            cached.extend_from_slice(&prompt[start..]);
            if ec.prof.stages || infr_core::pager_profile::active() {
                let ms = |d: std::time::Duration| d.as_secs_f64() * 1e3;
                tracing::info!(
                    "[qwen4 mtp verify] m={m} logits_rows={logits_rows} start={start} io={:.2}ms ple={:.2}ms build={:.2}ms exec={:.2}ms readback={:.2}ms total={:.2}ms",
                    ms(vf_alloc), ms(vf_ple), ms(vf_build), ms(vf_exec),
                    ms(vf_t0.elapsed()), ms(verify_t0.elapsed()),
                );
            }
            return Ok((
                Vec::new(),
                GenStats {
                    n_prompt: m,
                    n_cached: start,
                    prompt_secs: verify_t0.elapsed().as_secs_f64(),
                    n_gen: 0,
                    decode_secs: 0.0,
                },
            ));
        }
        if c.moe.is_some() || ple.is_some() {
            return Err(anyhow!("speculative verify: dense non-E2B models only"));
        }
        let vf_scale = if gemma { (ne as f32).sqrt() } else { 1.0 };
        let m = prompt.len() - start;
        let mut vf_hidden: Vec<f32> = Vec::with_capacity(m * ne);
        let token_embd = token_embd.get()?; // host embed gather → materialize the table
        for &tok in &prompt[start..] {
            let base = tok as usize * ne;
            vf_hidden.extend(token_embd[base..base + ne].iter().map(|&x| x * vf_scale));
        }
        let vf_positions: Vec<i32> = (start as i32..(start + m) as i32).collect();
        let vf_hidden_buf = be
            .alloc(m * ne * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let vf_pos_buf = be
            .alloc(m * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let vf_logits_buf = be
            .alloc(m * c.vocab * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(vf_hidden_buf.as_ref(), bytemuck::cast_slice(&vf_hidden))
            .map_err(|e| anyhow!("{e}"))?;
        be.upload(vf_pos_buf.as_ref(), bytemuck::cast_slice(&vf_positions))
            .map_err(|e| anyhow!("{e}"))?;
        // MTP Phase 1 (issue #33): VERIFY already runs the LM head on every one of the `m` rows —
        // exactly the rows the MTP catch-up driver needs `h` for (docs/mtp.md's `process()`).
        // `h_tap` piggybacks on the SAME graph/execute, just an extra Output + download.
        let want_h = h_out.is_some();
        // Phase-4 MTP profiling (issue #33, INFR_PROF_STAGES=1): split VERIFY's own wall time into
        // graph-build / plan-compile / execute / download, and report `m` (the rows actually
        // reprocessed) + whether this call is a FULL reprefill (`start == 0` with a nonempty
        // history behind it, i.e. the qwen35 no-rewind fallback fired) vs the cheap incremental
        // suffix-only path. This is the number the MTP perf pass profiles before touching any
        // code — see mtp.rs's `generate_mtp_spec_vulkan_timed` doc on the no-rewind cost.
        let time_verify = ec.prof.stages;
        let full_reprefill = start == 0 && m > 1;
        // GPU-resident verify accept (issue #31, task #31): per-row Op::Argmax appended to the
        // batched forward — m u32 ids read back instead of the m×vocab f32 logits. Host-logits
        // fallback: grammar constraints (llguidance needs full logits), backends without the
        // multi-row kernel (Metal), and the A/B escapes (INFR_NO_GPU_ARGMAX covers all device
        // argmax; INFR_NO_GPU_MTP_ACCEPT narrows to just this path).
        let gpu_verify_ids = verify_ids.is_some()
            && constraint.is_none()
            && caps.argmax_rows
            && ec.spec.gpu_argmax
            && ec.spec.gpu_mtp_accept;
        let t_vbuild0 = std::time::Instant::now();
        let (vg, vh) = build(
            m,
            start,
            m,
            false,
            None,
            false,
            want_h,
            gpu_verify_ids,
            false,
            false,
            true,  // mtp_verify: this IS the speculative-VERIFY batched forward
            false, // independent_rows: one speculative sequence
            None,  // independent spans
            None,  // span: the whole model in one graph
        );
        let vbuild_secs = t_vbuild0.elapsed().as_secs_f64();
        let t_vcompile0 = std::time::Instant::now();
        let vplan = be.compile(&vg).map_err(|e| anyhow!("{e}"))?;
        let vcompile_secs = t_vcompile0.elapsed().as_secs_f64();
        let vf_h_buf = if want_h {
            Some(
                be.alloc(m * ne * 4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        } else {
            None
        };
        let mut vb = Bindings::new();
        vb.bind(vh.hidden, vf_hidden_buf.as_ref());
        vb.bind(vh.positions, vf_pos_buf.as_ref());
        bind_layer_io(
            &mut vb,
            &vh,
            c.n_layer,
            rf_buf,
            yff_buf,
            &kbufs[..],
            &vbufs[..],
            &qsa_kbufs[..],
            &qsa_cbufs[..],
            &mrope_history_buf,
            &wbufs[..],
            qwen_wide_buf,
            ple_embd_buf,
            ple_state_buf,
        );
        vb.bind(
            vh.logits.expect("verify build has logits"),
            vf_logits_buf.as_ref(),
        );
        // The m-slot id output (gpu_verify_ids builds only) — 4 bytes/row readback.
        let vf_ids_buf = if gpu_verify_ids {
            Some(
                be.alloc(m * 4, BufferUsage::Readback)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        } else {
            None
        };
        if let (Some(tid), Some(ib)) = (vh.tok_id, &vf_ids_buf) {
            vb.bind(tid, ib.as_ref());
        }
        if let (Some(ho), Some(hb)) = (vh.h_out, &vf_h_buf) {
            vb.bind(ho, hb.as_ref());
        }
        ensure_kv_depth!(start + m);
        let t0 = std::time::Instant::now();
        be.execute(vplan.as_ref(), &vb)
            .map_err(|e| anyhow!("{e}"))?;
        let vexec_secs = t0.elapsed().as_secs_f64();
        let t_vdl0 = std::time::Instant::now();
        if let (Some(out_ids), Some(ib)) = (verify_ids, &vf_ids_buf) {
            // GPU accept path: m u32 ids down, the m×vocab logits stay in VRAM (`out_logits`
            // deliberately left EMPTY — the caller keys the fallback off that).
            out_ids.resize(m, 0);
            be.download(ib.as_ref(), bytemuck::cast_slice_mut(out_ids))
                .map_err(|e| anyhow!("{e}"))?;
            if c.qwen4_think_start.is_some()
                && out_ids
                    .iter()
                    .any(|id| *id == c.eos || c.eos_ids.contains(id))
            {
                out_logits.resize(m * c.vocab, 0.0);
                be.download(vf_logits_buf.as_ref(), bytemuck::cast_slice_mut(out_logits))
                    .map_err(|e| anyhow!("{e}"))?;
            }
        } else {
            out_logits.resize(m * c.vocab, 0.0);
            be.download(vf_logits_buf.as_ref(), bytemuck::cast_slice_mut(out_logits))
                .map_err(|e| anyhow!("{e}"))?;
        }
        if let (Some(out), Some(hb)) = (h_out.take(), &vf_h_buf) {
            out.resize(m * ne, 0.0);
            be.download(hb.as_ref(), bytemuck::cast_slice_mut(out))
                .map_err(|e| anyhow!("{e}"))?;
        }
        let vdl_secs = t_vdl0.elapsed().as_secs_f64();
        if time_verify {
            tracing::info!(
                "[mtp verify] m={m} start={start} full_reprefill={full_reprefill} \
                 build={:.1}ms compile={:.1}ms exec={:.1}ms dl={:.1}ms total={:.1}ms",
                vbuild_secs * 1e3,
                vcompile_secs * 1e3,
                vexec_secs * 1e3,
                vdl_secs * 1e3,
                (vbuild_secs + vcompile_secs + vexec_secs + vdl_secs) * 1e3,
            );
        }
        cached.extend_from_slice(&prompt[start..]);
        return Ok((
            Vec::new(),
            GenStats {
                n_prompt: m,
                n_cached: start,
                prompt_secs: t0.elapsed().as_secs_f64(),
                n_gen: 0,
                decode_secs: 0.0,
            },
        ));
    }

    // ── drive ───────────────────────────────────────────────────────────────────────
    if let Some(parallel) = parallel_decode {
        if !c.supports_parallel_token_rows() {
            return Err(anyhow!(
                "parallel decode does not support this model's persistent row state"
            ));
        }
        if !gpu_embed {
            return Err(anyhow!("parallel decode requires Vulkan GPU embedding"));
        }
        let lanes = parallel.prompts.len();
        if !(1..=8).contains(&lanes) || parallel.peers.len() + 1 != lanes {
            return Err(anyhow!("parallel decode requires 1..=8 slots; got {lanes}"));
        }
        if parallel.samplers.len() != lanes {
            return Err(anyhow!(
                "parallel decode has {lanes} lanes but {} samplers",
                parallel.samplers.len()
            ));
        }
        if parallel.reasoning_guards.len() != lanes {
            return Err(anyhow!(
                "parallel decode has {lanes} lanes but {} reasoning guards",
                parallel.reasoning_guards.len()
            ));
        }
        if parallel.mrope_plans.len() != lanes {
            return Err(anyhow!(
                "parallel decode has {lanes} lanes but {} MRoPE plans",
                parallel.mrope_plans.len()
            ));
        }
        let has_multimodal_lane = parallel.mrope_plans.iter().any(Option::is_some);
        if has_multimodal_lane != mm.is_some() {
            return Err(anyhow!(
                "a multimodal parallel cohort must place a multimodal lane first"
            ));
        }
        if parallel.prompt_ends.len() != lanes || parallel.checkpoint_boundaries.len() != lanes {
            return Err(anyhow!(
                "parallel token step has {lanes} lanes, {} prompt ends and {} checkpoints",
                parallel.prompt_ends.len(),
                parallel.checkpoint_boundaries.len()
            ));
        }
        let mut lane_starts = Vec::with_capacity(lanes);
        lane_starts.push(cached.len());
        for (lane, (slot, lane_prompt)) in parallel
            .peers
            .iter()
            .zip(&parallel.prompts[1..])
            .enumerate()
        {
            let lane_start = slot.cached.len();
            if lane_start >= lane_prompt.len() || !lane_prompt.starts_with(&slot.cached) {
                return Err(anyhow!(
                    "parallel token lane {} has no input at cached depth {lane_start}",
                    lane + 1,
                ));
            }
            if lane_start + max_new > slot.max_ctx {
                return Err(anyhow!(
                    "parallel token lane {} exceeds its KV capacity {}",
                    lane + 1,
                    slot.max_ctx
                ));
            }
            lane_starts.push(lane_start);
        }
        if cached.len() >= prompt.len() || cached.len() + max_new > max_ctx {
            return Err(anyhow!(
                "parallel token primary has no room for {max_new} step(s) at cached depth {}",
                cached.len()
            ));
        }
        for lane in 0..lanes {
            let end = parallel.prompt_ends[lane];
            if end == 0 || end > parallel.prompts[lane].len() {
                return Err(anyhow!(
                    "parallel token lane {lane} has invalid prompt end {end} for {} tokens",
                    parallel.prompts[lane].len()
                ));
            }
        }
        let remaining_prefill = lane_starts
            .iter()
            .zip(parallel.prompt_ends)
            .map(|(&position, &end)| end.saturating_sub(1).saturating_sub(position))
            .collect::<Vec<_>>();
        if remaining_prefill.windows(2).any(|pair| pair[0] < pair[1]) {
            return Err(anyhow!(
                "parallel token lanes must be ordered by descending remaining prefill"
            ));
        }
        let profile_cohort = infr_core::pager_profile::active();
        let profile_cohort_t0 = profile_cohort.then(std::time::Instant::now);
        let profile_before = profile_cohort.then(infr_core::pager_profile::snapshot);
        let profile_timeline_before =
            profile_cohort.then(infr_core::pager_profile::device_timeline_snapshot);
        let profile_layers_before =
            profile_cohort.then(infr_core::pager_profile::paged_moe_layer_snapshot);
        let profile_once_t0 = profile_cohort.then(std::time::Instant::now);
        let ple_row = c.qwen4exp.then(|| {
            c.ple_ngram_size
                .saturating_sub(1)
                .saturating_mul(c.ple_heads_per_ngram)
                .saturating_mul(c.ple_head_dim)
        });
        let peer_mrope_history_bufs = if has_multimodal_lane {
            let _gp = req.and_then(|request| request.gate_pass());
            let mut buffers = Vec::with_capacity(lanes.saturating_sub(1));
            for (lane_prompt, plan) in parallel.prompts[1..].iter().zip(&parallel.mrope_plans[1..])
            {
                let positions = full_mrope_positions(*plan, lane_prompt.len(), max_ctx)?;
                let buffer = be
                    .alloc_uninit(positions.len() * 4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("allocate parallel MRoPE position table: {e}"))?;
                be.upload(buffer.as_ref(), bytemuck::cast_slice(&positions))
                    .map_err(|e| anyhow!("upload parallel MRoPE position table: {e}"))?;
                buffers.push(buffer);
            }
            Some(buffers)
        } else {
            None
        };
        let (
            ids_buf,
            pos_batch,
            hidden_batch,
            logits_batch,
            ids_out,
            sample_u,
            wide_batch,
            ple_batch,
        ) = {
            let _gp = req.and_then(|request| request.gate_pass());
            (
                be.alloc(lanes * 4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
                be.alloc(lanes * 4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
                be.alloc_uninit(lanes * ne * 4, BufferUsage::Activations)
                    .map_err(|e| anyhow!("{e}"))?,
                be.alloc_uninit(lanes * c.vocab * 4, BufferUsage::Activations)
                    .map_err(|e| anyhow!("{e}"))?,
                be.alloc(lanes * 4, BufferUsage::Readback)
                    .map_err(|e| anyhow!("{e}"))?,
                be.alloc(lanes * 4, BufferUsage::Staging)
                    .map_err(|e| anyhow!("{e}"))?,
                c.qwen4exp
                    .then(|| be.alloc_uninit(lanes * c.hc_mult * ne * 4, BufferUsage::Activations))
                    .transpose()
                    .map_err(|e| anyhow!("{e}"))?,
                ple_row
                    .map(|row| be.alloc(lanes * row * 4, BufferUsage::Staging))
                    .transpose()
                    .map_err(|e| anyhow!("{e}"))?,
            )
        };
        let capture_hidden = parallel.hidden.is_some();
        let gpu_penalty_buffers = if gpu_penalty_graph {
            Some(GpuPenaltyBuffers::new(
                be,
                c.vocab,
                &parallel
                    .samplers
                    .iter()
                    .map(|s| s.penalties())
                    .collect::<Vec<_>>(),
            )?)
        } else {
            None
        };
        let mut penalty_previous = vec![None; lanes];
        let hidden_width = c.hc_mult * ne;
        let hidden_out = if capture_hidden {
            Some(
                be.alloc_uninit(lanes * hidden_width * 4, BufferUsage::Readback)
                    .map_err(|e| anyhow!("{e}"))?,
            )
        } else {
            None
        };
        let mut hidden_step = vec![0.0f32; usize::from(capture_hidden) * lanes * hidden_width];

        let mut curs = parallel.prompts.to_vec();
        let mut generated = vec![Vec::<u32>::with_capacity(max_new); lanes];
        let mut last_written = vec![None; lanes];
        let mut prompt_secs = vec![0.0f64; lanes];
        let mut decode_secs = vec![0.0f64; lanes];
        let independent_rows = lanes > 1;
        let profile_once = profile_once_t0.map_or(std::time::Duration::ZERO, |t| t.elapsed());
        let mut profile_front = std::time::Duration::ZERO;
        let mut profile_layer0 = std::time::Duration::ZERO;
        let mut profile_ple_wait = std::time::Duration::ZERO;
        let mut profile_ple_upload = std::time::Duration::ZERO;
        let mut profile_main_setup = std::time::Duration::ZERO;
        let mut profile_main_execute = std::time::Duration::ZERO;
        let mut profile_tail = std::time::Duration::ZERO;
        let mut profile_steps = 0usize;
        let mut profile_decode_rows = 0usize;
        let mut profile_prefill_rows = 0usize;
        let prompt_ends_for_plans = parallel.prompt_ends.to_vec();
        struct PreparedParallelDecodePlans {
            first: Option<(Box<dyn Plan>, DecodeHandles)>,
            main: (Box<dyn Plan>, DecodeHandles),
            logits_rows: usize,
            batch_argmax: bool,
            batch_gpu_sample: bool,
            full_graph: bool,
        }
        let argmax_capable = parallel
            .samplers
            .iter()
            .map(|lane| {
                lane.can_gpu_argmax() && (gpu_penalty_backend || lane.penalties().is_none())
            })
            .collect::<Vec<_>>();
        let gpu_sample_capable = parallel
            .samplers
            .iter()
            .map(|lane| {
                lane.can_gpu_sample_with(sampler)
                    && (gpu_penalty_backend || lane.penalties().is_none())
            })
            .collect::<Vec<_>>();
        let prepare_ahead =
            ec.device.decode_prepare_ahead && be.supports_async_compile() && max_new > 1;
        let command_ahead = prepare_ahead
            && !ec.spec.mtp
            && !capture_hidden
            && (lanes == 1 || command_ahead_cohort_ready(&lane_starts, &prompt_ends_for_plans))
            && ec.device.decode_command_ahead
            && be.supports_execution_lookahead();
        let prepare_decode_plans = |plan_step: usize| -> AResult<PreparedParallelDecodePlans> {
            let plan_positions = lane_starts
                .iter()
                .map(|&lane_start| lane_start + plan_step)
                .collect::<Vec<_>>();
            let plan_sample_from = sampling_suffix_start(&plan_positions, &prompt_ends_for_plans)?;
            let plan_logits_rows = lanes - plan_sample_from;
            let plan_batch_argmax = plan_logits_rows > 0
                && caps.argmax_rows
                && ec.spec.gpu_argmax
                && argmax_capable[plan_sample_from..]
                    .iter()
                    .all(|&value| value);
            let plan_batch_gpu_sample = plan_logits_rows > 0
                && (plan_logits_rows == 1 || caps.sample_rows)
                && caps.gpu_sample
                && ec.spec.gpu_sample
                && (2..=infr_vulkan::Recorder::SAMPLE_KMAX).contains(&sampler.top_k)
                && gpu_sample_capable[plan_sample_from..]
                    .iter()
                    .all(|&value| value);
            let plan_full_graph = resident_full_graph_decode(
                c,
                ec,
                be.name(),
                lanes,
                plan_sample_from,
                capture_hidden,
                has_multimodal_lane,
                plan_positions.iter().copied().max().unwrap_or(0) + 1,
            );
            let plan_spans = independent_rows.then(|| {
                plan_positions
                    .iter()
                    .enumerate()
                    .map(|(row, &position)| SequenceSpan {
                        row_start: row as u32,
                        rows: 1,
                        start_pos: position as u32,
                    })
                    .collect::<Vec<_>>()
            });
            let first = if plan_full_graph {
                None
            } else {
                let (g0, h0) = build(
                    lanes,
                    plan_positions[0],
                    0,
                    false,
                    None,
                    false,
                    false,
                    false,
                    false,
                    true,
                    false,
                    independent_rows,
                    plan_spans.as_deref(),
                    Some(0..1),
                );
                let plan0 = be.compile(&g0).map_err(|e| anyhow!("{e}"))?;
                if prepare_ahead {
                    plan0.prepare().map_err(|e| anyhow!("{e}"))?;
                }
                Some((plan0, h0))
            };
            let (g1, h1) = build(
                lanes,
                plan_positions[0],
                plan_logits_rows,
                false,
                None,
                false,
                capture_hidden,
                plan_batch_argmax,
                plan_batch_gpu_sample,
                plan_full_graph,
                false,
                independent_rows,
                plan_spans.as_deref(),
                Some(usize::from(!plan_full_graph)..c.n_layer),
            );
            let plan1 = be.compile(&g1).map_err(|e| anyhow!("{e}"))?;
            if prepare_ahead {
                plan1.prepare().map_err(|e| anyhow!("{e}"))?;
            }
            Ok(PreparedParallelDecodePlans {
                first,
                main: (plan1, h1),
                logits_rows: plan_logits_rows,
                batch_argmax: plan_batch_argmax,
                batch_gpu_sample: plan_batch_gpu_sample,
                full_graph: plan_full_graph,
            })
        };
        type RetiredDecodePlans = (Option<Box<dyn Plan>>, Box<dyn Plan>);
        struct RetiredPlans<'a> {
            plans: Option<RetiredDecodePlans>,
            request: Option<&'a crate::sampling::RequestCtx>,
        }
        impl Drop for RetiredPlans<'_> {
            fn drop(&mut self) {
                if self.plans.is_some() {
                    // Result/prepare errors and unwinds must obey the same queue ownership as
                    // normal teardown: a previously executed plan can own recorded GPU commands.
                    let _gate = self.request.and_then(|request| request.gate_pass());
                    drop(self.plans.take());
                }
            }
        }
        let mut prepared_decode_plans = Some(prepare_decode_plans(0)?);
        let mut retired_decode_plans = RetiredPlans {
            plans: None,
            request: req,
        };
        infr_core::step_pipeline::with_step_preparation(
            prepare_ahead,
            |(step, context): (usize, Option<infr_core::timeline::Context>)| {
                let _context = infr_core::timeline::scoped_context(context);
                let _prepare = infr_core::timeline::span("decode_prepare_next");
                prepare_decode_plans(step)
            },
            |pipeline| -> AResult<()> {
                let mut next_ple_ticket = None;
                let command_ahead = command_ahead && pipeline.is_async();
                let mut ready = GatedDecodeCandidate {
                    candidate: command_ahead.then(|| prepare_decode_plans(1)),
                    request: req,
                };
                for step in 0..max_new {
                    if parallel_decode_should_stop(req, false, parallel.yield_requested) {
                        break;
                    }
                    let step_t0 = std::time::Instant::now();
                    let profile_front_t0 = profile_cohort.then(std::time::Instant::now);
                    let _gp = req.and_then(|request| request.gate_pass());
                    // Cancellation may arrive while this cohort waits for the GPU baton.
                    if parallel_decode_should_stop(req, false, parallel.yield_requested) {
                        break;
                    }
                    let positions = lane_starts
                        .iter()
                        .map(|&lane_start| lane_start + step)
                        .collect::<Vec<_>>();
                    let sample_from = sampling_suffix_start(&positions, parallel.prompt_ends)?;
                    let _timeline_step = if sample_from == 0 {
                        infr_core::timeline::begin_step(&positions)
                    } else {
                        None
                    };
                    let timeline_front = infr_core::timeline::span("step_front");
                    let logits_rows = lanes - sample_from;
                    let batch_argmax = logits_rows > 0
                        && caps.argmax_rows
                        && ec.spec.gpu_argmax
                        && parallel.samplers[sample_from..].iter().all(|lane| {
                            lane.can_gpu_argmax()
                                && (gpu_penalty_backend || lane.penalties().is_none())
                        });
                    let batch_gpu_sample = logits_rows > 0
                        && (logits_rows == 1 || caps.sample_rows)
                        && caps.gpu_sample
                        && ec.spec.gpu_sample
                        && (2..=infr_vulkan::Recorder::SAMPLE_KMAX).contains(&sampler.top_k)
                        && parallel.samplers[sample_from..].iter().all(|lane| {
                            lane.can_gpu_sample_with(sampler)
                                && (gpu_penalty_backend || lane.penalties().is_none())
                        });
                    let mut current_plans = match prepared_decode_plans.take() {
                        Some(plans) => plans,
                        None if command_ahead => ready
                            .candidate
                            .take()
                            .expect("command lookahead has the current candidate")?,
                        None => {
                            let _wait = infr_core::timeline::span("decode_prepare_wait");
                            pipeline.take(step)??
                        }
                    };
                    if command_ahead && step + 1 < max_new {
                        if ready.candidate.is_none() {
                            let _wait = infr_core::timeline::span("decode_prepare_wait");
                            ready.candidate = Some(match pipeline.pending_step() {
                                Some(pending) => pipeline
                                    .take(pending)
                                    .map_err(anyhow::Error::from)
                                    .and_then(|candidate| candidate),
                                None => prepare_decode_plans(step + 1),
                            });
                        }
                        if step + 2 < max_new && ready.candidate.as_ref().is_some_and(Result::is_ok)
                        {
                            // Only CPU plans run two steps ahead. A failed submission is retried
                            // synchronously if that future step is actually needed.
                            let _ = pipeline
                                .schedule(step + 2, (step + 2, infr_core::timeline::context()));
                        }
                    }
                    if current_plans.logits_rows != logits_rows
                        || current_plans.batch_argmax != batch_argmax
                        || current_plans.batch_gpu_sample != batch_gpu_sample
                    {
                        return Err(anyhow!(
                            "prepared Decode sampling shape changed unexpectedly"
                        ));
                    }
                    ensure_kv_depth!(positions[0] + 1);
                    for (peer, &position) in parallel.peers.iter_mut().zip(&positions[1..]) {
                        peer.ensure_segmented_depth(be, c, position + 1)?;
                    }
                    let ids = curs
                        .iter()
                        .zip(&positions)
                        .map(|(tokens, &position)| tokens[position] as i32)
                        .collect::<Vec<_>>();
                    let position_rows = positions
                        .iter()
                        .zip(parallel.mrope_plans)
                        .map(|(&position, plan)| mrope_token_position(*plan, position))
                        .collect::<AResult<Vec<_>>>()?;
                    be.upload(ids_buf.as_ref(), bytemuck::cast_slice(&ids))
                        .map_err(|e| anyhow!("{e}"))?;
                    be.upload(pos_batch.as_ref(), bytemuck::cast_slice(&position_rows))
                        .map_err(|e| anyhow!("{e}"))?;

                    let mut ple_ticket = if c.qwen4exp {
                        let ticket = next_ple_ticket.take().unwrap_or_else(|| {
                            ple_ticket_carry::Ticket::new(
                                step,
                                submit_ple_batch(
                                    ple_worker.as_deref(),
                                    &curs,
                                    positions.iter().copied(),
                                    c.ple_ngram_size,
                                ),
                                drain_ple_ticket,
                            )
                        });
                        Some(ticket.validate(step)?)
                    } else {
                        None
                    };
                    let full_graph = resident_full_graph_decode(
                        c,
                        ec,
                        be.name(),
                        lanes,
                        sample_from,
                        capture_hidden,
                        has_multimodal_lane,
                        positions.iter().copied().max().unwrap_or(0) + 1,
                    );
                    if current_plans.full_graph != full_graph {
                        return Err(anyhow!("prepared Decode graph mode changed unexpectedly"));
                    }
                    let mut first_layer = if full_graph {
                        if current_plans.first.is_some() {
                            return Err(anyhow!(
                                "prepared split Decode L0 plan for a full-graph step"
                            ));
                        }
                        None
                    } else {
                        let (plan0, h0) = current_plans
                            .first
                            .take()
                            .ok_or_else(|| anyhow!("missing prepared Decode L0 plan"))?;
                        let mut b0 = Bindings::new();
                        b0.bind(
                            h0.tok_ids.expect("GPU embedding needs ids"),
                            ids_buf.as_ref(),
                        );
                        b0.bind(h0.hidden, hidden_batch.as_ref());
                        b0.bind(h0.positions, pos_batch.as_ref());
                        bind_parallel_layer_io(
                            &mut b0,
                            &h0,
                            c.n_layer,
                            rf_buf,
                            yff_buf,
                            &kbufs[..],
                            &vbufs[..],
                            &qsa_kbufs[..],
                            &qsa_cbufs[..],
                            &mrope_history_buf,
                            peer_mrope_history_bufs.as_deref(),
                            &wbufs[..],
                            qwen_wide_buf,
                            ple_embd_buf,
                            ple_state_buf,
                            wide_batch.as_deref(),
                            None,
                            &*parallel.peers,
                            None,
                            independent_rows,
                        );
                        Some((plan0, b0))
                    };
                    if let Some(t0) = profile_front_t0 {
                        profile_front += t0.elapsed();
                    }
                    drop(timeline_front);
                    let (plan1, h1) = current_plans.main;
                    let profile_main_setup_t0 = profile_cohort.then(std::time::Instant::now);
                    let mut b1 = Bindings::new();
                    if full_graph {
                        b1.bind(
                            h1.tok_ids.expect("full Decode graph embeds token ids"),
                            ids_buf.as_ref(),
                        );
                    }
                    b1.bind(h1.hidden, hidden_batch.as_ref());
                    b1.bind(h1.positions, pos_batch.as_ref());
                    bind_parallel_layer_io(
                        &mut b1,
                        &h1,
                        c.n_layer,
                        rf_buf,
                        yff_buf,
                        &kbufs[..],
                        &vbufs[..],
                        &qsa_kbufs[..],
                        &qsa_cbufs[..],
                        &mrope_history_buf,
                        peer_mrope_history_bufs.as_deref(),
                        &wbufs[..],
                        qwen_wide_buf,
                        ple_embd_buf,
                        ple_state_buf,
                        wide_batch.as_deref(),
                        ple_batch.as_deref(),
                        &*parallel.peers,
                        None,
                        independent_rows,
                    );
                    if logits_rows > 0 {
                        b1.bind(
                            h1.logits.expect("parallel token build has logits"),
                            logits_batch.as_ref(),
                        );
                    }
                    if let Some(buffers) = gpu_penalty_buffers
                        .as_ref()
                        .filter(|_| h1.penalty_io.is_some())
                    {
                        buffers.upload(
                            be,
                            (sample_from..lanes).map(|lane| {
                                GpuPenaltyBuffers::control_row(
                                    parallel.samplers[lane].penalties(),
                                    penalty_previous[lane],
                                    lane,
                                )
                            }),
                        )?;
                        buffers.bind(&mut b1, &h1);
                    }
                    if batch_argmax {
                        b1.bind(
                            h1.tok_id.expect("parallel greedy token step has ids"),
                            ids_out.as_ref(),
                        );
                    }
                    if batch_gpu_sample {
                        let uniforms = parallel.samplers[sample_from..]
                            .iter_mut()
                            .map(crate::sampling::ParallelSampler::next_uniform)
                            .collect::<Vec<_>>();
                        be.upload(sample_u.as_ref(), bytemuck::cast_slice(&uniforms))
                            .map_err(|e| anyhow!("{e}"))?;
                        b1.bind(
                            h1.u_in
                                .expect("parallel stochastic token step has a uniform"),
                            sample_u.as_ref(),
                        );
                        b1.bind(
                            h1.tok_id.expect("parallel stochastic token step has an id"),
                            ids_out.as_ref(),
                        );
                    }
                    if let (Some(id), Some(buffer)) = (h1.h_out, hidden_out.as_deref()) {
                        b1.bind(id, buffer);
                    }
                    if let Some(t0) = profile_main_setup_t0 {
                        profile_main_setup += t0.elapsed();
                    }
                    let profile_main_execute_t0 = profile_cohort.then(std::time::Instant::now);
                    let profile_excluded_before =
                        profile_layer0 + profile_ple_wait + profile_ple_upload;
                    let previously_retired = retired_decode_plans.plans.take();
                    let execute_trace_context = infr_core::timeline::context();
                    let mut execute_forward = |next: Option<(&dyn Plan, &Bindings, &[usize])>,
                                               next_stages: Option<ExecutionLookahead<'_>>|
                     -> AResult<()> {
                        let first = first_layer
                            .as_ref()
                            .map(|(plan, bindings)| ExecutionStage::new(plan.as_ref(), bindings));
                        let mut layer0_started = None;
                        let mut input_ready = |stage| -> infr_core::error::Result<()> {
                            if first.is_some() && stage == 0 {
                                layer0_started = Some(std::time::Instant::now());
                                return Ok(());
                            }
                            if let Some(started) = layer0_started {
                                if profile_cohort {
                                    profile_layer0 += started.elapsed();
                                }
                            }
                            let result = (|| -> AResult<()> {
                                if let Some(ticket) = ple_ticket.take() {
                                    let wait_started = profile_cohort.then(std::time::Instant::now);
                                    let timeline_wait = infr_core::timeline::span("PLE_wait");
                                    let ple_rows = ticket.take().wait()?;
                                    if let Some(started) = wait_started {
                                        profile_ple_wait += started.elapsed();
                                    }
                                    drop(timeline_wait);
                                    let expected = lanes * ple_row.expect("Qwen3.8 has a PLE row");
                                    anyhow::ensure!(
                                        ple_rows.len() == expected,
                                        "parallel PLE produced {} values, expected {expected}",
                                        ple_rows.len()
                                    );
                                    let upload_started =
                                        profile_cohort.then(std::time::Instant::now);
                                    let upload_span = infr_core::timeline::span("PLE_upload");
                                    be.upload(
                                        ple_batch
                                            .as_deref()
                                            .expect("Qwen3.8 parallel Decode has a PLE buffer"),
                                        bytemuck::cast_slice(ple_rows.as_slice()),
                                    )
                                    .map_err(|e| anyhow!("{e}"))?;
                                    drop(upload_span);
                                    if let Some(started) = upload_started {
                                        profile_ple_upload += started.elapsed();
                                    }
                                }
                                Ok(())
                            })();
                            result.map_err(|error| infr_core::error::backend(error.to_string()))
                        };
                        let main = ExecutionStage::new(plan1.as_ref(), &b1);
                        let main =
                            if c.qwen4exp && first.is_some() && !ec.spec.mtp && !capture_hidden {
                                main.with_independent_host_inputs(h1.ple_embd.as_slice())
                            } else {
                                main
                            };
                        execute_parallel_token_forward(
                            be,
                            c.qwen4exp,
                            ec.spec.mtp || capture_hidden,
                            first,
                            main,
                            &mut input_ready,
                            next,
                            next_stages,
                        )
                        .map_err(|e| anyhow!("{e}"))
                    };
                    if command_ahead {
                        let next = ready.candidate.as_ref().and_then(|candidate| {
                            let candidate = candidate.as_ref().ok()?;
                            if lanes > 1
                                && (candidate.logits_rows != lanes
                                    || !command_ahead_cohort_ready(
                                        &positions,
                                        parallel.prompt_ends,
                                    ))
                            {
                                return None;
                            }
                            let (plan, handles) = if candidate.full_graph {
                                &candidate.main
                            } else {
                                candidate.first.as_ref()?
                            };
                            let bind_future = |handles: &DecodeHandles, is_main: bool| {
                                if full_graph
                                    && candidate.full_graph
                                    && candidate.logits_rows == logits_rows
                                    && candidate.batch_argmax == batch_argmax
                                    && candidate.batch_gpu_sample == batch_gpu_sample
                                    && handles == &h1
                                {
                                    return b1.clone();
                                }
                                let mut bindings = Bindings::new();
                                if let Some(id) = handles.tok_ids {
                                    bindings.bind(id, ids_buf.as_ref());
                                }
                                bindings.bind(handles.hidden, hidden_batch.as_ref());
                                bindings.bind(handles.positions, pos_batch.as_ref());
                                bind_parallel_layer_io(
                                    &mut bindings,
                                    handles,
                                    c.n_layer,
                                    rf_buf,
                                    yff_buf,
                                    &kbufs[..],
                                    &vbufs[..],
                                    &qsa_kbufs[..],
                                    &qsa_cbufs[..],
                                    &mrope_history_buf,
                                    peer_mrope_history_bufs.as_deref(),
                                    &wbufs[..],
                                    qwen_wide_buf,
                                    ple_embd_buf,
                                    ple_state_buf,
                                    wide_batch.as_deref(),
                                    if is_main { ple_batch.as_deref() } else { None },
                                    &*parallel.peers,
                                    None,
                                    independent_rows,
                                );
                                if is_main {
                                    if let Some(id) = handles.logits {
                                        bindings.bind(id, logits_batch.as_ref());
                                    }
                                    if let Some(id) = handles.tok_id {
                                        bindings.bind(id, ids_out.as_ref());
                                    }
                                    if let Some(id) = handles.u_in {
                                        bindings.bind(id, sample_u.as_ref());
                                    }
                                    if let Some(buffers) = gpu_penalty_buffers.as_ref() {
                                        buffers.bind(&mut bindings, handles);
                                    }
                                    if let (Some(id), Some(buffer)) =
                                        (handles.h_out, hidden_out.as_deref())
                                    {
                                        bindings.bind(id, buffer);
                                    }
                                }
                                bindings
                            };
                            let bindings = bind_future(handles, candidate.full_graph);
                            let positions = positions
                                .iter()
                                .map(|&pos| pos.checked_add(1))
                                .collect::<Option<Vec<_>>>()?;
                            let tail = (c.qwen4exp
                                && !full_graph
                                && !candidate.full_graph
                                && sample_from == 0
                                && candidate.logits_rows == lanes
                                && !ec.spec.mtp
                                && !capture_hidden
                                && decode_stages_enabled(be, false))
                            .then(|| {
                                (
                                    candidate.main.0.as_ref(),
                                    bind_future(&candidate.main.1, true),
                                )
                            });
                            Some((plan.as_ref(), bindings, positions, tail))
                        });
                        let next_stages = next.as_ref().and_then(|(plan, bindings, _, tail)| {
                            tail.as_ref().map(|(tail, tail_bindings)| {
                                [
                                    ExecutionStage::new(*plan, bindings),
                                    ExecutionStage::new(*tail, tail_bindings),
                                ]
                            })
                        });
                        let next_bundle = next_stages.as_ref().zip(next.as_ref()).map(
                            |(stages, (_, _, positions, _))| {
                                ExecutionLookahead::new(stages, positions)
                            },
                        );
                        execute_forward(
                            next.as_ref().map(|(plan, bindings, positions, _)| {
                                (*plan, bindings, positions.as_slice())
                            }),
                            next_bundle,
                        )?;
                        drop(next);
                        drop(previously_retired);
                    } else if pipeline.is_async() {
                        if step + 1 < max_new {
                            pipeline.schedule(step + 1, (step + 1, execute_trace_context))?;
                        }
                        execute_forward(None, None)?;
                        // Executed plans may own replay commands: retire them under the execution gate,
                        // never on the CPU-only preparation worker while another execute uses the queue.
                        drop(previously_retired);
                    } else {
                        let (execute_result, next_plans_result) = rayon::join(
                            || {
                                let _trace_context =
                                    infr_core::timeline::scoped_context(execute_trace_context);
                                execute_forward(None, None)
                            },
                            || {
                                if step + 1 < max_new {
                                    prepare_decode_plans(step + 1).map(Some)
                                } else {
                                    Ok(None)
                                }
                            },
                        );
                        execute_result?;
                        drop(previously_retired);
                        prepared_decode_plans = next_plans_result?;
                    }
                    let retired_first = first_layer.take().map(|(plan, bindings)| {
                        drop(bindings);
                        plan
                    });
                    retired_decode_plans.plans = Some((retired_first, plan1));
                    if let Some(t0) = profile_main_execute_t0 {
                        let excluded = profile_layer0 + profile_ple_wait + profile_ple_upload
                            - profile_excluded_before;
                        profile_main_execute += t0.elapsed().saturating_sub(excluded);
                    }

                    let profile_tail_t0 = profile_cohort.then(std::time::Instant::now);
                    let _timeline_tail = infr_core::timeline::span("step_tail");
                    let timeline_readback = infr_core::timeline::span("decode_result_readback");
                    if let (Some(buffer), Some(hidden)) =
                        (hidden_out.as_deref(), parallel.hidden.as_deref_mut())
                    {
                        be.download(buffer, bytemuck::cast_slice_mut(&mut hidden_step))
                            .map_err(|e| anyhow!("{e}"))?;
                        for (lane, rows) in hidden.iter_mut().enumerate() {
                            let start = lane * hidden_width;
                            rows.extend_from_slice(&hidden_step[start..start + hidden_width]);
                        }
                    }
                    let mut next = vec![0u32; logits_rows];
                    if batch_argmax || batch_gpu_sample {
                        be.download(ids_out.as_ref(), bytemuck::cast_slice_mut(&mut next))
                            .map_err(|e| anyhow!("{e}"))?;
                        for (row, token) in next.iter_mut().enumerate() {
                            *token = crate::sampling::ensure_sampled_token(
                                *token,
                                c.vocab,
                                &format!("parallel GPU sample row {row}"),
                            )?;
                        }
                        let needs_reasoning_repair =
                            next.iter().enumerate().any(|(row, &token)| {
                                parallel.reasoning_guards[sample_from + row].blocks(
                                    c,
                                    token,
                                    ec.sampling.ignore_eos,
                                )
                            });
                        if needs_reasoning_repair {
                            let mut logits = vec![0f32; logits_rows * c.vocab];
                            be.download(
                                logits_batch.as_ref(),
                                bytemuck::cast_slice_mut(&mut logits),
                            )
                            .map_err(|e| anyhow!("{e}"))?;
                            for row in 0..logits_rows {
                                let lane = sample_from + row;
                                let row_logits = &mut logits[row * c.vocab..(row + 1) * c.vocab];
                                crate::sampling::ensure_finite_logits(
                                    row_logits,
                                    &format!("parallel EOS repair row {row}"),
                                )?;
                                if !parallel.reasoning_guards[lane].blocks(
                                    c,
                                    next[row],
                                    ec.sampling.ignore_eos,
                                ) {
                                    continue;
                                }
                                let blocked = next[row];
                                parallel.reasoning_guards[lane].mask_eos(c, row_logits);
                                next[row] = parallel.samplers[lane].sample_penalized(row_logits);
                                tracing::warn!(
                            lane,
                            blocked_token = blocked,
                            replacement_token = next[row],
                            "Qwen3.8 suppressed premature EOS inside an open reasoning block"
                        );
                            }
                        }
                        for (row, &token) in next.iter().enumerate() {
                            let lane = sample_from + row;
                            parallel.samplers[lane].observe(token);
                            penalty_previous[lane] = Some(token);
                        }
                    } else if logits_rows > 0 {
                        let mut logits = vec![0f32; logits_rows * c.vocab];
                        be.download(logits_batch.as_ref(), bytemuck::cast_slice_mut(&mut logits))
                            .map_err(|e| anyhow!("{e}"))?;
                        for row in 0..logits_rows {
                            let lane = sample_from + row;
                            let logits = &mut logits[row * c.vocab..(row + 1) * c.vocab];
                            crate::sampling::ensure_finite_logits(
                                logits,
                                &format!("parallel host sample row {row}"),
                            )?;
                            if !ec.sampling.ignore_eos {
                                parallel.reasoning_guards[lane].mask_eos(c, logits);
                            }
                            next[row] = parallel.samplers[lane].sample(logits);
                        }
                    }
                    drop(timeline_readback);
                    let timeline_state = infr_core::timeline::span("decode_result_state_update");
                    for (written, &position) in last_written.iter_mut().zip(&positions) {
                        *written = Some(position);
                    }
                    for lane in 0..lanes {
                        for (index, boundary) in
                            parallel.checkpoint_boundaries[lane].iter().enumerate()
                        {
                            if Some(positions[lane] + 1) == *boundary {
                                if lane == 0 {
                                    if let Some(checkpoint) = turn_recurrent_ckpts[index].as_mut() {
                                        checkpoint.snapshot_all(
                                            be,
                                            &kbufs[..],
                                            &vbufs[..],
                                            ple_state_buf.as_deref(),
                                        )?;
                                    }
                                } else {
                                    let slot = &mut parallel.peers[lane - 1];
                                    if let Some(checkpoint) =
                                        slot.turn_recurrent_ckpts[index].as_mut()
                                    {
                                        checkpoint.snapshot_all(
                                            be,
                                            &slot.kbufs,
                                            &slot.vbufs,
                                            slot.ple_state_buf.as_deref(),
                                        )?;
                                    }
                                }
                            }
                        }
                    }
                    let step_secs = step_t0.elapsed().as_secs_f64();
                    for lane in 0..sample_from {
                        prompt_secs[lane] += step_secs;
                    }
                    for lane in sample_from..lanes {
                        decode_secs[lane] += step_secs;
                    }
                    drop(timeline_state);
                    let timeline_output = infr_core::timeline::span("decode_output_ack");
                    let should_stop = deliver_parallel_token_step(
                        c,
                        ec.sampling.ignore_eos,
                        sample_from,
                        &next,
                        &mut generated,
                        &mut curs,
                        parallel.reasoning_guards,
                        &mut parallel.on_token,
                        req,
                        parallel.yield_requested,
                    );
                    drop(timeline_output);
                    if c.qwen4exp && !should_stop && step + 1 < max_new {
                        let _timeline_ple_submit =
                            infr_core::timeline::span("decode_next_ple_submit");
                        // All lane ACKs are resolved; only host gathering runs ahead of the next step.
                        next_ple_ticket = Some(ple_ticket_carry::Ticket::new(
                            step + 1,
                            submit_ple_batch(
                                ple_worker.as_deref(),
                                &curs,
                                positions.iter().map(|&position| position + 1),
                                c.ple_ngram_size,
                            ),
                            drain_ple_ticket,
                        ));
                    }
                    if let Some(t0) = profile_tail_t0 {
                        profile_tail += t0.elapsed();
                    }
                    profile_steps += 1;
                    profile_decode_rows += logits_rows;
                    profile_prefill_rows += sample_from;
                    if should_stop {
                        break;
                    }
                }
                let _gate = req.and_then(|request| request.gate_pass());
                drop(retired_decode_plans.plans.take());
                Ok(())
            },
        )?;

        let profile_teardown_t0 = profile_cohort.then(std::time::Instant::now);
        *cached = resident_after_gen(&curs[0], last_written[0]);
        for ((slot, tokens), written) in parallel
            .peers
            .iter_mut()
            .zip(&curs[1..])
            .zip(&last_written[1..])
        {
            slot.cached = resident_after_gen(tokens, *written);
        }
        let total_generated = generated.iter().map(Vec::len).sum();
        parallel
            .peer_outputs
            .extend(generated.iter().skip(1).cloned());
        parallel.prompt_secs.extend(prompt_secs);
        parallel.decode_secs.extend(decode_secs);
        let profile_teardown =
            profile_teardown_t0.map_or(std::time::Duration::ZERO, |t| t.elapsed());
        if let (Some(cohort_t0), Some(before), Some(timeline_before), Some(layers_before)) = (
            profile_cohort_t0,
            profile_before,
            profile_timeline_before,
            profile_layers_before,
        ) {
            let wall = cohort_t0.elapsed();
            let phases = profile_once
                + profile_front
                + profile_layer0
                + profile_ple_wait
                + profile_ple_upload
                + profile_main_setup
                + profile_main_execute
                + profile_tail
                + profile_teardown;
            let after = infr_core::pager_profile::snapshot();
            let timeline_after = infr_core::pager_profile::device_timeline_snapshot();
            let layers_after = infr_core::pager_profile::paged_moe_layer_snapshot();
            let delta = |new: u64, old: u64| new.saturating_sub(old);
            let ms = |duration: std::time::Duration| duration.as_secs_f64() * 1e3;
            let ns_ms = |ns: u64| ns as f64 / 1e6;
            let mib = |bytes: u64| bytes as f64 / (1u64 << 20) as f64;
            let gpu_hits = delta(after.gpu_hits, before.gpu_hits);
            let gpu_misses = delta(after.gpu_misses, before.gpu_misses);
            let host_hits = delta(after.host_hits, before.host_hits);
            let host_misses = delta(after.host_misses, before.host_misses);
            let main_busy_ns = delta(timeline_after.main_busy_ns, timeline_before.main_busy_ns);
            let dma_busy_ns = delta(timeline_after.dma_busy_ns, timeline_before.dma_busy_ns);
            let overlap_ns = delta(timeline_after.overlap_ns, timeline_before.overlap_ns);
            let gpu_union_ns = main_busy_ns
                .saturating_add(dma_busy_ns)
                .saturating_sub(overlap_ns);
            let backend_execute_ns = delta(after.backend_execute_ns, before.backend_execute_ns);
            let backend_setup_ns = delta(after.backend_setup_ns, before.backend_setup_ns);
            let recorder_acquire_ns = delta(
                after.command_recorder_acquire_ns,
                before.command_recorder_acquire_ns,
            );
            let command_record_ns = delta(after.command_record_ns, before.command_record_ns);
            let queue_submit_ns = delta(after.queue_submit_ns, before.queue_submit_ns);
            let sync_wait_ns = delta(after.sync_wait_ns, before.sync_wait_ns);
            let host_accounted_ns = backend_setup_ns
                .saturating_add(recorder_acquire_ns)
                .saturating_add(command_record_ns)
                .saturating_add(queue_submit_ns)
                .saturating_add(sync_wait_ns);
            let backend_gpu_gap_ns = backend_execute_ns.saturating_sub(gpu_union_ns);
            let backend_residual_ns = backend_execute_ns.saturating_sub(host_accounted_ns);
            let per_step_ms = |ns: u64| {
                if profile_steps == 0 {
                    0.0
                } else {
                    ns as f64 / 1e6 / profile_steps as f64
                }
            };
            let rows = profile_decode_rows + profile_prefill_rows;
            tracing::info!(
                "[parallel-token-profile] lanes={} steps={} rows={} decode_rows={} prefill_rows={} wall={:.1}ms row_rate={:.1}/s once={:.1}ms front={:.1}ms layer0={:.1}ms ple_wait={:.1}ms ple_upload={:.1}ms main_setup={:.1}ms main_execute={:.1}ms tail={:.1}ms teardown={:.1}ms unaccounted={:.1}ms",
                lanes,
                profile_steps,
                rows,
                profile_decode_rows,
                profile_prefill_rows,
                ms(wall),
                if wall.is_zero() {
                    0.0
                } else {
                    rows as f64 / wall.as_secs_f64()
                },
                ms(profile_once),
                ms(profile_front),
                ms(profile_layer0),
                ms(profile_ple_wait),
                ms(profile_ple_upload),
                ms(profile_main_setup),
                ms(profile_main_execute),
                ms(profile_tail),
                ms(profile_teardown),
                ms(wall.saturating_sub(phases)),
            );
            tracing::info!(
                "[parallel-token-pager] gpu_hits={} gpu_misses={} hit_rate={:.1}% evictions={} lookup={:.1}ms host_hits={} host_misses={} host_wait={:.1}ms host_read={:.1}MiB/{:.1}ms mmap={:.1}MiB/{:.1}ms push={:.1}MiB/{:.1}ms dma={:.1}MiB gpu_copy={:.1}ms gpu_main={:.1}ms gpu_dma={:.1}ms overlap={:.1}ms dma_hidden={:.1}% queue_submits={} submit_cpu={:.1}ms sync={:.1}ms paging_sync={:.1}ms backend_execute={:.1}ms setup={:.1}ms ple_plan={:.1}ms ple_work={:.1}ms ple_wait={:.1}ms ple_upload={:.1}ms",
                gpu_hits,
                gpu_misses,
                if gpu_hits + gpu_misses == 0 {
                    100.0
                } else {
                    100.0 * gpu_hits as f64 / (gpu_hits + gpu_misses) as f64
                },
                delta(after.gpu_evictions, before.gpu_evictions),
                ns_ms(delta(after.gpu_lookup_ns, before.gpu_lookup_ns)),
                host_hits,
                host_misses,
                ns_ms(delta(after.host_wait_ns, before.host_wait_ns)),
                mib(delta(after.host_read_bytes, before.host_read_bytes)),
                ns_ms(delta(after.host_read_ns, before.host_read_ns)),
                mib(delta(after.mmap_fallback_bytes, before.mmap_fallback_bytes)),
                ns_ms(delta(after.mmap_fallback_ns, before.mmap_fallback_ns)),
                mib(delta(after.memcpy_bytes, before.memcpy_bytes)),
                ns_ms(delta(after.memcpy_ns, before.memcpy_ns)),
                mib(delta(
                    after.dedicated_transfer_bytes,
                    before.dedicated_transfer_bytes
                )),
                ns_ms(delta(
                    after.dedicated_transfer_gpu_ns,
                    before.dedicated_transfer_gpu_ns
                )),
                ns_ms(main_busy_ns),
                ns_ms(dma_busy_ns),
                ns_ms(overlap_ns),
                if dma_busy_ns == 0 {
                    0.0
                } else {
                    100.0 * overlap_ns as f64 / dma_busy_ns as f64
                },
                delta(after.queue_submits, before.queue_submits),
                ns_ms(queue_submit_ns),
                ns_ms(sync_wait_ns),
                ns_ms(delta(after.paging_sync_wait_ns, before.paging_sync_wait_ns)),
                ns_ms(backend_execute_ns),
                ns_ms(backend_setup_ns),
                ns_ms(delta(after.ple_plan_ns, before.ple_plan_ns)),
                ns_ms(delta(after.ple_work_ns, before.ple_work_ns)),
                ns_ms(delta(after.ple_wait_ns, before.ple_wait_ns)),
                ns_ms(delta(after.ple_upload_ns, before.ple_upload_ns)),
            );
            tracing::info!(
                "[parallel-token-gap] backend={:.1}ms gpu_union={:.1}ms backend_minus_gpu={:.1}ms ({:.3}ms/step) host_accounted={:.1}ms closure={:.1}% setup={:.1}ms acquire={:.1}ms record={:.1}ms submit={:.1}ms sync={:.1}ms residual={:.1}ms ({:.3}ms/step)",
                ns_ms(backend_execute_ns),
                ns_ms(gpu_union_ns),
                ns_ms(backend_gpu_gap_ns),
                per_step_ms(backend_gpu_gap_ns),
                ns_ms(host_accounted_ns),
                if backend_execute_ns == 0 {
                    100.0
                } else {
                    100.0 * host_accounted_ns.min(backend_execute_ns) as f64
                        / backend_execute_ns as f64
                },
                ns_ms(backend_setup_ns),
                ns_ms(recorder_acquire_ns),
                ns_ms(command_record_ns),
                ns_ms(queue_submit_ns),
                ns_ms(sync_wait_ns),
                ns_ms(backend_residual_ns),
                per_step_ms(backend_residual_ns),
            );
            tracing::info!(
                "[parallel-token-host] record_segments={} record_span={:.1}ms recorder_acquires={} acquire={:.1}ms queue_idle={}({:.1}ms) fence={}({:.1}ms) paging_sync={}({:.1}ms) staging_acquire={}({:.1}ms) staging_wait={}({:.1}ms) dma_submit_cpu={:.1}ms dma_slot_wait={}({:.1}ms) dma_timeline_wait={}({:.1}ms) setup_layout={:.1}ms setup_scratch={:.1}ms setup_rope={:.1}ms setup_fusion={:.1}ms setup_moe_scan={:.1}ms",
                delta(
                    after.command_record_segments,
                    before.command_record_segments
                ),
                ns_ms(command_record_ns),
                delta(
                    after.command_recorder_acquires,
                    before.command_recorder_acquires
                ),
                ns_ms(recorder_acquire_ns),
                delta(after.queue_idle_waits, before.queue_idle_waits),
                ns_ms(delta(
                    after.queue_idle_wait_ns,
                    before.queue_idle_wait_ns
                )),
                delta(after.fence_waits, before.fence_waits),
                ns_ms(delta(after.fence_wait_ns, before.fence_wait_ns)),
                delta(after.paging_sync_waits, before.paging_sync_waits),
                ns_ms(delta(
                    after.paging_sync_wait_ns,
                    before.paging_sync_wait_ns
                )),
                delta(after.staging_acquires, before.staging_acquires),
                ns_ms(delta(
                    after.staging_acquire_ns,
                    before.staging_acquire_ns
                )),
                delta(after.staging_waits, before.staging_waits),
                ns_ms(delta(after.staging_wait_ns, before.staging_wait_ns)),
                ns_ms(delta(
                    after.dedicated_transfer_submit_cpu_ns,
                    before.dedicated_transfer_submit_cpu_ns
                )),
                delta(
                    after.dedicated_transfer_slot_waits,
                    before.dedicated_transfer_slot_waits
                ),
                ns_ms(delta(
                    after.dedicated_transfer_slot_wait_ns,
                    before.dedicated_transfer_slot_wait_ns
                )),
                delta(
                    after.dedicated_transfer_timeline_waits,
                    before.dedicated_transfer_timeline_waits
                ),
                ns_ms(delta(
                    after.dedicated_transfer_timeline_wait_ns,
                    before.dedicated_transfer_timeline_wait_ns
                )),
                ns_ms(delta(
                    after.backend_setup_layout_ns,
                    before.backend_setup_layout_ns
                )),
                ns_ms(delta(
                    after.backend_setup_phase_scratch_ns,
                    before.backend_setup_phase_scratch_ns
                )),
                ns_ms(delta(
                    after.backend_setup_rope_ns,
                    before.backend_setup_rope_ns
                )),
                ns_ms(delta(
                    after.backend_setup_fusion_ns,
                    before.backend_setup_fusion_ns
                )),
                ns_ms(delta(
                    after.backend_setup_paged_moe_scan_ns,
                    before.backend_setup_paged_moe_scan_ns
                )),
            );
            let prefetch_ram_bytes = delta(
                after.decode_prefetch_ram_bytes,
                before.decode_prefetch_ram_bytes,
            );
            let prefetch_ram_ns =
                delta(after.decode_prefetch_ram_ns, before.decode_prefetch_ram_ns);
            tracing::info!(
                "[parallel-token-prefetch] calibrations={} candidates={} resident={} loading={} ram_experts={} ram={:.1}MiB/{:.1}ms effective_bw={:.2}GiB/s deadline_stops={} overruns={} target_finishes={} finish_wall={:.1}ms quiesce_lock={}({:.1}ms)",
                delta(
                    after.decode_prefetch_calibrations,
                    before.decode_prefetch_calibrations
                ),
                delta(
                    after.decode_prefetch_candidates,
                    before.decode_prefetch_candidates
                ),
                delta(
                    after.decode_prefetch_vram_resident,
                    before.decode_prefetch_vram_resident
                ),
                delta(
                    after.decode_prefetch_host_loading,
                    before.decode_prefetch_host_loading
                ),
                delta(
                    after.decode_prefetch_ram_experts,
                    before.decode_prefetch_ram_experts
                ),
                mib(prefetch_ram_bytes),
                ns_ms(prefetch_ram_ns),
                if prefetch_ram_ns == 0 {
                    0.0
                } else {
                    prefetch_ram_bytes as f64 * 1e9
                        / ((1u64 << 30) as f64 * prefetch_ram_ns as f64)
                },
                delta(
                    after.decode_prefetch_deadline_stops,
                    before.decode_prefetch_deadline_stops
                ),
                delta(
                    after.decode_prefetch_overruns,
                    before.decode_prefetch_overruns
                ),
                delta(
                    after.decode_prefetch_target_finishes,
                    before.decode_prefetch_target_finishes
                ),
                ns_ms(delta(
                    after.decode_prefetch_target_finish_ns,
                    before.decode_prefetch_target_finish_ns
                )),
                delta(
                    after.decode_prefetch_quiesce_lock_waits,
                    before.decode_prefetch_quiesce_lock_waits
                ),
                ns_ms(delta(
                    after.decode_prefetch_quiesce_lock_wait_ns,
                    before.decode_prefetch_quiesce_lock_wait_ns
                )),
            );
            for (layer, layer_after) in layers_after.into_iter().enumerate() {
                let layer_before = layers_before.get(layer).copied().unwrap_or_default();
                let stats = layer_after.saturating_sub(layer_before);
                if stats.calls == 0 {
                    continue;
                }
                tracing::info!(
                    "[parallel-token-layer] layer={} calls={} wall={:.1}ms host_outside_sync={:.1}ms paging_sync={}({:.1}ms) main_done={:.1}ms dma_done={:.1}ms gpu_hits={} gpu_misses={} evictions={} push={:.1}MiB/{:.1}ms dma={:.1}MiB dma_submits={} queue_submits={} submit_cpu={:.1}ms record_segments={} record_span={:.1}ms recorder_acquire={:.1}ms staging_wait={:.1}ms dma_slot_wait={:.1}ms dma_timeline_wait={:.1}ms",
                    layer,
                    stats.calls,
                    ns_ms(stats.wall_ns),
                    ns_ms(stats.wall_ns.saturating_sub(stats.paging_sync_wait_ns)),
                    stats.paging_sync_waits,
                    ns_ms(stats.paging_sync_wait_ns),
                    ns_ms(stats.main_done_ns),
                    ns_ms(stats.dma_done_ns),
                    stats.gpu_hits,
                    stats.gpu_misses,
                    stats.gpu_evictions,
                    mib(stats.memcpy_bytes),
                    ns_ms(stats.memcpy_ns),
                    mib(stats.dedicated_transfer_bytes),
                    stats.dedicated_transfer_submits,
                    stats.queue_submits,
                    ns_ms(stats.queue_submit_ns),
                    stats.command_record_segments,
                    ns_ms(stats.command_record_ns),
                    ns_ms(stats.command_recorder_acquire_ns),
                    ns_ms(stats.staging_wait_ns),
                    ns_ms(stats.dedicated_transfer_slot_wait_ns),
                    ns_ms(stats.dedicated_transfer_timeline_wait_ns),
                );
            }
        }
        return Ok((
            generated.remove(0),
            GenStats {
                n_prompt: 0,
                n_cached: start,
                prompt_secs: 0.0,
                n_gen: total_generated,
                decode_secs: 0.0,
            },
        ));
    }

    // The per-call decode IO buffers. These are `be.alloc`s, and on Vulkan an `alloc` zero-fills
    // through a one-shot command buffer — i.e. it RECORDS, so it needs the baton exactly like a
    // step does (see `StepGate`: the command pool is externally synchronised, and the backend hands
    // its handle out from under the mutex). Scoped so the baton is released before the prefill loop
    // below, which takes its own per-chunk turn.
    let (tok_id_buf, dec_ids_buf, u_buf, pos4_buf) = {
        let _gp = req.and_then(|r| r.gate_pass());
        let tok_id_buf = be
            .alloc(4, BufferUsage::Readback)
            .map_err(|e| anyhow!("{e}"))?;
        // GPU embed gather: the decode loop's 4-byte token-id input (replaces the n_embd*4 host
        // embed + hidden upload when `gpu_embed`).
        let dec_ids_buf = be
            .alloc(4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        // GPU stochastic sampling: the host-drawn uniform(s) for `Op::Sample`'s `u` Input — a 64-slot
        // ring (mirrors the chained id-log ring), indexed by `pos & 63` in BOTH the per-token and
        // chained paths so a record-once recording can be replayed either way (see adapter.rs
        // `Recorder::sample_topk_chain`). Sized 64*4 unconditionally: the same buffer is bound whether
        // or not this decode ever actually chains.
        let u_buf = be
            .alloc(64 * 4, BufferUsage::Staging)
            .map_err(|e| anyhow!("{e}"))?;
        let pos4_buf = mm
            .map(|_| be.alloc_uninit(4 * 4, BufferUsage::Staging))
            .transpose()
            .map_err(|e| anyhow!("{e}"))?;
        (tok_id_buf, dec_ids_buf, u_buf, pos4_buf)
    };
    // Host-side mirror of `u_buf`'s 64 slots. `Backend::upload` has no partial-buffer/offset
    // form, so setting one slot re-uploads the whole 256 bytes from this mirror — negligible cost.
    // Positions monotonically increase and are consumed before their slot wraps (mod 64), so no
    // read ever observes a stale draw from 64 tokens ago within the active window.
    let mut u_ring_host = [0f32; 64];
    let gpu_penalty_buffers = if gpu_penalty_graph && (gpu_argmax || gpu_sample) {
        let _gp = req.and_then(|r| r.gate_pass());
        Some(GpuPenaltyBuffers::new(be, c.vocab, &[penalties.as_ref()])?)
    } else {
        None
    };
    let mut penalty_previous = None;
    // Chained decode: when the graph both GATHERS from an id input and SAMPLES an id output,
    // bind them to the SAME buffer — within one iteration the gather reads before the sampler
    // writes, and across chained iterations the sampler's id feeds the next gather directly
    // on-device. Per-token mode is unaffected (the host re-uploads the fed id every step and
    // reads the sampled one back from the same slot).
    let id_out: &dyn Buffer = if gpu_embed {
        dec_ids_buf.as_ref()
    } else {
        tok_id_buf.as_ref()
    };
    // A decode step's two possible per-step inputs, which are INDEPENDENT rather than either/or.
    // The token-id Input exists whenever `build` declared it — for the on-device embed gather, and
    // (deepseek4) for a hash-routed layer's `ffn_gate_tid2eid` selection gather, which needs the
    // ids even when the embedding stayed on the host because `token_embd`'s dtype has no gather
    // kernel. `hidden` is an Input exactly when the embedding did NOT come from the device gather.
    // Both binds live here so the record-once and per-token paths cannot drift apart.
    fn bind_step_input<'b>(
        b: &mut Bindings<'b>,
        h: &DecodeHandles,
        gpu_embed: bool,
        ids_buf: &'b dyn Buffer,
        hidden_buf: &'b dyn Buffer,
    ) {
        if let Some(ids) = h.tok_ids {
            b.bind(ids, ids_buf);
        }
        if !gpu_embed {
            b.bind(h.hidden, hidden_buf);
        }
    }
    let embed_scale = if gemma { (ne as f32).sqrt() } else { 1.0 };
    let mut out = Vec::new();
    let mut cur = prompt.to_vec();
    let mut logits = vec![0f32; c.vocab];
    // INFR_PROF_STAGES=1: report prompt-ingest + decode tok/s to stderr (CPU perf iteration).
    let prof = ec.prof.stages;
    let mut prompt_t = std::time::Duration::ZERO;
    let mut decode_t = std::time::Duration::ZERO;
    let mut decode_n = 0usize;
    let prompt_work = prompt.len().saturating_sub(start);
    let report_progress =
        |phase: infr_core::GenerationPhase, prefill_tokens: usize, completion_tokens: usize| {
            if let Some(req) = req {
                let _progress = infr_core::timeline::span("token_progress_callback");
                let context_tokens = match phase {
                    infr_core::GenerationPhase::Prefill => {
                        start.saturating_add(prefill_tokens).min(prompt.len())
                    }
                    infr_core::GenerationPhase::Decode => {
                        prompt.len().saturating_add(completion_tokens)
                    }
                };
                req.report_progress(infr_core::GenerationProgress {
                    phase,
                    prompt_tokens: prompt.len() as u64,
                    cached_prompt_tokens: start as u64,
                    prefill_tokens: prefill_tokens.min(prompt_work) as u64,
                    completion_tokens: completion_tokens as u64,
                    context_tokens: context_tokens as u64,
                    context_limit: max_ctx as u64,
                });
            }
        };
    // The first exact token count becomes available only after tokenization, slot selection and
    // prefix reconciliation. Publish it before the first forward so a long Prefill is visible even
    // while no text delta exists yet.
    report_progress(infr_core::GenerationPhase::Prefill, 0, 0);
    // `prof.stages` (INFR_PROF_STAGES): split decode per-token wall time into host setup (build
    // graph + compile + bind) vs execute (record + submit + GPU + wait) to guide the
    // record-once-replay decision. Hoisted here, ABOVE the loop — the old read was a `getenv` on
    // EVERY decode step (R6/§10.9).
    let profile_single = c.qwen4exp && infr_core::pager_profile::active();
    let prof_dec = ec.prof.stages || profile_single;
    let mut dec_setup = std::time::Duration::ZERO;
    let mut dec_exec = std::time::Duration::ZERO;
    let mut dec_layer0 = std::time::Duration::ZERO;
    let mut dec_ple = std::time::Duration::ZERO;
    let mut dec_id_readback = std::time::Duration::ZERO;
    let mut decode_profile_before = None;

    // ── batched prefill (dense + adapter-covered MoE; non-E2B models only) ────────────────────
    // Process all-but-the-last prompt tokens in a single graph execution: each Op::Linear runs
    // m=(N-1) activations against every weight row in parallel (O(out_f) rayon tasks, N-1 dots
    // each), reading each weight row ONCE and reusing it across all tokens. This fills the KV
    // cache for positions 0..N-2. The last prompt token is left for the normal decode loop so
    // that the "decode" stats (tok/s) remain meaningful and the first generated token is sampled
    // in the canonical way.
    //
    // Guard: E2B/gemma4 requires a per-(token,layer) host-side input vector that is computed in
    // the per-step loop, so it falls through to the original token-by-token loop below unchanged.
    // Batched MoE prefill needs the adapter's GPU-routed expert path: gate/up AND down each
    // independently in `infr_core::tensor::MOE_MMQ_DTYPES` (split gate/up, what
    // qwen3moe/qwen35moe/llama4 ship, or fused gate_up, diffusion-gemma's/gemma-4-MoE's
    // `ffn_gate_up_exps`) — Q5_0 is what the shipped diffusiongemma-26B-A4B-it-GGUF's down banks
    // use; Q5_1 is what the shipped gemma-4-26B-A4B-it-GGUF's down banks use (29/30 layers);
    // unsloth-dynamic Qwen3.6-MoE (UD) quants mix Q5_K/Q6_K/IQ4_XS into gate/up/down banks across
    // layers; Q2_K/Q3_K is Llama-4-Scout's shipped gate/up (Q2_K) and down (Q3_K); IQ2_S/IQ3_S is
    // the UD-IQ3_S file's expert pair (grid-codebook mmq via shared-LUT staging). Qwen3.8 Flash
    // Next's UD-Q2_K_XL adds IQ2_XS/IQ3_XXS expert banks, covered by their paged MMQ variants.
    // A resident model still needs the ordinary MOE_MMQ_DTYPES eligibility below.
    // `MOE_MMQ_DTYPES` is the SINGLE SOURCE OF TRUTH this closure and the Vulkan adapter's batched
    // `Op::MoeFfn` gate (its `mmq_ok`) both derive from — a mismatch either silently falls back to
    // per-token prefill or compiles a graph the adapter rejects; `moe_mmq_drift_test` (in
    // infr-vulkan, since only that crate links both dtype sets at test time) guards it. NOTE:
    // accepting Q2_K/Q3_K here also flips paged models (Scout: 37 GiB Q2_K/Q3_K experts on a 24 GiB
    // card) onto the batched-chunk `Op::MoeFfn` construction — the Vulkan adapter's paged-buffer
    // interception (`execute_static`, ahead of `lower_op`'s batched/small-m split) routes every
    // paged MoeFfn through `execute_paged_moe`, whose own batched arm runs the same
    // bucket-scatter → dp4a mmq expert-GEMM pipeline against the pager arena
    // (`matmul_mmq_experts_paged`): one residency readback per layer per ubatch chunk instead of
    // one per token, with the mmq GEMM's cross-token expert-bank reuse. (Routing the batched
    // chunk through the paged id-GEMV instead was measured SLOWER than per-token — 14.7 vs
    // 27.6 t/s pp512 — the giant uncoalesced multi-row GEMV loses more to cache-hostile weight
    // re-reads than it saves in readbacks.)
    // `moe_batched_ok` (this `MOE_MMQ_DTYPES` eligibility scan) is a session-stable derivation —
    // computed once in `session_stable` and read here off `stable`.
    // DeepSeek V4 is excluded from the batched path outright. Two reasons, both current: a
    // layer-major span cannot carry its `hc_mult`-wide residual across spans (see the assert in
    // `build`), and no `batch > 1` V4 graph has ever been EXECUTED — the only V4 fixture that
    // exists writes f32 expert banks, so `moe_batched_ok` is false for it and nothing here could
    // have exercised the chunked shape. Per-token prefill is slower and is what the tests run.
    // Qwen3.8's row-aware QSA kernel consumes either F16 or planar-Q8 K/V.
    let batched_prefill_ok = if c.qwen4exp {
        matches!(k_fmt, DType::F16 | DType::Q8_0)
            && matches!(v_fmt, DType::F16 | DType::Q8_0)
            && (be.moe_paged() || moe_batched_ok)
    } else {
        (c.moe.is_none() || moe_batched_ok || (be.moe_paged() && c.deepseek41.is_some()))
            && (!c.deepseek4 || c.deepseek41.is_some())
    };
    let decode_start = if prompt.len() - start > 2 && batched_prefill_ok {
        // Batch-prefill the un-cached suffix, all but the last prompt token (positions
        // start..plen-1; rows 0..start are reused from the session cache) — in UBATCH CHUNKS.
        // One giant graph would scale the internal activation/attention scratch with the whole
        // prompt (an 8B p8000 prefill built a multi-second single submission whose tail work
        // tripped the amdgpu ring watchdog → device lost) and bakes a multi-second unpreemptible
        // submit; fixed-size chunks bound both, exactly like the bespoke path's ubatches.
        // Shared reader (`crate::seam::ubatch_rows`): the SWA ring sizing must cover exactly
        // this chunk height — see `kv_rows`' correctness bound.
        // Prefill vs in-flight decodes (`infr serve --parallel N`): the chunk is the unit of GPU
        // ownership, so a chunk is exactly how long a newly-admitted request's prefill can stall
        // everyone else's decode. Automatic parallel prefill now uses the same profile-selected
        // chunk as a single request (2048 ordinary, 4096 aggressive); INFR_UBATCH_PARALLEL remains
        // the explicit latency-oriented cap. Yield the baton between chunks so the round-robin can
        // interleave prefill with other sequences' decode steps.
        let mut ubatch: usize = if req.is_some_and(crate::sampling::RequestCtx::shares_gpu) {
            crate::seam::ubatch_rows(ec).min(crate::seam::ubatch_rows_parallel(ec))
        } else {
            crate::seam::ubatch_rows(ec)
        };
        let pf_end = prompt.len() - 1;
        let mut prefill_runtime_reserve = None;
        if be.moe_paged() && prefill_uses_layer_ring(c, pf_end.saturating_sub(start), ubatch) {
            let _gp = req.and_then(|request| request.gate_pass());
            ensure_kv_depth!(pf_end);
            let candidates = prefill_runtime_candidates(
                c,
                ec,
                &caps,
                max_ctx,
                prompt.len(),
                kv_ring,
                ubatch,
                k_fmt,
                v_fmt,
            );
            let selected = be.prepare_prefill(&candidates)?;
            ubatch = selected.unwrap_or(ubatch);
            prefill_runtime_reserve = selected.and_then(|rows| {
                candidates
                    .iter()
                    .find(|&&(candidate, _)| candidate == rows)
                    .map(|&(_, reserve)| reserve)
            });
        }
        // ── prefill work list: (layer span, chunk), in EXECUTION order ───────────────────────
        // Chunk-major is one whole-model span per chunk, so every chunk drags the entire weight
        // set past the pager again — free when the weights are resident, and the whole prefill
        // bill when they stream. Layer-major inverts the nesting: every chunk passes through
        // layer L before any chunk reaches L+1, so the model is swept ONCE per prompt at the same
        // chunk-sized dispatches (a taller chunk reaches the same I/O and bakes a submit long
        // enough to trip the GPU watchdog — see the chunk comment above). See
        // `crate::seam::layer_major_prefill` for the gate and the measurement behind it.
        //
        // Correctness is the same causal argument either way: a chunk's attention reads its own
        // layer's KV rows for positions below its own, and chunks run in ASCENDING order inside
        // each layer, so every earlier position is already written when a chunk reaches it. The
        // SWA ring is untouched by the reorder — its bound is per layer and per dispatch
        // ("window + one chunk", see `kv_rows`), and each layer's ring still sees exactly the same
        // ascending sequence of writes it saw chunk-major.
        // Chunk-major is the production default. Layer-major remains an explicit A/B mode: on
        // paged Qwen3.8 it measured more than an order of magnitude slower because it turns one
        // whole-model chunk into per-layer execute/queue-drain boundaries.
        let layer_major = crate::seam::layer_major_prefill(ec, &caps, !e2b);
        let spans: Vec<std::ops::Range<usize>> = if layer_major {
            (0..c.n_layer).map(|l| l..l + 1).collect()
        } else {
            std::iter::once(0..c.n_layer).collect()
        };
        let chunks: Vec<(usize, usize)> = {
            let mut v = Vec::new();
            let mut cs = start;
            while cs < pf_end {
                let ce = prefill_chunk_end(cs, pf_end, ubatch, &turn_checkpoint_boundaries);
                v.push((cs, ce));
                cs = ce;
            }
            v
        };
        // A chunk's uploaded inputs and its residual stream, materialized on first use and
        // dropped after the chunk's LAST span. Chunk-major (one span) therefore holds exactly one
        // chunk's buffers at a time, as it always did; layer-major holds every chunk's, which is
        // the activation cost `crate::seam::layer_major_act_bytes` prices.
        struct PfChunk {
            m: usize,
            /// Token ids (gpu_embed) or the host-embedded f32 rows.
            input: Box<dyn Buffer>,
            gpu_embed: bool,
            /// The residual stream, when `input` holds ids and cannot serve as one.
            resid: Option<Box<dyn Buffer>>,
            pos: Box<dyn Buffer>,
            pos4: Option<Box<dyn Buffer>>,
            /// gemma4-E2B per-layer token rows.
            ipl: Option<Box<dyn Buffer>>,
            /// Qwen3.8 caller-owned four-stream residual for this batch.
            qwen_wide: Option<Box<dyn Buffer>>,
            /// Qwen3.8 PLE rows, flattened in prompt-token order.
            ple_embd: Option<Box<dyn Buffer>>,
        }
        let group_chunks = if layer_major && c.qwen4exp {
            crate::seam::QWEN4_PREFILL_GROUP_CHUNKS
        } else {
            chunks.len().max(1)
        };
        let mut live: Vec<Option<PfChunk>> = (0..chunks.len()).map(|_| None).collect();
        // Keep Qwen3.8 PLE one chunk ahead. Chunk N+1's mmap/SSD gather runs while chunk N
        // traverses the GPU, instead of making the GPU wait for random host I/O at every chunk
        // boundary. Tickets are consumed before taking the shared GPU gate, so a slow PLE read
        // never stalls another session that is ready to submit compute.
        let mut ple_tickets = (0..chunks.len()).map(|_| None).collect::<Vec<_>>();
        if model_lookup_width(c) > 0 {
            let worker = ple_worker
                .as_ref()
                .ok_or_else(|| anyhow!("qwen4exp session has no PLE worker"))?;
            if let Some(&(cstart, cend)) = chunks.first() {
                ple_tickets[0] = Some(submit_model_lookup(
                    worker,
                    c,
                    prompt,
                    cstart,
                    cend - cstart,
                    mm,
                )?);
            }
        }
        for group_start in (0..chunks.len()).step_by(group_chunks) {
            let group_end = (group_start + group_chunks).min(chunks.len());
            let preallocate_group = layer_major && c.qwen4exp;
            let passes = if preallocate_group { 2 } else { 1 };
            for pass in 0..passes {
                let materialize_only = preallocate_group && pass == 0;
                for (si, span) in spans.iter().enumerate() {
                    if materialize_only && si != 0 {
                        break;
                    }
                    for (ci, &(cstart, cend)) in
                        chunks.iter().enumerate().take(group_end).skip(group_start)
                    {
                        // Shutdown (SIGINT/SIGTERM) or a per-request abort: do not START another chunk.
                        // The chunk that was already in flight is not cut off — the backend drains it and
                        // returns `Error::Aborted` from `be.execute` below, which lands here as the same
                        // bail. Nothing useful was produced (a half-filled KV cache is not a generation),
                        // so this is an error and not a partial success; the CLI turns the latched signal
                        // into the conventional 130/143 exit status regardless of what this call returns.
                        if crate::sampling::abort_requested(req) {
                            anyhow::bail!("aborted: shutdown requested");
                        }
                        let _timeline_prefill_chunk = if materialize_only {
                            None
                        } else {
                            infr_core::timeline::begin_step(&[cstart])
                        };
                        let timeline_ple_wait = infr_core::timeline::span("prefill_ple_wait");
                        let ple_rows = if model_lookup_width(c) > 0 && live[ci].is_none() {
                            let worker = ple_worker
                                .as_ref()
                                .ok_or_else(|| anyhow!("qwen4exp session has no PLE worker"))?;
                            let ticket = match ple_tickets[ci].take() {
                                Some(ticket) => ticket,
                                None => submit_model_lookup(
                                    worker,
                                    c,
                                    prompt,
                                    cstart,
                                    cend - cstart,
                                    mm,
                                )?,
                            };

                            // Queue only the immediate successor. The bounded worker channel keeps
                            // random I/O shallow while the current chunk's GPU work supplies the
                            // overlap window.
                            if let Some(&(next_start, next_end)) = chunks.get(ci + 1) {
                                if ple_tickets[ci + 1].is_none() {
                                    ple_tickets[ci + 1] = Some(submit_model_lookup(
                                        worker,
                                        c,
                                        prompt,
                                        next_start,
                                        next_end - next_start,
                                        mm,
                                    )?);
                                }
                            }
                            Some(ticket.wait()?)
                        } else {
                            None
                        };
                        drop(timeline_ple_wait);
                        // One dispatch = one turn on the GPU. Dropped at the end of the iteration, handing
                        // the baton to whichever sequence has been waiting longest.
                        let timeline_gate_wait = infr_core::timeline::span("prefill_gate_wait");
                        let _gp = if materialize_only {
                            None
                        } else {
                            req.and_then(|r| r.gate_pass())
                        };
                        drop(timeline_gate_wait);
                        ensure_kv_depth!(cend);
                        let pf_m = cend - cstart;
                        let chunk_has_image = mm.is_some_and(|plan| {
                            plan.spans.iter().any(|span| {
                                span.start < cend && span.start + span.n_tokens > cstart
                            })
                        });
                        let gpu_embed_chunk = gpu_embed && !chunk_has_image;
                        let timeline_materialize = infr_core::timeline::span("prefill_materialize");
                        if live[ci].is_none() {
                            // GPU embed gather: upload the chunk's token IDS (4*pf_m bytes) — the graph's
                            // Op::EmbedGather dequantizes the rows on-device. Host-embed fallback keeps
                            // the old f32 rows upload (4*n_embd*pf_m bytes).
                            let input = if gpu_embed_chunk {
                                let ids: Vec<i32> =
                                    prompt[cstart..cend].iter().map(|&t| t as i32).collect();
                                let b = be
                                    .alloc(pf_m * 4, BufferUsage::Staging)
                                    .map_err(|e| anyhow!("{e}"))?;
                                be.upload(b.as_ref(), bytemuck::cast_slice(&ids))
                                    .map_err(|e| anyhow!("{e}"))?;
                                b
                            } else {
                                let mut pf_hidden: Vec<f32> = Vec::with_capacity(pf_m * ne);
                                let token_embd = token_embd.get()?; // host embed gather → materialize
                                for &tok in &prompt[cstart..cend] {
                                    let base = tok as usize * ne;
                                    pf_hidden.extend(
                                        token_embd[base..base + ne]
                                            .iter()
                                            .map(|&x| x * embed_scale),
                                    );
                                }
                                if let Some(plan) = mm {
                                    for span in &plan.spans {
                                        let lo = span.start.max(cstart);
                                        let hi = (span.start + span.n_tokens).min(cend);
                                        for token in lo..hi {
                                            let dst = (token - cstart) * ne;
                                            let src = (token - span.start) * ne;
                                            for (out, &value) in pf_hidden[dst..dst + ne]
                                                .iter_mut()
                                                .zip(&span.embeds[src..src + ne])
                                            {
                                                *out = value * embed_scale;
                                            }
                                        }
                                    }
                                }
                                let b = be
                                    .alloc(pf_m * ne * 4, BufferUsage::Staging)
                                    .map_err(|e| anyhow!("{e}"))?;
                                be.upload(b.as_ref(), bytemuck::cast_slice(&pf_hidden))
                                    .map_err(|e| anyhow!("{e}"))?;
                                b
                            };
                            // The residual stream. A layer-span build carries `hidden` in a CALLER-owned
                            // buffer rather than graph scratch, so the chunk owns one: on the host-embed
                            // path the uploaded rows already ARE the layer stack's input and `input`
                            // serves, while the gpu_embed path uploads ids there and the in-graph gather
                            // needs somewhere to write. Sized EXACTLY like the `[batch, n_embd]` handle it
                            // binds — the interpreters' write-back is a length-checked `copy_from_slice`
                            // against the declared numel, and the host-embed path has always bound this
                            // shape, so nothing writes past it.
                            let resid = if gpu_embed_chunk {
                                Some(
                                    be.alloc(pf_m * ne * 4, BufferUsage::Activations)
                                        .map_err(|e| anyhow!("{e}"))?,
                                )
                            } else {
                                None
                            };
                            // Ordinary RoPE consumes logical T positions. After an image span these
                            // differ from physical KV rows even though text rows collapse from 4D.
                            let pf_positions: Vec<i32> = match mrope_positions.as_deref() {
                                Some(table) => {
                                    (cstart..cend).map(|token| table[token * 4]).collect()
                                }
                                None => (cstart as i32..cend as i32).collect(),
                            };
                            let pos = be
                                .alloc(pf_m * 4, BufferUsage::Staging)
                                .map_err(|e| anyhow!("{e}"))?;
                            be.upload(pos.as_ref(), bytemuck::cast_slice(&pf_positions))
                                .map_err(|e| anyhow!("{e}"))?;
                            let pos4 = if let Some(plan) = mm {
                                let values = if c.deepseek41.is_some() {
                                    plan.image_rows(cstart, pf_m)?
                                        .into_iter()
                                        .map(i32::from)
                                        .collect::<Vec<_>>()
                                } else {
                                    plan.prompt_pos4[cstart * 4..cend * 4].to_vec()
                                };
                                let b = be
                                    .alloc_uninit(values.len() * 4, BufferUsage::Staging)
                                    .map_err(|e| anyhow!("{e}"))?;
                                be.upload(b.as_ref(), bytemuck::cast_slice(&values))
                                    .map_err(|e| anyhow!("{e}"))?;
                                Some(b)
                            } else {
                                None
                            };
                            // gemma4 E2B: the chunk's per-layer TOKEN embedding rows (gather+dequant only
                            // — the model_proj GEMV/RMSNorm/combine run as GPU graph ops in the `build`
                            // prologue).
                            let ipl = if let (Some(ple), false) = (ple, gpu_ple) {
                                let rows = e2b_ipl_rows(g, ple, &prompt[cstart..cend])?;
                                let b = be
                                    .alloc(rows.len() * 4, BufferUsage::Staging)
                                    .map_err(|e| anyhow!("{e}"))?;
                                be.upload(b.as_ref(), bytemuck::cast_slice(&rows))
                                    .map_err(|e| anyhow!("{e}"))?;
                                Some(b)
                            } else {
                                None
                            };
                            let qwen_wide = if c.qwen4exp {
                                Some(
                                    be.alloc(pf_m * c.hc_mult * ne * 4, BufferUsage::Activations)
                                        .map_err(|e| anyhow!("{e}"))?,
                                )
                            } else {
                                None
                            };
                            let ple_embd = if model_lookup_width(c) > 0 {
                                let rows = ple_rows.ok_or_else(|| {
                                    anyhow!("qwen4exp prefill chunk has no prefetched PLE rows")
                                })?;
                                let expected = pf_m * model_lookup_width(c);
                                if rows.len() != expected {
                                    return Err(anyhow!(
                                    "qwen4exp batched PLE produced {} values, expected {expected}",
                                    rows.len()
                                ));
                                }
                                let b = be
                                    .alloc(rows.len() * 4, BufferUsage::Staging)
                                    .map_err(|e| anyhow!("{e}"))?;
                                let upload_t0 = infr_core::pager_profile::start();
                                be.upload(b.as_ref(), bytemuck::cast_slice(rows.as_slice()))
                                    .map_err(|e| anyhow!("{e}"))?;
                                if let Some(elapsed) = infr_core::pager_profile::elapsed(upload_t0)
                                {
                                    infr_core::pager_profile::record_ple_upload(
                                        rows.len() * 4,
                                        elapsed,
                                    );
                                }
                                Some(b)
                            } else {
                                None
                            };
                            live[ci] = Some(PfChunk {
                                m: pf_m,
                                input,
                                gpu_embed: gpu_embed_chunk,
                                resid,
                                pos,
                                pos4,
                                ipl,
                                qwen_wide,
                                ple_embd,
                            });
                        }
                        drop(timeline_materialize);
                        // Claim every long-lived buffer in this group before the first execute lets
                        // the expert pager lay its asynchronous Prefill ring over the elastic arena.
                        // The buffers were already included in placement; this preserves a contiguous
                        // home for them instead of asking for it after the ring fragmented the room.
                        if materialize_only {
                            continue;
                        }
                        let ch = live[ci]
                            .as_ref()
                            .expect("the chunk's buffers were just materialized");
                        let pf_t0 = std::time::Instant::now();
                        let timeline_build = infr_core::timeline::span("prefill_build");
                        // HEADLESS build (`logits_rows == 0`, task #27): nothing ever consumes a prefill
                        // chunk's logits — the decode loop below feeds the LAST prompt token itself and
                        // samples from its own fresh logits — so the LM-head tail (whole-chunk
                        // output_norm, last-row Copy, vocab-wide Linear, Softcap) is skipped per chunk. On
                        // a 262k-vocab model that drops a vocab×n_embd GEMV + a [chunk, n_embd] RmsNorm
                        // per chunk.
                        // MTP h-tap gap (Phase 2 TODO, docs/mtp.md): the chunked BATCHED-PREFILL path
                        // never taps `h`. The MTP catch-up driver needs `h` for EVERY prefill row; wiring
                        // that requires this path to carry `logits_rows == pf_m` on demand, which Phase 2
                        // will add alongside the actual head forward.
                        let (mut pf_g, pf_h) = build(
                            ch.m,
                            cstart,
                            0,
                            false,
                            None,
                            false,
                            false,
                            false,
                            false,
                            // The token-id input + in-graph gather belong to the span that STARTS the
                            // stack; a later span reads the residual stream that one left behind.
                            ch.gpu_embed && span.start == 0,
                            false, // mtp_verify: ordinary chunked prefill, not MTP verify
                            false, // independent_rows: one contiguous prompt chunk
                            None,  // independent spans
                            Some(span.clone()),
                        );
                        pf_g.prefill_next_chunk =
                            ec.paging.prefill_cross_chunk && !layer_major && ci + 1 < chunks.len();
                        pf_g.prefill_target_tokens = Some(prompt.len());
                        pf_g.prefill_runtime_reserve_bytes = prefill_runtime_reserve;
                        let t_build = pf_t0.elapsed();
                        drop(timeline_build);
                        let timeline_compile = infr_core::timeline::span("prefill_compile");
                        let pf_plan = be.compile(&pf_g).map_err(|e| anyhow!("{e}"))?;
                        let t_compile = pf_t0.elapsed();
                        drop(timeline_compile);
                        let timeline_bind = infr_core::timeline::span("prefill_bind");
                        let mut pf_b = Bindings::new();
                        if let Some(ids) = pf_h.tok_ids {
                            pf_b.bind(ids, ch.input.as_ref());
                        }
                        pf_b.bind(
                            pf_h.hidden,
                            ch.resid.as_deref().unwrap_or(ch.input.as_ref()),
                        );
                        pf_b.bind(pf_h.positions, ch.pos.as_ref());
                        if let (Some(id), Some(buf)) = (pf_h.image_rows, &ch.pos4) {
                            pf_b.bind(id, buf.as_ref());
                        }
                        if let (Some(id), Some(buf)) = (pf_h.positions4, &ch.pos4) {
                            pf_b.bind(id, buf.as_ref());
                        }
                        if let (Some(pid), Some(ib)) = (pf_h.pl_tok_in, &ch.ipl) {
                            pf_b.bind(pid, ib.as_ref());
                        }
                        // gemma4's proportional-RoPE divisors + the K/V caches + the weights
                        // (`bind_layer_io`): without the `rope_freqs` bind the batched graph has a live
                        // unbound Input and panics.
                        bind_layer_io(
                            &mut pf_b,
                            &pf_h,
                            c.n_layer,
                            rf_buf,
                            yff_buf,
                            &kbufs[..],
                            &vbufs[..],
                            &qsa_kbufs[..],
                            &qsa_cbufs[..],
                            &mrope_history_buf,
                            &wbufs[..],
                            if c.qwen4exp {
                                &ch.qwen_wide
                            } else {
                                qwen_wide_buf
                            },
                            if model_lookup_width(c) > 0 {
                                &ch.ple_embd
                            } else {
                                ple_embd_buf
                            },
                            ple_state_buf,
                        );
                        debug_assert!(
                            pf_h.logits.is_none(),
                            "headless prefill build has no logits"
                        );
                        drop(timeline_bind);
                        let timeline_execute = infr_core::timeline::span("prefill_execute");
                        be.execute(pf_plan.as_ref(), &pf_b)
                            .map_err(|e| anyhow!("{e}"))?;
                        let t_target_execute = pf_t0.elapsed();
                        drop(timeline_execute);
                        // The MTP head needs the completed wide residual, but none of the target
                        // graph's scratch. Release the compiled Prefill plan before compiling the
                        // catch-up graph; otherwise both plans coexist in LlmRuntime and can exceed
                        // the frozen arena corridor even though they execute serially.
                        drop(pf_b);
                        drop(pf_plan);
                        drop(pf_g);
                        if si + 1 == spans.len() {
                            if let Some(sink) = mtp_prefill_sink.as_deref_mut() {
                                // Paged Vulkan retains a same-phase Prefill high-water arena after
                                // execute. The detached MTP head is a different graph family and
                                // runs strictly after the target, so let it reuse that workspace
                                // instead of growing beside several GiB of dead target scratch.
                                be.release_transient_runtime();
                                // Keep only the tapped residual alive across the handoff. The
                                // chunk's ids, positions, PLE rows and narrow residual are dead
                                // after the final target span and would needlessly compete with
                                // the MTP catch-up workspace.
                                let mut completed = live[ci]
                                    .take()
                                    .expect("the completed Prefill chunk is live");
                                let target_hidden =
                                    completed.qwen_wide.take().ok_or_else(|| {
                                        anyhow!("MTP Prefill tap requires Qwen3.8 wide residual")
                                    })?;
                                drop(completed);
                                sink.consume(
                                    be,
                                    &prompt[cstart..cend],
                                    target_hidden.as_ref(),
                                    cstart,
                                    mm,
                                    (
                                        (
                                            wbufs[mtp_token_embd_index].as_ref(),
                                            wspecs[mtp_token_embd_index].0,
                                            wspecs[mtp_token_embd_index].1,
                                        ),
                                        (
                                            wbufs[mtp_lm_head_index].as_ref(),
                                            wspecs[mtp_lm_head_index].0,
                                            wspecs[mtp_lm_head_index].1,
                                        ),
                                    ),
                                )?;
                            }
                        }
                        for (index, boundary) in turn_checkpoint_boundaries.iter().enumerate() {
                            if Some(cend) == *boundary {
                                let Some(ck) = turn_recurrent_ckpts[index].as_mut() else {
                                    continue;
                                };
                                if layer_major {
                                    ck.snapshot_layer(be, &kbufs[..], &vbufs[..], span.start)?;
                                    if c.qwen4exp && span.clone().any(|layer| c.is_ple_layer(layer))
                                    {
                                        ck.snapshot_ple(be, ple_state_buf.as_deref())?;
                                    }
                                } else {
                                    ck.snapshot_all(
                                        be,
                                        &kbufs[..],
                                        &vbufs[..],
                                        ple_state_buf.as_deref(),
                                    )?;
                                }
                            }
                        }
                        // INFR_PROF_STAGES: split the per-dispatch prefill wall time into host graph
                        // build, plan compile, and execute (record + submit + GPU) — where a small-batch
                        // chunk's fixed cost lives decides whether to attack recording or kernels. `l` is
                        // the layer span, the whole model unless this is a layer-major prefill.
                        if ec.prof.stages {
                            tracing::info!(
                            "[pf prof] m={} l={}..{} build={:.1}ms compile={:.1}ms execute={:.1}ms",
                            pf_m,
                            span.start,
                            span.end,
                            t_build.as_secs_f64() * 1e3,
                            (t_compile - t_build).as_secs_f64() * 1e3,
                            (t_target_execute - t_compile).as_secs_f64() * 1e3,
                        );
                        }
                        prompt_t += pf_t0.elapsed();
                        report_progress(
                            infr_core::GenerationPhase::Prefill,
                            cend.saturating_sub(start),
                            decode_n,
                        );
                        // Last span for this chunk: its uploads and its residual stream are dead.
                        if si + 1 == spans.len() {
                            live[ci] = None;
                        }
                    }
                }
            }
        }

        // KV rows are now filled through position plen-2; the last prompt token is handled by
        // the decode loop below (writes its KV, produces the logits the first sample uses).
        pf_end
    } else {
        start // fall through to per-token loop for MoE / E2B / short suffixes
    };

    // Record-once decode: for an eligible decode on a backend that supports replay (the Vulkan
    // seam), build+compile+bind ONE plan here and reuse it across the whole decode loop. The
    // adapter records the graph once and replays it per token, reading `pos` from the bound
    // positions buffer + a params SSBO — so the baked pos=0 here is irrelevant, and the per-token
    // host cost drops to just the emb/pos (+ E2B ipl) uploads. The gate mirrors the adapter's
    // graph eligibility: every dense arch replays — qk-norm (qwen3), the gemma family (SWA
    // windows + scale via push constants, freq_factors via qk_norm_rope_dyn_ff, V-norm/Softcap/
    // Scale are pos-independent), llama (f16-out interleaved Rope via rope_f16_dyn), MoE. Backends
    // without `decode_replay` (CPU interpreter, which reads the baked `pos`) and every ineligible
    // model keep rebuilding + recompiling per token below.
    // INFR_SEAM_NO_REPLAY=1 forces per-token rebuild (the adapter's static path) — slower, but
    // INFR_PROF_OPS per-op GPU timestamps work there (the replay path can't report them).
    // This gate MUST stay a strict subset of the adapter's `decode_eligible` — the plan below
    // bakes pos=0/kv_len=1, which is only correct when the adapter replays it (dyn kernels read
    // the live pos/kv_len); an ineligible graph would silently run the static path with the baked
    // values. Hence the per-layer head-dim mirror of the adapter's Attention check.
    // llama (no qk-norm) replays too — its f16-out Rope has a dyn kernel — but only without
    // freq_factors (the standalone Rope kernel has no ff binding; gemma4's ff rides QkNormRope).
    // A paged MoE model (see `Backend::moe_paged`'s doc) forces the static per-execute path: the
    // adapter's own `execute`/`execute_chain` already refuse to replay one (belt-and-suspenders,
    // the actual correctness guarantee), but skipping `dyn_replay` here too avoids building the
    // (then-never-used) replay plan's persistent scratch/self-advancing params machinery at all.
    // Dense layer streaming forces static per-execute decode for the same replay-can't-express-it
    // reason (per-token ring staging + per-slot weight offsets — see `Backend::dense_paged`).
    let dyn_replay = caps.decode_replay
        && mrope_positions.as_deref().is_none_or(|table| {
            mrope_rows_are_plain_rope(table, decode_start, 1, c.rope_sections, c.rope_dim / 2)
        })
        && !be.moe_paged()
        && !be.dense_paged()
        && !segmented_kv_enabled
        && !ec.kernels.vulkan.no_replay
        // DiffusionGemma graphs opt out of the replay tape entirely (`Graph::no_decode_replay`,
        // set in `build` above — the adapter's `decode_eligible` rejects them, this mirror just
        // skips building the then-unused replay plan). Keeps this gate a strict subset of the
        // adapter's eligibility.
        && !c.diffusion_gemma
        // DeepSeek2 MLA: the adapter's `decode_eligible` rejects `Op::Mla` outright (its kernel has
        // no record-once dyn twin), but this mirror gate has no Mla check — without this exclusion
        // the replay tape is built with pos=0 baked into every WriteKv, and the adapter's
        // eligible=false fallback then executes THAT tape statically for every decode token,
        // writing each token's K to row 0 (rows 1.. never populated, attention sees a one-row
        // cache). Keeps the "strict subset" promise the gate's doc states.
        && !c.deepseek2
        && !c.bailingmoe3
        // DeepSeek V4: the same trap, from four ops at once. `Op::Attention { sinks }`,
        // `Op::HyperConnectMix`/`Pre`/`Post`, `Op::Rope { backward }` and `Op::QkNorm { weight:
        // None }` each have no record-once dyn twin, so the adapter's `decode_eligible` is false —
        // and without this exclusion the tape is built with pos=0 baked into every `WriteKv` and
        // every `Attention`, then run STATICALLY for every token. Measured: each token writes its
        // KV to row 0 and attends only row 0 (itself), so a V4 prefill's CPU-vs-Vulkan cosine
        // decayed with prompt length (1.0 at one token, 0.95 at two, 0.67 at three) while a
        // `sliding_window = 1` model — where attending only your own row IS the right answer —
        // stayed exact and hid it.
        && !c.deepseek4
        // Qwen3.8 is intentionally two submissions in v1: layer 0 overlaps the host PLE gather,
        // then layer 1..end consumes its result. A one-plan replay cannot represent that handoff.
        && !c.qwen4exp
        && (qk_norm || stable.rope_freqs.is_none())
        // Quantized/dense-alt KV caches force the per-execute STATIC decode (see the adapter's
        // `decode_eligible`: the low-bit block quants / bf16 / f32 / turbo ride a dequant→f16
        // prepass with a standalone WriteKv that has no dyn kernel) — EXCEPT coupled Q8_0
        // (K==V==Q8), which replays natively (store_q8_dyn write + the planar-Q8 dyn attention
        // read). A DECOUPLED Q8 side still forces static (the dyn q8 kernels dequant both sides).
        // Must mirror the adapter's rejection so this gate stays a strict subset — else the loop
        // bakes pos=0 for a static run.
        && ((k_fmt == DType::Q8_0 && v_fmt == DType::Q8_0)
            || (!kv_forces_static(k_fmt) && !kv_forces_static(v_fmt)))
        && (0..c.n_layer)
            .all(|l| c.layer_head_dim(l).is_multiple_of(4) && c.layer_head_dim(l) <= 512)
        // MTP h-tap (Phase 1, issue #33): the replay tape binds a FIXED set of tensors once: an
        // h-tap request changes the graph shape (an extra Output + Copy) per-call based on
        // whether THIS position is the one being sampled, which the static replay tape can't
        // express. Force the ordinary per-token rebuild path below when a caller wants the tap —
        // slower, but this is a validation-only hook (see `h_out`'s doc), never a hot path.
        && h_out.is_none();
    let ro = if dyn_replay {
        // `compile` builds pipelines and records the replay tape into the shared command pool —
        // GPU work, so it takes a turn like any step.
        let _gp = req.and_then(|r| r.gate_pass());
        let (g, h) = build(
            1,
            decode_start,
            1,
            false,
            None,
            false,
            false,
            gpu_argmax,
            gpu_sample,
            gpu_embed,
            false, // mtp_verify: ordinary per-token decode, not MTP verify
            false, // independent_rows: ordinary single-session decode
            None,  // independent spans
            None,  // span: the whole model in one graph
        );
        let plan = be.compile(&g).map_err(|e| anyhow!("{e}"))?;
        let mut b = Bindings::new();
        bind_step_input(
            &mut b,
            &h,
            gpu_embed,
            dec_ids_buf.as_ref(),
            hidden_buf.as_ref(),
        );
        b.bind(h.positions, pos_buf.as_ref());
        if let (Some(pid), Some(ib)) = (h.pl_tok_in, &ipl_buf) {
            b.bind(pid, ib.as_ref());
        }
        bind_layer_io(
            &mut b,
            &h,
            c.n_layer,
            rf_buf,
            yff_buf,
            &kbufs[..],
            &vbufs[..],
            &qsa_kbufs[..],
            &qsa_cbufs[..],
            &mrope_history_buf,
            &wbufs[..],
            qwen_wide_buf,
            ple_embd_buf,
            ple_state_buf,
        );
        b.bind(
            h.logits.expect("decode build has logits"),
            logits_buf.as_ref(),
        );
        if let Some(tid) = h.tok_id {
            b.bind(tid, id_out);
        }
        if let Some(uin) = h.u_in {
            b.bind(uin, u_buf.as_ref());
        }
        if let Some(buffers) = gpu_penalty_buffers.as_ref() {
            buffers.bind(&mut b, &h);
        }
        Some((plan, b))
    } else {
        None
    };

    // INFR_IGNORE_EOS=1 (benchmarks): decode the full requested count — a model that emits EOS
    // instantly on a dummy context (gemma at depth) otherwise "finishes" 64 tokens in one step
    // and the reported tok/s is fiction. llama-bench ignores EOS the same way.
    let ignore_eos = ec.sampling.ignore_eos;
    let mut reasoning_eos_guard = crate::sampling::Qwen4ReasoningEosGuard::from_prompt(c, prompt);
    // Chained decode (Vulkan): run N decode iterations in ONE submission — the sampled id feeds
    // the next iteration's embed gather on-device (shared `id_out` slot), params self-advance,
    // and the N ids come back from the replay's id ring in one readback. Falls back to the
    // per-token path whenever any step needs host work (grammar, logits_out, temp sampling's
    // per-step uniform) or the backend declines. INFR_DECODE_CHAIN sets N (default 8, 0/1 off).
    let chain_n: usize = ec.spec.decode_chain;
    // gemma4-E2B can't chain: its per-layer token-embedding rows (`ipl_buf`) are host-gathered
    // per FED token — chained iterations 2..n would read the first token's stale rows. Lifting
    // this needs the per-layer table resident + gathered on-device (task #28 follow-up).
    // Temperature sampling chains too (`gpu_sample`): `Op::Sample`'s `u` ring lets the SAME
    // recording replay chained — see adapter.rs `Recorder::sample_topk_chain`. The `INFR_NO_GPU_POS`
    // exclusion matters only here (not for `gpu_argmax`): a decline mid-flight would have already
    // drawn+uploaded this chunk's uniforms from the host RNG stream, desyncing it from the
    // per-token fallback's draws for the SAME tokens (argmax draws nothing, so it's harmless there).
    // Counts advance from host-confirmed commits, so a penalty graph replays one token at a time.
    let can_chain = gpu_embed
        && gpu_penalty_buffers.is_none()
        && (gpu_argmax || gpu_sample)
        && ro.is_some()
        && chain_n >= 2
        && ipl_buf.is_none()
        && ec.kernels.vulkan.gpu_pos;
    let end = prompt.len() + max_new;
    let mut pos = decode_start;
    // Highest absolute position whose KV row was actually WRITTEN by a kept token this call — the
    // single source of truth for the teardown's `cached` (see `resident_after_gen`). Seeded to the
    // last already-resident position: rows `0..decode_start` are live from the session-cache reuse
    // (`start`) plus the batched prefill (which fills through `plen-2`), so the highest is
    // `decode_start - 1` (`None` when nothing is resident yet). Bumped after every executed step.
    let mut last_written: Option<usize> = decode_start.checked_sub(1);
    use self::serial_decode_preparation::Shape;
    struct PreparedSerialDecodePlans {
        first: Option<(Box<dyn Plan>, DecodeHandles)>,
        main: (Box<dyn Plan>, DecodeHandles),
        full_graph: bool,
    }
    let mut retained_decode: Option<(Box<dyn Plan>, DecodeHandles, bool, bool)> = None;
    let prepare_ahead = ro.is_none()
        && ec.device.decode_prepare_ahead
        && be.supports_async_compile()
        && max_new > 1;
    let command_ahead =
        prepare_ahead && ec.device.decode_command_ahead && be.supports_execution_lookahead();
    let captures_hidden = h_out.is_some();
    let serial_full_graph = |shape: Shape| {
        c.qwen4exp
            && shape.gpu_embed_tok
            && resident_full_graph_decode(
                c,
                ec,
                be.name(),
                1,
                0,
                shape.want_h || captures_hidden,
                mm.is_some(),
                shape.pos + 1,
            )
    };
    // Only immutable graph metadata reaches this closure: no bindings, buffers or token history.
    let prepare_decode_plan =
        |shape: Shape, first: bool| -> AResult<(Box<dyn Plan>, DecodeHandles)> {
            let full_graph = serial_full_graph(shape);
            let span = c.qwen4exp.then_some(if first {
                0..1
            } else {
                usize::from(!full_graph)..c.n_layer
            });
            let (mut g, h) = build(
                1,
                shape.pos,
                usize::from(!first),
                false,
                None,
                false,
                !first && shape.want_h,
                !first && gpu_argmax,
                !first && gpu_sample,
                (!c.qwen4exp || first || full_graph) && shape.gpu_embed_tok,
                false, // mtp_verify: ordinary per-token decode
                false, // independent_rows: ordinary single-session decode
                None,
                span,
            );
            if be.supports_decode_retarget() && !first && !shape.want_h && !c.qwen4exp {
                g.retarget_single_decode = Some(shape.pos as u32);
            }
            let plan = be.compile(&g).map_err(|e| anyhow!("{e}"))?;
            if prepare_ahead {
                plan.prepare().map_err(|e| anyhow!("{e}"))?;
            }
            Ok((plan, h))
        };
    let prepare_decode_plans = |shape: Shape| -> AResult<PreparedSerialDecodePlans> {
        let full_graph = serial_full_graph(shape);
        let first = if c.qwen4exp && !full_graph {
            Some(prepare_decode_plan(shape, true)?)
        } else {
            None
        };
        Ok(PreparedSerialDecodePlans {
            first,
            main: prepare_decode_plan(shape, false)?,
            full_graph,
        })
    };
    infr_core::step_pipeline::with_step_preparation(
        prepare_ahead,
        |(shape, context): (Shape, Option<infr_core::timeline::Context>)| {
            let _context = infr_core::timeline::scoped_context(context);
            let _prepare = infr_core::timeline::span("decode_prepare_next");
            // Keep errors inside the candidate until the main thread validates its shape.
            (shape, prepare_decode_plans(shape))
        },
        |pipeline| -> AResult<()> {
            let mut next_ple_ticket = None;
            let command_ahead = command_ahead && pipeline.is_async();
            let mut ready: GatedDecodeCandidate<'_, (Shape, AResult<PreparedSerialDecodePlans>)> =
                GatedDecodeCandidate {
                    candidate: None,
                    request: req,
                };
            let mut command_pending_shape: Option<Shape> = None;
            while pos < end {
                // `max_new == 0` (prefill-only: bench pp, session cache warming) must still FEED the
                // prompt: models without a batched-prefill path (MoE with non-Q4_K expert banks, E2B
                // short suffixes) do their entire prefill in this loop — breaking before the prompt is
                // consumed skips their KV fill and reports a zero prompt time (bench pp printed 512e9
                // t/s for qwen35moe UD quants). Only break once every prompt position but the frontier
                // has been processed (the frontier token stays un-fed at max_new == 0, matching the
                // batched-prefill path's plen-1 contract).
                if out.len() >= max_new && pos + 1 >= prompt.len() {
                    break;
                }
                // Shutdown (SIGINT/SIGTERM), polled at the TOP of the loop as well as at the existing
                // bottom-of-loop stop checks. The bottom checks only run on a step that SAMPLED, so the
                // per-token PROMPT-feed steps this loop also does (MoE / gemma-E2B / short suffixes, which
                // have no batched-prefill path) had no stop check at all — a Ctrl-C during one of those
                // prefills would have fed the whole prompt, one submit at a time, before anything noticed.
                // Whatever partial output was already streamed stands; the caller reports it.
                if crate::sampling::abort_requested(req) {
                    break;
                }
                // ONE turn on the GPU per loop iteration — a single decode step, or one chained chunk of
                // `chain_n` steps (the `can_chain` branch below submits them as one recording). Dropped at
                // the end of the iteration (including on `continue`, `break`, and `?`), handing the baton
                // to the longest-waiting sequence. THIS is the token-granularity round-robin: no request
                // can be head-of-line blocked behind another's whole generation, only behind one step of it.
                // `req` None (run/bench/tests) constructs nothing.
                // Never hold the shared GPU gate while a lookup source is still doing I/O.
                let engram_rows = if c.deepseek41.is_some() {
                    let worker = ple_worker
                        .as_ref()
                        .ok_or_else(|| anyhow!("V4.1 has no lookup worker"))?;
                    Some(submit_model_lookup(worker, c, &cur, pos, 1, mm)?.wait()?)
                } else {
                    None
                };
                let _gp = req.and_then(|r| r.gate_pass());
                ensure_kv_depth!(pos + 1);
                if let Some(rows) = &engram_rows {
                    let buffer = ple_embd_buf
                        .as_ref()
                        .ok_or_else(|| anyhow!("V4.1 has no lookup staging buffer"))?;
                    be.upload(buffer.as_ref(), bytemuck::cast_slice(rows.as_slice()))
                        .map_err(|e| anyhow!("{e}"))?;
                }
                if can_chain
                    && pos + 1 >= prompt.len()
                    && pos + 1 == cur.len()
                    && logits_out.is_none()
                {
                    // Clamped by the backend's watchdog budget too: a chain is one submit of `n` decode
                    // steps, and on a slow device that submit has to stay short (see
                    // `Backend::max_decode_chain`). Clamped HERE, before the per-step sampling uniforms
                    // below are drawn, so the RNG stream advances by exactly the steps we run.
                    let n = chain_n
                        .min(max_new - out.len())
                        .min(64)
                        .min(be.max_decode_chain());
                    if n >= 2 {
                        let step_t0 = std::time::Instant::now();
                        // Seed the shared id slot with the token to feed (the previous chunk's last
                        // sampled id is already there device-side, but forced/first tokens aren't) and
                        // the position (read ONCE, at replay-record time — the chain may be the very
                        // first decode step, before the per-token path ever wrote pos_buf).
                        be.upload(
                            dec_ids_buf.as_ref(),
                            bytemuck::cast_slice(&[cur[pos] as i32]),
                        )
                        .map_err(|e| anyhow!("{e}"))?;
                        be.upload(pos_buf.as_ref(), bytemuck::cast_slice(&[pos as i32]))
                            .map_err(|e| anyhow!("{e}"))?;
                        // GPU stochastic sampling: draw this chunk's `n` uniforms from the SAME xorshift
                        // stream the per-token path consumes (one per frontier token, in order) and seed
                        // the ring slots the chained replay will read. Replay `j` (1-indexed within this
                        // chunk) feeds the token at sequence position `pos+j-1` (replay 1 feeds THIS
                        // iteration's frontier token, `cur[pos]`, just uploaded above) and its
                        // `params_advance` lands on the adapter's `p0+j` where `p0 = pos-1` (the runner's
                        // `pos` tracks one AHEAD of the device's pre-call `params[0]`, matching
                        // `execute_chain`'s own `p0+1..=p0+n` accounting) — so replay `j`'s ring slot is
                        // `(p0+j)&63 = (pos+j-1)&63`, i.e. slots `pos .. pos+n-1` for `i in 0..n`.
                        if gpu_sample {
                            for i in 0..n {
                                u_ring_host[(pos + i) & 63] =
                                    crate::sampling::next_uniform(&mut rng);
                            }
                            be.upload(u_buf.as_ref(), bytemuck::cast_slice(&u_ring_host))
                                .map_err(|e| anyhow!("{e}"))?;
                        }
                        let (plan, b) = ro.as_ref().expect("can_chain implies record-once");
                        if let Some(ids) = be
                            .execute_chain(plan.as_ref(), b, n)
                            .map_err(|e| anyhow!("{e}"))?
                        {
                            let mut stop = false;
                            let mut fed = 0usize;
                            for &id in &ids {
                                out.push(id);
                                decode_n += 1;
                                fed += 1;
                                let is_eos =
                                    !ignore_eos && (c.eos_ids.contains(&id) || id == c.eos);
                                if is_eos {
                                    stop = true;
                                    break;
                                }
                                on_token(id);
                                cur.push(id);
                                // `abort_requested` was NOT polled here before (pre-existing bug, reported):
                                // the chained path is the DEFAULT decode fast path (greedy + gpu_embed), so
                                // an `infr serve` request with a `stop` sequence kept generating all the way
                                // to `max_tokens` after its stop had already fired. The client's TEXT was
                                // right (StopMatcher suppresses emission after a hit) but the server burned
                                // the whole budget on tokens nobody would ever see — and, now, held a slot
                                // other requests were queued behind. Same shape as the EOS/max_new checks.
                                if out.len() >= max_new || crate::sampling::abort_requested(req) {
                                    stop = true;
                                    break;
                                }
                            }
                            decode_t += step_t0.elapsed();
                            // The chain fed positions `pos..pos+fed-1` with kept tokens (`cur[pos]` then
                            // each accepted sampled id); the final sampled id was pushed but never fed, so
                            // its row isn't written — `pos + fed - 1` is the last materialized position.
                            // Matches the old `prompt ++ out[..out.len()-1]` teardown on every chain case.
                            if fed > 0 {
                                last_written = Some(pos + fed - 1);
                            }
                            report_progress(
                                infr_core::GenerationPhase::Decode,
                                prompt_work,
                                decode_n,
                            );
                            if stop {
                                break;
                            }
                            pos += fed;
                            continue;
                        }
                        // Backend declined (e.g. adapter fell back to static) — per-token path below.
                    }
                }
                // Sample only after prefill, at a drained single-sequence decode boundary.
                if profile_single && pos + 1 >= prompt.len() && decode_profile_before.is_none() {
                    decode_profile_before = Some((
                        infr_core::pager_profile::snapshot(),
                        infr_core::pager_profile::device_timeline_snapshot(),
                        infr_core::pager_profile::paged_moe_layer_snapshot(),
                    ));
                    tracing::info!("[single-decode-begin] pos={pos} max_new={max_new}");
                }
                let step_t0 = std::time::Instant::now();
                let _timeline_step = if pos + 1 >= prompt.len() {
                    infr_core::timeline::begin_step(&[pos])
                } else {
                    None
                };
                let tok = cur[pos] as usize;
                let image_row = mm.and_then(|plan| {
                    plan.spans.iter().find_map(|span| {
                        (pos >= span.start && pos < span.start + span.n_tokens)
                            .then_some((&span.embeds, (pos - span.start) * ne))
                    })
                });
                let gpu_embed_tok = gpu_embed && image_row.is_none();
                // The 4-byte token id, uploaded whenever the graph declared the ids Input: for the embed
                // gather (`gpu_embed`), and for a deepseek4 hash-routed layer's `ffn_gate_tid2eid`
                // selection gather (`hash_ids`), which needs it independently of how the embedding was
                // produced. Not a round trip — this is the id the host already fed this step.
                if gpu_embed_tok || hash_ids {
                    be.upload(dec_ids_buf.as_ref(), bytemuck::cast_slice(&[tok as i32]))
                        .map_err(|e| anyhow!("{e}"))?;
                }
                if !gpu_embed_tok {
                    // Host embed (gemma scales by √n_embd; qwen3/llama identity). At the identity scale the
                    // table slice is already the row to upload — hand it straight to the backend rather
                    // than allocating a throwaway `Vec<f32>` per token to copy it.
                    let table = token_embd.get()?;
                    let row = match image_row {
                        Some((embeds, offset)) => &embeds[offset..offset + ne],
                        None => &table[tok * ne..tok * ne + ne],
                    };
                    if embed_scale == 1.0 {
                        be.upload(hidden_buf.as_ref(), bytemuck::cast_slice(row))
                            .map_err(|e| anyhow!("{e}"))?;
                    } else {
                        let emb: Vec<f32> = row.iter().map(|&x| x * embed_scale).collect();
                        be.upload(hidden_buf.as_ref(), bytemuck::cast_slice(&emb))
                            .map_err(|e| anyhow!("{e}"))?;
                    }
                }
                let rope_pos = mrope_positions
                    .as_deref()
                    .map_or(pos as i32, |table| table[pos * 4]);
                be.upload(pos_buf.as_ref(), bytemuck::cast_slice(&[rope_pos]))
                    .map_err(|e| anyhow!("{e}"))?;
                if let (Some(plan), Some(buffer)) = (mm, &pos4_buf) {
                    let row: [i32; 4] = if c.deepseek41.is_some() {
                        [i32::from(plan.image_rows(pos, 1)?[0]), 0, 0, 0]
                    } else if pos < prompt.len() {
                        plan.prompt_pos4[pos * 4..pos * 4 + 4]
                            .try_into()
                            .expect("validated multimodal prompt position row")
                    } else {
                        let delta = i32::try_from(pos - prompt.len())
                            .map_err(|_| anyhow!("multimodal decode position exceeds i32"))?;
                        let value = plan
                            .decode_base
                            .checked_add(delta)
                            .ok_or_else(|| anyhow!("multimodal decode position overflow"))?;
                        [value, value, value, 0]
                    };
                    be.upload(buffer.as_ref(), bytemuck::cast_slice(&row))
                        .map_err(|e| anyhow!("{e}"))?;
                }

                // gemma4 E2B host ipl path: this token's per-layer TOKEN embedding row (gather+dequant
                // only). `ipl_buf` is None under `gpu_ple` — the graph gathers on-device.
                if let (Some(ple), Some(ipl_buf)) = (ple, &ipl_buf) {
                    let ipl = e2b_ipl_rows(g, ple, &[tok as u32])?;
                    be.upload(ipl_buf.as_ref(), bytemuck::cast_slice(&ipl))
                        .map_err(|e| anyhow!("{e}"))?;
                }

                // Only sample once we're past the prompt (decode position = last prompt token onward).
                let is_decode = pos + 1 >= prompt.len();
                // GPU stochastic sampling: draw this step's uniform from the SAME xorshift stream the
                // host sampler would consume. Record-once (`ro.is_some()`, `RopeMode::Dynamic`) seeds the
                // ring slot `pos & 63` — the in-graph `Op::Sample` reads `u_buf[params[0] & 63]`, matching
                // the chained fast-path's geometry above, since this iteration's dispatch advances
                // `params[0]` to `pos` whether it's replayed singly here or folded into an
                // `execute_chain` chunk (see `Recorder::sample_topk_chain`). The classic per-execute
                // rebuild (`ro` is `None`, `RopeMode::Static`) has no ring — its kernel always reads
                // `u_buf[0]`, so pin the write there. Only frontier rows sample, matching the host path's
                // rng consumption exactly.
                if gpu_sample && is_decode && pos + 1 == cur.len() {
                    let slot = if ro.is_some() { pos & 63 } else { 0 };
                    u_ring_host[slot] = crate::sampling::next_uniform(&mut rng);
                    be.upload(u_buf.as_ref(), bytemuck::cast_slice(&u_ring_host))
                        .map_err(|e| anyhow!("{e}"))?;
                }
                // Sample only at the FRONTIER (this position's token is the newest one fed). A constrained
                // step can emit several deterministically-forced tokens at once — they're queued onto
                // `cur` and the following iterations just feed them (no sampling) until the frontier.
                let at_frontier = pos + 1 == cur.len();
                if is_decode && at_frontier {
                    if let Some(buffers) = gpu_penalty_buffers.as_ref() {
                        buffers.upload(
                            be,
                            std::iter::once(GpuPenaltyBuffers::control_row(
                                penalties.as_ref(),
                                penalty_previous,
                                0,
                            )),
                        )?;
                    }
                }
                // MTP Phase 1 h-tap (issue #33): only the frontier row is ever sampled/downloaded as
                // logits — same row `h_out` (when requested) captures. `dyn_replay` already excludes
                // `h_out.is_some()` (see its doc), so this is always the rebuild (`else`) branch below.
                let want_h = h_out.is_some() && is_decode && at_frontier;
                let h_width = ne * if c.qwen4exp { c.hc_mult } else { 1 };
                let h_tap_buf = if want_h {
                    Some(
                        be.alloc(h_width * 4, BufferUsage::Staging)
                            .map_err(|e| anyhow!("{e}"))?,
                    )
                } else {
                    None
                };
                let t_setup = std::time::Instant::now();
                let (setup_el, exec_el);
                let mut layer0_el = std::time::Duration::ZERO;
                let mut ple_el = std::time::Duration::ZERO;
                // Preserve the PLE handoff: submit before waiting for plans or executing layer 0.
                let ple_ticket = if ro.is_none() && c.qwen4exp {
                    let ticket = next_ple_ticket.take().unwrap_or_else(|| {
                        ple_ticket_carry::Ticket::new(
                            pos,
                            submit_ple_token(ple_worker.as_deref(), &cur, pos, c.ple_ngram_size),
                            drain_ple_ticket,
                        )
                    });
                    Some(ticket.validate(pos)?)
                } else {
                    None
                };
                let shape = Shape {
                    pos,
                    gpu_embed_tok,
                    want_h,
                };
                let mut prepared = if command_ahead {
                    ready
                        .candidate
                        .take()
                        .and_then(|candidate| shape.select(candidate))
                        .transpose()?
                } else if let Some(step) = pipeline.pending_step() {
                    let _wait = infr_core::timeline::span("decode_prepare_wait");
                    // A forced span can change the frontier/head-tap shape. Discard even an error for
                    // that unused shape; only a matching candidate's error belongs to this step.
                    shape.select(pipeline.take(step)?).transpose()?
                } else {
                    None
                };
                let next_shape = if pipeline.is_async() && ro.is_none() && is_decode {
                    let next_is_image = mm.is_some_and(|plan| {
                        plan.spans.iter().any(|span| {
                            pos + 1 >= span.start && pos + 1 < span.start + span.n_tokens
                        })
                    });
                    Shape::next(
                        pos,
                        prompt.len(),
                        end,
                        max_new.saturating_sub(out.len()),
                        cur.len(),
                        gpu_embed && !next_is_image,
                        h_out.is_some() && !want_h,
                    )
                } else {
                    None
                };
                if command_ahead && is_decode {
                    if prepared.is_none() {
                        prepared = Some(prepare_decode_plans(shape)?);
                    }
                    if let Some(next) = next_shape {
                        let candidate = if let Some(pending) = pipeline.pending_step() {
                            let _wait = infr_core::timeline::span("decode_prepare_wait");
                            let predicted = command_pending_shape
                                .take()
                                .expect("command lookahead tracks its pending shape");
                            let candidate = pipeline
                                .take(pending)
                                .unwrap_or_else(|error| (predicted, Err(anyhow!("{error}"))));
                            // Forced spans can invalidate this second prediction too, including errors.
                            next.select(candidate)
                        } else {
                            None
                        };
                        ready.candidate = Some((
                            next,
                            candidate.unwrap_or_else(|| prepare_decode_plans(next)),
                        ));
                        if ready
                            .candidate
                            .as_ref()
                            .is_some_and(|(_, candidate)| candidate.is_ok())
                        {
                            let next_is_image = mm.is_some_and(|plan| {
                                plan.spans.iter().any(|span| {
                                    next.pos + 1 >= span.start
                                        && next.pos + 1 < span.start + span.n_tokens
                                })
                            });
                            if let Some(future) = Shape::next(
                                next.pos,
                                prompt.len(),
                                end,
                                max_new.saturating_sub(out.len() + usize::from(at_frontier)),
                                cur.len() + usize::from(at_frontier),
                                gpu_embed && !next_is_image,
                                h_out.is_some() && !want_h && !next.want_h,
                            ) {
                                if pipeline
                                    .schedule(future.pos, (future, infr_core::timeline::context()))
                                    .is_ok()
                                {
                                    command_pending_shape = Some(future);
                                }
                            }
                        }
                    }
                }
                let execute_decode =
                    |main: ExecutionStage<'_>,
                     first: Option<ExecutionStage<'_>>,
                     input_ready: &mut dyn FnMut(usize) -> infr_core::error::Result<()>|
                     -> AResult<()> {
                        if !command_ahead || !is_decode {
                            return execute_decode_stages(
                                be,
                                decode_stages_enabled(be, ec.spec.mtp),
                                first,
                                main,
                                input_ready,
                                None,
                                None,
                            )
                            .map_err(|e| anyhow!("{e}"));
                        }
                        let next = ready.candidate.as_ref().and_then(|(shape, candidate)| {
                            let candidate = candidate.as_ref().ok()?;
                            let first = candidate.first.as_ref();
                            // The main plan's hidden tap is allocated by its actual step, not speculatively.
                            if first.is_none() && shape.want_h {
                                return None;
                            }
                            let bind_future = |handles: &DecodeHandles, is_first: bool| {
                                let mut bindings = Bindings::new();
                                bind_step_input(
                                    &mut bindings,
                                    handles,
                                    shape.gpu_embed_tok
                                        && (!c.qwen4exp || is_first || candidate.full_graph),
                                    dec_ids_buf.as_ref(),
                                    hidden_buf.as_ref(),
                                );
                                if is_first || candidate.full_graph {
                                    bindings.bind(handles.hidden, hidden_buf.as_ref());
                                }
                                bindings.bind(handles.positions, pos_buf.as_ref());
                                if let (Some(id), Some(buf)) = (handles.image_rows, &pos4_buf) {
                                    bindings.bind(id, buf.as_ref());
                                }
                                if let (Some(id), Some(buf)) = (handles.positions4, &pos4_buf) {
                                    bindings.bind(id, buf.as_ref());
                                }
                                if let (Some(id), Some(buf)) = (handles.pl_tok_in, &ipl_buf) {
                                    bindings.bind(id, buf.as_ref());
                                }
                                bind_layer_io(
                                    &mut bindings,
                                    handles,
                                    c.n_layer,
                                    rf_buf,
                                    yff_buf,
                                    &kbufs[..],
                                    &vbufs[..],
                                    &qsa_kbufs[..],
                                    &qsa_cbufs[..],
                                    &mrope_history_buf,
                                    &wbufs[..],
                                    qwen_wide_buf,
                                    ple_embd_buf,
                                    ple_state_buf,
                                );
                                if let Some(id) = handles.logits {
                                    bindings.bind(id, logits_buf.as_ref());
                                }
                                if let Some(id) = handles.tok_id {
                                    bindings.bind(id, id_out);
                                }
                                if let Some(id) = handles.u_in {
                                    bindings.bind(id, u_buf.as_ref());
                                }
                                if let Some(buffers) = gpu_penalty_buffers.as_ref() {
                                    buffers.bind(&mut bindings, handles);
                                }
                                bindings
                            };
                            let (plan, handles) = first.unwrap_or(&candidate.main);
                            let bindings = bind_future(handles, first.is_some());
                            let tail = (first.is_some()
                                && c.qwen4exp
                                && !ec.spec.mtp
                                && !shape.want_h
                                && h_out.is_none()
                                && decode_stages_enabled(be, ec.spec.mtp))
                            .then(|| {
                                (
                                    candidate.main.0.as_ref(),
                                    bind_future(&candidate.main.1, false),
                                )
                            });
                            Some((plan.as_ref(), bindings, [shape.pos], tail))
                        });
                        // Bindings own only buffer references; construct borrowed stage views last.
                        let next_stages = next.as_ref().and_then(|(plan, bindings, _, tail)| {
                            tail.as_ref().map(|(tail, tail_bindings)| {
                                [
                                    ExecutionStage::new(*plan, bindings),
                                    ExecutionStage::new(*tail, tail_bindings),
                                ]
                            })
                        });
                        let next_bundle = next_stages.as_ref().zip(next.as_ref()).map(
                            |(stages, (_, _, positions, _))| {
                                ExecutionLookahead::new(stages, positions)
                            },
                        );
                        execute_decode_stages(
                            be,
                            decode_stages_enabled(be, ec.spec.mtp),
                            first,
                            main,
                            input_ready,
                            next.as_ref().map(|(plan, bindings, positions, _)| {
                                (*plan, bindings, positions.as_slice())
                            }),
                            next_bundle,
                        )
                        .map_err(|e| anyhow!("{e}"))
                    };
                if let Some((plan, b)) = &ro {
                    // Record-once path: reuse the single compiled plan + bindings (no per-token rebuild).
                    setup_el = t_setup.elapsed();
                    let t_exec = std::time::Instant::now();
                    be.execute(plan.as_ref(), b).map_err(|e| anyhow!("{e}"))?;
                    exec_el = t_exec.elapsed();
                } else if c.qwen4exp {
                    // Use the same full-graph admission as the token-row service. Ineligible
                    // steps retain the L0/PLE split; full graphs consume PLE before submitting.
                    let full_graph = serial_full_graph(shape);
                    if prepared
                        .as_ref()
                        .is_some_and(|plans| plans.full_graph != full_graph)
                    {
                        return Err(anyhow!(
                            "prepared serial Decode graph mode changed unexpectedly"
                        ));
                    }
                    let first_layer = if full_graph {
                        None
                    } else {
                        let (plan0, h0) =
                            match prepared.as_mut().and_then(|plans| plans.first.take()) {
                                Some(first) => first,
                                None => prepare_decode_plan(shape, true)?,
                            };
                        let mut b0 = Bindings::new();
                        if let Some(ids) = h0.tok_ids {
                            b0.bind(ids, dec_ids_buf.as_ref());
                        }
                        // Partial spans expose hidden even when EmbedGather writes it.
                        b0.bind(h0.hidden, hidden_buf.as_ref());
                        b0.bind(h0.positions, pos_buf.as_ref());
                        if let (Some(id), Some(buf)) = (h0.image_rows, &pos4_buf) {
                            b0.bind(id, buf.as_ref());
                        }
                        if let (Some(id), Some(buf)) = (h0.positions4, &pos4_buf) {
                            b0.bind(id, buf.as_ref());
                        }
                        bind_layer_io(
                            &mut b0,
                            &h0,
                            c.n_layer,
                            rf_buf,
                            yff_buf,
                            &kbufs[..],
                            &vbufs[..],
                            &qsa_kbufs[..],
                            &qsa_cbufs[..],
                            &mrope_history_buf,
                            &wbufs[..],
                            qwen_wide_buf,
                            ple_embd_buf,
                            ple_state_buf,
                        );
                        Some((plan0, b0))
                    };
                    let ple_buf = ple_embd_buf
                        .as_ref()
                        .ok_or_else(|| anyhow!("qwen4exp session has no PLE staging buffer"))?;
                    // Both plans and bindings must exist before the backend admits the whole
                    // forward. GPU resources are prepared there, before L0 can submit anything.
                    let (plan1, h1) = match prepared.take() {
                        Some(plans) => plans.main,
                        None => prepare_decode_plan(shape, false)?,
                    };
                    let mut b1 = Bindings::new();
                    if let Some(ids) = h1.tok_ids {
                        b1.bind(ids, dec_ids_buf.as_ref());
                    }
                    b1.bind(h1.hidden, hidden_buf.as_ref());
                    b1.bind(h1.positions, pos_buf.as_ref());
                    if let (Some(id), Some(buf)) = (h1.image_rows, &pos4_buf) {
                        b1.bind(id, buf.as_ref());
                    }
                    if let (Some(id), Some(buf)) = (h1.positions4, &pos4_buf) {
                        b1.bind(id, buf.as_ref());
                    }
                    bind_layer_io(
                        &mut b1,
                        &h1,
                        c.n_layer,
                        rf_buf,
                        yff_buf,
                        &kbufs[..],
                        &vbufs[..],
                        &qsa_kbufs[..],
                        &qsa_cbufs[..],
                        &mrope_history_buf,
                        &wbufs[..],
                        qwen_wide_buf,
                        ple_embd_buf,
                        ple_state_buf,
                    );
                    b1.bind(
                        h1.logits.expect("qwen4exp tail build has logits"),
                        logits_buf.as_ref(),
                    );
                    if let Some(tid) = h1.tok_id {
                        b1.bind(tid, id_out);
                    }
                    if let Some(uin) = h1.u_in {
                        b1.bind(uin, u_buf.as_ref());
                    }
                    if let Some(buffers) = gpu_penalty_buffers.as_ref() {
                        buffers.bind(&mut b1, &h1);
                    }
                    if let (Some(ho), Some(hb)) = (h1.h_out, &h_tap_buf) {
                        b1.bind(ho, hb.as_ref());
                    }
                    setup_el = t_setup.elapsed();
                    if let Some(next) = next_shape.filter(|_| !command_ahead) {
                        pipeline.schedule(next.pos, (next, infr_core::timeline::context()))?;
                    }
                    let mut ple_ticket = ple_ticket;
                    let mut layer0_started = None;
                    let mut input_ready = |stage| -> infr_core::error::Result<()> {
                        if first_layer.is_some() && stage == 0 {
                            layer0_started = Some(std::time::Instant::now());
                            return Ok(());
                        }
                        if let Some(started) = layer0_started {
                            layer0_el = started.elapsed();
                        }
                        let ple_started = std::time::Instant::now();
                        let result = (|| -> AResult<()> {
                            let wait_span = infr_core::timeline::span("PLE_wait");
                            let ple_rows = ple_ticket
                                .take()
                                .expect("qwen4exp submitted PLE gather")
                                .take()
                                .wait()?;
                            drop(wait_span);
                            anyhow::ensure!(
                                ple_rows.len() * 4 == ple_buf.len_bytes(),
                                "qwen4exp PLE worker produced {} bytes, staging buffer has {}",
                                ple_rows.len() * 4,
                                ple_buf.len_bytes()
                            );
                            let upload_t0 = infr_core::pager_profile::start();
                            let upload_span = infr_core::timeline::span("PLE_upload");
                            be.upload(ple_buf.as_ref(), bytemuck::cast_slice(ple_rows.as_slice()))
                                .map_err(|e| anyhow!("{e}"))?;
                            drop(upload_span);
                            if let Some(elapsed) = infr_core::pager_profile::elapsed(upload_t0) {
                                infr_core::pager_profile::record_ple_upload(
                                    ple_rows.len() * 4,
                                    elapsed,
                                );
                            }
                            Ok(())
                        })();
                        ple_el = ple_started.elapsed();
                        result.map_err(|error| infr_core::error::backend(error.to_string()))
                    };
                    let t_exec = std::time::Instant::now();
                    let main = ExecutionStage::new(plan1.as_ref(), &b1);
                    let main = if first_layer.is_some()
                        && !ec.spec.mtp
                        && h_out.is_none()
                        && mtp_prefill_sink.is_none()
                    {
                        main.with_independent_host_inputs(h1.ple_embd.as_slice())
                    } else {
                        main
                    };
                    execute_decode(
                        main,
                        first_layer
                            .as_ref()
                            .map(|(plan, bindings)| ExecutionStage::new(plan.as_ref(), bindings)),
                        &mut input_ready,
                    )?;
                    exec_el = t_exec.elapsed().saturating_sub(ple_el);
                } else {
                    let reuse = match retained_decode.as_mut() {
                        Some((plan, _, embed, tap))
                            if *embed == shape.gpu_embed_tok && *tap == shape.want_h =>
                        {
                            plan.retarget_independent_decode(&[shape.pos])?
                        }
                        _ => false,
                    };
                    let (plan, h) = if reuse {
                        let (plan, h, _, _) = retained_decode.take().unwrap();
                        (plan, h)
                    } else {
                        retained_decode = None;
                        match prepared.take() {
                            Some(plans) => plans.main,
                            None => prepare_decode_plan(shape, false)?,
                        }
                    };
                    let mut b = Bindings::new();
                    bind_step_input(
                        &mut b,
                        &h,
                        gpu_embed_tok,
                        dec_ids_buf.as_ref(),
                        hidden_buf.as_ref(),
                    );
                    b.bind(h.positions, pos_buf.as_ref());
                    if let (Some(id), Some(buf)) = (h.image_rows, &pos4_buf) {
                        b.bind(id, buf.as_ref());
                    }
                    if let (Some(pid), Some(ib)) = (h.pl_tok_in, &ipl_buf) {
                        b.bind(pid, ib.as_ref());
                    }
                    bind_layer_io(
                        &mut b,
                        &h,
                        c.n_layer,
                        rf_buf,
                        yff_buf,
                        &kbufs[..],
                        &vbufs[..],
                        &qsa_kbufs[..],
                        &qsa_cbufs[..],
                        &mrope_history_buf,
                        &wbufs[..],
                        qwen_wide_buf,
                        ple_embd_buf,
                        ple_state_buf,
                    );
                    b.bind(
                        h.logits.expect("decode build has logits"),
                        logits_buf.as_ref(),
                    );
                    if let Some(tid) = h.tok_id {
                        b.bind(tid, id_out);
                    }
                    if let Some(uin) = h.u_in {
                        b.bind(uin, u_buf.as_ref());
                    }
                    if let Some(buffers) = gpu_penalty_buffers.as_ref() {
                        buffers.bind(&mut b, &h);
                    }
                    if let (Some(ho), Some(hb)) = (h.h_out, &h_tap_buf) {
                        b.bind(ho, hb.as_ref());
                    }
                    setup_el = t_setup.elapsed();
                    if let Some(next) = next_shape.filter(|_| !command_ahead) {
                        pipeline.schedule(next.pos, (next, infr_core::timeline::context()))?;
                    }
                    let t_exec = std::time::Instant::now();
                    execute_decode(
                        ExecutionStage::new(plan.as_ref(), &b),
                        None,
                        &mut |_| Ok(()),
                    )?;
                    exec_el = t_exec.elapsed();
                    if be.supports_decode_retarget() && !shape.want_h {
                        retained_decode = Some((plan, h, shape.gpu_embed_tok, shape.want_h));
                    }
                }
                if pos < prompt.len() {
                    if let Some(sink) = mtp_prefill_sink.as_deref_mut() {
                        let target_hidden = qwen_wide_buf.as_deref().ok_or_else(|| {
                            anyhow!("MTP Prefill tap requires Qwen3.8 wide residual")
                        })?;
                        sink.consume(
                            be,
                            &cur[pos..pos + 1],
                            target_hidden,
                            pos,
                            mm,
                            (
                                (
                                    wbufs[mtp_token_embd_index].as_ref(),
                                    wspecs[mtp_token_embd_index].0,
                                    wspecs[mtp_token_embd_index].1,
                                ),
                                (
                                    wbufs[mtp_lm_head_index].as_ref(),
                                    wspecs[mtp_lm_head_index].0,
                                    wspecs[mtp_lm_head_index].1,
                                ),
                            ),
                        )?;
                    }
                }
                // This step wrote `cur[pos]`'s KV row (a prompt token, a fed generated token, or a fed
                // grammar-forced token — all kept). The final sampled token and any forced tokens queued
                // past the frontier are pushed AFTER this and never re-enter the loop, so they stay
                // excluded from `last_written` — the fix for the `max_new==0` frontier and the
                // constrained-break unfed-forced-token cache-corruption cases.
                last_written = Some(pos);
                for (index, boundary) in turn_checkpoint_boundaries.iter().enumerate() {
                    if Some(pos + 1) == *boundary {
                        if let Some(ck) = turn_recurrent_ckpts[index].as_mut() {
                            ck.snapshot_all(be, &kbufs[..], &vbufs[..], ple_state_buf.as_deref())?;
                        }
                    }
                }
                if prof_dec && pos + 1 >= prompt.len() {
                    dec_setup += setup_el;
                    dec_exec += exec_el;
                    dec_layer0 += layer0_el;
                    dec_ple += ple_el;
                    if profile_single {
                        tracing::info!(
                    "[single-decode-forward] pos={pos} setup={:.3}ms exec={:.3}ms layer0={:.3}ms ple={:.3}ms",
                    setup_el.as_secs_f64() * 1e3,
                    exec_el.as_secs_f64() * 1e3,
                    layer0_el.as_secs_f64() * 1e3,
                    ple_el.as_secs_f64() * 1e3,
                );
                    }
                }

                if is_decode && at_frontier {
                    // GPU-sampled paths (argmax or stochastic): skip the [vocab] logits download
                    // entirely — the sampled id is read below (4 bytes). The one-time `logits_out` hook
                    // still wants the full row.
                    let mut have_frontier_logits = false;
                    if !(gpu_argmax || gpu_sample) || logits_out.is_some() {
                        be.download(logits_buf.as_ref(), bytemuck::cast_slice_mut(&mut logits))
                            .map_err(|e| anyhow!("{e}"))?;
                        have_frontier_logits = true;
                        crate::sampling::ensure_finite_logits(&logits, "single-stream logits")?;
                    }
                    // Phase-1 DiffusionGemma validation hook (see the param doc): this is the FIRST
                    // is_decode row — the causal prefill's last-token logits — captured before sampling
                    // touches `logits` (grammar-constrained steps overwrite it in place below).
                    if let Some(out) = logits_out.take() {
                        *out = logits.clone();
                    }
                    // MTP Phase 1 h-tap (see `want_h` above): same row, one op earlier than `logits`.
                    if let (Some(out), Some(hb)) = (h_out.take(), &h_tap_buf) {
                        let mut hrow = vec![0f32; h_width];
                        be.download(hb.as_ref(), bytemuck::cast_slice_mut(&mut hrow))
                            .map_err(|e| anyhow!("{e}"))?;
                        *out = hrow;
                    }
                    if let Some(cst) = constraint.as_deref_mut() {
                        if !ignore_eos {
                            reasoning_eos_guard.mask_eos(c, &mut logits);
                        }
                        // Grammar-forced span (serve's tool_choice "required"/named): the shared
                        // llguidance step. Empty step ⇒ the constrained span ended.
                        let (step, done) = crate::grammar::constrained_step(
                            cst,
                            &mut logits,
                            &c.eos_ids,
                            sampler,
                            &mut rng,
                        )
                        .map_err(|e| anyhow!("{e}"))?;
                        decode_t += step_t0.elapsed();
                        if step.is_empty() {
                            break;
                        }
                        for &t in &step {
                            out.push(t);
                            on_token(t);
                            cur.push(t);
                            reasoning_eos_guard.observe(c, t);
                            decode_n += 1;
                        }
                        report_progress(infr_core::GenerationPhase::Decode, prompt_work, decode_n);
                        if done || out.len() >= max_new || crate::sampling::abort_requested(req) {
                            break;
                        }
                    } else {
                        let mut next = if gpu_argmax || gpu_sample {
                            // Device-side sampling (Op::Argmax / Op::Sample): read back the 4-byte id.
                            let mut idb = [0u8; 4];
                            let readback_t0 = profile_single.then(std::time::Instant::now);
                            {
                                let _readback = infr_core::timeline::span("token_id_readback");
                                be.download(id_out, &mut idb).map_err(|e| anyhow!("{e}"))?;
                            }
                            if let Some(t0) = readback_t0 {
                                dec_id_readback += t0.elapsed();
                            }
                            crate::sampling::ensure_sampled_token(
                                u32::from_le_bytes(idb),
                                c.vocab,
                                "single-stream GPU sample",
                            )?
                        } else {
                            // Serve-only: repetition penalties patch the row in place (no-op allocation-wise
                            // — `penalties` is `None` on every other path, so this is one branch per token).
                            if let Some(p) = penalties.as_ref() {
                                p.apply(&mut logits);
                            }
                            if !ignore_eos {
                                reasoning_eos_guard.mask_eos(c, &mut logits);
                            }
                            crate::sampling::sample_logits(&logits, sampler, &mut rng)
                        };
                        if reasoning_eos_guard.blocks(c, next, ignore_eos) {
                            if !have_frontier_logits {
                                be.download(
                                    logits_buf.as_ref(),
                                    bytemuck::cast_slice_mut(&mut logits),
                                )
                                .map_err(|e| anyhow!("{e}"))?;
                                crate::sampling::ensure_finite_logits(
                                    &logits,
                                    "single-stream EOS repair",
                                )?;
                            }
                            reasoning_eos_guard.mask_eos(c, &mut logits);
                            let blocked = next;
                            next = crate::sampling::sample_logits(&logits, sampler, &mut rng);
                            tracing::warn!(
                                blocked_token = blocked,
                                replacement_token = next,
                                "Qwen3.8 suppressed premature EOS inside an open reasoning block"
                            );
                        }
                        if let Some(p) = penalties.as_mut() {
                            p.observe(next);
                        }
                        penalty_previous = Some(next);
                        reasoning_eos_guard.observe(c, next);
                        let is_eos = !ignore_eos && (c.eos_ids.contains(&next) || next == c.eos);
                        out.push(next);
                        decode_t += step_t0.elapsed();
                        decode_n += 1;
                        report_progress(infr_core::GenerationPhase::Decode, prompt_work, decode_n);
                        if !is_eos {
                            on_token(next); // stream the token (EOS is not emitted)
                        }
                        // `on_token` -> the server's stop-sequence matcher may have latched an abort (a stop
                        // string completed inside this token's text). One relaxed atomic load per token,
                        // and not even that when `req` is None.
                        if is_eos || out.len() >= max_new || crate::sampling::abort_requested(req) {
                            break;
                        }
                        cur.push(next);
                    }
                } else if is_decode {
                    // feeding a queued forced token — its KV write is the whole point of this step
                    decode_t += step_t0.elapsed();
                } else {
                    prompt_t += step_t0.elapsed();
                    report_progress(
                        infr_core::GenerationPhase::Prefill,
                        pos.saturating_add(1).saturating_sub(start),
                        decode_n,
                    );
                }
                if ro.is_none() && c.qwen4exp && !crate::sampling::abort_requested(req) {
                    // Use the committed queue, including forced spans, rather than a predicted token.
                    if let Some(next_pos) = ple_ticket_carry::next_serial_position(
                        pos,
                        end,
                        prompt.len(),
                        cur.len(),
                        out.len(),
                        max_new,
                    ) {
                        let _timeline_ple_submit =
                            infr_core::timeline::span("decode_next_ple_submit");
                        next_ple_ticket = Some(ple_ticket_carry::Ticket::new(
                            next_pos,
                            submit_ple_token(
                                ple_worker.as_deref(),
                                &cur,
                                next_pos,
                                c.ple_ngram_size,
                            ),
                            drain_ple_ticket,
                        ));
                    }
                }
                pos += 1;
            }
            Ok(())
        },
    )?;
    // TEARDOWN IS GPU WORK TOO. The record-once replay plan owns a Vulkan command buffer, and
    // dropping it runs `RecordedCmd::drop` -> `vkQueueWaitIdle` + `vkFreeCommandBuffers`. Left to
    // fall out of scope at the end of this function it would do that OUTSIDE the baton — and N
    // sequences finishing at once would then hit the queue and the command pool concurrently, which
    // is exactly the "externally synchronised" rule Vulkan states for both. The validation layer
    // caught this (UNASSIGNED-Threading-MultipleThreads-Write on VkQueue) even though every
    // *stepping* call site was already gated: the leak was in the destructor, not the hot loop.
    //
    // So take one last turn and drop it deliberately. (The prefill chunk plans are declared INSIDE
    // their gated scope, so they already drop before that scope's baton is released — drop order is
    // reverse-declaration and `_gp` is declared first.)
    {
        let _gp = req.and_then(|r| r.gate_pass());
        drop(ro);
    }
    if prof {
        let ts = |d: std::time::Duration, n: usize| {
            if d.as_secs_f64() > 0.0 {
                n as f64 / d.as_secs_f64()
            } else {
                0.0
            }
        };
        tracing::info!(
            "[cpu prof] prompt {} tok in {:.2}s ({:.1} tok/s) | decode {} tok in {:.2}s ({:.2} tok/s)",
            prompt.len(),
            prompt_t.as_secs_f64(),
            ts(prompt_t, prompt.len()),
            decode_n,
            decode_t.as_secs_f64(),
            ts(decode_t, decode_n),
        );
    }
    if prof_dec && decode_n > 0 {
        tracing::info!(
            "[dec prof] {} decode tok | setup(build+compile+bind) {:.3}ms/tok | exec(record+submit+gpu) {:.3}ms/tok",
            decode_n,
            dec_setup.as_secs_f64() * 1e3 / decode_n as f64,
            dec_exec.as_secs_f64() * 1e3 / decode_n as f64,
        );
    }
    if let Some((before, timeline_before, layers_before)) = decode_profile_before {
        let after = infr_core::pager_profile::snapshot();
        let timeline = infr_core::pager_profile::device_timeline_snapshot();
        let delta = |a: u64, b: u64| a.saturating_sub(b);
        let ms = |a: u64, b: u64| delta(a, b) as f64 / 1e6;
        let mib = |a: u64, b: u64| delta(a, b) as f64 / 1048576.0;
        // Pager timers overlap execution and one another; they are not additive stalls.
        tracing::info!(
            "[single-decode-summary] tokens={decode_n} wall={:.3}ms setup={:.3}ms exec={:.3}ms layer0={:.3}ms ple={:.3}ms id_readback={:.3}ms",
            decode_t.as_secs_f64() * 1e3,
            dec_setup.as_secs_f64() * 1e3,
            dec_exec.as_secs_f64() * 1e3,
            dec_layer0.as_secs_f64() * 1e3,
            dec_ple.as_secs_f64() * 1e3,
            dec_id_readback.as_secs_f64() * 1e3,
        );
        tracing::info!(
            "[single-decode-pager] hits={} misses={} evictions={} push={:.3}MiB/{:.3}ms dma={:.3}MiB dma_submits={} submits={} submit_cpu={:.3}ms record={:.3}ms sync={:.3}ms paging_calls={} paging_sync={:.3}ms backend_setup={:.3}ms scratch={:.3}ms layout={:.3}ms scan={:.3}ms host_reads={} mmap_reads={}",
            delta(after.gpu_hits, before.gpu_hits),
            delta(after.gpu_misses, before.gpu_misses),
            delta(after.gpu_evictions, before.gpu_evictions),
            mib(after.memcpy_bytes, before.memcpy_bytes),
            ms(after.memcpy_ns, before.memcpy_ns),
            mib(after.dedicated_transfer_bytes, before.dedicated_transfer_bytes),
            delta(after.dedicated_transfer_submits, before.dedicated_transfer_submits),
            delta(after.queue_submits, before.queue_submits),
            ms(after.queue_submit_ns, before.queue_submit_ns),
            ms(after.command_record_ns, before.command_record_ns),
            ms(after.sync_wait_ns, before.sync_wait_ns),
            delta(after.paging_sync_waits, before.paging_sync_waits),
            ms(after.paging_sync_wait_ns, before.paging_sync_wait_ns),
            ms(after.backend_setup_ns, before.backend_setup_ns),
            ms(after.backend_setup_phase_scratch_ns, before.backend_setup_phase_scratch_ns),
            ms(after.backend_setup_layout_ns, before.backend_setup_layout_ns),
            ms(after.backend_setup_paged_moe_scan_ns, before.backend_setup_paged_moe_scan_ns),
            delta(after.host_reads, before.host_reads),
            delta(after.mmap_fallbacks, before.mmap_fallbacks),
        );
        tracing::info!(
            "[single-decode-device] main_busy={:.3}ms dma_busy={:.3}ms dma_timed={} ple_work={:.3}ms ple_wait={:.3}ms hit_windows={} overlap_lower_bound={:.3}ms",
            ms(timeline.main_busy_ns, timeline_before.main_busy_ns),
            ms(timeline.dma_busy_ns, timeline_before.dma_busy_ns),
            delta(after.dedicated_transfer_gpu_timed_submits, before.dedicated_transfer_gpu_timed_submits),
            ms(after.ple_work_ns, before.ple_work_ns),
            ms(after.ple_wait_ns, before.ple_wait_ns),
            delta(after.prefetch_windows, before.prefetch_windows),
            ms(after.prefetch_confirmed_overlap_ns, before.prefetch_confirmed_overlap_ns),
        );
        for (layer, after) in infr_core::pager_profile::paged_moe_layer_snapshot()
            .into_iter()
            .enumerate()
        {
            let stats = after.saturating_sub(layers_before.get(layer).copied().unwrap_or_default());
            if stats.calls == 0 {
                continue;
            }
            tracing::info!(
                "[single-decode-layer] layer={layer} calls={} wall={:.3}ms paging_calls={} paging_sync={:.3}ms hits={} misses={} push={:.3}MiB/{:.3}ms dma={:.3}MiB submits={} submit_cpu={:.3}ms record={:.3}ms",
                stats.calls, stats.wall_ns as f64 / 1e6,
                stats.paging_sync_waits, stats.paging_sync_wait_ns as f64 / 1e6,
                stats.gpu_hits, stats.gpu_misses,
                stats.memcpy_bytes as f64 / 1048576.0, stats.memcpy_ns as f64 / 1e6,
                stats.dedicated_transfer_bytes as f64 / 1048576.0,
                stats.queue_submits, stats.queue_submit_ns as f64 / 1e6,
                stats.command_record_ns as f64 / 1e6,
            );
        }
    }
    // Record what the KV cache now holds for the next turn's prefix diff, straight from the
    // per-step `last_written` bookkeeping (`resident_after_gen`): exactly the tokens whose KV rows
    // were actually written by a kept token. This excludes the final sampled token (pushed to
    // `out` but never fed back), the `max_new == 0` un-fed frontier (the loop breaks before
    // feeding it — recording it corrupted the next "session cache warming" turn), and any
    // grammar-forced tokens queued past the frontier that a break left un-fed. On every run where
    // the old `prompt ++ out[..out.len()-1]` was already correct this is byte-identical to it.
    *cached = resident_after_gen(&cur, last_written);
    // The activation reserve is a PREDICTION, and this is the one place the predicted quantity can
    // be compared with what happened: the backend's high-water mark of concurrently-live
    // activation bytes. Nothing else in the tree observes it, so without this a reserve wrong by a
    // factor stays invisible until it fails an allocation on some other model. Reported at WARN
    // because an over-run means every context this model advertises was sized against a number
    // that does not hold.
    if let Some(peak) = be.activation_peak() {
        let rows = crate::seam::ubatch_rows(ec);
        // Both halves of what a prefill holds live, so the comparison stays honest in either
        // order: per-chunk scratch plus the layer-major residual set (whole prompt normally,
        // one bounded group on Qwen3.8), exactly as priced during placement.
        let reserved =
            crate::seam::runtime_reserve_at(c, &caps, max_ctx, kv_ring, rows, k_fmt, v_fmt)
                .saturating_add(if crate::seam::layer_major_prefill(ec, &caps, !e2b) {
                    crate::seam::layer_major_act_bytes(c, max_ctx, rows)
                } else {
                    0
                });
        // RUST_LOG=debug turns this into the measurement the reserve is re-fit against; the WARN
        // below is what a user sees when the prediction was wrong in the direction that hurts.
        tracing::debug!(
            activation_peak = peak,
            reserved,
            prefill_chunk = rows,
            ctx = max_ctx,
            "activations peaked at {:.0} MiB against a {:.0} MiB reserve",
            peak as f64 / (1u64 << 20) as f64,
            reserved as f64 / (1u64 << 20) as f64,
        );
        if peak > reserved && crate::seam::claim_act_over_reserve_report() {
            tracing::warn!(
                activation_peak = peak,
                reserved,
                prefill_chunk = rows,
                ctx = max_ctx,
                "activation reserve too low: {:.0} MiB of activations were live at once against a \
                 {:.0} MiB reserve — every context sized with this reserve is optimistic by the \
                 difference (see `dense_act_reserve_at`)",
                peak as f64 / (1u64 << 20) as f64,
                reserved as f64 / (1u64 << 20) as f64,
            );
        }
    }
    let stats = GenStats {
        // The tokens actually PREFILLED this call (the un-cached suffix) — the TTFT-honest count.
        n_prompt: prompt.len() - start,
        n_cached: start,
        prompt_secs: prompt_t.as_secs_f64(),
        n_gen: decode_n,
        decode_secs: decode_t.as_secs_f64(),
    };
    Ok((out, stats))
}

#[cfg(test)]
mod tests {
    mod service_staged_forward {
        use super::super::*;
        use infr_core::backend::Capabilities;
        use infr_core::error::{backend, Result};
        use std::sync::atomic::{AtomicBool, Ordering};
        use std::sync::Mutex;

        struct TestPlan(usize);

        impl Plan for TestPlan {
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        struct TraceBackend {
            events: Mutex<Vec<&'static str>>,
            in_staged: AtomicBool,
            paged: bool,
            dense: bool,
            fail_execute: Option<usize>,
        }

        impl Backend for TraceBackend {
            fn name(&self) -> &str {
                "service-test"
            }
            fn capabilities(&self) -> Capabilities {
                Capabilities::default()
            }
            fn alloc(&self, _: usize, _: BufferUsage) -> Result<Box<dyn Buffer>> {
                panic!("forward dispatch must use already allocated buffers")
            }
            fn upload(&self, _: &dyn Buffer, _: &[u8]) -> Result<()> {
                unreachable!()
            }
            fn download(&self, _: &dyn Buffer, _: &mut [u8]) -> Result<()> {
                unreachable!()
            }
            fn compile(&self, _: &Graph) -> Result<Box<dyn Plan>> {
                unreachable!()
            }
            fn execute(&self, plan: &dyn Plan, _: &Bindings) -> Result<()> {
                let index = plan.as_any().downcast_ref::<TestPlan>().unwrap().0;
                assert!(
                    index < 2,
                    "lookahead must never execute a future stage before ACK"
                );
                self.events
                    .lock()
                    .unwrap()
                    .push(if index == 0 { "L0" } else { "tail" });
                if self.fail_execute == Some(index) {
                    return Err(backend("stage partially submitted"));
                }
                Ok(())
            }
            fn execute_with_lookahead(
                &self,
                plan: &dyn Plan,
                bindings: &Bindings,
                next: Option<(&dyn Plan, &Bindings, &[usize])>,
            ) -> Result<()> {
                if let Some((plan, _, positions)) = next {
                    assert_eq!(plan.as_any().downcast_ref::<TestPlan>().unwrap().0, 2);
                    assert_eq!(positions, &[150_001]);
                    self.events.lock().unwrap().push("lookahead");
                }
                self.execute(plan, bindings)
            }
            fn execute_staged(
                &self,
                stages: &[ExecutionStage<'_>],
                ready: &mut dyn FnMut(usize) -> Result<()>,
                next: Option<(&dyn Plan, &Bindings, &[usize])>,
            ) -> Result<()> {
                assert_eq!(stages.len(), 2);
                assert!(!self.in_staged.swap(true, Ordering::AcqRel));
                self.events.lock().unwrap().push("staged");
                let result = (|| {
                    ready(0)?;
                    self.execute(stages[0].plan, stages[0].bindings)?;
                    ready(1)?;
                    self.execute_with_lookahead(stages[1].plan, stages[1].bindings, next)
                })();
                self.in_staged.store(false, Ordering::Release);
                self.events.lock().unwrap().push("end_staged");
                result
            }
            fn execute_staged_lookahead(
                &self,
                stages: &[ExecutionStage<'_>],
                ready: &mut dyn FnMut(usize) -> Result<()>,
                next: Option<ExecutionLookahead<'_>>,
            ) -> Result<()> {
                assert_eq!(stages.len(), 2);
                let next = next.expect("runner must retain the complete future bundle");
                assert_eq!(next.stages.len(), 2);
                assert!(next.positions == [150_001] || next.positions == [150_001, 170_003]);
                for (index, stage) in next.stages.iter().enumerate() {
                    assert_eq!(
                        stage.plan.as_any().downcast_ref::<TestPlan>().unwrap().0,
                        index + 2
                    );
                }
                let head = next.stages[0].bindings;
                let tail = next.stages[1].bindings;
                assert_eq!(
                    head.get(TensorId(0)).unwrap().len_bytes(),
                    next.positions.len() * 4
                ); // ids
                assert_eq!(
                    head.get(TensorId(1)).unwrap().len_bytes(),
                    next.positions.len() * 4
                );
                assert_eq!(
                    tail.get(TensorId(1)).unwrap().len_bytes(),
                    next.positions.len() * 4
                );
                let head_rows = head.get_rows(TensorId(2)).unwrap();
                let tail_rows = tail.get_rows(TensorId(2)).unwrap();
                assert_eq!(head_rows.len(), next.positions.len());
                assert_eq!(tail_rows.len(), head_rows.len());
                for (&head, &tail) in head_rows.iter().zip(tail_rows) {
                    assert!(std::ptr::eq(head, tail));
                }
                if head_rows.len() == 2 {
                    assert!(!std::ptr::eq(head_rows[0], head_rows[1]));
                }
                for (id, bytes) in [(3, 16), (4, 32), (5, 8), (6, 4), (7, 8)] {
                    assert_eq!(tail.get(TensorId(id)).unwrap().len_bytes(), bytes);
                }
                assert!(!self.in_staged.swap(true, Ordering::AcqRel));
                self.events.lock().unwrap().push("staged_bundle");
                let result = (|| {
                    ready(0)?;
                    self.execute(stages[0].plan, stages[0].bindings)?;
                    ready(1)?;
                    self.events
                        .lock()
                        .unwrap()
                        .extend(["prepare_next_L0", "prepare_next_tail"]);
                    self.execute(stages[1].plan, stages[1].bindings)
                })();
                self.in_staged.store(false, Ordering::Release);
                self.events.lock().unwrap().push("end_staged");
                result
            }
            fn moe_paged(&self) -> bool {
                self.paged
            }
            fn dense_paged(&self) -> bool {
                self.dense
            }
            fn sync(&self) -> Result<()> {
                Ok(())
            }
        }

        fn forward(
            has_ple: bool,
            mtp: bool,
            paged: bool,
            dense: bool,
            split: bool,
            fail_ready: bool,
            fail_execute: Option<usize>,
        ) -> (bool, Vec<&'static str>) {
            let be = TraceBackend {
                events: Mutex::new(Vec::new()),
                in_staged: AtomicBool::new(false),
                paged,
                dense,
                fail_execute,
            };
            let plans = [TestPlan(0), TestPlan(1), TestPlan(2)];
            let bindings = Bindings::new();
            let caller = std::thread::current().id();
            let staged = has_ple && !mtp && !dense && split;
            let result = execute_parallel_token_forward(
                &be,
                has_ple,
                mtp,
                split.then(|| ExecutionStage::new(&plans[0], &bindings)),
                ExecutionStage::new(&plans[1], &bindings),
                &mut |index| {
                    assert_eq!(std::thread::current().id(), caller);
                    assert_eq!(be.in_staged.load(Ordering::Acquire), staged);
                    let ple_input = !split || index == 1;
                    be.events.lock().unwrap().push(if ple_input {
                        "PLE_upload"
                    } else {
                        "ready_L0"
                    });
                    if ple_input && fail_ready {
                        return Err(backend("PLE input failed"));
                    }
                    Ok(())
                },
                Some((&plans[2], &bindings, &[150_001])),
                None,
            );
            assert!(!be.in_staged.load(Ordering::Acquire));
            (result.is_ok(), be.events.into_inner().unwrap())
        }

        #[test]
        fn serial_split_gate_unifies_residency_and_preserves_dense_paging_and_mtp() {
            for (paged, dense, mtp, staged) in [
                (false, false, false, true), // Resident and pageable experts share staged inputs.
                (true, true, false, false),
                (true, false, true, false),
                (true, false, false, true),
            ] {
                let be = TraceBackend {
                    events: Mutex::new(Vec::new()),
                    in_staged: AtomicBool::new(false),
                    paged,
                    dense,
                    fail_execute: None,
                };
                let plans = [TestPlan(0), TestPlan(1)];
                let bindings = Bindings::new();
                execute_decode_stages(
                    &be,
                    decode_stages_enabled(&be, mtp),
                    Some(ExecutionStage::new(&plans[0], &bindings)),
                    ExecutionStage::new(&plans[1], &bindings),
                    &mut |index| {
                        assert_eq!(be.in_staged.load(Ordering::Acquire), staged);
                        be.events.lock().unwrap().push(if index == 0 {
                            "ready_L0"
                        } else {
                            "PLE_upload"
                        });
                        Ok(())
                    },
                    None,
                    None,
                )
                .unwrap();
                let expected = if staged {
                    vec![
                        "staged",
                        "ready_L0",
                        "L0",
                        "PLE_upload",
                        "tail",
                        "end_staged",
                    ]
                } else {
                    vec!["ready_L0", "L0", "PLE_upload", "tail"]
                };
                assert_eq!(be.events.into_inner().unwrap(), expected);
            }
        }

        #[test]
        fn service_ple_split_uses_staged_api_and_keeps_upload_inside_forward() {
            let (ok, events) = forward(true, false, true, false, true, false, None);
            assert!(ok);
            assert_eq!(
                events,
                [
                    "staged",
                    "ready_L0",
                    "L0",
                    "PLE_upload",
                    "lookahead",
                    "tail",
                    "end_staged"
                ]
            );
        }

        #[test]
        fn service_full_graph_mtp_and_compatible_splits_keep_existing_boundaries() {
            for (has_ple, mtp, paged, dense, split) in [
                (true, false, true, false, false), // Existing full-graph policy already selected.
                (true, true, true, false, true), // Configured MTP or hidden-state synchronization.
                (false, false, true, false, true),
                (true, false, false, false, true),
                (true, false, true, true, true),
            ] {
                let (ok, events) = forward(has_ple, mtp, paged, dense, split, false, None);
                assert!(ok);
                let expected = if split && has_ple && !mtp && !dense {
                    vec![
                        "staged",
                        "ready_L0",
                        "L0",
                        "PLE_upload",
                        "lookahead",
                        "tail",
                        "end_staged",
                    ]
                } else if split {
                    vec!["ready_L0", "L0", "PLE_upload", "lookahead", "tail"]
                } else {
                    vec!["PLE_upload", "lookahead", "tail"]
                };
                assert_eq!(events, expected);
            }
        }

        #[test]
        fn service_staged_failures_never_replay_l0_or_fall_back() {
            for (fail_ready, fail_execute, expected) in [
                (
                    true,
                    None,
                    vec!["staged", "ready_L0", "L0", "PLE_upload", "end_staged"],
                ),
                (
                    false,
                    Some(0),
                    vec!["staged", "ready_L0", "L0", "end_staged"],
                ),
                (
                    false,
                    Some(1),
                    vec![
                        "staged",
                        "ready_L0",
                        "L0",
                        "PLE_upload",
                        "lookahead",
                        "tail",
                        "end_staged",
                    ],
                ),
            ] {
                let (ok, events) =
                    forward(true, false, true, false, true, fail_ready, fail_execute);
                assert!(!ok);
                assert_eq!(events, expected);
            }
        }

        struct TestBuffer(usize);
        impl Buffer for TestBuffer {
            fn len_bytes(&self) -> usize {
                self.0
            }
            fn as_any(&self) -> &dyn std::any::Any {
                self
            }
        }

        fn future_bindings<'a>(
            buffers: &'a [TestBuffer; 9],
            rows: usize,
        ) -> (Bindings<'a>, Bindings<'a>) {
            let mut head = Bindings::new();
            head.bind(TensorId(0), &buffers[0])
                .bind(TensorId(1), &buffers[1]);
            let row_bindings = [&buffers[2] as &dyn Buffer, &buffers[8] as &dyn Buffer];
            head.bind_rows(TensorId(2), row_bindings[..rows].to_vec());
            let mut tail = Bindings::new();
            tail.bind(TensorId(1), &buffers[1]);
            tail.bind_rows(TensorId(2), row_bindings[..rows].to_vec());
            // PLE, widened residual, logits, sampling uniform, and penalty control.
            for id in 3..8 {
                tail.bind(TensorId(id as u32), &buffers[id]);
            }
            (head, tail)
        }

        #[test]
        fn ordinary_split_bundle_preserves_ple_order_and_supplies_both_future_bindings() {
            let be = TraceBackend {
                events: Mutex::new(vec![]),
                in_staged: AtomicBool::new(false),
                paged: true,
                dense: false,
                fail_execute: None,
            };
            let plans = [TestPlan(0), TestPlan(1), TestPlan(2), TestPlan(3)];
            let current = Bindings::new();
            for serial in [false, true] {
                let rows = if serial { 1 } else { 2 };
                let buffers = [
                    TestBuffer(rows * 4),
                    TestBuffer(rows * 4),
                    TestBuffer(64),
                    TestBuffer(16),
                    TestBuffer(32),
                    TestBuffer(8),
                    TestBuffer(4),
                    TestBuffer(8),
                    TestBuffer(64),
                ];
                let (head, tail) = future_bindings(&buffers, rows);
                let future = [
                    ExecutionStage::new(&plans[2], &head),
                    ExecutionStage::new(&plans[3], &tail),
                ];
                be.events.lock().unwrap().clear();
                let mut ready = |index| {
                    assert!(be.in_staged.load(Ordering::Acquire));
                    be.events.lock().unwrap().push(if index == 0 {
                        "ready_L0"
                    } else {
                        "PLE_upload"
                    });
                    Ok(())
                };
                let next = Some((&plans[2] as &dyn Plan, &head, &[150_001usize][..]));
                let positions = [150_001, 170_003];
                let bundle = Some(ExecutionLookahead::new(&future, &positions[..rows]));
                if serial {
                    execute_decode_stages(
                        &be,
                        true,
                        Some(ExecutionStage::new(&plans[0], &current)),
                        ExecutionStage::new(&plans[1], &current),
                        &mut ready,
                        next,
                        bundle,
                    )
                    .unwrap();
                } else {
                    execute_parallel_token_forward(
                        &be,
                        true,
                        false,
                        Some(ExecutionStage::new(&plans[0], &current)),
                        ExecutionStage::new(&plans[1], &current),
                        &mut ready,
                        next,
                        bundle,
                    )
                    .unwrap();
                }
                assert_eq!(
                    *be.events.lock().unwrap(),
                    [
                        "staged_bundle",
                        "ready_L0",
                        "L0",
                        "PLE_upload",
                        "prepare_next_L0",
                        "prepare_next_tail",
                        "tail",
                        "end_staged"
                    ]
                );
            }
        }

        #[test]
        fn bundle_lookahead_keeps_no_split_mtp_and_stage_count_fallback_legacy() {
            for (split, mtp, future_count) in [
                (false, false, 2),
                (true, true, 2),
                (true, false, 1),
                (true, false, 0),
            ] {
                let be = TraceBackend {
                    events: Mutex::new(vec![]),
                    in_staged: AtomicBool::new(false),
                    paged: true,
                    dense: false,
                    fail_execute: None,
                };
                let plans = [TestPlan(0), TestPlan(1), TestPlan(2), TestPlan(3)];
                let bindings = Bindings::new();
                let future = [
                    ExecutionStage::new(&plans[2], &bindings),
                    ExecutionStage::new(&plans[3], &bindings),
                ];
                execute_parallel_token_forward(
                    &be,
                    true,
                    mtp,
                    split.then(|| ExecutionStage::new(&plans[0], &bindings)),
                    ExecutionStage::new(&plans[1], &bindings),
                    &mut |index| {
                        be.events.lock().unwrap().push(if split && index == 0 {
                            "ready_L0"
                        } else {
                            "PLE_upload"
                        });
                        Ok(())
                    },
                    Some((&plans[2], &bindings, &[150_001])),
                    Some(ExecutionLookahead::new(&future[..future_count], &[150_001])),
                )
                .unwrap();
                let events = be.events.into_inner().unwrap();
                assert!(!events.contains(&"staged_bundle"));
                assert_eq!(
                    events.iter().filter(|&&event| event == "lookahead").count(),
                    1
                );
                assert_eq!(events.iter().filter(|&&event| event == "tail").count(), 1);
                assert_eq!(
                    events.iter().filter(|&&event| event == "L0").count(),
                    usize::from(split)
                );
            }
        }

        #[test]
        fn bundle_lookahead_eos_abort_and_errors_drop_both_future_plans() {
            use std::sync::atomic::AtomicUsize;
            use std::sync::Arc;
            struct OwnedPlan(TestPlan, Arc<AtomicUsize>);
            impl Plan for OwnedPlan {
                fn as_any(&self) -> &dyn std::any::Any {
                    &self.0
                }
            }
            impl Drop for OwnedPlan {
                fn drop(&mut self) {
                    self.1.fetch_add(1, Ordering::SeqCst);
                }
            }
            for case in 0..5 {
                let released = Arc::new(AtomicUsize::new(0));
                let request = crate::sampling::RequestCtx::new(Default::default());
                let be = TraceBackend {
                    events: Mutex::new(vec![]),
                    in_staged: AtomicBool::new(false),
                    paged: true,
                    dense: false,
                    fail_execute: match case {
                        3 => Some(0),
                        4 => Some(1),
                        _ => None,
                    },
                };
                {
                    let candidate = GatedDecodeCandidate {
                        candidate: Some((
                            OwnedPlan(TestPlan(2), released.clone()),
                            OwnedPlan(TestPlan(3), released.clone()),
                        )),
                        request: Some(&request),
                    };
                    let (head_plan, tail_plan) = candidate.candidate.as_ref().unwrap();
                    let current_plans = [TestPlan(0), TestPlan(1)];
                    let current = Bindings::new();
                    let buffers = [
                        TestBuffer(8),
                        TestBuffer(8),
                        TestBuffer(64),
                        TestBuffer(16),
                        TestBuffer(32),
                        TestBuffer(8),
                        TestBuffer(4),
                        TestBuffer(8),
                        TestBuffer(64),
                    ];
                    let (head, tail) = future_bindings(&buffers, 2);
                    let future = [
                        ExecutionStage::new(head_plan, &head),
                        ExecutionStage::new(tail_plan, &tail),
                    ];
                    let result = execute_decode_stages(
                        &be,
                        true,
                        Some(ExecutionStage::new(&current_plans[0], &current)),
                        ExecutionStage::new(&current_plans[1], &current),
                        &mut |index| {
                            be.events.lock().unwrap().push(if index == 0 {
                                "ready_L0"
                            } else {
                                "PLE_upload"
                            });
                            if case == 2 && index == 1 {
                                return Err(backend("PLE callback failed"));
                            }
                            Ok(())
                        },
                        Some((head_plan, &head, &[150_001])),
                        Some(ExecutionLookahead::new(&future, &[150_001, 170_003])),
                    );
                    assert_eq!(result.is_err(), case >= 2);
                    if case == 1 {
                        request.abort();
                    }
                    if case < 2 {
                        assert!(parallel_decode_should_stop(Some(&request), case == 0, None));
                    }
                    assert_eq!(released.load(Ordering::SeqCst), 0);
                    assert!(candidate.candidate.is_some());
                    assert!(!be.in_staged.load(Ordering::Acquire));
                }
                assert_eq!(released.load(Ordering::SeqCst), 2);
                let events = be.events.into_inner().unwrap();
                assert_eq!(events.iter().filter(|&&event| event == "L0").count(), 1);
                assert_eq!(
                    events.iter().filter(|&&event| event == "tail").count(),
                    usize::from(case != 2 && case != 3)
                );
            }
        }
    }

    #[test]
    fn single_verify_hidden_rows_move_readback_without_changing_shape_or_bits() {
        let bits = [0, 0x8000_0000, 0x3f80_0000, 0xbf80_0000, 1, 0x7fc0_1234];
        for rows in 2..=4 {
            for width in [7, 10_240] {
                let len = rows * width;
                let mut hidden = Vec::with_capacity(len + 7);
                hidden.extend((0..len).map(|i| f32::from_bits(bits[i % bits.len()])));
                let address = hidden.as_ptr();
                let capacity = hidden.capacity();
                let result = super::take_verify_hidden_rows(&mut hidden, 0..len);
                assert_eq!(result.len(), len);
                assert_eq!(result.as_ptr(), address);
                assert_eq!(result.capacity(), capacity);
                assert!(hidden.is_empty());
                assert_eq!(hidden.capacity(), 0);
                for (i, value) in result.iter().enumerate() {
                    assert_eq!(value.to_bits(), bits[i % bits.len()]);
                }
            }
        }
    }

    #[test]
    fn multiple_verify_hidden_lanes_keep_original_readback_and_row_order() {
        for lanes in 2..=4 {
            for rows in 2..=4 {
                for width in [7, 10_240] {
                    let lane_len = rows * width;
                    let len = lanes * lane_len;
                    let mut hidden = (0..len).map(|i| i as f32 - 0.5).collect::<Vec<_>>();
                    let address = hidden.as_ptr();
                    let capacity = hidden.capacity();
                    for lane in 0..lanes {
                        let start = lane * lane_len;
                        let result =
                            super::take_verify_hidden_rows(&mut hidden, start..start + lane_len);
                        assert_eq!(result.len(), lane_len);
                        assert_eq!(hidden.len(), len);
                        assert_eq!(hidden.as_ptr(), address);
                        assert_eq!(hidden.capacity(), capacity);
                        assert_eq!(result, hidden[start..start + lane_len]);
                        for (row, value) in result.iter().enumerate() {
                            assert_eq!(value.to_bits(), ((start + row) as f32 - 0.5).to_bits());
                        }
                    }
                }
            }
        }
        assert!(super::take_verify_hidden_rows(&mut Vec::new(), 0..0).is_empty());
    }

    #[test]
    fn target_verify_suffix_width_is_uniform_and_bounded() {
        assert!(super::parallel_verify_rows([]).is_err());
        for width in 0..=6 {
            for lanes in 1..=4 {
                let result = super::parallel_verify_rows(vec![width; lanes]);
                assert_eq!(result.is_ok(), (2..=4).contains(&width));
                if let Ok(actual) = result {
                    assert_eq!(actual, width);
                }
            }
        }
        for first in 2..=4 {
            for second in 0..=6 {
                assert_eq!(
                    super::parallel_verify_rows([first, second]).is_ok(),
                    first == second
                );
            }
        }
    }

    #[test]
    fn resident_full_graph_follows_host_interlocks_and_journal_capacity() {
        let flashnext = crate::Config {
            qwen4exp: true,
            ple_layers: (0..48).map(|layer| layer == 1).collect(),
            n_layer: 48,
            n_embd: 2560,
            hc_mult: 4,
            moe: Some(crate::MoeConfig {
                n_expert: 512,
                n_used: 10,
                n_ff_exp: 640,
                scale: 1.,
                gating: infr_core::graph::MoeGating::Softmax,
                norm_w: true,
                weight_before: false,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
            }),
            ..Default::default()
        };
        let mut ec = crate::EngineConfig::default();
        ec.kernels.vulkan.decode_gpu_resident = true;
        ec.kernels.vulkan.decode_gpu_resident_full_graph = Some(true);
        ec.paging.expert_prefetch = false;
        let eligible = |c: &crate::Config, ec: &crate::EngineConfig| {
            super::resident_full_graph_decode(c, ec, "vulkan", 1, 0, false, false, 150_000)
        };
        assert!(eligible(&flashnext, &ec));
        for lanes in 0..=infr_core::backend::MAX_DECODE_ROWS + 1 {
            for sample_from in 0..=lanes {
                for capture in [false, true] {
                    for multimodal in [false, true] {
                        assert_eq!(
                            super::resident_full_graph_decode(
                                &flashnext,
                                &ec,
                                "vulkan",
                                lanes,
                                sample_from,
                                capture,
                                multimodal,
                                150_000
                            ),
                            (1..=infr_vulkan::GPU_RESIDENT_MAX_ROWS).contains(&lanes)
                                && sample_from == 0
                                && !capture
                                && !multimodal
                        );
                    }
                }
            }
        }
        for backend in ["cpu", "metal"] {
            assert!(!super::resident_full_graph_decode(
                &flashnext, &ec, backend, 1, 0, false, false, 150_000
            ));
        }
        for mode in 0..5 {
            let mut excluded = ec.clone();
            match mode {
                0 => excluded.kernels.vulkan.decode_gpu_resident_full_graph = Some(false),
                1 => excluded.kernels.vulkan.decode_gpu_resident = false,
                2 => excluded.spec.mtp = true,
                3 => excluded.paging.expert_prefetch = true,
                _ => excluded.kernels.vulkan.cpu_miss_threads = 1,
            }
            assert!(!eligible(&flashnext, &excluded));
        }
        for shape in 0..6 {
            let mut excluded = flashnext.clone();
            match shape {
                0 => excluded.n_layer = 1,
                1 => excluded.n_embd = 1280,
                2 => excluded.hc_mult = 2,
                3 => excluded.moe.as_mut().unwrap().n_expert = 256,
                4 => excluded.moe.as_mut().unwrap().n_used = 8,
                _ => excluded.moe.as_mut().unwrap().n_ff_exp = 512,
            }
            assert_eq!(eligible(&excluded, &ec), shape != 0);
        }
        let mut automatic = ec.clone();
        automatic.kernels.vulkan.decode_gpu_resident_full_graph = None;
        for (context, full_graph) in [(96 * 1024, true), (96 * 1024 + 1, false)] {
            assert_eq!(
                super::resident_full_graph_decode(
                    &flashnext, &automatic, "vulkan", 1, 0, false, false, context
                ),
                full_graph
            );
        }
        assert!(super::resident_full_graph_decode(
            &flashnext, &automatic, "vulkan", 1, 0, false, false, 30_000
        ));
        assert!(!super::resident_full_graph_decode(
            &flashnext, &automatic, "vulkan", 1, 0, false, false, 150_000
        ));

        let mut qwen4 = flashnext.clone();
        qwen4.n_layer = 40;
        qwen4.n_embd = 2048;
        qwen4.moe.as_mut().unwrap().n_expert = 256;
        qwen4.moe.as_mut().unwrap().n_used = 8;
        qwen4.moe.as_mut().unwrap().n_ff_exp = 512;
        assert_eq!(
            super::resident_full_graph_model(&qwen4),
            Some(super::ResidentFullGraphModel::PleInterlock)
        );
        for lanes in 1..=infr_vulkan::GPU_RESIDENT_MAX_ROWS {
            assert!(super::resident_full_graph_decode(
                &qwen4, &automatic, "vulkan", lanes, 0, false, false, 30_000
            ));
        }
        assert!(!eligible(&qwen4, &automatic));
        assert!(eligible(&qwen4, &ec)); // An explicit full-graph override still works at depth.
        qwen4.ple_layers.clear();
        assert!(eligible(&qwen4, &automatic)); // No host input means no PLE context policy.

        let qwen35 = crate::Config {
            qwen35: true,
            n_layer: 40,
            n_embd: 2048,
            shexp_ff: 512,
            moe: Some(crate::MoeConfig {
                n_expert: 256,
                n_used: 8,
                n_ff_exp: 512,
                scale: 1.,
                gating: infr_core::graph::MoeGating::Softmax,
                norm_w: true,
                weight_before: false,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
            }),
            ..Default::default()
        };
        for context in [30_000, 150_000] {
            assert!(super::resident_full_graph_decode(
                &qwen35, &automatic, "vulkan", 1, 0, false, false, context
            ));
        }
        assert_eq!(
            super::resident_auto_submit_layers(&flashnext, true, 30_000, 1),
            1
        );
        assert_eq!(
            super::resident_auto_submit_layers(&flashnext, false, 150_000, 1),
            2
        );
        assert_eq!(
            super::resident_auto_submit_layers(&qwen35, false, 30_000, 1),
            1
        );
        assert_eq!(
            super::resident_auto_submit_layers(&qwen35, true, 30_000, 1),
            2
        );
        assert_eq!(
            super::resident_auto_submit_layers(&qwen35, true, 30_000, 2),
            1
        );

        let mut generic_moe = qwen35.clone();
        generic_moe.qwen35 = false;
        generic_moe.n_embd = 1536;
        generic_moe.moe.as_mut().unwrap().n_expert = 128;
        generic_moe.moe.as_mut().unwrap().n_used = 4;
        generic_moe.moe.as_mut().unwrap().n_ff_exp = 256;
        generic_moe.shexp_ff = 0;
        assert!(eligible(&generic_moe, &automatic));

        let mut one_layer = generic_moe;
        one_layer.n_layer = 1;
        assert!(!eligible(&one_layer, &automatic));

        let mut dense = flashnext;
        dense.moe = None;
        assert!(!eligible(&dense, &automatic));
    }

    #[test]
    fn parallel_lm_head_reserves_tiled_padding_before_expert_freeze() {
        use infr_core::{
            graph::{Graph, TensorKind},
            DType, TensorDesc,
        };
        let vocab = 248_320;
        for rows in 1..=infr_core::backend::MAX_DECODE_ROWS {
            for independent in [false, true] {
                let mut graph = Graph::new();
                let output = graph.output(TensorDesc::new(vec![rows * vocab], DType::F32));
                let target =
                    super::parallel_lm_head_target(&mut graph, output, rows, vocab, independent);
                if independent && rows > 4 {
                    assert_ne!(target, output);
                    assert_eq!(graph.tensors[target.0 as usize].kind, TensorKind::Internal);
                    assert_eq!(graph.desc(target).shape, vec![rows, vocab]);
                    let padded_bytes = rows.div_ceil(64) * 64 * vocab * 4;
                    assert_eq!(padded_bytes, 63_569_920);
                } else {
                    assert_eq!(target, output);
                }
            }
        }
    }

    #[test]
    fn lm_head_projects_sampling_suffix_for_every_batch_shape() {
        use infr_core::backend::{Backend, Bindings, BufferUsage};
        use infr_core::graph::{Graph, Op};
        use infr_core::tensor::TensorDesc;

        let backend = infr_cpu::CpuBackend::new();
        let dim = 3;
        for batch in 1..=8 {
            for rows in 1..=batch {
                let mut graph = Graph::new();
                let hidden = graph.input(TensorDesc::new(vec![batch * dim], DType::F32));
                let input = super::lm_head_sampling_input(&mut graph, hidden, batch, rows, dim);
                assert_eq!(graph.ops.len(), usize::from(rows < batch));
                let weight = graph.weight(TensorDesc::new(vec![dim * dim], DType::F32));
                let out = graph.output(TensorDesc::new(vec![rows * dim], DType::F32));
                graph.push(Op::Linear {
                    x: input,
                    weight,
                    dst: out,
                    m: rows as u32,
                    in_f: dim as u32,
                    out_f: dim as u32,
                    w_off: 0,
                });
                let values: Vec<f32> = (0..batch * dim).map(|i| i as f32 + 1.0).collect();
                let identity = [1.0f32, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0];
                let hb = backend
                    .alloc(values.len() * 4, BufferUsage::Activations)
                    .unwrap();
                let wb = backend
                    .alloc(identity.len() * 4, BufferUsage::Weights)
                    .unwrap();
                let ob = backend
                    .alloc(rows * dim * 4, BufferUsage::Readback)
                    .unwrap();
                backend
                    .upload(hb.as_ref(), bytemuck::cast_slice(&values))
                    .unwrap();
                backend
                    .upload(wb.as_ref(), bytemuck::cast_slice(&identity))
                    .unwrap();
                let mut bindings = Bindings::new();
                bindings.bind(hidden, hb.as_ref());
                bindings.bind(weight, wb.as_ref());
                bindings.bind(out, ob.as_ref());
                let plan = backend.compile(&graph).unwrap();
                backend.execute(plan.as_ref(), &bindings).unwrap();
                let mut actual = vec![0.0f32; rows * dim];
                backend
                    .download(ob.as_ref(), bytemuck::cast_slice_mut(&mut actual))
                    .unwrap();
                assert_eq!(
                    actual,
                    values[(batch - rows) * dim..],
                    "batch={batch}, logits_rows={rows}"
                );
            }
        }
    }

    use super::{
        allocate_parallel_prefill_rows, command_ahead_cohort_ready, dense_request_exceeds_capacity,
        full_mrope_positions, mrope_kv_position_offset, mrope_rows_are_plain_rope,
        mrope_token_position, parallel_decode_should_stop, parallel_prefill_group,
        parallel_prefill_progress, prefill_chunk_end, qsa_prepare_pair_supported,
        recurrent_extension_start, resident_after_gen, sampling_suffix_start, validate_token_ids,
    };
    use infr_core::DType;

    #[test]
    fn command_ahead_requires_an_entire_bounded_decode_ready_cohort() {
        assert!(command_ahead_cohort_ready(&[3, 37], &[4, 38]));
        assert!(command_ahead_cohort_ready(&[8, 42], &[4, 38]));
        assert!(!command_ahead_cohort_ready(&[3, 36], &[4, 38]));
        assert!(!command_ahead_cohort_ready(&[2, 37], &[4, 38]));
        assert!(!command_ahead_cohort_ready(&[], &[]));
        assert!(!command_ahead_cohort_ready(&[3, 37], &[4]));
        assert!(!command_ahead_cohort_ready(&[u32::MAX as usize], &[4]));
        let rows = infr_core::backend::MAX_DECODE_ROWS;
        assert!(command_ahead_cohort_ready(&vec![3; rows], &vec![4; rows]));
        assert!(!command_ahead_cohort_ready(
            &vec![3; rows + 1],
            &vec![4; rows + 1]
        ));
    }

    #[test]
    fn parallel_abort_poll_discards_unconsumed_candidate_even_when_lane_acks_continue() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
        use std::sync::Arc;

        struct Prepared<'a>(&'a AtomicUsize);
        impl Drop for Prepared<'_> {
            fn drop(&mut self) {
                self.0.fetch_add(1, Ordering::SeqCst);
            }
        }
        for abort_before_step in [false, true] {
            let request = crate::sampling::RequestCtx::with_gate(
                Default::default(),
                Arc::new(crate::sampling::StepGate::new()),
            );
            let dropped = AtomicUsize::new(0);
            let mut forwards = 0;
            let mut callbacks = 0;
            {
                let ready = super::GatedDecodeCandidate {
                    candidate: Some(Prepared(&dropped)),
                    request: Some(&request),
                };
                if abort_before_step {
                    request.abort();
                }
                'candidate: {
                    if parallel_decode_should_stop(Some(&request), false, None) {
                        break 'candidate;
                    }
                    let _gate = request.gate_pass();
                    if parallel_decode_should_stop(Some(&request), false, None) {
                        break 'candidate;
                    }
                    forwards += 1;
                    // Both lane callbacks ACK, but a stop-sequence latch still cancels the cohort.
                    for _lane in 0..2 {
                        callbacks += 1;
                        request.abort();
                    }
                    if parallel_decode_should_stop(Some(&request), false, None) {
                        break 'candidate;
                    }
                    panic!("latched abort must prevent consuming the next prepared candidate");
                }
                assert!(ready.candidate.is_some());
                assert_eq!(dropped.load(Ordering::SeqCst), 0);
            }
            assert_eq!(forwards, usize::from(!abort_before_step));
            assert_eq!(callbacks, 2 * forwards);
            assert_eq!(dropped.load(Ordering::SeqCst), 1);
        }
        let external = Arc::new(AtomicBool::new(false));
        let request = crate::sampling::RequestCtx::new(Default::default())
            .with_external_abort(external.clone());
        assert!(!parallel_decode_should_stop(Some(&request), false, None));
        // Models cancellation arriving between the pre-gate and post-gate checks.
        external.store(true, Ordering::Release);
        assert!(parallel_decode_should_stop(Some(&request), false, None));
        let other = crate::sampling::RequestCtx::new(Default::default());
        assert!(!parallel_decode_should_stop(Some(&other), false, None));
        assert!(parallel_decode_should_stop(Some(&other), true, None));
        assert!(parallel_decode_should_stop(
            Some(&other),
            false,
            Some(&AtomicBool::new(true))
        ));
    }

    #[test]
    fn delta_ab_pair_dtype_shape_and_capability_contract() {
        use infr_core::backend::Capabilities;
        let types = [
            None,
            Some(DType::F32),
            Some(DType::Q8_0),
            Some(DType::F16),
            Some(DType::Q4K),
            Some(DType::Q6K),
        ];
        let mut cases = 0;
        for f32_cap in [false, true] {
            for q8_cap in [false, true] {
                let caps = Capabilities {
                    linear_pair_f32: f32_cap,
                    linear_pair_q8: q8_cap,
                    ..Default::default()
                };
                for (k, n) in [
                    (2560, 48),
                    (32, 48),
                    (2560, 47),
                    (2560, 49),
                    (4096, 48),
                    (0, 0),
                ] {
                    for a in types {
                        for b in types {
                            for enabled in [false, true] {
                                let expected = enabled
                                    && ((f32_cap
                                        && a == Some(DType::F32)
                                        && b == Some(DType::F32))
                                        || (q8_cap
                                            && k == 2560
                                            && n == 48
                                            && a == Some(DType::Q8_0)
                                            && b == Some(DType::Q8_0)));
                                assert_eq!(
                                    super::fuse_delta_ab_pairs_supported(enabled, &caps, k, n, [(a, b)]),
                                    expected,
                                    "enabled={enabled} f32={f32_cap} q8={q8_cap} k={k} n={n} a={a:?} b={b:?}",
                                );
                                cases += 1;
                            }
                        }
                    }
                }
            }
        }
        assert_eq!(cases, 1728);
    }

    #[test]
    fn delta_ab_batch_selection_preserves_f32_and_original_q8_multilinear_graph() {
        use infr_core::backend::Capabilities;
        let caps = Capabilities {
            linear_pair_f32: true,
            linear_pair_q8: true,
            ..Default::default()
        };
        for dtype in [DType::F32, DType::Q8_0] {
            let pair = (Some(dtype), Some(dtype));
            assert!(super::fuse_delta_ab_pairs_supported(
                true,
                &caps,
                2560,
                48,
                [pair]
            ));
            for batch in [0, 1, 2, 3, 4, 8, 16, 128, 2048, 4096] {
                for fuse in [false, true] {
                    let expected = fuse && (batch == 1 || dtype == DType::F32);
                    assert_eq!(super::delta_ab_pair_for_batch(fuse, batch, dtype), expected);
                }
            }
        }
        for enabled in [false, true] {
            let mut q8_caps = caps.clone();
            q8_caps.linear_pair_q8 = enabled;
            let fuse = super::fuse_delta_ab_pairs_supported(
                true,
                &q8_caps,
                2560,
                48,
                [(Some(DType::Q8_0), Some(DType::Q8_0))],
            );
            assert_eq!(
                super::delta_ab_pair_for_batch(fuse, 1, DType::Q8_0),
                enabled
            );
            assert!(!super::delta_ab_pair_for_batch(fuse, 2, DType::Q8_0));
        }
    }

    #[test]
    fn delta_ab_pair_session_policy_rejects_incomplete_or_unsupported_layers() {
        use infr_core::backend::Capabilities;
        let caps = Capabilities {
            linear_pair_f32: true,
            linear_pair_q8: true,
            ..Default::default()
        };
        let decide = |pairs: &[(Option<DType>, Option<DType>)]| {
            super::fuse_delta_ab_pairs_supported(true, &caps, 2560, 48, pairs.iter().copied())
        };
        let f32_pair = (Some(DType::F32), Some(DType::F32));
        let q8_pair = (Some(DType::Q8_0), Some(DType::Q8_0));
        assert!(!decide(&[]));
        assert!(!decide(&[(None, None), (None, None)]));
        assert!(decide(&[(None, None), f32_pair, (None, None), q8_pair]));
        for bad in [
            (Some(DType::Q8_0), None),
            (None, Some(DType::F32)),
            (Some(DType::F32), Some(DType::Q8_0)),
            (Some(DType::Q4K), Some(DType::Q4K)),
            (Some(DType::Q6K), Some(DType::Q6K)),
        ] {
            assert!(!decide(&[q8_pair, bad]));
            assert!(!decide(&[bad, f32_pair]));
        }
        let q8_only = Capabilities {
            linear_pair_q8: true,
            ..Default::default()
        };
        assert!(super::fuse_delta_ab_pairs_supported(
            true,
            &q8_only,
            2560,
            48,
            [q8_pair]
        ));
        assert!(!super::fuse_delta_ab_pairs_supported(
            true,
            &q8_only,
            2560,
            48,
            [f32_pair]
        ));
        let old_f32 = Capabilities {
            linear_pair_f32: true,
            ..Default::default()
        };
        assert!(super::fuse_delta_ab_pairs_supported(
            true,
            &old_f32,
            4096,
            16,
            [f32_pair]
        ));
        assert!(!super::fuse_delta_ab_pairs_supported(
            true,
            &old_f32,
            2560,
            48,
            [q8_pair]
        ));
        // Removing Q8 advertisement for an A/B run returns the entire session to split Linears.
        assert!(!super::fuse_delta_ab_pairs_supported(
            true,
            &old_f32,
            2560,
            48,
            [f32_pair, q8_pair]
        ));
    }

    #[test]
    fn prefill_planning_does_not_touch_decode_sized_suffixes() {
        let cfg = crate::Config {
            moe: Some(crate::MoeConfig {
                n_expert: 512,
                n_used: 10,
                n_ff_exp: 640,
                scale: 1.0,
                gating: infr_core::graph::MoeGating::Sigmoid,
                norm_w: true,
                weight_before: false,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
            }),
            ..Default::default()
        };
        assert!(!super::prefill_uses_layer_ring(&cfg, 153, 4096));
        assert!(super::prefill_uses_layer_ring(&cfg, 154, 4096));
        assert!(!super::prefill_uses_layer_ring(&cfg, 150000, 128));
        assert!(super::prefill_uses_layer_ring(&cfg, 150000, 256));
        assert!(!super::prefill_uses_layer_ring(
            &crate::Config::default(),
            150000,
            4096
        ));
    }

    #[test]
    fn prefill_runtime_budget_removes_only_unused_qsa_scores() {
        let cfg = crate::Config {
            qwen4exp: true,
            n_layer: 48,
            n_head: 24,
            n_kv: 4,
            n_embd: 2560,
            n_ff: 640,
            head_dim: 256,
            hc_mult: 4,
            hc_low_rank: 320,
            ssm_d_inner: 6144,
            ssm_n_group: 16,
            ssm_dt_rank: 48,
            ssm_d_state: 128,
            indexer_top_k: 2048,
            compress_ratios: vec![4; 48],
            ..Default::default()
        };
        let ec = crate::EngineConfig::default();
        let caps = infr_core::backend::Capabilities::default();
        for target in [30_000, 32_768, 32_769, 90_000, 150_000, 262_144] {
            let candidates = super::prefill_runtime_candidates(
                &cfg,
                &ec,
                &caps,
                262_144,
                target,
                false,
                4096,
                DType::Q8_0,
                DType::Q8_0,
            );
            assert_eq!(candidates[0].0, 4096);
            assert!(candidates.iter().all(|&(rows, _)| rows <= 4096));
            for (rows, reserve) in candidates {
                let original = crate::seam::runtime_reserve_at(
                    &cfg,
                    &caps,
                    262_144,
                    false,
                    rows,
                    DType::Q8_0,
                    DType::Q8_0,
                );
                let saved = crate::seam::qsa_indexer_scratch_bytes(&cfg, 262_144, rows)
                    - crate::seam::qsa_indexer_scratch_bytes(&cfg, target, rows);
                assert_eq!(reserve, original - saved);
            }
        }
        let mut manual = ec.clone();
        manual.device.ubatch_specified = true;
        let candidates = super::prefill_runtime_candidates(
            &cfg,
            &manual,
            &caps,
            262144,
            30000,
            false,
            3072,
            DType::F16,
            DType::F16,
        );
        assert_eq!(candidates.len(), 1);
        assert_eq!(candidates[0].0, 3072);
    }

    #[test]
    fn qsa_prepare_fusion_requires_matching_native_projection_dtypes() {
        assert!(qsa_prepare_pair_supported(
            Some(DType::Q4K),
            Some(DType::Q4K)
        ));
        assert!(!qsa_prepare_pair_supported(
            Some(DType::Q4K),
            Some(DType::Q6K)
        ));
        assert!(!qsa_prepare_pair_supported(None, Some(DType::Q4K)));
    }

    #[test]
    fn generated_mrope_rows_collapse_to_plain_rope() {
        let positions = [3, 4, 5, 0, 100, 100, 100, 0, 101, 101, 101, 0];
        assert!(mrope_rows_are_plain_rope(
            &positions,
            1,
            2,
            [11, 11, 10, 0],
            32
        ));
    }

    #[test]
    fn image_mrope_rows_keep_four_dimensional_rope() {
        let positions = [100, 4, 7, 0];
        assert!(!mrope_rows_are_plain_rope(
            &positions,
            0,
            1,
            [11, 11, 10, 0],
            32
        ));
    }

    #[test]
    fn post_image_plain_rope_replay_preserves_the_bus_position_offset() {
        // Bus: 800x1088 pixels -> 25x34 merged tokens. An image after one text token
        // occupies physical rows 1..851, but advances the logical cursor only to 35.
        let mut positions = vec![0, 0, 0, 0];
        for row in 0..34 {
            for column in 0..25 {
                positions.extend_from_slice(&[1, 1 + row, 1 + column, 0]);
            }
        }
        positions.extend_from_slice(&[35, 35, 35, 0, 36, 36, 36, 0]);
        assert!(mrope_rows_are_plain_rope(
            &positions,
            851,
            2,
            [11, 11, 10, 0],
            32,
        ));
        let plan = crate::seam::MropePlan {
            prompt_pos4: positions,
            spans: Vec::new(),
            decode_base: 37,
        };
        let positions = full_mrope_positions(Some(&plan), 853, 855).unwrap();
        assert_eq!(mrope_kv_position_offset(&positions, 0), Some(0));
        assert_eq!(mrope_kv_position_offset(&positions, 1), Some(0));
        assert_eq!(mrope_kv_position_offset(&positions, 851), Some(816));
        assert_eq!(mrope_kv_position_offset(&positions, 853), Some(816));
        assert_eq!(mrope_kv_position_offset(&positions, 854), Some(816));
    }

    #[test]
    fn multimodal_replay_accepts_a_plan_without_a_logical_position_offset() {
        let plan = crate::seam::MropePlan {
            prompt_pos4: vec![0, 0, 0, 0, 1, 1, 1, 0],
            spans: Vec::new(),
            decode_base: 2,
        };
        assert_eq!(mrope_kv_position_offset(&plan.prompt_pos4, 1), Some(0));
        assert_eq!(mrope_kv_position_offset(&plan.prompt_pos4, 2), None);
        assert_eq!(
            mrope_kv_position_offset(&plan.prompt_pos4, usize::MAX),
            None
        );
    }

    #[test]
    fn plain_rope_requires_consecutive_logical_positions() {
        let positions = [100, 100, 100, 0, 102, 102, 102, 0];
        assert!(!mrope_rows_are_plain_rope(
            &positions,
            0,
            2,
            [11, 11, 10, 0],
            32
        ));
    }

    #[test]
    fn parallel_mrope_history_preserves_vision_and_text_lane_positions() {
        let plan = crate::seam::MropePlan {
            prompt_pos4: vec![0, 0, 0, 0, 5, 2, 3, 0],
            spans: Vec::new(),
            decode_base: 6,
        };
        assert_eq!(
            full_mrope_positions(Some(&plan), 2, 4).unwrap(),
            [0, 0, 0, 0, 5, 2, 3, 0, 6, 6, 6, 0, 7, 7, 7, 0]
        );
        assert_eq!(mrope_token_position(Some(&plan), 1).unwrap(), 5);
        assert_eq!(mrope_token_position(Some(&plan), 3).unwrap(), 7);
        assert_eq!(
            full_mrope_positions(Some(&plan), 3, 4).unwrap(),
            [0, 0, 0, 0, 5, 2, 3, 0, 6, 6, 6, 0, 7, 7, 7, 0]
        );
        assert_eq!(
            full_mrope_positions(Some(&plan), 1, 4).unwrap(),
            [0, 0, 0, 0, 5, 2, 3, 0, 6, 6, 6, 0, 7, 7, 7, 0]
        );
        assert_eq!(
            full_mrope_positions(None, 2, 3).unwrap(),
            [0, 0, 0, 0, 1, 1, 1, 0, 2, 2, 2, 0]
        );
        assert_eq!(mrope_token_position(None, 29_772).unwrap(), 29_772);
    }

    #[test]
    fn parallel_token_steps_do_not_double_count_the_uncached_prompt_tail() {
        let prompt_tokens = 88_803usize;
        let cached_tokens = 88_751usize;
        let generated_tokens = 75_036usize;
        let max_steps = prompt_tokens
            .saturating_sub(1)
            .saturating_sub(cached_tokens)
            + generated_tokens;
        let context_limit = 163_840;

        assert_eq!(max_steps, 75_087);
        assert!(dense_request_exceeds_capacity(
            prompt_tokens,
            max_steps,
            context_limit,
            false
        ));
        assert!(!dense_request_exceeds_capacity(
            prompt_tokens,
            max_steps,
            context_limit,
            true
        ));
        assert!(cached_tokens + max_steps <= context_limit);
    }

    #[test]
    fn parallel_prefill_progress_reports_cached_and_evaluated_tokens() {
        let progress = parallel_prefill_progress(4_096, 1_024, 2_560, 32_768);
        assert_eq!(progress.phase, infr_core::GenerationPhase::Prefill);
        assert_eq!(progress.prompt_tokens, 4_096);
        assert_eq!(progress.cached_prompt_tokens, 1_024);
        assert_eq!(progress.prefill_tokens, 1_536);
        assert_eq!(progress.context_tokens, 2_560);
        assert_eq!(progress.context_limit, 32_768);
    }

    #[test]
    fn ordinary_prefill_chunks_stop_at_turn_checkpoints() {
        let checkpoints = [Some(789), Some(2405)];
        assert_eq!(prefill_chunk_end(0, 4063, 2048, &checkpoints), 789);
        assert_eq!(prefill_chunk_end(789, 4063, 2048, &checkpoints), 2405);
        assert_eq!(prefill_chunk_end(2405, 4063, 2048, &checkpoints), 4063);
    }

    #[test]
    fn frontier_checkpoint_does_not_create_a_tiny_prefill_tail() {
        let checkpoints = [None, Some(4063)];
        assert_eq!(prefill_chunk_end(0, 4063, 2048, &checkpoints), 2048);
        assert_eq!(prefill_chunk_end(2048, 4063, 2048, &checkpoints), 4063);
    }

    #[test]
    fn parallel_prefill_redistributes_unused_rows() {
        assert_eq!(
            allocate_parallel_prefill_rows(&[10, 2_000], 1_024),
            [10, 1_014]
        );
        assert_eq!(
            allocate_parallel_prefill_rows(&[2_000, 2_000], 1_025),
            [513, 512]
        );
        assert_eq!(allocate_parallel_prefill_rows(&[10, 20], 1_024), [10, 20]);
        assert!(allocate_parallel_prefill_rows(&[], 1_024).is_empty());
    }

    #[test]
    fn parallel_prefill_finishes_each_lane_before_starting_the_next() {
        assert_eq!(
            parallel_prefill_group(&[0, 0], &[8_000, 8_000], 2_051),
            Some((false, vec![0]))
        );
        assert_eq!(
            parallel_prefill_group(&[2_051, 0], &[8_000, 8_000], 2_051),
            Some((true, vec![0]))
        );
        assert_eq!(
            parallel_prefill_group(&[8_000, 0], &[8_000, 8_000], 2_051),
            Some((false, vec![1]))
        );
        assert_eq!(parallel_prefill_group(&[7, 9], &[7, 9], 2_051), None);
    }

    #[test]
    fn token_step_samples_only_a_contiguous_suffix() {
        assert_eq!(
            sampling_suffix_start(&[10, 20, 30], &[15, 21, 31]).unwrap(),
            1
        );
        assert_eq!(sampling_suffix_start(&[10, 20], &[15, 25]).unwrap(), 2);
        assert!(sampling_suffix_start(&[20, 10], &[21, 15]).is_err());
        assert!(sampling_suffix_start(&[10], &[11, 12]).is_err());
    }

    #[test]
    fn token_step_prefill_fallback_does_not_sample_before_rejoining() {
        for start in [1, 30_000, 150_000] {
            for remaining in [1, 37, 96] {
                let prompt_end = start + remaining + 1;
                for step in 0..remaining {
                    assert_eq!(
                        sampling_suffix_start(&[start + step], &[prompt_end]).unwrap(),
                        1
                    );
                }
                // The visual lane stayed untouched; both lanes now sample their Decode frontier.
                assert_eq!(
                    sampling_suffix_start(&[start, start + remaining], &[start + 1, prompt_end])
                        .unwrap(),
                    0
                );
            }
        }
    }

    #[test]
    fn recurrent_empty_cache_never_reuses_device_state() {
        assert_eq!(recurrent_extension_start(&[], &[10, 20, 30]), None);
    }

    #[test]
    fn recurrent_state_reuses_only_a_nonempty_exact_extension() {
        assert_eq!(recurrent_extension_start(&[10, 20], &[10, 20, 30]), Some(2));
        assert_eq!(recurrent_extension_start(&[10, 20], &[10, 20]), None);
        assert_eq!(recurrent_extension_start(&[10, 20], &[10, 99, 30]), None);
    }

    // ── resident_after_gen: which tokens' KV rows are recorded as materialized ────────────────
    //
    // The runner tracks `last_written` = the highest position whose KV row was actually written
    // by a kept token. These tests pin the slicing decision for the scenarios the audit flagged.

    #[test]
    fn resident_max_new_zero_excludes_unfed_frontier() {
        // max_new == 0: every prompt token is fed EXCEPT the frontier (pos = plen-1), whose KV
        // row is never written (the loop breaks before feeding it). cur == prompt; the last
        // written position is plen-2. Must record prompt[..plen-1], NOT the full prompt (the old
        // `*cached = prompt.to_vec()` bug that corrupted the next session-cache-warming turn).
        let prompt = [10u32, 11, 12, 13];
        let plen = prompt.len();
        let cached = resident_after_gen(&prompt, Some(plen - 2));
        assert_eq!(cached, &prompt[..plen - 1]);
    }

    #[test]
    fn resident_single_token_prompt_max_new_zero_is_empty() {
        // A 1-token prompt with max_new == 0: the sole token is the un-fed frontier, nothing is
        // written this call. `last_written` is None → empty (prompt[..0]).
        let prompt = [42u32];
        assert!(resident_after_gen(&prompt, None).is_empty());
    }

    #[test]
    fn resident_normal_gen_excludes_last_sampled() {
        // A normal decode: the last sampled token is pushed to `out` but never fed, so
        // cur == prompt ++ out[..out.len()-1] and last_written == cur.len()-1. Result must equal
        // the old `prompt ++ out[..out.len()-1]` exactly (no behavior change on correct runs).
        let prompt = [1u32, 2, 3];
        let out = [4u32, 5, 6]; // 6 is the final sampled token, never fed back
        let mut cur = prompt.to_vec();
        cur.extend_from_slice(&out[..out.len() - 1]);
        let last = cur.len() - 1;
        let cached = resident_after_gen(&cur, Some(last));
        let mut expect = prompt.to_vec();
        expect.extend_from_slice(&out[..out.len() - 1]);
        assert_eq!(cached, expect);
    }

    #[test]
    fn resident_constrained_break_excludes_unfed_forced() {
        // A grammar-forced span emitted several tokens at the frontier then broke; none were fed
        // (their KV rows don't exist). cur == prompt ++ prev_fed ++ forced, but last_written
        // points at the frontier (the last fed token), so the forced tokens are excluded.
        let prompt = [1u32, 2];
        let prev_fed = [7u32]; // an earlier accepted+fed generated token
        let forced = [20u32, 21, 22]; // pushed to cur+out at the frontier, then break — never fed
        let mut cur = prompt.to_vec();
        cur.extend_from_slice(&prev_fed);
        let last = cur.len() - 1; // frontier = last fed token's position
        cur.extend_from_slice(&forced);
        let cached = resident_after_gen(&cur, Some(last));
        let mut expect = prompt.to_vec();
        expect.extend_from_slice(&prev_fed);
        assert_eq!(cached, expect);
    }

    #[test]
    fn resident_clamps_to_cur_len() {
        // Defensive: an over-large `last_written` never slices past `cur`.
        assert_eq!(resident_after_gen(&[1, 2, 3], Some(99)), vec![1, 2, 3]);
    }

    // ── validate_token_ids: OOB embedding-table slicing → clean error, not a panic ────────────

    #[test]
    fn validate_token_ids_accepts_in_range() {
        assert!(validate_token_ids(&[0, 1, 2, 99], 100).is_ok());
        assert!(validate_token_ids(&[], 100).is_ok());
    }

    #[test]
    fn validate_token_ids_rejects_out_of_vocab() {
        let err = validate_token_ids(&[0, 1, 100], 100).unwrap_err();
        assert!(err.to_string().contains("out of range"));
    }

    #[test]
    fn validate_token_ids_rejects_far_out_of_vocab() {
        assert!(validate_token_ids(&[u32::MAX], 100).is_err());
    }
}

fn submit_ple_token(
    worker: Option<&super::ple::PleWorker>,
    tokens: &[u32],
    pos: usize,
    ngram: usize,
) -> AResult<super::ple::PleTicket> {
    worker
        .ok_or_else(|| anyhow!("qwen4exp session has no PLE worker"))?
        .submit(tokens, pos, ngram)
}

fn submit_ple_batch(
    worker: Option<&super::ple::PleWorker>,
    tokens: &[Vec<u32>],
    positions: impl Iterator<Item = usize>,
    ngram: usize,
) -> AResult<super::ple::PleTicket> {
    worker
        .ok_or_else(|| anyhow!("qwen4exp session has no PLE worker"))?
        .submit_batch(
            tokens
                .iter()
                .zip(positions)
                .map(|(tokens, position)| (tokens.as_slice(), position)),
            ngram,
        )
}

fn drain_ple_ticket(ticket: super::ple::PleTicket) {
    let _ = ticket.wait();
}

mod ple_ticket_carry {
    use anyhow::{anyhow, Result};

    pub(super) struct Ticket<T> {
        step: usize,
        ticket: Option<Result<T>>,
        drain: fn(T),
    }

    impl<T> Ticket<T> {
        pub(super) fn new(step: usize, ticket: Result<T>, drain: fn(T)) -> Self {
            Self {
                step,
                ticket: Some(ticket),
                drain,
            }
        }

        pub(super) fn validate(mut self, step: usize) -> Result<Self> {
            if self.step != step {
                return Err(anyhow!(
                    "PLE ticket position {} does not match {step}",
                    self.step
                ));
            }
            let ticket = self.ticket.take().expect("PLE ticket consumed once")?;
            self.ticket = Some(Ok(ticket));
            Ok(self)
        }

        pub(super) fn take(mut self) -> T {
            self.ticket
                .take()
                .expect("PLE ticket consumed once")
                .expect("PLE ticket validated before consumption")
        }
    }

    impl<T> Drop for Ticket<T> {
        fn drop(&mut self) {
            // The shared worker owns its inputs; wait only for this ticket before releasing it.
            if let Some(Ok(ticket)) = self.ticket.take() {
                (self.drain)(ticket);
            }
        }
    }

    pub(super) fn next_serial_position(
        pos: usize,
        end: usize,
        prompt_len: usize,
        cur_len: usize,
        generated: usize,
        max_new: usize,
    ) -> Option<usize> {
        let next = pos.checked_add(1)?;
        (next < end
            && next < cur_len
            && (generated < max_new || next < prompt_len.saturating_sub(1)))
        .then_some(next)
    }

    #[cfg(test)]
    mod tests {
        use super::{next_serial_position, Ticket};
        use std::sync::mpsc;

        #[test]
        fn serial_carry_uses_actual_forced_queue_and_respects_budgets() {
            assert_eq!(next_serial_position(3, 9, 4, 4, 1, 4), None);
            assert_eq!(next_serial_position(3, 9, 4, 7, 3, 4), Some(4));
            assert_eq!(next_serial_position(5, 9, 4, 7, 3, 4), Some(6));
            assert_eq!(next_serial_position(6, 9, 4, 7, 3, 4), None);
            assert_eq!(next_serial_position(3, 9, 4, 7, 4, 4), None);
            assert_eq!(next_serial_position(7, 8, 4, 9, 1, 4), None);
            assert_eq!(next_serial_position(0, 9, 4, 4, 0, 0), Some(1));
            assert_eq!(next_serial_position(1, 9, 4, 4, 0, 0), Some(2));
            assert_eq!(next_serial_position(2, 9, 4, 4, 0, 0), None);
            assert_eq!(next_serial_position(usize::MAX, 9, 4, 7, 1, 4), None);
        }

        #[test]
        fn unused_submission_error_is_ignored_but_consumed_error_is_returned() {
            drop(Ticket::new(
                4,
                Err::<(), _>(anyhow::anyhow!("unused")),
                drop,
            ));
            assert!(
                Ticket::new(4, Err::<(), _>(anyhow::anyhow!("needed")), drop)
                    .validate(4)
                    .is_err()
            );
        }

        #[test]
        fn cancel_error_unwind_and_wrong_position_drain_owned_ticket() {
            fn drain(ticket: mpsc::Receiver<()>) {
                ticket.recv().unwrap();
            }
            for reason in ["cancel", "error", "unwind", "position"] {
                std::thread::scope(|scope| {
                    let (tx, rx) = mpsc::sync_channel(0);
                    let worker = scope.spawn(move || tx.send(()).unwrap());
                    let ticket = Ticket::new(4, Ok(rx), drain);
                    if reason == "unwind" {
                        assert!(std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            let _ticket = ticket;
                            panic!("caller unwind");
                        }))
                        .is_err());
                    } else if reason == "position" {
                        assert!(ticket.validate(5).is_err());
                    } else {
                        drop(ticket);
                    }
                    worker.join().unwrap();
                });
            }
        }

        #[test]
        fn consumed_ticket_is_not_drained_twice() {
            let ticket = Ticket::new(4, Ok(7), |_| panic!("already consumed"));
            assert_eq!(ticket.validate(4).unwrap().take(), 7);
        }
    }
}

// Pure decisions shared by the ordinary serial loop and its model-free tests.
mod serial_decode_preparation {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub(super) struct Shape {
        pub pos: usize,
        pub gpu_embed_tok: bool,
        pub want_h: bool,
    }

    impl Shape {
        pub(super) fn next(
            pos: usize,
            prompt_len: usize,
            end: usize,
            remaining: usize,
            cur_len: usize,
            gpu_embed_tok: bool,
            pending_h: bool,
        ) -> Option<Self> {
            let next = pos.checked_add(1)?;
            let at_frontier = next == cur_len;
            if next < prompt_len || next >= end || remaining <= usize::from(at_frontier) {
                return None;
            }
            // Predict one new output at the frontier; queued forced tokens keep cur_len fixed.
            // The main thread checks the real shape after sampling/ACK before using this plan.
            let predicted_len = cur_len.checked_add(usize::from(at_frontier))?;
            Some(Self {
                pos: next,
                gpu_embed_tok,
                want_h: pending_h && next.checked_add(1)? == predicted_len,
            })
        }

        pub(super) fn select<T>(self, (shape, candidate): (Self, T)) -> Option<T> {
            (self == shape).then_some(candidate)
        }
    }

    #[cfg(test)]
    mod tests {
        use super::Shape;

        #[test]
        fn next_shape_stays_in_decode_and_within_output_and_context_limits() {
            assert_eq!(Shape::next(2, 4, 8, 4, 4, true, false), None);
            assert_eq!(Shape::next(3, 4, 8, 0, 4, true, false), None);
            assert_eq!(Shape::next(3, 4, 8, 1, 4, true, false), None);
            assert_eq!(Shape::next(7, 4, 8, 4, 8, true, false), None);
            assert_eq!(
                Shape::next(usize::MAX, 4, usize::MAX, 4, 4, true, false),
                None
            );
            assert_eq!(
                Shape::next(3, 4, 8, 2, 4, true, false),
                Some(Shape {
                    pos: 4,
                    gpu_embed_tok: true,
                    want_h: false,
                })
            );
        }

        #[test]
        fn forced_tokens_predict_frontier_without_consuming_another_output() {
            assert_eq!(
                Shape::next(3, 4, 9, 1, 6, false, true),
                Some(Shape {
                    pos: 4,
                    gpu_embed_tok: false,
                    want_h: false,
                })
            );
            let frontier = Shape::next(4, 4, 9, 1, 6, false, true).unwrap();
            assert_eq!(
                frontier,
                Shape {
                    pos: 5,
                    gpu_embed_tok: false,
                    want_h: true
                }
            );
            // A frontier tap is consumed by the current tail, before the next shape is used.
            assert!(!Shape::next(5, 4, 9, 2, 6, false, false).unwrap().want_h);
        }

        #[test]
        fn image_to_text_and_forced_shape_changes_reject_even_candidate_errors() {
            let predicted = Shape::next(3, 4, 9, 3, 4, true, true).unwrap();
            let actual = Shape {
                want_h: false,
                ..predicted
            };
            assert_eq!(
                actual.select((predicted, Err::<(), _>("unused head tap"))),
                None
            );
            let image = Shape {
                gpu_embed_tok: false,
                ..actual
            };
            assert_eq!(
                actual.select((image, Err::<(), _>("unused image shape"))),
                None
            );
            let wrong_pos = Shape {
                pos: actual.pos + 1,
                ..actual
            };
            assert_eq!(actual.select((wrong_pos, Ok::<_, &str>(()))), None);
            assert_eq!(
                actual.select((actual, Err::<(), _>("current shape"))),
                Some(Err("current shape"))
            );
            assert_eq!(actual.select((actual, Ok::<_, &str>(7))), Some(Ok(7)));
        }

        #[test]
        fn stop_eos_cancel_and_error_drain_unused_candidates_before_cache_teardown() {
            use std::sync::atomic::{AtomicBool, Ordering};

            // The stop reason is decided by the current tail, after scheduling. No next input
            // is fed, and an unused preparation error must not change output or cached KV rows.
            for reason in ["stop", "eos", "cancel", "error"] {
                let drained = AtomicBool::new(false);
                let mut last_written = Some(2);
                let shape = Shape::next(3, 4, 8, 3, 4, true, false).unwrap();
                let result = infr_core::step_pipeline::with_step_preparation(
                    true,
                    |next| {
                        drained.store(true, Ordering::SeqCst);
                        (next, Err::<(), _>("unused candidate"))
                    },
                    |pipeline| {
                        pipeline.schedule(shape.pos, shape).unwrap();
                        last_written = Some(3);
                        if reason == "error" {
                            Err(reason)
                        } else {
                            Ok(())
                        }
                    },
                );
                assert_eq!(result.is_err(), reason == "error");
                assert!(drained.load(Ordering::SeqCst));
                assert_eq!(
                    super::super::resident_after_gen(&[10, 11, 12, 13, 14], last_written),
                    vec![10, 11, 12, 13]
                );
            }
        }
    }
}
