//! CPU reference backend — a correctness-first interpreter of the backend-agnostic
//! [`infr_core`] compute [`Graph`]. Projection matmuls and attention use rayon for multi-core
//! parallelism; QK/PV inner loops use an 8-accumulator dot for AVX autovectorization.
//! Weights are read **zero-copy from the GGUF mmap** (no `memcpy`, no owned RAM): the bulk
//! projection weights (`Op::Linear`) are dequantized one row at a time straight from the mapping
//! inside the dot, so 12B / MoE models cost only their on-disk size in page cache. Only the tiny
//! norm weights are dequant-cached; the model writes (KV / conv / recurrent state, per-step IO) use
//! small owned buffers. It exists to (a) run every model without a GPU and (b) serve as the oracle
//! the GPU backends are validated against.
#![allow(clippy::needless_range_loop)]

pub mod kvquant;
pub mod paged;
mod pool;
pub mod task_pool;
pub mod turbo;

#[cfg(feature = "f32-gemm")]
mod dense_f32;
#[cfg(feature = "f32-gemm-profile")]
pub mod f32_profile;
mod kernels;
mod moe;
mod quant;
mod repack;

use infr_core::backend::{Backend, Bindings, Buffer, BufferUsage, Capabilities, GraphPlan, Plan};
use infr_core::config::Config;
use infr_core::error::{Error, Result};
use infr_core::exec::Provision;
use infr_core::graph::{Activation, AttnMask, Dsv4CacheFormat, Graph, MoeGating, Op, TensorKind};
use infr_core::tensor::{DType, TensorId};
use infr_gguf::dequant::dequant_block;
use infr_gguf::TensorBytes;
use std::any::Any;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};

use kernels::{
    dot, dot_bf16, dot_f16, dot_f32_batch, gated_act_fn, vec_dot_iq1m, vec_dot_iq1m_batch,
    vec_dot_iq1s, vec_dot_iq1s_batch, vec_dot_iq2s, vec_dot_iq2s_batch, vec_dot_iq2xs,
    vec_dot_iq2xs_batch, vec_dot_iq2xxs, vec_dot_iq2xxs_batch, vec_dot_iq3s, vec_dot_iq3s_batch,
    vec_dot_iq3xxs, vec_dot_iq3xxs_batch, vec_dot_iq4nl_32_batch, vec_dot_iq4xs,
    vec_dot_iq4xs_batch, vec_dot_mxfp4_32_batch, vec_dot_nvfp4_batch, vec_dot_q2_0_batch,
    vec_dot_q2k, vec_dot_q2k_batch, vec_dot_q3k, vec_dot_q3k_batch, vec_dot_q4_0_32_batch,
    vec_dot_q4_1_32_batch, vec_dot_q4k, vec_dot_q4k_batch, vec_dot_q4k_batch2, vec_dot_q4k_batch8,
    vec_dot_q5_0_32_batch, vec_dot_q5_1_32_batch, vec_dot_q5k, vec_dot_q5k_batch, vec_dot_q6k,
    vec_dot_q6k_batch, vec_dot_q8_0, vec_dot_q8_0_32_batch, vec_dot_q8_0_batch, vec_dot_tq1_0,
    vec_dot_tq1_0_batch, vec_dot_tq2_0, vec_dot_tq2_0_batch,
};
use moe::{expert_acts_kind, expert_gemm_range, ActsKind, ExpertActs};
use quant::{quantize_q8, quantize_q8_32, Q8x32, Q8};
#[cfg(target_arch = "x86_64")]
use repack::{q4k_pack, q6k_gemm_group, q6k_pack, Q6kPack};
use repack::{Q4kPack, Repack6CacheState, RepackCacheState};

/// Dequantized-weight cache: `(buffer address, byte-len, dtype) -> Arc<f32>`. See `weight_cache`.
type WeightCache = HashMap<(u64, DType), Arc<Vec<f32>>>;

/// Only graphs using the new primitives need binding preflight. Legacy graphs retain their
/// GraphPlan fast path, without an additional per-execute graph scan.
struct DenseCpuPlan {
    graph: Graph,
    ops: Vec<usize>,
}

impl Plan for DenseCpuPlan {
    fn as_any(&self) -> &dyn Any {
        self
    }
}

// ─── Q8_0 integer dot kernels ─────────────────────────────────────────────────
//
// Q8_0 weight layout: 34 bytes / 32 elements.  Bytes 0..2 = f16 scale `d`; bytes 2..34 = i8 qs.
// Activation comes in as a `Q8` super-block (256 elems), so one super-block covers 8 Q8_0 weight
// blocks.  Since both weight and activation are i8, we use the llama.cpp sign trick:
// `maddubs(abs(qw), sign(qw)·qx)` = `Σ qw[i]·qx[i]` without overflow into i16.

// ─── Q5_K integer dot kernels ─────────────────────────────────────────────────
//
// Q5_K block layout (176 bytes / 256 elems):
//   [f16 d][f16 dmin][scales[12]][qh[32]][ql[128]]
// q5 = (ql_nibble) | (((qh[l] >> bit) & 1) << 4)  ∈ 0..31  (UNSIGNED → maddubs works directly)
// Dot formula: d·sc·Σ(q5·qx) − dmin·m·Σqx  — identical structure to Q4_K.
// `q8.bsums` provides Σqx per 32-elem sub-block (precomputed in quantize_q8).

// ─── Batched dot kernels (prefill: m > 1) ────────────────────────────────────
//
// Each `vec_dot_qXk_batch(row, q8s, in_f, out)` is equivalent to calling
// `vec_dot_qXk(row, &q8s[r], in_f)` for every r, but decodes the weight row
// ONCE and loops over the m token activations with the pre-decoded data.
//
// Bit-identity guarantee: the per-token f32 result equals the single-token
// kernel exactly (integer dots have no rounding, same accumulation grouping).

// ── Q4_K batch ────────────────────────────────────────────────────────────────

// ── Q4_K 2-row tiled batch ────────────────────────────────────────────────────
//
// Process TWO output rows simultaneously so the Q8 activation data (loaded from
// L3 cache) is reused for both dots instead of loaded twice. This halves the L3
// bandwidth for Q8 reads which is the dominant bottleneck during large-batch prefill.
//
// `out_a` and `out_b` receive the dots for row `row_a` and `row_b` respectively.
// Bit-identical: each `out_x[r]` equals `vec_dot_q4k(row_x, &q8s[r], in_f)`.

// ── Q4_K 8-row tiled batch ────────────────────────────────────────────────────
//
// Process EIGHT output rows simultaneously: the Q8 activation zmm is loaded ONCE
// per (block, nibble-pair) and reused across all 8 row dots. This is 4× less
// activation traffic than the 2-row path and 8× less than the single-row path.
//
// `outs[i][r]` == `vec_dot_q4k(rows[i], &q8s[r], in_f)` — bit-identical to the
// single-token kernel (same per-block accumulation order; tiling only changes which
// rows are computed together, not the per-(row,token) arithmetic).

// ── Q6_K batch ────────────────────────────────────────────────────────────────

// ── Q8_0 batch ────────────────────────────────────────────────────────────────

// ── Q5_K batch ────────────────────────────────────────────────────────────────

// ─── Native 32-block int8 dot kernels (Q8_0 / Q5_0 at their OWN block size) ──────────────────────
//
// The K-quant/Q8_0 batch kernels above all group activations into 256-element super-blocks (`Q8`),
// which requires `in_f % 256 == 0` — true for most projections but NOT MoE's `down` projection,
// whose `in_f = n_ff_exp` can be any multiple of 32 (e.g. DiffusionGemma's 704 = 22×32). Q8_0/Q5_0's
// own native block is 32 elements, so this activation quantizes at THAT granularity instead —
// scalar only (no SIMD; this path is memory/allocation-bound, not compute-bound, so a plain scalar
// loop over int8 bytes already beats dequantizing the whole row to f32 first).

/// Hands out a process-unique [`CpuBuffer::uid`]. Monotonic and never reused, which is the whole
/// point: an address IS reused (a freed buffer's allocation, or a fresh mmap landing where the
/// previous model's was), so a cache keyed on one can hand back another weight's data.
fn next_buffer_uid() -> u64 {
    static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);
    NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// A host buffer. Weights are **mapped** — a zero-copy [`TensorBytes`] view straight into the GGUF
/// mmap (read-only, no `memcpy`, no owned RAM). Everything the model writes (KV / conv / recurrent
/// state, per-step IO) is **owned** — a plain byte vec behind a `Mutex` (so `&dyn Buffer` stays
/// `Send + Sync` and writes are safe). `&dyn Buffer` reads go through [`CpuBuffer::read`].
pub struct CpuBuffer {
    /// This buffer's identity for the backend's derived-data caches (`weight_cache`, the repack
    /// caches). It is a `uid` and not an address because those caches outlive a model: a reused
    /// `CpuBackend` (serve model reload) frees every buffer and maps a new file, and a stale entry
    /// keyed by an address the allocator or the kernel handed out again would be returned for a
    /// DIFFERENT weight — plausible numbers, no error. A uid is never handed out twice.
    uid: u64,
    store: CpuStore,
}

enum CpuStore {
    Owned(Mutex<Vec<u8>>),
    Mapped(TensorBytes),
    /// Read from the model file into the host arena on demand (normally sized by
    /// `device.ram_budget`). The bytes are only
    /// valid while pinned, which is why every op pins what it reads before running — see
    /// [`CpuBackend::pin_op_weights`].
    Paged {
        store: Arc<paged::PagedWeights>,
        id: paged::PagedId,
        nbytes: usize,
    },
}

/// A uniform read view over any storage (a `MutexGuard` for owned, the slice for mapped, a pin for
/// paged); all deref to `[u8]`.
enum CpuRead<'a> {
    Owned(std::sync::MutexGuard<'a, Vec<u8>>),
    Mapped(&'a TensorBytes),
    /// Holds the block resident for as long as the view lives.
    Pinned(infr_core::hostpager::Pin<'a>),
}

#[cfg_attr(infr_profile, infr_prof::instrument)]
impl std::ops::Deref for CpuRead<'_> {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        match self {
            CpuRead::Owned(g) => g,
            CpuRead::Mapped(t) => t,
            CpuRead::Pinned(p) => p,
        }
    }
}

#[cfg_attr(infr_profile, infr_prof::instrument)]
impl CpuBuffer {
    /// A writable buffer over `bytes` (KV, recurrent state, per-step IO).
    fn owned_buf(bytes: Vec<u8>) -> Self {
        Self {
            uid: next_buffer_uid(),
            store: CpuStore::Owned(Mutex::new(bytes)),
        }
    }
    /// A read-only zero-copy view of a GGUF mmap region (weights).
    fn mapped_buf(bytes: TensorBytes) -> Self {
        Self {
            uid: next_buffer_uid(),
            store: CpuStore::Mapped(bytes),
        }
    }
    /// Read view of the bytes (zero-copy for mapped weights; mutex guard for owned buffers; a pin
    /// for paged ones).
    ///
    /// # Panics
    /// If a PAGED weight is not resident. This path cannot read from disk — it has no way to
    /// report an I/O failure — so residency is established first, by the op's pin pre-step
    /// ([`CpuBackend::pin_op_weights`]), which runs before any op body and does return errors. A
    /// panic here means an op read a weight its `Op::io()` did not list.
    fn read(&self) -> CpuRead<'_> {
        match &self.store {
            CpuStore::Owned(m) => CpuRead::Owned(m.lock().unwrap()),
            CpuStore::Mapped(t) => CpuRead::Mapped(t),
            CpuStore::Paged { store, id, .. } => CpuRead::Pinned(store.try_pin(*id).expect(
                "cpu backend: a paged weight was read without being pinned first — the op's \
                 Op::io() reads must name every weight its body reads",
            )),
        }
    }
    /// Mutable owned storage; panics for mapped (read-only) weights.
    fn owned(&self) -> std::sync::MutexGuard<'_, Vec<u8>> {
        match &self.store {
            CpuStore::Owned(m) => m.lock().unwrap(),
            CpuStore::Mapped(_) | CpuStore::Paged { .. } => {
                panic!("cpu backend: write to a read-only weight buffer")
            }
        }
    }
}

#[cfg_attr(infr_profile, infr_prof::instrument)]
impl Buffer for CpuBuffer {
    fn len_bytes(&self) -> usize {
        match &self.store {
            CpuStore::Owned(m) => m.lock().unwrap().len(),
            CpuStore::Mapped(t) => t.len(),
            CpuStore::Paged { nbytes, .. } => *nbytes,
        }
    }
    fn as_any(&self) -> &dyn Any {
        self
    }
}

pub struct CpuBackend {
    /// Dequantized-weight cache keyed by the bound buffer's `(uid, dtype)` (weights are bound the
    /// same every step, so dequant once and reuse). Only the small norm weights (`RmsNorm` /
    /// `QkNorm`) land here — the large `Op::Linear` weights are streamed row-by-row instead (see
    /// that arm), so this never holds the whole model in f32. The uid is what makes a reused
    /// `CpuBackend` (serve model reload) safe: a freed weight's ADDRESS can be handed out again for
    /// a different weight, and an address key would then return the previous model's f32 (see
    /// [`CpuBuffer::uid`]).
    weight_cache: Mutex<WeightCache>,
    /// (layer, expert)-granular repack cache for the interleaved-x8 Q4_K GEMM ([`Q4kPack`]):
    /// keyed by the expert weight slice's [`repack::PackKey`] (same identity argument as
    /// `weight_cache`, extended to a slice WITHIN a buffer). ggml pays
    /// its `block_q4_Kx8` repack once at LOAD; this pays it once per (expert, session) instead
    /// of once per CALL. Byte-budgeted (`kernels.cpu.repack_mb`, default 4096 MiB): over budget,
    /// packs are built transient and not inserted. The `usize` is the current cached-bytes total.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    repack_cache: Mutex<RepackCacheState>,
    /// Q6_K sibling of `repack_cache` (same keying and budget knob; separate accounting) — holds
    /// e.g. the tied Q6_K lm_head's ~740 MiB pack, built once per session.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    repack6_cache: Mutex<Repack6CacheState>,
    /// Persistent spin-pool for the op interpreter's parallel loops (see `pool.rs`, threadpool
    /// restructure phase 2). Built on first use so backends constructed for tests/tiny work
    /// never spawn threads. MoeFfn's nested per-expert fan-out stays on rayon (phase 3).
    pool: std::sync::OnceLock<pool::SpinPool>,
    /// The engine configuration this backend reads its knobs from — one value, held for the
    /// backend's whole life, borrowed (never cloned) at every read site (`docs/config-plan.md`
    /// R4/R6). The knobs it reads are `kernels.cpu.{spin,spinpool,repack_mb,reference}`,
    /// `prof.prof_ops` and `debug.moe_counts{,_dump}`.
    ///
    /// Every construction site inside this repo goes through [`CpuBackend::new_with`] (S4 threaded
    /// the seam's `Arc<Config>` into them). [`CpuBackend::new`] survives as the ENV-SOURCED twin
    /// for a library caller that has no config of its own: ONE
    /// [`infr_core::config::Config::load_from_env`] per backend, in place of the scattered
    /// per-read `std::env::var` calls it replaced. It is not a bridge to be deleted — it is the
    /// documented no-argument constructor.
    cfg: Arc<Config>,
    /// Explicit opt-in for dense CPU capabilities such as the native vocoder.
    /// Existing LLM/ASR constructors retain their original numeric path.
    #[cfg(feature = "f32-gemm")]
    dense_f32_gemm: bool,
    #[cfg(feature = "f32-gemm")]
    dense_f32_threads: usize,
}

/// `default()` is `new()` — the env-sourced bridge, NOT `Config::default()`. Keeping them the same
/// value is what makes this slice behaviour-preserving: before S3 `CpuBackend` derived `Default`
/// and `new()` was `default()`, and every knob was read from the environment further down.
impl Default for CpuBackend {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg_attr(infr_profile, infr_prof::instrument)]
impl CpuBackend {
    /// A backend on the shipped configuration, with the environment folded in (see the `cfg`
    /// field). Prefer [`Self::new_with`] when you have a `Config`; nothing in this repo calls this.
    pub fn new() -> Self {
        Self::new_with(Arc::new(Config::load_from_env()))
    }

    /// A backend that reads its knobs from `cfg`. This is the constructor the campaign is heading
    /// for: no environment, no globals, no process-wide ordering hazard — two backends with
    /// different configurations can coexist in one test.
    pub fn new_with(cfg: Arc<Config>) -> Self {
        Self {
            weight_cache: Mutex::default(),
            repack_cache: Mutex::default(),
            repack6_cache: Mutex::default(),
            pool: std::sync::OnceLock::new(),
            cfg,
            #[cfg(feature = "f32-gemm")]
            dense_f32_gemm: false,
            #[cfg(feature = "f32-gemm")]
            dense_f32_threads: 4,
        }
    }

    /// Independent CPU capability with a per-backend active-thread budget.
    /// Existing constructors retain their process-global pool policy.
    pub fn new_with_thread_limit(cfg: Arc<Config>, threads: usize) -> Result<Self> {
        if threads == 0 {
            return Err(Error::backend("CPU thread limit must be positive"));
        }
        let pool = pool::SpinPool::new_bounded(&cfg.kernels.cpu, threads)
            .map_err(|e| Error::backend(format!("create bounded CPU pool: {e}")))?;
        #[allow(unused_mut)]
        let mut backend = Self::new_with(cfg);
        #[cfg(feature = "f32-gemm")]
        {
            backend.dense_f32_threads = threads;
        }
        let _ = backend.pool.set(pool);
        Ok(backend)
    }

    /// Use packed, portable SGEMM for multirow F32 Linear operations. The
    /// library's own threading is disabled: only this backend's pool executes
    /// output blocks. No weight cache or additional model copy is retained.
    #[cfg(feature = "f32-gemm")]
    pub fn with_f32_gemm(mut self) -> Result<Self> {
        // Dense vocoder graphs have short serial packing gaps between many
        // small GEMMs. Keep this isolated pool hot across a short burst; it
        // still parks after the bounded spin budget when synthesis is idle.
        let pool = pool::SpinPool::new_bounded_min_spin(
            &self.cfg.kernels.cpu,
            self.dense_f32_threads,
            self.cfg.kernels.cpu.spin.clamp(256, 16_384),
        )
        .map_err(|e| Error::backend(format!("create dense F32 CPU pool: {e}")))?;
        let _old = self.pool.take();
        let _ = self.pool.set(pool);
        self.dense_f32_gemm = true;
        Ok(self)
    }

    /// A backend in REFERENCE mode: every quantized `Op::Linear` (dense and MoE-expert) decodes
    /// its weight to f32 and takes a plain f32 dot, so the only error left is the weight's own
    /// quantization. The production path instead quantizes the ACTIVATIONS to int8 (the
    /// llama.cpp `vec_dot_*_q8_K` regime) — same arithmetic ggml uses, and ~2-3 orders of
    /// magnitude cheaper, but it carries ~4e-3 relative error on every dtype. That error is
    /// invisible at Q4_K+ yet flips greedy tokens at Q2_K, which is why a GPU-vs-CPU token
    /// comparison must use THIS mode as its oracle rather than the production kernels (see
    /// `gpu_seam_matches_cpu_qwen3_q2k`): the GPU's f32 dequant GEMV is ~1e-7 against the host
    /// decode, so the int8 CPU leg was the drifting one.
    ///
    /// Reference mode is for oracles and triage only — it is far slower and it is NOT what the
    /// CPU goldens pin (`cpu_golden_qwen3` = the production int8 path).
    ///
    /// Since S3 the mode is the `kernels.cpu.reference` config field and this is the shorthand for
    /// setting it — `new()`'s configuration with that one field flipped, so an oracle run still
    /// honours the same `kernels.cpu.*` knobs the production backend does. It has no env key and
    /// never had one: the caller chooses the mode, which is the shape the rest of the campaign
    /// converges on.
    pub fn reference() -> Self {
        Self::reference_with(Arc::new(Config::load_from_env()))
    }

    /// [`Self::reference`] on a CALLER-supplied configuration — the same `kernels.cpu.reference`
    /// flip, applied to the config the caller already holds instead of one built from the
    /// environment. S4's seam uses this (it owns an `Arc<Config>` and must not re-read the
    /// environment); `reference()` stays as the shorthand for callers that have none.
    pub fn reference_with(cfg: Arc<Config>) -> Self {
        let mut cfg = (*cfg).clone();
        cfg.kernels.cpu.reference = true;
        Self::new_with(Arc::new(cfg))
    }

    fn pool(&self) -> &pool::SpinPool {
        self.pool
            .get_or_init(|| pool::SpinPool::new(&self.cfg.kernels.cpu))
    }

    /// The repack caches' byte budget (`kernels.cpu.repack_mb`, MiB → bytes). One spelling for both
    /// [`Self::q4k_pack_for`] and [`Self::q6k_pack_for`], which had the same parse twice.
    #[cfg_attr(not(target_arch = "x86_64"), allow(dead_code))]
    pub(crate) fn repack_budget_bytes(&self) -> usize {
        self.cfg.kernels.cpu.repack_mb * 1024 * 1024
    }

    /// Fetch-or-build the [`Q4kPack`] for one weight bank slice (see `repack_cache`'s doc).
    /// `key` identifies the slice by its buffer's uid + byte range — see [`repack::PackKey`].
    /// SAFETY-adjacent note: callers only reach this from the VNNI ilv path, which implies AVX2
    /// for the pack expansion.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn q4k_pack_for(
        &self,
        key: repack::PackKey,
        w: &[u8],
        in_f: usize,
        out_f: usize,
    ) -> Arc<Q4kPack> {
        if let Some(p) = self.repack_cache.lock().unwrap().0.get(&key) {
            return p.clone();
        }
        let pack = Arc::new(unsafe { q4k_pack(w, in_f, out_f) });
        let bytes = pack.bytes();
        // Re-check under the lock: another thread may have inserted `key` between our miss and here.
        let mut guard = self.repack_cache.lock().unwrap();
        repack::cache_insert_if_absent(&mut guard, key, pack, bytes, self.repack_budget_bytes())
    }

    /// Fetch-or-build the [`Q6kPack`] for one weight bank slice — `q4k_pack_for`'s Q6_K sibling.
    #[cfg(target_arch = "x86_64")]
    pub(crate) fn q6k_pack_for(
        &self,
        key: repack::PackKey,
        w: &[u8],
        in_f: usize,
        out_f: usize,
    ) -> Arc<Q6kPack> {
        if let Some(p) = self.repack6_cache.lock().unwrap().0.get(&key) {
            return p.clone();
        }
        let pack = Arc::new(q6k_pack(w, in_f, out_f));
        let bytes = pack.bytes();
        // Re-check under the lock: another thread may have inserted `key` between our miss and here.
        let mut guard = self.repack6_cache.lock().unwrap();
        repack::cache_insert_if_absent(&mut guard, key, pack, bytes, self.repack_budget_bytes())
    }

    /// Wrap a zero-copy GGUF mmap view as a read-only weight buffer (no allocation, no `memcpy`).
    pub fn map_weight(&self, bytes: TensorBytes) -> Box<dyn Buffer> {
        Box::new(CpuBuffer::mapped_buf(bytes))
    }

    /// Wrap a registered paged weight (see [`paged::PagedWeights`]) as a read-only weight buffer.
    /// Nothing is read here: the bytes arrive on the first pin.
    pub fn paged_weight(
        &self,
        store: Arc<paged::PagedWeights>,
        id: paged::PagedId,
        nbytes: usize,
    ) -> Box<dyn Buffer> {
        Box::new(CpuBuffer {
            uid: next_buffer_uid(),
            store: CpuStore::Paged { store, id, nbytes },
        })
    }

    /// Pin every paged weight `op` READS, returning guards that keep them resident until dropped.
    ///
    /// Driven by [`Op::io`], the same exhaustive enumeration the multi-device pipeline executor
    /// uses — so a new `Op` variant cannot forget to declare its reads here without also failing
    /// that. A weight an op reads without listing panics at `CpuBuffer::read` rather than silently
    /// reading an evicted slot.
    fn pin_op_weights<'b>(
        &self,
        op: &Op,
        bindings: &'b Bindings<'b>,
    ) -> Result<Vec<infr_core::hostpager::Pin<'b>>> {
        let mut pins = Vec::new();
        for id in op.io().0 {
            let Some(buf) = bindings.get(id) else {
                continue;
            };
            // Not every bound operand is a `CpuBuffer` in every test harness; a non-CPU buffer
            // cannot be paged, so it is simply not ours to pin.
            let Some(cb) = buf.as_any().downcast_ref::<CpuBuffer>() else {
                continue;
            };
            if let CpuStore::Paged { store, id, .. } = &cb.store {
                pins.push(store.pin(*id)?);
            }
        }
        Ok(pins)
    }

    /// Fetch-or-build a dequantized weight from `weight_cache` under its `(buffer uid, dtype)` key
    /// (see `weight_cache`'s doc). `bytes` is dequantized per `key.1` on a miss.
    pub(crate) fn cached_weight(&self, key: (u64, DType), bytes: &[u8]) -> Arc<Vec<f32>> {
        if let Some(w) = self.weight_cache.lock().unwrap().get(&key) {
            return w.clone();
        }
        let w = Arc::new(bytes_to_f32(bytes, key.1));
        self.weight_cache.lock().unwrap().insert(key, w.clone());
        w
    }
}

/// Reinterpret raw buffer bytes as `f32` values per `dtype` (dequantizing quant/f16/bf16, widening
/// integer position tensors). The universal "read a tensor's value on the host".
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub(crate) fn bytes_to_f32(bytes: &[u8], dtype: DType) -> Vec<f32> {
    match dtype {
        DType::F32 => bytemuck::cast_slice::<u8, f32>(bytes).to_vec(),
        DType::I32 => bytemuck::cast_slice::<u8, i32>(bytes)
            .iter()
            .map(|&v| v as f32)
            .collect(),
        DType::U32 => bytemuck::cast_slice::<u8, u32>(bytes)
            .iter()
            .map(|&v| v as f32)
            .collect(),
        // F16 / Bf16 / all quant + codebook types go through the shared host dequant.
        other => dequant_block(other, bytes).expect("cpu backend: host dequant"),
    }
}

const DSV4_FP8_PAGE_ROWS: usize = 64;
const DSV4_FP8_DATA_BYTES: usize = 576;
const DSV4_FP8_SCALE_BYTES: usize = 8;
const DSV4_FP8_PAGE_BYTES: usize =
    DSV4_FP8_PAGE_ROWS * (DSV4_FP8_DATA_BYTES + DSV4_FP8_SCALE_BYTES);
const DSV4_MXFP4_ROW_BYTES: usize = 68;

fn dsv4_e4m3(code: u8) -> f32 {
    let sign = if code & 0x80 != 0 { -1.0 } else { 1.0 };
    let mag = code & 0x7f;
    let exp = (mag >> 3) as i32;
    let mant = (mag & 7) as f32;
    let v = if exp == 0 {
        mant * 2f32.powi(-9)
    } else if mag == 0x7f {
        f32::NAN
    } else {
        (1.0 + mant / 8.0) * 2f32.powi(exp - 7)
    };
    sign * v
}

fn dsv4_e4m3_quantize(x: f32) -> u8 {
    if x == 0.0 || !x.is_finite() {
        return if x.is_sign_negative() { 0x80 } else { 0 };
    }
    let sign = if x.is_sign_negative() { 0x80 } else { 0 };
    let ax = x.abs().min(448.0);
    let mut best = 0u8;
    let mut best_err = f32::INFINITY;
    for code in 0u8..=0x7e {
        let err = (dsv4_e4m3(code) - ax).abs();
        if err < best_err || (err == best_err && code & 1 == 0) {
            best = code;
            best_err = err;
        }
    }
    sign | best
}

fn dsv4_ue8m0_scale(xs: &[f32], max_quant: f32) -> (u8, f32) {
    let amax = xs.iter().fold(0.0f32, |m, &x| m.max(x.abs()));
    let exponent = if amax > 0.0 {
        (amax / max_quant).log2().ceil() as i32
    } else {
        -127
    }
    .clamp(-127, 128);
    ((exponent + 127) as u8, 2f32.powi(exponent))
}

fn dsv4_encode_fp8_row(src: &[f32], dst: &mut [u8], row: usize) {
    debug_assert!(src.len() >= 512);
    let page = row / DSV4_FP8_PAGE_ROWS;
    let in_page = row % DSV4_FP8_PAGE_ROWS;
    let base = page * DSV4_FP8_PAGE_BYTES;
    let data = base + in_page * DSV4_FP8_DATA_BYTES;
    let scales = base + DSV4_FP8_PAGE_ROWS * DSV4_FP8_DATA_BYTES + in_page * 8;
    for block in 0..7 {
        let s = &src[block * 64..block * 64 + 64];
        let (encoded, scale) = dsv4_ue8m0_scale(s, 448.0);
        dst[scales + block] = encoded;
        for (i, &x) in s.iter().enumerate() {
            dst[data + block * 64 + i] = dsv4_e4m3_quantize(x / scale);
        }
    }
    dst[scales + 7] = 0;
    for i in 0..64 {
        let bits = half::bf16::from_f32(src[448 + i]).to_bits().to_le_bytes();
        let off = data + 448 + 2 * i;
        dst[off..off + 2].copy_from_slice(&bits);
    }
}

fn dsv4_decode_fp8_row(src: &[u8], cache_off: usize, row: usize, dst: &mut [f32]) {
    let page = row / DSV4_FP8_PAGE_ROWS;
    let in_page = row % DSV4_FP8_PAGE_ROWS;
    let base = cache_off + page * DSV4_FP8_PAGE_BYTES;
    let data = base + in_page * DSV4_FP8_DATA_BYTES;
    let scales = base + DSV4_FP8_PAGE_ROWS * DSV4_FP8_DATA_BYTES + in_page * 8;
    for block in 0..7 {
        let scale = 2f32.powi(src[scales + block] as i32 - 127);
        for i in 0..64 {
            dst[block * 64 + i] = dsv4_e4m3(src[data + block * 64 + i]) * scale;
        }
    }
    for i in 0..64 {
        let off = data + 448 + 2 * i;
        dst[448 + i] = half::bf16::from_le_bytes([src[off], src[off + 1]]).to_f32();
    }
}

const DSV4_E2M1: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];

fn dsv4_e2m1_quantize(x: f32) -> u8 {
    let sign = if x.is_sign_negative() { 8 } else { 0 };
    let ax = x.abs();
    let mut best = 0usize;
    for i in 1..DSV4_E2M1.len() {
        let err = (DSV4_E2M1[i] - ax).abs();
        let best_err = (DSV4_E2M1[best] - ax).abs();
        if err < best_err || (err == best_err && i & 1 == 0) {
            best = i;
        }
    }
    sign | best as u8
}

fn encode_plain_block_cache(src: &[f32], dst: &mut [u8], format: Dsv4CacheFormat) {
    let (dim, group, fp8) = match format {
        Dsv4CacheFormat::Fp8Block32 => (512, 32, true),
        Dsv4CacheFormat::Mxfp4Block32 => (128, 32, false),
        Dsv4CacheFormat::Nvfp4Block16 => (512, 16, false),
        _ => unreachable!("plain cache encoder called for legacy format"),
    };
    let data_bytes = if fp8 { dim } else { dim / 2 };
    for block in 0..dim / group {
        let values = &src[block * group..(block + 1) * group];
        let amax = values.iter().map(|v| v.abs()).fold(0.0f32, f32::max);
        let (code, scale) = if format == Dsv4CacheFormat::Nvfp4Block16 {
            let code = dsv4_e4m3_quantize(amax.max(6.0 * 2.0f32.powi(-9)) / 6.0);
            (code, dsv4_e4m3(code))
        } else {
            let qmax = if fp8 { 448.0 } else { 6.0 };
            let min = if fp8 { 1e-4 } else { 6.0 * 2.0f32.powi(-126) };
            let scaled = amax.max(min) / qmax;
            let bits = scaled.to_bits();
            let exponent = (((bits >> 23) & 255) as i32 - 127 + i32::from(bits & 0x7fffff != 0))
                .clamp(-126, 127);
            ((exponent + 127) as u8, 2.0f32.powi(exponent))
        };
        dst[data_bytes + block] = code;
        for (d, &x) in values.iter().enumerate() {
            let i = block * group + d;
            if fp8 {
                dst[i] = dsv4_e4m3_quantize(x / scale) | (u8::from(x.is_sign_negative()) * 128);
            } else {
                let q = dsv4_e2m1_quantize(x / scale) | (u8::from(x.is_sign_negative()) * 8);
                if i % 2 == 0 {
                    dst[i / 2] = q;
                } else {
                    dst[i / 2] |= q << 4;
                }
            }
        }
    }
}

fn dsv4_encode_mxfp4_row(src: &[f32], dst: &mut [u8]) {
    let mut rotated = [0.0f32; 128];
    rotated.copy_from_slice(&src[..128]);
    let mut stride = 1;
    while stride < 128 {
        for base in (0..128).step_by(2 * stride) {
            for lane in 0..stride {
                let a = rotated[base + lane];
                let b = rotated[base + lane + stride];
                rotated[base + lane] = a + b;
                rotated[base + lane + stride] = a - b;
            }
        }
        stride *= 2;
    }
    for x in &mut rotated {
        *x *= 1.0 / (128.0f32).sqrt();
    }
    for block in 0..4 {
        let s = &rotated[block * 32..block * 32 + 32];
        let (encoded, scale) = dsv4_ue8m0_scale(s, 6.0);
        dst[64 + block] = encoded;
        for pair in 0..16 {
            let lo = dsv4_e2m1_quantize(s[2 * pair] / scale);
            let hi = dsv4_e2m1_quantize(s[2 * pair + 1] / scale);
            dst[block * 16 + pair] = lo | (hi << 4);
        }
    }
}

fn dsv4_decode_mxfp4_row(src: &[u8], dst: &mut [f32]) {
    for block in 0..4 {
        let scale = 2f32.powi(src[64 + block] as i32 - 127);
        for pair in 0..16 {
            let packed = src[block * 16 + pair];
            for (lane, code) in [(0usize, packed & 15), (1, packed >> 4)] {
                let sign = if code & 8 != 0 { -1.0 } else { 1.0 };
                dst[block * 32 + 2 * pair + lane] = sign * DSV4_E2M1[(code & 7) as usize] * scale;
            }
        }
    }
}

/// Borrow two *distinct* elements of a slice as `(&a, &mut b)` — used by `Op::Copy`/`CopyStrided`
/// to read the source in place instead of cloning the whole tensor. Panics if `a == b` (callers
/// handle the aliasing case separately with a temp).
fn borrow_two_mut<T>(v: &mut [T], a: usize, b: usize) -> (&T, &mut T) {
    assert_ne!(a, b, "borrow_two_mut requires distinct indices");
    if a < b {
        let (lo, hi) = v.split_at_mut(b);
        (&lo[a], &mut hi[0])
    } else {
        let (lo, hi) = v.split_at_mut(a);
        (&hi[0], &mut lo[b])
    }
}

#[cfg_attr(infr_profile, infr_prof::instrument)]
fn cpu_buf(b: &dyn Buffer) -> &CpuBuffer {
    b.as_any()
        .downcast_ref::<CpuBuffer>()
        .expect("cpu backend: buffer is not a CpuBuffer (mixed backends?)")
}

/// Dequantize the first `need` elements of a one-row-per-token KV cache at its declared `dtype`.
///
/// The DeepSeek ops (`Op::Mla`, `Op::LightningIndexer`) read their cache straight out of the bound
/// buffer rather than through the interpreter's f32 store, and both want only the `kv_len` rows in
/// use — never the whole `max_ctx`-row allocation, which at DeepSeek's 576-wide latent is most of
/// the cost of a decode step. Every dtype `WriteKv` can produce is covered; anything else is read
/// as plain f32.
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub(crate) fn dequant_cache_prefix(b: &[u8], dtype: DType, need: usize) -> Vec<f32> {
    match dtype {
        DType::F16 => bytemuck::cast_slice::<u8, u16>(b)[..need]
            .iter()
            .map(|&x| half::f16::from_bits(x).to_f32())
            .collect(),
        DType::Q8_0 => crate::dequant_prefix_q8_0(b, need),
        dt @ (DType::Turbo2 | DType::Turbo3 | DType::Turbo4) => {
            crate::turbo::dequant_prefix_orig(dt, b, need)
        }
        DType::Bf16 | DType::Q4_0 | DType::Q4_1 | DType::Q5_0 | DType::Q5_1 | DType::Iq4Nl => {
            let pb = infr_gguf::nbytes(dtype, need);
            infr_gguf::dequant::dequant_block(dtype, &b[..pb]).expect("cpu backend: KV dequant")
        }
        _ => bytemuck::cast_slice::<u8, f32>(b)[..need].to_vec(),
    }
}

/// Dequantize the first `need` elements of a Q8_0-block buffer (34 B / 32 elems, y = d*q).
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub(crate) fn dequant_prefix_q8_0(bytes: &[u8], need: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(need);
    for b in 0..need.div_ceil(32) {
        let off = b * 34;
        let d = half::f16::from_le_bytes([bytes[off], bytes[off + 1]]).to_f32();
        for i in 0..32 {
            if out.len() == need {
                break;
            }
            out.push(d * (bytes[off + 2 + i] as i8) as f32);
        }
    }
    out
}

/// Refuse a stream count the fixed-size per-token scratch every backend uses cannot hold. See
/// `infr_core::graph::HYPER_CONNECT_MAX_MULT`; `what` names the op for the panic message.
fn hyper_check_hc(hc: usize, what: &str) {
    let max = infr_core::graph::HYPER_CONNECT_MAX_MULT as usize;
    assert!(
        hc >= 1 && hc <= max,
        "{what}: hc_mult {hc} outside the supported 1..={max} (every shipped DeepSeek V4 config \
         uses 4; the GPU kernels hold a token's whole hc*hc mixing matrix in a fixed-size array)"
    );
}

/// One token's Sinkhorn normalisation for `Op::HyperConnectMix`: in place over the `hc*hc` logit
/// matrix `m`, laid out `dst + hc*src` so `dst` is the fast axis (ggml's `[dst_hc, src_hc]`).
///
/// Transcribed from `deepseek4.cpp`'s `build_hc_sinkhorn`: softmax over `dst`, `+ eps` on every
/// element, then ONE normalisation over `src` followed by `n_iter - 1` (over-`dst`, over-`src`)
/// rounds. The asymmetry is the reference's (its loop starts at `i = 1`), and the `+ eps` on each
/// sum before it divides is the second and third of the three eps sites — see
/// `Op::HyperConnectMix`'s doc. Both reductions run their axis ASCENDING, `ggml_sum_rows`' order.
///
/// Named for the axis each normalisation REDUCES over, which is the opposite of what llama.cpp's
/// `norm_cols`/`norm_rows` lambdas are called there.
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub(crate) fn hyper_sinkhorn(m: &mut [f32], hc: usize, eps: f32, n_iter: u32) {
    // Softmax over dst — a contiguous run of `hc` per src column — then the post-softmax eps.
    for src in 0..hc {
        let col = &mut m[src * hc..][..hc];
        let mx = col.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        let mut sum = 0f32;
        for v in col.iter_mut() {
            *v = (*v - mx).exp();
            sum += *v;
        }
        for v in col.iter_mut() {
            *v = *v / sum + eps;
        }
    }
    // Divide each dst row by its sum over src.
    let norm_src = |m: &mut [f32]| {
        for dst in 0..hc {
            let mut s = 0f32;
            for src in 0..hc {
                s += m[dst + hc * src];
            }
            let d = s + eps;
            for src in 0..hc {
                m[dst + hc * src] /= d;
            }
        }
    };
    // Divide each src column by its sum over dst.
    let norm_dst = |m: &mut [f32]| {
        for src in 0..hc {
            let col = &mut m[src * hc..][..hc];
            let d = col.iter().sum::<f32>() + eps;
            for v in col.iter_mut() {
                *v /= d;
            }
        }
    };
    norm_src(m);
    for _ in 1..n_iter {
        norm_dst(m);
        norm_src(m);
    }
}

/// Device-side stochastic sampling reference (see `Op::Sample`) — IDENTICAL order of operations to
/// the host `sample_logits` (top-k select desc, softmax(temp), nucleus, CDF walk) with the uniform
/// draw `uu` factored out. `top_k == 0` is the "disable top-k" sentinel → NO truncation (`k == len`);
/// any `top_k >= 1` truncates to `min(top_k, len)`. Returns the sampled token index.
#[cfg_attr(infr_profile, infr_prof::instrument)]
pub(crate) fn sample_token(logits: &[f32], uu: f32, top_k: usize, temp: f32, top_p: f32) -> u32 {
    // top_k == 0 disables truncation; otherwise cap at the vocab length. Guarding here keeps the
    // `select_nth_unstable_by(k - 1)` below from underflowing when top_k == 0 (k would be 0).
    let k = if top_k == 0 {
        logits.len()
    } else {
        top_k.min(logits.len())
    };
    let cmp = |a: &usize, b: &usize| {
        logits[*b]
            .partial_cmp(&logits[*a])
            .unwrap_or(std::cmp::Ordering::Equal)
    };
    let mut idx: Vec<usize> = (0..logits.len()).collect();
    if k < logits.len() {
        idx.select_nth_unstable_by(k - 1, cmp);
        idx.truncate(k);
    }
    idx.sort_unstable_by(cmp);
    let maxl = logits[idx[0]];
    let mut probs: Vec<f32> = idx
        .iter()
        .map(|&i| ((logits[i] - maxl) / temp).exp())
        .collect();
    let sum: f32 = probs.iter().sum();
    for p in probs.iter_mut() {
        *p /= sum;
    }
    let mut cum = 0.0;
    let mut cutoff = probs.len();
    for (j, &p) in probs.iter().enumerate() {
        cum += p;
        if cum >= top_p {
            cutoff = j + 1;
            break;
        }
    }
    let total: f32 = probs[..cutoff].iter().sum();
    let r = uu * total;
    let mut tok = idx[cutoff - 1] as u32;
    let mut acc = 0.0;
    for j in 0..cutoff {
        acc += probs[j];
        if r <= acc {
            tok = idx[j] as u32;
            break;
        }
    }
    tok
}

#[cfg_attr(infr_profile, infr_prof::instrument)]
impl Backend for CpuBackend {
    fn name(&self) -> &str {
        "cpu"
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities {
            name: "cpu-reference".into(),
            // The scalar interpreter has no GPU-kernel tier choice; these per-type feature flags
            // don't gate any CPU op handler (they select Vulkan/Metal shaders). f16/i8 math is
            // available in the interpreter; the matrix/dot-primitive shapes are N-A → None/off.
            f16: true,
            coopmat_f16: None,
            f8: false,
            coopmat_f8: None,
            i8: true,
            i8_dot: false,
            coopmat_i8: None,
            bf16: false,
            coopmat_bf16: None,
            subgroup_min: 0,
            subgroup_max: 0,
            sg_pref: 0, // no subgroup pinning on the scalar interpreter
            // Device-class fields: there is no GPU here, so no watchdog and nothing to bound.
            // (`integrated` means "an iGPU whose submits must stay under a TDR" — NOT "shares
            // system memory", which is what `unified_memory` below already says.)
            integrated: false,
            compute_units: 0,
            buffer_device_address: false, // CPU interpreter has no device-address concept
            max_shared_memory_bytes: u32::MAX, // scalar interpreter: no shared-memory tiling
            unified_memory: true,
            // The interpreter reads the baked `pos`/`kv_len` from the graph ops, so the decode graph
            // must be rebuilt per token — no record-once replay.
            decode_replay: false,
            combined_gu: false,
            qsa_prepare: false,
            embed_gather: true,
            gpu_sample: true,
            sample_rows: true,
            argmax_rows: true,
            argmax_prob: true,
            // The interpreter implements `Op::GatedRmsNorm` (below) for direct-op parity tests,
            // but leaves the capability false so the runner keeps emitting the split
            // `QkNorm`→`GatedAct` pair here — no GPU barrier to save on a scalar interpreter, and
            // it keeps the CPU oracle's op sequence matching the pre-fusion baseline.
            gated_rmsnorm: false,
            // The interpreter implements the op as a parity oracle below, but has no command
            // submission boundary to save, so production graphs retain two ordinary Linears.
            linear_pair_f32: false,
            // Q8 pairs retain two ordinary Linear operations in the reference graph.
            linear_pair_q8: false,
            // Vulkan-only mixed Q8_0/F32 launch fusion; the CPU keeps the split oracle graph.
            qwen_hc_down_inject: false,
            // The interpreter's WriteKv/Attention honor ring KV caches (row = pos % cap_rows), so
            // the runner may window-size SWA layers' caches here.
            kv_swa_ring: true,
            // `execute`'s write-back loop copies every mutated f32 `Input` back into its bound
            // buffer (`infr_core::exec::writes_back`), so a value the ops advanced survives.
            graph_input_inplace: true,
        }
    }

    fn alloc(&self, bytes: usize, _usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        Ok(Box::new(CpuBuffer::owned_buf(vec![0u8; bytes.max(4)])))
    }

    fn alloc_uninit(&self, bytes: usize, _usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        // Debug: poison with 0xFF (= NaN as f32) so a read-before-write surfaces loudly in the CPU
        // tests/oracle instead of silently working. Release: the Vec is zeroed anyway (no CPU perf
        // win to skip it), so stay safe.
        let fill = if cfg!(debug_assertions) { 0xFFu8 } else { 0u8 };
        Ok(Box::new(CpuBuffer::owned_buf(vec![fill; bytes.max(4)])))
    }

    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> Result<()> {
        let mut d = cpu_buf(dst).owned();
        d[..src.len()].copy_from_slice(src);
        Ok(())
    }

    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> Result<()> {
        let s = cpu_buf(src).read();
        dst.copy_from_slice(&s[..dst.len()]);
        Ok(())
    }

    fn compile(&self, graph: &Graph) -> Result<Box<dyn Plan>> {
        let mut ops = Vec::new();
        for (i, op) in graph.ops.iter().enumerate() {
            if matches!(
                op,
                Op::Relu { .. } | Op::DepthwiseConv1d { .. } | Op::NormalizedLookupInject { .. }
            ) {
                op.validate(graph)?;
                ops.push(i);
            }
        }
        if !ops.is_empty() {
            return Ok(Box::new(DenseCpuPlan {
                graph: graph.clone(),
                ops,
            }));
        }
        Ok(GraphPlan::boxed(graph))
    }

    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
        let g = if let Some(plan) = plan.as_any().downcast_ref::<GraphPlan>() {
            &plan.graph
        } else if let Some(plan) = plan.as_any().downcast_ref::<DenseCpuPlan>() {
            // Reject bindings before provisioning can allocate/index/decode these operands.
            validate_dense_cpu_bindings(&plan.graph, &plan.ops, bindings)?;
            &plan.graph
        } else {
            return Err(Error::backend("cpu backend: incompatible plan"));
        };

        // f32 working store for every Input/Internal/Output handle (weights are read on demand:
        // norms via the small dequant cache, `Op::Linear` weights streamed row-by-row).
        let mut vals: Vec<Vec<f32>> = vec![Vec::new(); g.tensors.len()];
        // KV-cache tensors (the `cache` of `WriteKv`, the `k_cache`/`v_cache` of `Attention`) are
        // accessed straight from their bound buffers — `WriteKv` writes one row, `Attention` reads
        // `kv_len` rows. They're sized for the WHOLE context (`max_ctx`), so loading them into `vals`
        // (and writing them back) each token would cost O(max_ctx) memory traffic per token instead of
        // O(kv_len) — catastrophic at a large `max_new`. Skip the round-trip for them. Which tensors
        // are written in place is graph semantics, computed once by `Graph::in_place_inputs`; the
        // per-kind classification is the shared `infr_core::exec::Provision` (metal's interpreter
        // makes the identical calls).
        for (id, decl, p) in infr_core::exec::provisions(g) {
            let i = id.0 as usize;
            match p {
                Provision::Zero => vals[i] = vec![0f32; decl.desc.numel()],
                Provision::Load => {
                    let buf = bindings.get(id).expect("cpu backend: unbound Input");
                    let bytes = cpu_buf(buf).read();
                    vals[i] = bytes_to_f32(&bytes, decl.desc.dtype);
                }
                // A Weight (lazily dequantized in `weight()`) or an in-place KV Input.
                Provision::Skip => {}
            }
        }

        // Fetch a (cached) dequantized weight.
        let weight = |id: TensorId| -> Arc<Vec<f32>> {
            let buf = bindings.get(id).expect("cpu backend: unbound Weight");
            let key = (cpu_buf(buf).uid, g.desc(id).dtype);
            if let Some(w) = self.weight_cache.lock().unwrap().get(&key) {
                return w.clone();
            }
            let bytes = cpu_buf(buf).read();
            self.cached_weight(key, &bytes)
        };

        // The knobs this interpreter loop consults, read ONCE off the backend's config: the loop
        // below runs them per op (`reference`) or per MoeFfn op (`moe_counts`), so a resolve per
        // iteration would be a cost the env reads never had either (`docs/config-plan.md` R6).
        // The shared predicate (`INFR_PROF_OPS` or `INFR_PROF_OPS`, ANDed with warmup suppression) —
        // this backend used to read `prof.prof_ops` alone, so a bench that suppressed profiling
        // around its untimed warmup still got that forward in the table.
        let prof_ops = infr_core::prof::enabled(&self.cfg.prof);
        let reference = self.cfg.kernels.cpu.reference;
        let moe_counts = self.cfg.debug.moe_counts;
        let moe_counts_dump = self.cfg.debug.moe_counts_dump;
        // Labeled with the shared grammar (`infr_core::prof::op_label`), so a cpu-vs-GPU
        // comparison lines up row for row instead of comparing a bare `Linear` against
        // `Linear m=512 1536x1536 Q4K`.
        let mut op_times: HashMap<String, (u64, f64)> = HashMap::new();
        for op in &g.ops {
            // Make every PAGED weight this op reads resident, and hold it resident for the op's
            // whole body. This is the one fallible point in the interpreter, which is exactly why
            // it is here and not inside `CpuBuffer::read`: that returns a view, not a `Result`, so
            // an I/O failure there could only panic. The guards drop at the end of the iteration.
            // Empty (and free) for a model with no paged weights, which is every model until
            // the host RAM planner selects a paged arena.
            let _pins = self.pin_op_weights(op, bindings)?;
            let __t0 = if prof_ops {
                Some(std::time::Instant::now())
            } else {
                None
            };
            match *op {
                Op::RmsNorm {
                    x,
                    weight: w,
                    dst,
                    rows,
                    dim,
                    eps,
                } => {
                    let (rows, dim) = (rows as usize, dim as usize);
                    let xs = &vals[x.0 as usize];
                    let ws = weight(w);
                    // Rows are independent (no cross-row reduction) — spin-pool over rows, same
                    // per-row math and order as before (bit-identical, just distributed).
                    let mut out = vec![0f32; rows * dim];
                    self.pool().for_chunks_mut(&mut out, dim, 4, &|r, orow| {
                        let xrow = &xs[r * dim..r * dim + dim];
                        let ss: f32 = (0..dim).map(|i| xrow[i] * xrow[i]).sum::<f32>() / dim as f32;
                        let s = 1.0 / (ss + eps).sqrt();
                        for i in 0..dim {
                            orow[i] = xrow[i] * s * ws[i];
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::RmsNormAdd {
                    x,
                    weight: w,
                    dst,
                    rows: _rows,
                    dim,
                    eps,
                } => {
                    let dim = dim as usize;
                    let xs = &vals[x.0 as usize];
                    let ws = weight(w);
                    let mut dst_vals = vals[dst.0 as usize].clone();
                    self.pool()
                        .for_chunks_mut(&mut dst_vals, dim, 4, &|r, drow| {
                            let xrow = &xs[r * dim..r * dim + dim];
                            let ss: f32 =
                                (0..dim).map(|i| xrow[i] * xrow[i]).sum::<f32>() / dim as f32;
                            let s = 1.0 / (ss + eps).sqrt();
                            for i in 0..dim {
                                drow[i] += xrow[i] * s * ws[i];
                            }
                        });
                    vals[dst.0 as usize] = dst_vals;
                }
                Op::LayerNorm {
                    x,
                    weight: w,
                    bias,
                    dst,
                    rows,
                    dim,
                    eps,
                } => {
                    let (rows, dim) = (rows as usize, dim as usize);
                    let xs = &vals[x.0 as usize];
                    let ws = weight(w);
                    let bs = weight(bias);
                    // Mean-centred norm (ggml_norm): biased variance, eps inside the sqrt, then
                    // `* weight + bias`. Rows are independent — spin-pool over rows like RmsNorm.
                    let mut out = vec![0f32; rows * dim];
                    self.pool().for_chunks_mut(&mut out, dim, 4, &|r, orow| {
                        let xrow = &xs[r * dim..r * dim + dim];
                        let mean = xrow.iter().sum::<f32>() / dim as f32;
                        let var =
                            xrow.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / dim as f32;
                        let s = 1.0 / (var + eps).sqrt();
                        for i in 0..dim {
                            orow[i] = (xrow[i] - mean) * s * ws[i] + bs[i];
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::Softmax {
                    x,
                    dst,
                    rows,
                    dim,
                    scale,
                    scale_buf,
                } => {
                    let (rows, dim) = (rows as usize, dim as usize);
                    // Perf (DiffusionGemma denoise, Vulkan) — see `Op::Softmax::scale_buf`'s doc.
                    // CPU never builds a graph with this set (the CPU denoise path keeps its host
                    // self-conditioning), but implements it generically rather than panicking.
                    let scale = match scale_buf {
                        Some(sb) => vals[sb.0 as usize][0],
                        None => scale,
                    };
                    let xs = &vals[x.0 as usize];
                    let mut out = vec![0f32; rows * dim];
                    self.pool().for_chunks_mut(&mut out, dim, 1, &|r, o| {
                        let row = &xs[r * dim..r * dim + dim];
                        let mx = row.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v * scale));
                        let mut denom = 0f32;
                        for (dst_v, &v) in o.iter_mut().zip(row) {
                            let e = (v * scale - mx).exp();
                            *dst_v = e;
                            denom += e;
                        }
                        let inv = 1.0 / denom;
                        for dst_v in o.iter_mut() {
                            *dst_v *= inv;
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::QkNorm {
                    x,
                    weight: w,
                    dst,
                    rows,
                    n_head,
                    head_dim,
                    eps,
                    ..
                } => {
                    let (rows, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
                    let xs = &vals[x.0 as usize];
                    // `None` = V4's weightless Q norm (bare `ggml_rms_norm` per head): the scale is
                    // the only factor. The reduction is identical either way.
                    let ws = w.map(&weight);
                    let mut out = vec![0f32; rows * nh * hd];
                    for r in 0..rows {
                        for h in 0..nh {
                            let b = (r * nh + h) * hd;
                            let ss: f32 =
                                (0..hd).map(|i| xs[b + i] * xs[b + i]).sum::<f32>() / hd as f32;
                            let s = 1.0 / (ss + eps).sqrt();
                            match &ws {
                                Some(ws) => {
                                    for i in 0..hd {
                                        out[b + i] = xs[b + i] * s * ws[i];
                                    }
                                }
                                None => {
                                    for i in 0..hd {
                                        out[b + i] = xs[b + i] * s;
                                    }
                                }
                            }
                        }
                    }
                    vals[dst.0 as usize] = out;
                }
                // Fused per-head RMSNorm + gate multiply. Reduction
                // structure is IDENTICAL to the `QkNorm` arm above (bit-stable normalization); the
                // gate multiply is the extra elementwise `GatedAct` step that would otherwise run
                // as a second op.
                Op::GatedRmsNorm {
                    x,
                    weight: w,
                    gate,
                    dst,
                    rows,
                    n_head,
                    head_dim,
                    eps,
                    act,
                } => {
                    let (rows, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
                    let xs = &vals[x.0 as usize];
                    let zs = &vals[gate.0 as usize];
                    let ws = weight(w);
                    let mut out = vec![0f32; rows * nh * hd];
                    for r in 0..rows {
                        for h in 0..nh {
                            let b = (r * nh + h) * hd;
                            let ss: f32 =
                                (0..hd).map(|i| xs[b + i] * xs[b + i]).sum::<f32>() / hd as f32;
                            let s = 1.0 / (ss + eps).sqrt();
                            for i in 0..hd {
                                let normed = xs[b + i] * s * ws[i];
                                let zv = zs[b + i];
                                let gate = match act {
                                    Activation::Silu => zv / (1.0 + (-zv).exp()),
                                    Activation::Sigmoid => 1.0 / (1.0 + (-zv).exp()),
                                    Activation::Gelu => {
                                        0.5 * zv
                                            * (1.0
                                                + (0.797_884_6 * (zv + 0.044715 * zv * zv * zv))
                                                    .tanh())
                                    }
                                };
                                out[b + i] = normed * gate;
                            }
                        }
                    }
                    vals[dst.0 as usize] = out;
                }
                Op::LinearPair {
                    x,
                    weight_a,
                    weight_b,
                    dst_a,
                    dst_b,
                    m,
                    in_f,
                    out_f,
                } => {
                    let (m, in_f, out_f) = (m as usize, in_f as usize, out_f as usize);
                    assert_eq!(g.desc(weight_a).dtype, DType::F32);
                    assert_eq!(g.desc(weight_b).dtype, DType::F32);
                    let xs = &vals[x.0 as usize];
                    let buf_a = bindings
                        .get(weight_a)
                        .expect("cpu backend: unbound LinearPair weight_a");
                    let buf_b = bindings
                        .get(weight_b)
                        .expect("cpu backend: unbound LinearPair weight_b");
                    let bytes_a = cpu_buf(buf_a).read();
                    let bytes_b = cpu_buf(buf_b).read();
                    let wa: &[f32] = bytemuck::cast_slice(&bytes_a);
                    let wb: &[f32] = bytemuck::cast_slice(&bytes_b);
                    let mut out_a = vec![0f32; m * out_f];
                    let mut out_b = vec![0f32; m * out_f];
                    for r in 0..m {
                        let xr = &xs[r * in_f..(r + 1) * in_f];
                        for o in 0..out_f {
                            out_a[r * out_f + o] = dot(&wa[o * in_f..(o + 1) * in_f], xr);
                            out_b[r * out_f + o] = dot(&wb[o * in_f..(o + 1) * in_f], xr);
                        }
                    }
                    vals[dst_a.0 as usize] = out_a;
                    vals[dst_b.0 as usize] = out_b;
                }
                Op::Linear {
                    x,
                    weight: w,
                    dst,
                    m,
                    in_f,
                    out_f,
                    w_off,
                } => {
                    let (m, in_f, out_f) = (m as usize, in_f as usize, out_f as usize);
                    let xs = &vals[x.0 as usize];
                    // Stream the (row-major [out_f, in_f]) weight one row at a time straight from the
                    // mmap, dequantizing inside the dot — no full f32 materialization. GGUF rows are
                    // block-aligned, so each row is an equal `bytes/out_f` slice. Output rows are
                    // independent → fan out over the 32 cores with rayon.
                    let buf = bindings.get(w).expect("cpu backend: unbound Weight");
                    let bytes = cpu_buf(buf).read();
                    let dt = g.desc(w).dtype;
                    // `w_off` (elements, row-aligned) selects a projection's rows inside a
                    // CONCATENATED weight (fused QKV): total rows = declared numel / in_f.
                    let total_rows = g.desc(w).numel() / in_f;
                    let bpr = bytes.len() / total_rows; // bytes per weight row
                    let row0 = w_off as usize / in_f;
                    let wbytes: &[u8] = &bytes[row0 * bpr..(row0 + out_f) * bpr];
                    let mut out = vec![0f32; m * out_f];
                    #[cfg(feature = "f32-gemm")]
                    if self.dense_f32_gemm && !reference && dt == DType::F32 {
                        let weights: &[f32] = bytemuck::cast_slice(wbytes);
                        self.compute_dense_f32(xs, weights, m, in_f, out_f, &mut out);
                        vals[dst.0 as usize] = out;
                        continue;
                    }
                    // REFERENCE mode (see `CpuBackend::reference`): decode the weight row to f32 and
                    // take a plain f32 dot, so the ONLY error is the weight's own quantization —
                    // the int8-activation kernels below carry ~4e-3 relative error, which flips
                    // greedy tokens at Q2_K. The float dtypes already take an exact dot, so they
                    // stay on their (identical, faster) production arms.
                    if reference && !matches!(dt, DType::F32 | DType::F16 | DType::Bf16) {
                        let mut out_t = vec![0f32; out_f * m];
                        self.pool().for_chunks_mut(&mut out_t, m, 8, &|o, chunk| {
                            let row = &wbytes[o * bpr..o * bpr + bpr];
                            let wf = bytes_to_f32(row, dt);
                            for r in 0..m {
                                chunk[r] = dot(&wf, &xs[r * in_f..r * in_f + in_f]);
                            }
                        });
                        self.pool().for_chunks_mut(&mut out, out_f, 1, &|r, orow| {
                            for (o, dst) in orow.iter_mut().enumerate() {
                                *dst = out_t[o * m + r];
                            }
                        });
                        vals[dst.0 as usize] = out;
                        continue;
                    }
                    // One token (decode) is the hot path. Dispatch on the weight dtype to the fastest
                    // per-row kernel: integer Q8×Q4_K/Q6_K dots (quantize the activation once), direct
                    // f16/bf16/f32 dots, else fall back to dequant-to-f32 + dot. All fan out over rows.
                    if m == 1 {
                        let xrow = &xs[..in_f];
                        // Q8_0 is a NATIVE 32-block weight, so its `in_f` can be a multiple of 32
                        // but not 256 (e.g. gemma3-1b's 1152-dim projections). The 256-superblock
                        // Q8 activation path silently drops the sub-256 tail, so route those to the
                        // native 32-block Q8x32 kernel instead. Every other quant routed through Q8
                        // has a 256-element weight block, so its `in_f` is always 256-aligned.
                        let q8_0_blk32 = dt == DType::Q8_0 && !in_f.is_multiple_of(256);
                        let q8 = (matches!(
                            dt,
                            DType::Q4K
                                | DType::Q6K
                                | DType::Q8_0
                                | DType::Q5K
                                | DType::Iq4Xs
                                | DType::Iq2S
                                | DType::Iq2Xs
                                | DType::Iq2Xxs
                                | DType::Iq1S
                                | DType::Iq1M
                                | DType::Iq3S
                                | DType::Iq3Xxs
                                | DType::Q2K
                                | DType::Q3K
                                | DType::Tq2_0
                                | DType::Tq1_0
                        ) && !q8_0_blk32)
                            .then(|| quantize_q8(xrow));
                        // Q4_0/Q4_1/IQ4_NL (and sub-256 Q8_0) use the native-32-block int8
                        // activation (Q8x32), not the 256-superblock Q8; quantize the single
                        // activation row once.
                        let q8_32: Option<[Q8x32; 1]> = (matches!(
                            dt,
                            DType::Q4_0
                                | DType::Q4_1
                                | DType::Q5_1
                                | DType::Iq4Nl
                                | DType::Mxfp4
                                | DType::Nvfp4
                                | DType::Q2_0
                        ) || q8_0_blk32)
                            .then(|| [quantize_q8_32(xrow)]);
                        // Spin-pool, 16 output rows per claimed task (decode's per-row dot is
                        // ~µs-scale; per-row claims would be all cursor contention).
                        self.pool().for_chunks_mut(&mut out, 1, 16, &|o, dst_o| {
                            let row = &wbytes[o * bpr..o * bpr + bpr];
                            dst_o[0] = match dt {
                                DType::Q4K => vec_dot_q4k(row, q8.as_ref().unwrap(), in_f),
                                DType::Q6K => vec_dot_q6k(row, q8.as_ref().unwrap(), in_f),
                                DType::Q8_0 => {
                                    if q8_0_blk32 {
                                        vec_dot_q8_0_32_batch(
                                            row,
                                            q8_32.as_ref().unwrap(),
                                            in_f,
                                            dst_o,
                                        );
                                        return;
                                    }
                                    vec_dot_q8_0(row, q8.as_ref().unwrap(), in_f)
                                }
                                DType::Q5K => vec_dot_q5k(row, q8.as_ref().unwrap(), in_f),
                                DType::Q2K => vec_dot_q2k(row, q8.as_ref().unwrap(), in_f),
                                DType::Q3K => vec_dot_q3k(row, q8.as_ref().unwrap(), in_f),
                                DType::Iq4Xs => vec_dot_iq4xs(row, q8.as_ref().unwrap(), in_f),
                                DType::Iq2S => vec_dot_iq2s(row, q8.as_ref().unwrap(), in_f),
                                DType::Iq2Xs => vec_dot_iq2xs(row, q8.as_ref().unwrap(), in_f),
                                DType::Iq2Xxs => vec_dot_iq2xxs(row, q8.as_ref().unwrap(), in_f),
                                DType::Iq1S => vec_dot_iq1s(row, q8.as_ref().unwrap(), in_f),
                                DType::Iq1M => vec_dot_iq1m(row, q8.as_ref().unwrap(), in_f),
                                DType::Iq3S => vec_dot_iq3s(row, q8.as_ref().unwrap(), in_f),
                                DType::Iq3Xxs => vec_dot_iq3xxs(row, q8.as_ref().unwrap(), in_f),
                                DType::Tq2_0 => vec_dot_tq2_0(row, q8.as_ref().unwrap(), in_f),
                                DType::Tq1_0 => vec_dot_tq1_0(row, q8.as_ref().unwrap(), in_f),
                                DType::Q4_0 => {
                                    vec_dot_q4_0_32_batch(
                                        row,
                                        q8_32.as_ref().unwrap(),
                                        in_f,
                                        dst_o,
                                    );
                                    return;
                                }
                                DType::Q4_1 => {
                                    vec_dot_q4_1_32_batch(
                                        row,
                                        q8_32.as_ref().unwrap(),
                                        in_f,
                                        dst_o,
                                    );
                                    return;
                                }
                                DType::Q5_1 => {
                                    vec_dot_q5_1_32_batch(
                                        row,
                                        q8_32.as_ref().unwrap(),
                                        in_f,
                                        dst_o,
                                    );
                                    return;
                                }
                                DType::Iq4Nl => {
                                    vec_dot_iq4nl_32_batch(
                                        row,
                                        q8_32.as_ref().unwrap(),
                                        in_f,
                                        dst_o,
                                    );
                                    return;
                                }
                                DType::Mxfp4 => {
                                    vec_dot_mxfp4_32_batch(
                                        row,
                                        q8_32.as_ref().unwrap(),
                                        in_f,
                                        dst_o,
                                    );
                                    return;
                                }
                                DType::Q2_0 => {
                                    vec_dot_q2_0_batch(row, q8_32.as_ref().unwrap(), in_f, dst_o);
                                    return;
                                }
                                DType::Nvfp4 => {
                                    vec_dot_nvfp4_batch(row, q8_32.as_ref().unwrap(), in_f, dst_o);
                                    return;
                                }
                                DType::F32 => dot(bytemuck::cast_slice(row), xrow),
                                DType::F16 => dot_f16(row, xrow),
                                DType::Bf16 => dot_bf16(row, xrow),
                                _ => dot(&bytes_to_f32(row, dt), xrow),
                            };
                        });
                    } else {
                        // PREFILL (m > 1): parallelize over output rows (one weight row per task).
                        // For quant types, use the batched dot kernels: the weight row is decoded
                        // ONCE per output row (inside the batch fn), then the integer dot is
                        // repeated across all m token activations — amortising the expensive
                        // nibble/bit unpacking that the single-token path was redoing m times.
                        //
                        // Layout: out[r * out_f + o].  We accumulate into a transposed buffer
                        // out_t[o * m + r] (contiguous in o-major order) so each parallel chunk
                        // owns a contiguous slice of m floats, then scatter into out at the end.
                        // Parallel: at m=256 canvas rows this collect was ~0.7 ms of SERIAL work
                        // per Linear (31 threads idle) — rows are independent, order preserved by
                        // the indexed collect, bit-identical.
                        // Q8_0 is a native 32-block weight: a sub-256 `in_f` (e.g. gemma3-1b's
                        // 1152-dim projections) must take the 32-block Q8x32 path below, not the
                        // 256-superblock Q8 batch kernel (which drops the sub-256 tail). Skip
                        // building the wasteful 256-block activation in that case.
                        let q8_0_blk32 = dt == DType::Q8_0 && !in_f.is_multiple_of(256);
                        let q8s: Vec<Q8> = if !q8_0_blk32
                            && matches!(
                                dt,
                                DType::Q4K
                                    | DType::Q6K
                                    | DType::Q8_0
                                    | DType::Q5K
                                    | DType::Iq4Xs
                                    | DType::Iq2S
                                    | DType::Iq2Xs
                                    | DType::Iq2Xxs
                                    | DType::Iq1S
                                    | DType::Iq1M
                                    | DType::Iq3S
                                    | DType::Iq3Xxs
                                    | DType::Q2K
                                    | DType::Q3K
                                    | DType::Tq2_0
                                    | DType::Tq1_0
                            ) {
                            self.pool()
                                .collect(m, &|r| quantize_q8(&xs[r * in_f..r * in_f + in_f]))
                        } else {
                            Vec::new()
                        };
                        let mut out_t = vec![0f32; out_f * m];
                        // For Q4_K, use 8-row tiling: each rayon task handles 8 consecutive
                        // output rows and loads the Q8 activation zmm ONCE per (block, nibble-pair),
                        // reusing it across all 8 weight rows. This is 4× less activation traffic
                        // than the 2-row path and 8× less than the single-row path. Remainder rows
                        // (out_f % 8) fall through to the 2-row tile then the 1-row batch.
                        if dt == DType::Q4K && out_f >= 8 {
                            let groups8 = out_f / 8;
                            let rem = out_f % 8;
                            let (g8_t, rest_t) = out_t.split_at_mut(groups8 * 8 * m);
                            // 8-row groups across the spin-pool.
                            self.pool().for_chunks_mut(g8_t, 8 * m, 1, &|g, dc| {
                                let o = g * 8;
                                let (r0, rest) = dc.split_at_mut(m);
                                let (r1, rest) = rest.split_at_mut(m);
                                let (r2, rest) = rest.split_at_mut(m);
                                let (r3, rest) = rest.split_at_mut(m);
                                let (r4, rest) = rest.split_at_mut(m);
                                let (r5, rest) = rest.split_at_mut(m);
                                let (r6, r7) = rest.split_at_mut(m);
                                vec_dot_q4k_batch8(
                                    [
                                        &wbytes[o * bpr..o * bpr + bpr],
                                        &wbytes[(o + 1) * bpr..(o + 1) * bpr + bpr],
                                        &wbytes[(o + 2) * bpr..(o + 2) * bpr + bpr],
                                        &wbytes[(o + 3) * bpr..(o + 3) * bpr + bpr],
                                        &wbytes[(o + 4) * bpr..(o + 4) * bpr + bpr],
                                        &wbytes[(o + 5) * bpr..(o + 5) * bpr + bpr],
                                        &wbytes[(o + 6) * bpr..(o + 6) * bpr + bpr],
                                        &wbytes[(o + 7) * bpr..(o + 7) * bpr + bpr],
                                    ],
                                    &q8s,
                                    in_f,
                                    [r0, r1, r2, r3, r4, r5, r6, r7],
                                );
                            });
                            // Remainder: up to 7 rows → 2-row pairs, then at most 1 odd tail.
                            let pairs_rem = rem / 2;
                            let (g2_t, odd_t) = rest_t.split_at_mut(pairs_rem * 2 * m);
                            if pairs_rem > 0 {
                                self.pool().for_chunks_mut(g2_t, 2 * m, 1, &|pair, dc| {
                                    let o = groups8 * 8 + pair * 2;
                                    let (chunk_a, chunk_b) = dc.split_at_mut(m);
                                    let row_a = &wbytes[o * bpr..o * bpr + bpr];
                                    let row_b = &wbytes[(o + 1) * bpr..(o + 1) * bpr + bpr];
                                    vec_dot_q4k_batch2(row_a, row_b, &q8s, in_f, chunk_a, chunk_b);
                                });
                            }
                            if rem % 2 != 0 {
                                let o = out_f - 1;
                                let row = &wbytes[o * bpr..o * bpr + bpr];
                                vec_dot_q4k_batch(row, &q8s, in_f, odd_t);
                            }
                        } else if dt == DType::Q4K && out_f >= 2 {
                            // Small out_f < 8: fall back to 2-row tile.
                            let pairs = out_f / 2;
                            let (even_t, odd_t) = out_t.split_at_mut(pairs * 2 * m);
                            self.pool().for_chunks_mut(even_t, 2 * m, 1, &|pair, dc| {
                                let o = pair * 2;
                                let (chunk_a, chunk_b) = dc.split_at_mut(m);
                                let row_a = &wbytes[o * bpr..o * bpr + bpr];
                                let row_b = &wbytes[(o + 1) * bpr..(o + 1) * bpr + bpr];
                                vec_dot_q4k_batch2(row_a, row_b, &q8s, in_f, chunk_a, chunk_b);
                            });
                            if out_f % 2 != 0 {
                                let o = out_f - 1;
                                let row = &wbytes[o * bpr..o * bpr + bpr];
                                vec_dot_q4k_batch(row, &q8s, in_f, odd_t);
                            }
                        } else if dt == DType::Q6K && out_f >= 8 && in_f.is_multiple_of(256) && {
                            // `is_x86_feature_detected!` fails to COMPILE on aarch64 even behind
                            // a runtime `cfg!` — it needs a real #[cfg] block (macOS CI trap).
                            #[cfg(target_arch = "x86_64")]
                            {
                                is_x86_feature_detected!("avx512bw")
                                    && is_x86_feature_detected!("avx512vnni")
                            }
                            #[cfg(not(target_arch = "x86_64"))]
                            {
                                false
                            }
                        } {
                            // Q6_K on the interleaved-x8 pack (the tied Q6_K lm_head is a 189
                            // GMAC GEMM every DG denoise step): 8 weight rows per activation
                            // pass instead of 1 — same activation-reuse trick Q4_K got.
                            #[cfg(target_arch = "x86_64")]
                            {
                                // Key the pack by the weight buffer's uid + this projection's byte
                                // range inside it (`w_off` selects a slice of a fused weight), not
                                // by `wbytes`' address — see `repack::PackKey`.
                                let pack = self.q6k_pack_for(
                                    (cpu_buf(buf).uid, row0 * bpr, wbytes.len()),
                                    wbytes,
                                    in_f,
                                    out_f,
                                );
                                let groups8 = out_f / 8;
                                let rem = out_f % 8;
                                let (g8_t, rest_t) = out_t.split_at_mut(groups8 * 8 * m);
                                self.pool().for_chunks_mut(g8_t, 8 * m, 1, &|g, dc| {
                                    // SAFETY: VNNI dispatch checked in the branch condition.
                                    unsafe { q6k_gemm_group(&pack.groups[g], pack.nb, &q8s, dc) };
                                });
                                if rem > 0 {
                                    self.pool().for_chunks_mut(rest_t, m, 1, &|i, chunk| {
                                        let o = groups8 * 8 + i;
                                        let row = &wbytes[o * bpr..o * bpr + bpr];
                                        vec_dot_q6k_batch(row, &q8s, in_f, chunk);
                                    });
                                }
                            }
                        } else if q8_0_blk32 {
                            // Q8_0 weight with a sub-256 `in_f` (multiple of 32 but not 256): the
                            // 256-superblock Q8 batch kernel would truncate the tail, so use the
                            // native 32-block Q8x32-activation batch kernel instead. `in_f % 32 == 0`
                            // always holds for a Q8_0 (32-block) weight.
                            let q8s32: Vec<Q8x32> = self
                                .pool()
                                .collect(m, &|r| quantize_q8_32(&xs[r * in_f..r * in_f + in_f]));
                            self.pool().for_chunks_mut(&mut out_t, m, 8, &|o, chunk| {
                                let row = &wbytes[o * bpr..o * bpr + bpr];
                                vec_dot_q8_0_32_batch(row, &q8s32, in_f, chunk);
                            });
                        } else if dt == DType::Q5_0 && in_f.is_multiple_of(32) {
                            // Dense-layer Q5_0 (DG stores 16 of its 30 dense ffn_down weights as
                            // Q5_0): reuse the MoE path's Q8x32-activation batch kernel. This
                            // dtype previously fell through to the dequant+f32-dot fallback below
                            // (~11% of every DG denoise step in the samply profile) — the switch
                            // puts it on the same int8-quantized-activation regime every other
                            // quantized dtype in this dispatch already uses.
                            let q8s32: Vec<Q8x32> = self
                                .pool()
                                .collect(m, &|r| quantize_q8_32(&xs[r * in_f..r * in_f + in_f]));
                            self.pool().for_chunks_mut(&mut out_t, m, 8, &|o, chunk| {
                                let row = &wbytes[o * bpr..o * bpr + bpr];
                                vec_dot_q5_0_32_batch(row, &q8s32, in_f, chunk);
                            });
                        } else if dt == DType::Q5_1 && in_f.is_multiple_of(32) {
                            // Q5_1 (affine sibling of Q5_0: `y = d·q5 + m`, 5-bit code + f16 `m`
                            // min, block stride 24): previously fell through to the dequant+f32
                            // fallback below. Reuse the Q8x32-activation batch kernel with the
                            // affine per-block form.
                            let q8s32: Vec<Q8x32> = self
                                .pool()
                                .collect(m, &|r| quantize_q8_32(&xs[r * in_f..r * in_f + in_f]));
                            self.pool().for_chunks_mut(&mut out_t, m, 8, &|o, chunk| {
                                let row = &wbytes[o * bpr..o * bpr + bpr];
                                vec_dot_q5_1_32_batch(row, &q8s32, in_f, chunk);
                            });
                        } else if dt == DType::Q4_0 && in_f.is_multiple_of(32) {
                            // Q4_0 (same 32-block int8-activation regime as Q5_0, minus the 5th
                            // bit and with offset 8): previously fell through to the dequant+f32
                            // fallback below. Reuse the Q8x32-activation batch kernel.
                            let q8s32: Vec<Q8x32> = self
                                .pool()
                                .collect(m, &|r| quantize_q8_32(&xs[r * in_f..r * in_f + in_f]));
                            self.pool().for_chunks_mut(&mut out_t, m, 8, &|o, chunk| {
                                let row = &wbytes[o * bpr..o * bpr + bpr];
                                vec_dot_q4_0_32_batch(row, &q8s32, in_f, chunk);
                            });
                        } else if dt == DType::Q4_1 && in_f.is_multiple_of(32) {
                            // Q4_1 (affine sibling of Q4_0: `y = d·q4 + m`, block stride 20):
                            // previously fell through to the dequant+f32 fallback below. Reuse the
                            // Q8x32-activation batch kernel with the affine per-block form.
                            let q8s32: Vec<Q8x32> = self
                                .pool()
                                .collect(m, &|r| quantize_q8_32(&xs[r * in_f..r * in_f + in_f]));
                            self.pool().for_chunks_mut(&mut out_t, m, 8, &|o, chunk| {
                                let row = &wbytes[o * bpr..o * bpr + bpr];
                                vec_dot_q4_1_32_batch(row, &q8s32, in_f, chunk);
                            });
                        } else if dt == DType::Iq4Nl && in_f.is_multiple_of(32) {
                            // IQ4_NL (flat 32-block codebook cousin of IQ4_XS: ONE f16 `d` per
                            // 32-weight block, signed KVALUES codebook, no super-block scales):
                            // previously fell through to the dequant+f32 fallback below. Reuse the
                            // Q8x32-activation batch kernel with the codebook signed-dot.
                            let q8s32: Vec<Q8x32> = self
                                .pool()
                                .collect(m, &|r| quantize_q8_32(&xs[r * in_f..r * in_f + in_f]));
                            self.pool().for_chunks_mut(&mut out_t, m, 8, &|o, chunk| {
                                let row = &wbytes[o * bpr..o * bpr + bpr];
                                vec_dot_iq4nl_32_batch(row, &q8s32, in_f, chunk);
                            });
                        } else if dt == DType::Mxfp4 && in_f.is_multiple_of(32) {
                            // MXFP4 (flat 32-block codebook, structurally identical to IQ4_NL but
                            // with a 1-byte E8M0 exponent scale `d = 2^(e−128)` per block and the
                            // KVALUES_MXFP4 codebook): previously fell through to the dequant+f32
                            // fallback below. Reuse the Q8x32-activation batch kernel.
                            let q8s32: Vec<Q8x32> = self
                                .pool()
                                .collect(m, &|r| quantize_q8_32(&xs[r * in_f..r * in_f + in_f]));
                            self.pool().for_chunks_mut(&mut out_t, m, 8, &|o, chunk| {
                                let row = &wbytes[o * bpr..o * bpr + bpr];
                                vec_dot_mxfp4_32_batch(row, &q8s32, in_f, chunk);
                            });
                        } else if dt == DType::Q2_0 && in_f.is_multiple_of(64) {
                            // Q2_0 ("Bonsai ternary", 2-bit linear-offset quant on a 64-weight
                            // block): previously fell through to the dequant+f32 fallback below.
                            // Reuse the Q8x32-activation batch kernel — each 64-weight block maps to
                            // two consecutive 32-element activation sub-blocks. Guarded on
                            // `is_multiple_of(64)` (the block size) so the sub-block count is even.
                            let q8s32: Vec<Q8x32> = self
                                .pool()
                                .collect(m, &|r| quantize_q8_32(&xs[r * in_f..r * in_f + in_f]));
                            self.pool().for_chunks_mut(&mut out_t, m, 8, &|o, chunk| {
                                let row = &wbytes[o * bpr..o * bpr + bpr];
                                vec_dot_q2_0_batch(row, &q8s32, in_f, chunk);
                            });
                        } else if dt == DType::Nvfp4 && in_f.is_multiple_of(64) {
                            // NVFP4 (E2M1 codebook + four per-16-element UE4M3 sub-block scales on a
                            // 64-weight block): previously fell through to the dequant+f32 fallback
                            // below. Reuse the Q8x32-activation batch kernel — each 64-weight block
                            // maps to two consecutive 32-element activation sub-blocks, and each of
                            // those spans two NVFP4 sub-blocks with distinct weight scales. Guarded on
                            // `is_multiple_of(64)` (the block size) so the sub-block count is even.
                            let q8s32: Vec<Q8x32> = self
                                .pool()
                                .collect(m, &|r| quantize_q8_32(&xs[r * in_f..r * in_f + in_f]));
                            self.pool().for_chunks_mut(&mut out_t, m, 8, &|o, chunk| {
                                let row = &wbytes[o * bpr..o * bpr + bpr];
                                vec_dot_nvfp4_batch(row, &q8s32, in_f, chunk);
                            });
                        } else {
                            // Grain 8: at lm_head shape this loop is 262k one-row chunks; per-row
                            // cursor claims (or rayon's per-item splitting) are real overhead.
                            self.pool().for_chunks_mut(&mut out_t, m, 8, &|o, chunk| {
                                let row = &wbytes[o * bpr..o * bpr + bpr];
                                match dt {
                                    DType::Q4K => vec_dot_q4k_batch(row, &q8s, in_f, chunk),
                                    DType::Q6K => vec_dot_q6k_batch(row, &q8s, in_f, chunk),
                                    DType::Q8_0 => vec_dot_q8_0_batch(row, &q8s, in_f, chunk),
                                    DType::Q5K => vec_dot_q5k_batch(row, &q8s, in_f, chunk),
                                    DType::Q2K => vec_dot_q2k_batch(row, &q8s, in_f, chunk),
                                    DType::Q3K => vec_dot_q3k_batch(row, &q8s, in_f, chunk),
                                    DType::Iq4Xs => vec_dot_iq4xs_batch(row, &q8s, in_f, chunk),
                                    DType::Iq2S => vec_dot_iq2s_batch(row, &q8s, in_f, chunk),
                                    DType::Iq2Xs => vec_dot_iq2xs_batch(row, &q8s, in_f, chunk),
                                    DType::Iq2Xxs => vec_dot_iq2xxs_batch(row, &q8s, in_f, chunk),
                                    DType::Iq1S => vec_dot_iq1s_batch(row, &q8s, in_f, chunk),
                                    DType::Iq1M => vec_dot_iq1m_batch(row, &q8s, in_f, chunk),
                                    DType::Iq3S => vec_dot_iq3s_batch(row, &q8s, in_f, chunk),
                                    DType::Iq3Xxs => vec_dot_iq3xxs_batch(row, &q8s, in_f, chunk),
                                    DType::Tq2_0 => vec_dot_tq2_0_batch(row, &q8s, in_f, chunk),
                                    DType::Tq1_0 => vec_dot_tq1_0_batch(row, &q8s, in_f, chunk),
                                    DType::F32 => {
                                        let w32: &[f32] = bytemuck::cast_slice(row);
                                        dot_f32_batch(w32, xs, in_f, chunk);
                                    }
                                    DType::F16 => {
                                        for r in 0..m {
                                            chunk[r] = dot_f16(row, &xs[r * in_f..r * in_f + in_f]);
                                        }
                                    }
                                    DType::Bf16 => {
                                        for r in 0..m {
                                            chunk[r] =
                                                dot_bf16(row, &xs[r * in_f..r * in_f + in_f]);
                                        }
                                    }
                                    _ => {
                                        // Dequant the weight row ONCE, reuse across all m tokens.
                                        let wf = bytes_to_f32(row, dt);
                                        for r in 0..m {
                                            chunk[r] = dot(&wf, &xs[r * in_f..r * in_f + in_f]);
                                        }
                                    }
                                }
                            });
                        }
                        // Transpose out_t[o * m + r] → out[r * out_f + o], parallel over the m output
                        // rows (each gathers its out_f values from the o-major temp). The serial
                        // version was ~20% of the matvec at large out_f × m.
                        self.pool().for_chunks_mut(&mut out, out_f, 1, &|r, orow| {
                            for (o, dst) in orow.iter_mut().enumerate() {
                                *dst = out_t[o * m + r];
                            }
                        });
                    }
                    vals[dst.0 as usize] = out;
                }
                Op::Rope {
                    x,
                    positions,
                    dst,
                    rows,
                    n_head,
                    head_dim,
                    rope_dim,
                    theta,
                    freq_factors,
                    neox,
                    backward,
                    ..
                } => {
                    let (rows, nh, hd, rd) = (
                        rows as usize,
                        n_head as usize,
                        head_dim as usize,
                        rope_dim as usize,
                    );
                    // Borrow the inputs (no clone) — `out` is the single owned copy we mutate and
                    // then move into `vals[dst]`; the borrows end before that write (NLL). If
                    // dst == x this still holds: `out` is an independent Vec.
                    let xs = &vals[x.0 as usize];
                    let pos = &vals[positions.0 as usize];
                    let ff = freq_factors.map(|f| &vals[f.0 as usize]);
                    let mut out = xs.clone(); // dims beyond rope_dim pass through unchanged
                                              // Pair p's two elements: INTERLEAVED (2p, 2p+1) for llama.cpp's ROPE_TYPE_NORM
                                              // (the llama family, DeepSeek's q_pe/k_pe), SPLIT-HALF (p, p + rope_dim/2) for
                                              // NEOX (deepseek32's lightning indexer). Angles and pass-through tail are the
                                              // same either way — see `Op::Rope::neox`, and QkNormRope for the same pairing
                                              // applied unconditionally.
                    let hf = rd / 2;
                    for r in 0..rows {
                        let p0 = pos[r];
                        for h in 0..nh {
                            let b = (r * nh + h) * hd;
                            for p in 0..hf {
                                let (i0, i1) = if neox {
                                    (p, p + hf)
                                } else {
                                    (2 * p, 2 * p + 1)
                                };
                                let mut ang = p0 * theta.powf(-2.0 * p as f32 / rd as f32);
                                if let Some(ff) = &ff {
                                    ang /= ff[p];
                                }
                                // `ggml_rope_ext_back` is this rotation with `sin` negated and
                                // `cos` untouched (`sin_sign` in ggml_compute_forward_rope_flt) —
                                // the transpose, which is the inverse because nothing scales the
                                // magnitude here. See `Op::Rope::backward`.
                                let sin_sign = if backward { -1.0 } else { 1.0 };
                                let (s, c) = (ang.sin() * sin_sign, ang.cos());
                                let a = xs[b + i0];
                                let bb = xs[b + i1];
                                out[b + i0] = a * c - bb * s;
                                out[b + i1] = a * s + bb * c;
                            }
                        }
                    }
                    vals[dst.0 as usize] = out;
                }
                Op::Rope2D {
                    q,
                    k,
                    pos_hw,
                    dst_q,
                    dst_k,
                    n_head,
                    head_dim,
                    theta,
                    sections,
                } => {
                    let (nh, hd) = (n_head as usize, head_dim as usize);
                    let n_pairs = hd / 2;
                    let qs = &vals[q.0 as usize];
                    let ks = &vals[k.0 as usize];
                    let pos = &vals[pos_hw.0 as usize];
                    let rows = pos.len() / 2;
                    let mut out_q = qs.clone();
                    let mut out_k = ks.clone();
                    let mut starts = [0usize; 4];
                    let mut total = 0usize;
                    for i in 0..4 {
                        starts[i] = total;
                        total += sections[i] as usize;
                    }
                    assert!(n_pairs > 0 && total >= n_pairs);
                    let theta_scale = theta.powf(-2.0 / n_pairs as f32);
                    for r in 0..rows {
                        let positions = [pos[r * 2], pos[r * 2 + 1]];
                        for h in 0..nh {
                            let base = (r * nh + h) * hd;
                            for pair in 0..n_pairs {
                                let section = (0..4)
                                    .find(|&i| pair < starts[i] + sections[i] as usize)
                                    .expect("Rope2D sections cover every pair");
                                let local_pair = pair - starts[section];
                                let angle =
                                    positions[section % 2] * theta_scale.powi(local_pair as i32);
                                let (sin, cos) = angle.sin_cos();
                                let (i0, i1) = (base + pair, base + pair + n_pairs);
                                let (qa, qb) = (qs[i0], qs[i1]);
                                out_q[i0] = qa * cos - qb * sin;
                                out_q[i1] = qa * sin + qb * cos;
                                let (ka, kb) = (ks[i0], ks[i1]);
                                out_k[i0] = ka * cos - kb * sin;
                                out_k[i1] = ka * sin + kb * cos;
                            }
                        }
                    }
                    vals[dst_q.0 as usize] = out_q;
                    vals[dst_k.0 as usize] = out_k;
                }
                Op::QkNormRope {
                    x,
                    weight: w,
                    positions,
                    dst,
                    rows,
                    n_head,
                    head_dim,
                    rope_dim,
                    theta,
                    eps,
                    freq_factors,
                    x_stride,
                    ..
                } => {
                    let (rows, nh, hd, rd) = (
                        rows as usize,
                        n_head as usize,
                        head_dim as usize,
                        rope_dim as usize,
                    );
                    let raw = &vals[x.0 as usize];
                    let x_stride = x_stride as usize;
                    // If input is interleaved (stride > 0), extract packed query data per row.
                    let xs: Vec<f32> = if x_stride > 0 {
                        let mut packed = vec![0f32; rows * nh * hd];
                        for r in 0..rows {
                            let row_base = r * x_stride;
                            for h in 0..nh {
                                let src = row_base + h * 2 * hd; // head h query starts here
                                let dst = (r * nh + h) * hd;
                                packed[dst..dst + hd].copy_from_slice(&raw[src..src + hd]);
                            }
                        }
                        packed
                    } else {
                        raw.clone()
                    };
                    let xs = &xs;
                    let ws = weight(w);
                    let pos = &vals[positions.0 as usize];
                    let ff = freq_factors.map(|f| vals[f.0 as usize].clone());
                    let mut out = vec![0f32; rows * nh * hd];
                    let hf = rd / 2;
                    // Parallel over the m rows. Within a row the RoPE angles depend only on the
                    // position (not the head), so precompute (cos,sin) per rope index ONCE per row and
                    // reuse across all heads — the powf/sin/cos were the bulk and were redone nh×.
                    self.pool()
                        .for_chunks_mut(&mut out, nh * hd, 1, &|r, orow| {
                            let p0 = pos[r];
                            let cs: Vec<(f32, f32)> = (0..hf)
                                .map(|p| {
                                    let mut ang = p0 * theta.powf(-2.0 * p as f32 / rd as f32);
                                    if let Some(ff) = &ff {
                                        ang /= ff[p];
                                    }
                                    (ang.cos(), ang.sin())
                                })
                                .collect();
                            let xr = &xs[r * nh * hd..r * nh * hd + nh * hd];
                            for h in 0..nh {
                                let b = h * hd;
                                let ss: f32 =
                                    (0..hd).map(|i| xr[b + i] * xr[b + i]).sum::<f32>() / hd as f32;
                                let s = 1.0 / (ss + eps).sqrt();
                                for i in 0..hd {
                                    orow[b + i] = xr[b + i] * s * ws[i];
                                }
                                for p in 0..hf {
                                    let (i0, i1) = (p, p + hf);
                                    let (c, sn) = cs[p];
                                    let a = orow[b + i0];
                                    let bb = orow[b + i1];
                                    orow[b + i0] = a * c - bb * sn;
                                    orow[b + i1] = a * sn + bb * c;
                                }
                            }
                        });
                    vals[dst.0 as usize] = out;
                }
                Op::QkNormMrope {
                    x,
                    weight: w,
                    positions4,
                    dst,
                    rows,
                    n_head,
                    head_dim,
                    rope_dim,
                    theta,
                    eps,
                    sections,
                    x_stride,
                } => {
                    let (rows, nh, hd, rd) = (
                        rows as usize,
                        n_head as usize,
                        head_dim as usize,
                        rope_dim as usize,
                    );
                    let raw = &vals[x.0 as usize];
                    let xs = if x_stride > 0 {
                        let stride = x_stride as usize;
                        let mut packed = vec![0.0; rows * nh * hd];
                        for r in 0..rows {
                            for h in 0..nh {
                                let src = r * stride + h * 2 * hd;
                                let dst = (r * nh + h) * hd;
                                packed[dst..dst + hd].copy_from_slice(&raw[src..src + hd]);
                            }
                        }
                        packed
                    } else {
                        raw.clone()
                    };
                    let ws = weight(w);
                    let positions = &vals[positions4.0 as usize];
                    let half = rd / 2;
                    let section_widths = sections.map(|v| v as usize);
                    let section_total: usize = section_widths.iter().sum();
                    assert!(half > 0 && section_total > 0 && rd <= hd);
                    let plane_for = |pair: usize| {
                        let sector = pair % section_total;
                        if sector % 3 == 1 && sector < 3 * section_widths[1] {
                            1
                        } else if sector % 3 == 2 && sector < 3 * section_widths[2] {
                            2
                        } else if sector.is_multiple_of(3) && sector < 3 * section_widths[0] {
                            0
                        } else {
                            3
                        }
                    };
                    let mut out = vec![0.0; rows * nh * hd];
                    self.pool()
                        .for_chunks_mut(&mut out, nh * hd, 1, &|r, out_row| {
                            let planes = &positions[r * 4..r * 4 + 4];
                            let angles = (0..half)
                                .map(|pair| {
                                    let angle = planes[plane_for(pair)]
                                        * theta.powf(-2.0 * pair as f32 / rd as f32);
                                    angle.sin_cos()
                                })
                                .collect::<Vec<_>>();
                            let x_row = &xs[r * nh * hd..(r + 1) * nh * hd];
                            for h in 0..nh {
                                let base = h * hd;
                                let mean_sq = (0..hd)
                                    .map(|i| x_row[base + i] * x_row[base + i])
                                    .sum::<f32>()
                                    / hd as f32;
                                let scale = 1.0 / (mean_sq + eps).sqrt();
                                for i in 0..hd {
                                    out_row[base + i] = x_row[base + i] * scale * ws[i];
                                }
                                for (pair, &(sin, cos)) in angles.iter().enumerate() {
                                    let (i0, i1) = (base + pair, base + pair + half);
                                    let (a, b) = (out_row[i0], out_row[i1]);
                                    out_row[i0] = a * cos - b * sin;
                                    out_row[i1] = a * sin + b * cos;
                                }
                            }
                        });
                    vals[dst.0 as usize] = out;
                }
                Op::WriteKv {
                    src,
                    cache,
                    rows,
                    row_stride,
                    pos,
                } => {
                    let (rows, rs, pos) = (rows as usize, row_stride as usize, pos as usize);
                    let s = &vals[src.0 as usize];
                    // Write the new row(s) straight into the persistent KV buffer — only `rows` rows
                    // touched, not the whole `max_ctx`-sized cache. The cache dtype (f16 to match the
                    // GPU and halve memory, or f32) is read from the graph; cast on write.
                    let buf = bindings.get(cache).expect("cpu backend: unbound KV cache");
                    let mut d = cpu_buf(buf).owned();
                    // SWA ring cache: position p lands at row p % cap_rows — the ring only ever
                    // recycles rows whose positions the sliding-window mask already excludes (see
                    // the seam runner's ring sizing), so this is exact. A write crossing the wrap
                    // splits into two contiguous segments `(src_row, dst_row, n_rows)`; on a
                    // full-context cache pos < cap_rows and segment 0 is the old single write.
                    let cap_rows = g.desc(cache).numel() / rs.max(1);
                    let pos_r = if cap_rows > 0 { pos % cap_rows } else { pos };
                    let segs: [(usize, usize, usize); 2] =
                        if cap_rows > 0 && pos_r + rows > cap_rows {
                            let r1 = cap_rows - pos_r;
                            [(0, pos_r, r1), (r1, 0, rows - r1)]
                        } else {
                            [(0, pos_r, rows), (0, 0, 0)]
                        };
                    for &(sr, dr, nr) in segs.iter().filter(|&&(_, _, nr)| nr > 0) {
                        let s = &s[sr * rs..sr * rs + nr * rs];
                        let base = dr * rs;
                        let n = nr * rs;
                        match g.desc(cache).dtype {
                            DType::F16 => {
                                let df: &mut [u16] = bytemuck::cast_slice_mut(&mut d);
                                for i in 0..n {
                                    df[base + i] = half::f16::from_f32(s[i]).to_bits();
                                }
                            }
                            DType::Q8_0 => {
                                // Q8_0 blocks (34 B / 32 elems): d = amax/127 (stored f16), q =
                                // round(x/d) via `round_ties_even`. NOTE: llama.cpp's
                                // quantize_row_q8_0 uses `roundf` (half-away-from-zero) and the GPU
                                // `store_q8.comp` uses GLSL `round()` (halfway is impl-defined), so
                                // this backend deliberately differs on exact-halfway activations.
                                // That is intentional and safe: no path pins the CPU KV Q8 bytes
                                // bit-for-bit — the CPU/GPU KV Q8 tests are all coherence/tolerance
                                // checks (kv_q8_roundtrip err<0.02, gpu_seam_kv_q8_coherent), never
                                // exact-byte goldens — and halfway ties are vanishingly rare, so the
                                // <0.5 LSB difference never changes a decoded token.
                                // `base`/`n` are element counts and rows are 32-aligned (the runner
                                // gates on it), so blocks never straddle a write.
                                debug_assert!(base % 32 == 0 && n % 32 == 0);
                                for b in 0..n / 32 {
                                    let src32 = &s[b * 32..b * 32 + 32];
                                    let amax = src32.iter().fold(0f32, |m, &v| m.max(v.abs()));
                                    let dq = amax / 127.0;
                                    let id = if dq != 0.0 { 1.0 / dq } else { 0.0 };
                                    let off = (base / 32 + b) * 34;
                                    let dh = half::f16::from_f32(dq).to_bits().to_le_bytes();
                                    d[off] = dh[0];
                                    d[off + 1] = dh[1];
                                    for (i, &v) in src32.iter().enumerate() {
                                        d[off + 2 + i] =
                                            (v * id).round_ties_even() as i32 as i8 as u8;
                                    }
                                }
                            }
                            DType::Bf16 => {
                                let df: &mut [u16] = bytemuck::cast_slice_mut(&mut d);
                                for i in 0..n {
                                    df[base + i] = half::bf16::from_f32(s[i]).to_bits();
                                }
                            }
                            dt @ (DType::Turbo2 | DType::Turbo3 | DType::Turbo4) => {
                                // TurboQuant: each 128-elem group (a head_dim slice) → one block
                                // (L2-norm + WHT + 2/3/4-bit PolarQuant). base/n are 128-aligned (the
                                // runner gates head_dim%128), so blocks never straddle a write.
                                debug_assert!(base % 128 == 0 && n % 128 == 0);
                                let bb = crate::turbo::block_bytes(dt);
                                let blk0 = base / 128;
                                for b in 0..n / 128 {
                                    let off = (blk0 + b) * bb;
                                    crate::turbo::quantize_block(
                                        dt,
                                        &s[b * 128..b * 128 + 128],
                                        &mut d[off..off + bb],
                                    );
                                }
                            }
                            dt if crate::kvquant::supported(dt) => {
                                // Mainline low-bit KV quants (q4_0/q4_1/q5_0/q5_1/iq4_nl): quantize the
                                // f32 activations into 32-elem blocks. base/n are 32-aligned (kv_align_ok).
                                debug_assert!(base % 32 == 0 && n % 32 == 0);
                                let bb = infr_gguf::nbytes(dt, 32);
                                let off = (base / 32) * bb;
                                crate::kvquant::quantize_row(
                                    dt,
                                    &s[..n],
                                    &mut d[off..off + n / 32 * bb],
                                );
                            }
                            _ => {
                                let df: &mut [f32] = bytemuck::cast_slice_mut(&mut d);
                                df[base..base + n].copy_from_slice(&s[..n]);
                            }
                        }
                    }
                }
                Op::QsaPrepare {
                    qk,
                    q_norm,
                    positions,
                    positions4,
                    k_cache,
                    q_dst,
                    rows,
                    n_head,
                    head_dim,
                    rope_dim,
                    theta,
                    eps,
                    sections,
                    pos,
                } => {
                    let (rows, nh, hd, rd, pos) = (
                        rows as usize,
                        n_head as usize,
                        head_dim as usize,
                        rope_dim as usize,
                        pos as usize,
                    );
                    let q_width = nh * hd;
                    let stride = q_width + hd;
                    let src = &vals[qk.0 as usize];
                    let norm = weight(q_norm);

                    let cache_buf = bindings
                        .get(k_cache)
                        .expect("cpu backend: unbound QSA raw-key cache");
                    let mut cache = cpu_buf(cache_buf).owned();
                    let cap_rows = g.desc(k_cache).numel() / hd.max(1);
                    for row in 0..rows {
                        let dst_row = if cap_rows > 0 {
                            (pos + row) % cap_rows
                        } else {
                            pos + row
                        };
                        let key = &src[row * stride + q_width..row * stride + stride];
                        let base = dst_row * hd;
                        match g.desc(k_cache).dtype {
                            DType::F16 => {
                                let dst: &mut [u16] = bytemuck::cast_slice_mut(&mut cache);
                                for i in 0..hd {
                                    dst[base + i] = half::f16::from_f32(key[i]).to_bits();
                                }
                            }
                            DType::F32 => {
                                let dst: &mut [f32] = bytemuck::cast_slice_mut(&mut cache);
                                dst[base..base + hd].copy_from_slice(key);
                            }
                            dt => panic!("cpu QsaPrepare raw-key cache dtype {dt:?} unsupported"),
                        }
                    }

                    let linear_positions = &vals[positions.0 as usize];
                    let multimodal_positions = positions4.map(|id| vals[id.0 as usize].as_slice());
                    let half = rd / 2;
                    let section_widths = sections.map(|v| v as usize);
                    let section_total: usize = section_widths.iter().sum();
                    let plane_for = |pair: usize| {
                        let sector = pair % section_total;
                        if sector % 3 == 1 && sector < 3 * section_widths[1] {
                            1
                        } else if sector % 3 == 2 && sector < 3 * section_widths[2] {
                            2
                        } else if sector.is_multiple_of(3) && sector < 3 * section_widths[0] {
                            0
                        } else {
                            3
                        }
                    };
                    assert!(rd <= hd && rd.is_multiple_of(2));
                    assert!(multimodal_positions.is_none() || section_total > 0);

                    let mut out = vec![0.0; rows * q_width];
                    self.pool()
                        .for_chunks_mut(&mut out, q_width, 1, &|row, out_row| {
                            let q_row = &src[row * stride..row * stride + q_width];
                            let angles = (0..half)
                                .map(|pair| {
                                    let p = multimodal_positions
                                        .map_or(linear_positions[row], |p4| {
                                            p4[row * 4 + plane_for(pair)]
                                        });
                                    let angle = p * theta.powf(-2.0 * pair as f32 / rd as f32);
                                    angle.sin_cos()
                                })
                                .collect::<Vec<_>>();
                            for head in 0..nh {
                                let base = head * hd;
                                let mean_sq = (0..hd)
                                    .map(|i| q_row[base + i] * q_row[base + i])
                                    .sum::<f32>()
                                    / hd as f32;
                                let scale = 1.0 / (mean_sq + eps).sqrt();
                                for i in 0..hd {
                                    out_row[base + i] = q_row[base + i] * scale * norm[i];
                                }
                                for (pair, &(sin, cos)) in angles.iter().enumerate() {
                                    let (i0, i1) = (base + pair, base + pair + half);
                                    let (a, b) = (out_row[i0], out_row[i1]);
                                    out_row[i0] = a * cos - b * sin;
                                    out_row[i1] = a * sin + b * cos;
                                }
                            }
                        });
                    vals[q_dst.0 as usize] = out;
                }
                Op::Dsv4Compress {
                    rows,
                    positions,
                    values,
                    scores,
                    ape,
                    norm,
                    freq_factors,
                    state,
                    dst,
                    state_values_off,
                    state_scores_off,
                    pos,
                    ratio,
                    dim,
                    rope_dim,
                    theta,
                    eps,
                    overlap,
                } => {
                    let pos = positions.map_or(pos, |id| vals[id.0 as usize][0] as u32);
                    let (pos, ratio, dim, rd) = (
                        pos as usize,
                        ratio as usize,
                        dim as usize,
                        rope_dim as usize,
                    );
                    let width = if overlap { 2 * dim } else { dim };
                    let state_rows = if overlap { 2 * ratio } else { ratio };
                    let value = &vals[values.0 as usize];
                    let score = &vals[scores.0 as usize];
                    let ape = weight(ape);
                    let norm = weight(norm);
                    let ff = freq_factors.map(|id| &vals[id.0 as usize]);
                    let buf = bindings
                        .get(state)
                        .expect("cpu backend: unbound DSV4 compressor state");
                    let mut bytes = cpu_buf(buf).owned();
                    let sf: &mut [f32] = bytemuck::cast_slice_mut(&mut bytes);
                    let vo = state_values_off as usize / 4;
                    let so = state_scores_off as usize / 4;
                    let mut packed = Vec::new();
                    for input_row in 0..rows as usize {
                        let pos = pos + input_row;
                        let value = &value[input_row * width..];
                        let score = &score[input_row * width..];
                        let state_row = pos % state_rows;
                        let ape_row = (pos % ratio) * width;
                        sf[vo + state_row * width..vo + (state_row + 1) * width]
                            .copy_from_slice(&value[..width]);
                        for i in 0..width {
                            sf[so + state_row * width + i] = score[i] + ape[ape_row + i];
                        }

                        let mut out = vec![0.0f32; dim];
                        if (pos + 1).is_multiple_of(ratio) {
                            let count = if overlap { 2 * ratio } else { ratio };
                            for d in 0..dim {
                                let mut mx = f32::NEG_INFINITY;
                                for j in 0..count {
                                    let abs = pos as isize + 1 - count as isize + j as isize;
                                    if abs < 0 {
                                        continue;
                                    }
                                    let half = usize::from(overlap && j >= ratio);
                                    let ix = (abs as usize % state_rows) * width + half * dim + d;
                                    mx = mx.max(sf[so + ix]);
                                }
                                let mut den = 0.0f32;
                                let mut acc = 0.0f32;
                                for j in 0..count {
                                    let abs = pos as isize + 1 - count as isize + j as isize;
                                    if abs < 0 {
                                        continue;
                                    }
                                    let half = usize::from(overlap && j >= ratio);
                                    let ix = (abs as usize % state_rows) * width + half * dim + d;
                                    let w = (sf[so + ix] - mx).exp();
                                    den += w;
                                    acc += w * sf[vo + ix];
                                }
                                out[d] = acc / den;
                            }
                            let rms = (out.iter().map(|x| x * x).sum::<f32>() / dim as f32 + eps)
                                .sqrt()
                                .recip();
                            for d in 0..dim {
                                out[d] *= rms * norm[d];
                            }
                            let nope = dim - rd;
                            let rope_pos = (pos + 1 - ratio) as f32;
                            for p in 0..rd / 2 {
                                let i0 = nope + 2 * p;
                                let i1 = i0 + 1;
                                let mut ang = rope_pos * theta.powf(-2.0 * p as f32 / rd as f32);
                                if let Some(ff) = ff {
                                    ang /= ff[p];
                                }
                                let (sn, cs) = ang.sin_cos();
                                let a = out[i0];
                                let b = out[i1];
                                out[i0] = a * cs - b * sn;
                                out[i1] = a * sn + b * cs;
                            }
                        }
                        if (pos + 1).is_multiple_of(ratio) {
                            packed.extend_from_slice(&out);
                        }
                    }
                    if packed.is_empty() {
                        packed.resize(dim, 0.0);
                    }
                    vals[dst.0 as usize] = packed;
                }
                Op::Dsv4CacheWrite {
                    src,
                    cache,
                    rows,
                    row,
                    cache_off,
                    format,
                } => {
                    let rows = rows as usize;
                    let row = row as usize;
                    let cache_off = cache_off as usize;
                    let source = vals[src.0 as usize].clone();
                    let encode = |bytes: &mut [u8]| {
                        for r in 0..rows {
                            match format {
                                Dsv4CacheFormat::Fp8Kv => dsv4_encode_fp8_row(
                                    &source[r * 512..r * 512 + 512],
                                    &mut bytes[cache_off..],
                                    row + r,
                                ),
                                Dsv4CacheFormat::Mxfp4 => {
                                    let off = cache_off + (row + r) * DSV4_MXFP4_ROW_BYTES;
                                    dsv4_encode_mxfp4_row(
                                        &source[r * 128..r * 128 + 128],
                                        &mut bytes[off..off + DSV4_MXFP4_ROW_BYTES],
                                    );
                                }
                                Dsv4CacheFormat::Fp8Block32
                                | Dsv4CacheFormat::Mxfp4Block32
                                | Dsv4CacheFormat::Nvfp4Block16 => {
                                    let (dim, stride) = match format {
                                        Dsv4CacheFormat::Fp8Block32 => (512, 528),
                                        Dsv4CacheFormat::Mxfp4Block32 => (128, 68),
                                        _ => (512, 288),
                                    };
                                    let off = cache_off + (row + r) * stride;
                                    encode_plain_block_cache(
                                        &source[r * dim..(r + 1) * dim],
                                        &mut bytes[off..off + stride],
                                        format,
                                    );
                                }
                            }
                        }
                    };
                    if matches!(g.kind(cache), TensorKind::Input) {
                        let buf = bindings
                            .get(cache)
                            .expect("cpu backend: unbound DSV4 cache");
                        encode(&mut cpu_buf(buf).owned());
                    } else {
                        let words = vals[cache.0 as usize].clone();
                        let mut bytes = Vec::with_capacity(words.len() * 4);
                        for word in words {
                            bytes.extend_from_slice(&word.to_bits().to_le_bytes());
                        }
                        encode(&mut bytes);
                        vals[cache.0 as usize] = bytes
                            .as_chunks::<4>()
                            .0
                            .iter()
                            .map(|b| f32::from_bits(u32::from_le_bytes(*b)))
                            .collect();
                    }
                }
                Op::Dsv4Indexer {
                    q,
                    k_cache,
                    weights,
                    dst,
                    cache_off,
                    kv_len,
                    n_head,
                    head_dim,
                    top_k,
                    scale,
                } => {
                    let (kv_len, nh, hd, top_k) = (
                        kv_len as usize,
                        n_head as usize,
                        head_dim as usize,
                        top_k as usize,
                    );
                    debug_assert_eq!(hd, 128);
                    let q_words = &vals[q.0 as usize];
                    let mut q_bytes = Vec::with_capacity(q_words.len() * 4);
                    for &word in q_words {
                        q_bytes.extend_from_slice(&word.to_bits().to_le_bytes());
                    }
                    let kb = bindings
                        .get(k_cache)
                        .expect("cpu backend: unbound DSV4 index cache");
                    let k_bytes = cpu_buf(kb).read();
                    let ws = &vals[weights.0 as usize];
                    let mut qrow = vec![0.0f32; hd];
                    let mut krow = vec![0.0f32; hd];
                    let mut scores = vec![0.0f32; kv_len];
                    for j in 0..kv_len {
                        let ko = cache_off as usize + j * DSV4_MXFP4_ROW_BYTES;
                        dsv4_decode_mxfp4_row(&k_bytes[ko..ko + DSV4_MXFP4_ROW_BYTES], &mut krow);
                        let mut acc = 0.0f32;
                        for h in 0..nh {
                            let qo = h * DSV4_MXFP4_ROW_BYTES;
                            dsv4_decode_mxfp4_row(
                                &q_bytes[qo..qo + DSV4_MXFP4_ROW_BYTES],
                                &mut qrow,
                            );
                            acc += ws[h] * scale * dot(&qrow, &krow).max(0.0);
                        }
                        scores[j] = acc;
                    }
                    let mut order: Vec<usize> = (0..kv_len).collect();
                    order.select_nth_unstable_by(top_k.min(kv_len).saturating_sub(1), |&a, &b| {
                        scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b))
                    });
                    order.truncate(top_k.min(kv_len));
                    order.sort_unstable_by(|&a, &b| {
                        scores[b].total_cmp(&scores[a]).then_with(|| a.cmp(&b))
                    });
                    vals[dst.0 as usize] = order.into_iter().map(|i| i as f32).collect();
                }
                Op::Dsv4Gather {
                    raw_cache,
                    comp_cache,
                    indices,
                    dst,
                    comp_off,
                    pos,
                    selected,
                    head_dim,
                    raw_window,
                    ..
                } => {
                    let (pos, selected, hd, raw_window) = (
                        pos as usize,
                        selected as usize,
                        head_dim as usize,
                        raw_window as usize,
                    );
                    debug_assert_eq!(hd, 512);
                    let raw = cpu_buf(
                        bindings
                            .get(raw_cache)
                            .expect("cpu backend: unbound DSV4 raw cache"),
                    )
                    .read();
                    let comp = cpu_buf(
                        bindings
                            .get(comp_cache)
                            .expect("cpu backend: unbound DSV4 compressed cache"),
                    )
                    .read();
                    let raw_live = (pos + 1).min(raw_window);
                    let mut out = vec![0.0f32; (raw_live + selected) * hd];
                    for i in 0..raw_live {
                        let abs = pos + 1 - raw_live + i;
                        dsv4_decode_fp8_row(
                            &raw,
                            0,
                            abs % raw_window,
                            &mut out[i * hd..(i + 1) * hd],
                        );
                    }
                    for i in 0..selected {
                        let row = indices.map_or(i, |ids| vals[ids.0 as usize][i] as usize);
                        dsv4_decode_fp8_row(
                            &comp,
                            comp_off as usize,
                            row,
                            &mut out[(raw_live + i) * hd..(raw_live + i + 1) * hd],
                        );
                    }
                    vals[dst.0 as usize] = out;
                }
                Op::QsaIndexer {
                    q,
                    k_cache,
                    block_cache,
                    k_norm,
                    positions4,
                    dst,
                    rows,
                    kv_len,
                    compress_from,
                    n_head,
                    head_dim,
                    top_blocks,
                    ratio,
                    rope_dim,
                    theta,
                    eps,
                    scale,
                    sections,
                } => {
                    let (rows, kv_len, nh, hd, top_blocks, ratio, rope_dim) = (
                        rows as usize,
                        kv_len as usize,
                        n_head as usize,
                        head_dim as usize,
                        top_blocks as usize,
                        ratio as usize,
                        rope_dim as usize,
                    );
                    let max_blocks = kv_len / ratio;
                    let q = &vals[q.0 as usize];
                    let norm = weight(k_norm);
                    let mrope_positions = positions4.map(|id| &vals[id.0 as usize]);
                    let section_widths = sections.map(|v| v as usize);
                    let section_total: usize = section_widths.iter().sum();
                    let plane_for = |pair: usize| {
                        let sector = pair % section_total;
                        if sector % 3 == 1 && sector < 3 * section_widths[1] {
                            1
                        } else if sector % 3 == 2 && sector < 3 * section_widths[2] {
                            2
                        } else if sector.is_multiple_of(3) && sector < 3 * section_widths[0] {
                            0
                        } else {
                            3
                        }
                    };
                    let cache = cpu_buf(
                        bindings
                            .get(k_cache)
                            .expect("cpu backend: unbound QSA index-key cache"),
                    )
                    .read();
                    let raw = dequant_cache_prefix(&cache, DType::F16, max_blocks * ratio * hd);
                    let mut scores = vec![0.0f32; rows * max_blocks];
                    let mut selected_rows = vec![0.0f32; rows * top_blocks];
                    let mut key = vec![0.0f32; hd];
                    let first_new = (compress_from as usize).min(max_blocks);
                    {
                        let block_buf = bindings
                            .get(block_cache)
                            .expect("cpu backend: unbound QSA block-key cache");
                        let mut bytes = cpu_buf(block_buf).owned();
                        let blocks_f32: &mut [f32] = bytemuck::cast_slice_mut(&mut bytes);
                        for block in first_new..max_blocks {
                            key.fill(0.0);
                            for rr in 0..ratio {
                                let src = (block * ratio + rr) * hd;
                                for d in 0..hd {
                                    key[d] += raw[src + d];
                                }
                            }
                            for v in &mut key {
                                *v = half::f16::from_f32(*v / ratio as f32).to_f32();
                            }
                            let inv = (key.iter().map(|v| v * v).sum::<f32>() / hd as f32 + eps)
                                .sqrt()
                                .recip();
                            for d in 0..hd {
                                key[d] *= inv * norm[d];
                            }
                            for pair in 0..rope_dim / 2 {
                                let d = pair;
                                let mate = pair + rope_dim / 2;
                                let pos = match mrope_positions {
                                    Some(pos4) => {
                                        assert!(section_total > 0);
                                        pos4[(block * ratio) * 4 + plane_for(pair)]
                                    }
                                    None => (block * ratio) as f32,
                                };
                                let angle =
                                    pos * theta.powf(-((2 * pair) as f32) / rope_dim as f32);
                                let (sin, cos) = angle.sin_cos();
                                let (a, b) = (key[d], key[mate]);
                                key[d] = a * cos - b * sin;
                                key[mate] = a * sin + b * cos;
                            }
                            blocks_f32[block * hd..(block + 1) * hd].copy_from_slice(&key);
                        }
                    }
                    let block_buf = bindings
                        .get(block_cache)
                        .expect("cpu backend: unbound QSA block-key cache");
                    let block_bytes = cpu_buf(block_buf).read();
                    let block_keys: &[f32] = bytemuck::cast_slice(&block_bytes);
                    for row in 0..rows {
                        let visible = kv_len - rows + row + 1;
                        let blocks = visible / ratio;
                        for block in 0..blocks {
                            let mut score = 0.0f32;
                            let qb = row * nh * hd;
                            let key = &block_keys[block * hd..(block + 1) * hd];
                            for h in 0..nh {
                                score +=
                                    dot(&q[qb + h * hd..qb + (h + 1) * hd], key).max(0.0) * scale;
                            }
                            scores[row * max_blocks + block] = score;
                        }
                        let selected = top_blocks.min(blocks);
                        let row_scores = &scores[row * max_blocks..(row + 1) * max_blocks];
                        let mut order: Vec<usize> = (0..blocks).collect();
                        if selected > 0 {
                            order.select_nth_unstable_by(selected - 1, |&a, &b| {
                                row_scores[b]
                                    .total_cmp(&row_scores[a])
                                    .then_with(|| a.cmp(&b))
                            });
                        }
                        order.truncate(selected);
                        order.sort_unstable();
                        for (slot, block) in order.into_iter().enumerate() {
                            selected_rows[row * top_blocks + slot] = block as f32;
                        }
                    }
                    vals[dst.0 as usize] = selected_rows;
                }
                Op::QsaGather {
                    k_cache,
                    v_cache,
                    indices,
                    k_dst,
                    v_dst,
                    selected_blocks,
                    complete_blocks,
                    tail,
                    ratio,
                    row_elems,
                } => {
                    let (selected, complete, tail, ratio, row) = (
                        selected_blocks as usize,
                        complete_blocks as usize,
                        tail as usize,
                        ratio as usize,
                        row_elems as usize,
                    );
                    let visible = complete * ratio + tail;
                    let read_cache = |id: TensorId| {
                        let b = bindings
                            .get(id)
                            .expect("cpu backend: unbound QSA K/V cache");
                        dequant_cache_prefix(&cpu_buf(b).read(), g.desc(id).dtype, visible * row)
                    };
                    let ks = read_cache(k_cache);
                    let vs = read_cache(v_cache);
                    let out_rows = selected * ratio + tail;
                    let mut ko = vec![0.0f32; out_rows * row];
                    let mut vo = vec![0.0f32; out_rows * row];
                    let ids = &vals[indices.0 as usize];
                    let mut dst_row = 0usize;
                    for &id in ids.iter().take(selected) {
                        let block = id as usize;
                        for r in 0..ratio {
                            let src = (block * ratio + r) * row;
                            let dst = dst_row * row;
                            ko[dst..dst + row].copy_from_slice(&ks[src..src + row]);
                            vo[dst..dst + row].copy_from_slice(&vs[src..src + row]);
                            dst_row += 1;
                        }
                    }
                    for r in 0..tail {
                        let src = (complete * ratio + r) * row;
                        let dst = dst_row * row;
                        ko[dst..dst + row].copy_from_slice(&ks[src..src + row]);
                        vo[dst..dst + row].copy_from_slice(&vs[src..src + row]);
                        dst_row += 1;
                    }
                    vals[k_dst.0 as usize] = ko;
                    vals[v_dst.0 as usize] = vo;
                }
                Op::QsaBatchAttention {
                    q,
                    k_cache,
                    v_cache,
                    indices,
                    dst,
                    rows,
                    kv_len,
                    n_head,
                    n_kv,
                    head_dim,
                    top_blocks,
                    ratio,
                    scale,
                } => {
                    let (rows, kv_len, nh, nkv, hd, top_blocks, ratio) = (
                        rows as usize,
                        kv_len as usize,
                        n_head as usize,
                        n_kv as usize,
                        head_dim as usize,
                        top_blocks as usize,
                        ratio as usize,
                    );
                    let qs = &vals[q.0 as usize];
                    let ids = &vals[indices.0 as usize];
                    let read_cache = |id: TensorId| {
                        let b = bindings
                            .get(id)
                            .expect("cpu backend: unbound QSA K/V cache");
                        dequant_cache_prefix(
                            &cpu_buf(b).read(),
                            g.desc(id).dtype,
                            kv_len * nkv * hd,
                        )
                    };
                    let ks = read_cache(k_cache);
                    let vs = read_cache(v_cache);
                    let group = nh / nkv;
                    let mut out = vec![0.0f32; rows * nh * hd];
                    self.pool().for_chunks_mut(&mut out, hd, 1, &|rh, out_row| {
                        let row = rh / nh;
                        let head = rh % nh;
                        let kv_head = head / group;
                        let visible = kv_len - rows + row + 1;
                        let complete = visible / ratio;
                        let tail = visible % ratio;
                        let selected = top_blocks.min(complete);
                        let qbase = (row * nh + head) * hd;
                        let qrow = &qs[qbase..qbase + hd];
                        let mut source_rows = Vec::with_capacity(selected * ratio + tail);
                        for slot in 0..selected {
                            let block = ids[row * top_blocks + slot] as usize;
                            source_rows.extend(block * ratio..(block + 1) * ratio);
                        }
                        source_rows.extend(complete * ratio..complete * ratio + tail);

                        let mut logits = Vec::with_capacity(source_rows.len());
                        let mut max_logit = f32::NEG_INFINITY;
                        for &src_row in &source_rows {
                            let kb = (src_row * nkv + kv_head) * hd;
                            let logit = dot(qrow, &ks[kb..kb + hd]) * scale;
                            logits.push(logit);
                            max_logit = max_logit.max(logit);
                        }
                        let denom = logits
                            .iter()
                            .map(|&logit| (logit - max_logit).exp())
                            .sum::<f32>();
                        for (&src_row, &logit) in source_rows.iter().zip(&logits) {
                            let p = (logit - max_logit).exp() / denom;
                            let vb = (src_row * nkv + kv_head) * hd;
                            for (dst, &value) in out_row.iter_mut().zip(&vs[vb..vb + hd]) {
                                *dst = value.mul_add(p, *dst);
                            }
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::PositionMap {
                    positions,
                    dst,
                    rows,
                    divisor,
                    stride,
                    offset,
                } => {
                    if divisor == 0 {
                        return Err(Error::Unsupported("zero position divisor".into()));
                    }
                    let first = vals[positions.0 as usize][0] as i64 / i64::from(divisor);
                    vals[dst.0 as usize] = (0..rows)
                        .map(|j| {
                            ((first + i64::from(j)) * i64::from(stride) + i64::from(offset)) as f32
                        })
                        .collect();
                }
                Op::IndexedCacheAttention { .. }
                | Op::IndexedCacheSelect { .. }
                | Op::PositionedCacheWrite { .. }
                | Op::CacheRingCopy { .. } => {
                    return Err(Error::Unsupported(
                        "native packed indexed cache attention requires Vulkan".into(),
                    ));
                }
                Op::Attention {
                    q,
                    k_cache,
                    v_cache,
                    dst,
                    rows,
                    kv_len,
                    n_head,
                    n_kv,
                    head_dim,
                    scale,
                    mask,
                    pos,
                    sinks,
                } => {
                    let (rows, kv_len, nh, nkv, hd) = (
                        rows as usize,
                        kv_len as usize,
                        n_head as usize,
                        n_kv as usize,
                        head_dim as usize,
                    );
                    let qs = &vals[q.0 as usize];
                    // K/V live in their persistent buffers (f32); borrow them — attention reads only
                    // the first `kv_len` rows, never the whole `max_ctx` cache.
                    // Materialize the valid KV rows as f32. K and V pick their cache dtype
                    // INDEPENDENTLY (f16 matches the GPU's f16 KV; Q8_0 blocks dequant via
                    // y = d*q) — the inner dot then runs in f32 either way.
                    //
                    // SWA ring cache: the cache holds only `cap_rows` rows (window + ubatch — see
                    // the seam runner's ring sizing) and position j lives at row j % cap_rows.
                    // The ring only ever recycles rows whose positions the sliding-window mask
                    // (`lo`) already excludes, so the mapping is exact; on a full-context cache
                    // kv_len <= cap_rows and everything below is the old identity indexing.
                    let cap_rows = g.desc(k_cache).numel() / (nkv * hd).max(1);
                    let need = kv_len.min(cap_rows) * nkv * hd;
                    let deq = |b: &[u8], dt: DType| -> Vec<f32> {
                        match dt {
                            DType::F16 => bytemuck::cast_slice::<u8, u16>(b)[..need]
                                .iter()
                                .map(|&x| half::f16::from_bits(x).to_f32())
                                .collect(),
                            DType::Q8_0 => crate::dequant_prefix_q8_0(b, need),
                            // TurboQuant blocks store the WHT-rotated values; dequant + inverse WHT
                            // recovers the original domain so the f32 SDPA below runs unchanged.
                            dt @ (DType::Turbo2 | DType::Turbo3 | DType::Turbo4) => {
                                crate::turbo::dequant_prefix_orig(dt, b, need)
                            }
                            // bf16 + mainline low-bit quants: dequant the block-aligned prefix via the
                            // shared GGUF dequant (only the valid `kv_len` rows, not the whole cache).
                            DType::Bf16
                            | DType::Q4_0
                            | DType::Q4_1
                            | DType::Q5_0
                            | DType::Q5_1
                            | DType::Iq4Nl => {
                                let pb = infr_gguf::nbytes(dt, need);
                                infr_gguf::dequant::dequant_block(dt, &b[..pb])
                                    .expect("cpu backend: KV dequant")
                            }
                            _ => bytemuck::cast_slice::<u8, f32>(b)[..need].to_vec(),
                        }
                    };
                    // Decoder graphs bind persistent K/V caches as Inputs. Encoder-only models
                    // instead produce complete K/V matrices as Internal tensors in this graph.
                    let cache = |id: TensorId| -> Vec<f32> {
                        match g.kind(id) {
                            TensorKind::Internal | TensorKind::Output => {
                                vals[id.0 as usize][..need].to_vec()
                            }
                            TensorKind::Input => {
                                let buf = bindings
                                    .get(id)
                                    .expect("cpu backend: unbound attention cache");
                                deq(&cpu_buf(buf).read(), g.desc(id).dtype)
                            }
                            TensorKind::Weight => {
                                panic!("cpu backend: attention cache cannot be a Weight")
                            }
                        }
                    };
                    let ks = cache(k_cache);
                    let vs = cache(v_cache);
                    // Per-head attention sinks (V4's `attn_sinks`, `None` everywhere else): one
                    // extra logit per head in the max AND the denominator, never in the numerator.
                    // See `Op::Attention::sinks`.
                    let sk = sinks.map(&weight);
                    let group = nh / nkv;
                    // `Causal`/`SlidingWindow` clip the causal END at `abs+1` (per-row, from
                    // `pos`); `Canvas` (DiffusionGemma denoise — see `AttnMask::Canvas`'s doc)
                    // ignores `pos` entirely and gives every row the SAME fixed bidirectional
                    // range `[lo, kv_len)`.
                    let (window, canvas_lo) = match mask {
                        AttnMask::Causal => (0usize, None),
                        AttnMask::SlidingWindow(w) => (w, None),
                        AttnMask::Canvas { lo } => (0usize, Some(lo)),
                    };
                    let mut out = vec![0f32; rows * nh * hd];
                    // Each (ti, h) pair writes exactly one hd-sized output slice with no
                    // cross-iteration deps → embarrassingly parallel.  Chunk index i = ti*nh+h.
                    self.pool().for_chunks_mut(&mut out, hd, 2, &|i, ob_slice| {
                        let ti = i / nh;
                        let h = i % nh;
                        let kvh = h / group;
                        let qb = (ti * nh + h) * hd;
                        let abs = pos as usize + ti; // absolute position of this query
                        let (lo, hi) = match canvas_lo {
                            // bidirectional: every row attends the same fixed [lo, kv_len).
                            Some(clo) => (clo, kv_len),
                            // causal (± SWA): [lo, abs] — SWA clips lo to abs-window+1.
                            None => {
                                let lo = if window > 0 && abs + 1 > window {
                                    abs + 1 - window
                                } else {
                                    0
                                };
                                (lo, abs + 1)
                            }
                        };
                        let n_keys = hi - lo;
                        let mut sc = vec![0f32; n_keys];
                        let mut mx = f32::NEG_INFINITY;
                        let qrow = &qs[qb..qb + hd];
                        for (jj, scj) in sc.iter_mut().enumerate() {
                            let j = lo + jj;
                            let jr = if cap_rows > 0 { j % cap_rows } else { j };
                            let kb = (jr * nkv + kvh) * hd;
                            // 8-accumulator SIMD dot (was a serial per-element f32 chain — kept
                            // scalar in an earlier campaign only because the reassociation
                            // flipped a golden hash; the numerics policy now allows it).
                            *scj = dot(qrow, &ks[kb..kb + hd]) * scale;
                            mx = mx.max(*scj);
                        }
                        // The sink joins the max first (so a dominating sink can't overflow the
                        // exps), then the denominator — `ggml_compute_forward_soft_max_f32`'s two
                        // `if (sk)` lines, in that order.
                        let sink = sk.as_ref().map(|w| w[h]);
                        if let Some(sv) = sink {
                            mx = mx.max(sv);
                        }
                        let mut l = 0f32;
                        for &s in &sc {
                            l += (s - mx).exp();
                        }
                        if let Some(sv) = sink {
                            l += (sv - mx).exp();
                        }
                        for (jj, &s) in sc.iter().enumerate() {
                            let j = lo + jj;
                            let jr = if cap_rows > 0 { j % cap_rows } else { j };
                            let p = (s - mx).exp() / l;
                            let vb = (jr * nkv + kvh) * hd;
                            // Independent lanes — vectorizes to FMA.
                            for (o, &v) in ob_slice.iter_mut().zip(&vs[vb..vb + hd]) {
                                *o = v.mul_add(p, *o);
                            }
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::GatedAct {
                    gate,
                    up,
                    dst,
                    rows,
                    nff,
                    act,
                    up_off,
                    up_stride,
                    gate_stride,
                    gate_block_width,
                    swiglu_clamp,
                    ..
                } => {
                    assert!(
                        swiglu_clamp.is_none() || !matches!(act, Activation::Sigmoid),
                        "cpu Op::GatedAct: swiglu_clamp is defined for the gated SiLU/GELU forms \
                         only (llama.cpp clamps in its LLM_FFN_SILU arm); got {act:?}"
                    );
                    let (rows, nff, up_off, up_stride, gate_stride, gate_block_width) = (
                        rows as usize,
                        nff as usize,
                        up_off as usize,
                        up_stride as usize,
                        gate_stride as usize,
                        gate_block_width as usize,
                    );
                    let gs = &vals[gate.0 as usize];
                    let us = &vals[up.0 as usize];
                    let mut out = vec![0f32; rows * nff];
                    self.pool().for_chunks_mut(&mut out, nff, 1, &|r, orow| {
                        let gb = if gate_block_width > 0 || gate_stride > 0 {
                            r * gate_stride
                        } else {
                            r * nff
                        };
                        let ub = if up_stride == 0 {
                            r * nff + up_off
                        } else {
                            r * up_stride + up_off
                        };
                        for i in 0..nff {
                            let gi = if gate_block_width > 0 {
                                let headw = gate_block_width / 2;
                                let head = i / headw;
                                let off = i % headw;
                                gb + head * gate_block_width + headw + off
                            } else {
                                gb + i
                            };
                            orow[i] = gated_act_fn(act, swiglu_clamp, gs[gi], us[ub + i]);
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::GatedActFused {
                    gu,
                    dst,
                    rows,
                    nff,
                    act,
                    swiglu_clamp,
                } => {
                    assert!(
                        swiglu_clamp.is_none() || !matches!(act, Activation::Sigmoid),
                        "cpu Op::GatedActFused: swiglu_clamp is defined for the gated SiLU/GELU \
                         forms only (llama.cpp clamps in its LLM_FFN_SILU arm); got {act:?}"
                    );
                    // Combined [rows, 2*nff] gate|up buffer: gate half first, up half second. Rows
                    // are independent — spin-pool over rows, bit-identical to the serial version.
                    let (rows, nff) = (rows as usize, nff as usize);
                    let gus = &vals[gu.0 as usize];
                    let mut out = vec![0f32; rows * nff];
                    self.pool().for_chunks_mut(&mut out, nff, 1, &|r, orow| {
                        let gb = r * 2 * nff;
                        for i in 0..nff {
                            orow[i] =
                                gated_act_fn(act, swiglu_clamp, gus[gb + i], gus[gb + nff + i]);
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::Add { a, b, dst, n } => {
                    let n = n as usize;
                    // Elementwise with no cross-element dependency — chunked spin-pool, bit-
                    // identical. (The oldest form CLONED the whole `a` vector, then added serially:
                    // a ~0.7 MiB memcpy + a one-thread loop per Add while 31 threads slept.)
                    let av = &vals[a.0 as usize];
                    let bv = &vals[b.0 as usize];
                    let mut out = vec![0f32; n];
                    self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
                        let base = c * 4096;
                        for (i, o) in oc.iter_mut().enumerate() {
                            *o = av[base + i] + bv[base + i];
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                // Broadcast bias: add the length-`n` `bias` to each of `rows` rows (Qwen2 q/k/v).
                Op::AddBias {
                    x,
                    bias,
                    dst,
                    rows,
                    n,
                } => {
                    let (rows, n) = (rows as usize, n as usize);
                    let xs = &vals[x.0 as usize];
                    let bv = weight(bias); // bias is a bound weight, not an activation
                                           // Rows independent — spin-pool over rows, bit-identical (no whole-input clone).
                    let mut out = vec![0f32; rows * n];
                    self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
                        for (c, o) in orow.iter_mut().enumerate() {
                            *o = xs[r * n + c] + bv[c];
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::Scale { x, dst, s, n } => {
                    let n = n as usize;
                    let xs = &vals[x.0 as usize];
                    // Elementwise — chunked spin-pool, bit-identical (no whole-input clone).
                    let mut out = vec![0f32; n];
                    self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
                        let base = c * 4096;
                        for (i, o) in oc.iter_mut().enumerate() {
                            *o = xs[base + i] * s;
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::Silu { x, dst, n, scale } => {
                    let xs = &vals[x.0 as usize];
                    let mut out = vec![0f32; n as usize];
                    self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
                        let base = c * 4096;
                        for (i, o) in oc.iter_mut().enumerate() {
                            let v = xs[base + i] * scale;
                            *o = v / (1.0 + (-v).exp());
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::QwenHcDownInject { .. } => {
                    return Err(Error::Unsupported(
                        "CPU QwenHcDownInject is a Vulkan-only launch fusion".into(),
                    ));
                }
                Op::Gelu {
                    x,
                    dst,
                    rows,
                    cols,
                    approximate,
                } => {
                    let n = (rows * cols) as usize;
                    let xs = &vals[x.0 as usize];
                    let c = (2.0 / std::f32::consts::PI).sqrt();
                    let mut out = vec![0.0; n];
                    self.pool()
                        .for_chunks_mut(&mut out, 4096, 4, &|chunk, dst| {
                            let base = chunk * 4096;
                            for (i, value) in dst.iter_mut().enumerate() {
                                let x = xs[base + i];
                                let inner = c * (x + 0.044715 * x * x * x);
                                *value = if approximate {
                                    0.5 * x * (1.0 + inner.tanh())
                                } else {
                                    let z = x.abs() * std::f32::consts::FRAC_1_SQRT_2;
                                    let t = 1.0 / (1.0 + 0.327_591_1 * z);
                                    let polynomial = (((((1.061_405_4 * t - 1.453_152_1) * t)
                                        + 1.421_413_8)
                                        * t
                                        - 0.284_496_72)
                                        * t
                                        + 0.254_829_6)
                                        * t;
                                    let erfc = polynomial * (-z * z).exp();
                                    if x >= 0.0 {
                                        x * (1.0 - 0.5 * erfc)
                                    } else {
                                        0.5 * x * erfc
                                    }
                                };
                            }
                        });
                    vals[dst.0 as usize] = out;
                }
                Op::QwenHcMix {
                    x,
                    gate,
                    dst,
                    rows,
                    hc,
                    n_embd,
                } => {
                    let (rr, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
                    let xs = &vals[x.0 as usize];
                    let gs = &vals[gate.0 as usize];
                    let mut out = vec![0f32; rr * ne];
                    self.pool().for_chunks_mut(&mut out, ne, 1, &|r, row| {
                        for d in 0..ne {
                            let mut sum = 0.0f32;
                            for h in 0..hc {
                                let i = (r * hc + h) * ne + d;
                                let sig = 1.0 / (1.0 + (-gs[i]).exp());
                                sum += xs[i] * sig;
                            }
                            row[d] = sum / hc as f32;
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::QwenHcNorm {
                    x,
                    norm,
                    dst,
                    rows,
                    hc,
                    n_embd,
                    eps,
                } => {
                    let (rr, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
                    let xs = &vals[x.0 as usize];
                    let ns = weight(norm);
                    let mut out = vec![0.0f32; rr * hc * ne];
                    for rh in 0..rr * hc {
                        let base = rh * ne;
                        let sum_sq = xs[base..base + ne]
                            .iter()
                            .map(|value| value * value)
                            .sum::<f32>();
                        let scale = (sum_sq / ne as f32 + eps).sqrt().recip();
                        let norm_base = (rh % hc) * ne;
                        for d in 0..ne {
                            out[base + d] = xs[base + d] * scale * ns[norm_base + d];
                        }
                    }
                    vals[dst.0 as usize] = out;
                }
                Op::QwenHcInject {
                    residual,
                    block,
                    gate,
                    dst,
                    rows,
                    hc,
                    n_embd,
                } => {
                    let (rr, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
                    let rs = &vals[residual.0 as usize];
                    let bs = &vals[block.0 as usize];
                    let gs = &vals[gate.0 as usize];
                    let mut out = vec![0f32; rr * hc * ne];
                    self.pool().for_chunks_mut(&mut out, ne, 1, &|rh, row| {
                        let r = rh / hc;
                        let h = rh % hc;
                        let scale = 2.0 / (1.0 + (-(gs[r * hc + h] / hc as f32)).exp());
                        let base = rh * ne;
                        for d in 0..ne {
                            row[d] = rs[base + d] + bs[r * ne + d] * scale;
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::QwenHcInjectNorm {
                    residual,
                    block,
                    gate,
                    norm,
                    residual_dst,
                    normed_dst,
                    rows,
                    hc,
                    n_embd,
                    eps,
                } => {
                    let (rr, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
                    let rs = &vals[residual.0 as usize];
                    let bs = &vals[block.0 as usize];
                    let gs = &vals[gate.0 as usize];
                    let ns = weight(norm);
                    let mut injected = vec![0.0f32; rr * hc * ne];
                    let mut normed = vec![0.0f32; rr * hc * ne];
                    for r in 0..rr {
                        for h in 0..hc {
                            let base = (r * hc + h) * ne;
                            let scale = 2.0 / (1.0 + (-(gs[r * hc + h] / hc as f32)).exp());
                            let mut sum_sq = 0.0f32;
                            for d in 0..ne {
                                let value = rs[base + d] + bs[r * ne + d] * scale;
                                injected[base + d] = value;
                                sum_sq += value * value;
                            }
                            let rms = (sum_sq / ne as f32 + eps).sqrt().recip();
                            for d in 0..ne {
                                normed[base + d] = injected[base + d] * rms * ns[h * ne + d];
                            }
                        }
                    }
                    vals[residual_dst.0 as usize] = injected;
                    vals[normed_dst.0 as usize] = normed;
                }
                Op::NormalizedLookupInject {
                    x,
                    kv,
                    weight,
                    token_mask,
                    invert_mask,
                    dst,
                    rows,
                    hc,
                    dim,
                    eps,
                } => {
                    let (rows, hc, dim) = (rows as usize, hc as usize, dim as usize);
                    let xs = dense_cpu_operand(g, bindings, &vals, x)?;
                    let keys = dense_cpu_operand(g, bindings, &vals, kv)?;
                    let w = dense_cpu_operand(g, bindings, &vals, weight)?;
                    let mut output = xs.to_vec();
                    for row in 0..rows {
                        for stream in 0..hc {
                            if token_mask
                                .is_some_and(|id| (vals[id.0 as usize][row] == 0.) != invert_mask)
                            {
                                continue;
                            }
                            let base = (row * hc + stream) * dim;
                            let keybase = (row * (hc + 1) + stream) * dim;
                            let (mut xx, mut kk, mut dot) = (0f32, 0f32, 0f32);
                            for i in 0..dim {
                                let x = xs[base + i];
                                let k = keys[keybase + i];
                                xx += x * x;
                                kk += k * k;
                                dot += x * k * w[stream * dim + i];
                            }
                            dot *= (xx / dim as f32 + eps).sqrt().recip()
                                * (kk / dim as f32 + eps).sqrt().recip()
                                * (dim as f32).sqrt().recip();
                            let root = dot.abs().max(1e-6).sqrt().copysign(dot);
                            let gate = 1. / (1. + (-root).exp());
                            for i in 0..dim {
                                output[base + i] += gate * keys[(row * (hc + 1) + hc) * dim + i];
                            }
                        }
                    }
                    vals[dst.0 as usize] = output;
                }
                Op::QwenPleGate {
                    key,
                    query,
                    value,
                    dst,
                    rows,
                    hc,
                    n_embd,
                } => {
                    let (rr, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
                    let ks = &vals[key.0 as usize];
                    let qs = &vals[query.0 as usize];
                    let vs = &vals[value.0 as usize];
                    let mut out = vec![0f32; rr * hc * ne];
                    self.pool().for_chunks_mut(&mut out, ne, 1, &|rh, row| {
                        let r = rh / hc;
                        let base = rh * ne;
                        let mut dot = 0.0f32;
                        for d in 0..ne {
                            dot += ks[base + d] * qs[base + d];
                        }
                        let score = dot / (ne as f32).sqrt();
                        let signed = if score > 0.0 {
                            score.abs().max(1e-6).sqrt()
                        } else if score < 0.0 {
                            -score.abs().max(1e-6).sqrt()
                        } else {
                            0.0
                        };
                        let scale = 1.0 / (1.0 + (-signed).exp());
                        for d in 0..ne {
                            row[d] = vs[r * ne + d] * scale;
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                // Broadcast multiply: the length-`n` `vec` scales every one of `rows` rows
                // (diffusion-gemma's router input scale — the multiplicative twin of `AddBias`).
                Op::MulVec {
                    x,
                    vec: vecid,
                    dst,
                    rows,
                    n,
                } => {
                    let (rows, n) = (rows as usize, n as usize);
                    let xs = &vals[x.0 as usize];
                    let vv = weight(vecid); // vec is a bound weight, not an activation
                                            // Rows independent — spin-pool over rows, bit-identical (no whole-input clone).
                    let mut out = vec![0f32; rows * n];
                    self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
                        for (c, o) in orow.iter_mut().enumerate() {
                            *o = xs[r * n + c] * vv[c];
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::HeadwiseSigmoidMul {
                    x,
                    gate,
                    dst,
                    rows,
                    n_head,
                    head_dim,
                } => {
                    let (rr, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
                    let xs = vals[x.0 as usize].clone();
                    let gs = vals[gate.0 as usize].clone();
                    let mut out = vec![0.0f32; rr * nh * hd];
                    for r in 0..rr {
                        for h in 0..nh {
                            let sig = 1.0 / (1.0 + (-gs[r * nh + h]).exp());
                            let base = (r * nh + h) * hd;
                            for d in 0..hd {
                                out[base + d] = xs[base + d] * sig;
                            }
                        }
                    }
                    vals[dst.0 as usize] = out;
                }
                // qwen35moe shared-expert combine: `moe` (routed-MoE output) + sigmoid(`gate[r]`) *
                // `shexp` (the shared expert's own dense FFN output), row-broadcast — see the
                // `Op::MoeSharedExpertAdd` doc. Rows independent — spin-pool over rows, mirrors
                // `Op::MulVec` above (bit-identical, no whole-input clone).
                Op::MoeSharedExpertAdd {
                    moe,
                    shexp,
                    gate,
                    dst,
                    rows,
                    n,
                } => {
                    let (rows, n) = (rows as usize, n as usize);
                    let mv = &vals[moe.0 as usize];
                    let sv = &vals[shexp.0 as usize];
                    let gv = &vals[gate.0 as usize]; // [rows] raw pre-sigmoid logits
                    let mut out = vec![0f32; rows * n];
                    self.pool().for_chunks_mut(&mut out, n, 1, &|r, orow| {
                        let g = 1.0 / (1.0 + (-gv[r]).exp());
                        for (c, o) in orow.iter_mut().enumerate() {
                            *o = mv[r * n + c] + g * sv[r * n + c];
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::Softcap { x, dst, cap, n } => {
                    let n = n as usize;
                    let xs = &vals[x.0 as usize];
                    // Pure elementwise map (no cross-element dependency) — safe to fan out over
                    // rayon with ZERO numeric change. At the lm_head's shape (256 rows × 262144
                    // vocab = ~67M `tanh` calls) this was the single most expensive scalar loop in
                    // the interpreter outside `Op::Linear`/`Op::MoeFfn`.
                    // Chunked (not per-element zip — 67M one-element items is pure plumbing).
                    let mut out = vec![0f32; n];
                    self.pool().for_chunks_mut(&mut out, 4096, 4, &|c, oc| {
                        let base = c * 4096;
                        for (i, o) in oc.iter_mut().enumerate() {
                            *o = cap * (xs[base + i] / cap).tanh();
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::EmbedGather {
                    ids,
                    table,
                    dst,
                    rows,
                    ne,
                    scale,
                } => {
                    // Dequantize the selected rows straight from the raw (mmap'd) table bytes —
                    // identical math to the load-time dequant that used to build the host f32
                    // table, so outputs are bit-equal to the old host-embed path.
                    let (rows, ne) = (rows as usize, ne as usize);
                    let buf = bindings.get(table).expect("cpu backend: unbound Weight");
                    let bytes = cpu_buf(buf).read();
                    let dt = g.desc(table).dtype;
                    let total_rows = g.desc(table).numel() / ne;
                    let bpr = bytes.len() / total_rows;
                    let ids_v = vals[ids.0 as usize].clone();
                    let mut out = vec![0f32; rows * ne];
                    for r in 0..rows {
                        let tok = ids_v[r] as usize;
                        let row = bytes_to_f32(&bytes[tok * bpr..(tok + 1) * bpr], dt);
                        for (o, v) in out[r * ne..(r + 1) * ne].iter_mut().zip(&row) {
                            *o = v * scale;
                        }
                    }
                    vals[dst.0 as usize] = out;
                }
                Op::GatherI32 {
                    ids,
                    table,
                    dst,
                    rows,
                    ne,
                } => {
                    // `ggml_get_rows` on an I32 table: values are copied, never dequantized. Both
                    // `ids` and `dst` are I32 handles, which this interpreter carries as f32-widened
                    // plain integers (`bytes_to_f32`'s I32 arm) — the same representation
                    // `Op::MoeFfn::expert_ids` reads back.
                    let (rows, ne) = (rows as usize, ne as usize);
                    let buf = bindings.get(table).expect("cpu backend: unbound Weight");
                    let dt = g.desc(table).dtype;
                    assert_eq!(
                        dt,
                        DType::I32,
                        "cpu Op::GatherI32: the table must be an I32 tensor"
                    );
                    // Widen only the ROWS asked for, straight out of the raw (mmap'd) table bytes
                    // — same shape as `Op::EmbedGather` above, and for the same reason: the whole
                    // table is `n_expert_used * n_vocab` entries and converting all of it per op
                    // would allocate megabytes per token to read a handful of integers.
                    let bytes = cpu_buf(buf).read();
                    let bpr = ne * 4; // I32, one row of `ne`
                    let ids_v = vals[ids.0 as usize].clone();
                    let mut out = vec![0f32; rows * ne];
                    for r in 0..rows {
                        let tok = ids_v[r] as usize;
                        assert!(
                            (tok + 1) * bpr <= bytes.len(),
                            "cpu Op::GatherI32: id {tok} is past the {} rows of the table",
                            bytes.len() / bpr
                        );
                        let row = bytes_to_f32(&bytes[tok * bpr..(tok + 1) * bpr], dt);
                        out[r * ne..(r + 1) * ne].copy_from_slice(&row);
                    }
                    vals[dst.0 as usize] = out;
                }
                Op::SamplingPenalty {
                    x,
                    counts,
                    control,
                    n,
                    rows,
                } => {
                    let n = n as usize;
                    for row in 0..rows as usize {
                        let p = &vals[control.0 as usize][row * 4..row * 4 + 4];
                        let (presence, frequency, previous, base) =
                            (p[0], p[1], p[2].to_bits(), p[3].to_bits() as usize * n);
                        for token in 0..n {
                            let count = &mut vals[counts.0 as usize][base + token];
                            if token == previous as usize {
                                *count += 1.0;
                            }
                            let count = *count;
                            if count > 0.0 {
                                vals[x.0 as usize][row * n + token] -= presence + frequency * count;
                            }
                        }
                    }
                }
                Op::Sample {
                    x,
                    u,
                    dst,
                    n,
                    rows,
                    top_k,
                    temp,
                    top_p,
                } => {
                    // Device-side stochastic sampling — see `sample_token` (top_k == 0 = no
                    // truncation; the uniform draw is factored out into the 1-float `u` input).
                    let n = n as usize;
                    let mut out = Vec::with_capacity(rows as usize);
                    for row in 0..rows as usize {
                        let logits = &vals[x.0 as usize][row * n..(row + 1) * n];
                        let uu = vals[u.0 as usize][row];
                        let tok = sample_token(logits, uu, top_k as usize, temp, top_p);
                        out.push(f32::from_bits(tok));
                    }
                    vals[dst.0 as usize] = out;
                }
                Op::Argmax { x, dst, n, rows } => {
                    // Greedy device-side sampling: strict `>` keeps the lowest index on ties —
                    // identical to the host sampler's argmax (per row). Each id is stored as a
                    // u32 bit-pattern in the f32 slot (the graph's only tensor dtype). rows == 1
                    // is the decode loop; rows > 1 is the MTP verify accept (issue #31).
                    let n = n as usize;
                    let mut out = Vec::with_capacity(rows as usize);
                    for r in 0..rows as usize {
                        let xs = &vals[x.0 as usize][r * n..(r + 1) * n];
                        let mut best = f32::NEG_INFINITY;
                        let mut bi = 0u32;
                        for (i, &v) in xs.iter().enumerate() {
                            if v > best {
                                best = v;
                                bi = i as u32;
                            }
                        }
                        out.push(f32::from_bits(bi));
                    }
                    vals[dst.0 as usize] = out;
                }
                Op::ArgmaxProb {
                    x,
                    dst_id,
                    dst_prob,
                    n,
                } => {
                    // Exact reference: this MUST match `infr_llama::mtp::top1_softmax` bit-for-bit
                    // (same strict-`>` argmax scan, then the SAME left-to-right `sum_j
                    // exp(x[j]-max)` accumulation order) — the CPU backend is the golden oracle the
                    // GPU two-stage reduction is checked against (`mtp_head_cpu_vulkan_parity`).
                    let n = n as usize;
                    let xs = &vals[x.0 as usize][0..n];
                    let mut best = f32::NEG_INFINITY;
                    let mut bi = 0u32;
                    for (i, &v) in xs.iter().enumerate() {
                        if v > best {
                            best = v;
                            bi = i as u32;
                        }
                    }
                    let z: f32 = xs.iter().map(|&v| (v - best).exp()).sum();
                    vals[dst_id.0 as usize] = vec![f32::from_bits(bi)];
                    vals[dst_prob.0 as usize] = vec![1.0 / z];
                }
                Op::Copy {
                    src,
                    src_off,
                    dst,
                    dst_off,
                    n,
                } => {
                    let (so, dof, n) = (src_off as usize, dst_off as usize, n as usize);
                    if src.0 == dst.0 {
                        // Aliasing copy within one tensor: a temp is required (can't borrow the
                        // same Vec mutably and immutably). Clone only the read window.
                        let s = vals[src.0 as usize][so..so + n].to_vec();
                        vals[dst.0 as usize][dof..dof + n].copy_from_slice(&s);
                    } else {
                        let (s, d) = borrow_two_mut(&mut vals, src.0 as usize, dst.0 as usize);
                        d[dof..dof + n].copy_from_slice(&s[so..so + n]);
                    }
                }
                Op::CopyStrided {
                    src,
                    src_off,
                    src_stride,
                    dst,
                    dst_off,
                    dst_stride,
                    rows,
                    n,
                } => {
                    let (so, ss, dof, ds, n) = (
                        src_off as usize,
                        src_stride as usize,
                        dst_off as usize,
                        dst_stride as usize,
                        n as usize,
                    );
                    if src.0 == dst.0 {
                        // Aliasing strided copy: clone the source rows (can't hold &s and &mut d on
                        // one Vec). Rare — kept correct rather than fast.
                        let s = vals[src.0 as usize].clone();
                        let d = &mut vals[dst.0 as usize];
                        for r in 0..rows as usize {
                            d[dof + r * ds..dof + r * ds + n]
                                .copy_from_slice(&s[so + r * ss..so + r * ss + n]);
                        }
                    } else {
                        let (s, d) = borrow_two_mut(&mut vals, src.0 as usize, dst.0 as usize);
                        for r in 0..rows as usize {
                            d[dof + r * ds..dof + r * ds + n]
                                .copy_from_slice(&s[so + r * ss..so + r * ss + n]);
                        }
                    }
                }
                Op::MoeFfn {
                    x,
                    router_x,
                    router,
                    gate_exps,
                    up_exps,
                    down_exps,
                    down_scale,
                    fused_gate_up,
                    dst,
                    ne,
                    n_expert,
                    n_used,
                    n_ff_exp,
                    scale,
                    act,
                    gating,
                    norm_w,
                    weight_before,
                    ep_band: _, // EP is a Vulkan-only path; the CPU reference always runs full-expert
                    exp_probs_b,
                    n_expert_groups,
                    n_expert_groups_used,
                    expert_ids,
                    swiglu_clamp,
                } => {
                    // `weight_before` folds the routing weight into gate/up BEFORE the activation,
                    // so a clamp alongside it would clamp the weighted values — a combination no
                    // reference defines (llama4 has no clamp, V4 has no weight_before).
                    assert!(
                        swiglu_clamp.is_none()
                            || (!matches!(act, Activation::Sigmoid) && !weight_before),
                        "cpu Op::MoeFfn: swiglu_clamp is defined for the gated SiLU/GELU forms \
                         with output-side weighting only (llama.cpp clamps in its LLM_FFN_SILU \
                         arm); got act={act:?} weight_before={weight_before}"
                    );
                    // Hash routing supplies the selection outright, so the two SELECTION-only
                    // inputs have nothing left to act on — llama.cpp nulls `exp_probs_b` on a hash
                    // layer for exactly this reason. Refuse rather than ignore them silently.
                    assert!(
                        expert_ids.is_none() || (exp_probs_b.is_none() && n_expert_groups <= 1),
                        "cpu Op::MoeFfn: expert_ids (hash routing) supplies the selection, so \
                         exp_probs_b (bias: {}) and group routing (groups: {n_expert_groups}) \
                         have nothing to select — they must be absent",
                        exp_probs_b.is_some(),
                    );
                    let (ne, n_expert, n_used, nffx) = (
                        ne as usize,
                        n_expert as usize,
                        n_used as usize,
                        n_ff_exp as usize,
                    );
                    let xs = vals[x.0 as usize].clone();
                    // `router_x` is usually the SAME tensor as `x` (qwen3moe); diffusion-gemma binds
                    // a differently-normalized row (see the `Op::MoeFfn` doc). Clone independently —
                    // it may legitimately be a different handle with its own row layout.
                    let rxs = vals[router_x.0 as usize].clone();
                    // `x` may hold several rows (the seam's batched prefill): route + run the
                    // expert FFN independently per row — the reference semantics for the GPU
                    // adapter's GPU-routed batched form.
                    let rows = xs.len() / ne;
                    let rbuf = bindings.get(router).expect("cpu backend: unbound router");
                    let gbuf = bindings
                        .get(gate_exps)
                        .expect("cpu backend: unbound gate_exps");
                    let dbuf = bindings
                        .get(down_exps)
                        .expect("cpu backend: unbound down_exps");
                    let rbytes = cpu_buf(rbuf).read();
                    let gb = cpu_buf(gbuf).read();
                    let db = cpu_buf(dbuf).read();
                    let rdt = g.desc(router).dtype;
                    let gdt = g.desc(gate_exps).dtype;
                    let ddt = g.desc(down_exps).dtype;
                    // Fused: `gate_exps` holds BOTH roles ([ne, 2*n_ff_exp, n_expert], gate rows
                    // first); split gets its own separate up_exps/up buffer.
                    let (ub, udt) = if fused_gate_up {
                        (None, gdt)
                    } else {
                        let ubuf = bindings.get(up_exps).expect("cpu backend: unbound up_exps");
                        (Some(cpu_buf(ubuf).read()), g.desc(up_exps).dtype)
                    };
                    let gst = gb.len() / n_expert;
                    let ust = ub.as_ref().map(|b| b.len() / n_expert);
                    let dst_ = db.len() / n_expert;
                    let dscale = down_scale.map(&weight); // per-expert scale [n_expert], if any

                    // ── Router: ONE batched matvec over every row (router_x is tiny — [n_expert, ne]
                    // — so this alone replaces what used to be `rows` separate re-dequants of it),
                    // then a per-row softmax + top-`n_used` selection (independent per row, so
                    // parallel over rows is safe).
                    // Whole-call gate — see expert_matvec_batch's param doc. REFERENCE mode
                    // (`CpuBackend::reference`) forces every bank onto `ActsKind::Raw`, i.e. the
                    // f32-activation path decode (rows == 1) already takes, so an oracle run has
                    // no int8-activation error anywhere.
                    let int8_ok = rows >= 2 && !reference;
                    let pool = self.pool();
                    // Router GEMM on the pool: serial it was 12-20ms/layer at 512 rows (134M MAC)
                    // — long enough that spinning pool workers SMT-throttled it, which is where
                    // qwen3moe's phase-3 prefill regression hid (per-op MoeFfn time had IMPROVED).
                    let logits_all: Vec<f32> = {
                        let r_kind = expert_acts_kind(rdt, ne, int8_ok);
                        let rq8: Vec<Q8> = if r_kind == ActsKind::Super {
                            pool.collect(rows, &|r| quantize_q8(&rxs[r * ne..r * ne + ne]))
                        } else {
                            Vec::new()
                        };
                        let rq832: Vec<Q8x32> = if r_kind == ActsKind::Blk32 {
                            pool.collect(rows, &|r| quantize_q8_32(&rxs[r * ne..r * ne + ne]))
                        } else {
                            Vec::new()
                        };
                        let racts = match r_kind {
                            ActsKind::Super => ExpertActs::Super(&rq8),
                            ActsKind::Blk32 => ExpertActs::Blk32(&rq832),
                            ActsKind::Raw => ExpertActs::Raw(&rxs),
                        };
                        let mut lt = vec![0f32; n_expert * rows]; // o-major
                        pool.for_chunks_mut(&mut lt, 8 * rows, 1, &|c, dst| {
                            let o0 = c * 8;
                            let o1 = (o0 + 8).min(n_expert);
                            expert_gemm_range(
                                &rbytes, rdt, ne, n_expert, &racts, None, o0, o1, dst,
                            );
                        });
                        let mut logits = vec![0f32; rows * n_expert];
                        pool.for_chunks_mut(&mut logits, n_expert, 4, &|r, lrow| {
                            for (o, dst) in lrow.iter_mut().enumerate() {
                                *dst = lt[o * rows + r];
                            }
                        });
                        logits
                    };
                    struct RouteRow {
                        /// Selected experts, sorted by DESCENDING router prob — the same order the
                        /// original per-row loop accumulated in. On a HASH-routed layer these are
                        /// the supplied ids in their table order instead (nothing sorts them).
                        idx: Vec<usize>,
                        /// Final per-expert weight (renormalized top-k prob × `scale`), aligned to `idx`.
                        w: Vec<f32>,
                    }
                    // DeepSeek V4 hash routing: the selection arrives as an already-gathered
                    // `[rows, n_used]` I32 tensor, widened to f32 by `bytes_to_f32` like every
                    // other integer input, so every selection step below is SKIPPED, not computed
                    // and overwritten. The router GEMM above still ran: llama.cpp's `build_moe_ffn`
                    // takes the routing WEIGHTS from `ggml_get_rows(probs, selected_experts)` even
                    // when the ids are supplied, so the probs are still needed.
                    let hash_ids: Option<Vec<f32>> = expert_ids.map(|id| {
                        let v = vals[id.0 as usize].clone();
                        assert!(
                            v.len() >= rows * n_used,
                            "cpu Op::MoeFfn: expert_ids holds {} slots but the op routes {rows} \
                             rows × {n_used} experts",
                            v.len(),
                        );
                        v
                    });
                    let route_bias = exp_probs_b.map(|id| {
                        if matches!(g.kind(id), TensorKind::Weight) {
                            weight(id)
                        } else {
                            Arc::new(vals[id.0 as usize].clone())
                        }
                    });
                    let row_bias = exp_probs_b.is_some_and(|id| {
                        g.desc(id).shape.len() == 2 && g.desc(id).numel() == rows * n_expert
                    });
                    let routes: Vec<RouteRow> = pool.collect(rows, &|r| {
                        let logits = &logits_all[r * n_expert..r * n_expert + n_expert];
                        // Router probabilities: softmax over all experts (qwen3moe/…) or a per-expert
                        // sigmoid (llama4). Both are monotone in the logit, so the top-`n_used`
                        // selection is identical either way (llama4 selects by raw logits — same set).
                        let probs: Vec<f32> = match gating {
                            MoeGating::Softmax => {
                                let maxl = logits.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                                let mut p: Vec<f32> =
                                    logits.iter().map(|&v| (v - maxl).exp()).collect();
                                let psum: f32 = p.iter().sum();
                                for v in p.iter_mut() {
                                    *v /= psum;
                                }
                                p
                            }
                            MoeGating::Sigmoid => {
                                logits.iter().map(|&v| 1.0 / (1.0 + (-v).exp())).collect()
                            }
                            MoeGating::SqrtSoftplus => {
                                // sqrt(softplus(x)) = sqrt(ln(1 + exp(x))). Monotone like sigmoid;
                                // top-k-by-logit picks the same set.
                                logits
                                    .iter()
                                    .map(|&v| {
                                        let sp = if v > 20.0 {
                                            v
                                        } else {
                                            (1.0_f32 + v.exp()).ln()
                                        };
                                        sp.sqrt()
                                    })
                                    .collect()
                            }
                        };
                        let idx: Vec<usize> = if let Some(hids) = &hash_ids {
                            // Hash-routed (V4): the token's table row IS the selection. Everything
                            // the `else` branch computes — the biased copy, the group scores, the
                            // sort — exists only to RANK experts, so on this path none of it runs
                            // at all rather than running and being overwritten.
                            (0..n_used)
                                .map(|k| {
                                    let e = hids[r * n_used + k] as usize;
                                    assert!(
                                        e < n_expert,
                                        "cpu Op::MoeFfn: hash-routed expert id {e} at (row {r}, \
                                         slot {k}) is past n_expert {n_expert} — the ids did not \
                                         come from a matching ffn_gate_tid2eid table"
                                    );
                                    e
                                })
                                .collect()
                        } else {
                            // DeepSeek V2+: router bias for SELECTION only — add to a copy used for
                            // top-k selection; original probs still used for per-expert weights.
                            let mut sel_probs: Vec<f32> = if let Some(epb_w) = &route_bias {
                                let bias_start = if row_bias { r * n_expert } else { 0 };
                                probs
                                    .iter()
                                    .enumerate()
                                    .map(|(e, &p)| p + epb_w[bias_start + e])
                                    .collect()
                            } else {
                                probs.clone()
                            };
                            // DeepSeek V3+: group-limited routing — per-group top-2, top groups,
                            // mask the rest to -inf (matching llama.cpp `build_moe_ffn`).
                            if n_expert_groups > 1 && n_expert_groups_used > 0 {
                                let n_exp_per_group = n_expert / n_expert_groups as usize;
                                let ng = n_expert_groups as usize;
                                let ng_used = n_expert_groups_used as usize;
                                // Compute per-group score: sum of top-2 within each group.
                                let mut gscores = vec![f32::NEG_INFINITY; ng];
                                for g in 0..ng {
                                    let base = g * n_exp_per_group;
                                    let mut best = [f32::NEG_INFINITY; 2];
                                    for &s in &sel_probs[base..base + n_exp_per_group] {
                                        if s > best[0] {
                                            best[1] = best[0];
                                            best[0] = s;
                                        } else if s > best[1] {
                                            best[1] = s;
                                        }
                                    }
                                    gscores[g] = best[0] + best[1];
                                }
                                // Top ng_used groups by score.
                                let mut gidx: Vec<usize> = (0..ng).collect();
                                gidx.sort_by(|&a, &b| gscores[b].partial_cmp(&gscores[a]).unwrap());
                                gidx.truncate(ng_used);
                                // Mask non-chosen groups to -inf.
                                let mut chosen = vec![false; ng];
                                for &g in &gidx {
                                    chosen[g] = true;
                                }
                                for g in 0..ng {
                                    if !chosen[g] {
                                        for s in sel_probs
                                            [g * n_exp_per_group..(g + 1) * n_exp_per_group]
                                            .iter_mut()
                                        {
                                            *s = f32::NEG_INFINITY;
                                        }
                                    }
                                }
                            }
                            let mut idx: Vec<usize> = (0..n_expert).collect();
                            idx.sort_by(|&a, &b| sel_probs[b].partial_cmp(&sel_probs[a]).unwrap());
                            idx.truncate(n_used);
                            idx
                        };
                        // `norm_w`: renormalize the selected weights to sum to 1 before scaling
                        // (softmax MoE); llama4 uses the raw sigmoid prob × scale (no renorm).
                        // Hash routing changes nothing here — llama.cpp reads the weights out of
                        // the same unbiased `probs` at the selected ids on either path.
                        let w: Vec<f32> = if norm_w {
                            let wsum: f32 = idx.iter().map(|&e| probs[e]).sum::<f32>().max(1e-20);
                            idx.iter().map(|&e| probs[e] / wsum * scale).collect()
                        } else {
                            idx.iter().map(|&e| probs[e] * scale).collect()
                        };
                        RouteRow { idx, w }
                    });

                    // ── Phase 3 (threadpool restructure): the per-expert rayon fan-out became a
                    // STAGED pipeline of flat task lists on the spin-pool — the same design the
                    // Vulkan backend's single-dispatch-per-stage batched MoE uses. Work is
                    // reordered, never re-derived: every kernel sees the same bytes in the same
                    // per-output order as the old per-expert calls, so outputs stay bit-identical
                    // (the (row, rank) bookkeeping below replays the original per-row summation
                    // order exactly like the old `row_slots` scatter did).
                    //
                    // pair = one (row → expert) routing, grouped contiguously by expert:
                    let mut buckets: Vec<(usize, usize, usize)> = Vec::new(); // (expert, p0, count)
                    let mut pair_row: Vec<usize> = Vec::new();
                    let mut pair_bucket: Vec<u32> = Vec::new();
                    let mut pair_local: Vec<u32> = Vec::new();
                    // llama4 `weight_before_ffn`: the routing weight per (row→expert) pair, folded
                    // into that pair's gate/up activations (stage C) instead of the output (stage E).
                    let mut pair_w: Vec<f32> = Vec::new();
                    // slot_pair[r][rank] = flat pair index — stage E's replay map.
                    let mut slot_pair: Vec<Vec<usize>> = routes
                        .iter()
                        .map(|rr| vec![usize::MAX; rr.idx.len()])
                        .collect();
                    {
                        let mut expert_tasks: Vec<Vec<(usize, usize)>> = vec![Vec::new(); n_expert];
                        for (r, rr) in routes.iter().enumerate() {
                            for (rank, &e) in rr.idx.iter().enumerate() {
                                expert_tasks[e].push((r, rank));
                            }
                        }
                        for (e, tasks) in expert_tasks.iter().enumerate() {
                            if tasks.is_empty() {
                                continue;
                            }
                            let p0 = pair_row.len();
                            for (i, &(r, rank)) in tasks.iter().enumerate() {
                                slot_pair[r][rank] = pair_row.len();
                                pair_row.push(r);
                                pair_bucket.push(buckets.len() as u32);
                                pair_local.push(i as u32);
                                pair_w.push(routes[r].w[rank]);
                            }
                            buckets.push((e, p0, pair_row.len() - p0));
                        }
                    }
                    let n_pairs = pair_row.len();
                    // `debug.moe_counts`: print the REAL per-expert row-count distribution
                    // for this chunk/layer (this CPU interpreter's top-k routing is bit-identical
                    // to the GPU's, so this is a host-side stand-in for reading the GPU's own
                    // counts/offsets buffers without a mid-graph readback). Used to check whether
                    // `matmul_mmq_experts`' BM=32/64 row-tile heuristic (recorder.rs,
                    // MOE_EXPERT_SMALL_TILE_AVG_ROWS) — picked against a MEAN-BALANCED synthetic
                    // distribution — still holds up against real (possibly skewed) routing.
                    // `debug.moe_counts_dump` additionally dumps the raw
                    // per-expert counts array (for feeding into an isolated GPU tile-choice bench,
                    // e.g. `moe_expert_row_tile_bench_real_skew` in infr-vulkan's gemm_bench.rs).
                    if moe_counts {
                        let mut counts = vec![0usize; n_expert];
                        for &(e, _, c) in buckets.iter() {
                            counts[e] = c;
                        }
                        let mut sorted = counts.clone();
                        sorted.sort_unstable();
                        let sum: usize = counts.iter().sum();
                        let max = *sorted.last().unwrap_or(&0);
                        let min = *sorted.first().unwrap_or(&0);
                        let mean = sum as f64 / n_expert as f64;
                        let p50 = sorted[n_expert / 2];
                        let p90 = sorted[(n_expert * 9) / 10];
                        let nz = counts.iter().filter(|&&c| c > 0).count();
                        let buckets_hist = [0usize, 4, 8, 16, 24, 32, 48, 64, usize::MAX];
                        let mut hist = vec![0usize; buckets_hist.len() - 1];
                        for &c in counts.iter() {
                            for w in 0..buckets_hist.len() - 1 {
                                if c >= buckets_hist[w] && c < buckets_hist[w + 1] {
                                    hist[w] += 1;
                                    break;
                                }
                            }
                        }
                        let waste = |bm: usize| -> usize {
                            counts
                                .iter()
                                .map(|&c| c.div_ceil(bm).max(1) * bm - c)
                                .sum::<usize>()
                        };
                        let real_tiles = |bm: usize| -> usize {
                            counts.iter().map(|&c| c.div_ceil(bm)).sum::<usize>()
                        };
                        // per-expert OPTIMAL tile from {16,32,64} (min waste, tie -> larger BM
                        // for fewer real tiles / less fixed per-workgroup overhead):
                        let opt_waste: usize = counts
                            .iter()
                            .map(|&c| {
                                [16usize, 32, 64]
                                    .iter()
                                    .map(|&bm| c.div_ceil(bm).max(1) * bm - c)
                                    .min()
                                    .unwrap()
                            })
                            .sum();
                        tracing::info!(
                            "MOE_COUNTS rows={rows} n_expert={n_expert} n_used={n_used} \
                             n_pairs={n_pairs} nonzero={nz} min={min} max={max} mean={mean:.2} \
                             p50={p50} p90={p90} hist(0-3,4-7,8-15,16-23,24-31,32-47,48-63,64+)={hist:?} \
                             waste16={} waste32={} waste64={} waste_opt={opt_waste} \
                             tiles16={} tiles32={} tiles64={}",
                            waste(16),
                            waste(32),
                            waste(64),
                            real_tiles(16),
                            real_tiles(32),
                            real_tiles(64),
                        );
                        if moe_counts_dump {
                            tracing::info!("MOE_COUNTS_RAW {counts:?}");
                        }
                    }
                    let out_gu = if fused_gate_up { 2 * nffx } else { nffx };
                    // o-major output offsets per bucket for the gate_up / down GEMM stages.
                    let mut gu_off = vec![0usize; buckets.len() + 1];
                    let mut d_off = vec![0usize; buckets.len() + 1];
                    for (b, &(_, _, count)) in buckets.iter().enumerate() {
                        gu_off[b + 1] = gu_off[b] + out_gu * count;
                        d_off[b + 1] = d_off[b] + ne * count;
                    }
                    // 8-aligned o-chunks (64 rows) per bucket — the flat GEMM task list. Dynamic
                    // claiming spreads a straggler expert's chunks over every idle thread, which
                    // replaces both the old per-expert fan-out AND its nested straggler split.
                    let gemm_tasks = |out_f: usize| -> Vec<(u32, u32, u32)> {
                        let mut t = Vec::new();
                        for b in 0..buckets.len() as u32 {
                            let mut o = 0u32;
                            while (o as usize) < out_f {
                                let o1 = (o + 64).min(out_f as u32);
                                t.push((b, o, o1));
                                o = o1;
                            }
                        }
                        t
                    };

                    // ── Stage A: gate/up activations, quantized ONCE per distinct row (the old
                    // per-expert gather re-quantized a row for every expert it routed to), then
                    // cloned per pair so each bucket owns a contiguous slice.
                    let t_a = std::time::Instant::now();
                    let g_kind = expert_acts_kind(gdt, ne, int8_ok);
                    let u_kind = if fused_gate_up {
                        g_kind
                    } else {
                        expert_acts_kind(udt, ne, int8_ok)
                    };
                    let need = |k: ActsKind| g_kind == k || u_kind == k;
                    let q8_pairs: Vec<Q8> = if need(ActsKind::Super) {
                        let q8_rows: Vec<Q8> =
                            pool.collect(rows, &|r| quantize_q8(&xs[r * ne..r * ne + ne]));
                        pool.collect(n_pairs, &|p| q8_rows[pair_row[p]].clone())
                    } else {
                        Vec::new()
                    };
                    let q832_pairs: Vec<Q8x32> = if need(ActsKind::Blk32) {
                        let q_rows: Vec<Q8x32> =
                            pool.collect(rows, &|r| quantize_q8_32(&xs[r * ne..r * ne + ne]));
                        pool.collect(n_pairs, &|p| q_rows[pair_row[p]].clone())
                    } else {
                        Vec::new()
                    };
                    let xin_pairs: Vec<f32> = if need(ActsKind::Raw) {
                        let mut v = vec![0f32; n_pairs * ne];
                        pool.for_chunks_mut(&mut v, ne, 4, &|p, dstrow| {
                            dstrow.copy_from_slice(&xs[pair_row[p] * ne..pair_row[p] * ne + ne]);
                        });
                        v
                    } else {
                        Vec::new()
                    };
                    let acts_for = |k: ActsKind, b: usize| -> ExpertActs {
                        let (_, p0, count) = buckets[b];
                        match k {
                            ActsKind::Super => ExpertActs::Super(&q8_pairs[p0..p0 + count]),
                            ActsKind::Blk32 => ExpertActs::Blk32(&q832_pairs[p0..p0 + count]),
                            ActsKind::Raw => {
                                ExpertActs::Raw(&xin_pairs[p0 * ne..(p0 + count) * ne])
                            }
                        }
                    };
                    let t_gather = t_a.elapsed();

                    // ── Stage B: gate_up GEMMs, o-major per bucket. Cached ilv packs (fused Q4_K
                    // + VNNI only, exactly the old gate) are fetched per bucket up front.
                    let t_b = std::time::Instant::now();
                    #[cfg(target_arch = "x86_64")]
                    let gu_packs: Vec<Option<std::sync::Arc<Q4kPack>>> = {
                        let packable = int8_ok
                            && fused_gate_up
                            && gdt == DType::Q4K
                            && ne.is_multiple_of(256)
                            && (2 * nffx).is_multiple_of(8)
                            && is_x86_feature_detected!("avx512bw")
                            && is_x86_feature_detected!("avx512vnni");
                        if packable {
                            pool.collect(buckets.len(), &|b| {
                                let e = buckets[b].0;
                                // Keyed by the bank buffer's uid + this expert's byte band inside
                                // it, never the slice address — see `repack::PackKey`.
                                Some(self.q4k_pack_for(
                                    (cpu_buf(gbuf).uid, e * gst, gst),
                                    &gb[e * gst..(e + 1) * gst],
                                    ne,
                                    2 * nffx,
                                ))
                            })
                        } else {
                            vec![None; buckets.len()]
                        }
                    };
                    #[cfg(not(target_arch = "x86_64"))]
                    let gu_packs: Vec<Option<std::sync::Arc<Q4kPack>>> = vec![None; buckets.len()];
                    let mut gu_all = vec![0f32; gu_off[buckets.len()]];
                    let mut up_all: Vec<f32> = if fused_gate_up {
                        Vec::new()
                    } else {
                        vec![0f32; gu_off[buckets.len()]]
                    };
                    {
                        let tasks = gemm_tasks(out_gu);
                        let gu_ptr = pool::SendPtr::new(gu_all.as_mut_ptr());
                        pool.run(tasks.len(), &|t| {
                            let (b, o0, o1) = tasks[t];
                            let (b, o0, o1) = (b as usize, o0 as usize, o1 as usize);
                            let (e, _, count) = buckets[b];
                            // SAFETY: (bucket, o-range) slices of gu_all are disjoint per task.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    gu_ptr.get().add(gu_off[b] + o0 * count),
                                    (o1 - o0) * count,
                                )
                            };
                            expert_gemm_range(
                                &gb[e * gst..(e + 1) * gst],
                                gdt,
                                ne,
                                out_gu,
                                &acts_for(g_kind, b),
                                gu_packs[b].as_deref(),
                                o0,
                                o1,
                                dst,
                            );
                        });
                        if !fused_gate_up {
                            let ub = ub.as_ref().expect("split gate/up: up_exps missing");
                            let ust = ust.expect("split gate/up: up stride missing");
                            let up_ptr = pool::SendPtr::new(up_all.as_mut_ptr());
                            pool.run(tasks.len(), &|t| {
                                let (b, o0, o1) = tasks[t];
                                let (b, o0, o1) = (b as usize, o0 as usize, o1 as usize);
                                let (e, _, count) = buckets[b];
                                // SAFETY: disjoint (bucket, o-range) slices, as above.
                                let dst = unsafe {
                                    std::slice::from_raw_parts_mut(
                                        up_ptr.get().add(gu_off[b] + o0 * count),
                                        (o1 - o0) * count,
                                    )
                                };
                                expert_gemm_range(
                                    &ub[e * ust..(e + 1) * ust],
                                    udt,
                                    ne,
                                    nffx,
                                    &acts_for(u_kind, b),
                                    None,
                                    o0,
                                    o1,
                                    dst,
                                );
                            });
                        }
                    }
                    let t_gate_up = t_b.elapsed();

                    // ── Stage C: gated activation per pair (strided o-major reads — the same
                    // values the old un-transpose+split produced), quantized straight into the
                    // representation the DOWN bank's dtype wants.
                    let t_c = std::time::Instant::now();
                    let d_kind = expert_acts_kind(ddt, nffx, int8_ok);
                    let act_row_of = |p: usize| -> Vec<f32> {
                        let b = pair_bucket[p] as usize;
                        let i = pair_local[p] as usize;
                        let count = buckets[b].2;
                        // llama4 weight-before-FFN: scale gate & up by the pair's routing weight
                        // BEFORE the activation. Exact (`gate`/`up` are linear, so `gate(w·x) =
                        // w·gate(x)`): `silu(w·gate)·(w·up)` == applying `w` to the FFN input.
                        let wp = if weight_before { pair_w[p] } else { 1.0 };
                        let mut row = vec![0f32; nffx];
                        if fused_gate_up {
                            let gu = &gu_all[gu_off[b]..gu_off[b] + 2 * nffx * count];
                            for (f, v) in row.iter_mut().enumerate() {
                                *v = gated_act_fn(
                                    act,
                                    swiglu_clamp,
                                    wp * gu[f * count + i],
                                    wp * gu[(nffx + f) * count + i],
                                );
                            }
                        } else {
                            let gt = &gu_all[gu_off[b]..gu_off[b] + nffx * count];
                            let ut = &up_all[gu_off[b]..gu_off[b] + nffx * count];
                            for (f, v) in row.iter_mut().enumerate() {
                                *v = gated_act_fn(
                                    act,
                                    swiglu_clamp,
                                    wp * gt[f * count + i],
                                    wp * ut[f * count + i],
                                );
                            }
                        }
                        row
                    };
                    let (dq8_pairs, dq832_pairs, dact_pairs): (Vec<Q8>, Vec<Q8x32>, Vec<f32>) =
                        match d_kind {
                            ActsKind::Super => (
                                pool.collect(n_pairs, &|p| quantize_q8(&act_row_of(p))),
                                Vec::new(),
                                Vec::new(),
                            ),
                            ActsKind::Blk32 => (
                                Vec::new(),
                                pool.collect(n_pairs, &|p| quantize_q8_32(&act_row_of(p))),
                                Vec::new(),
                            ),
                            ActsKind::Raw => {
                                let mut v = vec![0f32; n_pairs * nffx];
                                pool.for_chunks_mut(&mut v, nffx, 1, &|p, dstrow| {
                                    dstrow.copy_from_slice(&act_row_of(p));
                                });
                                (Vec::new(), Vec::new(), v)
                            }
                        };
                    let dacts_for = |b: usize| -> ExpertActs {
                        let (_, p0, count) = buckets[b];
                        match d_kind {
                            ActsKind::Super => ExpertActs::Super(&dq8_pairs[p0..p0 + count]),
                            ActsKind::Blk32 => ExpertActs::Blk32(&dq832_pairs[p0..p0 + count]),
                            ActsKind::Raw => {
                                ExpertActs::Raw(&dact_pairs[p0 * nffx..(p0 + count) * nffx])
                            }
                        }
                    };
                    let t_act = t_c.elapsed();

                    // ── Stage D: down GEMMs (o-major), then per-pair un-transpose to row-major
                    // with the per-expert `down_scale` folded in (`y = s * raw`, the same
                    // scale-then-weight order the old per-expert loop applied).
                    let t_d = std::time::Instant::now();
                    let mut down_all = vec![0f32; d_off[buckets.len()]];
                    {
                        let tasks = gemm_tasks(ne);
                        let d_ptr = pool::SendPtr::new(down_all.as_mut_ptr());
                        pool.run(tasks.len(), &|t| {
                            let (b, o0, o1) = tasks[t];
                            let (b, o0, o1) = (b as usize, o0 as usize, o1 as usize);
                            let (e, _, count) = buckets[b];
                            // SAFETY: disjoint (bucket, o-range) slices, as above.
                            let dst = unsafe {
                                std::slice::from_raw_parts_mut(
                                    d_ptr.get().add(d_off[b] + o0 * count),
                                    (o1 - o0) * count,
                                )
                            };
                            expert_gemm_range(
                                &db[e * dst_..(e + 1) * dst_],
                                ddt,
                                nffx,
                                ne,
                                &dacts_for(b),
                                None,
                                o0,
                                o1,
                                dst,
                            );
                        });
                    }
                    let mut y_pairs = vec![0f32; n_pairs * ne];
                    pool.for_chunks_mut(&mut y_pairs, ne, 1, &|p, yrow| {
                        let b = pair_bucket[p] as usize;
                        let i = pair_local[p] as usize;
                        let (e, _, count) = buckets[b];
                        let dt_slice = &down_all[d_off[b]..d_off[b] + ne * count];
                        match &dscale {
                            Some(ds) => {
                                let s_e = ds[e];
                                for (d, y) in yrow.iter_mut().enumerate() {
                                    *y = dt_slice[d * count + i] * s_e;
                                }
                            }
                            None => {
                                for (d, y) in yrow.iter_mut().enumerate() {
                                    *y = dt_slice[d * count + i];
                                }
                            }
                        }
                    });
                    let t_down = t_d.elapsed();
                    if prof_ops {
                        let (mut bmin, mut bmax, mut single) = (usize::MAX, 0usize, 0usize);
                        for &(_, _, c) in &buckets {
                            bmin = bmin.min(c);
                            bmax = bmax.max(c);
                            single += (c == 1) as usize;
                        }
                        tracing::info!(
                            "[prof-moe] gather {:.2}ms gate_up {:.2}ms act {:.2}ms down {:.2}ms  bucket[min={},max={}] active={} single={}",
                            t_gather.as_secs_f64() * 1e3,
                            t_gate_up.as_secs_f64() * 1e3,
                            t_act.as_secs_f64() * 1e3,
                            t_down.as_secs_f64() * 1e3,
                            bmin,
                            bmax,
                            buckets.len(),
                            single,
                        );
                    }

                    // ── Stage E: accumulate each row's expert contributions in the SAME order
                    // the original per-row loop used (rank order = idx sorted by descending
                    // router prob) — bit-identical to the old row_slots scatter+accumulate.
                    let mut out = vec![0f32; rows * ne];
                    pool.for_chunks_mut(&mut out, ne, 1, &|r, orow| {
                        let rr = &routes[r];
                        for (rank, &p) in slot_pair[r].iter().enumerate() {
                            debug_assert_ne!(p, usize::MAX);
                            // weight_before already folded the routing weight into stage C.
                            let w_e = if weight_before { 1.0 } else { rr.w[rank] };
                            let y = &y_pairs[p * ne..p * ne + ne];
                            for (o, &yv) in orow.iter_mut().zip(y) {
                                *o += w_e * yv;
                            }
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::Relu { x, dst, n } => {
                    let xs = dense_cpu_operand(g, bindings, &vals, x)?;
                    let mut out = dense_cpu_zeros(n as usize)?;
                    for (o, &v) in out.iter_mut().zip(xs.iter()) {
                        *o = if v <= 0.0 { 0.0 } else { v };
                    }
                    vals[dst.0 as usize] = out;
                }
                Op::DepthwiseConv1d {
                    x,
                    weight,
                    dst,
                    rows,
                    channels,
                    kernel,
                    pad_left,
                    pad_right: _,
                } => {
                    let xs = dense_cpu_operand(g, bindings, &vals, x)?;
                    let ws = dense_cpu_operand(g, bindings, &vals, weight)?;
                    let (rr, cc, kk) = (rows as usize, channels as usize, kernel as usize);
                    let mut out = dense_cpu_zeros(rr * cc)?;
                    // A separate output makes x==dst, weight==dst and x==weight safe.
                    // Widen before adding a tap so row+tap cannot overflow a u32/usize.
                    for t in 0..rr {
                        for ch in 0..cc {
                            let mut acc = 0.0f32;
                            for j in 0..kk {
                                let row = t as i64 + j as i64 - pad_left as i64;
                                if row >= 0 && row < rr as i64 {
                                    acc += xs[row as usize * cc + ch] * ws[ch * kk + j];
                                }
                            }
                            out[t * cc + ch] = acc;
                        }
                    }
                    vals[dst.0 as usize] = out;
                }
                Op::Conv1dSilu {
                    x,
                    weight: w,
                    state,
                    state_trace: _,
                    dst,
                    rows,
                    channels,
                    kernel,
                } => {
                    let (rr, cc, kk) = (rows as usize, channels as usize, kernel as usize);
                    let xs = vals[x.0 as usize].clone(); // [rows, channels]
                    let ws = weight(w); // [channels, kernel] row-major (per-channel kernel)
                                        // Gate (perf only — both paths are bit-identical): only pay the pool spin-up on
                                        // real prefill. Decode (rr==1) and tiny batches keep the serial shift-register
                                        // loop, mirroring the Vulkan/Metal `rr >= (kk-1).max(2)` gate.
                    if rr >= (kk - 1).max(2) {
                        // Parallel path: reformulate over the virtual `[state ‖ x]` sequence so every
                        // output row is independent (see `conv1d_silu`). Snapshot state up front, run
                        // the pool, then write the rebuilt history back.
                        let st = &mut vals[state.0 as usize];
                        let out = conv1d_silu(self.pool(), &xs, &ws, st, rr, cc, kk);
                        vals[dst.0 as usize] = out;
                    } else {
                        let st = &mut vals[state.0 as usize]; // [(kernel-1), channels], oldest row first
                        let mut out = vec![0f32; rr * cc];
                        // Process the rows in sequence, carrying the rolling history across tokens.
                        for t in 0..rr {
                            let xt = &xs[t * cc..t * cc + cc];
                            for ch in 0..cc {
                                // window = [history rows.. , current x]; tap j uses weight[ch*kk + j].
                                let mut acc = 0f32;
                                for j in 0..kk - 1 {
                                    acc += st[j * cc + ch] * ws[ch * kk + j];
                                }
                                acc += xt[ch] * ws[ch * kk + (kk - 1)];
                                out[t * cc + ch] = acc / (1.0 + (-acc).exp()); // silu
                            }
                            // shift history (drop oldest, append raw x).
                            for j in 0..kk.saturating_sub(2) {
                                for ch in 0..cc {
                                    st[j * cc + ch] = st[(j + 1) * cc + ch];
                                }
                            }
                            if kk >= 2 {
                                for ch in 0..cc {
                                    st[(kk - 2) * cc + ch] = xt[ch];
                                }
                            }
                        }
                        vals[dst.0 as usize] = out;
                    }
                }
                Op::DeltaNet {
                    q,
                    k,
                    v,
                    b,
                    a,
                    a_coef,
                    dt_bias,
                    state,
                    state_trace: _,
                    dst,
                    rows,
                    n_vhead,
                    n_khead,
                    head_k,
                    head_v,
                    eps,
                    src_stride,
                    ..
                } => {
                    let (rr, nv, nk, kd, vd) = (
                        rows as usize,
                        n_vhead as usize,
                        n_khead as usize,
                        head_k as usize,
                        head_v as usize,
                    );
                    let qf_raw = vals[q.0 as usize].clone();
                    let src_stride = src_stride as usize;
                    // For strided DeltaNet, q/k/v share one buffer; extract packed arrays. Only
                    // `qf_raw` is read on that path — defer the k/v clones to the non-strided branch
                    // that actually consumes them.
                    let (qf, kf, vf) = if src_stride > 0 {
                        let mut qv = vec![0f32; rr * nk * kd];
                        let mut kv = vec![0f32; rr * nk * kd];
                        let mut vv = vec![0f32; rr * nv * vd];
                        for t in 0..rr {
                            let row = t * src_stride;
                            qv[t * nk * kd..(t + 1) * nk * kd]
                                .copy_from_slice(&qf_raw[row..row + nk * kd]);
                            kv[t * nk * kd..(t + 1) * nk * kd]
                                .copy_from_slice(&qf_raw[row + nk * kd..row + 2 * nk * kd]);
                            vv[t * nv * vd..(t + 1) * nv * vd].copy_from_slice(
                                &qf_raw[row + 2 * nk * kd..row + 2 * nk * kd + nv * vd],
                            );
                        }
                        (qv, kv, vv)
                    } else {
                        let kf_raw = vals[k.0 as usize].clone();
                        let vf_raw = vals[v.0 as usize].clone();
                        (qf_raw, kf_raw, vf_raw)
                    };
                    // [rows, nk*kd], [rows, nk*kd], [rows, nv*vd]
                    let bf = vals[b.0 as usize].clone(); // [rows, nv]
                    let af = vals[a.0 as usize].clone();
                    let acoef = weight(a_coef);
                    let dtb = weight(dt_bias);
                    let st = &mut vals[state.0 as usize]; // [nv, kd, vd]
                                                          // The token scan is inherently sequential (state S carries across tokens), but
                                                          // value heads are fully independent — parallelize the per-head t-scan (see
                                                          // `deltanet_scan`). Bit-identical to the old serial nest: same float ops, order.
                    let out = deltanet_scan(
                        self.pool(),
                        &qf,
                        &kf,
                        &vf,
                        &bf,
                        &af,
                        &acoef,
                        &dtb,
                        st,
                        rr,
                        nv,
                        nk,
                        kd,
                        vd,
                        eps,
                    );
                    vals[dst.0 as usize] = out;
                }
                Op::Kda {
                    qkv,
                    forget,
                    beta,
                    a,
                    dt_bias,
                    state,
                    dst,
                    rows,
                    n_head,
                    head_dim,
                    eps,
                    lower_bound,
                } => {
                    let (rr, nh, hd) = (rows as usize, n_head as usize, head_dim as usize);
                    let inner = nh * hd;
                    let qkv = vals[qkv.0 as usize].clone();
                    let forget = vals[forget.0 as usize].clone();
                    let beta = vals[beta.0 as usize].clone();
                    let a = weight(a);
                    let dt_bias = weight(dt_bias);
                    let st = &mut vals[state.0 as usize];
                    let mut out = vec![0.0f32; rr * inner];
                    let qscale = 1.0 / (hd as f32).sqrt();

                    for t in 0..rr {
                        let row = t * 3 * inner;
                        for h in 0..nh {
                            let hv = h * hd;
                            let qbase = row + hv;
                            let kbase = row + inner + hv;
                            let vbase = row + 2 * inner + hv;
                            let mut qn = 0.0f32;
                            let mut kn = 0.0f32;
                            for k in 0..hd {
                                qn += qkv[qbase + k] * qkv[qbase + k];
                                kn += qkv[kbase + k] * qkv[kbase + k];
                            }
                            let qinv = qscale / (qn + eps).sqrt();
                            let kinv = 1.0 / (kn + eps).sqrt();
                            let b = 1.0 / (1.0 + (-beta[t * nh + h]).exp());
                            let sbase = h * hd * hd;

                            for v in 0..hd {
                                let mut pred = 0.0f32;
                                for k in 0..hd {
                                    let gate =
                                        a[h] * (forget[t * inner + hv + k] + dt_bias[hv + k]);
                                    let log_decay = lower_bound / (1.0 + (-gate).exp());
                                    let si = sbase + k * hd + v;
                                    st[si] *= log_decay.exp();
                                    pred += st[si] * (qkv[kbase + k] * kinv);
                                }
                                let delta = (qkv[vbase + v] - pred) * b;
                                let mut o = 0.0f32;
                                for k in 0..hd {
                                    let kval = qkv[kbase + k] * kinv;
                                    let si = sbase + k * hd + v;
                                    st[si] += kval * delta;
                                    o += st[si] * (qkv[qbase + k] * qinv);
                                }
                                out[t * inner + hv + v] = o;
                            }
                        }
                    }
                    vals[dst.0 as usize] = out;
                }
                Op::Mla {
                    q,
                    k_cache,
                    wk_b,
                    wv_b,
                    dst,
                    rows,
                    kv_len,
                    n_head,
                    q_head_dim,
                    kv_lora_rank,
                    qk_nope_dim,
                    qk_rope_dim,
                    v_head_dim,
                    scale,
                    mask,
                    pos,
                    theta,
                    freq_factors,
                    key_bias,
                } => {
                    let (rows, kv_len, nh, qhd, kv_lora, np, qkr, vhd) = (
                        rows as usize,
                        kv_len as usize,
                        n_head as usize,
                        q_head_dim as usize,
                        kv_lora_rank as usize,
                        qk_nope_dim as usize,
                        qk_rope_dim as usize,
                        v_head_dim as usize,
                    );
                    let key_len = kv_lora + qkr;
                    let qs = &vals[q.0 as usize];
                    // K cache: one key_len-wide row per token. V = first kv_lora columns of same row.
                    let kbuf = bindings.get(k_cache).expect("cpu backend: unbound k_cache");
                    let kguard = cpu_buf(kbuf).read();
                    let cap_rows = g.desc(k_cache).numel() / key_len.max(1);
                    let need = kv_len.min(cap_rows) * key_len;
                    let ks = dequant_cache_prefix(&kguard, g.desc(k_cache).dtype, need);
                    // Weights: wk_b [n_head, kv_lora, qk_nope], wv_b [n_head, kv_lora, v_head].
                    let wk = weight(wk_b);
                    let wv = weight(wv_b);
                    // Masking
                    let (window, canvas_lo) = match mask {
                        AttnMask::Causal => (0usize, None),
                        AttnMask::SlidingWindow(w) => (w, None),
                        AttnMask::Canvas { lo } => (0usize, Some(lo)),
                    };
                    let hf = qkr / 2; // rope pair count
                    let ff = freq_factors.map(|f| vals[f.0 as usize].clone());
                    // deepseek32's top-k score mask `[rows, kv_len]` (0 on the selected keys,
                    // -inf elsewhere) — indexed by KEY POSITION, not by the ring row. `None` on
                    // deepseek2, where the arithmetic below is byte-for-byte what it was.
                    let kb = key_bias.map(|b| vals[b.0 as usize].clone());
                    let mut out = vec![0f32; rows * nh * vhd];
                    self.pool()
                        .for_chunks_mut(&mut out, vhd, 2, &|i, ob_slice| {
                            let ti = i / nh;
                            let h = i % nh;
                            let abs = pos as usize + ti;
                            let (lo, hi) = match canvas_lo {
                                Some(clo) => (clo, kv_len),
                                None => {
                                    let lo = if window > 0 && abs + 1 > window {
                                        abs + 1 - window
                                    } else {
                                        0
                                    };
                                    (lo, abs + 1)
                                }
                            };
                            let n_keys = hi - lo;
                            // Build q_full: absorb q_nope, rope q_pe.
                            let qhead_off = (ti * nh + h) * qhd;
                            let q_nope = &qs[qhead_off..qhead_off + np];
                            let q_pe_raw = &qs[qhead_off + np..qhead_off + qhd];
                            // q_absorbed = wk_b[h]^T @ q_nope  (shape [kv_lora])
                            let wk_off = h * kv_lora * np;
                            let mut q_full = vec![0f32; key_len];
                            for j in 0..kv_lora {
                                let mut s = 0f32;
                                for i in 0..np {
                                    // wk_b[h][i][j]: element [i][j] of the per-head
                                    // [qk_nope_dim, kv_lora_rank] matrix as stored in the GGUF —
                                    // i is the FAST (row) dim: flat = i + j*qk_nope_dim.
                                    s += wk[wk_off + i + j * np] * q_nope[i];
                                }
                                q_full[j] = s;
                            }
                            // Rope q_pe into q_full[kv_lora..]
                            for p in 0..hf {
                                let (i0, i1) = (2 * p, 2 * p + 1);
                                let mut ang = abs as f32 * theta.powf(-2.0 * p as f32 / qkr as f32);
                                if let Some(ff) = &ff {
                                    ang /= ff[p];
                                }
                                let (s, c) = (ang.sin(), ang.cos());
                                let a = q_pe_raw[i0];
                                let b = q_pe_raw[i1];
                                q_full[kv_lora + i0] = a * c - b * s;
                                q_full[kv_lora + i1] = a * s + b * c;
                            }
                            // SDPA: dot q_full against each cached K row, softmax, accumulate V.
                            let mut sc = vec![0f32; n_keys];
                            let mut mx = f32::NEG_INFINITY;
                            for (jj, scj) in sc.iter_mut().enumerate() {
                                let j = lo + jj;
                                let jr = if cap_rows > 0 { j % cap_rows } else { j };
                                let krow = jr * key_len;
                                // dot(q_full, K row j), plus the optional top-k mask at key j
                                *scj =
                                    crate::kernels::dot(&q_full, &ks[krow..krow + key_len]) * scale;
                                if let Some(kb) = &kb {
                                    *scj += kb[ti * kv_len + j];
                                }
                                mx = mx.max(*scj);
                            }
                            let mut l = 0f32;
                            for &s in &sc {
                                l += (s - mx).exp();
                            }
                            // Accumulate: V is first kv_lora columns of K.
                            for (jj, &s) in sc.iter().enumerate() {
                                let j = lo + jj;
                                let jr = if cap_rows > 0 { j % cap_rows } else { j };
                                let p = (s - mx).exp() / l;
                                let krow = jr * key_len;
                                // attn_out[jj] += p * V[jj] where V[jj] = ks[krow..krow+kv_lora]
                                // Apply wv_b[h] to the accumulated output directly:
                                // ob_slice += p * wv_b[h] @ V[jj]
                                let wv_off = h * kv_lora * vhd;
                                for o_idx in 0..vhd {
                                    let mut vs = 0f32;
                                    for a_idx in 0..kv_lora {
                                        // wv_b[h][a_idx][o_idx]: element [a][o] with a the FAST
                                        // (row) dim — flat = a + o*kv_lora (GGUF layout).
                                        vs +=
                                            wv[wv_off + a_idx + o_idx * kv_lora] * ks[krow + a_idx];
                                    }
                                    ob_slice[o_idx] = p.mul_add(vs, ob_slice[o_idx]);
                                }
                            }
                        });
                    vals[dst.0 as usize] = out;
                }
                Op::LightningIndexer {
                    q,
                    k_cache,
                    weights,
                    dst,
                    rows,
                    kv_len,
                    n_head,
                    head_dim,
                    top_k,
                    scale,
                    pos,
                } => {
                    let (rows, kv_len, nh, hd, top_k, pos) = (
                        rows as usize,
                        kv_len as usize,
                        n_head as usize,
                        head_dim as usize,
                        top_k as usize,
                        pos as usize,
                    );
                    assert!(
                        top_k <= kv_len,
                        "cpu Op::LightningIndexer: top_k {top_k} exceeds kv_len {kv_len} — there \
                         are not that many keys to name (llama.cpp clamps with \
                         `min(n_kv, n_indexer_top_k)`)"
                    );
                    let qs = &vals[q.0 as usize];
                    let ws = &vals[weights.0 as usize];
                    // Indexer K cache: ONE head_dim-wide row per token (MQA), key j at row j — no
                    // ring fold (see `Op::LightningIndexer`'s doc: a causal-only mask makes every
                    // position back to 0 eligible, so a wrapped cache could not serve this op).
                    let kbuf = bindings
                        .get(k_cache)
                        .expect("cpu backend: unbound indexer k_cache");
                    let kguard = cpu_buf(kbuf).read();
                    let cap_rows = g.desc(k_cache).numel() / hd.max(1);
                    assert!(
                        cap_rows >= kv_len,
                        "cpu Op::LightningIndexer: indexer cache holds {cap_rows} rows but kv_len \
                         is {kv_len} — a wrapped indexer cache has already lost keys this op must \
                         score"
                    );
                    let need = kv_len * hd;
                    let ks = dequant_cache_prefix(&kguard, g.desc(k_cache).dtype, need);
                    let mut out = vec![0f32; rows * top_k];
                    self.pool()
                        .for_chunks_mut(&mut out, top_k, 1, &|ti, slots| {
                            // Causal: a key at an absolute position past the query's is not eligible,
                            // and the cache holds only kv_len positions.
                            let hi = (pos + ti + 1).min(kv_len);
                            // score[j] = Σ_h (w[t,h] * scale) * relu(q[t,h] · k[j]), the head sum in
                            // ASCENDING h (ggml_sum_rows' order over the contiguous head axis). Only
                            // the eligible prefix is computed — nothing reads the rest.
                            let mut sc = vec![0f32; hi];
                            for (j, s) in sc.iter_mut().enumerate() {
                                let kb = j * hd;
                                let mut acc = 0f32;
                                for h in 0..nh {
                                    let qo = (ti * nh + h) * hd;
                                    let d = crate::kernels::dot(&qs[qo..qo + hd], &ks[kb..kb + hd]);
                                    acc += (ws[ti * nh + h] * scale) * d.max(0.0);
                                }
                                *s = acc;
                            }
                            // Select top_k by (eligible first, score DESC, index ASC). Scanning `j`
                            // ascending and taking only a STRICTLY better candidate is what makes the
                            // tie-break the lower index — the same rule as `Op::Argmax`.
                            let mut taken = vec![false; kv_len];
                            for slot in slots.iter_mut() {
                                let mut bi = usize::MAX;
                                for j in 0..kv_len {
                                    if taken[j] {
                                        continue;
                                    }
                                    let better = match (j < hi, bi < hi) {
                                        // Nothing chosen yet.
                                        _ if bi == usize::MAX => true,
                                        // An eligible key outranks every ineligible one.
                                        (true, false) => true,
                                        (false, true) => false,
                                        // Both eligible: strictly higher score wins (a tie keeps the
                                        // lower index, which `bi` already holds).
                                        (true, true) => sc[j] > sc[bi],
                                        // Both ineligible: index order, so `bi` keeps it.
                                        (false, false) => false,
                                    };
                                    if better {
                                        bi = j;
                                    }
                                }
                                taken[bi] = true;
                                // i32 index carried as a u32 bit pattern in the f32 slot — the same
                                // convention `Op::Argmax` uses for a token id.
                                *slot = f32::from_bits(bi as u32);
                            }
                        });
                    vals[dst.0 as usize] = out;
                }
                Op::TopkMask {
                    idx,
                    dst,
                    rows,
                    kv_len,
                    top_k,
                } => {
                    let (rows, kv_len, top_k) = (rows as usize, kv_len as usize, top_k as usize);
                    let ids = &vals[idx.0 as usize];
                    let mut out = vec![f32::NEG_INFINITY; rows * kv_len];
                    for (t, row) in out.chunks_exact_mut(kv_len).enumerate() {
                        for s in 0..top_k {
                            // i32 index carried as a u32 bit pattern in the f32 slot — the
                            // convention `Op::LightningIndexer` writes and `Op::Argmax` uses.
                            let j = ids[t * top_k + s].to_bits() as usize;
                            assert!(
                                j < kv_len,
                                "cpu Op::TopkMask: index {j} at (row {t}, slot {s}) is past \
                                 kv_len {kv_len} — the indices did not come from a matching \
                                 Op::LightningIndexer"
                            );
                            row[j] = 0.0;
                        }
                    }
                    vals[dst.0 as usize] = out;
                }
                Op::HyperConnectMix {
                    mixes,
                    scale,
                    base,
                    pre,
                    gates,
                    rows,
                    hc,
                    eps,
                    n_iter,
                } => {
                    let (rows, hc) = (rows as usize, hc as usize);
                    hyper_check_hc(hc, "cpu Op::HyperConnectMix");
                    assert!(
                        n_iter >= 1,
                        "cpu Op::HyperConnectMix: n_iter {n_iter} — Sinkhorn runs at least one \
                         normalisation over src"
                    );
                    let mx = &vals[mixes.0 as usize];
                    let sc = weight(scale);
                    let bs = weight(base);
                    // The head form's `mixes` is the `pre` chunk alone (its `output_hc_fn` is
                    // `{hc_dim, hc}`) — see `Op::HyperConnectMix`'s doc.
                    let (mix_dim, n_scale) = if gates.is_some() {
                        ((2 + hc) * hc, 3)
                    } else {
                        (hc, 1)
                    };
                    assert!(
                        mx.len() >= rows * mix_dim && sc.len() >= n_scale && bs.len() >= mix_dim,
                        "cpu Op::HyperConnectMix: mixes {} / scale {} / base {} too small for rows \
                         {rows}, hc {hc} (needs {}, {n_scale}, {mix_dim})",
                        mx.len(),
                        sc.len(),
                        bs.len(),
                        rows * mix_dim,
                    );
                    let mut pre_out = vec![0f32; rows * hc];
                    for (t, p) in pre_out.chunks_exact_mut(hc).enumerate() {
                        for (h, o) in p.iter_mut().enumerate() {
                            let z = mx[t * mix_dim + h] * sc[0] + bs[h];
                            // sigmoid, then + eps — the FOURTH eps site (`ggml_scale_bias(pre,
                            // 1.0f, eps)`), distinct from the three inside Sinkhorn.
                            *o = 1.0 / (1.0 + (-z).exp()) + eps;
                        }
                    }
                    // Every output is built before any is stored: `mx`/`sc`/`bs` borrow `vals`.
                    let gate_out = gates.map(|infr_core::graph::HyperGates { post, comb }| {
                        let mut post_out = vec![0f32; rows * hc];
                        for (t, p) in post_out.chunks_exact_mut(hc).enumerate() {
                            for (h, o) in p.iter_mut().enumerate() {
                                let z = mx[t * mix_dim + hc + h] * sc[1] + bs[hc + h];
                                // sigmoid, then × 2 — NOT + eps. Adjacent chunk, different tail.
                                *o = 2.0 / (1.0 + (-z).exp());
                            }
                        }
                        let mut comb_out = vec![0f32; rows * hc * hc];
                        // Rows are independent; each is a `hc*hc` Sinkhorn, so the grain is a whole
                        // token's matrix.
                        self.pool()
                            .for_chunks_mut(&mut comb_out, hc * hc, 8, &|t, m| {
                                // comb's chunk starts at 2*hc and its flat index is `dst + hc*src`
                                // — the same layout Sinkhorn and `Op::HyperConnectPost` read.
                                for (i, o) in m.iter_mut().enumerate() {
                                    *o = mx[t * mix_dim + 2 * hc + i] * sc[2] + bs[2 * hc + i];
                                }
                                hyper_sinkhorn(m, hc, eps, n_iter);
                            });
                        (post, post_out, comb, comb_out)
                    });
                    vals[pre.0 as usize] = pre_out;
                    if let Some((post, post_out, comb, comb_out)) = gate_out {
                        vals[post.0 as usize] = post_out;
                        vals[comb.0 as usize] = comb_out;
                    }
                }
                Op::HyperConnectPre {
                    x,
                    weights,
                    dst,
                    rows,
                    hc,
                    n_embd,
                } => {
                    let (rows, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
                    hyper_check_hc(hc, "cpu Op::HyperConnectPre");
                    let xs = &vals[x.0 as usize];
                    let ws = &vals[weights.0 as usize];
                    let mut out = vec![0f32; rows * ne];
                    self.pool().for_chunks_mut(&mut out, ne, 1, &|t, o| {
                        // dst[t, i] = Σ_h x[t, h, i] * w[t, h], h ASCENDING — the accumulation
                        // order llama.cpp's chain of `ggml_add`s builds up.
                        for h in 0..hc {
                            let w = ws[t * hc + h];
                            let xr = &xs[(t * hc + h) * ne..][..ne];
                            for (o, &xv) in o.iter_mut().zip(xr) {
                                *o = xv.mul_add(w, *o);
                            }
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
                Op::HyperConnectPost {
                    x,
                    residual,
                    post,
                    comb,
                    dst,
                    rows,
                    hc,
                    n_embd,
                } => {
                    let (rows, hc, ne) = (rows as usize, hc as usize, n_embd as usize);
                    hyper_check_hc(hc, "cpu Op::HyperConnectPost");
                    let xs = &vals[x.0 as usize];
                    let rs = &vals[residual.0 as usize];
                    let ps = &vals[post.0 as usize];
                    let cs = &vals[comb.0 as usize];
                    let mut out = vec![0f32; rows * hc * ne];
                    // One chunk per (token, dst stream).
                    self.pool().for_chunks_mut(&mut out, ne, 4, &|c, o| {
                        let (t, d) = (c / hc, c % hc);
                        let xr = &xs[t * ne..][..ne];
                        let g = ps[t * hc + d];
                        for (o, &xv) in o.iter_mut().zip(xr) {
                            *o = xv * g;
                        }
                        for src in 0..hc {
                            // comb[t, dst, src] at `dst + hc*src` — transposing this is the
                            // failure `Op::HyperConnectMix`'s doc warns about.
                            let w = cs[t * hc * hc + d + hc * src];
                            let rr = &rs[(t * hc + src) * ne..][..ne];
                            for (o, &rv) in o.iter_mut().zip(rr) {
                                *o = rv.mul_add(w, *o);
                            }
                        }
                    });
                    vals[dst.0 as usize] = out;
                }
            }
            if let Some(t0) = __t0 {
                let e = op_times
                    .entry(infr_core::prof::op_label(op, g))
                    .or_insert((0, 0.0));
                e.0 += 1;
                e.1 += t0.elapsed().as_secs_f64();
            }
        }
        if prof_ops {
            // `Unit::Device`: on a host backend the wall time IS the execution time, so these rows
            // are directly comparable to a GPU backend's and belong in the same exit aggregate.
            let mut p = infr_core::prof::OpProf::new("cpu", infr_core::prof::Unit::Device);
            for (label, (calls, secs)) in op_times {
                p.add_n(label, secs * 1e6, calls);
            }
            p.flush();
        }

        // Write back the buffers the model reads after execute: Outputs (logits) and mutated f32
        // Inputs (conv/recurrent state). KV caches were written in place by `WriteKv`, so they're
        // skipped — no full-cache copy. Weights are read-only; positions are I32, unchanged. The
        // predicate is the shared `infr_core::exec::writes_back` (metal selects the same set).
        for id in infr_core::exec::write_back_targets(g) {
            if let Some(buf) = bindings.get(id) {
                let mut d = cpu_buf(buf).owned();
                d.copy_from_slice(bytemuck::cast_slice(&vals[id.0 as usize]));
            }
        }
        Ok(())
    }

    fn sync(&self) -> Result<()> {
        Ok(())
    }
}

/// Preflight only Relu/DepthwiseConv1d; legacy composite contracts are unchanged.
fn validate_dense_cpu_bindings(g: &Graph, ops: &[usize], bindings: &Bindings) -> Result<()> {
    for &index in ops {
        let op = &g.ops[index]; // descriptors were validated at compile time
        let (reads, writes) = op.io_inline();
        for id in reads.iter().chain(writes.iter()) {
            let decl = &g.tensors[id.0 as usize]; // validate checked every handle
                                                  // Encoder K/V are ordinary internal values, even though Attention
                                                  // names them in this semantic set. Only bound Inputs bypass vals.
            if decl.kind == TensorKind::Input && g.in_place_inputs().contains(id) {
                return Err(Error::backend(format!(
                    "{}: operand is a direct state/cache tensor",
                    op.kind()
                )));
            }
            if decl.kind == TensorKind::Internal {
                continue;
            }
            let buf = bindings
                .get(*id)
                .ok_or_else(|| Error::backend(format!("{}: unbound tensor {}", op.kind(), id.0)))?;
            let cb = buf.as_any().downcast_ref::<CpuBuffer>().ok_or_else(|| {
                Error::backend(format!(
                    "{}: tensor {} is not a CPU buffer",
                    op.kind(),
                    id.0
                ))
            })?;
            // Validation bounded numel * 4; all allowed storage types use at most 4 bytes.
            let bytes = decl
                .desc
                .dtype
                .dense_bytes(decl.desc.numel())
                .ok_or_else(|| Error::backend(format!("{}: invalid dense dtype", op.kind())))?;
            if buf.len_bytes() != bytes {
                return Err(Error::backend(format!(
                    "{}: tensor {} binding size must be {bytes} bytes",
                    op.kind(),
                    id.0
                )));
            }
            // The shared executor writes F32 Inputs back, even when this op only reads them.
            let writes_back = decl.kind == TensorKind::Output
                || (decl.kind == TensorKind::Input && decl.desc.dtype == DType::F32);
            if writes_back && !matches!(&cb.store, CpuStore::Owned(_)) {
                return Err(Error::backend(format!(
                    "{}: tensor {} requires writable storage",
                    op.kind(),
                    id.0
                )));
            }
            if decl.kind != TensorKind::Weight && matches!(&cb.store, CpuStore::Paged { .. }) {
                return Err(Error::backend(format!(
                    "{}: paged operands must be declared Weight",
                    op.kind()
                )));
            }
        }
        // Separate handles have separate working values. Their post-walk writeback order is
        // declaration order, so reject shared external storage rather than silently clobber dst.
        // In-place execution is expressed by reusing the SAME TensorId, which is supported.
        for dst in &writes {
            if g.kind(*dst) == TensorKind::Internal {
                continue;
            }
            let Some(dst_buf) = bindings
                .get(*dst)
                .and_then(|b| b.as_any().downcast_ref::<CpuBuffer>())
            else {
                continue;
            };
            let dst_uid = dst_buf.uid;
            for src in &reads {
                if src != dst
                    && g.kind(*src) != TensorKind::Internal
                    && bindings
                        .get(*src)
                        .and_then(|b| b.as_any().downcast_ref::<CpuBuffer>())
                        .is_some_and(|b| b.uid == dst_uid)
                {
                    return Err(Error::backend(format!(
                        "{}: aliased bindings must use the same TensorId",
                        op.kind()
                    )));
                }
            }
        }
    }
    Ok(())
}

fn dense_cpu_zeros(n: usize) -> Result<Vec<f32>> {
    let mut out = Vec::new();
    out.try_reserve_exact(n)
        .map_err(|e| Error::backend(format!("dense CPU allocation: {e}")))?;
    out.resize(n, 0.0);
    Ok(out)
}

/// Dynamic operands use the current working value; static weights are pinned by the op walk.
/// Decode by bytes so even an unaligned mapped F32 weight cannot panic in a cast.
fn dense_cpu_operand<'a>(
    g: &Graph,
    bindings: &Bindings,
    vals: &'a [Vec<f32>],
    id: TensorId,
) -> Result<std::borrow::Cow<'a, [f32]>> {
    let decl = &g.tensors[id.0 as usize];
    let n = decl.desc.numel();
    if decl.kind != TensorKind::Weight {
        let data = &vals[id.0 as usize];
        if data.len() != n {
            return Err(Error::backend(
                "dense CPU operand has an invalid working shape",
            ));
        }
        return Ok(std::borrow::Cow::Borrowed(data));
    }
    let buf = bindings
        .get(id)
        .ok_or_else(|| Error::backend("unbound dense CPU weight"))?;
    let bytes = cpu_buf(buf).read();
    let mut out = dense_cpu_zeros(n)?;
    match decl.desc.dtype {
        DType::F32 => {
            for (v, b) in out.iter_mut().zip(bytes.chunks_exact(4)) {
                *v = f32::from_ne_bytes([b[0], b[1], b[2], b[3]]);
            }
        }
        DType::F16 | DType::Bf16 => {
            for (v, b) in out.iter_mut().zip(bytes.chunks_exact(2)) {
                let bits = u16::from_ne_bytes([b[0], b[1]]);
                *v = if decl.desc.dtype == DType::F16 {
                    half::f16::from_bits(bits).to_f32()
                } else {
                    half::bf16::from_bits(bits).to_f32()
                };
            }
        }
        _ => return Err(Error::Unsupported("dense CPU operand dtype".into())),
    }
    Ok(std::borrow::Cow::Owned(out))
}

/// Depthwise causal conv (fixed per-channel kernel of width `kk`) followed by SiLU, over a rolling
/// history `st` carried across token batches. Returns the `[rows, channels]` output and REBUILDS
/// `st` in place to the trailing `km1 = kk-1` history rows.
///
/// Parallel reformulation (the whole trick): the conv is depthwise + causal with a fixed kernel, so
/// every output reads only the VIRTUAL sequence `[state ‖ x]` and all `rr*cc` outputs are
/// independent — the row loop parallelizes with no cross-row state. With
/// `virtual[i][ch] = state_init[i*cc+ch]` for `i < km1` else `xs[(i-km1)*cc+ch]`,
/// `out[t*cc+ch] = silu(Σ_{j=0}^{kk-1} virtual[t+j][ch] * ws[ch*kk+j])`, and the new history is the
/// trailing `km1` virtual rows: `new_state[j*cc+ch] = virtual[rr+j][ch]`.
///
/// Bit-identity vs the serial shift-register loop: at serial step `t` the shifted `st[j]` equals
/// `virtual[t+j]` (`j in 0..km1`) and the current `xt` equals `virtual[t+km1]`, so accumulating the
/// taps in the SAME ascending `j` order (0..kk) reproduces the serial float accumulation
/// float-for-float. The state rebuild is a pure copy (no arithmetic), so it is trivially identical.
/// Handles `kk == 1` (km1=0, no history: `out[t]=silu(xs[t]*w[0])`) and `rr < km1` (the rebuild
/// reads leftover old state via the `i < km1` branch of `virtual`).
fn conv1d_silu(
    pool: &pool::SpinPool,
    xs: &[f32],
    ws: &[f32],
    st: &mut [f32],
    rows: usize,
    channels: usize,
    kernel: usize,
) -> Vec<f32> {
    let (rr, cc, kk) = (rows, channels, kernel);
    let km1 = kk - 1;
    // Snapshot the incoming history so the parallel closure can read it immutably while we rebuild
    // `st` afterward.
    let state_init = st.to_vec();
    let virt = |i: usize, ch: usize| -> f32 {
        if i < km1 {
            state_init[i * cc + ch]
        } else {
            xs[(i - km1) * cc + ch]
        }
    };
    let mut out = vec![0f32; rr * cc];
    // Chunk `out` by output ROW (chunk == cc → chunk index `t` is the row index). Pure scheduling,
    // math unchanged → bit-identical; grain of 4 matches the sibling row-parallel ops.
    pool.for_chunks_mut(&mut out, cc, 4, &|t, orow| {
        for ch in 0..cc {
            // Taps summed in ASCENDING j (0..kk) to match the serial accumulation order exactly.
            let mut acc = 0f32;
            for j in 0..kk {
                acc += virt(t + j, ch) * ws[ch * kk + j];
            }
            orow[ch] = acc / (1.0 + (-acc).exp()); // silu
        }
    });
    // Rebuild the rolling history = trailing km1 virtual rows (pure copy, no arithmetic).
    for j in 0..km1 {
        for ch in 0..cc {
            st[j * cc + ch] = virt(rr + j, ch);
        }
    }
    out
}

/// Parallel DeltaNet scan: ONE pool task per value head. The outer token scan is inherently
/// sequential (state S carries across tokens), but heads are fully independent — head `h` touches
/// only its own state slice `st[h*kd*vd..]`, writes only its own output columns, and otherwise
/// READS shared inputs (`kh_idx = h % nk` is a read index) — so the whole per-head t-scan runs as
/// one task. Returns `out` [rows, nv*vd]; mutates `st` [nv, kd, vd] in place. Bit-identical to the
/// old serial nest: per head the float ops (l2 norm, normalize, beta, softplus/decay, S*=decay,
/// kv=kᵀS, delta, S+=k⊗delta, out=qᵀS) run in the SAME order — heads never interacted, so
/// cross-head order never mattered, and `pool.collect` is order-preserving pure scheduling.
#[allow(clippy::too_many_arguments)]
fn deltanet_scan(
    pool: &pool::SpinPool,
    qf: &[f32], // [rows, nk*kd]
    kf: &[f32], // [rows, nk*kd]
    vf: &[f32], // [rows, nv*vd]
    bf: &[f32], // [rows, nv]
    af: &[f32], // [rows, nv]
    acoef: &[f32],
    dtb: &[f32],
    st: &mut [f32], // [nv, kd, vd]
    rr: usize,
    nv: usize,
    nk: usize,
    kd: usize,
    vd: usize,
    eps: f32,
) -> Vec<f32> {
    let qscale = 1.0 / (kd as f32).sqrt();
    let l2 = |slice: &[f32]| -> f32 { (slice.iter().map(|x| x * x).sum::<f32>() + eps).sqrt() };
    // Read the incoming state immutably inside the closure; `st` is only touched mutably AFTER
    // `collect` returns (NLL ends this shared borrow there), so two tasks never `&mut` the state.
    let st_ro: &[f32] = st;
    // One task per value head: snapshot the head's state, run its full sequential t-scan into a
    // local output buffer, and return both for the serial gather below.
    let per_head: Vec<(Vec<f32>, Vec<f32>)> = pool.collect(nv, &|h| {
        let mut sh = st_ro[h * kd * vd..(h + 1) * kd * vd].to_vec(); // [kd, vd]
        let mut oh_all = vec![0f32; rr * vd];
        // GQA: q/k heads TILED to nv value heads → v-head h uses q/k head h % nk.
        let kh_idx = h % nk;
        // Sequential scan over the rows, carrying this head's state S across tokens.
        for t in 0..rr {
            let (qb, vb, bb) = (t * nk * kd, t * nv * vd, t * nv);
            let mut qh = qf[qb + kh_idx * kd..qb + kh_idx * kd + kd].to_vec();
            let mut kh = kf[qb + kh_idx * kd..qb + kh_idx * kd + kd].to_vec();
            let vh = &vf[vb + h * vd..vb + h * vd + vd];
            let qn = l2(&qh);
            let kn = l2(&kh);
            for x in qh.iter_mut() {
                *x = *x / qn * qscale;
            }
            for x in kh.iter_mut() {
                *x /= kn;
            }
            let beta = 1.0 / (1.0 + (-bf[bb + h]).exp());
            // softplus(a + dt_bias), then g = a_coef * softplus (≤ 0); decay = exp(g).
            let sp = {
                let z = af[bb + h] + dtb[h];
                z.max(0.0) + (-z.abs()).exp().ln_1p()
            };
            let decay = (acoef[h] * sp).exp();
            for x in sh.iter_mut() {
                *x *= decay;
            }
            // kv = kᵀS  [vd]
            let mut kv = vec![0f32; vd];
            for kk in 0..kd {
                let kkv = kh[kk];
                let row = &sh[kk * vd..kk * vd + vd];
                for d in 0..vd {
                    kv[d] += kkv * row[d];
                }
            }
            // delta = (v - kv)*beta ; S += k ⊗ delta
            let delta: Vec<f32> = (0..vd).map(|d| (vh[d] - kv[d]) * beta).collect();
            for kk in 0..kd {
                let kkv = kh[kk];
                let row = &mut sh[kk * vd..kk * vd + vd];
                for d in 0..vd {
                    row[d] += kkv * delta[d];
                }
            }
            // out = qᵀS  [vd]
            let oh = &mut oh_all[t * vd..t * vd + vd];
            for kk in 0..kd {
                let qv = qh[kk];
                let row = &sh[kk * vd..kk * vd + vd];
                for d in 0..vd {
                    oh[d] += qv * row[d];
                }
            }
        }
        (oh_all, sh)
    });
    // Serial gather: copy each head's final state back, and scatter its per-row output columns.
    let mut out = vec![0f32; rr * nv * vd];
    for (h, (oh_all, sh)) in per_head.into_iter().enumerate() {
        st[h * kd * vd..(h + 1) * kd * vd].copy_from_slice(&sh);
        for t in 0..rr {
            let dst = t * nv * vd + h * vd;
            out[dst..dst + vd].copy_from_slice(&oh_all[t * vd..t * vd + vd]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::tensor::TensorDesc;

    #[test]
    fn qsa_indexer_reads_learned_normalization_weight() {
        for dtype in [DType::F32, DType::F16] {
            let backend = CpuBackend::new();
            let mut graph = Graph::new();
            let q = graph.input(TensorDesc::new(vec![32], DType::F16));
            let raw = graph.input(TensorDesc::new(vec![8, 32], DType::F16));
            let blocks = graph.input(TensorDesc::new(vec![2, 32], DType::F32));
            let norm = graph.weight(TensorDesc::new(vec![32], dtype));
            let indices = graph.output(TensorDesc::new(vec![1], DType::F32));
            graph.push(Op::QsaIndexer {
                q,
                k_cache: raw,
                block_cache: blocks,
                k_norm: norm,
                positions4: None,
                dst: indices,
                rows: 1,
                kv_len: 8,
                compress_from: 0,
                n_head: 1,
                head_dim: 32,
                top_blocks: 1,
                ratio: 4,
                rope_dim: 0,
                theta: 10000.,
                eps: 1e-6,
                scale: 1.,
                sections: [0; 4],
            });
            let upload = |bytes: &[u8], usage| {
                let buffer = backend.alloc(bytes.len(), usage).unwrap();
                backend.upload(buffer.as_ref(), bytes).unwrap();
                buffer
            };
            let mut query = vec![0u16; 32];
            query[0] = half::f16::ONE.to_bits();
            let query = upload(bytemuck::cast_slice(&query), BufferUsage::Activations);
            let mut keys = vec![0u16; 8 * 32];
            for row in 0..8 {
                keys[row * 32] = half::f16::from_f32(if row < 4 { 1. } else { -1. }).to_bits();
            }
            let keys = upload(bytemuck::cast_slice(&keys), BufferUsage::KvCache);
            let mut gamma = vec![1f32; 32];
            gamma[0] = 2.;
            let gamma = if dtype == DType::F32 {
                upload(bytemuck::cast_slice(&gamma), BufferUsage::Weights)
            } else {
                let half: Vec<u16> = gamma
                    .into_iter()
                    .map(|v| half::f16::from_f32(v).to_bits())
                    .collect();
                upload(bytemuck::cast_slice(&half), BufferUsage::Weights)
            };
            let block_buffer = backend.alloc(2 * 32 * 4, BufferUsage::KvCache).unwrap();
            let output = backend.alloc(4, BufferUsage::Readback).unwrap();
            let plan = backend.compile(&graph).unwrap();
            let mut bindings = Bindings::new();
            bindings
                .bind(q, query.as_ref())
                .bind(raw, keys.as_ref())
                .bind(blocks, block_buffer.as_ref())
                .bind(norm, gamma.as_ref())
                .bind(indices, output.as_ref());
            backend.execute(plan.as_ref(), &bindings).unwrap();
            let mut selected = [0f32; 1];
            backend
                .download(output.as_ref(), bytemuck::cast_slice_mut(&mut selected))
                .unwrap();
            assert_eq!(selected, [0.]);
            let mut compressed = vec![0f32; 64];
            backend
                .download(
                    block_buffer.as_ref(),
                    bytemuck::cast_slice_mut(&mut compressed),
                )
                .unwrap();
            let expected = 2. / (1f32 / 32. + 1e-6).sqrt();
            assert!((compressed[0] - expected).abs() < 1e-5);
            assert!((compressed[32] + expected).abs() < 1e-5);
        }
    }

    #[test]
    fn gated_rmsnorm_matches_split_graph() {
        let (rows, n_head, head_dim) = (3usize, 4usize, 8usize);
        let n = rows * n_head * head_dim;
        let values: Vec<f32> = (0..n).map(|i| (i as f32 * 0.17).sin()).collect();
        let gates: Vec<f32> = (0..n).map(|i| (i as f32 * 0.31).cos()).collect();
        let weights: Vec<f32> = (0..head_dim).map(|i| 0.75 + i as f32 * 0.05).collect();

        for act in [Activation::Silu, Activation::Sigmoid] {
            let backend = CpuBackend::new();
            let mut graph = Graph::new();
            let x = graph.input(TensorDesc::new(vec![rows, n_head, head_dim], DType::F32));
            let gate = graph.input(TensorDesc::new(vec![rows, n_head, head_dim], DType::F32));
            let weight = graph.weight(TensorDesc::new(vec![head_dim], DType::F32));
            let normed = graph.internal(TensorDesc::new(vec![rows, n_head, head_dim], DType::F32));
            let fused = graph.output(TensorDesc::new(vec![rows, n_head, head_dim], DType::F32));
            let split = graph.output(TensorDesc::new(vec![rows, n_head, head_dim], DType::F32));
            graph.push(Op::GatedRmsNorm {
                x,
                weight,
                gate,
                dst: fused,
                rows: rows as u32,
                n_head: n_head as u32,
                head_dim: head_dim as u32,
                eps: 1e-6,
                act,
            });
            graph.push(Op::QkNorm {
                x,
                weight: Some(weight),
                dst: normed,
                rows: rows as u32,
                n_head: n_head as u32,
                head_dim: head_dim as u32,
                eps: 1e-6,
                x_stride: 0,
            });
            graph.push(Op::GatedAct {
                gate,
                up: normed,
                dst: split,
                rows: rows as u32,
                nff: (n_head * head_dim) as u32,
                act,
                up_off: 0,
                up_stride: 0,
                gate_stride: 0,
                gate_block_width: 0,
                swiglu_clamp: None,
            });

            let plan = backend.compile(&graph).expect("compile");
            let xb = backend.alloc(n * 4, BufferUsage::Activations).expect("x");
            let gb = backend
                .alloc(n * 4, BufferUsage::Activations)
                .expect("gate");
            let wb = backend
                .alloc(head_dim * 4, BufferUsage::Weights)
                .expect("weight");
            let fb = backend.alloc(n * 4, BufferUsage::Readback).expect("fused");
            let sb = backend.alloc(n * 4, BufferUsage::Readback).expect("split");
            backend
                .upload(xb.as_ref(), bytemuck::cast_slice(&values))
                .unwrap();
            backend
                .upload(gb.as_ref(), bytemuck::cast_slice(&gates))
                .unwrap();
            backend
                .upload(wb.as_ref(), bytemuck::cast_slice(&weights))
                .unwrap();
            let mut bindings = Bindings::new();
            bindings
                .bind(x, xb.as_ref())
                .bind(gate, gb.as_ref())
                .bind(weight, wb.as_ref())
                .bind(fused, fb.as_ref())
                .bind(split, sb.as_ref());
            backend.execute(plan.as_ref(), &bindings).expect("execute");

            let mut fused_bytes = vec![0u8; n * 4];
            let mut split_bytes = vec![0u8; n * 4];
            backend.download(fb.as_ref(), &mut fused_bytes).unwrap();
            backend.download(sb.as_ref(), &mut split_bytes).unwrap();
            assert_eq!(
                bytemuck::cast_slice::<u8, f32>(&fused_bytes),
                bytemuck::cast_slice::<u8, f32>(&split_bytes),
                "GatedRmsNorm {act:?} differs from split QkNorm/GatedAct"
            );
        }
    }

    #[test]
    fn linear_pair_f32_matches_split_linears() {
        for rows in [1usize, 4, 9] {
            let (in_f, out_f) = (32usize, 7usize);
            let x_data: Vec<f32> = (0..rows * in_f)
                .map(|i| (i as f32 * 0.071).sin() * 0.5)
                .collect();
            let wa_data: Vec<f32> = (0..out_f * in_f)
                .map(|i| (i as f32 * 0.037).cos() * 0.3)
                .collect();
            let wb_data: Vec<f32> = (0..out_f * in_f)
                .map(|i| (i as f32 * 0.053).sin() * 0.2)
                .collect();
            let backend = CpuBackend::new();
            let mut graph = Graph::new();
            let x = graph.input(TensorDesc::new(vec![rows, in_f], DType::F32));
            let wa = graph.weight(TensorDesc::new(vec![out_f, in_f], DType::F32));
            let wb = graph.weight(TensorDesc::new(vec![out_f, in_f], DType::F32));
            let pair_a = graph.output(TensorDesc::new(vec![rows, out_f], DType::F32));
            let pair_b = graph.output(TensorDesc::new(vec![rows, out_f], DType::F32));
            let split_a = graph.output(TensorDesc::new(vec![rows, out_f], DType::F32));
            let split_b = graph.output(TensorDesc::new(vec![rows, out_f], DType::F32));
            graph.push(Op::LinearPair {
                x,
                weight_a: wa,
                weight_b: wb,
                dst_a: pair_a,
                dst_b: pair_b,
                m: rows as u32,
                in_f: in_f as u32,
                out_f: out_f as u32,
            });
            for (weight, dst) in [(wa, split_a), (wb, split_b)] {
                graph.push(Op::Linear {
                    x,
                    weight,
                    dst,
                    m: rows as u32,
                    in_f: in_f as u32,
                    out_f: out_f as u32,
                    w_off: 0,
                });
            }
            let plan = backend.compile(&graph).expect("compile");
            let xb = backend
                .alloc(x_data.len() * 4, BufferUsage::Activations)
                .unwrap();
            let wab = backend
                .alloc(wa_data.len() * 4, BufferUsage::Weights)
                .unwrap();
            let wbb = backend
                .alloc(wb_data.len() * 4, BufferUsage::Weights)
                .unwrap();
            let outputs: Vec<_> = (0..4)
                .map(|_| {
                    backend
                        .alloc(rows * out_f * 4, BufferUsage::Readback)
                        .unwrap()
                })
                .collect();
            backend
                .upload(xb.as_ref(), bytemuck::cast_slice(&x_data))
                .unwrap();
            backend
                .upload(wab.as_ref(), bytemuck::cast_slice(&wa_data))
                .unwrap();
            backend
                .upload(wbb.as_ref(), bytemuck::cast_slice(&wb_data))
                .unwrap();
            let mut bindings = Bindings::new();
            bindings
                .bind(x, xb.as_ref())
                .bind(wa, wab.as_ref())
                .bind(wb, wbb.as_ref())
                .bind(pair_a, outputs[0].as_ref())
                .bind(pair_b, outputs[1].as_ref())
                .bind(split_a, outputs[2].as_ref())
                .bind(split_b, outputs[3].as_ref());
            backend.execute(plan.as_ref(), &bindings).unwrap();
            let mut got: Vec<Vec<u8>> = (0..4).map(|_| vec![0; rows * out_f * 4]).collect();
            for (buf, bytes) in outputs.iter().zip(&mut got) {
                backend.download(buf.as_ref(), bytes).unwrap();
            }
            assert_eq!(got[0], got[2], "rows={rows} projection A");
            assert_eq!(got[1], got[3], "rows={rows} projection B");
        }
    }

    #[cfg(feature = "f32-gemm")]
    #[test]
    fn opt_in_f32_gemm_matches_original_linear_for_matrix_tails() {
        use infr_core::TensorDesc;
        for (rows, input, output) in [
            (1, 7, 9),
            (8, 7, 8),
            (9, 33, 9),
            (32, 96, 192),
            (128, 384, 128),
            (16, 2816, 256),
        ] {
            let xs = (0..rows * input)
                .map(|i| (i as f32 * 0.071).sin() * 0.25)
                .collect::<Vec<_>>();
            let ws = (0..output * input)
                .map(|i| (i as f32 * 0.037).cos() * 0.125)
                .collect::<Vec<_>>();
            let run = |gemm: bool| {
                let backend =
                    CpuBackend::new_with_thread_limit(Arc::new(Config::default()), 2).unwrap();
                let backend = if gemm {
                    backend.with_f32_gemm().unwrap()
                } else {
                    backend
                };
                let mut graph = Graph::new();
                let x = graph.input(TensorDesc::new(vec![rows, input], DType::F32));
                let w = graph.weight(TensorDesc::new(vec![output, input], DType::F32));
                let y = graph.output(TensorDesc::new(vec![rows, output], DType::F32));
                graph.push(Op::Linear {
                    x,
                    weight: w,
                    dst: y,
                    m: rows as u32,
                    in_f: input as u32,
                    out_f: output as u32,
                    w_off: 0,
                });
                let xb = backend
                    .alloc(xs.len() * 4, BufferUsage::Activations)
                    .unwrap();
                let wb = backend.alloc(ws.len() * 4, BufferUsage::Weights).unwrap();
                let yb = backend
                    .alloc(rows * output * 4, BufferUsage::Activations)
                    .unwrap();
                backend
                    .upload(xb.as_ref(), bytemuck::cast_slice(&xs))
                    .unwrap();
                backend
                    .upload(wb.as_ref(), bytemuck::cast_slice(&ws))
                    .unwrap();
                let mut bindings = Bindings::new();
                bindings
                    .bind(x, xb.as_ref())
                    .bind(w, wb.as_ref())
                    .bind(y, yb.as_ref());
                let plan = backend.compile(&graph).unwrap();
                backend.execute(plan.as_ref(), &bindings).unwrap();
                let mut result = vec![0f32; rows * output];
                backend
                    .download(yb.as_ref(), bytemuck::cast_slice_mut(&mut result))
                    .unwrap();
                result
            };
            let expected = run(false);
            let actual = run(true);
            let mut err = 0f64;
            let mut energy = 0f64;
            for (&a, &b) in actual.iter().zip(&expected) {
                assert!(
                    (a - b).abs() < 1e-4,
                    "matrix [{rows},{input},{output}] {a} != {b}"
                );
                err += (a as f64 - b as f64).powi(2);
                energy += (b as f64).powi(2);
            }
            assert!((err / energy.max(1e-20)).sqrt() < 1e-5);
        }
    }

    #[test]
    fn multimodal_rope_matches_plain_rope_when_text_planes_are_equal() {
        let backend = CpuBackend::new();
        let mut graph = Graph::new();
        let x = graph.input(TensorDesc::new(vec![1, 1, 8], DType::F32));
        let norm = graph.weight(TensorDesc::new(vec![8], DType::F32));
        let pos = graph.input(TensorDesc::new(vec![1], DType::I32));
        let pos4 = graph.input(TensorDesc::new(vec![1, 4], DType::I32));
        let plain = graph.output(TensorDesc::new(vec![1, 1, 8], DType::F32));
        let multimodal = graph.output(TensorDesc::new(vec![1, 1, 8], DType::F32));
        graph.push(Op::QkNormRope {
            x,
            weight: norm,
            positions: pos,
            dst: plain,
            rows: 1,
            n_head: 1,
            head_dim: 8,
            rope_dim: 8,
            theta: 10_000.0,
            eps: 1e-6,
            freq_factors: None,
            x_stride: 0,
        });
        graph.push(Op::QkNormMrope {
            x,
            weight: norm,
            positions4: pos4,
            dst: multimodal,
            rows: 1,
            n_head: 1,
            head_dim: 8,
            rope_dim: 8,
            theta: 10_000.0,
            eps: 1e-6,
            sections: [2, 1, 1, 0],
            x_stride: 0,
        });

        let plan = backend.compile(&graph).expect("compile");
        let values = [0.2f32, -0.4, 0.6, -0.8, 1.0, -1.2, 1.4, -1.6];
        let xb = backend.alloc(32, BufferUsage::Activations).expect("x");
        let wb = backend.alloc(32, BufferUsage::Weights).expect("norm");
        let pb = backend.alloc(4, BufferUsage::Activations).expect("pos");
        let p4b = backend.alloc(16, BufferUsage::Activations).expect("pos4");
        let ob0 = backend.alloc(32, BufferUsage::Readback).expect("plain");
        let ob1 = backend
            .alloc(32, BufferUsage::Readback)
            .expect("multimodal");
        backend
            .upload(xb.as_ref(), bytemuck::cast_slice(&values))
            .unwrap();
        backend
            .upload(wb.as_ref(), bytemuck::cast_slice(&[1.0f32; 8]))
            .unwrap();
        backend
            .upload(pb.as_ref(), bytemuck::cast_slice(&[7i32]))
            .unwrap();
        backend
            .upload(p4b.as_ref(), bytemuck::cast_slice(&[7i32, 7, 7, 0]))
            .unwrap();
        let mut bindings = Bindings::new();
        bindings
            .bind(x, xb.as_ref())
            .bind(norm, wb.as_ref())
            .bind(pos, pb.as_ref())
            .bind(pos4, p4b.as_ref())
            .bind(plain, ob0.as_ref())
            .bind(multimodal, ob1.as_ref());
        backend.execute(plan.as_ref(), &bindings).expect("execute");
        let mut a = [0u8; 32];
        let mut b = [0u8; 32];
        backend.download(ob0.as_ref(), &mut a).unwrap();
        backend.download(ob1.as_ref(), &mut b).unwrap();
        let a = bytemuck::cast_slice::<u8, f32>(&a);
        let b = bytemuck::cast_slice::<u8, f32>(&b);
        let max_error = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f32, f32::max);
        assert!(max_error < 1e-6, "text-plane collapse error {max_error}");
    }

    fn qsa_prepare_matches_split_path(mrope: bool) {
        let backend = CpuBackend::new();
        let (rows, n_head, head_dim, cap_rows, start_pos) =
            (3usize, 2usize, 8usize, 4usize, 3usize);
        let q_width = n_head * head_dim;
        let q = (0..rows * q_width)
            .map(|i| ((i * 17 % 41) as f32 - 20.0) / 13.0)
            .collect::<Vec<_>>();
        let key = (0..rows * head_dim)
            .map(|i| ((i * 11 % 29) as f32 - 14.0) / 9.0)
            .collect::<Vec<_>>();
        let mut qk = Vec::with_capacity(rows * (q_width + head_dim));
        for row in 0..rows {
            qk.extend_from_slice(&q[row * q_width..(row + 1) * q_width]);
            qk.extend_from_slice(&key[row * head_dim..(row + 1) * head_dim]);
        }
        let norm = (0..head_dim)
            .map(|i| 0.75 + i as f32 * 0.07)
            .collect::<Vec<_>>();
        let positions = [11i32, 12, 13];
        let positions4 = [11i32, 11, 11, 0, 12, 4, 5, 6, 13, 8, 9, 10];
        let sections = [2, 1, 1, 0];

        let mut graph = Graph::new();
        let qi = graph.input(TensorDesc::new(vec![rows, q_width], DType::F32));
        let ki = graph.input(TensorDesc::new(vec![rows, head_dim], DType::F32));
        let qki = graph.input(TensorDesc::new(vec![rows, q_width + head_dim], DType::F32));
        let nw = graph.weight(TensorDesc::new(vec![head_dim], DType::F32));
        let pi = graph.input(TensorDesc::new(vec![rows], DType::I32));
        let p4i = graph.input(TensorDesc::new(vec![rows, 4], DType::I32));
        let split_cache = graph.input(TensorDesc::new(vec![cap_rows, head_dim], DType::F16));
        let fused_cache = graph.input(TensorDesc::new(vec![cap_rows, head_dim], DType::F16));
        let split_q = graph.output(TensorDesc::new(vec![rows, q_width], DType::F32));
        let fused_q = graph.output(TensorDesc::new(vec![rows, q_width], DType::F32));
        graph.push(Op::WriteKv {
            src: ki,
            cache: split_cache,
            rows: rows as u32,
            row_stride: head_dim as u32,
            pos: start_pos as u32,
        });
        if mrope {
            graph.push(Op::QkNormMrope {
                x: qi,
                weight: nw,
                positions4: p4i,
                dst: split_q,
                rows: rows as u32,
                n_head: n_head as u32,
                head_dim: head_dim as u32,
                rope_dim: head_dim as u32,
                theta: 10_000.0,
                eps: 1e-6,
                sections,
                x_stride: 0,
            });
        } else {
            graph.push(Op::QkNormRope {
                x: qi,
                weight: nw,
                positions: pi,
                dst: split_q,
                rows: rows as u32,
                n_head: n_head as u32,
                head_dim: head_dim as u32,
                rope_dim: head_dim as u32,
                theta: 10_000.0,
                eps: 1e-6,
                freq_factors: None,
                x_stride: 0,
            });
        }
        graph.push(Op::QsaPrepare {
            qk: qki,
            q_norm: nw,
            positions: pi,
            positions4: mrope.then_some(p4i),
            k_cache: fused_cache,
            q_dst: fused_q,
            rows: rows as u32,
            n_head: n_head as u32,
            head_dim: head_dim as u32,
            rope_dim: head_dim as u32,
            theta: 10_000.0,
            eps: 1e-6,
            sections,
            pos: start_pos as u32,
        });

        let plan = backend
            .compile(&graph)
            .expect("compile QSA prepare parity graph");
        let alloc = |bytes, usage| backend.alloc(bytes, usage).expect("allocate test buffer");
        let qb = alloc(q.len() * 4, BufferUsage::Activations);
        let kb = alloc(key.len() * 4, BufferUsage::Activations);
        let qkb = alloc(qk.len() * 4, BufferUsage::Activations);
        let nb = alloc(norm.len() * 4, BufferUsage::Weights);
        let pb = alloc(positions.len() * 4, BufferUsage::Activations);
        let p4b = alloc(positions4.len() * 4, BufferUsage::Activations);
        let cache_bytes = cap_rows * head_dim * 2;
        let split_cb = alloc(cache_bytes, BufferUsage::KvCache);
        let fused_cb = alloc(cache_bytes, BufferUsage::KvCache);
        let split_ob = alloc(rows * q_width * 4, BufferUsage::Readback);
        let fused_ob = alloc(rows * q_width * 4, BufferUsage::Readback);
        backend
            .upload(qb.as_ref(), bytemuck::cast_slice(&q))
            .unwrap();
        backend
            .upload(kb.as_ref(), bytemuck::cast_slice(&key))
            .unwrap();
        backend
            .upload(qkb.as_ref(), bytemuck::cast_slice(&qk))
            .unwrap();
        backend
            .upload(nb.as_ref(), bytemuck::cast_slice(&norm))
            .unwrap();
        backend
            .upload(pb.as_ref(), bytemuck::cast_slice(&positions))
            .unwrap();
        backend
            .upload(p4b.as_ref(), bytemuck::cast_slice(&positions4))
            .unwrap();
        let initial_cache = (0..cap_rows * head_dim)
            .map(|i| half::f16::from_f32(-10.0 - i as f32 * 0.01).to_bits())
            .collect::<Vec<_>>();
        backend
            .upload(split_cb.as_ref(), bytemuck::cast_slice(&initial_cache))
            .unwrap();
        backend
            .upload(fused_cb.as_ref(), bytemuck::cast_slice(&initial_cache))
            .unwrap();
        let mut bindings = Bindings::new();
        bindings
            .bind(qi, qb.as_ref())
            .bind(ki, kb.as_ref())
            .bind(qki, qkb.as_ref())
            .bind(nw, nb.as_ref())
            .bind(pi, pb.as_ref())
            .bind(p4i, p4b.as_ref())
            .bind(split_cache, split_cb.as_ref())
            .bind(fused_cache, fused_cb.as_ref())
            .bind(split_q, split_ob.as_ref())
            .bind(fused_q, fused_ob.as_ref());
        backend
            .execute(plan.as_ref(), &bindings)
            .expect("execute QSA prepare parity graph");

        let mut split = vec![0.0f32; rows * q_width];
        let mut fused = vec![0.0f32; rows * q_width];
        backend
            .download(split_ob.as_ref(), bytemuck::cast_slice_mut(&mut split))
            .unwrap();
        backend
            .download(fused_ob.as_ref(), bytemuck::cast_slice_mut(&mut fused))
            .unwrap();
        let max_error = split
            .iter()
            .zip(&fused)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(
            max_error < 1e-6,
            "QSA prepare query mismatch: {max_error:e}"
        );

        let mut split_cache_bytes = vec![0u8; cache_bytes];
        let mut fused_cache_bytes = vec![0u8; cache_bytes];
        backend
            .download(split_cb.as_ref(), &mut split_cache_bytes)
            .unwrap();
        backend
            .download(fused_cb.as_ref(), &mut fused_cache_bytes)
            .unwrap();
        assert_eq!(
            split_cache_bytes, fused_cache_bytes,
            "QSA raw-key ring mismatch"
        );
    }

    #[test]
    fn qsa_prepare_matches_split_text_and_mrope_across_ring_wrap() {
        qsa_prepare_matches_split_path(false);
        qsa_prepare_matches_split_path(true);
    }

    #[test]
    fn dsv4_mixed_fp8_row_roundtrips_and_uses_official_page_offsets() {
        let src: Vec<f32> = (0..512)
            .map(|i| ((i as f32 - 255.5) * 0.013).sin() * 7.0)
            .collect();
        let mut cache = vec![0u8; DSV4_FP8_PAGE_BYTES];
        dsv4_encode_fp8_row(&src, &mut cache, 17);
        let mut out = vec![0.0f32; 512];
        dsv4_decode_fp8_row(&cache, 0, 17, &mut out);
        let fp8_err = src[..448]
            .iter()
            .zip(&out[..448])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let bf16_err = src[448..]
            .iter()
            .zip(&out[448..])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(fp8_err < 0.3, "mixed-FP8 max error {fp8_err}");
        assert!(bf16_err < 0.03, "BF16 tail max error {bf16_err}");
        let scale_off = 64 * DSV4_FP8_DATA_BYTES + 17 * DSV4_FP8_SCALE_BYTES;
        assert_eq!(cache[scale_off + 7], 0, "the eighth scale byte is padding");
    }

    #[test]
    fn dsv4_mxfp4_row_roundtrips_in_hadamard_domain() {
        let src: Vec<f32> = (0..128)
            .map(|i| ((i as f32 + 0.5) * 0.17).cos() * 3.0)
            .collect();
        let mut encoded = [0u8; DSV4_MXFP4_ROW_BYTES];
        dsv4_encode_mxfp4_row(&src, &mut encoded);
        let mut decoded = [0.0f32; 128];
        dsv4_decode_mxfp4_row(&encoded, &mut decoded);

        let mut rotated = src.clone();
        let mut stride = 1;
        while stride < 128 {
            for base in (0..128).step_by(2 * stride) {
                for lane in 0..stride {
                    let a = rotated[base + lane];
                    let b = rotated[base + lane + stride];
                    rotated[base + lane] = a + b;
                    rotated[base + lane + stride] = a - b;
                }
            }
            stride *= 2;
        }
        for x in &mut rotated {
            *x /= (128.0f32).sqrt();
        }
        let max_err = rotated
            .iter()
            .zip(decoded)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        assert!(max_err < 2.0, "MXFP4 Hadamard-domain max error {max_err}");
    }

    #[test]
    fn kda_one_step_updates_state_and_scales_query() {
        use infr_core::tensor::TensorDesc;

        let mut graph = Graph::new();
        let qkv = graph.input(TensorDesc::new(vec![6], DType::F32));
        let forget = graph.input(TensorDesc::new(vec![2], DType::F32));
        let beta = graph.input(TensorDesc::new(vec![1], DType::F32));
        let state = graph.input(TensorDesc::new(vec![4], DType::F32));
        let a = graph.weight(TensorDesc::new(vec![1], DType::F32));
        let dt_bias = graph.weight(TensorDesc::new(vec![2], DType::F32));
        let out = graph.output(TensorDesc::new(vec![2], DType::F32));
        graph.push(Op::Kda {
            qkv,
            forget,
            beta,
            a,
            dt_bias,
            state,
            dst: out,
            rows: 1,
            n_head: 1,
            head_dim: 2,
            eps: 0.0,
            lower_bound: -5.0,
        });

        let be = CpuBackend::new();
        let upload = |v: &[f32], usage| {
            let b = be.alloc(v.len() * 4, usage).unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
            b
        };
        let qkv_b = upload(&[1.0, 0.0, 1.0, 0.0, 2.0, 4.0], BufferUsage::Activations);
        let forget_b = upload(&[0.0, 0.0], BufferUsage::Activations);
        let beta_b = upload(&[0.0], BufferUsage::Activations);
        let state_b = upload(&[0.0; 4], BufferUsage::KvCache);
        let a_b = upload(&[1.0], BufferUsage::Weights);
        let dt_b = upload(&[0.0, 0.0], BufferUsage::Weights);
        let out_b = be.alloc(8, BufferUsage::Readback).unwrap();
        let mut bindings = Bindings::new();
        bindings
            .bind(qkv, qkv_b.as_ref())
            .bind(forget, forget_b.as_ref())
            .bind(beta, beta_b.as_ref())
            .bind(state, state_b.as_ref())
            .bind(a, a_b.as_ref())
            .bind(dt_bias, dt_b.as_ref())
            .bind(out, out_b.as_ref());
        let plan = be.compile(&graph).unwrap();
        be.execute(plan.as_ref(), &bindings).unwrap();

        let mut out_bytes = vec![0u8; 8];
        be.download(out_b.as_ref(), &mut out_bytes).unwrap();
        let got: &[f32] = bytemuck::cast_slice(&out_bytes);
        let s = 1.0 / 2.0f32.sqrt();
        assert!((got[0] - s).abs() < 1e-6, "{got:?}");
        assert!((got[1] - 2.0 * s).abs() < 1e-6, "{got:?}");

        let mut state_bytes = vec![0u8; 16];
        be.download(state_b.as_ref(), &mut state_bytes).unwrap();
        let got_state: &[f32] = bytemuck::cast_slice(&state_bytes);
        assert_eq!(got_state, &[1.0, 2.0, 0.0, 0.0]);
    }

    #[test]
    fn attention_reads_graph_internal_kv() {
        use infr_core::tensor::TensorDesc;

        let mut graph = Graph::new();
        let q_src = graph.input(TensorDesc::new(vec![4], DType::F32));
        let k_src = graph.input(TensorDesc::new(vec![4], DType::F32));
        let v_src = graph.input(TensorDesc::new(vec![4], DType::F32));
        let q = graph.internal(TensorDesc::new(vec![4], DType::F16));
        let k = graph.internal(TensorDesc::new(vec![4], DType::F16));
        let v = graph.internal(TensorDesc::new(vec![4], DType::F16));
        let out = graph.output(TensorDesc::new(vec![4], DType::F32));
        for (src, dst) in [(q_src, q), (k_src, k), (v_src, v)] {
            graph.push(Op::Copy {
                src,
                src_off: 0,
                dst,
                dst_off: 0,
                n: 4,
            });
        }
        graph.push(Op::Attention {
            q,
            k_cache: k,
            v_cache: v,
            dst: out,
            rows: 2,
            kv_len: 2,
            n_head: 1,
            n_kv: 1,
            head_dim: 2,
            scale: 1.0,
            mask: AttnMask::Canvas { lo: 0 },
            pos: 0,
            sinks: None,
        });

        let backend = CpuBackend::new();
        let q_buf = backend.alloc(16, BufferUsage::Activations).unwrap();
        let k_buf = backend.alloc(16, BufferUsage::Activations).unwrap();
        let v_buf = backend.alloc(16, BufferUsage::Activations).unwrap();
        let out_buf = backend.alloc(16, BufferUsage::Readback).unwrap();
        backend
            .upload(
                q_buf.as_ref(),
                bytemuck::cast_slice(&[1.0f32, 0.0, 1.0, 0.0]),
            )
            .unwrap();
        backend
            .upload(
                k_buf.as_ref(),
                bytemuck::cast_slice(&[1.0f32, 0.0, 0.0, 1.0]),
            )
            .unwrap();
        backend
            .upload(
                v_buf.as_ref(),
                bytemuck::cast_slice(&[10.0f32, 0.0, 0.0, 20.0]),
            )
            .unwrap();
        let mut bindings = Bindings::new();
        bindings
            .bind(q_src, q_buf.as_ref())
            .bind(k_src, k_buf.as_ref())
            .bind(v_src, v_buf.as_ref())
            .bind(out, out_buf.as_ref());
        let plan = backend.compile(&graph).unwrap();
        backend.execute(plan.as_ref(), &bindings).unwrap();

        let mut bytes = vec![0u8; 16];
        backend.download(out_buf.as_ref(), &mut bytes).unwrap();
        let got = bytemuck::cast_slice::<u8, f32>(&bytes);
        let p0 = std::f32::consts::E / (std::f32::consts::E + 1.0);
        let expected = [10.0 * p0, 20.0 * (1.0 - p0)];
        for row in got.as_chunks::<2>().0 {
            assert!((row[0] - expected[0]).abs() < 1e-5, "{row:?}");
            assert!((row[1] - expected[1]).abs() < 1e-5, "{row:?}");
        }
    }

    // Naive serial reference: a byte-for-byte copy of the ORIGINAL shift-register conv loop. The
    // parallel `conv1d_silu` reformulation must reproduce both `out` and the rebuilt `state` exactly.
    fn conv1d_silu_ref(
        xs: &[f32],
        ws: &[f32],
        st: &mut [f32],
        rr: usize,
        cc: usize,
        kk: usize,
    ) -> Vec<f32> {
        let mut out = vec![0f32; rr * cc];
        for t in 0..rr {
            let xt = &xs[t * cc..t * cc + cc];
            for ch in 0..cc {
                let mut acc = 0f32;
                for j in 0..kk - 1 {
                    acc += st[j * cc + ch] * ws[ch * kk + j];
                }
                acc += xt[ch] * ws[ch * kk + (kk - 1)];
                out[t * cc + ch] = acc / (1.0 + (-acc).exp());
            }
            for j in 0..kk.saturating_sub(2) {
                for ch in 0..cc {
                    st[j * cc + ch] = st[(j + 1) * cc + ch];
                }
            }
            if kk >= 2 {
                for ch in 0..cc {
                    st[(kk - 2) * cc + ch] = xt[ch];
                }
            }
        }
        out
    }

    // The parallel `conv1d_silu` reformulation must be BIT-IDENTICAL (exact f32 equality) to the
    // naive serial reference for BOTH the output and the rebuilt state, across a matrix of
    // (rows, kernel, channels) that spans: real-prefill sizes, decode (rr==1), rr == kk-1, a case
    // with rr < kk-1 (rebuild reads leftover old state), kk==1 (no history), kk==2, small channel
    // counts, and a large channel count that forces the pool's multi-chunk path.
    #[test]
    fn conv1d_silu_bit_identical_to_serial() {
        // Deterministic pseudo-random pattern (no RNG): a cheap hashed ramp in [-1, 1).
        let pat = |seed: usize, i: usize| -> f32 {
            let h = (i
                .wrapping_mul(2654435761)
                .wrapping_add(seed.wrapping_mul(40503)))
                & 0xffff;
            (h as f32 / 32768.0) - 1.0
        };
        let be = CpuBackend::new();
        let pool = be.pool();
        for &(rr, kk) in &[
            (8usize, 4usize),
            (1, 4),
            (3, 4),
            (16, 4),
            (5, 1),
            (2, 2),
            (2, 4),
        ] {
            for &cc in &[40usize, 512] {
                let km1 = kk - 1;
                let xs: Vec<f32> = (0..rr * cc).map(|i| pat(1, i)).collect();
                let ws: Vec<f32> = (0..cc * kk).map(|i| pat(2, i)).collect();
                let st0: Vec<f32> = (0..km1 * cc).map(|i| pat(3, i)).collect();

                let mut st_ref = st0.clone();
                let out_ref = conv1d_silu_ref(&xs, &ws, &mut st_ref, rr, cc, kk);

                let mut st_par = st0.clone();
                let out_par = conv1d_silu(pool, &xs, &ws, &mut st_par, rr, cc, kk);

                assert_eq!(
                    out_par, out_ref,
                    "output mismatch at rr={rr} kk={kk} cc={cc}"
                );
                assert_eq!(
                    st_par, st_ref,
                    "rebuilt state mismatch at rr={rr} kk={kk} cc={cc}"
                );
            }
        }
    }

    // Naive serial reference: a byte-for-byte copy of the ORIGINAL DeltaNet scan nest (loop order
    // `for t { for h }`). The parallel `deltanet_scan` (loop order `for h (parallel) { for t }`)
    // must reproduce both `out` and the mutated state EXACTLY.
    #[allow(clippy::too_many_arguments)]
    fn deltanet_scan_ref(
        qf: &[f32],
        kf: &[f32],
        vf: &[f32],
        bf: &[f32],
        af: &[f32],
        acoef: &[f32],
        dtb: &[f32],
        st: &mut [f32],
        rr: usize,
        nv: usize,
        nk: usize,
        kd: usize,
        vd: usize,
        eps: f32,
    ) -> Vec<f32> {
        let mut out = vec![0f32; rr * nv * vd];
        let qscale = 1.0 / (kd as f32).sqrt();
        let l2 = |slice: &[f32]| -> f32 { (slice.iter().map(|x| x * x).sum::<f32>() + eps).sqrt() };
        for t in 0..rr {
            let (qb, vb, bb) = (t * nk * kd, t * nv * vd, t * nv);
            for h in 0..nv {
                let kh_idx = h % nk;
                let mut qh = qf[qb + kh_idx * kd..qb + kh_idx * kd + kd].to_vec();
                let mut kh = kf[qb + kh_idx * kd..qb + kh_idx * kd + kd].to_vec();
                let vh = &vf[vb + h * vd..vb + h * vd + vd];
                let qn = l2(&qh);
                let kn = l2(&kh);
                for x in qh.iter_mut() {
                    *x = *x / qn * qscale;
                }
                for x in kh.iter_mut() {
                    *x /= kn;
                }
                let beta = 1.0 / (1.0 + (-bf[bb + h]).exp());
                let sp = {
                    let z = af[bb + h] + dtb[h];
                    z.max(0.0) + (-z.abs()).exp().ln_1p()
                };
                let decay = (acoef[h] * sp).exp();
                let sh = &mut st[h * kd * vd..(h + 1) * kd * vd];
                for x in sh.iter_mut() {
                    *x *= decay;
                }
                let mut kv = vec![0f32; vd];
                for kk in 0..kd {
                    let kkv = kh[kk];
                    let row = &sh[kk * vd..kk * vd + vd];
                    for d in 0..vd {
                        kv[d] += kkv * row[d];
                    }
                }
                let delta: Vec<f32> = (0..vd).map(|d| (vh[d] - kv[d]) * beta).collect();
                for kk in 0..kd {
                    let kkv = kh[kk];
                    let row = &mut sh[kk * vd..kk * vd + vd];
                    for d in 0..vd {
                        row[d] += kkv * delta[d];
                    }
                }
                let oh = &mut out[vb + h * vd..vb + h * vd + vd];
                for kk in 0..kd {
                    let qv = qh[kk];
                    let row = &sh[kk * vd..kk * vd + vd];
                    for d in 0..vd {
                        oh[d] += qv * row[d];
                    }
                }
            }
        }
        out
    }

    // The head-parallel `deltanet_scan` must be BIT-IDENTICAL (exact f32 equality) to the naive
    // serial reference for BOTH the output and the mutated state, across a matrix of
    // (rows, n_vhead, n_khead, head_k, head_v) that spans: decode (rr==1) and prefill (rr>1),
    // GQA (nk < nv) and nk==nv, small dims, and a large multi-head case that forces the pool's
    // multi-task path (nv=16, kd=vd=128).
    #[test]
    fn deltanet_scan_bit_identical_to_serial() {
        // Deterministic pseudo-random pattern (no RNG): a cheap hashed ramp in [-1, 1).
        let pat = |seed: usize, i: usize| -> f32 {
            let h = (i
                .wrapping_mul(2654435761)
                .wrapping_add(seed.wrapping_mul(40503)))
                & 0xffff;
            (h as f32 / 32768.0) - 1.0
        };
        let be = CpuBackend::new();
        let pool = be.pool();
        let eps = 1e-6f32;
        for &(rr, nv, nk, kd, vd) in &[
            (1usize, 8usize, 2usize, 16usize, 16usize), // decode, GQA
            (4, 8, 2, 16, 16),                          // prefill, GQA
            (7, 16, 4, 32, 32),                         // prefill, GQA
            (3, 4, 4, 16, 16),                          // nk == nv
            (1, 4, 4, 32, 32),                          // decode, nk == nv
            (5, 16, 16, 128, 128),                      // large, multi-task, nk == nv
            (6, 16, 4, 128, 128),                       // large, multi-task, GQA
        ] {
            let qf: Vec<f32> = (0..rr * nk * kd).map(|i| pat(1, i)).collect();
            let kf: Vec<f32> = (0..rr * nk * kd).map(|i| pat(2, i)).collect();
            let vf: Vec<f32> = (0..rr * nv * vd).map(|i| pat(3, i)).collect();
            let bf: Vec<f32> = (0..rr * nv).map(|i| pat(4, i)).collect();
            let af: Vec<f32> = (0..rr * nv).map(|i| pat(5, i)).collect();
            let acoef: Vec<f32> = (0..nv).map(|i| pat(6, i)).collect();
            let dtb: Vec<f32> = (0..nv).map(|i| pat(7, i)).collect();
            let st0: Vec<f32> = (0..nv * kd * vd).map(|i| pat(8, i)).collect();

            let mut st_ref = st0.clone();
            let out_ref = deltanet_scan_ref(
                &qf,
                &kf,
                &vf,
                &bf,
                &af,
                &acoef,
                &dtb,
                &mut st_ref,
                rr,
                nv,
                nk,
                kd,
                vd,
                eps,
            );

            let mut st_par = st0.clone();
            let out_par = deltanet_scan(
                pool,
                &qf,
                &kf,
                &vf,
                &bf,
                &af,
                &acoef,
                &dtb,
                &mut st_par,
                rr,
                nv,
                nk,
                kd,
                vd,
                eps,
            );

            assert_eq!(
                out_par, out_ref,
                "output mismatch at rr={rr} nv={nv} nk={nk} kd={kd} vd={vd}"
            );
            assert_eq!(
                st_par, st_ref,
                "state mismatch at rr={rr} nv={nv} nk={nk} kd={kd} vd={vd}"
            );
        }
    }

    // #1: `sample_token` must not panic when top_k == 0 (the "disable top-k" sentinel) and must
    // return a valid in-range token. Regression for the `select_nth_unstable_by(k - 1)` underflow.
    #[test]
    fn sample_top_k_zero_no_panic() {
        let logits = [0.1f32, 3.0, 0.2, 2.0, 0.05];
        // top_k == 0 => no truncation. Greedy-ish draw (u≈0) should land on the argmax (index 1).
        let tok = sample_token(&logits, 0.0, 0, 1.0, 1.0);
        assert!((tok as usize) < logits.len(), "token {tok} out of range");
        assert_eq!(tok, 1, "u≈0 with full softmax picks the max-logit index");
        // u≈1 walks the CDF to the last (sorted) entry — still a valid index.
        let tok_hi = sample_token(&logits, 0.999_999, 0, 1.0, 1.0);
        assert!((tok_hi as usize) < logits.len());
    }

    // #1: top_k == 0 (no truncation) and top_k == len must agree — both consider every logit.
    #[test]
    fn sample_top_k_zero_equals_full_k() {
        let logits = [1.0f32, 5.0, 2.0, 4.0, 3.0, 0.5];
        for &u in &[0.0f32, 0.25, 0.5, 0.75, 0.999] {
            let a = sample_token(&logits, u, 0, 0.8, 0.95);
            let b = sample_token(&logits, u, logits.len(), 0.8, 0.95);
            assert_eq!(a, b, "top_k==0 must match top_k==len at u={u}");
        }
    }

    // #1: a normal top_k >= 1 still truncates and returns a valid token (path unchanged).
    #[test]
    fn sample_top_k_truncates() {
        let logits = [0.0f32, 9.0, 1.0, 8.0, 2.0];
        let tok = sample_token(&logits, 0.0, 2, 1.0, 1.0);
        // Only indices {1,3} survive top_k=2; u≈0 picks the larger (index 1).
        assert_eq!(tok, 1);
    }

    // #2: `cached_weight` keys on (buffer uid, dtype). Same key returns the CACHED value (even if
    // the bytes changed — proves it dedups); a key differing in uid or dtype MISSES and dequants
    // fresh.
    #[test]
    fn cached_weight_keys_on_uid_and_dtype() {
        let be = CpuBackend::new();
        let a = [1.0f32, 2.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>();
        let key = (7u64, DType::F32);
        let w1 = be.cached_weight(key, &a);
        assert_eq!(&**w1, &[1.0, 2.0]);

        // Same key, DIFFERENT bytes => returns the cached f32 (not re-dequantized).
        let b = [9.0f32, 9.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>();
        let w2 = be.cached_weight(key, &b);
        assert_eq!(&**w2, &[1.0, 2.0], "same key must hit the cache");

        // Same uid but a DIFFERENT dtype => distinct key => fresh dequant (no collision).
        let c: Vec<u8> = [3i32, 4].iter().flat_map(|v| v.to_le_bytes()).collect();
        let w3 = be.cached_weight((7, DType::I32), &c);
        assert_eq!(
            &**w3,
            &[3.0, 4.0],
            "different dtype must miss and dequant fresh"
        );

        // A different buffer (uid) with the same dtype is a distinct weight => fresh dequant.
        let d = [7.0f32, 8.0, 9.0]
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect::<Vec<u8>>();
        let w4 = be.cached_weight((8, DType::F32), &d);
        assert_eq!(
            &**w4,
            &[7.0, 8.0, 9.0],
            "different uid must miss and dequant fresh"
        );
    }

    /// The property every derived-data cache in this backend now keys on: a buffer's `uid` is never
    /// handed out twice, INCLUDING to a buffer that reuses a freed one's address. Freeing an
    /// allocation and immediately re-allocating the same size is the shape a serve model reload
    /// takes, and an allocator frequently returns the very same address for it — which is exactly
    /// how an address-keyed `weight_cache`/`repack_cache` entry could be returned for a different
    /// weight. The address may repeat here (that is not asserted, it is allocator-dependent); the
    /// uid may not.
    #[test]
    fn buffer_uids_are_never_reused() {
        let be = CpuBackend::new();
        let first = be.alloc(4096, BufferUsage::Weights).expect("alloc");
        let first_uid = cpu_buf(first.as_ref()).uid;
        drop(first);
        let second = be.alloc(4096, BufferUsage::Weights).expect("alloc");
        assert_ne!(
            cpu_buf(second.as_ref()).uid,
            first_uid,
            "a uid was reused after the first buffer was freed"
        );
        // Two live buffers never collide either.
        let third = be.alloc(4096, BufferUsage::Weights).expect("alloc");
        assert_ne!(cpu_buf(third.as_ref()).uid, cpu_buf(second.as_ref()).uid);
    }

    /// `kernels.cpu.repack_mb` is the Q4_K/Q6_K repack caches' byte budget, in MiB, and BOTH
    /// caches take it off the same field of the backend's own `Config` — no environment, so two
    /// backends in one process can carry different budgets. The shipped default is still 4096 MiB;
    /// what the number then DOES (insert vs. build-transient) is `repack::cache_insert_if_absent`'s
    /// own test.
    #[test]
    fn repack_budget_comes_off_the_config() {
        assert_eq!(Config::default().kernels.cpu.repack_mb, 4096);
        let dflt = CpuBackend::new_with(Arc::new(Config::default()));
        assert_eq!(dflt.repack_budget_bytes(), 4096 * 1024 * 1024);

        let mut cfg = Config::default();
        cfg.kernels.cpu.repack_mb = 3;
        let small = CpuBackend::new_with(Arc::new(cfg));
        assert_eq!(small.repack_budget_bytes(), 3 * 1024 * 1024);
        // Independent values, live at the same time — the thing a process-wide env read could not do.
        assert_eq!(dflt.repack_budget_bytes(), 4096 * 1024 * 1024);
    }

    /// `kernels.cpu.reference` is a plain field on the config the backend was handed, and
    /// [`CpuBackend::reference`] is the shorthand that sets it. (The numeric consequence — an f32
    /// decode dot instead of the int8-activation kernels — is
    /// `decode_parity::cpu_reference_mode_is_exact_for_every_weight_quant`.)
    #[test]
    fn reference_mode_is_a_config_field() {
        assert!(!Config::default().kernels.cpu.reference);
        assert!(
            !CpuBackend::new_with(Arc::new(Config::default()))
                .cfg
                .kernels
                .cpu
                .reference
        );
        assert!(CpuBackend::reference().cfg.kernels.cpu.reference);
    }
}
