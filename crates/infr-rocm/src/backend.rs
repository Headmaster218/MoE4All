//! The ROCm/HIP backend — mirrors `infr-metal`'s structure: backend struct, buffer,
//! and the `Backend` trait impl.
//!
//! Compiled only when `cfg(all(target_os = "linux", feature = "rocm"))`.

use crate::exec;
use crate::ffi::{self, HIP_MEMCPY_DEVICE_TO_HOST, HIP_MEMCPY_HOST_TO_DEVICE, HIP_SUCCESS};
use crate::kernels::Pipelines;
use infr_core::backend::{
    Backend, Bindings, Buffer, BufferUsage, Capabilities, GraphPlan, Plan, ProgressScope,
    COOPMAT_TILE_16,
};
use infr_core::budget::{mib_bytes, reserve_bytes, spill_report_line, SpillNouns, SpillTally};
use infr_core::config::Config;
use infr_core::error::Result;
use infr_core::graph::Graph;
use std::ffi::{c_char, c_int, c_void};
use std::sync::atomic::Ordering;
use std::sync::{Arc, Mutex, MutexGuard};

/// Terse local shorthand for the shared backend-error constructor.
use infr_core::error::backend as be;

/// Query one device's properties, through [`ffi::hipDeviceProp_tR0000`] — the layout the linked
/// `hipGetDeviceProperties` symbol actually fills (see the note beside that struct; the `R0600`
/// shape this crate used to declare read `multi_processor_count` off `maxThreadsDim[1]`, i.e. 1024
/// on every device).
///
/// A FREE fn, not just [`RocmBackend::prop`]'s body, because `Pipelines::build` needs the gfx arch
/// to key its on-disk module cache BEFORE a `RocmBackend` exists to ask. A failed query leaves the
/// zeroed struct (an empty `gcn_arch_name`, a zero CU count), which every caller treats as
/// "unknown" rather than guessing.
pub(crate) fn device_prop(device: c_int) -> ffi::hipDeviceProp_tR0000 {
    let mut props: ffi::hipDeviceProp_tR0000 = unsafe { std::mem::zeroed() };
    let rc = unsafe { ffi::hipGetDeviceProperties(&mut props, device) };
    if rc != HIP_SUCCESS {
        return unsafe { std::mem::zeroed() };
    }
    props
}

/// A NUL-terminated `c_char` field as a `String` (`name`, `gcn_arch_name`).
fn prop_str(field: &[c_char]) -> String {
    field
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8 as char)
        .collect()
}

/// This device's `gcnArchName` (`gfx1100`, `gfx90a:sramecc+:xnack-`, …) — the arch the module
/// cache keys and names its blob by.
///
/// Empty when the value does not look like an arch at all, which is how a layout that moved under
/// us degrades: the caller then declines to cache rather than risk one file for two archs.
pub(crate) fn arch_supports_wmma(arch: &str) -> bool {
    arch.starts_with("gfx11") || arch.starts_with("gfx12")
}

pub(crate) fn device_arch_name(device: c_int) -> String {
    let name = prop_str(&device_prop(device).gcn_arch_name);
    if name.starts_with("gfx") {
        name
    } else {
        String::new()
    }
}

/// VRAM headroom (bytes) kept free when placing KV in VRAM under `INFR_KV_OVERFLOW`: the spill
/// decision reserves this much so the per-forward activation scratch (the pooled GEMV/attention/FFN
/// buffers, whose peak scales with the prefill ubatch), the weight-dequant cache, and the rocBLAS
/// workspace all still have room after the KV cache lands. Once `free - reserve < bytes` the buffer
/// (and every later one, as the budget only shrinks) spills to host RAM; a VRAM `hipMalloc` failure
/// ALSO spills, so the reserve just moves the spill *before* the card is bone dry — otherwise those
/// scratch allocations OOM mid-forward (the exec pool panics, it is infallible by contract).
///
/// Default: 12% of total VRAM, floored at 2 GiB — enough for a several-hundred-row prefill on a
/// large-vocab model. `INFR_KV_OVERFLOW_RESERVE_MB` overrides it (raise it if a big prefill ubatch
/// still OOMs the scratch pool; lower it to keep more KV resident when the model's scratch is small).
fn kv_overflow_vram_reserve(cfg: &Config, total_vram: u64) -> u64 {
    reserve_bytes(total_vram, cfg.kv.overflow_reserve_mb)
}

/// `INFR_KV_OVERFLOW=1` opt-in: spill the KV cache to host RAM (read by attention over PCIe) when
/// it would not fit VRAM. Empty / `0` = off (unchanged VRAM-only KV). Mirrors the Vulkan backend's
/// own local `kv_overflow_enabled`.
fn kv_overflow_enabled(cfg: &Config) -> bool {
    cfg.kv.overflow
}

/// Nouns for the KV placement banner (see [`spill_report_line`], which owns the skeleton every
/// spill class shares). ROCm's host allocations are `hipHostMalloc`'d page-locked pages, which the
/// wording names because the pinning is what makes the PCIe read possible.
const KV_SPILL: SpillNouns<'static> = SpillNouns {
    env: "INFR_KV_OVERFLOW",
    noun: "KV buffers",
    resident_note: "no PCIe KV reads.",
    spill_note: "page-locked SYSTEM RAM — attention reads those K/V over PCIe (PCIe-bound on the \
                 spilled layers). Spilled KV is exempt from VRAM.",
};

/// Nouns for the dense-weight placement banner — the same skeleton, a different class.
const WEIGHT_SPILL: SpillNouns<'static> = SpillNouns {
    env: "INFR_ROCM_WEIGHT_OVERFLOW",
    noun: "weight banks",
    resident_note: "no PCIe weight reads.",
    spill_note: "page-locked SYSTEM RAM — the native Linear/EmbedGather GEMV reads those over \
                 PCIe (PCIe-bound on the spilled banks). Spilled weights are exempt from VRAM.",
};

/// Diagnostic cumulative cap (MiB) on KV-in-VRAM bytes before spilling the rest to host:
/// `INFR_KV_OVERFLOW_VRAM_MB`. Unset ⇒ no cap (VRAM-first up to the real headroom). At 0 it forces
/// the whole KV cache to host — makes the spill path reproducible on models that would otherwise
/// fit. Ignored when `INFR_KV_OVERFLOW` is off. Mirrors the Vulkan backend's `kv_overflow_vram_cap`.
fn kv_overflow_vram_cap(cfg: &Config) -> Option<u64> {
    mib_bytes(cfg.kv.overflow_vram_mb)
}

/// Cumulative cap (MiB) on weight-in-VRAM bytes before spilling the rest to host under
/// Optional diagnostic cap on resident weights, combined with the configured device budget.
/// Zero forces the entire weight set into mapped host memory.
fn weight_overflow_vram_cap(rocm_paging: &crate::config::RocmPagingCfg) -> Option<u64> {
    mib_bytes(rocm_paging.rocm_weight_vram_mb)
}

/// VRAM headroom (bytes) kept free when placing weights in VRAM under `INFR_ROCM_WEIGHT_OVERFLOW`.
/// Weights load FIRST (before the KV cache and before any per-forward activation scratch), so this
/// reserve is what leaves room for those later consumers: the KV cache (which may itself spill under
/// `INFR_KV_OVERFLOW`, but wants VRAM first), the paged-MoE expert arena, and the pooled
/// GEMV/attention/FFN scratch whose peak scales with the prefill ubatch + the token_embd/uncovered
/// dequant→f16 cache. Once `free - reserve < bytes` the bank (and every later one, as the budget
/// only shrinks) spills to host RAM. Default: 12% of total VRAM floored at 2 GiB, same as the KV
/// reserve; `INFR_ROCM_WEIGHT_OVERFLOW_RESERVE_MB` overrides it (raise it to keep more headroom for
/// a big KV context / MoE arena, lower it to keep more weights resident on a weight-dominated dense
/// model).
fn weight_overflow_vram_reserve(rocm_paging: &crate::config::RocmPagingCfg, total_vram: u64) -> u64 {
    reserve_bytes(total_vram, rocm_paging.rocm_weight_reserve_mb)
}

/// Human-readable byte count for the KV-overflow placement banner.
fn fmt_bytes(n: u64) -> String {
    const U: [&str; 4] = ["B", "KiB", "MiB", "GiB"];
    let mut v = n as f64;
    let mut i = 0;
    while v >= 1024.0 && i < U.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{n} B")
    } else {
        format!("{v:.2} {}", U[i])
    }
}

// ── RocmBuffer ───────────────────────────────────────────────────────────────

/// Monotonic source of [`RocmBuffer::uid`]. Process-wide (not per-backend) so a uid is unique
/// across every backend alive in the process — two models, `infr serve`, the multi-GPU paths.
/// `u64` and never reused: at one allocation per nanosecond it wraps in ~584 years.
static NEXT_BUFFER_UID: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(1);

/// Stamp the next allocation identity. See [`RocmBuffer::uid`].
pub(crate) fn next_buffer_uid() -> u64 {
    NEXT_BUFFER_UID.fetch_add(1, std::sync::atomic::Ordering::Relaxed)
}

/// The dequant→f16 weight cache: (bound-buffer device address, byte length) → (that buffer's
/// [`uid`](RocmBuffer::uid), the dequantized f16 device buffer). See
/// [`RocmBackend::weight_cache`] for why the uid is carried alongside the address key.
pub(crate) type WeightCache = Mutex<std::collections::HashMap<(usize, usize), (u64, RocmBuffer)>>;

/// A device buffer. Normally `hipMalloc`'d VRAM; for the `INFR_KV_OVERFLOW` spill path it is a
/// `hipHostMalloc`'d, page-locked, device-mapped HOST allocation (`host_ptr` set), whose device
/// alias (`ptr`, from `hipHostGetDevicePointer`) the KV kernels bind and read/write over PCIe.
pub struct RocmBuffer {
    /// Device pointer (null if len == 0). For a host-spilled KV buffer this is the device alias of
    /// `host_ptr`, so `WriteKv`/`Attention` bind it exactly like a VRAM pointer.
    pub(crate) ptr: *mut c_void,
    /// Byte length.
    pub(crate) len: usize,
    /// Whether `drop` should call `hipFree` (false for a slice/view into another buffer, and for a
    /// host-spilled buffer which is freed via `hipHostFree(host_ptr)` instead).
    pub(crate) owned: bool,
    /// Non-null only for a `hipHostMalloc`'d spilled buffer (KV cache under `INFR_KV_OVERFLOW`, or a
    /// dense weight bank under `INFR_ROCM_WEIGHT_OVERFLOW`): the HOST pointer, freed with
    /// `hipHostFree` in `drop` (which takes the host pointer, not the device alias in `ptr`).
    pub(crate) host_ptr: *mut c_void,
    /// **Allocation identity.** A process-unique serial stamped on every real allocation and NEVER
    /// reused. A device ADDRESS is not an identity: `hipFree` returns the block to HIP's allocator
    /// and the very next same-sized `hipMalloc` hands the same address back for entirely different
    /// contents. Anything that memoizes per-buffer derived state (the dequant→f16
    /// [`weight_cache`](RocmBackend::weight_cache)) must therefore compare uids, not pointers.
    /// A non-owning VIEW inherits the uid of the allocation it aliases; a fresh pool draw gets a
    /// fresh uid (it is a new logical buffer even when the bytes behind it are recycled).
    pub(crate) uid: u64,
    pub(crate) weight_placement: Option<Arc<Mutex<WeightPlacement>>>,
}

#[derive(Default)]
pub(crate) struct WeightPlacement {
    vram: u64,
    host: u64,
}

// Raw device pointers are Send/Sync (they identify a VRAM region, not a CPU address).
unsafe impl Send for RocmBuffer {}
unsafe impl Sync for RocmBuffer {}

impl RocmBuffer {
    /// Allocate `bytes` of **zero-initialized** device memory (calloc contract), returning
    /// `Err` if `hipMalloc` (OOM) or the `hipMemset` zero-fill fails — both are recoverable,
    /// never a panic. A failed `hipMemset` MUST error: silently handing back uninitialized VRAM
    /// breaks the calloc contract (`infr_core::backend::Backend::alloc`) and yields the classic
    /// CPU-works/GPU-garbage trap.
    pub fn try_alloc(bytes: usize, _stream: ffi::hipStream_t) -> Result<Self> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            let rc = unsafe { ffi::hipMalloc(&mut ptr, bytes) };
            if rc != HIP_SUCCESS {
                return Err(be(format!("hipMalloc({bytes}): rc={rc}")));
            }
            // Zero-init (calloc contract) — a failed memset is fatal, not ignorable.
            let rc = unsafe { ffi::hipMemset(ptr, 0, bytes) };
            if rc != HIP_SUCCESS {
                unsafe { ffi::hipFree(ptr) };
                return Err(be(format!("hipMemset({bytes}): rc={rc}")));
            }
        }
        Ok(Self {
            ptr,
            len: bytes,
            owned: true,
            host_ptr: std::ptr::null_mut(),
            uid: next_buffer_uid(),
            weight_placement: None,
        })
    }

    /// Allocate device memory WITHOUT zero-init, returning `Err` on `hipMalloc` failure (OOM).
    /// Only for buffers whose full extent is written before any read (e.g. weights uploaded
    /// immediately).
    pub fn try_alloc_uninit(bytes: usize, _stream: ffi::hipStream_t) -> Result<Self> {
        let mut ptr: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            let rc = unsafe { ffi::hipMalloc(&mut ptr, bytes) };
            if rc != HIP_SUCCESS {
                return Err(be(format!("hipMalloc({bytes}): rc={rc}")));
            }
        }
        Ok(Self {
            ptr,
            len: bytes,
            owned: true,
            host_ptr: std::ptr::null_mut(),
            uid: next_buffer_uid(),
            weight_placement: None,
        })
    }

    /// Allocate one buffer in HOST memory (page-locked, device-mapped) — the shared spill path for
    /// both `INFR_KV_OVERFLOW` (KV cache, Slice 34) and `INFR_ROCM_WEIGHT_OVERFLOW` (dense weight
    /// banks, Slice 35). Returns `Err` on `hipHostMalloc` failure so overflow mode degrades
    /// gracefully rather than aborting. The device alias (`ptr`, from `hipHostGetDevicePointer`) is
    /// what the WriteKv/Attention or native Linear/EmbedGather GEMV kernels bind; the device
    /// reads/writes it directly over PCIe with NO explicit per-token copy and NO kernel changes.
    ///
    /// `zero_init` honors the calloc contract for buffers read before written (KV padding rows):
    /// a plain host `write_bytes` — CPU-addressable, no device memset/sync. Weight banks are
    /// overwritten in full by the immediate `upload`, so they pass `false` and skip the memset of a
    /// multi-GiB region.
    pub fn try_alloc_host(bytes: usize, zero_init: bool) -> Result<Self> {
        let mut host_ptr: *mut c_void = std::ptr::null_mut();
        let mut dev_ptr: *mut c_void = std::ptr::null_mut();
        if bytes > 0 {
            let rc = unsafe {
                ffi::hipHostMalloc(
                    &mut host_ptr,
                    bytes,
                    ffi::HIP_HOST_MALLOC_PORTABLE | ffi::HIP_HOST_MALLOC_MAPPED,
                )
            };
            if rc != HIP_SUCCESS {
                return Err(be(format!("hipHostMalloc({bytes}): rc={rc}")));
            }
            if zero_init {
                // Zero-init on the host side (calloc contract) — CPU-addressable, no device sync.
                unsafe { std::ptr::write_bytes(host_ptr as *mut u8, 0, bytes) };
            }
            let rc = unsafe { ffi::hipHostGetDevicePointer(&mut dev_ptr, host_ptr, 0) };
            if rc != HIP_SUCCESS {
                unsafe { ffi::hipHostFree(host_ptr) };
                return Err(be(format!("hipHostGetDevicePointer: rc={rc}")));
            }
        }
        Ok(Self {
            ptr: dev_ptr,
            len: bytes,
            owned: true,
            host_ptr,
            uid: next_buffer_uid(),
            weight_placement: None,
        })
    }

    /// Zero-initialized device memory, panicking on failure. Convenience for the exec-internal
    /// scratch path (activations/intermediates) where a fallible signature would ripple through
    /// every op; the recoverable trait-level entry points use [`try_alloc`](Self::try_alloc).
    pub fn alloc(bytes: usize, stream: ffi::hipStream_t) -> Self {
        Self::try_alloc(bytes, stream).expect("hipMalloc/hipMemset (exec scratch)")
    }

    /// Alias for [`alloc`](Self::alloc) — zero-initialized device memory (calloc contract).
    pub fn alloc_zero(bytes: usize, stream: ffi::hipStream_t) -> Self {
        Self::alloc(bytes, stream)
    }

    /// Upload host bytes to this device buffer.
    pub fn upload(&mut self, src: &[u8], _stream: ffi::hipStream_t) {
        if src.is_empty() || self.ptr.is_null() {
            return;
        }
        let n = src.len().min(self.len);
        let rc = unsafe {
            ffi::hipMemcpy(
                self.ptr,
                src.as_ptr() as *const c_void,
                n,
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if rc != HIP_SUCCESS {
            panic!("hipMemcpy H2D: rc={rc}");
        }
    }

    /// Download device bytes to host.
    // `stream` is an opaque HIP handle passed straight to the driver, not a Rust-dereferenced
    // pointer — the not_unsafe_ptr_arg_deref lint doesn't apply to a handle-passing helper.
    #[allow(clippy::not_unsafe_ptr_arg_deref)]
    pub fn download(&self, dst: &mut [u8], stream: ffi::hipStream_t) {
        if dst.is_empty() || self.ptr.is_null() {
            return;
        }
        let n = dst.len().min(self.len);
        let rc = unsafe {
            ffi::hipMemcpy(
                dst.as_mut_ptr() as *mut c_void,
                self.ptr,
                n,
                HIP_MEMCPY_DEVICE_TO_HOST,
            )
        };
        if rc != HIP_SUCCESS {
            panic!("hipMemcpy D2H: rc={rc}");
        }
        // Wait for the copy to finish
        unsafe { ffi::hipStreamSynchronize(stream) };
    }
}

impl Buffer for RocmBuffer {
    fn len_bytes(&self) -> usize {
        self.len
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

// ── BufferPool ───────────────────────────────────────────────────────────────

/// Round a byte request up to its pool bucket. Distinct-but-close sizes share a bucket so a
/// prefill (m=N) row and a decode (m=1) row of the same op don't fragment the free-list too
/// finely; 256 B granularity keeps waste ≤ 256 B/alloc while the same graph replayed every
/// decode step maps to the exact same buckets → perfect reuse, zero churn.
pub(crate) fn bucket_bytes(bytes: usize) -> usize {
    const GRAN: usize = 256;
    bytes.max(1).div_ceil(GRAN) * GRAN
}

/// A free-list of reusable device scratch allocations, keyed by bucket byte size. Op scratch
/// (`zero_dev` / transient GEMV buffers) is drawn from here and returned at end-of-forward
/// instead of `hipMalloc`/`hipFree`'d per op — on a blocking stream each malloc/free implicitly
/// syncs the device, so the per-op allocation churn (not the explicit sync) was the decode
/// bottleneck. The pool lives on the backend, so it persists across decode replay steps and the
/// hot loop allocates nothing after the first pass.
pub(crate) struct BufferPool {
    free: std::collections::HashMap<usize, Vec<*mut c_void>>,
}

// The pool holds raw device pointers (VRAM regions, not CPU addresses) — Send/Sync like RocmBuffer.
unsafe impl Send for BufferPool {}
unsafe impl Sync for BufferPool {}

impl BufferPool {
    pub(crate) fn new() -> Self {
        Self {
            free: std::collections::HashMap::new(),
        }
    }

    /// Get a device pointer for `bucket` bytes (already rounded via [`bucket_bytes`]): reuse a
    /// free one if present, else `hipMalloc` a fresh bucket-sized allocation. Panics on OOM — the
    /// exec-internal scratch path, like [`RocmBuffer::alloc`], is infallible by contract.
    pub(crate) fn take_for_size(
        &mut self,
        bucket: usize,
        reuse_larger: bool,
    ) -> (*mut c_void, usize) {
        if let Some(p) = self.free.get_mut(&bucket).and_then(Vec::pop) {
            return (p, bucket);
        }
        if reuse_larger {
            let limit = bucket.saturating_mul(2);
            let best = self
                .free
                .iter()
                .filter(|(size, entries)| {
                    **size >= bucket && **size <= limit && !entries.is_empty()
                })
                .map(|(&size, _)| size)
                .min();
            if let Some(size) = best {
                let ptr = self.free.get_mut(&size).unwrap().pop().unwrap();
                return (ptr, size);
            }
        }
        let mut ptr: *mut c_void = std::ptr::null_mut();
        let rc = unsafe { ffi::hipMalloc(&mut ptr, bucket) };
        if rc != HIP_SUCCESS {
            panic!("BufferPool hipMalloc({bucket}): rc={rc}");
        }
        (ptr, bucket)
    }

    /// Return a pointer to its bucket free-list for reuse by the next op / forward pass.
    pub(crate) fn give(&mut self, bucket: usize, ptr: *mut c_void) {
        self.free.entry(bucket).or_default().push(ptr);
    }
}

impl Drop for BufferPool {
    fn drop(&mut self) {
        for (_, v) in self.free.drain() {
            for p in v {
                if !p.is_null() {
                    unsafe { ffi::hipFree(p) };
                }
            }
        }
    }
}

impl Drop for RocmBuffer {
    fn drop(&mut self) {
        if !self.owned {
            return;
        }
        // A host-spilled KV buffer (KV overflow): free the HOST allocation via `hipHostFree`; its
        // device alias in `ptr` is NOT separately `hipFree`d (it is not an independent allocation).
        if !self.host_ptr.is_null() {
            unsafe { ffi::hipHostFree(self.host_ptr) };
        } else if !self.ptr.is_null() {
            unsafe { ffi::hipFree(self.ptr) };
        }
        if let Some(placement) = &self.weight_placement {
            let mut placement = placement.lock().unwrap();
            if self.host_ptr.is_null() {
                placement.vram -= self.len as u64;
            } else {
                placement.host -= self.len as u64;
            }
        }
    }
}

// ── RocmBackend ──────────────────────────────────────────────────────────────

/// The ROCm/HIP compute backend.
pub struct RocmBackend {
    /// Active device index.
    device: c_int,
    /// Non-blocking stream for all work.
    stream: ffi::hipStream_t,
    /// Compiled kernel module + function cache.
    pipelines: Pipelines,
    /// Dequantized-weight cache: (bound-buffer device address, byte length) → (the bound buffer's
    /// [`uid`](RocmBuffer::uid), f16 device buffer).
    ///
    /// The address is only the *slot*; the uid is the *identity*. `hipFree` returns a block to HIP's
    /// allocator and the next same-sized `hipMalloc` hands the same address straight back, so
    /// (address, length) alone collides whenever a weight buffer is freed and a DIFFERENT weight of
    /// the SAME size takes its place — which is the common case, not an exotic one (an expert bank's
    /// gate/up/down are byte-identical in size, as are the per-layer banks of any uniform model).
    /// The old (address, length) key served the stale dequant on that collision: silently wrong
    /// weights, no error, output wrong by ~200%. So a hit is served only when the stored uid matches
    /// the bound buffer's; a uid mismatch means the address was recycled and the entry is REPLACED
    /// (which frees the stale dequant, keeping the map bounded by live weight buffers).
    pub(crate) weight_cache: WeightCache,
    /// Reusable op-scratch pool (see [`BufferPool`]). Persists across `execute` calls so the
    /// decode replay loop draws from the free-list instead of `hipMalloc`/`hipFree` per op.
    pub(crate) pool: Mutex<BufferPool>,
    /// rocBLAS handle for the OPT-IN Slice-26 f16 prefill GEMM (`INFR_ROCM_BLAS=1`). `null` by
    /// default (and if `rocblas_create_handle` fails), so the prefill path uses the int8 WMMA kernel.
    rocblas: ffi::rocblas_handle,
    /// Active weight-load progress bar.
    weight_pb: Arc<Mutex<Option<indicatif::ProgressBar>>>,
    /// Paged MoE expert cache (Slice 33 — see `crate::pager`). `Some` only when the loaded model's
    /// expert banks are paged (too big to keep resident, or forced via `INFR_ROCM_EXPERT_BUDGET`);
    /// `None` (the common case) means every expert is resident, zero change. `Backend::moe_paged`
    /// reads this.
    pub(crate) moe_pager: Mutex<Option<crate::pager::RocmMoePager>>,
    gpu_moe_pager: Option<Mutex<crate::gpu_pager::GpuMoePager>>,
    weight_vram_cap: Option<u64>,
    weight_ram_cap: Option<u64>,
    weight_placement: Arc<Mutex<WeightPlacement>>,
    /// Dense-weight prefetch ring (Slice 37 — see `crate::weight_pager`). Lazily built on the first
    /// `execute` that sees a spilled-native dense Linear bank under `INFR_ROCM_WEIGHT_OVERFLOW`;
    /// `None` (the common case) means no dense bank is spilled, zero change. Streams the NEXT
    /// spilled bank into a VRAM staging slot on a copy stream while the current layer computes, so
    /// the Linear GEMV reads a resident slot instead of the bank over PCIe.
    pub(crate) weight_ring: Mutex<Option<crate::weight_pager::RocmWeightRing>>,
    /// VRAM-first KV-overflow placement tally (`INFR_KV_OVERFLOW`): how many `BufferUsage::KvCache`
    /// buffers (and how many bytes) landed in device-local VRAM vs spilled to host RAM. Fed by the
    /// `alloc` KvCache branch, drained once by `kv_overflow_report`. Zero unless the flag is on.
    /// The bookkeeping (and the cumulative-cap gate) is the shared [`SpillTally`].
    kv_spill: SpillTally,
    /// VRAM-first WEIGHT-overflow placement tally (`INFR_ROCM_WEIGHT_OVERFLOW`, Slice 35): how many
    /// `BufferUsage::Weights`/`HostWeights` banks (and how many bytes) landed in device-local VRAM
    /// vs spilled to page-locked host RAM. Fed by the `alloc`/`alloc_uninit` weight branch, drained
    /// once by `weight_overflow_report` (printed on the first `execute`). Zero unless the flag is on.
    wt_spill: SpillTally,
    /// One-shot latch so the weight-overflow banner prints exactly once, on the first `execute`
    /// (after the whole weight-load walk has run). `false` until printed.
    wt_reported: std::sync::atomic::AtomicBool,
    /// The engine configuration this backend reads its knobs from — one value, HANDED IN by the
    /// caller ([`RocmBackend::new_with`]), held for the backend's whole life, and borrowed (never
    /// cloned) at every read site including the per-forward `execute_graph` walk
    /// (`docs/config-plan.md` R4/R6). S6 replaced S2's `Config::load_from_env()` bridge with it.
    cfg: Arc<Config>,
    rocm: crate::config::RocmCfg,
    rocm_paging: crate::config::RocmPagingCfg,
}

// The backend owns streams and device handles which are Send/Sync.
unsafe impl Send for RocmBackend {}
unsafe impl Sync for RocmBackend {}

impl RocmBackend {
    /// Borrowed engine configuration — every knob this backend steers on. A REFERENCE, never a
    /// clone: `execute_graph` reads it per forward and the kernel-tier helpers read it per op
    /// (`docs/config-plan.md` R6).
    ///
    /// `pub` so `infr-llama`'s seam and this crate's own probes can read the knobs off the backend
    /// they already hold instead of growing a second env-sourced config.
    pub fn cfg(&self) -> &Config {
        &self.cfg
    }

    /// `Default` < environment, for the [`new`](Self::new) entry point that is handed no
    /// [`Config`] — this crate's own tests/examples and external library callers. Fallible for the
    /// same reason `VulkanBackend::cfg_from_env` is (S5a): the five LOUD keys (`INFR_SG`,
    /// `INFR_SUBMIT_DISPATCHES`, the three device lists) are `Config`-sourced now, so swallowing a
    /// layer error would silently drop a rejection.
    fn cfg_from_env() -> Result<Arc<Config>> {
        let layer = infr_core::config::ConfigLayer::env().map_err(|e| be(e.to_string()))?;
        Ok(Arc::new(Config::load_from_layers(&[layer])))
    }

    /// Create a ROCm backend on `device_id`, resolving `Default` < environment for itself. Every
    /// caller inside `infr-llama` passes its own `Arc<Config>` to
    /// [`new_with`](Self::new_with) instead.
    pub fn new(device_id: c_int) -> Result<Self> {
        Self::new_with(device_id, Self::cfg_from_env()?)
    }

    /// **The real constructor (S6).** Build a backend on `device_id`, reading every knob — the
    /// rocBLAS opt-in, the kernel tiers, the pager/prefetch diagnostics, the KV/weight overflow
    /// budgets — from the `cfg` the caller hands in rather than the process environment.
    pub fn new_with(device_id: c_int, cfg: Arc<Config>) -> Result<Self> {
        Self::new_with_rocm_cfg(
            device_id,
            cfg,
            crate::config::RocmCfg::from_env(),
            crate::config::RocmPagingCfg::from_env(),
        )
    }

    /// Constructor with explicit `RocmCfg` (used by tests to avoid process-env overrides).
    pub fn new_with_rocm(
        device_id: c_int,
        cfg: Arc<Config>,
        rocm: crate::config::RocmCfg,
    ) -> Result<Self> {
        Self::new_with_rocm_cfg(device_id, cfg, rocm, crate::config::RocmPagingCfg::default())
    }

    fn new_with_rocm_cfg(
        device_id: c_int,
        cfg: Arc<Config>,
        mut rocm: crate::config::RocmCfg,
        rocm_paging: crate::config::RocmPagingCfg,
    ) -> Result<Self> {
        let mut count: c_int = 0;
        let rc = unsafe { ffi::hipGetDeviceCount(&mut count) };
        if rc != HIP_SUCCESS {
            return Err(be(format!("hipGetDeviceCount: rc={rc}")));
        }
        if count == 0 {
            return Err(be("no HIP-capable devices found"));
        }
        if device_id >= count {
            return Err(be(format!(
                "HIP device {device_id} out of range (count={count})"
            )));
        }

        let device: c_int = device_id;
        let rc = unsafe { ffi::hipSetDevice(device) };
        if rc != HIP_SUCCESS {
            return Err(be(format!("hipSetDevice({device}): rc={rc}")));
        }

        let mut stream: ffi::hipStream_t = std::ptr::null_mut();
        let rc = unsafe { ffi::hipStreamCreate(&mut stream) };
        if rc != HIP_SUCCESS {
            return Err(be(format!("hipStreamCreate: rc={rc}")));
        }

        // One-line device banner (stderr), the twin of the Vulkan backend's: which GPU was picked
        // and what it says about itself — the first thing to check on a portability bug report,
        // and the reason these numbers are worth reading at all now that they come off the layout
        // HIP actually writes (they used to say `cu:1024` on every device). `cu` is HIP's
        // `multiProcessorCount`, which on RDNA counts WORKGROUP PROCESSORS — half the CU count
        // `rocminfo` prints. Printed on every `RocmBackend::new_with`, no process-wide dedup, so
        // one line genuinely means one backend construction.
        let props = device_prop(device);
        let arch_name = prop_str(&props.gcn_arch_name);
        if !arch_supports_wmma(&arch_name) {
            rocm.no_wmma = true;
            rocm.attn_flash_wmma = false;
            rocm.coop = false;
            rocm.a_global = false;
        }
        eprintln!(
            "[infr] GPU: {} ({}) | cu:{} shared:{}KB warp:{} | ROCm/HIP",
            prop_str(&props.name),
            arch_name,
            props.multi_processor_count,
            props.shared_mem_per_block / 1024,
            props.warp_size,
        );

        let pipelines = Pipelines::build(device, &rocm)?;

        // rocBLAS handle for the OPT-IN f16 prefill GEMM (Slice 26), bound once to our work stream.
        // OFF by default: the isolated GEMM wins 3.6-5.9× (examples/blas_probe), but the per-forward
        // dequant→f16 tax makes it a NET LOSS end-to-end (~0.88× pp512 on 0.6B-8B) AND its transient
        // f16 pool buffers reintroduce the Phase-3 VRAM blowup (OOM on 8B). So the default prefill
        // path stays on the hand int8 WMMA kernel; `INFR_ROCM_BLAS=1` opts into the library GEMM for
        // experimentation. A create failure is non-fatal — the handle stays null and WMMA is used.
        let mut rocblas: ffi::rocblas_handle = std::ptr::null_mut();
        if rocm.blas || (!arch_supports_wmma(&arch_name) && !rocm.no_blas) {
            let rc = unsafe { ffi::rocblas_create_handle(&mut rocblas) };
            if rc == ffi::ROCBLAS_STATUS_SUCCESS {
                unsafe { ffi::rocblas_set_stream(rocblas, stream) };
                if let (Ok(wa), Ok(wb), Ok(wc)) = (
                    RocmBuffer::try_alloc(16 * 16 * 2, stream),
                    RocmBuffer::try_alloc(16 * 16 * 2, stream),
                    RocmBuffer::try_alloc(16 * 16 * 4, stream),
                ) {
                    let alpha: f32 = 1.0;
                    let beta: f32 = 0.0;
                    unsafe {
                        let _ = ffi::rocblas_gemm_ex(
                            rocblas,
                            ffi::ROCBLAS_OPERATION_TRANSPOSE,
                            ffi::ROCBLAS_OPERATION_NONE,
                            16,
                            16,
                            16,
                            &alpha as *const f32 as *const c_void,
                            wa.ptr,
                            ffi::ROCBLAS_DATATYPE_F16_R,
                            16,
                            wb.ptr,
                            ffi::ROCBLAS_DATATYPE_F16_R,
                            16,
                            &beta as *const f32 as *const c_void,
                            wc.ptr,
                            ffi::ROCBLAS_DATATYPE_F32_R,
                            16,
                            wc.ptr,
                            ffi::ROCBLAS_DATATYPE_F32_R,
                            16,
                            ffi::ROCBLAS_DATATYPE_F32_R,
                            ffi::ROCBLAS_GEMM_ALGO_STANDARD,
                            0,
                            0,
                        );
                        ffi::hipStreamSynchronize(stream);
                    }
                }
            } else {
                rocblas = std::ptr::null_mut();
            }
        }

        // Reserve room inside the configured budget for KV, transient allocations and
        // the expert arenas. Dense prefetch and the GPU expert cache draw from this headroom.
        const GIB: u64 = 1 << 30;
        let vram_budget = cfg.device.vram_budget.map(|budget| {
            let total = props.total_global_mem as u64;
            budget.resolve(total).min(total)
        });
        let working_vram = vram_budget.map_or(7 * GIB, |cap| {
            // Room for larger expert banks and attention scratch on high-budget models.
            let extra = cap.saturating_sub(50 * GIB).min(30 * GIB) / 10;
            (cap / 7).min(7 * GIB) + extra
        });
        let arena_cap = (working_vram / 2).min(5 * GIB) as usize;
        let weight_vram_cap = vram_budget
            .map(|cap| cap - working_vram)
            .into_iter()
            .chain(weight_overflow_vram_cap(&rocm_paging))
            .min();
        let weight_ram_cap = cfg.device.ram_budget.and_then(|budget| {
            infr_core::hostmem::total_bytes().map(|total| budget.resolve(total))
        });
        let gpu_moe_pager = (vram_budget.is_some() || rocm_paging.rocm_weight_overflow)
            .then(|| Mutex::new(crate::gpu_pager::GpuMoePager::new(arena_cap)));

        Ok(Self {
            device,
            stream,
            pipelines,
            weight_cache: Mutex::new(std::collections::HashMap::new()),
            pool: Mutex::new(BufferPool::new()),
            rocblas,
            weight_pb: Arc::new(Mutex::new(None)),
            moe_pager: Mutex::new(None),
            gpu_moe_pager,
            weight_vram_cap,
            weight_ram_cap,
            weight_placement: Arc::default(),
            weight_ring: Mutex::new(None),
            kv_spill: SpillTally::default(),
            wt_spill: SpillTally::default(),
            wt_reported: std::sync::atomic::AtomicBool::new(false),
            cfg,
            rocm,
            rocm_paging,
        })
    }

    /// Allocate one KV-cache buffer under `INFR_KV_OVERFLOW`, VRAM-first: keep it resident in VRAM
    /// while the live free budget (minus [`KV_OVERFLOW_VRAM_RESERVE`], and under the diagnostic
    /// `INFR_KV_OVERFLOW_VRAM_MB` cumulative cap) still fits it; otherwise — and for every later
    /// buffer, since the budget only shrinks — place it in page-locked, device-mapped HOST RAM read
    /// by attention over PCIe. A VRAM `hipMalloc` failure at the exact budget edge ALSO spills
    /// rather than propagating: overflow mode degrades to host, never hard-errors. Bumps the
    /// resident/spilled tally for the one-shot `kv_overflow_report` banner.
    fn alloc_kv_overflow(&self, bytes: usize) -> Result<Box<dyn Buffer>> {
        let cap_ok = self
            .kv_spill
            .admits(kv_overflow_vram_cap(&self.cfg), bytes as u64);
        let (free, total) = self.vram_info();
        let reserve = kv_overflow_vram_reserve(&self.cfg, total as u64);
        let budget_ok = (free as u64) >= bytes as u64 + reserve;
        if cap_ok && budget_ok {
            if let Ok(buf) = RocmBuffer::try_alloc(bytes, self.stream) {
                self.kv_spill.record_vram(bytes as u64);
                return Ok(Box::new(buf));
            }
        }
        let buf = RocmBuffer::try_alloc_host(bytes, true)?;
        self.kv_spill.record_host(bytes as u64);
        Ok(Box::new(buf))
    }

    /// Place weights device-first while preserving the runtime reserve. Host allocations
    /// are pinned and mapped for expert page-ins or existing dense kernels.
    fn alloc_weight_overflow(&self, bytes: usize, zero: bool) -> Result<Box<dyn Buffer>> {
        let mut placement = self.weight_placement.lock().unwrap();
        let cap_ok = self
            .weight_vram_cap
            .is_none_or(|cap| cap.saturating_sub(placement.vram) >= bytes as u64);
        let (free, total) = self.vram_info();
        let reserve = self.cfg.device.vram_reserve.map_or_else(
            || weight_overflow_vram_reserve(&self.rocm_paging, total as u64),
            |spec| spec.resolve(total as u64),
        );
        let budget_ok = (free as u64).saturating_sub(reserve) >= bytes as u64;
        if cap_ok && budget_ok {
            let allocated = if zero {
                RocmBuffer::try_alloc(bytes, self.stream)
            } else {
                RocmBuffer::try_alloc_uninit(bytes, self.stream)
            };
            if let Ok(mut buf) = allocated {
                placement.vram += bytes as u64;
                buf.weight_placement = Some(self.weight_placement.clone());
                self.wt_spill.record_vram(bytes as u64);
                return Ok(Box::new(buf));
            }
        }
        if self
            .weight_ram_cap
            .is_some_and(|cap| cap.saturating_sub(placement.host) < bytes as u64)
        {
            return Err(be(format!(
                "ROCm mapped weights exceed device.ram_budget ({bytes}-byte allocation)"
            )));
        }
        let mut buf = RocmBuffer::try_alloc_host(bytes, zero)?;
        if bytes > 0 {
            placement.host += bytes as u64;
            buf.weight_placement = Some(self.weight_placement.clone());
        }
        self.wt_spill.record_host(bytes as u64);
        Ok(Box::new(buf))
    }

    /// Report placement once, after the weight-load walk and before the first forward.
    fn weight_overflow_report(&self) {
        if self.gpu_moe_pager.is_none() {
            return;
        }
        if self.wt_reported.swap(true, Ordering::Relaxed) {
            return;
        }
        let counts = self.wt_spill.counts();
        if let Some(spec) = self.cfg.device.vram_budget {
            let budget = spec.resolve(self.vram_info().1 as u64);
            eprintln!(
                "[rocm weight placement] vram_budget={} resident_weights={} ({} banks) \
                 mapped_host_weights={} ({} banks)",
                fmt_bytes(budget),
                fmt_bytes(counts.vram_bytes),
                counts.vram_bufs,
                fmt_bytes(counts.host_bytes),
                counts.host_bufs,
            );
        } else if let Some(line) = spill_report_line(counts, &WEIGHT_SPILL, fmt_bytes) {
            eprintln!("{line}");
        }
    }

    fn prepare_mapped_write(
        &self,
        buf: &RocmBuffer,
    ) -> Result<Option<MutexGuard<'_, crate::gpu_pager::GpuMoePager>>> {
        let pager = if buf.host_ptr.is_null() {
            None
        } else {
            self.gpu_moe_pager.as_ref().map(|p| p.lock().unwrap())
        };
        if let Some(pager) = pager.as_ref() {
            pager.invalidate_upload(buf.uid, self.stream)?;
        }
        Ok(pager)
    }

    /// Snapshot device-owned expert counters after the queued work has completed.
    pub fn gpu_moe_paging_stats(&self) -> Result<Option<crate::GpuMoePagingStats>> {
        let Some(pager) = &self.gpu_moe_pager else {
            return Ok(None);
        };
        let pager = pager.lock().unwrap();
        self.sync()?;
        let mut stats = pager.stats()?;
        stats.cpu_fallback_bytes = self
            .moe_pager
            .lock()
            .unwrap()
            .as_ref()
            .map_or(0, |p| p.cpu_fallback_bytes());
        Ok(Some(stats))
    }

    /// Read a device property field.
    fn prop(&self) -> ffi::hipDeviceProp_tR0000 {
        device_prop(self.device)
    }

    /// `(free, total)` device memory in bytes — the paged-MoE budget input and the peak-VRAM
    /// report. Returns `(0, 0)` if the query fails (a caller treats free==0 as "unknown").
    pub fn vram_info(&self) -> (usize, usize) {
        let (mut free, mut total) = (0usize, 0usize);
        let rc = unsafe { ffi::hipMemGetInfo(&mut free, &mut total) };
        if rc != HIP_SUCCESS {
            return (0, 0);
        }
        (free, total)
    }

    /// Install this model's paged-MoE session (see [`crate::pager::RocmMoePager`]), sized but with
    /// no tensor registered yet. Called by the seam BEFORE the weight-load walk, so
    /// `Backend::moe_paged` answers truthy and the first paged tensor's placeholder is registered
    /// as it is bound. The arenas allocate here (one contiguous VRAM buffer per pool).
    pub fn init_moe_pager(&self, layout: crate::pager::MoePagerLayout) -> Result<()> {
        let session = crate::pager::RocmMoePager::new(layout, self.stream, &self.cfg.paging, &self.rocm_paging)?;
        *self.moe_pager.lock().unwrap() = Some(session);
        Ok(())
    }

    /// Register one paged layer's role tensor with the session `init_moe_pager` installed. Panics
    /// if no session is installed (a caller bug: `init_moe_pager` must run first).
    pub fn register_paged_expert(
        &self,
        role: crate::pager::Role,
        buf_id: usize,
        source: crate::pager::ExpertSource,
    ) -> Result<()> {
        self.moe_pager
            .lock()
            .unwrap()
            .as_mut()
            .expect("register_paged_expert called before init_moe_pager")
            .register(role, buf_id, source)
    }

    /// `INFR_PAGER_STATS=1` hit/miss/eviction dump for the paged session (no-op when unpaged).
    pub fn print_moe_pager_stats(&self) {
        if let Some(p) = self.moe_pager.lock().unwrap().as_ref() {
            p.print_stats_if_enabled();
        }
    }
}

impl Backend for RocmBackend {
    fn name(&self) -> &str {
        "rocm"
    }

    fn capabilities(&self) -> Capabilities {
        let props = self.prop();
        Capabilities {
            name: "AMD ROCm/HIP".into(),
            f16: true,
            coopmat_f16: None,
            f8: false,
            coopmat_f8: None,
            // Phase 4: int8-activation dp4a decode GEMV is the default path for the covered
            // formats (Q4_K/Q6_K/Q8_0), quantizing the activation row to int8 and integer-dotting
            // (V_DOT4/`__builtin_amdgcn_sdot4`) against the native weight codes. These caps are
            // informational for the seam runner (it does not branch on them), but flipped to report
            // the backend honestly. Phase 5: prefill (m>1) runs on the RDNA3 wave32 int8 matrix
            // core (`__builtin_amdgcn_wmma_i32_16x16x16_iu8_w32`), so `coopmat_i8` reports the real
            // 16×16×16 tile.
            i8: true,
            i8_dot: true,
            coopmat_i8: if arch_supports_wmma(&prop_str(&props.gcn_arch_name)) {
                Some(COOPMAT_TILE_16)
            } else {
                None
            },
            bf16: false,
            coopmat_bf16: None,
            subgroup_min: 0,
            subgroup_max: 0,
            sg_pref: 0,
            integrated: false,
            // HIP's `multiProcessorCount`. On RDNA it counts WORKGROUP PROCESSORS, not the CUs
            // `rocminfo` prints (2 CUs per WGP): a 7900 XTX reports 48 for its 96 CUs. Advisory
            // only — nothing on this backend branches on it (see the field docs).
            compute_units: props.multi_processor_count.max(0) as u32,
            buffer_device_address: false,
            max_shared_memory_bytes: props.shared_mem_per_block as u32,
            unified_memory: false,
            // ── fusion dial (F1) ──
            // The bring-up dial started at "NOTHING fused" and was never revisited; F1 proved each
            // handler against the CPU reference (`tests/parity.rs`, the "F1 fusion gate" section)
            // and measured it on a 7900 XTX before setting it. Every value below is a measurement,
            // not a default.
            //
            // Kernel launches per decode token, the campaign's north star, before → after:
            //   Qwen3-0.6B Q4_K_M (dense, 28L)   563 → 507   (-9.9%)
            //   Qwen3.5-0.8B Q4_K_M (DeltaNet)   561 → 495   (-11.8%)
            //   Qwen3-30B-A3B Q4_K_M (MoE, 48L) 1059 → 1059  (no dense gate/up to fuse)
            //
            // A HIP-graph probe (Slice 31, `examples/graph_probe.rs`) measured replay at only
            // 12-18% off a ~3 µs/op launch path — ~2.5-3% of a token. Negative; stays off.
            decode_replay: false,
            // One `[2*nff, ne]` FFN projection + `Op::GatedActFused` instead of two Linears +
            // `GatedAct`. Qwen3-0.6B Q4_K_M tg128 126.3 → 137.3 t/s (+8.7%), pp512 +0.7%; the
            // qwen3 seam golden 0xfd63781ea3bfa785 is unmoved (the concat reorders no arithmetic —
            // each half is the same dot it always was, just issued in one dispatch). MoE-only archs
            // have no dense `ffn_gate.weight` and are unaffected (Qwen3-30B-A3B: flat, as expected).
            // NOTE this also opts the seam into the fused QKV upload (`fuse_qkv_decision` reads the
            // SAME capability), whose decode path GEMVs at a non-zero `w_off` — covered by
            // `linear_w_off_matches_cpu`. Mixed-precision Q4_K_M GGUFs (attn_v bumped to Q6_K) fail
            // that decision's uniform-dtype gate and keep the split form regardless.
            combined_gu: true,
            qsa_prepare: false,
            // OFF, and not for want of a kernel: `Op::EmbedGather` works (bit-exact for Q4_K), but
            // the native `embed_*` decode goes through `fin`, which deliberately ROUNDS EACH
            // ELEMENT TO f16 to reproduce the dequant→f16 cache the GEMV tiers are blessed against.
            // The host embed path it would replace dequantizes in exact f32, so the two disagree by
            // ~2.5e-4 relative on the Q6_K `token_embd` that llama.cpp's Q4_K_M recipe ships
            // (`embed_gather_q6k_native_matches_cpu` pins the gap) — enough to fork a greedy run:
            // the qwen3 seam golden moves to 0xe91c03c96815974c. And it does not pay for itself
            // even ignoring that: tg128 137.1 → 135.4 t/s (-1.2%, the one-thread-per-row gather is
            // slower than the 4 KB/token upload it saves) with pp512 +0.2% and the MoE flat. Turning
            // it on needs an exact-f32 sibling of the `deq_*` family first, and then a reason to.
            embed_gather: false,
            // Device-side stochastic sampling — 4 bytes read back per token instead of
            // the [vocab] logits download + host sampler, and the gpu_sample path is in the
            // same launch as the model (no separate cpu→gpu sync).  `sample_topk_matches_cpu`
            // verifies bit-identical sampling against the CPU reference across the full
            // Qwen3 vocab (151936).
            gpu_sample: true,
            sample_rows: false,
            // The `argmax` kernel is one block per row (`grid.x = rows`) and breaks ties by lowest
            // index through its shared-memory reduce, so it reproduces the reference first-max rule
            // exactly — `argmax_multirow_matches_cpu` checks id-for-id against the CPU at a real
            // 151936-wide vocab, including a planted duplicate maximum. No measurable perf change
            // today: this capability gates ONLY the MTP speculative-verify accept (`rows > 1`), and
            // the rows==1 decode argmax every backend owns is already emitted here. It is set
            // because it is TRUE — the m×vocab verify readback is a bug waiting for the first ROCm
            // `MtpHeadSession`, not something to rediscover then.
            argmax_rows: true,
            argmax_prob: true,
            // Fused per-head RMSNorm + SiLU z-gate (qwen35 DeltaNet): one dispatch instead of
            // `QkNorm`→`GatedAct`. BIT-IDENTICAL, not merely close — `gated_rmsnorm_matches_cpu`
            // measures max_err 0.0 between the fused op and the split pair on ROCm AND on the CPU.
            // Qwen3.5-0.8B Q4_K_M pp512 1216.8 → 1232.2 t/s (+1.3%), tg128 a wash (18.33 → 18.38);
            // all nine seam goldens unmoved. Kept for being free and strictly fewer launches.
            gated_rmsnorm: true,
            linear_pair_f32: false,
            linear_pair_q8: false,
            qwen_hc_down_inject: true,
            kv_swa_ring: false,
            graph_input_inplace: false,
        }
    }

    fn alloc(&self, bytes: usize, _usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        // Opt-in KV overflow (`INFR_KV_OVERFLOW`): place KV VRAM-first, spilling the tail to host
        // RAM read by attention over PCIe. Off by default ⇒ unchanged VRAM-only KV below. Only KV
        // buffers are eligible; weights/activations always stay device-local.
        if matches!(_usage, BufferUsage::KvCache) && kv_overflow_enabled(&self.cfg) {
            return self.alloc_kv_overflow(bytes);
        }
        let is_weight = matches!(_usage, BufferUsage::Weights | BufferUsage::HostWeights);
        let buf = if is_weight && self.gpu_moe_pager.is_some() {
            let b = self.alloc_weight_overflow(bytes, true)?;
            if let Some(pb) = self.weight_pb.lock().unwrap().as_ref() {
                pb.inc(bytes as u64);
            }
            return Ok(b);
        } else {
            // Zero-init (calloc contract); OOM or a failed zero-fill returns Err (recoverable).
            RocmBuffer::try_alloc(bytes, self.stream)?
        };
        // Advance weight progress bar for weight/host-weight allocations
        if is_weight {
            if let Some(pb) = self.weight_pb.lock().unwrap().as_ref() {
                pb.inc(bytes as u64);
            }
        }
        Ok(Box::new(buf))
    }

    fn alloc_uninit(&self, bytes: usize, usage: BufferUsage) -> Result<Box<dyn Buffer>> {
        let is_weight = matches!(usage, BufferUsage::Weights | BufferUsage::HostWeights);
        if is_weight && self.gpu_moe_pager.is_some() {
            let b = self.alloc_weight_overflow(bytes, false)?;
            if let Some(pb) = self.weight_pb.lock().unwrap().as_ref() {
                pb.inc(bytes as u64);
            }
            return Ok(b);
        }
        // Skip zero-init for weight buffers (they get uploaded immediately); OOM returns Err.
        let buf = RocmBuffer::try_alloc_uninit(bytes, self.stream)?;
        if is_weight {
            if let Some(pb) = self.weight_pb.lock().unwrap().as_ref() {
                pb.inc(bytes as u64);
            }
        }
        Ok(Box::new(buf))
    }

    fn upload(&self, dst: &dyn Buffer, src: &[u8]) -> Result<()> {
        let buf = dst
            .as_any()
            .downcast_ref::<RocmBuffer>()
            .expect("rocm backend: buffer is not a RocmBuffer");
        if src.is_empty() || buf.ptr.is_null() {
            return Ok(());
        }
        let n = src.len().min(buf.len);
        if !buf.host_ptr.is_null() {
            let _pager = self.prepare_mapped_write(buf)?;
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), buf.host_ptr.cast(), n) };
            return Ok(());
        }
        let rc = unsafe {
            ffi::hipMemcpy(
                buf.ptr,
                src.as_ptr() as *const c_void,
                n,
                HIP_MEMCPY_HOST_TO_DEVICE,
            )
        };
        if rc != HIP_SUCCESS {
            return Err(be(format!("hipMemcpy H2D: rc={rc}")));
        }
        Ok(())
    }

    fn download(&self, src: &dyn Buffer, dst: &mut [u8]) -> Result<()> {
        let buf = src
            .as_any()
            .downcast_ref::<RocmBuffer>()
            .expect("rocm backend: buffer is not a RocmBuffer");
        if dst.is_empty() || buf.ptr.is_null() {
            return Ok(());
        }
        let n = dst.len().min(buf.len);
        let rc = unsafe {
            ffi::hipMemcpy(
                dst.as_mut_ptr() as *mut c_void,
                buf.ptr,
                n,
                HIP_MEMCPY_DEVICE_TO_HOST,
            )
        };
        if rc != HIP_SUCCESS {
            return Err(be(format!("hipMemcpy D2H: rc={rc}")));
        }
        // Wait for download to complete
        unsafe { ffi::hipStreamSynchronize(self.stream) };
        Ok(())
    }

    fn compile(&self, graph: &Graph) -> Result<Box<dyn Plan>> {
        Ok(GraphPlan::boxed(graph))
    }

    fn execute(&self, plan: &dyn Plan, bindings: &Bindings) -> Result<()> {
        // One-shot weight-overflow banner: the whole weight-load walk has run by the first execute.
        self.weight_overflow_report();
        let mut gpu_pager = self.gpu_moe_pager.as_ref().map(|p| p.lock().unwrap());
        let result = exec::execute_graph(
            &self.pipelines,
            &self.weight_cache,
            &self.pool,
            &self.moe_pager,
            gpu_pager.as_deref_mut(),
            &self.weight_ring,
            self.stream,
            self.rocblas,
            plan,
            bindings,
            &self.cfg,
            &self.rocm,
            &self.rocm_paging,
        );
        if let (Err(_), Some(pager)) = (&result, gpu_pager.as_deref_mut()) {
            // A failed launch can leave a plan queued without its copy. Drain the
            // stream while bindings are live, then discard any provisional residency.
            let _ = self.sync();
            pager.reset_after_failed_forward();
        }
        result
    }

    /// A paged MoE model (Slice 33 — `crate::pager`) keeps its expert banks in host memory and
    /// pages the routed experts into a VRAM slot arena. `true` only while such a session is
    /// installed; `false` for every resident model (the common case, zero change).
    fn moe_paged(&self) -> bool {
        self.moe_pager.lock().unwrap().is_some()
    }

    /// One-shot KV placement summary for the `INFR_KV_OVERFLOW` VRAM-first spill (mirrors the
    /// Vulkan backend): how many KV buffers stayed resident in VRAM vs spilled to host RAM. The
    /// runner calls this once, right after the per-layer KV allocation loop. No-op with the flag off
    /// (nothing was tallied) so normal runs print nothing.
    fn kv_overflow_report(&self) {
        if !kv_overflow_enabled(&self.cfg) {
            return;
        }
        if let Some(line) = spill_report_line(self.kv_spill.counts(), &KV_SPILL, fmt_bytes) {
            eprintln!("{line}");
        }
    }

    fn sync(&self) -> Result<()> {
        let rc = unsafe { ffi::hipStreamSynchronize(self.stream) };
        if rc != HIP_SUCCESS {
            return Err(be(format!("hipStreamSynchronize: rc={rc}")));
        }
        Ok(())
    }

    fn copy_buffer(&self, src: &dyn Buffer, dst: &dyn Buffer, bytes: usize) -> Result<()> {
        // Bound-check BOTH ends: a `bytes > dst.len_bytes()` `hipMemcpyDtoD` is a device-side
        // out-of-bounds write (VRAM corruption), just as `bytes > src` is an OOB read.
        infr_core::backend::check_copy_bytes(bytes, src.len_bytes())?;
        infr_core::backend::check_copy_bytes(bytes, dst.len_bytes())?;
        let src_buf = src
            .as_any()
            .downcast_ref::<RocmBuffer>()
            .expect("rocm backend: src is not a RocmBuffer");
        let dst_buf = dst
            .as_any()
            .downcast_ref::<RocmBuffer>()
            .expect("rocm backend: dst is not a RocmBuffer");
        let _pager = self.prepare_mapped_write(dst_buf)?;
        let rc = unsafe { ffi::hipMemcpyDtoD(dst_buf.ptr, src_buf.ptr, bytes) };
        if rc != HIP_SUCCESS {
            return Err(be(format!("hipMemcpyDtoD: rc={rc}")));
        }
        Ok(())
    }

    fn weight_progress(&self, total_bytes: Option<u64>) -> Box<dyn ProgressScope> {
        struct RocmProgress {
            pb: Arc<Mutex<Option<indicatif::ProgressBar>>>,
        }
        impl ProgressScope for RocmProgress {}
        impl Drop for RocmProgress {
            fn drop(&mut self) {
                if let Some(pb) = self.pb.lock().unwrap().take() {
                    pb.finish_and_clear();
                }
            }
        }
        let pb = total_bytes.map(|total| {
            let style = indicatif::ProgressStyle::with_template(
                "  {spinner} ROCm weights {bytes}/{total_bytes} [{elapsed_precise}] {msg}",
            )
            .unwrap();
            let pb = indicatif::ProgressBar::new(total);
            pb.set_style(style);
            pb
        });
        *self.weight_pb.lock().unwrap() = pb;
        Box::new(RocmProgress {
            pb: self.weight_pb.clone(),
        })
    }
}

impl Drop for RocmBackend {
    fn drop(&mut self) {
        if !self.rocblas.is_null() {
            unsafe { ffi::rocblas_destroy_handle(self.rocblas) };
        }
        if !self.stream.is_null() {
            unsafe { ffi::hipStreamSynchronize(self.stream) };
            if self.cfg.paging.stats {
                match self.gpu_moe_paging_stats() {
                    Ok(Some(stats)) if stats.mapped_expert_bytes > 0 => {
                        let hit_rate =
                            stats.hits as f64 / (stats.hits + stats.misses).max(1) as f64;
                        eprintln!(
                            "[rocm moe paging] hit={} miss={} hit_rate={:.4} evictions={} \
                             gpu_self_service_bytes={} cpu_fallback_bytes={} \
                             mapped_expert_bytes={} ({}) arena_bytes={} ({}) direct_mapped_dispatches={}",
                            stats.hits, stats.misses, hit_rate, stats.evictions,
                            stats.gpu_self_service_bytes, stats.cpu_fallback_bytes,
                            stats.mapped_expert_bytes, fmt_bytes(stats.mapped_expert_bytes),
                            stats.arena_bytes, fmt_bytes(stats.arena_bytes), stats.direct_mapped_dispatches,
                        );
                    }
                    Err(err) => eprintln!("[rocm moe paging] {err}"),
                    _ => {}
                }
                self.print_moe_pager_stats();
            }
            unsafe { ffi::hipStreamDestroy(self.stream) };
        }
    }
}
