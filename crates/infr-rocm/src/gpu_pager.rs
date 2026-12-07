//! Device-owned expert cache for native MoE with device-mapped host weight banks.

use crate::backend::RocmBuffer;
use crate::exec::{arg_i32, arg_i64, arg_ptr, dispatch_grid};
use crate::ffi::{self, HIP_MEMCPY_DEVICE_TO_HOST, HIP_SUCCESS};
use crate::kernels::Pipelines;
use crate::pager::Role;
use infr_core::error::{backend as be, Result};
use std::collections::{HashMap, HashSet};
use std::ffi::c_void;

const MAX_EXPERTS: usize = 1024;
const ENTRY_BYTES: usize = 24;
const STATS_WORDS: usize = 5;

#[derive(Default, Debug)]
pub struct GpuMoePagingStats {
    pub hits: u64,
    pub misses: u64,
    pub evictions: u64,
    pub gpu_self_service_bytes: u64,
    pub cpu_fallback_bytes: u64,
    pub mapped_expert_bytes: u64,
    pub arena_bytes: u64,
    pub direct_mapped_dispatches: u64,
}

#[derive(Clone, Copy)]
pub(crate) struct ExpertBank {
    ptr: *mut c_void,
    bytes: usize,
    uid: u64,
    role: Role,
    stride: usize,
}

impl ExpertBank {
    pub(crate) fn mapped(buf: &RocmBuffer, role: Role, stride: i64) -> Option<Self> {
        (!buf.host_ptr.is_null()).then_some(Self {
            ptr: buf.ptr,
            bytes: buf.len,
            uid: buf.uid,
            role,
            stride: stride as usize,
        })
    }
}

struct Pool {
    arena: RocmBuffer,
    entries: RocmBuffer,
    map: RocmBuffer,
    jobs: RocmBuffer,
    job_count: RocmBuffer,
    stats: RocmBuffer,
}

impl Pool {
    fn new(bytes: usize, experts: usize, stream: ffi::hipStream_t) -> Result<Self> {
        Ok(Self {
            arena: RocmBuffer::try_alloc_uninit(bytes, stream)?,
            entries: RocmBuffer::try_alloc(experts * ENTRY_BYTES, stream)?,
            map: RocmBuffer::try_alloc_uninit(experts * 4, stream)?,
            jobs: RocmBuffer::try_alloc_uninit(experts * 8, stream)?,
            job_count: RocmBuffer::try_alloc_uninit(4, stream)?,
            stats: RocmBuffer::try_alloc(STATS_WORDS * 8, stream)?,
        })
    }
}

type Shape = (Role, usize, usize);

pub(crate) struct GpuMoePager {
    // Role-separated pools allow gate, up and down to coexist. Banks of the same shape
    // share slots across layers. The floor is one whole bank so no chunk can overbook it.
    pools: HashMap<Shape, Pool>,
    unavailable: HashSet<Shape>,
    mapped_banks: HashMap<u64, usize>,
    arena_cap: usize,
    arena_bytes: usize,
    direct_mapped_dispatches: u64,
}

impl GpuMoePager {
    pub(crate) fn new(arena_cap: usize) -> Self {
        Self {
            pools: HashMap::new(),
            unavailable: HashSet::new(),
            mapped_banks: HashMap::new(),
            arena_cap,
            arena_bytes: 0,
            direct_mapped_dispatches: 0,
        }
    }

    /// Run before consumers on the same stream. Each call owns its role's map until the
    /// next chunk, and there is no host read of the routes, jobs or residency table.
    pub(crate) fn prepare(
        &mut self,
        pipelines: &Pipelines,
        stream: ffi::hipStream_t,
        bank: ExpertBank,
        experts: usize,
        routes: (*mut c_void, usize),
    ) -> Result<Option<(*mut c_void, *mut c_void)>> {
        self.mapped_banks.insert(bank.uid, bank.bytes);
        let shape = (bank.role, bank.stride, experts);
        let Some(bytes) = bank.stride.checked_mul(experts) else {
            return Err(be("ROCm expert slot allocation size overflow"));
        };
        if bytes > bank.bytes || bank.stride == 0 {
            return Err(be("ROCm mapped expert bank is smaller than its layout"));
        }
        if !self.pools.contains_key(&shape) && !self.unavailable.contains(&shape) {
            let pool = if experts <= MAX_EXPERTS && bytes <= self.arena_cap - self.arena_bytes {
                Pool::new(bytes, experts, stream)
            } else {
                Err(be("shape exceeds the GPU paging arena budget"))
            };
            match pool {
                Ok(pool) => {
                    self.pools.insert(shape, pool);
                    self.arena_bytes += bytes;
                }
                Err(err) => {
                    eprintln!("[rocm moe paging] {shape:?}: {err}; using direct mapped reads");
                    self.unavailable.insert(shape);
                }
            }
        }
        let Some(pool) = self.pools.get(&shape) else {
            self.direct_mapped_dispatches += 1;
            return Ok(None);
        };
        let (ids, count) = routes;
        dispatch_grid(
            pipelines,
            stream,
            "expert_page_plan",
            1,
            1,
            128,
            vec![
                arg_ptr(ids),
                arg_i32(count as i32),
                arg_i32(experts as i32),
                arg_i64(bank.uid as i64),
                arg_i64(bank.stride as i64),
                arg_ptr(pool.entries.ptr),
                arg_ptr(pool.map.ptr),
                arg_ptr(pool.jobs.ptr),
                arg_ptr(pool.job_count.ptr),
                arg_ptr(pool.stats.ptr),
            ],
        )?;
        dispatch_grid(
            pipelines,
            stream,
            "expert_page_copy",
            bank.stride.div_ceil(4096).min(32) as u32,
            count.min(experts) as u32,
            256,
            vec![
                arg_ptr(bank.ptr),
                arg_ptr(pool.arena.ptr),
                arg_i64(bank.stride as i64),
                arg_ptr(pool.jobs.ptr),
                arg_ptr(pool.job_count.ptr),
            ],
        )?;
        Ok(Some((pool.arena.ptr, pool.map.ptr)))
    }

    /// An upload to a previously dispatched buffer can change cached contents even when
    /// its allocation UID stays the same. Uploads and graph execution share the pager lock.
    pub(crate) fn invalidate_upload(&self, uid: u64, stream: ffi::hipStream_t) -> Result<()> {
        if self.mapped_banks.contains_key(&uid) {
            // Drain also after a failed forward, which can leave work queued on the stream.
            let rc = unsafe { ffi::hipStreamSynchronize(stream) };
            if rc != HIP_SUCCESS {
                return Err(be(format!(
                    "ROCm expert cache before invalidation: HIP error {rc}"
                )));
            }
            for pool in self.pools.values() {
                let rc = unsafe { ffi::hipMemset(pool.entries.ptr, 0, pool.entries.len) };
                if rc != HIP_SUCCESS {
                    return Err(be(format!(
                        "ROCm expert cache invalidation: HIP error {rc}"
                    )));
                }
            }
        }
        Ok(())
    }

    /// Caller has drained the compute stream.
    pub(crate) fn reset_after_failed_forward(&mut self) {
        self.pools.clear();
        self.unavailable.clear();
        self.arena_bytes = 0;
    }

    /// Caller has drained the compute stream.
    pub(crate) fn stats(&self) -> Result<GpuMoePagingStats> {
        let mut totals = GpuMoePagingStats {
            mapped_expert_bytes: self.mapped_banks.values().map(|&bytes| bytes as u64).sum(),
            arena_bytes: self.arena_bytes as u64,
            direct_mapped_dispatches: self.direct_mapped_dispatches,
            ..Default::default()
        };
        for pool in self.pools.values() {
            let mut words = [0u64; STATS_WORDS];
            let rc = unsafe {
                ffi::hipMemcpy(
                    words.as_mut_ptr().cast(),
                    pool.stats.ptr,
                    STATS_WORDS * 8,
                    HIP_MEMCPY_DEVICE_TO_HOST,
                )
            };
            if rc != HIP_SUCCESS {
                return Err(be(format!("ROCm expert cache stats: HIP error {rc}")));
            }
            totals.hits += words[1];
            totals.misses += words[2];
            totals.evictions += words[3];
            totals.gpu_self_service_bytes += words[4];
        }
        Ok(totals)
    }
}
