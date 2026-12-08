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
    slot_stride: usize,
    arena: RocmBuffer,
    entries: RocmBuffer,
    map: RocmBuffer,
    jobs: RocmBuffer,
    job_count: RocmBuffer,
    stats: RocmBuffer,
}

impl Pool {
    fn new(slot_stride: usize, experts: usize, stream: ffi::hipStream_t) -> Result<Self> {
        Ok(Self {
            slot_stride,
            arena: RocmBuffer::try_alloc_uninit(slot_stride * experts, stream)?,
            entries: RocmBuffer::try_alloc(experts * ENTRY_BYTES, stream)?,
            map: RocmBuffer::try_alloc_uninit(experts * 4, stream)?,
            jobs: RocmBuffer::try_alloc_uninit(experts * 8, stream)?,
            job_count: RocmBuffer::try_alloc_uninit(4, stream)?,
            stats: RocmBuffer::try_alloc(STATS_WORDS * 8, stream)?,
        })
    }

    fn counters(&self) -> Result<[u64; STATS_WORDS]> {
        let mut words = [0u64; STATS_WORDS];
        let rc = unsafe {
            ffi::hipMemcpy(
                words.as_mut_ptr().cast(),
                self.stats.ptr,
                STATS_WORDS * 8,
                HIP_MEMCPY_DEVICE_TO_HOST,
            )
        };
        if rc != HIP_SUCCESS {
            return Err(be(format!("ROCm expert cache stats: HIP error {rc}")));
        }
        Ok(words)
    }
}

type ArenaKey = (Role, usize);

pub(crate) struct GpuMoePager {
    // Banks of different quant formats share a role's slots. Each pool covers one
    // whole bank at the largest required stride so a prefill chunk can route to every expert.
    pools: HashMap<ArenaKey, Pool>,
    unavailable: HashSet<(ArenaKey, usize)>,
    retired_counters: [u64; STATS_WORDS],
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
            retired_counters: [0; STATS_WORDS],
            mapped_banks: HashMap::new(),
            arena_cap,
            arena_bytes: 0,
            direct_mapped_dispatches: 0,
        }
    }

    /// Reserve at a graph boundary, when the prior graph's compute stream has drained.
    /// A larger bank can reuse this role by replacing the arena once outside the op walk.
    pub(crate) fn reserve(
        &mut self,
        role: Role,
        experts: usize,
        required_stride: usize,
        stream: ffi::hipStream_t,
    ) -> Result<()> {
        let key = (role, experts);
        let stride = required_stride.next_multiple_of(16);
        let old = self.pools.get(&key);
        if old.is_some_and(|p| p.slot_stride >= stride) || self.unavailable.contains(&(key, stride))
        {
            return Ok(());
        }
        let old_bytes = old.map_or(0, |pool| pool.arena.len);
        let bytes = stride.checked_mul(experts);
        let room = self.arena_cap - self.arena_bytes + old_bytes;
        if experts > MAX_EXPERTS || bytes.is_none_or(|n| n > room) {
            eprintln!("[rocm moe paging] {key:?}, stride {stride}: arena budget exhausted; using direct mapped reads for banks that do not fit");
            self.unavailable.insert((key, stride));
            return Ok(());
        }
        if let Some(pool) = old {
            for (total, value) in self
                .retired_counters
                .iter_mut()
                .zip(pool.counters()?)
                .skip(1)
            {
                *total += value;
            }
            self.pools.remove(&key);
            self.arena_bytes -= old_bytes;
            self.unavailable.clear();
        }
        match Pool::new(stride, experts, stream) {
            Ok(pool) => {
                self.arena_bytes += pool.arena.len;
                self.pools.insert(key, pool);
            }
            Err(err) => {
                eprintln!(
                    "[rocm moe paging] {key:?}, stride {stride}: {err}; using direct mapped reads"
                );
                self.unavailable.insert((key, stride));
            }
        }
        Ok(())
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
    ) -> Result<Option<(*mut c_void, *mut c_void, i64)>> {
        self.mapped_banks.insert(bank.uid, bank.bytes);
        let Some(bytes) = bank.stride.checked_mul(experts) else {
            return Err(be("ROCm expert slot allocation size overflow"));
        };
        if bytes > bank.bytes || bank.stride == 0 {
            return Err(be("ROCm mapped expert bank is smaller than its layout"));
        }
        let pool = self
            .pools
            .get(&(bank.role, experts))
            .filter(|p| p.slot_stride >= bank.stride);
        let Some(pool) = pool else {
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
                arg_i64(pool.slot_stride as i64),
                arg_ptr(pool.jobs.ptr),
                arg_ptr(pool.job_count.ptr),
            ],
        )?;
        Ok(Some((
            pool.arena.ptr,
            pool.map.ptr,
            pool.slot_stride as i64,
        )))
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
        let mut counts = self.retired_counters;
        for pool in self.pools.values() {
            for (total, value) in counts.iter_mut().zip(pool.counters()?).skip(1) {
                *total += value;
            }
        }
        Ok(GpuMoePagingStats {
            hits: counts[1],
            misses: counts[2],
            evictions: counts[3],
            gpu_self_service_bytes: counts[4],
            mapped_expert_bytes: self.mapped_banks.values().map(|&bytes| bytes as u64).sum(),
            arena_bytes: self.arena_bytes as u64,
            direct_mapped_dispatches: self.direct_mapped_dispatches,
            ..Default::default()
        })
    }
}
