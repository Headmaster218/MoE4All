//! Host-to-device transfer primitives shared by paged weights and elastic arena clients.
//!
//! Callers name an opaque device target. Whether the target is CPU-mapped is handled here:
//! mapped targets take the direct write fast path, while ordinary device-local targets use a
//! host-visible staging allocation and `vkCmdCopyBuffer`.

use std::sync::{Arc, RwLock};

use ash::vk;
use gpu_allocator::MemoryLocation;

use infr_core::backend::Buffer;
use infr_core::error::Result;
use infr_core::pager_profile;
use infr_core::Backend;

use crate::{
    as_vk_buf, be, copy_to_mapped, Backing, ImportedHostAllocation, VkBuffer, VulkanBackend,
    VulkanShared,
};

/// One source/destination group submitted to the optional dedicated transfer queue. Both owners
/// are retained by the queue's command slot until its timeline value completes.
pub(crate) struct TransferCopyBatch {
    pub(crate) src: Arc<dyn Buffer>,
    pub(crate) dst: Arc<dyn Buffer>,
    pub(crate) regions: Vec<vk::BufferCopy>,
}

const DEDICATED_TRANSFER_COMMAND_SLOTS: usize = 3;

const BACKGROUND_STAGING_PRESSURE: &str = "background staging memory pressure: ";

pub(crate) fn background_staging_pressure(error: &infr_core::error::Error) -> bool {
    matches!(error, infr_core::error::Error::Backend(message)
        if message.starts_with(BACKGROUND_STAGING_PRESSURE))
}

fn background_staging_error(
    error: vk::Result,
    operation: impl std::fmt::Display,
) -> infr_core::error::Error {
    let pressure = matches!(
        error,
        vk::Result::ERROR_OUT_OF_DEVICE_MEMORY | vk::Result::ERROR_OUT_OF_HOST_MEMORY
    );
    be(format!(
        "{}{operation}: {error}",
        if pressure {
            BACKGROUND_STAGING_PRESSURE
        } else {
            ""
        }
    ))
}

pub(crate) type RetiredTransferKeepalive = [Vec<Arc<dyn Buffer>>; DEDICATED_TRANSFER_COMMAND_SLOTS];

struct DedicatedTransferCommandSlot {
    cmd: vk::CommandBuffer,
    pending_value: u64,
    keepalive: Vec<Arc<dyn Buffer>>,
    profile_pending: bool,
    profile_bytes: u64,
    timeline_query: Option<crate::timeline::Query>,
}

/// Transfer-family stream for imported host RAM to device-arena copies. The timeline value is
/// consumed by the main queue submission that first reads the uploaded experts.
pub(crate) struct DedicatedTransferQueue {
    queue: vk::Queue,
    family_index: u32,
    pool: vk::CommandPool,
    timeline: vk::Semaphore,
    slots: Vec<DedicatedTransferCommandSlot>,
    cursor: usize,
    next_value: u64,
    profile_query_pool: vk::QueryPool,
    profile_timestamp_period_ns: f32,
    profile_timestamp_valid_bits: u32,
}

impl DedicatedTransferQueue {
    pub(crate) fn new(
        device: &ash::Device,
        family_index: u32,
        timestamp_valid_bits: u32,
        timestamp_period_ns: f32,
    ) -> Result<Self> {
        let queue = unsafe { device.get_device_queue(family_index, 0) };
        let pool = unsafe {
            device.create_command_pool(
                &vk::CommandPoolCreateInfo::default()
                    .queue_family_index(family_index)
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
                None,
            )
        }
        .map_err(|error| be(format!("create dedicated transfer command pool: {error}")))?;
        let commands = match unsafe {
            device.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(DEDICATED_TRANSFER_COMMAND_SLOTS as u32),
            )
        } {
            Ok(commands) => commands,
            Err(error) => {
                unsafe { device.destroy_command_pool(pool, None) };
                return Err(be(format!(
                    "allocate dedicated transfer command buffers: {error}"
                )));
            }
        };
        let mut semaphore_type = vk::SemaphoreTypeCreateInfo::default()
            .semaphore_type(vk::SemaphoreType::TIMELINE)
            .initial_value(0);
        let timeline = match unsafe {
            device.create_semaphore(
                &vk::SemaphoreCreateInfo::default().push_next(&mut semaphore_type),
                None,
            )
        } {
            Ok(semaphore) => semaphore,
            Err(error) => {
                unsafe { device.destroy_command_pool(pool, None) };
                return Err(be(format!(
                    "create dedicated transfer timeline semaphore: {error}"
                )));
            }
        };
        let profile_query_pool = if pager_profile::active()
            && timestamp_valid_bits > 0
            && timestamp_period_ns.is_finite()
            && timestamp_period_ns > 0.0
        {
            match unsafe {
                device.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count((DEDICATED_TRANSFER_COMMAND_SLOTS * 2) as u32),
                    None,
                )
            } {
                Ok(pool) => pool,
                Err(error) => {
                    tracing::warn!(
                        "[infr] pager profiler could not timestamp dedicated DMA ({error}); device copy time will be unavailable"
                    );
                    vk::QueryPool::null()
                }
            }
        } else {
            vk::QueryPool::null()
        };
        Ok(Self {
            queue,
            family_index,
            pool,
            timeline,
            slots: commands
                .into_iter()
                .map(|cmd| DedicatedTransferCommandSlot {
                    cmd,
                    pending_value: 0,
                    keepalive: Vec::new(),
                    profile_pending: false,
                    profile_bytes: 0,
                    timeline_query: None,
                })
                .collect(),
            cursor: 0,
            next_value: 1,
            profile_query_pool,
            profile_timestamp_period_ns: timestamp_period_ns,
            profile_timestamp_valid_bits: timestamp_valid_bits,
        })
    }

    fn resolve_profile_slot(
        device: &ash::Device,
        query_pool: vk::QueryPool,
        timestamp_period_ns: f32,
        timestamp_valid_bits: u32,
        slot_index: usize,
        slot: &mut DedicatedTransferCommandSlot,
    ) {
        if let Some(query) = slot.timeline_query.take() {
            query.resolve();
        }
        if query_pool == vk::QueryPool::null() || !slot.profile_pending {
            return;
        }
        let mut ticks = [0u64; 2];
        let result = unsafe {
            device.get_query_pool_results(
                query_pool,
                (slot_index * 2) as u32,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        };
        slot.profile_pending = false;
        let profile_bytes = std::mem::take(&mut slot.profile_bytes);
        match result {
            Ok(()) => {
                pager_profile::record_device_interval(
                    pager_profile::DeviceIntervalKind::DedicatedTransfer,
                    ticks[0],
                    ticks[1],
                    timestamp_valid_bits,
                    timestamp_period_ns,
                );
                pager_profile::record_dedicated_transfer_gpu_time(
                    profile_bytes,
                    std::time::Duration::from_nanos(timestamp_delta_ns(
                        ticks[0],
                        ticks[1],
                        timestamp_valid_bits,
                        timestamp_period_ns,
                    )),
                );
            }
            Err(error) => tracing::warn!(
                "[infr] pager profiler could not read dedicated DMA timestamps ({error})"
            ),
        }
    }

    pub(crate) fn family_index(&self) -> u32 {
        self.family_index
    }

    pub(crate) fn timeline(&self) -> vk::Semaphore {
        self.timeline
    }

    pub(crate) fn has_pending_keepalive(&self) -> bool {
        self.slots.iter().any(|slot| !slot.keepalive.is_empty())
    }

    /// `completed` must come from a successful wait or counter read of this queue's timeline.
    /// The caller drops the returned owners only AFTER releasing the queue mutex. Leave command
    /// and timestamp metadata intact: ordinary slot reuse/destroy still resolves those queries.
    pub(crate) fn take_completed_keepalive(&mut self, completed: u64) -> RetiredTransferKeepalive {
        let mut retired = std::array::from_fn(|_| Vec::new());
        for (slot, owners) in self.slots.iter_mut().zip(&mut retired) {
            if slot.pending_value != 0 && slot.pending_value <= completed {
                *owners = std::mem::take(&mut slot.keepalive);
            }
        }
        retired
    }

    pub(crate) fn submit(
        &mut self,
        shared: &crate::VulkanShared,
        batches: &[TransferCopyBatch],
        retired: &mut RetiredTransferKeepalive,
    ) -> Result<u64> {
        let _timeline_transfer = infr_core::timeline::span("dma_prepare_submit");
        let _worker_prepare = infr_core::timeline::background_span("resident_producer_dma_prepare");
        debug_assert!(!batches.is_empty());
        let slot_index = self.cursor;
        let slot = &mut self.slots[slot_index];
        if slot.pending_value != 0 {
            let semaphores = [self.timeline];
            let values = [slot.pending_value];
            let wait_t0 = pager_profile::start();
            let wait_span = infr_core::timeline::span("dma_slot_wait");
            let wait = unsafe {
                shared.device.wait_semaphores(
                    &vk::SemaphoreWaitInfo::default()
                        .semaphores(&semaphores)
                        .values(&values),
                    u64::MAX,
                )
            };
            drop(wait_span);
            if let Some(elapsed) = pager_profile::elapsed(wait_t0) {
                pager_profile::record_dedicated_transfer_slot_wait(elapsed);
            }
            wait.map_err(|error| be(format!("wait reusable transfer command slot: {error}")))?;
            Self::resolve_profile_slot(
                &shared.device,
                self.profile_query_pool,
                self.profile_timestamp_period_ns,
                self.profile_timestamp_valid_bits,
                slot_index,
                slot,
            );
            // `retired` belongs to the wrapper outside the queue guard, including error/unwind.
            retired[slot_index] = std::mem::take(&mut slot.keepalive);
        }
        unsafe {
            shared
                .device
                .reset_command_buffer(slot.cmd, vk::CommandBufferResetFlags::empty())
        }
        .map_err(|error| be(format!("reset dedicated transfer command buffer: {error}")))?;
        unsafe {
            shared.device.begin_command_buffer(
                slot.cmd,
                &vk::CommandBufferBeginInfo::default()
                    .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT),
            )
        }
        .map_err(|error| be(format!("begin dedicated transfer command buffer: {error}")))?;
        let mut timeline_query = crate::timeline::Query::new(
            shared,
            slot.cmd,
            "dma",
            self.profile_timestamp_valid_bits,
        )?;

        let profile_active = pager_profile::active();
        let profile_queries = profile_active && self.profile_query_pool != vk::QueryPool::null();
        let query_base = (slot_index * 2) as u32;
        if profile_queries {
            unsafe {
                shared.device.cmd_reset_query_pool(
                    slot.cmd,
                    self.profile_query_pool,
                    query_base,
                    2,
                );
                shared.device.cmd_write_timestamp(
                    slot.cmd,
                    vk::PipelineStageFlags::TOP_OF_PIPE,
                    self.profile_query_pool,
                    query_base,
                );
            }
        }

        let host_barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::HOST_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
        unsafe {
            shared.device.cmd_pipeline_barrier(
                slot.cmd,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[host_barrier],
                &[],
                &[],
            );
            for batch in batches {
                let src = as_vk_buf(batch.src.as_ref())?.buffer;
                let dst = as_vk_buf(batch.dst.as_ref())?.buffer;
                shared
                    .device
                    .cmd_copy_buffer(slot.cmd, src, dst, &batch.regions);
            }
            if profile_queries {
                shared.device.cmd_write_timestamp(
                    slot.cmd,
                    vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                    self.profile_query_pool,
                    query_base + 1,
                );
            }
            if let Some(query) = timeline_query.as_mut() {
                let bytes = batches
                    .iter()
                    .flat_map(|batch| &batch.regions)
                    .map(|region| region.size)
                    .sum();
                query.close(0, 0, self.next_value, bytes);
            }
            shared
                .device
                .end_command_buffer(slot.cmd)
                .map_err(|error| be(format!("end dedicated transfer command buffer: {error}")))?;
        }

        let value = self.next_value;
        self.next_value = self
            .next_value
            .checked_add(1)
            .ok_or_else(|| be("dedicated transfer timeline value overflow"))?;
        let commands = [slot.cmd];
        let signals = [self.timeline];
        let signal_values = [value];
        let mut timeline =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signal_values);
        let submit = vk::SubmitInfo::default()
            .command_buffers(&commands)
            .signal_semaphores(&signals)
            .push_next(&mut timeline);
        let submit_span = infr_core::timeline::span("dma_queue_submit");
        let worker_submit =
            infr_core::timeline::background_span("resident_producer_dma_queue_submit");
        if let Some(query) = timeline_query.as_mut() {
            query.submitted();
        }
        shared.submit_dedicated_transfer(self.queue, &submit)?;
        drop(worker_submit);
        drop(submit_span);
        slot.timeline_query = timeline_query;

        let profile_bytes = if profile_active {
            let (regions, bytes) = batches.iter().fold((0u64, 0u64), |totals, batch| {
                (
                    totals.0.saturating_add(batch.regions.len() as u64),
                    totals.1.saturating_add(
                        batch
                            .regions
                            .iter()
                            .fold(0u64, |sum, region| sum.saturating_add(region.size)),
                    ),
                )
            });
            pager_profile::record_dedicated_transfer_submit(bytes, regions);
            bytes
        } else {
            0
        };
        slot.pending_value = value;
        slot.profile_pending = profile_queries;
        slot.profile_bytes = if profile_queries { profile_bytes } else { 0 };
        slot.keepalive.reserve(batches.len() * 2);
        for batch in batches {
            slot.keepalive.push(Arc::clone(&batch.src));
            slot.keepalive.push(Arc::clone(&batch.dst));
        }
        self.cursor = (self.cursor + 1) % self.slots.len();
        Ok(value)
    }

    pub(crate) unsafe fn destroy(mut self, device: &ash::Device) {
        for (slot_index, slot) in self.slots.iter_mut().enumerate() {
            Self::resolve_profile_slot(
                device,
                self.profile_query_pool,
                self.profile_timestamp_period_ns,
                self.profile_timestamp_valid_bits,
                slot_index,
                slot,
            );
        }
        unsafe {
            if self.profile_query_pool != vk::QueryPool::null() {
                device.destroy_query_pool(self.profile_query_pool, None);
            }
            device.destroy_semaphore(self.timeline, None);
            device.destroy_command_pool(self.pool, None);
        }
    }
}

fn timestamp_delta_ns(start: u64, end: u64, valid_bits: u32, period_ns: f32) -> u64 {
    if valid_bits == 0 || !period_ns.is_finite() || period_ns <= 0.0 {
        return 0;
    }
    let delta = end.wrapping_sub(start);
    let valid_delta = if valid_bits >= 64 {
        delta
    } else {
        delta & ((1u64 << valid_bits) - 1)
    };
    (valid_delta as f64 * period_ns as f64).min(u64::MAX as f64) as u64
}

/// Backend contract consumed by residency logic. It exposes data movement, not Vulkan memory
/// types or queue choices; a different executor can satisfy the same requests without changing
/// pager policy.
pub(crate) trait TransferExecutor: Sync {
    fn phase_readback_supported(&self) -> bool {
        false
    }
    /// One drained-boundary batch, with consecutive destinations in `dst`.
    fn read_device_ranges_now(
        &self,
        _sources: &[DeviceTransferTarget],
        _dst: &mut [u8],
    ) -> Result<bool> {
        Err(be("transfer executor has no phase readback capability"))
    }
    fn handoff_gpu_decode(&self, session: &mut crate::pager::MoePagerSession) -> Result<()> {
        if session
            .gpu_decode_owner
            .as_ref()
            .is_some_and(|owner| owner.owned_active())
        {
            return Err(be("GPU owner handoff requires the owning Vulkan backend"));
        }
        Ok(())
    }

    fn mapped_serial_max_bytes(&self) -> usize {
        0
    }

    fn materialize_staging(&self, src: &[u8]) -> Result<(Arc<dyn Buffer>, usize, bool)>;

    /// Fill a host-visible staging allocation in place, without submitting or waiting. Returns
    /// its owner, mapped address and dedicated-queue compatibility, as for `materialize_staging`.
    /// A failed fill must release the new allocation without exposing it as a prepared copy.
    /// Executors without this capability reject the request before invoking the callback.
    fn materialize_filled_staging(
        &self,
        _len: usize,
        _fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<(Arc<dyn Buffer>, usize, bool)> {
        Err(be("transfer executor does not support filled staging"))
    }

    fn complete_copies_now(
        &self,
        copies: &[(Arc<dyn Buffer>, usize, DeviceTransferTarget, usize)],
    ) -> Result<()>;

    /// Relocate immutable device ranges as one ordered transaction. Residency policy decides
    /// which ranges move; the executor owns queue choice, barriers and completion semantics.
    fn relocate_device_ranges_now(
        &self,
        copies: &[(DeviceTransferTarget, DeviceTransferTarget)],
    ) -> Result<()>;

    fn fill_target_now(
        &self,
        target: &DeviceTransferTarget,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()>;
}

/// Transport bindings for one loaded model session. Hardware capabilities are probed while the
/// Vulkan backend is created and host allocations are imported at session finalization. Runtime
/// uploads only locate their source inside these ranges and execute the established target route.
///
/// The table is normally immutable. Its write side exists solely for the rare queue-submit OOM
/// recovery path, which retires unused imported tails after a queue drain. Prepared/in-flight
/// copies retain their source buffers independently, so shrinking the table cannot invalidate a
/// command that has already been recorded.
#[derive(Default)]
pub(crate) struct SessionTransferPlan {
    imports: RwLock<Vec<ImportedHostAllocation>>,
}

impl SessionTransferPlan {
    /// Snapshot a sealed RAM source before an ownership exchange can reuse it.
    /// In particular, an imported range spanning two aliases must not retain a
    /// deferred DMA read while CPU relocates the outgoing RAM block into it.
    pub(crate) fn prepare_detached_upload<E: TransferExecutor>(
        &self,
        executor: &E,
        src: &[u8],
        target: &DeviceTransferTarget,
        prepared: &mut PreparedTransfer,
    ) -> Result<()> {
        if src.len() != target.len() {
            return Err(be("detached upload length differs"));
        }
        self.prepare_fill(
            executor,
            target,
            |dst| {
                dst.copy_from_slice(src);
                Ok(())
            },
            prepared,
        )
    }
    pub(crate) fn contains_imported_upload(&self, src: &[u8]) -> bool {
        self.imports
            .read()
            .unwrap()
            .iter()
            .any(|import| import.contains(src.as_ptr(), src.len()))
    }

    pub(crate) fn new(imports: Vec<ImportedHostAllocation>) -> Self {
        Self {
            imports: RwLock::new(imports),
        }
    }

    /// Add one host-to-device request to `prepared`. Imported host ranges become Vulkan buffer
    /// copies, mapped targets are filled immediately, and every other target is staged. Those are
    /// backend details: callers provide only an opaque source slice and device target.
    pub(crate) fn prepare_upload<E: TransferExecutor>(
        &self,
        executor: &E,
        src: &[u8],
        target: &DeviceTransferTarget,
        prepared: &mut PreparedTransfer,
    ) -> Result<()> {
        if src.len() != target.len() {
            return Err(be(format!(
                "host upload has {} bytes but its device target has {}",
                src.len(),
                target.len()
            )));
        }
        if self.append_imported(src, target, prepared) {
            return Ok(());
        }
        if let Some(dst) = target.mapped_ptr() {
            let _timeline_copy = infr_core::timeline::span("expert_mapped_copy");
            let _worker_copy =
                infr_core::timeline::background_span("resident_producer_mapped_copy");
            let started = pager_profile::active().then(std::time::Instant::now);
            parallel_copy_to_mapped(src, dst);
            if let Some(t0) = started {
                pager_profile::record_memcpy(src.len(), t0.elapsed());
            }
            return Ok(());
        }
        let (source, source_ptr, dedicated) = executor.materialize_staging(src)?;
        prepared.copies.push(PreparedCopy {
            source,
            source_offset: 0,
            source_ptr,
            target: target.clone(),
            len: src.len(),
            dedicated: dedicated && target.dedicated_compatible,
        });
        Ok(())
    }

    /// Fill a mapped target directly, or retain one staging copy for later batch completion.
    /// Preparation never submits or waits. On failure, existing prepared copies remain intact;
    /// a mapped target may contain partial writes and must not be published by the caller.
    pub(crate) fn prepare_fill(
        &self,
        executor: &impl TransferExecutor,
        target: &DeviceTransferTarget,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
        prepared: &mut PreparedTransfer,
    ) -> Result<()> {
        if let Some(ptr) = target.mapped_ptr() {
            let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, target.len()) };
            return fill(bytes);
        }
        let (source, source_ptr, dedicated) =
            executor.materialize_filled_staging(target.len(), fill)?;
        prepared.copies.push(PreparedCopy {
            source,
            source_offset: 0,
            source_ptr,
            target: target.clone(),
            len: target.len(),
            dedicated: dedicated && target.dedicated_compatible,
        });
        Ok(())
    }

    /// Prepare several independent uploads while their source slices are all live. Imported-host
    /// ranges keep their DMA path; ordinary mapped destinations are copied as one parallel host
    /// batch instead of serialising sub-MiB expert writes that individually sit below
    /// [`parallel_copy_to_mapped`]'s chunk threshold.
    pub(crate) fn prepare_upload_batch<'a, 'b, E, I>(
        &self,
        executor: &E,
        uploads: I,
        prepared: &mut PreparedTransfer,
    ) -> Result<()>
    where
        E: TransferExecutor,
        I: IntoIterator<Item = (&'a [u8], &'b DeviceTransferTarget)>,
    {
        let mut mapped = Vec::new();
        for (src, target) in uploads {
            if src.len() != target.len() {
                return Err(be(format!(
                    "host upload has {} bytes but its device target has {}",
                    src.len(),
                    target.len()
                )));
            }
            if self.append_imported(src, target, prepared) {
                continue;
            }
            if let Some(dst) = target.mapped_ptr() {
                mapped.push(MappedHostCopy {
                    src: src.as_ptr() as usize,
                    dst: dst as usize,
                    len: src.len(),
                });
                continue;
            }
            let (source, source_ptr, dedicated) = executor.materialize_staging(src)?;
            prepared.copies.push(PreparedCopy {
                source,
                source_offset: 0,
                source_ptr,
                target: target.clone(),
                len: src.len(),
                dedicated: dedicated && target.dedicated_compatible,
            });
        }

        if !mapped.is_empty() {
            let _timeline_copy = infr_core::timeline::span("expert_mapped_copy");
            let _worker_copy =
                infr_core::timeline::background_span("resident_producer_mapped_copy");
            let started = pager_profile::active().then(std::time::Instant::now);
            copy_to_mapped_batch(&mapped, executor.mapped_serial_max_bytes());
            if let Some(t0) = started {
                let bytes = mapped
                    .iter()
                    .fold(0usize, |total, copy| total.saturating_add(copy.len));
                pager_profile::record_memcpy_batch(mapped.len(), bytes, t0.elapsed());
            }
        }
        Ok(())
    }

    fn append_imported(
        &self,
        src: &[u8],
        target: &DeviceTransferTarget,
        prepared: &mut PreparedTransfer,
    ) -> bool {
        let Some(ranges) = self.imported_ranges(src) else {
            return false;
        };
        let mut advanced = 0usize;
        for range in ranges {
            prepared.copies.push(PreparedCopy {
                source: range.buffer,
                source_offset: range.offset,
                source_ptr: unsafe { src.as_ptr().add(advanced) } as usize,
                target: target
                    .subtarget(advanced, range.len)
                    .expect("imported source range was validated against its device target"),
                len: range.len,
                dedicated: target.dedicated_compatible,
            });
            advanced += range.len;
        }
        debug_assert_eq!(advanced, src.len());
        true
    }

    pub(crate) fn imported_ranges(&self, src: &[u8]) -> Option<Vec<crate::ImportedHostRange>> {
        self.imported_pointer_ranges(src.as_ptr(), src.len())
    }

    fn imported_pointer_ranges(
        &self,
        ptr: *const u8,
        len: usize,
    ) -> Option<Vec<crate::ImportedHostRange>> {
        let _lookup = infr_core::timeline::background_span("resident_producer_import_lookup");
        self.imports
            .read()
            .unwrap()
            .iter()
            .find(|import| import.contains(ptr, len))
            .and_then(|import| import.ranges(ptr, len))
    }

    /// Whether an entire source range is covered by the retained imported shards.
    #[cfg(test)]
    pub(crate) fn source_is_imported(&self, src: &[u8]) -> bool {
        self.imported_ranges(src).is_some()
    }

    pub(crate) fn imported_device_source(&self, src: &[u8]) -> Option<(Arc<dyn Buffer>, u64)> {
        self.imported_device_pointer(src.as_ptr(), src.len())
    }

    /// Resolve transport coordinates without creating a reference to mutable RAM slot contents.
    /// Callers retain the returned alias; this routine inspects only pointer/range geometry.
    pub(crate) fn imported_device_pointer(
        &self,
        ptr: *const u8,
        len: usize,
    ) -> Option<(Arc<dyn Buffer>, u64)> {
        let ranges = self.imported_pointer_ranges(ptr, len)?;
        let [range] = ranges.as_slice() else {
            return None;
        };
        let address = range
            .buffer
            .device_addr()?
            .checked_add(range.offset as u64)?;
        (address.is_multiple_of(16) && len.is_multiple_of(16))
            .then(|| (Arc::clone(&range.buffer), address))
    }

    /// Release up to `target_bytes` of imported-host aliases without touching any source buffer
    /// retained by a prepared or in-flight command. Imports cover contiguous prefixes, so only a
    /// physical tail shard can be retired while keeping all earlier source addresses valid.
    pub(crate) fn shed_unused_import_tails(&self, target_bytes: usize) -> usize {
        let mut imports = self.imports.write().unwrap();
        let mut released = 0usize;
        while released < target_bytes {
            let candidate = imports
                .iter()
                .enumerate()
                .filter_map(|(index, import)| {
                    let shard = import.shards.last()?;
                    (Arc::strong_count(&shard.buffer) == 1).then_some((index, shard.len))
                })
                .max_by_key(|&(_, len)| len);
            let Some((index, _)) = candidate else {
                break;
            };
            let shard = imports[index]
                .shards
                .pop()
                .expect("candidate import has a tail shard");
            debug_assert_eq!(
                shard.offset.saturating_add(shard.len),
                imports[index].imported_len
            );
            imports[index].imported_len = shard.offset;
            released = released.saturating_add(shard.len);
            drop(shard);
        }
        imports.retain(|import| !import.shards.is_empty());
        released
    }

    pub(crate) fn upload_now<E: TransferExecutor>(
        &self,
        executor: &E,
        src: &[u8],
        target: &DeviceTransferTarget,
    ) -> Result<()> {
        let mut prepared = PreparedTransfer::default();
        self.prepare_upload(executor, src, target, &mut prepared)?;
        prepared.complete_now(executor)
    }

    /// Whether a target can be filled by the dedicated host worker without touching a Vulkan
    /// queue. The scheduler sees only this execution property, never the physical backing type.
    pub(crate) fn supports_host_worker(&self, target: &DeviceTransferTarget) -> bool {
        target.mapped_ptr().is_some()
    }

    /// Background DMA does not require CPU-mapped device memory. The uploader owns a
    /// transfer-only executor; without it, retain the mapped CPU-worker fallback.
    pub(crate) fn supports_prefill_uploader(
        &self,
        target: &DeviceTransferTarget,
        background_dma: bool,
    ) -> bool {
        prefill_uploader_supported(
            self.supports_host_worker(target),
            background_dma,
            target.dedicated_compatible,
        )
    }

    pub(crate) fn upload_needs_staging(&self, src: &[u8], target: &DeviceTransferTarget) -> bool {
        target.mapped_ptr().is_none() && self.imported_ranges(src).is_none()
    }

    pub(crate) fn copy_on_host_worker(
        &self,
        src: &[u8],
        target: &DeviceTransferTarget,
    ) -> Result<()> {
        if src.len() != target.len() {
            return Err(be("host-worker copy size does not match its target"));
        }
        let dst = target
            .mapped_ptr()
            .ok_or_else(|| be("host worker cannot fill this device target"))?;
        let started = pager_profile::active().then(std::time::Instant::now);
        parallel_copy_to_mapped(src, dst);
        if let Some(t0) = started {
            pager_profile::record_memcpy(src.len(), t0.elapsed());
        }
        Ok(())
    }

    pub(crate) fn fill_on_host_worker(
        &self,
        target: &DeviceTransferTarget,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        let ptr = target
            .mapped_ptr()
            .ok_or_else(|| be("host worker cannot fill this device target"))?;
        let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, target.len()) };
        fill(bytes)
    }

    pub(crate) fn fill_now<E: TransferExecutor>(
        &self,
        executor: &E,
        target: &DeviceTransferTarget,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        executor.fill_target_now(target, fill)
    }
}

fn prefill_uploader_supported(mapped: bool, background_dma: bool, dedicated_target: bool) -> bool {
    mapped || (background_dma && dedicated_target)
}

struct PreparedCopy {
    source: Arc<dyn Buffer>,
    source_offset: usize,
    source_ptr: usize,
    target: DeviceTransferTarget,
    len: usize,
    /// Both endpoints must support the session's transfer-family queue. Host staging reports
    /// compatibility only when its allocation is shared across the compute and transfer families.
    dedicated: bool,
}

/// Cloneable, transfer-only view of a Vulkan backend. Decode prefetch workers retain this instead
/// of a complete model backend, avoiding both a backend ownership cycle and access to graph/runtime
/// state that the worker must never touch.
#[derive(Clone)]
pub(crate) struct BackgroundTransferExecutor {
    shared: Arc<VulkanShared>,
    mapped_serial_max_bytes: usize,
}

impl BackgroundTransferExecutor {
    pub(crate) fn from_backend(be_: &VulkanBackend) -> Option<Self> {
        (be_.shared.dedicated_transfer.is_some() && be_.shared.host_overflow_type.is_some()).then(
            || Self {
                shared: Arc::clone(&be_.shared),
                mapped_serial_max_bytes: 0,
            },
        )
    }

    pub(crate) fn with_mapped_serial_max_bytes(mut self, bytes: usize) -> Self {
        self.mapped_serial_max_bytes = bytes;
        self
    }

    fn stage_host_bytes(&self, src: &[u8]) -> Result<(Arc<dyn Buffer>, usize, bool)> {
        let staging: Arc<dyn Buffer> = Arc::new(make_dedicated_host_transfer_buffer(
            &self.shared,
            src.len(),
        )?);
        self.fill_staging(src, staging)
    }

    fn fill_staging(
        &self,
        src: &[u8],
        staging: Arc<dyn Buffer>,
    ) -> Result<(Arc<dyn Buffer>, usize, bool)> {
        let _worker_stage = infr_core::timeline::background_span("resident_producer_staging_copy");
        let ptr = staging
            .as_any()
            .downcast_ref::<VkBuffer>()
            .ok_or_else(|| be("background staging pool returned a non-Vulkan buffer"))?
            .mapped_ptr()
            .ok_or_else(|| be("background transfer staging allocation is not mapped"))?;
        let started = pager_profile::active().then(std::time::Instant::now);
        copy_to_mapped(src, ptr);
        if let Some(t0) = started {
            pager_profile::record_memcpy(src.len(), t0.elapsed());
        }
        Ok((staging, ptr as usize, true))
    }

    fn submit_batches(&self, batches: &[TransferCopyBatch]) -> Result<u64> {
        self.shared
            .submit_transfer_batches(batches)?
            .ok_or_else(|| be("background transfer requested without a transfer-only queue"))
    }

    pub(crate) fn wait(&self, value: u64) -> Result<()> {
        self.shared.wait_dedicated_transfer(value)
    }
}

impl TransferExecutor for BackgroundTransferExecutor {
    fn mapped_serial_max_bytes(&self) -> usize {
        self.mapped_serial_max_bytes
    }

    fn materialize_staging(&self, src: &[u8]) -> Result<(Arc<dyn Buffer>, usize, bool)> {
        self.stage_host_bytes(src)
    }

    fn materialize_filled_staging(
        &self,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<(Arc<dyn Buffer>, usize, bool)> {
        let staging = make_dedicated_host_transfer_buffer(&self.shared, len)?;
        let ptr = staging
            .mapped_ptr()
            .ok_or_else(|| be("background transfer staging allocation is not mapped"))?;
        let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
        fill(bytes)?;
        Ok((Arc::new(staging), ptr as usize, true))
    }

    fn complete_copies_now(
        &self,
        _copies: &[(Arc<dyn Buffer>, usize, DeviceTransferTarget, usize)],
    ) -> Result<()> {
        Err(be(
            "background expert transfer unexpectedly resolved to the synchronous copy path",
        ))
    }

    fn relocate_device_ranges_now(
        &self,
        _copies: &[(DeviceTransferTarget, DeviceTransferTarget)],
    ) -> Result<()> {
        Err(be(
            "background expert transfer cannot relocate unified VRAM ranges",
        ))
    }

    fn fill_target_now(
        &self,
        _target: &DeviceTransferTarget,
        _fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        Err(be(
            "background expert transfer cannot synchronously fill a device target",
        ))
    }
}

/// One backend-resolved transfer batch. The source route and staging ownership are frozen before
/// this value reaches the scheduler; it only records the batch into a command stream or completes
/// it immediately when no recorder is available.
#[derive(Default)]
pub(crate) struct PreparedTransfer {
    copies: Vec<PreparedCopy>,
}

impl PreparedTransfer {
    pub(crate) fn background_compatible(&self) -> bool {
        self.copies.iter().all(|copy| copy.dedicated)
    }

    pub(crate) fn append(&mut self, mut other: Self) {
        self.copies.append(&mut other.copies);
    }

    pub(crate) fn record(self, rec: &crate::Recorder<'_>) -> Result<()> {
        self.record_routed(rec, true)
    }

    fn record_routed(mut self, rec: &crate::Recorder<'_>, allow_dedicated: bool) -> Result<()> {
        let mut dedicated_groups: Vec<TransferCopyBatch> = Vec::new();
        let mut main_groups: Vec<TransferCopyBatch> = Vec::new();
        for copy in &self.copies {
            let groups = if copy.dedicated && allow_dedicated {
                &mut dedicated_groups
            } else {
                &mut main_groups
            };
            let src_handle = as_vk_buf(copy.source.as_ref())?.buffer;
            let dst_handle = as_vk_buf(copy.target.buffer())?.buffer;
            let group = match groups.iter_mut().find(|group| {
                as_vk_buf(group.src.as_ref()).is_ok_and(|buf| buf.buffer == src_handle)
                    && as_vk_buf(group.dst.as_ref()).is_ok_and(|buf| buf.buffer == dst_handle)
            }) {
                Some(group) => group,
                None => {
                    groups.push(TransferCopyBatch {
                        src: Arc::clone(&copy.source),
                        dst: copy.target.buffer_arc(),
                        regions: Vec::new(),
                    });
                    groups.last_mut().expect("group was just appended")
                }
            };
            group.regions.push(
                vk::BufferCopy::default()
                    .src_offset(copy.source_offset as u64)
                    .dst_offset(copy.target.buffer_offset() as u64)
                    .size(copy.len as u64),
            );
        }
        if !dedicated_groups.is_empty() && !rec.submit_dedicated_transfer(&dedicated_groups)? {
            main_groups.append(&mut dedicated_groups);
        }
        if !main_groups.is_empty() {
            rec.host_transfer_barrier();
            for group in &main_groups {
                rec.retain_buffer(Arc::clone(&group.src));
                rec.retain_buffer(Arc::clone(&group.dst));
                rec.copy_regions(group.src.as_ref(), group.dst.as_ref(), &group.regions);
            }
        }
        if pager_profile::active() {
            for copy in &self.copies {
                pager_profile::record_gpu_copy(copy.len);
            }
        }
        self.copies.clear();
        Ok(())
    }

    /// Start this batch on the transfer-only queue without attaching the resulting wait to the
    /// current compute recorder. Decode prefetch carries the returned timeline value forward and
    /// waits only when the predicted target layer actually consumes these slots.
    pub(crate) fn submit_background(
        mut self,
        executor: &BackgroundTransferExecutor,
    ) -> Result<Option<u64>> {
        if self.copies.is_empty() {
            return Ok(None);
        }
        if self.copies.iter().any(|copy| !copy.dedicated) {
            return Err(be(
                "background expert transfer contains a main-queue-only copy",
            ));
        }

        let mut groups: Vec<TransferCopyBatch> = Vec::new();
        for copy in &self.copies {
            let src_handle = as_vk_buf(copy.source.as_ref())?.buffer;
            let dst_handle = as_vk_buf(copy.target.buffer())?.buffer;
            let group = match groups.iter_mut().find(|group| {
                as_vk_buf(group.src.as_ref()).is_ok_and(|buf| buf.buffer == src_handle)
                    && as_vk_buf(group.dst.as_ref()).is_ok_and(|buf| buf.buffer == dst_handle)
            }) {
                Some(group) => group,
                None => {
                    groups.push(TransferCopyBatch {
                        src: Arc::clone(&copy.source),
                        dst: copy.target.buffer_arc(),
                        regions: Vec::new(),
                    });
                    groups.last_mut().expect("group was just appended")
                }
            };
            group.regions.push(
                vk::BufferCopy::default()
                    .src_offset(copy.source_offset as u64)
                    .dst_offset(copy.target.buffer_offset() as u64)
                    .size(copy.len as u64),
            );
        }
        let value = executor.submit_batches(&groups)?;
        if pager_profile::active() {
            for copy in &self.copies {
                pager_profile::record_gpu_copy(copy.len);
            }
        }
        self.copies.clear();
        Ok(Some(value))
    }

    pub(crate) fn complete_now<E: TransferExecutor>(mut self, executor: &E) -> Result<()> {
        if self.copies.is_empty() {
            return Ok(());
        }
        let started = pager_profile::active().then(std::time::Instant::now);
        let mut bytes = 0usize;
        let mut staged = Vec::new();
        for copy in self.copies.drain(..) {
            if let Some(dst) = copy.target.mapped_ptr() {
                let src =
                    unsafe { std::slice::from_raw_parts(copy.source_ptr as *const u8, copy.len) };
                parallel_copy_to_mapped(src, dst);
                bytes = bytes.saturating_add(copy.len);
            } else {
                staged.push((copy.source, copy.source_offset, copy.target, copy.len));
            }
        }
        if let Some(t0) = started {
            pager_profile::record_memcpy(bytes, t0.elapsed());
        }
        executor.complete_copies_now(&staged)
    }
}

/// Parallel host copy used by direct host-visible transfer endpoints. Kept in the transport
/// backend so residency policy never handles raw mapped pointers.
pub(crate) fn parallel_copy_to_mapped(src: &[u8], dst: *mut u8) {
    use rayon::prelude::*;
    const CHUNK: usize = 4 << 20;
    if src.len() <= CHUNK {
        unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst, src.len()) };
        return;
    }
    let dst_addr = dst as usize;
    src.par_chunks(CHUNK)
        .enumerate()
        .for_each(|(i, chunk)| unsafe {
            std::ptr::copy_nonoverlapping(
                chunk.as_ptr(),
                (dst_addr + i * CHUNK) as *mut u8,
                chunk.len(),
            );
        });
}

#[derive(Clone, Copy)]
struct MappedHostCopy {
    src: usize,
    dst: usize,
    len: usize,
}

fn mapped_batch_is_serial(copies: &[MappedHostCopy], max_bytes: usize) -> bool {
    copies.len() <= 1
        || (max_bytes != 0
            && copies
                .iter()
                .try_fold(0usize, |sum, copy| sum.checked_add(copy.len))
                .is_some_and(|bytes| bytes <= max_bytes))
}

pub(crate) fn copy_owned_mapped_batch<'a>(
    uploads: impl IntoIterator<Item = (&'a [u8], &'a DeviceTransferTarget)>,
    serial_max_bytes: usize,
) -> Result<()> {
    // Validate the entire batch before its first write. This route never imports, stages,
    // submits, or waits on a GPU queue, including on its error path.
    #[cfg(test)]
    let mut combined_probe = None;
    let copies = uploads
        .into_iter()
        .map(|(src, target)| {
            if src.len() != target.len() {
                return Err(be("owned CPU upload source and target sizes differ"));
            }
            let dst = target
                .mapped_ptr()
                .ok_or_else(|| be("owned CPU upload target lost its mapping"))?;
            #[cfg(test)]
            if combined_probe.is_none() {
                combined_probe = crate::host_ready_combined_test_support::claim_copy(
                    &as_vk_buf(target.buffer.as_ref())?.shared,
                );
            }
            Ok(MappedHostCopy {
                src: src.as_ptr() as usize,
                dst: dst as usize,
                len: src.len(),
            })
        })
        .collect::<Result<Vec<_>>>()?;
    let _span = infr_core::timeline::background_span("resident_producer_mapped_copy");
    let started = pager_profile::active().then(std::time::Instant::now);
    #[cfg(test)]
    if let Some(probe) = combined_probe {
        probe.before_copy(copies.len())?;
        for (index, copy) in copies.iter().enumerate() {
            // Exercise the same actual memcpy, with a deterministic partial-job fault edge.
            copy_to_mapped_batch(std::slice::from_ref(copy), serial_max_bytes);
            probe.after_copy(index + 1)?;
        }
        return Ok(());
    }
    copy_to_mapped_batch(&copies, serial_max_bytes);
    if let Some(started) = started {
        let bytes = copies.iter().map(|copy| copy.len).sum();
        pager_profile::record_memcpy_batch(copies.len(), bytes, started.elapsed());
    }
    Ok(())
}

fn copy_to_mapped_batch(copies: &[MappedHostCopy], serial_max_bytes: usize) {
    use rayon::prelude::*;

    if mapped_batch_is_serial(copies, serial_max_bytes) {
        for copy in copies {
            unsafe {
                std::ptr::copy_nonoverlapping(copy.src as *const u8, copy.dst as *mut u8, copy.len);
            }
        }
        return;
    }
    copies.par_iter().for_each(|copy| unsafe {
        std::ptr::copy_nonoverlapping(copy.src as *const u8, copy.dst as *mut u8, copy.len);
    });
}

/// A byte range that can be consumed by Vulkan. `mapped_ptr` points at the start of this exact
/// range when the physical backing is host-visible; it is absent for ordinary device-local VRAM.
#[derive(Clone)]
pub(crate) struct DeviceTransferTarget {
    buffer: Arc<dyn Buffer>,
    /// Offset relative to this logical `Buffer` handle (used by `Recorder`, which adds sub_offset).
    buffer_offset: usize,
    /// Absolute offset in the underlying VkBuffer (used by raw one-shot submissions).
    vk_offset: usize,
    mapped_ptr: Option<usize>,
    len: usize,
    /// Arena buffers are created with concurrent sharing across the compute and transfer queue
    /// families whenever a dedicated queue exists.
    dedicated_compatible: bool,
}

impl DeviceTransferTarget {
    pub(crate) fn new(buffer: Arc<dyn Buffer>, offset: usize, len: usize) -> Result<Self> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| be("device transfer target range overflow"))?;
        if end > buffer.len_bytes() {
            return Err(be(format!(
                "device transfer target {offset}..{end} exceeds its {}-byte buffer",
                buffer.len_bytes()
            )));
        }
        let vk_buffer = as_vk_buf(buffer.as_ref())?;
        let vk_offset = vk_buffer
            .sub_offset
            .checked_add(offset)
            .ok_or_else(|| be("device transfer target Vulkan offset overflow"))?;
        let mapped_ptr = vk_buffer
            .mapped_ptr()
            .map(|ptr| unsafe { ptr.add(offset) } as usize);
        Ok(Self {
            buffer,
            buffer_offset: offset,
            vk_offset,
            mapped_ptr,
            len,
            dedicated_compatible: true,
        })
    }

    pub(crate) fn buffer(&self) -> &dyn Buffer {
        self.buffer.as_ref()
    }

    pub(crate) fn buffer_arc(&self) -> Arc<dyn Buffer> {
        Arc::clone(&self.buffer)
    }

    pub(crate) fn buffer_offset(&self) -> usize {
        self.buffer_offset
    }

    pub(crate) fn vk_offset(&self) -> usize {
        self.vk_offset
    }

    pub(crate) fn mapped_ptr(&self) -> Option<*mut u8> {
        self.mapped_ptr.map(|ptr| ptr as *mut u8)
    }

    pub(crate) fn len(&self) -> usize {
        self.len
    }

    pub(crate) fn subtarget(&self, offset: usize, len: usize) -> Result<Self> {
        let end = offset
            .checked_add(len)
            .ok_or_else(|| be("device transfer sub-range overflow"))?;
        if end > self.len {
            return Err(be("device transfer sub-range exceeds its parent target"));
        }
        Ok(Self {
            buffer: Arc::clone(&self.buffer),
            buffer_offset: self
                .buffer_offset
                .checked_add(offset)
                .ok_or_else(|| be("device transfer sub-range Vulkan offset overflow"))?,
            vk_offset: self
                .vk_offset
                .checked_add(offset)
                .ok_or_else(|| be("device transfer sub-range Vulkan offset overflow"))?,
            mapped_ptr: self.mapped_ptr.map(|ptr| ptr + offset),
            len,
            dedicated_compatible: self.dedicated_compatible,
        })
    }
}

fn make_dedicated_host_transfer_buffer(
    shared: &Arc<VulkanShared>,
    size: usize,
) -> Result<VkBuffer> {
    let memory_type = shared
        .host_overflow_type
        .ok_or_else(|| be("background transfer has no host-visible system-memory type"))?;
    let queue_families = shared
        .dedicated_transfer_families()
        .ok_or_else(|| be("background transfer has no transfer-only queue family"))?;
    let info = vk::BufferCreateInfo::default()
        .size(crate::fill_span(size))
        .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
        .sharing_mode(vk::SharingMode::CONCURRENT)
        .queue_family_indices(&queue_families);
    let buffer = unsafe { shared.device.create_buffer(&info, None) }.map_err(|error| {
        be(format!(
            "create_buffer(background-transfer-staging): {error}"
        ))
    })?;
    let requirements = unsafe { shared.device.get_buffer_memory_requirements(buffer) };
    if requirements.memory_type_bits & (1 << memory_type) == 0 {
        unsafe { shared.device.destroy_buffer(buffer, None) };
        return Err(be(
            "background transfer staging is incompatible with host-visible system memory",
        ));
    }
    let alloc_info = vk::MemoryAllocateInfo::default()
        .allocation_size(requirements.size)
        .memory_type_index(memory_type);
    let memory = match unsafe { shared.device.allocate_memory(&alloc_info, None) } {
        Ok(memory) => memory,
        Err(error) => {
            unsafe { shared.device.destroy_buffer(buffer, None) };
            return Err(background_staging_error(
                error,
                format!(
                    "allocate_memory(background-transfer-staging, {})",
                    requirements.size
                ),
            ));
        }
    };
    let ptr = match unsafe {
        shared
            .device
            .map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty())
    } {
        Ok(ptr) => ptr as *mut u8,
        Err(error) => {
            unsafe {
                shared.device.free_memory(memory, None);
                shared.device.destroy_buffer(buffer, None);
            }
            return Err(background_staging_error(
                error,
                "map_memory(background-transfer-staging)",
            ));
        }
    };
    if let Err(error) = unsafe { shared.device.bind_buffer_memory(buffer, memory, 0) } {
        unsafe {
            shared.device.unmap_memory(memory);
            shared.device.free_memory(memory, None);
            shared.device.destroy_buffer(buffer, None);
        }
        return Err(be(format!(
            "bind_buffer_memory(background-transfer-staging): {error}"
        )));
    }
    Ok(VkBuffer {
        shared: Arc::clone(shared),
        buffer,
        backing: Backing::Vram {
            memory,
            ptr,
            spilled: true,
        },
        size,
        mem_size: requirements.size,
        location: MemoryLocation::GpuOnly,
        sub_offset: 0,
        own_addr: None,
        act_bytes: 0,
        expert_addresses: Arc::default(),
    })
}

impl VulkanBackend {
    /// Allocate staging explicitly on the host-visible non-device-local heap when the device
    /// exposes one. This prevents a small RDNA2 ReBAR heap from being consumed by the fallback
    /// that exists precisely because the expert arena did not fit that heap.
    fn make_host_transfer_buffer(&self, size: usize) -> Result<(VkBuffer, bool)> {
        let Some(memory_type) = self.shared.host_overflow_type else {
            return self
                .make_buf(size, MemoryLocation::CpuToGpu, "host-transfer-staging")
                .map(|buffer| (buffer, false));
        };
        let queue_families = self.shared.dedicated_transfer_families();
        let mut info = vk::BufferCreateInfo::default()
            .size(crate::fill_span(size))
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST);
        if let Some(families) = queue_families.as_ref() {
            info = info
                .sharing_mode(vk::SharingMode::CONCURRENT)
                .queue_family_indices(families);
        } else {
            info = info.sharing_mode(vk::SharingMode::EXCLUSIVE);
        }
        let buffer = unsafe { self.shared.device.create_buffer(&info, None) }
            .map_err(|error| be(format!("create_buffer(host-transfer-staging): {error}")))?;
        let requirements = unsafe { self.shared.device.get_buffer_memory_requirements(buffer) };
        if requirements.memory_type_bits & (1 << memory_type) == 0 {
            unsafe { self.shared.device.destroy_buffer(buffer, None) };
            return self
                .make_buf(size, MemoryLocation::CpuToGpu, "host-transfer-staging")
                .map(|buffer| (buffer, false));
        }
        self.alloc_vram_mapped(buffer, size, &requirements, memory_type, true, false, false)
            .inspect_err(|_| unsafe { self.shared.device.destroy_buffer(buffer, None) })
            .map(|buffer| (buffer, queue_families.is_some()))
    }

    /// Materialize bytes in a temporary host-visible Vulkan buffer without submitting work. The
    /// returned owner must stay alive until every command that reads it has completed.
    fn stage_host_bytes(&self, src: &[u8]) -> Result<(Arc<dyn Buffer>, usize, bool)> {
        let (staging, dedicated_compatible) = self.make_host_transfer_buffer(src.len())?;
        let ptr = staging
            .mapped_ptr()
            .ok_or_else(|| be("host transfer staging allocation is not mapped"))?;
        let started = pager_profile::active().then(std::time::Instant::now);
        copy_to_mapped(src, ptr);
        if let Some(t0) = started {
            pager_profile::record_memcpy(src.len(), t0.elapsed());
        }
        Ok((Arc::new(staging), ptr as usize, dedicated_compatible))
    }

    /// Fill one target range. The callback always receives writable host memory, either the final
    /// mapped destination or a temporary staging allocation. The staged path is synchronous; it
    /// is the universal correctness fallback used only when a direct/imported batch is unavailable.
    fn write_device_target(
        &self,
        target: &DeviceTransferTarget,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        if let Some(ptr) = target.mapped_ptr() {
            let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, target.len()) };
            fill(bytes)?;
            return Ok(());
        }

        let (staging, _) = self.make_host_transfer_buffer(target.len())?;
        let staging_ptr = staging
            .mapped_ptr()
            .ok_or_else(|| be("host transfer staging allocation is not mapped"))?;
        let staging_bytes = unsafe { std::slice::from_raw_parts_mut(staging_ptr, target.len()) };
        fill(staging_bytes)?;
        let source: Arc<dyn Buffer> = Arc::new(staging);
        self.copy_transfer_targets_now(&[(source, 0, target.clone(), target.len())])?;
        Ok(())
    }

    /// Execute already-materialized buffer copies immediately on the main queue. Used by the
    /// Decode overlap compatibility path when no ambient recorder exists; mapped destinations can
    /// still avoid this through their direct CPU fallback.
    fn copy_transfer_targets_now(
        &self,
        copies: &[(Arc<dyn Buffer>, usize, DeviceTransferTarget, usize)],
    ) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }
        let mut resolved = Vec::with_capacity(copies.len());
        for (source, source_offset, target, len) in copies {
            if *len > target.len() {
                return Err(be("immediate transfer exceeds its device target"));
            }
            resolved.push((
                as_vk_buf(source.as_ref())?.buffer,
                *source_offset as u64,
                as_vk_buf(target.buffer())?.buffer,
                target.vk_offset() as u64,
                *len as u64,
            ));
        }
        let shared = Arc::clone(&self.shared);
        self.one_shot(move |cmd| unsafe {
            let host = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::HOST_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
            shared.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[host],
                &[],
                &[],
            );
            for &(src, src_offset, dst, dst_offset, len) in &resolved {
                shared.device.cmd_copy_buffer(
                    cmd,
                    src,
                    dst,
                    &[vk::BufferCopy::default()
                        .src_offset(src_offset)
                        .dst_offset(dst_offset)
                        .size(len)],
                );
            }
        })?;
        if pager_profile::active() {
            let bytes = copies
                .iter()
                .fold(0usize, |total, copy| total.saturating_add(copy.3));
            pager_profile::record_gpu_copy(bytes);
        }
        Ok(())
    }

    /// Move device-resident ranges without exposing Vulkan queue or memory details to the pager.
    /// This is a rare ownership-boundary operation (KV growth / phase arena claim), so one
    /// synchronous batched submission is preferable to per-slot submissions or CPU round-trips.
    fn relocate_device_targets_now(
        &self,
        copies: &[(DeviceTransferTarget, DeviceTransferTarget)],
    ) -> Result<()> {
        if copies.is_empty() {
            return Ok(());
        }

        struct Group {
            src: vk::Buffer,
            dst: vk::Buffer,
            regions: Vec<vk::BufferCopy>,
        }

        let mut groups: Vec<Group> = Vec::new();
        let mut bytes = 0usize;
        for (source, target) in copies {
            if source.len() != target.len() {
                return Err(be("device relocation source and target sizes differ"));
            }
            let src = as_vk_buf(source.buffer())?.buffer;
            let dst = as_vk_buf(target.buffer())?.buffer;
            let src_start = source.vk_offset();
            let src_end = src_start
                .checked_add(source.len())
                .ok_or_else(|| be("device relocation source range overflow"))?;
            let dst_start = target.vk_offset();
            let dst_end = dst_start
                .checked_add(target.len())
                .ok_or_else(|| be("device relocation target range overflow"))?;
            if src == dst && src_start < dst_end && dst_start < src_end {
                return Err(be("device relocation ranges overlap in one Vulkan buffer"));
            }
            let group = match groups
                .iter_mut()
                .find(|group| group.src == src && group.dst == dst)
            {
                Some(group) => group,
                None => {
                    groups.push(Group {
                        src,
                        dst,
                        regions: Vec::new(),
                    });
                    groups.last_mut().expect("group was just appended")
                }
            };
            group.regions.push(
                vk::BufferCopy::default()
                    .src_offset(src_start as u64)
                    .dst_offset(dst_start as u64)
                    .size(source.len() as u64),
            );
            bytes = bytes.saturating_add(source.len());
        }

        let shared = Arc::clone(&self.shared);
        self.one_shot(move |cmd| unsafe {
            // The execution gate prevents new arena users while this transaction runs. These
            // barriers close the write-after-read hazard against already-submitted expert reads
            // and publish the relocated bytes to subsequent compute submissions.
            let before = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
                .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
            shared.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::PipelineStageFlags::TRANSFER,
                vk::DependencyFlags::empty(),
                &[before],
                &[],
                &[],
            );
            for group in &groups {
                shared
                    .device
                    .cmd_copy_buffer(cmd, group.src, group.dst, &group.regions);
            }
            let after = vk::MemoryBarrier::default()
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::MEMORY_READ);
            shared.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[after],
                &[],
                &[],
            );
        })?;
        if tracing::enabled!(tracing::Level::DEBUG) {
            tracing::debug!(
                relocated_ranges = copies.len(),
                relocated_bytes = bytes,
                "compacted device-resident ranges for a unified VRAM claim"
            );
        }
        Ok(())
    }
}

impl TransferExecutor for VulkanBackend {
    fn handoff_gpu_decode(&self, session: &mut crate::pager::MoePagerSession) -> Result<()> {
        session.handoff_gpu_decode(self)
    }

    fn materialize_staging(&self, src: &[u8]) -> Result<(Arc<dyn Buffer>, usize, bool)> {
        VulkanBackend::stage_host_bytes(self, src)
    }

    fn materialize_filled_staging(
        &self,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<(Arc<dyn Buffer>, usize, bool)> {
        let (staging, dedicated) = self.make_host_transfer_buffer(len)?;
        let ptr = staging
            .mapped_ptr()
            .ok_or_else(|| be("host transfer staging allocation is not mapped"))?;
        let bytes = unsafe { std::slice::from_raw_parts_mut(ptr, len) };
        fill(bytes)?;
        Ok((Arc::new(staging), ptr as usize, dedicated))
    }

    fn complete_copies_now(
        &self,
        copies: &[(Arc<dyn Buffer>, usize, DeviceTransferTarget, usize)],
    ) -> Result<()> {
        VulkanBackend::copy_transfer_targets_now(self, copies)
    }

    fn relocate_device_ranges_now(
        &self,
        copies: &[(DeviceTransferTarget, DeviceTransferTarget)],
    ) -> Result<()> {
        VulkanBackend::relocate_device_targets_now(self, copies)
    }

    fn phase_readback_supported(&self) -> bool {
        true
    }

    fn read_device_ranges_now(
        &self,
        sources: &[DeviceTransferTarget],
        dst: &mut [u8],
    ) -> Result<bool> {
        let bytes = sources
            .iter()
            .try_fold(0usize, |n, s| n.checked_add(s.len()))
            .ok_or_else(|| be("phase readback size overflow"))?;
        if bytes != dst.len() || bytes == 0 {
            return Err(be("phase readback destination size mismatch"));
        }
        let readback: Arc<dyn Buffer> =
            match self.alloc(bytes, infr_core::backend::BufferUsage::Readback) {
                Ok(buffer) => Arc::from(buffer),
                Err(error) => {
                    // No transfer has been submitted; staging pressure retains ordinary SSD reads.
                    tracing::warn!(%error, "Prefill RAM loan readback allocation declined");
                    return Ok(false);
                }
            };
        let mut offset = 0;
        let copies = sources
            .iter()
            .map(|src| {
                let dest = DeviceTransferTarget::new(readback.clone(), offset, src.len())?;
                offset += src.len();
                Ok((src.clone(), dest))
            })
            .collect::<Result<Vec<_>>>()?;
        self.relocate_device_targets_now(&copies)?;
        self.download(readback.as_ref(), dst)?;
        Ok(true)
    }

    fn fill_target_now(
        &self,
        target: &DeviceTransferTarget,
        fill: impl FnOnce(&mut [u8]) -> Result<()>,
    ) -> Result<()> {
        VulkanBackend::write_device_target(self, target, fill)
    }
}

#[cfg(test)]
#[path = "transfer_retirement_tests.rs"]
mod retirement_tests;

#[cfg(test)]
#[path = "transfer_fill_tests.rs"]
mod fill_tests;

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use infr_core::backend::Buffer;

    use super::{
        copy_to_mapped_batch, mapped_batch_is_serial, timestamp_delta_ns, MappedHostCopy,
        SessionTransferPlan,
    };
    use crate::{ImportedHostAllocation, ImportedHostShard};

    #[test]
    fn prefill_dma_is_independent_of_target_cpu_mapping() {
        use super::prefill_uploader_supported;
        assert!(prefill_uploader_supported(false, true, true));
        assert!(prefill_uploader_supported(true, false, false));
        assert!(!prefill_uploader_supported(false, false, true));
        assert!(!prefill_uploader_supported(false, true, false));
    }

    struct DummyBuffer(usize);

    impl Buffer for DummyBuffer {
        fn len_bytes(&self) -> usize {
            self.0
        }

        fn as_any(&self) -> &dyn std::any::Any {
            self
        }
    }

    #[test]
    fn timestamp_delta_masks_wrapped_queue_ticks() {
        assert_eq!(timestamp_delta_ns(100, 140, 64, 2.0), 80);
        assert_eq!(timestamp_delta_ns(250, 5, 8, 1.0), 11);
        assert_eq!(timestamp_delta_ns(1, 2, 0, 1.0), 0);
    }

    #[test]
    fn mapped_copy_threshold_preserves_default_and_rejects_overflow() {
        let copy = |len| MappedHostCopy {
            src: 0,
            dst: 0,
            len,
        };
        assert!(mapped_batch_is_serial(&[], 0));
        assert!(mapped_batch_is_serial(&[copy(4096)], 0));
        assert!(!mapped_batch_is_serial(&[copy(1024), copy(2048)], 0));
        assert!(mapped_batch_is_serial(&[copy(1024), copy(2048)], 3072));
        assert!(!mapped_batch_is_serial(&[copy(1024), copy(2048)], 3071));
        assert!(!mapped_batch_is_serial(
            &[copy(usize::MAX), copy(1)],
            usize::MAX
        ));
    }

    #[test]
    fn serial_and_parallel_mapped_batches_preserve_payloads_and_guards() {
        for count in [0, 1, 2, 3, 6, 12, 24] {
            let sources = (0..count)
                .map(|i| {
                    (0..257 + i * 17)
                        .map(|j| (i * 29 + j) as u8)
                        .collect::<Vec<_>>()
                })
                .collect::<Vec<_>>();
            let mut expected = vec![0xa5; count * 1024 + 64];
            for (i, source) in sources.iter().enumerate() {
                expected[i * 1024 + 32..i * 1024 + 32 + source.len()].copy_from_slice(source);
            }
            for threshold in [0, 1, usize::MAX] {
                let mut dst = vec![0xa5; expected.len()];
                let copies = sources
                    .iter()
                    .enumerate()
                    .map(|(i, source)| MappedHostCopy {
                        src: source.as_ptr() as usize,
                        dst: unsafe { dst.as_mut_ptr().add(i * 1024 + 32) } as usize,
                        len: source.len(),
                    })
                    .collect::<Vec<_>>();
                copy_to_mapped_batch(&copies, threshold);
                assert_eq!(dst, expected);
            }
        }
    }

    #[test]
    #[ignore = "opt-in mapped device-local transport benchmark; no inference gain claim"]
    fn benchmark_mapped_miss_copy_policy() {
        use ash::vk;
        use gpu_allocator::MemoryLocation;
        let be = crate::VulkanBackend::new().expect("benchmark Vulkan device");
        // Each expert has three differently-sized banks, as on FlashNext Q4_K_M.
        let strides = [524_288usize, 720_896, 950_272];
        let buffer_bytes = strides.iter().sum::<usize>() * 8;
        let (buffer, _) = be
            .alloc_mapped_arena_bda(buffer_bytes)
            .expect("coherent mapped VRAM");
        let ptr = crate::as_vk_buf(buffer.as_ref())
            .unwrap()
            .mapped_ptr()
            .unwrap();
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(10)
            .build()
            .unwrap();
        for experts in [1, 2, 3, 4, 8] {
            let sources = (0..experts * 3)
                .map(|i| vec![(i * 19 + 7) as u8; strides[i % 3]])
                .collect::<Vec<_>>();
            let mut offset = 0;
            let copies = sources
                .iter()
                .map(|src| {
                    let copy = MappedHostCopy {
                        src: src.as_ptr() as usize,
                        dst: unsafe { ptr.add(offset) } as usize,
                        len: src.len(),
                    };
                    offset += src.len();
                    copy
                })
                .collect::<Vec<_>>();
            let readback = be
                .make_buf(offset, MemoryLocation::GpuToCpu, "mapped-copy-benchmark")
                .expect("readback buffer");
            pool.install(|| {
                for pass in 0..6 {
                    let order = if pass % 2 == 0 { [false, true] } else { [true, false] };
                    for serial in order {
                        let threshold = if serial { usize::MAX } else { 0 };
                        for _ in 0..8 { copy_to_mapped_batch(&copies, threshold); }
                        let started = std::time::Instant::now();
                        for _ in 0..96 { copy_to_mapped_batch(&copies, threshold); }
                        let elapsed_us = started.elapsed().as_secs_f64() * 1e6 / 96.0;
                        // A real GPU readback after the timing flushes/validates CPU writes.
                        let mut downloaded = vec![0; offset];
                        let src = crate::as_vk_buf(buffer.as_ref()).unwrap().buffer;
                        be.one_shot(|cmd| unsafe {
                            let barrier = vk::MemoryBarrier::default()
                                .src_access_mask(vk::AccessFlags::HOST_WRITE)
                                .dst_access_mask(vk::AccessFlags::TRANSFER_READ);
                            be.shared.device.cmd_pipeline_barrier(cmd,
                                vk::PipelineStageFlags::HOST, vk::PipelineStageFlags::TRANSFER,
                                vk::DependencyFlags::empty(), &[barrier], &[], &[]);
                            be.shared.device.cmd_copy_buffer(cmd, src, readback.buffer,
                                &[vk::BufferCopy::default().size(offset as u64)]);
                        }).unwrap();
                        unsafe { std::ptr::copy_nonoverlapping(readback.mapped_ptr().unwrap(),
                            downloaded.as_mut_ptr(), offset); }
                        let mut cursor = 0;
                        for src in &sources {
                            assert_eq!(&downloaded[cursor..cursor + src.len()], src);
                            cursor += src.len();
                        }
                        println!("mapped_copy experts={experts} bytes={offset} pass={pass} serial={serial} us={elapsed_us:.3}");
                    }
                }
            });
        }
    }

    #[test]
    fn mapped_host_batch_copies_disjoint_ranges_exactly() {
        let sources = [vec![0x17u8; 257], vec![0x5cu8; 513], vec![0xe1u8; 129]];
        let offsets = [0usize, 320, 896];
        let mut dst = vec![0u8; 1100];
        let copies = sources
            .iter()
            .zip(offsets)
            .map(|(src, offset)| MappedHostCopy {
                src: src.as_ptr() as usize,
                dst: unsafe { dst.as_mut_ptr().add(offset) } as usize,
                len: src.len(),
            })
            .collect::<Vec<_>>();

        copy_to_mapped_batch(&copies, 0);

        for (src, offset) in sources.iter().zip(offsets) {
            assert_eq!(&dst[offset..offset + src.len()], src);
        }
    }

    #[test]
    fn frozen_import_plan_resolves_only_its_imported_prefix() {
        let host = [0u8; 128];
        let plan = SessionTransferPlan::new(vec![ImportedHostAllocation {
            base: host.as_ptr() as usize,
            logical_len: host.len(),
            imported_len: 64,
            shards: vec![
                ImportedHostShard {
                    offset: 0,
                    len: 32,
                    buffer: Arc::new(DummyBuffer(32)),
                },
                ImportedHostShard {
                    offset: 32,
                    len: 32,
                    buffer: Arc::new(DummyBuffer(32)),
                },
            ],
        }]);

        let ranges = plan
            .imported_ranges(&host[16..48])
            .expect("range lies in the frozen imported prefix");
        assert_eq!(
            ranges
                .iter()
                .map(|range| (range.offset, range.len))
                .collect::<Vec<_>>(),
            vec![(16, 16), (0, 16)]
        );
        assert!(plan.source_is_imported(&host[16..48]));
        assert!(!plan.source_is_imported(&host[64..80]));
        assert!(plan.imported_ranges(&host[64..80]).is_none());

        let unrelated = vec![0u8; 16];
        assert!(plan.imported_ranges(&unrelated).is_none());
    }

    #[test]
    fn shedding_an_idle_import_tail_preserves_the_remaining_prefix() {
        let host = [0u8; 64];
        let plan = SessionTransferPlan::new(vec![ImportedHostAllocation {
            base: host.as_ptr() as usize,
            logical_len: host.len(),
            imported_len: host.len(),
            shards: vec![
                ImportedHostShard {
                    offset: 0,
                    len: 32,
                    buffer: Arc::new(DummyBuffer(32)),
                },
                ImportedHostShard {
                    offset: 32,
                    len: 32,
                    buffer: Arc::new(DummyBuffer(32)),
                },
            ],
        }]);

        assert_eq!(plan.shed_unused_import_tails(1), 32);
        assert!(plan.imported_ranges(&host[..32]).is_some());
        assert!(plan.imported_ranges(&host[32..48]).is_none());
    }

    #[test]
    fn shedding_does_not_release_a_tail_retained_by_a_command() {
        let host = [0u8; 64];
        let tail: Arc<dyn Buffer> = Arc::new(DummyBuffer(32));
        let command_keepalive = Arc::clone(&tail);
        let plan = SessionTransferPlan::new(vec![ImportedHostAllocation {
            base: host.as_ptr() as usize,
            logical_len: host.len(),
            imported_len: host.len(),
            shards: vec![
                ImportedHostShard {
                    offset: 0,
                    len: 32,
                    buffer: Arc::new(DummyBuffer(32)),
                },
                ImportedHostShard {
                    offset: 32,
                    len: 32,
                    buffer: tail,
                },
            ],
        }]);

        assert_eq!(plan.shed_unused_import_tails(32), 0);
        assert!(plan.imported_ranges(&host[32..]).is_some());
        drop(command_keepalive);
        assert_eq!(plan.shed_unused_import_tails(32), 32);
        assert!(plan.imported_ranges(&host[32..]).is_none());
    }
}
