//! Bounded, synchronous HOST_ALLOCATION links; include as a child of infr-vulkan.
//! Each worker submits only to its own backend. GPU -> RAM -> GPU, no CPU payload
//! memcpy. Host witnesses/queue waits remain; this is neither VRAM P2P nor GPU-only sync.
use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, AtomicU8, Ordering};
use std::sync::{Arc, Mutex, MutexGuard};

use ash::vk;
use infr_core::backend::Buffer;
use infr_core::error::{Error, Result};
use infr_core::{hostmem, hostpager::AlignedHostBuffer};

use crate::{as_vk_buf, be, VulkanBackend, VulkanShared};

const READY: u8 = 0;
const READING: u8 = 1;
const CONSUMED: u8 = 2;
const FAILED: u8 = 3;
const WRITING: u8 = 4;
static PREPARE: Mutex<()> = Mutex::new(());

struct Slot {
    producer: Arc<dyn Buffer>,
    consumer: Arc<dyn Buffer>,
}
struct Book {
    free: Vec<usize>,
    order: VecDeque<usize>,
    sequence: Vec<Option<u64>>,
    last: Option<u64>,
}
impl Book {
    fn reserve(&mut self, sequence: u64) -> Result<usize> {
        if self.last.is_some_and(|last| sequence <= last) {
            return Err(be("activation sequence must increase globally"));
        }
        let slot = self
            .free
            .pop()
            .ok_or_else(|| be("activation ring full; retry after lease retirement"))?;
        self.last = Some(sequence);
        self.sequence[slot] = Some(sequence);
        self.order.push_back(slot);
        Ok(slot)
    }
    fn validate(&self, slot: usize, sequence: u64) -> Result<()> {
        // Different sessions may form a downstream cohort in a different order.
        // The executor enforces each session's sequence; the link owns only slot
        // generations and single consumption, not an application-wide FIFO.
        if self.sequence.get(slot) != Some(&Some(sequence)) || !self.order.contains(&slot) {
            return Err(be("stale or already consumed activation ticket"));
        }
        Ok(())
    }
    fn consume(&mut self, slot: usize, sequence: u64) -> Result<()> {
        self.validate(slot, sequence)?;
        self.order.retain(|&entry| entry != slot);
        Ok(())
    }
    fn release(&mut self, slot: usize, sequence: u64) {
        if self.sequence.get(slot) == Some(&Some(sequence)) {
            self.sequence[slot] = None;
            self.order.retain(|&entry| entry != slot);
            self.free.push(slot);
        }
    }
}
struct Ring {
    slots: Vec<Slot>,
    producer: Arc<VulkanShared>,
    consumer: Arc<VulkanShared>,
    book: Mutex<Book>,
    failed: AtomicBool,
    capacity: usize,
    host_bytes: usize,
}
pub struct ActivationSender(Arc<Ring>);
pub struct ActivationReceiver(Arc<Ring>);
/// An input plane pack. All buffers remain borrowed until the whole forward has completed.
pub struct ActivationRead<'a> {
    pub receiver: &'a ActivationReceiver,
    pub ticket: &'a ActivationTicket,
    pub parts: Vec<(&'a dyn Buffer, usize, usize)>,
}
/// One output frame in a coalesced batch; sequence numbers retain their link-global meaning.
pub struct ActivationWrite<'a> {
    pub sender: &'a ActivationSender,
    pub sequence: u64,
    pub parts: Vec<(&'a dyn Buffer, usize, usize)>,
}
/// Clones share a single lease. Its slot cannot be reused until the LAST clone drops.
#[derive(Clone)]
pub struct ActivationTicket(Arc<Lease>);
struct Lease {
    ring: Arc<Ring>,
    slot: usize,
    bytes: usize,
    sequence: u64,
    phase: AtomicU8,
}

fn unsupported(message: &str) -> Error {
    Error::Unsupported(message.to_owned())
}
fn geometry(capacity: usize, slots: usize) -> Result<(usize, usize)> {
    if capacity == 0 || slots == 0 || !capacity.is_multiple_of(4) {
        return Err(be(
            "activation link needs nonzero slots and a positive 4-byte capacity",
        ));
    }
    let align = AlignedHostBuffer::ALIGNMENT;
    let stride = capacity
        .checked_add(align - 1)
        .map(|n| n / align * align)
        .ok_or_else(|| be("activation slot size overflow"))?;
    Ok((
        stride,
        stride
            .checked_mul(slots)
            .ok_or_else(|| be("activation ring size overflow"))?,
    ))
}
impl Ring {
    fn book(&self) -> Result<MutexGuard<'_, Book>> {
        if self.failed.load(Ordering::Acquire) {
            return Err(be("activation link is poisoned"));
        }
        self.book
            .lock()
            .map_err(|_| be("activation link lock poisoned"))
    }
    fn quarantine(this: &Arc<Self>) {
        if !this.failed.swap(true, Ordering::AcqRel) {
            // A failed host witness cannot certify retirement. Keep the bounded ring AND
            // imported owners alive until process teardown; never retry/reuse uncertain bytes.
            std::mem::forget(Arc::clone(this));
        }
    }
}

/// Prepare once, before Decode. Only Unsupported permits the caller's host-Vec fallback.
/// Sequence numbers are link-global and strictly increasing; ring-full is a retryable
/// Backend error, does not advance sequence, and never blocks a GPU worker.
pub fn shared_activation_link(
    producer: &VulkanBackend,
    consumer: &VulkanBackend,
    capacity: usize,
    slots: usize,
) -> Result<(ActivationSender, ActivationReceiver)> {
    let (stride, bytes) = geometry(capacity, slots)?;
    let _prepare = PREPARE
        .lock()
        .map_err(|_| be("activation preparation lock poisoned"))?;
    let mut extensions = Vec::new();
    for device in [producer, consumer] {
        if let Some(error) = device.shared.queue_submit_failure() {
            return Err(be(error));
        }
        if device.shared.caps.unified_memory {
            return Err(unsupported(
                "activation host import currently targets discrete GPUs",
            ));
        }
        if device.device_uuid().is_none() {
            return Err(unsupported("activation device UUID unavailable"));
        }
        let ext = device
            .shared
            .external_memory_host
            .as_ref()
            .ok_or_else(|| unsupported("VK_EXT_external_memory_host unavailable"))?;
        if device.shared.host_import_alignment == 0
            || stride as u64 > device.shared.max_mem_alloc_size
            || !stride.is_multiple_of(device.shared.host_import_alignment)
            || !AlignedHostBuffer::ALIGNMENT.is_multiple_of(device.shared.host_import_alignment)
        {
            return Err(unsupported("activation host import alignment unsupported"));
        }
        let query = vk::PhysicalDeviceExternalBufferInfo::default()
            .usage(vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
            .handle_type(vk::ExternalMemoryHandleTypeFlags::HOST_ALLOCATION_EXT);
        let mut properties = vk::ExternalBufferProperties::default();
        unsafe {
            device
                .shared
                .instance
                .get_physical_device_external_buffer_properties(
                    device.shared.physical_device,
                    &query,
                    &mut properties,
                );
        }
        if !properties
            .external_memory_properties
            .external_memory_features
            .contains(vk::ExternalMemoryFeatureFlags::IMPORTABLE)
        {
            return Err(unsupported(
                "HOST_ALLOCATION transfer buffer import unsupported",
            ));
        }
        // Same total-process RAM target/reserve arithmetic as existing host allocations.
        let room = hostmem::unified_device_budget_for_snapshot(
            device.cfg(),
            hostmem::available_bytes(),
            hostmem::total_bytes(),
            hostmem::process_resident_bytes(),
        )
        .ok_or_else(|| unsupported("activation host RAM budget unavailable"))?;
        if bytes as u64 > room {
            return Err(be("activation ring exceeds remaining host RAM budget"));
        }
        extensions.push(ext);
    }
    if producer.device_uuid() == consumer.device_uuid() {
        return Err(be(
            "activation link endpoints must be different physical GPUs",
        ));
    }
    let owner = AlignedHostBuffer::new(bytes)?;
    let mut storage = Vec::with_capacity(slots);
    for slot in 0..slots {
        let mut imports = Vec::new();
        for (device, ext) in [producer, consumer].into_iter().zip(&extensions) {
            // Exactly one import, without try_import_host_shard's BDA retry/fallback.
            let imported = device
                .try_import_host_shard_with_address(
                    ext,
                    owner.clone(),
                    slot * stride,
                    stride,
                    false,
                )
                .map_err(|error| match error {
                    Error::Backend(ref message)
                        if message
                            .starts_with("no coherent memory type for imported host pointer")
                            || message.starts_with("imported-host shard is ")
                            || message.ends_with(
                                &vk::Result::ERROR_INVALID_EXTERNAL_HANDLE.to_string(),
                            ) =>
                    {
                        Error::Unsupported(format!("activation host import unsupported: {message}"))
                    }
                    other => other, // In particular, never downgrade DEVICE_LOST/OOM to Unsupported.
                })?;
            imports.push(imported.buffer);
        }
        storage.push(Slot {
            producer: imports.remove(0),
            consumer: imports.remove(0),
        });
    }
    let ring = Arc::new(Ring {
        slots: storage,
        producer: producer.shared.clone(),
        consumer: consumer.shared.clone(),
        capacity,
        host_bytes: owner.allocated_len(),
        failed: AtomicBool::new(false),
        book: Mutex::new(Book {
            free: (0..slots).rev().collect(),
            order: VecDeque::with_capacity(slots),
            sequence: vec![None; slots],
            last: None,
        }),
    });
    Ok((ActivationSender(ring.clone()), ActivationReceiver(ring)))
}

fn check_buffer(
    be_: &VulkanBackend,
    expected: &Arc<VulkanShared>,
    buffer: &dyn Buffer,
    bytes: usize,
    capacity: usize,
) -> Result<()> {
    if !Arc::ptr_eq(&be_.shared, expected) {
        return Err(be("wrong activation endpoint/backend"));
    }
    let buffer = as_vk_buf(buffer)?;
    if matches!(buffer.backing, crate::Backing::RecordingAlias { .. }) {
        return Err(be(
            "a recording-only alias cannot be submitted as an activation",
        ));
    }
    if !Arc::ptr_eq(&buffer.shared, expected) {
        return Err(be("activation buffer belongs to another VkDevice"));
    }
    if bytes == 0
        || !bytes.is_multiple_of(4)
        || bytes > capacity
        || bytes > buffer.size
        || !buffer.sub_offset.is_multiple_of(4)
    {
        return Err(be(
            "activation copy exceeds extent or is not 4-byte aligned",
        ));
    }
    if let Some(error) = be_.shared.queue_submit_failure() {
        return Err(be(error));
    }
    Ok(())
}

fn validate_parts(
    be_: &VulkanBackend,
    expected: &Arc<VulkanShared>,
    parts: &[(&dyn Buffer, usize, usize)],
    capacity: usize,
) -> Result<usize> {
    let mut total = 0usize;
    for &(buffer, offset, bytes) in parts {
        check_buffer(be_, expected, buffer, bytes, capacity)?;
        if !offset.is_multiple_of(4)
            || offset
                .checked_add(bytes)
                .is_none_or(|end| end > buffer.len_bytes())
        {
            return Err(be("activation plane exceeds its buffer extent"));
        }
        total = total
            .checked_add(bytes)
            .ok_or_else(|| be("activation plane size overflow"))?;
    }
    if total == 0 || total > capacity {
        return Err(be("activation planes exceed slot capacity"));
    }
    Ok(total)
}

pub(crate) type CopyRegion = (vk::Buffer, usize, vk::Buffer, usize, usize);

fn part_regions(
    parts: &[(&dyn Buffer, usize, usize)],
    shared: &dyn Buffer,
    publish: bool,
) -> Result<Vec<CopyRegion>> {
    let shared = as_vk_buf(shared)?;
    let mut offset = shared.sub_offset;
    let mut copies = Vec::with_capacity(parts.len());
    for &(buffer, buffer_offset, bytes) in parts {
        let buffer = as_vk_buf(buffer)?;
        let local_offset = buffer
            .sub_offset
            .checked_add(buffer_offset)
            .ok_or_else(|| be("activation offset overflow"))?;
        copies.push(if publish {
            (buffer.buffer, local_offset, shared.buffer, offset, bytes)
        } else {
            (shared.buffer, offset, buffer.buffer, local_offset, bytes)
        });
        offset = offset
            .checked_add(bytes)
            .ok_or_else(|| be("activation offset overflow"))?;
    }
    Ok(copies)
}

pub(crate) fn record_regions(
    be_: &VulkanBackend,
    cmd: vk::CommandBuffer,
    copies: &[CopyRegion],
    publish: bool,
) {
    unsafe {
        let before = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE | vk::AccessFlags::HOST_WRITE)
            .dst_access_mask(vk::AccessFlags::TRANSFER_READ | vk::AccessFlags::TRANSFER_WRITE);
        be_.shared.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
            vk::PipelineStageFlags::TRANSFER,
            vk::DependencyFlags::empty(),
            &[before],
            &[],
            &[],
        );
        for &(src, src_offset, dst, dst_offset, bytes) in copies {
            be_.shared.device.cmd_copy_buffer(
                cmd,
                src,
                dst,
                &[vk::BufferCopy {
                    src_offset: src_offset as u64,
                    dst_offset: dst_offset as u64,
                    size: bytes as u64,
                }],
            );
        }
        let after = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(if publish {
                vk::AccessFlags::HOST_READ
            } else {
                vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE
            });
        be_.shared.device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            if publish {
                vk::PipelineStageFlags::HOST
            } else {
                vk::PipelineStageFlags::ALL_COMMANDS
            },
            vk::DependencyFlags::empty(),
            &[after],
            &[],
            &[],
        );
    }
}

fn witnessed_parts(
    be_: &VulkanBackend,
    parts: &[(&dyn Buffer, usize, usize)],
    shared: &dyn Buffer,
    publish: bool,
) -> Result<()> {
    let copies = part_regions(parts, shared, publish)?;
    let _phase = infr_core::timeline::device_enabled().then(|| {
        infr_core::timeline::device_phase_scope(if publish {
            "activation_publish_copy"
        } else {
            "activation_consume_copy"
        })
    });
    be_.one_shot(|cmd| record_regions(be_, cmd, &copies, publish))
}

/// Execute imports, an ordinary model forward and exports without independent copy submits.
/// Completion, per-slot generations, poisoning and buffer ownership are unchanged. A partially executed
/// forward is never retried. Unsupported transports keep their existing host-frame fallback.
pub fn execute_activation_batch<T>(
    be_: &VulkanBackend,
    reads: &[ActivationRead<'_>],
    writes: &[ActivationWrite<'_>],
    execute: impl FnOnce() -> Result<T>,
) -> Result<(T, Vec<ActivationTicket>)> {
    if reads.is_empty() && writes.is_empty() {
        return execute().map(|value| (value, Vec::new()));
    }
    struct Leases {
        tickets: Vec<(ActivationTicket, bool)>,
        used: Arc<AtomicBool>,
        complete: bool,
    }
    impl Drop for Leases {
        fn drop(&mut self) {
            if !self.complete {
                for (ticket, publish) in &self.tickets {
                    if self.used.load(Ordering::Acquire) {
                        ticket.0.phase.store(FAILED, Ordering::Release);
                        Ring::quarantine(&ticket.0.ring);
                    } else if *publish {
                        // No edge reached a submit: undo reservation, retaining monotonic sequence.
                        if let Ok(mut book) = ticket.0.ring.book() {
                            book.release(ticket.0.slot, ticket.0.sequence);
                        }
                        ticket.0.phase.store(CONSUMED, Ordering::Release);
                    } else {
                        ticket.0.phase.store(READY, Ordering::Release);
                    }
                }
            }
        }
    }
    let mut leases = Leases {
        tickets: Vec::new(),
        used: Arc::new(AtomicBool::new(false)),
        complete: false,
    };
    let mut prefix = Vec::new();
    let mut suffix = Vec::new();
    for read in reads {
        let lease = &read.ticket.0;
        if !Arc::ptr_eq(&read.receiver.0, &lease.ring) {
            return Err(be("activation batch input belongs to another link"));
        }
        let bytes = validate_parts(
            be_,
            &read.receiver.0.consumer,
            &read.parts,
            read.receiver.0.capacity,
        )?;
        if bytes != lease.bytes {
            return Err(be("activation batch input size mismatch"));
        }
        let book = read.receiver.0.book()?;
        book.validate(lease.slot, lease.sequence)?;
        lease
            .phase
            .compare_exchange(READY, READING, Ordering::AcqRel, Ordering::Acquire)
            .map_err(|_| be("activation batch input already claimed"))?;
        leases.tickets.push((read.ticket.clone(), false));
        prefix.extend(part_regions(
            &read.parts,
            read.receiver.0.slots[lease.slot].consumer.as_ref(),
            false,
        )?);
    }
    let mut outputs = Vec::with_capacity(writes.len());
    for write in writes {
        let ring = &write.sender.0;
        let bytes = validate_parts(be_, &ring.producer, &write.parts, ring.capacity)?;
        let slot = ring.book()?.reserve(write.sequence)?;
        let ticket = ActivationTicket(Arc::new(Lease {
            ring: Arc::clone(ring),
            slot,
            bytes,
            sequence: write.sequence,
            phase: AtomicU8::new(WRITING),
        }));
        leases.tickets.push((ticket.clone(), true));
        suffix.extend(part_regions(
            &write.parts,
            ring.slots[slot].producer.as_ref(),
            true,
        )?);
        outputs.push(ticket);
    }
    let record = |copies: &[CopyRegion], publish| -> Result<Option<crate::recorder::RecordedCmd>> {
        if copies.is_empty() {
            return Ok(None);
        }
        let recorder = be_.recorder_persistent()?;
        recorder.activation_edge(copies, publish);
        Ok(Some(recorder.finish_record()?))
    };
    let input = record(&prefix, false)?;
    let output = record(&suffix, true)?;
    let value = crate::execution_edges::run_observed(
        &be_.shared,
        input.as_ref().map(|cmd| cmd.edge_command()),
        output.as_ref().map(|cmd| cmd.edge_command()),
        Arc::clone(&leases.used),
        execute,
    )?;
    for read in reads {
        let lease = &read.ticket.0;
        let mut book = read.receiver.0.book()?;
        book.consume(lease.slot, lease.sequence)?;
        lease.phase.store(CONSUMED, Ordering::Release);
    }
    for ticket in &outputs {
        ticket.0.phase.store(READY, Ordering::Release);
    }
    leases.complete = true;
    Ok((value, outputs))
}

impl ActivationSender {
    /// Actual host backing, rounded once for the entire ring; imports allocate no new VRAM.
    /// Charge this once in the process/stage plan, not once per endpoint or ticket.
    pub fn host_bytes(&self) -> usize {
        self.0.host_bytes
    }
    pub fn publish(
        &self,
        be_: &VulkanBackend,
        src: &dyn Buffer,
        bytes: usize,
        sequence: u64,
    ) -> Result<ActivationTicket> {
        self.publish_parts(be_, &[(src, 0, bytes)], sequence)
    }

    /// Pack several disjoint activation planes into one slot with one completion witness.
    pub fn publish_parts(
        &self,
        be_: &VulkanBackend,
        parts: &[(&dyn Buffer, usize, usize)],
        sequence: u64,
    ) -> Result<ActivationTicket> {
        let _trace = infr_core::timeline::span("activation_publish");
        let bytes = validate_parts(be_, &self.0.producer, parts, self.0.capacity)?;
        let slot = self.0.book()?.reserve(sequence)?;
        let ticket = ActivationTicket(Arc::new(Lease {
            ring: self.0.clone(),
            slot,
            bytes,
            sequence,
            phase: AtomicU8::new(WRITING),
        }));
        if let Err(error) = witnessed_parts(be_, parts, self.0.slots[slot].producer.as_ref(), true)
        {
            ticket.0.phase.store(FAILED, Ordering::Release);
            Ring::quarantine(&self.0);
            return Err(error);
        }
        ticket.0.phase.store(READY, Ordering::Release);
        Ok(ticket)
    }
}
impl ActivationReceiver {
    pub fn consume(
        &self,
        be_: &VulkanBackend,
        ticket: &ActivationTicket,
        dst: &dyn Buffer,
    ) -> Result<()> {
        self.consume_parts(be_, ticket, &[(dst, 0, ticket.len_bytes())])
    }

    pub fn consume_parts(
        &self,
        be_: &VulkanBackend,
        ticket: &ActivationTicket,
        parts: &[(&dyn Buffer, usize, usize)],
    ) -> Result<()> {
        let _trace = infr_core::timeline::span("activation_consume");
        let lease = &ticket.0;
        if !Arc::ptr_eq(&self.0, &lease.ring) {
            return Err(be("ticket belongs to another activation link"));
        }
        let bytes = validate_parts(be_, &self.0.consumer, parts, self.0.capacity)?;
        if bytes != lease.bytes {
            return Err(be("activation planes do not cover the ticket payload"));
        }
        {
            let book = self.0.book()?;
            book.validate(lease.slot, lease.sequence)?;
            lease
                .phase
                .compare_exchange(READY, READING, Ordering::AcqRel, Ordering::Acquire)
                .map_err(|_| be("activation ticket already consumed or in progress"))?;
        }
        if let Err(error) = witnessed_parts(
            be_,
            parts,
            self.0.slots[lease.slot].consumer.as_ref(),
            false,
        ) {
            lease.phase.store(FAILED, Ordering::Release);
            Ring::quarantine(&self.0);
            return Err(error);
        }
        self.0.book()?.consume(lease.slot, lease.sequence)?;
        lease.phase.store(CONSUMED, Ordering::Release);
        Ok(())
    }
}
impl ActivationTicket {
    pub fn same_lease(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
    pub fn sequence(&self) -> u64 {
        self.0.sequence
    }
    pub fn len_bytes(&self) -> usize {
        self.0.bytes
    }
}
impl Drop for Lease {
    fn drop(&mut self) {
        if matches!(
            self.phase.load(Ordering::Acquire),
            WRITING | READING | FAILED
        ) {
            Ring::quarantine(&self.ring);
            return;
        }
        // Unconsumed READY tickets may be cancelled: publish already witnessed GPU completion.
        if let Ok(mut book) = self.ring.book.lock() {
            book.release(self.slot, self.sequence);
        } else {
            Ring::quarantine(&self.ring);
        }
    }
}

#[cfg(test)]
#[path = "activation_link_tests.rs"]
mod tests;
