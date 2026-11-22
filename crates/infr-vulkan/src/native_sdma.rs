//! Optional GPU-generated Windows SDMA transport. CUDA/ROCm runtimes are not required.
//! Each Vulkan command owns a private, leased IB; weak registrations never keep buffers alive.
//! CPU fallback selection happens before submission; started forwards are never replayed on error.
use crate::{be, Buffer, Result, VulkanBackend};
use ash::vk;
use infr_core::backend::Backend;
use std::{
    collections::HashMap,
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock, Weak,
    },
    time::{Duration, Instant},
};

const MAX_JOBS: usize = 512 * 3;
// Admission reserves at most TopK16 * 3 banks per pool; one layer names at
// most three pools. Invalid/larger unions are rejected before directory writes.
pub(crate) const EXCLUSIVE_MAX_JOBS: usize = 16 * 3 * 3;
const MAX_ENTRIES: usize = crate::recorder::RESIDENT_MAX_LAYERS;
// The segment window and the stream's compute window may retain independent
// recordings. Also cover the current encoder and its prepared continuation.
const EXCLUSIVE_BANKS: usize = 2 * crate::recorder::MAX_COMPUTE_INFLIGHT + 2;
const GUARD_WORDS: usize = 2048;
const PAYLOAD: usize = 6 + GUARD_WORDS;
const ENTRY_WORDS: usize = (PAYLOAD + MAX_JOBS * 7 + 8 + 7) & !7;
const ROOT_START: usize = 64;
#[cfg(test)]
const ROOT_BYTES: usize = (ROOT_START + ENTRY_WORDS * MAX_ENTRIES) * 4;
const CONTROL_STRIDE: usize = 256;
const DONE_OFFSET: usize = 128;
pub(crate) const COPY_LIMIT: usize = 0x3ffffc;

pub(crate) fn source_certificate(words: &[u32]) -> bool {
    if !words.len().is_multiple_of(4) {
        return false;
    }
    let mut mapped = false;
    for row in words.chunks_exact(4) {
        if row[0] == 0 && row[1] == 0 {
            continue;
        }
        if row[2] == 0 || row[2] as usize > COPY_LIMIT || (row[0] | row[2]) & 3 != 0 {
            return false;
        }
        mapped = true;
    }
    mapped
}

pub(crate) fn span_certificate(directory: &[u32], spans: &[u32]) -> bool {
    if !directory.len().is_multiple_of(4) || !spans.len().is_multiple_of(4) {
        return false;
    }
    directory.chunks_exact(4).all(|row| match row[1] {
        0 => true,
        1 => spans
            .get(row[0] as usize * 4..row[0] as usize * 4 + 4)
            .is_some_and(|s| {
                s[3] == 0 && s[2] != 0 && s[2] as usize <= COPY_LIMIT && (s[0] | s[2]) & 3 == 0
            }),
        _ => false,
    })
}

pub(crate) struct State {
    pub(crate) clock_enabled: bool,
    device: OnceLock<Option<Arc<driver::Device>>>,
    registered: AtomicBool,
    commands: Mutex<HashMap<vk::CommandBuffer, Weak<Recording>>>,
    pending: Mutex<Vec<Weak<Recording>>>,
}
impl State {
    pub(crate) fn new(clock_enabled: bool) -> Self {
        Self {
            clock_enabled,
            device: OnceLock::new(),
            registered: AtomicBool::new(false),
            commands: Mutex::new(HashMap::new()),
            pending: Mutex::new(Vec::new()),
        }
    }
    fn device(&self, backend: &VulkanBackend) -> Option<Arc<driver::Device>> {
        if !self.clock_enabled || !backend.cfg().kernels.vulkan.gpu_sdma {
            return None;
        }
        self.device
            .get_or_init(|| match driver::Device::open(backend) {
                Ok(device) => Some(Arc::new(device)),
                Err(reason) => {
                    tracing::debug!(%reason, "Native SDMA unavailable; retaining CU transport");
                    None
                }
            })
            .clone()
            .filter(|device| !device.disabled.load(Ordering::Acquire))
    }
    pub(crate) fn register(&self, cmd: vk::CommandBuffer, recording: &Arc<Recording>) {
        self.commands
            .lock()
            .unwrap()
            .insert(cmd, Arc::downgrade(recording));
        self.registered.store(true, Ordering::Release);
    }
    /// A Vulkan handle can be recycled while another owner still retains the old IB lease.
    /// Its next recording must not inherit that registration, even if it has no native copies.
    pub(crate) fn unregister(&self, cmd: vk::CommandBuffer) {
        if self.registered.load(Ordering::Acquire) {
            self.commands.lock().unwrap().remove(&cmd);
        }
    }
    /// Called under the same main-queue lease as vkQueueSubmit, once per submission.
    pub(crate) fn start(&self, submits: &[vk::SubmitInfo<'_>]) -> std::result::Result<(), String> {
        if !self.registered.load(Ordering::Acquire) {
            return Ok(());
        }
        let recordings: Vec<_> = {
            let mut commands = self.commands.lock().unwrap();
            commands.retain(|_, recording| recording.strong_count() != 0);
            submits
                .iter()
                .flat_map(|submit| {
                    let buffers = if submit.command_buffer_count == 0 {
                        &[][..]
                    } else {
                        unsafe {
                            std::slice::from_raw_parts(
                                submit.p_command_buffers,
                                submit.command_buffer_count as usize,
                            )
                        }
                    };
                    buffers
                        .iter()
                        .filter_map(|cmd| commands.get(cmd).and_then(Weak::upgrade))
                        .collect::<Vec<_>>()
                })
                .collect()
        };
        // A packed chain shares its mutable IB image across invocations. Retain
        // the pre-recorded CU branch rather than allowing native operand prefetch
        // to race a later invocation's producer. Decide before any GPU work starts.
        let mut multiplicity = HashMap::new();
        for recording in &recordings {
            *multiplicity
                .entry(Arc::as_ptr(recording) as usize)
                .or_insert(0usize) += 1;
        }
        for recording in &recordings {
            if recording.active.load(Ordering::Acquire)
                && recording.pool.device.progress() < recording.ticket.load(Ordering::Acquire)
            {
                return Err("SDMA image is still in flight; drain before selecting CU".into());
            }
        }
        for recording in recordings {
            if multiplicity[&(Arc::as_ptr(&recording) as usize)] > 1 {
                if recording.required.load(Ordering::Acquire) {
                    return Err(
                        "exclusive return cannot replay a mutable native image concurrently".into(),
                    );
                }
                recording.bank().write(0, 0);
                continue;
            }
            if !recording.active.load(Ordering::Acquire) {
                self.pending
                    .lock()
                    .unwrap()
                    .push(Arc::downgrade(&recording));
            }
            recording.start()?;
        }
        Ok(())
    }
    /// Only after ALL Vulkan work drains. Individual fences must not cancel future replays.
    pub(crate) fn complete(&self) -> std::result::Result<(), String> {
        let pending = std::mem::take(&mut *self.pending.lock().unwrap());
        let mut first = None;
        for recording in pending.into_iter().filter_map(|r| r.upgrade()) {
            if let Err(error) = recording.complete() {
                first.get_or_insert(error);
            }
        }
        first.map_or(Ok(()), Err)
    }
    pub(crate) fn disable(&self) {
        if let Some(Some(device)) = self.device.get() {
            device.disabled.store(true, Ordering::Release);
        }
    }
    pub(crate) fn requires_native(&self, submits: &[vk::SubmitInfo<'_>]) -> bool {
        let commands = self.commands.lock().unwrap();
        submits.iter().any(|s| {
            if s.command_buffer_count == 0 {
                return false;
            }
            unsafe {
                std::slice::from_raw_parts(s.p_command_buffers, s.command_buffer_count as usize)
            }
            .iter()
            .filter_map(|c| commands.get(c).and_then(Weak::upgrade))
            .any(|r| r.required.load(Ordering::Acquire))
        })
    }
    pub(crate) fn select_fallback(&self, submits: &[vk::SubmitInfo<'_>]) {
        let commands = self.commands.lock().unwrap();
        for submit in submits {
            if submit.command_buffer_count == 0 {
                continue;
            }
            for cmd in unsafe {
                std::slice::from_raw_parts(
                    submit.p_command_buffers,
                    submit.command_buffer_count as usize,
                )
            } {
                if let Some(recording) = commands.get(cmd).and_then(Weak::upgrade) {
                    recording.bank().write(0, 0);
                }
            }
        }
    }
}

struct Bank {
    buffer: Arc<dyn Buffer>,
    address: u64,
    pointer: usize,
}
impl Bank {
    fn read(&self, byte: usize) -> u32 {
        unsafe {
            (self.pointer as *const u8)
                .add(byte)
                .cast::<u32>()
                .read_volatile()
        }
    }
    fn write(&self, byte: usize, value: u32) {
        unsafe {
            (self.pointer as *mut u8)
                .add(byte)
                .cast::<u32>()
                .write_volatile(value)
        };
    }
    fn flag(&self) -> u64 {
        self.address
    }
}
pub(crate) struct Pool {
    device: Arc<driver::Device>,
    free: Mutex<Vec<Arc<Bank>>>,
    profile_join: bool,
    root_bytes: usize,
    control_base: usize,
    max_entries: usize,
}
impl Pool {
    pub(crate) fn timeout_ticks(&self) -> u64 {
        self.device.clock
    }
    pub(crate) fn new(backend: &VulkanBackend) -> Option<Arc<Self>> {
        let device = backend.shared.native_sdma.device(backend)?;
        let result = (|| -> Result<Arc<Self>> {
            let mut free = Vec::new();
            let exclusive = backend.cfg().paging.ram_vram_exclusive;
            let max_entries = if exclusive {
                MAX_ENTRIES * 2 + 1 // One CPU ACK return may precede the remaining full chain.
            } else {
                MAX_ENTRIES
            };
            let entry_words = if exclusive {
                (PAYLOAD + MAX_JOBS * 11 + 8 + 7) & !7
            } else {
                ENTRY_WORDS
            };
            let root_bytes = (ROOT_START + entry_words * max_entries) * 4;
            let control_base = root_bytes + 256;
            let bank_bytes = control_base + max_entries * CONTROL_STRIDE;
            // Exclusive recovery must stay native while both existing bounded windows and
            // their encoders own private IBs. Default Decode retains its two-bank budget.
            // Allocate before ownership, never in a hot recorder or over an in-flight bank.
            let banks = if exclusive {
                EXCLUSIVE_BANKS
            } else if backend.cfg().paging.prefill_hit_first
                && backend.cfg().paging.prefill_gpu_copy_mode
                    == infr_core::config::PrefillCopyMode::Auto
            {
                crate::recorder::MAX_COMPUTE_INFLIGHT + 1
            } else {
                2
            };
            for _ in 0..banks {
                let buffer: Arc<dyn Buffer> = match backend
                    .alloc_unified_mapped_metadata(bank_bytes)
                {
                    Ok(buffer) => Arc::from(buffer),
                    Err(unified_error) => {
                        // A mixed arena may place the entire frozen Runtime corridor in
                        // private VRAM. IBs are bounded control storage, like mapped
                        // predicates: use the existing budget-checked ReBAR allocator,
                        // never a second Expert arena or an overcommit override.
                        let (buffer, _) = backend.alloc_mapped_arena_bda(bank_bytes).map_err(|error| {
                            be(format!("SDMA IB allocation: unified={unified_error}; bounded ReBAR={error}"))
                        })?;
                        tracing::info!(bytes = bank_bytes, %unified_error,
                            "Native SDMA control bank uses budget-checked ReBAR storage");
                        Arc::from(buffer)
                    }
                };
                if !crate::pager::coherent_metadata_mapping(buffer.as_ref())? {
                    return Err(be("SDMA IB requires coherent mapped storage"));
                }
                let vk = buffer
                    .as_any()
                    .downcast_ref::<crate::VkBuffer>()
                    .ok_or_else(|| be("SDMA IB backend"))?;
                let pointer = vk.mapped_ptr().ok_or_else(|| be("SDMA IB mapping"))? as usize;
                let address = buffer.device_addr().ok_or_else(|| be("SDMA IB BDA"))?;
                unsafe {
                    std::ptr::write_bytes(pointer as *mut u8, 0, bank_bytes);
                }
                free.push(Arc::new(Bank {
                    buffer,
                    address,
                    pointer,
                }));
            }
            Ok(Arc::new(Self {
                device,
                root_bytes,
                control_base,
                max_entries,
                free: Mutex::new(free),
                profile_join: std::env::var("MOE4ALL_SDMA_JOIN_PROFILE").as_deref() == Ok("1"),
            }))
        })();
        match result {
            Ok(pool) => {
                // The functional probe uses the same imported sources, dynamic packets,
                // replay protocol and queue hooks as model work. Never a GPU-name gate.
                let mut qualified = pool.device.qualified.lock().unwrap();
                if !*qualified {
                    if let Err(error) = probe(backend, &pool) {
                        #[cfg(test)]
                        eprintln!("Native SDMA admission probe failed: {error}");
                        pool.device.disabled.store(true, Ordering::Release);
                        tracing::warn!(%error, "Native SDMA copy validation declined; retaining CU transport");
                        return None;
                    }
                    *qualified = true;
                    tracing::info!("[infr] Native SDMA validated: GPU-generated copies overlap full hit FFN; CU fallback retained");
                }
                drop(qualified);
                Some(pool)
            }
            Err(error) => {
                tracing::debug!(%error, "Native SDMA metadata unavailable; retaining CU transport");
                None
            }
        }
    }
    pub(crate) fn checkout(self: &Arc<Self>) -> Option<Arc<Recording>> {
        if self.device.disabled.load(Ordering::Acquire) {
            if self.max_entries > MAX_ENTRIES {
                tracing::error!("Exclusive Native SDMA checkout declined: device disabled");
            }
            return None;
        }
        let bank = self.free.lock().unwrap().pop();
        let Some(bank) = bank else {
            if self.max_entries > MAX_ENTRIES {
                tracing::error!(
                    "Exclusive Native SDMA checkout declined: all private banks leased"
                );
            }
            return None;
        };
        bank.write(0, 1);
        bank.write(4, 0);
        bank.write(8, u32::from(self.profile_join));
        Some(Arc::new(Recording {
            pool: Arc::clone(self),
            bank: Some(bank),
            entries: Mutex::new(Vec::with_capacity(self.max_entries)),
            words: Mutex::new(ROOT_START),
            ticket: AtomicU64::new(0),
            active: AtomicBool::new(false),
            required: AtomicBool::new(false),
        }))
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Entry {
    root: u64,
    control: u64,
    flag: u64,
    footer: usize,
    control_offset: usize,
    root_offset: usize,
    capacity: usize,
    payload_words: usize,
    timeout: u32,
}
pub(crate) struct Recording {
    pool: Arc<Pool>,
    bank: Option<Arc<Bank>>,
    entries: Mutex<Vec<Entry>>,
    words: Mutex<usize>,
    ticket: AtomicU64,
    active: AtomicBool,
    required: AtomicBool,
}
impl Recording {
    pub(crate) fn has_entries(&self) -> bool {
        !self.entries.lock().unwrap().is_empty()
    }
    pub(crate) fn check_error(&self) -> std::result::Result<(), String> {
        let flags = self.bank().read(4);
        if flags != 0 {
            let controls: Vec<_> = self
                .entries
                .lock()
                .unwrap()
                .iter()
                .map(|entry| {
                    let offset = entry.control_offset;
                    (
                        self.bank().read(offset),
                        self.bank().read(offset + DONE_OFFSET),
                        self.bank().read(offset + 8),
                        self.bank().read(offset + 12),
                        self.bank().read(offset + 16),
                    )
                })
                .collect();
            Err(format!("native SDMA GPU validation/wait failed: flags={flags:#x}, progress={}, ticket={}, controls={controls:?}",
                self.pool.device.progress(), self.ticket.load(Ordering::Acquire)))
        } else {
            Ok(())
        }
    }
    fn bank(&self) -> &Bank {
        self.bank.as_ref().unwrap()
    }
    pub(crate) fn flag(&self) -> u64 {
        self.bank().flag()
    }
    pub(crate) fn add(&self, capacity: usize) -> Option<Entry> {
        self.add_inner(capacity, 7)
    }
    pub(crate) fn add_progress(&self, capacity: usize) -> Option<Entry> {
        self.add_with_extra(capacity, 7, 512 / 4 * 4)
    }
    pub(crate) fn add_returns(&self, capacity: usize) -> Option<Entry> {
        self.required.store(true, Ordering::Release);
        self.add_inner(capacity, 11)
    }
    fn add_inner(&self, capacity: usize, packet_words: usize) -> Option<Entry> {
        self.add_with_extra(capacity, packet_words, 0)
    }
    fn add_with_extra(
        &self,
        capacity: usize,
        packet_words: usize,
        extra_words: usize,
    ) -> Option<Entry> {
        let mut entries = self.entries.lock().unwrap();
        if entries.len() >= self.pool.max_entries || capacity == 0 || capacity > MAX_JOBS {
            if self.pool.max_entries > MAX_ENTRIES {
                tracing::error!(
                    entries = entries.len(),
                    limit = self.pool.max_entries,
                    capacity,
                    "Exclusive Native SDMA entry admission declined"
                );
            }
            return None;
        }
        let mut words = self.words.lock().unwrap();
        let start = *words;
        let payload_words = capacity * packet_words + extra_words;
        let footer = start + PAYLOAD + payload_words;
        let end = (footer + 8 + 7) & !7;
        if end * 4 > self.pool.root_bytes {
            if self.pool.max_entries > MAX_ENTRIES {
                tracing::error!(
                    end_bytes = end * 4,
                    root_bytes = self.pool.root_bytes,
                    "Exclusive Native SDMA packet storage exhausted"
                );
            }
            return None;
        }
        let control_offset = self.pool.control_base + entries.len() * CONTROL_STRIDE;
        let control = self.bank().address + control_offset as u64;
        let entry = Entry {
            root: self.bank().address + (start * 4) as u64,
            control,
            flag: self.flag(),
            footer,
            control_offset,
            root_offset: start,
            capacity,
            payload_words,
            timeout: self.pool.device.clock.min(u32::MAX as u64) as u32,
        };
        let write = |index, value| self.bank().write(index * 4, value);
        // This private lease has no GPU readers yet. NOP payload words are not
        // commands: initialize headers and alignment padding, not every skipped
        // DWORD through slow host-visible VRAM stores on every preparation.
        unsafe {
            std::ptr::write_bytes(
                (self.bank().pointer as *mut u8).add(control_offset),
                0,
                CONTROL_STRIDE,
            );
        }
        for i in footer + 8..end {
            write(i, 0);
        }
        for (i, value) in [
            8 | (3 << 28) | (1 << 31),
            control as u32,
            (control >> 32) as u32,
            1,
            u32::MAX,
            10 | (0xfff << 16),
        ]
        .iter()
        .enumerate()
        {
            write(start + i, *value);
        }
        write(start + 6, ((GUARD_WORDS - 1) as u32) << 16);
        entry.nop_payload(self.bank());
        // Clear ready BEFORE publishing done. A later replay may immediately reuse this IB.
        for (i, value) in [
            5,
            control as u32,
            (control >> 32) as u32,
            0,
            5,
            (control + DONE_OFFSET as u64) as u32,
            ((control + DONE_OFFSET as u64) >> 32) as u32,
            1,
        ]
        .iter()
        .enumerate()
        {
            write(footer + i, *value);
        }
        *words = end;
        entries.push(entry);
        Some(entry)
    }
    fn start(&self) -> std::result::Result<(), String> {
        if self.pool.device.disabled.load(Ordering::Acquire) {
            if self.required.load(Ordering::Acquire) {
                return Err("exclusive return requires active native SDMA".into());
            }
            self.bank().write(0, 0);
            return Ok(());
        }
        self.bank().write(0, 1);
        self.active.store(true, Ordering::Release);
        let result = self.pool.device.submit(
            self.bank().address + (ROOT_START * 4) as u64,
            ((*self.words.lock().unwrap() - ROOT_START) * 4) as u32,
        );
        self.ticket.store(
            self.pool.device.last_submit.load(Ordering::Acquire),
            Ordering::Release,
        );
        tracing::debug!(
            entries = self.entries.lock().unwrap().len(),
            ticket = self.ticket.load(Ordering::Acquire),
            "Native SDMA model command prearmed"
        );
        result.map(|_| ())
    }
    fn complete(&self) -> std::result::Result<(), String> {
        if !self.active.load(Ordering::Acquire) {
            return Ok(());
        }
        let target = self.ticket.load(Ordering::Acquire);
        let deadline = Instant::now() + Duration::from_secs(5);
        let mut cancelled = false;
        while self.pool.device.progress() < target {
            // No Vulkan producer for this recording remains active. Release unvisited or
            // cancelled branches as NOPs, never replay a previous token's copy operands.
            for entry in self.entries.lock().unwrap().iter() {
                let generation = self.bank().read(entry.control_offset + 8);
                if self.bank().read(entry.control_offset) == 0
                    && (generation == 0
                        || self.bank().read(entry.control_offset + DONE_OFFSET) == 1)
                {
                    entry.nop_payload(self.bank());
                    let next = generation.wrapping_add(1);
                    self.bank().write(entry.control_offset + DONE_OFFSET, 0);
                    self.bank().write(entry.control_offset + 8, next);
                    std::sync::atomic::fence(Ordering::SeqCst);
                    self.bank().write(entry.control_offset, 1);
                    cancelled = true;
                }
            }
            if Instant::now() > deadline {
                self.pool.device.disabled.store(true, Ordering::Release);
                let entries = self.entries.lock().unwrap();
                return Err(format!(
                    "native SDMA retirement timed out: progress={} target={} controls={:?}",
                    self.pool.device.progress(),
                    target,
                    entries
                        .iter()
                        .map(|e| (
                            self.bank().read(e.control_offset),
                            self.bank().read(e.control_offset + DONE_OFFSET),
                            self.bank().read(e.control_offset + 8)
                        ))
                        .collect::<Vec<_>>()
                ));
            }
            std::thread::yield_now();
        }
        if cancelled {
            // Progress can race the final speculative NOP release. No queued reader remains;
            // remove an unconsumed ready pulse before this bank's next replay/lease.
            for entry in self.entries.lock().unwrap().iter() {
                self.bank().write(entry.control_offset, 0);
                self.bank().write(entry.control_offset + DONE_OFFSET, 1);
            }
        }
        self.active.store(false, Ordering::Release);
        self.check_error()?;
        if self.pool.profile_join {
            // Called only after the Vulkan work and native root drain. Read coherent control
            // words already owned by this lease; never add a hot-path readback or extra submit.
            for (index, entry) in self.entries.lock().unwrap().iter().enumerate() {
                let c = entry.control_offset;
                if entry.capacity != MAX_JOBS
                    || self.bank().read(c + 38 * 4) != self.bank().read(c + 8)
                {
                    continue;
                }
                let ticks = |word: usize| {
                    u64::from(self.bank().read(c + word * 4))
                        | (u64::from(self.bank().read(c + (word + 1) * 4)) << 32)
                };
                let (release, join, done) = (ticks(40), ticks(34), ticks(36));
                if release != 0 && join >= release && done >= join {
                    let us = 1e6 / self.pool.device.clock as f64;
                    tracing::info!(
                        entry = index,
                        jobs = self.bank().read(c + 16),
                        hit_window_us = (join - release) as f64 * us,
                        exposed_wait_us = (done - join) as f64 * us,
                        "Native SDMA Prefill join diagnostic"
                    );
                }
            }
        }
        Ok(())
    }
}
impl Entry {
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_progress(
        &self,
        r: &crate::Recorder<'_>,
        jobs: &dyn Buffer,
        work: &dyn Buffer,
        directory: &dyn Buffer,
        spans: &dyn Buffer,
        state: &dyn Buffer,
        bases: [u32; 3],
        experts: usize,
        waves: usize,
    ) {
        self.prepare_expert_progress(
            r,
            jobs,
            work,
            Some((directory, spans)),
            state,
            bases,
            experts,
            waves,
            4,
        );
    }
    /// Common complete-expert producer. A high notify bit selects one prerecorded
    /// Decode checkpoint; ordinary positive groups retain the Prefill protocol.
    #[allow(clippy::too_many_arguments)]
    pub(crate) fn prepare_expert_progress(
        &self,
        r: &crate::Recorder<'_>,
        jobs: &dyn Buffer,
        work: &dyn Buffer,
        source_spans: Option<(&dyn Buffer, &dyn Buffer)>,
        state: &dyn Buffer,
        bases: [u32; 3],
        experts: usize,
        waves: usize,
        notify: u32,
    ) {
        let kernel = r.kernel(
            "native_sdma_progress",
            crate::gemm::native_sdma_progress_spv(),
            0,
            112,
        );
        let pair = |lo: usize, hi: usize| lo as u64 | ((hi as u64) << 32);
        let pc = [
            self.root,
            self.control,
            jobs.device_addr().unwrap(),
            work.device_addr().unwrap(),
            source_spans.and_then(|s| s.0.device_addr()).unwrap_or(0),
            source_spans.and_then(|s| s.1.device_addr()).unwrap_or(0),
            self.flag,
            state.device_addr().unwrap(),
            pair(self.capacity, PAYLOAD),
            pair(self.payload_words, self.timeout as usize),
            pair(bases[0] as usize, bases[1] as usize),
            pair(bases[2] as usize, experts),
            pair(notify as usize, 32),
            pair(64, waves),
        ];
        r.dispatch(kernel, &[], 0, bytemuck::cast_slice(&pc), 1);
    }
    fn nop_payload(&self, bank: &Bank) {
        let mut at = self.root_offset + PAYLOAD;
        let mut remaining = self.payload_words;
        while remaining != 0 {
            let count = remaining.min(16384);
            bank.write(at * 4, ((count - 1) as u32) << 16);
            at += count;
            remaining -= count;
        }
    }
    pub(crate) fn prepare(
        &self,
        r: &crate::Recorder<'_>,
        jobs: &dyn Buffer,
        job_offset: usize,
        count: u64,
        directory: Option<&dyn Buffer>,
        spans: Option<&dyn Buffer>,
        kind: u32,
        predicate: u64,
    ) {
        let kernel = r.kernel(
            if kind == 1 {
                "native_sdma_jobs64"
            } else {
                "native_sdma_jobs"
            },
            crate::gemm::native_sdma_jobs_spv(kind == 1),
            0,
            80,
        );
        let pc = [
            self.root,
            self.control,
            jobs.device_addr().unwrap() + job_offset as u64,
            count,
            directory.and_then(Buffer::device_addr).unwrap_or(0),
            spans.and_then(Buffer::device_addr).unwrap_or(0),
            self.flag,
            predicate,
            self.capacity as u64 | ((PAYLOAD as u64) << 32),
            kind as u64 | ((self.timeout as u64) << 32),
        ];
        r.dispatch(kernel, &[], 0, bytemuck::cast_slice(&pc), 1);
    }
    pub(crate) fn control(&self) -> u64 {
        self.control
    }
    pub(crate) fn flag(&self) -> u64 {
        self.flag
    }
    pub(crate) fn timeout(&self, recording: &Recording) -> u64 {
        recording.pool.device.clock
    }
    pub(crate) fn wait(&self, r: &crate::Recorder<'_>, recording: &Recording) {
        let kernel = r.kernel(
            "native_sdma_wait",
            crate::gemm::native_sdma_wait_spv(),
            0,
            24,
        );
        r.dispatch(
            kernel,
            &[],
            0,
            bytemuck::cast_slice(&[self.control, self.flag, self.timeout(recording)]),
            1,
        );
        r.global_barrier();
    }
}
impl Drop for Recording {
    fn drop(&mut self) {
        if let Err(error) = self.complete() {
            // Closing the native context retires its DMA readers before the IB is reclaimed.
            self.pool.device.abort();
            tracing::error!(%error,"Native SDMA recording failed while retiring");
        }
        if let Some(bank) = self.bank.take() {
            self.pool.free.lock().unwrap().push(bank);
        }
    }
}

fn probe(backend: &VulkanBackend, pool: &Arc<Pool>) -> Result<()> {
    use infr_core::backend::BufferUsage;
    let host = crate::AlignedHostBuffer::new(65536)?;
    let mut pattern = vec![0u8; 65536];
    for (i, v) in pattern.iter_mut().enumerate() {
        *v = (i.wrapping_mul(37) ^ 0x5a) as u8;
    }
    unsafe {
        host.copy_from_slice(0, &pattern);
    }
    let imported = backend
        .try_import_host_shard(
            backend
                .shared
                .external_memory_host
                .as_ref()
                .ok_or_else(|| be("SDMA host import"))?,
            host.clone(),
            0,
            host.allocated_len(),
        )?
        .buffer;
    let output = backend.alloc_unified(65536, crate::unified::UnifiedVramClass::LlmRuntime)?;
    let source = imported
        .device_addr()
        .ok_or_else(|| be("SDMA source BDA"))?;
    let target = output.device_addr().ok_or_else(|| be("SDMA target BDA"))?;
    let jobs = backend.alloc(32, BufferUsage::Activations)?;
    backend.upload(
        jobs.as_ref(),
        bytemuck::cast_slice(&[
            source as u32,
            (source >> 32) as u32,
            target as u32,
            (target >> 32) as u32,
            65536u32,
            0,
            0,
            0,
        ]),
    )?;
    let count = backend.alloc(4, BufferUsage::Activations)?;
    backend.upload(count.as_ref(), bytemuck::bytes_of(&1u32))?;
    let recording = pool.checkout().ok_or_else(|| be("SDMA probe bank"))?;
    let entry = recording.add(1).ok_or_else(|| be("SDMA probe entry"))?;
    let r = backend.recorder_persistent()?;
    r.attach_native_recording(recording.clone());
    r.seed_barrier();
    entry.prepare(
        &r,
        jobs.as_ref(),
        0,
        count.device_addr().unwrap(),
        None,
        None,
        0,
        0,
    );
    r.global_barrier();
    entry.wait(&r, &recording);
    r.publish_host_reads();
    let command = r.finish_record()?;
    for n in [1, 1, 1, 1] {
        if let Err(error) = command.replay_n(n) {
            return Err(be(format!("SDMA replay probe n={n}: {error}; progress={} ticket={} ready={} done={} generation={} error={}",
                pool.device.progress(),recording.ticket.load(Ordering::Acquire),recording.bank().read(entry.control_offset),
                recording.bank().read(entry.control_offset+DONE_OFFSET),recording.bank().read(entry.control_offset+8),recording.bank().read(4))));
        }
    }
    let mut read = vec![0u8; 65536];
    backend.download(output.as_ref(), &mut read)?;
    if read != pattern {
        return Err(be("SDMA copy self-test mismatch"));
    }
    // A completely unvisited command exercises conditional cancellation and stale-operand NOPs.
    let skipped = pool
        .checkout()
        .ok_or_else(|| be("SDMA cancellation probe bank"))?;
    skipped.add(1).unwrap();
    let r = backend.recorder_persistent()?;
    r.attach_native_recording(skipped);
    r.global_barrier();
    r.finish_record()?.replay()?;
    Ok(())
}

#[path = "native_sdma_driver.rs"]
mod driver;

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn source_limits_and_unmapped_fallback() {
        assert!(!source_certificate(&[0, 0, 65536, 0]));
        assert!(source_certificate(&[0x1000, 1, 65536, 0, 0, 0, 65536, 0]));
        assert!(!source_certificate(&[
            0x1000,
            1,
            (COPY_LIMIT + 4) as u32,
            0
        ]));
        assert!(!source_certificate(&[0x1001, 1, 65536, 0]));
        assert!(span_certificate(&[0, 1, 16, 0], &[0x1000, 1, 16, 0]));
        assert!(!span_certificate(
            &[0, 2, 32, 0],
            &[0x1000, 1, 16, 0, 0x2000, 1, 16, 16]
        ));
    }

    #[test]
    #[ignore = "requires an explicitly selected idle Windows AMD GPU and the optional native component"]
    fn transport_replay_skip_and_dynamic_operands() {
        use infr_core::backend::{Backend, BufferUsage};
        let mut cfg = infr_core::config::Config::default();
        cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select idle GPU"));
        cfg.paging.prefill_hit_first = true;
        let backend = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
        const MIB: usize = 1024 * 1024;
        let layout = crate::unified::ExpertArenaLayout::build(
            &[(MIB, 96, 8)],
            32 * MIB,
            8 * MIB,
            0,
            0,
            32 * MIB,
        )
        .unwrap();
        let arena = crate::unified::UnifiedVramPool::new_for_experts(&backend, layout).unwrap();
        *backend.unified_pool.lock().unwrap() = Some(Arc::clone(&arena));
        let ordinary = backend
            .alloc_unified(65536, crate::unified::UnifiedVramClass::LlmRuntime)
            .unwrap();
        assert!(
            !crate::pager::coherent_metadata_mapping(ordinary.as_ref()).unwrap(),
            "exercise the mixed arena used by model runtime workspaces"
        );
        let pool =
            Pool::new(&backend).expect("native admission must succeed on the selected test device");
        let leases: Vec<_> = (0..crate::recorder::MAX_COMPUTE_INFLIGHT + 1)
            .map(|_| {
                pool.checkout()
                    .expect("pending segments plus current encoder")
            })
            .collect();
        assert!(
            pool.checkout().is_none(),
            "the metadata budget stays bounded"
        );
        drop(leases);
        assert!(pool.free.lock().unwrap().iter().all(|bank| {
            crate::pager::coherent_metadata_mapping(bank.buffer.as_ref()).unwrap()
        }));
        // These features now share one allocator. Their distinct payload sizes must
        // preserve both the next packet and the footer, even when reserved together.
        {
            let mixed = pool.checkout().unwrap();
            let ordinary = mixed.add(3).unwrap();
            let returns = mixed.add_returns(5).unwrap();
            let progress = mixed.add_progress(7).unwrap();
            let entries = [ordinary, returns, progress];
            for (entry, words) in entries.iter().zip([3 * 7, 5 * 11, 7 * 7 + 512]) {
                assert_eq!(entry.payload_words, words);
                assert_eq!(entry.footer, entry.root_offset + PAYLOAD + words);
            }
            for pair in entries.windows(2) {
                assert!(pair[1].root_offset >= pair[0].footer + 8);
                assert_ne!(pair[0].control_offset, pair[1].control_offset);
            }
            println!("NATIVE_MIXED_LAYOUT ordinary=21 returns=55 progress=561 disjoint=true");
        }
        let host = crate::AlignedHostBuffer::new(65536).unwrap();
        let imported = backend
            .try_import_host_shard(
                backend.shared.external_memory_host.as_ref().unwrap(),
                host.clone(),
                0,
                host.allocated_len(),
            )
            .unwrap()
            .buffer;
        let out = backend
            .alloc_unified(65536, crate::unified::UnifiedVramClass::LlmRuntime)
            .unwrap();
        // Exercise production Prefill metadata in the model's mixed arena, rather than using
        // generic Activations that happen to carry a BDA only in a synthetic all-mapped pool.
        let jobs = crate::pager::PrefillGpu::metadata(&backend, 32, true).unwrap();
        let count = crate::pager::PrefillGpu::metadata(&backend, 4, true).unwrap();
        assert!(crate::pager::coherent_metadata_mapping(jobs.as_ref()).unwrap());
        assert!(jobs.device_addr().is_some() && count.device_addr().is_some());
        let directory = backend.alloc(16, BufferUsage::Activations).unwrap();
        let spans = backend.alloc(16, BufferUsage::Activations).unwrap();
        backend
            .upload(
                directory.as_ref(),
                bytemuck::cast_slice(&[0u32, 1, 32768, 0]),
            )
            .unwrap();
        let predicate = backend.alloc_mapped_predicate(4).unwrap();
        let recording = pool.checkout().unwrap();
        // Old operands inside NOP payloads must never become executable on reuse.
        unsafe {
            std::ptr::write_bytes(
                (recording.bank().pointer as *mut u8).add(ROOT_START * 4),
                0xa5,
                ROOT_BYTES - ROOT_START * 4,
            );
        }
        let skip = recording.add(1).unwrap();
        let copy = recording.add(1).unwrap();
        let r = backend.recorder_persistent().unwrap();
        r.attach_native_recording(recording.clone());
        r.seed_barrier();
        r.begin_immutable_conditional_at(predicate.as_ref(), 0);
        assert!(r.native_prepare_unconditional(|p| skip.prepare(
            &r,
            jobs.as_ref(),
            0,
            count.device_addr().unwrap(),
            None,
            None,
            0,
            p
        )));
        r.end_conditional();
        r.global_barrier();
        skip.wait(&r, &recording);
        copy.prepare(
            &r,
            jobs.as_ref(),
            0,
            count.device_addr().unwrap(),
            Some(directory.as_ref()),
            Some(spans.as_ref()),
            1,
            0,
        );
        r.global_barrier();
        copy.wait(&r, &recording);
        r.publish_host_reads();
        let command = r.finish_record().unwrap();
        for iteration in 0..8u32 {
            let pattern: Vec<u8> = (0..65536usize)
                .map(|i| {
                    (i as u8)
                        .wrapping_mul(37)
                        .wrapping_add(iteration as u8 * 13)
                })
                .collect();
            unsafe {
                host.copy_from_slice(0, &pattern);
            }
            let offset = (iteration as usize % 2) * 32768;
            let src = imported.device_addr().unwrap() + offset as u64;
            let dst = out.device_addr().unwrap() + offset as u64;
            backend
                .upload(
                    spans.as_ref(),
                    bytemuck::cast_slice(&[src as u32, (src >> 32) as u32, 32768, 0]),
                )
                .unwrap();
            backend
                .upload(
                    jobs.as_ref(),
                    bytemuck::cast_slice(&[
                        src as u32,
                        (src >> 32) as u32,
                        dst as u32,
                        (dst >> 32) as u32,
                        32768,
                        0,
                        0,
                        0,
                    ]),
                )
                .unwrap();
            backend
                .upload(count.as_ref(), bytemuck::bytes_of(&1u32))
                .unwrap();
            backend
                .upload(predicate.as_ref(), bytemuck::bytes_of(&(iteration % 2)))
                .unwrap();
            let zero = backend.recorder().unwrap();
            zero.zero(out.as_ref(), 65536 / 4);
            zero.finish().unwrap();
            for _ in 0..3 {
                command.replay().unwrap();
            }
            if pool.profile_join {
                let c = copy.control_offset;
                let tick = |word: usize| {
                    u64::from(recording.bank().read(c + word * 4))
                        | (u64::from(recording.bank().read(c + (word + 1) * 4)) << 32)
                };
                // Retiring an already completed copy can advance the native cancellation
                // generation before its final SDK progress fence becomes visible. The GPU
                // timestamps still belong to the last real producer, not that host-side NOP.
                let measured_generation = recording.bank().read(c + 38 * 4);
                assert!(
                    measured_generation > 0 && measured_generation <= recording.bank().read(c + 8)
                );
                assert!(tick(40) > 0 && tick(34) >= tick(40) && tick(36) >= tick(34));
            }
            let mut actual = vec![0u8; 65536];
            backend.download(out.as_ref(), &mut actual).unwrap();
            let mut expected = vec![0u8; 65536];
            expected[offset..offset + 32768].copy_from_slice(&pattern[offset..offset + 32768]);
            assert_eq!(actual, expected, "dynamic root iteration {iteration}");
        }
        backend
            .upload(count.as_ref(), bytemuck::bytes_of(&0u32))
            .unwrap();
        for _ in 0..3 {
            command.replay().unwrap();
        }
        recording.check_error().unwrap();
        let submitted = pool.device.last_submit.load(Ordering::Acquire);
        command.replay_n(3).unwrap();
        assert_eq!(
            recording.bank().read(0),
            0,
            "a packed chain must select its CU branch"
        );
        assert_eq!(
            pool.device.last_submit.load(Ordering::Acquire),
            submitted,
            "a packed chain must not prearm the same IB multiple times"
        );
        // A real native reader is waiting for its producer. A second submit
        // cannot take this IB lease, even when it contains only one invocation.
        recording.start().unwrap();
        let pending_ticket = recording.ticket.load(Ordering::Acquire);
        assert!(pool.device.progress() < pending_ticket);
        let commands = [command.edge_command()];
        let submits = [vk::SubmitInfo::default().command_buffers(&commands)];
        assert!(backend.shared.native_sdma.start(&submits).is_err());
        assert_eq!(
            pool.device.last_submit.load(Ordering::Acquire),
            pending_ticket
        );
        recording.complete().unwrap();
        command.replay().unwrap();

        // A retained IB must not attach itself to a new, ordinary recording of the same
        // recycled Vulkan handle. Previously the weak map could still upgrade this lease.
        let retained = pool.checkout().unwrap();
        let entry = retained.add(1).unwrap();
        let r = backend.recorder().unwrap();
        r.attach_native_recording(retained.clone());
        let original_handle = backend
            .shared
            .native_sdma
            .commands
            .lock()
            .unwrap()
            .iter()
            .find(|(_, lease)| lease.ptr_eq(&Arc::downgrade(&retained)))
            .map(|(cmd, _)| *cmd)
            .unwrap();
        r.seed_barrier();
        entry.prepare(
            &r,
            jobs.as_ref(),
            0,
            count.device_addr().unwrap(),
            None,
            None,
            0,
            0,
        );
        r.global_barrier();
        entry.wait(&r, &retained);
        r.finish_nowait().unwrap().wait().unwrap();
        let before = pool.device.last_submit.load(Ordering::Acquire);
        assert_eq!(
            backend.shared.recorder_cmds.lock().unwrap().last().copied(),
            Some(original_handle),
            "the completed handle is the next recycler entry"
        );
        let ordinary = backend.recorder().unwrap();
        ordinary.zero(out.as_ref(), 65536 / 4);
        ordinary.finish().unwrap();
        assert_eq!(
            pool.device.last_submit.load(Ordering::Acquire),
            before,
            "ordinary commands must not prearm an older native IB"
        );
        retained.complete().unwrap();
    }
}
