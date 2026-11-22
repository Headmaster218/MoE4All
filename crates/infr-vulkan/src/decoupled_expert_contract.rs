//! Unit-only H/Shared and whole-expert-copy task graph. No owner/runtime changes.
//! Keep parallel GU/activation and Down; never repeat GU or centralize the FFN.
use super::*;
#[cfg(target_os = "windows")]
#[path = "sdma_expert_decode_contract.rs"]
mod sdma_expert_decode_contract;

#[cfg(target_os = "windows")]
#[path = "sdma_paired_decode_contract.rs"]
mod sdma_paired_decode_contract;

#[cfg(target_os = "windows")]
#[path = "sdma_decode_wave_contract.rs"]
mod sdma_decode_wave_contract;

#[cfg(target_os = "windows")]
#[path = "sdma_swap_decode_contract.rs"]
mod sdma_swap_decode_contract;

#[path = "dual_queue_cost_contract.rs"]
mod queue_cost;

#[path = "event_start_contract.rs"]
mod event_start;

#[path = "vertex_copy_contract.rs"]
mod vertex_copy;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    OldUg,
    FusedUg,
    Joined,
    Serial,
    Event,
    Event2,
    Auxiliary,
    AuxiliaryHit,
    Khr,
}
impl Mode {
    fn name(self) -> &'static str {
        match self {
            Self::OldUg => "old_ug",
            Self::FusedUg => "fused_ug",
            Self::Joined => "joined_h",
            Self::Serial => "serial_h",
            Self::Event => "event_h",
            Self::Event2 => "event2_h",
            Self::Auxiliary => "auxiliary_h",
            Self::AuxiliaryHit => "auxiliary_hit",
            Self::Khr => "khr_h",
        }
    }
}

struct Event {
    shared: Arc<VulkanShared>,
    event: vk::Event,
    sync2: bool,
}
impl Event {
    fn new(be: &VulkanBackend, sync2: bool) -> Self {
        if sync2 {
            assert!(be
                .shared
                .indirect_copy
                .as_ref()
                .is_some_and(|x| x.synchronization2));
        }
        let flags = if sync2 {
            vk::EventCreateFlags::DEVICE_ONLY
        } else {
            vk::EventCreateFlags::empty()
        };
        let event = unsafe {
            be.shared
                .device
                .create_event(&vk::EventCreateInfo::default().flags(flags), None)
        }
        .unwrap();
        Self {
            shared: be.shared.clone(),
            event,
            sync2,
        }
    }
    fn reset(&self, r: &Recorder<'_>) {
        unsafe {
            if self.sync2 {
                r.be.shared.device.cmd_reset_event2(
                    r.cmd,
                    self.event,
                    vk::PipelineStageFlags2::ALL_COMMANDS,
                );
            } else {
                r.be.shared.device.cmd_reset_event(
                    r.cmd,
                    self.event,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                );
            }
        }
    }
    fn dependency(b: &dyn Buffer) -> vk::BufferMemoryBarrier2<'static> {
        let b = Recorder::vkb_exact(b);
        vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(b.buffer)
            .offset(b.offset)
            .size(b.range)
    }
    fn signal(&self, r: &Recorder<'_>, b: &dyn Buffer) {
        unsafe {
            if self.sync2 {
                r.be.shared.device.cmd_set_event2(
                    r.cmd,
                    self.event,
                    &vk::DependencyInfo::default().buffer_memory_barriers(&[Self::dependency(b)]),
                );
            } else {
                r.be.shared.device.cmd_set_event(
                    r.cmd,
                    self.event,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                );
            }
        }
    }
    fn wait(&self, r: &Recorder<'_>, b: &dyn Buffer) {
        let b = Self::dependency(b);
        unsafe {
            if self.sync2 {
                r.be.shared.device.cmd_wait_events2(
                    r.cmd,
                    &[self.event],
                    &[vk::DependencyInfo::default().buffer_memory_barriers(&[b])],
                );
            } else {
                let b = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(b.buffer)
                    .offset(b.offset)
                    .size(b.size);
                r.be.shared.device.cmd_wait_events(
                    r.cmd,
                    &[self.event],
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    &[],
                    &[b],
                    &[],
                );
            }
        }
    }
}
impl Drop for Event {
    fn drop(&mut self) {
        unsafe { self.shared.device.destroy_event(self.event, None) };
    }
}

// Event reset/signal operations are not COMPUTE_SHADER dispatches. A normal
// compute/transfer barrier cannot order a replay's reset before its next set.
// Both boundaries must include ALL_COMMANDS, and both precede this frame's copy.
fn event_reset_boundary(r: &Recorder<'_>) {
    let memory = vk::MemoryBarrier::default()
        .src_access_mask(
            vk::AccessFlags::HOST_WRITE
                | vk::AccessFlags::SHADER_WRITE
                | vk::AccessFlags::TRANSFER_WRITE,
        )
        .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE);
    unsafe {
        r.be.shared.device.cmd_pipeline_barrier(
            r.cmd,
            vk::PipelineStageFlags::ALL_COMMANDS | vk::PipelineStageFlags::HOST,
            vk::PipelineStageFlags::ALL_COMMANDS,
            vk::DependencyFlags::empty(),
            &[memory],
            &[],
            &[],
        );
    }
}

// Explicit dependencies replace conservative recorder barriers only inside this
// proved-disjoint graph. Drop always restores normal tracking and joins H/copy.
struct IndependentScope<'r, 'b>(&'r Recorder<'b>);
impl Drop for IndependentScope<'_, '_> {
    fn drop(&mut self) {
        self.0.suppress_sync(false);
        self.0.global_barrier();
    }
}

fn region(b: &dyn Buffer) -> std::ops::Range<u64> {
    let start = b.device_addr().expect("BDA fixture");
    start..start.checked_add(b.len_bytes() as u64).unwrap()
}
fn overlap(a: &std::ops::Range<u64>, b: &std::ops::Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}

/// Immutable prepared jobs, addresses and masks are leased by every recording.
/// Each stage uses another imported source frame; all schedules share these jobs.
struct Payloads {
    jobs: Vec<Box<dyn Buffer>>,
    words: Vec<Vec<u32>>,
    commands: Vec<Box<dyn Buffer>>,
    max_copies: usize,
}
impl Payloads {
    fn new(f: &FullLayer<'_>, count: usize) -> Self {
        Self {
            jobs: (0..count).map(|_| raw(f.f.be, JOBS * 32)).collect(),
            words: vec![vec![]; count],
            commands: (0..count)
                .map(|_| raw(f.f.be, f.f.rows * U * 3 * 24))
                .collect(),
            max_copies: f.f.rows * U * 3,
        }
    }
    fn update(&mut self, f: &mut FullLayer<'_>, miss: usize, frame: usize) {
        f.setup(miss, frame);
        let source = fetch(f.f.be, f.f.jobs.as_ref());
        let base: &[u32] = bytemuck::cast_slice(&source[..JOBS * 32]);
        for (stage, (b, words)) in self.jobs.iter().zip(&mut self.words).enumerate() {
            *words = base.to_vec();
            for job in 0..miss * f.f.cohorts * 3 {
                let w = &mut words[job * 8..job * 8 + 8];
                let block = w[5] as usize;
                let role = block / f.f.experts;
                let expert = block % f.f.experts;
                let src = f.f.source
                    + (((frame + stage) % f.f.frames) * f.f.frame
                        + f.f.role_offsets[role]
                        + expert * f.f.strides[role]) as u64;
                w[0] = src as u32;
                w[1] = (src >> 32) as u32;
            }
            f.f.be
                .upload(b.as_ref(), bytemuck::cast_slice(words))
                .unwrap();
            // A GPU-ready fixed-capacity list: missing experts once, benign
            // disjoint 16B copies for inactive records. No CPU miss-count submit.
            let dummy = f.f.dummy.device_addr().unwrap();
            let mut commands = Vec::with_capacity(self.max_copies * 3);
            for j in 0..self.max_copies {
                if j < miss * f.f.cohorts * 3 {
                    let w = &words[j * 8..j * 8 + 8];
                    commands.extend([
                        w[0] as u64 | ((w[1] as u64) << 32),
                        w[2] as u64 | ((w[3] as u64) << 32),
                        w[4] as u64,
                    ]);
                } else {
                    commands.extend([dummy, dummy + 16 + (j * 16) as u64, 16]);
                }
            }
            f.f.be
                .upload(
                    self.commands[stage].as_ref(),
                    bytemuck::cast_slice(&commands),
                )
                .unwrap();
        }
        self.prove(f);
    }
    fn prove(&self, f: &FullLayer<'_>) {
        let a = &f.f;
        let mut protected: Vec<_> = [
            &a.x,
            &a.ids,
            &a.lut,
            &a.gate,
            &a.up,
            &a.act,
            &a.down,
            &a.out,
            &a.journal,
            &a.jobs,
            &f.scales,
            &f.gate,
            &f.partial,
            &f.reference,
            &f.counters,
        ]
        .iter()
        .map(|b| region(b.as_ref()))
        .collect();
        protected.extend(
            f.shared
                .iter()
                .chain(&self.jobs)
                .chain(&self.commands)
                .map(|b| region(b.as_ref())),
        );
        for role in 0..3 {
            for expert in (0..a.experts).filter(|e| e % U < U - a.miss) {
                let start =
                    a.weights[role].device_addr().unwrap() + (expert * a.strides[role]) as u64;
                protected.push(start..start + a.strides[role] as u64);
            }
        }
        let imported = a.source..a.source + (a.frames * a.frame) as u64;
        for words in &self.words {
            let mut dests = Vec::new();
            for job in 0..a.miss * a.cohorts * 3 {
                let w = &words[job * 8..job * 8 + 8];
                let block = w[5] as usize;
                assert!(block < 3 * a.experts);
                let role = block / a.experts;
                let expert = block % a.experts;
                assert!(expert % U >= U - a.miss);
                let src = w[0] as u64 | ((w[1] as u64) << 32);
                let dst = w[2] as u64 | ((w[3] as u64) << 32);
                let bytes = w[4] as u64;
                assert_eq!(bytes, a.strides[role] as u64);
                assert_eq!(
                    dst,
                    a.weights[role].device_addr().unwrap() + (expert * a.strides[role]) as u64
                );
                assert_eq!((src | dst | bytes) & 15, 0);
                assert!(src >= imported.start && src + bytes <= imported.end);
                let target = dst..dst + bytes;
                assert!(
                    protected.iter().chain(&dests).all(|p| !overlap(&target, p)),
                    "copy aliases H/scratch/metadata"
                );
                assert!(!overlap(&target, &imported));
                dests.push(target);
            }
        }
        let ids = fetch(a.be, a.ids.as_ref());
        let ids: &[u32] = bytemuck::cast_slice(&ids[..a.rows * (U + 2) * 4]);
        for row in 0..a.rows {
            let h = ids[a.rows * U + row];
            let m = ids[a.rows * (U + 1) + row];
            assert_eq!(h & m, 0);
            assert_eq!(h | m, 511);
            for slot in 0..U {
                let e = ids[row * U + slot] as usize;
                assert_eq!(h & (1 << slot) != 0, e % U < U - a.miss);
            }
        }
    }
    fn record(&self, f: &FullLayer<'_>, r: &Recorder<'_>, stage: usize, groups: u32) {
        let k = r.kernel(
            "gpu_resident_copy_payload1024",
            crate::gemm::gpu_resident_copy_payload_spv(true),
            2,
            4,
        );
        r.dispatch(
            k,
            &[
                Recorder::vkb(f.f.journal.as_ref()),
                Recorder::vkb(self.jobs[stage].as_ref()),
            ],
            0,
            bytemuck::bytes_of(&0u32),
            groups,
        );
    }
    fn record_khr(&self, f: &FullLayer<'_>, r: &Recorder<'_>, stage: usize) {
        let loader = f.f.be.shared.indirect_copy.as_ref().unwrap();
        assert!(loader.synchronization2);
        let copy = crate::indirect_copy::COPY_INDIRECT_STAGE_KHR | vk::PipelineStageFlags2::COPY;
        let ready = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::HOST)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE | vk::AccessFlags2::HOST_WRITE)
            .dst_stage_mask(copy)
            .dst_access_mask(vk::AccessFlags2::MEMORY_READ);
        unsafe {
            r.be.shared.device.cmd_pipeline_barrier2(
                r.cmd,
                &vk::DependencyInfo::default().memory_barriers(&[ready]),
            );
            loader.record(
                r.cmd,
                self.commands[stage].device_addr().unwrap(),
                self.max_copies as u32,
                24,
                (self.max_copies * 24) as u64,
            );
        }
    }
    fn join_khr(r: &Recorder<'_>) {
        let done = vk::MemoryBarrier2::default()
            .src_stage_mask(
                crate::indirect_copy::COPY_INDIRECT_STAGE_KHR
                    | vk::PipelineStageFlags2::COPY
                    | vk::PipelineStageFlags2::COMPUTE_SHADER,
            )
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE | vk::AccessFlags2::SHADER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
        unsafe {
            r.be.shared.device.cmd_pipeline_barrier2(
                r.cmd,
                &vk::DependencyInfo::default().memory_barriers(&[done]),
            );
        }
    }
}

/// Separate diagnostic only. Device clock is coherent across WGs/queues;
/// subgroup clocks must NOT be compared between tasks. Formal SPVs have no probes.
struct Trace {
    gu: ComputeKernel,
    down: ComputeKernel,
    copy: ComputeKernel,
    buffers: Vec<Box<dyn Buffer>>,
    cap: usize,
}
fn trace_kernel(be: &VulkanBackend, name: &str, bindings: usize, push: u32) -> ComputeKernel {
    let root = std::path::PathBuf::from(std::env::var_os("MOE4ALL_DECOUPLED_PROBE_DIR").unwrap());
    let bytes = std::fs::read(root.join(format!("trace-{name}.spv"))).unwrap();
    let words: Vec<_> = bytes
        .chunks_exact(4)
        .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
        .collect();
    let key = Box::leak(format!("decoupled_trace_{name}").into_boxed_str());
    be.kernel_sg(key, &words, bindings, push, 32)
}
impl Trace {
    fn supported(be: &VulkanBackend) -> bool {
        if std::env::var("MOE4ALL_TEST_SHADER_CLOCK").as_deref() != Ok("1") {
            return false;
        }
        let mut features = vk::PhysicalDeviceShaderClockFeaturesKHR::default();
        let mut out = vk::PhysicalDeviceFeatures2::default().push_next(&mut features);
        unsafe {
            be.shared
                .instance
                .get_physical_device_features2(be.shared.physical_device, &mut out)
        };
        features.shader_device_clock != vk::FALSE
    }
    fn new(f: &FullLayer<'_>, p: &Plan) -> Self {
        let a = &f.f;
        let cap = a.rows * P * a.ne.max(a.ff);
        Self {
            gu: trace_kernel(a.be, &p.head.name, if p.head.grid { 6 } else { 5 }, 64),
            down: trace_kernel(a.be, &p.down.name, 7, 56),
            copy: trace_kernel(a.be, "copy1024", 3, 4),
            buffers: (0..3).map(|_| raw(a.be, cap * 2 * 8)).collect(),
            cap,
        }
    }
    fn reset(&self, be: &VulkanBackend) {
        for b in &self.buffers {
            be.upload(b.as_ref(), &vec![0u8; self.cap * 2 * 8]).unwrap();
        }
    }
    fn gu(&self, f: &FullLayer<'_>, p: &Plan, r: &Recorder<'_>) {
        let a = &f.f;
        let mut bs = vec![];
        if p.head.grid {
            bs.push(Recorder::vkb(match a.dt[0] {
                DType::Iq2S => a.be.iq2s_grid.as_ref().unwrap().as_ref(),
                _ => a.be.iq3s_grid.as_ref().unwrap().as_ref(),
            }));
        }
        bs.extend([
            Recorder::vkb(a.x.as_ref()),
            Recorder::vkb(a.ids.as_ref()),
            Recorder::vkb(a.lut.as_ref()),
            Recorder::vkb(a.act.as_ref()),
            Recorder::vkb(self.buffers[0].as_ref()),
        ]);
        let per = p.head.local / 64 * p.head.param;
        r.dispatch(
            self.gu,
            &bs,
            2,
            bytemuck::cast_slice(&f.push(1)),
            (a.rows * P * a.ff.div_ceil(per as usize)) as u32,
        );
    }
    fn down(&self, f: &FullLayer<'_>, p: &Plan, r: &Recorder<'_>) {
        let a = &f.f;
        let addr = f.shared[2].device_addr().unwrap();
        let push = [
            a.ff as u32,
            a.ne as u32,
            P as u32,
            (2 * U) as u32,
            1,
            a.rows as u32,
            0,
            0,
            0,
            511,
            1,
            addr as u32,
            (addr >> 32) as u32,
            U as u32,
        ];
        r.dispatch(
            self.down,
            &[
                Recorder::vkb(a.lut.as_ref()),
                Recorder::vkb(a.act.as_ref()),
                Recorder::vkb(a.ids.as_ref()),
                Recorder::vkb(a.lut.as_ref()),
                Recorder::vkb(f.scales.as_ref()),
                Recorder::vkb(a.down.as_ref()),
                Recorder::vkb(self.buffers[2].as_ref()),
            ],
            2,
            bytemuck::cast_slice(&push),
            (a.rows * P * a.ne.div_ceil(p.down.nr as usize)) as u32,
        );
    }
    fn copy(&self, f: &FullLayer<'_>, payload: &Payloads, r: &Recorder<'_>, groups: u32) {
        r.dispatch(
            self.copy,
            &[
                Recorder::vkb(f.f.journal.as_ref()),
                Recorder::vkb(payload.jobs[0].as_ref()),
                Recorder::vkb(self.buffers[1].as_ref()),
            ],
            1,
            bytemuck::bytes_of(&0u32),
            groups,
        );
    }
    fn report(&self, f: &FullLayer<'_>, p: &Plan, mode: Mode) {
        let data: Vec<_> = self
            .buffers
            .iter()
            .map(|b| fetch(f.f.be, b.as_ref()))
            .collect();
        for d in &data {
            assert!(d[d.len() - G..].iter().all(|&v| v == 0xa5));
        }
        let ids = fetch(f.f.be, f.f.ids.as_ref());
        let ids: &[u32] = bytemuck::cast_slice(&ids[..f.f.rows * (U + 2) * 4]);
        let collect = |slot: usize, tiles: usize| -> Vec<(u64, u64)> {
            let n = if slot == 1 {
                p.groups as usize
            } else {
                f.f.rows * P * tiles
            };
            let words: &[u64] = bytemuck::cast_slice(&data[slot][..self.cap * 2 * 8]);
            (0..n)
                .filter(|&i| {
                    slot == 1 || {
                        let assignment = i / tiles;
                        let row = assignment / P;
                        let expert = assignment % P;
                        expert == U || ids[f.f.rows * U + row] & (1 << expert) != 0
                    }
                })
                .map(|i| {
                    let at = i * 2;
                    let (a, b) = (words[at], words[at + 1]);
                    assert!(a != 0 && b >= a);
                    (a, b)
                })
                .collect()
        };
        let gu = collect(
            0,
            f.f.ff.div_ceil((p.head.local / 64 * p.head.param) as usize),
        );
        let cp = collect(1, 1);
        let down = collect(2, f.f.ne.div_ceil(p.down.nr as usize));
        let union = |mut xs: Vec<(u64, u64)>| -> Vec<(u64, u64)> {
            xs.sort_unstable();
            let mut out: Vec<(u64, u64)> = vec![];
            for (a, b) in xs {
                if let Some(last) = out.last_mut() {
                    if a <= last.1 {
                        last.1 = last.1.max(b);
                        continue;
                    }
                }
                out.push((a, b));
            }
            out
        };
        let cu = union(cp.clone());
        let du = union(down.clone());
        let guu = union(gu.clone());
        let intersect = |a: &[(u64, u64)], b: &[(u64, u64)]| -> u64 {
            a.iter()
                .map(|&(l, r)| {
                    b.iter()
                        .map(|&(x, y)| r.min(y).saturating_sub(l.max(x)))
                        .sum::<u64>()
                })
                .sum()
        };
        let cstart = cp.iter().map(|v| v.0).min().unwrap();
        let cend = cp.iter().map(|v| v.1).max().unwrap();
        let dstart = down.iter().map(|v| v.0).min().unwrap();
        let dend = down.iter().map(|v| v.1).max().unwrap();
        let gstart = gu.iter().map(|v| v.0).min().unwrap();
        let gend = gu.iter().map(|v| v.1).max().unwrap();
        let first = gu
            .iter()
            .chain(&cp)
            .chain(&down)
            .map(|v| v.0)
            .min()
            .unwrap();
        println!("DECOUPLED_OVERLAP fmt={} rows={} miss={} mode={} clock=device unit=ticks gu_start={} gu_end={} copy_start={} copy_end={} down_start={} down_end={} down_started_before_copy_end={} down_finished_before_copy_end={} down_copy_intersection={} gu_copy_intersection={} copy_union={}",f.f.name,f.f.rows,f.f.miss,mode.name(),gstart-first,gend-first,cstart-first,cend-first,dstart-first,dend-first,dstart<cend,dend<cend,intersect(&du,&cu),intersect(&guu,&cu),cu.iter().map(|(a,b)|b-a).sum::<u64>());
    }
}

struct TaskGraph {
    mode: Mode,
    count: usize,
    one: Option<RecordedCmd>,
    // Drop commands before events, pools and buffers. Runs drain both queues.
    pre: Vec<RecordedCmd>,
    primary: Vec<RecordedCmd>,
    tail: Vec<RecordedCmd>,
    secondary_owner: Vec<RecordedCmd>,
    secondary: Vec<AuxRecord>,
    _events: Vec<Event>,
}
impl TaskGraph {
    fn new(
        f: &FullLayer<'_>,
        p: &Plan,
        payload: &Payloads,
        s: &Sync,
        mode: Mode,
        trace: Option<&Trace>,
    ) -> Self {
        assert_eq!(p.head.kind, HType::GuAct);
        let count = payload.jobs.len();
        assert!(trace.is_none() || count == 1);
        let gu = |r: &Recorder<'_>| {
            if let Some(t) = trace {
                t.gu(f, p, r);
            } else {
                p.head.gu_activation(f, r, 1);
            }
        };
        let down = |r: &Recorder<'_>| {
            if let Some(t) = trace {
                t.down(f, p, r);
            } else {
                p.down.record(f, r, 1);
            }
        };
        let full = |r: &Recorder<'_>| {
            gu(r);
            down(r);
        };
        let cp = |r: &Recorder<'_>, stage: usize| {
            if let Some(t) = trace {
                t.copy(f, payload, r, p.groups);
            } else {
                payload.record(f, r, stage, p.groups);
            }
        };
        let events: Vec<_> = if matches!(mode, Mode::Event | Mode::Event2) && f.f.miss != 0 {
            (0..count)
                .map(|_| Event::new(f.f.be, mode == Mode::Event2))
                .collect()
        } else {
            vec![]
        };
        let auxiliary = matches!(mode, Mode::Auxiliary | Mode::AuxiliaryHit);
        let one = if !auxiliary || f.f.miss == 0 {
            Some(record(f.f.be, |r| {
                s.begin(r);
                if !events.is_empty() {
                    event_reset_boundary(r);
                    for e in &events {
                        e.reset(r);
                    }
                    event_reset_boundary(r);
                }
                for stage in 0..count {
                    if f.f.miss == 0 {
                        // Same pre-existing efficient complete-hit math for ALL schedules.
                        p.head.record(f, r, &p.down);
                        f.sum(r, 1);
                    } else if matches!(mode, Mode::Event | Mode::Event2) {
                        let before = r.dispatches();
                        let event = events.get(stage).expect("per-stage dependency event");
                        gu(r);
                        event.signal(r, f.f.act.as_ref());
                        assert!(!r.suppress.get());
                        r.suppress_sync(true);
                        let scope = IndependentScope(r);
                        cp(r, stage);
                        event.wait(r, f.f.act.as_ref());
                        down(r);
                        assert_eq!(
                            r.dispatches() - before,
                            3,
                            "one GU/activation, one copy, one H Down"
                        );
                        drop(scope); // Only common H+copy join. M follows this boundary.
                        p.tail.record(f, r, &p.down);
                    } else if mode == Mode::Khr {
                        r.seed_barrier(); // Inputs from preceding layer before either task.
                        r.suppress_sync(true);
                        let scope = IndependentScope(r);
                        payload.record_khr(f, r, stage);
                        gu(r);
                        // COPY/COPY_INDIRECT are intentionally outside this scope.
                        let activation = Event::dependency(f.f.act.as_ref());
                        unsafe {
                            r.be.shared.device.cmd_pipeline_barrier2(
                                r.cmd,
                                &vk::DependencyInfo::default()
                                    .buffer_memory_barriers(&[activation]),
                            );
                        }
                        down(r);
                        Payloads::join_khr(r);
                        drop(scope);
                        p.tail.record(f, r, &p.down);
                    } else {
                        if mode == Mode::Serial {
                            cp(r, stage);
                            r.global_barrier();
                            full(r);
                            p.tail.record(f, r, &p.down);
                        } else {
                            let scope = r.independent_dispatch_scope();
                            cp(r, stage);
                            if mode == Mode::OldUg {
                                f.gu(r, 1);
                            } else if mode == Mode::FusedUg {
                                gu(r);
                            } else {
                                full(r);
                            }
                            drop(scope);
                            r.global_barrier();
                            if mode == Mode::OldUg {
                                p.tail(f, r);
                            } else if mode == Mode::FusedUg {
                                // Matched GU+SiLU optimization without moving H Down
                                // before the join: isolates schedule from GU fusion.
                                if let Some(gu) = &p.tail.gu {
                                    gu.gu_activation(f, r, 2);
                                } else {
                                    f.gu(r, 2);
                                    f.act(r, 2);
                                }
                                p.down.record(f, r, 0);
                                f.sum(r, 1);
                            } else {
                                p.tail.record(f, r, &p.down);
                            }
                        }
                    }
                    r.global_barrier(); // Next layer cannot overwrite current M weights early.
                }
                r.publish_host_reads();
                s.end(r);
            }))
        } else {
            None
        };
        let mut graph = Self {
            mode,
            count,
            one,
            pre: vec![],
            primary: vec![],
            tail: vec![],
            secondary_owner: vec![],
            secondary: vec![],
            _events: events,
        };
        if auxiliary && f.f.miss != 0 {
            for stage in 0..count {
                graph.pre.push(record(f.f.be, |r| {
                    if stage == 0 {
                        s.begin(r);
                    }
                    r.seed_barrier();
                }));
                graph.primary.push(record(f.f.be, |r| {
                    if mode == Mode::AuxiliaryHit {
                        cp(r, stage);
                    } else {
                        full(r);
                    }
                }));
                graph.tail.push(record(f.f.be, |r| {
                    r.seed_barrier();
                    p.tail.record(f, r, &p.down);
                    r.global_barrier();
                    if stage + 1 == count {
                        r.publish_host_reads();
                        s.end(r);
                    }
                }));
                let (owner, copy) = AuxRecord::record(
                    f.f.be,
                    f.f.be.shared.test_aux_compute_family.unwrap(),
                    |r| {
                        if mode == Mode::AuxiliaryHit {
                            full(r);
                        } else {
                            cp(r, stage);
                        }
                    },
                );
                graph.secondary_owner.push(owner);
                graph.secondary.push(copy);
            }
        }
        graph
    }
    fn run(&self, s: &Sync, sequence: &mut u64) -> (f64, f64) {
        let _lock = s.shared.queue_access.lock().unwrap();
        let d = &s.shared.device;
        let _drain = Draining(&s.shared);
        unsafe { d.reset_fences(&[s.fence]) }.unwrap();
        let clock = Instant::now();
        if let Some(one) = &self.one {
            let cmds = [handle(one)];
            unsafe {
                d.queue_submit(
                    s.shared.queue,
                    &[vk::SubmitInfo::default().command_buffers(&cmds)],
                    s.fence,
                )
            }
            .unwrap();
        } else {
            let values: Vec<_> = (1..=self.count).map(|i| *sequence + i as u64).collect();
            *sequence += self.count as u64;
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let ready = [s.ready];
            let done = [s.done];
            let cp: Vec<_> = self.secondary.iter().map(|c| [c.cmd]).collect();
            let mut bridges: Vec<_> = values
                .iter()
                .map(|v| {
                    vk::TimelineSemaphoreSubmitInfo::default()
                        .wait_semaphore_values(std::slice::from_ref(v))
                        .signal_semaphore_values(std::slice::from_ref(v))
                })
                .collect();
            let copies: Vec<_> = bridges
                .iter_mut()
                .zip(&cp)
                .map(|(b, c)| {
                    vk::SubmitInfo::default()
                        .command_buffers(c)
                        .wait_semaphores(&ready)
                        .wait_dst_stage_mask(&stages)
                        .signal_semaphores(&done)
                        .push_next(b)
                })
                .collect();
            let q = unsafe { d.get_device_queue(s.shared.test_aux_compute_family.unwrap(), 0) };
            // Both complete queues are posted before waiting. GPU ready/done edges
            // sequence every layer; no CPU callback/upload/wait between stages.
            unsafe { d.queue_submit(q, &copies, vk::Fence::null()) }.unwrap();
            let pre: Vec<_> = self.pre.iter().map(|c| [handle(c)]).collect();
            let hit: Vec<_> = self.primary.iter().map(|c| [handle(c)]).collect();
            let tail: Vec<_> = self.tail.iter().map(|c| [handle(c)]).collect();
            let mut signals: Vec<_> = values
                .iter()
                .map(|v| {
                    vk::TimelineSemaphoreSubmitInfo::default()
                        .signal_semaphore_values(std::slice::from_ref(v))
                })
                .collect();
            let mut waits: Vec<_> = values
                .iter()
                .map(|v| {
                    vk::TimelineSemaphoreSubmitInfo::default()
                        .wait_semaphore_values(std::slice::from_ref(v))
                })
                .collect();
            let mut main = Vec::new();
            for (stage, (signal, wait)) in signals.iter_mut().zip(&mut waits).enumerate() {
                main.push(
                    vk::SubmitInfo::default()
                        .command_buffers(&pre[stage])
                        .signal_semaphores(&ready)
                        .push_next(signal),
                );
                main.push(vk::SubmitInfo::default().command_buffers(&hit[stage]));
                main.push(
                    vk::SubmitInfo::default()
                        .command_buffers(&tail[stage])
                        .wait_semaphores(&done)
                        .wait_dst_stage_mask(&stages)
                        .push_next(wait),
                );
            }
            unsafe { d.queue_submit(s.shared.queue, &main, s.fence) }.unwrap();
        }
        unsafe { d.wait_for_fences(&[s.fence], true, u64::MAX) }.unwrap();
        (
            s.micros() / self.count as f64,
            clock.elapsed().as_secs_f64() * 1e6 / self.count as f64,
        )
    }
}

fn selected(be: &VulkanBackend, device: &str, fmt: &str, rows: usize) -> Plan {
    let file = std::fs::read_to_string(
        std::env::var_os("MOE4ALL_DECOUPLED_SELECTION").expect("frozen selection TSV"),
    )
    .unwrap();
    let fields: Vec<_> = file
        .lines()
        .map(|s| s.split_whitespace().collect::<Vec<_>>())
        .find(|v| v.len() == 6 && v[0] == device && v[1] == fmt && v[2] == rows.to_string())
        .expect("shape selection");
    let hn = fields[3];
    let dn = fields[4];
    let tn = fields[5];
    let number = |s: &str, prefix: &str| -> u32 {
        s.split('-')
            .find_map(|v| v.strip_prefix(prefix).and_then(|n| n.parse().ok()))
            .unwrap()
    };
    let down = Down {
        k: external(be, dn, 6, 56),
        nr: number(dn, "n"),
        tree: dn.contains("-tree-"),
        name: dn.into(),
    };
    let head = Head {
        kind: HType::GuAct,
        k: external(be, hn, if hn.ends_with("-buffer") { 5 } else { 4 }, 64),
        k2: down.k,
        param: number(hn, "n"),
        local: number(hn, "l"),
        grid: hn.ends_with("-buffer"),
        name: hn.into(),
    };
    let fused = tn.starts_with("misssum-");
    let fused_gu = tn.ends_with("+guact");
    let clean = tn.trim_end_matches("+guact");
    let tail = Tail {
        k: if fused {
            external(be, clean, 6, 24)
        } else {
            down.k
        },
        local: if fused { number(clean, "l") } else { 0 },
        nr: if fused { number(clean, "n") } else { 0 },
        name: tn.into(),
        fused,
        gu: fused_gu.then(|| head.clone()),
    };
    Plan {
        old: true,
        original: false,
        head,
        tail,
        down,
        aux: false,
        groups: 8,
        name: "decoupled-matched-math".into(),
    }
}

#[test]
#[ignore = "explicit locked idle GPU, native FFN task-graph comparison, no models"]
fn decoupled_hit_copy_matrix() {
    let be = backend();
    let device = std::env::var("MOE4ALL_TEST_DEVICE").unwrap();
    println!(
        "DECOUPLED_CLOCK device={device} device_clock={} formal_probes=false",
        Trace::supported(&be)
    );
    let count: usize = std::env::var("MOE4ALL_DECOUPLED_STAGES")
        .unwrap_or("1".into())
        .parse()
        .unwrap();
    assert!([1, 8].contains(&count));
    let mut modes = vec![
        Mode::OldUg,
        Mode::FusedUg,
        Mode::Joined,
        Mode::Serial,
        Mode::Event,
    ];
    if be
        .shared
        .indirect_copy
        .as_ref()
        .is_some_and(|x| x.synchronization2)
    {
        modes.push(Mode::Event2);
    }
    modes.push(Mode::Auxiliary);
    modes.push(Mode::AuxiliaryHit);
    if be
        .shared
        .indirect_copy
        .as_ref()
        .is_some_and(|x| x.synchronization2)
    {
        modes.push(Mode::Khr);
    }
    let mut sequence = 0u64;
    for (name, fmt, ne, ff, dt) in [
        ("35b_q5k", "q5k", 2048, 512, [DType::Q5K; 3]),
        (
            "flash_iq2s",
            "iq2s",
            2560,
            640,
            [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
        ),
        (
            "flash_iq3s",
            "iq3s",
            2560,
            640,
            [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
        ),
    ] {
        let filter = std::env::var("MOE4ALL_DECOUPLED_FORMAT").unwrap_or("all".into());
        if filter != "all" && filter != fmt {
            continue;
        }
        for rows in [1usize, 2, 4] {
            let rf = std::env::var("MOE4ALL_DECOUPLED_ROWS").unwrap_or("all".into());
            if rf != "all" && rf != rows.to_string() {
                continue;
            }
            let mut f = FullLayer::new(&be, name, ne, ff, dt, rows);
            let s = Sync::new(&be);
            let p = selected(&be, &device, fmt, rows);
            println!("DECOUPLED_KERNEL device={device} fmt={fmt} rows={rows} stages={count} gu={} down={} tail={}",p.head.name,p.down.name,p.tail.name);
            f.input(1, 1.);
            for miss in 0..=U {
                if count == 8 && !matches!(miss, 0 | 1 | 4 | 8) {
                    continue;
                }
                let mf = std::env::var("MOE4ALL_DECOUPLED_MISS").unwrap_or("all".into());
                if mf != "all" && mf != miss.to_string() {
                    continue;
                }
                let mut payload = Payloads::new(&f, count);
                payload.update(&mut f, miss, 0);
                let (ref_h, ref_y) = f.reference();
                let graphs: Vec<_> = modes
                    .iter()
                    .map(|&mode| TaskGraph::new(&f, &p, &payload, &s, mode, None))
                    .collect();
                let mut samples = vec![vec![]; modes.len()];
                let mut max_abs = 0f32;
                let mut max_rel = 0f32;
                for round in 0..40 {
                    // One physical source-frame selection per round, SHARED by all arms.
                    payload.update(&mut f, miss, 17 + round);
                    let mut order: Vec<_> = (0..modes.len())
                        .map(|j| (j + round) % modes.len())
                        .collect();
                    if round % 2 == 1 {
                        order.reverse();
                    }
                    for i in order {
                        if round == 0 {
                            f.poison();
                        }
                        let time = graphs[i].run(&s, &mut sequence);
                        if round == 0 {
                            let e = f.check(&ref_y, false, false);
                            max_abs = max_abs.max(e.0);
                            max_rel = max_rel.max(e.1);
                            if !matches!(modes[i], Mode::OldUg | Mode::FusedUg) {
                                f.check(&ref_h, true, true);
                            }
                            f.guards();
                        }
                        if round >= 8 {
                            samples[i].push(time);
                        }
                    }
                }
                for (i, mode) in modes.iter().enumerate() {
                    let gpu = median(samples[i].iter().map(|v| v.0).collect());
                    let paired: Vec<_> = samples[i]
                        .iter()
                        .zip(&samples[0])
                        .map(|(a, b)| a.0 - b.0)
                        .collect();
                    let mut q = paired.clone();
                    q.sort_by(f64::total_cmp);
                    println!("DECOUPLED_RESULT device={device} fmt={fmt} rows={rows} stages={count} miss={miss} mode={} gpu_us={gpu} paired_us={} p10_us={} p90_us={} max_abs={max_abs} max_rel={max_rel} samples={:?}",mode.name(),median(paired),q[3],q[28],samples[i]);
                }
                // Same retained commands, changed input and poison: no stale activation.
                f.input(2, 512.);
                payload.update(&mut f, miss, 3);
                let (_, stress) = f.reference();
                for graph in &graphs {
                    println!(
                        "DECOUPLED_CHECK fmt={fmt} rows={rows} miss={miss} mode={} phase=stress",
                        graph.mode.name()
                    );
                    f.poison();
                    graph.run(&s, &mut sequence);
                    let out = fetch(&be, f.f.out.as_ref());
                    if bytemuck::cast_slice::<u8, f32>(&out[..rows * ne * 4])
                        .iter()
                        .any(|v| !v.is_finite())
                    {
                        for (label, b, width) in [("act", &f.f.act, ff), ("down", &f.f.down, ne)] {
                            let bytes = fetch(&be, b.as_ref());
                            let values: &[f32] =
                                bytemuck::cast_slice(&bytes[..rows * P * width * 4]);
                            for row in 0..rows {
                                println!("DECOUPLED_NONFINITE fmt={fmt} rows={rows} miss={miss} mode={} buffer={label} row={row} counts={:?}",graph.mode.name(),(0..P).map(|slot|values[(row*P+slot)*width..(row*P+slot+1)*width].iter().filter(|v|!v.is_finite()).count()).collect::<Vec<_>>());
                            }
                        }
                    }
                    f.check(&stress, false, false);
                    f.guards();
                }
                f.input(1, 1.);
                payload.update(&mut f, miss, 1);
                f.readonly_guards();
                if count == 1 && matches!(miss, 1 | 4 | 8) && rows != 2 && Trace::supported(&be) {
                    let trace = Trace::new(&f, &p);
                    let (_, expected) = f.reference();
                    for mode in modes.iter().copied().filter(|m| {
                        matches!(
                            m,
                            Mode::Joined
                                | Mode::Event
                                | Mode::Event2
                                | Mode::Auxiliary
                                | Mode::AuxiliaryHit
                        )
                    }) {
                        let graph = TaskGraph::new(&f, &p, &payload, &s, mode, Some(&trace));
                        trace.reset(&be);
                        f.poison();
                        graph.run(&s, &mut sequence);
                        f.check(&expected, false, false);
                        f.guards();
                        trace.report(&f, &p, mode);
                    }
                }
            }
        }
    }
}
