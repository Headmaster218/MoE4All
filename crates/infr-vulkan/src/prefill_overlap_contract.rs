//! Compare production Prefill FFN math with real imported-RAM miss payloads.
//! Timing includes source-ready work, copies, complete H/M and submission joins.
use super::*;
use crate::VulkanShared;
use std::sync::Arc;
#[path = "expert_overlap_matrix_contract.rs"]
mod fair;
#[path = "decode_overlap_isolation_contract.rs"]
mod decode_isolation;
struct Payloads {
    _host: Vec<Arc<crate::AlignedHostBuffer>>,
    _plan: crate::transfer::SessionTransferPlan,
    directory: Box<dyn Buffer>,
    spans: Box<dyn Buffer>,
    jobs: Box<dyn Buffer>,
    work: Box<dyn Buffer>,
    khr: crate::recorder::PrefillKhrCopy,
    bytes: u64,
}
impl Payloads {
    fn new(f: &Fixture<'_>, hits: usize) -> Self {
        let be = f.be;
        let mut host = Vec::new();
        let mut host_bytes = Vec::new();
        for role in 0..3 {
            let bytes = bank_bytes(f.dtypes[role], 70 + role as u32 * 1000);
            let h = crate::AlignedHostBuffer::new(bytes.len()).unwrap();
            unsafe {
                std::ptr::copy_nonoverlapping(bytes.as_ptr(), h.as_ptr(), bytes.len());
            }
            host_bytes.push(bytes.len());
            host.push(h);
        }
        let plan = be.build_session_transfer_plan(host.iter().cloned().map(|h| (h, 1)).collect());
        let mut directory = Vec::<u32>::new();
        let mut spans = Vec::<u32>::new();
        let mut jobs = Vec::<u32>::new();
        let mut parts = 1usize;
        let mut total = 0u64;
        for role in 0..3 {
            let stride = host_bytes[role] / EXPERTS;
            let dst = f.weights[role].device_addr().unwrap();
            for e in 0..EXPERTS {
                let source = unsafe { host[role].slice(e * stride, stride) };
                let ranges = plan
                    .imported_ranges(source)
                    .expect("this explicit GPU-copy probe needs full host imports");
                let first = spans.len() / 4;
                let mut logical = 0;
                for range in ranges {
                    let address = range.buffer.device_addr().unwrap() + range.offset as u64;
                    assert_eq!((address | range.len as u64 | logical as u64) & 15, 0);
                    spans.extend([
                        address as u32,
                        (address >> 32) as u32,
                        range.len as u32,
                        logical as u32,
                    ]);
                    logical += range.len;
                }
                let n = spans.len() / 4 - first;
                parts = parts.max(n);
                assert_eq!(logical, stride);
                directory.extend([first as u32, n as u32, stride as u32, role as u32]);
                if e >= hits {
                    let target = dst + (e * stride) as u64;
                    jobs.extend([
                        0,
                        0,
                        target as u32,
                        (target >> 32) as u32,
                        stride as u32,
                        (role * EXPERTS + e) as u32,
                        0,
                        0,
                    ]);
                    total += stride as u64;
                }
            }
        }
        let count = jobs.len() / 8;
        if jobs.is_empty() {
            jobs.resize(8, 0);
        }
        let mut work = vec![0u32; 32];
        work[0] = 1;
        work[1] = count as u32;
        let _ = parts;
        Self {
            _host: host,
            _plan: plan,
            directory: upload(be, &directory),
            spans: upload(be, &spans),
            jobs: upload(be, &jobs),
            work: upload(be, &work),
            khr: crate::recorder::PrefillKhrCopy::new(be, &directory, EXPERTS)
                .unwrap()
                .unwrap(),
            bytes: total,
        }
    }
    fn cu(&self, r: &Recorder<'_>) {
        let k = r.kernel("moe_prefill_copy", crate::gemm::prefill_copy_spv(), 4, 0);
        r.dispatch(
            k,
            &[
                Recorder::vkb(self.work.as_ref()),
                Recorder::vkb(self.jobs.as_ref()),
                Recorder::vkb(self.directory.as_ref()),
                Recorder::vkb(self.spans.as_ref()),
            ],
            0,
            &[],
            8,
        );
    }
    fn khr(&self, r: &Recorder<'_>) {
        self.khr.record(
            r,
            self.work.as_ref(),
            self.jobs.as_ref(),
            self.directory.as_ref(),
            self.spans.as_ref(),
        );
    }
    fn join_khr(&self, r: &Recorder<'_>) {
        self.khr.join(r);
    }
}
fn phase(f: &Fixture<'_>, r: &Recorder<'_>, hf: &[Box<dyn Buffer>; 7], hits: usize, miss: bool) {
    let count = if miss { EXPERTS - hits } else { hits };
    let counts = hf[if miss { 2 } else { 0 }].as_ref();
    let offsets = hf[if miss { 3 } else { 1 }].as_ref();
    for role in 0..2 {
        if role == 1 {
            r.suppress_sync(true);
        }
        r.matmul_mmq_experts_partition(
            f.dtypes[role],
            "overlap_gu",
            f.scratch[0].as_ref(),
            f.scratch[1].as_ref(),
            infr_core::tensor::moe_mmq_needs_sact(f.dtypes[role]).then_some(f.scratch[2].as_ref()),
            0,
            0,
            hf[5].as_ref(),
            role * EXPERTS + if miss { hits } else { 0 },
            counts,
            offsets,
            f.scratch[3 + role].as_ref(),
            ROWS,
            NE,
            NFF,
            count,
            USED,
            EXPERTS,
            None,
        );
        if role == 1 {
            r.suppress_sync(false);
        }
    }
    r.silu_mul_quant_q8_partition(
        f.scratch[3].as_ref(),
        Some(f.scratch[4].as_ref()),
        f.scratch[5].as_ref(),
        f.scratch[6].as_ref(),
        f.scratch[7].as_ref(),
        hf[4].as_ref(),
        hf[6].as_ref(),
        PAIRS,
        NFF,
        None,
        u32::from(miss),
        false,
    );
    r.matmul_mmq_experts_partition(
        f.dtypes[2],
        "overlap_down",
        f.scratch[5].as_ref(),
        f.scratch[6].as_ref(),
        infr_core::tensor::moe_mmq_needs_sact(f.dtypes[2]).then_some(f.scratch[7].as_ref()),
        0,
        0,
        hf[5].as_ref(),
        2 * EXPERTS + if miss { hits } else { 0 },
        counts,
        offsets,
        f.scratch[8].as_ref(),
        ROWS,
        NFF,
        NE,
        count,
        USED,
        EXPERTS,
        None,
    );
}
struct Sync {
    shared: Arc<VulkanShared>,
    query: vk::QueryPool,
    ready: vk::Semaphore,
    done: vk::Semaphore,
    fence: vk::Fence,
}
impl Sync {
    fn new(be: &VulkanBackend) -> Self {
        let d = &be.shared.device;
        let sem = || {
            let mut t =
                vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
            unsafe {
                d.create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut t), None)
            }
            .unwrap()
        };
        Self {
            shared: be.shared.clone(),
            query: unsafe {
                d.create_query_pool(
                    &vk::QueryPoolCreateInfo::default()
                        .query_type(vk::QueryType::TIMESTAMP)
                        .query_count(2),
                    None,
                )
            }
            .unwrap(),
            ready: sem(),
            done: sem(),
            fence: unsafe { d.create_fence(&vk::FenceCreateInfo::default(), None) }.unwrap(),
        }
    }
    fn begin(&self, r: &Recorder<'_>) {
        unsafe {
            self.shared
                .device
                .cmd_reset_query_pool(r.cmd, self.query, 0, 2);
            self.shared.device.cmd_write_timestamp(
                r.cmd,
                vk::PipelineStageFlags::TOP_OF_PIPE,
                self.query,
                0,
            );
        }
    }
    fn end(&self, r: &Recorder<'_>) {
        unsafe {
            self.shared.device.cmd_write_timestamp(
                r.cmd,
                vk::PipelineStageFlags::BOTTOM_OF_PIPE,
                self.query,
                1,
            );
        }
    }
    fn micros(&self) -> f64 {
        let mut x = [0u64; 2];
        unsafe {
            self.shared.device.get_query_pool_results(
                self.query,
                0,
                &mut x,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .unwrap();
        let bits = self.shared.submit_timestamp_valid_bits;
        let mask = if bits >= 64 {
            u64::MAX
        } else {
            (1u64 << bits) - 1
        };
        (x[1].wrapping_sub(x[0]) & mask) as f64 * self.shared.submit_timestamp_period_ns as f64
            / 1000.
    }
}
impl Drop for Sync {
    fn drop(&mut self) {
        unsafe {
            self.shared.device.destroy_query_pool(self.query, None);
            self.shared.device.destroy_semaphore(self.ready, None);
            self.shared.device.destroy_semaphore(self.done, None);
            self.shared.device.destroy_fence(self.fence, None);
        }
    }
}
struct Draining<'a>(&'a VulkanShared);
impl Drop for Draining<'_> {
    fn drop(&mut self) {
        let result = unsafe { self.0.device.device_wait_idle() };
        if !matches!(result, Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST)) {
            std::process::abort();
        }
    }
}
fn record(be: &VulkanBackend, body: impl FnOnce(&Recorder<'_>)) -> RecordedCmd {
    let r = be.recorder_persistent().unwrap();
    r.seed_barrier();
    body(&r);
    let c = r.finish_record().unwrap();
    assert_eq!(c.segments.len(), 1);
    c
}
fn handle(r: &RecordedCmd) -> vk::CommandBuffer {
    r.segments[0].cmd
}
struct AuxRecord {
    shared: Arc<VulkanShared>,
    pool: vk::CommandPool,
    cmd: vk::CommandBuffer,
}
impl AuxRecord {
    fn record(
        be: &VulkanBackend,
        family: u32,
        body: impl FnOnce(&Recorder<'_>),
    ) -> (RecordedCmd, Self) {
        let shared = Arc::clone(&be.shared);
        let d = &shared.device;
        let pool = unsafe {
            d.create_command_pool(
                &vk::CommandPoolCreateInfo::default().queue_family_index(family),
                None,
            )
        }
        .unwrap();
        let cmd = unsafe {
            d.allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .level(vk::CommandBufferLevel::PRIMARY)
                    .command_buffer_count(1),
            )
        }
        .unwrap()[0];
        let aux = Self {
            shared: Arc::clone(&shared),
            pool,
            cmd,
        };
        unsafe { d.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default()) }.unwrap();
        let mut r = be.recorder().unwrap();
        let main = r.cmd;
        r.cmd = cmd;
        let result = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| body(&r)));
        r.cmd = main;
        if let Err(error) = result {
            std::panic::resume_unwind(error);
        }
        unsafe { d.end_command_buffer(cmd) }.unwrap();
        let owner = r.finish_record().unwrap();
        (owner, aux)
    }
}
impl Drop for AuxRecord {
    fn drop(&mut self) {
        unsafe { self.shared.device.destroy_command_pool(self.pool, None) }
    }
}
struct Frames<'a> {
    f: &'a Fixture<'a>,
    _p: &'a Payloads,
    one: Vec<RecordedCmd>,
    isolated: Vec<RecordedCmd>,
    prefix: RecordedCmd,
    hit: RecordedCmd,
    copy_khr_aux: AuxRecord,
    _copy_khr_owner: RecordedCmd,
    copy_aux: Option<AuxRecord>,
    copy: RecordedCmd,
    tail: RecordedCmd,
    serial: u64,
    _owners: Vec<Box<dyn Buffer>>,
    s: Sync,
}
impl<'a> Frames<'a> {
    fn new(f: &'a Fixture<'a>, p: &'a Payloads, hits: usize) -> Self {
        let s = Sync::new(f.be);
        let hf = [
            make(f.be, EXPERTS * 4),
            make(f.be, EXPERTS * 4),
            make(f.be, EXPERTS * 4),
            make(f.be, EXPERTS * 4),
            make(f.be, (PAIRS + 2) * 4),
            make(f.be, EXPERTS * 3 * 8),
            make(f.be, 24),
        ];
        let addresses: Vec<u64> = (0..3)
            .flat_map(|r| {
                let stride = f.weights[r].len_bytes() / EXPERTS;
                let base = f.weights[r].device_addr().unwrap();
                (0..EXPERTS).map(move |e| base + (e * stride) as u64)
            })
            .collect();
        let table = upload(f.be, &addresses);
        let mut mask = [0u32; 16];
        for e in 0..hits {
            mask[e / 32] |= 1 << (e % 32);
        }
        let prefix = |r: &Recorder<'_>, partition: bool| {
            s.begin(r);
            for role in 0..3 {
                let spec = block_spec(f.dtypes[role]);
                let stride = NE * NFF / spec.block_elems * spec.block_bytes;
                r.zero_bytes(
                    f.weights[role].as_ref(),
                    hits * stride,
                    (EXPERTS - hits) * stride,
                );
            }
            f.prefix(r);
            if partition {
                r.moe_prefill_partition(
                    f.counts.as_ref(),
                    f.offsets.as_ref(),
                    table.as_ref(),
                    hf.each_ref().map(|b| b.as_ref()),
                    EXPERTS,
                    hits,
                    [0, EXPERTS, 2 * EXPERTS],
                    mask,
                    NFF,
                    None,
                );
            }
        };
        let mut one = Vec::new();
        for route in 0..3 {
            one.push(record(f.be, |r| {
                prefix(r, route != 0);
                let overlap = (route != 0).then(|| r.independent_dispatch_scope());
                if route == 2 {
                    p.khr(r);
                } else {
                    p.cu(r);
                }
                if route == 0 {
                    r.arena_stream_barrier();
                    f.chain(r, 0, EXPERTS, f.counts.as_ref(), f.offsets.as_ref());
                } else {
                    phase(f, r, &hf, hits, false);
                    drop(overlap);
                    if route == 2 {
                        p.join_khr(r);
                    } else {
                        r.arena_stream_barrier();
                    }
                    phase(f, r, &hf, hits, true);
                }
                f.reduce(r);
                r.publish_host_reads();
                s.end(r);
            }));
        }
        one.push(record(f.be, |r| {
            s.begin(r);
            f.prefix(r);
            f.chain(r, 0, EXPERTS, f.counts.as_ref(), f.offsets.as_ref());
            f.reduce(r);
            r.publish_host_reads();
            s.end(r);
        }));
        one.push(record(f.be, |r| {
            prefix(r, false);
            p.cu(r);
            r.arena_stream_barrier();
            s.end(r);
        }));
        one.push(record(f.be, |r| {
            prefix(r, true);
            p.khr(r);
            p.join_khr(r);
            phase(f, r, &hf, hits, false);
            phase(f, r, &hf, hits, true);
            f.reduce(r);
            r.publish_host_reads();
            s.end(r);
        }));
        let pre = record(f.be, |r| prefix(r, true));
        let hit = record(f.be, |r| {
            r.seed_barrier();
            phase(f, r, &hf, hits, false)
        });
        let (copy_khr_owner, copy_khr_aux) = AuxRecord::record(
            f.be,
            f.be.shared
                .test_aux_compute_family
                .unwrap_or(f.be.shared.queue_family_index),
            |r| p.khr(r),
        );
        let (copy, copy_aux) = if let Some(family) = f.be.shared.test_aux_compute_family {
            let (c, a) = AuxRecord::record(f.be, family, |r| p.cu(r));
            (c, Some(a))
        } else {
            (record(f.be, |r| p.cu(r)), None)
        };
        let tail = record(f.be, |r| {
            r.seed_barrier();
            phase(f, r, &hf, hits, true);
            f.reduce(r);
            r.publish_host_reads();
            s.end(r);
        });
        // Reuse the initialized bucket/partition data. These probes deliberately exclude
        // routing, zeroing and reduction, so copy/H interference can be measured directly.
        let isolated = (0..7)
            .map(|mode| {
                record(f.be, |r| {
                    s.begin(r);
                    let overlap = matches!(mode, 4 | 6).then(|| r.independent_dispatch_scope());
                    if matches!(mode, 2..=4) {
                        p.khr(r);
                    }
                    if matches!(mode, 5 | 6) {
                        p.cu(r);
                    }
                    if mode == 3 {
                        p.join_khr(r);
                    }
                    if matches!(mode, 1 | 3 | 4 | 6) {
                        phase(f, r, &hf, hits, false);
                    }
                    drop(overlap);
                    if matches!(mode, 2..=4) {
                        p.join_khr(r);
                    }
                    if matches!(mode, 5 | 6) {
                        r.arena_stream_barrier();
                    }
                    s.end(r);
                })
            })
            .collect();
        // Retain descriptors' parents explicitly in every frame via recorder keepalives.
        // hf/table must survive until these persistent command buffers are discarded.
        // Box buffers cannot be retained by a recording after this scope; keep owners in Frames.
        Self {
            f,
            _p: p,
            one,
            isolated,
            prefix: pre,
            hit,
            copy_khr_aux,
            _copy_khr_owner: copy_khr_owner,
            copy_aux,
            copy,
            tail,
            serial: 0,
            s,
            _owners: hf.into_iter().chain([table]).collect(),
        }
    }
    fn run_isolated(&self, mode: usize) -> f64 {
        let _main = self.s.shared.queue_access.lock().unwrap();
        let d = &self.s.shared.device;
        unsafe { d.reset_fences(&[self.s.fence]) }.unwrap();
        let _drain = Draining(&self.s.shared);
        let cs = [handle(&self.isolated[mode])];
        unsafe {
            d.queue_submit(
                self.s.shared.queue,
                &[vk::SubmitInfo::default().command_buffers(&cs)],
                self.s.fence,
            )
        }
        .unwrap();
        unsafe { d.wait_for_fences(&[self.s.fence], true, u64::MAX) }.unwrap();
        self.s.micros()
    }
    fn run(&mut self, route: usize) -> (f64, f64) {
        let _main = self.s.shared.queue_access.lock().unwrap();
        let d = &self.s.shared.device;
        unsafe { d.reset_fences(&[self.s.fence]) }.unwrap();
        let _drain = Draining(&self.s.shared);
        let started = Instant::now();
        if route != 3 && route != 7 {
            let index = if route < 3 { route } else { route - 1 };
            let cs = [handle(&self.one[index])];
            unsafe {
                d.queue_submit(
                    self.s.shared.queue,
                    &[vk::SubmitInfo::default().command_buffers(&cs)],
                    self.s.fence,
                )
            }
            .unwrap();
        } else {
            self.serial += 1;
            let value = [self.serial];
            let ready = [self.s.ready];
            let done = [self.s.done];
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let mut signal =
                vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&value);
            let pre = [handle(&self.prefix)];
            unsafe {
                d.queue_submit(
                    self.s.shared.queue,
                    &[vk::SubmitInfo::default()
                        .command_buffers(&pre)
                        .signal_semaphores(&ready)
                        .push_next(&mut signal)],
                    vk::Fence::null(),
                )
            }
            .unwrap();
            let mut bridge = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&value)
                .signal_semaphore_values(&value);
            let cp = [if route == 7 {
                self.copy_khr_aux.cmd
            } else {
                self.copy_aux
                    .as_ref()
                    .map_or_else(|| handle(&self.copy), |a| a.cmd)
            }];
            let (family, index) = self
                .s
                .shared
                .test_aux_compute_family
                .map_or((self.s.shared.queue_family_index, 1), |f| (f, 0));
            let aux = unsafe { d.get_device_queue(family, index) };
            unsafe {
                d.queue_submit(
                    aux,
                    &[vk::SubmitInfo::default()
                        .command_buffers(&cp)
                        .wait_semaphores(&ready)
                        .wait_dst_stage_mask(&stages)
                        .signal_semaphores(&done)
                        .push_next(&mut bridge)],
                    vk::Fence::null(),
                )
            }
            .unwrap();
            let hs = [handle(&self.hit)];
            unsafe {
                d.queue_submit(
                    self.s.shared.queue,
                    &[vk::SubmitInfo::default().command_buffers(&hs)],
                    vk::Fence::null(),
                )
            }
            .unwrap();
            let tail = [handle(&self.tail)];
            let mut wait = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&value);
            unsafe {
                d.queue_submit(
                    self.s.shared.queue,
                    &[vk::SubmitInfo::default()
                        .command_buffers(&tail)
                        .wait_semaphores(&done)
                        .wait_dst_stage_mask(&stages)
                        .push_next(&mut wait)],
                    self.s.fence,
                )
            }
            .unwrap();
        }
        unsafe { d.wait_for_fences(&[self.s.fence], true, u64::MAX) }.unwrap();
        let wall = started.elapsed().as_secs_f64() * 1e6;
        let gpu = self.s.micros();
        (gpu, wall)
    }
}

#[test]
#[ignore = "explicit idle GPU; isolate imported copy, full-hit math and actual overlap"]
fn prefill_hit_copy_isolation() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    be.init_unified_vram(256 * 1024 * 1024).unwrap();
    let format = std::env::var("MOE4ALL_PREFILL_OVERLAP_FORMAT").unwrap_or_else(|_| "Q4K".into());
    let dtypes = match format.as_str() {
        "Iq2S" => [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
        "Iq3S" => [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
        "Q4K" => [DType::Q4K; 3],
        _ => panic!("unsupported overlap fixture format {format}"),
    };
    let f = Fixture::new(&be, dtypes);
    let hits_cases = std::env::var("MOE4ALL_PREFILL_ISOLATION_HITS")
        .unwrap_or_else(|_| "256,384,448,480".into());
    let hits_cases: Vec<usize> = hits_cases.split(',').map(|v| v.parse().unwrap()).collect();
    for hits in hits_cases {
        assert!((1..EXPERTS).contains(&hits));
        // Both distributions select every expert; only assignment reuse differs.
        // The skewed case sends 85% of math to resident experts, without hiding
        // the complete weight bytes of cold experts that serve few assignments.
        for skewed in [false, true] {
            let ids: Vec<u32> = (0..PAIRS)
                .map(|i| {
                    if !skewed {
                        return (i % EXPERTS) as u32;
                    }
                    let hot_pairs = PAIRS * 85 / 100;
                    if i < hot_pairs {
                        (i % hits) as u32
                    } else {
                        (hits + (i - hot_pairs) % (EXPERTS - hits)) as u32
                    }
                })
                .collect();
            be.upload(f.ids.as_ref(), bytemuck::cast_slice(&ids))
                .unwrap();
            let baseline = record(&be, |r| {
                f.prefix(r);
                f.chain(r, 0, EXPERTS, f.counts.as_ref(), f.offsets.as_ref());
                f.reduce(r);
                r.publish_host_reads();
            });
            baseline.replay().unwrap();
            let expected = f.output();
            let p = Payloads::new(&f, hits);
            let mut frames = Frames::new(&f, &p, hits);
            for route in [0, 1, 2, 3, 4, 6, 7] {
                frames.run(route);
                assert_eq!(
                    f.output(),
                    expected,
                    "route={route} hits={hits} skewed={skewed}"
                );
            }
            let mut isolated = vec![Vec::new(); 7];
            let full_routes = [1, 2, 3, 4, 6, 7];
            let mut complete = vec![Vec::new(); full_routes.len()];
            for _ in 0..2 {
                for mode in 0..7 {
                    frames.run_isolated(mode);
                }
            }
            for _ in 0..6 {
                for mode in [0, 1, 2, 3, 4, 5, 6, 6, 5, 4, 3, 2, 1, 0] {
                    isolated[mode].push(frames.run_isolated(mode));
                }
                for (index, &route) in full_routes
                    .iter()
                    .enumerate()
                    .chain(full_routes.iter().enumerate().rev())
                {
                    complete[index].push(frames.run(route).0);
                }
            }
            for (mode, times) in isolated.iter_mut().enumerate() {
                println!("PREFILL_ISOLATION dtype={format} rows={ROWS} hits={hits} skewed={skewed} mode={mode} bytes={} gpu_us={} samples={}", p.bytes, median(times), times.len());
            }
            for (index, route) in full_routes.into_iter().enumerate() {
                println!("PREFILL_ISOLATION_FULL dtype={format} rows={ROWS} hits={hits} skewed={skewed} route={route} bytes={} gpu_us={} exact=true", p.bytes, median(&mut complete[index]));
            }
            frames.run(2);
            assert_eq!(f.output(), expected);
            f.check_guard();
        }
    }
}
#[test]
#[ignore = "explicit idle GPU; 256-row quantized FFN + imported misses, KHR and full-H dual-queue comparison"]
fn prefill_full_hit_copy_overlap() {
    assert!(matches!(
        std::env::var("MOE4ALL_TEST_AUX_COMPUTE_QUEUE").as_deref(),
        Ok("1" | "ace")
    ));
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    be.init_unified_vram(256 * 1024 * 1024).unwrap();
    assert!(be
        .shared
        .indirect_copy
        .as_ref()
        .is_some_and(|d| d.synchronization2));
    println!(
        "PREFILL_QUEUE_FAMILIES main={} aux={:?}",
        be.shared.queue_family_index, be.shared.test_aux_compute_family
    );
    let format = std::env::var("MOE4ALL_PREFILL_OVERLAP_FORMAT").unwrap_or_else(|_| "all".into());
    for dtypes in [
        [DType::Q4K; 3],
        [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
        [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
    ] {
        if format != "all" && !format.eq_ignore_ascii_case(&format!("{:?}", dtypes[0])) {
            continue;
        }
        let f = Fixture::new(&be, dtypes);
        let baseline = record(&be, |r| {
            f.prefix(r);
            f.chain(r, 0, EXPERTS, f.counts.as_ref(), f.offsets.as_ref());
            f.reduce(r);
            r.publish_host_reads();
        });
        baseline.replay().unwrap();
        let expected = f.output();
        for hits in [0, 128, 256, 512] {
            let p = Payloads::new(&f, hits);
            let mut frames = Frames::new(&f, &p, hits);
            for route in 0..8 {
                frames.run(route);
                if route == 5 {
                    continue;
                }
                assert_eq!(
                    frames.f.output(),
                    expected,
                    "route={route} hits={hits} dtypes={dtypes:?}"
                );
            }
            let mut times: Vec<Vec<f64>> = vec![vec![]; 8];
            let mut wall = times.clone();
            for _ in 0..3 {
                for route in [0, 1, 2, 3, 4, 5, 6, 7, 7, 6, 5, 4, 3, 2, 1, 0] {
                    let (g, w) = frames.run(route);
                    times[route].push(g);
                    wall[route].push(w);
                }
            }
            for route in 0..8 {
                let g = median(&mut times[route]);
                let w = median(&mut wall[route]);
                println!("PREFILL_FULL_OVERLAP dtype={:?} rows={ROWS} hits={hits} route={route} payload_bytes={} gpu_us={g} wall_us={w} exact=true",dtypes[0],p.bytes);
            }
            f.check_guard();
        }
    }
}
