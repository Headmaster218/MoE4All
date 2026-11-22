//! Paired GU-first/full-H schedules. Identical kernels, payloads, grouping and final reduction.
//! CPU waits only once at the end. Rotating imported sources exceed the XTX last-level cache.
use super::*;

#[cfg(target_os = "windows")]
#[path = "prefill_stream_contract.rs"]
mod stream;

#[path = "prefill_stage_copy_contract.rs"]
mod stage_copy;

/// Exercise the production queue/fence/pool owners, including descriptor fallback.
#[test]
#[ignore = "requires a GPU with an independent compute family and imported host RAM"]
fn production_prefill_copy_dependency_contract() {
    use crate::prefill_copy_queue::{CopySync, Dependency};
    for push_desc in [true, false] {
        println!("PRODUCTION_QUEUE setup push={push_desc}");
        let mut cfg = infr_core::config::Config::default();
        cfg.device.dev =
            Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap_or_else(|_| "Vulkan0".into()));
        cfg.paging.prefill_hit_first = true;
        cfg.paging.prefill_gpu_copy_mode = infr_core::config::PrefillCopyMode::CuAux;
        cfg.kernels.vulkan.push_desc = push_desc;
        let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
        assert!(be.shared.auxiliary_compute_family.is_some());
        be.init_unified_vram(256 * 1024 * 1024).unwrap();
        let f = FixtureShape::<256, 8, 8>::new(&be, [DType::Iq2S, DType::Iq2S, DType::Iq4Nl]);
        let baseline = record(&be, |r| {
            f.prefix(r);
            f.chain(r, 0, 8, f.counts.as_ref(), f.offsets.as_ref());
            f.reduce(r);
            r.publish_host_reads();
        });
        baseline.replay().unwrap();
        println!("PRODUCTION_QUEUE baseline push={push_desc}");
        let expected = f.output();
        let sync = CopySync::new(&be).unwrap();
        let mut value = 0;
        for missing in 0..=8 {
            for full in [false, true] {
                println!("PRODUCTION_QUEUE case missing={missing} full={full} push={push_desc}");
                value += 1;
                let part = Partition::new(&f, 8 - missing);
                let p = Payload::new(&f, 8 - missing);
                let prefix = be.recorder().unwrap();
                part.prefix(&f, &prefix);
                prefix
                    .copy_dependency(Dependency {
                        sync: Arc::clone(&sync),
                        auxiliary: false,
                        wait_value: None,
                        signal_value: Some(value),
                    })
                    .unwrap();
                let prefix = prefix.finish_nowait().unwrap();
                println!("PRODUCTION_QUEUE prefix submitted");
                let copy = Recorder::new_auxiliary_copy(
                    &be,
                    Dependency {
                        sync: Arc::clone(&sync),
                        auxiliary: true,
                        wait_value: Some(value),
                        signal_value: Some(value),
                    },
                )
                .unwrap();
                p.copy(&copy, false);
                let copy = copy.finish_nowait().unwrap();
                println!("PRODUCTION_QUEUE copy submitted");
                let head = be.recorder().unwrap();
                head.seed_barrier();
                part.head(&f, &head, full);
                let head = head.finish_nowait().unwrap();
                println!("PRODUCTION_QUEUE head submitted");
                let tail = be.recorder().unwrap();
                tail.copy_dependency(Dependency {
                    sync: Arc::clone(&sync),
                    auxiliary: false,
                    wait_value: Some(value),
                    signal_value: None,
                })
                .unwrap();
                tail.seed_barrier();
                part.tail(&f, &tail, full);
                tail.finish().unwrap();
                println!("PRODUCTION_QUEUE tail complete");
                prefix.wait().unwrap();
                head.wait().unwrap();
                copy.wait().unwrap();
                assert_eq!(
                    f.output(),
                    expected,
                    "production missing={missing} full={full} push={push_desc}"
                );
                f.check_guard();
            }
        }
        // Keep the miss tail in the same CB as the next layer's route. Its
        // dependency must both consume done(N) and signal ready(N+1).
        let part = Partition::new(&f, 4);
        let p = Payload::new(&f, 4);
        let mut pending = Vec::new();
        let mut next = be.recorder().unwrap();
        for _ in 0..3 {
            value += 1;
            part.prefix(&f, &next);
            next.copy_dependency(Dependency {
                sync: Arc::clone(&sync),
                auxiliary: false,
                wait_value: None,
                signal_value: Some(value),
            })
            .unwrap();
            pending.push(next.finish_nowait().unwrap());
            let copy = Recorder::new_auxiliary_copy(
                &be,
                Dependency {
                    sync: Arc::clone(&sync),
                    auxiliary: true,
                    wait_value: Some(value),
                    signal_value: Some(value),
                },
            )
            .unwrap();
            p.copy(&copy, false);
            pending.push(copy.finish_nowait().unwrap());
            let head = be.recorder().unwrap();
            head.seed_barrier();
            part.head(&f, &head, true);
            pending.push(head.finish_nowait().unwrap());
            next = be.recorder().unwrap();
            next.copy_dependency(Dependency {
                sync: Arc::clone(&sync),
                auxiliary: false,
                wait_value: Some(value),
                signal_value: None,
            })
            .unwrap();
            next.seed_barrier();
            part.tail(&f, &next, true);
        }
        next.finish().unwrap();
        for segment in pending {
            segment.wait().unwrap();
        }
        assert_eq!(f.output(), expected);
        f.check_guard();
    }
}

struct Payload {
    _host: Vec<Arc<crate::AlignedHostBuffer>>,
    _plan: crate::transfer::SessionTransferPlan,
    directory: Box<dyn Buffer>,
    spans: Box<dyn Buffer>,
    jobs: Box<dyn Buffer>,
    work: Box<dyn Buffer>,
    khr: crate::recorder::PrefillKhrCopy,
    bytes: usize,
}
impl Payload {
    fn new<const R: usize, const E: usize, const U: usize>(
        f: &FixtureShape<'_, R, E, U>,
        hits: usize,
    ) -> Self {
        let be = f.be;
        let bytes: Vec<_> = (0..3)
            .map(|r| bank_bytes_count(f.dtypes[r], 70 + r as u32 * 1000, E))
            .collect();
        let host: Vec<_> = bytes
            .iter()
            .map(|v| {
                let stride = v.len() / E;
                let v = if hits < E {
                    &v[hits * stride..]
                } else {
                    &v[..stride]
                };
                let h = crate::AlignedHostBuffer::new(v.len()).unwrap();
                unsafe {
                    h.copy_from_slice(0, v);
                }
                h
            })
            .collect();
        let plan = be.build_session_transfer_plan(host.iter().map(|h| (h.clone(), 1)).collect());
        let mut directory = Vec::new();
        let mut spans = Vec::new();
        let mut jobs = Vec::new();
        let mut total = 0;
        for role in 0..3 {
            let stride = bytes[role].len() / E;
            let dst = f.weights[role].device_addr().unwrap();
            for e in 0..E {
                let source = unsafe { host[role].slice(e.saturating_sub(hits) * stride, stride) };
                let ranges = plan
                    .imported_ranges(source)
                    .expect("fair comparison requires GPU-readable source");
                let first = spans.len() / 4;
                let mut logical = 0;
                for range in ranges {
                    let a = range.buffer.device_addr().unwrap() + range.offset as u64;
                    spans.extend([a as u32, (a >> 32) as u32, range.len as u32, logical as u32]);
                    logical += range.len;
                }
                assert_eq!(logical, stride);
                directory.extend([
                    first as u32,
                    (spans.len() / 4 - first) as u32,
                    stride as u32,
                    role as u32,
                ]);
                if e >= hits {
                    let a = dst + (e * stride) as u64;
                    jobs.extend([
                        0,
                        0,
                        a as u32,
                        (a >> 32) as u32,
                        stride as u32,
                        (role * E + e) as u32,
                        0,
                        0,
                    ]);
                    total += stride;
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
        Self {
            _host: host,
            _plan: plan,
            directory: upload(be, &directory),
            spans: upload(be, &spans),
            jobs: upload(be, &jobs),
            work: upload(be, &work),
            khr: crate::recorder::PrefillKhrCopy::new(be, &directory, E)
                .unwrap()
                .expect("KHR qualification"),
            bytes: total,
        }
    }
    fn copy(&self, r: &Recorder<'_>, khr: bool) {
        if khr {
            self.khr.record(
                r,
                self.work.as_ref(),
                self.jobs.as_ref(),
                self.directory.as_ref(),
                self.spans.as_ref(),
            );
        } else {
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
    }
    fn join(&self, r: &Recorder<'_>, khr: bool) {
        if khr {
            self.khr.join(r);
        } else {
            r.arena_stream_barrier();
        }
    }
}

struct Partition {
    hf: [Box<dyn Buffer>; 7],
    table: Box<dyn Buffer>,
    hits: usize,
}
impl Partition {
    fn new<const R: usize, const E: usize, const U: usize>(
        f: &FixtureShape<'_, R, E, U>,
        hits: usize,
    ) -> Self {
        let be = f.be;
        let addresses: Vec<u64> = (0..3)
            .flat_map(|role| {
                let stride = f.weights[role].len_bytes() / E;
                let base = f.weights[role].device_addr().unwrap();
                (0..E).map(move |e| base + (e * stride) as u64)
            })
            .collect();
        Self {
            hits,
            table: upload(be, &addresses),
            hf: [
                make(be, E * 4),
                make(be, E * 4),
                make(be, E * 4),
                make(be, E * 4),
                make(be, (R * U + 2) * 4),
                make(be, E * 3 * 8),
                make(be, 24),
            ],
        }
    }
    fn prefix<const R: usize, const E: usize, const U: usize>(
        &self,
        f: &FixtureShape<'_, R, E, U>,
        r: &Recorder<'_>,
    ) {
        // Poison only misses before every tape: a skipped copy cannot pass via old weights.
        for role in 0..3 {
            let stride = f.weights[role].len_bytes() / E;
            r.zero_bytes(
                f.weights[role].as_ref(),
                self.hits * stride,
                (E - self.hits) * stride,
            );
        }
        f.prefix(r);
        let mut mask = [0u32; 16];
        for expert in 0..self.hits {
            mask[expert / 32] |= 1u32 << (expert % 32);
        }
        r.moe_prefill_partition(
            f.counts.as_ref(),
            f.offsets.as_ref(),
            self.table.as_ref(),
            self.hf.each_ref().map(|b| b.as_ref()),
            E,
            self.hits,
            [0, E, 2 * E],
            mask,
            NFF,
            None,
        );
    }
    fn matrix<const R: usize, const E: usize, const U: usize>(
        &self,
        f: &FixtureShape<'_, R, E, U>,
        r: &Recorder<'_>,
        miss: bool,
        role: usize,
    ) {
        let count = if miss { E - self.hits } else { self.hits };
        if count == 0 {
            return;
        }
        let offset = if miss { 2 } else { 0 };
        let (qa, da, sa, out, k, n) = if role == 2 {
            (5, 6, 7, 8, NFF, NE)
        } else {
            (0, 1, 2, 3 + role, NE, NFF)
        };
        // Shared production MMQ selector and original routing density for both schedules.
        r.matmul_mmq_experts_partition(
            f.dtypes[role],
            if role == 2 { "fair_down" } else { "fair_gu" },
            f.scratch[qa].as_ref(),
            f.scratch[da].as_ref(),
            infr_core::tensor::moe_mmq_needs_sact(f.dtypes[role]).then_some(f.scratch[sa].as_ref()),
            0,
            0,
            self.hf[5].as_ref(),
            role * E + if miss { self.hits } else { 0 },
            self.hf[offset].as_ref(),
            self.hf[offset + 1].as_ref(),
            f.scratch[out].as_ref(),
            R,
            k,
            n,
            count,
            U,
            E,
            None,
        );
    }
    fn gu<const R: usize, const E: usize, const U: usize>(
        &self,
        f: &FixtureShape<'_, R, E, U>,
        r: &Recorder<'_>,
        miss: bool,
    ) {
        if (if miss { E - self.hits } else { self.hits }) == 0 {
            return;
        }
        self.matrix(f, r, miss, 0);
        r.suppress_sync(true);
        self.matrix(f, r, miss, 1);
        r.suppress_sync(false);
    }
    fn post<const R: usize, const E: usize, const U: usize>(
        &self,
        f: &FixtureShape<'_, R, E, U>,
        r: &Recorder<'_>,
        miss: bool,
    ) {
        if (if miss { E - self.hits } else { self.hits }) == 0 {
            return;
        }
        if self.hits == 0 || self.hits == E {
            self.post_all(f, r);
            return;
        }
        r.silu_mul_quant_q8_partition(
            f.scratch[3].as_ref(),
            Some(f.scratch[4].as_ref()),
            f.scratch[5].as_ref(),
            f.scratch[6].as_ref(),
            f.scratch[7].as_ref(),
            self.hf[4].as_ref(),
            self.hf[6].as_ref(),
            R * U,
            NFF,
            None,
            u32::from(miss),
            false,
        );
        self.matrix(f, r, miss, 2);
    }
    fn post_all<const R: usize, const E: usize, const U: usize>(
        &self,
        f: &FixtureShape<'_, R, E, U>,
        r: &Recorder<'_>,
    ) {
        r.silu_mul_quant_q8(
            f.scratch[3].as_ref(),
            Some(f.scratch[4].as_ref()),
            f.scratch[5].as_ref(),
            f.scratch[6].as_ref(),
            f.scratch[7].as_ref(),
            R * U,
            NFF,
            None,
        );
        let role = 2;
        r.matmul_mmq_experts_partition(
            f.dtypes[role],
            "fair_down",
            f.scratch[5].as_ref(),
            f.scratch[6].as_ref(),
            infr_core::tensor::moe_mmq_needs_sact(f.dtypes[role]).then_some(f.scratch[7].as_ref()),
            0,
            0,
            self.table.as_ref(),
            2 * E,
            f.counts.as_ref(),
            f.offsets.as_ref(),
            f.scratch[8].as_ref(),
            R,
            NFF,
            NE,
            E,
            U,
            E,
            None,
        );
    }
    fn head<const R: usize, const E: usize, const U: usize>(
        &self,
        f: &FixtureShape<'_, R, E, U>,
        r: &Recorder<'_>,
        full: bool,
    ) {
        self.gu(f, r, false);
        if full {
            self.post(f, r, false);
        }
    }
    fn tail<const R: usize, const E: usize, const U: usize>(
        &self,
        f: &FixtureShape<'_, R, E, U>,
        r: &Recorder<'_>,
        full: bool,
    ) {
        self.gu(f, r, true);
        if full {
            self.post(f, r, true);
        } else {
            self.post_all(f, r);
        }
        f.reduce(r);
        r.publish_host_reads();
    }
}

struct Tapes {
    single: Vec<RecordedCmd>,
    pre: RecordedCmd,
    head: Vec<RecordedCmd>,
    tail: Vec<RecordedCmd>,
    copy: Vec<RecordedCmd>,
    _aux: Vec<AuxRecord>,
}
impl Tapes {
    fn new<const R: usize, const E: usize, const U: usize>(
        f: &FixtureShape<'_, R, E, U>,
        part: &Partition,
        p: &Payload,
        s: &Sync,
    ) -> Self {
        let mut single = Vec::new();
        for khr in [false, true] {
            for full in [false, true] {
                single.push(record(f.be, |r| {
                    s.begin(r);
                    part.prefix(f, r);
                    let overlap = r.independent_dispatch_scope();
                    p.copy(r, khr);
                    part.head(f, r, full);
                    drop(overlap);
                    p.join(r, khr);
                    part.tail(f, r, full);
                    s.end(r);
                }));
            }
        }
        let pre = record(f.be, |r| {
            s.begin(r);
            part.prefix(f, r);
        });
        let head = [false, true]
            .into_iter()
            .map(|full| record(f.be, |r| part.head(f, r, full)))
            .collect();
        let tail = [false, true]
            .into_iter()
            .map(|full| {
                record(f.be, |r| {
                    r.seed_barrier();
                    part.tail(f, r, full);
                    s.end(r);
                })
            })
            .collect();
        let family =
            f.be.shared
                .test_aux_compute_family
                .expect("independent compute family selected");
        let (cu, a) = AuxRecord::record(f.be, family, |r| p.copy(r, false));
        let (khr, b) = AuxRecord::record(f.be, family, |r| p.copy(r, true));
        Self {
            single,
            pre,
            head,
            tail,
            copy: vec![cu, khr],
            _aux: vec![a, b],
        }
    }
    fn run(&self, s: &Sync, route: usize, full: bool, serial: u64) -> (f64, f64) {
        let _lock = s.shared.queue_access.lock().unwrap();
        let d = &s.shared.device;
        let _drain = Draining(&s.shared);
        unsafe { d.reset_fences(&[s.fence]) }.unwrap();
        let clock = Instant::now();
        if route < 2 {
            let cs = [handle(&self.single[route * 2 + usize::from(full)])];
            unsafe {
                d.queue_submit(
                    s.shared.queue,
                    &[vk::SubmitInfo::default().command_buffers(&cs)],
                    s.fence,
                )
            }
            .unwrap();
        } else {
            let value = [serial];
            let ready = [s.ready];
            let done = [s.done];
            let stages = [vk::PipelineStageFlags::ALL_COMMANDS];
            let pre = [handle(&self.pre)];
            let mut signal =
                vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&value);
            unsafe {
                d.queue_submit(
                    s.shared.queue,
                    &[vk::SubmitInfo::default()
                        .command_buffers(&pre)
                        .signal_semaphores(&ready)
                        .push_next(&mut signal)],
                    vk::Fence::null(),
                )
            }
            .unwrap();
            let aux = unsafe { d.get_device_queue(s.shared.test_aux_compute_family.unwrap(), 0) };
            let cp = [self._aux[route - 2].cmd];
            let mut bridge = vk::TimelineSemaphoreSubmitInfo::default()
                .wait_semaphore_values(&value)
                .signal_semaphore_values(&value);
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
            let head = [handle(&self.head[usize::from(full)])];
            unsafe {
                d.queue_submit(
                    s.shared.queue,
                    &[vk::SubmitInfo::default().command_buffers(&head)],
                    vk::Fence::null(),
                )
            }
            .unwrap();
            let tail = [handle(&self.tail[usize::from(full)])];
            let mut wait = vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&value);
            unsafe {
                d.queue_submit(
                    s.shared.queue,
                    &[vk::SubmitInfo::default()
                        .command_buffers(&tail)
                        .wait_semaphores(&done)
                        .wait_dst_stage_mask(&stages)
                        .push_next(&mut wait)],
                    s.fence,
                )
            }
            .unwrap();
        }
        unsafe { d.wait_for_fences(&[s.fence], true, u64::MAX) }.unwrap();
        (s.micros(), clock.elapsed().as_secs_f64() * 1e6)
    }
}

fn suite<const R: usize, const E: usize, const U: usize>(
    be: &VulkanBackend,
    dtypes: [DType; 3],
    cases: &[usize],
    skewed: bool,
) {
    let f = FixtureShape::<R, E, U>::new(be, dtypes);
    let baseline = record(be, |r| {
        f.prefix(r);
        f.chain(r, 0, E, f.counts.as_ref(), f.offsets.as_ref());
        f.reduce(r);
        r.publish_host_reads();
    });
    for &missing in cases {
        let hits = E - missing;
        println!(
            "FAIR_CASE rows={R} experts={E} missing={missing} dtype={:?}",
            dtypes[0]
        );
        if skewed {
            let ids: Vec<u32> = (0..R * U)
                .map(|i| {
                    if hits == 0 || hits == E {
                        (i % E) as u32
                    } else if i < R * U * 85 / 100 {
                        (i % hits) as u32
                    } else {
                        (hits + (i - R * U * 85 / 100) % (E - hits)) as u32
                    }
                })
                .collect();
            be.upload(f.ids.as_ref(), bytemuck::cast_slice(&ids))
                .unwrap();
        }
        println!("FAIR_SETUP baseline rows={R} experts={E}");
        baseline.replay().unwrap();
        let expected = f.output();
        let part = Partition::new(&f, hits);
        let s = Sync::new(be);
        let mut serial = 0u64;
        // Verify the GPU partition before any BDA math. This check is outside all
        // timed tapes and catches fixture-mask/layout errors without a GPU fault.
        let partition_check = record(be, |r| {
            part.prefix(&f, r);
            r.publish_host_reads();
        });
        partition_check.replay().unwrap();
        let mut header = [0u32; 2];
        be.download(part.hf[4].as_ref(), bytemuck::cast_slice_mut(&mut header))
            .unwrap();
        let expected_h = if hits == 0 {
            0
        } else if hits == E {
            R * U
        } else if skewed {
            R * U * 85 / 100
        } else {
            R * U * hits / E
        };
        assert_eq!(header, [expected_h as u32, (R * U - expected_h) as u32]);
        println!("FAIR_SETUP payload rows={R} experts={E}");
        let first = Payload::new(&f, hits);
        let rings = if first.bytes == 0 {
            1
        } else {
            (160usize * 1024 * 1024).div_ceil(first.bytes).clamp(2, 96)
        };
        let payloads: Vec<_> = std::iter::once(first)
            .chain((1..rings).map(|_| Payload::new(&f, hits)))
            .collect();
        println!("FAIR_SETUP record rows={R} experts={E} rings={rings}");
        let frames: Vec<_> = payloads
            .iter()
            .map(|p| Tapes::new(&f, &part, p, &s))
            .collect();
        println!("FAIR_SETUP execute rows={R} experts={E}");
        let mut gpu = vec![vec![Vec::new(); 2]; 4];
        let mut host = gpu.clone();
        for round in 0..10 {
            for step in 0..8 {
                let i = if round % 2 == 0 { step } else { 7 - step };
                let route = i / 2;
                let full = i % 2 != 0;
                let frame = &frames[(round * 8 + step) % frames.len()];
                serial += 1;
                if round == 0 {
                    println!("FAIR_SETUP check route={route} full={full}");
                }
                let (g, h) = frame.run(&s, route, full, serial);
                if round == 0 {
                    assert_eq!(
                        f.output(),
                        expected,
                        "rows={R} missing={missing} route={route} full={full}"
                    );
                }
                if round >= 2 {
                    gpu[route][usize::from(full)].push(g);
                    host[route][usize::from(full)].push(h);
                }
            }
        }
        assert_eq!(f.output(), expected);
        f.check_guard();
        for route in 0..4 {
            for full in 0..2 {
                println!("FAIR_RESULT rows={R} experts={E} missing={missing} dtype={:?} route={route} full={full} bytes={} gpu_us={} wall_us={} samples={} source_ring={} exact=true one_final_reduce=true",dtypes[0],payloads[0].bytes,median(&mut gpu[route][full]),median(&mut host[route][full]),gpu[route][full].len(),rings);
            }
        }
    }
}

#[test]
#[ignore = "explicit idle XTX; fair 8-expert missing 0..8 x scheduling x GPU copy matrix"]
fn fair_expert_overlap_matrix() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    be.init_unified_vram(256 * 1024 * 1024).unwrap();
    println!(
        "FAIR_DEVICE main={} aux={:?}",
        be.shared.queue_family_index, be.shared.test_aux_compute_family
    );
    for dtypes in [
        [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
        [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
    ] {
        if std::env::var_os("MOE4ALL_FAIR_REAL_ONLY").is_some() {
            suite::<256, 512, 10>(&be, dtypes, &[128, 256], true);
        } else {
            let cases: Vec<_> = (0..=8).collect();
            suite::<1, 8, 8>(&be, dtypes, &cases, false);
            suite::<256, 8, 8>(&be, dtypes, &cases, false);
        }
    }
}
