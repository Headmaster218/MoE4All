//! Unit-only queue-cost ablations. Formal runs have only the original bookends;
//! phase queries are separate and never used as probe-free throughput results.
use super::*;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Work {
    Empty,
    Hit,
    Copy,
    Both,
}
impl Work {
    fn hit(self) -> bool {
        matches!(self, Self::Hit | Self::Both)
    }
    fn copy(self) -> bool {
        matches!(self, Self::Copy | Self::Both)
    }
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Layout {
    Single,
    AuxCopy,
    AuxHit,
}
#[derive(Clone, Copy, Debug)]
struct Spec {
    layout: Layout,
    binary: bool,
    main_first: bool,
    narrow_wait: bool,
    wide_copy: bool,
    copy_groups: u32,
}
impl Spec {
    fn name(self) -> String {
        format!(
            "{:?}-{}-{}-{}-wg{}x{}",
            self.layout,
            if self.binary { "binary" } else { "timeline" },
            if self.main_first {
                "main-first"
            } else {
                "aux-first"
            },
            if self.narrow_wait { "compute" } else { "all" },
            if self.wide_copy { 1024 } else { 256 },
            self.copy_groups
        )
    }
    fn copy(self, f: &FullLayer<'_>, payload: &Payloads, r: &Recorder<'_>) {
        let name = if self.wide_copy {
            "gpu_resident_copy_payload1024"
        } else {
            "gpu_resident_copy_payload"
        };
        let kernel = r.kernel(
            name,
            crate::gemm::gpu_resident_copy_payload_spv(self.wide_copy),
            2,
            4,
        );
        r.dispatch(
            kernel,
            &[
                Recorder::vkb(f.f.journal.as_ref()),
                Recorder::vkb(payload.jobs[0].as_ref()),
            ],
            0,
            bytemuck::bytes_of(&0u32),
            self.copy_groups,
        );
    }
}

struct Binary {
    shared: Arc<VulkanShared>,
    ready: vk::Semaphore,
    done: vk::Semaphore,
}
impl Binary {
    fn new(be: &VulkanBackend) -> Self {
        let create = || unsafe {
            be.shared
                .device
                .create_semaphore(&vk::SemaphoreCreateInfo::default(), None)
                .unwrap()
        };
        Self {
            shared: be.shared.clone(),
            ready: create(),
            done: create(),
        }
    }
}
impl Drop for Binary {
    fn drop(&mut self) {
        unsafe {
            self.shared.device.destroy_semaphore(self.ready, None);
            self.shared.device.destroy_semaphore(self.done, None);
        }
    }
}

struct Phases {
    shared: Arc<VulkanShared>,
    pool: vk::QueryPool,
    mask: u64,
    common_domain: bool,
}
impl Phases {
    fn new(be: &VulkanBackend, aux_family: u32) -> Self {
        let q = unsafe {
            be.shared
                .instance
                .get_physical_device_queue_family_properties(be.shared.physical_device)
        };
        let bits = q[aux_family as usize]
            .timestamp_valid_bits
            .min(be.shared.submit_timestamp_valid_bits);
        assert!(bits > 0);
        let extensions = unsafe {
            be.shared
                .instance
                .enumerate_device_extension_properties(be.shared.physical_device)
        }
        .unwrap();
        let common_domain = extensions.iter().any(|e| {
            let name = unsafe { std::ffi::CStr::from_ptr(e.extension_name.as_ptr()) };
            name == c"VK_EXT_calibrated_timestamps" || name == c"VK_KHR_calibrated_timestamps"
        });
        let pool = unsafe {
            be.shared.device.create_query_pool(
                &vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(12),
                None,
            )
        }
        .unwrap();
        Self {
            shared: be.shared.clone(),
            pool,
            mask: if bits >= 64 {
                u64::MAX
            } else {
                (1u64 << bits) - 1
            },
            common_domain,
        }
    }
    fn reset(&self, r: &Recorder<'_>) {
        unsafe {
            self.shared
                .device
                .cmd_reset_query_pool(r.cmd, self.pool, 0, 12)
        };
    }
    fn mark(&self, r: &Recorder<'_>, at: u32, stage: vk::PipelineStageFlags) {
        unsafe {
            self.shared
                .device
                .cmd_write_timestamp(r.cmd, stage, self.pool, at)
        };
    }
    fn read(&self) -> Vec<f64> {
        let mut ticks = [0u64; 12];
        unsafe {
            self.shared.device.get_query_pool_results(
                self.pool,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .unwrap();
        ticks
            .iter()
            .map(|&t| {
                (t.wrapping_sub(ticks[0]) & self.mask) as f64
                    * self.shared.submit_timestamp_period_ns as f64
                    / 1000.
            })
            .collect()
    }
}
impl Drop for Phases {
    fn drop(&mut self) {
        unsafe { self.shared.device.destroy_query_pool(self.pool, None) };
    }
}

struct Graph {
    spec: Spec,
    single: Option<RecordedCmd>,
    pre: Option<RecordedCmd>,
    primary: Option<RecordedCmd>,
    tail: Option<RecordedCmd>,
    _aux_owner: Option<RecordedCmd>,
    aux: Option<AuxRecord>,
    binary: Option<Binary>,
    _phases: Option<Arc<Phases>>,
    aux_family: u32,
    aux_index: u32,
}
impl Graph {
    fn new(
        f: &FullLayer<'_>,
        p: &Plan,
        payload: &Payloads,
        s: &Sync,
        work: Work,
        spec: Spec,
        phases: Option<Arc<Phases>>,
    ) -> Self {
        let be = f.f.be;
        let (aux_family, aux_index) = be
            .shared
            .test_aux_compute_family
            .map_or((be.shared.queue_family_index, 1), |q| (q, 0));
        let mark = |r: &Recorder<'_>, at, stage| {
            if let Some(t) = &phases {
                t.mark(r, at, stage);
            }
        };
        let prefix = |r: &Recorder<'_>| {
            s.begin(r);
            if let Some(t) = &phases {
                t.reset(r);
            }
            mark(r, 0, vk::PipelineStageFlags::TOP_OF_PIPE);
            r.seed_barrier();
            mark(r, 1, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
        };
        let primary = |r: &Recorder<'_>| {
            mark(r, 2, vk::PipelineStageFlags::TOP_OF_PIPE);
            if work.copy() && spec.layout != Layout::AuxCopy {
                if spec.layout == Layout::Single && work == Work::Both {
                    let scope = r.independent_dispatch_scope();
                    spec.copy(f, payload, r);
                    p.head.gu_activation(f, r, 1);
                    mark(r, 3, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
                    p.down.record(f, r, 1);
                    drop(scope);
                    r.global_barrier();
                } else {
                    spec.copy(f, payload, r);
                    mark(r, 3, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
                }
            } else if work.hit() && spec.layout != Layout::AuxHit {
                p.head.gu_activation(f, r, 1);
                mark(r, 3, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
                p.down.record(f, r, 1);
            } else {
                mark(r, 3, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
            }
            mark(r, 4, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
        };
        let suffix = |r: &Recorder<'_>| {
            // COMPUTE timestamp follows even the narrow COMPUTE wait.
            mark(r, 8, vk::PipelineStageFlags::COMPUTE_SHADER);
            r.seed_barrier();
            mark(r, 9, vk::PipelineStageFlags::COMPUTE_SHADER);
            if work == Work::Both {
                p.tail.record(f, r, &p.down);
            }
            r.global_barrier(); // Match the retained implementation's tail boundary.
            mark(r, 10, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
            r.publish_host_reads();
            mark(r, 11, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
            s.end(r);
        };
        if spec.layout == Layout::Single {
            let single = record(be, |r| {
                prefix(r);
                primary(r);
                // Fill otherwise unused queries, entirely within the one queue.
                for at in 5..=7 {
                    mark(r, at, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
                }
                suffix(r);
            });
            Self {
                spec,
                single: Some(single),
                pre: None,
                primary: None,
                tail: None,
                _aux_owner: None,
                aux: None,
                binary: None,
                _phases: phases,
                aux_family,
                aux_index,
            }
        } else {
            let pre = record(be, prefix);
            let main = record(be, primary);
            let tail = record(be, suffix);
            let (owner, aux) = AuxRecord::record(be, aux_family, |r| {
                mark(r, 5, vk::PipelineStageFlags::TOP_OF_PIPE);
                if spec.layout == Layout::AuxCopy && work.copy() {
                    spec.copy(f, payload, r);
                    mark(r, 6, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
                } else if spec.layout == Layout::AuxHit && work.hit() {
                    p.head.gu_activation(f, r, 1);
                    mark(r, 6, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
                    p.down.record(f, r, 1);
                } else {
                    mark(r, 6, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
                }
                mark(r, 7, vk::PipelineStageFlags::BOTTOM_OF_PIPE);
            });
            Self {
                spec,
                single: None,
                pre: Some(pre),
                primary: Some(main),
                tail: Some(tail),
                _aux_owner: Some(owner),
                aux: Some(aux),
                binary: spec.binary.then(|| Binary::new(be)),
                _phases: phases,
                aux_family,
                aux_index,
            }
        }
    }
    // All arrays are on the stack and prepared before either queue submit.
    // Returned fields: GPU envelope, host, first submit, inter-submit gap, second submit.
    fn run(&self, s: &Sync, sequence: &mut u64) -> [f64; 5] {
        let _lock = s.shared.queue_access.lock().unwrap();
        let _drain = Draining(&s.shared);
        let d = &s.shared.device;
        unsafe { d.reset_fences(&[s.fence]) }.unwrap();
        *sequence += 1;
        let value = [*sequence];
        let ready = [self.binary.as_ref().map_or(s.ready, |b| b.ready)];
        let done = [self.binary.as_ref().map_or(s.done, |b| b.done)];
        let wait = [if self.spec.narrow_wait {
            vk::PipelineStageFlags::COMPUTE_SHADER
        } else {
            vk::PipelineStageFlags::ALL_COMMANDS
        }];
        let all = [vk::PipelineStageFlags::ALL_COMMANDS];
        let pre = [self.pre.as_ref().map_or(vk::CommandBuffer::null(), handle)];
        let primary = [self
            .primary
            .as_ref()
            .map_or(vk::CommandBuffer::null(), handle)];
        let tail = [self.tail.as_ref().map_or(vk::CommandBuffer::null(), handle)];
        let aux = [self
            .aux
            .as_ref()
            .map_or(vk::CommandBuffer::null(), |a| a.cmd)];
        let single = [self
            .single
            .as_ref()
            .map_or(vk::CommandBuffer::null(), handle)];
        let mut signal_info =
            vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&value);
        let mut wait_info =
            vk::TimelineSemaphoreSubmitInfo::default().wait_semaphore_values(&value);
        let mut bridge = vk::TimelineSemaphoreSubmitInfo::default()
            .wait_semaphore_values(&value)
            .signal_semaphore_values(&value);
        let mut start = vk::SubmitInfo::default()
            .command_buffers(&pre)
            .signal_semaphores(&ready);
        let mut end = vk::SubmitInfo::default()
            .command_buffers(&tail)
            .wait_semaphores(&done)
            .wait_dst_stage_mask(&wait);
        let mut secondary = vk::SubmitInfo::default()
            .command_buffers(&aux)
            .wait_semaphores(&ready)
            .wait_dst_stage_mask(&all)
            .signal_semaphores(&done);
        if !self.spec.binary {
            start = start.push_next(&mut signal_info);
            end = end.push_next(&mut wait_info);
            secondary = secondary.push_next(&mut bridge);
        }
        let main = [
            start,
            vk::SubmitInfo::default().command_buffers(&primary),
            end,
        ];
        let q = unsafe { d.get_device_queue(self.aux_family, self.aux_index) };
        let clock = Instant::now();
        let middle;
        let second_start;
        let last;
        if self.single.is_some() {
            unsafe {
                d.queue_submit(
                    s.shared.queue,
                    &[vk::SubmitInfo::default().command_buffers(&single)],
                    s.fence,
                )
            }
            .unwrap();
            middle = clock.elapsed().as_secs_f64() * 1e6;
            second_start = middle;
            last = middle;
        } else if self.spec.main_first {
            unsafe { d.queue_submit(s.shared.queue, &main, s.fence) }.unwrap();
            middle = clock.elapsed().as_secs_f64() * 1e6;
            second_start = clock.elapsed().as_secs_f64() * 1e6;
            unsafe { d.queue_submit(q, &[secondary], vk::Fence::null()) }.unwrap();
            last = clock.elapsed().as_secs_f64() * 1e6;
        } else {
            unsafe { d.queue_submit(q, &[secondary], vk::Fence::null()) }.unwrap();
            middle = clock.elapsed().as_secs_f64() * 1e6;
            second_start = clock.elapsed().as_secs_f64() * 1e6;
            unsafe { d.queue_submit(s.shared.queue, &main, s.fence) }.unwrap();
            last = clock.elapsed().as_secs_f64() * 1e6;
        }
        unsafe { d.wait_for_fences(&[s.fence], true, u64::MAX) }.unwrap();
        [
            s.micros(),
            clock.elapsed().as_secs_f64() * 1e6,
            middle,
            second_start - middle,
            last - second_start,
        ]
    }
}

fn specs(work: Work) -> Vec<Spec> {
    let base = |layout| Spec {
        layout,
        binary: false,
        main_first: false,
        narrow_wait: false,
        wide_copy: true,
        copy_groups: 8,
    };
    let mut v = vec![
        base(Layout::Single),
        base(Layout::AuxCopy),
        base(Layout::AuxHit),
    ];
    for layout in [Layout::AuxCopy, Layout::AuxHit] {
        v.push(Spec {
            binary: true,
            ..base(layout)
        });
        if work == Work::Both {
            v.push(Spec {
                main_first: true,
                ..base(layout)
            });
            v.push(Spec {
                narrow_wait: true,
                ..base(layout)
            });
        }
    }
    if work.copy() {
        for layout in [Layout::Single, Layout::AuxCopy, Layout::AuxHit] {
            v.push(Spec {
                wide_copy: false,
                copy_groups: 32,
                ..base(layout)
            });
        }
    }
    v
}

#[test]
#[ignore = "explicit locked idle GPU; queue cost ablations, no model tests"]
fn dual_queue_cost_ablation() {
    let be = backend();
    let device = std::env::var("MOE4ALL_TEST_DEVICE").unwrap();
    let aux = be
        .shared
        .test_aux_compute_family
        .unwrap_or(be.shared.queue_family_index);
    let props = unsafe {
        be.shared
            .instance
            .get_physical_device_properties(be.shared.physical_device)
    };
    let queues = unsafe {
        be.shared
            .instance
            .get_physical_device_queue_family_properties(be.shared.physical_device)
    };
    println!("QUEUE_COST_DEVICE name={:?} driver={} main_family={} aux_family={} main_count={} aux_count={} main_bits={} aux_bits={} period={}", unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }, props.driver_version, be.shared.queue_family_index, aux, queues[be.shared.queue_family_index as usize].queue_count, queues[aux as usize].queue_count, queues[be.shared.queue_family_index as usize].timestamp_valid_bits, queues[aux as usize].timestamp_valid_bits, props.limits.timestamp_period);
    let mut sequence = 0;
    for (fmt, name, ne, ff, dt, rows) in [
        ("q5k", "35b_q5k", 2048, 512, [DType::Q5K; 3], 1),
        (
            "iq2s",
            "flash_iq2s",
            2560,
            640,
            [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
            1,
        ),
        (
            "iq2s",
            "flash_iq2s",
            2560,
            640,
            [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
            4,
        ),
    ] {
        let filter = std::env::var("MOE4ALL_QUEUE_COST_SHAPE").unwrap_or("all".into());
        if filter != "all" && filter != format!("{fmt}-{rows}") {
            continue;
        }
        let mut f = FullLayer::new(&be, name, ne, ff, dt, rows);
        f.input(1, 1.);
        let s = Sync::new(&be);
        let p = selected(&be, &device, fmt, rows);
        let mut payload = Payloads::new(&f, 1);
        payload.update(&mut f, 4, 0);
        let (ref_h, ref_y) = f.reference();
        for work in [Work::Empty, Work::Hit, Work::Copy, Work::Both] {
            let graphs: Vec<_> = specs(work)
                .into_iter()
                .map(|spec| Graph::new(&f, &p, &payload, &s, work, spec, None))
                .collect();
            let originals: Vec<_> =
                if work == Work::Both && be.shared.test_aux_compute_family.is_some() {
                    [Mode::FusedUg, Mode::Auxiliary, Mode::AuxiliaryHit]
                        .into_iter()
                        .map(|m| TaskGraph::new(&f, &p, &payload, &s, m, None))
                        .collect()
                } else {
                    vec![]
                };
            let mut samples = vec![vec![]; graphs.len() + originals.len()];
            for round in 0..40 {
                payload.update(&mut f, 4, 17 + round);
                let mut order: Vec<_> = (0..samples.len())
                    .map(|i| (i + round) % samples.len())
                    .collect();
                if round % 2 == 1 {
                    order.reverse();
                }
                for i in order {
                    if round == 0 {
                        if work.hit() {
                            f.poison();
                        } else if work == Work::Copy {
                            f.f.poison_misses();
                        }
                    }
                    let time = if i < graphs.len() {
                        graphs[i].run(&s, &mut sequence)
                    } else {
                        let (gpu, host) = originals[i - graphs.len()].run(&s, &mut sequence);
                        [gpu, host, 0., 0., 0.]
                    };
                    if round == 0 {
                        if work.hit() {
                            f.check(&ref_h, true, true);
                        }
                        if work == Work::Both {
                            f.check(&ref_y, false, false);
                        }
                        if work.copy() {
                            f.guards();
                        }
                    }
                    if round >= 8 {
                        samples[i].push(time);
                    }
                }
            }
            for (i, sample) in samples.iter().enumerate() {
                let label = if i < graphs.len() {
                    graphs[i].spec.name()
                } else {
                    format!("original-{}", originals[i - graphs.len()].mode.name())
                };
                let paired: Vec<_> = sample
                    .iter()
                    .zip(&samples[0])
                    .map(|(a, b)| a[0] - b[0])
                    .collect();
                println!("QUEUE_COST_RESULT fmt={fmt} rows={rows} work={work:?} mode={label} gpu_us={} host_us={} submit1_us={} submit_gap_us={} submit2_us={} paired_us={} samples={sample:?}", median(sample.iter().map(|v|v[0]).collect()), median(sample.iter().map(|v|v[1]).collect()), median(sample.iter().map(|v|v[2]).collect()), median(sample.iter().map(|v|v[3]).collect()), median(sample.iter().map(|v|v[4]).collect()), median(paired));
            }
            let phases = Arc::new(Phases::new(&be, aux));
            println!(
                "QUEUE_COST_DOMAIN common_domain={} formal_probes=false",
                phases.common_domain
            );
            if !phases.common_domain {
                println!("QUEUE_COST_PHASE_SKIP calibrated timestamp domain unavailable");
                continue;
            }
            // Separate phase probes, no fitted claims about probe-free intervals.
            for spec in specs(work)
                .into_iter()
                .filter(|s| !s.binary && !s.main_first && !s.narrow_wait)
            {
                let graph = Graph::new(&f, &p, &payload, &s, work, spec, Some(phases.clone()));
                for _ in 0..3 {
                    graph.run(&s, &mut sequence);
                }
                let mut phase_samples = vec![];
                for _ in 0..8 {
                    let time = graph.run(&s, &mut sequence);
                    phase_samples.push((time[0], phases.read()));
                }
                if work.hit() {
                    f.check(&ref_h, true, true);
                }
                if work == Work::Both {
                    f.check(&ref_y, false, false);
                }
                println!("QUEUE_COST_PHASE fmt={fmt} rows={rows} work={work:?} mode={} common_domain={} samples={phase_samples:?}", spec.name(), phases.common_domain);
            }
        }
        f.readonly_guards();
    }
}
