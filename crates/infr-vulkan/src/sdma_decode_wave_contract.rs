//! One prerecorded complete-expert checkpoint, one nonblocking GPU snapshot.
//! Same production MR2/compact Down/Q8 Shared math in every schedule.
use super::*;
use crate::recorder::sdma_expert_unit_common as sd;

struct Math {
    routed: [Box<dyn Buffer>; 4],
    shared: [Box<dyn Buffer>; 3],
    sum: Box<dyn Buffer>,
}
impl Math {
    fn new(f: &FullLayer<'_>) -> Self {
        let a = &f.f;
        Self {
            routed: [
                raw(a.be, a.rows * U * a.ff * 4),
                raw(a.be, a.rows * U * a.ff * 4),
                raw(a.be, a.rows * U * a.ff * 4),
                raw(a.be, a.rows * U * a.ne * 4),
            ],
            shared: [
                raw(a.be, a.rows * 2 * a.ff * 4),
                raw(a.be, a.rows * a.ff * 4),
                raw(a.be, a.rows * a.ne * 4),
            ],
            sum: raw(a.be, a.rows * a.ne * 4),
        }
    }
    fn routed(&self, f: &FullLayer<'_>, r: &Recorder<'_>, bank: u32, groups: Option<&dyn Buffer>) {
        let a = &f.f;
        for role in 0..3 {
            if role == 2 {
                if bank == 0 {
                    r.silu_mul(
                        self.routed[0].as_ref(),
                        self.routed[1].as_ref(),
                        self.routed[2].as_ref(),
                        a.rows * U * a.ff,
                        None,
                    );
                } else {
                    r.gpu_resident_silu_bank(
                        self.routed[0].as_ref(),
                        self.routed[1].as_ref(),
                        a.ids.as_ref(),
                        self.routed[2].as_ref(),
                        [a.rows as u32, U as u32, U as u32, a.ff as u32],
                        bank == 2,
                    );
                }
            }
            let (x, y, k, n) = if role == 2 {
                (self.routed[2].as_ref(), self.routed[3].as_ref(), a.ff, a.ne)
            } else {
                (a.x.as_ref(), self.routed[role].as_ref(), a.ne, a.ff)
            };
            let nr = crate::recorder::expert_groups::selected_nr(a.dt[role], a.rows, role == 2);
            if let Some(groups) = groups {
                let nr = nr.expect("qualified mapped projection");
                let grid = if r.be.use_expert_grid_buffer(k, n, a.rows) {
                    match a.dt[role] {
                        DType::Iq2S => r.be.iq2s_grid.as_ref(),
                        DType::Iq3S => r.be.iq3s_grid.as_ref(),
                        _ => None,
                    }
                } else {
                    None
                };
                let short = role == 2 && a.dt[role] == DType::Iq4Nl && k <= 1024;
                let fmt = match a.dt[role] {
                    DType::Iq2S => "iq2s",
                    DType::Iq3S => "iq3s",
                    DType::Iq4Nl => "iq4nl",
                    DType::Q5K => "q5k",
                    _ => unreachable!(),
                };
                let name = format!(
                    "map_{fmt}_nr{nr}{}{}",
                    if short { "_compact" } else { "" },
                    if grid.is_some() { "_buffer" } else { "" }
                );
                let root = std::path::PathBuf::from(
                    std::env::var_os("MOE4ALL_WAVE_SPV_DIR").expect("mapped wave SPVs"),
                );
                let bytes = std::fs::read(root.join(format!("{name}.spv"))).unwrap();
                let words: Vec<_> = bytes
                    .chunks_exact(4)
                    .map(|v| u32::from_le_bytes(v.try_into().unwrap()))
                    .collect();
                let name = Box::leak(name.into_boxed_str());
                let kernel = r.be.kernel_sg(name, &words, 5, 44, 32);
                let address = groups.device_addr().unwrap();
                let pc = [
                    k as u32,
                    n as u32,
                    U as u32,
                    (role * a.experts) as u32,
                    (role == 2) as u32,
                    a.rows as u32,
                    address as u32,
                    (address >> 32) as u32,
                    0,
                    255,
                    bank,
                ];
                let args = Recorder::vk_of(groups);
                r.dispatch_indirect(
                    kernel,
                    &[
                        Recorder::vkb(grid.map_or(x, |v| v.as_ref())),
                        Recorder::vkb(x),
                        Recorder::vkb(a.ids.as_ref()),
                        Recorder::vkb(a.lut.as_ref()),
                        Recorder::vkb(y),
                    ],
                    1,
                    bytemuck::cast_slice(&pc),
                    args.buffer,
                    (args.sub_offset + (1 + role * 3) * 4) as u64,
                );
                continue;
            }
            if nr.is_some_and(|nr| {
                r.linear_native_id_grouped(
                    a.dt[role],
                    a.lut.as_ref(),
                    role * a.experts,
                    a.ids.as_ref(),
                    U,
                    x,
                    role == 2,
                    y,
                    k,
                    n,
                    a.rows,
                    255,
                    bank,
                    nr,
                )
            }) {
                continue;
            }
            r.linear_native_id_multi_paged(
                a.dt[role],
                0,
                0,
                a.lut.as_ref(),
                a.ids.as_ref(),
                U,
                role * a.experts,
                x,
                role == 2,
                y,
                k,
                n,
                a.rows,
                255,
                bank,
            );
        }
    }
    fn shared(&self, f: &FullLayer<'_>, r: &Recorder<'_>) {
        let a = &f.f;
        r.linear_q8_pair_mrow(
            f.shared[0].as_ref(),
            f.shared[1].as_ref(),
            a.x.as_ref(),
            self.shared[0].as_ref(),
            a.rows,
            a.ne,
            a.ff,
        );
        r.silu_mul_fused(
            self.shared[0].as_ref(),
            self.shared[1].as_ref(),
            a.rows,
            a.ff,
            None,
        );
        r.linear_native_mrow(
            DType::Q8_0,
            f.shared[2].as_ref(),
            0,
            self.shared[1].as_ref(),
            self.shared[2].as_ref(),
            a.rows,
            a.ff,
            a.ne,
        );
    }
    fn merge(&self, f: &FullLayer<'_>, r: &Recorder<'_>) {
        let a = &f.f;
        r.zero_bytes(self.sum.as_ref(), 0, a.rows * a.ne * 4);
        r.moe_accumulate(
            self.routed[3].as_ref(),
            a.wts.as_ref(),
            self.sum.as_ref(),
            a.ne,
            U,
            a.rows,
            false,
        );
        r.moe_shared_expert_add(
            self.sum.as_ref(),
            self.shared[2].as_ref(),
            f.gate.as_ref(),
            a.out.as_ref(),
            a.rows,
            a.ne,
        );
    }
    fn guards(&self, be: &VulkanBackend) {
        for b in self.routed.iter().chain(&self.shared).chain([&self.sum]) {
            let v = fetch(be, b.as_ref());
            assert!(v[v.len() - G..].iter().all(|&x| x == 0xa5));
        }
    }
}

fn collect(
    r: &Recorder<'_>,
    entry: crate::native_sdma::Entry,
    state: &dyn Buffer,
    ids: &dyn Buffer,
    groups: Option<&dyn Buffer>,
    rows: usize,
    phase: u32,
) {
    r.arena_stream_barrier();
    if let Some(groups) = groups {
        let b = Recorder::vk_of(groups);
        let barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ | vk::AccessFlags::SHADER_READ)
            .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(b.buffer)
            .offset(b.sub_offset as u64)
            .size(groups.len_bytes() as u64);
        unsafe {
            r.be.shared.device.cmd_pipeline_barrier(
                r.cmd,
                vk::PipelineStageFlags::DRAW_INDIRECT | vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &[],
                &[barrier],
                &[],
            );
        }
    }
    let k = r.kernel(
        "decode_stream_collect",
        crate::gemm::decode_stream_collect_spv(),
        0,
        56,
    );
    let pc = [
        entry.control(),
        entry.flag(),
        state.device_addr().unwrap(),
        ids.device_addr().unwrap(),
        groups.and_then(Buffer::device_addr).unwrap_or(0),
        rows as u64 | ((U as u64) << 32),
        phase as u64,
    ];
    r.dispatch(k, &[], 0, bytemuck::cast_slice(&pc), 1);
    r.arena_stream_barrier();
    if let Some(groups) = groups {
        let b = Recorder::vk_of(groups);
        let barrier = vk::BufferMemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags::INDIRECT_COMMAND_READ)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .buffer(b.buffer)
            .offset(b.sub_offset as u64)
            .size(10 * 4);
        unsafe {
            r.be.shared.device.cmd_pipeline_barrier(
                r.cmd,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::DRAW_INDIRECT,
                vk::DependencyFlags::empty(),
                &[],
                &[barrier],
                &[],
            );
        }
    }
}

#[test]
#[ignore = "explicit locked idle GPU, one early Decode Miss wave, no whole model"]
fn sdma_decode_one_wave() {
    if !sd::enabled("decode_wave") {
        return;
    }
    let be = backend();
    be.init_unified_vram(256 * 1024 * 1024).unwrap();
    for (fmt, ne, ff, dt) in [
        ("iq2s", 2560, 640, [DType::Iq2S, DType::Iq2S, DType::Iq4Nl]),
        ("iq3s", 2560, 640, [DType::Iq3S, DType::Iq3S, DType::Iq4Nl]),
        ("q5k", 2048, 512, [DType::Q5K; 3]),
    ] {
        for (rows, cohorts) in [(2, 2), (4, 4), (4, 1)] {
            let points: Vec<usize> = if fmt == "q5k" {
                vec![1, 2, 4]
            } else {
                vec![0, 1, 2, 3, 4, 6]
            };
            if !points
                .iter()
                .any(|&m| sd::paired_case("wave", fmt, rows, cohorts, m))
            {
                continue;
            }
            let mut f = FullLayer::with_cohorts(&be, fmt, ne, ff, dt, rows, cohorts);
            f.input(1, 1.0);
            let math = Math::new(&f);
            let mut payload = Payloads::new(&f, f.f.frames);
            let pools: Vec<_> = (0..3)
                .map(|_| crate::native_sdma::Pool::new(&be).expect("Native SDMA required"))
                .collect();
            let work = data(&be, &[0u32; 32]);
            let mut group_words = vec![0u32; 13 + 2 * 128];
            for role in 0..3 {
                let nr = crate::recorder::expert_groups::selected_nr(dt[role], rows, role == 2)
                    .unwrap() as usize;
                group_words[10 + role] = (if role == 2 { ne } else { ff }).div_ceil(nr) as u32;
            }
            let groups = data(&be, &group_words);
            let states: Vec<_> = (0..5)
                .map(|_| {
                    let b = be.alloc_mapped_arena_bda((64 + 512) * 4 + G).unwrap().0;
                    be.upload(b.as_ref(), &vec![0u8; (64 + 512) * 4]).unwrap();
                    be.upload(b.as_ref(), &vec![0xa5u8; (64 + 512) * 4 + G])
                        .unwrap();
                    b
                })
                .collect();
            // Only diagnostics are read by CPU after the normal execution fence.
            let state_read = |mode: usize, word: usize| unsafe {
                states[mode]
                    .as_any()
                    .downcast_ref::<crate::VkBuffer>()
                    .unwrap()
                    .mapped_ptr()
                    .unwrap()
                    .cast::<u32>()
                    .add(word)
                    .read_volatile()
            };
            let clocks: Vec<_> = (0..5).map(|_| sd::Clock::new(&be)).collect();
            let stages: Vec<_> = (0..5)
                .map(|_| {
                    (std::env::var("MOE4ALL_WAVE_DETAIL").as_deref() == Ok("1"))
                        .then(|| sd::Stages::new(&be))
                })
                .collect();
            let leases: Vec<_> = (0..5)
                .map(|mode| pools[mode / 2].checkout().unwrap())
                .collect();
            let entries: Vec<_> = (0..5)
                .map(|mode| {
                    if mode == 0 || mode == 4 {
                        leases[mode].add(rows * U * 3)
                    } else {
                        leases[mode].add_progress(rows * U * 3)
                    }
                    .unwrap()
                })
                .collect();
            let tapes: Vec<Vec<_>> = (0..5)
                .map(|mode| {
                    payload
                        .jobs
                        .iter()
                        .map(|jobs| {
                            record(&be, |r| {
                                let entry = entries[mode];
                                // Restore identical masks inside timed work. Wave schedules build
                                // their member tables only when each actual wave becomes ready.
                                clocks[mode].mark(r, 0);
                                collect(
                                    r,
                                    entry,
                                    states[mode].as_ref(),
                                    f.f.ids.as_ref(),
                                    if mode == 4 {
                                        Some(groups.as_ref())
                                    } else {
                                        None
                                    },
                                    rows,
                                    2,
                                );
                                if let Some(s) = &stages[mode] {
                                    s.mark(r, 0);
                                }
                                let scope = r.independent_dispatch_scope();
                                r.attach_native_recording(leases[mode].clone());
                                if mode == 0 || mode == 4 {
                                    entry.prepare(
                                        r,
                                        jobs.as_ref(),
                                        0,
                                        work.device_addr().unwrap() + 4,
                                        None,
                                        None,
                                        0,
                                        0,
                                    );
                                } else {
                                    let cut = if mode == 3 { 4 } else { 2 };
                                    entry.prepare_expert_progress(
                                        r,
                                        jobs.as_ref(),
                                        work.as_ref(),
                                        None,
                                        states[mode].as_ref(),
                                        [0, f.f.experts as u32, 2 * f.f.experts as u32],
                                        f.f.experts,
                                        2,
                                        0x80000000 | cut,
                                    );
                                }
                                if let Some(s) = &stages[mode] {
                                    s.mark(r, 1);
                                }
                                math.routed(&f, r, 1, None);
                                math.shared(&f, r);
                                drop(scope);
                                if let Some(s) = &stages[mode] {
                                    s.mark(r, 2);
                                }
                                if mode == 2 || mode == 3 {
                                    collect(
                                        r,
                                        entry,
                                        states[mode].as_ref(),
                                        f.f.ids.as_ref(),
                                        Some(groups.as_ref()),
                                        rows,
                                        0,
                                    );
                                    if let Some(s) = &stages[mode] {
                                        s.mark(r, 3);
                                    }
                                    r.begin_immutable_conditional_at(states[mode].as_ref(), 32);
                                    math.routed(&f, r, 2, Some(groups.as_ref()));
                                    r.end_conditional();
                                } else if let Some(s) = &stages[mode] {
                                    s.mark(r, 3);
                                }
                                if let Some(s) = &stages[mode] {
                                    s.mark(r, 4);
                                }
                                entry.wait(r, &leases[mode]);
                                if let Some(s) = &stages[mode] {
                                    s.mark(r, 5);
                                }
                                if mode == 2 || mode == 3 {
                                    collect(
                                        r,
                                        entry,
                                        states[mode].as_ref(),
                                        f.f.ids.as_ref(),
                                        Some(groups.as_ref()),
                                        rows,
                                        1,
                                    );
                                    r.begin_immutable_conditional_at(states[mode].as_ref(), 33);
                                    math.routed(&f, r, 2, Some(groups.as_ref()));
                                    r.end_conditional();
                                } else {
                                    math.routed(
                                        &f,
                                        r,
                                        2,
                                        if mode == 4 {
                                            Some(groups.as_ref())
                                        } else {
                                            None
                                        },
                                    );
                                }
                                if let Some(s) = &stages[mode] {
                                    s.mark(r, 6);
                                }
                                math.merge(&f, r);
                                r.publish_host_reads();
                                clocks[mode].mark(r, 3);
                                if let Some(s) = &stages[mode] {
                                    s.mark(r, 7);
                                }
                            })
                        })
                        .collect()
                })
                .collect();
            for missing in points {
                if !sd::paired_case("wave", fmt, rows, cohorts, missing) {
                    continue;
                }
                println!("WAVE_CASE format={fmt} rows={rows} cohorts={cohorts} missing={missing} unique_missing={}",missing*cohorts);
                payload.update(&mut f, missing, 0);
                let mut header = [0u32; 32];
                header[0] = 1;
                header[1] = (missing * cohorts * 3) as u32;
                header[6] = (missing * cohorts) as u32;
                be.upload(work.as_ref(), bytemuck::cast_slice(&header))
                    .unwrap();
                let (_, want) = f.reference();
                let oracle = record(&be, |r| {
                    math.routed(&f, r, 0, None);
                    math.shared(&f, r);
                    math.merge(&f, r);
                    r.publish_host_reads();
                });
                oracle.replay().unwrap();
                f.check(&want, false, false);
                let mut expected = None;
                for mode in 0..5 {
                    f.poison();
                    tapes[mode][0].replay().unwrap();
                    f.check(&want, false, false);
                    f.guards();
                    math.guards(&be);
                    let got = fetch(&be, f.f.out.as_ref());
                    if let Some(ref a) = expected {
                        assert_eq!(a, &got, "wave schedule changed output");
                    } else {
                        expected = Some(got);
                    }
                }
                let mut ready = [0usize; 5];
                let mut early_assignments = [0u64; 5];
                let mut total_replays = [0usize; 5];
                let mut snapshot_ready: Vec<std::collections::BTreeMap<u32, usize>> =
                    (0..5).map(|_| Default::default()).collect();
                let samples = sd::paired(5, f.f.frames, |mode, frame| {
                    let t = Instant::now();
                    tapes[mode][frame].replay().unwrap();
                    let wall = t.elapsed().as_secs_f64() * 1e6;
                    total_replays[mode] += 1;
                    if mode == 2 || mode == 3 {
                        let n = state_read(mode, 2);
                        ready[mode] += usize::from(n != 0);
                        early_assignments[mode] += u64::from(n);
                        *snapshot_ready[mode].entry(state_read(mode, 5)).or_default() += 1;
                    }
                    [clocks[mode].read()[0], 0.0, wall]
                });
                for (mode, samples) in samples.iter().enumerate() {
                    println!("WAVE_RESULT {{\"format\":\"{fmt}\",\"rows\":{rows},\"cohorts\":{cohorts},\"missing_per_cohort\":{missing},\"unique_missing\":{},\"bytes\":{},\"mode\":{mode},\"early_replays\":{},\"total_replays\":{},\"early_experts\":{},\"snapshot_ready\":{:?},\"samples\":{samples:?}}}",missing*cohorts,missing*cohorts*f.f.strides.iter().sum::<usize>(),ready[mode],total_replays[mode],early_assignments[mode],snapshot_ready[mode].iter().map(|(a,b)|[*a as usize,*b]).collect::<Vec<_>>());
                    if let Some(s) = &stages[mode] {
                        println!("WAVE_STAGE format={fmt} rows={rows} cohorts={cohorts} unique_missing={} mode={mode} times={:?}",missing*cohorts,s.read(8));
                    }
                }
                f.guards();
                math.guards(&be);
            }
            f.readonly_guards();
        }
    }
}
