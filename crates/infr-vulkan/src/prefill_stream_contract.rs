//! Same production quantized kernels for monolithic and streamed Miss work.
use super::*;
use crate::recorder::prefill_stream::{Policy, State, FLAGS};
use crate::recorder::sdma_expert_unit_common as sd;

struct WavePart {
    hf: [Box<dyn Buffer>; 7],
    table: Box<dyn Buffer>,
}
impl WavePart {
    fn new<const R: usize>(f: &FixtureShape<'_, R, 512, 10>) -> Self {
        let p = Partition::new(f, 0);
        let mut hf = p.hf;
        hf[5] = make(f.be, 6 * 512 * 8);
        hf[6] = make(f.be, 128);
        Self { hf, table: p.table }
    }
    fn partition<const R: usize>(
        &self,
        f: &FixtureShape<'_, R, 512, 10>,
        r: &Recorder<'_>,
        mask: &dyn Buffer,
    ) {
        r.moe_prefill_partition(
            f.counts.as_ref(),
            f.offsets.as_ref(),
            self.table.as_ref(),
            self.hf.each_ref().map(|b| b.as_ref()),
            512,
            0,
            [0, 512, 1024],
            [0; 16],
            NFF,
            Some(mask),
        );
    }
    fn math<const R: usize>(
        &self,
        f: &FixtureShape<'_, R, 512, 10>,
        r: &Recorder<'_>,
        prepare: bool,
        phase: u32,
    ) {
        for role in 0..3 {
            if role == 2 && !prepare {
                r.silu_mul_quant_q8_partition(
                    f.scratch[3].as_ref(),
                    Some(f.scratch[4].as_ref()),
                    f.scratch[5].as_ref(),
                    f.scratch[6].as_ref(),
                    f.scratch[7].as_ref(),
                    self.hf[4].as_ref(),
                    self.hf[6].as_ref(),
                    R * 10,
                    NFF,
                    None,
                    phase,
                    true,
                );
            }
            if role == 1 && !prepare {
                r.suppress_sync(true);
            }
            let (qa, da, sa, out, k, n) = if role == 2 {
                (5, 6, 7, 8, NFF, NE)
            } else {
                (0, 1, 2, 3 + role, NE, NFF)
            };
            r.matmul_mmq_experts_partition(
                f.dtypes[role],
                "stream_unit_math",
                f.scratch[qa].as_ref(),
                f.scratch[da].as_ref(),
                infr_core::tensor::moe_mmq_needs_sact(f.dtypes[role])
                    .then_some(f.scratch[sa].as_ref()),
                0,
                0,
                self.hf[5].as_ref(),
                role * 512 + if phase == 0 { 0 } else { 3 * 512 },
                self.hf[phase as usize * 2].as_ref(),
                self.hf[phase as usize * 2 + 1].as_ref(),
                f.scratch[out].as_ref(),
                R,
                k,
                n,
                512,
                10,
                512,
                Some((self.hf[6].as_ref(), phase, role as u32, prepare)),
            );
            if role == 1 && !prepare {
                r.suppress_sync(false);
            }
        }
    }
}

fn run_rows<const R: usize>(be: &VulkanBackend, dt: [DType; 3], points: &[usize]) {
    if !points
        .iter()
        .any(|&m| sd::paired_case("stream", &format!("{:?}", dt[0]), R, 1, m))
    {
        return;
    }
    let f = FixtureShape::<R, 512, 10>::new(be, dt);
    let reference = record(be, |r| {
        f.prefix(r);
        f.chain(r, 0, 512, f.counts.as_ref(), f.offsets.as_ref());
        f.reduce(r);
        r.publish_host_reads();
    });
    reference.replay().unwrap();
    let want = f.output();
    let pool = crate::native_sdma::Pool::new(be)
        .expect("qualified native SDMA needed by explicit stream unit");
    for &missing in points {
        if !sd::paired_case("stream", &format!("{:?}", dt[0]), R, 1, missing) {
            continue;
        }
        sd::idle();
        println!(
            "STREAM_CASE rows={R} format={:?} missing={missing} epoch={}",
            dt[0],
            sd::epoch()
        );
        let hits = 512 - missing;
        let p = Payload::new(&f, hits);
        let part = WavePart::new(&f);
        let mut header = [0u32; 32];
        header[0] = 1;
        header[1] = (missing * 3) as u32;
        header[6] = missing as u32;
        for e in 0..hits {
            header[16 + e / 32] |= 1 << (e % 32);
        }
        be.upload(p.work.as_ref(), bytemuck::cast_slice(&header))
            .unwrap();
        let cap = std::env::var("MOE4ALL_STREAM_WAVES")
            .ok()
            .map(|v| v.parse::<usize>().unwrap())
            .unwrap_or(8);
        let policies = if R == 256 {
            vec![
                Policy {
                    min_experts: 4,
                    tail_experts: 0,
                    waves: cap,
                },
                Policy {
                    waves: cap,
                    ..Policy::default()
                },
            ]
        } else {
            vec![Policy {
                waves: cap,
                ..Policy::default()
            }]
        };
        let states: Vec<_> = policies
            .iter()
            .map(|&x| State::new(be, x).unwrap())
            .collect();
        let clocks: Vec<_> = (0..=states.len()).map(|_| sd::Clock::new(be)).collect();
        let mut commands = Vec::new();
        for mode in 0..=states.len() {
            let recording = pool.checkout().expect("isolated command leases exhausted");
            let entry = if mode == 0 {
                recording.add(512 * 3)
            } else {
                recording.add_progress(512 * 3)
            }
            .unwrap();
            let command = record(be, |r| {
                // Poisoning, quantization, routing and all kernels match both paths.
                for role in 0..3 {
                    let stride = f.weights[role].len_bytes() / 512;
                    r.zero_bytes(f.weights[role].as_ref(), hits * stride, missing * stride);
                }
                f.prefix(r);
                part.partition(&f, r, p.work.as_ref());
                part.math(&f, r, true, 0);
                r.arena_stream_barrier();
                clocks[mode].mark(r, 0);
                let independent = r.independent_dispatch_scope();
                let stream = if mode == 0 {
                    r.attach_native_recording(recording.clone());
                    entry.prepare(
                        r,
                        p.jobs.as_ref(),
                        0,
                        p.work.device_addr().unwrap() + 4,
                        Some(p.directory.as_ref()),
                        Some(p.spans.as_ref()),
                        1,
                        0,
                    );
                    None
                } else {
                    Some(states[mode - 1].prepare(
                        r,
                        recording.clone(),
                        entry,
                        p.jobs.as_ref(),
                        p.work.as_ref(),
                        p.directory.as_ref(),
                        p.spans.as_ref(),
                        [0, 512, 1024],
                        512,
                    ))
                };
                part.math(&f, r, false, 0);
                drop(independent);
                if let Some(stream) = stream {
                    for wave in 0..stream.state.policy.waves {
                        r.begin_immutable_conditional_at(
                            stream.state.buffer.as_ref(),
                            FLAGS + wave,
                        );
                        stream.collect(r, p.work.as_ref(), Some(part.hf[6].as_ref()), wave);
                        part.partition(&f, r, stream.state.buffer.as_ref());
                        part.math(&f, r, false, 0);
                        r.end_conditional();
                    }
                    entry.wait(r, &recording);
                } else {
                    entry.wait(r, &recording);
                    part.math(&f, r, false, 1);
                }
                f.reduce(r);
                r.publish_host_reads();
                clocks[mode].mark(r, 3);
            });
            command.replay().unwrap();
            assert_eq!(f.output(), want, "stream output differs mode={mode}");
            commands.push(command);
        }
        let smoke = std::env::var("MOE4ALL_STREAM_SMOKE").as_deref() == Ok("1");
        let reps = if smoke { 4 } else { 24 };
        let mut samples = vec![Vec::new(); commands.len()];
        let mut wall = vec![Vec::new(); commands.len()];
        for round in 0..reps + 8 {
            sd::idle();
            for j in 0..commands.len() {
                let mut i = (j + round) % commands.len();
                if round % 2 != 0 {
                    i = commands.len() - 1 - i;
                }
                let start = std::time::Instant::now();
                commands[i].replay().unwrap();
                let elapsed = start.elapsed().as_secs_f64() * 1e6;
                if round >= 8 {
                    samples[i].push(clocks[i].read()[0]);
                    wall[i].push(elapsed);
                }
            }
        }
        for mode in 0..commands.len() {
            commands[mode].replay().unwrap();
            assert_eq!(f.output(), want);
            if mode > 0 {
                let mut meta = vec![0u8; states[mode - 1].buffer.len_bytes()];
                be.download(states[mode - 1].buffer.as_ref(), &mut meta)
                    .unwrap();
                let v: &[u32] = bytemuck::cast_slice(&meta);
                assert_eq!(v[6], 0);
                assert_eq!(v[1], missing as u32);
                assert_eq!(v[2], missing as u32);
                println!(
                    "STREAM_META rows={R} missing={missing} mode={mode} waves={} last_wave={}",
                    v[3], v[4]
                );
            }
            println!("STREAM_RESULT rows={R} format={:?} missing={missing} mode={mode} samples={:?} host_wall={:?}",dt[0],samples[mode],wall[mode]);
        }
        if std::env::var("MOE4ALL_STREAM_FORCE_FALLBACK").as_deref() == Ok("1") {
            be.shared.native_sdma.disable();
            commands[1].replay().unwrap();
            assert_eq!(
                f.output(),
                want,
                "CU prearm fallback must retain all expert outputs"
            );
            println!("STREAM_FALLBACK exact=true rows={R} missing={missing}");
        }
        f.check_guard();
    }
}

#[test]
#[ignore = "locked Native SDMA Prefill module experiment"]
fn prefill_stream_experts() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev =
        Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap_or_else(|_| "Vulkan0".into()));
    cfg.paging.prefill_hit_first = true;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    be.init_unified_vram(256 * 1024 * 1024).unwrap();
    let smoke = std::env::var("MOE4ALL_STREAM_SMOKE").as_deref() == Ok("1");
    let formats = if smoke {
        vec![[DType::Iq2S, DType::Iq2S, DType::Iq4Nl]]
    } else {
        vec![
            [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
            [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
        ]
    };
    for dt in formats {
        run_rows::<256>(&be, dt, if smoke { &[64] } else { &[0, 64, 256, 512] });
        if !smoke {
            run_rows::<512>(&be, dt, &[256]);
            run_rows::<1024>(&be, dt, &[256]);
        }
    }
}

#[test]
#[ignore = "locked GPU producer fault test; no DMA command is submitted"]
fn prefill_stream_busy_generation_preserves_image() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    be.init_unified_vram(32 * 1024 * 1024).unwrap();
    let alloc = |words: &[u32]| {
        let buffer = make(&be, words.len() * 4);
        be.upload(buffer.as_ref(), bytemuck::cast_slice(words))
            .unwrap();
        buffer
    };
    let image = [0xa55aa55au32; 32];
    let mut busy = [0u32; 64];
    busy[0] = 1;
    busy[2] = 1;
    let mut header = [0u32; 32];
    header[0] = 1;
    let root = alloc(&image);
    let control = alloc(&busy);
    let jobs = alloc(&[0; 8]);
    let work = alloc(&header);
    let directory = alloc(&[0; 4]);
    let spans = alloc(&[0; 4]);
    let flags = alloc(&[1, 0, 0, 0]);
    let state = alloc(&[0; 576]);
    let pair = |lo: u32, hi: u32| u64::from(lo) | (u64::from(hi) << 32);
    let pc = [
        root.device_addr().unwrap(),
        control.device_addr().unwrap(),
        jobs.device_addr().unwrap(),
        work.device_addr().unwrap(),
        directory.device_addr().unwrap(),
        spans.device_addr().unwrap(),
        flags.device_addr().unwrap(),
        state.device_addr().unwrap(),
        pair(1, 0),
        pair(7, 1),
        pair(0, 4),
        pair(8, 4),
        pair(4, 32),
        pair(64, 8),
    ];
    let r = be.recorder().unwrap();
    let kernel = r.kernel(
        "native_sdma_progress",
        crate::gemm::native_sdma_progress_spv(),
        0,
        112,
    );
    // Standalone buffers, no attach_native_recording: this exercises the GPU
    // producer's busy-generation timeout without an active DMA engine or stale IB.
    r.dispatch(kernel, &[], 0, bytemuck::cast_slice(&pc), 1);
    r.publish_host_reads();
    r.finish().unwrap();
    let read = |buffer: &dyn Buffer| {
        let mut words = vec![0u32; buffer.len_bytes() / 4];
        be.download(buffer, bytemuck::cast_slice_mut(&mut words))
            .unwrap();
        words
    };
    for (buffer, expected) in [
        (root.as_ref(), image.as_slice()),
        (control.as_ref(), busy.as_slice()),
    ] {
        let actual = read(buffer);
        assert_eq!(&actual[..expected.len()], expected);
        assert!(
            actual[expected.len()..]
                .iter()
                .all(|&word| word == 0xa5a5a5a5),
            "producer wrote beyond its image"
        );
    }
    assert_eq!(read(work.as_ref())[0], 3);
    assert_ne!(read(flags.as_ref())[1] & 32, 0);
    assert_eq!(read(state.as_ref())[0], 0);
    println!("STREAM_BUSY rejected=true live_image_untouched=true no_dma_submitted=true");
}
