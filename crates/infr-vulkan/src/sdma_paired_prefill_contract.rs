//! Same MMQ math and physical sources; independent transfer and Down factors.
use super::*;
use crate::recorder::sdma_expert_unit_common as sd;

// Test verification only: CPU reads of mapped device-local BDA blocks can be
// tens of MiB/s over ReBAR. Use cached readback without touching measured math.
fn cached_read(be: &VulkanBackend, b: &dyn Buffer, len: usize) -> Vec<u8> {
    let src = as_vk_buf(b).unwrap();
    let staging = be
        .make_buf(
            len,
            gpu_allocator::MemoryLocation::GpuToCpu,
            "paired_unit_readback",
        )
        .unwrap();
    let shared = be.shared.clone();
    be.one_shot(|cmd| unsafe {
        shared.device.cmd_copy_buffer(
            cmd,
            src.buffer,
            staging.buffer,
            &[vk::BufferCopy::default()
                .src_offset(src.sub_offset as u64)
                .size(len as u64)],
        );
    })
    .unwrap();
    let mut bytes = vec![0; len];
    be.download(&staging, &mut bytes).unwrap();
    bytes
}
fn check<const R: usize, const E: usize, const U: usize>(
    f: &FixtureShape<'_, R, E, U>,
    shared: &Shared,
    want: &[u8],
) {
    assert_eq!(
        cached_read(f.be, shared.output.as_ref(), R * NE * 4),
        want,
        "paired Prefill output differs"
    );
    for b in f
        .scratch
        .iter()
        .chain([
            &f.counts,
            &f.offsets,
            &f.fill,
            &f.bucket_rows,
            &f.bucket_wts,
            &f.inv,
            &f.dst,
        ])
        .chain(shared.scratch.iter())
        .chain([&shared.gate, &shared.output])
    {
        let mut tail = [0u8; GUARD];
        f.be.download_range(b.as_ref(), b.len_bytes() - GUARD, &mut tail)
            .unwrap();
        assert!(tail.iter().all(|&x| x == 0xa5));
    }
}
fn verify_weights<const R: usize, const E: usize, const U: usize>(
    f: &FixtureShape<'_, R, E, U>,
    original: &[Vec<u8>; 3],
) {
    for (b, want) in f.weights.iter().zip(original) {
        assert_eq!(&cached_read(f.be, b.as_ref(), want.len()), want);
    }
}

fn rows<const R: usize>(be: &VulkanBackend, dt: [DType; 3]) {
    const E: usize = 512;
    const U: usize = 10;
    let fmt = format!("{:?}", dt[0]);
    let points = [0, 32, 64, 128, 192, 256, 384, 512];
    if !points
        .iter()
        .any(|&m| sd::paired_case("prefill", &fmt, R, 1, m))
    {
        return;
    }
    sd::idle();
    let f = FixtureShape::<R, E, U>::new(be, dt);
    let shared = Shared::new(&f);
    let bridge = sd::Bridge::new(be, E * 3, 4, 1);
    let original: [Vec<u8>; 3] =
        std::array::from_fn(|role| bank_bytes_count(dt[role], 70 + role as u32 * 1000, E));
    let ids: Vec<u32> = (0..R * U).map(|i| (i % E) as u32).collect();
    be.upload(f.ids.as_ref(), bytemuck::cast_slice(&ids))
        .unwrap();
    let reference = record(be, |r| {
        f.prefix(r);
        shared.prefix(&f, r);
        f.chain(r, 0, E, f.counts.as_ref(), f.offsets.as_ref());
        shared.gu::<R>(r);
        shared.post::<R>(r);
        f.reduce(r);
        shared.merge(&f, r);
        publish(r);
    });
    reference.replay().unwrap();
    let want = shared.read::<R>(be);
    // Full-size rotating host banks, reused across cases. Subset only the job
    // list; never regenerate/upload source data between paired samples.
    let mut payloads = [Payload::new(&f, 0), Payload::new(&f, 0)];
    let jobs: Vec<Vec<u32>> = payloads
        .iter()
        .map(|p| {
            let mut b = vec![0u8; p.jobs.len_bytes()];
            be.download(p.jobs.as_ref(), &mut b).unwrap();
            bytemuck::cast_slice::<u8, u32>(&b).to_vec()
        })
        .collect();
    let specs = [(2048, 256), (4096, 256), (8192, 256), (4096, 64)];
    for missing in points {
        if !sd::paired_case("prefill", &fmt, R, 1, missing) {
            continue;
        }
        sd::idle();
        let hits = E - missing;
        let bytes = original
            .iter()
            .map(|v| v.len() / E * missing)
            .sum::<usize>();
        println!("PAIR_CASE_START kind=prefill format={fmt} rows={R} cohorts=1 missing={missing} unique_missing={missing} bytes={bytes} epoch={}",sd::epoch());
        for (i, p) in payloads.iter_mut().enumerate() {
            let words: Vec<u32> = jobs[i]
                .chunks_exact(8)
                .filter(|w| w[5] as usize % E >= hits)
                .flatten()
                .copied()
                .collect();
            let mut work = [0u32; 32];
            work[0] = 1;
            work[1] = (missing * 3) as u32;
            be.upload(p.work.as_ref(), bytemuck::cast_slice(&work))
                .unwrap();
            if !words.is_empty() {
                be.upload(p.jobs.as_ref(), bytemuck::cast_slice(&words))
                    .unwrap();
            }
            p.bytes = bytes;
        }
        let part = Partition::new(&f, hits);
        // 0..4 CU/GU; 4 SDMA/GU; 5 SDMA/full; 6 serial;
        // 7/8 compute alone GU/full; 9/10 Hit GU/full; 11 SDMA copy;
        // 12..16 matching CU copies alone; 16 publishes SDMA ready before Hit.
        let clocks: Vec<_> = (0..17).map(|_| sd::Clock::new(be)).collect();
        let tapes: Vec<Vec<_>> = (0..17)
            .map(|recipe| {
                let mode = if recipe == 16 { 5 } else { recipe };
                payloads
                    .iter()
                    .map(|p| {
                        record(be, |r| {
                            clocks[recipe].mark(r, 0);
                            // Poisoning is a correctness check, not a model operator. All
                            // complete schedules pay the identical prefix; isolated probes
                            // reuse already prepared quantization and expert buckets.
                            if mode <= 6 {
                                part.prefix(&f, r);
                                shared.prefix(&f, r);
                            }
                            boundary(r, false);
                            let scope = r.independent_dispatch_scope();
                            if mode < 4 || mode >= 12 {
                                let v = if mode < 4 { mode } else { mode - 12 };
                                cu(
                                    r,
                                    p,
                                    Spec {
                                        mode: Mode::CuGu,
                                        threads: specs[v].0,
                                        local: specs[v].1,
                                    },
                                    None,
                                );
                            }
                            if matches!(mode, 4..=6 | 11) {
                                bridge.prepare(
                                    r,
                                    p.jobs.as_ref(),
                                    p.work.device_addr().unwrap() + 4,
                                    Some(p.directory.as_ref()),
                                    Some(p.spans.as_ref()),
                                );
                                if recipe == 16 {
                                    r.global_barrier();
                                }
                                if mode == 6 || mode == 11 {
                                    bridge.join(r);
                                }
                            }
                            if mode <= 10 {
                                hit_gu(&f, &part, &shared, r);
                                if matches!(mode, 5 | 6 | 8 | 10) {
                                    part.post(&f, r, false);
                                    shared.post::<R>(r);
                                }
                                if mode == 4 || mode == 5 {
                                    bridge.join(r);
                                }
                            }
                            drop(scope);
                            if mode < 4 {
                                p.join(r, false);
                            }
                            if mode <= 8 {
                                let full = matches!(mode, 5 | 6 | 8);
                                part.tail(&f, r, full);
                                if !full {
                                    shared.post::<R>(r);
                                }
                                shared.merge(&f, r);
                            }
                            publish(r);
                            clocks[recipe].mark(r, 3);
                        })
                    })
                    .collect()
            })
            .collect();
        // Execute and verify every complete implementation before timing.
        for mode in (0..7).chain(std::iter::once(16)) {
            if mode >= 4 {
                bridge.start();
            }
            tapes[mode][0].replay().unwrap();
            if mode >= 4 {
                let (n, b, _) = bridge.finish();
                assert_eq!(n as usize, missing * 3);
                assert_eq!(b as usize, bytes);
            }
            check(&f, &shared, &want);
        }
        verify_weights(&f, &original);
        let samples = sd::paired(17, 2, |mode, frame| {
            let start = Instant::now();
            let native = matches!(mode, 4..=6 | 11 | 16);
            if native {
                bridge.start();
            }
            tapes[mode][frame].replay().unwrap();
            let dma = if native { bridge.finish().2 } else { 0. };
            let wall = start.elapsed().as_secs_f64() * 1e6;
            [clocks[mode].read()[0], dma, wall]
        });
        for (mode, sample) in samples.iter().enumerate() {
            if sample.is_empty() {
                continue;
            }
            let name = match mode {
                0..=3 => format!("cu_gu_{mode}"),
                4 => "sdma_gu".into(),
                5 => "sdma_full".into(),
                6 => "sdma_serial".into(),
                7 => "compute_gu".into(),
                8 => "compute_full".into(),
                9 => "hit_gu".into(),
                10 => "hit_full".into(),
                11 => "copy_sdma".into(),
                16 => "sdma_full_ready_first".into(),
                _ => format!("copy_cu_{}", mode - 12),
            };
            println!("PAIR_RESULT kind=prefill format={fmt} rows={R} cohorts=1 missing={missing} mode={name} samples={sample:?}");
        }
        verify_weights(&f, &original);
        let stage = sd::Stages::new(be);
        let diagnostics: Vec<_> = (0..4)
            .map(|d| {
                record(be, |r| {
                    stage.mark(r, 0);
                    boundary(r, false);
                    let scope = r.independent_dispatch_scope();
                    let p = &payloads[0];
                    if d % 2 == 1 {
                        bridge.prepare(
                            r,
                            p.jobs.as_ref(),
                            p.work.device_addr().unwrap() + 4,
                            Some(p.directory.as_ref()),
                            Some(p.spans.as_ref()),
                        );
                    }
                    stage.mark(r, 1);
                    hit_gu(&f, &part, &shared, r);
                    stage.mark(r, 2);
                    if d < 2 {
                        part.post(&f, r, false);
                        shared.post::<R>(r);
                    }
                    stage.mark(r, 3);
                    if d % 2 == 1 {
                        bridge.join(r);
                    }
                    stage.mark(r, 4);
                    drop(scope);
                    part.tail(&f, r, d < 2);
                    if d >= 2 {
                        shared.post::<R>(r);
                    }
                    shared.merge(&f, r);
                    publish(r);
                    stage.mark(r, 5);
                })
            })
            .collect();
        let mut detail = vec![vec![]; 4];
        for round in 0..16 {
            sd::idle();
            for j in 0..4 {
                let d = (j + round) % 4;
                if d % 2 == 1 {
                    bridge.start();
                }
                diagnostics[d].replay().unwrap();
                let dma = if d % 2 == 1 { bridge.finish().2 } else { 0. };
                if round >= 4 {
                    let mut s = stage.read(6);
                    s.push(dma);
                    detail[d].push(s);
                }
            }
        }
        for (d, s) in detail.iter().enumerate() {
            println!("PAIR_STAGE kind=prefill format={fmt} rows={R} cohorts=1 missing={missing} mode={d} samples={s:?}");
        }
        println!("PAIR_CASE_END epoch={}", sd::epoch());
    }
}
#[test]
#[ignore = "explicit idle GPU; paired Prefill expert units only"]
fn sdma_paired_prefill() {
    if !sd::enabled("prefill") {
        return;
    }
    sd::idle();
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    be.init_unified_vram(256 * 1024 * 1024).unwrap();
    for dt in [
        [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
        [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
    ] {
        rows::<256>(&be, dt);
        rows::<512>(&be, dt);
        rows::<1024>(&be, dt);
    }
}
