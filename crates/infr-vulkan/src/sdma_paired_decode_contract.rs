//! Fresh paired expert units. No production runtime callers.
use super::*;
use crate::recorder::sdma_expert_unit_common as sd;

fn copy_kernel(be: &VulkanBackend, variant: usize) -> ComputeKernel {
    if variant < 4 {
        let big = variant < 2;
        be.kernel_sg(
            if big {
                "paired_copy1024"
            } else {
                "paired_copy256"
            },
            crate::gemm::gpu_resident_copy_payload_spv(big),
            2,
            4,
            32,
        )
    } else {
        let root = std::path::PathBuf::from(std::env::var_os("MOE4ALL_SDMA_UNIT_DIR").unwrap());
        let bytes = std::fs::read(root.join("copy-compute-ilp4.spv")).unwrap();
        let words: Vec<_> = bytes
            .chunks_exact(4)
            .map(|x| u32::from_le_bytes(x.try_into().unwrap()))
            .collect();
        be.kernel_sg("paired_copy_ilp4", &words, 2, 4, 32)
    }
}
fn copy(r: &Recorder<'_>, f: &FullLayer<'_>, jobs: &dyn Buffer, k: ComputeKernel, v: usize) {
    let local = if v < 2 { 1024 } else { 256 };
    let threads = if v % 2 == 0 { 4096 } else { 8192 };
    r.dispatch(
        k,
        &[Recorder::vkb(f.f.journal.as_ref()), Recorder::vkb(jobs)],
        0,
        bytemuck::bytes_of(&0u32),
        threads / local,
    );
}

#[test]
#[ignore = "explicit idle GPU; paired decode expert units only"]
fn sdma_paired_decode() {
    if !sd::enabled("decode") {
        return;
    }
    sd::idle();
    let be = backend();
    let dev = std::env::var("MOE4ALL_TEST_DEVICE").unwrap();
    let kernels: Vec<_> = (0..6).map(|v| copy_kernel(&be, v)).collect();
    for (fmt, ne, ff, dt) in [
        ("q5k", 2048, 512, [DType::Q5K; 3]),
        ("iq2s", 2560, 640, [DType::Iq2S, DType::Iq2S, DType::Iq4Nl]),
        ("iq3s", 2560, 640, [DType::Iq3S, DType::Iq3S, DType::Iq4Nl]),
    ] {
        for (rows, cohorts) in [(1, 1), (2, 2), (3, 3), (4, 4), (2, 1), (4, 1)] {
            let misses: Vec<usize> = if rows == 1 {
                (0..=8).collect()
            } else if cohorts == 1 {
                vec![0, 4, 8]
            } else if rows == 3 {
                vec![0, 2, 4, 6, 8]
            } else {
                vec![0, 1, 2, 4, 6, 8]
            };
            if !misses
                .iter()
                .any(|&m| sd::paired_case("decode", fmt, rows, cohorts, m))
            {
                continue;
            }
            sd::idle();
            let mut f = FullLayer::with_cohorts(&be, fmt, ne, ff, dt, rows, cohorts);
            f.input(1, 1.);
            let plan = selected(&be, &dev, fmt, if rows == 3 { 4 } else { rows });
            let mut payload = Payloads::new(&f, f.f.frames);
            let bridge = sd::Bridge::new(&be, rows * 24, 1, 0);
            // 0..6 old GU recipes; 6 SDMA/GU; 7 SDMA/full-H; 8 serial;
            // 9/10 computation alone; 11/12 Hit alone; 13 SDMA copy;
            // 14..20 each identical CU copy alone; 20 publishes SDMA ready
            // before starting Hit, without waiting for the copy to complete.
            let clocks: Vec<_> = (0..21).map(|_| sd::Clock::new(&be)).collect();
            let tapes: Vec<Vec<_>> = (0..21)
                .map(|recipe| {
                    let mode = if recipe == 20 { 7 } else { recipe };
                    payload
                        .jobs
                        .iter()
                        .map(|jobs| {
                            record(&be, |r| {
                                clocks[recipe].mark(r, 0);
                                event_reset_boundary(r);
                                let scope = r.independent_dispatch_scope();
                                if mode < 6 || mode >= 14 {
                                    copy(
                                        r,
                                        &f,
                                        jobs.as_ref(),
                                        kernels[if mode < 6 { mode } else { mode - 14 }],
                                        if mode < 6 { mode } else { mode - 14 },
                                    );
                                }
                                if matches!(mode, 6..=8 | 13) {
                                    bridge.prepare(
                                        r,
                                        jobs.as_ref(),
                                        f.f.journal.device_addr().unwrap()
                                            + (RESIDENT_JOURNAL_JOB_COUNT_WORD * 4) as u64,
                                        None,
                                        None,
                                    );
                                    if recipe == 20 {
                                        r.global_barrier();
                                    }
                                    if mode == 8 || mode == 13 {
                                        bridge.join(r);
                                    }
                                }
                                if mode <= 12 {
                                    plan.head.gu_activation(&f, r, 1);
                                    if mode == 6 {
                                        bridge.join(r);
                                    } else {
                                        r.global_barrier();
                                    }
                                    if mode != 11 {
                                        plan.down.record(&f, r, 1);
                                    }
                                    if mode == 7 {
                                        bridge.join(r);
                                    }
                                }
                                drop(scope);
                                if mode <= 10 {
                                    plan.tail.record(&f, r, &plan.down);
                                }
                                r.publish_host_reads();
                                clocks[recipe].mark(r, 3);
                            })
                        })
                        .collect()
                })
                .collect();
            for miss in misses {
                if !sd::paired_case("decode", fmt, rows, cohorts, miss) {
                    continue;
                }
                sd::idle();
                println!("PAIR_CASE_START kind=decode format={fmt} rows={rows} cohorts={cohorts} missing={miss} unique_missing={} bytes={} epoch={}",miss*cohorts,miss*cohorts*f.f.strides.iter().sum::<usize>(),sd::epoch());
                payload.update(&mut f, miss, 0);
                let (_expert, want) = f.reference();
                // No-copy isolation sees valid weights; every transport recipe
                // first proves it restores deliberately poisoned missing weights.
                for recipe in 0..21 {
                    let mode = if recipe == 20 { 7 } else { recipe };
                    if mode <= 8 || mode >= 13 {
                        f.poison();
                    } else {
                        f.restore();
                    }
                    if matches!(mode, 6..=8 | 13) {
                        bridge.start();
                    }
                    tapes[recipe][0].replay().unwrap();
                    if matches!(mode, 6..=8 | 13) {
                        let (n, b, _) = bridge.finish();
                        assert_eq!(n as usize, miss * cohorts * 3);
                        assert_eq!(
                            b as usize,
                            miss * cohorts * f.f.strides.iter().sum::<usize>()
                        );
                    }
                    if mode <= 10 {
                        f.check(&want, false, false);
                    }
                    if mode <= 8 || mode >= 13 {
                        f.guards();
                    }
                }
                f.restore();
                let samples = sd::paired(21, tapes[0].len(), |mode, frame| {
                    let start = Instant::now();
                    let native = matches!(mode, 6..=8 | 13 | 20);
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
                        0..=5 => format!("cu_gu_{mode}"),
                        6 => "sdma_gu".into(),
                        7 => "sdma_full".into(),
                        8 => "sdma_serial".into(),
                        9 => "compute_gu".into(),
                        10 => "compute_full".into(),
                        11 => "hit_gu".into(),
                        12 => "hit_full".into(),
                        13 => "copy_sdma".into(),
                        20 => "sdma_full_ready_first".into(),
                        _ => format!("copy_cu_{}", mode - 14),
                    };
                    println!("PAIR_RESULT kind=decode format={fmt} rows={rows} cohorts={cohorts} missing={miss} mode={name} samples={sample:?}");
                }
                f.guards();
                let stage = sd::Stages::new(&be);
                let diagnostics: Vec<_> = (0..4)
                    .map(|d| {
                        record(&be, |r| {
                            stage.mark(r, 0);
                            event_reset_boundary(r);
                            let scope = r.independent_dispatch_scope();
                            if d % 2 == 1 {
                                bridge.prepare(
                                    r,
                                    payload.jobs[0].as_ref(),
                                    f.f.journal.device_addr().unwrap()
                                        + (RESIDENT_JOURNAL_JOB_COUNT_WORD * 4) as u64,
                                    None,
                                    None,
                                );
                            }
                            stage.mark(r, 1);
                            plan.head.gu_activation(&f, r, 1);
                            stage.mark(r, 2);
                            if d < 2 {
                                r.global_barrier();
                                plan.down.record(&f, r, 1);
                            }
                            stage.mark(r, 3);
                            if d % 2 == 1 {
                                bridge.join(r);
                            }
                            stage.mark(r, 4);
                            if d >= 2 {
                                plan.down.record(&f, r, 1);
                            }
                            drop(scope);
                            plan.tail.record(&f, r, &plan.down);
                            r.publish_host_reads();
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
                    println!("PAIR_STAGE kind=decode format={fmt} rows={rows} cohorts={cohorts} missing={miss} mode={d} samples={s:?}");
                }
                println!("PAIR_CASE_END epoch={}", sd::epoch());
            }
            f.readonly_guards();
        }
    }
}
