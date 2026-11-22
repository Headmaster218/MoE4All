//! New native-SDMA/full-H unit, reusing frozen GU-path math. Never benchmarks old GU.
use super::*;
use crate::recorder::sdma_expert_unit_common as sd;
#[test]
#[ignore = "explicit idle GPU; native SDMA expert unit, no model"]
fn sdma_complete_hit_decode() {
    if !sd::enabled("decode") {
        return;
    }
    sd::idle();
    let be = backend();
    let dev = std::env::var("MOE4ALL_TEST_DEVICE").unwrap();
    let shapes = [
        ("q5k", 2048, 512, [DType::Q5K; 3]),
        ("iq2s", 2560, 640, [DType::Iq2S, DType::Iq2S, DType::Iq4Nl]),
        ("iq3s", 2560, 640, [DType::Iq3S, DType::Iq3S, DType::Iq4Nl]),
    ];
    for (fmt, ne, ff, dt) in shapes {
        for rows in [1, 2, 4] {
            if !sd::selected_shape("decode", fmt, rows) {
                continue;
            }
            if sd::smoke() && (fmt != "iq2s" || rows != 1) {
                continue;
            }
            sd::idle();
            let mut f = FullLayer::new(&be, fmt, ne, ff, dt, rows);
            f.input(1, 1.);
            let p = selected(&be, &dev, fmt, rows);
            // Prepare rotating physical-source frames before timing. Updating
            // jobs through CPU uploads/downloads between every tiny replay
            // leaves long idle holes and biases dynamic GPU clocks.
            let mut payload = Payloads::new(&f, f.f.frames);
            let bridge = sd::Bridge::new(&be, 24, 1, 0);
            let clock = sd::Clock::new(&be);
            let tapes: Vec<_> = payload
                .jobs
                .iter()
                .map(|jobs| {
                    record(&be, |r| {
                        clock.mark(r, 0);
                        event_reset_boundary(r);
                        let scope = r.independent_dispatch_scope();
                        bridge.prepare(
                            r,
                            jobs.as_ref(),
                            f.f.journal.device_addr().unwrap()
                                + (RESIDENT_JOURNAL_JOB_COUNT_WORD * 4) as u64,
                            None,
                            None,
                        );
                        p.head.gu_activation(&f, r, 1);
                        r.global_barrier();
                        p.down.record(&f, r, 1);
                        clock.mark(r, 1);
                        bridge.join(r);
                        clock.mark(r, 2);
                        drop(scope);
                        p.tail.record(&f, r, &p.down);
                        r.publish_host_reads();
                        clock.mark(r, 3);
                    })
                })
                .collect();
            let misses: Vec<_> = if sd::smoke() {
                vec![0, 4, 8]
            } else {
                (0..=8).collect()
            };
            for miss in misses {
                if !sd::selected_case("decode", fmt, rows, miss) {
                    continue;
                }
                sd::idle();
                println!(
                    "SDMA_CASE_START kind=decode format={fmt} rows={rows} missing={miss} epoch={}",
                    sd::epoch()
                );
                payload.update(&mut f, miss, 0);
                let (expert, want) = f.reference();
                f.poison();
                let mut warm = std::time::Instant::now();
                let mut round = 0usize;
                let mut samples = Vec::new();
                while samples.len() < 16 {
                    if round % 8 == 0 && sd::idle() {
                        warm = std::time::Instant::now();
                        round = 0;
                        samples.clear();
                    }
                    let formal = round >= tapes.len()
                        && warm.elapsed() >= std::time::Duration::from_millis(300);
                    if formal && samples.is_empty() {
                        println!("SDMA_MEASURE_START epoch={}", sd::epoch());
                    }
                    bridge.start();
                    tapes[round % tapes.len()].replay().unwrap();
                    let (n, bytes, dma) = bridge.finish();
                    assert_eq!(n, miss as u32 * 3);
                    assert_eq!(bytes as usize, miss * f.f.strides.iter().sum::<usize>());
                    let t = clock.read();
                    if round == 0 {
                        f.check(&want, false, false);
                        // The tuned miss+sum kernel intentionally fuses the
                        // missing Down outputs into the final reduction. Only
                        // Hit/Shared outputs are materialized in `down`.
                        f.check(&expert, true, true);
                        f.guards();
                    }
                    if formal {
                        samples.push([t[0], t[1], t[2], dma]);
                    }
                    round += 1;
                }
                println!("SDMA_MEASURE_END epoch={}", sd::epoch());
                f.check(&want, false, false);
                f.guards();
                sd::emit(
                    "decode",
                    fmt,
                    rows,
                    miss,
                    miss * f.f.strides.iter().sum::<usize>(),
                    &samples,
                );
                println!("SDMA_CASE_END epoch={}", sd::epoch());
            }
            f.readonly_guards();
        }
    }
}
