//! New native-SDMA/full-H Prefill unit. Same MMQ, buckets, quantization and reduction.
use super::*;
use crate::recorder::sdma_expert_unit_common as sd;
fn sdma_prefill_rows<const R: usize>(be: &VulkanBackend, dt: [DType; 3]) {
    const E: usize = 512;
    const U: usize = 10;
    if !sd::selected_shape("prefill", &format!("{:?}", dt[0]), R) {
        return;
    }
    sd::idle();
    let f = FixtureShape::<R, E, U>::new(be, dt);
    let shared = Shared::new(&f);
    let bridge = sd::Bridge::new(be, E * 3, 4, 1);
    let clock = sd::Clock::new(be);
    let original: [Vec<u8>; 3] =
        std::array::from_fn(|role| bank_bytes_count(dt[role], 70 + role as u32 * 1000, E));
    let reference = record(be, |r| {
        f.prefix(r);
        shared.prefix(&f, r);
        f.chain(r, 0, E, f.counts.as_ref(), f.offsets.as_ref());
        shared.gu::<R>(r);
        shared.post::<R>(r);
        f.reduce(r);
        shared.merge(&f, r);
        r.publish_host_reads();
    });
    let cases = if sd::smoke() {
        vec![0, 128, 512]
    } else {
        vec![0, 64, 128, 256, 512]
    };
    for missing in cases {
        if !sd::selected_case("prefill", &format!("{:?}", dt[0]), R, missing) {
            continue;
        }
        sd::idle();
        let fmt = format!("{:?}", dt[0]);
        println!(
            "SDMA_CASE_START kind=prefill format={fmt} rows={R} missing={missing} epoch={}",
            sd::epoch()
        );
        let hits = E - missing;
        let hit_pairs = if hits == E {
            R * U
        } else if hits == 0 {
            0
        } else {
            R * U * 85 / 100
        };
        let ids: Vec<u32> = (0..R * U)
            .map(|i| {
                if hits == 0 || hits == E {
                    (i % E) as u32
                } else if i < hit_pairs {
                    (i % hits) as u32
                } else {
                    (hits + (i - hit_pairs) % (E - hits)) as u32
                }
            })
            .collect();
        be.upload(f.ids.as_ref(), bytemuck::cast_slice(&ids))
            .unwrap();
        for (b, data) in f.weights.iter().zip(&original) {
            be.upload(b.as_ref(), data).unwrap();
        }
        reference.replay().unwrap();
        let want = shared.read::<R>(be);
        let part = Partition::new(&f, hits);
        let payloads = [Payload::new(&f, hits), Payload::new(&f, hits)];
        let tapes: Vec<_> = payloads
            .iter()
            .map(|p| {
                record(be, |r| {
                    clock.mark(r, 0);
                    part.prefix(&f, r);
                    shared.prefix(&f, r);
                    boundary(r, false);
                    let scope = r.independent_dispatch_scope();
                    bridge.prepare(
                        r,
                        p.jobs.as_ref(),
                        p.work.device_addr().unwrap() + 4,
                        Some(p.directory.as_ref()),
                        Some(p.spans.as_ref()),
                    );
                    hit_gu(&f, &part, &shared, r);
                    part.post(&f, r, false);
                    shared.post::<R>(r);
                    clock.mark(r, 1);
                    bridge.join(r);
                    clock.mark(r, 2);
                    drop(scope);
                    part.tail(&f, r, true);
                    shared.merge(&f, r);
                    publish(r);
                    clock.mark(r, 3);
                })
            })
            .collect();
        let mut warm = Instant::now();
        let mut round = 0usize;
        let mut samples = Vec::new();
        while samples.len() < 16 {
            if round % 8 == 0 && sd::idle() {
                warm = Instant::now();
                round = 0;
                samples.clear();
            }
            let formal = round >= 8 && warm.elapsed() >= std::time::Duration::from_millis(120);
            if formal && samples.is_empty() {
                println!("SDMA_MEASURE_START epoch={}", sd::epoch());
            }
            bridge.start();
            tapes[round % 2].replay().unwrap();
            let (n, bytes, dma) = bridge.finish();
            assert_eq!(n, missing as u32 * 3);
            assert_eq!(bytes as usize, payloads[round % 2].bytes);
            let t = clock.read();
            if round == 0 {
                check(&f, &shared, &want);
                verify_weights(&f, &original);
            }
            if formal {
                samples.push([t[0], t[1], t[2], dma]);
            }
            round += 1;
        }
        println!("SDMA_MEASURE_END epoch={}", sd::epoch());
        check(&f, &shared, &want);
        verify_weights(&f, &original);
        sd::emit("prefill", &fmt, R, missing, payloads[0].bytes, &samples);
        println!("SDMA_CASE_END epoch={}", sd::epoch());
    }
}
#[test]
#[ignore = "explicit idle GPU; native SDMA Prefill unit, no model"]
fn sdma_complete_hit_prefill() {
    if !sd::enabled("prefill") {
        return;
    }
    sd::idle();
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    be.init_unified_vram(256 * 1024 * 1024).unwrap();
    let formats = if sd::smoke() {
        vec![[DType::Iq2S, DType::Iq2S, DType::Iq4Nl]]
    } else {
        vec![
            [DType::Iq2S, DType::Iq2S, DType::Iq4Nl],
            [DType::Iq3S, DType::Iq3S, DType::Iq4Nl],
        ]
    };
    for dt in formats {
        sdma_prefill_rows::<256>(&be, dt);
        if !sd::smoke() {
            sdma_prefill_rows::<512>(&be, dt);
            sdma_prefill_rows::<1024>(&be, dt);
        }
    }
}
