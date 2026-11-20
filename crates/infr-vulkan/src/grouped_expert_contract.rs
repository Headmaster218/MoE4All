//! Isolated parity and GPU timings against the retained, selected expert-GEMV kernels.
use super::*;

fn routes(rows: usize, used: usize, pattern: usize) -> Vec<u32> {
    let mut ids: Vec<_> = (0..rows * used)
        .map(|i| {
            let (r, s) = (i / used, i % used);
            match pattern {
                0 => i as u32,
                1 => {
                    if s < used / 2 {
                        s as u32
                    } else {
                        (r * used + s) as u32
                    }
                }
                2 => ((s + r) % used) as u32,
                4 => {
                    if i == 2 * used - 1 {
                        1
                    } else {
                        i as u32
                    }
                }
                _ => 0,
            }
        })
        .collect();
    let hits: Vec<u32> = ids
        .chunks(used)
        .enumerate()
        .map(|(r, ids)| {
            ids.iter().enumerate().fold(0, |m, (s, id)| {
                m | (u32::from((*id as usize + r) % 3 != 0) << s)
            })
        })
        .collect();
    ids.extend(&hits);
    ids.extend(hits.iter().map(|m| ((1 << used) - 1) ^ m));
    ids
}

// Warm and measure in the SAME submission. Short isolated submissions let GPU clocks fall
// between cases and can make an identical zero-group path appear NR-dependent.
fn stable_gpu_us(be: &VulkanBackend, f: impl Fn(&Recorder<'_>)) -> f64 {
    let device = &be.shared.device;
    let query = unsafe {
        device.create_query_pool(
            &vk::QueryPoolCreateInfo::default()
                .query_type(vk::QueryType::TIMESTAMP)
                .query_count(2),
            None,
        )
    }
    .unwrap();
    let period = be.shared.submit_timestamp_period_ns as f64;
    let mut values = Vec::new();
    for _ in 0..6 {
        let r = be.recorder().unwrap();
        for _ in 0..256 {
            f(&r);
            r.global_barrier();
        }
        r.timestamp_bookend(query, true);
        for _ in 0..64 {
            f(&r);
            r.global_barrier();
        }
        r.timestamp_bookend(query, false);
        r.finish().unwrap();
        let mut ticks = [0u64; 2];
        unsafe {
            device.get_query_pool_results(
                query,
                0,
                &mut ticks,
                vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT,
            )
        }
        .unwrap();
        values.push((ticks[1] - ticks[0]) as f64 * period / 64000.0);
    }
    unsafe { device.destroy_query_pool(query, None) };
    values.remove(0);
    values.sort_by(f64::total_cmp);
    values[2]
}

#[test]
#[ignore = "serial GPU; skipped/batch-size frames must preserve outputs and reuse safely"]
fn grouped_expert_conditional_skip_and_frame_reuse() {
    let be = backend(false, 8);
    if be.shared.conditional_rendering.is_none() {
        return;
    }
    let (k, n, used) = (512usize, 256usize, 4usize);
    let bytes = infr_testkit::synth_weight(DType::Q4K, 32 * k * n, 419);
    let w = upload(&be, &bytes);
    let stride = bytes.len() / 32;
    let addresses: Vec<_> = (0..32)
        .map(|i| w.device_addr().unwrap() + (i * stride) as u64)
        .collect();
    let lut = upload(&be, bytemuck::cast_slice(&addresses));
    let control = upload(&be, &[0u8; 4]);
    for (rows, pattern, enabled) in [
        (8, 2, 0u32),
        (2, 0, 1),
        (4, 1, 1),
        (8, 2, 1),
        (2, 4, 0),
        (4, 4, 1),
    ] {
        let ids = upload(&be, bytemuck::cast_slice(&routes(rows, used, pattern)));
        let x = upload(
            &be,
            bytemuck::cast_slice(&infr_testkit::gen_f32(rows * k, 813)),
        );
        let out = upload(&be, &vec![0x59; rows * used * n * 4]);
        let expected = upload(&be, &vec![0x59; rows * used * n * 4]);
        be.upload(control.as_ref(), bytemuck::bytes_of(&enabled))
            .unwrap();
        let r = be.recorder().unwrap();
        r.begin_immutable_conditional_at(control.as_ref(), 0);
        assert!(r.linear_native_id_grouped(
            DType::Q4K,
            lut.as_ref(),
            0,
            ids.as_ref(),
            used,
            x.as_ref(),
            false,
            out.as_ref(),
            k,
            n,
            rows,
            u32::MAX,
            0,
            2
        ));
        r.linear_native_id_multi_paged(
            DType::Q4K,
            0,
            0,
            lut.as_ref(),
            ids.as_ref(),
            used,
            0,
            x.as_ref(),
            false,
            expected.as_ref(),
            k,
            n,
            rows,
            u32::MAX,
            0,
        );
        r.end_conditional();
        r.finish().unwrap();
        let got = read(&be, out.as_ref());
        let old = read(&be, expected.as_ref());
        if enabled == 0 {
            assert!(got.iter().all(|v| *v == 0x59));
        } else {
            for (a, b) in got.chunks_exact(4).zip(old.chunks_exact(4)) {
                let a = f32::from_le_bytes(a.try_into().unwrap());
                let b = f32::from_le_bytes(b.try_into().unwrap());
                assert!(a.is_finite() && (a - b).abs() < 2e-5 * (1.0 + b.abs()));
            }
        }
    }
}

#[test]
#[ignore = "serial GPU; grouped expert math, per-assignment masks, bounded duplicate chains"]
fn grouped_expert_rows_match_legacy_and_oracle() {
    let be = backend(false, 8);
    for dtype in [
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4_1,
        DType::Q5_0,
        DType::Q5_1,
        DType::Q2K,
        DType::Q3K,
        DType::Q4K,
        DType::Q5K,
        DType::Q6K,
        DType::Bf16,
        DType::Iq2S,
        DType::Iq3S,
        DType::Iq4Nl,
        DType::Iq4Xs,
    ] {
        let (k, n, used) = (512usize, 256usize, 4usize);
        let weight_bytes = if dtype == DType::Bf16 {
            infr_testkit::gen_f32(32 * k * n, 623)
                .into_iter()
                .flat_map(|v| half::bf16::from_f32(v).to_le_bytes())
                .collect()
        } else {
            infr_testkit::synth_weight(dtype, 32 * k * n, 623)
        };
        let bank = upload(&be, &weight_bytes);
        let stride = weight_bytes.len() / 32;
        let addresses: Vec<_> = (0..32)
            .map(|i| bank.device_addr().unwrap() + (i * stride) as u64)
            .collect();
        let lut = upload(&be, bytemuck::cast_slice(&addresses));
        let cpu = infr_testkit::dequant_oracle(dtype, &weight_bytes);
        for rows in [2, 4, 8] {
            for pattern in 0..4 {
                let words = routes(rows, used, pattern);
                let ids = upload(&be, bytemuck::cast_slice(&words));
                for per_slot in [false, true] {
                    let values =
                        infr_testkit::gen_f32(rows * if per_slot { used * k } else { k }, 377);
                    let x = upload(&be, bytemuck::cast_slice(&values));
                    for mask_bank in [0, 1, 2] {
                        for nr in [1, 2, 4, 8] {
                            let out_bytes = rows * used * n * 4;
                            let a = upload(&be, &vec![0x59; out_bytes + 64]);
                            let b = upload(&be, &vec![0x59; out_bytes + 64]);
                            let rec = be.recorder().unwrap();
                            rec.linear_native_id_multi_paged(
                                dtype,
                                0,
                                0,
                                lut.as_ref(),
                                ids.as_ref(),
                                used,
                                0,
                                x.as_ref(),
                                per_slot,
                                a.as_ref(),
                                k,
                                n,
                                rows,
                                u32::MAX,
                                mask_bank,
                            );
                            assert!(rec.linear_native_id_grouped(
                                dtype,
                                lut.as_ref(),
                                0,
                                ids.as_ref(),
                                used,
                                x.as_ref(),
                                per_slot,
                                b.as_ref(),
                                k,
                                n,
                                rows,
                                u32::MAX,
                                mask_bank,
                                nr
                            ));
                            rec.finish().unwrap();
                            let legacy = read(&be, a.as_ref());
                            let got = read(&be, b.as_ref());
                            for assignment in 0..rows * used {
                                let (row, slot) = (assignment / used, assignment % used);
                                let active = mask_bank == 0
                                    || words[rows * used + (mask_bank as usize - 1) * rows + row]
                                        & (1 << slot)
                                        != 0;
                                for col in 0..n {
                                    let off = (assignment * n + col) * 4;
                                    if !active {
                                        assert_eq!(&got[off..off + 4], &[0x59; 4]);
                                        continue;
                                    }
                                    let actual =
                                        f32::from_le_bytes(got[off..off + 4].try_into().unwrap());
                                    let expected = f32::from_le_bytes(
                                        legacy[off..off + 4].try_into().unwrap(),
                                    );
                                    assert!(actual.is_finite() && (actual-expected).abs()<2e-5*(1.0+expected.abs()),
                                    "{dtype:?} rows={rows} pattern={pattern} per_slot={per_slot} mask={mask_bank} assignment={assignment} col={col}: {actual} vs {expected}");
                                    if col == 0 || col == n - 1 {
                                        let xoff = if per_slot { assignment * k } else { row * k };
                                        let woff = (words[assignment] as usize * n + col) * k;
                                        let dot: f64 = (0..k)
                                            .map(|j| {
                                                f64::from(values[xoff + j])
                                                    * f64::from(cpu[woff + j])
                                            })
                                            .sum();
                                        let mag: f64 = (0..k)
                                            .map(|j| {
                                                (f64::from(values[xoff + j])
                                                    * f64::from(cpu[woff + j]))
                                                .abs()
                                            })
                                            .sum();
                                        assert!(
                                            (f64::from(actual) - dot).abs() < 2e-4 + 2e-5 * mag
                                        );
                                    }
                                }
                            }
                            assert!(got[out_bytes..].iter().all(|v| *v == 0x59));
                        }
                    }
                }
            }
        }
        println!("GROUPED_PARITY dtype={dtype:?} passed");
    }
}

#[test]
#[ignore = "serial GPU; in-kernel expert reuse against the selected baseline"]
fn grouped_expert_rows_gpu_timings() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    for (dtype, k, n) in [
        (DType::Iq2S, 2560usize, 640usize),
        (DType::Iq3S, 2560, 640),
        (DType::Iq4Nl, 640, 2560),
        (DType::Q4K, 2048, 512),
        (DType::Q5K, 2048, 512),
        (DType::Q6K, 512, 2048),
    ] {
        for rows in [2, 4, 8] {
            let used = 8usize;
            let bytes = infr_testkit::synth_weight(dtype, rows * used * k * n, 613);
            let stride = bytes.len() / (rows * used);
            let banks: Vec<_> = (0..16).map(|_| upload(&be, &bytes)).collect();
            let luts: Vec<_> = banks
                .iter()
                .map(|bank| {
                    let addresses: Vec<_> = (0..rows * used)
                        .map(|i| bank.device_addr().unwrap() + (i * stride) as u64)
                        .collect();
                    upload(&be, bytemuck::cast_slice(&addresses))
                })
                .collect();
            let x = upload(
                &be,
                bytemuck::cast_slice(&infr_testkit::gen_f32(rows * used * k, 783)),
            );
            let y = upload(&be, &vec![0u8; rows * used * n * 4]);
            for pattern in [0, 4, 1, 2] {
                let mut words = routes(rows, used, pattern);
                for row in 0..rows {
                    let hit = words[row * used..(row + 1) * used]
                        .iter()
                        .enumerate()
                        .fold(0u32, |mask, (slot, id)| {
                            mask | (u32::from(id % 3 != 0) << slot)
                        });
                    words[rows * used + row] = hit;
                    words[rows * used + rows + row] = ((1u32 << used) - 1) ^ hit;
                }
                let ids = upload(&be, bytemuck::cast_slice(&words));
                for mask_bank in [0, 1] {
                    let frame = std::cell::Cell::new(0usize);
                    let baseline = |r: &Recorder<'_>| {
                        let f = frame.get() % luts.len();
                        frame.set(frame.get() + 1);
                        r.linear_native_id_multi_paged(
                            dtype,
                            0,
                            0,
                            luts[f].as_ref(),
                            ids.as_ref(),
                            used,
                            0,
                            x.as_ref(),
                            n > k,
                            y.as_ref(),
                            k,
                            n,
                            rows,
                            u32::MAX,
                            mask_bank,
                        );
                    };
                    let old = stable_gpu_us(&be, baseline);
                    for nr in [1, 2, 4, 8] {
                        let candidate = |r: &Recorder<'_>| {
                            let f = frame.get() % luts.len();
                            frame.set(frame.get() + 1);
                            assert!(r.linear_native_id_grouped(
                                dtype,
                                luts[f].as_ref(),
                                0,
                                ids.as_ref(),
                                used,
                                x.as_ref(),
                                n > k,
                                y.as_ref(),
                                k,
                                n,
                                rows,
                                u32::MAX,
                                mask_bank,
                                nr
                            ));
                        };
                        let new = stable_gpu_us(&be, candidate);
                        println!("GROUPED_TIME dtype={dtype:?} k={k} n={n} rows={rows} pattern={pattern} mask={mask_bank} nr={nr} old_us={old:.3} new_us={new:.3} ratio={:.4}",new/old);
                    }
                }
            }
        }
    }
}
