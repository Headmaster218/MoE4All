use super::*;

#[test]
#[ignore = "requires an explicitly selected Vulkan GPU"]
fn row_bias_changes_only_selection_in_common_sqrt_softplus_router() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let upload = |v: &[f32]| {
        let b = be.alloc(v.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(v)).unwrap();
        b
    };
    let logits = upload(&[0.; 24]);
    let bias = upload(&[
        0., 1., 2., 3., 4., 5., 6., 7., 7., 6., 5., 4., 3., 2., 1., 0., 0., 1., 2., 3., 4., 5., 6.,
        7.,
    ]);
    let ids = upload(&[0.; 6]);
    let weights = upload(&[0.; 6]);
    let rec = be.recorder().unwrap();
    rec.moe_topk_with_bias_layout(
        logits.as_ref(),
        ids.as_ref(),
        weights.as_ref(),
        bias.as_ref(),
        3,
        8,
        2,
        1.5,
        2,
        true,
        true,
        true,
        0,
        0,
        logits.as_ref(),
        false,
        None,
    );
    rec.finish().unwrap();
    let mut bytes = vec![0; 24];
    be.download(ids.as_ref(), &mut bytes).unwrap();
    assert_eq!(bytemuck::cast_slice::<u8, u32>(&bytes), &[7, 6, 0, 1, 7, 6]);
    be.download(weights.as_ref(), &mut bytes).unwrap();
    for &weight in bytemuck::cast_slice::<u8, f32>(&bytes) {
        assert!((weight - 0.75).abs() < 1e-6);
    }
}

#[test]
#[ignore = "requires an explicitly selected Vulkan GPU"]
fn plain_block_cache_formats_match_independent_rounding_and_keep_offsets() {
    use infr_core::{graph::Dsv4CacheFormat, DType};
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let e4 = |code: u8| -> f32 {
        let e = code >> 3;
        if e == 0 {
            (code & 7) as f32 / 512.0
        } else {
            (1.0 + (code & 7) as f32 / 8.0) * 2f32.powi(e as i32 - 7)
        }
    };
    let nearest = |x: f32, levels: &[f32]| -> u8 {
        let a = x.abs();
        let mut best = 0;
        for i in 1..levels.len() {
            let next = (levels[i] - a).abs();
            let old = (levels[best] - a).abs();
            if next < old || (next == old && i % 2 == 0) {
                best = i;
            }
        }
        best as u8
    };
    let fp8_levels: Vec<_> = (0..=126).map(e4).collect();
    let fp4_levels = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    for (mode, format, dim, group, stride) in [
        (0, Dsv4CacheFormat::Fp8Block32, 512, 32, 528),
        (1, Dsv4CacheFormat::Mxfp4Block32, 128, 32, 68),
        (2, Dsv4CacheFormat::Nvfp4Block16, 512, 16, 288),
    ] {
        let rows = 4;
        let mut x: Vec<f32> = (0..rows * dim)
            .map(|i| match i / dim {
                0 => {
                    if i % 2 == 0 {
                        -0.0
                    } else {
                        0.0
                    }
                }
                1 => ((i * 7 % 61) as f32 - 30.0) * 0.25,
                2 => ((i * 11 % 17) as f32 - 8.0) * 1e-7,
                _ => ((i * 19 % 103) as f32 - 51.0) * 2f32.powi((i % 19) as i32 - 14),
            })
            .collect();
        x[dim + 3] = 0.75;
        x[dim + 4] = -1.25;
        let mut expected = vec![0xa5u8; 16 + 7 * stride];
        for row in 0..rows {
            let data_bytes = if mode == 0 { dim } else { dim / 2 };
            let base = 16 + (row + 2) * stride;
            for b in 0..dim / group {
                let values = &x[row * dim + b * group..row * dim + (b + 1) * group];
                let amax = values.iter().map(|v| v.abs()).fold(0f32, f32::max);
                let (code, scale) = if mode == 2 {
                    let code = nearest(amax.max(6.0 / 512.0) / 6.0, &fp8_levels);
                    (code, e4(code))
                } else {
                    let floor = if mode == 0 {
                        1e-4
                    } else {
                        6.0 * 2f32.powi(-126)
                    };
                    let qmax = if mode == 0 { 448.0 } else { 6.0 };
                    let exponent = ((amax.max(floor) / qmax) as f64).log2().ceil() as i32;
                    ((exponent + 127) as u8, 2f32.powi(exponent))
                };
                expected[base + data_bytes + b] = code;
                for (j, &v) in values.iter().enumerate() {
                    let d = b * group + j;
                    if mode == 0 {
                        expected[base + d] =
                            nearest(v / scale, &fp8_levels) | u8::from(v.is_sign_negative()) * 128;
                    } else {
                        let q =
                            nearest(v / scale, &fp4_levels) | u8::from(v.is_sign_negative()) * 8;
                        if d % 2 == 0 {
                            expected[base + d / 2] = q;
                        } else {
                            expected[base + d / 2] |= q << 4;
                        }
                    }
                }
            }
        }
        let input = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
        be.upload(input.as_ref(), bytemuck::cast_slice(&x)).unwrap();
        let output = be.alloc(expected.len(), BufferUsage::Activations).unwrap();
        be.upload(output.as_ref(), &vec![0xa5; expected.len()])
            .unwrap();
        let mut graph = Graph::new();
        let src = graph.input(infr_core::TensorDesc::new(vec![rows, dim], DType::F32));
        let cache = graph.input(infr_core::TensorDesc::new(
            vec![expected.len() / 4],
            DType::U32,
        ));
        graph.push(Op::Dsv4CacheWrite {
            src,
            cache,
            rows: rows as u32,
            row: 2,
            cache_off: 16,
            format,
        });
        let plan = be.compile(&graph).unwrap();
        let mut bindings = Bindings::new();
        bindings
            .bind(src, input.as_ref())
            .bind(cache, output.as_ref());
        be.execute(plan.as_ref(), &bindings).unwrap();
        let mut actual = vec![0u8; expected.len()];
        be.download(output.as_ref(), &mut actual).unwrap();
        for (i, (&a, &b)) in actual.iter().zip(&expected).enumerate() {
            assert_eq!(a, b, "mode={mode} byte={i}");
        }
    }
}

#[test]
#[ignore = "requires an explicitly selected Vulkan GPU"]
fn ratio_two_compression_reuses_common_pooling_without_per_row_host_waits() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let (n, dim) = (9usize, 512usize);
    let values: Vec<f32> = (0..n * dim)
        .map(|i| ((i * 19 % 71) as f32 - 35.) * 0.03)
        .collect();
    let scores: Vec<f32> = (0..n * dim)
        .map(|i| {
            if i % 11 == 0 {
                1000.
            } else {
                ((i * 7 % 43) as f32 - 21.) * 0.5
            }
        })
        .collect();
    let norm: Vec<f32> = (0..dim).map(|i| 0.8 + (i % 7) as f32 * 0.04).collect();
    let upload = |values: &[f32]| {
        let b = be
            .alloc(values.len() * 4, BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(values)).unwrap();
        b
    };
    let all_values = upload(&values);
    let all_scores = upload(&scores);
    let normalization = upload(&norm);
    let ape = upload(&vec![0.; 2 * dim]);
    let mut expected = Vec::new();
    for group in 0..n / 2 {
        let mut pooled = vec![0.; dim];
        for (d, p) in pooled.iter_mut().enumerate() {
            let a = 2 * group * dim + d;
            let b = a + dim;
            let high = scores[a].max(scores[b]);
            let (wa, wb) = ((scores[a] - high).exp(), (scores[b] - high).exp());
            *p = (wa * values[a] + wb * values[b]) / (wa + wb);
        }
        let inv = (pooled.iter().map(|v| v * v).sum::<f32>() / dim as f32 + 1e-6)
            .sqrt()
            .recip();
        expected.extend(pooled.iter().zip(&norm).map(|(v, w)| v * inv * w));
    }
    // A command-buffer boundary can split a half group; it must not reset the partial state.
    for cut in [1usize, 3, 8, 9] {
        let state = upload(&vec![0.; 4 * dim]);
        let v = upload(&vec![0.; dim]);
        let s = upload(&vec![0.; dim]);
        let result = upload(&vec![0.; dim]);
        let collected = upload(&vec![0.; (n / 2) * dim]);
        for (lo, hi) in [(0, cut), (cut, n)] {
            if lo == hi {
                continue;
            }
            let rec = be.recorder().unwrap();
            for row in lo..hi {
                rec.copy(all_values.as_ref(), row * dim * 4, v.as_ref(), 0, dim * 4);
                rec.copy(all_scores.as_ref(), row * dim * 4, s.as_ref(), 0, dim * 4);
                rec.dsv4_compress(
                    v.as_ref(),
                    s.as_ref(),
                    ape.as_ref(),
                    normalization.as_ref(),
                    None,
                    state.as_ref(),
                    result.as_ref(),
                    0,
                    (2 * dim * 4) as u32,
                    row as u32,
                    2,
                    dim as u32,
                    0,
                    10000.,
                    1e-6,
                    false,
                );
                if row % 2 == 1 {
                    rec.copy(
                        result.as_ref(),
                        0,
                        collected.as_ref(),
                        row / 2 * dim * 4,
                        dim * 4,
                    );
                }
            }
            rec.finish().unwrap();
        }
        let mut bytes = vec![0u8; expected.len() * 4];
        be.download(collected.as_ref(), &mut bytes).unwrap();
        for (got, want) in bytemuck::cast_slice::<u8, f32>(&bytes)
            .iter()
            .zip(&expected)
        {
            assert!((got - want).abs() < 5e-5, "cut={cut}: {got} != {want}");
        }
        let mut bytes = vec![0u8; 4 * dim * 4];
        be.download(state.as_ref(), &mut bytes).unwrap();
        let state: &[f32] = bytemuck::cast_slice(&bytes);
        assert_eq!(&state[..dim], &values[8 * dim..9 * dim]);
        assert_eq!(&state[2 * dim..3 * dim], &scores[8 * dim..9 * dim]);
    }
}

#[test]
#[ignore = "requires an explicitly selected Vulkan GPU"]
fn normalized_lookup_inject_preserves_mask_and_signed_zero_floor() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    for dim in [37usize, 5120] {
        let (rows, hc) = (3usize, 4usize);
        let x: Vec<f32> = (0..rows * hc * dim)
            .map(|i| {
                if i >= 2 * hc * dim {
                    0.
                } else {
                    ((i * 17 % 37) as f32 - 18.) * 0.03
                }
            })
            .collect();
        let kv: Vec<f32> = (0..rows * (hc + 1) * dim)
            .map(|i| ((i * 23 % 43) as f32 - 21.) * 0.02)
            .collect();
        let w: Vec<f32> = (0..hc * dim)
            .map(|i| if i % 2 == 0 { 0.8 } else { -0.6 })
            .collect();
        let mask = [1i32, 0, 1];
        let upload = |values: &[f32]| {
            let b = be
                .alloc(values.len() * 4, BufferUsage::Activations)
                .unwrap();
            be.upload(b.as_ref(), bytemuck::cast_slice(values)).unwrap();
            b
        };
        let keys = upload(&kv);
        let weights = upload(&w);
        let masks = be.alloc(12, BufferUsage::Activations).unwrap();
        be.upload(masks.as_ref(), bytemuck::cast_slice(&mask))
            .unwrap();
        for (inplace, masked, invert) in [
            (false, false, false),
            (false, true, false),
            (true, false, false),
            (true, true, false),
            (false, true, true),
            (true, true, true),
        ] {
            let input = upload(&x);
            let output = upload(&vec![0.; x.len()]);
            let dst = if inplace {
                input.as_ref()
            } else {
                output.as_ref()
            };
            let mut graph = Graph::new();
            let x_id = graph.input(infr_core::TensorDesc::new(
                vec![rows, hc, dim],
                infr_core::DType::F32,
            ));
            let kv_id = graph.input(infr_core::TensorDesc::new(
                vec![rows, hc + 1, dim],
                infr_core::DType::F32,
            ));
            let w_id = graph.weight(infr_core::TensorDesc::new(
                vec![hc, dim],
                infr_core::DType::F32,
            ));
            let mask_id = masked.then(|| {
                graph.input(infr_core::TensorDesc::new(
                    vec![rows],
                    infr_core::DType::I32,
                ))
            });
            let dst_id = if inplace {
                x_id
            } else {
                graph.output(infr_core::TensorDesc::new(
                    vec![rows, hc, dim],
                    infr_core::DType::F32,
                ))
            };
            graph.push(Op::NormalizedLookupInject {
                x: x_id,
                kv: kv_id,
                weight: w_id,
                invert_mask: invert,
                token_mask: mask_id,
                dst: dst_id,
                rows: rows as u32,
                hc: hc as u32,
                dim: dim as u32,
                eps: 1e-6,
            });
            let plan = be.compile(&graph).unwrap();
            let mut bindings = Bindings::new();
            bindings
                .bind(x_id, input.as_ref())
                .bind(kv_id, keys.as_ref())
                .bind(w_id, weights.as_ref())
                .bind(dst_id, dst);
            if let Some(id) = mask_id {
                bindings.bind(id, masks.as_ref());
            }
            be.execute(plan.as_ref(), &bindings).unwrap();
            let mut bytes = vec![0u8; x.len() * 4];
            be.download(dst, &mut bytes).unwrap();
            let got: &[f32] = bytemuck::cast_slice(&bytes);
            for row in 0..rows {
                for stream in 0..hc {
                    let base = (row * hc + stream) * dim;
                    let keybase = (row * (hc + 1) + stream) * dim;
                    let mut xx = 0f64;
                    let mut kk = 0f64;
                    let mut dot = 0f64;
                    for i in 0..dim {
                        let a = x[base + i] as f64;
                        let b = kv[keybase + i] as f64;
                        xx += a * a;
                        kk += b * b;
                        dot += a * b * w[stream * dim + i] as f64;
                    }
                    dot /=
                        ((xx / dim as f64 + 1e-6) * (kk / dim as f64 + 1e-6) * dim as f64).sqrt();
                    let root = dot.abs().max(1e-6).sqrt().copysign(dot);
                    let excluded = masked && ((mask[row] == 0) != invert);
                    let gate = if excluded {
                        0.
                    } else {
                        1. / (1. + (-root).exp())
                    };
                    for i in 0..dim {
                        let want =
                            x[base + i] as f64 + gate * kv[(row * (hc + 1) + hc) * dim + i] as f64;
                        assert!(
                            (got[base + i] as f64 - want).abs() < 3e-6,
                            "dim={dim} row={row} stream={stream}"
                        );
                        if excluded {
                            assert_eq!(got[base + i].to_bits(), x[base + i].to_bits());
                        }
                    }
                }
            }
        }
    }
}

#[test]
#[ignore = "requires an explicitly selected Vulkan GPU"]
fn selected_swiglu_clamp_preserves_hit_miss_and_shared_slot_masks() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let (rows, used, physical, width) = (2usize, 6usize, 7usize, 2304usize);
    let n = rows * physical * width;
    let values = [-30f32, -11., -10., -1., 0., 1., 10., 11., 30.];
    let gate: Vec<_> = (0..n).map(|i| values[i % values.len()]).collect();
    let up: Vec<_> = (0..n)
        .map(|i| values[(i / 9 + i * 5) % values.len()])
        .collect();
    let upload = |values: &[f32]| {
        let b = be
            .alloc(values.len() * 4, BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(values)).unwrap();
        b
    };
    let g = upload(&gate);
    let u = upload(&up);
    // Two disjoint masks, with the seventh physical slot representing a fused shared tail.
    let hit = [0b101_0101u32, 0b100_0011];
    let miss = [0b010_1010u32, 0b011_1100];
    let mut ids = vec![0u32; rows * used + 2 * rows];
    ids[rows * used..rows * used + rows].copy_from_slice(&hit);
    ids[rows * used + rows..].copy_from_slice(&miss);
    let idbuf = be.alloc(ids.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(idbuf.as_ref(), bytemuck::cast_slice(&ids))
        .unwrap();
    for limit in [None, Some(10f32)] {
        for misses in [false, true] {
            let sentinel = 12345.25f32;
            let output = upload(&vec![sentinel; n]);
            let rec = be.recorder().unwrap();
            rec.gpu_resident_silu_bank_clamped(
                g.as_ref(),
                u.as_ref(),
                idbuf.as_ref(),
                output.as_ref(),
                [rows as u32, used as u32, physical as u32, width as u32],
                misses,
                limit,
            );
            rec.finish().unwrap();
            let mut bytes = vec![0u8; n * 4];
            be.download(output.as_ref(), &mut bytes).unwrap();
            let got: &[f32] = bytemuck::cast_slice(&bytes);
            for i in 0..n {
                let row = i / (physical * width);
                let expert = (i / width) % physical;
                let mask = if misses { miss[row] } else { hit[row] };
                if mask & (1 << expert) == 0 {
                    assert_eq!(got[i], sentinel);
                    continue;
                }
                let g = limit.map_or(gate[i], |l| gate[i].min(l));
                let u = limit.map_or(up[i], |l| up[i].clamp(-l, l));
                let want = g / (1. + (-g).exp()) * u;
                assert!(
                    (got[i] - want).abs() < 2e-4,
                    "limit={limit:?} miss={misses} i={i}: {} != {want}",
                    got[i]
                );
            }
        }
    }
}

#[test]
#[ignore = "requires an explicitly selected Vulkan GPU"]
fn erf_gelu_matches_independent_math_values() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let x = [-3f32, -2., -1., 0., 1., 2., 3.];
    let expected = [
        -0.004049694f32,
        -0.045500264,
        -0.15865526,
        0.,
        0.8413448,
        1.9544997,
        2.9959502,
    ];
    let input = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
    let output = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(input.as_ref(), bytemuck::cast_slice(&x)).unwrap();
    let rec = be.recorder().unwrap();
    rec.gelu_with_approximation(input.as_ref(), output.as_ref(), x.len() as u32, false);
    rec.finish().unwrap();
    let mut bytes = vec![0u8; x.len() * 4];
    be.download(output.as_ref(), &mut bytes).unwrap();
    for (got, want) in bytemuck::cast_slice::<u8, f32>(&bytes).iter().zip(expected) {
        assert!((got - want).abs() < 8e-7, "{got} != {want}");
    }
}

#[test]
#[ignore = "requires an explicitly selected Vulkan GPU"]
fn batched_pooling_matches_scalar_across_half_group_boundaries() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    let (n, dim) = (9usize, 512usize);
    let values: Vec<f32> = (0..n * dim)
        .map(|i| ((i * 19 % 71) as f32 - 35.) * 0.03)
        .collect();
    let scores: Vec<f32> = (0..n * dim)
        .map(|i| {
            if i % 11 == 0 {
                1000.
            } else {
                ((i * 7 % 43) as f32 - 21.) * 0.5
            }
        })
        .collect();
    let norm: Vec<f32> = (0..dim).map(|i| 0.8 + (i % 7) as f32 * 0.04).collect();
    let upload = |values: &[f32]| {
        let b = be
            .alloc(values.len() * 4, BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(values)).unwrap();
        b
    };
    let all_values = upload(&values);
    let all_scores = upload(&scores);
    let normalization = upload(&norm);
    let ape = upload(&vec![0.; 2 * dim]);
    let mut expected = Vec::new();
    for group in 0..n / 2 {
        let mut pooled = vec![0.; dim];
        for (d, p) in pooled.iter_mut().enumerate() {
            let a = 2 * group * dim + d;
            let b = a + dim;
            let high = scores[a].max(scores[b]);
            let (wa, wb) = ((scores[a] - high).exp(), (scores[b] - high).exp());
            *p = (wa * values[a] + wb * values[b]) / (wa + wb);
        }
        let inv = (pooled.iter().map(|v| v * v).sum::<f32>() / dim as f32 + 1e-6)
            .sqrt()
            .recip();
        expected.extend(pooled.iter().zip(&norm).map(|(v, w)| v * inv * w));
    }
    // A command-buffer boundary can split a half group; it must not reset the partial state.
    for cut in [1usize, 3, 8, 9] {
        let state = upload(&vec![0.; 4 * dim]);
        let v = upload(&vec![0.; n * dim]);
        let s = upload(&vec![0.; n * dim]);
        let result = upload(&vec![0.; n * dim]);
        let collected = upload(&vec![0.; (n / 2) * dim]);
        for (lo, hi) in [(0, cut), (cut, n)] {
            if lo == hi {
                continue;
            }
            let rec = be.recorder().unwrap();
            rec.copy(
                all_values.as_ref(),
                lo * dim * 4,
                v.as_ref(),
                0,
                (hi - lo) * dim * 4,
            );
            rec.copy(
                all_scores.as_ref(),
                lo * dim * 4,
                s.as_ref(),
                0,
                (hi - lo) * dim * 4,
            );
            rec.dsv4_compress_batch(
                v.as_ref(),
                s.as_ref(),
                ape.as_ref(),
                normalization.as_ref(),
                None,
                state.as_ref(),
                result.as_ref(),
                0,
                (2 * dim * 4) as u32,
                lo as u32,
                (hi - lo) as u32,
                2,
                dim as u32,
                0,
                10000.,
                1e-6,
            );
            let completed = hi / 2 - lo / 2;
            if completed > 0 {
                rec.copy(
                    result.as_ref(),
                    0,
                    collected.as_ref(),
                    (lo / 2) * dim * 4,
                    completed * dim * 4,
                );
            }
            rec.finish().unwrap();
        }
        let mut bytes = vec![0u8; expected.len() * 4];
        be.download(collected.as_ref(), &mut bytes).unwrap();
        for (got, want) in bytemuck::cast_slice::<u8, f32>(&bytes)
            .iter()
            .zip(&expected)
        {
            assert!((got - want).abs() < 5e-5, "cut={cut}: {got} != {want}");
        }
        let mut bytes = vec![0u8; 4 * dim * 4];
        be.download(state.as_ref(), &mut bytes).unwrap();
        let state: &[f32] = bytemuck::cast_slice(&bytes);
        assert_eq!(&state[..dim], &values[8 * dim..9 * dim]);
        assert_eq!(&state[2 * dim..3 * dim], &scores[8 * dim..9 * dim]);
    }
}
