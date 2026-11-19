use super::*;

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
        for (inplace, masked) in [(false, false), (false, true), (true, false), (true, true)] {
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
                    let gate = if masked && mask[row] == 0 {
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
                        if masked && mask[row] == 0 {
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
