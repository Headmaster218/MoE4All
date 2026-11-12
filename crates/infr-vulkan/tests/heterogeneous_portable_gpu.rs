//! Small, explicit-device hardware gates for fallback kernels. Run individually under an
//! external process timeout; these tests never silently skip an unavailable backend.
use infr_core::backend::{Backend, Buffer, BufferUsage};
use infr_core::DType;
use infr_vulkan::VulkanBackend;

fn backend() -> VulkanBackend {
    let index: usize = std::env::var("INFR_HETERO_TEST_DEVICE")
        .expect("set INFR_HETERO_TEST_DEVICE to the enumerated device index")
        .parse()
        .unwrap();
    let be = VulkanBackend::new_on(index).expect("explicit Vulkan device must initialize");
    assert_eq!(be.device_index(), index);
    eprintln!("hardware gate: index={index}, caps={:?}", be.capabilities());
    be
}

fn upload(be: &VulkanBackend, data: &[f32]) -> Box<dyn Buffer> {
    let b = be.alloc(data.len() * 4, BufferUsage::Activations).unwrap();
    be.upload(b.as_ref(), bytemuck::cast_slice(data)).unwrap();
    b
}

fn read(be: &VulkanBackend, b: &dyn Buffer, n: usize) -> Vec<f32> {
    let mut bytes = vec![0u8; n * 4];
    be.download(b, &mut bytes).unwrap();
    bytemuck::cast_slice(&bytes).to_vec()
}

fn close(actual: &[f32], expected: &[f32], atol: f32, rtol: f32, label: &str) {
    assert_eq!(actual.len(), expected.len());
    let mut max_error = 0f32;
    for (i, (&got, &want)) in actual.iter().zip(expected).enumerate() {
        let error = (got - want).abs();
        max_error = max_error.max(error);
        assert!(
            got.is_finite() && want.is_finite() && error <= atol + rtol * want.abs(),
            "{label}[{i}]: got {got}, expected {want}, error {error}"
        );
    }
    eprintln!("{label}: n={}, max_abs_error={max_error}", actual.len());
}

#[test]
#[ignore = "explicit-device GPU gate; use an external timeout"]
fn portable_reductions_match_f64() {
    let be = backend();
    for &(rows, dim) in &[(1usize, 7usize), (3, 257), (1, 2048)] {
        let eps = 1e-5f32;
        let x: Vec<f32> = (0..rows * dim)
            .map(|i| ((i * 17 % 101) as f32 - 50.) * 0.021)
            .collect();
        let w: Vec<f32> = (0..dim).map(|i| 0.7 + (i % 13) as f32 * 0.031).collect();
        let bias: Vec<f32> = (0..dim).map(|i| (i % 7) as f32 * 0.02 - 0.05).collect();
        let xb = upload(&be, &x);
        let wb = upload(&be, &w);
        let bb = upload(&be, &bias);
        let y = be.alloc(x.len() * 4, BufferUsage::Activations).unwrap();
        let rec = be.recorder().unwrap();
        rec.rmsnorm(xb.as_ref(), wb.as_ref(), y.as_ref(), rows, dim, eps);
        rec.finish().unwrap();
        let mut expected = vec![0.; x.len()];
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let inv = (row.iter().map(|&v| (v as f64).powi(2)).sum::<f64>() / dim as f64
                + eps as f64)
                .sqrt()
                .recip();
            for c in 0..dim {
                expected[r * dim + c] = (row[c] as f64 * inv * w[c] as f64) as f32;
            }
        }
        close(
            &read(&be, y.as_ref(), x.len()),
            &expected,
            3e-5,
            3e-5,
            &format!("rmsnorm {rows}x{dim}"),
        );
        let rec = be.recorder().unwrap();
        rec.layernorm(
            xb.as_ref(),
            wb.as_ref(),
            bb.as_ref(),
            y.as_ref(),
            rows,
            dim,
            eps,
        );
        rec.finish().unwrap();
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let mean = row.iter().map(|&v| v as f64).sum::<f64>() / dim as f64;
            let inv = (row.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / dim as f64
                + eps as f64)
                .sqrt()
                .recip();
            for c in 0..dim {
                expected[r * dim + c] =
                    ((row[c] as f64 - mean) * inv * w[c] as f64 + bias[c] as f64) as f32;
            }
        }
        close(
            &read(&be, y.as_ref(), x.len()),
            &expected,
            3e-5,
            3e-5,
            &format!("layernorm {rows}x{dim}"),
        );
        let scale = 0.73f32;
        let rec = be.recorder().unwrap();
        rec.softmax(xb.as_ref(), y.as_ref(), rows, dim, scale);
        rec.finish().unwrap();
        for r in 0..rows {
            let row = &x[r * dim..(r + 1) * dim];
            let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max) as f64 * scale as f64;
            let sum = row
                .iter()
                .map(|&v| (v as f64 * scale as f64 - max).exp())
                .sum::<f64>();
            for c in 0..dim {
                expected[r * dim + c] = ((row[c] as f64 * scale as f64 - max).exp() / sum) as f32;
            }
        }
        close(
            &read(&be, y.as_ref(), x.len()),
            &expected,
            1e-6,
            3e-5,
            &format!("softmax {rows}x{dim}"),
        );
    }
}

fn weights(dtype: DType, n: usize) -> Vec<u8> {
    if matches!(dtype, DType::F16 | DType::Bf16) {
        return (0..n)
            .flat_map(|i| {
                let v = ((i * 19 % 67) as f32 - 33.) * 0.013;
                if dtype == DType::F16 {
                    half::f16::from_f32(v).to_le_bytes()
                } else {
                    half::bf16::from_f32(v).to_le_bytes()
                }
            })
            .collect();
    }
    let (block, bytes) = infr_gguf::block_layout(dtype);
    let mut out: Vec<u8> = (0..n / block * bytes)
        .map(|i| ((i * 37 + 11) % 64) as u8)
        .collect();
    for (i, chunk) in out.chunks_exact_mut(bytes).enumerate() {
        infr_core::decode_spec::block_spec(dtype).write_scales(
            chunk,
            0.001 + (i % 7) as f32 * 0.0003,
            0.0007,
        );
    }
    out
}

#[test]
#[ignore = "explicit-device GPU gate; use an external timeout"]
fn portable_native_gemv_and_mrow_match_cpu() {
    let be = backend();
    let (in_f, out_f) = (256usize, 7usize);
    for dtype in [
        DType::F16,
        DType::Bf16,
        DType::Q8_0,
        DType::Q4_0,
        DType::Q4K,
        DType::Q6K,
    ] {
        let bytes = weights(dtype, in_f * out_f);
        let host = infr_gguf::dequant::dequant_block(dtype, &bytes).unwrap();
        let w = be
            .alloc(bytes.len().next_multiple_of(4), BufferUsage::Weights)
            .unwrap();
        be.upload(w.as_ref(), &bytes).unwrap();
        for rows in [1usize, 2usize, 3usize, 8usize] {
            let x: Vec<f32> = (0..rows * in_f)
                .map(|i| ((i * 23 % 79) as f32 - 39.) * 0.012)
                .collect();
            let xb = upload(&be, &x);
            let y = be
                .alloc(rows * out_f * 4, BufferUsage::Activations)
                .unwrap();
            let rec = be.recorder().unwrap();
            rec.linear_native(
                dtype,
                w.as_ref(),
                0,
                xb.as_ref(),
                y.as_ref(),
                rows,
                in_f,
                out_f,
            );
            rec.finish().unwrap();
            let expected: Vec<f32> = (0..rows * out_f)
                .map(|i| {
                    (0..in_f)
                        .map(|k| {
                            host[(i % out_f) * in_f + k] as f64 * x[(i / out_f) * in_f + k] as f64
                        })
                        .sum::<f64>() as f32
                })
                .collect();
            close(
                &read(&be, y.as_ref(), rows * out_f),
                &expected,
                3e-4,
                3e-4,
                &format!("{dtype:?} {rows}x{in_f}x{out_f}"),
            );
        }
    }
}

#[test]
#[ignore = "explicit-device GPU gate; use an external timeout"]
fn portable_attention_f16_and_q8_match_cpu() {
    let be = backend();
    let (nh, nkv, hd, kv_len) = (2usize, 1usize, 64usize, 17usize);
    let n = kv_len * nkv * hd;
    let values = |len: usize, salt: usize| -> Vec<f32> {
        (0..len)
            .map(|i| half::f16::from_f32(((i * salt % 83) as f32 - 41.) * 0.009).to_f32())
            .collect()
    };
    let q = values(nh * hd, 17);
    let k = values(n, 23);
    let v = values(n, 37);
    let f16buf = |data: &[f32]| {
        let bytes: Vec<u8> = data
            .iter()
            .flat_map(|&x| half::f16::from_f32(x).to_le_bytes())
            .collect();
        let b = be.alloc(bytes.len(), BufferUsage::Activations).unwrap();
        be.upload(b.as_ref(), &bytes).unwrap();
        b
    };
    let qb = f16buf(&q);
    let kf = f16buf(&k);
    let vf = f16buf(&v);
    let mut expected = vec![0f32; nh * hd];
    for h in 0..nh {
        let scores: Vec<f64> = (0..kv_len)
            .map(|t| {
                (0..hd)
                    .map(|d| q[h * hd + d] as f64 * k[t * hd + d] as f64)
                    .sum::<f64>()
                    / (hd as f64).sqrt()
            })
            .collect();
        let max = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let probs: Vec<f64> = scores.iter().map(|s| (s - max).exp()).collect();
        let sum: f64 = probs.iter().sum();
        for d in 0..hd {
            expected[h * hd + d] = (0..kv_len)
                .map(|t| probs[t] / sum * v[t * hd + d] as f64)
                .sum::<f64>() as f32;
        }
    }
    let cap = 64 * nkv * hd;
    let cache_bytes = (cap / 32 * 34).next_multiple_of(4);
    let kq = be.alloc(cache_bytes, BufferUsage::KvCache).unwrap();
    let vq = be.alloc(cache_bytes, BufferUsage::KvCache).unwrap();
    let rec = be.recorder().unwrap();
    rec.store_q8(kf.as_ref(), kq.as_ref(), n, 0, cap, true, 0);
    rec.store_q8(vf.as_ref(), vq.as_ref(), n, 0, cap, true, 0);
    rec.finish().unwrap();
    for quantized in [false, true] {
        let out = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
        let pm = be.alloc(nh * 4, BufferUsage::Activations).unwrap();
        let pl = be.alloc(nh * 4, BufferUsage::Activations).unwrap();
        let pa = be.alloc(nh * hd * 4, BufferUsage::Activations).unwrap();
        let (kb, vb) = if quantized { (&kq, &vq) } else { (&kf, &vf) };
        let rec = be.recorder().unwrap();
        rec.attention_kv_split(
            qb.as_ref(),
            kb.as_ref(),
            vb.as_ref(),
            out.as_ref(),
            pm.as_ref(),
            pl.as_ref(),
            pa.as_ref(),
            1,
            kv_len - 1,
            kv_len,
            nh,
            nkv,
            hd,
            64,
            1,
            0.,
            0,
            None,
            quantized,
            quantized,
            if quantized { cap } else { 0 },
            false,
        );
        rec.finish().unwrap();
        close(
            &read(&be, out.as_ref(), nh * hd),
            &expected,
            if quantized { 0.003 } else { 3e-5 },
            3e-4,
            if quantized {
                "Q8 attention vs CPU"
            } else {
                "F16 attention vs CPU"
            },
        );
    }
}

#[test]
#[ignore = "explicit-device GPU gate; use an external timeout"]
fn portable_quant_q8_codes_scales_and_sums_match_cpu() {
    let be = backend();
    let (rows, k) = (3usize, 128usize);
    let blocks = rows * k / 32;
    let qa = be.alloc(rows * k, BufferUsage::Activations).unwrap();
    let da = be.alloc(blocks * 2, BufferUsage::Activations).unwrap();
    let sa = be.alloc(blocks * 2, BufferUsage::Activations).unwrap();
    for seed in 0..8usize {
        let x: Vec<f32> = (0..rows * k)
            .map(|i| {
                let block = i / 32;
                if block % 5 == 0 {
                    return 0.;
                }
                let magnitude = 2f32.powi((block % 7) as i32 - 3);
                if i % 32 == 0 {
                    return magnitude;
                }
                (((i * 17 + seed * 13) % 251) as f32 - 125.) / 128. * magnitude
                    + 0.00013 * magnitude
            })
            .collect();
        let xb = upload(&be, &x);
        let rec = be.recorder().unwrap();
        rec.quant_q8(xb.as_ref(), qa.as_ref(), da.as_ref(), sa.as_ref(), rows, k);
        rec.finish().unwrap();
        let mut qbytes = vec![0u8; rows * k];
        let mut dbytes = vec![0u8; blocks * 2];
        let mut sbytes = vec![0u8; blocks * 2];
        be.download(qa.as_ref(), &mut qbytes).unwrap();
        be.download(da.as_ref(), &mut dbytes).unwrap();
        be.download(sa.as_ref(), &mut sbytes).unwrap();
        for block in 0..blocks {
            let row = &x[block * 32..(block + 1) * 32];
            let max = row.iter().map(|v| v.abs()).fold(0., f32::max);
            let d = max / 127.;
            let inv = if max > 0. { 1. / d } else { 0. };
            let mut sum = 0f64;
            for (c, &value) in row.iter().enumerate() {
                let expected = (value * inv).round().clamp(-127., 127.) as i8;
                let got = qbytes[block * 32 + c] as i8;
                assert_eq!(got, expected, "seed={seed} block={block} c={c}");
                sum += d as f64 * expected as f64;
            }
            let got_d = half::f16::from_le_bytes([dbytes[2 * block], dbytes[2 * block + 1]]);
            assert_eq!(
                got_d.to_bits(),
                half::f16::from_f32(d).to_bits(),
                "scale seed={seed} block={block}"
            );
            let got_s =
                half::f16::from_le_bytes([sbytes[2 * block], sbytes[2 * block + 1]]).to_f32();
            let expected_s = half::f16::from_f64(sum).to_f32();
            assert!(
                got_s.is_finite() && (got_s - expected_s).abs() <= 0.002 * expected_s.abs().max(1.),
                "sum seed={seed} block={block}: got {got_s}, expected {expected_s}"
            );
        }
    }
    eprintln!(
        "quant_q8: 8 changing inputs, {blocks} blocks each; exact codes/scales and CPU sums passed"
    );
}
