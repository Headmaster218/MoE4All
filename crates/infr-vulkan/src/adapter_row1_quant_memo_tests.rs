//! Production-graph tests for adjacent row-1 activation reuse and its invalidation boundaries.
use super::*;
use infr_core::config::Config;
use infr_core::{DType, TensorDesc};

fn weight(salt: usize, dtype: DType) -> Vec<u8> {
    let width = if dtype == DType::Q4K { 7168 } else { 1536 };
    let (block_size, bytes_per_block) = if dtype == DType::Q4K {
        (256, 144)
    } else {
        (32, 18)
    };
    let mut bytes = vec![0u8; width * width / block_size * bytes_per_block];
    for (i, block) in bytes.chunks_exact_mut(bytes_per_block).enumerate() {
        block[..2].copy_from_slice(
            &half::f16::from_f32(((i + salt) % 17 + 1) as f32 / 128.0).to_le_bytes(),
        );
        if dtype == DType::Q4K {
            block[2..4].copy_from_slice(&half::f16::from_f32(0.015625).to_le_bytes());
        }
        let start = if dtype == DType::Q4K { 4 } else { 2 };
        for (j, b) in block[start..].iter_mut().enumerate() {
            *b = i.wrapping_mul(37).wrapping_add(j * 19).wrapping_add(salt) as u8;
        }
    }
    bytes
}

fn evaluate(
    be: &VulkanBackend,
    break_reuse: bool,
    alias_output: bool,
    distinct_input: bool,
    fused_first: bool,
    dtype: DType,
    seed: usize,
) -> (Vec<u32>, Vec<u32>, usize) {
    let width = if dtype == DType::Q4K { 7168 } else { 1536 };
    let mut graph = Graph::new();
    let x = graph.input(TensorDesc::new(vec![1, width], DType::F32));
    let x2 = distinct_input.then(|| graph.input(TensorDesc::new(vec![1, width], DType::F32)));
    let w0 = graph.weight(TensorDesc::new(vec![width, width], dtype));
    let w1 = graph.weight(TensorDesc::new(vec![width, width], dtype));
    let y0 = graph.output(TensorDesc::new(vec![1, width], DType::F32));
    let y1 = graph.output(TensorDesc::new(vec![1, width], DType::F32));
    let residual = fused_first.then(|| graph.input(TensorDesc::new(vec![1, width], DType::F32)));
    let first_dst = if fused_first {
        graph.internal(TensorDesc::new(vec![1, width], DType::F32))
    } else {
        y0
    };
    graph.push(Op::Linear {
        x,
        weight: w0,
        dst: first_dst,
        m: 1,
        in_f: width as u32,
        out_f: width as u32,
        w_off: 0,
    });
    if let Some(residual) = residual {
        graph.push(Op::Add {
            a: first_dst,
            b: residual,
            dst: y0,
            n: width as u32,
        });
    }
    let second_x = if let Some(id) = x2 {
        id
    } else if break_reuse {
        let copy = graph.internal(TensorDesc::new(vec![1, width], DType::F32));
        graph.push(Op::Copy {
            src: x,
            src_off: 0,
            dst: copy,
            dst_off: 0,
            n: width as u32,
        });
        copy
    } else {
        x
    };
    graph.push(Op::Linear {
        x: second_x,
        weight: w1,
        dst: y1,
        m: 1,
        in_f: width as u32,
        out_f: width as u32,
        w_off: 0,
    });
    let plan = be.compile(&graph).unwrap();
    let input = be.alloc(width * 4, BufferUsage::Activations).unwrap();
    let input2 = be.alloc(width * 4, BufferUsage::Activations).unwrap();
    let residual_buf = be.alloc(width * 4, BufferUsage::Activations).unwrap();
    let first = be.alloc(width * 4, BufferUsage::Readback).unwrap();
    let second = be.alloc(width * 4, BufferUsage::Readback).unwrap();
    let weights = [weight(7, dtype), weight(29, dtype)].map(|bytes| {
        let b = be.alloc(bytes.len(), BufferUsage::Weights).unwrap();
        be.upload(b.as_ref(), &bytes).unwrap();
        b
    });
    let input_values: Vec<f32> = (0..width)
        .map(|i| (((i * 73 + seed * 19) % 997) as f32 - 498.0) / 256.0)
        .collect();
    let other_values: Vec<f32> = input_values.iter().map(|v| 0.5 - v).collect();
    be.upload(input.as_ref(), bytemuck::cast_slice(&input_values))
        .unwrap();
    be.upload(input2.as_ref(), bytemuck::cast_slice(&other_values))
        .unwrap();
    be.upload(
        residual_buf.as_ref(),
        bytemuck::cast_slice(&vec![0.125f32; width]),
    )
    .unwrap();
    let first_binding = if alias_output {
        input.as_ref()
    } else {
        first.as_ref()
    };
    let mut bindings = Bindings::new();
    bindings
        .bind(x, input.as_ref())
        .bind(w0, weights[0].as_ref())
        .bind(w1, weights[1].as_ref())
        .bind(y0, first_binding)
        .bind(y1, second.as_ref());
    if let Some(id) = x2 {
        bindings.bind(id, input2.as_ref());
    }
    if let Some(id) = residual {
        bindings.bind(id, residual_buf.as_ref());
    }
    MMV_ROW1_REUSE_HITS.store(0, Ordering::Relaxed);
    be.execute(plan.as_ref(), &bindings).unwrap();
    let hits = MMV_ROW1_REUSE_HITS.load(Ordering::Relaxed);
    if std::env::var_os("MOE4ALL_ROW1_TIMING").is_some()
        && !break_reuse
        && !alias_output
        && !distinct_input
        && !fused_first
        && dtype == DType::Q4_0
        && seed == 1
    {
        for disabled in [true, false, false, true, false, true, true, false] {
            MMV_ROW1_REUSE_DISABLED.store(disabled, Ordering::Relaxed);
            MMV_ROW1_REUSE_HITS.store(0, Ordering::Relaxed);
            let start = std::time::Instant::now();
            for _ in 0..256 {
                be.execute(plan.as_ref(), &bindings).unwrap();
            }
            let elapsed_us = start.elapsed().as_secs_f64() * 1e6 / 256.0;
            let seen = MMV_ROW1_REUSE_HITS.load(Ordering::Relaxed);
            eprintln!(
                "row1 graph disabled={disabled} elapsed_us={elapsed_us:.2} reuse_hits={seen}"
            );
            if disabled {
                assert_eq!(seen, 0);
            } else {
                assert!(seen >= 256);
            }
        }
        MMV_ROW1_REUSE_DISABLED.store(false, Ordering::Relaxed);
    }
    let mut a = vec![0u32; width];
    let mut b = vec![0u32; width];
    be.download(first_binding, bytemuck::cast_slice_mut(&mut a))
        .unwrap();
    be.download(second.as_ref(), bytemuck::cast_slice_mut(&mut b))
        .unwrap();
    assert!(a
        .iter()
        .chain(&b)
        .all(|bits| f32::from_bits(*bits).is_finite()));
    (a, b, hits)
}

#[test]
#[ignore = "requires an explicitly selected Vulkan GPU with int8 dot product"]
fn row1_quant_reuse_respects_input_changes_and_aliases() {
    for legacy in [false, true] {
        let mut cfg = Config::default();
        cfg.device.dev =
            infr_core::config::Config::load_from_layers(&[infr_core::config::env::parse(&|key| {
                std::env::var(key).ok()
            })
            .unwrap()])
            .device
            .dev;
        cfg.kernels.vulkan.mmv_mw = Some(!legacy);
        cfg.kernels.vulkan.mmv_decode = legacy;
        cfg.kernels.vulkan.mmv_fuse_quant = false;
        let dtype = if legacy { DType::Q4K } else { DType::Q4_0 };
        let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
        assert!(be.caps().i8_dot);
        for seed in [1, 123] {
            for fused in [false, true] {
                let expected = evaluate(&be, true, false, false, fused, dtype, seed);
                let reused = evaluate(&be, false, false, false, fused, dtype, seed);
                assert_eq!(expected.2, 0);
                assert!(
                    reused.2 >= 1,
                    "the adjacent pair did not exercise reuse, legacy={legacy}, fused={fused}"
                );
                assert_eq!((&expected.0, &expected.1), (&reused.0, &reused.1));
                let alias_ref = evaluate(&be, true, true, false, fused, dtype, seed);
                let alias = evaluate(&be, false, true, false, fused, dtype, seed);
                assert_eq!(alias.2, 0, "in-place output must invalidate the memo");
                assert_eq!((&alias_ref.0, &alias_ref.1), (&alias.0, &alias.1));
                let distinct = evaluate(&be, false, false, true, fused, dtype, seed);
                assert_eq!(distinct.2, 0, "different input tensor must not reuse");
            }
        }
    }
}
