//! The gate projection fusion must have one policy in static and params replay.
use super::*;
use infr_core::{DType, TensorDesc};

fn graph(rows: usize) -> (Graph, [TensorId; 8]) {
    let mut g = Graph::new();
    let f = |shape: Vec<usize>| TensorDesc::new(shape, DType::F32);
    let x = g.input(f(vec![rows, 64]));
    let w = g.weight(f(vec![16, 64]));
    let up = g.input(f(vec![rows, 21]));
    let out = g.output(f(vec![rows, 16]));
    let positions = g.input(TensorDesc::new(vec![1], DType::I32));
    let rope = g.input(f(vec![1, 8]));
    let roped = g.internal(TensorDesc::new(vec![1, 8], DType::F16));
    let k = g.input(TensorDesc::new(vec![2, 8], DType::F16));
    let v = g.input(TensorDesc::new(vec![2, 8], DType::F16));
    let a = g.internal(f(vec![1, 8]));
    g.push(Op::Linear {
        x,
        weight: w,
        dst: out,
        m: rows as u32,
        in_f: 64,
        out_f: 16,
        w_off: 0,
    });
    g.push(Op::GatedAct {
        gate: out,
        up,
        dst: out,
        rows: rows as u32,
        nff: 16,
        act: Activation::Gelu,
        up_off: 2,
        up_stride: 21,
        gate_stride: 0,
        gate_block_width: 0,
        swiglu_clamp: None,
    });
    g.push(Op::Rope {
        x: rope,
        positions,
        dst: roped,
        rows: 1,
        n_head: 1,
        head_dim: 8,
        rope_dim: 8,
        theta: 1e4,
        freq_factors: None,
        x_stride: 0,
        neox: false,
        backward: false,
    });
    g.push(Op::Attention {
        q: roped,
        k_cache: k,
        v_cache: v,
        dst: a,
        rows: 1,
        kv_len: 1,
        n_head: 1,
        n_kv: 1,
        head_dim: 8,
        scale: 1.0,
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
    });
    (g, [x, w, up, out, positions, rope, k, v])
}
#[test]
fn e2b_fusion_requires_plain_unclamped_matching_rows() {
    let (g, _) = graph(2);
    assert!(e2b_gate_at(&g, 0).is_some());
    let mut shifted = g.clone();
    if let Op::Linear { w_off, .. } = &mut shifted.ops[0] {
        *w_off = 4;
    }
    assert!(e2b_gate_at(&shifted, 0).is_none());
    for case in 0..4 {
        let mut bad = g.clone();
        if let Op::GatedAct {
            rows,
            gate_stride,
            gate_block_width,
            swiglu_clamp,
            ..
        } = &mut bad.ops[1]
        {
            match case {
                0 => *rows = 1,
                1 => *gate_stride = 32,
                2 => *gate_block_width = 8,
                _ => *swiglu_clamp = Some(1.0),
            }
        }
        assert!(e2b_gate_at(&bad, 0).is_none());
    }
    assert!(e2b_gate_at(&graph(5).0, 0).is_none());
}
#[test]
#[ignore = "parent serial Vulkan GPU; static/replay fusion, strided inputs, alias fallback and guards"]
fn gpu_e2b_fusion_static_and_replay_match_host() {
    for replay in [false, true] {
        for rows in [1usize, 2, 4] {
            for alias in [false, true] {
                let mut cfg = infr_core::config::Config::default();
                cfg.device.dev =
                    Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select idle GPU"));
                cfg.kernels.vulkan.no_replay = !replay;
                let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
                let (mut g, ids) = graph(rows);
                if alias {
                    if let Op::GatedAct {
                        up_off, up_stride, ..
                    } = &mut g.ops[1]
                    {
                        *up_off = 0;
                        *up_stride = 16;
                    }
                }
                let x = infr_testkit::gen_f32(rows * 64, 7);
                let weights = infr_testkit::gen_f32(64 * 16, 29);
                let up = infr_testkit::gen_f32(rows * 21, 13);
                let upload = |bytes: &[u8], usage| {
                    let b = be.alloc(bytes.len(), usage).unwrap();
                    be.upload(b.as_ref(), bytes).unwrap();
                    b
                };
                let xb = upload(bytemuck::cast_slice(&x), BufferUsage::Activations);
                let wb = upload(bytemuck::cast_slice(&weights), BufferUsage::Weights);
                let ub = upload(bytemuck::cast_slice(&up), BufferUsage::Activations);
                let output = upload(&vec![0x59; (rows * 21 + 16) * 4], BufferUsage::Readback);
                let pos = upload(bytemuck::cast_slice(&[0u32]), BufferUsage::Staging);
                let rope = upload(bytemuck::cast_slice(&[0.1f32; 8]), BufferUsage::Activations);
                let kv = upload(bytemuck::cast_slice(&[0u16; 16]), BufferUsage::Activations);
                let mut bindings = Bindings::new();
                for (id, b) in [
                    (ids[0], xb.as_ref()),
                    (ids[1], wb.as_ref()),
                    (ids[2], if alias { output.as_ref() } else { ub.as_ref() }),
                    (ids[3], output.as_ref()),
                    (ids[4], pos.as_ref()),
                    (ids[5], rope.as_ref()),
                    (ids[6], kv.as_ref()),
                    (ids[7], kv.as_ref()),
                ] {
                    bindings.bind(id, b);
                }
                let plan = be.compile(&g).unwrap();
                assert_eq!(
                    plan.as_any()
                        .downcast_ref::<VkDecodePlan>()
                        .unwrap()
                        .eligible,
                    replay
                );
                let dot = infr_testkit::ref_linear(&x, &weights, rows, 64, 16);
                for pass in 0..2 {
                    let data: Vec<f32> = up.iter().map(|v| v * (pass + 1) as f32).collect();
                    be.upload(ub.as_ref(), bytemuck::cast_slice(&data)).unwrap();
                    be.execute(plan.as_ref(), &bindings).unwrap();
                    let mut bytes = vec![0u8; output.len_bytes()];
                    be.download(output.as_ref(), &mut bytes).unwrap();
                    for (i, &value) in dot.iter().enumerate() {
                        let gelu = 0.5
                            * value
                            * (1.0
                                + (0.7978846 * (value + 0.044715 * value * value * value)).tanh());
                        let expected = gelu
                            * if alias {
                                value
                            } else {
                                data[2 + (i / 16) * 21 + i % 16]
                            };
                        let actual =
                            f32::from_le_bytes(bytes[i * 4..i * 4 + 4].try_into().unwrap());
                        assert!(
                            (actual - expected).abs() < 2e-4 + 2e-4 * expected.abs(),
                            "replay={replay} rows={rows} alias={alias}: {actual} vs {expected}"
                        );
                    }
                    assert!(bytes[rows * 16 * 4..].iter().all(|&b| b == 0x59));
                }
                assert_eq!(be.built_kernel_names().contains(&"e2b_gate"), !alias);
            }
        }
    }
}
