//! Exercise the public graph path, not just the Q8 recorder method.
use super::*;
use infr_core::{DType, TensorDesc};

fn graph(pos: u32, exact: bool, mismatched_write: bool) -> (Graph, [TensorId; 5]) {
    let mut g = Graph::new();
    g.no_decode_replay = exact;
    let x = g.input(TensorDesc::new(vec![1, 128], DType::F32));
    let w = g.weight(TensorDesc::new(vec![128], DType::F32));
    let p = g.input(TensorDesc::new(vec![1], DType::I32));
    let k = g.input(TensorDesc::new(vec![8, 128], DType::Q8_0));
    let tmp = g.internal(TensorDesc::new(vec![1, 128], DType::F16));
    let q = g.input(TensorDesc::new(vec![1, 128], DType::F16));
    let out = g.output(TensorDesc::new(vec![1, 128], DType::F32));
    g.push(Op::QkNormRope {
        x,
        weight: w,
        positions: p,
        dst: tmp,
        rows: 1,
        n_head: 1,
        head_dim: 128,
        rope_dim: 64,
        theta: 1e4,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
    });
    g.push(Op::WriteKv {
        src: tmp,
        cache: k,
        rows: 1,
        row_stride: 128,
        pos: if mismatched_write { pos + 2 } else { pos },
    });
    g.push(Op::Attention {
        q,
        k_cache: k,
        v_cache: k,
        dst: out,
        rows: 1,
        kv_len: pos + 1,
        n_head: 1,
        n_kv: 1,
        head_dim: 128,
        scale: 1.0,
        mask: AttnMask::SlidingWindow(8),
        pos,
        sinks: None,
    });
    (g, [x, w, p, k, q])
}

#[test]
#[ignore = "parent serial GPU; static/replay flat Q8 K write, ring positions and exact fallback"]
fn gpu_flat_q8_fusion_matches_explicit_store() {
    for replay in [false, true] {
        for (exact, mismatch) in [(false, false), (true, false), (false, true)] {
            if replay && (exact || mismatch) {
                continue;
            }
            let mut references = Vec::new();
            for fused in [false, true] {
                let mut cfg = infr_core::config::Config::default();
                cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap());
                cfg.kernels.vulkan.no_replay = !replay;
                cfg.kernels.vulkan.q8_kv_write_fusion = fused;
                let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
                let upload = |bytes: &[u8], usage| {
                    let b = be.alloc(bytes.len(), usage).unwrap();
                    be.upload(b.as_ref(), bytes).unwrap();
                    b
                };
                for (case, pos) in [0u32, 7, 8, 150003].into_iter().enumerate() {
                    let (g, ids) = graph(pos, exact, mismatch);
                    let x = upload(
                        bytemuck::cast_slice(&infr_testkit::gen_f32(128, 7)),
                        BufferUsage::Activations,
                    );
                    let w = upload(
                        bytemuck::cast_slice(&vec![1.1f32; 128]),
                        BufferUsage::Weights,
                    );
                    let p = upload(bytemuck::cast_slice(&[pos]), BufferUsage::Staging);
                    let k = upload(&vec![0x59; 8 * 128 / 32 * 34 + 64], BufferUsage::KvCache);
                    let q = upload(&[0u8; 256], BufferUsage::Activations);
                    let output = be.alloc(128 * 4, BufferUsage::Readback).unwrap();
                    let mut bindings = Bindings::new();
                    for (id, buf) in ids.into_iter().zip([
                        x.as_ref(),
                        w.as_ref(),
                        p.as_ref(),
                        k.as_ref(),
                        q.as_ref(),
                    ]) {
                        bindings.bind(id, buf);
                    }
                    bindings.bind(TensorId(6), output.as_ref());
                    let plan = be.compile(&g).unwrap();
                    assert_eq!(
                        plan.as_any()
                            .downcast_ref::<VkDecodePlan>()
                            .unwrap()
                            .eligible,
                        replay
                    );
                    for pass in 0..2 {
                        be.upload(
                            x.as_ref(),
                            bytemuck::cast_slice(&infr_testkit::gen_f32(128, 19 + pass)),
                        )
                        .unwrap();
                        be.execute(plan.as_ref(), &bindings).unwrap();
                        let mut result = vec![0; k.len_bytes()];
                        be.download(k.as_ref(), &mut result).unwrap();
                        assert!(result[8 * 128 / 32 * 34..].iter().all(|&b| b == 0x59));
                        if fused {
                            let reference: &Vec<u8> = &references[case * 2 + pass];
                            if exact || mismatch {
                                assert_eq!(&result, reference);
                            } else {
                                // Different dispatch boundaries can round one Q8 code at a tie.
                                // Check dequantized error within one step, and exact untouched rows.
                                let written = |row: usize| {
                                    (0..=if replay { pass } else { 0 })
                                        .any(|step| (pos as usize + step) % 8 == row)
                                };
                                for element in 0..8 * 128 {
                                    if !written(element / 128) {
                                        assert_eq!(result[element], reference[element]);
                                        continue;
                                    }
                                    let scale = 8 * 128 + element / 32 * 2;
                                    let decode = |bytes: &[u8]| {
                                        let d = half::f16::from_bits(u16::from_le_bytes(
                                            bytes[scale..scale + 2].try_into().unwrap(),
                                        ))
                                        .to_f32();
                                        (bytes[element] as i8 as f32 * d, d)
                                    };
                                    let (a, ad) = decode(&result);
                                    let (b, bd) = decode(reference);
                                    assert!((a - b).abs() <= 1.01 * ad.max(bd), "replay={replay} pos={pos} pass={pass} elem={element}: {a} vs {b}");
                                }
                                for block in 0..8 * 4 {
                                    if !written(block / 4) {
                                        let index = 8 * 128 + block * 2;
                                        assert_eq!(
                                            result[index..index + 2],
                                            reference[index..index + 2]
                                        );
                                    }
                                }
                            }
                        } else {
                            references.push(result);
                        }
                    }
                }
                assert_eq!(
                    be.built_kernel_names().contains(&if replay {
                        "qk_norm_rope_dyn_q8_bda"
                    } else {
                        "qk_norm_rope_q8_bda"
                    }),
                    fused && !exact && !mismatch
                );
            }
        }
    }
}
