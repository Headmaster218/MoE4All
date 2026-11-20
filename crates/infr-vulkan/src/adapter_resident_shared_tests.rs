//! Actual resident graph parity: exact six-op shared tail, independent rows, real quant bytes.
use super::*;
use infr_core::{DType, TensorDesc};
const K: usize = 256;
const N: usize = 256;
const EXP: usize = 4;
const USED: usize = 2;
struct SharedGraph {
    graph: Graph,
    x: TensorId,
    routing: TensorId,
    router: TensorId,
    roles: [TensorId; 3],
    scalar: TensorId,
    shared: [TensorId; 3],
    out: TensorId,
}

impl SharedGraph {
    fn new(rows: usize, dtype: DType) -> Self {
        Self::new_width(rows, dtype, N)
    }

    fn new_width(rows: usize, dtype: DType, nff: usize) -> Self {
        let mut graph = Graph::new();
        graph.mtp_verify = false;
        let f32_desc = |n| TensorDesc::new(vec![n], DType::F32);
        let x = graph.input(f32_desc(rows * K));
        let routing = graph.input(f32_desc(rows * K));
        let router = graph.weight(f32_desc(EXP * K));
        // K-quants require a complete 256-value input row. FlashNext's 640-wide Down
        // uses a 32-value format; using Q6_K here would make the CPU oracle row invalid.
        let down_dtype = if nff.is_multiple_of(256) {
            DType::Q6K
        } else {
            DType::Iq4Nl
        };
        let roles = [dtype, dtype, down_dtype]
            .map(|dtype| graph.weight(TensorDesc::new(vec![EXP * K * nff], dtype)));
        let scalar = graph.weight(f32_desc(K));
        let shared =
            std::array::from_fn(|_| graph.weight(TensorDesc::new(vec![K * nff], DType::Q8_0)));
        let moe = graph.internal(f32_desc(rows * K));
        let gate = graph.internal(f32_desc(rows));
        let gbuf = graph.internal(f32_desc(rows * nff));
        let ubuf = graph.internal(f32_desc(rows * nff));
        let act = graph.internal(f32_desc(rows * nff));
        let down = graph.internal(f32_desc(rows * K));
        let out = graph.output(f32_desc(rows * K));
        graph.push(Op::MoeFfn {
            x,
            router_x: routing,
            router,
            gate_exps: roles[0],
            up_exps: roles[1],
            down_exps: roles[2],
            dst: moe,
            ne: K as u32,
            n_expert: EXP as u32,
            n_used: USED as u32,
            n_ff_exp: nff as u32,
            down_scale: None,
            fused_gate_up: false,
            scale: 1.0,
            act: Activation::Silu,
            gating: infr_core::graph::MoeGating::Softmax,
            norm_w: true,
            weight_before: false,
            ep_band: None,
            exp_probs_b: None,
            n_expert_groups: 0,
            n_expert_groups_used: 0,
            swiglu_clamp: None,
            expert_ids: None,
        });
        graph.push(Op::Linear {
            x,
            weight: scalar,
            dst: gate,
            m: rows as u32,
            in_f: K as u32,
            out_f: 1,
            w_off: 0,
        });
        for (dst, weight) in [(gbuf, shared[0]), (ubuf, shared[1])] {
            graph.push(Op::Linear {
                x,
                weight,
                dst,
                m: rows as u32,
                in_f: K as u32,
                out_f: nff as u32,
                w_off: 0,
            });
        }
        graph.push(Op::GatedAct {
            gate: gbuf,
            up: ubuf,
            dst: act,
            rows: rows as u32,
            nff: nff as u32,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        graph.push(Op::Linear {
            x: act,
            weight: shared[2],
            dst: down,
            m: rows as u32,
            in_f: nff as u32,
            out_f: K as u32,
            w_off: 0,
        });
        graph.push(Op::MoeSharedExpertAdd {
            moe,
            shexp: down,
            gate,
            dst: out,
            rows: rows as u32,
            n: K as u32,
        });
        Self {
            graph,
            x,
            routing,
            router,
            roles,
            scalar,
            shared,
            out,
        }
    }
}

#[test]
#[ignore = "requires Vulkan device 0"]
fn resident_shared_graph_rows_and_formats() {
    let be = VulkanBackend::new_on(0).unwrap();
    for rows in [1, 2, 4, 8] {
        for dtype in [
            DType::Q4K,
            DType::Q5K,
            DType::Q6K,
            DType::Q8_0,
            DType::Iq2S,
            DType::Iq3S,
        ] {
            let f = SharedGraph::new(rows, dtype);
            let recognized = paged_moe_shared_at(&f.graph, 0).is_some();
            assert_eq!(
                recognized,
                rows > 1 || matches!(dtype, DType::Q5K | DType::Q6K | DType::Iq2S | DType::Iq3S)
            );
            let vals = |n: usize, scale: f32| {
                (0..n)
                    .map(|i| ((i * 17 % 131) as f32 - 65.0) * scale)
                    .collect::<Vec<_>>()
            };
            let mut bound = vec![
                (f.x, bytemuck::cast_slice(&vals(rows * K, 0.002)).to_vec()),
                (
                    f.routing,
                    bytemuck::cast_slice(&vals(rows * K, 0.003)).to_vec(),
                ),
                (
                    f.router,
                    bytemuck::cast_slice(&vals(EXP * K, 0.001)).to_vec(),
                ),
                (f.scalar, bytemuck::cast_slice(&vals(K, 0.001)).to_vec()),
            ];
            for (index, id) in f.roles.iter().chain(&f.shared).enumerate() {
                bound.push((
                    *id,
                    infr_testkit::synth_weight(
                        f.graph.desc(*id).dtype,
                        f.graph.desc(*id).numel(),
                        42 + index as u32,
                    ),
                ));
            }
            let got = infr_testkit::run_graph(&be, &f.graph, &bound, f.out, rows * K);
            // The identity op breaks the peephole without changing the FFN math.
            let mut plain = f.graph.clone();
            plain.ops.insert(
                1,
                Op::Scale {
                    x: f.x,
                    dst: f.x,
                    n: (rows * K) as u32,
                    s: 1.0,
                },
            );
            assert!(paged_moe_shared_at(&plain, 0).is_none());
            let expected = infr_testkit::run_graph(&be, &plain, &bound, f.out, rows * K);
            let max = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
                .fold(0.0f32, f32::max);
            assert!(got.iter().all(|v| v.is_finite()) && expected.iter().all(|v| v.is_finite()));
            assert!(max < 2e-5, "rows={rows} dtype={dtype:?} relative={max}");
            println!(
                "resident shared rows={rows} dtype={dtype:?} fused={recognized} relative={max}"
            );
        }
    }
}

#[test]
#[ignore = "requires Vulkan device 0"]
fn unified_prefill_mmq_matches_cpu_reference() {
    let be = VulkanBackend::new_on(0).unwrap();
    let cpu = infr_cpu::CpuBackend::new();
    for (rows, nff) in [(32usize, 512usize), (128, 640), (256, 1024)] {
        for dtype in [DType::Q4K, DType::Q6K, DType::Iq3S] {
            let f = SharedGraph::new_width(rows, dtype, nff);
            let vals = |n: usize, scale: f32| {
                (0..n)
                    .map(|i| ((i * 17 % 131) as f32 - 65.0) * scale)
                    .collect::<Vec<_>>()
            };
            let mut bound = vec![
                (f.x, bytemuck::cast_slice(&vals(rows * K, 0.002)).to_vec()),
                (
                    f.routing,
                    bytemuck::cast_slice(&vals(rows * K, 0.003)).to_vec(),
                ),
                (
                    f.router,
                    bytemuck::cast_slice(&vals(EXP * K, 0.001)).to_vec(),
                ),
                (f.scalar, bytemuck::cast_slice(&vals(K, 0.001)).to_vec()),
            ];
            for (index, id) in f.roles.iter().chain(&f.shared).enumerate() {
                bound.push((
                    *id,
                    infr_testkit::synth_weight(
                        f.graph.desc(*id).dtype,
                        f.graph.desc(*id).numel(),
                        42 + index as u32,
                    ),
                ));
            }
            assert!(paged_mmq_selected(
                &f.graph,
                &f.graph.ops[0],
                moe_small_m_threshold(&be),
                be.caps().i8_dot
            ));
            let got = infr_testkit::run_graph(&be, &f.graph, &bound, f.out, rows * K);
            let expected = infr_testkit::run_graph(&cpu, &f.graph, &bound, f.out, rows * K);
            // MMQ quantizes intermediate activations to Q8; the independent CPU reference does not.
            let relative_l2 = (got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).powi(2))
                .sum::<f32>()
                / expected.iter().map(|v| v * v).sum::<f32>().max(1e-12))
            .sqrt();
            assert!(got.iter().all(|v| v.is_finite()));
            assert!(
                relative_l2 < 0.04,
                "rows={rows} dtype={dtype:?} relative_l2={relative_l2}"
            );
            println!("UNIFIED_MMQ rows={rows} dtype={dtype:?} relative_l2={relative_l2}");
        }
    }
}

#[test]
#[ignore = "requires Vulkan0; staged immutable MoE must keep params-driven replay"]
fn staged_resident_moe_preserves_existing_replay() -> Result<()> {
    use infr_core::backend::ExecutionStage;
    let be = VulkanBackend::new_on(0)?;
    let mut f = SharedGraph::new(1, DType::Q5K);
    f.graph.ops.truncate(1);
    let Op::MoeFfn { dst, .. } = &mut f.graph.ops[0] else {
        unreachable!()
    };
    *dst = f.out;
    let positions = f.graph.input(TensorDesc::new(vec![1], DType::I32));
    let query = f.graph.internal(TensorDesc::new(vec![K], DType::F16));
    let key = f.graph.input(TensorDesc::new(vec![8 * K], DType::F16));
    let value = f.graph.input(TensorDesc::new(vec![8 * K], DType::F16));
    let output = f.graph.output(TensorDesc::new(vec![K], DType::F32));
    f.graph.push(Op::Rope {
        x: f.out,
        positions,
        dst: query,
        rows: 1,
        n_head: 1,
        head_dim: K as u32,
        rope_dim: K as u32,
        theta: 10000.,
        freq_factors: None,
        x_stride: 0,
        neox: false,
        backward: false,
    });
    f.graph.push(Op::Attention {
        q: query,
        k_cache: key,
        v_cache: value,
        dst: output,
        rows: 1,
        kv_len: 1,
        n_head: 1,
        n_kv: 1,
        head_dim: K as u32,
        scale: 1. / (K as f32).sqrt(),
        mask: AttnMask::Causal,
        pos: 0,
        sinks: None,
    });
    let mut buffers = Vec::new();
    for (index, tensor) in f.graph.tensors.iter().enumerate() {
        if tensor.kind == TensorKind::Internal {
            continue;
        }
        let id = TensorId(index as u32);
        let (usage, bytes) = if tensor.kind == TensorKind::Weight {
            (
                BufferUsage::Weights,
                infr_testkit::synth_weight(
                    tensor.desc.dtype,
                    tensor.desc.numel(),
                    42 + index as u32,
                ),
            )
        } else if id == positions {
            (BufferUsage::Staging, vec![0u8; 4])
        } else if tensor.desc.dtype == DType::F16 {
            (
                BufferUsage::Activations,
                bytemuck::cast_slice(&vec![
                    half::f16::from_f32(0.25).to_bits();
                    tensor.desc.numel()
                ])
                .to_vec(),
            )
        } else {
            (
                BufferUsage::Activations,
                bytemuck::cast_slice(&vec![0.00001f32; tensor.desc.numel()]).to_vec(),
            )
        };
        let buffer = be.alloc(bytes.len(), usage)?;
        be.upload(buffer.as_ref(), &bytes)?;
        buffers.push((id, buffer));
    }
    let mut bindings = Bindings::new();
    for (id, buffer) in &buffers {
        bindings.bind(*id, buffer.as_ref());
    }
    let plan = be.compile(&f.graph)?;
    let compiled = plan.as_any().downcast_ref::<VkDecodePlan>().unwrap();
    assert!(
        compiled.eligible,
        "fixture must exercise the actual replay family"
    );
    assert!(compiled.replay.lock().unwrap().is_none());
    for position in [0i32, 1] {
        be.upload(
            bindings.get(positions).unwrap(),
            bytemuck::bytes_of(&position),
        )?;
        be.execute_staged(
            &[ExecutionStage::new(plan.as_ref(), &bindings)],
            &mut |_| Ok(()),
            None,
        )?;
        assert!(
            compiled.replay.lock().unwrap().is_some(),
            "staged execution discarded the eligible replay family"
        );
        let mut actual = vec![0f32; K];
        be.download(
            bindings.get(output).unwrap(),
            bytemuck::cast_slice_mut(&mut actual),
        )?;
        assert!(
            actual.iter().all(|v| (*v - 0.25).abs() < 1e-4),
            "position={position}, output={:?}",
            &actual[..8]
        );
    }
    Ok(())
}

#[test]
fn resident_shared_declines_exposed_intermediates() {
    let mut f = SharedGraph::new(1, DType::Q5K);
    assert_eq!(paged_moe_shared_candidates(&f.graph, false).count(), 1);
    let Op::MoeFfn { dst, .. } = f.graph.ops[0] else {
        unreachable!()
    };
    let tap = f.graph.output(TensorDesc::new(vec![K], DType::F32));
    f.graph.push(Op::Scale {
        x: dst,
        dst: tap,
        s: 1.0,
        n: K as u32,
    });
    assert_eq!(paged_moe_shared_candidates(&f.graph, false).count(), 0);
}

#[test]
fn resident_shared_reused_layer_scratch_is_not_an_external_consumer() {
    let mut f = SharedGraph::new(1, DType::Q5K);
    f.graph.ops.extend(f.graph.ops.clone());
    assert_eq!(paged_moe_shared_candidates(&f.graph, false).count(), 2);
    let Op::MoeFfn { dst, .. } = f.graph.ops[0] else {
        unreachable!()
    };
    let tap = f.graph.output(TensorDesc::new(vec![K], DType::F32));
    f.graph.push(Op::Scale {
        x: dst,
        dst: tap,
        s: 1.0,
        n: K as u32,
    });
    assert_eq!(paged_moe_shared_candidates(&f.graph, false).count(), 1);
}
