#![cfg(test)]

use super::*;
use infr_core::tensor::{DType, TensorDesc};

#[test]
fn deltanet_norm_v2b_embedded_push_abi_is_twenty_bytes() {
    // Reflect the actual embedded modules without constructing a Vulkan backend.
    for sigmoid in [false, true] {
        let (name, words) = crate::gemm::deltanet_fused_norm_kernel(sigmoid);
        assert_eq!(words.first(), Some(&0x0723_0203));
        let mut inst = Vec::new();
        let mut at = 5;
        while at < words.len() {
            let count = (words[at] >> 16) as usize;
            assert!(count > 0 && at + count <= words.len(), "malformed {name}");
            inst.push((words[at] & 0xffff, &words[at..at + count]));
            at += count;
        }
        // OpVariable -> OpTypePointer(PushConstant=9) -> OpTypeStruct.
        let vars: Vec<_> = inst
            .iter()
            .filter(|(op, w)| *op == 59 && w.len() >= 4 && w[3] == 9)
            .collect();
        assert_eq!(vars.len(), 1, "{name}: expected one push block");
        let pointer = inst
            .iter()
            .find(|(op, w)| *op == 32 && w.len() == 4 && w[1] == vars[0].1[1])
            .expect("push pointer type");
        assert_eq!(pointer.1[2], 9);
        let structure = inst
            .iter()
            .find(|(op, w)| *op == 30 && w[1] == pointer.1[3])
            .expect("push struct type");
        assert_eq!(structure.1.len(), 7, "{name}: expected five scalar fields");
        for member in 0..5usize {
            assert!(
                inst.iter().any(|(op, w)| {
                    *op == 72
                        && w.len() == 5
                        && w[1] == structure.1[1]
                        && w[2] == member as u32
                        && w[3] == 35
                        && w[4] == (member * 4) as u32
                }),
                "{name}: wrong offset for push member {member}"
            );
            let scalar = structure.1[2 + member];
            assert!(
                inst.iter().any(|(op, w)| {
                    if member < 2 {
                        *op == 21 && w.len() == 4 && w[1] == scalar && w[2] == 32 && w[3] == 0
                    } else {
                        *op == 22 && w.len() == 3 && w[1] == scalar && w[2] == 32
                    }
                }),
                "{name}: wrong scalar type for push member {member}"
            );
        }
    }
    let kd = 128usize;
    assert_eq!((1.0f32 / (kd as f32).sqrt()).to_bits(), 0x3db5_04f3);
}

#[test]
fn row_and_workgroup_variants_keep_their_declared_shader_abi() {
    for sigmoid in [false, true] {
        for independent in [false, true] {
            for small in [false, true] {
                let (name, words) =
                    crate::gemm::deltanet_fused_norm_shape_kernel(sigmoid, independent, small);
                let mut at = 5;
                let mut inst = Vec::new();
                while at < words.len() {
                    let len = (words[at] >> 16) as usize;
                    assert!(len > 0 && at + len <= words.len(), "malformed {name}");
                    inst.push((words[at] & 0xffff, &words[at..at + len]));
                    at += len;
                }
                let variable = inst
                    .iter()
                    .find(|(op, w)| *op == 59 && w.len() >= 4 && w[3] == 9)
                    .unwrap();
                let pointer = inst
                    .iter()
                    .find(|(op, w)| *op == 32 && w.len() == 4 && w[1] == variable.1[1])
                    .unwrap();
                let structure = inst
                    .iter()
                    .find(|(op, w)| *op == 30 && w[1] == pointer.1[3])
                    .unwrap();
                let fields = if independent { 7 } else { 5 };
                assert_eq!(structure.1.len(), fields + 2, "{name}: push fields");
                for member in 0..fields {
                    assert!(
                        inst.iter().any(|(op, w)| *op == 72
                            && w.len() == 5
                            && w[1] == structure.1[1]
                            && w[2] == member as u32
                            && w[3] == 35
                            && w[4] == member as u32 * 4),
                        "{name}: member offset {member}"
                    );
                }
                let group = if small { 128 } else { 256 };
                assert!(
                    inst.iter().any(|(op, w)| *op == 16
                        && w.len() == 6
                        && w[2] == 17
                        && w[3..] == [group, 1, 1]),
                    "{name}: local workgroup"
                );
            }
        }
    }
}

fn graph(nv: u32, act: Activation) -> Graph {
    let mut g = Graph::new();
    let qkv = g.input(TensorDesc::new(vec![(32 + nv as usize) * 128], DType::F32));
    let b = g.input(TensorDesc::new(vec![nv as usize], DType::F32));
    let a = g.input(TensorDesc::new(vec![nv as usize], DType::F32));
    let ac = g.weight(TensorDesc::new(vec![nv as usize], DType::F32));
    let dt = g.weight(TensorDesc::new(vec![nv as usize], DType::F32));
    let state = g.input(TensorDesc::new(vec![nv as usize, 128, 128], DType::F32));
    let out = g.internal(TensorDesc::new(vec![nv as usize * 128], DType::F32));
    let gate = g.input(TensorDesc::new(vec![nv as usize * 128], DType::F32));
    let w = g.weight(TensorDesc::new(vec![128], DType::F32));
    g.push(Op::DeltaNet {
        q: qkv,
        k: qkv,
        v: qkv,
        b,
        a,
        a_coef: ac,
        dt_bias: dt,
        state,
        state_trace: None,
        dst: out,
        rows: 1,
        n_vhead: nv,
        n_khead: 16,
        head_k: 128,
        head_v: 128,
        eps: 1e-6,
        src_stride: 0,
    });
    g.push(Op::GatedRmsNorm {
        x: out,
        weight: w,
        gate,
        dst: out,
        rows: 1,
        n_head: nv,
        head_dim: 128,
        eps: 1e-6,
        act,
    });
    g
}

#[test]
fn all_measured_head_ratios_and_both_gates_match() {
    for nv in [32, 48, 64] {
        for act in [Activation::Silu, Activation::Sigmoid] {
            let g = graph(nv, act);
            let matched = deltanet_norm_pair(&g, 0).expect("measured one-row contract");
            assert_eq!(matched.sigmoid, act == Activation::Sigmoid);
            assert_eq!(matched.eps, 1e-6);
            assert!(deltanet_norm_pair(&g, 1).is_none());
            assert!(deltanet_norm_pair(&g, usize::MAX).is_none());
        }
    }
}

fn independent_graph(nv: u32, act: Activation, lanes: u32) -> Graph {
    let mut g = graph(nv, act);
    g.independent_rows = true;
    g.sequence_spans = (0..lanes)
        .map(|row| SequenceSpan {
            row_start: row,
            rows: 1,
            start_pos: row * 37,
        })
        .collect();
    for id in [0, 1, 2, 6, 7] {
        g.tensors[id].desc.shape[0] *= lanes as usize;
    }
    if let Op::DeltaNet { rows, .. } = &mut g.ops[0] {
        *rows = lanes;
    }
    if let Op::GatedRmsNorm { rows, .. } = &mut g.ops[1] {
        *rows = lanes;
    }
    g
}

#[test]
fn independent_decode_only_accepts_complete_single_token_spans() {
    for lanes in [1, 2, 4, 8] {
        let g = independent_graph(48, Activation::Sigmoid, lanes);
        assert!(deltanet_norm_pair(&g, 0).is_some());
        let mut bad = g.clone();
        bad.sequence_spans[0].rows = 2;
        assert!(deltanet_norm_pair(&bad, 0).is_none());
        let mut bad = g.clone();
        bad.sequence_spans[0].row_start = 1;
        assert!(deltanet_norm_pair(&bad, 0).is_none());
        let mut bad = g.clone();
        bad.sequence_spans.pop();
        assert!(deltanet_norm_pair(&bad, 0).is_none());
        let mut bad = g;
        bad.mtp_verify = true;
        assert!(deltanet_norm_pair(&bad, 0).is_none());
    }
}

#[test]
#[ignore = "serialized XTX rotating-state module benchmark"]
fn independent_recurrent_norm_rotating_module() {
    let index = std::env::var("INFR_TEST_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .unwrap();
    let be = VulkanBackend::new_on(index).unwrap();
    assert!(be.capabilities().name.contains("7900 XTX"));
    let upload = |n: usize, seed: usize, usage| {
        let values: Vec<_> = (0..n)
            .map(|i| ((i * 13 + seed * 31) as f32 * 0.021).sin() * 0.3)
            .collect();
        let b = be.alloc(n * 4, usage).unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice(&values))
            .unwrap();
        b
    };
    for (nv, sigmoid) in [(32usize, false), (48, true), (64, false)] {
        for lanes in [1usize, 2, 4, 8] {
            let stride = (32 + nv) * 128;
            let x = upload(lanes * stride, 0, BufferUsage::Activations);
            let beta = upload(lanes * nv, 1, BufferUsage::Activations);
            let alpha = upload(lanes * nv, 2, BufferUsage::Activations);
            let ac = upload(nv, 3, BufferUsage::Activations);
            be.upload(ac.as_ref(), bytemuck::cast_slice(&vec![-0.2f32; nv]))
                .unwrap();
            let dt = upload(nv, 4, BufferUsage::Activations);
            let norm = upload(128, 5, BufferUsage::Activations);
            let gate = upload(lanes * nv * 128, 6, BufferUsage::Activations);
            let out = upload(lanes * nv * 128, 7, BufferUsage::Activations);
            let states: Vec<_> = (0..64)
                .map(|bank| upload(nv * 16384, bank + 8, BufferUsage::KvCache))
                .collect();
            let stages = 64 / lanes;
            let cmds: Vec<_> = (0..2)
                .map(|side| {
                    let rec = be.recorder_persistent().unwrap();
                    for stage in 0..stages {
                        for lane in 0..lanes {
                            let state = states[stage * lanes + lane].as_ref();
                            if side == 0 {
                                rec.deltanet_strided_off(
                                    x.as_ref(),
                                    x.as_ref(),
                                    x.as_ref(),
                                    beta.as_ref(),
                                    alpha.as_ref(),
                                    ac.as_ref(),
                                    dt.as_ref(),
                                    state,
                                    out.as_ref(),
                                    1,
                                    nv,
                                    16,
                                    128,
                                    128,
                                    1e-6,
                                    stride,
                                    lane * stride,
                                    lane * nv,
                                    lane * nv,
                                    lane * nv * 128,
                                );
                            } else {
                                rec.deltanet_gated_norm(
                                    x.as_ref(),
                                    beta.as_ref(),
                                    alpha.as_ref(),
                                    ac.as_ref(),
                                    dt.as_ref(),
                                    norm.as_ref(),
                                    gate.as_ref(),
                                    state,
                                    out.as_ref(),
                                    nv,
                                    16,
                                    1e-6,
                                    1e-6,
                                    sigmoid,
                                    Some(lane),
                                );
                            }
                        }
                        if side == 0 {
                            if sigmoid {
                                rec.rmsnorm_gate_sigmoid(
                                    out.as_ref(),
                                    norm.as_ref(),
                                    gate.as_ref(),
                                    out.as_ref(),
                                    lanes * nv,
                                    128,
                                    1e-6,
                                );
                            } else {
                                rec.rmsnorm_gate(
                                    out.as_ref(),
                                    norm.as_ref(),
                                    gate.as_ref(),
                                    out.as_ref(),
                                    lanes * nv,
                                    128,
                                    1e-6,
                                );
                            }
                        }
                    }
                    rec.finish_record().unwrap()
                })
                .collect();
            for cmd in &cmds {
                cmd.replay().unwrap();
            }
            let mut samples = [Vec::new(), Vec::new()];
            for _ in 0..5 {
                for side in [0, 1, 1, 0] {
                    let start = std::time::Instant::now();
                    cmds[side].replay_n(3).unwrap();
                    samples[side].push(start.elapsed().as_secs_f64() * 1e6 / (stages as f64 * 3.0));
                }
            }
            for sample in &mut samples {
                sample.sort_by(f64::total_cmp);
            }
            let old = samples[0][5];
            let new = samples[1][5];
            eprintln!("GDN_COLD_ROWS nv={nv} sigmoid={sigmoid} lanes={lanes} state_bytes={} split_us={old:.3} fused_us={new:.3} gain_pct={:.2} samples={samples:?}",64*nv*16384*4,(old/new-1.0)*100.0);
        }
    }
}

#[test]
#[ignore = "serialized XTX numerical and untraced module qualification"]
fn independent_recurrent_norm_matches_split_and_measures() {
    use std::time::Instant;
    let index = std::env::var("INFR_TEST_DEVICE")
        .unwrap_or_else(|_| "0".into())
        .parse()
        .unwrap();
    let mut cfg = (*VulkanBackend::cfg_from_env().unwrap()).clone();
    cfg.spec.mtp = false;
    cfg.kernels.vulkan.delta_strided = true;
    cfg.kernels.vulkan.delta_fused_norm = false;
    let baseline = VulkanBackend::new_on_with(index, Arc::new(cfg.clone())).unwrap();
    cfg.kernels.vulkan.delta_fused_norm = true;
    let candidate = VulkanBackend::new_on_with(index, Arc::new(cfg)).unwrap();
    assert!(candidate.capabilities().name.contains("7900 XTX"));
    assert!(deltanet_norm_enabled(&candidate));
    for nv in [32usize, 48, 64] {
        for act in [Activation::Silu, Activation::Sigmoid] {
            for lanes in [1usize, 2, 4, 8] {
                let mut g = independent_graph(nv as u32, act, lanes as u32);
                let normal = TensorId(6);
                let output = g.output(g.desc(normal).clone());
                g.push(Op::Copy {
                    src: normal,
                    src_off: 0,
                    dst: output,
                    dst_off: 0,
                    n: (lanes * nv * 128) as u32,
                });
                let mut all_buffers = Vec::new();
                let mut plans = Vec::new();
                for be in [&baseline, &candidate] {
                    let mut inputs = Vec::new();
                    for (id, tensor) in g.tensors.iter().enumerate() {
                        if tensor.kind == TensorKind::Internal || id == 5 {
                            continue;
                        }
                        let data: Vec<_> = (0..tensor.desc.numel())
                            .map(|i| {
                                if id == 3 {
                                    -0.2
                                } else if id == 8 {
                                    1.0 + (i as f32 * 0.19).sin() * 0.3
                                } else {
                                    ((i * 17 + id * 79) as f32 * 0.021).sin() * 0.7
                                }
                            })
                            .collect();
                        let buffer = be.alloc(data.len() * 4, BufferUsage::Activations).unwrap();
                        be.upload(buffer.as_ref(), bytemuck::cast_slice(&data))
                            .unwrap();
                        inputs.push((TensorId(id as u32), buffer));
                    }
                    let mut states = Vec::new();
                    for lane in 0..lanes {
                        let data: Vec<_> = (0..nv * 128 * 128)
                            .map(|i| ((i * 7 + lane * 67) as f32 * 0.012).sin() * 0.3)
                            .collect();
                        let buffer = be.alloc(data.len() * 4, BufferUsage::KvCache).unwrap();
                        be.upload(buffer.as_ref(), bytemuck::cast_slice(&data))
                            .unwrap();
                        states.push(buffer);
                    }
                    plans.push(be.compile(&g).unwrap());
                    all_buffers.push((inputs, states));
                }
                let binds: Vec<_> = all_buffers
                    .iter()
                    .map(|(inputs, states)| {
                        let mut bindings = Bindings::new();
                        for (id, buffer) in inputs {
                            bindings.bind(*id, buffer.as_ref());
                        }
                        bindings
                            .bind_rows(TensorId(5), states.iter().map(|b| b.as_ref()).collect());
                        bindings
                    })
                    .collect();
                // Repeated mutation catches wrong lane bindings and cumulative state drift.
                for step in 0..8 {
                    baseline.execute(plans[0].as_ref(), &binds[0]).unwrap();
                    candidate.execute(plans[1].as_ref(), &binds[1]).unwrap();
                    for id in [output, TensorId(5)] {
                        let count = if id == output { 1 } else { lanes };
                        for lane in 0..count {
                            let a = if id == output {
                                binds[0].get(output).unwrap()
                            } else {
                                binds[0].get_rows(id).unwrap()[lane]
                            };
                            let b = if id == output {
                                binds[1].get(output).unwrap()
                            } else {
                                binds[1].get_rows(id).unwrap()[lane]
                            };
                            let mut expected = vec![0u8; a.len_bytes()];
                            let mut actual = vec![0u8; b.len_bytes()];
                            baseline.download(a, &mut expected).unwrap();
                            candidate.download(b, &mut actual).unwrap();
                            assert_eq!(actual, expected, "nv={nv} act={act:?} lanes={lanes} step={step} tensor={id:?} lane={lane}");
                        }
                    }
                }
                let mut samples = [Vec::new(), Vec::new()];
                for _ in 0..3 {
                    for side in [0, 1, 1, 0] {
                        let be = [&baseline, &candidate][side];
                        let start = Instant::now();
                        for _ in 0..24 {
                            be.execute(plans[side].as_ref(), &binds[side]).unwrap();
                        }
                        samples[side].push(start.elapsed().as_secs_f64() * 1e6 / 24.0);
                    }
                }
                for s in &mut samples {
                    s.sort_by(f64::total_cmp);
                }
                let old = samples[0][3];
                let new = samples[1][3];
                eprintln!("GDN_ROWS nv={nv} gate={act:?} lanes={lanes} split_us={old:.3} fused_us={new:.3} gain_pct={:.2} output_state_bit_exact=true samples={samples:?}", (old/new-1.0)*100.0);
            }
        }
    }
}

#[test]
#[ignore = "requires the measured Vulkan GPU"]
fn recurrent_norm_fusion_keeps_speculative_runtime_on_original_path() {
    let mut cfg = (*VulkanBackend::cfg_from_env().unwrap()).clone();
    cfg.kernels.vulkan.delta_fused_norm = true;
    cfg.kernels.vulkan.delta_strided = true;
    cfg.spec.mtp = true;
    let backend = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
    assert!(backend.prefers_deltanet_fused_norm());
    assert!(!deltanet_norm_enabled(&backend));
}

#[test]
fn state_batch_dtype_alias_and_trace_fallbacks_are_preserved() {
    for case in 0..14 {
        let mut g = graph(48, Activation::Sigmoid);
        match case {
            0 => g.independent_rows = true,
            1 => g.mtp_verify = true,
            2 => {
                if let Op::DeltaNet { rows, .. } = &mut g.ops[0] {
                    *rows = 2;
                }
            }
            3 => {
                if let Op::DeltaNet {
                    state_trace, state, ..
                } = &mut g.ops[0]
                {
                    *state_trace = Some(*state);
                }
            }
            4 => {
                if let Op::DeltaNet { k, b, .. } = &mut g.ops[0] {
                    *k = *b;
                }
            }
            5 => {
                if let Op::DeltaNet { n_vhead, .. } = &mut g.ops[0] {
                    *n_vhead = 16;
                }
            }
            6 => {
                if let Op::DeltaNet { head_k, .. } = &mut g.ops[0] {
                    *head_k = 64;
                }
            }
            7 => {
                if let Op::GatedRmsNorm { rows, .. } = &mut g.ops[1] {
                    *rows = 2;
                }
            }
            8 => {
                if let Op::GatedRmsNorm { n_head, .. } = &mut g.ops[1] {
                    *n_head = 32;
                }
            }
            9 => {
                if let Op::GatedRmsNorm { act, .. } = &mut g.ops[1] {
                    *act = Activation::Gelu;
                }
            }
            10 => {
                if let Op::GatedRmsNorm { dst, gate, .. } = &mut g.ops[1] {
                    *dst = *gate;
                }
            }
            11 => {
                if let Op::GatedRmsNorm { weight, .. } = &g.ops[1] {
                    g.tensors[weight.0 as usize].kind = TensorKind::Internal;
                }
            }
            12 => {
                if let Op::DeltaNet { q, .. } = &g.ops[0] {
                    g.tensors[q.0 as usize].desc.dtype = DType::F16;
                }
            }
            13 => {
                if let Op::GatedRmsNorm { gate, dst, .. } = &mut g.ops[1] {
                    *gate = *dst;
                }
            }
            _ => unreachable!(),
        }
        assert!(
            deltanet_norm_pair(&g, 0).is_none(),
            "unsafe pattern {case} fused"
        );
    }
}

#[test]
#[ignore = "parent-serialized RX7900XTX complete-graph parity"]
fn deltanet_norm_complete_graph_matches_split() {
    let mut cfg = (*VulkanBackend::cfg_from_env().unwrap()).clone();
    cfg.spec.mtp = false;
    cfg.kernels.vulkan.delta_strided = true;
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    cfg.kernels.vulkan.delta_fused_norm = false;
    let baseline = VulkanBackend::new_with(std::sync::Arc::new(cfg.clone())).unwrap();
    cfg.kernels.vulkan.delta_fused_norm = true;
    let candidate = VulkanBackend::new_with(std::sync::Arc::new(cfg)).unwrap();
    assert!(!deltanet_norm_enabled(&baseline));
    assert!(deltanet_norm_enabled(&candidate));
    let props = unsafe {
        candidate
            .shared
            .instance
            .get_physical_device_properties(candidate.shared.physical_device)
    };
    let name = unsafe { std::ffi::CStr::from_ptr(props.device_name.as_ptr()) }.to_string_lossy();
    assert!(name.contains("7900 XTX"), "wrong GPU: {name}");
    for nv in [32usize, 48, 64] {
        for act in [Activation::Silu, Activation::Sigmoid] {
            for scale in [0.0f32, 1e-4, 0.7, 4.0] {
                let mut g = graph(nv as u32, act);
                let (normal, state) = match g.ops[0] {
                    Op::DeltaNet { dst, state, .. } => (dst, state),
                    _ => unreachable!(),
                };
                let normal_n = nv * 128;
                let state_n = nv * 128 * 128;
                let output = g.output(TensorDesc::new(vec![normal_n + state_n], DType::F32));
                g.push(Op::Copy {
                    src: normal,
                    src_off: 0,
                    dst: output,
                    dst_off: 0,
                    n: normal_n as u32,
                });
                g.push(Op::Copy {
                    src: state,
                    src_off: 0,
                    dst: output,
                    dst_off: normal_n as u32,
                    n: state_n as u32,
                });
                let inputs: Vec<_> = g
                    .tensors
                    .iter()
                    .enumerate()
                    .filter_map(|(id, t)| {
                        if !matches!(t.kind, TensorKind::Input | TensorKind::Weight) {
                            return None;
                        }
                        let data: Vec<f32> = if id == 3 {
                            vec![-0.2; nv]
                        } else if id == 8 {
                            infr_testkit::gen_f32(128, 11)
                                .iter()
                                .map(|v| 1.0 + v * 0.3)
                                .collect()
                        } else {
                            infr_testkit::gen_f32(t.desc.numel(), id + 5)
                                .iter()
                                .map(|v| v * scale)
                                .collect()
                        };
                        Some((TensorId(id as u32), infr_testkit::f32_bytes(&data)))
                    })
                    .collect();
                let expected =
                    infr_testkit::run_graph(&baseline, &g, &inputs, output, normal_n + state_n);
                let actual =
                    infr_testkit::run_graph(&candidate, &g, &inputs, output, normal_n + state_n);
                assert!(expected.iter().chain(actual.iter()).all(|v| v.is_finite()));
                assert_eq!(
                    bytemuck::cast_slice::<f32, u8>(&expected[normal_n..]),
                    bytemuck::cast_slice::<f32, u8>(&actual[normal_n..]),
                    "persistent state changed nv={nv} act={act:?} scale={scale}"
                );
                for (i, (&got, &want)) in actual[..normal_n]
                    .iter()
                    .zip(&expected[..normal_n])
                    .enumerate()
                {
                    assert_eq!(
                        got.to_bits(),
                        want.to_bits(),
                        "norm bit drift nv={nv} act={act:?} scale={scale} i={i} got={got} want={want}"
                    );
                }
                let baseline_gate = if act == Activation::Sigmoid {
                    "rmsnorm_gate_sigmoid"
                } else {
                    "rmsnorm_gate"
                };
                let fused_gate = crate::gemm::deltanet_fused_norm_shape_kernel(
                    act == Activation::Sigmoid,
                    false,
                    candidate.prefers_deltanet_norm_wg128(nv, act == Activation::Sigmoid),
                )
                .0;
                let split_names = baseline.built_kernel_names();
                let fused_names = candidate.built_kernel_names();
                assert!(split_names.contains(&"deltanet_strided"));
                assert!(split_names.contains(&baseline_gate));
                assert!(!split_names
                    .iter()
                    .any(|n| n.starts_with("deltanet_fused_norm")));
                assert!(fused_names.contains(&fused_gate));
                {
                    let kernels = candidate.shared.kernels.lock().unwrap();
                    let fused = kernels.get(fused_gate).expect("fused gate pipeline");
                    assert_eq!(fused.push_size, 20, "v2b runtime push size");
                    assert_eq!(fused.n_buf, 9, "v2b descriptor count");
                }
                assert!(!fused_names.contains(&"rmsnorm_gate"));
                assert!(!fused_names.contains(&"rmsnorm_gate_sigmoid"));
                eprintln!("G01v2b graph nv={nv} act={act:?} scale={scale} state_byte_exact=true norm_byte_exact=true push_bytes=20 bindings=9 split_and_fused_routes_verified=true");
            }
        }
    }
}
