//! Actual resident graph parity: exact six-op shared tail, independent rows, real quant bytes.
use super::*;
use infr_core::{DType, TensorDesc};

// Test the shared mathematical branch explicitly, without widening production
// admission for fully resident layers merely to obtain a numerical oracle.
fn run_shared_math(
    be: &VulkanBackend,
    f: &SharedGraph,
    bound: &[(TensorId, Vec<u8>)],
    out_n: usize,
) -> Vec<f32> {
    let buffers: Vec<_> = f
        .graph
        .tensors
        .iter()
        .enumerate()
        .map(|(i, tensor)| {
            let id = TensorId(i as u32);
            let value = bound.iter().find(|(key, _)| *key == id);
            let bytes = value
                .map(|(_, bytes)| bytes.len())
                .unwrap_or(tensor.desc.numel() * 4);
            let usage = if tensor.kind == TensorKind::Weight {
                BufferUsage::Weights
            } else {
                BufferUsage::Activations
            };
            let buffer = be.alloc(bytes.max(4), usage).unwrap();
            if let Some((_, bytes)) = value {
                be.upload(buffer.as_ref(), bytes).unwrap();
            }
            (id, buffer)
        })
        .collect();
    let mut bindings = Bindings::new();
    for (id, buffer) in &buffers {
        bindings.bind(*id, buffer.as_ref());
    }
    let scratch: Vec<Option<Box<dyn Buffer>>> = (0..f.graph.tensors.len()).map(|_| None).collect();
    let mut pool = ScratchPool::default();
    let rec = be.recorder().unwrap();
    rec.seed_barrier();
    resident_shared::record(
        be,
        &f.graph,
        &f.graph.ops[0],
        paged_moe_shared_at(&f.graph, 0).unwrap(),
        &rec,
        &scratch,
        &bindings,
        &mut pool,
    )
    .unwrap();
    rec.publish_host_reads();
    rec.finish().unwrap();
    let mut output = vec![0f32; out_n];
    be.download(
        bindings.get(f.out).unwrap(),
        bytemuck::cast_slice_mut(&mut output),
    )
    .unwrap();
    output
}

fn finite_shared_test_weight(dtype: DType, count: usize, seed: u32) -> Vec<u8> {
    if dtype == DType::F16 {
        let values: Vec<_> = (0..count)
            .map(|i| ((i * 17 % 131) as f32 - 65.0) * 0.001)
            .collect();
        infr_testkit::f16_bytes(&values)
    } else {
        infr_testkit::synth_weight(dtype, count, seed)
    }
}

fn diagnose_shared_cpu_components(
    f: &SharedGraph,
    bound: &[(TensorId, Vec<u8>)],
    be: &VulkanBackend,
) {
    for (index, op) in f.graph.ops.iter().enumerate() {
        let outputs = op.io_inline().1;
        let Some(&id) = outputs.first() else { continue };
        let mut graph = f.graph.clone();
        graph.ops.truncate(index + 1);
        graph.outputs = vec![id];
        graph.tensors[id.0 as usize].kind = TensorKind::Output;
        let count = graph.desc(id).numel();
        let expected =
            infr_testkit::run_graph(&infr_cpu::CpuBackend::reference(), &graph, bound, id, count);
        let actual = infr_testkit::run_graph(be, &graph, bound, id, count);
        let scale = expected.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
        let abs = expected
            .iter()
            .zip(&actual)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        println!(
            "SHARED_COMPONENT index={index} op={} abs={abs:e} max_ref={scale:e} relative={:e}",
            op.kind(),
            abs / (1.0 + scale)
        );
    }
}

#[test]
#[ignore = "selected GPU; cold, hot and forced-miss plain shared graph through GPU-owned pager"]
fn plain_shared_paged_recovery_parity() {
    shared_paged_recovery(SharedGraph::plain_clamped(DType::Iq2Xxs));
}

#[test]
#[ignore = "selected GPU; mixed-format gated shared through real paging recovery"]
fn general_shared_paged_recovery_parity() {
    shared_paged_recovery(general_shared_fixture(1, false, true, false, false));
}

#[test]
#[ignore = "selected GPU; fused routed/shared banks through cold and partial-hit paging"]
fn general_shared_fused_paged_recovery_parity() {
    shared_paged_recovery(general_shared_fixture(1, true, true, true, false));
}

#[test]
#[ignore = "selected GPU; routed pre-activation weighting through paging"]
fn general_shared_weight_before_paged_recovery_parity() {
    let mut f = general_shared_fixture(1, true, false, false, false);
    if let Op::MoeFfn { weight_before, .. } = &mut f.graph.ops[0] {
        *weight_before = true;
    }
    shared_paged_recovery(f);
}

fn shared_paged_recovery(f: SharedGraph) {
    use crate::pager::{ExpertSource, MoeHostChunkSpec, MoePagerLayout, MoePoolSpec, Role};
    use infr_core::blockio::{BlockDesc, BlockExtent, BlockIo};
    struct Io(Vec<Vec<u8>>);
    impl BlockIo for Io {
        fn read_block(&self, desc: &BlockDesc, dst: &mut [u8]) -> Result<()> {
            let src = &self.0[desc.id as usize];
            assert_eq!(desc.nbytes(), src.len());
            dst[..src.len()].copy_from_slice(src);
            Ok(())
        }
    }
    let data: Vec<_> = f
        .roles
        .iter()
        .enumerate()
        .map(|(i, id)| {
            infr_testkit::synth_weight(
                f.graph.desc(*id).dtype,
                f.graph.desc(*id).numel(),
                42 + i as u32,
            )
        })
        .collect();
    let sizes: Vec<_> = data.iter().map(|b| b.len() / EXP).collect();
    let mut comparisons = Vec::new();
    for enabled in [false, true] {
        let mut cfg = infr_core::config::Config::default();
        cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("selected GPU"));
        cfg.paging.expert_prefetch = false;
        cfg.kernels.vulkan.pipeline_cache_disk = false;
        cfg.kernels.vulkan.decode_gpu_resident = true;
        cfg.kernels.vulkan.decode_gpu_resident_copy = Some(false);
        cfg.kernels.vulkan.decode_gpu_resident_copy_overlap = false;
        cfg.kernels.vulkan.decode_plain_shared = enabled;
        let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
        let chunks: Vec<_> = (0..3)
            .map(|i| MoeHostChunkSpec {
                base_offset: data[..i].iter().map(Vec::len).sum(),
                bytes: data[i].len(),
            })
            .collect();
        be.init_moe_pager(MoePagerLayout {
            load_reserve_bytes: 0,
            n_blocks: EXP,
            pools: vec![
                MoePoolSpec {
                    slot_bytes: sizes[0],
                    n_slots: 512,
                    min_enabled_slots: USED * 2,
                },
                MoePoolSpec {
                    slot_bytes: sizes[2],
                    n_slots: 512,
                    min_enabled_slots: USED,
                },
            ],
            host_tier: None,
            host_store_io: Some(Arc::new(Io(data.clone()))),
            dynamic_state_reserve_bytes: 0,
            dynamic_state_max_allocation_bytes: 0,
            prefill_min_lane_bytes: 0,
            runtime_reserve_bytes: 16 * 1024 * 1024,
            host_chunks: chunks
                .iter()
                .map(|c| MoeHostChunkSpec {
                    base_offset: c.base_offset,
                    bytes: c.bytes,
                })
                .collect(),
            prefill_target_lanes: 1,
            prefill_cache_bytes: ((sizes[0] + sizes[2]) * 512) as u64,
        })
        .unwrap();
        let placeholders: [Box<dyn Buffer>; 3] =
            std::array::from_fn(|_| be.alloc(4, BufferUsage::Staging).unwrap());
        let placeholder_index = |i: usize| {
            if i == 1 && f.roles[1] == f.roles[0] {
                0
            } else {
                i
            }
        };
        let identities = std::array::from_fn(|i| {
            crate::pager::buffer_identity(placeholders[placeholder_index(i)].as_ref())
        });
        for (i, role) in [Role::Gate, Role::Up, Role::Down].into_iter().enumerate() {
            if identities[..i].contains(&identities[i]) {
                continue;
            }
            be.register_paged_expert(
                role,
                identities[i],
                ExpertSource {
                    bank: Arc::new(data[i].clone()),
                    stride_bytes: sizes[i],
                    layer_base: 0,
                    host_offset: chunks[i].base_offset,
                    file: Some(BlockDesc {
                        id: i as u32,
                        extents: vec![BlockExtent {
                            offset: 0,
                            len: data[i].len(),
                        }],
                    }),
                },
                EXP,
            )
            .unwrap();
        }
        let upload = |bytes: &[u8], usage| {
            let b = be.alloc(bytes.len(), usage).unwrap();
            be.upload(b.as_ref(), bytes).unwrap();
            b
        };
        let input: Vec<f32> = (0..K)
            .map(|i| ((i * 17 % 131) as f32 - 65.0) * 0.2)
            .collect();
        let x = upload(bytemuck::cast_slice(&input), BufferUsage::Activations);
        let mut route = vec![0f32; K];
        route[0] = 1.0;
        let routing = upload(bytemuck::cast_slice(&route), BufferUsage::Activations);
        let mut logits = vec![0f32; K * EXP];
        for i in 0..EXP {
            logits[i * K] = 4.0 - i as f32;
        }
        let router = upload(bytemuck::cast_slice(&logits), BufferUsage::Weights);
        let shared: [Box<dyn Buffer>; 3] = std::array::from_fn(|i| {
            upload(
                &finite_shared_test_weight(
                    f.graph.desc(f.shared[i]).dtype,
                    f.graph.desc(f.shared[i]).numel(),
                    45 + i as u32,
                ),
                BufferUsage::Weights,
            )
        });
        let scalar = upload(
            bytemuck::cast_slice(&vec![0.001f32; K]),
            BufferUsage::Weights,
        );
        let output = be.alloc((K + 16) * 4, BufferUsage::Readback).unwrap();
        let mut bindings = Bindings::new();
        bindings.bind(f.x, x.as_ref());
        bindings.bind(f.routing, routing.as_ref());
        bindings.bind(f.router, router.as_ref());
        bindings.bind(f.out, output.as_ref());
        bindings.bind(f.scalar, scalar.as_ref());
        for (i, id) in f.roles.iter().enumerate() {
            bindings.bind(*id, placeholders[placeholder_index(i)].as_ref());
        }
        for (i, id) in f.shared.iter().enumerate() {
            bindings.bind(*id, shared[i].as_ref());
        }
        be.finish_session_allocations().unwrap();
        let plan = be.compile(&f.graph).unwrap();
        let mut answers = Vec::new();
        for case in 0..4 {
            if case == 2 {
                be.moe_pager()
                    .lock()
                    .unwrap()
                    .as_mut()
                    .unwrap()
                    .discard_cpu_miss(identities, &[0]);
            }
            if case == 3 {
                for i in 0..EXP {
                    logits[i * K] = i as f32;
                }
                be.upload(router.as_ref(), bytemuck::cast_slice(&logits))
                    .unwrap();
            }
            let mut words = vec![0x7fc01234u32; K + 16];
            words[K..].fill(0xc5f35555);
            be.upload(output.as_ref(), bytemuck::cast_slice(&words))
                .unwrap();
            let admissions = if shared_work::at(&f.graph, 0).is_some()
                && paged_moe_shared_legacy_at_with_policy(&f.graph, 0, false).is_none()
            {
                &shared_work::ADMISSIONS
            } else {
                &plain_shared::ADMISSIONS
            };
            let before = admissions.load(Ordering::Relaxed);
            be.execute(plan.as_ref(), &bindings).unwrap();
            assert_eq!(admissions.load(Ordering::Relaxed) > before, enabled);
            be.download(output.as_ref(), bytemuck::cast_slice_mut(&mut words))
                .unwrap();
            assert!(words[K..].iter().all(|&v| v == 0xc5f35555));
            let vals: Vec<_> = words[..K].iter().map(|&v| f32::from_bits(v)).collect();
            assert!(vals.iter().all(|v| v.is_finite()));
            answers.push(vals);
        }
        comparisons.push(answers);
    }
    for (case, (a, b)) in comparisons[0].iter().zip(&comparisons[1]).enumerate() {
        let error = a
            .iter()
            .zip(b)
            .map(|(a, b)| (a - b).abs() / (1.0 + a.abs()))
            .fold(0.0f32, f32::max);
        assert!(error < 2e-5, "paged shared case={case} error={error}");
        println!("THREE_PROBE paged_shared case={case} max_relative={error:e}");
    }
}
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

fn general_shared_fixture(
    rows: usize,
    plain: bool,
    mixed: bool,
    fused: bool,
    norms: bool,
) -> SharedGraph {
    general_shared_fixture_width(
        rows,
        plain,
        mixed,
        fused,
        norms,
        if mixed || fused || norms { 512 } else { N },
    )
}

fn general_shared_fixture_width(
    rows: usize,
    plain: bool,
    mixed: bool,
    fused: bool,
    norms: bool,
    shared_nff: usize,
) -> SharedGraph {
    let mut f = SharedGraph::new(rows, DType::Iq2Xxs);
    let types = if mixed {
        [DType::Q4K, DType::Q5K, DType::Q6K]
    } else if plain {
        [DType::F16; 3]
    } else {
        [DType::Q8_0; 3]
    };
    for (i, id) in f.shared.iter().enumerate() {
        f.graph.tensors[id.0 as usize].desc = TensorDesc::new(vec![K * shared_nff], types[i]);
    }
    for op in &mut f.graph.ops {
        match op {
            Op::Linear {
                weight,
                dst,
                in_f,
                out_f,
                ..
            } if *weight == f.shared[0] || *weight == f.shared[1] => {
                *out_f = shared_nff as u32;
                f.graph.tensors[dst.0 as usize].desc =
                    TensorDesc::new(vec![rows * shared_nff], DType::F32);
            }
            Op::Linear { weight, in_f, .. } if *weight == f.shared[2] => *in_f = shared_nff as u32,
            Op::GatedAct { nff, dst, act, .. } => {
                *nff = shared_nff as u32;
                *act = if norms {
                    Activation::Gelu
                } else {
                    Activation::Silu
                };
                f.graph.tensors[dst.0 as usize].desc =
                    TensorDesc::new(vec![rows * shared_nff], DType::F32);
            }
            Op::MoeFfn { act, .. } if norms => *act = Activation::Gelu,
            _ => {}
        }
    }
    if fused {
        let Op::Linear { dst: gu, .. } = f.graph.ops[2] else {
            unreachable!()
        };
        let Op::GatedAct {
            dst,
            rows,
            nff,
            act,
            swiglu_clamp,
            ..
        } = f.graph.ops[4]
        else {
            unreachable!()
        };
        f.graph.ops[4] = Op::GatedActFused {
            gu,
            dst,
            rows,
            nff,
            act,
            swiglu_clamp,
        };
        f.graph.ops.remove(3);
        if let Op::Linear { out_f, .. } = &mut f.graph.ops[2] {
            *out_f *= 2;
        }
        f.graph.tensors[gu.0 as usize].desc =
            TensorDesc::new(vec![rows as usize * 2 * shared_nff], DType::F32);
        f.graph.tensors[f.shared[0].0 as usize].desc =
            TensorDesc::new(vec![2 * K * shared_nff], types[0]);
        if let Op::MoeFfn {
            gate_exps,
            up_exps,
            fused_gate_up,
            ..
        } = &mut f.graph.ops[0]
        {
            *up_exps = *gate_exps;
            *fused_gate_up = true;
            f.graph.tensors[gate_exps.0 as usize].desc =
                TensorDesc::new(vec![2 * EXP * K * N], DType::Iq2Xxs);
        }
        f.roles[1] = f.roles[0];
    }
    if plain {
        f.graph.ops.remove(1);
        let index = f.graph.ops.len() - 1;
        let Op::MoeSharedExpertAdd {
            moe, shexp, dst, n, ..
        } = f.graph.ops[index]
        else {
            unreachable!()
        };
        f.graph.ops[index] = Op::Add {
            a: moe,
            b: shexp,
            dst,
            n: n * rows as u32,
        };
    }
    if norms {
        let scales = f.graph.weight(TensorDesc::new(vec![EXP], DType::F32));
        if let Op::MoeFfn { down_scale, .. } = &mut f.graph.ops[0] {
            *down_scale = Some(scales);
        }
        let Op::MoeFfn { dst: routed, .. } = f.graph.ops[0] else {
            unreachable!()
        };
        let output = match f.graph.ops.last().unwrap() {
            Op::Add { b, .. } => *b,
            Op::MoeSharedExpertAdd { shexp, .. } => *shexp,
            _ => unreachable!(),
        };
        let w = f.graph.weight(TensorDesc::new(vec![K], DType::F32));
        let last = f.graph.ops.len() - 1;
        f.graph.ops.insert(
            last,
            Op::RmsNorm {
                x: output,
                weight: w,
                dst: output,
                rows: rows as u32,
                dim: K as u32,
                eps: 1e-5,
            },
        );
        f.graph.ops.insert(
            last + 1,
            Op::RmsNorm {
                x: routed,
                weight: w,
                dst: routed,
                rows: rows as u32,
                dim: K as u32,
                eps: 1e-5,
            },
        );
    }
    if rows > 1 {
        f.graph.independent_rows = true;
        f.graph.sequence_spans = (0..rows)
            .map(|i| SequenceSpan {
                row_start: i as u32,
                rows: 1,
                start_pos: 0,
            })
            .collect();
    }
    f
}

#[test]
fn general_shared_schedule_is_decode_only_and_format_independent() {
    for (rows, plain, mixed, fused, norms) in [
        (1, false, false, false, false),
        (1, false, true, false, false),
        (1, true, false, false, true),
        (1, true, true, true, true),
        (2, true, true, false, false),
    ] {
        let f = general_shared_fixture(rows, plain, mixed, fused, norms);
        let spec = paged_moe_shared_at(&f.graph, 0).expect("independent shared decode branch");
        assert!(spec.work.is_some());
        assert_eq!(paged_moe_shared_candidates(&f.graph, false).count(), 1);
        assert_eq!(spec.tail_ops + 1, f.graph.ops.len());
        let mut prefill = f.graph.clone();
        prefill.independent_rows = false;
        if rows > 1 {
            assert!(paged_moe_shared_at(&prefill, 0).is_none());
        }
    }
}

#[test]
#[ignore = "selected Vulkan device; generic shared decode CPU and unfused GPU parity"]
fn general_shared_decode_cpu_and_fallback_parity() {
    for (rows, plain, mixed, fused, norms) in [
        (1, false, false, false, false),
        (1, false, true, false, false),
        (1, true, false, false, true),
        (1, true, true, true, true),
        (2, true, true, false, false),
    ] {
        let f = general_shared_fixture(rows, plain, mixed, fused, norms);
        let vals = |n: usize, scale: f32| {
            (0..n)
                .map(|i| ((i * 17 % 131) as f32 - 65.0) * scale)
                .collect::<Vec<_>>()
        };
        let mut bound = vec![
            (f.x, bytemuck::cast_slice(&vals(rows * K, 0.02)).to_vec()),
            (
                f.routing,
                bytemuck::cast_slice(&vals(rows * K, 0.003)).to_vec(),
            ),
        ];
        for (index, id) in f.graph.weights.iter().enumerate() {
            let desc = f.graph.desc(*id);
            let bytes = if desc.dtype == DType::F32 {
                bytemuck::cast_slice(&vals(desc.numel(), 0.001)).to_vec()
            } else {
                finite_shared_test_weight(desc.dtype, desc.numel(), 42 + index as u32)
            };
            bound.push((*id, bytes));
        }
        let expected = infr_testkit::run_graph(
            &infr_cpu::CpuBackend::reference(),
            &f.graph,
            &bound,
            f.out,
            rows * K,
        );
        let mut outputs = Vec::new();
        for enabled in [false, true] {
            let mut cfg = infr_core::config::Config::default();
            cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("selected device"));
            cfg.kernels.vulkan.pipeline_cache_disk = false;
            cfg.kernels.vulkan.decode_plain_shared = enabled;
            let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
            let before = shared_work::ADMISSIONS.load(Ordering::Relaxed);
            let unpaged = infr_testkit::run_graph(&be, &f.graph, &bound, f.out, rows * K);
            assert_eq!(
                shared_work::ADMISSIONS.load(Ordering::Relaxed),
                before,
                "general scheduling must not change fully resident admission"
            );
            let got = if enabled {
                run_shared_math(&be, &f, &bound, rows * K)
            } else {
                unpaged
            };
            assert_eq!(
                shared_work::ADMISSIONS.load(Ordering::Relaxed) > before,
                enabled
            );
            let err = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
                .fold(0.0f32, f32::max);
            let magnitude = expected.iter().map(|x| x.abs()).fold(0.0f32, f32::max);
            let absolute = got
                .iter()
                .zip(&expected)
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            let relative = absolute / (1.0 + magnitude);
            println!("GENERAL_SHARED_CPU rows={rows} plain={plain} mixed={mixed} fused={fused} norms={norms} enabled={enabled} abs={absolute:e} max_ref={magnitude:e} vector_relative={relative:e} coordinate_relative={err:e}");
            if !enabled && relative >= 3e-4 {
                diagnose_shared_cpu_components(&f, &bound, &be);
            }
            assert!(
                got.iter().all(|x| x.is_finite()) && relative < 3e-4,
                "generic CPU parity vector error={relative}"
            );
            outputs.push(got);
        }
        let err = outputs[0]
            .iter()
            .zip(&outputs[1])
            .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
            .fold(0.0f32, f32::max);
        assert!(err < 3e-5, "generic GPU on/off error={err}");
    }
}

#[test]
#[ignore = "selected Vulkan device; ordinary MMV selection and quantization memo in shared work"]
fn general_shared_mmv_preserves_kernel_selection() {
    let f = general_shared_fixture_width(1, false, true, false, false, 32768);
    let vals = |n: usize, scale: f32| {
        (0..n)
            .map(|i| ((i * 17 % 131) as f32 - 65.0) * scale)
            .collect::<Vec<_>>()
    };
    let mut bound = vec![
        (f.x, bytemuck::cast_slice(&vals(K, 0.002)).to_vec()),
        (f.routing, bytemuck::cast_slice(&vals(K, 0.003)).to_vec()),
    ];
    for (index, id) in f.graph.weights.iter().enumerate() {
        let desc = f.graph.desc(*id);
        let bytes = if desc.dtype == DType::F32 {
            bytemuck::cast_slice(&vals(desc.numel(), 0.001)).to_vec()
        } else {
            finite_shared_test_weight(desc.dtype, desc.numel(), 42 + index as u32)
        };
        bound.push((*id, bytes));
    }
    let mut outputs = Vec::new();
    for enabled in [false, true] {
        let mut cfg = infr_core::config::Config::default();
        cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("selected device"));
        cfg.kernels.vulkan.pipeline_cache_disk = false;
        cfg.kernels.vulkan.mmv_decode = true;
        cfg.kernels.vulkan.decode_plain_shared = enabled;
        let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
        outputs.push(if enabled {
            run_shared_math(&be, &f, &bound, K)
        } else {
            infr_testkit::run_graph(&be, &f.graph, &bound, f.out, K)
        });
        assert!(
            be.built_kernel_names()
                .iter()
                .any(|name| name.contains("mmv_")),
            "actual standard MMV kernel must be selected"
        );
    }
    let scale = outputs[0].iter().map(|x| x.abs()).fold(0.0f32, f32::max);
    let err = outputs[0]
        .iter()
        .zip(&outputs[1])
        .map(|(a, b)| (a - b).abs())
        .fold(0.0f32, f32::max)
        / (1.0 + scale);
    assert!(
        outputs.iter().flatten().all(|x| x.is_finite()) && err < 3e-5,
        "MMV shared policy parity error={err}"
    );
}

impl SharedGraph {
    fn plain_clamped(dtype: DType) -> Self {
        let mut f = Self::new(1, dtype);
        for id in f.shared {
            f.graph.tensors[id.0 as usize].desc.dtype = DType::Q5K;
        }
        if let Op::MoeFfn { swiglu_clamp, .. } = &mut f.graph.ops[0] {
            *swiglu_clamp = Some(10.0);
        }
        f.graph.ops.remove(1);
        if let Op::GatedAct { swiglu_clamp, .. } = &mut f.graph.ops[3] {
            *swiglu_clamp = Some(10.0);
        }
        let Op::MoeSharedExpertAdd {
            moe, shexp, dst, n, ..
        } = f.graph.ops[5]
        else {
            unreachable!()
        };
        f.graph.ops[5] = Op::Add {
            a: moe,
            b: shexp,
            dst,
            n,
        };
        f
    }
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
fn plain_shared_matcher_keeps_clamp_and_liveness() {
    let f = SharedGraph::plain_clamped(DType::Iq2Xxs);
    let s = paged_moe_shared_at(&f.graph, 0).unwrap();
    assert!(s.dense && s.gate.is_none() && s.gate_inp.is_none());
    assert_eq!(
        (s.clamp, s.routed_clamp, s.tail_ops),
        (Some(10.0), Some(10.0), 5)
    );
    assert_eq!(paged_moe_shared_candidates(&f.graph, false).count(), 1);
    let mut exposed = f.graph.clone();
    if let Op::Linear { dst, .. } = exposed.ops[1] {
        exposed.outputs.push(dst);
    }
    assert_eq!(paged_moe_shared_candidates(&exposed, false).count(), 0);
    for bad in [f32::NAN, -1.0, f32::INFINITY] {
        let mut g = f.graph.clone();
        if let Op::GatedAct { swiglu_clamp, .. } = &mut g.ops[3] {
            *swiglu_clamp = Some(bad);
        }
        assert!(paged_moe_shared_at(&g, 0).is_none());
    }
}

#[test]
#[ignore = "selected Vulkan device; plain Q5 clamped shared graph against CPU and old graph"]
fn plain_shared_clamp_cpu_and_fallback_parity() {
    for dtype in [DType::Iq1M, DType::Iq2Xxs, DType::Iq2Xs] {
        let f = SharedGraph::plain_clamped(dtype);
        let vals = |n: usize, scale: f32| {
            (0..n)
                .map(|i| ((i * 17 % 131) as f32 - 65.0) * scale)
                .collect::<Vec<_>>()
        };
        let mut bound = vec![
            (f.x, bytemuck::cast_slice(&vals(K, 0.2)).to_vec()),
            (f.routing, bytemuck::cast_slice(&vals(K, 0.003)).to_vec()),
            (
                f.router,
                bytemuck::cast_slice(&vals(EXP * K, 0.001)).to_vec(),
            ),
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
        let cpu = infr_testkit::run_graph(&infr_cpu::CpuBackend::new(), &f.graph, &bound, f.out, K);
        let mut unclamped = f.graph.clone();
        if let Op::MoeFfn { swiglu_clamp, .. } = &mut unclamped.ops[0] {
            *swiglu_clamp = None;
        }
        if let Op::GatedAct { swiglu_clamp, .. } = &mut unclamped.ops[3] {
            *swiglu_clamp = None;
        }
        let no_clamp =
            infr_testkit::run_graph(&infr_cpu::CpuBackend::new(), &unclamped, &bound, f.out, K);
        assert!(
            cpu.iter().zip(&no_clamp).any(|(a, b)| (a - b).abs() > 1e-3),
            "clamp test must be nonvacuous"
        );
        let mut outputs = Vec::new();
        for enabled in [false, true] {
            let mut c = infr_core::config::Config::default();
            c.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("selected GPU"));
            c.kernels.vulkan.pipeline_cache_disk = false;
            c.kernels.vulkan.decode_plain_shared = enabled;
            let be = VulkanBackend::new_with(Arc::new(c)).unwrap();
            let before = plain_shared::ADMISSIONS.load(Ordering::Relaxed);
            let unpaged = infr_testkit::run_graph(&be, &f.graph, &bound, f.out, K);
            assert_eq!(
                plain_shared::ADMISSIONS.load(Ordering::Relaxed),
                before,
                "plain scheduling must not change fully resident admission"
            );
            let got = if enabled {
                run_shared_math(&be, &f, &bound, K)
            } else {
                unpaged
            };
            assert_eq!(
                plain_shared::ADMISSIONS.load(Ordering::Relaxed) > before,
                enabled
            );
            let relative = got
                .iter()
                .zip(&cpu)
                .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
                .fold(0.0f32, f32::max);
            assert!(
                got.iter().all(|v| v.is_finite()) && relative < 3e-4,
                "{dtype:?} enabled={enabled} CPU relative={relative}"
            );
            println!("THREE_PROBE plain_shared dtype={dtype:?} enabled={enabled} cpu_relative={relative:e}");
            outputs.push(got);
        }
        let max = outputs[0]
            .iter()
            .zip(&outputs[1])
            .map(|(a, b)| (a - b).abs() / (1.0 + b.abs()))
            .fold(0.0f32, f32::max);
        assert!(
            max < 2e-5,
            "shared graph fused/fallback {dtype:?} relative={max}"
        );
    }
}

#[test]
#[ignore = "requires Vulkan device 0"]
fn resident_shared_graph_rows_and_formats() {
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev =
        Some(std::env::var("MOE4ALL_TEST_DEVICE").unwrap_or_else(|_| "Vulkan0".into()));
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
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
            assert!(
                recognized,
                "the general decode schedule covers formats outside shared-slot qualification"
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
