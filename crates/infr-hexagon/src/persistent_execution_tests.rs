use super::*;
use infr_core::TensorDesc;

fn runtime() -> PersistentHexagonBackend {
    super::tests::runtime()
}

#[test]
#[ignore = "requires pinned CPU ABI oracle; exact and approximate GELU are distinct"]
fn gelu_preserves_requested_approximation() {
    for approximate in [false, true] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![32], DType::F32));
        let y = g.output(TensorDesc::new(vec![32], DType::F32));
        g.push(Op::Gelu {
            x,
            dst: y,
            rows: 1,
            cols: 32,
            approximate,
        });
        let values = (0..32).map(|i| (i as f32 - 16.) * 0.25).collect();
        super::tests::compare(&g, &[(x, values)], 2);
    }
}

#[test]
#[ignore = "requires pinned CPU ABI oracle; complete dense FFN versus engine arithmetic"]
fn complete_ffn_regions_preserve_clamp_and_combined_weight_semantics() {
    for rows in [1, 2, 4] {
        for combined in [false, true] {
            for act in [Activation::Silu, Activation::Gelu] {
                let mut g = Graph::new();
                let f = |n| TensorDesc::new(vec![n], DType::F32);
                let x = g.input(f(rows * 32));
                let gate = g.internal(f(rows * if combined { 128 } else { 64 }));
                let up = g.internal(f(rows * 64));
                let activated = g.internal(f(rows * 64));
                let y = g.output(f(rows * 32));
                let wg = g.weight(f(32 * if combined { 128 } else { 64 }));
                let wd = g.weight(f(64 * 32));
                let mut initial = vec![
                    (
                        x,
                        (0..rows * 32)
                            .map(|i| (i % 13) as f32 * 0.1 - 0.6)
                            .collect(),
                    ),
                    (
                        wg,
                        (0..g.desc(wg).numel())
                            .map(|i| (i % 19) as f32 * 0.01 - 0.09)
                            .collect(),
                    ),
                    (
                        wd,
                        (0..64 * 32)
                            .map(|i| (i % 11) as f32 * 0.01 - 0.05)
                            .collect(),
                    ),
                ];
                g.push(Op::Linear {
                    x,
                    weight: wg,
                    dst: gate,
                    m: rows as u32,
                    in_f: 32,
                    out_f: if combined { 128 } else { 64 },
                    w_off: 0,
                });
                if combined {
                    g.push(Op::GatedActFused {
                        gu: gate,
                        dst: activated,
                        rows: rows as u32,
                        nff: 64,
                        act,
                        swiglu_clamp: Some(0.4),
                    });
                } else {
                    let wu = g.weight(f(32 * 64));
                    initial.push((
                        wu,
                        (0..32 * 64).map(|i| (i % 7) as f32 * 0.02 - 0.06).collect(),
                    ));
                    g.push(Op::Linear {
                        x,
                        weight: wu,
                        dst: up,
                        m: rows as u32,
                        in_f: 32,
                        out_f: 64,
                        w_off: 0,
                    });
                    g.push(Op::GatedAct {
                        gate,
                        up,
                        dst: activated,
                        rows: rows as u32,
                        nff: 64,
                        act,
                        up_off: 0,
                        up_stride: 0,
                        gate_stride: 0,
                        gate_block_width: 0,
                        swiglu_clamp: Some(0.4),
                    });
                }
                g.push(Op::Linear {
                    x: activated,
                    weight: wd,
                    dst: y,
                    m: rows as u32,
                    in_f: 64,
                    out_f: 32,
                    w_off: 0,
                });
                assert_eq!(infr_core::ffn::regions(&g).len(), 1);
                super::tests::compare(&g, &initial, 2);
            }
        }
    }
}

#[test]
fn weight_banks_bound_normal_groups_and_isolate_oversized_tensors() {
    assert!(weight_bank_counts(&[], 128).is_empty());
    assert_eq!(
        weight_bank_counts(&[64, 64, 256, 1, 127, 1], 128),
        [2, 1, 2, 1]
    );
    assert_eq!(weight_bank_counts(&[usize::MAX, 1], 128), [1, 1]);
}

#[test]
#[ignore = "requires pinned CPU ABI oracle; bank ownership across plan and sibling release"]
fn packed_weights_outlive_siblings_and_defer_unused_bindings() {
    let native = runtime();
    let mut g = Graph::new();
    let f = |n| TensorDesc::new(vec![n], DType::F32);
    let x = g.input(f(32));
    let w0 = g.weight(f(32 * 32));
    let w1 = g.weight(f(32 * 32));
    let unused = g.weight(f(32 * 32));
    let a = g.internal(f(32));
    let y = g.output(f(32));
    for (input, weight, dst) in [(x, w0, a), (a, w1, y)] {
        g.push(Op::Linear {
            x: input,
            weight,
            dst,
            m: 1,
            in_f: 32,
            out_f: 32,
            w_off: 0,
        });
    }
    let input = native.alloc(128, BufferUsage::Activations).unwrap();
    let output = native.alloc(128, BufferUsage::Readback).unwrap();
    let first = native.alloc(4096, BufferUsage::Weights).unwrap();
    let second = native.alloc(4096, BufferUsage::HostWeights).unwrap();
    let deferred = native.alloc(4096, BufferUsage::Weights).unwrap();
    native
        .upload(input.as_ref(), bytemuck::cast_slice(&[0.5f32; 32]))
        .unwrap();
    for weight in [&first, &second] {
        native
            .upload(weight.as_ref(), bytemuck::cast_slice(&[0.25f32; 1024]))
            .unwrap();
    }
    let mut b = Bindings::new();
    for (id, buffer) in [
        (x, &input),
        (w0, &first),
        (w1, &second),
        (unused, &deferred),
        (y, &output),
    ] {
        b.bind(id, buffer.as_ref());
    }
    let plan = native.compile(&g).unwrap();
    native.execute(plan.as_ref(), &b).unwrap();
    drop(b);
    let (bank, allocation) = {
        let first = native.own(first.as_ref()).unwrap().data.lock().unwrap();
        let second = native.own(second.as_ref()).unwrap().data.lock().unwrap();
        let aa = first.native.as_ref().unwrap();
        let bb = second.native.as_ref().unwrap();
        assert!(aa.buffer.is_null() && bb.buffer.is_null());
        assert!(Arc::ptr_eq(
            aa.bank.as_ref().unwrap(),
            bb.bank.as_ref().unwrap()
        ));
        (Arc::downgrade(aa.bank.as_ref().unwrap()), bb.clone())
    };
    assert!(native
        .own(deferred.as_ref())
        .unwrap()
        .data
        .lock()
        .unwrap()
        .native
        .is_none());
    drop(plan);
    drop(first);
    drop(second);
    assert!(bank.upgrade().is_some());
    // The remaining tensor still reads correctly after both handles and its
    // original graph disappear. Its metadata does not own sibling contexts.
    let mut values = [0f32; 1024];
    unsafe {
        (native.inner.shared.api.ggml_backend_tensor_get)(
            allocation.tensor,
            values.as_mut_ptr().cast(),
            0,
            4096,
        );
    }
    assert_eq!(values, [0.25f32; 1024]);
    drop(allocation);
    assert!(bank.upgrade().is_none());
    let mut actual = [0f32; 32];
    native
        .download(output.as_ref(), bytemuck::cast_slice_mut(&mut actual))
        .unwrap();
    assert_eq!(actual, [32f32; 32]);
}

#[test]
fn backend_state_layout_roundtrips_non_square_and_multiple_heads() {
    let layout = StateLayout::Transposed {
        rows: 3,
        cols: 5,
        batches: 2,
    };
    let bytes = (0..30u32).flat_map(u32::to_le_bytes).collect::<Vec<_>>();
    let native = layout.convert(&bytes, true);
    assert_ne!(native, bytes);
    assert_eq!(layout.convert(&native, false), bytes);
}

#[test]
#[ignore = "requires pinned CPU ABI oracle; native sibling-projection fusion prerequisites"]
fn direct_graph_keeps_sibling_projections_adjacent_with_shared_input() {
    let native = runtime();
    for rows in [1, 64] {
        let mut g = Graph::new();
        let f = |n| TensorDesc::new(vec![n], DType::F32);
        let x = g.input(f(rows * 32));
        let w0 = g.weight(f(32 * 32));
        let w1 = g.weight(f(32 * 32));
        let norm = g.internal(f(rows * 32));
        let gate = g.internal(f(rows * 32));
        let up = g.internal(f(rows * 32));
        let activated = g.internal(f(rows * 32));
        let y = g.output(f(rows * 32));
        g.push(Op::Scale {
            x,
            dst: norm,
            s: 2.,
            n: (rows * 32) as u32,
        });
        for (weight, dst) in [(w0, gate), (w1, up)] {
            g.push(Op::Linear {
                x: norm,
                weight,
                dst,
                m: rows as u32,
                in_f: 32,
                out_f: 32,
                w_off: 0,
            });
        }
        g.push(Op::Silu {
            x: gate,
            dst: activated,
            n: (rows * 32) as u32,
            scale: 1.,
        });
        g.push(Op::Add {
            a: activated,
            b: up,
            dst: y,
            n: (rows * 32) as u32,
        });
        let buffers = g
            .tensors
            .iter()
            .map(|t| {
                native
                    .alloc(
                        t.desc.numel() * 4,
                        if t.kind == TensorKind::Weight {
                            BufferUsage::Weights
                        } else {
                            BufferUsage::Activations
                        },
                    )
                    .unwrap()
            })
            .collect::<Vec<_>>();
        let mut bindings = Bindings::new();
        for id in [x, w0, w1, y] {
            bindings.bind(id, buffers[id.0 as usize].as_ref());
        }
        native
            .upload(
                buffers[x.0 as usize].as_ref(),
                bytemuck::cast_slice(&vec![0.25f32; rows * 32]),
            )
            .unwrap();
        for id in [w0, w1] {
            native
                .upload(
                    buffers[id.0 as usize].as_ref(),
                    bytemuck::cast_slice(&[0.125f32; 32 * 32]),
                )
                .unwrap();
        }
        let plan = native.compile(&g).unwrap();
        native.execute(plan.as_ref(), &bindings).unwrap();
        let p = plan.as_any().downcast_ref::<PersistentPlan>().unwrap();
        let lock = p.native.lock().unwrap();
        let graph = lock.as_ref().unwrap().graph;
        let api = &native.inner.shared.api;
        let mut projections = Vec::new();
        unsafe {
            for i in 0..(api.ggml_graph_n_nodes)(graph) {
                let node = (api.ggml_graph_node)(graph, i);
                let input = ffi::m4a_npu_matmul_input(node);
                if !input.is_null() {
                    projections.push((i, input));
                }
            }
        }
        assert_eq!(projections.len(), 2);
        assert_eq!(
            projections[0].0 + 1,
            projections[1].0,
            "matmuls must be adjacent for native stacking"
        );
        assert_eq!(
            projections[0].1, projections[1].1,
            "native stacking requires identical input pointers"
        );
        let mut output = vec![0f32; rows * 32];
        native
            .download(
                buffers[y.0 as usize].as_ref(),
                bytemuck::cast_slice_mut(&mut output),
            )
            .unwrap();
        let expected = 2. + 2. / (1. + (-2f32).exp());
        assert!(output.iter().all(|v| (*v - expected).abs() < 1e-5));
    }
}

#[test]
#[ignore = "requires pinned CPU ABI oracle; exact replay KV view coordinates"]
fn retarget_reuses_graph_and_writes_each_kv_row() {
    for mask in [
        infr_core::AttnMask::Causal,
        infr_core::AttnMask::SlidingWindow(3),
    ] {
        retarget_case(mask);
    }
}
fn retarget_case(mask: infr_core::AttnMask) {
    let native = runtime();
    let profiler = native.profiler();
    profiler.enable(true);
    let f = |n| TensorDesc::new(vec![n], DType::F32);
    let mut g = Graph::new();
    let q = g.input(f(64));
    let k = g.input(f(32));
    let v = g.input(f(32));
    let kc = g.input(f(8 * 32));
    let vc = g.input(f(8 * 32));
    let out = g.output(f(64));
    for (src, cache) in [(k, kc), (v, vc)] {
        g.push(Op::WriteKv {
            src,
            cache,
            rows: 1,
            row_stride: 32,
            pos: 0,
        });
    }
    g.push(Op::Attention {
        q,
        k_cache: kc,
        v_cache: vc,
        dst: out,
        rows: 1,
        kv_len: 1,
        n_head: 2,
        n_kv: 1,
        head_dim: 32,
        scale: 0.1767767,
        mask,
        pos: 0,
        sinks: None,
    });
    g.retarget_single_decode = Some(0);
    let buffers = g
        .tensors
        .iter()
        .map(|t| {
            native
                .alloc(t.desc.numel() * 4, BufferUsage::Activations)
                .unwrap()
        })
        .collect::<Vec<_>>();
    let mut bindings = Bindings::new();
    for (i, b) in buffers.iter().enumerate() {
        bindings.bind(TensorId(i as u32), b.as_ref());
    }
    native
        .upload(
            buffers[q.0 as usize].as_ref(),
            bytemuck::cast_slice(&[0.25f32; 64]),
        )
        .unwrap();
    native
        .upload(
            buffers[k.0 as usize].as_ref(),
            bytemuck::cast_slice(&[0.5f32; 32]),
        )
        .unwrap();
    let mut plan = native.compile(&g).unwrap();
    let mut graph_handle = None;
    for pos in 0..8 {
        assert!(plan.retarget_independent_decode(&[pos]).unwrap());
        native
            .upload(
                buffers[v.0 as usize].as_ref(),
                bytemuck::cast_slice(&[pos as f32 + 1.; 32]),
            )
            .unwrap();
        native.execute(plan.as_ref(), &bindings).unwrap();
        let p = plan.as_any().downcast_ref::<PersistentPlan>().unwrap();
        let executable = p.native.lock().unwrap();
        let actual = executable.as_ref().unwrap().graph as usize;
        assert_eq!(
            *graph_handle.get_or_insert(actual),
            actual,
            "native graph rebuilt"
        );
        drop(executable);
        let mut output = vec![0f32; 64];
        native
            .download(
                buffers[out.0 as usize].as_ref(),
                bytemuck::cast_slice_mut(&mut output),
            )
            .unwrap();
        let expected = if matches!(mask, infr_core::AttnMask::SlidingWindow(3)) && pos >= 2 {
            pos as f32
        } else {
            (pos as f32 + 2.) * 0.5
        };
        assert!(
            output.iter().all(|v| (v - expected).abs() < 0.002),
            "pos={pos} output={output:?}"
        );
    }
    assert!(!plan.retarget_independent_decode(&[8]).unwrap());
    assert!(!plan.retarget_independent_decode(&[1, 2]).unwrap());
    let mut cache = vec![0f32; 8 * 32];
    native
        .download(
            buffers[vc.0 as usize].as_ref(),
            bytemuck::cast_slice_mut(&mut cache),
        )
        .unwrap();
    for row in 0..8 {
        assert!(cache[row * 32..(row + 1) * 32]
            .iter()
            .all(|v| *v == row as f32 + 1.));
    }
    let stats = profiler.snapshot();
    assert_eq!(stats.compiles, 1);
    assert_eq!(stats.lowerings, 1);
    assert_eq!(stats.executions, 8);
    let new_cache = native.alloc(8 * 32 * 4, BufferUsage::Activations).unwrap();
    bindings.bind(vc, new_cache.as_ref());
    assert!(plan.retarget_independent_decode(&[0]).unwrap());
    native.execute(plan.as_ref(), &bindings).unwrap();
    assert_eq!(
        profiler.snapshot().lowerings,
        2,
        "rebinding must replace native pointers"
    );
    native
        .download(new_cache.as_ref(), bytemuck::cast_slice_mut(&mut cache))
        .unwrap();
    assert!(cache[..32].iter().all(|v| *v == 8.));
    assert!(cache[32..].iter().all(|v| *v == 0.));
}

#[test]
#[ignore = "requires pinned CPU ABI oracle; prepared shapes, dynamic indices and bucket boundaries"]
fn prepared_decode_keeps_native_addresses_and_invalidates_only_at_boundaries() {
    for source_type in [DType::F32, DType::F16] {
        for mask in [
            infr_core::AttnMask::Causal,
            infr_core::AttnMask::SlidingWindow(3),
        ] {
            let native = runtime().with_native_preparation(true);
            let mut g = Graph::new();
            let f = |n| TensorDesc::new(vec![n], DType::F32);
            let q = g.input(f(64));
            let k = g.input(TensorDesc::new(vec![32], source_type));
            let v = g.input(TensorDesc::new(vec![32], source_type));
            let kc = g.input(TensorDesc::new(vec![70 * 32], DType::F16));
            let vc = g.input(TensorDesc::new(vec![70 * 32], DType::F16));
            let out = g.output(f(64));
            for (src, cache) in [(k, kc), (v, vc)] {
                g.push(Op::WriteKv {
                    src,
                    cache,
                    rows: 1,
                    row_stride: 32,
                    pos: 0,
                });
            }
            g.push(Op::Attention {
                q,
                k_cache: kc,
                v_cache: vc,
                dst: out,
                rows: 1,
                kv_len: 1,
                n_head: 2,
                n_kv: 1,
                head_dim: 32,
                scale: 0.1767767,
                mask,
                pos: 0,
                sinks: None,
            });
            g.retarget_single_decode = Some(0);
            let buffers = g
                .tensors
                .iter()
                .map(|t| {
                    native
                        .alloc(
                            storage(t.desc.dtype, t.desc.numel()).unwrap(),
                            BufferUsage::Activations,
                        )
                        .unwrap()
                })
                .collect::<Vec<_>>();
            let mut bindings = Bindings::new();
            for (i, buffer) in buffers.iter().enumerate() {
                bindings.bind(TensorId(i as u32), buffer.as_ref());
            }
            let encode = |id: TensorId, values: &[f32]| -> Vec<u8> {
                if g.desc(id).dtype == DType::F16 {
                    values
                        .iter()
                        .flat_map(|&v| half::f16::from_f32(v).to_le_bytes())
                        .collect()
                } else {
                    bytemuck::cast_slice(values).to_vec()
                }
            };
            for (id, value, n) in [(q, 0.25f32, 64), (k, 0.5f32, 32)] {
                native
                    .upload(
                        buffers[id.0 as usize].as_ref(),
                        &encode(id, &vec![value; n]),
                    )
                    .unwrap();
            }
            // Detect accidental reads of future cache and accidental full-cache copies.
            let nan: Vec<u16> = vec![half::f16::NAN.to_bits(); 70 * 32];
            for id in [kc, vc] {
                native
                    .upload(buffers[id.0 as usize].as_ref(), bytemuck::cast_slice(&nan))
                    .unwrap();
            }
            let mut plan = native.compile(&g).unwrap();
            let mut graph_handle = None;
            let mut previous = None;
            let mut previous_uid = 0;
            let mut history = [0f32; 70];
            let mut keys = [0f32; 70];
            for (step, pos) in (0usize..70).chain([10, 11, 31, 32, 69]).enumerate() {
                assert!(plan.retarget_independent_decode(&[pos]).unwrap());
                let value = step as f32 + 1.;
                history[pos as usize] = value;
                keys[pos] = 0.5;
                native
                    .upload(buffers[v.0 as usize].as_ref(), &encode(v, &[value; 32]))
                    .unwrap();
                native.execute(plan.as_ref(), &bindings).unwrap();
                let p = plan.as_any().downcast_ref::<PersistentPlan>().unwrap();
                let lock = p.native.lock().unwrap();
                let executable = lock.as_ref().unwrap();
                assert!(matches!(
                    executable.preparation,
                    crate::native_cache::Policy::Positioned { .. }
                ));
                assert_eq!(
                    *graph_handle.get_or_insert(executable.graph as usize),
                    executable.graph as usize
                );
                assert!(executable.native_uid != 0);
                if let Some(old) = previous {
                    let same_bucket = old / 32 == pos / 32;
                    assert_eq!(
                        executable.native_uid == previous_uid,
                        same_bucket && pos >= old
                    );
                }
                assert!(unsafe {
                    native.inner.shared.api.graph_uid(
                        executable.graph,
                        executable.native_uid,
                        executable.native_uid,
                    )
                });
                assert!(!unsafe {
                    native.inner.shared.api.graph_uid(
                        executable.graph,
                        executable.native_uid + 1,
                        0,
                    )
                });
                previous = Some(pos);
                previous_uid = executable.native_uid;
                drop(lock);
                let mut output = [0f32; 64];
                native
                    .download(
                        buffers[out.0 as usize].as_ref(),
                        bytemuck::cast_slice_mut(&mut output),
                    )
                    .unwrap();
                let begin = match mask {
                    infr_core::AttnMask::SlidingWindow(w) => (pos as usize + 1).saturating_sub(w),
                    _ => 0,
                };
                let mut weighted = 0.;
                let mut denominator = 0.;
                for row in begin..=pos {
                    let weight = (32. * 0.25 * keys[row] * 0.1767767f32).exp();
                    weighted += history[row] * weight;
                    denominator += weight;
                }
                let expected = weighted / denominator;
                // Rewinding clears only invalid future rows inside that bucket; reflect it in the oracle.
                if step >= 70 && previous.is_some() {
                    let end = ((pos as usize + 1).next_multiple_of(32)).min(70);
                    history[pos as usize + 1..end].fill(0.);
                    keys[pos + 1..end].fill(0.);
                }
                assert!(
                    output.iter().all(|v| (v - expected).abs() < 0.04),
                    "mask={mask:?} pos={pos} expected={expected} output={output:?}"
                );
            }
            assert!(!plan.retarget_independent_decode(&[70]).unwrap());
            // A replacement allocation must get a new UID; a stale cached op must never target old KV.
            let replacement = native.alloc(70 * 32 * 2, BufferUsage::Activations).unwrap();
            native
                .upload(replacement.as_ref(), bytemuck::cast_slice(&nan))
                .unwrap();
            bindings.bind(vc, replacement.as_ref());
            assert!(plan.retarget_independent_decode(&[0]).unwrap());
            native.execute(plan.as_ref(), &bindings).unwrap();
            let p = plan.as_any().downcast_ref::<PersistentPlan>().unwrap();
            assert_ne!(
                p.native.lock().unwrap().as_ref().unwrap().native_uid,
                previous_uid
            );
            let mut data = vec![0u16; 70 * 32];
            native
                .download(replacement.as_ref(), bytemuck::cast_slice_mut(&mut data))
                .unwrap();
            assert!(data[..32]
                .iter()
                .all(|&v| half::f16::from_bits(v).to_f32() == 75.));
            assert!(data[32..32 * 32].iter().all(|&v| v == 0));
            assert!(data[32 * 32..]
                .iter()
                .all(|&v| half::f16::from_bits(v).is_nan()));
        }
    }
}

#[test]
#[ignore = "requires pinned CPU ABI oracle; native-layout boundary I/O"]
fn state_layout_preserves_partial_upload_download_and_plain_graphs() {
    let native = runtime();
    let buffer = native.alloc(30 * 4, BufferUsage::Activations).unwrap();
    let data = (0..30).map(|i| i as f32 / 7.).collect::<Vec<_>>();
    native
        .upload(buffer.as_ref(), bytemuck::cast_slice(&data))
        .unwrap();
    {
        let _gate = native.inner.shared.gate.lock().unwrap();
        unsafe {
            native
                .materialize(
                    native.own(buffer.as_ref()).unwrap(),
                    DType::F32,
                    &[30],
                    StateLayout::Transposed {
                        rows: 3,
                        cols: 5,
                        batches: 2,
                    },
                )
                .unwrap();
        }
    }
    let patch = [91.25f32, -2.5, 8.75];
    native
        .upload_range(buffer.as_ref(), 11 * 4, bytemuck::cast_slice(&patch))
        .unwrap();
    let mut actual = vec![0f32; 30];
    native
        .download(buffer.as_ref(), bytemuck::cast_slice_mut(&mut actual))
        .unwrap();
    let mut expected = data;
    expected[11..14].copy_from_slice(&patch);
    assert_eq!(actual, expected);
    let mut partial = [0f32; 3];
    native
        .download_range(
            buffer.as_ref(),
            11 * 4,
            bytemuck::cast_slice_mut(&mut partial),
        )
        .unwrap();
    assert_eq!(partial, patch);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![30], DType::F32));
    let y = g.output(TensorDesc::new(vec![30], DType::F32));
    g.push(Op::Scale {
        x,
        dst: y,
        s: 2.,
        n: 30,
    });
    let output = native.alloc(30 * 4, BufferUsage::Readback).unwrap();
    let mut bindings = Bindings::new();
    bindings.bind(x, buffer.as_ref());
    bindings.bind(y, output.as_ref());
    native
        .execute(native.compile(&g).unwrap().as_ref(), &bindings)
        .unwrap();
    native
        .download(output.as_ref(), bytemuck::cast_slice_mut(&mut actual))
        .unwrap();
    assert_eq!(actual, expected.iter().map(|v| v * 2.).collect::<Vec<_>>());
}

#[test]
#[ignore = "requires pinned CPU ABI oracle; liveness workspace and imperative copies"]
fn workspace_reuses_intermediates_without_aliasing_partial_writes() {
    let mut g = Graph::new();
    let f = |n| TensorDesc::new(vec![n], DType::F32);
    let x = g.input(f(128));
    let scratch = g.internal(f(128));
    let snapshot = g.internal(f(128));
    let y = g.output(f(128));
    g.push(Op::Scale {
        x,
        dst: scratch,
        s: 2.,
        n: 128,
    });
    g.push(Op::Copy {
        src: scratch,
        src_off: 0,
        dst: snapshot,
        dst_off: 0,
        n: 128,
    });
    g.push(Op::Copy {
        src: x,
        src_off: 0,
        dst: scratch,
        dst_off: 32,
        n: 32,
    });
    g.push(Op::Add {
        a: snapshot,
        b: scratch,
        dst: y,
        n: 128,
    });
    super::tests::compare(&g, &[(x, (0..128).map(|i| i as f32 / 128.).collect())], 3);

    let native = runtime();
    let mut chain = Graph::new();
    let x = chain.input(f(4096));
    let y = chain.output(f(4096));
    let mut previous = x;
    for _ in 0..32 {
        let next = chain.internal(f(4096));
        chain.push(Op::Scale {
            x: previous,
            dst: next,
            s: 1.001,
            n: 4096,
        });
        previous = next;
    }
    chain.push(Op::Copy {
        src: previous,
        src_off: 0,
        dst: y,
        dst_off: 0,
        n: 4096,
    });
    let input = native.alloc(4096 * 4, BufferUsage::Activations).unwrap();
    let output = native.alloc(4096 * 4, BufferUsage::Readback).unwrap();
    let mut bindings = Bindings::new();
    bindings.bind(x, input.as_ref());
    bindings.bind(y, output.as_ref());
    let plan = native.compile(&chain).unwrap();
    native.execute(plan.as_ref(), &bindings).unwrap();
    let p = plan.as_any().downcast_ref::<PersistentPlan>().unwrap();
    let lock = p.native.lock().unwrap();
    let n = lock.as_ref().unwrap();
    let bytes =
        unsafe { (native.inner.shared.api.ggml_gallocr_get_buffer_size)(n.workspace.handle, 0) };
    assert!(
        bytes < 4096 * 4 * 16,
        "workspace failed to reuse temporaries: {bytes}"
    );
    eprintln!("liveness workspace: {bytes} bytes for 32 x 16-KiB intermediates");
    drop(lock);
    drop(plan);
    assert!(native.workspace.cached.lock().unwrap().is_some());
    native.release_transient_runtime();
    assert!(native.workspace.cached.lock().unwrap().is_none());
}

#[test]
#[ignore = "requires pinned CPU ABI oracle; larger reusable I/O allocation"]
fn tail_graph_uses_a_prefix_view_of_larger_buffers() {
    let native = runtime();
    let input = native.alloc(128 * 4, BufferUsage::Activations).unwrap();
    let output = native.alloc(128 * 4, BufferUsage::Readback).unwrap();
    native
        .upload(input.as_ref(), bytemuck::cast_slice(&[0.25f32; 128]))
        .unwrap();
    for length in [64, 17, 1] {
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![length], DType::F32));
        let y = g.output(TensorDesc::new(vec![length], DType::F32));
        g.push(Op::Scale {
            x,
            dst: y,
            s: 2.,
            n: length as u32,
        });
        let mut b = Bindings::new();
        b.bind(x, input.as_ref());
        b.bind(y, output.as_ref());
        native
            .execute(native.compile(&g).unwrap().as_ref(), &b)
            .unwrap();
        let mut values = vec![0f32; length];
        native
            .download_range(output.as_ref(), 0, bytemuck::cast_slice_mut(&mut values))
            .unwrap();
        assert_eq!(values, vec![0.5; length]);
    }
}

#[test]
#[ignore = "requires pinned CPU ABI oracle; weight updates invalidate native command caching"]
fn replacing_weights_rebuilds_the_native_plan_without_rebinding() {
    let native = runtime();
    let profile = native.profiler();
    profile.enable(true);
    let mut g = Graph::new();
    let x = g.input(TensorDesc::new(vec![32], DType::F32));
    let w = g.weight(TensorDesc::new(vec![32 * 32], DType::F32));
    let y = g.output(TensorDesc::new(vec![32], DType::F32));
    g.push(Op::Linear {
        x,
        weight: w,
        dst: y,
        m: 1,
        in_f: 32,
        out_f: 32,
        w_off: 0,
    });
    let input = native.alloc(32 * 4, BufferUsage::Activations).unwrap();
    let weights = native.alloc(32 * 32 * 4, BufferUsage::Weights).unwrap();
    let output = native.alloc(32 * 4, BufferUsage::Readback).unwrap();
    native
        .upload(input.as_ref(), bytemuck::cast_slice(&[0.5f32; 32]))
        .unwrap();
    let mut b = Bindings::new();
    b.bind(x, input.as_ref());
    b.bind(w, weights.as_ref());
    b.bind(y, output.as_ref());
    let plan = native.compile(&g).unwrap();
    for value in [0.25f32, 0.5] {
        native
            .upload(weights.as_ref(), bytemuck::cast_slice(&[value; 32 * 32]))
            .unwrap();
        native.execute(plan.as_ref(), &b).unwrap();
        let mut actual = [0f32; 32];
        native
            .download(output.as_ref(), bytemuck::cast_slice_mut(&mut actual))
            .unwrap();
        assert_eq!(actual, [value * 16.; 32]);
    }
    assert_eq!(profile.snapshot().lowerings, 2);
}

#[test]
#[ignore = "requires pinned CPU ABI oracle; bounded prefill chunks and recurrent transitions"]
fn prefill_64_128_256_then_decode_preserves_recurrent_sequence() {
    fn graph(rows: u32) -> (Graph, Vec<(TensorId, usize)>) {
        let mut g = Graph::new();
        let f = |n| TensorDesc::new(vec![n], DType::F32);
        let x = g.input(f(rows as usize * 24));
        let w = g.weight(f(96));
        let history = g.input(f(72));
        let b = g.input(f(rows as usize * 2));
        let alpha = g.input(f(rows as usize * 2));
        let coef = g.weight(f(2));
        let bias = g.weight(f(2));
        let state = g.input(f(32));
        let conv = g.internal(f(rows as usize * 24));
        let q = g.internal(f(rows as usize * 8));
        let k = g.internal(f(rows as usize * 8));
        let v = g.internal(f(rows as usize * 8));
        let out = g.output(f(rows as usize * 8));
        g.push(Op::Conv1dSilu {
            x,
            weight: w,
            state: history,
            state_trace: None,
            dst: conv,
            rows,
            channels: 24,
            kernel: 4,
        });
        for (offset, dst) in [(0, q), (8, k), (16, v)] {
            g.push(Op::CopyStrided {
                src: conv,
                src_off: offset,
                src_stride: 24,
                dst,
                dst_off: 0,
                dst_stride: 8,
                rows,
                n: 8,
            });
        }
        g.push(Op::DeltaNet {
            q,
            k,
            v,
            b,
            a: alpha,
            a_coef: coef,
            dt_bias: bias,
            state,
            state_trace: None,
            dst: out,
            rows,
            n_vhead: 2,
            n_khead: 2,
            head_k: 4,
            head_v: 4,
            eps: 1e-6,
            src_stride: 0,
        });
        (
            g,
            vec![
                (x, 256 * 24),
                (w, 96),
                (history, 72),
                (b, 256 * 2),
                (alpha, 256 * 2),
                (coef, 2),
                (bias, 2),
                (state, 32),
                (out, 256 * 8),
            ],
        )
    }
    let mut results = Vec::new();
    for chunk in [64, 128, 256] {
        for be in [
            Box::new(runtime()) as Box<dyn Backend>,
            Box::new(infr_cpu::CpuBackend::new_with(Arc::new(
                infr_core::config::Config::default(),
            ))),
        ] {
            let (_, specs) = graph(1);
            let mut buffers = specs
                .iter()
                .map(|(id, n)| (*id, be.alloc(n * 4, BufferUsage::Activations).unwrap()))
                .collect::<Vec<_>>();
            let upload = |buffers: &[(TensorId, Box<dyn Buffer>)], idx: usize, values: &[f32]| {
                be.upload_range(buffers[idx].1.as_ref(), 0, bytemuck::cast_slice(values))
                    .unwrap()
            };
            upload(
                &buffers,
                1,
                &(0..96)
                    .map(|i| (i % 7) as f32 / 20. - 0.2)
                    .collect::<Vec<_>>(),
            );
            upload(&buffers, 5, &[-0.7, -1.2]);
            upload(&buffers, 6, &[0.1, -0.2]);
            let mut start = 0;
            let mut all = Vec::new();
            for rows in std::iter::repeat_n(chunk, 273 / chunk)
                .chain((273 % chunk != 0).then_some(273 % chunk))
                .chain([1, 1, 1])
            {
                let (g, _) = graph(rows as u32);
                // The generic CPU oracle requires exact output buffers. Keep
                // recurrent state and weights across chunks, replace only I/O.
                for (idx, width) in [(0, 24), (3, 2), (4, 2), (8, 8)] {
                    buffers[idx].1 = be
                        .alloc(rows * width * 4, BufferUsage::Activations)
                        .unwrap();
                }
                let mut bindings = Bindings::new();
                for (id, buffer) in &buffers {
                    bindings.bind(*id, buffer.as_ref());
                }
                upload(
                    &buffers,
                    0,
                    &(start * 24..(start + rows) * 24)
                        .map(|i| (i % 31) as f32 / 32. - 0.3)
                        .collect::<Vec<_>>(),
                );
                upload(&buffers, 3, &vec![0.2; rows * 2]);
                upload(&buffers, 4, &vec![-0.5; rows * 2]);
                let plan = be.compile(&g).unwrap();
                be.execute(plan.as_ref(), &bindings).unwrap();
                let mut values = vec![0f32; rows * 8];
                be.download(buffers[8].1.as_ref(), bytemuck::cast_slice_mut(&mut values))
                    .unwrap();
                all.extend(values);
                start += rows;
            }
            for idx in [2, 7] {
                let mut state = vec![0f32; specs[idx].1];
                be.download(
                    buffers[idx].1.as_ref(),
                    bytemuck::cast_slice_mut(&mut state),
                )
                .unwrap();
                all.extend(state);
            }
            assert_eq!(start, 276);
            results.push(all);
        }
    }
    for result in &results[1..] {
        let max = result
            .iter()
            .zip(&results[0])
            .map(|(a, b)| (a - b).abs())
            .fold(0f32, f32::max);
        assert!(
            result.iter().all(|v| v.is_finite()) && max < 0.003,
            "chunk/state transition error={max}"
        );
    }
}

#[test]
#[ignore = "requires pinned CPU ABI oracle; row-preserving F32 to F16 Prefill KV copies"]
fn prefill_kv_copy_keeps_rows_and_preserves_unwritten_cache() {
    let native = runtime();
    for (rows, source_dtype) in [1usize, 64, 128, 256, 512, 1024]
        .into_iter()
        .flat_map(|rows| [DType::F32, DType::F16].map(|dtype| (rows, dtype)))
    {
        let width = 64;
        let mut g = Graph::new();
        let x = g.input(TensorDesc::new(vec![rows * width], source_dtype));
        let cache = g.input(TensorDesc::new(vec![(rows + 5) * width], DType::F16));
        g.push(Op::WriteKv {
            src: x,
            cache,
            rows: rows as u32,
            row_stride: width as u32,
            pos: 2,
        });
        let values: Vec<f32> = (0..rows * width)
            .map(|i| (i % 101) as f32 * 0.01 - 0.4)
            .collect();
        let input: Vec<u8> = if source_dtype == DType::F16 {
            values
                .iter()
                .flat_map(|v| half::f16::from_f32(*v).to_bits().to_le_bytes())
                .collect()
        } else {
            bytemuck::cast_slice(&values).to_vec()
        };
        let source = native.alloc(input.len(), BufferUsage::Activations).unwrap();
        let target = native
            .alloc((rows + 5) * width * 2, BufferUsage::Activations)
            .unwrap();
        native.upload(source.as_ref(), &input).unwrap();
        native
            .upload(target.as_ref(), &vec![0u8; target.len_bytes()])
            .unwrap();
        let mut bindings = Bindings::new();
        bindings.bind(x, source.as_ref());
        bindings.bind(cache, target.as_ref());
        let plan = native.compile(&g).unwrap();
        for _ in 0..2 {
            native.execute(plan.as_ref(), &bindings).unwrap();
            if rows > 1 {
                let plan = plan.as_any().downcast_ref::<PersistentPlan>().unwrap();
                let exec = plan.native.lock().unwrap();
                let exec = exec.as_ref().unwrap();
                let api = &native.inner.shared.api;
                let has_update = unsafe {
                    (0..(api.ggml_graph_n_nodes)(exec.graph)).any(|i| {
                        let node = (api.ggml_graph_node)(exec.graph, i);
                        CStr::from_ptr((api.ggml_op_desc)(node))
                            .to_string_lossy()
                            .contains("SET_ROWS")
                    })
                };
                assert!(has_update, "Prefill must expose the whole-cache producer");
            }
            let mut bytes = vec![0u8; target.len_bytes()];
            native.download(target.as_ref(), &mut bytes).unwrap();
            assert!(bytes[..2 * width * 2].iter().all(|&b| b == 0));
            assert!(bytes[(rows + 2) * width * 2..].iter().all(|&b| b == 0));
            for (i, &value) in values.iter().enumerate() {
                let at = (2 * width + i) * 2;
                assert_eq!(
                    u16::from_le_bytes([bytes[at], bytes[at + 1]]),
                    half::f16::from_f32(value).to_bits(),
                    "rows={rows} i={i}"
                );
            }
        }
    }
}
#[test]
#[ignore = "requires pinned CPU ABI oracle; routed FFN is not a hardware performance test"]
fn routed_ffn_grouping_and_order_match_common_cpu_semantics() {
    use infr_core::{graph::MoeGating, Activation, DType, Graph, Op, TensorDesc};
    for rows in [1, 3] {
        for (gating, before, fused) in [
            (MoeGating::Softmax, false, false),
            (MoeGating::Sigmoid, true, false),
            (MoeGating::SqrtSoftplus, false, true),
        ] {
            let mut g = Graph::new();
            let f = |n| TensorDesc::new(vec![n], DType::F32);
            let x = g.input(f(rows * 32));
            let router = g.weight(f(32 * 4));
            let scratch = g.internal(f(rows * 32));
            let y = g.output(f(rows * 32));
            let gate = g.weight(f(4 * 32 * 64 * if fused { 2 } else { 1 }));
            let up = if fused {
                gate
            } else {
                g.weight(f(4 * 32 * 64))
            };
            let down = g.weight(f(4 * 64 * 32));
            g.push(Op::Scale {
                x,
                dst: scratch,
                s: 0.9,
                n: (rows * 32) as u32,
            });
            g.push(Op::MoeFfn {
                x: scratch,
                router_x: scratch,
                router,
                gate_exps: gate,
                up_exps: up,
                down_exps: down,
                down_scale: None,
                fused_gate_up: fused,
                dst: scratch,
                ne: 32,
                n_expert: 4,
                n_used: 2,
                n_ff_exp: 64,
                scale: 0.8,
                act: Activation::Silu,
                swiglu_clamp: (!before).then_some(0.4),
                gating,
                norm_w: !before,
                weight_before: before,
                ep_band: None,
                exp_probs_b: None,
                n_expert_groups: 0,
                n_expert_groups_used: 0,
                expert_ids: None,
            });
            g.push(Op::Add {
                a: scratch,
                b: x,
                dst: y,
                n: (rows * 32) as u32,
            });
            let mut init = Vec::new();
            for (id, seed) in [(x, 3), (router, 7), (gate, 11), (up, 13), (down, 17)] {
                if init.iter().any(|(old, _)| *old == id) {
                    continue;
                }
                init.push((
                    id,
                    (0..g.desc(id).numel())
                        .map(|i| ((i * seed % 29) as f32 - 14.) * 0.01)
                        .collect(),
                ));
            }
            super::tests::compare(&g, &init, 2);
        }
    }
}

#[test]
#[ignore = "requires explicit MoE GGUF and pinned CPU ABI oracle"]
fn full_moe_cached_and_streamed_sessions_match_shared_cpu_runner() {
    let path = std::env::var_os("INFR_NPU_MOE_MODEL_TEST").expect("explicit MoE model path");
    let mut results = Vec::new();
    let full_cache_mib = std::env::var("INFR_NPU_MODEL_CACHE_MIB")
        .map(|s| s.parse::<u64>().expect("cache MiB must be an integer"))
        .unwrap_or(1024);
    for cache in [Some(full_cache_mib), Some(0), None] {
        let mut cfg = infr_core::config::Config::default();
        cfg.device.ubatch = Some(8);
        cfg.device.ubatch_specified = true;
        cfg.device.threads = Some(4);
        cfg.sampling.temp = 0.;
        cfg.paging.dram = cache.map(|n| infr_core::SizeSpec::Bytes(n * 1024 * 1024));
        cfg.kv.type_k = Some(DType::F16);
        cfg.kv.type_v = Some(DType::F16);
        let cfg = Arc::new(cfg);
        let backend: Box<dyn Backend> = if cache.is_some() {
            Box::new(runtime())
        } else {
            Box::new(infr_cpu::CpuBackend::new_with(cfg.clone()))
        };
        let model = infr_llama::SeamModel::load_with(Path::new(&path), None, cfg).unwrap();
        let mut session = model.backend_session(backend, 128).unwrap();
        let before = session.expert_source_stats();
        let mut runs = Vec::new();
        for prompt in [
            "The capital of France is",
            "Hello",
            "The capital of France is",
        ] {
            let ids = model.encode(prompt).unwrap();
            let (out, _) = model
                .generate_backend_ids(&mut session, &ids, 3, None, |_| {})
                .unwrap();
            runs.push(out);
        }
        if let Some(before) = before {
            let after = session.expert_source_stats().unwrap();
            assert!(
                after.cache_bytes + after.prepared_cache_limit_bytes
                    <= cache.unwrap() * 1024 * 1024
            );
            if cache == Some(0) {
                assert_eq!(after.cache_bytes, 0);
                assert_eq!(after.prepared_cache_limit_bytes, 0);
                assert!(after.reads > before.reads);
            } else {
                assert_eq!(after.cache_bytes, after.payload_bytes);
                assert_eq!(before.reads, after.reads);
            }
        }
        results.push(runs);
    }
    assert_eq!(
        results[0], results[1],
        "changing supply tiers changed greedy tokens"
    );
    assert_eq!(
        results[0], results[2],
        "MoE backend model semantics differ from common CPU runner"
    );
}

#[test]
#[ignore = "requires pinned CPU ABI oracle; prepared expert lifetime and weight revision"]
fn prepared_expert_cache_tracks_weight_updates_and_decode_retarget() {
    let native = runtime();
    native.reserve_prepared_expert_cache(12 * 1024).unwrap();
    let mut g = Graph::new();
    let f = |n| TensorDesc::new(vec![n], DType::F32);
    let x = g.input(f(32));
    let r = g.weight(f(64));
    let gate = g.weight(f(2048));
    let up = g.weight(f(2048));
    let down = g.weight(f(2048));
    let y = g.output(f(32));
    g.retarget_single_decode = Some(0);
    g.push(Op::MoeFfn {
        x,
        router_x: x,
        router: r,
        gate_exps: gate,
        up_exps: up,
        down_exps: down,
        down_scale: None,
        fused_gate_up: false,
        dst: y,
        ne: 32,
        n_expert: 2,
        n_used: 1,
        n_ff_exp: 32,
        scale: 1.,
        act: Activation::Silu,
        swiglu_clamp: None,
        gating: infr_core::graph::MoeGating::Softmax,
        norm_w: true,
        weight_before: false,
        ep_band: None,
        exp_probs_b: None,
        n_expert_groups: 0,
        n_expert_groups_used: 0,
        expert_ids: None,
    });
    let mut buffers = Vec::new();
    for (i, t) in g.tensors.iter().enumerate() {
        let buf = native
            .alloc(
                t.desc.numel() * 4,
                if t.kind == TensorKind::Weight {
                    BufferUsage::Weights
                } else {
                    BufferUsage::Activations
                },
            )
            .unwrap();
        let value = if TensorId(i as u32) == x {
            0.2f32
        } else {
            0.03f32
        };
        native
            .upload(
                buf.as_ref(),
                bytemuck::cast_slice(&vec![value; t.desc.numel()]),
            )
            .unwrap();
        buffers.push(buf);
    }
    let mut b = Bindings::new();
    for (i, buf) in buffers.iter().enumerate() {
        b.bind(TensorId(i as u32), buf.as_ref());
    }
    let mut plan = native.compile(&g).unwrap();
    let mut first = None;
    for pos in 0..3 {
        assert!(plan.retarget_independent_decode(&[pos]).unwrap());
        native.execute(plan.as_ref(), &b).unwrap();
        let mut out = vec![0f32; 32];
        native
            .download(
                buffers[y.0 as usize].as_ref(),
                bytemuck::cast_slice_mut(&mut out),
            )
            .unwrap();
        assert!(out.iter().all(|v| v.is_finite()));
        if let Some(old) = &first {
            assert_eq!(old, &out);
        } else {
            first = Some(out);
        }
    }
    let mut stats = infr_core::routed_experts::ExpertStoreStats::default();
    native.expert_weights.lock().unwrap().stats(&mut stats);
    assert_eq!((stats.prepared_hits, stats.prepared_misses), (2, 1));
    let original_slot = native.expert_weights.lock().unwrap().first_cached_weight();
    native
        .upload(
            buffers[gate.0 as usize].as_ref(),
            bytemuck::cast_slice(&vec![0.06f32; 2048]),
        )
        .unwrap();
    native.execute(plan.as_ref(), &b).unwrap();
    let mut changed = vec![0f32; 32];
    native
        .download(
            buffers[y.0 as usize].as_ref(),
            bytemuck::cast_slice_mut(&mut changed),
        )
        .unwrap();
    assert_ne!(first.unwrap(), changed);
    assert!(Arc::ptr_eq(
        &original_slot,
        &native.expert_weights.lock().unwrap().first_cached_weight()
    ));
    native.expert_weights.lock().unwrap().stats(&mut stats);
    assert_eq!(stats.prepared_misses, 2);
}

#[test]
#[ignore = "requires explicit MoE GGUF and pinned CPU ABI oracle; raw-logit diagnostic"]
fn moe_model_teacher_forced_logits_diagnostic() {
    let path = std::env::var_os("INFR_NPU_MOE_MODEL_TEST").expect("explicit model");
    let mut cfg = infr_core::config::Config::default();
    cfg.device.ubatch = Some(8);
    cfg.device.ubatch_specified = true;
    cfg.device.threads = Some(4);
    cfg.sampling.temp = 0.;
    cfg.kv.type_k = Some(DType::F16);
    cfg.kv.type_v = Some(DType::F16);
    cfg.paging.dram = Some(infr_core::SizeSpec::Bytes(512 * 1024 * 1024));
    let cfg = Arc::new(cfg);
    let mut inputs = Vec::new();
    let mut reference = Vec::new();
    let model = infr_llama::SeamModel::load_with(Path::new(&path), None, cfg.clone()).unwrap();
    let mut ids = model.encode("The capital of France is").unwrap();
    {
        let cpu = infr_cpu::CpuBackend::new_with(cfg.clone());
        let mut session = model.backend_session(Box::new(cpu), 128).unwrap();
        for _ in 0..2 {
            inputs.push(ids.clone());
            let logits = model.backend_prompt_logits(&mut session, &ids).unwrap();
            let next = logits
                .iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0;
            ids.push(next as u32);
            reference.push(logits);
        }
    }
    let mut session = model.backend_session(Box::new(runtime()), 128).unwrap();
    let mut reports = Vec::new();
    for (ids, expected) in inputs.iter().zip(&reference) {
        let actual = model.backend_prompt_logits(&mut session, ids).unwrap();
        assert_eq!(actual.len(), expected.len());
        assert!(actual.iter().all(|x| x.is_finite()));
        let dot: f64 = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| *a as f64 * *b as f64)
            .sum();
        let aa: f64 = actual.iter().map(|a| (*a as f64).powi(2)).sum();
        let bb: f64 = expected.iter().map(|a| (*a as f64).powi(2)).sum();
        let mse: f64 = actual
            .iter()
            .zip(expected)
            .map(|(a, b)| (*a as f64 - *b as f64).powi(2))
            .sum::<f64>()
            / actual.len() as f64;
        let top = |values: &[f32]| {
            let mut order: Vec<_> = values.iter().copied().enumerate().collect();
            order.sort_by(|a, b| b.1.total_cmp(&a.1));
            order.truncate(8);
            order
        };
        let report = serde_json::json!({"input":ids,"cosine":dot/(aa*bb).sqrt(),"rmse":mse.sqrt(),
            "max_error":actual.iter().zip(expected).map(|(a,b)|(a-b).abs()).fold(0f32,f32::max),"native":top(&actual),"reference":top(expected)});
        eprintln!("LOGIT_DIAGNOSTIC {report}");
        reports.push(report);
    }
    if let Some(path) = std::env::var_os("INFR_NPU_LOGIT_REPORT") {
        std::fs::write(path, serde_json::to_vec_pretty(&reports).unwrap()).unwrap();
    }
}
