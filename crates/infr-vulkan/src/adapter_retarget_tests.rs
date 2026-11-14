use super::*;

fn attention_graph(positions: &[usize]) -> (Graph, TensorId, TensorId, TensorId, TensorId) {
    let rows = positions.len();
    let mut g = Graph::new();
    g.independent_rows = rows > 1;
    g.retarget_independent_decode = rows > 1;
    g.retarget_single_decode = (rows == 1).then_some(positions[0] as u32);
    g.sequence_spans = positions
        .iter()
        .enumerate()
        .map(|(i, &p)| SequenceSpan {
            row_start: i as u32,
            rows: 1,
            start_pos: p as u32,
        })
        .collect();
    if rows == 1 {
        g.sequence_spans.clear();
    }
    let q = g.input(infr_core::TensorDesc::new(
        [rows, 2, 64],
        infr_core::DType::F16,
    ));
    let k = g.input(infr_core::TensorDesc::new(
        [32770, 64],
        infr_core::DType::F16,
    ));
    let v = g.input(infr_core::TensorDesc::new(
        [32770, 64],
        infr_core::DType::F16,
    ));
    let out = g.output(infr_core::TensorDesc::new(
        [rows, 2, 64],
        infr_core::DType::F32,
    ));
    g.push(Op::Attention {
        q,
        k_cache: k,
        v_cache: v,
        dst: out,
        rows: rows as u32,
        kv_len: positions[0] as u32 + rows as u32,
        n_head: 2,
        n_kv: 1,
        head_dim: 64,
        scale: 0.125,
        mask: AttnMask::Causal,
        pos: positions[0] as u32,
        sinks: None,
    });
    (g, q, k, v, out)
}

#[test]
fn retarget_static_plan_contract_and_geometry_boundary() -> Result<()> {
    for lanes in [2, 4, 8] {
        let old = (0..lanes).map(|i| 30720 + i * 100).collect::<Vec<_>>();
        let new = old.iter().map(|p| p + 1).collect::<Vec<_>>();
        let (g, _, _, _, _) = attention_graph(&old);
        let next = retarget_independent_graph(&g, &new)?.unwrap();
        assert_eq!(
            next.sequence_spans
                .iter()
                .map(|s| s.start_pos as usize)
                .collect::<Vec<_>>(),
            new
        );
        assert_eq!(g.sequence_spans[0].start_pos, old[0] as u32);
        match &next.ops[0] {
            Op::Attention { pos, kv_len, .. } => {
                assert_eq!(*pos, new[0] as u32);
                assert_eq!(*kv_len, (new[0] + lanes) as u32);
            }
            _ => unreachable!(),
        }
        let mut unsupported = g.clone();
        unsupported.retarget_independent_decode = false;
        assert!(retarget_independent_graph(&unsupported, &new)?.is_none());
        assert!(retarget_independent_graph(&g, &new[..1])?.is_none());
        let mut invalid = new.clone();
        invalid[1] = usize::MAX;
        assert!(retarget_independent_graph(&g, &invalid)?.is_none());
        unsupported = g.clone();
        unsupported.sequence_spans[0].rows = 2;
        assert!(retarget_independent_graph(&unsupported, &new)?.is_none());
        unsupported = g.clone();
        unsupported.mtp_verify = true;
        assert!(retarget_independent_graph(&unsupported, &new)?.is_none());
    }
    let (g, _, _, _, _) = attention_graph(&[32767, 32767]);
    assert!(retarget_independent_graph(&g, &[32768, 32768])?.is_none());
    // Rewind and independently changing session depths are legal within one geometry bucket.
    let (g, _, _, _, _) = attention_graph(&[30730, 30780]);
    assert!(retarget_independent_graph(&g, &[30721, 30791])?.is_some());
    Ok(())
}

#[test]
fn scalar_retarget_preserves_coordinates_metadata_and_rejects_layout_changes() -> Result<()> {
    for (k_dtype, v_dtype) in [infr_core::DType::F16, infr_core::DType::Q8_0]
        .into_iter()
        .flat_map(|k| [infr_core::DType::F16, infr_core::DType::Q8_0].map(|v| (k, v)))
    {
        for window in [None, Some(512)] {
            let mut accepted = 0;
            for position in [
                0, 1, 63, 64, 511, 512, 1023, 1024, 8191, 8192, 15359, 15360, 30720, 30721, 32767,
            ] {
                let (mut graph, _, k, v, _) = attention_graph(&[position]);
                graph.tensors[k.0 as usize].desc.dtype = k_dtype;
                graph.tensors[v.0 as usize].desc.dtype = v_dtype;
                if let Op::Attention { mask, .. } = &mut graph.ops[0] {
                    *mask = window.map_or(AttnMask::Causal, AttnMask::SlidingWindow);
                }
                let mut plan = VkDecodePlan::new_cpu(&graph, false, true);
                plan.prepare()?;
                let address = plan.static_scratch_metadata()? as *const StaticScratchMetadata;
                if plan.retarget_independent_decode(&[position + 1])? {
                    accepted += 1;
                    assert_eq!(plan.graph.retarget_single_decode, Some(position as u32 + 1));
                    assert!(plan.graph.sequence_spans.is_empty());
                    assert!(!plan.graph.independent_rows);
                    assert_eq!(
                        address,
                        plan.static_scratch_metadata()? as *const StaticScratchMetadata
                    );
                    let fresh = StaticScratchMetadata::analyze(&plan.graph)?;
                    assert_eq!(plan.static_scratch_metadata()?.layout, fresh.layout);
                    assert_eq!(
                        plan.static_scratch_metadata()?.reset_indices,
                        fresh.reset_indices
                    );
                    match &plan.graph.ops[0] {
                        Op::Attention { pos, kv_len, .. } => {
                            assert_eq!(*pos, position as u32 + 1);
                            assert_eq!(*kv_len, position as u32 + 2);
                        }
                        _ => unreachable!(),
                    }
                }
                let mut unsupported = graph.clone();
                unsupported.retarget_single_decode = None;
                assert!(retarget_independent_graph(&unsupported, &[position + 1])?.is_none());
                unsupported = graph.clone();
                unsupported.mtp_verify = true;
                assert!(retarget_independent_graph(&unsupported, &[position + 1])?.is_none());
                assert!(retarget_independent_graph(&graph, &[usize::MAX])?.is_none());
                assert!(retarget_independent_graph(&graph, &[position, position])?.is_none());
            }
            assert!(
                accepted >= 4,
                "k={k_dtype:?}, v={v_dtype:?}, window={window:?}"
            );
        }
    }
    let (mut graph, _, _, _, _) = attention_graph(&[30720]);
    if let Op::Attention { sinks, .. } = &mut graph.ops[0] {
        *sinks = Some(TensorId(0));
    }
    assert!(retarget_independent_graph(&graph, &[30721])?.is_none());
    let (graph, _, _, _, _) = attention_graph(&[63]);
    assert!(retarget_independent_graph(&graph, &[64])?.is_none());
    Ok(())
}

#[test]
#[ignore = "serial Vulkan0, cached static metadata versus newly compiled multi-session Attention"]
fn retarget_static_plan_matches_fresh_gpu() -> Result<()> {
    use infr_core::{Backend, BufferUsage};
    let be_ = VulkanBackend::new_on(0)?;
    for lanes in [1, 2, 4, 8] {
        let old = vec![30720; lanes];
        let new = (0..lanes).map(|i| 30721 + i * 3).collect::<Vec<_>>();
        let (graph, q, k, v, out) = attention_graph(&old);
        let mut cached = be_.compile(&graph)?;
        cached.prepare()?;
        assert!(cached.retarget_independent_decode(&new)?);
        let (fresh, _, _, _, _) = attention_graph(&new);
        let fresh = be_.compile(&fresh)?;
        let query = be_.alloc(lanes * 2 * 64 * 2, BufferUsage::Activations)?;
        let qhost = (0..lanes * 2 * 64)
            .map(|i| half::f16::from_f32((i % 19) as f32 / 32. - 0.25).to_bits())
            .collect::<Vec<_>>();
        be_.upload(query.as_ref(), bytemuck::cast_slice(&qhost))?;
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for lane in 0..lanes {
            for bank in [&mut keys, &mut values] {
                let b = be_.alloc(32770 * 64 * 2, BufferUsage::KvCache)?;
                let data = (0..32770 * 64)
                    .map(|i| {
                        half::f16::from_f32(((i * 13 + lane * 7) % 61) as f32 / 64. - 0.5).to_bits()
                    })
                    .collect::<Vec<_>>();
                be_.upload(b.as_ref(), bytemuck::cast_slice(&data))?;
                bank.push(b);
            }
        }
        let output = be_.alloc(lanes * 2 * 64 * 4, BufferUsage::Readback)?;
        let mut bindings = Bindings::new();
        bindings.bind(q, query.as_ref());
        bindings.bind(out, output.as_ref());
        if lanes == 1 {
            bindings.bind(k, keys[0].as_ref());
            bindings.bind(v, values[0].as_ref());
        } else {
            bindings.bind_rows(k, keys.iter().map(|b| b.as_ref()).collect());
            bindings.bind_rows(v, values.iter().map(|b| b.as_ref()).collect());
        }
        be_.execute(fresh.as_ref(), &bindings)?;
        let mut expected = vec![0u32; lanes * 2 * 64];
        be_.download(output.as_ref(), bytemuck::cast_slice_mut(&mut expected))?;
        be_.execute(cached.as_ref(), &bindings)?;
        let mut got = vec![0u32; lanes * 2 * 64];
        be_.download(output.as_ref(), bytemuck::cast_slice_mut(&mut got))?;
        assert_eq!(got, expected, "lanes={lanes}");
    }
    Ok(())
}
