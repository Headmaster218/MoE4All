use super::*;

fn attention_graph(positions: &[usize]) -> (Graph, TensorId, TensorId, TensorId, TensorId) {
    let rows = positions.len();
    let mut g = Graph::new();
    g.independent_rows = true;
    g.retarget_independent_decode = true;
    g.sequence_spans = positions
        .iter()
        .enumerate()
        .map(|(i, &p)| SequenceSpan {
            row_start: i as u32,
            rows: 1,
            start_pos: p as u32,
        })
        .collect();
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
#[ignore = "serial Vulkan0, cached static metadata versus newly compiled multi-session Attention"]
fn retarget_static_plan_matches_fresh_gpu() -> Result<()> {
    use infr_core::{Backend, BufferUsage};
    let be_ = VulkanBackend::new_on(0)?;
    for lanes in [2, 4, 8] {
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
        bindings.bind_rows(k, keys.iter().map(|b| b.as_ref()).collect());
        bindings.bind_rows(v, values.iter().map(|b| b.as_ref()).collect());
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
