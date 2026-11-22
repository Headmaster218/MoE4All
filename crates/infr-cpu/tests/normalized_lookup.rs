use infr_core::{
    backend::{Backend, Bindings, BufferUsage},
    graph::{Graph, Op},
    DType, TensorDesc,
};
use infr_cpu::CpuBackend;

#[test]
fn zero_dot_floor_and_image_mask_are_part_of_the_shared_graph_contract() {
    let be = CpuBackend::new();
    let mut graph = Graph::new();
    let (rows, hc, dim) = (2usize, 4usize, 37usize);
    let x = graph.input(TensorDesc::new(vec![rows, hc * dim], DType::F32));
    let kv = graph.input(TensorDesc::new(vec![rows, (hc + 1) * dim], DType::F32));
    let w = graph.weight(TensorDesc::new(vec![hc, dim], DType::F32));
    let mask = graph.input(TensorDesc::new(vec![rows], DType::I32));
    let dst = graph.output(TensorDesc::new(vec![rows, hc * dim], DType::F32));
    graph.push(Op::NormalizedLookupInject {
        x,
        kv,
        weight: w,
        invert_mask: false,
        token_mask: Some(mask),
        dst,
        rows: rows as u32,
        hc: hc as u32,
        dim: dim as u32,
        eps: 1e-6,
    });
    let plan = be.compile(&graph).unwrap();
    let mut buffers = Vec::new();
    let mut bindings = Bindings::new();
    for (id, values) in [
        (x, vec![0.; rows * hc * dim]),
        (kv, vec![1.; rows * (hc + 1) * dim]),
        (w, vec![1.; hc * dim]),
        (dst, vec![0.; rows * hc * dim]),
    ] {
        let b = be
            .alloc(values.len() * 4, BufferUsage::Activations)
            .unwrap();
        be.upload(b.as_ref(), bytemuck::cast_slice::<f32, u8>(&values))
            .unwrap();
        buffers.push((id, b));
    }
    let m = be.alloc(rows * 4, BufferUsage::Activations).unwrap();
    be.upload(m.as_ref(), bytemuck::cast_slice(&[1i32, 0]))
        .unwrap();
    for (id, b) in &buffers {
        bindings.bind(*id, b.as_ref());
    }
    bindings.bind(mask, m.as_ref());
    be.execute(plan.as_ref(), &bindings).unwrap();
    let output = &buffers.iter().find(|(id, _)| *id == dst).unwrap().1;
    let mut bytes = vec![0u8; rows * hc * dim * 4];
    be.download(output.as_ref(), &mut bytes).unwrap();
    let values: &[f32] = bytemuck::cast_slice(&bytes);
    let expected = 1f32 / (1f32 + (-0.001f32).exp());
    for v in &values[..hc * dim] {
        assert!((v - expected).abs() < 1e-7);
    }
    for v in &values[hc * dim..] {
        assert_eq!(*v, 0.);
    }
    if let Op::NormalizedLookupInject { invert_mask, .. } = &mut graph.ops[0] {
        *invert_mask = true;
    }
    let inverted = be.compile(&graph).unwrap();
    be.execute(inverted.as_ref(), &bindings).unwrap();
    be.download(output.as_ref(), &mut bytes).unwrap();
    let values: &[f32] = bytemuck::cast_slice(&bytes);
    assert!(values[..hc * dim].iter().all(|&v| v == 0.0));
    assert!(values[hc * dim..]
        .iter()
        .all(|&v| (v - expected).abs() < 1e-7));
    if let Op::NormalizedLookupInject { dim, .. } = &mut graph.ops[0] {
        *dim = 38;
    }
    assert!(be.compile(&graph).is_err());
}
