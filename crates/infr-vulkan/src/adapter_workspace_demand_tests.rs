use super::*;
use infr_core::{DType, TensorDesc};

#[test]
fn unused_scratch_is_omitted_without_renumbering_or_dropping_operands() {
    for rows in [1usize, 4, 256, 512, 1024, 2048, 4096] {
        let mut graph = Graph::new();
        let input = graph.input(TensorDesc::new(vec![rows, 8], DType::F32));
        let unused = graph.internal(TensorDesc::new(vec![rows, 6144], DType::F32));
        let read_before_write = graph.internal(TensorDesc::new(vec![rows, 8], DType::F32));
        let written = graph.internal(TensorDesc::new(vec![rows, 8], DType::F32));
        let write_only = graph.internal(TensorDesc::new(vec![rows, 8], DType::F16));
        graph.push(Op::Add {
            a: input,
            b: read_before_write,
            dst: written,
            n: (rows * 8) as u32,
        });
        graph.push(Op::Copy {
            src: written,
            src_off: 0,
            dst: write_only,
            dst_off: 0,
            n: (rows * 8) as u32,
        });
        let metadata = StaticScratchMetadata::analyze(&graph).unwrap();
        assert_eq!(metadata.layout.len(), graph.tensors.len());
        assert_eq!(metadata.layout[unused.0 as usize], None);
        assert_eq!(metadata.layout[input.0 as usize], None);
        assert_eq!(
            metadata.layout[written.0 as usize],
            Some(rows.div_ceil(64) * 64 * 8 * 4)
        );
        assert!(metadata.layout[write_only.0 as usize].is_some());
        assert_eq!(metadata.reset_indices, [read_before_write.0 as usize]);
        // The same declaration becomes live as soon as a model variant references it.
        graph.push(Op::Scale {
            x: unused,
            dst: unused,
            s: 1.0,
            n: (rows * 6144) as u32,
        });
        assert_eq!(
            scratch_layout(&graph).unwrap()[unused.0 as usize],
            Some(rows.div_ceil(64) * 64 * 6144 * 4)
        );
    }
}

#[test]
fn sparse_attention_does_not_allocate_unused_gather_buffers() {
    let mut graph = Graph::new();
    let desc = TensorDesc::new(vec![256, 24 * 256], DType::F32);
    let q = graph.internal(desc.clone());
    let dst = graph.internal(desc);
    let k = graph.input(TensorDesc::new(vec![32768, 512], DType::F16));
    let v = graph.input(TensorDesc::new(vec![32768, 512], DType::F16));
    let indices = graph.internal(TensorDesc::new(vec![256, 512], DType::I32));
    let gather = graph.internal(TensorDesc::new(vec![2051, 512], DType::F16));
    graph.push(Op::QsaBatchAttention {
        q,
        k_cache: k,
        v_cache: v,
        indices,
        dst,
        rows: 256,
        kv_len: 32768,
        n_head: 24,
        n_kv: 2,
        head_dim: 256,
        top_blocks: 512,
        ratio: 4,
        scale: 0.0625,
    });
    let layout = scratch_layout(&graph).unwrap();
    for id in [q, dst, indices] {
        assert!(layout[id.0 as usize].is_some());
    }
    assert_eq!(layout[gather.0 as usize], None);
    graph.push(Op::Copy {
        src: gather,
        src_off: 0,
        dst: gather,
        dst_off: 0,
        n: 2051 * 512,
    });
    assert!(scratch_layout(&graph).unwrap()[gather.0 as usize].is_some());
}
