use super::*;

#[test]
fn retirement_requires_a_sparse_graph_without_dense_attention() {
    use infr_core::{DType, TensorDesc};
    let mut graph = Graph::new();
    let q = graph.internal(TensorDesc::new(vec![256, 256], DType::F16));
    let dst = graph.internal(TensorDesc::new(vec![256, 256], DType::F32));
    let k = graph.input(TensorDesc::new(vec![4096, 256], DType::F16));
    let v = graph.input(TensorDesc::new(vec![4096, 256], DType::F16));
    let indices = graph.input(TensorDesc::new(vec![256, 1], DType::I32));
    assert!(
        !StaticScratchMetadata::analyze(&graph)
            .unwrap()
            .sparse_attention_only
    );
    graph.push(Op::QsaBatchAttention {
        q,
        k_cache: k,
        v_cache: v,
        indices,
        dst,
        rows: 256,
        kv_len: 4096,
        n_head: 1,
        n_kv: 1,
        head_dim: 256,
        top_blocks: 1,
        ratio: 4,
        scale: 0.0625,
    });
    assert!(
        StaticScratchMetadata::analyze(&graph)
            .unwrap()
            .sparse_attention_only
    );
    graph.push(Op::Attention {
        q,
        k_cache: k,
        v_cache: v,
        dst,
        rows: 256,
        kv_len: 4096,
        n_head: 1,
        n_kv: 1,
        head_dim: 256,
        scale: 0.0625,
        mask: AttnMask::Causal,
        pos: 4096 - 256,
        sinks: None,
    });
    assert!(
        !StaticScratchMetadata::analyze(&graph)
            .unwrap()
            .sparse_attention_only
    );
}

struct FakeBuffer(usize);
impl Buffer for FakeBuffer {
    fn len_bytes(&self) -> usize {
        self.0
    }
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[test]
fn sparse_boundary_retires_only_drained_dense_attention_buffers() {
    let mut pool = ScratchPool::default();
    let requests = [
        ("flash_po", 48 << 20),
        ("flash_pm", 196608),
        ("flash_pl", 196608),
        ("kvdeq_k", 2 << 20),
        ("kvdeq_v", 2 << 20),
        ("moe_gu", 13 << 20),
        ("qsa_scores", 8 << 20),
    ];
    pool.acquire_batch(&requests, |sizes| {
        Ok(sizes
            .iter()
            .map(|&n| Box::new(FakeBuffer(n)) as Box<dyn Buffer>)
            .collect())
    })
    .unwrap();
    pool.finish_execute();
    pool.begin_execute();
    pool.retire_dense_attention();
    assert_eq!(pool.buffers.len(), 2);
    for &(tag, bytes) in &requests[5..] {
        assert_eq!(pool.buffers[&(tag, bytes)].len_bytes(), bytes);
    }
    let ptr = pool.buffers[&requests[5]].as_ref() as *const dyn Buffer;
    for _ in 0..64 {
        pool.begin_execute();
        pool.retire_dense_attention();
        pool.acquire_batch(&requests[5..], |_| {
            panic!("steady sparse prefill must reuse its buffers")
        })
        .unwrap();
        assert!(std::ptr::eq(ptr, pool.buffers[&requests[5]].as_ref()));
        pool.finish_execute();
    }
    // A fresh short-context request can acquire the dense workspace again.
    let (_, missing) = pool.plan_batch(&requests).unwrap();
    assert_eq!(missing, requests[..5]);
}
