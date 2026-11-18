use super::*;
use infr_core::TensorDesc;

fn fixture() -> Graph {
    let mut graph = Graph::new();
    let x = graph.input(TensorDesc::new(vec![64], DType::F32));
    let positions = graph.input(TensorDesc::new(vec![1], DType::I32));
    let weight = graph.weight(TensorDesc::new(vec![64], DType::F32));
    let q = graph.internal(TensorDesc::new(vec![64], DType::F16));
    let cache = graph.input(TensorDesc::new(vec![1024, 64], DType::F16));
    let dst = graph.output(TensorDesc::new(vec![64], DType::F32));
    graph.push(Op::QkNormRope {
        x,
        weight,
        positions,
        dst: q,
        rows: 1,
        n_head: 1,
        head_dim: 64,
        rope_dim: 64,
        theta: 10000.,
        eps: 1e-6,
        freq_factors: None,
        x_stride: 0,
    });
    graph.push(Op::WriteKv {
        src: q,
        cache,
        rows: 1,
        row_stride: 64,
        pos: 900,
    });
    graph.push(Op::Attention {
        q,
        k_cache: cache,
        v_cache: cache,
        dst,
        rows: 1,
        kv_len: 901,
        n_head: 1,
        n_kv: 1,
        head_dim: 64,
        scale: 0.,
        mask: AttnMask::Causal,
        pos: 900,
        sinks: None,
    });
    graph
}

#[test]
fn scalar_contract_is_not_model_or_offset_specific() {
    for offset in [0, 816, -16] {
        let mut graph = fixture();
        graph.decode_kv_position_offset = offset;
        let contract = contract(&graph).unwrap();
        assert_eq!(contract.physical, 900);
        let Op::QkNormRope { positions, .. } = graph.ops[0] else {
            unreachable!()
        };
        assert_eq!(contract.positions, positions);
        graph.push(Op::Rope {
            x: TensorId(0),
            positions,
            dst: TensorId(3),
            rows: 1,
            n_head: 1,
            head_dim: 64,
            rope_dim: 64,
            theta: 10000.,
            freq_factors: None,
            x_stride: 0,
            neox: false,
            backward: false,
        });
        assert!(super::contract(&graph).is_some());
    }
}

#[test]
fn spatial_rope_is_rejected_even_when_mixed_with_scalar_rope() {
    let mut graph = fixture();
    let hw = graph.input(TensorDesc::new(vec![1, 2], DType::I32));
    let tensor = TensorId(0);
    graph.push(Op::Rope2D {
        q: tensor,
        k: tensor,
        pos_hw: hw,
        dst_q: tensor,
        dst_k: tensor,
        n_head: 1,
        head_dim: 64,
        theta: 10000.,
        sections: [16, 16, 0, 0],
    });
    assert!(contract(&graph).is_none());
}

#[test]
fn multi_axis_rope_is_rejected_even_when_mixed_with_scalar_rope() {
    let mut graph = fixture();
    let positions4 = graph.input(TensorDesc::new(vec![1, 4], DType::I32));
    graph.push(Op::QkNormMrope {
        x: TensorId(0),
        weight: TensorId(2),
        positions4,
        dst: TensorId(3),
        rows: 1,
        n_head: 1,
        head_dim: 64,
        rope_dim: 64,
        theta: 10000.,
        eps: 1e-6,
        sections: [11, 11, 10, 0],
        x_stride: 0,
    });
    assert!(contract(&graph).is_none());
}

#[test]
fn scalar_replay_cannot_merge_distinct_coordinate_inputs() {
    let mut graph = fixture();
    let mut second = graph.ops[0].clone();
    let other = graph.input(TensorDesc::new(vec![1], DType::I32));
    let Op::QkNormRope { positions, .. } = &mut second else {
        unreachable!()
    };
    *positions = other;
    graph.push(second);
    assert!(contract(&graph).is_none());
}

#[test]
fn multirow_or_nonscalar_or_computed_positions_cannot_replay() {
    for (shape, dtype, internal) in [
        (vec![4], DType::I32, false),
        (vec![1], DType::F32, false),
        (vec![1], DType::I32, true),
    ] {
        let mut graph = fixture();
        let desc = TensorDesc::new(shape, dtype);
        let other = if internal {
            graph.internal(desc)
        } else {
            graph.input(desc)
        };
        let Op::QkNormRope { positions, .. } = &mut graph.ops[0] else {
            unreachable!()
        };
        *positions = other;
        assert!(contract(&graph).is_none());
    }
    let mut graph = fixture();
    let Op::QkNormRope { rows, .. } = &mut graph.ops[0] else {
        unreachable!()
    };
    *rows = 2;
    assert!(contract(&graph).is_none());
    let mut graph = fixture();
    graph.independent_rows = true;
    assert!(contract(&graph).is_none());
}

#[test]
fn all_cache_writes_and_attention_must_share_the_physical_frontier() {
    for target in 0..5 {
        let mut graph = fixture();
        match target {
            0 => {
                if let Op::WriteKv { pos, .. } = &mut graph.ops[1] {
                    *pos += 1
                }
            }
            1 => {
                if let Op::Attention { pos, .. } = &mut graph.ops[2] {
                    *pos += 1
                }
            }
            2 => {
                if let Op::Attention { kv_len, .. } = &mut graph.ops[2] {
                    *kv_len += 1
                }
            }
            3 => {
                if let Op::WriteKv { rows, .. } = &mut graph.ops[1] {
                    *rows = 2
                }
            }
            _ => {
                if let Op::Attention { mask, .. } = &mut graph.ops[2] {
                    *mask = AttnMask::Canvas { lo: 0 }
                }
            }
        }
        assert!(contract(&graph).is_none(), "case {target}");
    }
}
