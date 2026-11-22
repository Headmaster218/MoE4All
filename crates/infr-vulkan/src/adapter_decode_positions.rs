//! Model-independent position contract for the scalar, single-token replay tape.
//! Spatial/multi-axis RoPE must stay on its explicit-position path until a producer lowers it
//! to an equivalent scalar RoPE. Do not infer that equivalence from a model name.

use infr_core::graph::{AttnMask, Graph, Op, TensorKind};
use infr_core::{DType, TensorId};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct PositionContract {
    pub positions: TensorId,
    pub physical: u32,
}

fn agree<T: Copy + PartialEq>(current: &mut Option<T>, next: T) -> Option<()> {
    if current.is_some_and(|value| value != next) {
        return None;
    }
    *current = Some(next);
    Some(())
}

fn scalar_root(graph: &Graph, id: TensorId) -> Option<TensorId> {
    if graph.desc(id).dtype != DType::I32 || graph.desc(id).numel() != 1 {
        return None;
    }
    if graph.kind(id) == TensorKind::Input {
        return Some(id);
    }
    if graph.decode_kv_position_offset != 0 {
        return None;
    }
    graph.ops.iter().find_map(|op| match op {
        Op::PositionMap {
            positions,
            dst,
            rows: 1,
            divisor,
            stride,
            offset: 0,
        } if *dst == id
            && *divisor > 0
            && divisor == stride
            && graph.kind(*positions) == TensorKind::Input
            && graph.desc(*positions).dtype == DType::I32
            && graph.desc(*positions).numel() == 1 =>
        {
            Some(*positions)
        }
        _ => None,
    })
}

/// Prove that every position-sensitive op can share one logical counter and one physical
/// counter. A failure disables replay at compile time; ordinary execution keeps all coordinates.
pub(super) fn contract(graph: &Graph) -> Option<PositionContract> {
    if graph.independent_rows {
        return None;
    }
    let mut positions = None;
    let mut physical = None;
    let mut has_attention = false;
    for op in &graph.ops {
        match op {
            Op::Rope2D { .. } | Op::QkNormMrope { .. } => return None,
            Op::Rope {
                positions: id,
                rows,
                ..
            }
            | Op::QkNormRope {
                positions: id,
                rows,
                ..
            } => {
                if *rows != 1 {
                    return None;
                }
                agree(&mut positions, scalar_root(graph, *id)?)?;
            }
            Op::IndexedCacheAttention {
                positions: id,
                rows: 1,
                ..
            } => {
                agree(&mut positions, scalar_root(graph, *id)?)?;
                agree(&mut physical, graph.retarget_single_decode?)?;
                has_attention = true;
            }
            Op::IndexedCacheAttention { .. } => return None,
            Op::Dsv4Compress {
                positions: Some(id),
                rows: 1,
                ..
            }
            | Op::PositionedCacheWrite {
                positions: id,
                input_rows: 1,
                ..
            }
            | Op::CacheRingCopy {
                positions: id,
                rows: 1,
                ..
            }
            | Op::PositionMap {
                positions: id,
                rows: 1,
                ..
            }
            | Op::IndexedCacheSelect {
                positions: id,
                rows: 1,
                ..
            } => {
                agree(&mut positions, scalar_root(graph, *id)?)?;
            }
            Op::WriteKv { rows, pos, .. } => {
                if *rows != 1 {
                    return None;
                }
                agree(&mut physical, *pos)?;
            }
            Op::Attention {
                rows,
                pos,
                kv_len,
                mask,
                ..
            } => {
                if *rows != 1
                    || pos.checked_add(1) != Some(*kv_len)
                    || matches!(mask, AttnMask::Canvas { .. })
                {
                    return None;
                }
                agree(&mut physical, *pos)?;
                has_attention = true;
            }
            _ => {}
        }
    }
    has_attention.then_some(PositionContract {
        positions: positions?,
        physical: physical?,
    })
}

#[cfg(test)]
#[path = "adapter_decode_positions_tests.rs"]
mod tests;
