//! Immutable preparation policy. Kernel parameters may be reused only while native shapes and
//! addresses stay unchanged; a token position is data, not a cached view pointer.
use infr_core::{AttnMask, DType, Graph, Op, TensorId, TensorKind};
use std::sync::atomic::{AtomicU64, Ordering};

static UIDS: AtomicU64 = AtomicU64::new(1);
pub(super) fn next_uid() -> infr_core::Result<u64> {
    UIDS.fetch_update(Ordering::Relaxed, Ordering::Relaxed, |id| id.checked_add(1))
        .map_err(|_| infr_core::error::backend("native graph UID space exhausted"))
}

pub(super) const PINNED_COMMIT: &str = "8af68d486";
// Pinned HTP kernels use 128-byte HVX vectors and f32 softmax accumulators. Keep the additional
// masked scan bounded to one vector instead of padding short Decode to an entire KV segment.
pub(super) const KV_BUCKET_ROWS: usize = 128 / std::mem::size_of::<f32>();

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct KvShape {
    pub id: TensorId,
    pub width: u32,
    pub capacity: usize,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) enum Policy {
    Disabled,
    Static,
    Positioned {
        caches: Vec<KvShape>,
        capacity: usize,
    },
}

impl Policy {
    pub fn from_graph(graph: &Graph, enabled: bool, commit: &str) -> Self {
        if !enabled
            || !commit.starts_with(PINNED_COMMIT)
            || graph.mtp_verify
            || graph.independent_rows
        {
            return Self::Disabled;
        }
        let Some(position) = graph.retarget_single_decode else {
            // Only the serial-plan protocol certifies immutable native geometry across calls.
            // Batched Prefill plans retain their original parameter solving.
            return Self::Disabled;
        };
        if graph.decode_kv_position_offset != 0 {
            return Self::Disabled;
        }
        let mut caches: Vec<KvShape> = Vec::new();
        for op in &graph.ops {
            if let Op::WriteKv {
                src,
                cache,
                rows,
                row_stride,
                pos,
            } = *op
            {
                if rows != 1
                    || pos != position
                    || row_stride == 0
                    || !matches!(graph.desc(src).dtype, DType::F32 | DType::F16)
                    || graph.desc(cache).dtype != DType::F16
                    || graph.kind(cache) != TensorKind::Input
                    || !graph
                        .desc(cache)
                        .numel()
                        .is_multiple_of(row_stride as usize)
                {
                    return Self::Disabled;
                }
                let shape = KvShape {
                    id: cache,
                    width: row_stride,
                    capacity: graph.desc(cache).numel() / row_stride as usize,
                };
                if shape.capacity > i32::MAX as usize || position as usize >= shape.capacity {
                    return Self::Disabled;
                }
                if let Some(previous) = caches.iter().find(|entry| entry.id == cache) {
                    if *previous != shape {
                        return Self::Disabled;
                    }
                } else {
                    caches.push(shape);
                }
            }
        }
        let mut observed = vec![false; caches.len()];
        for op in &graph.ops {
            if let Op::Attention {
                k_cache,
                v_cache,
                rows,
                kv_len,
                n_kv,
                head_dim,
                mask,
                pos,
                ..
            } = *op
            {
                let Some(width) = n_kv.checked_mul(head_dim) else {
                    return Self::Disabled;
                };
                if rows != 1
                    || pos != position
                    || kv_len.checked_sub(1) != Some(position)
                    || matches!(mask, AttnMask::Canvas { .. } | AttnMask::SlidingWindow(0))
                    || [k_cache, v_cache].iter().any(|id| {
                        !caches
                            .iter()
                            .any(|entry| entry.id == *id && entry.width == width)
                    })
                {
                    return Self::Disabled;
                }
                for (seen, cache) in observed.iter_mut().zip(&caches) {
                    *seen |= cache.id == k_cache || cache.id == v_cache;
                }
            }
        }
        if observed.iter().any(|seen| !seen) {
            return Self::Disabled;
        }
        // The padded tail is invalid Decode state, not general-purpose tensor storage.
        // Do not erase it if another operation can observe it or write an unrelated layout.
        for cache in &caches {
            for op in &graph.ops {
                let (read, write) = op.io();
                if !read.contains(&cache.id) && !write.contains(&cache.id) {
                    continue;
                }
                let valid = match *op {
                    Op::WriteKv {
                        src, cache: dst, ..
                    } => dst == cache.id && src != cache.id,
                    Op::Attention {
                        q,
                        k_cache,
                        v_cache,
                        dst,
                        sinks,
                        ..
                    } => {
                        (k_cache == cache.id || v_cache == cache.id)
                            && q != cache.id
                            && dst != cache.id
                            && sinks != Some(cache.id)
                    }
                    _ => false,
                };
                if !valid {
                    return Self::Disabled;
                }
            }
        }
        if caches.is_empty() {
            Self::Static
        } else {
            let capacity = caches.iter().map(|entry| entry.capacity).min().unwrap();
            Self::Positioned { caches, capacity }
        }
    }

    pub fn bucket(&self, position: u32) -> Option<usize> {
        let Self::Positioned { capacity, .. } = self else {
            return None;
        };
        let end = (position as usize).checked_add(1)?;
        (end <= *capacity).then(|| end.next_multiple_of(KV_BUCKET_ROWS).min(*capacity))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use infr_core::TensorDesc;

    fn graph(capacity: usize, position: u32) -> Graph {
        let mut g = Graph::new();
        let f = |n, dtype| TensorDesc::new(vec![n], dtype);
        let src = g.input(f(64, DType::F32));
        let cache = g.input(f(capacity * 64, DType::F16));
        let q = g.input(f(128, DType::F32));
        let dst = g.output(f(128, DType::F32));
        g.push(Op::WriteKv {
            src,
            cache,
            rows: 1,
            row_stride: 64,
            pos: position,
        });
        g.push(Op::Attention {
            q,
            k_cache: cache,
            v_cache: cache,
            dst,
            rows: 1,
            kv_len: position + 1,
            n_head: 4,
            n_kv: 2,
            head_dim: 32,
            scale: 0.1767767,
            mask: AttnMask::Causal,
            pos: position,
            sinks: None,
        });
        g.retarget_single_decode = Some(position);
        g
    }

    #[test]
    fn shared_rope_f16_sources_qualify_but_uncertified_prefill_does_not() {
        let mut g = graph(64, 0);
        let src = match g.ops[0] {
            Op::WriteKv { src, .. } => src,
            _ => unreachable!(),
        };
        g.tensors[src.0 as usize].desc.dtype = DType::F16;
        assert!(matches!(
            Policy::from_graph(&g, true, PINNED_COMMIT),
            Policy::Positioned { .. }
        ));
        g.retarget_single_decode = None;
        assert_eq!(
            Policy::from_graph(&g, true, PINNED_COMMIT),
            Policy::Disabled
        );
    }

    #[test]
    fn bucket_is_bounded_and_changes_only_at_a_vector_boundary() {
        let policy = Policy::from_graph(&graph(1000, 0), true, PINNED_COMMIT);
        assert_eq!(policy.bucket(0), Some(32));
        assert_eq!(policy.bucket(31), Some(32));
        assert_eq!(policy.bucket(32), Some(64));
        assert_eq!(policy.bucket(999), Some(1000));
        assert_eq!(policy.bucket(1000), None);
        assert_eq!(policy.bucket(u32::MAX), None);
    }

    #[test]
    fn padding_never_changes_general_tensor_storage_semantics() {
        let mut g = graph(64, 0);
        let cache = match g.ops[0] {
            Op::WriteKv { cache, .. } => cache,
            _ => unreachable!(),
        };
        let output = g.output(TensorDesc::new(vec![64 * 64], DType::F16));
        g.push(Op::Copy {
            src: cache,
            dst: output,
            src_off: 0,
            dst_off: 0,
            n: 64 * 64,
        });
        assert_eq!(
            Policy::from_graph(&g, true, PINNED_COMMIT),
            Policy::Disabled
        );
        g.ops.truncate(1);
        assert_eq!(
            Policy::from_graph(&g, true, PINNED_COMMIT),
            Policy::Disabled
        );
        let mut g = graph(64, 0);
        if let Op::Attention { mask, .. } = &mut g.ops[1] {
            *mask = AttnMask::SlidingWindow(0);
        }
        assert_eq!(
            Policy::from_graph(&g, true, PINNED_COMMIT),
            Policy::Disabled
        );
    }

    #[test]
    fn unsupported_or_unproven_state_keeps_the_original_lowering() {
        let mut g = graph(64, 3);
        assert_eq!(Policy::from_graph(&g, true, "unknown"), Policy::Disabled);
        assert_eq!(
            Policy::from_graph(&g, false, PINNED_COMMIT),
            Policy::Disabled
        );
        g.mtp_verify = true;
        assert_eq!(
            Policy::from_graph(&g, true, PINNED_COMMIT),
            Policy::Disabled
        );
        g.mtp_verify = false;
        if let Op::Attention { mask, .. } = &mut g.ops[1] {
            *mask = AttnMask::Canvas { lo: 0 };
        }
        assert_eq!(
            Policy::from_graph(&g, true, PINNED_COMMIT),
            Policy::Disabled
        );
        g.ops.pop();
        if let Op::WriteKv { rows, .. } = &mut g.ops[0] {
            *rows = 2;
        }
        assert_eq!(
            Policy::from_graph(&g, true, PINNED_COMMIT),
            Policy::Disabled
        );
    }
}
