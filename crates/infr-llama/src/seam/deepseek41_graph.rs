//! V4.1 attention math emitted into the ordinary model Graph. No execution loop, pager,
//! device allocator or sampling policy belongs here.
use super::weights::{Dsv41LayerW, Dsv4W};
use crate::Config;
use infr_core::{
    graph::{Dsv4CacheFormat, Graph, Op},
    DType, TensorDesc, TensorId,
};

#[derive(Default)]
pub(super) struct Scratch {
    cursor: usize,
    tensors: std::collections::HashMap<(usize, Vec<usize>, DType), TensorId>,
}
impl Scratch {
    fn tensor(&mut self, g: &mut Graph, shape: Vec<usize>, dtype: DType) -> TensorId {
        let slot = self.cursor;
        self.cursor += 1;
        *self
            .tensors
            .entry((slot, shape.clone(), dtype))
            .or_insert_with(|| g.internal(TensorDesc::new(shape, dtype)))
    }
}
fn f32_scratch(g: &mut Graph, scratch: &mut Scratch, rows: usize, dim: usize) -> TensorId {
    scratch.tensor(g, vec![rows.max(1), dim], DType::F32)
}

#[allow(clippy::too_many_arguments)]
fn linear(
    g: &mut Graph,
    scratch: &mut Scratch,
    x: TensorId,
    weight: TensorId,
    rows: usize,
    input: usize,
    output: usize,
) -> TensorId {
    let dst = f32_scratch(g, scratch, rows, output);
    g.push(Op::Linear {
        x,
        weight,
        dst,
        m: rows as u32,
        in_f: input as u32,
        out_f: output as u32,
        w_off: 0,
    });
    dst
}

#[allow(clippy::too_many_arguments)]
fn rope_tail(
    g: &mut Graph,
    scratch: &mut Scratch,
    x: TensorId,
    positions: TensorId,
    rows: usize,
    heads: usize,
    dim: usize,
    rd: usize,
    theta: f32,
    factors: Option<TensorId>,
    backward: bool,
) {
    let pack = f32_scratch(g, scratch, rows, heads * rd);
    g.push(Op::CopyStrided {
        src: x,
        src_off: (dim - rd) as u32,
        src_stride: dim as u32,
        dst: pack,
        dst_off: 0,
        dst_stride: rd as u32,
        rows: (rows * heads) as u32,
        n: rd as u32,
    });
    g.push(Op::Rope {
        x: pack,
        positions,
        dst: pack,
        rows: rows as u32,
        n_head: heads as u32,
        head_dim: rd as u32,
        rope_dim: rd as u32,
        theta,
        freq_factors: factors,
        x_stride: 0,
        neox: false,
        backward,
    });
    g.push(Op::CopyStrided {
        src: pack,
        src_off: 0,
        src_stride: rd as u32,
        dst: x,
        dst_off: (dim - rd) as u32,
        dst_stride: dim as u32,
        rows: (rows * heads) as u32,
        n: rd as u32,
    });
}

#[allow(clippy::too_many_arguments)]
pub(super) fn attention(
    g: &mut Graph,
    c: &Config,
    layer: usize,
    w: &Dsv4W,
    extra: &Dsv41LayerW,
    x: TensorId,
    dst: TensorId,
    positions: TensorId,
    raw_cache: &[TensorId],
    sources: &[TensorId],
    pool_zeros: TensorId,
    factors: Option<TensorId>,
    rows: usize,
    start: usize,
    max_ctx: usize,
    selections: &mut [Option<TensorId>],
    candidate_mask: &mut Option<TensorId>,
    scratch: &mut Scratch,
) {
    scratch.cursor = 0;
    let layout = c.deepseek41.as_ref().expect("V4.1 attention layout");
    let role = &layout.layers[layer];
    let geometry = super::dsv4_layer_layout(c, layer, max_ctx);
    let (dim, heads, rd) = (c.head_dim, c.n_head, c.rope_dim);
    let theta = if role.ratio == 0 {
        c.rope_theta
    } else {
        c.compress_rope_theta
    };
    let ff = if role.ratio == 0 { None } else { factors };
    let qr = linear(g, scratch, x, w.wq_a, rows, c.n_embd, c.q_lora_rank);
    g.push(Op::RmsNorm {
        x: qr,
        weight: w.q_a_norm,
        dst: qr,
        rows: rows as u32,
        dim: c.q_lora_rank as u32,
        eps: c.rms_eps,
    });
    let q = linear(g, scratch, qr, w.wq_b, rows, c.q_lora_rank, heads * dim);
    // V4.1 has no post-projection per-head query norm.
    rope_tail(
        g, scratch, q, positions, rows, heads, dim, rd, theta, ff, false,
    );
    let kv = linear(g, scratch, x, w.wkv, rows, c.n_embd, dim);
    g.push(Op::RmsNorm {
        x: kv,
        weight: w.wkv_norm,
        dst: kv,
        rows: rows as u32,
        dim: dim as u32,
        eps: c.rms_eps,
    });
    rope_tail(
        g, scratch, kv, positions, rows, 1, dim, rd, theta, ff, false,
    );
    let chunk = scratch.tensor(g, vec![rows * 528 / 4], DType::U32);
    g.push(Op::Dsv4CacheWrite {
        src: kv,
        cache: chunk,
        rows: rows as u32,
        row: 0,
        cache_off: 0,
        format: Dsv4CacheFormat::Fp8Block32,
    });

    if let Some((projection, gate, norm)) = extra.compressor {
        let values = linear(g, scratch, x, projection, rows, c.n_embd, dim);
        // Capacity is position-independent. The GPU appender masks incomplete groups.
        let complete = rows.div_ceil(role.ratio);
        let latent = if let Some(gate) = gate {
            let scores = linear(g, scratch, x, gate, rows, c.n_embd, dim);
            let pooled = f32_scratch(g, scratch, complete, dim);
            g.push(Op::Dsv4Compress {
                rows: rows as u32,
                positions: Some(positions),
                values,
                scores,
                ape: pool_zeros,
                norm,
                freq_factors: ff,
                state: sources[layer],
                dst: pooled,
                state_values_off: geometry.state_values_off as u32,
                state_scores_off: geometry.state_scores_off as u32,
                pos: start as u32,
                ratio: role.ratio as u32,
                dim: dim as u32,
                rope_dim: 0,
                theta,
                eps: c.rms_eps,
                overlap: false,
            });
            pooled
        } else {
            g.push(Op::RmsNorm {
                x: values,
                weight: norm,
                dst: values,
                rows: rows as u32,
                dim: dim as u32,
                eps: c.rms_eps,
            });
            values
        };
        if complete > 0 {
            let group_positions = scratch.tensor(g, vec![complete], DType::I32);
            g.push(Op::PositionMap {
                positions,
                dst: group_positions,
                rows: complete as u32,
                divisor: role.ratio as u32,
                stride: role.ratio as u32,
                offset: 0,
            });
            if let Some((key_projection, key_norm)) = extra.index_key {
                let key = linear(
                    g,
                    scratch,
                    latent,
                    key_projection,
                    complete,
                    dim,
                    c.indexer_head_size,
                );
                g.push(Op::RmsNorm {
                    x: key,
                    weight: key_norm,
                    dst: key,
                    rows: complete as u32,
                    dim: c.indexer_head_size as u32,
                    eps: c.rms_eps,
                });
                rope_tail(
                    g,
                    scratch,
                    key,
                    group_positions,
                    complete,
                    1,
                    c.indexer_head_size,
                    rd,
                    theta,
                    ff,
                    false,
                );
                g.push(Op::PositionedCacheWrite {
                    src: key,
                    cache: sources[layer],
                    positions,
                    input_rows: rows as u32,
                    ratio: role.ratio as u32,
                    capacity: geometry.comp_rows as u32,
                    cache_off: geometry.lid_off as u32,
                    format: Dsv4CacheFormat::Mxfp4Block32,
                });
            }
            rope_tail(
                g,
                scratch,
                latent,
                group_positions,
                complete,
                1,
                dim,
                rd,
                theta,
                ff,
                false,
            );
            g.push(Op::PositionedCacheWrite {
                src: latent,
                cache: sources[layer],
                positions,
                input_rows: rows as u32,
                ratio: role.ratio as u32,
                capacity: geometry.comp_rows as u32,
                cache_off: geometry.comp_off as u32,
                format: Dsv4CacheFormat::Nvfp4Block16,
            });
        }
    }
    let selected = max_ctx.div_ceil(role.ratio.max(1));
    if role.ratio > 0 && selected > c.indexer_top_k {
        if let Some((weights_projection, query_projection)) = extra.index_query {
            let heads = c.indexer_n_head;
            let iq = linear(
                g,
                scratch,
                qr,
                query_projection,
                rows,
                c.q_lora_rank,
                heads * c.indexer_head_size,
            );
            rope_tail(
                g,
                scratch,
                iq,
                positions,
                rows,
                heads,
                c.indexer_head_size,
                rd,
                theta,
                ff,
                false,
            );
            let packed = scratch.tensor(g, vec![rows * heads * 68 / 4], DType::U32);
            g.push(Op::Dsv4CacheWrite {
                src: iq,
                cache: packed,
                rows: (rows * heads) as u32,
                row: 0,
                cache_off: 0,
                format: Dsv4CacheFormat::Mxfp4Block32,
            });
            let weights = linear(g, scratch, x, weights_projection, rows, c.n_embd, heads);
            let ids = g.internal(TensorDesc::new(vec![rows, c.indexer_top_k], DType::I32));
            let source = role.kv_source.expect("compressed KV source");
            let cache = super::dsv4_layer_layout(c, source, max_ctx);
            let candidate = layout.candidate.as_ref().map(|c| c.source);
            let block_size = layout.candidate.as_ref().map_or(8, |c| c.block_size);
            let candidate_topk = layout.candidate.as_ref().map_or(2048, |c| c.top_blocks);
            let publish = (candidate == Some(layer)).then(|| {
                g.internal(TensorDesc::new(
                    vec![rows, selected.div_ceil(block_size)],
                    DType::U32,
                ))
            });
            g.push(Op::IndexedCacheSelect {
                q: packed,
                k_cache: sources[source],
                weights,
                positions,
                candidates: if candidate.is_some_and(|s| s < layer) {
                    *candidate_mask
                } else {
                    None
                },
                candidate_dst: publish,
                dst: ids,
                rows: rows as u32,
                n_head: heads as u32,
                kv_len: selected as u32,
                cache_off: cache.lid_off as u32,
                ratio: role.ratio as u32,
                top_k: c.indexer_top_k as u32,
                candidate_block: block_size as u32,
                candidate_top_k: candidate_topk as u32,
                scale: 1.0 / ((heads * c.indexer_head_size) as f32).sqrt(),
            });
            selections[layer] = Some(ids);
            if let Some(mask) = publish {
                *candidate_mask = Some(mask);
            }
        }
    }
    let indices = if role.ratio > 0 && selected > c.indexer_top_k {
        Some(
            selections[role.index_source.expect("compressed index source")]
                .expect("source-local index selection"),
        )
    } else {
        None
    };
    let compressed = role
        .kv_source
        .map_or(sources[layer], |source| sources[source]);
    let comp_off = role.kv_source.map_or(0, |source| {
        super::dsv4_layer_layout(c, source, max_ctx).comp_off
    });
    let q16 = scratch.tensor(g, vec![rows, heads, dim], DType::F16);
    g.push(Op::Copy {
        src: q,
        src_off: 0,
        dst: q16,
        dst_off: 0,
        n: (rows * heads * dim) as u32,
    });
    let attention = f32_scratch(g, scratch, rows, heads * dim);
    g.push(Op::IndexedCacheAttention {
        q: q16,
        raw_cache: raw_cache[layer],
        raw_chunk: chunk,
        comp_cache: compressed,
        indices,
        sinks: w.sinks,
        positions,
        dst: attention,
        rows: rows as u32,
        n_head: heads as u32,
        head_dim: dim as u32,
        raw_window: geometry.raw_rows as u32,
        top_k: c.indexer_top_k as u32,
        ratio: role.ratio as u32,
        comp_off: comp_off as u32,
        scale: 1.0 / (dim as f32).sqrt(),
    });
    // Retain only the final window after all queries have read their old-prefix keys.
    g.push(Op::CacheRingCopy {
        src: chunk,
        cache: raw_cache[layer],
        positions,
        rows: rows as u32,
        row_bytes: 528,
        window: geometry.raw_rows as u32,
    });
    rope_tail(
        g, scratch, attention, positions, rows, heads, dim, rd, theta, ff, true,
    );
    let width = heads * dim / c.o_group_count;
    let out = f32_scratch(g, scratch, rows, c.o_group_count * c.o_lora_rank);
    for group in 0..c.o_group_count {
        let input = f32_scratch(g, scratch, rows, width);
        g.push(Op::CopyStrided {
            src: attention,
            src_off: (group * width) as u32,
            src_stride: (heads * dim) as u32,
            dst: input,
            dst_off: 0,
            dst_stride: width as u32,
            rows: rows as u32,
            n: width as u32,
        });
        let output = f32_scratch(g, scratch, rows, c.o_lora_rank);
        g.push(Op::Linear {
            x: input,
            weight: w.wo_a,
            dst: output,
            m: rows as u32,
            in_f: width as u32,
            out_f: c.o_lora_rank as u32,
            w_off: (group * c.o_lora_rank * width) as u32,
        });
        g.push(Op::CopyStrided {
            src: output,
            src_off: 0,
            src_stride: c.o_lora_rank as u32,
            dst: out,
            dst_off: (group * c.o_lora_rank) as u32,
            dst_stride: (c.o_group_count * c.o_lora_rank) as u32,
            rows: rows as u32,
            n: c.o_lora_rank as u32,
        });
    }
    g.push(Op::Linear {
        x: out,
        weight: w.wo_b,
        dst,
        m: rows as u32,
        in_f: (c.o_group_count * c.o_lora_rank) as u32,
        out_f: c.n_embd as u32,
        w_off: 0,
    });
}
