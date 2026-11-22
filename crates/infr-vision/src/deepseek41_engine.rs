//! Model-specific graph construction; residency, upload, execution and cleanup stay in engine.rs.
use super::*;
use infr_core::graph::Activation;

pub(super) struct Block {
    norm1: usize,
    norm2: usize,
    q: usize,
    k: usize,
    v: usize,
    qb: usize,
    kb: usize,
    vb: usize,
    out: usize,
    outb: usize,
    gate: usize,
    up: usize,
    down: usize,
}

pub(super) struct Layout {
    patch: usize,
    patchb: usize,
    blocks: Vec<Block>,
    norm: usize,
    align1: usize,
    align1b: usize,
    align2: usize,
    align2b: usize,
    zero: usize,
    pub boundaries: [Vec<f32>; 3],
}

pub(super) fn catalog(gguf: &Gguf, cfg: &ClipConfig) -> Result<(Vec<WeightSpec>, Layout, u64)> {
    let (d, ff, out, r) = (
        cfg.embedding_length,
        cfg.feed_forward_length,
        cfg.projection_dim,
        cfg.spatial_merge_size,
    );
    let find = |name: &str, shape: &[usize]| -> Result<&TensorInfo> {
        let t = gguf
            .tensors()
            .iter()
            .find(|t| t.name == name)
            .with_context(|| format!("missing {name}"))?;
        if t.shape != shape {
            bail!("{name}: {:?}, expected {shape:?}", t.shape);
        }
        Ok(t)
    };
    let mut specs = Vec::new();
    let patch = push_spec(
        &mut specs,
        matrix_slice_spec(
            find(
                "v.patch_embd.weight",
                &[cfg.patch_size, cfg.patch_size, 3, d],
            )?,
            0,
            d,
        ),
    )?;
    let patchb = push_spec(
        &mut specs,
        f32_vector_spec(find("v.patch_embd.bias", &[d])?, 0, d),
    )?;
    let mut blocks = Vec::with_capacity(cfg.block_count);
    for layer in 0..cfg.block_count {
        let name = |s: &str| format!("v.blk.{layer}.{s}");
        let qkv = find(&name("attn_qkv.weight"), &[d, 3 * d])?;
        let qkvb = find(&name("attn_qkv.bias"), &[3 * d])?;
        blocks.push(Block {
            norm1: push_spec(
                &mut specs,
                f32_vector_spec(find(&name("ln1.weight"), &[d])?, 0, d),
            )?,
            norm2: push_spec(
                &mut specs,
                f32_vector_spec(find(&name("ln2.weight"), &[d])?, 0, d),
            )?,
            q: push_spec(&mut specs, matrix_slice_spec(qkv, 0, d))?,
            k: push_spec(&mut specs, matrix_slice_spec(qkv, d, 2 * d))?,
            v: push_spec(&mut specs, matrix_slice_spec(qkv, 2 * d, 3 * d))?,
            qb: push_spec(&mut specs, f32_vector_spec(qkvb, 0, d))?,
            kb: push_spec(&mut specs, f32_vector_spec(qkvb, d, d))?,
            vb: push_spec(&mut specs, f32_vector_spec(qkvb, 2 * d, d))?,
            out: push_spec(
                &mut specs,
                matrix_slice_spec(find(&name("attn_out.weight"), &[d, d])?, 0, d),
            )?,
            outb: push_spec(
                &mut specs,
                f32_vector_spec(find(&name("attn_out.bias"), &[d])?, 0, d),
            )?,
            gate: push_spec(
                &mut specs,
                matrix_slice_spec(find(&name("ffn_gate.weight"), &[d, ff])?, 0, ff),
            )?,
            up: push_spec(
                &mut specs,
                matrix_slice_spec(find(&name("ffn_up.weight"), &[d, ff])?, 0, ff),
            )?,
            down: push_spec(
                &mut specs,
                matrix_slice_spec(find(&name("ffn_down.weight"), &[ff, d])?, 0, d),
            )?,
        });
    }
    let norm = push_spec(
        &mut specs,
        f32_vector_spec(find("v.post_ln.weight", &[d])?, 0, d),
    )?;
    let align = find("mm.1.weight", &[d * r * r, out])?;
    let mut align_spec = matrix_slice_spec(align, 0, out)?;
    let element_bytes = match align.dtype {
        DType::F32 => 4,
        DType::F16 | DType::Bf16 => 2,
        _ => bail!("unfold column permutation requires a floating-point aligner"),
    };
    align_spec.payload = WeightPayload::UnfoldColumns {
        channels: d,
        merge: r,
        elements: d * r * r * out,
        element_bytes,
    };
    let align1 = push_spec(&mut specs, Ok(align_spec))?;
    let align1b = push_spec(
        &mut specs,
        f32_vector_spec(find("mm.1.bias", &[out])?, 0, out),
    )?;
    let align2 = push_spec(
        &mut specs,
        matrix_slice_spec(find("mm.2.weight", &[out, out])?, 0, out),
    )?;
    let align2b = push_spec(
        &mut specs,
        f32_vector_spec(find("mm.2.bias", &[out])?, 0, out),
    )?;
    let zero = push_spec(
        &mut specs,
        Ok(WeightSpec {
            label: "unfold zero row".into(),
            source: String::new(),
            desc: TensorDesc::new(vec![d], DType::F32),
            payload: WeightPayload::Zeros { elements: d },
        }),
    )?;
    let mut boundaries: [Vec<f32>; 3] = Default::default();
    for (dest, name) in boundaries.iter_mut().zip([
        "v.token_embd.img_start",
        "v.image_newline",
        "v.token_embd.img_end",
    ]) {
        let info = find(name, &[out])?;
        *dest = infr_gguf::dequant::dequant_block(
            info.dtype,
            gguf.tensor_bytes(name)
                .map_err(|e| anyhow!(e.to_string()))?,
        )?;
    }
    let bytes = specs.iter().map(|s| s.nbytes() as u64).sum();
    Ok((
        specs,
        Layout {
            patch,
            patchb,
            blocks,
            norm,
            align1,
            align1b,
            align2,
            align2b,
            zero,
            boundaries,
        },
        bytes,
    ))
}

/// F.unfold is channel-major within each neighborhood. Gather whole patch rows efficiently and
/// permute the aligner columns once, byte-for-byte, rather than transposing every image on CPU.
pub(super) fn reorder_unfold_columns(
    source: &[u8],
    channels: usize,
    merge: usize,
    elements: usize,
    element_bytes: usize,
) -> Result<Vec<u8>> {
    let area = merge.checked_mul(merge).context("unfold area overflow")?;
    let width = channels
        .checked_mul(area)
        .context("unfold width overflow")?;
    if width == 0
        || element_bytes == 0
        || !elements.is_multiple_of(width)
        || source.len()
            != elements
                .checked_mul(element_bytes)
                .context("unfold byte size overflow")?
    {
        bail!("invalid unfold matrix layout");
    }
    let mut output = vec![0u8; source.len()];
    for row in 0..elements / width {
        for neighbor in 0..area {
            for channel in 0..channels {
                let from = (row * width + channel * area + neighbor) * element_bytes;
                let to = (row * width + neighbor * channels + channel) * element_bytes;
                output[to..to + element_bytes].copy_from_slice(&source[from..from + element_bytes]);
            }
        }
    }
    Ok(output)
}

pub(super) fn build_plan(
    engine: &NativeVisionEngine,
    layout: &Layout,
    n: usize,
    tokens: usize,
) -> Result<VitPlan> {
    let cfg = &engine.cfg;
    let (d, ff, out, area, pin) = (
        cfg.embedding_length,
        cfg.feed_forward_length,
        cfg.projection_dim,
        cfg.spatial_merge_size.pow(2),
        3 * cfg.patch_size.pow(2),
    );
    let mut graph = Graph::new();
    let f32d = |r, c| TensorDesc::new(vec![r, c], DType::F32);
    let patches = graph.input(f32d(n, pin));
    let pos = graph.input(TensorDesc::new(vec![tokens * area], DType::I32));
    let pos_hw = graph.input(TensorDesc::new(vec![n, 2], DType::I32));
    let output = graph.output(f32d(tokens, out));
    let weight_ids: Vec<_> = engine
        .specs
        .iter()
        .map(|s| {
            let id = graph.weight(s.desc.clone());
            graph.label(id, s.label.clone())
        })
        .collect();
    let wid = |i: usize| weight_ids[i];
    let state = [graph.internal(f32d(n, d)), graph.internal(f32d(n, d))];
    let normed = graph.internal(f32d(n, d));
    let q = graph.internal(f32d(n, d));
    let k = graph.internal(f32d(n, d));
    let v = graph.internal(f32d(n, d));
    let qr = graph.internal(f32d(n, d));
    let kr = graph.internal(f32d(n, d));
    let q16 = graph.internal(TensorDesc::new(vec![n, d], DType::F16));
    let k16 = graph.internal(TensorDesc::new(vec![n, d], DType::F16));
    let v16 = graph.internal(TensorDesc::new(vec![n, d], DType::F16));
    let attn = graph.internal(f32d(n, d));
    let projected = graph.internal(f32d(n, d));
    let gate = graph.internal(f32d(n, ff));
    let up = graph.internal(f32d(n, ff));
    let act = graph.internal(f32d(n, ff));
    let down = graph.internal(f32d(n, d));
    macro_rules! linear {
        ($x:expr,$w:expr,$dst:expr,$rows:expr,$input:expr,$output:expr) => {
            graph.push(Op::Linear {
                x: $x,
                weight: wid($w),
                dst: $dst,
                m: $rows as u32,
                in_f: $input as u32,
                out_f: $output as u32,
                w_off: 0,
            });
        };
    }
    macro_rules! bias {
        ($x:expr,$w:expr,$rows:expr,$width:expr) => {
            graph.push(Op::AddBias {
                x: $x,
                bias: wid($w),
                dst: $x,
                rows: $rows as u32,
                n: $width as u32,
            });
        };
    }
    macro_rules! norm {
        ($x:expr,$w:expr,$dst:expr) => {
            graph.push(Op::RmsNorm {
                x: $x,
                weight: wid($w),
                dst: $dst,
                rows: n as u32,
                dim: d as u32,
                eps: cfg.layer_norm_epsilon,
            });
        };
    }
    linear!(patches, layout.patch, state[0], n, pin, d);
    bias!(state[0], layout.patchb, n, d);
    let mut current = 0;
    for block in &layout.blocks {
        let (input, next) = (state[current], state[1 - current]);
        norm!(input, block.norm1, normed);
        let projections = [
            (q, block.q, block.qb),
            (k, block.k, block.kb),
            (v, block.v, block.vb),
        ];
        for (dst, w, _) in projections {
            linear!(normed, w, dst, n, d, d);
        }
        for (dst, _, b) in projections {
            bias!(dst, b, n, d);
        }
        graph.push(Op::Rope2D {
            q,
            k,
            pos_hw,
            dst_q: qr,
            dst_k: kr,
            n_head: cfg.head_count as u32,
            head_dim: cfg.head_dim as u32,
            theta: VIT_THETA,
            sections: [cfg.head_dim as u32 / 4, cfg.head_dim as u32 / 4, 0, 0],
        });
        for (src, dst) in [(qr, q16), (kr, k16), (v, v16)] {
            graph.push(Op::Copy {
                src,
                src_off: 0,
                dst,
                dst_off: 0,
                n: (n * d) as u32,
            });
        }
        graph.push(Op::Attention {
            q: q16,
            k_cache: k16,
            v_cache: v16,
            dst: attn,
            rows: n as u32,
            kv_len: n as u32,
            n_head: cfg.head_count as u32,
            n_kv: cfg.head_count as u32,
            head_dim: cfg.head_dim as u32,
            scale: 1. / (cfg.head_dim as f32).sqrt(),
            mask: AttnMask::Canvas { lo: 0 },
            pos: 0,
            sinks: None,
        });
        linear!(attn, block.out, projected, n, d, d);
        bias!(projected, block.outb, n, d);
        graph.push(Op::Add {
            a: input,
            b: projected,
            dst: next,
            n: (n * d) as u32,
        });
        norm!(next, block.norm2, normed);
        linear!(normed, block.gate, gate, n, d, ff);
        linear!(normed, block.up, up, n, d, ff);
        graph.push(Op::GatedAct {
            gate,
            up,
            dst: act,
            rows: n as u32,
            nff: ff as u32,
            act: Activation::Silu,
            up_off: 0,
            up_stride: 0,
            gate_stride: 0,
            gate_block_width: 0,
            swiglu_clamp: None,
        });
        linear!(act, block.down, down, n, ff, d);
        graph.push(Op::Add {
            a: next,
            b: down,
            dst: next,
            n: (n * d) as u32,
        });
        current = 1 - current;
    }
    let normalized = graph.internal(f32d(n + 1, d));
    norm!(state[current], layout.norm, normalized);
    graph.push(Op::Copy {
        src: wid(layout.zero),
        src_off: 0,
        dst: normalized,
        dst_off: (n * d) as u32,
        n: d as u32,
    });
    let gathered = graph.internal(f32d(tokens * area, d));
    graph.push(Op::EmbedGather {
        ids: pos,
        table: normalized,
        dst: gathered,
        rows: (tokens * area) as u32,
        ne: d as u32,
        scale: 1.,
    });
    let hidden = graph.internal(f32d(tokens, out));
    let activated = graph.internal(f32d(tokens, out));
    linear!(gathered, layout.align1, hidden, tokens, d * area, out);
    bias!(hidden, layout.align1b, tokens, out);
    graph.push(Op::Gelu {
        x: hidden,
        dst: activated,
        rows: tokens as u32,
        cols: out as u32,
        approximate: false,
    });
    linear!(activated, layout.align2, output, tokens, out, out);
    bias!(output, layout.align2b, tokens, out);
    let plan = engine
        .backend
        .compile(&graph)
        .map_err(|e| anyhow!("compile DeepSeek41V graph: {e}"))?;
    Ok(VitPlan {
        plan,
        patches,
        pos,
        pos_hw,
        output,
        weight_ids,
        patches_buf: engine.alloc(n * pin * 4, BufferUsage::Staging)?,
        pos_buf: engine.alloc(tokens * area * 4, BufferUsage::Staging)?,
        pos_hw_buf: engine.alloc(n * 2 * 4, BufferUsage::Staging)?,
        out_buf: engine.alloc(tokens * out * 4, BufferUsage::Readback)?,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn unfold_columns_preserve_channel_major_dot_and_payload_bits() {
        let original: Vec<u32> = (0..2 * 3 * 9).map(|i| 0x3f000000 + i).collect();
        let reordered =
            reorder_unfold_columns(bytemuck::cast_slice(&original), 3, 3, original.len(), 4)
                .unwrap();
        let words: &[u32] = bytemuck::cast_slice(&reordered);
        for row in 0..2 {
            for patch in 0..9 {
                for channel in 0..3 {
                    assert_eq!(
                        words[row * 27 + patch * 3 + channel],
                        original[row * 27 + channel * 9 + patch]
                    );
                }
            }
        }
        assert!(reorder_unfold_columns(&[0; 7], 3, 3, 27, 2).is_err());
    }

    #[test]
    #[ignore = "requires DEEPSEEK41_MMPROJ and an explicitly selected idle Vulkan GPU"]
    fn real_deepseek41_tower_matches_cpu_with_unfold_padding() {
        let path = PathBuf::from(std::env::var_os("DEEPSEEK41_MMPROJ").expect("set mmproj path"));
        let mut cfg = infr_core::config::Config::default();
        cfg.device.dev = Some(std::env::var("MOE4ALL_TEST_DEVICE").expect("select GPU"));
        cfg.kernels.vulkan.pipeline_cache_disk = false;
        let be = VulkanBackend::new_with(Arc::new(cfg)).unwrap();
        let mut engine = NativeVisionEngine::load_vulkan_with_backend(&path, be).unwrap();
        // Deliberately small 2x2 patch grid: all 32 real blocks execute, and F.unfold pads
        // the third row/column only AFTER the final norm (never fake patches in attention).
        engine.cfg.image_min_pixels = 0;
        let image = image::DynamicImage::ImageRgb8(image::RgbImage::from_fn(28, 28, |x, y| {
            image::Rgb([
                ((x * 7 + y * 3) & 255) as u8,
                ((x * 5 + 41) & 255) as u8,
                ((y * 9 + 17) & 255) as u8,
            ])
        }));
        let prepared = crate::deepseek41::prepare(&image, &engine.cfg, Default::default()).unwrap();
        let expected = crate::reference::encode_deepseek41(&path, &prepared).unwrap();
        let gguf = Gguf::open(&path).unwrap();
        let weights = load_weight_buffers(&gguf, &engine.specs, &engine.backend).unwrap();
        let mut plan = engine
            .build_plan(prepared.n_patches(), prepared.grid_nx * prepared.grid_ny)
            .unwrap();
        let got = engine.execute_plan(&mut plan, &prepared, &weights).unwrap();
        assert_eq!(got.len(), expected.len());
        let mut dot = 0f64;
        let mut aa = 0f64;
        let mut bb = 0f64;
        let mut max = 0f32;
        for (&a, &b) in got.iter().zip(&expected) {
            assert!(a.is_finite() && b.is_finite());
            dot += a as f64 * b as f64;
            aa += a as f64 * a as f64;
            bb += b as f64 * b as f64;
            max = max.max((a - b).abs());
        }
        let cosine = dot / (aa * bb).sqrt();
        println!("DeepSeek41V 32 real blocks + padded unfold: max_abs={max} cosine={cosine}");
        assert!(cosine > 0.9999 && max < 0.15);
        let embedding = VisionEmbedding {
            values: Arc::new(got),
            grid_nx: prepared.grid_nx,
            grid_ny: prepared.grid_ny,
            fingerprint: [0; 32],
        };
        let span = engine.image_token_span(&embedding).unwrap().unwrap();
        assert_eq!(
            span.types,
            crate::deepseek41::token_types(prepared.grid_ny, prepared.grid_nx).unwrap()
        );
        assert_eq!(
            span.values.len(),
            span.types.len() * engine.cfg.projection_dim
        );
    }
}
