//! DeepSeek41V processor and image-span semantics. Execution uses the shared vision engine.
use crate::{ClipConfig, ImagePreprocessOptions, PreparedImage, ProjectorKind};
use anyhow::{ensure, Context, Result};
use image::{imageops, DynamicImage, GenericImageView, Rgb, RgbImage};
use infr_core::WeightSource;
use infr_gguf::Gguf;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(i32)]
pub enum TokenType {
    Text = -1,
    Start = 0,
    Image = 1,
    Newline = 2,
    End = 3,
}

/// Language positions remain ordinary 1D positions. Types also mask Engram history and routing.
pub struct ImageTokenSpan {
    pub values: Vec<f32>,
    pub types: Vec<TokenType>,
}

pub fn token_count(height: usize, width: usize) -> Result<usize> {
    ensure!(height > 0 && width > 0, "empty image token grid");
    height
        .checked_mul(width.checked_add(1).context("image grid overflow")?)
        .and_then(|n| n.checked_add(2))
        .context("image span overflow")
}

pub fn token_types(height: usize, width: usize) -> Result<Vec<TokenType>> {
    let mut types = Vec::with_capacity(token_count(height, width)?);
    types.push(TokenType::Start);
    for _ in 0..height {
        types.extend(std::iter::repeat_n(TokenType::Image, width));
        types.push(TokenType::Newline);
    }
    types.push(TokenType::End);
    Ok(types)
}

pub(crate) fn config(gguf: &Gguf) -> Result<ClipConfig> {
    let md = gguf.metadata();
    ensure!(
        matches!(
            md.get("clip.use_silu"),
            Some(infr_core::MetaValue::Bool(true))
        ),
        "DeepSeek41V requires SwiGLU blocks"
    );
    let integer = |suffix: &str| -> Result<usize> {
        let key = format!("clip.vision.{suffix}");
        let value = usize::try_from(md.u64(&key).with_context(|| format!("missing {key}"))?)?;
        ensure!(value > 0, "{key} must be positive");
        Ok(value)
    };
    let d = integer("embedding_length")?;
    let heads = integer("attention.head_count")?;
    ensure!(
        d.is_multiple_of(heads) && (d / heads).is_multiple_of(4),
        "invalid DeepSeek41V heads"
    );
    let blocks = integer("block_count")?;
    let triplet = |key: &str| -> Result<[f32; 3]> {
        let a = md
            .get(key)
            .and_then(|v| v.as_arr())
            .with_context(|| format!("missing {key}"))?;
        ensure!(a.len() == 3, "invalid {key}");
        let mut out = [0.; 3];
        for (dst, src) in out.iter_mut().zip(a) {
            *dst = src.as_f64().with_context(|| format!("invalid {key}"))? as f32;
            ensure!(dst.is_finite(), "non-finite {key}");
        }
        Ok(out)
    };
    let std = triplet("clip.vision.image_std")?;
    ensure!(
        std.iter().all(|v| *v > 0.),
        "invalid image standard deviation"
    );
    Ok(ClipConfig {
        projector: ProjectorKind::DeepSeek41,
        image_min_pixels: usize::try_from(md.u64("clip.vision.image_min_pixels").unwrap_or(0))?,
        block_count: blocks,
        embedding_length: d,
        feed_forward_length: integer("feed_forward_length")?,
        head_count: heads,
        head_dim: d / heads,
        image_size: integer("image_size")?,
        patch_size: integer("patch_size")?,
        spatial_merge_size: integer("projector.scale_factor")?,
        projection_dim: integer("projection_dim")?,
        use_gelu: false,
        image_mean: triplet("clip.vision.image_mean")?,
        image_std: std,
        layer_norm_epsilon: md
            .get("clip.vision.attention.layer_norm_epsilon")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-6) as f32,
        is_deepstack_layers: vec![false; blocks],
        base_grid: 0,
    })
}

/// Match the published processor's patch alignment and explicit span budget, including newline
/// and boundary tokens. An unset budget does not silently impose a model/hardware token limit.
pub fn plan_grid(
    width: u32,
    height: u32,
    patch: usize,
    merge: usize,
    min_pixels: usize,
    max_tokens: Option<usize>,
) -> Result<(u32, u32)> {
    ensure!(
        width > 0 && height > 0 && patch > 0 && merge > 0,
        "invalid image geometry"
    );
    let (mut w, mut h) = (width as usize, height as usize);
    if (w as u64) * (h as u64) < min_pixels as u64 {
        let ratio = (min_pixels as f64 / (w as f64 * h as f64)).sqrt();
        w = (w as f64 * ratio) as usize;
        h = (h as f64 * ratio) as usize;
    }
    let (mut bw, mut bh) = (w.div_ceil(patch) * patch, h.div_ceil(patch) * patch);
    if let Some(budget) = max_tokens {
        ensure!(
            budget >= 4,
            "image token budget must be at least 4 (start, pixel, newline, end)"
        );
        if token_count((bh / patch).div_ceil(merge), (bw / patch).div_ceil(merge))? > budget {
            let aspect = h as f64 / w as f64;
            let fw = (((budget - 2) as f64 / aspect + 0.25).sqrt() - 0.5).max(0.);
            let fh = fw * aspect;
            let cell = patch
                .checked_mul(merge)
                .context("image alignment overflow")?;
            if fw < 1. {
                (bw, bh) = (cell, (budget - 2) / 2 * cell);
            } else if fh < 1. {
                (bw, bh) = ((budget - 3) * cell, cell);
            } else {
                let beta =
                    (fw.floor() * cell as f64 / w as f64).min(fh.floor() * cell as f64 / h as f64);
                bw = (w as f64 * beta / patch as f64).floor() as usize * patch;
                bh = (h as f64 * beta / patch as f64).floor() as usize * patch;
            }
            ensure!(
                token_count((bh / patch).div_ceil(merge), (bw / patch).div_ceil(merge))? <= budget,
                "image resize exceeded budget"
            );
            tracing::warn!(
                width,
                height,
                resized_width = bw,
                resized_height = bh,
                budget,
                "image resized to explicit token budget"
            );
        }
    }
    Ok((u32::try_from(bw)?, u32::try_from(bh)?))
}

pub(crate) fn prepare(
    image: &DynamicImage,
    cfg: &ClipConfig,
    options: ImagePreprocessOptions,
) -> Result<PreparedImage> {
    let (width, height) = image.dimensions();
    let (w, h) = plan_grid(
        width,
        height,
        cfg.patch_size,
        cfg.spatial_merge_size,
        cfg.image_min_pixels,
        options.max_tokens,
    )?;
    let (nx, ny, p, r) = (
        w as usize / cfg.patch_size,
        h as usize / cfg.patch_size,
        cfg.patch_size,
        cfg.spatial_merge_size,
    );
    let (gx, gy) = (nx.div_ceil(r), ny.div_ceil(r));
    let span = token_count(gy, gx)?;
    ensure!(
        options.context_tokens.is_none_or(|limit| span <= limit),
        "image requires {span} tokens, exceeding context; choose an explicit image token budget"
    );
    // ImageOps.pad: aspect-preserving bicubic resize, centered RGB=127 padding.
    let source_ratio = width as f64 / height as f64;
    let target_ratio = w as f64 / h as f64;
    let (rw, rh) = if source_ratio > target_ratio {
        (
            w,
            (height as f64 / width as f64 * w as f64)
                .round_ties_even()
                .max(1.) as u32,
        )
    } else if source_ratio < target_ratio {
        (
            (width as f64 / height as f64 * h as f64)
                .round_ties_even()
                .max(1.) as u32,
            h,
        )
    } else {
        (w, h)
    };
    let resized = crate::resample::rgb_bicubic(&image.to_rgb8(), rw.min(w), rh.min(h));
    let mut rgb = RgbImage::from_pixel(w, h, Rgb([127; 3]));
    imageops::replace(
        &mut rgb,
        &resized,
        ((w - resized.width()) as f64 * 0.5).round_ties_even() as i64,
        ((h - resized.height()) as f64 * 0.5).round_ties_even() as i64,
    );
    let patch_len = 3 * p * p;
    let mut patches = vec![0.; nx * ny * patch_len];
    let mut positions = Vec::with_capacity(nx * ny * 2);
    for py in 0..ny {
        for px in 0..nx {
            positions.extend([py as i32, px as i32]);
            for c in 0..3 {
                for dy in 0..p {
                    for dx in 0..p {
                        let v = (rgb.get_pixel((px * p + dx) as u32, (py * p + dy) as u32)[c]
                            as f32
                            / 255.
                            - cfg.image_mean[c])
                            / cfg.image_std[c];
                        // The reference processor materializes BF16 normalized pixels.
                        let bits = v.to_bits();
                        let rounded =
                            f32::from_bits((bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000);
                        patches[(py * nx + px) * patch_len + (c * p + dy) * p + dx] = rounded;
                    }
                }
            }
        }
    }
    let mut ids = Vec::with_capacity(gx * gy * r * r);
    let zero = i32::try_from(nx.checked_mul(ny).context("patch count overflow")?)?;
    for y in 0..gy {
        for x in 0..gx {
            for dy in 0..r {
                for dx in 0..r {
                    let (py, px) = (y * r + dy, x * r + dx);
                    ids.push(if py < ny && px < nx {
                        (py * nx + px) as i32
                    } else {
                        zero
                    });
                }
            }
        }
    }
    Ok(PreparedImage {
        patches,
        grid_nx: gx,
        grid_ny: gy,
        pos_embed: Vec::new(),
        patch_len,
        spatial: Some((positions, ids)),
    })
}

pub fn expand_span(
    grid: &[f32],
    height: usize,
    width: usize,
    boundaries: [&[f32]; 3],
) -> Result<ImageTokenSpan> {
    let dim = boundaries[0].len();
    ensure!(
        dim > 0 && boundaries.iter().all(|v| v.len() == dim),
        "invalid image boundaries"
    );
    ensure!(
        grid.len()
            == height
                .checked_mul(width)
                .and_then(|n| n.checked_mul(dim))
                .context("image grid overflow")?,
        "invalid visual embedding size"
    );
    let types = token_types(height, width)?;
    let mut values = Vec::with_capacity(
        types
            .len()
            .checked_mul(dim)
            .context("image span overflow")?,
    );
    values.extend_from_slice(boundaries[0]);
    for row in grid.chunks_exact(width * dim) {
        values.extend_from_slice(row);
        values.extend_from_slice(boundaries[1]);
    }
    values.extend_from_slice(boundaries[2]);
    Ok(ImageTokenSpan { values, types })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn budgets_count_boundaries_and_newlines_for_extreme_aspects() {
        for (w, h) in [
            (1, 1),
            (1, 10000),
            (10000, 1),
            (1920, 1080),
            (17, 59),
            (720, 1280),
        ] {
            for budget in [4, 5, 8, 16, 128, 1024] {
                let (rw, rh) = plan_grid(w, h, 14, 3, 295936, Some(budget)).unwrap();
                assert!(rw > 0 && rh > 0 && rw % 14 == 0 && rh % 14 == 0);
                assert!(
                    token_count(
                        (rh as usize / 14).div_ceil(3),
                        (rw as usize / 14).div_ceil(3)
                    )
                    .unwrap()
                        <= budget
                );
            }
        }
        assert!(plan_grid(10, 10, 14, 3, 0, Some(3)).is_err());
        assert_eq!(plan_grid(28, 28, 14, 3, 0, None).unwrap(), (28, 28));
    }

    #[test]
    fn row_major_patches_and_padding_are_distinct_from_qwen_merge_order() {
        let cfg = ClipConfig {
            projector: ProjectorKind::DeepSeek41,
            image_min_pixels: 0,
            block_count: 1,
            embedding_length: 64,
            feed_forward_length: 64,
            head_count: 1,
            head_dim: 64,
            image_size: 28,
            patch_size: 14,
            spatial_merge_size: 3,
            projection_dim: 64,
            use_gelu: true,
            image_mean: [0.5; 3],
            image_std: [0.5; 3],
            layer_norm_epsilon: 1e-6,
            is_deepstack_layers: vec![false],
            base_grid: 0,
        };
        let image = DynamicImage::ImageRgb8(RgbImage::from_fn(28, 28, |x, y| {
            Rgb([
                if x < 14 { 0 } else { 255 },
                if y < 14 { 0 } else { 255 },
                127,
            ])
        }));
        let p = prepare(&image, &cfg, Default::default()).unwrap();
        assert_eq!((p.grid_nx, p.grid_ny, p.n_patches()), (1, 1, 4));
        assert_eq!(cfg.n_tokens(28, 28), 1);
        let (positions, ids) = p.spatial.unwrap();
        assert_eq!(positions, [0, 0, 0, 1, 1, 0, 1, 1]);
        assert_eq!(ids, [0, 1, 4, 2, 3, 4, 4, 4, 4]);
        assert_eq!(
            [
                p.patches[0],
                p.patches[588],
                p.patches[1176],
                p.patches[1764]
            ],
            [-1., 1., -1., 1.]
        );
        assert!(prepare(
            &image,
            &cfg,
            ImagePreprocessOptions {
                max_tokens: None,
                context_tokens: Some(3)
            }
        )
        .is_err());
        // Pillow centers an odd three-pixel gap at round(1.5)=2, not floor(1.5)=1.
        let edge = DynamicImage::ImageRgb8(RgbImage::from_pixel(11, 14, Rgb([0; 3])));
        let edge = prepare(&edge, &cfg, Default::default()).unwrap();
        assert!(edge.patches[..2].iter().all(|v| v.abs() < 0.01));
        assert!(edge.patches[2..13].iter().all(|v| *v == -1.));
        assert!(edge.patches[13].abs() < 0.01);
    }

    #[test]
    fn span_uses_learned_boundaries_and_one_newline_per_row() {
        let span = expand_span(&[1., 2., 3., 4.], 2, 2, [&[10.], &[20.], &[30.]]).unwrap();
        assert_eq!(span.values, [10., 1., 2., 20., 3., 4., 20., 30.]);
        assert_eq!(
            span.types,
            [
                TokenType::Start,
                TokenType::Image,
                TokenType::Image,
                TokenType::Newline,
                TokenType::Image,
                TokenType::Image,
                TokenType::Newline,
                TokenType::End
            ]
        );
        assert!(expand_span(&[], 0, 0, [&[0.], &[0.], &[0.]]).is_err());
    }
}
