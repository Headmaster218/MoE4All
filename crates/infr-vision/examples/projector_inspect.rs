//! Run the shared vision engine independently of language-model admission. This validates tower
//! execution and span geometry, not text generation or image recognition.
use anyhow::{Context, Result};
use infr_vision::NativeVisionEngine;
use infr_vulkan::VulkanBackend;
use sha2::{Digest, Sha256};
use std::{path::PathBuf, sync::Arc};

fn main() -> Result<()> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    anyhow::ensure!(
        args.len() == 5,
        "usage: projector_inspect <mmproj> <image> <VulkanN> <max-image-tokens> <output-dir>"
    );
    let path = PathBuf::from(&args[0]);
    let image_path = PathBuf::from(&args[1]);
    let mut cfg = infr_core::config::Config::default();
    cfg.device.dev = Some(args[2].to_str().context("invalid device")?.to_owned());
    cfg.kernels.vulkan.pipeline_cache_disk = false;
    let budget = args[3].to_str().context("invalid token budget")?.parse()?;
    let output = PathBuf::from(&args[4]);
    let be = VulkanBackend::new_with(Arc::new(cfg))?;
    let engine = NativeVisionEngine::load_vulkan_with_backend(&path, be)?
        .with_image_limits(Some(budget), 6000)?;
    let bytes = std::fs::read(&image_path)?;
    std::fs::create_dir_all(&output)?;
    if engine.config().projector == infr_vision::ProjectorKind::DeepSeek41 {
        let cfg = engine.config();
        let prepared = infr_vision::prepare_image_bytes_with_options(
            &bytes,
            cfg,
            &[],
            infr_vision::ImagePreprocessOptions {
                max_tokens: Some(budget),
                context_tokens: Some(6000),
            },
        )?;
        std::fs::write(
            output.join("input-patches.f32"),
            bytemuck::cast_slice(&prepared.patches),
        )?;
        let original = image::load_from_memory(&bytes)?;
        original.to_rgb8().save(output.join("decoded.png"))?;
        let (w, h) = infr_vision::deepseek41::plan_grid(
            original.width(),
            original.height(),
            cfg.patch_size,
            cfg.spatial_merge_size,
            cfg.image_min_pixels,
            Some(budget),
        )?;
        std::fs::write(
            output.join("image-plan.json"),
            format!(
                r#"{{"original_width":{},"original_height":{},"resized_width":{},"resized_height":{},"patch":{},"merge":{},"budget":{},"min_pixels":{}}}"#,
                original.width(),
                original.height(),
                w,
                h,
                cfg.patch_size,
                cfg.spatial_merge_size,
                budget,
                cfg.image_min_pixels
            ),
        )?;
    }
    let mut encoded = engine.encode_images(std::slice::from_ref(&bytes))?;
    let image = encoded.remove(0);
    std::fs::write(
        output.join("grid.f32"),
        bytemuck::cast_slice(image.values.as_slice()),
    )?;
    println!(
        "projector={:?} grid={}x{} embedding_dim={} values={} input_sha256={:x}",
        engine.config().projector,
        image.grid_nx,
        image.grid_ny,
        engine.config().projection_dim,
        image.values.len(),
        Sha256::digest(&bytes)
    );
    if let Some(span) = engine.image_token_span(&image)? {
        let types: Vec<i32> = span.types.iter().map(|t| *t as i32).collect();
        std::fs::write(output.join("span.f32"), bytemuck::cast_slice(&span.values))?;
        std::fs::write(output.join("span-types.i32"), bytemuck::cast_slice(&types))?;
        println!("span_tokens={} language_position_strategy=1D includes_learned_boundaries_and_newlines=true",types.len());
    }
    println!("tower_execution=true language_model_generation_tested=false");
    Ok(())
}
