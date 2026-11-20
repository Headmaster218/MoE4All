//! Functional text/image bring-up through the shared production MoE runtime.
use anyhow::{Context, Result};
use infr_llama::{
    parallel::MultimodalEmbedding,
    pipeline::MoERuntime,
    sampling::{RequestCtx, RequestSampling},
    EngineConfig, SeamModel,
};
use sha2::{Digest, Sha256};
use std::{io::Write, path::PathBuf, sync::Arc};

fn main() -> Result<()> {
    tracing_subscriber::fmt()
        .with_env_filter("info")
        .with_ansi(false)
        .init();
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    anyhow::ensure!(
        args.len() == 2 || args.len() == 4 || args.len() == 5,
        "usage: deepseek41_generate <model-shard> <VulkanN> [<mmproj> <image> [image-tokens]]"
    );
    let mut config = EngineConfig::default();
    config.device.dev = Some(args[1].to_str().context("invalid device")?.into());
    config.kernels.vulkan.pipeline_cache_disk = false;
    config.spec.mtp = false;
    config.spec.lookup = false;
    config.kv.session_cache_dir = None;
    let config = Arc::new(config);
    let images = if args.len() >= 4 {
        let budget = args
            .get(4)
            .map(|s| {
                s.to_str()
                    .context("invalid image budget")?
                    .parse()
                    .context("invalid image budget")
            })
            .transpose()?
            .unwrap_or(1024);
        let backend = infr_vulkan::VulkanBackend::new_with(config.clone())?;
        let engine = infr_vision::NativeVisionEngine::load_vulkan_with_backend(
            &PathBuf::from(&args[2]),
            backend,
        )?
        .with_image_limits(Some(budget), 2048)?;
        let bytes = std::fs::read(PathBuf::from(&args[3]))?;
        let encoded = engine
            .encode_images(std::slice::from_ref(&bytes))?
            .remove(0);
        let span = engine
            .image_token_span(&encoded)?
            .context("missing framed image span")?;
        eprintln!(
            "image_grid={}x{} image_span_rows={} finite={}",
            encoded.grid_nx,
            encoded.grid_ny,
            span.types.len(),
            span.values.iter().all(|v| v.is_finite())
        );
        vec![MultimodalEmbedding {
            values: Arc::new(span.values),
            grid_nx: encoded.grid_nx,
            grid_ny: encoded.grid_ny,
            fingerprint: Sha256::digest(&bytes).into(),
        }]
    } else {
        vec![]
    };
    let model = SeamModel::load_with(&PathBuf::from(&args[0]), None, config)?;
    let question = if images.is_empty() {
        "What is 2 + 3? Answer briefly."
    } else {
        "<｜deepseek_image｜>Answer concisely in at most 60 words: identify the vehicle and its colors, then transcribe the clearest text exactly as written. Do not invent unclear text."
    };
    let prompt = format!("<｜begin▁of▁sentence｜><｜User｜>{question}<｜Assistant｜></think>");
    eprintln!("prompt_token_ids={:?}", model.encode(&prompt)?);
    let runtime = MoERuntime::open(model, 1, Some(infr_core::SizeSpec::Bytes(2048)))?;
    let request = RequestCtx::new(RequestSampling {
        temp: Some(0.0),
        ..Default::default()
    });
    if !images.is_empty() {
        let mut text = String::new();
        let stats=runtime.generate("<｜begin▁of▁sentence｜><｜User｜>What is 2 + 3? Answer briefly.<｜Assistant｜></think>",
            64,&request,|piece|text.push_str(piece))?;
        println!("text_answer={text:?}\ntext_stats={stats:?}");
    }
    let mut answer = String::new();
    let callback = |piece: &str| {
        answer.push_str(piece);
        print!("{piece}");
        let _ = std::io::stdout().flush();
    };
    let stats = if images.is_empty() {
        runtime.generate(&prompt, 64, &request, callback)?
    } else {
        runtime.generate_multimodal(&prompt, images, 256, &request, callback)?
    };
    println!("\nanswer={answer:?}\nstats={stats:?}");
    Ok(())
}
