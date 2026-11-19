//! Full own-engine model inference, using the native Hexagon operator backend.
//! Works on Android/Linux ARM64 with the matching native runtime and FastRPC BSP.
use infr_core::config::Config;
use infr_hexagon::PersistentHexagonBackend;
use std::{path::Path, sync::Arc};
fn option(args: &[String], key: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == key).map(|w| w[1].clone())
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = std::env::args().collect::<Vec<_>>();
    let directory = option(&args, "--runtime-dir").ok_or("--runtime-dir is required")?;
    let backend = PersistentHexagonBackend::open(Path::new(&directory), 0)?;
    eprintln!(
        "NPU={} kernel_runtime={} fixed_placement=true runtime_cpu_fallback=false",
        backend.device_name(),
        backend.runtime_commit()
    );
    let path =
        option(&args, "--model").ok_or("--model is required; full GGUF inference is performed")?;
    let prompt = option(&args, "--prompt").unwrap_or_else(|| "The capital of France is".into());
    let tokens = option(&args, "--tokens")
        .unwrap_or_else(|| "32".into())
        .parse::<usize>()?;
    let context = option(&args, "--context")
        .unwrap_or_else(|| "2048".into())
        .parse::<usize>()?;
    let rows = option(&args, "--prefill-rows")
        .unwrap_or_else(|| "64".into())
        .parse::<usize>()?;
    if !(1..=256).contains(&rows) {
        return Err("prefill rows must be 1..256".into());
    }
    let mut cfg = Config::default();
    cfg.device.dev = Some("NPU0".into());
    cfg.device.ubatch = Some(rows);
    cfg.device.ubatch_specified = true;
    cfg.sampling.temp = 0.;
    cfg.kv.type_k = Some(infr_core::DType::F16);
    cfg.kv.type_v = Some(infr_core::DType::F16);
    let model = infr_llama::SeamModel::load_with(Path::new(&path), None, Arc::new(cfg))?;
    let mut session = model.backend_session(Box::new(backend), context)?;
    let stats = model.generate_backend_session(&mut session, &prompt, tokens, None, |piece| {
        use std::io::Write;
        print!("{piece}");
        let _ = std::io::stdout().flush();
    })?;
    println!();
    eprintln!("prefill_tokens={} prefill_seconds={:.3} decode_tokens={} decode_seconds={:.3} decode_tok_s={:.2}",stats.n_prompt,stats.prompt_secs,stats.n_gen,stats.decode_secs,stats.n_gen as f64/stats.decode_secs.max(1e-9));
    Ok(())
}
