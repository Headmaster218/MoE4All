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
    if args.iter().any(|arg| arg == "--help" || arg == "-h") || args.len() == 1 {
        println!(concat!(
            "MoE4All NPU model runner\n",
            "  npu-run --runtime-dir DIR --model MODEL.gguf [options]\n",
            "  npu-run --runtime-dir DIR --list-devices\n",
            "  npu-run --runtime-dir DIR --diagnose [--device INDEX]\n\n",
            "Options: --prompt TEXT --tokens 32 --context 2048 --prefill-rows 64\n",
            "         --device 0 --help --version\n",
            "Dense text models; fixed NPU placement; F16 KV; no runtime CPU fallback."
        ));
        return Ok(());
    }
    if args.iter().any(|arg| arg == "--version") {
        println!("MoE4All NPU {}", env!("CARGO_PKG_VERSION"));
        return Ok(());
    }
    tracing_subscriber::fmt()
        .with_env_filter(
            tracing_subscriber::EnvFilter::try_from_default_env()
                .unwrap_or_else(|_| "warn,infr_hexagon=info".into()),
        )
        .with_writer(std::io::stderr)
        .with_ansi(false)
        .init();
    let directory = option(&args, "--runtime-dir").ok_or("--runtime-dir is required")?;
    if args.iter().any(|arg| arg == "--list-devices") {
        let (devices, commit) = infr_hexagon::HexagonBackend::discover(Path::new(&directory))?;
        println!("kernel_runtime={commit}");
        for (index, name) in devices.iter().enumerate() {
            println!("NPU{index}: {name}");
        }
        return Ok(());
    }
    let index = option(&args, "--device")
        .unwrap_or_else(|| "0".into())
        .parse::<usize>()?;
    let backend = PersistentHexagonBackend::open(Path::new(&directory), index)?;
    eprintln!(
        "NPU={} kernel_runtime={} fixed_placement=true runtime_cpu_fallback=false",
        backend.device_name(),
        backend.runtime_commit()
    );
    let error = backend.qualify()?;
    eprintln!("known_answer_test=passed max_error={error:.6}");
    if args.iter().any(|arg| arg == "--diagnose") {
        return Ok(());
    }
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
    cfg.device.dev = Some(format!("NPU{index}"));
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
    eprintln!(
        "prefill_tokens={} prefill_seconds={:.3} decode_tokens={} decode_seconds={:.3} decode_tok_s={:.2}",
        stats.n_prompt,
        stats.prompt_secs,
        stats.n_gen,
        stats.decode_secs,
        stats.n_gen as f64 / stats.decode_secs.max(1e-9)
    );
    Ok(())
}
