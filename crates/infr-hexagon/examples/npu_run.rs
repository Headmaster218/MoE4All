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
            "         --profile --json --prefill-sweep (64/128/256/512/1024, identical prompt)\n",
            "         --warmup / --no-warmup (sweep defaults to warmup)\n",
            "         --no-ffn-regions (same-device unfused semantic-region control)\n",
            "         --native-cache (experimental pinned-runtime command preparation)\n",
            "         --host-logits (diagnostic: download logits and sample on the host)\n",
            "         --check-argmax (diagnostic: preserve and verify the native Argmax input)\n",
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
    let ffn_regions = !args.iter().any(|arg| arg == "--no-ffn-regions");
    let native_cache = args.iter().any(|arg| arg == "--native-cache");
    let host_logits = args.iter().any(|arg| arg == "--host-logits");
    let verify_argmax = args.iter().any(|arg| arg == "--check-argmax");
    let backend = PersistentHexagonBackend::open(Path::new(&directory), index)?
        .with_ffn_regions(ffn_regions)
        .with_native_preparation(native_cache)
        .with_argmax_verification(verify_argmax);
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
    if !(1..=1024).contains(&rows) {
        return Err("prefill rows must be 1..1024".into());
    }
    let sweep = args.iter().any(|a| a == "--prefill-sweep");
    let json = sweep || args.iter().any(|a| a == "--json");
    let profile = args.iter().any(|a| a == "--profile");
    let warmup =
        args.iter().any(|a| a == "--warmup") || (sweep && !args.iter().any(|a| a == "--no-warmup"));
    let choices = if sweep {
        vec![64, 128, 256, 512, 1024]
    } else {
        vec![rows]
    };
    let mut first_backend = Some(backend);
    let mut reference = None;
    for rows in choices {
        // Independent state per case; the text and sampling are identical.
        // Timings exclude model loading. Never retry a partially executed graph.
        let backend = match first_backend.take() {
            Some(backend) => backend,
            None => PersistentHexagonBackend::open(Path::new(&directory), index)?
                .with_ffn_regions(ffn_regions)
                .with_native_preparation(native_cache)
                .with_argmax_verification(verify_argmax),
        };
        let profiler = backend.profiler();
        let mut cfg = Config::default();
        cfg.device.dev = Some(format!("NPU{index}"));
        cfg.device.ubatch = Some(rows);
        cfg.device.ubatch_specified = true;
        cfg.sampling.temp = 0.;
        if host_logits {
            cfg.spec.gpu_argmax = false;
            cfg.spec.gpu_sample = false;
        }
        cfg.kv.type_k = Some(infr_core::DType::F16);
        cfg.kv.type_v = Some(infr_core::DType::F16);
        let model = infr_llama::SeamModel::load_with(Path::new(&path), None, Arc::new(cfg))?;
        let mut session = model.backend_session(Box::new(backend), context)?;
        if warmup {
            let warm = model.encode("Hello")?;
            model.generate_backend_ids(&mut session, &warm, 1, None, |_| {})?;
        }
        profiler.enable(profile);
        let ids = model.encode(&prompt)?;
        let prompt_token_hash = ids
            .iter()
            .flat_map(|id| id.to_le_bytes())
            .fold(0xcbf29ce484222325u64, |h, byte| {
                (h ^ byte as u64).wrapping_mul(0x100000001b3)
            });
        let (generated, stats) =
            model.generate_backend_ids(&mut session, &ids, tokens, None, |_| {})?;
        let text = model.decode(&generated)?;
        let same_tokens = reference.as_ref().map(|first| first == &generated);
        if reference.is_none() {
            reference = Some(generated.clone());
        }
        let phases = profiler.snapshot();
        let result = serde_json::json!({
            "prefill_rows": rows, "prompt_tokens": stats.n_prompt,
            "prompt_token_hash": format!("{prompt_token_hash:016x}"),
            "ffn_regions": ffn_regions,
            "native_cache": native_cache,
            "host_logits": host_logits,
            "argmax_verification": verify_argmax,
            "prefill_seconds": stats.prompt_secs,
            "prefill_tok_s": stats.n_prompt as f64 / stats.prompt_secs.max(1e-9),
            "decode_tokens": stats.n_gen, "decode_seconds": stats.decode_secs,
            "decode_tok_s": stats.n_gen as f64 / stats.decode_secs.max(1e-9),
            "generated_token_ids": generated,
            "generated_text": text,
            "same_greedy_tokens_as_first_case": same_tokens,
            "profile_enabled": profile,
            "warmup_before_measurement": warmup,
            "host_phases": {"compile_ns": phases.compile_ns, "lower_ns":phases.lower_ns,
                "retarget_ns":phases.retarget_ns,"compute_and_wait_ns":phases.compute_ns,
                "compiles":phases.compiles,"lowerings":phases.lowerings,
                "retargets":phases.retargets,"executions":phases.executions,
                "workspace_peak_bytes":phases.workspace_bytes,
                "prepared_plans":phases.prepared_plans,
                "prepared_serial_plans":phases.prepared_serial_plans,
                "preparation_declines":phases.preparation_declines}
        });
        if json {
            println!("{result}");
        } else {
            println!("{text}");
            eprintln!("{result}");
        }
    }
    Ok(())
}
