//! Optional real-device qualification of the same runtime with one or N devices.
use super::*;
use crate::sampling::{RequestCtx, RequestSampling};
use crate::{EngineConfig, SeamModel};
use std::sync::Arc;

#[test]
#[ignore = "requires an explicitly selected model and GPU list; serialized hardware qualification"]
fn real_device_cache_clone_matches_fresh_independent_lanes() -> anyhow::Result<()> {
    let model_path = std::env::var_os("MOE4ALL_TEST_PIPELINE_MODEL")
        .ok_or_else(|| anyhow::anyhow!("set MOE4ALL_TEST_PIPELINE_MODEL"))?;
    let devices = std::env::var("MOE4ALL_TEST_RUNTIME_DEVICES")?
        .split(',')
        .map(str::parse::<usize>)
        .collect::<Result<Vec<_>, _>>()?;
    let slots = std::env::var("MOE4ALL_TEST_RUNTIME_SLOTS")
        .unwrap_or_else(|_| "2".into())
        .parse::<usize>()?;
    let mut cfg = EngineConfig::default();
    cfg.device.dev = Some(format!("Vulkan{}", devices[0]));
    cfg.device.ram_budget = Some(infr_core::SizeSpec::Bytes(48 << 30));
    cfg.sampling.temp = 0.;
    cfg.sampling.ignore_eos = true;
    cfg.multi.pipeline = Some(devices);
    // Explicit counts keep this a cache/forward qualification rather than a placement probe.
    if let Ok(counts) = std::env::var("MOE4ALL_TEST_RUNTIME_LAYERS") {
        cfg.multi.pipeline_layers = counts;
    }
    if let Ok(layers) = std::env::var("MOE4ALL_TEST_RUNTIME_RESIDENT_LAYERS") {
        cfg.paging.resident_layers = layers;
    }
    cfg.device.ubatch = Some(2048);
    let model = Arc::new(SeamModel::load_with(
        std::path::Path::new(&model_path),
        None,
        Arc::new(cfg),
    )?);
    let base = model.encode(&" background context".repeat(3100))?;
    let base = base[..base.len().min(6144)].to_vec();
    let prompts = (0..slots)
        .map(|lane| {
            let mut prompt = base.clone();
            prompt.extend(model.encode(&format!(
                "\nExplain database recovery invariant {lane} in detail."
            ))?);
            Ok(prompt)
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let (runtime, _) = MoERuntime::open_with_modules(
        model,
        slots,
        Some(infr_core::SizeSpec::Bytes(8192)),
        None,
        None,
    )?;
    let mut expected = Vec::new();
    for prompt in &prompts {
        runtime.clear_benchmark_slots()?;
        let (tokens, stats) = runtime.generate_ids_at_checkpoints(
            prompt.clone(),
            [Some(base.len() - 1), Some(prompt.len() - 1)],
            64,
            &RequestCtx::new(RequestSampling::default()),
        )?;
        assert_eq!(stats.n_cached, 0);
        assert_eq!(tokens.len(), 64);
        expected.push(tokens);
    }
    runtime.clear_benchmark_slots()?;
    runtime.prefill_ids(base.clone(), &RequestCtx::new(RequestSampling::default()))?;
    let rows = std::thread::scope(|scope| {
        let handles = prompts
            .into_iter()
            .map(|prompt| {
                let runtime = &runtime;
                scope.spawn(move || {
                    runtime.generate_ids(prompt, 64, &RequestCtx::new(RequestSampling::default()))
                })
            })
            .collect::<Vec<_>>();
        handles
            .into_iter()
            .map(|handle| handle.join().expect("client thread panicked"))
            .collect::<anyhow::Result<Vec<_>>>()
    })?;
    for (lane, ((tokens, stats), expected)) in rows.into_iter().zip(expected).enumerate() {
        assert_eq!(
            tokens, expected,
            "lane {lane}: seeded state differs from fresh Prefill"
        );
        assert!(
            stats.n_cached >= base.len() - 1,
            "lane {lane}: common prefix was re-prefilled"
        );
        println!(
            "[runtime_qualification] {}",
            serde_json::json!({
                "lane": lane, "cached": stats.n_cached, "prefill_tokens": stats.n_prompt,
                "prefill_seconds": stats.prompt_secs, "decode_seconds": stats.decode_secs,
                "generated": stats.n_gen,
            })
        );
    }
    runtime.clear_benchmark_slots()?;
    Ok(())
}
