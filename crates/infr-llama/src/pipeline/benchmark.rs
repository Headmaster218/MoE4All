//! Raw-token benchmark frontend over the ordinary runtime, including synthetic depth.
//! No alternate generation loop, KV allocator or device executor lives here.
use super::MoERuntime;
use crate::sampling::RequestCtx;
use crate::{BenchPlacement, SeamModel};
use anyhow::{anyhow, Result};

pub(crate) fn benchmark_model(
    model: &SeamModel,
    prompt: usize,
    generation: usize,
    depth: usize,
    synthetic: Option<usize>,
    combined: Option<(usize, usize)>,
    repetitions: usize,
) -> Result<(Vec<f64>, BenchPlacement, serde_json::Value)> {
    let (p, g) = combined.unwrap_or((prompt, generation));
    let synthetic = synthetic.filter(|&depth| depth > 0);
    let depth = synthetic.unwrap_or(depth);
    let context = depth
        .checked_add(p.max(1))
        .and_then(|n| n.checked_add(g))
        .and_then(|n| n.checked_add(16))
        .ok_or_else(|| anyhow!("benchmark context overflow"))?;
    let banks = crate::seam::model::VULKAN_BENCH_PROMPTS
        .iter()
        .map(|prompt| model.encode(prompt))
        .collect::<Result<Vec<_>>>()?;
    let tokens = |count: usize, stream: usize| {
        let bank = &banks[stream % banks.len()];
        (0..count).map(|i| bank[i % bank.len()]).collect::<Vec<_>>()
    };
    // A model handle shares mmap/tokenizer/lazy embeddings; it does not duplicate weights.
    let runtime = crate::with_profiling_suppressed(|| {
        MoERuntime::open(
            model.clone(),
            1,
            Some(infr_core::SizeSpec::Bytes(context as u64)),
        )
    })?;
    let one = |stream: usize| -> Result<f64> {
        runtime.clear_benchmark_slots()?;
        if synthetic.is_some() {
            runtime.seed_benchmark_tokens(tokens(depth, stream))?;
        } else if depth > 0 {
            runtime.prefill_ids(
                tokens(depth + 1, stream),
                &RequestCtx::new(Default::default()),
            )?;
        }
        let request = RequestCtx::new(Default::default());
        let start = std::time::Instant::now();
        let measured = if let Some((p, g)) = combined {
            if g == 0 {
                runtime
                    .prefill_ids(tokens(depth + p + 1, stream), &request)?
                    .n_prompt
            } else {
                let (_, stats) =
                    runtime.generate_ids(tokens(depth + p.max(1), stream), g, &request)?;
                stats.n_prompt + stats.n_gen
            }
        } else if generation > 0 {
            runtime
                .generate_ids(tokens(depth + 1, stream), generation, &request)?
                .0
                .len()
        } else {
            runtime
                .prefill_ids(tokens(depth + prompt + 1, stream), &request)?
                .n_prompt
        };
        Ok(measured as f64 / start.elapsed().as_secs_f64().max(1e-9))
    };
    crate::with_profiling_suppressed(|| one(0))?;
    infr_prof_rt::gpu_reset();
    let mut samples = Vec::with_capacity(repetitions.max(1));
    for rep in 0..repetitions.max(1) {
        samples.push(one(1 + rep % 3)?);
    }
    let actual = runtime.benchmark_configuration()?;
    let kv_q8 = actual["kv_type_k"] == "q8_0" && actual["kv_type_v"] == "q8_0";
    Ok((
        samples,
        BenchPlacement {
            ubatch: actual["actual_ubatch"]
                .as_u64()
                .unwrap_or(runtime.prefill_rows() as u64) as usize,
            ubatch_pinned: model.engine_cfg().device.ubatch_specified,
            kv_q8,
            kv_layout: if model.config().deepseek4 {
                "fp8-kv+mxfp4-index"
            } else if kv_q8 {
                "q8_0"
            } else {
                "f16"
            },
            submit_cap: actual["submit_dispatches"].as_u64().unwrap_or(0) as usize,
        },
        actual,
    ))
}
