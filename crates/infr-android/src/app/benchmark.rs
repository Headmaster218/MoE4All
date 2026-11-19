//! APP benchmark orchestration over the exact shared CLI sampler and engine KV primitives.
use super::*;
use infr_host::benchmark::{
    make_suite_shared_prompts, make_suite_warmup_prompt, run_token_decode_rep_with_cancel,
};

#[derive(Deserialize)]
struct Plan {
    #[serde(default = "quick")]
    profile: String,
    #[serde(default = "one")]
    parallel: usize,
    #[serde(default)]
    contexts: Vec<usize>,
    #[serde(default = "decode_count")]
    decode_tokens: usize,
    #[serde(default = "warmup_count")]
    warmup_tokens: usize,
    #[serde(default = "prefill_warmup")]
    prefill_warmup_tokens: usize,
    #[serde(default = "one")]
    repetitions: usize,
    #[serde(default)]
    prefill_only: bool,
}
fn quick() -> String {
    "quick".into()
}
fn decode_count() -> usize {
    1024
}
fn warmup_count() -> usize {
    512
}
fn prefill_warmup() -> usize {
    256
}

pub(super) fn start(request: Value) -> Result<Value> {
    let plan: Plan =
        serde_json::from_value(request.get("plan").cloned().unwrap_or_else(|| json!({})))?;
    ensure!(
        (1..=4).contains(&plan.parallel),
        "Benchmark concurrency must be 1..4"
    );
    ensure!(
        (1..=10).contains(&plan.repetitions),
        "Benchmark repetitions must be 1..10"
    );
    ensure!(
        (3..=32768).contains(&plan.decode_tokens) && plan.warmup_tokens <= 32768,
        "invalid benchmark token count"
    );
    ensure!(
        ["quick", "standard", "full", "manual"].contains(&plan.profile.as_str()),
        "unknown benchmark profile"
    );
    let session = host()
        .session
        .lock()
        .unwrap()
        .clone()
        .context("load a model before benchmarking")?;
    let engine = session
        .engine
        .as_ref()
        .context("automatic Benchmark requires Vulkan")?;
    ensure!(
        plan.parallel <= engine.n_slots(),
        "reload the model with enough parallel slots for this plan"
    );
    ensure!(
        host()
            .api
            .lock()
            .unwrap()
            .as_ref()
            .is_none_or(|api| api.done.load(Ordering::Acquire)),
        "stop the API service before Benchmark"
    );
    ensure!(
        !host().view.lock().unwrap()["jobs"]
            .as_array()
            .unwrap()
            .iter()
            .any(|job| job["kind"] == "chat" && job["status"] == "running")
            && session.generator.active.lock().unwrap().is_empty(),
        "finish or cancel active chat requests before Benchmark"
    );
    ensure!(
        !host().operation.swap(true, Ordering::AcqRel),
        "another engine operation is running"
    );
    let (id, abort) = match new_job("benchmark") {
        Ok(value) => value,
        Err(error) => {
            host().operation.store(false, Ordering::Release);
            return Err(error);
        }
    };
    let worker = id.clone();
    update_view(|view| {
        view["phase"] = json!("benchmarking");
        view["benchmark"] = json!({"rows":[],"progress":"collecting_hardware"});
    });
    std::thread::spawn(move || {
        let result = worker_result(|| run(&session, plan, &worker, &abort));
        finish_job(&worker, result, &abort);
        if !host().closing.load(Ordering::Acquire) {
            update_view(|view| view["phase"] = json!("ready"));
        }
        host().operation.store(false, Ordering::Release);
    });
    Ok(json!({"id":id}))
}

fn add_row(row: Value) {
    update_view(|view| view["benchmark"]["rows"].as_array_mut().unwrap().push(row));
}

fn run(session: &Session, plan: Plan, job: &str, abort: &Arc<AtomicBool>) -> Result<Value> {
    let started = Instant::now();
    let engine = session.engine.as_ref().unwrap();
    let contexts = if plan.contexts.is_empty() {
        match plan.profile.as_str() {
            "quick" => vec![6144],
            "standard" => vec![6144, 30720],
            "full" => vec![6144, 30720, 153600],
            _ => vec![6144],
        }
    } else {
        ensure!(
            plan.profile == "manual",
            "custom contexts require a manual profile"
        );
        plan.contexts.clone()
    };
    ensure!(
        contexts.len() <= 16 && contexts.iter().all(|&n| (1..=1_048_576).contains(&n)),
        "invalid context plan"
    );
    let mut hardware = json!({"os":std::env::consts::OS,"architecture":std::env::consts::ARCH,
        "cpu":{"name":Value::Null,"logical_threads":std::thread::available_parallelism().ok().map(|v|v.get())},
        "ram":{"total_bytes":infr_core::hostmem::total_bytes()},
        "gpu":{"name":engine.device_name(),"type":"integrated","integrated":true,
        "vram_total_bytes":engine.vram_info().total,"vram_available_is_live_before":false}});
    let device_name = engine.device_name();
    let collected = infr_host::benchmark_hardware::collect(
        &session.source.path,
        "Vulkan",
        Some(infr_host::benchmark_hardware::GpuIdentity {
            name: &device_name,
            pci_address: None,
            vendor_id: 0,
            device_id: 0,
            vulkan_index: session
                .cfg
                .device
                .dev
                .as_deref()
                .and_then(|name| name.strip_prefix("Vulkan"))
                .and_then(|index| index.parse().ok())
                .unwrap_or(0),
            #[cfg(not(windows))]
            integrated: true,
        }),
    );
    // The selected device's identity remains authoritative; the collector cannot substitute it.
    infr_host::benchmark_hardware::merge(&mut hardware, &collected);
    hardware["collection"] = collected["collection"].clone();
    let mut configuration = infr_host::benchmark_hardware::configured(&session.cfg, "Vulkan");
    if let Some(effective) = engine.benchmark_configuration().as_object() {
        for (key, value) in effective {
            configuration[key] = value.clone();
        }
    }
    configuration["decode_tokens"] = json!(plan.decode_tokens);
    configuration["decode_warmup_tokens"] = json!(plan.warmup_tokens);
    configuration["decode_measurement"] = json!("fixed_tokens");
    configuration["mtp"] = json!(false);
    let mut all_failures = Vec::<Value>::new();
    if plan.prefill_warmup_tokens > 0 {
        update_view(|view| view["benchmark"]["progress"] = json!("prefill_warmup"));
        let warmup = make_suite_warmup_prompt(engine.model(), plan.prefill_warmup_tokens).and_then(
            |(prompts, _)| {
                engine.prepare_benchmark_slots_with_abort(&prompts, None, Some(abort.clone()))
            },
        );
        if let Err(error) = warmup {
            all_failures.push(json!({"stage":"prefill_warmup","error":format!("{error:#}")}));
        }
    }
    let mut cases = Vec::new();
    for tokens in contexts {
        if abort.load(Ordering::Acquire) {
            break;
        }
        let mut case = json!({"requested_context_tokens":tokens,"actual_prompt_tokens":[],
            "decode_measurement_start_tokens":[],"decode_measurement_end_tokens":[],"prefill":Value::Null,"decode":[],"failures":[]});
        if tokens.saturating_add(plan.warmup_tokens + plan.decode_tokens + 256) > engine.max_ctx() {
            let error = format!(
                "context {tokens} plus warmup/reply exceeds the loaded {}-token window",
                engine.max_ctx()
            );
            case["failures"]
                .as_array_mut()
                .unwrap()
                .push(json!({"stage":"context_admission","error":error}));
            add_row(json!({"context":tokens,"workload":"Prefill","status":"failed","error":error}));
            cases.push(case);
            continue;
        }
        update_view(|view| view["benchmark"]["progress"] = json!(format!("prefill_{tokens}")));
        let prepared = (|| -> Result<_> {
            engine.clear_benchmark_slots()?;
            let (background, prompts, lengths) =
                make_suite_shared_prompts(engine.model(), tokens, plan.parallel)?;
            let before = Instant::now();
            let callbacks = (0..plan.parallel)
                .map(|_| {
                    let start = Instant::now();
                    Arc::new(move |snapshot: infr_core::GenerationProgress| {
                        if snapshot.phase == infr_core::GenerationPhase::Prefill {
                            update_view(|view| {
                                view["benchmark"]["prefill_done"] = json!(snapshot.prefill_tokens);
                                view["benchmark"]["prefill_rate"] = json!(
                                    snapshot.prefill_tokens as f64
                                        / start.elapsed().as_secs_f64().max(1e-9)
                                );
                            });
                        }
                    }) as infr_core::GenerationProgressCallback
                })
                .collect::<Vec<_>>();
            let stats = engine.prepare_benchmark_shared_slots_with_abort(
                &background,
                &prompts,
                Some(&callbacks),
                Some(abort.clone()),
            )?;
            Ok((prompts, lengths, stats, before.elapsed().as_secs_f64()))
        })();
        let (prompts, lengths, stats, setup) = match prepared {
            Ok(value) => value,
            Err(error) => {
                let error = format!("{error:#}");
                case["failures"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"stage":"prefill","error":error}));
                add_row(
                    json!({"context":tokens,"workload":"Prefill","status":"failed","error":error}),
                );
                cases.push(case);
                continue;
            }
        };
        case["actual_prompt_tokens"] = json!(lengths);
        let first = stats.first().context("Prefill produced no result")?;
        let evaluated = first.n_prompt.saturating_sub(1);
        let prefill_rate = evaluated as f64 / first.prompt_secs.max(1e-9);
        case["prefill"] = json!({"requested_context_tokens":tokens,"actual_prompt_tokens":lengths[0],
            "evaluated_tokens":evaluated,"seconds":first.prompt_secs,"tokens_per_second":prefill_rate,
            "setup_slots":plan.parallel,"setup_seconds":setup});
        add_row(
            json!({"context":tokens,"workload":"Prefill","overall":prefill_rate,"seconds":first.prompt_secs,"status":"complete"}),
        );
        if !plan.prefill_only {
            for parallel in 1..=plan.parallel {
                if abort.load(Ordering::Acquire) {
                    break;
                }
                let mut repetitions = Vec::new();
                for repetition in 0..plan.repetitions {
                    update_view(|view| {
                        view["benchmark"]["progress"] =
                            json!(format!("decode_{tokens}_x{parallel}_{}", repetition + 1));
                        view["benchmark"]["lane_tokens"] = json!(vec![0u64; parallel]);
                        view["benchmark"]["decode_target"] =
                            json!((plan.warmup_tokens + plan.decode_tokens) * parallel)
                    });
                    let result = run_token_decode_rep_with_cancel(
                        plan.warmup_tokens,
                        plan.decode_tokens,
                        parallel,
                        Some(abort.clone()),
                        |lane, stop, progress| {
                            let job = job.to_owned();
                            let callback: infr_core::GenerationProgressCallback =
                                Arc::new(move |snapshot| {
                                    progress(snapshot);
                                    if snapshot.phase == infr_core::GenerationPhase::Decode
                                        && snapshot.completion_tokens.is_multiple_of(8)
                                    {
                                        job_update(&job, |value| {
                                            value["progress_tokens"] =
                                                json!(snapshot.completion_tokens);
                                        });
                                        update_view(|view| {
                                            if let Some(value) = view["benchmark"]["lane_tokens"]
                                                .as_array_mut()
                                                .and_then(|lanes| lanes.get_mut(lane))
                                            {
                                                *value = json!(snapshot.completion_tokens);
                                            }
                                        });
                                    }
                                });
                            let request = engine
                                .request_ctx(infr_llama::sampling::RequestSampling {
                                    temp: Some(0.0),
                                    ..Default::default()
                                })
                                .with_external_abort(stop)
                                .with_progress(Some(callback));
                            let result = engine.generate_benchmark_turn(
                                &prompts[lane],
                                plan.warmup_tokens + plan.decode_tokens,
                                &request,
                            )?;
                            ensure!(
                                result.n_gen == plan.warmup_tokens + plan.decode_tokens,
                                "Decode ended early"
                            );
                            Ok(())
                        },
                    );
                    match result{Ok(result)=>{case["decode_measurement_start_tokens"]=json!(result.start_tokens);case["decode_measurement_end_tokens"]=json!(result.end_tokens);repetitions.push(result);},
                        Err(error)=>case["failures"].as_array_mut().unwrap().push(json!({"stage":"decode","parallel":parallel,"repetition":repetition+1,"error":format!("{error:#}")}))}
                }
                if repetitions.is_empty() {
                    add_row(
                        json!({"context":tokens,"workload":format!("Decode x{parallel}"),"status":"failed","error":"No complete Decode repetition; see report failures"}),
                    );
                    continue;
                }
                let mean = |section: usize| {
                    repetitions
                        .iter()
                        .map(|rep| rep.sections[section].tokens_per_second)
                        .sum::<f64>()
                        / repetitions.len() as f64
                };
                let overall = repetitions
                    .iter()
                    .map(|rep| rep.overall.tokens_per_second)
                    .sum::<f64>()
                    / repetitions.len() as f64;
                let means = [mean(0), mean(1), mean(2)];
                add_row(
                    json!({"context":tokens,"workload":format!("Decode x{parallel}"),"first":means[0],"middle":means[1],"last":means[2],"overall":overall,"status":"complete"}),
                );
                case["decode"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"parallel":parallel,"repetitions":repetitions,
                    "section_mean_tokens_per_second":means,"overall_tokens_per_second":overall}));
            }
        }
        cases.push(case);
    }
    if cases.is_empty() {
        cases.push(json!({"requested_context_tokens":0,"prefill":null,"decode":[],"failures":[{"stage":"cancelled","error":"Cancelled before the first measured case"}]}));
    }
    if plan.profile == "manual" {
        for case in &mut cases {
            let rate = case["decode"]
                .as_array()
                .and_then(|items| items.first())
                .and_then(|v| v["overall_tokens_per_second"].as_f64())
                .unwrap_or(0.0);
            let prefill = case["prefill"]["tokens_per_second"].as_f64().unwrap_or(0.0);
            case["manual_result"] = json!({"kind":if plan.prefill_only{"prefill"}else{"decode"},"average_tokens_per_second":if plan.prefill_only{prefill}else{rate}});
            if !plan.prefill_only {
                case["prefill"] = Value::Null;
            }
        }
    }
    let identity = infr_reports::new_identity()?;
    let payload = json!({"schema_version":1,"id":identity["id"],"created_at_utc":identity["created_at_utc"],
        "engine_version":env!("CARGO_PKG_VERSION"),"profile":plan.profile,"model":session.metadata,
        "hardware":hardware,"configuration":configuration,"contexts":cases,"failures":all_failures,
        "elapsed_seconds":started.elapsed().as_secs_f64(),"cancelled":abort.load(Ordering::Acquire)});
    let encoded =
        infr_reports::encode_validated(infr_reports::submission::Kind::Benchmark, &payload)?;
    let file = infr_reports::submission::write_new(
        &paths()?.reports,
        infr_reports::submission::Kind::Benchmark,
        &payload,
    )?;
    update_view(|view| {
        view["benchmark"]["report_path"] = json!(file);
        view["benchmark"]["report_text"] = json!(encoded);
        view["benchmark"]["payload"] = payload.clone();
        view["benchmark"]["progress"] = json!("complete");
    });
    Ok(
        json!({"path":file,"elapsed_seconds":started.elapsed().as_secs_f64(),"requires_user_consent_for_upload":true}),
    )
}
