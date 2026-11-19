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
    if let Some(engine) = session.engine.as_ref() {
        ensure!(
            plan.parallel <= engine.n_slots(),
            "reload with enough parallel slots"
        );
    } else {
        ensure!(
            session.backend_chat.is_some() && plan.parallel == 1,
            "this backend requires a single-slot benchmark"
        );
    }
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
        let result = worker_result(|| {
            if session.backend_chat.is_some() {
                run_backend(&session, plan, &worker, &abort)
            } else {
                run(&session, plan, &worker, &abort)
            }
        });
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

/// Single fixed-device session, using the same token-window sampler and report
/// schema as Vulkan. It shares the live weights/state with chat; no second model.
fn run_backend(session: &Session, plan: Plan, job: &str, abort: &Arc<AtomicBool>) -> Result<Value> {
    use infr_llama::sampling::{RequestCtx, RequestSampling};
    let started = Instant::now();
    let chat = session
        .backend_chat
        .as_ref()
        .context("backend session missing")?;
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
            "custom contexts require manual mode"
        );
        plan.contexts.clone()
    };
    ensure!(
        contexts.len() <= 16 && contexts.iter().all(|n| (1..=1_048_576).contains(n)),
        "invalid context plan"
    );
    let req = || {
        RequestCtx::new(RequestSampling {
            temp: Some(0.),
            ..Default::default()
        })
        .with_external_abort(abort.clone())
    };
    let mut failures = Vec::<Value>::new();
    let mut cases = Vec::new();
    if plan.prefill_warmup_tokens > 0 {
        let warmup = (|| -> Result<()> {
            let (prompts, _) = make_suite_warmup_prompt(chat.model(), plan.prefill_warmup_tokens)?;
            chat.reset();
            chat.benchmark(&prompts[0], 0, Some(&req()))?;
            Ok(())
        })();
        if let Err(error) = warmup {
            failures.push(json!({"stage":"prefill_warmup","error":format!("{error:#}")}));
        }
    }
    for tokens in contexts {
        if abort.load(Ordering::Acquire) {
            break;
        }
        let mut case = json!({"requested_context_tokens":tokens,"actual_prompt_tokens":[],"decode_measurement_start_tokens":[],"decode_measurement_end_tokens":[],"prefill":null,"decode":[],"failures":[]});
        let prepared = (|| -> Result<(String, usize)> {
            ensure!(
                tokens + plan.warmup_tokens + plan.decode_tokens + 256 < chat.max_ctx(),
                "context plus decode exceeds the loaded window"
            );
            let (_, mut prompts, lengths) = make_suite_shared_prompts(chat.model(), tokens, 1)?;
            let prompt = prompts.remove(0);
            chat.reset();
            update_view(|view| view["benchmark"]["progress"] = json!(format!("prefill_{tokens}")));
            let callback: infr_core::GenerationProgressCallback = Arc::new(|snapshot| {
                if snapshot.phase == infr_core::GenerationPhase::Prefill {
                    update_view(|view| {
                        view["benchmark"]["prefill_done"] = json!(snapshot.prefill_tokens)
                    });
                }
            });
            let stats = chat.benchmark(&prompt, 0, Some(&req().with_progress(Some(callback))))?;
            let rate = stats.n_prompt as f64 / stats.prompt_secs.max(1e-9);
            case["actual_prompt_tokens"] = json!(lengths);
            case["prefill"] = json!({"tokens":stats.n_prompt,"seconds":stats.prompt_secs,"tokens_per_second":rate});
            add_row(
                json!({"context":tokens,"workload":"Prefill","overall":rate,"status":"complete"}),
            );
            Ok((prompt, lengths[0]))
        })();
        let (prompt, _) = match prepared {
            Ok(value) => value,
            Err(error) => {
                let e = format!("{error:#}");
                case["failures"]
                    .as_array_mut()
                    .unwrap()
                    .push(json!({"stage":"prefill","error":e}));
                add_row(json!({"context":tokens,"workload":"Prefill","status":"failed","error":e}));
                cases.push(case);
                continue;
            }
        };
        if !plan.prefill_only {
            let mut reps = Vec::new();
            for repetition in 0..plan.repetitions {
                update_view(|view| {
                    view["benchmark"]["progress"] = json!(format!("decode_{tokens}_x1"));
                    view["benchmark"]["lane_tokens"] = json!([0]);
                    view["benchmark"]["target"] = json!(plan.warmup_tokens + plan.decode_tokens);
                });
                let result = run_token_decode_rep_with_cancel(
                    plan.warmup_tokens,
                    plan.decode_tokens,
                    1,
                    Some(abort.clone()),
                    |_, stop, progress| {
                        let job = job.to_owned();
                        let callback: infr_core::GenerationProgressCallback =
                            Arc::new(move |snapshot| {
                                progress(snapshot);
                                if snapshot.phase == infr_core::GenerationPhase::Decode
                                    && snapshot.completion_tokens.is_multiple_of(8)
                                {
                                    job_update(&job, |value| {
                                        value["progress_tokens"] = json!(snapshot.completion_tokens)
                                    });
                                    update_view(|view| {
                                        view["benchmark"]["lane_tokens"] =
                                            json!([snapshot.completion_tokens])
                                    });
                                }
                            });
                        let req = RequestCtx::new(RequestSampling {
                            temp: Some(0.),
                            ..Default::default()
                        })
                        .with_external_abort(stop)
                        .with_progress(Some(callback));
                        let stats = chat.benchmark(
                            &prompt,
                            plan.warmup_tokens + plan.decode_tokens,
                            Some(&req),
                        )?;
                        ensure!(
                            stats.n_gen == plan.warmup_tokens + plan.decode_tokens,
                            "decode ended before its fixed token target"
                        );
                        Ok(())
                    },
                );
                match result{Ok(result)=>{case["decode_measurement_start_tokens"]=json!(result.start_tokens);case["decode_measurement_end_tokens"]=json!(result.end_tokens);reps.push(result);},Err(error)=>case["failures"].as_array_mut().unwrap().push(json!({"stage":"decode","parallel":1,"repetition":repetition+1,"error":format!("{error:#}")}))}
            }
            if !reps.is_empty() {
                let means: [f64; 3] = std::array::from_fn(|s| {
                    reps.iter()
                        .map(|r| r.sections[s].tokens_per_second)
                        .sum::<f64>()
                        / reps.len() as f64
                });
                let overall = reps
                    .iter()
                    .map(|r| r.overall.tokens_per_second)
                    .sum::<f64>()
                    / reps.len() as f64;
                add_row(
                    json!({"context":tokens,"workload":"Decode x1","first":means[0],"middle":means[1],"last":means[2],"overall":overall,"status":"complete"}),
                );
                case["decode"] = json!([{"parallel":1,"repetitions":reps,"section_mean_tokens_per_second":means,"overall_tokens_per_second":overall}]);
            } else {
                add_row(
                    json!({"context":tokens,"workload":"Decode x1","status":"failed","error":"No complete Decode repetition"}),
                );
            }
        }
        if plan.profile == "manual" {
            let rate = if plan.prefill_only {
                case["prefill"]["tokens_per_second"].as_f64()
            } else {
                case["decode"][0]["overall_tokens_per_second"].as_f64()
            }
            .unwrap_or(0.);
            case["manual_result"] = json!({"kind":if plan.prefill_only{"prefill"}else{"decode"},"average_tokens_per_second":rate});
            if !plan.prefill_only {
                case["prefill"] = Value::Null;
            }
        }
        cases.push(case);
    }
    if cases.is_empty() {
        cases.push(json!({"requested_context_tokens":0,"prefill":null,"decode":[],"failures":[{"stage":"cancelled","error":"Cancelled before the first measured case"}]}));
    }
    let mut hardware =
        infr_host::benchmark_hardware::collect(&session.source.path, "Hexagon", None);
    hardware["npu"] = json!({"name":"Qualcomm Hexagon NPU","shared_system_ram":true});
    let mut configuration = infr_host::benchmark_hardware::configured(&session.cfg, "Hexagon");
    configuration["decode_tokens"] = json!(plan.decode_tokens);
    configuration["decode_warmup_tokens"] = json!(plan.warmup_tokens);
    configuration["decode_measurement"] = json!("fixed_tokens");
    configuration["mtp"] = json!(false);
    let identity = infr_reports::new_identity()?;
    let payload = json!({"schema_version":1,"id":identity["id"],"created_at_utc":identity["created_at_utc"],"engine_version":env!("CARGO_PKG_VERSION"),"profile":plan.profile,"model":session.metadata,"hardware":hardware,"configuration":configuration,"contexts":cases,"failures":failures,"elapsed_seconds":started.elapsed().as_secs_f64(),"cancelled":abort.load(Ordering::Acquire)});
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
        view["benchmark"]["payload"] = payload;
        view["benchmark"]["progress"] = json!("complete");
    });
    chat.reset();
    Ok(
        json!({"path":file,"elapsed_seconds":started.elapsed().as_secs_f64(),"requires_user_consent_for_upload":true}),
    )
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

#[cfg(test)]
mod backend_tests {
    use super::*;
    #[test]
    #[ignore = "requires INFR_NPU_MODEL_TEST; CPU qualifies App orchestration/reporting, not NPU performance"]
    fn fixed_backend_benchmark_writes_valid_three_section_report() {
        let path =
            PathBuf::from(std::env::var_os("INFR_NPU_MODEL_TEST").expect("explicit fixture model"));
        let root = tempfile::tempdir().unwrap();
        let paths =
            RuntimePaths::new(&root.path().join("data"), &root.path().join("cache")).unwrap();
        paths.prepare().unwrap();
        *host().paths.lock().unwrap() = Some(paths);
        let mut config = Config::default();
        config.device.dev = Some("NPU0".into());
        config.device.ubatch = Some(4);
        config.device.ubatch_specified = true;
        let cfg = Arc::new(config);
        let model = infr_llama::SeamModel::load_with(&path, None, cfg.clone()).unwrap();
        let bytes = std::fs::metadata(&path).unwrap().len();
        let metadata =
            infr_host::benchmark_hardware::model(model.gguf(), "Qwen3.5-2B-Q4_K_M.gguf", bytes);
        let chat = infr_llama::chat::BackendDenseChat::new(
            model,
            Box::new(infr_cpu::CpuBackend::new_with(cfg.clone())),
            512,
        )
        .unwrap();
        let generator = Arc::new(TrackedGenerator {
            inner: Arc::new(
                infr_host::SeamGenerator::new(&path, Box::new(chat.clone()), cfg.clone()).unwrap(),
            ),
            active: Mutex::new(HashMap::new()),
            next: AtomicU64::new(1),
        });
        let source = ModelSource {
            path,
            name: "Qwen3.5-2B-Q4_K_M.gguf".into(),
            bytes,
            #[cfg(unix)]
            _fd: None,
        };
        let session = Session {
            engine: None,
            backend_chat: Some(chat),
            generator,
            cfg,
            source,
            metadata,
        };
        update_view(|view| view["benchmark"] = json!({"rows":[]}));
        let plan:Plan=serde_json::from_value(json!({"profile":"manual","contexts":[32],"parallel":1,"decode_tokens":9,"warmup_tokens":3,"prefill_warmup_tokens":8,"repetitions":1})).unwrap();
        let result =
            run_backend(&session, plan, "fixture", &Arc::new(AtomicBool::new(false))).unwrap();
        assert!(Path::new(result["path"].as_str().unwrap()).is_file());
        let view = host().view.lock().unwrap();
        let payload = &view["benchmark"]["payload"];
        let rep = &payload["contexts"][0]["decode"][0]["repetitions"][0];
        assert_eq!(rep["overall"]["tokens"], 9);
        assert_eq!(rep["sections"].as_array().unwrap().len(), 3);
        assert_eq!(payload["contexts"][0]["failures"], json!([]));
        assert_eq!(payload["configuration"]["backend"], "Hexagon");
        assert!(
            payload["contexts"][0]["decode"][0]["overall_tokens_per_second"]
                .as_f64()
                .unwrap()
                > 0.
        );
    }
}
