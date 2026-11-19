//! Composed APP services reuse the desktop adapters, lazy models and GPU pool.
use super::*;
use infr_embedding::NativeEmbeddingEngine;
use infr_host::EmbeddingGeneratorAdapter;

pub(super) struct Sources(HashMap<String, ModelSource>);
impl Sources {
    pub(super) fn has_vision(&self) -> bool {
        self.0.contains_key("vision")
    }
    pub fn open(inputs: HashMap<String, SourceOptions>) -> Result<Self> {
        let mut sources = HashMap::new();
        for (kind, source) in inputs {
            ensure!(
                ["vision", "embedding", "transcription", "speech"].contains(&kind.as_str()),
                "unknown module {kind}"
            );
            sources.insert(kind, ModelSource::open(source)?);
        }
        Ok(Self(sources))
    }
}

pub(super) struct Modules {
    pub cfg: Arc<Config>,
    embedding: Option<(String, Arc<dyn infr_server::EmbeddingGenerator>)>,
    transcription: Option<Arc<dyn infr_audio::Transcriber>>,
    #[cfg(feature = "tts")]
    speech: Option<Arc<dyn infr_tts::Synthesizer>>,
    // Last: lazy model factories and their reapers drop before retained source descriptors.
    _sources: Sources,
}

fn integer(options: &Value, key: &str, fallback: u64, max: u64) -> Result<u64> {
    let raw = &options[key];
    let value = if raw.is_null() || raw.as_str() == Some("") {
        fallback
    } else {
        raw.as_u64()
            .or_else(|| raw.as_str().and_then(|s| s.parse().ok()))
            .with_context(|| format!("invalid {key}"))?
    };
    ensure!(value <= max, "{key} exceeds {max}");
    Ok(value)
}
fn idle(options: &Value, key: &str) -> Result<Duration> {
    Ok(Duration::from_secs(integer(options, key, 300, 31_536_000)?))
}
pub(super) fn vision(
    sources: &Sources,
    engine: &infr_llama::parallel::ParallelSeam,
    options: &Value,
) -> Result<Option<Arc<infr_vision::NativeVisionEngine>>> {
    let Some(source) = sources.0.get("vision") else {
        return Ok(None);
    };
    let model = infr_vision::NativeVisionEngine::load_vulkan_with_backend_and_idle_timeout(
        &source.path,
        engine.fork_vision_backend()?,
        idle(options, "vision_idle_timeout")?,
    )?
    .with_image_limits(None, engine.max_ctx())?;
    ensure!(
        model.config().projection_dim == engine.model().config().n_embd,
        "vision projector width differs from the language model"
    );
    Ok(Some(Arc::new(model)))
}
impl Modules {
    pub fn new(
        sources: Sources,
        cfg: Arc<Config>,
        engine: Option<&Arc<infr_llama::parallel::ParallelSeam>>,
        options: &Value,
    ) -> Result<Self> {
        ensure!(
            engine.is_some() || !sources.0.contains_key("vision"),
            "vision requires a Vulkan LLM backend"
        );
        let embedding = if let Some(source) = sources.0.get("embedding") {
            let timeout = idle(options, "embedding_idle_timeout")?;
            let model: Box<dyn infr_embedding::EmbeddingEngine> = if let Some(engine) = engine {
                Box::new(NativeEmbeddingEngine::load_vulkan_with_backend(
                    &source.path,
                    engine.fork_embedding_backend()?,
                    timeout,
                )?)
            } else if cfg.device.dev.as_deref() == Some("cpu") {
                Box::new(NativeEmbeddingEngine::load_cpu_with_idle(
                    &source.path,
                    cfg.clone(),
                    timeout,
                )?)
            } else {
                // Fixed initialization-time placement: auxiliary embedding remains
                // on Vulkan0 when the LLM is explicitly assigned to Hexagon.
                let module_cfg = if cfg
                    .device
                    .dev
                    .as_deref()
                    .is_some_and(|v| v.starts_with("NPU"))
                {
                    let mut separate = (*cfg).clone();
                    separate.device.dev = Some("Vulkan0".into());
                    Arc::new(separate)
                } else {
                    cfg.clone()
                };
                Box::new(NativeEmbeddingEngine::load_vulkan_with_idle(
                    &source.path,
                    module_cfg,
                    timeout,
                )?)
            };
            Some((
                source.name.clone(),
                Arc::new(EmbeddingGeneratorAdapter { model })
                    as Arc<dyn infr_server::EmbeddingGenerator>,
            ))
        } else {
            None
        };
        let transcription = if let Some(source) = sources.0.get("transcription") {
            let threads = integer(options, "transcription_threads", 4, 32)? as usize;
            ensure!(threads > 0, "transcription threads must be positive");
            Some(Arc::new(infr_audio::NativeTranscriber::new_cpu(
                infr_audio::TranscriberConfig {
                    model_path: source.path.clone(),
                    model_id: source.name.clone(),
                    threads,
                    idle_timeout: idle(options, "transcription_idle_timeout")?,
                    ..Default::default()
                },
                cfg.clone(),
            )?) as Arc<dyn infr_audio::Transcriber>)
        } else {
            None
        };
        #[cfg(feature = "tts")]
        let speech = if let Some(source) = sources.0.get("speech") {
            let threads = integer(options, "speech_threads", 4, 32)? as usize;
            ensure!(threads > 0, "speech threads must be positive");
            let seconds = integer(options, "speech_max_output_seconds", 30, 120)?;
            ensure!(seconds > 0, "speech duration must be positive");
            let folder = options["speech_lexicon"]
                .as_str()
                .context("select the speech asset directory")?;
            ensure!(
                Path::new(folder).is_absolute(),
                "speech asset directory must be absolute"
            );
            Some(Arc::new(infr_tts::NativeSynthesizer::new_cpu(
                infr_tts::SynthesizerConfig {
                    model_path: source.path.clone(),
                    lexicon_path: folder.into(),
                    model_id: source.name.clone(),
                    threads,
                    idle_timeout: idle(options, "speech_idle_timeout")?,
                    max_output_seconds: seconds as f32,
                },
                cfg.clone(),
            )?) as Arc<dyn infr_tts::Synthesizer>)
        } else {
            None
        };
        #[cfg(not(feature = "tts"))]
        ensure!(
            !sources.0.contains_key("speech"),
            "speech synthesis is unavailable in this build"
        );
        Ok(Self {
            cfg,
            embedding,
            transcription,
            #[cfg(feature = "tts")]
            speech,
            _sources: sources,
        })
    }
    pub fn attach(&self, mut state: infr_server::AppState) -> Result<infr_server::AppState> {
        if let Some((name, embedding)) = &self.embedding {
            state = state.with_embedding(embedding.clone(), name, 1);
        }
        if let Some(transcription) = &self.transcription {
            let directory = paths()?.temporary.join("audio-uploads");
            std::fs::create_dir_all(&directory)?;
            state = state
                .with_transcription(transcription.clone())
                .with_transcription_upload_dir(directory);
        }
        #[cfg(feature = "tts")]
        if let Some(speech) = &self.speech {
            state = state.with_speech(speech.clone());
        }
        Ok(state)
    }
}

pub(super) fn load_only(mut options: LoadOptions, sources: Sources) -> Result<Value> {
    ensure!(
        !sources.0.is_empty() && !sources.0.contains_key("vision"),
        "enable at least one standalone module"
    );
    ensure!(
        !host().closing.load(Ordering::Acquire),
        "engine is stopping"
    );
    ensure!(
        host().session.lock().unwrap().is_none() && host().modules.lock().unwrap().is_none(),
        "unload the current services first"
    );
    // CPU audio-only services do not initialize Vulkan, KV or an LLM arena.
    if !sources.0.contains_key("embedding") {
        options.device = "cpu".into();
    }
    let cfg = resolved_config(&options, &paths()?)?;
    ensure!(
        !host().operation.swap(true, Ordering::AcqRel),
        "another engine operation is running"
    );
    let (id, abort) = match new_job("load") {
        Ok(value) => value,
        Err(error) => {
            host().operation.store(false, Ordering::Release);
            return Err(error);
        }
    };
    let job = id.clone();
    update_view(|view| {
        view["phase"] = json!("loading");
        view["requests"] = json!([]);
        view["pending_model"] = json!({"name":"Standalone modules","modules":sources.0.iter().map(|(role,source)|json!({"role":role,"name":source.name,"storage_bytes":source.bytes})).collect::<Vec<_>>()});
        view["pending_configuration"] = infr_host::benchmark_hardware::configured(
            &cfg,
            if options.device == "cpu" {
                "CPU"
            } else {
                "Vulkan"
            },
        );
        view["logs"] = json!([]);
        view["startup_logs"] = json!([]);
        view["benchmark"] = json!({"rows":[]});
    });
    std::thread::spawn(move || {
        let result = worker_result(|| {
            let names = sources.0.keys().cloned().collect::<Vec<_>>();
            let modules = Modules::new(sources, cfg.clone(), None, &options.module_options)?;
            ensure!(
                !abort.load(Ordering::Acquire) && !host().closing.load(Ordering::Acquire),
                "module initialization cancelled"
            );
            let info = json!({"name":"Standalone modules","modules":names,"device":options.device,"parallel":1,"context":0});
            *host().modules.lock().unwrap() = Some(Arc::new(modules));
            update_view(|view| {
                view["phase"] = json!("ready");
                view["model"] = info.clone();
            });
            Ok(info)
        });
        if result.is_err() && !host().closing.load(Ordering::Acquire) {
            update_view(|view| view["phase"] = json!("failed"));
        }
        finish_job(&job, result, &abort);
        host().operation.store(false, Ordering::Release);
    });
    Ok(json!({"id":id}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn idle_zero_stays_zero() {
        assert_eq!(
            idle(
                &json!({"embedding_idle_timeout":"0"}),
                "embedding_idle_timeout"
            )
            .unwrap(),
            Duration::ZERO
        );
    }
    #[test]
    fn bad_limits_are_rejected() {
        assert!(integer(&json!({"threads":"-1"}), "threads", 4, 32).is_err());
        assert!(integer(&json!({"threads":33}), "threads", 4, 32).is_err());
    }
    #[test]
    fn unknown_sources_fail_before_backend_creation() {
        let input = HashMap::from([("unknown".into(), SourceOptions::default())]);
        assert!(Sources::open(input).is_err());
    }
}
