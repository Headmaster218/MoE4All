//! Embedded APP runtime. JNI submits bounded commands; model/GPU work never runs on the UI thread.
//! The model and OpenAI routes are the same shared adapters used by the desktop engine.
use anyhow::{bail, ensure, Context, Result};
use infr_core::{
    config::{AutoProfile, Config},
    platform::runtime_paths::RuntimePaths,
    SizeSpec,
};
use infr_engine::{ChatMessage, Delta};
use infr_server::{ChatGenerator, ChatOutcome, GenParams};
use serde::Deserialize;
use serde_json::{json, Value};
use std::{
    collections::HashMap,
    path::{Path, PathBuf},
    sync::{
        atomic::{AtomicBool, AtomicU64, Ordering},
        Arc, Mutex, OnceLock,
    },
    time::{Duration, Instant},
};

mod benchmark;
mod modules;
mod npu;
const MAX_REPLY_BYTES: usize = 512 * 1024;

pub(crate) struct Host {
    command: Mutex<()>,
    view: Mutex<Value>,
    paths: Mutex<Option<RuntimePaths>>,
    model_directory: Mutex<Option<PathBuf>>,
    session: Mutex<Option<Arc<Session>>>,
    modules: Mutex<Option<Arc<modules::Modules>>>,
    cancels: Mutex<HashMap<String, Arc<AtomicBool>>>,
    api: Mutex<Option<ApiControl>>,
    operation: AtomicBool,
    closing: AtomicBool,
    sequence: AtomicU64,
    runtime: tokio::runtime::Runtime,
}
pub(crate) struct Session {
    pub engine: Option<Arc<infr_llama::parallel::ParallelSeam>>,
    pub backend_chat: Option<infr_llama::chat::BackendDenseChat>,
    generator: Arc<TrackedGenerator>,
    pub cfg: Arc<Config>,
    pub source: ModelSource,
    pub metadata: Value,
}
pub(crate) struct ModelSource {
    #[cfg(unix)]
    _fd: Option<std::os::fd::OwnedFd>,
    pub path: PathBuf,
    pub name: String,
    pub bytes: u64,
}
struct ApiControl {
    stop: Option<tokio::sync::oneshot::Sender<()>>,
    done: Arc<AtomicBool>,
    _modules: Option<Arc<modules::Modules>>,
}
static HOST: OnceLock<Host> = OnceLock::new();

pub(crate) fn host() -> &'static Host {
    HOST.get_or_init(|| Host {
        command: Mutex::new(()),
        view: Mutex::new(json!({"phase":"idle","jobs":[],"logs":[],"api":{"running":false},"benchmark":{"rows":[]}})),
        paths: Mutex::new(None),
        model_directory: Mutex::new(None), session: Mutex::new(None), modules: Mutex::new(None), cancels: Mutex::new(HashMap::new()),
        api: Mutex::new(None), operation: AtomicBool::new(false), closing: AtomicBool::new(false),
        sequence: AtomicU64::new(1),
        runtime: tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()
            .expect("APP asynchronous runtime"),
    })
}

pub(crate) fn update_view(edit: impl FnOnce(&mut Value)) {
    let mut view = host().view.lock().unwrap_or_else(|p| p.into_inner());
    edit(&mut view);
}
pub(crate) fn job_update(id: &str, edit: impl FnOnce(&mut Value)) {
    update_view(|view| {
        if let Some(job) = view["jobs"]
            .as_array_mut()
            .and_then(|jobs| jobs.iter_mut().find(|job| job["id"] == id))
        {
            edit(job);
        }
    });
}
fn new_job(kind: &str) -> Result<(String, Arc<AtomicBool>)> {
    ensure!(
        host().cancels.lock().unwrap().len() < 8,
        "too many active APP jobs"
    );
    ensure!(
        !host().closing.load(Ordering::Acquire),
        "engine is stopping"
    );
    let id = format!("job-{}", host().sequence.fetch_add(1, Ordering::Relaxed));
    let abort = Arc::new(AtomicBool::new(false));
    host()
        .cancels
        .lock()
        .unwrap()
        .insert(id.clone(), abort.clone());
    update_view(|view| {
        let jobs = view["jobs"].as_array_mut().unwrap();
        while jobs.len() >= 8 {
            let removable = jobs.iter().position(|job| job["status"] != "running");
            if let Some(index) = removable {
                jobs.remove(index);
            } else {
                break;
            }
        }
        jobs.push(json!({"id":id,"kind":kind,"status":"running","content":"","reasoning":""}));
    });
    Ok((id, abort))
}
pub(crate) fn finish_job(id: &str, result: Result<Value>, abort: &AtomicBool) {
    job_update(id, |job| match result {
        Ok(value) => {
            job["result"] = value;
            job["status"] = json!(if abort.load(Ordering::Acquire) {
                "cancelled"
            } else {
                "complete"
            });
        }
        Err(error) => {
            job["status"] = json!(if abort.load(Ordering::Acquire) {
                "cancelled"
            } else {
                "failed"
            });
            job["error"] = json!(format!("{error:#}"));
        }
    });
    host().cancels.lock().unwrap().remove(id);
}
pub(crate) fn worker_result<T>(work: impl FnOnce() -> Result<T>) -> Result<T> {
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(work)).unwrap_or_else(|_| {
        Err(anyhow::anyhow!(
            "native worker panicked; inspect the runtime log"
        ))
    })
}
pub(crate) fn paths() -> Result<RuntimePaths> {
    host()
        .paths
        .lock()
        .unwrap()
        .clone()
        .context("APP private directories are not initialized")
}

#[derive(Deserialize, Default)]
pub(crate) struct SourceOptions {
    #[serde(default)]
    #[cfg_attr(not(unix), allow(dead_code))]
    fd: Option<i32>,
    #[serde(default)]
    path: Option<PathBuf>,
    pub name: String,
}
#[derive(Deserialize)]
pub(crate) struct LoadOptions {
    #[serde(default)]
    pub source: SourceOptions,
    #[serde(default = "enabled")]
    llm_enabled: bool,
    #[serde(default)]
    modules: HashMap<String, SourceOptions>,
    #[serde(default)]
    module_options: Value,
    #[serde(default = "default_device")]
    device: String,
    #[serde(default)]
    context: usize,
    #[serde(default = "one")]
    parallel: usize,
    #[serde(default)]
    ubatch: usize,
    #[serde(default = "four")]
    threads: usize,
    #[serde(default)]
    aggressive: bool,
    #[serde(default)]
    ram_mib: u64,
    #[serde(default)]
    vram_mib: u64,
    #[serde(default)]
    no_think: bool,
    #[serde(default)]
    reasoning_effort: Option<infr_core::config::ReasoningEffort>,
    #[serde(default)]
    kv_type: Option<String>,
}
fn default_device() -> String {
    "Vulkan0".into()
}
fn enabled() -> bool {
    true
}
fn one() -> usize {
    1
}
fn four() -> usize {
    4
}

impl ModelSource {
    fn open(options: SourceOptions) -> Result<Self> {
        ensure!(
            !options.name.is_empty() && options.name.len() < 512,
            "invalid model name"
        );
        #[cfg(unix)]
        if let Some(fd) = options.fd {
            use std::os::fd::{AsRawFd, FromRawFd};
            ensure!(fd >= 0, "invalid model descriptor");
            // Duplicate immediately: the Java ParcelFileDescriptor remains Java-owned and may
            // close as soon as this call returns. Our descriptor stays alive with the session.
            let copy = unsafe { libc::fcntl(fd, libc::F_DUPFD_CLOEXEC, 0) };
            ensure!(
                copy >= 0,
                "could not retain model descriptor: {}",
                std::io::Error::last_os_error()
            );
            let owned = unsafe { std::os::fd::OwnedFd::from_raw_fd(copy) };
            let path = PathBuf::from(format!("/proc/self/fd/{}", owned.as_raw_fd()));
            let file = infr_core::model_file::open(&path).context("retain SAF model file")?;
            let metadata = file.metadata()?;
            ensure!(
                metadata.is_file() && metadata.len() > 0,
                "model must be a seekable nonempty GGUF file"
            );
            return Ok(Self {
                _fd: Some(owned),
                path,
                name: options.name,
                bytes: metadata.len(),
            });
        }
        let path = options
            .path
            .context("select a model using the Android file picker")?;
        ensure!(path.is_absolute(), "model path must be absolute");
        let metadata = std::fs::metadata(&path)?;
        ensure!(
            metadata.is_file() && metadata.len() > 0,
            "model file is empty or not regular"
        );
        Ok(Self {
            #[cfg(unix)]
            _fd: None,
            path,
            name: options.name,
            bytes: metadata.len(),
        })
    }
}

/// Mobile shared RAM is one budget. Never apply the desktop aggressive 13-GiB reserve here.
pub(crate) fn mobile_budget(total: u64, available: u64, resident: u64, aggressive: bool) -> u64 {
    let usable = available.saturating_add(resident).min(total);
    let percent = if aggressive { 85 } else { 65 };
    (usable / 100 * percent).min(total.saturating_sub((total / 10).max(512 << 20)))
}
fn resolved_config(options: &LoadOptions, paths: &RuntimePaths) -> Result<Arc<Config>> {
    ensure!(
        (1..=4).contains(&options.parallel),
        "parallel slots must be 1..4"
    );
    ensure!(
        options.context <= 1_048_576,
        "context exceeds supported APP limit"
    );
    ensure!(
        (1..=32).contains(&options.threads),
        "CPU threads must be 1..32"
    );
    let total = infr_core::hostmem::total_bytes().context("physical RAM is unavailable")?;
    let available =
        infr_core::hostmem::available_bytes().context("available RAM is unavailable")?;
    let resident = infr_core::hostmem::process_resident_bytes().unwrap_or(0);
    let manual = options.module_options["setup_mode"].as_str() == Some("manual")
        && options.module_options["configure_memory"].as_bool() == Some(true);
    let ram_override = manual
        .then(|| options.module_options["ram_budget"].as_str())
        .flatten()
        .filter(|v| !v.trim().is_empty());
    let vram_override = manual
        .then(|| options.module_options["vram_budget"].as_str())
        .flatten()
        .filter(|v| !v.trim().is_empty());
    let budget = if let Some(value) = ram_override {
        infr_core::parse_size(value)
            .context("invalid total APP RAM budget")?
            .resolve(total)
    } else if options.ram_mib > 0 {
        options
            .ram_mib
            .checked_mul(1 << 20)
            .context("RAM budget overflow")?
    } else {
        mobile_budget(total, available, resident, options.aggressive)
    };
    ensure!(
        budget >= 256 << 20 && budget <= total,
        "APP RAM budget must fit physical RAM and exceed 256 MiB"
    );
    let vram = if options.vram_mib > 0 {
        options
            .vram_mib
            .checked_mul(1 << 20)
            .context("VRAM budget overflow")?
    } else {
        budget.saturating_sub(resident.max(256 << 20))
    };
    ensure!(
        vram >= 128 << 20 && vram <= budget,
        "shared GPU budget must fit the total APP RAM budget"
    );
    let mut cfg = Config::default();
    cfg.device.dev = Some(options.device.clone());
    cfg.device.ram_budget = Some(if options.ram_mib == 0 && ram_override.is_none() {
        SizeSpec::FrozenAutomaticBytes(budget)
    } else {
        SizeSpec::Bytes(budget)
    });
    cfg.device.vram_budget = Some(if let Some(value) = vram_override {
        let spec = infr_core::parse_size(value).context("invalid shared GPU budget")?;
        if let SizeSpec::Bytes(bytes) = spec {
            ensure!(
                bytes >= 128 << 20 && bytes <= budget,
                "shared GPU budget must fit the total APP budget"
            );
        }
        spec
    } else {
        SizeSpec::Bytes(vram)
    });
    cfg.device.auto_profile = if options.aggressive {
        AutoProfile::Aggressive
    } else {
        AutoProfile::Conservative
    };
    cfg.device.ctx = (options.context > 0).then_some(SizeSpec::Bytes(options.context as u64));
    cfg.device.threads = Some(options.threads);
    if options.ubatch > 0 {
        cfg.device.ubatch = Some(options.ubatch);
        cfg.device.ubatch_specified = true;
    }
    if options.device.starts_with("NPU") {
        ensure!(
            options.parallel == 1,
            "NPU text sessions currently require one slot"
        );
        ensure!(
            options.ubatch <= 1024,
            "NPU prefill chunks currently support at most 1024 tokens"
        );
        ensure!(
            options
                .kv_type
                .as_deref()
                .is_none_or(|v| v == "auto" || v == "f16"),
            "initial NPU KV requires F16"
        );
        cfg.device.ubatch = Some(if options.ubatch == 0 {
            512.min(if options.context == 0 {
                512
            } else {
                options.context
            })
        } else {
            options.ubatch
        });
        cfg.device.ubatch_specified = true;
        cfg.kv.type_k = Some(infr_core::DType::F16);
        cfg.kv.type_v = Some(infr_core::DType::F16);
    }
    cfg.sampling.no_think = options.no_think;
    cfg.sampling.reasoning_effort = options.reasoning_effort;
    if let Some(kind) = options.kv_type.as_deref().filter(|value| *value != "auto") {
        let dtype = match kind {
            "f16" => infr_core::DType::F16,
            "q8_0" => infr_core::DType::Q8_0,
            _ => bail!("unsupported KV format"),
        };
        cfg.kv.type_k = Some(dtype);
        cfg.kv.type_v = Some(dtype);
        cfg.kv.type_k_specified = true;
        cfg.kv.type_v_specified = true;
    }
    cfg.kv.session_cache_dir =
        if options.module_options["server_session_cache"].as_bool() == Some(false) {
            None
        } else {
            Some(paths.kv_cache.clone())
        };
    cfg.kv.session_cache_max = options.module_options["session_cache_max"]
        .as_str()
        .filter(|v| !v.is_empty())
        .map(|value| infr_core::parse_size(value).context("invalid SSD session cache limit"))
        .transpose()?
        .unwrap_or(SizeSpec::Bytes(1 << 30));
    if let Some(value) = options.module_options["session_idle_secs"]
        .as_str()
        .filter(|v| !v.is_empty())
    {
        cfg.kv.session_idle_secs = value.parse().context("invalid session idle duration")?;
    }
    if let Some(value) = options.module_options["session_cache_ttl_hours"]
        .as_str()
        .filter(|v| !v.is_empty())
    {
        cfg.kv.session_cache_ttl_hours = value
            .parse()
            .context("invalid session retention duration")?;
    }
    cfg.serve.stats_interval_secs = 0;
    Ok(Arc::new(cfg))
}

struct ActiveRequestGuard<'a> {
    active: &'a Mutex<HashMap<u64, Arc<AtomicBool>>>,
    id: u64,
}
impl Drop for ActiveRequestGuard<'_> {
    fn drop(&mut self) {
        self.active
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .remove(&self.id);
    }
}

struct TrackedGenerator {
    inner: Arc<dyn ChatGenerator>,
    active: Mutex<HashMap<u64, Arc<AtomicBool>>>,
    next: AtomicU64,
}
impl ChatGenerator for TrackedGenerator {
    fn chat(
        &self,
        messages: &[ChatMessage],
        tools: Option<&Value>,
        choice: Option<&str>,
        params: &GenParams,
        cancel: &Arc<AtomicBool>,
        progress: Option<infr_core::GenerationProgressCallback>,
        on_delta: &mut dyn FnMut(Delta),
    ) -> Result<ChatOutcome> {
        let id = self.next.fetch_add(1, Ordering::Relaxed);
        self.active.lock().unwrap().insert(id, cancel.clone());
        let _active = ActiveRequestGuard {
            active: &self.active,
            id,
        };
        let start = Instant::now();
        let first = Arc::new(Mutex::new(None::<(Instant, u64)>));
        let final_clock = first.clone();
        update_view(|view| {
            if !view["requests"].is_array() {
                view["requests"] = json!([]);
            }
            let rows = view["requests"].as_array_mut().unwrap();
            if rows.len() >= 24 {
                if let Some(i) = rows.iter().position(|row| row["status"] != "running") {
                    rows.remove(i);
                }
            }
            rows.push(json!({"id":id,"status":"running","tokens":0,"tokens_per_second":0.0}));
        });
        let callback: infr_core::GenerationProgressCallback = Arc::new(move |snapshot| {
            if let Some(other) = &progress {
                other(snapshot);
            }
            let mut first = first.lock().unwrap();
            if snapshot.phase == infr_core::GenerationPhase::Decode && first.is_none() {
                *first = Some((Instant::now(), snapshot.completion_tokens));
            }
            let speed = first
                .as_ref()
                .map(|(clock, tokens)| {
                    snapshot.completion_tokens.saturating_sub(*tokens) as f64
                        / clock.elapsed().as_secs_f64().max(1e-6)
                })
                .unwrap_or(0.0);
            update_view(|view| {
                if let Some(row) = view["requests"]
                    .as_array_mut()
                    .and_then(|rows| rows.iter_mut().find(|row| row["id"] == id))
                {
                    row["tokens"] = json!(snapshot.completion_tokens);
                    row["prompt_tokens"] = json!(snapshot.prompt_tokens);
                    row["phase"] = json!(format!("{:?}", snapshot.phase));
                    row["tokens_per_second"] = json!(speed);
                    row["seconds"] = json!(start.elapsed().as_secs_f64());
                }
            });
        });
        let result = self.inner.chat(
            messages,
            tools,
            choice,
            params,
            cancel,
            Some(callback),
            on_delta,
        );
        self.active.lock().unwrap().remove(&id);
        update_view(|view| {
            if let Some(row) = view["requests"]
                .as_array_mut()
                .and_then(|rows| rows.iter_mut().find(|row| row["id"] == id))
            {
                row["status"] = json!(if result.is_ok() { "complete" } else { "failed" });
                row["seconds"] = json!(start.elapsed().as_secs_f64());
                if cancel.load(Ordering::Acquire) {
                    row["status"] = json!("cancelled");
                }
                if let Ok(outcome) = &result {
                    row["tokens"] = json!(outcome.completion_tokens);
                    row["prompt_tokens"] = json!(outcome.prompt_tokens);
                    if let Some((clock, _)) = *final_clock.lock().unwrap() {
                        row["tokens_per_second"] = json!(
                            outcome.completion_tokens as f64
                                / clock.elapsed().as_secs_f64().max(1e-6)
                        );
                    }
                }
            }
        });
        result
    }
}
fn cancel_requests() {
    for abort in host().cancels.lock().unwrap().values() {
        abort.store(true, Ordering::Release);
    }
    if let Some(session) = host().session.lock().unwrap().as_ref() {
        for abort in session.generator.active.lock().unwrap().values() {
            abort.store(true, Ordering::Release);
        }
    }
}
fn stop_api() -> Option<Arc<AtomicBool>> {
    let mut guard = host().api.lock().unwrap();
    if let Some(api) = guard.as_mut() {
        if let Some(stop) = api.stop.take() {
            let _ = stop.send(());
        }
        Some(api.done.clone())
    } else {
        None
    }
}

struct AppLogWriter(String);
impl std::io::Write for AppLogWriter {
    fn write(&mut self, bytes: &[u8]) -> std::io::Result<usize> {
        self.0.push_str(&String::from_utf8_lossy(bytes));
        Ok(bytes.len())
    }
    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}
impl Drop for AppLogWriter {
    fn drop(&mut self) {
        let line = self.0.trim().chars().take(1600).collect::<String>();
        if line.is_empty() {
            return;
        }
        update_view(|view| {
            let lines = view["logs"].as_array_mut().unwrap();
            if lines.len() >= 128 {
                lines.remove(0);
            }
            lines.push(json!(line));
            if !view["startup_logs"].is_array() {
                view["startup_logs"] = json!([]);
            }
            let startup = view["startup_logs"].as_array_mut().unwrap();
            if startup.len() < 24 {
                startup.push(json!(line));
            }
        });
    }
}

pub fn dispatch(request: Value) -> Result<Value> {
    let action = request["action"]
        .as_str()
        .context("APP action is missing")?;
    let _command = if action == "status" {
        None
    } else {
        Some(host().command.lock().unwrap_or_else(|p| p.into_inner()))
    };
    match action {
        "capabilities" => Ok(
            json!({"llm":true,"vision":true,"embedding":true,"transcription":true,"speech":cfg!(feature="tts"),"npu":true,"max_new_tokens":65536,"synthetic_benchmark":false,"manual_overrides":true}),
        ),
        "npu_diagnostics" => {
            ensure!(
                !host().operation.load(Ordering::Acquire),
                "engine is busy; run diagnostics after the current operation"
            );
            Ok(npu::diagnostics(
                request["smoke"].as_bool().unwrap_or(false),
            ))
        }
        "initialize" => {
            npu::initialize(&request)?;
            let data = Path::new(
                request["data_root"]
                    .as_str()
                    .context("data_root is required")?,
            );
            let cache = Path::new(
                request["cache_root"]
                    .as_str()
                    .context("cache_root is required")?,
            );
            let paths = RuntimePaths::new(data, cache)?;
            paths.prepare()?;
            #[cfg(target_os = "android")]
            infr_core::kernel_cache::set_android_application_cache_root(&paths.kernel_cache)?;
            let mut current = host().paths.lock().unwrap();
            if let Some(old) = current.as_ref() {
                ensure!(
                    old.reports == paths.reports,
                    "APP private directory is already initialized"
                );
            }
            *current = Some(paths);
            drop(current);
            let _ = tracing_subscriber::fmt()
                .with_ansi(false)
                .without_time()
                .with_target(false)
                .with_max_level(tracing::Level::INFO)
                .with_writer(|| AppLogWriter(String::new()))
                .try_init();
            Ok(json!({"ready":true,"engine_version":env!("CARGO_PKG_VERSION")}))
        }
        "status" => Ok(host()
            .view
            .lock()
            .unwrap_or_else(|p| p.into_inner())
            .clone()),
        "load" => load(serde_json::from_value(request["options"].clone())?),
        "chat" => chat(request),
        "benchmark" => benchmark::start(request),
        "server_start" => start_api(request),
        "server_stop" => {
            let _ = stop_api();
            cancel_requests();
            Ok(json!({"stopping":true}))
        }
        "cancel" => {
            if let Some(id) = request["id"].as_str() {
                if let Some(abort) = host().cancels.lock().unwrap().get(id) {
                    abort.store(true, Ordering::Release);
                }
            } else {
                cancel_requests();
            }
            Ok(json!({"cancel_requested":true}))
        }
        "unload" => {
            if host().closing.swap(true, Ordering::AcqRel) {
                return Ok(json!({"stopping":true}));
            }
            cancel_requests();
            let done = stop_api();
            update_view(|view| view["phase"] = json!("stopping"));
            std::thread::spawn(move || {
                while host().operation.load(Ordering::Acquire)
                    || done
                        .as_ref()
                        .is_some_and(|done| !done.load(Ordering::Acquire))
                {
                    std::thread::sleep(Duration::from_millis(30));
                }
                let loaded = host().session.lock().unwrap().take();
                if let Some(loaded) = loaded {
                    while Arc::strong_count(&loaded) > 1 {
                        std::thread::sleep(Duration::from_millis(30));
                    }
                    drop(loaded);
                }
                host().modules.lock().unwrap().take();
                *host().api.lock().unwrap() = None;
                host().closing.store(false, Ordering::Release);
                update_view(|view| {
                    view["phase"] = json!("idle");
                    view["model"] = Value::Null;
                    view["api"] = json!({"running":false});
                });
            });
            Ok(json!({"stopping":true}))
        }
        "error_report" => error_report(&request),
        _ => bail!("unknown APP action"),
    }
}

fn load(mut options: LoadOptions) -> Result<Value> {
    // Duplicate Java-owned descriptors before returning to JNI or spawning a worker.
    let module_sources = modules::Sources::open(std::mem::take(&mut options.modules))?;
    if options.device.starts_with("NPU") {
        ensure!(options.llm_enabled,"NPU selection currently applies to the LLM; select Vulkan or CPU for standalone auxiliary modules");
        ensure!(
            !module_sources.has_vision(),
            "NPU LLM image input is not enabled in this build; select Vulkan for vision"
        );
    }
    if !options.llm_enabled {
        return modules::load_only(options, module_sources);
    }
    ensure!(
        !host().closing.load(Ordering::Acquire),
        "engine is stopping"
    );
    ensure!(
        host().session.lock().unwrap().is_none() && host().modules.lock().unwrap().is_none(),
        "unload the current model before selecting another"
    );
    ensure!(
        !host().operation.swap(true, Ordering::AcqRel),
        "another engine operation is running"
    );
    let paths = match paths() {
        Ok(paths) => paths,
        Err(error) => {
            host().operation.store(false, Ordering::Release);
            return Err(error);
        }
    };
    let source = match ModelSource::open(std::mem::take(&mut options.source)) {
        Ok(source) => source,
        Err(error) => {
            host().operation.store(false, Ordering::Release);
            return Err(error);
        }
    };
    *host().model_directory.lock().unwrap() = source
        .path
        .parent()
        .filter(|parent| parent.parent().is_some())
        .map(Path::to_path_buf);
    // SourceOptions was consumed, so build the equivalent config before spawning through a small copy.
    options.source = SourceOptions {
        fd: None,
        path: Some(source.path.clone()),
        name: source.name.clone(),
    };
    let cfg = match resolved_config(&options, &paths) {
        Ok(cfg) => cfg,
        Err(error) => {
            host().operation.store(false, Ordering::Release);
            return Err(error);
        }
    };
    let (id, abort) = match new_job("load") {
        Ok(value) => value,
        Err(error) => {
            host().operation.store(false, Ordering::Release);
            return Err(error);
        }
    };
    let worker_id = id.clone();
    update_view(|view| {
        view["phase"] = json!("loading");
        view["requests"] = json!([]);
        view["pending_model"] = json!({"name":source.name,"storage_bytes":source.bytes});
        view["pending_configuration"] = infr_host::benchmark_hardware::configured(
            &cfg,
            if options.device.starts_with("NPU") {
                "Hexagon"
            } else if options.device == "cpu" {
                "CPU"
            } else {
                "Vulkan"
            },
        );
        view["pending_configuration"]["configured_context_tokens"] = json!(options.context);
        view["pending_configuration"]["parallel"] = json!(options.parallel);
        view["pending_configuration"]["no_think"] = json!(options.no_think);
        view["pending_configuration"]["reasoning_effort"] = json!(options.reasoning_effort);
        view["startup_logs"] = json!([]);
        view["logs"] = json!([]);
        view["benchmark"] = json!({"rows":[]});
    });
    std::thread::spawn(move || {
        let result = worker_result(|| -> Result<Value> {
            let model = infr_llama::SeamModel::load_with(&source.path, None, cfg.clone())?;
            let metadata =
                infr_host::benchmark_hardware::model(model.gguf(), &source.name, source.bytes);
            let mut backend_chat = None;
            let (engine, inner): (
                Option<Arc<infr_llama::parallel::ParallelSeam>>,
                Arc<dyn ChatGenerator>,
            ) = if let Some(index) = options.device.strip_prefix("NPU") {
                ensure!(
                    options.parallel == 1,
                    "initial NPU session supports one slot; choose one slot before loading"
                );
                let index = index.parse::<usize>().context("invalid NPU device index")?;
                let backend = npu::open(index)?;
                backend
                    .qualify()
                    .context("NPU operator known-answer test failed")?;
                let mut chat = infr_llama::chat::BackendDenseChat::new(
                    model,
                    Box::new(backend),
                    if options.context == 0 {
                        2048
                    } else {
                        options.context
                    },
                )?;
                chat.prepare()
                    .context("NPU full-model preparation failed; no CPU fallback was attempted")?;
                backend_chat = Some(chat.clone());
                (
                    None,
                    Arc::new(infr_host::SeamGenerator::new(
                        &source.path,
                        Box::new(chat),
                        cfg.clone(),
                    )?),
                )
            } else if cfg.device.dev.as_deref() == Some("cpu") {
                let chat = infr_llama::chat::CpuDenseChat::new(model);
                (
                    None,
                    Arc::new(infr_host::SeamGenerator::new(
                        &source.path,
                        Box::new(chat),
                        cfg.clone(),
                    )?),
                )
            } else {
                let engine = infr_llama::parallel::ParallelSeam::new(
                    model,
                    options.parallel,
                    cfg.device.ctx,
                )?;
                let vision = modules::vision(&module_sources, &engine, &options.module_options)?;
                let adapter =
                    infr_host::ParallelGenerator::new(&source.path, engine, vision, cfg.clone())?;
                (Some(adapter.engine.clone()), Arc::new(adapter))
            };
            let auxiliary = modules::Modules::new(
                module_sources,
                cfg.clone(),
                engine.as_ref(),
                &options.module_options,
            )?;
            ensure!(
                !abort.load(Ordering::Acquire) && !host().closing.load(Ordering::Acquire),
                "model load cancelled"
            );
            let is_npu = options.device.starts_with("NPU");
            let info = json!({"name":source.name,"bytes":source.bytes,"device":engine.as_ref().map(|e|e.device_name()).unwrap_or_else(||if is_npu{options.device.clone()}else{"CPU".into()}),
                "context":engine.as_ref().map(|e|e.max_ctx()).or_else(||is_npu.then_some(if options.context==0{2048}else{options.context})),"parallel":options.parallel,
                "configuration":infr_host::benchmark_hardware::configured(&cfg,if is_npu{"Hexagon"}else if engine.is_some(){"Vulkan"}else{"CPU"})});
            let generator = Arc::new(TrackedGenerator {
                inner,
                active: Mutex::new(HashMap::new()),
                next: AtomicU64::new(1),
            });
            *host().session.lock().unwrap() = Some(Arc::new(Session {
                engine,
                backend_chat,
                generator,
                cfg,
                source,
                metadata,
            }));
            *host().modules.lock().unwrap() = Some(Arc::new(auxiliary));
            update_view(|view| {
                view["phase"] = json!("ready");
                view["model"] = info.clone();
            });
            Ok(info)
        });
        if result.is_err() && !host().closing.load(Ordering::Acquire) {
            update_view(|view| view["phase"] = json!("failed"));
        }
        finish_job(&worker_id, result, &abort);
        host().operation.store(false, Ordering::Release);
    });
    Ok(json!({"id":id}))
}

fn chat(request: Value) -> Result<Value> {
    ensure!(
        !host().operation.load(Ordering::Acquire),
        "model is loading or benchmarking"
    );
    let session = host()
        .session
        .lock()
        .unwrap()
        .clone()
        .context("load a model first")?;
    let input = request["messages"]
        .as_array()
        .context("messages must be an array")?;
    ensure!(
        !input.is_empty() && input.len() <= 512,
        "invalid conversation length"
    );
    let mut messages = Vec::with_capacity(input.len());
    for message in input {
        let role = message["role"]
            .as_str()
            .context("message role is required")?;
        ensure!(
            ["system", "user", "assistant"].contains(&role),
            "unsupported direct-chat role"
        );
        messages.push(ChatMessage {
            role: role.into(),
            content: message["content"].as_str().unwrap_or("").into(),
            reasoning_content: message["reasoning_content"].as_str().map(str::to_owned),
            ..Default::default()
        });
    }
    let max = request["max_tokens"].as_u64().unwrap_or(1024);
    ensure!((1..=65536).contains(&max), "invalid reply token limit");
    let mut params = GenParams {
        max_tokens: Some(max as u32),
        temperature: request["temperature"].as_f64().map(|v| v as f32),
        top_p: request["top_p"].as_f64().map(|v| v as f32),
        top_k: request["top_k"].as_u64().map(|v| v as usize),
        seed: request["seed"].as_u64(),
        ..Default::default()
    };
    params.chat_template_options = serde_json::from_value(
        request
            .get("chat_template_options")
            .cloned()
            .unwrap_or_else(|| json!({})),
    )?;
    let (id, abort) = new_job("chat")?;
    let worker = id.clone();
    std::thread::spawn(move || {
        let start = Instant::now();
        let result = worker_result(|| {
            session.generator.chat(&messages,None,None,&params,&abort,None,&mut|delta| {
            let reasoning=matches!(&delta,Delta::Reasoning(_));
            job_update(&worker,|job|match delta {
                Delta::Content(text)|Delta::Reasoning(text)=>{
                    let field=if reasoning{"reasoning"}else{"content"};
                    if let Value::String(output)=&mut job[field] {if output.len()+text.len()<=MAX_REPLY_BYTES {output.push_str(&text);}else{abort.store(true,Ordering::Release);}}
                }
                Delta::ToolCall{name,arguments}=>job["tool_call"]=json!({"name":name,"arguments":arguments}),
            });
        }).map(|outcome|json!({"prompt_tokens":outcome.prompt_tokens,"cached_tokens":outcome.cached_prompt_tokens,
            "completion_tokens":outcome.completion_tokens,"wall_seconds":start.elapsed().as_secs_f64()}))
        });
        finish_job(&worker, result, &abort);
    });
    Ok(json!({"id":id}))
}

fn start_api(request: Value) -> Result<Value> {
    ensure!(
        !host().operation.load(Ordering::Acquire) && !host().closing.load(Ordering::Acquire),
        "engine is busy"
    );
    let session = host().session.lock().unwrap().clone();
    let auxiliary = host().modules.lock().unwrap().clone();
    ensure!(
        session.is_some() || auxiliary.is_some(),
        "load a model or standalone module first"
    );
    let mut control = host().api.lock().unwrap();
    ensure!(
        control
            .as_ref()
            .is_none_or(|api| api.done.load(Ordering::Acquire)),
        "API service is already running"
    );
    let addr: std::net::SocketAddr = request["address"]
        .as_str()
        .unwrap_or("127.0.0.1:8080")
        .parse()?;
    let key = request["api_key"]
        .as_str()
        .filter(|key| !key.is_empty())
        .map(str::to_owned);
    ensure!(
        addr.ip().is_loopback() || key.is_some(),
        "a LAN API service requires an API key"
    );
    let listener = std::net::TcpListener::bind(addr)?;
    listener.set_nonblocking(true)?;
    let actual = listener.local_addr()?;
    let mut cfg = session
        .as_ref()
        .map(|session| (*session.cfg).clone())
        .or_else(|| auxiliary.as_ref().map(|modules| (*modules.cfg).clone()))
        .unwrap();
    cfg.serve.api_key = key;
    let cfg = Arc::new(cfg);
    let mut state = if let Some(session) = &session {
        infr_server::AppState::new(
            session.generator.clone(),
            session.source.name.clone(),
            session
                .engine
                .as_ref()
                .map(|engine| engine.n_slots())
                .unwrap_or(1),
            cfg.clone(),
        )
    } else {
        infr_server::AppState::empty(cfg.clone())
    };
    if let Some(modules) = &auxiliary {
        state = modules.attach(state)?;
    }
    let (stop, receive) = tokio::sync::oneshot::channel();
    let done = Arc::new(AtomicBool::new(false));
    let finished = done.clone();
    host().runtime.spawn(async move {
        let result = async {
            let listener = tokio::net::TcpListener::from_std(listener)?;
            axum::serve(listener, infr_server::build_router(state))
                .with_graceful_shutdown(async {
                    let _ = receive.await;
                })
                .await
        }
        .await;
        finished.store(true, Ordering::Release);
        update_view(|view| {
            view["api"]["running"] = json!(false);
            if let Err(error) = result {
                view["api"]["error"] = json!(error.to_string());
            }
        });
    });
    *control = Some(ApiControl {
        stop: Some(stop),
        done,
        _modules: auxiliary,
    });
    let info = json!({"running":true,"address":actual.to_string(),"base_url":format!("http://{actual}/v1")});
    update_view(|view| view["api"] = info.clone());
    Ok(info)
}

fn error_report(request: &Value) -> Result<Value> {
    let description = request["description"]
        .as_str()
        .context("describe the problem before saving a report")?
        .trim();
    ensure!(
        !description.is_empty() && description.chars().count() <= 4096,
        "description must contain 1..4096 characters"
    );
    let paths = paths()?;
    let identity = infr_reports::new_identity()?;
    let session = host().session.lock().unwrap().clone();
    let snapshot = host().view.lock().unwrap().clone();
    let model = session
        .as_ref()
        .map(|session| session.metadata.clone())
        .unwrap_or_else(|| {
            if snapshot["pending_model"].is_object() {
                snapshot["pending_model"].clone()
            } else {
                json!({"name":"unknown"})
            }
        });
    let mut configuration = session
        .as_ref()
        .map(|session| {
            infr_host::benchmark_hardware::configured(
                &session.cfg,
                if session.backend_chat.is_some() {
                    "Hexagon"
                } else if session.engine.is_some() {
                    "Vulkan"
                } else {
                    "CPU"
                },
            )
        })
        .unwrap_or_else(|| snapshot["pending_configuration"].clone());
    if snapshot["model"].is_object() {
        configuration["context_tokens"] = snapshot["model"]["context"].clone();
        configuration["parallel"] = snapshot["model"]["parallel"].clone();
    }
    #[cfg(target_os = "android")]
    let hardware = {
        let gpu_name = session
            .as_ref()
            .and_then(|session| session.engine.as_ref())
            .map(|engine| engine.device_name());
        infr_core::platform::android::collect(infr_core::platform::android::HardwareRequest {
            model: None,
            gpu_name: gpu_name.as_deref(),
            integrated: true,
            measure_storage: false,
        })["hardware"]
            .clone()
    };
    #[cfg(not(target_os = "android"))]
    let hardware = json!({"os":std::env::consts::OS,"architecture":std::env::consts::ARCH,"ram":{"total_bytes":infr_core::hostmem::total_bytes()}});
    let error = request["error"]
        .as_str()
        .unwrap_or("user-reported output or runtime issue");
    let model_directory = host().model_directory.lock().unwrap().clone();
    let roots = [
        paths.models.parent(),
        paths.temporary.parent(),
        model_directory.as_deref(),
    ];
    let redact_text = |original: &str| {
        let mut text = original.to_owned();
        for root in roots.into_iter().flatten() {
            text = text.replace(root.to_string_lossy().as_ref(), "<private>");
        }
        text
    };
    let message = redact_text(error);
    let description = redact_text(description);
    let log_lines = host().view.lock().unwrap()["logs"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let redact = |value: &Value| {
        redact_text(value.as_str().unwrap_or(""))
            .chars()
            .take(768)
            .collect::<String>()
    };
    let startup_lines = host().view.lock().unwrap()["startup_logs"]
        .as_array()
        .cloned()
        .unwrap_or_default();
    let startup = startup_lines
        .iter()
        .take(20)
        .map(redact)
        .collect::<Vec<_>>();
    let _ = std::fs::write(
        paths.logs.join("tail.log"),
        log_lines
            .iter()
            .filter_map(Value::as_str)
            .collect::<Vec<_>>()
            .join("\n"),
    );
    let tail = log_lines
        .iter()
        .rev()
        .filter(|line| !line.as_str().unwrap_or("").contains("tok/s"))
        .take(12)
        .map(redact)
        .collect::<Vec<_>>();
    let payload = json!({"schema_version":1,"id":identity["id"],"created_at_utc":identity["created_at_utc"],
        "engine_version":env!("CARGO_PKG_VERSION"),"failure_kind":if session.is_some(){"runtime"}else{"startup"},"description":description,
        "engine":{"version":env!("CARGO_PKG_VERSION")},"hardware":hardware,
        "model":model,"launch":{"command":"android-app","configuration":configuration},"error":{"message":message,"chain":[]},
        "logs":{"startup":startup,"tail":tail,"speed_statistics_included":false},
        "privacy":{"prompt_or_response_included":false,"api_keys_included":false,"local_paths_redacted":true}});
    let text = infr_reports::encode_validated(infr_reports::submission::Kind::Error, &payload)?;
    let file = infr_reports::submission::write_new(
        &paths.reports,
        infr_reports::submission::Kind::Error,
        &payload,
    )?;
    Ok(json!({"path":file,"text":text,"requires_user_consent_for_upload":true}))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn mobile_ram_is_one_bounded_budget_and_does_not_use_desktop_reserve() {
        let total = 16 << 30;
        let available = 4 << 30;
        let resident = 128 << 20;
        let ordinary = mobile_budget(total, available, resident, false);
        let aggressive = mobile_budget(total, available, resident, true);
        assert!(ordinary > 2 << 30);
        assert!(aggressive > ordinary);
        assert!(aggressive < available + resident);
        assert!(mobile_budget(512 << 20, 128 << 20, 0, true) <= 512 << 20);
    }
    #[test]
    fn automatic_mobile_budget_keeps_its_origin_for_uma_planning() {
        let root = tempfile::tempdir().unwrap();
        let paths =
            RuntimePaths::new(&root.path().join("data"), &root.path().join("cache")).unwrap();
        let mut options: LoadOptions =
            serde_json::from_value(json!({"source":{"name":"model.gguf"}})).unwrap();
        let auto = resolved_config(&options, &paths).unwrap();
        assert!(matches!(
            auto.device.ram_budget,
            Some(SizeSpec::FrozenAutomaticBytes(_))
        ));
        options.ram_mib = 1024;
        options.vram_mib = 512;
        let manual = resolved_config(&options, &paths).unwrap();
        assert!(matches!(
            manual.device.ram_budget,
            Some(SizeSpec::Bytes(1073741824))
        ));
    }
    #[test]
    fn npu_prefill_rows_preserve_manual_values_and_bound_automatic_chunks() {
        let root = tempfile::tempdir().unwrap();
        let paths =
            RuntimePaths::new(&root.path().join("data"), &root.path().join("cache")).unwrap();
        let mut options: LoadOptions = serde_json::from_value(json!({
            "source":{"name":"model.gguf"}, "device":"NPU0", "context":2048
        }))
        .unwrap();
        assert_eq!(
            resolved_config(&options, &paths).unwrap().device.ubatch,
            Some(512)
        );
        options.context = 128;
        assert_eq!(
            resolved_config(&options, &paths).unwrap().device.ubatch,
            Some(128)
        );
        for rows in [64, 128, 256, 512, 1024] {
            options.ubatch = rows;
            assert_eq!(
                resolved_config(&options, &paths).unwrap().device.ubatch,
                Some(rows)
            );
        }
        options.ubatch = 1025;
        assert!(resolved_config(&options, &paths).is_err());
        options.device = "Vulkan0".into();
        assert_eq!(
            resolved_config(&options, &paths).unwrap().device.ubatch,
            Some(1025)
        );
    }
    #[test]
    fn startup_error_report_retains_model_and_configuration_without_private_paths() {
        let root = tempfile::tempdir().unwrap();
        dispatch(json!({"action":"initialize","data_root":root.path().join("data"),"cache_root":root.path().join("cache")})).unwrap();
        update_view(|view| {
            view["pending_model"] = json!({"name":"fixture.gguf","storage_bytes":1024});
            view["pending_configuration"] = json!({"configured_device":"Vulkan0"});
        });
        let external = root.path().join("external-models");
        *host().model_directory.lock().unwrap() = Some(external.clone());
        let report=dispatch(json!({"action":"error_report","description":"Load failure fixture","error":external.join("second-shard.gguf").to_string_lossy()})).unwrap();
        let decoded = infr_reports::submission::decode(report["text"].as_str().unwrap()).unwrap();
        assert_eq!(decoded.payload["failure_kind"], "startup");
        assert!(decoded.payload["error"]["message"]
            .as_str()
            .unwrap()
            .contains("<private>"));
        assert_eq!(decoded.payload["model"]["name"], "fixture.gguf");
        assert_eq!(
            decoded.payload["launch"]["configuration"]["configured_device"],
            "Vulkan0"
        );
        assert!(decoded.payload["hardware"]["ram"]["total_bytes"]
            .as_u64()
            .is_some());
    }
}
