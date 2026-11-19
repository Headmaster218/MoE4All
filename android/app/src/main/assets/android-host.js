'use strict';
// Android supplies handles and task lifetimes; the shared UI never reads model bytes.
(function () {
  if (!window.Android || typeof Android.post !== 'function') return;
  const prefix = Date.now().toString(36) + '-' + Math.random().toString(36).slice(2);
  const pending = new Map(), listeners = new Set(), sources = new Map();
  const mobileRepo='https://huggingface.co/unsloth/Qwen3.5-2B-GGUF';
  const catalogue=[
    {Id:'qwen35-2b-mobile',Kind:'llm',Name:'Qwen3.5-2B-Q4_K_M',InfoUrl:mobileRepo,Primary:'Qwen3.5-2B-Q4_K_M.gguf',Files:[{Url:mobileRepo+'/resolve/main/Qwen3.5-2B-Q4_K_M.gguf?download=true',RelativePath:'Qwen3.5-2B-Q4_K_M.gguf',Bytes:1280835840}]},
    {Id:'qwen35-2b-vision-mobile',Kind:'vision',Name:'Qwen3.5-2B · mmproj-F16',InfoUrl:mobileRepo,Primary:'mmproj-F16.gguf',Files:[{Url:mobileRepo+'/resolve/main/mmproj-F16.gguf?download=true',RelativePath:'mmproj-F16.gguf',Bytes:668227264}]},
    ...EngineSchema.catalog
  ];
  let sequence = 0, polling = false, initialized = false, config = {}, history = [];
  let startPending = null, chat = null, benchmark = null, completedBenchmark = null, nativeView = {}, transfer = null;
  let capabilities = {}, lastState = '', lastChat = '', pollTimer = null, engineVersion = '', startFailure = '';
  const emit = event => { for (const listener of listeners) listener(event); };
  const call = (type, body = {}) => new Promise((resolve, reject) => {
    const id = prefix + ':' + (++sequence);
    pending.set(id, { resolve, reject });
    try { Android.post(id, JSON.stringify({ type, ...body })); }
    catch (error) { pending.delete(id); reject(error); }
  });
  const native = (action, body = {}) => call('native', { request: { action, ...body } });
  const pause = ms => new Promise(resolve => setTimeout(resolve, ms));
  const nameOf = ref => sources.get(ref)?.name || decodeName(ref);
  function decodeName(ref) { try { return decodeURIComponent(String(ref || '').replace(/\\/g, '/').split('/').pop()).replace(/^primary:/, ''); } catch { return String(ref || ''); } }
  function register(source) { if (source?.uri) sources.set(source.uri, source); }
  function source(ref) {
    if (!ref) throw Error('请选择模型文件 / Choose a model file');
    const found = sources.get(ref);
    if (found) return { uri: found.uri, name: found.name };
    if (/^(content|file):/.test(ref)) return { uri: ref, name: nameOf(ref) };
    throw Error('Android 请通过系统文件选择器选择文件，不能直接使用电脑路径。 / On Android, choose the file with the system picker.');
  }
  function migrate(data) {
    const old = data.preferences || {};
    const next = { ...EngineSchema.defaults, ...old };
    if (!old.launch_mode) {
      Object.assign(next, { device: old.device || '', context: old.context || '',
        server_parallel: old.parallel || '1', setup_mode: old.profile || 'conservative',
        max_new: old.maxTokens || String(data.capabilities?.max_new_tokens || 32768),
        think_mode: old.thinking === 'off' ? 'no-think' : 'default',
        server_addr: old.address || '127.0.0.1:8080' });
    }
    for (const item of data.models || []) register(item);
    for (const [key, item] of Object.entries(data.selected_sources || {})) { register(item); if (item.uri) next[key] = item.uri; }
    register(data.model);
    if (!next.model && data.model?.uri) next.model = data.model.uri;
    history = (data.models || []).map(item => item.uri);
    delete next.server_api_key; delete next.apiKey;
    return next;
  }
  window.nativeEvent = (type, value) => {
    if (type === 'reply') {
      const callback = pending.get(value[0]); if (!callback) return;
      pending.delete(value[0]);
      value[1].ok ? callback.resolve(value[1].result) : callback.reject(Error(value[1].error));
    } else if (type === 'model_selected') {
      register(value.model); const key = value.key || 'model';
      if (value.model?.uri) { config[key] = value.model.uri; emit({ type: 'configuration', values: { [key]: value.model.uri } }); }
    } else if (type === 'model_selection_error') emit({ type: 'notice', message: String(value) });
    else if (type === 'keyboard') emit({ type: 'keyboard', visible: !!value });
    else if (type === 'theme') emit({ type: 'theme', theme: value });
    else if (type === 'notice') emit({ type: 'notice', message: String(value) });
    else if (type === 'upload') emit({ type: 'upload', upload: value });
    else if (type === 'download') { transfer = value; publish(); }
  };
  function downloadView() {
    if (!transfer || !transfer.state) return null;
    if (transfer.model) register(transfer.model);
    const item = catalogue.find(item => (item.Files || []).some(file => String(file.RelativePath).replace(/\\/g, '/').split('/').pop() === transfer.name));
    return { id: item?.Id || transfer.id || transfer.name, name: transfer.name,
      progress: transfer.total > 0 ? transfer.bytes / transfer.total : transfer.state === 'complete' ? 1 : 0,
      status: transfer.state === 'complete' ? 'complete' : transfer.state === 'pausing' ? 'paused' : transfer.state,
      error: transfer.error || '', target: transfer.target || 'model', primary: item?.Primary,
      model: transfer.model || null, bytes: transfer.bytes || 0, total: transfer.total || 0 };
  }
  function reportRef(path, details = {}) {
    return { path, id: details.id || path.split('/').pop().replace(/\.(m4b|m4e)$/, ''),
      kind: details.kind || (path.endsWith('.m4e') ? 'error' : 'benchmark'), model: config.model,
      preview: false, ...details };
  }
  function publish() {
    if (!initialized) return;
    const view = nativeView, jobs = view.jobs || [], latestLoad = jobs.slice().reverse().find(job => job.kind === 'load');
    let phase = view.phase || 'idle';
    if(startFailure)phase='failed';
    if (startPending && phase === 'ready') phase = 'loading';
    const failure = startFailure || (latestLoad?.status === 'failed' ? latestLoad.error : view.error);
    const bench = view.benchmark || {};
    let progress = bench.progress || (view.logs || []).at(-1) || '', ratio = phase === 'ready' ? 1 : null, detailText = '';
    if(phase==='benchmarking'){
      const pre=/^prefill_(\d+)$/.exec(bench.progress||''),decode=/^decode_(\d+)_x(\d+)_(\d+)$/.exec(bench.progress||'');
      if(pre){const done=Number(bench.prefill_done||0),target=Number(pre[1]);ratio=Math.min(1,done/Math.max(1,target));progress=Math.round(target/1024)+'K · Prefill';detailText=done+' / '+target+' tokens';}
      else if(decode){const done=(bench.lane_tokens||[]).reduce((sum,n)=>sum+Number(n),0),target=Number(bench.decode_target||0);ratio=target>0?Math.min(1,done/target):null;progress=Math.round(Number(decode[1])/1024)+'K · Decode x'+decode[2];detailText=done+' / '+target+' tokens';}
    }
    const state = { ...view, phase, progress: ratio, detailText,
      progressText: phase === 'loading' ? ((view.logs || []).at(-1) || '正在准备模型 / Preparing model') : progress,
      rows: benchmark?.rows?.length ? benchmark.rows.concat(bench.rows || []) : completedBenchmark?.rows || bench.rows || [],
      report: bench.report_path ? reportRef(bench.report_path) : null,
      error: failure || null, download: downloadView() };
    const serialized = JSON.stringify(state);
    if (serialized !== lastState) { lastState = serialized; emit({ type: 'state', state }); }
  }
  async function processJobs() {
    const jobs = nativeView.jobs || [];
    if (startPending && nativeView.phase === 'ready' && jobs.some(job => job.kind === 'load' && job.status === 'complete')) {
      const current = startPending; startPending = null;
      try { if (current.mode === 'server') await native('server_start', { address: current.server_addr, api_key: current.server_auth ? current.server_api_key : '' }); }
      catch (error) { startFailure=error.message; emit({ type: 'error', message: error.message }); }
    }
    if (chat) {
      const job = jobs.find(job => job.id === chat.job);
      if (job) {
        const row = (nativeView.requests || []).at(-1), key = JSON.stringify(job);
        if (key !== lastChat) { lastChat = key; emit({ type: 'chat', id: chat.id, content: job.content || '', reasoning: job.reasoning || '',
          tokens: row?.tokens || job.result?.completion_tokens || 0, rate: row?.tokens_per_second || 0, done: job.status !== 'running', preview: false }); }
        if (job.status !== 'running') {
          if (job.status === 'failed') emit({ type: 'notice', message: job.error });
          chat.messages.push({ role: 'assistant', content: job.content || '', reasoning_content: job.reasoning || '' });
          conversation = chat.messages; chat = null;
        }
      }
    }
    if (benchmark) {
      const current = benchmark, job = jobs.find(job => job.id === current.job);
      if (job && job.status !== 'running') {
        current.rows.push(...(nativeView.benchmark?.rows || []));
        if (job.result?.path) current.paths.push(job.result.path);
        if (job.status === 'failed') current.failures.push(job.error || 'Benchmark failed');
        if (!current.cancelled && current.plans.length) { await nextBenchmark(); return; }
        benchmark = null;
        completedBenchmark = { rows: current.rows };
        nativeView.benchmark = { ...nativeView.benchmark, rows: current.rows, progress: current.cancelled ? 'cancelled' : 'complete' };
        const path = current.paths.at(-1);
        if (path) {
          const details = await call('save_report', { path });
          const report = reportRef(path, details); report.mixed = current.mixed; report.paths = current.paths;
          emit({ type: 'benchmark_complete', report });
        } else if (current.failures.length) emit({ type: 'notice', message: current.failures.join('\n') });
      }
    }
  }
  let conversation = [];
  async function poll() {
    if (!initialized || polling || document.hidden) return;
    polling = true;
    try { nativeView = await native('status'); await processJobs(); publish(); }
    catch (error) { emit({ type: 'notice', message: error.message }); }
    finally { polling = false; }
  }
  async function waitIdle() {
    for (let i = 0; i < 300; i++) { nativeView = await native('status'); publish(); if (nativeView.phase === 'idle') return; await pause(100); }
    throw Error('等待引擎停止超时；请保留日志。 / Engine stop timed out; retain the logs.');
  }
  function integer(value, fallback) { if (value === '' || value == null) return fallback; const n = Number(value); if (!Number.isInteger(n) || n < 0) throw Error('请输入有效整数 / Enter a valid integer'); return n; }
  function planList(cfg, steps) {
    if (cfg.bench_kind !== 'manual') return [{ profile: cfg.bench_kind, parallel: integer(cfg.bench_parallel, 1), decode_tokens: 1024, warmup_tokens: 512, prefill_warmup_tokens: 256, repetitions: 1 }];
    const plans = [];
    for (let rep = 0; rep < integer(cfg.reps, 1); rep++) for (const step of steps) {
      if (step.depthMode === 'synthetic' && !capabilities.synthetic_benchmark) throw Error('此 Android 构建尚不支持 synthetic KV；请选择真实上下文。 / Synthetic KV is unavailable in this Android build; select real context.');
      plans.push({ profile: 'manual', parallel: step.parallel || 1, contexts: [step.kind === 'prefill' ? step.prompt : (step.depth || step.prompt || 1)],
        decode_tokens: step.kind === 'prefill' ? 3 : step.tokens, warmup_tokens: step.kind === 'prefill' ? 0 : 512,
        prefill_warmup_tokens: 256, prefill_only: step.kind === 'prefill', repetitions: 1 });
    }
    return plans;
  }
  async function nextBenchmark() {
    const current = benchmark, plan = current.plans.shift();
    const job = await native('benchmark', { plan }); current.job = job.id;
  }
  async function bootstrap() {
    const data = await call('bootstrap'); config = migrate(data); capabilities = data.capabilities || {}; engineVersion = data.version.engine_version;
    let devices=[];
    try {devices=await call('foundation', { request: { operation: 'devices' } });}
    catch(error){capabilities.vulkan_discovery_error=error.message;}
    const devicesUi = [{ value: '', label: '自动选择 / Automatic' }, ...(devices || []).map(device => ({ value: 'Vulkan' + device.index, label: device.name + ' · Vulkan' + device.index })), { value: 'cpu', label: 'CPU' }];
    if(capabilities.npu){
      try {const probe=await native('npu_diagnostics');capabilities.npu_diagnostics=probe;devicesUi.push(...(probe.devices||[]));}
      catch(error){capabilities.npu_diagnostics={available:false,error:error.message};}
    }
    capabilities.default_device=devices.length?'Vulkan'+devices[0].index:capabilities.npu_diagnostics?.available?'NPU0':'cpu';
    nativeView = await native('status'); transfer = await call('download_status'); initialized = true;
    await call('ui_ready');
    clearInterval(pollTimer); pollTimer = setInterval(poll, 500);
    const supported = ['device','setup_mode','context','think_mode','reasoning_effort','max_new','configure_sampling','temperature','top_k','top_p','seed','ubatch','threads','kv_preset','server_addr','server_parallel','server_auth','server_api_key','server_session_cache','session_cache_max','session_idle_secs','session_cache_ttl_hours','vision_idle_timeout','embedding_idle_timeout','transcription_threads','transcription_idle_timeout','speech_threads','speech_idle_timeout','speech_max_output_seconds',...EngineSchema.fields.filter(f=>f.page==='reports').map(f=>f.key)];
    if(capabilities.manual_overrides)supported.push('configure_memory','ram_budget','vram_budget');
    return { config, history, version: data.version.engine_version, capabilities, devices: devicesUi, catalogue, network: data.network || {addresses:[]},
      state: { ...nativeView, rows: nativeView.benchmark?.rows || [], download: downloadView() }, reminder: data.reminder,
      pending: ((await call('upload_status')).reports || []).map(item=>reportRef(item.path)), supported_fields:supported, platform: 'android' };
  }
  document.addEventListener('visibilitychange', () => { if (!document.hidden) { poll(); call('upload_status').then(upload => emit({ type: 'upload', upload })).catch(() => {}); } });
  window.EngineNativeHost = {
    preview: false, platform: 'android', prefersFilePicker: true, supportsGithubCli:false, supportsChatImages:false, displayName: nameOf,
    subscribe(listener) { listeners.add(listener); return () => listeners.delete(listener); },
    async request(command, payload = {}) {
      switch (command) {
        case 'bootstrap': return bootstrap();
        case 'network_info': return call('network_info');
        case 'npu_diagnostics': return native('npu_diagnostics',{smoke:true});
        case 'save': { config = { ...payload.config }; const safe = { ...config }; delete safe.server_api_key; await call('save_preferences', { value: safe }); return true; }
        case 'pick_file': { if(payload.directory||payload.key==='speech_lexicon')return call('pick_directory',{key:payload.key});const chosen = await call('pick_model', { key: payload.key }); register(chosen); return chosen; }
        case 'pick_directory': return call('pick_directory', { key: payload.key || 'download_dir' });
        case 'start': {
          config = { ...payload.config }; conversation = []; lastChat = ''; startFailure='';
          const selectedDevice=config.device||capabilities.default_device||'Vulkan0';
          const isBench = config.launch_mode === 'benchmark', needsLlm = config.launch_mode !== 'server' || config.server_llm_enabled;
          const manualDepth = Math.max(1, ...(payload.sequence || []).map(step => Number(step.depth || step.prompt || 1) + Number(step.tokens || 0)));
          const context = isBench ? Math.ceil(((config.bench_kind === 'quick' ? 6144 : config.bench_kind === 'standard' ? 30720 : config.bench_kind === 'full' ? 153600 : manualDepth) + 512 + 1024 + 256) / 1024) * 1024 : integer(config.context, 8192);
          const parallel = selectedDevice.startsWith('NPU')&&config.launch_mode==='chat'?1:isBench ? integer(config.bench_parallel, 1) : integer(config.server_parallel, 1);
          if(selectedDevice.startsWith('NPU')&&parallel!==1)throw Error('NPU 当前支持单会话，请将槽位或 Benchmark 并发设为 1 / NPU currently supports one session; select one slot');
          const modules = {};
          for (const [flag, key, name] of [['server_vision', 'vision_projector', 'vision'], ['server_embedding', 'embedding_model', 'embedding'], ['server_transcription', 'transcription_model', 'transcription'], ['server_speech', 'speech_model', 'speech']]) {
            if (config.launch_mode === 'server' && config[flag] && (name !== 'vision' || needsLlm)) {
              if (!capabilities[name]) throw Error('当前 Android 构建尚未接入 ' + name + ' / Not available in this Android build');
              modules[name] = source(config[key]);
            }
          }
          const options = { ...(needsLlm ? { source: source(config.model) } : {}), llm_enabled: needsLlm,
            device: selectedDevice, context, parallel, aggressive: config.setup_mode === 'aggressive',
            ubatch: config.setup_mode === 'manual' ? integer(config.ubatch, 0) : 0, threads: integer(config.threads, 4),
            ram_mib: 0, vram_mib: 0, no_think: config.think_mode === 'no-think',
            reasoning_effort: config.reasoning_effort === 'default' ? null : config.reasoning_effort,
            kv_type: config.kv_preset === 'q8' ? 'q8_0' : config.kv_preset === 'f16' ? 'f16' : 'auto', modules,
            module_options: { ...config } };
          delete options.module_options.server_api_key;
          startPending = { ...config, mode: config.launch_mode };
          try { const result = await native('load', { options }); nativeView = await native('status'); publish(); return result; }
          catch (error) { startPending = null; throw error; }
        }
        case 'stop': startPending = null; startFailure=''; if (benchmark) benchmark.cancelled = true; await native('unload'); await waitIdle(); await call('release_service'); return true;
        case 'chat': {
          if (payload.attachment) throw Error('请通过 API 发送图片 / Use the API for image input');
          if (chat) throw Error('请先等待当前回复结束 / Wait for the current reply');
          const messages = conversation.concat({ role: 'user', content: payload.text });
          const result = await native('chat', { messages, max_tokens: integer(config.max_new, capabilities.max_new_tokens || 32768),
            temperature: config.configure_sampling && config.temperature !== '' ? Number(config.temperature) : null,
            top_k: config.configure_sampling && config.top_k !== '' ? integer(config.top_k, 0) : null,
            top_p: config.configure_sampling && config.top_p !== '' ? Number(config.top_p) : null,
            seed: config.configure_sampling && config.seed !== '' ? integer(config.seed, 0) : null });
          chat = { job: result.id, id: payload.id, messages }; return true;
        }
        case 'chat_cancel': if (chat) await native('cancel', { id: chat.job }); return true;
        case 'benchmark': { const plans = planList(payload.config, payload.sequence || []); completedBenchmark=null; benchmark = { plans, rows: [], paths: [], failures: [], cancelled: false, mixed: (payload.sequence || []).some(step => step.kind === 'mixed') }; try{await nextBenchmark();}catch(error){benchmark=null;throw error;} return true; }
        case 'cancel': if (benchmark) benchmark.cancelled = true; await native('cancel', benchmark?.job ? { id: benchmark.job } : {}); return true;
        case 'download': { if (payload.item.Files.length !== 1) throw Error('分片模型请使用来源页面下载，再多选导入所有分片。 / Download all shards from the source page, then import them together.'); const file = payload.item.Files[0],target=({llm:'model',vision:'vision_projector',embedding:'embedding_model',audio:'transcription_model',speech:'speech_model'})[payload.item.Kind]||payload.target; return call('download', { name: String(file.RelativePath).replace(/\\/g, '/').split('/').pop(), url: file.Url, target, destination: config.download_dir || '' }); }
        case 'download_pause': return call('download_pause');
        case 'download_resume': return call('download_resume');
        case 'download_cancel': return call('download_cancel');
        case 'create_error_report': { const result = await native('error_report', { description: payload.description }); const details = await call('save_report', { path: result.path }); return reportRef(result.path, { ...details, description: payload.description }); }
        case 'submit': {
          if (!payload.confirmed) throw Error('需要确认公开提交 / Public consent required');
          if (payload.channel === 'github_cli') throw Error('Android 不使用 gh CLI / Android uses the GitHub web flow');
          if (payload.report?.path) await call('select_report', { path: payload.report.path });
          if (payload.channel === 'github_web') return call('github', { confirmed: true });
          return call('upload', { confirmed: true });
        }
        case 'upload_status': return call('upload_status');
        case 'receipt': return call('receipt');
        case 'share_report': if (payload.report?.path) await call('select_report', { path: payload.report.path }); return call('share_report');
        case 'copy': return call('copy', { text: payload.text });
        case 'open': return call('open', { url: payload.url });
        case 'export_config': return call('export_config', { text: payload.text });
        case 'new_chat': conversation = []; return true;
        case 'reminder_response': return call(payload.choice === 'later' ? 'remind_later' : 'reminder_shown', { version: engineVersion });
        case 'open_report_directory': return call('share_report');
        case 'update': return call('check_update');
        case 'update_defer': return call('defer_update', { days: payload.days || 0 });
        case 'install_update': return call('open', { url: 'https://github.com/Headmaster218/MoE4All/releases' });
        default: throw Error('Android 尚未实现此操作 / Unsupported Android command: ' + command);
      }
    }
  };
})();
