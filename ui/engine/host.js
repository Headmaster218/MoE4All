'use strict';
// Thin hosts inject EngineNativeHost with request(command, payload), subscribe(listener), preview=false.
// The browser preview never opens the inference API, downloads weights or submits a report.
(function(){
 if(window.EngineNativeHost){window.EngineHost=window.EngineNativeHost;return;}
 if(location.protocol!=='file:'&&new URLSearchParams(location.search).get('preview')!=='1'){
 window.EngineHost={preview:false,subscribe(){return()=>{};},async request(){throw Error('未连接原生宿主。浏览器预览请显式使用 ?preview=1。 / Native host is not connected. Use ?preview=1 for an explicit browser preview.');}};return;
 }
 const listeners=new Set(),timers=new Set();let generation=0,chatGeneration=0,transferTimer=null;
 const state={phase:'idle',progress:0,progressText:'',logs:[],rows:[],requests:[],report:null,download:null};
 const copy=value=>JSON.parse(JSON.stringify(value));
 const emit=(type,extra={})=>{for(const listener of listeners)listener({type,...copy(extra)});};
 const status=()=>emit('state',{state});
 const later=(fn,ms)=>{const id=setTimeout(()=>{timers.delete(id);fn();},ms);timers.add(id);return id;};
 const pause=ms=>new Promise(resolve=>later(resolve,ms));
 const store={get(){try{return JSON.parse(localStorage.getItem('moe4all.engine.shared-ui.preview.v1')||'{}');}catch{return{};}},set(value){try{localStorage.setItem('moe4all.engine.shared-ui.preview.v1',JSON.stringify(value));}catch{}}};
 let saved=store.get();
 function savePreferences(config){const safe=copy(config);delete safe.server_api_key;delete safe.api_key;delete safe.last_command;saved={...saved,config:safe};store.set(saved);}
 async function start(config){const own=++generation;state.phase='loading';state.progress=0;state.rows=[];state.report=null;state.logs=[];state.config=copy(config);status();const steps=['检查模型与运行配置 / Checking configuration','准备计算设备 / Preparing compute device','准备权重与运行资源 / Preparing model resources','准备完成 / Ready'];for(let i=0;i<steps.length;i++){await pause(350);if(own!==generation)return;state.progress=(i+1)/steps.length;state.progressText=steps[i];state.logs.push(steps[i]);status();}state.phase='ready';savePreferences(config);status();}
 async function chat(payload){const own=++chatGeneration;emit('chat',{id:payload.id,content:'',reasoning:payload.thinking?'先确定问题的重点，再组织清晰的回答。 / Identify the main point before composing a clear answer.':'',done:false});const answer=payload.language==='en'?'This is an interactive preview of the shared Engine interface.\n\n### One interface, every device\n\n- Chat, API and Benchmark follow the Windows workflow.\n- Settings are retained when you change tasks.\n- The conversation scrolls independently while the composer stays visible.\n\nYou can resize the window, rotate the phone preview, or open the keyboard to try the layout.':'这是共享 Engine 界面的交互演示。\n\n### 同一套界面，不同设备\n\n- **对话、API、Benchmark** 沿用 Windows 的操作流程。\n- 切换用途时保留已选模型和配置。\n- 对话独立滚动，输入区始终留在屏幕内。\n\n你可以缩放窗口、切换手机横竖屏，或者弹出键盘，看看不同尺寸下的操作体验。';for(let n=0;n<answer.length;n+=10){await pause(45);if(own!==chatGeneration)return;emit('chat',{id:payload.id,content:answer.slice(0,n+10),done:n+10>=answer.length,tokens:Math.min(160,Math.round((n+10)/2)),rate:42.6,preview:true});}}
 function benchmarkJobs(config,sequence){const out=[];if(config.bench_kind==='manual'){for(let rep=0;rep<Math.max(1,Number(config.reps)||1);rep++)for(const step of sequence){if(step.kind!=='decode')out.push({context:step.prompt,workload:'Prefill',rep});if(step.kind!=='prefill')for(let lane=1;lane<=step.parallel;lane++)out.push({context:step.depth||step.prompt||0,workload:'Decode x'+lane,rep,mixed:step.kind==='mixed'});}return out;}const contexts=config.bench_kind==='quick'?[6144]:config.bench_kind==='standard'?[6144,30720]:[6144,30720,153600];for(const context of contexts){out.push({context,workload:'Prefill'});for(let lane=1;lane<=Number(config.bench_parallel);lane++)out.push({context,workload:'Decode x'+lane});}return out;}
 async function benchmark(payload){const own=++generation,jobs=benchmarkJobs(payload.config,payload.sequence);state.phase='benchmarking';state.rows=[];state.report=null;status();for(let i=0;i<jobs.length;i++){const job=jobs[i];state.progress=i/jobs.length;state.progressText=(job.context>=1024?Math.round(job.context/1024)+'K':job.context)+' · '+job.workload;status();await pause(520);if(own!==generation)return;const lane=Number(job.workload.split('x')[1])||1;const base=job.workload==='Prefill'?(job.context>100000?1200:3000):(job.context>100000?63:job.context>10000?120:150)*Math.pow(lane,.43);state.rows.push({...job,first:job.workload==='Prefill'?null:base*.98,middle:job.workload==='Prefill'?null:base,last:job.workload==='Prefill'?null:base*1.02,overall:base,status:'complete',preview:true});state.logs.push('Preview row: '+state.progressText);status();}state.phase='ready';state.progress=1;state.progressText='complete';state.report={id:'PREVIEW-'+Date.now().toString(36),kind:'benchmark',rows:copy(state.rows),model:payload.config.model,preview:true,mixed:payload.config.bench_kind==='manual'&&payload.sequence.some(step=>step.kind==='mixed'),created:new Date().toISOString()};status();emit('benchmark_complete',{report:state.report});}
 function downloadTick(){const d=state.download;if(!d||d.status!=='running')return;d.progress=Math.min(1,d.progress+.065);if(d.progress>=1)d.status='complete';status();if(d.status==='running')transferTimer=later(downloadTick,250);}
 window.EngineHost={preview:true,subscribe(fn){listeners.add(fn);return()=>listeners.delete(fn);},async request(command,payload={}){switch(command){
 case 'bootstrap':return{config:{...EngineSchema.defaults,...saved.config},history:saved.history||[],version:'1.4.0',capabilities:{llm:true,vision:true,embedding:true,transcription:true,speech:true},devices:[{value:'',label:'自动选择 / Automatic'},{value:'Vulkan0',label:'Vulkan0 · 示例 GPU / Example GPU'},{value:'cpu',label:'CPU'}],state:copy(state)};
 case 'reminder_response':return true;
 case 'save':savePreferences(payload.config);if(payload.history)saved.history=copy(payload.history);store.set(saved);return true;
 case 'start':void start(payload.config);return true;
 case 'stop':generation++;chatGeneration++;state.phase='idle';state.progress=0;state.progressText='';status();return true;
 case 'cancel':generation++;state.phase='ready';state.progressText='cancelled';if(state.rows.length)state.report={id:'PREVIEW-PARTIAL-'+Date.now().toString(36),kind:'benchmark',rows:copy(state.rows),preview:true,partial:true,model:state.config?.model||'',created:new Date().toISOString()};status();return true;
 case 'chat':void chat(payload);return true;
 case 'chat_cancel':chatGeneration++;emit('chat_cancelled');return true;
 case 'benchmark':void benchmark(payload);return true;
 case 'download':if(state.download?.status==='running')throw Error('已有下载任务 / Another download is running');state.download={id:payload.item.Id,name:payload.item.Name,progress:0,status:'running',target:payload.target,primary:payload.item.Primary};status();downloadTick();return true;
 case 'download_pause':if(transferTimer){clearTimeout(transferTimer);timers.delete(transferTimer);transferTimer=null;}if(state.download)state.download.status='paused';status();return true;
 case 'download_resume':if(state.download&&state.download.status!=='running'){state.download.status='running';downloadTick();}return true;
 case 'download_cancel':if(transferTimer){clearTimeout(transferTimer);timers.delete(transferTimer);}if(state.download)state.download.status='cancelled';status();return true;
 case 'submit':await pause(500);return{state:'preview_complete',id:payload.report.id,preview:true};
 case 'update':await pause(300);return{current:'1.4.0',latest:'1.4.1-preview',preview:true,notes_url:'https://github.com/Headmaster218/MoE4All/releases'};
 default:throw Error('当前外壳尚未提供此功能 / This host does not provide '+command);
 }}};
})();
