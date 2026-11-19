/* Lightweight bridge regression: no browser, native inference or phone needed. */
const assert=require('node:assert/strict');
const fs=require('node:fs');
const path=require('node:path');
const vm=require('node:vm');
const root=path.resolve(__dirname,'..');

async function fixture({vulkan=true,npu=true,failLoad=false}={}){
  const calls=[],loads=[];
  const context={console,Map,Set,Date,Math,Promise,JSON,setTimeout,clearTimeout,
    setInterval:()=>1,clearInterval:()=>{},document:{addEventListener(){},hidden:false}};
  context.window=context;
  context.Android={post(id,text){
    const request=JSON.parse(text);calls.push(request);
    Promise.resolve().then(()=>{
      let result;
      switch(request.type){
        case 'bootstrap':result={version:{engine_version:'1.4.0'},preferences:{launch_mode:'chat',server_parallel:'4'},capabilities:{npu:true},model:{uri:'content://fixture/model',name:'model.gguf'}};break;
        case 'foundation':if(!vulkan)throw Error('No Vulkan loader');result=[{index:0,name:'Adreno fixture'}];break;
        case 'download_status':result={};break;
        case 'upload_status':result={reports:[]};break;
        case 'native':
          if(request.request.action==='npu_diagnostics')result={available:npu,session_opened:false,devices:npu?[{value:'NPU0',label:'HTP0 · Qualcomm NPU'}]:[]};
          else if(request.request.action==='load'){loads.push(request.request.options);if(failLoad)throw Error('NPU preparation failed');result={id:'load-fixture'};}
          else result={phase:'idle',jobs:[],benchmark:{rows:[]}};
          break;
        default:result={};
      }
      context.nativeEvent('reply',[id,{ok:true,result}]);
    }).catch(error=>context.nativeEvent('reply',[id,{ok:false,error:error.message}]));
  }};
  vm.createContext(context);
  vm.runInContext(fs.readFileSync(path.join(root,'ui/engine/schema.js'),'utf8'),context);
  vm.runInContext(fs.readFileSync(path.join(root,'android/app/src/main/assets/android-host.js'),'utf8'),context);
  const host=context.EngineNativeHost,boot=await host.request('bootstrap');
  return {host,boot,calls,loads};
}

(async()=>{
  let f=await fixture();await f.host.request('start',{config:f.boot.config});assert.equal(f.loads[0].device,'Vulkan0');assert.equal(f.loads[0].parallel,4);
  f=await fixture({vulkan:false});assert.equal(f.boot.capabilities.default_device,'NPU0');assert.ok(f.boot.devices.some(d=>d.value==='NPU0'));
  await f.host.request('start',{config:f.boot.config});assert.equal(f.loads[0].device,'NPU0');assert.equal(f.loads[0].parallel,1);
  assert.ok(f.calls.filter(c=>c.type==='native'&&c.request.action==='npu_diagnostics').every(c=>!c.request.smoke));
  await f.host.request('npu_diagnostics');assert.equal(f.calls.at(-1).request.smoke,true);
  f=await fixture({vulkan:false,npu:false});await f.host.request('start',{config:f.boot.config});assert.equal(f.loads[0].device,'cpu');
  f=await fixture({failLoad:true});await assert.rejects(f.host.request('start',{config:{...f.boot.config,device:'NPU0'}}),/NPU preparation failed/);assert.equal(f.loads.length,1);assert.equal(f.loads[0].device,'NPU0');
  for(const mode of ['server','benchmark']){
    f=await fixture();await assert.rejects(f.host.request('start',{config:{...f.boot.config,device:'NPU0',launch_mode:mode,server_parallel:'2',bench_parallel:'2'}}),/one session/);assert.equal(f.loads.length,0);
  }
  console.log('PASS: independent discovery, automatic initial placement, single-session limits, explicit diagnostic and no runtime fallback');
})().catch(error=>{console.error(error);process.exitCode=1;});
