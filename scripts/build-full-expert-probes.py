"""Build test-only specializations from production/native and existing fused kernels.

Output must be under the shared local-work root. The caller holds cpuandram.lock.
No shaders are embedded in the production binary by this script.
"""
import argparse,pathlib,subprocess,concurrent.futures,re,json,hashlib

def main():
 ap=argparse.ArgumentParser();ap.add_argument('--output',required=True);ap.add_argument('--compiler',default='C:/VulkanSDK/1.4.357.0/Bin/glslangValidator.exe');ap.add_argument('--generated',required=True);a=ap.parse_args()
 repo=pathlib.Path(__file__).resolve().parents[1];sh=repo/'crates/infr-vulkan/shaders';out=pathlib.Path(a.output).resolve();root=(repo/'local-work').resolve()
 if root not in out.parents:raise RuntimeError('output must be inside shared local-work')
 out.mkdir(parents=True,exist_ok=True);tasks=[]
 def add(name,text,defs):
  src=out/(name+'.comp');src.write_text(text,encoding='utf8');tasks.append((name,src,defs))
 def read(name):return(sh/name).read_text(encoding='utf8')
 def one(text,old,new):
  if text.count(old)!=1:raise RuntimeError('source contract changed: '+old)
  return text.replace(old,new)
 def helper(text,block,binding,uniform):
  fn=f'\nlayout(std430,binding={binding}) readonly buffer ExpertScales {{float expert_scales[];}};\nfloat expert_scale(uint row,uint slot){{uint used={uniform};float s=expert_scales[row*(used+1u)+slot];return slot==used?1.0/(1.0+exp(-s)):s;}}\n'
  return one(text,block,fn+block)
 tiled=read('gpu_owned_hit_ffn_tiled.comp');tiled=one(tiled,'binding = 3) buffer Output','binding = 4) buffer Output');tiled=helper(tiled,'#include "native_weight_addr.glsl"',3,'p.used');tiled=one(tiled,'output_values[output_base + batch + o] = total;','output_values[output_base + batch + o] = total * expert_scale(row, slot);')
 part=read('gpu_owned_hit_ffn_splitk.comp');part=one(part,'    GRID_INIT;','    if (!shared_slot) { GRID_INIT; }')
 last=one(part,'#version 460','#version 460\n#extension GL_KHR_memory_scope_semantics : require')
 last=one(last,'binding = 3) buffer Output','binding = 3) coherent buffer Output')
 last=one(last,'shared float gate_half[SPLIT_K][2];','#include "full_expert_last_reduce.glsl"\nshared float gate_half[SPLIT_K][2];')
 last=one(last,'    }\n}\n#endif','    }\n    finish_expert(assignment, row, slot);\n}\n#endif')
 reduce=read('gpu_owned_hit_ffn_splitk.comp');reduce=one(reduce,'binding = 3) buffer Output','binding = 4) buffer Output');reduce=helper(reduce,'bool fits(uint base',3,'p.used');reduce=one(reduce,'output_values[base + local_o] = total;','output_values[base + local_o] = total * expert_scale(row, slot);');reduce=one(reduce,'output_values[at] = sum;','output_values[at] = sum * expert_scale(row, slot);')
 add('reduce32',reduce,['SHARED_Q8=1','SPLITK_REDUCE=1','TREE32_REDUCE=1'])
 gu=read('gpu_owned_hit_gu_activation.comp');gu=one(gu,'    GRID_INIT;','    if (!shared_slot) { GRID_INIT; }')
 gu=one(gu,'    bool shared_slot = slot == p.used;','    bool shared_slot = slot == p.used;\n    if (p.down_tiles == 2u && shared_slot) return;')
 gu=one(gu,'ids[assignments + row]','ids[assignments + row + (p.down_tiles == 2u ? p.rows : 0u)]')
 for fmt in ['q5k','iq2s','iq3s']:
  defs=['SHARED_Q8=1','FMT_'+{'q5k':'Q5K','iq2s':'IQ2S','iq3s':'IQ3S'}[fmt]+'=1']
  if fmt!='q5k':defs+=['DOWN_IQ4NL=1','USE_GRID=1']
  for local in [128,256,512,1024]:add(f'tiled-{fmt}-l{local}',tiled,defs+[f'LOCAL_SIZE={local}'])
  for chunk in [32,64,128]:add(f'partial-{fmt}-b{chunk}',part,defs+[f'SPLIT_K={chunk}'])
  for chunk in [32,64,128]:
   for tile in [0,16,32,64,128]:add(f'last-{fmt}-b{chunk}-t{tile}',last,defs+[f'SPLIT_K={chunk}',f'LAST_TILE={tile}'])
  for local in [64,128,256]:
   for nr in [1,2,4,8]:add(f'guact-{fmt}-l{local}-n{nr}',gu,defs+[f'LOCAL={local}',f'NR={nr}'])
  if fmt!='q5k':
   bufdefs=[x for x in defs if x!='USE_GRID=1']+[('IQ2_GRID_BUFFER'if fmt=='iq2s'else'IQ3_GRID_BUFFER')+'=1']
   for local in [64,128]:
    for nr in [2,4,8]:add(f'guact-{fmt}-l{local}-n{nr}-buffer',gu,bufdefs+[f'LOCAL={local}',f'NR={nr}'])
 for fmt,macro in [('q5k','Q5K'),('iq4nl','IQ4NL')]:
  for tree in [False,True]:
   text=read('native_gemv_id_multi.comp'if tree else'native_gemv_id_multi_sg.comp')
   text=one(text,'#version 460','#version 460\n#extension GL_GOOGLE_include_directive : require')
   text=one(text,'layout(binding = 4) buffer YB','layout(binding = 5) buffer YB');text=helper(text,'void main()',4,'pc.routed_used')
   val='tot'if tree else'sum';text=one(text,f'y_buf[slot_global * pc.out_f + o] = {val};',f'y_buf[slot_global * pc.out_f + o] = {val} * expert_scale(row,slot);')
   for nr in [1,2,4,8]:add(f'down-{fmt}-'+('tree'if tree else'sg')+f'-n{nr}',text,[f'FMT_{macro}=1','SHARED_Q8=1','PAGED=1',f'NR={nr}'])
  for local in [32,64,128]:
   for nr in [1,2,4,8]:add(f'misssum-{fmt}-l{local}-n{nr}',read('full_expert_miss_down_sum.comp'),[f'FMT_{macro}=1',f'LOCAL={local}',f'NR={nr}'])
 add('sum',read('full_expert_sum.comp'),[])
 def build(t):
  name,src,defs=t;dst=out/(name+'.spv');cmd=[a.compiler,'-V','--target-env','vulkan1.2','-S','comp','-I'+str(sh),'-I'+a.generated,'-DINFR_MAX_DECODE_ROWS=8']+['-D'+d for d in defs]+['-o',str(dst),str(src)]
  p=subprocess.run(cmd,capture_output=True,text=True,encoding='utf8',errors='replace');(out/(name+'.log')).write_text(p.stdout+p.stderr,encoding='utf8')
  if p.returncode:raise RuntimeError(name+': '+p.stdout+p.stderr)
  return dict(name=name,defines=defs,sha256=hashlib.sha256(dst.read_bytes()).hexdigest(),command=cmd)
 with concurrent.futures.ThreadPoolExecutor(max_workers=2)as pool:records=list(pool.map(build,tasks))
 (out/'shaders.json').write_text(json.dumps(records,indent=2),encoding='utf8');print('SPV_BUILT',len(records),out,flush=True)
if __name__=='__main__':main()
