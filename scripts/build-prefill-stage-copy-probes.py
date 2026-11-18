"""Build unit-only Prefill CU/vertex copies from the production payload shader."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--output-dir', type=Path, required=True)
a = p.parse_args()
root = Path(os.environ.get('MOE4ALL_WORK_ROOT', 'D:/AIinfr/infr/local-work')).resolve()
out = a.output_dir.resolve()
if not out.is_relative_to(root):
    p.error('output must be under shared local-work')
out.mkdir(parents=True, exist_ok=True)
source = Path(__file__).resolve().parents[1]/'crates/infr-vulkan/shaders/moe_prefill_copy.comp'
base = source.read_text(encoding='utf8')
assert base.count('layout(local_size_x=256) in;') == 1
vertex = base.replace('layout(local_size_x=256) in;', 'layout(push_constant) uniform Params { uint threads; } p;')
vertex = vertex.replace('void main(){', 'void main(){\n gl_Position=vec4(0,0,0,1); gl_PointSize=1.;')
old = 'uint lane=gl_GlobalInvocationID.x,stride=gl_NumWorkGroups.x*gl_WorkGroupSize.x;'
assert vertex.count(old) == 1
vertex = vertex.replace(old, 'uint lane=uint(gl_VertexIndex),stride=p.threads;')
selector = '''#version 450
layout(local_size_x=32) in;
layout(binding=0) readonly buffer Work {uint work[];};
layout(binding=1) readonly buffer Rows {uint rows[];};
layout(binding=2) buffer Args {uint args[];};
void main(){
 if(gl_LocalInvocationIndex!=0u)return;
 for(uint i=0u;i<12u;i++)args[i]=0u;
 bool has_work=work[0]==1u&&work[1]!=0u;
 bool vertex=has_work&&rows[0]!=0u&&rows[1]!=0u;
 args[0]=vertex?4096u:0u;args[1]=1u;
 args[4]=(has_work&&!vertex)?16u:0u;args[5]=1u;args[6]=1u;
 args[7]=uint(vertex);args[8]=rows[0];args[9]=rows[1];args[10]=work[1];
}
'''
items = [('vertex','vert',vertex),('select','comp',selector)]
items += [('cu'+str(n),'comp',base.replace('local_size_x=256','local_size_x='+str(n))) for n in (64,256,1024)]
manifest = dict(source=str(source),source_sha256=hashlib.sha256(source.read_bytes()).hexdigest(),variants=[])
sdk = Path('C:/VulkanSDK/1.4.357.0/Bin')
for name,stage,code in items:
    src=out/(name+'.'+stage);dst=out/(name+'.spv')
    src.write_text(code,encoding='utf8')
    cmd=[str(sdk/'glslangValidator.exe'),'-V','--target-env','vulkan1.2','-S',stage,'-o',str(dst),str(src)]
    with(out/(name+'.log')).open('wb')as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
        subprocess.run([str(sdk/'spirv-val.exe'),'--target-env','vulkan1.2',str(dst)],stdout=log,stderr=subprocess.STDOUT,check=True)
    manifest['variants'].append(dict(command=cmd,path=str(dst),sha256=hashlib.sha256(dst.read_bytes()).hexdigest()))
(out/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf8')
