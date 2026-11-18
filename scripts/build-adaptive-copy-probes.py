"""Unit-only selector and guarded-copy probes; all output stays in local-work."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess

p = argparse.ArgumentParser()
p.add_argument('--output-dir', type=Path, required=True)
p.add_argument('--prior-probes', type=Path, required=True)
a = p.parse_args()
root = Path(os.environ.get('MOE4ALL_WORK_ROOT', 'D:/AIinfr/infr/local-work')).resolve()
out = a.output_dir.resolve()
if not out.is_relative_to(root):
    p.error('output must be under shared local-work')
out.mkdir(parents=True, exist_ok=True)
repo = Path(__file__).resolve().parents[1]
shader = repo / 'crates/infr-vulkan/shaders'
prior = a.prior_probes.resolve()
guard = '''
layout(std430,binding=2) readonly buffer Policy { uvec4 policy[]; };
layout(std430,binding=3) writeonly buffer Choice { uint choice[]; };
void main() {
    FIRST_VERTEX
    const uint count_word=INFR_MAX_DECODE_ROWS*17u;
    uint count=journal[count_word];
    if (count>24u || count%3u!=0u) return;
    uint misses=count/3u;
    uvec4 rule=policy[misses];
    uint route=(count!=0u && rule.x!=0u)?2u:min(rule.y,1u);
    if (count==0u) route=0u;
    if (route!=ROUTE) return;
#ifdef GUARD_AUDIT
    if (FIRST_THREAD) {
        uint bytes=0u;
        for (uint i=0u;i<count;++i) bytes+=jobs[i*2u+1u].x;
        choice[0]=misses; choice[1]=route; choice[2]=bytes; choice[3]=count;
        choice[4]=rule.x; choice[5]=rule.y; choice[6]=0u; choice[7]=0xadc0ffeeu;
    }
#endif
    payload();
}
'''
base = (shader / 'gpu_resident_copy_payload.comp').read_text(encoding='utf8')
items = [('select', 'comp', (shader / 'adaptive_copy_probe.comp').read_text(encoding='utf8'), [])]
for name, stage, source, defines, route in [
    ('guard-vertex', 'vert', (prior / 'copy.vert').read_text(encoding='utf8'), [], 2),
    ('guard-cu', 'comp', base, ['COPY_LOCAL=1024'], 0),
    ('guard-ilp', 'comp', (prior / 'copy-compute-ilp4.comp').read_text(encoding='utf8'), [], 1),
]:
    assert source.count('void main() {') == 1
    code = source.replace('void main() {', 'void payload() {')
    code += guard.replace('ROUTE', str(route) + 'u').replace('FIRST_VERTEX', 'gl_Position=vec4(0,0,0,1); gl_PointSize=1.;' if stage=='vert' else '').replace('FIRST_THREAD', 'gl_VertexIndex==0' if stage=='vert' else 'gl_GlobalInvocationID.x==0u')
    items.append((name, stage, code, defines))
    items.append((name+'-audit', stage, code, defines+['GUARD_AUDIT=1']))
manifest = []
sdk = Path('C:/VulkanSDK/1.4.357.0/Bin')
for name, stage, code, defines in items:
    source = out / (name + '.' + stage)
    spv = out / (name + '.spv')
    source.write_text(code, encoding='utf8')
    cmd = [str(sdk/'glslangValidator.exe'), '-V', '--target-env', 'vulkan1.2', '-S', stage, '-DINFR_MAX_DECODE_ROWS=8']
    cmd += ['-D'+d for d in defines] + ['-o', str(spv), str(source)]
    with (out/(name+'.log')).open('wb') as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run([str(sdk/'spirv-val.exe'), '--target-env', 'vulkan1.2', str(spv)], stdout=log, stderr=subprocess.STDOUT, check=True)
    manifest.append(dict(command=cmd, path=str(spv), sha256=hashlib.sha256(spv.read_bytes()).hexdigest()))
(out/'probe-manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
