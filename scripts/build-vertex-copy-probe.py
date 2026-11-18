"""Build unit-only vertex copies from the exact production CU payload algorithm."""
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
    p.error('output must be under the shared local-work root')
out.mkdir(parents=True, exist_ok=True)
source = Path(__file__).resolve().parents[1] / 'crates/infr-vulkan/shaders/gpu_resident_copy_payload.comp'
compute = source.read_text(encoding='utf8')
text = compute
replacements = {
    'layout(local_size_x = COPY_LOCAL) in;': '',
    'uint ordinal;': 'uint ordinal;\n    uint vertex_count;',
    'if (gl_GlobalInvocationID.y != 0u || gl_GlobalInvocationID.z != 0u) return;': 'gl_Position=vec4(0,0,0,1); gl_PointSize=1.;',
    'uint64_t lane = uint64_t(gl_WorkGroupID.x) * uint64_t(gl_WorkGroupSize.x)\n                  + uint64_t(gl_LocalInvocationID.x);': 'uint64_t lane = uint64_t(gl_VertexIndex);',
    'uint64_t stride = uint64_t(gl_NumWorkGroups.x) * uint64_t(gl_WorkGroupSize.x);': 'uint64_t stride = uint64_t(p.vertex_count);',
}
for old, new in replacements.items():
    assert text.count(old) == 1, old
    text = text.replace(old, new)
manifest = {'source': str(source), 'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(), 'variants': []}
sdk = Path('C:/VulkanSDK/1.4.357.0/Bin')
variants = [(stage, ilp, trace) for stage in ('vert', 'comp') for ilp in (1, 4) for trace in (False, True) if stage == 'vert' or ilp == 4]
loop = '''for (uint64_t chunk = lane; chunk < chunks; chunk += stride) {
            dst.chunks[uint(chunk)] = src.chunks[uint(chunk)];
        }'''
unrolled = '''for (uint64_t chunk = lane; chunk < chunks; chunk += stride * uint64_t(4)) {
            uint64_t c1 = chunk + stride, c2 = c1 + stride, c3 = c2 + stride;
            uvec4 v0 = src.chunks[uint(chunk)];
            uvec4 v1 = uvec4(0), v2 = uvec4(0), v3 = uvec4(0);
            if (c1 < chunks) v1 = src.chunks[uint(c1)];
            if (c2 < chunks) v2 = src.chunks[uint(c2)];
            if (c3 < chunks) v3 = src.chunks[uint(c3)];
            dst.chunks[uint(chunk)] = v0;
            if (c1 < chunks) dst.chunks[uint(c1)] = v1;
            if (c2 < chunks) dst.chunks[uint(c2)] = v2;
            if (c3 < chunks) dst.chunks[uint(c3)] = v3;
        }'''
for stage, ilp, trace in variants:
    name = 'copy' + ('-compute' if stage == 'comp' else '') + ('-ilp4' if ilp == 4 else '') + ('-clock' if trace else '')
    code = text if stage == 'vert' else compute
    if ilp == 4:
        assert code.count(loop) == 1
        code = code.replace(loop, unrolled)
    if trace:
        code = code.replace('#version 450', '#version 460\n#extension GL_EXT_shader_realtime_clock : require')
        code = code.replace('void main() {', 'layout(std430,binding=2) buffer Times { uvec2 ticks[]; };\nvoid payload() {')
        if stage == 'vert':
            code += '\nvoid main() {\n uint i=uint(gl_VertexIndex);\n if ((i&63u)==0u) ticks[(i/64u)*2u]=clockRealtime2x32EXT();\n payload();\n if ((i&63u)==0u) ticks[(i/64u)*2u+1u]=clockRealtime2x32EXT();\n}\n'
        else:
            code += '\nvoid main() {\n uint i=gl_WorkGroupID.x;\n if (gl_LocalInvocationIndex==0u) ticks[i*2u]=clockRealtime2x32EXT();\n payload(); barrier();\n if (gl_LocalInvocationIndex==0u) ticks[i*2u+1u]=clockRealtime2x32EXT();\n}\n'
    src = out / (name + '.' + stage)
    spv = out / (name + '.spv')
    src.write_text(code, encoding='utf8')
    cmd = [str(sdk / 'glslangValidator.exe'), '-V', '--target-env', 'vulkan1.2', '-S', stage, '-DINFR_MAX_DECODE_ROWS=8', '-o', str(spv), str(src)]
    with (out / (name + '.log')).open('wb') as log:
        subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=True)
        subprocess.run([str(sdk / 'spirv-val.exe'), '--target-env', 'vulkan1.2', str(spv)], stdout=log, stderr=subprocess.STDOUT, check=True)
    manifest['variants'].append({'command': cmd, 'path': str(spv), 'sha256': hashlib.sha256(spv.read_bytes()).hexdigest()})
(out / 'manifest.json').write_text(json.dumps(manifest, indent=2), encoding='utf8')
