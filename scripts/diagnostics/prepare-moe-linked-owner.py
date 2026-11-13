"""Compile the opt-in linked-owner experiment without rebuilding production shaders.

The caller must hold the performance lock before invoking glslc. Outputs must be
under the configured shared local-work/tmp/infr root. No model payload is copied.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--glslc', type=Path, required=True)
    p.add_argument('--variants', nargs=3, type=int, default=[0, 1, 2])
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    work = Path(os.environ.get('MOE4ALL_WORK_ROOT', r'D:/AIinfr/infr/local-work')).resolve()
    out = args.output.resolve()
    assert (work/'tmp/infr') in out.parents, 'output must be local-work/tmp/infr/<task>'
    out.mkdir(parents=True, exist_ok=True)
    shaders = root/'crates/infr-vulkan/shaders'
    # Preserve the exact production routing front end, descriptor ABI and shared
    # declarations. Only the owner body is replaced by the experimental include.
    original = (shaders/'gpu_owned_prepare_fused.comp').read_text(encoding='utf-8')
    header = original[:original.index('uint pool_node(uint pool)')]
    wrapper = '''
#include "gpu_owned_linked_owner.glsl"
#ifdef OWNER_TOPK_MANY_ROW
#include "gpu_owned_topk_many_row_route.glsl"
#elif defined(OWNER_TOPK_TWO_ROW)
#include "gpu_owned_topk_two_row_route.glsl"
#else
#include "gpu_owned_topk_route.glsl"
#endif
'''
    source = out/'gpu_owned_linked.comp'
    source.write_text(header+wrapper, encoding='utf-8')
    input_files=[]
    for name in ['gpu_owned_linked_owner.glsl','gpu_owned_linked_batch.glsl','gpu_owned_linked_ram.glsl',
                 'gpu_owned_topk_route.glsl','gpu_owned_topk_two_row_route.glsl','gpu_owned_topk_many_row_route.glsl']:
        data=(shaders/name).read_bytes()
        (out/name).write_bytes(data)
        input_files.append({'file':name,'sha256':hashlib.sha256(data).hexdigest()})
    builds = []
    generic=out/'gpu_owned_linked-generic.comp'
    generic.write_bytes((shaders/'gpu_owned_prepare_linked.comp').read_bytes())
    for overlap in [False,True]:
        dst=out/('linked-generic-overlap.spv' if overlap else 'linked-generic.spv')
        cmd=[str(args.glslc),'-O','--target-env=vulkan1.2','-fshader-stage=compute',
             '-DINFR_MAX_DECODE_ROWS=8','-DLINKED_VARIANT=10',
             *(['-DCOPY_OVERLAP'] if overlap else []),f'-I{out}',f'-I{shaders}',str(generic),'-o',str(dst)]
        subprocess.run(cmd,check=True)
        builds.append({'generic':True,'overlap':overlap,'command':cmd,
                       'sha256':hashlib.sha256(dst.read_bytes()).hexdigest()})
    for rows, extra in [(1, []), (2, ['-DOWNER_TOPK_TWO_ROW']), (4, ['-DOWNER_TOPK_MANY_ROW'])]:
        for index, variant in enumerate(args.variants):
            dst = out/f'linked-{rows}-{index}.spv'
            cmd = [str(args.glslc), '-O', '--target-env=vulkan1.2', '-fshader-stage=compute',
                   '-DINFR_MAX_DECODE_ROWS=8', '-DOWNER_TOPK_FUSED', '-DCOPY_OVERLAP',
                   f'-DLINKED_VARIANT={variant}', *extra, f'-I{out}', f'-I{shaders}', str(source), '-o', str(dst)]
            r = subprocess.run(cmd, capture_output=True, text=True)
            if r.returncode:
                raise RuntimeError(r.stdout+r.stderr)
            builds.append({'rows': rows, 'index': index, 'variant': variant, 'command': cmd,
                           'sha256': hashlib.sha256(dst.read_bytes()).hexdigest()})
    (out/'shaders.json').write_text(json.dumps({'source_sha256': hashlib.sha256(source.read_bytes()).hexdigest(),
        'include_sha256': hashlib.sha256((shaders/'gpu_owned_linked_owner.glsl').read_bytes()).hexdigest(),
        'input_files':input_files,'builds': builds}, indent=2)+'\n', encoding='utf-8')
    print(out)


if __name__ == '__main__':
    main()
