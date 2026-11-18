"""Build one bounded test-only device-clock calibration shader.

Caller holds cpuandram.lock. No production shaders or binaries are changed.
"""
import argparse
import hashlib
import json
import os
import pathlib
import subprocess

SOURCE = """#version 460
#extension GL_EXT_shader_realtime_clock : require
#extension GL_EXT_shader_explicit_arithmetic_types_int64 : require
layout(local_size_x=32) in;
layout(std430,binding=0) buffer Times { uvec2 ticks[]; };
layout(push_constant) uniform P { uint target; } p;
uint64_t wide(uvec2 x) { return uint64_t(x.x) | (uint64_t(x.y)<<32); }
void main() {
    if (gl_LocalInvocationIndex!=0u) return;
    uvec2 start=clockRealtime2x32EXT();
    uvec2 end=start;
    for (uint i=0u;i<500000u;i++) {
        end=clockRealtime2x32EXT();
        if (wide(end)-wide(start)>=uint64_t(p.target)) break;
    }
    ticks[0]=start; ticks[1]=end;
}
"""


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True)
    parser.add_argument("--compiler", default="C:/VulkanSDK/1.4.357.0/Bin/glslangValidator.exe")
    args = parser.parse_args()
    output = pathlib.Path(args.output).resolve()
    work = pathlib.Path(os.environ.get("MOE4ALL_WORK_ROOT", "D:/AIinfr/infr/local-work")).resolve()
    if work not in output.parents:
        raise RuntimeError("output must be under the shared local-work root")
    output.parent.mkdir(parents=True, exist_ok=True)
    source = output.with_suffix(".comp")
    source.write_text(SOURCE, encoding="utf8")
    command = [args.compiler, "-V", "--target-env", "vulkan1.2", "-S", "comp", "-o", str(output), str(source)]
    result = subprocess.run(command, capture_output=True, text=True, encoding="utf8", errors="replace")
    output.with_suffix(".log").write_text(result.stdout + result.stderr, encoding="utf8")
    result.check_returncode()
    validator = pathlib.Path(args.compiler).with_name("spirv-val.exe" if args.compiler.endswith(".exe") else "spirv-val")
    subprocess.run([str(validator), "--target-env", "vulkan1.2", str(output)], check=True)
    record = dict(command=command, sha256=hashlib.sha256(output.read_bytes()).hexdigest())
    output.with_suffix(".json").write_text(json.dumps(record, indent=2), encoding="utf8")
    print("CLOCK_SPV", record["sha256"], output)


if __name__ == "__main__":
    main()
