"""Build separate device-clock diagnostics; ordinary benchmark kernels are reused.

Caller holds cpuandram.lock. No production shaders/binaries are modified.
"""
import argparse
import concurrent.futures
import hashlib
import json
import pathlib
import re
import subprocess


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--normal", required=True)
    parser.add_argument("--selection", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--generated", required=True)
    parser.add_argument("--compiler", default="C:/VulkanSDK/1.4.357.0/Bin/glslangValidator.exe")
    args = parser.parse_args()
    repo = pathlib.Path(__file__).resolve().parents[1]
    output = pathlib.Path(args.output).resolve()
    if (repo / "local-work").resolve() not in output.parents:
        raise RuntimeError("output must be under the shared local-work root")
    output.mkdir(parents=True, exist_ok=True)
    shader = repo / "crates/infr-vulkan/shaders"
    normal = pathlib.Path(args.normal)
    builds = {v["name"]: v for v in json.loads((normal / "shaders.json").read_text(encoding="utf8"))}
    wanted = {}
    for line in pathlib.Path(args.selection).read_text(encoding="utf8").splitlines():
        _, _, _, gu, down, _ = line.split()
        wanted[gu] = 5 if gu.endswith("-buffer") else 4
        wanted[down] = 6
    tasks = []
    for name, binding in sorted(wanted.items()):
        tasks.append((name, (normal / (name + ".comp")).read_text(encoding="utf8"), builds[name]["defines"], binding))
    tasks.append(("copy1024", (shader / "gpu_resident_copy_payload.comp").read_text(encoding="utf8"), ["COPY_LOCAL=1024"], 2))

    def build(task):
        name, source, defines, binding = task
        if len(re.findall(r"\bvoid\s+main\s*\(\s*\)", source)) != 1:
            raise RuntimeError("main source contract changed: " + name)
        source = re.sub(r"\bvoid\s+main\s*\(\s*\)", "void task_math()", source, count=1)
        source = source.replace("\n", "\n#extension GL_EXT_shader_realtime_clock : require\n", 1)
        source += f"""
layout(std430, binding={binding}) buffer ClockProbe {{ uvec2 task_ticks[]; }};
void main() {{
    uint work_id = gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
    uint capacity = (uint(task_ticks.length()) - 32u) / 2u;
    if (work_id >= capacity) return;
    if (gl_LocalInvocationIndex == 0u) task_ticks[work_id * 2u] = clockRealtime2x32EXT();
    task_math();
    barrier();
    if (gl_LocalInvocationIndex == 0u) task_ticks[work_id * 2u + 1u] = clockRealtime2x32EXT();
}}
"""
        src = output / ("trace-" + name + ".comp")
        spv = src.with_suffix(".spv")
        src.write_text(source, encoding="utf8")
        cmd = [args.compiler, "-V", "--target-env", "vulkan1.2", "-S", "comp",
               "-I" + str(shader), "-I" + args.generated, "-DINFR_MAX_DECODE_ROWS=8"]
        cmd += ["-D" + v for v in defines] + ["-o", str(spv), str(src)]
        result = subprocess.run(cmd, capture_output=True, text=True, encoding="utf8", errors="replace")
        (output / (name + ".log")).write_text(result.stdout + result.stderr, encoding="utf8")
        if result.returncode:
            raise RuntimeError(name + ": " + result.stdout + result.stderr)
        validator = pathlib.Path(args.compiler).with_name("spirv-val.exe" if args.compiler.endswith(".exe") else "spirv-val")
        subprocess.run([str(validator), "--target-env", "vulkan1.2", str(spv)], check=True)
        return dict(name=name, defines=defines, command=cmd, sha256=hashlib.sha256(spv.read_bytes()).hexdigest())

    with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
        records = list(pool.map(build, tasks))
    (output / "shaders.json").write_text(json.dumps(records, indent=2), encoding="utf8")
    print("TRACE_SPV_BUILT", len(records), output, flush=True)


if __name__ == "__main__":
    main()
