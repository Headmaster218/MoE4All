"""Generate runtime-ablation copies of current hot-owner shaders; production is untouched.

Pass an explicit local-work/tmp directory. Run the ignored Rust owner-cost test with
MOE4ALL_OWNER_COST_DIR pointing at the generated SPIR-V directory. Fake BDAs are only
metadata, never passed to payload or expert kernels. Removed checks are not safe runtime
optimizations: every diagnostic input must be certified valid and fully resident.
"""
import argparse
import concurrent.futures
import hashlib
import json
from pathlib import Path
import subprocess


def function(text, name):
    start = text.index(name + "(")
    begin = text.index("{", start)
    depth = 1
    end = begin + 1
    while depth:
        depth += (text[end] == "{") - (text[end] == "}")
        end += 1
    return begin, end


def replace_body(text, name, change):
    a, b = function(text, name)
    return text[:a] + change(text[a:b]) + text[b:]


def once(text, old, new):
    assert text.count(old) == 1, (old[:100], text.count(old))
    return text.replace(old, new)


def generate(shader_dir, output):
    original = (shader_dir / "gpu_owned_prepare_fused.comp").read_text(encoding="utf-8")
    text = original
    marker = "uint pool_node(uint pool)"
    text = once(text, marker, "bool diag_skip(uint bit) { return (p.pool_count1 & bit) != 0u; }\n" + marker)
    text = replace_body(text, "valid_header", lambda body: body.replace("{", """{
    if (diag_skip(1u)) {
        pool_count = nodes[0].y; slot_count = nodes[0].z;
        pool_base = nodes[1].y; slot_base = nodes[1].z; address_base = nodes[1].w;
        heap_base = address_base + slot_count;
        old_clock = nodes[2].zw; new_clock = stamp_add(old_clock, request_count);
        return true;
    }
""", 1))
    text = replace_body(text, "gather_hit_prefix", lambda body: body.replace(
        "    uvec4 entry = overlay[block];", """    uvec4 entry;
    if (diag_skip(2u)) {
        uint slot = (r == 2u ? p.role_geometry[10] : r * p.pool_count2) + id;
        entry = uvec4(slot * 16384u, 16u, READY, slot);
    } else { entry = overlay[block]; }
""", 1).replace("    uint first_slot =", "    if (diag_skip(1u)) return;\n    uint first_slot =", 1))
    # A disabled LRU neither advances nor calculates its logical clock.
    text = text.replace("new_clock = stamp_add(old_clock, request_count);",
                        "new_clock = diag_skip(8u) ? old_clock : stamp_add(old_clock, request_count);")

    # Queue headers and statistics are different groups. Disabling LRU retains
    # directory/state validation but does not check for room to append records.
    text = replace_body(text, "prepare_hit_queue_role", lambda body: body.replace(
        "    if (p.pool_start0 == 1u) return;", "    if (p.pool_start0 == 1u || diag_skip(8u)) return;", 1))
    # Global publication occurs before and after the hot prefix.
    text = replace_body(text, "initialize", lambda body: body.replace("    hit_run = 0u;", "    if (!diag_skip(32u)) hit_run = 0u;", 1)
        .replace("    if (miss_valid) {", "    if (miss_valid && !diag_skip(32u)) {", 1)
        .replace("    if (journal_valid) {", "    if (journal_valid && !diag_skip(32u)) {", 1)
        .replace("    if (p.immutable_predicates != 0u && predicates_valid) {", "    if (p.immutable_predicates != 0u && predicates_valid && !diag_skip(32u)) {", 1))
    def hot(body):
        body = once(body, "    bool compact_hot = !recovery && work_missing != 0u;", "    bool compact_hot = !diag_skip(8u) && !recovery && work_missing != 0u;")
        body = once(body, "        if (!recovery && !compact_hot && (flags & 2u) != 0u)\n            for", "        if (diag_skip(4u)) prior_last_ids = i;\n        if (!diag_skip(4u) && !diag_skip(8u) && !recovery && !compact_hot && (flags & 2u) != 0u)\n            for")
        body = once(body, "            if (!recovery && !compact_hot && (flags & 2u) != 0u", "            if (!diag_skip(8u) && !recovery && !compact_hot && (flags & 2u) != 0u")
        body = once(body, "            if ((flags & 1u) != 0u && (need_scan & (1u << r)) != 0u)", "            if (!diag_skip(32u) && (flags & 1u) != 0u && (need_scan & (1u << r)) != 0u)")
        body = once(body, "        journal[p.ordinal * JOURNAL_WORDS + i] = id;", "        if (!diag_skip(32u)) journal[p.ordinal * JOURNAL_WORDS + i] = id;")
        body = once(body, "    for (uint row = lane; row < rows; row += gl_WorkGroupSize.x)", "    for (uint row = lane; !diag_skip(32u) && row < rows; row += gl_WorkGroupSize.x)")
        body = once(body, "        else if (unique_pool(lane))", "        else if (!diag_skip(8u) && unique_pool(lane))")
        body = once(body, "        if (lane < 3u && pool_counts[lane].x != 0u)", "        if (!diag_skip(16u) && lane < 3u && pool_counts[lane].x != 0u)")
        body = once(body, "            nodes[2] = uvec4(pool_counts[0].y + request_count, pool_counts[0].z, new_clock);", "            nodes[2] = uvec4(diag_skip(16u) ? nodes[2].xy : uvec2(pool_counts[0].y + request_count, pool_counts[0].z), diag_skip(8u) ? old_clock : new_clock);")
        body = once(body, "    if (lane == 0u) finish(p.ordinal * JOURNAL_WORDS, 1u);", "    if (lane == 0u && !diag_skip(32u)) finish(p.ordinal * JOURNAL_WORDS, 1u);")
        return body
    text = replace_body(text, "try_all_hits", hot)
    (output / "gpu_owned_prepare_fused.comp").write_text(text, encoding="utf-8")

    files = [("gpu_owned_topk_route.glsl", "classify_routed_ids", False),
             ("gpu_owned_topk_two_row_route.glsl", "classify_two_row_ids", False),
             ("gpu_owned_topk_many_row_route.glsl", "classify_many_row_ids", True)]
    for file, classifier, wg in files:
        s = (shader_dir / file).read_text(encoding="utf-8")
        init = """{
    if (diag_skip(4u)) {
        uint lane = %s;
        for (uint i = lane; i < p.count; i += %s) {
            firsts[i] = i; lasts[i] = i; tapes[i] = 3u;
        }
        if (lane == 0u) route_unique_ids = p.count;
        %s
        return;
    }
""" % ("gl_LocalInvocationIndex" if wg else "gl_SubgroupInvocationID", "gl_WorkGroupSize.x" if wg else "gl_SubgroupSize", "barrier();" if wg else "")
        s = replace_body(s, classifier, lambda body: body.replace("{", init, 1))
        s = s.replace("bool route_enabled = ", "bool route_enabled = !diag_skip(64u) && ")
        if wg:
            call = f"{classifier}();"
            at = s.rindex("    " + call)
            s = s[:at] + s[at:].replace("    " + call, "    if (diag_skip(128u)) return;\n    " + call, 1)
        elif "two_row" in file:
            s = once(s, "if (gl_SubgroupID == 0u) classify_two_row_ids();", "if (gl_SubgroupID == 0u && !diag_skip(128u)) classify_two_row_ids();")
            s = once(s, "        initialize_hit_prefix();", "        if (!diag_skip(128u)) initialize_hit_prefix();")
            s = once(s, "    execute_owner(true);", "    if (diag_skip(128u)) return;\n    execute_owner(true);")
        else:
            s = once(s, "        classify_routed_ids(id);", "        if (!diag_skip(128u)) classify_routed_ids(id);")
            s = once(s, "    } else if (gl_SubgroupID == 1u && gl_SubgroupInvocationID == 0u) {", "    } else if (gl_SubgroupID == 1u && gl_SubgroupInvocationID == 0u && !diag_skip(128u)) {")
            s = once(s, "    execute_owner(true);", "    if (diag_skip(128u)) return;\n    execute_owner(true);")
        (output / file).write_text(s, encoding="utf-8")
    return original


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--glslc", type=Path, required=True)
    args = p.parse_args()
    root = Path(__file__).resolve().parents[2]
    work = (root / "local-work/tmp").resolve()
    out = args.output.resolve()
    assert work in out.parents, "output must be inside local-work/tmp"
    out.mkdir(parents=True, exist_ok=True)
    shaders = root / "crates/infr-vulkan/shaders"
    original = generate(shaders, out)
    jobs = []
    for rows, extra in [(1, []), (2, ["-DOWNER_TOPK_TWO_ROW"]), (4, ["-DOWNER_TOPK_MANY_ROW"])]:
        cmd = [str(args.glslc), "-O", "--target-env=vulkan1.2", "-fshader-stage=compute", "-DINFR_MAX_DECODE_ROWS=8", "-DOWNER_TOPK_FUSED", "-DCOPY_OVERLAP", *extra, f"-I{out}", f"-I{shaders}", str(out / "gpu_owned_prepare_fused.comp"), "-o", str(out / f"owner-cost-{rows}.spv")]
        jobs.append(cmd)
    def compile_one(cmd):
        r = subprocess.run(cmd, capture_output=True, text=True)
        if r.returncode:
            raise RuntimeError(r.stdout + r.stderr)
        return {"command": cmd, "sha256": hashlib.sha256(Path(cmd[-1]).read_bytes()).hexdigest()}
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        builds = list(pool.map(compile_one, jobs))
    (out / "shaders.json").write_text(json.dumps({"source_sha256": hashlib.sha256(original.encode()).hexdigest(), "builds": builds}, indent=2) + "\n")
    print(out, flush=True)


if __name__ == "__main__":
    main()
