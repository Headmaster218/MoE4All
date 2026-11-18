// Test-only single-dispatch completion of split-NFF FFNs. Each GU row is
// computed once. The last completed chunk reduces the expert; no WG spins or
// waits for another WG to be scheduled. All chunks use the same native tree.
// Launches using this scratch/counter must not overlap one another.
layout(std430, binding = 4) coherent buffer Counters { uint counters[]; };
layout(std430, binding = 5) readonly buffer Scales { float scales[]; };
layout(std430, binding = 6) writeonly buffer Complete { float complete[]; };
shared uint is_last;
#ifndef LAST_TILE
#define LAST_TILE 32
#endif
#if LAST_TILE > 0
shared float full_tile[32][LAST_TILE + 1];
#endif

void finish_expert(uint assignment, uint row, uint slot) {
    // Publish every invocation's partial writes before the elected invocation
    // joins the device-wide acquire/release chain for this expert.
    controlBarrier(gl_ScopeWorkgroup, gl_ScopeDevice,
                   gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease);
    if (gl_LocalInvocationIndex == 0u) {
        uint ticket = atomicAdd(counters[assignment], 1u, gl_ScopeDevice,
                                gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease);
        is_last = uint(ticket + 1u == p.parts);
    }
    // Share the election and propagate the acquire to the entire final WG.
    controlBarrier(gl_ScopeWorkgroup, gl_ScopeDevice,
                   gl_StorageSemanticsBuffer | gl_StorageSemanticsShared,
                   gl_SemanticsAcquireRelease);
    if (is_last == 0u) return;
    float scale = scales[assignment];
    if (slot == p.used) scale = 1.0 / (1.0 + exp(-scale));
#if LAST_TILE > 0
    for (uint base = 0u; base < p.ne; base += uint(LAST_TILE)) {
        for (uint i = gl_LocalInvocationIndex; i < p.parts * uint(LAST_TILE); i += uint(LOCAL_SIZE)) {
            uint part = i / uint(LAST_TILE), o = i % uint(LAST_TILE);
            full_tile[part][o] = output_values[(assignment * p.parts + part) * p.ne + base + o];
        }
        barrier();
        for (uint tile = 0u; tile < uint(LAST_TILE) / 4u; ++tile) {
            uint local_o = tile * 4u + gl_SubgroupID;
            uint lane = gl_SubgroupInvocationID;
            float v = lane < p.parts ? full_tile[lane][local_o] : 0.0;
            float sum = subgroupAdd(v);
            if (subgroupElect()) {
                float total = 0.0;
                total += sum;
                total += 0.0;
                complete[assignment * p.ne + base + local_o] = total * scale;
            }
        }
        barrier();
    }
#else
    // No extra LDS footprint in every producer WG. Adjacent subgroups own
    // adjacent channels; L2 reuses the same partial cache lines across channels.
    for (uint o = gl_SubgroupID; o < p.ne; o += gl_NumSubgroups) {
        uint part = gl_SubgroupInvocationID;
        float v = part < p.parts ? output_values[(assignment * p.parts + part) * p.ne + o] : 0.0;
        float sum = subgroupAdd(v);
        if (subgroupElect()) {
            float total = 0.0; total += sum; total += 0.0;
            complete[assignment * p.ne + o] = total * scale;
        }
    }
#endif
    // All chunks have already published, so resetting after the final output
    // cannot race with a late chunk. The next launch has a normal dependency.
    controlBarrier(gl_ScopeWorkgroup, gl_ScopeDevice,
                   gl_StorageSemanticsBuffer, gl_SemanticsAcquireRelease);
    if (gl_LocalInvocationIndex == 0u) {
        atomicExchange(counters[assignment], 0u, gl_ScopeDevice,
                       gl_StorageSemanticsBuffer, gl_SemanticsRelease);
    }
}
