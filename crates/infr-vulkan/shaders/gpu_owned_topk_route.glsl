#ifdef COPY_OVERLAP
// Preserve overlap's binding8 indirect/miss predicates.
layout(std430, binding = 9) readonly buffer RouterLogits { float logits[]; };
layout(std430, binding = 10) buffer RouterWeights { float wts[]; };
#else
layout(std430, binding = 8) readonly buffer RouterLogits { float logits[]; };
layout(std430, binding = 9) buffer RouterWeights { float wts[]; };
#endif

// Words 13/14/15 are unused by owner validation: scale bits, gating, immutable predicate offset.
const uint TOPK_OWNER_MAX_LAYERS = 128u;
#define MOE_ROUTE_EXTRA_ID(lane, id) blocks[lane] = id
#include "moe_route_wave32.glsl"

uint route_wave32() {
    return moe_route_wave32(gl_WorkGroupID.x, p.experts, p.used,
                           uintBitsToFloat(p.pool_start1), p.pool_start2);
}

// Every lane of subgroup0 participates. Do not assume routed winners are unique:
// NaN/fallback winners and preserved IDs can repeat, including IDs outside the bank.
void classify_routed_ids(uint id) {
    uint lane = gl_SubgroupInvocationID;
    bool active_id = lane < p.count;
    uint first = lane, last = lane;
    for (uint rank = 0u; rank < p.count; ++rank) {
        uint other = subgroupBroadcast(id, rank);
        if (active_id && other == id) {
            first = min(first, rank);
            last = max(last, rank);
        }
    }
    uint unique_ids = subgroupAdd(uint(active_id && first == lane));
    if (active_id) {
        firsts[lane] = first;
        lasts[lane] = last;
        tapes[lane] = uint(first == lane) | (uint(last == lane) << 1u);
    }
    if (lane == 0u) route_unique_ids = unique_ids;
}

void main() {
    if (any(notEqual(gl_WorkGroupID, uvec3(0u)))) return;
    uint expected_word = p.ordinal == 0u ? 5u + 2u * TOPK_OWNER_MAX_LAYERS
                                       : 5u + (p.ordinal - 1u) * 2u;
    bool valid_route = p.ordinal < TOPK_OWNER_MAX_LAYERS && p.count == p.used && p.used > 0u
        && p.used <= 16u && p.experts > 0u && p.experts <= 512u
        && p.pool_start2 <= 1u && p.pool_count0 == expected_word
        && p.pool_count0 >= 5u && p.pool_count0 - 5u < uint(predicates.length())
        && p.experts <= uint(logits.length()) && p.used <= uint(wts.length())
        && p.used <= uint(ids.length());
    if (!valid_route) {
        if (gl_LocalInvocationIndex == 0u) {
            initialize();
            if (work_valid != 0u) finish(p.ordinal * JOURNAL_WORDS, 3u);
        }
        return;
    }
    // Preserve the original predicate, independently of run. Recovery never reroutes.
    // Validated input is either the previous ordinal or the separate seed word; header
    // initialization only clears this ordinal's journal and output predicate pair.
    bool route_enabled = predicates[p.pool_count0 - 5u] != 0u && p.pool_start0 == 0u;
    if (gl_SubgroupID == 0u) {
        uint id = 0u;
        if (route_enabled) id = route_wave32();
        else {
            // A false route predicate does not imply run==0. Preserve the existing IDs.
            uint lane = gl_SubgroupInvocationID;
            if (lane < p.count) {
                id = ids[lane];
                blocks[lane] = id;
            }
        }
        classify_routed_ids(id);
    } else if (gl_SubgroupID == 1u && gl_SubgroupInvocationID == 0u) {
        initialize_hit_prefix();
    }
    memoryBarrierBuffer();
    barrier();
    // Both the routed IDs and complete checked header are ready. A declined hot path
    // still takes execute_owner's original barrier + full initialize/validation fallback.
    execute_owner(true);
}
