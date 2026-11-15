// Shared normalized, bias-free routing semantics. Owner wrappers add only stores.
#ifndef MOE_ROUTE_WAVE32
#define MOE_ROUTE_WAVE32
#define MAX_PER_LANE 16u
#ifndef MOE_ROUTE_EXTRA_ID
#define MOE_ROUTE_EXTRA_ID(index, id)
#endif
float sigmoid(float x) { return 1.0 / (1.0 + exp(-x)); }

struct MoeRouteSelection { uint id; float logit; };
MoeRouteSelection moe_route_select(uint row, uint experts, uint used, uint gating) {
    uint lane = gl_SubgroupInvocationID;
    uint lbase = row * experts, obase = row * used;
    float raw[MAX_PER_LANE], scores[MAX_PER_LANE];
    uint live = 0u;
    for (uint j = 0u; j < MAX_PER_LANE; ++j) {
        uint e = lane + 32u * j;
        raw[j] = e < experts ? logits[lbase + e] : -1e30;
        // Float sigmoid saturation creates real ties. Ranking raw logits instead
        // would make a session choose different experts when its batch size changes.
        scores[j] = (gating == 0u ? raw[j] : sigmoid(raw[j])) + 0.0;
        if (e < experts) live |= 1u << j;
    }
    MoeRouteSelection selected = MoeRouteSelection(0u, 0.0);
    for (uint rank = 0u; rank < used; ++rank) {
        float best = -1e30;
        uint best_id = 0xffffffffu;
        for (uint j = 0u; j < MAX_PER_LANE; ++j) {
            if ((live & (1u << j)) != 0u && scores[j] > best) {
                best = scores[j];
                best_id = lane + 32u * j;
            }
        }
        float wave_best = subgroupMax(best);
        uint winner = subgroupMin(best == wave_best ? best_id : 0xffffffffu);
        winner = min(winner, experts - 1u);
        uint owner = winner & 31u;
        float owner_logit = lane == owner ? raw[winner >> 5u] : 0.0;
        float winner_logit = subgroupBroadcast(owner_logit, owner);
        if (lane == rank) selected = MoeRouteSelection(winner, winner_logit);
        if (lane == 0u) {
            ids[obase + rank] = winner;
            MOE_ROUTE_EXTRA_ID(obase + rank, winner);
        }
        if (lane == owner) live &= ~(1u << (winner >> 5u));
    }
    return selected;
}

float moe_route_weight(float logit, float mx, uint gating) {
    return gating == 0u ? exp(logit - mx) : sigmoid(logit);
}
#ifdef MOE_ROUTE_GENERAL
void moe_route_general_wave32(uint row, uint experts, uint used, float scale, uint gating) {
    moe_route_select(row, experts, used, gating);
    uint lane = gl_SubgroupInvocationID;
    uint lbase = row * experts, obase = row * used;
    // Same writer reads its own IDs; retain general TopK's sequential rank sum.
    if (lane == 0u) {
        float mx = -1e30;
        for (uint rank = 0u; rank < used; ++rank) {
            float value = logits[lbase + ids[obase + rank]];
            if (value > mx) mx = value;
        }
        float sum = 0.0;
        for (uint rank = 0u; rank < used; ++rank)
            sum += moe_route_weight(logits[lbase + ids[obase + rank]], mx, gating);
        sum = max(sum, 1e-20);
        for (uint rank = 0u; rank < used; ++rank)
            wts[obase + rank] =
                moe_route_weight(logits[lbase + ids[obase + rank]], mx, gating)
                / sum * scale;
    }
}
#else
uint moe_route_wave32(uint row, uint experts, uint used, float scale, uint gating) {
    MoeRouteSelection selected = moe_route_select(row, experts, used, gating);
    uint lane = gl_SubgroupInvocationID;
    // Match the general selected-max initialization, including NaN/-Inf cases.
    float selected_max = subgroupMax(lane < used && selected.logit > -1e30
                                    ? selected.logit : -1e30);
    float my_weight = lane < used ? moe_route_weight(selected.logit, selected_max, gating) : 0.0;
    float sum = 0.0;
    for (uint rank = 0u; rank < used; ++rank)
        sum += subgroupBroadcast(my_weight, rank);
    sum = max(sum, 1e-20);
    if (lane < used) wts[row * used + lane] = my_weight / sum * scale;
    return selected.id;
}
#endif
#undef MOE_ROUTE_EXTRA_ID
#endif
