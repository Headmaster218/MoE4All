// Extended V4 routing keeps selection scores separate from the unbiased weights.
#define DSV_ROUTE_MAX_EXPERTS 1024
extern "C" __global__ void dsv_moe_topk(
    const float* logits, const void* bias, int bias_type, int bias_stride,
    const int* hash_ids, int* ids, float* weights, int experts, int used,
    int groups, int groups_used, float scale, int gating, int normalize
) {
    __shared__ float probs[DSV_ROUTE_MAX_EXPERTS];
    __shared__ float scores[DSV_ROUTE_MAX_EXPERTS];
    __shared__ float group_scores[DSV_ROUTE_MAX_EXPERTS];
    __shared__ bool keep[DSV_ROUTE_MAX_EXPERTS];
    __shared__ float max_logit, normalizer;
    int row = blockIdx.x, lane = threadIdx.x;
    logits += (long)row * experts;
    long out = (long)row * used;
    if (lane == 0 && gating == 0) {
        float mx = -__builtin_inff();
        for (int e = 0; e < experts; ++e) mx = fmaxf(mx, logits[e]);
        float full = 0.0f;
        for (int e = 0; e < experts; ++e) full += expf(logits[e] - mx);
        max_logit = mx;
        normalizer = full;
    }
    __syncthreads();
    for (int e = lane; e < experts; e += blockDim.x) {
        float x = logits[e];
        float p;
        if (gating == 0) p = expf(x - max_logit) / normalizer;
        else if (gating == 1) p = 1.0f / (1.0f + expf(-x));
        else p = sqrtf(fmaxf(x, 0.0f) + log1pf(expf(-fabsf(x))));
        probs[e] = p;
        scores[e] = p + (bias ? dsv_dense(bias, bias_type, (long)row * bias_stride + e) : 0.0f);
    }
    __syncthreads();
    if (hash_ids == nullptr && groups > 1 && groups_used > 0) {
        int span = experts / groups;
        for (int group = lane; group < groups; group += blockDim.x) {
            float first = -__builtin_inff(), second = -__builtin_inff();
            for (int e = group * span; e < (group + 1) * span; ++e) {
                float s = scores[e];
                if (s > first) { second = first; first = s; }
                else if (s > second) second = s;
            }
            group_scores[group] = first + second;
            keep[group] = false;
        }
        __syncthreads();
        if (lane == 0) {
            for (int i = 0; i < groups_used; ++i) {
                int best = -1;
                for (int group = 0; group < groups; ++group) {
                    if (!keep[group] && (best == -1 || group_scores[group] > group_scores[best])) best = group;
                }
                keep[best] = true;
            }
        }
        __syncthreads();
        for (int e = lane; e < experts; e += blockDim.x) {
            if (!keep[e / span]) scores[e] = -__builtin_inff();
        }
        __syncthreads();
    }
    if (lane != 0) return;
    float sum = 0.0f;
    for (int slot = 0; slot < used; ++slot) {
        int expert = 0;
        float weight = 0.0f;
        if (hash_ids != nullptr) {
            int from_table = hash_ids[out + slot];
            // A malformed table must never address an expert bank out of bounds.
            if ((unsigned int)from_table < (unsigned int)experts) {
                expert = from_table;
                weight = probs[expert];
            }
        } else {
            for (int e = 1; e < experts; ++e) {
                if (scores[e] > scores[expert]) expert = e;
            }
            scores[expert] = -__builtin_inff();
            weight = probs[expert];
        }
        ids[out + slot] = expert;
        weights[out + slot] = weight;
        sum += weight;
    }
    float denom = normalize ? fmaxf(sum, 1e-20f) : 1.0f;
    for (int slot = 0; slot < used; ++slot) weights[out + slot] = weights[out + slot] / denom * scale;
}
#undef DSV_ROUTE_MAX_EXPERTS

extern "C" __global__ void gather_i32(
    const int* ids, const int* table, int* dst, int rows, int width, int table_rows
) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)rows * width) return;
    int row = ids[i / width];
    dst[i] = (unsigned int)row < (unsigned int)table_rows ? table[(long)row * width + i % width] : 0;
}
