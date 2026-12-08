// A workgroup scores one query/key pair. Four 32-lane subgroups score index
// heads in parallel. Using 32 as the shuffle width is valid on both wave sizes.
extern "C" __global__ void dsv_index_score(
    const unsigned char* q, const unsigned char* k, const float* weights,
    const int* positions, const unsigned int* candidates, float* scores,
    int keys, int pitch, int heads, int ratio, int candidate_block, long cache_off, float scale
) {
    int row = blockIdx.x / keys, key = blockIdx.x % keys;
    int tid = threadIdx.x, lane = tid & 31, group = tid >> 5;
    int visible = positions ? min(keys, (positions[0] + row + 1) / ratio) : keys;
    bool eligible = key < visible;
    if (eligible && candidates) {
        int blocks = (keys + candidate_block - 1) / candidate_block;
        eligible = candidates[(long)row * blocks + key / candidate_block] != 0;
    }
    if (!eligible) {
        if (tid == 0) scores[(long)row * pitch + key] = -__builtin_inff();
        return;
    }
    const unsigned char* kr = k + cache_off + (long)key * 68;
    float k_values[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) k_values[i] = dsv_mx_load(kr, lane + 32 * i);
    __shared__ float head_scores[64];
    for (int h = group; h < heads; h += 4) {
        const unsigned char* qr = q + ((long)row * heads + h) * 68;
        float dot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) dot += dsv_mx_load(qr, lane + 32 * i) * k_values[i];
        for (int off = 16; off > 0; off >>= 1) dot += __shfl_xor(dot, off, 32);
        if (lane == 0) head_scores[h] = weights[(long)row * heads + h] * scale * fmaxf(dot, 0.0f);
    }
    __syncthreads();
    if (tid == 0) {
        float total = 0.0f;
        for (int h = 0; h < heads; ++h) total += head_scores[h];
        scores[(long)row * pitch + key] = total;
    }
}

extern "C" __global__ void dsv_candidate_scores(
    const float* scores, const int* positions, float* blocks,
    int keys, int pitch, int nblock, int block_pitch, int block_width, int ratio
) {
    unsigned int i = blockIdx.x * blockDim.x + threadIdx.x;
    int row = blockIdx.y, block = i;
    if (block >= nblock) return;
    int begin = block * block_width;
    float best = -__builtin_inff();
    for (int key = begin; key < min(begin + block_width, keys); ++key) {
        best = fmaxf(best, scores[(long)row * pitch + key]);
    }
    int visible = min(keys, (positions[0] + row + 1) / ratio);
    if (visible > 0 && block == (visible - 1) / block_width) best = __builtin_inff();
    blocks[(long)row * block_pitch + block] = best;
}

// Sort by score descending and then by ID ascending. Optionally sort the
// selected prefix chronologically, leaving invalid IDs at the tail.
extern "C" __global__ void dsv_rank(
    float* all_scores, int* scratch, int* dst, int keys, int pitch, int top, int chronological
) {
    int row = blockIdx.x;
    float* scores = all_scores + (long)row * pitch;
    int* ids = scratch + (long)row * pitch;
    for (int i = threadIdx.x; i < pitch; i += blockDim.x) {
        if (i >= keys) scores[i] = -__builtin_inff();
        ids[i] = i;
    }
    __syncthreads();
    for (int width = 2; width <= pitch; width *= 2) {
        for (int step = width / 2; step > 0; step /= 2) {
            for (int i = threadIdx.x; i < pitch; i += blockDim.x) {
                int j = i ^ step;
                if (j > i) {
                    float a = scores[i], b = scores[j];
                    int ai = ids[i], bi = ids[j];
                    bool b_first = b > a || (b == a && bi < ai);
                    if (b_first == ((i & width) == 0)) {
                        scores[i] = b; ids[i] = bi;
                        scores[j] = a; ids[j] = ai;
                    }
                }
            }
            __syncthreads();
        }
    }
    if (chronological) {
        int rounded = 1;
        while (rounded < top) rounded *= 2;
        for (int i = threadIdx.x; i < rounded; i += blockDim.x) {
            if (i >= top || ids[i] >= keys || scores[i] == -__builtin_inff()) ids[i] = 0x7fffffff;
        }
        __syncthreads();
        for (int width = 2; width <= rounded; width *= 2) {
            for (int step = width / 2; step > 0; step /= 2) {
                for (int i = threadIdx.x; i < rounded; i += blockDim.x) {
                    int j = i ^ step;
                    if (j > i && ((ids[j] < ids[i]) == ((i & width) == 0))) {
                        int a = ids[i]; ids[i] = ids[j]; ids[j] = a;
                    }
                }
                __syncthreads();
            }
        }
    }
    for (int i = threadIdx.x; i < top; i += blockDim.x) {
        bool valid = ids[i] < keys && (chronological || scores[i] != -__builtin_inff());
        dst[(long)row * top + i] = valid ? ids[i] : -1;
    }
}

extern "C" __global__ void dsv_candidate_mask(const int* ids, unsigned int* mask, int blocks, int top) {
    int i = blockIdx.x * blockDim.x + threadIdx.x, row = blockIdx.y;
    if (i >= top) return;
    int chosen = ids[(long)row * top + i];
    if (chosen >= 0 && chosen < blocks) mask[(long)row * blocks + chosen] = 1;
}

__device__ __forceinline__ float dsv_wave64_sum(float sum, float* shared) {
    int tid = threadIdx.x;
    for (int step = 16; step > 0; step >>= 1) sum += __shfl_xor(sum, step, 32);
    if (warpSize == 64) return sum + __shfl_xor(sum, 32, 64);
    if ((tid & 31) == 0) shared[tid >> 5] = sum;
    __syncthreads();
    float total = shared[0] + shared[1];
    __syncthreads();
    return total;
}

// One Wave64 per query head, using online softmax seeded with the attention sink.
extern "C" __global__ void dsv_index_attention(
    const __half* q, const unsigned char* raw, const unsigned char* chunk,
    const unsigned char* comp, const int* indices, const void* sinks, int sink_type,
    const int* positions, float* dst, int heads, int window, int top, int ratio,
    long comp_off, int comp_capacity, float scale
) {
    int tid = threadIdx.x, row = blockIdx.x / heads, head = blockIdx.x % heads;
    int start = positions[0], pos = start + row;
    int first = max(0, pos - window + 1);
    int direct = pos + 1 - first;
    int visible = ratio ? min((pos + 1) / ratio, comp_capacity) : 0;
    int picks = indices && ratio ? top : visible;
    const __half* query = q + (long)blockIdx.x * 512;
    float qv[8], output[8] = {};
    #pragma unroll
    for (int i = 0; i < 8; ++i) qv[i] = __half2float(query[tid + i * 64]);
    float mx = dsv_dense(sinks, sink_type, head), den = 1.0f;
    __shared__ float partial[2];
    for (int j = 0; j < direct + picks; ++j) {
        bool is_raw = j < direct;
        const unsigned char* key;
        if (is_raw) {
            int token = first + j;
            key = token >= start ? chunk + (long)(token - start) * 528
                                 : raw + (long)(token % window) * 528;
        } else {
            int selected = indices ? indices[(long)row * top + j - direct] : j - direct;
            if (selected < 0 || selected >= visible) continue;
            key = comp + comp_off + (long)selected * 288;
        }
        float dot = 0.0f, values[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int d = tid + i * 64;
            values[i] = is_raw ? dsv_plain_fp8_load(key, d) : dsv_nv_load(key, d);
            dot += qv[i] * values[i];
        }
        float logit = dsv_wave64_sum(dot, partial) * scale;
        float next = fmaxf(mx, logit);
        float a = expf(mx - next), b = expf(logit - next);
        den = a * den + b;
        mx = next;
        #pragma unroll
        for (int i = 0; i < 8; ++i) output[i] = a * output[i] + b * values[i];
    }
    #pragma unroll
    for (int i = 0; i < 8; ++i) dst[(long)blockIdx.x * 512 + tid + i * 64] = output[i] / den;
}

// Ordinary dense KV attention with sinks. The sink contributes only to softmax's denominator.
extern "C" __global__ void dsv_attention_sink(
    const void* q, int qt, const void* k, int kt, const void* v, int vt,
    const void* sinks, int st, float* dst, int heads, int kv_heads, int dim,
    int keys, int pos, int mask, int window, float scale
) {
    int tid = threadIdx.x, row = blockIdx.x / heads, head = blockIdx.x % heads;
    int end = min(keys, pos + row + 1);
    int begin = mask == 1 ? max(0, pos + row + 1 - window) : 0;
    if (mask == 2) { begin = window; end = keys; }
    int kh = head / (heads / kv_heads);
    long qbase = (long)blockIdx.x * dim;
    float out[8] = {}, query[8] = {};
    for (int i = 0; tid + i * 64 < dim; ++i) query[i] = dsv_dense(q, qt, qbase + tid + i * 64);
    float mx = dsv_dense(sinks, st, head), den = 1.0f;
    __shared__ float partial[2];
    for (int t = begin; t < end; ++t) {
        long base = ((long)t * kv_heads + kh) * dim;
        float dot = 0.0f;
        for (int i = 0; tid + i * 64 < dim; ++i) {
            dot += query[i] * dsv_dense(k, kt, base + tid + i * 64);
        }
        float logit = dsv_wave64_sum(dot, partial) * scale;
        float next = fmaxf(mx, logit), a = expf(mx - next), b = expf(logit - next);
        for (int i = 0; tid + i * 64 < dim; ++i) out[i] = a * out[i] + b * dsv_dense(v, vt, base + tid + i * 64);
        den = a * den + b;
        mx = next;
    }
    for (int i = 0; tid + i * 64 < dim; ++i) dst[qbase + tid + i * 64] = out[i] / den;
}
