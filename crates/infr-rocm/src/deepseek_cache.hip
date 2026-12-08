// DeepSeek cache layouts are byte formats, not GGUF tensor quant blocks.
__device__ __forceinline__ float dsv_e4(unsigned int code) {
    unsigned int mag = code & 127u, e = mag >> 3, m = mag & 7u;
    float v = e == 0 ? (float)m * 0.001953125f : ldexpf(1.0f + 0.125f * m, (int)e - 7);
    return code & 128u ? -v : v;
}

__device__ __forceinline__ unsigned int dsv_quant_e4(float value) {
    unsigned int sign = (__float_as_uint(value) >> 24) & 128u;
    float a = fminf(fabsf(value), 448.0f);
    if (a < 0.015625f) return sign | (unsigned int)rintf(a * 512.0f);
    unsigned int bits = __float_as_uint(a);
    bits += 0x7ffffu + ((bits >> 20) & 1u);
    return sign | (((bits >> 23) - 120u) << 3) | ((bits >> 20) & 7);
}

__device__ __forceinline__ float dsv_e2(unsigned int code) {
    int m = code & 7;
    float v = m < 4 ? 0.5f * m : ldexpf(1.0f + 0.5f * (m & 1), (m >> 1) - 1);
    return code & 8 ? -v : v;
}

__device__ __forceinline__ unsigned int dsv_quant_e2(float value) {
    unsigned int best = 0, sign = (__float_as_uint(value) >> 28) & 8u;
    float a = fabsf(value), error = a;
    for (unsigned int i = 1; i < 8; ++i) {
        float diff = fabsf(a - dsv_e2(i));
        if (diff < error || (diff == error && (i & 1) == 0)) { best = i; error = diff; }
    }
    return sign | best;
}

__device__ __forceinline__ float dsv_ue8(unsigned int code) {
    return ldexpf(1.0f, (int)code - 127);
}

__device__ __forceinline__ unsigned int dsv_ue8_code(float a, float max_code, bool legacy) {
    if (legacy && a == 0.0f) return 0;
    float scaled = a / max_code;
    unsigned int bits = __float_as_uint(scaled);
    int e = (int)((bits >> 23) & 255u) - 127 + ((bits & 0x7fffffu) != 0);
    return (unsigned int)(max(legacy ? -127 : -126, min(legacy ? 128 : 127, e)) + 127);
}

__device__ __forceinline__ unsigned int dsv_bf16(float v) {
    unsigned int b = __float_as_uint(v);
    return (b + 0x7fffu + ((b >> 16) & 1u)) >> 16;
}

__device__ __forceinline__ float dsv_mixed_load(const unsigned char* base, long row, int d) {
    const unsigned char* page = base + (row / 64) * 37376;
    long r = row % 64;
    const unsigned char* data = page + r * 576;
    if (d < 448) return dsv_e4(data[d]) * dsv_ue8(page[36864 + r * 8 + d / 64]);
    int i = 448 + 2 * (d - 448);
    return __uint_as_float(((unsigned int)data[i] | ((unsigned int)data[i + 1] << 8)) << 16);
}

__device__ __forceinline__ float dsv_mx_load(const unsigned char* row, int d) {
    return dsv_e2(row[d >> 1] >> ((d & 1) * 4)) * dsv_ue8(row[64 + d / 32]);
}
__device__ __forceinline__ float dsv_nv_load(const unsigned char* row, int d) {
    return dsv_e2(row[d >> 1] >> ((d & 1) * 4)) * dsv_e4(row[256 + d / 16]);
}
__device__ __forceinline__ float dsv_plain_fp8_load(const unsigned char* row, int d) {
    return dsv_e4(row[d]) * dsv_ue8(row[512 + d / 32]);
}

// mode 0: paged mixed FP8/BF16, 1: rotated MXFP4, 2: block32 FP8,
// 3: block32 MXFP4, 4: block16 NVFP4. All rows have word-aligned regions.
extern "C" __global__ void dsv_cache_write(
    const float* input, unsigned char* cache, const int* positions,
    int input_rows, int first, int ratio, int capacity, long offset, int mode
) {
    int row = blockIdx.x, t = threadIdx.x;
    if (positions) {
        int start = positions[0];
        if (start < 0) return;
        first = start / ratio;
        int count = (start + input_rows) / ratio - first;
        if (row >= count || first + row >= capacity) return;
    }
    long logical = (long)first + row;
    const bool fp8 = mode == 0 || mode == 2;
    const int dim = mode == 1 || mode == 3 ? 128 : 512;
    const int group = mode == 4 ? 16 : (mode == 0 ? 64 : 32);
    const int group_count = mode == 0 ? 7 : dim / group;
    const int data_bytes = mode == 0 ? 448 : (fp8 ? dim : dim / 2);
    const int stride = mode == 2 ? 528 : (mode == 4 ? 288 : 68);
    const float* src = input + (long)row * dim;
    unsigned char* data;
    unsigned char* scales_out;
    if (mode == 0) {
        unsigned char* page = cache + offset + (logical / 64) * 37376;
        long r = logical % 64;
        data = page + r * 576;
        scales_out = page + 36864 + r * 8;
    } else {
        data = cache + offset + logical * stride;
        scales_out = data + data_bytes;
    }

    __shared__ float had[128], scales[32];
    __shared__ unsigned int codes[32];
    if (mode == 1) {
        if (t < 128) had[t] = src[t];
        __syncthreads();
        for (int step = 1; step < 128; step *= 2) {
            if (t < 64) {
                int i = (t / step) * 2 * step + t % step;
                float a = had[i], b = had[i + step];
                had[i] = a + b;
                had[i + step] = a - b;
            }
            __syncthreads();
        }
        if (t < 128) had[t] *= 0.08838834764831845f;
        __syncthreads();
        src = had;
    }
    if (t < group_count) {
        float a = 0.0f;
        for (int d = 0; d < group; ++d) a = fmaxf(a, fabsf(src[t * group + d]));
        if (mode == 4) {
            codes[t] = dsv_quant_e4(fmaxf(a, 6.0f * 0.001953125f) / 6.0f);
            scales[t] = dsv_e4(codes[t]);
        } else {
            bool legacy = mode == 0 || mode == 1;
            if (mode == 2) a = fmaxf(a, 1e-4f);
            if (mode == 3) a = fmaxf(a, ldexpf(6.0f, -126));
            codes[t] = dsv_ue8_code(a, fp8 ? 448.0f : 6.0f, legacy);
            scales[t] = dsv_ue8(codes[t]);
        }
    }
    __syncthreads();
    if (t < data_bytes / 4) {
        unsigned int word = 0;
        for (int j = 0; j < 4; ++j) {
            int d = fp8 ? t * 4 + j : t * 8 + 2 * j;
            float s = scales[d / group];
            float x = src[d] == 0.0f ? src[d] : src[d] / s;
            unsigned int v = fp8 ? dsv_quant_e4(x)
                : dsv_quant_e2(x) | (dsv_quant_e2(src[d + 1] == 0.0f ? src[d + 1] : src[d + 1] / s) << 4);
            word |= v << (8 * j);
        }
        ((unsigned int*)data)[t] = word;
    }
    if (mode == 0 && t < 32) {
        ((unsigned int*)(data + 448))[t] = dsv_bf16(src[448 + 2 * t]) | (dsv_bf16(src[449 + 2 * t]) << 16);
    }
    if (t < (group_count + 3) / 4) {
        unsigned int word = 0;
        for (int j = 0; j < 4; ++j) {
            int b = t * 4 + j;
            if (b < group_count) word |= codes[b] << (8 * j);
        }
        ((unsigned int*)scales_out)[t] = word;
    }
}

extern "C" __global__ void dsv_position_map(
    const int* positions, int* dst, int rows, int divisor, int stride, int offset
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < rows) dst[i] = (positions[0] / divisor + i) * stride + offset;
}

extern "C" __global__ void dsv_ring_copy(
    const unsigned int* src, unsigned int* cache, const int* positions,
    int rows, int row_words, int window
) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    int retained = min(rows, window);
    if (i >= (long)retained * row_words || positions[0] < 0) return;
    long row = rows - retained + i / row_words;
    long slot = ((long)positions[0] + row) % window;
    cache[slot * row_words + i % row_words] = src[row * row_words + i % row_words];
}

extern "C" __global__ void dsv_compress(
    const float* values, const float* scores, const void* ape, int ape_type,
    const void* norm, int norm_type, const float* factors, const int* positions,
    float* state, float* dst, long values_off, long scores_off, int first, int rows,
    int ratio, int dim, int rd, float theta, float eps, int overlap
) {
    int tid = threadIdx.x, width = overlap ? dim * 2 : dim;
    int count = overlap ? ratio * 2 : ratio;
    if (positions) first = positions[0];
    if (first < 0) return;
    float* past_v = state + values_off;
    float* past_s = state + scores_off;
    __shared__ float pooled[512], inv_rms;
    int produced = 0;
    for (int row = 0; row < rows; ++row) {
        int p = first + row;
        long si = (long)(p % count) * width, vi = (long)row * width;
        long ai = (long)(p % ratio) * width;
        for (int d = tid; d < width; d += blockDim.x) {
            past_v[si + d] = values[vi + d];
            past_s[si + d] = scores[vi + d] + dsv_dense(ape, ape_type, ai + d);
        }
        __syncthreads();
        if ((p + 1) % ratio != 0) continue;
        for (int d = tid; d < dim; d += blockDim.x) {
            float mx = -__builtin_inff();
            for (int j = 0; j < count; ++j) {
                int abs = p + 1 - count + j;
                if (abs < 0) continue;
                long i = (long)(abs % count) * width + (overlap && j >= ratio ? dim : 0) + d;
                mx = fmaxf(mx, past_s[i]);
            }
            float num = 0.0f, den = 0.0f;
            for (int j = 0; j < count; ++j) {
                int abs = p + 1 - count + j;
                if (abs < 0) continue;
                long i = (long)(abs % count) * width + (overlap && j >= ratio ? dim : 0) + d;
                float s = expf(past_s[i] - mx);
                den += s;
                num += s * past_v[i];
            }
            pooled[d] = num / den;
        }
        __syncthreads();
        if (tid == 0) {
            float sum = 0.0f;
            for (int d = 0; d < dim; ++d) sum += pooled[d] * pooled[d];
            inv_rms = rsqrtf(sum / dim + eps);
        }
        __syncthreads();
        for (int d = tid; d < dim; d += blockDim.x) pooled[d] *= inv_rms * dsv_dense(norm, norm_type, d);
        __syncthreads();
        float* out = dst + (long)produced++ * dim;
        for (int d = tid; d < dim - rd; d += blockDim.x) out[d] = pooled[d];
        for (int k = tid; k < rd / 2; k += blockDim.x) {
            int d = dim - rd + 2 * k;
            float angle = (p + 1 - ratio) * powf(theta, -2.0f * k / rd);
            if (factors) angle /= factors[k];
            float sn = sinf(angle), cs = cosf(angle), x = pooled[d], y = pooled[d + 1];
            out[d] = x * cs - y * sn;
            out[d + 1] = x * sn + y * cs;
        }
        __syncthreads();
    }
}

extern "C" __global__ void dsv_gather(
    const unsigned char* raw, const unsigned char* comp, const int* indices,
    __half* dst, int pos, int selected, int raw_window, long offset
) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    int n_raw = min(pos + 1, raw_window);
    if (i >= (long)(n_raw + selected) * 512) return;
    int r = i / 512, d = i % 512;
    float x = r < n_raw ? dsv_mixed_load(raw, (pos + 1 - n_raw + r) % raw_window, d)
        : dsv_mixed_load(comp + offset, indices ? indices[r - n_raw] : r - n_raw, d);
    dst[i] = __float2half(x);
}

extern "C" __global__ void dsv_copy_f16_to_f32(const __half* src, float* dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __half2float(src[i]);
}
