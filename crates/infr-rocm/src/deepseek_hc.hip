// Small DeepSeek V4 Hyper-Connection and Engram kernels. The stream layout is
// [token, stream, dim], with the destination stream fastest in the mixing matrix.
#define HC_MAX 8

__device__ __forceinline__ float dsv_dense(const void* ptr, int dtype, long index) {
    if (dtype == 0) return ((const float*)ptr)[index];
    if (dtype == 1) return __half2float(((const __half*)ptr)[index]);
    return __uint_as_float((unsigned int)((const unsigned short*)ptr)[index] << 16);
}

extern "C" __global__ void hyper_connect_mix(
    const float* mixes, const void* scale, int scale_type, const void* base, int base_type,
    float* pre, float* post, float* comb, int rows, int hc, float eps, int iterations
) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    int mix_dim = post ? hc * (2 + hc) : hc;
    const float* in = mixes + (long)row * mix_dim;
    const float s_pre = dsv_dense(scale, scale_type, 0);
    for (int h = 0; h < hc; ++h) {
        float z = in[h] * s_pre + dsv_dense(base, base_type, h);
        pre[(long)row * hc + h] = 1.0f / (1.0f + expf(-z)) + eps;
    }
    if (!post) return;
    float s_post = dsv_dense(scale, scale_type, 1);
    for (int h = 0; h < hc; ++h) {
        float z = in[hc + h] * s_post + dsv_dense(base, base_type, hc + h);
        post[(long)row * hc + h] = 2.0f / (1.0f + expf(-z));
    }
    float matrix[HC_MAX * HC_MAX];
    float s_comb = dsv_dense(scale, scale_type, 2);
    for (int src = 0; src < hc; ++src) {
        float max_logit = -__builtin_inff();
        for (int dst = 0; dst < hc; ++dst) {
            int i = src * hc + dst;
            int j = 2 * hc + i;
            matrix[i] = in[j] * s_comb + dsv_dense(base, base_type, j);
            max_logit = fmaxf(max_logit, matrix[i]);
        }
        float sum = 0.0f;
        for (int dst = 0; dst < hc; ++dst) {
            int i = src * hc + dst;
            matrix[i] = expf(matrix[i] - max_logit);
            sum += matrix[i];
        }
        for (int dst = 0; dst < hc; ++dst) matrix[src * hc + dst] = matrix[src * hc + dst] / sum + eps;
    }
    for (int pass = 0; pass < iterations; ++pass) {
        if (pass != 0) {
            for (int src = 0; src < hc; ++src) {
                float sum = 0.0f;
                for (int dst = 0; dst < hc; ++dst) sum += matrix[src * hc + dst];
                for (int dst = 0; dst < hc; ++dst) matrix[src * hc + dst] /= sum + eps;
            }
        }
        for (int dst = 0; dst < hc; ++dst) {
            float sum = 0.0f;
            for (int src = 0; src < hc; ++src) sum += matrix[src * hc + dst];
            for (int src = 0; src < hc; ++src) matrix[src * hc + dst] /= sum + eps;
        }
    }
    for (int i = 0; i < hc * hc; ++i) comb[(long)row * hc * hc + i] = matrix[i];
}

// A 16-lane subgroup owns one 4x4 matrix, with one register per cell.
__device__ __forceinline__ float hc4_sum(float cell, int first, int stride) {
    float sum = 0.0f;
    #pragma unroll
    for (int i = 0; i < 4; ++i) sum += __shfl(cell, first + i * stride, 16);
    return sum;
}

extern "C" __global__ void hyper_connect_mix_hc4(
    const float* mixes, const void* scale, int scale_type, const void* base, int base_type,
    float* pre, float* post, float* comb, int rows, int, float eps, int iterations
) {
    int id = blockIdx.x * blockDim.x + threadIdx.x;
    int row = id >> 4, lane = id & 15;
    if (row >= rows) return;
    const float* in = mixes + (long)row * 24;
    if (lane < 8) {
        float z = in[lane] * dsv_dense(scale, scale_type, lane >> 2)
            + dsv_dense(base, base_type, lane);
        float sig = 1.0f / (1.0f + expf(-z));
        if (lane < 4) pre[(long)row * 4 + lane] = sig + eps;
        else post[(long)row * 4 + lane - 4] = 2.0f * sig;
    }

    int first = lane & ~3, column = lane & 3;
    float cell = in[8 + lane] * dsv_dense(scale, scale_type, 2)
        + dsv_dense(base, base_type, 8 + lane);
    float max_logit = -__builtin_inff();
    #pragma unroll
    for (int i = 0; i < 4; ++i) max_logit = fmaxf(max_logit, __shfl(cell, first + i, 16));
    cell = expf(cell - max_logit);
    cell = cell / hc4_sum(cell, first, 1) + eps;

    // Keep the serial summation order and the first-pass column-only normalization.
    for (int pass = 0; pass < iterations; ++pass) {
        if (pass != 0) cell /= hc4_sum(cell, first, 1) + eps;
        cell /= hc4_sum(cell, column, 4) + eps;
    }
    comb[(long)row * 16 + lane] = cell;
}

extern "C" __global__ void hyper_connect_pre(
    const float* x, const float* weight, float* dst, int rows, int hc, int dim
) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)rows * dim) return;
    long row = i / dim;
    long base = row * hc * dim + i % dim;
    float sum = 0.0f;
    for (int stream = 0; stream < hc; ++stream) {
        sum = fmaf(x[base + (long)stream * dim], weight[row * hc + stream], sum);
    }
    dst[i] = sum;
}

extern "C" __global__ void hyper_connect_post(
    const float* x, const float* residual, const float* post, const float* comb,
    float* dst, int rows, int hc, int dim
) {
    long i = (long)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (long)rows * hc * dim) return;
    long row = i / (hc * dim);
    int stream = (i / dim) % hc;
    int d = i % dim;
    float sum = x[row * dim + d] * post[row * hc + stream];
    for (int src = 0; src < hc; ++src) {
        sum = fmaf(residual[(row * hc + src) * dim + d],
            comb[row * hc * hc + src * hc + stream], sum);
    }
    dst[i] = sum;
}

#define LOOKUP_BLOCK 128
extern "C" __global__ void normalized_lookup_inject(
    const float* x, const float* kv, const void* weight, int weight_type,
    const int* mask, int invert, float* dst, int hc, int dim, float eps
) {
    int row = blockIdx.x / hc, stream = blockIdx.x % hc, tid = threadIdx.x;
    long start = (long)blockIdx.x * dim;
    const float* in = x + start;
    float* out = dst + start;
    if (mask && ((mask[row] == 0) != (invert != 0))) {
        for (int i = tid; i < dim; i += LOOKUP_BLOCK) out[i] = in[i];
        return;
    }

    const float* keys = kv + ((long)row * (hc + 1) + stream) * dim;
    const float* value = keys + (long)(hc - stream) * dim;
    __shared__ float squares_x[LOOKUP_BLOCK], squares_k[LOOKUP_BLOCK], products[LOOKUP_BLOCK];
    __shared__ float gate;
    float xx = 0.0f, kk = 0.0f, dot = 0.0f;
    for (int i = tid; i < dim; i += LOOKUP_BLOCK) {
        float xv = in[i], kv = keys[i];
        xx += xv * xv;
        kk += kv * kv;
        dot += xv * kv * dsv_dense(weight, weight_type, (long)stream * dim + i);
    }
    squares_x[tid] = xx;
    squares_k[tid] = kk;
    products[tid] = dot;
    __syncthreads();
    for (int step = LOOKUP_BLOCK / 2; step != 0; step >>= 1) {
        if (tid < step) {
            squares_x[tid] += squares_x[tid + step];
            squares_k[tid] += squares_k[tid + step];
            products[tid] += products[tid + step];
        }
        __syncthreads();
    }
    if (tid == 0) {
        dot = products[0] * rsqrtf(squares_x[0] / dim + eps)
            * rsqrtf(squares_k[0] / dim + eps) * rsqrtf((float)dim);
        float root = copysignf(sqrtf(fmaxf(fabsf(dot), 1e-6f)), dot);
        gate = 1.0f / (1.0f + expf(-root));
    }
    __syncthreads();
    for (int i = tid; i < dim; i += LOOKUP_BLOCK) out[i] = in[i] + gate * value[i];
}
#undef LOOKUP_BLOCK
#undef HC_MAX
