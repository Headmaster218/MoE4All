// Only this stream touches the cache. Plan pins every hit before admitting misses so
// all slots read by the following GEMVs remain valid for the entire route chunk.
#define EXPERT_PAGE_MAX 1024
struct ExpertPageEntry {
    unsigned long long bank, stamp;
    int expert, padding;
};
static_assert(sizeof(ExpertPageEntry) == 24, "Rust expert cache entry stride");

__device__ static void expert_page_sift(
    int* heap, const unsigned long long* age, int root, int size
) {
    for (int child = root * 2 + 1; child < size; child = root * 2 + 1) {
        if (child + 1 < size && age[heap[child + 1]] < age[heap[child]]) ++child;
        if (age[heap[root]] <= age[heap[child]]) break;
        int slot = heap[root];
        heap[root] = heap[child];
        heap[child] = slot;
        root = child;
    }
}

extern "C" __global__ void expert_page_plan(
    const int* ids, int routes, int experts, unsigned long long bank, long stride,
    ExpertPageEntry* entries, int* slot_map, int2* jobs, int* job_count,
    unsigned long long* stats
) {
    __shared__ int active[EXPERT_PAGE_MAX];
    __shared__ int heap[EXPERT_PAGE_MAX];
    __shared__ unsigned long long age[EXPERT_PAGE_MAX];
    const int tid = threadIdx.x;
    const unsigned long long now = stats[0] + 1;
    for (int e = tid; e < experts; e += blockDim.x) active[e] = -1;
    __syncthreads();
    for (int i = tid; i < routes; i += blockDim.x) {
        int e = ids[i];
        if ((unsigned)e < (unsigned)experts) atomicExch(&active[e], -2);
    }
    __syncthreads();
    for (int s = tid; s < experts; s += blockDim.x) {
        ExpertPageEntry entry = entries[s];
        if (entry.bank == bank && active[entry.expert] == -2) {
            active[entry.expert] = s;
            entry.stamp = now;
            entries[s].stamp = now;
        }
        age[s] = entry.stamp;
    }
    __syncthreads();
    if (tid != 0) return;

    int count = 0;
    unsigned long long hits = 0, evictions = 0;
    int size = 0;
    for (int s = 0; s < experts; ++s) {
        if (age[s] != now) heap[size++] = s;
    }
    for (int i = size / 2 - 1; i >= 0; --i) expert_page_sift(heap, age, i, size);
    for (int e = 0; e < experts; ++e) {
        int slot = active[e];
        if (slot == -1) continue;
        if (slot == -2) {
            // There are as many slots as logical experts in one bank, including all hits.
            slot = heap[0];
            heap[0] = heap[--size];
            expert_page_sift(heap, age, 0, size);
            evictions += age[slot] != 0;
            entries[slot] = {bank, now, e, 0};
            jobs[count++] = make_int2(e, slot);
        } else {
            ++hits;
        }
        slot_map[e] = slot;
    }
    *job_count = count;
    stats[0] = now;
    stats[1] += hits;
    stats[2] += count;
    stats[3] += evictions;
    stats[4] += (unsigned long long)count * stride;
}

extern "C" __global__ void expert_page_copy(
    const unsigned char* host_alias, unsigned char* arena, long source_stride, long slot_stride,
    const int2* jobs, const int* job_count
) {
    if (blockIdx.y >= *job_count) return;
    const int2 job = jobs[blockIdx.y];
    const unsigned char* src = host_alias + (long)job.x * source_stride;
    unsigned char* dst = arena + (long)job.y * slot_stride;
    const long start = (long)blockIdx.x * blockDim.x + threadIdx.x;
    const long step = (long)gridDim.x * blockDim.x;
    const auto alignment = reinterpret_cast<unsigned long long>(src)
                         | reinterpret_cast<unsigned long long>(dst) | (unsigned long long)source_stride;
    if (alignment % sizeof(uint4) == 0) {
        const uint4* in = reinterpret_cast<const uint4*>(src);
        uint4* out = reinterpret_cast<uint4*>(dst);
        for (long i = start; i < source_stride / (long)sizeof(uint4); i += step) out[i] = in[i];
    } else {
        for (long i = start; i < source_stride; i += step) dst[i] = src[i];
    }
}
