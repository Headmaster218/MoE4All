// Contain C++ exceptions before they can unwind through Rust's C ABI.
// Driver aborts/device loss remain fatal in the upstream runtime; do not claim
// that catch(...) can recover from a DSP process/driver failure.
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <cstring>
#include "../native/ggml-b12549.h"
#include "../native/ggml-b12549-graph.h"

// Validate both the pinned commit and independently queried public graph fields before touching
// its optional cache key. Cache geometry/address stability is separately proved by the lowerer.
extern "C" bool m4a_npu_graph_uid(void *value, void *size_fn, void *count_fn, void *nodes_fn,
                                    const char *commit, uint64_t expected, uint64_t next) noexcept {
    if (!value || !size_fn || !count_fn || !nodes_fn || !commit ||
        std::strncmp(commit, "8af68d486", 9) != 0) return false;
    auto *g = static_cast<ggml_cgraph *>(value);
    const auto size = reinterpret_cast<int (*)(ggml_cgraph *)>(size_fn)(g);
    const auto count = reinterpret_cast<int (*)(ggml_cgraph *)>(count_fn)(g);
    const auto nodes = reinterpret_cast<ggml_tensor **(*)(ggml_cgraph *)>(nodes_fn)(g);
    if (size <= 0 || count < 0 || count > size || g->size != size || g->n_nodes != count ||
        g->nodes != nodes || g->n_leafs < 0 || g->n_leafs > size ||
        g->uid != expected) return false;
    g->uid = next;
    return true;
}

extern "C" bool m4a_npu_aliases_whole_tensor(void *value, void *destination) noexcept {
    const auto *a = static_cast<const ggml_tensor *>(value);
    const auto *b = static_cast<const ggml_tensor *>(destination);
    if (!a || !b || a->type != b->type) return false;
    const size_t element = a->type == GGML_TYPE_F16 ? 2 :
        (a->type == GGML_TYPE_F32 || a->type == GGML_TYPE_I32 ? 4 : 0);
    if (!element) return false;
    uint64_t an = 1, bn = 1;
    for (int i = 0; i < GGML_MAX_DIMS; ++i) {
        if (a->ne[i] <= 0 || b->ne[i] <= 0 ||
            uint64_t(a->ne[i]) > UINT64_MAX/an || uint64_t(b->ne[i]) > UINT64_MAX/bn) return false;
        if (an > SIZE_MAX/element || bn > SIZE_MAX/element) return false;
        if ((a->ne[i] > 1 && a->nb[i] != element * an) ||
            (b->ne[i] > 1 && b->nb[i] != element * bn)) return false;
        an *= uint64_t(a->ne[i]); bn *= uint64_t(b->ne[i]);
    }
    if (an != bn) return false;
    size_t ao = 0, bo = 0;
    while (a->view_src) { if (a->view_offs > SIZE_MAX-ao) return false; ao += a->view_offs; a = a->view_src; }
    while (b->view_src) { if (b->view_offs > SIZE_MAX-bo) return false; bo += b->view_offs; b = b->view_src; }
    return a == b && ao == bo;
}

// Only public ggml_tensor metadata is touched, on the host, after synchronize.
// No graph-private or DSP structures cross this view-retarget ABI. The header is pinned
// alongside the runtime; all shape/offset bounds are checked before mutation.
extern "C" bool m4a_npu_retarget_view(void *value, size_t bytes, size_t offset,
                                      int axis, int64_t extent) noexcept {
    auto *t = static_cast<ggml_tensor *>(value);
    if (!t || !t->view_src || !t->view_src->data || axis < 0 || axis >= 4 || extent <= 0 ||
        (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_F16)) return false;
    size_t last = offset;
    for (int i = 0; i < 4; ++i) {
        const auto n = i == axis ? extent : t->ne[i];
        if (n <= 0 || !t->nb[i] || size_t(n - 1) > (SIZE_MAX - last) / t->nb[i]) return false;
        last += size_t(n - 1) * t->nb[i];
    }
    if (last >= bytes || t->nb[0] > bytes - last) return false;
    t->ne[axis] = extent;
    if (axis == 0 && t->ne[1] == 1 && t->ne[2] == 1 && t->ne[3] == 1) {
        t->nb[1] = t->nb[0] * size_t(extent);
        t->nb[2] = t->nb[3] = t->nb[1];
    } else if (axis == 1 && t->ne[3] == 1 && t->nb[2] <= t->nb[1]) {
        // [head_dim, kv_len, n_kv, 1], same batch stride as reshape+permute.
        t->nb[3] = t->nb[1] * size_t(extent);
    }
    t->view_offs = offset;
    t->data = static_cast<char *>(t->view_src->data) + offset;
    return true;
}
extern "C" bool m4a_npu_same_shape(void *value,int64_t x,int64_t y) noexcept {
    const auto *t = static_cast<const ggml_tensor *>(value);
    return t && t->ne[0] == x && t->ne[1] == y && t->ne[2] == 1 && t->ne[3] == 1;
}

static thread_local char last_error[2048] = {};
static void save(const char *text) { std::snprintf(last_error,sizeof(last_error),"%s",text); }
template<class R,class F> static R guarded(F call,R failure) noexcept {
    last_error[0]=0;
    try { return call(); }
    catch(const std::exception &error) { save(error.what()); }
    catch(...) { save("unknown native C++ exception"); }
    return failure;
}
extern "C" const char *m4a_npu_last_error() noexcept { return last_error; }
extern "C" void *m4a_npu_call0(void *fn) noexcept {
    return guarded([=]{return reinterpret_cast<void *(*)()>(fn)();},static_cast<void *>(nullptr));
}
extern "C" void *m4a_npu_device_init(void *fn,void *device,const char *params) noexcept {
    return guarded([=]{return reinterpret_cast<void *(*)(void *,const char *)>(fn)(device,params);},static_cast<void *>(nullptr));
}
extern "C" void *m4a_npu_alloc_ctx(void *fn,void *context,void *backend) noexcept {
    return guarded([=]{return reinterpret_cast<void *(*)(void *,void *)>(fn)(context,backend);},static_cast<void *>(nullptr));
}
extern "C" void *m4a_npu_alloc_batch(void *fn,void *buft,void **tensors,int count) noexcept {
    return guarded([=]{return reinterpret_cast<void *(*)(void *,void **,int)>(fn)(buft,tensors,count);},static_cast<void *>(nullptr));
}
extern "C" int m4a_npu_compute(void *fn,void *backend,void *graph) noexcept {
    return guarded([=]{return reinterpret_cast<int (*)(void *,void *)>(fn)(backend,graph);},-1000);
}
extern "C" int m4a_npu_reinit_tensor(void *fn,void *value,const char *commit) noexcept {
    if (!fn || !value || !commit || std::strncmp(commit,"8af68d486",9)!=0) return -1001;
    auto *t=static_cast<ggml_tensor *>(value);
    if (!t->buffer || !t->data) return -1002;
    // The native owner may be a child of a multi-buffer bank. Use the tensor's
    // actual buffer and its public callback; never reset the whole shared bank.
    return guarded([=]{return reinterpret_cast<int (*)(void *,void *)>(fn)(t->buffer,t);},-1000);
}
// The pinned repacker is CPU-only. Query the real native allocation size: K
// quantization tiles can expand their scales, so raw GGUF bytes are not a bound.
extern "C" size_t m4a_npu_pack_expert(void *fn,void *alloc_fn,void *buft,const char *commit,
    int type,int64_t cols,int64_t rows,size_t block,size_t block_bytes,
    const uint8_t *raw,size_t raw_bytes,uint8_t *dst,size_t dst_bytes) noexcept {
    if (!fn || !alloc_fn || !buft || !commit || std::strcmp(commit,"8af68d486") ||
        cols<32 || rows<32 || cols%32 || rows%32 || !block || !block_bytes || size_t(cols)%block) return 0;
    if (!(type==2 || type==3 || type==6 || type==7 || type==8 || (type>=10 && type<=14))) return 0;
    if (size_t(cols)/block>SIZE_MAX/block_bytes) return 0;
    size_t row_bytes=size_t(cols)/block*block_bytes;
    if (size_t(rows)>SIZE_MAX/row_bytes) return 0;
    ggml_tensor t={}; t.type=static_cast<ggml_type>(type);
    t.ne[0]=cols;t.ne[1]=rows;t.ne[2]=t.ne[3]=1;
    t.nb[0]=block_bytes;t.nb[1]=row_bytes;t.nb[2]=t.nb[3]=row_bytes*size_t(rows);
    return guarded([&]()->size_t {
        const size_t size=reinterpret_cast<size_t (*)(void *,const ggml_tensor *)>(alloc_fn)(buft,&t);
        if (size<t.nb[2]) return 0;
        if (!raw_bytes && !dst_bytes) return size;
        if (!raw || !dst || raw_bytes!=t.nb[2] || dst_bytes!=size) return 0;
        t.data=dst;
        reinterpret_cast<void (*)(ggml_tensor *,const void *,size_t)>(fn)(&t,raw,raw_bytes);
        return size;
    },size_t(0));
}
extern "C" bool m4a_npu_write_packed(void *value,void *alloc_fn,void *buft,const char *commit,
    const uint8_t *src,size_t bytes) noexcept {
    auto *t=static_cast<ggml_tensor *>(value);
    if (!t || !t->data || !t->buffer || !alloc_fn || !buft || !commit ||
        std::strcmp(commit,"8af68d486") || !src || !bytes || t->view_src) return false;
    return guarded([&]{
        if (reinterpret_cast<size_t (*)(void *,const ggml_tensor *)>(alloc_fn)(buft,t)!=bytes) return false;
        std::memcpy(t->data,src,bytes);
        // b12549 htp-common.h/htp-ops.h: extra holds WEIGHT(1)|TILED(2).
        t->extra=reinterpret_cast<void *>(uintptr_t(t->extra)|uintptr_t(3));
        return true;
    },false);
}
extern "C" void *m4a_npu_workspace_new(void *fn,void *buffer_type) noexcept {
    return guarded([=]{return reinterpret_cast<void *(*)(void *)>(fn)(buffer_type);},static_cast<void *>(nullptr));
}
extern "C" bool m4a_npu_workspace_alloc(void *fn,void *workspace,void *graph) noexcept {
    return guarded([=]{return reinterpret_cast<bool (*)(void *,void *)>(fn)(workspace,graph);},false);
}
extern "C" void *m4a_npu_matmul_input(void *value) noexcept {
    const auto *t = static_cast<const ggml_tensor *>(value);
    return t && t->op == GGML_OP_MUL_MAT ? t->src[1] : nullptr;
}
static void *exception_fixture() { throw std::runtime_error("native exception fixture"); }
static size_t packed_fixture_size(void *,const ggml_tensor *t) {
    return t->type==GGML_TYPE_Q8_0 && t->ne[0]==32 && t->ne[1]==32 && t->nb[1]==34 ? 2048 : 0;
}
static void packed_fixture_copy(ggml_tensor *t,const void *raw,size_t n) {
    for(size_t i=0;i<2048;i++) static_cast<uint8_t *>(t->data)[i]=static_cast<const uint8_t *>(raw)[i%n]^0x55;
}
extern "C" int m4a_npu_packed_fixture_check() noexcept {
    uint8_t raw[1088]={},dst[2048]={},copy[2048]={};
    void *buft=reinterpret_cast<void *>(uintptr_t(1));
    void *pack=reinterpret_cast<void *>(&packed_fixture_copy),*size=reinterpret_cast<void *>(&packed_fixture_size);
    const char *commit="8af68d486";
    if(m4a_npu_pack_expert(pack,size,buft,commit,8,32,32,32,34,nullptr,0,nullptr,0)!=2048) return 1;
    if(m4a_npu_pack_expert(pack,size,buft,commit,8,32,32,32,34,raw,1088,dst,2047)!=0) return 2;
    if(m4a_npu_pack_expert(pack,size,buft,commit,8,32,32,32,34,raw,1088,dst,2048)!=2048) return 3;
    ggml_tensor t={};t.type=GGML_TYPE_Q8_0;t.ne[0]=t.ne[1]=32;t.nb[1]=34;t.data=copy;
    t.buffer=reinterpret_cast<ggml_backend_buffer *>(uintptr_t(1));
    if(m4a_npu_write_packed(&t,size,buft,commit,dst,2047)) return 4;
    if(!m4a_npu_write_packed(&t,size,buft,commit,dst,2048) || copy[2047]!=0x55 || uintptr_t(t.extra)!=3) return 5;
    if(m4a_npu_write_packed(&t,size,buft,"wrong",dst,2048)) return 6;
    return 0;
}
extern "C" int m4a_npu_exception_fixture_check() noexcept {
    return m4a_npu_call0(reinterpret_cast<void *>(&exception_fixture))==nullptr ? 1 : 0;
}
