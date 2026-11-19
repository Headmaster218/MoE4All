// Contain C++ exceptions before they can unwind through Rust's C ABI.
// Driver aborts/device loss remain fatal in the upstream runtime; do not claim
// that catch(...) can recover from a DSP process/driver failure.
#include <cstdio>
#include <exception>
#include <stdexcept>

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
extern "C" int m4a_npu_compute(void *fn,void *backend,void *graph) noexcept {
    return guarded([=]{return reinterpret_cast<int (*)(void *,void *)>(fn)(backend,graph);},-1000);
}
static void *exception_fixture() { throw std::runtime_error("native exception fixture"); }
extern "C" int m4a_npu_exception_fixture_check() noexcept {
    return m4a_npu_call0(reinterpret_cast<void *>(&exception_fixture))==nullptr ? 1 : 0;
}
