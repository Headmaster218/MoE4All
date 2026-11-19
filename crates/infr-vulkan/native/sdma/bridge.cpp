// Optional Windows SDK bridge. This file is MoE4All code; wkmi.lib is NOT vendored.
// See README.md for the separate AMD component terms and build instructions.
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>
#include <winternl.h>
#include <d3dkmthk.h>
#include <cstdint>
#include <vector>
#include <new>
#include <memory>
#include <cstdio>
#include "wkmi.h"
#include "dxcore_loader.h"

struct Context {
    D3DKMT_HANDLE adapter{}, device{}, context{}, sync{}, queue{};
    volatile uint64_t* progress{};
    uint64_t sequence{};
    bool hardware{};
    bool trace{};
    ~Context() {
        if (queue) { D3DKMT_DESTROYHWQUEUE x{}; x.hHwQueue=queue; D3DKMTDestroyHwQueue(&x); }
        if (context) { D3DKMT_DESTROYCONTEXT x{}; x.hContext=context; D3DKMTDestroyContext(&x); }
        if (sync && !hardware) { D3DKMT_DESTROYSYNCHRONIZATIONOBJECT x{}; x.hSyncObject=sync; D3DKMTDestroySynchronizationObject(&x); }
        if (device) { D3DKMT_DESTROYDEVICE x{}; x.hDevice=device; D3DKMTDestroyDevice(&x); }
        if (adapter) { D3DKMT_CLOSEADAPTER x{}; x.hAdapter=adapter; D3DKMTCloseAdapter(&x); }
    }
};
extern "C" __declspec(dllexport) uint32_t m4_sdma_abi() { return 1; }
extern "C" __declspec(dllexport) int32_t m4_sdma_open(uint64_t luid, Context** output, uint64_t* clock) noexcept {
    if (!output || !clock) return int32_t(0xc000000d);
    *output=nullptr; *clock=0;
    try {
        if (!wsl::thunk::dxcore::DxcoreLoader::Instance().Initialize()) return int32_t(0xc00000bb);
        auto c=std::make_unique<Context>();
        wchar_t trace[2]{};
        c->trace=GetEnvironmentVariableW(L"MOE4ALL_SDMA_TRACE",trace,2)==1 && trace[0]==L'1';
        auto fail=[](NTSTATUS s) { return int32_t(s); };
        D3DKMT_OPENADAPTERFROMLUID oa{}; memcpy(&oa.AdapterLuid,&luid,8);
        auto status=D3DKMTOpenAdapterFromLuid(&oa);
        if (status<0) return fail(status);
        c->adapter=oa.hAdapter;
        Wkmi::DeviceInfo info{};
        status=Wkmi::ParseAdapterInfo(c->adapter,&info);
        if (status<0) return fail(status);
        if (info.sdma_schedid.empty() || !info.gpu_counter_frequency) return fail(int32_t(0xc00000bb));
        int engine=info.sdma_schedid.front(), ordinal=Wkmi::EngineOrdinal(engine,&info);
        if (ordinal<0) return fail(int32_t(0xc00000bb));
        c->hardware=Wkmi::GetHwsEnabled(engine,&info);
        D3DKMT_CREATEDEVICE cd{}; cd.hAdapter=c->adapter;
        status=D3DKMTCreateDevice(&cd); if (status<0) return fail(status); c->device=cd.hDevice;
        std::vector<uint8_t> data(Wkmi::GetContextPrivDataSize());
        Wkmi::FillinContextPrivData(data.data(),info.state_shadowing_by_cpfw,engine,0,false);
        D3DKMT_CREATECONTEXTVIRTUAL cv{}; cv.hDevice=c->device; cv.NodeOrdinal=ordinal; cv.EngineAffinity=1;
        cv.ClientHint=D3DKMT_CLIENTHINT_OPENCL; cv.Flags.HwQueueSupported=c->hardware;
        cv.pPrivateDriverData=data.data(); cv.PrivateDriverDataSize=UINT(data.size());
        status=D3DKMTCreateContextVirtual(&cv); if (status<0) return fail(status); c->context=cv.hContext;
        if (c->hardware) {
            data.assign(Wkmi::GetHwQueuePrivDataSize(),0);
            Wkmi::FillinHwQueuePrivData(data.data(),info.state_shadowing_by_cpfw,Wkmi::kNormal,Wkmi::kHwQueuePm4);
            D3DKMT_CREATEHWQUEUE h{}; h.hHwContext=c->context; h.pPrivateDriverData=data.data(); h.PrivateDriverDataSize=UINT(data.size());
            status=D3DKMTCreateHwQueue(&h); if (status<0) return fail(status);
            c->queue=h.hHwQueue; c->sync=h.hHwQueueProgressFence; c->progress=(volatile uint64_t*)h.HwQueueProgressFenceCPUVirtualAddress;
        } else {
            D3DKMT_CREATESYNCHRONIZATIONOBJECT2 f{}; f.hDevice=c->device; f.Info.Type=D3DDDI_MONITORED_FENCE; f.Info.MonitoredFence.EngineAffinity=1;
            status=D3DKMTCreateSynchronizationObject2(&f); if (status<0) return fail(status);
            c->sync=f.hSyncObject; c->progress=(volatile uint64_t*)f.Info.MonitoredFence.FenceValueCPUVirtualAddress;
        }
        *clock=info.gpu_counter_frequency; *output=c.release(); return 0;
    } catch (...) { return int32_t(0xc0000017); }
}
extern "C" __declspec(dllexport) int32_t m4_sdma_submit(Context* c, uint64_t root, uint32_t bytes, uint64_t* ticket) noexcept {
    try {
        if (!c || !root || !bytes || !ticket || c->sequence==UINT64_MAX) return int32_t(0xc000000d);
        std::vector<uint8_t> data(Wkmi::GetSubmitPrivDataSize());
        Wkmi::FillinSubmitPrivData(data.data(),c->queue,root,bytes,c->hardware);
        uint64_t sequence=++c->sequence; MemoryBarrier(); NTSTATUS status;
        if (c->hardware) {
            D3DKMT_SUBMITCOMMANDTOHWQUEUE x{}; x.hHwQueue=c->queue; x.HwQueueProgressFenceId=sequence;
            x.CommandBuffer=root; x.CommandLength=bytes; x.pPrivateDriverData=data.data(); x.PrivateDriverDataSize=UINT(data.size());
            status=D3DKMTSubmitCommandToHwQueue(&x);
        } else {
            D3DKMT_SUBMITCOMMAND x{}; x.Commands=root; x.CommandLength=bytes; x.BroadcastContextCount=1; x.BroadcastContext[0]=c->context;
            x.pPrivateDriverData=data.data(); x.PrivateDriverDataSize=UINT(data.size()); status=D3DKMTSubmitCommand(&x);
            if (status>=0) {
                D3DKMT_SIGNALSYNCHRONIZATIONOBJECTFROMGPU f{}; f.hContext=c->context; f.ObjectCount=1;
                f.ObjectHandleArray=&c->sync; f.MonitoredFenceValueArray=&sequence; status=D3DKMTSignalSynchronizationObjectFromGpu(&f);
            }
        }
        *ticket=sequence;
        if(c->trace){std::fprintf(stderr,"[Native SDMA bridge] submit ticket=%llu bytes=%u status=%08x\n",(unsigned long long)sequence,bytes,(unsigned)status);std::fflush(stderr);}
        return int32_t(status);
    } catch (...) { return int32_t(0xc0000017); }
}
extern "C" __declspec(dllexport) uint64_t m4_sdma_progress(Context* c) noexcept { MemoryBarrier(); return c && c->progress ? *c->progress : 0; }
extern "C" __declspec(dllexport) void m4_sdma_close(Context* c) noexcept { delete c; }
