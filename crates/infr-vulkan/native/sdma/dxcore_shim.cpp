#include "dxcore_loader.h"
namespace wsl { namespace thunk { namespace dxcore {
DxcoreLoader::DxcoreLoader() : dxcore_handle_(nullptr) {
pfn_D3DKMTCreateAllocation2=nullptr;
pfn_D3DKMTDestroyAllocation2=nullptr;
pfn_D3DKMTMapGpuVirtualAddress=nullptr;
pfn_D3DKMTReserveGpuVirtualAddress=nullptr;
pfn_D3DKMTFreeGpuVirtualAddress=nullptr;
pfn_D3DKMTCreateDevice=nullptr;
pfn_D3DKMTDestroyDevice=nullptr;
pfn_D3DKMTEnumAdapters2=nullptr;
pfn_D3DKMTQueryAdapterInfo=nullptr;
pfn_D3DKMTCreateContextVirtual=nullptr;
pfn_D3DKMTDestroyContext=nullptr;
pfn_D3DKMTSubmitCommand=nullptr;
pfn_D3DKMTCreateSynchronizationObject2=nullptr;
pfn_D3DKMTDestroySynchronizationObject=nullptr;
pfn_D3DKMTQueryStatistics=nullptr;
pfn_D3DKMTEscape=nullptr;
pfn_D3DKMTLock2=nullptr;
pfn_D3DKMTUnlock2=nullptr;
pfn_D3DKMTCreatePagingQueue=nullptr;
pfn_D3DKMTDestroyPagingQueue=nullptr;
pfn_D3DKMTWaitForSynchronizationObjectFromGpu=nullptr;
pfn_D3DKMTSignalSynchronizationObjectFromGpu=nullptr;
pfn_D3DKMTWaitForSynchronizationObjectFromCpu=nullptr;
pfn_D3DKMTQueryClockCalibration=nullptr;
pfn_D3DKMTMakeResident=nullptr;
pfn_D3DKMTEvict=nullptr;
pfn_D3DKMTShareObjects=nullptr;
pfn_D3DKMTQueryResourceInfoFromNtHandle=nullptr;
pfn_D3DKMTOpenResourceFromNtHandle=nullptr;
pfn_D3DKMTOpenSyncObjectFromNtHandle2=nullptr;
pfn_D3DKMTCreateHwQueue=nullptr;
pfn_D3DKMTDestroyHwQueue=nullptr;
pfn_D3DKMTSubmitCommandToHwQueue=nullptr;
pfn_D3DKMTEnumAdapters3=nullptr;
pfn_D3DKMTEnumProcesses=nullptr;
pfn_D3DKMTQueryVideoMemoryInfo=nullptr;
}
DxcoreLoader::~DxcoreLoader(){ Shutdown(); }
bool DxcoreLoader::Initialize(){
 std::call_once(init_flag_,[this]{
  dxcore_handle_=LoadLibraryExW(L"gdi32.dll",nullptr,LOAD_LIBRARY_SEARCH_SYSTEM32);
  if(dxcore_handle_ && !LoadDxcoreApis())Shutdown();
 });
 return dxcore_handle_!=nullptr;
}
void DxcoreLoader::Shutdown(){if(dxcore_handle_){FreeLibrary((HMODULE)dxcore_handle_);dxcore_handle_=nullptr;}}
bool DxcoreLoader::LoadDxcoreApis(){
pfn_D3DKMTCreateAllocation2=reinterpret_cast<PFND3DKMTCreateAllocation2*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTCreateAllocation2"));
pfn_D3DKMTDestroyAllocation2=reinterpret_cast<PFND3DKMTDestroyAllocation2*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTDestroyAllocation2"));
pfn_D3DKMTMapGpuVirtualAddress=reinterpret_cast<PFND3DKMTMapGpuVirtualAddress*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTMapGpuVirtualAddress"));
pfn_D3DKMTReserveGpuVirtualAddress=reinterpret_cast<PFND3DKMTReserveGpuVirtualAddress*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTReserveGpuVirtualAddress"));
pfn_D3DKMTFreeGpuVirtualAddress=reinterpret_cast<PFND3DKMTFreeGpuVirtualAddress*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTFreeGpuVirtualAddress"));
pfn_D3DKMTCreateDevice=reinterpret_cast<PFND3DKMTCreateDevice*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTCreateDevice"));
pfn_D3DKMTDestroyDevice=reinterpret_cast<PFND3DKMTDestroyDevice*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTDestroyDevice"));
pfn_D3DKMTEnumAdapters2=reinterpret_cast<PFND3DKMTEnumAdapters2*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTEnumAdapters2"));
pfn_D3DKMTQueryAdapterInfo=reinterpret_cast<PFND3DKMTQueryAdapterInfo*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTQueryAdapterInfo"));
pfn_D3DKMTCreateContextVirtual=reinterpret_cast<PFND3DKMTCreateContextVirtual*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTCreateContextVirtual"));
pfn_D3DKMTDestroyContext=reinterpret_cast<PFND3DKMTDestroyContext*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTDestroyContext"));
pfn_D3DKMTSubmitCommand=reinterpret_cast<PFND3DKMTSubmitCommand*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTSubmitCommand"));
pfn_D3DKMTCreateSynchronizationObject2=reinterpret_cast<PFND3DKMTCreateSynchronizationObject2*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTCreateSynchronizationObject2"));
pfn_D3DKMTDestroySynchronizationObject=reinterpret_cast<PFND3DKMTDestroySynchronizationObject*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTDestroySynchronizationObject"));
pfn_D3DKMTQueryStatistics=reinterpret_cast<PFND3DKMTQueryStatistics*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTQueryStatistics"));
pfn_D3DKMTEscape=reinterpret_cast<PFND3DKMTEscape*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTEscape"));
pfn_D3DKMTLock2=reinterpret_cast<PFND3DKMTLock2*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTLock2"));
pfn_D3DKMTUnlock2=reinterpret_cast<PFND3DKMTUnlock2*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTUnlock2"));
pfn_D3DKMTCreatePagingQueue=reinterpret_cast<PFND3DKMTCreatePagingQueue*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTCreatePagingQueue"));
pfn_D3DKMTDestroyPagingQueue=reinterpret_cast<PFND3DKMTDestroyPagingQueue*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTDestroyPagingQueue"));
pfn_D3DKMTWaitForSynchronizationObjectFromGpu=reinterpret_cast<PFND3DKMTWaitForSynchronizationObjectFromGpu*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTWaitForSynchronizationObjectFromGpu"));
pfn_D3DKMTSignalSynchronizationObjectFromGpu=reinterpret_cast<PFND3DKMTSignalSynchronizationObjectFromGpu*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTSignalSynchronizationObjectFromGpu"));
pfn_D3DKMTWaitForSynchronizationObjectFromCpu=reinterpret_cast<PFND3DKMTWaitForSynchronizationObjectFromCpu*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTWaitForSynchronizationObjectFromCpu"));
pfn_D3DKMTQueryClockCalibration=reinterpret_cast<PFND3DKMTQueryClockCalibration*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTQueryClockCalibration"));
pfn_D3DKMTMakeResident=reinterpret_cast<PFND3DKMTMakeResident*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTMakeResident"));
pfn_D3DKMTEvict=reinterpret_cast<PFND3DKMTEvict*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTEvict"));
pfn_D3DKMTShareObjects=reinterpret_cast<PFND3DKMTShareObjects*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTShareObjects"));
pfn_D3DKMTQueryResourceInfoFromNtHandle=reinterpret_cast<PFND3DKMTQueryResourceInfoFromNtHandle*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTQueryResourceInfoFromNtHandle"));
pfn_D3DKMTOpenResourceFromNtHandle=reinterpret_cast<PFND3DKMTOpenResourceFromNtHandle*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTOpenResourceFromNtHandle"));
pfn_D3DKMTOpenSyncObjectFromNtHandle2=reinterpret_cast<PFND3DKMTOpenSyncObjectFromNtHandle2*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTOpenSyncObjectFromNtHandle2"));
pfn_D3DKMTCreateHwQueue=reinterpret_cast<PFND3DKMTCreateHwQueue*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTCreateHwQueue"));
pfn_D3DKMTDestroyHwQueue=reinterpret_cast<PFND3DKMTDestroyHwQueue*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTDestroyHwQueue"));
pfn_D3DKMTSubmitCommandToHwQueue=reinterpret_cast<PFND3DKMTSubmitCommandToHwQueue*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTSubmitCommandToHwQueue"));
pfn_D3DKMTEnumAdapters3=reinterpret_cast<PFND3DKMTEnumAdapters3*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTEnumAdapters3"));
pfn_D3DKMTEnumProcesses=reinterpret_cast<PFND3DKMTEnumProcesses*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTEnumProcesses"));
pfn_D3DKMTQueryVideoMemoryInfo=reinterpret_cast<PFND3DKMTQueryVideoMemoryInfo*>(GetProcAddress((HMODULE)dxcore_handle_,"D3DKMTQueryVideoMemoryInfo"));
return pfn_D3DKMTQueryAdapterInfo && pfn_D3DKMTEscape;
}
} } }
