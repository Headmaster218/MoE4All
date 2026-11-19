# Optional Windows SDMA bridge

`MoE4All.SDMA.dll` exposes only versioned C handles for the Windows SDMA queue.
The engine loads it beside its executable, checks the adapter LUID and actual
features, and verifies copies before admission. No GPU-name allowlist is used.
Missing, unsupported or failed admission retains the existing CU transport.
Linux, macOS, Android and CPU builds do not depend on this component.

`bridge.cpp` and `dxcore_shim.cpp` are MoE4All code. The AMD API headers retain
their MIT/SPDX notices. **The prebuilt `wkmi.lib` has separate AMD terms and is
not included in this repository.** Building a bridge requires supplying an
already obtained SDK library; ordinary Cargo builds do not download it.

API reference: ROCm/rocm-systems,
`shared/amdgpu-windows-interop/wkmi/wkmi.h` (blob
`fd48f6fca1788b33ab9e6f74031083fc040657e1`).
Binary component terms:
https://github.com/ROCm/rocm-systems/blob/develop/shared/amdgpu-windows-interop/LICENSE

Build with `scripts/build-native-sdma.ps1 -WkmiLibrary <absolute-sdk-lib>
-OutputDirectory <absolute-output-directory> -WorkDirectory <absolute-scratch-directory>`. This creates a separate optional
DLL, never links the SDK into the portable engine, and does not change drivers.
Distribution of the SDK-containing component must retain its separate terms;
the local integration experiment does not publish or redistribute it.

Automatic transport is enabled by default. `--set kernels.vulkan.gpu_sdma=false`
keeps the original CU/GU implementation for comparisons or driver diagnosis.
Admission requires a matching AMD Windows adapter, a native SDMA engine, device
shader clock, coherent BDA command storage and imported sources, and a successful
copy/replay/retirement probe. Sources that need CPU service keep that service.
Each directly copied role must be four-byte aligned and fit the SDMA linear
packet limit (`0x3ffffc` bytes); unsupported layouts retain the old transport.
IBs and CPU-visible job tables use coherent BDA storage inside the existing
unified Runtime budget. A mixed arena selects mapped shards for this metadata;
ordinary compute workspaces keep their existing placement.
Bulk Prefill retains its existing lane/hit-first policy; the new transport is
used by autonomous hit-first Prefill with single-span imported expert roles.
Multi-span or mixed CPU-source Prefill retains the original CU recovery path.
Packed multi-token chains that repeat one command-buffer image in a submission
also select the existing CU branch before submission; ordinary one-token
submissions keep native DMA. Reusing a command across drained submissions is
supported and covered by the functional probe.
Once a forward has executed, a device error is reported; it is never silently
re-executed against already modified KV/state.

For local diagnosis, `MOE4ALL_SDMA_TRACE=1` logs actual bridge submissions and
their IB byte counts. `RUST_LOG=info,infr_vulkan::native_sdma=debug` also records
the number of layers in each command. A successful admission probe alone does
not prove that a model selected the transport. Disable both diagnostics for
performance measurements.
