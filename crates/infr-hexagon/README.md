# Native Hexagon backend

The engine owns model loading, semantic IR, sampling and fixed device placement.
The optional b12549 (`8af68d486`) GGML libraries supply native HVX/HMX operators.
They must match the pinned public tensor header used by the checked C++ bridge.
There is no runtime CPU compute fallback.

## Routed MoE

MoE uses the same model graph, session, KV handling and sampler as dense text.
The backend lowers `MoeFfn`; it does not load a second model or run a vendor
model runner. Routing, Gate/Up/activation/Down and weighted accumulation execute
on the selected NPU. The host reads compact routing assignments, supplies the
requested expert bytes, and groups assignments to reuse each selected weight.
Top-k accumulation order is preserved after grouping.

Routed expert banks use the common `infr-core::routed_experts` source contract
and existing HostPager/BlockIo. A fully cached size class is read once; partial
classes are demand filled, and a zero-byte cache streams selected experts from
the model file. Fixed/shared weights stay resident. Native expert allocations
cover the current routed operation, not a duplicate of every expert bank.
The same execution path is used at every cache capacity. Ordinary backends which
do not opt into deferred sources retain their existing storage planning.

The initial lowering covers ordinary top-k, selection-only bias, externally
selected IDs, all three router gating functions, fused or separate Gate/Up,
input-weighted routing and shared-expert addition. Group-limited routing is
explicitly rejected before the routed operation; it never falls back to CPU.
Other model operators and quantization formats must also be supported by the
backend. Supporting MoE semantics does not imply support for every model family.

For bounded-cache diagnostics use `npu-run --expert-cache-mib N`; zero selects
file streaming. JSON includes cache capacity, source hits/misses and file-read
bytes. These are logical file reads, not proof of physical storage traffic;
Linux/Android process I/O counters are included separately. `--cold-file`
requests eviction of reclaimable cache for this model only, without clearing
global OS caches. Native runtime errors end the session; no partial forward is
retried.

## Execution and memory

- Single-row Decode plans opt into the common serial-plan retarget interface.
  The plan retains its IR, native graph and external allocation leases. After
  the previous execution drains, KV write offsets, actual attention length and
  sliding-window masks are updated. Rebinding storage rebuilds native pointers.
- By default, direct graph execution resolves native command parameters on each call. It
  does **not** replay a cached command using stale KV geometry. Graph metadata
  and allocated intermediate storage remain reusable across Decode positions.
- A single-device graph allocator allocates intermediates by liveness. New
  lowerings replan offsets while reusing device buffers. This path does not call
  GGML's multi-backend scheduler, which requires a CPU backend as its last entry.
  All nodes are checked against the selected NPU before execution; no CPU plugin
  is required or loaded. At most one idle workspace is retained per backend;
  active plans cannot borrow the same workspace. Explicit transient release and
  backend destruction free it without changing persistent model state.
- GDN and convolution history keep their native layouts. Upload, partial upload,
  download and generic graph consumers retain canonical engine semantics.
  No per-token CPU state copy is introduced.
- Newly used static weights share native buffers, sized with the runtime's
  tiled allocation size and alignment. Normal groups are bounded to 128 MiB;
  an oversized tensor stays independent. Tensor/plan leases keep the bank alive
  until its last consumer disappears. Unused headless-Prefill weights remain
  deferred, and mutable KV/recurrent state is not placed in weight banks.
  This reduces FastRPC buffers and DSP mapping-cache churn without changing
  quantization, operator selection or the public buffer API.
- Producer shapes are retained and safe full internal copies may become aliases.
  Partial/in-place copies remain ordered physical writes. GDN state writeback
  is adjacent to the producing operation to expose native fusion opportunities.
- Linear roots are recorded in engine order to keep independent Q/K/V and
  Gate/Up projections adjacent with identical input tensors. Native compute
  still performs operator fusion; the multi-backend scheduler and its graph
  reorder pass are not used.

### Experimental native preparation

`with_native_preparation(true)` or diagnostic `npu-run --native-cache` enables
preparation for the exact pinned runtime only. It is off by default pending HTP
hardware acceptance. The JSON `native_cache` field records the request, not a
measured cache-hit counter.

Only graphs certified by the common serial Decode plan can prepare native parameters.
Ordinary scalar writes to F16 KV use SET_ROWS with a dynamic index; both F32 and
F16 producer values are supported without discarding prior F16 rounding. Attention shapes
stay fixed within 32-token buckets; masks hide future/window-excluded positions,
and invalid future KV tails are cleared before use. A bucket change, rewind,
rebind or weight update receives a new unique native UID. Serial graphs without KV
may also reuse native parameters. Prefill, VERIFY, independent-row batches, unsupported geometry
and unknown ABI keep their existing lowering before execution. Runtime errors
never trigger a token retry or device fallback. The checked private graph layout
stays in the C++ bridge; Rust continues to hold opaque handles.

## Tests and measurement

Ignored native-ABI tests can use the checksum-qualified b12549 CPU plugin via
`INFR_GGML_ABI_TEST_DIR`. They verify arithmetic, KV positions, sliding masks,
rebinding, state I/O, workspace release, 64/128/256-row recurrent Prefill followed
by Decode, and complete Qwen3.5-2B greedy output against the shared CPU runner
when `INFR_NPU_MODEL_TEST` names that model. These are CPU ABI oracle tests,
not NPU hardware measurements.

`npu-run --prefill-sweep` measures 64/128/256/512/1024 rows with the same prompt and fresh
sequence state. It warms native weights first; `--no-warmup` requests cold cases.
The ordinary default remains cold and 64 rows; `--warmup` opts into a warmed run.
Use a prompt longer than 1024 tokens to exercise every full chunk size.
No new default is chosen without device measurements.

`npu-probe --mapping-churn true` with `GGML_HEXAGON_VMEM=64m` exercises live
buffer preservation while new mappings and a larger workspace are introduced.
It checks actual output values, not the native slot index or mapping-failure cause.

The optional Linux-hosted `scripts/build-hexagon-htp.py` rebuilds a DSP library
using an existing SDK 6.7 / tools 21 and a checksum-qualified b12549 source
snapshot. Its only runtime change widens the 64-slot mapping reuse mask from
32 to 64 bits. Supply source/archive/SDK paths and explicit work/cache/output
directories under the shared work root; run under resource admission. It does
not download an SDK, change the host ABI or enable any tracing. The snapshot is
restored after building. `build-npu-probe.py --htp-runtime DIR` can package that
qualified output and records its provenance; unselected DSP architectures keep
their original libraries. The stock prebuilt runtime remains the default.
Fixing this confirmed mask boundary does not establish the cause of a device's
IOVA allocation failure or complete-model numerical variability.

`--profile --json` enables host Compile/Lower/Retarget/Compute-and-wait counters,
workspace high water and native preparation qualification/decline counts. These
counts verify that the requested path qualified, not DSP cache hits. Profiling is
off by default. These counters include
native host submission/synchronization and cannot identify pure DSP kernel time.
Use `GGML_HEXAGON_PROFILE=1` and `RUST_LOG=warn,infr_hexagon=debug` on a separate
short run for native operator timings,
then compare final speed with profiling disabled and identical model/input.
`GGML_HEXAGON_PROFILE=3` additionally traces DSP buffer preparation; its large
logs perturb wall speed. Compare DSP batch, buffer-preparation and operator
times separately. Thread events overlap and cannot all be added as latency.
`RUST_LOG=warn,infr_hexagon_logits=debug` records the top two candidates and
nonfinite count of large F32 outputs already downloaded by the runner. For
`npu-run`, add `--host-logits` to download the full logits rather than a compact
native Argmax ID. This diagnostic uses the host sampler and extra readback;
compare its output, not its wall speed, with ordinary inference. Both controls
are off by default.
`npu-run --check-argmax` explicitly preserves and reads the F32 input consumed by
native Argmax. Add `RUST_LOG=warn,infr_hexagon_argmax=debug` to print the comparison.
Ordinary debug logging and native operator profiling do not enable this check or
change graph lifetimes. It is separate from `--host-logits`, which selects tokens
on the host instead.
JSON results include actual generated token IDs and decoded text. The first
sweep case has no previous output to compare, so its comparison field is null.

Initial Prefill can include deferred native weight allocation, upload and
repacking; model-file parsing alone does not imply those steps already happened.
Actual v73/v75 correctness and speed acceptance remains a separate hardware step.
