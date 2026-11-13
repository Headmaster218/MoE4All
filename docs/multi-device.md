# Vulkan layer pipelines

Select devices in execution order with `--set multi.pipeline=Vulkan0,Vulkan2`.
The engine partitions the model into contiguous layer ranges. Each device owns
its weights, KV, expert directory and pageable caches; only boundary activations
cross devices. Kernel capabilities are discovered separately for each device.

## Layer placement

Omit `multi.pipeline_layers` or set it to `auto` for startup placement. Before
loading model weights, the engine measures a bounded F16 matrix operation and
host-to-device/device-to-host copies on every selected GPU, checking their results.
Temporary probe allocations are released before loading the model.

The planner uses available device memory and the ordinary physical weight,
KV and runtime estimates. It scores contiguous ranges by compute time, estimated
expert-cache misses and activation transfers. One slot minimizes serial latency;
multiple slots balance the slowest pipeline stage. These startup estimates do
not change RAM/VRAM budgets or run during token generation. Physical loading and
its allocation fallback remain authoritative.

Explicit counts override measurement and automatic placement:

```text
--set multi.pipeline=Vulkan0,Vulkan2 --set multi.pipeline_layers=18,22
```

Counts must be positive, match the selected device count and sum to the model's
layer count. The CMD wizard accepts `auto` to clear previously saved counts.

## Expert residency

`paging.resident_layers` pins routed-expert layers. A pinned bank is immutable,
cannot be an LRU victim or a Prefill loan, and has no expert RAM mirror. Pageable
banks retain the GPU-owned VRAM/RAM directories and CPU/SSD recovery paths.
Other model weights remain resident. Prefill uses the same expert computation
with a different address provider; only pageable banks need upload readiness.
The target upload-lane count on each device is the smaller of three and its
longest consecutive pageable run, with physical-capacity fallback.

The pipeline supports the existing classic-Attention and Qwen3.5/3.6/3.8 stage
families and independent conversation slots. MTP, tensor/expert parallelism and
UMA multi-device allocation are separate capabilities. Embedding and vision can
use a selected device without splitting those modules into layers.
