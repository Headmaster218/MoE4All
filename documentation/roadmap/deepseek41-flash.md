# DeepSeek V4.1 Flash integration

Development branch: `codex/deepseek41-flash`, initially based on `7a07a1b1a`.
Refreshed integration base: `7bc510698` (2026-11-20), retaining the newly committed
shared host/platform changes. Only the adaptation commits were rebased; the original
checkout's uncommitted changes were left in place.

## Scope

Extend the existing shared model execution and Vulkan compute paths. Model-specific
mathematics and state dependencies belong in the model adapter. Common routing, FFN
math, kernel selection, resource ownership and execution remain common. Changes to
the runtime architecture or pipeline need a concrete discussion before implementation.

Current inspection support is **not runnable inference support**. The architecture is
not yet added to the runnable registry, so it cannot accidentally use V4's old graph.

## Implemented contract

`infr_llama::deepseek41::Layout` reads the upstream-format `deepseek41.*` metadata:

- Target layers exclude any appended draft-layer compression ratios.
- Compressed KV producers, index-query producers and candidate dependencies are explicit.
  Sharing compressed KV never removes a consumer's independent raw SWA window.
- Engram uses `ple.layers`, per-layer multipliers, global head offsets and one fused
  lookup tensor. Dimensions, bounds, nonoverlapping buckets and signed hash-product
  limits are checked. Legacy experimental metadata is rejected rather than guessed.
- The tensor check reads selected tensor-directory roles and shapes without reading
  weight payloads. It is not a numerical check or full graph validation.
- Source-local cut candidates are inspection facts. The existing planner still owns
  capacity, transfer, workload and placement decisions; no split is hard-coded.

The `deepseek41_inspect` example exercises the existing GGUF split loader and this
contract. It reports header facts, expert formats and ownership without creating a
compute backend or uploading weights.

## Next implementation packages

1. Extend shared expert MMQ descriptors/builds/dispatch for IQ1_M and IQ2_XXS,
   preserving existing IQ2_XS and paired address-ABI variants. Carry clamp semantics
   through ordinary/hit/miss/shared compute before extending optimized eligibility.
2. Implement V4.1 HC lag, CSA2 compression/indexing/selection and fused Engram math,
   with small numerical references and device row/state parameters. Feed common graph
   analysis, workspace, leases and operator selection rather than a second executor.
3. Close batched Prefill, independent Decode, cancellation and state-restore semantics
   before expanding retarget/replay/GPU-owned qualifications. Keep GPU directory/LRU
   ownership, exact CPU miss assistance, hit-first and qualified SDMA optimizations.
4. Add DeepSeek41V preprocessing/tower/aligner and model-independent multimodal span
   descriptions while preserving Qwen coordinate semantics and user image budgets.
5. Verify dependency-local multi-device boundaries and common session lifecycle.
   Any necessary boundary/state-schema extension must be reviewed as such; no separate
   V4.1 scheduler, cache manager or generation loop.

DSpark requires separate draft weights and its own mathematics. It does not gate
target-model text/vision integration and is not advertised as existing NextN support.

## Validation and resource coordination

Use `scripts/resource_lock.py --kind resource --owner <name> -- <foreground command>`
for builds and functional checks. Latency/throughput measurements use
`--kind performance`. Resource jobs may overlap; performance excludes both kinds.
Admission checks and marker creation share an OS-locked transaction. Pending
performance jobs block new resource arrivals while current holders drain.

The Windows development registry defaults to
`D:/AIinfr/infr/local-work/runtime/infr/resource-coordination`; `--root` provides an
explicit registry for another host or isolated tests. Commands must stay foreground
until their heavy work has finished. Crash-abandoned markers fail closed and require
owner inspection; the helper never deletes another job's marker or changes old clients.
Child work covered by an existing resource lease must not acquire another lease while
its parent waits for it. Release resource ownership before waiting for performance
admission; nested admission or an in-place resource-to-performance upgrade is unsupported.

Keep build/test/runtime artifacts under the host's existing shared generated-data
policy. Do not put build output in this worktree or copy the original model.

## Fixed references

- Official inference implementation:
  [deepseek-ai/DeepSeek-V4.1-Flash-1017, revision 08c8657f](https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017/tree/08c8657f02291e11b6f6b63e0e16014f8e748518/inference).
- Modern GGUF layout:
  [ISTA-DASLab, revision 65d53bc8](https://huggingface.co/ISTA-DASLab/DeepSeek-V4.1-Flash-1017-GSQ-RCO-GGUF/tree/65d53bc8be65123e255ff02f3ded958b6dbf54fd).
- Independent format/role comparison:
  [llama.cpp deepseek41.cpp, revision 5812201a](https://github.com/ggml-org/llama.cpp/blob/5812201a81008977ea079eaf86a3f9166eef9f10/src/models/deepseek41.cpp).

PR #199 is a source of local ideas and failure cases, not a numerical or performance
baseline. Its older weight names and unqualified batch execution are not imported.
