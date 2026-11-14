# Unified N-device MoE runtime — authoritative objective

Updated 2026-11-15 after the original integration was incorrectly narrowed to
sharing an ordinary Decode helper. This section is the completion contract.
The historical partial implementation and measurements below do not replace it.

## Complete objective

All supported ordinary MoE inference uses **one runtime**. Its device list has
length N; a single device is N=1, with zero cross-device activation edges.
Device count changes placement, microbatch sizing and edges, never selects a
second request manager, session cache, scheduler or generation loop.

The runtime shares request admission, logical sessions, phase scheduling,
Prefill, Decode, checkpoint/prefix/SSD recovery, cancellation, token ACK and
sampling controls. Device executors own their layer ranges and state shards.
Backend capabilities and model boundary-state adapters supply genuine differences
(Attention/MLA/recurrent state, HC residuals, optional PLE, dtype and kernel
support). A model-name whitelist must not decide whether an ordinary MoE enters
the unified runtime. Choosing a different qualified kernel is not another runtime.

Preserve the effective optimizations from both previous paths: GPU-owned expert
residency/LRU, permanent and paged banks, GPU self-copy and exact CPU-assisted
miss recovery, fast Prefill/MMQ, layer lanes, whole-stage recordings, CPU plan
reuse, next-command preparation, resource-generation checks, KV growth, activation
co-submission, independent-row batching and cross-device microbatch pipelines.
Single-device execution must not acquire unnecessary transfer or wake work.

API, conversation, direct generation and manual/automatic benchmark frontends
use the same runtime construction and session operations. Existing backend and
single-device UMA support must not regress. Device limitations are explicit
capabilities, not implicit fallbacks to a separate ordinary-MoE engine.

MTP/Lookup remain the previously agreed subsequent strategy work. Preserve their
existing behavior and isolate their strategy interfaces; they do not justify
retaining two ordinary-MoE runtimes. Automatic permanent-layer/host-import layout
tuning is subsequent storage work, distinct from existing contiguous placement.

## Implementation and completion ledger

| Item | Required result | State |
| --- | --- | --- |
| R0 | Restore the full original objective and structural acceptance checks | documented |
| R1 | One runtime builder for implicit N=1, explicit N=1 and N>1 | pending |
| R2 | One admission/session/slot manager; device state is a session shard | pending |
| R3 | One Prefill/Decode scheduler, retaining device batching and stage pipelines | pending |
| R4 | Shared prefix seed, continuation, recurrent checkpoints and SSD recovery across all shards | pending |
| R5 | Unified device execution/preparation/replay; preserve and qualify both paths' fast policies | partial helper only |
| R6 | Capability-based boundary state for every supported ordinary MoE architecture | pending |
| R7 | Route run/serve/conversation/manual and automatic benchmark through the runtime | pending |
| R8 | Remove or delegate duplicate ordinary-MoE managers/loops; check feature parity | pending |
| R9 | Structural/unit/module coverage, then 35B and FlashNext correctness/performance acceptance | pending |

### Current integration work (2026-11-15)

The common `MoERuntime` builder now represents implicit/explicit N=1 and N>1
with the same coordinator and stage workers. Frontend migration is **not yet
complete**; the legacy normal-MoE admission/generation routes must still delegate
to it before R1/R7/R8 can pass. This is a foundation milestone, not completion.

Implemented in that runtime: coordinated prefix selection/seed and recurrent
checkpoint boundaries, disagreement reset before execution, idle slot retention,
lane reservations for shared benchmark backgrounds, pure Prefill with an unfed
frontier, request-local ACK/cancellation, active-forward timing, device-owner
queries/auxiliary clients, and layer-namespaced cold-cache files under one root
quota. These remain subject to full frontend/SSD/phase-change qualification.
Independent Decode state-row support is distinct from sequential Prefill rows;
unsupported row bindings stay as ordered tasks inside the same runtime.

Validation so far: 461 library unit tests passed, 13 hardware tests ignored.
35B GPU module tests passed for N=1 and N=2, two independent lanes: clone a
6,143-token common frontier, Prefill 12 new tokens per lane, then compare 64
generated token IDs with fresh Prefill at the **same chunk/checkpoint boundaries**.
These debug-build module tests qualify correctness, not end-to-end throughput.
An earlier comparison used different chunk boundaries and diverged after two
tokens; its failed evidence is retained. Aligning the boundaries passed for both
device counts without changing the state-copy implementation.

Evidence: `local-work/evidence/infr/20261115-020000-all-moe-runtime-04c1/`.
Next: complete the compatibility facade/frontends and grammar delivery, qualify
owned-range Prefill/replay policies, then 35B performance and FlashNext. Do not
advance the structural acceptance boxes merely because these module tests pass.

The implementation order may change to respect dependencies. Every step must
update this ledger with actual code and evidence. A temporary adapter is a
migration step, not permission to mark its remaining work as subsequent scope.
Newly discovered issues do not replace the objective. Record a real architecture
blocker explicitly and continue independent work; do not silently reduce scope.

## Structural acceptance — required before declaring completion

- [ ] Implicit one-device and explicit one-device configurations construct the
  same runtime and exercise the same scheduling/cache policies.
- [ ] There is no normal-MoE entry branch choosing ParallelSeam versus
  PipelineEngine based on whether a device list was supplied.
- [ ] Every supported ordinary MoE enters the runtime; state/operation capability
  fallbacks stay inside it. N=1 must not inherit an unnecessary multi-device
  architecture prohibition.
- [ ] N=1/2/N placement shares admission, phase control, cancellation, ACK,
  cleanup and per-lane sampling contracts. Interface/module coverage includes
  1/2/4/8 lanes; hardware tests may use a smaller capacity-qualified set.
- [ ] A common prefix is Prefilled once, cloned into each device's local KV and
  recurrent-state shards, then extended with lane-specific suffixes. All shard
  restore/seed results agree before Decode begins; no writable KV is shared
  accidentally between lanes.
- [ ] Short/long Prefill, scalar/batched Decode, KV-segment growth, slot reuse,
  vision/embedding interruptions, request failure and cancellation preserve state
  and release resources exactly once.
- [ ] Whole-stage graph/preparation qualification uses owned layer ranges and
  capabilities; qualified single-device optimizations are not excluded merely
  because a stage owns less than the complete model.
- [ ] Frontend statistics distinguish queue/Prefill/Decode and do not count
  interrupted Decode time as active generation work.
- [ ] Supported backend and model behavior remains available. Any real missing
  boundary-state capability is implemented or explicitly unresolved, never
  hidden by model-only routing to a second ordinary runtime.
- [ ] Duplicate ordinary execution loops are removed/delegated; retaining the
  two old managers behind a common forward function does not pass acceptance.

## Validation and local commits

Use existing caches and the workspace disk policy. Own D:/cpuandram.lock for
compilation/tests or other work exceeding one CPU core or 512 MiB RAM; serialize
GPU tests and preserve unrelated services. No subagents are requested.

Start with structural and CPU/state fixtures, then GPU module parity for classic
Attention, MLA, recurrent/hybrid and optional-HC/PLE families and relevant dtypes.
Use **35B first**, including output/state correctness and untraced same-condition
single/multi-lane performance. Then **FlashNext 4.27bpw, real 30K,
x1/x2/x4/x8** where capacity allows. Inspect lower-level useful gains and require
no end-to-end regression; investigate regressions instead of accepting a slower
common path. Commit qualified useful changes separately, locally.

Tests of 35B and FlashNext are validation samples, not the implementation scope.
Equality against a previously slow pipeline is a regression check, not proof
that the integration or optimization transfer is complete. Preserve failed
experiments, parameters, executable identities and unresolved issues.

## Historical partial implementation and measurements

The following records describe the earlier helper migration and its limited
validation. Their completed boxes do **not** mean R1–R9 above are complete.

Baseline: `ca621c11d`, branch `feat/multidevice-runtime`.

## Scope and acceptance

- [x] Share ordinary Vulkan token-row graph preparation and execution between
  local request cohorts and layer-pipeline workers, including one active row.
- [x] Retain single-device prefix/SSD KV, recurrent checkpoints, cancellation,
  token ACK and per-request sampling policies in the existing session manager.
- [x] Retain device-local workers, activation co-submission and predictive wake.
- [x] Qualify 35B correctness and untraced performance against the baseline.
- [x] Measure FlashNext 4.27bpw, real 30K, x1/x2/x4/x8 on two XTX devices,
  with the explicit validation placement below.
- [x] Keep independent local commits, raw evidence and executable identities.

The migration is the qualified ordinary token-row device forward. A single device
owns `0..n_layer`; multiple devices own disjoint layer intervals and exchange
activations. Session KV and sampler ownership are borrowed, never copied into a
second coordinator. A single device does not acquire a cross-device queue.

The two higher-level session managers remain. Low-level serial compatibility
entries, constraints/hidden capture, mixed short-Prefill, MTP/Verify and other
backends retain their existing phase/capability paths. This work does not claim
that every historical runner branch or every entry point has been removed.
Supported ordinary single-slot serving now enters the same executor without
increasing its slot count or KV budget. MTP, Lookup priority and unqualified
models retain their previous capability checks.

Automatic permanent-layer/host-import planning remains a separate step.

## Retained and corrected behavior

The common executor retains whole-graph policy, staged PLE input, independent-row
CPU plan reuse, safe command lookahead, MRoPE and GPU expert ownership. Prepared
packets validate row positions, K/V owner identities, committed KV depth and
baked sampling parameters. KV growth, new slots and unsupported graph operations
rebuild normally. Future packets record commands only; they cannot run before
ACK or grow KV speculatively.

The first local adapter repeated about 0.65 ms of scalar CPU plan analysis and
regressed 35B. A scalar static-template contract now reuses that analysis only
while the Attention scratch geometry remains valid. It invalidates GPU recordings
instead of replaying old positions. QSA/indexer graphs keep their conservative
rebuild policy.

If a forward fails after execution may have started, all participating KV logical
prefixes are invalidated. A retry must Prefill rather than reuse partially advanced
recurrent state; the failing forward is never silently replayed.

Completed multi-row Prefill IO is retired after output publication, before other
sessions finish Prefill. Shape replacement frees old IO before allocating new IO.
KV, model weights and samplers remain alive. Request-local sampling parameters
still select GPU sampling where supported; mixed parameters retain host fallback.

## 35B qualification

Real API prompts contain 30,649-30,650 tokens. Each lane generates 768 tokens;
128 visible SSE events are excluded, and aggregate throughput uses the interval
where every lane is warm and active. No application trace or per-op timestamps.
Context=38912, Q8 KV, ubatch=2048, explicit RAM=48 GiB, aggressive profile;
single-device parallel=4, dual-device parallel=8, 20/20 layers and prewake=384.

Full matrix (qualified C binary), aggregate tok/s:

| Devices | Lanes | Baseline | Unified |
| --- | --- | --- | --- |
| 1 | 1 | 124.28 | 124.25 |
| 1 | 2 | 165.75 | 165.79 |
| 1 | 4 | 215.66 | 215.79 |
| 2 | 1 | 131.81 | 132.91 |
| 2 | 2 | 267.47 | 269.86 |
| 2 | 4 | 299.62 | 302.26 |
| 2 | 8 | 396.23 | 401.08 |

Every measured lane produced identical text at temperature zero. A 30K + 2304
generation crossed the first 32K KV segment, including final owner/IO corrections.

Final-source confirmation after reboot uses the same settings for both binaries:

| Devices | Lanes | Baseline | Final unified |
| --- | --- | --- | --- |
| 1 | 1 | 121.08 | 122.94 |
| 2 | 2 | 252.82 | 252.05 |

These outputs are also identical. The full matrix and point confirmations retain
their own executable SHA256 and boot environment; small differences are not a
repeated statistical speedup claim.

## FlashNext validation layout

Two RX 7900 XTX devices, 24/24 layers, parallel=8, ctx=38912, Q8 KV, no MTP,
vision or embedding. RAM and VRAM retain aggressive automatic budgeting.
Use the existing explicit permanent-layer setting only for this validation:

`1,3,6,9,11,14,17,19,22,25,27,30,33,35,38,41,43,46`.

Nine layers per device omit the duplicate RAM expert payload. The remaining
expert RAM stores are 14.44 + 14.95 GiB and are fully imported, with 23040 mapped
role blocks per device and GPU self-copy enabled. Automatically measured stage
Prefill limits are 1024/2048 with two expert lanes. These are explicit test
conditions, not a change to default placement or a placement-parameter optimum.

Steady aggregate tok/s; each request does a full real Prefill before Decode:

| Lanes | First | Middle | Last | Overall | Request group wall seconds |
| --- | --- | --- | --- | --- | --- |
| 1 | 28.45 | 29.12 | 28.85 | 28.81 | 217.7 |
| 2 | 64.41 | 61.99 | 54.74 | 60.38 | 404.6 |
| 4 | 73.26 | 72.03 | 62.01 | 69.10 | 799.0 |
| 8 | 88.99 | 73.99 | 64.94 | 75.98 | 1589.0 |

Same-layout baseline x1 control: 29.52 vs 28.81 tok/s; exact text equality: False.

## Separate capacity findings

The default 47.17 GiB host expert import fails the second device's final arena
residency check in both baseline and unified executables. It still reproduces
after reboot and with system commit headroom. That does not prove the headroom
is enough for the driver's final submission.
Commit backing and the driver's precise allocation limit are not yet isolated.

Disabling import completed x1/x2 (21.14/49.22 tok/s), but x4 then failed a
268697600-byte host transfer staging allocation. The generic `rebar` allocator
error label is also used for non-device-local host memory; the label alone does
not diagnose BAR exhaustion. Failed/aborted cohorts are not counted as complete.

No engine budget defaults, OS paging settings or production launchers were
changed. The startup-only 8 GiB virtual commit prime was never populated and was
released before measurement. It is test orchestration, not product logic.

## Checks and provenance

Runner CPU: 68 passed; parallel scheduler: 49 passed; pipeline: 42 passed;
scoped core: 317 passed. Vulkan
retarget CPU, cached-vs-fresh GPU, 1/2/4/8-row model fixtures and request-local GPU
sampling passed. Three-crate all-target clippy and Windows portable release build
passed. Two baseline INFR_GPU_LRU_LINKED config-audit tests remain excluded;
this is not an all-repository CI claim.

Local task `20261114-220000-unified-execution-b62d` retains commands, complete
outputs, logs, host memory samples, failed configurations and executable hashes
under the workspace disk policy. Results distinguish the qualified C matrix,
final-source checks and the manual FlashNext placement. Heavy work owns
`D:/cpuandram.lock`; no remote Git actions or production binary replacement.

## Final single-slot check and remaining session-cache boundary

| Case | Baseline parallel=1 | Unified parallel=1 | Exact text |
| --- | --- | --- | --- |
| Initial 30K | 124.24 | 123.88 | True |
| Repeated request | 127.36 | 125.81 | True |
| Multi-turn across 32K | 123.17 | 124.01 | False |

The multi-turn text first differs at character 224, before KV expansion. The old
serial path batches the prompt tail; the existing scheduler processes its 39-token
checkpoint tail token by token. A control using the **baseline** scheduler with
parallel=2 but one occupied slot exactly matches the final single-slot output,
including all 1536 generated tokens across 32K. Keep the initial failed raw text
assertion and the passing same-phase control separately; do not equate text
identity across different Prefill arithmetic with state correctness.

PipelineEngine still has no cross-slot prefix seed: its sessions reset on release
and reports contain n_cached=0. ParallelSeam's existing seed support remains.
The measured multi-device lanes each do a full Prefill. Decode rates exclude
Prefill; group wall seconds include the repeated work. Connecting common-prefix
KV and recurrent-checkpoint cloning per stage is a remaining **session-cache**
integration task, separate from this completed ordinary device-forward migration.

## Local changes

| Commit | Change |
| --- | --- |
| a5e770034 | Reuse scalar CPU graph plans only within validated scratch geometry. |
| 65ef173e4 | Borrow local slots and pipeline stages into one ordinary device forward. |
| 8de30e77e | Retire completed Prefill IO and release old shape before replacement. |
| a9529aec0 | Preserve request-local GPU sampling and cached-parameter checks. |
| 9d3405c2e | Invalidate KV after a potentially partially executed failing forward. |
| 69579cb4e | Connect ordinary true single-slot serving to the shared executor. |

FlashNext same-layout baseline auto-selected a different Prefill geometry. Its
29.52 vs 28.81 tok/s x1 and text difference are references, not an execution-only
regression test. No complete same-geometry FlashNext before/after matrix is claimed.

## Fixed-geometry FlashNext control and acceptance boundary

The final executable (69579cb4e) and baseline used the same 18 permanent layers,
real 30K input and explicitly fixed ubatch=1024 on both stages. This complements,
not overwrites, the different-auto-geometry reference above.

| Lanes | Baseline | Final unified | Exact generated text |
| --- | --- | --- | --- |
| 1 | 29.14 | 29.49 | True |

All 768 generated tokens match. This control observes no regression, not a
statistical speedup. The earlier complete matrix retains its measured build.

The requested first-stage device-forward migration and real-model measurements
are complete. This does not close the default full-import capacity failure, unify
session prefix-cache managers, or implement automatic permanent-layer placement.
Those are explicit remaining items, not silently completed acceptance boxes.

### Resident RAM versus system commitment

The aggressive RAM budget targets resident host RAM (WorkingSetSize), not Windows
system commitment. Device-local allocations have independent budgets. Recorded
private commitment peaks were 91.75 GiB with 47.17 GiB host experts and 74.04 GiB
with 29.39 GiB host experts: both leave about 44.6 GiB after host payload subtraction.
This is consistent with two-device allocations/driver backing, not byte-exact
attribution of every driver allocation. System commit additionally includes other
processes and does not equal resident physical RAM or actual pagefile I/O.

Disk space can constrain pagefile-backed commitment. Available commit of about
9 GiB at final-submit failure is not proof that driver residency should fit. The
precise admission failure is still pending; neither RAM budget defaults nor OS
settings were modified. Raw accounting is in capacity-accounting.json.
