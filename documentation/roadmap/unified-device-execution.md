# Unified device execution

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
