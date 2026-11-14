# Unified device execution

Baseline: `ca621c11d`, branch `feat/multidevice-runtime`.

The ordinary MoE forward uses one device executor for an owned layer range. A
single device owns the entire range; multiple devices exchange activations at
range boundaries. Request/session policies remain above that executor.

## Work and acceptance

- [x] Share Decode graph preparation and execution, retaining whole-graph replay,
  independent-row plan reuse, staged PLE and command lookahead.
- [x] Connect the existing single-device session manager to the shared forward
  without losing prefix/SSD KV, checkpoints, cancellation, sampling or streaming.
- [x] Keep device-local queues, per-device resource ownership, activation
  co-submission and optional predictive wake on the multi-device side.
- [x] Qualify 35B correctness and untraced performance against the baseline.
- [ ] Measure FlashNext 4.27bpw, real 30K, x1/x2/x4/x8 on the two XTX devices.
- [ ] Record results and commit independently reviewable changes locally.

Ordinary Decode is the migration scope. Mixed short-Prefill, Verify, MTP and
Lookup retain their explicit phase policies; they must not silently lose existing
support. Large Prefill still drains before Decode resumes. Existing CPU/other
backend and single-device UMA behavior must remain available.

Later: tune permanent-layer placement so the remaining FlashNext expert host
store can all be GPU-addressable. That storage change is not mixed into this
execution comparison.

## Execution boundary

`ParallelSeam` keeps request admission, prefix/SSD recovery and token ACK policy.
Pipeline workers keep layer placement and activation transport. Both borrow the
same device-forward view and prepare/execute the same layer graph. One device
owns `0..n_layer`; multiple devices own disjoint intervals. This does not move
session KV into a new coordinator or copy KV between execution paths.

The ordinary Vulkan token-row entry migrates at an exact one-input frontier.
Unqualified architectures, non-Vulkan backends, hidden capture, MTP/Verify and
mixed short-Prefill retain their existing capability/phase fallback. This change
does not claim to remove the two higher-level session managers or every legacy
runner branch.

Prepared packets carry all row positions and KV-owner identities. Only a matching
packet may supply pre-recorded commands. CPU-only retargeting drops old commands
and must pass backend op/scratch checks; KV growth still validates device resource
epochs. Future preparation never executes before token ACK and never grows KV
speculatively. PLE remains an optional staged input; activation co-submission and
device-local GPU expert ownership are unchanged.

## Qualification notes

The first adapter exposed roughly 0.65 ms of repeated CPU plan analysis in scalar
35B Decode. Reusing the independent-row path alone did not fix it. An explicit
scalar static-template contract now reuses CPU analysis when Attention scratch
geometry is unchanged, with a normal rebuild at unsupported operations or geometry
boundaries. This contract does not authorize replay of position-stale GPU commands.

35B real 30K steady aggregate Decode (tok/s), same two executables/settings:

| Devices | Lanes | Before | Unified |
| --- | --- | --- | --- |
| 1 | 1 | 124.28 | 124.25 |
| 1 | 2 | 165.75 | 165.79 |
| 1 | 4 | 215.66 | 215.79 |
| 2 | 1 | 131.81 | 132.91 |
| 2 | 2 | 267.47 | 269.86 |
| 2 | 4 | 299.62 | 302.26 |
| 2 | 8 | 396.23 | 401.08 |

Every measured lane produced identical text at temperature zero. A 30K + 2304
generation also crossed the first 32K KV segment successfully. Small dual-device
differences are not a repeated statistical speedup claim.

Evidence and executable identities are in local task
`20261114-220000-unified-execution-b62d`. FlashNext full-cache startup additionally
encountered Windows commit exhaustion; bounded-cache measurements must retain
their explicit budgets and must not be presented as fully GPU-addressable expert
performance. System paging settings and engine defaults are not changed.

Generated evidence/results use `local-work` under the workspace disk policy.
Heavy builds/tests hold `D:/cpuandram.lock`; existing services are preserved.
