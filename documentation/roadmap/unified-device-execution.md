# Unified N-device MoE runtime — implementation ledger

Reviewed 2026-11-16 after three integration rounds. The authoritative structural contract is
[MoE runtime definition](moe-runtime-definition.md). This file retains the
implementation ledger and evidence; historical completion statements do not
override that definition.

**2026-11-15 补充：结构目标以 [MoE 统一运行时架构定义](moe-runtime-definition.md) 为准；[MoE 全执行链路对照表](moe-execution-chain.md)用于具体核查，不是范围上限。**
该表逐项列出单卡常驻、单卡分页、多卡常驻、多卡分页的当前状态及统一目标。
以下历史“完成”记录证明当时的上层运行时/阶段性验收，不代表资源分配、KV、融合、准备与专家执行包装已全部收敛。
固定专家可保留不可淘汰的只读地址供应单元，不要求为形式统一引入无必要的 LRU 维护。
2026-11-15 的基准审阅明确：单卡和多卡都必须支持同卡按层混合常驻/分页，Prefill/Decode 公共运算按对照表 E 节收敛；Prefill 先做按卡流水 ubatch，小块专项优化后续再做。当时单请求只有一个在途 ubatch；第三轮已实现同请求多块跨卡流水，不能再把该历史缺口当作当前状态。

## 2026-11-16 独立复核后补充：底层选择与融合收敛

本节优先于下方当时的完成声明。独立复核继续下钻 Recorder 后发现：
常驻小 M 未接入分页侧 IQ2_S NR / IQ2_S、IQ3_S codebook-buffer 变体；
分页 Q4_K/Q6_K MMQ 未接入常驻侧 BN128，相关 Q6_K packed 变体也需一并核对。
这些不属于必要的地址差异，纳入本轮继续收敛，不能以公共 FFN 数学已抽取替代完成。

实施方向：公共 `linear_native_id_expert_bank` 和 `matmul_mmq_expert_bank`，
直址/查表只提供权重 ABI；算法、tile、设备能力和量化选择在公共函数内完成。
shader 变体在 portable/STREAMED 构建展开前成对派生，避免不同地址来源漏掉优化或可移植回退。
公共发射器及成对 ABI 变体已接入。独立计时发现 indexed BM64 宽 tile、
indexed Q6 packed 宽 tile、contiguous IQ3_S 自动 grid-buffer 存在回退，
因此保留可验证变体，由同一选择器内的实测资格决定默认值；没有为追求形式一致而关闭既有快路径。

继续下钻还发现 E2B Gate/GELU 与连续 Q8 K 写入融合只在 params replay 中启用，
准备窗口也重复维护 HC/PLE/GDN skip 规则。现已接入同一 `GraphSetupAnalysis`、
绑定/别名检查和 `lower_op`，静态/预备/重放共享；独立会话不可融合成单缓存写入的判断
也移到公共图分析。准备包的 ACK 绑定证明包含跨录制范围的融合额外读写。
保留精度敏感 producer opt-out、真实行语义、位置/环形边界和设备/几何限制。
普通融合的 Q8 舍入允许一步量化误差，精度敏感回退及未写缓存区域逐字节校验，不宣称所有模式 bit-identical。

源码结构复核与最终 641 项 CPU 检查已通过；GPU 检查覆盖两种地址 ABI、量化、行数、
掩码、别名、portable 回退、miss 恢复及 E2B/连续 Q8 的实际图执行。
本轮原始证据为任务 `20261116-101300-expert-policy-7c2a`；最终性能与代码量在同任务汇总中记录。

复核结论：定义范围内普通 Vulkan MoE 的 N 卡运行时、逐层 readonly/pageable 供应、公共运算与融合已收敛，未再发现非必要的整套双路线。生产代码本轮 +829/-412（净 +417），测试净 +1113；自二阶段首次共享实现前 `2f6a1bdb4` 起，生产 +11461/-3786（净 +7675），不能称作净精简。分类含行内 test 范围估算、注释另随 Git 行统计。最终 35B N=1/2 的 1/4/8 路差异在既定波动门槛内；FlashNext 双方实际 9.93GiB/1 lane/3072 的单路三次分别为 36.70/37.25/37.58 与 36.64/37.56/37.41，Prefill 1107.8/1113.6。上午 11.01GiB/2 lane 的快照不与之混比。

本地生产提交：`b612f60fd`（两种地址 ABI 的专家发射与资格）、`9bc57791f`（静态/预备/重放公共融合）；无推送、无生产包替换。测试引擎 SHA256 为 `b32073fdb5380a200654fa77e2215fa837d02a9578c9b2db758c0724414ca1f8`。现有 MTP/Lookup、多 UMA、P2P 和硬件实测边界未扩展。

## 2026-11-16 上一轮收敛快照（历史，以上方独立复核为准）

**上一轮已完成上层运行时及本机组合验收，但底层选择和融合仍有上述遗漏，本轮继续收敛。** N>=1 共用运行时、设备前向、公共运算与生命周期；同卡可按层混合常驻/分页。不将硬件与真实数据依赖特化改称另一套运行时，也不以两个样例模型替代一般结构。

两阶段与前面三轮的历史保持：第一阶段统一目录/LRU；第二阶段的第一轮共用 forward、第二轮共用上层运行时、第三轮共用资源/运算与 ubatch 流水。本次完成复核发现的阶段执行、准备窗口、路由数学、重放融合和探测生命周期收敛，并落实旧实现退场。

| 单元 | 公共实现与旧实现处置 | 保留的真实差异 |
|---|---|---|
| 入口、会话、准入与调度 | `MoERuntime`、`SessionCatalog`、`PipelineScheduler`；旧普通多卡生成器退场，`ParallelSeam` 仅委托 | dense、CPU/Metal、既定 MTP/Lookup 兼容调用者不在本轮迁移范围 |
| 启动与放置 | 运行时已持有设备交给同一 planner；有界复用探测结果，退场重复设备初始化与重新探测 | 手动层数/N=1 不强行探测；独立规划入口没有持有设备时自行创建；N=1 UMA 保留合法容量规划 |
| 图、层与资源 | `StageForward`、`execute_device_forward`、`GraphSetupAnalysis`、物理视图与公共 workspace 合同 | 模型算子、行语义、设备能力、KV 布局和实际来源；不会按 N 或 pager 有无另选完整层计算器 |
| 专家存储 | 每卡逐层 readonly/pageable 供应；`ExpertBank` 提供地址与就绪条件 | 常驻不可淘汰且无 RAM 镜像；分页目录/LRU 由本卡 GPU 管理，CPU 只服务指定 miss |
| Router/FFN | `Routing`、`SmallFfn`、公共 MMQ/归并；替换四处路由参数解释和手写 hit FFN，scalar TopK 共用 `moe_route_wave32.glsl` | native/addressed kernel、形状特化、掩码、数据搬运及实际 join，不重复模型数学规则 |
| 分阶段执行 | `execute_static_continuation` 和 `ForwardExecution`，owner/recovery 可为空 | 已有 params replay 保留；真正非 Decode/辅助图走通用阶段顺序。删除 `staged_continuity_supported`、`execute_static_prepared`、`CpuPreparation`、`overlap_cpu_preparation` |
| 命令准备 | 同一 `PreparedPrefix`、图融合分析和 epoch/binding/workspace/position 见证；Wide/Bounded/Prefix 共用收窄回退 | readonly 由实际银行证明；分页捕获实际目录/搬运协议。取消不重试，录制不提前执行 |
| 分段 Q8 KV | 静态与动态重放共用候选、绑定准入、RoPE/写入 shader；动态读取实时位置 | 保留合法设备/hd256/Q8 形状与 MRoPE 能力限制，不关闭既有重放或静态 MRoPE 优化 |
| Prefill/传输/切换 | 保留有界有序同请求 ubatch 流水、每路传输代次和统一会话/资源租约 | N=1 无传输边；跨卡仍是已有激活中转与完成见证，不宣称未实现的 P2P；PLE、视觉、Embedding 仅在需要时介入 |

本轮最终源码冻结为 `final-r10`，基准为 `a8d595d01`，代码/测试分笔提交至 `a3976bf7f`，其源码补丁与冻结包逐字核对一致；引擎 SHA256：`6ef72894a21b3b90ef57e70218c756cef15cfa844f3b9a3025e2b982b664c144`。构建复用 Rust/依赖/shader 缓存，严格 Clippy、格式检查、Llama CPU 488 项、Vulkan CPU 640 项通过；31 组模块验收包含重复计入 CPU suite 的分组检查，不应相加当作独立测试数。

| 本地提交 | 内容 |
|---|---|
| `6b62dc542` | 复用运行时设备、放置探测与上下文重拟合，保留 N=1 UMA 规划 |
| `e73eddc6e` | 统一分阶段 Decode 生命周期、readonly/pageable 命令准备与回退，删除旧执行器 |
| `9b28dcc47` | 分段 Q8 写入融合覆盖动态重放 |
| `fe5189205` | 统一 Router、TopK 与 hit FFN 数学，修正 sigmoid 饱和选择不一致 |
| `a3976bf7f` | 删除过时 PLE 源码文本断言，以实际图与数值验收替代 |

GPU 证据覆盖普通/owner 路由 1/2/3/8 路（含饱和、NaN/Inf 与权重 bit 对照）、实际录制入口/miss 恢复、readonly 完整与受限包的单次执行/代次失效/取消、分阶段失败排空、分段 Q8 静态/重放 32767/32768/32769（CPU/GPU 更新位置）、FFN 数值与布局变体、真实 PLE 图、同卡常驻/分页和 1–8 路独立循环状态。真实 35B 另完成视觉→文本、Embedding 释放/再加载及自动放置短回归；FlashNext 验证 30K 和 150K 的 PLE 两种实际路径。更早有效的前缀、KV 扩容、插入 Prefill、取消/恢复证据继续保留，不把它们冒充本次重新实测。

最终无 trace、同预算/层放置/实际 ubatch=3072 的聚合 tok/s。本机为两张 XTX，已记录 H2D 约 28.24 与 3.09 GB/s；双卡 35B 固定 20/20 层，FlashNext 固定 13/35 层并在同卡混合常驻/分页，完整启动参数保留在原始 JSON。这是本轮改动对照，不与旧版 PCIe 条件不同的 README 数字混比：

| Model | N | Context | Workload | Before tok/s | After tok/s | Change |
|---|---:|---|---|---:|---:|---:|
| 35b | 2 | 30k | Decode x1 | 132.76 | 134.87 | +1.59% |
| 35b | 2 | 30k | Decode x4 | 301.05 | 336.04 | +11.62% |
| 35b | 2 | 30k | Decode x8 | 394.00 | 435.01 | +10.41% |
| 35b | 2 | 30k | Prefill | 4773.66 | 4819.06 |  |
| 35b | 1 | 30k | Decode x1 | 115.52 | 116.60 | +0.94% |
| 35b | 1 | 30k | Decode x4 | 209.06 | 210.15 | +0.52% |
| 35b | 1 | 30k | Prefill | 2703.11 | 2753.94 |  |
| flash | 2 | 30k | Decode x1 | 36.92 | 38.81 | +5.12% |
| flash | 2 | 30k | Decode x2 | 59.40 | 60.01 | +1.03% |
| flash | 2 | 30k | Decode x4 | 75.00 | 75.44 | +0.60% |
| flash | 2 | 30k | Decode x8 | 93.41 | 94.86 | +1.55% |
| flash | 2 | 30k | Prefill | 1647.67 | 1730.64 |  |
| flash | 2 | 150k | Decode x1 | 38.26 | 39.97 | +4.47% |
| flash | 2 | 150k | Decode x2 | 61.86 | 62.50 | +1.03% |
| flash | 2 | 150k | Prefill | 1944.33 | 1954.66 |  |

双卡 35B 首次冷 Prefill 曾出现单次偏低读数，追加相同负载、首 token 改名以禁止前缀命中的三次真实 Prefill 对照：旧版 4670.5, 4773.5, 4777.6，新版 4801.7, 4804.5, 4756.5 tok/s。首轮和后续样本分别保留，不能把缓存后缀速度当作完整 Prefill；结论以这组受控对照及完整原始结果为准。

自动八路的一次全文哈希对照出现差异，追加确认旧版自身重复也有 3/8 路不同，新版自身重复有 4/8 路不同；两次实际 cohort 组成不同。只在对照中将两边 `multi.pipeline_batch_rows=1`，预先建立相同前缀后再跑八路：单路和八路全部全文哈希一致，两卡各 2,326 个单行批次也一致。原始自动批次结果保留；不能把不同批形状的贪心全文哈希当作相同算术路径的证明，也未通过降低正式性能配置来宣称提速。见 `output-variance-review.json`。

本轮生产实现 +879/-829（净 +50），测试 +753/-141。口径为专用测试源及顶层 cfg(test) 模块单列，零散 test-only 方法仍计入生产上界；之前三轮 +8,132 源码行的历史不改写。移除的旧测试只断言源代码文字、旧 shader 名字、固定 dispatch 次数或 FIFO v4 假设；保留实际数值、payload、代次和失败边界验证。

本地完整证据：`local-work/evidence/infr/20261116-180000-moe-runtime-final-93bf`；结果与退场审计：`local-work/results/infr/20261116-180000-moe-runtime-final-93bf`。原基准、过程中失败与被后续改动替代的构建均保留；不把中间包充作最终源码。没有停止无关语音服务、改系统分页、降低用户预算、上传报告、推送或替换生产启动包。

范围边界未变：进一步 MTP/Lookup 统一、多 token 自主生成、小块 Prefill 专项暂缓；N>1 UMA 仍需共享物理 RAM 分配器并明确拒绝，不作为已支持能力。N=1 UMA 的逻辑/容量回归已覆盖，但本次没有核显实机；异构硬件能力分支保留，不能把本机两张 XTX 的结果宣称为所有厂商硬件实测。

## 完整目标概述（结构约束以定义文档为准）

所有受支持的普通 MoE 共用一套 N 卡运行时，单卡就是 N=1；卡数只改变设备列表、分层和传输边，不再选择另一套请求管理、会话缓存、调度或生成循环。统一 Prefill/Decode、准入、前缀复制、循环状态 checkpoint、SSD 恢复、取消、采样与 token ACK；保留原单卡和多卡各自有效的录制复用、准备包、GPU 驻留/LRU、自主搬运、CPU 精确 miss 协助、专家 lane、快速大块计算和多卡微批流水。API、对话、直接生成和所有 benchmark 入口均接入；模型差异由能力与状态适配表达，不用模型白名单另走普通运行时。先 35B、再 FlashNext 验证正确性与同条件性能，有收益的分笔本地提交。MTP/Lookup 维持既定的后续策略范围；CPU/Metal 原有能力保留。未完成的能力或回归必须明示并继续处理，不能把实现范围缩小为两个样例模型或一个共用 forward。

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

## Historical upper-runtime implementation ledger (2026-11-15)

This is the second-round snapshot. Current status and follow-up work are recorded above;
the later third-round evidence remains below.

| Item | Required result | State |
| --- | --- | --- |
| R0 | Restore full objective and structural acceptance | documented and committed |
| R1 | One builder for implicit N=1, explicit N=1 and N>1 | implemented; API/run/manual/automatic benchmark exercised |
| R2 | One admission/session/slot manager; local state is a shard | implemented; fixed checkpoint capacity defect corrected |
| R3 | One Prefill/Decode scheduler with device pipelines | partially complete: shared scheduler and Decode cohorts qualified; single-request cross-device Prefill ubatch overlap still pending (execution-chain B07) |
| R4 | Common prefix/checkpoints/cold restore | passed real 35B clone, continuation, segmented growth, SSD restore and one-shard corruption reset |
| R5 | Shared preparation/replay and fast execution policies | partially complete: historical frontend/forward controls passed; resource, KV, fusion and preparation eligibility still require the final execution-chain contract |
| R6 | Model-state capability adapters, no ordinary MoE whitelist | implemented; CPU fixtures cover classic/recurrent/HC-QSA-PLE; hardware samples 35B/FlashNext |
| R7 | All ordinary Vulkan MoE frontends delegate | run/serve/manual/automatic passed; verified .m4b correctly identifies two GPUs and their aggregate 51,506,053,120 bytes |
| R8 | Remove/delegate duplicate ordinary manager/loops | old separate PipelineGenerator removed; compatibility manager rejects ordinary MoE |
| R9 | Correctness/performance qualification and local commits | 475 library tests passed, 13 optional hardware tests ignored; 8 CLI metadata tests passed; strict clippy/format and real frontend/report checks passed |

### Current integration work (2026-11-15)

The common `MoERuntime` constructs implicit/explicit N=1 and N>1 with the same
coordinator, logical sessions and stage workers. API, conversation, direct text/ID
generation and manual/automatic benchmark delegate to it. The compatibility engine
is only for dense and deferred MTP/Lookup strategies. Low-level backend primitives
remain available for those strategies and numerical oracles.

A preopened primary retains the entire configured device list. N=1 retains UMA
admission and has no activation edge or predictive cross-device wake. Each device
owns its layer weights, KV, pager and resource generations. Prefill negotiates the
minimum physically admitted row count before execution, using the same candidates,
expert lanes and backend `prepare_prefill` contract. Independent Decode rows and
sequential Prefill rows have separate capability checks; unsupported independent
bindings execute ordered tasks in this runtime.

Both earlier numerical/throughput failures are preserved as evidence:

1. Warmup omitted fixed recurrent checkpoints, so a later clone allocated them at
   the full VRAM limit. All sibling slots now materialize checkpoint storage before
   sizing reclaimable expert filler. Real 30K prefix clone no longer fails.
2. ACK arrival split cohorts into unstable shapes. Bounded 200us coalescing plus
   stable row order recovered N=1 x2/x4; scalar Decode does not wait.
3. Blocking on another GPU completion delayed an already delivered token ACK.
   A shared bounded wake latch now multiplexes request commands and worker replies;
   there is no additional busy loop or extra thread. A gated-worker regression
   requires the free GPU to accept the ACK before its sibling finishes.

Untraced same-condition 35B, aggregate tok/s (30K, 512 output/lane, exclude first
128 visible SSE events; values have ordinary run-to-run variation):

| Devices | Lanes | Previous engine | Common runtime |
| --- | --- | --- | --- |
| 1 | 1 | 123.84 | 123.02 (R3) |
| 1 | 2 | 161.04 | 163.59 (R3) |
| 1 | 4 | 210.53 | 214.22 (R3) |
| 2 | 1 | 125.88 | 123.23 (R4) |
| 2 | 2 | 269.33 | 270.55 (R4) |
| 2 | 4 | 303.39 | 302.00 (R4) |
| 2 | 8 | historical qualified 401.08 | 399.59 (R4; not a fresh paired baseline) |

R4 FlashNext N=2 x1/x2/x4/x8 completed: **30.11 / 67.99 / 80.19 / 90.29 tok/s**.
First R4 real 30,653-token Prefill: 230.50 tok/s, runtime row limit 1536. Later lanes
reuse 30,607 tokens; shared-prefix preparation does not mean writable KV aliasing.
Previous matching manual permanent-layer placement measured approximately
28.81 / 60.38 / 69.10 / 75.98, with a different admitted row limit; do not attribute
all the difference to the scheduler or call these numbers a kernel speedup.
Matched N=1 FlashNext qualification retained 4096 rows and three expert lanes:
old/common real 30K Prefill approximately **227.0 / 227.8 tok/s**, steady Decode
**11.60 / 11.43 tok/s**, within ordinary run-to-run variation. Both runs explicitly
disabled host import and used the same card, RAM target, context and slot count.
This is a path-regression comparison under staged-copy/memory pressure, not the
normal hardware throughput claim. With host import enabled, both binaries failed
to allocate a large host-transfer temporary near the Windows commit limit; the
generic `rebar allocate_memory` error label does not prove a VRAM allocation.
The failure evidence is preserved; no system paging setting or budget policy was
silently changed to complete the comparison.

Final R5 confirmation found an N=1 four-row regression: 167.35 tok/s,
while a neighboring rerun of the preserved pre-multiplex R3 executable still gives
209.99 (scalar 118.22 versus 119.39). Earlier R3 acceptance cannot qualify R5.
Deterministic CPU repros confirmed eager partial-batch queueing behind another
partial batch, and independently sorted ACK waves becoming device rows [3,4,1,2].
The latter invalidates canonical primary/peer bindings even when row count is four. Full stage
timing itself changes preparation/ACK timing and showed all-four rows; it is not
proof of the untraced cohort behavior. `prof.cohorts` now provides aggregate
batch-size counts only, preserving lookahead and avoiding clocks/GPU queries.
Both repros failed before correction and pass afterward. Counter-enabled R6 N=1 x1/x2/x4 gives
119.88 / 159.58 / 211.12 tok/s; all 511 four-lane Decode batches retained four
rows. Inserted Prefill and cancellation/reuse passed. Same-order N=2, diagnostics
off, old/new x1/x2/x4/x8: **123.83/128.26, 269.16/268.60, 302.31/302.63,
399.13/399.73**. The free-device ACK overlap regression still passes. No model or
device-specific batching branch was added.

Actual hardware qualification, beyond throughput: forced-paged 35B N=2 crosses
32K and grows segmented KV on both devices; saves two SSD shards, restores with
32,732 cached tokens and identical output; corrupting every file in one shard
namespace resets all owners before executing, with cached_tokens=0 and identical
recomputed output. Full-resident flat KV crossing 32K is a logical boundary only;
it is not proof of segmented allocation or SSD spill.

Forced tool output exercised constrained JSON token selection. Embedding and
image->text->image->text interruptions preserve output. Automatic quick x1/x2,
manual synthetic depth and direct CLI generation all built both actual owners;
`.m4b` verification/decoding passed. Final attribution now includes every physical
device rather than claiming one card's capacity for N>1.

Boundary capability limits remain explicit: shared-KV consumers must share a stage
with their producers; automatic placement excludes invalid cuts. Per-layer side
embeddings crossing a device boundary need an adapter and fail clearly; N=1 has
no such boundary. Multi-device UMA shared-allocation ownership is not qualified.
CPU/Metal behavior is preserved; this is the Vulkan card runtime integration.
No new MTP/Lookup strategy or automatic permanent-layer planner is claimed.

Evidence: `local-work/evidence/infr/20261115-020000-all-moe-runtime-04c1/`.
This qualified the upper-runtime integration at that revision, not the complete structural
definition. The model/device limitations above remain capability boundaries;
ordinary MoE does not fall back to the compatibility manager.
The hardware samples qualify this implementation, not every possible model/device combination.

## Final local qualification (2026-11-15)

All final throughput below uses **diagnostics off**: no stage timer, GPU timestamps
or cohort counter. Counter-enabled traces are retained for batch-shape diagnosis,
not substituted for normal-mode performance. Rates are aggregate tok/s at real
30K depth; 512 generated tokens per lane, first 128 visible SSE events excluded.
Two RX 7900 XTX 24GiB cards, Windows AMD proprietary Vulkan driver. Explicit RAM
48GiB, context 38912, Q8 KV; 35B ubatch 2048. N=1 reserves four slots; N=2 reserves
eight slots with 20/20 (35B) or 24/24 (FlashNext) layers and prewake=384. FlashNext
uses auto-admitted 1536 rows and the same capacity-qualified 18 permanent layers
as the earlier comparison; automatic permanent-layer tuning is not claimed.

| Model | Devices | x1 | x2 | x4 | x8 |
| --- | --- | ---: | ---: | ---: | ---: |
| 35B | 1 | 122.91 | 163.18 | 214.01 | not run |
| 35B | 2 | 128.26 | 268.60 | 302.63 | 399.73 |
| FlashNext 4.27bpw | 2 | 30.10 | 67.87 | 80.08 | 90.35 |

The 35B N=2 matrix uses the identical x2,x4,x1,x8 order in both neighboring
executables; its scalar case reuses the prefix. A separate **first real 30K request**
control, x1 first with no earlier long prefix, gives old/new **125.83 / 123.84**;
no repeat of the diagnostic 88.71 result. Small rate differences are recorded,
not advertised as an execution-only speedup. N=1 x4 recovered from the rejected
167.35 prototype to 214.01, matching the earlier qualified path. FlashNext normal
Prefill is **233.15 tok/s** with this dual-device layout. The N=1 matched staged-copy
comparison above remains a separate capacity-limited experiment.

Real 35B acceptance additionally covers physical segmented KV growth across 32K,
SSD-shard restore, all-owner reset after one-shard corruption, constrained tool
output, image/text alternation, embedding interruption, cancellation and a new
Prefill inserted into running Decode. Final normal-mode N=1 repeated the latter
two controls. FlashNext N=2 prefix-clone qualification matched all 64 generated
IDs in each of two lanes against fresh Prefill with identical chunk boundaries
(6143 cached prefix tokens per lane).

Automatic quick x1/x2, manual synthetic depth and direct generation built both
actual owners. Final `.m4b` verification/decoding passed; hardware identifies
`2 x AMD Radeon RX 7900 XTX`, 51,506,053,120 physical VRAM bytes, and both device
configurations. Published report/schema/CI/database/website protocols are unchanged.
Prepared benchmark shared backgrounds are Prefilled once and copied into lane
shards; simultaneous uncached API requests can still each Prefill until a reusable
prefix is published. This does not alias writable KV between active lanes.

475 library tests passed (13 opt-in hardware tests ignored), 8 CLI hardware tests
passed (one opt-in platform probe ignored), strict clippy and rustfmt passed.
Explicitly invoked 35B N=1/2 and FlashNext N=2 GPU cache-clone tests passed.
This is local Windows validation, not a claim of remote CI or other-OS hardware runs.

| Local commit | Scope |
| --- | --- |
| 52c4bec79 | Restore the complete objective and acceptance contract. |
| 51e0e7fce | Common runtime session/admission/cache/checkpoint foundation. |
| df201e615 | Materialize fixed checkpoints before expert capacity finalization. |
| d3cc8dfa7 | Reuse source-sorted batched PLE gathers and one checked upload. |
| 134d88ac9 | Route all ordinary MoE frontends; preserve pipelines, ACK, sampling and reporting. |
| 88e132fc4 | Prevent preopened compatibility devices bypassing the runtime. |
| c7fb59a3c | Canonical actual cohorts, partial-queue recovery and optional aggregate diagnostics. |

The frozen qualified executable, its build base plus exact dirty patch, source
fingerprints, failures and normal-mode controls are indexed by this task's manifest.
No remote Git action, production binary replacement, release, OS paging change or
cleanup was performed. Heavy work held D:/cpuandram.lock; all owned test services
were drained, and the unrelated production CPU service was preserved.

## Historical structural checklist (before the third round)

The checkboxes below preserve that revision's review, not current whole-task acceptance.
Some open items were implemented in the third round; previous passed checks do not by
themselves qualify later resource/lifecycle changes. Current open work is listed above.

- [x] Implicit one-device and explicit one-device configurations construct the
  same runtime and exercise the same scheduling/cache policies.
- [x] There is no normal-MoE entry branch choosing ParallelSeam versus
  PipelineEngine based on whether a device list was supplied.
- [x] Every supported ordinary MoE enters the runtime; state/operation capability
  fallbacks stay inside it. N=1 must not inherit an unnecessary multi-device
  architecture prohibition.
- [x] N=1/2/N placement shares admission, phase control, cancellation, ACK,
  cleanup and per-lane sampling contracts. Interface/module coverage includes
  1/2/4/8 lanes; hardware tests may use a smaller capacity-qualified set.
- [x] A common prefix is Prefilled once, cloned into each device's local KV and
  recurrent-state shards, then extended with lane-specific suffixes. All shard
  restore/seed results agree before Decode begins; no writable KV is shared
  accidentally between lanes.
- [x] Short/long Prefill, scalar/batched Decode, KV-segment growth, slot reuse,
  vision/embedding interruptions, request failure and cancellation preserve state
  and release resources exactly once.
- [ ] Whole-stage graph/preparation qualification uses owned layer ranges and
  capabilities; qualified single-device optimizations are not excluded merely
  because a stage owns less than the complete model.
- [ ] Runtime/KV allocation and fusion eligibility share one capability/plan
  contract across permanent and pageable expert providers (execution-chain
  A11/A12 and C03–C07/C12).
- [ ] Permanent and pageable providers feed the same expert-compute emission;
  only address readiness and miss assistance remain specialized (C14–C21).
- [ ] A single Prefill request can have bounded ubatches on different stages
  concurrently; per-stage order, backpressure, checkpoints and cancellation
  satisfy B07. A one-flight-per-request loop does not qualify.
- [ ] N=1 and N>1 both qualify mixed permanent/pageable layers on the same
  device, not only one permanent device plus another pageable device (A08/C15).
- [ ] Prefill and Decode share operation semantics, graph/fusion analysis and
  compute emission under E01–E08; preserve phase/shape kernels. Small-Prefill
  performance tuning is deferred, while its correctness remains required.
- [x] Frontend statistics distinguish queue/Prefill/Decode and do not count
  interrupted Decode time as active generation work.
- [x] Supported backend and model behavior remains available. Any real missing
  boundary-state capability is implemented or explicitly unresolved, never
  hidden by model-only routing to a second ordinary runtime.
- [x] Duplicate ordinary execution loops are removed/delegated; retaining the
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
Claims below that common cross-slot cache is absent or that two ordinary managers
remain have been superseded by R1–R8 above; they are preserved as historical evidence.

<details>
<summary>Superseded helper-migration scope, failures and measurements</summary>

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

</details>

## 2026-11-15: transfer policy and slow-device residency

Follow-up task `20261115-090000-flash-transfer-placement-8d3c` keeps the ordinary
N-device executor and existing Decode hit-first. The two XTX devices have measured
host uploads of about 3.07 and 26.9 GB/s; this is a measured asymmetry, not an
assumed PCIe generation or lane count.

Background Prefill DMA was gated on a CPU-mappable target arena, unnecessarily
excluding ordinary device-local targets. It now accepts a compatible background
transfer executor as well. Existing lane fences and consumer waits still apply;
non-imported staging is bounded to one weight bank. Synchronous fallback remains.
No Decode FFN kernel, hit-first schedule, engine budget or OS setting changes.

Real approximately 30K input, ctx38912, eight reserved slots, RAM48GiB, Q8 KV,
MTP off. Each case generates 512 tokens/lane, excluding the first 128 visible
events. Decode is aggregate tok/s over the common active interval, without trace.
The first x1 prompt is a full Prefill; later cohorts reuse the 30607-token prefix.

| FlashNext placement | First full Prefill | x1 | x2 | x4 | x8 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Previous 24/24 | 233.15 | 30.10 | 67.87 | 80.08 | 90.35 |
| Background DMA, same 24/24 | 257.59 | 30.11 | 67.66 | 80.06 | 90.34 |
| Manual 14/34, slow stage fully resident | 1113.39 | 39.95 | 70.91 | 87.85 | 113.55 |
| Constrained automatic 15/33, slow stage fully resident | 395.87 | 37.58 | 73.88 | 92.30 | 119.57 |

The unchanged-layout DMA comparison preserves all 15 generated texts across
x1/x2/x4/x8. The previous run is historical, not an interleaved statistical trial.
An additional same-R1-executable control with only `prefill_upload_async=false`
measured229.11 tok/s versus257.59 with background DMA, a12.4% single-pair gain.
That control generates only128 tokens: its Decode rate is not compared with the
512-token matrix.
Manual residency has the same 18 permanent layers and 29.39GiB RAM expert payload
as the 24/24 case; it moves all 30 paged layers to the faster device, where the
payload is fully imported. The slow device still exchanges activations, but never
fetches experts. Fast-stage Prefill reaches 2560 rows/three lanes, compared with
1536/two lanes per device in the original layout.

The explicit policy `multi.pipeline_layers=auto-resident:Vulkan0` requires that
device's complete stage resident, then solves contiguous layer counts. The cost
includes compute, mapped bytes/GPU-copy bandwidth, remaining bytes/host-upload
bandwidth, per-layer probability of CPU assistance times a measured fixed cost,
and activation edges. A uniform-request miss estimate is used when no heat curve
is available. Mapping capacity is an upper bound, not a promise of import success;
CPU fixed cost is a two-small-completion estimate, not an isolated full miss trace.

Selected full-resident masks and legal Prefill caps now reach the existing loader.
Flat KV is priced for full-resident stages; temporary Prefill scratch is not
charged as permanent Decode workspace. Explicit user pins remain mandatory.
The selected 15/33 plan loads successfully with 28.45GiB host experts, fully
imported on the fast device, and passes final arena residency validation.

Automatic is not globally optimal: keeping a fifteenth layer resident leaves a
512-row Prefill cap on the slow stage, so it loses most of the manual layout's
Prefill gain. The current objective prioritizes Decode latency/throughput, without
an assumed request-length weighting. The new constraint is opt-in; ordinary
`auto`, explicit layer counts, runtime scheduling and budgets retain their policy.

An unconstrained prototype selected18/30, imported43.23GiB host experts, then
failed final arena residency validation. Preserve that failed candidate; it is
not an accepted default or a measured throughput result. The precise driver
admission limit remains unresolved. No extra host/device budget or pagefile
changes were used to hide the failure.

35B fixed20/20 control on the modified executable: x1=129.96, x4=303.14 tok/s,
versus prior128.26/302.63. A prototype auto23/17 was slower114.97/274.51; this
supports preserving the ordinary policy rather than promoting the new estimator
unconditionally. Prefill comparisons must use the same first-request shape;
older queued x2 timing is not an isolated Prefill baseline.

Checks:479 llama library tests passed,13 optional ignored;25 transfer tests passed,
4 optional ignored; production-copy startup GPU probe, strict clippy, formatting
and portable Windows release build passed. Local task evidence retains R1/R2/R3
source patches, executable hashes, full outputs, failed candidates and commands.

Local implementation commits: `a4acb7bd9` (background Prefill DMA admission) and
`1af795eba` (explicit transfer-aware resident-device placement). Both are local;
this qualification did not replace production launchers or publish a release.

## 2026-11-16: third-round implementation and qualification

This work follows `moe-runtime-definition.md`; the earlier snapshots above are
history, not completion evidence. Ordinary Vulkan MoE uses `MoERuntime` and the
same device-stage/session implementation for N=1 and N>1. Routed expert residency
is a layer property, including fixed and pageable layers on the same device.

| Area | Shared implementation | Necessary local differences |
| --- | --- | --- |
| Startup and context | Open each device once; one layer-scoped KV/state fit and actual-span refit | Capacity, device features and legal layer boundaries |
| Prefill | Ordered, bounded flights for one request; upstream chunk j+1 overlaps downstream chunk j | Expert upload lanes and activation edges; no edge at N=1 |
| Capacity | One live row/workspace candidate list and per-request admitted row limit | Pageable suppliers add lane constraints; ring KV retains its allocated bound |
| Layer math | One model graph, graph analysis and fusion admission | Actual model operators, independent-row versus sequence dependencies, kernel eligibility |
| Expert math | Common SmallFfn projection/activation/Down/reduction and MMQ workspace/bucketing | Native/addressed banks, hit/miss masks and actual copy joins |
| Resources and KV | Common address/alias semantics; segmented allocation/growth/copy/release for both ordinary backing and arena leases | Physical allocation source and lease ownership |
| Decode preparation | Explicit phase in the preparation key; intermediate stages can prepare the next token | Position replay versus real conditional/miss control |
| PLE and transport | Existing input worker/lease flow; per-stage graph eligibility; per-slot activation generations | PLE is absent when unused; host completion witnesses remain on transport edges |
| State and diagnostics | Common prefix/checkpoint/cancel/drain; optional per-stage pager reporting | Per-model state geometry; each device retains its own pageable owner |

Fixed experts remain immutable/non-evictable and are not copied into the host
expert store. Pageable directory ownership stays on the GPU across ordinary
tokens. Immutable address tables do not create a second FFN implementation.
Qualified owner Split-K remains a local metadata/kernel specialization. Dynamic
segmented attention reuses the common recorder, indirect grid and combine path;
the aligned hd256/Q8 variant retains its measured device/shape gate and generic
fallbacks.

Integration defects found during qualification are covered directly:

- A cold-load MoE fallback could become a permanent scheduler/live Prefill cap.
  Full-context stages now recover taller candidates only through live admission;
  execution checks the granted rows. Adaptive device limits, ring sizing, the
  physically backed runtime envelope and explicit settings remain authoritative;
  permission is cleared on reuse/reset. This does not resize a frozen physical
  arena or promise that every requested height fits.
- Activation delivery incorrectly required one global consumption FIFO across
  independent sessions. The link now checks slot generations and single
  consumption, retaining payload leases and failure quarantine. The executor
  still enforces each session's logical sequence. Reversed independent cohorts
  are legal; stale generations and duplicate consumption remain errors.
- With partial host imports, a whole-bank background staging allocation could
  exceed driver shared-memory headroom and abort Prefill. Only pre-submit
  Vulkan allocation/map OOM now retries bounded 32MiB chunks, halving further
  if necessary. RAM byte ranges and tiered block reads retain their natural
  minimum units; each chunk is waited/retired before allocating its successor.
  A submitted copy/model forward is never retried, and a bank is published only
  after all its writes finish. Successful normal batches remain unchanged.

Validation includes 483 CPU tests, strict llama/Vulkan library and test Clippy,
GPU fixed/paged format and shared-row math, alias/fusion, ordinary/arena segmented
KV, F16/Q8 dynamic replay around segment/ring boundaries, GPU/CPU-assisted source
recovery, bounded RAM/SSD handoff and independent frontiers through eight lanes.
The final follow-up adds real-GPU reversed activation consumption and a
load-cap/live-admission numerical oracle. The staging follow-up adds eight
deferred-fill/error-classification checks and a 35MiB real-GPU boundary/byte/
retirement check for RAM and a zero-cache tiered reader. GPU numeric tests are correctness
checks; speed measurements are made after compilation has stopped.

### Measurement identity and observations

Current transfer probing identifies Vulkan0 (UUID
`000000000c0000000000000000000000`, PCI `0c:00.0`) at 28.237 GB/s and Vulkan1
(`00000000070000000000000000000000`, PCI `07:00.0`) at 3.094 GB/s. These indices
differ from the earlier recorded fast/slow mapping. The probe uses real cached
system RAM, four rotating sources, dedicated transfer and verified data. The
cause of enumeration/mapping change is not established. Endpoint link labels
alone do not establish upstream bandwidth.

The corrected FlashNext control uses device order 1,0, layer counts 14/34,
resident layers `0-13,19,27,35,43`, ctx38912, eight reserved slots, RAM48GiB,
Q8 KV, MTP off, prewake384 and explicit ubatch1024 in both executables. Subsequent cohorts
reuse the 30607-token prefix; their short suffix rates are not bulk Prefill.

| Matched observation | Before | Unified |
| --- | ---: | ---: |
| 35B N=2, 30K Prefill, ubatch2048 | 2469.59 | 3994.42 |
| 35B N=2, 30K Decode x1 / x4 | 120.58 / 281.36 | 122.30 / 276.62 |
| 35B N=2, 150K Prefill, ubatch2048 | 1197.57 | 2324.23 |
| 35B N=2, 150K Decode x1 | 56.40 | 58.73 |
| FlashNext corrected 30K Prefill, ubatch1024 | 625.61 | 838.46 |
| FlashNext corrected 30K Decode x1 / x2 | 36.82 / 59.98 | 37.91 / 61.64 |
| FlashNext corrected 30K Decode x4 / x8 | 76.22 / 100.87 | 78.44 / 95.70 |

Speeds are tok/s; Decode is aggregate over the common active SSE interval.
The first-quarter visible events are excluded from 256 outputs/lane (128 at
150K). The 35B 30K comparison stayed within the prior 3% Decode gate. The user was
using the computer during later runs and explicitly accepted small speed
differences as noise; the eight-lane difference is retained, not averaged away
or advertised as a gain. A bounded eight-step diagnostic showed equal event
counts and close main kernel totals; diagnostic rates are excluded from the
untraced speed table. The N=1 pageable control was neutral on the currently
slower device, and is not a claim about peak fast-XTX throughput.

The original frozen baseline's automatic FlashNext Prefill failed allocation,
so it is not a speed reference. A later explicit 3072/768MiB-reserve control
actually fell back to 256 and failed the old global-FIFO activation check at
eight lanes. That failure is retained, not labelled a 3072 performance result.
The larger-row follow-up uses ctx32768, which covers the same approximately30K
prompt plus 256 outputs/lane with one physical KV segment instead of reserving
two segments for every slot. To retain the explicit 768MiB extra device reserve,
the final capacity scenario keeps 13 slow-device layers permanent and uses fixed
layers `27,35,43` on the 35-layer fast stage. Its 31.27GiB host store imports 30.80GiB;
the remainder exercises CPU-assisted transfer. The reserve is the existing
global setting on both cards, plus the 256MiB allocator guard; no per-device
budget feature or default change was introduced.

| Final local acceptance snapshot | Actual Prefill | Decode x1 / x2 / x4 / x8 |
| --- | ---: | ---: |
| 35B N=2, 30K, ubatch2048, final llama/runtime code | 4352.91 | 129.52 / — / 289.59 / — |
| FlashNext N=2, 30K, ctx32768, ubatch3072, one upload lane | 1068.39 | 35.38 / 54.56 / 68.77 / 82.08 |

The FlashNext row is a capacity/correctness scenario with different residency
and partial mapping, not a matched speedup comparison against the 1024 control.
All four cohorts finish with complete 256-token outputs/lane; the bounded
staging fallback recovers 40 whole-bank allocation failures and the service
drains normally. The same eight-lane configuration previously exposing global
FIFO rejection also finishes on the corrected runtime at its safe lower height.
The original 38912/eight-slot layout is still allowed to fall back; 3072 is not
promised when its physical runtime envelope cannot hold it.

Final 35B regression additionally crosses the 32K KV boundary, inserts 6K Prefill
during Decode and checks deterministic reuse after cancellation. A fast-device
N=1 short run passes; its 16-token output is a smoke check, not a peak-throughput
benchmark. The 150K and full format/kernel tests use the earlier frozen revision;
the later changes affect row admission, ticket consumption and failed staging,
not their validated numerical kernels.

The review after this round found remaining staged-continuation and replay-fusion
gaps, retirement-audit work and final qualification gaps; the overall structural
definition is not yet fully satisfied. The progress and measurements above remain
valid within their recorded conditions. Source snapshots, commands, every failed control, raw
replies, module results and artifact hashes are retained under task
`20261115-210000-moe-unification-71c4`. The final executable is
`infr-unified-r14.exe`, SHA256
`9eed3c1ddb0f87d74c0d891aa849dcee8a5d3031c8a1b72f47b292eae6098360`;
its build provenance is HEAD `2f828735f` plus `r14-source.patch`, subsequently
committed without changing the runtime source. No production launcher or
release artifact was replaced.

| Local commit | Scope |
| --- | --- |
| `af946f60a` | Structural definition and execution-chain acceptance contract |
| `630df5bc3` | Ordered same-request Prefill ubatch pipeline across N device stages |
| `91cd12405` | Common stage resources, expert math, fusion and segmented replay |
| `920694ea7` | Common live workspace admission for immutable expert stages |
| `2f828735f` | Optional ordinary-stage pager diagnostics |
| `9ec4345d8` | Runtime Prefill row negotiation after load-only fallback |
| `3133074a1` | Independent-session activation delivery order with generation checks |
| `789c02375` | Bounded pre-submit staging fallback under partial-import pressure |

Existing boundaries remain: no P2P claim, no multi-UMA admission without a shared
physical-RAM allocator, and no new MTP/Lookup, autonomous multi-token generation
or small-Prefill specialization. Hardware evidence here is two Windows XTXs;
portable shader/contracts do not replace physical ARM/wave64 qualification.

## 2026-11-16 — layer-local Prefill compute blocks

This scoped follow-up replaces the whole-resident-stage host tile loop with
one layer-plan loop in the common stage runner. Logical delivery rows and
compute rows are independent for N=1 and N>1: adjacent resident layers use
the configured small compute block, while pageable layers consume the
admitted large block. Same-device hidden/HC accumulation remains on the GPU;
only actual device boundaries publish an activation frame. The default
resident compute block remains 256, with 512 measured as a comparison.

Compared with `c676432af`, excluding indentation-only changes: production
code adds 463/removes 215 lines; tests add 215/remove 84, a combined net
increase of 379 source lines. The old host tile loop is removed. The added
capacity accounting and device-local accumulation are new capability, not
claimed as a reduction in the remaining unification backlog.

Internal tiles do not create scheduler sequences, commit partial prefixes,
or sample intermediate results. Position-dependent state advances in token
order. Failed partial execution invalidates the state rather than replaying
already executed tiles. Prefill/Decode switches and independent Decode rows
retain their existing session ownership. Decode skips the tile planner and
accumulation allocations entirely.

The accumulation block is charged by the same formula during cold arena
planning, physical ubatch fallback and live admission. This fixes the initial
18GiB mixed-layer admission failure without increasing its budget. Drained
Prefill scratch can be rebound across graph topologies only at exactly equal
capacities; unused allocations are released before growth, and genuine
read-before-write scratch retains its zero-reset contract.

The integration passes 494 library tests, the targeted workspace tests, and
explicit GPU tests for mixed fixed/pageable experts and one-to-eight independent
session states. Real workloads cover 35B two-device full residency, one-device
mixed layers with two slots, and FlashNext two-device mixed layers with PLE.
The experiment and build identities are retained under task
`20261116-171000-layer-prefill-64b2` in local evidence/results.

| Final scoped comparison, tok/s | Prefill old / 256 | Decode old / 256 |
| --- | ---: | ---: |
| 35B, N=2 fully resident, 6K | 2924.8 / 2919.1 | 147.35 / 144.97 |
| 35B, N=1 mixed layers, 6K, two slots | 2076.4 / 1792.7 | 115.45 / 112.67 |
| FlashNext, N=2 mixed layers, 30K | 1992.0 / 1711.4 | 41.50 / 41.65 |

The final FlashNext 512 comparison reaches 1844.5 Prefill tok/s, 7.8% above
256, with essentially equal Decode. Both final FlashNext configurations and
the refreshed old control use the same 10.43GiB measured expert arena and
three upload lanes; the earlier 11.55GiB-arena round remains separate evidence.
Each real workload emits 768 tokens twice; Decode is total tokens divided by
total engine-reported time. The 35B small Decode differences are retained in
the table rather than represented as a measured speedup. A final real-weight
1025-Prefill / Decode / 257-append / Decode check compares 179,200 hidden/HC
values against identical tile geometry: bit-exact, maximum error zero.

Performance is a deliberate remaining policy discussion: fixed 256 reduces
Prefill throughput in the tested mixed layouts. The user explicitly retained
256 after reviewing that regression and requested a 512 comparison. This
follow-up completes the scoped capability integration; it does not satisfy
the overall no-regression acceptance requirement or declare the remaining
runtime-unification work complete. No new MTP/Lookup, P2P, expert placement or
automatic layer-allocation policy is included.

An appended-activation oracle using independently partitioned real-model
stages also differs with this feature disabled. Its failed controls remain
recorded separately; it is not counted as a passing numerical test or a new
failure proven to originate in this change. Hardware performance qualification
here remains limited to the two Windows XTX devices.
