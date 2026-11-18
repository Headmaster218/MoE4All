# 单队列 Event：复制晚启动来自哪里

2026-11-18。仅 Decode 专家段单元；不修改正式路径、模型、驱动或功耗设置。

## 语义

`SetEvent` 把完成条件接在来源工作后面；来源由“设置点之前的命令”和 source stage 决定。`WaitEvent` 才把这个条件接到后续消费者。设置与等待之间的独立工作可以继续，设置事件不等于必须先把整条队列清空。[SetEvent2](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdSetEvent2.html)、[WaitEvents2](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdWaitEvents2.html)

因此 `GU → Set(E) → Copy → Wait(E) → H Down` 能表达 GU→Down，同时允许复制与之重叠。当前使用 COMPUTE 来源范围，包含设置点之前的计算工作；若复制也在设置点前且通过 CU kernel 执行，复制也会进入来源范围。选择 ALL_COMMANDS 才接近“此前所有工作完成”；仍不表示设置点后所有独立命令都必须停住。

Event 用于同队列依赖，跨队列同步使用 semaphore；不是每条队列只能有一个事件。

## 新增对照

之前把复制晚启动过多归于事件方案，不足以证明是事件指令的主要开销。新增四种排列，使用完全相同的 GU、复制、Down 与尾段 kernel：

| 名称 | 命令排列 |
|---|---|
| CopyGu | Copy、GU 可独立执行，汇合后算 H Down、M |
| GuCopy | GU、Copy 可独立执行，无 SetEvent，汇合后算 H Down、M |
| GuSetCopy | GU、SetEvent、Copy，汇合后算 H Down、M |
| GuSetCopyWait | GU、SetEvent、Copy、WaitEvent、H Down，汇合后算 M |

四组均保留相同的事件复位前边界。8 次预热、32 次正式配对，轮换/反转顺序，同轮同一物理 RAM 源帧。只有首尾 GPU 时间戳的正式计时不含 shader 时钟探针。另用相同带时钟 SPV 的独立诊断比较启动顺序，复制真实发生在导入 RAM→VRAM。

XTX GPU0，Q5_K 的 2048×512 单路，IQ2_S/IQ4_NL 的 2560×640 单路/四路；4 routed hit、4 routed miss、一个 Shared。核对首次毒值覆盖、最终输出、权重字节/guard 与只读资源。

## 复制具体晚多少

下表是独立时钟诊断，经本机计数器标定换算的约数，单位 µs；不是无探针生产路径的精确 gap。每项为 8 次独立诊断中位数，以 GU/复制中最早开始者为原点。

| 工况 | CopyGu 的复制开始 | GuCopy 的复制开始 | GuSetCopy 的复制开始 | 实际 Event/Wait 路径复制开始 | 该路径 GU 完成 |
|---|---:|---:|---:|---:|---:|
| Q5_K 单路 | 0 | 21.07 | 20.93 | 21.00 | 24.82 |
| IQ2_S 单路 | 0 | 52.77 | 52.73 | 52.86 | 59.87 |
| IQ2_S 四路 | 0 | 190.61 | 190.53 | 190.91 | 202.99 |

**移除 SetEvent 后仍然晚启动，且晚得几乎相同。** 这轮能确认先后顺序是主要差异，不能继续把这几十/上百微秒说成设置事件本身的耗时。复制也都在 GU 全部结束前开始，直接说明设置事件没有强制后面的复制一直等到 GU 清空。

正式计时中，GuSetCopy 相对 GuCopy 的逐轮配对差中位数：Q5_K 单路 +0.18µs，IQ2_S 单路 +0.62µs，四路 +1.32µs；各组 P10/P90 均跨过零，未看到同量级的几十/上百微秒额外事件成本。

GU 是一批工作组，不是瞬间提交即可无限并行的一个指令。先发 GU 会改变前端发射与 CU 工作组可驻留资源的先后；复制也是 CU kernel，还要获得执行资源。复制先发能先开始请求 RAM 数据，GU 后发仍可利用其他资源。当前已经用对照确认顺序的影响，尚未进一步分离前端发射、CU slot、寄存器/LDS 等因素的份额，不能宣称一定是某项资源占满。

后续已补充另一种可表达完整 Hit 重叠的方式：把自主复制放进同队列的顶点阶段，保留 GU／Down 的计算 kernel，只让 COMPUTE 屏障衔接 GU→Down。该方式在部分 miss 工况有单元净收益，也有全 hit／低 miss 回退；不能直接全量替换。见[阶段分离的对照和适用边界](2026-11-18-stage-separated-hit-copy-unit.md)。

## 计数器标定与边界

`clockRealtime2x32EXT` 在设备内全局一致，但规范不定义时间单位，不能直接套用 timestampPeriod。[GL_EXT_shader_realtime_clock](https://raw.githubusercontent.com/KhronosGroup/GLSL/main/extensions/ext/GL_EXT_shader_realtime_clock.txt)

单独用一个有迭代上限、仅一个有效线程的时钟循环，对比实际 shader tick 跨度和 GPU 首尾时间戳。20000／60000／120000 tick 三组的中位数回归得到约 0.009991µs/tick，固定首尾偏移约 23.78µs，三点残差绝对值不超过 0.10µs。5000 tick 组有不同的固定启动/收尾偏移，保留全部原始数据，但不混入同一固定偏移回归。该换算仅用于本机诊断约数，不作为其他 GPU 的单位约定。

正式 GPU 总耗时 CopyGu→GuSetCopyWait 为 Q5_K 单路 362.82→351.40µs、IQ2_S 单路 383.88→401.14µs、四路 528.48→602.44µs。保留原始配对样本；不能拿带时钟的分段直接相加解释这些无 shader 探针的总时间。

## 复现

- `crates/infr-vulkan/src/event_start_contract.rs`，默认 ignored，所有新增 Rust 仅在 test 构建使用。
- `scripts/build-event-clock-probe.py` 构建有界时钟校准 SPV；普通与带时钟的 FFN/复制 SPV 复用前两轮产物。新 helper 的 SPV 与本轮实测产物 SHA256 完全一致。
- 任务 `20261118-204800-event-start-f7b9`；原始证据与完整分析分别在 `local-work/evidence/infr/<任务>/` 和 `local-work/results/infr/<任务>/`。包含 32 个标定样本、12 条正式结果及 96 个独立时钟样本。
- rustfmt、Clippy `--lib --tests -D warnings`、校准 SPV 的 spirv-val、正确性及 guard 检查通过。最终构建、相关源码与 SPV hash 见任务 manifest。
