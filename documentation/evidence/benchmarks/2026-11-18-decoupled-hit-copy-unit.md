# 完整 Hit / Shared 与整专家复制解耦：单元验证

2026-11-18。仅 Decode 专家段单元；没有完整模型测试，没有修改正式运行时或默认策略。

后续补齐了 [双队列成本拆解](2026-11-18-dual-queue-cost-unit.md)：用空任务和单独复制定位 ready/done 衔接，并比较队列 family、同步方式及复制工作组粒度。

进一步的 [单队列启动顺序对照](2026-11-18-event-start-order-unit.md) 表明：移除 SetEvent 后，GU-first 仍出现几乎相同的复制启动延迟；不能把该延迟主要归因于事件指令本身。

## 执行图

```text
预备好的路由结果 ┬─ H GU+SiLU → H Down×scaler ─┐
                │  （H 含 routed hit、Shared） │
                └─ 整专家复制 Gate/Up/Down ────┤
                                               join → M GU+SiLU → M Down、求和
```

H 与复制不共享可写区；内部 GU→Down 的依赖只同步 H，不等待复制。两项完成后才读取缺失权重并计算 M。GU 不重复计算，Down 保留输出维度并行，不使用最后一个工作组包办整个专家。输出中间区仍存在，但无需经过 CPU。

这是一个任务图，H 不必强制融合成一个 kernel。普通 COMPUTE→COMPUTE 屏障即使只列 activation buffer，执行依赖仍会包含此前同阶段的 CU 复制；这正是原先“写了两块工作却未让完整 H 重叠”的问题。

比较的实现：

| 名称 | 依赖与队列 |
|---|---|
| old_ug | 既有 GU-first，复制后算 activation / 全部 Down |
| fused_ug | 相同 GU+SiLU 融合，但全部 Down 仍在复制后的 join 之后；公平计算基线 |
| joined_h | 先发复制、再完整 H；普通屏障造成 Down 等复制，作为负对照 |
| serial_h | 复制完成后再计算 H，保持相同完整 H 算法 |
| event_h / event2_h | 同队列，GU 后设事件、复制、只等 GU 事件、H Down，最后 join |
| auxiliary_h | 辅助计算队列复制，主队列算完整 H；GPU timeline 衔接 |
| auxiliary_hit | 主队列复制、辅助计算队列算完整 H；交换工作位置的对照 |
| khr_h | KHR 间接复制与计算使用分离的阶段依赖；驱动决定实际执行单元 |

同队列只提交一个命令缓冲；双队列一次性提交两套命令。中途没有 CPU 等待、回调或上传，末尾只等最终完成。事件只用于同队列；跨队列使用 timeline semaphore。[Vulkan 事件规范](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdWaitEvents2.html)

## 测量与正确性

- 快 PCIe XTX（Vulkan0），保持用户当前功耗设置。Q5_K 的 2048×512、IQ2_S/IQ4_NL 与 IQ3_S/IQ4_NL 的 2560×640 合法合成权重；Shared 为 Q8_0。
- 1／2／4 个 token，8 个 routed 专家，加 Shared；同批 token 复用同一组专家、打乱 slot 顺序，缺失专家只复制一次。逐一测试 miss0～8；路由、输入生成和命令录制不计时。
- 每项 8 次预热、32 次正式配对，方案顺序轮换及反转。同轮所有方案读取同一物理 RAM 源地址；各轮轮换约 192 MiB 的导入源帧。
- 正式 GPU bookend 包含内部同步、事件复位、scaler 与求和，不含 shader 时钟探针。另用独立 SPV 采集所有有效工作组的设备时钟区间，证明实际执行顺序；不能用带探针时间替代正式时间。
- 正常输入、512 倍输入及更换 slot 后重放同一录制；检查输出、H 逐专家输出、缺失权重毒值覆盖、全部角色逐字节一致、guard、只读输入/Shared 和整个导入 RAM。误差门限沿用 `2e-6 + 1e-4 * abs(reference)`。
- 单段矩阵 81 个工况×9 种实现；另有 Q5_K 八段连续录制的 12 个工况×9 种实现。八段使用重复单元输入和权重，不代表八个真实模型层。

早期实验发现新事件路径在重放时可能读到旧 signal。复位与再次置位之间改用 ALL_COMMANDS 执行依赖，并补齐最终主机可见性边界；没有修改正式事件实现。修正后再完成全矩阵。规范明确说明 Set/Reset 之间没有天然顺序保证。[事件复位规则](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdWaitEvents2.html)

## 结果

最终数值与配对分位数见本地完整结果；以下汇总由最终日志更新。

单位 µs，4 个 routed miss；H 含其余 4 个 routed hit 与 Shared。负的配对差表示新方案更快。

| 权重格式 | 路数 | 融合 GU 基线 | 完整 H Event2 | 逐轮配对差中位数 | 配对 P10／P90 |
|---|---:|---:|---:|---:|---:|
| Q5_K | 1 | 346.30 | 339.94 | -6.32 | -8.40／-5.52 |
| Q5_K | 2 | 362.04 | 364.22 | +2.44 | +0.96／+8.20 |
| Q5_K | 4 | 400.76 | 401.70 | +0.24 | -2.96／+3.64 |
| IQ2_S / IQ4_NL | 1 | 350.02 | 361.94 | +12.78 | +10.40／+14.64 |
| IQ2_S / IQ4_NL | 2 | 392.40 | 420.68 | +29.68 | +25.92／+41.68 |
| IQ2_S / IQ4_NL | 4 | 478.16 | 546.22 | +68.32 | +65.32／+79.84 |
| IQ3_S / IQ4_NL | 1 | 397.60 | 414.30 | +15.80 | -4.08／+19.84 |
| IQ3_S / IQ4_NL | 2 | 440.86 | 465.90 | +25.56 | +19.84／+45.40 |
| IQ3_S / IQ4_NL | 4 | 528.46 | 589.50 | +60.78 | +59.08／+63.64 |

全 hit 统一使用完全相同的既有完整计算分支，不强制换成低并行度整段融合。Q5_K 八段重复录制、单路 miss4，Event2 对旧 GU-first 每段配对中位数省 8.25µs；辅助计算队列依然未摊平衔接成本。

| 时钟诊断方案 | 样本数 | Down 与复制有执行交集 | Down 早于复制结束而全部完成 |
|---|---:|---:|---:|
| joined_h | 18 | 0 | 0 |
| event_h | 18 | 18 | 14 |
| event2_h | 18 | 18 | 14 |
| auxiliary_h | 18 | 18 | 15 |
| auxiliary_hit | 18 | 12 | 10 |

例如 IQ2_S 四路 miss4：Event2 的 GU 区间为 0～19676 tick，复制到 18563 tick 才开始，Down 为 19885～40751 tick、复制于 48195 tick 结束。Down 确实被盖住，但复制前段被推迟；对应负对照复制从 0 tick 开始。该时钟采样带探针，只作执行顺序证据。

正式矩阵、放大输入和八段重放全部通过；rustfmt、Clippy `--lib --tests -D warnings` 与新增诊断 SPV 的 spirv-val 通过。

最终测试 EXE SHA256：`69413e682f03bbbaeabca2e2624e6e3ddc21abd964185ad3951dd739b28ba749`。阶段为 `smoke-v8`、`matrix-v5`、`batch-v2`。

## 结论与边界

完整 H 和整专家复制可以独立推进；不需要为了重叠重复 GU，也不需要让 hit Down 等待 miss 权重。设备时钟显示负对照的 Down 与复制无交集，而事件、辅助队列路径确有交集。

但可实现重叠不等于总时间必然下降。GU-first 本来就能遮盖部分 GU；新路径增加的可隐藏工作主要是 H Down。事件方案将复制发在 GU 信号之后，可能推迟复制开始；双队列则增加 GPU 队列衔接成本，交换任务位置也未普遍胜出。复制与计算仍共享硬件资源。这些因素必须以完整单元计时判断，不能只把时间线画成重叠后相减。

设备时钟只使用跨工作组一致的 realtime clock，保留原始 tick，不把它当纳秒。[GL_EXT_shader_realtime_clock](https://github.com/KhronosGroup/GLSL/blob/main/extensions/ext/GL_EXT_shader_realtime_clock.txt) KHR 复制是 opaque 命令，本轮没有其复制 shader 探针，因此不声称已证明硬件 DMA 与计算重叠。[KHR 间接复制](https://docs.vulkan.org/refpages/latest/refpages/source/vkCmdCopyMemoryIndirectKHR.html)

保留独立执行实现及复现入口，不全局启用，不从本轮结果推导整模型速度或另一张卡的结论。

## 复现

- 测试：`crates/infr-vulkan/src/decoupled_expert_contract.rs`，默认 ignored，所有代码仅用于 test 构建。
- 普通 SPV 复用 `scripts/build-full-expert-probes.py`；独立时钟 SPV 使用 `scripts/build-decoupled-probes.py`。生产包不包含它们，不新增依赖。
- 任务：`20261118-185300-decoupled-hit-copy-e652`。原始日志、失败记录、白名单参数、源码快照与构建身份保存在 `local-work/evidence/infr/<任务>/`；完整 0～8 miss 表、配对样本和时钟结果在 `local-work/results/infr/<任务>/`。
- 最终阶段、构建 hash 与静态检查结果见任务 manifest。

历史完整 H 实验的源帧曾按方案编号变化，本轮已修正复现入口；不能把旧表直接与本轮配对结果混合统计。
