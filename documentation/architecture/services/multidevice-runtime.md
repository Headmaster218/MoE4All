# 多设备运行时

LLM 通过 `multi.pipeline` 按设备顺序连续分层；`multi.pipeline_layers` 可指定不均匀层数。每个设备只持有自己层段的权重、KV 和循环状态，独立探测能力并缓存 kernel；不要求设备同型号。单卡入口不变。

```powershell
.\infr.exe serve MODEL.gguf --dev Vulkan0 --ctx 34k --parallel 2 --set multi.pipeline=Vulkan0,Vulkan1 --set multi.pipeline_layers=24,16 --set spec.mtp=false
```

上例层数合计 40，仅适用于 40 层模型；实际值必须与模型匹配。经典 CMD 可填写设备顺序和层数。启动前先用 `infr.exe devices` 核对索引。

源码工作区的经典 CMD 可通过 `local-work/runtime/moe4all/development/classic-engine.path` 选择已冻结的本地 EXE（文件内容为绝对路径，必须位于该工作区的 `local-work` 内）。发行包仍从启动脚本旁读取 `infr.exe`。

## 执行与资源

- 每卡一个长期 worker，各层段内部沿用 GPU 驻留控制器、专家驻留表和 LRU。全驻留时不创建专家 RAM 副本；放不下时使用该卡自己的统一显存池和专家 pager。
- 1–8 个会话各有独立 KV、位置和循环状态，兼容的 Decode 按层合批。一个长 Prefill 完成后才接下一个；切入 Prefill 前先收完已在途的 Decode。
- 跨卡只传 hidden 与必要的 HC residual；Prefill 使用有界主机缓冲，Decode 优先使用预先导入两端的共享 RAM 缓冲，由 GPU 复制。仍需主机见证完成，不能等同于 VRAM P2P。句柄/设备身份不匹配、真实 OOM 或设备丢失不会被伪装为成功。
- 缓冲使用序列号和租约，消费并结束所有引用后才能复用。取消、错误和槽位释放均先排空执行，再重置该槽状态。
- 启动时先创建各设备及有界跨卡缓冲，再预热权重和专家缓存；传输资源计入同一个进程 RAM 预算，避免缓存占满预算后才补申请。
- `placement.embedding=inherit|cpu|VulkanN` 与 `placement.vision=inherit|VulkanN` 将整个辅助模块放在指定设备。继承为 LLM 第一张卡；同卡模块共享统一显存。CPU 转录/语音合成路径不变。
- 全驻留仍有加载缓冲、CPU 控制元数据；FlashNext 的 PLE 仍需 CPU 查表。系统 RAM 预算不等于各卡可以各自复制一整套专家。

## 固定专家层与分页层混合

`paging.resident_layers="0-3,12,24-27"` 指定全局从零计数的层号，范围两端均包含；`"all"` 表示全部层，留空保留原来的自动策略。各卡只加载本卡层段内的交集，因此同一份配置可跨多个层段使用。

指定层的完整 routed 专家作为固定权重先申请，不进入统一池 LRU，也不建立对应 RAM 专家副本。其余层仍使用原来的统一显存池、GPU 持有 LRU、Host DMA／CPU 上传及 SSD 回退。RAM 专家预算与 Host DMA 导入只覆盖这些分页层。

该选项是固定驻留承诺，不是可回收的热度提示。它会减少统一池空间；预先扣除固定权重、KV、runtime 及分页最低空间后若放不下，启动会报错，不会静默丢掉指定层或修改 RAM 目标。`paging.cache` 仍控制剩余分页层的缓存，不能把已指定的固定层重新变成分页层。未指定层在整段都能全驻留时仍可走原有全驻留路径。

例如：`--set paging.resident_layers=0-7,24-31`。经典 CMD 可在额外 `--set` 中填写。

### 指定设备全驻留，自动求层数

`multi.pipeline_layers=auto-resident:Vulkan0` 要求 Vulkan0 的层段全部常驻，并根据启动探测自动选择连续分层；可用逗号列出多个设备，例如 `auto-resident:Vulkan0,Vulkan2`。这里的编号是物理设备编号，必须已包含在 `multi.pipeline` 中。其余设备仍可分页。此模式仅用于 MoE 的自动专家缓存容量，与显式 `paging.cache` 互斥；原有 `paging.resident_layers` 承诺保留，不会被自动删掉。

探测区分实际 PCIe 上传带宽、导入 RAM 后的 GPU 自主复制带宽，以及 CPU 协助的固定提交／完成成本。估算采用缓存容量占比推导 miss，在有映射的部分计自主复制，其余计 CPU 上传和每层固定开销。导入容量只是启动时上界，实际导入和最终驻留仍须通过运行时检查。该估算不等于准确的模型热度曲线，也不保证给出最快分层。

候选层段必须容得下固定权重、KV、runtime 与原有安全余量。全驻留候选同时给出可行 Prefill 上限，并将层号与上限交给原有加载器；放不下则报错，不静默改为分页。普通 `auto` 与手动层数的策略保持不变；需要这个驻留约束时应明确选择 `auto-resident`。

## 可选性能采集

多设备沿用 `prof.timeline_path`，默认关闭。原有采样窗口、CPU-only、GPU-only 及标签过滤继续有效；多设备中一个 step 是一个卡上的执行批次，可按设备、会话、序列号和位置关联完整前向。Prefill 也产生阶段 step，设置 skip/stride 时需计入。

trace 分别显示每卡的 IO／位置准备、激活输入、惩罚与 PLE 提交、图构建、绑定、后端执行、采样回读／激活发布及收尾。卡间 `activation_publish`／`activation_consume` 是包含完成等待的主机区间；GPU 队列、DMA 和 completion interval 仍由原有异步时间戳采集。每卡仅使用自己的校时样本，不混用不同 GPU 的原始 tick。completion interval 包含依赖和停顿，不等于纯计算忙碌时间。

持久命令重放使用原有提交中的首尾时间戳记录 `replay_completion_interval`；不为了采集关闭重放，不改变分段或 chain 长度，也不增加提交或完成等待。这个区间代表整段，内部算子需另用 `prof.ops` 的静态路径对照；不能把静态路径耗时当作正常重放耗时。

`prof.stages=true` 另输出阶段汇总，`prof.ops=true` 的算子表带 GPU 编号；这两个阻塞式 profiler 仍不能和 timeline 同时使用。关闭采集时不建立阶段采样数据、不读计时器、不分配查询池、不格式化统计，也不增加 GPU 同步。采集结果须与未采集速度对照，不能把测量成本算作正常推理耗时。

## 当前边界

支持普通 Attention、Qwen3.5/3.6 和 Qwen3.8 的分层状态；其他需要额外边界状态的架构明确拒绝。多设备暂不支持 MTP、约束语法采样和 SSD 会话 KV 复用；普通采样、流式 API、多槽和图文输入走同一层段调度。

当前多设备仅开放独立显存 GPU。UMA 混合设备需要跨设备统一物理 RAM 记账后才能开放；不能把两张卡的共享内存预算简单相加。跨平台真正 P2P 与张量并行不属于这条层段路径。

多设备 Benchmark 报告尚未接入；`bench` 收到 `multi.pipeline` 时明确拒绝，避免生成实际只跑单卡的误导结果。开发阶段使用多设备 `serve` API 验证。
