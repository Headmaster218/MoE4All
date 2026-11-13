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

例如：`--set paging.resident_layers=0-7,24-31`。经典 CMD 可在额外 `--set` 中填写；目前不自动挑选常驻层。

## 当前边界

支持普通 Attention、Qwen3.5/3.6 和 Qwen3.8 的分层状态；其他需要额外边界状态的架构明确拒绝。多设备暂不支持 MTP、约束语法采样和 SSD 会话 KV 复用；普通采样、流式 API、多槽和图文输入走同一层段调度。

当前多设备仅开放独立显存 GPU。UMA 混合设备需要跨设备统一物理 RAM 记账后才能开放；不能把两张卡的共享内存预算简单相加。自动分层、跨平台真正 P2P 与张量并行不属于这条层段路径。

多设备 Benchmark 报告尚未接入；`bench` 收到 `multi.pipeline` 时明确拒绝，避免生成实际只跑单卡的误导结果。开发阶段使用多设备 `serve` API 验证。
