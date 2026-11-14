# GPU 轻量保活实验工具

用于双卡单路 Decode 轮流等待时的性能状态实验。独立启动，不改变引擎、驱动频率、电压、功耗限制或开机启动项。当前在两张 RX 7900 XTX 上验证。

双击同目录的 `Start-GPU-Keepalive.cmd` 或 `MoE4All-GPU-Keepalive.exe`。默认仅选择 RX 7900 XTX，每卡一个 64 线程工作组，按启动校准约 10 微秒的短计算，完成后休眠 2 毫秒；始终最多一个任务在途，无大块搬运和显存带宽负载。

- `P` 暂停／继续，`Q`、`Esc` 或 `Ctrl+C` 退出。
- 不再推理时暂停或退出。当前是独立探针，尚未与引擎的层段等待事件绑定。
- 不锁定某个具体 MHz；小任务只是帮助驱动保持活跃性能状态。
- 模型提频和吞吐提高后，总功耗会增加，不能把它等同于保活 kernel 自身的计算开销。

依赖 Windows 自带的 .NET Framework 和显卡驱动提供的 OpenCL；不下载模型、Python、NuGet 或其他软件。引擎本身仍使用 Vulkan。驱动的 OpenCL 运行时会额外占用一些 RAM，EXE 文件大小不代表运行内存。

可选参数：

```text
MoE4All-GPU-Keepalive.exe --list
MoE4All-GPU-Keepalive.exe --devices 0,1 --pulse-us 10 --interval-ms 2
MoE4All-GPU-Keepalive.exe --seconds 60
MoE4All-GPU-Keepalive.exe --devices 0,1 --threads 1 --iterations 0 --interval-ms 16
```

这里的设备编号来自工具自己的 OpenCL 列表，与 Vulkan 编号不同；会同时打印 PCI bus 方便核对。`--pulse-us` 是启动校准目标，实际耗时随频率和调度改变。`--threads` 可取1～64；`--iterations 0` 只写结果、不执行循环。停止时打印实际平均脉冲间隔，不能把休眠请求值当作真实间隔。工具不修改系统定时器精度，也不忙等。

`--interval-ms 0` 仅供连续提交实验：当前XTX上连续提交也会有明显CPU与整卡功耗成本，不作为默认或省电建议。任务仍是有界短kernel，不使用无限GPU循环。

`--start-paused --control-file PATH` 可供自动化实验使用，文件内容为 `on`、`off` 或 `stop`；更新文件时建议原子替换。尚未开放为引擎默认策略。

源码 `Program.cs` 可用 Windows 的 .NET Framework C# 编译器独立编译，无需构建引擎：

```powershell
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /optimize+ /platform:x64 /target:exe /out:OUTPUT\MoE4All-GPU-Keepalive.exe Program.cs
```

研发输出目录遵守工作区磁盘规则，使用 `local-work/bin`。本轮测量与原始日志保存在 `local-work/evidence/infr/20261114-134452-single-clock-ab7c`，汇总在对应 `results/infr` 目录。

## 后续筛选与引擎集成边界

2026-11-14追加实验位于 `local-work/evidence/infr/20261114-144906-keepalive-tune-26c1`：

- 1线程、零循环、休眠请求16ms，实际平均约26ms：35B 30K双卡单路约120.4 tok/s；64线程参考约121.9。继续拉长到实际约45/77ms则降到约112/92，不选作性能优先参数。
- 无LLM的空闲XTX，间歇方案整卡约20～21W，减少线程和循环没有明显压低这个活跃状态成本。它不是纯ALU计算功耗。
- 连续只写一个数约32W、约1.1 CPU核；连续一线程计算约106W、约0.5 CPU核，空闲基准约6～9W。均不符合净增10W以内的目标，不默认启用。
- AMD XTX已实测，其他厂商和系统仅做接口/机制调研，不能把同一时间阈值当作全卡通用保证。

当时确定的集成边界：复用引擎设备和预录命令，不要求用户启动外部工具；按每设备的等待依赖、计算、空闲及辅助模块占用状态启停，单卡是同一拓扑的特例。真实工作优先，最多一个短任务在途。若采用周期保活，计时需跨短等待累计。无收益或不支持时关闭。该阶段尚未验证Vulkan同进程版本，后续结果见下节。

## 引擎内提前唤醒

引擎现已提供独立于本工具的试验开关：

```text
--set device.decode_prewake_dispatches=384
```

默认0关闭。有效工作量1～512；384是本机两张XTX、35B、30K的筛选值，不是跨厂商默认值。320接近升频临界且有波动，384连续长生成更稳定；512继续加大工作量不划算。它复用当前Vulkan设备、现有kernel和预录命令，不加载OpenCL或启动外部程序，不改变驱动频率、电压或全局计时器。

- 调度器派发一段Decode后，向空闲的后继设备发送一次有期限的唤醒提示；末段也可唤醒首段，为下一token做准备。
- 单设备没有远端等待，不发送提示。已有前向任务的设备跳过提示；活动请求形成的批次数足以填满设备流水线时也跳过，避免向短暂的批次交接空档塞入额外工作。已排入队列的真实执行和释放优先。
- Prefill不产生提示。请求结束后不周期保活；辅助阶段占用设备执行租约时跳过。取消边界可能已有一个有界小任务在途，它不访问模型状态。
- 启动时提前录制，唤醒只读写自己的一个元素，保持最多一个小任务在途。它不操作专家LRU、KV、激活传输或模型命令准备包，也不借用统一显存池。
- 有界队列中的提示有异步消费回执，保证窄队列的调度活性；它不改变会话状态，也不阻塞正式任务的派发。
- 初始化或执行失败会报告警告并停用此可选功能。结束时的qualification日志记录尝试数、完成数和宿主等待时间；宿主等待时间不是纯GPU时间。

采用“前段派发时立即提前唤醒”，不使用固定周期。Windows延时提示的试验没有收益，不提供对应的用户参数。若后续某设备需要周期路线，应另测真实间隔，不能把Sleep请求值当作实际间隔。

AMD的[动态性能管理](https://rocm.docs.amd.com/projects/amdsmi/en/latest/conceptual/perf-determinism.html)和NVIDIA的[空闲降频说明](https://docs.nvidia.com/deploy/nvidia-smi/)没有给出适用于全部型号的统一降频时间。当前硬件结论只覆盖本机XTX，其他品牌需要验证。
