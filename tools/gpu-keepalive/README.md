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
```

这里的设备编号来自工具自己的 OpenCL 列表，与 Vulkan 编号不同；会同时打印 PCI bus 方便核对。`--pulse-us` 是启动校准目标，实际耗时随频率和调度改变。工具不修改系统定时器精度，也不忙等。

`--start-paused --control-file PATH` 可供自动化实验使用，文件内容为 `on`、`off` 或 `stop`；更新文件时建议原子替换。尚未开放为引擎默认策略。

源码 `Program.cs` 可用 Windows 的 .NET Framework C# 编译器独立编译，无需构建引擎：

```powershell
& "$env:WINDIR\Microsoft.NET\Framework64\v4.0.30319\csc.exe" /nologo /optimize+ /platform:x64 /target:exe /out:OUTPUT\MoE4All-GPU-Keepalive.exe Program.cs
```

研发输出目录遵守工作区磁盘规则，使用 `local-work/bin`。本轮测量与原始日志保存在 `local-work/evidence/infr/20261114-134452-single-clock-ab7c`，汇总在对应 `results/infr` 目录。
