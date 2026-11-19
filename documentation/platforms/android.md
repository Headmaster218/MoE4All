# Android 原生基础 / Native foundation

当前提供 `arm64-v8a` 原生基础库，最低 Android 9 / API 28，使用系统 Vulkan 驱动。
原生 SDK 和 Android APP 共用这套底座；APP 提供对话、API、Benchmark 三个页面，不依赖 Android 命令行向导。CLI 仅用于 CI/ADB 验收。
当前手机验证覆盖 Qwen3.5-2B 的文字推理；其他模型、视觉和并发需独立验收。

## 接入

将 `jniLibs/arm64-v8a` 放入 APP 对应目录，配套 C 头文件位于 `include/`。
后续 JNI 层通过以下三个接口调用：

- `m4a_android_abi_version()`：当前 ABI 为 1。
- `m4a_android_call(input, length, output)`：UTF-8 JSON 请求与响应，长度显式传递。
- `m4a_android_buffer_release(output)`：释放响应并清零；禁止用其他分配器释放。

`output` 初始值必须为 `{NULL, 0}`。返回码：0 成功，-1 请求失败，-2 内部错误，
-3 输入/输出缓冲无效。请求最大 512 KiB；响应为 `{ok,result}` 或 `{ok,error}`。
耗时操作在后台线程执行。基础库不安装信号处理器，不退出进程，不修改 HOME、环境变量或工作目录。
Release 使用 unwind：C ABI 会捕获 Rust panic，但无法恢复驱动崩溃或原生非法内存访问。

| operation | 输入 | 结果 |
| --- | --- | --- |
| `version` | 无 | 引擎/ABI/协议版本与大小限制 |
| `prepare_paths` | `data_root`, `cache_root` | 持久数据与缓存子目录 |
| `resources` | 无 | 物理 RAM、可用 RAM、进程 RSS |
| `devices` | 无 | Vulkan 设备清单，不加载模型 |
| `hardware` | 可选 `model_path`, `gpu_name`, `integrated`, `measure_storage` | 原生硬件信息及逐项采集状态 |
| `new_report_identity` | 无 | UTC 时间与随机 128 位报告 ID |
| `encode_report` | `kind`, `payload` | 已校验 `.m4b` / `.m4e` 文本 |
| `decode_report` | `text` | 原协议校验后还原正文 |
| `save_report` | `kind`, `payload`, 两个根目录 | 不覆盖已有文件，返回原件路径 |

`kind` 仅接受 `benchmark` / `error`。报告仍为 `MOE4ALL-SUBMISSION/1`，文件和解压后各
128 KiB。桌面 CLI 与 Android 共用同一 Rust 编解码器、校验器及测试向量，数据库和网站无需改格式。
报告生成不等于上传，必须由 APP 明确询问用户、展示公开信息后再使用既有上传协议。

## 路径、资源和探测

APP 必须传入自己的私有目录，例如 `Context.filesDir` 与 `Context.cacheDir`。
模型、配置、日志、报告属于持久数据；KV、kernel cache、临时文件属于缓存。不自动清理用户文件。
不需要 root、Android shell 或 Python；不申请任意共享存储权限。
APP 使用系统 SAF 文件选择器及持久授权。单文件以独立持有的文件描述符读取；分片需明确确认导入，保留原文件。

CPU/SoC、机型、Android 版本来自公开属性；RAM/RSS 来自 `/proc`。
不采集设备序列号、Android ID、IMEI、账户、MAC 或提示词。
Android Benchmark 的原生采集与桌面使用同一字段结构：拿不到的信息置空并记录原因，
集成 GPU 的 PCIe/H2D 不伪造为独显带宽；RAM 代数不按 SoC 名称推断。
模型读取测速只读，最多顺序 32 MiB、随机 8 MiB，调用等待上限 1.2 秒，进程最多一个工作线程；
必须在正式计时之外进行。它测的是带缓存读取，不能当作 UFS/NAND 的冷盘速度。
`reported_heap_total_bytes` 是驱动报告的堆总量，可能含受保护堆；不是可分配物理 RAM。
`physical_capacity_upper_bound_bytes` 也只是物理上界，不是分配许可。手机需给系统和 APP 留空间。
Benchmark 报告的共享 GPU 容量同样受物理 RAM 上界约束，另存驱动原始堆总量；
没有实时预算能力时不把总容量伪装成当前可用容量。这不修改设备的分配策略。

## 构建与验证

CI 使用固定 Rust 工具链、NDK r30 (`30.0.16248370`)、API 28 和 16 KiB ELF 对齐，
缓存 NDK、Cargo 下载与编译结果。`Android Native` workflow 可手动运行，产物为原生 SDK ZIP，
另附内部验收驱动；不触发正式 APK/桌面发行。
`scripts/android_release.py --help` 列出构建和打包参数，必须显式指定缓存、临时及输出目录。
打包会检查 AArch64 ELF、16 KiB 对齐、ABI 导出、运行依赖及文件 SHA256。

完整模型会话通过 app 操作提供：initialize、load、chat、benchmark、server_start/stop、cancel、unload、status 和 error_report。状态转换串行化，推理在后台执行；停止会等待已提交工作安全收尾。

APP 构建、功能边界和本地签名说明见 [Android APP](../../android/README.md)。
