# Qualcomm NPU 接入准备

本轮目标：固定分工的跨后端执行。计算段在初始化时指定执行设备；运行时仅在该后端内部选 kernel，不跨后端重试。长期状态不迁移。CPU 的边界通知和复制，与显式分配给 CPU 后端的计算分别处理。

## 已实现的必要接口

- `infr-core::fixed_runtime`：固定计算段、设备身份和内存域、预分配的 CPU 中转缓冲、同步完成边界。多个段可引用同一设备，不重复注册物理设备。不推导或累加各共享设备的 RAM 容量。
- `FixedRuntime` 是阶段内部的固定计算计划，不另建会话队列或自动分配器。现有会话调度仍由 `PipelineScheduler` 负责；`MoERuntime::from_prepared_scheduler` 可接入预先构造的执行端。
- 每个计算段保有自己的计划、权重及输入输出缓冲。跨边界只接受相同类型、形状的连续张量；转换需要在图中显式声明。第一版使用 CPU 中转，尚无 Vulkan/Hexagon 零复制互通。
- 同一设备内的只读边界直接复用缓冲；会写入输入的消费者仍使用独立缓冲，避免改变其他消费者看到的数据。
- 未初始化输入在执行前报错。部分执行后失败或取消使整个计划不可重放；已提交工作完成后才释放资源，不发布部分结果。

## Hexagon 后端

`infr-hexagon` 实现现有 `Backend` 接口，通过上游 GGML 的原生 Hexagon kernel 运行库调用 FastRPC/HVX/HMX。只加载 `ggml-base` 和 Hexagon 库，直接调用 Hexagon 注册入口，不加载其他计算后端或上游调度器。保留本引擎的计算图和设备放置。

首批语义：无偏移的 Linear、RMSNorm、连续无 clamp 的 SiLU Gate×Up、Add。权重支持 F32/F16、Q4_0/Q4_1/Q5_0/Q5_1/Q8_0、Q2_K～Q6_K 的类型转换；具体形状仍必须通过设备逐节点检查。上游可能拒绝其中某些组合，不能将适配器支持视为实机支持。

权重与激活使用不同原生缓冲；权重上传标记为 WEIGHTS，由原生运行时处理布局。原生图和分配跨次复用，通过缓冲身份与修订号避免重复上传。第一版保留主机绑定缓冲与原生共享分配两份数据，尚未实现直接共享分配；不可据此宣称模型内存零复制或 RAM 减半。

运行库固定为 llama.cpp `b12549`，下载压缩包使用 SHA256 校验并附带原始许可证。用户端无需完整 SDK。系统必须有可用的 CDSP 固件和 FastRPC 运行库。

## 手机验证程序

`crates/infr-hexagon/examples/npu_probe.rs` 测试完整块：

```
外部设备 RMSNorm ──→ Hexagon Gate/Up/SiLU/Down ──→ 同一外部设备残差相加
        └──────────────── 残差 ──────────────────────────────┘
```

- `--mode cpu`：本引擎 CPU 参考链。
- `--mode hexagon`：明确指定 CPU 外段、NPU FFN；CPU 外段不是 fallback。
- `--mode mixed`：Vulkan 外段、NPU FFN，需 `--features vulkan` 构建。
- `--rows 1/2/4/8/128`：分别准备固定形状的计划；不在运行中换设备。
- `--repeat N`：改变输入并重复执行，与本引擎 CPU 参考逐次比较，非有限值或相对 L2 误差超过 3% 时失败。
- `--model PATH --layer N`：读取真实 GGUF 的 dense FFN Gate/Up/Down 原始权重，不运行完整 LLM 文本生成。拒绝不匹配的模型、超过 256 MiB 的 FFN 权重及超过 64 MiB 的单个激活。

默认合成夹具用于脱离模型排查。计时包含计算段及 CPU 衔接，不是 LLM Decode tok/s。

构建使用 `scripts/build-npu-probe.py`，显式传入仓库、共享工作根、NDK、Rust 目标 sysroot 和输出目录。沿用已有缓存，并在资源协调器的 resource 租约中运行。产物包含 Android ARM64 程序、v73/v75 运行库、校验清单、`run.sh`、`Test-NPU.cmd`。Windows 双击 CMD 可通过已授权的 ADB 安装到 `/data/local/tmp/moe4all-npu-probe` 并运行 Vulkan→NPU→Vulkan 测试。直接在设备执行：

```sh
sh /data/local/tmp/moe4all-npu-probe/run.sh --mode hexagon --rows 1 --repeat 10
sh /data/local/tmp/moe4all-npu-probe/run.sh --mode mixed --rows 4 --repeat 10
```

## 验证边界与后续

主机测试覆盖固定分段、设备复用、输入完整性、错误/取消、无跨设备 fallback、量化形状校验。另用**显式 CPU 插件**检查原生 C ABI、完整 FFN 数值及上传修订逻辑；这不属于 NPU 硬件验证。

手机不可用，本轮不能确认真实 FastRPC 权限、设备节点能力、NPU 数值、运行速度及持续运行稳定性。ADB shell 成功后还需普通 App 身份验收。

当前是后端及子图接入准备，现有 CLI 的 Vulkan MoE 自动加载入口仍沿用原路径；尚不支持通过 CLI 指定任意 LLM 层给 NPU。完整 LLM 下放、自动分层、跨后端状态转换、共享内存快速通道、GUI 设备选择和 Linux IQ9 成品包留待设备验收后继续。本轮不改变现有 Vulkan 模型的默认执行路径。

上游来源：[Hexagon 后端](https://github.com/ggml-org/llama.cpp/tree/b12549/ggml/src/ggml-hexagon)、[公开 C ABI](https://github.com/ggml-org/llama.cpp/tree/b12549/ggml/include)、[固定版本产物](https://github.com/ggml-org/llama.cpp/releases/tag/b12549)。
