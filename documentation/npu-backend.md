# Qualcomm NPU 后端

## 实现范围

`infr-hexagon` 把引擎自己的计算 IR 降到固定版本的原生 Hexagon 算子运行库。模型解析、计算图、分词、采样、对话和 API 仍由 MoE4All 提供，不调用外部引擎的模型加载或生成接口，不需要 QNN 转换。

- 设备：初始化时选择 Qualcomm HTP；目前包内含 DSP v73 / v75，分别面向 QCS9075 和 SM8650。实际可用性取决于系统固件和 FastRPC 权限。
- 执行：权重、KV、卷积历史和 GDN 状态跨 token 保留；只在必要的输入/输出边界与 CPU 交换数据。首次上传后释放绑定缓冲的主机副本。
- 算子：量化/F16/F32 Linear、RMSNorm、LayerNorm、RoPE / MRoPE、SiLU / GELU / Sigmoid 门控、逐元素与广播运算、拷贝、KV 写入、Flash Attention、SSM 卷积、Gated DeltaNet、Softmax、Argmax。
- 模型：已接完整的 Qwen3.5-2B-Q4_K_M 文本前向，以及共享 `MoeFfn` 语义的 routed MoE 前向；包含 GDN、全注意力、共享专家和输出头。Qwen3.6-35B-A3B 的 Q4_K_M、APEX I-Balanced 已在 SM8650 上完成分页短测；不据此承诺所有模型和量化均可运行。
- Prefill：支持批量因果 Attention、卷积状态更新和 GDN 扫描；App 默认 64 行，支持 1–256 行。Decode 保留持久状态。目前只开放单会话、F16 KV；NPU 视觉及 NPU Embedding 尚未开放。

持久缓冲按当前计算段的真实读写依赖初始化，而不是按 IR 的全部声明初始化。无输出头的 Prefill 段不会提前分配词表投影；第一次实际执行该投影时，按完整矩阵的行宽创建原生权重。这样既避免一维量化张量被 HTP 重排布局过度扩张，也避免后续将同一完整矩阵误认成量化切片。关闭 `GGML_HEXAGON_RT_REPACK` 不适合作为量化模型的绕行方案；本次修复不提高 `GGML_HEXAGON_VMEM`，也不改变其默认值。

原生运行库自身按设备能力选择 HVX/HMX kernel。初始化准备时先执行带已知答案的 RMSNorm / F16 Linear / 门控小测试，再逐节点检查实际模型的原生算子支持情况，并执行一次完整模型前向。失败会明确退出当前加载，不在运行中改到 CPU 或 Vulkan。量化投影直接绑定原生完整矩阵，以符合 HTP 的重排要求；尚未准备独立权重的量化子矩阵切片会被拒绝。

## 多后端衔接

结构性能力直接使用引擎公共实现，后端只适配具体设备接口：

| 公共层 | 后端实现 |
| --- | --- |
| 模型前向、Graph / `MoeFfn`、KV 语义、分词与采样 | 原生算子降图、HVX / HMX 选择 |
| `Pager` 的驻留、LRU、pin 与回收规则 | 原生缓冲、分配 bank 和实际字节计费 |
| `HostPager`、`BlockIo`、按尺寸分池和 RAM 预算 | 可选 `ExpertCodec` 权重布局转换 |
| 分阶段执行、有效期和错误传播 | 设备提交、完成事件和读写接口 |

专家源始终是原始 GGUF；内存全容纳时初始化一次，不足时按需读取选中的专家，不扫描整张专家表预热系统缓存。可准备的后端布局由同一个 RAM 缓存保存，转换失败不会将半成品标成可用。量化布局展开后的大小计入缓存预算，原始读取量单独计数。原生已准备专家同样使用公共 `Pager`，在途图持有 pin，直到设备完成才允许替换；后端不另外维护一套 LRU。

原生分配按选中专家合并 bank，按物理分配的最后一个所有者回收，避免每个专家分别建立 FastRPC 映射。复用槽位时，canonical 上传通过公开接口清除旧的 tiled 状态；已准备布局按固定运行库 ABI 校验后写入。运行库版本或几何不符合准备条件时，初始化确定使用 canonical 布局，不在运行中更换计算设备。

`infr-core::fixed_runtime` 接受固定的设备表、计算段和边界。一个设备可重复承担多段，例如 Vulkan → Hexagon → 同一 Vulkan；CPU 在边界负责完成事件和传输，计算归属不会临时变化。设备身份与共享 RAM 域分开记录，避免把同一设备或同一 RAM 当成多份独立资源。

边界当前使用同步完成与已分配的主机中转缓冲，尚不是零复制。长期权重/KV/循环状态属于原来的后端；错误或中途取消后不重放已执行计算段。任意 LLM 层的跨后端自动分配及共享内存快速通道不在本次开放范围。

## Android App

App 与原有 Vulkan/CPU 入口共存：

1. 从系统可访问的模型文件选择 Qwen3.5-2B GGUF。
2. 设备列表中选择 Qualcomm NPU，槽位设为 1；正常进行聊天或启动局域网 API。
3. “更多选项 → Qualcomm NPU 诊断”查看运行库、HTP 会话、内核版本和失败原因。
4. 加载时完成完整前向检查，成功后才显示就绪。Benchmark 使用相同会话、同一套固定 token 三段采样和压缩报告，不另载一份模型；当前 NPU 只支持 x1。

主机 `.so` 放在 Android 原生库目录；Hexagon 的 ELF32 DSP skeleton 作为资源提取到 App 私有目录，由 FastRPC 加载，不能当作 ARM64 JNI 库加载。Manifest 可选声明 `libcdsprpc.so`，不影响没有 Qualcomm NPU 的设备安装。加载插件前先检查该厂商库的可见性；捕获初始化/分配等 C++ 异常，原生日志接入 App 日志。基础库保持进程生命周期，以保护 C++ 异常处理入口；设备插件随最后一个所有者释放，回收 FastRPC 会话和性能请求。同一原生设备的调用共用一把锁，启动探测只查设备描述，不打开 DSP 计算会话。无需完整 SDK 或模型转换，只需原始 GGUF。

`build-npu-app.py` 复用现有 Rust、NDK、SDK、JDK 和运行库缓存，输出签名 APK、SHA256、源码身份与运行库清单。构建须在工作区资源租约内运行，输出遵守磁盘规范。运行库固定为 llama.cpp `b12549`，下载压缩包与各库均核验 SHA256，并附 MIT 许可证。

## 独立运行与诊断

`npu-run` 是完整模型生成程序，使用同一引擎与后端，适用于准备好相应系统运行库的 Android/Linux ARM64：

```sh
export LD_LIBRARY_PATH="$PWD/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export ADSP_LIBRARY_PATH="$PWD/lib;/vendor/lib/rfsa/adsp;/vendor/dsp;/usr/lib/rfsa/adsp"
./npu-run --runtime-dir "$PWD/lib" --model /path/Qwen3.5-2B-Q4_K_M.gguf --context 2048 --prefill-rows 64 --prompt 'The capital of France is' --tokens 32
```

`npu-probe` 保留小规模 FFN 分段诊断：`--mode hexagon` 明确分配 CPU 外段/NPU FFN，`--mode mixed` 明确分配 Vulkan 外段/NPU FFN；外段 CPU 计算是预先指定的阶段，不是失败后的 fallback。可用 `--model PATH --layer N` 读取真实 FFN 权重。

## 验证边界

主机使用显式指定的上游 CPU kernel 插件验证同一 C ABI 和降图代码，与本引擎 CPU 参考比较完整模型 token、KV、Attention、卷积及 GDN 跨图状态，并验证多后端中转与设备复用。该测试不属于 NPU 硬件性能测试。

原生运行库的驱动 abort / DSP 设备丢失不能靠 C++ 异常捕获恢复，仍需重启进程；本次不将其描述为可恢复错误。`libcdsprpc.so` 若未被 OEM 向普通 App 开放，Manifest 本身也不能绕过这个限制。

SM8650 独立入口已验证 MoE 的全 RAM 缓存和 SSD 分页；全 RAM 工况使用小 MoE，16 GiB 手机上的 35B 属于 SSD 分页，不能混称为 35B 全驻留。普通 App 的权限、持续运行和具体模型仍须单独验收，不能用 ADB shell 成功替代。Linux IQ9 使用同一后端源码和独立入口，仍须在其系统验证固件、映射稳定性和实际性能。

来源：[Hexagon 算子与调度](https://github.com/ggml-org/llama.cpp/tree/b12549/ggml/src/ggml-hexagon)、[公开 C ABI](https://github.com/ggml-org/llama.cpp/tree/b12549/ggml/include)、[固定版本运行库](https://github.com/ggml-org/llama.cpp/releases/tag/b12549)、[Android 厂商原生库访问](https://developer.android.com/guide/topics/manifest/uses-native-library-element)。
