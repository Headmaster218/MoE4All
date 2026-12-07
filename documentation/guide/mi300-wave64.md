# MI300 wave64 联调

此分支基于重构前的 `fe88601c2`，包含 DeepSeek V4.1 Flash 和 Qwen4-35B-A3B 的模型适配。两种模型共用旧引擎的 MoE 执行和 Vulkan 后端。默认由驱动能力选择 subgroup，原生 wave64 可执行与宽度无关的归约。只提供 16/32 变体的 Decode 算子回退到 workgroup 版本。MI300 整模正确性与性能待实机验收。

## 设备准入

```sh
rocminfo
vulkaninfo --summary
vulkaninfo | grep -E 'deviceName|driverName|subgroupSize|minSubgroupSize|maxSubgroupSize'
```

先核对 Vulkan 输出里出现的是 MI300 本身。标准 Mesa RADV 的设备准入会排除无图形单元的 GFX9 CDNA。[Mesa 源码](https://chromium.googlesource.com/external/gitlab.freedesktop.org/mesa/mesa/+/175f7b45648f37af6e71367896061aadd1180e44/src/amd/vulkan/radv_physical_device.c#2515)

如果只有 `rocminfo` 能看到设备，记录设备型号、是否为虚拟机或 VF、内核及 Vulkan ICD 版本。此时设备准入取决于驱动或另一个计算后端，在 GLSL 里调整 wave 宽度无法解决。

仓库的 [历史 infr-rocm](https://github.com/Headmaster218/MoE4All/tree/0d7139b6c/crates/infr-rocm) 可作为 HIP 启动、内存管理和算子移植的参考。该版本的优化验证以 RDNA3 为主，两种本分支模型均在它之后接入。

## 可枚举设备上的验证顺序

按[从源码构建](../development/building-from-source.md)准备 Rust 与 glslc。以下使用单卡，按 `infr devices` 的结果替换设备序号。

```sh
cargo build --release --locked -p infr-cli
target/release/infr devices

INFR_HETERO_TEST_DEVICE=0 timeout 300s cargo test --release --locked -p infr-vulkan \
  --test heterogeneous_portable_gpu -- --ignored --nocapture --test-threads=1

qwen=/path/to/Qwen4-35B-A3B-UD-Q6_K_XL-00001-of-00002.gguf
deepseek=/path/to/DeepSeek-V4.1-Flash-1017-GSQ-RCO-IQ2_XXS-00001-of-00006.gguf
dev=Vulkan0

INFR_MTP=0 target/release/infr run "$qwen" 'What is 2 + 3? Answer briefly.' \
  --dev "$dev" --ctx 2048 --temp 0 --max-new 32 --no-think

cargo run --release --locked -p infr-llama --example deepseek41_generate -- "$deepseek" "$dev"
```

每个模型的 GGUF 分片都与各自的首片放在一起。DeepSeek 同目录还需要 Engram sidecar。先记录生成结果和启动日志中的 `native_subgroup`、`reduction_path`、`decode_subgroup`。默认准入有问题时，可用 `INFR_SUBGROUP_PORTABLE=1` 单独复测共享内存路径。日常基准使用自动选择。

首轮 kernel 对比固定模型、GGUF 量化、上下文、设备及显存/宿主驻留策略。分别采 Prefill、Decode 的基线和 kernel trace。优先查看两个模型共用的 MoE Gate/Up、Down 与路由归并，再根据 trace 看 Qwen4 的 QSA 和 DeepSeek 的压缩 KV、稀疏注意力。两种量化分别验收数值，收益以各模型的实机结果为准。
