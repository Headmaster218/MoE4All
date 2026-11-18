---
kind: architecture
status: current
scope: auxiliary-engines
last_verified: 2026-09-28
verified_commit: ed62393068679573afe94a1472454efe7eae0f15
---

# 视觉与嵌入

## 共同资源边界

Vision 和 Embedding 有独立模型逻辑，但在 Vulkan 模式下可从运行中的 LLM backend 派生 client，并使用同一个 unified
VRAM pool。同一物理 GPU（包括相同 device UUID 的重复 ICD 索引）复用这个 pool。
显式 `placement.embedding = "vulkan:N"` 也可把 Embedding 放到另一 GPU：该后端拥有独立
device、allocator、执行锁和 lazy 生命周期，启动日志登记 UUID/PCI 执行域，不能借主卡的 arena。
输出为 host vectors，因此不复制 LLM KV 或权重。CPU 模式使用独立有限线程池，RAM 为共享的
进程资源；同 UMA 的物理 RAM 也不能作为两份容量相加。

这里的显式放置不是自动迁移或通用张量跨设备调度器。`ResourceTracker` 仍是 policy-free
资源记录，独立 CPU 路径的阶段峰值检查也不是覆盖所有模块的硬预算保证。

## 视觉

当前原生路径面向 Qwen3-VL-style CLIP projector 的受限子集：

- 解析 mmproj GGUF；
- 解码 data URI 或 base64 image；
- resize、patch 与位置预处理；
- 第一次实际编码图片时载入 projector weights，空闲超时内复用；
- 生成 embedding 并注入文本 runtime；
- image batch 完成后释放请求级计划与输入输出缓冲，权重按空闲超时回收。

`--vision-idle-timeout` / `serve.vision_idle_timeout_secs` 默认 300 秒，从请求完成后计时；
`0` 表示首次使用后保留权重直到服务结束。与 Embedding 一致，非零配置允许统一显存紧张时
提前回收空闲权重，但不能回收正在使用或设为 0 的权重。图片结果缓存命中也会刷新已加载权重的期限。
执行失败会同步并清理本轮驻留，后续请求可重新加载。后端 scratch 的空闲期限独立于权重，
因此回收临时工作区不表示模型被卸载。

视觉主矩阵以 GGUF 原格式从 mmap 视图上传，不在主机端完整展开成 FP32，也不保留整塔 RAM 副本。
位置表及归一化／bias 等小向量仍按需要转成 FP32；文件页可能留在可回收的系统缓存中。
无法直接映射目标显存时，单次上传 staging 限为 16 MiB，而非一个完整 tensor。

不支持的 projector/deepstack 或远程 HTTP image URL 应明确失败，避免静默降级和 SSRF 面。

### 图像位置与 Decode 回放

当前原生文本接入支持 `qwen35`（含 MoE 变体）和 `qwen4exp`，投影器限于
`qwen3vl_merger` 且没有 deepstack 注入；以下通用防护不代表新增其他模型的视觉支持。

Vulkan 的单 token 回放按算子语义检查位置，不按模型名称放行。图中仍含 `Rope2D` 或
`QkNormMrope` 时使用保留显式坐标的普通路径；只有上层已确认多轴坐标等价于单轴后，
才可生成普通 RoPE 算子。回放还要求所有 RoPE 共享一个单元素 I32 输入，所有 KV 写入
与注意力共享同一物理位置，注意力长度等于该位置加一。多行或独立会话的图不共用这套计数器。

图片之后物理 KV 行号与逻辑 RoPE 位置可以不同。生产者通过
`Graph::decode_kv_position_offset` 保留差值；首次录制时验证实际输入和差值是否与图中
物理位置一致，不一致就明确报错，避免先写坏 KV。后续 GPU 自增沿用两个计数器，
不增加每 token 的位置回读。新增视觉架构仍需正确构造自身坐标及验证投影器和图文拼接。

## 嵌入

原生 Embedding engine 与 llama.cpp compatibility worker 共享一个上层 contract。原生 Vulkan 模式可以：

- 第一次请求从 GGUF/SSD 加载权重；
- 在 idle timeout 内复用；
- 超时后释放权重并恢复 Expert filler；
- 通过 `/v1/embeddings` 返回 normalized vectors 和 token usage。

`--embedding-idle-timeout` 默认 300 秒，`0` 表示首次使用后保留到服务结束。同卡非零超时
配置允许显存压力提前回收空闲权重，正在使用或设为 0 的权重保持受保护。

独立 GPU/CPU 服务空闲后卸载整个后端（含重排缓存）；同卡 client 保留共享池，只回收自身
空闲权重和计划。Vision 默认使用主卡，也可通过 `placement.vision=VulkanN` 整体指定设备。
单槽 MTP 只有 Vision 或同卡原生 Embedding 的共享池依赖
才切换到 ParallelSeam；独立设备 Embedding 不增加这个依赖。

## 并发原则

- Active LLM、Vision 和 Embedding request 都通过统一 owner/lease 保护资源。
- 辅助模型不能回收正在执行的 LLM/MTP runtime range 或 frozen Expert slot。
未来 Agent 插件如何接入 Embedding 由[Agent 发行版提案](../../roadmap/agent-distribution.md)定义；本页只描述 0.9.0 引擎的共享显存行为。
