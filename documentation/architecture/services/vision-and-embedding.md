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
- 请求级载入 projector weights；
- 生成 embedding 并注入文本 runtime；
- image batch 完成后释放临时 VRAM。

不支持的 projector/deepstack 或远程 HTTP image URL 应明确失败，避免静默降级和 SSRF 面。

## 嵌入

原生 Embedding engine 与 llama.cpp compatibility worker 共享一个上层 contract。原生 Vulkan 模式可以：

- 第一次请求从 GGUF/SSD 加载权重；
- 在 idle timeout 内复用；
- 超时后释放权重并恢复 Expert filler；
- 通过 `/v1/embeddings` 返回 normalized vectors 和 token usage。

独立 GPU/CPU 服务空闲后卸载整个后端（含重排缓存）；同卡 client 保留共享池，只回收自身
空闲权重和计划。Vision 默认使用主卡，也可通过 `placement.vision=VulkanN` 整体指定设备。
单槽 MTP 只有 Vision 或同卡原生 Embedding 的共享池依赖
才切换到 ParallelSeam；独立设备 Embedding 不增加这个依赖。

## 并发原则

- Active LLM、Vision 和 Embedding request 都通过统一 owner/lease 保护资源。
- 辅助模型不能回收正在执行的 LLM/MTP runtime range 或 frozen Expert slot。
未来 Agent 插件如何接入 Embedding 由[Agent 发行版提案](../../roadmap/agent-distribution.md)定义；本页只描述 0.9.0 引擎的共享显存行为。
