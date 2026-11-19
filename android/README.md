# Android APP

三大入口：本地对话、OpenAI 兼容 API、Benchmark。界面使用系统 WebView；JNI 直接调用 Rust 引擎，不启动命令行进程，不内置模型或浏览器。

- Android 9+ / ARM64，GPU 默认走 Vulkan；CPU 可选。
- 单文件 GGUF 通过系统文件选择器读取，保留 URI 授权；Rust 复制文件描述符并持有至会话结束，不复制模型内容。
- 分片模型需在文件选择器中多选全部分片，确认后复制到 APP 模型目录；引擎仍使用原有 GGUF 分片校验。
- 配置、会话、报告在 APP 私有目录；KV 和 kernel cache 在可清理缓存目录。卸载 APP 会删除这些私有内容。
- API 提供“仅本机／允许局域网”选项，默认只监听 127.0.0.1；开放局域网时必须设置密钥，并显示可复制的 Wi-Fi／以太网地址。运行时使用用户启动的前台服务和停止通知；VPN 需允许局域网访问。
- Benchmark 与桌面共用模型适配器、真实上下文生成、KV 准备和 token 分段采样。快速 6K/x1；标准 6K+30K/x1–2；完整 6K+30K+150K/x1–4，均一次。256-token Prefill 预热，512 Decode 预热后测 1024，三段 341/341/342。
- 手动模式按序添加 Prefill／Decode 测试，准备阶段和正式结果显示在本地表格；混合结果暂不上传，不改变已定报告协议。
- 结果表格可复制。原始 .m4b/.m4e 格式、128 KiB 限制及网站协议不变；上传需明确同意公开，失败保留原件，支持网站确认、GitHub 网页、分享文本及稍后提交。
- 模型下载支持暂停、继续、取消，完成后可另存到用户选择的位置；提供适合手机的 Qwen3.5-2B 及匹配视觉投影，其他模型和模块保留来源引导。
- API 可按需启用视觉、Embedding、ASR 和 TTS。视觉与 LLM 配套；Embedding、ASR／TTS 可独立启动。Embedding 使用所选计算设备，ASR／TTS 使用 CPU；空闲超时为 0 表示不自动卸载。图片目前通过标准 chat-completions API 输入，直接聊天页提供文本对话。

## 构建

先按 [Android 平台说明](../documentation/platforms/android.md) 编译原生库，然后运行 scripts/android_app.py，显式指定 SDK、JDK 17、NDK、原生库、输出、工作目录和本地签名文件。只需要 SDK platform 36、build-tools 36.0.0；不需要 Gradle 或 Android Studio。所有本地构建路径遵守根目录磁盘规则。

当前脚本生成本地测试签名 APK，CI 产物也明确为实验包；正式发行必须另行配置稳定签名和升级验证。CI 不会自动发布或替换正式下载。
