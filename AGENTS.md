# Dialect

Rust AI 网关，产品名 Dialect，目标兼容 OpenAI、Anthropic、Gemini 协议。目前四种入站方言（OpenAI Chat、OpenAI Responses、Anthropic Messages、Gemini generateContent）均可经 canonical IR 路由到三家上游（含流式事件互译）；鉴权、计费、配置管理未实现。

## 原则

- 互译走 canonical IR：每家协议一个 adapter（入站解析与出站渲染互为镜像），不做两两翻译。
- 流式是主路径：逐 chunk 转发，下游断开即取消上游；重试与 fallback 只发生在首个 content 输出之前。
- 错误按入站协议的信封渲染，内部用中立的 error 类型。
- 上游交互用 reqwest 流式读取 + 手写结构体，不引入单协议 SDK crate（async-openai 等），其类型会锁死翻译层。
- 密钥只走环境变量，不入仓、不落明文数据库。
- 模块不用 `mod.rs`：父模块用同名 `.rs` 文件，子模块放同名目录（如 `api.rs` + `api/*.rs`）。

## 方向与协议坑

- 模型名最终由配置别名映射到 provider；虚拟 key 用 SHA-256 哈希查表（高熵随机串）。
- Anthropic 的 `thinking` block 带 `signature`、Gemini 带 `thoughtSignature`，多轮时原样保留回传。
- 流式 usage 三家给法不同：OpenAI 需注入 `stream_options.include_usage=true`；Anthropic 分 `message_start` / `message_delta` 两处；Gemini 在末块 `usageMetadata`。
- Anthropic 要求 `max_tokens` 必填，翻译时补默认值；Gemini 的 system 是独立的 `systemInstruction` 字段。

## 验证

改动后 `cargo test` 全绿，并实际发一次请求确认响应符合协议；流式必须验证首 chunk 增量到达，不得用整包响应冒充通过。
