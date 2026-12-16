use std::collections::BTreeMap;

use serde_json::{Value, json};

use crate::{canonical::*, config::AppState};

pub const ANTHROPIC_VERSION: &str = "2023-06-01";
/// Anthropic requires `max_tokens`; used when the canonical request has none.
pub const DEFAULT_MAX_TOKENS: u32 = 4096;

// ---------------------------------------------------------------------------
// HTTP transport
// ---------------------------------------------------------------------------

fn url(state: &AppState, path: &str) -> String {
    format!("{}{path}", state.config.anthropic_base_url)
}

pub async fn create_message(
    state: &AppState,
    body: Value,
) -> Result<reqwest::Response, reqwest::Error> {
    let mut request = state
        .http
        .post(url(state, "/messages"))
        .header("anthropic-version", ANTHROPIC_VERSION);
    if let Some(key) = &state.config.anthropic_api_key {
        request = request.header("x-api-key", key);
    }
    request.json(&body).send().await
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn str_field(obj: &Value, key: &str) -> Option<String> {
    obj.get(key).and_then(Value::as_str).map(str::to_string)
}

fn finish_from_anthropic(s: &str) -> FinishReason {
    match s {
        "end_turn" | "stop_sequence" => FinishReason::Stop,
        "max_tokens" | "model_context_window_exceeded" => FinishReason::Length,
        "tool_use" => FinishReason::ToolCalls,
        "refusal" => FinishReason::ContentFilter,
        other => FinishReason::Other {
            reason: other.to_string(),
        },
    }
}

fn usage_from_anthropic(v: &Value) -> Usage {
    Usage {
        prompt_tokens: v.get("input_tokens").and_then(Value::as_u64).unwrap_or(0) as u32,
        completion_tokens: v.get("output_tokens").and_then(Value::as_u64).unwrap_or(0) as u32,
        cached_tokens: v
            .get("cache_read_input_tokens")
            .and_then(Value::as_u64)
            .map(|n| n as u32),
        reasoning_tokens: None,
    }
}

fn parse_content(v: &Value) -> Vec<ContentBlock> {
    match v {
        Value::String(s) => vec![ContentBlock::Text { text: s.clone() }],
        Value::Array(blocks) => blocks
            .iter()
            .map(|block| match block.get("type").and_then(Value::as_str) {
                Some("text") => ContentBlock::Text {
                    text: block
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                },
                Some("thinking") => {
                    let signature = block
                        .get("signature")
                        .and_then(Value::as_str)
                        .filter(|s| !s.is_empty())
                        .map(str::to_string);
                    ContentBlock::Thinking {
                        text: block
                            .get("thinking")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string(),
                        signature,
                        raw: None,
                    }
                }
                Some("tool_use") => ContentBlock::ToolCall {
                    signature: None,
                    id: str_field(block, "id"),
                    name: block
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                    arguments: block.get("input").cloned().unwrap_or_else(|| json!({})),
                },
                Some("tool_result") => ContentBlock::ToolResult {
                    tool_call_id: str_field(block, "tool_use_id"),
                    name: None,
                    content: parse_content(block.get("content").unwrap_or(&Value::Null)),
                },
                Some("image") => {
                    let source = block.get("source").cloned().unwrap_or(Value::Null);
                    let image_source = match source.get("type").and_then(Value::as_str) {
                        Some("url") => ImageSource::Url {
                            url: source
                                .get("url")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                            detail: None,
                        },
                        _ => ImageSource::Base64 {
                            media_type: source
                                .get("media_type")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                            data: source
                                .get("data")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                        },
                    };
                    ContentBlock::Image {
                        source: image_source,
                    }
                }
                _ => ContentBlock::Other { raw: block.clone() },
            })
            .collect(),
        Value::Null => vec![],
        other => vec![ContentBlock::Other { raw: other.clone() }],
    }
}

// ---------------------------------------------------------------------------
// Request: canonical -> Anthropic Messages JSON
// ---------------------------------------------------------------------------

fn render_block(block: &ContentBlock, index: usize) -> Option<Value> {
    match block {
        ContentBlock::Text { text } => Some(json!({"type": "text", "text": text})),
        ContentBlock::Image { source } => {
            let value = match source {
                ImageSource::Url { url, .. } => {
                    json!({"type": "image", "source": {"type": "url", "url": url}})
                }
                ImageSource::Base64 { media_type, data } => json!({
                    "type": "image",
                    "source": {"type": "base64", "media_type": media_type, "data": data}
                }),
            };
            Some(value)
        }
        ContentBlock::Thinking {
            text,
            signature,
            raw,
        } => {
            // Anthropic rejects unsigned thinking blocks on the way back in;
            // a thinking block without a signature cannot be re-sent.
            let signature = signature.clone().filter(|s| !s.is_empty()).or_else(|| {
                raw.as_ref()
                    .and_then(|r| r.get("signature"))
                    .and_then(Value::as_str)
                    .map(str::to_string)
            });
            signature.map(
                |signature| json!({"type": "thinking", "thinking": text, "signature": signature}),
            )
        }
        ContentBlock::ToolCall {
            id,
            name,
            arguments,
            ..
        } => {
            let input = match arguments {
                Value::Object(_) => arguments.clone(),
                Value::Null => json!({}),
                other => json!({"value": other}),
            };
            Some(json!({
                "type": "tool_use",
                "id": id.clone().unwrap_or_else(|| format!("toolu_{index}")),
                "name": name,
                "input": input,
            }))
        }
        ContentBlock::ToolResult {
            tool_call_id,
            content,
            ..
        } => Some(json!({
            "type": "tool_result",
            "tool_use_id": tool_call_id.clone().unwrap_or_default(),
            "content": content
                .iter()
                .enumerate()
                .filter_map(|(i, b)| render_block(b, i))
                .collect::<Vec<_>>(),
        })),
        ContentBlock::Other { raw } => Some(raw.clone()),
    }
}

fn render_blocks(blocks: &[ContentBlock]) -> Vec<Value> {
    blocks
        .iter()
        .enumerate()
        .filter_map(|(i, b)| render_block(b, i))
        .collect()
}

pub fn render_request(req: &CanonicalRequest) -> Value {
    let mut obj = req.extra.clone();
    obj.insert("model".to_string(), json!(req.model));
    obj.insert(
        "max_tokens".to_string(),
        json!(req.max_tokens.unwrap_or(DEFAULT_MAX_TOKENS)),
    );
    if let Some(system) = &req.system {
        obj.insert("system".to_string(), json!(system));
    }

    let mut messages: Vec<Value> = Vec::new();
    for msg in &req.messages {
        match msg.role {
            Role::User => messages.push(json!({
                "role": "user",
                "content": render_blocks(&msg.content),
            })),
            Role::Assistant => messages.push(json!({
                "role": "assistant",
                "content": render_blocks(&msg.content),
            })),
            Role::Tool => messages.push(json!({
                "role": "user",
                "content": render_blocks(&msg.content),
            })),
        }
    }
    obj.insert("messages".to_string(), Value::Array(messages));

    let tools: Vec<Value> = req
        .tools
        .iter()
        .filter_map(|tool| match &tool.kind {
            ToolKind::Function => {
                let mut value = json!({
                    "name": tool.name.clone().unwrap_or_default(),
                    "input_schema": tool
                        .parameters
                        .clone()
                        .unwrap_or_else(|| json!({"type": "object"})),
                });
                if let Some(description) = &tool.description {
                    value["description"] = json!(description);
                }
                Some(value)
            }
            // Built-in tools have no Anthropic equivalent; dropped here.
            ToolKind::BuiltIn { .. } => None,
        })
        .collect();
    if !tools.is_empty() {
        obj.insert("tools".to_string(), Value::Array(tools));
    }

    if let Some(choice) = &req.tool_choice {
        let disable_parallel = req.parallel_tool_calls == Some(false);
        let mut value = match choice {
            ToolChoice::Auto => json!({"type": "auto"}),
            ToolChoice::None => json!({"type": "none"}),
            ToolChoice::Required => json!({"type": "any"}),
            ToolChoice::Specific { name } => json!({"type": "tool", "name": name}),
        };
        if disable_parallel && value.get("type").and_then(Value::as_str) != Some("none") {
            value["disable_parallel_tool_use"] = json!(true);
        }
        obj.insert("tool_choice".to_string(), value);
    }

    if let Some(temperature) = req.temperature {
        obj.insert("temperature".to_string(), json!(temperature));
    }
    if let Some(top_p) = req.top_p {
        obj.insert("top_p".to_string(), json!(top_p));
    }
    if !req.stop.is_empty() {
        obj.insert("stop_sequences".to_string(), json!(req.stop));
    }
    if let Some(budget) = req.reasoning.as_ref().and_then(|r| r.budget_tokens) {
        obj.insert(
            "thinking".to_string(),
            json!({"type": "enabled", "budget_tokens": budget}),
        );
    }
    obj.insert("stream".to_string(), json!(req.stream));

    Value::Object(obj)
}

// ---------------------------------------------------------------------------
// Response: Anthropic Messages JSON -> canonical
// ---------------------------------------------------------------------------

pub fn parse_response(body: &Value) -> CanonicalResponse {
    CanonicalResponse {
        id: str_field(body, "id"),
        model: str_field(body, "model"),
        content: parse_content(body.get("content").unwrap_or(&Value::Null)),
        finish_reason: body
            .get("stop_reason")
            .and_then(Value::as_str)
            .map(finish_from_anthropic),
        usage: body
            .get("usage")
            .filter(|u| !u.is_null())
            .map(usage_from_anthropic),
    }
}

// ---------------------------------------------------------------------------
// Streaming: Anthropic typed SSE -> canonical events
// ---------------------------------------------------------------------------

enum BlockState {
    Text {
        text: String,
    },
    Thinking {
        text: String,
        signature: Option<String>,
    },
    Tool {
        id: Option<String>,
        name: String,
        args: String,
    },
    Other(ContentBlock),
}

impl BlockState {
    fn materialize(self) -> ContentBlock {
        match self {
            BlockState::Text { text } => ContentBlock::Text { text },
            BlockState::Thinking { text, signature } => ContentBlock::Thinking {
                text,
                signature,
                raw: None,
            },
            BlockState::Tool { id, name, args } => ContentBlock::ToolCall {
                signature: None,
                id,
                name,
                arguments: if args.trim().is_empty() {
                    json!({})
                } else {
                    serde_json::from_str(&args).unwrap_or_else(|_| Value::String(args))
                },
            },
            BlockState::Other(block) => block,
        }
    }
}

#[derive(Default)]
pub struct AnthropicStreamParser {
    finish_emitted: bool,
    usage: Usage,
    blocks: BTreeMap<usize, BlockState>,
}

impl AnthropicStreamParser {
    pub fn new() -> Self {
        Self::default()
    }

    fn close_block(&mut self, index: usize, events: &mut Vec<CanonicalEvent>) {
        if let Some(state) = self.blocks.remove(&index) {
            events.push(CanonicalEvent::ContentBlockStop {
                index,
                block: Some(state.materialize()),
            });
        }
    }

    fn close_all(&mut self, events: &mut Vec<CanonicalEvent>) {
        let indices: Vec<usize> = self.blocks.keys().copied().collect();
        for index in indices {
            self.close_block(index, events);
        }
    }
}

impl StreamParser for AnthropicStreamParser {
    fn feed_line(&mut self, line: &str) -> Vec<CanonicalEvent> {
        let Some(payload) = line.strip_prefix("data:") else {
            return Vec::new();
        };
        let Ok(value) = serde_json::from_str::<Value>(payload.trim()) else {
            return Vec::new();
        };
        let mut events = Vec::new();

        match value.get("type").and_then(Value::as_str) {
            Some("message_start") => {
                let message = value.get("message").cloned().unwrap_or(Value::Null);
                if let Some(usage) = message.get("usage") {
                    self.usage.prompt_tokens = usage
                        .get("input_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as u32;
                    self.usage.completion_tokens = usage
                        .get("output_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(0) as u32;
                }
                events.push(CanonicalEvent::MessageStart {
                    id: str_field(&message, "id"),
                    model: str_field(&message, "model"),
                });
            }
            Some("content_block_start") => {
                let index = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let block = value.get("content_block").cloned().unwrap_or(Value::Null);
                match block.get("type").and_then(Value::as_str) {
                    Some("thinking") => {
                        let text = block
                            .get("thinking")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        let signature = block
                            .get("signature")
                            .and_then(Value::as_str)
                            .filter(|s| !s.is_empty())
                            .map(str::to_string);
                        self.blocks.insert(
                            index,
                            BlockState::Thinking {
                                text: text.clone(),
                                signature,
                            },
                        );
                        events.push(CanonicalEvent::ContentBlockStart {
                            index,
                            block: ContentBlock::Thinking {
                                text: String::new(),
                                signature: None,
                                raw: None,
                            },
                        });
                        if !text.is_empty() {
                            events.push(CanonicalEvent::ThinkingDelta { index, delta: text });
                        }
                    }
                    Some("text") => {
                        let text = block
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        self.blocks
                            .insert(index, BlockState::Text { text: text.clone() });
                        events.push(CanonicalEvent::ContentBlockStart {
                            index,
                            block: ContentBlock::Text {
                                text: String::new(),
                            },
                        });
                        if !text.is_empty() {
                            events.push(CanonicalEvent::TextDelta { index, delta: text });
                        }
                    }
                    Some("tool_use") => {
                        let input = block.get("input").cloned().unwrap_or_else(|| json!({}));
                        let args = if input.as_object().is_some_and(|o| o.is_empty()) {
                            String::new()
                        } else {
                            serde_json::to_string(&input).unwrap_or_default()
                        };
                        let id = str_field(&block, "id");
                        let name = block
                            .get("name")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        self.blocks.insert(
                            index,
                            BlockState::Tool {
                                id: id.clone(),
                                name: name.clone(),
                                args,
                            },
                        );
                        events.push(CanonicalEvent::ContentBlockStart {
                            index,
                            block: ContentBlock::ToolCall {
                                signature: None,
                                id,
                                name,
                                arguments: input,
                            },
                        });
                    }
                    _ => {
                        let initial = parse_content(&Value::Array(vec![block.clone()]))
                            .into_iter()
                            .next()
                            .unwrap_or(ContentBlock::Other { raw: block.clone() });
                        self.blocks
                            .insert(index, BlockState::Other(initial.clone()));
                        events.push(CanonicalEvent::ContentBlockStart {
                            index,
                            block: initial,
                        });
                    }
                }
            }
            Some("content_block_delta") => {
                let index = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                let delta = value.get("delta").cloned().unwrap_or(Value::Null);
                match delta.get("type").and_then(Value::as_str) {
                    Some("text_delta") => {
                        let text = delta
                            .get("text")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        if let Some(BlockState::Text { text: acc }) = self.blocks.get_mut(&index) {
                            acc.push_str(&text);
                        } else if !self.blocks.contains_key(&index) {
                            self.blocks
                                .insert(index, BlockState::Text { text: text.clone() });
                        }
                        events.push(CanonicalEvent::TextDelta { index, delta: text });
                    }
                    Some("thinking_delta") => {
                        let text = delta
                            .get("thinking")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        if let Some(BlockState::Thinking { text: acc, .. }) =
                            self.blocks.get_mut(&index)
                        {
                            acc.push_str(&text);
                        }
                        events.push(CanonicalEvent::ThinkingDelta { index, delta: text });
                    }
                    Some("input_json_delta") => {
                        let partial = delta
                            .get("partial_json")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        if let Some(BlockState::Tool { args, .. }) = self.blocks.get_mut(&index) {
                            args.push_str(&partial);
                        }
                        events.push(CanonicalEvent::ToolCallDelta {
                            index,
                            id: None,
                            name: None,
                            arguments_delta: partial,
                        });
                    }
                    Some("signature_delta") => {
                        if let Some(BlockState::Thinking { signature, .. }) =
                            self.blocks.get_mut(&index)
                        {
                            *signature = delta
                                .get("signature")
                                .and_then(Value::as_str)
                                .map(str::to_string);
                        }
                    }
                    _ => {}
                }
            }
            Some("content_block_stop") => {
                let index = value.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                self.close_block(index, &mut events);
            }
            Some("message_delta") => {
                if let Some(usage) = value.get("usage") {
                    self.usage.completion_tokens = usage
                        .get("output_tokens")
                        .and_then(Value::as_u64)
                        .unwrap_or(self.usage.completion_tokens as u64)
                        as u32;
                    events.push(CanonicalEvent::Usage {
                        usage: self.usage.clone(),
                    });
                }
                if let Some(reason) = value
                    .get("delta")
                    .and_then(|d| d.get("stop_reason"))
                    .and_then(Value::as_str)
                {
                    if !self.finish_emitted {
                        self.finish_emitted = true;
                        events.push(CanonicalEvent::Finish {
                            reason: finish_from_anthropic(reason),
                        });
                    }
                }
            }
            Some("message_stop") => {
                self.close_all(&mut events);
                if !self.finish_emitted {
                    self.finish_emitted = true;
                    events.push(CanonicalEvent::Finish {
                        reason: FinishReason::Stop,
                    });
                }
            }
            Some("error") => {
                let error = value.get("error").cloned().unwrap_or(Value::Null);
                let kind = match error.get("type").and_then(Value::as_str) {
                    Some("overloaded_error") => ErrorKind::Overloaded,
                    Some("rate_limit_error") => ErrorKind::RateLimit,
                    Some("invalid_request_error") => ErrorKind::InvalidRequest,
                    _ => ErrorKind::Api,
                };
                events.push(CanonicalEvent::Error {
                    message: error
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("anthropic error")
                        .to_string(),
                    kind,
                });
            }
            _ => {}
        }

        events
    }

    fn finish(&mut self) -> Vec<CanonicalEvent> {
        let mut events = Vec::new();
        self.close_all(&mut events);
        if !self.finish_emitted {
            self.finish_emitted = true;
            events.push(CanonicalEvent::Finish {
                reason: FinishReason::Stop,
            });
        }
        events
    }
}

// ---------------------------------------------------------------------------
// Request: Anthropic Messages JSON -> canonical (inbound)
// ---------------------------------------------------------------------------

fn system_text(v: &Value) -> String {
    match v {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter(|p| p.get("type").and_then(Value::as_str) == Some("text"))
            .filter_map(|p| p.get("text").and_then(Value::as_str))
            .collect::<Vec<_>>()
            .join(""),
        _ => String::new(),
    }
}

pub fn parse_request(body: Value) -> CanonicalRequest {
    let obj = body.as_object().cloned().unwrap_or_default();

    let messages = obj
        .get("messages")
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .filter_map(|raw| {
                    let msg = raw.as_object()?;
                    let content = parse_content(msg.get("content").unwrap_or(&Value::Null));
                    let role = if msg.get("role").and_then(Value::as_str) == Some("assistant") {
                        Role::Assistant
                    } else if !content.is_empty()
                        && content
                            .iter()
                            .all(|b| matches!(b, ContentBlock::ToolResult { .. }))
                    {
                        Role::Tool
                    } else {
                        Role::User
                    };
                    let mut extra = msg.clone();
                    extra.remove("role");
                    extra.remove("content");
                    Some(Message {
                        role,
                        content,
                        name: None,
                        extra,
                    })
                })
                .collect()
        })
        .unwrap_or_default();

    let tools = obj
        .get("tools")
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .map(|tool| {
                    if tool.get("name").is_some() {
                        ToolDef {
                            kind: ToolKind::Function,
                            name: str_field(tool, "name"),
                            description: str_field(tool, "description"),
                            parameters: tool.get("input_schema").cloned(),
                            strict: None,
                            config: None,
                        }
                    } else {
                        let kind_name = tool
                            .get("type")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        let mut config = tool.as_object().cloned().unwrap_or_default();
                        config.remove("type");
                        ToolDef {
                            kind: ToolKind::BuiltIn { name: kind_name },
                            name: None,
                            description: None,
                            parameters: None,
                            strict: None,
                            config: if config.is_empty() {
                                None
                            } else {
                                Some(Value::Object(config))
                            },
                        }
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let (tool_choice, parallel_tool_calls) =
        match obj.get("tool_choice") {
            Some(choice) => {
                let parsed =
                    match choice.get("type").and_then(Value::as_str) {
                        Some("none") => Some(ToolChoice::None),
                        Some("any") => Some(ToolChoice::Required),
                        Some("tool") => choice.get("name").and_then(Value::as_str).map(|n| {
                            ToolChoice::Specific {
                                name: n.to_string(),
                            }
                        }),
                        _ => Some(ToolChoice::Auto),
                    };
                let parallel = choice
                    .get("disable_parallel_tool_use")
                    .and_then(Value::as_bool)
                    .map(|disabled| !disabled);
                (parsed, parallel)
            }
            None => (None, None),
        };

    let reasoning = match obj.get("thinking") {
        Some(thinking) if thinking.get("type").and_then(Value::as_str) == Some("enabled") => {
            Some(ReasoningConfig {
                effort: None,
                budget_tokens: thinking
                    .get("budget_tokens")
                    .and_then(Value::as_u64)
                    .map(|n| n as u32),
                summary: None,
            })
        }
        _ => None,
    };

    let stop = obj
        .get("stop_sequences")
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .filter_map(Value::as_str)
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let mut extra = obj.clone();
    for key in [
        "model",
        "system",
        "messages",
        "tools",
        "tool_choice",
        "max_tokens",
        "temperature",
        "top_p",
        "stop_sequences",
        "stream",
        "thinking",
    ] {
        extra.remove(key);
    }

    CanonicalRequest {
        model: obj
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        system: obj
            .get("system")
            .map(|s| system_text(s))
            .filter(|s| !s.is_empty()),
        messages,
        tools,
        tool_choice,
        parallel_tool_calls,
        temperature: obj.get("temperature").and_then(Value::as_f64),
        top_p: obj.get("top_p").and_then(Value::as_f64),
        top_k: None,
        max_tokens: obj
            .get("max_tokens")
            .and_then(Value::as_u64)
            .map(|n| n as u32),
        stop,
        stream: obj.get("stream").and_then(Value::as_bool).unwrap_or(false),
        reasoning,
        text_format: None,
        extra,
    }
}

// ---------------------------------------------------------------------------
// Response: canonical -> Anthropic Messages JSON
// ---------------------------------------------------------------------------

fn finish_to_anthropic(reason: &FinishReason) -> String {
    match reason {
        FinishReason::Stop => "end_turn".to_string(),
        FinishReason::Length => "max_tokens".to_string(),
        FinishReason::ToolCalls => "tool_use".to_string(),
        FinishReason::ContentFilter => "refusal".to_string(),
        FinishReason::Other { reason } => reason.clone(),
    }
}

pub fn render_response(resp: &CanonicalResponse, fallback_model: &str) -> Value {
    let usage = match &resp.usage {
        Some(usage) => {
            let mut value = json!({
                "input_tokens": usage.prompt_tokens,
                "output_tokens": usage.completion_tokens,
            });
            if let Some(cached) = usage.cached_tokens {
                value["cache_read_input_tokens"] = json!(cached);
            }
            value
        }
        None => json!({"input_tokens": 0, "output_tokens": 0}),
    };
    json!({
        "id": resp.id.clone().unwrap_or_else(|| "msg_gateway".to_string()),
        "type": "message",
        "role": "assistant",
        "model": resp.model.clone().unwrap_or_else(|| fallback_model.to_string()),
        "content": render_blocks(&resp.content),
        "stop_reason": resp
            .finish_reason
            .as_ref()
            .map(finish_to_anthropic)
            .unwrap_or_else(|| "end_turn".to_string()),
        "stop_sequence": null,
        "usage": usage,
    })
}

// ---------------------------------------------------------------------------
// Streaming: canonical events -> Anthropic typed SSE
// ---------------------------------------------------------------------------

#[derive(Clone, Copy, PartialEq)]
enum OpenKind {
    Text,
    Thinking,
    Tool { args_emitted: bool },
    Other,
}

pub struct AnthropicStreamRenderer {
    id: String,
    model: String,
    message_started: bool,
    recorded_reason: Option<FinishReason>,
    pending_usage: Option<Usage>,
    errored: bool,
    open_blocks: BTreeMap<usize, OpenKind>,
    signature_sent: std::collections::BTreeSet<usize>,
}

impl AnthropicStreamRenderer {
    pub fn new(model: &str) -> Self {
        Self {
            id: "msg_gateway".to_string(),
            model: model.to_string(),
            message_started: false,
            recorded_reason: None,
            pending_usage: None,
            errored: false,
            open_blocks: BTreeMap::new(),
            signature_sent: std::collections::BTreeSet::new(),
        }
    }

    fn event(name: &str, data: Value) -> String {
        format!("event: {name}\ndata: {data}\n\n")
    }

    fn ensure_started(&mut self, out: &mut Vec<String>) {
        if !self.message_started {
            self.message_started = true;
            let input_tokens = self
                .pending_usage
                .as_ref()
                .map(|u| u.prompt_tokens)
                .unwrap_or(0);
            out.push(Self::event(
                "message_start",
                json!({
                    "type": "message_start",
                    "message": {
                        "id": self.id,
                        "type": "message",
                        "role": "assistant",
                        "model": self.model,
                        "content": [],
                        "stop_reason": null,
                        "stop_sequence": null,
                        "usage": {"input_tokens": input_tokens, "output_tokens": 0},
                    }
                }),
            ));
        }
    }

    fn ensure_text(&mut self, index: usize, out: &mut Vec<String>) {
        if !self.open_blocks.contains_key(&index) {
            self.open_blocks.insert(index, OpenKind::Text);
            out.push(Self::event(
                "content_block_start",
                json!({"type": "content_block_start", "index": index, "content_block": {"type": "text", "text": ""}}),
            ));
        }
    }

    fn ensure_thinking(&mut self, index: usize, out: &mut Vec<String>) {
        if !self.open_blocks.contains_key(&index) {
            self.open_blocks.insert(index, OpenKind::Thinking);
            out.push(Self::event(
                "content_block_start",
                json!({"type": "content_block_start", "index": index, "content_block": {"type": "thinking", "thinking": "", "signature": ""}}),
            ));
        }
    }

    fn ensure_tool(&mut self, index: usize, id: Option<&str>, name: &str, out: &mut Vec<String>) {
        if !self.open_blocks.contains_key(&index) {
            self.open_blocks.insert(
                index,
                OpenKind::Tool {
                    args_emitted: false,
                },
            );
            out.push(Self::event(
                "content_block_start",
                json!({
                    "type": "content_block_start",
                    "index": index,
                    "content_block": {
                        "type": "tool_use",
                        "id": id.map(str::to_string).unwrap_or_else(|| format!("toolu_{index}")),
                        "name": name,
                        "input": {},
                    }
                }),
            ));
        }
    }

    pub fn feed(&mut self, event: &CanonicalEvent) -> Vec<String> {
        let mut out = Vec::new();
        match event {
            CanonicalEvent::MessageStart { id, model } => {
                if let Some(id) = id {
                    self.id = id.clone();
                }
                if let Some(model) = model {
                    self.model = model.clone();
                }
                self.ensure_started(&mut out);
            }
            CanonicalEvent::ContentBlockStart { index, block } => {
                self.ensure_started(&mut out);
                match block {
                    ContentBlock::Text { text } => {
                        self.ensure_text(*index, &mut out);
                        if !text.is_empty() {
                            out.push(Self::event(
                                "content_block_delta",
                                json!({"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": text}}),
                            ));
                        }
                    }
                    ContentBlock::Thinking {
                        text, signature, ..
                    } => {
                        self.ensure_thinking(*index, &mut out);
                        if !text.is_empty() {
                            out.push(Self::event(
                                "content_block_delta",
                                json!({"type": "content_block_delta", "index": index, "delta": {"type": "thinking_delta", "thinking": text}}),
                            ));
                        }
                        if let Some(signature) = signature.as_ref().filter(|s| !s.is_empty()) {
                            if self.signature_sent.insert(*index) {
                                out.push(Self::event(
                                    "content_block_delta",
                                    json!({"type": "content_block_delta", "index": index, "delta": {"type": "signature_delta", "signature": signature}}),
                                ));
                            }
                        }
                    }
                    ContentBlock::ToolCall {
                        id,
                        name,
                        arguments,
                        ..
                    } => {
                        self.ensure_tool(*index, id.as_deref(), name, &mut out);
                        let args_nonempty = match arguments {
                            Value::Object(map) => !map.is_empty(),
                            Value::Null => false,
                            _ => true,
                        };
                        if args_nonempty {
                            let partial = serde_json::to_string(arguments).unwrap_or_default();
                            out.push(Self::event(
                                "content_block_delta",
                                json!({"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": partial}}),
                            ));
                            if let Some(OpenKind::Tool { args_emitted }) =
                                self.open_blocks.get_mut(index)
                            {
                                *args_emitted = true;
                            }
                        }
                    }
                    ContentBlock::Other { raw } => {
                        if !self.open_blocks.contains_key(index) {
                            self.open_blocks.insert(*index, OpenKind::Other);
                            out.push(Self::event(
                                "content_block_start",
                                json!({"type": "content_block_start", "index": index, "content_block": raw}),
                            ));
                        }
                    }
                    ContentBlock::Image { .. } | ContentBlock::ToolResult { .. } => {
                        self.ensure_text(*index, &mut out);
                    }
                }
            }
            CanonicalEvent::TextDelta { index, delta } => {
                self.ensure_started(&mut out);
                self.ensure_text(*index, &mut out);
                out.push(Self::event(
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": index, "delta": {"type": "text_delta", "text": delta}}),
                ));
            }
            CanonicalEvent::ThinkingDelta { index, delta } => {
                self.ensure_started(&mut out);
                self.ensure_thinking(*index, &mut out);
                out.push(Self::event(
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": index, "delta": {"type": "thinking_delta", "thinking": delta}}),
                ));
            }
            CanonicalEvent::ToolCallDelta {
                index,
                id,
                name,
                arguments_delta,
            } => {
                self.ensure_started(&mut out);
                self.ensure_tool(
                    *index,
                    id.as_deref(),
                    name.as_deref().unwrap_or_default(),
                    &mut out,
                );
                if let Some(OpenKind::Tool { args_emitted }) = self.open_blocks.get_mut(index) {
                    *args_emitted = true;
                }
                out.push(Self::event(
                    "content_block_delta",
                    json!({"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": arguments_delta}}),
                ));
            }
            CanonicalEvent::ContentBlockStop { index, block } => {
                if let Some(kind) = self.open_blocks.remove(index) {
                    if kind == OpenKind::Thinking {
                        if let Some(ContentBlock::Thinking {
                            signature: Some(signature),
                            ..
                        }) = block
                        {
                            if !signature.is_empty() && self.signature_sent.insert(*index) {
                                out.push(Self::event(
                                    "content_block_delta",
                                    json!({"type": "content_block_delta", "index": index, "delta": {"type": "signature_delta", "signature": signature}}),
                                ));
                            }
                        }
                    }
                    if let OpenKind::Tool { args_emitted } = kind {
                        if !args_emitted {
                            if let Some(ContentBlock::ToolCall { arguments, .. }) = block {
                                let nonempty = match arguments {
                                    Value::Object(map) => !map.is_empty(),
                                    Value::Null => false,
                                    _ => true,
                                };
                                if nonempty {
                                    let partial =
                                        serde_json::to_string(arguments).unwrap_or_default();
                                    out.push(Self::event(
                                        "content_block_delta",
                                        json!({"type": "content_block_delta", "index": index, "delta": {"type": "input_json_delta", "partial_json": partial}}),
                                    ));
                                }
                            }
                        }
                    }
                    out.push(Self::event(
                        "content_block_stop",
                        json!({"type": "content_block_stop", "index": index}),
                    ));
                }
            }
            CanonicalEvent::Usage { usage } => {
                self.pending_usage = Some(usage.clone());
            }
            CanonicalEvent::Finish { reason } => {
                // Deferred: message_delta/message_stop are emitted by
                // finish() so a late Usage event (OpenAI sends usage after
                // finish) still lands in message_delta.
                self.recorded_reason = Some(reason.clone());
            }
            CanonicalEvent::Error { message, kind } => {
                self.errored = true;
                let kind_str = match kind {
                    ErrorKind::Api => "api_error",
                    ErrorKind::RateLimit => "rate_limit_error",
                    ErrorKind::Overloaded => "overloaded_error",
                    ErrorKind::InvalidRequest => "invalid_request_error",
                    ErrorKind::Other { kind } => kind.as_str(),
                };
                out.push(Self::event(
                    "error",
                    json!({"type": "error", "error": {"type": kind_str, "message": message}}),
                ));
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<String> {
        if self.errored {
            return Vec::new();
        }
        let mut out = Vec::new();
        self.ensure_started(&mut out);
        let open: Vec<usize> = self.open_blocks.keys().copied().collect();
        for index in open {
            self.open_blocks.remove(&index);
            out.push(Self::event(
                "content_block_stop",
                json!({"type": "content_block_stop", "index": index}),
            ));
        }
        let stop_reason = self
            .recorded_reason
            .as_ref()
            .map(finish_to_anthropic)
            .unwrap_or_else(|| "end_turn".to_string());
        let output_tokens = self
            .pending_usage
            .as_ref()
            .map(|u| u.completion_tokens)
            .unwrap_or(0);
        out.push(Self::event(
            "message_delta",
            json!({
                "type": "message_delta",
                "delta": {"stop_reason": stop_reason, "stop_sequence": null},
                "usage": {"output_tokens": output_tokens},
            }),
        ));
        out.push(Self::event("message_stop", json!({"type": "message_stop"})));
        out
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Map;

    use super::*;

    fn sample_request(max_tokens: Option<u32>) -> CanonicalRequest {
        CanonicalRequest {
            model: "claude-sonnet-4-5".to_string(),
            system: Some("You are helpful.".to_string()),
            messages: vec![
                Message {
                    role: Role::Assistant,
                    content: vec![
                        ContentBlock::Thinking {
                            text: "Let me think.".to_string(),
                            signature: Some("sig_abc123".to_string()),
                            raw: None,
                        },
                        ContentBlock::ToolCall {
                            signature: None,
                            id: Some("toolu_1".to_string()),
                            name: "get_weather".to_string(),
                            arguments: json!({"city": "SF"}),
                        },
                    ],
                    name: None,
                    extra: Map::new(),
                },
                Message {
                    role: Role::Tool,
                    content: vec![ContentBlock::ToolResult {
                        tool_call_id: Some("toolu_1".to_string()),
                        name: None,
                        content: vec![ContentBlock::Text {
                            text: "Sunny".to_string(),
                        }],
                    }],
                    name: None,
                    extra: Map::new(),
                },
            ],
            tools: vec![ToolDef {
                kind: ToolKind::Function,
                name: Some("get_weather".to_string()),
                description: None,
                parameters: Some(json!({"type": "object"})),
                strict: None,
                config: None,
            }],
            tool_choice: Some(ToolChoice::Required),
            parallel_tool_calls: Some(false),
            temperature: None,
            top_p: None,
            top_k: None,
            max_tokens,
            stop: vec![],
            stream: false,
            reasoning: None,
            text_format: None,
            extra: Map::new(),
        }
    }

    #[test]
    fn render_request_injects_default_max_tokens_and_keeps_signature() {
        let rendered = render_request(&sample_request(None));
        assert_eq!(rendered["max_tokens"], DEFAULT_MAX_TOKENS);
        assert_eq!(rendered["system"], "You are helpful.");
        assert_eq!(
            rendered["messages"][0]["content"][0]["signature"],
            "sig_abc123"
        );
        assert_eq!(rendered["messages"][0]["content"][1]["type"], "tool_use");
        assert_eq!(rendered["messages"][1]["role"], "user");
        assert_eq!(rendered["messages"][1]["content"][0]["type"], "tool_result");
        assert_eq!(
            rendered["messages"][1]["content"][0]["tool_use_id"],
            "toolu_1"
        );
        assert_eq!(rendered["tool_choice"]["type"], "any");
        assert_eq!(rendered["tool_choice"]["disable_parallel_tool_use"], true);
    }

    #[test]
    fn stream_parser_maps_typed_events_and_thinking_signature() {
        let fixture = include_str!("../../tests/fixtures/anthropic_stream.sse");
        let mut parser = AnthropicStreamParser::new();
        let mut events = Vec::new();
        for line in fixture.lines() {
            events.extend(parser.feed_line(line));
        }
        events.extend(parser.finish());
        assert!(matches!(
            events.first(),
            Some(CanonicalEvent::MessageStart { .. })
        ));
        assert!(
            events
                .iter()
                .any(|e| matches!(e, CanonicalEvent::ThinkingDelta { .. }))
        );
        let thinking_stop = events.iter().find_map(|e| match e {
            CanonicalEvent::ContentBlockStop {
                index: 0,
                block: Some(ContentBlock::Thinking { signature, .. }),
            } => signature.clone(),
            _ => None,
        });
        assert_eq!(thinking_stop.as_deref(), Some("sig_abc123"));
        let usage = events.iter().find_map(|e| match e {
            CanonicalEvent::Usage { usage } => Some(usage.clone()),
            _ => None,
        });
        assert_eq!(usage.expect("usage").completion_tokens, 42);
        assert_eq!(usage_prompt(&events), 25);
        assert!(events.iter().any(|e| matches!(
            e,
            CanonicalEvent::Finish {
                reason: FinishReason::Stop
            }
        )));
    }

    #[test]
    fn parse_request_maps_tool_result_and_thinking_budget() {
        let req = parse_request(json!({
            "model": "claude-sonnet-4-5",
            "max_tokens": 1024,
            "system": "Be helpful.",
            "messages": [
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": [{"type": "text", "text": "Sunny"}]}]}
            ],
            "thinking": {"type": "enabled", "budget_tokens": 2048},
            "stream": true
        }));
        assert_eq!(req.system.as_deref(), Some("Be helpful."));
        assert_eq!(req.max_tokens, Some(1024));
        assert!(req.stream);
        assert_eq!(req.messages[0].role, Role::Tool);
        assert_eq!(req.reasoning.expect("reasoning").budget_tokens, Some(2048));
    }

    #[test]
    fn render_response_maps_stop_reason_and_usage() {
        let resp = CanonicalResponse {
            id: Some("msg_9".to_string()),
            model: Some("gpt-4o-mini".to_string()),
            content: vec![ContentBlock::Text {
                text: "Hello".to_string(),
            }],
            finish_reason: Some(FinishReason::ToolCalls),
            usage: Some(Usage {
                prompt_tokens: 25,
                completion_tokens: 10,
                cached_tokens: None,
                reasoning_tokens: None,
            }),
        };
        let rendered = render_response(&resp, "fallback");
        assert_eq!(rendered["stop_reason"], "tool_use");
        assert_eq!(rendered["content"][0]["text"], "Hello");
        assert_eq!(rendered["usage"]["input_tokens"], 25);
        assert_eq!(rendered["usage"]["output_tokens"], 10);
    }

    #[test]
    fn stream_renderer_emits_typed_events_in_order() {
        let mut renderer = AnthropicStreamRenderer::new("gpt-4o-mini");
        let events = vec![
            CanonicalEvent::MessageStart {
                id: Some("chatcmpl-1".to_string()),
                model: Some("gpt-4o-mini".to_string()),
            },
            CanonicalEvent::ContentBlockStart {
                index: 0,
                block: ContentBlock::Thinking {
                    text: String::new(),
                    signature: None,
                    raw: None,
                },
            },
            CanonicalEvent::ThinkingDelta {
                index: 0,
                delta: "Let me".to_string(),
            },
            CanonicalEvent::ContentBlockStop {
                index: 0,
                block: Some(ContentBlock::Thinking {
                    text: "Let me".to_string(),
                    signature: Some("sig_abc".to_string()),
                    raw: None,
                }),
            },
            CanonicalEvent::ContentBlockStart {
                index: 1,
                block: ContentBlock::ToolCall {
                    id: Some("call_1".to_string()),
                    name: "get_weather".to_string(),
                    arguments: Value::Null,
                    signature: None,
                },
            },
            CanonicalEvent::ToolCallDelta {
                index: 1,
                id: None,
                name: None,
                arguments_delta: "{\"city\":\"SF\"}".to_string(),
            },
            CanonicalEvent::ContentBlockStop {
                index: 1,
                block: None,
            },
            CanonicalEvent::Finish {
                reason: FinishReason::ToolCalls,
            },
            CanonicalEvent::Usage {
                usage: Usage {
                    prompt_tokens: 25,
                    completion_tokens: 10,
                    cached_tokens: None,
                    reasoning_tokens: None,
                },
            },
        ];
        let mut out = String::new();
        for event in &events {
            for line in renderer.feed(event) {
                out.push_str(&line);
            }
        }
        for line in renderer.finish() {
            out.push_str(&line);
        }
        assert!(out.starts_with("event: message_start"), "{out}");
        let sig_pos = out.find("signature_delta").expect("signature delta");
        let stop_pos = out[sig_pos..].find("content_block_stop").expect("stop") + sig_pos;
        assert!(sig_pos < stop_pos, "signature before stop");
        assert!(out.contains("input_json_delta"), "{out}");
        assert!(out.contains("\"stop_reason\":\"tool_use\""), "{out}");
        assert!(
            out.contains("\"output_tokens\":10"),
            "usage after finish lands in message_delta: {out}"
        );
        assert!(
            out.trim_end().ends_with("\"type\":\"message_stop\"}"),
            "{out}"
        );
    }

    fn usage_prompt(events: &[CanonicalEvent]) -> u32 {
        events
            .iter()
            .find_map(|e| match e {
                CanonicalEvent::Usage { usage } => Some(usage.prompt_tokens),
                _ => None,
            })
            .unwrap_or(0)
    }
}
