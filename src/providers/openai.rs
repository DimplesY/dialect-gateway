use std::collections::HashMap;

use serde_json::{Map, Value, json};

use crate::{canonical::*, config::AppState};

// ---------------------------------------------------------------------------
// HTTP transport
// ---------------------------------------------------------------------------

fn url(state: &AppState, path: &str) -> String {
    format!("{}{path}", state.config.openai_base_url)
}

fn authorize(state: &AppState, request: reqwest::RequestBuilder) -> reqwest::RequestBuilder {
    match &state.config.openai_api_key {
        Some(key) => request.bearer_auth(key),
        None => request,
    }
}

pub async fn list_models(state: &AppState) -> Result<reqwest::Response, reqwest::Error> {
    let request = authorize(state, state.http.get(url(state, "/models")));
    request.send().await
}

pub async fn create_chat_completion(
    state: &AppState,
    body: Value,
) -> Result<reqwest::Response, reqwest::Error> {
    let request = authorize(state, state.http.post(url(state, "/chat/completions")));
    request.json(&body).send().await
}

// ---------------------------------------------------------------------------
// Small helpers
// ---------------------------------------------------------------------------

fn str_field(obj: &Value, key: &str) -> Option<String> {
    obj.get(key).and_then(Value::as_str).map(str::to_string)
}

fn parse_arguments(raw: &str) -> Value {
    serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
}

fn materialize_arguments(accumulated: &str) -> Value {
    if accumulated.trim().is_empty() {
        json!({})
    } else {
        parse_arguments(accumulated)
    }
}

fn arguments_to_string(value: &Value) -> String {
    match value {
        Value::Null => "{}".to_string(),
        other => serde_json::to_string(other).unwrap_or_else(|_| "{}".to_string()),
    }
}

fn effort_from_str(s: &str) -> Option<ReasoningEffort> {
    match s {
        "minimal" => Some(ReasoningEffort::Minimal),
        "low" => Some(ReasoningEffort::Low),
        "medium" => Some(ReasoningEffort::Medium),
        "high" => Some(ReasoningEffort::High),
        "xhigh" => Some(ReasoningEffort::XHigh),
        _ => None,
    }
}

fn effort_to_str(effort: &ReasoningEffort) -> &'static str {
    match effort {
        ReasoningEffort::Minimal => "minimal",
        ReasoningEffort::Low => "low",
        ReasoningEffort::Medium => "medium",
        ReasoningEffort::High => "high",
        ReasoningEffort::XHigh => "xhigh",
    }
}

fn finish_from_chat(s: &str) -> FinishReason {
    match s {
        "stop" => FinishReason::Stop,
        "length" => FinishReason::Length,
        "tool_calls" | "function_call" => FinishReason::ToolCalls,
        "content_filter" => FinishReason::ContentFilter,
        other => FinishReason::Other {
            reason: other.to_string(),
        },
    }
}

fn finish_to_chat(reason: &FinishReason) -> String {
    match reason {
        FinishReason::Stop => "stop".to_string(),
        FinishReason::Length => "length".to_string(),
        FinishReason::ToolCalls => "tool_calls".to_string(),
        FinishReason::ContentFilter => "content_filter".to_string(),
        FinishReason::Other { reason } => reason.clone(),
    }
}

fn usage_from_chat(v: &Value) -> Usage {
    let cached = v
        .get("prompt_tokens_details")
        .and_then(|d| d.get("cached_tokens"))
        .and_then(Value::as_u64);
    let reasoning = v
        .get("completion_tokens_details")
        .and_then(|d| d.get("reasoning_tokens"))
        .and_then(Value::as_u64);
    Usage {
        prompt_tokens: v.get("prompt_tokens").and_then(Value::as_u64).unwrap_or(0) as u32,
        completion_tokens: v
            .get("completion_tokens")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
        cached_tokens: cached.map(|n| n as u32),
        reasoning_tokens: reasoning.map(|n| n as u32),
    }
}

fn usage_to_chat(usage: &Usage) -> Value {
    let mut obj = json!({
        "prompt_tokens": usage.prompt_tokens,
        "completion_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens(),
    });
    if let Some(cached) = usage.cached_tokens {
        obj["prompt_tokens_details"] = json!({"cached_tokens": cached});
    }
    if let Some(reasoning) = usage.reasoning_tokens {
        obj["completion_tokens_details"] = json!({"reasoning_tokens": reasoning});
    }
    obj
}

// ---------------------------------------------------------------------------
// Request: OpenAI-chat JSON -> canonical
// ---------------------------------------------------------------------------

const KNOWN_REQUEST_KEYS: &[&str] = &[
    "model",
    "messages",
    "tools",
    "tool_choice",
    "parallel_tool_calls",
    "temperature",
    "top_p",
    "top_k",
    "max_tokens",
    "max_completion_tokens",
    "stop",
    "stream",
    "stream_options",
    "reasoning_effort",
    "response_format",
];

fn content_text(v: &Value) -> String {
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

fn parts_to_blocks(v: &Value) -> Vec<ContentBlock> {
    match v {
        Value::String(s) => vec![ContentBlock::Text { text: s.clone() }],
        Value::Array(parts) => parts
            .iter()
            .map(|part| match part.get("type").and_then(Value::as_str) {
                Some("text") => ContentBlock::Text {
                    text: part
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                },
                Some("image_url") => {
                    let image_url = part.get("image_url").cloned().unwrap_or(Value::Null);
                    ContentBlock::Image {
                        source: ImageSource::Url {
                            url: image_url
                                .get("url")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                            detail: image_url
                                .get("detail")
                                .and_then(Value::as_str)
                                .map(str::to_string),
                        },
                    }
                }
                _ => ContentBlock::Other { raw: part.clone() },
            })
            .collect(),
        Value::Null => vec![],
        other => vec![ContentBlock::Other { raw: other.clone() }],
    }
}

fn parse_assistant_blocks(obj: &Map<String, Value>) -> Vec<ContentBlock> {
    let mut blocks = Vec::new();
    if let Some(reasoning) = obj.get("reasoning_content").and_then(Value::as_str) {
        if !reasoning.is_empty() {
            blocks.push(ContentBlock::Thinking {
                text: reasoning.to_string(),
                signature: None,
                raw: None,
            });
        }
    }
    if let Some(content) = obj.get("content") {
        blocks.extend(parts_to_blocks(content));
    }
    if let Some(tool_calls) = obj.get("tool_calls").and_then(Value::as_array) {
        for tc in tool_calls {
            let function = tc.get("function").cloned().unwrap_or(Value::Null);
            let arguments = match function.get("arguments") {
                Some(Value::String(s)) => parse_arguments(s),
                Some(other) => other.clone(),
                None => json!({}),
            };
            blocks.push(ContentBlock::ToolCall {
                signature: None,
                id: str_field(tc, "id"),
                name: function
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                arguments,
            });
        }
    }
    blocks
}

fn message_extra(obj: &Map<String, Value>) -> Map<String, Value> {
    let mut extra = obj.clone();
    for key in ["role", "content", "tool_calls", "tool_call_id", "name"] {
        extra.remove(key);
    }
    extra
}

pub fn parse_request(body: Value) -> CanonicalRequest {
    let obj = body.as_object().cloned().unwrap_or_default();

    let mut system_parts: Vec<String> = Vec::new();
    let mut messages = Vec::new();
    if let Some(list) = obj.get("messages").and_then(Value::as_array) {
        for raw in list {
            let Some(msg) = raw.as_object() else { continue };
            match msg.get("role").and_then(Value::as_str) {
                Some("system") => {
                    let text = content_text(msg.get("content").unwrap_or(&Value::Null));
                    if !text.is_empty() {
                        system_parts.push(text);
                    }
                }
                Some("assistant") => messages.push(Message {
                    role: Role::Assistant,
                    content: parse_assistant_blocks(msg),
                    name: msg.get("name").and_then(Value::as_str).map(str::to_string),
                    extra: message_extra(msg),
                }),
                Some("tool") => messages.push(Message {
                    role: Role::Tool,
                    content: vec![ContentBlock::ToolResult {
                        tool_call_id: str_field(raw, "tool_call_id"),
                        name: msg.get("name").and_then(Value::as_str).map(str::to_string),
                        content: parts_to_blocks(msg.get("content").unwrap_or(&Value::Null)),
                    }],
                    name: None,
                    extra: message_extra(msg),
                }),
                _ => messages.push(Message {
                    role: Role::User,
                    content: parts_to_blocks(msg.get("content").unwrap_or(&Value::Null)),
                    name: msg.get("name").and_then(Value::as_str).map(str::to_string),
                    extra: message_extra(msg),
                }),
            }
        }
    }

    let tools = obj
        .get("tools")
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .map(|tool| {
                    if tool.get("type").and_then(Value::as_str) == Some("function") {
                        let function = tool.get("function").cloned().unwrap_or(Value::Null);
                        ToolDef {
                            kind: ToolKind::Function,
                            name: function
                                .get("name")
                                .and_then(Value::as_str)
                                .map(str::to_string),
                            description: function
                                .get("description")
                                .and_then(Value::as_str)
                                .map(str::to_string),
                            parameters: function.get("parameters").cloned(),
                            strict: function.get("strict").and_then(Value::as_bool),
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

    let tool_choice = match obj.get("tool_choice") {
        Some(Value::String(s)) => match s.as_str() {
            "none" => Some(ToolChoice::None),
            "required" => Some(ToolChoice::Required),
            _ => Some(ToolChoice::Auto),
        },
        Some(choice) => {
            let name = choice
                .get("function")
                .and_then(|f| f.get("name"))
                .and_then(Value::as_str)
                .or_else(|| choice.get("name").and_then(Value::as_str));
            match choice.get("type").and_then(Value::as_str) {
                Some("function") => name.map(|n| ToolChoice::Specific {
                    name: n.to_string(),
                }),
                _ => Some(ToolChoice::Auto),
            }
        }
        None => None,
    };

    let reasoning = obj
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .and_then(effort_from_str)
        .map(|effort| ReasoningConfig {
            effort: Some(effort),
            budget_tokens: None,
            summary: None,
        });

    let text_format = match obj.get("response_format") {
        Some(format) => match format.get("type").and_then(Value::as_str) {
            Some("json_object") => Some(TextFormat::JsonObject),
            Some("json_schema") => {
                let schema_obj = format.get("json_schema").cloned().unwrap_or(Value::Null);
                Some(TextFormat::JsonSchema {
                    name: schema_obj
                        .get("name")
                        .and_then(Value::as_str)
                        .map(str::to_string),
                    schema: schema_obj.get("schema").cloned().unwrap_or(Value::Null),
                    strict: schema_obj.get("strict").and_then(Value::as_bool),
                })
            }
            _ => Some(TextFormat::Text),
        },
        None => None,
    };

    let stop = match obj.get("stop") {
        Some(Value::String(s)) => vec![s.clone()],
        Some(Value::Array(list)) => list
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_string)
            .collect(),
        _ => vec![],
    };

    let mut extra = obj.clone();
    for key in KNOWN_REQUEST_KEYS {
        extra.remove(*key);
    }

    CanonicalRequest {
        model: obj
            .get("model")
            .and_then(Value::as_str)
            .unwrap_or_default()
            .to_string(),
        system: if system_parts.is_empty() {
            None
        } else {
            Some(system_parts.join("\n\n"))
        },
        messages,
        tools,
        tool_choice,
        parallel_tool_calls: obj.get("parallel_tool_calls").and_then(Value::as_bool),
        temperature: obj.get("temperature").and_then(Value::as_f64),
        top_p: obj.get("top_p").and_then(Value::as_f64),
        top_k: obj.get("top_k").and_then(Value::as_u64).map(|n| n as u32),
        max_tokens: obj
            .get("max_tokens")
            .or_else(|| obj.get("max_completion_tokens"))
            .and_then(Value::as_u64)
            .map(|n| n as u32),
        stop,
        stream: obj.get("stream").and_then(Value::as_bool).unwrap_or(false),
        reasoning,
        text_format,
        extra,
    }
}

// ---------------------------------------------------------------------------
// Request: canonical -> OpenAI-chat JSON
// ---------------------------------------------------------------------------

fn blocks_to_content_value(blocks: &[ContentBlock]) -> Value {
    if blocks.len() == 1 {
        if let ContentBlock::Text { text } = &blocks[0] {
            return Value::String(text.clone());
        }
    }
    let parts: Vec<Value> = blocks
        .iter()
        .filter_map(|block| match block {
            ContentBlock::Text { text } => Some(json!({"type": "text", "text": text})),
            ContentBlock::Image { source } => {
                let (url, detail) = match source {
                    ImageSource::Url { url, detail } => (url.clone(), detail.clone()),
                    ImageSource::Base64 { media_type, data } => {
                        (format!("data:{media_type};base64,{data}"), None)
                    }
                };
                let mut image_url = json!({"url": url});
                if let Some(detail) = detail {
                    image_url["detail"] = json!(detail);
                }
                Some(json!({"type": "image_url", "image_url": image_url}))
            }
            ContentBlock::Other { raw } => Some(raw.clone()),
            _ => None,
        })
        .collect();
    if parts.is_empty() {
        Value::String(String::new())
    } else {
        Value::Array(parts)
    }
}

fn text_join(blocks: &[ContentBlock]) -> String {
    blocks
        .iter()
        .filter_map(|b| match b {
            ContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}

fn tool_call_value(id: &Option<String>, name: &str, arguments: &Value) -> Value {
    json!({
        "id": id.clone().unwrap_or_default(),
        "type": "function",
        "function": {"name": name, "arguments": arguments_to_string(arguments)},
    })
}

pub fn render_request(req: &CanonicalRequest) -> Value {
    let mut obj = req.extra.clone();
    obj.insert("model".to_string(), json!(req.model));

    let mut messages: Vec<Value> = Vec::new();
    if let Some(system) = &req.system {
        messages.push(json!({"role": "system", "content": system}));
    }
    for msg in &req.messages {
        match msg.role {
            Role::User => {
                let mut value = json!({
                    "role": "user",
                    "content": blocks_to_content_value(&msg.content),
                });
                if let Some(name) = &msg.name {
                    value["name"] = json!(name);
                }
                messages.push(value);
            }
            Role::Assistant => {
                let text = text_join(&msg.content);
                let tool_calls: Vec<Value> = msg
                    .content
                    .iter()
                    .filter_map(|b| match b {
                        ContentBlock::ToolCall {
                            id,
                            name,
                            arguments,
                            ..
                        } => Some(tool_call_value(id, name, arguments)),
                        _ => None,
                    })
                    .collect();
                let content = if text.is_empty() && !tool_calls.is_empty() {
                    Value::Null
                } else {
                    Value::String(text)
                };
                let mut value = json!({"role": "assistant", "content": content});
                if !tool_calls.is_empty() {
                    value["tool_calls"] = Value::Array(tool_calls);
                }
                if let Some(name) = &msg.name {
                    value["name"] = json!(name);
                }
                messages.push(value);
            }
            Role::Tool => {
                let mut pending: Vec<ContentBlock> = Vec::new();
                let flush = |pending: &mut Vec<ContentBlock>, messages: &mut Vec<Value>| {
                    if !pending.is_empty() {
                        messages.push(json!({
                            "role": "tool",
                            "tool_call_id": "",
                            "content": blocks_to_content_value(pending),
                        }));
                        pending.clear();
                    }
                };
                for block in &msg.content {
                    match block {
                        ContentBlock::ToolResult {
                            tool_call_id,
                            content,
                            ..
                        } => {
                            flush(&mut pending, &mut messages);
                            messages.push(json!({
                                "role": "tool",
                                "tool_call_id": tool_call_id.clone().unwrap_or_default(),
                                "content": blocks_to_content_value(content),
                            }));
                        }
                        other => pending.push(other.clone()),
                    }
                }
                flush(&mut pending, &mut messages);
            }
        }
    }
    obj.insert("messages".to_string(), Value::Array(messages));

    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|tool| match &tool.kind {
                ToolKind::Function => {
                    let mut function = json!({"name": tool.name.clone().unwrap_or_default()});
                    if let Some(description) = &tool.description {
                        function["description"] = json!(description);
                    }
                    if let Some(parameters) = &tool.parameters {
                        function["parameters"] = parameters.clone();
                    }
                    if let Some(strict) = tool.strict {
                        function["strict"] = json!(strict);
                    }
                    json!({"type": "function", "function": function})
                }
                ToolKind::BuiltIn { name } => {
                    let mut value = json!({"type": name});
                    if let Some(Value::Object(config)) = &tool.config {
                        for (k, v) in config {
                            value[k] = v.clone();
                        }
                    }
                    value
                }
            })
            .collect();
        obj.insert("tools".to_string(), Value::Array(tools));
    }

    if let Some(choice) = &req.tool_choice {
        obj.insert(
            "tool_choice".to_string(),
            match choice {
                ToolChoice::Auto => json!("auto"),
                ToolChoice::None => json!("none"),
                ToolChoice::Required => json!("required"),
                ToolChoice::Specific { name } => {
                    json!({"type": "function", "function": {"name": name}})
                }
            },
        );
    }
    if let Some(parallel) = req.parallel_tool_calls {
        obj.insert("parallel_tool_calls".to_string(), json!(parallel));
    }
    if let Some(temperature) = req.temperature {
        obj.insert("temperature".to_string(), json!(temperature));
    }
    if let Some(top_p) = req.top_p {
        obj.insert("top_p".to_string(), json!(top_p));
    }
    if let Some(top_k) = req.top_k {
        obj.insert("top_k".to_string(), json!(top_k));
    }
    if let Some(max_tokens) = req.max_tokens {
        obj.insert("max_tokens".to_string(), json!(max_tokens));
    }
    if !req.stop.is_empty() {
        obj.insert("stop".to_string(), json!(req.stop));
    }
    obj.insert("stream".to_string(), json!(req.stream));
    if req.stream {
        obj.insert("stream_options".to_string(), json!({"include_usage": true}));
    }
    if let Some(effort) = req.reasoning.as_ref().and_then(|r| r.effort.as_ref()) {
        obj.insert("reasoning_effort".to_string(), json!(effort_to_str(effort)));
    }
    if let Some(format) = &req.text_format {
        obj.insert(
            "response_format".to_string(),
            match format {
                TextFormat::Text => json!({"type": "text"}),
                TextFormat::JsonObject => json!({"type": "json_object"}),
                TextFormat::JsonSchema {
                    name,
                    schema,
                    strict,
                } => json!({
                    "type": "json_schema",
                    "json_schema": {
                        "name": name.clone().unwrap_or_default(),
                        "schema": schema,
                        "strict": strict,
                    }
                }),
            },
        );
    }

    Value::Object(obj)
}

// ---------------------------------------------------------------------------
// Response: OpenAI-chat JSON <-> canonical
// ---------------------------------------------------------------------------

pub fn parse_response(body: &Value) -> CanonicalResponse {
    let choice = body
        .get("choices")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .cloned()
        .unwrap_or(Value::Null);
    let message = choice.get("message").cloned().unwrap_or(Value::Null);
    let mut content: Vec<ContentBlock> = Vec::new();
    if let Some(reasoning) = message.get("reasoning_content").and_then(Value::as_str) {
        if !reasoning.is_empty() {
            content.push(ContentBlock::Thinking {
                text: reasoning.to_string(),
                signature: None,
                raw: None,
            });
        }
    }
    if let Some(c) = message.get("content") {
        content.extend(parts_to_blocks(c));
    }
    if let Some(tool_calls) = message.get("tool_calls").and_then(Value::as_array) {
        for tc in tool_calls {
            let function = tc.get("function").cloned().unwrap_or(Value::Null);
            let arguments = match function.get("arguments") {
                Some(Value::String(s)) => parse_arguments(s),
                Some(other) => other.clone(),
                None => json!({}),
            };
            content.push(ContentBlock::ToolCall {
                signature: None,
                id: str_field(tc, "id"),
                name: function
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                arguments,
            });
        }
    }

    CanonicalResponse {
        id: str_field(body, "id"),
        model: str_field(body, "model"),
        content,
        finish_reason: choice
            .get("finish_reason")
            .and_then(Value::as_str)
            .map(finish_from_chat),
        usage: body
            .get("usage")
            .filter(|u| !u.is_null())
            .map(usage_from_chat),
    }
}

pub fn render_response(resp: &CanonicalResponse, fallback_model: &str, created: i64) -> Value {
    let text = text_join(&resp.content);
    let tool_calls: Vec<Value> = resp
        .content
        .iter()
        .filter_map(|b| match b {
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
                ..
            } => Some(tool_call_value(id, name, arguments)),
            _ => None,
        })
        .collect();
    let content = if text.is_empty() && !tool_calls.is_empty() {
        Value::Null
    } else {
        Value::String(text)
    };
    let mut message = json!({"role": "assistant", "content": content});
    if !tool_calls.is_empty() {
        message["tool_calls"] = Value::Array(tool_calls);
    }

    let mut value = json!({
        "id": resp.id.clone().unwrap_or_else(|| "chatcmpl-gateway".to_string()),
        "object": "chat.completion",
        "created": created,
        "model": resp.model.clone().unwrap_or_else(|| fallback_model.to_string()),
        "choices": [{
            "index": 0,
            "message": message,
            "finish_reason": resp
                .finish_reason
                .as_ref()
                .map(finish_to_chat)
                .unwrap_or_else(|| "stop".to_string()),
        }],
    });
    if let Some(usage) = &resp.usage {
        value["usage"] = usage_to_chat(usage);
    }
    value
}

// ---------------------------------------------------------------------------
// Streaming: OpenAI-chat SSE -> canonical events
// ---------------------------------------------------------------------------

#[derive(Default)]
struct ToolAccum {
    id: Option<String>,
    name: Option<String>,
    args: String,
}

#[derive(Default)]
pub struct ChatStreamParser {
    started: bool,
    finish_emitted: bool,
    next_index: usize,
    text_block: Option<usize>,
    text_accum: String,
    thinking_block: Option<usize>,
    thinking_accum: String,
    tool_by_raw: HashMap<usize, usize>,
    tool_accum: HashMap<usize, ToolAccum>,
    open_tools: std::collections::BTreeSet<usize>,
}

impl ChatStreamParser {
    pub fn new() -> Self {
        Self::default()
    }

    fn alloc(&mut self) -> usize {
        let index = self.next_index;
        self.next_index += 1;
        index
    }

    fn close_text(&mut self, events: &mut Vec<CanonicalEvent>) {
        if let Some(index) = self.text_block.take() {
            events.push(CanonicalEvent::ContentBlockStop {
                index,
                block: Some(ContentBlock::Text {
                    text: std::mem::take(&mut self.text_accum),
                }),
            });
        }
    }

    fn close_thinking(&mut self, events: &mut Vec<CanonicalEvent>) {
        if let Some(index) = self.thinking_block.take() {
            events.push(CanonicalEvent::ContentBlockStop {
                index,
                block: Some(ContentBlock::Thinking {
                    text: std::mem::take(&mut self.thinking_accum),
                    signature: None,
                    raw: None,
                }),
            });
        }
    }

    fn close_tool(&mut self, index: usize, events: &mut Vec<CanonicalEvent>) {
        if let Some(accum) = self.tool_accum.remove(&index) {
            self.open_tools.remove(&index);
            events.push(CanonicalEvent::ContentBlockStop {
                index,
                block: Some(ContentBlock::ToolCall {
                    signature: None,
                    id: accum.id,
                    name: accum.name.unwrap_or_default(),
                    arguments: materialize_arguments(&accum.args),
                }),
            });
        }
    }

    fn close_all(&mut self, events: &mut Vec<CanonicalEvent>) {
        self.close_text(events);
        self.close_thinking(events);
        let open: Vec<usize> = self.open_tools.iter().copied().collect();
        for index in open {
            self.close_tool(index, events);
        }
    }
}

impl StreamParser for ChatStreamParser {
    fn feed_line(&mut self, line: &str) -> Vec<CanonicalEvent> {
        let Some(payload) = line.strip_prefix("data:") else {
            return Vec::new();
        };
        let payload = payload.trim();
        if payload == "[DONE]" {
            return self.finish();
        }
        let Ok(value) = serde_json::from_str::<Value>(payload) else {
            return Vec::new();
        };

        let mut events = Vec::new();
        if !self.started {
            self.started = true;
            events.push(CanonicalEvent::MessageStart {
                id: str_field(&value, "id"),
                model: str_field(&value, "model"),
            });
        }

        let choice = value
            .get("choices")
            .and_then(Value::as_array)
            .and_then(|arr| {
                arr.iter()
                    .find(|c| c.get("index").and_then(Value::as_u64) == Some(0))
                    .or_else(|| arr.first())
            })
            .cloned();

        if let Some(choice) = choice {
            if let Some(delta) = choice.get("delta").cloned() {
                if let Some(content) = delta
                    .get("content")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    if self.text_block.is_none() {
                        let index = self.alloc();
                        self.text_block = Some(index);
                        events.push(CanonicalEvent::ContentBlockStart {
                            index,
                            block: ContentBlock::Text {
                                text: String::new(),
                            },
                        });
                    }
                    let index = self.text_block.expect("text block just ensured");
                    self.text_accum.push_str(content);
                    events.push(CanonicalEvent::TextDelta {
                        index,
                        delta: content.to_string(),
                    });
                }

                if let Some(reasoning) = delta
                    .get("reasoning_content")
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    if self.thinking_block.is_none() {
                        let index = self.alloc();
                        self.thinking_block = Some(index);
                        events.push(CanonicalEvent::ContentBlockStart {
                            index,
                            block: ContentBlock::Thinking {
                                text: String::new(),
                                signature: None,
                                raw: None,
                            },
                        });
                    }
                    let index = self.thinking_block.expect("thinking block just ensured");
                    self.thinking_accum.push_str(reasoning);
                    events.push(CanonicalEvent::ThinkingDelta {
                        index,
                        delta: reasoning.to_string(),
                    });
                }

                if let Some(tool_calls) = delta.get("tool_calls").and_then(Value::as_array) {
                    for tc in tool_calls.clone() {
                        let raw_index =
                            tc.get("index").and_then(Value::as_u64).unwrap_or(0) as usize;
                        let function = tc.get("function").cloned().unwrap_or(Value::Null);
                        let fn_name = function
                            .get("name")
                            .and_then(Value::as_str)
                            .map(str::to_string);
                        let index = match self.tool_by_raw.get(&raw_index).copied() {
                            Some(index) => index,
                            None => {
                                self.close_text(&mut events);
                                self.close_thinking(&mut events);
                                let index = self.alloc();
                                self.tool_by_raw.insert(raw_index, index);
                                self.open_tools.insert(index);
                                self.tool_accum.insert(
                                    index,
                                    ToolAccum {
                                        id: str_field(&tc, "id"),
                                        name: fn_name.clone(),
                                        args: String::new(),
                                    },
                                );
                                events.push(CanonicalEvent::ContentBlockStart {
                                    index,
                                    block: ContentBlock::ToolCall {
                                        signature: None,
                                        id: str_field(&tc, "id"),
                                        name: fn_name.clone().unwrap_or_default(),
                                        arguments: Value::Null,
                                    },
                                });
                                index
                            }
                        };
                        if let Some(accum) = self.tool_accum.get_mut(&index) {
                            if accum.id.is_none() {
                                accum.id = str_field(&tc, "id");
                            }
                            if accum.name.is_none() {
                                accum.name = fn_name.clone();
                            }
                        }
                        if let Some(args) = function.get("arguments").and_then(Value::as_str) {
                            if let Some(accum) = self.tool_accum.get_mut(&index) {
                                accum.args.push_str(args);
                            }
                            events.push(CanonicalEvent::ToolCallDelta {
                                index,
                                id: str_field(&tc, "id"),
                                name: fn_name,
                                arguments_delta: args.to_string(),
                            });
                        }
                    }
                }
            }

            if let Some(finish) = choice.get("finish_reason").and_then(Value::as_str) {
                self.close_all(&mut events);
                if !self.finish_emitted {
                    self.finish_emitted = true;
                    events.push(CanonicalEvent::Finish {
                        reason: finish_from_chat(finish),
                    });
                }
            }
        }

        if let Some(usage) = value.get("usage").filter(|u| !u.is_null()) {
            events.push(CanonicalEvent::Usage {
                usage: usage_from_chat(usage),
            });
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
// Streaming: canonical events -> OpenAI-chat SSE
// ---------------------------------------------------------------------------

pub struct ChatStreamRenderer {
    id: String,
    model: String,
    created: i64,
    include_usage: bool,
    role_emitted: bool,
    finished: bool,
    done_emitted: bool,
    pending_usage: Option<Usage>,
    usage_emitted: bool,
    tool_indices: HashMap<usize, usize>,
    next_tool_index: usize,
}

impl ChatStreamRenderer {
    pub fn new(model: &str, include_usage: bool) -> Self {
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        Self {
            id: "chatcmpl-gateway".to_string(),
            model: model.to_string(),
            created,
            include_usage,
            role_emitted: false,
            finished: false,
            done_emitted: false,
            pending_usage: None,
            usage_emitted: false,
            tool_indices: HashMap::new(),
            next_tool_index: 0,
        }
    }

    fn chunk(&self, delta: Value, finish_reason: Option<&str>) -> String {
        let value = json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [{"index": 0, "delta": delta, "finish_reason": finish_reason}],
        });
        format!("data: {value}\n\n")
    }

    fn usage_chunk(&self, usage: &Usage) -> String {
        let value = json!({
            "id": self.id,
            "object": "chat.completion.chunk",
            "created": self.created,
            "model": self.model,
            "choices": [],
            "usage": usage_to_chat(usage),
        });
        format!("data: {value}\n\n")
    }

    fn ensure_role(&mut self, out: &mut Vec<String>) {
        if !self.role_emitted {
            self.role_emitted = true;
            out.push(self.chunk(json!({"role": "assistant", "content": ""}), None));
        }
    }

    fn tool_index(&mut self, canonical_index: usize) -> usize {
        if let Some(&index) = self.tool_indices.get(&canonical_index) {
            return index;
        }
        let index = self.next_tool_index;
        self.next_tool_index += 1;
        self.tool_indices.insert(canonical_index, index);
        index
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
                self.ensure_role(&mut out);
            }
            CanonicalEvent::ContentBlockStart { index, block } => {
                self.ensure_role(&mut out);
                if let ContentBlock::ToolCall { id, name, .. } = block {
                    let tool_index = self.tool_index(*index);
                    let mut tc = json!({
                        "index": tool_index,
                        "type": "function",
                        "function": {"name": name, "arguments": ""},
                    });
                    if let Some(id) = id {
                        tc["id"] = json!(id);
                    }
                    out.push(self.chunk(json!({"tool_calls": [tc]}), None));
                }
            }
            CanonicalEvent::TextDelta { delta, .. } => {
                self.ensure_role(&mut out);
                out.push(self.chunk(json!({"content": delta}), None));
            }
            CanonicalEvent::ThinkingDelta { .. } | CanonicalEvent::ContentBlockStop { .. } => {
                // Chat Completions has no thinking delta; reasoning stays in
                // the canonical layer for dialects that can render it.
            }
            CanonicalEvent::ToolCallDelta {
                index,
                id,
                name,
                arguments_delta,
            } => {
                self.ensure_role(&mut out);
                let tool_index = self.tool_index(*index);
                let mut function = json!({"arguments": arguments_delta});
                if let Some(name) = name {
                    function["name"] = json!(name);
                }
                let mut tc = json!({"index": tool_index, "function": function});
                if let Some(id) = id {
                    tc["id"] = json!(id);
                }
                out.push(self.chunk(json!({"tool_calls": [tc]}), None));
            }
            CanonicalEvent::Usage { usage } => {
                self.pending_usage = Some(usage.clone());
                if self.finished && self.include_usage && !self.usage_emitted {
                    self.usage_emitted = true;
                    out.push(self.usage_chunk(usage));
                }
            }
            CanonicalEvent::Finish { reason } => {
                if !self.finished {
                    self.finished = true;
                    out.push(self.chunk(json!({}), Some(&finish_to_chat(reason))));
                    if self.include_usage && !self.usage_emitted {
                        if let Some(usage) = &self.pending_usage {
                            self.usage_emitted = true;
                            out.push(self.usage_chunk(usage));
                        }
                    }
                }
            }
            CanonicalEvent::Error { message, kind } => {
                let kind_str = match kind {
                    ErrorKind::Api => "api_error",
                    ErrorKind::RateLimit => "rate_limit_error",
                    ErrorKind::Overloaded => "overloaded_error",
                    ErrorKind::InvalidRequest => "invalid_request_error",
                    ErrorKind::Other { kind } => kind.as_str(),
                };
                out.push(format!(
                    "data: {}\n\n",
                    json!({"error": {"message": message, "type": kind_str, "code": null}})
                ));
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        if !self.finished {
            self.finished = true;
            out.push(self.chunk(json!({}), Some("stop")));
        }
        if self.include_usage && !self.usage_emitted {
            if let Some(usage) = &self.pending_usage {
                self.usage_emitted = true;
                out.push(self.usage_chunk(usage));
            }
        }
        if !self.done_emitted {
            self.done_emitted = true;
            out.push("data: [DONE]\n\n".to_string());
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_request_extracts_system_tools_and_tool_result() {
        let req = parse_request(json!({
            "model": "gpt-4o-mini",
            "messages": [
                {"role": "system", "content": "Be helpful."},
                {"role": "user", "content": "Weather?"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"SF\"}"}}
                ]},
                {"role": "tool", "tool_call_id": "call_1", "content": "Sunny"}
            ],
            "tools": [{"type": "function", "function": {"name": "get_weather", "parameters": {"type": "object"}, "strict": true}}],
            "max_completion_tokens": 256
        }));
        assert_eq!(req.system.as_deref(), Some("Be helpful."));
        assert_eq!(req.max_tokens, Some(256));
        assert_eq!(req.messages.len(), 3);
        match &req.messages[1].content[0] {
            ContentBlock::ToolCall { arguments, .. } => {
                assert_eq!(*arguments, json!({"city": "SF"}))
            }
            other => panic!("expected tool call, got {other:?}"),
        }
        match &req.messages[2].content[0] {
            ContentBlock::ToolResult { tool_call_id, .. } => {
                assert_eq!(tool_call_id.as_deref(), Some("call_1"))
            }
            other => panic!("expected tool result, got {other:?}"),
        }
        assert_eq!(req.tools[0].name.as_deref(), Some("get_weather"));
    }

    #[test]
    fn render_request_roundtrips_core_fields() {
        let req = parse_request(json!({
            "model": "gpt-4o-mini",
            "messages": [{"role": "system", "content": "Hi"}, {"role": "user", "content": "Hello"}],
            "stream": true
        }));
        let rendered = render_request(&req);
        assert_eq!(rendered["messages"][0]["role"], "system");
        assert_eq!(rendered["messages"][1]["content"], "Hello");
        assert_eq!(rendered["stream_options"]["include_usage"], true);
    }

    #[test]
    fn stream_parser_and_renderer_roundtrip() {
        let lines = [
            "data: {\"id\":\"chatcmpl-1\",\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"Hel\"},\"finish_reason\":null}]}",
            "data: {\"id\":\"chatcmpl-1\",\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"ci\"}}]},\"finish_reason\":null}]}",
            "data: {\"id\":\"chatcmpl-1\",\"model\":\"gpt-4o-mini\",\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"ty\\\":\\\"SF\\\"}\"}}]},\"finish_reason\":\"tool_calls\"}]}",
            "data: {\"id\":\"chatcmpl-1\",\"model\":\"gpt-4o-mini\",\"choices\":[],\"usage\":{\"prompt_tokens\":25,\"completion_tokens\":10,\"total_tokens\":35}}",
            "data: [DONE]",
        ];
        let mut parser = ChatStreamParser::new();
        let mut events = Vec::new();
        for line in lines {
            events.extend(parser.feed_line(line));
        }
        let mut args = String::new();
        let mut saw_finish = false;
        for event in &events {
            match event {
                CanonicalEvent::ToolCallDelta {
                    arguments_delta, ..
                } => args.push_str(arguments_delta),
                CanonicalEvent::Finish { reason } => {
                    assert_eq!(*reason, FinishReason::ToolCalls);
                    saw_finish = true;
                }
                CanonicalEvent::ContentBlockStop {
                    block: Some(block), ..
                } => {
                    if let ContentBlock::ToolCall { arguments, .. } = block {
                        assert_eq!(*arguments, json!({"city": "SF"}));
                    }
                }
                _ => {}
            }
        }
        assert!(saw_finish);
        assert_eq!(args, "{\"city\":\"SF\"}");

        let mut renderer = ChatStreamRenderer::new("gpt-4o-mini", true);
        let mut rendered = String::new();
        for event in &events {
            for line in renderer.feed(event) {
                rendered.push_str(&line);
            }
        }
        for line in renderer.finish() {
            rendered.push_str(&line);
        }
        assert!(rendered.contains("\"content\":\"Hel\""), "{rendered}");
        assert!(
            rendered.contains("\"finish_reason\":\"tool_calls\""),
            "{rendered}"
        );
        assert!(rendered.contains("\"prompt_tokens\":25"), "{rendered}");
        assert!(rendered.ends_with("data: [DONE]\n\n"), "{rendered}");
    }
}
