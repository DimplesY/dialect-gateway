use std::collections::BTreeMap;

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

pub async fn create_response(
    state: &AppState,
    body: Value,
) -> Result<reqwest::Response, reqwest::Error> {
    let request = authorize(state, state.http.post(url(state, "/responses")));
    request.json(&body).send().await
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn str_field(obj: &Value, key: &str) -> Option<String> {
    obj.get(key).and_then(Value::as_str).map(str::to_string)
}

fn parse_arguments(raw: &str) -> Value {
    serde_json::from_str(raw).unwrap_or_else(|_| Value::String(raw.to_string()))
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

fn usage_from_responses(v: &Value) -> Usage {
    Usage {
        prompt_tokens: v.get("input_tokens").and_then(Value::as_u64).unwrap_or(0) as u32,
        completion_tokens: v.get("output_tokens").and_then(Value::as_u64).unwrap_or(0) as u32,
        cached_tokens: v
            .get("input_tokens_details")
            .and_then(|d| d.get("cached_tokens"))
            .and_then(Value::as_u64)
            .map(|n| n as u32),
        reasoning_tokens: v
            .get("output_tokens_details")
            .and_then(|d| d.get("reasoning_tokens"))
            .and_then(Value::as_u64)
            .map(|n| n as u32),
    }
}

fn usage_to_responses(usage: &Usage) -> Value {
    json!({
        "input_tokens": usage.prompt_tokens,
        "output_tokens": usage.completion_tokens,
        "total_tokens": usage.total_tokens(),
        "input_tokens_details": {"cached_tokens": usage.cached_tokens.unwrap_or(0)},
        "output_tokens_details": {"reasoning_tokens": usage.reasoning_tokens.unwrap_or(0)},
    })
}

fn input_parts_to_blocks(v: &Value) -> Vec<ContentBlock> {
    match v {
        Value::String(s) => vec![ContentBlock::Text { text: s.clone() }],
        Value::Array(parts) => parts
            .iter()
            .map(|part| match part.get("type").and_then(Value::as_str) {
                Some("input_text") | Some("text") | Some("output_text") => ContentBlock::Text {
                    text: part
                        .get("text")
                        .and_then(Value::as_str)
                        .unwrap_or_default()
                        .to_string(),
                },
                Some("input_image") => {
                    let raw_url = part.get("image_url").cloned().unwrap_or(Value::Null);
                    let (url, detail) = match &raw_url {
                        Value::String(s) => (s.clone(), None),
                        Value::Object(map) => (
                            map.get("url")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                            map.get("detail")
                                .and_then(Value::as_str)
                                .map(str::to_string),
                        ),
                        _ => (String::new(), None),
                    };
                    ContentBlock::Image {
                        source: ImageSource::Url { url, detail },
                    }
                }
                _ => ContentBlock::Other { raw: part.clone() },
            })
            .collect(),
        Value::Null => vec![],
        other => vec![ContentBlock::Other { raw: other.clone() }],
    }
}

fn texts_join(blocks: &[ContentBlock]) -> String {
    blocks
        .iter()
        .filter_map(|b| match b {
            ContentBlock::Text { text } => Some(text.as_str()),
            _ => None,
        })
        .collect::<Vec<_>>()
        .join("")
}

// ---------------------------------------------------------------------------
// Request: Responses JSON -> canonical (inbound)
// ---------------------------------------------------------------------------

pub fn parse_request(body: Value) -> CanonicalRequest {
    let obj = body.as_object().cloned().unwrap_or_default();

    let mut system_parts: Vec<String> = Vec::new();
    if let Some(instructions) = obj.get("instructions").and_then(Value::as_str) {
        if !instructions.is_empty() {
            system_parts.push(instructions.to_string());
        }
    }

    let mut messages: Vec<Message> = Vec::new();
    let push_assistant = |messages: &mut Vec<Message>, block: ContentBlock| {
        messages.push(Message {
            role: Role::Assistant,
            content: vec![block],
            name: None,
            extra: Map::new(),
        });
    };

    match obj.get("input") {
        Some(Value::String(s)) => messages.push(Message {
            role: Role::User,
            content: vec![ContentBlock::Text { text: s.clone() }],
            name: None,
            extra: Map::new(),
        }),
        Some(Value::Array(items)) => {
            for item in items {
                match item.get("type").and_then(Value::as_str) {
                    Some("message") => {
                        let role = item.get("role").and_then(Value::as_str).unwrap_or("user");
                        if role == "system" || role == "developer" {
                            let text = texts_join(&input_parts_to_blocks(
                                item.get("content").unwrap_or(&Value::Null),
                            ));
                            if !text.is_empty() {
                                system_parts.push(text);
                            }
                            continue;
                        }
                        messages.push(Message {
                            role: if role == "assistant" {
                                Role::Assistant
                            } else {
                                Role::User
                            },
                            content: input_parts_to_blocks(
                                item.get("content").unwrap_or(&Value::Null),
                            ),
                            name: None,
                            extra: Map::new(),
                        });
                    }
                    Some("reasoning") => {
                        let summary_text = item
                            .get("summary")
                            .and_then(Value::as_array)
                            .map(|parts| {
                                parts
                                    .iter()
                                    .filter_map(|p| p.get("text").and_then(Value::as_str))
                                    .collect::<Vec<_>>()
                                    .join("")
                            })
                            .unwrap_or_default();
                        let mut raw = Map::new();
                        if let Some(enc) = item.get("encrypted_content") {
                            if !enc.is_null() {
                                raw.insert("encrypted_content".to_string(), enc.clone());
                            }
                        }
                        if let Some(id) = item.get("id").and_then(Value::as_str) {
                            raw.insert("id".to_string(), json!(id));
                        }
                        if !summary_text.is_empty() || !raw.is_empty() {
                            push_assistant(
                                &mut messages,
                                ContentBlock::Thinking {
                                    text: summary_text,
                                    signature: None,
                                    raw: if raw.is_empty() {
                                        None
                                    } else {
                                        Some(Value::Object(raw))
                                    },
                                },
                            );
                        }
                    }
                    Some("function_call") => {
                        let arguments = match item.get("arguments") {
                            Some(Value::String(s)) => parse_arguments(s),
                            Some(other) => other.clone(),
                            None => json!({}),
                        };
                        push_assistant(
                            &mut messages,
                            ContentBlock::ToolCall {
                                id: str_field(item, "call_id"),
                                name: item
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_string(),
                                arguments,
                                signature: None,
                            },
                        );
                    }
                    Some("function_call_output") => {
                        messages.push(Message {
                            role: Role::Tool,
                            content: vec![ContentBlock::ToolResult {
                                tool_call_id: str_field(item, "call_id"),
                                name: None,
                                content: input_parts_to_blocks(
                                    item.get("output").unwrap_or(&Value::Null),
                                ),
                            }],
                            name: None,
                            extra: Map::new(),
                        });
                    }
                    _ => {
                        push_assistant(&mut messages, ContentBlock::Other { raw: item.clone() });
                    }
                }
            }
        }
        _ => {}
    }

    let tools = obj
        .get("tools")
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .map(|tool| {
                    if tool.get("type").and_then(Value::as_str) == Some("function") {
                        ToolDef {
                            kind: ToolKind::Function,
                            name: str_field(tool, "name"),
                            description: str_field(tool, "description"),
                            parameters: tool.get("parameters").cloned(),
                            strict: tool.get("strict").and_then(Value::as_bool),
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
            let name = choice.get("name").and_then(Value::as_str).or_else(|| {
                choice
                    .get("function")
                    .and_then(|f| f.get("name"))
                    .and_then(Value::as_str)
            });
            match choice.get("type").and_then(Value::as_str) {
                Some("function") => name.map(|n| ToolChoice::Specific {
                    name: n.to_string(),
                }),
                _ => Some(ToolChoice::Auto),
            }
        }
        None => None,
    };

    let reasoning = obj.get("reasoning").map(|r| ReasoningConfig {
        effort: r
            .get("effort")
            .and_then(Value::as_str)
            .and_then(effort_from_str),
        budget_tokens: None,
        summary: r.get("summary").and_then(Value::as_str).map(str::to_string),
    });

    let text_format = match obj.get("text").and_then(|t| t.get("format")) {
        Some(format) => match format.get("type").and_then(Value::as_str) {
            Some("json_object") => Some(TextFormat::JsonObject),
            Some("json_schema") => Some(TextFormat::JsonSchema {
                name: format
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::to_string),
                schema: format.get("schema").cloned().unwrap_or(Value::Null),
                strict: format.get("strict").and_then(Value::as_bool),
            }),
            _ => Some(TextFormat::Text),
        },
        None => None,
    };

    // Stateful chaining fields (`previous_response_id`, `store`, `prompt`)
    // and `metadata` are deliberately consumed/drop here: the gateway is
    // stateless across providers, so they must not leak into other dialects'
    // request bodies via `extra`.
    let mut extra = obj.clone();
    for key in [
        "model",
        "instructions",
        "input",
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "temperature",
        "top_p",
        "max_output_tokens",
        "stream",
        "reasoning",
        "text",
        "previous_response_id",
        "store",
        "conversation",
        "prompt",
        "metadata",
    ] {
        extra.remove(key);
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
        top_k: None,
        max_tokens: obj
            .get("max_output_tokens")
            .and_then(Value::as_u64)
            .map(|n| n as u32),
        stop: vec![],
        stream: obj.get("stream").and_then(Value::as_bool).unwrap_or(false),
        reasoning,
        text_format,
        extra,
    }
}

// ---------------------------------------------------------------------------
// Request: canonical -> Responses JSON (upstream)
// Whitelist rendering only; `extra` is not merged (see parse_request note).
// ---------------------------------------------------------------------------

fn user_input_parts(blocks: &[ContentBlock]) -> Vec<Value> {
    let mut parts: Vec<Value> = Vec::new();
    for block in blocks.iter().flat_map(|b| match b {
        ContentBlock::ToolResult { content, .. } => content.iter().collect::<Vec<_>>(),
        other => vec![other],
    }) {
        match block {
            ContentBlock::Text { text } => parts.push(json!({"type": "input_text", "text": text})),
            ContentBlock::Image { source } => match source {
                ImageSource::Url { url, detail } => {
                    let mut part = json!({"type": "input_image", "image_url": url});
                    if let Some(detail) = detail {
                        part["detail"] = json!(detail);
                    }
                    parts.push(part);
                }
                ImageSource::Base64 { media_type, data } => {
                    parts.push(json!({
                        "type": "input_image",
                        "image_url": format!("data:{media_type};base64,{data}"),
                    }));
                }
            },
            ContentBlock::Other { raw } => parts.push(raw.clone()),
            _ => {}
        }
    }
    parts
}

pub fn render_request(req: &CanonicalRequest) -> Value {
    let mut obj = Map::new();
    obj.insert("model".to_string(), json!(req.model));
    if let Some(system) = &req.system {
        obj.insert("instructions".to_string(), json!(system));
    }
    // The gateway stores no server-side response state.
    obj.insert("store".to_string(), json!(false));

    let mut input: Vec<Value> = Vec::new();
    let mut call_counter = 0usize;
    for msg in &req.messages {
        match msg.role {
            Role::User => {
                let parts = user_input_parts(&msg.content);
                if !parts.is_empty() {
                    input.push(json!({"type": "message", "role": "user", "content": parts}));
                }
            }
            Role::Tool => {
                for block in &msg.content {
                    match block {
                        ContentBlock::ToolResult {
                            tool_call_id,
                            content,
                            ..
                        } => {
                            let single_text = if content.len() == 1 {
                                match &content[0] {
                                    ContentBlock::Text { text } => Some(text.clone()),
                                    _ => None,
                                }
                            } else {
                                None
                            };
                            let output = match single_text {
                                Some(text) => json!(text),
                                None => Value::Array(user_input_parts(content)),
                            };
                            input.push(json!({
                                "type": "function_call_output",
                                "call_id": tool_call_id.clone().unwrap_or_default(),
                                "output": output,
                            }));
                        }
                        other => {
                            let parts = user_input_parts(std::slice::from_ref(other));
                            if !parts.is_empty() {
                                input.push(
                                    json!({"type": "message", "role": "user", "content": parts}),
                                );
                            }
                        }
                    }
                }
            }
            Role::Assistant => {
                let mut pending_parts: Vec<Value> = Vec::new();
                let flush_pending = |input: &mut Vec<Value>, pending: &mut Vec<Value>| {
                    if !pending.is_empty() {
                        input.push(json!({
                            "type": "message",
                            "role": "assistant",
                            "content": std::mem::take(pending),
                        }));
                    }
                };
                for block in &msg.content {
                    match block {
                        ContentBlock::Thinking { text, raw, .. } => {
                            flush_pending(&mut input, &mut pending_parts);
                            let mut item = json!({"type": "reasoning"});
                            if !text.is_empty() {
                                item["summary"] = json!([{"type": "summary_text", "text": text}]);
                            }
                            if let Some(enc) = raw.as_ref().and_then(|r| r.get("encrypted_content"))
                            {
                                item["encrypted_content"] = enc.clone();
                            }
                            if item.get("summary").is_some()
                                || item.get("encrypted_content").is_some()
                            {
                                input.push(item);
                            }
                        }
                        ContentBlock::Text { text } => {
                            pending_parts.push(json!({"type": "output_text", "text": text}));
                        }
                        ContentBlock::ToolCall {
                            id,
                            name,
                            arguments,
                            ..
                        } => {
                            flush_pending(&mut input, &mut pending_parts);
                            let call_id = id.clone().unwrap_or_else(|| {
                                let generated = format!("call_{call_counter}");
                                generated
                            });
                            call_counter += 1;
                            input.push(json!({
                                "type": "function_call",
                                "call_id": call_id,
                                "name": name,
                                "arguments": arguments_to_string(arguments),
                            }));
                        }
                        ContentBlock::Other { raw } => {
                            flush_pending(&mut input, &mut pending_parts);
                            input.push(raw.clone());
                        }
                        _ => {}
                    }
                }
                flush_pending(&mut input, &mut pending_parts);
            }
        }
    }
    obj.insert("input".to_string(), Value::Array(input));

    if !req.tools.is_empty() {
        let tools: Vec<Value> = req
            .tools
            .iter()
            .map(|tool| match &tool.kind {
                ToolKind::Function => {
                    let mut value = json!({
                        "type": "function",
                        "name": tool.name.clone().unwrap_or_default(),
                    });
                    if let Some(description) = &tool.description {
                        value["description"] = json!(description);
                    }
                    if let Some(parameters) = &tool.parameters {
                        value["parameters"] = parameters.clone();
                    }
                    if let Some(strict) = tool.strict {
                        value["strict"] = json!(strict);
                    }
                    value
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
                    json!({"type": "function", "name": name})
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
    if let Some(max_tokens) = req.max_tokens {
        obj.insert("max_output_tokens".to_string(), json!(max_tokens));
    }
    if let Some(reasoning) = &req.reasoning {
        if reasoning.effort.is_some() || reasoning.summary.is_some() {
            let mut value = Map::new();
            if let Some(effort) = &reasoning.effort {
                value.insert("effort".to_string(), json!(effort_to_str(effort)));
            }
            if let Some(summary) = &reasoning.summary {
                value.insert("summary".to_string(), json!(summary));
            }
            obj.insert("reasoning".to_string(), Value::Object(value));
        }
    }
    if let Some(format) = &req.text_format {
        obj.insert(
            "text".to_string(),
            json!({"format": match format {
                TextFormat::Text => json!({"type": "text"}),
                TextFormat::JsonObject => json!({"type": "json_object"}),
                TextFormat::JsonSchema { name, schema, strict } => json!({
                    "type": "json_schema",
                    "name": name.clone().unwrap_or_default(),
                    "schema": schema,
                    "strict": strict,
                }),
            }}),
        );
    }
    obj.insert("stream".to_string(), json!(req.stream));

    Value::Object(obj)
}

// ---------------------------------------------------------------------------
// Response: Responses JSON <-> canonical
// ---------------------------------------------------------------------------

fn output_item_to_blocks(item: &Value) -> Vec<ContentBlock> {
    match item.get("type").and_then(Value::as_str) {
        Some("reasoning") => {
            let text = item
                .get("summary")
                .and_then(Value::as_array)
                .map(|parts| {
                    parts
                        .iter()
                        .filter_map(|p| p.get("text").and_then(Value::as_str))
                        .collect::<Vec<_>>()
                        .join("")
                })
                .unwrap_or_default();
            let mut raw = Map::new();
            if let Some(enc) = item.get("encrypted_content") {
                if !enc.is_null() {
                    raw.insert("encrypted_content".to_string(), enc.clone());
                }
            }
            if let Some(id) = item.get("id").and_then(Value::as_str) {
                raw.insert("id".to_string(), json!(id));
            }
            vec![ContentBlock::Thinking {
                text,
                signature: None,
                raw: if raw.is_empty() {
                    None
                } else {
                    Some(Value::Object(raw))
                },
            }]
        }
        Some("message") => item
            .get("content")
            .and_then(Value::as_array)
            .map(|parts| {
                parts
                    .iter()
                    .map(|part| match part.get("type").and_then(Value::as_str) {
                        Some("output_text") | Some("text") => ContentBlock::Text {
                            text: part
                                .get("text")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                        },
                        Some("refusal") => ContentBlock::Text {
                            text: part
                                .get("refusal")
                                .and_then(Value::as_str)
                                .unwrap_or_default()
                                .to_string(),
                        },
                        _ => ContentBlock::Other { raw: part.clone() },
                    })
                    .collect()
            })
            .unwrap_or_default(),
        Some("function_call") => {
            let arguments = match item.get("arguments") {
                Some(Value::String(s)) => parse_arguments(s),
                Some(other) => other.clone(),
                None => json!({}),
            };
            vec![ContentBlock::ToolCall {
                id: str_field(item, "call_id"),
                name: item
                    .get("name")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                arguments,
                signature: None,
            }]
        }
        _ => vec![ContentBlock::Other { raw: item.clone() }],
    }
}

pub fn parse_response(body: &Value) -> CanonicalResponse {
    let response = body;
    let mut content: Vec<ContentBlock> = Vec::new();
    if let Some(output) = response.get("output").and_then(Value::as_array) {
        for item in output {
            content.extend(output_item_to_blocks(item));
        }
    }
    let saw_tool_call = content
        .iter()
        .any(|b| matches!(b, ContentBlock::ToolCall { .. }));
    let finish_reason = match response.get("status").and_then(Value::as_str) {
        Some("completed") => Some(if saw_tool_call {
            FinishReason::ToolCalls
        } else {
            FinishReason::Stop
        }),
        Some("incomplete") => Some(FinishReason::Length),
        Some("failed") => Some(FinishReason::Other {
            reason: "failed".to_string(),
        }),
        _ => None,
    };

    CanonicalResponse {
        id: str_field(response, "id"),
        model: str_field(response, "model"),
        content,
        finish_reason,
        usage: response
            .get("usage")
            .filter(|u| !u.is_null())
            .map(usage_from_responses),
    }
}

fn blocks_to_output_items(blocks: &[ContentBlock]) -> Vec<Value> {
    let mut items = Vec::new();
    for (i, block) in blocks.iter().enumerate() {
        match block {
            ContentBlock::Thinking { text, raw, .. } => {
                let mut item = json!({
                    "id": raw
                        .as_ref()
                        .and_then(|r| r.get("id"))
                        .and_then(Value::as_str)
                        .map(str::to_string)
                        .unwrap_or_else(|| format!("rs_{i}")),
                    "type": "reasoning",
                    "summary": if text.is_empty() {
                        json!([])
                    } else {
                        json!([{"type": "summary_text", "text": text}])
                    },
                });
                if let Some(enc) = raw.as_ref().and_then(|r| r.get("encrypted_content")) {
                    item["encrypted_content"] = enc.clone();
                }
                items.push(item);
            }
            ContentBlock::Text { text } => items.push(json!({
                "id": format!("msg_{i}"),
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [{"type": "output_text", "text": text, "annotations": []}],
            })),
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
                ..
            } => {
                let call_id = id.clone().unwrap_or_else(|| format!("call_{i}"));
                items.push(json!({
                    "id": format!("fc_{call_id}"),
                    "type": "function_call",
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments_to_string(arguments),
                    "status": "completed",
                }));
            }
            ContentBlock::ToolResult {
                tool_call_id,
                content,
                ..
            } => items.push(json!({
                "type": "function_call_output",
                "call_id": tool_call_id.clone().unwrap_or_default(),
                "output": texts_join(content),
            })),
            ContentBlock::Other { raw } => items.push(raw.clone()),
            ContentBlock::Image { .. } => {}
        }
    }
    items
}

pub fn render_response(resp: &CanonicalResponse, fallback_model: &str, created: i64) -> Value {
    let incomplete = matches!(resp.finish_reason, Some(FinishReason::Length));
    let mut value = json!({
        "id": resp.id.clone().unwrap_or_else(|| "resp_gateway".to_string()),
        "object": "response",
        "created_at": created,
        "model": resp.model.clone().unwrap_or_else(|| fallback_model.to_string()),
        "status": if incomplete { "incomplete" } else { "completed" },
        "output": blocks_to_output_items(&resp.content),
        "error": null,
        "incomplete_details": if incomplete {
            json!({"reason": "max_output_tokens"})
        } else {
            Value::Null
        },
        "store": false,
    });
    if let Some(usage) = &resp.usage {
        value["usage"] = usage_to_responses(usage);
    }
    value
}

// ---------------------------------------------------------------------------
// Streaming: Responses SSE -> canonical events
// ---------------------------------------------------------------------------

enum BlockState {
    Text {
        accum: String,
    },
    Thinking {
        accum: String,
    },
    Tool {
        call_id: Option<String>,
        name: String,
        args: String,
    },
    Other {
        raw: Value,
    },
}

impl BlockState {
    fn materialize(self) -> ContentBlock {
        match self {
            BlockState::Text { accum } => ContentBlock::Text { text: accum },
            BlockState::Thinking { accum } => ContentBlock::Thinking {
                text: accum,
                signature: None,
                raw: None,
            },
            BlockState::Tool {
                call_id,
                name,
                args,
            } => ContentBlock::ToolCall {
                id: call_id,
                name,
                arguments: if args.trim().is_empty() {
                    json!({})
                } else {
                    parse_arguments(&args)
                },
                signature: None,
            },
            BlockState::Other { raw } => ContentBlock::Other { raw },
        }
    }
}

#[derive(Default)]
pub struct ResponsesStreamParser {
    started: bool,
    finish_emitted: bool,
    error_emitted: bool,
    saw_tool_call: bool,
    blocks: BTreeMap<usize, BlockState>,
}

impl ResponsesStreamParser {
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

    fn ensure_text(&mut self, index: usize, events: &mut Vec<CanonicalEvent>) {
        if !self.blocks.contains_key(&index) {
            self.blocks.insert(
                index,
                BlockState::Text {
                    accum: String::new(),
                },
            );
            events.push(CanonicalEvent::ContentBlockStart {
                index,
                block: ContentBlock::Text {
                    text: String::new(),
                },
            });
        }
    }

    fn ensure_thinking(&mut self, index: usize, events: &mut Vec<CanonicalEvent>) {
        if !self.blocks.contains_key(&index) {
            self.blocks.insert(
                index,
                BlockState::Thinking {
                    accum: String::new(),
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
        }
    }
}

impl StreamParser for ResponsesStreamParser {
    fn feed_line(&mut self, line: &str) -> Vec<CanonicalEvent> {
        let Some(payload) = line.strip_prefix("data:") else {
            return Vec::new();
        };
        let payload = payload.trim();
        if payload.is_empty() || payload == "[DONE]" {
            return Vec::new();
        }
        let Ok(value) = serde_json::from_str::<Value>(payload) else {
            return Vec::new();
        };
        let mut events = Vec::new();
        let out_index =
            |v: &Value| v.get("output_index").and_then(Value::as_u64).unwrap_or(0) as usize;

        match value.get("type").and_then(Value::as_str) {
            Some("response.created") | Some("response.in_progress") => {
                if !self.started {
                    self.started = true;
                    let response = value.get("response").cloned().unwrap_or(Value::Null);
                    events.push(CanonicalEvent::MessageStart {
                        id: str_field(&response, "id"),
                        model: str_field(&response, "model"),
                    });
                }
            }
            Some("response.output_item.added") => {
                let index = out_index(&value);
                let item = value.get("item").cloned().unwrap_or(Value::Null);
                match item.get("type").and_then(Value::as_str) {
                    Some("reasoning") => {
                        self.blocks.insert(
                            index,
                            BlockState::Thinking {
                                accum: String::new(),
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
                    }
                    Some("function_call") => {
                        self.saw_tool_call = true;
                        let args = item
                            .get("arguments")
                            .and_then(Value::as_str)
                            .unwrap_or_default()
                            .to_string();
                        self.blocks.insert(
                            index,
                            BlockState::Tool {
                                call_id: str_field(&item, "call_id"),
                                name: item
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_string(),
                                args: args.clone(),
                            },
                        );
                        events.push(CanonicalEvent::ContentBlockStart {
                            index,
                            block: ContentBlock::ToolCall {
                                id: str_field(&item, "call_id"),
                                name: item
                                    .get("name")
                                    .and_then(Value::as_str)
                                    .unwrap_or_default()
                                    .to_string(),
                                arguments: Value::Null,
                                signature: None,
                            },
                        });
                        if !args.is_empty() {
                            events.push(CanonicalEvent::ToolCallDelta {
                                index,
                                id: None,
                                name: None,
                                arguments_delta: args,
                            });
                        }
                    }
                    Some("message") => {
                        self.ensure_text(index, &mut events);
                    }
                    _ => {
                        self.blocks
                            .insert(index, BlockState::Other { raw: item.clone() });
                        events.push(CanonicalEvent::ContentBlockStart {
                            index,
                            block: ContentBlock::Other { raw: item },
                        });
                    }
                }
            }
            Some("response.content_part.added") => {
                let index = out_index(&value);
                if let Some(text) = value
                    .get("part")
                    .and_then(|p| p.get("text"))
                    .and_then(Value::as_str)
                    .filter(|s| !s.is_empty())
                {
                    self.ensure_text(index, &mut events);
                    if let Some(BlockState::Text { accum }) = self.blocks.get_mut(&index) {
                        accum.push_str(text);
                    }
                    events.push(CanonicalEvent::TextDelta {
                        index,
                        delta: text.to_string(),
                    });
                }
            }
            Some("response.output_text.delta") | Some("response.refusal.delta") => {
                let index = out_index(&value);
                let delta = value
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                self.ensure_text(index, &mut events);
                if let Some(BlockState::Text { accum }) = self.blocks.get_mut(&index) {
                    accum.push_str(&delta);
                }
                events.push(CanonicalEvent::TextDelta { index, delta });
            }
            Some("response.output_text.done") => {
                let index = out_index(&value);
                if let Some(full) = value.get("text").and_then(Value::as_str) {
                    match self.blocks.get_mut(&index) {
                        Some(BlockState::Text { accum }) => {
                            if let Some(suffix) = full.strip_prefix(accum.as_str()) {
                                if !suffix.is_empty() {
                                    let suffix = suffix.to_string();
                                    accum.push_str(&suffix);
                                    events.push(CanonicalEvent::TextDelta {
                                        index,
                                        delta: suffix,
                                    });
                                }
                            } else {
                                *accum = full.to_string();
                            }
                        }
                        _ => {
                            self.ensure_text(index, &mut events);
                            if let Some(BlockState::Text { accum }) = self.blocks.get_mut(&index) {
                                accum.push_str(full);
                            }
                            events.push(CanonicalEvent::TextDelta {
                                index,
                                delta: full.to_string(),
                            });
                        }
                    }
                }
            }
            Some("response.reasoning_summary_text.delta")
            | Some("response.reasoning_text.delta") => {
                let index = out_index(&value);
                let delta = value
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                self.ensure_thinking(index, &mut events);
                if let Some(BlockState::Thinking { accum }) = self.blocks.get_mut(&index) {
                    accum.push_str(&delta);
                }
                events.push(CanonicalEvent::ThinkingDelta { index, delta });
            }
            Some("response.function_call_arguments.delta") => {
                let index = out_index(&value);
                let delta = value
                    .get("delta")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string();
                if !self.blocks.contains_key(&index) {
                    self.saw_tool_call = true;
                    self.blocks.insert(
                        index,
                        BlockState::Tool {
                            call_id: None,
                            name: String::new(),
                            args: String::new(),
                        },
                    );
                    events.push(CanonicalEvent::ContentBlockStart {
                        index,
                        block: ContentBlock::ToolCall {
                            id: None,
                            name: String::new(),
                            arguments: Value::Null,
                            signature: None,
                        },
                    });
                }
                let mut out_call_id = None;
                if let Some(BlockState::Tool {
                    call_id: cid, args, ..
                }) = self.blocks.get_mut(&index)
                {
                    args.push_str(&delta);
                    out_call_id = cid.clone();
                }
                events.push(CanonicalEvent::ToolCallDelta {
                    index,
                    id: out_call_id,
                    name: None,
                    arguments_delta: delta,
                });
            }
            Some("response.function_call_arguments.done") => {
                let index = out_index(&value);
                if let Some(full) = value.get("arguments").and_then(Value::as_str) {
                    if let Some(BlockState::Tool { args, .. }) = self.blocks.get_mut(&index) {
                        if let Some(suffix) = full.strip_prefix(args.as_str()) {
                            if !suffix.is_empty() {
                                let suffix = suffix.to_string();
                                args.push_str(&suffix);
                                events.push(CanonicalEvent::ToolCallDelta {
                                    index,
                                    id: None,
                                    name: None,
                                    arguments_delta: suffix,
                                });
                            }
                        } else {
                            *args = full.to_string();
                        }
                    }
                }
            }
            Some("response.output_item.done") => {
                let index = out_index(&value);
                let item = value.get("item").cloned().unwrap_or(Value::Null);
                self.blocks.remove(&index);
                let blocks = output_item_to_blocks(&item);
                let block = if blocks.len() == 1 {
                    blocks.into_iter().next().expect("one block checked")
                } else {
                    ContentBlock::Other { raw: item }
                };
                if matches!(block, ContentBlock::ToolCall { .. }) {
                    self.saw_tool_call = true;
                }
                events.push(CanonicalEvent::ContentBlockStop {
                    index,
                    block: Some(block),
                });
            }
            Some("response.completed") | Some("response.incomplete") => {
                let response = value.get("response").cloned().unwrap_or(Value::Null);
                if let Some(usage) = response.get("usage").filter(|u| !u.is_null()) {
                    events.push(CanonicalEvent::Usage {
                        usage: usage_from_responses(usage),
                    });
                }
                self.close_all(&mut events);
                if !self.finish_emitted {
                    self.finish_emitted = true;
                    let is_incomplete =
                        value.get("type").and_then(Value::as_str) == Some("response.incomplete");
                    events.push(CanonicalEvent::Finish {
                        reason: if is_incomplete {
                            FinishReason::Length
                        } else if self.saw_tool_call {
                            FinishReason::ToolCalls
                        } else {
                            FinishReason::Stop
                        },
                    });
                }
            }
            Some("response.failed") => {
                let response = value.get("response").cloned().unwrap_or(Value::Null);
                let message = response
                    .get("error")
                    .and_then(|e| e.get("message"))
                    .and_then(Value::as_str)
                    .unwrap_or("response failed")
                    .to_string();
                self.error_emitted = true;
                events.push(CanonicalEvent::Error {
                    message,
                    kind: ErrorKind::Api,
                });
            }
            Some("error") => {
                self.error_emitted = true;
                events.push(CanonicalEvent::Error {
                    message: value
                        .get("message")
                        .and_then(Value::as_str)
                        .unwrap_or("stream error")
                        .to_string(),
                    kind: ErrorKind::Api,
                });
            }
            _ => {}
        }
        events
    }

    fn finish(&mut self) -> Vec<CanonicalEvent> {
        let mut events = Vec::new();
        self.close_all(&mut events);
        if !self.finish_emitted && !self.error_emitted {
            self.finish_emitted = true;
            events.push(CanonicalEvent::Finish {
                reason: FinishReason::Stop,
            });
        }
        events
    }
}

// ---------------------------------------------------------------------------
// Streaming: canonical events -> Responses SSE
// ---------------------------------------------------------------------------

enum OpenKind {
    Text {
        item_id: String,
        accum: String,
    },
    Thinking {
        item_id: String,
        accum: String,
        summary_part_open: bool,
    },
    Tool {
        item_id: String,
        call_id: String,
        name: String,
        args_accum: String,
        args_emitted: bool,
    },
    Other {
        raw: Value,
    },
}

pub struct ResponsesStreamRenderer {
    id: String,
    model: String,
    created: i64,
    seq: u64,
    created_emitted: bool,
    recorded_reason: Option<FinishReason>,
    pending_usage: Option<Usage>,
    errored: bool,
    open_blocks: BTreeMap<usize, OpenKind>,
    completed_items: BTreeMap<usize, Value>,
}

impl ResponsesStreamRenderer {
    pub fn new(model: &str) -> Self {
        let created = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0);
        Self {
            id: "resp_gateway".to_string(),
            model: model.to_string(),
            created,
            seq: 0,
            created_emitted: false,
            recorded_reason: None,
            pending_usage: None,
            errored: false,
            open_blocks: BTreeMap::new(),
            completed_items: BTreeMap::new(),
        }
    }

    fn emit(&mut self, out: &mut Vec<String>, name: &str, mut data: Value) {
        data["sequence_number"] = json!(self.seq);
        self.seq += 1;
        out.push(format!("event: {name}\ndata: {data}\n\n"));
    }

    fn response_obj(&self, status: &str) -> Value {
        json!({
            "id": self.id,
            "object": "response",
            "created_at": self.created,
            "model": self.model,
            "status": status,
            "output": [],
            "error": null,
            "incomplete_details": null,
        })
    }

    fn ensure_created(&mut self, out: &mut Vec<String>) {
        if !self.created_emitted {
            self.created_emitted = true;
            let created = self.response_obj("in_progress");
            self.emit(
                out,
                "response.created",
                json!({"type": "response.created", "response": created}),
            );
            let in_progress = self.response_obj("in_progress");
            self.emit(
                out,
                "response.in_progress",
                json!({"type": "response.in_progress", "response": in_progress}),
            );
        }
    }

    fn start_text(&mut self, index: usize, initial: &str, out: &mut Vec<String>) {
        if self.open_blocks.contains_key(&index) {
            return;
        }
        let item_id = format!("msg_{index}");
        self.open_blocks.insert(
            index,
            OpenKind::Text {
                item_id: item_id.clone(),
                accum: String::new(),
            },
        );
        self.emit(
            out,
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": index,
                "item": {"id": item_id, "type": "message", "status": "in_progress", "role": "assistant", "content": []},
            }),
        );
        self.emit(
            out,
            "response.content_part.added",
            json!({
                "type": "response.content_part.added",
                "item_id": item_id,
                "output_index": index,
                "content_index": 0,
                "part": {"type": "output_text", "text": "", "annotations": []},
            }),
        );
        if !initial.is_empty() {
            self.emit_text_delta(index, initial, out);
        }
    }

    fn emit_text_delta(&mut self, index: usize, delta: &str, out: &mut Vec<String>) {
        let item_id = match self.open_blocks.get_mut(&index) {
            Some(OpenKind::Text { item_id, accum }) => {
                accum.push_str(delta);
                item_id.clone()
            }
            _ => return,
        };
        self.emit(
            out,
            "response.output_text.delta",
            json!({
                "type": "response.output_text.delta",
                "item_id": item_id,
                "output_index": index,
                "content_index": 0,
                "delta": delta,
            }),
        );
    }

    fn start_thinking(&mut self, index: usize, initial: &str, out: &mut Vec<String>) {
        if self.open_blocks.contains_key(&index) {
            return;
        }
        let item_id = format!("rs_{index}");
        self.open_blocks.insert(
            index,
            OpenKind::Thinking {
                item_id: item_id.clone(),
                accum: String::new(),
                summary_part_open: false,
            },
        );
        self.emit(
            out,
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": index,
                "item": {"id": item_id, "type": "reasoning", "summary": []},
            }),
        );
        if !initial.is_empty() {
            self.emit_thinking_delta(index, initial, out);
        }
    }

    fn emit_thinking_delta(&mut self, index: usize, delta: &str, out: &mut Vec<String>) {
        let (item_id, need_part) = match self.open_blocks.get_mut(&index) {
            Some(OpenKind::Thinking {
                item_id,
                accum,
                summary_part_open,
            }) => {
                accum.push_str(delta);
                let need = !*summary_part_open;
                *summary_part_open = true;
                (item_id.clone(), need)
            }
            _ => return,
        };
        if need_part {
            self.emit(
                out,
                "response.reasoning_summary_part.added",
                json!({
                    "type": "response.reasoning_summary_part.added",
                    "item_id": item_id,
                    "output_index": index,
                    "summary_index": 0,
                    "part": {"type": "summary_text", "text": ""},
                }),
            );
        }
        self.emit(
            out,
            "response.reasoning_summary_text.delta",
            json!({
                "type": "response.reasoning_summary_text.delta",
                "item_id": item_id,
                "output_index": index,
                "summary_index": 0,
                "delta": delta,
            }),
        );
    }

    fn start_tool(&mut self, index: usize, call_id: &str, name: &str, out: &mut Vec<String>) {
        if self.open_blocks.contains_key(&index) {
            return;
        }
        let item_id = format!("fc_{call_id}");
        self.open_blocks.insert(
            index,
            OpenKind::Tool {
                item_id: item_id.clone(),
                call_id: call_id.to_string(),
                name: name.to_string(),
                args_accum: String::new(),
                args_emitted: false,
            },
        );
        self.emit(
            out,
            "response.output_item.added",
            json!({
                "type": "response.output_item.added",
                "output_index": index,
                "item": {"id": item_id, "type": "function_call", "call_id": call_id, "name": name, "arguments": "", "status": "in_progress"},
            }),
        );
    }

    fn emit_tool_delta(&mut self, index: usize, delta: &str, out: &mut Vec<String>) {
        let (item_id, call_id) = match self.open_blocks.get_mut(&index) {
            Some(OpenKind::Tool {
                item_id,
                call_id,
                args_accum,
                args_emitted,
                ..
            }) => {
                args_accum.push_str(delta);
                *args_emitted = true;
                (item_id.clone(), call_id.clone())
            }
            _ => return,
        };
        self.emit(
            out,
            "response.function_call_arguments.delta",
            json!({
                "type": "response.function_call_arguments.delta",
                "item_id": item_id,
                "output_index": index,
                "call_id": call_id,
                "delta": delta,
            }),
        );
    }

    fn close_block(
        &mut self,
        index: usize,
        snapshot: Option<&ContentBlock>,
        out: &mut Vec<String>,
    ) {
        let Some(kind) = self.open_blocks.remove(&index) else {
            return;
        };
        match kind {
            OpenKind::Text { item_id, accum } => {
                let full = if accum.is_empty() {
                    match snapshot {
                        Some(ContentBlock::Text { text }) => text.clone(),
                        _ => accum,
                    }
                } else {
                    accum
                };
                self.emit(
                    out,
                    "response.output_text.done",
                    json!({"type": "response.output_text.done", "item_id": item_id, "output_index": index, "content_index": 0, "text": full}),
                );
                self.emit(
                    out,
                    "response.content_part.done",
                    json!({"type": "response.content_part.done", "item_id": item_id, "output_index": index, "content_index": 0, "part": {"type": "output_text", "text": full, "annotations": []}}),
                );
                let item = json!({
                    "id": item_id, "type": "message", "status": "completed", "role": "assistant",
                    "content": [{"type": "output_text", "text": full, "annotations": []}],
                });
                self.emit(
                    out,
                    "response.output_item.done",
                    json!({"type": "response.output_item.done", "output_index": index, "item": item.clone()}),
                );
                self.completed_items.insert(index, item);
            }
            OpenKind::Thinking {
                item_id,
                accum,
                summary_part_open,
            } => {
                let full = if accum.is_empty() {
                    match snapshot {
                        Some(ContentBlock::Thinking { text, .. }) => text.clone(),
                        _ => accum,
                    }
                } else {
                    accum
                };
                if summary_part_open {
                    self.emit(
                        out,
                        "response.reasoning_summary_text.done",
                        json!({"type": "response.reasoning_summary_text.done", "item_id": item_id, "output_index": index, "summary_index": 0, "text": full}),
                    );
                    self.emit(
                        out,
                        "response.reasoning_summary_part.done",
                        json!({"type": "response.reasoning_summary_part.done", "item_id": item_id, "output_index": index, "summary_index": 0, "part": {"type": "summary_text", "text": full}}),
                    );
                }
                let mut item = json!({
                    "id": item_id, "type": "reasoning",
                    "summary": if full.is_empty() { json!([]) } else { json!([{"type": "summary_text", "text": full}]) },
                });
                let snapshot_enc = match snapshot {
                    Some(ContentBlock::Thinking { raw, .. }) => raw
                        .as_ref()
                        .and_then(|r| r.get("encrypted_content"))
                        .cloned(),
                    _ => None,
                };
                if let Some(enc) = snapshot_enc {
                    item["encrypted_content"] = enc;
                }
                self.emit(
                    out,
                    "response.output_item.done",
                    json!({"type": "response.output_item.done", "output_index": index, "item": item.clone()}),
                );
                self.completed_items.insert(index, item);
            }
            OpenKind::Tool {
                item_id,
                call_id,
                name,
                mut args_accum,
                args_emitted,
            } => {
                if !args_emitted {
                    if args_accum.is_empty() {
                        if let Some(ContentBlock::ToolCall { arguments, .. }) = snapshot {
                            args_accum = arguments_to_string(arguments);
                        }
                    }
                    if !args_accum.is_empty() && args_accum != "{}" {
                        self.emit(
                            out,
                            "response.function_call_arguments.delta",
                            json!({"type": "response.function_call_arguments.delta", "item_id": item_id, "output_index": index, "call_id": call_id, "delta": args_accum.clone()}),
                        );
                    }
                }
                if args_accum.is_empty() {
                    args_accum = "{}".to_string();
                }
                self.emit(
                    out,
                    "response.function_call_arguments.done",
                    json!({"type": "response.function_call_arguments.done", "item_id": item_id, "output_index": index, "call_id": call_id, "arguments": args_accum.clone()}),
                );
                let item = json!({
                    "id": item_id, "type": "function_call", "call_id": call_id, "name": name,
                    "arguments": args_accum, "status": "completed",
                });
                self.emit(
                    out,
                    "response.output_item.done",
                    json!({"type": "response.output_item.done", "output_index": index, "item": item.clone()}),
                );
                self.completed_items.insert(index, item);
            }
            OpenKind::Other { raw } => {
                let item = match snapshot {
                    Some(ContentBlock::Other { raw }) => raw.clone(),
                    _ => raw,
                };
                self.emit(
                    out,
                    "response.output_item.done",
                    json!({"type": "response.output_item.done", "output_index": index, "item": item.clone()}),
                );
                self.completed_items.insert(index, item);
            }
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
                self.ensure_created(&mut out);
            }
            CanonicalEvent::ContentBlockStart { index, block } => {
                self.ensure_created(&mut out);
                match block {
                    ContentBlock::Text { text } => {
                        let text = text.clone();
                        self.start_text(*index, &text, &mut out);
                    }
                    ContentBlock::Thinking { text, .. } => {
                        let text = text.clone();
                        self.start_thinking(*index, &text, &mut out);
                    }
                    ContentBlock::ToolCall {
                        id,
                        name,
                        arguments,
                        ..
                    } => {
                        let call_id = id.clone().unwrap_or_else(|| format!("call_{index}"));
                        self.start_tool(*index, &call_id, name, &mut out);
                        let nonempty = match arguments {
                            Value::Object(map) => !map.is_empty(),
                            Value::Null => false,
                            _ => true,
                        };
                        if nonempty {
                            let delta = arguments_to_string(arguments);
                            self.emit_tool_delta(*index, &delta, &mut out);
                        }
                    }
                    ContentBlock::Other { raw } => {
                        if !self.open_blocks.contains_key(index) {
                            self.open_blocks
                                .insert(*index, OpenKind::Other { raw: raw.clone() });
                            self.emit(
                                &mut out,
                                "response.output_item.added",
                                json!({"type": "response.output_item.added", "output_index": index, "item": raw}),
                            );
                        }
                    }
                    ContentBlock::Image { .. } | ContentBlock::ToolResult { .. } => {
                        self.start_text(*index, "", &mut out);
                    }
                }
            }
            CanonicalEvent::TextDelta { index, delta } => {
                self.ensure_created(&mut out);
                if !self.open_blocks.contains_key(index) {
                    self.start_text(*index, "", &mut out);
                }
                let delta = delta.clone();
                self.emit_text_delta(*index, &delta, &mut out);
            }
            CanonicalEvent::ThinkingDelta { index, delta } => {
                self.ensure_created(&mut out);
                if !self.open_blocks.contains_key(index) {
                    self.start_thinking(*index, "", &mut out);
                }
                let delta = delta.clone();
                self.emit_thinking_delta(*index, &delta, &mut out);
            }
            CanonicalEvent::ToolCallDelta {
                index,
                id,
                name,
                arguments_delta,
            } => {
                self.ensure_created(&mut out);
                if !self.open_blocks.contains_key(index) {
                    let call_id = id.clone().unwrap_or_else(|| format!("call_{index}"));
                    self.start_tool(
                        *index,
                        &call_id,
                        name.as_deref().unwrap_or_default(),
                        &mut out,
                    );
                }
                let delta = arguments_delta.clone();
                self.emit_tool_delta(*index, &delta, &mut out);
            }
            CanonicalEvent::ContentBlockStop { index, block } => {
                self.close_block(*index, block.as_ref(), &mut out);
            }
            CanonicalEvent::Usage { usage } => {
                self.pending_usage = Some(usage.clone());
            }
            CanonicalEvent::Finish { reason } => {
                // Deferred to finish() so a late Usage event still lands in
                // the terminal response object.
                self.recorded_reason = Some(reason.clone());
            }
            CanonicalEvent::Error { message, .. } => {
                self.errored = true;
                self.emit(
                    &mut out,
                    "error",
                    json!({"type": "error", "code": "api_error", "message": message, "param": null}),
                );
            }
        }
        out
    }

    pub fn finish(&mut self) -> Vec<String> {
        if self.errored {
            return Vec::new();
        }
        let mut out = Vec::new();
        self.ensure_created(&mut out);
        let open: Vec<usize> = self.open_blocks.keys().copied().collect();
        for index in open {
            self.close_block(index, None, &mut out);
        }
        let incomplete = matches!(self.recorded_reason, Some(FinishReason::Length));
        let mut response = self.response_obj(if incomplete {
            "incomplete"
        } else {
            "completed"
        });
        response["output"] = Value::Array(
            self.completed_items
                .iter()
                .map(|(_, item)| item.clone())
                .collect(),
        );
        if incomplete {
            response["incomplete_details"] = json!({"reason": "max_output_tokens"});
        }
        if let Some(usage) = &self.pending_usage {
            response["usage"] = usage_to_responses(usage);
        }
        let event_name = if incomplete {
            "response.incomplete"
        } else {
            "response.completed"
        };
        self.emit(
            &mut out,
            event_name,
            json!({"type": event_name, "response": response}),
        );
        out
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Map;

    use super::*;

    #[test]
    fn parse_request_maps_items_tools_and_formats() {
        let req = parse_request(json!({
            "model": "gpt-4o-mini",
            "instructions": "Be helpful.",
            "input": [
                {"type": "reasoning", "id": "rs_1", "encrypted_content": "enc_abc", "summary": [{"type": "summary_text", "text": "Thinking..."}]},
                {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "Weather?"}]},
                {"type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"SF\"}"},
                {"type": "function_call_output", "call_id": "call_1", "output": "Sunny"}
            ],
            "tools": [
                {"type": "function", "name": "get_weather", "parameters": {"type": "object"}, "strict": true},
                {"type": "web_search_preview"}
            ],
            "reasoning": {"effort": "medium", "summary": "auto"},
            "text": {"format": {"type": "json_schema", "name": "weather_report", "strict": true, "schema": {"type": "object"}}},
            "previous_response_id": "resp_old",
            "store": false
        }));
        assert_eq!(req.system.as_deref(), Some("Be helpful."));
        assert!(matches!(
            &req.messages[0].content[0],
            ContentBlock::Thinking { text, raw, .. } if text == "Thinking..."
                && raw.as_ref().and_then(|r| r.get("encrypted_content")).and_then(Value::as_str) == Some("enc_abc")
        ));
        assert!(matches!(
            &req.messages[3].content[0],
            ContentBlock::ToolResult { tool_call_id, .. } if tool_call_id.as_deref() == Some("call_1")
        ));
        assert_eq!(req.tools.len(), 2);
        assert!(matches!(req.tools[1].kind, ToolKind::BuiltIn { .. }));
        assert_eq!(
            req.reasoning.expect("reasoning").effort,
            Some(ReasoningEffort::Medium)
        );
        assert!(matches!(
            req.text_format,
            Some(TextFormat::JsonSchema { .. })
        ));
        assert!(
            !req.extra.contains_key("previous_response_id"),
            "stateful fields must not leak into extra"
        );
    }

    #[test]
    fn render_request_maps_canonical_to_items() {
        let req = CanonicalRequest {
            model: "gpt-4o-mini".to_string(),
            system: Some("Be helpful.".to_string()),
            messages: vec![
                Message {
                    role: Role::Assistant,
                    content: vec![
                        ContentBlock::Thinking {
                            text: "Thinking...".to_string(),
                            signature: None,
                            raw: Some(json!({"encrypted_content": "enc_abc"})),
                        },
                        ContentBlock::ToolCall {
                            id: Some("call_1".to_string()),
                            name: "get_weather".to_string(),
                            arguments: json!({"city": "SF"}),
                            signature: None,
                        },
                    ],
                    name: None,
                    extra: Map::new(),
                },
                Message {
                    role: Role::User,
                    content: vec![ContentBlock::Text {
                        text: "hi".to_string(),
                    }],
                    name: None,
                    extra: Map::new(),
                },
            ],
            tools: vec![],
            tool_choice: None,
            parallel_tool_calls: None,
            temperature: None,
            top_p: None,
            top_k: None,
            max_tokens: Some(1024),
            stop: vec![],
            stream: false,
            reasoning: Some(ReasoningConfig {
                effort: Some(ReasoningEffort::High),
                budget_tokens: None,
                summary: None,
            }),
            text_format: None,
            extra: Map::new(),
        };
        let rendered = render_request(&req);
        assert_eq!(rendered["instructions"], "Be helpful.");
        assert_eq!(rendered["store"], false);
        assert_eq!(rendered["input"][0]["type"], "reasoning");
        assert_eq!(rendered["input"][0]["encrypted_content"], "enc_abc");
        assert_eq!(rendered["input"][1]["type"], "function_call");
        assert_eq!(rendered["input"][1]["arguments"], "{\"city\":\"SF\"}");
        assert_eq!(rendered["input"][2]["role"], "user");
        assert_eq!(rendered["reasoning"]["effort"], "high");
        assert_eq!(rendered["max_output_tokens"], 1024);
    }

    #[test]
    fn parse_and_render_response_preserve_reasoning_and_tool_call() {
        let parsed = parse_response(&json!({
            "id": "resp_1",
            "model": "gpt-4o-mini",
            "status": "completed",
            "output": [
                {"id": "rs_1", "type": "reasoning", "summary": [{"type": "summary_text", "text": "Thinking..."}], "encrypted_content": "enc_abc"},
                {"id": "fc_1", "type": "function_call", "call_id": "call_1", "name": "get_weather", "arguments": "{\"city\":\"SF\"}", "status": "completed"}
            ],
            "usage": {"input_tokens": 25, "output_tokens": 14, "total_tokens": 39, "input_tokens_details": {"cached_tokens": 0}, "output_tokens_details": {"reasoning_tokens": 4}}
        }));
        assert_eq!(parsed.finish_reason, Some(FinishReason::ToolCalls));
        assert_eq!(
            parsed.usage.as_ref().expect("usage").reasoning_tokens,
            Some(4)
        );

        let rendered = render_response(&parsed, "fallback", 1700000000);
        assert_eq!(rendered["output"][0]["encrypted_content"], "enc_abc");
        assert_eq!(rendered["output"][1]["call_id"], "call_1");
        assert_eq!(rendered["usage"]["total_tokens"], 39);
        assert_eq!(rendered["status"], "completed");
    }

    #[test]
    fn stream_parser_and_renderer_roundtrip() {
        let fixture = include_str!("../../tests/fixtures/openai_responses_stream.sse");
        let mut parser = ResponsesStreamParser::new();
        let mut events = Vec::new();
        for line in fixture.lines() {
            events.extend(parser.feed_line(line));
        }
        events.extend(parser.finish());
        assert!(
            events
                .iter()
                .any(|e| matches!(e, CanonicalEvent::ThinkingDelta { .. }))
        );
        assert!(
            events
                .iter()
                .any(|e| matches!(e, CanonicalEvent::TextDelta { .. }))
        );
        assert!(events.iter().any(|e| matches!(
            e,
            CanonicalEvent::Finish {
                reason: FinishReason::Stop
            }
        )));

        let mut renderer = ResponsesStreamRenderer::new("gpt-4o-mini");
        let mut out = String::new();
        for event in &events {
            for line in renderer.feed(event) {
                out.push_str(&line);
            }
        }
        for line in renderer.finish() {
            out.push_str(&line);
        }
        assert!(out.starts_with("event: response.created"), "{out}");
        assert!(out.contains("response.output_text.delta"), "{out}");
        assert!(
            out.contains("response.reasoning_summary_text.delta"),
            "{out}"
        );
        assert!(out.contains("response.completed"), "{out}");
        assert!(out.contains("\"total_tokens\":35"), "{out}");
        let created_pos = out.find("response.created").expect("created");
        let delta_pos = out.find("response.output_text.delta").expect("delta");
        let done_pos = out.rfind("response.completed").expect("completed");
        assert!(
            created_pos < delta_pos && delta_pos < done_pos,
            "event order"
        );
    }
}
