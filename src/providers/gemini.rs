use std::collections::HashMap;

use serde_json::{Map, Value, json};

use crate::{canonical::*, config::AppState};

// ---------------------------------------------------------------------------
// HTTP transport
// ---------------------------------------------------------------------------

pub async fn create_content(
    state: &AppState,
    model: &str,
    body: Value,
    stream: bool,
) -> Result<reqwest::Response, reqwest::Error> {
    // The model is interpolated verbatim: group proxies expose names like
    // `auto/hy4flash-free` whose slash is path structure, not data.
    let action = if stream {
        "streamGenerateContent?alt=sse"
    } else {
        "generateContent"
    };
    let url = format!("{}/models/{model}:{action}", state.config.gemini_base_url);
    let mut request = state.http.post(url);
    if let Some(key) = &state.config.gemini_api_key {
        request = request.header("x-goog-api-key", key);
    }
    request.json(&body).send().await
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn str_field(obj: &Value, key: &str) -> Option<String> {
    obj.get(key).and_then(Value::as_str).map(str::to_string)
}

/// Gemini's Schema subset rejects some JSON-Schema keys; strip the known
/// unsupported ones recursively instead of failing the request upstream.
fn clean_schema(v: &Value) -> Value {
    match v {
        Value::Object(map) => Value::Object(
            map.iter()
                .filter(|(k, _)| !matches!(k.as_str(), "additionalProperties" | "strict"))
                .map(|(k, val)| (k.clone(), clean_schema(val)))
                .collect(),
        ),
        Value::Array(arr) => Value::Array(arr.iter().map(clean_schema).collect()),
        other => other.clone(),
    }
}

fn finish_from_gemini(s: &str) -> FinishReason {
    match s {
        "STOP" => FinishReason::Stop,
        "MAX_TOKENS" => FinishReason::Length,
        "SAFETY" | "RECITATION" | "PROHIBITED_CONTENT" | "BLOCKLIST" | "SPII" => {
            FinishReason::ContentFilter
        }
        other => FinishReason::Other {
            reason: other.to_string(),
        },
    }
}

fn usage_from_gemini(v: &Value) -> Usage {
    let cached = v
        .get("cachedContentTokenCount")
        .or_else(|| v.get("cachedTokenCount"))
        .and_then(Value::as_u64);
    let thoughts = v.get("thoughtsTokenCount").and_then(Value::as_u64);
    let candidates = v
        .get("candidatesTokenCount")
        .and_then(Value::as_u64)
        .unwrap_or(0);
    Usage {
        prompt_tokens: v
            .get("promptTokenCount")
            .and_then(Value::as_u64)
            .unwrap_or(0) as u32,
        // Canonical completion_tokens includes reasoning tokens (OpenAI
        // semantics); Gemini reports candidates and thoughts separately.
        completion_tokens: (candidates + thoughts.unwrap_or(0)) as u32,
        cached_tokens: cached.map(|n| n as u32),
        reasoning_tokens: thoughts.map(|n| n as u32),
    }
}

fn thought_signature_of(part: &Value) -> Option<String> {
    part.get("thoughtSignature")
        .and_then(Value::as_str)
        .map(str::to_string)
}

fn result_text(response: &Value) -> String {
    match response {
        Value::Object(map) if map.len() == 1 => match map.get("result") {
            Some(Value::String(s)) => s.clone(),
            Some(other) => serde_json::to_string(other).unwrap_or_default(),
            None => serde_json::to_string(response).unwrap_or_default(),
        },
        Value::String(s) => s.clone(),
        other => serde_json::to_string(other).unwrap_or_default(),
    }
}

fn part_to_block(part: &Value) -> Option<ContentBlock> {
    if let Some(text) = part.get("text").and_then(Value::as_str) {
        if part.get("thought").and_then(Value::as_bool) == Some(true) {
            let raw = thought_signature_of(part).map(|s| json!({"thoughtSignature": s}));
            return Some(ContentBlock::Thinking {
                text: text.to_string(),
                signature: None,
                raw,
            });
        }
        return Some(ContentBlock::Text {
            text: text.to_string(),
        });
    }
    if let Some(call) = part.get("functionCall") {
        let mut function_call = json!({
            "name": call.get("name").and_then(Value::as_str).unwrap_or_default(),
            "args": call.get("args").cloned().unwrap_or_else(|| json!({})),
        });
        if let Some(id) = call.get("id").and_then(Value::as_str) {
            function_call["id"] = json!(id);
        }
        return Some(ContentBlock::ToolCall {
            id: call.get("id").and_then(Value::as_str).map(str::to_string),
            name: call
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or_default()
                .to_string(),
            arguments: call.get("args").cloned().unwrap_or_else(|| json!({})),
            signature: thought_signature_of(part),
        });
    }
    if let Some(response) = part.get("functionResponse") {
        return Some(ContentBlock::ToolResult {
            tool_call_id: None,
            name: response
                .get("name")
                .and_then(Value::as_str)
                .map(str::to_string),
            content: vec![ContentBlock::Text {
                text: result_text(response.get("response").unwrap_or(&Value::Null)),
            }],
        });
    }
    if let Some(inline) = part.get("inlineData") {
        return Some(ContentBlock::Image {
            source: ImageSource::Base64 {
                media_type: inline
                    .get("mimeType")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                data: inline
                    .get("data")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
            },
        });
    }
    if let Some(file_data) = part.get("fileData") {
        return Some(ContentBlock::Image {
            source: ImageSource::Url {
                url: file_data
                    .get("fileUri")
                    .and_then(Value::as_str)
                    .unwrap_or_default()
                    .to_string(),
                detail: None,
            },
        });
    }
    if part.is_object() {
        return Some(ContentBlock::Other { raw: part.clone() });
    }
    None
}

fn parse_parts(parts: &Value) -> Vec<ContentBlock> {
    match parts {
        Value::Array(arr) => arr.iter().filter_map(part_to_block).collect(),
        _ => vec![],
    }
}

// ---------------------------------------------------------------------------
// Request: canonical -> Gemini generateContent JSON
// (Whitelist rendering only: canonical `extra` is intentionally not merged,
// as fields from other dialects would be rejected upstream.)
// ---------------------------------------------------------------------------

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

fn blocks_to_parts(blocks: &[ContentBlock], tool_names: &HashMap<String, String>) -> Vec<Value> {
    let mut parts = Vec::new();
    for block in blocks {
        match block {
            ContentBlock::Text { text } => parts.push(json!({"text": text})),
            ContentBlock::Image { source } => match source {
                ImageSource::Url { url, .. } => {
                    parts.push(json!({"fileData": {"fileUri": url}}));
                }
                ImageSource::Base64 { media_type, data } => {
                    parts.push(json!({
                        "inlineData": {"mimeType": media_type, "data": data}
                    }));
                }
            },
            ContentBlock::Thinking { text, raw, .. } => {
                let signature = raw
                    .as_ref()
                    .and_then(|r| r.get("thoughtSignature"))
                    .and_then(Value::as_str);
                if !text.is_empty() || signature.is_some() {
                    let mut part = json!({"thought": true, "text": text});
                    if let Some(signature) = signature {
                        part["thoughtSignature"] = json!(signature);
                    }
                    parts.push(part);
                }
            }
            ContentBlock::ToolCall {
                id,
                name,
                arguments,
                signature,
            } => {
                let args = match arguments {
                    Value::Object(_) => arguments.clone(),
                    Value::Null => json!({}),
                    other => json!({"value": other}),
                };
                let mut function_call = json!({"name": name, "args": args});
                if let Some(id) = id {
                    function_call["id"] = json!(id);
                }
                let mut part = json!({"functionCall": function_call});
                if let Some(signature) = signature {
                    part["thoughtSignature"] = json!(signature);
                }
                parts.push(part);
            }
            ContentBlock::ToolResult {
                tool_call_id,
                name,
                content,
            } => {
                let resolved_name = name
                    .clone()
                    .or_else(|| {
                        tool_call_id
                            .as_ref()
                            .and_then(|id| tool_names.get(id).cloned())
                    })
                    .or_else(|| tool_call_id.clone())
                    .unwrap_or_default();
                let text = text_join(content);
                let response = match serde_json::from_str::<Value>(&text) {
                    Ok(Value::Object(map)) => Value::Object(map),
                    _ => json!({"result": text}),
                };
                parts.push(json!({
                    "functionResponse": {"name": resolved_name, "response": response}
                }));
            }
            ContentBlock::Other { raw } => parts.push(raw.clone()),
        }
    }
    parts
}

pub fn render_request(req: &CanonicalRequest) -> Value {
    let mut obj = Map::new();

    if let Some(system) = &req.system {
        if !system.is_empty() {
            obj.insert(
                "systemInstruction".to_string(),
                json!({"parts": [{"text": system}]}),
            );
        }
    }

    let mut tool_names: HashMap<String, String> = HashMap::new();
    for msg in &req.messages {
        for block in &msg.content {
            if let ContentBlock::ToolCall {
                id: Some(id), name, ..
            } = block
            {
                tool_names.insert(id.clone(), name.clone());
            }
        }
    }

    let mut contents: Vec<Value> = Vec::new();
    for msg in &req.messages {
        let role = match msg.role {
            Role::User | Role::Tool => "user",
            Role::Assistant => "model",
        };
        let parts = blocks_to_parts(&msg.content, &tool_names);
        if parts.is_empty() {
            continue;
        }
        contents.push(json!({"role": role, "parts": parts}));
    }
    obj.insert("contents".to_string(), Value::Array(contents));

    let declarations: Vec<Value> = req
        .tools
        .iter()
        .filter_map(|tool| match &tool.kind {
            ToolKind::Function => {
                let mut decl = json!({"name": tool.name.clone().unwrap_or_default()});
                if let Some(description) = &tool.description {
                    decl["description"] = json!(description);
                }
                if let Some(parameters) = &tool.parameters {
                    decl["parameters"] = clean_schema(parameters);
                }
                Some(decl)
            }
            ToolKind::BuiltIn { .. } => None,
        })
        .collect();
    if !declarations.is_empty() {
        obj.insert(
            "tools".to_string(),
            json!([{"functionDeclarations": declarations}]),
        );
    }

    if let Some(choice) = &req.tool_choice {
        let mut config = json!({
            "mode": match choice {
                ToolChoice::Auto => "AUTO",
                ToolChoice::None => "NONE",
                ToolChoice::Required | ToolChoice::Specific { .. } => "ANY",
            }
        });
        if let ToolChoice::Specific { name } = choice {
            config["allowedFunctionNames"] = json!([name]);
        }
        obj.insert(
            "toolConfig".to_string(),
            json!({"functionCallingConfig": config}),
        );
    }

    let mut generation = Map::new();
    if let Some(temperature) = req.temperature {
        generation.insert("temperature".to_string(), json!(temperature));
    }
    if let Some(top_p) = req.top_p {
        generation.insert("topP".to_string(), json!(top_p));
    }
    if let Some(top_k) = req.top_k {
        generation.insert("topK".to_string(), json!(top_k));
    }
    if let Some(max_tokens) = req.max_tokens {
        generation.insert("maxOutputTokens".to_string(), json!(max_tokens));
    }
    if !req.stop.is_empty() {
        generation.insert("stopSequences".to_string(), json!(req.stop));
    }
    if let Some(budget) = req.reasoning.as_ref().and_then(|r| r.budget_tokens) {
        generation.insert(
            "thinkingConfig".to_string(),
            json!({"thinkingBudget": budget, "includeThoughts": true}),
        );
    }
    match &req.text_format {
        Some(TextFormat::JsonObject) => {
            generation.insert("responseMimeType".to_string(), json!("application/json"));
        }
        Some(TextFormat::JsonSchema { schema, .. }) => {
            generation.insert("responseMimeType".to_string(), json!("application/json"));
            generation.insert("responseSchema".to_string(), clean_schema(schema));
        }
        _ => {}
    }
    if !generation.is_empty() {
        obj.insert("generationConfig".to_string(), Value::Object(generation));
    }

    Value::Object(obj)
}

// ---------------------------------------------------------------------------
// Response: Gemini generateContent JSON -> canonical
// ---------------------------------------------------------------------------

pub fn parse_response(body: &Value) -> CanonicalResponse {
    let candidate = body
        .get("candidates")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .cloned()
        .unwrap_or(Value::Null);
    let content = parse_parts(
        candidate
            .get("content")
            .and_then(|c| c.get("parts"))
            .unwrap_or(&Value::Null),
    );
    let finish_reason = if content
        .iter()
        .any(|b| matches!(b, ContentBlock::ToolCall { .. }))
    {
        Some(FinishReason::ToolCalls)
    } else {
        candidate
            .get("finishReason")
            .and_then(Value::as_str)
            .map(finish_from_gemini)
    };

    CanonicalResponse {
        id: str_field(body, "responseId"),
        model: str_field(body, "modelVersion"),
        content,
        finish_reason,
        usage: body
            .get("usageMetadata")
            .filter(|u| !u.is_null())
            .map(usage_from_gemini),
    }
}

// ---------------------------------------------------------------------------
// Streaming: Gemini SSE (data: JSON chunks) -> canonical events
// ---------------------------------------------------------------------------

#[derive(Default)]
pub struct GeminiStreamParser {
    started: bool,
    finish_emitted: bool,
    next_index: usize,
    text_block: Option<usize>,
    text_accum: String,
    thinking_block: Option<usize>,
    thinking_accum: String,
    saw_tool_call: bool,
}

impl GeminiStreamParser {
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

    fn close_all(&mut self, events: &mut Vec<CanonicalEvent>) {
        self.close_thinking(events);
        self.close_text(events);
    }

    fn ensure_thinking(&mut self, events: &mut Vec<CanonicalEvent>) -> usize {
        if self.thinking_block.is_none() {
            self.close_text(events);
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
        self.thinking_block.expect("thinking block just ensured")
    }

    fn ensure_text(&mut self, events: &mut Vec<CanonicalEvent>) -> usize {
        if self.text_block.is_none() {
            self.close_thinking(events);
            let index = self.alloc();
            self.text_block = Some(index);
            events.push(CanonicalEvent::ContentBlockStart {
                index,
                block: ContentBlock::Text {
                    text: String::new(),
                },
            });
        }
        self.text_block.expect("text block just ensured")
    }
}

impl StreamParser for GeminiStreamParser {
    fn feed_line(&mut self, line: &str) -> Vec<CanonicalEvent> {
        let Some(payload) = line.strip_prefix("data:") else {
            return Vec::new();
        };
        let payload = payload.trim();
        if payload.is_empty() {
            return Vec::new();
        }
        let Ok(value) = serde_json::from_str::<Value>(payload) else {
            return Vec::new();
        };

        let mut events = Vec::new();
        if !self.started {
            self.started = true;
            events.push(CanonicalEvent::MessageStart {
                id: str_field(&value, "responseId"),
                model: str_field(&value, "modelVersion"),
            });
        }

        let candidate = value
            .get("candidates")
            .and_then(Value::as_array)
            .and_then(|arr| arr.first())
            .cloned();
        if let Some(candidate) = candidate {
            if let Some(parts) = candidate
                .get("content")
                .and_then(|c| c.get("parts"))
                .and_then(Value::as_array)
            {
                for part in parts.clone() {
                    let thought = part.get("thought").and_then(Value::as_bool) == Some(true);
                    if let Some(text) = part.get("text").and_then(Value::as_str) {
                        if thought {
                            let index = self.ensure_thinking(&mut events);
                            self.thinking_accum.push_str(text);
                            events.push(CanonicalEvent::ThinkingDelta {
                                index,
                                delta: text.to_string(),
                            });
                        } else {
                            let index = self.ensure_text(&mut events);
                            self.text_accum.push_str(text);
                            events.push(CanonicalEvent::TextDelta {
                                index,
                                delta: text.to_string(),
                            });
                        }
                        continue;
                    }
                    match part_to_block(&part) {
                        Some(block @ ContentBlock::ToolCall { .. }) => {
                            self.close_all(&mut events);
                            self.saw_tool_call = true;
                            let index = self.alloc();
                            events.push(CanonicalEvent::ContentBlockStart {
                                index,
                                block: block.clone(),
                            });
                            events.push(CanonicalEvent::ContentBlockStop {
                                index,
                                block: Some(block),
                            });
                        }
                        Some(block) => {
                            self.close_all(&mut events);
                            let index = self.alloc();
                            events.push(CanonicalEvent::ContentBlockStart {
                                index,
                                block: block.clone(),
                            });
                            events.push(CanonicalEvent::ContentBlockStop {
                                index,
                                block: Some(block),
                            });
                        }
                        None => {}
                    }
                }
            }

            if let Some(finish) = candidate.get("finishReason").and_then(Value::as_str) {
                self.close_all(&mut events);
                if !self.finish_emitted {
                    self.finish_emitted = true;
                    let reason = if self.saw_tool_call && finish == "STOP" {
                        FinishReason::ToolCalls
                    } else {
                        finish_from_gemini(finish)
                    };
                    events.push(CanonicalEvent::Finish { reason });
                }
            }
        }

        if let Some(usage) = value.get("usageMetadata").filter(|u| !u.is_null()) {
            events.push(CanonicalEvent::Usage {
                usage: usage_from_gemini(usage),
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
// Request: Gemini generateContent JSON -> canonical (inbound)
// ---------------------------------------------------------------------------

pub fn parse_request(body: Value, model: &str) -> CanonicalRequest {
    let obj = body.as_object().cloned().unwrap_or_default();

    let system = obj
        .get("systemInstruction")
        .and_then(|s| s.get("parts"))
        .map(|parts| {
            parse_parts(parts)
                .iter()
                .filter_map(|b| match b {
                    ContentBlock::Text { text } => Some(text.clone()),
                    _ => None,
                })
                .collect::<Vec<_>>()
                .join("")
        })
        .filter(|s| !s.is_empty());

    let messages = obj
        .get("contents")
        .and_then(Value::as_array)
        .map(|list| {
            list.iter()
                .map(|raw| {
                    let content = parse_parts(raw.get("parts").unwrap_or(&Value::Null));
                    let role = if raw.get("role").and_then(Value::as_str) == Some("model") {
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
                    Message {
                        role,
                        content,
                        name: None,
                        extra: Map::new(),
                    }
                })
                .collect()
        })
        .unwrap_or_default();

    let tools = obj
        .get("tools")
        .and_then(Value::as_array)
        .map(|list| {
            let mut out = Vec::new();
            for entry in list {
                if let Some(decls) = entry.get("functionDeclarations").and_then(Value::as_array) {
                    for decl in decls {
                        out.push(ToolDef {
                            kind: ToolKind::Function,
                            name: str_field(decl, "name"),
                            description: str_field(decl, "description"),
                            parameters: decl.get("parameters").cloned(),
                            strict: None,
                            config: None,
                        });
                    }
                } else if let Some(keys) = entry.as_object() {
                    let kind_name = keys.keys().next().cloned().unwrap_or_default();
                    out.push(ToolDef {
                        kind: ToolKind::BuiltIn { name: kind_name },
                        name: None,
                        description: None,
                        parameters: None,
                        strict: None,
                        config: Some(entry.clone()),
                    });
                }
            }
            out
        })
        .unwrap_or_default();

    let generation = obj.get("generationConfig").cloned().unwrap_or(Value::Null);
    let tool_choice = obj.get("toolConfig").and_then(|c| {
        c.get("functionCallingConfig").map(|config| {
            let allowed: Vec<String> = config
                .get("allowedFunctionNames")
                .and_then(Value::as_array)
                .map(|arr| {
                    arr.iter()
                        .filter_map(Value::as_str)
                        .map(str::to_string)
                        .collect()
                })
                .unwrap_or_default();
            match config.get("mode").and_then(Value::as_str) {
                Some("NONE") => ToolChoice::None,
                Some("ANY") => {
                    if allowed.len() == 1 {
                        ToolChoice::Specific {
                            name: allowed[0].clone(),
                        }
                    } else {
                        ToolChoice::Required
                    }
                }
                _ => ToolChoice::Auto,
            }
        })
    });

    let reasoning = generation
        .get("thinkingConfig")
        .and_then(|t| t.get("thinkingBudget"))
        .and_then(Value::as_u64)
        .map(|budget| ReasoningConfig {
            effort: None,
            budget_tokens: Some(budget as u32),
            summary: None,
        });

    let text_format = match generation.get("responseMimeType").and_then(Value::as_str) {
        Some("application/json") => Some(match generation.get("responseSchema") {
            Some(schema) => TextFormat::JsonSchema {
                name: None,
                schema: schema.clone(),
                strict: None,
            },
            None => TextFormat::JsonObject,
        }),
        _ => None,
    };

    let mut extra = obj.clone();
    for key in [
        "contents",
        "systemInstruction",
        "tools",
        "toolConfig",
        "generationConfig",
    ] {
        extra.remove(key);
    }

    CanonicalRequest {
        model: model.to_string(),
        system,
        messages,
        tools,
        tool_choice,
        parallel_tool_calls: None,
        temperature: generation.get("temperature").and_then(Value::as_f64),
        top_p: generation.get("topP").and_then(Value::as_f64),
        top_k: generation
            .get("topK")
            .and_then(Value::as_u64)
            .map(|n| n as u32),
        max_tokens: generation
            .get("maxOutputTokens")
            .and_then(Value::as_u64)
            .map(|n| n as u32),
        stop: generation
            .get("stopSequences")
            .and_then(Value::as_array)
            .map(|list| {
                list.iter()
                    .filter_map(Value::as_str)
                    .map(str::to_string)
                    .collect()
            })
            .unwrap_or_default(),
        stream: false,
        reasoning,
        text_format,
        extra,
    }
}

// ---------------------------------------------------------------------------
// Response: canonical -> Gemini generateContent JSON
// ---------------------------------------------------------------------------

fn finish_to_gemini(reason: &FinishReason) -> String {
    match reason {
        FinishReason::Stop | FinishReason::ToolCalls => "STOP".to_string(),
        FinishReason::Length => "MAX_TOKENS".to_string(),
        FinishReason::ContentFilter => "SAFETY".to_string(),
        FinishReason::Other { reason } => reason.clone(),
    }
}

fn usage_to_gemini(usage: &Usage) -> Value {
    let mut obj = json!({
        "promptTokenCount": usage.prompt_tokens,
        "candidatesTokenCount": usage
            .completion_tokens
            .saturating_sub(usage.reasoning_tokens.unwrap_or(0)),
        "totalTokenCount": usage.total_tokens(),
    });
    if let Some(reasoning) = usage.reasoning_tokens {
        obj["thoughtsTokenCount"] = json!(reasoning);
    }
    if let Some(cached) = usage.cached_tokens {
        obj["cachedContentTokenCount"] = json!(cached);
    }
    obj
}

pub fn render_response(resp: &CanonicalResponse, fallback_model: &str) -> Value {
    let mut value = json!({
        "responseId": resp.id.clone().unwrap_or_else(|| "gateway-response".to_string()),
        "modelVersion": resp.model.clone().unwrap_or_else(|| fallback_model.to_string()),
        "candidates": [{
            "content": {
                "role": "model",
                "parts": blocks_to_parts(&resp.content, &HashMap::new()),
            },
            "finishReason": resp
                .finish_reason
                .as_ref()
                .map(finish_to_gemini)
                .unwrap_or_else(|| "STOP".to_string()),
            "index": 0,
        }],
    });
    if let Some(usage) = &resp.usage {
        value["usageMetadata"] = usage_to_gemini(usage);
    }
    value
}

// ---------------------------------------------------------------------------
// Streaming: canonical events -> Gemini SSE chunks
// ---------------------------------------------------------------------------

struct ToolRenderState {
    id: Option<String>,
    name: String,
    signature: Option<String>,
    args_accum: String,
    emitted: bool,
}

pub struct GeminiStreamRenderer {
    id: String,
    model: String,
    recorded_reason: Option<FinishReason>,
    pending_usage: Option<Usage>,
    errored: bool,
    saw_tool_call: bool,
    tools: std::collections::BTreeMap<usize, ToolRenderState>,
}

impl GeminiStreamRenderer {
    pub fn new(model: &str) -> Self {
        Self {
            id: "gateway-response".to_string(),
            model: model.to_string(),
            recorded_reason: None,
            pending_usage: None,
            errored: false,
            saw_tool_call: false,
            tools: std::collections::BTreeMap::new(),
        }
    }

    fn chunk(&self, parts: Vec<Value>) -> String {
        let value = json!({
            "candidates": [{"content": {"role": "model", "parts": parts}, "index": 0}],
            "responseId": self.id,
            "modelVersion": self.model,
        });
        format!("data: {value}\n\n")
    }

    fn emit_tool_call(
        &mut self,
        index: usize,
        snapshot_args: Option<&Value>,
        out: &mut Vec<String>,
    ) {
        let Some(state) = self.tools.get_mut(&index) else {
            return;
        };
        if state.emitted {
            return;
        }
        state.emitted = true;
        let args = if state.args_accum.trim().is_empty() {
            snapshot_args.cloned().unwrap_or_else(|| json!({}))
        } else {
            serde_json::from_str(&state.args_accum)
                .unwrap_or_else(|_| Value::String(state.args_accum.clone()))
        };
        let args = match args {
            Value::Object(_) => args,
            Value::Null => json!({}),
            other => json!({"value": other}),
        };
        let mut function_call = json!({"name": state.name, "args": args});
        if let Some(id) = &state.id {
            function_call["id"] = json!(id);
        }
        let mut part = json!({"functionCall": function_call});
        if let Some(signature) = &state.signature {
            part["thoughtSignature"] = json!(signature);
        }
        out.push(self.chunk(vec![part]));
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
            }
            CanonicalEvent::ContentBlockStart { index, block } => match block {
                ContentBlock::Text { text } if !text.is_empty() => {
                    out.push(self.chunk(vec![json!({"text": text})]));
                }
                ContentBlock::Thinking { text, raw, .. } if !text.is_empty() => {
                    let mut part = json!({"thought": true, "text": text});
                    if let Some(sig) = raw
                        .as_ref()
                        .and_then(|r| r.get("thoughtSignature"))
                        .and_then(Value::as_str)
                    {
                        part["thoughtSignature"] = json!(sig);
                    }
                    out.push(self.chunk(vec![part]));
                }
                ContentBlock::ToolCall {
                    id,
                    name,
                    arguments,
                    signature,
                } => {
                    self.saw_tool_call = true;
                    self.tools.insert(
                        *index,
                        ToolRenderState {
                            id: id.clone(),
                            name: name.clone(),
                            signature: signature.clone(),
                            args_accum: String::new(),
                            emitted: false,
                        },
                    );
                    let nonempty = match arguments {
                        Value::Object(map) => !map.is_empty(),
                        Value::Null => false,
                        _ => true,
                    };
                    if nonempty {
                        let snapshot = arguments.clone();
                        self.emit_tool_call(*index, Some(&snapshot), &mut out);
                    }
                }
                _ => {}
            },
            CanonicalEvent::TextDelta { delta, .. } => {
                out.push(self.chunk(vec![json!({"text": delta})]));
            }
            CanonicalEvent::ThinkingDelta { delta, .. } => {
                out.push(self.chunk(vec![json!({"thought": true, "text": delta})]));
            }
            CanonicalEvent::ToolCallDelta {
                index,
                id,
                name,
                arguments_delta,
            } => {
                self.saw_tool_call = true;
                let state = self.tools.entry(*index).or_insert_with(|| ToolRenderState {
                    id: id.clone(),
                    name: name.clone().unwrap_or_default(),
                    signature: None,
                    args_accum: String::new(),
                    emitted: false,
                });
                if state.id.is_none() {
                    state.id = id.clone();
                }
                if state.name.is_empty() {
                    if let Some(name) = name {
                        state.name = name.clone();
                    }
                }
                state.args_accum.push_str(arguments_delta);
            }
            CanonicalEvent::ContentBlockStop { index, block } => {
                if self.tools.contains_key(index) {
                    let snapshot = match block {
                        Some(ContentBlock::ToolCall { arguments, .. }) => Some(arguments.clone()),
                        _ => None,
                    };
                    self.emit_tool_call(*index, snapshot.as_ref(), &mut out);
                }
            }
            CanonicalEvent::Usage { usage } => {
                self.pending_usage = Some(usage.clone());
            }
            CanonicalEvent::Finish { reason } => {
                self.recorded_reason = Some(reason.clone());
            }
            CanonicalEvent::Error { message, .. } => {
                self.errored = true;
                out.push(format!(
                    "data: {}\n\n",
                    json!({"error": {"message": message, "status": "INTERNAL"}})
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
        let open: Vec<usize> = self.tools.keys().copied().collect();
        for index in open {
            self.emit_tool_call(index, None, &mut out);
        }
        let finish_reason = match &self.recorded_reason {
            Some(FinishReason::ToolCalls) | None if self.saw_tool_call => "STOP".to_string(),
            Some(reason) => finish_to_gemini(reason),
            None => "STOP".to_string(),
        };
        let mut value = json!({
            "candidates": [{
                "content": {"role": "model", "parts": []},
                "finishReason": finish_reason,
                "index": 0,
            }],
            "responseId": self.id,
            "modelVersion": self.model,
        });
        if let Some(usage) = &self.pending_usage {
            value["usageMetadata"] = usage_to_gemini(usage);
        }
        out.push(format!("data: {value}\n\n"));
        out
    }
}

#[cfg(test)]
mod tests {
    use serde_json::Map;

    use super::*;

    fn text_block(text: &str) -> ContentBlock {
        ContentBlock::Text {
            text: text.to_string(),
        }
    }

    #[test]
    fn render_request_maps_contents_tools_and_generation_config() {
        let req = CanonicalRequest {
            model: "auto/hy4flash-free".to_string(),
            system: Some("You are helpful.".to_string()),
            messages: vec![
                Message {
                    role: Role::User,
                    content: vec![text_block("Weather?")],
                    name: None,
                    extra: Map::new(),
                },
                Message {
                    role: Role::Assistant,
                    content: vec![ContentBlock::ToolCall {
                        id: Some("call_1".to_string()),
                        name: "get_weather".to_string(),
                        arguments: json!({"city": "SF"}),
                        signature: Some("sig_gem".to_string()),
                    }],
                    name: None,
                    extra: Map::new(),
                },
                Message {
                    role: Role::Tool,
                    content: vec![ContentBlock::ToolResult {
                        tool_call_id: Some("call_1".to_string()),
                        name: None,
                        content: vec![text_block("Sunny")],
                    }],
                    name: None,
                    extra: Map::new(),
                },
            ],
            tools: vec![ToolDef {
                kind: ToolKind::Function,
                name: Some("get_weather".to_string()),
                description: None,
                parameters: Some(
                    json!({"type": "object", "properties": {"city": {"type": "string"}}, "additionalProperties": false}),
                ),
                strict: None,
                config: None,
            }],
            tool_choice: Some(ToolChoice::Auto),
            parallel_tool_calls: None,
            temperature: Some(0.7),
            top_p: None,
            top_k: None,
            max_tokens: Some(1024),
            stop: vec![],
            stream: false,
            reasoning: None,
            text_format: None,
            extra: Map::new(),
        };

        let rendered = render_request(&req);
        assert_eq!(
            rendered["systemInstruction"]["parts"][0]["text"],
            "You are helpful."
        );
        assert_eq!(rendered["contents"][0]["role"], "user");
        assert_eq!(rendered["contents"][1]["role"], "model");
        let call_part = &rendered["contents"][1]["parts"][0];
        assert_eq!(call_part["functionCall"]["args"]["city"], "SF");
        assert_eq!(call_part["thoughtSignature"], "sig_gem");
        let response_part = &rendered["contents"][2]["parts"][0];
        assert_eq!(response_part["functionResponse"]["name"], "get_weather");
        assert_eq!(
            response_part["functionResponse"]["response"]["result"],
            "Sunny"
        );
        let params = &rendered["tools"][0]["functionDeclarations"][0]["parameters"];
        assert!(
            params.get("additionalProperties").is_none(),
            "cleaned: {params}"
        );
        assert_eq!(
            rendered["toolConfig"]["functionCallingConfig"]["mode"],
            "AUTO"
        );
        assert_eq!(rendered["generationConfig"]["maxOutputTokens"], 1024);
    }

    #[test]
    fn parse_response_maps_tool_call_finish_and_usage() {
        let parsed = parse_response(&json!({
            "responseId": "resp_1",
            "modelVersion": "gemini-2.5-pro",
            "candidates": [{
                "content": {"role": "model", "parts": [
                    {"functionCall": {"name": "get_weather", "args": {"city": "SF"}}, "thoughtSignature": "sig_gem"}
                ]},
                "finishReason": "STOP"
            }],
            "usageMetadata": {"promptTokenCount": 25, "candidatesTokenCount": 10, "thoughtsTokenCount": 4, "totalTokenCount": 39}
        }));
        assert_eq!(parsed.finish_reason, Some(FinishReason::ToolCalls));
        match &parsed.content[0] {
            ContentBlock::ToolCall {
                name,
                arguments,
                signature,
                ..
            } => {
                assert_eq!(name, "get_weather");
                assert_eq!(*arguments, json!({"city": "SF"}));
                assert_eq!(signature.as_deref(), Some("sig_gem"));
            }
            other => panic!("expected tool call, got {other:?}"),
        }
        let usage = parsed.usage.expect("usage");
        assert_eq!(usage.prompt_tokens, 25);
        assert_eq!(usage.reasoning_tokens, Some(4));
    }

    #[test]
    fn parse_request_maps_contents_and_generation_config() {
        let req = parse_request(
            json!({
                "systemInstruction": {"parts": [{"text": "Be helpful."}]},
                "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
                "generationConfig": {"temperature": 0.7, "maxOutputTokens": 1024, "thinkingConfig": {"thinkingBudget": 2048, "includeThoughts": true}, "responseMimeType": "application/json"}
            }),
            "auto/hy4flash-free",
        );
        assert_eq!(req.model, "auto/hy4flash-free");
        assert_eq!(req.system.as_deref(), Some("Be helpful."));
        assert_eq!(req.max_tokens, Some(1024));
        assert_eq!(req.reasoning.expect("reasoning").budget_tokens, Some(2048));
        assert_eq!(req.text_format, Some(TextFormat::JsonObject));
        assert_eq!(req.messages[0].role, Role::User);
    }

    #[test]
    fn render_response_splits_reasoning_from_candidates() {
        let resp = CanonicalResponse {
            id: Some("r1".to_string()),
            model: Some("gemini-2.5-flash".to_string()),
            content: vec![text_block("Hello")],
            finish_reason: Some(FinishReason::Stop),
            usage: Some(Usage {
                prompt_tokens: 54,
                completion_tokens: 142,
                cached_tokens: None,
                reasoning_tokens: Some(129),
            }),
        };
        let rendered = render_response(&resp, "fallback");
        assert_eq!(rendered["candidates"][0]["finishReason"], "STOP");
        assert_eq!(rendered["usageMetadata"]["candidatesTokenCount"], 13);
        assert_eq!(rendered["usageMetadata"]["thoughtsTokenCount"], 129);
        assert_eq!(rendered["usageMetadata"]["totalTokenCount"], 196);
    }

    #[test]
    fn stream_renderer_emits_chunks_tool_call_and_final_finish() {
        let mut renderer = GeminiStreamRenderer::new("gemini-2.5-flash");
        let events = vec![
            CanonicalEvent::MessageStart {
                id: Some("r1".to_string()),
                model: Some("gemini-2.5-flash".to_string()),
            },
            CanonicalEvent::ThinkingDelta {
                index: 0,
                delta: "Thinking...".to_string(),
            },
            CanonicalEvent::TextDelta {
                index: 1,
                delta: "Hello".to_string(),
            },
            CanonicalEvent::ContentBlockStart {
                index: 2,
                block: ContentBlock::ToolCall {
                    id: Some("call_1".to_string()),
                    name: "get_weather".to_string(),
                    arguments: Value::Null,
                    signature: None,
                },
            },
            CanonicalEvent::ToolCallDelta {
                index: 2,
                id: None,
                name: None,
                arguments_delta: "{\"ci".to_string(),
            },
            CanonicalEvent::ToolCallDelta {
                index: 2,
                id: None,
                name: None,
                arguments_delta: "ty\":\"SF\"}".to_string(),
            },
            CanonicalEvent::ContentBlockStop {
                index: 2,
                block: None,
            },
            CanonicalEvent::Finish {
                reason: FinishReason::ToolCalls,
            },
            CanonicalEvent::Usage {
                usage: Usage {
                    prompt_tokens: 25,
                    completion_tokens: 14,
                    cached_tokens: None,
                    reasoning_tokens: Some(4),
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
        assert!(out.contains("\"thought\":true"), "{out}");
        assert!(out.contains("\"text\":\"Hello\""), "{out}");
        assert!(out.contains("\"functionCall\""), "{out}");
        assert!(out.contains("\"name\":\"get_weather\""), "{out}");
        assert!(
            out.contains("\"city\":\"SF\""),
            "complete args object: {out}"
        );
        assert!(out.contains("\"finishReason\":\"STOP\""), "{out}");
        assert!(out.contains("\"totalTokenCount\":39"), "{out}");
        let call_pos = out.find("functionCall").expect("call");
        let finish_pos = out.find("finishReason").expect("finish");
        assert!(
            call_pos < finish_pos,
            "tool call emitted before final chunk"
        );
    }

    #[test]
    fn stream_parser_handles_thought_text_and_finish() {
        let lines = [
            "data: {\"responseId\":\"r1\",\"modelVersion\":\"gemini-2.5-pro\",\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Thinking...\",\"thought\":true}]}}]}",
            "data: {\"responseId\":\"r1\",\"modelVersion\":\"gemini-2.5-pro\",\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hello\"}]},\"finishReason\":\"STOP\"}],\"usageMetadata\":{\"promptTokenCount\":25,\"candidatesTokenCount\":10,\"thoughtsTokenCount\":4,\"totalTokenCount\":39}}",
        ];
        let mut parser = GeminiStreamParser::new();
        let mut events = Vec::new();
        for line in lines {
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
        assert!(events.iter().any(|e| match e {
            CanonicalEvent::ContentBlockStop {
                block: Some(ContentBlock::Thinking { text, .. }),
                ..
            } => text == "Thinking...",
            _ => false,
        }));
        assert!(events.iter().any(|e| matches!(
            e,
            CanonicalEvent::Finish {
                reason: FinishReason::Stop
            }
        )));
        assert!(events.iter().any(|e| match e {
            CanonicalEvent::Usage { usage } => usage.reasoning_tokens == Some(4),
            _ => false,
        }));
    }
}
