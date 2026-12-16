//! Canonical intermediate representation (IR) shared by every protocol adapter.
//!
//! Each inbound/outbound dialect — OpenAI Chat Completions, OpenAI Responses,
//! Anthropic Messages, Gemini generateContent — parses into and renders from
//! these types. The model is the union of what the four dialects express:
//! item-ordered content blocks, provider-preserved reasoning payloads,
//! extensible tool kinds, and block-indexed streaming deltas.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

/// Normalized chat request, dialect-neutral.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CanonicalRequest {
    pub model: String,
    /// System instruction, kept separate from messages: Anthropic and Gemini
    /// model it as a top-level field; the OpenAI-chat adapter maps it to and
    /// from a leading `system` message.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub system: Option<String>,
    #[serde(default)]
    pub messages: Vec<Message>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tools: Vec<ToolDef>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tool_choice: Option<ToolChoice>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parallel_tool_calls: Option<bool>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub temperature: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_p: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub top_k: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub stop: Vec<String>,
    #[serde(default)]
    pub stream: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning: Option<ReasoningConfig>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub text_format: Option<TextFormat>,
    /// Vendor/dialect fields with no canonical equivalent, carried through
    /// untouched so same-dialect round-trips stay lossless.
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Role {
    User,
    Assistant,
    Tool,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct Message {
    pub role: Role,
    #[serde(default)]
    pub content: Vec<ContentBlock>,
    /// OpenAI-chat `name` field for the message sender, where present.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(flatten)]
    pub extra: Map<String, Value>,
}

/// One ordered unit of message content: text, image, tool call/result,
/// provider-preserved reasoning, or an unrecognized block kept verbatim.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ContentBlock {
    Text {
        text: String,
    },
    Image {
        source: ImageSource,
    },
    /// Reasoning/thinking. `signature` is Anthropic's thinking signature;
    /// `raw` holds the full provider payload (Responses `encrypted_content`,
    /// Gemini `thoughtSignature`, …) for verbatim multi-turn round-trip.
    Thinking {
        text: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        raw: Option<Value>,
    },
    ToolCall {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        name: String,
        /// Parsed JSON arguments. During streaming this is only materialized
        /// once the accumulated argument string parses (see the streaming
        /// adapters); a streamed block-start shell carries `Value::Null`.
        arguments: Value,
        /// Provider signature attached to the call, e.g. Gemini's
        /// `thoughtSignature` on functionCall parts; carried through
        /// verbatim for same-provider multi-turn round-trips.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        signature: Option<String>,
    },
    ToolResult {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        tool_call_id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        content: Vec<ContentBlock>,
    },
    /// Any block shape this IR does not model, preserved verbatim.
    Other {
        raw: Value,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ImageSource {
    Url {
        url: String,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        detail: Option<String>,
    },
    Base64 {
        media_type: String,
        data: String,
    },
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct ToolDef {
    pub kind: ToolKind,
    /// Function name; `None` for built-in tools that are not named
    /// (Responses `web_search_preview`, …).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// JSON Schema of the function parameters.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parameters: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub strict: Option<bool>,
    /// Provider-specific tool configuration (e.g. built-in tool options).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub config: Option<Value>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case")]
pub enum ToolKind {
    Function,
    BuiltIn { name: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ToolChoice {
    Auto,
    None,
    Required,
    Specific { name: String },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum ReasoningEffort {
    Minimal,
    Low,
    Medium,
    High,
    XHigh,
}

#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct ReasoningConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effort: Option<ReasoningEffort>,
    /// Anthropic-style explicit thinking budget in tokens.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub budget_tokens: Option<u32>,
    /// Reasoning summary preference, e.g. Responses `summary: "auto"`.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub summary: Option<String>,
}

#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum TextFormat {
    Text,
    JsonObject,
    JsonSchema {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        schema: Value,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        strict: Option<bool>,
    },
}

/// Normalized non-streaming assistant response.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
pub struct CanonicalResponse {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    #[serde(default)]
    pub content: Vec<ContentBlock>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub finish_reason: Option<FinishReason>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub usage: Option<Usage>,
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum FinishReason {
    Stop,
    Length,
    ToolCalls,
    ContentFilter,
    Other { reason: String },
}

/// Token accounting. `usage` events during streaming are cumulative
/// snapshots, not per-chunk deltas. `total_tokens` is derived, not stored.
/// `completion_tokens` includes `reasoning_tokens` (OpenAI semantics);
/// adapters convert provider-native splits into this shape.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Usage {
    #[serde(default)]
    pub prompt_tokens: u32,
    #[serde(default)]
    pub completion_tokens: u32,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub cached_tokens: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reasoning_tokens: Option<u32>,
}

impl Usage {
    pub fn total_tokens(&self) -> u32 {
        self.prompt_tokens + self.completion_tokens
    }
}

/// Dialect-neutral streaming events. `index` is the position of the content
/// block in the assistant output — the common denominator of OpenAI-chat
/// tool-call indices, Anthropic content-block indices, and Responses
/// `output_index` values.
#[derive(Clone, Debug, PartialEq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum CanonicalEvent {
    MessageStart {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        model: Option<String>,
    },
    ContentBlockStart {
        index: usize,
        block: ContentBlock,
    },
    TextDelta {
        index: usize,
        delta: String,
    },
    ThinkingDelta {
        index: usize,
        delta: String,
    },
    ToolCallDelta {
        index: usize,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        id: Option<String>,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        name: Option<String>,
        arguments_delta: String,
    },
    ContentBlockStop {
        index: usize,
        /// Final materialized block when the dialect delivers one at stop
        /// time (Anthropic's thinking signature, Responses' completed
        /// item); `None` when the dialect never materializes it.
        #[serde(default, skip_serializing_if = "Option::is_none")]
        block: Option<ContentBlock>,
    },
    Usage {
        usage: Usage,
    },
    Finish {
        reason: FinishReason,
    },
    Error {
        message: String,
        kind: ErrorKind,
    },
}

#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "type", rename_all = "snake_case")]
pub enum ErrorKind {
    Api,
    RateLimit,
    Overloaded,
    InvalidRequest,
    Other { kind: String },
}

/// Incremental parser for one dialect's SSE/text event stream: feed lines
/// as they arrive, collect canonical events; `finish` flushes any
/// unterminated block at end-of-stream.
pub trait StreamParser {
    fn feed_line(&mut self, line: &str) -> Vec<CanonicalEvent>;
    fn finish(&mut self) -> Vec<CanonicalEvent>;
}

#[cfg(test)]
mod tests {
    use serde_json::{Map, json};

    use super::*;

    fn sample_request() -> CanonicalRequest {
        CanonicalRequest {
            model: "gpt-4o-mini".to_string(),
            system: Some("You are helpful.".to_string()),
            messages: vec![
                Message {
                    role: Role::User,
                    content: vec![ContentBlock::Text {
                        text: "Weather in SF?".to_string(),
                    }],
                    name: None,
                    extra: Map::new(),
                },
                Message {
                    role: Role::Assistant,
                    content: vec![
                        ContentBlock::Thinking {
                            text: "Let me check.".to_string(),
                            signature: Some("sig_abc".to_string()),
                            raw: None,
                        },
                        ContentBlock::ToolCall {
                            signature: None,
                            id: Some("call_1".to_string()),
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
                        tool_call_id: Some("call_1".to_string()),
                        name: Some("get_weather".to_string()),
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
                description: Some("Get weather".to_string()),
                parameters: Some(json!({"type": "object"})),
                strict: Some(true),
                config: None,
            }],
            tool_choice: Some(ToolChoice::Auto),
            parallel_tool_calls: Some(true),
            temperature: Some(0.7),
            top_p: None,
            top_k: None,
            max_tokens: Some(512),
            stop: vec![],
            stream: false,
            reasoning: Some(ReasoningConfig {
                effort: Some(ReasoningEffort::Medium),
                budget_tokens: None,
                summary: Some("auto".to_string()),
            }),
            text_format: None,
            extra: Map::new(),
        }
    }

    #[test]
    fn request_roundtrips_through_json() {
        let request = sample_request();
        let encoded = serde_json::to_string(&request).unwrap();
        let decoded: CanonicalRequest = serde_json::from_str(&encoded).unwrap();
        assert_eq!(request, decoded);
    }

    #[test]
    fn events_roundtrip_through_json() {
        let events = vec![
            CanonicalEvent::MessageStart {
                id: Some("msg_1".to_string()),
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
            CanonicalEvent::ToolCallDelta {
                index: 1,
                id: Some("call_1".to_string()),
                name: Some("get_weather".to_string()),
                arguments_delta: "{\"ci".to_string(),
            },
            CanonicalEvent::Usage {
                usage: Usage {
                    prompt_tokens: 25,
                    completion_tokens: 10,
                    cached_tokens: Some(0),
                    reasoning_tokens: Some(4),
                },
            },
            CanonicalEvent::Finish {
                reason: FinishReason::ToolCalls,
            },
        ];
        let encoded = serde_json::to_string(&events).unwrap();
        let decoded: Vec<CanonicalEvent> = serde_json::from_str(&encoded).unwrap();
        assert_eq!(events, decoded);
    }

    #[test]
    fn usage_total_is_derived() {
        let usage = Usage {
            prompt_tokens: 25,
            completion_tokens: 10,
            cached_tokens: None,
            reasoning_tokens: None,
        };
        assert_eq!(usage.total_tokens(), 35);
    }
}
