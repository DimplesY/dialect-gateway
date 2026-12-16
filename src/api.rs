pub mod anthropic;
pub mod chat;
pub mod gemini;
pub mod health;
pub mod models;
pub mod responses;

use std::{pin::Pin, time::Duration};

use axum::{
    Json, Router,
    body::Body,
    http::{StatusCode, header},
    response::{IntoResponse, Response},
    routing::{get, post},
};
use bytes::Bytes;
use futures_util::{Stream, StreamExt, stream::unfold};
use serde_json::json;

use crate::{
    canonical::{CanonicalEvent, StreamParser},
    config::AppState,
    providers::{
        anthropic::{AnthropicStreamParser, AnthropicStreamRenderer},
        gemini::{GeminiStreamParser, GeminiStreamRenderer},
        openai::{ChatStreamParser, ChatStreamRenderer},
        openai_responses::{ResponsesStreamParser, ResponsesStreamRenderer},
    },
};

/// Max gap between upstream chunks before the stream is failed.
const STREAM_IDLE_TIMEOUT: Duration = Duration::from_secs(60);

pub fn router(state: AppState) -> Router {
    Router::new()
        .route("/healthz", get(health::healthz))
        .route("/v1/models", get(models::list_models))
        .route("/v1/chat/completions", post(chat::create_chat_completion))
        .route("/v1/messages", post(anthropic::create_message))
        .route("/v1beta/models/{*tail}", post(gemini::generate_content))
        .route("/v1/responses", post(responses::create_response))
        .with_state(state)
}

// ---------------------------------------------------------------------------
// Routing (temporary model-prefix heuristic until config aliases land)
// ---------------------------------------------------------------------------

#[derive(Clone, Copy)]
pub(crate) enum Route {
    OpenAI,
    Anthropic,
    Gemini,
}

pub(crate) struct RouteError {
    pub status: StatusCode,
    pub message: String,
    pub kind: &'static str,
    pub code: Option<&'static str>,
}

pub(crate) fn route_for_model(model: &str) -> Result<Route, RouteError> {
    if model.starts_with("claude-") {
        Ok(Route::Anthropic)
    } else if model.starts_with("gpt-")
        || model.starts_with("chatgpt-")
        || (model.len() > 1 && model.as_bytes()[0] == b'o' && model.as_bytes()[1].is_ascii_digit())
    {
        Ok(Route::OpenAI)
    } else if model.starts_with("gemini-") || model.contains('/') {
        // Group-proxy model names such as `auto/hy4flash-free` also land here.
        Ok(Route::Gemini)
    } else {
        Err(RouteError {
            status: StatusCode::BAD_REQUEST,
            message: format!("unsupported model: {model}"),
            kind: "invalid_request_error",
            code: Some("model_not_found"),
        })
    }
}

// ---------------------------------------------------------------------------
// Error envelopes
// ---------------------------------------------------------------------------

/// OpenAI-shaped error envelope (chat inbound, models proxy).
pub(crate) fn error_response(
    status: StatusCode,
    message: &str,
    kind: &str,
    code: Option<&str>,
) -> Response {
    (
        status,
        Json(json!({"error": {"message": message, "type": kind, "code": code}})),
    )
        .into_response()
}

/// Forward a non-streaming upstream response with its status and body intact.
pub(crate) async fn buffered_response(upstream: reqwest::Response) -> Response {
    let status = upstream.status();
    let content_type = upstream.headers().get(header::CONTENT_TYPE).cloned();
    match upstream.bytes().await {
        Ok(bytes) => {
            let mut builder = Response::builder().status(status);
            if let Some(content_type) = content_type {
                builder = builder.header(header::CONTENT_TYPE, content_type);
            }
            builder
                .body(Body::from(bytes))
                .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
        }
        Err(err) => bad_gateway(err),
    }
}

/// Render an upstream transport failure in the OpenAI error envelope
/// (inbound and outbound are both OpenAI format in this passthrough slice).
pub(crate) fn bad_gateway(err: reqwest::Error) -> Response {
    error_response(
        StatusCode::BAD_GATEWAY,
        &format!("upstream request failed: {err}"),
        "api_error",
        None,
    )
}

/// Anthropic-shaped error envelope (messages inbound).
pub(crate) fn anthropic_error(status: StatusCode, kind: &str, message: &str) -> Response {
    (
        status,
        Json(json!({"type": "error", "error": {"type": kind, "message": message}})),
    )
        .into_response()
}

pub(crate) fn anthropic_bad_gateway(err: reqwest::Error) -> Response {
    anthropic_error(
        StatusCode::BAD_GATEWAY,
        "api_error",
        &format!("upstream request failed: {err}"),
    )
}

/// Google-API-shaped error envelope (generateContent inbound).
pub(crate) fn gemini_error(status: StatusCode, status_str: &str, message: &str) -> Response {
    (
        status,
        Json(json!({"error": {"code": status.as_u16(), "message": message, "status": status_str}})),
    )
        .into_response()
}

pub(crate) fn gemini_bad_gateway(err: reqwest::Error) -> Response {
    gemini_error(
        StatusCode::INTERNAL_SERVER_ERROR,
        "INTERNAL",
        &format!("upstream request failed: {err}"),
    )
}

// ---------------------------------------------------------------------------
// Streaming pipeline: upstream bytes -> SSE lines -> canonical events ->
// inbound-dialect SSE lines -> downstream bytes
// ---------------------------------------------------------------------------

pub(crate) enum AnyParser {
    Chat(ChatStreamParser),
    Anthropic(AnthropicStreamParser),
    Gemini(GeminiStreamParser),
    Responses(ResponsesStreamParser),
}

/// Parser for the provider's primary dialect (used by chat/messages handlers).
pub(crate) fn default_parser(route: Route) -> AnyParser {
    match route {
        Route::OpenAI => AnyParser::Chat(ChatStreamParser::new()),
        Route::Anthropic => AnyParser::Anthropic(AnthropicStreamParser::new()),
        Route::Gemini => AnyParser::Gemini(GeminiStreamParser::new()),
    }
}

impl StreamParser for AnyParser {
    fn feed_line(&mut self, line: &str) -> Vec<CanonicalEvent> {
        match self {
            AnyParser::Chat(parser) => parser.feed_line(line),
            AnyParser::Anthropic(parser) => parser.feed_line(line),
            AnyParser::Gemini(parser) => parser.feed_line(line),
            AnyParser::Responses(parser) => parser.feed_line(line),
        }
    }

    fn finish(&mut self) -> Vec<CanonicalEvent> {
        match self {
            AnyParser::Chat(parser) => parser.finish(),
            AnyParser::Anthropic(parser) => parser.finish(),
            AnyParser::Gemini(parser) => parser.finish(),
            AnyParser::Responses(parser) => parser.finish(),
        }
    }
}

pub(crate) enum AnyRenderer {
    Chat(ChatStreamRenderer),
    Anthropic(AnthropicStreamRenderer),
    Gemini(GeminiStreamRenderer),
    Responses(ResponsesStreamRenderer),
}

impl AnyRenderer {
    fn feed(&mut self, event: &CanonicalEvent) -> Vec<String> {
        match self {
            AnyRenderer::Chat(renderer) => renderer.feed(event),
            AnyRenderer::Anthropic(renderer) => renderer.feed(event),
            AnyRenderer::Gemini(renderer) => renderer.feed(event),
            AnyRenderer::Responses(renderer) => renderer.feed(event),
        }
    }

    fn finish(&mut self) -> Vec<String> {
        match self {
            AnyRenderer::Chat(renderer) => renderer.finish(),
            AnyRenderer::Anthropic(renderer) => renderer.finish(),
            AnyRenderer::Gemini(renderer) => renderer.finish(),
            AnyRenderer::Responses(renderer) => renderer.finish(),
        }
    }
}

struct StreamPipeline {
    upstream: Pin<Box<dyn Stream<Item = Result<Bytes, reqwest::Error>> + Send>>,
    buffer: Vec<u8>,
    parser: AnyParser,
    renderer: AnyRenderer,
    flushed: bool,
}

impl StreamPipeline {
    fn pop_line(&mut self) -> Option<String> {
        let pos = self.buffer.iter().position(|&b| b == b'\n')?;
        let raw: Vec<u8> = self.buffer.drain(..=pos).collect();
        let mut text = String::from_utf8_lossy(&raw).into_owned();
        while text.ends_with('\n') || text.ends_with('\r') {
            text.pop();
        }
        Some(text)
    }

    fn render_events(&mut self, events: Vec<CanonicalEvent>) -> Vec<String> {
        let mut out = Vec::new();
        for event in &events {
            out.extend(self.renderer.feed(event));
        }
        out
    }

    async fn next_output(&mut self) -> Option<Result<Bytes, std::io::Error>> {
        loop {
            if self.flushed {
                return None;
            }
            if let Some(line) = self.pop_line() {
                let events = self.parser.feed_line(&line);
                let out = self.render_events(events);
                if !out.is_empty() {
                    return Some(Ok(Bytes::from(out.concat())));
                }
                continue;
            }
            match tokio::time::timeout(STREAM_IDLE_TIMEOUT, StreamExt::next(&mut self.upstream))
                .await
            {
                Ok(Some(Ok(bytes))) => self.buffer.extend_from_slice(&bytes),
                Ok(Some(Err(err))) => return Some(Err(std::io::Error::other(err))),
                Ok(None) => {
                    let mut out = Vec::new();
                    if !self.buffer.is_empty() {
                        let line = String::from_utf8_lossy(&self.buffer).into_owned();
                        self.buffer.clear();
                        let events = self.parser.feed_line(&line);
                        out.extend(self.render_events(events));
                    }
                    let events = self.parser.finish();
                    out.extend(self.render_events(events));
                    out.extend(self.renderer.finish());
                    self.flushed = true;
                    if out.is_empty() {
                        return None;
                    }
                    return Some(Ok(Bytes::from(out.concat())));
                }
                Err(_) => {
                    return Some(Err(std::io::Error::new(
                        std::io::ErrorKind::TimedOut,
                        "upstream stream idle timeout",
                    )));
                }
            }
        }
    }
}

pub(crate) fn streaming_response(
    upstream: reqwest::Response,
    parser: AnyParser,
    renderer: AnyRenderer,
) -> Response {
    let pipeline = StreamPipeline {
        upstream: Box::pin(upstream.bytes_stream()),
        buffer: Vec::new(),
        parser,
        renderer,
        flushed: false,
    };
    let stream = unfold(pipeline, |mut state| async move {
        match state.next_output().await {
            Some(item) => Some((item, state)),
            None => None,
        }
    });

    Response::builder()
        .status(StatusCode::OK)
        .header(header::CONTENT_TYPE, "text/event-stream")
        .header(header::CACHE_CONTROL, "no-cache")
        .body(Body::from_stream(stream))
        .unwrap_or_else(|_| StatusCode::INTERNAL_SERVER_ERROR.into_response())
}
