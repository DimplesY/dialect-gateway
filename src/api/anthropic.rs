use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::Value;

use super::{
    AnyRenderer, Route, anthropic_bad_gateway, anthropic_error, buffered_response, default_parser,
    route_for_model, streaming_response,
};
use crate::{
    config::AppState,
    providers::{
        anthropic::{
            AnthropicStreamRenderer, parse_request, parse_response, render_request, render_response,
        },
        gemini, openai,
    },
};

pub async fn create_message(State(state): State<AppState>, Json(body): Json<Value>) -> Response {
    let canonical = parse_request(body);
    let route = match route_for_model(&canonical.model) {
        Ok(route) => route,
        Err(err) => {
            return anthropic_error(err.status, err.kind, &err.message);
        }
    };

    let upstream_result = match route {
        Route::OpenAI => {
            let upstream_body = openai::render_request(&canonical);
            openai::create_chat_completion(&state, upstream_body).await
        }
        Route::Anthropic => {
            let upstream_body = render_request(&canonical);
            crate::providers::anthropic::create_message(&state, upstream_body).await
        }
        Route::Gemini => {
            let upstream_body = gemini::render_request(&canonical);
            gemini::create_content(&state, &canonical.model, upstream_body, canonical.stream).await
        }
    };

    match upstream_result {
        Err(err) => anthropic_bad_gateway(err),
        Ok(upstream) => {
            let status = upstream.status();
            if !status.is_success() {
                return match route {
                    Route::Anthropic => buffered_response(upstream).await,
                    Route::OpenAI | Route::Gemini => {
                        upstream_error_to_anthropic(upstream, status).await
                    }
                };
            }
            if canonical.stream {
                streaming_response(
                    upstream,
                    default_parser(route),
                    AnyRenderer::Anthropic(AnthropicStreamRenderer::new(&canonical.model)),
                )
            } else {
                match upstream.bytes().await {
                    Err(err) => anthropic_bad_gateway(err),
                    Ok(bytes) => {
                        let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                        let response = match route {
                            Route::OpenAI => openai::parse_response(&value),
                            Route::Anthropic => parse_response(&value),
                            Route::Gemini => gemini::parse_response(&value),
                        };
                        Json(render_response(&response, &canonical.model)).into_response()
                    }
                }
            }
        }
    }
}

/// Render an OpenAI/Gemini error body in the Anthropic error envelope.
async fn upstream_error_to_anthropic(upstream: reqwest::Response, status: StatusCode) -> Response {
    match upstream.bytes().await {
        Err(err) => anthropic_bad_gateway(err),
        Ok(bytes) => {
            let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
            let error = value.get("error").cloned().unwrap_or(Value::Null);
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("upstream error")
                .to_string();
            let raw_kind = error
                .get("type")
                .and_then(Value::as_str)
                .or_else(|| error.get("status").and_then(Value::as_str))
                .unwrap_or_default();
            let kind = match raw_kind {
                "rate_limit_error" | "rate_limit_exceeded" | "RESOURCE_EXHAUSTED" => {
                    "rate_limit_error"
                }
                "invalid_request_error" | "INVALID_ARGUMENT" | "invalid_argument" => {
                    "invalid_request_error"
                }
                "authentication_error" | "UNAUTHENTICATED" | "PERMISSION_DENIED" => {
                    "authentication_error"
                }
                "overloaded_error" | "OVERLOADED" => "overloaded_error",
                _ => "api_error",
            };
            anthropic_error(status, kind, &message)
        }
    }
}
