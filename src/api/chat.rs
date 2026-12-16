use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::Value;

use super::{
    AnyRenderer, Route, bad_gateway, buffered_response, default_parser, error_response,
    route_for_model, streaming_response,
};
use crate::{
    config::AppState,
    providers::{anthropic, gemini, openai},
};

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub async fn create_chat_completion(
    State(state): State<AppState>,
    Json(body): Json<Value>,
) -> Response {
    let include_usage = body
        .get("stream_options")
        .and_then(|o| o.get("include_usage"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let canonical = openai::parse_request(body);
    let route = match route_for_model(&canonical.model) {
        Ok(route) => route,
        Err(err) => {
            return error_response(err.status, &err.message, err.kind, err.code);
        }
    };

    let upstream_result = match route {
        Route::OpenAI => {
            let upstream_body = openai::render_request(&canonical);
            openai::create_chat_completion(&state, upstream_body).await
        }
        Route::Anthropic => {
            let upstream_body = anthropic::render_request(&canonical);
            anthropic::create_message(&state, upstream_body).await
        }
        Route::Gemini => {
            let upstream_body = gemini::render_request(&canonical);
            gemini::create_content(&state, &canonical.model, upstream_body, canonical.stream).await
        }
    };

    match upstream_result {
        Err(err) => bad_gateway(err),
        Ok(upstream) => {
            let status = upstream.status();
            if !status.is_success() {
                return match route {
                    Route::OpenAI => buffered_response(upstream).await,
                    Route::Anthropic | Route::Gemini => {
                        upstream_error_response(upstream, status).await
                    }
                };
            }
            if canonical.stream {
                streaming_response(
                    upstream,
                    default_parser(route),
                    AnyRenderer::Chat(openai::ChatStreamRenderer::new(
                        &canonical.model,
                        include_usage,
                    )),
                )
            } else {
                match upstream.bytes().await {
                    Err(err) => bad_gateway(err),
                    Ok(bytes) => {
                        let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                        let response = match route {
                            Route::OpenAI => openai::parse_response(&value),
                            Route::Anthropic => anthropic::parse_response(&value),
                            Route::Gemini => gemini::parse_response(&value),
                        };
                        Json(openai::render_response(
                            &response,
                            &canonical.model,
                            now_unix(),
                        ))
                        .into_response()
                    }
                }
            }
        }
    }
}

/// Render a provider error body in the inbound (OpenAI-chat) envelope,
/// extracting `error.message` / `error.type` where present.
async fn upstream_error_response(upstream: reqwest::Response, status: StatusCode) -> Response {
    match upstream.bytes().await {
        Err(err) => bad_gateway(err),
        Ok(bytes) => {
            let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
            let error = value.get("error").cloned().unwrap_or(Value::Null);
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("upstream error");
            let kind = error
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("api_error");
            error_response(status, message, kind, None)
        }
    }
}
