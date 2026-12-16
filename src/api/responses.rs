use axum::{
    Json,
    extract::State,
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::Value;

use super::{
    AnyParser, AnyRenderer, Route, bad_gateway, buffered_response, error_response, route_for_model,
    streaming_response,
};
use crate::{
    config::AppState,
    providers::{
        anthropic, gemini, openai_responses as dialect,
        openai_responses::{ResponsesStreamParser, ResponsesStreamRenderer},
    },
};

fn now_unix() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

pub async fn create_response(State(state): State<AppState>, Json(body): Json<Value>) -> Response {
    let canonical = dialect::parse_request(body);
    let route = match route_for_model(&canonical.model) {
        Ok(route) => route,
        Err(err) => {
            return error_response(err.status, &err.message, err.kind, err.code);
        }
    };

    let upstream_result = match route {
        Route::OpenAI => {
            let upstream_body = dialect::render_request(&canonical);
            dialect::create_response(&state, upstream_body).await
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
                        upstream_error_to_openai(upstream, status).await
                    }
                };
            }
            if canonical.stream {
                let parser = match route {
                    Route::OpenAI => AnyParser::Responses(ResponsesStreamParser::new()),
                    Route::Anthropic => {
                        AnyParser::Anthropic(anthropic::AnthropicStreamParser::new())
                    }
                    Route::Gemini => AnyParser::Gemini(gemini::GeminiStreamParser::new()),
                };
                streaming_response(
                    upstream,
                    parser,
                    AnyRenderer::Responses(ResponsesStreamRenderer::new(&canonical.model)),
                )
            } else {
                match upstream.bytes().await {
                    Err(err) => bad_gateway(err),
                    Ok(bytes) => {
                        let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                        let response = match route {
                            Route::OpenAI => dialect::parse_response(&value),
                            Route::Anthropic => anthropic::parse_response(&value),
                            Route::Gemini => gemini::parse_response(&value),
                        };
                        Json(dialect::render_response(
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

/// Render an Anthropic/Gemini error body in the OpenAI error envelope.
async fn upstream_error_to_openai(upstream: reqwest::Response, status: StatusCode) -> Response {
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
