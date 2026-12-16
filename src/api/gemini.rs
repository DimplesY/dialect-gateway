use axum::{
    Json,
    extract::{Path, State},
    http::StatusCode,
    response::{IntoResponse, Response},
};
use serde_json::Value;

use super::{
    AnyRenderer, Route, buffered_response, default_parser, gemini_bad_gateway, gemini_error,
    route_for_model, streaming_response,
};
use crate::{
    config::AppState,
    providers::{
        anthropic, gemini,
        gemini::{GeminiStreamRenderer, parse_request, parse_response, render_response},
        openai,
    },
};

fn google_status(status: StatusCode) -> &'static str {
    match status {
        StatusCode::BAD_REQUEST => "INVALID_ARGUMENT",
        StatusCode::UNAUTHORIZED => "UNAUTHENTICATED",
        StatusCode::FORBIDDEN => "PERMISSION_DENIED",
        StatusCode::NOT_FOUND => "NOT_FOUND",
        StatusCode::TOO_MANY_REQUESTS => "RESOURCE_EXHAUSTED",
        s if s.is_server_error() => "INTERNAL",
        _ => "UNKNOWN",
    }
}

pub async fn generate_content(
    State(state): State<AppState>,
    Path(tail): Path<String>,
    Json(body): Json<Value>,
) -> Response {
    // tail is `{model}:generateContent` or `{model}:streamGenerateContent`;
    // the model itself may contain slashes (group proxies), so strip the
    // action suffix instead of splitting on the first colon.
    let (model, stream) = if let Some(model) = tail.strip_suffix(":streamGenerateContent") {
        (model.to_string(), true)
    } else if let Some(model) = tail.strip_suffix(":generateContent") {
        (model.to_string(), false)
    } else {
        return gemini_error(
            StatusCode::NOT_FOUND,
            "NOT_FOUND",
            &format!("unknown action in path: {tail}"),
        );
    };

    let mut canonical = parse_request(body, &model);
    canonical.stream = stream;

    let route = match route_for_model(&canonical.model) {
        Ok(route) => route,
        Err(err) => {
            return gemini_error(err.status, google_status(err.status), &err.message);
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
        Err(err) => gemini_bad_gateway(err),
        Ok(upstream) => {
            let status = upstream.status();
            if !status.is_success() {
                return match route {
                    Route::Gemini => buffered_response(upstream).await,
                    Route::OpenAI | Route::Anthropic => {
                        upstream_error_to_gemini(upstream, status).await
                    }
                };
            }
            if canonical.stream {
                streaming_response(
                    upstream,
                    default_parser(route),
                    AnyRenderer::Gemini(GeminiStreamRenderer::new(&canonical.model)),
                )
            } else {
                match upstream.bytes().await {
                    Err(err) => gemini_bad_gateway(err),
                    Ok(bytes) => {
                        let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
                        let response = match route {
                            Route::OpenAI => openai::parse_response(&value),
                            Route::Anthropic => anthropic::parse_response(&value),
                            Route::Gemini => parse_response(&value),
                        };
                        Json(render_response(&response, &canonical.model)).into_response()
                    }
                }
            }
        }
    }
}

/// Render an OpenAI/Anthropic error body in the Google-API error envelope.
async fn upstream_error_to_gemini(upstream: reqwest::Response, status: StatusCode) -> Response {
    match upstream.bytes().await {
        Err(err) => gemini_bad_gateway(err),
        Ok(bytes) => {
            let value: Value = serde_json::from_slice(&bytes).unwrap_or(Value::Null);
            let error = value.get("error").cloned().unwrap_or(Value::Null);
            let message = error
                .get("message")
                .and_then(Value::as_str)
                .unwrap_or("upstream error");
            gemini_error(status, google_status(status), message)
        }
    }
}
