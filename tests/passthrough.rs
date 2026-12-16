use axum::{
    body::Body,
    http::{Request, StatusCode, header},
};
use dialect_gateway::{
    api,
    config::{AppConfig, AppState},
};
use serde_json::{Value, json};
use tower::ServiceExt;
use wiremock::{
    Mock, MockServer, ResponseTemplate,
    matchers::{header as match_header, method, path},
};

fn state_for(base_url: &str) -> AppState {
    AppState::new(AppConfig {
        openai_base_url: base_url.to_string(),
        openai_api_key: Some("sk-test".to_string()),
        anthropic_base_url: base_url.to_string(),
        anthropic_api_key: Some("sk-ant-test".to_string()),
        gemini_base_url: base_url.to_string(),
        gemini_api_key: Some("magpie-test".to_string()),
    })
}

async fn post_chat(state: AppState, body: Value) -> axum::http::Response<Body> {
    api::router(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
}

async fn body_string(response: axum::http::Response<Body>) -> String {
    let bytes = axum::body::to_bytes(response.into_body(), usize::MAX)
        .await
        .unwrap();
    String::from_utf8(bytes.to_vec()).unwrap()
}

#[tokio::test]
async fn non_streaming_passthrough() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .and(match_header("authorization", "Bearer sk-test"))
        .respond_with(
            ResponseTemplate::new(200).set_body_json(json!({"id": "chatcmpl-1", "choices": []})),
        )
        .mount(&server)
        .await;

    let response = post_chat(
        state_for(&server.uri()),
        json!({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = serde_json::from_str(&body_string(response).await).unwrap();
    assert_eq!(body["id"], "chatcmpl-1");
}

#[tokio::test]
async fn streaming_chat_roundtrip_via_canonical() {
    let server = MockServer::start().await;
    let sse = "data: {\"choices\":[{\"delta\":{\"content\":\"Hel\"}}]}\n\ndata: [DONE]\n\n";
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;

    let response = post_chat(
        state_for(&server.uri()),
        json!({"model": "gpt-4o-mini", "messages": [{"role": "user", "content": "hi"}], "stream": true}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    assert_eq!(
        response
            .headers()
            .get(header::CONTENT_TYPE)
            .unwrap()
            .to_str()
            .unwrap(),
        "text/event-stream"
    );
    let body = body_string(response).await;
    assert!(body.contains("\"content\":\"Hel\""), "{body}");
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
}

#[tokio::test]
async fn upstream_error_passthrough() {
    let server = MockServer::start().await;
    let error_body = json!({"error": {"message": "bad key", "type": "invalid_request_error"}});
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(401).set_body_json(error_body.clone()))
        .mount(&server)
        .await;

    let response = post_chat(
        state_for(&server.uri()),
        json!({"model": "gpt-4o-mini", "messages": []}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let body: Value = serde_json::from_str(&body_string(response).await).unwrap();
    assert_eq!(body, error_body);
}

#[tokio::test]
async fn models_proxy() {
    let server = MockServer::start().await;
    Mock::given(method("GET"))
        .and(path("/models"))
        .respond_with(
            ResponseTemplate::new(200)
                .set_body_json(json!({"object": "list", "data": [{"id": "gpt-4o-mini"}]})),
        )
        .mount(&server)
        .await;

    let response = api::router(state_for(&server.uri()))
        .oneshot(
            Request::builder()
                .uri("/v1/models")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();

    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = serde_json::from_str(&body_string(response).await).unwrap();
    assert_eq!(body["data"][0]["id"], "gpt-4o-mini");
}

#[tokio::test]
async fn anthropic_upstream_non_streaming() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/messages"))
        .and(match_header("x-api-key", "sk-ant-test"))
        .and(match_header("anthropic-version", "2023-06-01"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "msg_1",
            "model": "claude-sonnet-4-5",
            "content": [{"type": "text", "text": "Hello"}],
            "stop_reason": "end_turn",
            "usage": {"input_tokens": 25, "output_tokens": 10}
        })))
        .mount(&server)
        .await;

    let response = post_chat(
        state_for(&server.uri()),
        json!({"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = serde_json::from_str(&body_string(response).await).unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "Hello");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["total_tokens"], 35);
}

#[tokio::test]
async fn anthropic_upstream_streaming() {
    let server = MockServer::start().await;
    let sse = concat!(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-sonnet-4-5\",\"usage\":{\"input_tokens\":25,\"output_tokens\":1}}}\n\n",
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hel\"}}\n\n",
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":42}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;

    let response = post_chat(
        state_for(&server.uri()),
        json!({"model": "claude-sonnet-4-5", "messages": [{"role": "user", "content": "hi"}], "stream": true}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = body_string(response).await;
    assert!(body.contains("\"content\":\"Hel\""), "{body}");
    assert!(body.contains("\"finish_reason\":\"stop\""), "{body}");
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
}

#[tokio::test]
async fn gemini_upstream_non_streaming() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/models/auto/hy4flash-free:generateContent"))
        .and(match_header("x-goog-api-key", "magpie-test"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "candidates": [{"content": {"parts": [{"text": "Hello"}], "role": "model"}, "finishReason": "STOP", "index": 0}],
            "modelVersion": "group/auto-hy4flash-free",
            "responseId": "resp_gem_1",
            "usageMetadata": {"promptTokenCount": 54, "candidatesTokenCount": 11, "thoughtsTokenCount": 113, "totalTokenCount": 178}
        })))
        .mount(&server)
        .await;

    let response = post_chat(
        state_for(&server.uri()),
        json!({"model": "auto/hy4flash-free", "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = serde_json::from_str(&body_string(response).await).unwrap();
    assert_eq!(body["choices"][0]["message"]["content"], "Hello");
    assert_eq!(body["choices"][0]["finish_reason"], "stop");
    assert_eq!(body["usage"]["prompt_tokens"], 54);
    assert_eq!(body["usage"]["total_tokens"], 178);
}

#[tokio::test]
async fn gemini_upstream_streaming() {
    let server = MockServer::start().await;
    let sse = concat!(
        "data: {\"responseId\":\"r1\",\"modelVersion\":\"gemini-2.5-flash\",\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Thinking...\",\"thought\":true}],\"role\":\"model\"},\"index\":0}]}\n\n",
        "data: {\"responseId\":\"r1\",\"modelVersion\":\"gemini-2.5-flash\",\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hel\"}],\"role\":\"model\"},\"index\":0}]}\n\n",
        "data: {\"responseId\":\"r1\",\"modelVersion\":\"gemini-2.5-flash\",\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"lo\"}],\"role\":\"model\"},\"finishReason\":\"STOP\",\"index\":0}],\"usageMetadata\":{\"promptTokenCount\":25,\"candidatesTokenCount\":10,\"thoughtsTokenCount\":4,\"totalTokenCount\":39}}\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/models/gemini-2.5-flash:streamGenerateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;

    let response = post_chat(
        state_for(&server.uri()),
        json!({"model": "gemini-2.5-flash", "messages": [{"role": "user", "content": "hi"}], "stream": true}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = body_string(response).await;
    assert!(body.contains("\"content\":\"Hel\""), "{body}");
    assert!(body.contains("\"content\":\"lo\""), "{body}");
    assert!(body.contains("\"finish_reason\":\"stop\""), "{body}");
    assert!(body.ends_with("data: [DONE]\n\n"), "{body}");
}

async fn post_messages(state: AppState, body: Value) -> axum::http::Response<Body> {
    api::router(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/messages")
                .header(header::CONTENT_TYPE, "application/json")
                .header("anthropic-version", "2023-06-01")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn anthropic_inbound_via_openai_non_streaming() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-1",
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 25, "completion_tokens": 10, "total_tokens": 35}
        })))
        .mount(&server)
        .await;

    let response = post_messages(
        state_for(&server.uri()),
        json!({"model": "gpt-4o-mini", "max_tokens": 1024, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = serde_json::from_str(&body_string(response).await).unwrap();
    assert_eq!(body["type"], "message");
    assert_eq!(body["content"][0]["text"], "Hello");
    assert_eq!(body["stop_reason"], "end_turn");
    assert_eq!(body["usage"]["input_tokens"], 25);
    assert_eq!(body["usage"]["output_tokens"], 10);
}

#[tokio::test]
async fn anthropic_inbound_via_gemini_streaming() {
    let server = MockServer::start().await;
    let sse = concat!(
        "data: {\"responseId\":\"r1\",\"modelVersion\":\"gemini-2.5-flash\",\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"Hel\"}],\"role\":\"model\"},\"index\":0}]}\n\n",
        "data: {\"responseId\":\"r1\",\"modelVersion\":\"gemini-2.5-flash\",\"candidates\":[{\"content\":{\"parts\":[{\"text\":\"lo\"}],\"role\":\"model\"},\"finishReason\":\"STOP\",\"index\":0}],\"usageMetadata\":{\"promptTokenCount\":25,\"candidatesTokenCount\":10,\"totalTokenCount\":35}}\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/models/gemini-2.5-flash:streamGenerateContent"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;

    let response = post_messages(
        state_for(&server.uri()),
        json!({"model": "gemini-2.5-flash", "max_tokens": 1024, "stream": true, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = body_string(response).await;
    assert!(body.starts_with("event: message_start"), "{body}");
    assert!(body.contains("\"type\":\"text_delta\""), "{body}");
    assert!(body.contains("\"text\":\"Hel\""), "{body}");
    assert!(body.contains("\"stop_reason\":\"end_turn\""), "{body}");
    assert!(
        body.trim_end().ends_with("\"type\":\"message_stop\"}"),
        "{body}"
    );
}

#[tokio::test]
async fn anthropic_inbound_error_envelope() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(401).set_body_json(json!({
            "error": {"message": "bad key", "type": "invalid_request_error"}
        })))
        .mount(&server)
        .await;

    let response = post_messages(
        state_for(&server.uri()),
        json!({"model": "gpt-4o-mini", "max_tokens": 1024, "messages": [{"role": "user", "content": "hi"}]}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let body: Value = serde_json::from_str(&body_string(response).await).unwrap();
    assert_eq!(body["type"], "error");
    assert_eq!(body["error"]["type"], "invalid_request_error");
    assert_eq!(body["error"]["message"], "bad key");
}

async fn post_generate_content(
    state: AppState,
    path: &str,
    body: Value,
) -> axum::http::Response<Body> {
    api::router(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri(path)
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn gemini_inbound_via_openai_non_streaming() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "chatcmpl-1",
            "model": "gpt-4o-mini",
            "choices": [{"index": 0, "message": {"role": "assistant", "content": "Hello"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 25, "completion_tokens": 10, "total_tokens": 35}
        })))
        .mount(&server)
        .await;

    let response = post_generate_content(
        state_for(&server.uri()),
        "/v1beta/models/gpt-4o-mini:generateContent",
        json!({"contents": [{"parts": [{"text": "hi"}]}]}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = serde_json::from_str(&body_string(response).await).unwrap();
    assert_eq!(
        body["candidates"][0]["content"]["parts"][0]["text"],
        "Hello"
    );
    assert_eq!(body["candidates"][0]["finishReason"], "STOP");
    assert_eq!(body["usageMetadata"]["promptTokenCount"], 25);
    assert_eq!(body["usageMetadata"]["totalTokenCount"], 35);
}

#[tokio::test]
async fn gemini_inbound_via_anthropic_streaming() {
    let server = MockServer::start().await;
    let sse = concat!(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-sonnet-4-5\",\"usage\":{\"input_tokens\":25,\"output_tokens\":1}}}\n\n",
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hel\"}}\n\n",
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":42}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;

    let response = post_generate_content(
        state_for(&server.uri()),
        "/v1beta/models/claude-sonnet-4-5:streamGenerateContent?alt=sse",
        json!({"contents": [{"parts": [{"text": "hi"}]}]}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = body_string(response).await;
    assert!(body.contains("\"text\":\"Hel\""), "{body}");
    assert!(body.contains("\"finishReason\":\"STOP\""), "{body}");
    assert!(body.contains("\"totalTokenCount\":67"), "{body}");
    assert!(body.trim_end().ends_with('}'), "{body}");
}

#[tokio::test]
async fn gemini_inbound_error_envelope() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/chat/completions"))
        .respond_with(ResponseTemplate::new(401).set_body_json(json!({
            "error": {"message": "bad key", "type": "invalid_request_error"}
        })))
        .mount(&server)
        .await;

    let response = post_generate_content(
        state_for(&server.uri()),
        "/v1beta/models/gpt-4o-mini:generateContent",
        json!({"contents": [{"parts": [{"text": "hi"}]}]}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let body: Value = serde_json::from_str(&body_string(response).await).unwrap();
    assert_eq!(body["error"]["code"], 401);
    assert_eq!(body["error"]["status"], "UNAUTHENTICATED");
    assert_eq!(body["error"]["message"], "bad key");
}

async fn post_responses(state: AppState, body: Value) -> axum::http::Response<Body> {
    api::router(state)
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/responses")
                .header(header::CONTENT_TYPE, "application/json")
                .body(Body::from(body.to_string()))
                .unwrap(),
        )
        .await
        .unwrap()
}

#[tokio::test]
async fn responses_inbound_via_openai_non_streaming() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(200).set_body_json(json!({
            "id": "resp_1",
            "object": "response",
            "model": "gpt-4o-mini",
            "status": "completed",
            "output": [{"id": "msg_1", "type": "message", "status": "completed", "role": "assistant", "content": [{"type": "output_text", "text": "Hello", "annotations": []}]}],
            "usage": {"input_tokens": 25, "output_tokens": 10, "total_tokens": 35}
        })))
        .mount(&server)
        .await;

    let response = post_responses(
        state_for(&server.uri()),
        json!({"model": "gpt-4o-mini", "input": "hi"}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body: Value = serde_json::from_str(&body_string(response).await).unwrap();
    assert_eq!(body["object"], "response");
    assert_eq!(body["output"][0]["content"][0]["text"], "Hello");
    assert_eq!(body["status"], "completed");
    assert_eq!(body["usage"]["total_tokens"], 35);
}

#[tokio::test]
async fn responses_inbound_via_anthropic_streaming() {
    let server = MockServer::start().await;
    let sse = concat!(
        "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{\"id\":\"msg_1\",\"model\":\"claude-sonnet-4-5\",\"usage\":{\"input_tokens\":25,\"output_tokens\":1}}}\n\n",
        "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":0,\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n",
        "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":0,\"delta\":{\"type\":\"text_delta\",\"text\":\"Hel\"}}\n\n",
        "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":0}\n\n",
        "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\"end_turn\"},\"usage\":{\"output_tokens\":42}}\n\n",
        "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n"
    );
    Mock::given(method("POST"))
        .and(path("/messages"))
        .respond_with(ResponseTemplate::new(200).set_body_raw(sse, "text/event-stream"))
        .mount(&server)
        .await;

    let response = post_responses(
        state_for(&server.uri()),
        json!({"model": "claude-sonnet-4-5", "input": "hi", "stream": true}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::OK);
    let body = body_string(response).await;
    assert!(body.starts_with("event: response.created"), "{body}");
    assert!(body.contains("response.output_text.delta"), "{body}");
    assert!(body.contains("\"delta\":\"Hel\""), "{body}");
    assert!(body.contains("response.completed"), "{body}");
    assert!(body.contains("\"total_tokens\":67"), "{body}");
}

#[tokio::test]
async fn responses_inbound_error_envelope() {
    let server = MockServer::start().await;
    Mock::given(method("POST"))
        .and(path("/responses"))
        .respond_with(ResponseTemplate::new(401).set_body_json(json!({
            "error": {"message": "bad key", "type": "invalid_request_error", "code": "invalid_api_key"}
        })))
        .mount(&server)
        .await;

    let response = post_responses(
        state_for(&server.uri()),
        json!({"model": "gpt-4o-mini", "input": "hi"}),
    )
    .await;

    assert_eq!(response.status(), StatusCode::UNAUTHORIZED);
    let body: Value = serde_json::from_str(&body_string(response).await).unwrap();
    assert_eq!(body["error"]["message"], "bad key");
    assert_eq!(body["error"]["type"], "invalid_request_error");
}
