//! Guards the assumptions baked into the canonical IR types: every dialect
//! fixture must stay valid JSON carrying the fields the IR was modeled on.

use serde_json::Value;

fn fixture(name: &str) -> String {
    let path = format!("{}/tests/fixtures/{name}", env!("CARGO_MANIFEST_DIR"));
    std::fs::read_to_string(path).unwrap_or_else(|e| panic!("{name}: {e}"))
}

fn json_fixture(name: &str) -> Value {
    serde_json::from_str(&fixture(name)).unwrap_or_else(|e| panic!("{name} not valid JSON: {e}"))
}

#[test]
fn openai_chat_fixture_shape() {
    let v = json_fixture("openai_chat_request.json");
    assert_eq!(v["model"], "gpt-4o-mini");
    assert_eq!(v["messages"][0]["role"], "system");
    assert_eq!(v["messages"][2]["tool_calls"][0]["id"], "call_1");
    assert_eq!(v["messages"][3]["role"], "tool");
    assert_eq!(v["tools"][0]["function"]["name"], "get_weather");
    assert_eq!(v["stream"], false);
}

#[test]
fn anthropic_fixture_shape() {
    let v = json_fixture("anthropic_request.json");
    assert!(v["system"].is_string(), "anthropic system is top-level");
    assert!(
        v["max_tokens"].is_number(),
        "anthropic max_tokens is required upstream"
    );
    let assistant = &v["messages"][1]["content"];
    assert_eq!(assistant[0]["type"], "thinking");
    assert!(
        assistant[0]["signature"].is_string(),
        "thinking carries signature"
    );
    assert_eq!(assistant[2]["type"], "tool_use");
    assert_eq!(v["messages"][2]["content"][0]["type"], "tool_result");
    assert_eq!(v["tools"][0]["input_schema"]["type"], "object");
}

#[test]
fn gemini_fixture_shape() {
    let v = json_fixture("gemini_request.json");
    assert!(v["systemInstruction"]["parts"][0]["text"].is_string());
    let model_parts = &v["contents"][1]["parts"];
    assert_eq!(model_parts[0]["thought"], true);
    assert!(model_parts[1]["thoughtSignature"].is_string());
    assert!(model_parts[1]["functionCall"]["args"].is_object());
    assert!(v["contents"][2]["parts"][0]["functionResponse"]["response"].is_object());
    assert_eq!(v["generationConfig"]["maxOutputTokens"], 1024);
}

#[test]
fn openai_responses_fixture_shape() {
    let v = json_fixture("openai_responses_request.json");
    assert!(v["instructions"].is_string());
    let input = v["input"]
        .as_array()
        .expect("responses input is an item array");
    assert_eq!(input[1]["type"], "reasoning");
    assert!(input[1]["encrypted_content"].is_string());
    assert_eq!(input[2]["type"], "function_call");
    assert_eq!(input[3]["type"], "function_call_output");
    assert!(
        v["tools"]
            .as_array()
            .unwrap()
            .iter()
            .any(|t| t["type"] == "web_search_preview"),
        "built-in tools ride alongside functions"
    );
    assert_eq!(v["reasoning"]["effort"], "medium");
    assert_eq!(v["text"]["format"]["type"], "json_schema");
}

#[test]
fn stream_fixtures_carry_terminator_and_usage_markers() {
    let chat = fixture("openai_chat_stream.sse");
    assert!(chat.contains("[DONE]"));
    assert!(
        chat.contains("\"usage\""),
        "chat usage arrives only with include_usage"
    );

    let anthropic = fixture("anthropic_stream.sse");
    assert!(anthropic.contains("message_start"));
    assert!(anthropic.contains("thinking_delta"));
    assert!(anthropic.contains("message_delta"));
    assert!(anthropic.contains("message_stop"));

    let responses = fixture("openai_responses_stream.sse");
    assert!(responses.contains("response.created"));
    assert!(responses.contains("response.output_text.delta"));
    assert!(responses.contains("response.completed"));

    let gemini = fixture("gemini_stream.sse");
    assert!(gemini.contains("usageMetadata"));
    assert!(gemini.contains("\"finishReason\":\"STOP\""));
}
