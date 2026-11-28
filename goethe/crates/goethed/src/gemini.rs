// Pure translation between the Gemini v1beta generateContent shape and goethe's local chat completions shape.

use serde_json::{json, Value};

#[derive(Debug)]
pub enum GeminiError {
    BadRequest(String),
    NotFound(String),
}

impl GeminiError {
    pub fn status(&self) -> u16 {
        // The Gemini-style HTTP code this error answers with.
        match self {
            GeminiError::BadRequest(_) => 400,
            GeminiError::NotFound(_) => 404,
        }
    }

    pub fn body(&self) -> Value {
        // Gemini's own error envelope, never the engine's.
        let (code, message, status) = match self {
            GeminiError::BadRequest(m) => (400, m.as_str(), "INVALID_ARGUMENT"),
            GeminiError::NotFound(m) => (404, m.as_str(), "NOT_FOUND"),
        };
        json!({"error": {"code": code, "message": message, "status": status}})
    }
}

pub fn parse_target(path: &str) -> Option<(String, bool)> {
    // "/v1beta/models/{model}:generateContent" or ":streamGenerateContent" into (model, stream).
    let rest = path.strip_prefix("/v1beta/models/")?;
    let (model, action) = rest.split_once(':')?;
    let stream = match action {
        "generateContent" => false,
        "streamGenerateContent" => true,
        _ => return None,
    };
    (!model.is_empty()).then(|| (percent_decode(model), stream))
}

fn percent_decode(s: &str) -> String {
    // Model ids in Gemini CLI requests are plain ASCII; this covers the rare escaped slash.
    let bytes = s.as_bytes();
    let mut out = Vec::with_capacity(bytes.len());
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'%' && i + 2 < bytes.len() {
            if let Ok(byte) = u8::from_str_radix(&s[i + 1..i + 3], 16) {
                out.push(byte);
                i += 3;
                continue;
            }
        }
        out.push(bytes[i]);
        i += 1;
    }
    String::from_utf8_lossy(&out).into_owned()
}

pub fn accepted_goethe_key(raw: &str) -> Option<&str> {
    // Gemini CLI sends the key as x-goog-api-key or ?key=; only a real goethe key is ever used from there.
    let trimmed = raw.trim();
    trimmed.starts_with("goethe_sk_").then_some(trimmed)
}

fn parts_text(parts: Option<&Value>) -> String {
    // The concatenated text of every text part; non-text parts (inline data, function calls) contribute nothing here.
    parts
        .and_then(Value::as_array)
        .map(|arr| arr.iter().filter_map(|p| p.get("text").and_then(Value::as_str)).collect::<Vec<_>>().join(""))
        .unwrap_or_default()
}

fn has_function_part(parts: Option<&Value>) -> bool {
    // A functionCall or functionResponse part means tool use, which this translation does not support.
    parts
        .and_then(Value::as_array)
        .is_some_and(|arr| arr.iter().any(|p| p.get("functionCall").is_some() || p.get("functionResponse").is_some()))
}

pub fn to_chat_request(model: &str, body: &Value, stream: bool) -> Result<Value, GeminiError> {
    // A Gemini generateContent body into an OpenAI chat completions body; refuses tool use with a clear 400.
    let has_tools = body.get("tools").and_then(Value::as_array).is_some_and(|t| !t.is_empty());
    if has_tools {
        return Err(GeminiError::BadRequest("function calling via the Gemini translation is not supported".to_string()));
    }
    let mut messages = Vec::new();
    if let Some(sys) = body.get("systemInstruction") {
        let text = parts_text(sys.get("parts"));
        if !text.is_empty() {
            messages.push(json!({"role": "system", "content": text}));
        }
    }
    let contents = body.get("contents").and_then(Value::as_array).cloned().unwrap_or_default();
    for turn in &contents {
        let parts = turn.get("parts");
        if has_function_part(parts) {
            return Err(GeminiError::BadRequest("function calling via the Gemini translation is not supported".to_string()));
        }
        let role = if turn.get("role").and_then(Value::as_str) == Some("model") { "assistant" } else { "user" };
        messages.push(json!({"role": role, "content": parts_text(parts)}));
    }
    if messages.iter().all(|m| m.get("role").and_then(Value::as_str) == Some("system")) {
        return Err(GeminiError::BadRequest("contents must have at least one turn with text".to_string()));
    }
    let mut req = json!({"model": model, "messages": messages, "stream": stream});
    if let Some(cfg) = body.get("generationConfig") {
        if let Some(v) = cfg.get("temperature") {
            req["temperature"] = v.clone();
        }
        if let Some(v) = cfg.get("topP") {
            req["top_p"] = v.clone();
        }
        if let Some(v) = cfg.get("maxOutputTokens") {
            req["max_tokens"] = v.clone();
        }
        if let Some(v) = cfg.get("stopSequences") {
            req["stop"] = v.clone();
        }
    }
    Ok(req)
}

fn finish_reason(raw: &str) -> &'static str {
    // OpenAI's finish reasons mapped onto Gemini's vocabulary.
    match raw {
        "stop" => "STOP",
        "length" => "MAX_TOKENS",
        "content_filter" => "SAFETY",
        _ => "OTHER",
    }
}

fn usage_metadata(usage: &Value) -> Value {
    json!({
        "promptTokenCount": usage.get("prompt_tokens").cloned().unwrap_or(json!(0)),
        "candidatesTokenCount": usage.get("completion_tokens").cloned().unwrap_or(json!(0)),
        "totalTokenCount": usage.get("total_tokens").cloned().unwrap_or(json!(0)),
    })
}

pub fn from_chat_response(resp: &Value) -> Value {
    // An OpenAI chat completion reply into the Gemini generateContent reply shape.
    let choice = resp.get("choices").and_then(Value::as_array).and_then(|a| a.first());
    let text = choice.and_then(|c| c.get("message")).and_then(|m| m.get("content")).and_then(Value::as_str).unwrap_or("");
    let reason = choice.and_then(|c| c.get("finish_reason")).and_then(Value::as_str).map_or("STOP", finish_reason);
    let mut out = json!({
        "candidates": [{
            "content": {"role": "model", "parts": [{"text": text}]},
            "finishReason": reason,
            "index": 0,
        }],
    });
    if let Some(u) = resp.get("usage") {
        out["usageMetadata"] = usage_metadata(u);
    }
    out
}

pub fn from_chat_chunk(chunk: &Value) -> Option<Value> {
    // One OpenAI streaming delta into one Gemini streaming candidate; None for a chunk with nothing to say.
    let choice = chunk.get("choices").and_then(Value::as_array).and_then(|a| a.first())?;
    let delta_text = choice.get("delta").and_then(|d| d.get("content")).and_then(Value::as_str).unwrap_or("");
    let finish = choice.get("finish_reason").and_then(Value::as_str);
    if delta_text.is_empty() && finish.is_none() {
        return None;
    }
    let mut candidate = json!({"content": {"role": "model", "parts": [{"text": delta_text}]}, "index": 0});
    if let Some(f) = finish {
        candidate["finishReason"] = json!(finish_reason(f));
    }
    let mut out = json!({"candidates": [candidate]});
    if let Some(u) = chunk.get("usage") {
        out["usageMetadata"] = usage_metadata(u);
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_generate_and_stream_targets() {
        assert_eq!(parse_target("/v1beta/models/org%2Fhaiku:generateContent"), Some(("org/haiku".to_string(), false)));
        assert_eq!(parse_target("/v1beta/models/haiku:streamGenerateContent"), Some(("haiku".to_string(), true)));
        assert_eq!(parse_target("/v1beta/models/haiku:countTokens"), None);
        assert_eq!(parse_target("/v1beta/models/:generateContent"), None);
        assert_eq!(parse_target("/v1/chat/completions"), None);
    }

    #[test]
    fn only_a_goethe_key_is_accepted_from_gemini_headers() {
        assert_eq!(accepted_goethe_key("goethe_sk_abc"), Some("goethe_sk_abc"));
        assert_eq!(accepted_goethe_key("  goethe_sk_abc  "), Some("goethe_sk_abc"));
        assert_eq!(accepted_goethe_key("AIzaSyFakeGoogleKey"), None);
        assert_eq!(accepted_goethe_key(""), None);
    }

    #[test]
    fn translates_single_turn_text() {
        let body = json!({"contents": [{"role": "user", "parts": [{"text": "hello"}]}]});
        let req = to_chat_request("org/haiku", &body, false).unwrap();
        assert_eq!(req, json!({"model": "org/haiku", "messages": [{"role": "user", "content": "hello"}], "stream": false}));
    }

    #[test]
    fn translates_system_instruction() {
        let body = json!({
            "systemInstruction": {"parts": [{"text": "be terse"}]},
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
        });
        let req = to_chat_request("m", &body, false).unwrap();
        assert_eq!(
            req["messages"],
            json!([{"role": "system", "content": "be terse"}, {"role": "user", "content": "hi"}])
        );
    }

    #[test]
    fn translates_multi_turn_history() {
        let body = json!({"contents": [
            {"role": "user", "parts": [{"text": "hi"}]},
            {"role": "model", "parts": [{"text": "hello"}]},
            {"role": "user", "parts": [{"text": "how are you"}]},
        ]});
        let req = to_chat_request("m", &body, true).unwrap();
        assert_eq!(req["stream"], json!(true));
        assert_eq!(
            req["messages"],
            json!([
                {"role": "user", "content": "hi"},
                {"role": "assistant", "content": "hello"},
                {"role": "user", "content": "how are you"},
            ])
        );
    }

    #[test]
    fn generation_config_maps_onto_openai_fields() {
        let body = json!({
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "generationConfig": {"temperature": 0.5, "topP": 0.9, "maxOutputTokens": 128, "stopSequences": ["END"]},
        });
        let req = to_chat_request("m", &body, false).unwrap();
        assert_eq!(req["temperature"], json!(0.5));
        assert_eq!(req["top_p"], json!(0.9));
        assert_eq!(req["max_tokens"], json!(128));
        assert_eq!(req["stop"], json!(["END"]));
    }

    #[test]
    fn tool_use_is_a_clear_bad_request_not_a_proxy_attempt() {
        let with_tools = json!({
            "contents": [{"role": "user", "parts": [{"text": "hi"}]}],
            "tools": [{"functionDeclarations": [{"name": "get_weather"}]}],
        });
        assert!(matches!(to_chat_request("m", &with_tools, false), Err(GeminiError::BadRequest(_))));
        let with_call = json!({"contents": [{"role": "model", "parts": [{"functionCall": {"name": "get_weather"}}]}]});
        assert!(matches!(to_chat_request("m", &with_call, false), Err(GeminiError::BadRequest(_))));
    }

    #[test]
    fn empty_contents_is_a_bad_request() {
        let body = json!({"contents": []});
        assert!(matches!(to_chat_request("m", &body, false), Err(GeminiError::BadRequest(_))));
    }

    #[test]
    fn translates_a_full_response_with_usage() {
        let resp = json!({
            "choices": [{"message": {"role": "assistant", "content": "hi there"}, "finish_reason": "stop"}],
            "usage": {"prompt_tokens": 3, "completion_tokens": 2, "total_tokens": 5},
        });
        let out = from_chat_response(&resp);
        assert_eq!(out["candidates"][0]["content"]["parts"][0]["text"], json!("hi there"));
        assert_eq!(out["candidates"][0]["finishReason"], json!("STOP"));
        assert_eq!(out["usageMetadata"]["totalTokenCount"], json!(5));
    }

    #[test]
    fn translates_streaming_chunks_and_drops_empty_ones() {
        let delta = json!({"choices": [{"delta": {"content": "hi"}, "finish_reason": null}]});
        let chunk = from_chat_chunk(&delta).unwrap();
        assert_eq!(chunk["candidates"][0]["content"]["parts"][0]["text"], json!("hi"));
        let done = json!({"choices": [{"delta": {}, "finish_reason": "stop"}]});
        let chunk = from_chat_chunk(&done).unwrap();
        assert_eq!(chunk["candidates"][0]["finishReason"], json!("STOP"));
        let empty = json!({"choices": [{"delta": {}, "finish_reason": null}]});
        assert!(from_chat_chunk(&empty).is_none());
    }

    #[test]
    fn unknown_route_maps_to_a_gemini_not_found_body() {
        let err = GeminiError::NotFound("model x is not available".to_string());
        assert_eq!(err.status(), 404);
        assert_eq!(err.body()["error"]["status"], json!("NOT_FOUND"));
    }
}
