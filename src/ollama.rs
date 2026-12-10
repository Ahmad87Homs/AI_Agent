use anyhow::{Context, Result, anyhow};
use serde::{Deserialize, Serialize};
use serde_json::Value;

/// A chat message in Ollama's `/api/chat` format.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Message {
    pub role: String,
    #[serde(default)]
    pub content: String,
    #[serde(default)]
    pub tool_calls: Option<Vec<ToolCall>>,
    #[serde(default)]
    pub tool_name: Option<String>,
}

impl Message {
    pub fn system(text: impl Into<String>) -> Self {
        Self {
            role: "system".into(),
            content: text.into(),
            ..Default::default()
        }
    }

    pub fn user(text: impl Into<String>) -> Self {
        Self {
            role: "user".into(),
            content: text.into(),
            ..Default::default()
        }
    }

    pub fn assistant(text: impl Into<String>) -> Self {
        Self {
            role: "assistant".into(),
            content: text.into(),
            ..Default::default()
        }
    }

    pub fn tool(tool_name: impl Into<String>, text: impl Into<String>) -> Self {
        Self {
            role: "tool".into(),
            content: text.into(),
            tool_name: Some(tool_name.into()),
            ..Default::default()
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ToolCall {
    pub function: FunctionCall,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FunctionCall {
    pub name: String,
    #[serde(default)]
    pub arguments: Value,
}

/// HTTP client for a local Ollama server.
pub struct OllamaClient {
    http: reqwest::Client,
    base_url: String,
}

impl OllamaClient {
    pub fn new(base_url: impl Into<String>) -> Self {
        let base_url = base_url.into();
        Self {
            http: reqwest::Client::new(),
            base_url: base_url.trim_end_matches('/').to_string(),
        }
    }

    pub async fn chat(
        &self,
        model: &str,
        messages: &[Message],
        tools: &[Value],
    ) -> Result<Message> {
        let url = format!("{}/api/chat", self.base_url);
        let body = chat_request_body(model, messages, tools);
        let response = self
            .http
            .post(&url)
            .json(&body)
            .send()
            .await
            .with_context(|| {
                format!("could not reach Ollama at {url} - is `ollama serve` running?")
            })?;
        let status = response.status();
        let value: Value = response
            .json()
            .await
            .context("Ollama returned a response that was not JSON")?;
        if !status.is_success() {
            let detail = value
                .get("error")
                .and_then(Value::as_str)
                .unwrap_or("no error detail");
            return Err(anyhow!("Ollama API error ({status}): {detail}"));
        }
        parse_chat_response(&value)
    }
}

/// The JSON body for a non-streaming `/api/chat` request.
pub fn chat_request_body(model: &str, messages: &[Message], tools: &[Value]) -> Value {
    let mut body = serde_json::json!({
        "model": model,
        "messages": messages,
        "stream": false,
    });
    if !tools.is_empty() {
        body["tools"] = Value::Array(tools.to_vec());
    }
    body
}

/// Turn an `/api/chat` response body into the assistant message.
pub fn parse_chat_response(body: &Value) -> Result<Message> {
    if let Some(error) = body.get("error").and_then(Value::as_str) {
        return Err(anyhow!("Ollama API error: {error}"));
    }
    let message = body
        .get("message")
        .ok_or_else(|| anyhow!("Ollama response is missing the `message` field"))?;
    serde_json::from_value(message.clone()).context("could not parse the Ollama message")
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn request_body_sets_model_and_disables_streaming() {
        let body = chat_request_body("qwen3.5:4b", &[Message::user("hi")], &[]);
        assert_eq!(body["model"], "qwen3.5:4b");
        assert_eq!(body["stream"], false);
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "hi");
        assert!(
            body.get("tools").is_none(),
            "empty tool list should be omitted"
        );
    }

    #[test]
    fn request_body_includes_tools_when_provided() {
        let tools = vec![json!({
            "type": "function",
            "function": { "name": "current_time", "description": "time", "parameters": { "type": "object" } }
        })];
        let body = chat_request_body("m", &[], &tools);
        assert_eq!(body["tools"][0]["function"]["name"], "current_time");
    }

    #[test]
    fn tool_messages_serialize_with_tool_name() {
        let body = chat_request_body(
            "m",
            &[Message::tool("current_time", "2026-01-01T00:00:00+00:00")],
            &[],
        );
        assert_eq!(body["messages"][0]["role"], "tool");
        assert_eq!(body["messages"][0]["tool_name"], "current_time");
        assert_eq!(body["messages"][0]["content"], "2026-01-01T00:00:00+00:00");
    }

    #[test]
    fn parse_response_extracts_plain_content() {
        let body = json!({
            "model": "m",
            "message": { "role": "assistant", "content": "Hello there" },
            "done": true
        });
        let message = parse_chat_response(&body).unwrap();
        assert_eq!(message.role, "assistant");
        assert_eq!(message.content, "Hello there");
        assert!(message.tool_calls.is_none());
    }

    #[test]
    fn parse_response_extracts_tool_calls() {
        let body = json!({
            "model": "m",
            "message": {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "function": {
                        "name": "read_file",
                        "arguments": { "path": "notes.txt" }
                    }
                }]
            },
            "done": true
        });
        let message = parse_chat_response(&body).unwrap();
        let calls = message.tool_calls.expect("tool calls");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].function.name, "read_file");
        assert_eq!(calls[0].function.arguments["path"], "notes.txt");
    }

    #[test]
    fn parse_response_surfaces_ollama_errors() {
        let body = json!({ "error": "model 'nope' not found" });
        let err = parse_chat_response(&body).unwrap_err();
        assert!(err.to_string().contains("not found"), "error: {err}");
    }

    #[test]
    fn parse_response_requires_message_field() {
        let err = parse_chat_response(&json!({ "done": true })).unwrap_err();
        assert!(err.to_string().contains("message"), "error: {err}");
    }
}
