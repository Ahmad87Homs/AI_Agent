use std::io::Write;

use anyhow::{Result, anyhow};
use serde_json::Value;

use crate::ollama::{Message, OllamaClient};
use crate::tools::ToolContext;

impl ChatBackend for OllamaClient {
    async fn chat(&self, model: &str, messages: &[Message], tools: &[Value]) -> Result<Message> {
        OllamaClient::chat(self, model, messages, tools).await
    }
}

/// Anything that can answer a chat request: the real Ollama client in
/// production, a scripted fake in tests.
// We only run one request at a time in this CLI, so Send futures are not needed.
#[allow(async_fn_in_trait)]
pub trait ChatBackend {
    async fn chat(&self, model: &str, messages: &[Message], tools: &[Value]) -> Result<Message>;
}

pub struct Agent<B: ChatBackend> {
    backend: B,
    model: String,
    tools: ToolContext,
    system_prompt: String,
    max_tool_rounds: usize,
    messages: Vec<Message>,
}

impl<B: ChatBackend> Agent<B> {
    pub fn new(
        backend: B,
        model: impl Into<String>,
        tools: ToolContext,
        system_prompt: impl Into<String>,
    ) -> Self {
        let system_prompt = system_prompt.into();
        Self {
            backend,
            model: model.into(),
            tools,
            messages: vec![Message::system(system_prompt.clone())],
            system_prompt,
            max_tool_rounds: crate::config::DEFAULT_MAX_TOOL_ROUNDS,
        }
    }

    pub fn with_max_tool_rounds(mut self, rounds: usize) -> Self {
        self.max_tool_rounds = rounds;
        self
    }

    pub fn messages(&self) -> &[Message] {
        &self.messages
    }

    pub fn reset(&mut self) {
        self.messages = vec![Message::system(self.system_prompt.clone())];
    }

    /// Send one user turn, running tools until the model produces an
    /// answer or the tool-round budget is exhausted.
    pub async fn send(&mut self, input: &str, out: &mut impl Write) -> Result<()> {
        self.messages.push(Message::user(input));
        let tool_schemas = crate::tools::definitions();

        for _ in 0..=self.max_tool_rounds {
            let reply = self
                .backend
                .chat(&self.model, &self.messages, &tool_schemas)
                .await?;
            let tool_calls = reply.tool_calls.clone().unwrap_or_default();
            self.messages.push(reply.clone());

            if tool_calls.is_empty() {
                if !reply.content.is_empty() {
                    writeln!(out, "{}", reply.content)?;
                }
                return Ok(());
            }

            for call in tool_calls {
                let result = crate::tools::dispatch(
                    &self.tools,
                    &call.function.name,
                    &call.function.arguments,
                )
                .unwrap_or_else(|err| format!("tool error: {err}"));
                self.messages
                    .push(Message::tool(call.function.name, result));
            }
        }

        Err(anyhow!(
            "agent exceeded {} tool rounds without producing a final answer",
            self.max_tool_rounds
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ollama::{FunctionCall, ToolCall};
    use crate::tools::ToolContext;
    use anyhow::anyhow;
    use serde_json::json;
    use std::collections::VecDeque;
    use std::sync::Mutex;

    struct ScriptedBackend {
        replies: Mutex<VecDeque<Message>>,
    }

    impl ScriptedBackend {
        fn new(replies: Vec<Message>) -> Self {
            Self {
                replies: Mutex::new(replies.into()),
            }
        }
    }

    impl ChatBackend for ScriptedBackend {
        async fn chat(
            &self,
            _model: &str,
            _messages: &[Message],
            _tools: &[Value],
        ) -> Result<Message> {
            self.replies
                .lock()
                .unwrap()
                .pop_front()
                .ok_or_else(|| anyhow!("no scripted replies left"))
        }
    }

    struct AlwaysToolBackend;

    impl ChatBackend for AlwaysToolBackend {
        async fn chat(
            &self,
            _model: &str,
            _messages: &[Message],
            _tools: &[Value],
        ) -> Result<Message> {
            Ok(Message {
                role: "assistant".into(),
                content: String::new(),
                tool_calls: Some(vec![ToolCall {
                    function: FunctionCall {
                        name: "current_time".into(),
                        arguments: json!({}),
                    },
                }]),
                tool_name: None,
            })
        }
    }

    fn tool_reply(name: &str, arguments: Value) -> Message {
        Message {
            role: "assistant".into(),
            content: String::new(),
            tool_calls: Some(vec![ToolCall {
                function: FunctionCall {
                    name: name.into(),
                    arguments,
                },
            }]),
            tool_name: None,
        }
    }

    fn agent<B: ChatBackend>(backend: B) -> Agent<B> {
        Agent::new(
            backend,
            "test-model",
            ToolContext::new(std::env::temp_dir()),
            "You are a test agent.",
        )
    }

    #[tokio::test]
    async fn plain_reply_is_written_and_kept_in_history() {
        let mut agent = agent(ScriptedBackend::new(vec![Message::assistant("hello back")]));
        let mut out = Vec::new();
        agent.send("hi", &mut out).await.unwrap();
        assert_eq!(String::from_utf8(out).unwrap(), "hello back\n");
        let roles: Vec<&str> = agent.messages().iter().map(|m| m.role.as_str()).collect();
        assert_eq!(roles, vec!["system", "user", "assistant"]);
    }

    #[tokio::test]
    async fn tool_calls_run_and_feed_results_back() {
        let backend = ScriptedBackend::new(vec![
            tool_reply("current_time", json!({})),
            Message::assistant("done"),
        ]);
        let mut agent = agent(backend);
        let mut out = Vec::new();
        agent.send("what time is it?", &mut out).await.unwrap();

        assert_eq!(String::from_utf8(out).unwrap(), "done\n");
        let messages = agent.messages();
        assert_eq!(messages.len(), 5);
        assert_eq!(messages[3].role, "tool");
        assert_eq!(messages[3].tool_name.as_deref(), Some("current_time"));
        chrono::DateTime::parse_from_rfc3339(messages[3].content.trim())
            .expect("tool output should be a timestamp");
    }

    #[tokio::test]
    async fn tool_errors_are_reported_back_to_the_model() {
        let backend = ScriptedBackend::new(vec![
            tool_reply("no_such_tool", json!({})),
            Message::assistant("sorry"),
        ]);
        let mut agent = agent(backend);
        agent.send("try something", &mut Vec::new()).await.unwrap();

        let tool_message = &agent.messages()[3];
        assert!(
            tool_message.content.contains("unknown tool"),
            "{}",
            tool_message.content
        );
    }

    #[tokio::test]
    async fn runaway_tool_loop_stops_at_the_budget() {
        let mut agent = agent(AlwaysToolBackend).with_max_tool_rounds(2);
        let err = agent
            .send("loop forever", &mut Vec::new())
            .await
            .unwrap_err();
        assert!(err.to_string().contains("tool rounds"), "error: {err}");
    }

    #[tokio::test]
    async fn reset_keeps_only_the_system_prompt() {
        let mut agent = agent(ScriptedBackend::new(vec![Message::assistant("hi")]));
        agent.send("hello", &mut Vec::new()).await.unwrap();
        agent.reset();
        assert_eq!(agent.messages().len(), 1);
        assert_eq!(agent.messages()[0].role, "system");
        assert_eq!(agent.messages()[0].content, "You are a test agent.");
    }
}
