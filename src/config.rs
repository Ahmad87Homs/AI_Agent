use std::path::PathBuf;

pub const DEFAULT_HOST: &str = "http://localhost:11434";
pub const DEFAULT_MODEL: &str = "qwen3.5:4b";
pub const DEFAULT_MAX_TOOL_ROUNDS: usize = 10;
pub const DEFAULT_SYSTEM_PROMPT: &str = "You are a helpful assistant running locally via Ollama. \
Use the provided tools when they help you answer the question. Keep answers concise.";

#[derive(Debug, Clone)]
pub struct Config {
    pub host: String,
    pub model: String,
    pub workspace: PathBuf,
    pub system_prompt: String,
    pub max_tool_rounds: usize,
}

impl Config {
    pub fn from_env() -> Self {
        Self::from_map(|key| std::env::var(key).ok())
    }

    pub fn from_map(get: impl Fn(&str) -> Option<String>) -> Self {
        let host = read(&get, "OLLAMA_BASE_URL").unwrap_or_else(|| DEFAULT_HOST.to_string());
        let host = host.trim_end_matches('/').to_string();
        let model = read(&get, "OLLAMA_MODEL").unwrap_or_else(|| DEFAULT_MODEL.to_string());
        let workspace =
            PathBuf::from(read(&get, "AGENT_WORKSPACE").unwrap_or_else(|| ".".to_string()));
        let system_prompt =
            read(&get, "AGENT_SYSTEM_PROMPT").unwrap_or_else(|| DEFAULT_SYSTEM_PROMPT.to_string());
        let max_tool_rounds = read(&get, "AGENT_MAX_TOOL_ROUNDS")
            .and_then(|value| value.parse().ok())
            .unwrap_or(DEFAULT_MAX_TOOL_ROUNDS);
        Self {
            host,
            model,
            workspace,
            system_prompt,
            max_tool_rounds,
        }
    }
}

fn read(get: &impl Fn(&str) -> Option<String>, key: &str) -> Option<String> {
    get(key)
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn config_from(pairs: &[(&str, &str)]) -> Config {
        let map: HashMap<String, String> = pairs
            .iter()
            .map(|(k, v)| (k.to_string(), v.to_string()))
            .collect();
        Config::from_map(move |key| map.get(key).cloned())
    }

    #[test]
    fn defaults_are_used_when_nothing_is_set() {
        let config = config_from(&[]);
        assert_eq!(config.host, DEFAULT_HOST);
        assert_eq!(config.model, DEFAULT_MODEL);
        assert_eq!(config.workspace, PathBuf::from("."));
        assert_eq!(config.system_prompt, DEFAULT_SYSTEM_PROMPT);
        assert_eq!(config.max_tool_rounds, DEFAULT_MAX_TOOL_ROUNDS);
    }

    #[test]
    fn environment_overrides_are_honored() {
        let config = config_from(&[
            ("OLLAMA_BASE_URL", "http://gpu-box:11434"),
            ("OLLAMA_MODEL", "gemma4:12b"),
            ("AGENT_WORKSPACE", "/data/notes"),
            ("AGENT_SYSTEM_PROMPT", "Be terse."),
            ("AGENT_MAX_TOOL_ROUNDS", "3"),
        ]);
        assert_eq!(config.host, "http://gpu-box:11434");
        assert_eq!(config.model, "gemma4:12b");
        assert_eq!(config.workspace, PathBuf::from("/data/notes"));
        assert_eq!(config.system_prompt, "Be terse.");
        assert_eq!(config.max_tool_rounds, 3);
    }

    #[test]
    fn host_trailing_slash_is_trimmed() {
        let config = config_from(&[("OLLAMA_BASE_URL", "http://localhost:11434/")]);
        assert_eq!(config.host, "http://localhost:11434");
    }

    #[test]
    fn blank_values_fall_back_to_defaults() {
        let config = config_from(&[
            ("OLLAMA_BASE_URL", "   "),
            ("OLLAMA_MODEL", ""),
            ("AGENT_MAX_TOOL_ROUNDS", "not-a-number"),
        ]);
        assert_eq!(config.host, DEFAULT_HOST);
        assert_eq!(config.model, DEFAULT_MODEL);
        assert_eq!(config.max_tool_rounds, DEFAULT_MAX_TOOL_ROUNDS);
    }
}
