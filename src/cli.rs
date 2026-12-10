#[derive(Debug, Default, PartialEq, Eq)]
pub struct Options {
    pub model: Option<String>,
    pub host: Option<String>,
    pub prompt: Option<String>,
}

#[derive(Debug, PartialEq, Eq)]
pub enum Command {
    Help,
    Run(Options),
}

/// Parse arguments (without the program name).
pub fn parse_args<I>(args: I) -> Result<Command, String>
where
    I: IntoIterator<Item = String>,
{
    let mut options = Options::default();
    let mut prompt_words: Vec<String> = Vec::new();
    let mut in_prompt = false;
    let mut args = args.into_iter();

    while let Some(arg) = args.next() {
        if in_prompt {
            prompt_words.push(arg);
            continue;
        }
        if arg == "-h" || arg == "--help" {
            return Ok(Command::Help);
        }
        if let Some(value) = arg.strip_prefix("--model=") {
            options.model = Some(required_value("--model", value)?);
        } else if let Some(value) = arg.strip_prefix("--host=") {
            options.host = Some(required_value("--host", value)?);
        } else if arg == "--model" {
            options.model = Some(next_value("--model", &mut args)?);
        } else if arg == "--host" {
            options.host = Some(next_value("--host", &mut args)?);
        } else if arg.starts_with('-') {
            return Err(format!("unknown option: {arg}"));
        } else {
            in_prompt = true;
            prompt_words.push(arg);
        }
    }

    if !prompt_words.is_empty() {
        options.prompt = Some(prompt_words.join(" "));
    }
    Ok(Command::Run(options))
}

fn required_value(flag: &str, value: impl Into<String>) -> Result<String, String> {
    let value = value.into();
    if value.is_empty() {
        Err(format!("{flag} requires a value"))
    } else {
        Ok(value)
    }
}

fn next_value<I>(flag: &str, args: &mut I) -> Result<String, String>
where
    I: Iterator<Item = String>,
{
    args.next()
        .ok_or_else(|| format!("{flag} requires a value"))
}

pub fn help_text() -> &'static str {
    "\
AI agent for a local LLM served by Ollama.

Usage:
  agent                     Start an interactive chat
  agent <prompt...>         Send one prompt and exit

Options:
  --model <name>            Ollama model to use        (env: OLLAMA_MODEL)
  --host <url>              Ollama server URL          (env: OLLAMA_BASE_URL)
  -h, --help                Show this help

Environment:
  OLLAMA_BASE_URL           default http://localhost:11434
  OLLAMA_MODEL              default qwen3.5:4b
  AGENT_WORKSPACE           directory the tools may read (default: current directory)
  AGENT_SYSTEM_PROMPT       override the system prompt
  AGENT_MAX_TOOL_ROUNDS     tool calls allowed per turn (default 10)
"
}

#[cfg(test)]
mod tests {
    use super::*;

    fn parse(args: &[&str]) -> Result<Command, String> {
        parse_args(args.iter().map(|arg| arg.to_string()))
    }

    #[test]
    fn no_arguments_starts_interactive_mode() {
        assert_eq!(parse(&[]), Ok(Command::Run(Options::default())));
    }

    #[test]
    fn positional_words_become_one_prompt() {
        assert_eq!(
            parse(&["what", "time", "is", "it?"]),
            Ok(Command::Run(Options {
                prompt: Some("what time is it?".into()),
                ..Options::default()
            }))
        );
    }

    #[test]
    fn model_flag_accepts_separate_and_equals_forms() {
        assert_eq!(
            parse(&["--model", "gemma4:12b", "hello"]),
            Ok(Command::Run(Options {
                model: Some("gemma4:12b".into()),
                prompt: Some("hello".into()),
                ..Options::default()
            }))
        );
        assert_eq!(
            parse(&["--model=qwen3.5:4b"]),
            Ok(Command::Run(Options {
                model: Some("qwen3.5:4b".into()),
                ..Options::default()
            }))
        );
    }

    #[test]
    fn host_flag_accepts_separate_and_equals_forms() {
        assert_eq!(
            parse(&["--host", "http://gpu:11434"]),
            Ok(Command::Run(Options {
                host: Some("http://gpu:11434".into()),
                ..Options::default()
            }))
        );
        assert_eq!(
            parse(&["--host=http://gpu:11434"]),
            Ok(Command::Run(Options {
                host: Some("http://gpu:11434".into()),
                ..Options::default()
            }))
        );
    }

    #[test]
    fn help_flag_is_recognized() {
        assert_eq!(parse(&["--help"]), Ok(Command::Help));
        assert_eq!(parse(&["-h"]), Ok(Command::Help));
    }

    #[test]
    fn unknown_option_is_rejected() {
        let err = parse(&["--bogus"]).unwrap_err();
        assert!(err.contains("--bogus"), "error: {err}");
    }

    #[test]
    fn option_without_value_is_rejected() {
        let err = parse(&["--model"]).unwrap_err();
        assert!(err.contains("--model"), "error: {err}");
    }

    #[test]
    fn flags_after_prompt_text_stay_part_of_the_prompt() {
        assert_eq!(
            parse(&["explain", "--model", "foo"]),
            Ok(Command::Run(Options {
                prompt: Some("explain --model foo".into()),
                ..Options::default()
            }))
        );
    }
}
