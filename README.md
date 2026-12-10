# ai-agent-rust

A small AI agent in Rust that talks to a local LLM served by
[Ollama](https://ollama.com). It keeps a conversation history, calls tools
(current time, list files, read files) and feeds the results back to the
model until it has an answer.

## Requirements

- Rust 1.85+ (edition 2024)
- Ollama running locally (`ollama serve`) with at least one model pulled
- Optional: Docker + Docker Compose

## Quick start (local)

```powershell
ollama pull qwen3.5:4b
cargo run -- "Use your tools to tell me the time and summarize workspace/notes.txt"
```

Interactive chat:

```powershell
cargo run
```

Inside the REPL:

- `/clear` forgets the conversation
- `/exit` or `/quit` leaves
- `/help` shows the commands

## Quick start (Docker)

Compose starts Ollama, pulls the model once it is healthy, and runs the
agent with `./workspace` mounted at `/workspace`:

```powershell
Copy-Item .env.example .env   # optional: choose a model
docker compose up -d ollama model-puller
docker compose run --rm agent
```

One-shot prompt:

```powershell
docker compose run --rm agent "What files are in the workspace?"
```

The Ollama models live in the `ollama-data` volume, so they survive
container restarts. Put files you want the agent to read in `./workspace`.

## One-command runner

`scripts/run.ps1` does the whole dance: starts Docker Desktop if needed,
boots Ollama, pulls the model, builds the agent and connects it to the
containerised server.

```powershell
powershell -ExecutionPolicy Bypass -File scripts\run.ps1
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -Prompt "summarize notes.txt"
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -Model gemma4:12b -InContainer
powershell -ExecutionPolicy Bypass -File scripts\run.ps1 -NoBuild   # skip cargo build
```

Git Bash / WSL users get the same runner:

```bash
scripts/run.sh                      # interactive, agent on the host
scripts/run.sh "summarize notes.txt"
scripts/run.sh --container          # agent runs inside Docker
```

## Configuration

| Variable | Default | Meaning |
| --- | --- | --- |
| `OLLAMA_BASE_URL` | `http://localhost:11434` | Ollama server URL |
| `OLLAMA_MODEL` | `qwen3.5:4b` | Model name |
| `AGENT_WORKSPACE` | current directory | Root directory tools may read |
| `AGENT_SYSTEM_PROMPT` | built-in | Override the system prompt |
| `AGENT_MAX_TOOL_ROUNDS` | `10` | Tool calls allowed per user turn |

Command-line overrides: `--model <name>` and `--host <url>`. See
`agent --help`.

## Tools

| Tool | Arguments | Behavior |
| --- | --- | --- |
| `current_time` | – | Current local time as RFC 3339 |
| `list_files` | `path` (optional) | List a directory inside the workspace |
| `read_file` | `path` | Read a text file (truncated at 4,000 chars) |

Paths are canonicalized and must stay inside the workspace; anything
outside is rejected and reported back to the model as a tool error.

## How it works

1. `src/cli.rs` parses arguments and picks one-shot or interactive mode.
2. `src/agent.rs` sends the history to the backend, executes any tool
   calls, appends `tool` messages and loops until the model answers.
3. `src/ollama.rs` wraps `POST /api/chat` with `"stream": false` and the
   tool schemas from `src/tools.rs`.

## Tests

```powershell
cargo test
```

Unit tests cover argument parsing, config defaults, request/response
JSON, the tool sandbox, the agent loop (with a scripted backend) and the
binary's `--help` behavior.
