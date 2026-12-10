#!/usr/bin/env bash
# Start Ollama in Docker, build the agent and connect to it.
#
# Usage:
#   scripts/run.sh                 # interactive agent on the host
#   scripts/run.sh "hello"         # one-shot prompt
#   scripts/run.sh --container     # run the agent inside Docker
#
# Environment:
#   OLLAMA_MODEL  model to use (default qwen3.5:4b)
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

MODEL="${OLLAMA_MODEL:-qwen3.5:4b}"
IN_CONTAINER=0
if [[ "${1:-}" == "--container" ]]; then
    IN_CONTAINER=1
    shift
fi

if ! docker info >/dev/null 2>&1; then
    echo "Docker engine is not running. Start Docker Desktop and try again." >&2
    exit 1
fi

docker compose up -d ollama model-puller
puller="$(docker compose ps -a -q model-puller)"
if [[ -z "$puller" ]]; then
    echo "The model-puller container was not created." >&2
    exit 1
fi

pull_code="$(docker wait "$puller" | tail -n 1)"
if [[ "$pull_code" != "0" ]]; then
    echo "Model pull failed. Recent logs:" >&2
    docker compose logs --tail 20 model-puller >&2
    exit 1
fi

export OLLAMA_BASE_URL="http://localhost:11434"
export OLLAMA_MODEL="$MODEL"
export AGENT_WORKSPACE="$REPO_ROOT/workspace"

if [[ "$IN_CONTAINER" == "1" ]]; then
    exec docker compose run --rm agent --model "$MODEL" "$@"
fi

BINARY="target/debug/ai-agent-rust"
case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*)
        # Git Bash / MSYS: the Windows build carries an .exe suffix.
        BINARY="$BINARY.exe"
        ;;
    Linux)
        if [[ "$(uname -r)" == *[Mm]icrosoft* ]]; then
            # WSL: reuse the Windows build rather than rebuilding the crate
            # for Linux inside the same target directory.
            if [[ -f "$BINARY.exe" ]]; then
                echo "WSL detected: using the existing Windows build."
                exec "$BINARY.exe" --model "$MODEL" "$@"
            fi
            export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-target/wsl}"
            BINARY="$CARGO_TARGET_DIR/debug/ai-agent-rust"
        fi
        ;;
esac

cargo build
exec "$BINARY" --model "$MODEL" "$@"
