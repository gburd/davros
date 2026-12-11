#!/usr/bin/env bash
# e2e_ollama_api.sh — Ollama's native API (/api/chat, /api/generate,
# /api/embed, /api/tags, /api/show, /api/ps, /api/version) against a real
# model, through curl (the NDJSON wire) and the official `ollama` Python
# client (tests/e2e_ollama_api.py), so a real client's parsing is the judge.
#
# Usage: tests/e2e_ollama_api.sh <model.gguf> [<tool-model.gguf>]
#   The first model (SmolLM2) runs the wire, option, format and model-route
#   checks, and /api/chat against /v1/chat/completions at temperature 0. The
#   second (Qwen3-0.6B), when given, runs the tool-call and think checks.
#   E2E_EMBED_MODEL: an embedding GGUF (Qwen3-Embedding-0.6B) whose /api/embed
#   is compared with /v1/embeddings, on a server started with --models-dir
#   at its directory, so /api/tags lists the files there and a request names
#   one to load it.
#   E2E_PORT (8099; the tool model's server uses E2E_PORT + 1, the embedding
#   model's E2E_PORT + 2), E2E_PYTHON (a python with `ollama`; else python3).
# Not part of `make test` (needs real models).
set -u

MODEL="${1:?usage: e2e_ollama_api.sh <model.gguf> [<tool-model.gguf>]}"
TOOLS_MODEL="${2:-}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8099}"
PORT2=$((PORT + 1))
PORT3=$((PORT + 2))
PY="${E2E_PYTHON:-python3}"

LOG=$(mktemp)
LOG2=$(mktemp)
LOG3=$(mktemp)
PIDS=""
cleanup() {
    for p in $PIDS; do kill -TERM "$p" 2>/dev/null; wait "$p" 2>/dev/null; done
    rm -f "$LOG" "$LOG2" "$LOG3"
}
trap cleanup EXIT

# start <model> <port> <log> [flags...]: a server, its pid added to PIDS; 1 when it never
# answers /health.
start() {
    local m=$1 p=$2 l=$3
    shift 3
    timeout 1500 "$BIN" --model "$m" --port "$p" --server --web-ui off --threads 4 --parallel 2 \
        --no-update-check "$@" > "$l" 2>&1 &
    PIDS="$PIDS $!"
    for _ in $(seq 1 240); do
        if curl -s --max-time 5 -o /dev/null "http://127.0.0.1:$p/health" 2>/dev/null; then
            return 0
        fi
        sleep 0.5
    done
    echo "  [FAIL] server for $m never became ready on port $p"
    tail -20 "$l"
    return 1
}

start "$MODEL" "$PORT" "$LOG" || exit 1
TOOLS_BASE=""
if [ -n "$TOOLS_MODEL" ]; then
    start "$TOOLS_MODEL" "$PORT2" "$LOG2" || exit 1
    TOOLS_BASE="http://127.0.0.1:$PORT2"
fi
EMBED_BASE=""
if [ -n "${E2E_EMBED_MODEL:-}" ]; then
    start "$E2E_EMBED_MODEL" "$PORT3" "$LOG3" --models-dir "$(dirname "$E2E_EMBED_MODEL")" || exit 1
    EMBED_BASE="http://127.0.0.1:$PORT3"
fi

E2E_BASE="http://127.0.0.1:$PORT" E2E_TOOLS_BASE="$TOOLS_BASE" E2E_EMBED_BASE="$EMBED_BASE" \
    timeout 1200 "$PY" tests/e2e_ollama_api.py
rc=$?
if [ $rc -ne 0 ]; then
    echo "--- server log (last 20 lines) ---"
    tail -20 "$LOG"
    if [ -n "$TOOLS_MODEL" ]; then
        echo "--- tool model's server log (last 20 lines) ---"; tail -20 "$LOG2"
    fi
    if [ -n "$EMBED_BASE" ]; then
        echo "--- embedding model's server log (last 20 lines) ---"; tail -20 "$LOG3"
    fi
fi
exit $rc
