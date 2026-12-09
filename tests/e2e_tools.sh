#!/usr/bin/env bash
# e2e_tools.sh — structured output (response_format json_schema) and tool
# calls against a real model, through the openai Python client
# (tests/e2e_tools.py; needs `openai` and `jsonschema`).
#
# Usage: tests/e2e_tools.sh <model.gguf> [schema tools reasoning harmony]
#   E2E_PORT (8099), E2E_PYTHON (~/w/venv/bin/python, else python3),
#   E2E_SERVER_ARGS: more server flags, e.g. --chat-template-file for a GGUF
#   whose own template does not render tools (bartowski's Mistral-7B v0.3).
# Not part of `make test` (needs a real model).
set -u

MODEL="${1:?usage: e2e_tools.sh <model.gguf> [checks...]}"
shift
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8099}"
PY="${E2E_PYTHON:-}"
if [ -z "$PY" ]; then
    if [ -x "$HOME/w/venv/bin/python" ]; then PY="$HOME/w/venv/bin/python"; else PY=python3; fi
fi

LOG=$(mktemp)
# shellcheck disable=SC2086 # E2E_SERVER_ARGS is a list of flags
timeout 1200 "$BIN" --model "$MODEL" --port "$PORT" --server --web-ui off --threads 8 \
    --no-update-check ${E2E_SERVER_ARGS:-} > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill -TERM $SERVER_PID 2>/dev/null; wait $SERVER_PID 2>/dev/null; rm -f "$LOG"' EXIT

ready=0
for _ in $(seq 1 240); do
    if curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then ready=1; break; fi
    sleep 0.5
done
if [ "$ready" != "1" ]; then
    echo "  [FAIL] server never became ready on port $PORT"
    tail -20 "$LOG"
    exit 1
fi

E2E_BASE="http://127.0.0.1:$PORT/v1" timeout 900 "$PY" tests/e2e_tools.py "$@"
rc=$?
if [ $rc -ne 0 ]; then
    echo "--- server log (last 30 lines) ---"
    tail -30 "$LOG"
fi
exit $rc
