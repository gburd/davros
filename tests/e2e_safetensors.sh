#!/usr/bin/env bash
# shellcheck disable=SC2015  # pass and fail always succeed: A && pass || fail is if-then-else
# tests/e2e_safetensors.sh: --model on a Hugging Face directory (2026-11-22).
#   - the CLI on the directory prints the same greedy text as on its GGUF;
#   - the server on the directory starts, /v1/models reports
#     "source":"safetensors" and the directory's name as the id, and a
#     chat completion at temperature 0 equals the GGUF server's;
#   - a directory with a broken safetensors header is refused: the CLI
#     exits non-zero with a message, and the server does not start;
#   - with DAVROS_EMBED_HF (a BERT/nomic-bert Hugging Face directory) and
#     DAVROS_EMBED_GGUF (its GGUF): `davros --embed` prints the same vectors
#     from both;
#   - with DAVROS_QUANT_HF (space-separated AWQ, GPTQ or FP8 directories,
#     2026-11-30): each loads, its greedy text names Paris, and the server's
#     /v1/completions at temperature 0 prints the CLI's text.
# Usage: tests/e2e_safetensors.sh <hf-dir> <same-model.gguf>
#   (for example SmolLM2-135M-Instruct and its convert_hf_to_gguf.py BF16
#   GGUF). Skips (exit 0) when the directory is not there.
set -u
HF="${1:?usage: e2e_safetensors.sh <hf-dir> <same-model.gguf>}"
GGUF="${2:?usage: e2e_safetensors.sh <hf-dir> <same-model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8099}"
URL="http://127.0.0.1:$PORT"
PY="${PYTHON:-python3}"
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }

if [ ! -f "$HF/config.json" ] || [ ! -f "$GGUF" ]; then
    echo "  (no Hugging Face directory at $HF or no $GGUF: skipped)"
    echo "=== 0 passed, 0 failed ==="
    exit 0
fi
[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release' first)" >&2; exit 1; }
TMP=$(mktemp -d)
SERVER_PID=
stop_server() { [ -n "$SERVER_PID" ] && { kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; }; SERVER_PID=; }
trap 'stop_server; find "$TMP" -mindepth 0 -delete 2>/dev/null' EXIT

cli() {   # model -> greedy text on stdout
    timeout 300 "$BIN" --model "$1" --prompt "The capital of France is" --max-tokens 24 \
        --temperature 0 --threads 4 --raw-prompt --no-update-check 2>/dev/null \
        | sed -n '/^KV cache:/,/^\[gen\]/p' | grep -v '^KV cache:\|^\[gen\]'
}
start_server() {   # model; 0 when /health answers
    "$BIN" --model "$1" --port "$PORT" --server --web-ui off --no-update-check --threads 4 \
        > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "$URL/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    stop_server   # a slow start would hold the port for the next server
    return 1
}
chat() {   # -> reasoning (a thinking model's, e.g. Qwen3) and assistant content
    curl -s -X POST "$URL/v1/chat/completions" -H "Content-Type: application/json" \
        -d '{"messages":[{"role":"user","content":"Name three colors."}],"max_tokens":24,"temperature":0}' \
        | "$PY" -c 'import json,sys; m=json.load(sys.stdin)["choices"][0]["message"]
print(m.get("reasoning_content") or "", m["content"])'
}

# 1. CLI: same greedy text.
a=$(cli "$HF"); b=$(cli "$GGUF")
[ -n "$a" ] && [ "$a" = "$b" ] && pass "CLI: directory and GGUF print the same greedy text" \
    || fail "CLI: directory '$a' vs GGUF '$b'"

# 2. Server on the directory.
if start_server "$HF/"; then
    pass "server starts on a directory"
    m=$(curl -s "$URL/v1/models")
    name=$(basename "$HF")
    echo "$m" | "$PY" -c "import json,sys; d=json.load(sys.stdin)['data'][0]; sys.exit(0 if d['source']=='safetensors' and d['id']=='$name' else 1)" \
        && pass "/v1/models: source safetensors, id $name" || fail "/v1/models: $m"
    ca=$(chat)
    stop_server
    start_server "$GGUF" || fail "GGUF server starts"
    curl -s "$URL/v1/models" | grep -q '"source":"gguf"' && pass "/v1/models: source gguf" \
        || fail "/v1/models of the GGUF has no source gguf"
    cb=$(chat)
    stop_server
    [ -n "${ca// /}" ] && [ "$ca" = "$cb" ] && pass "server: same chat completion" \
        || fail "server: directory '$ca' vs GGUF '$cb'"
else
    fail "server starts on a directory: $(tail -3 "$TMP/server.log")"
    stop_server
fi

# 3. A broken header: refused, not loaded.
mkdir -p "$TMP/bad"
cp "$HF/config.json" "$HF/tokenizer.json" "$TMP/bad/" 2>/dev/null
printf '\xff\xff\xff\xff\xff\xff\x00\x00{"x":1}' > "$TMP/bad/model.safetensors"
out=$(timeout 60 "$BIN" --model "$TMP/bad" --prompt hi --max-tokens 1 --no-update-check 2>&1); rc=$?
[ $rc -ne 0 ] && echo "$out" | grep -q "header length" && pass "CLI refuses a broken header (exit $rc)" \
    || fail "CLI on a broken header: exit $rc: $(echo "$out" | tail -2)"
if start_server "$TMP/bad"; then fail "server started on a broken header"; else pass "server refuses a broken header"; fi
stop_server

# 4. An embedding model from a directory.
if [ -n "${DAVROS_EMBED_HF:-}" ] && [ -f "${DAVROS_EMBED_HF}/config.json" ] && [ -f "${DAVROS_EMBED_GGUF:-}" ]; then
    T='Hello world'$'\n''naïve café, 東京'
    ea=$(timeout 120 "$BIN" --model "$DAVROS_EMBED_HF" --embed "$T" --threads 4 --no-update-check 2>/dev/null | grep -E '^-?[0-9]')
    eb=$(timeout 120 "$BIN" --model "$DAVROS_EMBED_GGUF" --embed "$T" --threads 4 --no-update-check 2>/dev/null | grep -E '^-?[0-9]')
    [ -n "$ea" ] && [ "$ea" = "$eb" ] && pass "--embed: directory and GGUF print the same vectors" \
        || fail "--embed: directory and GGUF differ"
else
    echo "  (DAVROS_EMBED_HF / DAVROS_EMBED_GGUF not set: embedding check skipped)"
fi

# 5. Quantized checkpoints (AWQ, GPTQ, FP8), repacked at load.
for q in ${DAVROS_QUANT_HF:-}; do
    [ -f "$q/config.json" ] || { fail "DAVROS_QUANT_HF: no config.json in $q"; continue; }
    name=$(basename "$q")
    qa=$(cli "$q" | tr -d '\n' | sed 's/^The capital of France is//')
    case "$qa" in *Paris*) pass "$name: greedy text names Paris";; *) fail "$name: '$qa'";; esac
    if start_server "$q"; then
        qb=$(curl -s -X POST "$URL/v1/completions" -H "Content-Type: application/json" \
            -d '{"prompt":"The capital of France is","max_tokens":24,"temperature":0}' \
            | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["text"], end="")' | tr -d '\n')
        [ "$qa" = "$qb" ] && pass "$name: server completion equals the CLI's" \
            || fail "$name: server '$qb' vs CLI '$qa'"
    else
        fail "$name: server did not start: $(tail -3 "$TMP/server.log")"
    fi
    stop_server
done

echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" -eq 0 ]
