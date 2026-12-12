#!/usr/bin/env bash
# tests/e2e_cli_device.sh: the CLI's --prompt on a GPU (row 5-11). With a GPU --device the CLI
# runs its prompt on the server's engine (the batch core and the device parts), so:
#   - golden Paris: `davros --prompt "What is the capital of France?" --device vulkan` names
#     Paris;
#   - the CLI's text is the server's: the same model, device, prompt and --max-tokens at
#     temperature 0 give the same text with --raw-prompt as /v1/completions (BOS + text) for two
#     continuation prompts, and without it as /v1/chat/completions' one user turn;
#   - what the CLI does not run on a device yet is refused with a reason (the REPL, --best-of);
#   - a placement that leaves no layer on the device (--gpu-layers 0, auto's pick of the CPU
#     alone) runs the prompt on the CPU CLI, with exit 0 and the CPU's text (row 5-226).
# The server stays up while the CLI runs, so the device holds the model twice: use a small model
# (SmolLM2-135M).
# Usage: tests/e2e_cli_device.sh <model.gguf> [device: vulkan (default), vulkan:N, cuda]
# Skips when the build has no such device.
set -u
MODEL="${1:?usage: e2e_cli_device.sh <model.gguf> [device]}"
DEV="${2:-vulkan}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8099}"
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
stop_server() {
    [ -n "$SERVER_PID" ] && { kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID"; }
    SERVER_PID=
}
trap 'stop_server; rm -rf "$TMP"' EXIT
[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release VULKAN=1' first)" >&2; exit 1; }
"$BIN" --list-devices > "$TMP/devices.txt" 2>&1
kind=${DEV%%:*}
case $kind in
vulkan) want="Vulkan device" ;;
cuda)   want="CUDA device" ;;
*)      echo "FAIL: unknown device $DEV" >&2; exit 2 ;;
esac
if ! grep -q "^[0-9]* $want" "$TMP/devices.txt"; then
    echo "  (skipped: no $want in this build or host)"
    exit 0
fi
FLAGS=(--device "$DEV" --placement single --no-update-check --temperature 0)

# The CLI's reply to prompt $1 with $2 tokens (further flags after): what stdout holds after the
# first blank line, which ends the startup banner (as golden_regression.sh reads it). The whole
# stdout lands in $TMP/cli.out; the status is davros's.
cli() {
    local q=$1 n=$2
    shift 2
    timeout 600 "$BIN" --model "$MODEL" "${FLAGS[@]}" --prompt "$q" --max-tokens "$n" "$@" \
        2> "$TMP/cli.err" | tee "$TMP/cli.out" | awk 'started{print} NF==0 && !started{started=1}'
    return "${PIPESTATUS[0]}"
}

# 1. Golden Paris.
out=$(cli "What is the capital of France?" 16)
if grep -q "Paris" <<< "$out"; then
    pass "golden Paris: --prompt with --device $DEV names Paris"
else
    fail "golden Paris: '$(tr '\n' ' ' <<< "$out" | cut -c1-80)';\
 $(tail -2 "$TMP/cli.err" | tr '\n' ' ')"
fi

# 2. The CLI's text against the server's, for two prompts.
timeout 900 "$BIN" --model "$MODEL" "${FLAGS[@]}" --server --port "$PORT" --web-ui off \
    --parallel 1 > "$TMP/server.log" 2>&1 &
SERVER_PID=$!
up=0
for _ in $(seq 1 240); do
    curl -s -m 5 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && { up=1; break; }
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 0.5
done
if [ "$up" != 1 ]; then
    fail "server did not start: $(tail -2 "$TMP/server.log" | tr '\n' ' ')"
else
    # /v1/completions feeds its prompt as it is (BOS + text), which --raw-prompt does; a plain
    # --prompt goes through the chat template, as /v1/chat/completions' one user turn does.
    for mode in raw chat; do
        for q in "The capital of France is" \
                 "Once upon a time, a lighthouse keeper found a letter in a bottle. It said"; do
            [ $mode = chat ] && q="What is the capital of France?"
            n=24
            srv=$(python3 - "$PORT" "$mode" "$q" "$n" <<'PY'
import json, sys, urllib.request
port, mode, q, n = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
if mode == "raw":
    path, body = "completions", {"prompt": q}
else:
    path, body = "chat/completions", {"messages": [{"role": "user", "content": q}]}
body.update({"max_tokens": n, "temperature": 0})
rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/{path}", json.dumps(body).encode(),
                            {"Content-Type": "application/json"})
with urllib.request.urlopen(rq, timeout=300) as r:
    c = json.load(r)["choices"][0]
    sys.stdout.write(c["text"] if mode == "raw" else c["message"]["content"])
PY
)
            raw=(); [ $mode = raw ] && raw=(--raw-prompt)
            mine=$(cli "$q" "$n" "${raw[@]}")
            # Equal up to leading and trailing whitespace: the CLI ends its reply with newlines.
            a=$(sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' <<< "$mine")
            b=$(sed -e 's/^[[:space:]]*//' -e 's/[[:space:]]*$//' <<< "$srv")
            if [ -n "$b" ] && [ "$a" = "$b" ]; then
                pass "$mode: the CLI's text is the server's ($(cut -c1-30 <<< "$q")...)"
            else
                fail "$mode: CLI and server differ for '$(cut -c1-30 <<< "$q")': cli\
 '$(tr '\n' ' ' <<< "$mine" | cut -c1-60)' server '$(tr '\n' ' ' <<< "$srv" | cut -c1-60)'"
            fi
            [ $mode = chat ] && break
        done
    done
    stop_server
fi

# 3. What the CLI does not run on a device yet is refused, with the reason.
if timeout 120 "$BIN" --model "$MODEL" "${FLAGS[@]}" --prompt hi --best-of 2 > /dev/null \
    2> "$TMP/refuse.err"; then
    fail "--best-of with --device $DEV ran (want a refusal)"
elif grep -q -- "--best-of with --server only" "$TMP/refuse.err"; then
    pass "--best-of with --device $DEV is refused, naming --server"
else
    fail "--best-of refusal: $(head -1 "$TMP/refuse.err")"
fi
if timeout 120 "$BIN" --model "$MODEL" "${FLAGS[@]}" < /dev/null > /dev/null \
    2> "$TMP/refuse.err"; then
    fail "the REPL with --device $DEV ran (want a refusal)"
elif grep -q -- "the interactive REPL with --server only" "$TMP/refuse.err"; then
    pass "the REPL with --device $DEV is refused, naming --server"
else
    fail "REPL refusal: $(head -1 "$TMP/refuse.err")"
fi

# 4. A placement that leaves no layer on the device (row 5-226): the CPU CLI runs the prompt, as
# the placement chose, under the default --placement auto. Each reply is the CPU's own.
FLAGS=(--no-update-check --temperature 0)
ref=$(cli "What is the capital of France?" 16)
FLAGS=(--device "$DEV" --no-update-check --temperature 0)
mkdir -p "$TMP/cache"
export DAVROS_CACHE_DIR="$TMP/cache"
out=$(cli "What is the capital of France?" 16 --gpu-layers 0); rc=$?
if [ "$rc" = 0 ] && grep -q "Paris" <<< "$out" && [ "$out" = "$ref" ]; then
    pass "--gpu-layers 0 with --device $DEV: the CPU's reply, Paris"
else
    fail "--gpu-layers 0: rc $rc, '$(tr '\n' ' ' <<< "$out" | cut -c1-60)';\
 $(tail -1 "$TMP/cli.err")"
fi
# auto's pick of the CPU alone: the first start probes and caches its decision, whatever it is;
# the test rewrites the entry's pick (its 4th field) to 1, the CPU alone (engine/placement.h).
DAVROS_PLACEMENT_BUDGET_S=600 cli "hi" 1 > /dev/null
entry=$(find "$TMP/cache/placement" -type f 2> /dev/null | head -1)
if [ -z "$entry" ]; then
    fail "auto cached no decision: $(grep -m1 '^\[placement\]' "$TMP/cli.out")"
else
    awk '{ $4 = 1; print }' "$entry" > "$TMP/entry" && mv "$TMP/entry" "$entry"
    out=$(cli "What is the capital of France?" 16); rc=$?
    if [ "$rc" = 0 ] && grep -q '^\[placement\] auto: choice: the CPU alone' "$TMP/cli.out" &&
       grep -q "Paris" <<< "$out" && [ "$out" = "$ref" ]; then
        pass "auto picking the CPU alone over $DEV: reported, the CPU's reply, Paris"
    else
        fail "auto, the CPU alone: rc $rc, $(grep -m1 'auto: choice' "$TMP/cli.out");\
 '$(tr '\n' ' ' <<< "$out" | cut -c1-60)'; $(tail -1 "$TMP/cli.err")"
    fi
fi
unset DAVROS_CACHE_DIR

echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
