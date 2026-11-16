#!/usr/bin/env bash
# tests/e2e_gpu_split.sh — a server with the model split between the CPU
# and the GPU (--device vulkan --gpu-layers N, 2026-11-15) answers like a
# CPU server. Checks:
#   - the golden prompt's reply names Paris;
#   - the reply equals a CPU-only server's, token for token (greedy; use an
#     F16 model, whose CPU path has no 8-bit activation rounding);
#   - /v1/config features.device says vulkan with gpu_layers N;
#   - /metrics reports GPU busy time, and each part's busy time
#     (davros_part_busy_seconds_total, device cpu0 and gpu0);
#   - --gpu-layers 0 serves on the CPU (features.device.kind cpu);
#   - the CPU part's KV obeys --kv-ram-fraction: with a tiny fraction the
#     budget is one host context (512 positions, kv_strategy's floor), so
#     two slots get 256 positions each (the [CPU] line, /v1/config
#     context_length), and four (128 each, under the 256 floor) are refused.
# Skips (exit 0) when ./davros has no Vulkan module or device.
# Usage: tests/e2e_gpu_split.sh <model.gguf> [gpu-layers, default 12]
set -u
MODEL="${1:?usage: e2e_gpu_split.sh <model.gguf> [gpu-layers]}"
GL="${2:-12}"
BIN="./davros"
PORT=$((23000 + $$ % 10000))
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
stop_server() {
    [ -n "$SERVER_PID" ] && { kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; }
    SERVER_PID=
}
trap 'stop_server; rm -rf "$TMP"' EXIT

[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release VULKAN=1' first)" >&2; exit 1; }
if ! "$BIN" --list-devices > "$TMP/devices.txt" 2>&1; then
    echo "  (skipped: $(tail -1 "$TMP/devices.txt"))"
    exit 0
fi

start_server() {   # extra args...
    $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --metrics --no-update-check "$@" \
        > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    fail "server ($*) never became ready:"; tail -5 "$TMP/server.log"
    return 1
}

ask() {   # -> reply content
    curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
        -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":24,"temperature":0}' |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"], end="")' 2>/dev/null
}

device() {   # -> "kind gpu_layers"
    curl -s "http://127.0.0.1:$PORT/v1/config" |
        python3 -c 'import json,sys; d=json.load(sys.stdin)["features"]["device"]; print(d["kind"], d["gpu_layers"])'
}

# Reference: the CPU.
start_server || exit 1
ref=$(ask)
stop_server

start_server --device vulkan --gpu-layers "$GL" || exit 1
got=$(ask)
case "$got" in
    *Paris*) pass "split server: the golden prompt names Paris" ;;
    *) fail "split server reply: $got" ;;
esac
if [ "$got" = "$ref" ]; then
    pass "split reply equals the CPU server's"
else
    fail "split reply differs from the CPU's"
    echo "    cpu:   $ref"
    echo "    split: $got"
fi
if [ "$(device)" = "vulkan $GL" ]; then pass "/v1/config device: vulkan, gpu_layers $GL"
else fail "/v1/config device: $(device)"; fi
curl -s "http://127.0.0.1:$PORT/metrics" > "$TMP/metrics.txt"
if grep -q '^davros_gpu_busy_seconds_total{' "$TMP/metrics.txt"; then
    pass "/metrics davros_gpu_busy_seconds_total present"
else
    fail "no GPU busy metric"
fi
part_busy() { sed -n "s/^davros_part_busy_seconds_total{device=\"$1\",layers=\"[0-9-]*\"} //p" "$TMP/metrics.txt"; }
if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 and float(sys.argv[2]) > 0 else 1)' \
     "$(part_busy cpu0)" "$(part_busy gpu0)" 2>/dev/null; then
    pass "/metrics part busy: $(grep '^davros_part_busy' "$TMP/metrics.txt" | tr '\n' ' ')"
else
    fail "/metrics part busy: $(grep davros_part_busy "$TMP/metrics.txt")"
fi
stop_server   # stdout reaches the log file when the server exits
if grep -q "\[GPU\].*layers" "$TMP/server.log"; then
    pass "the split is announced: $(grep '\[GPU\]' "$TMP/server.log" | head -1)"
else
    fail "no [GPU] split line in the log"
fi

start_server --device vulkan --gpu-layers 0 || exit 1
if [ "$(device)" = "cpu 0" ]; then pass "--gpu-layers 0: served on the CPU"
else fail "--gpu-layers 0: device $(device)"; fi
case "$(ask)" in
    *Paris*) pass "--gpu-layers 0: Paris" ;;
    *) fail "--gpu-layers 0 reply" ;;
esac
stop_server

TINY=(--device vulkan --gpu-layers "$GL" --kv-ram-fraction 0.0001)
start_server "${TINY[@]}" --parallel 2 || exit 1
ctx=$(curl -s "http://127.0.0.1:$PORT/v1/config" |
      python3 -c 'import json,sys; print(json.load(sys.stdin)["model"]["context_length"])')
case "$(ask)" in
    *Paris*) paris=1 ;;
    *) paris=0 ;;
esac
stop_server
if [ "$ctx" = 256 ] && [ "$paris" = 1 ] &&
   grep -q '^\[CPU\] context per request 256 tokens' "$TMP/server.log"; then
    pass "CPU part's KV within --kv-ram-fraction: $(grep '^\[CPU\]' "$TMP/server.log")"
else
    fail "CPU part's KV budget: context_length $ctx, Paris $paris, $(grep -E '^\[(CPU|GPU)\]' "$TMP/server.log")"
fi
timeout 120 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check "${TINY[@]}" \
    --parallel 4 > "$TMP/refused.log" 2>&1
rc=$?
if [ "$rc" = 1 ] && grep -q 'CPU layers for 4 requests does not fit' "$TMP/refused.log"; then
    pass "a CPU part whose KV cannot fit is refused"
else
    fail "CPU part over budget: rc=$rc $(tail -3 "$TMP/refused.log")"
fi

echo ""
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" -eq 0 ]
