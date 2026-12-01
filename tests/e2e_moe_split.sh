#!/usr/bin/env bash
# tests/e2e_moe_split.sh: a server with a MoE model split between a GPU and
# the CPU (--cpu-moe / --n-cpu-moe N, 2026-11-29: attention and the rest on
# the GPU, the routed experts of the first N layers on the CPU from the
# mapped file) answers like the model on that GPU alone. Checks:
#   - --cpu-moe: the golden prompt's reply names Paris and equals the
#     all-GPU server's reply token for token (greedy);
#   - /v1/config features.placement.moe_cpu_layers is the layer count, and
#     the [GPU] line announces the split;
#   - --n-cpu-moe N (half the layers): the same reply, moe_cpu_layers N;
#   - without --parallel-batch the split picks its step rows from where its
#     prompt steps stream (a [moe-split] line, /v1/config parallel_batch);
#     --parallel-batch 48 keeps 48;
#   - --cpu-moe without a GPU --device is refused at start.
# The reference is the GPU alone, not the CPU: the split runs the GPU's
# attention kernels, so on a near tie its text follows the GPU's (the
# host's experts give each row the CPU's bits whatever else is in the
# step). Skips (exit 0) when ./davros has no module or device for
# E2E_DEVICE (default vulkan), or the device cannot run the whole model
# for the reference.
# Usage: tests/e2e_moe_split.sh <moe-model.gguf> (TinyMixtral-4x248M-MoE.Q4_K_M)
set -u
MODEL="${1:?usage: e2e_moe_split.sh <moe-model.gguf>}"
BIN="./davros"
DEV="${E2E_DEVICE:-vulkan}"
KIND=${DEV%%:*}
PORT=$((24000 + $$ % 10000))
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
stop_server() {
    if [ -n "$SERVER_PID" ]; then
        kill -TERM "$SERVER_PID" 2>/dev/null
        wait "$SERVER_PID" 2>/dev/null
    fi
    SERVER_PID=
}
trap 'stop_server; rm -rf "$TMP"' EXIT

[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release VULKAN=1' first)" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "FAIL: model not found: $MODEL" >&2; exit 1; }
"$BIN" --list-devices > "$TMP/devices.txt" 2>&1
want=$(case $KIND in cuda) echo CUDA;; hip) echo HIP;; *) echo Vulkan;; esac)
if ! grep -q "^[0-9]* $want device" "$TMP/devices.txt"; then
    echo "  (skipped: $(grep -m1 "^No $want" "$TMP/devices.txt" || echo "no $want device"))"
    exit 0
fi

start_server() {   # extra args...
    timeout 600 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check "$@" \
        > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    SERVER_PID=
    return 1
}

ask() {   # -> reply text (greedy, 24 tokens)
    curl -s "http://127.0.0.1:$PORT/v1/completions" -H "Content-Type: application/json" \
        -d '{"prompt":"The capital of France is","max_tokens":24,"temperature":0}' |
        python3 -c 'import json,sys
print(json.load(sys.stdin)["choices"][0]["text"], end="")' 2>/dev/null
}

batch() {   # -> /v1/config features.parallel.batch_tokens
    curl -s "http://127.0.0.1:$PORT/v1/config" |
        python3 -c 'import json,sys
print(json.load(sys.stdin)["features"]["parallel"]["batch_tokens"])'
}

placement() {   # -> "moe_cpu_layers gpu_layers"
    curl -s "http://127.0.0.1:$PORT/v1/config" |
        python3 -c 'import json,sys
p = json.load(sys.stdin)["features"]["placement"]
print(p["moe_cpu_layers"], p["gpu_layers"])'
}

# Reference: the whole model on the GPU (CUDA runs no experts, so the
# script skips there).
if ! start_server --device "$DEV" --placement single; then
    echo "  (skipped: the model does not run whole on $DEV: $(grep -m1 -i error "$TMP/server.log"))"
    exit 0
fi
ref=$(ask)
stop_server
n_layers=$(sed -n 's/^ *n_layers: *\([0-9]*\).*/\1/p' "$TMP/server.log" | head -1)
half=$((n_layers / 2))

if start_server --device "$DEV" --cpu-moe; then
    got=$(ask)
    pl=$(placement)
    pb=$(batch)
    stop_server
    rows=$(sed -n 's/^\[moe-split\] steps of up to \([0-9]*\) rows.*/\1/p' "$TMP/server.log")
    if [ -n "$rows" ] && [ "$rows" = "$pb" ] && [ "$rows" -ge 256 ] && [ "$rows" -le 512 ]; then
        pass "--cpu-moe without --parallel-batch: steps of $rows rows (/v1/config $pb)"
    else
        fail "split step rows: log '$rows', /v1/config '$pb'"
    fi
    case "$got" in
        *Paris*) pass "--cpu-moe: the golden prompt names Paris" ;;
        *) fail "--cpu-moe reply: $got" ;;
    esac
    if [ "$got" = "$ref" ]; then pass "--cpu-moe: the reply equals the GPU server's"
    else fail "--cpu-moe reply differs"; echo "    gpu:   $ref"; echo "    split: $got"; fi
    if [ "$pl" = "$n_layers $n_layers" ]; then pass "/v1/config placement: moe_cpu_layers $n_layers"
    else fail "/v1/config placement (moe_cpu_layers gpu_layers): $pl"; fi
    if grep -q "^\[GPU\] .*routed experts of $n_layers of $n_layers layers" "$TMP/server.log"; then
        pass "the split is announced: $(grep -m1 '^\[GPU\]' "$TMP/server.log")"
    else
        fail "no [GPU] MoE split line: $(grep -m1 '^\[GPU\]' "$TMP/server.log")"
    fi
else
    fail "--cpu-moe server never became ready: $(tail -3 "$TMP/server.log")"
fi

if start_server --device "$DEV" --n-cpu-moe "$half" --parallel-batch 48; then
    got=$(ask)
    pl=$(placement)
    pb=$(batch)
    stop_server
    if [ "$pb" = 48 ] && ! grep -q "^\[moe-split\] steps of up to" "$TMP/server.log"; then
        pass "--parallel-batch 48 is kept"
    else
        fail "--parallel-batch 48: /v1/config '$pb'"
    fi
    if [ "$got" = "$ref" ]; then pass "--n-cpu-moe $half: the reply equals the GPU server's"
    else fail "--n-cpu-moe $half reply differs"; echo "    gpu:   $ref"; echo "    split: $got"; fi
    if [ "$pl" = "$half $n_layers" ]; then pass "--n-cpu-moe $half: moe_cpu_layers $half"
    else fail "--n-cpu-moe $half placement: $pl"; fi
else
    fail "--n-cpu-moe $half server never became ready: $(tail -3 "$TMP/server.log")"
fi

timeout 60 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check --cpu-moe \
    > "$TMP/refused.log" 2>&1
rc=$?
refusal='--cpu-moe and --n-cpu-moe split a MoE model'
if [ "$rc" != 0 ] && grep -q -- "$refusal" "$TMP/refused.log"; then
    pass "--cpu-moe without a GPU --device is refused"
else
    fail "--cpu-moe without --device: rc=$rc $(tail -2 "$TMP/refused.log")"
fi

echo "=== e2e_moe_split: $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
