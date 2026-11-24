#!/usr/bin/env bash
# shellcheck disable=SC2015  # pass and fail always succeed: A && pass || fail is if-then-else
# tests/e2e_fit.sh: --fit, quantizing a high-precision model at load (2026-11-23).
#   - --fit <size> --fit-target disk on a Hugging Face directory writes one GGUF into
#     --fit-cache no larger than the budget, with the davros.fit.* plan in it, and the
#     run answers "Paris";
#   - a second start with the same source and budget loads that file without
#     quantizing ("[fit] cached"), and prints the same text;
#   - another budget gives another file;
#   - --fit-show prints the plan; --fit-show on a plain GGUF is refused;
#   - the server with --fit reports features.fit (budget, sensitivity "proxy",
#     the file, cached) in /v1/config;
#   - with FIT_DEVICE set (a GPU), an absolute budget with that --device plans no trellis
#     code, whole and split, and the server answers;
#   - a budget below the smallest plan, a quantized source and a bad size are
#     refused with a message, and no file is left in the cache.
# Usage: tests/e2e_fit.sh <hf-dir> <quantized.gguf>
#   (for example SmolLM2-135M-Instruct and any Q8_0 GGUF). Skips (exit 0) when the
#   directory is not there.
set -u
HF="${1:?usage: e2e_fit.sh <hf-dir> <quantized.gguf>}"
QGGUF="${2:?usage: e2e_fit.sh <hf-dir> <quantized.gguf>}"
BIN="./davros"
PORT="${E2E_PORT:-8099}"
URL="http://127.0.0.1:$PORT"
PY="${PYTHON:-python3}"
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }

if [ ! -f "$HF/config.json" ]; then
    echo "  (no Hugging Face directory at $HF: skipped)"
    echo "e2e_fit: 0 passed, 0 failed"
    exit 0
fi
[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release' first)" >&2; exit 1; }
TMP=$(mktemp -d)
C="$TMP/cache"
SERVER_PID=
stop_server() { [ -n "$SERVER_PID" ] && { kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; }; SERVER_PID=; }
trap 'stop_server; find "$TMP" -mindepth 0 -delete 2>/dev/null' EXIT

# The source's bytes, so the budgets scale with the model.
src_bytes=$(du -b "$HF"/*.safetensors | awk '{s += $1} END {print s}')
B1=$((src_bytes * 40 / 100))
B2=$((src_bytes * 36 / 100))

run() {   # budget log -> the reply text on stdout
    timeout 600 "$BIN" --model "$HF" --fit "$1" --fit-target disk --fit-cache "$C" \
        --prompt "What is the capital of France?" --max-tokens 12 --temperature 0 --threads 4 \
        --no-update-check > "$2" 2>&1
    local rc=$?
    sed -n '/^KV cache:/,/^\[gen\]/p' "$2" | grep -v '^KV cache:\|^\[gen\]'
    return $rc
}
n_files() { find "$C" -name 'fit-*.gguf' 2>/dev/null | wc -l; }

# 1. First start: plans and writes.
t1=$(run "$B1" "$TMP/run1.log")
grep -q "\[fit\] wrote" "$TMP/run1.log" && [ "$(n_files)" -eq 1 ] && pass "first start writes one file" ||
    fail "first start writes one file ($(grep -E 'Error|\[fit\]' "$TMP/run1.log" | tail -2))"
f=$(find "$C" -name 'fit-*.gguf' | head -1)
[ -n "$f" ] && [ "$(stat -c %s "$f")" -le "$B1" ] && pass "the file is within the budget ($(stat -c %s "$f") <= $B1)" ||
    fail "the file is within the budget"
echo "$t1" | grep -q Paris && pass "the fitted model answers Paris" || fail "the fitted model answers Paris: $t1"

# 2. Second start: the cache.
t2=$(run "$B1" "$TMP/run2.log")
grep -q "\[fit\] cached" "$TMP/run2.log" && ! grep -q "\[fit\] wrote" "$TMP/run2.log" &&
    pass "second start loads the cached file" || fail "second start loads the cached file"
[ -n "$t2" ] && [ "$t1" = "$t2" ] && pass "and prints the same text" || fail "same text: '$t1' vs '$t2'"

# 3. Another budget, another file.
run "$B2" "$TMP/run3.log" > /dev/null
[ "$(n_files)" -eq 2 ] && pass "another budget writes another file" ||
    fail "another budget writes another file ($(grep -E "Error" "$TMP/run3.log" | tail -1))"

# 4. --fit-show.
"$BIN" --fit-show "$f" > "$TMP/show.txt" 2>&1 && grep -q "davros.fit.sensitivity *proxy" "$TMP/show.txt" &&
    grep -q "blk.0.attn_q.weight" "$TMP/show.txt" && pass "--fit-show prints the plan" ||
    fail "--fit-show prints the plan"
if "$BIN" --fit-show "$QGGUF" > "$TMP/show2.txt" 2>&1; then fail "--fit-show on a plain GGUF refused"
else grep -q "not written by --fit" "$TMP/show2.txt" && pass "--fit-show on a plain GGUF refused" ||
    fail "--fit-show on a plain GGUF refused with a message"; fi

# 5. The server reports the fit.
"$BIN" --model "$HF" --fit "$B1" --fit-target disk --fit-cache "$C" --server --port "$PORT" \
    --web-ui off --no-update-check --threads 4 > "$TMP/server.log" 2>&1 &
SERVER_PID=$!
up=0
for _ in $(seq 1 240); do
    curl -s -o /dev/null "$URL/health" 2>/dev/null && { up=1; break; }
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 0.5
done
if [ "$up" = 1 ]; then
    curl -s "$URL/v1/config" | "$PY" -c 'import json,sys
f = json.load(sys.stdin)["features"]["fit"]
sys.exit(0 if f and f["sensitivity"] == "proxy" and f["cached"] and f["file"].endswith(".gguf") and f["target"] == "disk" else 1)' &&
        pass "/v1/config features.fit" || fail "/v1/config features.fit: $(curl -s "$URL/v1/config" | head -c 300)"
    curl -s "$URL/v1/models" | grep -q "\"id\":\"$(basename "$HF")\"" && pass "/v1/models keeps the source's name" ||
        fail "/v1/models keeps the source's name"
else
    fail "the server starts with --fit ($(tail -2 "$TMP/server.log"))"
fi
stop_server

# 6. Trellis codes: --fit-codes all may choose them, and the model still runs.
t4=$(timeout 900 "$BIN" --model "$HF" --fit "$B2" --fit-target disk --fit-cache "$C" --fit-codes all \
    --prompt "What is the capital of France?" --max-tokens 12 --temperature 0 --threads 4 \
    --no-update-check 2> /dev/null | tee "$TMP/run4.log" | sed -n '/^KV cache:/,/^\[gen\]/p' | grep -v '^KV cache:\|^\[gen\]')
grep -q "\[fit\] plan:.*TR[234]" "$TMP/run4.log" && pass "--fit-codes all picks trellis codes" ||
    fail "--fit-codes all picks trellis codes ($(grep '\[fit\] plan' "$TMP/run4.log"))"
[ -n "$t4" ] && pass "the trellis plan runs ($t4)" || fail "the trellis plan runs"

# 6b. With FIT_DEVICE (a GPU, e.g. vulkan:1) and a VULKAN=1 build: an absolute budget with
#     --fit-codes all and that device, all on the GPU and split with --gpu-layers, plans no
#     trellis code (the GPU runs none) and the server answers.
if [ -n "${FIT_DEVICE:-}" ]; then
    for gl in all 10; do
        ga=(); [ "$gl" != all ] && ga=(--gpu-layers "$gl")
        timeout 900 "$BIN" --model "$HF" --fit "$B2" --fit-target disk --fit-cache "$C" --fit-codes all \
            --device "$FIT_DEVICE" "${ga[@]}" --server --port "$PORT" --web-ui off --no-update-check \
            --threads 4 > "$TMP/gpu-$gl.log" 2>&1 &
        SERVER_PID=$!
        for _ in $(seq 1 900); do
            curl -s -o /dev/null "$URL/health" 2>/dev/null && break
            kill -0 "$SERVER_PID" 2>/dev/null || break
            sleep 1
        done
        r=$(curl -s "$URL/v1/chat/completions" -H 'content-type: application/json' \
            -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":12,"temperature":0}')
        stop_server
        ! grep -q "\[fit\] plan:.*TR[234]" "$TMP/gpu-$gl.log" && echo "$r" | grep -q Paris &&
            pass "--device $FIT_DEVICE (gpu layers $gl): no trellis, answers Paris" ||
            fail "--device $FIT_DEVICE (gpu layers $gl): $(grep -E 'Error|\[fit\] plan' "$TMP/gpu-$gl.log" | head -2)"
    done
fi

# 7. Refusals, and nothing left behind.
refused() {   # name args... : exits non-zero with an Error line
    if timeout 120 "$BIN" "${@:2}" --prompt hi --max-tokens 1 --no-update-check > "$TMP/bad.log" 2>&1; then
        fail "$1 refused"
    else
        grep -q "Error" "$TMP/bad.log" && pass "$1 refused" || fail "$1 refused with a message"
    fi
}
before=$(find "$C" -type f | wc -l)
refused "a budget below the smallest plan" --model "$HF" --fit 1000 --fit-target disk --fit-cache "$C"
refused "a quantized source" --model "$QGGUF" --fit 1GB --fit-cache "$C"
refused "a bad size" --model "$HF" --fit 6TB --fit-cache "$C"
[ "$(find "$C" -type f | wc -l)" -eq "$before" ] && pass "no file left by a refused run" ||
    fail "no file left by a refused run"

echo "e2e_fit: $n_pass passed, $n_fail failed"
[ "$n_fail" -eq 0 ]
