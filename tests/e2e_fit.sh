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
#   - --fit auto with free RAM (DAVROS_TEST_FREE_RAM) a few MB apart reuses one file; a
#     truncated cached file is rebuilt; --fit-cache-mb evicts the least recently used;
#   - --fit-codes all with --fit-calib encodes the trellis tensors by block LDLQ, into
#     another cache file, and runs; with --fit-codes kquant it changes nothing;
#   - --fit-measure on a copy of the source writes its measurement next to it; a run
#     killed partway resumes from its .partial file and measures only the rest; --fit
#     then plans from it (sensitivity "measured+proxy") and answers Paris; another
#     calibration text starts a measurement of its own;
#   - a budget below the smallest plan, a quantized source and a bad size are
#     refused with a message, and no file is left in the cache.
# Usage: tests/e2e_fit.sh <hf-dir> <quantized.gguf>
#   (for example SmolLM2-135M-Instruct and any Q8_0 GGUF). Skips (exit 0) when the
#   directory is not there.
set -u
HF="${1:?usage: e2e_fit.sh <hf-dir> <quantized.gguf>}"
QGGUF="${2:?usage: e2e_fit.sh <hf-dir> <quantized.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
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
# --fit-calib: the same plan, its trellis tensors by block LDLQ; another file (the text is in
# the key), and it runs.
for _ in $(seq 1 120); do echo "The river town woke slowly that spring. Fishing boats left before the light, and by the time the bakery opened the harbor smelled of salt and warm bread."; done > "$TMP/fcalib.txt"
timeout 900 "$BIN" --model "$HF" --fit "$B2" --fit-target disk --fit-cache "$C" --fit-codes all \
    --fit-calib "$TMP/fcalib.txt" --prompt "What is the capital of France?" --max-tokens 12 \
    --temperature 0 --threads 4 --no-update-check > "$TMP/run4c.log" 2>&1
grep -q "block LDLQ on" "$TMP/run4c.log" && grep -q "\[fit\] wrote" "$TMP/run4c.log" &&
    grep -q "\[gen\]" "$TMP/run4c.log" && pass "--fit-calib encodes the trellis tensors by LDLQ and runs" ||
    fail "--fit-calib ($(grep -E 'Error|LDLQ|\[fit\] (wrote|cached)' "$TMP/run4c.log" | head -3))"
# A K-quant plan has no trellis tensors: --fit-calib leaves it the file of section 1.
timeout 600 "$BIN" --model "$HF" --fit "$B1" --fit-target disk --fit-cache "$C" --fit-calib "$TMP/fcalib.txt" \
    --prompt hi --max-tokens 1 --threads 4 --no-update-check > "$TMP/run4k.log" 2>&1
grep -q "\[fit\] cached" "$TMP/run4k.log" && grep -q "has no trellis tensors" "$TMP/run4k.log" &&
    pass "--fit-calib on a K-quant plan uses the same file" ||
    fail "--fit-calib on a K-quant plan ($(grep -E 'Error|\[fit\] (wrote|cached|--fit-calib)' "$TMP/run4k.log" | head -2))"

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

# 6c. --fit auto reuses its file when free RAM moves (DAVROS_TEST_FREE_RAM stands in for it):
#     two starts a few MB apart share one file; a damaged cached file is rebuilt; and
#     --fit-cache-mb evicts the least recently used fitted file.
CA="$TMP/cache-auto"
auto_run() {   # free-ram log [extra args...]
    local fr=$1 log=$2; shift 2
    DAVROS_TEST_FREE_RAM=$fr timeout 600 "$BIN" --model "$HF" --fit auto --fit-cache "$CA" --ctx-size 512 \
        --prompt "What is the capital of France?" --max-tokens 12 --temperature 0 --threads 4 \
        --no-update-check "$@" > "$log" 2>&1
}
# Ample RAM first: the plan is the largest, whatever the free RAM. Its log gives the run's
# needs (free x 0.9 less the budget) and the plan bounds, so a binding free RAM can be set.
FRA=$((src_bytes * 4 + 2000000000))
auto_run "$FRA" "$TMP/auto0.log"
bl=$(grep -m1 '^\[fit\] budget .*step' "$TMP/auto0.log")
bud=$(echo "$bl" | sed -n 's/^\[fit\] budget \([0-9.]*\) MB.*/\1/p')
lo=$(echo "$bl" | sed -n 's/.*smallest plan \([0-9.]*\) MB.*/\1/p')
hi=$(echo "$bl" | sed -n 's/.*largest \([0-9.]*\) MB.*/\1/p')
# Free RAM whose budget lands in the middle of step 8, then 0.3 of a step lower (the same
# step), then one step higher (step 9: no file of its own, so it takes step 8's).
fr_for() {   # budget in steps above the smallest plan -> free RAM
    awk -v f="$FRA" -v b="$bud" -v lo="$lo" -v hi="$hi" -v s="$1" \
        'BEGIN { need = f * 0.9 - b * 1e6; printf "%d", ((lo + s * (hi - lo) / 16) * 1e6 + need) / 0.9 }'
}
FR1=$(fr_for 8.5)
FR2=$(fr_for 8.2)
FR3=$(fr_for 9.5)
auto_run "$FR1" "$TMP/auto1.log"
auto_run "$FR2" "$TMP/auto2.log"
auto_run "$FR3" "$TMP/auto2b.log"
na=$(find "$CA" -name 'fit-*.gguf' | wc -l)
grep -q "\[fit\] wrote" "$TMP/auto1.log" && grep -q "\[fit\] cached" "$TMP/auto2.log" && [ "$na" -eq 2 ] &&
    pass "--fit auto: free RAM within a step reuses one file" ||
    fail "--fit auto reuses one file ($na files; $(grep -E '\[fit\] (budget|cached|wrote)|Error' "$TMP/auto2.log" | head -3))"
grep -q "\[fit\] cached" "$TMP/auto2b.log" && [ "$na" -eq 2 ] &&
    pass "--fit auto: one step more free RAM reuses the step below's file" ||
    fail "one step more free RAM reuses the step below's file ($(grep -E '\[fit\] (budget|cached|wrote)|Error' "$TMP/auto2b.log" | head -3))"
fa=$(grep -m1 -o '/[^ ]*fit-[^ ]*\.gguf' "$TMP/auto2.log")
if [ -n "$fa" ] && [ -f "$fa" ]; then
    head -c $(($(stat -c %s "$fa") / 2)) "$fa" > "$TMP/half" && mv "$TMP/half" "$fa"
    t5=$(auto_run "$FR2" "$TMP/auto3.log"; sed -n '/^KV cache:/,/^\[gen\]/p' "$TMP/auto3.log" | grep -v '^KV cache:\|^\[gen\]')
    grep -q "unusable.*rebuilding" "$TMP/auto3.log" && grep -q "\[fit\] wrote" "$TMP/auto3.log" &&
        echo "$t5" | grep -q Paris && pass "a truncated cached file is rebuilt" ||
        fail "a truncated cached file is rebuilt ($(grep -E 'Error|unusable|\[fit\] wrote' "$TMP/auto3.log" | head -2))"
else
    fail "a truncated cached file is rebuilt (no cached file named in the log)"
fi
[ -z "$(find "$CA" -name '*.tmp-*')" ] && [ "$(find "$CA" -name 'imatrix-*-v*.gguf' | wc -l)" -eq 1 ] &&
    pass "one versioned imatrix, no temp files" || fail "one versioned imatrix, no temp files ($(ls "$CA"))"
# A cap of one and a half of the largest file: writing a third file evicts the oldest,
# never the one this run uses.
big=$(find "$CA" -name 'fit-*.gguf' -exec stat -c %s {} + | sort -n | tail -1)
auto_run "$FR2" "$TMP/auto4.log" --fit-codes all --fit-cache-mb $(( (big + big / 2) / 1048576 ))
used=$(grep -m1 -o '/[^ ]*fit-[^ ]*-all-[^ ]*\.gguf' "$TMP/auto4.log")
grep -q "\[fit\] evicted" "$TMP/auto4.log" && [ -n "$used" ] && [ -f "$used" ] &&
    [ "$(find "$CA" -name 'fit-*.gguf' | wc -l)" -lt 3 ] &&
    pass "--fit-cache-mb evicts the least recently used, keeps the one in use" ||
    fail "--fit-cache-mb evicts ($(find "$CA" -name 'fit-*.gguf' | wc -l) files; $(grep -E 'evicted|Error' "$TMP/auto4.log" | head -2))"

# 7. --fit-measure: kill, resume, use.  On a copy (the measurement goes next to the
# source), one chunk of 64 tokens of the built-in-free calibration text.
MS="$TMP/msrc"
mkdir -p "$MS"
cp "$HF"/*.json "$HF"/*.safetensors "$MS"/ 2>/dev/null
for _ in $(seq 1 40); do echo "The river town woke slowly that spring, and the harbor smelled of salt and bread."; done > "$TMP/mcalib.txt"
mrun() { "$BIN" --model "$MS" --fit-measure "$TMP/mcalib.txt" --ppl-ctx 64 --ppl-chunks 1 \
            --fit-cache "$TMP/mcache" --threads 4 --no-update-check; }
mrun > "$TMP/meas1.log" 2>&1 &
mpid=$!
for _ in $(seq 1 3000); do
    grep -q "^\[fit-measure\] 3/" "$TMP/meas1.log" 2>/dev/null && break
    kill -0 "$mpid" 2>/dev/null || break
    sleep 0.2
done
kill -KILL "$mpid" 2>/dev/null; wait "$mpid" 2>/dev/null
part=$(find "$MS" -name 'davros-sens-*.json.partial' | head -1)
[ -n "$part" ] && [ -z "$(find "$MS" -name 'davros-sens-*.json')" ] &&
    pass "a killed --fit-measure leaves a .partial, no complete file" ||
    fail "a killed --fit-measure leaves a .partial ($(ls "$MS"); $(tail -1 "$TMP/meas1.log"))"
mrun > "$TMP/meas2.log" 2>&1
total=$(grep -o "^\[fit-measure\] [0-9]*/[0-9]*" "$TMP/meas2.log" | tail -1 | cut -d/ -f2)
grep -q "resuming" "$TMP/meas2.log" && grep -q "\[fit-measure\] wrote" "$TMP/meas2.log" &&
    [ -n "$(find "$MS" -name 'davros-sens-*.json')" ] && [ -z "$(find "$MS" -name '*.partial')" ] &&
    pass "the resumed run measures the rest ($total items) and completes the file" ||
    fail "the resumed run completes ($(grep -E 'resuming|wrote|Error' "$TMP/meas2.log" | head -3))"
# Another text is another measurement: it neither reports the first one complete nor
# resumes it, and the same text still does.
mrun > "$TMP/meas-same.log" 2>&1
for _ in $(seq 1 40); do echo "Snow fell on the mountain pass, and the travellers waited by the fire."; done \
    > "$TMP/mcalib2.txt"
"$BIN" --model "$MS" --fit-measure "$TMP/mcalib2.txt" --ppl-ctx 64 --ppl-chunks 1 \
    --fit-cache "$TMP/mcache" --threads 4 --no-update-check > "$TMP/meas4.log" 2>&1 &
mpid=$!
# Up to 10 min: loading and the reference pass alone can pass 2 min on a loaded host.
for _ in $(seq 1 3000); do
    grep -q "^\[fit-measure\] 1/" "$TMP/meas4.log" 2>/dev/null && break
    kill -0 "$mpid" 2>/dev/null || break
    sleep 0.2
done
kill -KILL "$mpid" 2>/dev/null; wait "$mpid" 2>/dev/null
grep -q "is complete" "$TMP/meas-same.log" && ! grep -q -E "is complete|resuming" "$TMP/meas4.log" &&
    grep -q "^\[fit-measure\] 1/" "$TMP/meas4.log" &&
    [ "$(find "$MS" -name 'davros-sens-*.json.partial' | wc -l)" -eq 1 ] &&
    pass "another text starts a measurement of its own" ||
    fail "another text starts its own measurement ($(grep -E 'complete|resuming|Error' "$TMP/meas4.log" | head -2); last: $(tail -1 "$TMP/meas4.log"); partials: $(find "$MS" -name 'davros-sens-*.json.partial' | wc -l))"
tm=$(timeout 600 "$BIN" --model "$MS" --fit "$B1" --fit-target disk --fit-cache "$TMP/mcache" \
        --prompt "What is the capital of France?" --max-tokens 12 --temperature 0 --threads 4 \
        --no-update-check 2> /dev/null | tee "$TMP/meas3.log" | sed -n '/^KV cache:/,/^\[gen\]/p')
grep -q "measured (--fit-measure)" "$TMP/meas3.log" && grep -q "measured+proxy" "$TMP/meas3.log" &&
    echo "$tm" | grep -q Paris && pass "--fit plans from the measurement and answers Paris" ||
    fail "--fit uses the measurement ($(grep -E '\[fit\] (plan|.*measured)|Error' "$TMP/meas3.log" | head -3))"

# 8. Refusals, and nothing left behind.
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
