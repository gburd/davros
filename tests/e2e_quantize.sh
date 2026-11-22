#!/usr/bin/env bash
# shellcheck disable=SC2015  # pass and fail always succeed: A && pass || fail is if-then-else
# tests/e2e_quantize.sh: davros --quantize and --imatrix-collect end to end.
#   - an F16 model to Q8_0, Q4_K_M and Q6_K: each output loads and answers "Paris";
#   - the output is the same bytes with 1 thread and with 4;
#   - --imatrix-collect writes an imatrix that --quantize reads back, and an
#     imatrix changes a Q4_K tensor's bytes;
#   - bad arguments fail with a message (unknown type, missing --type, same in/out,
#     a quantized source without --allow-requantize);
#   - with LLAMA_QUANTIZE set (a llama-quantize binary of llama.cpp 7d7f028), each
#     type's output is byte-identical to llama-quantize's.
# Usage: tests/e2e_quantize.sh <f16-model.gguf>
set -u
MODEL="${1:?usage: e2e_quantize.sh <f16-model.gguf>}"
BIN="./davros"
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
cleanup() { find "$TMP" -delete 2>/dev/null; }
trap cleanup EXIT

paris() {
    timeout 120 $BIN --model "$1" --prompt "What is the capital of France?" --max-tokens 16 \
        --temperature 0 --threads 2 --no-update-check 2>/dev/null | grep -q Paris
}

for t in Q8_0 Q4_K_M Q6_K; do
    if $BIN --quantize "$MODEL" "$TMP/$t.gguf" --type "$t" --threads 4 > "$TMP/$t.log" 2>&1; then
        paris "$TMP/$t.gguf" && pass "$t output answers Paris" || fail "$t output answers Paris"
    else
        fail "$t quantize ($(tail -1 "$TMP/$t.log"))"
    fi
    if [ -n "${LLAMA_QUANTIZE:-}" ]; then
        "$LLAMA_QUANTIZE" "$MODEL" "$TMP/$t-llama.gguf" "$t" 4 > /dev/null 2>&1
        cmp -s "$TMP/$t.gguf" "$TMP/$t-llama.gguf" && pass "$t identical to llama-quantize" ||
            fail "$t identical to llama-quantize"
    fi
done

$BIN --quantize "$MODEL" "$TMP/one.gguf" --type Q4_K_M --threads 1 > /dev/null 2>&1
cmp -s "$TMP/one.gguf" "$TMP/Q4_K_M.gguf" && pass "1 and 4 threads write the same bytes" ||
    fail "1 and 4 threads write the same bytes"

# A small calibration text: enough for one 128-token chunk.
for _ in $(seq 1 12); do
    echo "The quick brown fox jumps over the lazy dog. Paris is the capital of France, and"
    echo "Berlin is the capital of Germany. Water boils at one hundred degrees Celsius."
done > "$TMP/calib.txt"
if $BIN --model "$MODEL" --imatrix-collect "$TMP/calib.txt" --imatrix-out "$TMP/im.gguf" \
        --ppl-ctx 128 --threads 2 --no-update-check > "$TMP/im.log" 2>&1 && [ -s "$TMP/im.gguf" ]; then
    pass "--imatrix-collect writes an imatrix"
else
    fail "--imatrix-collect writes an imatrix ($(tail -1 "$TMP/im.log"))"
fi
if $BIN --quantize "$MODEL" "$TMP/im-q4.gguf" --type Q4_K_M --imatrix "$TMP/im.gguf" > "$TMP/imq.log" 2>&1; then
    ! cmp -s "$TMP/im-q4.gguf" "$TMP/Q4_K_M.gguf" && pass "the imatrix changes the Q4_K_M bytes" ||
        fail "the imatrix changes the Q4_K_M bytes"
    paris "$TMP/im-q4.gguf" && pass "imatrix Q4_K_M answers Paris" || fail "imatrix Q4_K_M answers Paris"
else
    fail "--quantize reads the imatrix ($(tail -1 "$TMP/imq.log"))"
fi

refused() {   # refused <name> <args...>: exit non-zero with an Error line
    if $BIN --quantize "${@:2}" > "$TMP/bad.log" 2>&1; then fail "$1 refused"
    else grep -q "Error" "$TMP/bad.log" && pass "$1 refused" || fail "$1 refused with a message"; fi
}
refused "unknown type" "$MODEL" "$TMP/x.gguf" --type IQ2_XXS
refused "missing --type" "$MODEL" "$TMP/x.gguf"
refused "same input and output" "$MODEL" "$MODEL" --type Q8_0
refused "quantized source" "$TMP/Q8_0.gguf" "$TMP/x.gguf" --type Q4_K_M
[ ! -e "$TMP/x.gguf" ] && pass "no partial output left" || fail "no partial output left"

echo "e2e_quantize: $n_pass passed, $n_fail failed"
[ "$n_fail" -eq 0 ]
