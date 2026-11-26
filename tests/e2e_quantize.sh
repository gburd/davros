#!/usr/bin/env bash
# shellcheck disable=SC2015  # pass and fail always succeed: A && pass || fail is if-then-else
# tests/e2e_quantize.sh: davros --quantize and --imatrix-collect end to end.
#   - an F16 model to Q8_0, Q4_K_M and Q6_K: each output loads and answers "Paris";
#   - TR3 and TR4 (trellis codes, TR4 by block LDLQ on --calib) load and run, TR4
#     answers "Paris", and TR3 is the same bytes with 1 thread and with 4;
#   - the output is the same bytes with 1 thread and with 4;
#   - --imatrix-collect writes an imatrix that --quantize reads back, and an
#     imatrix changes a Q4_K tensor's bytes;
#   - bad arguments fail with a message (unknown type, missing --type, same in/out,
#     a quantized source without --allow-requantize);
#   - with LLAMA_QUANTIZE set (a llama-quantize binary of llama.cpp 7d7f028), each
#     type's output is byte-identical to llama-quantize's;
#   - with DAVROS_QUANT_MOE (a high-precision MoE model, e.g. TinyMixtral-4x248M's
#     Hugging Face directory) set, --imatrix-collect measures every routed expert
#     (each expert of each stacked ffn_*_exps tensor saw rows), and its Q2_K output, whose
#     untied embedding is Q2_K, loads and runs;
#   - with DAVROS_QUANT_HF (a Hugging Face directory) and DAVROS_QUANT_HF_GGUF
#     (convert_hf_to_gguf.py's BF16 GGUF of it) set, --quantize reads the
#     directory and its Q4_K_M output has the GGUF's tensor table and data (the
#     metadata differs only in the converter's general.* naming keys).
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

# SHA-256 of a GGUF's tensor infos and data (everything but the metadata).
tensors_sha() { python3 - "$1" <<'PY'
import hashlib, struct, sys
f = open(sys.argv[1], 'rb'); rd = f.read
u32 = lambda: struct.unpack('<I', rd(4))[0]; u64 = lambda: struct.unpack('<Q', rd(8))[0]
def val(t):
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t == 8: rd(u64())
    elif t == 9:
        et, n = u32(), u64()
        for _ in range(n): val(et)
    else: rd(sz[t])
rd(8); nt, nk = u64(), u64()
for _ in range(nk): rd(u64()); val(u32())
h = hashlib.sha256()
for _ in range(nt):
    h.update(rd(u64())); nd = u32(); h.update(rd(8 * nd + 12))
f.seek((f.tell() + 31) // 32 * 32); h.update(rd())
print(h.hexdigest())
PY
}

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

# Trellis codes (davros-only): TR3 per-row, and TR2 by block LDLQ on --calib.
if $BIN --quantize "$MODEL" "$TMP/tr3.gguf" --type TR3 --threads 4 > "$TMP/tr3.log" 2>&1; then
    grep -q "converting to TR3" "$TMP/tr3.log" && pass "TR3 codes the projections" ||
        fail "TR3 codes the projections"
    $BIN --model "$TMP/tr3.gguf" --prompt hi --max-tokens 2 --threads 2 --no-update-check \
        > /dev/null 2>&1 && pass "TR3 output loads and runs" || fail "TR3 output loads and runs"
    $BIN --quantize "$MODEL" "$TMP/tr3-1.gguf" --type TR3 --threads 1 > /dev/null 2>&1
    cmp -s "$TMP/tr3.gguf" "$TMP/tr3-1.gguf" && pass "TR3: 1 and 4 threads write the same bytes" ||
        fail "TR3: 1 and 4 threads write the same bytes"
else
    fail "TR3 quantize ($(tail -1 "$TMP/tr3.log"))"
fi
for _ in $(seq 1 30); do cat "$TMP/calib.txt"; done > "$TMP/calib-long.txt"
if $BIN --quantize "$MODEL" "$TMP/tr4c.gguf" --type TR4 --calib "$TMP/calib-long.txt" \
        --calib-chunks 2 --threads 4 > "$TMP/tr4c.log" 2>&1; then
    grep -q "measuring H" "$TMP/tr4c.log" && pass "--calib measures the inputs" ||
        fail "--calib measures the inputs"
    paris "$TMP/tr4c.gguf" && pass "TR4 with --calib answers Paris" || fail "TR4 with --calib answers Paris"
    $BIN --quantize "$MODEL" "$TMP/tr4c-1.gguf" --type TR4 --calib "$TMP/calib-long.txt" \
        --calib-chunks 2 --threads 1 > /dev/null 2>&1
    cmp -s "$TMP/tr4c.gguf" "$TMP/tr4c-1.gguf" && pass "TR4 --calib: 1 and 4 threads write the same bytes" ||
        fail "TR4 --calib: 1 and 4 threads write the same bytes"
else
    fail "TR4 --calib quantize ($(tail -1 "$TMP/tr4c.log"))"
fi
if [ -n "${DAVROS_QUANT_MOE:-}" ]; then
    for _ in $(seq 1 20); do cat "$TMP/calib.txt"; done > "$TMP/calib-moe.txt"
    if $BIN --model "$DAVROS_QUANT_MOE" --imatrix-collect "$TMP/calib-moe.txt" \
            --imatrix-out "$TMP/im-moe.gguf" --ppl-ctx 128 --ppl-chunks 2 --threads 4 \
            --no-update-check > "$TMP/im-moe.log" 2>&1; then
        cov=$(grep -o "[0-9]* expert tensors, [0-9]* of [0-9]* experts" "$TMP/im-moe.log")
        echo "$cov" | awk '$1 > 0 && $4 == $6 { ok = 1 } END { exit !ok }' &&
            pass "--imatrix-collect measures every routed expert ($cov)" ||
            fail "--imatrix-collect measures every routed expert (${cov:-no coverage line})"
    else
        fail "--imatrix-collect on a MoE model ($(tail -1 "$TMP/im-moe.log"))"
    fi
    # llama.cpp's Q2_K mix gives an untied embedding Q2_K: davros must read its own output.
    if $BIN --quantize "$DAVROS_QUANT_MOE" "$TMP/moe-q2k.gguf" --type Q2_K --threads 4 \
            > "$TMP/moe-q2k.log" 2>&1; then
        $BIN --model "$TMP/moe-q2k.gguf" --prompt hi --max-tokens 2 --threads 2 --no-update-check \
            > "$TMP/moe-q2k.run" 2>&1 && pass "the MoE model's Q2_K output (Q2_K embedding) loads" ||
            fail "the MoE model's Q2_K output loads ($(grep -m1 -E 'unsupported|Error' "$TMP/moe-q2k.run"))"
    else
        fail "--quantize a MoE model to Q2_K ($(tail -1 "$TMP/moe-q2k.log"))"
    fi
fi
if [ -n "${DAVROS_QUANT_HF:-}" ] && [ -n "${DAVROS_QUANT_HF_GGUF:-}" ]; then
    if $BIN --quantize "$DAVROS_QUANT_HF" "$TMP/hf.gguf" --type Q4_K_M > "$TMP/hf.log" 2>&1; then
        paris "$TMP/hf.gguf" && pass "an HF directory quantizes and answers Paris" ||
            fail "an HF directory quantizes and answers Paris"
        $BIN --quantize "$DAVROS_QUANT_HF_GGUF" "$TMP/gg.gguf" --type Q4_K_M > /dev/null 2>&1
        [ "$(tensors_sha "$TMP/hf.gguf")" = "$(tensors_sha "$TMP/gg.gguf")" ] &&
            pass "the HF directory's tensors equal its GGUF's" ||
            fail "the HF directory's tensors equal its GGUF's"
    else
        fail "--quantize an HF directory ($(tail -1 "$TMP/hf.log"))"
    fi
fi

refused() {   # refused <name> <args...>: exit non-zero with an Error line
    if $BIN --quantize "${@:2}" > "$TMP/bad.log" 2>&1; then fail "$1 refused"
    else grep -q "Error" "$TMP/bad.log" && pass "$1 refused" || fail "$1 refused with a message"; fi
}
refused "unknown type" "$MODEL" "$TMP/x.gguf" --type IQ2_XXS
refused "missing --type" "$MODEL" "$TMP/x.gguf"
refused "--calib on a text shorter than a chunk" "$MODEL" "$TMP/x.gguf" --type TR3 --calib "$TMP/calib.txt"
refused "same input and output" "$MODEL" "$MODEL" --type Q8_0
refused "quantized source" "$TMP/Q8_0.gguf" "$TMP/x.gguf" --type Q4_K_M
# A NaN in an F16, BF16 or F32 source tensor: refused, no output written.
cp "$MODEL" "$TMP/nan.gguf"
off=$(python3 - "$TMP/nan.gguf" <<'PY'
import struct, sys
f = open(sys.argv[1], 'rb'); rd = lambda n: f.read(n)
u32 = lambda: struct.unpack('<I', rd(4))[0]; u64 = lambda: struct.unpack('<Q', rd(8))[0]
def s(): return rd(u64())
def val(t):
    sz = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
    if t == 8: s()
    elif t == 9:
        et, n = u32(), u64()
        for _ in range(n): val(et)
    else: rd(sz[t])
assert rd(4) == b'GGUF'; u32(); nt, nk = u64(), u64(); align = 32
for _ in range(nk):
    k = s(); t = u32()
    if k == b'general.alignment': align = u32()
    else: val(t)
best = None
for _ in range(nt):
    name = s(); nd = u32(); dims = [u64() for _ in range(nd)]; t = u32(); o = u64()
    if t in (0, 1, 30) and best is None and nd == 2 and dims[1] > 1: best = (o, t)   # a matrix: quantized, not copied
data = (f.tell() + align - 1) // align * align
nan = {0: '0000c07f', 1: '007e', 30: 'c07f'}
print(f"{data + best[0]} {nan[best[1]]}" if best else "-1 x")

PY
)
nanhex=${off#* }; off=${off% *}
if [ "$off" -ge 0 ] 2>/dev/null; then
    printf '%s' "$nanhex" | sed 's/../\\x&/g' | xargs -0 printf '%b' | dd of="$TMP/nan.gguf" bs=1 seek="$off" conv=notrunc status=none
    refused "a NaN in the source" "$TMP/nan.gguf" "$TMP/x.gguf" --type Q4_K_M
    grep -q "not finite" "$TMP/bad.log" && pass "the NaN is named" || fail "the NaN is named"
else
    fail "a float block tensor to plant a NaN in"
fi
[ ! -e "$TMP/x.gguf" ] && pass "no partial output left" || fail "no partial output left"

echo "e2e_quantize: $n_pass passed, $n_fail failed"
[ "$n_fail" -eq 0 ]
