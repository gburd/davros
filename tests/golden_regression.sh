#!/usr/bin/env bash
# golden_regression.sh — TS-5.1: golden-output regression + determinism matrix.
#
# For a fixed model + prompt + --temperature 0, every (--simd, --threads)
# combination must produce byte-identical output. Divergence across SIMD
# backends or thread counts at temperature 0 is a real correctness bug (the
# whole point of greedy decoding is that it's deterministic regardless of how
# the dot products are computed). Also checks that the expected substring
# shows up (a coarse "did it stay coherent" signal) and that --json mode
# produces syntactically valid JSON.
#
# Usage: tests/golden_regression.sh <path-to-gguf-model>
set -u

MODEL="${1:?usage: golden_regression.sh <model.gguf>}"
BIN="./davros"
THREADS_LIST="${GOLDEN_THREADS:-1 2 4}"
SIMD_LIST="${GOLDEN_SIMD:-scalar avx2 avx512f vnni}"

if [ ! -x "$BIN" ]; then
    echo "FAIL: $BIN not found or not executable (run 'make release' first)" >&2
    exit 1
fi
if [ ! -f "$MODEL" ]; then
    echo "FAIL: model not found: $MODEL" >&2
    exit 1
fi

n_pass=0
n_fail=0

run_once() {
    # Prints the generated text (which may span multiple lines, e.g. --json
    # output): everything on stdout after the first blank line (which always
    # separates the startup banner/config dump from the generated text),
    # with trailing blank lines trimmed. "[gen] N tok/s (...)" goes to
    # stderr, already excluded via 2>/dev/null.
    local simd="$1" threads="$2" prompt="$3" extra="$4"
    $BIN --model "$MODEL" --prompt "$prompt" --max-tokens 16 --temperature 0 \
         --seed 42 --simd "$simd" --threads "$threads" $extra 2>/dev/null \
         | awk 'started{buf = buf == "" ? $0 : buf "\n" $0} NF==0 && !started{started=1} END{sub(/\n+$/, "", buf); print buf}'
}

check_contains() {
    local label="$1" haystack="$2" needle="$3"
    if echo "$haystack" | grep -qF "$needle"; then
        echo "  [PASS] $label (contains \"$needle\")"
        n_pass=$((n_pass + 1))
    else
        echo "  [FAIL] $label -- expected to contain \"$needle\", got: $haystack"
        n_fail=$((n_fail + 1))
    fi
}

echo "=== TS-5.1 golden-output regression: $MODEL ==="
echo "--- Determinism matrix: SIMD x threads, prompt 'The capital of France is' ---"

reference=""
for simd in $SIMD_LIST; do
    for threads in $THREADS_LIST; do
        out=$(run_once "$simd" "$threads" "The capital of France is" "")
        label="simd=$simd threads=$threads"
        if [ -z "$reference" ]; then
            reference="$out"
            echo "  [REF]  $label -> \"$out\""
        fi
        if [ "$out" = "$reference" ]; then
            echo "  [PASS] $label matches reference"
            n_pass=$((n_pass + 1))
        else
            echo "  [FAIL] $label DIVERGED: \"$out\" != reference \"$reference\""
            n_fail=$((n_fail + 1))
        fi
        check_contains "$label content check" "$out" "Paris"
    done
done

echo "--- Factual-completion prompt ---"
# The plan's suggested "2 + 2 =" -> "4" check does not hold for tiny
# instruct-tuned models: SmolLM2-135M-Instruct explicitly refuses arithmetic
# ("I don't have the capability to perform arithmetic operations") even at
# --max-tokens 30 -- a genuine model-capability limitation, not an engine
# bug (confirmed deterministic, coherent refusal text, not garbage). Use a
# factual-completion prompt this model handles reliably instead.
out=$(run_once "auto" "4" "The opposite of hot is" "")
check_contains "factual completion" "$out" "cold"

echo "--- /agent: one round, the text master's agent loop wrote ---"
# The agent's conversation starts with BOS whatever add_bos_token says, as
# its own loop did before it ran on the engine; without it SmolLM2 answers
# " the Netherlands, known for" (by 1.55 nats at " Netherlands") and Qwen2.5
# repeats until the budget.  With BOS, SmolLM2 picks each of the five
# checked tokens by at least 0.8 nats, far beyond what a last-bit libm or
# exp polynomial difference moves them (FreeBSD and AVX-512 flipped "The
# capital of France is" at a 0.07-nat tie).
out=$(printf '/agent Amsterdam is a beautiful city in\n/quit\n' |
      $BIN --model "$MODEL" --max-tokens 16 --temperature 0 --threads 4 --no-update-check 2>/dev/null |
      sed -n 's/^> //p' | head -1)
check_contains "/agent round" "$out" "the heart of the Netherlands"

echo "--- the runtime starts before the bandwidth probe uses its blocking pool ---"
# A probe that used the pool first fixed its size, so DAVROS_BLOCKING_POOL
# then failed the runtime and --prompt exited 1 with nothing generated.
cache=$(mktemp -d "${TMPDIR:-/scratch}/golden-bw.XXXXXX")
out=$(DAVROS_CACHE_DIR="$cache" DAVROS_BW_REPROBE=1 DAVROS_BLOCKING_POOL=4 \
      $BIN --model "$MODEL" --prompt "The capital of France is" --max-tokens 16 --temperature 0 \
      --threads 4 --no-update-check 2>&1)
rc=$?
find "$cache" -mindepth 1 -delete; rmdir "$cache"
if [ "$rc" = 0 ] && ! echo "$out" | grep -q "runtime init failed"; then
    check_contains "DAVROS_BLOCKING_POOL=4 with a fresh probe" "$out" "Paris"
else
    echo "  [FAIL] DAVROS_BLOCKING_POOL=4 with a fresh probe: rc=$rc $(echo "$out" | grep -i "runtime" | head -2)"
    n_fail=$((n_fail + 1))
fi

echo "--- a CPU without a feature the build uses: a message and exit 1, not SIGILL ---"
# TN_CPU_DISABLE makes this CPU look as if it lacked the build's last feature
# (the most demanding one: "Built for:" lists them in order).
last=$($BIN --version 2>/dev/null | sed -n 's/^Built for: //p' | awk -F', ' '{print $NF}')
if [ -z "$last" ] || [ "$last" = none ]; then
    echo "  [SKIP] this build needs no optional x86 feature"
else
    out=$(TN_CPU_DISABLE="$last" $BIN --model "$MODEL" --prompt "The capital of France is" \
          --max-tokens 4 --temperature 0 --threads 2 --no-update-check 2>&1)
    rc=$?
    if [ "$rc" = 1 ] && echo "$out" | grep -q "this CPU lacks $last"; then
        echo "  [PASS] TN_CPU_DISABLE=$last: exit 1 naming $last"
        n_pass=$((n_pass + 1))
    else
        echo "  [FAIL] TN_CPU_DISABLE=$last: rc=$rc $(echo "$out" | tail -2)"
        n_fail=$((n_fail + 1))
    fi
fi

echo "--- the portable build's kernel copies (make dist): each one answers ---"
# A dist binary has three copies of the model kernels on x86-64 (two on
# AArch64) and runs the one for the CPU; TN_CPU_DISABLE steps it down to the
# AVX2 copy and the baseline (on AArch64, the baseline).
# TN_CPU_DISABLE=none (no such feature) disables nothing.
copy=$($BIN --version 2>/dev/null | sed -n 's/^Model kernels: //p')
offs="none avx512f avx2"
[ "$(uname -m)" = aarch64 ] && offs="none dotprod"
case "$copy" in
baseline|AVX2|AVX-512|dotprod)
    for off in $offs; do
        got=$(TN_CPU_DISABLE="$off" $BIN --version 2>/dev/null | sed -n 's/^Model kernels: //p')
        out=$(TN_CPU_DISABLE="$off" run_once "auto" "4" "The capital of France is" "")
        check_contains "kernel copy $got (TN_CPU_DISABLE=$off)" "$out" "Paris"
        case "$off:$got" in
        avx2:baseline|avx512f:AVX2|avx512f:baseline|dotprod:baseline|none:*) ;;
        *) echo "  [FAIL] TN_CPU_DISABLE=$off left the $got copy"; n_fail=$((n_fail + 1));;
        esac
    done;;
native) echo "  [SKIP] one copy of the kernels (not a make dist binary)";;
*) echo "  [FAIL] --version printed no Model kernels line"; n_fail=$((n_fail + 1));;
esac

echo "--- JSON mode: syntactic validity ---"
out=$(run_once "auto" "4" "Return a JSON object with a single key 'ok' set to true." "--json")
if command -v python3 >/dev/null 2>&1; then
    if echo "$out" | python3 -c "import sys, json; json.loads(sys.stdin.read())" 2>/dev/null; then
        echo "  [PASS] json_mode output parses as valid JSON: $out"
        n_pass=$((n_pass + 1))
    else
        echo "  [FAIL] json_mode output does NOT parse as JSON: $out"
        n_fail=$((n_fail + 1))
    fi
else
    echo "  [SKIP] python3 not found, cannot validate JSON syntax"
fi

echo ""
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" -eq 0 ]
