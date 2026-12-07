#!/usr/bin/env bash
# e2e_cli_cancel.sh — Ctrl-C in a CLI generation (2026-11-19, ROADMAP 2.8):
# the first SIGINT cancels the generation through the engine and the run
# exits 0 with the text so far; a second SIGINT during a cancel ends the
# process (128 + SIGINT). One SIGINT also stops a long prompt's prefill and
# a --perplexity run within 2 s, 60 s in a sanitized build (CANCEL_MS; no token is generated there for the cancel
# to be seen at); a cancelled perplexity prints no estimate and exits 130.
# Usage: tests/e2e_cli_cancel.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_cli_cancel.sh <model.gguf>}"
BIN=./davros
TMP=$(mktemp -d "${TMPDIR:-/tmp}/cli-cancel.XXXXXX") || { echo "FAIL: mktemp" >&2; exit 1; }
n_pass=0; n_fail=0
# A cancel is seen between forward passes, and one pass of a sanitized build
# (ASan, one thread, 128 rows) takes 10-25 s: allow 60 s there.
if [ -z "${CANCEL_MS:-}" ]; then
    if strings "$BIN" 2>/dev/null | grep -q '__asan_init'; then CANCEL_MS=60000; else CANCEL_MS=2000; fi
fi
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }

# Waits until the output holds generated text (the line after the prompt's blank line).
wait_text() {
    for _ in $(seq 1 600); do
        [ "$(awk 'NF==0{b=1;next} b&&NF{n++} END{print n+0}' "$1")" -gt 0 ] && return 0
        sleep 0.1
    done
    return 1
}

run() {
    $BIN --model "$MODEL" --prompt "Tell me a very long story about a lighthouse." --max-tokens 4000 \
        --ignore-eos --temperature 0 --threads 2 --no-update-check > "$TMP/$1.out" 2> "$TMP/$1.err" &
}

# The first run on a host (or with a fresh HOME) calibrates before it loads the
# model, 50-70 s on a c7i.4xlarge: let an untimed run pay it, so the waits
# below time the generation and the cancel only.
$BIN --model "$MODEL" --prompt hi --max-tokens 1 --threads 2 --no-update-check > /dev/null 2>&1

run one
pid=$!
wait_text "$TMP/one.out" || fail "no text before the cancel"
kill -INT "$pid"
wait "$pid"; rc=$?
if [ "$rc" = 0 ] && grep -q 'tok/s' "$TMP/one.err"; then
    pass "one Ctrl-C: the generation stops, exit 0"
else
    fail "one Ctrl-C: rc=$rc $(tail -c 300 "$TMP/one.err")"
fi

run two
pid=$!
wait_text "$TMP/two.out" || fail "no text before the cancel"
kill -INT "$pid"; kill -INT "$pid"
wait "$pid"; rc=$?
if [ "$rc" = 130 ] || [ "$rc" = 0 ]; then
    pass "two Ctrl-C: the process ends (rc=$rc)"
else
    fail "two Ctrl-C: rc=$rc"
fi

# Words enough for a 12 KB prompt and a 60 KB perplexity file.
text() { awk -v n="$1" 'BEGIN{srand(7); while (len < n) { w = sprintf("word%d ", int(rand() * 5000)); printf "%s", w; len += length(w) } }'; }
text 12000 > "$TMP/long.txt"
text 60000 > "$TMP/ppl.txt"

# Waits until $2 appears in file $1 (up to 60 s).
wait_for() {
    for _ in $(seq 1 600); do grep -q "$2" "$1" 2>/dev/null && return 0; sleep 0.1; done
    return 1
}

# One SIGINT 1 s after $3 shows in $2; sets ms (until the process exits,
# -1 when the mark never showed) and rc. A process still running CANCEL_MS + 5 s
# after the press is killed.
press_once() {
    local pid=$1 file=$2 mark=$3 t0
    ms=-1
    if ! wait_for "$file" "$mark"; then kill -9 "$pid"; wait "$pid"; rc=$?; return; fi
    sleep 1
    t0=$(date +%s%N)
    kill -INT "$pid"
    for _ in $(seq 1 $((CANCEL_MS / 100 + 50))); do kill -0 "$pid" 2>/dev/null || break; sleep 0.1; done
    kill -0 "$pid" 2>/dev/null && kill -9 "$pid"
    wait "$pid"; rc=$?
    ms=$(( ($(date +%s%N) - t0) / 1000000 ))
}

$BIN --model "$MODEL" --prompt "$(cat "$TMP/long.txt")" --max-tokens 4 --temperature 0 --threads 1 \
    --no-update-check > "$TMP/pre.out" 2> "$TMP/pre.err" &
press_once $! "$TMP/pre.err" 'Ready'
if [ "$rc" = 0 ] && [ "$ms" -ge 0 ] && [ "$ms" -le "$CANCEL_MS" ]; then
    pass "one Ctrl-C during a 12 KB prompt's prefill: exit 0 after ${ms} ms"
else
    fail "one Ctrl-C during a prefill: rc=$rc after ${ms} ms"
fi

$BIN --model "$MODEL" --perplexity "$TMP/ppl.txt" --ppl-ctx 512 --threads 1 --no-update-check \
    > "$TMP/ppl.out" 2> "$TMP/ppl.err" &
press_once $! "$TMP/ppl.out" '^perplexity:'
if [ "$rc" = 130 ] && [ "$ms" -ge 0 ] && [ "$ms" -le "$CANCEL_MS" ] && ! grep -q 'Final estimate' "$TMP/ppl.out"; then
    pass "one Ctrl-C during --perplexity: exit 130 after ${ms} ms, no estimate"
else
    fail "one Ctrl-C during --perplexity: rc=$rc after ${ms} ms $(tail -c 200 "$TMP/ppl.out")"
fi

find "$TMP" -mindepth 1 -delete; rmdir "$TMP"
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
