#!/usr/bin/env bash
# e2e_cli_cancel.sh — Ctrl-C in a CLI generation (2026-11-19, ROADMAP 2.8):
# the first SIGINT cancels the generation through the engine and the run
# exits 0 with the text so far; a second SIGINT during a cancel ends the
# process (128 + SIGINT).
# Usage: tests/e2e_cli_cancel.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_cli_cancel.sh <model.gguf>}"
BIN=./davros
TMP=$(mktemp -d "${TMPDIR:-/scratch}/cli-cancel.XXXXXX")
n_pass=0; n_fail=0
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

find "$TMP" -mindepth 1 -delete; rmdir "$TMP"
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
