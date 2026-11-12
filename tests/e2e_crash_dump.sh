#!/usr/bin/env bash
# tests/e2e_crash_dump.sh — a fault libxtc cannot contain leaves libxtc's
# crash dump (2026-11-12). With DAVROS_TEST_FAULT=abort, a chat request
# containing "@@davros-crash-engine@@" makes the device thread call abort()
# before its next step. Checks:
#   - the process ends by SIGABRT (exit status 134), not a hang;
#   - stderr has libxtc's dump: the "xtc fatal signal 6" banner, a thread
#     backtrace, and the loop and proc listing.
# Run with a release build: under ASan the sanitizer's own handlers own the
# signals and the fault guard is off (the script then says so and exits 0).
# Usage: tests/e2e_crash_dump.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_crash_dump.sh <model.gguf>}"
BIN="./davros"
PORT=$((23000 + $$ % 10000))
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
cleanup() { [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT

DAVROS_TEST_FAULT=abort $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
    > "$TMP/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 240); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
    sleep 0.5
done
grep -q 'test fault armed' "$TMP/server.log" || { fail "server did not arm the test fault"; cat "$TMP/server.log"; exit 1; }
if grep -q 'crash handler unavailable\|fault guard is off' "$TMP/server.log"; then
    echo "  (skipped: the fault guard and crash handler are off in this build, e.g. under ASan)"
    exit 0
fi

curl -s -o /dev/null -m 30 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Hello @@davros-crash-engine@@"}],"max_tokens":8,"temperature":0}'
for _ in $(seq 1 100); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.1; done
wait "$SERVER_PID"; st=$?
SERVER_PID=
[ "$st" = 134 ] && pass "the process ended by SIGABRT (status 134)" || fail "exit status $st, want 134"
grep -q '\*\*\* xtc fatal signal 6 \*\*\*' "$TMP/server.log" && pass "libxtc crash banner" || fail "no 'xtc fatal signal 6' banner"
grep -q 'thread backtrace' "$TMP/server.log" && pass "thread backtrace" || fail "no backtrace"
grep -q '^procs:' "$TMP/server.log" && grep -q '^loops:' "$TMP/server.log" && pass "loop and proc listing" \
    || fail "no loops:/procs: listing"
echo
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
