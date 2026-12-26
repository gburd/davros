#!/usr/bin/env bash
# tests/e2e_crash_dump.sh — a fault libxtc cannot contain leaves libxtc's
# crash dump (2026-11-12). With DAVROS_TEST_FAULT=abort, a chat request
# containing "@@davros-crash-engine@@" makes the device thread call abort()
# before its next step; with DAVROS_TEST_FAULT=segv, the device thread
# faults on a bad store there instead (no proc runs on that thread, so the
# fault guard hands it to the crash handler, libxtc report 02). With
# DAVROS_TEST_FAULT=pool-segv the fault runs on the SIMD pool's own threads
# (xtc_par workers, every one of them at once, as a bad index in a kernel
# does; libxtc 2.7 keeps the dump whole then, report 37), and with
# blocking-segv on libxtc's blocking pool, where
# a GPU step's wait runs: libxtc 2026.12.03 opens the fault signals there
# (report 34), so those faults reach the crash handler too. Checks, for
# each:
#   - the process ends by the signal (exit status 134 / 139), not a hang
#     (Windows ends an abort with its fast-fail status 0xC0000409, which
#     Git Bash reports as 127, and an access violation with 0xC0000005,
#     which it reports as 139);
#   - stderr has libxtc's dump: the "xtc fatal signal N" banner, a thread
#     backtrace, and the loop and proc listing.
# Then abort, segv and pool-segv again with --isolate-engine: the engine
# process ends instead, its dump is in the server's log, and the server
# lives on.
# Run with a release build: under ASan the sanitizer's own handlers own the
# signals and the fault guard is off (the script then says so and exits 0).
# Usage: tests/e2e_crash_dump.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_crash_dump.sh <model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT=$((23000 + $$ % 10000))
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
WIN=
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) WIN=1;; esac
cleanup() { [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT

crash_case() {  # crash_case <fault> <signal number> [<server flag>...]
    local fault=$1 sig=$2 st want=$((128 + $2))
    [ -n "$WIN" ] && [ "$sig" = 6 ] && want=127
    shift 2
    DAVROS_TEST_FAULT=$fault $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
        "$@" > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
        sleep 0.5
    done
    grep -q 'test fault armed' "$TMP/server.log" || { fail "$fault: server did not arm the test fault"; cat "$TMP/server.log"; exit 1; }
    if grep -q 'fault guard is off' "$TMP/server.log"; then
        echo "  (skipped: the fault guard and crash handler are off in this build, e.g. under ASan)"
        exit 0
    fi
    grep -q 'crash handler unavailable' "$TMP/server.log" &&
        fail "$fault: libxtc's crash handler did not install"
    curl -s -o /dev/null -m 30 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
        -d '{"messages":[{"role":"user","content":"Hello @@davros-crash-engine@@"}],"max_tokens":8,"temperature":0}'
    for _ in $(seq 1 100); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.1; done
    wait "$SERVER_PID"; st=$?
    SERVER_PID=
    if [ "$st" = "$want" ]; then pass "$fault: the process ended by signal $sig (status $st)"
    else fail "$fault: exit status $st, want $want"; fi
    if grep -q "\*\*\* xtc fatal signal $sig \*\*\*" "$TMP/server.log"; then pass "$fault: libxtc crash banner"
    else fail "$fault: no 'xtc fatal signal $sig' banner"; fi
    if grep -q 'thread backtrace' "$TMP/server.log"; then pass "$fault: thread backtrace"
    else fail "$fault: no backtrace"; fi
    if grep -q '^procs:' "$TMP/server.log" && grep -q '^loops:' "$TMP/server.log"; then pass "$fault: loop and proc listing"
    else fail "$fault: no loops:/procs: listing"; fi
    # Every pool worker faults: the dump's last line counts the ones that
    # waited while the first wrote it.
    if [ "$fault" = pool-segv ]; then
        if grep -qE '^\*\*\* [0-9]+ more thread\(s\) faulted while' "$TMP/server.log"; then
            pass "$fault: the dump counts the other faulting workers"
        else fail "$fault: no 'more thread(s) faulted' line"; fi
    fi
}

crash_case abort 6
crash_case segv 11
# Four pool threads: three workers fault, so two wait on the first's dump.
crash_case pool-segv 11 --threads 4
crash_case blocking-segv 11

# --isolate-engine: the same faults end the engine process, not the server.
# Its dump reaches the server's log (the child shares its stderr), and the
# server stays up and restarts it (tests/e2e_engine_process.sh covers the
# restart's answers).
iso_case() {  # iso_case <fault> <signal number> [<server flag>...]
    local fault=$1 sig=$2
    shift 2
    DAVROS_TEST_FAULT=$fault $BIN --model "$MODEL" --port "$PORT" --server --web-ui off \
        --no-update-check --isolate-engine "$@" > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
        sleep 0.5
    done
    curl -s -o /dev/null -m 60 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"messages":[{"role":"user","content":"Hello @@davros-crash-engine@@"}],
             "max_tokens":8,"temperature":0}'
    sleep 1
    kill -0 "$SERVER_PID" 2>/dev/null \
        && pass "isolated $fault: the server outlives the engine process" \
        || fail "isolated $fault: the server ended"
    grep -q "\*\*\* xtc fatal signal $sig \*\*\*" "$TMP/server.log" &&
        grep -q 'thread backtrace' "$TMP/server.log" && grep -q '^procs:' "$TMP/server.log" \
        && pass "isolated $fault: the engine process's crash banner, backtrace and proc listing" \
        || fail "isolated $fault: no crash dump from the engine process"
    kill -TERM "$SERVER_PID" 2>/dev/null
    wait "$SERVER_PID" 2>/dev/null
    SERVER_PID=
}
iso_case abort 6
iso_case segv 11
iso_case pool-segv 11 --threads 4
echo
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
