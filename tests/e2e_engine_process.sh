#!/usr/bin/env bash
# shellcheck disable=SC2015  # pass and fail always succeed: A && pass || fail is if-then-else
# tests/e2e_engine_process.sh: --isolate-engine runs the whole engine in a
# child process (docs/design/engine-process.md, 2026-12-19). DAVROS_TEST_FAULT
# makes the engine process's next step after a marked request
# ("@@davros-crash-engine@@") abort() (abort) or fault on a bad store (segv);
# DAVROS_TEST_STALL_MS with "@@davros-stall@@" stalls it past --step-timeout.
# For each:
#   - the marked request gets 503 with Retry-After and type engine_restarted;
#   - a request queued behind it (both slots taken) is served (200, Paris);
#   - the server keeps serving new requests, with the right answer;
#   - /v1/config counts one restart, and (abort, segv) no other engine
#     process was given the marked request, also when the engine process
#     writes its frames late (DAVROS_TEST_LINK_FLUSH_MS);
#   - /health and /ready answer 200 afterwards;
#   - the log has libxtc's crash dump from the engine process (abort, segv);
#   - (abort) /metrics has each family once, with the engine process's
#     step histogram;
#   - SIGTERM drains and the process exits 0, with no engine process left.
# Then:
#   - (dying) with the engine process's reaping held back, as its core write
#     holds it, /ready is 503 from the crash on, not from the reaping, and a
#     request sent meanwhile is served by the next engine process;
#   - /health is not answered before the engine process has loaded the model
#     (the listener waits for its hello), and /ready is 503 between a death
#     and the next hello;
#   - an adapter unload asked in that gap is done at once, a load is a
#     retryable 503 at once, and both load after the hello;
#   - a served model unloaded while no engine link runs is freed only once
#     the next link has dropped it (no use-after-free), and loads again;
#   - the server's contexts (request caps, /v1/models, /v1/config) are the
#     ones the engine process sized, and /load's KV budget is its pool
#     and its kv_used_tokens what a running request holds;
#   - (kvpool) after a restart /load's KV budget is the pool of the engine
#     process that runs now, which sized its own;
#   - /ready is 503 while the engine process is silent (SIGSTOP) and 200
#     again when it sends (SIGCONT);
#   - a SIGTERM or SIGINT the server did not send leaves the engine process
#     serving; the server's drain ends it cleanly;
#   - a config file's model-side setting is the start-time value in a
#     restarted engine process, though the file changed on disk meanwhile;
#   - no secret reaches the engine process's command line or arguments;
#   - (stuck, free, dump; Linux) an engine process that stops for good is
#     ended and replaced: one stopped with SIGSTOP, and one that faults
#     inside free() with the allocator's lock held, which libxtc's crash
#     handler then waits for; one whose core is being written, or that is
#     past that and in its exit, is left alone;
#   - an engine process that dies at every step: after the restart budget
#     (5 restarts a minute; the 6th death) the server exits 70;
#   - (draingap) a request that waits for the next engine process when the
#     server is told to stop gets its 503 at once, not after its whole wait;
#   - (earlystop) a server stopped while its engine process is only about to
#     run its engines ends at once, not at the drain's deadline;
#   - no drain frees a proc that had not unwound (libxtc's debug line, in
#     every leg's SIGTERM and with a request in flight), and the give-up
#     with a request parked does, which shows the check can see the line;
#   - (kvcut, kvslow, kvstop) checkpoints a slow disk holds up at the stop:
#     the server names how many the drain's deadline cut off; a drain they
#     fit in writes them all, with no such line and no word of a silent
#     engine process; one stopped in the drain is still found and ended;
#   - an engine process that fails before its hello fails the start (exit 1);
#   - requests past the channel's socket buffer and 1 MiB cap cross whole;
#   - --spec auto follows the engine process's parts (no drafts on the CPU),
#     and /metrics counts a request's drafts as soon as it is answered;
#   - with a 1 MiB main-thread stack limit a prompt run answers, and the
#     server and its engine process start and answer (no Windows: no ulimit);
#   - the engine process frees the requests it served (its RSS stays flat).
# Usage: tests/e2e_engine_process.sh <model.gguf>
# E2E_DEVICE: the device (default cpu). E2E_SERVER_ARGS: extra server flags.
set -u
MODEL="${1:?usage: e2e_engine_process.sh <model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT=${E2E_PORT:-$((23000 + $$ % 9000))}
TMP=$(mktemp -d)
DEV=${E2E_DEVICE:-cpu}
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
cleanup() {
    [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null
    pkill -9 -P $$ 2>/dev/null
    rm -rf "$TMP"
}
trap cleanup EXIT
ulimit -c 0   # each fault leaves a dead engine process; its core is not looked at
STACK_SOFT=$(ulimit -S -s)   # the smallstack case lowers the soft limit, then restores it

start_server() {  # start_server [env assignments...] -- [extra flags]
    local envs=()
    while [ $# -gt 0 ] && [ "$1" != -- ]; do envs+=("$1"); shift; done
    [ "${1:-}" = -- ] && shift
    # --log-level debug: libxtc's own debug records reach the log too (the
    # server's and, through its stderr, each engine process's); stop_server
    # reads one of them.
    # shellcheck disable=SC2086  # E2E_SERVER_ARGS is a flag list
    env "${envs[@]}" "$BIN" --model "$MODEL" --port "$PORT" --server --web-ui off \
        --metrics --no-update-check --threads 2 ${PARALLEL_ARGS---parallel 2} --queue-size 4 \
        --device "$DEV" --isolate-engine --log-level debug ${E2E_SERVER_ARGS:-} "$@" \
        > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 480); do
        curl -s -m 2 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || return 1
        sleep 0.25
    done
    kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
    return 1
}

chat() {  # chat <content> <max_tokens> <out-prefix> [extra json]
    local body="{\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],"
    body+="\"max_tokens\":$2,\"temperature\":0${4:-}}"
    curl -s -m 180 -D "$3.hdr" -o "$3.json" -w '%{http_code}' -X POST \
        "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
        -d "$body" > "$3.code"
}

# Git Bash on Windows has no pgrep, and no /proc entry for a native process:
# there the engine processes are the pids the server logged ("engine process
# started (pid N)", Windows pids), each looked up with tasklist, and a
# process's command line and memory come from PowerShell.
WIN=
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) WIN=1;; esac
# Linux's /proc text files (status, cmdline, environ): FreeBSD has none and
# illumos's status is binary, so there ps answers what it can.
LINUX=
[ "$(uname -s)" = Linux ] && LINUX=1
win_alive() {  # win_alive <winpid>: davros.exe runs at that Windows pid
    tasklist //NH //FI "PID eq $1" 2>/dev/null | grep -qi davros
}
win_ps() {  # win_ps <winpid> <property expression>
    local q="\$p = Get-CimInstance Win32_Process -Filter 'ProcessId=$1'; $2"
    powershell.exe -NoProfile -Command "$q" | tr -d '\r'
}

engine_kids() {  # the server's engine processes still running
    # tr: wc pads its count with blanks on FreeBSD and illumos
    if [ -z "$WIN" ]; then pgrep -P "$1" 2>/dev/null | wc -l | tr -d ' '; return; fi
    local n=0 p
    for p in $(sed -n 's/.*engine process started (pid \([0-9]*\)).*/\1/p' "$TMP/server.log"); do
        win_alive "$p" && n=$((n + 1))
    done
    echo $n
}

engine_kid() {  # the server's running engine process (an OS pid)
    if [ -z "$WIN" ]; then pgrep -P "$SERVER_PID" | head -1; return; fi
    sed -n 's/.*engine process started (pid \([0-9]*\)).*/\1/p' "$TMP/server.log" | tail -1
}

kid_rss_kb() {  # kid_rss_kb <pid>: its resident set (Windows: working set) in kB
    if [ -n "$LINUX" ]; then awk '/VmRSS/{print $2}' "/proc/$1/status"; return; fi
    if [ -z "$WIN" ]; then ps -o rss= -p "$1" | tr -d ' '; return; fi
    win_ps "$1" '[int64]($p.WorkingSetSize / 1024)'
}

# unwound_line: libxtc's debug line in the server's log, from "freed" on, or
# nothing. A loop destroyed with a proc still parked on it frees the proc
# without running its scope finalizers, recovery records or at-exit hooks,
# and libxtc says so at debug level.
unwound_line() {
    sed -n 's/.*\(freed [0-9]* proc.*had not unwound.*\)/\1/p' "$TMP/server.log" | head -1
}

drained() {  # drained <what>: after a drain, which must leave no such proc
    # A count, so that a grep that fails is a failed check.
    [ "$(grep -c 'had not unwound' "$TMP/server.log")" = 0 ] \
        && pass "$1: the drain freed no proc that had not unwound" \
        || fail "$1: the drain $(unwound_line)"
}

stop_server() {  # stop_server <what>: SIGTERM, expect exit 0 and no engine process left
    local spid=$SERVER_PID
    kill -TERM "$SERVER_PID"
    for _ in $(seq 1 160); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        fail "$1: still running 40 s after SIGTERM"; return
    fi
    wait "$SERVER_PID"; local rc=$?; SERVER_PID=
    [ "$rc" = 0 ] && pass "$1: SIGTERM drains, exit 0" || fail "$1: SIGTERM exit code $rc"
    [ "$(engine_kids "$spid")" = 0 ] && pass "$1: no engine process outlives the server" \
        || fail "$1: an engine process outlived the server"
    drained "$1"
}

restarts() {
    curl -s -m 5 "http://127.0.0.1:$PORT/v1/config" |
        sed -n 's/.*"isolate_engine":{"on":true,"restarts":\([0-9]*\).*/\1/p'
}

wait_ready() {  # up to 30 s for /ready 200
    for _ in $(seq 1 120); do
        [ "$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/ready")" = 200 ] &&
            return 0
        sleep 0.25
    done
    return 1
}

one_fault() {  # one_fault <name> <marker> <env> [extra flags]
    local f=$1 mark=$2 envv=$3; shift 3
    start_server "$envv" -- "$@" ||
        { fail "$f: server did not start"; tail -20 "$TMP/server.log"; return; }
    [ "$(engine_kids "$SERVER_PID")" = 1 ] && pass "$f: the engine runs in one child process" \
        || fail "$f: $(engine_kids "$SERVER_PID") child processes"
    # Two slots: the marked request and a filler run, so the third is
    # queued (not started) when the engine process dies, and keeps its place.
    chat "Tell a long story. $mark" 64 "$TMP/a" ',"ignore_eos":true' &
    local A=$!
    sleep 0.2
    chat 'Tell another long story.' 64 "$TMP/f" ',"ignore_eos":true' &
    local F=$!
    sleep 0.3
    chat 'What is the capital of France?' 16 "$TMP/b" &
    local B=$!
    wait $A $F $B
    # The engine process writes a job's STARTED to the server before the
    # job's first step can run (engine.c's sync_started), so the server knows
    # the marked job had started when its step ends the process: it answers
    # that job, and the next engine process is not given it again.
    if [ "$(cat "$TMP/a.code")" = 503 ] && grep -qi '^Retry-After:' "$TMP/a.hdr" &&
       grep -q '"type":"engine_restarted","retryable":true' "$TMP/a.json"; then
        pass "$f: the request whose step failed got a retryable 503"
    else
        fail "$f: failed request: code '$(cat "$TMP/a.code")' $(head -c 200 "$TMP/a.json")"
    fi
    [ "$(cat "$TMP/b.code")" = 200 ] && grep -q Paris "$TMP/b.json" \
        && pass "$f: the request queued behind it was served" \
        || fail "$f: queued request: code '$(cat "$TMP/b.code")' $(head -c 200 "$TMP/b.json")"
    wait_ready || fail "$f: /ready not 200 within 30 s"
    chat 'What is the capital of France?' 16 "$TMP/c"
    [ "$(cat "$TMP/c.code")" = 200 ] && grep -q Paris "$TMP/c.json" \
        && pass "$f: a new request is answered (Paris)" \
        || fail "$f: new request: $(cat "$TMP/c.code")"
    local r; r=$(restarts)
    [ "$r" = 1 ] && pass "$f: /v1/config counts the engine process's one restart" \
        || fail "$f: restarts '$r'"
    if [ "$f" != hang ]; then
        r=$(grep -c 'test fault armed by job ' "$TMP/server.log")
        [ "$r" = 1 ] && pass "$f: no other engine process was given the failing request" \
            || fail "$f: the failing request reached $r engine processes"
    fi
    local h rd
    h=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")
    rd=$(curl -s -m 5 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/ready")
    [ "$h" = 200 ] && [ "$rd" = 200 ] && pass "$f: /health and /ready are 200" \
        || fail "$f: health $h ready $rd"
    if [ "$f" = free ]; then
        # Its dump ends where the handler first allocates: only the banner is certain.
        # (An allocator that takes no lock there lets the dump finish.)
        if ! grep -q '\*\*\* xtc fatal signal' "$TMP/server.log"; then
            fail "$f: no crash banner in the log"
        elif grep -q 'has not ended: ending it' "$TMP/server.log"; then
            pass "$f: the engine process stopped in its crash handler and the server ended it"
        elif grep -q 'the engine process ended (down kind [0-9]*, exit 0, signal 6)' \
                "$TMP/server.log"; then
            pass "$f: the engine process ended by itself, of its abort"
        else
            fail "$f: the engine process neither ended by itself nor was ended by the server"
        fi
    elif [ "$f" != hang ]; then
        grep -q '\*\*\* xtc fatal signal' "$TMP/server.log" &&
            grep -q 'thread backtrace' "$TMP/server.log" \
            && pass "$f: the engine process left libxtc's crash dump in the server's log" \
            || fail "$f: no crash dump in the log"
    else
        grep -q 'no progress for' "$TMP/server.log" \
            && pass "$f: the engine process's watchdog logged the hang" \
            || fail "$f: no hang line in the log"
    fi
    if [ "$f" = abort ]; then
        # /metrics joins the engine process's page: each family once, and
        # the engine's step histogram counts the steps run in the child.
        curl -s -m 10 "http://127.0.0.1:$PORT/metrics" > "$TMP/m.txt"
        local dup steps
        dup=$(grep '^# TYPE' "$TMP/m.txt" | awk '{print $3}' | sort | uniq -d | head -3 |
            tr '\n' ' ')
        steps=$(awk '$1 == "davros_step_seconds_count" { print $2 }' "$TMP/m.txt")
        [ -z "$dup" ] && [ "${steps:-0}" -gt 0 ] \
            && pass "$f: /metrics has each family once and the engine process's steps ($steps)" \
            || fail "$f: /metrics: families twice '$dup', steps '${steps:-none}'"
    fi
    stop_server "$f"
}

want() { [ -z "${E2E_ONLY:-}" ] || [[ " $E2E_ONLY " == *" $1 "* ]]; }   # E2E_ONLY: a subset

want abort && one_fault abort '@@davros-crash-engine@@' DAVROS_TEST_FAULT=abort
want segv && one_fault segv '@@davros-crash-engine@@' DAVROS_TEST_FAULT=segv
want hang && one_fault hang '@@davros-stall@@' DAVROS_TEST_STALL_MS=30000 --step-timeout 2
# The same with every frame of the engine process written 300 ms late: the
# step that ends the process would beat the marked job's STARTED to the
# server if the engine did not wait for it, and the job would run again in
# the next engine process.
want lateflush && DAVROS_TEST_LINK_FLUSH_MS=300 \
    one_fault lateflush '@@davros-crash-engine@@' DAVROS_TEST_FAULT=abort

# A crashed engine process is reaped only once its core is written, which
# for a large model takes minutes; DAVROS_TEST_DOWN_MS stands in for that
# (the server handles the DOWN 3 s late). The server must act on the end of
# the engine process's channel instead: /ready 503 at once, and a request
# sent before the reaping waits for the next engine process.
want dying && { start_server DAVROS_TEST_FAULT=abort DAVROS_TEST_DOWN_MS=3000 -- ||
    fail "dying: server did not start"; }
if want dying && [ -n "$SERVER_PID" ]; then
    chat 'Hello @@davros-crash-engine@@' 8 "$TMP/dy" &
    R=$!
    t0=$(date +%s%N) t503=
    for _ in $(seq 1 100); do
        [ "$(curl -s -m 1 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/ready")" = 503 ] &&
            { t503=$(( ($(date +%s%N) - t0) / 1000000 )); break; }
        sleep 0.02
    done
    [ -n "$t503" ] && [ "$t503" -lt 2000 ] \
        && pass "dying: /ready is 503 $t503 ms after the crash request, before the reaping" \
        || fail "dying: /ready 503 after '${t503:-never}' ms (the reaping is held 3000 ms)"
    chat 'What is the capital of France?' 16 "$TMP/dq"
    wait $R
    [ "$(cat "$TMP/dq.code")" = 200 ] && grep -q Paris "$TMP/dq.json" \
        && pass "dying: a request sent before the reaping is served by the next engine process" \
        || fail "dying: the request sent before the reaping: code '$(cat "$TMP/dq.code")'"
    [ "$(restarts)" = 1 ] && pass "dying: one restart" || fail "dying: restarts '$(restarts)'"
    wait_ready && pass "dying: /ready is 200 again" || fail "dying: /ready not 200 again"
    stop_server dying
fi

# /ready during a restart: 503 between the death and the next hello. The
# hold keeps the gap long enough to see (the engine process sleeps before
# its hello).
want ready && { start_server DAVROS_TEST_FAULT=abort -- || fail "ready: server did not start"; }
if want ready && [ -n "$SERVER_PID" ]; then
    chat 'Hello @@davros-crash-engine@@' 8 "$TMP/r" &
    R=$!
    seen=
    for _ in $(seq 1 200); do
        [ "$(curl -s -m 1 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/ready")" = 503 ] &&
            { seen=1; break; }
        sleep 0.02
    done
    wait $R
    [ -n "$seen" ] && pass "ready: /ready is 503 while the engine process restarts" \
        || echo "  (skipped: the restart was faster than the /ready polls)"
    wait_ready && pass "ready: /ready is 200 again after the next hello" \
        || fail "ready: not 200 again"
    stop_server ready
fi

# /ready follows a silent engine process (one that stops sending, as one
# does while the kernel writes its core: its end is seen only once it is
# reaped): stopped (SIGSTOP), it is 503 within the silence deadline
# (DAVROS_TEST_SILENCE_MS 2000 here) and a second; continued (SIGCONT), 200
# again, with no restart. Windows has no SIGSTOP.
if want silent && [ -n "$WIN" ]; then
    echo "  (silent: skipped: Windows has no SIGSTOP to stop the engine process with)"
elif want silent; then
    start_server DAVROS_TEST_SILENCE_MS=2000 -- || fail "silent: server did not start"
fi
if want silent && [ -z "$WIN" ] && [ -n "$SERVER_PID" ]; then
    kid=$(engine_kid)
    r0=$(restarts)
    kill -STOP "$kid"
    t0=$(date +%s%N) t503=
    for _ in $(seq 1 80); do
        [ "$(curl -s -m 1 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/ready")" = 503 ] &&
            { t503=$(( ($(date +%s%N) - t0) / 1000000 )); break; }
        sleep 0.05
    done
    h=$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")
    kill -CONT "$kid"
    [ -n "$t503" ] && [ "$t503" -lt 3000 ] && [ "$h" = 200 ] \
        && pass "silent: a stopped engine process makes /ready 503 in $t503 ms (/health 200)" \
        || fail "silent: /ready 503 after '${t503:-never}' ms of SIGSTOP (deadline 2000), health $h"
    wait_ready && [ "$(restarts)" = "$r0" ] \
        && pass "silent: after SIGCONT /ready is 200 again, with no restart" \
        || fail "silent: after SIGCONT /ready not 200 (restarts $r0 -> $(restarts))"
    stop_server silent
fi

# An engine process that stops for good is ended and replaced (Linux): the
# link ends one that is still there DAVROS_TEST_STUCK_MS (10 s by default)
# after it went silent, or after its channel ended.
LINUX=; [ "$(uname -s)" = Linux ] && LINUX=1
if want stuck && [ -z "$LINUX" ]; then
    echo "  (stuck: skipped: only on Linux does the server end a stopped engine process)"
elif want stuck; then
    start_server DAVROS_TEST_SILENCE_MS=2000 DAVROS_TEST_STUCK_MS=2000 -- ||
        fail "stuck: server did not start"
fi
if want stuck && [ -n "$LINUX" ] && [ -n "$SERVER_PID" ]; then
    kid=$(engine_kid)
    chat 'Tell a very long story.' 2000 "$TMP/sa" ',"ignore_eos":true' &
    A=$!
    sleep 1
    kill -STOP "$kid"   # and never continued
    t0=$(date +%s)
    chat 'What is the capital of France?' 16 "$TMP/sb" &
    B=$!
    wait $A $B
    took=$(( $(date +%s) - t0 ))
    [ "$(cat "$TMP/sa.code")" = 503 ] && grep -q '"type":"engine_restarted"' "$TMP/sa.json" &&
        [ "$took" -lt 60 ] \
        && pass "stuck: the request a stopped engine process was running got a retryable 503" \
        || fail "stuck: running request: code '$(cat "$TMP/sa.code")' after $took s"
    [ "$(cat "$TMP/sb.code")" = 200 ] && grep -q Paris "$TMP/sb.json" \
        && pass "stuck: a request sent to it was served by the next engine process ($took s)" \
        || fail "stuck: new request: code '$(cat "$TMP/sb.code")' after $took s"
    wait_ready && [ "$(restarts)" = 1 ] && ! kill -0 "$kid" 2>/dev/null &&
        grep -q 'has not ended: ending it' "$TMP/server.log" \
        && pass "stuck: the server ended the stopped engine process and started the next" \
        || fail "stuck: restarts '$(restarts)', the stopped process $(kill -0 "$kid" 2>/dev/null &&
            echo 'still there' || echo gone)"
    kill -KILL "$kid" 2>/dev/null   # what the server did not end
    stop_server stuck
fi

# The real case: glibc aborts from a double free with the arena's lock held
# (one arena, so it is the faulting thread's own), libxtc's crash handler
# allocates, and the engine process stops in it with no core and no exit.
if want free && [ -n "$LINUX" ] && getconf GNU_LIBC_VERSION > /dev/null 2>&1; then
    GLIBC_TUNABLES=glibc.malloc.arena_max=1 DAVROS_TEST_STUCK_MS=2000 \
        one_fault free '@@davros-crash-engine@@' DAVROS_TEST_FAULT=free
elif want free; then
    echo "  (free: skipped: needs Linux and glibc's abort from a double free)"
fi

# An engine process whose core the kernel is still writing when the wait
# runs out is left to finish (the kill would cut the core), and so is one
# past its dump that the kernel has not finished ending (from 8 ms on the CPU
# to 206 ms on an A10G), so the server asks every 20 ms here.
if want dump && [ -z "$LINUX" ]; then
    echo "  (dump: skipped: only on Linux does the server end a stopped engine process)"
elif want dump; then
    start_server DAVROS_TEST_FAULT=abort DAVROS_TEST_STUCK_MS=20 -- ||
        fail "dump: server did not start"
fi
if want dump && [ -n "$LINUX" ] && [ -n "$SERVER_PID" ]; then
    chat 'Say hi. @@davros-crash-engine@@' 16 "$TMP/da"
    wait_ready || fail "dump: /ready not 200 within 30 s"
    # Not only at a line's start: the crash dump shares the log and may leave a line open.
    t1=$(sed -n 's/.*\[\([0-9.]*\)\] WARN .*channel ended.*/\1/p' "$TMP/server.log" | head -1)
    t2=$(sed -n 's/.*\[\([0-9.]*\)\] WARN .*the engine process ended (down.*/\1/p' \
        "$TMP/server.log" | head -1)
    ms=$(awk -v a="${t1:-0}" -v b="${t2:-0}" 'BEGIN { printf "%d", (b - a) * 1000 }')
    if [ "$ms" -lt 40 ]; then
        echo "  (dump: not checked: an aborted engine process is reaped in $ms ms on this host)"
    elif ! grep -q 'has not ended: ending it' "$TMP/server.log" &&
         grep -q 'the engine process ended (down kind [0-9]*, exit 0, signal 6)' "$TMP/server.log"
    then
        pass "dump: an aborted engine process is left to write its core and end ($ms ms)"
    else
        fail "dump: the server ended an engine process that was writing its core or ending ($ms ms)"
    fi
    stop_server dump
fi

# A stop signal the server did not send (a terminal's Ctrl-C, a service
# manager's or `timeout`'s SIGTERM reach every process of the server's
# group) does not end the engine process: the server's drain does, after
# its requests. Sent here to the engine process alone, while a request
# runs: the request answers 200 and no restart follows.
if want termsig && [ -n "$WIN" ]; then
    echo "  (termsig: skipped: Windows has no SIGTERM to send the engine process)"
elif want termsig; then
    start_server -- || fail "termsig: server did not start"
fi
if want termsig && [ -z "$WIN" ] && [ -n "$SERVER_PID" ]; then
    kid=$(engine_kid)
    r0=$(restarts)
    chat 'Tell a long story.' 48 "$TMP/ts" ',"ignore_eos":true' &
    T=$!
    sleep 0.5
    kill -TERM "$kid"; kill -INT "$kid"
    wait $T
    [ "$(cat "$TMP/ts.code")" = 200 ] && [ "$(engine_kid)" = "$kid" ] && [ "$(restarts)" = "$r0" ] \
        && pass "termsig: SIGTERM and SIGINT from outside leave the engine process serving (200)" \
        || fail "termsig: [$(cat "$TMP/ts.code")] engine $kid -> $(engine_kid)," \
            "restarts $r0 -> $(restarts)"
    stop_server termsig
    grep -q 'engine process ended (down kind 0,' "$TMP/server.log" \
        && pass "termsig: the server's drain ends the engine process cleanly" \
        || fail "termsig: $(grep -o 'engine process ended (.*' "$TMP/server.log" | tail -1)"
fi

# Adapter calls between an engine process's death and the next one's hello
# (DAVROS_TEST_HELLO_MS holds the hello) are answered at once, never after
# the call's 60 s timeout: an unload is done (the next engine process
# replays the adapters without it), a load is a retryable 503. After the
# hello the load succeeds, and the unloaded adapter loads again (the next
# engine process does not have it). The adapter: rank 8 on down, of the
# model's shape (the server log names it after a probe of the wrong one).
mk_lora() {  # mk_lora <out> <n_layers> <dim> <q_dim> <kv_dim> <hidden_dim>
    python3 - "$@" <<'PY'
import random, struct, sys
out = sys.argv[1]
L, dim, q_dim, kv, hid = map(int, sys.argv[2:7])
rank, mask = 8, 1 << 6
rnd = random.Random(7)
def blk(n): return struct.pack("<%de" % n, *[rnd.uniform(-0.05, 0.05) for _ in range(n)])
with open(out, "wb") as f:
    f.write(struct.pack("<IIiifiiiii", 0x41524F4C, 1, L, rank, 16.0, dim, hid, mask, kv, q_dim))
    f.write(b"\0" * 24)
    for _ in range(L): f.write(blk(rank * hid) + blk(dim * rank))
PY
}
lora_post() {  # lora_post <load|unload> <body> <out>: the status; the time in <out>.t
    local t0; t0=$(date +%s%N)
    curl -s -m 90 -D "$3.hdr" -o "$3.json" -w '%{http_code}' -X POST \
        "http://127.0.0.1:$PORT/v1/lora/$1" -d "$2"
    echo $(( ($(date +%s%N) - t0) / 1000000 )) > "$3.t"
}
if want loragap; then
    mkdir -p "$TMP/loras"
    mk_lora "$TMP/loras/probe.lora.bin" 1 1 1 1 1
    start_server DAVROS_TEST_FAULT=abort DAVROS_TEST_HELLO_MS=8000 -- \
        --lora-dir "$TMP/loras" || fail "loragap: server did not start"
fi
if want loragap && [ -n "$SERVER_PID" ]; then
    lora_post load '{"name":"probe","path":"probe.lora.bin"}' "$TMP/lp" > /dev/null
    shape=$(grep -o 'model: n_layers=.* hidden_dim=[0-9]*' "$TMP/server.log" | tail -1 |
        grep -o '=[0-9]*' | tr -d = | tr '\n' ' ')
    # shellcheck disable=SC2086  # five numbers
    mk_lora "$TMP/loras/a.lora.bin" $shape && cp "$TMP/loras/a.lora.bin" "$TMP/loras/b.lora.bin"
    l0=$(lora_post load '{"name":"alpha","path":"a.lora.bin"}' "$TMP/l0")
    chat 'Hello @@davros-crash-engine@@' 8 "$TMP/r"
    # The marked request's 503 comes once the server saw the death; the gap
    # follows.
    u1=$(lora_post unload '{"name":"alpha"}' "$TMP/u1")
    l1=$(lora_post load '{"name":"beta","path":"b.lora.bin"}' "$TMP/l1")
    rd=$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/ready")
    t="$(cat "$TMP/u1.t") and $(cat "$TMP/l1.t")"
    [ "$l0" = 200 ] && [ "$u1" = 200 ] && [ "$(cat "$TMP/u1.t")" -lt 5000 ] &&
        [ "$l1" = 503 ] && [ "$(cat "$TMP/l1.t")" -lt 5000 ] && [ "$rd" = 503 ] &&
        grep -qi '^Retry-After:' "$TMP/l1.hdr" \
        && pass "loragap: in the gap an unload is done, a load a retryable 503 ($t ms)" \
        || fail "loragap: load $l0, then in the gap unload $u1, load $l1 ($t ms), /ready $rd"
    wait_ready || fail "loragap: /ready not 200 within 30 s"
    l2=$(lora_post load '{"name":"beta","path":"b.lora.bin"}' "$TMP/l2")
    l3=$(lora_post load '{"name":"alpha","path":"a.lora.bin"}' "$TMP/l3")
    [ "$l2" = 200 ] && [ "$l3" = 200 ] \
        && pass "loragap: after the hello the load succeeds and the unloaded adapter loads again" \
        || fail "loragap: after the hello load beta $l2, alpha $l3 $(head -c 80 "$TMP/l3.json")"
    stop_server loragap
fi

# A served model unloaded while no engine link runs (between an engine
# process's death and the next, held open 3 s by DAVROS_TEST_RESTART_MS):
# the unload answers 200, the next link never touches the freed shell (an
# ASan build aborts on the use-after-free), the next engine process serves
# without it, and it loads again afterwards.
if want modelgap; then
    mkdir -p "$TMP/mdir"
    ln -s "$(realpath "$MODEL")" "$TMP/mdir/second.gguf"
    start_server DAVROS_TEST_FAULT=abort DAVROS_TEST_RESTART_MS=3000 -- \
        --models-dir "$TMP/mdir" || fail "modelgap: server did not start"
fi
if want modelgap && [ -n "$SERVER_PID" ]; then
    mload() {  # mload <out>: loads "second"; the status
        curl -s -m 120 -o "$1.json" -w '%{http_code}' -X POST \
            "http://127.0.0.1:$PORT/v1/models/load" -d '{"name":"second","path":"second.gguf"}'
    }
    listed() {  # 1 when /v1/models lists "second"
        curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys
print(sum(m["id"] == "second" for m in json.load(sys.stdin)["data"]))'
    }
    # Under --models-dir a request names its model; the primary's is its id.
    pid=$(curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
    l0=$(mload "$TMP/ml0")
    chat 'What is the capital of France?' 16 "$TMP/m0" ',"model":"second"'
    chat 'Hello @@davros-crash-engine@@' 8 "$TMP/mr" ",\"model\":\"$pid\""
    u=$(curl -s -m 60 -o /dev/null -w '%{http_code}' -X POST \
        "http://127.0.0.1:$PORT/v1/models/unload" -d '{"name":"second"}')
    rd=$(curl -s -m 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/ready")
    [ "$l0" = 200 ] && [ "$(cat "$TMP/m0.code")" = 200 ] && [ "$u" = 200 ] && [ "$rd" = 503 ] \
        && pass "modelgap: a served model unloads (200) while no engine link runs" \
        || fail "modelgap: load $l0, request $(cat "$TMP/m0.code"), unload in the gap $u,\
 /ready $rd"
    wait_ready || fail "modelgap: /ready not 200 within 30 s"
    chat 'What is the capital of France?' 16 "$TMP/m1" ",\"model\":\"$pid\""
    n1=$(listed)
    l1=$(mload "$TMP/ml1")
    chat 'What is the capital of France?' 16 "$TMP/m2" ',"model":"second"'
    asan=$(grep -c 'AddressSanitizer' "$TMP/server.log")
    kill -0 "$SERVER_PID" 2>/dev/null && [ "$asan" = 0 ] &&
        [ "$(cat "$TMP/m1.code")" = 200 ] && grep -q Paris "$TMP/m1.json" && [ "$n1" = 0 ] &&
        [ "$l1" = 200 ] && [ "$(cat "$TMP/m2.code")" = 200 ] && grep -q Paris "$TMP/m2.json" \
        && pass "modelgap: the next engine process serves without it, and it loads again" \
        || fail "modelgap: ASan lines $asan, primary $(cat "$TMP/m1.code"), listed $n1, reload\
 $l1, request $(cat "$TMP/m2.code") $(grep -m1 -o 'ERROR: AddressSanitizer: [a-z-]*' \
            "$TMP/server.log")"
    grep -a -A8 'ERROR: AddressSanitizer' "$TMP/server.log" | cut -c1-160 | head -10
    if kill -0 "$SERVER_PID" 2>/dev/null; then stop_server modelgap; else SERVER_PID=; fi
fi

# The engine process's contexts are the server's: with DAVROS_TEST_ENGINE_CTX
# the engine process alone runs with --ctx-size 512 (as when it has less
# RAM free than the server, or a flag the server cannot see), and the
# server's view follows its hello: /v1/models' context_length for the
# primary and a --serve-model model, /v1/config's max_tokens limit, and a
# prompt of 600 token ids refused as too long (400) by the server itself.
if want childctx; then
    mkdir -p "$TMP/cdir"
    ln -s "$(realpath "$MODEL")" "$TMP/cdir/second.gguf"
    start_server DAVROS_TEST_ENGINE_CTX=512 -- --ctx-size 2048 \
        --serve-model "second=$TMP/cdir/second.gguf" || fail "childctx: server did not start"
fi
if want childctx && [ -n "$SERVER_PID" ]; then
    lens=$(curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" | python3 -c 'import json,sys
print(" ".join(str(m.get("context_length")) for m in json.load(sys.stdin)["data"]))')
    lim=$(curl -s -m 5 "http://127.0.0.1:$PORT/v1/config" |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["limits"]["max_tokens"]["max"])')
    pid=$(curl -s -m 5 "http://127.0.0.1:$PORT/v1/models" |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
    # 600 token ids: inside the server's 2048, past the engine process's 512.
    ids=$(python3 -c 'print(",".join(["42"] * 600))')
    long=$(curl -s -m 60 -o "$TMP/cl.json" -w '%{http_code}' -X POST \
        "http://127.0.0.1:$PORT/v1/completions" -H "Content-Type: application/json" \
        -d "{\"model\":\"$pid\",\"prompt\":[$ids],\"max_tokens\":2}")
    param=$(python3 -c 'import json,sys
print(json.load(open(sys.argv[1]))["error"].get("param"))' "$TMP/cl.json" 2>/dev/null)
    [ "$lens" = "512 512" ] && [ "$lim" = 512 ] && [ "$long" = 400 ] && [ "$param" = prompt ] \
        && pass "childctx: the server takes the engine process's contexts (512)" \
        || fail "childctx: context_length '$lens', max_tokens limit $lim, 600-token prompt\
 $long param $param (want 512 512, 512, 400 prompt)"
    # /load's KV budget is the engine process's pool, as /v1/config's (row
    # 3-173): two slots of 512 there, where the server would have sized 2048.
    kvc=$(curl -s -m 5 "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys
print(json.load(sys.stdin)["features"]["parallel"]["kv_budget_tokens_total"])')
    kvl=$(curl -s -m 5 "http://127.0.0.1:$PORT/load" |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["kv_budget_tokens"])')
    [ "$kvl" = "$kvc" ] && [ "${kvl:-0}" -gt 0 ] \
        && pass "childctx: /load's kv_budget_tokens is the engine process's pool ($kvl)" \
        || fail "childctx: /load's kv_budget_tokens '$kvl', /v1/config's '$kvc'\
 (want the same, above 0)"
    # /load's kv_used_tokens while a request runs (row 3-175): the positions
    # it holds (two blocks of 16 or more once it generates, the pool at
    # most), not the 0 of the engine's last idle moment.
    chat 'Tell a long story about a lighthouse.' 200 "$TMP/kv" \
        ",\"model\":\"$pid\",\"ignore_eos\":true" &
    KV=$!
    kvu=$(python3 - "$PORT" <<'PY'
import json, sys, time, urllib.error, urllib.request
most = seen = 0
for _ in range(400):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%s/load" % sys.argv[1], timeout=5) as r:
            l = json.load(r)
    except urllib.error.HTTPError as e:   # 503 with the document while the queue is full
        l = json.loads(e.read())
    if l["running"] >= 1:
        seen += 1
        most = max(most, l["kv_used_tokens"])
    elif seen:
        break
    time.sleep(0.02)
print(most, seen)
PY
)
    wait $KV
    read -r kv_most kv_seen <<< "$kvu"
    [ "${kv_seen:-0}" -ge 1 ] && [ "${kv_most:-0}" -ge 32 ] && [ "${kv_most:-0}" -le "$kvl" ] \
        && pass "childctx: /load shows the KV positions a running request holds\
 (up to $kv_most in $kv_seen scrapes)" \
        || fail "childctx: /load's kv_used_tokens while a request ran: most '${kv_most:-}' in\
 '${kv_seen:-}' scrapes with running >= 1 (want 32 to $kvl)"
    chat 'What is the capital of France?' 16 "$TMP/c2" ",\"model\":\"$pid\""
    [ "$(cat "$TMP/c2.code")" = 200 ] && grep -q Paris "$TMP/c2.json" \
        && pass "childctx: a request is answered (Paris)" \
        || fail "childctx: request $(cat "$TMP/c2.code") $(head -c 120 "$TMP/c2.json")"
    stop_server childctx
fi

# /load's KV budget is the pool of the engine process that runs, not the
# first one's: each engine process sizes its pool from the memory free at
# its own start. DAVROS_TEST_ENGINE_KV_FILE stands in for memory that fell
# meanwhile: the file is written between the two starts, so the restarted
# engine process alone runs with that --kv-ram-fraction and its pool holds
# one context where the first one's held two.
kv_budgets() {  # /load's kv_budget_tokens, then /v1/config's kv_budget_tokens_total
    python3 - "$PORT" <<'PY'
import json, sys, urllib.error, urllib.request
def get(path):
    try:
        with urllib.request.urlopen("http://127.0.0.1:%s%s" % (sys.argv[1], path), timeout=5) as r:
            return json.load(r)
    except urllib.error.HTTPError as e:   # /load: 503 with the document
        return json.loads(e.read())
print(get("/load")["kv_budget_tokens"],
      get("/v1/config")["features"]["parallel"]["kv_budget_tokens_total"])
PY
}
if want kvpool && [ "$DEV" != cpu ]; then
    echo "  (kvpool: not checked: device parts size their own KV; the CPU run checks it)"
fi
if want kvpool && [ "$DEV" = cpu ]; then
    start_server DAVROS_TEST_FAULT=abort DAVROS_TEST_ENGINE_KV_FILE="$TMP/kvfrac" -- \
        --ctx-size 256 || fail "kvpool: server did not start"
fi
if want kvpool && [ "$DEV" = cpu ] && [ -n "$SERVER_PID" ]; then
    read -r l0 c0 <<< "$(kv_budgets)"
    echo 0.000001 > "$TMP/kvfrac"
    chat 'Hello @@davros-crash-engine@@' 8 "$TMP/kp"
    wait_ready || fail "kvpool: /ready not 200 after the restart"
    # The next engine process's /v1/config follows its hello by one record.
    for _ in $(seq 1 40); do
        read -r l1 c1 <<< "$(kv_budgets)"
        [ "${c1:-$c0}" != "$c0" ] && break
        sleep 0.25
    done
    [ "$l0" = "$c0" ] && [ "${c1:-0}" -gt 0 ] && [ "${c1:-0}" -lt "${c0:-0}" ] \
        && pass "kvpool: the restarted engine process sized a smaller pool ($c0, then $c1 tokens)" \
        || fail "kvpool: pools by /v1/config: first '$c0' (/load '$l0'), restarted '$c1'\
 (want the same at first, then a smaller one)"
    [ "$l1" = "$c1" ] \
        && pass "kvpool: /load's kv_budget_tokens is the running engine process's pool ($l1)" \
        || fail "kvpool: /load's kv_budget_tokens '$l1' after the restart, /v1/config's '$c1'\
 (the first engine process's pool: '$l0')"
    # A count, so that a grep that fails is a failed check.
    [ "$(grep -c "the engine process's KV budget is" "$TMP/server.log")" = 1 ] \
        && pass "kvpool: the log names the restarted engine process's pool once" \
        || fail "kvpool: log lines naming the new pool:\
 $(grep -c "the engine process's KV budget is" "$TMP/server.log") (want 1)"
    stop_server kvpool
fi

# The engine process gets the server's arguments as prepared at start: the
# config file (here the API key) is read once, by the server; removed from
# disk later, it is not read again by a restarted engine process, and the
# secret it set is not passed to the engine process at all.
CFG=$TMP/config.toml
KEY=e2etestkeyabc
AUTH="Authorization: Bearer $KEY"
# parallel sizes the batch core, in the engine process, whose hello tells
# the server the slots it runs (/v1/config isolate_engine.slots). It is not in
# the file at the start (one slot) and is added before a restart: an
# engine process that read the file again would run three.
printf 'api-key = "%s"\n' "$KEY" > "$CFG"
want argv && { PARALLEL_ARGS='' start_server DAVROS_CONFIG="$CFG" DAVROS_TEST_FAULT=abort -- ||
    fail "argv: server did not start"; }
if want argv && [ -n "$SERVER_PID" ]; then
    kid=$(engine_kid)
    # Windows shows no other process's environment; the engine process gets
    # the server's unchanged there (CreateProcessW with no environment block).
    # FreeBSD and illumos: the command line from ps, the environment not read.
    if [ -n "$WIN" ]; then
        cmd=$(win_ps "$kid" '$p.CommandLine'); envv=
    elif [ -n "$LINUX" ]; then
        cmd=$(tr '\0' ' ' < "/proc/$kid/cmdline"); envv=$(tr '\0' '\n' < "/proc/$kid/environ")
    else
        cmd=$(ps -o args= -p "$kid"); envv=
    fi
    if [ -n "$kid" ] && [ -n "$cmd" ] && ! grep -q "$KEY" <<< "$cmd" &&
       ! grep -q "$KEY" <<< "$envv"; then
        pass "argv: the API key is not in the engine process's command line or environment"
    else
        fail "argv: the engine process holds the API key"
    fi
    printf 'api-key = "%s"\nparallel = 3\n' "$KEY" > "$CFG"
    curl -s -m 60 -o /dev/null -H "$AUTH" \
        "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"Hi @@davros-crash-engine@@"}],"max_tokens":4}'
    wait_ready || true
    code=$(curl -s -m 60 -o "$TMP/k.json" -w '%{http_code}' -H "$AUTH" \
        "http://127.0.0.1:$PORT/v1/chat/completions" -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],
             "max_tokens":12,"temperature":0}')
    slots=$(curl -s -m 5 -H "$AUTH" "http://127.0.0.1:$PORT/v1/config" |
        sed -n 's/.*"isolate_engine":{[^}]*"slots":\([0-9]*\).*/\1/p')
    got=$(head -c 160 "$TMP/k.json")
    [ "$code" = 200 ] && grep -q Paris "$TMP/k.json" && [ "$slots" = 1 ] \
        && pass "argv: a restarted engine process runs the start-time config, not the file's" \
        || fail "argv: after the config changed and a restart: $code, slots '$slots' $got"
    stop_server argv
fi

# The restart budget: an engine process that dies at every marked step.
want giveup && { start_server DAVROS_TEST_FAULT=abort -- || fail "give-up: server did not start"; }
if want giveup && [ -n "$SERVER_PID" ]; then
    spid=$SERVER_PID
    for i in $(seq 1 8); do
        kill -0 "$spid" 2>/dev/null || break
        chat "Hello $i @@davros-crash-engine@@" 8 "$TMP/g$i"
        wait_ready || true
    done
    for _ in $(seq 1 120); do kill -0 "$spid" 2>/dev/null || break; sleep 0.25; done
    if kill -0 "$spid" 2>/dev/null; then
        fail "give-up: still running after 8 engine process deaths"
    else
        wait "$spid"; rc=$?; SERVER_PID=
        [ "$rc" = 70 ] && pass "give-up: the server exits 70 after its restart budget" \
            || fail "give-up: exit code $rc"
    fi
fi

# A drain while a request waits for the next engine process (no engine link
# runs: DAVROS_TEST_RESTART_MS holds the gap open 8 s): the request ends
# with a 503 when the drain starts, not when its 10 s wait runs out. The
# server's exit code is not checked: the job the request had admitted is
# not freed (a sanitizer build reports it).
want draingap && { start_server DAVROS_TEST_FAULT=abort DAVROS_TEST_RESTART_MS=8000 -- ||
    fail "draingap: server did not start"; }
if want draingap && [ -n "$SERVER_PID" ]; then
    chat 'Hello @@davros-crash-engine@@' 8 "$TMP/dg0"
    for _ in $(seq 1 40); do
        [ "$(curl -s -m 1 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/ready")" = 503 ] &&
            break
        sleep 0.05
    done
    chat 'Hello' 8 "$TMP/dg" &
    R=$!
    sleep 1
    t0=$(date +%s%N)
    kill -TERM "$SERVER_PID"
    wait "$R"
    ms=$(( ($(date +%s%N) - t0) / 1000000 ))
    [ "$(cat "$TMP/dg.code")" = 503 ] && [ "$ms" -lt 3000 ] \
        && pass "draingap: a request waiting for the next engine process gets its 503 ${ms} ms\
 after SIGTERM" \
        || fail "draingap: the waiting request: [$(cat "$TMP/dg.code")] ${ms} ms after SIGTERM\
 (limit 3000)"
    for _ in $(seq 1 160); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        fail "draingap: still running 40 s after SIGTERM"
    else
        wait "$SERVER_PID"; SERVER_PID=
        pass "draingap: the server stops"
        drained draingap
    fi
fi

# A stop while the engine process is about to run its engines' app
# (DAVROS_TEST_APP_RUN_MS holds it there 3 s): the engine process says hello
# only once a stop can reach that app, so the server ends in seconds. One
# whose stop had come before would have stayed to the drain's deadline (30 s).
if want earlystop; then
    env DAVROS_TEST_APP_RUN_MS=3000 "$BIN" --model "$MODEL" --port "$PORT" --server --web-ui off \
        --no-update-check --threads 2 --parallel 2 --device "$DEV" --isolate-engine \
        --log-level debug > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 480); do
        grep -q 'engine process started' "$TMP/server.log" && break
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.25
    done
    t0=$(date +%s%N)
    stop_server earlystop
    ms=$(( ($(date +%s%N) - t0) / 1000000 ))
    [ "$ms" -lt 15000 ] && pass "earlystop: the server ended ${ms} ms after SIGTERM" \
        || fail "earlystop: the server ended ${ms} ms after SIGTERM (limit 15000)"
fi

# A drain with a request in flight: it is answered, and stop_server's checks
# hold (the request's proc has left before the loop is destroyed).
want drainlog && { start_server -- || fail "drainlog: server did not start"; }
if want drainlog && [ -n "$SERVER_PID" ]; then
    chat 'Tell a long story.' 48 "$TMP/dl" ',"ignore_eos":true' &
    T=$!
    sleep 0.5
    stop_server drainlog
    wait $T
    code=$(cat "$TMP/dl.code")
    case "$code" in
        200|503) pass "drainlog: the request in flight at SIGTERM is answered ($code)";;
        *) fail "drainlog: the request in flight at SIGTERM got '$code'";;
    esac
fi

# The give-up with a request parked: the sixth engine process is stopped, so
# a request sent then waits for the next one, and its death ends the restart
# budget. Nothing tells that request (the root supervisor's give-up runs no
# application code first), so its proc is still parked when the loop is
# destroyed, and libxtc's debug line says so. That line here is what shows
# stop_server's check can see it. NB: once the server answers such a request
# before it stops, this leg must expect no line, and the proof that the check
# sees one has to come from somewhere else.
if want parked && [ -n "$WIN" ]; then
    echo "  (parked: skipped: Windows has no SIGSTOP to stop the engine process with)"
elif want parked; then
    start_server -- || fail "parked: server did not start"
fi
if want parked && [ -z "$WIN" ] && [ -n "$SERVER_PID" ]; then
    spid=$SERVER_PID
    deaths=0
    for _ in 1 2 3 4 5; do
        kid=$(engine_kid)
        [ -n "$kid" ] || break
        kill -KILL "$kid"; deaths=$((deaths + 1))
        sleep 0.3
        wait_ready || break
    done
    kid=$(engine_kid)
    if [ "$deaths" = 5 ] && [ -n "$kid" ]; then
        kill -STOP "$kid"
        chat 'Say hi' 8 "$TMP/pk" &
        T=$!
        sleep 1
        kill -KILL "$kid"
        wait $T
    fi
    for _ in $(seq 1 160); do kill -0 "$spid" 2>/dev/null || break; sleep 0.25; done
    if kill -0 "$spid" 2>/dev/null; then
        fail "parked: still running 40 s after the sixth death ($deaths deaths before it)"
    else
        wait "$spid"; SERVER_PID=
        line=$(unwound_line)
        [ -n "$line" ] && pass "parked: the give-up with a request parked: libxtc $line" \
            || fail "parked: no 'had not unwound' line after a give-up with a request parked\
 ($deaths deaths before it, request [$(cat "$TMP/pk.code" 2>/dev/null)])"
    fi
fi

# Checkpoints the disk has not taken when the server is told to stop. Every
# write takes DAVROS_TEST_KV_WRITE_MS more here, and DAVROS_TEST_DRAIN_MS
# is the drain's deadline (30 s without it).
kv_server() {  # kv_server <leg> [env assignments...]: a server whose disk store is KVD
    local leg=$1; shift
    KVD=$TMP/$leg-kv; mkdir -p "$KVD"
    PARALLEL_ARGS='' start_server "$@" -- --kv-disk-dir "$KVD" ||
        { fail "$leg: server did not start"; return 1; }
}
kv_chat() {  # kv_chat <name>: one conversation, whose checkpoint then waits for the disk
    chat "Note for $1. Explain where the build logs are kept, who to ask about the test \
machines, when the weekly review takes place, how to request access to the shared drive, and \
why the release checklist is signed before a tag is pushed. Keep it short." 4 "$TMP/kv"
}
kv_stop() {  # kv_stop: waits for the stopped server; MS its time since T0, CUT lines, N, FILES
    for _ in $(seq 1 160); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
    wait "$SERVER_PID"; SERVER_PID=
    MS=$(( $(date +%s%N) / 1000000 - T0 ))
    CUT=$(grep -c 'not written before the stop' "$TMP/server.log")
    N=$(sed -n 's/.*not written before the stop: \([0-9]*\) .*/\1/p' "$TMP/server.log" | head -1)
    FILES=$(find "$KVD" -name '*.dvkv' | wc -l | tr -d ' ')
}
# Two waiting, and the first lands in the drain: a count from before it says 2,
# once a snapshot (every 100 ms) has had the time to carry it.
if want kvcut && kv_server kvcut DAVROS_TEST_KV_WRITE_MS=4000 DAVROS_TEST_DRAIN_MS=6000; then
    kv_chat Ann; kv_chat Bob; sleep 0.5
    T0=$(( $(date +%s%N) / 1000000 )); kill -TERM "$SERVER_PID"; kv_stop
    [ "$CUT" = 1 ] && [ "$N" = 1 ] && [ "$FILES" = 1 ] \
        && pass "kvcut: the server names the one checkpoint the stop cut off ($MS ms)" \
        || fail "kvcut: $CUT lines, N '$N', $FILES files on disk ($MS ms)"
fi
if want kvslow && kv_server kvslow DAVROS_TEST_KV_WRITE_MS=4000 DAVROS_TEST_SILENCE_MS=2000; then
    kv_chat Ann
    T0=$(( $(date +%s%N) / 1000000 )); kill -TERM "$SERVER_PID"; kv_stop
    [ "$CUT" = 0 ] && [ "$FILES" -ge 1 ] && [ "$MS" -gt 2500 ] \
        && pass "kvslow: a slow disk's checkpoint is written in the drain ($MS ms)" \
        || fail "kvslow: $CUT lines, $FILES files on disk ($MS ms)"
    [ "$(grep -c 'the engine process sent nothing' "$TMP/server.log")" = 0 ] \
        && pass "kvslow: a draining engine process is not called silent" \
        || fail "kvslow: the server called a draining engine process silent"
fi
# Ended by the drain's deadline (5 s) and the 2 s its SIGTERM waits, not by the
# watch that ends a stopped engine process at other times (1 s here).
if want kvstop && [ -n "$WIN" ]; then
    echo "  (kvstop: skipped: Windows has no SIGSTOP to stop the engine process with)"
elif want kvstop && kv_server kvstop DAVROS_TEST_KV_WRITE_MS=60000 DAVROS_TEST_DRAIN_MS=5000 \
        DAVROS_TEST_SILENCE_MS=2000 DAVROS_TEST_STUCK_MS=1000; then
    kv_chat Ann
    kid=$(engine_kid)
    T0=$(( $(date +%s%N) / 1000000 )); kill -TERM "$SERVER_PID"; sleep 0.5; kill -STOP "$kid"
    kv_stop
    [ "$(grep -c 'the engine process sent nothing' "$TMP/server.log")" = 1 ] &&
        [ "$MS" -ge 7000 ] && [ "$MS" -lt 12000 ] && ! kill -0 "$kid" 2>/dev/null \
        && pass "kvstop: an engine process stopped in the drain is found and ended ($MS ms)" \
        || fail "kvstop: $(grep -c 'sent nothing' "$TMP/server.log") silence lines after $MS ms"
    kill -KILL "$kid" 2>/dev/null
fi

# An engine process that fails before its hello (here a device the server
# cannot open) fails the start: exit 1 with its error, after one try, as in
# process.
if want startfail; then
    "$BIN" --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check --threads 2 \
        --device vulkan:99 --isolate-engine > "$TMP/sf.log" 2>&1 &
    sfp=$!
    for _ in $(seq 1 120); do kill -0 "$sfp" 2>/dev/null || break; sleep 0.25; done
    kill -0 "$sfp" 2>/dev/null && { kill -KILL "$sfp"; echo "still running" >> "$TMP/sf.log"; }
    wait "$sfp"; rc=$?
    tries=$(grep -c 'engine process started' "$TMP/sf.log")
    [ "$rc" = 1 ] && [ "$tries" = 1 ] && grep -q '^Error: --device vulkan:99' "$TMP/sf.log" \
        && pass "startfail: a device that does not open fails the start (exit 1, one try)" \
        || fail "startfail: exit $rc after $tries engine processes: $(tail -2 "$TMP/sf.log")"
fi

# --spec auto is resolved where the parts are: on --device cpu the engine
# process's requests draft nothing, as in process; --spec ngram drafts. The
# counters are read right after each answer: /metrics counts all the engine
# process did before the scrape (row 1-97: it read the engine process's last
# timed snapshot, up to a second old once the engines went idle, so a read
# after two short requests said 0 drafts in about 1 run in 5).
spec_ask() {  # spec_ask [extra json]
    curl -s -m 60 -o /dev/null "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Count from one to forty in words.\"}],
             \"max_tokens\":48,\"temperature\":0${1:-}}"
}
spec_count() {  # spec_count proposed|accepted
    curl -s -m 10 "http://127.0.0.1:$PORT/metrics" |
        awk -v k="davros_spec_${1}_total" '$1 == k { n += $2 } END { print n + 0 }'
}
# A plain request first (it shares the drafting requests' prefix and leaves
# its KV in the prompt cache), then three drafting requests: each read at
# once must be what the same read says 1.3 s later, past the engine process's
# next timed snapshot. Prints: the proposed count after the plain request,
# the reads that differed, the last proposed and accepted counts, each
# round's two reads.
spec_rounds() {
    local plain now late=0 stale=0 trace=
    spec_ask ',"speculative":false'
    plain=$(spec_count proposed)
    for _ in 1 2 3; do
        spec_ask
        now=$(spec_count proposed); sleep 1.3; late=$(spec_count proposed)
        [ "$now" = "$late" ] || stale=$((stale + 1))
        trace="$trace $now/$late"
    done
    echo "$plain $stale $late $(spec_count accepted)$trace"
}
if want spec && [ "$DEV" = cpu ]; then
    auto=; plain=; stale=; ngram=; acc=; trace=
    start_server -- &&
        { spec_ask; spec_ask; auto=$(spec_count proposed); stop_server spec-auto; } ||
        fail "spec: server did not start"
    start_server -- --spec ngram &&
        { read -r plain stale ngram acc trace <<< "$(spec_rounds)"; stop_server spec-ngram; } ||
        fail "spec: --spec ngram server did not start"
    [ "$auto" = 0 ] && [ "$plain" = 0 ] && [ "${ngram:-0}" -gt 0 ] \
        && pass "spec: --spec auto drafts nothing on the CPU, ngram drafts ($ngram, $acc kept)" \
        || fail "spec: drafts proposed: auto '$auto', plain request '$plain', ngram '$ngram'"
    [ "$stale" = 0 ] \
        && pass "spec: /metrics counts a request's drafts at once (at once/1.3 s later: $trace)" \
        || fail "spec: /metrics read old draft counts (at once/1.3 s later: $trace)"
fi

# Requests larger than the channel's socket buffer and than its 1 MiB
# message cap cross whole: 300 kB, 1 MB and 3 MB prompts, twice each, get
# the answer the server gives in process (400, too long for the context),
# and no engine process dies; then a short request is answered.
want bigframe && { start_server -- || fail "bigframe: server did not start"; }
if want bigframe && [ -n "$SERVER_PID" ]; then
    codes=
    for kb in 300 1000 3000 300 1000 3000; do
        big=$(head -c $((kb * 1000)) /dev/zero | tr '\0' a)
        printf '{"messages":[{"role":"user","content":"%s"}],"max_tokens":1}' "$big" \
            > "$TMP/big.json"
        codes="$codes $(curl -s -m 120 -o /dev/null -w '%{http_code}' -d @"$TMP/big.json" \
            -H 'Content-Type: application/json' "http://127.0.0.1:$PORT/v1/chat/completions")"
    done
    code=$(curl -s -m 60 -o "$TMP/k.json" -w '%{http_code}' -H 'Content-Type: application/json' \
        "http://127.0.0.1:$PORT/v1/chat/completions" \
        -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],
             "max_tokens":12,"temperature":0}')
    r=$(restarts)
    [ "$codes" = " 400 400 400 400 400 400" ] && [ "$r" = 0 ] && [ "$code" = 200 ] &&
        grep -q Paris "$TMP/k.json" \
        && pass "bigframe: 300 kB to 3 MB requests cross whole (400 as in process), no restart" \
        || fail "bigframe: codes$codes, restarts '$r', then $code"
    stop_server bigframe
fi

# A small stack limit (a container's, a systemd LimitSTACK): main() and the
# engine process's main() thread keep no model header on their stacks, and
# the engine process's thread asks for the stack it needs, so a prompt run
# (with a draft model: its load keeps none there either) and the server with
# its engine process work at 1 MiB (the server inherits the limit; its
# engine process's main thread is not bound by it).
if want smallstack && [ -n "$WIN" ]; then
    echo "  (smallstack: skipped: no stack limit to set from Git Bash on Windows)"
fi
if want smallstack && [ -z "$WIN" ]; then
    out=$( (ulimit -s 1024 && "$BIN" --model "$MODEL" --draft-model "$MODEL" \
            --prompt "What is the capital of France?" --max-tokens 16 --temperature 0 \
            --threads 2 --no-update-check 2> "$TMP/ss.err")
           echo "rc=$?")
    [[ "$out" == *Paris*rc=0 ]] \
        && pass "smallstack: a prompt run with a draft model answers with a 1 MiB stack limit" \
        || fail "smallstack: prompt run: ${out: -60} $(tail -1 "$TMP/ss.err")"
    ss_ok=1
    ulimit -S -s 1024 && start_server -- || ss_ok=
    ulimit -S -s "$STACK_SOFT"
    [ -n "$ss_ok" ] || fail "smallstack: server did not start with a 1 MiB stack limit"
fi
if want smallstack && [ -z "$WIN" ] && [ -n "$SERVER_PID" ]; then
    chat 'What is the capital of France?' 16 "$TMP/ss"
    r=$(restarts)
    [ "$(cat "$TMP/ss.code")" = 200 ] && grep -q Paris "$TMP/ss.json" && [ "$r" = 0 ] \
        && pass "smallstack: the server and its engine process answer (Paris), no restart" \
        || fail "smallstack: code '$(cat "$TMP/ss.code")', restarts '$r'"
    stop_server smallstack
fi

# The server reads the model's header only: no weight is read, repacked or
# copied there, so its anonymous memory is a small share of the engine
# process's, which holds the model (each a model's worth on master).
want lite && { start_server -- || fail "lite: server did not start"; }
if want lite && [ -n "$SERVER_PID" ]; then
    kid=$(engine_kid)
    anon() { awk '/^RssAnon/{print $2}' "/proc/$1/status" 2>/dev/null; }
    if [ -z "$LINUX" ]; then
        echo "  (lite: skipped: only Linux's /proc splits anonymous from file memory)"
    else
        sa=$(anon "$SERVER_PID") ka=$(anon "$kid")
        [ -n "$sa" ] && [ -n "$ka" ] && [ $((sa * 4)) -lt "$ka" ] &&
            grep -q 'the header only: the engine process loads the weights' "$TMP/server.log" &&
            ! grep -q '^Loading model weights\|Q8_0: [0-9]* projections repacked' <(
                sed -n '1,/engine process started/p' "$TMP/server.log") \
            && pass "lite: the server holds $sa kB of anonymous memory, the engine process $ka kB" \
            || fail "lite: server anonymous ${sa:-?} kB, engine process ${ka:-?} kB"
    fi
    stop_server lite
fi

# The engine process frees each request it served: 300 chat requests with
# 60 kB prompts (18 MB of request data in all) grow its RSS by well under
# 4 MB after the first ten.
want leak && { start_server -- || fail "leak: server did not start"; }
if want leak && [ -n "$SERVER_PID" ]; then
    kid=$(engine_kid)
    big=$(head -c 60000 /dev/zero | tr '\0' a)
    printf '{"messages":[{"role":"user","content":"%s"}],"max_tokens":1}' "$big" > "$TMP/big.json"
    send_big() {
        for _ in $(seq 1 "$1"); do
            curl -s -m 60 -o /dev/null "http://127.0.0.1:$PORT/v1/chat/completions" \
                -H 'Content-Type: application/json' -d @"$TMP/big.json"
        done
    }
    send_big 10
    rss0=$(kid_rss_kb "$kid")
    send_big 300
    rss1=$(kid_rss_kb "$kid")
    [ -n "$rss0" ] && [ -n "$rss1" ] && [ $((rss1 - rss0)) -lt 4096 ] \
        && pass "leak: the engine process grew $((rss1 - rss0)) kB over 300 large requests" \
        || fail "leak: the engine process grew from ${rss0:-?} to ${rss1:-?} kB over 300 requests"
    stop_server leak
fi

echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
