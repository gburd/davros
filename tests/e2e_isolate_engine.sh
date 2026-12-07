#!/usr/bin/env bash
# tests/e2e_isolate_engine.sh: --isolate-engine survives a real crash and a
# hang of its device process (ROADMAP 2.14, 2026-11-29). The device module
# runs in a child process; DAVROS_TEST_FAULT makes that child's next step
# after a marked request ("@@davros-crash-engine@@") abort() (child-abort),
# fault on a bad store (child-segv), or sleep forever (child-hang, ended by
# --step-timeout). For each:
#   - the marked request gets 503 with Retry-After and type engine_restarted;
#   - a request queued behind it is served (200, Paris);
#   - the server keeps serving new requests, with the right answer;
#   - /v1/config counts the device process's restarts;
#   - /health and /ready answer 200 afterwards;
#   - the log names how the device process died;
#   - (once, with the relay held 0.5 s after the death) the queued request
#     still runs on the next device process;
#   - SIGTERM drains and the process exits 0;
#   - the device process maps its step buffers from a memfd, with no name
#     (Linux; on FreeBSD an SHM_ANON object, made with shm_open2(SHM_ANON)
#     over the restart, under ktrace), and no step buffer is named in
#     /dev/shm under the server's pid while it serves, after SIGTERM and
#     after the give-up below; one an earlier server left is removed at
#     start-up.
#   - a --device list: a cpu entry and entries of two backends are refused;
#     with E2E_DEVICE_LIST and E2E_LIST_SPLIT (two GPUs of one backend and
#     layers per device), the list runs in one device process with a part
#     per device, replies as in one process, and serves after a crash.
# The device process also answers a step wrongly or not at all:
#   - child-drop: it runs the step and never sends the reply. The hang
#     watchdog kills it at --step-timeout, the step fails, the device
#     process is restarted exactly once, and new requests are answered;
#   - child-bad-rows: it claims one output row more than the step has. The
#     step fails at once (the parent never samples stale logits) and the
#     process is restarted once;
#   - child-stuck: a hung step's device process survives the SIGKILL (as
#     one in a driver's uninterruptible sleep does). The server exits 70
#     10 s after the first kill instead of re-arming the watchdog for ever,
#     and the orphaned device process then exits by itself.
# --kv-type reaches the device process: with i8 its parts hold a smaller KV
# cache than the default (F32 on the CPU, F16 on a GPU), and on a GPU the
# same flags in one process give the same part memory, context and greedy
# text.
# Then a device process that dies at every step: after its restart budget
# (5 restarts a minute; the 6th death) the server exits 70 on its own, as
# without the flag.
# Usage: tests/e2e_isolate_engine.sh <model.gguf>
# E2E_DEVICE: the device (default cpu-isolated: the CPU backend in the child
# process, so the script needs no GPU). E2E_SERVER_ARGS: extra server flags.
set -u
MODEL="${1:?usage: e2e_isolate_engine.sh <model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT=$((23000 + $$ % 10000))
TMP=$(mktemp -d)
DEV=${E2E_DEVICE:-cpu-isolated}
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
# Each fault leaves a dead device process; its core (the model's pages)
# is not what this test looks at.
ulimit -c 0

case "$(uname -s)" in
    MINGW*|MSYS*|CYGWIN*) echo "  (skipped: --isolate-engine is POSIX only)"; exit 0;;
esac
if [ "$DEV" != cpu-isolated ]; then
    want=$(case $DEV in cuda*) echo CUDA;; hip*) echo HIP;; *) echo Vulkan;; esac)
    "$BIN" --list-devices > "$TMP/devices.txt" 2>&1
    grep -q "^[0-9]* $want device" "$TMP/devices.txt" ||
        { echo "  (skipped: no $want device)"; exit 0; }
fi

ISO=--isolate-engine   # start_server's mode; empty: the device in this process
FENCE_CHECKED=         # set once the fence-path check ran (one_fault child-abort)
start_server() {  # start_server <fault> [extra flags]
    local fault=$1; shift
    # --isolate-engine implies --placement single, so the device process runs
    # every step (under auto a host whose CPU beats the device, cpu-isolated
    # on an AMX Xeon, served from the in-process CPU). The in-process run of
    # the kv case (ISO empty) passes it itself, to compare like with like.
    local place=
    [ -z "$ISO" ] && place="--placement single"
    # DAVROS_TEST_CFG_KEPT: the CPU backend fails a step whose part's Config
    # changed since part_create (the device process once passed a stack
    # copy that the GPU modules kept a pointer to: wrong text on CUDA).
    # shellcheck disable=SC2086  # E2E_SERVER_ARGS and place are flag lists
    DAVROS_TEST_CFG_KEPT=1 DAVROS_TEST_FAULT=$fault "$BIN" --model "$MODEL" --port "$PORT" \
        --server --web-ui off \
        --metrics --no-update-check --threads 2 --queue-size 4 --device "$DEV" $ISO \
        $place ${E2E_SERVER_ARGS:-} "$@" > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 480); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || return 1
        sleep 0.25
    done
    # A slow start would hold the port for the next server.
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

stop_server() {  # stop_server <what>: SIGTERM, expect exit 0
    kill -TERM "$SERVER_PID"
    for _ in $(seq 1 160); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        fail "$1: still running 40 s after SIGTERM"; return
    fi
    wait "$SERVER_PID"; local rc=$?; SERVER_PID=
    [ "$rc" = 0 ] && pass "$1: SIGTERM drains, exit 0" || fail "$1: SIGTERM exit code $rc"
}

restarts() {
    curl -s "http://127.0.0.1:$PORT/v1/config" |
        sed -n 's/.*"isolate_engine":{"on":true,"restarts":\([0-9]*\).*/\1/p'
}

# The shared step buffers of server pid $1 still named in /dev/shm (Linux
# lists POSIX shared memory there; elsewhere the check is skipped).
shm_left() {
    [ -d /dev/shm ] && find /dev/shm -maxdepth 1 -name "davros-iso-$1-*" | wc -l || echo 0
}

one_fault() {  # one_fault <fault> <log pattern> [extra flags]
    local f=$1 pat=$2; shift 2
    start_server "$f" "$@" ||
        { fail "$f: server did not start"; tail -20 "$TMP/server.log"; return; }
    grep -q 'runs in process' "$TMP/server.log" \
        && pass "$f: the device module runs in a child process" \
        || fail "$f: no device process line"
    curl -s "http://127.0.0.1:$PORT/v1/config" | grep -q '"placement":{"mode":"single"' \
        && pass "$f: --isolate-engine runs placement single" \
        || fail "$f: /v1/config placement is not single under --isolate-engine"
    local spid=$SERVER_PID
    # The step buffers have no name at any time: a memfd (Linux), passed
    # to the device process with the part's create request.
    local kid; kid=$(pgrep -P "$spid" | head -1)
    local kt=
    if [ -r "/proc/${kid:-0}/maps" ]; then
        local maps=/proc/$kid/maps
        grep -q '/memfd:davros-iso' "$maps" && ! grep -q '/dev/shm/davros-iso' "$maps" \
            && pass "$f: the device process maps unnamed step buffers (memfd)" \
            || fail "$f: step buffers in the device process: $(grep davros-iso "$maps" | head -2)"
    elif command -v procstat > /dev/null; then
        # FreeBSD: an object with no name maps as posixshm@ or posixshm@anon.
        # That holds for SHM_ANON and for a named object already unlinked, so
        # the server's calls over the restart below (it makes the step
        # buffers again) tell which: shm_open2(SHM_ANON, ...), no shm_unlink.
        local vm; vm=$(procstat -v "$kid" 2>&1)
        echo "$vm" | grep -q 'posixshm@' && ! echo "$vm" | grep -q 'posixshm@/' \
            && pass "$f: the device process maps unnamed step buffers" \
            || fail "$f: step buffers in the device process: $(echo "$vm" | grep posixshm)"
        ktrace -t c -p "$spid" -f "$TMP/ktrace.out" && kt=$TMP/ktrace.out
    fi
    chat 'Tell a long story. @@davros-crash-engine@@' 64 "$TMP/a" ',"ignore_eos":true' &
    local A=$!
    sleep 0.3
    chat 'What is the capital of France?' 16 "$TMP/b" &
    local B=$!
    wait $A $B
    if [ "$(cat "$TMP/a.code")" = 503 ] && grep -qi '^Retry-After:' "$TMP/a.hdr" &&
       grep -q '"type":"engine_restarted","retryable":true' "$TMP/a.json"; then
        pass "$f: the request whose step crashed got a retryable 503"
    else
        fail "$f: crashed request: code '$(cat "$TMP/a.code")' $(head -c 200 "$TMP/a.json")"
    fi
    [ "$(cat "$TMP/b.code")" = 200 ] && grep -q Paris "$TMP/b.json" \
        && pass "$f: the queued request was served after the restart" \
        || fail "$f: queued request: code '$(cat "$TMP/b.code")' $(head -c 200 "$TMP/b.json")"
    # The device process's steps end on their fence (2-19: the engine waits
    # for it on its waiter proc, the device thread free meanwhile), where
    # the platform's libxtc has fence waits; the start line says which.
    local fw; fw=$(curl -s "http://127.0.0.1:$PORT/metrics" |
        awk '$1 == "davros_gpu_fence_waits_total" { print $2 }')
    if [ "$f" = child-abort ] && [ -z "$FENCE_CHECKED" ]; then
        FENCE_CHECKED=1
        if grep -q 'no fence waits: the device thread waits for each step' "$TMP/server.log"; then
            echo "  (skipped: the fence check: this libxtc has no fence waits)"
        else
            [ "${fw:-0}" -gt 0 ] \
                && pass "$f: the device process's steps end on their fence ($fw fence waits)" \
                || fail "$f: davros_gpu_fence_waits_total ${fw:-none}: steps finished inside begin"
        fi
    fi
    if [ -n "$kt" ]; then
        ktrace -c -p "$spid"
        local calls; calls=$(kdump -f "$kt" | grep -E 'CALL +shm_(open2|unlink)')
        echo "$calls" | grep -q 'shm_open2(SHM_ANON' && ! echo "$calls" | grep -q shm_unlink \
            && pass "$f: the restart made its step buffers with SHM_ANON" \
            || fail "$f: step buffers made by: $(echo "$calls" | head -3)"
    fi
    chat 'What is the capital of France?' 16 "$TMP/c"
    [ "$(cat "$TMP/c.code")" = 200 ] && grep -q Paris "$TMP/c.json" \
        && pass "$f: a new request is answered (Paris)" \
        || fail "$f: new request: $(cat "$TMP/c.code")"
    local r; r=$(restarts)
    [ "$r" = 1 ] && pass "$f: /v1/config counts one device process restart" \
        || fail "$f: restarts '$r'"
    local h rd
    h=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")
    rd=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/ready")
    [ "$h" = 200 ] && [ "$rd" = 200 ] && pass "$f: /health and /ready are 200" \
        || fail "$f: health $h ready $rd"
    grep -q "$pat" "$TMP/server.log" && pass "$f: the log says how the device process ended" \
        || { fail "$f: no '$pat' in the log"; grep isolate "$TMP/server.log" | head -5; }
    local n; n=$(shm_left "$spid")
    [ "$n" = 0 ] && pass "$f: no step buffer named in /dev/shm while serving, after the restart" \
        || fail "$f: $n step buffers named in /dev/shm while serving"
    stop_server "$f"
    n=$(shm_left "$spid")
    [ "$n" = 0 ] && pass "$f: no step buffer left in /dev/shm after SIGTERM" \
        || fail "$f: $n step buffers left in /dev/shm after SIGTERM"
}

# A step buffer a dead server left (pid of a finished process) is removed
# when the next server starts its device process.
if [ -d /dev/shm ]; then
    sleep 0 & dead=$!; wait $dead
    : > "/dev/shm/davros-iso-$dead-7"
fi

one_fault child-abort 'device process died of signal 6'
if [ -n "${dead:-}" ]; then
    [ ! -e "/dev/shm/davros-iso-$dead-7" ] &&
        grep -q 'removed [0-9]* shared step buffer' "$TMP/server.log" \
        && pass "start-up removes a step buffer a dead server left in /dev/shm" \
        || { fail "start-up left /dev/shm/davros-iso-$dead-7"
             rm -f "/dev/shm/davros-iso-$dead-7"; }
fi
# The relay held at davros.isolate.child_down: the restarted engine's step
# for the queued request reaches the proxy while the dead child's relay
# still runs. The step must wait for the next child without holding what
# that relay needs to exit (a deadlock: the queued request never came back).
export DAVROS_TEST_ISOLATE_DOWN_HOLD_MS=500
one_fault child-abort 'device process died of signal 6'
unset DAVROS_TEST_ISOLATE_DOWN_HOLD_MS
# A restart longer than --step-timeout, then a slow first step, as on a
# slow GPU (row 2-31). The request queued behind a crash waits for the next
# device process, and its step counts from when that process is up, not
# from its submit. Note that while no process runs the watchdog only
# rechecks a timeout T later (submit + T, + 2T): timed from the submit, the
# step is killed at the check that falls inside its first step on the new
# process, and the request gets a 503 after a second restart.
#
# The times come from the device itself: a plain crash and restart first,
# whose log gives the cold first step C ("its first step took C ms": a
# GPU's is hundreds of ms or more, the CPU's a few) and the restart time L
# (the death to "device process 1 is up"). The watchdog's checks run from
# the death D (the queued request's job starts there, or within 0.3 s), at
# D + kT. With T = 3 s + 4C, and at least 1.5 s + 1.5 L, the restarted
# process comes up at D + 1.5 T (DAVROS_TEST_ISOLATE_START_MS, a target time
# from its relay's start, which follows D by the 0.1 s restart delay; the
# real start, L, fits well inside it), and its first step runs 0.75 T
# (FIRST_STEP_MS of sleep, then C). The check at D + 2T then falls 0.25 T
# before the step ends, and the deadline T after the process came up falls
# 0.25 T after it: 0.25 T is at least 0.75 s + C.
restart_window() {
    start_server child-abort || { fail "restart window: server did not start"; return; }
    chat 'Tell a long story. @@davros-crash-engine@@' 64 "$TMP/rw-a" ',"ignore_eos":true'
    chat 'What is the capital of France?' 16 "$TMP/rw-c"
    stop_server "restart window (calibration)"
    local cold load
    cold=$(sed -n 's/.*device process 1: its first step took \([0-9]*\) ms.*/\1/p' \
        "$TMP/server.log" | head -1)
    load=$(awk '/died of signal 6/ { d = $1 } /device process 1 is up/ { u = $1 }
        END { gsub(/\[|\]/, "", d); gsub(/\[|\]/, "", u)
              if (d && u) printf "%d", (u - d) * 1000 }' "$TMP/server.log")
    if [ -z "$cold" ] || [ -z "$load" ]; then
        fail "restart window: no first-step time or restart in the log ('$cold' ms, '$load' ms)"
        return
    fi
    local t=$(( 3000 + 4 * cold )) tl=$(( 1500 + 3 * load / 2 ))
    [ "$tl" -gt "$t" ] && t=$tl
    t=$(( (t + 999) / 1000 ))
    local start=$(( 1500 * t - 100 )) first=$(( 750 * t - cold ))
    echo "  (restart window: cold first step ${cold} ms, restart ${load} ms:" \
        "--step-timeout $t, START_MS $start, FIRST_STEP_MS $first)"
    DAVROS_TEST_ISOLATE_START_MS=$start DAVROS_TEST_ISOLATE_FIRST_STEP_MS=$first \
        start_server child-abort --step-timeout "$t" ||
        { fail "restart window: server did not start"; return; }
    chat 'Tell a long story. @@davros-crash-engine@@' 64 "$TMP/rw-a" ',"ignore_eos":true' &
    local A=$!
    sleep 0.3
    chat 'What is the capital of France?' 16 "$TMP/rw-b"
    wait $A
    local r; r=$(restarts)
    [ "$(cat "$TMP/rw-b.code")" = 200 ] && grep -q Paris "$TMP/rw-b.json" && [ "$r" = 1 ] \
        && pass "restart window: the request queued over a slow restart is served, one restart" \
        || fail "restart window: queued request $(cat "$TMP/rw-b.code"), restarts '$r'"
    stop_server "restart window"
}
restart_window
one_fault child-segv 'device process died of signal 11'
one_fault child-hang 'killing the device process' --step-timeout 3

wrong_reply() {  # wrong_reply <fault> <log pattern> <max seconds>: one bad step, one restart
    local f=$1 pat=$2 max=$3
    start_server "$f" --step-timeout 3 ||
        { fail "$f: server did not start"; tail -20 "$TMP/server.log"; return; }
    local t0 t1
    t0=$(date +%s)
    chat 'Tell a long story. @@davros-crash-engine@@' 64 "$TMP/w" ',"ignore_eos":true'
    t1=$(date +%s)
    if [ "$(cat "$TMP/w.code")" = 503 ] &&
       grep -q '"type":"engine_restarted","retryable":true' "$TMP/w.json" &&
       [ $((t1 - t0)) -le "$max" ]; then
        pass "$f: the step fails with a retryable 503 in $((t1 - t0)) s"
    else
        local got; got=$(head -c 200 "$TMP/w.json")
        fail "$f: code '$(cat "$TMP/w.code")' after $((t1 - t0)) s (max $max) $got"
    fi
    chat 'What is the capital of France?' 16 "$TMP/w2"
    [ "$(cat "$TMP/w2.code")" = 200 ] && grep -q Paris "$TMP/w2.json" \
        && pass "$f: a new request is answered (Paris)" \
        || fail "$f: new request: $(cat "$TMP/w2.code")"
    # 120 steps in a row, each one reply: a reply lost anywhere (not only
    # the first) fails this request and adds a restart.
    chat 'Tell a long story.' 120 "$TMP/w3" ',"ignore_eos":true'
    [ "$(cat "$TMP/w3.code")" = 200 ] && grep -q '"completion_tokens":120' "$TMP/w3.json" \
        && pass "$f: then 120 steps in a row are answered" \
        || fail "$f: long request: code '$(cat "$TMP/w3.code")' $(head -c 200 "$TMP/w3.json")"
    local r; r=$(restarts)
    [ "$r" = 1 ] && pass "$f: exactly one device process restart" || fail "$f: restarts '$r'"
    grep -q "$pat" "$TMP/server.log" && pass "$f: the log names it" \
        || { fail "$f: no '$pat' in the log"; grep isolate "$TMP/server.log" | head -5; }
    stop_server "$f"
}
wrong_reply child-drop 'killing the device process' 12
wrong_reply child-bad-rows 'output rows for a step that wants' 5

# A hung step whose device process outlives SIGKILL: the server exits 70
# once a watchdog check finds the same process 10 s after the first kill,
# instead of serving nothing with /ready at 200.
start_server child-stuck --step-timeout 2 || fail "child-stuck: server did not start"
kid=$(sed -n 's/.*device runs in process \([0-9]*\).*/\1/p' "$TMP/server.log" | head -1)
chat 'Say hi. @@davros-crash-engine@@' 8 "$TMP/s" > /dev/null 2>&1 &
S=$!
for _ in $(seq 1 160); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
wait "$S"
if kill -0 "$SERVER_PID" 2>/dev/null; then
    fail "child-stuck: the server is still running 40 s after the hung step"
    kill -9 "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
else
    wait "$SERVER_PID"; rc=$?; SERVER_PID=
    [ "$rc" = 70 ] \
        && pass "child-stuck: the server exits 70 when SIGKILL does not end the device process" \
        || fail "child-stuck: exit code $rc"
    grep -q 'did not end after SIGKILL' "$TMP/server.log" && pass "child-stuck: the log says why" \
        || fail "child-stuck: no reason in the log"
    # The step's own wait is bounded too (--step-timeout + 5 s), so the
    # device thread does not wait for ever on a reply that never comes.
    grep -q 'no reply to a step within --step-timeout' "$TMP/server.log" \
        && pass "child-stuck: the step's wait for its reply ended at its bound" \
        || fail "child-stuck: the step's wait did not end at --step-timeout + 5 s"
fi
# Its device process is parked in the marked step (it was never sent the
# kill); libxtc ends it once its parent is gone (the channel's close kills
# the parked root, and a watch thread _exits it 2 s after the parent).
for _ in $(seq 1 20); do kill -0 "${kid:-0}" 2>/dev/null || break; sleep 0.25; done
if [ -n "$kid" ] && ! kill -0 "$kid" 2>/dev/null; then
    pass "child-stuck: the orphaned device process exits by itself"
else
    fail "child-stuck: device process '${kid}' still running 5 s after the server exited"
    [ -n "$kid" ] && kill -9 "$kid" 2>/dev/null
fi

# --kv-type in the device process (DvHost.kv_type). kv_run <name> [flags]:
# starts a server, records the part's memory from the start-up line, the
# context, kv_type and the device part's from /v1/config, and a greedy
# reply, then stops it.
kv_run() {
    local name=$1; shift
    start_server none "$@" ||
        { fail "kv $name: server did not start"; tail -20 "$TMP/server.log"; return; }
    sed -n 's/^\[GPU\] .*on the device (\([0-9.]*\) GB).*/\1/p' "$TMP/server.log" |
        head -1 > "$TMP/kv-$name.gb"
    curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c '
import json, sys
c = json.load(sys.stdin)
print(c["model"]["context_length"], c["runtime"]["kv_type"], c["features"]["device"]["kv_type"])' \
        > "$TMP/kv-$name.cfg"
    chat 'What is the capital of France?' 16 "$TMP/kv-$name"
    python3 -c 'import json, sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])' \
        < "$TMP/kv-$name.json" > "$TMP/kv-$name.txt" 2>/dev/null
    stop_server "kv $name"
}
kv_run default
kv_run i8 --kv-type i8
# The request seq crosses its 32-bit wrap (DAVROS_TEST_ISOLATE_SEQ_FROM puts
# it just below): seq 0 means no step in flight, so a step that drew it
# would hang until --step-timeout (5 s here) restarted the device process.
DAVROS_TEST_ISOLATE_SEQ_FROM=0xfffffff0 start_server none --step-timeout 5 ||
    fail "seq wrap: server did not start"
chat 'What is the capital of France?' 32 "$TMP/wrap"
r=$(restarts)
[ "$(cat "$TMP/wrap.code")" = 200 ] && grep -q Paris "$TMP/wrap.json" && [ "$r" = 0 ] \
    && pass "seq wrap: a request across the request seq's wrap is served, no restart" \
    || fail "seq wrap: code $(cat "$TMP/wrap.code"), restarts '$r'"
stop_server "seq wrap"
d=$(cat "$TMP/kv-default.gb"); q=$(cat "$TMP/kv-i8.gb")
if [ -n "$d" ] && [ -n "$q" ] && awk -v d="$d" -v q="$q" 'BEGIN { exit !(q < d) }'; then
    pass "kv: --kv-type i8 shrinks the device process's part ($d -> $q GB)"
else
    fail "kv: the device process's part with --kv-type i8 is '$q' GB, default '$d' GB"
fi
grep -q ' i8 i8$' "$TMP/kv-i8.cfg" && pass "kv: /v1/config says kv_type i8, the device's too" \
    || fail "kv: /v1/config: $(cat "$TMP/kv-i8.cfg")"
if [ "$DEV" != cpu-isolated ]; then
    ISO=
    kv_run inproc --kv-type i8
    ISO=--isolate-engine
    for k in gb cfg txt; do
        if [ -s "$TMP/kv-i8.$k" ] && cmp -s "$TMP/kv-i8.$k" "$TMP/kv-inproc.$k"; then
            pass "kv: --kv-type i8 isolated = in one process ($k: $(head -c 80 "$TMP/kv-i8.$k"))"
        else
            fail "kv: $k isolated '$(cat "$TMP/kv-i8.$k")', in one process" \
                "'$(cat "$TMP/kv-inproc.$k")'"
        fi
    done
    # The device process counts a part's bytes as its module does in one
    # process (part_fixed_bytes across the boundary, row 5-135): with 550 MB
    # of RAM free (DAVROS_TEST_FREE_RAM), a host-memory device's context
    # comes out the same either way. Sized by the file's share instead, the
    # isolated part of SmolLM2-135M F16 on a 512-row step (0.27 GB of file,
    # 0.41 GB counted) gets 4096 positions where the count gives 2048. A
    # device with its own memory ignores the pin.
    export DAVROS_TEST_FREE_RAM=550000000
    kv_run fit-iso
    ISO=
    kv_run fit-inproc
    ISO=--isolate-engine
    unset DAVROS_TEST_FREE_RAM
    a=$(cut -d' ' -f1 "$TMP/kv-fit-iso.cfg"); b=$(cut -d' ' -f1 "$TMP/kv-fit-inproc.cfg")
    if [ -n "$a" ] && [ "$a" = "$b" ]; then
        pass "fit: 550 MB free, the isolated part's context = in one process ($a)"
    else
        fail "fit: 550 MB free, context isolated '$a', in one process '$b'"
    fi
    # The same with --gpu-attention gqa (row 5-154): the part takes GQA's
    # split-K partials at create and its count holds them, across the
    # boundary as in one process, so the context and the part's bytes match;
    # the partials leave less room for KV, so the context is at most the
    # head part's (SmolLM2-135M at 512 rows: 512 positions against 2048).
    export DAVROS_TEST_FREE_RAM=550000000
    kv_run gqa-iso --gpu-attention gqa
    ISO=
    kv_run gqa-inproc --gpu-attention gqa
    ISO=--isolate-engine
    unset DAVROS_TEST_FREE_RAM
    a=$(cut -d' ' -f1 "$TMP/kv-gqa-iso.cfg"); b=$(cut -d' ' -f1 "$TMP/kv-gqa-inproc.cfg")
    ga=$(cat "$TMP/kv-gqa-iso.gb"); gb=$(cat "$TMP/kv-gqa-inproc.gb")
    c0=$(cut -d' ' -f1 "$TMP/kv-fit-iso.cfg")
    if [ -n "$a" ] && [ "$a" = "$b" ] && [ -n "$ga" ] && [ "$ga" = "$gb" ] && [ -n "$c0" ] &&
       [ "$a" -le "$c0" ] && ! grep -q 'gpu-attention gqa' "$TMP/server.log"; then
        pass "fit, --gpu-attention gqa: isolated = in one process (context $a, $ga GB; head $c0)"
    else
        fail "fit, --gpu-attention gqa: context '$a' / '$b' (head '$c0'), part '$ga' / '$gb' GB"
    fi
fi

# A --device list under isolation: every entry's device opens in the one
# device process. A cpu entry, or entries of two backends, are refused (the
# process runs one module). With E2E_DEVICE_LIST (two GPUs of one backend,
# e.g. vulkan:0,vulkan:1), the list serves with an even split, its greedy
# replies equal the same list's in one process, /v1/config lists a part per
# device, and a crash restart brings both back.
list_refused() {  # list_refused <device list> <what>
    timeout 120 "$BIN" --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
        --device "$1" --isolate-engine > "$TMP/list.log" 2>&1 < /dev/null
    local rc=$?
    [ "$rc" != 0 ] && grep -q 'with --isolate-engine: every entry a GPU of one backend' \
        "$TMP/list.log" && pass "list: $2 refused under --isolate-engine" \
        || fail "list: $2: exit $rc, $(grep -m1 Error "$TMP/list.log")"
}
list_refused "cpu,vulkan:0" "a cpu entry"
list_refused "vulkan:0,cuda:0" "two backends"
if [ -n "${E2E_DEVICE_LIST:-}" ]; then
    list_run() {  # list_run <name> [flags]: two greedy replies and the parts
        local name=$1; shift
        DEV=$E2E_DEVICE_LIST start_server none --gpu-layers "$LIST_SPLIT" "$@" ||
            { fail "list $name: server did not start"; tail -5 "$TMP/server.log"; return; }
        : > "$TMP/list-$name.txt"
        for q in 'What is the capital of France?' 'Name three colours.'; do
            chat "$q" 32 "$TMP/lq"
            head -c 400 "$TMP/lq.json" | grep -o '"content":"[^"]*"' >> "$TMP/list-$name.txt"
        done
        curl -s "http://127.0.0.1:$PORT/v1/config" |
            grep -o '"layers":[0-9]*,"first_layer":[0-9]*' > "$TMP/list-$name.parts"
    }
    LIST_SPLIT=${E2E_LIST_SPLIT:-}
    if [ -n "$LIST_SPLIT" ]; then
        ISO=
        list_run inproc
        stop_server "list inproc"
        ISO=--isolate-engine
        list_run iso
        grep -q 'runs in process' "$TMP/server.log" && [ "$(wc -l < "$TMP/list-iso.parts")" = 2 ] \
            && pass "list: $E2E_DEVICE_LIST in one device process, a part per device" \
            || fail "list: parts $(tr '\n' ' ' < "$TMP/list-iso.parts")"
        [ -s "$TMP/list-iso.txt" ] && cmp -s "$TMP/list-iso.txt" "$TMP/list-inproc.txt" \
            && pass "list: isolated replies = in one process (2 x 32 tokens)" \
            || fail "list: isolated '$(head -c 80 "$TMP/list-iso.txt")' in-process" \
                "'$(head -c 80 "$TMP/list-inproc.txt")'"
        stop_server "list iso"
        DEV=$E2E_DEVICE_LIST start_server child-abort --gpu-layers "$LIST_SPLIT" ||
            fail "list crash: server did not start"
        chat 'Say hi. @@davros-crash-engine@@' 8 "$TMP/lc" > /dev/null 2>&1
        chat 'What is the capital of France?' 16 "$TMP/ld"
        [ "$(cat "$TMP/ld.code")" = 200 ] && grep -q Paris "$TMP/ld.json" && [ "$(restarts)" = 1 ] \
            && pass "list: after a device process crash both devices serve again (Paris)" \
            || fail "list crash: code $(cat "$TMP/ld.code"), restarts $(restarts)"
        stop_server "list crash"
    else
        fail "list: E2E_DEVICE_LIST needs E2E_LIST_SPLIT (layers per device, e.g. 15,15)"
    fi
fi

# A device process that crashes at every step: each restart re-arms the
# fault by a new marked request until the budget (5 a minute) is spent,
# then the server exits 70 on its own.
start_server child-abort || fail "give-up: server did not start"
for i in 1 2 3 4 5 6; do
    chat 'Say hi. @@davros-crash-engine@@' 8 "$TMP/g$i" > /dev/null 2>&1
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 0.5
done
for _ in $(seq 1 120); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
if kill -0 "$SERVER_PID" 2>/dev/null; then
    fail "give-up: the server is still running after 6 device process crashes"
else
    gpid=$SERVER_PID
    wait "$SERVER_PID"; rc=$?; SERVER_PID=
    [ "$rc" = 70 ] \
        && pass "give-up: the server exits 70 once the device process's budget is spent" \
        || fail "give-up: exit code $rc"
    grep -q 'no device is left' "$TMP/server.log" && pass "give-up: the log says why" \
        || fail "give-up: no reason in the log"
    deaths=$(grep -c 'device process died of signal 6' "$TMP/server.log")
    [ "$deaths" = 6 ] && pass "give-up: five restarts, exit at the 6th death" \
        || fail "give-up: exit after $deaths device process deaths, not 6"
    n=$(shm_left "$gpid")
    [ "$n" = 0 ] && pass "give-up: no step buffer left in /dev/shm after exit 70" \
        || fail "give-up: $n step buffers left in /dev/shm after exit 70"
fi
if grep -q 'ERROR: AddressSanitizer\|ERROR: LeakSanitizer\|runtime error:' "$TMP/server.log"; then
    fail "sanitizer report in the server log"
fi

echo
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
