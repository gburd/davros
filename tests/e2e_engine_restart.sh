#!/usr/bin/env bash
# tests/e2e_engine_restart.sh — the server survives a crash of its scheduler
# (libxtc migration P3, 2026-11-10). With DAVROS_TEST_FAULT=engine, a chat
# request containing "@@davros-crash-engine@@" makes the engine proc fault
# (SIGSEGV) at its next device completion. Checks:
#   - that request gets an answer: 503 with Retry-After (it was running), or
#     200 if it finished before the fault fired; never a dropped connection;
#   - a request queued behind it is still served (200);
#   - the server keeps serving new requests, the right answer included;
#   - its error body says type "engine_restarted", retryable true;
#   - a streamed request that is running when the engine faults ends with an
#     SSE error event of that type;
#   - /health and /ready answer 200 afterwards;
#   - /metrics davros_engine_restarts_total is 2;
#   - SIGTERM still drains and the process exits 0;
#   - a second server whose engine crashes more than 5 times in a minute
#     exits 1 on its own (the supervisor gave up);
#   - a third server whose update checker crashes on every start
#     (DAVROS_TEST_FAULT=update): the log names the crashes and the give-up,
#     /metrics shows davros_services_up 0 and 11 crashes, GET /v1/update
#     answers 503 at once, and generation goes on.
# Usage: tests/e2e_engine_restart.sh <model.gguf>
# E2E_SERVER_ARGS: extra server flags ("--device vulkan"); with
# E2E_TEST_FAULT=fence the fault fires while a GPU step is in flight, after
# its fence went to the fence-waiter proc (default: engine). That needs a
# GPU whose steps are still running when their fence is exported (NVIDIA,
# Intel, AMD); on llvmpipe every step is done by then (the fence comes back
# as -1), the point is never reached, and the script says so and exits 0.
# The "queued request" check needs one generation slot (B must wait behind
# A): do not pass --parallel N > 1 in E2E_SERVER_ARGS.
# E2E_MODE=pipeline (a GPU host; implies E2E_TEST_FAULT=fence): the layer
# pipeline instead (--parallel 4 --placement layers, E2E_SERVER_ARGS
# default "--device vulkan --gpu-layers 12"). Three rounds: two long
# requests run in the two groups, the engine faults with a GPU stage in
# flight, then three requests one at a time and a pair must be answered
# (2026-11-16: a restart left the GPU part held by the group whose stage
# was in flight; when that was group 1, every later request hung). A
# fault on group 0's stage does not show the bug, hence three rounds;
# test_engine's reset case covers group 1 every time. E2E_DEVICE=cuda
# runs it on davros-cuda.so, E2E_DEVICE=hip on davros-hip.so. Skips
# without a device of that kind.
set -u
MODEL="${1:?usage: e2e_engine_restart.sh <model.gguf>}"
BIN="./davros"
PORT=$((22000 + $$ % 10000))
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
WATCHDOG=
# KEEP_LOG=<path>: copy the server log there on exit (debugging).
cleanup() { [ -n "${KEEP_LOG:-}" ] && cp "$TMP/server.log" "$KEEP_LOG"; [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null; [ -n "$WATCHDOG" ] && kill "$WATCHDOG" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT

PIPE_ARGS=
if [ "${E2E_MODE:-}" = pipeline ]; then
    KIND=${E2E_DEVICE:-vulkan}
    want=$(case $KIND in cuda) echo CUDA;; hip) echo HIP;; *) echo Vulkan;; esac)
    # --list-devices exits 0 when any GPU module has a device: look for this kind.
    "$BIN" --list-devices > "$TMP/devices.txt" 2>&1
    if ! grep -q "^[0-9]* $want device" "$TMP/devices.txt"; then
        echo "  (skipped: $(grep -m1 "^No $want" "$TMP/devices.txt" || echo "no $want device"))"
        exit 0
    fi
    E2E_TEST_FAULT=fence
    E2E_SERVER_ARGS=${E2E_SERVER_ARGS:---device $KIND --gpu-layers 12}
    PIPE_ARGS="--parallel 4 --placement layers --ctx-size 512"
fi

# The fault guard is off by default under the sanitizers; force it on here.
# shellcheck disable=SC2086  # E2E_SERVER_ARGS and PIPE_ARGS are flag lists
DAVROS_TEST_FAULT=${E2E_TEST_FAULT:-engine} DAVROS_FAULT_GUARD=1 \
    $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --metrics --no-update-check \
    --queue-size 4 ${E2E_SERVER_ARGS:-} $PIPE_ARGS > "$TMP/server.log" 2>&1 &
SERVER_PID=$!
# A hung server dies after 15 minutes. Not through timeout(1): uutils'
# timeout (floki) exits 143 when the server gets SIGTERM, though the server
# itself exits 0, which the SIGTERM check below reads.
(for _ in $(seq 1 900); do sleep 1; kill -0 "$SERVER_PID" 2>/dev/null || exit 0; done; kill -9 "$SERVER_PID") &
WATCHDOG=$!
for _ in $(seq 1 240); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
    sleep 0.5
done
grep -q 'test fault armed' "$TMP/server.log" || { fail "server did not arm the test fault"; cat "$TMP/server.log"; exit 1; }
if [ "${E2E_TEST_FAULT:-engine}" = fence ]; then
    # The fence point exists only where a step's fence is exported while the
    # step still runs: one short GPU request, then davros_gpu_fence_waits_total.
    curl -s -o /dev/null -X POST "http://127.0.0.1:$PORT/v1/completions" -H "Content-Type: application/json" \
        -d '{"prompt":"Hello","max_tokens":4,"temperature":0}'
    fw=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_gpu_fence_waits_total/{print $2}')
    if [ "${fw:-0}" = 0 ]; then
        echo "  (skipped: this device finishes each step before its fence is exported; no fence waits)"
        exit 0
    fi
fi

chat() {  # chat <content> <max_tokens> <out-prefix> [extra json]
    curl -s -m 120 -D "$3.hdr" -o "$3.json" -w '%{http_code}' -X POST \
        "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
        -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"max_tokens\":$2,\"temperature\":0${4:-}}" \
        > "$3.code"
}

# The pipeline mode: two groups busy, a fault with a GPU stage in flight,
# then requests one at a time (group 0 alone) and two at once (both).
served() {  # served <out-prefix> <what>: the request got a 200 naming Paris
    if [ "$(cat "$1.code")" = 200 ] && grep -q Paris "$1.json"; then pass "$2"
    else fail "$2: code '$(cat "$1.code")'"; fi
}
if [ "${E2E_MODE:-}" = pipeline ]; then
    for round in 1 2 3; do
        chat 'Tell a long story about the sea.' 200 "$TMP/a$round" ',"ignore_eos":true' & A=$!
        chat 'Tell a long story about a mountain.' 200 "$TMP/b$round" ',"ignore_eos":true' & B=$!
        sleep 1.5
        chat 'Say hi. @@davros-crash-engine@@' 64 "$TMP/c$round" & C=$!
        wait $A $B $C
        restarts=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_engine_restarts_total/{print $2}')
        if [ "$restarts" = "$round" ]; then pass "round $round: the engine restarted with the pipeline busy"
        else fail "round $round: restarts metric '$restarts'"; fi
        for i in 1 2 3; do
            curl -s -m 30 -o "$TMP/s$i.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
                -H "Content-Type: application/json" \
                -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":16,"temperature":0}' \
                > "$TMP/s$i.code"
            served "$TMP/s$i" "round $round: request $i alone after the restart"
        done
        chat 'What is the capital of France?' 16 "$TMP/p1" & P1=$!
        chat 'What is the capital of France?' 16 "$TMP/p2" & P2=$!
        wait $P1 $P2
        served "$TMP/p1" "round $round: two at once after the restart (first)"
        served "$TMP/p2" "round $round: two at once after the restart (second)"
    done
    kill -TERM "$SERVER_PID"
    for _ in $(seq 1 120); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
    wait "$SERVER_PID"; rc=$?; SERVER_PID=
    if [ "$rc" = "0" ]; then pass "SIGTERM after the restarts: exit 0"; else fail "SIGTERM: exit code $rc"; fi
    echo
    echo "=== $n_pass passed, $n_fail failed ==="
    [ "$n_fail" = 0 ]
    exit
fi

# A: the marked request (runs, and the engine faults at the next completion).
chat 'Tell a long story. @@davros-crash-engine@@' 200 "$TMP/a" ',"ignore_eos":true' &
A=$!
for _ in $(seq 1 100); do
    curl -s "http://127.0.0.1:$PORT/metrics" | grep -q '^davros_generation_slots_busy 1$' && break
    sleep 0.05
done
# B: queued behind A.
chat 'What is the capital of France?' 16 "$TMP/b" &
B=$!
wait $A $B
a_code=$(cat "$TMP/a.code"); b_code=$(cat "$TMP/b.code")
if [ "$a_code" = "503" ] && grep -qi '^Retry-After: 1' "$TMP/a.hdr"; then
    pass "the running request got 503 with Retry-After"
    grep -q '"type":"engine_restarted","retryable":true' "$TMP/a.json" \
        && pass "the 503 body says engine_restarted, retryable" || { fail "503 body"; cat "$TMP/a.json"; }
elif [ "$a_code" = "200" ]; then
    pass "the running request finished before the fault (200)"
else
    fail "running request: code '$a_code'"; cat "$TMP/a.hdr" "$TMP/a.json" 2>/dev/null
fi
[ "$b_code" = "200" ] && grep -q 'Paris' "$TMP/b.json" && pass "the queued request was served after the restart" \
    || { fail "queued request: code '$b_code'"; cat "$TMP/b.json"; }

chat 'What is the capital of France?' 16 "$TMP/c"
[ "$(cat "$TMP/c.code")" = "200" ] && grep -q 'Paris' "$TMP/c.json" && pass "a new request is answered (Paris)" \
    || { fail "new request: $(cat "$TMP/c.code")"; cat "$TMP/c.json"; }

# A streamed request running when the engine faults: an SSE error event.
curl -s -N -o "$TMP/s.sse" -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Tell a long story. @@davros-crash-engine@@"}],"max_tokens":200,"temperature":0,"ignore_eos":true,"stream":true}'
grep -q '"type":"engine_restarted","retryable":true' "$TMP/s.sse" \
    && pass "a streamed request ends with a retryable engine_restarted event" \
    || { if grep -q '\[DONE\]' "$TMP/s.sse"; then pass "the streamed request finished before the fault"; \
         else fail "stream after the fault"; tail -c 400 "$TMP/s.sse"; fi; }

h=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health")
r=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/ready")
[ "$h" = "200" ] && [ "$r" = "200" ] && pass "/health and /ready are 200 after the restarts" || fail "health $h ready $r"

restarts=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_engine_restarts_total/{print $2}')
[ "$restarts" = "2" ] && pass "davros_engine_restarts_total is 2" || fail "restarts metric: '$restarts'"
grep -q 'restarted (incarnation 2)' "$TMP/server.log" && pass "the server logged the restart" \
    || fail "no restart line in the server log"

kill -TERM "$SERVER_PID"
for _ in $(seq 1 120); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
if kill -0 "$SERVER_PID" 2>/dev/null; then fail "server still running 30 s after SIGTERM"
else
    wait "$SERVER_PID"; rc=$?; SERVER_PID=
    [ "$rc" = "0" ] && pass "SIGTERM after a restart: exit 0" || fail "SIGTERM: exit code $rc"
fi
if grep -q 'ERROR: AddressSanitizer\|ERROR: LeakSanitizer\|runtime error:' "$TMP/server.log"; then
    fail "sanitizer report in the server log"; grep -A5 'ERROR:\|runtime error' "$TMP/server.log" | head -20
fi

# More crashes than the supervisor allows (5 restarts a minute): xtc_app_run
# returns on its own and the process exits 1, so a service manager restarts it.
DAVROS_TEST_FAULT=engine DAVROS_FAULT_GUARD=1 \
    $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
    > "$TMP/giveup.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 240); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
    sleep 0.5
done
for i in 1 2 3 4 5 6 7; do
    kill -0 "$SERVER_PID" 2>/dev/null || break
    chat 'Say hi. @@davros-crash-engine@@' 8 "$TMP/g$i"
done
for _ in $(seq 1 120); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
if kill -0 "$SERVER_PID" 2>/dev/null; then fail "server still running after 7 engine crashes"
else
    wait "$SERVER_PID"; rc=$?; SERVER_PID=
    [ "$rc" = "1" ] && grep -q 'supervisor gave up' "$TMP/giveup.log" \
        && pass "too many crashes: the supervisor gave up and the process exited 1" \
        || { fail "give-up: exit code $rc"; tail -5 "$TMP/giveup.log"; }
fi

# The update checker crashes on every start (contained faults in its init):
# its subtree restarts it at once, 10 times, then stops for good. The update
# check is on (no --no-update-check) but goes nowhere: init faults first.
DAVROS_TEST_FAULT=update DAVROS_FAULT_GUARD=1 XDG_CACHE_HOME="$TMP/cache" CI= DO_NOT_TRACK= \
    DAVROS_NO_UPDATE_CHECK= $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --metrics \
    --update-api https://10.255.255.1 > "$TMP/svc.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 240); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
    sleep 0.5
done
for _ in $(seq 1 40); do grep -q 'servers stopped' "$TMP/svc.log" && break; sleep 0.25; done
crashes=$(grep -c 'WARN  \[services\] update server crashed (signal 11)' "$TMP/svc.log")
[ "$crashes" = 11 ] && grep -q 'servers stopped (more than 10 crashes in a minute)' "$TMP/svc.log" \
    && pass "a crashing update checker: 11 crash lines, then the give-up line" \
    || { fail "services log: $crashes crash lines"; grep '\[services\]' "$TMP/svc.log" | tail -3; }
curl -s "http://127.0.0.1:$PORT/metrics" > "$TMP/svc.metrics"
grep -q '^davros_services_up 0$' "$TMP/svc.metrics" && grep -q '^davros_services_crashes_total 11$' "$TMP/svc.metrics" \
    && pass "/metrics: davros_services_up 0, davros_services_crashes_total 11" \
    || fail "services metrics: $(grep '^davros_services' "$TMP/svc.metrics" | tr '\n' ' ')"
t=$(curl -s -o /dev/null -w '%{http_code} %{time_total}' "http://127.0.0.1:$PORT/v1/update")
[ "${t% *}" = 503 ] && python3 -c "import sys; sys.exit(0 if float('${t#* }') < 0.5 else 1)" \
    && pass "GET /v1/update answers 503 at once (${t#* }s)" || fail "/v1/update after the give-up: $t"
chat 'What is the capital of France?' 16 "$TMP/svc"
[ "$(cat "$TMP/svc.code")" = 200 ] && grep -q Paris "$TMP/svc.json" \
    && pass "generation goes on without the services" || fail "chat after the give-up: $(cat "$TMP/svc.code")"
kill -TERM "$SERVER_PID"
for _ in $(seq 1 120); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
wait "$SERVER_PID"; rc=$?; SERVER_PID=
[ "$rc" = 0 ] && pass "SIGTERM without the services: exit 0" || fail "SIGTERM: exit code $rc"

echo
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
