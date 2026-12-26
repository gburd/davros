#!/usr/bin/env bash
# tests/e2e_gpu_step_fail.sh — a GPU step whose fence signals with an error
# fails its request (row 5-131, 2026-12-04). A step the kernel cancelled
# (i915 after its request timeout, a GPU reset) polls readable as on
# success; before the fix the server sampled logits the GPU never wrote and
# answered 200. DAVROS_TEST_VK_FAIL_FILE=<path> makes the Vulkan module's
# first collect of a step (vk_submit_collect, on the sync_file path or the
# host's fence wait) that finds <path> remove it and fail, as such a fence
# does. Checks, on a server with the whole model on one Vulkan device
# (--placement single):
#   - a request answered before the file exists: 200 naming Paris;
#   - with the file created, the next request (non-streamed): 500 with
#     "Generation failed on the server", never a 200; the log has
#     "the device step failed"; the file is gone (the step consumed it);
#   - the same for a streamed request: an SSE error event, no [DONE];
#   - a request after them (the device itself is fine): 200 naming Paris;
#   - with --parallel-batch 8, a failed prompt chunk before the prompt's
#     last row (no logits to return either way; row 5-159): 500, and the
#     same prompt again a 200 that reuses nothing from the prefix cache;
#     in process and under --isolate-engine (the engine process's reply
#     carries the step's failure to the server);
#   - DAVROS_TEST_VK_LOST_FILE (the same, and the device marked lost, as a
#     GPU reset leaves it; row 5-132): the request gets a retryable 503,
#     the log says to restart or use --isolate-engine, and the server exits
#     70; under --isolate-engine the request gets the 503 and, once a new
#     engine process is up, the next request a 200 naming Paris, the reply
#     it had before the loss, and the log has the old process's exit 70
#     and one new process; a request queued behind the one that loses the
#     device answers 200 from the new process;
#   - a step in several submits (a MoE model, E2E_STEP_FAIL_MOE, default
#     models/tinymixtral.gguf when it exists, with --cpu-moe: the host runs
#     the experts between them) whose earlier submit the kernel cancelled
#     (row 5-143; DAVROS_TEST_VK_SEG_FAIL_FILE fails the first such wait):
#     500, never a 200, and the next request 200.
# Skips (exit 0) without a Vulkan module or device, and where a failing
# request's steps all finish before their fence is exported (arnold's
# llvmpipe): no step is collected, so the hook never fires.
# Usage: tests/e2e_gpu_step_fail.sh <model.gguf> [device index]
set -u
MODEL="${1:?usage: e2e_gpu_step_fail.sh <model.gguf> [device]}"
DEV="${2:-}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8099}"
TMP=$(mktemp -d)
FAILF="$TMP/fail-next-step"
LOSTF="$TMP/lose-the-device"
SEGF="$TMP/fail-next-segment"
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
stop_server() {
    [ -n "$SERVER_PID" ] && { kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID"; }
    SERVER_PID=
}
trap 'stop_server; rm -rf "$TMP"' EXIT
[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release VULKAN=1' first)" >&2; exit 1; }
"$BIN" --list-devices > "$TMP/devices.txt" 2>&1
if ! grep -q "^[0-9]* Vulkan device" "$TMP/devices.txt"; then
    echo "  (skipped: $(grep -m1 "^No Vulkan" "$TMP/devices.txt" || echo "no Vulkan device"))"
    exit 0
fi

start_server() {  # start_server <log> [flags...]: the hooks' files in $TMP
    local log=$1; shift
    DAVROS_TEST_VK_FAIL_FILE="$FAILF" DAVROS_TEST_VK_LOST_FILE="$LOSTF" \
    DAVROS_TEST_VK_SEG_FAIL_FILE="$SEGF" timeout 900 "$BIN" \
        --model "${SF_MODEL:-$MODEL}" --port "$PORT" --server --web-ui off --metrics \
        --no-update-check --device "vulkan${DEV:+:$DEV}" --gpu-layers all --placement single \
        "$@" > "$log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -m 5 -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    fail "server ($*) did not start"; tail -5 "$log"; exit 1
}
start_server "$TMP/server.log"

ask() {  # ask <out-prefix> <stream true|false> [question]: the golden question by default
    local q=${3:-What is the capital of France?}
    local m="\"messages\":[{\"role\":\"user\",\"content\":\"$q\"}]"
    curl -s -m 120 -o "$1.out" -w '%{http_code}' -H "Content-Type: application/json" \
        -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -d "{$m,\"max_tokens\":16,\"temperature\":0,\"stream\":$2}" > "$1.code"
}
fence_waits() {
    curl -s -m 10 "http://127.0.0.1:$PORT/metrics" | awk '/^davros_gpu_fence_waits_total/{print $2}'
}
# A failing request's own prompt (not in the prefix cache), so it runs a
# prompt step: on a fast device a one-row decode step finishes before its
# fence is exported, and the hook then never fires (Ubuntu's llvmpipe on a
# c7i, 2026-12-04). LONG is 1 to 2 sentences per case.
LONG="Describe the harbour, the boats, the gulls and the weather on a long summer day"
# fail_case <out-prefix> <stream> <n>: the request with the hook armed. Exits 0
# (skipped) when none of its steps was waited on through a sync_file.
fail_case() {  # fail_case <out-prefix> <stream> <n> [hook file, default the step error's]
    local before after hook=${4:-$FAILF}
    before=$(fence_waits)
    touch "$hook"
    ask "$1" "$2" "$LONG, case $3."
    after=$(fence_waits)
    if [ -e "$hook" ] && [ "${after:-0}" = "${before:-0}" ]; then
        echo "  (skipped: no step of request $3 was waited on through its fence)"
        exit 0
    fi
}

ask "$TMP/before" false
if [ "$(cat "$TMP/before.code")" = 200 ] && grep -q Paris "$TMP/before.out"; then
    pass "a request before the failure: 200 naming Paris"
else
    fail "request before the failure: [$(cat "$TMP/before.code")] $(head -c 200 "$TMP/before.out")"
fi
fw=$(fence_waits)
if [ "${fw:-0}" = 0 ]; then
    echo "  (skipped: this device finishes each step before its fence is exported; no fence waits)"
    exit 0
fi

fail_case "$TMP/plain" false 1
code=$(cat "$TMP/plain.code")
if [ "$code" = 500 ] && grep -q 'Generation failed on the server' "$TMP/plain.out"; then
    pass "a failed GPU step: 500 'Generation failed on the server' (not a 200)"
else
    fail "a failed GPU step: [$code] $(head -c 200 "$TMP/plain.out")"
fi
if [ ! -e "$FAILF" ]; then pass "the failed step consumed the test hook"
else fail "the hook file is still there"; fi

fail_case "$TMP/stream" true 2
if grep -q '"error"' "$TMP/stream.out" && ! grep -q '\[DONE\]' "$TMP/stream.out"; then
    pass "a failed GPU step, streamed: an SSE error event and no [DONE]"
else
    fail "a failed GPU step, streamed: [$(cat "$TMP/stream.code")] $(tail -c 300 "$TMP/stream.out")"
fi
n=$(grep -c 'the device step failed' "$TMP/server.log")
if [ "$n" -ge 2 ]; then pass "the server logged 'the device step failed' ($n)"
else fail "the server logged 'the device step failed' $n times, wanted 2 or more"; fi

ask "$TMP/after" false
if [ "$(cat "$TMP/after.code")" = 200 ] && grep -q Paris "$TMP/after.out"; then
    pass "a request after the failures: 200 naming Paris"
else
    fail "request after the failures: [$(cat "$TMP/after.code")] $(head -c 200 "$TMP/after.out")"
fi
stop_server

# A failed prompt chunk before the prompt's last row (row 5-159): with
# --parallel-batch 8 the prompt takes several steps, and the first wants no
# logits, so its end has none to return either way. Before the fix the
# engine took it as run, and the request answered 200 from KV the chunk
# never wrote (arnold's UHD 630 under i915's 20 s request timeout), and
# the slot's prefix cache kept those rows for the next request.
hits() {
    curl -s -m 10 "http://127.0.0.1:$PORT/metrics" |
        awk '/^davros_prefix_cache_hits_total/{print $2}'
}
for iso in "" --isolate-engine; do
    how=${iso:-in process}
    start_server "$TMP/chunk$iso.log" --parallel-batch 8 --parallel 1 $iso
    fail_case "$TMP/chunk$iso" false 5
    code=$(cat "$TMP/chunk$iso.code")
    if [ "$code" = 500 ] && grep -q 'Generation failed on the server' "$TMP/chunk$iso.out"; then
        pass "a failed prompt chunk ($how): 500 'Generation failed on the server' (not a 200)"
    else
        fail "a failed prompt chunk ($how): [$code] $(head -c 200 "$TMP/chunk$iso.out")"
    fi
    h0=$(hits)
    ask "$TMP/chunk-again$iso" false "$LONG, case 5."
    h1=$(hits)
    if [ "$(cat "$TMP/chunk-again$iso.code")" = 200 ] && [ "${h1:-0}" = "${h0:-0}" ]; then
        pass "the same prompt again ($how): 200, nothing of the failed request cached"
    else
        c=$(cat "$TMP/chunk-again$iso.code")
        fail "the same prompt again ($how): [$c], prefix cache hits ${h0:-?} -> ${h1:-?}"
    fi
    stop_server
done

# A step in several submits whose earlier submit failed (row 5-143): with
# --cpu-moe the host runs a MoE model's experts between the step's submits,
# and each submit but the last is waited for in the module. A Vulkan fence
# reports only a lost device, so a submit that i915's request watchdog
# cancelled waited as done; the step went on and answered 200 from work
# that never ran. The hook fails the first such wait, as the cancelled
# submit's sync_file now does.
MOE=${E2E_STEP_FAIL_MOE:-models/tinymixtral.gguf}
if [ -f "$MOE" ]; then
    SF_MODEL=$MOE start_server "$TMP/seg.log" --cpu-moe
    ask "$TMP/seg-before" false
    touch "$SEGF"
    ask "$TMP/seg" false "$LONG, case 6."
    code=$(cat "$TMP/seg.code")
    if [ -e "$SEGF" ]; then
        fail "a failed earlier submit: no wait of an earlier submit ran (hook unused)"
    elif [ "$code" = 500 ] && grep -q 'Generation failed on the server' "$TMP/seg.out"; then
        pass "a failed earlier submit of a step: 500 'Generation failed on the server' (not a 200)"
    else
        fail "a failed earlier submit of a step: [$code] $(head -c 200 "$TMP/seg.out")"
    fi
    ask "$TMP/seg-after" false
    if [ "$(cat "$TMP/seg-before.code")" = 200 ] && [ "$(cat "$TMP/seg-after.code")" = 200 ]; then
        pass "--cpu-moe: requests before and after the failed submit 200"
    else
        fail "--cpu-moe: before [$(cat "$TMP/seg-before.code")]," \
            "after [$(cat "$TMP/seg-after.code")]"
    fi
    stop_server
else
    echo "  (skipped: no MoE model at $MOE for the failed earlier submit)"
fi

# A lost device (row 5-132): the hook also marks the device lost, as a GPU
# reset does. In this process nothing can bring it back: the request gets a
# retryable 503, the log says why and what to do, and the server drains and
# exits 70 (EX_SOFTWARE) for a service manager to restart it.
start_server "$TMP/lost.log"
ask "$TMP/lost-before" false
fail_case "$TMP/lost" false 3 "$LOSTF"
if [ "$(cat "$TMP/lost.code")" = 503 ] && grep -q '"retryable":true' "$TMP/lost.out" &&
   grep -q 'device was lost' "$TMP/lost.out"; then
    pass "a lost device: 503, retryable, naming the lost device"
else
    fail "a lost device: [$(cat "$TMP/lost.code")] $(head -c 300 "$TMP/lost.out")"
fi
for _ in $(seq 1 120); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
if kill -0 "$SERVER_PID" 2>/dev/null; then
    fail "a lost device: the server still runs 30 s later"
else
    wait "$SERVER_PID"; rc=$?; SERVER_PID=
    if [ "$rc" = 70 ]; then pass "a lost device: the server exits 70"
    else fail "a lost device: exit code $rc, wanted 70"; fi
fi
if grep -q 'restart the server, or run it with --isolate-engine' "$TMP/lost.log"; then
    pass "a lost device: the log says to restart or use --isolate-engine"
else
    fail "a lost device: no restart advice in the log"
fi

# The same under --isolate-engine: the engine process ends on a lost
# device (as an in-process server would), a new one opens the device
# afresh, and the server stays up.
content() { sed -n 's/.*"content":"\([^"]*\)".*/\1/p' "$1"; }
start_server "$TMP/iso.log" --isolate-engine --queue-size 4
ask "$TMP/iso-before" false
cp "$TMP/iso-before.out" "$TMP/iso-first.out"
fail_case "$TMP/iso" false 4 "$LOSTF"
if [ "$(cat "$TMP/iso.code")" = 503 ] && grep -q '"retryable":true' "$TMP/iso.out"; then
    pass "--isolate-engine, a lost device: 503, retryable"
else
    fail "--isolate-engine, a lost device: [$(cat "$TMP/iso.code")] $(head -c 300 "$TMP/iso.out")"
fi
got=
for _ in $(seq 1 120); do
    ask "$TMP/iso-after" false
    [ "$(cat "$TMP/iso-after.code")" = 200 ] && { got=1; break; }
    sleep 0.5
done
if [ -n "$got" ] && grep -q Paris "$TMP/iso-after.out"; then
    pass "--isolate-engine, after a lost device: a new engine process serves 200 naming Paris"
else
    fail "--isolate-engine, after a lost device: [$(cat "$TMP/iso-after.code")]"
    head -c 200 "$TMP/iso-after.out"
fi
if [ -n "$(content "$TMP/iso-first.out")" ] &&
   [ "$(content "$TMP/iso-first.out")" = "$(content "$TMP/iso-after.out")" ]; then
    pass "--isolate-engine: the new engine process's reply equals the one before the loss"
else
    fail "--isolate-engine: before [$(content "$TMP/iso-first.out")]" \
        "after [$(content "$TMP/iso-after.out")]"
fi
if grep -q 'the engine process ended (.*exit 70' "$TMP/iso.log"; then
    pass "--isolate-engine: the server logged the engine process's end (exit 70)"
else
    fail "--isolate-engine: no engine-process end with exit 70 in the log"
fi
# One restart, not a loop of them: the new process's device is not lost.
starts=$(grep -c 'engine process started' "$TMP/iso.log")
if [ "$starts" = 2 ] && grep -q 'ending the engine process for a new one' "$TMP/iso.log" &&
   ! grep -q 'restart the server, or run it with --isolate-engine' "$TMP/iso.log"; then
    pass "--isolate-engine: one new engine process, and no advice to use --isolate-engine"
else
    fail "--isolate-engine: $starts engine processes started (wanted 2), or the wrong advice"
fi
# A request queued behind the one that loses the device keeps its place:
# the engine process ends holding it, and the new one runs it (no 503 to
# retry). A streams with its end-of-text ignored, B waits for the one slot,
# then the hook loses the device under A.
curl -s -m 120 -N -o "$TMP/iso-run.out" -H "Content-Type: application/json" \
    -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -d '{"messages":[{"role":"user","content":"Count upward from one in words."}],
         "max_tokens":2000,"temperature":0,"stream":true,"ignore_eos":true}' &
run_pid=$!
for _ in $(seq 1 100); do [ -s "$TMP/iso-run.out" ] && break; sleep 0.1; done
ask "$TMP/iso-queued" false &
queued_pid=$!
waiting=0
for _ in $(seq 1 100); do
    waiting=$(curl -s -m 10 "http://127.0.0.1:$PORT/metrics" |
        awk '/^davros_queue_waiting /{print $2}')
    [ "${waiting:-0}" = 1 ] && break
    sleep 0.1
done
touch "$LOSTF"
wait "$run_pid" "$queued_pid"
if [ "${waiting:-0}" != 1 ]; then
    fail "--isolate-engine, a queued request: it never waited (davros_queue_waiting $waiting)"
elif [ -e "$LOSTF" ] || grep -q '\[DONE\]' "$TMP/iso-run.out"; then
    rm -f "$LOSTF"
    echo "  (skipped: the running request ended before a step of it was waited on)"
elif [ "$(cat "$TMP/iso-queued.code")" = 200 ] && grep -q Paris "$TMP/iso-queued.out" &&
     grep -q '"error"' "$TMP/iso-run.out"; then
    pass "--isolate-engine: a request queued behind the lost step runs on the new process (200)"
else
    fail "--isolate-engine, a queued request: [$(cat "$TMP/iso-queued.code")]" \
        "$(head -c 200 "$TMP/iso-queued.out"), running: $(tail -c 200 "$TMP/iso-run.out")"
fi
stop_server
if grep -q 'ERROR: AddressSanitizer\|ERROR: LeakSanitizer\|runtime error:' "$TMP"/*.log; then
    fail "sanitizer report in a server log"
fi
echo
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
