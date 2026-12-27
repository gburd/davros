#!/usr/bin/env bash
# tests/e2e_server_io.sh — the libxtc HTTP layer (2026-11-09, migration P1):
#   - many idle connections do not block other requests (one fiber each);
#   - a client that sends nothing is closed after --client-timeout;
#   - at --max-connections, more connections wait and are served later;
#   - a streaming client that disconnects while queued leaves the queue;
#   - SIGTERM drains: an in-flight request finishes, the process exits 0;
#   - --debug-endpoints shows libxtc's procs, loops, dial9 tail and dump;
#   - --trace-requests serves one request's chain at /debug/trace?id=;
#   - /metrics passes `promtool check metrics` (when promtool is found);
#   - keep-alive: many requests on one connection, none with --timeout-keep-alive 0;
#   - --host: refused off loopback without --api-key, IPv6 ::1, a LAN address;
#   - --kv-events: the block event stream, the snapshot, resume, clear, session_id.
# Usage: tests/e2e_server_io.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_server_io.sh <model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
# shellcheck source=tests/e2e_keep.sh
. "$(dirname "$0")/e2e_keep.sh"   # E2E_KEEP_LOGS=<dir>: a failing check's server log
PORT=$((20000 + $$ % 10000))
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); e2e_keep "$1"; }
SERVER_PID=
cleanup() { [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT

# --log-level debug: libxtc's own debug records reach the log; drained reads one.
start_server() {
    $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --metrics --no-update-check \
        --log-level debug "$@" > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        sleep 0.5
    done
    fail "server did not start"
    kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
    return 1
}

# drained <what>: after a SIGTERM's drain. A loop destroyed with a proc still
# parked on it frees the proc without running its scope finalizers, recovery
# records or at-exit hooks, and libxtc says so at debug level. A drain must
# leave none (tests/e2e_engine_process.sh's "parked" leg shows the line).
drained() {
    # A count, so that a grep that fails is a failed check.
    [ "$(grep -c 'had not unwound' "$TMP/server.log")" = 0 ] \
        && pass "$1: the drain freed no proc that had not unwound" \
        || fail "$1: the drain $(sed -n 's/.*\(freed [0-9]* proc.*\)/\1/p' "$TMP/server.log" |
            head -1)"
}

body() { printf '{"messages":[{"role":"user","content":"%s"}],"max_tokens":%s,"temperature":0%s}' "$1" "$2" "${3:-}"; }

start_server --client-timeout 2 --max-connections 40 --queue-size 4 || exit 1

# 0. A second server on the port this one serves fails to start (Windows'
# SO_REUSEADDR would bind it beside the first: libxtc report 46).
timeout 120 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
    > "$TMP/second.log" 2>&1
rc=$?
grep -q 'Failed to start API server' "$TMP/second.log" && [ "$rc" = 1 ] \
    && pass "a second server on the same port fails to start" \
    || fail "a second server on the same port: rc $rc,\
 $(grep -a -m1 -E 'Error|listening' "$TMP/second.log")"

# 1. 30 idle connections (opened, nothing sent); /health still answers fast.
python3 - "$PORT" > "$TMP/idle.out" 2>&1 <<'PY' &
import socket, sys, time
port = int(sys.argv[1])
socks = [socket.create_connection(("127.0.0.1", port)) for _ in range(30)]
time.sleep(4)
closed = 0
for s in socks:
    s.settimeout(0.5)
    try:
        if s.recv(1) == b"": closed += 1
    except Exception:
        pass
print(closed)
PY
IDLE=$!
sleep 0.5
t=$(curl -s -o /dev/null -w '%{http_code} %{time_total}' "http://127.0.0.1:$PORT/health")
code=${t% *}; secs=${t#* }
[ "$code" = "200" ] && python3 -c "import sys; sys.exit(0 if float('$secs') < 1.0 else 1)" \
    && pass "/health answers in ${secs}s beside 30 idle connections" || fail "/health with idle connections: $t"

# 2. The idle connections are closed by the server after --client-timeout (2 s).
wait $IDLE
closed=$(cat "$TMP/idle.out")
[ "$closed" = "30" ] && pass "idle connections closed after --client-timeout" || fail "closed $closed of 30 idle connections"

# 3. A client that disconnects while queued leaves the queue (position 1 frees).
curl -s -o /dev/null -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d "$(body 'Tell a long story about a lighthouse.' 300 ',"ignore_eos":true')" &
A=$!
for _ in $(seq 1 100); do
    curl -s "http://127.0.0.1:$PORT/metrics" | grep -q '^davros_generation_slots_busy 1$' && break
    sleep 0.05
done
timeout 1 curl -s -N -o /dev/null -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" -d "$(body 'Hi' 8 ',"stream":true')"
sleep 0.5
waiting=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_queue_waiting/{print $2}')
[ "$waiting" = "0" ] && pass "a disconnected streaming client leaves the queue" || fail "queue_waiting=$waiting after the client left"

# 4. SIGTERM while a request runs: it finishes (200), the server exits 0.
curl -s -o "$TMP/b.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" -d "$(body 'What is the capital of France?' 16)" > "$TMP/b.code" &
B=$!
sleep 0.2
kill -TERM "$SERVER_PID"
for _ in $(seq 1 120); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
if kill -0 "$SERVER_PID" 2>/dev/null; then fail "server still running 30 s after SIGTERM"
else
    wait "$SERVER_PID"; rc=$?; SERVER_PID=
    [ "$rc" = "0" ] && pass "SIGTERM: server exits 0" || fail "SIGTERM: exit code $rc"
    drained "SIGTERM with a request in flight"
fi
wait $A $B 2>/dev/null
code=$(cat "$TMP/b.code" 2>/dev/null)
case "$code" in 200|503) pass "request in flight at SIGTERM answered ($code)";;
                *) fail "request in flight at SIGTERM got '$code'";; esac

# 5. --max-connections 2: a third connection waits in the backlog, then is served.
start_server --client-timeout 5 --max-connections 2 || exit 1
python3 - "$PORT" > "$TMP/cap.out" 2>&1 <<'PY'
import socket, sys, time, urllib.request
port = int(sys.argv[1])
hold = [socket.create_connection(("127.0.0.1", port)) for _ in range(2)]
time.sleep(0.3)
t0 = time.time()
try:
    urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=15).read()
    ok = True
except Exception:
    ok = False
print("ok" if ok else "fail", round(time.time() - t0, 1))
PY
read res secs < "$TMP/cap.out"
[ "$res" = "ok" ] && python3 -c "import sys; sys.exit(0 if float('$secs') >= 3 else 1)" \
    && pass "at --max-connections a new connection waits (${secs}s) and is then served" \
    || fail "connection cap: $res after ${secs}s"
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=

# 5b. The update checker is an xtc_svr: a check that hangs on the network
# (an unroutable --update-api; curl gives up after 5 s) does not hold GET
# /v1/update, which answers from the server's copy.
start_server_upd() {
    # DAVROS_CACHE_DIR wins over XDG_CACHE_HOME (update_cache_path): set both, so a caller's
    # cache, where another run may have left a fresh result, is never this server's.
    DAVROS_CACHE_DIR="$TMP/cache" XDG_CACHE_HOME="$TMP/cache" CI= DO_NOT_TRACK= \
        DAVROS_NO_UPDATE_CHECK= DAVROS_CONFIG="$TMP/davros.toml" \
        $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --debug-endpoints \
        --log-level debug --update-api https://10.255.255.1 > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        sleep 0.5
    done
    fail "server did not start"
    kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
    return 1
}
start_server_upd || exit 1
t=$(curl -s -o "$TMP/u.json" -w '%{time_total}' "http://127.0.0.1:$PORT/v1/update")
python3 - "$TMP/u.json" "$t" <<'PY' && pass "GET /v1/update answers in ${t}s while the check hangs (checking=true)" \
    || fail "/v1/update during a check: $(head -c 200 "$TMP/u.json") in ${t}s"
import json, sys
d = json.load(open(sys.argv[1]))
sys.exit(0 if d["checking"] and float(sys.argv[2]) < 0.5 else 1)
PY
curl -s "http://127.0.0.1:$PORT/debug/procs" | python3 -c \
    'import json,sys; sys.exit(0 if "update" in {p["name"] for p in json.load(sys.stdin)["procs"]} else 1)' \
    && pass "/debug/procs names the update server" || fail "/debug/procs: no update server"
# 5c. POST /v1/config/defaults through the "config" xtc_svr: 8 saves at once
# all land in the file (DAVROS_CONFIG points the server at a scratch file).
for i in 0 1 2 3 4 5 6 7; do
    curl -s -o "$TMP/cfg$i.json" -w '%{http_code}\n' -X POST "http://127.0.0.1:$PORT/v1/config/defaults" \
        -H "Content-Type: application/json" -d "{\"key\":\"seed\",\"value\":$((100 + i))}" > "$TMP/cfg$i.code" &
done
wait $(jobs -p | grep -v "^$SERVER_PID$")
codes=$(cat "$TMP"/cfg?.code | sort | uniq -c | tr -s ' ')
seed=$(awk -F' = ' '/^seed/{print $2}' "$TMP/davros.toml" 2>/dev/null)
[ "$codes" = " 8 200" ] && [ -n "$seed" ] && [ "$seed" -ge 100 ] && [ "$seed" -le 107 ] \
    && pass "8 concurrent config saves: all 200, file has seed = $seed" || fail "config saves: $codes, seed '$seed'"
curl -s "http://127.0.0.1:$PORT/debug/procs" | python3 -c \
    'import json,sys; sys.exit(0 if "config" in {p["name"] for p in json.load(sys.stdin)["procs"]} else 1)' \
    && pass "/debug/procs names the config server" || fail "/debug/procs: no config server"
kill -TERM "$SERVER_PID"; wait "$SERVER_PID"; rc=$?; SERVER_PID=
[ "$rc" = 0 ] && pass "SIGTERM during a hung update check: exits 0" || fail "exit $rc during an update check"
drained "SIGTERM during a hung update check"

# 6. --debug-endpoints: libxtc's view of the running server.
export DAVROS_STATE_DIR="$TMP/state"   # the scheduler trace is spilled here at shutdown
start_server --debug-endpoints || exit 1
curl -s -o /dev/null -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d "$(body 'Hi' 4)"
# The device thread's name is only in the SPAWN record of its first job, and
# libxtc's tail is a ring of 16384 records that keeps names nowhere else: the
# 2000-token stream below overwrites that record, so the tail is read here.
curl -s -o "$TMP/t.d9" "http://127.0.0.1:$PORT/debug/tail"
[ "$(head -c 3 "$TMP/t.d9")" = "TRC" ] && [ "$(wc -c < "$TMP/t.d9")" -gt 100 ] \
    && pass "/debug/tail returns a dial9 trace" || fail "/debug/tail: $(wc -c < "$TMP/t.d9") bytes"
python3 -c 'import sys; sys.exit(b"cpu0" not in open(sys.argv[1], "rb").read())' "$TMP/t.d9" \
    && pass "/debug/tail names the device thread (cpu0)" || fail "/debug/tail: no cpu0 SPAWN"
curl -s "http://127.0.0.1:$PORT/debug/procs" > "$TMP/procs.json"
python3 - "$TMP/procs.json" <<'PY' && pass "/debug/procs names the engine and listener procs, with mailbox counters and crit_depth" \
    || fail "/debug/procs: $(head -c 300 "$TMP/procs.json")"
import json, sys
d = json.load(open(sys.argv[1]))
names = {p["name"] for p in d["procs"]}
eng = [p for p in d["procs"] if p["name"] == "engine"][0]
sys.exit(0 if {"engine", "listener"} <= names and eng["mailbox"]["received"] > 0 and d["count"] >= 3
         and all("crit_depth" in p and "label" in p for p in d["procs"]) else 1)
PY
# A request proc carries its request id as its label while it streams. The
# stream runs 2000 tokens so the probe lands inside it: 200 took 0.4 s on a
# Core Ultra 7 258V, less than Git Bash takes to start the probe's curl.
curl -s -N -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d "$(body 'Count from one to one hundred.' 2000 ',"stream":true,"ignore_eos":true')" \
    > "$TMP/lbl.sse" &
LBL_PID=$!
for _ in $(seq 1 100); do grep -q '"id":"chatcmpl-' "$TMP/lbl.sse" 2>/dev/null && break; sleep 0.05; done
curl -s "http://127.0.0.1:$PORT/debug/procs" > "$TMP/procs2.json"
wait "$LBL_PID"
rid=$(grep -o '"id":"chatcmpl-[^"]*"' "$TMP/lbl.sse" | head -1 | cut -d'"' -f4)
python3 - "$TMP/procs2.json" "$rid" <<'PY' && pass "/debug/procs labels the streaming request proc $rid" \
    || fail "/debug/procs: no request labelled '$rid'"
import json, sys
d = json.load(open(sys.argv[1]))
sys.exit(0 if sys.argv[2] and any(p["name"] == "request" and p["label"] == sys.argv[2] for p in d["procs"]) else 1)
PY
curl -s "http://127.0.0.1:$PORT/debug/loops" | python3 -c \
    'import json,sys; d=json.load(sys.stdin); sys.exit(0 if d["loops"] and d["io_backend"] and d["tail"]["records"] > 0 else 1)' \
    && pass "/debug/loops: scheduler loops, I/O backend, tail recording" || fail "/debug/loops"
curl -s "http://127.0.0.1:$PORT/debug/dump" | grep -q '=== end dump ===' \
    && pass "/debug/dump returns xtc_dump output" || fail "/debug/dump"
curl -s "http://127.0.0.1:$PORT/debug/trace" | python3 -c \
    'import json,sys; e=json.load(sys.stdin)["events"]; sys.exit(0 if any(x["kind"]=="recv" and x.get("cause") for x in e) and any(x["self_name"]=="engine" for x in e) else 1)' \
    && pass "/debug/trace: causal send/recv chain through the engine" || fail "/debug/trace"
curl -s "http://127.0.0.1:$PORT/debug/trace" | python3 -c \
    'import json,sys; c=json.load(sys.stdin)["causal"]; e=[p for p in c if p["name"]=="engine"]; sys.exit(0 if e and any(x["kind"].startswith("park") for x in e[0]["chain"]) else 1)' \
    && pass "/debug/trace: per-proc park/resume chain (xtc_trace_causal_dump)" || fail "/debug/trace causal"
curl -s "http://127.0.0.1:$PORT/debug/runtime" | python3 -c \
    'import json,sys; d=json.load(sys.stdin); sys.exit(0 if d["checked"] and isinstance(d["tuning"], list) and d["count"] == len(d["tuning"]) else 1)' \
    && pass "/debug/runtime: libxtc host-tuning findings" || fail "/debug/runtime"
curl -s "http://127.0.0.1:$PORT/metrics" > "$TMP/m.txt"
grep -q '^# TYPE davros_step_seconds histogram$' "$TMP/m.txt" && grep -q '^davros_step_seconds_count [0-9]' "$TMP/m.txt" \
    && grep -q '^davros_device_handoff_seconds_bucket{le="+Inf"} [1-9]' "$TMP/m.txt" \
    && grep -q '^davros_blocking_pool_wait_seconds_sum ' "$TMP/m.txt" && [ "$(grep -c '^# TYPE davros_step_seconds ' "$TMP/m.txt")" = 1 ] \
    && ! grep -q '_p50 \|_samples_total ' "$TMP/m.txt" \
    && pass "/metrics: step, hand-off and pool-wait histograms from libxtc's registry" || fail "/metrics libxtc stats: $(grep -c davros_device "$TMP/m.txt")"
# The whole page is valid exposition, lint included (help text, suffixes),
# when promtool (Prometheus) is on PATH or in $PROMTOOL.
PROMTOOL=${PROMTOOL:-$(command -v promtool)}
if [ -n "$PROMTOOL" ]; then
    "$PROMTOOL" check metrics < "$TMP/m.txt" > "$TMP/promtool.txt" 2>&1 \
        && pass "/metrics passes promtool check metrics" || fail "promtool: $(head -5 "$TMP/promtool.txt")"
else
    echo "  [SKIP] promtool not found (set PROMTOOL)"
fi
# The PSI listener starts as an unprivileged user (libxtc report 11), where
# the kernel has PSI.
if [ -r /proc/pressure/memory ] && [ "$(id -u)" != 0 ]; then
    grep -q '^davros_memory_pressure_listener 1$' "$TMP/m.txt" \
        && pass "/metrics: the memory-pressure listener runs as uid $(id -u)" \
        || fail "memory-pressure listener: $(grep -E 'memory_pressure_listener|memory-pressure' "$TMP/m.txt" "$TMP/server.log" | head -2)"
fi
# Ten old segments from earlier runs: the spill keeps the newest eight.
mkdir -p "$TMP/state/traces"
for i in 0 1 2 3 4 5 6 7 8 9; do
    printf TRC > "$TMP/state/traces/xtc-tail-1-$i.d9"
    touch -t "2026010$((i % 9 + 1))0000.0$i" "$TMP/state/traces/xtc-tail-1-$i.d9"
done
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
seg=$(ls -t "$TMP/state/traces"/xtc-tail-*.d9 2>/dev/null | head -1)
[ -n "$seg" ] && [ "$(head -c 3 "$seg")" = "TRC" ] && grep -q "scheduler trace" "$TMP/server.log" \
    && pass "shutdown spills the scheduler trace to <state dir>/traces ($(wc -c < "$seg") bytes)" \
    || fail "no trace spilled at shutdown: $(ls "$TMP/state" 2>&1)"
n_seg=$(ls "$TMP/state/traces"/xtc-tail-*.d9 | wc -l | tr -d " ")
modes=$(python3 -c 'import os, sys; print(" ".join(sorted({"%o" % (os.stat(f).st_mode & 0o777) for f in sys.argv[1:]})) + " ")' \
        "$TMP/state/traces"/xtc-tail-*.d9)
want_modes="600 "
# Windows has no 0600 mode: there the modes are not checked.
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) want_modes=$modes;; esac
[ "$n_seg" = 8 ] && [ "$modes" = "$want_modes" ] && [ -e "$seg" ] \
    && pass "trace segments: newest 8 kept, modes ${modes% }" || fail "trace segments: $n_seg kept, modes $modes"
# --step-timeout is per forward pass: without --parallel one request is one
# device job, and a generation that runs past the limit while each step
# finishes is not a hang (2026-11-29: the server exited 70 on any request
# longer than --step-timeout).
# Each request must outlast the limit, or it cannot tell a per-pass clock
# from a per-request one: the test fails, naming the time, on a host fast
# enough to finish first (2000 tokens: 8.7 s on a c7i.4xlarge).
long_request() {   # long_request <label> <timing field> <body>
    local code ms
    # The body goes through a file: a long prompt's ids pass Windows' 32 KB
    # command-line limit under Git Bash.
    printf '%s' "$3" > "$TMP/long.json"
    code=$(curl -s -m 600 -o "$TMP/long.out" -w '%{http_code}' -X POST \
        "http://127.0.0.1:$PORT/v1/completions" -H "Content-Type: application/json" \
        --data-binary @"$TMP/long.json")
    ms=$(grep -o "\"$2\":[0-9.]*" "$TMP/long.out" | head -1 | cut -d: -f2)
    if [ "$code" != 200 ] || ! kill -0 "$SERVER_PID" 2>/dev/null; then
        fail "$1 under --step-timeout 3: HTTP $code, $(tail -2 "$TMP/server.log")"
    elif ! python3 -c "import sys; sys.exit(0 if float('${ms:-0}') > 3000 else 1)"; then
        fail "$1 took ${ms:-?} ms ($2), under --step-timeout 3: it checks nothing; lengthen it"
    else
        pass "$1 ($2 ${ms} ms) under --step-timeout 3 answers 200 and the server stays up"
    fi
}
start_server --step-timeout 3 --ctx-size 8192 || exit 1
long_request "a 2000-token completion" predicted_ms \
    '{"prompt":"Once upon a time","max_tokens":2000,"ignore_eos":true,"temperature":0}'
grep -q '"completion_tokens":2000' "$TMP/long.out" || fail "the 2000-token completion was cut short"
# A long prefill: echo with logprobs keeps every prompt row's logits, so
# generate_ex prefills the ids in 32-row passes (each well under the limit).
# A fixed size checks nothing on a fast host (4096 ids: 5.4 s on a
# c7i.4xlarge, 2.95 s on a c7i.8xlarge, 60 s on an AVX-only Xeon), so a
# 1024-id probe measures the rate and the prompt is sized for twice the
# limit at that rate. The rate falls as the context grows (attention), so the
# prefill runs longer than that, never shorter. The probe starts at another
# id, so the prompt shares no cached prefix with it.
# shortcut: capped at the 8192-position context; a host that prefills 8000
# ids in under 3 s fails naming its time, and then wants a lower limit.
echo_body() {   # echo_body <ids> <first id>
    python3 -c 'import json, sys
n, base = int(sys.argv[1]), int(sys.argv[2])
ids = [base + (i * 7) % 20000 for i in range(n)]
print(json.dumps({"prompt": ids, "max_tokens": 1, "echo": True, "logprobs": 1,
                  "temperature": 0}))' "$1" "$2"
}
echo_body 1024 1001 > "$TMP/probe.json"
probe_ms=$(curl -s -m 600 -X POST "http://127.0.0.1:$PORT/v1/completions" \
    -H "Content-Type: application/json" --data-binary @"$TMP/probe.json" |
    grep -o '"prompt_ms":[0-9.]*' | head -1 | cut -d: -f2)
n_ids=$(python3 -c 'import math, sys
ms = float(sys.argv[1] or 0)
print(min(8000, max(1024, math.ceil(1024 * 6000 / ms))) if ms > 0 else 8000)' "${probe_ms:-}")
long_request "a $n_ids-token prompt (echo, logprobs; 1024 in ${probe_ms:-?} ms)" prompt_ms \
    "$(echo_body "$n_ids" 1000)"
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
# The hang watchdog spills the trace too: a forward pass that never ends
# (DAVROS_TEST_STALL_MS: a marked request's device step sleeps that long)
# passes --step-timeout 1; the server exits 70.
export DAVROS_STATE_DIR="$TMP/state-hang"
DAVROS_TEST_STALL_MS=6000 start_server --debug-endpoints --step-timeout 1 || exit 1
curl -s -m 30 -o /dev/null -X POST "http://127.0.0.1:$PORT/v1/completions" -H "Content-Type: application/json" \
    -d '{"prompt":"Once upon a time @@davros-stall@@","max_tokens":8}'
wait "$SERVER_PID"; rc=$?; SERVER_PID=
seg=$(ls "$TMP/state-hang/traces"/xtc-tail-*.d9 2>/dev/null | head -1)
[ "$rc" = 70 ] && [ -n "$seg" ] && grep -q "hung device job: scheduler trace" "$TMP/server.log" \
    && pass "--step-timeout exit 70 spills the scheduler trace first" || fail "hang: exit $rc, trace '$seg'"
unset DAVROS_STATE_DIR
start_server || exit 1
code_of() { curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT$1"; }
[ "$(code_of /debug/procs)" = "404" ] && [ "$(code_of '/debug/trace?id=cmpl-0')" = "404" ] \
    && pass "debug endpoints are off by default (404)" \
    || fail "debug endpoints answer without --debug-endpoints"
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
# --trace-requests alone: GET /debug/trace?id= gives one request's chain in
# order, with the batched steps it ran in; the other debug routes stay off.
export DAVROS_STATE_DIR="$TMP/state-trace"
start_server --trace-requests --parallel 2 || exit 1
curl -s -N -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" -d "$(body 'Hi' 6 ',"stream":true')" > "$TMP/tr.sse"
rid=$(grep -o '"id":"chatcmpl-[^"]*"' "$TMP/tr.sse" | head -1 | cut -d'"' -f4)
curl -s "http://127.0.0.1:$PORT/debug/trace?id=$rid" > "$TMP/tr.json"
msg="--trace-requests: /debug/trace?id= lists request, admit, started, pieces, done, end"
python3 - "$TMP/tr.json" "$rid" <<'PY' && pass "$msg and its steps" \
    || fail "--trace-requests: $(head -c 400 "$TMP/tr.json")"
import json, sys
d = json.load(open(sys.argv[1]))
k = [e["kind"] for e in d["events"]]
t = [e["t_us"] for e in d["events"]]
st = d["steps"]
sys.exit(0 if sys.argv[2] and d["id"] == sys.argv[2] and d["complete"] and d["status"] == 200
         and k[:3] == ["request", "admit", "started"] and k[-2:] == ["done", "end"]
         and "pieces" in k and t == sorted(t) and st["count"] > 0 and st["rows"] >= st["count"]
         and any(m["kind"] == "recv" and m["peer_name"] == "engine" for m in d["messages"])
         else 1)
PY
[ "$(code_of '/debug/trace?id=chatcmpl-none')" = "404" ] \
    && [ "$(code_of '/debug/trace?id=a%22b')" = "400" ] && [ "$(code_of /debug/procs)" = "404" ] \
    && pass "--trace-requests: an unknown id 404, a malformed one 400, /debug/procs still off" \
    || fail "--trace-requests: unknown, malformed or other routes"
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
# With --engines 2, four requests at once (two per engine): each trace's
# steps come from one device thread (its engine's), and number at most the
# request's tokens plus a few prompt chunks, not both engines' steps.
start_server --trace-requests --engines 2 --parallel 2 --threads 4 || exit 1
for i in 1 2 3 4; do
    curl -s -o "$TMP/te$i.json" -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "$(body "Count to forty, question $i" 48 ',"ignore_eos":true')" &
done
wait_jobs() { for p in $(jobs -p); do [ "$p" = "$SERVER_PID" ] || wait "$p"; done; }
wait_jobs
for i in 1 2 3 4; do
    rid=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["id"])' "$TMP/te$i.json")
    curl -s "http://127.0.0.1:$PORT/debug/trace?id=$rid" > "$TMP/tet$i.json"
done
python3 - "$TMP"/tet1.json "$TMP"/tet2.json "$TMP"/tet3.json "$TMP"/tet4.json <<'PY' \
    && pass "--engines 2: each request's trace counts its own engine's steps only" \
    || fail "--engines 2 traces: $(head -c 300 "$TMP/tet1.json")"
import json, sys
for f in sys.argv[1:]:
    d = json.load(open(f))
    threads = {s["thread"] for s in d["steps"]["list"]}
    n = d["steps"]["count"]
    if not (d["complete"] and len(threads) == 1 and 0 < n <= 48 + 8):
        print(f, n, threads)
        sys.exit(1)
PY
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
unset DAVROS_STATE_DIR

# 7. HTTP/1.1 keep-alive (ROADMAP 3.20): 20 requests on one connection
#    (http.client reuses it while the server says keep-alive), a stream
#    among them; with --timeout-keep-alive 0 every reply closes.
keepalive_run() {
    python3 - "$PORT" <<'PY'
import http.client, json, sys
c = http.client.HTTPConnection("127.0.0.1", int(sys.argv[1]), timeout=30)
conns, conn = 1, []   # connections opened: http.client reconnects after a close
for i in range(20):
    if i == 10:
        body = json.dumps({"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 4,
                           "stream": True})
        c.request("POST", "/v1/chat/completions", body, {"Content-Type": "application/json"})
    else:
        c.request("GET", "/health")
    r = c.getresponse()
    data = r.read()
    if r.status != 200 or (i == 10 and b"[DONE]" not in data):
        print("bad", i, r.status)
        sys.exit(1)
    conn.append(r.getheader("Connection"))
    if c.sock is None and i < 19: conns += 1
print(conns, conn[0], conn[10])
PY
}
start_server || exit 1
read -r n hdr shdr < <(keepalive_run)
[ "$n" = 1 ] && [ "$hdr" = keep-alive ] && [ "$shdr" = keep-alive ] \
    && pass "20 requests (one streamed) on one kept-alive connection" \
    || fail "keep-alive: $n connections, $hdr/$shdr"
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
start_server --timeout-keep-alive 0 || exit 1
read -r n hdr shdr < <(keepalive_run)
[ "$n" -gt 1 ] && [ "$hdr" = close ] \
    && pass "--timeout-keep-alive 0: every reply closes ($n sockets)" \
    || fail "--timeout-keep-alive 0: $n connections, $hdr"
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=

# 7b. KV block events (ROADMAP 3.17, 3.25): with --kv-events and --parallel 2
#     a subscriber on GET /v1/kv_events sees BlockStored events in vLLM's
#     shape for a request's prompt blocks, chained by parent hash and
#     naming the request's session_id (from the body, or X-Session-ID);
#     GET /v1/kv_blocks lists the same blocks as of the stream's sequence;
#     resuming from a sequence (?since=) replays only what came after it;
#     clearing the prompt cache is an AllBlocksCleared event; without
#     --kv-events both routes are 404.
start_server --parallel 2 --kv-events || exit 1
python3 - "$PORT" > "$TMP/kv.out" 2>&1 <<'PY'
import http.client, json, sys, threading, time
port = int(sys.argv[1])
got, lines = [], []
def listen():
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request("GET", "/v1/kv_events")
    r = c.getresponse()
    while True:
        line = r.fp.readline()
        if not line: break
        lines.append(line)
        if line.startswith(b"data: {"): got.append(json.loads(line[6:]))
        if any(e["type"] == "AllBlocksCleared" for b in got for e in b["events"]): break
t = threading.Thread(target=listen, daemon=True); t.start()
time.sleep(0.5)
def chat(content, sid=None, hdr=None):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": 4, "temperature": 0}
    if sid: body["session_id"] = sid
    h = {"Content-Type": "application/json"}
    if hdr: h["X-Session-ID"] = hdr
    c.request("POST", "/v1/chat/completions", json.dumps(body), h)
    r = c.getresponse(); r.read(); return r.status
long = "Tell me about lighthouses. " * 12
s1 = chat(long, sid="conv-A")
s2 = chat("A different question about the sea and ships. " * 6, hdr="conv-B")
time.sleep(1.0)
c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
c.request("GET", "/v1/kv_blocks"); r = c.getresponse(); snap = json.loads(r.read())
stored = [e for b in got for e in b["events"] if e["type"] == "BlockStored"]
sessions = {e["session_id"] for e in stored}
hashes = {e["block_hashes"][0] for e in stored}
chained = all(e["parent_block_hash"] is None or e["parent_block_hash"] in hashes for e in stored)
fields = {"block_hashes", "parent_block_hash", "token_ids", "block_size", "lora_id", "medium"}
shape = all(set(e) >= fields and len(e["token_ids"]) == e["block_size"] for e in stored)
held = {b[0] for eng in snap["engines"] for b in eng["blocks"]}
last = got[-1]["seq"] if got else 0
c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
c.request("GET", "/v1/kv_events?since=%d" % (last - 1), headers={"Connection": "close"})
r = c.getresponse(); r.fp.readline()
first = b""
for _ in range(6):
    l = r.fp.readline()
    if l.startswith(b"id: "): first = l; break
c.close()
# A Last-Event-ID this process never issued (ahead of the stream, as an id
# from before a restart can be) gets a gap event, then the batches kept.
c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
c.request("GET", "/v1/kv_events",
          headers={"Last-Event-ID": str(last + 1000), "Connection": "close"})
r = c.getresponse(); r.fp.readline()
ahead = []
for _ in range(8):
    l = r.fp.readline()
    if l.startswith(b"event: ") or l.startswith(b"id: "): ahead.append(l.strip().decode())
    if l.startswith(b"id: "): break
c.close()
# A Last-Event-ID inside the stream resumes after it, as ?since= does.
c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
c.request("GET", "/v1/kv_events", headers={"Last-Event-ID": str(last - 1), "Connection": "close"})
r = c.getresponse(); r.fp.readline()
lid = b""
for _ in range(6):
    l = r.fp.readline()
    if l.startswith(b"id: "): lid = l; break
c.close()
# At most 8 streams at once: a 9th gets 503 (one listener is running).
subs = []
for _ in range(7):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", "/v1/kv_events")
    r = c.getresponse(); r.fp.readline(); subs.append((c, r.status))
c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
c.request("GET", "/v1/kv_events", headers={"Connection": "close"})
ninth = c.getresponse().status; c.close()
for c, _ in subs: c.close()
cap = [st for _, st in subs] == [200] * 7 and ninth == 503
time.sleep(0.5)
# since must be a whole number, found by its own name.
codes = []
for q in ("since=-1", "since=abc", "nosince=5", "x=1&since=%d" % (last - 1)):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", "/v1/kv_events?" + q, headers={"Connection": "close"})
    r = c.getresponse(); codes.append(r.status)
    if r.status == 200 and q.startswith("x="):
        r.fp.readline()
        for _ in range(6):
            l = r.fp.readline()
            if l.startswith(b"id: "): codes.append(l.strip().decode()); break
    c.close()
c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
c.request("POST", "/v1/prompt_cache/clear", "{}", {"Content-Type": "application/json"})
cr = c.getresponse(); cr.read()
t.join(15)
cleared = any(e["type"] == "AllBlocksCleared" for b in got for e in b["events"])
ok = {
    "stored": s1 == 200 and s2 == 200 and len(stored) >= 4 and sessions >= {"conv-A", "conv-B"}
              and chained and shape,
    "snapshot": len(held) > 0 and hashes <= held and snap["seq"] >= last,
    "resume": last > 0 and first.strip().decode() == "id: %d" % last
              and lid.strip().decode() == "id: %d" % last,
    "ahead": len(ahead) >= 2 and ahead[0] == "event: gap" and ahead[-1].startswith("id: "),
    "since": codes[:3] == [400, 400, 200] and codes[3:] == [200, "id: %d" % last],
    "cap": cap,
    "cleared": cleared,
}
for k, v in ok.items(): print(k, "ok" if v else "bad")
print("detail", s1, s2, len(stored), sorted(x for x in sessions if x), chained, shape,
      len(hashes - held), snap["seq"], last, first.strip().decode(), lid.strip().decode(), ahead,
      codes, cap)
PY
kv() { awk -v k="$1" '$1 == k {print $2}' "$TMP/kv.out"; }
[ "$(kv stored)" = ok ] \
    && pass "/v1/kv_events: BlockStored events chained by parent, vLLM fields,"\
" session_id from body and X-Session-ID" \
    || fail "/v1/kv_events: $(tail -3 "$TMP/kv.out")"
[ "$(kv snapshot)" = ok ] \
    && pass "/v1/kv_blocks holds every stored block as of the stream's sequence" \
    || fail "/v1/kv_blocks: $(tail -3 "$TMP/kv.out")"
[ "$(kv resume)" = ok ] && pass "?since=N-1 and Last-Event-ID N-1 resume with batch N" \
    || fail "resume: $(grep detail "$TMP/kv.out")"
[ "$(kv ahead)" = ok ] \
    && pass "a Last-Event-ID this process never issued gets a gap event, then the batches" \
    || fail "an id ahead of the stream: $(grep detail "$TMP/kv.out")"
[ "$(kv cap)" = ok ] && pass "eight /v1/kv_events streams at once; the ninth gets 503" \
    || fail "subscriber cap: $(grep detail "$TMP/kv.out")"
[ "$(kv since)" = ok ] \
    && pass "since=-1 and since=abc are 400; nosince=5 is not since; x=1&since=N-1 is" \
    || fail "since parsing: $(grep detail "$TMP/kv.out")"
[ "$(kv cleared)" = ok ] && pass "POST /v1/prompt_cache/clear is an AllBlocksCleared event" \
    || fail "no AllBlocksCleared: $(tail -3 "$TMP/kv.out")"
kill -TERM "$SERVER_PID"; wait "$SERVER_PID"; rc=$?; SERVER_PID=
[ "$rc" = 0 ] && pass "SIGTERM with a /v1/kv_events subscriber: exits 0" \
    || fail "SIGTERM with a subscriber: exit $rc"
drained "SIGTERM with a /v1/kv_events subscriber"
# 7c. The same stream with --parallel 1 (no paged pool: the engine's own
#     KV and its prompt snapshots, ROADMAP 3.25): a request's prompt is
#     published as chained full blocks with its tokens, /v1/kv_blocks holds
#     each of them once, a second prompt removes no block the snapshots
#     still hold, and clearing the cache is AllBlocksCleared.
start_server --parallel 1 --kv-events || exit 1
python3 - "$PORT" > "$TMP/kv1.out" 2>&1 <<'PY'
import http.client, json, sys, threading, time
port = int(sys.argv[1])
got = []
def listen():
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=60)
    c.request("GET", "/v1/kv_events")
    r = c.getresponse()
    while True:
        line = r.fp.readline()
        if not line: break
        if line.startswith(b"data: {"): got.append(json.loads(line[6:]))
        if any(e["type"] == "AllBlocksCleared" for b in got for e in b["events"]): break
t = threading.Thread(target=listen, daemon=True); t.start()
time.sleep(0.5)
def chat(content):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": 4, "temperature": 0}
    c.request("POST", "/v1/chat/completions", json.dumps(body),
              {"Content-Type": "application/json"})
    r = c.getresponse(); r.read(); return r.status
def snapshot():
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", "/v1/kv_blocks"); return json.loads(c.getresponse().read())
s1 = chat("Tell me about lighthouses. " * 12)
time.sleep(0.5)
first = [e for b in got for e in b["events"] if e["type"] == "BlockStored"]
snap1 = snapshot()
s2 = chat("A different question about the sea and ships. " * 6)
time.sleep(0.5)
evs = [e for b in got for e in b["events"]]
stored = [e for e in evs if e["type"] == "BlockStored"]
removed = {e["block_hashes"][0] for e in evs if e["type"] == "BlockRemoved"}
hashes = {e["block_hashes"][0] for e in stored}
snap2 = snapshot()
held = [b[0] for eng in snap2["engines"] for b in eng["blocks"]]
c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
c.request("POST", "/v1/prompt_cache/clear", "{}", {"Content-Type": "application/json"})
c.getresponse().read()
t.join(15)
first_h = {e["block_hashes"][0] for e in first}
ok = {
    "stored": s1 == 200 and len(first) >= 4
              and all(len(e["token_ids"]) == e["block_size"] for e in first)
              and all(e["medium"] == "CPU" for e in first)
              and all(e["parent_block_hash"] in hashes | {None} for e in stored)
              and first[0]["parent_block_hash"] is None,
    "snapshot": {b[0] for eng in snap1["engines"] for b in eng["blocks"]} == first_h,
    "second": s2 == 200 and len(held) == len(set(held)) and set(held) == hashes - removed,
    "kept": not (first_h & removed),
    "cleared": any(e["type"] == "AllBlocksCleared" for b in got for e in b["events"]),
}
for k, v in ok.items(): print(k, "ok" if v else "bad")
print("detail", s1, s2, len(first), len(stored), len(removed), len(held), len(set(held)))
PY
kv1() { awk -v k="$1" '$1 == k {print $2}' "$TMP/kv1.out"; }
[ "$(kv1 stored)" = ok ] && [ "$(kv1 snapshot)" = ok ] \
    && pass "--parallel 1 --kv-events: the prompt's full blocks are stored, chained, medium CPU,"\
" and /v1/kv_blocks holds them" \
    || fail "--parallel 1 kv events: $(tail -5 "$TMP/kv1.out")"
if [ "$(kv1 second)" != ok ]; then
    fail "--parallel 1 second prompt: $(grep detail "$TMP/kv1.out")"
elif [ "$(kv1 kept)" = ok ]; then
    pass "--parallel 1: a second prompt keeps the snapshot's blocks; each is held once"
else
    fail "--parallel 1 second prompt removed the snapshot's blocks: $(grep detail "$TMP/kv1.out")"
fi
[ "$(kv1 cleared)" = ok ] && pass "--parallel 1: clearing the cache is AllBlocksCleared" \
    || fail "--parallel 1 clear: $(grep detail "$TMP/kv1.out")"
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
start_server || exit 1
[ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/v1/kv_events")" = 404 ] \
    && [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/v1/kv_blocks")" = 404 ] \
    && pass "without --kv-events both routes are 404" \
    || fail "KV event routes answer without --kv-events"
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=

# 8. --host: off loopback without --api-key the start is refused; IPv6
#    loopback serves; a LAN address with a key serves it and wants the key.
#    Each spelling of an address reachable from elsewhere counts: the any
#    addresses, and "0127.0.0.1", which the resolver reads as octal
#    (87.0.0.1); and a host from the config file goes the same way.
for h in 0.0.0.0 :: '[::]' 0127.0.0.1; do
    timeout 60 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
        --host "$h" > "$TMP/host.log" 2>&1
    rc=$?   # 124 when it started and served instead
    [ "$rc" != 0 ] && [ "$rc" != 124 ] && grep -q -- "--api-key" "$TMP/host.log" \
        && pass "--host $h without --api-key is refused (exit $rc)" \
        || fail "--host $h without a key: exit $rc"
done
printf 'host = "0.0.0.0"\n' > "$TMP/host.toml"
DAVROS_CONFIG="$TMP/host.toml" timeout 60 $BIN --model "$MODEL" --port "$PORT" --server \
    --web-ui off --no-update-check > "$TMP/host.log" 2>&1
rc=$?
[ "$rc" != 0 ] && [ "$rc" != 124 ] && grep -q -- "--api-key" "$TMP/host.log" \
    && pass "host = 0.0.0.0 in the config file without a key is refused (exit $rc)" \
    || fail "config-file host without a key: exit $rc"
$BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check --host ::1 \
    > "$TMP/server.log" 2>&1 &
SERVER_PID=$!
code=000
for _ in $(seq 1 240); do
    code=$(curl -s -o /dev/null -w '%{http_code}' "http://[::1]:$PORT/health" 2>/dev/null) \
        && [ "$code" = 200 ] && break
    sleep 0.5
done
v4=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/health" 2>/dev/null)
[ "$code" = 200 ] && [ "$v4" != 200 ] && grep -q "http://\[::1\]:$PORT" "$TMP/server.log" \
    && pass "--host ::1: IPv6 loopback serves, IPv4 does not, the banner says [::1]" \
    || fail "--host ::1: v6 $code, v4 $v4"
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
LAN=$(ip -4 -o addr show scope global 2>/dev/null | awk '{sub("/.*", "", $4); print $4; exit}')
if [ -n "$LAN" ]; then
    $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check --host "$LAN" \
        --api-key k1 > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "http://$LAN:$PORT/health" 2>/dev/null && break
        sleep 0.5
    done
    no=$(curl -s -o /dev/null -w '%{http_code}' "http://$LAN:$PORT/v1/models")
    yes=$(curl -s -o /dev/null -w '%{http_code}' -H "Authorization: Bearer k1" \
        "http://$LAN:$PORT/v1/models")
    host=$(curl -s -H "Authorization: Bearer k1" "http://$LAN:$PORT/v1/config" \
        | python3 -c 'import json,sys; print(json.load(sys.stdin)["features"]["host"])')
    [ "$no" = 401 ] && [ "$yes" = 200 ] && [ "$host" = "$LAN" ] \
        && grep -q "without --tls-cert" "$TMP/server.log" \
        && pass "--host $LAN --api-key: 401 without the key, 200 with it, /v1/config host,"\
" a clear-text warning" \
        || fail "--host $LAN: $no/$yes host '$host'"
    kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
else
    echo "  [SKIP] no global IPv4 address for --host"
fi

echo
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
