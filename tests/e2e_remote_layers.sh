#!/usr/bin/env bash
# tests/e2e_remote_layers.sh — Phase 28 layer split over the tensor RPC: a
# --rpc-worker serves the upper half of the layers and a --remote-layers
# coordinator runs the rest.
#   - the split answers the golden prompt ("Paris");
#   - --remote-wire f16 and q8 (2026-12-02): the activations cross as halves
#     or 8-bit blocks; the greedy golden answer stays Paris, f16's and
#     f32's texts agree up to the shorter one's end, and an unknown
#     format is refused;
#   - prompt rows per frame (FORWARD_ROWS, 2026-12-03): a long prompt goes
#     as several batched frames and gives the greedy text of one-row frames
#     (a worker without them) and of the run without the plan; after a
#     worker dropped an idle coordinator, one row reconnects and the rest
#     of the prompt goes by frames again;
#   - the worker killed with SIGKILL mid-run: --perplexity prints no result
#     and exits 1, a generation exits 1, and the transport error has a
#     message (2026-11-13: both exited 0, the PPL came from stale logits, and
#     the error printed as "(null)"; found by the libcmc evaluation);
#   - a server whose worker died answers 500, not 400 "prompt does not fit";
#   - the libxtc worker (2026-11-14): serves a second run after the first
#     disconnected; refuses a second coordinator while one is served; drops a
#     coordinator that went silent past --client-timeout and serves the next;
#     SIGTERM drains it and it exits 0; a coordinator stopped (SIGSTOP) or
#     lost without a FIN (nft drop in a network namespace) is dropped by
#     --client-timeout or TCP keepalive, and one whose ACKs of a reply are
#     lost by the TCP user timeout, and the next coordinator's start-up
#     connect retries past "Busy" within --remote-retry-s (2026-11-25), also
#     when that window ends as the worker's --client-timeout frees it, and by
#     default for longer than the worker's default --client-timeout
#     (2026-11-26);
#   - the REPL and its /agent loop stop on a dead worker and exit 1, and
#     --memory-db is refused with --remote-layers (2026-11-15: they kept
#     sampling the last good logits), and so is a server's --device vulkan
#     (2026-11-16: the model went to the GPU unused);
#   - recovery (--remote-retry-s, 2026-11-15): a worker killed mid-run and
#     started again 1 s later on the same port is reconnected and replayed;
#     a greedy generation and --perplexity give what an uninterrupted run
#     gives; a worker that never comes back fails the run after the window.
#     The failure checks above run with --remote-retry-s 0. A hung worker
#     (SIGSTOP) is caught by the FORWARD deadline (--client-timeout), and at
#     start-up by --remote-retry-s, which bounds the first attempt too
#     (2026-11-26: it waited for good);
#   - --isolate-engine: the coordinator's stages run in the engine process,
#     and after an engine-process crash the next one reconnects (Paris).
# Usage: tests/e2e_remote_layers.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_remote_layers.sh <model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT=$((25000 + $$ % 10000))
TMP=$(mktemp -d)
n_pass=0; n_fail=0; n_skip=0
pass() { echo "  [PASS] $*"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $*"; n_fail=$((n_fail + 1)); }
skip() { echo "  [SKIP] $1"; n_skip=$((n_skip + 1)); }
WORKER_PID=; SERVER_PID=
cleanup() { [ -n "$WORKER_PID" ] && kill -9 "$WORKER_PID" 2>/dev/null
            [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT

n_layers=$($BIN --model "$MODEL" --plan-layers 1,1 --no-update-check 2>/dev/null |
           sed -n 's/^Layer plan for \([0-9]*\) layers.*/\1/p')
[ -n "$n_layers" ] || { echo "cannot read the layer count"; exit 1; }
half=$((n_layers / 2))
COMMON=(--model "$MODEL" --threads 2 --no-update-check)
REMOTE=(--remote-layers "127.0.0.1:$PORT@$half-$n_layers")
REMOTE0=("${REMOTE[@]}" --remote-retry-s 0)

start_worker() {
    $BIN "${COMMON[@]}" --rpc-worker "$PORT" --layers "$half-$n_layers" "$@" > "$TMP/worker.log" 2>&1 &
    WORKER_PID=$!
    for _ in $(seq 1 240); do
        grep -q 'serving layers' "$TMP/worker.log" && return 0
        sleep 0.25
    done
    kill_worker   # a slow start would hold the port for the next worker
    return 1
}
kill_worker() { kill -9 "$WORKER_PID" 2>/dev/null; wait "$WORKER_PID" 2>/dev/null; WORKER_PID=; }

# Kills the worker once $1's generated text (after its "[dist] layers" line)
# has grown past $2 bytes, while the coordinator runs.  Not the file's size:
# its start-up lines alone pass 60 bytes, and where stdio flushes them at
# once (musl's smaller buffer) the worker died before the generation began.
kill_worker_after() {
    for _ in $(seq 1 600); do
        [ "$(gen_text "$1" | wc -c)" -gt "$2" ] && break
        sleep 0.1
    done
    kill_worker
}

# What a run printed after its "[dist] layers" line: the generated text
# (the banner before it shows free RAM, which differs between runs).
gen_text() { sed -n '/^\[dist\] layers/,$p' "$1" | tail -n +2; }

# SIGSTOPs process $2 once $1 holds $3 bytes of generated text. A 48-token
# decode takes under a second here: stopping the coordinator makes the kill
# land mid-run.
stop_after_text() {
    for _ in $(seq 1 3000); do
        if [ "$(gen_text "$1" | wc -c)" -ge "$3" ]; then
            kill -STOP "$2"
            return 0
        fi
        sleep 0.01
    done
    return 1
}

# The coordinator $1 is stopped: kill its worker, let it run on (it finds the
# worker gone and reconnects with backoff), and start a new worker 1 s later
# unless $2 is "never".
replace_worker() {
    kill_worker
    kill -CONT "$1"
    [ "${2:-}" = never ] && return 0
    sleep 1
    start_worker
}

LONG=(--prompt "Tell me a long story." --max-tokens 400 --ignore-eos --temperature 0)

# Run by the keepalive case under `unshare -rn`: a private loopback and nft.
if [ -n "${E2E_RL_POWERLOSS:-}" ]; then
    ip link set lo up || exit 1
    start_worker --client-timeout 60 || { echo "worker did not start"; exit 1; }
    $BIN "${COMMON[@]}" "${REMOTE0[@]}" "${LONG[@]}" > "$TMP/lost.out" 2>&1 &
    lost_pid=$!
    stop_after_text "$TMP/lost.out" "$lost_pid" 33 || echo "(the text did not appear)"
    cport=$(ss -Htn state established "( dport = :$PORT )" | awk '{print $3}' | sed 's/.*://' | head -1)
    nft add table inet e2e && nft add chain inet e2e out '{ type filter hook output priority 0; }' &&
        nft add rule inet e2e out tcp sport "$cport" drop &&
        nft add rule inet e2e out tcp dport "$cport" drop || { echo "nft failed"; exit 1; }
    t0=$(date +%s%N)
    timeout 40 $BIN "${COMMON[@]}" "${REMOTE[@]}" --remote-retry-s 25 \
        --prompt "What is the capital of France?" --max-tokens 16 --temperature 0 \
        > "$TMP/after_lost.out" 2>&1
    rc=$?
    ms=$(( ($(date +%s%N) - t0) / 1000000 ))
    kill -9 "$lost_pid" 2>/dev/null; wait "$lost_pid" 2>/dev/null
    if [ "$rc" = 0 ] && grep -q Paris "$TMP/after_lost.out"; then
        echo "POWERLOSS PASS"
    else
        echo "POWERLOSS FAIL rc=$rc $(tail -c 300 "$TMP/after_lost.out")"
    fi
    echo "served after $ms ms"
    # The reply is delivered but no ACK reaches the worker (nft drops the
    # coordinator's pure ACKs): keepalive sends no probe while data is
    # unacknowledged, so only TCP_USER_TIMEOUT frees the slot, in about
    # 10 s (review F4, 2026-11-26: the power-loss case above passes
    # without it). A fake coordinator sends one FORWARD and polls the slot.
    python3 - "$PORT" <<'PY'
import socket, struct, subprocess, sys, time
MAGIC = 0x31545644
port = int(sys.argv[1])

def frame(t, payload=b""):
    return struct.pack("<IIiI", MAGIC, t, 0, len(payload) // 4) + payload

def recv_n(s, n):
    b = b""
    while len(b) < n:
        c = s.recv(n - len(b))
        if not c:
            raise ConnectionError("EOF")
        b += c
    return b

def info(s):   # (frame type, INFO fields): type 1 = served, 3 = refused (Busy)
    s.sendall(frame(1))
    m, t, arg, cnt = struct.unpack("<IIiI", recv_n(s, 16))
    return t, struct.unpack("<%di" % cnt, recv_n(s, 4 * cnt))

def slot_free():
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=2) as p:
            return info(p)[0] == 1
    except OSError:
        return False

s = socket.create_connection(("127.0.0.1", port))
dim = info(s)[1][1]
cport = s.getsockname()[1]
for r in ("add table inet e2eack", "add chain inet e2eack out { type filter hook output priority 0; }",
          "add rule inet e2eack out tcp sport %d ip length le 64 drop" % cport):
    subprocess.run(["nft"] + r.split(), check=True)
t0 = time.time()
s.sendall(frame(2, struct.pack("<%df" % (dim + 1), *([0.01] * dim + [0.0]))))
while time.time() - t0 < 20 and not slot_free():
    time.sleep(0.5)
took = time.time() - t0
print("USERTIMEOUT %s: slot free after %.1f s" % ("PASS" if took < 15 else "FAIL", took))
PY
    exit 0
fi

start_worker || { echo "worker did not start: $(cat "$TMP/worker.log")"; exit 1; }
$BIN "${COMMON[@]}" "${REMOTE[@]}" --prompt "What is the capital of France?" \
    --max-tokens 16 --temperature 0 > "$TMP/golden.out" 2>&1
rc=$?
if [ "$rc" = 0 ] && grep -q Paris "$TMP/golden.out"; then
    pass "layers $half-$n_layers on a worker: the golden prompt answers Paris"
else
    fail "split golden prompt: rc=$rc $(tail -c 300 "$TMP/golden.out")"
fi
$BIN "${COMMON[@]}" "${REMOTE[@]}" --prompt "What is the capital of France?" \
    --max-tokens 16 --temperature 0 > "$TMP/golden2.out" 2>&1
rc=$?
if [ "$rc" = 0 ] && grep -q Paris "$TMP/golden2.out"; then
    pass "the same worker serves the next coordinator"
else
    fail "second coordinator: rc=$rc $(tail -c 300 "$TMP/golden2.out")"
fi

# Narrow activations on the wire: f16 keeps the greedy text of f32 here;
# q8 (about a quarter of the bytes) still answers the golden prompt. f16's
# rounding may move where the answer ends (on arnold, AVX2, f32 stops after
# "Paris." and f16 goes on), so one text need only start with the other.
# Text on stdout only (stderr has the run's timings).
GOLDEN=(--prompt "What is the capital of France?" --max-tokens 16 --temperature 0)
for wf in f32 f16 q8; do
    $BIN "${COMMON[@]}" "${REMOTE[@]}" --remote-wire "$wf" "${GOLDEN[@]}" > "$TMP/wire_$wf.out" \
        2> "$TMP/wire_$wf.err"
    rc=$?
    if [ "$rc" = 0 ] && grep -q Paris "$TMP/wire_$wf.out"; then
        pass "--remote-wire $wf: the golden prompt answers Paris"
    else
        fail "--remote-wire $wf: rc=$rc $(tail -c 300 "$TMP/wire_$wf.err")"
    fi
done
t16=$(gen_text "$TMP/wire_f16.out") t32=$(gen_text "$TMP/wire_f32.out")
if [ -n "$t32" ] && [ -n "$t16" ] &&
   { [ "${t16#"$t32"}" != "$t16" ] || [ "${t32#"$t16"}" != "$t32" ]; }; then
    pass "--remote-wire f16: the greedy text and f32's agree up to the shorter one's end"
else
    fail "f16 text '${t16:0:80}' vs f32 '${t32:0:80}'"
fi
$BIN "${COMMON[@]}" "${REMOTE[@]}" --remote-wire bf8 --prompt x > "$TMP/wire_bad.out" 2>&1
rc=$?
if [ "$rc" != 0 ] && grep -q "remote-wire must be f32, f16 or q8" "$TMP/wire_bad.out"; then
    pass "an unknown --remote-wire is refused"
else
    fail "--remote-wire bf8: rc=$rc $(tail -c 200 "$TMP/wire_bad.out")"
fi

# Prompt rows per frame (FORWARD_ROWS, 2026-12-03): a prompt of more than
# 64 rows crosses as several frames, each stage batched; the greedy text
# equals the run without the plan and the run with a worker that takes
# one-row frames only (DAVROS_TEST_NO_ROWS, as one from before them).
LONG=(--prompt "$(printf 'The lighthouse on the northern cape has stood through many storms. %.0s' \
      $(seq 1 12))Summarise it." --max-tokens 24 --temperature 0)
$BIN "${COMMON[@]}" "${LONG[@]}" > "$TMP/long_local.out" 2> "$TMP/long_local.err"
$BIN "${COMMON[@]}" "${REMOTE[@]}" "${LONG[@]}" --log-level debug > "$TMP/long_rows.out" \
    2> "$TMP/long_rows.err"
rc=$?
kill_worker
export DAVROS_TEST_NO_ROWS=1
start_worker || { echo "worker did not restart"; exit 1; }
unset DAVROS_TEST_NO_ROWS
$BIN "${COMMON[@]}" "${REMOTE[@]}" "${LONG[@]}" --log-level debug > "$TMP/long_one.out" \
    2> "$TMP/long_one.err"
rc1=$?
kill_worker
start_worker || { echo "worker did not restart"; exit 1; }
t_local=$(cat "$TMP/long_local.out")   # the banner, then the same text
t_rows=$(gen_text "$TMP/long_rows.out") t_one=$(gen_text "$TMP/long_one.out")
frames=$(grep -o 'prefill: [0-9]* rows from position 0 in [0-9]* frames per stage: Success' \
         "$TMP/long_rows.err")
n_frames=$(echo "$frames" | sed -n 's/.* in \([0-9]*\) frames.*/\1/p')
if [ "$rc" = 0 ] && [ "$rc1" = 0 ] && [ -n "$t_rows" ] && [ "$t_rows" = "$t_one" ] &&
   ! grep -q 'prefill:' "$TMP/long_one.err" && [ "${n_frames:-0}" -ge 2 ]; then
    pass "prompt rows per frame: same greedy text as one-row frames ($frames)"
else
    fail "rows per frame: rc=$rc rc1=$rc1 '$frames' |${t_rows:0:80}| vs |${t_one:0:80}|"
fi
if [ -n "$t_rows" ] && [ "${t_local%"$t_rows"}" != "$t_local" ]; then
    pass "prompt rows per frame: the text equals the run without --remote-layers"
else
    fail "rows per frame vs local: |${t_rows:0:80}| vs |$(tail -c 200 "$TMP/long_local.out")|"
fi

# A worker that drops an idle coordinator (--client-timeout 1, then 3 s of
# silence): the next long prompt reconnects with one row and sends the rest
# by frames again, instead of one row a frame to its end (review
# w8-api8c-1 F1). The server keeps one connection for its requests.
kill_worker
start_worker --client-timeout 1 || { echo "worker did not restart"; exit 1; }
IPORT=$((PORT + 3))
$BIN "${COMMON[@]}" "${REMOTE[@]}" --server --port "$IPORT" --web-ui off --log-level debug \
    > "$TMP/idle_srv.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 240); do
    curl -s -o /dev/null "http://127.0.0.1:$IPORT/health" 2>/dev/null && break
    sleep 0.5
done
# Two different prompts, and cache_prompt off, so the second one's rows all
# run (none come from the first request's cached prefix).
ibody() {
    printf '{"prompt":"%s","max_tokens":2,"temperature":0,"cache_prompt":false}' \
        "$(printf "$1 lighthouse on the northern cape has stood through many storms. %.0s" \
           $(seq 1 12))"
}
curl -s --max-time 120 -o /dev/null -H "Content-Type: application/json" -d "$(ibody The)" \
    "http://127.0.0.1:$IPORT/v1/completions"
sleep 3
curl -s --max-time 120 -o "$TMP/idle2.json" -H "Content-Type: application/json" -d "$(ibody A)" \
    "http://127.0.0.1:$IPORT/v1/completions"
after=$(sed -n '/reconnected to/,$p' "$TMP/idle_srv.log" |
        grep -o 'prefill: [0-9]* rows from position 1 in [0-9]* frames per stage: Succ' | head -1)
af=$(echo "$after" | sed -n 's/.* in \([0-9]*\) frames.*/\1/p')
if grep -q '"choices"' "$TMP/idle2.json" && [ "${af:-0}" -ge 2 ]; then
    pass "after an idle drop: one row reconnects, the rest by frames ($after)"
else
    fail "after an idle drop: '$after' $(grep -m2 -E 'reconnected|failed at' "$TMP/idle_srv.log")"
fi
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
kill_worker
start_worker || { echo "worker did not restart"; exit 1; }

# A slow coordinator (reviews w8-api8c-2 F1, w8-api8c-3 F5/F6): pinned to
# one CPU beside busy loops, it runs a row in about 0.25 s. The same
# prompt goes once by one-row frames (a worker with DAVROS_TEST_NO_ROWS) and
# once by rows, the loops running for both. Each chunk's flight (the frame
# sent to its reply read) is what the worker waits for its next frame, or
# what its reply waits unread: every one must stay inside the worker's
# 10 s TCP user timeout (the sizing caps a frame at 5 s). The sizes: from
# the third chunk on, none (but the last, the remainder) under a quarter
# of the one before (sizing by the step's time over the wrong chunk swung
# 44 then 3), and at most a quarter as many chunks as rows (sizing by the
# average cost per row ratcheted to one row a chunk). And the rows must
# come through at least 1.2 times as fast as one-row frames. What rows buy
# is the host's: 1.8-3.6x on arnold, 1.29-1.50x on meh (an older core,
# where the per-row cost is more of each chunk). The
# weight-bound case (review w8-api8c-3 F6, where t / k sizing ratchets to
# one row) is test_tensor_rpc's test_rows_fixed_plus_per_row, with
# simulated hosts, so it does not depend on this host's speed.
if command -v taskset > /dev/null; then
    CPU=$(( $(nproc) - 1 ))
    slow_run() {   # tag [prompt]: a prompt (LONG's) on the pinned coordinator; sets $secs
        local t0 t1 prompt=${2:-${LONG[1]}}
        HOGS=()
        for _ in $(seq 1 "$HOGS_N"); do
            taskset -c "$CPU" bash -c 'while :; do :; done' & HOGS+=($!)
        done
        t0=$(date +%s%N)
        taskset -c "$CPU" $BIN --model "$MODEL" --threads 1 --no-update-check "${REMOTE[@]}" \
            --prompt "$prompt" --max-tokens 1 --temperature 0 --log-level debug \
            > "$TMP/slow-$1.out" 2> "$TMP/slow-$1.err"
        rc=$?
        t1=$(date +%s%N)
        secs=$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.1f", (b - a) / 1e9 }')
        kill "${HOGS[@]}" 2>/dev/null; wait "${HOGS[@]}" 2>/dev/null
    }
    # The speed comes from the coordinator's share of its CPU: as many busy
    # loops beside it as put its first chunk (4 rows) at 0.7 to 2.0 s, about
    # 0.25 s a row. 47 loops do that on arnold; on meh, a slower core, 47
    # made a row 1.2 s, every frame held 1-2 rows and the checks below
    # failed every run. The count halves or doubles from 47, each try on a
    # short prompt (its first chunk is the 4 rows), and stays at the third
    # try's when none lands in the band.
    HOGS_N=47
    for try in 1 2 3; do
        slow_run cal "The lighthouse on the northern cape has stood through many storms."
        c4=$(grep -m1 -oE 'chunk 4 rows at 0: [0-9.]+' "$TMP/slow-cal.err" | awk '{print $NF}')
        [ "$try" = 3 ] && break
        if awk -v t="${c4:-0}" 'BEGIN { exit !(t > 2.0) }'; then HOGS_N=$((HOGS_N / 2))
        elif awk -v t="${c4:-9}" 'BEGIN { exit !(t < 0.7) }'; then HOGS_N=$((HOGS_N * 2))
        else break; fi
    done
    kill_worker
    export DAVROS_TEST_NO_ROWS=1
    start_worker || { echo "worker did not restart"; exit 1; }
    unset DAVROS_TEST_NO_ROWS
    slow_run one; rc_one=$rc t_one=$secs
    kill_worker
    start_worker || { echo "worker did not restart"; exit 1; }
    slow_run rows; t_rows=$secs
    flights=$(grep -o 'rows at [0-9]*: flight [0-9.]*' "$TMP/slow-rows.err" | sed 's/.* //')
    # Each chunk once: the first (run alone, "...: N s; then"), then each
    # chunk's pipeline step ("...: flight").
    sizes=$(grep -oE 'chunk [0-9]+ rows at [0-9]+: ([0-9.]+ s; then|flight)' "$TMP/slow-rows.err" |
            awk '{print $2}')
    worst=$(echo "$flights" | sort -g | tail -1)
    n_ch=$(echo "$sizes" | grep -c .)
    rows=$(grep -o 'prefill: [0-9]* rows' "$TMP/slow-rows.err" | head -1 | awk '{print $2}')
    bad_drop=$(echo "$sizes" |
        awk 'NR > 2 && p > 0 && $1 * 4 < p { b++ } { p = $1 } END { print b + 0 }')
    last_drop=$(echo "$sizes" |
        awk '{ v[NR] = $1 } END { print (NR > 2 && v[NR] * 4 < v[NR - 1]) ? 1 : 0 }')
    if [ "$rc" = 0 ] && [ "$rc_one" = 0 ] &&
       grep -q 'prefill: .* Success (pipelined)' "$TMP/slow-rows.err" &&
       [ "$n_ch" -ge 4 ] && [ "$((n_ch * 4))" -le "${rows:-0}" ] &&
       [ "$((bad_drop - last_drop))" -le 0 ] &&
       awk -v w="$worst" 'BEGIN { exit !(w < 8.0) }' &&
       awk -v a="$t_rows" -v b="$t_one" 'BEGIN { exit !(a * 1.2 <= b) }'; then
        pass "a slow coordinator: $rows rows in $n_ch chunks, longest flight $worst s,\
 $t_rows s against $t_one s by one-row frames"
    else
        fail "a slow coordinator: rc=$rc/$rc_one $n_ch chunks for ${rows:-?} rows\
 (drops $bad_drop), longest flight '$worst' s, rows $t_rows s, one-row $t_one s"
        echo "    sizes: $(echo "$sizes" | tr '\n' ' ')"
    fi
else
    skip "a slow coordinator: no taskset"
fi

# A coordinator holds the worker (a long generation) while a second tries.
$BIN "${COMMON[@]}" "${REMOTE[@]}" --prompt "Tell me a long story." --max-tokens 200 \
    --ignore-eos --temperature 0 > "$TMP/hold.out" 2>&1 &
hold_pid=$!
for _ in $(seq 1 600); do grep -q 'layers .* -> ' "$TMP/hold.out" && break; sleep 0.1; done
$BIN "${COMMON[@]}" "${REMOTE0[@]}" --prompt "Hi" --max-tokens 4 > "$TMP/second.out" 2>&1
rc=$?
wait "$hold_pid"; hold_rc=$?
if [ "$rc" = 1 ] && [ "$hold_rc" = 0 ] && grep -q 'refused the connection: Busy' "$TMP/second.out"; then
    pass "a second coordinator (--remote-retry-s 0) is refused while one is served; the first finishes"
else
    fail "concurrent coordinator: second rc=$rc, first rc=$hold_rc $(tail -c 200 "$TMP/second.out")"
fi

# SIGTERM drains the worker: exit 0.
kill -TERM "$WORKER_PID"
wait "$WORKER_PID"; rc=$?; WORKER_PID=
if [ "$rc" = 0 ]; then pass "SIGTERM: the worker drains and exits 0"; else fail "SIGTERM: rc=$rc"; fi

# A coordinator that connects and goes silent is dropped after --client-timeout.
start_worker --client-timeout 1 || { echo "worker did not restart"; exit 1; }
python3 - "$PORT" <<'PY' &
import socket, sys, time
s = socket.create_connection(("127.0.0.1", int(sys.argv[1])))
time.sleep(30)
PY
silent_pid=$!
sleep 2.5
timeout 15 $BIN "${COMMON[@]}" "${REMOTE[@]}" --prompt "What is the capital of France?" \
    --max-tokens 16 --temperature 0 > "$TMP/after_silent.out" 2>&1
rc=$?
kill "$silent_pid" 2>/dev/null; wait "$silent_pid" 2>/dev/null
if [ "$rc" = 0 ] && grep -q Paris "$TMP/after_silent.out"; then
    pass "a silent coordinator is dropped after --client-timeout; the next is served"
else
    fail "after a silent coordinator: rc=$rc $(tail -c 300 "$TMP/after_silent.out")"
fi

# A coordinator that stops answering mid-run (SIGSTOP) holds the worker
# until --client-timeout (1 s here) drops it; a new coordinator's start-up
# connect, refused "Busy" meanwhile, retries within --remote-retry-s and is
# served (libcmc finding F1, 2026-11-25: it exited 1 at once).
$BIN "${COMMON[@]}" "${REMOTE0[@]}" "${LONG[@]}" > "$TMP/stopped.out" 2>&1 &
stopped_pid=$!
stop_after_text "$TMP/stopped.out" "$stopped_pid" 33 || echo "  (the text did not appear)"
timeout 30 $BIN "${COMMON[@]}" "${REMOTE[@]}" --prompt "What is the capital of France?" \
    --max-tokens 16 --temperature 0 > "$TMP/after_stopped.out" 2>&1
rc=$?
kill -9 "$stopped_pid" 2>/dev/null; wait "$stopped_pid" 2>/dev/null
if [ "$rc" = 0 ] && grep -q Paris "$TMP/after_stopped.out" &&
   grep -q 'Busy serving another client; retrying for up to 35 s' "$TMP/after_stopped.out"; then
    pass "a stopped coordinator: the next one retries past Busy (35 s by default) and is served"
else
    fail "after a stopped coordinator: rc=$rc $(tail -c 300 "$TMP/after_stopped.out")"
fi
# The tie: the worker's --client-timeout frees the slot as the next
# coordinator's --remote-retry-s ends, both 3 s. Its last attempt starts at
# the deadline and still gets time to connect (review F1, 2026-11-26: that
# attempt failed at once, and the coordinator exited 1 after 3.1 s).
kill_worker
start_worker --client-timeout 3 || { echo "worker did not restart"; exit 1; }
$BIN "${COMMON[@]}" "${REMOTE0[@]}" "${LONG[@]}" > "$TMP/tie1.out" 2>&1 &
stopped_pid=$!
stop_after_text "$TMP/tie1.out" "$stopped_pid" 33 || echo "  (the text did not appear)"
t0=$(date +%s%N)
timeout 30 $BIN "${COMMON[@]}" "${REMOTE[@]}" --remote-retry-s 3 \
    --prompt "What is the capital of France?" --max-tokens 16 --temperature 0 \
    > "$TMP/tie2.out" 2>&1
rc=$?
ms=$(( ($(date +%s%N) - t0) / 1000000 ))
kill -9 "$stopped_pid" 2>/dev/null; wait "$stopped_pid" 2>/dev/null
if [ "$rc" = 0 ] && grep -q Paris "$TMP/tie2.out"; then
    pass "worker --client-timeout 3, next coordinator --remote-retry-s 3: served ($ms ms)"
else
    fail "the 3 s tie: rc=$rc after $ms ms $(grep -h '\[dist\]\|Error' "$TMP/tie2.out" | tail -3)"
fi
# The same with the coordinator's host gone (no FIN, no ACK: power loss), in
# a network namespace where nft drops its connection: TCP keepalive frees
# the slot in about 10 s although --client-timeout is 60. Where unprivileged
# user namespaces are blocked (Ubuntu 24.04's AppArmor), passwordless sudo
# makes the namespace and setpriv runs the case as this user with only
# CAP_NET_ADMIN (HOME kept: without it davros starts first-run calibration).
NS=()
if unshare -rn true 2>/dev/null; then
    NS=(unshare -rn)
elif sudo -n true 2>/dev/null && command -v setpriv > /dev/null; then
    NS=(sudo -n env HOME="$HOME" USER="$USER" PATH="$PATH" TMPDIR="${TMPDIR:-/tmp}" unshare -n
        setpriv --reuid="$(id -u)" --regid="$(id -g)" --init-groups
        --inh-caps=+net_admin --ambient-caps=+net_admin)
fi
if [ ${#NS[@]} -gt 0 ] && command -v nft > /dev/null && command -v ss > /dev/null; then
    out=$("${NS[@]}" env E2E_RL_POWERLOSS=1 bash "$0" "$MODEL" 2>&1)
    if echo "$out" | grep -q '^POWERLOSS PASS'; then
        pass "a coordinator lost without a FIN: keepalive frees the worker ($(echo "$out" | grep '^served after'))"
    else
        fail "coordinator lost without a FIN: $(echo "$out" | grep -v '^USERTIMEOUT' | tail -c 400)"
    fi
    if echo "$out" | grep -q '^USERTIMEOUT PASS'; then
        pass "a reply whose ACKs are lost: the user timeout frees the worker ($(echo "$out" | grep -o 'slot free.*'))"
    else
        fail "ACKs of a reply lost: $(echo "$out" | grep '^USERTIMEOUT' || echo "$out" | tail -c 400)"
    fi
else
    skip "keepalive case: needs unshare -rn (or sudo -n and setpriv), nft and ss"
    skip "user-timeout case: the same"
fi

# Perplexity: kill the worker after the second chunk.
python3 -c 'print(" ".join(["The quick brown fox jumps over the lazy dog."] * 400))' > "$TMP/text.txt"
$BIN "${COMMON[@]}" "${REMOTE0[@]}" --perplexity "$TMP/text.txt" --ppl-ctx 64 --ppl-chunks 200 \
    > "$TMP/ppl.out" 2> "$TMP/ppl.err" &
ppl_pid=$!
for _ in $(seq 1 600); do grep -q '\[2\]' "$TMP/ppl.out" && break; sleep 0.1; done
kill_worker
wait "$ppl_pid"; rc=$?
if [ "$rc" = 1 ] && ! grep -q 'Final estimate' "$TMP/ppl.out" && grep -q 'worker failed' "$TMP/ppl.err"; then
    pass "worker killed during --perplexity: no result, exit 1"
else
    fail "perplexity after a worker failure: rc=$rc $(tail -c 300 "$TMP/ppl.out") $(tail -c 300 "$TMP/ppl.err")"
fi
if grep -q '(null)' "$TMP/ppl.err"; then
    fail "the transport error prints as (null): $(grep -m1 '(null)' "$TMP/ppl.err")"
else
    pass "the transport error has a message: $(grep -m1 '\[dist\]' "$TMP/ppl.err")"
fi

# Generation: kill the worker once some text is out.
start_worker || { echo "worker did not restart"; exit 1; }
$BIN "${COMMON[@]}" "${REMOTE0[@]}" --prompt "Tell me a long story." --max-tokens 400 \
    --ignore-eos --temperature 0 > "$TMP/gen.out" 2> "$TMP/gen.err" &
gen_pid=$!
kill_worker_after "$TMP/gen.out" 60
wait "$gen_pid"; rc=$?
if [ "$rc" = 1 ] && grep -q 'generation failed' "$TMP/gen.err"; then
    pass "worker killed during a generation: exit 1"
else
    fail "generation after a worker failure: rc=$rc $(tail -c 300 "$TMP/gen.err")"
fi

# REPL: the worker dies between two lines; the /agent line must not run on stale logits.
start_worker || { echo "worker did not restart"; exit 1; }
mkfifo "$TMP/repl.in"
$BIN "${COMMON[@]}" "${REMOTE0[@]}" --max-tokens 8 --temperature 0 < "$TMP/repl.in" > "$TMP/repl.out" 2>&1 &
repl_pid=$!
exec 7> "$TMP/repl.in"
echo "Hi" >&7
# The first reply's end: its "[gen] N tok/s" line (not the banner's "ceiling N tok/s").
for _ in $(seq 1 600); do grep -q '^\[gen\] .*tok/s' "$TMP/repl.out" && break; sleep 0.1; done
kill_worker
echo "/agent Count to five." >&7
echo "/quit" >&7
exec 7>&-
wait "$repl_pid"; rc=$?
if [ "$rc" = 1 ] && grep -q 'worker failed' "$TMP/repl.out"; then
    pass "REPL /agent after a worker failure: stops, exit 1"
else
    fail "REPL after a worker failure: rc=$rc $(tail -c 300 "$TMP/repl.out")"
fi

start_worker || { echo "worker did not restart"; exit 1; }
$BIN "${COMMON[@]}" "${REMOTE[@]}" --memory-db "$TMP/mem.db" --prompt "Hi" --max-tokens 4 \
    > "$TMP/rag.out" 2>&1
rc=$?
if [ "$rc" = 1 ] && grep -q -- '--memory-db cannot be combined with --remote-layers' "$TMP/rag.out"; then
    pass "--memory-db with --remote-layers: refused"
else
    fail "--memory-db with --remote-layers: rc=$rc $(tail -c 300 "$TMP/rag.out")"
fi
timeout 60 $BIN "${COMMON[@]}" "${REMOTE[@]}" --server --port $((PORT + 2)) --web-ui off \
    --device vulkan > "$TMP/dev.out" 2>&1
rc=$?
if [ "$rc" = 1 ] && grep -q -- '--device vulkan cannot be combined with --remote-layers' "$TMP/dev.out"; then
    pass "--device vulkan with --remote-layers: refused"
else
    fail "--device vulkan with --remote-layers: rc=$rc $(tail -c 300 "$TMP/dev.out")"
fi
kill_worker

# Recovery: reference runs first, uninterrupted.
start_worker || { echo "worker did not restart"; exit 1; }
GEN=(--prompt "Tell me a long story." --max-tokens 48 --ignore-eos --temperature 0)
PPL=(--perplexity "$TMP/text.txt" --ppl-ctx 64 --ppl-chunks 6)
$BIN "${COMMON[@]}" "${REMOTE[@]}" "${GEN[@]}" > "$TMP/ref.out" 2> "$TMP/ref.err"
ref_rc=$?
$BIN "${COMMON[@]}" "${REMOTE[@]}" "${PPL[@]}" > "$TMP/pref.out" 2> "$TMP/pref.err"
pref_rc=$?
ref_ppl=$(grep -o 'PPL = [0-9.]*' "$TMP/pref.out")

# Generation: the worker is killed after about 8 generated tokens.
$BIN "${COMMON[@]}" "${REMOTE[@]}" --remote-retry-s 20 "${GEN[@]}" > "$TMP/rec.out" 2> "$TMP/rec.err" &
rec_pid=$!
stop_after_text "$TMP/rec.out" "$rec_pid" 33 || echo "  (the text did not appear)"
replace_worker "$rec_pid" || { echo "worker did not restart"; exit 1; }
wait "$rec_pid"; rc=$?
replayed=$(grep -o 'reconnected to .* replayed [0-9]* positions' "$TMP/rec.err")
if [ "$ref_rc" = 0 ] && [ "$rc" = 0 ] && [ -n "$replayed" ] &&
   [ "$(gen_text "$TMP/ref.out")" = "$(gen_text "$TMP/rec.out")" ]; then
    pass "worker restarted mid-generation: same greedy output, exit 0 ($replayed)"
else
    fail "generation recovery: rc=$rc ref_rc=$ref_rc '$replayed' $(tail -c 400 "$TMP/rec.err") |$(gen_text "$TMP/rec.out" | tail -c 200)| vs |$(gen_text "$TMP/ref.out" | tail -c 200)|"
fi
grep -h 'reconnected to' "$TMP/rec.err"

# Perplexity: the worker is killed after the second chunk.
$BIN "${COMMON[@]}" "${REMOTE[@]}" --remote-retry-s 20 "${PPL[@]}" > "$TMP/prec.out" 2> "$TMP/prec.err" &
rec_pid=$!
for _ in $(seq 1 600); do grep -q '\[2\]' "$TMP/prec.out" && break; sleep 0.05; done
sleep 0.3   # into the third chunk (one takes about 0.8 s here), so the replay has work
kill -STOP "$rec_pid"
replace_worker "$rec_pid" || { echo "worker did not restart"; exit 1; }
wait "$rec_pid"; rc=$?
rec_ppl=$(grep -o 'PPL = [0-9.]*' "$TMP/prec.out")
if [ "$pref_rc" = 0 ] && [ "$rc" = 0 ] && [ -n "$ref_ppl" ] && [ "$ref_ppl" = "$rec_ppl" ] &&
   grep -q 'replayed [0-9]* positions' "$TMP/prec.err"; then
    pass "worker restarted during --perplexity: $rec_ppl, as uninterrupted"
else
    fail "perplexity recovery: rc=$rc '$rec_ppl' vs '$ref_ppl' $(tail -c 300 "$TMP/prec.err")"
fi
grep -h 'reconnected to' "$TMP/prec.err"

# A worker that hangs (SIGSTOP: alive, the connection open, no reply), as a
# host that lost power or the network looks: the FORWARD's deadline
# (--client-timeout) counts it as lost and the coordinator reconnects to a
# fresh worker (2026-11-15 review: it waited forever).
$BIN "${COMMON[@]}" "${REMOTE[@]}" --remote-retry-s 20 --client-timeout 2 "${GEN[@]}" > "$TMP/hang.out" 2> "$TMP/hang.err" &
rec_pid=$!
for _ in $(seq 1 600); do
    [ "$(gen_text "$TMP/hang.out" | wc -c)" -gt 33 ] && break
    sleep 0.05
done
HUNG_PID=$WORKER_PID
kill -STOP "$HUNG_PID"
t0=$(date +%s%N)
# The coordinator gives up on it after 2 s; a new worker on another port
# cannot take its place (the address is fixed), so free the port: the hung
# process keeps its listening socket, so kill it once the deadline passed.
for _ in $(seq 1 100); do grep -q 'failed at position' "$TMP/hang.err" && break; sleep 0.1; done
kill -9 "$HUNG_PID" 2>/dev/null; wait "$HUNG_PID" 2>/dev/null; WORKER_PID=
start_worker || { echo "worker did not restart"; exit 1; }
wait "$rec_pid"; rc=$?
ms=$(( ($(date +%s%N) - t0) / 1000000 ))
if [ "$rc" = 0 ] && grep -q 'replayed [0-9]* positions' "$TMP/hang.err" &&
   [ "$(gen_text "$TMP/ref.out")" = "$(gen_text "$TMP/hang.out")" ]; then
    pass "a hung worker: detected by the 2 s deadline, replaced, same output ($ms ms)"
else
    fail "hung worker: rc=$rc after $ms ms $(tail -c 300 "$TMP/hang.err")"
fi

# A worker that never comes back: the run fails once the window has passed.
$BIN "${COMMON[@]}" "${REMOTE[@]}" --remote-retry-s 3 "${GEN[@]}" > "$TMP/gone.out" 2> "$TMP/gone.err" &
rec_pid=$!
stop_after_text "$TMP/gone.out" "$rec_pid" 33 || echo "  (the text did not appear)"
t0=$(date +%s%N)
replace_worker "$rec_pid" never
wait "$rec_pid"; rc=$?
ms=$(( ($(date +%s%N) - t0) / 1000000 ))
if [ "$rc" = 1 ] && grep -q 'did not come back within 3 s' "$TMP/gone.err" &&
   grep -q 'generation failed' "$TMP/gone.err" && [ "$ms" -ge 3000 ]; then
    pass "a worker that never comes back: exit 1 after the 3 s window ($ms ms)"
else
    fail "worker never back: rc=$rc after $ms ms $(tail -c 300 "$TMP/gone.err")"
fi
kill_worker

# A worker that hangs before the coordinator starts (SIGSTOP: the kernel
# still accepts the connection, nothing answers the handshake): the start-up
# gives up when --remote-retry-s runs out, and says so.
start_worker || { echo "worker did not restart"; exit 1; }
kill -STOP "$WORKER_PID"
t0=$(date +%s%N)
timeout 20 $BIN "${COMMON[@]}" "${REMOTE[@]}" --remote-retry-s 2 --prompt "Hi" --max-tokens 4 \
    > "$TMP/hung_start.out" 2>&1
rc=$?
ms=$(( ($(date +%s%N) - t0) / 1000000 ))
kill_worker
if [ "$rc" = 1 ] && [ "$ms" -lt 6000 ] && grep -q 'failed; gave up after' "$TMP/hung_start.out"; then
    pass "a hung worker at start-up: exit 1 after the 2 s window ($ms ms, $(grep -o 'gave up after [0-9.]* s' "$TMP/hung_start.out"))"
else
    fail "hung worker at start-up: rc=$rc after $ms ms (124 = still waiting at 20 s) $(grep -h '\[dist\]' "$TMP/hung_start.out" | tail -2)"
fi

# Another service on the worker's port (it answers with a text banner, as
# sshd does): named at once and not retried for the whole window.
python3 - "$PORT" "$TMP/banner.ready" <<'PY' &
import socket, sys
srv = socket.create_server(("127.0.0.1", int(sys.argv[1])))
open(sys.argv[2], "w").close()
srv.settimeout(20)
c, _ = srv.accept()
c.sendall(b"SSH-2.0-OpenSSH_9.6\r\n")
c.recv(64)
c.close()
PY
banner_pid=$!
for _ in $(seq 1 50); do [ -e "$TMP/banner.ready" ] && break; sleep 0.1; done
t0=$(date +%s%N)
timeout 20 $BIN "${COMMON[@]}" "${REMOTE[@]}" --remote-retry-s 10 --prompt "Hi" --max-tokens 4 \
    > "$TMP/banner.out" 2>&1
rc=$?
ms=$(( ($(date +%s%N) - t0) / 1000000 ))
kill "$banner_pid" 2>/dev/null; wait "$banner_pid" 2>/dev/null
if [ "$rc" = 1 ] && [ "$ms" -lt 5000 ] && grep -q 'is not a davros --rpc-worker' "$TMP/banner.out" &&
   ! grep -q 'retrying' "$TMP/banner.out"; then
    pass "another service on the port: named, not retried ($ms ms)"
else
    fail "another service on the port: rc=$rc after $ms ms $(grep -h '\[dist\]' "$TMP/banner.out" | tail -2)"
fi

# Server: the worker dies before the request.
start_worker || { echo "worker did not restart"; exit 1; }
SPORT=$((PORT + 1))
$BIN "${COMMON[@]}" "${REMOTE0[@]}" --server --port "$SPORT" --web-ui off > "$TMP/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 240); do
    curl -s -o /dev/null "http://127.0.0.1:$SPORT/health" 2>/dev/null && break
    sleep 0.5
done
if curl -s "http://127.0.0.1:$SPORT/v1/config" | grep -q '"retry_s":0,"wire":"f32"'; then
    pass "/v1/config shows the node's --remote-retry-s and --remote-wire"
else
    fail "/v1/config: no retry_s or wire: $(curl -s \
        "http://127.0.0.1:$SPORT/v1/config" | head -c 300)"
fi
kill_worker
for s in false true; do
    code=$(curl -s -o "$TMP/srv_$s.out" -w '%{http_code}' -X POST "http://127.0.0.1:$SPORT/v1/completions" \
           -H "Content-Type: application/json" -d "{\"prompt\":\"Hello\",\"max_tokens\":8,\"stream\":$s}")
    if [ "$code" = 500 ] && grep -q 'Generation failed' "$TMP/srv_$s.out"; then
        pass "server with a dead worker: 500 (stream=$s)"
    else
        fail "server with a dead worker, stream=$s: [$code] $(head -c 300 "$TMP/srv_$s.out")"
    fi
done
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=

# --isolate-engine: the coordinator's stages run in the engine process,
# which opens the worker's connection; after it crashes (DAVROS_TEST_FAULT
# =abort), the next engine process connects again and answers Paris.
start_worker || { echo "worker did not restart"; exit 1; }
IPORT2=$((PORT + 4))
DAVROS_TEST_FAULT=abort $BIN "${COMMON[@]}" "${REMOTE[@]}" --server --port "$IPORT2" --web-ui off \
    --isolate-engine > "$TMP/iso_srv.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 240); do
    curl -s -o /dev/null "http://127.0.0.1:$IPORT2/health" 2>/dev/null && break
    sleep 0.5
done
iso_ask() {   # <content>: the reply's body
    curl -s --max-time 120 -X POST "http://127.0.0.1:$IPORT2/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],
             \"max_tokens\":16,\"temperature\":0}"
}
b1=$(iso_ask "What is the capital of France?")
iso_ask "hi @@davros-crash-engine@@" > /dev/null
for _ in $(seq 1 120); do
    [ "$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$IPORT2/ready")" = 200 ] && break
    sleep 0.25
done
b2=$(iso_ask "What is the capital of France?")
rs=$(curl -s "http://127.0.0.1:$IPORT2/v1/config" | python3 -c 'import json,sys
print(json.load(sys.stdin)["features"]["isolate_engine"]["restarts"])' 2>/dev/null)
if echo "$b1" | grep -q Paris && echo "$b2" | grep -q Paris && [ "$rs" = 1 ]; then
    pass "--isolate-engine coordinator: Paris, then after an engine-process crash" \
         "the new one reconnects (Paris)"
else
    fail "--isolate-engine coordinator: before '${b1:0:120}', after '${b2:0:120}'," \
         "restarts '$rs'"
fi
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
kill_worker
echo
echo "=== $n_pass passed, $n_fail failed$([ "$n_skip" -gt 0 ] && echo ", $n_skip skipped") ==="
[ "$n_fail" = 0 ]
