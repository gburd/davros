#!/usr/bin/env bash
# tests/e2e_kv_disk.sh — disk KV checkpoints (--kv-disk-dir, ROADMAP 3.15):
#   - a server writes a checkpoint for a long prompt; a NEW server on the same
#     directory answers the same request with the prompt's KV loaded from disk
#     (TTFT drops) and the same reply;
#   - the next turn of that conversation reuses its token prefix in a third
#     server, with the reply a cold server gives, also when the assistant
#     text starts with "\n\n" (BPE merges it with the template's "\n" across
#     the end of the first prompt);
#   - with --parallel 4 (the paged pool) the restarted server loads it too;
#   - with --parallel 2 and a read made 1.5 s slow, another request's
#     stream keeps its pace while the checkpoint loads (the read is off the
#     device thread);
#   - 8 loads at once hold at most the reads' cap of read buffers (peak RSS);
#   - a corrupt and a wrong-ABI file are removed at startup; the rest load;
#   - two servers on one directory at once: one loads the other's checkpoint;
#   - --kv-disk-mb holds the directory under its budget;
#   - after the engine proc crashes and restarts in the same server (its
#     in-memory caches reset), the prompt loads from disk again;
#   - a checkpoint is loaded only under its own cache_salt, and two model
#     files of one name and shape never load each other's;
#   - a --device server writes them from the parts and loads them back into
#     them (whole on the GPU, and split with the CPU), in the parts' own KV
#     type (F16 whole on the GPU, F32 beside a CPU part); a CPU server loads
#     none; with a device list (cpu,<device>), a request queued behind a
#     cold prompt is answered (row 3-162).
#   - with --parallel 4 the shutdown checkpoint holds the reply's positions
#     too (the block cache's sequences), not only the prompt's; one request
#     at a time, the snapshot store's conversations are written at shutdown;
#   - with a small --prompt-cache-mb, a conversation the block cache evicts is on
#     disk with its reply, and its next turn after a restart loads it;
#   - a FIFO, a directory and symlinks named *.dvkv in the directory are
#     skipped: the server answers, loads its checkpoint, writes through no
#     link, and SIGTERM ends it.
#   - with E2E_KV_HF, a Hugging Face directory and the GGUF never load each
#     other's checkpoints.
#   - --kv-events: the checkpoints a new server finds are in /v1/kv_blocks'
#     "storage", and a new checkpoint is stored in the stream with medium
#     "STORAGE" as the chained full blocks the paged cache hashes, the same
#     hashes as the in-memory copy.
# Usage: tests/e2e_kv_disk.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_kv_disk.sh <model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8099}"
PORT2=$((PORT + 1))
TMP=$(mktemp -d)
DIR="$TMP/kv"
n_pass=0
n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
PIDS=""
cleanup() {
    for p in $PIDS; do kill -9 "$p" 2>/dev/null; done
    find "$TMP" -mindepth 1 -delete 2>/dev/null
    rmdir "$TMP" 2>/dev/null
}
trap cleanup EXIT

# start <port> <log> [flags...]: a server on DIR; its pid in $SPID.
start() {
    local port=$1 log=$2
    shift 2
    timeout 600 "$BIN" --model "$MODEL" --port "$port" --server --web-ui off --no-update-check \
        --threads 4 --kv-disk-dir "$DIR" "$@" >"$log" 2>&1 &
    SPID=$!
    PIDS="$PIDS $SPID"
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "http://127.0.0.1:$port/health" 2>/dev/null && return 0
        sleep 0.5
    done
    fail "server on $port did not start"
    stop "$SPID"   # a slow start would hold the port for the next server
    return 1
}
stop() {
    kill -TERM "$1" 2>/dev/null
    wait "$1" 2>/dev/null
}

# chat <port> <turns>: one greedy streamed request; prints "ttft_ms sha".
chat() {
    python3 - "$1" "$2" <<'PY'
import hashlib, json, os, sys, time, urllib.request
port, turns = sys.argv[1], int(sys.argv[2])
SYSTEM = "You are a careful assistant. " + " ".join(
    f"Rule {i}: answer precisely and briefly." for i in range(60))
msgs = [{"role": "system", "content": SYSTEM},
        {"role": "user", "content": "Explain what a CPU cache is."}]
if turns == 2:
    reply = os.environ.get("CHAT_ASSIST", "A CPU cache is a small fast memory next to the cores.")
    msgs += [{"role": "assistant", "content": reply.replace("\\n", "\n")},
             {"role": "user", "content": "Why is it faster than RAM?"}]
req = {"messages": msgs, "temperature": 0, "max_tokens": 24, "stream": True}
if os.environ.get("CHAT_SALT"):
    req["cache_salt"] = os.environ["CHAT_SALT"]
body = json.dumps(req).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                             {"Content-Type": "application/json"})
t0 = time.time()
ttft = None
text = ""
with urllib.request.urlopen(req) as r:
    for line in r:
        line = line.decode().strip()
        if not line.startswith("data: ") or line == "data: [DONE]":
            continue
        for c in json.loads(line[6:]).get("choices", []):
            piece = c.get("delta", {}).get("content")
            if piece:
                if ttft is None:
                    ttft = time.time() - t0
                text += piece
print(int((ttft or 0) * 1000), hashlib.sha1(text.encode()).hexdigest()[:12])
PY
}
# disk <port> <field>: a counter from /v1/prompt_cache "disk".
disk() {
    curl -s "http://127.0.0.1:$1/v1/prompt_cache" |
        python3 -c "import json,sys; print(json.load(sys.stdin)['disk']['$2'])"
}
# wait_disk <port> <field> <min>: prints the counter once it reaches min,
# or its value after 10 s. The reply comes before the store's writer child
# has written the checkpoint, so a count read at once can still be 0.
wait_disk() {
    local v
    for _ in $(seq 1 100); do
        v=$(disk "$1" "$2")
        [ "${v:-0}" -ge "$3" ] && break
        sleep 0.1
    done
    echo "$v"
}
clear_dir() { find "$DIR" -mindepth 1 -delete 2>/dev/null; }

# 1. Cold server: the first request computes the prompt and writes a checkpoint.
start "$PORT" "$TMP/a.log" || exit 1
read -r cold_ms cold_sha < <(chat "$PORT" 1)
curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c \
    "import json,sys; f=json.load(sys.stdin)['features']; sys.exit(0 if f['kv_disk'] and f['kv_disk_mb']==4096 else 1)" &&
    pass "/v1/config reports kv_disk and kv_disk_mb 4096" || fail "/v1/config features.kv_disk"
w=$(wait_disk "$PORT" writes 1)
[ "$w" -ge 1 ] && pass "a cold prompt writes a checkpoint (writes=$w)" || fail "no checkpoint written ($w)"
stop "$SPID"
nf=$(find "$DIR" -name '*.dvkv' | wc -l)
[ "$nf" -ge 1 ] && pass "the checkpoint is on disk after shutdown ($nf files)" || fail "no files in $DIR"

# 2. A new server: the same request loads the prompt's KV from disk.
start "$PORT" "$TMP/b.log" || exit 1
read -r warm_ms warm_sha < <(chat "$PORT" 1)
lt=$(disk "$PORT" loaded_tokens)
[ "$lt" -ge 400 ] && pass "a restarted server loads the prompt from disk ($lt tokens)" || fail "loaded_tokens=$lt"
[ "$warm_sha" = "$cold_sha" ] && pass "the reply is identical ($warm_sha)" || fail "reply differs: $cold_sha vs $warm_sha"
[ "$warm_ms" -lt "$cold_ms" ] && pass "TTFT drops: ${cold_ms} ms cold, ${warm_ms} ms from disk" ||
    fail "TTFT ${cold_ms} ms cold, ${warm_ms} ms from disk"
# The same prompt adds nothing to the checkpoint it loaded: the store
# (which decides, not the engine) writes no second one.
w2=$(disk "$PORT" writes)
[ "$w2" = 0 ] && pass "a prompt the store already holds is not written again" ||
    fail "the store wrote $w2 checkpoints for a prompt it held"
stop "$SPID"

# 3. The next turn in a third server, against the reply of a server that
# reuses nothing; then the same with an assistant turn that starts "\n\n".
for assist in "A CPU cache is a small fast memory next to the cores." '\n\nA cache is small.'; do
    export CHAT_ASSIST="$assist"
    start "$PORT" "$TMP/c.log" || exit 1
    read -r _ t2_sha < <(chat "$PORT" 2)
    lt=$(disk "$PORT" loaded_tokens)
    stop "$SPID"
    start "$PORT" "$TMP/c2.log" --prompt-cache off || exit 1
    read -r _ t2_ref < <(chat "$PORT" 2)
    stop "$SPID"
    [ "$lt" -ge 400 ] && [ "$t2_sha" = "$t2_ref" ] &&
        pass "the next turn (assistant '$assist') loads $lt tokens, reply equals a cold one ($t2_sha)" ||
        fail "turn 2 (assistant '$assist'): loaded $lt, $t2_sha vs $t2_ref"
done
unset CHAT_ASSIST

# 4. --parallel 4 (paged pool) after a restart.
start "$PORT" "$TMP/d.log" --parallel 4 || exit 1
read -r _ p_sha < <(chat "$PORT" 1)
lt=$(disk "$PORT" loaded_tokens)
[ "$lt" -ge 400 ] && [ "$p_sha" = "$cold_sha" ] && pass "--parallel 4 loads it into pool blocks, same reply ($lt tokens)" ||
    fail "--parallel: loaded=$lt sha=$p_sha"
stop "$SPID"

# slow_load <port>: a greedy stream that runs from before a load (one chat of
# the 1-turn prompt) until after it; sets gap_ms (the stream's longest gap
# between pieces while the load ran, -1 when it did not span the load),
# slow_ms (the load's request) and slow_sha (its reply).
slow_load() {
    rm -f "$TMP/stop"
    python3 - "$1" "$TMP/stop" > "$TMP/gap.txt" 2>&1 <<'PY' &
import json, os, sys, time, urllib.request
port, stop = sys.argv[1], sys.argv[2]
req = {"messages": [{"role": "user", "content": "Count from one upward in words."}],
       "temperature": 0, "max_tokens": 4000, "ignore_eos": True, "stream": True}
r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                           json.dumps(req).encode(), {"Content-Type": "application/json"})
with urllib.request.urlopen(r, timeout=120) as resp:
    for line in resp:
        if line.startswith(b"data: {"):
            print(time.time(), flush=True)
        if os.path.exists(stop):   # the load is over: hang up (the server cancels)
            break
PY
    gpid=$!
    for _ in $(seq 1 100); do [ "$(wc -l < "$TMP/gap.txt")" -ge 5 ] && break; sleep 0.1; done
    t0=$(date +%s.%N)
    read -r _ slow_sha < <(chat "$1" 1)
    t1=$(date +%s.%N)
    touch "$TMP/stop"
    wait "$gpid"
    gap_ms=$(python3 - "$TMP/gap.txt" "$t0" "$t1" <<'PY'
import sys
ts = [float(x) for x in open(sys.argv[1]) if x.strip()]
t0, t1 = float(sys.argv[2]), float(sys.argv[3])
if len(ts) < 10 or ts[0] > t0 or ts[-1] < t1:
    print(-1)
else:
    print(int(max(b - a for a, b in zip(ts, ts[1:]) if b >= t0 and a <= t1) * 1000))
PY
)
    slow_ms=$(python3 -c "print(int(($t1 - $t0) * 1000))")
}

# 4b. --parallel 2, a slow store: while the checkpoint's read takes 1.5 s
# more (DAVROS_TEST_KV_LOAD_MS), another request's stream keeps going. The
# read runs off the device thread, so the stream, running from before the
# load until after it, has no gap near 1.5 s, and the loaded request's
# reply is still the cold one.
DAVROS_TEST_KV_LOAD_MS=1500 start "$PORT" "$TMP/d2.log" --parallel 2 || exit 1
slow_load "$PORT"
lt=$(disk "$PORT" loaded_tokens)
[ "$lt" -ge 400 ] && [ "$slow_sha" = "$cold_sha" ] && [ "$slow_ms" -ge 1500 ] &&
    [ "$gap_ms" -ge 0 ] && [ "$gap_ms" -lt 1000 ] &&
    pass "a 1.5 s read stalls no other stream (longest gap $gap_ms ms, load $slow_ms ms)" ||
    fail "slow store: loaded=$lt sha=$slow_sha load=${slow_ms}ms gap=${gap_ms}ms"
stop "$SPID"

# 4c. A burst of loads holds a bounded amount of memory: 8 concurrent requests of
# one ~1500-token prompt at --parallel 8 each read its checkpoint, and each read's
# buffer lives until its job takes a slot. With the reads' cap below one buffer
# (DAVROS_TEST_KV_READ_MB=1: one read held at a time) the server's peak RSS grows
# by at most that read and the prompt's blocks in the pool (2.25 buffers); under
# the default cap reads pile up (the store serves them one after another, so about
# 3 at once), at least half a buffer more. The replies are the cold one either way.
DIR_MAIN=$DIR
DIR="$TMP/kv4c"
mkdir -p "$DIR"
# burst <port> <n>: n concurrent requests of the prompt; prints "distinct sha".
burst() {
    python3 - "$1" "$2" <<'PY'
import hashlib, json, sys, threading, urllib.request
port, n = sys.argv[1], int(sys.argv[2])
text = "Notes. " + " ".join(f"Item {i}: keep the {i}th note short." for i in range(300))
out = [None] * n
def one(k):
    b = {"messages": [{"role": "user", "content": text}], "temperature": 0, "max_tokens": 4}
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                               json.dumps(b).encode(), {"Content-Type": "application/json"})
    out[k] = json.load(urllib.request.urlopen(r, timeout=600))["choices"][0]["message"]["content"]
th = [threading.Thread(target=one, args=(k,)) for k in range(n)]
[t.start() for t in th]
[t.join() for t in th]
print(len(set(out)), hashlib.sha1(out[0].encode()).hexdigest()[:12])
PY
}
# kb <pid> <VmRSS|VmHWM>: the server's (start's timeout's child's) resident
# and peak resident KB: /proc on Linux; ps and procstat -r (the rusage
# maximum RSS, VmHWM's counterpart) where /proc has no status file
# (FreeBSD). Empty when neither answers.
kb() {
    local p; p=$(pgrep -P "$1" | head -1)
    if [ -r "/proc/$p/status" ]; then
        awk -v k="$2:" '$1 == k { print $2 }' "/proc/$p/status"
    elif [ "$2" = VmRSS ]; then
        ps -o rss= -p "$p" 2>/dev/null | tr -d ' '
    else
        procstat -r "$p" 2>/dev/null | awk '/maximum RSS/ { print $(NF - 1) }'
    fi
}
# peak <log>: a server on the directory takes the burst of 8; prints
# "peak_growth_kb loads distinct sha". The caller sets the environment.
peak() {
    start "$PORT" "$1" --parallel 8 --ctx-size 8192 || return 1
    sleep 1
    local r0 rs hwm line
    r0=$(kb "$SPID" VmRSS)
    rs=$(burst "$PORT" 8)
    hwm=$(kb "$SPID" VmHWM)
    # No RSS reading prints "-" for the growth: the caller skips the check.
    if [ -n "$r0" ] && [ -n "$hwm" ]; then
        line="$((hwm - r0)) $(disk "$PORT" loads) $rs"
    else
        line="- $(disk "$PORT" loads) $rs"
    fi
    # Stopped before the line goes out: read returns on it, and the next
    # server must not find this one still on the port.
    stop "$SPID"
    echo "$line"
}
start "$PORT" "$TMP/r0.log" --parallel 8 --ctx-size 8192 || exit 1
read -r _ cold4c < <(burst "$PORT" 1)
stop "$SPID"
# One read's buffer is about the checkpoint file's size.
buf_kb=$(($(find "$DIR" -name '*.dvkv' -printf '%s\n' | head -1) / 1024))
read -r g_def l_def d_def s_def < <(peak "$TMP/r1.log")
read -r g_cap l_cap d_cap s_cap < <(DAVROS_TEST_KV_READ_MB=1 peak "$TMP/r2.log")
if [ "$g_def" = - ] || [ "$g_cap" = - ]; then
    echo "  (skipped: read cap: no peak RSS on this host (no /proc status, ps or procstat -r))"
else
[ "$l_def" -ge 1 ] && [ "$l_cap" -ge 1 ] && [ "$d_def" = 1 ] && [ "$d_cap" = 1 ] &&
    [ "$s_def" = "$cold4c" ] && [ "$s_cap" = "$cold4c" ] &&
    [ "$g_cap" -le $((buf_kb * 9 / 4)) ] && [ "$g_def" -ge $((g_cap + buf_kb / 2)) ] &&
    pass "8 loads at once: peak +$((g_cap / 1024)) MB capped, +$((g_def / 1024)) MB not" ||
    fail "read cap: peak +$g_cap KB capped, +$g_def KB not, a read $buf_kb KB, loads $l_cap $l_def"
fi
[ "$d_cap $s_cap $d_def $s_def" = "1 $cold4c 1 $cold4c" ] ||
    echo "  (replies: $d_cap $s_cap / $d_def $s_def)"
find "$DIR" -mindepth 1 -delete
rmdir "$DIR"
DIR=$DIR_MAIN

# 5. Corrupt and wrong-ABI files are removed; the good ones still load.
first=$(find "$DIR" -name '*.dvkv' | head -1)
cp "$first" "$DIR/00000000000000aa.dvkv"
printf '\x63\x00\x00\x00' | dd of="$DIR/00000000000000aa.dvkv" bs=1 seek=8 conv=notrunc 2>/dev/null
cp "$first" "$DIR/00000000000000bb.dvkv"
printf 'garbage' | dd of="$DIR/00000000000000bb.dvkv" bs=1 seek=100 conv=notrunc 2>/dev/null
start "$PORT" "$TMP/e.log" || exit 1
read -r _ e_sha < <(chat "$PORT" 1)
[ ! -e "$DIR/00000000000000aa.dvkv" ] && [ ! -e "$DIR/00000000000000bb.dvkv" ] &&
    pass "a wrong-ABI and a corrupt file were removed" || fail "bad files left: $(ls "$DIR")"
lt=$(disk "$PORT" loaded_tokens)
[ "$e_sha" = "$cold_sha" ] && [ "$lt" -ge 400 ] && pass "the good checkpoint still loads" ||
    fail "after the bad files: sha=$e_sha loaded=$lt"
grep -q "removed .*not a valid checkpoint" "$TMP/e.log" && pass "the removal is logged" || fail "no log line"
stop "$SPID"

# 5b. A checkpoint whose payload fails its checksum (the header is valid, so the startup
# scan keeps it): the request that finds it corrupt removes it and writes its own
# checkpoint before shutdown, so the prompt is on disk again.
clear_dir
start "$PORT" "$TMP/e1.log" || exit 1
chat "$PORT" 1 >/dev/null
stop "$SPID"
only=$(find "$DIR" -name '*.dvkv' | head -1)
python3 - "$only" <<'PY'
import struct, sys
p = sys.argv[1]
b = bytearray(open(p, "rb").read())
off = struct.unpack_from("<Q", b, 64)[0]   # the first payload chunk's offset
b[off + 1000] ^= 0xff
open(p, "wb").write(b)
PY
start "$PORT" "$TMP/e2.log" || exit 1
chat "$PORT" 1 >/dev/null
w=$(wait_disk "$PORT" writes 1)
cr=$(disk "$PORT" corrupt_removed)
[ "$cr" = 1 ] && [ "$w" -ge 1 ] &&
    pass "a request that finds its checkpoint corrupt writes a new one (writes=$w)" ||
    fail "after a corrupt checkpoint: corrupt_removed=$cr writes=$w"
stop "$SPID"

# 6. Two servers on one directory: B loads what A wrote while both run.
clear_dir
start "$PORT" "$TMP/f.log" || exit 1
A=$SPID
start "$PORT2" "$TMP/g.log" || exit 1
B=$SPID
read -r _ a_sha < <(chat "$PORT" 1)
wait_disk "$PORT" writes 1 >/dev/null   # B can load only what A's writer has written
read -r _ b_sha < <(chat "$PORT2" 1)
lt=$(disk "$PORT2" loaded_tokens)
[ "$lt" -ge 400 ] && [ "$a_sha" = "$b_sha" ] && pass "a second server on the directory loads the first's checkpoint" ||
    fail "two servers: loaded=$lt"
stop "$A"
stop "$B"
if find "$DIR" -name '.tmp-*' | grep -q .; then fail "temp files left in $DIR"; else pass "no temp files left"; fi

# 7. The budget: --kv-disk-mb 1 cannot hold a checkpoint of this prompt.
clear_dir
start "$PORT" "$TMP/h.log" --kv-disk-mb 1 || exit 1
chat "$PORT" 1 >/dev/null
used=$(disk "$PORT" bytes_used)
[ "$used" -le $((1 << 20)) ] && pass "--kv-disk-mb 1 keeps the directory within 1 MiB ($used bytes)" ||
    fail "over budget: $used bytes"
stop "$SPID"

# 8. An engine restart inside one server: the caches it resets are refilled
# from disk, not by a prefill.
clear_dir
export DAVROS_TEST_FAULT=engine DAVROS_FAULT_GUARD=1
start "$PORT" "$TMP/i.log" --metrics || exit 1
unset DAVROS_TEST_FAULT DAVROS_FAULT_GUARD
read -r _ r1_sha < <(chat "$PORT" 1)
curl -s -m 60 -o /dev/null -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Say hi. @@davros-crash-engine@@"}],"max_tokens":8,"temperature":0}'
restarted=0
for _ in $(seq 1 60); do
    curl -s -m 5 "http://127.0.0.1:$PORT/metrics" | grep -q '^davros_engine_restarts_total 1$' &&
        { restarted=1; break; }
    sleep 0.5
done
[ "$restarted" = 1 ] || fail "engine restart: davros_engine_restarts_total never reached 1"
lt0=$(disk "$PORT" loaded_tokens)
read -r _ r2_sha < <(chat "$PORT" 1)
lt1=$(disk "$PORT" loaded_tokens)
[ $((lt1 - lt0)) -ge 400 ] && [ "$r1_sha" = "$r2_sha" ] &&
    pass "after an engine restart the prompt loads from disk ($((lt1 - lt0)) tokens), same reply" ||
    fail "engine restart: loaded $lt0 -> $lt1, sha $r1_sha vs $r2_sha"
stop "$SPID"

# 9. Keys: a request under another cache_salt loads nothing, its own salt
# loads; two different files both named model.gguf (same shape: the F16
# and the Q8_0 SmolLM2) never load each other's checkpoints.
clear_dir
start "$PORT" "$TMP/s.log" || exit 1
CHAT_SALT=tenant-a chat "$PORT" 1 >/dev/null
stop "$SPID"
start "$PORT" "$TMP/s2.log" || exit 1
CHAT_SALT=tenant-b chat "$PORT" 1 >/dev/null
lb=$(disk "$PORT" loaded_tokens)
CHAT_SALT=tenant-a chat "$PORT" 1 >/dev/null
la=$(disk "$PORT" loaded_tokens)
stop "$SPID"
[ "$lb" -eq 0 ] && [ "$la" -ge 400 ] && pass "a checkpoint loads only under its cache_salt (other 0, own $la)" ||
    fail "salt: another salt loaded $lb, its own $la"
OTHER="${E2E_KV_OTHER_MODEL:-$(dirname "$MODEL")/smollm2.gguf}"
if [ -f "$OTHER" ] && ! cmp -s "$OTHER" "$MODEL"; then
    clear_dir
    mkdir -p "$TMP/m1" "$TMP/m2"
    ln -sf "$(readlink -f "$MODEL")" "$TMP/m1/model.gguf"
    ln -sf "$(readlink -f "$OTHER")" "$TMP/m2/model.gguf"
    M0=$MODEL
    MODEL="$TMP/m1/model.gguf"
    start "$PORT" "$TMP/m1.log" || exit 1
    chat "$PORT" 1 >/dev/null
    stop "$SPID"
    MODEL="$TMP/m2/model.gguf"
    start "$PORT" "$TMP/m2.log" || exit 1
    chat "$PORT" 1 >/dev/null
    lm=$(disk "$PORT" loaded_tokens)
    stop "$SPID"
    MODEL=$M0
    [ "$lm" -eq 0 ] && pass "another file named model.gguf of the same shape loads nothing" ||
        fail "same-named model loaded $lm tokens of the other's KV"
else
    echo "  (same-name check skipped: no second model at $OTHER)"
fi
# The same check for a Hugging Face directory (E2E_KV_HF, a directory of
# the same shape as $MODEL): it and the GGUF never load each other's KV,
# and the directory loads its own (2026-11-23: after a rebase every model
# got one id).
if [ -f "${E2E_KV_HF:-}/config.json" ]; then
    clear_dir
    start "$PORT" "$TMP/h0.log" || exit 1
    chat "$PORT" 1 >/dev/null
    stop "$SPID"
    M0=$MODEL
    MODEL=$E2E_KV_HF
    start "$PORT" "$TMP/h1.log" || exit 1
    chat "$PORT" 1 >/dev/null
    lh=$(disk "$PORT" loaded_tokens)
    stop "$SPID"
    start "$PORT" "$TMP/h2.log" || exit 1
    chat "$PORT" 1 >/dev/null
    lo=$(disk "$PORT" loaded_tokens)
    stop "$SPID"
    MODEL=$M0
    [ "$lh" -eq 0 ] && [ "$lo" -ge 400 ] &&
        pass "an HF directory loads none of the GGUF's KV and its own ($lo tokens)" ||
        fail "HF directory: loaded $lh tokens of the GGUF's KV, $lo of its own"
else
    echo "  (HF directory check skipped: E2E_KV_HF not set)"
fi

# 10. A --device server keeps its checkpoints too (ROADMAP 3.15, row 3-56):
# the parts' KV is read out after the prompt and written back into the
# parts by a restarted server, which answers as the first server did when
# its live prefix record gave it the prompt (only the last prompt token
# recomputed). The GPU's arithmetic keys them (KvKey.dev): a CPU server on
# the directory loads none and answers as a cold one. Then the same with
# 12 layers on the GPU and the rest on the CPU (two groups, --parallel 2),
# and whole on the GPU with its 8-bit KV (--kv-type i8). Skipped without a
# device (E2E_KV_DEVICE, default vulkan).
KDEV="${E2E_KV_DEVICE:-vulkan}"
if "$BIN" --list-devices 2>&1 | grep -qi "^[0-9]* ${KDEV%%:*} device"; then
    for split in all i8 12; do
        # --gpu-layers all keeps the model on the GPU (auto may pick the CPU);
        # i8 is all with the device's 8-bit KV (--kv-type i8).
        dflags=(--device "$KDEV" --gpu-layers "${split/i8/all}")
        [ "$split" = 12 ] && dflags+=(--parallel 2 --placement layers)
        [ "$split" = i8 ] && dflags+=(--kv-type i8)
        clear_dir
        start "$PORT" "$TMP/j.log" "${dflags[@]}" || exit 1
        read -r kind dkv < <(curl -s --max-time 10 "http://127.0.0.1:$PORT/v1/config" |
            python3 -c 'import json,sys; d=json.load(sys.stdin)["features"]["device"]
print(d["kind"], d.get("kv_type"))')
        [ "$kind" != cpu ] || fail "--device $KDEV --gpu-layers $split served on the CPU"
        read -r _ dc_sha < <(chat "$PORT" 1)
        read -r _ dh_sha < <(chat "$PORT" 1)
        stop "$SPID"
        nf=$(find "$DIR" -name '*.dvkv' | wc -l)
        notices=$(grep -c 'kv-disk' "$TMP/j.log")
        [ "$nf" -ge 1 ] && pass "--device $KDEV ($split): the prompt's checkpoint is on disk" ||
            fail "--device $KDEV ($split): no checkpoint ($notices kv-disk notices)"
        # It holds the parts' own KV type (row 3-66): the device's F16 or
        # 8-bit form whole on the GPU (KvDiskHeader.kv_type), F32 when a CPU
        # part's F32 sits beside it; every type is format 5 (row 3-100).
        want=0
        [ "$split" != 12 ] && want=$(case "$dkv" in f16) echo 1;; i8) echo 2;; *) echo 0;; esac)
        [ "$split" = i8 ] && [ "$dkv" != i8 ] && fail "--kv-type i8 on $KDEV: the parts keep $dkv"
        hdr=$(python3 -c '
import glob, struct, sys
b = open(sorted(glob.glob(sys.argv[1] + "/*.dvkv"))[0], "rb").read(56)
print(struct.unpack_from("<I", b, 8)[0], struct.unpack_from("<i", b, 52)[0])' "$DIR")
        [ "$hdr" = "5 $want" ] &&
            pass "--device $KDEV ($split): the checkpoint keeps the parts' KV type ($dkv: $hdr)" ||
            fail "--device $KDEV ($split): format and type '$hdr', want type $want ($dkv)"
        start "$PORT" "$TMP/k.log" "${dflags[@]}" || exit 1
        read -r _ dw_sha < <(chat "$PORT" 1)
        lt=$(disk "$PORT" loaded_tokens)
        stop "$SPID"
        [ "$lt" -ge 400 ] && [ "$dw_sha" = "$dh_sha" ] &&
            pass "--device $KDEV ($split): a new server loads $lt into the parts, same reply" ||
            fail "--device $KDEV ($split): loaded=$lt reply $dw_sha vs $dh_sha (cold $dc_sha)"
        if [ "$split" = all ]; then
        # The device job's read leaves the core as a CPU job's does (4b): with
        # every read 1.5 s slower, the other stream on the parts keeps its pace
        # while the checkpoint loads into them, and the load is counted. (The
        # reply is not compared: beside another row the GPU may round apart.)
        DAVROS_TEST_KV_LOAD_MS=1500 start "$PORT" "$TMP/k2.log" --device "$KDEV" --gpu-layers all \
            --parallel 2 --placement layers --metrics || exit 1
        slow_load "$PORT"
        nl=$(curl -s --max-time 10 "http://127.0.0.1:$PORT/metrics" |
            awk '$1 == "davros_kv_disk_loads_total" { print $2 }')
        stop "$SPID"
        [ "${nl:-0}" -ge 1 ] && [ -n "$slow_sha" ] && [ "$slow_ms" -ge 1500 ] &&
            [ "$gap_ms" -ge 0 ] && [ "$gap_ms" -lt 1000 ] &&
            pass "--device $KDEV: a 1.5 s read stalls no stream (gap $gap_ms ms, $nl loads)" ||
            fail "--device $KDEV slow store: loads=$nl load=${slow_ms}ms gap=${gap_ms}ms"
        fi
    done
    start "$PORT" "$TMP/l.log" || exit 1
    read -r _ l_sha < <(chat "$PORT" 1)
    lt=$(disk "$PORT" loaded_tokens)
    layers=$(curl -s --max-time 10 "http://127.0.0.1:$PORT/v1/models" |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["n_layers"])')
    stop "$SPID"
    [ "$lt" -eq 0 ] && [ "$l_sha" = "$cold_sha" ] &&
        pass "a CPU server loads none of the device's checkpoints, answers as a cold one" ||
        fail "CPU after --device: loaded=$lt, $l_sha vs $cold_sha"
    # --isolate-engine: the engine process keeps the parts' checkpoints as
    # an in-process server does, and a new isolated server loads them; so
    # does an in-process server (the engine process keys them by the
    # device that computed them, as it would in process).
    if [ "${KDEV%%:*}" != openvino ]; then
        clear_dir
        start "$PORT" "$TMP/m.log" --device "$KDEV" --gpu-layers all --isolate-engine || exit 1
        read -r _ mi_sha < <(chat "$PORT" 1)
        stop "$SPID"
        start "$PORT" "$TMP/m2.log" --device "$KDEV" --gpu-layers all --isolate-engine || exit 1
        read -r _ mw_sha < <(chat "$PORT" 1)
        lt=$(disk "$PORT" loaded_tokens)
        stop "$SPID"
        [ "$lt" -ge 400 ] && [ "$mw_sha" = "$mi_sha" ] &&
            pass "--isolate-engine --device $KDEV: a new server loads $lt, the same reply" ||
            fail "--isolate-engine --device $KDEV: loaded=$lt reply $mw_sha vs $mi_sha"
        start "$PORT" "$TMP/m3.log" --device "$KDEV" --gpu-layers all || exit 1
        read -r _ mp_sha < <(chat "$PORT" 1)
        lt=$(disk "$PORT" loaded_tokens)
        stop "$SPID"
        [ "$lt" -ge 400 ] && [ "$mp_sha" = "$mi_sha" ] &&
            pass "--device $KDEV in process loads the isolated server's checkpoint ($lt)" ||
            fail "--device $KDEV after --isolate-engine: loaded=$lt reply $mp_sha vs $mi_sha"
        # Row 3-162: a --device list runs each part on its own device thread,
        # as one group at --parallel 1. A second request that asks for no
        # cached prefix ("cache_prompt": false), sent at the first one's
        # first token, waits in the core while the first one's checkpoint is
        # read out of the parts when it ends. It is answered once the reads
        # on both devices have run, and the checkpoint is written.
        clear_dir
        start "$PORT" "$TMP/q.log" --device "cpu,$KDEV" \
            --gpu-layers "$((layers / 2)),$((layers - layers / 2))" --parallel 1 --queue-size 4 ||
            exit 1
        r=$(python3 - "$PORT" <<'PY'
import json, sys, threading, urllib.request
url = f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
def post(body, timeout):
    return urllib.request.urlopen(urllib.request.Request(
        url, json.dumps(body).encode(), {"Content-Type": "application/json"}), timeout=timeout)
system = "You are a careful assistant. " + " ".join(
    f"Rule {i}: answer precisely and briefly." for i in range(60))
first = {"messages": [{"role": "system", "content": system},
                      {"role": "user", "content": "Explain what a CPU cache is."}],
         "temperature": 0, "max_tokens": 64, "ignore_eos": True, "stream": True}
second = {"messages": [{"role": "user", "content": "What is the capital of France?"}],
          "temperature": 0, "max_tokens": 8, "cache_prompt": False}
got = []
def ask_second():
    try:
        got.append(json.load(post(second, 900))["choices"][0]["message"]["content"])
    except Exception as e:
        got.append("")
t = None
with post(first, 600) as resp:
    for line in resp:
        if t is None and line.startswith(b"data: {"):
            t = threading.Thread(target=ask_second, daemon=True)
            t.start()
if t:
    t.join(60)   # from the first reply's end
print("answered" if got and got[0] else "no answer 60 s after the first reply ended")
PY
)
        nw=$(wait_disk "$PORT" writes 1)
        [ "$r" = answered ] && [ "${nw:-0}" -ge 1 ] &&
            pass "--device cpu,$KDEV: a request queued behind a cold prompt is answered" ||
            fail "--device cpu,$KDEV: the queued request: $r; $nw checkpoints written"
        stop "$SPID"
    fi
else
    echo "  (--device $KDEV checks skipped: no $KDEV device)"
fi

# 10b. --isolate-engine on the CPU: the engine process writes the prompt's
# checkpoint and a new isolated server loads it, and GET /v1/prompt_cache
# is the engine process's (the server itself opens no store).
clear_dir
start "$PORT" "$TMP/n.log" --isolate-engine || exit 1
read -r _ ni_sha < <(chat "$PORT" 1)
w=$(wait_disk "$PORT" writes 1)
stop "$SPID"
nf=$(find "$DIR" -name '*.dvkv' | wc -l)
[ "$w" -ge 1 ] && [ "$nf" -ge 1 ] && [ "$ni_sha" = "$cold_sha" ] &&
    pass "--isolate-engine: a cold prompt writes a checkpoint (writes=$w, $nf files)" ||
    fail "--isolate-engine: writes=$w files=$nf reply $ni_sha vs $cold_sha"
start "$PORT" "$TMP/n2.log" --isolate-engine || exit 1
read -r _ nw_sha < <(chat "$PORT" 1)
lt=$(disk "$PORT" loaded_tokens)
stop "$SPID"
[ "$lt" -ge 400 ] && [ "$nw_sha" = "$cold_sha" ] &&
    pass "--isolate-engine: a new server loads $lt tokens from disk, the same reply" ||
    fail "--isolate-engine: loaded=$lt reply $nw_sha vs $cold_sha"

# 11. --parallel 4: at shutdown the block cache's sequences are written,
# so the checkpoint covers the reply too (whole blocks of it). The same
# under --isolate-engine, where the engine process writes them: stop()'s
# SIGTERM reaches it too (timeout signals its process group, as a terminal
# or a service manager does), and it must leave the stop to the server's
# drain instead of dying with them unwritten.
for iso in "" --isolate-engine; do
clear_dir
# shellcheck disable=SC2086  # iso is a flag or nothing
start "$PORT" "$TMP/p.log" --parallel 4 $iso || exit 1
np=$(python3 - "$PORT" <<'PY'
import json, sys, urllib.request
port = sys.argv[1]
SYSTEM = "You are a careful assistant. " + " ".join(
    f"Rule {i}: answer precisely and briefly." for i in range(60))
body = {"messages": [{"role": "system", "content": SYSTEM},
                     {"role": "user", "content": "Explain what a CPU cache is."}],
        "temperature": 0, "max_tokens": 96, "ignore_eos": True}
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                             json.dumps(body).encode(), {"Content-Type": "application/json"})
print(json.load(urllib.request.urlopen(req))["usage"]["prompt_tokens"])
PY
)
stop "$SPID"
nt=$(python3 - "$DIR" <<'PY'
import glob, struct, sys
print(max([struct.unpack_from("<i", open(f, "rb").read(48), 44)[0]
           for f in glob.glob(sys.argv[1] + "/*.dvkv")] or [0]))
PY
)
what="--parallel 4${iso:+ $iso} shutdown"
[ "$nt" -ge $((np + 64)) ] &&
    pass "$what checkpoints the reply too ($nt positions, prompt $np)" ||
    fail "$what: longest checkpoint $nt positions, prompt $np"
done

# 11c. More shutdown checkpoints than the puts that may wait for the disk: with that
# cap at 64 MiB (DAVROS_TEST_KV_INFLIGHT_MB) about 3 of these 8 conversations' KV
# fit at once, and the shutdown pass puts all 8 in a row. Each must be written with
# its reply, none dropped at the cap.
clear_dir
DAVROS_TEST_KV_INFLIGHT_MB=64 start "$PORT" "$TMP/p8.log" --parallel 4 || exit 1
pr=$(python3 - "$PORT" <<'PY'
import json, sys, urllib.request
port = sys.argv[1]
lens = []
for k in range(8):
    text = f"Conversation {k}. " + " ".join(f"Item {k}-{i}: keep the {i}th note short."
                                           for i in range(24))
    body = {"messages": [{"role": "user", "content": text}], "temperature": 0,
            "max_tokens": 64, "ignore_eos": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    lens.append(json.load(urllib.request.urlopen(req))["usage"]["prompt_tokens"])
print(min(lens))
PY
)
stop "$SPID"
read -r nf short < <(python3 - "$DIR" "$pr" <<'PY'
import glob, struct, sys
v = [struct.unpack_from("<i", open(f, "rb").read(48), 44)[0]
     for f in glob.glob(sys.argv[1] + "/*.dvkv")]
print(len(v), sum(1 for n in v if n < int(sys.argv[2]) + 32))
PY
)
[ "$nf" = 8 ] && [ "$short" = 0 ] &&
    pass "8 shutdown checkpoints past a 64 MiB put cap, each with its reply" ||
    fail "shutdown past the put cap: $nf files, $short without their reply (prompt >= $pr)"

# 11b. One request at a time (the snapshot store, --prompt-cache-mb): a
# conversation the live cache no longer holds (another came after it) is
# written at shutdown from its snapshot, reply included (ROADMAP 2.12);
# the cold-prompt checkpoint alone holds only its prompt.
clear_dir
start "$PORT" "$TMP/ps.log" || exit 1
pa=$(python3 - "$PORT" <<'PY'
import json, sys, urllib.request
port = sys.argv[1]
def ask(content, n):
    SYSTEM = "You are a careful assistant. " + " ".join(
        f"Rule {i}: answer precisely and briefly." for i in range(60))
    body = {"messages": [{"role": "system", "content": SYSTEM},
                         {"role": "user", "content": content}],
            "temperature": 0, "max_tokens": n, "ignore_eos": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))["usage"]["prompt_tokens"]
a = ask("Explain what a CPU cache is.", 96)
ask("Name three rivers in Europe and say which is longest.", 8)
print(a)
PY
)
stop "$SPID"
nt=$(python3 - "$DIR" <<'PY'
import glob, struct, sys
print(max([struct.unpack_from("<i", open(f, "rb").read(48), 44)[0]
           for f in glob.glob(sys.argv[1] + "/*.dvkv")] or [0]))
PY
)
msg="shutdown writes the snapshot store: the earlier conversation's reply too"
if [ "$nt" -ge $((pa + 64)) ]; then
    pass "$msg ($nt positions, prompt $pa)"
else
    fail "snapshot store at shutdown: longest checkpoint $nt positions, prompt $pa"
fi

# 11d. Eviction demotes a conversation to disk (row 3-62): with --prompt-cache-mb 8 the
# block cache holds about one of these conversations, so the others' blocks are evicted
# while the server runs. Each one goes to the store as it leaves the cache, with its reply,
# so after a restart every conversation's next turn loads its prompt and most of its reply
# (the last partial block of a sequence is not cached).
clear_dir
start "$PORT" "$TMP/ev.log" --parallel 4 --prompt-cache-mb 8 --metrics || exit 1
python3 - "$PORT" "$TMP/ev.json" <<'PY'
import json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
conv = []
for k in range(4):
    text = f"Conversation {k}. " + " ".join(f"Item {k}-{i}: keep the {i}th note short."
                                           for i in range(24))
    msgs = [{"role": "user", "content": text}]
    body = {"messages": msgs, "temperature": 0, "max_tokens": 64, "ignore_eos": True}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req))
    reply = r["choices"][0]["message"]["content"]
    conv.append({"msgs": msgs + [{"role": "assistant", "content": reply}],
                 "prompt": r["usage"]["prompt_tokens"]})
json.dump(conv, open(out, "w"))
PY
curl -s --max-time 5 "http://127.0.0.1:$PORT/metrics" > "$TMP/ev.metrics"
demotes=$(awk '/^davros_kv_disk_demotes_total /{print $2}' "$TMP/ev.metrics")
missed=$(awk '/^davros_kv_disk_demote_missed_total /{print $2}' "$TMP/ev.metrics")
ncause=$(grep -c '^davros_kv_disk_write_drops_total{cause=' "$TMP/ev.metrics")
drops=$(disk "$PORT" write_drops)
missed_pc=$(disk "$PORT" demote_missed)
stop "$SPID"
[ "${demotes:-0}" -ge 1 ] &&
    pass "the block cache demoted $demotes conversations ahead of their eviction" ||
    fail "no demote counted in /metrics (davros_kv_disk_demotes_total '${demotes:-}')"
# A chain evicted before its demote counts as missed, never as a lost write (review
# w8-batch2-6 F4): every one of these checkpoints was written.
[ "${drops:-x}" = 0 ] && [ -n "${missed:-}" ] && [ "$missed" = "${missed_pc:-y}" ] &&
    pass "write_drops 0; demote_missed $missed in /metrics and /v1/prompt_cache" ||
    fail "write_drops '${drops:-}'; demote_missed '${missed:-}' in /metrics," \
        "'${missed_pc:-}' in /v1/prompt_cache"
[ "${ncause:-0}" = 5 ] && pass "/metrics counts write drops by cause (5 series)" ||
    fail "davros_kv_disk_write_drops_total: ${ncause:-0} cause series, not 5"
start "$PORT" "$TMP/ev2.log" --parallel 4 --prompt-cache-mb 8 || exit 1
short=$(python3 - "$PORT" "$TMP/ev.json" <<'PY'
import json, sys, urllib.request
port, conv = sys.argv[1], json.load(open(sys.argv[2]))
def loaded():
    r = urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/prompt_cache")
    return json.load(r)["disk"]["loaded_tokens"]
short = []
for k, c in enumerate(conv):
    before = loaded()
    body = {"messages": c["msgs"] + [{"role": "user", "content": "And then?"}], "temperature": 0,
            "max_tokens": 4}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions",
                                 json.dumps(body).encode(), {"Content-Type": "application/json"})
    json.load(urllib.request.urlopen(req))
    got = loaded() - before
    if got < c["prompt"] + 32:   # the prompt and at least two of the reply's four blocks
        short.append(f"{k}:{got}<{c['prompt'] + 32}")
print(" ".join(short) or "none")
PY
)
stop "$SPID"
[ "$short" = none ] &&
    pass "4 conversations past an 8 MB block cache: each next turn loads its reply from disk" ||
    fail "evicted conversations not on disk with their replies: $short"

# 12. Names that are not regular files: the server skips them, answers,
# loads its own checkpoint, writes through no link, and SIGTERM ends it.
clear_dir
start "$PORT" "$TMP/q.log" || exit 1
read -r _ q_sha < <(chat "$PORT" 1)
stop "$SPID"
mkdir -p "$TMP/outside"
victim=$(find "$DIR" -name '*.dvkv' | head -1)
cp "$victim" "$TMP/outside/target.dvkv"
mkfifo "$DIR/fifo.dvkv"
mkdir "$DIR/dir.dvkv"
# Git Bash's ln -s copies the target, and makes no dangling link, unless
# MSYS asks for a real Windows symlink: the case the server must survive.
export MSYS="${MSYS:+$MSYS }winsymlinks:nativestrict"
ln -s "$DIR/loop.dvkv" "$DIR/loop.dvkv"
ln -s "$TMP/outside/target.dvkv" "$DIR/0000000000000ccc.dvkv"
sum0=$(cksum <"$TMP/outside/target.dvkv")
start "$PORT" "$TMP/r.log" || exit 1
read -r _ r_sha < <(chat "$PORT" 1)
lt=$(disk "$PORT" loaded_tokens)
[ "$lt" -ge 400 ] && [ "$r_sha" = "$q_sha" ] &&
    pass "with a FIFO, a directory and symlinks named *.dvkv the server answers and loads ($lt tokens)" ||
    fail "non-files in the directory: loaded $lt, sha $r_sha vs $q_sha"
t0=$(date +%s)
kill -TERM "$SPID"
for _ in $(seq 1 60); do kill -0 "$SPID" 2>/dev/null || break; sleep 0.5; done
if kill -0 "$SPID" 2>/dev/null; then fail "SIGTERM did not end the server in 30 s"; kill -9 "$SPID"
else pass "SIGTERM ends it ($(($(date +%s) - t0)) s)"; fi
wait "$SPID" 2>/dev/null
[ "$(cksum <"$TMP/outside/target.dvkv")" = "$sum0" ] && [ -p "$DIR/fifo.dvkv" ] && [ -L "$DIR/0000000000000ccc.dvkv" ] &&
    pass "the link's target was not written, the names were left alone" ||
    fail "a non-file was touched: $(ls -la "$DIR")"

# 13. --kv-events: the directory's checkpoints are the STORAGE tier. A
#     server on a directory holding last run's checkpoint lists its blocks
#     under "storage"; a new request's checkpoint is stored with medium
#     STORAGE and the hashes its in-memory copy gets (a router finds the
#     prefix in either tier).
clear_dir
start "$PORT" "$TMP/e1.log" || exit 1
read -r _ _ < <(chat "$PORT" 1)
stop "$SPID"
start "$PORT" "$TMP/e2.log" --kv-events --parallel 2 || exit 1
r=$(python3 - "$PORT" "$TMP" <<'PY'
import http.client, json, sys, threading, time
port = int(sys.argv[1])
def snap():
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30)
    c.request("GET", "/v1/kv_blocks"); return json.loads(c.getresponse().read())
s0 = snap()
storage0 = {b[0] for b in s0["storage"]}
got = []
def listen():
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    c.request("GET", "/v1/kv_events?since=%d" % s0["seq"])
    r = c.getresponse()
    t0 = time.time()
    while time.time() - t0 < 60:
        line = r.fp.readline()
        if not line: break
        if line.startswith(b"data: {"): got.append(json.loads(line[6:]))
        stored = [e for b in got for e in b["events"] if e["type"] == "BlockStored"]
        if {e["medium"] for e in stored} >= {"CPU", "STORAGE"}: break
t = threading.Thread(target=listen, daemon=True); t.start()
time.sleep(0.5)
# A new long prompt: the paged cache stores its blocks (CPU), its cold
# checkpoint is written (STORAGE), with the same hashes.
def chat(content):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    body = {"messages": [{"role": "user", "content": content}], "max_tokens": 4, "temperature": 0}
    c.request("POST", "/v1/chat/completions", json.dumps(body),
              {"Content-Type": "application/json"})
    r = c.getresponse(); r.read(); return r.status
st = chat("Describe the history of lighthouses on rocky coasts. " * 40)
t.join(70)
ev = [e for b in got for e in b["events"]]
cpu = {e["block_hashes"][0] for e in ev if e["type"] == "BlockStored" and e["medium"] == "CPU"}
sto = [e for e in ev if e["type"] == "BlockStored" and e["medium"] == "STORAGE"]
sto_h = {e["block_hashes"][0] for e in sto}
s1 = snap()
ok = (len(storage0) >= 16 and st == 200 and len(sto) >= 16 and sto_h <= cpu
      and all(len(e["token_ids"]) == e["block_size"] for e in sto)
      and sto_h <= {b[0] for b in s1["storage"]} and storage0 <= {b[0] for b in s1["storage"]}
      and all(b["data_parallel_rank"] == 0 for b in got
              if any(e.get("medium") == "STORAGE" for e in b["events"])))
print(("ok" if ok else "bad") + " storage0 %d stored %d cpu %d subset %s" %
      (len(storage0), len(sto), len(cpu), sto_h <= cpu))
PY
)
case "$r" in
    ok*) pass "--kv-events: checkpoints are the STORAGE tier, hashed as in memory (${r#ok })" ;;
    *) fail "--kv-events storage ($r)" ;;
esac
# The directory's last checkpoint gone: the STORAGE tier removes its blocks
# one by one. An AllBlocksCleared (no medium, rank 0) would read to a router
# as a clear of engine 0's in-memory blocks too.
r=$(python3 - "$PORT" "$DIR" <<'PY'
import glob, http.client, json, os, sys, threading, time
port, d = int(sys.argv[1]), sys.argv[2]
def get(p):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=30); c.request("GET", p)
    return json.loads(c.getresponse().read())
def chat(t):
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=300)
    b = {"messages": [{"role": "user", "content": t}], "max_tokens": 4, "temperature": 0}
    c.request("POST", "/v1/chat/completions", json.dumps(b), {"Content-Type": "application/json"})
    c.getresponse().read()
s0 = get("/v1/kv_blocks"); got = []
cpu = {x[0] if isinstance(x, list) else x for x in s0["engines"][0]["blocks"]}
def listen():
    c = http.client.HTTPConnection("127.0.0.1", port, timeout=120)
    c.request("GET", "/v1/kv_events?since=%d" % s0["seq"]); r = c.getresponse(); t0 = time.time()
    while time.time() - t0 < 40:
        l = r.fp.readline()
        if not l: break
        if l.startswith(b"data: {"): got.append(json.loads(l[6:]))
th = threading.Thread(target=listen, daemon=True); th.start(); time.sleep(0.5)
files = glob.glob(os.path.join(d, "*.dvkv")); [os.remove(f) for f in files]
time.sleep(2.5)   # past the directory timestamp's granularity: the next lookup rescans
chat("Explain how tides depend on the moon and the sun, in detail. " * 40); time.sleep(5)
cleared, removed = 0, 0
for b in got:
    for e in b["events"]:
        if e["type"] == "AllBlocksCleared":
            cleared += 1
            if b["data_parallel_rank"] == 0: cpu = set()
        elif e.get("medium") == "STORAGE" and e["type"] == "BlockRemoved":
            removed += 1
        elif e.get("medium") == "CPU":
            (cpu.add if e["type"] == "BlockStored" else cpu.discard)(e["block_hashes"][0])
eng0 = {x[0] if isinstance(x, list) else x for x in get("/v1/kv_blocks")["engines"][0]["blocks"]}
ok = files and cleared == 0 and removed >= 16 and eng0 <= cpu
print(("ok" if ok else "bad") + " files %d cleared %d removed %d engine0 %d replayed %d" %
      (len(files), cleared, removed, len(eng0), len(cpu & eng0)))
PY
)
case "$r" in
    ok*) pass "--kv-events: the last checkpoint gone, STORAGE removes its blocks (${r#ok })" ;;
    *) fail "--kv-events: storage emptied ($r)" ;;
esac
stop "$SPID"

echo "=== e2e_kv_disk: $n_pass passed, $n_fail failed ==="
[ "$n_fail" -eq 0 ]
