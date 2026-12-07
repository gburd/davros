#!/usr/bin/env bash
# tests/e2e_ops.sh — server operations (ROADMAP 3.17, 2026-11-21):
#   - "timings" (llama.cpp's fields) next to the usage of a chat and a
#     completion, streamed and not; prompt_n + cache_n = prompt_tokens;
#   - GET /load: 200 {"status":"ok"} when idle, 503 "busy" once more
#     requests wait than ?max_waiting=N allows, running/waiting/kv fields;
#   - "priority": with one slot busy, a request of priority -1 queued after
#     two of priority 0 starts before them (vLLM's order: lower first);
#   - "cache_salt": a repeated prompt reuses the cached prefix under the
#     same salt, reuses none under another salt, sequential and with
#     --parallel (the block cache);
#   - davros batch: an OpenAI batch file in, the output file in order with
#     custom_ids, status codes, bodies and per-line errors.
# Usage: tests/e2e_ops.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_ops.sh <model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8099}"
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
cleanup() { [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT
PY=python3

start_server() {
    $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check --threads 4 "$@" \
        > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        sleep 0.5
    done
    fail "server did not start"
    stop_server   # a slow start would hold the port for the next server
    return 1
}
stop_server() { kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=; }

# 1-4 on one sequential server with a queue.
start_server --queue-size 8 --ctx-size 2048 || exit 1
$PY - "$PORT" > "$TMP/seq.out" 2>&1 <<'PY'
import json, sys, threading, time, urllib.request, urllib.error
port = int(sys.argv[1])
base = f"http://127.0.0.1:{port}"

def post(path, body):
    req = urllib.request.Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return r.read().decode()

def load(q=""):
    try:
        with urllib.request.urlopen(base + "/load" + q, timeout=5) as r: return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read())

out = {}
# 1. timings, whole and streamed.
r = json.loads(post("/v1/chat/completions", {"messages": [{"role": "user", "content": "Hi"}], "max_tokens": 8,
                                            "temperature": 0}))
t, u = r.get("timings", {}), r["usage"]
out["timings_chat"] = (t.get("predicted_n") == u["completion_tokens"] and
                       t.get("prompt_n", -1) + t.get("cache_n", -1) == u["prompt_tokens"] and
                       t.get("prompt_ms", 0) > 0 and "predicted_per_second" in t)
s = post("/v1/completions", {"prompt": "Once upon a time", "max_tokens": 8, "temperature": 0, "stream": True,
                            "stream_options": {"include_usage": True}})
last = [json.loads(l[6:]) for l in s.splitlines() if l.startswith("data: {")][-1]
out["timings_stream"] = "timings" in last and last["timings"]["predicted_n"] == last["usage"]["completion_tokens"]

# 2. /load idle.
c, j = load()
out["load_idle"] = c == 200 and j["status"] == "ok" and j["running"] == 0 and j["waiting"] == 0 and "kv_use" in j

# 3. priority: a long request holds the slot; two of priority 0 queue, then
#    one of -1; the -1 one must start (and so finish) before both.
order, lock = [], threading.Lock()
def run(name, prio, n):
    post("/v1/completions", {"prompt": f"Story {name}:", "max_tokens": n, "temperature": 0, "ignore_eos": True,
                             "priority": prio})
    with lock: order.append(name)
hold = threading.Thread(target=run, args=("hold", 0, 120)); hold.start()
for _ in range(200):
    if load()[1]["running"] == 1: break
    time.sleep(0.02)
ths = []
for name, prio in (("a", 0), ("b", 0), ("urgent", -1)):
    th = threading.Thread(target=run, args=(name, prio, 4)); th.start(); ths.append(th)
    for _ in range(200):
        if load()[1]["waiting"] == len(ths): break
        time.sleep(0.02)
# 4. /load while three wait: busy with max_waiting=1, ok with 5.
c1, j1 = load("?max_waiting=1")
c5, _ = load("?max_waiting=5")
out["load_busy"] = c1 == 503 and j1["status"] == "busy" and j1["waiting"] == 3 and j1["running"] == 1 and c5 == 200
hold.join(); [th.join() for th in ths]
out["priority"] = order[:2] == ["hold", "urgent"]
out["order"] = order
print(json.dumps(out))
PY
res=$(tail -1 "$TMP/seq.out")
check() { echo "$res" | $PY -c "import json,sys; sys.exit(0 if json.load(sys.stdin).get('$1') else 1)"; }
check timings_chat && pass "chat: timings match usage" || fail "chat timings: $res"
check timings_stream && pass "stream: timings on the usage chunk" || fail "stream timings: $res"
check load_idle && pass "/load idle: 200 ok" || fail "/load idle: $res"
check load_busy && pass "/load with 3 waiting: 503 busy at max_waiting=1, 200 at 5" || fail "/load busy: $res"
check priority && pass "priority -1 starts before two queued priority 0" || fail "priority: $res"

# 5. cache_salt, sequential (prefix record + snapshots) then --parallel 2 (blocks).
salt_check() {
    $PY - "$PORT" <<'PY'
import json, sys, urllib.request
port = int(sys.argv[1])
P = "You are a careful assistant. " + " ".join(f"Rule {i}: be precise." for i in range(40))
def cached(salt):
    b = {"messages": [{"role": "system", "content": P}, {"role": "user", "content": "Say hi."}],
         "max_tokens": 4, "temperature": 0}
    if salt is not None: b["cache_salt"] = salt
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(),
                                 {"Content-Type": "application/json"})
    r = json.load(urllib.request.urlopen(req, timeout=300))
    return r["usage"]["prompt_tokens_details"]["cached_tokens"]
a1, a2, b1, b2, n1 = cached("tenant-a"), cached("tenant-a"), cached("tenant-b"), cached("tenant-b"), cached(None)
# Unsalted may reuse the template's first tokens from an earlier unsalted
# request (an unsalted snapshot), never the salted prompt's (a2's ~300).
print(json.dumps({"a2": a2, "b1": b1, "b2": b2, "none": n1, "ok": a2 > 100 and b1 == 0 and b2 > 100 and n1 < a2 // 4}))
PY
}
r=$(salt_check | tail -1)
echo "$r" | grep -q '"ok": true' && pass "cache_salt (sequential): same salt reuses, another reuses nothing ($r)" \
    || fail "cache_salt sequential: $r"
stop_server
start_server --parallel 2 --ctx-size 2048 || exit 1
r=$(salt_check | tail -1)
echo "$r" | grep -q '"ok": true' && pass "cache_salt (--parallel, block cache): $r" || fail "cache_salt parallel: $r"
stop_server

# 6. davros batch.
cat > "$TMP/in.jsonl" <<'EOF'
{"custom_id":"chat-1","method":"POST","url":"/v1/chat/completions","body":{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":12,"temperature":0}}

{"custom_id":"cmpl-1","method":"POST","url":"/v1/completions","body":{"prompt":"The capital of France is","max_tokens":4,"temperature":0}}
not json
{"custom_id":"get-1","method":"GET","url":"/v1/models","body":{}}
{"custom_id":"bad-1","method":"POST","url":"/v1/chat/completions","body":{"messages":"x"}}
EOF
timeout 300 $BIN batch "$TMP/in.jsonl" "$TMP/out.jsonl" --model "$MODEL" --parallel 2 --threads 4 \
    --no-update-check > "$TMP/batch.log" 2>&1
rc=$?
r=$($PY - "$TMP/out.jsonl" <<'PY'
import json, sys
L = [json.loads(l) for l in open(sys.argv[1])]
ok = (len(L) == 5 and [l["custom_id"] for l in L] == ["chat-1", "cmpl-1", None, "get-1", "bad-1"] and
      L[0]["response"]["status_code"] == 200 and "Paris" in L[0]["response"]["body"]["choices"][0]["message"]["content"] and
      L[0]["response"]["request_id"].startswith("chatcmpl-") and L[0]["error"] is None and
      L[1]["response"]["body"]["object"] == "text_completion" and
      L[2]["response"] is None and L[2]["error"]["code"] == "invalid_request" and
      L[3]["response"] is None and "POST" in L[3]["error"]["message"] and
      L[4]["response"]["status_code"] == 400 and [l["id"] for l in L] == [f"batch_req_{i}" for i in range(1, 6)])
print("ok" if ok else "bad")
PY
)
[ "$rc" = 0 ] && [ "$r" = ok ] && pass "davros batch: 5 lines in order, 200/400 bodies, per-line errors" \
    || { fail "davros batch: rc $rc, $r"; tail -3 "$TMP/batch.log"; }
# Another local client cannot use the batch run's loopback server: no key, no
# generation and no config write (a slow batch keeps the server up meanwhile).
for i in $(seq 1 24); do
    echo '{"custom_id":"s-'$i'","method":"POST","url":"/v1/completions","body":{"prompt":"Once upon a time","max_tokens":64,"temperature":0}}'
done > "$TMP/slow.jsonl"
timeout 300 $BIN batch "$TMP/slow.jsonl" "$TMP/slow.out" --model "$MODEL" --threads 4 \
    --no-update-check > "$TMP/slow.log" 2>&1 &
BPID=$!
BPORT=
for _ in $(seq 1 240); do
    DPID=$(pgrep -P "$BPID" | head -1)   # davros, under timeout
    [ -n "$DPID" ] && BPORT=$(ss -ltnpH 2>/dev/null | grep "pid=$DPID," | sed -n 's/.*127\.0\.0\.1:\([0-9]*\) .*/\1/p' | head -1)
    [ -n "$BPORT" ] && curl -s -o /dev/null "http://127.0.0.1:$BPORT/health" && break
    sleep 0.25
done
if [ -z "$BPORT" ]; then
    fail "the batch run's listener was not found"
else
    gen=$(curl -s -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
          -d '{"prompt":"Hi","max_tokens":2}' "http://127.0.0.1:$BPORT/v1/completions")
    cfg=$(curl -s -o /dev/null -w '%{http_code}' -H 'Content-Type: application/json' \
          -d '{"key":"temperature","value":0.5}' "http://127.0.0.1:$BPORT/v1/config/defaults")
    [ "$gen" = 401 ] && [ "$cfg" = 401 ] && pass "another client gets 401 from the batch server (generate, config)" \
        || fail "another client reached the batch server: generate $gen, config write $cfg"
fi
wait "$BPID"; brc=$?
[ "$brc" = 0 ] && [ "$(wc -l < "$TMP/slow.out")" = 24 ] && pass "the slow batch still completes: 24 lines" \
    || fail "the slow batch: rc $brc"
$BIN batch "$TMP/missing.jsonl" "$TMP/o.jsonl" --model "$MODEL" --no-update-check > /dev/null 2>&1 \
    && fail "a missing batch file exited 0" || pass "a missing batch file exits non-zero"

echo "RESULT: $n_pass passed, $n_fail failed"
[ "$n_fail" -eq 0 ]
