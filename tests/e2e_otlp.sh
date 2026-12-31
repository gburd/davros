#!/usr/bin/env bash
# tests/e2e_otlp.sh: --otlp-endpoint sends a span per generation request to
# an OpenTelemetry collector (OTLP/HTTP JSON), here a 40-line Python sink
# that records every POST to /v1/traces. Checks:
#   - a chat request becomes one SERVER span "POST /v1/chat/completions"
#     with status 200, the request id and token counts;
#   - a request with a W3C traceparent joins that trace, as a child of the
#     caller's span;
#   - a refused request (400) is a span too, with its status;
#   - two requests on one kept-alive connection: two spans, each with its
#     own status;
#   - the encoder routes (rerank, systemone) are spans too, and with an
#     embedding model (DAVROS_EMBED_MODEL) /v1/embeddings with its tokens;
#   - /v1/config names the endpoint; /metrics counts the exported spans;
#   - with --trace-requests a span carries the request's events and counts,
#     with --isolate-engine too (the engine process counts the steps);
#   - SIGTERM with a request running: the request finishes, the process
#     exits 0, and that request's span reaches the collector;
#   - with the collector gone and its name taking 3 s to resolve
#     (DAVROS_TEST_OTLP_RESOLVE_DELAY), requests are still served at once,
#     /health answers within 0.5 s throughout, the server's loop never
#     stalls, davros_otlp_spans_dropped_total counts the lost spans, and
#     SIGTERM still exits 0 within 5 s;
#   - with a collector that accepts and never answers (each batch waits out
#     its 2 s) and 400 spans queued behind it, SIGTERM exits 0 within 5 s:
#     the last flush is bounded as a whole, not 2 s per batch.
# Usage: tests/e2e_otlp.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_otlp.sh <model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT=$((24000 + $$ % 8000))   # below 32768, where Linux takes outgoing connections' ports
SINK_PORT=$((PORT + 1))
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=; SINK_PID=
cleanup() { [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null
            [ -n "$SINK_PID" ] && kill -9 "$SINK_PID" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT
command -v python3 > /dev/null || { echo "  (skipped: needs python3 for the collector)"; exit 0; }

cat > "$TMP/sink.py" <<'PY'
import http.server, json, sys
out = open(sys.argv[2], "a")
class H(http.server.BaseHTTPRequestHandler):
    def do_POST(self):
        n = int(self.headers.get("Content-Length", "0"))
        body = self.rfile.read(n)
        ctype = self.headers.get("Content-Type", "")
        ok = self.path == "/v1/traces" and ctype.startswith("application/json")
        if ok:
            for rs in json.loads(body)["resourceSpans"]:
                for ss in rs["scopeSpans"]:
                    for s in ss["spans"]:
                        out.write(json.dumps(s) + "\n")
            out.flush()
        self.send_response(200 if ok else 400)
        self.send_header("Content-Length", "2")
        self.end_headers()
        self.wfile.write(b"{}")
    def log_message(self, *a):
        pass
http.server.HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
PY
python3 "$TMP/sink.py" "$SINK_PORT" "$TMP/spans.jsonl" &
SINK_PID=$!
touch "$TMP/spans.jsonl"

start_server() {  # start_server <log> [env assignment] [flags...]
    local log=$1 envs=${2:-}
    shift; [ $# -gt 0 ] && shift
    env ${envs:+"$envs"} "$BIN" --model "$MODEL" --port "$PORT" --server --web-ui off --metrics \
        --no-update-check --threads 2 --otlp-endpoint "http://127.0.0.1:$SINK_PORT" "$@" \
        > "$log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
        kill -0 "$SERVER_PID" 2>/dev/null || {
            fail "the server of $(basename "$log") exited before it answered: $(tail -3 "$log" |
                tr '\n' '|' | cut -c1-600)"
            break
        }
        sleep 0.25
    done
}
start_server "$TMP/server.log"

chat() {  # chat <out> [header]: a short chat request
    local body='{"messages":[{"role":"user","content":"What is the capital of France?"}],'
    body+='"max_tokens":8,"temperature":0}'
    curl -s -m 60 -o "$1.json" -w '%{http_code}' ${2:+-H "$2"} -X POST \
        "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
        -d "$body" > "$1.code"
}
spans_with() { grep -c "$1" "$TMP/spans.jsonl"; }
wait_spans() {  # wait_spans <n>: up to 5 s for n spans at the sink
    for _ in $(seq 1 50); do
        [ "$(wc -l < "$TMP/spans.jsonl")" -ge "$1" ] && return 0
        sleep 0.1
    done
    return 1
}

chat "$TMP/a"
id=$(sed -n 's/.*"id":"\(chatcmpl-[0-9a-f]*\)".*/\1/p' "$TMP/a.json")
wait_spans 1 || true
if [ "$(spans_with "\"gen_ai.response.id\", \"value\": {\"stringValue\": \"$id\"}")" = 1 ] &&
   grep "$id" "$TMP/spans.jsonl" | grep -q '"name": "POST /v1/chat/completions"' &&
   grep "$id" "$TMP/spans.jsonl" | grep -q '"kind": 2' &&
   grep "$id" "$TMP/spans.jsonl" | grep -q '"intValue": "200"' &&
   grep "$id" "$TMP/spans.jsonl" | grep -q 'gen_ai.usage.output_tokens' &&
   ! grep "$id" "$TMP/spans.jsonl" | grep -q parentSpanId; then
    pass "a chat request is one root SERVER span with its status, id and tokens"
else
    fail "chat span: $(tail -2 "$TMP/spans.jsonl")"
fi

TP="00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01"
chat "$TMP/b" "traceparent: $TP"
wait_spans 2 || true
if grep -q '"traceId": "4bf92f3577b34da6a3ce929d0e0e4736"' "$TMP/spans.jsonl" &&
   grep '4bf92f3577b34da6a3ce929d0e0e4736' "$TMP/spans.jsonl" |
       grep -q '"parentSpanId": "00f067aa0ba902b7"'; then
    pass "a traceparent joins the caller's trace as a child of its span"
else
    fail "traceparent: $(tail -1 "$TMP/spans.jsonl")"
fi

code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
       -H "Content-Type: application/json" -d '{"messages":"not a list"}')
wait_spans 3 || true
[ "$code" = 400 ] && tail -1 "$TMP/spans.jsonl" | grep -q '"intValue": "400"' \
    && pass "a refused request is a span with status 400" \
    || fail "400 span: code $code, $(tail -1 "$TMP/spans.jsonl")"

# Two requests on one kept-alive connection: each span carries its own
# reply's status, not the connection's first.
span_status() {
    sed -n 's/.*"http.response.status_code", "value": {"intValue": "\([0-9]*\)".*/\1/p'
}
curl -s -m 60 -o /dev/null -w '%{http_code} %{num_connects}\n' -X POST \
     "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
     -d '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":2,"temperature":0}' \
     --next -s -m 60 -o /dev/null -w '%{http_code} %{num_connects}\n' -X POST \
     "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
     -d '{"messages":"not a list"}' > "$TMP/ka.txt"
wait_spans 5 || true
ka=$(tr -d '\r' < "$TMP/ka.txt" | tr '\n' ' ')   # a native curl.exe writes CRLF
st=$(tail -2 "$TMP/spans.jsonl" | span_status | tr '\n' ' ')
[ "$ka" = "200 1 400 0 " ] && [ "$st" = "200 400 " ] \
    && pass "one kept-alive connection: each request's span has its own status" \
    || fail "kept-alive spans: replies '$ka' (code, new connections), span statuses '$st'"

# The encoder routes are spans too: on this decoder model /v1/rerank and
# /v1/systemone answer 501, each a span with its route and status.
for r in rerank systemone; do
    curl -s -o /dev/null -X POST "http://127.0.0.1:$PORT/v1/$r" \
        -H "Content-Type: application/json" \
        -d '{"query":"q","documents":["a"],"state":{},"questions":{"a":{}}}'
done
wait_spans 7 || true
grep '"name": "POST /v1/rerank"' "$TMP/spans.jsonl" | grep -q '"intValue": "501"' &&
    grep '"name": "POST /v1/systemone"' "$TMP/spans.jsonl" | grep -q '"intValue": "501"' \
    && pass "the encoder routes are spans (rerank, systemone: 501 on a decoder model)" \
    || fail "encoder spans: $(tail -2 "$TMP/spans.jsonl")"

curl -s "http://127.0.0.1:$PORT/v1/config" |
    grep -q "\"otlp_endpoint\":\"http://127.0.0.1:$SINK_PORT\"" \
    && pass "/v1/config names the endpoint" || fail "/v1/config: no otlp_endpoint"
ex=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_otlp_spans_exported_total/{print $2}')
[ "${ex:-0}" -ge 3 ] && pass "/metrics counts the exported spans ($ex)" \
    || fail "exported metric '$ex'"

stop_server() {  # stop_server <what> <max seconds>: SIGTERM, expect exit 0 in time
    local t0 t1 rc
    t0=$(date +%s%N)
    kill -TERM "$SERVER_PID"
    for _ in $(seq 1 $(( $2 * 10 ))); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.1; done
    t1=$(date +%s%N)
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        fail "$1: still running $2 s after SIGTERM"; return
    fi
    wait "$SERVER_PID"; rc=$?; SERVER_PID=
    [ "$rc" = 0 ] && pass "$1: SIGTERM exits 0 in $(( (t1 - t0) / 1000000 )) ms" \
        || fail "$1: SIGTERM exit code $rc"
}

# SIGTERM while a request runs: the drain lets it finish, and its span
# still reaches the collector before the process exits.
body='{"messages":[{"role":"user","content":"Tell a long story."}],'
body+='"max_tokens":400,"temperature":0,"ignore_eos":true}'
curl -s -m 60 -o "$TMP/d.json" -w '%{http_code}' -X POST \
    "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d "$body" > "$TMP/d.code" &
D=$!
sleep 0.5
stop_server "drain" 40
wait "$D"
id=$(sed -n 's/.*"id":"\(chatcmpl-[0-9a-f]*\)".*/\1/p' "$TMP/d.json")
if [ "$(cat "$TMP/d.code")" = 200 ] && [ -n "$id" ] &&
   grep -q "\"stringValue\": \"$id\"" "$TMP/spans.jsonl"; then
    pass "a request that ends in the shutdown drain is exported too"
else
    n=$(wc -l < "$TMP/spans.jsonl")
    fail "drained request: code '$(cat "$TMP/d.code")' id '$id', $n spans at the sink"
fi
grep -q 'ERROR: AddressSanitizer\|ERROR: LeakSanitizer\|runtime error:' "$TMP/server.log" &&
    fail "sanitizer report in the server log"

# With --trace-requests the span carries the request's recorded path:
# events (admit, started, first_token, done, end) and the counts.
start_server "$TMP/server-tr.log" "" --trace-requests --parallel 2
: > "$TMP/spans.jsonl"
chat "$TMP/t"
id=$(sed -n 's/.*"id":"\(chatcmpl-[0-9a-f]*\)".*/\1/p' "$TMP/t.json")
wait_spans 1 || true
msg="--trace-requests: the span carries admit, started, first_token, done and end events"
python3 - "$TMP/spans.jsonl" "$id" <<'PY' && pass "$msg and the step count" \
    || fail "traced span: $(tail -1 "$TMP/spans.jsonl" | head -c 600)"
import json, sys
spans = [json.loads(l) for l in open(sys.argv[1])]
def ours(x):
    return any(a["key"] == "gen_ai.response.id" and a["value"]["stringValue"] == sys.argv[2]
               for a in x["attributes"])
s = [x for x in spans if ours(x)][0]
names = [e["name"] for e in s["events"]]
t = [int(e["timeUnixNano"]) for e in s["events"]]
a = {x["key"]: x["value"] for x in s["attributes"]}
ok = names[:2] == ["admit", "started"] and "first_token" in names and names[-2:] == ["done", "end"]
ok = ok and t == sorted(t)
ok = ok and int(s["startTimeUnixNano"]) <= t[0] and t[-1] <= int(s["endTimeUnixNano"])
ok = ok and int(a["davros.trace.steps"]["intValue"]) > 0
ok = ok and int(a["davros.trace.token_messages"]["intValue"]) > 0
sys.exit(0 if ok else 1)
PY
stop_server "with --trace-requests" 10

# The same under --isolate-engine: the steps run in the engine process,
# which counts them for the request (its ring holds their records).
case "$(uname -s)" in MINGW*|MSYS*|CYGWIN*) ISO_OK= ;; *) ISO_OK=1 ;; esac
if [ -n "$ISO_OK" ]; then
    start_server "$TMP/server-tri.log" "" --trace-requests --parallel 2 --isolate-engine
    : > "$TMP/spans.jsonl"
    chat "$TMP/ti"
    id=$(sed -n 's/.*"id":"\(chatcmpl-[0-9a-f]*\)".*/\1/p' "$TMP/ti.json")
    wait_spans 1 || true
    python3 - "$TMP/spans.jsonl" "$id" <<'PY' \
        && pass "--isolate-engine: the span counts the engine process's steps" \
        || fail "isolated traced span: $(tail -1 "$TMP/spans.jsonl" | head -c 400)"
import json, sys
spans = [json.loads(l) for l in open(sys.argv[1])]
s = [x for x in spans if any(a["key"] == "gen_ai.response.id" and
                             a["value"]["stringValue"] == sys.argv[2] for a in x["attributes"])][0]
a = {x["key"]: x["value"] for x in s["attributes"]}
steps, rows = int(a["davros.trace.steps"]["intValue"]), int(a["davros.trace.step_rows"]["intValue"])
sys.exit(0 if steps > 0 and rows >= steps else 1)
PY
    stop_server "with --trace-requests --isolate-engine" 10
fi

# An embedding model (DAVROS_EMBED_MODEL, a bert GGUF; skipped when unset):
# /v1/embeddings is a span with status 200, its id, the input tokens and
# the queue time, and with --trace-requests its admit, started, done and end.
if [ -n "${DAVROS_EMBED_MODEL:-}" ]; then
    MODEL_CHAT=$MODEL; MODEL=$DAVROS_EMBED_MODEL
    start_server "$TMP/server-emb.log" "" --trace-requests
    : > "$TMP/spans.jsonl"
    curl -s -o "$TMP/e.json" -X POST "http://127.0.0.1:$PORT/v1/embeddings" \
        -H "Content-Type: application/json" -d '{"input":["hello world","a second input"]}'
    wait_spans 1 || true
    msg="/v1/embeddings: a span with status 200, the request id, input tokens, queue time"
    python3 - "$TMP/spans.jsonl" "$TMP/e.json" <<'PY' && pass "$msg and its events" \
        || fail "embeddings span: $(tail -1 "$TMP/spans.jsonl" | head -c 600)"
import json, sys
s = json.loads(open(sys.argv[1]).readline())
u = json.load(open(sys.argv[2]))["usage"]["prompt_tokens"]
a = {x["key"]: x["value"] for x in s["attributes"]}
names = [e["name"] for e in s.get("events", [])]
sys.exit(0 if s["name"] == "POST /v1/embeddings"
         and a["http.response.status_code"]["intValue"] == "200"
         and a["gen_ai.response.id"]["stringValue"].startswith("embd-")
         and int(a["gen_ai.usage.input_tokens"]["intValue"]) == u and "davros.queue_time_s" in a
         and names == ["admit", "started", "done", "end"] else 1)
PY
    stop_server "embedding model" 10
    MODEL=$MODEL_CHAT
else
    echo "  (DAVROS_EMBED_MODEL unset: the /v1/embeddings span is not checked)"
fi

# The collector goes away and its name takes 3 s to resolve: requests are
# served as before, the server's loop does not wait for the lookup, and
# spans are dropped and counted.
kill "$SINK_PID"; wait "$SINK_PID" 2>/dev/null; SINK_PID=
start_server "$TMP/server2.log" DAVROS_TEST_OTLP_RESOLVE_DELAY=3000
stalls() { curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_loop_stalls_total/{print $2}'; }
st0=$(stalls)
t0=$(date +%s%N)
chat "$TMP/c"
t1=$(date +%s%N)
ms=$(( (t1 - t0) / 1000000 ))
[ "$(cat "$TMP/c.code")" = 200 ] && grep -q Paris "$TMP/c.json" \
    && pass "with the collector down a request is served ($ms ms)" \
    || fail "collector down: $(cat "$TMP/c.code")"
for _ in $(seq 1 50); do
    curl -s -o /dev/null -w '%{time_total}\n' -m 10 "http://127.0.0.1:$PORT/health"
    sleep 0.1
done > "$TMP/health.txt"
slow=$(awk '$1 > 0.5 {n++} END {print n + 0}' "$TMP/health.txt")   # BSD wc pads its count
max=$(sort -g "$TMP/health.txt" | tail -1)
st=$(( $(stalls) - ${st0:-0} ))
[ "$slow" = 0 ] && [ "$st" = 0 ] \
    && pass "a slow collector lookup never holds the server's loop (/health max ${max}s over 5 s)" \
    || fail "slow lookup: $slow /health answers over 0.5 s (max ${max}s), $st loop stalls"
dr=0
for _ in $(seq 1 80); do
    dr=$(curl -s "http://127.0.0.1:$PORT/metrics" |
         awk '/^davros_otlp_spans_dropped_total/{print $2}')
    [ "${dr:-0}" -ge 1 ] && break
    sleep 0.1
done
[ "${dr:-0}" -ge 1 ] && pass "the lost span is counted (davros_otlp_spans_dropped_total $dr)" \
    || fail "dropped metric '$dr'"
stop_server "slow collector lookup" 5
grep -q 'ERROR: AddressSanitizer\|ERROR: LeakSanitizer\|runtime error:' "$TMP/server2.log" &&
    fail "sanitizer report in the server log"

# A collector that takes connections and never answers: every batch waits
# out its 2 s, and spans queue up behind it (refused requests are spans
# too). A last flush of 2 s per batch would hold SIGTERM for 8 s or more.
python3 -c 'import socket, sys, time
s = socket.socket(); s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
s.bind(("127.0.0.1", int(sys.argv[1]))); s.listen(1024); time.sleep(600)' "$SINK_PORT" &
SINK_PID=$!
sleep 0.5
start_server "$TMP/server3.log"
for _ in $(seq 1 400); do
    curl -s -o /dev/null -m 5 -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" -d '{"messages":"not a list"}'
done
stop_server "silent collector, 400 spans queued" 5
kill "$SINK_PID"; wait "$SINK_PID" 2>/dev/null; SINK_PID=
grep -q 'ERROR: AddressSanitizer\|ERROR: LeakSanitizer\|runtime error:' "$TMP/server3.log" &&
    fail "sanitizer report in the server log"

echo
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
