#!/usr/bin/env bash
# tests/e2e_otlp.sh: --otlp-endpoint sends a span per generation request to
# an OpenTelemetry collector (OTLP/HTTP JSON), here a 40-line Python sink
# that records every POST to /v1/traces. Checks:
#   - a chat request becomes one SERVER span "POST /v1/chat/completions"
#     with status 200, the request id and token counts;
#   - a request with a W3C traceparent joins that trace, as a child of the
#     caller's span;
#   - a refused request (400) is a span too, with its status;
#   - /v1/config names the endpoint; /metrics counts the exported spans;
#   - with the collector gone, requests are still served at once and
#     davros_otlp_spans_dropped_total counts the lost spans;
#   - SIGTERM flushes the queue and exits 0.
# Usage: tests/e2e_otlp.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_otlp.sh <model.gguf>}"
BIN="./davros"
PORT=$((24000 + $$ % 10000))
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
        ok = self.path == "/v1/traces" and self.headers.get("Content-Type", "").startswith("application/json")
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

"$BIN" --model "$MODEL" --port "$PORT" --server --web-ui off --metrics --no-update-check --threads 2 \
    --otlp-endpoint "http://127.0.0.1:$SINK_PORT" > "$TMP/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 240); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
    sleep 0.25
done

chat() {  # chat <out> [header]: a short chat request
    curl -s -m 60 -o "$1.json" -w '%{http_code}' ${2:+-H "$2"} -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":8,"temperature":0}' > "$1.code"
}
spans_with() { grep -c "$1" "$TMP/spans.jsonl"; }
wait_spans() {  # wait_spans <n>: up to 5 s for n spans at the sink
    for _ in $(seq 1 50); do [ "$(wc -l < "$TMP/spans.jsonl")" -ge "$1" ] && return 0; sleep 0.1; done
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
   grep '4bf92f3577b34da6a3ce929d0e0e4736' "$TMP/spans.jsonl" | grep -q '"parentSpanId": "00f067aa0ba902b7"'; then
    pass "a traceparent joins the caller's trace as a child of its span"
else
    fail "traceparent: $(tail -1 "$TMP/spans.jsonl")"
fi

code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
       -H "Content-Type: application/json" -d '{"messages":"not a list"}')
wait_spans 3 || true
[ "$code" = 400 ] && tail -1 "$TMP/spans.jsonl" | grep -q '"intValue": "400"' \
    && pass "a refused request is a span with status 400" || fail "400 span: code $code, $(tail -1 "$TMP/spans.jsonl")"

curl -s "http://127.0.0.1:$PORT/v1/config" | grep -q "\"otlp_endpoint\":\"http://127.0.0.1:$SINK_PORT\"" \
    && pass "/v1/config names the endpoint" || fail "/v1/config: no otlp_endpoint"
ex=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_otlp_spans_exported_total/{print $2}')
[ "${ex:-0}" -ge 3 ] && pass "/metrics counts the exported spans ($ex)" || fail "exported metric '$ex'"

# The collector goes away: requests are served as before, spans are dropped.
kill "$SINK_PID"; wait "$SINK_PID" 2>/dev/null; SINK_PID=
t0=$(date +%s%N)
chat "$TMP/c"
t1=$(date +%s%N)
ms=$(( (t1 - t0) / 1000000 ))
[ "$(cat "$TMP/c.code")" = 200 ] && grep -q Paris "$TMP/c.json" \
    && pass "with the collector down a request is served ($ms ms)" || fail "collector down: $(cat "$TMP/c.code")"
dr=0
for _ in $(seq 1 40); do
    dr=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_otlp_spans_dropped_total/{print $2}')
    [ "${dr:-0}" -ge 1 ] && break
    sleep 0.1
done
[ "${dr:-0}" -ge 1 ] && pass "the lost span is counted (davros_otlp_spans_dropped_total $dr)" \
    || fail "dropped metric '$dr'"

kill -TERM "$SERVER_PID"
for _ in $(seq 1 80); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
if kill -0 "$SERVER_PID" 2>/dev/null; then fail "still running 20 s after SIGTERM"
else
    wait "$SERVER_PID"; rc=$?; SERVER_PID=
    [ "$rc" = 0 ] && pass "SIGTERM: exit 0" || fail "SIGTERM: exit code $rc"
fi
if grep -q 'ERROR: AddressSanitizer\|ERROR: LeakSanitizer\|runtime error:' "$TMP/server.log"; then
    fail "sanitizer report in the server log"
fi

echo
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
