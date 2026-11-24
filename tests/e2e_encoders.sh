#!/usr/bin/env bash
# shellcheck disable=SC2015  # pass and fail always succeed: A && pass || fail is if-then-else
# tests/e2e_encoders.sh — ModernBERT, /v1/rerank and /v1/systemone against
# llama.cpp (2026-11-24). The models are F32 GGUFs from llama.cpp's
# converter; each check is skipped when its variable is unset:
#   DAVROS_MODERNBERT_EMBED   nomic-ai/modernbert-embed-base
#   DAVROS_MODERNBERT_RERANK  Alibaba-NLP/gte-reranker-modernbert-base
#   DAVROS_DECISION_MODEL     convaiinnovations/laya typed-decisions
# The references are llama.cpp 7d7f028 (-fa off) outputs for the same
# requests (tests/assets/encoder_ref/README.md):
#   - davros --embed and /v1/embeddings: the token ids and counts llama.cpp
#     tokenizes, cosine > 0.99999 and |diff| < 1e-4 per input;
#   - /v1/rerank (Jina and TEI shapes): equal order, usage and texts,
#     scores within 1e-3; a model without a rank head answers 501;
#   - /v1/systemone: statuses and error messages equal, usage, choices,
#     legends and key order equal, log probabilities within 1e-3 (up to
#     their constant); chat 501; /v1/models output_modalities ["decisions"].
# Usage: tests/e2e_encoders.sh
set -u
BIN="./davros"
PY="${PYTHON:-python3}"
REF=tests/assets/encoder_ref
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
cleanup() { [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null; find "$TMP" -delete 2>/dev/null; }
trap cleanup EXIT

start() {
    PORT=${E2E_PORT:-$((24000 + RANDOM % 10000))}
    $BIN --model "$1" --port "$PORT" --server --web-ui off --no-update-check > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        sleep 0.5
    done
    return 1
}
stop() { kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=; }
have() { [ -n "${1:-}" ] && [ -f "$1" ]; }

# ── ModernBERT embeddings ──────────────────────────────────────────────────
if ! have "${DAVROS_MODERNBERT_EMBED:-}"; then
    echo "  (DAVROS_MODERNBERT_EMBED not set: embedding checks skipped)"
else
    $BIN --model "$DAVROS_MODERNBERT_EMBED" --embed "$(cat $REF/embed_inputs.txt)" --no-update-check \
        2>/dev/null | grep -E '^-?[0-9]' > "$TMP/cli.txt"
    start "$DAVROS_MODERNBERT_EMBED" || fail "embedding server starts"
    "$PY" - "$PORT" "$REF" "$TMP/srv.json" <<'PY' > "$TMP/tok.txt"
import json, sys, urllib.request
port, ref, out = sys.argv[1], sys.argv[2], sys.argv[3]
texts = [l for l in open(f"{ref}/embed_inputs.txt").read().split("\n") if l]
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as f: return json.loads(f.read())
json.dump(post("/v1/embeddings", {"input": texts}), open(out, "w"))
# davros /tokenize adds BOS only; the encoder's input also ends in [SEP].
for t in texts: print(json.dumps(post("/tokenize", {"prompt": t, "add_special_tokens": False})["tokens"]))
PY
    stop
    r=$("$PY" - "$REF" "$TMP" <<'PY'
import json, math, sys
ref, d = sys.argv[1], sys.argv[2]
want = json.load(open(f"{ref}/embed_modernbert_llamacpp.json"))
toks = [json.loads(l) for l in open(f"{d}/tok.txt")]
cli = [[float(x) for x in l.split()] for l in open(f"{d}/cli.txt")]
srv = [e["embedding"] for e in json.load(open(f"{d}/srv.json"))["data"]]
cos = lambda u, v: sum(x * y for x, y in zip(u, v)) / math.sqrt(sum(x * x for x in u) * sum(y * y for y in v))
usage = json.load(open(f"{d}/srv.json"))["usage"]["prompt_tokens"]
ok = [t[1:-1] for t in want["tokens"]] == toks and usage == sum(len(t) for t in want["tokens"])
ok = ok and len(cli) == len(srv) == len(want["embeddings"])
worst = 0.0
for a, b, w in zip(cli, srv, want["embeddings"]):
    worst = max(worst, max(abs(x - y) for x, y in zip(a, w)), max(abs(x - y) for x, y in zip(b, w)))
    ok = ok and cos(a, w) > 0.99999 and cos(b, w) > 0.99999
print(("ok" if ok and worst < 1e-4 else "bad") + " %.3g" % worst)
PY
)
    case "$r" in ok*) pass "modern-bert: tokens and embeddings equal llama.cpp's (max diff ${r#ok })" ;;
                 *) fail "modern-bert embeddings ($r)" ;; esac
fi

# ── /v1/rerank ─────────────────────────────────────────────────────────────
if ! have "${DAVROS_MODERNBERT_RERANK:-}"; then
    echo "  (DAVROS_MODERNBERT_RERANK not set: rerank checks skipped)"
else
    start "$DAVROS_MODERNBERT_RERANK" || fail "rerank server starts"
    r=$("$PY" - "$PORT" "$REF" <<'PY'
import json, sys, urllib.request
port, ref = sys.argv[1], sys.argv[2]
reqs = json.load(open(f"{ref}/rerank_requests.json"))
want_all = json.load(open(f"{ref}/rerank_gte_llamacpp.json"))
ok, worst = True, 0.0
for path, body, (_, want) in zip(["/v1/rerank", "/rerank", "/v1/reranking"], reqs, want_all):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as f: got = json.loads(f.read())
    tei = isinstance(want, list)
    gl, wl = (got, want) if tei else (got["results"], want["results"])
    ok = ok and (tei or got["usage"] == want["usage"]) and isinstance(got, list) == tei
    ok = ok and [x["index"] for x in gl] == [x["index"] for x in wl]
    ok = ok and [x.get("text") for x in gl] == [x.get("text") for x in wl]
    k = "score" if tei else "relevance_score"
    worst = max([worst] + [abs(a[k] - b[k]) for a, b in zip(gl, wl)])
print(("ok" if ok and worst < 1e-3 else "bad") + " %.3g" % worst)
PY
)
    case "$r" in ok*) pass "rerank: Jina and TEI shapes equal llama.cpp's (max diff ${r#ok })" ;;
                 *) fail "rerank ($r)" ;; esac
    code=$(curl -s -o "$TMP/bad.out" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/rerank" \
           -H "Content-Type: application/json" -d '{"documents":["a"]}')
    [ "$code" = 400 ] && grep -q '"query\\" must be provided' "$TMP/bad.out" && pass "rerank: no query 400" \
        || fail "rerank: no query 400 ($code $(cat "$TMP/bad.out"))"
    stop
    if have "${DAVROS_MODERNBERT_EMBED:-}"; then
        start "$DAVROS_MODERNBERT_EMBED"
        code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/rerank" \
               -H "Content-Type: application/json" -d '{"query":"q","documents":["a"]}')
        [ "$code" = 501 ] && pass "rerank on a model without a rank head: 501" || fail "rerank 501 ($code)"
        stop
    fi
fi

# ── /v1/systemone ──────────────────────────────────────────────────────────
if ! have "${DAVROS_DECISION_MODEL:-}"; then
    echo "  (DAVROS_DECISION_MODEL not set: systemone checks skipped)"
else
    start "$DAVROS_DECISION_MODEL" || fail "decision server starts"
    r=$("$PY" - "$PORT" "$REF" <<'PY'
import json, math, sys, urllib.request
port, ref = sys.argv[1], sys.argv[2]
reqs = json.load(open(f"{ref}/systemone_requests.json"))
want_all = json.load(open(f"{ref}/systemone_llamacpp.json"))
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=300) as f: return f.status, json.loads(f.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read() or b"{}")
bad, worst = [], 0.0
for i, body in enumerate(reqs):
    st, got = post("/v1/systemone", body)
    ws, want = want_all[i]
    if st != ws or (st != 200 and got["error"]["message"] != want["error"]["message"]):
        bad.append(f"req {i}: {st} {got}"); continue
    if st != 200: continue
    if got["usage"] != want["usage"]: bad.append(f"req {i} usage {got['usage']}")
    for qid, wa in want["answers"].items():
        ga = got["answers"].get(qid, {})
        for k in ("type", "choice", "legend"):
            if ga.get(k) != wa.get(k): bad.append(f"req {i} {qid} {k}")
        if "noul" in wa: worst = max(worst, abs(ga["noul"] - wa["noul"]))
        wp, gp = wa.get("probabilities", {}), ga.get("probabilities", {})
        if list(wp) != list(gp): bad.append(f"req {i} {qid} keys"); continue
        if wp:
            # Compare log p up to its constant: tiny probabilities (1e-6)
            # carry the same information as large ones there.
            dl = [math.log(gp[k]) - math.log(v) for k, v in wp.items()]
            c = sum(dl) / len(dl)
            worst = max([worst] + [abs(x - c) for x in dl])
n = len(reqs)
st, got = post("/v1/chat/completions", {"messages": [{"role": "user", "content": "hi"}]})
if st != want_all[n][0] or got["error"]["message"] != want_all[n][1]["error"]["message"]: bad.append(f"chat {st}")
st, got = post("/v1/systemone", {"questions": {}})
if st != want_all[n + 1][0] or got["error"]["message"] != want_all[n + 1][1]["error"]["message"]: bad.append("no state")
m = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models").read())
if m["data"][0]["architecture"]["output_modalities"] != ["decisions"]: bad.append("modalities")
print(("ok" if not bad and worst < 1e-3 else "bad " + "; ".join(bad)) + " %.3g" % worst)
PY
)
    case "$r" in ok*) pass "systemone: answers and errors equal llama.cpp's (max score diff ${r#ok })" ;;
                 *) fail "systemone ($r)" ;; esac
    stop
fi
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" -eq 0 ]
