#!/usr/bin/env bash
# shellcheck disable=SC2015  # pass and fail always succeed: A && pass || fail is if-then-else
# tests/e2e_encoders.sh — ModernBERT, XLM-RoBERTa, /v1/rerank and
# /v1/systemone against llama.cpp (2026-11-24, XLM-R 2026-11-25). The
# models are F32 GGUFs from llama.cpp's converter; each section is skipped
# when its variable is unset, and the script fails when all are:
#   DAVROS_MODERNBERT_EMBED   nomic-ai/modernbert-embed-base
#   DAVROS_MODERNBERT_RERANK  Alibaba-NLP/gte-reranker-modernbert-base
#   DAVROS_DECISION_MODEL     convaiinnovations/laya typed-decisions
#   DAVROS_XLMR_EMBED         BAAI/bge-m3
#   DAVROS_XLMR_RERANK        BAAI/bge-reranker-v2-m3
#   DAVROS_QWEN3_RERANK       Qwen/Qwen3-Reranker-0.6B (a causal reranker, arch qwen3)
#   DAVROS_LAYA_MODEL         typed-decisions as tools/convert_laya.sh writes it (F32)
#   DAVROS_NEOBERT_EMBED      chandar-lab/NeoBERT (MIT), llama.cpp's converter, F32
#   DAVROS_EUROBERT_EMBED     EuroBERT/EuroBERT-210m (Apache-2.0), F32 as a mean-pooled
#                             EuroBertModel (tests/assets/encoder_ref/README.md)
# The references are llama.cpp 7d7f028 (-fa off) outputs for the same
# requests (tests/assets/encoder_ref/README.md):
#   - davros --embed and /v1/embeddings: the token ids and counts llama.cpp
#     tokenizes, cosine > 0.99999 and |diff| < 1e-4 per input;
#   - /v1/rerank (Jina and TEI shapes): equal order, usage and texts,
#     scores within 1e-3; a model without a rank head answers 501;
#   - /v1/systemone: statuses and error messages equal, usage, choices,
#     legends and key order equal, log probabilities within 1e-3 (up to
#     their constant); chat 501; /v1/models output_modalities ["decisions"];
#   - limits (rerank, systemone, embeddings): a request over
#     --encoder-max-tokens answers 400 at once, a request past half of
#     --step-timeout stops with 503 and the server stays up, a client that
#     hangs up frees the engine within 2 s;
#     repeated keys count once (the last one sent); files / images not
#     an array 400; a 1 MB instruction is cut and answered; a 1 MB rerank
#     query is "longer than the model's context"; U+0000 in rerank 400;
#     /v1/systemone/batch: a state or a question over 50000 characters
#     413 and a batch over the budget 400, all at once; with no budget, a
#     hang-up ends a long parse and SIGTERM during one exits in 5 s;
#   - XLM-R: the SentencePiece Unigram ids equal llama.cpp's /tokenize on
#     97 texts; embeddings and rerank scores within 1e-5 of transformers
#     float32 (rerank scores within 1e-4 on a GPU, E2E_DEVICE; llama.cpp's
#     CPU GELU goes through F16, 5e-4 and 2.4e-2 away from both: its values
#     only within 1e-3 and 5e-2), its ids, usage and order equal; the token
#     budget, deadline and hang-up hold for it too;
#     a GGUF with a tokenizer model davros lacks is refused at load, and so
#     is an encoder whose tokenizer does not load (--embed and --server).
#   - laya's max_len (DAVROS_LAYA_MODEL): a long text state, a long list
#     state and a short one take laya 0.4.15's input_tokens and its fp32
#     probabilities within 1e-5; options past max_len answer 400;
#   - Qwen3-Reranker: order and usage equal llama.cpp's in both shapes,
#     scores (p("yes")) within 1e-5 of transformers float32 and 1e-3 of
#     llama.cpp; chat completions 501, a CLI prompt refused, and davros
#     batch --parallel 4 answers every /v1/rerank line 200.
# E2E_DEVICE (e.g. vulkan or vulkan:1): every server runs with --device
# $E2E_DEVICE and must say the encoder is on the device; the same checks
# and tolerances then hold for the GPU's layers (but XLM-R rerank against
# transformers, 1e-4: 1.5e-5 on a UHD 630, 8.1e-6 on the CPU), and at the
# end each set model answers the reference requests once on the device
# and once on the CPU, and the two must agree within those tolerances
# (embeddings 1e-4, rerank scores 1e-3, systemone log probabilities 1e-3).
# E2E_SERVER_ARGS: extra flags for every server ("--isolate-engine": the
# same checks with the encoder in the engine process, and each server holds
# a small part of the engine process's memory: the heads, not the weights).
# Usage: tests/e2e_encoders.sh
set -u
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PY="${PYTHON:-python3}"
REF=tests/assets/encoder_ref
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
cleanup() { [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null; find "$TMP" -delete 2>/dev/null; }
trap cleanup EXIT

ALL_MODELS="${DAVROS_MODERNBERT_EMBED:-}${DAVROS_MODERNBERT_RERANK:-}${DAVROS_DECISION_MODEL:-}"
ALL_MODELS="$ALL_MODELS${DAVROS_XLMR_EMBED:-}${DAVROS_XLMR_RERANK:-}${DAVROS_QWEN3_RERANK:-}"
ALL_MODELS="$ALL_MODELS${DAVROS_LAYA_MODEL:-}${DAVROS_NEOBERT_EMBED:-}${DAVROS_EUROBERT_EMBED:-}"
if [ -z "$ALL_MODELS" ]; then
    echo "  [FAIL] no model: set DAVROS_MODERNBERT_EMBED, DAVROS_MODERNBERT_RERANK, DAVROS_DECISION_MODEL," \
         "DAVROS_XLMR_EMBED, DAVROS_XLMR_RERANK, DAVROS_QWEN3_RERANK, DAVROS_LAYA_MODEL," \
         "DAVROS_NEOBERT_EMBED and/or DAVROS_EUROBERT_EMBED"
    exit 1
fi

# start <model> [flags...]: with --device $E2E_DEVICE when set (CPU_ONLY=1: never), and
# --placement single there, so the encoder is on the device whatever auto would pick.
start() {
    PORT=${E2E_PORT:-$((24000 + RANDOM % 8000))}
    local m=$1 dev=${E2E_DEVICE:-}
    shift
    [ "${CPU_ONLY:-0}" = 1 ] && dev=
    # shellcheck disable=SC2086  # E2E_SERVER_ARGS is a flag list
    $BIN --model "$m" --port "$PORT" --server --web-ui off --no-update-check \
        ${dev:+--device "$dev" --placement single} ${E2E_SERVER_ARGS:-} "$@" \
        > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        if curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then
            [ -z "$dev" ] && return 0
            grep -q "encoder on the device" "$TMP/server.log" && return 0
            echo "  (the server did not put the encoder on $dev)"
            return 1
        fi
        sleep 0.5
    done
    stop   # a slow start would hold the port for the next server
    return 1
}
stop() { kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=; }
have() { [ -n "${1:-}" ] && [ -f "$1" ]; }

# lite <label>: under --isolate-engine (E2E_SERVER_ARGS), the running
# server read its model's header and heads only, not its weights: it says
# so, and holds less than a quarter of the engine process's anonymous
# memory. Nothing to check in process, or on Windows (no /proc).
lite() {
    case " ${E2E_SERVER_ARGS:-} " in *" --isolate-engine "*) ;; *) return 0;; esac
    [ -r "/proc/$SERVER_PID/status" ] || return 0
    local kid sa ka
    kid=$(pgrep -P "$SERVER_PID" | head -1)
    sa=$(awk '/^RssAnon/{print $2}' "/proc/$SERVER_PID/status")
    ka=$(awk '/^RssAnon/{print $2}' "/proc/$kid/status" 2>/dev/null)
    if [ -n "$sa" ] && [ -n "$ka" ] && [ $((sa * 4)) -lt "$ka" ] &&
        grep -q 'the header only: the engine process loads the weights' "$TMP/server.log"; then
        pass "$1: the server holds $sa kB of anonymous memory, the engine process $ka kB"
    else
        fail "$1: not lite (server anonymous ${sa:-?} kB, engine process ${ka:-?} kB)"
    fi
}

# emb_limit <model> <label>, with <model>'s server running at the default
# flags: /v1/embeddings over --encoder-max-tokens answers 400 naming it;
# with no budget, a request past half of --step-timeout stops with 503 and
# the server stays up (it exited 70 at the watchdog before, 2026-11-26).
# 16 inputs (64032 tokens, under the 65536 cap): enough work to pass the
# 3 s deadline on a GPU too (E2E_DEVICE), which polls it between pieces.
emb_limit() {
    "$PY" -c 'import json; print(json.dumps({"input": ["word " * 4000] * 16}))' > "$TMP/emb-big.json"
    code=$(curl -s -o "$TMP/bad.out" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/embeddings" \
           -H "Content-Type: application/json" --data-binary @"$TMP/emb-big.json")
    [ "$code" = 400 ] && grep -qE -- 'the inputs hold [0-9]{5} tokens, more than one request may run \(--encoder-max-tokens 8192\); send fewer inputs per request or raise --encoder-max-tokens' \
        "$TMP/bad.out" && pass "$2: embeddings over the token budget 400 naming the total, the cap and the remedies" \
        || fail "$2: embeddings budget ($code $(head -c 200 "$TMP/bad.out"))"
    stop
    start "$1" --encoder-max-tokens 0 --step-timeout 6 || fail "$2: embedding server starts"
    r=$("$PY" - "$PORT" "$TMP/emb-big.json" 2>&1 <<'PY'
import sys, time, urllib.request, urllib.error
port, body = sys.argv[1], open(sys.argv[2], "rb").read()
r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/embeddings", data=body,
                           headers={"Content-Type": "application/json"})
t = time.time()
try:
    with urllib.request.urlopen(r, timeout=120) as f: st, out = f.status, f.read()
except urllib.error.HTTPError as e: st, out = e.code, e.read()
dt = time.time() - t
ok = st == 503 and b"--step-timeout" in out and 2.5 < dt < 5.5
print(("ok" if ok else "bad %d %s" % (st, out[:120])) + " %.1f s" % dt)
PY
)
    case "$r" in ok*) pass "$2: embeddings past half of --step-timeout 503 (${r#ok })" ;;
                 *) fail "$2: embeddings deadline ($(echo "$r" | tail -3))" ;; esac
    kill -0 "$SERVER_PID" 2>/dev/null && pass "$2: the embedding server is still up" \
        || fail "$2: the embedding server exited ($(grep -v '^\[API\]' "$TMP/server.log" | tail -2))"
    stop
}

# ── ModernBERT embeddings ──────────────────────────────────────────────────
if ! have "${DAVROS_MODERNBERT_EMBED:-}"; then
    echo "  (DAVROS_MODERNBERT_EMBED not set: embedding checks skipped)"
else
    $BIN --model "$DAVROS_MODERNBERT_EMBED" --embed "$(cat $REF/embed_inputs.txt)" --no-update-check \
        2>/dev/null | grep -E '^-?[0-9]' > "$TMP/cli.txt"
    start "$DAVROS_MODERNBERT_EMBED" || fail "embedding server starts"
    lite "embedding server"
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
    emb_limit "$DAVROS_MODERNBERT_EMBED" "modern-bert"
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
    start "$DAVROS_MODERNBERT_RERANK" --metrics --queue-size 32 || fail "rerank server starts"
    lite "rerank server"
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
    r=$("$PY" - "$PORT" <<'PY'
import json, sys, time, urllib.request, urllib.error
port = sys.argv[1]
def post(body, raw=None):
    data = raw if raw is not None else json.dumps(body).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/rerank", data=data,
                               headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=120) as f: return f.status, json.loads(f.read()), time.time() - t
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read() or b"{}"), time.time() - t
bad = []
st, got, dt = post({"query": "q", "documents": ["word " * 7000] * 64})
if st != 400 or "--encoder-max-tokens" not in got["error"]["message"] or dt > 10: bad.append(f"budget {st} {dt:.1f}")
st, got, _ = post({"query": "word " * 200000, "documents": ["a"]})
if st != 400 or "longer than the model's context" not in got["error"]["message"]: bad.append(f"1 MB query {st}")
for body in ({"query": "q", "documents": ["a\u0000b"]}, {"query": "q", "documents": [{"text": ["x", "a\u0000"]}]},
             {"query": "a\u0000b", "documents": ["a"]}):
    st, got, _ = post(body)
    if st != 400 or "U+0000" not in got["error"]["message"]: bad.append(f"nul {st}")
st, got, _ = post(None, raw=b'{"query":"q","documents":["a"],"documents":["x","y"]}')
if st != 200 or len(got["results"]) != 2: bad.append(f"repeated key {st}")
print("ok" if not bad else "bad " + "; ".join(bad))
PY
)
    [ "$r" = ok ] && pass "rerank: over the token budget 400, a 1 MB query too long, U+0000 400, a repeated key counts once" \
        || fail "rerank limits ($r)"
    # Concurrent requests (ENGINE_JOB_ENCODER, ROADMAP 3.21): 12 at once, while
    # a long one runs, share encoder passes (fewer device jobs than requests),
    # and each reply equals the request alone.
    r=$("$PY" - "$PORT" <<'PY'
import json, sys, threading, urllib.request
port = sys.argv[1]
def post(body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/rerank", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300) as f: return json.loads(f.read())["results"]
def jobs():
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30) as f:
        return sum(float(l.split()[-1]) for l in f.read().decode().splitlines()
                   if l.startswith("davros_device_jobs_total{"))
bodies = [{"query": f"question {i}", "documents": [f"doc {i} {j} " * (3 + j) for j in range(3)]}
          for i in range(12)]
alone = [post(b) for b in bodies]
j0 = jobs()
got = [None] * 12
long_t = threading.Thread(target=post, args=({"query": "q", "documents": ["word " * 900] * 8},))
long_t.start()
ts = [threading.Thread(target=lambda i=i: got.__setitem__(i, post(bodies[i]))) for i in range(12)]
for t in ts: t.start()
for t in ts + [long_t]: t.join()
n = jobs() - j0
same = sum(got[i] == alone[i] for i in range(12))
print("ok" if same == 12 and n < 13
      else f"bad: {same}/12 equal, {n:.0f} device jobs for 13 requests")
PY
)
    [ "$r" = ok ] \
        && pass "rerank: 12 concurrent requests share passes, each reply equals the request alone" \
        || fail "rerank concurrent ($r)"
    stop
    # A long request past half of --step-timeout stops with 503; one whose
    # client hangs up frees the engine; the server stays up either way.
    start "$DAVROS_MODERNBERT_RERANK" --encoder-max-tokens 0 --step-timeout 6 || fail "rerank server starts"
    r=$("$PY" - "$PORT" <<'PY'
import json, socket, sys, time, urllib.request, urllib.error
port = sys.argv[1]
# 16 documents: long enough to pass the 3 s deadline on a GPU too.
long_body = json.dumps({"query": "q", "documents": ["word " * 7000] * 16}).encode()
def post(data):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/rerank", data=data,
                               headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=120) as f: return f.status, f.read(), time.time() - t
    except urllib.error.HTTPError as e: return e.code, e.read(), time.time() - t
bad = []
st, body, dt = post(long_body)
if st != 503 or b"--step-timeout" not in body or not 2.5 < dt < 5.5: bad.append(f"deadline {st} {dt:.1f}")
s = socket.create_connection(("127.0.0.1", int(port)))
s.sendall(b"POST /v1/rerank HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
          b"Content-Length: %d\r\n\r\n" % len(long_body) + long_body)
time.sleep(1.0)
s.close()
# The engine is busy (429) until the cancelled job stops: within 2 s.
t0, st = time.time(), 0
while time.time() - t0 < 4.0 and st != 200:
    st, body, _ = post(json.dumps({"query": "q", "documents": ["a", "b"]}).encode())
    if st != 200: time.sleep(0.05)
if st != 200 or time.time() - t0 > 2.0: bad.append(f"after hang-up {st} {time.time() - t0:.1f}")
print("ok" if not bad else "bad " + "; ".join(bad))
PY
)
    [ "$r" = ok ] && pass "rerank: past half of --step-timeout 503, a hang-up frees the engine within 2 s" \
        || fail "rerank deadline and cancel ($r)"
    kill -0 "$SERVER_PID" 2>/dev/null && pass "rerank: the server is still up" || fail "rerank: the server exited"
    stop
    if have "${DAVROS_MODERNBERT_EMBED:-}"; then
        start "$DAVROS_MODERNBERT_EMBED"
        code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/rerank" \
               -H "Content-Type: application/json" -d '{"query":"q","documents":["a"]}')
        [ "$code" = 501 ] && pass "rerank on a model without a rank head: 501" || fail "rerank 501 ($code)"
        stop
    fi
fi

# ── Qwen3-Reranker (a causal reranker) ───────────────────────────────────
# A decoder runs on the CPU (the encoder's E2E_DEVICE layers do not apply).
if ! have "${DAVROS_QWEN3_RERANK:-}"; then
    echo "  (DAVROS_QWEN3_RERANK not set: Qwen3-Reranker checks skipped)"
else
    CPU_ONLY=1 start "$DAVROS_QWEN3_RERANK" || fail "Qwen3-Reranker server starts"
    lite "Qwen3-Reranker server"
    r=$("$PY" - "$PORT" "$REF" <<'PY'
import json, sys, urllib.request
port, ref = sys.argv[1], sys.argv[2]
reqs = json.load(open(f"{ref}/rerank_requests.json"))
want = json.load(open(f"{ref}/rerank_qwen3.json"))
ok, hf, ll = True, 0.0, 0.0
paths = ["/v1/rerank", "/rerank", "/v1/reranking"]
for path, body, (_, w), h in zip(paths, reqs, want["llamacpp"], want["hf"]):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300) as f: got = json.loads(f.read())
    tei = isinstance(w, list)
    gl, wl = (got, w) if tei else (got["results"], w["results"])
    k = "score" if tei else "relevance_score"
    ok = ok and (tei or got["usage"] == w["usage"])
    ok = ok and [x["index"] for x in gl] == [x["index"] for x in wl]
    ok = ok and [x.get("text") for x in gl] == [x.get("text") for x in wl]
    hf = max([hf] + [abs(x[k] - h[x["index"]]) for x in gl])
    ll = max([ll] + [abs(a[k] - b[k]) for a, b in zip(gl, wl)])
print(("ok" if ok and hf < 1e-5 and ll < 1e-3 else "bad") + " hf %.3g llama.cpp %.3g" % (hf, ll))
PY
)
    case "$r" in
        ok*) pass "qwen3-reranker: as llama.cpp, scores as transformers (${r#ok })" ;;
        *) fail "qwen3-reranker ($r)" ;;
    esac
    code=$(curl -s -o "$TMP/bad.out" -w '%{http_code}' -X POST \
           "http://127.0.0.1:$PORT/v1/chat/completions" \
           -H "Content-Type: application/json" -d '{"messages":[{"role":"user","content":"hi"}]}')
    [ "$code" = 501 ] && grep -q 'use /v1/rerank' "$TMP/bad.out" \
        && pass "qwen3-reranker: chat completions 501" \
        || fail "qwen3-reranker chat ($code $(head -c 200 "$TMP/bad.out"))"
    stop
    # davros batch --parallel 4: every /v1/rerank line answered 200, as with
    # an encoder (its requests run one at a time; the extra lines got 429).
    "$PY" - "$REF" "$TMP/rr-in.jsonl" <<'PY'
import json, sys
req = json.load(open(f"{sys.argv[1]}/rerank_requests.json"))[0]
with open(sys.argv[2], "w") as f:
    for i in range(4):
        f.write(json.dumps({"custom_id": "r%d" % i, "method": "POST", "url": "/v1/rerank",
                            "body": req}) + "\n")
PY
    timeout 600 $BIN batch "$TMP/rr-in.jsonl" "$TMP/rr-out.jsonl" --model "$DAVROS_QWEN3_RERANK" \
        --no-update-check --parallel 4 > "$TMP/rr-batch.log" 2>&1
    rc=$?
    n200=$("$PY" -c 'import json, sys
L = [json.loads(l)["response"] or {} for l in open(sys.argv[1])]
print(sum(1 for r in L if r.get("status_code") == 200))' "$TMP/rr-out.jsonl" 2>/dev/null)
    [ "$rc" = 0 ] && [ "$n200" = 4 ] && grep -q "causal reranker answers one" "$TMP/rr-batch.log" \
        && pass "qwen3-reranker: davros batch --parallel 4 answers every line 200" \
        || { fail "qwen3-reranker davros batch: rc $rc, $n200 of 4 answered 200"
             tail -2 "$TMP/rr-batch.log"; }
    $BIN --model "$DAVROS_QWEN3_RERANK" --prompt hi --max-tokens 1 --no-update-check \
        > "$TMP/gen.log" 2>&1
    rc=$?
    [ "$rc" = 1 ] && grep -q "it cannot generate text" "$TMP/gen.log" \
        && pass "qwen3-reranker: a CLI prompt is refused" \
        || fail "qwen3-reranker CLI ($rc $(tail -1 "$TMP/gen.log"))"
fi

# ── /v1/systemone ──────────────────────────────────────────────────────────
if ! have "${DAVROS_DECISION_MODEL:-}"; then
    echo "  (DAVROS_DECISION_MODEL not set: systemone checks skipped)"
else
    start "$DAVROS_DECISION_MODEL" || fail "decision server starts"
    lite "decision server"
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
    r=$("$PY" - "$PORT" <<'PY'
import json, sys, time, urllib.request, urllib.error
port = sys.argv[1]
def post(body, raw=None):
    data = raw if raw is not None else json.dumps(body).encode()
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/systemone", data=data,
                               headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=300) as f: return f.status, f.read(), time.time() - t
    except urllib.error.HTTPError as e: return e.code, e.read(), time.time() - t
bad = []
big = {"state": "x", "questions": {f"q{j}": {"type": "choice", "instructions": "p",
       "criteria": {f"o{i}": "d" * 50 for i in range(255)}} for j in range(64)}}
st, body, dt = post(big)
if st != 400 or b"--encoder-max-tokens" not in body or dt > 10: bad.append(f"budget {st} {dt:.1f}")
# Repeated keys: llama.cpp keeps the last (its JSON), so one option and one question each.
st, body, _ = post(None, raw=b'{"state":"the sky is blue","questions":{"a":{"type":"choice",'
                   b'"instructions":"colour?","criteria":{"red":null,"blue":null,"red":"the colour red"}}}}')
_, one, _ = post({"state": "the sky is blue", "questions": {"a": {"type": "choice", "instructions": "colour?",
                  "criteria": {"red": "the colour red", "blue": None}}}})
if st != 200 or body.count(b'"red"') != 1 or json.loads(body)["answers"] != json.loads(one)["answers"]:
    bad.append(f"repeated option {st} {body[:120]}")
st, body, _ = post(None, raw=b'{"state":"s","questions":{"b":{"type":"noul","instructions":"p"},'
                   b'"a":{"type":"noul","instructions":"q"},"b":{"type":"noul","instructions":"r"}}}')
_, one, _ = post({"state": "s", "questions": {"b": {"type": "noul", "instructions": "r"},
                                               "a": {"type": "noul", "instructions": "q"}}})
if st != 200 or list(json.loads(body)["answers"]) != ["b", "a"] or json.loads(body)["answers"] != json.loads(one)["answers"]:
    bad.append(f"repeated question {st} {body[:120]}")
q = {"a": {"type": "noul", "instructions": "p"}}
for k, v in (("files", "x"), ("images", {"a": 1})):
    st, body, _ = post({"state": "s", "questions": q, k: v})
    if st != 400 or json.loads(body)["error"]["message"] != f'"{k}" must be an array': bad.append(f"{k} {st}")
# A 1 MB instruction is cut to the head's budget and answered, as llama.cpp does.
st, body, _ = post({"state": "x", "questions": {"a": {"type": "noul", "instructions": "word " * 200000}}})
if st != 200: bad.append(f"1 MB instruction {st} {body[:120]}")
print("ok" if not bad else "bad " + "; ".join(bad))
PY
)
    [ "$r" = ok ] && pass "systemone: over the token budget 400, repeated keys count once, files not an array 400, a 1 MB instruction" \
        || fail "systemone limits ($r)"
    # /v1/systemone/batch (laya-serve's shape): each state's result is the
    # single route's answer for it, in order (bit for bit on the CPU; on a
    # device, E2E_DEVICE, each number within 1e-5: cuBLAS picks its kernels
    # by the pass's rows, which the batch shares); total_usage sums them; a
    # state's error names it; the states over --encoder-max-tokens together
    # get 400; more than 64 states or questions 413.
    r=$("$PY" - "$PORT" "$REF" "$([ -n "${E2E_DEVICE:-}" ] && echo 1e-5 || echo 0)" <<'PY'
import json, sys, urllib.request, urllib.error
port, ref, tol = sys.argv[1], sys.argv[2], float(sys.argv[3])
def close(a, b):
    if isinstance(a, float) and isinstance(b, float): return abs(a - b) <= tol
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(close(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(close(x, y) for x, y in zip(a, b))
    return a == b
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=300) as f: return f.status, json.loads(f.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read() or b"{}")
bad = []
req = json.load(open(f"{ref}/systemone_requests.json"))[0]
states = [req["state"], "short", {"k": [1, 2]}, req["state"] + " Second copy, longer."]
single = [post("/v1/systemone", {"state": s, "questions": req["questions"]})[1] for s in states]
st, got = post("/v1/systemone/batch", {"states": states, "questions": req["questions"]})
if st != 200 or not close(got.get("results"), single): bad.append(f"results {st}")
elif got["total_usage"] != {"input_tokens": sum(x["usage"]["input_tokens"] for x in single),
                            "output_tokens": 0}:
    bad.append(f"total_usage {got['total_usage']}")
q = {"a": {"type": "noul", "instructions": "p"}}
for body, want in (({"state": "x", "questions": q}, '"states" must be a non-empty array'),
                   ({"states": [], "questions": q}, '"states" must be a non-empty array'),
                   ({"states": ["x", None], "questions": q}, '"states" must not hold null'),
                   ({"states": ["x", "word " * 9000], "questions": q},
                    "states[1]: the prompt is longer than the model's context"),
                   ({"states": ["x"], "questions": {"a": {"type": "bad", "instructions": "p"}}},
                    'questions.a: "type" must be one of: choice, score, noul')):
    st, got = post("/v1/systemone/batch", body)
    if st != 400 or got["error"]["message"] != want: bad.append(f"{want[:20]}: {st} {got}")
# Over laya-serve's counts: 413, as laya-serve answers them.
many = {"q%d" % i: {"type": "noul", "instructions": "p"} for i in range(65)}
for body, want in (({"states": ["x"] * 65, "questions": q}, "too many states (at most 64)"),
                   ({"states": ["x"], "questions": many}, "too many questions (at most 64)")):
    st, got = post("/v1/systemone/batch", body)
    if st != 413 or got["error"]["message"] != want: bad.append(f"{want[:20]}: {st} {got}")
st, got = post("/v1/systemone/batch", {"states": ["word " * 3000] * 4, "questions": q})
if st != 400 or "send fewer states per request" not in got["error"]["message"]:
    bad.append(f"budget {st}")
print("ok" if not bad else "bad " + "; ".join(bad))
PY
)
    ok_msg="systemone/batch: each state's answers equal the single request's, total_usage,"
    ok_msg+=" errors name the state, token budget 400, 65 states or questions 413"
    [ "$r" = ok ] && pass "$ok_msg" \
        || fail "systemone/batch ($r)"
    # Bodies whose parse used to run minutes before their 400 (64 states
    # times a 7 MB instruction, 64 states of 7000 tokens times 64 questions,
    # 255 options of 28 KB): the size caps and the running token total now
    # answer them before the work.
    r=$("$PY" - "$PORT" <<'PY'
import json, sys, time, urllib.request, urllib.error
port = sys.argv[1]
def post(body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/systemone/batch",
                               data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=60) as f: st, out = f.status, f.read()
    except urllib.error.HTTPError as e: st, out = e.code, e.read()
    except Exception as e: st, out = -1, str(e).encode()
    return st, json.loads(out or b"{}").get("error", {}).get("message", out[:80]), time.time() - t
short = ["s%d" % i for i in range(64)]
crit = {("k%03d" % i) + "y" * 28000: "" for i in range(255)}
cases = (({"states": short, "questions": {"a": {"type": "noul", "instructions": "x " * 3500000}}},
          413, "questions.a: the question holds 7000033 characters (as compact JSON), "
               "more than 50000"),
         ({"states": ["word " * 7000] * 64,
           "questions": {"q%d" % i: {"type": "noul", "instructions": "Question %d?" % i}
                         for i in range(64)}},
          400, "send fewer states per request"),
         ({"states": short,
           "questions": {"c": {"type": "choice", "instructions": "pick", "criteria": crit}}},
          413, "questions.c: the question holds"),
         ({"states": ["x", "y" * 50001], "questions": {"a": {"type": "noul", "instructions": "p"}}},
          413, "states[1]: the state holds 50001 characters, more than 50000"))
bad, worst = [], 0.0
for body, want_st, want in cases:
    st, msg, dt = post(body)
    worst = max(worst, dt)
    if st != want_st or want not in str(msg) or dt > 3:
        bad.append(f"{want[:24]}: {st} {dt:.1f} s {msg}")
print(("ok" if not bad else "bad " + "; ".join(bad)) + " %.2f s" % worst)
PY
)
    ok_msg="systemone/batch: three bodies that parsed for minutes answer 400/413 at once,"
    ok_msg+=" a state over 50000 characters 413 (slowest ${r#ok })"
    case "$r" in ok*) pass "$ok_msg" ;;
                 *) fail "systemone/batch size caps ($r)" ;; esac
    stop
    # With no token budget (--encoder-max-tokens 0) the parse of 64 states
    # of 7000 tokens times 64 questions runs for tens of seconds: a client
    # that hangs up ends it within a second (no blocking-pool call is left
    # in flight), and SIGTERM during it exits within 5 s (it held the
    # process past the 28 s drain, 164 s, while the pool thread parsed on).
    start "$DAVROS_DECISION_MODEL" --encoder-max-tokens 0 --metrics ||
        fail "decision server (no budget) starts"
    "$PY" -c 'import json; print(json.dumps({"states": ["word " * 7000] * 64, "questions":
        {"q%d" % i: {"type": "noul", "instructions": "Question %d?" % i} for i in range(64)}}))' \
        > "$TMP/so-long.json"
    r=$("$PY" - "$PORT" "$TMP/so-long.json" <<'PY'
import socket, sys, time, urllib.request
port, data = int(sys.argv[1]), open(sys.argv[2], "rb").read()
def in_flight():
    page = urllib.request.urlopen(f"http://127.0.0.1:{port}/metrics", timeout=30).read().decode()
    return [int(l.split()[1]) for l in page.splitlines()
            if l.startswith("davros_blocking_pool_calls_in_flight ")][0]
s = socket.create_connection(("127.0.0.1", port))
s.sendall(b"POST /v1/systemone/batch HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
          b"Content-Length: %d\r\n\r\n" % len(data) + data)
time.sleep(1.5)
during = in_flight()
s.close()
t = time.time()
after = during
while after and time.time() - t < 1.0:
    time.sleep(0.05)
    after = in_flight()
print("ok" if during == 1 and after == 0
      else f"bad in flight {during} while parsing, {after} 1 s after the hang-up")
PY
)
    ok_msg="systemone/batch: a client that hangs up mid-parse ends the parse within 1 s"
    [ "$r" = ok ] && pass "$ok_msg" \
        || fail "systemone/batch hang-up ($r)"
    # The client keeps its connection open: the parse must end for the
    # shutdown, not for a hang-up, and the client reads its 503.
    "$PY" - "$PORT" "$TMP/so-long.json" > "$TMP/so-term.out" 2>&1 <<'PY' &
import socket, sys
port, data = int(sys.argv[1]), open(sys.argv[2], "rb").read()
s = socket.create_connection(("127.0.0.1", port))
s.settimeout(30)
s.sendall(b"POST /v1/systemone/batch HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
          b"Content-Length: %d\r\n\r\n" % len(data) + data)
try: print(s.recv(4096).split(b"\r\n")[0].decode())
except Exception as e: print(type(e).__name__)
PY
    CPID=$!
    sleep 2
    t0=$(date +%s%N)
    kill -TERM "$SERVER_PID"
    for _ in $(seq 1 100); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.1; done
    t1=$(date +%s%N)
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        fail "systemone/batch: still running 10 s after SIGTERM during a parse"
        stop
        kill "$CPID" 2>/dev/null; wait "$CPID" 2>/dev/null
    else
        wait "$SERVER_PID"; rc=$?; SERVER_PID=
        wait "$CPID" 2>/dev/null
        r=$(head -1 "$TMP/so-term.out")
        ms=$(( (t1 - t0) / 1000000 ))
        ok_msg="systemone/batch: SIGTERM during a parse exits 0 in $ms ms, the client gets 503"
        [ "$r" = "HTTP/1.1 503 Error" ] && [ "$rc" = 0 ] && [ "$ms" -lt 5000 ] \
            && pass "$ok_msg" \
            || fail "systemone/batch SIGTERM during a parse: rc $rc after $ms ms ($r)"
    fi
    # davros batch (the JSON-lines command) takes /v1/systemone and
    # /v1/systemone/batch lines and answers them as the server does. With
    # --parallel 4 every valid line is still answered 200 (an encoder runs
    # one request at a time; the extra lines got 429), and a line over the
    # server's 8 MiB body cap names the cap.
    "$PY" - "$REF" "$TMP/so-in.jsonl" <<'PY'
import json, sys
req = json.load(open(f"{sys.argv[1]}/systemone_requests.json"))[0]
with open(sys.argv[2], "w") as f:
    f.write(json.dumps({"custom_id": "b", "method": "POST", "url": "/v1/systemone/batch",
                        "body": {"states": [req["state"], "short"],
                                 "questions": req["questions"]}}) + "\n")
    for i in range(6):
        f.write(json.dumps({"custom_id": "s%d" % i, "method": "POST", "url": "/v1/systemone",
                            "body": {"state": "short", "questions": req["questions"]}}) + "\n")
    f.write(json.dumps({"custom_id": "big", "method": "POST", "url": "/v1/systemone",
                        "body": {"state": "x" * (9 << 20), "questions": req["questions"]}}) + "\n")
PY
    timeout 600 $BIN batch "$TMP/so-in.jsonl" "$TMP/so-out.jsonl" --model "$DAVROS_DECISION_MODEL" \
        --no-update-check --parallel 4 > "$TMP/so-batch.log" 2>&1
    rc=$?
    r=$("$PY" - "$TMP/so-out.jsonl" <<'PY'
import json, sys
L = [json.loads(l) for l in open(sys.argv[1])]
b, s = L[0]["response"], [x["response"] for x in L[1:7]]
ok = (len(L) == 8 and b["status_code"] == 200 and all(x and x["status_code"] == 200 for x in s) and
      len(b["body"]["results"]) == 2 and
      all(b["body"]["results"][1]["answers"] == x["body"]["answers"] for x in s) and
      L[7]["response"] is None and "larger than 8 MiB" in L[7]["error"]["message"])
print("ok" if ok else "bad " + "; ".join(str(x.get("response") and x["response"]["status_code"]) +
                                         " " + str(x["error"]) for x in L)[:300])
PY
)
    ok_msg="davros batch --parallel 4: /v1/systemone/batch and /v1/systemone lines answered as"
    ok_msg+=" the server does, an over-8 MiB line names the cap"
    [ "$rc" = 0 ] && [ "$r" = ok ] && pass "$ok_msg" \
        || { fail "davros batch systemone: rc $rc, $r"; tail -3 "$TMP/so-batch.log"; }
fi
# ── laya's max_len ─────────────────────────────────────────────────────────
# A file from tools/convert_laya.sh carries decision.max_len: each question's
# sequence is cut there as laya cuts it (llama.cpp's converter writes no
# such key, and its file is checked against llama.cpp above).
if ! have "${DAVROS_LAYA_MODEL:-}"; then
    echo "  (DAVROS_LAYA_MODEL not set: laya max_len checks skipped)"
else
    start "$DAVROS_LAYA_MODEL" --encoder-max-tokens 0 || fail "laya server starts"
    r=$("$PY" - "$PORT" "$REF" <<'PY'
import json, sys, urllib.request, urllib.error
port, ref = sys.argv[1], sys.argv[2]
d = json.load(open(f"{ref}/systemone_maxlen_laya.json"))
def post(body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/systemone",
                               data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=300) as f: return f.status, json.loads(f.read())
    except urllib.error.HTTPError as e: return e.code, json.loads(e.read() or b"{}")
bad, worst = [], 0.0
for body, want in zip(d["requests"], d["laya"]):
    st, got = post(body)
    if st != 200 or got["usage"]["input_tokens"] != want["input_tokens"]:
        n = got.get("usage", {}).get("input_tokens")
        bad.append(f"{st} tokens {n} != {want['input_tokens']}")
        continue
    for qid, w in want["answers"].items():
        a = got["answers"][qid]
        g = a["noul"] if isinstance(w, float) else a["probabilities"]
        diffs = [abs(g - w)] if isinstance(w, float) else [abs(g[k] - w[k]) for k in w]
        worst = max([worst] + diffs)
# 255 options cut to 4 tokens each after a question cut to 8: the last marker at row 1026.
opts = {f"o{i}": "a long description of the option " * 6 for i in range(255)}
q = {"type": "choice", "instructions": "pick the option that fits the state best " * 4,
     "criteria": opts}
st, got = post({"state": "s", "questions": {"q": q}})
if st != 400 or "max_len 1024" not in got.get("error", {}).get("message", ""):
    bad.append(f"options {st}")
print(("ok %.3g" % worst) if not bad and worst < 1e-5 else "bad %s %.3g" % ("; ".join(bad), worst))
PY
)
    case "$r" in
        ok*) pass "laya max_len: long text and list states cut as laya does (max diff ${r#ok })" ;;
        *) fail "laya max_len ($r)" ;;
    esac
    stop
fi

# ── XLM-RoBERTa: bge-m3, bge-reranker-v2-m3 ─────────────────────────────────
if ! have "${DAVROS_XLMR_EMBED:-}"; then
    echo "  (DAVROS_XLMR_EMBED not set: XLM-R embedding checks skipped)"
else
    start "$DAVROS_XLMR_EMBED" || fail "XLM-R embedding server starts"
    r=$("$PY" - "$PORT" "$REF" <<'PY'
import json, sys, urllib.request
port, ref = sys.argv[1], sys.argv[2]
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300) as f: return json.loads(f.read())
bad = [c["text"] for c in json.load(open(f"{ref}/tokenize_xlmr_llamacpp.json"))
       if post("/tokenize", {"prompt": c["text"], "add_special_tokens": False})["tokens"] != c["ids"]]
want = json.load(open(f"{ref}/embed_bge_m3.json"))
texts = [l for l in open(f"{ref}/xlmr_embed_inputs.txt").read().split("\n") if l]
got = post("/v1/embeddings", {"input": texts})
toks = [[0] + post("/tokenize", {"prompt": t, "add_special_tokens": False})["tokens"] + [2] for t in texts]
ok = not bad and toks == want["tokens"] and got["usage"]["prompt_tokens"] == want["usage"]["prompt_tokens"]
vs = [e["embedding"] for e in got["data"]]
hf = max(abs(a - b) for v, w in zip(vs, want["hf"]) for a, b in zip(v, w))
ll = max(abs(a - b) for v, w in zip(vs, want["llamacpp"]) for a, b in zip(v, w))
ok = ok and len(vs) == len(want["hf"]) and hf < 1e-5 and ll < 1e-3
print(("ok" if ok else "bad tok %d %s" % (len(bad), bad[:2])) + " hf %.3g llama.cpp %.3g" % (hf, ll))
PY
)
    case "$r" in ok*) pass "xlm-r: Unigram ids equal llama.cpp's on 97 texts, bge-m3 embeddings (${r#ok })" ;;
                 *) fail "xlm-r embeddings ($r)" ;; esac
    emb_limit "$DAVROS_XLMR_EMBED" "xlm-r"
fi
if ! have "${DAVROS_XLMR_RERANK:-}"; then
    echo "  (DAVROS_XLMR_RERANK not set: XLM-R rerank checks skipped)"
else
    start "$DAVROS_XLMR_RERANK" || fail "XLM-R rerank server starts"
    # A GPU's sums run in another order: its scores sit up to 2.3e-5 from
    # the CPU's, which the device-against-CPU check below bounds.
    r=$("$PY" - "$PORT" "$REF" "$([ -n "${E2E_DEVICE:-}" ] && echo 1e-4 || echo 1e-5)" <<'PY'
import json, sys, urllib.request
port, ref, hf_tol = sys.argv[1], sys.argv[2], float(sys.argv[3])
reqs = json.load(open(f"{ref}/xlmr_rerank_requests.json"))
want = json.load(open(f"{ref}/rerank_bge_v2_m3.json"))
ok, hf, ll = True, 0.0, 0.0
for path, body, (_, w), h in zip(["/v1/rerank", "/rerank", "/v1/reranking"], reqs, want["llamacpp"], want["hf"]):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as f: got = json.loads(f.read())
    tei = isinstance(w, list)
    gl, wl = (got, w) if tei else (got["results"], w["results"])
    k = "score" if tei else "relevance_score"
    ok = ok and (tei or got["usage"] == w["usage"]) and [x["index"] for x in gl] == [x["index"] for x in wl]
    ok = ok and [x.get("text") for x in gl] == [x.get("text") for x in wl]
    hf = max([hf] + [abs(x[k] - h[x["index"]]) for x in gl])
    ll = max([ll] + [abs(a[k] - b[k]) for a, b in zip(gl, wl)])
print(("ok" if ok and hf < hf_tol and ll < 5e-2 else "bad") + " hf %.3g llama.cpp %.3g" % (hf, ll))
PY
)
    case "$r" in ok*) pass "xlm-r: bge-reranker-v2-m3 order and usage equal llama.cpp's (${r#ok })" ;;
                 *) fail "xlm-r rerank ($r)" ;; esac
    "$PY" -c 'import json; print(json.dumps({"query": "q", "documents": ["word " * 4000] * 4}))' > "$TMP/big.json"
    code=$(curl -s -o "$TMP/bad.out" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/rerank" \
           -H "Content-Type: application/json" --data-binary @"$TMP/big.json")
    [ "$code" = 400 ] && grep -q -- '--encoder-max-tokens' "$TMP/bad.out" && pass "xlm-r: over the token budget 400" \
        || fail "xlm-r budget ($code $(head -c 200 "$TMP/bad.out"))"
    stop
    start "$DAVROS_XLMR_RERANK" --encoder-max-tokens 0 --step-timeout 6 || fail "XLM-R rerank server starts"
    r=$("$PY" - "$PORT" 2>&1 <<'PY'
import json, socket, sys, time, urllib.request, urllib.error
port = sys.argv[1]
long_body = json.dumps({"query": "q", "documents": ["word " * 4000] * 8}).encode()
def post(data):
    r = urllib.request.Request(f"http://127.0.0.1:{port}/v1/rerank", data=data,
                               headers={"Content-Type": "application/json"})
    t = time.time()
    try:
        with urllib.request.urlopen(r, timeout=120) as f: return f.status, f.read(), time.time() - t
    except urllib.error.HTTPError as e: return e.code, e.read(), time.time() - t
bad = []
st, body, dt = post(long_body)
if st != 503 or b"--step-timeout" not in body or not 2.5 < dt < 5.5: bad.append(f"deadline {st} {dt:.1f}")
s = socket.create_connection(("127.0.0.1", int(port)))
s.sendall(b"POST /v1/rerank HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
          b"Content-Length: %d\r\n\r\n" % len(long_body) + long_body)
time.sleep(1.0)
s.close()
t0, st = time.time(), 0
while time.time() - t0 < 4.0 and st != 200:
    st, body, _ = post(json.dumps({"query": "q", "documents": ["a", "b"]}).encode())
    if st != 200: time.sleep(0.05)
if st != 200 or time.time() - t0 > 2.0: bad.append(f"after hang-up {st} {time.time() - t0:.1f}")
print("ok" if not bad else "bad " + "; ".join(bad))
PY
)
    [ "$r" = ok ] && pass "xlm-r: past half of --step-timeout 503, a hang-up frees the engine within 2 s" \
        || fail "xlm-r deadline and cancel ($(echo "$r" | tail -3))"
    kill -0 "$SERVER_PID" 2>/dev/null && pass "xlm-r: the server is still up" \
        || fail "xlm-r: the server exited ($(grep -v '^\[API\]' "$TMP/server.log" | tail -2))"
    stop
    # The same file with its tokenizer model renamed (the string is 2 bytes
    # long in both): refused at load, not encoded with another algorithm.
    # And with tokenizer.ggml.unknown_token_id outside the vocab: the
    # tokenizer does not load, and an encoder without one is refused too,
    # by --embed and --server alike (the server used to start and answer
    # every request 400).
    patch_gguf() {
        find "$TMP" -name bad-tok.gguf -delete
        "$PY" - "$DAVROS_XLMR_RERANK" "$TMP/bad-tok.gguf" "$1" <<'PY'
import struct, sys
src, dst, what = sys.argv[1:4]
# The metadata: the vocab (6.8 MB in bge-m3) sits before unknown_token_id.
with open(src, "rb") as f: head = bytearray(f.read(16 << 20))
def value_at(key):   # the value after a key's length, bytes and u32 type
    i = head.find(struct.pack("<Q", len(key)) + key)
    assert i >= 0, key
    return i + 8 + len(key)
if what == "model":
    i = value_at(b"tokenizer.ggml.model") + 4 + 8   # type, string length
    assert head[i:i + 2] == b"t5"
    head[i:i + 2] = b"zz"
else:
    i = value_at(b"tokenizer.ggml.unknown_token_id")
    assert struct.unpack_from("<I", head, i)[0] == 4   # GGUF_VAL_UINT32
    struct.pack_into("<I", head, i + 4, 999999)
with open(dst, "wb") as o:
    o.write(head)
    with open(src, "rb") as f:
        f.seek(len(head))
        while chunk := f.read(1 << 24): o.write(chunk)
PY
    }
    patch_gguf model || fail "patching tokenizer.ggml.model"
    out=$($BIN --model "$TMP/bad-tok.gguf" --embed "hello" --no-update-check 2>&1); rc=$?
    [ $rc -ne 0 ] && echo "$out" | grep -q "tokenizer 'zz' is not supported" \
        && pass "an unknown tokenizer model is refused at load (exit $rc)" \
        || fail "unknown tokenizer model (exit $rc: $(echo "$out" | tail -2))"
    patch_gguf unk || fail "patching tokenizer.ggml.unknown_token_id"
    out=$($BIN --model "$TMP/bad-tok.gguf" --embed "hello" --no-update-check 2>&1); rc=$?
    [ $rc -eq 1 ] && echo "$out" | grep -q '\[gguf-tok\] ERROR' && echo "$out" | grep -q 'tokenizer did not load' \
        && pass "an encoder whose tokenizer does not load: --embed exits 1" \
        || fail "bad unknown_token_id, --embed (exit $rc: $(echo "$out" | tail -2))"
    out=$(timeout 120 $BIN --model "$TMP/bad-tok.gguf" --server \
        --port "${E2E_PORT:-$((24000 + RANDOM % 8000))}" \
          --web-ui off --no-update-check 2>&1); rc=$?
    [ $rc -eq 1 ] && echo "$out" | grep -q '\[gguf-tok\] ERROR' && echo "$out" | grep -q 'tokenizer did not load' \
        && pass "an encoder whose tokenizer does not load: --server exits 1" \
        || fail "bad unknown_token_id, --server (exit $rc: $(echo "$out" | grep -v '^\[API\]' | tail -2))"
    find "$TMP" -name bad-tok.gguf -delete
fi

# ── NeoBERT and EuroBERT (RMSNorm encoders, CPU only) ───────────────────────
# rms_embed <model> <label> <reference>: /tokenize gives transformers' ids
# between its specials ([CLS] .. [SEP]; EuroBERT .. <|end_of_text|>), usage
# their sum with the specials, and /v1/embeddings within 1e-5
# of transformers float32 (embed_<m>.json "hf"). llama.cpp 7d7f028 agrees on
# EuroBERT (2e-7); its NeoBERT splits NeoBERT's per-head QKV rows as blocks,
# so davros is held to transformers alone there.
rms_embed() {
    start "$1" || { fail "$2 embedding server starts"; return; }
    r=$("$PY" - "$PORT" "$REF" "$3" <<'PY'
import json, sys, urllib.request
port, ref, name = sys.argv[1], sys.argv[2], sys.argv[3]
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=300) as f: return json.loads(f.read())
want = json.load(open(f"{ref}/embed_{name}.json"))
texts = [l for l in open(f"{ref}/xlmr_embed_inputs.txt").read().split("\n") if l]
got = post("/v1/embeddings", {"input": texts})
# /tokenize adds no end token: compare the text's ids between transformers' specials.
toks = [post("/tokenize", {"prompt": t, "add_special_tokens": False})["tokens"] for t in texts]
vs = [e["embedding"] for e in got["data"]]
hf = max(abs(a - b) for v, w in zip(vs, want["hf"]) for a, b in zip(v, w))
inner = [w[1:-1] if name == "neobert" else w[:-1] for w in want["tokens"]]
ok = toks == inner and got["usage"]["prompt_tokens"] == want["usage"]["prompt_tokens"]
ok = ok and len(vs) == len(want["hf"]) and hf < 1e-5
print(("ok" if ok else "bad") + " hf %.3g" % hf)
PY
)
    case "$r" in ok*) pass "$2: ids and usage as transformers, embeddings within 1e-5 (${r#ok })" ;;
                 *) fail "$2 embeddings ($r)" ;; esac
    emb_limit "$1" "$2"
}
if have "${DAVROS_NEOBERT_EMBED:-}"; then rms_embed "$DAVROS_NEOBERT_EMBED" neobert neobert
else echo "  (DAVROS_NEOBERT_EMBED not set: NeoBERT checks skipped)"; fi
if have "${DAVROS_EUROBERT_EMBED:-}"; then rms_embed "$DAVROS_EUROBERT_EMBED" eurobert eurobert
else echo "  (DAVROS_EUROBERT_EMBED not set: EuroBERT checks skipped)"; fi

# ── The device against the CPU ─────────────────────────────────────────────
# record <kind> <out> [inputs]: the reference requests' answers of the
# running server (kind embed, rerank or systemone) into out, as JSON;
# inputs names the request file in $REF (default: the ModernBERT one).
record() {
    "$PY" - "$PORT" "$REF" "$1" "$2" "${3:-}" <<'PY'
import json, sys, urllib.request, urllib.error
port, ref, kind, out, inputs = sys.argv[1:6]
def post(path, body):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(r, timeout=300) as f: return json.loads(f.read())
    except urllib.error.HTTPError as e: return json.loads(e.read() or b"{}")
name = inputs or {"embed": "embed_inputs.txt", "rerank": "rerank_requests.json",
                  "systemone": "systemone_requests.json"}[kind]
if kind == "embed":
    texts = [l for l in open(f"{ref}/{name}").read().split("\n") if l]
    got = [e["embedding"] for e in post("/v1/embeddings", {"input": texts})["data"]]
elif kind == "rerank":
    got = [post("/v1/rerank", b) for b in json.load(open(f"{ref}/{name}"))]
else:
    got = [post("/v1/systemone", b) for b in json.load(open(f"{ref}/{name}"))]
json.dump(got, open(out, "w"))
PY
}
# same <kind> <gpu.json> <cpu.json>: "ok <worst>" when they agree within the tolerances.
same() {
    "$PY" - "$@" <<'PY'
import json, math, sys
kind, a, b = sys.argv[1], json.load(open(sys.argv[2])), json.load(open(sys.argv[3]))
worst, ok = 0.0, len(a) == len(b)
if kind == "embed":
    for u, v in zip(a, b): worst = max([worst] + [abs(x - y) for x, y in zip(u, v)])
    tol = 1e-4
elif kind == "rerank":
    for g, c in zip(a, b):
        gl, cl = (g, c) if isinstance(c, list) else (g.get("results", []), c.get("results", []))
        k = "score" if isinstance(c, list) else "relevance_score"
        ok = ok and [x["index"] for x in gl] == [x["index"] for x in cl]
        worst = max([worst] + [abs(x[k] - y[k]) for x, y in zip(gl, cl)])
    tol = 1e-3
else:
    for g, c in zip(a, b):
        if "answers" not in c: ok = ok and g == c; continue
        for qid, ca in c["answers"].items():
            ga = g.get("answers", {}).get(qid, {})
            ok = ok and ga.get("choice") == ca.get("choice") and ga.get("legend") == ca.get("legend")
            cp, gp = ca.get("probabilities", {}), ga.get("probabilities", {})
            ok = ok and list(cp) == list(gp)
            if cp and ok:
                dl = [math.log(gp[k]) - math.log(v) for k, v in cp.items()]
                m = sum(dl) / len(dl)
                worst = max([worst] + [abs(x - m) for x in dl])
            if "noul" in ca: worst = max(worst, abs(ga.get("noul", 9) - ca["noul"]))
    tol = 1e-3
print(("ok" if ok and worst < tol else "bad") + " %.3g" % worst)
PY
}
if [ -n "${E2E_DEVICE:-}" ]; then
    # kind:inputs:model (inputs empty: the ModernBERT requests).
    for kv in "embed::${DAVROS_MODERNBERT_EMBED:-}" "rerank::${DAVROS_MODERNBERT_RERANK:-}" \
              "systemone::${DAVROS_DECISION_MODEL:-}" "embed:xlmr_embed_inputs.txt:${DAVROS_XLMR_EMBED:-}" \
              "rerank:xlmr_rerank_requests.json:${DAVROS_XLMR_RERANK:-}"; do
        kind=${kv%%:*}; rest=${kv#*:}; inputs=${rest%%:*}; m=${rest#*:}
        have "$m" || continue
        [ -z "$inputs" ] || [ -f "$REF/$inputs" ] || continue
        start "$m" || fail "$kind: device server starts"
        record "$kind" "$TMP/gpu-$kind.json" "$inputs"
        stop
        CPU_ONLY=1 start "$m" || fail "$kind: CPU server starts"
        record "$kind" "$TMP/cpu-$kind.json" "$inputs"
        stop
        r=$(same "$kind" "$TMP/gpu-$kind.json" "$TMP/cpu-$kind.json")
        case "$r" in ok*) pass "$kind ${m##*/}: $E2E_DEVICE equals the CPU (max diff ${r#ok })" ;;
                     *) fail "$kind ${m##*/}: $E2E_DEVICE against the CPU ($r)" ;; esac
    done
fi

# --placement auto for an encoder (row 5-90): with E2E_DEVICE, auto (no --placement) probes
# the device against the CPU once and a second start reads the decision from the placement
# cache; on a device whose memory is host RAM, 100 MB of RAM free (DAVROS_TEST_FREE_RAM) leaves
# no room for the weights and a 4096-row pass, so the encoder runs on the CPU; llvmpipe (much
# slower than the CPU) loses the probe. Each start answers /v1/embeddings.
# auto_start <model> [flags...]: start without --placement single; $where gets the device
# the encoder runs on (cpu0 or gpu0), $idle the GPU submits, GPU busy seconds and SIMD pool
# dispatches /metrics shows before the first request (review w8-place-4, F2: the probe's
# passes are not serving).
auto_start() {
    PORT=${E2E_PORT:-$((24000 + RANDOM % 8000))}
    local m=$1 n url
    shift
    $BIN --model "$m" --port "$PORT" --server --web-ui off --no-update-check --metrics "$@" \
        > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    url="http://127.0.0.1:$PORT"
    for _ in $(seq 1 600); do
        if curl -s --max-time 2 -o /dev/null "$url/health" 2>/dev/null; then
            # The value is the last field: the GPU series' name label has spaces.
            idle=$(curl -s --max-time 10 "$url/metrics" | awk '
                /^davros_gpu_submits_total/ { s += $NF }
                /^davros_gpu_busy_seconds_total/ { b += $NF }
                /^davros_simd_pool_dispatches_total / { d += $NF }
                END { print s + 0, b + 0, d + 0 }')
            where=$(curl -s --max-time 10 "$url/v1/config" | "$PY" -c 'import json,sys
print(json.load(sys.stdin)["features"]["placement"]["devices"][0])')
            n=$(curl -s --max-time 120 "$url/v1/embeddings" -H 'Content-Type: application/json' \
                -d '{"input": ["a short test", "another"]}' |
                "$PY" -c 'import json,sys; print(len(json.load(sys.stdin)["data"]))' 2>/dev/null)
            [ "$n" = 2 ] && return 0
            echo "  (the server's /v1/embeddings gave ${n:-nothing})"
            return 1
        fi
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    stop
    return 1
}
# logs <pattern>: the count of server.log lines matching the grep pattern.
logs() { grep -c -- "$1" "$TMP/server.log"; }
if [ -n "${E2E_DEVICE:-}" ] && have "${DAVROS_MODERNBERT_EMBED:-}"; then
    m=$DAVROS_MODERNBERT_EMBED
    P='^\[placement\] auto: encoder'
    mkdir -p "$TMP/ecache"
    # A long budget for the extra rounds: on a loaded host (arnold at load 20 to 31) they pass
    # the 10 s default, and the tentative decision is rightly left uncached (review
    # w8-place-4b, R5).
    DAVROS_PLACEMENT_BUDGET_S=600 DAVROS_CACHE_DIR="$TMP/ecache" \
        auto_start "$m" --device "$E2E_DEVICE" || fail "auto: server starts"
    first=$where
    probe_idle=$idle
    stop
    if [ "$(logs "$P round 3: ")" = 1 ] && [ "$(logs "$P: the CPU alone .*taken$")" = 1 ] &&
       [ -n "$(ls -A "$TMP/ecache/placement" 2>/dev/null)" ]; then
        pass "auto, encoder on $E2E_DEVICE: probed and cached ($first)"
    else
        fail "auto, encoder on $E2E_DEVICE: $(logs "$P") probe lines"
    fi
    if [ "$probe_idle" = "0 0 0" ]; then
        pass "auto, encoder: /metrics before a request: no GPU submits, GPU time or dispatches"
    else
        fail "auto, encoder: /metrics before any request (submits, GPU s, dispatches): $probe_idle"
    fi
    DAVROS_PLACEMENT_BUDGET_S=600 DAVROS_CACHE_DIR="$TMP/ecache" \
        auto_start "$m" --device "$E2E_DEVICE" || fail "auto: server restarts"
    stop
    if [ "$(logs "$P decision from the cache")" = 1 ] && [ "$(logs "$P round")" = 0 ] &&
       [ "$where" = "$first" ]; then
        pass "auto, encoder: the second start reads the cache ($where)"
    else
        fail "auto, encoder second start: $where (first $first), $(logs "$P round") rounds"
    fi
    # A device that fails the probe's pass (DAVROS_TEST_ENC_OOM: its scratch never fits, and
    # the CPU runs the pass) loses, and nothing is cached: a failure is not a speed (review
    # w8-place-4, F3).
    mkdir -p "$TMP/ocache"
    DAVROS_TEST_ENC_OOM=1 DAVROS_CACHE_DIR="$TMP/ocache" auto_start "$m" --device "$E2E_DEVICE" ||
        fail "auto, a failing device: server starts"
    stop
    if [ "$where" = cpu0 ] && [ "$(logs 'failed the encoder probe')" = 1 ] &&
       [ -z "$(ls -A "$TMP/ocache/placement" 2>/dev/null)" ]; then
        pass "auto, a device that fails the probe's pass: the CPU, not cached"
    else
        ncached=$(ls "$TMP/ocache/placement" 2>/dev/null | wc -l)
        fail "auto, failing device: $where, $ncached cached"
    fi
    "$BIN" --list-devices > "$TMP/devices.txt" 2>&1
    LVP=$(sed -n 's/^\([0-9]*\): llvmpipe.*/\1/p' "$TMP/devices.txt" | head -1)
    case "$E2E_DEVICE" in vulkan*) ;; *) LVP= ;; esac
    if [ -n "$LVP" ]; then
        DAVROS_TEST_FREE_RAM=100000000 auto_start "$m" --device "vulkan:$LVP" ||
            fail "auto, 100 MB free: server starts"
        stop
        room='^\[placement\] auto: the encoder and a .*-row pass need'
        if [ "$where" = cpu0 ] && [ "$(logs "$room")" = 1 ] && [ "$(logs "$P round")" = 0 ]; then
            pass "auto, encoder with 100 MB of RAM free on llvmpipe: no room, the CPU"
        else
            fail "auto, encoder with 100 MB free: $where, $(logs 'row pass need') room lines"
        fi
        DAVROS_CACHE_DIR="$TMP/lcache" auto_start "$m" --device "vulkan:$LVP" ||
            fail "auto, llvmpipe: server starts"
        stop
        if [ "$where" = cpu0 ] && [ "$(logs "$P: the CPU alone .*: taken$")" = 1 ]; then
            pass "auto, encoder on llvmpipe (slower than the CPU): the CPU"
        else
            fail "auto, encoder on llvmpipe: $where, $(grep "$P tokens" "$TMP/server.log")"
        fi
        DAVROS_TEST_FREE_RAM=100000000 auto_start "$m" --device "vulkan:$LVP" --placement single ||
            fail "single, llvmpipe: server starts"
        stop
        if [ "$where" = gpu0 ]; then
            pass "--placement single: the encoder stays on llvmpipe"
        else
            fail "--placement single on llvmpipe: $where"
        fi
    else
        echo "  (llvmpipe not listed: the encoder's room and slow-device checks skipped)"
    fi
fi
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" -eq 0 ]
