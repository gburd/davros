#!/usr/bin/env bash
# shellcheck disable=SC2015  # pass and fail always succeed: A && pass || fail is if-then-else
# tests/e2e_embeddings.sh — POST /v1/embeddings (2026-11-20).
#   - with a chat model (the argument): 501, since it has no pooling type;
#   - with an embedding model (DAVROS_EMBED_MODEL, a bert / nomic-bert /
#     pooling GGUF; skipped when unset): a batch of three inputs comes back
#     in order, each vector L2-normalized and equal to that input's
#     `davros --embed` vector; base64 decodes to the same floats;
#     dimensions 64 keeps the first 64 renormalized; bad fields get 400
#     naming the field; an encoder refuses text generation (CLI exit 1,
#     server 501) and keeps serving embeddings; a request's tokens are
#     capped, and one whose client hangs up stops;
#   - when DAVROS_EMBED_MODEL is bge-small-en-v1.5 (general.name "Bge Small
#     En v1.5"): the token ids and usage equal llama.cpp 7d7f028's, the
#     vectors are within 1e-5 of transformers float32 and 1e-3 of
#     llama.cpp's, whose CPU GELU goes through F16 (2026-11-25;
#     tests/assets/encoder_ref/embed_bge_small.json).
# E2E_DEVICE (e.g. vulkan): the embedding model's servers run with
# --device $E2E_DEVICE --placement single (auto would pick the CPU where it
# is faster) and must say the encoder is on the device; the
# vectors check against `davros --embed`, which runs on the CPU, so it
# compares the device with the CPU (within 1e-4 per value), and
# davros_gpu_submits_total (--metrics) must grow across the batch request,
# so the request ran on the device and not on the CPU behind it.
# Usage: tests/e2e_embeddings.sh <chat-model.gguf>
set -u
MODEL="${1:?usage: e2e_embeddings.sh <model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PY="${PYTHON:-python3}"
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
cleanup() { [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null; find "$TMP" -delete 2>/dev/null; }
trap cleanup EXIT

# start <model> [flags...]: the embedding model runs with --device
# $E2E_DEVICE --placement single (when set), the chat model on the CPU.
start() {
    PORT=${E2E_PORT:-$((24000 + RANDOM % 10000))}
    local m=$1 dev=
    shift
    [ "$m" = "${DAVROS_EMBED_MODEL:-}" ] && dev=${E2E_DEVICE:-}
    $BIN --model "$m" --port "$PORT" --server --web-ui off --no-update-check \
        ${dev:+--device "$dev" --placement single} "$@" > "$TMP/server.log" 2>&1 &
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
# The device's davros_gpu_submits_total (0 before its first submit, when /metrics omits it).
gpu_submits() {
    curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_gpu_submits_total/ { n = $2 } END { print n + 0 }'
}
post() { curl -s -o "$TMP/$1.out" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/embeddings" \
              -H "Content-Type: application/json" -d "$2"; }

start "$MODEL" || fail "chat model server starts"
[ "$(post chat '{"input":"hi"}')" = 501 ] && pass "chat model: 501" || fail "chat model: 501"
stop

if [ -z "${DAVROS_EMBED_MODEL:-}" ] || [ ! -f "$DAVROS_EMBED_MODEL" ]; then
    echo "  (DAVROS_EMBED_MODEL not set: embedding checks skipped)"
else
    # No --encoder-max-tokens budget here, so the 65536-token cap and the
    # hang-up below are what a large request meets (e2e_encoders.sh checks
    # the budget).
    start "$DAVROS_EMBED_MODEL" --encoder-max-tokens 0 ${E2E_DEVICE:+--metrics} || fail "embedding server starts"
    T1='Hello world'; T2='The capital of France is Paris.'; T3='quantum chromodynamics'
    s0=$(gpu_submits)
    [ "$(post batch "{\"input\":[\"$T1\",\"$T2\",\"$T3\"]}")" = 200 ] && pass "batch: 200" || fail "batch: 200"
    if [ -n "${E2E_DEVICE:-}" ]; then
        s1=$(gpu_submits)
        [ "$s1" -gt "$s0" ] && pass "batch ran on $E2E_DEVICE (davros_gpu_submits_total $s0 -> $s1)" \
            || fail "batch ran on $E2E_DEVICE (davros_gpu_submits_total $s0 -> $s1)"
    fi
    $BIN --model "$DAVROS_EMBED_MODEL" --embed "$T1"$'\n'"$T2"$'\n'"$T3" --no-update-check 2>/dev/null \
        | grep -E '^-?[0-9]' > "$TMP/cli.txt"
    [ "$(post b64 "{\"input\":\"$T1\",\"encoding_format\":\"base64\"}")" = 200 ] && pass "base64: 200" || fail "base64: 200"
    [ "$(post dim "{\"input\":\"$T1\",\"dimensions\":64}")" = 200 ] && pass "dimensions: 200" || fail "dimensions: 200"
    r=$("$PY" - "$TMP" <<'PY'
import base64, json, math, struct, sys
d = sys.argv[1]
a = json.load(open(d + '/batch.out'))
ref = [[float(x) for x in l.split()] for l in open(d + '/cli.txt')]
cos = lambda u, v: sum(x * y for x, y in zip(u, v)) / math.sqrt(sum(x * x for x in u) * sum(y * y for y in v))
ok = a['object'] == 'list' and [e['index'] for e in a['data']] == [0, 1, 2] and a['usage']['prompt_tokens'] > 0
ok = ok and len(ref) == 3 and all(cos(e['embedding'], r) > 0.99999 for e, r in zip(a['data'], ref))
# --embed prints 6 decimals: 1e-4 is the e2e_encoders tolerance, well above that rounding.
ok = ok and all(max(abs(x - y) for x, y in zip(e['embedding'], r)) < 1e-4 for e, r in zip(a['data'], ref))
ok = ok and all(abs(sum(x * x for x in e['embedding']) - 1) < 1e-4 for e in a['data'])
raw = base64.b64decode(json.load(open(d + '/b64.out'))['data'][0]['embedding'])
v = struct.unpack('<%df' % (len(raw) // 4), raw)
ok = ok and len(v) == len(ref[0]) and cos(v, ref[0]) > 0.99999
e = json.load(open(d + '/dim.out'))['data'][0]['embedding']
ok = ok and len(e) == 64 and abs(sum(x * x for x in e) - 1) < 1e-4 and cos(e, ref[0][:64]) > 0.99999
print('ok' if ok else 'bad')
PY
)
    [ "$r" = ok ] && pass "vectors: order, norm, equal to --embed, base64, dimensions" || fail "vectors ($r)"
    r=$("$PY" - "$PORT" tests/assets/encoder_ref/embed_bge_small.json "$DAVROS_EMBED_MODEL" <<'PY'
import json, sys, urllib.request
port, ref = sys.argv[1], json.load(open(sys.argv[2]))
with open(sys.argv[3], "rb") as f: head = f.read(1 << 16)
if b"Bge Small En v1.5" not in head:   # general.name, early in the GGUF metadata
    print("skip"); sys.exit()
def get(path, body=None):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data=body and json.dumps(body).encode(),
                               headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(r, timeout=120) as f: return json.loads(f.read())
got = get("/v1/embeddings", {"input": ref["texts"]})
toks = [get("/tokenize", {"prompt": t, "add_special_tokens": True})["tokens"] + [102] for t in ref["texts"]]
vs = [e["embedding"] for e in got["data"]]
hf = max(abs(a - b) for v, w in zip(vs, ref["hf"]) for a, b in zip(v, w))
ll = max(abs(a - b) for v, w in zip(vs, ref["llamacpp"]) for a, b in zip(v, w))
ok = toks == ref["tokens"] and got["usage"]["prompt_tokens"] == ref["usage"]["prompt_tokens"] and hf < 1e-5 and ll < 1e-3
print(("ok" if ok else "bad %s" % toks) + " hf %.3g llama.cpp %.3g" % (hf, ll))
PY
)
    case "$r" in skip) echo "  (not bge-small-en-v1.5: reference values skipped)" ;;
                 ok*) pass "bge-small: ids and usage equal llama.cpp's, vectors (${r#ok })" ;;
                 *) fail "bge-small reference ($r)" ;; esac
    for spec in 'input:{"input":[]}' 'dimensions:{"input":"x","dimensions":0}' \
                'encoding_format:{"input":"x","encoding_format":"hex"}' 'input:{"input":[1000000000]}' \
                'input:{"input":""}' 'input:{"input":["a",""]}'; do
        field=${spec%%:*}; body=${spec#*:}
        code=$(post bad "$body")
        grep -q "\"param\":\"$field\"" "$TMP/bad.out" && [ "$code" = 400 ] \
            && pass "400 names $field: $body" || fail "400 names $field: $body ($code $(cat "$TMP/bad.out"))"
    done
    # One request holds the engine: its tokens are capped (65536, or the
    # context if longer), and a client that hangs up cancels it. A
    # 20 x 1000-token request (shorter inputs on a short context) whose
    # client closes after 1 s frees the engine within 2 s.
    r=$("$PY" - "$PORT" <<'PY'
import json, socket, sys, time, urllib.request
port = int(sys.argv[1])
def post(body):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/embeddings", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=60) as r: return r.status, r.read()
    except urllib.error.HTTPError as e: return e.code, e.read()
ctx = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models"))["data"][0]["context_length"]
n = min(1000, ctx)
code, out = post({"input": [[1] * n] * (max(65536, ctx) // n + 1)})
over = code == 400 and json.loads(out)["error"]["param"] == "input"
body = json.dumps({"input": [[1] * n] * 20}).encode()
sk = socket.create_connection(("127.0.0.1", port))
sk.sendall(b"POST /v1/embeddings HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
           b"Content-Length: %d\r\n\r\n" % len(body) + body)
time.sleep(1)
sk.close()
t0 = time.time()
while post({"input": "x"})[0] != 200 and time.time() - t0 < 120: time.sleep(0.05)
print("over=%d freed_s=%.2f" % (over, time.time() - t0))
PY
)
    case "$r" in over=1\ freed_s=[01].*) pass "token cap 400; hung-up request frees the engine ($r)" ;;
                 *) fail "token cap / hang-up ($r)" ;; esac
    # An encoder (bert, nomic-bert) cannot generate: --prompt and --perplexity
    # exit 1 naming it, the text routes answer 501, and the server keeps
    # serving embeddings. A decoder embedder (Qwen3-Embedding) generates.
    $BIN --model "$DAVROS_EMBED_MODEL" --prompt hi --max-tokens 1 --no-update-check > "$TMP/gen.log" 2>&1
    rc=$?
    if [ "$rc" -ne 0 ]; then
        [ "$rc" -eq 1 ] && grep -q "embedding model" "$TMP/gen.log" && pass "encoder: --prompt refused, exit 1" \
            || fail "encoder: --prompt refused (rc $rc)"
        $BIN --model "$DAVROS_EMBED_MODEL" --perplexity "$TMP/cli.txt" --no-update-check > /dev/null 2>&1
        rc=$?
        [ "$rc" -eq 1 ] && pass "encoder: --perplexity exit 1" || fail "encoder: --perplexity exit 1 (rc $rc)"
        for route in chat/completions completions; do
            code=$(curl -s -o "$TMP/gen.out" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/$route" \
                   -H "Content-Type: application/json" \
                   -d '{"messages":[{"role":"user","content":"hi"}],"prompt":"hi","max_tokens":4}')
            [ "$code" = 501 ] && pass "encoder: /v1/$route 501" || fail "encoder: /v1/$route 501 ($code)"
        done
        [ "$(post after '{"input":"still here"}')" = 200 ] && pass "encoder: embeddings after 501" \
            || fail "encoder: embeddings after 501"
    fi
    stop
fi
# --placement auto (the default) with E2E_DEVICE: the encoder goes where the probe sends
# it, the device or the CPU, and /v1/config's placement says which; a private cache keeps
# the user's decisions out of it.
if [ -n "${E2E_DEVICE:-}" ] && [ -n "${DAVROS_EMBED_MODEL:-}" ] &&
    [ -f "$DAVROS_EMBED_MODEL" ]; then
    PORT=${E2E_PORT:-$((24000 + RANDOM % 10000))}
    mkdir -p "$TMP/acache"
    DAVROS_CACHE_DIR="$TMP/acache" $BIN --model "$DAVROS_EMBED_MODEL" --port "$PORT" --server \
        --web-ui off --no-update-check --device "$E2E_DEVICE" > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 600); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    where=$(curl -s --max-time 10 "http://127.0.0.1:$PORT/v1/config" | "$PY" -c 'import json,sys
print(json.load(sys.stdin)["features"]["placement"]["devices"][0])' 2>/dev/null)
    on_dev=$(grep -c "encoder on the device" "$TMP/server.log")
    stop
    if { [ "$where" = gpu0 ] && [ "$on_dev" = 1 ]; } ||
        { [ "$where" = cpu0 ] && [ "$on_dev" = 0 ]; }; then
        pass "auto with $E2E_DEVICE: the encoder on $where, as /v1/config reports"
    else
        fail "auto with $E2E_DEVICE: /v1/config '$where', $on_dev 'encoder on the device' lines"
    fi
fi
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" -eq 0 ]
