#!/usr/bin/env bash
# tests/e2e_steering.sh — activation steering (ROADMAP 3.16, 2026-11-21):
#   - --control-vector-scaled f:0 gives the same tokens and log-probabilities
#     as no vector, bit for bit (server and CLI);
#   - at scale 8 the reply differs;
#   - a request's "steering" {"vector", "scale"} on a server whose default
#     scale is 0 equals that server's scale-8 reply; "vector": null on the
#     scale-8 server equals no vector; "mode": "project" changes the reply;
#   - steered and unsteered KV are cached apart (cached_tokens 0 across);
#   - with --parallel 2, a steered and an unsteered request at once each
#     equal their sequential replies in text, log-probabilities within 1e-4
#     (per-row steering in the batched pass);
#   - an unknown vector and a non-finite scale are a 400 naming "steering"
#     (f:inf is refused at start); GET /v1/config lists the vectors;
#   - E2E_STEER_DEVICE: the same on a device's parts (the primary's and a
#     --serve-model model's), the CPU's text.
# E2E_SERVER_ARGS: extra flags for every server ("--isolate-engine": the
# requests' steering crosses into the engine process).
# Usage: tests/e2e_steering.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_steering.sh <model.gguf>}"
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

# The model's width and layers, from a run's banner-free metadata: ask the server.
start_server() {
    # shellcheck disable=SC2086  # E2E_SERVER_ARGS is a flag list
    $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check --threads 4 \
        --ctx-size 2048 ${E2E_SERVER_ARGS:-} "$@" > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    fail "server did not start ($*)"; tail -3 "$TMP/server.log"
    stop_server   # a slow start would hold the port for the next server
    return 1
}
stop_server() { kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=; }

# ask <name> [json fields]: a greedy chat with logprobs into $TMP/<name>.json.
ask() {
    local name=$1 extra=${2:-}
    curl -s -o "$TMP/$name.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Describe the ocean in one sentence.\"}],\"max_tokens\":24,\"temperature\":0,\"logprobs\":true,\"cache_prompt\":false$extra}"
}
# same <a> <b>: identical content and log-probabilities.
same() {
    $PY - "$TMP/$1.json" "$TMP/$2.json" <<'PY'
import json, sys
a, b = (json.load(open(p))["choices"][0] for p in sys.argv[1:3])
lp = lambda c: [(t["token"], t["logprob"]) for t in c["logprobs"]["content"]]
sys.exit(0 if a["message"]["content"] == b["message"]["content"] and lp(a) == lp(b) else 1)
PY
}
# close <a> <b>: identical content, log-probabilities within 1e-4 (a batched
# row need not match a single row's last bits on every model and ISA).
close() {
    $PY - "$TMP/$1.json" "$TMP/$2.json" <<'PY'
import json, sys
a, b = (json.load(open(p))["choices"][0] for p in sys.argv[1:3])
la, lb = ([t["logprob"] for t in c["logprobs"]["content"]] for c in (a, b))
sys.exit(0 if a["message"]["content"] == b["message"]["content"] and len(la) == len(lb) and
         all(abs(x - y) < 1e-4 for x, y in zip(la, lb)) else 1)
PY
}
text() { $PY -c "import json,sys; print(json.load(open(sys.argv[1]))['choices'][0]['message']['content'])" "$TMP/$1.json"; }

start_server || exit 1
read -r DIM LAYERS < <(curl -s "http://127.0.0.1:$PORT/v1/config" | $PY -c \
    "import json,sys; m=json.load(sys.stdin)['model']; print(m['dim'], m['n_layers'])")
ask base > /dev/null
stop_server
$PY tools/make_control_vector.py "$TMP/calm.gguf" --dim "$DIM" --layers "1-$((LAYERS - 1))" --seed 7
CV="$TMP/calm.gguf"

# 1. Scale 0 equals no vector, bit for bit; GET /v1/config lists it.
start_server --control-vector-scaled "$CV:0" || exit 1
ask zero > /dev/null
same base zero && pass "scale 0 equals no vector (tokens and logprobs)" || fail "scale 0: '$(text zero)' vs '$(text base)'"
curl -s "http://127.0.0.1:$PORT/v1/config" | grep -q '"control_vectors":\["calm"\]' \
    && pass "/v1/config lists control_vectors" || fail "/v1/config control_vectors"
# 2. A request picks the vector at scale 8; another names one that is not loaded.
ask req8 ',"steering":{"vector":"calm","scale":8}' > /dev/null
code=$(ask nope ',"steering":{"vector":"nope"}')
[ "$code" = 400 ] && grep -q '"param":"steering"' "$TMP/nope.json" && pass "an unknown vector is a 400 naming steering" \
    || fail "unknown vector: $code $(cat "$TMP/nope.json")"
code=$(curl -s -o "$TMP/inf.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Hi"}],"max_tokens":4,"steering":{"vector":"calm","scale":1e999}}')
[ "$code" = 400 ] && grep -q '"param":"steering"' "$TMP/inf.json" && pass "a non-finite scale is a 400 naming steering" \
    || fail "scale 1e999: $code $(head -c 200 "$TMP/inf.json")"
ask proj ',"steering":{"vector":"calm","scale":1,"mode":"project"}' > /dev/null
same base proj && fail "project mode changed nothing" || pass "project mode changes the reply"
stop_server

# 3. Scale 8 as the default: differs from none, equals the request at 8;
#    "vector": null turns it off; steered KV is not reused unsteered.
start_server --control-vector-scaled "$CV:8" || exit 1
ask def8 > /dev/null
same base def8 && fail "scale 8 changed nothing ('$(text def8)')" || pass "scale 8 changes the reply: '$(text def8)'"
same req8 def8 && pass "a request's steering at 8 equals the server default at 8" || fail "request 8 vs default 8"
ask off ',"steering":{"vector":null}' > /dev/null
same base off && pass "\"vector\": null turns the default off" || fail "vector null: '$(text off)'"
r=$($PY - "$PORT" <<'PY'
import json, sys, urllib.request
def chat(extra):
    b = {"messages": [{"role": "system", "content": "Rule: be brief. " * 40}, {"role": "user", "content": "Hi"}],
         "max_tokens": 2, "temperature": 0, **extra}
    req = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions", json.dumps(b).encode(),
                                 {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(req))["usage"]["prompt_tokens_details"]["cached_tokens"]
print(chat({}), chat({}), chat({"steering": {"vector": None}}), chat({"steering": {"vector": None}}))
PY
)
read -r _ s2 u1 u2 <<< "$r"
[ "$s2" -gt 100 ] && [ "$u1" = 0 ] && [ "$u2" -gt 100 ] && pass "steered and unsteered KV are cached apart ($r)" \
    || fail "cache across steering: $r"
stop_server

# 4. --parallel 2: a steered and an unsteered request at once equal their
#    sequential replies.
start_server --control-vector-scaled "$CV:0" --parallel 2 || exit 1
ask p_off > /dev/null & A=$!
ask p_on ',"steering":{"vector":"calm","scale":8}' > /dev/null & B=$!
wait $A $B
close base p_off && close req8 p_on && pass "--parallel 2: steered and unsteered rows in one pass each equal their own" \
    || fail "parallel: off '$(text p_off)' on '$(text p_on)'"
stop_server

# 5. The CLI: scale 0 prints what no vector prints.
cli() { timeout 300 $BIN --model "$MODEL" --prompt "Describe the ocean in one sentence." --max-tokens 16 \
    --temperature 0 --threads 4 --no-update-check "$@" 2>/dev/null | tail -2; }   # the reply, not the banner
a=$(cli); b=$(cli --control-vector-scaled "$CV:0"); c=$(cli --control-vector-scaled "$CV:8")
[ "$a" = "$b" ] && [ "$a" != "$c" ] && pass "CLI: scale 0 is no vector, scale 8 differs" || fail "CLI: '$a' / '$b' / '$c'"
$BIN --model "$MODEL" --prompt x --control-vector "$TMP/none.gguf" --no-update-check > "$TMP/bad.log" 2>&1 \
    && fail "a missing control vector ran" || pass "a missing control vector stops the run"
$BIN --model "$MODEL" --prompt x --control-vector-scaled "$CV:inf" --no-update-check > "$TMP/inf.log" 2>&1 \
    && fail "--control-vector-scaled f:inf ran" || pass "--control-vector-scaled f:inf is refused"

# 6. E2E_STEER_DEVICE=vulkan:1 (or cuda): the same steering on a server and a CLI whose model
#    runs on the device (row 5-93) gives the CPU's text (an F16 model, as e2e_lora's leg).
if [ -n "${E2E_STEER_DEVICE:-}" ]; then
    D=$E2E_STEER_DEVICE
    start_server --control-vector-scaled "$CV:0" --parallel 2 --device "$D" --placement single \
        || exit 1
    on=$(curl -s "http://127.0.0.1:$PORT/v1/config" | $PY -c \
        'import json,sys; print(json.load(sys.stdin)["features"]["device"]["steering"]["on"])')
    [ "$on" = True ] && pass "--device $D: /v1/config features.device.steering.on" \
        || fail "--device $D: features.device.steering $on"
    ask d_base > /dev/null
    ask d_req8 ',"steering":{"vector":"calm","scale":8}' > /dev/null
    ask d_proj ',"steering":{"vector":"calm","scale":1,"mode":"project"}' > /dev/null
    ask d_off > /dev/null & A=$!
    ask d_on ',"steering":{"vector":"calm","scale":8}' > /dev/null & B=$!
    wait $A $B
    ok=1
    for pr in "base d_base" "req8 d_req8" "proj d_proj" "base d_off" "req8 d_on"; do
        # shellcheck disable=SC2086  # two names
        set -- $pr
        [ "$(text "$1")" = "$(text "$2")" ] \
            || { ok=0; echo "    $2: '$(text "$2")' vs the CPU's '$(text "$1")'"; }
    done
    [ $ok = 1 ] \
        && pass "--device $D: unsteered, scale 8, project and a mixed batch give the CPU's text" \
        || fail "--device $D: steered text differs from the CPU's"
    stop_server
    # A served model on the device (--serve-model ...,device=) steers by
    # name to the CPU's text too.
    start_server --control-vector-scaled "$CV:0" --parallel 2 \
        --serve-model "dv=$MODEL,device=$D,placement=single" || exit 1
    ask s_base ',"model":"dv"' > /dev/null
    ask s_req8 ',"model":"dv","steering":{"vector":"calm","scale":8}' > /dev/null
    [ "$(text s_base)" = "$(text base)" ] && [ "$(text s_req8)" = "$(text req8)" ] \
        && pass "--serve-model on $D: unsteered and scale 8 give the CPU's text" \
        || fail "--serve-model on $D: '$(head -c 160 "$TMP/s_req8.json")'"
    stop_server
    d=$(cli --device "$D" --placement single --control-vector-scaled "$CV:8")
    [ "$d" = "$c" ] && pass "--device $D: the CLI's --control-vector prints the CPU CLI's text" \
        || fail "--device $D CLI: '$d' vs the CPU's '$c'"
fi

echo "RESULT: $n_pass passed, $n_fail failed"
[ "$n_fail" -eq 0 ]
