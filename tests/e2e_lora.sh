#!/usr/bin/env bash
# e2e_lora.sh — multi-LoRA serving (ROADMAP 3.8) over real sockets. Two
# seeded random adapters for the model plus the base model: each request's
# text is the same when the three run concurrently in one batch as when
# each runs alone, the same on a sequential server, and differs between
# adapters, also with speculative drafts (--spec ngram, --draft-model).
# Also: "model": "<model>:<name>" and "lora" pick the adapter, an
# unknown "lora" is 404, /v1/models lists adapters, run-time load from
# --lora-dir (a path outside it refused), a swap ("replace": true) and an
# unload, each while a request runs on the adapter. E2E_LORA_DEVICE runs the
# adapters on a device too (the leg at the end).
#
# Usage: tests/e2e_lora.sh <dense-model.gguf>   Not part of `make test`.
set -u

MODEL="${1:?usage: e2e_lora.sh <dense-model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8099}"
URL="http://127.0.0.1:$PORT"

n_pass=0
n_fail=0
pass() { echo "  [PASS] $*"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $*"; n_fail=$((n_fail + 1)); }

[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release' first)" >&2; exit 1; }
TMP=$(mktemp -d)
SERVER_PID=
stop_server() {
    [ -n "$SERVER_PID" ] && { kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; }
    SERVER_PID=
}
trap 'stop_server; find "$TMP" -mindepth 0 -delete' EXIT

start_server() {   # extra args...
    # shellcheck disable=SC2086  # E2E_SERVER_ARGS is a flag list
    $BIN --model "$MODEL" --port "$PORT" --server --web-ui off ${E2E_SERVER_ARGS:-} "$@" \
        > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 120); do
        curl -s -o /dev/null "$URL/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    fail "server never became ready: $(tail -3 "$TMP/server.log")"
    stop_server   # a slow start would hold the port for the next server
    return 1
}

# The model's shape: /v1/models has the attention shape, the startup
# banner the FFN width.
start_server || exit 1
SHAPE=$(curl -s "$URL/v1/models" | python3 -c '
import json,sys; m=json.load(sys.stdin)["data"][0]
print(m["n_layers"], m["dim"], m["n_heads"], m["n_kv_heads"])')
stop_server
HIDDEN=$(grep -o 'hidden_dim: [0-9]*' "$TMP/server.log" | head -1 | grep -o '[0-9]*$')

# mk_lora out seed: a rank-8 adapter on q, v and down, F16 values in
# [-0.06, 0.06) from a seeded generator.
mk_lora() {
    # shellcheck disable=SC2086  # SHAPE is four numbers
    python3 - "$1" "$2" $SHAPE "$HIDDEN" <<'PY'
import random, struct, sys
out, seed = sys.argv[1], int(sys.argv[2])
L, dim, nh, nkv, hid = map(int, sys.argv[3:8])
kv = dim // nh * nkv
rank, mask = 8, (1 << 0) | (1 << 2) | (1 << 6)
rnd = random.Random(seed)
def blk(n): return struct.pack("<%de" % n, *[rnd.uniform(-0.06, 0.06) for _ in range(n)])
with open(out, "wb") as f:
    f.write(struct.pack("<IIiifiiiii", 0x41524F4C, 1, L, rank, 16.0, dim, hid, mask, kv, dim) + b"\0" * 24)
    for n, d in ((dim, dim), (dim, kv), (hid, dim)):   # q, v, down
        for _ in range(L): f.write(blk(rank * n) + blk(d * rank))
PY
}
mkdir -p "$TMP/loras"
mk_lora "$TMP/loras/alpha.lora.bin" 1 && mk_lora "$TMP/loras/beta.lora.bin" 2 && mk_lora "$TMP/gamma.lora.bin" 3 \
    || { fail "could not write test adapters (shape: $SHAPE hidden $HIDDEN)"; exit 1; }

body() {   # i model [extra json]
    printf '{"model":"%s","messages":[{"role":"user","content":"Name %d animals that live in water."}],"max_tokens":32,"temperature":0%s}' \
        "$2" "$1" "${3:-}"
}
content() {
    python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["choices"][0]["message"]["content"], end="")' "$1" 2>/dev/null
}
ask() {   # out i model [extra]
    curl -s -o "$TMP/$1.json" -w '%{http_code}' -X POST "$URL/v1/chat/completions" \
        -H "Content-Type: application/json" -d "$(body "$2" "$3" "${4:-}")"
}
LORAS=(--lora "alpha=$TMP/loras/alpha.lora.bin" --lora "beta=$TMP/loras/beta.lora.bin")
NAMES=(base alpha beta)

# --- Sequential server: the reference, one request at a time. ---
start_server "${LORAS[@]}" || exit 1
for k in 0 1 2; do ask "seq$k" 1 "${NAMES[$k]}" > /dev/null; done
stop_server

# --- Parallel server. ---
start_server --parallel 6 --queue-size 8 --lora-dir "$TMP/loras" --lora-max 3 "${LORAS[@]}" || exit 1
for k in 0 1 2; do ask "one$k" 1 "${NAMES[$k]}" > /dev/null; done
pids=
for r in 1 2; do for k in 0 1 2; do ask "mix$r$k" 1 "${NAMES[$k]}" > "$TMP/mix$r$k.code" & pids="$pids $!"; done; done
# shellcheck disable=SC2086  # a list of pids
wait $pids
same=1 codes=1
for r in 1 2; do for k in 0 1 2; do
    [ "$(cat "$TMP/mix$r$k.code")" = 200 ] || codes=0
    [ "$(content "$TMP/mix$r$k.json")" = "$(content "$TMP/one$k.json")" ] || {
        same=0; echo "    ${NAMES[$k]}: alone=$(content "$TMP/one$k.json" | head -c 70)"
        echo "    ${NAMES[$k]}: mixed=$(content "$TMP/mix$r$k.json" | head -c 70)"; }
done; done
[ $codes = 1 ] && [ $same = 1 ] && pass "base + two adapters in one batch: each text equals its request alone" \
    || fail "mixed batch: codes ok=$codes, same text=$same"
s=1; for k in 0 1 2; do [ "$(content "$TMP/one$k.json")" = "$(content "$TMP/seq$k.json")" ] || s=0; done
[ $s = 1 ] && pass "parallel server gives the sequential server's text per adapter" || fail "parallel vs sequential text differs"
a=$(content "$TMP/one0.json") b=$(content "$TMP/one1.json") c=$(content "$TMP/one2.json")
[ -n "$a" ] && [ "$a" != "$b" ] && [ "$a" != "$c" ] && [ "$b" != "$c" ] \
    && pass "base, alpha and beta give three different texts" || fail "adapters do not change the text"

ID=$(curl -s "$URL/v1/models" | python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
ask m1 1 "$ID:beta" > /dev/null
ask m2 1 "$ID" ',"lora":"alpha"' > /dev/null
[ "$(content "$TMP/m1.json")" = "$c" ] && [ "$(content "$TMP/m2.json")" = "$b" ] \
    && pass "\"model\": \"<id>:beta\" and \"lora\": \"alpha\" pick those adapters" || fail "model:name / lora field"
# /v1/messages carries "model" and "lora" to the chat request it becomes.
msg_text() {   # model [extra]
    curl -s -X POST "$URL/v1/messages" -H "Content-Type: application/json" \
        -d "$(body 1 "$1" "${2:-}")" | python3 -c 'import json,sys; print(json.load(sys.stdin)["content"][0]["text"], end="")' 2>/dev/null
}
[ "$(msg_text beta)" = "$c" ] && [ "$(msg_text "$ID" ',"lora":"alpha"')" = "$b" ] \
    && pass "/v1/messages: \"model\": \"beta\" and \"lora\": \"alpha\" pick those adapters" || fail "/v1/messages adapter routing"
code=$(ask m3 1 "$ID" ',"lora":"nope"')
[ "$code" = 404 ] && pass "unknown \"lora\" answers 404" || fail "unknown lora answered $code"
ids=$(curl -s "$URL/v1/models" | python3 -c 'import json,sys; print(" ".join(sorted(m["id"] for m in json.load(sys.stdin)["data"][1:])))')
[ "$ids" = "alpha beta" ] && pass "/v1/models lists the adapters" || fail "/v1/models adapters: $ids"
want=$(sha256sum "$TMP/loras/alpha.lora.bin" | cut -d' ' -f1)
got=$(curl -s "$URL/v1/lora" | python3 -c 'import json,sys; print([m["sha256"] for m in json.load(sys.stdin)["data"] if m["id"]=="alpha"][0])')
[ "$got" = "$want" ] && pass "GET /v1/lora reports each file's SHA-256" || fail "sha256 $got, file $want"

# Run-time load and unload.
post() { curl -s -o "$TMP/post.json" -w '%{http_code}' -X POST "$URL$1" -H "Content-Type: application/json" -d "$2"; }
c1=$(post /v1/lora/load '{"name":"gamma","path":"../gamma.lora.bin"}')
cp "$TMP/gamma.lora.bin" "$TMP/loras/"
c2=$(post /v1/lora/load '{"name":"gamma","path":"gamma.lora.bin"}')
c3=$(post /v1/lora/load '{"name":"gamma","path":"gamma.lora.bin"}')
[ "$c1$c2$c3" = 400200409 ] && pass "load: outside --lora-dir 400, load 200, same name again 409" || fail "load codes $c1 $c2 $c3"
c7=$(post /v1/lora/load '{"name":"delta","path":"alpha.lora.bin"}')
c8=$(post /v1/lora/unload '{"name":"alpha"}')
[ "$c7$c8" = 409409 ] && pass "--lora-max 3 refuses a fourth (409); a startup adapter stays (unload 409)" \
    || fail "cap/pinned codes $c7 $c8"
ask g1 1 gamma > /dev/null
g=$(content "$TMP/g1.json")
[ -n "$g" ] && [ "$g" != "$a" ] && [ "$g" != "$b" ] && pass "a run-time adapter serves requests" || fail "gamma text: $g"
# Swap gamma for alpha's file ("replace": true) while a long request runs
# on gamma: that request finishes with the weights it started with, the
# next request on "gamma" gets alpha's text, and a swap of a name that is
# not loaded is 404.
LONGB='{"model":"gamma","messages":[{"role":"user","content":"Tell a long story."}],'
LONGB+='"max_tokens":200,"ignore_eos":true,"temperature":0}'
curl -s -o "$TMP/swap-long.json" -X POST "$URL/v1/chat/completions" \
    -H "Content-Type: application/json" -d "$LONGB" &
SP=$!
sleep 0.5
c9=$(post /v1/lora/load '{"name":"gamma","path":"alpha.lora.bin","replace":true}')
wait $SP
stoks=$(python3 -c 'import json,sys
print(json.load(open(sys.argv[1]))["usage"]["completion_tokens"])' \
        "$TMP/swap-long.json" 2>/dev/null)
ask g3 1 gamma > /dev/null
c10=$(post /v1/lora/load '{"name":"nope","path":"alpha.lora.bin","replace":true}')
if [ "$c9" = 200 ] && [ "${stoks:-0}" = 200 ] && [ "$(content "$TMP/g3.json")" = "$b" ] &&
   [ "$c10" = 404 ]; then
    pass "swap (replace: true) while a request runs: it finishes (200 tokens), then gamma is alpha"
else
    now=$(content "$TMP/g3.json" | head -c 50)
    fail "swap: load $c9, tokens ${stoks:-none}, missing $c10, gamma now '$now'"
fi
# Unload while a long request runs on it: the request finishes normally.
curl -s -o "$TMP/long.json" -X POST "$URL/v1/chat/completions" -H "Content-Type: application/json" \
    -d '{"model":"gamma","messages":[{"role":"user","content":"Tell a long story."}],"max_tokens":200,"ignore_eos":true,"temperature":0}' &
LP=$!
sleep 0.5
c4=$(post /v1/lora/unload '{"name":"gamma"}')
wait $LP
toks=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["usage"]["completion_tokens"])' "$TMP/long.json" 2>/dev/null)
c5=$(ask g2 1 "$ID" ',"lora":"gamma"')
[ "$c4" = 200 ] && [ "${toks:-0}" = 200 ] && [ "$c5" = 404 ] \
    && pass "unload while a request runs: it finishes (200 tokens), later requests 404" \
    || fail "unload under load: unload $c4, tokens ${toks:-none}, after $c5"
kill -0 "$SERVER_PID" 2>/dev/null && pass "server still up" || fail "server died: $(tail -3 "$TMP/server.log")"
stop_server

# Speculative decoding: draft rows are verified under the row's own
# adapter, so with prompt-lookup drafts (--spec ngram) and with a draft
# model (the base model itself, which runs no adapter) the mixed batch
# gives each request its text without drafts.
spec_case() {   # label server-args...
    local label=$1; shift
    start_server --parallel 6 --queue-size 8 --metrics "$@" "${LORAS[@]}" || return 1
    local pids='' same=1 k
    for k in 0 1 2; do ask "sp$k" 1 "${NAMES[$k]}" ',"speculative":true' > /dev/null & pids="$pids $!"; done
    # shellcheck disable=SC2086  # a list of pids
    wait $pids
    for k in 0 1 2; do [ "$(content "$TMP/sp$k.json")" = "$(content "$TMP/one$k.json")" ] || same=0; done
    local prop
    prop=$(curl -s "$URL/metrics" | awk '/^davros_spec_proposed_total /{print $2}')
    [ $same = 1 ] && [ "${prop:-0}" != 0 ] \
        && pass "$label: base + two adapters in one batch keep their text ($prop drafts)" \
        || fail "$label: same text=$same, drafts=${prop:-none}"
    stop_server
}
spec_case "--spec ngram" --spec ngram
spec_case "--draft-model" --draft-model "$MODEL"

# A default adapter (a bare --lora path): "model" naming the served model
# runs the base model (vLLM), any other unknown "model" the default.
start_server --lora "$TMP/loras/beta.lora.bin" || exit 1
ask d1 1 "$ID" > /dev/null
ask d2 1 "gpt-4o" > /dev/null
[ "$(content "$TMP/d1.json")" = "$a" ] && [ "$(content "$TMP/d2.json")" = "$c" ] \
    && pass "with a default adapter: \"model\": \"<id>\" is the base model, \"gpt-4o\" the default" \
    || fail "default adapter: id gave $(content "$TMP/d1.json" | head -c 50), other gave $(content "$TMP/d2.json" | head -c 50)"
stop_server

# E2E_LORA_DEVICE=vulkan:1 (or cuda): the same adapters on a server whose model runs on the
# device (row 5-93). Each text, alone and in a mixed batch, equals the CPU server's (an F16
# model: the CPU runs Q8_0 projections on 8-bit activations); a run-time load serves too, on
# the primary and on a --serve-model model on the device, and the CLI's --lora with --device
# prints the CPU CLI's text.
if [ -n "${E2E_LORA_DEVICE:-}" ]; then
    D=$E2E_LORA_DEVICE
    start_server --parallel 6 --queue-size 8 --device "$D" --placement single \
        --lora-dir "$TMP/loras" --lora-max 3 "${LORAS[@]}" || exit 1
    on=$(curl -s "$URL/v1/config" | python3 -c \
        'import json,sys; print(json.load(sys.stdin)["features"]["device"]["lora"]["on"])')
    [ "$on" = True ] && pass "--device $D: /v1/config features.device.lora.on" \
        || fail "--device $D: features.device.lora $on"
    for k in 0 1 2; do ask "dev$k" 1 "${NAMES[$k]}" > /dev/null; done
    pids=
    for k in 0 1 2; do ask "dmix$k" 1 "${NAMES[$k]}" > /dev/null & pids="$pids $!"; done
    # shellcheck disable=SC2086  # a list of pids
    wait $pids
    same=1
    for k in 0 1 2; do
        [ "$(content "$TMP/dev$k.json")" = "$(content "$TMP/one$k.json")" ] && \
            [ "$(content "$TMP/dmix$k.json")" = "$(content "$TMP/one$k.json")" ] || {
            same=0; echo "    ${NAMES[$k]}: cpu=$(content "$TMP/one$k.json" | head -c 60)"
            echo "    ${NAMES[$k]}: dev=$(content "$TMP/dev$k.json" | head -c 60)"
            echo "    ${NAMES[$k]}: mixed=$(content "$TMP/dmix$k.json" | head -c 60)"; }
    done
    [ $same = 1 ] \
        && pass "--device $D: base and two adapters, alone and in one batch, give the CPU's text" \
        || fail "--device $D: texts differ from the CPU's"
    c6=$(post /v1/lora/load '{"name":"delta","path":"alpha.lora.bin"}')
    ask ddelta 1 delta > /dev/null
    [ "$c6" = 200 ] && [ "$(content "$TMP/ddelta.json")" = "$b" ] \
        && pass "--device $D: a run-time load serves the CPU's text" \
        || fail "--device $D: load answered $c6, text $(content "$TMP/ddelta.json" | head -c 60)"
    stop_server
    # A served model on the device (--serve-model ...,device=): an adapter
    # loaded for it at run time gives the CPU's text, and its base rows too.
    start_server --parallel 2 --lora-dir "$TMP/loras" \
        --serve-model "dv=$MODEL,device=$D,placement=single" || exit 1
    c7=$(post /v1/lora/load '{"name":"sd","path":"alpha.lora.bin","model":"dv"}')
    ask sbase 1 dv > /dev/null
    ask slora 1 dv ',"lora":"sd"' > /dev/null
    [ "$c7" = 200 ] && [ "$(content "$TMP/sbase.json")" = "$a" ] &&
        [ "$(content "$TMP/slora.json")" = "$b" ] \
        && pass "--serve-model on $D: a run-time adapter and the base give the CPU's text" \
        || fail "--serve-model on $D: load $c7 $(head -c 120 "$TMP/post.json"), base" \
                "'$(content "$TMP/sbase.json" | head -c 40)' lora" \
                "'$(content "$TMP/slora.json" | head -c 40)'"
    stop_server
    # The reply, not the banner.
    cli() { timeout 300 $BIN --model "$MODEL" --prompt "Name 1 animals that live in water." \
        --max-tokens 16 --temperature 0 --no-update-check "$@" 2>/dev/null | tail -2; }
    t_cpu=$(cli --lora "$TMP/loras/alpha.lora.bin") t_base=$(cli)
    t_dev=$(cli --device "$D" --placement single --lora "$TMP/loras/alpha.lora.bin")
    [ -n "$t_cpu" ] && [ "$t_dev" = "$t_cpu" ] && [ "$t_cpu" != "$t_base" ] \
        && pass "--device $D: the CLI's --lora prints the CPU CLI's text" \
        || fail "--device $D CLI: dev '$t_dev' cpu '$t_cpu' base '$t_base'"
fi

# --isolate-engine: a run-time adapter outlives the engine process. Load
# gamma, crash the engine process (DAVROS_TEST_FAULT=abort on a marked
# request), and the new one serves gamma with the same text; an unloaded
# adapter stays unloaded after the next crash.
if [[ " ${E2E_SERVER_ARGS:-} " == *" --isolate-engine "* ]]; then
    rm -f "$TMP/loras/gamma.lora.bin"
    cp "$TMP/gamma.lora.bin" "$TMP/loras/"
    export DAVROS_TEST_FAULT=abort
    start_server --parallel 2 --lora-dir "$TMP/loras" || exit 1
    unset DAVROS_TEST_FAULT
    crash() {   # a marked request: the engine process aborts, a new one starts
        curl -s -o /dev/null -m 60 -X POST "$URL/v1/chat/completions" \
            -H "Content-Type: application/json" \
            -d '{"messages":[{"role":"user","content":"hi @@davros-crash-engine@@"}],
                 "max_tokens":4}'
        for _ in $(seq 1 120); do
            [ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/ready")" = 200 ] && return
            sleep 0.25
        done
    }
    l1=$(post /v1/lora/load '{"name":"gamma","path":"gamma.lora.bin"}')
    ask r1 1 gamma > /dev/null
    crash
    ask r2 1 gamma > /dev/null
    t1=$(content "$TMP/r1.json") t2=$(content "$TMP/r2.json")
    [ "$l1" = 200 ] && [ -n "$t2" ] && [ "$t2" = "$t1" ] \
        && pass "--isolate-engine: a run-time adapter gives the same text after a crash" \
        || fail "--isolate-engine adapter after a crash: load $l1, before '${t1:0:40}'," \
                "after '$(head -c 160 "$TMP/r2.json")'"
    # After an unload and a crash the name loads again: the new engine
    # process did not replay the unloaded adapter (it would refuse the
    # name as taken, and the load would be a 500).
    u1=$(post /v1/lora/unload '{"name":"gamma"}')
    crash
    r3=$(ask r3 1 "$ID" ',"lora":"gamma"')
    l2=$(post /v1/lora/load '{"name":"gamma","path":"gamma.lora.bin"}')
    ask r4 1 gamma > /dev/null
    [ "$u1" = 200 ] && [ "$r3" = 404 ] && [ "$l2" = 200 ] &&
        [ "$(content "$TMP/r4.json")" = "$t1" ] \
        && pass "--isolate-engine: unloaded, then a crash: 404, and the name loads again" \
        || fail "--isolate-engine unload, crash, load: unload $u1, request $r3, load $l2" \
                "$(head -c 120 "$TMP/post.json")"
    stop_server
fi

echo "e2e_lora: $n_pass passed, $n_fail failed"
[ "$n_fail" -eq 0 ]
