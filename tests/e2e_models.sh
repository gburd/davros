#!/usr/bin/env bash
# e2e_models.sh — several models in one server (ROADMAP 2.13 / 3.14) over
# real sockets. The primary model plus a second one (--serve-model) and a
# --models-dir: each request's "model" picks its model and gets the text
# that model gives alone (interleaved, 8 at once); token ids are checked
# against that model's vocabulary; an unknown "model" is a 404 here (a
# one-model server runs it on --model); a served model's text equals the
# text it gives as a server's own model (its tokenizer and template); a
# name in --models-dir loads on first use, and one that fails to load
# answers 409 or 422; unload while a request runs waits for it, and /load
# counts that request in models_running; a swap ("replace": true) under 8
# clients drops no request; an idle run-time model unloads after
# --keep-alive and its file is unmapped; with a memory budget that fits
# one run-time model, two names alternating evict each other while
# /health answers within 100 ms, every request gets its model's text, RSS
# stays bounded and the evicted file is unmapped; the server stops
# cleanly, also when SIGTERM arrives during a swap and unload loop
# (E2E_MODELS_SIGTERM_RUNS times, default 1; under ASan every run must end
# without a sanitizer report). With E2E_MODELS_HF and E2E_MODELS_HF_GGUF, a
# Hugging Face directory under --serve-model and in --models-dir. With
# E2E_SERVED_DEVICES (and E2E_MODELS_BIG), served models on two devices
# (section 8).
#
# Usage: tests/e2e_models.sh <model.gguf> <second-model.gguf>
#   E2E_MODELS_SIGTERM_RUNS=N repeats the SIGTERM-during-swaps case.
#   E2E_MODELS_LONG=<gguf> of a model trained for more than 8192 tokens
#     (Qwen3-0.6B) checks a served model's context (section 9).
#   E2E_SERVED_DEVICES="vulkan:0 vulkan:1" (a VULKAN=1 or CUDA=1 build; on
#   a host with one GPU the same device twice, "cuda:0 cuda:0"): section 8;
#   E2E_MODELS_BIG=<gguf> of which the second device holds one copy and not
#   two adds its device-memory checks.
#   Not part of `make test`. Both GGUFs must be models the batched server
#   runs (dense or Qwen3); they should differ in tokenizer or weights.
set -u

MODEL="${1:?usage: e2e_models.sh <model.gguf> <second.gguf>}"
SECOND="${2:?usage: e2e_models.sh <model.gguf> <second.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
# shellcheck source=tests/e2e_keep.sh
. "$(dirname "$0")/e2e_keep.sh"   # E2E_KEEP_LOGS=<dir>: a failing check's server log
PORT="${E2E_PORT:-8099}"
URL="http://127.0.0.1:$PORT"
PY="${PYTHON:-python3}"

n_pass=0
n_fail=0
pass() { echo "  [PASS] $*"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $*"; n_fail=$((n_fail + 1)); e2e_keep "$*"; }
skip() { echo "  [SKIP] $1"; }

[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release' first)" >&2; exit 1; }
TMP=$(mktemp -d)
SERVER_PID=
stop_server() {   # SIGTERM; RC its exit code, or 124 when it was still up 60 s later (then killed)
    if [ -n "$SERVER_PID" ]; then
        kill -TERM "$SERVER_PID" 2>/dev/null
        for _ in $(seq 1 240); do kill -0 "$SERVER_PID" 2>/dev/null || break; sleep 0.25; done
        if kill -0 "$SERVER_PID" 2>/dev/null; then
            echo "    the server was still up 60 s after SIGTERM; killed"
            pkill -KILL -P "$SERVER_PID" 2>/dev/null
            kill -KILL "$SERVER_PID" 2>/dev/null
            wait "$SERVER_PID"
            RC=124
        else
            wait "$SERVER_PID"; RC=$?
        fi
    fi
    SERVER_PID=
}
trap 'stop_server; find "$TMP" -mindepth 0 -delete' EXIT
mkdir -p "$TMP/dir"
ln -s "$(realpath "$SECOND")" "$TMP/dir/second.gguf"
ln -s "$(realpath "$MODEL")" "$TMP/dir/first.gguf"

start_server() {   # extra args...
    # Another process on the port would answer /health while ours dies at bind.
    if curl -s -o /dev/null "$URL/health" 2>/dev/null; then
        fail "port $PORT is taken by another process before the server starts"
        return 1
    fi
    # shellcheck disable=SC2086  # E2E_SERVER_ARGS is a flag list
    $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check --threads 4 \
        --parallel 4 --queue-size 32 ${E2E_SERVER_ARGS:-} "$@" > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        if curl -s -o /dev/null "$URL/health" 2>/dev/null; then
            kill -0 "$SERVER_PID" 2>/dev/null && ! grep -q 'Failed to start API server' \
                "$TMP/server.log" && return 0
            fail "port $PORT is taken by another process: $(tail -2 "$TMP/server.log")"
            return 1
        fi
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    fail "server never became ready: $(tail -3 "$TMP/server.log")"
    stop_server   # a slow start would hold the port for the next server
    return 1
}

# The client: one request per (model, prompt) in a list, `conc` at once;
# prints {"model|i": text} as JSON, or the status for a failed request.
cat > "$TMP/client.py" <<'PY'
import json, sys, urllib.request, concurrent.futures as cf
port, conc, spec = int(sys.argv[1]), int(sys.argv[2]), json.loads(sys.argv[3])
def one(job):
    model, i = job
    b = {"model": model, "messages": [{"role": "user", "content": f"Name {i} animals that live in water."}],
         "max_tokens": 24, "temperature": 0}
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(b).encode(),
                                 {"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=300))
        return f"{model}|{i}", r["model"] + "::" + r["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        return f"{model}|{i}", f"HTTP {e.code}"
with cf.ThreadPoolExecutor(conc) as ex:
    print(json.dumps(dict(ex.map(one, [tuple(j) for j in spec]))))
PY
run() { $PY "$TMP/client.py" "$PORT" "$1" "$2"; }
JOBS='[["first",1],["second",1],["first",2],["second",2],["first",3],["second",3],["first",4],["second",4]]'

# 0. The second model as a server's own model: the text a served model
#    must give (its own tokenizer and chat template, not the primary's).
SAVE_MODEL=$MODEL; MODEL=$SECOND
start_server || exit 1
run 1 '[["any",1],["any",2]]' > "$TMP/own.json"
lp() {   # model: the reply's tokens as logprobs names them (the reply side's tokenizer)
    curl -s "$URL/v1/chat/completions" -H "Content-Type: application/json" -d "{\"model\":\"$1\",
        \"messages\":[{\"role\":\"user\",\"content\":\"Say hello in French.\"}],\"max_tokens\":8,
        \"temperature\":0,\"logprobs\":true}" | $PY -c 'import json,sys
print("|".join(t["token"] for t in json.load(sys.stdin)["choices"][0]["logprobs"]["content"]))'
}
lp any > "$TMP/own_lp.txt"
SHAPE_SECOND=$(curl -s "$URL/v1/config" | $PY -c 'import json,sys
m = json.load(sys.stdin)["model"]; print(m["dim"], m["n_layers"])')   # for 1e's vector
stop_server
MODEL=$SAVE_MODEL

# 1. Reference: each model alone, one request at a time.
start_server --serve-model "first=$TMP/dir/first.gguf" --serve-model "second=$TMP/dir/second.gguf" || exit 1
run 1 "$JOBS" > "$TMP/seq.json"
# Each served model's cost (file plus KV), for the budget in section 5.
read -r BIG_BYTES SMALL_BYTES <<<"$(curl -s "$URL/v1/models" | $PY -c 'import json,sys
b = sorted(m["bytes"] for m in json.load(sys.stdin)["data"] if m["id"] in ("first", "second"))
print(b[1], b[0])')"
# 2. Interleaved, 8 at once.
run 8 "$JOBS" > "$TMP/mix.json"
$PY - "$TMP/seq.json" "$TMP/mix.json" <<'PY' && pass "two models, 8 interleaved requests: each the text it gets alone" || fail "interleaved text differs"
import json, sys
a, b = (json.load(open(f)) for f in sys.argv[1:3])
bad = [k for k in a if a[k] != b[k] or a[k].startswith("HTTP")]
for k in bad: print("   ", k, "alone:", a[k][:60], "| mixed:", b[k][:60])
sys.exit(1 if bad else 0)
PY
$PY - "$TMP/seq.json" <<'PY' && pass "replies name their model, and the two models answer differently" || fail "model names or texts"
import json, sys
a = json.load(open(sys.argv[1]))
ok = all(v.startswith(k.split("|")[0] + "::") for k, v in a.items())
ok = ok and any(a[f"first|{i}"].split("::")[1] != a[f"second|{i}"].split("::")[1] for i in range(1, 5))
sys.exit(0 if ok else 1)
PY
$PY - "$TMP/own.json" "$TMP/seq.json" <<'PY' && pass "a served model gives the text it gives as a server's own model" \
    || fail "served model text differs from the same model served alone"
import json, sys
own, seq = (json.load(open(f)) for f in sys.argv[1:3])
bad = [i for i in (1, 2) if own[f"any|{i}"].split("::", 1)[1] != seq[f"second|{i}"].split("::", 1)[1]]
for i in bad: print("    own:", own[f"any|{i}"][:70], "| served:", seq[f"second|{i}"][:70])
sys.exit(1 if bad else 0)
PY
[ "$(lp second)" = "$(cat "$TMP/own_lp.txt")" ] && pass "logprobs name a served model's tokens with its own tokenizer" \
    || fail "logprobs tokens: served '$(lp second)' own '$(cat "$TMP/own_lp.txt")'"
# Token ids are checked against the model the request runs: an id past
# one model's vocabulary and inside the other's is a 400 on the first and
# runs on the second (prompt, logit_bias and stop_token_ids alike).
read -r VP VS <<<"$(curl -s "$URL/v1/models" | $PY -c 'import json,sys
d = {m["id"]: m for m in json.load(sys.stdin)["data"]}
print(list(d.values())[0]["vocab_size"], d["second"]["vocab_size"])')"
ID=$(( (VP < VS ? VP : VS) + 5 ))
idreq() {   # model, prompt ids, extra JSON: the status
    curl -s -o /dev/null -w '%{http_code}' "$URL/v1/completions" -H "Content-Type: application/json" \
        -d "{\"model\":\"$1\",\"prompt\":[$2],\"max_tokens\":2${3:-}}"
}
P=$(curl -s "$URL/v1/models" | $PY -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
SMALL=$([ "$VP" -lt "$VS" ] && echo "$P" || echo second); LARGE=$([ "$VP" -lt "$VS" ] && echo second || echo "$P")
r="$(idreq "$SMALL" "$ID") $(idreq "$LARGE" "$ID")"
r="$r $(idreq "$SMALL" 1 ",\"logit_bias\":{\"$ID\":1}") $(idreq "$LARGE" 1 ",\"logit_bias\":{\"$ID\":1}")"
r="$r $(idreq "$SMALL" 1 ",\"stop_token_ids\":[$ID]") $(idreq "$LARGE" 1 ",\"stop_token_ids\":[$ID]")"
if [ "$VP" = "$VS" ]; then want="400 400 400 400 400 400"; else want="400 200 400 200 400 200"; fi
[ "$r" = "$want" ] && pass "token ids are checked against the model the request runs (id $ID: $r)" \
    || fail "id $ID ($P vocab $VP, second $VS): $r, want $want"
cfg=$(curl -s "$URL/v1/config" | $PY -c 'import json,sys; m=json.load(sys.stdin)["features"]["models"]; print(m["enabled"], m["runtime_load"])')
[ "$cfg" = "True False" ] && pass "/v1/config reports features.models" || fail "/v1/config models: $cfg"
p=$(run 1 '[["gpt-4o",1]]' | $PY -c 'import json,sys; print(list(json.load(sys.stdin).values())[0].split("::")[0])')
want=$(curl -s "$URL/v1/models" | $PY -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["id"])')
q=$(run 1 "[[\"$want\",1]]" | $PY -c 'import json,sys; print(list(json.load(sys.stdin).values())[0].split("::")[0])')
[ "$p" = "HTTP 404" ] && [ "$q" = "$want" ] && pass "an unknown \"model\" is a 404; the primary's id runs the primary" \
    || fail "unknown model answered '$p', the primary's id '$q'"
stop_server

# 1b. LoRA on a served model: an adapter of the served model's shape loads
#     from --lora-dir for it ("model" in /v1/lora/load), changes its text,
#     and runs by "lora" or "<served>:<adapter>"; the primary refuses it.
#     The adapter: rank 8 on down only, F16 values in [-0.2, 0.2), of the
#     shape the server names for a wrong one; raw completions, so no
#     template's reasoning hides the text.
mkdir -p "$TMP/loras"
start_server --serve-model "second=$TMP/dir/second.gguf" --lora-dir "$TMP/loras" || exit 1
lora_load() {   # body [unload]: the status
    curl -s -o "$TMP/ll.json" -w '%{http_code}' -X POST "$URL/v1/lora/${2:-load}" -d "$1"
}
mk_adapter() {   # n_layers dim q_dim kv_dim hidden_dim: sa.lora.bin of that shape
    $PY - "$TMP/loras/sa.lora.bin" "$@" <<'PY'
import random, struct, sys
out = sys.argv[1]
L, dim, q_dim, kv, hid = map(int, sys.argv[2:7])
rank, mask = 8, 1 << 6
rnd = random.Random(7)
def blk(n): return struct.pack("<%de" % n, *[rnd.uniform(-0.2, 0.2) for _ in range(n)])
with open(out, "wb") as f:
    hdr = struct.pack("<IIiifiiiii", 0x41524F4C, 1, L, rank, 16.0, dim, hid, mask, kv, q_dim)
    f.write(hdr + b"\0" * 24)
    for _ in range(L): f.write(blk(rank * hid) + blk(dim * rank))   # down
PY
}
# The served model's shape: a probe adapter of the wrong one is refused,
# and the server log names the model's (lora_load_ex).
mk_adapter 1 1 1 1 1
lora_load '{"name":"probe","path":"sa.lora.bin","model":"second"}' > /dev/null
SHAPE=$(grep -o 'model: n_layers=[0-9]* dim=[0-9]* q_dim=[0-9]* kv_dim=[0-9]* hidden_dim=[0-9]*' \
    "$TMP/server.log" | tail -1 | grep -o '=[0-9]*' | tr -d = | tr '\n' ' ')
# shellcheck disable=SC2086  # five numbers
mk_adapter $SHAPE || fail "no adapter written (shape '$SHAPE')"
c1=$(lora_load '{"name":"sa","path":"sa.lora.bin","model":"second"}')
c2=$(lora_load '{"name":"sa","path":"sa.lora.bin","model":"nope"}')
listed=$(curl -s "$URL/v1/lora" | $PY -c 'import json,sys
print(" ".join(m["model"] + "/" + m["id"] for m in json.load(sys.stdin)["data"]))')
ids=$(curl -s "$URL/v1/models" | $PY -c 'import json,sys
print(" ".join(m["id"] for m in json.load(sys.stdin)["data"][1:]))')
[ "$c1 $c2" = "200 404" ] && [ "$listed" = "second/sa" ] && [ "$ids" = "second second:sa" ] \
    && pass "/v1/lora/load \"model\" loads an adapter for a served model (listed under it)" \
    || fail "served-model adapter load: $c1 $c2 (want 200 404), /v1/lora '$listed'," \
            "/v1/models '$ids'"
chat() {   # model [extra]: the completion's text, or HTTP <code>
    curl -s -w '\n%{http_code}' "$URL/v1/completions" -H "Content-Type: application/json" \
        -d "{\"model\":\"$1\",\"prompt\":\"The animals that live in water are\",
        \"max_tokens\":16,\"temperature\":0${2:-}}" | $PY -c 'import json,sys
b, code = sys.stdin.read().rsplit("\n", 1)
print(json.loads(b)["choices"][0]["text"] if code == "200" else "HTTP " + code)'
}
base=$(chat second) by_field=$(chat second ',"lora":"sa"') by_name=$(chat second:sa)
[ -n "$base" ] && [ "${base#HTTP}" = "$base" ] && [ "$by_field" = "$by_name" ] \
    && [ "${by_field#HTTP}" = "$by_field" ] && [ "$by_field" != "$base" ] \
    && pass "the adapter changes the served model's text, by \"lora\" or \"second:sa\"" \
    || fail "served adapter: base '${base:0:40}' lora '${by_field:0:40}' name '${by_name:0:40}'"
P=$(curl -s "$URL/v1/models" | $PY -c 'import json,sys
print(json.load(sys.stdin)["data"][0]["id"])')
p=$(chat "$P" ',"lora":"sa"')
u=$(lora_load '{"name":"sa","model":"second"}' unload)
after=$(chat second ',"lora":"sa"')
[ "$p" = "HTTP 404" ] && [ "$u" = 200 ] && [ "$after" = "HTTP 404" ] \
    && pass "the primary has no such adapter (404); unload for the served model removes it" \
    || fail "primary with the served adapter '$p' (want HTTP 404), unload $u, after '$after'"
stop_server

# 1c. Prompt-lookup drafts on a served model: "speculative": true drafts
#     (davros_spec_proposed_total rises) and the greedy text stays the
#     text without drafts. A prompt that repeats itself gives the n-gram
#     lookup something to propose.
start_server --serve-model "second=$TMP/dir/second.gguf" --metrics || exit 1
spec_text() {   # extra: the completion's text
    curl -s "$URL/v1/completions" -H "Content-Type: application/json" -d "{\"model\":\"second\",
        \"prompt\":\"1 2 3 4 5 6 7 8 1 2 3 4 5 6 7 8 1 2 3 4\",\"max_tokens\":24,
        \"temperature\":0$1}" | $PY -c 'import json,sys
print(json.load(sys.stdin)["choices"][0]["text"])'
}
drafts() { curl -s "$URL/metrics" | awk '/^davros_spec_proposed_total /{print $2}'; }
# Under --isolate-engine /metrics reads the engine process's last snapshot,
# sent every 0.1 s while the engine holds work, so a read right after a
# reply may miss its last step (1 read in 30 on a c7i). The first snapshot
# after a reply follows within one interval (the engine was busy at the
# last), so a counter read for a comparison waits until two reads 0.5 s
# apart agree.
settled() {   # counter function: its value once it holds still
    local a b i
    a=$($1)
    for i in 1 2 3 4 5 6 7 8; do
        sleep 0.5
        b=$($1)
        [ "$a" = "$b" ] && break
        a=$b
    done
    echo "$b"
}
plain=$(spec_text ',"speculative":false') d0=$(settled drafts)
spec=$(spec_text ',"speculative":true') d1=$(settled drafts)
[ -n "$plain" ] && [ "$spec" = "$plain" ] && [ "${d1:-0}" -gt "${d0:-0}" ] \
    && pass "a served model drafts with \"speculative\": true ($((d1 - d0)) drafts), same text" \
    || fail "served drafts: drafts ${d0:-?} -> ${d1:-?}, plain '${plain:0:40}' spec '${spec:0:40}'"
stop_server

# 1c'. A served model's own draft model (,draft=): the file itself as its
#     draft, so its drafts are accepted even on a prompt without repeats
#     (where prompt lookup proposes none), and the text stays the text
#     without drafts; /v1/models names the draft. A draft of another
#     vocabulary (the primary, when the two differ) is refused at load.
# --ctx-size: the copy loaded later gets the same context (each served
# model's is sized against the free RAM the ones before it left).
start_server --serve-model "second=$TMP/dir/second.gguf,draft=$TMP/dir/second.gguf" \
    --models-dir "$TMP/dir" --metrics --models-memory-mb 100000000 --ctx-size 2048 || exit 1
accepted() { curl -s "$URL/metrics" | awk '/^davros_spec_accepted_total /{print $2}'; }
# A prompt with no repeats: prompt lookup finds little to propose there
# (2 accepted of Qwen3-0.6B's 24 tokens, from repeats in its own reply),
# while a model drafting for itself has most drafts accepted (15 with
# SmolLM2-1.7B and with Qwen3-0.6B), so at least a third of the tokens
# accepted means the draft model drafted. A sentence to continue, not an
# instruction: SmolLM2-1.7B answers the raw instruction "Write a short
# note about the sea." with its end token first, drafting nothing.
free_text() {
    curl -s "$URL/v1/completions" -H "Content-Type: application/json" -d "{\"model\":\"second\",
        \"prompt\":\"The sea is\",\"max_tokens\":24,
        \"temperature\":0$1}" | $PY -c 'import json,sys
print(json.load(sys.stdin)["choices"][0]["text"])'
}
plain=$(free_text ',"speculative":false') a0=$(settled accepted)
dspec=$(free_text ',"speculative":true') a1=$(settled accepted)
served() {   # field: the "second" entry's field in /v1/models
    curl -s "$URL/v1/models" | $PY -c 'import json,sys
print([m.get(sys.argv[1]) for m in json.load(sys.stdin)["data"] if m["id"] == "second"][0])' "$1"
}
dname=$(served draft_model)
[ -n "$plain" ] && [ "$dspec" = "$plain" ] && [ $(( ${a1:-0} - ${a0:-0} )) -ge 8 ] &&
    [ "$dname" = second.gguf ] \
    && pass "a served model drafts with its own draft model ($((a1 - a0)) accepted), same text" \
    || fail "served draft model: accepted ${a0:-?} -> ${a1:-?}, draft '$dname', plain\
 '${plain:0:40}' spec '${dspec:0:40}'"
# A reply whose first token is the end token is a 200 with no text, 0
# completion tokens and finish "stop", drafted or not, and drafts nothing:
# SmolLM2-1.7B answers the raw instruction below so; a model that writes
# text there passes the check by its first clause.
eos_first() {   # extra: "<status> <tokens> <finish> <text length>" of the reply
    curl -s -w '\n%{http_code}' "$URL/v1/completions" -H "Content-Type: application/json" \
        -d "{\"model\":\"second\",\"prompt\":\"Write a short note about the sea.\",
        \"max_tokens\":24,\"temperature\":0$1}" | $PY -c 'import json,sys
b, code = sys.stdin.read().rsplit("\n", 1)
j = json.loads(b) if code == "200" else {}
c = (j.get("choices") or [{}])[0]
print(code, j.get("usage", {}).get("completion_tokens"), c.get("finish_reason"),
      len(c.get("text", "")))'
}
r0=$(settled accepted) e_plain=$(eos_first ',"speculative":false')
e_spec=$(eos_first ',"speculative":true')
r1=$(settled accepted)
read -r ec _ _ el <<<"$e_spec"
{ [ "$e_plain" = "$e_spec" ] && [ "$ec" = 200 ] && [ "$el" -gt 0 ]; } ||
    { [ "$e_plain" = "$e_spec" ] && [ "$e_spec" = "200 0 stop 0" ] && [ "$r1" = "$r0" ]; } \
    && pass "the raw instruction: a 200 with text, or ended at its first token (0 tokens,\
 stop, nothing drafted), the same drafted or not ($e_spec)" \
    || fail "end-first reply: plain '$e_plain' spec '$e_spec', accepted $r0 -> $r1"
# The draft's charge in --models-memory-mb: with the model as its own draft,
# the bytes double (its file again, and its own KV again: a Qwen3 draft
# counted at dim / n_heads was half its KV, review w8-api8c-2 F4). The
# server's budget is one no load reaches: the default, the free RAM at
# start, need not hold the model, its draft and the second copy (3 x 14.7 GB
# for SmolLM2-1.7B's 4 slots of 8192 F32 positions, against 30 GB free on a
# c7i.4xlarge), and the KV is reserved, not touched: the second copy took
# 2.1 GB of the host's RAM there.
code=$(curl -s -o "$TMP/alone.json" -w '%{http_code}' -X POST "$URL/v1/models/load" \
       -d '{"name":"alone","path":"second.gguf"}')
read -r dbytes abytes <<<"$(curl -s "$URL/v1/models" | $PY -c 'import json,sys
d = {m["id"]: m.get("bytes") for m in json.load(sys.stdin)["data"]}
print(d.get("second"), d.get("alone"))')"
[ "$abytes" != None ] && [ "$dbytes" = $((2 * abytes)) ] \
    && pass "its draft is charged its file and its own KV ($dbytes = 2 * $abytes)" \
    || fail "draft charge: with the draft $dbytes, alone $abytes (load $code\
 $(head -c 120 "$TMP/alone.json"))"
pvocab=$(curl -s "$URL/v1/config" | $PY -c 'import json,sys
print(json.load(sys.stdin)["model"]["vocab_size"])')
if [ "$pvocab" != "$(served vocab_size)" ]; then
    code=$(curl -s -o "$TMP/dload.json" -w '%{http_code}' -X POST "$URL/v1/models/load" \
           -d '{"name":"d2","path":"second.gguf","draft":"first.gguf"}')
    [ "$code" = 422 ] && grep -q 'draft model' "$TMP/dload.json" \
        && pass "a draft of another vocabulary is refused at load (422)" \
        || fail "draft of another vocabulary: $code $(head -c 200 "$TMP/dload.json")"
else
    skip "a draft of another vocabulary: both models have the same vocabulary"
fi
stop_server

# 1d. Whole-engine requests on a served model run on its own slot 0:
#     best_of 2 picks between two of its texts, and echo with logprobs
#     scores its prompt with its own tokenizer; the greedy best_of text is
#     the served model's plain text.
start_server --serve-model "second=$TMP/dir/second.gguf" || exit 1
cmpl() {   # extra: "status|text|best_of.n|echoed", the text JSON-quoted (one line)
    curl -s -w '\n%{http_code}' "$URL/v1/completions" -H "Content-Type: application/json" \
        -d "{\"model\":\"second\",\"prompt\":\"The capital of France is\",\"max_tokens\":8,
        \"temperature\":0$1}" | $PY -c 'import json,sys
b, code = sys.stdin.read().rsplit("\n", 1)
r = json.loads(b) if code == "200" else {}
c = r.get("choices", [{}])[0]
print(code, json.dumps(c.get("text", "")), r.get("best_of", {}).get("n", ""),
      c.get("text", "").startswith("The capital of France is"), sep="|")'
}
IFS='|' read -r c0 t0 _ _ <<<"$(cmpl '')"
IFS='|' read -r c1 t1 n1 _ <<<"$(cmpl ',"best_of":2')"
IFS='|' read -r c2 _ _ e2 <<<"$(cmpl ',"echo":true,"logprobs":1')"
[ "$c0 $c1 $c2" = "200 200 200" ] && [ "$n1" = 2 ] && [ "$t1" = "$t0" ] && [ "$e2" = True ] \
    && pass "best_of and echo with logprobs run on a served model (its own slot 0)" \
    || fail "served exclusive jobs: codes $c0 $c1 $c2, best_of.n '$n1', text '$t0' vs '$t1'," \
            "echoed '$e2'"
stop_server
# mcts on a served model while the primary serves other clients, with --prm
# (the primary's own file as the judge): the PRM's forward runs on the
# primary's SIMD pool, which one caller may use at a time, so a served model
# self-scores and nothing hangs; the primary's mcts uses the PRM.
start_server --serve-model "second=$TMP/dir/second.gguf" --prm "$MODEL" || exit 1
r=$($PY - "$PORT" <<'PY'
import json, sys, threading, urllib.request
U = f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions"
M = U.replace("chat/completions", "models")
primary = json.load(urllib.request.urlopen(M))["data"][0]["id"]
res = []
def req(model, mcts):
    b = {"model": model, "messages": [{"role": "user", "content": "What is 17 * 23?"}],
         "max_tokens": 48, "temperature": 0}
    if mcts: b["mcts"] = {"simulations": 4, "expand": 2, "step_tokens": 16}
    try:
        r = json.load(urllib.request.urlopen(urllib.request.Request(U, json.dumps(b).encode(),
            {"Content-Type": "application/json"}), timeout=120))
        res.append((model, mcts, 200, r.get("mcts", {}).get("scorer")))
    except Exception as e:
        res.append((model, mcts, repr(e)[:60], None))
th = [threading.Thread(target=req, args=("second", True), daemon=True) for _ in range(2)]
th += [threading.Thread(target=req, args=(primary, False), daemon=True) for _ in range(4)]
for t in th: t.start()
for t in th: t.join(150)
req(primary, True)
ok = (len(res) == 7 and all(x[2] == 200 for x in res)
      and [x[3] for x in res if x[1] and x[0] == "second"] == ["self", "self"]
      and [x[3] for x in res if x[1] and x[0] == primary] == ["prm"])
print("ok" if ok else "bad %s" % res)
PY
)
[ "$r" = ok ] \
    && pass "mcts on a served model beside primary traffic, with --prm: it self-scores, no hang" \
    || fail "mcts on a served model with --prm: $r"
stop_server

# 1e. Steering on a served model: --control-vector files load again at
#     each served model's width (the primary must fit them too, as without
#     served models). With the second file as both the primary and the
#     served model, a vector steers the served model's text by name, to
#     the primary's steered text; on a server whose vector fits only the
#     primary, the served model answers 400 and the primary steers.
start_server --serve-model "second=$TMP/dir/second.gguf" || exit 1
P=$(curl -s "$URL/v1/models" | $PY -c 'import json,sys
print(json.load(sys.stdin)["data"][0]["id"])')
read -r PD PL <<<"$(curl -s "$URL/v1/config" | $PY -c 'import json,sys
m = json.load(sys.stdin)["model"]; print(m["dim"], m["n_layers"])')"
stop_server
read -r SD SL <<<"$SHAPE_SECOND"
mkcv() {   # name dim n_layers
    $PY tools/make_control_vector.py "$TMP/$1.gguf" --dim "$2" --layers "1-$(($3 - 1))" --seed 7
}
mkcv cv_s "$SD" "$SL" && mkcv cv_p "$PD" "$PL" ||
    fail "no control vectors written (primary $PD x $PL, second $SD x $SL)"
steer() {   # model extra: the completion's text, or HTTP <code>
    curl -s -w '\n%{http_code}' "$URL/v1/completions" -H "Content-Type: application/json" \
        -d "{\"model\":\"$1\",\"prompt\":\"The animals that live in water are\",
        \"max_tokens\":12,\"temperature\":0$2}" | $PY -c 'import json,sys
b, code = sys.stdin.read().rsplit("\n", 1)
print(json.loads(b)["choices"][0]["text"] if code == "200" else "HTTP " + code)'
}
SERVE2=(--serve-model "second=$TMP/dir/second.gguf")
SAVE_MODEL=$MODEL; MODEL=$SECOND
start_server "${SERVE2[@]}" --control-vector-scaled "$TMP/cv_s.gguf:0" || exit 1
PS=$(curl -s "$URL/v1/models" | $PY -c 'import json,sys
print(json.load(sys.stdin)["data"][0]["id"])')
# The smallest scale of 8, 32 and 128 that changes the primary's text: a
# unit vector's nudge is relative to the hidden state, so a wider model
# needs more (SmolLM2-1.7B's text is the plain one at 8 and changes at
# 32, the 135M's changes at 8). The served model must match the primary
# there.
plain=$(steer second '') prim_plain=$(steer "$PS" '') SV='' prim=$prim_plain
for sc in 8 32 128; do
    SV=",\"steering\":{\"vector\":\"cv_s\",\"scale\":$sc}"
    prim=$(steer "$PS" "$SV")
    [ "${prim#HTTP}" = "$prim" ] && [ "$prim" != "$prim_plain" ] && break
done
steered=$(steer second "$SV")
[ -n "$plain" ] && [ "${steered#HTTP}" = "$steered" ] && [ "$steered" != "$plain" ] \
    && [ "$steered" = "$prim" ] \
    && pass "a control vector steers a served model by name, as it steers the same primary" \
    || fail "served steering (scale $sc): plain '${plain:0:30}' steered '${steered:0:30}'\
 primary '${prim:0:30}'"
stop_server
MODEL=$SAVE_MODEL
# A vector of the primary's shape fits a served model of the same width and
# depth too (SmolLM2 Q8_0 with SmolLM2 F16), so that pair cannot show it.
if [ "$PD" = "$SD" ] && [ "$PL" = "$SL" ]; then
    skip "a vector that fits only the primary: both models are $PD wide with $PL layers"
else
    start_server "${SERVE2[@]}" --control-vector-scaled "$TMP/cv_p.gguf:0" || exit 1
    s=$(steer second ',"steering":{"vector":"cv_p","scale":8}')
    p=$(steer "$P" ',"steering":{"vector":"cv_p","scale":8}')
    [ "$s" = "HTTP 400" ] && [ "${p#HTTP}" = "$p" ] \
        && pass "a vector that fits only the primary: 400 on the served model, the primary steers" \
        || fail "primary-only vector: served '$s' (want HTTP 400), primary '${p:0:40}'"
    stop_server
fi

start_server || exit 1
p=$(run 1 '[["gpt-4o",1]]' | $PY -c 'import json,sys; print(list(json.load(sys.stdin).values())[0].split("::")[0])')
[ "$p" = "$want" ] && pass "a one-model server runs any \"model\" on --model ($p)" || fail "one-model server answered '$p'"
stop_server

# 3. --models-dir: on-demand load, unload under a running request, swap
#    under load (keep-alive off, so nothing else unloads meanwhile).
start_server --models-dir "$TMP/dir" --keep-alive 0 || exit 1
r=$(run 1 '[["second",1]]')
echo "$r" | grep -q '"second|1": "second::' && pass "a name in --models-dir loads on first request" || fail "on-demand load: $r"
MODEL_BYTES=$(curl -s "$URL/v1/models" | $PY -c 'import json,sys
print(max(m.get("bytes", 0) for m in json.load(sys.stdin)["data"]))')
curl -s -o "$TMP/long.json" -X POST "$URL/v1/chat/completions" -H "Content-Type: application/json" \
    -d '{"model":"second","messages":[{"role":"user","content":"Tell a long story."}],"max_tokens":200,"ignore_eos":true,"temperature":0}' &
LP=$!
sleep 0.5
ld=$(curl -s "$URL/load" | $PY -c 'import json,sys; d=json.load(sys.stdin); print(d.get("models_running"), d["running"])')
u=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$URL/v1/models/unload" -d '{"name":"second"}')
wait $LP
toks=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["usage"]["completion_tokens"])' "$TMP/long.json" 2>/dev/null)
names=$(curl -s "$URL/v1/models" | $PY -c 'import json,sys; print(" ".join(m["id"] for m in json.load(sys.stdin)["data"][1:]))')
[ "$u" = 200 ] && [ "${toks:-0}" = 200 ] && [ -z "$names" ] \
    && pass "unload while a request runs: it finishes (200 tokens), the model leaves /v1/models" \
    || fail "unload under load: unload $u, tokens ${toks:-none}, listed '$names'"
[ "$ld" = "1 0" ] && pass "/load counts a served model's running request in models_running, not running" \
    || fail "/load while a served request ran: models_running running = '$ld'"
# Swap under 8 clients: "swap" serves first.gguf, then second.gguf under the same name.
c=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$URL/v1/models/load" -d '{"name":"swap","path":"first.gguf"}')
SW='['$(for i in $(seq 1 32); do printf '["swap",%d],' $((i % 4 + 1)); done | sed 's/,$//')']'
run 8 "$SW" > "$TMP/swap.json" & CP=$!
sleep 1
s=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$URL/v1/models/load" -d '{"name":"swap","path":"second.gguf","replace":true}')
wait $CP
bad=$($PY -c 'import json,sys; print(sum(1 for v in json.load(open(sys.argv[1])).values() if v.startswith("HTTP")))' "$TMP/swap.json")
[ "$c$s" = 200200 ] && [ "$bad" = 0 ] && pass "swap under 8 clients: 32 requests, none dropped" \
    || fail "swap: load $c, replace $s, failed requests $bad"
after=$(run 1 '[["swap",1]]' | $PY -c 'import json,sys; v=list(json.load(sys.stdin).values())[0]; print(v if not v.startswith("swap::") else v.split("::",1)[1])')
ref=$($PY -c 'import json,sys; print(json.load(open(sys.argv[1]))["second|1"].split("::",1)[1])' "$TMP/seq.json")
[ "$after" = "$ref" ] && pass "after the swap the name serves the new file's text" || fail "after swap: '$after' vs '$ref'"
code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$URL/v1/models/load" -d '{"name":"x","path":"../etc"}')
[ "$code" = 400 ] && pass "a path outside --models-dir is refused (400)" || fail "outside path answered $code"
stop_server

# 3b. A CPU reload right after an unload (5-164): the unloaded copy's heap is freed 1.5 s
#     after its engine stops (DAVROS_TEST_RETIRE_MS), and the reload waits for it, since
#     the Q8_0 16-row and Q4_K x8 repacks size themselves from free RAM; the reload's
#     weights take the same form as the first load's.
DAVROS_TEST_RETIRE_MS=1500 start_server --models-dir "$TMP/dir" --keep-alive 0 || exit 1
forms() { grep -cE '(Q8_0|Q4_K): [0-9]+ projections repacked' "$TMP/server.log"; }
f0=$(forms); r1=$(run 1 '[["second",1]]'); f1=$(forms)
u=$(curl -s --max-time 120 -o /dev/null -w '%{http_code}' -X POST "$URL/v1/models/unload" \
    -d '{"name":"second"}')
r2=$(run 1 '[["second",1]]'); f2=$(forms)
waited=$(grep -c "a load waited [0-9]* ms for unloaded model second's memory" "$TMP/server.log")
stop_server
[ "$u" = 200 ] && [ "$waited" = 1 ] && [ "$r1" = "$r2" ] && [ $((f2 - f1)) = $((f1 - f0)) ] \
    && pass "a CPU reload after an unload waits for the unloaded copy's memory (forms $f1, $f2)" \
    || fail "CPU reload after unload: unload $u, waited $waited, forms $f1 then $f2,\
 replies '${r1:0:60}' '${r2:0:60}'"

# 4. --keep-alive 2: an idle run-time model unloads and its file is unmapped.
start_server --models-dir "$TMP/dir" --keep-alive 2 || exit 1
run 1 '[["second",1]]' > /dev/null
DPID=$SERVER_PID
sleep 6   # --keep-alive 2, sweep every 0.2 s
names=$(curl -s "$URL/v1/models" | $PY -c 'import json,sys; print(" ".join(m["id"] for m in json.load(sys.stdin)["data"][1:]))')
maps=$(grep -cE 'second.gguf|first.gguf|'"$(basename "$(realpath "$SECOND")")" "/proc/$DPID/maps" 2>/dev/null)
[ -z "$names" ] && [ "${maps:-1}" = 0 ] && pass "idle run-time models unload after --keep-alive and are unmapped" \
    || fail "keep-alive: listed '$names', mappings ${maps:-?}"
stop_server

# 5. A budget for one run-time model (the larger cost plus half the
#    smaller: room for either alone, never both, whatever the two
#    models' sizes): 20 requests alternating first and second each evict
#    the other. The
#    load runs on the blocking pool and the eviction never waits for an
#    engine on the loop, so /health stays fast and the evicted model is
#    freed (2026-11-22, review: the load ran on the loop, the eviction
#    waited 10 s there for an engine that ran on that loop, then leaked it).
MB=$(( (BIG_BYTES + SMALL_BYTES / 2) / 1048576 + 1 ))
# The section proves nothing unless the budget holds the larger model alone
# and not both: stop here, loudly, if the costs read above (or the MiB
# rounding of a tiny model) break that.
if ! [ "${SMALL_BYTES:-0}" -gt 0 ] 2>/dev/null || [ $(( MB * 1048576 )) -lt "$BIG_BYTES" ] ||
    [ $(( MB * 1048576 )) -ge $(( BIG_BYTES + SMALL_BYTES )) ]; then
    fail "section 5 needs a budget for one model: costs '${BIG_BYTES:-}' and '${SMALL_BYTES:-}'" \
         "bytes give $MB MiB"
    exit 1
fi
printf 'not a gguf' > "$TMP/dir/junk.gguf"
start_server --models-dir "$TMP/dir" --keep-alive 0 --models-memory-mb "$MB" || exit 1
# A file in --models-dir that cannot load answers its own status, never
# the primary's text: 422 for a file the server cannot run, 409 for one
# that does not fit the budget while a request holds the other model.
errof() {   # model: "status param"
    curl -s -w ' %{http_code}' "$URL/v1/chat/completions" -H "Content-Type: application/json" -d "{\"model\":\"$1\",
        \"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"max_tokens\":2}" | $PY -c 'import json,sys
t = sys.stdin.read(); b, c = t.rsplit(" ", 1)
print(c, json.loads(b).get("error", {}).get("param"))'
}
j=$(errof junk)
run 1 '[["first",1]]' > /dev/null   # loaded before the long request holds it
# The holder must outlast the load of "second": once it ends, "first" is
# idle and the budget evicts it, and the load answers 200, as it should.
# That load reads 1.8 GB and repacks it, 13-15 s on a c7i.4xlarge (2000
# tokens of the holder took 14 s there, and lost the race whenever the
# file had left the page cache). 6000 tokens take about 40 s. The client
# hangs up once the 409 is in, which stops the request.
curl -s -o /dev/null "$URL/v1/chat/completions" -H "Content-Type: application/json" \
    -d '{"model":"first","messages":[{"role":"user","content":"Tell a long story."}],
        "max_tokens":6000,"ignore_eos":true}' &
LP=$!
sleep 1
b=$(errof second)
held=$(kill -0 "$LP" 2>/dev/null && echo held || echo ended)
kill "$LP" 2>/dev/null
wait $LP 2>/dev/null
if [ "$j" = "422 model" ] && [ "$b" = "409 model" ]; then
    pass "a model in --models-dir that fails to load: 422 (bad file), 409 (budget), naming model"
elif [ "$held" = ended ]; then
    fail "over budget: the request holding first ended before second's load was answered" \
         "('$j' junk, '$b'): the check proves nothing on a host this slow"
else
    fail "failed loads answered '$j' (junk), '$b' (over budget)"
fi
cat > "$TMP/evict.py" <<'PY'
import json, sys, threading, time, urllib.request, urllib.error
port, pid, ref = int(sys.argv[1]), int(sys.argv[2]), json.load(open(sys.argv[3]))
U = f"http://127.0.0.1:{port}"
def rss():
    for l in open(f"/proc/{pid}/status"):
        if l.startswith("VmRSS:"): return int(l.split()[1]) * 1024
stop, worst = False, [0.0]
def poll():
    while not stop:
        t = time.monotonic()
        try: urllib.request.urlopen(U + "/health", timeout=30).read()
        except Exception as e: errs.append(f"health: {e!r}"[:120]); return
        worst[0] = max(worst[0], time.monotonic() - t); time.sleep(0.02)
errs = []
# A daemon, so a dead server reports below instead of leaving this thread to hang the script.
th = threading.Thread(target=poll, daemon=True); th.start()
bad, rs = [], []
for k in range(20):
    model, i = ("first", "second")[k % 2], k % 4 + 1
    b = {"model": model, "messages": [{"role": "user", "content": f"Name {i} animals that live in water."}],
         "max_tokens": 24, "temperature": 0}
    req = urllib.request.Request(U + "/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    try:
        r = json.load(urllib.request.urlopen(req, timeout=120))
        got = r["model"] + "::" + r["choices"][0]["message"]["content"]
    except urllib.error.HTTPError as e:
        got = f"HTTP {e.code}"
    except Exception as e:   # a reset or a dead server: report it, do not hang
        got = f"error {e!r}"
    if got != ref[f"{model}|{i}"]: bad.append((model, i, got[:60]))
    try: rs.append(rss())
    except OSError as e: errs.append(f"rss: {e!r}"[:120]); break
stop = True; th.join(timeout=35)
print(json.dumps({"bad": bad, "errors": errs, "health_max": worst[0],
                  "rss_first": max(rs[:2] or [0]), "rss_last": rs[-1] if rs else 0}))
PY
res=$($PY "$TMP/evict.py" "$PORT" "$SERVER_PID" "$TMP/seq.json")
echo "    $res"
$PY - "$res" "$MODEL_BYTES" <<'PY' && pass "a budget for one model, 20 alternating requests: each its model's text, /health < 100 ms, RSS bounded" \
    || fail "evicting under a budget for one model"
import json, sys
r, mb = json.loads(sys.argv[1]), int(sys.argv[2])
# After nine more swaps nothing should stay behind: a quarter of a model's
# cost leaves room for heap noise and still catches one leaked load (glibc's
# arenas kept each evicted model's heap until served_models_collect trimmed).
sys.exit(0 if not r["bad"] and not r["errors"] and r["health_max"] < 0.1
         and r["rss_last"] < r["rss_first"] + mb // 4 else 1)
PY
# The last request ran "second" (k = 19); one more for "first" evicts it.
run 1 '[["first",1]]' > /dev/null
sleep 0.5
maps=$(grep -c "$(basename "$(realpath "$SECOND")")" "/proc/$SERVER_PID/maps" 2>/dev/null)
[ "${maps:-1}" = 0 ] && pass "the evicted model is unmapped" || fail "evicted model: mappings ${maps:-?}"
stop_server
[ "${RC:-1}" = 0 ] && pass "the server exits 0 after serving several models" || fail "exit status ${RC:-?}"

# 6. SIGTERM while 4 clients run and a swapper replaces and unloads the
#    model every 0.2 s (--keep-alive 1: the keeper sweeps every 0.1 s, so a
#    sweep is often freeing a model when the signal comes). The server
#    must exit 0 with no sanitizer report: shutdown waits for every model
#    load, unload and sweep on the blocking pool before it frees the
#    models (2026-11-22, review: one ASan run in 36 leaked six served
#    models' KV pools with the keeper's sweep still running at exit).
cat > "$TMP/swapper.py" <<'PY'
import json, sys, threading, time, urllib.request, urllib.error
U = f"http://127.0.0.1:{sys.argv[1]}"
def post(path, body):
    r = urllib.request.Request(U + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    try: urllib.request.urlopen(r, timeout=60).read()
    except Exception: pass
def client():
    while True:
        post("/v1/chat/completions", {"model": "swap", "messages": [{"role": "user", "content": "Count to 5."}],
                                      "max_tokens": 8, "temperature": 0})
for _ in range(4): threading.Thread(target=client, daemon=True).start()
k = 0
while True:
    post("/v1/models/load", {"name": "swap", "path": ("first.gguf", "second.gguf")[k % 2], "replace": True})
    if k % 3 == 2: post("/v1/models/unload", {"name": "swap"})
    k += 1; time.sleep(0.2)
PY
# 7. Hugging Face directories (E2E_MODELS_HF=<dir>, E2E_MODELS_HF_GGUF=<its
#    GGUF>): --serve-model on a directory counts its shards' bytes, not the
#    directory inode's, and a name in --models-dir loads <dir>/<name>/; both
#    give the text the GGUF of the same model gives.
if [ -f "${E2E_MODELS_HF:-}/config.json" ] && [ -f "${E2E_MODELS_HF_GGUF:-}" ]; then
    ln -s "$(realpath "$E2E_MODELS_HF")" "$TMP/dir/hfdir"
    ln -s "$(realpath "$E2E_MODELS_HF_GGUF")" "$TMP/dir/hfgguf.gguf"
    shard=$(du -bLc "$E2E_MODELS_HF"/*.safetensors | tail -1 | cut -f1)
    start_server --serve-model "pinned=$TMP/dir/hfdir/" --serve-model "pinnedg=$TMP/dir/hfgguf.gguf" \
        --models-dir "$TMP/dir" --keep-alive 0 || exit 1
    # The directory and its GGUF hold the same weights and get the same KV,
    # so their charges differ by the GGUF's header only.
    d=$(curl -s "$URL/v1/models" | $PY -c 'import json,sys
b = {m["id"]: m.get("bytes", 0) for m in json.load(sys.stdin)["data"]}
print(abs(b.get("pinned", 0) - b.get("pinnedg", 0)))')
    run 1 '[["pinned",1],["hfdir",1],["hfgguf",1]]' > "$TMP/hf.json"
    stop_server
    [ -n "$d" ] && [ "$d" -lt $((shard / 10)) ] \
        && pass "--serve-model on a directory is charged as its GGUF (differ by $d bytes)" \
        || fail "--serve-model directory and GGUF charges differ by ${d:-?} bytes (shards $shard)"
    $PY - "$TMP/hf.json" <<'PY' && pass "a directory under --serve-model and in --models-dir: the GGUF's text" \
        || fail "HF directory text: $(cat "$TMP/hf.json")"
import json, sys
d = json.load(open(sys.argv[1]))
t = {k: v.split("::", 1)[-1] for k, v in d.items()}
ok = not any(v.startswith("HTTP") for v in d.values()) and t["pinned|1"] == t["hfdir|1"] == t["hfgguf|1"]
if not ok: print("   ", d)
sys.exit(0 if ok else 1)
PY
else
    echo "  (E2E_MODELS_HF / E2E_MODELS_HF_GGUF not set: directory checks skipped)"
fi

# 8. Served models on devices (E2E_SERVED_DEVICES="<dev0> <dev1>", two GPUs
#    of a VULKAN=1 or CUDA=1 build, e.g. "vulkan:0 vulkan:1"): each model
#    on its own device gives that device's bits (the greedy reply and its
#    logprobs equal the model's as the primary on --device <dev>), beside
#    a CPU model that gives the CPU's, also all three at once; /v1/models
#    names each one's device and parts; a load naming a device the host
#    lacks is a 422 that says what the host has. With E2E_MODELS_BIG (a
#    model of which <dev1> holds one copy and not two, e.g. SmolLM2-1.7B
#    Q8_0 on a 4 GB GPU): a second copy on <dev1> is refused while the
#    first holds it and fits once the first is unloaded, or evicted for
#    --models-memory-mb, so a device model's exit frees its device memory.
if [ -n "${E2E_SERVED_DEVICES:-}" ]; then
    read -r D0 D1 <<<"$E2E_SERVED_DEVICES"
    # No prompt cache: a repeat would decode the prompt's last token as one
    # row, and a GPU's kernels for one row and for a prefill's differ in bits.
    lpv() {   # model: "token logprob|..." of its greedy reply
        curl -s --max-time 300 "$URL/v1/chat/completions" -H "Content-Type: application/json" -d "{
            \"model\":\"$1\",\"messages\":[{\"role\":\"user\",\"content\":\"Name 3 animals.\"}],
            \"max_tokens\":16,\"temperature\":0,\"logprobs\":true,\"cache_prompt\":false}" |
            $PY -c '
import json, sys
try:
    c = json.load(sys.stdin)["choices"][0]["logprobs"]["content"]
    print("|".join("%s %s" % (t["token"], t["logprob"]) for t in c))
except Exception as e:
    print("error", e)'
    }
    mload() {   # body: "<status> <message>" of POST /v1/models/load
        curl -s --max-time 300 -o "$TMP/mload.json" -w '%{http_code} ' -X POST \
            "$URL/v1/models/load" -d "$1"
        head -c 300 "$TMP/mload.json"
    }
    # References: the model as the primary on each device, and on the CPU.
    # --spec off throughout: a GPU primary drafts by default, a CPU one not.
    for d in "$D0" "$D1" cpu; do
        start_server --device "$d" --placement single --spec off || exit 1
        lpv any > "$TMP/ref.$d"
        stop_server
    done
    start_server --spec off --models-dir "$TMP/dir" --keep-alive 0 \
        --serve-model "g0=$TMP/dir/first.gguf,device=$D0,placement=single" \
        --serve-model "g1=$TMP/dir/first.gguf,device=$D1,placement=single" \
        --serve-model "c=$TMP/dir/first.gguf" || exit 1
    for m in g0 g1 c; do lpv "$m" > "$TMP/alone.$m"; done
    lp_pids=
    for m in g0 g1 c; do lpv "$m" > "$TMP/mixed.$m" & lp_pids="$lp_pids $!"; done
    # shellcheck disable=SC2086  # the pids, one word each
    wait $lp_pids   # a bare wait would wait for the server too
    ok_msg="two served models on $D0 and $D1, one on the CPU: each gives its device's bits,"
    ok_msg="$ok_msg alone and all three at once"
    bad_msg="served models on devices: not their devices' bits"
    $PY - "$TMP" "$D0" "$D1" <<'PY' && pass "$ok_msg" || fail "$bad_msg"
import sys
t, d0, d1 = sys.argv[1:4]
r = lambda f: open(f"{t}/{f}").read().strip()
ref = {"g0": r(f"ref.{d0}"), "g1": r(f"ref.{d1}"), "c": r("ref.cpu")}
ok = True
for m in ref:
    for run in ("alone", "mixed"):
        if r(f"{run}.{m}") != ref[m] or ref[m].startswith("error"):
            ok = False
            print(f"    {m} {run}: {r(f'{run}.{m}')[:120]}\n    reference: {ref[m][:120]}")
# The check is empty unless the devices' bits differ from the CPU's.
if ref["g0"] == ref["c"] or ref["g1"] == ref["c"]:
    ok = False
    print("    a device's logprobs equal the CPU's: this pair of devices cannot tell them apart")
sys.exit(0 if ok else 1)
PY
    dv=$(curl -s --max-time 30 "$URL/v1/models" | $PY -c 'import json,sys
d = {m["id"]: m for m in json.load(sys.stdin)["data"]}
print(" ".join("%s=%s/%s" % (k, d[k].get("device"),
                              ",".join(p["kind"] for p in d[k].get("parts", [])))
               for k in ("g0", "g1", "c")))')
    want="g0=$D0/${D0%%:*} g1=$D1/${D1%%:*} c=cpu/"
    cv=$(curl -s --max-time 30 "$URL/v1/config" | $PY -c 'import json,sys
s = {m["id"]: m for m in json.load(sys.stdin)["features"]["models"]["served"]}
print(" ".join("%s=%s/%d" % (k, s[k]["device"], s[k]["parts"]) for k in ("g0", "g1", "c")))')
    [ "$dv" = "$want" ] && [ "$cv" = "g0=$D0/1 g1=$D1/1 c=cpu/0" ] \
        && pass "/v1/models and /v1/config name each served model's device and parts ($dv)" \
        || fail "devices: /v1/models '$dv' (expected '$want'), /v1/config '$cv'"
    NO="${D1%%:*}:7"   # the backend of <dev1>, index 7: a device the hosts we test on lack
    r=$(mload "{\"name\":\"x\",\"path\":\"first.gguf\",\"device\":\"$NO\"}")
    case "$r" in
        "422 "*"$NO"*"this host has"*)
            pass "a load naming a device the host lacks: 422 saying what it has" ;;
        *) fail "load on $NO: $r" ;;
    esac
    r=$(mload '{"name":"x","path":"first.gguf","ngl":4}')
    case "$r" in
        "400 "*) pass "ngl without a device is refused (400)" ;;
        *) fail "ngl alone: $r" ;;
    esac
    stop_server
    # A device list in --serve-model keeps its commas (device=cpu,<dev1>).
    # Which of the two the measured split gives layers depends on the build
    # (at -O0 the CPU is too slow to get one), so the check is that the
    # list arrives whole, its parts hold every layer, and each part is on a
    # device of the list.
    start_server --spec off \
        --serve-model "l=$TMP/dir/first.gguf,device=cpu,$D1,placement=single" || exit 1
    lv=$(curl -s --max-time 30 "$URL/v1/models" | $PY -c 'import json,sys
d = {m["id"]: m for m in json.load(sys.stdin)["data"]}
parts = d["l"]["parts"]
kinds = sorted(set(p["kind"] for p in parts))
print(d["l"]["device"], sum(p["layers"] for p in parts), ",".join(kinds))')
    nl=$(curl -s --max-time 30 "$URL/v1/config" | $PY -c 'import json,sys
print(json.load(sys.stdin)["model"]["n_layers"])')
    stop_server
    case "$lv" in
        "cpu,$D1 $nl cpu" | "cpu,$D1 $nl ${D1%%:*}" | "cpu,$D1 $nl cpu,${D1%%:*}")
            pass "--serve-model device=cpu,$D1: a list, its parts on its devices ($lv)" ;;
        *) fail "--serve-model device list: '$lv' (want cpu,$D1, $nl layers)" ;;
    esac
    if [ -f "${E2E_MODELS_BIG:-}" ]; then
        ln -sfn "$(realpath "$E2E_MODELS_BIG")" "$TMP/dir/big.gguf"
        BIG="{\"path\":\"big.gguf\",\"device\":\"$D1\",\"placement\":\"single\""
        # The unloaded copy's parts are freed 1.5 s after its engine stops
        # (DAVROS_TEST_RETIRE_MS), so the load after the unload must wait
        # for that memory, not size the device without it.
        DAVROS_TEST_RETIRE_MS=1500 start_server --spec off --models-dir "$TMP/dir" --keep-alive 0 ||
            exit 1
        # b1 serves a request first, so its engine runs and its unload is
        # deferred to the engine's stop, as an in-use model's is.
        a=$(mload "$BIG,\"name\":\"b1\"}"); lpv b1 > /dev/null; b=$(mload "$BIG,\"name\":\"b2\"}")
        u=$(curl -s --max-time 120 -o /dev/null -w '%{http_code}' -X POST \
            "$URL/v1/models/unload" -d '{"name":"b1"}')
        c=$(mload "$BIG,\"name\":\"b2\"}")
        stop_server
        case "$a|$b|$u|$c" in "200 "*"|422 "*"$D1"*"free"*"|200|200 "*)
            pass "$D1 holds one big copy: a second is refused (422 naming the device), then fits\
 once the first is unloaded" ;;
            *) fail "big copies on $D1: first '${a:0:80}', second '${b:0:200}', unload $u,\
 again '${c:0:200}'" ;;
        esac
        # --models-memory-mb for one copy: the second's load evicts the
        # first, whose device memory must be free before the second is placed.
        mb=$(( $(stat -Lc %s "$E2E_MODELS_BIG") * 3 / 2 >> 20 ))
        start_server --spec off --models-dir "$TMP/dir" --keep-alive 0 \
            --models-memory-mb "$mb" || exit 1
        a=$(mload "$BIG,\"name\":\"b1\"}"); lpv b1 > /dev/null; b=$(mload "$BIG,\"name\":\"b2\"}")
        ids=$(curl -s --max-time 30 "$URL/v1/models" | $PY -c 'import json,sys
print(" ".join(m["id"] for m in json.load(sys.stdin)["data"][1:]))')
        txt=$(lpv b2)
        stop_server
        [ "${a%% *}|${b%% *}|$ids" = "200|200|b2" ] && [ "${txt#error}" = "$txt" ] \
            && pass "--models-memory-mb evicts the first copy and frees $D1 for the second, which\
 serves" \
            || fail "eviction on $D1: first '${a:0:80}', second '${b:0:200}', listed '$ids',\
 reply '${txt:0:60}'"
    else
        echo "  (E2E_MODELS_BIG not set: the device-memory checks are skipped)"
    fi
else
    echo "  (E2E_SERVED_DEVICES not set: served models on devices skipped)"
fi

# 9. A served model's context (row 3-125), with E2E_MODELS_LONG=<gguf> of a
#    model trained for more than 8192 tokens (Qwen3-0.6B: 40960): loaded
#    from --models-dir it gets more than 8192 where the RAM allows and
#    answers a prompt longer than 8192; ctx_size asks for less; a budget
#    with room for a short context cuts it and says so; one without room
#    for 512 tokens is a 409 that names the numbers.
if [ -f "${E2E_MODELS_LONG:-}" ]; then
    ln -sfn "$(realpath "$E2E_MODELS_LONG")" "$TMP/dir/long.gguf"
    mload() { curl -s --max-time 600 -w ' %{http_code}' -X POST "$URL/v1/models/load" -d "$1"; }
    ctxof() {   # model: context_length and trained_context_length in /v1/models
        curl -s --max-time 30 "$URL/v1/models" | $PY -c 'import json,sys
m = [m for m in json.load(sys.stdin)["data"] if m["id"] == sys.argv[1]]
print(m[0].get("context_length"), m[0].get("trained_context_length")) if m else print("none none")' "$1"
    }
    start_server --models-dir "$TMP/dir" --keep-alive 0 || exit 1
    mload '{"name":"long"}' > /dev/null
    read -r c t <<<"$(ctxof long)"
    # ~8500 tokens: past the old 8192 cap, short enough for a loaded CI host.
    code=$($PY - "$PORT" <<'PY'
import json, sys, urllib.request, urllib.error
words = " ".join(f"item{i} is blue." for i in range(1300))
b = {"model": "long", "messages": [{"role": "user", "content": words + " What colour is item7?"}],
     "max_tokens": 4, "temperature": 0}
r = urllib.request.Request(f"http://127.0.0.1:{sys.argv[1]}/v1/chat/completions", json.dumps(b).encode(),
                           {"Content-Type": "application/json"})
try:
    u = json.load(urllib.request.urlopen(r, timeout=2400))["usage"]["prompt_tokens"]
    print(200, u)
except urllib.error.HTTPError as e:
    print(e.code, 0)
PY
)
    read -r st pt <<<"$code"
    [ "${t:-0}" -gt 8192 ] && [ "${c:-0}" -gt 8192 ] && [ "$st" = 200 ] && [ "${pt:-0}" -gt 8192 ] \
        && pass "a --models-dir model gets its context ($c of $t trained) and answers a $pt-token prompt" \
        || fail "served context: $c of $t trained, a ${pt:-?}-token prompt answered $st"
    r=$(mload '{"name":"short","path":"long.gguf","ctx_size":3000}')
    [ "${r##* }" = 200 ] && echo "$r" | grep -q '"context_length":3000' && [ "$(ctxof short)" = "3000 $t" ] \
        && pass "ctx_size asks for a context (3000), said in the load answer and /v1/models" \
        || fail "ctx_size 3000: load '$r', listed '$(ctxof short)'"
    r=$(mload '{"name":"bad","path":"long.gguf","ctx_size":"lots"}')
    [ "${r##* }" = 400 ] && echo "$r" | grep -q ctx_size \
        && pass "a ctx_size that is not a length: 400 naming ctx_size" || fail "bad ctx_size: $r"
    stop_server
    # Budgets: the file and 1000 MiB holds a cut context; the file and 50
    # MiB not the 512 tokens' KV (112 MiB for Qwen3-0.6B).
    fmb=$(( $(stat -Lc %s "$E2E_MODELS_LONG") >> 20 ))
    start_server --models-dir "$TMP/dir" --keep-alive 0 --models-memory-mb $((fmb + 1000)) || exit 1
    r=$(mload '{"name":"long"}')
    read -r c _ <<<"$(ctxof long)"
    [ "${r##* }" = 200 ] && [ "${c:-0}" -ge 512 ] && [ "$c" -lt 8192 ] &&
        grep -q "models-memory-mb) limits it" "$TMP/server.log" \
        && pass "a budget with room for a short context cuts it to $c and says why in the log" \
        || fail "cut by the budget: load '${r:0:160}', context ${c:-?}"
    stop_server
    start_server --models-dir "$TMP/dir" --keep-alive 0 --models-memory-mb $((fmb + 50)) || exit 1
    r=$(mload '{"name":"long"}')
    [ "${r##* }" = 409 ] && echo "$r" | grep -q 'context of 512 tokens' \
        && pass "a budget without room for 512 tokens: 409 naming the numbers" \
        || fail "refused by the budget: ${r:0:240}"
    stop_server
else
    echo "  (E2E_MODELS_LONG not set: the served-context checks are skipped)"
fi

bad=0
for i in $(seq 1 "${E2E_MODELS_SIGTERM_RUNS:-1}"); do
    start_server --models-dir "$TMP/dir" --keep-alive 1 || exit 1
    $PY "$TMP/swapper.py" "$PORT" > /dev/null 2>&1 & SWP=$!
    sleep "$(( (i % 4) + 3 ))"
    stop_server
    kill "$SWP" 2>/dev/null; wait "$SWP" 2>/dev/null
    if [ "${RC:-1}" != 0 ] || grep -qE "Sanitizer|runtime error" "$TMP/server.log"; then
        bad=$((bad + 1))
        echo "    run $i: exit ${RC:-?}"; grep -m3 -E -A8 "Sanitizer|runtime error" "$TMP/server.log"
    fi
done
[ "$bad" = 0 ] && pass "SIGTERM during swaps and unloads: ${E2E_MODELS_SIGTERM_RUNS:-1} runs exit 0, no sanitizer report" \
    || fail "SIGTERM during swaps: $bad of ${E2E_MODELS_SIGTERM_RUNS:-1} runs failed"

# --isolate-engine: a run-time model and a --serve-model one outlive the
# engine process. Load "third" from --models-dir, crash the engine process
# (DAVROS_TEST_FAULT=abort), and both models answer with the text they
# gave before; one unloaded before the next crash stays unloaded there
# (a load by name loads it again, on demand).
if [[ " ${E2E_SERVER_ARGS:-} " == *" --isolate-engine "* ]]; then
    cp "$TMP/dir/second.gguf" "$TMP/dir/third.gguf"
    # No core: dumping one keeps a crashed engine process alive for minutes
    # (systemd-coredump on arnold: 66-126 s), past the waits below. The
    # check after the first crash makes that silent stretch on purpose.
    ulimit -c 0
    export DAVROS_TEST_FAULT=abort
    start_server --serve-model "second=$TMP/dir/second.gguf" --models-dir "$TMP/dir" || exit 1
    unset DAVROS_TEST_FAULT
    PID0=$(curl -s "$URL/v1/models" | $PY -c 'import json,sys
print(json.load(sys.stdin)["data"][0]["id"])')
    isorestarts() {
        curl -s "$URL/v1/config" | $PY -c 'import json,sys
print(json.load(sys.stdin)["features"]["isolate_engine"]["restarts"])'
    }
    # The marker on the primary, named: with served models a request
    # without a model is a 404. One crash request ends one engine process,
    # or two: a child that dies before the parent saw the job start leaves it
    # unstarted, the next child is given it again (engine-process.md section
    # 3), and that child arms the fault from the job's messages too (arnold
    # under load: 2 of 24). A second death counts only when the log shows the
    # next child armed by the same job ("test fault armed by job <id>");
    # CRASH_DEATHS is 1, 2 for that case, or 0 when the deaths do not add up.
    crash() {
        local r0 a0; r0=$(isorestarts)
        a0=$(grep -c 'test fault armed by job ' "$TMP/server.log")
        local body="{\"model\":\"$PID0\",\"max_tokens\":4,"
        body+='"messages":[{"role":"user","content":"hi @@davros-crash-engine@@"}]}'
        curl -s -o /dev/null --max-time 60 "$URL/v1/chat/completions" \
            -H "Content-Type: application/json" -d "$body"
        for _ in $(seq 1 240); do
            [ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/ready")" = 200 ] && break
            sleep 0.25
        done
        local d ids; d=$(( $(isorestarts) - r0 ))
        ids=$(grep 'test fault armed by job ' "$TMP/server.log" | tail -n +"$((a0 + 1))" |
              sed 's/.*armed by job //' | sort -u | wc -l)
        CRASH_DEATHS=0
        { [ "$d" = 1 ] || [ "$d" = 2 ]; } && [ "$ids" = 1 ] &&
            [ "$(grep -c 'test fault armed by job ' "$TMP/server.log")" = $((a0 + d)) ] &&
            CRASH_DEATHS=$d
    }
    lc=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$URL/v1/models/load" \
         -d '{"name":"third"}')
    # The server keeps the registry: /v1/config lists the run-time load too,
    # though the engine process's own document predates it.
    served=$(curl -s "$URL/v1/config" | $PY -c 'import json,sys
print(" ".join(m["id"] for m in json.load(sys.stdin)["features"]["models"]["served"]))')
    [ "$served" = "second third" ] \
        && pass "--isolate-engine: /v1/config lists a run-time load ($served)" \
        || fail "--isolate-engine: /v1/config served '$served', want 'second third'"
    before=$(run 2 '[["second",1],["third",1]]')
    crash
    after=$(run 2 '[["second",1],["third",1]]')
    restarts=$(isorestarts)
    [ "$lc" = 200 ] && [ "$CRASH_DEATHS" -ge 1 ] && [ "$restarts" = "$CRASH_DEATHS" ] &&
        [ "$after" = "$before" ] &&
        [ "${before#*HTTP}" = "$before" ] \
        && pass "--isolate-engine: after an engine-process crash both served models answer," \
                "same text" \
        || fail "--isolate-engine served models after a crash: load $lc, restarts $restarts," \
                "before '${before:0:80}' after '${after:0:80}'"
    # An engine process that stops answering before it ends, as one
    # dumping core does: requests for both served models wait for the next
    # process and get their text, and a run-time load asked of the stopped
    # one answers a retryable 503 and loads on the retry.
    kid=$(pgrep -P "$SERVER_PID" | head -1)
    kill -STOP "$kid"
    run 2 '[["second",1],["third",1]]' > "$TMP/held.json" &
    HP=$!
    curl -s -o /dev/null -w '%{http_code}' --max-time 120 -X POST "$URL/v1/models/load" \
         -d '{"name":"first"}' > "$TMP/held-load" &
    LP=$!
    sleep 1
    kill -KILL "$kid"
    wait "$HP" "$LP"
    for _ in $(seq 1 240); do
        [ "$(curl -s -o /dev/null -w '%{http_code}' "$URL/ready")" = 200 ] && break
        sleep 0.25
    done
    held=$(cat "$TMP/held.json") hl=$(cat "$TMP/held-load")
    hl2=$(curl -s -o /dev/null -w '%{http_code}' --max-time 120 -X POST "$URL/v1/models/load" \
          -d '{"name":"first"}')
    r1=$(isorestarts)
    [ "$r1" = $((restarts + 1)) ] && [ "$held" = "$before" ] && [ "$hl" = 503 ] &&
        [ "$hl2" = 200 ] \
        && pass "--isolate-engine: a stopped engine process's requests follow the restart," \
                "its load answers 503 and the retry 200" \
        || fail "--isolate-engine stopped engine process: restarts $restarts -> $r1, load $hl" \
                "then $hl2, held '${held:0:80}'"
    restarts=$r1
    u=$(curl -s -o /dev/null -w '%{http_code}' -X POST "$URL/v1/models/unload" \
        -d '{"name":"second"}')
    crash
    listed=$(curl -s "$URL/v1/models" | $PY -c 'import json,sys
print(" ".join(m["id"] for m in json.load(sys.stdin)["data"][1:]))')
    again=$(run 1 '[["second",1]]')
    r2=$(isorestarts)
    [ "$u" = 200 ] && [ "$CRASH_DEATHS" -ge 1 ] && [ "$r2" = $((restarts + CRASH_DEATHS)) ] &&
        [ "${listed/second/}" = "$listed" ] &&
        [ "${again#*second::}" != "$again" ] \
        && pass "--isolate-engine: an unloaded --serve-model model stays out after a crash;" \
                "a load by name brings it back" \
        || fail "--isolate-engine unload then crash: unload $u, restarts $r2, listed '$listed'," \
                "again '${again:0:80}'"
    stop_server
    # SIGTERM during a run-time load, twice. The server's load asks the
    # engine process only after 40 s (DAVROS_TEST_LOAD_ASK_MS), when the
    # server's 30 s drain has stopped its loop: the ask is refused at once
    # and the server exits 0 when the load's thread returns. Then the
    # engine process's load takes 20 s (DAVROS_TEST_LOAD_MS) and ends
    # during that process's teardown: no fault there, and exit 0.
    for hook in DAVROS_TEST_LOAD_ASK_MS=40000 DAVROS_TEST_LOAD_MS=20000; do
        export "${hook?}"
        start_server --models-dir "$TMP/dir" || exit 1
        unset "${hook%%=*}"
        curl -s -o /dev/null --max-time 90 -X POST "$URL/v1/models/load" -d '{"name":"third"}' &
        LDP=$!
        sleep 0.3
        t0=$(date +%s)
        stop_server
        wait "$LDP" 2>/dev/null
        dt=$(( $(date +%s) - t0 ))
        [ "$RC" = 0 ] && [ "$dt" -lt 55 ] && ! grep -q 'fatal signal' "$TMP/server.log" \
            && pass "--isolate-engine: SIGTERM during a run-time load ($hook) exits 0 in $dt s" \
            || fail "--isolate-engine: SIGTERM during a load ($hook): exit $RC after $dt s," \
                    "faults $(grep -c 'fatal signal' "$TMP/server.log")"
    done
fi

echo "e2e_models: $n_pass passed, $n_fail failed"
[ "$n_fail" -eq 0 ]
