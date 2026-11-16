#!/usr/bin/env bash
# tests/e2e_sampling_api.sh — the OpenAI sampling fields on a --parallel 4
# server (ROADMAP 3.4), over real sockets, on /v1/chat/completions and
# /v1/completions, streamed and not:
#   - logprobs: each token's logprob <= 0, at temperature 0 equal to the
#     top-1 alternative's, top_logprobs sorted and of the requested length,
#     streamed chunks carry the same values as the whole response; the
#     completions shape has tokens/token_logprobs/top_logprobs/text_offset;
#     out-of-range values get 400 naming the field;
# Responses are validated with the openai package's models when it is
# installed (pip install openai), else by the checks above only.
# Usage: tests/e2e_sampling_api.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_sampling_api.sh <model.gguf>}"
BIN="./davros"
PORT=$((25000 + $$ % 10000))
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
cleanup() { [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT
PY=python3
[ -x "$HOME/w/venv/bin/python" ] && PY="$HOME/w/venv/bin/python"

$BIN --model "$MODEL" --port "$PORT" --server --web-ui off --parallel 4 --no-update-check \
    > "$TMP/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 240); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
    sleep 0.5
done
BASE="http://127.0.0.1:$PORT/v1"
post() {  # post <name> <path> <json>: body in $TMP/<name>.out, prints the status
    curl -s -o "$TMP/$1.out" -w '%{http_code}' -X POST "$BASE/$2" -H "Content-Type: application/json" -d "$3"
}
check() {  # check <name> <description> <python body; d = parsed JSON (or SSE events), code = status>
    local name=$1 desc=$2 body=$3
    if "$PY" - "$TMP/$name.out" "$TMP/$name.code" <<PY 2>"$TMP/$name.err"; then pass "$desc"; else fail "$desc: $(tail -3 "$TMP/$name.err") $(head -c 400 "$TMP/$name.out")"; fi
import json, sys
raw = open(sys.argv[1]).read()
code = open(sys.argv[2]).read().strip()
if raw.startswith("data: "):
    ev = [l[6:] for l in raw.split("\n") if l.startswith("data: ")]
    assert ev[-1] == "[DONE]", "stream does not end with [DONE]"
    d = [json.loads(e) for e in ev[:-1]]
else:
    d = json.loads(raw)
try:
    import openai.types.chat as oc, openai.types as ot
except ImportError:
    oc = ot = None
$body
PY
}
req() {  # req <name> <path> <json>
    post "$1" "$2" "$3" > "$TMP/$1.code"
}
CHAT='"messages":[{"role":"user","content":"What is the capital of France?"}]'

# ── logprobs ────────────────────────────────────────────────────────────
req lp chat/completions "{$CHAT,\"max_tokens\":8,\"temperature\":0,\"logprobs\":true,\"top_logprobs\":5}"
check lp "chat logprobs: <= 0, equal to the top-1 alternative at temperature 0, 5 sorted alternatives" '
assert code == "200"
c = d["choices"][0]
lp = c["logprobs"]["content"]
assert len(lp) == d["usage"]["completion_tokens"] == 8, len(lp)
assert "".join(t["token"] for t in lp) == c["message"]["content"]
for t in lp:
    top = t["top_logprobs"]
    assert t["logprob"] <= 0 and len(top) == 5
    assert all(top[i]["logprob"] >= top[i + 1]["logprob"] for i in range(4))
    assert top[0]["token"] == t["token"] and abs(top[0]["logprob"] - t["logprob"]) < 1e-6
    assert bytes(t["bytes"]).decode("utf-8", "replace") == t["token"]
assert sum(__import__("math").exp(x["logprob"]) for x in lp[0]["top_logprobs"]) <= 1.0001
if oc: oc.ChatCompletion.model_validate(d)
'
req lps chat/completions "{$CHAT,\"max_tokens\":8,\"temperature\":0,\"logprobs\":true,\"top_logprobs\":5,\"stream\":true}"
cp "$TMP/lp.out" "$TMP/lps.ref"
check lps "chat logprobs streamed: one entry per content chunk, same values as the whole response" '
assert code == "200"
ref = json.load(open(sys.argv[1].replace("lps.out", "lps.ref")))["choices"][0]["logprobs"]["content"]
got = []
for ch in d:
    if oc: oc.ChatCompletionChunk.model_validate(ch)
    for c in ch["choices"]:
        if c.get("logprobs"): got += c["logprobs"]["content"]
        if c["delta"].get("content"): assert c["logprobs"] and len(c["logprobs"]["content"]) >= 1
assert [t["token"] for t in got] == [t["token"] for t in ref]
assert all(abs(a["logprob"] - b["logprob"]) < 1e-5 for a, b in zip(got, ref))
'
req lpc completions '{"prompt":"The capital of France is","max_tokens":6,"temperature":0,"logprobs":3}'
check lpc "completions logprobs: tokens, token_logprobs, top_logprobs (N or N+1), text_offset" '
assert code == "200"
c = d["choices"][0]
L = c["logprobs"]
n = d["usage"]["completion_tokens"]
assert len(L["tokens"]) == len(L["token_logprobs"]) == len(L["top_logprobs"]) == len(L["text_offset"]) == n
assert "".join(L["tokens"]) == c["text"]
off = 0
for tok, lp, top, o in zip(L["tokens"], L["token_logprobs"], L["top_logprobs"], L["text_offset"]):
    assert o == off; off += len(tok)
    assert lp <= 0 and 3 <= len(top) <= 4 and tok in top and abs(top[tok] - lp) < 1e-6
    assert abs(max(top.values()) - lp) < 1e-6  # greedy: the chosen token is the most likely
if ot: ot.Completion.model_validate(d)
'
req lpcs completions '{"prompt":"The capital of France is","max_tokens":6,"temperature":0,"logprobs":3,"stream":true}'
cp "$TMP/lpc.out" "$TMP/lpcs.ref"
check lpcs "completions logprobs streamed: text_offset continues across chunks" '
assert code == "200"
ref = json.load(open(sys.argv[1].replace("lpcs.out", "lpcs.ref")))["choices"][0]["logprobs"]
toks, offs = [], []
for ch in d:
    if ot: ot.Completion.model_validate(ch)
    for c in ch["choices"]:
        if c.get("logprobs"):
            toks += c["logprobs"]["tokens"]; offs += c["logprobs"]["text_offset"]
assert toks == ref["tokens"] and offs == ref["text_offset"], (toks, offs)
'
for case in 'b1:chat/completions:{'"$CHAT"',"logprobs":true,"top_logprobs":21}:top_logprobs' \
            'b2:chat/completions:{'"$CHAT"',"top_logprobs":2}:top_logprobs' \
            'b3:chat/completions:{'"$CHAT"',"logprobs":2}:logprobs' \
            'b4:completions:{"prompt":"x","logprobs":21}:logprobs' \
            'b5:completions:{"prompt":"x","logprobs":true}:logprobs'; do
    name=${case%%:*}; rest=${case#*:}; path=${rest%%:*}; rest=${rest#*:}; body=${rest%:*}; param=${rest##*:}
    code=$(post "$name" "$path" "$body")
    if [ "$code" = 400 ] && grep -q "\"param\":\"$param\"" "$TMP/$name.out"; then
        pass "400 param=$param for $name"
    else
        fail "$name: [$code] $(cat "$TMP/$name.out")"
    fi
done

kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
echo
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
