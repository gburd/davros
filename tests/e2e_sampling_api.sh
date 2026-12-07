#!/usr/bin/env bash
# tests/e2e_sampling_api.sh — the OpenAI sampling fields on a --parallel 4
# server (ROADMAP 3.4), over real sockets, on /v1/chat/completions and
# /v1/completions, streamed and not:
#   - logprobs: each token's logprob <= 0, at temperature 0 equal to the
#     top-1 alternative's, top_logprobs sorted and of the requested length,
#     streamed chunks carry the same values as the whole response; the
#     completions shape has tokens/token_logprobs/top_logprobs/text_offset;
#     out-of-range values get 400 naming the field;
#   - logit_bias -100 on the greedy first token changes it (logprobs stay
#     raw); min_tokens makes a reply the model ends early run longer;
#     stop_token_ids ends a reply before that token with finish_reason stop
#     (its text left out, as vLLM's default include_stop_str_in_output
#     false; vLLM's docstring says otherwise, its detokenizer does this);
#     ids outside the vocabulary get 400;
#   - n=3 with a seed: 3 different choices, the same 3 on a repeat and on a
#     sequential server, streamed chunks interleaved by index; n outside
#     1..--max-n, or with best_of, gets 400;
#   - /v1/completions token-id prompts ([ids] and [[ids], [ids]]) and
#     several string prompts (with n: prompt-major choices); echo prepends
#     the prompt, and with logprobs and max_tokens 0 returns one logprob
#     per prompt token (the first null), as lm-eval-harness asks for;
# Responses are validated with the openai package's models when it is
# installed (pip install openai), else by the checks above only.
# Usage: tests/e2e_sampling_api.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_sampling_api.sh <model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT=$((25000 + $$ % 10000))
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
cleanup() { [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT
# PY: a python with the openai package, if one is at hand.
if [ -z "${PY:-}" ]; then
    PY=python3
    [ -x "$HOME/w/venv/bin/python" ] && PY="$HOME/w/venv/bin/python"
fi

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
assert len(lp) == d["usage"]["completion_tokens"] >= 4, len(lp)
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
    # openai.types.Completion wants a finish_reason; a streamed chunk has
    # null until the last (vLLM too; the client does not validate chunks).
    if ot and ch["choices"] and ch["choices"][0]["finish_reason"]: ot.Completion.model_validate(ch)
    for c in ch["choices"]:
        if c.get("logprobs"):
            toks += c["logprobs"]["tokens"]; offs += c["logprobs"]["text_offset"]
assert toks == ref["tokens"] and offs == ref["text_offset"], (toks, offs)
'
# Greedy sampling reads the raw logits in place; temperature 1 with top_k 1
# (the same tokens) samples from a copy: the same log-probabilities. No
# prefix cache, so the prompt is computed as for lp, the first request (an
# F16 model's logits after a cached prefix differ in the last digits).
req lpk chat/completions "{$CHAT,\"max_tokens\":8,\"temperature\":1,\"top_k\":1,\"logprobs\":true,\"top_logprobs\":5,\"cache_prompt\":false}"
check lpk "logprobs from the in-place row (greedy) equal those from the copy (temperature 1, top_k 1)" '
ref = json.load(open(sys.argv[1].replace("lpk.out", "lp.out")))["choices"][0]["logprobs"]["content"]
got = d["choices"][0]["logprobs"]["content"]
assert code == "200" and [t["token"] for t in got] == [t["token"] for t in ref]
for a, b in zip(got, ref):
    assert a["logprob"] == b["logprob"], (a["logprob"], b["logprob"])
    assert [x["logprob"] for x in a["top_logprobs"]] == [x["logprob"] for x in b["top_logprobs"]]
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

# ── logit_bias, min_tokens, stop_token_ids ────────────────────────────────
# The greedy first token and its id (from the logprobs run above).
first_id=$("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(d["choices"][0]["logprobs"]["content"][0]["top_logprobs"][0]["token"])' "$TMP/lp.out")
tid=$(curl -s -X POST "http://127.0.0.1:$PORT/tokenize" -H "Content-Type: application/json" \
      -d "$("$PY" -c 'import json,sys; print(json.dumps({"prompt": sys.argv[1], "add_special_tokens": False}))' "$first_id")" |
      "$PY" -c 'import json,sys; print(json.load(sys.stdin)["tokens"][0])')
req bias chat/completions "{$CHAT,\"max_tokens\":4,\"temperature\":0,\"logprobs\":true,\"logit_bias\":{\"$tid\":-100}}"
check bias "logit_bias -100 on the greedy first token ($tid) changes the first token; logprobs stay raw" '
assert code == "200"
lp = json.load(open(sys.argv[1].replace("bias.out", "lp.out")))["choices"][0]["logprobs"]["content"][0]
got = d["choices"][0]["logprobs"]["content"][0]
assert got["token"] != lp["token"], (got["token"], lp["token"])
assert got["logprob"] < lp["logprob"]   # raw: the second most likely token
'
# EOS early: a greedy reply that ends before 24 tokens, then min_tokens 24.
# The greedy reply must be short on every host: "Say yes." gave a short
# reply on the EC2 hosts the test was written on and 41 tokens on floki and
# arnold (AVX2), whose kernels round differently.
SHORTQ='"messages":[{"role":"user","content":"What is 2+2? Answer with a number only."}]'
req short chat/completions "{$SHORTQ,\"max_tokens\":64,\"temperature\":0}"
req mint chat/completions "{$SHORTQ,\"max_tokens\":64,\"temperature\":0,\"min_tokens\":24}"
check mint "min_tokens 24 forces a reply the model ends sooner to 24+ tokens" '
s = json.load(open(sys.argv[1].replace("mint.out", "short.out")))
assert s["usage"]["completion_tokens"] < 24 and s["choices"][0]["finish_reason"] == "stop", s["usage"]
assert code == "200" and d["usage"]["completion_tokens"] >= 24, d["usage"]
'
# stop_token_ids: the id of the 4th greedy token of the logprobs run.
fourth=$("$PY" -c 'import json,sys; d=json.load(open(sys.argv[1])); print(json.dumps(d["choices"][0]["logprobs"]["content"][3]["token"]))' "$TMP/lp.out")
sid=$(curl -s -X POST "http://127.0.0.1:$PORT/tokenize" -H "Content-Type: application/json" \
      -d "{\"prompt\":$fourth,\"add_special_tokens\":false}" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["tokens"][0])')
for s in false true; do
    req "sti_$s" chat/completions "{$CHAT,\"max_tokens\":8,\"temperature\":0,\"stop_token_ids\":[$sid],\"stream\":$s}"
    check "sti_$s" "stop_token_ids [$sid] ends the reply before that token, finish_reason stop (stream=$s)" '
ref = json.load(open(sys.argv[1].rsplit("/", 1)[0] + "/lp.out"))["choices"][0]["logprobs"]["content"]
want = "".join(t["token"] for t in ref[:3])
if isinstance(d, list):
    text = "".join(c["choices"][0]["delta"].get("content", "") for c in d if c["choices"])
    fin = [c["choices"][0]["finish_reason"] for c in d if c["choices"] and c["choices"][0]["finish_reason"]]
    usage = d[-1]["usage"]
else:
    text, fin, usage = d["choices"][0]["message"]["content"], [d["choices"][0]["finish_reason"]], d["usage"]
assert code == "200" and text == want and fin == ["stop"] and usage["completion_tokens"] == 3, (text, want, fin, usage)
'
done
for case in 'v1:{'"$CHAT"',"logit_bias":{"999999":5}}:logit_bias' \
            'v2:{'"$CHAT"',"logit_bias":{"a":5}}:logit_bias' \
            'v3:{'"$CHAT"',"stop_token_ids":[999999]}:stop_token_ids' \
            'v4:{'"$CHAT"',"min_tokens":9,"max_tokens":4}:min_tokens'; do
    name=${case%%:*}; rest=${case#*:}; body=${rest%:*}; param=${rest##*:}
    code=$(post "$name" chat/completions "$body")
    if [ "$code" = 400 ] && grep -q "\"param\":\"$param\"" "$TMP/$name.out"; then
        pass "400 param=$param for $name"
    else
        fail "$name: [$code] $(cat "$TMP/$name.out")"
    fi
done

# ── n > 1 ─────────────────────────────────────────────────────────────────
NBODY='"messages":[{"role":"user","content":"Write a short poem about the sea."}],"max_tokens":16,"temperature":1,"seed":42,"n":3'
req n1 chat/completions "{$NBODY}"
req n2 chat/completions "{$NBODY}"
check n1 "n=3 at temperature 1 with a seed: 3 different choices, indexes 0..2, usage sums them" '
assert code == "200"
ch = d["choices"]
assert [c["index"] for c in ch] == [0, 1, 2]
texts = [c["message"]["content"] for c in ch]
assert len(set(texts)) == 3, texts
assert d["usage"]["completion_tokens"] > 16 and d["usage"]["prompt_tokens"] > 0
if oc: oc.ChatCompletion.model_validate(d)
'
check n2 "n=3 repeated with the same seed gives the same 3 choices" '
a = json.load(open(sys.argv[1].replace("n2.out", "n1.out")))
assert [c["message"]["content"] for c in a["choices"]] == [c["message"]["content"] for c in d["choices"]]
'
req ns chat/completions "{$NBODY,\"stream\":true,\"logprobs\":true}"
cp "$TMP/n1.out" "$TMP/ns.ref"
check ns "n=3 streamed: chunks interleave by index, each choice ends with one finish chunk, texts match" '
ref = [c["message"]["content"] for c in json.load(open(sys.argv[1].replace("ns.out", "ns.ref")))["choices"]]
texts, fins, lps = ["", "", ""], [0, 0, 0], [0, 0, 0]
for ch in d:
    if oc: oc.ChatCompletionChunk.model_validate(ch)
    for c in ch["choices"]:
        texts[c["index"]] += c["delta"].get("content") or ""
        if c.get("logprobs"): lps[c["index"]] += len(c["logprobs"]["content"])
        if c["finish_reason"]: fins[c["index"]] += 1
assert texts == ref, (texts, ref)
assert fins == [1, 1, 1] and all(ch["choices"] for ch in d)   # no include_usage: no empty-choices chunk
assert d[-1]["choices"][0]["finish_reason"] and d[-1]["usage"]["completion_tokens"] == sum(lps)
assert sum("usage" in ch for ch in d) == 1
'
req nsu chat/completions "{$NBODY,\"stream\":true,\"stream_options\":{\"include_usage\":true}}"
check nsu "n=3 streamed with include_usage: three finish chunks, then one usage chunk with no choices" '
fins = [c["index"] for ch in d for c in ch["choices"] if c["finish_reason"]]
assert sorted(fins) == [0, 1, 2], fins
assert len({ch["created"] for ch in d}) == 1 and len({ch["id"] for ch in d}) == 1   # one per stream (OpenAI)
assert d[-1]["choices"] == [] and d[-1]["usage"]["completion_tokens"] > 16
assert sum("usage" in ch for ch in d) == 1
'
# The OpenAI quickstart loop reads chunk.choices[0] from every chunk: it
# must not meet a chunk with no choices unless the client asked for one.
cat > "$TMP/loop.py" <<'PY'
import sys
try:
    import openai
except ImportError:
    print("SKIP openai not installed"); sys.exit(0)
c = openai.OpenAI(base_url=sys.argv[1], api_key="x")
text, n = "", 0
for chunk in c.chat.completions.create(model="m", messages=[{"role": "user", "content": "Hi"}],
                                       max_tokens=6, temperature=0, stream=True):
    text += chunk.choices[0].delta.content or ""; n += 1
for chunk in c.completions.create(model="m", prompt="Once upon a time", max_tokens=6, temperature=0,
                                  stream=True):
    text += chunk.choices[0].text; n += 1
u = [ch.usage for ch in c.chat.completions.create(model="m", messages=[{"role": "user", "content": "Hi"}],
                                                   max_tokens=4, stream=True,
                                                   stream_options={"include_usage": True}) if not ch.choices]
assert n > 4 and text and len(u) == 1 and u[0].completion_tokens == 4, (n, text, u)
print("OK", n, "chunks")
PY
if out=$("$PY" "$TMP/loop.py" "$BASE" 2>&1); then
    case $out in SKIP*) echo "  [SKIP] openai client stream loop: $out";;
                 *) pass "openai client: for chunk in stream: chunk.choices[0] (chat and completions); include_usage gives one usage chunk";; esac
else
    fail "openai client stream loop: $(echo "$out" | tail -3)"
fi
req nc completions '{"prompt":"Once upon a time","max_tokens":8,"temperature":1,"seed":7,"n":2}'
check nc "completions n=2: two text_completion choices" '
assert code == "200" and [c["index"] for c in d["choices"]] == [0, 1]
assert d["choices"][0]["text"] != d["choices"][1]["text"]
'
for case in 'n0:{'"$CHAT"',"n":0}:n' 'n9:{'"$CHAT"',"n":9}:n' 'nb:{'"$CHAT"',"n":2,"best_of":2}:n'; do
    name=${case%%:*}; rest=${case#*:}; body=${rest%:*}; param=${rest##*:}
    code=$(post "$name" chat/completions "$body")
    if [ "$code" = 400 ] && grep -q "\"param\":\"$param\"" "$TMP/$name.out"; then
        pass "400 param=$param for $name"
    else
        fail "$name: [$code] $(cat "$TMP/$name.out")"
    fi
done

# ── echo and token-id prompts (/v1/completions) ───────────────────────────
P="The capital of France is"
ids=$(curl -s -X POST "http://127.0.0.1:$PORT/tokenize" -H "Content-Type: application/json" \
      -d "{\"prompt\":\"$P\",\"add_special_tokens\":true}" | "$PY" -c 'import json,sys; print(json.load(sys.stdin)["tokens"])')
req tp completions "{\"prompt\":$ids,\"max_tokens\":6,\"temperature\":0}"
check tp "a token-id prompt gives the same text as the string prompt" '
s = json.load(open(sys.argv[1].replace("tp.out", "lpc.out")))
assert code == "200" and d["choices"][0]["text"] == s["choices"][0]["text"], (d["choices"][0]["text"], s["choices"][0]["text"])
assert d["usage"]["prompt_tokens"] == s["usage"]["prompt_tokens"]
'
req tpp completions "{\"prompt\":[$ids,$ids],\"max_tokens\":6,\"temperature\":0}"
check tpp "two token-id prompts: two choices with the same text, prompt_tokens counted per prompt" '
assert code == "200" and len(d["choices"]) == 2 and d["choices"][0]["text"] == d["choices"][1]["text"]
one = json.load(open(sys.argv[1].replace("tpp.out", "tp.out")))["usage"]["prompt_tokens"]
assert d["usage"]["prompt_tokens"] == 2 * one and d["usage"]["completion_tokens"] == 12
'
req sp completions "{\"prompt\":[\"$P\",\"Once upon a time\"],\"max_tokens\":4,\"temperature\":0,\"n\":2}"
check sp "two string prompts with n=2: 4 choices in prompt order" '
assert code == "200" and [c["index"] for c in d["choices"]] == [0, 1, 2, 3]
t = [c["text"] for c in d["choices"]]
assert t[0] == t[1] and t[2] == t[3] and t[0] != t[2], t
'
req echo completions "{\"prompt\":\"$P\",\"max_tokens\":6,\"temperature\":0,\"echo\":true}"
check echo "echo: the text is the prompt followed by the completion" '
s = json.load(open(sys.argv[1].replace("echo.out", "lpc.out")))["choices"][0]["text"]
assert code == "200" and d["choices"][0]["text"] == "The capital of France is" + s, d["choices"][0]["text"]
assert d["usage"]["completion_tokens"] == 6
'
req echo0 completions "{\"prompt\":\"$P\",\"max_tokens\":0,\"echo\":true,\"logprobs\":1}"
check echo0 "echo + logprobs + max_tokens 0 (lm-eval loglikelihood): the prompt only, one logprob per prompt token, the first null" '
assert code == "200"
c = d["choices"][0]
L = c["logprobs"]
assert c["text"] == "The capital of France is" and d["usage"]["completion_tokens"] == 0
assert len(L["tokens"]) == d["usage"]["prompt_tokens"], (L["tokens"], d["usage"])
assert L["token_logprobs"][0] is None and L["top_logprobs"][0] is None
assert all(x <= 0 for x in L["token_logprobs"][1:]) and L["text_offset"][0] == 0
'
req echol completions "{\"prompt\":\"$P\",\"max_tokens\":4,\"temperature\":0,\"echo\":true,\"logprobs\":2}"
check echol "echo + logprobs: prompt rows then reply rows; the reply rows equal a plain logprobs request" '
assert code == "200"
L = d["choices"][0]["logprobs"]
p = d["usage"]["prompt_tokens"]
assert len(L["tokens"]) == p + 4
ref = json.load(open(sys.argv[1].replace("echol.out", "lpc.out")))["choices"][0]["logprobs"]
assert L["tokens"][p:] == ref["tokens"][:4]
assert all(abs(a - b) < 1e-4 for a, b in zip(L["token_logprobs"][p:], ref["token_logprobs"]))
e0 = json.load(open(sys.argv[1].replace("echol.out", "echo0.out")))["choices"][0]["logprobs"]["token_logprobs"]
assert all(abs(a - b) < 1e-4 for a, b in zip(L["token_logprobs"][1:p], e0[1:]))
'
first=$("$PY" -c 'import json,sys; print(json.dumps(sys.argv[2] + json.load(open(sys.argv[1]))["choices"][0]["logprobs"]["tokens"][0]))' "$TMP/lpc.out" "$P")
req echox completions "{\"prompt\":$first,\"max_tokens\":0,\"echo\":true,\"logprobs\":0}"
check echox "echo of the prompt + its greedy first token: that token gets the logprob the reply gave it" '
ref = json.load(open(sys.argv[1].replace("echox.out", "lpc.out")))["choices"][0]["logprobs"]
L = d["choices"][0]["logprobs"]
assert code == "200" and L["tokens"][-1] == ref["tokens"][0], (L["tokens"], ref["tokens"][0])
assert abs(L["token_logprobs"][-1] - ref["token_logprobs"][0]) < 2e-3, (L["token_logprobs"][-1], ref["token_logprobs"][0])
'
req echoid completions "{\"prompt\":$ids,\"max_tokens\":0,\"echo\":true}"
check echoid "echo of a token-id prompt: the ids decoded piece by piece give the prompt text" '
assert code == "200" and d["choices"][0]["text"].endswith("The capital of France is"), d["choices"][0]["text"]
'
req echos completions "{\"prompt\":\"$P\",\"max_tokens\":4,\"temperature\":0,\"echo\":true,\"stream\":true}"
check echos "echo streamed: the first chunk is the prompt" '
assert code == "200"
t = [c["choices"][0]["text"] for c in d if c["choices"]]
assert t[0] == "The capital of France is" and len([x for x in t if x]) == 5, t
'
for case in 'p1:{"prompt":[]}:prompt' 'p2:{"prompt":[[]]}:prompt' 'p3:{"prompt":[999999]}:prompt' \
            'p4:{"prompt":[1,"a"]}:prompt' 'p5:{"prompt":[1.5]}:prompt'; do
    name=${case%%:*}; rest=${case#*:}; body=${rest%:*}; param=${rest##*:}
    code=$(post "$name" completions "$body")
    if [ "$code" = 400 ] && grep -q "\"param\":\"$param\"" "$TMP/$name.out"; then
        pass "400 param=$param for $name"
    else
        fail "$name: [$code] $(cat "$TMP/$name.out")"
    fi
done

kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=

# The sequential engine (no --parallel) runs the choices one after another:
# the same texts as the parallel server.
$BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check > "$TMP/server2.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 240); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
    sleep 0.5
done
req nseq chat/completions "{$NBODY}"
check nseq "n=3 on a sequential server: the same 3 choices as with --parallel 4" '
a = json.load(open(sys.argv[1].replace("nseq.out", "n1.out")))
assert code == "200"
assert [c["message"]["content"] for c in a["choices"]] == [c["message"]["content"] for c in d["choices"]]
'
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
echo
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
