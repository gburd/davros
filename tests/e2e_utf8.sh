#!/usr/bin/env bash
# e2e_utf8.sh — every streamed chunk and every body is valid UTF-8, with
# replies whose tokens end inside a character (CJK, emoji; byte-level BPE
# splits them). Checks, chat and completions:
#   - streamed: each data: line decodes strictly (UTF-8, then JSON), and the
#     joined deltas equal the non-streamed text;
#   - non-streamed bodies cut by max_tokens at every length 1..N decode;
#   - logprobs: each token string is valid, and the "bytes" of all tokens
#     join to the reply's bytes;
#   - a stop string that is a CJK character in the reply cuts it there;
#   - /v1/messages and /v1/responses streams decode too.
# Usage: tests/e2e_utf8.sh <model.gguf>   (E2E_PORT, default 8099; E2E_BIN, ./davros)
set -u
MODEL="${1:?usage: e2e_utf8.sh <model.gguf>}"
BIN="${E2E_BIN:-./davros}"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8099}"
PY=python3
[ -x /scratch/davros/venv/bin/python ] && PY=/scratch/davros/venv/bin/python
LOG=$(mktemp)
timeout 1200 "$BIN" --model "$MODEL" --port "$PORT" --server --web-ui off --threads 8 \
    --no-update-check > "$LOG" 2>&1 &
SERVER_PID=$!
trap 'kill -TERM $SERVER_PID 2>/dev/null; wait $SERVER_PID 2>/dev/null; rm -f "$LOG"' EXIT
ready=0
for _ in $(seq 1 240); do
    if curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null; then ready=1; break; fi
    sleep 0.5
done
if [ "$ready" != "1" ]; then
    echo "  [FAIL] server never became ready on port $PORT"
    tail -20 "$LOG"
    exit 1
fi
E2E_BASE="http://127.0.0.1:$PORT/v1" timeout 900 "$PY" - <<'PY'
import json, os, sys, urllib.request

BASE = os.environ["E2E_BASE"]
n_pass = n_fail = 0


def check(ok, label, detail=""):
    global n_pass, n_fail
    if ok:
        n_pass += 1
        print("  [PASS] " + label)
    else:
        n_fail += 1
        print("  [FAIL] " + label + (": " + detail[:600] if detail else ""))


def raw_post(path, body):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json",
                                          "anthropic-version": "2023-06-01"})
    return urllib.request.urlopen(req, timeout=600).read()


def strict(b):
    """Decodes bytes as UTF-8 then JSON; raises on either."""
    return json.loads(b.decode("utf-8", errors="strict"))


def events(b):
    """The data: payloads of an SSE body, each strictly decoded; a bad
    line raises."""
    out = []
    for line in b.split(b"\n"):
        if line.startswith(b"data: ") and line[6:] != b"[DONE]":
            out.append(strict(line[6:]))
    return out


PROMPTS = [
    "Translate to Chinese: I like to eat apples and bananas. Reply in Chinese only.",
    "Repeat 10 times: \U0001F600\U0001F389\U0001F680 na\u00efve caf\u00e9",
    "\u5199\u4e00\u53e5\u5173\u4e8e\u6708\u4eae\u7684\u8bd7\u3002",
]


def chat_body(p, **kw):
    b = {"model": "m", "messages": [{"role": "user", "content": p}], "max_tokens": 40,
         "temperature": 0, "seed": 1}
    b.update(kw)
    return b


non_ascii = 0
for i, p in enumerate(PROMPTS):
    try:
        whole = strict(raw_post("/chat/completions", chat_body(p)))["choices"][0]["message"]["content"]
        ev = events(raw_post("/chat/completions", chat_body(p, stream=True)))
        streamed = "".join(c["choices"][0]["delta"].get("content") or "" for c in ev if c.get("choices"))
        non_ascii += any(ord(ch) > 127 for ch in whole)
        check(streamed == whole,
              "chat prompt %d: every chunk is valid UTF-8, joined = whole reply" % i,
              repr((streamed, whole)))
    except Exception as e:
        check(False, "chat prompt %d: decodes" % i, repr(e))
    try:
        cb = {"model": "m", "prompt": p, "max_tokens": 40, "temperature": 0, "seed": 1}
        whole = strict(raw_post("/completions", cb))["choices"][0]["text"]
        ev = events(raw_post("/completions", dict(cb, stream=True)))
        streamed = "".join(c["choices"][0].get("text") or "" for c in ev if c.get("choices"))
        check(streamed == whole, "completions prompt %d: valid chunks, joined = whole text" % i,
              repr((streamed, whole)))
    except Exception as e:
        check(False, "completions prompt %d: decodes" % i, repr(e))

check(non_ascii > 0, "at least one chat reply has non-ASCII text (the checks above saw some)")

# max_tokens cuts at every length: every body decodes, and no U+FFFD
# appears except at the very end (a cut character).
bad = []
for p in PROMPTS[:2]:
    for n in range(1, 25):
        try:
            t = strict(raw_post("/chat/completions", chat_body(p, max_tokens=n)))["choices"][0]["message"]["content"]
            if "\ufffd" in t.rstrip("\ufffd"):
                bad.append((n, t))
        except Exception as e:
            bad.append((n, repr(e)))
check(not bad, "max_tokens 1..24: every non-streamed body is valid UTF-8", repr(bad))

# logprobs: token strings decode (the body parsed), and the bytes join to
# the reply's bytes.
try:
    d = strict(raw_post("/chat/completions", chat_body(PROMPTS[0], logprobs=True, top_logprobs=2)))
    c = d["choices"][0]
    joined = b"".join(bytes(t["bytes"]) for t in c["logprobs"]["content"])
    check(joined.decode("utf-8", errors="replace") == c["message"]["content"],
          "logprobs: tokens are valid strings, their bytes join to the reply", repr((joined, c["message"]["content"])))
    ev = events(raw_post("/chat/completions", chat_body(PROMPTS[0], logprobs=True, stream=True)))
    toks = [t for x in ev if x.get("choices") and x["choices"][0].get("logprobs")
            for t in x["choices"][0]["logprobs"]["content"]]
    check(len(toks) == len(c["logprobs"]["content"]),
          "logprobs streamed: one record per token, every chunk valid", "%d vs %d" % (len(toks), len(c["logprobs"]["content"])))
except Exception as e:
    check(False, "logprobs: decodes", repr(e))

# A stop string that is a CJK character in the reply.
try:
    whole = strict(raw_post("/chat/completions", chat_body(PROMPTS[0])))["choices"][0]["message"]["content"]
    cjk = [k for k, ch in enumerate(whole) if ord(ch) >= 0x4E00 and k > 0]
    if cjk:
        k = cjk[len(cjk) // 2]
        for stream in (False, True):
            b = raw_post("/chat/completions", chat_body(PROMPTS[0], stop=[whole[k]], stream=stream))
            if stream:
                got = "".join(x["choices"][0]["delta"].get("content") or "" for x in events(b) if x.get("choices"))
            else:
                got = strict(b)["choices"][0]["message"]["content"]
            check(got == whole[:whole.index(whole[k])], "stop on a CJK character (stream=%s)" % stream,
                  repr((got, whole, whole[k])))
    else:
        check(False, "stop on a CJK character: the reply has none", repr(whole))
except Exception as e:
    check(False, "stop on a CJK character: decodes", repr(e))

# The dialect streams.
try:
    mb = {"model": "m", "max_tokens": 40, "temperature": 0, "stream": True,
          "messages": [{"role": "user", "content": PROMPTS[1]}]}
    ev = events(raw_post("/messages", mb))
    check(any(e.get("type") == "content_block_delta" for e in ev), "/v1/messages stream: every event valid UTF-8")
    ev = events(raw_post("/responses", {"model": "m", "input": PROMPTS[0], "max_output_tokens": 40,
                                        "temperature": 0, "stream": True}))
    check(any("delta" in e.get("type", "") for e in ev), "/v1/responses stream: every event valid UTF-8")
except Exception as e:
    check(False, "dialect streams decode", repr(e))

print("=== %d passed, %d failed ===" % (n_pass, n_fail))
sys.exit(1 if n_fail else 0)
PY
