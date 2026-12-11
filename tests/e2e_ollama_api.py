#!/usr/bin/env python3
"""e2e_ollama_api.py: Ollama's native API through curl-like raw requests and the `ollama` client.

Run by tests/e2e_ollama_api.sh against running davros servers: E2E_BASE (a
small model, SmolLM2) and, when set, E2E_TOOLS_BASE (a tool-calling thinking
model, Qwen3-0.6B). Checks:

  wire      /api/chat and /api/generate stream NDJSON (application/x-ndjson,
            one JSON object a line, done last with done_reason and the
            counts and durations); stream false gives one JSON object; the
            same request's text through /api/chat and /v1/chat/completions
            at temperature 0 is identical; options.num_predict limits the
            reply (done_reason length); format "json" and a JSON schema give
            JSON; refused fields (images, suffix) get 400 with {"error"};
            an empty prompt loads (done_reason load); raw runs the prompt
            without the template; an unknown route 404s.
  client    ollama.Client chat, generate, list, show, ps and embed parse
            the replies (streamed and not).
  tools     (E2E_TOOLS_BASE) a get_weather tool: the client's chat returns
            message.tool_calls with arguments as a dict, a tool result
            follow-up, think false (no thinking) and true (message.thinking).
  embed     (E2E_EMBED_BASE, a server with --models-dir) the client's embed
            gives the vectors /v1/embeddings gives; /api/tags lists the
            directory's files; a chat naming one not loaded loads it (and
            /api/ps then lists it); an unknown name is a 404.

Without the ollama package (no pydantic-core wheel on illumos) the client,
tools and embed checks are skipped, and the summary line says so.

Prints one "[PASS]"/"[FAIL]" line per check and exits 1 on any failure.
"""

import json
import os
import sys
import urllib.error
import urllib.request

try:
    import ollama
except ImportError:  # a host without a wheel for pydantic-core (illumos): the wire checks only
    ollama = None

BASE = os.environ.get("E2E_BASE", "http://127.0.0.1:8099")
TOOLS_BASE = os.environ.get("E2E_TOOLS_BASE", "")
EMBED_BASE = os.environ.get("E2E_EMBED_BASE", "")
SEED = 42
PROMPT = "What is the capital of France? Answer in one sentence."

n_pass = 0
n_fail = 0


def check(ok, label, detail=""):
    global n_pass, n_fail
    if ok:
        n_pass += 1
        print(f"  [PASS] {label}")
    else:
        n_fail += 1
        print(f"  [FAIL] {label} {detail}")


def post(base, path, body):
    """POST body as JSON; returns (status, content type, the body's text)."""
    req = urllib.request.Request(
        base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
    )
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            return r.status, r.headers.get("Content-Type", ""), r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.headers.get("Content-Type", ""), e.read().decode()


def get(base, path):
    try:
        with urllib.request.urlopen(base + path, timeout=60) as r:
            return r.status, r.read().decode()
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode()


def obj(text):
    """The body as one JSON object, or {} when it is not one (an NDJSON stream, say)."""
    try:
        v = json.loads(text)
    except ValueError:
        return {}
    return v if isinstance(v, dict) else {}


def ollama_error(text, word):
    """1 when text is Ollama's error body, {"error": "<message naming word>"}."""
    e = obj(text).get("error")
    return isinstance(e, str) and word in e


def ndjson(text):
    """The lines of an NDJSON body as objects, or None when one is not JSON."""
    out = []
    for line in text.split("\n"):
        if not line:
            continue
        try:
            out.append(json.loads(line))
        except ValueError:
            return None
    return out


def wire_checks():
    st, ct, body = post(
        BASE,
        "/api/chat",
        {
            "model": "m",
            "messages": [{"role": "user", "content": PROMPT}],
            "options": {"temperature": 0, "seed": SEED, "num_predict": 24},
        },
    )
    lines = ndjson(body)
    check(
        st == 200 and ct.startswith("application/x-ndjson") and lines and len(lines) > 1,
        "chat streams NDJSON by default",
        repr((st, ct, body[:200])),
    )
    if not lines:
        return
    last = lines[-1]
    check(
        all(not x["done"] for x in lines[:-1]) and last["done"] is True,
        "done false on every line but the last",
    )
    keys = [
        "done_reason",
        "total_duration",
        "load_duration",
        "prompt_eval_count",
        "prompt_eval_duration",
        "eval_count",
        "eval_duration",
        "created_at",
        "model",
    ]
    check(
        all(k in last for k in keys) and last["eval_count"] > 0 and last["total_duration"] > 0,
        "the last line has done_reason, counts and durations",
        repr(last),
    )
    text = "".join(x["message"]["content"] for x in lines)
    check("Paris" in text, "the streamed text answers", repr(text))

    # The same request through the OpenAI route at temperature 0: identical text.
    st, _, oai = post(
        BASE,
        "/v1/chat/completions",
        {
            "model": "m",
            "messages": [{"role": "user", "content": PROMPT}],
            "temperature": 0,
            "seed": SEED,
            "max_tokens": 24,
        },
    )
    otext = json.loads(oai)["choices"][0]["message"]["content"] if st == 200 else None
    check(
        otext == text,
        "/api/chat and /v1/chat/completions give the same text at temperature 0",
        repr((text, otext)),
    )

    st, ct, body = post(
        BASE,
        "/api/chat",
        {
            "model": "m",
            "messages": [{"role": "user", "content": PROMPT}],
            "stream": False,
            "options": {"temperature": 0, "seed": SEED, "num_predict": 24},
        },
    )
    one = json.loads(body) if st == 200 else {}
    check(
        ct.startswith("application/json")
        and one.get("done") is True
        and one.get("message", {}).get("content") == text,
        "stream false: one object, the same text",
        repr(one),
    )

    st, ct, body = post(
        BASE,
        "/api/generate",
        {
            "model": "m",
            "prompt": PROMPT,
            "options": {"temperature": 0, "seed": SEED, "num_predict": 3},
        },
    )
    lines = ndjson(body) or [{}]
    gtext = "".join(x.get("response", "") for x in lines)
    check(
        st == 200
        and lines[-1].get("done") is True
        and lines[-1].get("done_reason") == "length"
        and lines[-1].get("eval_count") == 3,
        "generate: num_predict 3 ends with done_reason length",
        repr(lines[-1]),
    )
    check(
        text.startswith(gtext) and gtext,
        "generate's prompt is the user's message (the chat text starts so)",
        repr((gtext, text)),
    )

    st, _, body = post(
        BASE,
        "/api/generate",
        {
            "model": "m",
            "prompt": "The capital of France is",
            "raw": True,
            "stream": False,
            "options": {"temperature": 0, "num_predict": 4},
        },
    )
    raw = obj(body)
    check(
        st == 200
        and raw.get("done") is True
        and raw.get("response")
        and raw.get("eval_count", 0) >= 1,
        "generate raw: the prompt as is, no template",
        body[:200],
    )

    st, _, body = post(
        BASE,
        "/api/chat",
        {
            "model": "m",
            "stream": False,
            "format": "json",
            "options": {"temperature": 0, "num_predict": 64},
            "messages": [
                {"role": "user", "content": "Give the capital of France as JSON with a key city."}
            ],
        },
    )
    content = json.loads(body).get("message", {}).get("content", "") if st == 200 else ""
    try:
        json.loads(content)
        ok = True
    except ValueError:
        ok = False
    check(ok, "format json: the content is JSON", repr(content[:200]))
    schema = {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}
    st, _, body = post(
        BASE,
        "/api/chat",
        {
            "model": "m",
            "stream": False,
            "format": schema,
            "options": {"temperature": 0, "num_predict": 64},
            "messages": [{"role": "user", "content": "Which city is the capital of France?"}],
        },
    )
    try:
        reply = json.loads(json.loads(body)["message"]["content"])
        ok = isinstance(reply.get("city"), str)
    except (ValueError, KeyError, AttributeError):
        ok = False
    check(ok, "format schema: the content follows it", body[:200])

    st, _, body = post(BASE, "/api/generate", {"model": "m", "prompt": "hi", "images": ["aGk="]})
    check(st == 400 and ollama_error(body, "images"), "images refused with 400 {error}", body)
    st, _, body = post(BASE, "/api/generate", {"model": "m", "prompt": "hi", "suffix": "x"})
    check(st == 400 and ollama_error(body, "suffix"), "suffix refused with 400 {error}", body)
    st, _, body = post(BASE, "/api/generate", {"model": "m", "prompt": "", "keep_alive": "5m"})
    check(
        st == 200 and obj(body).get("done_reason") == "load",
        "an empty prompt loads: one object",
        body[:200],
    )
    st, body = get(BASE, "/api/pull")
    check(st == 404 and ollama_error(body, "/api/chat"), "an unknown route: 404 {error}", body)


def client_checks():
    c = ollama.Client(host=BASE, timeout=600)
    opts = {"temperature": 0, "seed": SEED, "num_predict": 24}
    r = c.chat(model="m", messages=[{"role": "user", "content": PROMPT}], options=opts)
    check(
        r.done and "Paris" in r.message.content and r.eval_count > 0, "client chat", repr(r)[:200]
    )
    parts = list(
        c.chat(model="m", messages=[{"role": "user", "content": PROMPT}], options=opts, stream=True)
    )
    check(
        parts and parts[-1].done and "".join(p.message.content for p in parts) == r.message.content,
        "client chat streamed: the same text",
        repr(parts[-1])[:200],
    )
    g = c.generate(model="m", prompt=PROMPT, options=opts)
    check(g.done and g.response == r.message.content, "client generate", repr(g)[:200])
    lst = c.list()
    check(
        len(lst.models) >= 1 and lst.models[0].model and lst.models[0].details.format == "gguf",
        "client list (/api/tags)",
        repr(lst)[:200],
    )
    s = c.show(lst.models[0].model)
    check(
        s.modelinfo
        and "general.architecture" in s.modelinfo
        and "completion" in (s.capabilities or []),
        "client show",
        repr(s)[:200],
    )
    ps = c.ps()
    check(len(ps.models) >= 1, "client ps", repr(ps)[:200])
    st, body = get(BASE, "/api/version")
    check(st == 200 and json.loads(body).get("version"), "/api/version", body)
    try:
        e = c.embed(model="m", input=["a", "b"])
        check(len(e.embeddings) == 2 and len(e.embeddings[0]) > 0, "client embed", repr(e)[:200])
    except ollama.ResponseError as err:
        # A model without an embedding output answers 501, as /v1/embeddings does.
        check(
            err.status_code == 501 and err.error,
            "client embed: a model without embeddings, 501",
            repr(err),
        )


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_weather",
        "description": "Get the current weather in a city",
        "parameters": {
            "type": "object",
            "properties": {"city": {"type": "string"}},
            "required": ["city"],
        },
    },
}


def tools_checks():
    c = ollama.Client(host=TOOLS_BASE, timeout=900)
    msgs = [{"role": "user", "content": "What is the weather in Tokyo? Use the tool."}]
    opts = {"temperature": 0, "seed": SEED, "num_predict": 512}
    r = c.chat(model="m", messages=msgs, tools=[WEATHER], options=opts, think=False)
    calls = r.message.tool_calls or []
    ok = (
        len(calls) == 1
        and calls[0].function.name == "get_weather"
        and isinstance(calls[0].function.arguments, dict)
        and "city" in calls[0].function.arguments
    )
    check(ok, "client chat with tools: message.tool_calls, arguments a dict", repr(r.message)[:300])
    parts = list(
        c.chat(model="m", messages=msgs, tools=[WEATHER], options=opts, think=False, stream=True)
    )
    scalls = [tc for p in parts for tc in (p.message.tool_calls or [])]
    check(
        len(scalls) == 1 and scalls[0].function.name == "get_weather",
        "streamed: the call on one line",
        repr([p.message for p in parts])[:300],
    )
    if ok:
        msgs2 = msgs + [
            r.message,
            {"role": "tool", "content": "18 degrees and sunny", "tool_name": "get_weather"},
        ]
        r2 = c.chat(model="m", messages=msgs2, tools=[WEATHER], options=opts, think=False)
        check(
            r2.done and r2.message.content and "18" in r2.message.content,
            "a tool result follow-up answers",
            repr(r2.message)[:300],
        )
    t = c.chat(
        model="m",
        messages=[{"role": "user", "content": "What is 2 + 3?"}],
        options=opts,
        think=True,
    )
    check(
        t.message.thinking and "5" in t.message.content,
        "think true: message.thinking apart from the answer",
        repr(t.message)[:300],
    )
    f = c.chat(
        model="m",
        messages=[{"role": "user", "content": "What is 2 + 3?"}],
        options=opts,
        think=False,
    )
    check(
        not f.message.thinking and "<think>" not in f.message.content and "5" in f.message.content,
        "think false: no thinking",
        repr(f.message)[:300],
    )


def embed_checks():
    c = ollama.Client(host=EMBED_BASE, timeout=600)
    texts = ["The sky is blue.", "Grass is green."]
    e = c.embed(model="m", input=texts)
    st, _, body = post(EMBED_BASE, "/v1/embeddings", {"model": "m", "input": texts})
    oai = [d["embedding"] for d in json.loads(body)["data"]] if st == 200 else []
    same = (
        len(e.embeddings) == 2
        and len(oai) == 2
        and all(
            len(a) == len(b) and max(abs(x - y) for x, y in zip(a, b)) < 1e-6
            for a, b in zip(e.embeddings, oai)
        )
    )
    check(
        same and e.prompt_eval_count > 0,
        "client embed: the vectors /v1/embeddings gives",
        repr(e)[:200],
    )
    st, _, body = post(EMBED_BASE, "/api/embed", {"model": "m", "input": [{"image": "aGk="}]})
    check(st == 400 and ollama_error(body, "image"), "embed: an image input refused", body)
    names = [m.model for m in c.list().models]
    files = [n for n in names if n != names[0]]
    check(len(files) >= 1, "/api/tags lists the --models-dir files", repr(names))
    target = next((n for n in files if "smollm" in n.lower() or "instruct" in n.lower()), None)
    if target:
        r = c.generate(model=target, prompt=PROMPT, options={"temperature": 0, "num_predict": 8})
        loaded = [m.model for m in c.ps().models]
        check(
            r.done and r.response and target in loaded,
            "a --models-dir name loads; /api/ps lists it",
            repr((r.response, loaded)),
        )
    try:
        c.chat(model="no-such-model", messages=[{"role": "user", "content": "hi"}])
        check(False, "an unknown model: 404")
    except ollama.ResponseError as err:
        check(
            err.status_code == 404 and "no-such-model" in err.error,
            "an unknown model: 404",
            repr(err),
        )


def main():
    print("=== Ollama wire (raw requests) ===")
    wire_checks()
    skipped = ""
    if ollama is None:
        skipped = " (the ollama client checks skipped: no ollama package)"
        print(
            "  [SKIP] ollama client, tools and embed checks: no ollama package for "
            f"{sys.executable}"
        )
    else:
        print("=== ollama client ===")
        client_checks()
        if TOOLS_BASE:
            print("=== tools and think (ollama client) ===")
            tools_checks()
        if EMBED_BASE:
            print("=== embed and --models-dir (ollama client) ===")
            embed_checks()
    print(f"\n=== {n_pass} passed, {n_fail} failed{skipped} ===")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
