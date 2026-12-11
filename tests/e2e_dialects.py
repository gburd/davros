#!/usr/bin/env python3
"""e2e_dialects.py: /v1/responses (openai client) and /v1/messages (Anthropic format).

Run by tests/e2e_dialects.sh against a running davros server (base URL in
E2E_BASE, e.g. http://127.0.0.1:8099/v1). Checks:

  responses  responses.create whole and streamed (the event types the
             openai client knows, in the documented order, sequence_number
             0, 1, 2, ...), previous_response_id continuing the stored
             conversation, an unknown previous_response_id refused with 404,
             a function tool called as a function_call output item.
  messages   POST /v1/messages whole (content blocks, stop_reason, usage) and
             streamed (message_start, content_block_start/delta/stop,
             message_delta, message_stop, in that order), a system prompt,
             tool_use with a tool_result follow-up, and a missing max_tokens
             refused with 400.

Prints one "[PASS]"/"[FAIL]" line per check and exits 1 on any failure.
"""
import json
import os
import sys
import urllib.error
import urllib.request

import openai

BASE = os.environ.get("E2E_BASE", "http://127.0.0.1:8099/v1")
SEED = int(os.environ.get("E2E_SEED", "42"))
client = openai.OpenAI(base_url=BASE, api_key="none", timeout=600, max_retries=0)
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}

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


WEATHER_FLAT = {
    "type": "function", "name": "get_current_weather", "description": "Get the current weather in a city",
    "parameters": {"type": "object", "properties": {"location": {"type": "string"}}, "required": ["location"]},
}


def responses_checks():
    r = client.responses.create(model="m", input="What is the capital of France? One word.",
                                max_output_tokens=60, temperature=0, extra_body={"seed": SEED, **NO_THINK})
    check(r.object == "response" and r.status == "completed" and "Paris" in r.output_text,
          "whole: a completed response whose output_text names Paris", repr(r.output_text))
    check(r.usage is not None and r.usage.input_tokens > 0 and r.usage.output_tokens > 0,
          "whole: usage input/output tokens", repr(r.usage))

    events = list(client.responses.create(model="m", input="Say hello in one word.", max_output_tokens=30,
                                          temperature=0, stream=True, extra_body={"seed": SEED, **NO_THINK}))
    types = [e.type for e in events]
    seq_ok = [e.sequence_number for e in events] == list(range(len(events)))
    order_ok = (types[:2] == ["response.created", "response.in_progress"] and types[-1] == "response.completed"
                and "response.output_text.delta" in types and "response.output_item.added" in types)
    check(order_ok and seq_ok, "streamed: created, in_progress, deltas, completed; sequence numbers in order",
          repr(types))
    text = "".join(e.delta for e in events if e.type == "response.output_text.delta")
    final = events[-1].response.output_text if events and events[-1].type == "response.completed" else None
    check(text and text == final, "streamed: the deltas add up to the final output_text", repr((text, final)))

    r1 = client.responses.create(model="m", input="My name is Ada. Remember it.", max_output_tokens=40,
                                 temperature=0, extra_body={"seed": SEED, **NO_THINK})
    r2 = client.responses.create(model="m", input="What is my name? One word.", previous_response_id=r1.id,
                                 max_output_tokens=30, temperature=0, extra_body={"seed": SEED, **NO_THINK})
    check("Ada" in r2.output_text and r2.previous_response_id == r1.id,
          "previous_response_id: the stored conversation continues", repr(r2.output_text))
    try:
        client.responses.create(model="m", input="x", previous_response_id="resp-nope", max_output_tokens=4)
        check(False, "an unknown previous_response_id is refused", "got 200")
    except openai.NotFoundError as e:
        check("previous_response_id" in str(e), "an unknown previous_response_id: 404 naming it", str(e))

    r = client.responses.create(model="m", input="What is the weather like in Paris today? Use the tool.",
                                tools=[WEATHER_FLAT], tool_choice="required", max_output_tokens=200,
                                temperature=0, extra_body={"seed": SEED})
    calls = [o for o in r.output if o.type == "function_call"]
    ok = bool(calls) and calls[0].name == "get_current_weather"
    try:
        ok = ok and "location" in json.loads(calls[0].arguments)
    except (ValueError, IndexError):
        ok = False
    check(ok, "tools: a function_call output item with JSON arguments", repr(r.output))
    if ok:
        r3 = client.responses.create(
            model="m", previous_response_id=r.id, tools=[WEATHER_FLAT], tool_choice="none",
            input=[{"type": "function_call_output", "call_id": calls[0].call_id,
                    "output": json.dumps({"temperature": 21, "sky": "sunny"})}],
            max_output_tokens=80, temperature=0, extra_body={"seed": SEED, **NO_THINK})
        check("21" in r3.output_text, "tools: the function_call_output follow-up answers with the result",
              repr(r3.output_text))


def post(path, body, stream=False):
    req = urllib.request.Request(BASE + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "anthropic-version": "2023-06-01"})
    try:
        r = urllib.request.urlopen(req, timeout=600)
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")
    if not stream:
        return r.status, json.loads(r.read())
    events = []
    name = None
    for raw in r.read().decode().split("\n"):
        if raw.startswith("event: "):
            name = raw[7:]
        elif raw.startswith("data: "):
            events.append((name, json.loads(raw[6:])))
    return r.status, events


def messages_checks():
    body = {"model": "m", "max_tokens": 60, "temperature": 0, "seed": SEED, **NO_THINK,
            "system": "You are a geography tutor.",
            "messages": [{"role": "user", "content": "What is the capital of France?"}]}
    st, m = post("/messages", body)
    text = "".join(b.get("text", "") for b in m.get("content", []) if b.get("type") == "text")
    check(st == 200 and m.get("type") == "message" and m.get("role") == "assistant" and "Paris" in text
          and m.get("stop_reason") in ("end_turn", "max_tokens") and m.get("usage", {}).get("output_tokens", 0) > 0,
          "whole: a message with a text block naming Paris, stop_reason and usage", repr(m))

    st, ev = post("/messages", dict(body, stream=True), stream=True)
    names = [n for n, _ in ev]
    want_order = names[:1] == ["message_start"] and names[-2:] == ["message_delta", "message_stop"]
    blocks_ok = "content_block_start" in names and "content_block_delta" in names and "content_block_stop" in names
    names_ok = all(n == d.get("type") for n, d in ev)
    check(st == 200 and want_order and blocks_ok and names_ok,
          "streamed: message_start, content blocks, message_delta, message_stop", repr(names))
    stext = "".join(d["delta"].get("text", "") for n, d in ev if n == "content_block_delta")
    check(stext == text, "streamed: the text deltas equal the whole reply", repr((stext, text)))

    tools = [{"name": "get_current_weather", "description": "Get the current weather in a city",
              "input_schema": {"type": "object", "properties": {"location": {"type": "string"}},
                               "required": ["location"]}}]
    ask = [{"role": "user", "content": "What is the weather like in Paris today? Use the tool."}]
    st, m = post("/messages", {"model": "m", "max_tokens": 200, "temperature": 0, "seed": SEED, "tools": tools,
                               "tool_choice": {"type": "any"}, "messages": ask})
    uses = [b for b in m.get("content", []) if b.get("type") == "tool_use"]
    check(st == 200 and uses and uses[0].get("name") == "get_current_weather" and isinstance(uses[0].get("input"), dict)
          and m.get("stop_reason") == "tool_use", "tool_use: a block with an input object, stop_reason tool_use", repr(m))
    if uses:
        follow = ask + [{"role": "assistant", "content": m["content"]},
                        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": uses[0]["id"],
                                                      "content": json.dumps({"temperature": 21, "sky": "sunny"})}]}]
        st, m2 = post("/messages", {"model": "m", "max_tokens": 80, "temperature": 0, "seed": SEED, **NO_THINK,
                                    "tools": tools, "tool_choice": {"type": "none"}, "messages": follow})
        t2 = "".join(b.get("text", "") for b in m2.get("content", []) if b.get("type") == "text")
        check(st == 200 and "21" in t2, "tool_result follow-up: the answer names the result", repr(m2))

    st, e = post("/messages", {"model": "m", "messages": ask})
    check(st == 400 and "max_tokens" in json.dumps(e), "no max_tokens: 400 naming it", repr((st, e)))

    # The chat route's davros extensions reach the chat parser here too, so
    # a bad one is a 400 naming it (they were dropped before: a 200 that
    # silently ignored them).
    one = [{"role": "user", "content": "Say OK."}]
    st, e = post("/messages", {"model": "m", "max_tokens": 4, "min_tokens": -1, "messages": one})
    check(st == 400 and "min_tokens" in json.dumps(e), "min_tokens -1: 400 naming it", repr((st, e)))
    st, e = post("/messages", {"model": "m", "max_tokens": 4, "speculative": "yes", "messages": one})
    check(st == 400 and "speculative" in json.dumps(e), "speculative not a boolean: 400 naming it", repr((st, e)))

    # count_tokens (row 3-109): the prompt tokens /v1/messages reports for
    # the same body, tools and system included.
    for label, b in (("text", body), ("tools", {"model": "m", "max_tokens": 8, "tools": tools,
                                               "system": "Be brief.", "messages": ask})):
        st, m = post("/messages", b)
        cb = {k: v for k, v in b.items() if k != "max_tokens"}
        cst, cnt = post("/messages/count_tokens", cb)
        want = m.get("usage", {}).get("input_tokens")
        check(st == 200 and cst == 200 and isinstance(want, int) and cnt.get("input_tokens") == want,
              f"count_tokens ({label}): input_tokens equals the message's usage", repr((cst, cnt, want)))
    st, e = post("/messages/count_tokens", {"model": "m"})
    check(st == 400 and "messages" in json.dumps(e), "count_tokens without messages: 400 naming it",
          repr((st, e)))


def main():
    what = sys.argv[1:] or ["responses", "messages"]
    if "responses" in what:
        print("=== /v1/responses ===")
        responses_checks()
    if "messages" in what:
        print("=== /v1/messages ===")
        messages_checks()
    print(f"\n=== {n_pass} passed, {n_fail} failed ===")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
