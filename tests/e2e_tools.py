#!/usr/bin/env python3
"""e2e_tools.py: structured output and tool calls through the openai client.

Run by tests/e2e_tools.sh against a running davros server (base URL in
E2E_BASE). Checks, for the model the server runs:

  schema   response_format json_schema on /v1/chat/completions, whole and
           streamed: the content parses and validates against the schema
           (jsonschema). A schema keyword davros does not support gets 400
           naming the keyword.
  tools    a weather tool: tool_choice auto, required, a named function and
           none; the call validates against the tool's schema, whole and
           streamed (delta.tool_calls); the follow-up turn with the tool's
           result renders and answers in text.
  reasoning  for a model that thinks in <think> (Qwen3) or in
           <|channel>thought...<channel|> (Gemma 4, asked with enable_thinking
           true): reasoning_content whole and streamed
           (delta.reasoning_content) with no tags in either text,
           reasoning_format none, chat_template_kwargs enable_thinking false,
           and a reasoning budget (<think> models only).
  harmony  GPT-OSS's channels: analysis to reasoning_content and the final
           message to content, whole and streamed; a tool call (auto,
           required, named, streamed) with its analysis as reasoning; the
           follow-up turn with the call's reasoning sent back; and
           reasoning_format none keeping the analysis channel in content.
  cohere   Command-R's tool_use template (Action: and a ```json list): auto,
           the follow-up turn, required, named and streamed calls. aya-23 and
           Command-R GGUFs carry it as tokenizer.chat_template.tool_use, which
           the server uses for requests with tools (no --chat-template-file).

Prints one "[PASS]"/"[FAIL]" line per check and exits 1 on any failure.
"""
import json
import os
import sys
import urllib.request

import jsonschema
import openai

BASE = os.environ.get("E2E_BASE", "http://127.0.0.1:8099/v1")
SEED = int(os.environ.get("E2E_SEED", "42"))
client = openai.OpenAI(base_url=BASE, api_key="none", timeout=600, max_retries=0)

n_pass = 0
n_fail = 0
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}
THINK = {"chat_template_kwargs": {"enable_thinking": True}}
TAGS = ("<think>", "</think>", "<|channel>", "<channel|>", "<|content_thinking|>", "<|end_message|>")


def inkling_no_think():
    """Inkling 2's template reads an effort, not enable_thinking ("none" still thinks
    briefly). When the server's template (/v1/config) is Inkling's (it names
    <|content_invoke_tool_json|>), NO_THINK carries effort "none" too; other
    templates (GPT-OSS's, DeepSeek V4's) read reasoning_effort differently, so it is
    not sent to them."""
    try:
        with urllib.request.urlopen(BASE + "/config", timeout=10) as r:
            tmpl = (json.load(r).get("chat_template") or {}).get("text", "")
    except Exception:  # noqa: BLE001
        return
    if isinstance(tmpl, str) and "<|content_invoke_tool_json|>" in tmpl:
        NO_THINK["chat_template_kwargs"]["reasoning_effort"] = "none"


def check(ok, label, detail=""):
    global n_pass, n_fail
    if ok:
        n_pass += 1
        print(f"  [PASS] {label}")
    else:
        n_fail += 1
        print(f"  [FAIL] {label} {detail}")


# tags takes up to 4: with "maxItems": 3 Gemma 4 26B-A4B (on the CPU and every device) wants
# a fourth tag after the third, and the schema's last property and additionalProperties false
# leave it nothing but the tail: 'ist' (-17.05) just above '"]' (-17.34), so greedy repeated
# "minimalististist..." to max_tokens. The grammar was right (llama.cpp closes the array
# there, 0.3 nats apart 17 nats down); a cap of 3 tested only that tail. Without a cap
# Qwen3-0.6B lists tags until max_tokens, so the cap stays.
PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 40},
        "age": {"type": "integer"},
        "city": {"type": "string", "enum": ["Paris", "London", "Tokyo"]},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 4},
    },
    "required": ["name", "age", "city"],
    "additionalProperties": False,
}


def schema_checks():
    rf = {"type": "json_schema", "json_schema": {"name": "person", "schema": PERSON, "strict": True}}
    msgs = [{"role": "user", "content": "Describe a fictional person who lives in a big city, as JSON."}]
    # A template that opens <think> in the prompt (Qwen3.5, Qwen4) thinks
    # first and the schema holds from </think> on: a budget bounds the
    # thinking so the answer fits.
    think = {"reasoning_budget_tokens": 64}
    r = client.chat.completions.create(model="m", messages=msgs, max_tokens=200, temperature=0,
                                       seed=SEED, response_format=rf, extra_body=think)
    text = r.choices[0].message.content
    try:
        jsonschema.validate(json.loads(text), PERSON)
        check(True, "json_schema (whole): content validates against the schema")
    except Exception as e:  # noqa: BLE001 (any failure is the finding)
        check(False, "json_schema (whole): content validates against the schema", f"{e!r}: {text!r}")
    check(r.choices[0].finish_reason == "stop", "json_schema (whole): finish_reason stop",
          r.choices[0].finish_reason)

    parts = []
    for chunk in client.chat.completions.create(model="m", messages=msgs, max_tokens=200, temperature=0.8,
                                                seed=SEED, response_format=rf, stream=True,
                                                extra_body=think):
        if chunk.choices and chunk.choices[0].delta.content:
            parts.append(chunk.choices[0].delta.content)
    text = "".join(parts)
    try:
        jsonschema.validate(json.loads(text), PERSON)
        check(True, "json_schema (streamed, temperature 0.8): content validates")
    except Exception as e:  # noqa: BLE001
        check(False, "json_schema (streamed, temperature 0.8): content validates", f"{e!r}: {text!r}")

    # /v1/completions takes the same field (llama-server and vLLM do too).
    rc = client.completions.create(model="m", prompt="A person, as JSON:\n", max_tokens=200, temperature=0,
                                   seed=SEED, extra_body={"response_format": rf})
    text = rc.choices[0].text
    try:
        jsonschema.validate(json.loads(text), PERSON)
        check(True, "json_schema on /v1/completions: text validates")
    except Exception as e:  # noqa: BLE001
        check(False, "json_schema on /v1/completions: text validates", f"{e!r}: {text!r}")

    bad = {"type": "json_schema",
           "json_schema": {"name": "x", "schema": {"type": "string", "pattern": "^a+$"}}}
    try:
        client.chat.completions.create(model="m", messages=msgs, max_tokens=8, response_format=bad)
        check(False, "unsupported schema keyword is refused", "got 200")
    except openai.BadRequestError as e:
        check("pattern" in str(e) and e.body.get("param") == "response_format",
              "unsupported schema keyword: 400 naming 'pattern', param response_format", str(e))


WEATHER = {
    "type": "function",
    "function": {
        "name": "get_current_weather",
        "description": "Get the current weather in a given city",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {"type": "string", "description": "The city, e.g. Paris"},
                "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]},
            },
            "required": ["location"],
        },
    },
}
TIME = {
    "type": "function",
    "function": {
        "name": "get_time",
        "description": "Get the current time in a time zone",
        "parameters": {"type": "object", "properties": {"tz": {"type": "string"}}, "required": ["tz"]},
    },
}
ASK = [{"role": "user", "content": "What is the weather like in Paris today? Use the tool."}]
# Typed parameters: a format that writes values as text (Qwen XML) must
# type them by the schema, or the arguments fail validation.
ALARM = {
    "type": "function",
    "function": {
        "name": "set_alarm",
        "description": "Set an alarm",
        "parameters": {"type": "object",
                       "properties": {"hour": {"type": "integer", "description": "Hour, 0-23"},
                                      "daily": {"type": "boolean", "description": "Every day"}},
                       "required": ["hour", "daily"]},
    },
}


def valid_call(call, tool):
    """The call names the tool and its arguments validate against its schema."""
    if call.type != "function" or call.function.name != tool["function"]["name"] or not call.id:
        return False, f"{call!r}"
    try:
        jsonschema.validate(json.loads(call.function.arguments), tool["function"]["parameters"])
    except Exception as e:  # noqa: BLE001
        return False, f"{e!r}: {call.function.arguments!r}"
    return True, ""


def tool_checks():
    # auto: the model decides; with this prompt the families call the tool.
    r = client.chat.completions.create(model="m", messages=ASK, tools=[WEATHER], tool_choice="auto",
                                       max_tokens=200, temperature=0, seed=SEED)
    msg = r.choices[0].message
    calls = msg.tool_calls or []
    check(len(calls) >= 1, "auto: a tool_calls entry", repr(msg))
    if calls:
        ok, why = valid_call(calls[0], WEATHER)
        check(ok, "auto: the call validates against the tool's schema", why)
        check(r.choices[0].finish_reason == "tool_calls", "auto: finish_reason tool_calls",
              r.choices[0].finish_reason)

    # The follow-up turn: the assistant's call and the tool's result render
    # through the template, and the model answers in text.
    if calls:
        follow = ASK + [
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": calls[0].id, "type": "function",
                             "function": {"name": calls[0].function.name,
                                          "arguments": calls[0].function.arguments}}]},
            {"role": "tool", "tool_call_id": calls[0].id, "content": json.dumps({"temperature": 21, "sky": "sunny"})},
        ]
        # tool_choice none: the model must answer from the result. Thinking
        # is off for these short replies (Qwen3 would spend max_tokens in
        # reasoning_content); templates without the variable ignore it.
        r2 = client.chat.completions.create(model="m", messages=follow, tools=[WEATHER], tool_choice="none",
                                            max_tokens=80, temperature=0, seed=SEED, extra_body=NO_THINK)
        m2 = r2.choices[0].message
        check(bool(m2.content) and not m2.tool_calls and "21" in m2.content,
              "follow-up (tool_choice none): a text answer naming the temperature", repr(m2))
        # auto: Qwen3 answers in text; Llama-3.2-1B calls the tool again, as
        # llama-server --jinja does on the same 283-token prompt (2026-11-16).
        # Either way the reply must be well formed.
        # 300 tokens: Inkling 2 thinks before it answers even at effort none.
        r3 = client.chat.completions.create(model="m", messages=follow, tools=[WEATHER], max_tokens=300,
                                            temperature=0, seed=SEED, extra_body=NO_THINK)
        m3 = r3.choices[0].message
        if m3.tool_calls:
            ok, why = valid_call(m3.tool_calls[0], WEATHER)
            check(ok and r3.choices[0].finish_reason == "tool_calls",
                  "follow-up (auto): another valid call", why)
        else:
            check(bool(m3.content) and "21" in m3.content,
                  "follow-up (auto): a text answer naming the temperature", repr(m3))
        # With thinking on, Gemma 4's template opens a <|channel>thought block
        # after a tool result: the reply starts inside it, so its reasoning
        # must go to reasoning_content, not into content with a raw
        # <channel|> (review w8-api8c-2 F2). Other templates think in the
        # reply or not at all; no tag may reach either field.
        r4 = client.chat.completions.create(model="m", messages=follow, tools=[WEATHER],
                                            tool_choice="none", max_tokens=300, temperature=0,
                                            seed=SEED, extra_body=THINK)
        m4 = r4.choices[0].message
        r4_reason = getattr(m4, "reasoning_content", None) or ""
        check((m4.content or r4_reason) and not has_tag(m4.content) and not has_tag(r4_reason),
              "follow-up with thinking: no tag in content or reasoning_content", repr(m4))

    # required: a call is forced, either tool; named: that tool. Thinking is
    # off for these sampled replies: Qwen3-0.6B can spend all 200 tokens in
    # the reasoning block that comes before the forced call, as it does with
    # llama-server and vLLM, which bound it only by a reasoning budget. The
    # streamed check below keeps thinking on, at temperature 0.
    r = client.chat.completions.create(model="m", messages=ASK, tools=[WEATHER, TIME], tool_choice="required",
                                       max_tokens=200, temperature=0.7, seed=SEED,
                                       extra_body=NO_THINK)
    calls = r.choices[0].message.tool_calls or []
    check(len(calls) >= 1 and calls[0].function.name in ("get_current_weather", "get_time"),
          "required: a call is made", repr(r.choices[0].message))
    r = client.chat.completions.create(
        model="m", tools=[WEATHER, TIME], max_tokens=200, temperature=0.7, seed=SEED,
        extra_body=NO_THINK,
        messages=[{"role": "user", "content": "Hello there!"}],
        tool_choice={"type": "function", "function": {"name": "get_time"}})
    calls = r.choices[0].message.tool_calls or []
    ok, why = valid_call(calls[0], TIME) if calls else (False, repr(r.choices[0].message))
    check(len(calls) == 1 and ok, "named get_time on an unrelated prompt: exactly that call, valid", why)
    r = client.chat.completions.create(
        model="m", tools=[ALARM], tool_choice="required", max_tokens=200, temperature=0, seed=SEED,
        extra_body=NO_THINK, messages=[{"role": "user", "content": "Wake me at 7 every day."}])
    calls = r.choices[0].message.tool_calls or []
    ok, why = valid_call(calls[0], ALARM) if calls else (False, repr(r.choices[0].message))
    check(ok, "required set_alarm: integer and boolean arguments typed", why)
    # With thinking on, Qwen3.5's and Qwen4's templates open <think> in the
    # prompt: the forced call's grammar must start inside that block. A
    # reasoning budget bounds the block (Qwen3-0.6B can think past 400).
    r = client.chat.completions.create(model="m", messages=ASK, tools=[WEATHER],
                                       tool_choice="required",
                                       max_tokens=400, temperature=0, seed=SEED,
                                       extra_body={**THINK, "reasoning_budget_tokens": 64})
    calls = r.choices[0].message.tool_calls or []
    ok, why = valid_call(calls[0], WEATHER) if calls else (False, repr(r.choices[0].message))
    m = r.choices[0].message
    reason = getattr(m, "reasoning_content", None) or ""
    check(ok and not has_tag(m.content) and not has_tag(reason),
          "required with thinking: a valid call, no tag in content or reasoning_content",
          why or repr(m))

    # Streamed: the call arrives as a delta the client's models accept.
    deltas = []
    finish = None
    for chunk in client.chat.completions.create(model="m", messages=ASK, tools=[WEATHER], max_tokens=200,
                                                tool_choice="required", temperature=0, seed=SEED, stream=True):
        if chunk.choices:
            d = chunk.choices[0].delta
            if d.tool_calls:
                deltas.extend(d.tool_calls)
            finish = chunk.choices[0].finish_reason or finish
    check(len(deltas) >= 1 and deltas[0].function.name == "get_current_weather" and deltas[0].index == 0,
          "streamed: a delta.tool_calls entry with index 0", repr(deltas))
    if deltas:
        try:
            jsonschema.validate(json.loads(deltas[0].function.arguments), WEATHER["function"]["parameters"])
            check(True, "streamed: arguments validate")
        except Exception as e:  # noqa: BLE001
            check(False, "streamed: arguments validate", f"{e!r}")
    check(finish == "tool_calls", "streamed: finish_reason tool_calls", repr(finish))

    # none: no tools offered, plain text.
    r = client.chat.completions.create(model="m", messages=ASK, tools=[WEATHER], tool_choice="none",
                                       max_tokens=300, temperature=0, seed=SEED, extra_body=NO_THINK)
    check(not r.choices[0].message.tool_calls and r.choices[0].message.content,
          "tool_choice none: a text answer", repr(r.choices[0].message))

    # A named tool that is not in tools: 400.
    try:
        client.chat.completions.create(model="m", messages=ASK, tools=[WEATHER], max_tokens=8,
                                       tool_choice={"type": "function", "function": {"name": "nope"}})
        check(False, "named tool not in tools is refused", "got 200")
    except openai.BadRequestError as e:
        check("nope" in str(e), "named tool not in tools: 400 naming it", str(e))

    # tool_choice auto (rows 3-108, 3-110): a schema the call grammar cannot
    # take (an unsupported keyword) leaves auto's calls unconstrained, unless
    # the tool asks for strict, which is then refused naming the keyword.
    loose = {"type": "function", "function": dict(WEATHER["function"], parameters={
        "type": "object", "properties": {"location": {"type": "string", "pattern": "^[A-Z]"}}})}
    r = client.chat.completions.create(model="m", messages=ASK, tools=[loose], tool_choice="auto",
                                       max_tokens=8, temperature=0, seed=SEED, extra_body=NO_THINK)
    check(r.choices[0].finish_reason in ("stop", "length", "tool_calls"),
          "auto, a schema the grammar cannot take: answered unconstrained", repr(r.choices[0]))
    strict = {"type": "function", "function": dict(loose["function"], strict=True)}
    try:
        client.chat.completions.create(model="m", messages=ASK, tools=[strict], tool_choice="auto",
                                       max_tokens=8, temperature=0, seed=SEED)
        check(False, "auto, strict with a schema the grammar cannot take: refused", "got 200")
    except openai.BadRequestError as e:
        check("pattern" in str(e), "auto, strict with a schema the grammar cannot take: 400 naming it",
              str(e))
    # The Responses API's flat tool carries strict too (row 3-124).
    flat = dict(strict["function"], type="function")
    try:
        client.responses.create(model="m", input=ASK[-1]["content"], tools=[flat],
                                tool_choice="auto", max_output_tokens=8, temperature=0)
        check(False, "responses, strict with a schema the grammar cannot take: refused", "got 200")
    except openai.BadRequestError as e:
        check("pattern" in str(e),
              "responses, strict with a schema the grammar cannot take: 400 naming it", str(e))


def n_tokens(text):
    """The server's token count of text (POST /tokenize, no BOS)."""
    body = json.dumps({"prompt": text, "add_special_tokens": False}).encode()
    req = urllib.request.Request(BASE.rsplit("/v1", 1)[0] + "/tokenize", body,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.load(r)["count"]


def has_tag(text):
    return any(t in (text or "") for t in TAGS)


def reasoning_checks():
    ask = [{"role": "user", "content": "What is 2+3? Answer briefly."}]
    # A budget bounds the block: Qwen3.5-0.8B thinks past 300 tokens on this.
    think = {**THINK, "reasoning_budget_tokens": 160}
    r = client.chat.completions.create(model="m", messages=ask, max_tokens=300, temperature=0,
                                       seed=SEED, extra_body=think)
    m = r.choices[0].message
    reason = getattr(m, "reasoning_content", None) or ""
    if not reason and m.content and not has_tag(m.content):
        print("  (the model does not think in <think> or <|channel>: only the plain reply "
              "is checked)")
        check("5" in m.content and not getattr(m, "reasoning_content", None),
              "a model that does not think: content only", repr(m))
        return
    check(reason and not has_tag(reason) and m.content and not has_tag(m.content) and
          "5" in m.content, "whole: reasoning_content and content, no tags", repr(m))
    parts, rparts = [], []
    for chunk in client.chat.completions.create(model="m", messages=ask, max_tokens=300, temperature=0,
                                                seed=SEED, stream=True, extra_body=think):
        if not chunk.choices:
            continue
        d = chunk.choices[0].delta
        if getattr(d, "reasoning_content", None):
            rparts.append(d.reasoning_content)
        if d.content:
            parts.append(d.content)
    check("".join(rparts) == reason and "".join(parts) == m.content,
          "streamed: delta.reasoning_content and delta.content add up to the whole reply",
          repr(("".join(rparts), "".join(parts))))
    r = client.chat.completions.create(model="m", messages=ask, max_tokens=300, temperature=0,
                                       seed=SEED, extra_body={"reasoning_format": "none", **think})
    m2 = r.choices[0].message
    check(m2.content.startswith(("<think>", "<|channel>thought", "<|content_thinking|>")) and
          not getattr(m2, "reasoning_content", None),
          "reasoning_format none: the block stays in the content", repr(m2))
    r = client.chat.completions.create(model="m", messages=ask, max_tokens=100, temperature=0, seed=SEED,
                                       extra_body=NO_THINK)
    m3 = r.choices[0].message
    # Inkling 2 has no switch that turns thinking off: its effort "none" thinks briefly.
    inkling = m2.content.startswith("<|content_thinking|>")
    check((inkling or not getattr(m3, "reasoning_content", None)) and m3.content and "5" in m3.content,
          "enable_thinking false (Inkling 2: effort none): an answer", repr(m3))
    if m2.content.startswith("<think>"):   # the budget writes "</think>" (gen_session.c)
        r = client.chat.completions.create(model="m", messages=ask, max_tokens=300, temperature=0,
                                           seed=SEED,
                                           extra_body={**THINK, "reasoning_budget_tokens": 8})
        m4 = r.choices[0].message
        rb = getattr(m4, "reasoning_content", None) or ""
        check(0 < len(rb) < len(reason) and m4.content,
              "reasoning budget 8: shorter reasoning, then an answer", repr(m4))
        # The budget holds under the grammar that forces a tool call too: the
        # forced "</think>" goes into the grammar, and the call follows.
        # Without it Qwen3-0.6B thinks the same 437 characters either way.
        # The budget is 16 tokens, or half the free reasoning when that is
        # shorter (Qwen4 thinks 6 tokens here), so that it cuts.
        def required(extra):
            r = client.chat.completions.create(model="m", messages=ASK, tools=[WEATHER],
                                               tool_choice="required", max_tokens=300,
                                               temperature=0, seed=SEED, extra_body=extra)
            return r.choices[0].message
        free = required(THINK)
        r_free = getattr(free, "reasoning_content", None) or ""
        budget = max(1, min(16, n_tokens(r_free) // 2))
        cut = required({**THINK, "reasoning_budget_tokens": budget})
        r_cut = getattr(cut, "reasoning_content", None) or ""
        ok, why = valid_call(cut.tool_calls[0], WEATHER) if cut.tool_calls else (False, repr(cut))
        check(0 < len(r_cut) < len(r_free) and ok,
              f"reasoning budget {budget} with tool_choice required: shorter reasoning, then a "
              "valid call", f"{len(r_cut)} vs {len(r_free)} characters: {why}")
    try:
        client.chat.completions.create(model="m", messages=ask, max_tokens=8,
                                       extra_body={"reasoning_format": "auto"})
        check(False, "reasoning_format auto is refused", "got 200")
    except openai.BadRequestError as e:
        check("reasoning_format" in str(e), "an unknown reasoning_format: 400 naming it", str(e))


def harmony_checks():
    hm_tags = ("<|channel|>", "<|message|>", "<|end|>", "<|start|>", "<|constrain|>")

    def clean(text):
        return not any(t in (text or "") for t in hm_tags)

    ask = [{"role": "user", "content": "What is 2+3? Answer with one number."}]
    r = client.chat.completions.create(model="m", messages=ask, max_tokens=300, temperature=0,
                                       seed=SEED)
    m = r.choices[0].message
    reason = getattr(m, "reasoning_content", None) or ""
    check(reason and clean(reason) and m.content and clean(m.content) and "5" in m.content and
          r.choices[0].finish_reason == "stop",
          "plain: analysis in reasoning_content, the final answer in content", repr(m))
    parts, rparts = [], []
    for chunk in client.chat.completions.create(model="m", messages=ask, max_tokens=300,
                                                temperature=0, seed=SEED, stream=True):
        if chunk.choices:
            d = chunk.choices[0].delta
            rparts.append(getattr(d, "reasoning_content", None) or "")
            parts.append(d.content or "")
    check("".join(rparts) == reason and "".join(parts) == m.content,
          "plain streamed: the deltas add up to the whole reply",
          repr(("".join(rparts), "".join(parts))))
    r = client.chat.completions.create(model="m", messages=ask, max_tokens=300, temperature=0,
                                       seed=SEED, extra_body={"reasoning_format": "none"})
    m2 = r.choices[0].message
    check(m2.content.startswith("<|channel|>analysis<|message|>") and m2.content.endswith("5") and
          not getattr(m2, "reasoning_content", None),
          "reasoning_format none: the analysis channel stays in content", repr(m2))

    r = client.chat.completions.create(model="m", messages=ASK, tools=[WEATHER], max_tokens=300,
                                       temperature=0, seed=SEED)
    m = r.choices[0].message
    calls = m.tool_calls or []
    ok, why = valid_call(calls[0], WEATHER) if calls else (False, repr(m))
    check(ok and r.choices[0].finish_reason == "tool_calls" and clean(m.content) and
          getattr(m, "reasoning_content", None), "auto: a valid call, its analysis as reasoning",
          why or repr(m))
    if calls:
        follow = ASK + [
            {"role": "assistant", "content": None, "reasoning_content": m.reasoning_content,
             "tool_calls": [{"id": calls[0].id, "type": "function",
                             "function": {"name": calls[0].function.name,
                                          "arguments": calls[0].function.arguments}}]},
            {"role": "tool", "tool_call_id": calls[0].id,
             "content": json.dumps({"temperature": 21, "sky": "sunny"})}]
        r2 = client.chat.completions.create(model="m", messages=follow, tools=[WEATHER],
                                            max_tokens=300, temperature=0, seed=SEED)
        m2 = r2.choices[0].message
        check(m2.content and clean(m2.content) and "21" in m2.content and not m2.tool_calls,
              "follow-up: a text answer naming the temperature", repr(m2))
    r = client.chat.completions.create(model="m", messages=ASK, tools=[WEATHER, TIME],
                                       tool_choice="required", max_tokens=300, temperature=0,
                                       seed=SEED)
    calls = r.choices[0].message.tool_calls or []
    check(len(calls) == 1 and calls[0].function.name in ("get_current_weather", "get_time"),
          "required: one call", repr(r.choices[0].message))
    r = client.chat.completions.create(
        model="m", tools=[WEATHER, TIME], max_tokens=300, temperature=0, seed=SEED,
        messages=[{"role": "user", "content": "Hello there!"}],
        tool_choice={"type": "function", "function": {"name": "get_time"}})
    calls = r.choices[0].message.tool_calls or []
    ok, why = valid_call(calls[0], TIME) if calls else (False, repr(r.choices[0].message))
    check(len(calls) == 1 and ok, "named get_time on an unrelated prompt: exactly that call", why)
    deltas, finish = [], None
    for chunk in client.chat.completions.create(model="m", messages=ASK, tools=[WEATHER],
                                                max_tokens=300, temperature=0, seed=SEED,
                                                stream=True):
        if chunk.choices:
            deltas.extend(chunk.choices[0].delta.tool_calls or [])
            finish = chunk.choices[0].finish_reason or finish
    check(len(deltas) == 1 and deltas[0].function.name == "get_current_weather" and
          finish == "tool_calls", "streamed: one delta.tool_calls entry, finish tool_calls",
          repr((deltas, finish)))


def cohere_checks():
    """Command-R's tool_use template: its instructions ask for an Action every turn,
    so tool_choice none is not checked; the tool has no enum (aya-23-8B writes
    unit "metric") and is the one aya-23-8B Q4_K_M calls at temperature 0 (without
    the city's description it answers through directly-answer)."""
    city = {"type": "function", "function": {
        "name": "get_current_weather", "description": "Get the current weather in a city",
        "parameters": {"type": "object",
                       "properties": {"city": {"type": "string", "description": "The city"}},
                       "required": ["city"]}}}
    ask = [{"role": "user", "content": "What is the weather like in Paris right now?"}]
    r = client.chat.completions.create(model="m", messages=ask, tools=[city], max_tokens=150,
                                       temperature=0, seed=SEED)
    m = r.choices[0].message
    calls = m.tool_calls or []
    ok, why = valid_call(calls[0], city) if calls else (False, repr(m))
    check(ok and r.choices[0].finish_reason == "tool_calls" and "Action:" not in (m.content or ""),
          "auto: a valid call, no Action: markup in content", why or repr(m))
    if calls:
        follow = ask + [
            {"role": "assistant", "content": None,
             "tool_calls": [{"id": calls[0].id, "type": "function",
                             "function": {"name": calls[0].function.name,
                                          "arguments": calls[0].function.arguments}}]},
            {"role": "tool", "tool_call_id": calls[0].id,
             "content": json.dumps({"temperature": 21, "sky": "sunny"})}]
        r2 = client.chat.completions.create(model="m", messages=follow, tools=[city],
                                            max_tokens=150, temperature=0, seed=SEED)
        m2 = r2.choices[0].message
        if m2.tool_calls:
            ok2, why2 = valid_call(m2.tool_calls[0], city)
        else:
            ok2, why2 = "21" in (m2.content or ""), ""
        check(ok2, "follow-up: the result renders; another valid call or a text answer naming 21",
              why2 or repr(m2))
    r = client.chat.completions.create(model="m", messages=ask, tools=[city, TIME],
                                       tool_choice="required", max_tokens=150, temperature=0,
                                       seed=SEED)
    calls = r.choices[0].message.tool_calls or []
    check(len(calls) >= 1 and calls[0].function.name in ("get_current_weather", "get_time"),
          "required: a call", repr(r.choices[0].message))
    r = client.chat.completions.create(
        model="m", tools=[city, TIME], max_tokens=150, temperature=0, seed=SEED,
        messages=[{"role": "user", "content": "Hello there!"}],
        tool_choice={"type": "function", "function": {"name": "get_time"}})
    calls = r.choices[0].message.tool_calls or []
    ok, why = valid_call(calls[0], TIME) if calls else (False, repr(r.choices[0].message))
    check(len(calls) == 1 and ok, "named get_time on an unrelated prompt: exactly that call", why)
    deltas, finish = [], None
    for chunk in client.chat.completions.create(model="m", messages=ask, tools=[city],
                                                max_tokens=150, temperature=0, seed=SEED,
                                                stream=True):
        if chunk.choices:
            deltas.extend(chunk.choices[0].delta.tool_calls or [])
            finish = chunk.choices[0].finish_reason or finish
    check(len(deltas) == 1 and deltas[0].function.name == "get_current_weather" and
          finish == "tool_calls", "streamed: one delta.tool_calls entry, finish tool_calls",
          repr((deltas, finish)))


def main():
    what = sys.argv[1:] or ["schema", "tools"]
    inkling_no_think()
    if "schema" in what:
        print("=== response_format json_schema ===")
        schema_checks()
    if "tools" in what:
        print("=== tools ===")
        tool_checks()
    if "reasoning" in what:
        print("=== reasoning ===")
        reasoning_checks()
    if "harmony" in what:
        print("=== harmony ===")
        harmony_checks()
    if "cohere" in what:
        print("=== cohere ===")
        cohere_checks()
    print(f"\n=== {n_pass} passed, {n_fail} failed ===")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
