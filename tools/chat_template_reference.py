#!/usr/bin/env python3
"""Reference renderer for tests/assets/chat_templates/expected/.

Renders chat templates with Jinja2 configured as Hugging Face transformers
does (sandboxed environment, trim_blocks, lstrip_blocks, loop controls,
{% generation %}, raise_exception, strftime_now, tojson without ASCII
escaping). The conversations are the ones tests/test_chat_template_corpus.c
uses; keep both in sync.

Usage (needs jinja2, e.g. `nix shell nixpkgs#python3Packages.jinja2`):
  python3 tools/chat_template_reference.py tests/assets/chat_templates
writes <name>.<variant>.txt into tests/assets/chat_templates/expected/ for
every template that renders (a template that raises gets no file).
"""
import datetime
import json
import os
import sys

import jinja2
from jinja2 import nodes
from jinja2.ext import Extension
from jinja2.sandbox import SandboxedEnvironment

# strftime_now() time: 2026-07-26 12:00:00 UTC (the test passes now=1785067200).
NOW = datetime.datetime(2026, 7, 26, 12, 0, 0)

SYSTEM = {"role": "system", "content": "You are helpful."}
BASIC = [SYSTEM,
         {"role": "user", "content": "Hi"},
         {"role": "assistant", "content": "Hello!"},
         {"role": "user", "content": "What is 2+2?"}]
TOOLS_MESSAGES = [
    SYSTEM,
    {"role": "user", "content": "What is the weather in Paris?"},
    {"role": "assistant", "content": "", "tool_calls": [
        {"id": "call00001", "type": "function",
         "function": {"name": "get_weather", "arguments": {"location": "Paris"}}}]},
    {"role": "tool", "tool_call_id": "call00001", "name": "get_weather",
     "content": "{\"temperature\": 21}"},
    {"role": "assistant", "content": "It is 21 degrees in Paris."},
    {"role": "user", "content": "Thanks! And in Rome?"}]
TOOLS = [{"type": "function", "function": {
    "name": "get_weather", "description": "Get the current weather",
    "parameters": {"type": "object",
                   "properties": {"location": {"type": "string", "description": "City name"}},
                   "required": ["location"]}}}]


class AssistantTracker(Extension):
    tags = {"generation"}

    def parse(self, parser):
        lineno = next(parser.stream).lineno
        body = parser.parse_statements(["name:endgeneration"], drop_needle=True)
        return nodes.CallBlock(self.call_method("_render", []), [], [], body).set_lineno(lineno)

    def _render(self, caller):
        return caller()


class TemplateError(Exception):
    pass


def raise_exception(message):
    raise TemplateError(message)


def tojson(x, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
    return json.dumps(x, ensure_ascii=ensure_ascii, indent=indent, separators=separators,
                      sort_keys=sort_keys)


def strftime_now(fmt):
    return NOW.strftime(fmt)


env = SandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                           extensions=[AssistantTracker, jinja2.ext.loopcontrols])
env.filters["tojson"] = tojson
env.globals["raise_exception"] = raise_exception
env.globals["strftime_now"] = strftime_now


def merged(messages):
    """llama.cpp's fallback when a template rejects the system role."""
    if not messages or messages[0]["role"] != "system":
        return None
    rest = [dict(m) for m in messages[1:]]
    if rest:
        rest[0]["content"] = messages[0]["content"] + "\n" + rest[0]["content"]
    return rest


def render(src, messages, tools=None):
    ctx = {"messages": messages, "bos_token": "<s>", "eos_token": "</s>",
           "add_generation_prompt": True}
    if tools is not None:
        ctx["tools"] = tools
    try:
        return env.from_string(src).render(**ctx)
    except TemplateError:
        m = merged(messages)
        if m is None:
            raise
        ctx["messages"] = m
        return env.from_string(src).render(**ctx)


def main():
    src_dir = sys.argv[1]
    out_dir = os.path.join(src_dir, "expected")
    os.makedirs(out_dir, exist_ok=True)
    for name in sorted(os.listdir(src_dir)):
        if not name.endswith(".jinja"):
            continue
        src = open(os.path.join(src_dir, name), encoding="utf-8").read()
        base = name[:-len(".jinja")]
        # "parts" sends text content parts; davros joins them into a string
        # first (as llama.cpp does), so its expected output is "basic".
        for variant, msgs, tools in (("basic", BASIC, None), ("tools", TOOLS_MESSAGES, TOOLS)):
            try:
                text = render(src, msgs, tools)
            except Exception as e:  # noqa: BLE001 - any failure means "no expected file"
                print("%s %s: %s: %s" % (base, variant, type(e).__name__, e))
                continue
            open(os.path.join(out_dir, "%s.%s.txt" % (base, variant)), "w",
                 encoding="utf-8").write(text)


if __name__ == "__main__":
    main()
