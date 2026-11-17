#!/usr/bin/env python3
"""e2e_tools.py: structured output and tool calls through the openai client.

Run by tests/e2e_tools.sh against a running davros server (base URL in
E2E_BASE). Checks, for the model the server runs:

  schema   response_format json_schema on /v1/chat/completions, whole and
           streamed: the content parses and validates against the schema
           (jsonschema). A schema keyword davros does not support gets 400
           naming the keyword.

Prints one "[PASS]"/"[FAIL]" line per check and exits 1 on any failure.
"""
import json
import os
import sys

import jsonschema
import openai

BASE = os.environ.get("E2E_BASE", "http://127.0.0.1:8099/v1")
SEED = int(os.environ.get("E2E_SEED", "42"))
client = openai.OpenAI(base_url=BASE, api_key="none", timeout=600, max_retries=0)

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


PERSON = {
    "type": "object",
    "properties": {
        "name": {"type": "string", "minLength": 1, "maxLength": 40},
        "age": {"type": "integer"},
        "city": {"type": "string", "enum": ["Paris", "London", "Tokyo"]},
        "tags": {"type": "array", "items": {"type": "string"}, "maxItems": 3},
    },
    "required": ["name", "age", "city"],
    "additionalProperties": False,
}


def schema_checks():
    rf = {"type": "json_schema", "json_schema": {"name": "person", "schema": PERSON, "strict": True}}
    msgs = [{"role": "user", "content": "Describe a fictional person who lives in a big city, as JSON."}]
    r = client.chat.completions.create(model="m", messages=msgs, max_tokens=200, temperature=0,
                                       seed=SEED, response_format=rf)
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
                                                seed=SEED, response_format=rf, stream=True):
        if chunk.choices and chunk.choices[0].delta.content:
            parts.append(chunk.choices[0].delta.content)
    text = "".join(parts)
    try:
        jsonschema.validate(json.loads(text), PERSON)
        check(True, "json_schema (streamed, temperature 0.8): content validates")
    except Exception as e:  # noqa: BLE001
        check(False, "json_schema (streamed, temperature 0.8): content validates", f"{e!r}: {text!r}")

    bad = {"type": "json_schema",
           "json_schema": {"name": "x", "schema": {"type": "string", "pattern": "^a+$"}}}
    try:
        client.chat.completions.create(model="m", messages=msgs, max_tokens=8, response_format=bad)
        check(False, "unsupported schema keyword is refused", "got 200")
    except openai.BadRequestError as e:
        check("pattern" in str(e) and e.body.get("param") == "response_format",
              "unsupported schema keyword: 400 naming 'pattern', param response_format", str(e))


def main():
    what = sys.argv[1:] or ["schema"]
    if "schema" in what:
        print("=== response_format json_schema ===")
        schema_checks()
    print(f"\n=== {n_pass} passed, {n_fail} failed ===")
    sys.exit(1 if n_fail else 0)


if __name__ == "__main__":
    main()
