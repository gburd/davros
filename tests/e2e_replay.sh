#!/usr/bin/env bash
# tests/e2e_replay.sh — ROADMAP 3.12's open parts (2026-11-21):
#   - exact tool-call replay: a reply that calls a tool, then the client's
#     next turn carrying that call back (and the tool's result). The prompt
#     continues the cached KV of the first turn: cached_tokens covers the
#     whole first turn (prompt and reply), where the template's re-rendered
#     JSON stops the match earlier. A changed argument is not replayed
#     (the owner rule: tests/test_tool_replay.c);
#   - GET /v1/responses/{id}: the stored response, also after a stream; 404
#     for an unknown id and without the API key;
#   - Anthropic thinking: {"type": "enabled", "budget_tokens": N} and
#     {"type": "disabled"} are accepted and bound the reasoning; a bad one
#     is a 400 naming "thinking".
# Usage: tests/e2e_replay.sh <model.gguf> (Qwen2.5 Instruct for the replay checks;
#        another model skips them)
set -u
MODEL="${1:?usage: e2e_replay.sh <model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8099}"
TMP=$(mktemp -d)
SERVER_PID=
cleanup() { [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT

$BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check --threads 8 --ctx-size 4096 \
    --api-key k1 > "$TMP/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 240); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
    sleep 0.5
done
python3 - "$PORT" <<'PY'
import json, sys, urllib.request, urllib.error
port = int(sys.argv[1])
n_pass = n_fail = 0

def check(ok, label, detail=""):
    global n_pass, n_fail
    print(f"  [{'PASS' if ok else 'FAIL'}] {label} {'' if ok else detail}")
    if ok: n_pass += 1
    else: n_fail += 1

def call(method, path, body=None, key="k1", raw=False):
    data = json.dumps(body).encode() if body is not None else None
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, method=method,
                                 headers={"Content-Type": "application/json", "Authorization": f"Bearer {key}",
                                          "anthropic-version": "2023-06-01"})
    try:
        with urllib.request.urlopen(req, timeout=600) as r:
            t = r.read().decode()
            return r.status, t if raw else json.loads(t)
    except urllib.error.HTTPError as e:
        t = e.read().decode()
        return e.code, t if raw else json.loads(t)

TOOLS = [{"type": "function", "function": {"name": "get_weather", "description": "Current weather for a city",
          "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}}]
SYSTEM = "You are a helpful assistant. " + "Answer briefly and use the tools you are given. " * 20
first = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": "What is the weather in Paris?"}]

def turn(msgs, key="k1"):
    return call("POST", "/v1/chat/completions", {"messages": msgs, "tools": TOOLS, "tool_choice": "required",
                                                 "max_tokens": 64, "temperature": 0}, key)

# 1. Replay: the second turn's cache covers the whole first turn. Only for a
#    model whose chat template renders tools (GET /v1/config features.tools):
#    with another template the history's tool calls never reach the prompt.
def replay_checks():
    code, r1 = turn(first)
    msg = r1["choices"][0]["message"]
    calls = msg.get("tool_calls") or []
    check(code == 200 and len(calls) == 1, "the first turn calls a tool", json.dumps(r1)[:300])
    p1 = r1["usage"]["prompt_tokens"]
    c1 = r1["usage"]["completion_tokens"]
    def second(m, key="k1"):
        return turn(first + [m, {"role": "tool", "tool_call_id": m["tool_calls"][0]["id"],
                                 "content": "{\"temp_c\": 18, \"sky\": \"clear\"}"}], key)
    code, r2 = second({"role": "assistant", "content": msg.get("content"), "tool_calls": calls})
    cached = r2["usage"]["prompt_tokens_details"]["cached_tokens"]
    check(code == 200 and cached >= p1 + c1 - 1, f"the replayed turn reuses the whole first turn ({cached} cached, "
          f"first turn {p1} + {c1})", json.dumps(r2)[:300])
    # Two calls with text between them (Qwen writes "\n"): the same.
    two = [{"role": "system", "content": SYSTEM},
           {"role": "user", "content": "Weather in Paris and in Tokyo please, both in celsius."}]
    code, t1 = call("POST", "/v1/chat/completions", {"messages": two, "tools": TOOLS, "max_tokens": 120, "temperature": 0})
    tm = t1["choices"][0]["message"]
    tc = tm.get("tool_calls") or []
    follow = two + [{"role": "assistant", "content": tm.get("content"), "tool_calls": tc}] + \
             [{"role": "tool", "tool_call_id": c["id"], "content": "18C"} for c in tc]
    code, t2 = call("POST", "/v1/chat/completions", {"messages": follow, "tools": TOOLS, "max_tokens": 8, "temperature": 0})
    u1, c2 = t1["usage"], t2["usage"]["prompt_tokens_details"]["cached_tokens"]
    check(len(tc) >= 2 and c2 >= u1["prompt_tokens"] + u1["completion_tokens"] - 1,
          f"{len(tc)} calls in one turn: replayed whole ({c2} cached, first turn {u1['prompt_tokens']} + "
          f"{u1['completion_tokens']})")
    # A changed argument is the client's own turn: rendered by the template.
    alt = json.loads(json.dumps(calls))
    args = json.loads(alt[0]["function"]["arguments"])
    args["city"] = "Lyon"
    alt[0]["function"]["arguments"] = json.dumps(args)
    code, r3 = second({"role": "assistant", "content": msg.get("content"), "tool_calls": alt})
    c3 = r3["usage"]["prompt_tokens_details"]["cached_tokens"]
    check(code == 200 and c3 < p1 + c1 - 1, f"a changed call is not replayed ({c3} cached)")

code, cfg = call("GET", "/v1/config")
if cfg.get("features", {}).get("tools"):
    replay_checks()
else:
    print("  [SKIP] tool-call replay: this model's chat template does not render tools")

# 2. GET /v1/responses/{id}.
code, rr = call("POST", "/v1/responses", {"input": "Say hello.", "max_output_tokens": 8, "temperature": 0})
rid = rr.get("id", "")
code, got = call("GET", f"/v1/responses/{rid}")
check(code == 200 and got.get("id") == rid and got.get("status") in ("completed", "incomplete") and
      got["output"] == rr["output"], "GET /v1/responses/{id} returns the stored response", json.dumps(got)[:200])
code, s = call("POST", "/v1/responses", {"input": "Say hi.", "max_output_tokens": 8, "temperature": 0, "stream": True},
               raw=True)
sid = [json.loads(l[6:]) for l in s.splitlines() if l.startswith("data: ")][-1]["response"]["id"]
code, got = call("GET", f"/v1/responses/{sid}")
check(code == 200 and got.get("id") == sid, "a streamed response is stored too")
code, _ = call("GET", f"/v1/responses/{rid}", key="k2")
code2, _ = call("GET", "/v1/responses/resp-nope")
check(code == 401 and code2 == 404, f"no key gets 401, an unknown id 404 ({code}, {code2})")

# 3. Anthropic thinking.
code, m = call("POST", "/v1/messages", {"model": "x", "max_tokens": 16, "messages": [{"role": "user", "content": "Hi"}],
                                        "thinking": {"type": "enabled", "budget_tokens": 4}})
check(code == 200 and m.get("type") == "message", "thinking.budget_tokens is accepted", json.dumps(m)[:200])
code, m = call("POST", "/v1/messages", {"model": "x", "max_tokens": 16, "messages": [{"role": "user", "content": "Hi"}],
                                        "thinking": {"type": "disabled"}})
check(code == 200, "thinking disabled is accepted")
code, m = call("POST", "/v1/messages", {"model": "x", "max_tokens": 16, "messages": [{"role": "user", "content": "Hi"}],
                                        "thinking": {"type": "sometimes"}})
check(code == 400 and m["error"].get("param") == "thinking", "a bad thinking is a 400 naming it", json.dumps(m)[:200])
print(f"RESULT: {n_pass} passed, {n_fail} failed")
sys.exit(1 if n_fail else 0)
PY
