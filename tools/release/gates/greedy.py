#!/usr/bin/env python3
"""greedy.py: the greedy-text check of release-candidate gate 7 (greedy.sh runs it).

greedy.py ask <base url> <out.json> [<YYYY-MM-DD>]: three chat prompts, temperature 0, 48 tokens,
thinking off, the prompt cache off for the request, with the top-2 log-probabilities of every
token. A reply that reused cached prompt tokens, or (with a date) whose "created" is not on that
day, is an error: the three replies must not depend on the order they were asked in, nor on the
day (a chat template may write the date into the prompt). Exit 0, or 2 with the reason.
greedy.py cmp <cpu.json> <device.json>: one line of facts and no verdict. "equal 3/3", or for
each prompt that parts: the index of the first token that differs (every token before it is the
same in both replies), the CPU's two best tokens there with their log-probabilities and the gap
between them, and the device's two best. Exit 0 when every reply is equal, 1 when any parts,
2 when a reply is missing or empty.
greedy.py tokens <a.json> <b.json>: the two files' prompt_tokens, and whether they are equal
(two engines that render one prompt differently are not asked the same question).
greedy.py selftest: checks of this file's own rules.
"""
import json
import sys
import time
import urllib.request

PROMPTS = ["What is the capital of France? Answer in one sentence.", "Write a haiku about rain.",
           "List three prime numbers and explain why each is prime."]


def problem(d, date):
    """Why reply d (a chat completion) cannot be used, or None."""
    u = d.get("usage") or {}
    cached = max((u.get("prompt_tokens_details") or {}).get("cached_tokens") or 0,
                 (d.get("timings") or {}).get("cache_n") or 0)
    if cached:
        return f"reused {cached} cached prompt tokens: the prompt cache was not off"
    day = time.strftime("%Y-%m-%d", time.gmtime(d.get("created") or 0))
    if date and day != date:
        return f"the server's date is {day}, not {date}: its clock was not set"
    return None


def ask(base, out, date):
    res = []
    for n, p in enumerate(PROMPTS):
        body = {"messages": [{"role": "user", "content": p}], "max_tokens": 48, "temperature": 0,
                "seed": 42, "logprobs": True, "top_logprobs": 2, "cache_prompt": False,
                "chat_template_kwargs": {"enable_thinking": False}}
        req = urllib.request.Request(base + "/v1/chat/completions", json.dumps(body).encode(),
                                     {"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=1800) as r:
            d = json.load(r)
        why = problem(d, date)
        if why:
            print(f"prompt {n + 1} {why}")
            return 2
        c = d["choices"][0]
        m = c["message"]
        lp = [(e["token"], [(t["token"], t["logprob"]) for t in e["top_logprobs"]])
              for e in (c.get("logprobs") or {}).get("content") or []]
        res.append({"prompt": p, "text": (m.get("reasoning_content") or "") + "|" +
                    (m.get("content") or ""), "lp": lp,
                    "prompt_tokens": (d.get("usage") or {}).get("prompt_tokens")})
    json.dump(res, open(out, "w"))
    print(" | ".join(repr(o["text"][:40]) for o in res))
    return 0


def top2(e):
    return " / ".join(f"{t!r} {lp:.3f}" for t, lp in e[1][:2])


def cmp(ref, arm):
    a, b = json.load(open(ref)), json.load(open(arm))
    if (len(a) != len(PROMPTS) or len(b) != len(PROMPTS) or
            not all(x["text"].strip("|") for x in a + b)):
        print("a reply is missing or empty")
        return 2
    notes, same = [], 0
    for n, (x, y) in enumerate(zip(a, b)):
        if x["text"] == y["text"]:
            same += 1
            continue
        i = next((k for k, (p, q) in enumerate(zip(x["lp"], y["lp"])) if p[0] != q[0]), None)
        if i is None:
            notes.append(f"prompt {n + 1} differs and the logprobs show no parting token "
                         f"({len(x['lp'])} and {len(y['lp'])} of them)")
            continue
        top = x["lp"][i][1]
        gap = top[0][1] - top[1][1] if len(top) > 1 else float("inf")
        second = len(top) > 1 and y["lp"][i][0] == top[1][0]
        notes.append(f"prompt {n + 1} parts at token {i} (the {i} before it equal): CPU "
                     f"{top2(x['lp'][i])}, gap {gap:.3f} nats; device {top2(y['lp'][i])}"
                     f"{'' if second else ' (not the CPU second choice)'}")
    print(f"equal {same}/{len(a)}" + ("; " + "; ".join(notes) if notes else ""))
    return 1 if notes else 0


def tokens(fa, fb):
    a, b = ([x.get("prompt_tokens") for x in json.load(open(f))] for f in (fa, fb))
    print(f"{a} and {b}: {'equal' if a == b else 'NOT equal'}")
    return 0 if a == b else 1


def selftest():
    noon = 1798200000   # 2026-12-25 12:00:00 UTC
    ok = {"created": noon, "usage": {"prompt_tokens_details": {"cached_tokens": 0}}}
    assert problem(ok, "2026-12-25") is None and problem(ok, None) is None
    assert "not 2026-12-24" in problem(ok, "2026-12-24")
    hit = dict(ok, usage={"prompt_tokens_details": {"cached_tokens": 7}})
    assert "reused 7" in problem(hit, None)
    assert "reused 3" in problem(dict(ok, timings={"cache_n": 3}), "2026-12-25")
    print("greedy.py selftest: 5 checks pass")
    return 0


if __name__ == "__main__":
    mode, args = sys.argv[1], sys.argv[2:]
    if mode == "ask":
        sys.exit(ask(args[0], args[1], args[2] if len(args) > 2 else None))
    sys.exit({"cmp": cmp, "tokens": tokens, "selftest": selftest}[mode](*args))
