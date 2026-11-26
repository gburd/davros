# f2srv.py <exe> <model> <port> <tag> <wait_graphs> -- <server args>: the review's F2 checks on one server.
#  repeat : 8 greedy completions (4 parallel), then the same 8 again; round 2 == round 1, cached tokens
#  shortlong: a short chat ("Hi") then a long chat with the same system prompt; the long one's text
#  multiturn: 3-turn chat (each turn the whole history), TTFT and cached tokens per turn
# Writes <tag>.json. wait_graphs: wait for that many "ready in" lines (0: none; -1: none, and run
# 'early' first: the repeat set while graphs still compile, then again once ready).
import json, os, subprocess, sys, time, urllib.request, concurrent.futures as cf
exe, model, port, tag, wait = sys.argv[1:6]
extra = sys.argv[7:] if len(sys.argv) > 6 and sys.argv[6] == "--" else []
wait = int(wait)
logp = tag + ".log"
log = open(logp, "w")
p = subprocess.Popen([exe, "--model", model, "--server", "--port", port, "--threads", os.environ.get("THR", "4"),
                      "--ctx-size", os.environ.get("CTX", "2048"), "--parallel", "4", "--no-update-check"] + extra,
                     stdout=log, stderr=subprocess.STDOUT)
open(tag + ".pid", "w").write(str(p.pid))
U = "http://127.0.0.1:%s" % port
def post(path, body, t=900):
    r = urllib.request.Request(U + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=t))
words = "lighthouse keeper storm harbour lantern ship wave rock night tide fog bell".split()
def story(i, n):
    s, x = [], 7 + i
    for w in range(n):
        x = (x * 1103515245 + 12345) % 2**31
        s.append(words[(x >> 16) % 12])
    return "Story %d: " % i + " ".join(s) + ". The end. Summary:"
def ask(i):
    d = post("/v1/completions", {"prompt": story(i, 60 + 45 * i), "max_tokens": 16, "temperature": 0})
    return d["choices"][0]["text"], d["usage"].get("prompt_tokens_details", {}).get("cached_tokens"), d["usage"]["prompt_tokens"]
def repeat_set():
    with cf.ThreadPoolExecutor(4) as ex: a = list(ex.map(ask, range(8)))
    with cf.ThreadPoolExecutor(4) as ex: b = list(ex.map(ask, range(8)))
    return a, b
SYS = ("You are a careful assistant for a harbour town. Answer in plain sentences. " * 6).strip()
def chat(msgs, n=24):
    t = time.time()
    d = post("/v1/chat/completions", {"messages": msgs, "max_tokens": n, "temperature": 0})
    u = d["usage"]
    return d["choices"][0]["message"]["content"], u.get("prompt_tokens_details", {}).get("cached_tokens"), \
        u["prompt_tokens"], time.time() - t, (d.get("timings") or {}).get("prompt_ms")
out = {"tag": tag, "args": extra}
try:
    t0 = time.time()
    for _ in range(600):
        try: urllib.request.urlopen(U + "/health", timeout=2); break
        except Exception: time.sleep(1)
    out["start_s"] = time.time() - t0
    if wait < 0:
        out["early"] = repeat_set()
        out["early_log_ready"] = open(logp, errors="replace").read().count(") ready in")
    end = time.time() + float(os.environ.get("WAIT_S", "2400"))
    need = abs(wait)
    if wait < 0:
        import re
        m = re.search(r"compiling (\d+) prompt-chunk graph", open(logp, errors="replace").read())
        need = int(m.group(1)) if m else 0
    while need and time.time() < end and open(logp, errors="replace").read().count(") ready in") < need:
        time.sleep(2)
    out["graphs_s"] = time.time() - t0
    out["repeat"] = repeat_set()
    if os.environ.get("SKIP_CHAT") is None:
        hi = chat([{"role": "system", "content": SYS}, {"role": "user", "content": "Hi"}])
        long_q = "Tell me about the lighthouse keeper in this story. " + story(3, 300)
        lng = chat([{"role": "system", "content": SYS}, {"role": "user", "content": long_q}])
        out["shortlong"] = {"short": hi, "long": lng}
        msgs = [{"role": "system", "content": SYS}]
        turns = []
        for k, q in enumerate([story(5, 250) + " What happens?", "And then what did the keeper do?",
                               "Summarise the whole story in one sentence."]):
            msgs.append({"role": "user", "content": q})
            r = chat(msgs, 32)
            turns.append(r)
            msgs.append({"role": "assistant", "content": r[0]})
        out["multiturn"] = turns
    m = urllib.request.urlopen(U + "/metrics", timeout=5).read().decode() if "--metrics" in extra else ""
    out["metrics"] = [l for l in m.splitlines() if l.startswith("davros_prefill_device")]
finally:
    p.terminate()
    try: p.wait(30)
    except Exception: p.kill()
json.dump(out, open(tag + ".json", "w"), indent=1)
def eq(a, b): return sum(x[0] == y[0] for x, y in zip(a, b))
if "early" in out:
    print(tag, "early (compiling, ready lines %d) vs ready round 1: %d of 8 equal" % (out["early_log_ready"], eq(out["early"][0], out["repeat"][0])))
r0, r1 = out["repeat"]
print(tag, "repeat: round 2 == round 1 on %d of 8; cached round 2:" % eq(r0, r1), [c for _, c, _ in r1], "prompt", [n for _, _, n in r1])
if "shortlong" in out:
    s = out["shortlong"]
    print(tag, "short: cached %s of %s; long: cached %s of %s, text %r" % (s["short"][1], s["short"][2], s["long"][1], s["long"][2], s["long"][0][:60]))
    for k, t in enumerate(out["multiturn"]):
        print(tag, "turn %d: prompt %d cached %s, %.3f s, prompt_ms %s" % (k + 1, t[2], t[1], t[3], t[4]))
