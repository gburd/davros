# ttft.py <out.json> <rounds> <A|exe|args,...> <B|exe|args,...>: multi-turn chat time to first token.
# Both servers run at once (ports 8588, 8589; only one request in flight at a time); each round
# alternates which goes first, and runs 3 new conversations (a system prompt, then 3 user turns,
# each turn the whole history) on both. TTFT = request sent to the first streamed content chunk.
import json, os, subprocess, sys, time, urllib.request
out, rounds = sys.argv[1], int(sys.argv[2])
specs = sys.argv[3:5]
model = os.environ["MODEL"]
procs, servers = [], []
for k, sp in enumerate(specs):
    name, exe, args = (sp.split("|", 2) + [""])[:3]
    port = 8588 + k
    log = open("%s-%s.log" % (out, name), "w")
    p = subprocess.Popen([exe, "--model", model, "--server", "--port", str(port), "--threads", "4", "--ctx-size",
                          "2048", "--parallel", "4", "--no-update-check"] + [a for a in args.split(",") if a],
                         stdout=log, stderr=subprocess.STDOUT)
    open("%s-%s.pid" % (out, name), "w").write(str(p.pid))
    procs.append(p)
    servers.append((name, port, "%s-%s.log" % (out, name), "--device" in args))
words = "lighthouse keeper storm harbour lantern ship wave rock night tide fog bell".split()
def story(i, n):
    s, x = [], 7 + i
    for w in range(n):
        x = (x * 1103515245 + 12345) % 2**31
        s.append(words[(x >> 16) % 12])
    return "Story %d: " % i + " ".join(s) + ". The end."
SYS = ("You are a careful assistant for a harbour town. Answer in plain sentences. " * 6).strip()
def turn(port, msgs, n=32):
    body = json.dumps({"messages": msgs, "max_tokens": n, "temperature": 0, "stream": True,
                       "stream_options": {"include_usage": True}}).encode()
    r = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, body, {"Content-Type": "application/json"})
    t0 = time.time(); ttft = None; text = ""; usage = None
    with urllib.request.urlopen(r, timeout=900) as f:
        for line in f:
            line = line.decode().strip()
            if not line.startswith("data:") or line == "data: [DONE]": continue
            d = json.loads(line[5:])
            if d.get("usage"): usage = d["usage"]
            for c in d.get("choices", []):
                piece = (c.get("delta") or {}).get("content") or ""
                if piece and ttft is None: ttft = time.time() - t0
                text += piece
    return ttft, time.time() - t0, text, usage
res = {"model": model, "specs": specs, "rounds": []}
try:
    t0 = time.time()
    for name, port, logp, dev in servers:
        for _ in range(600):
            try: urllib.request.urlopen("http://127.0.0.1:%d/health" % port, timeout=2); break
            except Exception: time.sleep(1)
    import re
    while time.time() - t0 < float(os.environ.get("WAIT_S", "2400")):
        ok = True
        for name, port, logp, dev in servers:
            txt = open(logp, errors="replace").read()
            m = re.search(r"compiling (\d+) prompt-chunk graph", txt)
            if dev and (not m or txt.count(") ready in") < int(m.group(1))): ok = False
        if ok: break
        time.sleep(2)
    res["ready_s"] = time.time() - t0
    for rd in range(rounds):
        order = servers if rd % 2 == 0 else servers[::-1]
        row = {}
        for name, port, logp, dev in order:
            convs = []
            for c in range(3):
                i = 100 * (rd + 1) + c
                msgs = [{"role": "system", "content": SYS}]
                turns = []
                for q in [story(i, 220) + " What happens?", "And then what did the keeper do?",
                          "Summarise the whole story in one sentence."]:
                    msgs.append({"role": "user", "content": q})
                    tt, tot, text, u = turn(port, msgs)
                    turns.append({"ttft": tt, "total": tot, "text": text, "usage": u})
                    msgs.append({"role": "assistant", "content": text})
                convs.append(turns)
            row[name] = convs
        res["rounds"].append(row)
finally:
    for p in procs:
        p.terminate()
        try: p.wait(30)
        except Exception: p.kill()
json.dump(res, open(out, "w"), indent=1)
import statistics as st
for name, *_ in servers:
    for t in range(3):
        v = [c[t]["ttft"] * 1e3 for r in res["rounds"] for c in r[name]]
        cached = [((c[t]["usage"] or {}).get("prompt_tokens_details") or {}).get("cached_tokens") for r in res["rounds"] for c in r[name]]
        print("%s turn %d: TTFT median %.0f ms (min %.0f, max %.0f), n=%d, cached %s" % (name, t + 1, st.median(v), min(v), max(v), len(v), cached))
same = sum(a[t]["text"] == b[t]["text"] for r in res["rounds"] for a, b in zip(r[servers[0][0]], r[servers[1][0]]) for t in range(3))
print("texts equal between the servers: %d of %d" % (same, 9 * len(res["rounds"])))
