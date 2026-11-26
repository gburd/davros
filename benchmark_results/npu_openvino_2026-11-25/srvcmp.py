# srvcmp.py: one davros server config, prompts through /v1/completions (greedy), texts and timings to a json.
# python srvcmp.py <davros.exe> <model> <port> <out.json> <wait_graphs> -- <server args...>
import json, os, subprocess, sys, time, urllib.request
exe, model, port, out, wait_graphs = sys.argv[1:6]
extra = sys.argv[7:] if len(sys.argv) > 6 and sys.argv[6] == "--" else []
log = open(out + ".log", "w")
p = subprocess.Popen([exe, "--model", model, "--server", "--port", port, "--metrics"] + (extra if "--threads" in extra else ["--threads", "4"] + extra),
                     stdout=log, stderr=subprocess.STDOUT)
open(out + ".pid", "w").write(str(p.pid))
def get(path, t=5):
    return urllib.request.urlopen("http://127.0.0.1:%s%s" % (port, path), timeout=t).read()
t0 = time.time()
for _ in range(600):
    try:
        get("/health"); break
    except Exception:
        time.sleep(1)
start_s = time.time() - t0
# Wait for the NPU graphs (the log counts them) so the timings are the device's.
deadline = time.time() + float(os.environ.get("SRVCMP_WAIT_S", "1800"))
while int(wait_graphs) and time.time() < deadline:
    txt = open(out + ".log", errors="replace").read()
    if txt.count(") ready in") + txt.count(") failed") >= int(wait_graphs): break
    if "compiling" in txt and int(wait_graphs) == 99:
        import re
        m = re.search(r"compiling (\d+) prompt-chunk graph", txt)
        if m and txt.count(") ready in") + txt.count(") failed") >= int(m.group(1)): break
    time.sleep(2)
graphs_s = time.time() - t0
words = "lighthouse keeper storm harbour lantern ship wave rock night tide fog bell".split()
def prompt(i, n):
    s, x = [], 7 + i
    for w in range(n):
        x = (x * 1103515245 + 12345) % 2**31
        s.append(words[(x >> 16) % 12])
    return "Story %d: " % i + " ".join(s) + ". The end. Summary:"
prompts = ["The capital of France is"] + [prompt(i, n) for i, n in enumerate((60, 200, 400, 700))]
res = []
try:
  for pr in prompts:
    body = json.dumps({"prompt": pr, "max_tokens": 24, "temperature": 0}).encode()
    r = urllib.request.Request("http://127.0.0.1:%s/v1/completions" % port, body, {"Content-Type": "application/json"})
    a = time.time()
    d = json.load(urllib.request.urlopen(r, timeout=600))
    res.append({"text": d["choices"][0]["text"], "prompt_tokens": d["usage"]["prompt_tokens"],
                "secs": time.time() - a, "timings": d.get("timings")})
  metrics = [l for l in get("/metrics").decode().splitlines() if l.startswith("davros_prefill_device")]
  dev = json.loads(get("/v1/config"))["features"]["device"]
finally:
  # Only the server this script started, by its own handle.
  p.terminate()
  try: p.wait(30)
  except Exception: p.kill()
json.dump({"start_s": start_s, "graphs_s": graphs_s, "results": res, "metrics": metrics, "device": dev},
          open(out, "w"), indent=1)
print(json.dumps({"start_s": round(start_s, 1), "graphs_s": round(graphs_s, 1), "device": dev, "metrics": metrics}))
for x in res: print(x["prompt_tokens"], round(x["secs"], 2), repr(x["text"]))
