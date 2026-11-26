#!/usr/bin/env python3
"""bench_ov.py (from /scratch/davros/w4-win/bench_win.py): serving with and without
--device openvino on one Windows host, standard library only. Per level: output
tok/s (completion tokens / wall), prompt tok/s (prompt tokens / wall), and the
medians of TTFT and TPOT over requests.

Configurations start in turn on the same binary, model and slot count; rounds
alternate their order. Each request streams /v1/completions with ignore_eos, a
fresh random-word prompt (no prompt repeats, so no prompt-cache hits),
temperature 0.

  python bench_ov.py --server cpu:D.exe --server npu:D.exe:--device,openvino --model M.gguf
         --parallel 4 --levels 1,4 --rounds 3 --out res.json
"""
import argparse
import json
import random
import statistics
import subprocess
import threading
import time
import urllib.request

PORT = 8588
WORDS = ("the of and to in is that for it as with was on be by at this from or an are not have "
         "lighthouse keeper storm harbour lantern ship wave rock night tide fog bell rope island").split()


def server_cmd(binary, model, threads, parallel, ctx, extra=()):
    return [binary, "--model", model, "--server", "--port", str(PORT), "--threads", str(threads),
            "--parallel", str(parallel), "--queue-size", "1024", "--web-ui", "off",
            "--no-update-check", "--ctx-size", str(ctx)] + list(extra)


def wait_health(timeout=600):
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen("http://127.0.0.1:%d/health" % PORT, timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            time.sleep(0.5)
    return False


def one_request(prompt, max_tokens):
    """Streams one completion; returns (ttft_s, total_s, completion_tokens)."""
    body = json.dumps({"prompt": prompt, "max_tokens": max_tokens, "temperature": 0,
                       "ignore_eos": True, "stream": True,
                       "stream_options": {"include_usage": True}}).encode()
    req = urllib.request.Request("http://127.0.0.1:%d/v1/completions" % PORT, data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    ttft, n_chunks, usage = None, 0, None
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            line = raw.decode("utf-8", "replace").strip()
            if not line.startswith("data:"):
                continue
            data = line[5:].strip()
            if data == "[DONE]":
                break
            ev = json.loads(data)
            if ev.get("usage"):
                usage = ev["usage"]
            ch = ev.get("choices") or []
            if ch and ch[0].get("text"):
                if ttft is None:
                    ttft = time.perf_counter() - t0
                n_chunks += 1
    total = time.perf_counter() - t0
    toks = usage["completion_tokens"] if usage and usage.get("completion_tokens") else n_chunks
    ptoks = usage.get("prompt_tokens", 0) if usage else 0
    return ttft if ttft is not None else total, total, toks, ptoks


def run_level(prompts, conc, max_tokens):
    """conc client threads drain the prompt list; returns the level's summary."""
    lock = threading.Lock()
    queue = list(prompts)
    out = []

    def worker():
        while True:
            with lock:
                if not queue:
                    return
                p = queue.pop()
            try:
                r = one_request(p, max_tokens)
            except Exception as e:  # recorded, not fatal: a failed request counts as failed
                r = ("error", str(e))
            with lock:
                out.append(r)

    t0 = time.perf_counter()
    ths = [threading.Thread(target=worker) for _ in range(conc)]
    for t in ths:
        t.start()
    for t in ths:
        t.join()
    wall = time.perf_counter() - t0
    ok = [r for r in out if r[0] != "error"]
    toks = sum(r[2] for r in ok)
    ptoks = sum(r[3] for r in ok)
    tpot = [(r[1] - r[0]) / (r[2] - 1) for r in ok if r[2] > 1]
    return {"concurrency": conc, "requests": len(prompts), "completed": len(ok),
            "errors": [r[1] for r in out if r[0] == "error"][:3], "wall_s": round(wall, 3),
            "output_tok_s": round(toks / wall, 2), "prompt_tokens": ptoks,
            "ttft_ms_median": round(1e3 * statistics.median(r[0] for r in ok), 1) if ok else None,
            "tpot_ms_median": round(1e3 * statistics.median(tpot), 2) if tpot else None}


def prompts_for(n, input_len, tag):
    rng = random.Random("7/" + tag)
    return ["Request %s%d: " % (tag, i) + " ".join(rng.choice(WORDS) for _ in range(input_len))
            for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", action="append", required=True,
                    help="name:binary[:extra,args] (davros configurations)")
    ap.add_argument("--model", required=True)
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=16)
    ap.add_argument("--ctx", type=int, default=1024, help="context per slot")
    ap.add_argument("--levels", default="1,4,16")
    ap.add_argument("--input-len", type=int, default=128, help="prompt words")
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=2)
    ap.add_argument("--per-level", type=int, default=2, help="requests per level = max(min_req, per_level * c)")
    ap.add_argument("--min-req", type=int, default=8)
    ap.add_argument("--wait-log", default="", help="name=N: wait for N 'ready in' lines in its log")
    ap.add_argument("--out", default="bench_win.json")
    a = ap.parse_args()
    servers = []
    for s_ in a.server:
        name, rest = s_.split(":", 1)
        # binary may hold a drive letter (C:\...): extra args follow the last ':' after .exe.
        cut = rest.lower().find(".exe:")
        binary, extra = (rest[:cut + 4], rest[cut + 5:].split(",")) if cut >= 0 else (rest, [])
        servers.append((name, binary, extra))
    waits = dict(w.split("=") for w in a.wait_log.split(";") if "=" in w)
    levels = [int(x) for x in a.levels.split(",")]
    results = []
    for rnd in range(a.rounds):
        order = servers if rnd % 2 == 0 else list(reversed(servers))
        for kind, binary, extra in order:
            logname = "bench_%s_r%d.log" % (kind, rnd)
            log = open(logname, "w")
            p = subprocess.Popen(server_cmd(binary, a.model, a.threads, a.parallel, a.ctx, extra),
                                 stdout=log, stderr=subprocess.STDOUT)
            try:
                if not wait_health():
                    raise SystemExit("%s did not become healthy; see %s" % (kind, logname))
                need = int(waits.get(kind, 0))
                end = time.time() + 1800
                while need and time.time() < end and open(logname, errors="replace").read().count(") ready in") < need:
                    time.sleep(1)
                run_level(prompts_for(1, 16, "warm%s%d" % (kind, rnd)), 1, 4)
                for c in levels:
                    n = max(a.min_req, a.per_level * c)
                    r = run_level(prompts_for(n, a.input_len, "r%dc%d-" % (rnd, c)), c, a.output_len)
                    r.update({"server": kind, "round": rnd})
                    results.append(r)
                    print("[%s r%d c%d] %d/%d ok, %.1f out tok/s, %.0f prompt tok/s, TTFT p50 %s ms, TPOT p50 %s ms"
                          % (kind, rnd, c, r["completed"], r["requests"], r["output_tok_s"],
                             r["prompt_tokens"] / r["wall_s"], r["ttft_ms_median"], r["tpot_ms_median"]), flush=True)
            finally:
                p.terminate()
                try:
                    p.wait(30)
                except subprocess.TimeoutExpired:
                    p.kill()
                log.close()
    with open(a.out, "w") as f:
        json.dump({"args": vars(a), "results": results}, f, indent=1)
    for kind, _, _ in servers:
        for c in levels:
            rs = [r for r in results if r["server"] == kind and r["concurrency"] == c]
            v = [r["output_tok_s"] for r in rs]
            t = [r["ttft_ms_median"] for r in rs if r["ttft_ms_median"] is not None]
            print("%s c%d: output tok/s mean %.1f (%s); TTFT p50 mean %.0f ms (%s)"
                  % (kind, c, statistics.mean(v), ", ".join("%.1f" % x for x in v),
                     statistics.mean(t) if t else -1, ", ".join("%.0f" % x for x in t)))


if __name__ == "__main__":
    main()
