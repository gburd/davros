#!/usr/bin/env python3
"""Serving benchmark: davros against other OpenAI-compatible servers.

Drives each server with vLLM's own benchmark request functions
(vllm/benchmarks/lib/endpoint_request_func.py, loaded from a vLLM checkout,
no vLLM install needed) so every engine sees the same client, the same
prompts and the same request schedule (ROADMAP Stage 3.0b,
docs/research/vllm-nano-vllm-scope.md 5.3).

For each server and each concurrency level it sends N requests (a fixed
random-word prompt of about --input-len tokens, --output-len tokens with
ignore_eos) and records per request: success, TTFT, inter-token latencies,
end-to-end latency and output tokens. Per level it reports output tok/s,
request/s, mean/median/p99 TTFT, TPOT and ITL, the same summary `vllm bench
serve` prints. Results go to <out>/results.json and <out>/summary.md, with
<out>/meta.json describing host, binaries and model.

Servers are started by this script (pinned with taskset) and stopped after
their runs; their logs go to <out>/<name>.log.

Usage:
  bench_serve.py --vllm ~/src/vllm --model M.gguf --out DIR
      --server davros:./davros --server llama:/path/llama-server
      [--cpus 8-15] [--threads 8] [--parallel 4] [--concurrency 1,4,8]
      [--requests 32] [--input-len 128] [--output-len 128] [--rounds 1]

Needs: python3 with aiohttp, regex, tqdm (e.g. `uvx --with aiohttp --with
regex --with tqdm python tools/bench_serve.py ...`).
"""
import argparse
import asyncio
import hashlib
import importlib.util
import json
import os
import platform
import random
import socket
import statistics
import subprocess
import sys
import time
import urllib.request


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def load_erf(vllm_dir):
    path = os.path.join(vllm_dir, "vllm/benchmarks/lib/endpoint_request_func.py")
    spec = importlib.util.spec_from_file_location("erf", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def server_cmd(kind, binary, model, port, threads, parallel, ctx, gpu=False):
    # gpu: the whole model on the GPU for both (davros --device vulkan,
    # llama-server -ngl 99), so they compare like for like.
    if kind == "davros":
        return [binary, "--model", model, "--server", "--port", str(port), "--threads", str(threads),
                "--parallel", str(parallel), "--queue-size", "1024", "--web-ui", "off", "--metrics",
                "--no-update-check", "--ctx-size", str(ctx)] + (["--device", "vulkan"] if gpu else [])
    if kind == "llama":
        return [binary, "-m", model, "--port", str(port), "-t", str(threads), "-np", str(parallel),
                "-c", str(ctx * parallel), "--host", "127.0.0.1", "--no-webui"] + (["-ngl", "99"] if gpu else [])
    raise SystemExit(f"unknown server kind {kind}")


def wait_health(port, timeout=600):
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def make_prompts(n, input_len, seed, tag=""):
    """n prompts of about input_len tokens. Each (level, round) gets its own
    tag, so no prompt repeats within a run: a repeated prompt measures the
    server's prompt cache (llama-server keeps 16 slots plus --cache-ram of
    old prompts; up to half its prefills were cache hits when one prompt set
    was replayed at every level), not prefill and decode. vllm bench serve's
    random dataset draws fresh prompts the same way."""
    rng = random.Random(f"{seed}/{tag}")
    words = ("the of and to in is that for it as with was on be by at this from or an are not have "
             "lighthouse keeper storm harbour lantern ship wave rock night tide fog bell rope island").split()
    return [f"Request {tag}{i}: " + " ".join(rng.choice(words) for _ in range(input_len)) for i in range(n)]


def pct(xs, p):
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round(p / 100.0 * (len(xs) - 1)))))
    return xs[k]


async def count_tokens(session, kind, base, text):
    """Output tokens when the stream reported no usage (llama-server puts usage on the
    finish chunk, which vLLM's client reads as text). vllm bench serve does the same
    with the model's tokenizer; here the server's own /tokenize is used."""
    body = {"prompt": text, "add_special_tokens": False} if kind == "davros" else {"content": text}
    async with session.post(base + "/tokenize", json=body) as r:
        d = await r.json()
    return len(d.get("tokens", []))


async def run_level(erf, kind, base, prompts, conc, output_len):
    import aiohttp
    fn = erf.async_request_openai_completions
    sem = asyncio.Semaphore(conc)
    # The session vllm bench serve makes (vllm/benchmarks/serve.py make_session):
    # keep-alive with the pool sized to the concurrency. With aiohttp's default
    # pool, reused connections that llama-server had already closed failed with
    # ServerDisconnectedError on 15-25% of requests at concurrency >= 4.
    connector = aiohttp.TCPConnector(limit=conc, limit_per_host=conc, ttl_dns_cache=300,
                                     use_dns_cache=True, keepalive_timeout=60,
                                     enable_cleanup_closed=True, force_close=False)
    timeout = aiohttp.ClientTimeout(total=6 * 60 * 60)
    async with aiohttp.ClientSession(connector=connector, trust_env=True, timeout=timeout) as session:
        async def one(p):
            async with sem:
                inp = erf.RequestFuncInput(prompt=p, api_url=base + "/v1/completions", prompt_len=0,
                                           output_len=output_len, model="m", ignore_eos=True)
                return await fn(inp, session)
        t0 = time.perf_counter()
        outs = await asyncio.gather(*(one(p) for p in prompts))
        wall = time.perf_counter() - t0
        for o in outs:
            if o.success and not o.output_tokens:
                o.output_tokens = await count_tokens(session, kind, base, o.generated_text)
                o.counted = True
    ok = [o for o in outs if o.success]
    tpot = [(o.latency - o.ttft) / (o.output_tokens - 1) for o in ok if o.output_tokens and o.output_tokens > 1]
    itl = [x for o in ok for x in o.itl]
    toks = sum(o.output_tokens or 0 for o in ok)
    return {
        "concurrency": conc, "requests": len(prompts), "completed": len(ok), "wall_s": wall,
        "output_tok_s": toks / wall if wall else 0.0, "request_s": len(ok) / wall if wall else 0.0,
        "ttft_ms": {"mean": 1e3 * statistics.mean([o.ttft for o in ok]) if ok else 0,
                    "median": 1e3 * statistics.median([o.ttft for o in ok]) if ok else 0,
                    "p99": 1e3 * pct([o.ttft for o in ok], 99)},
        "tpot_ms": {"mean": 1e3 * statistics.mean(tpot) if tpot else 0,
                    "median": 1e3 * statistics.median(tpot) if tpot else 0, "p99": 1e3 * pct(tpot, 99)},
        "itl_ms": {"mean": 1e3 * statistics.mean(itl) if itl else 0,
                   "median": 1e3 * statistics.median(itl) if itl else 0, "p99": 1e3 * pct(itl, 99)},
        "output_tokens": sorted({o.output_tokens for o in ok}),
        "output_tokens_from": "tokenize" if any(getattr(o, "counted", False) for o in ok) else "usage",
        # The last lines of a traceback name the exception; the first only say where.
        "errors": sorted({"\n".join((o.error or "").strip().splitlines()[-2:])[:300]
                          for o in outs if not o.success}),
    }


def sha256_head(path, n=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(n))
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--server", action="append", required=True, help="kind:binary (davros|llama)")
    ap.add_argument("--cpus", default="")
    ap.add_argument("--threads", type=int, default=8)
    ap.add_argument("--parallel", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=2048, help="context per slot (llama-server -c is ctx*np)")
    ap.add_argument("--concurrency", default="1,4,8")
    ap.add_argument("--requests", type=int, default=32)
    ap.add_argument("--input-len", type=int, default=128)
    ap.add_argument("--output-len", type=int, default=128)
    ap.add_argument("--rounds", type=int, default=1, help="repeat the whole sweep, servers interleaved")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--gpu", action="store_true", help="model on the GPU for every server (davros --device vulkan, llama -ngl 99)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    erf = load_erf(a.vllm)
    levels = [int(x) for x in a.concurrency.split(",")]
    servers = [s.split(":", 1) for s in a.server]

    meta = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node(),
        "kernel": platform.release(), "python": platform.python_version(),
        "model": os.path.abspath(a.model), "model_sha256_first16MiB": sha256_head(a.model),
        "args": vars(a), "client": "vllm/benchmarks/lib/endpoint_request_func.py (openai backend)",
        "servers": {},
    }
    for kind, binary in servers:
        try:
            v = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30)
            meta["servers"][kind] = {"binary": os.path.abspath(binary),
                                     "version": (v.stdout + v.stderr).strip().splitlines()[:3]}
        except Exception as e:
            meta["servers"][kind] = {"binary": binary, "version": str(e)}
    try:
        meta["lscpu"] = subprocess.run(["lscpu"], capture_output=True, text=True).stdout
        meta["loadavg_start"] = open("/proc/loadavg").read().strip()
    except Exception:
        pass
    if a.gpu:
        try:
            meta["gpu"] = subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version,memory.total,clocks.max.sm",
                                          "--format=csv,noheader"], capture_output=True, text=True).stdout.strip()
        except Exception:
            meta["gpu"] = "unknown (no nvidia-smi)"

    results = []
    for rnd in range(a.rounds):
        order = servers if rnd % 2 == 0 else list(reversed(servers))
        for kind, binary in order:
            port = free_port()
            cmd = server_cmd(kind, binary, a.model, port, a.threads, a.parallel, a.ctx, a.gpu)
            if a.cpus:
                cmd = ["taskset", "-c", a.cpus] + cmd
            log = open(os.path.join(a.out, f"{kind}.log"), "a")
            log.write(f"\n=== round {rnd}: {' '.join(cmd)}\n")
            log.flush()
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                if not wait_health(port):
                    raise SystemExit(f"{kind} did not become healthy; see {kind}.log")
                base = f"http://127.0.0.1:{port}"
                warm = make_prompts(4, a.input_len, a.seed, "warm")
                asyncio.run(run_level(erf, kind, base, warm, 1, 8))   # warm-up
                for conc in levels:
                    # same prompts for every server in a round, new ones per level and round
                    prompts = make_prompts(a.requests, a.input_len, a.seed, f"r{rnd}c{conc}-")
                    r = asyncio.run(run_level(erf, kind, base, prompts, conc, a.output_len))
                    r.update({"server": kind, "round": rnd})
                    results.append(r)
                    print(f"[{kind} r{rnd} c{conc}] {r['completed']}/{r['requests']} ok, "
                          f"{r['output_tok_s']:.1f} tok/s, TTFT p50 {r['ttft_ms']['median']:.0f} ms, "
                          f"TPOT p50 {r['tpot_ms']['median']:.1f} ms", flush=True)
            finally:
                proc.terminate()
                try:
                    proc.wait(timeout=60)
                except subprocess.TimeoutExpired:
                    proc.kill()
                log.close()
    try:
        meta["loadavg_end"] = open("/proc/loadavg").read().strip()
    except Exception:
        pass

    with open(os.path.join(a.out, "results.json"), "w") as f:
        json.dump({"meta": meta, "results": results}, f, indent=1)
    with open(os.path.join(a.out, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    lines = ["| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms |",
             "|---|---|---|---|---|---|---|---|"]
    for kind, _ in servers:
        for conc in levels:
            rs = [r for r in results if r["server"] == kind and r["concurrency"] == conc]
            if not rs:
                continue
            m = lambda key, sub=None: statistics.mean([(r[key][sub] if sub else r[key]) for r in rs])
            sd = statistics.stdev([r["output_tok_s"] for r in rs]) if len(rs) > 1 else 0.0
            lines.append(f"| {kind} | {conc} | {sum(r['completed'] for r in rs)}/{sum(r['requests'] for r in rs)} | "
                         f"{m('output_tok_s'):.1f}{' ± %.1f' % sd if len(rs) > 1 else ''} | {m('request_s'):.2f} | "
                         f"{m('ttft_ms', 'median'):.0f} / {m('ttft_ms', 'p99'):.0f} | "
                         f"{m('tpot_ms', 'median'):.1f} / {m('tpot_ms', 'p99'):.1f} | "
                         f"{m('itl_ms', 'median'):.1f} / {m('itl_ms', 'p99'):.1f} |")
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
