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
their runs; their logs go to <out>/<name>.log. Kinds: davros and llama run
a binary on the GGUF model; vllm, sglang and trtllm run a Docker image
(the BINARY part is the image) on the Hugging Face checkpoint given with
--hf-model (a local directory, mounted read-only), since those engines do
not take GGUF files. They serve it at its checkpoint precision (BF16 for
SmolLM2), so next to a Q8_0 GGUF they read about twice the weight bytes:
say so when comparing.

Usage:
  bench_serve.py --vllm ~/src/vllm --model M.gguf --out DIR
      --server davros:./davros --server llama:/path/llama-server
      [--cpus 8-15] [--threads 8] [--parallel 4] [--concurrency 1,4,8]
      [--requests 32] [--input-len 128] [--output-len 128] [--rounds 1]
      [--davros-args "--placement data"]

davros reports each device thread's busy share per level (davros_cpu0_busy_frac,
davros_gpu0_busy_frac; the GPU's own clock as davros_gpu_busy_frac).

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
import shutil
import socket
import statistics
import subprocess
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


DOCKER_KINDS = ("vllm", "sglang", "trtllm")


def docker_cmd(kind, image, hf_model, port, parallel, ctx, extra=None):
    """A Docker server on the host network, the checkpoint mounted at /model.
    Each engine gets the same slot count (--parallel) and context per slot;
    extra (--vllm-args) goes after the vLLM flags."""
    base = ["docker", "run", "--rm", "--gpus", "all", "--network", "host", "--ipc", "host",
            "--name", f"bench-{kind}-{port}", "-v", f"{os.path.abspath(hf_model)}:/model:ro"]
    if kind == "vllm":
        return base + [image, "--model", "/model", "--served-model-name", "m", "--port", str(port),
                       "--max-num-seqs", str(parallel), "--max-model-len", str(ctx),
                       "--gpu-memory-utilization", "0.85"] + (extra or [])
    if kind == "sglang":
        return base + [image, "python3", "-m", "sglang.launch_server", "--model-path", "/model",
                       "--served-model-name", "m", "--host", "127.0.0.1", "--port", str(port),
                       "--max-running-requests", str(parallel), "--context-length", str(ctx),
                       "--mem-fraction-static", "0.85"]
    if kind == "trtllm":   # 1.2.x: the PyTorch backend, no engine build step
        return base + [image, "trtllm-serve", "serve", "/model", "--host", "127.0.0.1", "--port", str(port),
                       "--backend", "pytorch", "--max_batch_size", str(parallel), "--max_seq_len", str(ctx),
                       "--kv_cache_free_gpu_memory_fraction", "0.85"]
    raise SystemExit(f"unknown server kind {kind}")


def server_cmd(kind, binary, model, port, threads, parallel, ctx, gpu=False, hf_model=None, extra=None):
    # gpu: the whole model on the GPU for both (davros --device vulkan,
    # llama-server -ngl 99), so they compare like for like.
    if kind in DOCKER_KINDS:
        if not hf_model:
            raise SystemExit(f"--server {kind} needs --hf-model (a local Hugging Face checkpoint)")
        return docker_cmd(kind, binary, hf_model, port, parallel, ctx, extra)
    if kind in ("davros", "davros-cuda"):
        # davros-cuda: the same binary with --device cuda (davros-cuda.so), so one
        # run compares the two GPU modules.
        dev = "cuda" if kind == "davros-cuda" else "vulkan"
        return [binary, "--model", model, "--server", "--port", str(port), "--threads", str(threads),
                "--parallel", str(parallel), "--queue-size", "1024", "--web-ui", "off", "--metrics",
                "--no-update-check", "--ctx-size", str(ctx)] + (["--device", dev] if gpu else []) + (extra or [])
    if kind == "llama":
        cmd = [binary, "-m", model, "--port", str(port), "-t", str(threads), "-np", str(parallel),
               "-c", str(ctx * parallel), "--host", "127.0.0.1", "--no-webui"]
        return cmd + (["-ngl", "99"] if gpu else []) + (extra or [])
    raise SystemExit(f"unknown server kind {kind}")


def wait_health(port, timeout=600, path="/health"):
    end = time.time() + timeout
    while time.time() < end:
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=2) as r:
                if r.status == 200:
                    return True
        except Exception:
            pass
        time.sleep(0.5)
    return False


def make_prompts(n, input_len, seed, tag="", prefix="", long_len=0):
    """n prompts of about input_len tokens. Each (level, round) gets its own
    tag, so no prompt repeats within a run: a repeated prompt measures the
    server's prompt cache (llama-server keeps 16 slots plus --cache-ram of
    old prompts; up to half its prefills were cache hits when one prompt set
    was replayed at every level), not prefill and decode. vllm bench serve's
    random dataset draws fresh prompts the same way. With long_len, every
    8th prompt (the 8th, 16th, ...) has long_len words instead: chat traffic
    with an occasional long paste."""
    rng = random.Random(f"{seed}/{tag}")
    words = ("the of and to in is that for it as with was on be by at this from or an are not have "
             "lighthouse keeper storm harbour lantern ship wave rock night tide fog bell rope island").split()
    return [prefix + f"Request {tag}{i}: " +
            " ".join(rng.choice(words) for _ in range(long_len if long_len and i % 8 == 7 else input_len))
            for i in range(n)]


CODE_SNIPPETS = [
    "def total(items):\n    result = 0\n    for item in items:\n        if item.price > 0:\n"
    "            result += item.price * item.count\n    return result\n",
    "def find(users, name):\n    for user in users:\n        if user.name == name:\n"
    "            return user\n    return None\n",
    "class Stack:\n    def __init__(self):\n        self.items = []\n\n    def push(self, item):\n"
    "        self.items.append(item)\n\n    def pop(self):\n        return self.items.pop()\n",
    "def parse(line):\n    key, value = line.split('=', 1)\n    key = key.strip()\n"
    "    value = value.strip()\n    return key, value\n",
]


def make_code_prompts(n, seed, tag=""):
    """n code-editing prompts (--prompt-set code): a function, then the
    request to write it again with one name changed, so most of the reply
    repeats the prompt (the case prompt-lookup speculation is for). Each
    (level, round) renames to its own word, so no prompt repeats."""
    rng = random.Random(f"{seed}/{tag}")
    names = "alpha beta gamma delta omega sigma kappa lambda theta zeta".split()
    out = []
    for i in range(n):
        code = CODE_SNIPPETS[i % len(CODE_SNIPPETS)]
        new = f"{rng.choice(names)}_{tag.replace('-', '')}{i}"
        out.append(f"# Request {tag}{i}\n{code}\n# The same code with every variable and function "
                   f"name given the prefix {new}_, otherwise unchanged:\n")
    return out


def shared_prefix(n_words, seed):
    """One fixed text of n_words words that every prompt of a run starts with
    (--prefix-len): a system prompt, so a server's prefix cache can reuse its
    KV across requests and slots."""
    rng = random.Random(f"{seed}/prefix")
    words = "you are a helpful careful assistant answer briefly and cite the rule number".split()
    return "System: " + " ".join(f"rule {i}: " + rng.choice(words) for i in range(n_words // 3)) + "\n"


def peak_rss_mib(pid):
    """The process's peak resident memory (VmHWM), MiB, or None."""
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    return round(int(line.split()[1]) / 1024, 1)
    except OSError:
        pass
    return None


def pct(xs, p):
    if not xs:
        return 0.0
    xs = sorted(xs)
    k = min(len(xs) - 1, max(0, int(round(p / 100.0 * (len(xs) - 1)))))
    return xs[k]


async def count_tokens(session, kind, base, text):
    """Output tokens when the stream reported no usage (llama-server puts usage on the
    finish chunk, which vLLM's client reads as text). vllm bench serve does the same
    with the model's tokenizer; here the server's own /tokenize is used (davros and
    vLLM take "prompt", llama-server "content")."""
    body = {"content": text} if kind == "llama" else {"prompt": text, "add_special_tokens": False}
    if kind in ("vllm", "sglang", "trtllm"):
        body["model"] = "m"
    async with session.post(base + "/tokenize", json=body) as r:
        d = await r.json()
    return len(d.get("tokens", []))


async def run_level(erf, kind, base, prompts, conc, output_len, extra_body=None):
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
                                           output_len=output_len, model="m", ignore_eos=True,
                                           extra_body=extra_body)
                return await fn(inp, session)
        t0 = time.perf_counter()
        outs = await asyncio.gather(*(one(p) for p in prompts))
        wall = time.perf_counter() - t0
        # Requests whose token count came from /tokenize (the server sent no
        # usage). Kept here, not on the output: vLLM's RequestFuncOutput is a
        # slots dataclass since November 2026 and takes no new attributes.
        counted = set()
        for i, o in enumerate(outs):
            if o.success and not o.output_tokens:
                o.output_tokens = await count_tokens(session, kind, base, o.generated_text)
                counted.add(i)
    # A request that streamed nothing is not a success, whatever the status
    # (2026-11-13: davros answered streamed requests whose prompt did not fit
    # its context with a 200 and zero tokens).
    for o in outs:
        if o.success and not o.output_tokens:
            o.success = False
            o.error = (o.error or "") + "\nno output tokens"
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
        "output_tokens_from": "tokenize" if counted else "usage",
        # The last lines of a traceback name the exception; the first only say where.
        "errors": sorted({"\n".join((o.error or "").strip().splitlines()[-2:])[:300]
                          for o in outs if not o.success}),
    }


class UtilSampler:
    """Samples device and process utilisation while a level runs, the same way for
    every server, so "how busy did each engine keep the hardware" is compared by one
    external tool rather than by each server's own counters:
      - GPU: `nvidia-smi --query-gpu=utilization.gpu,utilization.memory --format=csv`
        every 100 ms when nvidia-smi exists (NVIDIA only; the share of time a kernel
        ran, as the driver reports it);
      - CPU: the server process's user+system CPU time from /proc/<pid>/stat before and
        after, as cores used over the wall time.
    """

    def __init__(self, pid, gpu):
        self.pid, self.gpu = pid, gpu
        self.samples, self._stop = [], False

    def _cpu_ticks(self):
        try:
            with open(f"/proc/{self.pid}/stat") as f:
                fields = f.read().rsplit(")", 1)[1].split()
            return int(fields[11]) + int(fields[12])   # utime + stime
        except (OSError, IndexError, ValueError):
            return None

    def _gpu_loop(self):
        while not self._stop:
            try:
                out = subprocess.run(["nvidia-smi", "--query-gpu=utilization.gpu,utilization.memory",
                                      "--format=csv,noheader,nounits"], capture_output=True, text=True,
                                     timeout=5).stdout.strip().splitlines()
                if out:
                    g, m = (float(x) for x in out[0].split(","))
                    self.samples.append((g, m))
            except (OSError, ValueError, subprocess.SubprocessError):
                return
            time.sleep(0.1)

    def __enter__(self):
        import threading
        self.t0, self.c0 = time.perf_counter(), self._cpu_ticks()
        self.thread = None
        if self.gpu and shutil.which("nvidia-smi"):
            self.thread = threading.Thread(target=self._gpu_loop, daemon=True)
            self.thread.start()
        return self

    def __exit__(self, *exc):
        self._stop = True
        if self.thread:
            self.thread.join(timeout=10)
        self.wall, c1 = time.perf_counter() - self.t0, self._cpu_ticks()
        hz = os.sysconf("SC_CLK_TCK")
        self.cpu_cores = ((c1 - self.c0) / hz / self.wall) if (self.c0 is not None and c1 is not None
                                                             and self.wall > 0) else None

    def result(self):
        r = {"cpu_cores_used": round(self.cpu_cores, 2) if self.cpu_cores is not None else None}
        if self.samples:
            r["gpu_util_pct_mean"] = round(statistics.mean(s[0] for s in self.samples), 1)
            r["gpu_mem_util_pct_mean"] = round(statistics.mean(s[1] for s in self.samples), 1)
            r["gpu_samples"] = len(self.samples)
        return r


def scrape_davros(base):
    """davros's own device counters (/metrics), for the before/after difference of a
    level: device busy seconds, idle-with-work seconds, GPU busy seconds."""
    import urllib.request
    want = ("davros_device_busy_seconds_total", "davros_device_idle_with_work_seconds_total",
            "davros_gpu_busy_seconds_total", "davros_simd_pool_dispatch_seconds_total",
            "davros_simd_pool_barrier_seconds_total", "davros_gpu_step_gap_seconds_sum",
            "davros_gpu_step_gap_seconds_count", "davros_spec_proposed_total",
            "davros_spec_accepted_total")
    out = {}
    try:
        with urllib.request.urlopen(base + "/metrics", timeout=10) as r:
            for line in r.read().decode().splitlines():
                name = line.split("{", 1)[0].split(" ", 1)[0]
                if name in want:
                    out[name] = out.get(name, 0.0) + float(line.rsplit(" ", 1)[1])
                # each device's own busy time: the device threads (cpu0,
                # gpu0) and, with a split or data mode, each part's
                # (the CPU's forward pass, the GPU's command buffers)
                if name in ("davros_device_busy_seconds_total", "davros_part_busy_seconds_total") and \
                        'device="' in line:
                    dev = line.split('device="', 1)[1].split('"', 1)[0]
                    what = "busy" if name.startswith("davros_device") else "part"
                    out["davros_%s_%s_seconds_total" % (dev, what)] = float(line.rsplit(" ", 1)[1])
    except (OSError, ValueError):
        pass
    return out


def sha256_head(path, n=1 << 24):
    # A Hugging Face directory: hash its first weights file.
    if os.path.isdir(path):
        files = sorted(f for f in os.listdir(path) if f.endswith(".safetensors"))
        path = os.path.join(path, files[0]) if files else os.path.join(path, "config.json")
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(n))
    return h.hexdigest()


def util_cell(rs):
    """Mean of each utilisation figure over the rounds, as a short cell."""
    keys = [("gpu_util_pct_mean", "gpu %.0f%%", 1), ("cpu_cores_used", "cpu %.1f cores", 1),
            ("davros_gpu_busy_frac", "gpu-busy %.0f%%", 100), ("davros_cpu0_busy_frac", "cpu0 %.0f%%", 100),
            ("davros_gpu0_busy_frac", "gpu0 thread %.0f%%", 100),
            ("davros_cpu0_part_frac", "cpu part %.0f%%", 100), ("davros_gpu0_part_frac", "gpu part %.0f%%", 100),
            ("davros_idle_with_work_frac", "idle-w/work %.1f%%", 100), ("davros_gpu_step_gap_ms_mean", "gap %.2f ms", 1),
            ("davros_simd_barrier_frac", "barrier %.0f%%", 100),
            ("davros_spec_accept_frac", "drafts kept %.0f%%", 100),
            ("davros_spec_accepted_per_tok", "draft tokens %.0f%%", 100)]
    parts = []
    for k, fmt, scale in keys:
        vals = [r.get("util", {}).get(k) for r in rs]
        vals = [v for v in vals if v is not None]
        if vals:
            parts.append(fmt % (statistics.mean(vals) * scale))
    return ", ".join(parts)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vllm", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--server", action="append", required=True,
                    help="kind:binary (davros|davros-cuda|llama|vllm|sglang|trtllm); kind#tag:binary "
                         "names a second server of one kind (davros#a, davros#b: an A/A run)")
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
    ap.add_argument("--hf-model", default="", help="Hugging Face checkpoint directory for the vllm/sglang/trtllm kinds")
    ap.add_argument("--davros-args", default="", help="extra davros flags, e.g. \"--placement data\"")
    ap.add_argument("--llama-args", default="",
                    help="extra llama-server flags, e.g. \"-dev Vulkan1 --n-cpu-moe 30\"")
    ap.add_argument("--prompt-set", default="random", choices=("random", "code"),
                    help="random words (default) or code-editing prompts whose reply repeats the prompt")
    ap.add_argument("--vllm-args", default="",
                    help="extra vllm serve flags, e.g. \"--no-enable-prefix-caching\"")
    ap.add_argument("--extra-body", default="", help='JSON merged into every request, e.g. \'{"speculative": true}\'')
    ap.add_argument("--prefix-len", type=int, default=0,
                    help="words of one shared system prompt before every prompt (prefix-cache runs)")
    ap.add_argument("--long-len", type=int, default=0,
                    help="words of every 8th random prompt (chat with long pastes; 0: all --input-len)")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    erf = load_erf(a.vllm)
    levels = [int(x) for x in a.concurrency.split(",")]
    # name:binary, the name a kind or kind#tag (two of one kind side by side:
    # davros#a and davros#b on one binary give the A/A noise floor).
    servers = [s.split(":", 1) for s in a.server]

    meta = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node(),
        "kernel": platform.release(), "python": platform.python_version(),
        "model": os.path.abspath(a.model), "model_sha256_first16MiB": sha256_head(a.model),
        "args": vars(a), "client": "vllm/benchmarks/lib/endpoint_request_func.py (openai backend)",
        "servers": {},
    }
    for name, binary in servers:
        kind = name.split("#", 1)[0]
        try:
            if kind in DOCKER_KINDS:
                v = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}} {{.Created}}", binary],
                                   capture_output=True, text=True, timeout=30)
                meta["servers"][name] = {"image": binary, "version": v.stdout.strip().splitlines()[:1],
                                         "hf_model": os.path.abspath(a.hf_model) if a.hf_model else ""}
                continue
            v = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=30)
            meta["servers"][name] = {"binary": os.path.abspath(binary),
                                     "version": (v.stdout + v.stderr).strip().splitlines()[:3]}
        except Exception as e:
            meta["servers"][name] = {"binary": binary, "version": str(e)}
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
        for name, binary in order:
            kind = name.split("#", 1)[0]
            port = free_port()
            cmd = server_cmd(kind, binary, a.model, port, a.threads, a.parallel, a.ctx, a.gpu, a.hf_model,
                             a.davros_args.split() if kind.startswith("davros") else
                             a.llama_args.split() if kind == "llama" else
                             a.vllm_args.split() if kind == "vllm" else None)
            if a.cpus and kind not in DOCKER_KINDS:
                cmd = ["taskset", "-c", a.cpus] + cmd
            log = open(os.path.join(a.out, f"{name}.log"), "a")
            log.write(f"\n=== round {rnd}: {' '.join(cmd)}\n")
            log.flush()
            proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
            try:
                # Docker engines load, compile and capture CUDA graphs first.
                if not wait_health(port, timeout=1800 if kind in DOCKER_KINDS else 600):
                    raise SystemExit(f"{name} did not become healthy; see {name}.log")
                base = f"http://127.0.0.1:{port}"
                prefix = shared_prefix(a.prefix_len, a.seed) if a.prefix_len else ""
                warm = make_prompts(4, a.input_len, a.seed, "warm")
                asyncio.run(run_level(erf, kind, base, warm, 1, 8))   # warm-up
                for conc in levels:
                    # same prompts for every server in a round, new ones per level and round
                    if a.prompt_set == "code":
                        prompts = make_code_prompts(a.requests, a.seed, f"r{rnd}c{conc}-")
                    else:
                        prompts = make_prompts(a.requests, a.input_len, a.seed, f"r{rnd}c{conc}-", prefix,
                                               a.long_len)
                    m0 = scrape_davros(base) if kind.startswith("davros") else {}
                    with UtilSampler(proc.pid, a.gpu) as us:
                        r = asyncio.run(run_level(erf, kind, base, prompts, conc, a.output_len,
                                                  json.loads(a.extra_body) if a.extra_body else None))
                    r["util"] = us.result()
                    if kind.startswith("davros"):
                        m1 = scrape_davros(base)
                        d = {k: m1[k] - m0.get(k, 0.0) for k in m1}
                        w = us.wall
                        if "davros_device_busy_seconds_total" in d:
                            r["util"]["davros_device_busy_frac"] = round(d["davros_device_busy_seconds_total"] / w, 3)
                        for dev in ("cpu0", "gpu0"):
                            for what in ("busy", "part"):
                                k = "davros_%s_%s_seconds_total" % (dev, what)
                                if k in d:
                                    r["util"]["davros_%s_%s_frac" % (dev, what)] = round(d[k] / w, 3)
                        if d.get("davros_spec_proposed_total"):
                            r["util"]["davros_spec_accept_frac"] = round(
                                d["davros_spec_accepted_total"] / d["davros_spec_proposed_total"], 3)
                            r["util"]["davros_spec_accepted_per_tok"] = round(
                                d["davros_spec_accepted_total"] / max(1, r["output_tok_s"] * r["wall_s"]), 3)
                        if "davros_gpu_busy_seconds_total" in d:
                            r["util"]["davros_gpu_busy_frac"] = round(d["davros_gpu_busy_seconds_total"] / w, 3)
                        if "davros_device_idle_with_work_seconds_total" in d:
                            r["util"]["davros_idle_with_work_frac"] = round(
                                d["davros_device_idle_with_work_seconds_total"] / w, 4)
                        if d.get("davros_gpu_step_gap_seconds_count"):
                            r["util"]["davros_gpu_step_gap_ms_mean"] = round(
                                1e3 * d["davros_gpu_step_gap_seconds_sum"] / d["davros_gpu_step_gap_seconds_count"], 3)
                        if d.get("davros_simd_pool_dispatch_seconds_total"):
                            r["util"]["davros_simd_barrier_frac"] = round(
                                d["davros_simd_pool_barrier_seconds_total"] / d["davros_simd_pool_dispatch_seconds_total"], 3)
                    r.update({"server": name, "round": rnd, "peak_rss_mib": peak_rss_mib(proc.pid)})
                    results.append(r)
                    print(f"[{name} r{rnd} c{conc}] {r['completed']}/{r['requests']} ok, "
                          f"{r['output_tok_s']:.1f} tok/s, TTFT p50 {r['ttft_ms']['median']:.0f} ms, "
                          f"TPOT p50 {r['tpot_ms']['median']:.1f} ms", flush=True)
            finally:
                if kind in DOCKER_KINDS:   # the client process does not own the container
                    subprocess.run(["docker", "stop", "-t", "30", f"bench-{kind}-{port}"],
                                   capture_output=True, timeout=120)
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
    lines = ["| server | concurrency | ok | output tok/s | req/s | TTFT p50 / p99 ms | TPOT p50 / p99 ms | ITL p50 / p99 ms | peak RSS MiB | util |",
             "|---|---|---|---|---|---|---|---|---|---|"]
    for name, _ in servers:
        for conc in levels:
            rs = [r for r in results if r["server"] == name and r["concurrency"] == conc]
            if not rs:
                continue
            def m(key, sub=None, rs=rs):
                return statistics.mean([(r[key][sub] if sub else r[key]) for r in rs])
            sd = statistics.stdev([r["output_tok_s"] for r in rs]) if len(rs) > 1 else 0.0
            lines.append(f"| {name} | {conc} | {sum(r['completed'] for r in rs)}/{sum(r['requests'] for r in rs)} | "
                         f"{m('output_tok_s'):.1f}{' ± %.1f' % sd if len(rs) > 1 else ''} | {m('request_s'):.2f} | "
                         f"{m('ttft_ms', 'median'):.0f} / {m('ttft_ms', 'p99'):.0f} | "
                         f"{m('tpot_ms', 'median'):.1f} / {m('tpot_ms', 'p99'):.1f} | "
                         f"{m('itl_ms', 'median'):.1f} / {m('itl_ms', 'p99'):.1f} | "
                         f"{max((r.get('peak_rss_mib') or 0) for r in rs):.0f} | {util_cell(rs)} |")
    with open(os.path.join(a.out, "summary.md"), "w") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
