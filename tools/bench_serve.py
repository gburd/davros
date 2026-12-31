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

--prompt-set agent sends multi-turn tool-calling sessions instead
(tools/agent_sessions.py: an editor agent's system prompt, four tools and a
history of 10k-40k tokens, then returning turns that each want one tool
call) to /v1/chat/completions, streamed, greedy, the history replayed with
canonical replies so every engine gets the same requests. Per level it
reports TTFT p50/p99 over the returning turns (a session's first turn, a
cold prefill of its history, apart), decode tok/s, the share of
turns whose first tool call parses to the expected name and arguments, the
prompt tokens each server saw and the share it served from its prefix cache.
--agent-sessions, --agent-turns and --agent-prefix size the set; give
--output-len 256 so a write_file call fits. The client is this script's
agent_turn(), the same for every server: vLLM's chat request function keeps
only delta.content and would drop the tool calls.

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

import agent_sessions   # tools/agent_sessions.py; python puts this file's directory on sys.path


def free_port():
    """A free port below 32768: an ephemeral one (bind to port 0) can go to another process's
    connection before the server binds it. The range is the e2e scripts'."""
    for port in random.sample(range(23000, 32000), 100):
        with socket.socket() as s:
            try:
                s.bind(("127.0.0.1", port))
                return port
            except OSError:
                pass
    raise SystemExit("no free port among 100 drawn from 23000-31999")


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
        # A list of bodies: request i takes entry i mod its length (--extra-body-cycle).
        def body(i):
            if isinstance(extra_body, list):
                return extra_body[i % len(extra_body)]
            return extra_body

        async def one(i, p):
            async with sem:
                inp = erf.RequestFuncInput(prompt=p, api_url=base + "/v1/completions", prompt_len=0,
                                           output_len=output_len, model="m", ignore_eos=True,
                                           extra_body=body(i))
                return await fn(inp, session)
        t0 = time.perf_counter()
        outs = await asyncio.gather(*(one(i, p) for i, p in enumerate(prompts)))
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


async def agent_turn(session, base, messages, tools, output_len, seed, extra_body=None):
    """One streamed /v1/chat/completions request of the agent mode, timed
    from the send. vLLM's chat request function cannot be used: it keeps
    only delta.content, and a tool-call reply carries its tokens in
    delta.tool_calls. TTFT is the first chunk that carries generated text,
    reasoning or a tool call (vLLM's rule, _choice_has_streamed_output).
    Returns a dict with ttft, latency (to the last token chunk), the text,
    the merged calls and the usage, or an error."""
    body = {"model": "m", "messages": messages, "tools": tools, "tool_choice": "auto",
            "max_tokens": output_len, "temperature": 0, "seed": seed, "stream": True,
            "stream_options": {"include_usage": True}}
    body.update(extra_body or {})
    out = {"ttft": None, "latency": None, "text": "", "calls": {}, "usage": {}, "error": None,
           "first": None}
    t0 = time.perf_counter()
    try:
        async with session.post(base + "/v1/chat/completions", json=body) as r:
            if r.status != 200:
                out["error"] = f"HTTP {r.status}: {(await r.text())[:200]}"
                return out
            buf = b""
            async for piece in r.content.iter_any():
                buf += piece
                while b"\n\n" in buf:
                    event, buf = buf.split(b"\n\n", 1)
                    for line in event.decode(errors="replace").splitlines():
                        if not line.startswith("data:") or line[5:].strip() == "[DONE]":
                            continue
                        data = json.loads(line[5:])
                        if data.get("error"):
                            out["error"] = json.dumps(data["error"])[:200]
                        out["usage"] = data.get("usage") or out["usage"]
                        for ch in data.get("choices") or []:
                            d = ch.get("delta") or {}
                            text = d.get("content") or ""
                            if text or d.get("tool_calls") or d.get("reasoning_content"):
                                now = time.perf_counter() - t0
                                if out["ttft"] is None:
                                    # What the first token chunk carried: a server that
                                    # sends a call only once it is complete has a later
                                    # first chunk on a reply that opens with the call.
                                    out["ttft"] = now
                                    out["first"] = ("content" if text else "tool_calls"
                                                    if d.get("tool_calls") else "reasoning")
                                out["latency"] = now
                            out["text"] += text
                            agent_sessions.merge_tool_deltas(out["calls"], d.get("tool_calls"))
    except Exception as e:   # a failed request is a result, not the end of the run
        out["error"] = f"{type(e).__name__}: {e}"[:200]
    if out["ttft"] is None and not out["error"]:
        out["error"] = "no generated output"
    return out


async def run_agent_level(base, sessions, tools, conc, output_len, seed, extra_body=None):
    """The agent mode's level: conc sessions at a time, each sending its
    turns in order with the canonical history (agent_sessions.request_messages),
    so every engine receives the same bytes. From a session's second turn on,
    each prompt starts with the whole previous request (a returning turn).
    Reports TTFT p50/p99 over the returning turns, decode tok/s (completion
    tokens after the first, over the time after the first chunk), and the
    share of turns whose first tool call parses to the expected call
    (agent_sessions.score_call)."""
    import aiohttp
    connector = aiohttp.TCPConnector(limit=conc, limit_per_host=conc, keepalive_timeout=60,
                                     enable_cleanup_closed=True, force_close=False)
    timeout = aiohttp.ClientTimeout(total=6 * 60 * 60)
    turns = []
    sem = asyncio.Semaphore(conc)
    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        async def one(sess):
            async with sem:
                for k, t in enumerate(sess["turns"]):
                    msgs = agent_sessions.request_messages(sess, k)
                    o = await agent_turn(session, base, msgs, tools, output_len, seed, extra_body)
                    calls = [tuple(o["calls"][i]) for i in sorted(o["calls"])]
                    o.update(session=sess["id"], turn=k, expect=t["expect"]["name"],
                             verdict="error" if o["error"] else
                             agent_sessions.score_call(t["expect"], calls, o["text"]),
                             calls=calls)
                    turns.append(o)
        t0 = time.perf_counter()
        await asyncio.gather(*(one(s) for s in sessions))
        wall = time.perf_counter() - t0
    return agent_level_stats(conc, turns, wall)


def agent_level_stats(conc, turns, wall):
    """The agent level's summary from its turns (agent_turn() results with
    session, turn, expect and verdict added). TTFT p50/p99 are over the
    returning turns (turn 1 on), whose prompt starts with the session's
    previous request; a session's first turn prefills its whole history
    (sharing only the system prompt and tools with other sessions) and is
    reported apart, as ttft_first_ms."""
    ok = [o for o in turns if not o["error"]]
    ttft = [o["ttft"] for o in ok if o["turn"] > 0]
    first_ttft = [o["ttft"] for o in ok if o["turn"] == 0]
    decode, completion, prompt, cached = [], 0, [], []
    for o in ok:
        usage = o["usage"]
        n = usage.get("completion_tokens") or 0
        completion += n
        if n > 1 and o["latency"] > o["ttft"]:
            decode.append((n - 1) / (o["latency"] - o["ttft"]))
        prompt.append(usage.get("prompt_tokens") or 0)
        if o["turn"] > 0:
            back = (usage.get("prompt_tokens") or 0,
                    (usage.get("prompt_tokens_details") or {}).get("cached_tokens") or 0)
            cached.append(back)
    verdicts = {}
    for o in turns:
        verdicts[o["verdict"]] = verdicts.get(o["verdict"], 0) + 1
    first = {f: sum(1 for o in ok if o["first"] == f)
             for f in ("content", "tool_calls", "reasoning")}
    keep = ("session", "turn", "expect", "verdict", "ttft", "latency", "first", "usage", "error",
            "calls")
    return {
        "concurrency": conc, "requests": len(turns), "completed": len(ok), "wall_s": wall,
        "output_tok_s": completion / wall if wall else 0.0,
        "request_s": len(ok) / wall if wall else 0.0,
        "ttft_ms": {"mean": 1e3 * statistics.mean(ttft) if ttft else 0,
                    "median": 1e3 * statistics.median(ttft) if ttft else 0,
                    "p99": 1e3 * pct(ttft, 99)},
        "ttft_first_ms": {"median": 1e3 * statistics.median(first_ttft) if first_ttft else 0},
        "decode_tok_s": {"median": statistics.median(decode) if decode else 0,
                         "mean": statistics.mean(decode) if decode else 0},
        "tool_calls_ok_frac": verdicts.get("ok", 0) / len(turns) if turns else 0.0,
        "verdicts": verdicts,
        "prompt_tokens": {"min": min(prompt, default=0), "max": max(prompt, default=0)},
        # The share of the returning turns' prompt tokens the server reported as cached.
        "cached_tokens_frac": (sum(c for _, c in cached) / sum(p for p, _ in cached)
                               if sum(p for p, _ in cached) else None),
        "first_chunk": first,
        "turns": [{k: o[k] for k in keep} | {"text": o["text"][:400]} for o in turns],
        "errors": sorted({o["error"] for o in turns if o["error"]}),
    }


class UtilSampler:
    """Samples device and process utilisation while a level runs, the same way for
    every server, so "how busy did each engine keep the hardware" is compared by one
    external tool rather than by each server's own counters:
      - GPU: `nvidia-smi --query-gpu=utilization.gpu,utilization.memory --format=csv`
        every 100 ms when nvidia-smi exists (NVIDIA only; the share of time a kernel
        ran, as the driver reports it);
      - CPU: the user+system CPU time of the server process and its descendants
        from /proc/<pid>/stat before and after, as cores used over the wall time.
    """

    def __init__(self, pid, gpu):
        self.pid, self.gpu = pid, gpu
        self.samples, self._stop = [], False

    def _cpu_ticks(self):
        # The server and its descendants (davros --isolate-engine runs its device or engine
        # process as a child), utime + stime of each.
        stats = {}
        for d in os.listdir("/proc"):
            if not d.isdigit():
                continue
            try:
                with open(f"/proc/{d}/stat") as f:
                    fields = f.read().rsplit(")", 1)[1].split()
                stats[int(d)] = (int(fields[1]), int(fields[11]) + int(fields[12]))
            except (OSError, IndexError, ValueError):
                continue
        if self.pid not in stats:
            return None
        tree, total, grew = {self.pid}, 0, True
        while grew:
            grew = False
            for p, (ppid, _) in stats.items():
                if ppid in tree and p not in tree:
                    tree.add(p)
                    grew = True
        for p in tree:
            total += stats[p][1]
        return total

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
            "davros_spec_accepted_total", "davros_preemptions_total")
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
                # --isolate-engine's delivery delay, bucket by bucket
                if name == "davros_engine_delivery_seconds_bucket":
                    le = line.split('le="', 1)[1].split('"', 1)[0]
                    out["delivery_le_" + le] = float(line.rsplit(" ", 1)[1])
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


def agent_summary(servers, levels, results):
    """The agent mode's summary table: per server and level, the means over
    rounds of TTFT p50/p99 on returning turns, the first turns' TTFT p50,
    decode tok/s, and the share
    of turns whose tool call parsed to the expected call; with the prompt
    sizes the server reported, the share of the returning turns' prompt
    tokens it served from its cache,
    and which kind of chunk came first (content, or a tool call)."""
    def counts(rs, key):
        total = {}
        for r in rs:
            for k, v in r[key].items():
                total[k] = total.get(k, 0) + v
        return ", ".join(f"{k} {v}" for k, v in sorted(total.items()) if v)

    lines = ["| server | concurrency | turns ok | returning TTFT p50 / p99 ms | first-turn TTFT "
             "p50 ms | decode tok/s p50 | tool calls ok | verdicts | prompt tokens | cached | "
             "first chunk | peak RSS MiB |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, _ in servers:
        for conc in levels:
            rs = [r for r in results if r["server"] == name and r["concurrency"] == conc]
            if not rs:
                continue
            ok = sum(r["completed"] for r in rs)
            sent = sum(r["requests"] for r in rs)
            ttft = (statistics.mean(r["ttft_ms"]["median"] for r in rs),
                    statistics.mean(r["ttft_ms"]["p99"] for r in rs))
            cold = statistics.mean(r["ttft_first_ms"]["median"] for r in rs)
            decode = statistics.mean(r["decode_tok_s"]["median"] for r in rs)
            calls_ok = 100 * statistics.mean(r["tool_calls_ok_frac"] for r in rs)
            prompt = (min(r["prompt_tokens"]["min"] for r in rs),
                      max(r["prompt_tokens"]["max"] for r in rs))
            cached = [r["cached_tokens_frac"] for r in rs if r["cached_tokens_frac"] is not None]
            cached_cell = "%.0f%%" % (100 * statistics.mean(cached)) if cached else "n/a"
            rss = max((r.get("peak_rss_mib") or 0) for r in rs)
            lines.append(f"| {name} | {conc} | {ok}/{sent} | {ttft[0]:.0f} / {ttft[1]:.0f} | "
                         f"{cold:.0f} | {decode:.1f} | {calls_ok:.0f}% | "
                         f"{counts(rs, 'verdicts')} | "
                         f"{prompt[0]}-{prompt[1]} | {cached_cell} | "
                         f"{counts(rs, 'first_chunk')} | {rss:.0f} |")
    return lines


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
    ap.add_argument("--prompt-set", default="random", choices=("random", "code", "agent"),
                    help="random words (default), code-editing prompts whose reply repeats the "
                         "prompt, or agent: multi-turn tool-calling sessions "
                         "(tools/agent_sessions.py)")
    ap.add_argument("--agent-sessions", type=int, default=8, help="agent: sessions per level")
    ap.add_argument("--agent-turns", type=int, default=4, help="agent: returning turns per session")
    ap.add_argument("--agent-prefix", default="10000:40000",
                    help="agent: lo:hi tokens of each session's first request (seeded per session)")
    ap.add_argument("--vllm-args", default="",
                    help="extra vllm serve flags, e.g. \"--no-enable-prefix-caching\"")
    ap.add_argument("--extra-body", default="", help='JSON merged into every request, e.g. \'{"speculative": true}\'')
    ap.add_argument("--extra-body-cycle", default="",
                    help='a JSON list of bodies, request i merging entry i mod its length (mixed '
                         'adapters: \'[{"lora": "a"}, {"lora": "b"}, {}]\'); not with --extra-body')
    ap.add_argument("--prefix-len", type=int, default=0,
                    help="words of one shared system prompt before every prompt (prefix-cache runs)")
    ap.add_argument("--long-len", type=int, default=0,
                    help="words of every 8th random prompt (chat with long pastes; 0: all --input-len)")
    a = ap.parse_args()
    if a.extra_body_cycle and (a.extra_body or a.prompt_set == "agent"):
        ap.error("--extra-body-cycle takes neither --extra-body nor --prompt-set agent")

    os.makedirs(a.out, exist_ok=True)
    erf = load_erf(a.vllm)
    levels = [int(x) for x in a.concurrency.split(",")]
    agent_lo_hi = [int(x) for x in a.agent_prefix.split(":")]
    # name:binary, the name a kind or kind#tag (two of one kind side by side:
    # davros#a and davros#b on one binary give the A/A noise floor).
    servers = [s.split(":", 1) for s in a.server]

    meta = {
        "date_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()), "host": platform.node(),
        "kernel": platform.release(), "python": platform.python_version(),
        "model": os.path.abspath(a.model), "model_sha256_first16MiB": sha256_head(a.model),
        "args": vars(a),
        "client": ("tools/bench_serve.py agent_turn (streamed /v1/chat/completions with tools)"
                   if a.prompt_set == "agent" else
                   "vllm/benchmarks/lib/endpoint_request_func.py (openai backend)"),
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
                    if a.prompt_set == "agent":
                        sessions = agent_sessions.build_sessions(
                            a.agent_sessions, a.agent_turns, *agent_lo_hi, a.seed,
                            f"r{rnd}c{conc}-")
                    elif a.prompt_set == "code":
                        prompts = make_code_prompts(a.requests, a.seed, f"r{rnd}c{conc}-")
                    else:
                        prompts = make_prompts(a.requests, a.input_len, a.seed, f"r{rnd}c{conc}-", prefix,
                                               a.long_len)
                    m0 = scrape_davros(base) if kind.startswith("davros") else {}
                    extra = json.loads(a.extra_body) if a.extra_body else None
                    if a.extra_body_cycle:
                        extra = json.loads(a.extra_body_cycle)
                    with UtilSampler(proc.pid, a.gpu) as us:
                        if a.prompt_set == "agent":
                            r = asyncio.run(run_agent_level(base, sessions, agent_sessions.TOOLS,
                                                            conc, a.output_len, a.seed, extra))
                        else:
                            r = asyncio.run(run_level(erf, kind, base, prompts, conc,
                                                      a.output_len, extra))
                    r["util"] = us.result()
                    if kind.startswith("davros"):
                        m1 = scrape_davros(base)
                        d = {k: m1[k] - m0.get(k, 0.0) for k in m1}
                        w = us.wall
                        if "davros_preemptions_total" in d:
                            r["preemptions"] = int(d["davros_preemptions_total"])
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
                        pre = "delivery_le_"
                        dl = {k[len(pre):]: v for k, v in d.items() if k.startswith(pre)}
                        if dl:
                            r["util"]["davros_delivery_le"] = dl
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
                    tag = f"[{name} r{rnd} c{conc}] {r['completed']}/{r['requests']}"
                    if a.prompt_set == "agent":
                        print(f"{tag} turns, TTFT p50 {r['ttft_ms']['median']:.0f} "
                              f"p99 {r['ttft_ms']['p99']:.0f} ms, "
                              f"decode p50 {r['decode_tok_s']['median']:.1f} tok/s, tool calls ok "
                              f"{100 * r['tool_calls_ok_frac']:.0f}% {r['verdicts']}", flush=True)
                    else:
                        print(f"{tag} ok, {r['output_tok_s']:.1f} tok/s, "
                              f"TTFT p50 {r['ttft_ms']['median']:.0f} ms, "
                              f"TTFT p99 {r['ttft_ms']['p99']:.0f} ms, "
                              f"TPOT p50 {r['tpot_ms']['median']:.1f} ms, "
                              f"preemptions {r.get('preemptions', '-')}", flush=True)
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
    # The agent mode has its own columns; the loop below is the other modes' table.
    if a.prompt_set == "agent":
        lines = agent_summary(servers, levels, results)
    table_servers = [] if a.prompt_set == "agent" else servers
    for name, _ in table_servers:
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
