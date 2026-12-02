#!/usr/bin/env python3
"""Context-frontier speed sweep (ROADMAP 1.9, ds4 section 4.15).

One long document grows interval by interval through one server slot: at
each frontier (1k, 2k, 4k, ... tokens, or every --step tokens) the
request is the previous one plus the next interval of text, so the
server's prompt cache holds the earlier part and only the added interval
is prefilled. Each frontier measures

  - prefill_ms: the time to prefill the added interval (the server's own
    timings: prompt_n and prompt_ms; cache_n checks the earlier part was
    reused), and its tokens/s;
  - decode tok/s at that length: --decode greedy tokens after it
    (ignore_eos), predicted_n / predicted_ms;
  - a fixed greedy probe: a question about a fact planted at the start of
    the document ("the code word is ..."), asked after the whole context
    in a separate request (its prefix is cached too), and whether the
    16-token answer still contains the code word.

The frontiers are --start, then times --mul (or plus --step) while they
fit, then the largest one --max-ctx leaves room for (the model's
maximum, less the probe); the servers get --max-ctx as their context.

The document is generated (deterministic filler sentences with numbered
readings), so its length is unlimited and the same text for every
engine; each server tokenizes it (/tokenize) and the requests send token
ids to /v1/completions (no chat template), so a frontier is the same
token count on both. The timings are the servers' own llama.cpp-style
"timings" objects (davros and llama-server both report them).

Usage:
  frontier.py --model M.gguf --davros ./davros --llama /path/llama-server \
      --out DIR [--max-ctx 32768] [--start 1024] [--mul 2 | --step 2048]
      [--decode 32] [--threads 6] [--cpus 0-5]
  frontier.py --server http://127.0.0.1:8080 --name davros --out DIR --max-ctx 8192

Both servers run with their defaults for one request at a time (davros
without --parallel, llama-server -np 1) and a context of --max-ctx.

Writes DIR/<engine>.csv (one row per frontier) and DIR/frontier.md (both
engines side by side). Standard library only.
"""
import argparse
import csv
import json
import os
import random
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

CODE_WORD = "MAGNOLIA-7341"
PROBE = ("\n\nQuestion: What is the code word given at the very start of this document?\n"
         "Answer: The code word is")
FIELDS = ["engine", "frontier", "added_tokens", "cached_tokens", "prefill_ms", "prefill_tok_s",
          "decode_tokens", "decode_ms", "decode_tok_s", "probe_answer", "probe_ok"]


def document(n_words, seed=0):
    """Deterministic filler text of about n_words words, the code word first."""
    rng = random.Random(seed)
    subj = ("the keeper the harbour master the clerk the historian the pilot "
            "the fisherman").split(" the ")
    verbs = ["wrote down", "counted", "noted", "measured", "reported", "checked"]
    objs = ["the tide", "the wind", "the fog bell", "the lamp", "the ledger", "the boats",
            "the storm"]
    words = [f"The code word is {CODE_WORD}. Remember it.", "\n"]
    n = 10
    i = 0
    while n < n_words:
        i += 1
        s = (f"Entry {i}: {rng.choice(subj).strip()} {rng.choice(verbs)} {rng.choice(objs)} "
             f"at {rng.randrange(1, 13)} o'clock, and the reading was {rng.randrange(100, 999)}.")
        words.append(s)
        n += len(s.split())
    return " ".join(words)


def post(base, path, body, timeout=3600):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def tokenize(base, kind, text):
    if kind == "llama":
        r = post(base, "/tokenize", {"content": text, "add_special": True})
        return r["tokens"]
    return post(base, "/tokenize", {"prompt": text})["tokens"]


def complete(base, prompt_ids, n):
    body = {"model": "m", "prompt": prompt_ids, "max_tokens": n, "temperature": 0, "seed": 0,
            "ignore_eos": True, "cache_prompt": True}
    return post(base, "/v1/completions", body)


PROBE_TOKENS = 16


def frontiers(a, room):
    """--start, then * --mul (or + --step) while it fits, then the largest
    frontier that leaves `room` tokens of the context free (the model's
    max, less the decode or probe that follows)."""
    last = a.max_ctx - room
    out = []
    f = a.start
    while f <= last:
        out.append(f)
        f = f + a.step if a.step else f * a.mul
    if out and out[-1] < last:
        out.append(last)
    return out


def sweep(base, kind, name, a, out, csv_file):
    """One engine's rows. The document's ids come from the server itself,
    so each frontier is that many of its own tokens (BOS included)."""
    # Warm-up on other text (a first request pays for page faults and
    # thread start-up); it leaves nothing the document's prefix can reuse.
    complete(base, tokenize(base, kind, "Warm-up. " * 64), 8)
    doc_ids = tokenize(base, kind, document(a.max_ctx * 2))
    probe_ids = tokenize(base, kind, PROBE)
    if probe_ids and doc_ids and probe_ids[0] == doc_ids[0]:
        probe_ids = probe_ids[1:]   # the BOS a raw-text tokenize puts first
    rows = []
    restored = restore_context(base, kind, a)
    if restored:
        print(f"{name}: restored {restored} tokens of context from {a.state_dir}", flush=True)
    room = max(a.decode, len(probe_ids) + PROBE_TOKENS) + 8
    all_f = frontiers(a, room)
    # "max" in --only names the last frontier (the context less the probe's room).
    only = {all_f[-1] if x == "max" else int(x) for x in a.only.split(",") if x}
    if only - set(all_f):
        raise SystemExit(f"--only {sorted(only - set(all_f))}: not frontiers of this sweep "
                         f"({all_f})")
    for f in all_f:
        if only and f not in only:
            continue
        r = complete(base, doc_ids[:f], a.decode)
        t = r.get("timings", {})
        added = t.get("prompt_n", 0)
        pms = t.get("prompt_ms", 0.0)
        dn, dms = t.get("predicted_n", 0), t.get("predicted_ms", 0.0)
        # The probe: the context up to this frontier, then the question (its
        # prefix is cached by the request above, so only the question runs).
        pr = complete(base, doc_ids[:f] + probe_ids, PROBE_TOKENS)
        ans = pr["choices"][0]["text"]
        rows.append({"engine": name, "frontier": f, "added_tokens": added,
                     "cached_tokens": t.get("cache_n", 0), "prefill_ms": round(pms, 1),
                     "prefill_tok_s": round(added * 1000.0 / pms, 1) if pms > 0 else 0.0,
                     "decode_tokens": dn + 1 if dn else 0, "decode_ms": round(dms, 1),
                     "decode_tok_s": round(dn * 1000.0 / dms, 2) if dms > 0 else 0.0,
                     "probe_answer": ans.strip()[:40], "probe_ok": int(CODE_WORD in ans)})
        out.writerow(rows[-1])
        csv_file.flush()
        # The context up to f, for the next part (the probe's question and
        # the decoded tokens after it are not reused: a prefix match stops
        # at f).
        complete(base, doc_ids[:f], 1)
        save_context(base, kind, a)
        print(f"{name} frontier {f}: +{added} tokens (cache {rows[-1]['cached_tokens']}) prefill "
              f"{rows[-1]['prefill_tok_s']} tok/s, decode {rows[-1]['decode_tok_s']} tok/s, probe "
              f"{'ok' if rows[-1]['probe_ok'] else 'MISS'} ({rows[-1]['probe_answer']!r})",
              flush=True)
    return rows


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def wait_health(base, proc, timeout=900):
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            raise SystemExit(f"server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                if r.status == 200:
                    return
        except (urllib.error.URLError, OSError):
            pass
        time.sleep(0.5)
    raise SystemExit("server did not become healthy")


def state_path(a, kind):
    d = os.path.join(a.state_dir, kind)
    os.makedirs(d, exist_ok=True)
    return d + os.sep


SLOT_FILE = "frontier.slot"


def restore_context(base, kind, a):
    """llama-server: the slot saved by an earlier part (davros reads its
    --kv-disk-dir checkpoints by itself). Returns the tokens restored."""
    if kind != "llama" or not a.state_dir or not os.path.exists(state_path(a, kind) + SLOT_FILE):
        return 0
    r = post(base, "/slots/0?action=restore", {"filename": SLOT_FILE})
    return r.get("n_restored", 0)


def save_context(base, kind, a):
    if kind == "llama" and a.state_dir:
        post(base, "/slots/0?action=save", {"filename": SLOT_FILE})


def server_cmd(kind, binary, a, port):
    if kind == "davros":
        cmd = [binary, "--model", a.model, "--server", "--port", str(port),
               "--threads", str(a.threads), "--ctx-size", str(a.max_ctx), "--web-ui", "off",
               "--no-update-check"]
        if a.state_dir:
            cmd += ["--kv-disk-dir", state_path(a, kind), "--kv-disk-mb", "65536"]
    else:
        cmd = [binary, "-m", a.model, "--port", str(port), "--host", "127.0.0.1",
               "-t", str(a.threads), "-np", "1", "-c", str(a.max_ctx), "--no-webui"] + a.llama_arg
        if a.state_dir:
            cmd += ["--slot-save-path", state_path(a, kind)]
    return (["taskset", "-c", a.cpus] if a.cpus else []) + cmd + a.server_arg


def write_md(out, model):
    by = {}
    for fn in sorted(os.listdir(out)):
        if fn.endswith(".csv"):
            with open(os.path.join(out, fn)) as f:
                for r in csv.DictReader(f):
                    by.setdefault(int(r["frontier"]), {})[r["engine"]] = r
    engines = sorted({e for v in by.values() for e in v})
    with open(os.path.join(out, "frontier.md"), "w") as f:
        f.write(f"model: {model}\n\n| frontier |" + "".join(
            f" {e} prefill tok/s | {e} decode tok/s | {e} probe |" for e in engines) + "\n")
        f.write("|---|" + "---|---|---|" * len(engines) + "\n")
        for fr in sorted(by):
            f.write(f"| {fr} |")
            for e in engines:
                r = by[fr].get(e)
                f.write(" - | - | - |" if not r else
                        f" {r['prefill_tok_s']} | {r['decode_tok_s']} | "
                        f"{'ok' if r['probe_ok'] == '1' else 'miss'} |")
            f.write("\n")


# The server this script started and has not stopped yet (stop_on_signal).
SERVER = None


def stop_server(proc):
    """Stops a server this script started: SIGTERM (davros drains its requests
    in flight, at most 30 s), then SIGKILL."""
    global SERVER
    proc.terminate()
    try:
        proc.wait(timeout=35)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
    if SERVER is proc:
        SERVER = None


def stop_on_signal():
    """SIGTERM/SIGHUP (timeout(1), a closed ssh) stop the server this script
    started, then end the script. The handler stops it itself: a SystemExit
    alone reaches the finally only after the requests in flight return
    (a request can run for minutes).
    Nothing runs on a SIGKILL of the script alone (the OOM killer); the
    server stays in the script's process group, so a caller that kills the
    group, as timeout(1) does, stops it too."""
    def handler(signum, frame):
        if SERVER is not None:
            stop_server(SERVER)
        raise SystemExit(128 + signum)
    for s in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, handler)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--model")
    ap.add_argument("--davros")
    ap.add_argument("--llama")
    ap.add_argument("--llama-arg", action="append", default=[])
    ap.add_argument("--server-arg", action="append", default=[],
                    help="extra argument for every started server")
    ap.add_argument("--server", help="URL of a running server (one slot, cache on)")
    ap.add_argument("--kind", default="davros", choices=("davros", "llama"),
                    help="--server's tokenize API")
    ap.add_argument("--name", default="server")
    ap.add_argument("--max-ctx", type=int, default=8192)
    ap.add_argument("--start", type=int, default=1024)
    ap.add_argument("--mul", type=int, default=2)
    ap.add_argument("--step", type=int, default=0,
                    help="add this many tokens a frontier instead of --mul")
    ap.add_argument("--decode", type=int, default=32)
    ap.add_argument("--only", default="",
                    help="comma-separated frontiers to run, 'max' for the last one (default: all); "
                    "a split run's first frontier prefills from 0, so its prefill time is not an "
                    "interval's: it is recorded and marked cold (cached_tokens 0),")
    ap.add_argument("--state-dir", default="",
                    help="keep each server's context between runs here, so a sweep can be split "
                    "(--only) and a later part starts from the previous part's last frontier: "
                    "davros --kv-disk-dir DIR/davros, llama-server --slot-save-path DIR/llama "
                    "(the slot saved after each frontier, restored at the start)")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--cpus", default="")
    a = ap.parse_args()
    stop_on_signal()
    os.makedirs(a.out, exist_ok=True)
    runs = [(a.kind, a.name, None)] if a.server else []
    runs += [(k, k, getattr(a, k)) for k in ("davros", "llama") if getattr(a, k)]
    if not runs:
        ap.error("give --server or --davros/--llama")
    for kind, name, binary in runs:
        proc = None
        base = a.server
        if binary:
            if not a.model:
                ap.error("--davros/--llama need --model")
            port = free_port()
            base = f"http://127.0.0.1:{port}"
            log = open(os.path.join(a.out, f"{name}.log"), "w")
            global SERVER
            proc = SERVER = subprocess.Popen(server_cmd(kind, binary, a, port), stdout=log,
                                             stderr=subprocess.STDOUT)
        # Rows go out as they are measured, so a run cut short keeps them.
        with open(os.path.join(a.out, f"{name}.csv"), "w", newline="") as csv_file:
            w = csv.DictWriter(csv_file, fieldnames=FIELDS)
            w.writeheader()
            try:
                if proc:
                    wait_health(base, proc)
                sweep(base, kind, name, a, w, csv_file)
            finally:
                if proc:
                    stop_server(proc)
    write_md(a.out, os.path.basename(a.model) if a.model else a.server)
    return 0


if __name__ == "__main__":
    sys.exit(main())
