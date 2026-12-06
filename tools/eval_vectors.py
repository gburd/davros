#!/usr/bin/env python3
"""Reference top-logprob vectors from llama.cpp for `davros --eval-vectors`.

Starts llama-server on the model (CPU only), and for every case of
tests/eval/cases.json records what llama.cpp makes of it:

  - the prompt's token ids: a text case through /tokenize as a string prompt
    of /v1/completions is tokenized (add_special, parse_special); a chat
    case rendered by /apply-template (the model's own template) and then
    tokenized the same way, cross-checked against the prompt_tokens that
    /v1/chat/completions reports for the same messages;
  - its greedy continuation (`generate` tokens, temperature 0);
  - the top-k log-probabilities of the next token after chosen positions:
    every `every`-th prompt position (one /completion request with
    n_predict 1 for every prefix, each one token longer than the last, so
    the prompt cache makes each a one-token forward) and every generated
    position. llama.cpp's n_probs are the
    softmax of the raw logits over the whole vocabulary, before sampling.

The fixture goes to --out (tests/eval/<name>.json); its format is
docs/EVAL.md's. Only the standard library is needed.

Usage:
  eval_vectors.py --llama-server /path/llama-server --model M.gguf
      [--out tests/eval/<m>.json] [--family F] [--threads 4] [--top-k 10]
      [--mean-kl 0.01 --max-kl 0.1 --top1 0.9 --outliers 0]
      [--server-arg=--device --server-arg=none]
"""
import argparse
import hashlib
import json
import os
import signal
import socket
import struct
import subprocess
import sys
import time
import urllib.request

FORMAT = "davros-logprob-vectors/1"


def free_port():
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return p


def post(base, path, body, timeout=600):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read())


def get(base, path):
    with urllib.request.urlopen(base + path, timeout=30) as r:
        return json.loads(r.read())


def wait_health(base, proc, timeout=900):
    end = time.time() + timeout
    while time.time() < end:
        if proc.poll() is not None:
            raise SystemExit(f"llama-server exited with {proc.returncode}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as r:
                if r.status == 200:
                    return
        except Exception:
            pass
        time.sleep(0.5)
    raise SystemExit("llama-server did not become healthy")


def sha256_head(path, n=1 << 24):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        h.update(f.read(n))
    return h.hexdigest()


def tokenize(base, text, add_special=True):
    r = post(base, "/tokenize", {"content": text, "add_special": add_special,
                                 "parse_special": True})
    return [t if isinstance(t, int) else t["id"] for t in r["tokens"]]


# chat_template_kwargs for the chat cases (--template-kwargs): what the
# template should see where llama-server's own default differs from the
# template's (Qwen3.5: llama-server sets enable_thinking true; the template,
# transformers, vLLM and davros leave it undefined, which means off).
TEMPLATE_KWARGS = {}


def prompt_ids(base, case):
    """The case's prompt ids as llama-server tokenizes them for its endpoint,
    and 1 when llama-server put a BOS before a chat prompt whose template
    did not write one (it tokenizes the rendered text with add_special;
    vLLM and transformers do not, and neither does davros)."""
    if "text" in case:
        return tokenize(base, case["text"]), 0
    body = {"messages": case["messages"]}
    if TEMPLATE_KWARGS:
        body["chat_template_kwargs"] = TEMPLATE_KWARGS
    rendered = post(base, "/apply-template", body)["prompt"]
    ids = tokenize(base, rendered)
    usage = post(base, "/v1/chat/completions", dict(body, max_tokens=1, temperature=0))["usage"]
    if usage["prompt_tokens"] != len(ids):
        raise SystemExit(f"case {case['name']}: /apply-template + /tokenize gave {len(ids)} ids, "
                         f"/v1/chat/completions counted {usage['prompt_tokens']}")
    # The rendered text comes without the template's leading BOS (llama.cpp
    # strips it and the tokenizer adds it back); a BOS the template never
    # wrote is the one to flag.
    tmpl = get(base, "/props").get("chat_template", "")
    added = len(ids) == len(tokenize(base, rendered, add_special=False)) + 1
    return ids, int(added and "bos_token" not in tmpl)


def top_row(entry, k):
    """[id, lp, ...] of one completion_probabilities entry, most likely first."""
    out = []
    for t in entry["top_logprobs"][:k]:
        out += [t["id"], round(t["logprob"], 5)]
    return out


def completion(base, ids, n_predict, k):
    return post(base, "/completion", {"prompt": ids, "n_predict": n_predict, "n_probs": k,
                                      "temperature": 0, "cache_prompt": True,
                                      "return_tokens": True})


def build_case(base, case, k):
    ids, ref_bos = prompt_ids(base, case)
    n = len(ids)
    rows = []
    # llama-server sends no probabilities for a token whose text ends inside
    # a UTF-8 character (a CJK character's first byte token); such a row is
    # left out, here and in the continuation below. Every prefix is asked
    # for, one token longer than the last, and every `every`-th row is kept:
    # the prompt cache then extends by one token a request, as a decode step
    # does, and a row is the same whichever rows are kept (extending by 4
    # tokens a request moves SmolLM2-135M's rows past position 256 by a mean
    # KL of 0.0017, as far as davros is from llama.cpp).
    every = case.get("every", 1)
    for p in range(0, n - 1):
        probs = completion(base, ids[:p + 1], 1, k).get("completion_probabilities") or []
        if probs and p % every == 0:
            rows.append([p] + top_row(probs[0], k))
    gen = completion(base, ids, case["generate"], k)
    out_ids = gen["tokens"]
    # Each probability row names its token: align them in order.
    i = 0
    for entry in gen.get("completion_probabilities") or []:
        while i < len(out_ids) and out_ids[i] != entry["id"]:
            i += 1
        if i == len(out_ids):
            raise SystemExit(f"case {case['name']}: a probability row matches no generated token")
        rows.append([n - 1 + i] + top_row(entry, k))
        i += 1
    rec = {"name": case["name"]}
    rec.update({key: case[key] for key in ("text", "messages") if key in case})
    if ref_bos:
        rec["reference_bos"] = 1
    # Row r follows tokens[0..pos]: the sequence ends at the last row's token.
    rec.update({"prompt_tokens": n, "tokens": (ids + out_ids)[:rows[-1][0] + 1], "rows": rows})
    return rec


def server_version(binary, commit):
    """--reference-commit, else llama.cpp's commit (the checkout the binary
    was built in), else its --version line."""
    if commit:
        return "commit " + commit
    d = os.path.dirname(os.path.realpath(binary))
    try:
        r = subprocess.run(["git", "-C", d, "rev-parse", "--short=9", "HEAD"], capture_output=True,
                           text=True, timeout=30)
        if r.returncode == 0 and r.stdout.strip():
            return "commit " + r.stdout.strip()
        r = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=60)
        lines = [ln for ln in (r.stdout + r.stderr).splitlines() if ln.startswith("version")]
        return lines[0] if lines else "unknown"
    except (OSError, subprocess.TimeoutExpired):
        return "unknown"


def gguf_architecture(path):
    """general.architecture of a GGUF file (v2/v3, little-endian), read from
    its key-value section; None when it is not there."""
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return None
        version = struct.unpack("<I", f.read(4))[0]
        if version < 2:
            return None
        _n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        sizes = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}

        def read_str():
            n = struct.unpack("<Q", f.read(8))[0]
            return f.read(n).decode("utf-8", "replace")

        def skip(t):
            if t == 8:
                read_str()
            elif t == 9:
                et, n = struct.unpack("<IQ", f.read(12))
                if et == 8:
                    for _ in range(n):
                        read_str()
                else:
                    f.seek(sizes[et] * n, 1)
            else:
                f.seek(sizes[t], 1)

        for _ in range(n_kv):
            key = read_str()
            t = struct.unpack("<I", f.read(4))[0]
            if key == "general.architecture" and t == 8:
                return read_str()
            skip(t)
    return None


# The server this script started and has not stopped yet (stop_on_signal).
SERVER = None


def stop_server(proc):
    """Stops a server this script started: SIGTERM (llama-server stops at
    once), then SIGKILL."""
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
    (a /completion can run for minutes).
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
    ap.add_argument("--llama-server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--family", help="family name (default: the GGUF's general.architecture)")
    ap.add_argument("--out",
                    help="fixture path (default: tests/eval/<model file name, lower case>.json)")
    ap.add_argument("--cases", default=os.path.join(os.path.dirname(__file__), "..", "tests",
                                                    "eval", "cases.json"))
    ap.add_argument("--only", default="", help="comma-separated case names (default: all)")
    ap.add_argument("--top-k", type=int, default=10)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--ctx", type=int, default=2048)
    ap.add_argument("--mean-kl", type=float, default=0.01)
    ap.add_argument("--max-kl", type=float, default=0.1)
    ap.add_argument("--top1", type=float, default=0.9)
    ap.add_argument("--outliers", type=int, default=0,
                    help="rows of largest KL the mean and max checks leave out (0..7)")
    ap.add_argument("--reference-commit", default="",
                    help="llama.cpp commit to record when the build tree is not a git checkout")
    ap.add_argument("--server-arg", action="append", default=[], help="extra llama-server argument")
    ap.add_argument("--template-kwargs", default="",
                    help="JSON object sent as chat_template_kwargs for chat cases, e.g. "
                         "'{\"enable_thinking\": false}' (recorded in the fixture)")
    a = ap.parse_args()
    global TEMPLATE_KWARGS
    TEMPLATE_KWARGS = json.loads(a.template_kwargs) if a.template_kwargs else {}
    stop_on_signal()

    family = a.family or gguf_architecture(a.model)
    if not family:
        raise SystemExit(f"{a.model}: no general.architecture; give --family")
    if not a.out:
        name = os.path.basename(os.path.realpath(a.model))
        a.out = os.path.join(os.path.dirname(a.cases), name[:-5].lower() + ".json")
    cases = json.load(open(a.cases))["cases"]
    if a.only:
        keep = set(a.only.split(","))
        cases = [c for c in cases if c["name"] in keep]
    port = free_port()
    base = f"http://127.0.0.1:{port}"
    cmd = [a.llama_server, "-m", a.model, "--port", str(port), "--host", "127.0.0.1",
           "-t", str(a.threads), "-c", str(a.ctx), "-np", "1", "--no-webui"] + a.server_arg
    log = open(a.out + ".server.log", "w")
    global SERVER
    # llama-server's strftime_now() renders the local day and cannot be told
    # another: run it in UTC and record that day as the fixture's "now", so
    # davros renders the same date (--eval-vectors passes it to the template).
    day = time.strftime("%Y-%m-%d", time.gmtime())
    proc = SERVER = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT,
                                     env=dict(os.environ, TZ="UTC"))
    try:
        wait_health(base, proc)
        vocab = None
        try:
            vocab = get(base, "/v1/models")["data"][0]["meta"]["n_vocab"]
        except (KeyError, IndexError, TypeError):
            pass
        recs = []
        for c in cases:
            t0 = time.time()
            recs.append(build_case(base, c, a.top_k))
            print(f"  {c['name']}: {recs[-1]['prompt_tokens']} prompt tokens, "
                  f"{len(recs[-1]['rows'])} rows, {time.time() - t0:.1f} s", flush=True)
    finally:
        stop_server(proc)
        log.close()
    if not vocab:
        raise SystemExit("llama-server's /v1/models did not report n_vocab")
    if time.strftime("%Y-%m-%d", time.gmtime()) != day:
        raise SystemExit(f"the UTC day changed during the run (it began on {day}), so the chat "
                         "cases may name two days: run it again")
    fix = {
        "format": FORMAT,
        "family": family,
        "model": os.path.basename(os.path.realpath(a.model)),
        "model_sha256_16MiB": sha256_head(a.model),
        "reference": f"llama.cpp llama-server "
                     f"({server_version(a.llama_server, a.reference_commit)}, CPU, "
                     f"{a.threads} threads"
                     + (f", chat_template_kwargs {json.dumps(TEMPLATE_KWARGS)}"
                        if TEMPLATE_KWARGS else "") + ")",
        "vocab": vocab,
        "ctx": a.ctx,
        "now": day,
        "top_k": a.top_k,
        "limits": {"mean_kl": a.mean_kl, "max_kl": a.max_kl, "top1": a.top1,
                   **({"outliers": a.outliers} if a.outliers else {})},
        "cases": recs,
    }
    with open(a.out, "w") as f:
        # One row per line keeps diffs of a regenerated fixture readable.
        f.write(json.dumps({k: v for k, v in fix.items() if k != "cases"}, ensure_ascii=False)[:-1])
        f.write(',"cases":[\n')
        for i, r in enumerate(recs):
            head = {k: v for k, v in r.items() if k != "rows"}
            f.write(json.dumps(head, ensure_ascii=False)[:-1] + ',"rows":[\n')
            f.write(",\n".join(json.dumps(row) for row in r["rows"]))
            f.write("]}" + (",\n" if i + 1 < len(recs) else "\n"))
        f.write("]}\n")
    os.remove(a.out + ".server.log")
    print(f"wrote {a.out}: {sum(len(r['rows']) for r in recs)} rows, "
          f"{os.path.getsize(a.out)} bytes")


if __name__ == "__main__":
    sys.exit(main())
