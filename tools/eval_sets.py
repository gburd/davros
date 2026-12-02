#!/usr/bin/env python3
"""Question-set evaluation against an OpenAI-compatible server (ROADMAP 1.8).

Runs a fixed question set (tests/eval/sets/<name>.jsonl) through a server's
/v1/chat/completions, greedy (temperature 0, seed 0), grades each answer
automatically and writes a trace: one JSON line per question with the
prompt, the raw answer, what was extracted from it, and whether it was
right, then a summary line. The same file and prompts go to every engine,
so a davros score and a llama.cpp score on one model compare directly.

Sets (see tests/eval/sets/README.md for their sources and licences):
  mmlu-100    multiple choice (A-D), 100 questions over 57 subjects; graded
              by the letter that opens the answer's first line ("Answer: X",
              "(X)", a lone letter), else the first "answer is X" anywhere;
              anything else counts wrong (as unparsed).
  gsm8k-100   grade-school maths with a final number; graded by the last
              number in the answer against the reference's "#### N".

Servers: --server URL runs against one already up; or --davros BIN /
--llama BIN with --model M.gguf starts it (pinned with --cpus, stopped
afterwards). Several --davros/--llama runs go one after the other.

Usage:
  eval_sets.py --set mmlu-100 --set gsm8k-100 --model M.gguf --davros ./davros \
      --llama /path/llama-server --out DIR [--threads 6] [--cpus 0-5] [--parallel 4]
  eval_sets.py --set mmlu-100 --server http://127.0.0.1:8080 --out DIR
  eval_sets.py --regrade DIR/davros-mmlu-100.jsonl
  eval_sets.py --compare DIR/davros-gsm8k-100.jsonl DIR/llama-gsm8k-100.jsonl

Writes DIR/<engine>-<set>.jsonl (traces) and DIR/summary.md; --compare prints
two traces' discordant questions and the exact McNemar p-value. Standard
library only.
"""
import argparse
import concurrent.futures
import json
import math
import os
import re
import signal
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.request

SETS_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "tests", "eval", "sets")

MMLU_SYSTEM = "You are a careful expert. Answer multiple-choice questions."
MMLU_TEMPLATE = ("The following is a multiple choice question about {subject}.\n\n{question}\n\n"
                 "A. {A}\nB. {B}\nC. {C}\nD. {D}\n\n"
                 "Reply with the letter of the correct answer on the first line, as \"Answer: X\".")
GSM_SYSTEM = "You are a careful maths tutor."
GSM_TEMPLATE = ("Solve the problem. Work it out step by step, then give the final answer on its "
                "own last line as \"#### <number>\".\n\n{question}")
MAX_TOKENS = {"mmlu": 16, "gsm8k": 384}


def load_set(name):
    path = os.path.join(SETS_DIR, name + ".jsonl")
    with open(path) as f:
        items = [json.loads(line) for line in f if line.strip()]
    kind = name.split("-")[0]
    if kind not in MAX_TOKENS:
        raise SystemExit(f"unknown set kind {kind} (from {name})")
    return kind, items


def messages_for(kind, item):
    if kind == "mmlu":
        c = item["choices"]
        text = MMLU_TEMPLATE.format(subject=item["subject"].replace("_", " "),
                                    question=item["question"], A=c[0], B=c[1], C=c[2], D=c[3])
        return [{"role": "system", "content": MMLU_SYSTEM}, {"role": "user", "content": text}]
    return [{"role": "system", "content": GSM_SYSTEM},
            {"role": "user", "content": GSM_TEMPLATE.format(question=item["question"])}]


# The letter opening the first line: "Answer: C", "(C)", "C.", "C". A capital
# followed by a space opens a sentence ("A good answer would be C"), not a
# choice, unless "Answer:" or a bracket says it is one.
MMLU_RE = re.compile(r"^\s*(?:\*\*)?(?:(?:answer\s*[:\-]?\s*(?:\*\*)?\(?([ABCD])\)?"
                     r"(?:[.):\s*]|$))|(?:\(([ABCD])\))|(?:([ABCD])(?:[.):*]|$)))", re.I)
# "The correct answer is C", "the answer is (B)": anywhere in the answer.
MMLU_LATE_RE = re.compile(r"answer\s+is\s*[:\-]?\s*\(?\*{0,2}([ABCD])\b", re.I)
NUM_RE = re.compile(r"-?\d[\d,]*(?:\.\d+)?")


def grade(kind, item, answer):
    """(extracted, correct) for one answer."""
    if kind == "mmlu":
        first = next((ln for ln in answer.splitlines() if ln.strip()), "")
        m = MMLU_RE.match(first) or MMLU_LATE_RE.search(answer)
        got = next(g for g in m.groups() if g).upper() if m else None
        return got, got == "ABCD"[item["answer"]]
    marked = re.findall(r"####\s*\$?\s*(" + NUM_RE.pattern + ")", answer)
    nums = marked or NUM_RE.findall(answer)
    if not nums:
        return None, False
    got = nums[-1].replace(",", "").rstrip(".")
    try:
        ok = abs(float(got) - float(item["answer"])) < 1e-6
    except ValueError:
        ok = False
    return got, ok


def ask(base, kind, item, key=None):
    body = {"model": "m", "messages": messages_for(kind, item), "max_tokens": MAX_TOKENS[kind],
            "temperature": 0, "seed": 0}
    headers = {"Content-Type": "application/json"}
    if key:
        headers["Authorization"] = "Bearer " + key
    req = urllib.request.Request(base + "/v1/chat/completions", data=json.dumps(body).encode(),
                                 headers=headers)
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=1800) as r:
        d = json.loads(r.read())
    msg = d["choices"][0]["message"]
    return ((msg.get("content") or ""), d["choices"][0].get("finish_reason"), d.get("usage", {}),
            time.time() - t0)


def run_set(base, name, out_path, parallel, key=None, part=""):
    kind, items = load_set(name)
    if part:   # "i/n": the i-th of n equal slices, so a long set runs in several holds
        i, n = (int(x) for x in part.split("/"))
        items = items[len(items) * (i - 1) // n: len(items) * i // n]

    def one(i):
        item = items[i]
        try:
            answer, finish, usage, secs = ask(base, kind, item, key)
        except (urllib.error.URLError, OSError, KeyError, ValueError) as e:
            return {"id": item["id"], "error": str(e), "correct": False}
        got, ok = grade(kind, item, answer)
        return {"id": item["id"], "answer": answer, "extracted": got, "reference": item["answer"],
                "correct": ok, "finish_reason": finish,
                "completion_tokens": usage.get("completion_tokens"), "seconds": round(secs, 3)}

    t0 = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=parallel) as ex:
        recs = list(ex.map(one, range(len(items))))
    n_ok = sum(r["correct"] for r in recs)
    n_err = sum("error" in r for r in recs)
    n_none = sum(r.get("extracted") is None and "error" not in r for r in recs)
    summary = {"summary": True, "set": name, "items": len(items), "correct": n_ok,
               "accuracy": round(n_ok / len(items), 4), "unparsed": n_none, "errors": n_err,
               "seconds": round(time.time() - t0, 1)}
    with open(out_path, "w") as f:
        for r in recs:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.write(json.dumps(summary) + "\n")
    return summary


def regrade(path):
    """Grades a trace again with the current extraction rules."""
    name = None
    recs = []
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("summary"):
                name = r["set"]
            else:
                recs.append(r)
    kind, items = load_set(name)
    by_id = {it["id"]: it for it in items}
    n_ok = 0
    for r in recs:
        if "answer" in r:
            r["extracted"], r["correct"] = grade(kind, by_id[r["id"]], r["answer"])
        n_ok += r["correct"]
    print(f"{path}: {name} {n_ok}/{len(recs)}")


def read_trace(path):
    """(set name, {id: record}) of a trace."""
    name, recs = None, {}
    with open(path) as f:
        for line in f:
            r = json.loads(line)
            if r.get("summary"):
                name = r["set"]
            else:
                recs[r["id"]] = r
    return name, recs


def mcnemar_p(b, c):
    """Exact two-sided McNemar p-value for b and c discordant pairs: twice the
    smaller binomial(b + c, 1/2) tail, at most 1."""
    n, k = b + c, min(b, c)
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def compare(path_a, path_b):
    """Two engines' traces of one set, question by question: the scores, the
    answers with the same text, the questions only one got right, and the
    exact McNemar p-value of that difference."""
    name_a, a = read_trace(path_a)
    name_b, b = read_trace(path_b)
    if name_a != name_b or set(a) != set(b):
        raise SystemExit(f"{path_a} and {path_b} are not traces of the same questions")
    ids = sorted(a)
    same = sum(a[i].get("answer") == b[i].get("answer") for i in ids)
    only_a = sum(a[i]["correct"] and not b[i]["correct"] for i in ids)
    only_b = sum(b[i]["correct"] and not a[i]["correct"] for i in ids)
    print(f"{name_a}: {sum(a[i]['correct'] for i in ids)} vs {sum(b[i]['correct'] for i in ids)} "
          f"of {len(ids)}; same answer text {same}; only the first right {only_a}, only the second "
          f"{only_b}; exact McNemar p {mcnemar_p(only_a, only_b):.3g}")


def merge_parts(out):
    """<engine>-<set>.part<i>of<n>.jsonl, all n of them, into <engine>-<set>.jsonl."""
    groups = {}
    for fn in os.listdir(out):
        m = re.match(r"(.+)\.part(\d+)of(\d+)\.jsonl$", fn)
        if m:
            groups.setdefault((m.group(1), int(m.group(3))), {})[int(m.group(2))] = fn
    for (stem, n), parts in groups.items():
        if sorted(parts) != list(range(1, n + 1)):
            print(f"{stem}: parts {sorted(parts)} of {n}, not merged")
            continue
        recs, secs, name = [], 0.0, None
        for i in range(1, n + 1):
            with open(os.path.join(out, parts[i])) as f:
                for line in f:
                    r = json.loads(line)
                    if r.get("summary"):
                        secs += r["seconds"]
                        name = r["set"]
                    else:
                        recs.append(r)
        n_ok = sum(r["correct"] for r in recs)
        summary = {"summary": True, "set": name, "items": len(recs), "correct": n_ok,
                   "accuracy": round(n_ok / len(recs), 4),
                   "unparsed": sum(r.get("extracted") is None and "error" not in r for r in recs),
                   "errors": sum("error" in r for r in recs), "seconds": round(secs, 1), "parts": n}
        with open(os.path.join(out, stem + ".jsonl"), "w") as f:
            for r in recs:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.write(json.dumps(summary) + "\n")
        print(f"{stem}: {n_ok}/{len(recs)} from {n} parts")


def write_summary(out, model):
    """summary.md from the summary line of every trace in out, so runs of
    one engine at a time add up to one table."""
    rows = []
    for fn in sorted(os.listdir(out)):
        if not fn.endswith(".jsonl") or ".part" in fn:
            continue
        with open(os.path.join(out, fn)) as f:
            last = None
            for line in f:
                last = line
        s = json.loads(last) if last else {}
        if s.get("summary"):
            rows.append((fn[: -len(s["set"]) - 7], s))
    with open(os.path.join(out, "summary.md"), "w") as f:
        f.write(f"model: {model}\n\n")
        f.write("| engine | set | correct | accuracy | unparsed | errors | seconds |\n"
                "|---|---|---|---|---|---|---|\n")
        for engine, s in rows:
            f.write(f"| {engine} | {s['set']} | {s['correct']}/{s['items']} | "
                    f"{s['accuracy'] * 100:.1f}% | {s['unparsed']} | {s['errors']} | "
                    f"{s['seconds']} |\n")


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


def start(kind, binary, model, port, a):
    """The server's command, pinned with taskset when --cpus is given."""
    if kind == "davros":
        cmd = [binary, "--model", model, "--server", "--port", str(port),
               "--threads", str(a.threads), "--parallel", str(a.parallel), "--ctx-size", str(a.ctx),
               "--web-ui", "off", "--no-update-check"]
    else:
        cmd = [binary, "-m", model, "--port", str(port), "--host", "127.0.0.1",
               "-t", str(a.threads), "-np", str(a.parallel), "-c", str(a.ctx * a.parallel),
               "--no-webui"] + a.llama_arg
    if a.cpus:
        cmd = ["taskset", "-c", a.cpus] + cmd
    return cmd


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
    (ThreadPoolExecutor waits for them), which can take minutes.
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
    ap.add_argument("--set", action="append", default=[], help="mmlu-100, gsm8k-100 (repeatable)")
    ap.add_argument("--out", help="output directory")
    ap.add_argument("--server", help="URL of a running OpenAI-compatible server")
    ap.add_argument("--api-key")
    ap.add_argument("--model", help="GGUF model for --davros / --llama")
    ap.add_argument("--davros", help="davros binary to start")
    ap.add_argument("--llama", help="llama-server binary to start")
    ap.add_argument("--llama-arg", action="append", default=[], help="extra llama-server argument")
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--cpus", default="", help="taskset CPU list for the servers")
    ap.add_argument("--parallel", type=int, default=4, help="requests in flight (and server slots)")
    ap.add_argument("--ctx", type=int, default=2048, help="context per slot")
    ap.add_argument("--part", default="", help="i/n: run the i-th of n slices of each set (trace "
                    "<engine>-<set>.part<i>of<n>.jsonl; --merge joins them)")
    ap.add_argument("--merge", action="store_true",
                    help="join each engine's part traces in --out into one")
    ap.add_argument("--regrade", help="grade a trace again and print its score")
    ap.add_argument("--compare", nargs=2, metavar=("A", "B"),
                    help="two traces of one set: the questions they disagree on and McNemar's p")
    a = ap.parse_args()
    stop_on_signal()
    if a.regrade:
        regrade(a.regrade)
        return 0
    if a.compare:
        compare(*a.compare)
        return 0
    if a.merge:
        merge_parts(a.out)
        write_summary(a.out, os.path.basename(a.model) if a.model else "")
        return 0
    if not a.set or not a.out:
        ap.error("--set and --out are required")
    os.makedirs(a.out, exist_ok=True)
    runs = []
    if a.server:
        runs.append(("server", None))
    for kind in ("davros", "llama"):
        if getattr(a, kind):
            if not a.model:
                ap.error(f"--{kind} needs --model")
            runs.append((kind, getattr(a, kind)))
    for engine, binary in runs:
        proc = None
        base = a.server
        if binary:
            port = free_port()
            base = f"http://127.0.0.1:{port}"
            log = open(os.path.join(a.out, f"{engine}.log"), "w")
            global SERVER
            proc = SERVER = subprocess.Popen(start(engine, binary, a.model, port, a), stdout=log,
                                             stderr=subprocess.STDOUT)
        try:
            if proc:
                wait_health(base, proc)
            for name in a.set:
                tag = f".part{a.part.replace('/', 'of')}" if a.part else ""
                s = run_set(base, name, os.path.join(a.out, f"{engine}-{name}{tag}.jsonl"),
                            a.parallel, a.api_key, a.part)
                print(f"{engine} {name}: {s['correct']}/{s['items']} "
                      f"({s['accuracy'] * 100:.1f}%), unparsed {s['unparsed']}, "
                      f"errors {s['errors']}, {s['seconds']} s", flush=True)
        finally:
            if proc:
                stop_server(proc)
    write_summary(a.out, os.path.basename(a.model) if a.model else a.server)
    return 0


if __name__ == "__main__":
    sys.exit(main())
