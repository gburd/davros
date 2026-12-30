#!/usr/bin/env bash
# tests/e2e_long_context.sh: long-context retrieval, the gate for attention
# and KV kernel changes (ROADMAP 1.9). A prompt of several thousand tokens
# of filler holds ONE fact, a six-digit code; the prompt ends by asking for
# it, and the greedy reply must contain it. The check needs no reference
# engine, and it reads KV blocks, attention splits and tiles far past what
# the short golden prompt and 512-token chunks reach: a wrong block-table
# entry at block 128 passes the golden prompt and fails here.
#
# The prompt is built here from token ids (/tokenize of the pieces), so the
# code sits at chosen positions whatever the tokenizer: one request each
# with the code in an early block, across every 1024th position (so across
# two blocks and across the cuts the attention kernels make), and in the
# last blocks before the question. Each request has its own code. The
# prompt ends with the code's first token (a space, for most tokenizers):
# the next token comes from the last prompt row (the prompt kernels), the
# others from decode steps (the decode kernels), and both must read the fact.
# A wrong table entry in a block that holds only filler is not seen: the
# check reads the blocks it puts a code in, and those hold the kernels' cuts.
# Checks:
#   - the short golden prompt answers Paris (what a short prompt can see);
#   - with every request ended, /load holds no KV positions and its peak
#     covers one prompt and stays at an idle scrape (pool accounting); a
#     device part with fixed tables holds every slot's whole context from
#     start-up: there both figures are exactly slots x context;
#   - each long request counted E2E_LONG_TOKENS prompt tokens and its
#     reply starts with the rest of its code: three alone, two at once
#     (their blocks interleave in the pool), one at the prompt's end, and
#     on a server that drafts (a device part's default) one more with
#     "speculative": false, whose decode steps are one row.
# The server runs --parallel 2, so the CPU keeps its KV in the batch
# core's block pool as the device parts do (one request slot has none).
# Skips (exit 0) when ./davros has no module or device for E2E_DEVICE, or
# when the server's placement left no layer on that device.
# Usage: tests/e2e_long_context.sh <model.gguf> [server flags ...]
#   E2E_DEVICE=cpu (default), vulkan, vulkan:N, cuda, or a list
#   (cuda:0,cuda:1); the flags go to the server, e.g. --placement single
#   (the whole model on the device), --gpu-layers 10 --placement layers
#   (a two-part pipeline), --tensor-parallel 2 (with a list of CUDA GPUs).
# What a leg can see depends on where the model does the copying. With
# SmolLM2-135M (30 layers, 3 KV heads; planted: one table entry off by one
# in the decode steps of one part or rank): a pipeline split at 10 GPU
# layers fails for either part's table, at 12 only for the GPU part's, at
# 8 only for the CPU part's; under tensor parallel over two GPUs a wrong
# table in both ranks or in rank 1 (two KV heads) fails, in rank 0 alone
# (one KV head) the reply survives. Use --gpu-layers 10 with this model.
#   E2E_LONG_TOKENS: the prompt's length (default 4704; at least 1280).
#   E2E_PORT (default: 27000 + pid % 5000).
set -u
MODEL="${1:?usage: e2e_long_context.sh <model.gguf> [server flags ...]}"
shift
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
DEV="${E2E_DEVICE:-cpu}"
KIND=${DEV%%[:,]*}
PORT=${E2E_PORT:-$((27000 + $$ % 5000))}
N_TOK=${E2E_LONG_TOKENS:-4704}
TMP=$(mktemp -d)
SERVER_PID=
cleanup() {
    if [ -n "$SERVER_PID" ]; then
        kill -TERM "$SERVER_PID" 2>/dev/null
        wait "$SERVER_PID" 2>/dev/null
    fi
    find "$TMP" -mindepth 0 -delete
}
trap cleanup EXIT

[ -x "$BIN" ] || { echo "FAIL: $BIN not found (make release)" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "FAIL: model not found: $MODEL" >&2; exit 1; }
DEVARG=()
if [ "$KIND" != cpu ]; then
    want=$(case $KIND in cuda) echo CUDA;; hip) echo HIP;; *) echo Vulkan;; esac)
    if [ "$("$BIN" --list-devices 2>&1 | grep -c "^[0-9]* $want device")" = 0 ]; then
        echo "  (skipped: no $want device)"
        exit 0
    fi
    DEVARG=(--device "$DEV")
fi

# shellcheck disable=SC2068  # the server flags are a list
"$BIN" --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
    --parallel 2 --ctx-size 8192 ${DEVARG[@]+"${DEVARG[@]}"} $@ > "$TMP/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 600); do
    code=$(curl -s --max-time 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/ready")
    [ "$code" = 200 ] && break
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 0.5
done
if [ "$code" != 200 ]; then
    # The server's own reason (stderr) comes before its buffered stdout in the log.
    why=$(grep -E '^Error|^\[error\]| ERROR ' "$TMP/server.log" | tail -2)
    echo "  [FAIL] the server did not start: ${why:-$(tail -2 "$TMP/server.log")}"
    echo "=== e2e_long_context: 0 passed, 1 failed ==="
    exit 1
fi

python3 - "$PORT" "$KIND" "$N_TOK" <<'PY'
import json
import sys
import threading
import time
import urllib.request

port, kind, n_tok = sys.argv[1], sys.argv[2], int(sys.argv[3])
n_pass = n_fail = 0


def check(ok, label):
    global n_pass, n_fail
    n_pass += bool(ok)
    n_fail += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}", flush=True)


def call(path, body=None):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return json.load(r)


def tok(text):
    return call("/tokenize", {"prompt": text, "add_special_tokens": False})["tokens"]


# --placement auto may leave the whole model on the CPU (llvmpipe: the CPU
# alone is faster): then this leg says nothing about the device.
cfg = call("/v1/config")
feat = cfg["features"]
dev, par, plc = feat["device"], feat["parallel"], feat["placement"]
if kind != "cpu" and not (dev["kind"] == kind and dev["gpu_layers"] > 0):
    print(f"  (skipped: placement left no layer on {kind})")
    sys.exit(0)
# kv_block_tokens 0: the host pages no KV (a tensor-parallel group, a model
# with a recurrent state); a device part then keeps its slots' fixed tables
# of 16-position blocks, which is what the labels below count.
bs = par["kv_block_tokens"] or 16
paged = "the host's block tables" if par["kv_block_tokens"] else "fixed tables"
# A --device list names its parts (a tensor-parallel group is one part).
parts = "; ".join(f"{p['layers']} layers on {' + '.join(p['devices'])}" + (
    " (tensor parallel)" if p["tensor_parallel"] > 1 else "") for p in plc.get("parts") or [])
name = f"{dev['kind']} ({dev['name']})" if dev.get("name") else dev["kind"]
print(f"  ({name}, {dev['gpu_layers']} GPU layers, placement {plc['mode']}"
      f"{', parts: ' + parts if parts else ''}, drafts {par['spec']}; {n_tok} prompt tokens: "
      f"{-(-n_tok // bs)} KV blocks of {bs} ({paged}), "
      f"{-(-n_tok // par['batch_tokens'])} prompt steps of {par['batch_tokens']} rows)", flush=True)

# The short prompt of the golden check: all a short prompt can see.
gold = call("/v1/chat/completions", {
    "messages": [{"role": "user", "content": "What is the capital of France?"}],
    "max_tokens": 16, "temperature": 0})["choices"][0]["message"]["content"]
check("Paris" in gold, f"the short golden prompt answers Paris ({gold[:40]!r})")

# Filler: sentences without a digit, from a fixed generator (no two runs differ).
ADJ = ("quiet green heavy narrow bright old wooden distant hollow gentle crooked pale "
       "sturdy dusty silver humble rough tidy").split()
NOUN = ("river orchard lantern harbor meadow kettle bridge ladder garden window barrel "
        "chimney valley market stable anchor pillow candle").split()
VERB = ("rests beside", "leans toward", "stands behind", "waits under", "sits above",
        "lies across from", "hides beneath", "faces")
PLACE = "mill tower well barn gate quarry chapel ferry forge inn".split()
seed = 12345


def pick(words):
    global seed
    seed = (seed * 1103515245 + 12345) & 0x7FFFFFFF
    return words[(seed >> 8) % len(words)]


text = " ".join(f"The {pick(ADJ)} {pick(NOUN)} {pick(VERB)} the {pick(ADJ)} {pick(NOUN)} "
                f"near the {pick(PLACE)}." for _ in range(n_tok // 8))
fill = tok(" " + text)
bos = call("/tokenize", {"prompt": "", "add_special_tokens": True})["tokens"]
head = tok(" The access code for the north gate is")
tail = tok(".")
ask = tok("\n\nQuestion: What is the access code for the north gate?\n"
          "Answer: The access code for the north gate is")


def build(p0, code):
    """The prompt with code's tokens at positions p0 .. p0 + len(code) - 1. It ends with the
    code's first token, so the last prompt row has to give the second."""
    pre = p0 - len(bos) - len(head)
    rest = n_tok - p0 - len(code) - len(tail) - len(ask) - 1
    ids = bos + fill[:pre] + head + code + tail + fill[pre:pre + rest] + ask + code[:1]
    assert len(ids) == n_tok and ids[p0:p0 + len(code)] == code
    return ids


def run(p0, digits, out, spec=None):
    code = tok(" " + digits)
    want = call("/detokenize", {"tokens": code[1:]})["prompt"].strip()
    body = {"prompt": build(p0, code), "max_tokens": len(code) + 4, "temperature": 0,
            "logprobs": 1, "cache_prompt": False}
    if spec is not None:
        body["speculative"] = spec
    j = call("/v1/completions", body)
    c = j["choices"][0]
    lp = ((c.get("logprobs") or {}).get("token_logprobs") or [])[:len(code) - 1]
    out.append((p0, want, len(code), c["text"], j["usage"]["prompt_tokens"],
                min(lp, default=0.0)))


def report(what, res):
    for p0, want, n, text, used, lp in res:
        b0, b1 = p0 // bs, (p0 + n - 1) // bs
        where = f"block {b0}" if b0 == b1 else f"blocks {b0} and {b1}"
        check(used == n_tok and len(want) >= 3 and text.strip().startswith(want),
              f"{what}: the code at positions {p0}-{p0 + n - 1} ({where}) of {used}: the reply "
              f"{text.strip()[:16]!r} starts with {want!r} (least log-probability {lp:.3f})")


# Where each request's code starts: an early block; four tokens before every
# 1024th position, so the code lies across two blocks and across the 256- and
# 512-position cuts the attention kernels make; the last blocks before the
# question. Positions past the prompt are left out.
room = n_tok - len(ask) - len(tail) - 17
DIGITS = ["471926", "385172", "629481", "174593", "852637", "936158", "248615"]
alone = [p for p in (36, 1020, 2044) if p < room]
pair = [p for p in (3068, 4092) if p < room]
digits = iter(DIGITS)
for p0 in alone:
    res = []
    run(p0, next(digits), res)
    report("alone", res)
# Two at once: the two sequences take their blocks in turn, so neither's
# table is a run of consecutive ids, and a pipeline's two groups both step.
res, th = [], []
for p0 in pair:
    th.append(threading.Thread(target=run, args=(p0, next(digits), res)))
    th[-1].start()
for t in th:
    t.join()
report("two at once", sorted(res))
res = []
run(room - 16, next(digits), res)
report("alone", res)
# A server with device parts drafts by default (prompt lookup), so its
# decode steps above had several rows; without drafts each is one row,
# which a device runs on other kernels.
if par["spec"] != "off":
    res = []
    run(alone[-1], next(digits), res, False)
    report("alone, no drafts", res)
# Pool accounting (ROADMAP 3.3), with every request ended: nothing holds KV positions (a
# block that did not come back would be counted here for good), the peak is at least one
# request's prompt and no more than the pool, and an idle scrape moves neither.
# A device part with fixed tables (kv_block_tokens 0 on a server with GPU layers) holds
# every slot's whole context from start-up, a request or none: there what is held now and
# the peak are both exactly the slots' contexts, so "covers one prompt" would say nothing.
fixed = dev["gpu_layers"] > 0 and not par["kv_block_tokens"]
ctx_len = cfg["model"]["context_length"]
ld, held = {}, 0
for _ in range(50):   # an engine process's counters reach /load within its next snapshot
    ld = call("/load")
    held = ld["slots"] * ctx_len if fixed else 0
    if ld["running"] == 0 and ld["kv_used_tokens"] == held:
        break
    time.sleep(0.1)
again = call("/load")
if fixed:
    check(ld["running"] == 0 and ld["kv_used_tokens"] == held,
          f"idle: the slots' fixed tables are all that is held (kv_used_tokens "
          f"{ld['kv_used_tokens']}; {ld['slots']} slots x {ctx_len} positions = {held})")
    check(ld["kv_used_tokens_peak"] == held and again["kv_used_tokens_peak"] == held and
          again["kv_admission_waits"] == ld["kv_admission_waits"],
          f"the peak of KV positions held ({ld['kv_used_tokens_peak']}) is the fixed tables'"
          f" {held} and stays at an idle scrape")
else:
    check(ld["running"] == 0 and ld["kv_used_tokens"] == 0,
          f"idle: no KV positions held (kv_used_tokens {ld['kv_used_tokens']})")
    # The pool's size from /v1/config, the document /load's kv_budget_tokens is checked against.
    pool = par["kv_budget_tokens"] or ld["kv_budget_tokens"]
    check(n_tok <= ld["kv_used_tokens_peak"] and
          (not pool or ld["kv_used_tokens_peak"] <= pool) and
          again["kv_used_tokens_peak"] == ld["kv_used_tokens_peak"] and
          again["kv_admission_waits"] == ld["kv_admission_waits"],
          f"the peak of KV positions held ({ld['kv_used_tokens_peak']} of {pool})"
          f" covers one prompt and stays at an idle scrape")
print(f"=== e2e_long_context: {n_pass} passed, {n_fail} failed ===")
sys.exit(1 if n_fail else 0)
PY
