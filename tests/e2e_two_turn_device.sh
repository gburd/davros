#!/usr/bin/env bash
# tests/e2e_two_turn_device.sh: a follow-up turn answered with the prompt
# cache is the same turn answered cold (rows 3-164 and 3-172). A CUDA part
# runs a row that wants logits (a decode row, a prompt's last row) on other
# kernels than a prompt row that wants none, so no later request may take
# such a row from the cache where a cold run computes the position as a
# prompt row. Turn 2's prompt is turn 1's prompt, its reply and a new
# message. Four conversations of different lengths (replies of 40, 56, 72
# and 160 tokens: two to ten full 16-position blocks of generated rows),
# token-id prompts, greedy, the log-probabilities of every reply token:
#   - what the warm turn 2 took from the cache (cached_tokens), or the
#     comparison says nothing: on CUDA (and HIP, the same source) every row
#     of turn 1's prompt but its last, and no more; elsewhere at least 16
#     generated positions past turn 1's prompt;
#   - two cold runs of turn 2 are identical (the comparison's floor);
#   - the warm turn 2 is the cold turn 2: the same tokens and the same
#     log-probabilities, to the six digits the server prints. Where they
#     differ it prints the largest difference, the first token whose
#     log-probability differs and the first whose text differs, each with
#     both log-probabilities and the gap between the top two tokens there;
#   - the control beside it: turn 2 again on the cold server, a hit over
#     rows computed as prompt rows, is the cold turn 2 (row 5-290);
#   - a prompt that extends an earlier one, whose last row was computed for
#     its logits, is that prompt answered cold (row 3-172).
# On Vulkan a step's kernels follow its row count (row 5-296), and beside a
# MoE split whether its experts run on the GPU or on the CPU does (row
# 5-361), so the cache keeps every row there, and a pair that differs, the
# control's too, is an "[XFAIL row N]" line that does not fail the script.
# Then preemption (a preempted request's generated rows are computed again
# as prompt rows): a server of 8 slots, each request alone and then all at
# once. Where the KV pool is smaller than the 8 slots' contexts the
# requests grow past it and are preempted and recomputed (counted by
# davros_preemptions_total): the same tokens and log-probabilities as
# alone, on the CPU. On a CUDA or Vulkan part a preempted request differs
# from the request alone (its own rows change kernels, which the cache's
# rule does not cure): "[XFAIL row 3-164, preemption]". A pool that holds
# the requests cannot preempt: the same check then stands for the
# unpreempted run (reported only on Vulkan, and for a MoE model on a
# device, whose expert kernel follows a decode step's row count: row
# 5-302). The CPU's pool is one context here; a device part's is what its
# memory leaves, so there the preempted run needs a device short of memory
# (DAVROS_TEST_FREE_RAM where the device's memory is the host's, another
# process's allocation on a GPU: a T4 with 1 GiB free).
# Skips (exit 0) when ./davros has no module or device for E2E_DEVICE, or
# when the server's placement left no layer on that device.
# Usage: tests/e2e_two_turn_device.sh <model.gguf> [server flags ...]
#   E2E_DEVICE=cpu (default), vulkan, vulkan:N, cuda, or a list
#   (cuda:0,cuda:1); the flags go to every server, e.g. --placement single
#   or --gpu-layers 10 --placement layers (a two-part pipeline).
#   E2E_PORT (default: 23000 + pid % 2000).
set -u
MODEL="${1:?usage: e2e_two_turn_device.sh <model.gguf> [server flags ...]}"
shift
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
DEV="${E2E_DEVICE:-cpu}"
KIND=${DEV%%[:,]*}
PORT=${E2E_PORT:-$((23000 + $$ % 2000))}
TMP=$(mktemp -d)
SERVER_PID=
stop_server() {
    if [ -n "$SERVER_PID" ]; then
        kill -TERM "$SERVER_PID" 2>/dev/null
        wait "$SERVER_PID" 2>/dev/null
    fi
    SERVER_PID=
}
trap 'stop_server; find "$TMP" -mindepth 0 -delete' EXIT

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
FLAGS=("$@")

start_server() {   # flags... ; 0 when ready, else prints why and returns 1
    # shellcheck disable=SC2068  # the server flags are a list
    "$BIN" --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check --metrics \
        ${DEVARG[@]+"${DEVARG[@]}"} ${FLAGS[@]+"${FLAGS[@]}"} $@ > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    local code=
    for _ in $(seq 1 600); do
        code=$(curl -s --max-time 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/ready")
        [ "$code" = 200 ] && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    # The server's own reason (stderr) comes before its buffered stdout in the log.
    WHY=$(grep -E '^Error|^\[error\]| ERROR ' "$TMP/server.log" | tail -2)
    WHY=${WHY:-$(tail -2 "$TMP/server.log")}
    stop_server
    return 1
}

cat > "$TMP/tt.py" <<'PY'
import json
import math
import sys
import threading
import urllib.request

port, kind, tmp, phase = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4]
REPLY = (40, 56, 72, 160)   # turn 1's reply, in tokens: 2 to 10 full 16-position blocks
TURN2 = 24             # turn 2's reply
PRE_N, PRE_REQ = 360, 8


def call(path, body=None, raw=False):
    req = urllib.request.Request(f"http://127.0.0.1:{port}{path}",
                                 json.dumps(body).encode() if body is not None else None,
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=1800) as r:
        return r.read().decode() if raw else json.load(r)


def tok(text):
    return call("/tokenize", {"prompt": text, "add_special_tokens": False})["tokens"]


def gen(ids, n, cache):
    """A greedy reply of n tokens to a token-id prompt: its tokens, their log-probabilities,
    each token's top two, and the prompt tokens the server took from its cache."""
    j = call("/v1/completions", {"prompt": ids, "max_tokens": n, "temperature": 0,
                                 "logprobs": 2, "ignore_eos": True, "cache_prompt": cache})
    c = j["choices"][0]
    lp = c.get("logprobs") or {}
    return {"text": c["text"], "tokens": lp.get("tokens") or [],
            "lp": lp.get("token_logprobs") or [], "top": lp.get("top_logprobs") or [],
            "cached": (j["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"),
            "prompt": j["usage"]["prompt_tokens"]}


def load(name):
    with open(f"{tmp}/{name}.json") as f:
        return json.load(f)


def save(name, obj):
    with open(f"{tmp}/{name}.json", "w") as f:
        json.dump(obj, f)


def same(a, b):
    """Whether two replies are identical; the largest |log-probability difference| over the
    tokens they share before their texts part (the tokens' own and their top lists'); the
    first token that differs in id or in any printed log-probability (-1: none); and how
    many tokens they share."""
    worst, first, shared = 0.0, -1, 0
    for i in range(max(len(a["tokens"]), len(b["tokens"]))):
        if i >= len(a["tokens"]) or i >= len(b["tokens"]) or a["tokens"][i] != b["tokens"][i]:
            first = i if first < 0 else first
            break
        shared = i + 1
        ta, tb = a["top"][i] or {}, b["top"][i] or {}
        d = max([abs(a["lp"][i] - b["lp"][i])] + [abs(ta[k] - tb[k]) for k in ta if k in tb])
        worst = max(worst, d)
        if first < 0 and (d > 0 or set(ta) != set(tb)):
            first = i
    return first < 0, worst, first, shared


def gap(r, i):
    """The gap between reply r's top two tokens at token i, in nats (their logits' gap)."""
    v = sorted((r["top"][i] or {}).values(), reverse=True)
    return v[0] - v[1] if len(v) > 1 else math.nan


def differs(what, a, b, i):
    """One line on a (the cold run) against b: the first token whose log-probability differs
    and, where the texts part, the first token that differs, with each run's top-two gap."""
    if i >= len(a["tokens"]) or i >= len(b["tokens"]):
        return f"{what}: the replies' lengths differ ({len(a['tokens'])}, {len(b['tokens'])})"
    line = (f"{what}: first differing log-probability at token {i}: cold {a['tokens'][i]!r} "
            f"{a['lp'][i]:.6g}, other {b['tokens'][i]!r} {b['lp'][i]:.6g}; the cold run's "
            f"top-two gap there {gap(a, i):.3g} nats")
    j = next((k for k in range(min(len(a["tokens"]), len(b["tokens"])))
              if a["tokens"][k] != b["tokens"][k]), -1)
    if j >= 0:
        line += (f"; FIRST DIFFERING TOKEN {j}: cold {a['tokens'][j]!r} {a['lp'][j]:.6g}, other "
                 f"{b['tokens'][j]!r} {b['lp'][j]:.6g}; top-two gap there: cold "
                 f"{gap(a, j):.3g} nats, other {gap(b, j):.3g} nats")
    return line


n_pass = n_fail = 0


def check(ok, label):
    global n_pass, n_fail
    n_pass += bool(ok)
    n_fail += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}", flush=True)


feat = call("/v1/config")["features"]
dev, par, plc = feat["device"], feat["parallel"], feat["placement"]
if kind != "cpu" and not (dev["kind"] == kind and dev["gpu_layers"] > 0):
    print(f"  (skipped: placement left no layer on {kind})")
    sys.exit(77)
bs = par["kv_block_tokens"]
name = f"{dev['kind']} ({dev['name']})" if dev.get("name") else dev["kind"]
parts = "; ".join(f"{p['layers']} layers on {' + '.join(p['devices'])}"
                  for p in plc.get("parts") or [])


# Where the batch core gives no later request a row computed for its logits
# (dv_keeps_prompt_rows), and the row a cached pair's difference is an expected failure of.
SPLIT = kind != "cpu" and plc.get("moe_cpu_layers", 0) > 0
PROMPT_ROWS = kind in ("cuda", "hip") and not SPLIT
XROW = "5-296" if kind == "vulkan" else "5-361" if SPLIT else None


def judge(what, cold, other, xfail):
    """A warm or preempted reply against its cold run: identical, or what differs. xfail: the
    row a difference is an expected failure of on this kind of device, or None."""
    global n_xfail
    ok, worst, first, shared = same(cold, other)
    if ok:
        check(True, f"{what}: identical to the cold run, token for token with log-probabilities"
                    f" ({len(cold['tokens'])} tokens)")
        return
    text = "the same text" if cold["tokens"] == other["tokens"] else "ANOTHER TEXT"
    line = (f"{differs(what, cold, other, first)}; max |dlogprob| {worst:.3g} over the "
            f"{shared} tokens they share, {text}")
    if xfail:
        n_xfail += 1
        print(f"  [XFAIL row {xfail}] {line}", flush=True)
    else:
        check(False, line)


n_xfail = 0
if phase == "warm":
    print(f"  ({name}, {dev['gpu_layers']} GPU layers, placement {plc['mode']}"
          f"{', parts: ' + parts if parts else ''}, drafts {par['spec']}, KV blocks of "
          f"{bs or 'no'} positions, prompt steps of {par['batch_tokens']} rows)", flush=True)
    # Filler without digits, as tests/e2e_long_context.sh; each conversation starts elsewhere
    # in it, so no two share a prefix (no BOS: the ids are the whole prompt).
    words = ("river orchard lantern harbor meadow kettle bridge ladder garden window barrel "
             "chimney valley market stable anchor pillow candle").split()
    text = " ".join(f"The old {words[i % 18]} rests beside the quiet {words[(7 * i + 3) % 18]} "
                    f"near the {words[(5 * i + 1) % 18]}." for i in range(160))
    fill = tok(" " + text)
    convs = []
    for c, (n1, q) in enumerate(((48, "What rests beside the river?"),
                                 (149, "Name two things near the market."),
                                 (411, "Which place was named first?"),
                                 (97, "What waits near the harbor?"))):
        p1 = fill[100 * c:100 * c + n1]
        t1 = gen(p1, REPLY[c], True)
        # The reply's ids, token by token; where a token's text is not one id the cache
        # match ends there, and the check below says so.
        rep = [i for t in t1["tokens"] for i in tok(t)]
        ids2 = p1 + rep + tok(f"\n\nQuestion: {q}\nAnswer:")
        warm = gen(ids2, TURN2, True)
        got = warm["cached"] or 0
        check(got == n1 - 1 if PROMPT_ROWS else got >= n1 + 16,
              f"conversation {c + 1} ({n1} + {len(rep)} + {len(ids2) - n1 - len(rep)} tokens): "
              f"turn 2 took {got} tokens from the cache, want "
              + (f"{n1 - 1}, turn 1's prompt but its last row" if PROMPT_ROWS
                 else f"at least {n1 + 16}, 16 of them generated"))
        convs.append({"ids2": ids2, "n1": n1, "warm": warm})
    # Turn 2 again in this process, nothing reused: the cold run's twin (checked in "cold").
    for cv in convs:
        cv["recold"] = gen(cv["ids2"], TURN2, False)
    save("convs", convs)
    # A prompt that extends an earlier one, from elsewhere in the filler: the earlier prompt's
    # last row, computed for its logits, is an inner row of the longer one.
    for c, cv in enumerate(convs):
        n1 = cv["n1"]
        q1 = fill[1000 + 100 * c:1000 + 100 * c + n1]
        longer = q1 + fill[:24]
        gen(q1, 1, True)
        warm, cold = gen(longer, TURN2, True), gen(longer, TURN2, False)
        want = n1 - 1 if PROMPT_ROWS else n1 // max(bs, 1) * bs if bs else n1
        got = warm["cached"] or 0
        what = f"a prompt of {n1} + 24 tokens after its first {n1} (cached {got})"
        check(got == want if PROMPT_ROWS else got >= want,
              f"{what}: want {'' if PROMPT_ROWS else 'at least '}{want}")
        judge(what, cold, warm, XROW)
elif phase == "cold":
    convs = load("convs")
    for c, cv in enumerate(convs):
        cold = gen(cv["ids2"], TURN2, False)
        coldb = gen(cv["ids2"], TURN2, True)    # the cache on, nothing in it
        hit = gen(cv["ids2"], TURN2, True)      # a hit over rows computed as prompt rows
        what = f"conversation {c + 1}"
        oa, wa, _, _ = same(cold, cv["recold"])
        ob, wb, _, _ = same(cold, coldb)
        check(cold["cached"] == 0 and cv["recold"]["cached"] == 0 and oa and
              (ob or coldb["cached"] != 0),
              f"{what}: two cold runs are identical, in this server and the warm one's "
              f"(max |dlogprob| {max(wa, wb if coldb['cached'] == 0 else 0):.3g}; cached "
              f"{cold['cached']}, {cv['recold']['cached']}, {coldb['cached']})")
        judge(f"{what}, turn 2 after turn 1 (cached {cv['warm']['cached']})", cold, cv["warm"],
              XROW)
        _, ww, _, sw = same(cold, cv["warm"])
        oh, wh, fh, sh = same(cold, hit)
        print(f"  ({what}: max |dlogprob| against the cold run over the shared tokens: "
              f"after turn 1 {ww:.3g} over {sw} (cached {cv['warm']['cached']}, turn 1's prompt "
              f"{cv['n1']}); prompt rows from the cache "
              f"{wh:.3g} over {sh} (cached {hit['cached']} of {hit['prompt']}))", flush=True)
        # The control: a hit over rows computed as prompt rows. Exact on the CPU and on CUDA
        # (row 5-290), but not where a prompt step's kernels follow its row count (XROW).
        ctl = f"{what}: a hit over prompt rows (cached {hit['cached']} of {hit['prompt']})"
        if oh or not XROW:
            check(oh and hit["cached"], f"{ctl}: identical to the cold run" if oh else
                  f"{differs(ctl, cold, hit, fh)}; max |dlogprob| {wh:.3g}")
        else:
            n_xfail += 1
            print(f"  [XFAIL row {XROW}] {differs(ctl, cold, hit, fh)}; max |dlogprob| {wh:.3g}",
                  flush=True)
elif phase == "pre":
    budget, slots = par["kv_budget_tokens"], par["slots"]
    info = (call("/v1/models").get("data") or [{}])[0]
    ctx, moe = info.get("context_length") or 1024, info.get("moe")
    # A short pool: the requests grow to two pools together (at least one and a half: with
    # less, requests that end early can leave room for the rest), from prompts that fit in
    # half of one, so every request starts and the pool runs dry while they generate. A pool
    # that holds more: the same requests, smaller, as the unpreempted run.
    need = min(2 * budget // slots, ctx - 8)
    short = bool(bs) and 2 * need * slots >= 3 * budget
    if not short:
        need = min(256, ctx - 8, budget // slots)
    n_p = max(16, need // 4)
    words = "anchor pillow candle river orchard lantern harbor meadow kettle bridge".split()
    text = " ".join(f"A {words[i % 10]} waits under the {words[(3 * i + 1) % 10]}."
                    for i in range(80 + n_p // 4))
    fill = tok(" " + text)
    assert len(fill) >= n_p + 31 * (slots - 1), "the filler is too short"
    prompts = [fill[31 * i:31 * i + n_p] for i in range(slots)]
    alone = [gen(q, need - n_p, False) for q in prompts]
    out = [None] * slots

    def one(i):
        out[i] = gen(prompts[i], need - n_p, False)

    th = [threading.Thread(target=one, args=(i,)) for i in range(slots)]
    for t in th:
        t.start()
    for t in th:
        t.join()
    pre = [ln.split()[1] for ln in call("/metrics", raw=True).splitlines()
           if ln.startswith("davros_preemptions_total ")]
    pre = int(float(pre[0])) if pre else 0
    if short:
        check(pre > 0 and all(out), f"preemption: {slots} requests of {n_p} + {need - n_p} "
                                    f"positions on a pool of {budget}: {pre} preemptions")
        for i in range(slots):
            judge(f"request {i + 1} of {slots} at once, {pre} preemptions in all", alone[i],
                  out[i], None if kind == "cpu" else "3-164, preemption")
    else:
        res = [same(alone[i], out[i]) for i in range(slots)]
        n_same, worst = sum(r[0] for r in res), max(r[1] for r in res)
        n_text = sum(alone[i]["tokens"] == out[i]["tokens"] for i in range(slots))
        line = (f"the pool holds the requests ({budget} positions for {slots} slots of {ctx}, "
                f"{pre} preemptions): {slots} requests of {need} positions at once, "
                f"unpreempted: {n_same} of {slots} identical to the request alone (max "
                f"|dlogprob| {worst:.3g} over shared tokens, {n_text} of {slots} the same text)")
        # Vulkan picks a step's kernels by its row count (the owner's 3-29 ruling), and a CUDA
        # part a decode step's expert kernel (row 5-302).
        if kind == "vulkan" or kind != "cpu" and moe:
            print(f"  (preemption skipped: {line})", flush=True)
        else:
            check(n_same == slots and pre == 0, f"preemption skipped: {line}")
print(f"TT {n_pass} {n_fail} {n_xfail}")
PY

n_pass=0; n_fail=0; n_xfail=0; skipped=0
phase() {   # name: runs it against the server that is up; adds its counts
    python3 "$TMP/tt.py" "$PORT" "$KIND" "$TMP" "$1" > "$TMP/out.txt" 2>&1
    local rc=$? p f x
    grep -v '^TT ' "$TMP/out.txt"
    read -r _ p f x <<< "$(grep '^TT ' "$TMP/out.txt")"
    n_pass=$((n_pass + ${p:-0})); n_xfail=$((n_xfail + ${x:-0}))
    case $rc in
        0)  n_fail=$((n_fail + ${f:-0}));;
        77) skipped=1;;
        *)  echo "  [FAIL] phase $1 ended with status $rc"; n_fail=$((n_fail + 1));;
    esac
}
done_line() {
    local x=
    [ "$n_xfail" -gt 0 ] && x=", $n_xfail expected failures (rows 3-164, 5-296, 5-361)"
    echo "=== e2e_two_turn_device: $n_pass passed, $n_fail failed$x ==="
    [ "$n_fail" = 0 ]
    exit $?
}

# The warm server: turn 1, then turn 2, of each conversation.
start_server --parallel 2 --ctx-size 2048 || {
    echo "  [FAIL] the server did not start: $WHY"; n_fail=1; done_line; }
phase warm
stop_server
[ "$skipped" = 1 ] && exit 0
# A fresh server: turn 2 cold.
if [ -s "$TMP/convs.json" ]; then
    start_server --parallel 2 --ctx-size 2048 || {
        echo "  [FAIL] the cold server did not start: $WHY"; n_fail=$((n_fail + 1)); done_line; }
    phase cold
    stop_server
fi
# Preemption: a pool smaller than its 8 requests. The CPU's pool is one
# context (as tests/e2e_parallel.sh); a device part's is what its memory
# leaves, so there this runs only where that is short.
PRE=(--parallel 8 --queue-size 8 --ctx-size 1024)
[ "$KIND" = cpu ] && PRE+=(--kv-ram-fraction 0.00001)
if start_server "${PRE[@]}"; then
    phase pre
    stop_server
else
    echo "  (preemption: the server did not start with ${PRE[*]}: $WHY; skipped)"
fi
done_line
