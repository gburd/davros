#!/usr/bin/env bash
# e2e_batch_invariance.sh: ROADMAP 3.18: a request's greedy text is the same whether it runs
# alone or in a step with others, for each model given (one per weight type) and each CPU
# kernel family the host has (--simd auto, vnni, avx512f, avx2, scalar), or on a GPU.
#
# One server per model and family, --parallel N (E2E_BI_N, default 8 on the CPU) with the
# prompt cache off (a request never reuses another's KV, so each one computes its whole
# prompt): the N prompts are sent one at a time (each alone in its steps), then all N at once
# (their prompts and replies share steps of up to N rows, prompt chunks beside decode rows),
# then all N at once again. Each request's text and logprobs must equal its own alone in both
# mixed rounds. The prompts differ in length, so requests finish and join at different steps.
#
# Usage: tests/e2e_batch_invariance.sh <model.gguf>...
# One model per weight type, e.g. from SmolLM2-135M's F16 file:
#   davros --quantize smollm2.gguf smollm2-Q4_K.gguf --type Q4_K --pure
# (Q4_1: add --tensor-type token_embd=Q8_0; davros reads no Q4_1 embedding).
# A mixture-of-experts model covers the routed experts' kernels (e.g., Qwen3-0.9B-A0.6B
# Q4_K_M; on CUDA its decode and prompt rows take the experts' kernels by role, row 5-181).
# E2E_BI_SIMD: the families to try (default: those this host's CPU runs; see families below).
# E2E_BI_CLASSIFIER: --classifier formats, each over every leg (default auto; e.g., "auto int8
# int4"; int8 is a known gap on an AVX-512 CPU, row 3-65).
# Requires real models; not part of `make test`.
# E2E_BI_PREFILL_BUDGET: --prefill-budget values, each over every CPU leg (default "default 12":
# the server's default, then 12 rows, which cuts the mixed rounds' prompt chunks beside the
# replies; row 3-52). Device legs run with the device's default (none).
# Each reply is compared as its text and every token's logprob (6 significant digits). A leg
# that fails prints, for its first differing request, the first token at which the two runs
# differ and the alone run's lead of its top token over the runner-up there (first_gap).
# E2E_BI_DEVICE=vulkan|cuda: the GPU legs instead. Each server holds the whole model on that
# device (--placement single); no --simd family loop. The GPU promise is narrower than the
# CPU's: a row's bits hold while every kernel stays the one a smaller step runs
# (same_kernel_rows, ROADMAP 3.18), so a device leg caps each step at N rows
# (--max-batched-tokens N; E2E_BI_N, default 4, inside every module's range) and on Vulkan runs
# prompt attention a row at a time (rows 3-29 and 3-60, below). An N past the weight type's
# range fails (F16 on Vulkan: 16).
# CUDA runs F16 projections on the GEMV through 8 rows and on cuBLAS past that, and a MoE
# model's decode rows on its expert GEMV through 7 rows (same_kernel_rows 8 and 7), so those
# models' CUDA legs run at most 8 and 7 requests and say so.
# E2E_BI_MBT: a device leg's --max-batched-tokens instead of N. CUDA runs a step's decode rows
# on the kernels of their own count and its prompt rows on fixed ones (rows 5-147, 5-181), so
# on CUDA prompt chunks may share N decode rows' steps past N rows (e.g., E2E_BI_MBT=64).
# E2E_SERVER_TIMEOUT: each server's time limit in seconds (default: from N and the device, see
# server_timeout). A server killed at its limit, or one that exits early, fails the leg as an
# infrastructure error, not as a mismatch.

BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8099}"
[ $# -ge 1 ] || { echo "usage: e2e_batch_invariance.sh <model.gguf>..." >&2; exit 2; }
[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release' first)" >&2; exit 1; }

n_pass=0
n_fail=0
n_known=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
known() { echo "  [KNOWN] $1"; n_known=$((n_known + 1)); }

# The model kernels this binary runs, as golden_regression.sh reads them: the copy's name in a
# portable build (TN_CPU_DISABLE steps it down), else "native" and the build's features.
KCOPY=$($BIN --version 2>/dev/null | sed -n 's/^Model kernels: //p')
KBUILT=$($BIN --version 2>/dev/null | sed -n 's/^Built for: //p')

# What the GGUF holds that bounds CUDA's same_kernel_rows: "f16" when it has a 2-D blk.*
# weight in F16 or BF16 (a projection the device runs through its F16 kernels), "moe" when it
# has routed experts (blk.*.ffn_gate_exps), one word a line.
gguf_traits() {
    python3 - "$1" <<'PY'
import struct, sys
f = open(sys.argv[1], "rb")
f.read(8)
n_t, n_kv = struct.unpack("<QQ", f.read(16))
def s():
    return f.read(struct.unpack("<Q", f.read(8))[0])
size = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
def skip(t):
    if t == 8:
        s()
    elif t == 9:
        et, n = struct.unpack("<IQ", f.read(12))
        for _ in range(n):
            skip(et)
    else:
        f.read(size[t])
for _ in range(n_kv):
    s()
    skip(struct.unpack("<I", f.read(4))[0])
types = {}
for _ in range(n_t):
    name = s().decode()
    nd, = struct.unpack("<I", f.read(4))
    f.read(8 * nd)
    types[name] = (nd, struct.unpack("<I", f.read(4))[0])
    f.read(8)
if any(n.startswith("blk.") and nd == 2 and t in (1, 30) for n, (nd, t) in types.items()):
    print("f16")
if any(n.startswith("blk.") and n.endswith(".ffn_gate_exps.weight") for n in types):
    print("moe")
PY
}

# A known gap on this leg: "<row>: <cause>" for the row whose fix removes it, or nothing.
# Only a failure is reported as known. Note that a leg with a known gap checks nothing else
# until that row is fixed: any other cause's failure there is reported as the known one.
known_row() {   # model, leg, classifier
    # --classifier int8 where the model kernels have AVX-512: the batched head keeps its
    # widen-then-tn_vec_dot kernel, whose order is not the one-row kernel's.
    [ -z "${E2E_BI_DEVICE:-}" ] && [ "$3" = int8 ] &&
        { [ "$KCOPY" = AVX-512 ] || { [ "$KCOPY" = native ] && [[ "$KBUILT" == *AVX512F* ]]; }; } &&
        echo "3-65: the --classifier int8 head's AVX-512 batched kernel"
    return 0
}

TMP=$(mktemp -d)
SERVER_PID=
SERVER_T0=0
# The server's time limit (s): E2E_SERVER_TIMEOUT, else from the rows its three rounds compute.
# A round is N requests of about 30 prompt and 40 reply rows (ask()), 3 x N x 70 rows in all.
# On the CPU or a software Vulkan device (llvmpipe: --list-devices marks it "(cpu)") a row took
# over 0.36 s (arnold under load 30-40: N = 16's 3,360 rows ran past 1,200 s), so allow 1 s, and
# 0.1 s on a GPU; then twice that, at least 600 s. A server killed at the limit is reported as
# that, not as a mismatch (stop_server).
server_timeout() {   # leg
    if [ -n "${E2E_SERVER_TIMEOUT:-}" ]; then echo "$E2E_SERVER_TIMEOUT"; return; fi
    local per=10   # tenths of a second a row
    case "$1" in
    cuda|hip) per=1 ;;
    vulkan)   # a GPU when the Vulkan section lists a device not marked "(cpu)"
        "$BIN" --list-devices 2>/dev/null |
            awk '/Vulkan device/ { on = 1; next }
                 on && /^[0-9]+: / { if ($0 !~ /\(cpu\)$/) g = 1; next }
                 on { on = 0 } END { exit !g }' && per=1 ;;
    esac
    local t=$((2 * 3 * N * 70 * per / 10))
    [ "$t" -lt 600 ] && t=600
    echo "$t"
}
# Stops the server; 1 when it had already died (killed at its limit, or exited) before this
# call, after printing why: the replies of a dead server say nothing about batch invariance.
stop_server() {
    [ -n "$SERVER_PID" ] || return 0
    local rc=0 died=0
    if kill -0 "$SERVER_PID" 2>/dev/null; then
        kill -TERM "$SERVER_PID" 2>/dev/null
        wait "$SERVER_PID" 2>/dev/null
    else
        died=1
        wait "$SERVER_PID" 2>/dev/null
        rc=$?
    fi
    SERVER_PID=
    [ "$died" = 0 ] && return 0
    if [ "$rc" = 124 ]; then
        SERVER_DIED="server killed after $(($(date +%s) - SERVER_T0)) s (timeout $SERVER_LIMIT s)"
    else
        SERVER_DIED="server exited with status $rc after $(($(date +%s) - SERVER_T0)) s"
    fi
    return 1
}
cleanup() {
    stop_server
    find "$TMP" -mindepth 1 -delete 2>/dev/null
    rmdir "$TMP" 2>/dev/null
}
trap cleanup EXIT

start_server() {   # model, extra args...
    local model=$1
    shift
    SERVER_LIMIT=$(server_timeout "$leg")
    SERVER_T0=$(date +%s)
    timeout "$SERVER_LIMIT" $BIN --model "$model" --port "$PORT" --server --web-ui off \
        --no-update-check --threads 4 --parallel "$N" --prompt-cache off "$@" \
        > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    fail "server did not start: $(tail -2 "$TMP/server.log" | tr '\n' ' ')"
    SERVER_PID=
    return 1
}

# ask <mode>: the 8 replies, one per line in prompt order; mode "alone" sends them one after
# another, "mixed" all at once.
ask() {
    python3 - "$PORT" "$1" "$N" "$TMP/gaps.$1" <<'PY'
import json, sys, threading, urllib.request
port, mode, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
gaps = [""] * n
qs = ["What is the capital of France?",
      "Write two sentences about the sea and the ships that cross it in winter.",
      "List three colours.",
      "Explain gravity to a child in one sentence, then explain it to a physicist in one more.",
      "Name a large animal.",
      "What is 2 + 2? Answer, then say why in a sentence about counting apples on a table.",
      "Say hello in Spanish.",
      "Describe the sky at dusk over a quiet harbour, with the boats coming in and the lights.",
      "Name two planets.",
      "Give one reason people keep bees, and say what the bees need through the winter months.",
      "What colour is grass?",
      "Write a short line about a train crossing a bridge at night in the rain.",
      "Count from one to five.",
      "Tell me a fact about the moon and one about the tides it pulls along the coast.",
      "Spell the word cat.",
      "Describe a bakery in the morning, the smell of the bread and the first customers."][:n]
out = [None] * len(qs)
def go(i):
    body = json.dumps({"messages": [{"role": "user", "content": qs[i]}], "max_tokens": 40,
                       "temperature": 0, "logprobs": True, "top_logprobs": 2}).encode()
    rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(rq, timeout=600) as r:
            c = json.load(r)["choices"][0]
        # The text, then each token's logprob: equal lines mean equal bits up to the
        # printed digits, which text alone shows only when an argmax flips.
        lps = " ".join(str(t["logprob"]) for t in c["logprobs"]["content"])
        out[i] = c["message"]["content"].replace("\n", " ") + " | " + lps
        # Each token's lead over the runner-up (first_gap reads it when a leg fails); not
        # compared.
        tl = "top_logprobs"
        gaps[i] = " ".join("%.4g" % (t[tl][0]["logprob"] - t[tl][1]["logprob"])
                           if len(t[tl]) > 1 else "?" for t in c["logprobs"]["content"])
    except Exception as e:
        out[i] = f"<error {e}>"
if mode == "alone":
    for i in range(len(qs)):
        go(i)
else:
    ts = [threading.Thread(target=go, args=(i,)) for i in range(len(qs))]
    for t in ts: t.start()
    for t in ts: t.join()
print("\n".join(o if o is not None else "<no reply>" for o in out))
open(sys.argv[4], "w").write("\n".join(gaps) + "\n")
PY
}

# first_gap <alone> <mixed>: for the first request whose mixed reply differs from its reply
# alone, the first token at which they differ, how far its log-probability moved, and how far
# the alone run's top token led its runner-up there (ask's gaps file; a difference of two
# log-probabilities is the difference of the two logits). A flip where the lead is no more
# than the move is a near tie; a lead far past the move that still flipped is a kernel error.
first_gap() {
    python3 - "$1" "$2" "$TMP/gaps.alone" <<'PY'
import sys
alone, mixed = sys.argv[1].split("\n"), sys.argv[2].split("\n")
gaps = [g.split() for g in open(sys.argv[3]).read().split("\n")]
for i, (a, m) in enumerate(zip(alone, mixed)):
    if a == m or " | " not in a or " | " not in m:
        continue
    al, ml = a.rsplit(" | ", 1)[1].split(), m.rsplit(" | ", 1)[1].split()
    k = next((j for j in range(min(len(al), len(ml))) if al[j] != ml[j]), min(len(al), len(ml)))
    if k >= len(al) or k >= len(ml):
        print(f"request {i}: one reply is the other's first {k} tokens ({len(al)} alone,"
              f" {len(ml)} mixed)")
        break
    lead = gaps[i][k] if i < len(gaps) and k < len(gaps[i]) else "?"
    print(f"request {i}: first differs at token {k}: logprob {al[k]} alone, {ml[k]} mixed"
          f" (moved {abs(float(al[k]) - float(ml[k])):.3g}); alone, the top token led the"
          f" runner-up by {lead}")
    break
PY
}

# The kernel families this CPU runs: auto (the best), then each narrower one it supports.
families() {
    local f="auto"
    grep -q ' avx512_vnni' /proc/cpuinfo 2>/dev/null && f="$f vnni"
    grep -q ' avx512f' /proc/cpuinfo 2>/dev/null && f="$f avx512f"
    grep -q ' avx2' /proc/cpuinfo 2>/dev/null && f="$f avx2"
    echo "$f scalar"
}
N_ALL="${E2E_BI_N:-$([ -n "${E2E_BI_DEVICE:-}" ] && echo 4 || echo 8)}"
# ask() has 16 prompts.
[ "$N_ALL" -ge 1 ] && [ "$N_ALL" -le 16 ] ||
    { echo "E2E_BI_N must be 1 to 16 (got $N_ALL)" >&2; exit 2; }
# One leg per server: a --simd family on the CPU, or the whole model on E2E_BI_DEVICE.
if [ -n "${E2E_BI_DEVICE:-}" ]; then
    LEGS="$E2E_BI_DEVICE"
else
    LEGS="${E2E_BI_SIMD:-$(families)}"
fi

CLASSIFIERS="${E2E_BI_CLASSIFIER:-auto}"
BUDGETS="${E2E_BI_PREFILL_BUDGET:-default 12}"
[ -n "${E2E_BI_DEVICE:-}" ] && BUDGETS=default

for model in "$@"; do
    name=$(basename "$model" .gguf)
    for cls in $CLASSIFIERS; do
    for budget in $BUDGETS; do
    for leg in $LEGS; do
        N=$N_ALL
        if [ "$leg" = cuda ]; then
            traits=$(gguf_traits "$model")
            cap=$N
            [[ "$traits" == *f16* ]] && [ "$cap" -gt 8 ] && cap=8
            [[ "$traits" == *moe* ]] && [ "$cap" -gt 7 ] && cap=7
            [ "$cap" -lt "$N" ] &&
                echo "  (${traits//$'\n'/ } on CUDA: $cap requests, not $N:" \
                    "same_kernel_rows' bound)"
            N=$cap
        fi
        if [ -n "${E2E_BI_DEVICE:-}" ]; then
            # A GPU keeps a row's bits within one choice of kernels (row 3-29), so the leg
            # holds every choice still: no step past N rows (the matmuls by the step's rows,
            # same_kernel_rows), and on Vulkan every row on attn.comp, since attn_rows.comp
            # takes a run of 4 or more of one prompt's rows and how the engine cuts a prompt
            # into runs depends on what shares its steps (row 3-60: no scheduling rule removes
            # that without costing TTFT). CUDA's prompt attention is per row at any run
            # length, so its leg runs the default kernels.
            flags=(--device "$leg" --placement single --max-batched-tokens "${E2E_BI_MBT:-$N}")
            what="--device $leg"
            export DAVROS_VK_ATTN_ROWS=0
        else
            flags=(--simd "$leg"); what="--simd $leg"
        fi
        if [ "$cls" != auto ]; then
            flags+=(--classifier "$cls")
            what="$what --classifier $cls"
        fi
        if [ "$budget" != default ]; then
            flags+=(--prefill-budget "$budget")
            what="$what --prefill-budget $budget"
        fi
        start_server "$model" "${flags[@]}" || continue
        alone=$(ask alone)
        mixed1=$(ask mixed)
        mixed2=$(ask mixed)
        if ! stop_server; then
            fail "$name $what: $SERVER_DIED; an infrastructure failure, not a mismatch" \
                "(E2E_SERVER_TIMEOUT raises the limit)"
        elif grep -q '<error\|<no reply>' <<< "$alone$mixed1$mixed2"; then
            fail "$name $what: a request failed"
            grep -m2 '<error\|<no reply>' <<< "$alone$mixed1$mixed2" | cut -c1-160
        elif [ "$mixed1" = "$alone" ] && [ "$mixed2" = "$alone" ]; then
            pass "$name $what: $N requests mixed twice give each one's text and logprobs alone"
        else
            d=$(diff <(echo "$alone") <(echo "$mixed1") | grep -c '^>')
            d2=$(diff <(echo "$alone") <(echo "$mixed2") | grep -c '^>')
            row=$(known_row "$model" "$leg" "$cls")
            if [ -n "$row" ]; then
                known "$name $what: $d and $d2 of $N differ, row $row (blind to all else till then)"
            else
                fail "$name $what: $d and $d2 of $N replies differ from alone"
                differs=$mixed1; [ "$d" -gt 0 ] || differs=$mixed2
                echo "    $(first_gap "$alone" "$differs")"
                diff <(echo "$alone") <(echo "$mixed1") | head -4 | cut -c1-160
            fi
        fi
    done
    done
    done
done

known_part=; [ "$n_known" -gt 0 ] && known_part=", $n_known known"
echo "=== e2e_batch_invariance: $n_pass passed, $n_fail failed$known_part ==="
[ "$n_fail" -eq 0 ]
