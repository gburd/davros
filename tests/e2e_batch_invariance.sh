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
# E2E_BI_SIMD: the families to try (default: those this host's CPU runs; see families below).
# E2E_BI_CLASSIFIER: --classifier formats, each over every leg (default auto; int8 and int4 are
# a known gap, row 3-65).
# Requires real models; not part of `make test`.
# Each reply is compared as its text and every token's logprob (6 significant digits).
# E2E_BI_DEVICE=vulkan|cuda: the GPU legs instead. Each server holds the whole model on that
# device (--placement single); no --simd family loop. The GPU promise is narrower than the
# CPU's: a row's bits hold while every kernel stays the one a smaller step runs
# (same_kernel_rows, ROADMAP 3.18), so a device leg caps each step at N rows
# (--max-batched-tokens N; E2E_BI_N, default 4, inside every module's range) and runs prompt
# attention a row at a time. An N past the weight type's range (F16 on Vulkan: 16) fails.

BIN="./davros"
PORT="${E2E_PORT:-8099}"
[ $# -ge 1 ] || { echo "usage: e2e_batch_invariance.sh <model.gguf>..." >&2; exit 2; }
[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release' first)" >&2; exit 1; }

n_pass=0
n_fail=0
n_known=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
known() { echo "  [KNOWN] $1"; n_known=$((n_known + 1)); }

# 1 when the GGUF has a 2-D blk.* weight in F16 (a projection the CPU runs through its F16
# kernels), else nothing. BF16's one-row kernel below AVX2 is the scalar loop, tn_vec_dot's order.
f16_projections() {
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
if any(n.startswith("blk.") and nd == 2 and t == 1 for n, (nd, t) in types.items()):
    print(1)
PY
}

# A known gap on this leg: "<row>: <cause>" for the row whose fix removes it, or nothing.
# Only a failure is reported as known. Note that a leg with a known gap checks nothing else
# until that row is fixed: any other cause's failure there is reported as the known one.
known_row() {   # model, leg, classifier
    # --classifier int8/int4: one row runs parallel_matmul_i8/i4 (SIMD per block), a batched
    # step tn_matmul_i8/i4_batch (each row dequantized to F32, then tn_vec_dot).
    case "$3" in int8|int4)
        echo "3-65: the --classifier $3 head's one-row and batched kernels"
        return 0 ;;
    esac
    # A CPU leg on RISC-V whose backend is Scalar though not forced: a lone F16 row runs
    # matmul_f16.c's own RVV kernel, a batched step tn_vec_dot. --simd scalar forces both
    # onto tn_vec_dot's order, and x86 below AVX2 runs f16_dot_avx in both (row 3-61).
    [ -z "${E2E_BI_DEVICE:-}" ] && [ "$2" != scalar ] && [ "$SIMD_NAME" = Scalar ] &&
        [ "$(uname -m)" = riscv64 ] || return 0
    [ -n "$(f16_projections "$1")" ] &&
        echo "3-61: the F16 projections' RVV one-row kernel (backend Scalar)"
}

TMP=$(mktemp -d)
SERVER_PID=
SIMD_NAME=   # the server's /v1/config runtime.simd (start_server)
stop_server() {
    [ -n "$SERVER_PID" ] || return 0
    kill -TERM "$SERVER_PID" 2>/dev/null
    wait "$SERVER_PID" 2>/dev/null
    SERVER_PID=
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
    timeout 1200 $BIN --model "$model" --port "$PORT" --server --web-ui off --no-update-check \
        --threads 4 --parallel "$N" --prompt-cache off "$@" > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        if curl -s -o /dev/null --max-time 2 "http://127.0.0.1:$PORT/health" 2>/dev/null; then
            SIMD_NAME=$(curl -s --max-time 5 "http://127.0.0.1:$PORT/v1/config" | python3 -c \
                'import json,sys; print(json.load(sys.stdin)["runtime"]["simd"])' 2>/dev/null)
            return 0
        fi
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
    python3 - "$PORT" "$1" "$N" <<'PY'
import json, sys, threading, urllib.request
port, mode, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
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
                       "temperature": 0, "logprobs": True}).encode()
    rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(rq, timeout=600) as r:
            c = json.load(r)["choices"][0]
        # The text, then each token's logprob: equal lines mean equal bits up to the
        # printed digits, which text alone shows only when an argmax flips.
        lps = " ".join(str(t["logprob"]) for t in c["logprobs"]["content"])
        out[i] = c["message"]["content"].replace("\n", " ") + " | " + lps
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
N="${E2E_BI_N:-$([ -n "${E2E_BI_DEVICE:-}" ] && echo 4 || echo 8)}"
# ask() has 16 prompts.
[ "$N" -ge 1 ] && [ "$N" -le 16 ] || { echo "E2E_BI_N must be 1 to 16 (got $N)" >&2; exit 2; }
# One leg per server: a --simd family on the CPU, or the whole model on E2E_BI_DEVICE.
if [ -n "${E2E_BI_DEVICE:-}" ]; then
    LEGS="$E2E_BI_DEVICE"
else
    LEGS="${E2E_BI_SIMD:-$(families)}"
fi

CLASSIFIERS="${E2E_BI_CLASSIFIER:-auto}"

for model in "$@"; do
    name=$(basename "$model" .gguf)
    for cls in $CLASSIFIERS; do
    for leg in $LEGS; do
        if [ -n "${E2E_BI_DEVICE:-}" ]; then
            # No step past N rows, and prompt attention one row at a time: a run of 4+
            # prompt rows takes another attention kernel, which same_kernel_rows does not
            # cover, and a mixed step chunks a prompt differently from a lone one.
            flags=(--device "$leg" --placement single --max-batched-tokens "$N")
            what="--device $leg"
            export DAVROS_VK_ATTN_ROWS=0 DAVROS_CU_ATTN_ROWS=0
        else
            flags=(--simd "$leg"); what="--simd $leg"
        fi
        if [ "$cls" != auto ]; then
            flags+=(--classifier "$cls")
            what="$what --classifier $cls"
        fi
        start_server "$model" "${flags[@]}" || continue
        alone=$(ask alone)
        mixed1=$(ask mixed)
        mixed2=$(ask mixed)
        stop_server
        if grep -q '<error\|<no reply>' <<< "$alone$mixed1$mixed2"; then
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
                diff <(echo "$alone") <(echo "$mixed1") | head -4 | cut -c1-160
            fi
        fi
    done
    done
done

known_part=; [ "$n_known" -gt 0 ] && known_part=", $n_known known"
echo "=== e2e_batch_invariance: $n_pass passed, $n_fail failed$known_part ==="
[ "$n_fail" -eq 0 ]
