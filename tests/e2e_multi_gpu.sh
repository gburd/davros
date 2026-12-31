#!/usr/bin/env bash
# tests/e2e_multi_gpu.sh: a server with the model's layers over several
# GPUs (--device a,b[,...], ROADMAP 5.6, 2026-11-25). Checks:
#   - the golden prompt's reply names Paris and equals the first device's
#     alone, token for token (greedy; devices of one model run the same
#     kernels, so the split moves only where hidden states are stored).
#     Devices of different models (floki's Iris Xe and RTX) pick other
#     kernels (subgroup size, cooperative matrices) and round differently,
#     so with them the replies are checked for Paris only;
#   - an explicit split (--gpu-layers n1,n2,...) lands as given in /v1/config
#     features.placement.parts, devices gpu0, gpu1, ..., gpu_layers all of
#     them;
#   - /metrics reports each GPU's busy time (davros_gpu_busy_seconds_total
#     and davros_part_busy_seconds_total per gpu<k>);
#   - the defaults a user gets (the measured split, --placement auto, the
#     default batch, no kernel switch) at --parallel 8: the split is logged,
#     one request's reply equals the first device's alone, and on Vulkan so
#     do 8 concurrent replies;
#   - the layer pipeline (--placement layers, a group per device) gives 8
#     concurrent greedy replies equal to --placement single's (the parts in
#     turn) with the step rows and, on CUDA, the attention kernel held
#     where the kernels give the same bits; every GPU's device thread ran
#     jobs; /v1/config features.placement.groups is the device count;
#   - tensor parallel (--tensor-parallel, ROADMAP 5.6): on CUDA, the list
#     as one group gives the golden reply equal to the first device's
#     alone, or parts from it at a near tie, which is printed (near_tie()
#     below); /v1/config's one part names the group's size and lists its
#     devices, and /metrics has a busy line for each of its GPUs; on a
#     backend without it (Vulkan), the flag is refused with the reason;
#     without a list it is refused too;
#   - a split that does not sum to the model's layers is refused, and so
#     are a list of counts without a device list, one count with one, and
#     a device listed twice (vulkan:0,vulkan:00).
# E2E_DEVICES: the device list (default: the first two devices of
# E2E_DEVICE's kind, vulkan, cuda or hip, that --list-devices shows, llvmpipe
# last: it is slow). Skips (exit 0) with fewer than two.
# Usage: tests/e2e_multi_gpu.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_multi_gpu.sh <model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
DEV="${E2E_DEVICE:-vulkan}"
PORT=${E2E_PORT:-$((23000 + $$ % 9000))}
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
stop_server() {
    [ -n "$SERVER_PID" ] && { kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; }
    SERVER_PID=
}
trap 'stop_server; rm -rf "$TMP"' EXIT

[ -x "$BIN" ] || { echo "FAIL: $BIN not found" >&2; exit 1; }
"$BIN" --list-devices > "$TMP/devices.txt" 2>&1
want=$(case $DEV in cuda) echo CUDA;; hip) echo HIP;; *) echo Vulkan;; esac)
if [ -z "${E2E_DEVICES:-}" ]; then
    # This kind's section of --list-devices: "N <Kind> devices" then "i: name" lines.
    idx=$(awk -v k="$want" '$2 == k && $3 ~ /^device/ { on = 1; next } on && /^[0-9]+: / { print } on && !/^[0-9]+: / { on = 0 }' \
          "$TMP/devices.txt" | sort -t: -k2 | awk -F: '{ print ($2 ~ /llvmpipe/ ? "z" : "a") " " $1 }' | sort |
          awk '{ print $2 }' | head -2)
    [ "$(echo "$idx" | grep -c .)" -ge 2 ] || { echo "  (skipped: fewer than two $want devices)"; exit 0; }
    E2E_DEVICES=$(echo "$idx" | sed "s/^/$DEV:/" | paste -sd, -)
fi
FIRST=${E2E_DEVICES%%,*}
echo "  devices: $E2E_DEVICES"
# SAME=1 when every listed device has the first one's name in --list-devices.
dev_name() {   # kind:index -> the device's name
    awk -v k="$want" -v i="${1#*:}" '$2 == k && $3 ~ /^device/ { on = 1; next }
        on && /^[0-9]+: / { if ($1 == i ":") { sub(/^[0-9]+: /, ""); print; exit } next }
        on { on = 0 }' \
        "$TMP/devices.txt"
}
SAME=1
for d in $(echo "$E2E_DEVICES" | tr ',' ' '); do
    [ "$(dev_name "$d")" = "$(dev_name "$FIRST")" ] || SAME=0
done
[ "$SAME" = 1 ] || echo "  (mixed devices: replies are checked for Paris, not against $FIRST alone)"
# same_as <name> <want> <got>: pass when got equals want, or, on mixed
# devices, when got names Paris (one prompt) or every reply came (eight).
same_as() {
    if [ "$2" = "$3" ] && ! grep -q '<no reply>' <<< "$3"; then pass "$1"; return; fi
    if [ "$SAME" = 0 ] && ! grep -q '<no reply>' <<< "$3" &&
       { [ "$(echo "$3" | grep -c .)" = 8 ] || grep -q Paris <<< "$3"; }; then
        pass "$1 (mixed devices: not compared)"; return
    fi
    fail "$1"; diff <(echo "$2") <(echo "$3") | head -8
}

start_server() {   # extra args...
    timeout 900 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --metrics --no-update-check "$@" \
        > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 600); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    fail "server ($*) never became ready:"; tail -5 "$TMP/server.log"
    stop_server   # a slow start would hold the port for the next server
    return 1
}
ask() {
    curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
        -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":24,"temperature":0}' |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"], end="")' 2>/dev/null
}
# ask_top: ask's prompt with ignore_eos and the raw log-probabilities of 20
# tokens a position (JSON). A reply that stops lists no entry for its stop
# token; ignore_eos keeps the position where the other reply went on.
ask_top() {
    curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],
             "max_tokens":24,"temperature":0,"ignore_eos":true,"logprobs":true,
             "top_logprobs":20}'
}
# near_tie <one> <group> (ask_top files): finds the first position where the
# two sides' most likely tokens differ and prints both tokens and how far one
# GPU puts its own above the group's. Succeeds when that is at most TIE nats:
# a decode step rounds its activations to 8 bits, a group's ranks each their
# own slice. 0.65 is the 99.9th percentile (0.639) of how far two GPUs moved
# one GPU's top two over 10200 decode rows of SmolLM2-135M Q8_0; one GPU's own
# decode steps against its prompt steps: 0.592 (row 1-161).
# This check is a weak one. Of 84 wrong weight slices planted in rank 1 it
# fails 31: all 14 that hit every layer, 17 of 70 that hit one. The limit lets
# 21 through as near ties, and 32 give one GPU's reply. test_cu_model's
# tensor_parallel(), which compares logits, is the check for a wrong slice.
TIE=0.65
near_tie() {
    python3 - "$1" "$2" "$TIE" <<'PY'
import json, sys
one, group = (json.load(open(p))["choices"][0]["logprobs"]["content"] for p in sys.argv[1:3])
for i, (a, b) in enumerate(zip(one, group)):
    top = {t["token"]: t["logprob"] for t in a["top_logprobs"]}
    x, y = (max(e["top_logprobs"], key=lambda t: t["logprob"])["token"] for e in (a, b))
    if x == y:
        continue
    if y not in top:
        print(f"token {i}: one GPU {x!r}, the group {y!r}, not among one GPU's 20")
        sys.exit(1)
    lead = top[x] - top[y]
    print(f"token {i}: one GPU puts {x!r} {lead:.3f} nats above the group's {y!r}")
    sys.exit(lead > float(sys.argv[3]))
print("no token at which the two sides' most likely tokens differ")
sys.exit(1)
PY
}
placement() {
    curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c '
import json, sys
p = json.load(sys.stdin)["features"]["placement"]
print(",".join(p["devices"]), ",".join(str(x["layers"]) for x in p.get("parts", [])), p["gpu_layers"])'
}
# 8 prompts at once; one reply per line, in request order.
ask8() {
    python3 - "$PORT" <<'PY'
import json, sys, threading, urllib.request
port = sys.argv[1]
qs = ["What is the capital of France?", "Write one sentence about the sea.", "List three colours.",
      "Explain gravity to a child in one sentence.", "Name a large animal.", "What is 2 + 2?",
      "Say hello in Spanish.", "Describe the sky."]
out = [None] * len(qs)
def go(i):
    body = json.dumps({"messages": [{"role": "user", "content": qs[i]}], "max_tokens": 32,
                       "temperature": 0}).encode()
    rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                {"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=600) as r:
        out[i] = json.load(r)["choices"][0]["message"]["content"].replace("\n", " ")
ts = [threading.Thread(target=go, args=(i,)) for i in range(len(qs))]
for t in ts: t.start()
for t in ts: t.join()
print("\n".join(o if o is not None else "<no reply>" for o in out))
PY
}
# The model's layer count, from its GGUF header (<arch>.block_count).
N_LAYERS=$(python3 - "$MODEL" <<'PY'
import struct, sys
f = open(sys.argv[1], "rb"); f.read(8); nt, nkv = struct.unpack("<QQ", f.read(16))
def s(): n, = struct.unpack("<Q", f.read(8)); return f.read(n).decode()
def v(t):
    if t in (0, 1, 7): return f.read(1)[0]
    if t in (2, 3): return struct.unpack("<H", f.read(2))[0]
    if t in (4, 5, 6): return struct.unpack("<I", f.read(4))[0]
    if t == 8: return s()
    if t == 9:
        et, = struct.unpack("<I", f.read(4)); n, = struct.unpack("<Q", f.read(8)); [v(et) for _ in range(n)]; return None
    return struct.unpack("<Q", f.read(8))[0]
for _ in range(nkv):
    k = s(); t, = struct.unpack("<I", f.read(4)); x = v(t)
    if k.endswith(".block_count"): print(x); break
PY
)
[ -n "$N_LAYERS" ] || { fail "no block_count in $MODEL"; exit 1; }
# An explicit split: the layers shared out evenly, the first device one
# more than its share (so the split differs from the measured one), the
# remainder on the last; and what /v1/config should then report.
ND=$(echo "$E2E_DEVICES" | tr ',' '\n' | grep -c .)
SHARE=$((N_LAYERS / ND)); SPLIT=$((SHARE + 1)); LEFT=$((N_LAYERS - SPLIT))
for _ in $(seq 2 $((ND - 1))); do SPLIT="$SPLIT,$SHARE"; LEFT=$((LEFT - SHARE)); done
SPLIT="$SPLIT,$LEFT"
GPUS=$(seq 0 $((ND - 1)) | sed 's/^/gpu/' | paste -sd, -)

# Reference: the first device alone.
start_server --device "$FIRST" --gpu-layers all --placement single || exit 1
ref=$(ask)
[ "$DEV" = cuda ] && ask_top > "$TMP/one.json"
stop_server

start_server --device "$E2E_DEVICES" --gpu-layers "$SPLIT" || exit 1
got=$(ask)
pl=$(placement)
curl -s "http://127.0.0.1:$PORT/metrics" > "$TMP/metrics.txt"
stop_server
case "$got" in
    *Paris*) pass "layers over $E2E_DEVICES: the golden prompt names Paris" ;;
    *) fail "layers over $E2E_DEVICES: reply $got" ;;
esac
same_as "the reply equals $FIRST alone" "$ref" "$got"
if [ "$pl" = "$GPUS $SPLIT $N_LAYERS" ]; then
    pass "/v1/config placement: devices $GPUS, parts $SPLIT layers, gpu_layers $N_LAYERS"
else fail "/v1/config placement: $pl (want $GPUS $SPLIT $N_LAYERS)"; fi
busy=$(sed -n 's/^davros_gpu_busy_seconds_total{device="gpu[0-9]*",[^}]*} //p' "$TMP/metrics.txt")
if [ "$(echo "$busy" | grep -c .)" = "$ND" ] &&
   python3 -c 'import sys; sys.exit(0 if all(float(x) > 0 for x in sys.argv[1:]) else 1)' $busy 2>/dev/null; then
    pass "/metrics: every GPU busy ($(grep '^davros_gpu_busy' "$TMP/metrics.txt" | tr '\n' ' '))"
else
    fail "/metrics GPU busy: $(grep davros_gpu_busy "$TMP/metrics.txt")"
fi

# The configuration a user gets: the measured split, --placement auto, the
# default --max-batched-tokens and no kernel switch, against the first
# device alone. One request at a time, the reply equals it on every
# backend. On Vulkan so do 8 concurrent replies through the pipeline. On
# CUDA and HIP they need not: the prompt-run attention kernel
# (cu_attention_rows) rounds differently from the one-row kernel, and
# arrival decides how prompts are cut into runs, so 1-2 of 8 concurrent
# greedy replies differ from one T4's (as on master's CPU+GPU split); the
# kernel-controlled compare below covers the pipeline there.
if [ "$DEV" = vulkan ]; then
    start_server --device "$FIRST" --gpu-layers all --placement single --parallel 8 || exit 1
    one8=$(ask8)
    stop_server
fi
start_server --device "$E2E_DEVICES" --parallel 8 || exit 1
got=$(ask)
[ "$DEV" = vulkan ] && def8=$(ask8)
stop_server
mode=$(grep -E '^\[placement\] (single|layers) over' "$TMP/server.log" | tail -1)
if grep -q '^\[placement\] layers over the devices:' "$TMP/server.log"; then
    split=$(grep '^\[placement\] layers over the devices:' "$TMP/server.log")
    same_as "measured split, defaults: the reply equals $FIRST alone ($split; $mode)" "$ref" "$got"
else
    fail "measured split, defaults: $(grep '^\[placement\]' "$TMP/server.log" | tail -3)"
fi
[ "$DEV" = vulkan ] &&
    same_as "measured split, defaults: 8 concurrent replies equal $FIRST alone ($mode)" \
        "$one8" "$def8"
# The one-device check (ROADMAP 5.6, review F14): a measured split's start
# ends with exactly one of its three outcomes in the log.
one='^\[placement\] ([0-9]+ rows a step: .* on the list, .* alone|.* alone cannot hold the model'
one="$one|.* not compared: )"
outcomes=$(grep -cE "$one" "$TMP/server.log")
if [ "$outcomes" = 1 ]; then
    pass "one device against the list: $(grep -m1 -E "$one" "$TMP/server.log" | cut -c13-120)"
else
    fail "one device against the list: $outcomes outcome lines (want 1)"
fi

# The kernel-controlled check: the pipeline against the parts in turn,
# with every step inside the rows the kernels give the same bits for. 16
# rows a step keeps every
# step inside the rows a GPU kernel gives the same bits for (see
# e2e_gpu_split.sh); CUDA's F16/K-quant cuBLAS switch needs 7. CUDA's
# attention kernel depends only on whether a row returns logits, not on how
# a prompt is cut into runs (test_cu_model part 15). Vulkan's attn_rows.comp
# still takes runs of 4 or more rows of one prompt, and the pipeline's half
# groups cut prompts into other runs than the serial steps do, so a near tie
# flips: on floki's Iris Xe + RTX 1-4 of 8 replies differed (and 1-2 of 8
# between two serial runs), none with DAVROS_VK_ATTN_ROWS=0 (2026-11-29),
# which keeps every row on the one-row kernel for this comparison: a GPU
# keeps a row's bits within one choice of kernels (rows 3-29 and 3-60).
ROWS="--max-batched-tokens 16"
[ "$DEV" = cuda ] || [ "$DEV" = hip ] && ROWS="--max-batched-tokens 7"
[ "$DEV" = vulkan ] && export DAVROS_VK_ATTN_ROWS=0
start_server --device "$E2E_DEVICES" --gpu-layers "$SPLIT" --parallel 8 $ROWS --placement single || exit 1
serial=$(ask8)
stop_server
start_server --device "$E2E_DEVICES" --gpu-layers "$SPLIT" --parallel 8 $ROWS --placement layers || exit 1
piped=$(ask8)
curl -s "http://127.0.0.1:$PORT/metrics" > "$TMP/metrics8.txt"
groups=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c \
    'import json,sys; print(json.load(sys.stdin)["features"]["placement"].get("groups", 0))')
stop_server
if [ "$groups" = "$ND" ]; then
    pass "pipeline: a group per device ($groups)"
else
    fail "pipeline groups: $groups for $ND devices"
fi
unset DAVROS_VK_ATTN_ROWS
if [ "$piped" = "$serial" ] && ! grep -q '<no reply>' <<< "$piped"; then
    pass "pipeline over the GPUs: 8 concurrent replies equal the parts in turn"
else
    fail "pipeline replies differ from the parts in turn"
    diff <(echo "$serial") <(echo "$piped") | head -8
fi
jobs=$(sed -n 's/^davros_device_jobs_total{device="gpu[0-9]*"} //p' "$TMP/metrics8.txt")
if [ "$(echo "$jobs" | grep -c .)" = "$ND" ] && ! echo "$jobs" | grep -qx 0; then
    pass "pipeline: each GPU's device thread ran jobs ($(echo "$jobs" | paste -sd' ' -))"
else
    fail "pipeline device jobs: $(grep '^davros_device_jobs' "$TMP/metrics8.txt" | tr '\n' ' ')"
fi

timeout 120 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
    --device "$E2E_DEVICES" --gpu-layers "$(seq 1 "$ND" | sed 's/.*/1/' | paste -sd, -)" > "$TMP/bad.log" 2>&1
rc=$?
if [ "$rc" = 1 ] && grep -q 'one count per --device entry' "$TMP/bad.log"; then
    pass "a split that does not sum to the layers is refused"
else
    fail "bad split: rc=$rc $(tail -2 "$TMP/bad.log")"
fi
timeout 120 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
    --device "$FIRST" --gpu-layers "$SPLIT" > "$TMP/bad2.log" 2>&1
rc=$?
if [ "$rc" = 1 ] && grep -q 'needs a --device list' "$TMP/bad2.log"; then
    pass "a list of counts with one device is refused"
else
    fail "counts with one device: rc=$rc $(tail -2 "$TMP/bad2.log")"
fi

timeout 120 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
    --device "$E2E_DEVICES" --gpu-layers 6 > "$TMP/bad3.log" 2>&1
rc=$?
if [ "$rc" = 1 ] && grep -q 'with a device list: give one count per device' "$TMP/bad3.log"; then
    pass "one count with a device list is refused"
else
    fail "one count with a device list: rc=$rc $(tail -2 "$TMP/bad3.log")"
fi
# Tensor parallel over the whole list.
if [ "$DEV" = cuda ]; then
    start_server --device "$E2E_DEVICES" --tensor-parallel "$ND" --parallel 2 || exit 1
    tp_reply=$(ask)
    ask_top > "$TMP/group.json"
    parts_py='import json,sys
p = json.load(sys.stdin)["features"]["placement"].get("parts", [])
print(len(p), p[0]["tensor_parallel"] if p else 0, len(p[0].get("devices", [])) if p else 0)'
    tp_parts=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c "$parts_py")
    busy_re='s/^davros_gpu_busy_seconds_total{device="gpu[0-9]*",[^}]*} //p'
    tp_busy=$(curl -s "http://127.0.0.1:$PORT/metrics" | sed -n "$busy_re")
    stop_server
    if [ "$tp_reply" = "$ref" ] && [ "$tp_parts" = "1 $ND $ND" ]; then
        pass "tensor parallel over $ND GPUs: one part of $ND devices, the reply equals $FIRST's"
    elif [ "$tp_parts" = "1 $ND $ND" ] && tie=$(near_tie "$TMP/one.json" "$TMP/group.json"); then
        pass "tensor parallel over $ND GPUs: one part of $ND devices, the replies part at a near\
 tie ($tie; limit $TIE)"
    else
        fail "tensor parallel: parts '$tp_parts', reply '$tp_reply' against '$ref'\
 ($(near_tie "$TMP/one.json" "$TMP/group.json" 2>&1 | tail -1); limit $TIE)"
    fi
    all_pos='import sys; sys.exit(0 if all(float(x) > 0 for x in sys.argv[1:]) else 1)'
    # shellcheck disable=SC2086 # one argument per busy line
    if [ "$(echo "$tp_busy" | grep -c .)" = "$ND" ] &&
       python3 -c "$all_pos" $tp_busy 2>/dev/null; then
        pass "tensor parallel: /metrics has every GPU of the group busy"
    else
        fail "tensor parallel /metrics GPU busy: '$(echo "$tp_busy" | tr '\n' ' ')'"
    fi
else
    timeout 120 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
        --device "$E2E_DEVICES" --tensor-parallel "$ND" > "$TMP/bad5.log" 2>&1
    rc=$?
    if [ "$rc" = 1 ] && grep -q 'runs tensor parallel' "$TMP/bad5.log"; then
        pass "--tensor-parallel on $DEV is refused with the reason"
    else
        fail "--tensor-parallel on $DEV: rc=$rc $(tail -2 "$TMP/bad5.log")"
    fi
fi
timeout 120 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
    --device "$FIRST" --tensor-parallel 2 > "$TMP/bad6.log" 2>&1
rc=$?
if [ "$rc" = 1 ] && grep -q 'needs a --device list' "$TMP/bad6.log"; then
    pass "--tensor-parallel without a device list is refused"
else
    fail "--tensor-parallel without a list: rc=$rc $(tail -2 "$TMP/bad6.log")"
fi
# The first device twice, the second time with a leading zero (needs an
# indexed first entry, as the default list has).
case $FIRST in
*:*)
    timeout 120 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
        --device "$FIRST,${FIRST%%:*}:0${FIRST#*:}" > "$TMP/bad4.log" 2>&1
    rc=$?
    if [ "$rc" = 1 ] && grep -q 'is listed twice' "$TMP/bad4.log"; then
        pass "a device listed twice (index with a leading zero) is refused"
    else
        fail "device listed twice: rc=$rc $(tail -2 "$TMP/bad4.log")"
    fi
    ;;
esac

echo ""
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" -eq 0 ]
