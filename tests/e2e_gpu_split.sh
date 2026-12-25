#!/usr/bin/env bash
# tests/e2e_gpu_split.sh — a server with the model split between the CPU
# and the GPU (--device vulkan or cuda, --gpu-layers N, 2026-11-15) answers like a
# CPU server. Checks:
#   - the golden prompt's reply names Paris;
#   - the reply equals a CPU-only server's, token for token (greedy, so the
#     model must be F16: the CPU runs Q8_0 projections on 8-bit activations,
#     a GPU without fast integer dots on f32 ones, and SmolLM2-135M Q8_0's
#     golden reply then flips a near tie at token 11, 2026-12-02);
#   - /v1/config features.device says vulkan with gpu_layers N, and its
#     kernels object holds the module's keys (row 3-131), which the
#     server's [kernels] line prints;
#   - /metrics reports GPU busy time, and each part's busy time
#     (davros_part_busy_seconds_total, device cpu0 and gpu0);
#   - --gpu-layers 0 serves on the CPU (features.device.kind cpu);
#   - the CPU part's KV obeys --kv-ram-fraction: with a tiny fraction the
#     budget is one host context (512 positions, kv_strategy's floor), so
#     two slots get 256 positions each (the [CPU] line, /v1/config
#     context_length), and four (128 each, under the 256 floor) are refused;
#     the two-slot cut warns on stderr, and with --ctx-size 512 given it
#     refuses to start (row 5-224);
#   - the layer pipeline (--parallel 8 --placement layers: the CPU part of
#     one group beside the GPU part of the other): 8 concurrent greedy
#     requests give the same replies as with --placement single (the parts
#     one after the other), and both device threads (cpu0, gpu0) report busy
#     time; with --spec ngram it keeps drafts;
#   - --draft-model with --draft-threads 1 beside the pipeline: its replies;
#   - --placement data (the whole model on the CPU and on the GPU, each
#     serving its own requests): the startup probe is logged, 8 concurrent
#     greedy replies are the CPU server's or the all-GPU server's for that
#     prompt (each request is served whole on one device), and
#     davros_placement_requests_total counts 8;
#   - auto on llvmpipe (a GPU much slower than the CPU) serves on the CPU
#     alone, unless --gpu-layers all is given;
#   - auto's layer split comes from the placement cache on a second start,
#     and a probe cut by its time budget is not cached;
#   - with DAVROS_GPU_SPLIT_IQ_MODEL (an IQ2_XS SmolLM2-1.7B), auto on
#     llvmpipe with 1.4 GB free sizes the GPU part by its Q8_0 copy and
#     splits by layers (the file alone would fit);
#   - with DAVROS_GPU_SPLIT_QKNORM_MODEL (Qwen3-0.6B, whose QK-norm the CPU's
#     parts run since row 5-233), auto on llvmpipe with 1.0 GB free weighs
#     the layer splits against the CPU alone, and --gpu-layers 14 splits it
#     and serves with both parts busy;
#   - with DAVROS_GPU_SPLIT_LFM2_MODEL (tools/mktiny_lfm2.py's tiny, row
#     5-271), --gpu-layers 3 is refused with the CPU parts' reason, and auto
#     serves on the GPU alone when the model fits it whole and on the CPU
#     alone when it does not.
#   - row 3-147: auto with the model whole on the GPU and --parallel 4 probes a part that
#     pages its KV; with the cached pick set to the GPU alone, /v1/config shows
#     --placement single's capacity (context, positions, block size, admission) and the
#     same reply; set to data, the part is made once, with the fixed table (a probe that
#     picks data makes the paged part again); data that the CPU's KV budget refuses leaves
#     the GPU alone, paged.
# Skips (exit 0) when ./davros has no module or device for E2E_DEVICE.
# E2E_DEVICE=cuda (2026-11-21) runs the same checks on davros-cuda.so,
# E2E_DEVICE=hip on davros-hip.so (the same sources); the llvmpipe checks
# are Vulkan's only.
# Usage: tests/e2e_gpu_split.sh <model.gguf> [gpu-layers, default 12]
# The model must be F16 (general.file_type 1); any other file is refused
# (exit 2): the token-for-token checks, and the RAM figure the llvmpipe
# check pins (sized for SmolLM2-135M F16's part), assume it.
set -u
MODEL="${1:?usage: e2e_gpu_split.sh <model.gguf> [gpu-layers]}"
GL="${2:-12}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
DEV="${E2E_DEVICE:-vulkan}"
KIND=${DEV%%:*}   # vulkan, cuda or hip: what /v1/config names, without the index
PORT=$((23000 + $$ % 10000))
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

[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release VULKAN=1' first)" >&2; exit 1; }
# general.file_type from the GGUF header (1: mostly F16).
ftype=$(python3 - "$MODEL" <<'PY'
import struct, sys
f = open(sys.argv[1], "rb")
if f.read(4) != b"GGUF":
    sys.exit("not a GGUF file")
_, _, n_kv = struct.unpack("<IQQ", f.read(20))
def s():
    n, = struct.unpack("<Q", f.read(8))
    return f.read(n)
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
    k = s()
    t, = struct.unpack("<I", f.read(4))
    if k == b"general.file_type" and t in (4, 5):
        print(struct.unpack("<I", f.read(4))[0])
        sys.exit(0)
    skip(t)
print("none")
PY
)
if [ "$ftype" != 1 ]; then
    echo "FAIL: $MODEL is not an F16 model (general.file_type $ftype); this test needs one" \
         "(models/smollm2.gguf, SmolLM2-135M-Instruct-f16.gguf)" >&2
    exit 2
fi
"$BIN" --list-devices > "$TMP/devices.txt" 2>&1
want=$(case $KIND in cuda) echo CUDA;; hip) echo HIP;; *) echo Vulkan;; esac)
if ! grep -q "^[0-9]* $want device" "$TMP/devices.txt"; then
    echo "  (skipped: $(grep -m1 "^No $want" "$TMP/devices.txt" || echo "no $want device"))"
    exit 0
fi

start_server() {   # extra args... (and E2E_SERVER_ARGS, e.g. --isolate-engine)
    # shellcheck disable=SC2086  # E2E_SERVER_ARGS is a flag list
    timeout 900 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --metrics \
        --no-update-check ${E2E_SERVER_ARGS:-} "$@" > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 "${READY_TRIES:-240}"); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    fail "server ($*) never became ready:"; tail -5 "$TMP/server.log"
    stop_server   # a slow start would hold the port for the next server
    return 1
}

ask() {   # -> reply content
    curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
        -d '{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":24,"temperature":0}' |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"], end="")' 2>/dev/null
}

ctx_len() {   # -> the server's context per request (/v1/config model.context_length)
    curl -s --max-time 10 "http://127.0.0.1:$PORT/v1/config" |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["model"]["context_length"])'
}

device() {   # -> "kind gpu_layers"
    curl -s "http://127.0.0.1:$PORT/v1/config" |
        python3 -c 'import json,sys; d=json.load(sys.stdin)["features"]["device"]; print(d["kind"], d["gpu_layers"])'
}

# Reference: the CPU.
start_server || exit 1
ref=$(ask)
stop_server

start_server --device "$DEV" --gpu-layers "$GL" || exit 1
got=$(ask)
case "$got" in
    *Paris*) pass "split server: the golden prompt names Paris" ;;
    *) fail "split server reply: $got" ;;
esac
if [ "$got" = "$ref" ]; then
    pass "split reply equals the CPU server's"
else
    fail "split reply differs from the CPU's"
    echo "    cpu:   $ref"
    echo "    split: $got"
fi
if [ "$(device)" = "$KIND $GL" ]; then pass "/v1/config device: $KIND, gpu_layers $GL"
else fail "/v1/config device: $(device)"; fi
# Row 3-131: the kernels the GPU part runs, as an object of the module's keys.
kern=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c '
import json, sys
k = json.load(sys.stdin)["features"]["device"]["kernels"]
want = {"vulkan": "coopmat", "cuda": "kq_gemm", "hip": "kq_gemm"}[sys.argv[1]]
ok = isinstance(k, dict) and want in k and any(x.startswith("prompt_") for x in k)
print(("ok " if ok else "bad ") + json.dumps(k, sort_keys=True))' "$KIND" 2>&1)
case "$kern" in
    ok*) pass "/v1/config device.kernels: ${kern#ok }" ;;
    *) fail "/v1/config device.kernels: $kern" ;;
esac
curl -s "http://127.0.0.1:$PORT/metrics" > "$TMP/metrics.txt"
if grep -q '^davros_gpu_busy_seconds_total{' "$TMP/metrics.txt"; then
    pass "/metrics davros_gpu_busy_seconds_total present"
else
    fail "no GPU busy metric"
fi
part_busy() { sed -n "s/^davros_part_busy_seconds_total{device=\"$1\",layers=\"[0-9-]*\"} //p" "$TMP/metrics.txt"; }
if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 and float(sys.argv[2]) > 0 else 1)' \
     "$(part_busy cpu0)" "$(part_busy gpu0)" 2>/dev/null; then
    pass "/metrics part busy: $(grep '^davros_part_busy' "$TMP/metrics.txt" | tr '\n' ' ')"
else
    fail "/metrics part busy: $(grep davros_part_busy "$TMP/metrics.txt")"
fi
stop_server   # stdout reaches the log file when the server exits
if grep -q "^\[kernels\] $KIND (.*), layers [0-9]*-[0-9]*: .*prompt_" "$TMP/server.log"; then
    kl=$(grep "^\[kernels\] $KIND " "$TMP/server.log" | head -1 | cut -c1-160)
    pass "the kernels are logged: $kl"
else
    fail "no [kernels] line for the $KIND part in the log"
fi
if grep -q "\[GPU\].*layers" "$TMP/server.log"; then
    pass "the split is announced: $(grep '\[GPU\]' "$TMP/server.log" | head -1)"
else
    fail "no [GPU] split line in the log"
fi

start_server --device "$DEV" --gpu-layers 0 || exit 1
if [ "$(device)" = "cpu 0" ]; then pass "--gpu-layers 0: served on the CPU"
else fail "--gpu-layers 0: device $(device)"; fi
case "$(ask)" in
    *Paris*) pass "--gpu-layers 0: Paris" ;;
    *) fail "--gpu-layers 0 reply" ;;
esac
stop_server

# 1e-6 of free RAM stays under the one-context floor (512 positions) up to
# about 14 TB free for SmolLM2-135M's 18 CPU layers (28 KB of KV a
# position); 1e-4 did not on a 186 GB host (354 positions a slot).
TINY=(--device "$DEV" --gpu-layers "$GL" --kv-ram-fraction 0.000001)
start_server "${TINY[@]}" --parallel 2 || exit 1
ctx=$(curl -s "http://127.0.0.1:$PORT/v1/config" |
      python3 -c 'import json,sys; print(json.load(sys.stdin)["model"]["context_length"])')
case "$(ask)" in
    *Paris*) paris=1 ;;
    *) paris=0 ;;
esac
stop_server
if [ "$ctx" = 256 ] && [ "$paris" = 1 ] &&
   grep -q '^\[CPU\] context per request 256 tokens' "$TMP/server.log" &&
   grep -q '^Warning: the CPU part.s KV budget cuts the context per request' "$TMP/server.log"; then
    pass "CPU part's KV within --kv-ram-fraction: $(grep '^\[CPU\]' "$TMP/server.log")"
else
    fail "CPU part's KV budget: context_length $ctx, Paris $paris, $(grep -E '^\[(CPU|GPU)\]' "$TMP/server.log")"
fi
timeout 120 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check "${TINY[@]}" \
    --parallel 4 > "$TMP/refused.log" 2>&1
rc=$?
if [ "$rc" = 1 ] && grep -q 'CPU layers for 4 requests does not fit' "$TMP/refused.log"; then
    pass "a CPU part whose KV cannot fit is refused"
else
    fail "CPU part over budget: rc=$rc $(tail -3 "$TMP/refused.log")"
fi
# Row 5-224: the same cut below an explicit --ctx-size refuses the start.
timeout 120 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check "${TINY[@]}" \
    --parallel 2 --ctx-size 512 > "$TMP/refused.log" 2>&1
rc=$?
if [ "$rc" = 1 ] && grep -q '^Error: --ctx-size 512: the CPU part.s KV budget holds 256' \
       "$TMP/refused.log"; then
    pass "a cut below an explicit --ctx-size is refused"
else
    fail "--ctx-size 512 cut: rc=$rc $(tail -3 "$TMP/refused.log")"
fi

# The 8-request checks compare replies across servers whose steps group
# the requests differently. The GPU's kernels give a row the same bits
# only while a step holds at most 16 rows; eight prompts prefilled at once
# exceed that, and a near-tie token then depends on the grouping (a
# timing-dependent failure). 16 rows per step keeps every check inside it.
ROWS16="--max-batched-tokens 16"
# On CUDA that bound holds for Q8_0 only: F16 and K-quant projections take
# cuBLAS from 8 rows, so the serial split's 8-row steps and the pipeline's
# 4-row group steps ran different kernels, and a near tie flipped
# (SmolLM2-1.7B Q4_K_M from davros --quantize failed 3 of 5 runs,
# 2026-11-24). The bound is what same_kernel_rows reports for the model, 7
# for those weights, so CUDA steps hold at most 7 rows: the production
# kernels, inside their invariant rows. The engine promises invariance
# only for draft rows (ROADMAP 3.18), not across groupings.
[ "$KIND" = cuda ] || [ "$KIND" = hip ] && ROWS16="--max-batched-tokens 7"
ask8() {   # [rep] -> 8 replies, one per line, in request order (sent at once); rep: prompts
    # that ask for a repeat, which prompt lookup can draft
    python3 - "$PORT" "${1:-}" <<'PY'
import json, sys, threading, urllib.request
port = sys.argv[1]
qs = ["What is the capital of France?", "Write one sentence about the sea.", "List three colours.",
      "Explain gravity to a child in one sentence.", "Name a large animal.", "What is 2 + 2?",
      "Say hello in Spanish.", "Describe the sky."]
if sys.argv[2] == "rep":
    qs = ["Repeat exactly: alpha beta gamma delta alpha beta gamma delta %d" % i for i in range(8)]
out = [None] * len(qs)
def go(i):
    body = json.dumps({"messages": [{"role": "user", "content": qs[i]}], "max_tokens": 32,
                       "temperature": 0}).encode()
    rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                {"Content-Type": "application/json"})
    with urllib.request.urlopen(rq, timeout=300) as r:
        out[i] = json.load(r)["choices"][0]["message"]["content"].replace("\n", " ")
ts = [threading.Thread(target=go, args=(i,)) for i in range(len(qs))]
for t in ts: t.start()
for t in ts: t.join()
print("\n".join(o if o is not None else "<no reply>" for o in out))
PY
}
start_server --device "$DEV" --gpu-layers "$GL" --parallel 8 $ROWS16 --placement single || exit 1
serial=$(ask8)
paged_line=$(grep -c '^\[GPU\] KV in blocks' "$TMP/server.log")
paged_ctx=$(ctx_len)
stop_server
# Row 3-13: the split's parts page their KV (the [GPU] blocks line); --kv-disk-dir keeps
# each slot's whole context (the fixed table), and the replies are the same.
start_server --device "$DEV" --gpu-layers "$GL" --parallel 8 $ROWS16 --placement single \
    --kv-disk-dir "$TMP/kvd" || exit 1
fixed=$(ask8)
fixed_line=$(grep -c '^\[GPU\] KV in blocks' "$TMP/server.log")
fixed_ctx=$(ctx_len)
stop_server
# Paging never costs the fixed table's context per request (gpu_kv_plan).
if [ "$paged_line" = 1 ] && [ "$fixed_line" = 0 ] && [ "$fixed" = "$serial" ] &&
   [ "${paged_ctx:-0}" -ge "${fixed_ctx:-1}" ] && ! grep -q '<no reply>' <<< "$serial"; then
    msg="paged KV: the split pages, its context $paged_ctx >= the fixed table's $fixed_ctx,"
    pass "$msg and its 8 replies equal the fixed table's"
else
    same=differ; [ "$fixed" = "$serial" ] && same=same
    msg="paged KV: blocks lines $paged_line/$fixed_line, context $paged_ctx/$fixed_ctx"
    fail "$msg, replies $same"
fi
# --placement layers: auto runs the pipeline only from the request count
# its startup probe gives (up to 8 on floki's RTX), so these 8 short
# requests might never fill group 1.
start_server --device "$DEV" --gpu-layers "$GL" --parallel 8 $ROWS16 --placement layers || exit 1
piped=$(ask8)
curl -s "http://127.0.0.1:$PORT/metrics" > "$TMP/metrics8.txt"
stop_server
# The pipeline drafts too (--spec ngram, prompt lookup): each group keeps
# its own slots' draft flags while the other group plans.
start_server --device "$DEV" --gpu-layers "$GL" --parallel 8 $ROWS16 --placement layers \
    --spec ngram --spec-tokens 4 || exit 1
specd=$(ask8 rep)
# Under --isolate-engine the counter comes from the engine process's
# snapshots, up to 100 ms after the replies.
for _ in $(seq 1 15); do
    pkept=$(curl -s "http://127.0.0.1:$PORT/metrics" |
                awk '/^davros_spec_accepted_total /{print $2}')
    [ "${pkept:-0}" -gt 0 ] 2>/dev/null && break
    sleep 0.1
done
stop_server
if [ "${pkept:-0}" -gt 0 ] 2>/dev/null && ! grep -q '<no reply>' <<< "$specd"; then
    pass "pipeline with --spec ngram: $pkept draft tokens kept"
else
    fail "pipeline with --spec ngram: kept '${pkept:-}'"
fi
if [ "$piped" = "$serial" ] && ! grep -q '<no reply>' <<< "$piped"; then
    pass "pipeline: 8 concurrent replies equal the serial split's"
else
    fail "pipeline replies differ from the serial split's"
    diff <(echo "$serial") <(echo "$piped") | head -8
fi
dev_busy() { sed -n "s/^davros_device_busy_seconds_total{device=\"$1\"} //p" "$TMP/metrics8.txt"; }
if python3 -c 'import sys; sys.exit(0 if float(sys.argv[1]) > 0 and float(sys.argv[2]) > 0 else 1)' \
     "$(dev_busy cpu0)" "$(dev_busy gpu0)" 2>/dev/null; then
    pass "pipeline: both device threads busy: $(grep '^davros_device_busy_seconds_total' "$TMP/metrics8.txt" | tr '\n' ' ')"
else
    fail "pipeline device busy: $(grep '^davros_device_busy' "$TMP/metrics8.txt")"
fi
# A draft model beside the pipeline's CPU part (ROADMAP 3.7): only with a
# pool of its own (--draft-threads) on cores the main pool leaves free
# (--threads 1 leaves one on a host of 2 physical cores, a g4dn.xlarge's;
# row 5-142); without, undrafted. A host of one core has none to give: the
# server says so, and the check is skipped with its reason. The model is
# its own draft; the replies are those of the same server without it.
start_server --device "$DEV" --gpu-layers "$GL" --parallel 8 $ROWS16 --placement layers \
    --threads 1 --spec off || exit 1
undrafted=$(ask8)
stop_server
start_server --device "$DEV" --gpu-layers "$GL" --parallel 8 $ROWS16 --placement layers \
    --draft-model "$MODEL" --spec-tokens 4 --threads 1 --draft-threads 1 || exit 1
drafted=$(ask8)
dcfg=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys
p = json.load(sys.stdin)["features"]["parallel"]; print(p["spec"], p["draft_threads"])')
dkept=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_spec_accepted_total /{print $2}')
stop_server
nocores=$(grep -m1 -o '\[spec\] --draft-threads 1: only 0 of the 1 cores.*' "$TMP/server.log")
if [ -n "$nocores" ]; then
    echo "  (the draft beside the CPU part skipped: ${nocores%%;*})"
elif [ "$dcfg" = "draft 1" ] && [ "${dkept:-0}" -gt 0 ] 2>/dev/null &&
   [ "$drafted" = "$undrafted" ] && ! grep -q '<no reply>' <<< "$drafted"; then
    pass "--draft-model --draft-threads 1 beside the CPU part: the undrafted replies, $dkept kept"
else
    fail "--draft-model beside the CPU part: /v1/config '$dcfg', kept '${dkept:-}', replies\
 $([ "$drafted" = "$undrafted" ] && echo same || echo differ)${nocores:+, $nocores}"
fi

start_server --device "$DEV" --parallel 8 $ROWS16 --placement single || exit 1
gpu8=$(ask8)
stop_server
start_server --parallel 8 $ROWS16 || exit 1
cpu8=$(ask8)
stop_server
start_server --device "$DEV" --parallel 8 $ROWS16 --placement data || exit 1
data8=$(ask8)
curl -s "http://127.0.0.1:$PORT/metrics" > "$TMP/metrics-data.txt"
stop_server
ok=1
for i in 1 2 3 4 5 6 7 8; do
    d=$(sed -n "${i}p" <<< "$data8"); g=$(sed -n "${i}p" <<< "$gpu8"); c=$(sed -n "${i}p" <<< "$cpu8")
    if [ "$d" != "$g" ] && [ "$d" != "$c" ]; then
        ok=0; echo "    request $i: data '$d' / gpu '$g' / cpu '$c'"
    fi
done
if [ "$ok" = 1 ]; then pass "placement data: every reply is its device's (CPU or GPU server)"
else fail "placement data: a reply matches neither device"; fi
# awk, not bc: Git Bash on Windows has no bc.
reqs=$(awk '/^davros_placement_requests_total\{device="[a-z0-9]*"\} / {n += $2} END {print n + 0}' \
       "$TMP/metrics-data.txt")
if [ "$reqs" = 8 ] && grep -q '^\[placement\] .*decode step' "$TMP/server.log"; then
    pass "placement data: probe logged, $(grep '^davros_placement_requests_total' "$TMP/metrics-data.txt" | tr '\n' ' ')"
else
    fail "placement data: requests $reqs, $(grep -c '^\[placement\]' "$TMP/server.log") probe lines"
fi
# The two devices' steps at once (the drag, ctx->probe_drag): a step time
# for each (0.0 ms when its half of the concurrent probe did not run).
both=$(grep -m1 '^\[placement\] both devices at once' "$TMP/server.log")
if [ -n "$both" ] && ! printf '%s' "$both" | grep -qE '(step|GPU) 0\.0 ms'; then
    pass "placement data: both devices' steps measured at once (${both#*: })"
else
    fail "placement data: no concurrent step times ($both)"
fi

# auto's layer split comes from the placement cache on a second start
# (2026-12-02): with 350 MB free (DAVROS_TEST_FREE_RAM; a device whose
# memory is host RAM, or the CPU part's room) the model does not fit whole
# (a part's count holds its 100 MB logits readback at 512 rows, so 200 MB
# fit no layer),
# auto probes the split and its pipeline once and the next start reuses
# both. Skipped where the device's memory is its own (the pin does not
# shrink it, and auto keeps the model whole).
mkdir -p "$TMP/scache"
DAVROS_CACHE_DIR="$TMP/scache" DAVROS_TEST_FREE_RAM=350000000 \
    start_server --device "$DEV" --parallel 4 || exit 1
gl1=$(device)
stop_server
if grep -q '^\[placement\] auto: .* split by layers' "$TMP/server.log"; then
    DAVROS_CACHE_DIR="$TMP/scache" DAVROS_TEST_FREE_RAM=350000000 \
        start_server --device "$DEV" --parallel 4 || exit 1
    gl2=$(device)
    stop_server
    if [ "$gl1" = "$gl2" ] &&
       grep -q '^\[placement\] auto: the split from the cache' "$TMP/server.log" &&
       ! grep -q 'split step ms' "$TMP/server.log"; then
        pass "auto's layer split from the cache on the second start ($gl2), no probe"
    else
        fail "auto's split cache: first '$gl1', second '$gl2',\
 $(grep -c 'from the cache' "$TMP/server.log") cache lines"
    fi
else
    echo "  (the split cache check skipped: $DEV keeps the model whole with 350 MB of RAM free)"
fi
# The extra probe rounds' budget: DAVROS_PLACEMENT_BUDGET_S=0 stops after
# the first rounds whenever one more was wanted; such a decision is not
# cached. Whether more were wanted depends on the rounds' noise, so the
# check is: a cut start leaves the cache empty, an uncut one fills it.
mkdir -p "$TMP/bcache"
DAVROS_CACHE_DIR="$TMP/bcache" DAVROS_PLACEMENT_BUDGET_S=0 \
    start_server --device "$DEV" --parallel 4 || exit 1
stop_server
entries=$(ls "$TMP/bcache/placement" 2>/dev/null | wc -l)
if grep -q 'passed their 0 s budget' "$TMP/server.log"; then
    if [ "$entries" = 0 ]; then pass "probe budget 0: a tentative decision, not cached"
    else fail "probe budget 0: cut, yet $entries cache entries"; fi
elif grep -q '^\[placement\] auto: [0-9]* probe rounds' "$TMP/server.log"; then
    if [ "$entries" = 1 ]; then pass "probe budget 0: no extra round wanted, the decision cached"
    else fail "probe budget 0: not cut, $entries cache entries"; fi
else
    echo "  (the probe budget check skipped: auto did not probe\
 ($(grep -m1 '^\[placement\]' "$TMP/server.log")))"
fi

# Row 3-147: auto (the default) with the model whole on the GPU and requests to share it
# pages the part's KV as --placement single does: plan_fit probes the paged part, and only a
# data pick makes it again with the fixed table data's routes need (a cached data pick makes
# the fixed part at once). The pick is set through the placement cache (the entry's pick
# field: 0 the GPU alone, 2 data), so the cached paths run on any device; the probe picks
# data by itself on a slow GPU (llvmpipe, a UHD 630).
kv_cap() {   # -> "mode context kv_budget_tokens kv_block_tokens admission"
    curl -s --max-time 10 "http://127.0.0.1:$PORT/v1/config" | python3 -c '
import json, sys
c = json.load(sys.stdin); f = c["features"]; p = f["parallel"]
print(f["placement"]["mode"], c["model"]["context_length"], p["kv_budget_tokens"],
      p["kv_block_tokens"], p["admission"])'
}
set_pick() {   # <pick>: rewrites the one cached decision of $TMP/pcache
    local f
    f=$(ls "$TMP/pcache/placement"/* 2>/dev/null | head -1)
    [ -n "$f" ] && awk -v v="$1" '{ $4 = v; print }' "$f" > "$f.new" && mv "$f.new" "$f"
}
start_server --device "$DEV" --gpu-layers all --parallel 4 --placement single || exit 1
cap_single=$(kv_cap); ans_single=$(ask)
stop_server
mkdir -p "$TMP/pcache"
DAVROS_CACHE_DIR="$TMP/pcache" DAVROS_PLACEMENT_BUDGET_S=600 DAVROS_TEST_PLACEMENT_PROMPTS=1 \
    start_server --device "$DEV" --gpu-layers all --parallel 4 || exit 1
cap_auto=$(kv_cap); ans_auto=$(ask)
stop_server
case "$cap_single" in
    "single "*" 16 estimate")
        # The probe's own pick: the GPU alone has --placement single's capacity, data the
        # fixed table. Data's prompt test (run whatever the decode rounds chose:
        # DAVROS_TEST_PLACEMENT_PROMPTS) times a prompt step on the paged part.
        pline=$(grep -m1 '^\[placement\] auto: prompt step of' "$TMP/server.log")
        # A data pick after the probe makes the paged part again with the fixed table: the
        # "[GPU] KV in blocks" line is the serving part's own count, so none then.
        again=$(grep -c 'the part is made again' "$TMP/server.log")
        blk=$(grep -c '^\[GPU\] KV in blocks' "$TMP/server.log")
        want_blk=1; [ "${cap_auto%% *}" = data ] && want_blk=0
        if [ "$cap_auto" != "$cap_single" ] &&
           [ "${cap_auto%% *} ${cap_auto#* * * }" != "data 0 reserve" ]; then
            fail "auto, the probe's pick: '$cap_auto', --placement single '$cap_single'"
        elif [ -z "$pline" ] || grep -q 'GPU 0\.000 ms' <<< "$pline"; then
            fail "auto's prompt probe did not time the paged part: '$pline'"
        elif [ "$blk" != "$want_blk" ] || [ "$again" != $((1 - want_blk)) ]; then
            fail "auto after its probe ($cap_auto): $blk blocks lines (want $want_blk),\
 the part made again $again times (want $((1 - want_blk)))"
        elif [ "$ans_auto" != "$ans_single" ] && [ "$ans_auto" != "$ref" ]; then
            fail "auto after its probe ($cap_auto): reply '$ans_auto' is neither device's"
        else
            pass "auto probed on the paged part: $cap_auto; ${pline#*auto: }"
        fi
        if set_pick 0; then
            DAVROS_CACHE_DIR="$TMP/pcache" \
                start_server --device "$DEV" --gpu-layers all --parallel 4 || exit 1
            cap_gpu=$(kv_cap); ans_gpu=$(ask)
            stop_server
            if [ "$cap_gpu" = "$cap_single" ] && [ "$ans_gpu" = "$ans_single" ] &&
               grep -q '^\[placement\] auto: decision from the cache' "$TMP/server.log"; then
                pass "auto, the GPU alone: --placement single's capacity and reply ($cap_gpu)"
            else
                fail "auto, the GPU alone: '$cap_gpu' (--placement single: '$cap_single'), reply\
 $([ "$ans_gpu" = "$ans_single" ] && echo same || echo differs)"
            fi
            set_pick 2
            DAVROS_CACHE_DIR="$TMP/pcache" \
                start_server --device "$DEV" --gpu-layers all --parallel 4 || exit 1
            cap_data=$(kv_cap); ans_data=$(ask)
            stop_server
            if [ "${cap_data%% *} ${cap_data#* * * }" = "data 0 reserve" ] &&
               { [ "$ans_data" = "$ans_single" ] || [ "$ans_data" = "$ref" ]; } &&
               grep -q '^\[GPU\] data: the fixed table' "$TMP/server.log" &&
               ! grep -q 'the part is made again' "$TMP/server.log" &&
               ! grep -q '^\[GPU\] KV in blocks' "$TMP/server.log"; then
                pass "auto, data from the cache: the part made once, the fixed table ($cap_data)"
            else
                fail "auto, data: '$cap_data', reply '$ans_data',\
 $(grep -c 'the fixed table' "$TMP/server.log") fixed-table lines,\
 $(grep -c 'the part is made again' "$TMP/server.log") made again (want 0),\
 $(grep -c '^\[GPU\] KV in blocks' "$TMP/server.log") blocks lines (want 0)"
            fi
            # Data whose CPU copy's KV does not fit its budget (a tiny --kv-ram-fraction, which
            # also cuts the host's context): the GPU alone after all, its paged part made
            # once more, as --placement single starts with the same flags.
            TINYKV=(--device "$DEV" --gpu-layers all --parallel 4 --kv-ram-fraction 0.000001)
            start_server "${TINYKV[@]}" --placement single || exit 1
            cap_tiny=$(kv_cap)
            stop_server
            DAVROS_CACHE_DIR="$TMP/pcache" start_server "${TINYKV[@]}" || exit 1
            cap_back=$(kv_cap); ans_back=$(ask)
            stop_server
            if [ "$cap_back" = "$cap_tiny" ] && [ "${cap_back#* * * }" = "16 estimate" ] &&
               [ "$ans_back" = "$ans_single" ] &&
               grep -q "^Warning: \[placement\] auto: the CPU's copy's KV" "$TMP/server.log"; then
                pass "auto, data the CPU's KV budget refuses: the GPU alone, paged ($cap_back)"
            else
                fail "auto, data refused for the CPU's KV: '$cap_back' (single: '$cap_tiny'),\
 reply $([ "$ans_back" = "$ans_single" ] && echo same || echo differs)"
            fi
        else
            fail "auto cached no decision to set the pick in\
 ($(ls "$TMP/pcache/placement" 2>/dev/null | wc -l) entries)"
        fi ;;
    *) echo "  (the paged auto checks skipped: --placement single does not page: $cap_single)" ;;
esac
# auto with a GPU slower than the CPU (2026-11-17): llvmpipe, Vulkan's
# software device, is far slower than davros's CPU path on any host, so
# auto serves on the CPU alone; with --gpu-layers all the model stays on
# it (beside the CPU's own copy or alone). Skipped without llvmpipe.
LVP=$([ "$KIND" = vulkan ] && sed -n 's/^\([0-9]*\): llvmpipe.*/\1/p' "$TMP/devices.txt" | head -1)
if [ -n "$LVP" ]; then
    start_server --device "vulkan:$LVP" --parallel 4 || exit 1
    mode=$(curl -s "http://127.0.0.1:$PORT/v1/config" |
           python3 -c 'import json,sys; p=json.load(sys.stdin)["features"]["placement"]; print(p["devices"])')
    lvp_ans=$(ask)
    stop_server
    if [ "$mode" = "['cpu0']" ] && grep -q '^\[placement\] auto: .*: the CPU alone' "$TMP/server.log" &&
       [ "$lvp_ans" = "$ref" ]; then
        pass "auto, a GPU slower than the CPU (llvmpipe): served on the CPU alone, the CPU's reply"
    else
        fail "auto with llvmpipe: devices $mode, $(grep '^\[placement\] auto: at' "$TMP/server.log")"
    fi
    # The same with 300 MB of RAM free (row 5-25): llvmpipe's part no
    # longer holds the model whole (0.4 GB still does), so auto weighs a
    # layer split, each costed as it runs, against the CPU alone, which
    # wins (before, the split kept at least one layer on the GPU and never
    # compared).
    mkdir -p "$TMP/lcache"
    DAVROS_CACHE_DIR="$TMP/lcache" DAVROS_TEST_FREE_RAM=300000000 \
        start_server --device "vulkan:$LVP" --parallel 4 || exit 1
    mode=$(curl -s --max-time 10 "http://127.0.0.1:$PORT/v1/config" |
           python3 -c 'import json,sys
print(json.load(sys.stdin)["features"]["placement"]["devices"])')
    lvp_ans=$(ask)
    stop_server
    if [ "$mode" = "['cpu0']" ] &&
       grep -q '^\[placement\] auto: .* split by layers' "$TMP/server.log" &&
       grep -q '^\[placement\] auto: the CPU alone beats the split' "$TMP/server.log" &&
       [ "$lvp_ans" = "$ref" ]; then
        pass "auto, llvmpipe holding part of the model: the CPU alone beats every split"
    else
        fail "auto, llvmpipe split: devices $mode, $(grep -m1 'best split' "$TMP/server.log")"
    fi
    mkdir -p "$TMP/gcache"
    DAVROS_CACHE_DIR="$TMP/gcache" start_server --device "vulkan:$LVP" --parallel 4 \
        --gpu-layers all || exit 1
    devs=$(curl -s "http://127.0.0.1:$PORT/v1/config" |
           python3 -c 'import json,sys; print(json.load(sys.stdin)["features"]["placement"]["devices"])')
    # The startup probe ran GPU steps; before any request /metrics shows none of them (row
    # 5-138, review w8-place-4: 11 submits and 0.48 s on a UHD 630 before the fix). The value
    # is the last field: the series' name label has spaces.
    idle=$(curl -s --max-time 10 "http://127.0.0.1:$PORT/metrics" | awk '
        /^davros_gpu_submits_total/ { s += $NF } /^davros_gpu_busy_seconds_total/ { b += $NF }
        END { print s + 0, b + 0 }')
    stop_server
    case "$devs" in
        *gpu0*) pass "auto, --gpu-layers all on llvmpipe: the GPU keeps the model ($devs)" ;;
        *) fail "auto, --gpu-layers all on llvmpipe: devices $devs" ;;
    esac
    if grep -q '^\[placement\] auto: round 1' "$TMP/server.log" && [ "$idle" = "0 0" ]; then
        pass "auto probed, then /metrics before a request: no GPU submits or GPU time"
    else
        fail "auto, /metrics before any request (submits, GPU s): '$idle'"
    fi
    # The same with 1.5 GB of RAM free (DAVROS_TEST_FREE_RAM): llvmpipe's
    # part (its memory is host RAM: 1.15 GB of F32 weights and KV) fits,
    # and the CPU's copy's KV for 4 requests does not fit what is left, so
    # data is not a choice (2026-11-25: auto picked modes that the host's
    # RAM could not hold). That decision never compared data, so it is not
    # cached: a later start with the RAM back probes again.
    mkdir -p "$TMP/cache"
    DAVROS_CACHE_DIR="$TMP/cache" DAVROS_TEST_FREE_RAM=1610612736 \
        start_server --device "vulkan:$LVP" --parallel 4 --gpu-layers all || exit 1
    devs=$(curl -s "http://127.0.0.1:$PORT/v1/config" |
           python3 -c 'import json,sys; print(json.load(sys.stdin)["features"]["placement"]["devices"])')
    stop_server
    if [ "$devs" = "['gpu0']" ] && grep -q '^\[placement\] auto: not data: ' "$TMP/server.log"; then
        pass "auto, 1.5 GB of RAM free: not data, the GPU alone"
    else
        fail "auto, 1.5 GB of RAM free: devices $devs, $(grep -c 'not data' "$TMP/server.log") 'not data' lines"
    fi
    if [ -z "$(ls -A "$TMP/cache/placement" 2>/dev/null)" ] &&
       grep -q '^\[placement\] auto: not cached: ' "$TMP/server.log"; then
        pass "auto, data left out for RAM: the decision is not cached"
    else
        fail "auto, data left out for RAM: cache holds $(ls "$TMP/cache/placement" 2>/dev/null | wc -l) entries"
    fi
    # An IQ model whose file fits and whose GPU copy does not (5-135): the
    # GPU widens IQ2_XS to Q8_0, so SmolLM2-1.7B IQ2_XS (0.54 GB of file)
    # takes about 1.9 GB on llvmpipe. With 1.4 GB free, auto splits by
    # layers instead of making the whole-model part (which the file's share
    # said fits), and then serves on the CPU, faster than any split on
    # llvmpipe (5-25). A second start forces the most layers auto found
    # room for, so an IQ split part is still sized and built. 16 rows a
    # step and no extra probe rounds keep auto's probes short, and the
    # start may take 10 minutes on a loaded host, so a build that makes the
    # whole-model part fails the check below rather than the wait.
    IQ=${DAVROS_GPU_SPLIT_IQ_MODEL:-}
    if [ -n "$IQ" ] && [ -f "$IQ" ]; then
        DAVROS_CACHE_DIR="$TMP/iqcache" DAVROS_TEST_FREE_RAM=1400000000 MODEL="$IQ" \
            DAVROS_PLACEMENT_BUDGET_S=0 READY_TRIES=1200 \
            start_server --device "vulkan:$LVP" --parallel 4 --parallel-batch 16 || exit 1
        iq=$(device)
        stop_server
        gmax=$(sed -n 's/^\[placement\] auto: the GPU holds at most \([0-9]*\) of .*/\1/p' \
                   "$TMP/server.log" | head -1)
        if grep -q 'positions of KV do not fit .*: split by layers' "$TMP/server.log" &&
           [ "$iq" = "cpu 0" ] && [ -n "$gmax" ]; then
            pass "auto, an IQ2_XS model whose Q8_0 copy does not fit: no whole-model part, the CPU"
        else
            fail "auto, IQ2_XS in 1.4 GB: $iq, $(grep -m1 '^\[GPU\]' "$TMP/server.log")"
        fi
        DAVROS_TEST_FREE_RAM=1400000000 MODEL="$IQ" READY_TRIES=1200 \
            start_server --device "vulkan:$LVP" --parallel 4 --parallel-batch 16 \
            --gpu-layers "${gmax:-1}" || exit 1
        iq=$(device)
        iq_ans=$(ask)
        stop_server
        if [ "$iq" = "vulkan ${gmax:-1}" ] && [ -n "$iq_ans" ]; then
            pass "IQ2_XS split part of the $gmax layers auto found room for: built, serves"
        else
            fail "IQ2_XS --gpu-layers ${gmax:-1}: $iq, $(grep -m1 '^\[GPU\]' "$TMP/server.log")"
        fi
    else
        echo "  (DAVROS_GPU_SPLIT_IQ_MODEL not set: the IQ fit check skipped)"
    fi
    # A QK-norm model (Qwen3, row 5-233: the CPU's parts run it) that does
    # not fit whole: auto weighs the layer splits against the CPU alone
    # (5-153 had it serve on the CPU without a probe, as the parts refused
    # it). Qwen3-0.6B Q8_0 does not fit 1.0 GB free whole on llvmpipe, and
    # some of its layers do. Then an explicit split by --gpu-layers serves
    # with both parts busy (the text equals the CPU's only on f32
    # activations: test_backend_split's split text).
    QK=${DAVROS_GPU_SPLIT_QKNORM_MODEL:-}
    if [ -n "$QK" ] && [ -f "$QK" ]; then
        qk_complete() {
            curl -s --max-time 120 -X POST "http://127.0.0.1:$PORT/v1/completions" \
                 -H "Content-Type: application/json" \
                 -d '{"prompt":"The capital of France is","max_tokens":8,"temperature":0}' |
                 python3 -c 'import json,sys
print(json.load(sys.stdin)["choices"][0]["text"], end="")' 2>/dev/null
        }
        DAVROS_CACHE_DIR="$TMP/qkcache" DAVROS_TEST_FREE_RAM=1000000000 MODEL="$QK" \
            start_server --device "vulkan:$LVP" --parallel 2 || exit 1
        qk=$(device)
        # Qwen3 thinks first (chat content stays empty in 24 tokens): a
        # plain completion's text shows the model served.
        qk_ans=$(qk_complete)
        stop_server
        if [ -n "$qk_ans" ] &&
           grep -q '^\[placement\] auto: .* split by layers' "$TMP/server.log" &&
           grep -q 'the best split for' "$TMP/server.log" &&
           ! grep -q "the CPU's parts cannot run a split" "$TMP/server.log"; then
            pass "auto, a QK-norm model that does not fit: the splits weighed ($qk)"
        else
            fail "auto, a QK-norm model in 1.0 GB: '$qk', reply '${qk_ans:0:40}', $(grep -m1 \
                  '^\[placement\] auto' "$TMP/server.log")"
        fi
        MODEL="$QK" start_server --device "vulkan:$LVP" --gpu-layers 14 || exit 1
        qk=$(device)
        qk_ans=$(qk_complete)
        curl -s --max-time 10 "http://127.0.0.1:$PORT/metrics" > "$TMP/qkmetrics.txt"
        stop_server
        busy=$(sed -n 's/^davros_part_busy_seconds_total{device="\(cpu0\|gpu0\)".*} //p' \
               "$TMP/qkmetrics.txt" | tr '\n' ' ')
        if [ "$qk" = "vulkan 14" ] && [ -n "$qk_ans" ] &&
           python3 -c 'import sys
v = [float(x) for x in sys.argv[1:]]
sys.exit(0 if len(v) == 2 and min(v) > 0 else 1)' $busy 2>/dev/null; then
            pass "a QK-norm model split by --gpu-layers 14: served, both parts busy ($busy)"
        else
            fail "QK-norm --gpu-layers 14: '$qk', reply '${qk_ans:0:40}', busy '$busy'"
        fi
    else
        echo "  (DAVROS_GPU_SPLIT_QKNORM_MODEL not set: the QK-norm split checks skipped)"
    fi
    # An LFM2 model (row 5-271: its short convolutions' state runs on a GPU part, not in the
    # CPU's parts), e.g. tools/mktiny_lfm2.py's: --gpu-layers N below all is refused with the
    # reason; auto with the model held whole serves on the GPU alone, and auto with too little
    # room for it whole serves on the CPU alone (neither tries a split).
    LF=${DAVROS_GPU_SPLIT_LFM2_MODEL:-}
    lf_devices() {   # -> /v1/config's placement devices
        curl -s --max-time 10 "http://127.0.0.1:$PORT/v1/config" |
            python3 -c 'import json,sys
print(json.load(sys.stdin)["features"]["placement"]["devices"])'
    }
    if [ -n "$LF" ] && [ -f "$LF" ]; then
        # start_server would count the refusal as a server that never came up: run it alone.
        timeout 300 $BIN --model "$LF" --port "$PORT" --server --web-ui off --no-update-check \
            --device "vulkan:$LVP" --gpu-layers 3 > "$TMP/lfsplit.log" 2>&1
        rc=$?
        if [ "$rc" -ne 0 ] && [ "$rc" -ne 124 ] &&
           grep -q "an LFM2 model (short convolutions) does not run on the CPU's parts" \
                "$TMP/lfsplit.log"; then
            pass "LFM2 --gpu-layers 3: the split is refused with its reason (exit $rc)"
        else
            fail "LFM2 --gpu-layers 3: exit $rc, $(grep -m1 -i 'error' "$TMP/lfsplit.log")"
        fi
        mkdir -p "$TMP/lfcache"
        DAVROS_CACHE_DIR="$TMP/lfcache" MODEL="$LF" start_server --device "vulkan:$LVP" \
            --parallel 2 || exit 1
        lf=$(lf_devices)
        lf_ans=$(ask)
        stop_server
        if [ "$lf" = "['gpu0']" ] && [ -n "$lf_ans" ] &&
           grep -q "^\[placement\] auto: the GPU alone (the CPU's parts cannot run this model" \
                "$TMP/server.log"; then
            pass "auto, an LFM2 model that fits: the GPU alone serves it ($lf)"
        else
            fail "auto, LFM2 that fits: devices '$lf', reply '${lf_ans:0:40}'"
        fi
        DAVROS_CACHE_DIR="$TMP/lfcache" DAVROS_TEST_FREE_RAM=20000000 MODEL="$LF" \
            start_server --device "vulkan:$LVP" --parallel 2 || exit 1
        lf=$(lf_devices)
        lf_ans=$(ask)
        stop_server
        if [ "$lf" = "['cpu0']" ] && [ -n "$lf_ans" ] &&
           grep -q "the CPU's parts cannot run a split (an LFM2 model" "$TMP/server.log"; then
            pass "auto, an LFM2 model that does not fit: the CPU alone serves it, no split"
        else
            fail "auto, LFM2 in 20 MB: devices '$lf', reply '${lf_ans:0:40}'"
        fi
    else
        echo "  (DAVROS_GPU_SPLIT_LFM2_MODEL not set: the LFM2 placement checks skipped)"
    fi
else
    echo "  (llvmpipe not listed: the slow-GPU checks skipped)"
fi

echo ""
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" -eq 0 ]
