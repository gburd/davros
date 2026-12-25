#!/usr/bin/env bash
# tests/e2e_moe_split.sh: a server with a MoE model split between a GPU and
# the CPU (--cpu-moe / --n-cpu-moe N, 2026-11-29: attention and the rest on
# the GPU, the routed experts of the first N layers on the CPU from the
# mapped file). Checks:
#   - --cpu-moe: the golden prompt's reply names Paris;
#   - /v1/config features.placement.moe_cpu_layers is the layer count, and
#     the [GPU] line announces the split; /metrics counts the host experts'
#     time as cpu0's busy seconds;
#   - --n-cpu-moe N (half the layers): moe_cpu_layers N;
#   - --n-cpu-moe 0 is no split (moe_cpu_layers 0, the GPU's own step rows);
#   - -ot (--override-tensor) with the last layers' experts on the CPU, and
#     an attention tensor to the CPU refused;
#   - --moe-cache-mib auto: on CUDA the cached split's log-probabilities and
#     greedy text equal the uncached split's (row 5-245, moe_cache "exact");
#     on Vulkan within LP_TOL, its text compared, moe_cache naming [KNOWN]
#     row 5-250;
#   - without --parallel-batch the split picks its step rows from where its
#     prompt steps stream (a [moe-split] line, /v1/config parallel_batch);
#     --parallel-batch 48 keeps 48;
#   - where prompt steps stream is fixed (row 5-259): the same count at
#     1 thread and at the default, no probe, the same bits past it;
#   - stdout is line-buffered: under stdbuf -o64 no stderr warning lands in the
#     middle of a stdout line (row 1-49);
#   - --cpu-moe without a GPU --device, and on a dense model (E2E_DENSE_MODEL,
#     default models/smollm2-q8_0.gguf, when it exists), is refused at start.
# Where the GPU runs the whole model (Vulkan), the split's next-token
# log-probabilities after 8 prompts are within LP_TOL of the GPU-alone
# server's (the mean absolute difference over the tokens both top-5 lists
# hold). Not its text: the split runs the CPU's experts after the GPU's
# attention, so its greedy text can differ from both the GPU alone and the
# CPU (TinyMixtral on an RTX 3070 Ti: the same 32 tokens as the GPU alone
# on 13 of 24 prompts, as the CPU on 9). The rows themselves are checked
# in test_backend_split and test_cu_model. A device that runs no experts
# (CUDA) has no whole-model reference and runs the rest. Skips (exit 0)
# when ./davros has no module or device for E2E_DEVICE (default vulkan),
# or the device cannot run the model's attention.
# Usage: tests/e2e_moe_split.sh <moe-model.gguf> (Vulkan: TinyMixtral-4x248M-MoE.Q4_K_M; CUDA,
# which takes head widths 64, 128 and 256 only: Qwen3-0.9B-A0.6B.Q4_K_M)
set -u
MODEL="${1:?usage: e2e_moe_split.sh <moe-model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
DEV="${E2E_DEVICE:-vulkan}"
KIND=${DEV%%:*}
PORT=${E2E_PORT:-$((24000 + $$ % 10000))}
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
stop_server() {
    if [ -n "$SERVER_PID" ]; then
        kill -TERM "$SERVER_PID" 2>/dev/null
        wait "$SERVER_PID" 2>/dev/null
    fi
    SERVER_PID=
}
trap 'stop_server; rm -rf "$TMP"' EXIT

[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release VULKAN=1' first)" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "FAIL: model not found: $MODEL" >&2; exit 1; }
"$BIN" --list-devices > "$TMP/devices.txt" 2>&1
want=$(case $KIND in cuda) echo CUDA;; hip) echo HIP;; *) echo Vulkan;; esac)
if ! grep -q "^[0-9]* $want device" "$TMP/devices.txt"; then
    echo "  (skipped: $(grep -m1 "^No $want" "$TMP/devices.txt" || echo "no $want device"))"
    exit 0
fi

start_server() {   # extra args... (and E2E_SERVER_ARGS, e.g. --isolate-engine)
    # shellcheck disable=SC2086  # E2E_SERVER_ARGS is a flag list
    timeout 600 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
        ${E2E_SERVER_ARGS:-} "$@" > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    stop_server   # a slow start would hold the port for the next server
    return 1
}

ask() {   # -> reply text (greedy, 24 tokens)
    curl -s "http://127.0.0.1:$PORT/v1/completions" -H "Content-Type: application/json" \
        -d '{"prompt":"The capital of France is","max_tokens":24,"temperature":0}' |
        python3 -c 'import json,sys
print(json.load(sys.stdin)["choices"][0]["text"], end="")' 2>/dev/null
}

batch() {   # -> /v1/config features.parallel.batch_tokens
    curl -s "http://127.0.0.1:$PORT/v1/config" |
        python3 -c 'import json,sys
print(json.load(sys.stdin)["features"]["parallel"]["batch_tokens"])'
}

LP_TOL=0.25
lp_probe() {   # out.json: the first token's top-5 log-probabilities after each of 8 prompts
    python3 - "$PORT" "$1" <<'PY'
import json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
prompts = ["The capital of France is", "Water boils at a temperature of",
           "Once upon a time, in a small village,", "The three primary colors are",
           "def fibonacci(n):", "The opposite of hot is", "List three fruits: apple,",
           "Photosynthesis is the process by which"]
res = []
for p in prompts:
    body = json.dumps({"prompt": p, "max_tokens": 1, "temperature": 0, "logprobs": 5}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", body,
                                 {"Content-Type": "application/json"})
    res.append(json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["logprobs"]
               ["top_logprobs"][0])
json.dump(res, open(out, "w"))
PY
}
texts() {   # out.txt: greedy 24 tokens after each of lp_probe's 8 prompts, one a line
    python3 - "$PORT" "$1" <<'PY'
import json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
prompts = ["The capital of France is", "Water boils at a temperature of",
           "Once upon a time, in a small village,", "The three primary colors are",
           "def fibonacci(n):", "The opposite of hot is", "List three fruits: apple,",
           "Photosynthesis is the process by which"]
with open(out, "w") as f:
    for p in prompts:
        body = json.dumps({"prompt": p, "max_tokens": 24, "temperature": 0}).encode()
        req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", body,
                                     {"Content-Type": "application/json"})
        t = json.load(urllib.request.urlopen(req, timeout=120))["choices"][0]["text"]
        f.write(t.replace("\n", " ") + "\n")
PY
}
lp_close() {   # what got.json [ref.json [ref name]] -> pass/fail against the reference's
    local r
    r=$(python3 - "${3:-$TMP/ref_lp.json}" "$2" "$LP_TOL" <<'PY'
import json, sys
a, b, tol = json.load(open(sys.argv[1])), json.load(open(sys.argv[2])), float(sys.argv[3])
d = [abs(x[t] - y[t]) for x, y in zip(a, b) for t in x if t in y]
shared = len(d) / max(len(a), 1)
mean = sum(d) / max(len(d), 1)
print(f"{'ok' if len(a) == len(b) == 8 and shared >= 3 and mean < tol else 'far'} "
      f"mean |dlogprob| {mean:.4f} over {len(d)} tokens ({shared:.1f} of 5 shared a prompt)")
PY
)
    case "$r" in
        ok*) pass "$1: next-token log-probabilities within $LP_TOL of ${4:-the GPU alone}'s:\
 ${r#ok }" ;;
        *) fail "$1: next-token log-probabilities against ${4:-the GPU alone}'s: $r" ;;
    esac
}

split_rows() {   # -> "moe_stream_rows moe_pass_basis slots"
    curl -s "http://127.0.0.1:$PORT/v1/config" |
        python3 -c 'import json,sys
f = json.load(sys.stdin)["features"]
p = f["placement"]
print(p["moe_stream_rows"], p["moe_pass_basis"], f["parallel"]["slots"])'
}

placement() {   # -> "moe_cpu_layers gpu_layers"
    curl -s "http://127.0.0.1:$PORT/v1/config" |
        python3 -c 'import json,sys
p = json.load(sys.stdin)["features"]["placement"]
print(p["moe_cpu_layers"], p["gpu_layers"])'
}

# Reference: the whole model on the GPU; a device that runs no experts
# (CUDA) refuses it, and the reply checks below then skip.
ref=
if start_server --device "$DEV" --placement single; then
    lp_probe "$TMP/ref_lp.json" && ref=1
    stop_server
else
    echo "  (no GPU-alone reference on $DEV: $(grep -m1 -i error "$TMP/server.log"))"
fi
n_layers=$(sed -n 's/^ *n_layers: *\([0-9]*\).*/\1/p' "$TMP/server.log" | head -1)
half=$((n_layers / 2))

if start_server --device "$DEV" --cpu-moe --metrics; then
    # Before any request: the startup probes' host experts do not count
    # (review w8-place-3, F20: they read 2.13 s on arnold).
    idle_busy=$(curl -s --max-time 10 "http://127.0.0.1:$PORT/metrics" |
        sed -n 's/^davros_device_busy_seconds_total{device="cpu0"} //p')
    got=$(ask)
    pl=$(placement)
    pb=$(batch)
    sr=$(split_rows)
    cpu_busy=$(curl -s --max-time 10 "http://127.0.0.1:$PORT/metrics" |
        sed -n 's/^davros_device_busy_seconds_total{device="cpu0"} //p')
    [ -z "$ref" ] || lp_probe "$TMP/got_lp.json"
    stop_server
    if python3 -c "import sys; sys.exit(0 if float('${idle_busy:-0}') == 0 else 1)"; then
        pass "/metrics: cpu0 busy ${idle_busy:-0}s before the first request"
    else
        fail "/metrics: cpu0 busy '${idle_busy}' before any request (the startup probes)"
    fi
    if python3 -c "import sys; sys.exit(0 if float('${cpu_busy:-0}') > 0 else 1)"; then
        pass "/metrics: cpu0 busy ${cpu_busy}s, the host experts' time"
    else
        fail "/metrics: cpu0 busy '${cpu_busy}' after a --cpu-moe request"
    fi
    rows=$(sed -n 's/^\[moe-split\] steps of up to \([0-9]*\) rows.*/\1/p' "$TMP/server.log")
    # Row 5-278: the pass comes from the basis, which may differ from the stream rows (a PCIe
    # 5.0 x16 GPU streams from 128 rows; the pass keeps the model's count).
    read -r s_rows s_basis s_slots <<< "$sr"
    want_pb=$(python3 -c "b = $s_basis; r = 2 * b if b > 0 else 256
print(max(max(256, min(512, r)), $s_slots))")
    log_sr=$(grep -m1 '^\[moe-split\] steps of up to' "$TMP/server.log" |
        sed -n 's/.*prompt steps stream from \([0-9]*\) rows.*/\1/p')
    if [ "$want_pb" = "$pb" ] && [ "${log_sr:-0}" = "$s_rows" ]; then
        pass "/v1/config: moe_stream_rows $s_rows (as logged), basis $s_basis gives the pass $pb"
    else
        fail "/v1/config moe_stream_rows, moe_pass_basis, slots '$sr'; log '$log_sr'; pass '$pb'"
    fi
    if [ -n "$rows" ] && [ "$rows" = "$pb" ] && [ "$rows" -ge 256 ] && [ "$rows" -le 512 ]; then
        pass "--cpu-moe without --parallel-batch: steps of $rows rows (/v1/config $pb)"
    else
        fail "split step rows: log '$rows', /v1/config '$pb'"
    fi
    case "$got" in
        *Paris*) pass "--cpu-moe: the golden prompt names Paris" ;;
        *) fail "--cpu-moe reply: $got" ;;
    esac
    [ -z "$ref" ] || lp_close --cpu-moe "$TMP/got_lp.json"
    if [ "$pl" = "$n_layers $n_layers" ]; then pass "/v1/config placement: moe_cpu_layers $n_layers"
    else fail "/v1/config placement (moe_cpu_layers gpu_layers): $pl"; fi
    if grep -q "^\[GPU\] .*routed experts of $n_layers of $n_layers layers" "$TMP/server.log"; then
        pass "the split is announced: $(grep -m1 '^\[GPU\]' "$TMP/server.log")"
    else
        fail "no [GPU] MoE split line: $(grep -m1 '^\[GPU\]' "$TMP/server.log")"
    fi
elif [ -z "$ref" ] && grep -q -- "^Error: --device .*: --cpu-moe: " "$TMP/server.log"; then
    echo "  (skipped: $DEV refuses the model: $(grep -m1 -- "--cpu-moe: " "$TMP/server.log"))"
    exit 0
else
    fail "--cpu-moe server never became ready: $(tail -3 "$TMP/server.log")"
fi

# --n-cpu-moe N short of every layer needs a device that runs the other
# layers' experts (no reference: CUDA refuses it at start).
if [ -z "$ref" ]; then
    :
elif start_server --device "$DEV" --n-cpu-moe "$half" --parallel-batch 48; then
    pl=$(placement)
    pb=$(batch)
    lp_probe "$TMP/got_lp.json"
    stop_server
    if [ "$pb" = 48 ] && ! grep -q "^\[moe-split\] steps of up to" "$TMP/server.log"; then
        pass "--parallel-batch 48 is kept"
    else
        fail "--parallel-batch 48: /v1/config '$pb'"
    fi
    lp_close "--n-cpu-moe $half" "$TMP/got_lp.json"
    if [ "$pl" = "$half $n_layers" ]; then pass "--n-cpu-moe $half: moe_cpu_layers $half"
    else fail "--n-cpu-moe $half placement: $pl"; fi
else
    fail "--n-cpu-moe $half server never became ready: $(tail -3 "$TMP/server.log")"
fi

# --n-cpu-moe 0 keeps every expert on the GPU: no split, as llama.cpp
# (a device without expert kernels refuses the model, as without the flag).
if [ -n "$ref" ] && start_server --device "$DEV" --n-cpu-moe 0 --placement single; then
    pl=$(placement)
    pb=$(batch)
    stop_server
    # The GPU's default step (DAVROS_PARALLEL_BATCH_GPU_DEFAULT, server_config.h).
    if [ "$pl" = "0 $n_layers" ] && ! grep -q "MoE split" "$TMP/server.log" && [ "$pb" = 512 ]; then
        pass "--n-cpu-moe 0: no split (moe_cpu_layers 0, the GPU's $pb-row steps)"
    else
        fail "--n-cpu-moe 0: placement '$pl', batch '$pb'," \
            "$(grep -m1 'MoE split' "$TMP/server.log")"
    fi
elif [ -n "$ref" ]; then
    fail "--n-cpu-moe 0 server never became ready: $(tail -3 "$TMP/server.log")"
fi

# --override-tensor (llama.cpp's -ot) with the experts of the last layers on
# the CPU: a set --n-cpu-moe cannot name. Its placement, and the
# log-probabilities against the GPU alone; an attention tensor to the CPU is
# refused at start.
if [ -n "$ref" ]; then
    last=$((n_layers - 1))
    pat="blk\\.($(seq -s'|' "$half" "$last"))\\.ffn_.*_exps=CPU"
    if start_server --device "$DEV" -ot "$pat" --parallel-batch 48; then
        pl=$(placement)
        lp_probe "$TMP/got_lp.json"
        stop_server
        lp_close "-ot layers $half-$last" "$TMP/got_lp.json"
        if [ "$pl" = "$((n_layers - half)) $n_layers" ] &&
            grep -q "^\[placement\] --override-tensor: the routed experts of $((n_layers - half))" \
                "$TMP/server.log"; then
            pass "-ot layers $half-$last: moe_cpu_layers $((n_layers - half))"
        else
            fail "-ot placement: '$pl' $(grep -m1 'override-tensor' "$TMP/server.log")"
        fi
    else
        fail "-ot server never became ready: $(tail -3 "$TMP/server.log")"
    fi
    timeout 120 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
        --device "$DEV" -ot 'blk\.0\.attn_q=CPU' > "$TMP/ot.log" 2>&1
    rc=$?
    if [ "$rc" != 0 ] && grep -q -- "davros moves only a MoE layer's routed experts" "$TMP/ot.log"
    then
        pass "-ot with an attention tensor to the CPU is refused"
    else
        fail "-ot attention to the CPU: rc=$rc $(tail -2 "$TMP/ot.log")"
    fi
fi

# --moe-cache-mib (the GPU's hot-expert cache): the cached split against the
# uncached one (--cpu-moe). On CUDA (row 5-245) the cache has the host's
# bits: the same log-probabilities and the same greedy text on all 8
# prompts, /v1/config's moe_cache "exact". On Vulkan its picks run on the
# GPU's own kernels and their sum in another order ([KNOWN] row 5-250):
# log-probabilities within LP_TOL, the greedy text compared and reported,
# moe_cache names the departure. /v1/config names the cache's size.
# (No whole-model reference is needed: the uncached split is the reference.)
# Both servers stream no prompt step (DAVROS_MOE_STREAM_ROWS=0), so the
# comparison is the cache's own picks; test_cu_model part 21 checks a
# streamed prompt step with the cache (row 5-257).
if { [ "$KIND" = vulkan ] || [ "$KIND" = cuda ]; } &&
   DAVROS_MOE_STREAM_ROWS=0 start_server --device "$DEV" --cpu-moe; then
    lp_probe "$TMP/nocache_lp.json"
    texts "$TMP/nocache.txt"
    stop_server
    if DAVROS_MOE_STREAM_ROWS=0 start_server --device "$DEV" --cpu-moe --moe-cache-mib auto; then
        cfg=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys
p = json.load(sys.stdin)["features"]["placement"]
print(p["moe_cache_mib"], p.get("moe_cache"))')
        mib=${cfg%% *}; status=${cfg#* }
        lp_probe "$TMP/cache_lp.json"
        texts "$TMP/cache.txt"
        stop_server
        same=$(paste -d '\t' "$TMP/cache.txt" "$TMP/nocache.txt" | awk -F '\t' '$1 == $2' | wc -l)
        echo "  (cached split's greedy text equals the uncached split's on $same of 8 prompts)"
        if [ "$KIND" = cuda ]; then
            if [ "$status" = exact ] && [ "$same" = 8 ] &&
               cmp -s "$TMP/cache_lp.json" "$TMP/nocache_lp.json"; then
                pass "--moe-cache-mib auto (CUDA): the uncached split's log-probabilities and text"
            else
                lps=differ
                cmp -s "$TMP/cache_lp.json" "$TMP/nocache_lp.json" && lps=same
                fail "--moe-cache-mib auto (CUDA): moe_cache '$status', text $same of 8,\
 log-probabilities $lps"
            fi
        else
            lp_close "--moe-cache-mib auto" "$TMP/cache_lp.json" "$TMP/nocache_lp.json" \
                "the uncached split"
            case "$status" in
                "[KNOWN] row 5-250"*)
                    pass "--moe-cache-mib auto (Vulkan): /v1/config names [KNOWN] row 5-250";;
                *) fail "--moe-cache-mib auto (Vulkan): moe_cache '$status'";;
            esac
        fi
        if [ "${mib:-0}" -gt 0 ] &&
           grep -q '^\[moe-split\] a cache of hot experts: ' "$TMP/server.log"; then
            pass "--moe-cache-mib auto: a cache of $mib MiB, announced"
        else
            fail "--moe-cache-mib auto: /v1/config moe_cache_mib '$mib',\
 $(grep -m1 'moe-cache-mib\|hot experts' "$TMP/server.log")"
        fi
    else
        fail "--moe-cache-mib server never became ready: $(tail -3 "$TMP/server.log")"
    fi
    # Without the host's fused expert kernels (DAVROS_MOE_FUSED=0) no layer
    # reports its picks: no cache, and requests are served. No streaming
    # either: its probe would time the unfused host path at up to 512 rows,
    # 133 s of start on arnold at load 16, against this wait's 120 s.
    if DAVROS_MOE_FUSED=0 DAVROS_MOE_STREAM_ROWS=0 start_server --device "$DEV" --cpu-moe \
        --moe-cache-mib auto; then
        reply=$(ask)
        mib=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys
print(json.load(sys.stdin)["features"]["placement"]["moe_cache_mib"])')
        stop_server
        if [ -n "$reply" ] && [ "${mib:-1}" = 0 ]; then
            pass "--moe-cache-mib auto, DAVROS_MOE_FUSED=0: no cache, a reply"
        else
            fail "--moe-cache-mib auto, DAVROS_MOE_FUSED=0: reply '$reply', moe_cache_mib '$mib'"
        fi
    else
        fail "DAVROS_MOE_FUSED=0 --moe-cache-mib server never became ready"
    fi
    # The stream probe (DAVROS_MOE_STREAM_ROWS=probe, tuning) with the
    # unfused host path (row 5-169): it stops doubling once the host's
    # layer takes over 0.5 s and streaming has won there, so it measures a
    # few row counts, not all eight (512 rows alone took 18 s of host time
    # on arnold), and still streams.
    t0=$(date +%s)
    if DAVROS_MOE_FUSED=0 DAVROS_MOE_STREAM_ROWS=probe start_server --device "$DEV" --cpu-moe; then
        took=$(($(date +%s) - t0))
        line=$(grep -m1 "^\[moe-split\] a prompt step's expert layer" "$TMP/server.log")
        counts=$(echo "$line" | grep -o '[0-9]* rows [0-9.]*/' | wc -l)
        stop_server
        if [ "$counts" -ge 1 ] && [ "$counts" -lt 7 ] &&
           echo "$line" | grep -q 'streaming from [1-9]'; then
            pass "DAVROS_MOE_FUSED=0 stream probe: $counts row counts, streams, up in ${took} s"
        else
            fail "DAVROS_MOE_FUSED=0 stream probe: $counts counts in ${took} s: ${line:0:200}"
        fi
    else
        fail "DAVROS_MOE_FUSED=0 --cpu-moe server never became ready (the stream probe)"
    fi
fi

# Row 5-259: where prompt steps start to stream is fixed per model and
# device kind, not measured at start (a streamed step's experts run on the
# GPU's kernels, so a measured count made a prompt's bits depend on timing).
# Two starts, one with the host's experts at 1 thread (a probe's host time
# then grows several times over), stream from the same count without a
# probe line, and a prompt of two steps past it (256 + 44 rows) gets the
# same log-probabilities from both.
if [ "$KIND" = vulkan ] || [ "$KIND" = cuda ]; then
    long_lp() {   # out.json: the top-5 after a prompt of about 300 tokens (a streamed step)
        python3 - "$PORT" "$1" <<'PY'
import json, sys, urllib.request
port, out = sys.argv[1], sys.argv[2]
p = " ".join("the quick brown fox jumps over the lazy dog number %d." % i for i in range(30))
body = json.dumps({"prompt": p, "max_tokens": 1, "temperature": 0, "logprobs": 5}).encode()
req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/completions", body,
                             {"Content-Type": "application/json"})
json.dump(json.load(urllib.request.urlopen(req, timeout=300))["choices"][0]["logprobs"]
          ["top_logprobs"][0], open(out, "w"))
PY
    }
    fr=()
    for t in 1 0; do
        th=(); [ "$t" = 1 ] && th=(--threads 1)
        if start_server --device "$DEV" --cpu-moe "${th[@]}"; then
            long_lp "$TMP/fixed$t.json"
            stop_server
            re='s/^\[moe-split\] steps of up to [0-9]* rows (prompt steps '
            re+='\(stream from [0-9]* rows\|never stream\).*/\1/p'
            fr+=("$(sed -n "$re" "$TMP/server.log")")
            grep -q "streaming from" "$TMP/server.log" && fr+=("probed")
        else
            fr+=("no server")
        fi
    done
    if [ "${#fr[@]}" = 2 ] && [ "${fr[0]}" = "${fr[1]}" ] && [ -n "${fr[0]}" ] &&
       [ "${fr[0]}" != "no server" ] && cmp -s "$TMP/fixed1.json" "$TMP/fixed0.json"; then
        pass "the stream rows are fixed: '${fr[0]}' at 1 thread and at the default, same bits"
    else
        fail "stream rows at 1 thread / default: ${fr[*]}; log-probabilities\
 $(cmp -s "$TMP/fixed1.json" "$TMP/fixed0.json" && echo same || echo differ)"
    fi
fi

# The two-group decision is cached (5-124): a second start with the same
# host shape reads it instead of probing again (Vulkan: CUDA has no probe).
# These starts give --ctx-size: the part holds every slot's KV in one buffer,
# and at a model's full context 4 slots pass the 4 GiB maxBufferSize of
# llvmpipe, the UHD 630 and NVK (Qwen3-0.9B: 2.35 GB a slot at 40960), so
# the start fails there whatever the free memory.
if [ "$KIND" = vulkan ]; then
    export DAVROS_CACHE_DIR="$TMP/gcache"
    p4=(--cpu-moe --parallel 4 --ctx-size 4096)
    if start_server --device "$DEV" "${p4[@]}"; then
        stop_server
        probed=$(grep -c '^\[moe-split\] a step, ms in one group / two:' "$TMP/server.log")
        if start_server --device "$DEV" "${p4[@]}"; then
            got=$(ask)
            stop_server
            if [ "$probed" = 1 ] && [ -n "$got" ] &&
               grep -q '^\[moe-split\] two row groups from the cache' "$TMP/server.log" &&
               ! grep -q '^\[moe-split\] a step, ms in one group' "$TMP/server.log"; then
                pass "the two-group decision from the cache: $(grep -m1 'from the cache' \
                    "$TMP/server.log" | sed 's/.*: //')"
            else
                fail "the two-group cache: probed '$probed', second start\
 '$(grep -m1 'two row groups\|one group / two' "$TMP/server.log")'"
            fi
        else
            fail "the second --cpu-moe server never became ready"
        fi
    else
        fail "the --cpu-moe --parallel 4 server never became ready: $(tail -2 "$TMP/server.log")"
    fi
    # A tuning override is not a measurement (review w8-place-3, F18): a
    # start under DAVROS_VK_MOE_GROUPS=0 caches nothing, so the next plain
    # start probes.
    export DAVROS_CACHE_DIR="$TMP/gcache-env"
    if DAVROS_VK_MOE_GROUPS=0 start_server --device "$DEV" "${p4[@]}"; then
        stop_server
        if start_server --device "$DEV" "${p4[@]}"; then
            stop_server
            if grep -q '^\[moe-split\] a step, ms in one group / two:' "$TMP/server.log" &&
               ! grep -q '^\[moe-split\] two row groups from the cache' "$TMP/server.log"; then
                pass "a DAVROS_VK_MOE_GROUPS=0 start caches nothing: the next start probes"
            else
                fail "after a DAVROS_VK_MOE_GROUPS=0 start: \
'$(grep -m1 'two row groups\|one group / two' "$TMP/server.log")'"
            fi
        else
            fail "the plain start after DAVROS_VK_MOE_GROUPS=0 never became ready"
        fi
    else
        fail "the DAVROS_VK_MOE_GROUPS=0 --cpu-moe server never became ready:\
 $(tail -2 "$TMP/server.log")"
    fi
    unset DAVROS_CACHE_DIR
fi
# The host shape's two-group decision is cached under its own layer set
# (review F7): a start that takes it (DAVROS_TEST_MOE_HOST_ALL=1, the free
# RAM pinned so auto splits) probes both parts it makes, the fitted one
# and the host shape, and saves each; the next start probes neither.
if [ "$KIND" = vulkan ]; then
    export DAVROS_CACHE_DIR="$TMP/hcache" DAVROS_TEST_MOE_HOST_ALL=1
    export DAVROS_TEST_FREE_RAM=${E2E_MOE_FREE_RAM:-500000000}
    probe='^\[moe-split\] a step, ms in one group / two:'
    if start_server --device "$DEV" --parallel 2; then
        stop_server
        took=$(grep -c "^\[placement\] auto: every layer's routed experts on the CPU" \
            "$TMP/server.log")
        probed=$(grep -c "$probe" "$TMP/server.log")
        if [ "$took" = 1 ] && start_server --device "$DEV" --parallel 2; then
            got=$(ask)
            stop_server
            cached=$(grep -c '^\[moe-split\] two row groups from the cache' "$TMP/server.log")
            again=$(grep -c "$probe" "$TMP/server.log")
            if [ "$probed" = 2 ] && [ "$cached" = 2 ] && [ "$again" = 0 ] &&
               [[ "$got" == *Paris* ]]; then
                pass "the host shape's and the fitted split's two-group decisions from the cache"
            else
                fail "the host shape's two-group cache: probed $probed, then $cached cached and" \
                     "$again probed"
            fi
        else
            echo "  (the host shape's two-group cache skipped: took $took)"
        fi
    fi
    unset DAVROS_CACHE_DIR DAVROS_TEST_MOE_HOST_ALL DAVROS_TEST_FREE_RAM
fi

# --expert-stream beside the GPU (5-56): the split's host layers read their
# experts through the RAM cache of a few slots instead of the mapping. The
# bytes are the same, so the greedy text is the split's own. With the cache
# of hot experts: on CUDA the uncached split's log-probabilities and text
# (moe_cache "exact"); on Vulkan, whose cache depends on history ([KNOWN]
# row 5-250), log-probabilities within LP_TOL of the uncached split's and
# the text compared and reported. A start that is not a MoE split is
# refused. DAVROS_MOE_STREAM_ROWS=1 would stream every prompt step to the
# device; with --expert-stream the host runs them instead.
if DAVROS_MOE_STREAM_ROWS=1 start_server --device "$DEV" --cpu-moe --expert-stream \
       --expert-cache-mb 64; then
    texts "$TMP/stream.txt"
    stop_server
    cp "$TMP/server.log" "$TMP/stream.log"
    if ! [ -s "$TMP/nocache_lp.json" ] && start_server --device "$DEV" --cpu-moe; then
        lp_probe "$TMP/nocache_lp.json"
        texts "$TMP/nocache.txt"
        stop_server
    fi
    same=$(paste -d '\t' "$TMP/stream.txt" "$TMP/nocache.txt" | awk -F '\t' '$1 == $2' | wc -l)
    if [ "$same" = 8 ] && grep -q '^\[expert-stream\] routed experts' "$TMP/stream.log" &&
       grep -q 'prompt steps never stream: --expert-stream' "$TMP/stream.log"; then
        pass "--expert-stream beside the GPU: the split's greedy text on 8 of 8 prompts"
    else
        fail "--expert-stream beside the GPU: text the same on $same of 8;\
 $(grep -m1 'expert-stream' "$TMP/stream.log")"
    fi
    if { [ "$KIND" = vulkan ] || [ "$KIND" = cuda ]; } &&
       start_server --device "$DEV" --cpu-moe --expert-stream --expert-cache-mb 64 \
           --moe-cache-mib auto; then
        status=$(curl -s --max-time 30 "http://127.0.0.1:$PORT/v1/config" | python3 -c '
import json,sys
print(json.load(sys.stdin)["features"]["placement"].get("moe_cache"))')
        lp_probe "$TMP/stream_cache_lp.json"
        texts "$TMP/stream_cache.txt"
        stop_server
        same=$(paste -d '\t' "$TMP/stream_cache.txt" "$TMP/nocache.txt" |
            awk -F '\t' '$1 == $2' | wc -l)
        what="--expert-stream with --moe-cache-mib auto"
        if [ "$KIND" = cuda ]; then
            if [ "$status" = exact ] && [ "$same" = 8 ] &&
               cmp -s "$TMP/stream_cache_lp.json" "$TMP/nocache_lp.json"; then
                pass "$what (CUDA): the uncached split's log-probabilities and text"
            else
                fail "$what (CUDA): moe_cache '$status', text $same of 8"
            fi
        else
            echo "  (its greedy text equals the uncached split's on $same of 8 prompts)"
            lp_close "$what" "$TMP/stream_cache_lp.json" "$TMP/nocache_lp.json" \
                "the uncached split"
            case "$status" in
                "[KNOWN] row 5-250"*) pass "$what (Vulkan): moe_cache names [KNOWN] row 5-250";;
                *) fail "$what (Vulkan): moe_cache '$status'";;
            esac
        fi
    fi
else
    fail "--expert-stream --cpu-moe server never became ready: $(tail -3 "$TMP/server.log")"
fi
if start_server --device "$DEV" --n-cpu-moe 0 --expert-stream; then
    stop_server
    fail "--expert-stream with no MoE split started"
elif grep -q -- "--expert-stream with --device .* runs the MoE split only" "$TMP/server.log"; then
    pass "--expert-stream without a MoE split is refused"
else
    fail "--expert-stream without a MoE split: $(tail -2 "$TMP/server.log")"
fi

# auto's one-row probe (2026-12-03): with the model too large for the
# device (free RAM pinned for a device whose memory is the host's) and one
# request, auto times its fitted split against every layer's experts on
# the CPU and keeps the faster. The log names both; the kept shape serves.
# Skipped where auto keeps the whole model (a discrete GPU with room) or
# fits every layer's experts on the CPU anyway.
export DAVROS_TEST_FREE_RAM=${E2E_MOE_FREE_RAM:-500000000}
if [ "$KIND" = vulkan ] && start_server --device "$DEV" --parallel 1; then
    unset DAVROS_TEST_FREE_RAM
    got=$(ask)
    pl=$(placement)
    stop_server
    line=$(grep -m1 "^\[placement\] auto: the MoE split's one-row decode step: " "$TMP/server.log")
    if [ -n "$line" ]; then
        # The shape kept must be the faster one: every layer (moe_cpu_layers
        # = n_layers) when the all-host time is lower by the 10% margin.
        want=$(echo "$line" | python3 -c 'import re,sys
a, b = map(float, re.findall(r"([0-9.]+) ms", sys.stdin.read())[:2])
print("all" if b < a * 0.9 else "fit")')
        kept=fit; [ "${pl%% *}" = "$n_layers" ] && kept=all
        case "$got" in
            *Paris*) if [ "$kept" = "$want" ]; then
                         pass "auto's one-row probe: ${line#*step: }; kept the faster ($kept)"
                     else
                         fail "auto's one-row probe: ${line#*step: }; kept $kept, want $want"
                     fi ;;
            *) fail "auto's one-row probe: reply $got" ;;
        esac
    else
        echo "  (auto's one-row probe skipped: $(grep -m1 '^\[placement\] auto' "$TMP/server.log"))"
    fi
fi
# The host shape takes the VRAM its experts freed as context (review F5):
# taken by force (DAVROS_TEST_MOE_HOST_ALL=1), its context is at least the
# fitted split's, and more when the fit had cut that short of the context
# wanted. The server runs with a 64-byte stdout buffer where stdbuf exists,
# and stderr's warnings must still start their own lines: stdout is line
# buffered (row 1-49: a 4 KB buffer's boundary inside the [placement] line
# once let the context cut's warning land in the middle of it).
export DAVROS_TEST_FREE_RAM=${E2E_MOE_FREE_RAM:-500000000}
small_out=; command -v stdbuf > /dev/null && small_out="stdbuf -o64"
if [ "$KIND" = vulkan ] &&
   DAVROS_TEST_MOE_HOST_ALL=1 BIN="$small_out $BIN" start_server --device "$DEV" --parallel 1; then
    unset DAVROS_TEST_FREE_RAM
    got=$(ask)
    ctx=$(curl -s --max-time 10 "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys
print(json.load(sys.stdin)["model"]["context_length"])')
    stop_server
    pat="^\[placement\] auto: every layer's routed experts on the CPU"
    line=$(grep -m1 "$pat" "$TMP/server.log")
    mid=$(grep -c '.Warning: ' "$TMP/server.log")
    if [ -n "$small_out" ] && [ "$mid" != 0 ]; then
        fail "a warning in the middle of a stdout line: $(grep -m1 -o '.\{40\}Warning: ' \
            "$TMP/server.log")"
    elif [ -n "$small_out" ]; then
        pass "stdout is line-buffered: no warning in the middle of a line ($small_out)"
    fi
    n3='\([0-9]*\)'
    re="s/.*, $n3 positions a request (the fitted split: $n3 of $n3).*/\\1 \\2 \\3/p"
    read -r all fitted wanted <<< "$(echo "$line" | sed -n "$re")"
    if [ -z "$line" ]; then
        why=$(grep -m1 '^\[placement\] auto' "$TMP/server.log")
        echo "  (the host shape's context skipped: $why)"
    elif [ -n "$wanted" ] && [ "$all" -ge "$fitted" ] && [ "$ctx" = "$all" ] &&
         { [ "$fitted" -ge "$wanted" ] || [ "$all" -gt "$fitted" ]; } &&
         [[ "$got" == *Paris* ]]; then
        pass "the host shape's context: $all positions (the fitted split's $fitted of $wanted)"
    else
        fail "the host shape's context: line '${line#*CPU }', context $ctx, reply $got"
    fi
fi
# The host shape only when every layer's experts fit the free RAM (review
# F6): with 350 MB free the split still fits the UHD 630 (its memory is the
# host's), TinyMixtral's experts (0.37 GB) do not fit the RAM, and the probe
# does not run. With --moe-cache-mib the probe does not run either (F8: the
# cache would put back the GPU expert kernels it times). Skipped where no
# split is made: a discrete GPU's room does not follow the pinned free RAM,
# so auto keeps the whole model there and there is no split to time.
for case in "ram:350000000:" "cache:${E2E_MOE_FREE_RAM:-500000000}:--moe-cache-mib 64"; do
    what=${case%%:*} rest=${case#*:}
    # shellcheck disable=SC2086 # the flags split on purpose
    if [ "$KIND" = vulkan ] &&
       DAVROS_TEST_FREE_RAM=${rest%%:*} start_server --device "$DEV" --parallel 1 ${rest#*:}; then
        got=$(ask)
        pl=$(placement)
        stop_server
        probe=$(grep -c "^\[placement\] auto: the MoE split's one-row decode" "$TMP/server.log")
        ram=$(grep -c "^\[placement\] auto: not every layer's experts on the CPU: " \
            "$TMP/server.log")
        want_ram=0; [ "$what" = ram ] && want_ram=1
        if [ "${pl%% *}" = 0 ]; then
            echo "  (no one-row probe ($what) skipped: no MoE split: $(grep -m1 '^\[GPU\]' \
                "$TMP/server.log" | cut -c7-90))"
        elif [ "$probe" = 0 ] && [ "$ram" = "$want_ram" ] && [[ "$got" == *Paris* ]]; then
            pass "no one-row probe ($what): $(grep -m1 '^\[GPU\]' "$TMP/server.log" | cut -c7-90)"
        else
            fail "the one-row probe ($what): $probe probe lines, $ram RAM lines, reply $got"
        fi
    fi
done
unset DAVROS_TEST_FREE_RAM

DENSE=${E2E_DENSE_MODEL:-models/smollm2-q8_0.gguf}
if [ -f "$DENSE" ]; then
    timeout 120 $BIN --model "$DENSE" --port "$PORT" --server --web-ui off \
        --no-update-check --device "$DEV" --cpu-moe > "$TMP/dense.log" 2>&1
    rc=$?
    if [ "$rc" != 0 ] && grep -q -- "not a routed-expert (MoE) model" "$TMP/dense.log"; then
        pass "--cpu-moe on a dense model is refused"
    else
        fail "--cpu-moe on a dense model: rc=$rc $(tail -2 "$TMP/dense.log")"
    fi
fi

timeout 60 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check --cpu-moe \
    > "$TMP/refused.log" 2>&1
rc=$?
refusal='--cpu-moe and --n-cpu-moe split a MoE model'
if [ "$rc" != 0 ] && grep -q -- "$refusal" "$TMP/refused.log"; then
    pass "--cpu-moe without a GPU --device is refused"
else
    fail "--cpu-moe without --device: rc=$rc $(tail -2 "$TMP/refused.log")"
fi

echo "=== e2e_moe_split: $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
