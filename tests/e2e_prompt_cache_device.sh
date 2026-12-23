#!/usr/bin/env bash
# tests/e2e_prompt_cache_device.sh: on a GPU part, a prompt-cache hit must
# not change a greedy reply (row 5-290). A server with one request slot
# answers a fixed token-id prompt cold (cache_prompt false), then the same
# prompt after a request that shared all but its last k tokens, so the
# cache hit leaves k prompt rows to compute (k = 1, 2, 3, 5, 9). Checks:
#   - every hit reused n - k tokens, or n - 2 for k = 1 (cached_tokens):
#     on device parts a hit leaves at least two prompt rows, since a lone
#     last row would run as a decode row, on other kernels than the cold
#     run's prompt step gave it;
#   - CUDA: each cached reply is the cold reply token for token. CUDA's
#     prompt rows are batch invariant for dense layers (one cuBLASLt
#     algorithm a weight shape, ROADMAP 3.18 row 5-147); a model with MoE
#     layers on the device is skipped there with that reason, since the
#     MoE half of 5-147 is open;
#   - Vulkan: each cached reply's log-probabilities are within LP_TOL of
#     the cold reply's over the tokens both replies share. Vulkan picks a
#     prompt step's matmul kernels by the step's row count (the owner's
#     3-29 ruling: a GPU is invariant within one kernel choice), so a hit
#     that leaves a shorter step may move bits; the text is reported, not
#     required.
# Skips (exit 0) when ./davros has no module or device for E2E_DEVICE.
# Usage: tests/e2e_prompt_cache_device.sh <model.gguf> [server flags ...]
#   E2E_DEVICE=vulkan (default), vulkan:N, cuda; the flags go to the server
#   (e.g. --cpu-moe for the MoE split, --placement single for the whole model).
set -u
MODEL="${1:?usage: e2e_prompt_cache_device.sh <model.gguf> [server flags ...]}"
shift
BIN="./davros"
DEV="${E2E_DEVICE:-vulkan}"
KIND=${DEV%%:*}
PORT=${E2E_PORT:-$((25000 + $$ % 10000))}
LP_TOL=${E2E_LP_TOL:-0.25}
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

[ -x "$BIN" ] || { echo "FAIL: $BIN not found (make release VULKAN=1 or CUDA=1)" >&2; exit 1; }
[ -f "$MODEL" ] || { echo "FAIL: model not found: $MODEL" >&2; exit 1; }
want=$(case $KIND in cuda) echo CUDA;; hip) echo HIP;; *) echo Vulkan;; esac)
if ! "$BIN" --list-devices 2>&1 | grep -q "^[0-9]* $want device"; then
    echo "  (skipped: no $want device)"
    exit 0
fi

# shellcheck disable=SC2068  # the server flags are a list
timeout 1800 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
    --parallel 1 --ctx-size 2048 --device "$DEV" $@ > "$TMP/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 600); do
    code=$(curl -s --max-time 2 -o /dev/null -w '%{http_code}' "http://127.0.0.1:$PORT/ready")
    [ "$code" = 200 ] && break
    kill -0 "$SERVER_PID" 2>/dev/null || break
    sleep 0.5
done
if ! kill -0 "$SERVER_PID" 2>/dev/null; then
    echo "  [FAIL] the server did not start: $(tail -2 "$TMP/server.log")"
    echo "=== e2e_prompt_cache_device: 0 passed, 1 failed ==="
    exit 1
fi
# A MoE layer on the device (CUDA's open half of 5-147): the [GPU] line
# names the split when the experts are the host's, so a model with experts
# and no split line runs them on the device.
moe_dev=0
if grep -q 'experts' "$TMP/server.log" && ! grep -q 'the MoE split' "$TMP/server.log"; then
    moe_dev=1
fi

python3 - "$PORT" "$KIND" "$LP_TOL" "$moe_dev" <<'PY'
import json
import sys
import urllib.request

port, kind, tol, moe_dev = sys.argv[1], sys.argv[2], float(sys.argv[3]), sys.argv[4] == "1"
URL = f"http://127.0.0.1:{port}/v1/completions"
n_pass = n_fail = 0


def check(ok, label):
    global n_pass, n_fail
    n_pass += bool(ok)
    n_fail += not ok
    print(f"  [{'PASS' if ok else 'FAIL'}] {label}")


def ask(prompt, cache, n=16):
    body = {"prompt": prompt, "max_tokens": n, "temperature": 0, "logprobs": 1,
            "cache_prompt": cache}
    req = urllib.request.Request(URL, json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=900) as r:
        j = json.load(r)
    c = j["choices"][0]
    lp = c.get("logprobs") or {}
    return (lp.get("tokens") or [], lp.get("token_logprobs") or [],
            (j["usage"].get("prompt_tokens_details") or {}).get("cached_tokens"))


# Token ids, not text: the tokenizer cannot merge the tails into the prefix.
base = list(range(1000, 1040))
n = len(base)
cold_toks, cold_lp, _ = ask(base, False)
for k in (1, 2, 3, 5, 9):
    ask(base[:-k] + [3000 + 7 * k + i for i in range(k)], True, 1)
    toks, lp, cached = ask(base, True)
    want = n - max(k, 2)
    check(cached == want, f"tail {k}: the hit reused {cached} of {n} tokens (want {want})")
    shared = 0
    while shared < min(len(toks), len(cold_toks)) and toks[shared] == cold_toks[shared]:
        shared += 1
    d = max((abs(a - b) for a, b in zip(lp[:shared], cold_lp[:shared])), default=0.0)
    if kind == "cuda" and moe_dev:
        same = "equal" if toks == cold_toks else "differs"
        print(f"  (tail {k}: MoE layers on the device: text {same}, max |dlogprob| {d:.2e};"
              " not required: ROADMAP 3.18 row 5-147's MoE half is open)")
    elif kind == "cuda":
        check(toks == cold_toks, f"tail {k}: the cached reply is the cold reply token for token"
              f" (max |dlogprob| {d:.2e})")
    else:
        check(shared > 0 and d <= tol, f"tail {k}: log-probabilities within {tol} of the cold"
              f" reply's over {shared} shared tokens (max {d:.2e}; text"
              f" {'equal' if toks == cold_toks else 'differs'})")
print(f"=== e2e_prompt_cache_device: {n_pass} passed, {n_fail} failed ===")
sys.exit(1 if n_fail else 0)
PY
