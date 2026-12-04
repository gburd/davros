#!/usr/bin/env bash
# e2e_batch_invariance.sh: ROADMAP 3.18, the CPU legs: a request's greedy text is the same
# whether it runs alone or in a step with others, for each model given (one per weight type)
# and each CPU kernel family the host has (--simd auto, vnni, avx512f, avx2, scalar).
#
# One server per model and family, --parallel 8 with the prompt cache off (a request never
# reuses another's KV, so each one computes its whole prompt): the 8 prompts are sent one at a
# time (each alone in its steps), then all 8 at once (their prompts and replies share steps of
# up to 8 rows, prompt chunks beside decode rows), then all 8 at once again. Each request's
# text must equal its text alone in both mixed rounds. The prompts differ in length, so
# requests finish and join at different steps.
#
# Usage: tests/e2e_batch_invariance.sh <model.gguf>...
# One model per weight type, e.g. from SmolLM2-135M's F16 file:
#   davros --quantize smollm2.gguf smollm2-Q4_K.gguf --type Q4_K --pure
# (Q4_1: add --tensor-type token_embd=Q8_0; davros reads no Q4_1 embedding).
# E2E_BI_SIMD: the families to try (default: those this host's CPU runs; see families below).
# Requires real models; not part of `make test`. GPU legs: not here yet (ROADMAP 3.18).

BIN="./davros"
PORT="${E2E_PORT:-8099}"
[ $# -ge 1 ] || { echo "usage: e2e_batch_invariance.sh <model.gguf>..." >&2; exit 2; }
[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release' first)" >&2; exit 1; }

n_pass=0
n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }

TMP=$(mktemp -d)
SERVER_PID=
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
        --threads 4 --parallel 8 --prompt-cache off "$@" > "$TMP/server.log" 2>&1 &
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
    python3 - "$PORT" "$1" <<'PY'
import json, sys, threading, urllib.request
port, mode = sys.argv[1], sys.argv[2]
qs = ["What is the capital of France?",
      "Write two sentences about the sea and the ships that cross it in winter.",
      "List three colours.",
      "Explain gravity to a child in one sentence, then explain it to a physicist in one more.",
      "Name a large animal.",
      "What is 2 + 2? Answer, then say why in a sentence about counting apples on a table.",
      "Say hello in Spanish.",
      "Describe the sky at dusk over a quiet harbour, with the boats coming in and the lights."]
out = [None] * len(qs)
def go(i):
    body = json.dumps({"messages": [{"role": "user", "content": qs[i]}], "max_tokens": 40,
                       "temperature": 0}).encode()
    rq = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", body,
                                {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(rq, timeout=600) as r:
            out[i] = json.load(r)["choices"][0]["message"]["content"].replace("\n", " ")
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
FAMILIES="${E2E_BI_SIMD:-$(families)}"

for model in "$@"; do
    name=$(basename "$model" .gguf)
    for simd in $FAMILIES; do
        start_server "$model" --simd "$simd" || continue
        alone=$(ask alone)
        mixed1=$(ask mixed)
        mixed2=$(ask mixed)
        stop_server
        if grep -q '<error\|<no reply>' <<< "$alone$mixed1$mixed2"; then
            fail "$name --simd $simd: a request failed"
            grep -m2 '<error\|<no reply>' <<< "$alone$mixed1$mixed2" | cut -c1-160
        elif [ "$mixed1" = "$alone" ] && [ "$mixed2" = "$alone" ]; then
            pass "$name --simd $simd: 8 requests mixed twice give each one's text alone"
        else
            d=$(diff <(echo "$alone") <(echo "$mixed1") | grep -c '^>')
            d2=$(diff <(echo "$alone") <(echo "$mixed2") | grep -c '^>')
            fail "$name --simd $simd: $d and $d2 of 8 replies differ from alone"
            diff <(echo "$alone") <(echo "$mixed1") | head -4 | cut -c1-160
        fi
    done
done

echo "=== e2e_batch_invariance: $n_pass passed, $n_fail failed ==="
[ "$n_fail" -eq 0 ]
