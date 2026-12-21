#!/usr/bin/env bash
# shellcheck disable=SC2015  # pass and fail always succeed: A && pass || fail is if-then-else
# tests/e2e_rows_beside_gen.sh: decoder embeddings and causal rerank run as
# prompt-only rows of the batch core, beside generation (2026-12-03, ROADMAP
# 3.21 and 5.9).
#   - with a decoder embedding model (the first argument, e.g.
#     Qwen3-Embedding-0.6B), a --parallel 4 server: a multi-input
#     /v1/embeddings request gives the --parallel 1 server's vectors bit for
#     bit, alone and while streams generate; 16 such requests at once
#     beside 4 streaming chats all answer 200 within the curl limit (60 s),
#     every chat stream ends with [DONE], and the vectors stay equal;
#     davros_engine_admit_waits_total stays 0;
#   - with a causal reranker (the second argument, optional, e.g.
#     Qwen3-Reranker-0.6B): /v1/rerank at --parallel 4 gives the --parallel 1
#     scores, alone and with 8 requests at once (each within 16 times one
#     request's time, at least 60 s);
#   - under --isolate-engine, at --parallel 1 (an exclusive job) and 4 (rows
#     beside generation, as batched steps of the engine process): the same
#     vectors, and the same rerank scores when a reranker is given.
# Usage: tests/e2e_rows_beside_gen.sh <decoder-embed.gguf> [causal-reranker.gguf]
# E2E_PORT: the server port (default 8097).
set -u

EMB="${1:?usage: e2e_rows_beside_gen.sh <decoder-embed.gguf> [causal-reranker.gguf]}"
RR="${2:-}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8097}"
URL="http://127.0.0.1:$PORT"
PY="${PYTHON:-python3}"
n_pass=0
n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }

[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release' first)" >&2; exit 1; }
TMP=$(mktemp -d)
SERVER_PID=
stop() {
    [ -n "$SERVER_PID" ] && { kill "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; }
    SERVER_PID=
}
trap 'stop; find "$TMP" -mindepth 0 -delete' EXIT

# start <model> <parallel> [flags...]: a server on PORT; 1 once /health answers.
start() {
    local m=$1 par=$2
    shift 2
    $BIN --model "$m" --port "$PORT" --server --web-ui off --no-update-check --threads 4 \
        --parallel "$par" --queue-size 64 --metrics "$@" > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s --max-time 5 -o /dev/null "$URL/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    echo "  (server did not start)"; tail -5 "$TMP/server.log"
    return 1
}

EMB_BODY='{"input":["The lighthouse keeper lit the lantern.","Storm over the harbour tonight.",
"A fog bell rang across the rocks as the tide came in, and the ships waited in the bay."]}'
# emb <out>: one embeddings request; its HTTP status on stdout.
emb() {
    curl -s --max-time 60 -o "$1" -w '%{http_code}' "$URL/v1/embeddings" \
        -H 'Content-Type: application/json' -d "$EMB_BODY"
}
# chat_stream <out>: a streamed greedy chat of 64 tokens; its HTTP status on stdout.
chat_stream() {
    curl -s -N --max-time 60 -o "$1" -w '%{http_code}' "$URL/v1/chat/completions" \
        -H 'Content-Type: application/json' \
        -d '{"messages":[{"role":"user","content":"Tell a story about the sea."}],
             "max_tokens":64,"temperature":0,"stream":true,"ignore_eos":true}'
}
# same_vectors <a.json> <b.json>: exit 0 when both hold the same vectors, bit for bit.
same_vectors() {
    "$PY" - "$1" "$2" <<'PY'
import json, sys
a, b = (json.load(open(p))["data"] for p in sys.argv[1:3])
sys.exit(0 if [d["embedding"] for d in a] == [d["embedding"] for d in b] else 1)
PY
}

# 1. Decoder embeddings: the exclusive path's vectors are the reference.
start "$EMB" 1 || exit 1
[ "$(emb "$TMP/ref.json")" = 200 ] && pass "--parallel 1: embeddings 200" \
    || fail "--parallel 1 embeddings"
stop
start "$EMB" 4 || exit 1
[ "$(emb "$TMP/p4.json")" = 200 ] && same_vectors "$TMP/ref.json" "$TMP/p4.json" \
    && pass "--parallel 4: the --parallel 1 vectors, bit for bit" \
    || fail "--parallel 4 embeddings differ from --parallel 1"

# 2. Under load: 16 multi-input requests at once beside 4 streaming chats.
# The clients' pids only: a bare wait would wait for the server too.
pids=()
for i in 1 2 3 4; do chat_stream "$TMP/chat$i.sse" > "$TMP/chat$i.code" & pids+=($!); done
sleep 0.3
for i in $(seq 1 16); do emb "$TMP/e$i.json" > "$TMP/e$i.code" & pids+=($!); done
wait "${pids[@]}"
ok=0 same=0
for i in $(seq 1 16); do
    [ "$(cat "$TMP/e$i.code")" = 200 ] && ok=$((ok + 1))
    same_vectors "$TMP/ref.json" "$TMP/e$i.json" 2>/dev/null && same=$((same + 1))
done
done_streams=0
for i in 1 2 3 4; do
    [ "$(cat "$TMP/chat$i.code")" = 200 ] && grep -q '^data: \[DONE\]' "$TMP/chat$i.sse" \
        && done_streams=$((done_streams + 1))
done
[ "$ok" = 16 ] && pass "16 concurrent embeddings beside 4 streams: 16 answered 200 within 60 s" \
    || fail "16 concurrent embeddings: $ok of 16 answered 200 within 60 s"
[ "$same" = 16 ] && pass "under load: every vector equals --parallel 1's" \
    || fail "under load: $same of 16 equal --parallel 1's vectors"
[ "$done_streams" = 4 ] && pass "the 4 chat streams finished ([DONE]) beside them" \
    || fail "chat streams beside embeddings: $done_streams of 4 finished"
w=$(curl -s --max-time 10 "$URL/metrics" | awk '/^davros_engine_admit_waits_total/ {print $2}')
[ "$w" = 0 ] && pass "davros_engine_admit_waits_total 0" || fail "admit waits: ${w:-none}"
stop

# 3. Causal rerank, when given.
if [ -n "$RR" ] && [ -f "$RR" ]; then
    RR_BODY='{"query":"What is the capital of France?","documents":[
"Paris is the capital of France.","The Eiffel Tower is in Paris.",
"Berlin is the capital of Germany.","Bananas are yellow."]}'
    rr() {   # rr <out.json> [curl limit, s]
        curl -s --max-time "${2:-60}" -o "$1" -w '%{http_code}' "$URL/v1/rerank" \
            -H 'Content-Type: application/json' -d "$RR_BODY"
    }
    scores() {
        "$PY" -c 'import json, sys
d = json.load(open(sys.argv[1]))["results"]
print(sorted((r["index"], r["relevance_score"]) for r in d))' "$1"
    }
    start "$RR" 1 || exit 1
    rr "$TMP/rr1.json" > /dev/null
    stop
    start "$RR" 4 || exit 1
    t0=$(date +%s%N)
    rr "$TMP/rr4.json" > /dev/null
    one_ms=$(( ($(date +%s%N) - t0) / 1000000 ))
    [ -s "$TMP/rr1.json" ] && [ "$(scores "$TMP/rr1.json")" = "$(scores "$TMP/rr4.json")" ] \
        && pass "causal rerank --parallel 4: the --parallel 1 scores" \
        || fail "causal rerank: $(head -c 200 "$TMP/rr4.json")"
    # The 8 rerank requests are compute bound and finish about one single
    # request's time apart, so the last answers near 8 times it: allow twice
    # that (at least 60 s), which still fails a hang on a slow host.
    lim=$(( one_ms * 16 / 1000 + 1 ))
    [ "$lim" -lt 60 ] && lim=60
    pids=()
    for i in $(seq 1 8); do rr "$TMP/rrc$i.json" "$lim" > "$TMP/rrc$i.code" & pids+=($!); done
    wait "${pids[@]}"
    ok=0
    for i in $(seq 1 8); do
        [ "$(cat "$TMP/rrc$i.code")" = 200 ] \
            && [ "$(scores "$TMP/rrc$i.json")" = "$(scores "$TMP/rr1.json")" ] && ok=$((ok + 1))
    done
    [ "$ok" = 8 ] && pass "8 concurrent rerank requests: 200 and the same scores" \
        || fail "concurrent rerank: $ok of 8 within ${lim} s (one took ${one_ms} ms)"
    stop
else
    echo "  (no causal reranker given: rerank checks skipped)"
fi

# 4. --isolate-engine: the engine process runs the same jobs, the exclusive
# path at --parallel 1 and the rows beside generation at --parallel 4, and
# the server gets their vectors and scores across the boundary.
for par in 1 4; do
    start "$EMB" "$par" --isolate-engine || { fail "isolated --parallel $par: no start"; continue; }
    code=$(emb "$TMP/iso$par.json")
    got=$(head -c 160 "$TMP/iso$par.json")
    steps=$(curl -s --max-time 10 "$URL/metrics" |
        awk '$1 == "davros_step_seconds_count" {print $2}')
    [ "$code" = 200 ] && same_vectors "$TMP/ref.json" "$TMP/iso$par.json" \
        && pass "--isolate-engine --parallel $par: embeddings 200, the in-process vectors" \
        || fail "--isolate-engine --parallel $par embeddings: $code $got"
    # The rows run as batched steps of the engine process's core.
    if [ "$par" = 4 ]; then
        [ "${steps:-0}" != 0 ] \
            && pass "--isolate-engine --parallel 4: the rows ran as steps ($steps)" \
            || fail "--isolate-engine --parallel 4: no batched step (${steps:-none})"
    fi
    if [ -n "$RR" ] && [ -f "$RR" ]; then
        stop
        start "$RR" "$par" --isolate-engine || { fail "isolated rerank: no start"; continue; }
        code=$(rr "$TMP/rri$par.json")
        got=$(head -c 160 "$TMP/rri$par.json")
        [ "$code" = 200 ] && [ "$(scores "$TMP/rr1.json")" = "$(scores "$TMP/rri$par.json")" ] \
            && pass "--isolate-engine --parallel $par: causal rerank, the in-process scores" \
            || fail "--isolate-engine --parallel $par rerank: $code $got"
    fi
    stop
done
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
