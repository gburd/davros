#!/usr/bin/env bash
# tests/e2e_completions.sh — POST /v1/completions (ROADMAP Stage 3.0,
# 2026-11-10): the OpenAI text_completion shape that `vllm bench serve
# --backend openai` and llama.cpp clients read.
#   - non-streaming: object text_completion, choices[0].text, usage;
#   - the prompt is fed as is (no chat template): a greedy continuation of
#     "The capital of France is" contains "Paris";
#   - streaming with stream_options.include_usage: text chunks, a chunk with
#     finish_reason, a usage chunk with "choices": [], then [DONE];
#   - prompt as a one-string array is accepted; a missing prompt and a
#     suffix get 400 naming the field (token-id prompts, several prompts
#     and echo: tests/e2e_sampling_api.sh);
#   - /metrics serving histograms counted the two generations (TTFT, prefill, e2e,
#     token totals match the responses' usage);
#   - without a seed, each request samples with its own seed (X-Davros-Seed),
#     and sending that seed back reproduces the text;
#   - a prompt longer than the context gets 400 invalid_request_error, streamed
#     or not (2026-11-13: a streamed one got a 200 with no tokens);
#   - with a Qwen3.5 model (DAVROS_QWEN35_MODEL; skipped, and said, without
#     one), a prompt answered after an
#     unrelated request gets the text it got before it (2026-11-30: the
#     linear-attention layers' recurrent state carried over between
#     requests); and with its attention KV capped at 512 positions
#     (DAVROS_TEST_Q35_KV_BYTES), /v1/models reports that context, a longer
#     prompt gets 400 and a long generation ends `length` there (2026-12-02:
#     the context stayed 2048 and such a prompt overflowed the KV cache).
# Usage: tests/e2e_completions.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_completions.sh <model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT=$((24000 + $$ % 10000))
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
cleanup() { [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT

$BIN --model "$MODEL" --port "$PORT" --server --web-ui off --metrics --no-update-check > "$TMP/server.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 240); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
    sleep 0.5
done
URL="http://127.0.0.1:$PORT/v1/completions"
post() { curl -s -o "$TMP/$1.out" -w '%{http_code}' -X POST "$URL" -H "Content-Type: application/json" -d "$2"; }

code=$(post plain '{"model":"m","prompt":"The capital of France is","max_tokens":8,"temperature":0}')
python3 - "$TMP/plain.out" "$code" <<'PY' && pass "non-streaming text_completion with usage, continues the raw prompt (Paris)" || fail "non-streaming: $(cat "$TMP/plain.out")"
import json, sys
d = json.load(open(sys.argv[1]))
assert sys.argv[2] == "200"
assert d["object"] == "text_completion" and d["id"].startswith("cmpl-")
c = d["choices"][0]
assert c["index"] == 0 and "Paris" in c["text"] and c["finish_reason"] in ("length", "stop")
u = d["usage"]
assert u["prompt_tokens"] > 0 and u["completion_tokens"] == 8 and u["total_tokens"] == u["prompt_tokens"] + 8
PY

code=$(post stream '{"prompt":["The capital of France is"],"max_tokens":4,"temperature":0,"stream":true,"stream_options":{"include_usage":true},"logprobs":null,"ignore_eos":true}')
python3 - "$TMP/stream.out" "$code" <<'PY' && pass "streaming: text chunks, finish chunk, usage chunk with no choices, [DONE]" || fail "streaming: $(head -c 600 "$TMP/stream.out")"
import json, sys
assert sys.argv[2] == "200"
events = [l[6:] for l in open(sys.argv[1]).read().split("\n") if l.startswith("data: ")]
assert events[-1] == "[DONE]"
chunks = [json.loads(e) for e in events[:-1]]
text = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"] is None]
fin = [c for c in chunks if c["choices"] and c["choices"][0]["finish_reason"]]
usage = [c for c in chunks if not c["choices"] and "usage" in c]
assert len(text) == 4 and all(c["object"] == "text_completion" for c in chunks)
assert len(fin) == 1 and fin[0]["choices"][0]["finish_reason"] == "length"
assert len(usage) == 1 and usage[0]["usage"]["completion_tokens"] == 4
assert chunks.index(usage[0]) == len(chunks) - 1
PY

for case in 'none:{"max_tokens":3}:prompt' 'suffix:{"prompt":"x","suffix":"y"}:suffix'; do
    name=${case%%:*}; rest=${case#*:}; body=${rest%:*}; param=${rest##*:}
    code=$(post "$name" "$body")
    if [ "$code" = "400" ] && grep -q "\"param\":\"$param\"" "$TMP/$name.out"; then
        pass "400 with param=$param for $name"
    else
        fail "$name: [$code] $(cat "$TMP/$name.out")"
    fi
done

# Seeds (after the metrics checks' requests, so their counts stay 2).
seeded() {  # seeded <out> [seed]
    curl -s -D "$TMP/$1.hdr" -o "$TMP/$1.out" -X POST "$URL" -H "Content-Type: application/json" \
        -d "{\"prompt\":\"Once upon a time\",\"max_tokens\":12,\"temperature\":1.2${2:+,\"seed\":$2}}"
    grep -i '^X-Davros-Seed:' "$TMP/$1.hdr" | awk '{print $2}' | tr -d '\r'
}
text() { python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["choices"][0]["text"])' "$TMP/$1.out"; }
curl -s "http://127.0.0.1:$PORT/metrics" > "$TMP/metrics.txt"
s1=$(seeded r1); s2=$(seeded r2)
s3=$(seeded r3 "$s1")
if [ -n "$s1" ] && [ "$s1" != "$s2" ] && [ "$s3" = "$s1" ] && [ "$(text r1)" = "$(text r3)" ]; then
    pass "unseeded requests get distinct seeds (X-Davros-Seed); sending one back repeats the text"
else
    fail "seeds: s1=$s1 s2=$s2 s3=$s3; r1='$(text r1)' r3='$(text r3)'"
fi
metrics_fail() { fail "metrics"; grep -E '_count|_sum|rejections' "$TMP/metrics.txt" | head -20; }
python3 - "$TMP/metrics.txt" <<'PY' \
    && pass "/metrics histograms count both generations (TTFT, prefill, e2e, 12 generated tokens)" \
    || metrics_fail
import re, sys
t = open(sys.argv[1]).read()
def val(name):
    m = re.search(r"^" + re.escape(name) + r" ([0-9.e+]+)$", t, re.M)
    return float(m.group(1)) if m else None
assert val("davros_time_to_first_token_seconds_count") == 2
assert val("davros_e2e_request_latency_seconds_count") == 2
assert val("davros_request_generation_tokens_sum") == 12          # 8 + 4
assert val('davros_time_to_first_token_seconds_bucket{le="+Inf"}') == 2
assert 0 < val("davros_time_to_first_token_seconds_sum") <= val("davros_e2e_request_latency_seconds_sum")
assert val("davros_request_prefill_time_seconds_count") == 2
prefill_sum = val("davros_request_prefill_time_seconds_sum")
assert 0 < prefill_sum <= val("davros_time_to_first_token_seconds_sum")
assert val("davros_inter_token_latency_seconds_count") == 10       # (8-1) + (4-1)
b = [int(x) for x in re.findall(r'davros_e2e_request_latency_seconds_bucket[{]le="[^"]+"[}] (\d+)', t)]
assert b == sorted(b)
PY

kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=

# A prompt that does not fit: a server with a 256-token context.
$BIN --model "$MODEL" --port "$PORT" --server --web-ui off --ctx-size 256 --no-update-check > "$TMP/server2.log" 2>&1 &
SERVER_PID=$!
for _ in $(seq 1 240); do
    curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
    sleep 0.5
done
long=$(python3 -c 'print(" ".join(["word"] * 400))')
for s in false true; do
    code=$(post "long_$s" "{\"prompt\":\"$long\",\"max_tokens\":8,\"stream\":$s}")
    if [ "$code" = 400 ] && grep -q '"invalid_request_error"' "$TMP/long_$s.out" && grep -q 'context' "$TMP/long_$s.out"; then
        pass "a prompt longer than the context: 400 invalid_request_error (stream=$s)"
    else
        fail "too-long prompt, stream=$s: [$code] $(head -c 300 "$TMP/long_$s.out")"
    fi
done
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=

Q35="${DAVROS_QWEN35_MODEL:-}"
if [ -n "$Q35" ] && [ -f "$Q35" ]; then
    # 512 positions of Qwen3.5-0.8B's attention KV (6 layers, 2 KV heads of 256).
    DAVROS_TEST_Q35_KV_BYTES=12582912 $BIN --model "$Q35" --port "$PORT" --server --web-ui off \
        --ctx-size 2048 --no-update-check > "$TMP/server3.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 1200); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && break
        sleep 0.5
    done
    a='{"prompt":"The capital of France is","max_tokens":12,"temperature":0}'
    post q35a "$a" > /dev/null
    b='{"prompt":"Once upon a time, in a small village by the sea, there lived",'
    post q35b "$b"'"max_tokens":12,"temperature":0}' > /dev/null
    post q35c "$a" > /dev/null
    text_of='import json,sys; print(json.load(open(sys.argv[1]))["choices"][0]["text"])'
    t1=$(python3 -c "$text_of" "$TMP/q35a.out" 2>/dev/null)
    t2=$(python3 -c "$text_of" "$TMP/q35c.out" 2>/dev/null)
    if [ -n "$t1" ] && [ "$t1" = "$t2" ]; then
        pass "Qwen3.5: the same prompt after another request gets the same text (\"$t1\")"
    else
        fail "Qwen3.5: the recurrent state carried over: \"$t1\" then \"$t2\""
    fi
    ctx=$(curl -s "http://127.0.0.1:$PORT/v1/models" |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["data"][0]["context_length"])')
    ids=$(python3 -c "print(list(range(100, 100 + $ctx + 50)))")
    code=$(post q35long "{\"prompt\":$ids,\"max_tokens\":4}")
    req='{"prompt":"Once upon a time","max_tokens":4096,"temperature":0,"ignore_eos":true}'
    post q35len "$req" > /dev/null
    usage='import json,sys; d=json.load(open(sys.argv[1]))
print(d["choices"][0]["finish_reason"], d["usage"]["total_tokens"])'
    got=$(python3 -c "$usage" "$TMP/q35len.out" 2>/dev/null)
    if [ "$ctx" -lt 2048 ] && [ "$code" = 400 ] && [ "$got" = "length $((ctx + 1))" ]; then
        pass "Qwen3.5 at its KV's $ctx positions: a longer prompt gets 400, a generation ends there"
    else
        fail "Qwen3.5 KV ceiling: context '$ctx', long prompt $code, generation '$got'"
    fi
    kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
else
    echo "  [SKIP] no Qwen3.5 model (DAVROS_QWEN35_MODEL)"
fi
echo
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" = 0 ]
