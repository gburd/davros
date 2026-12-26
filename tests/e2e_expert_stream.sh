#!/usr/bin/env bash
# shellcheck disable=SC2015  # pass() always returns 0, so A && pass || fail is if-then-else
# tests/e2e_expert_stream.sh: --expert-stream (ROADMAP 5.8) end to end.
#   - CLI: greedy text with the routed experts streamed through a cache of a
#     few experts (every layer evicts) equals the text from the mapping, with
#     and without --expert-prefetch, the run reports its reads, and the expert
#     summary goes to stderr, not into the text on stdout;
#   - --expert-hotlist: written at exit, then preloaded (same text, more
#     hits); another model's file and a hotlist without the stream refused;
#   - server: a chat request gets the same text with --expert-stream as
#     without it, 4 requests at once (--parallel 4) each get their text, and
#     GET /v1/config reports runtime.expert_stream (on, slots, direct);
#   - a --serve-model model beside the streamed one is read in at open as
#     usual (only the streamed model maps lazily);
#   - with E2E_SPLIT_MODEL (the first file of this model split by llama.cpp's
#     gguf-split), the split model streamed through the small cache gives the
#     one-file model's text;
#   - refusals: a dense model, a --device list, --fit and
#     DAVROS_MOE_FUSED=0.
# Usage: tests/e2e_expert_stream.sh <moe-model.gguf>
#   (e.g. TinyMixtral-4x248M Q4_K_M, or Qwen3-30B-A3B Q4_K_M)
set -u
MODEL="${1:?usage: e2e_expert_stream.sh <moe-model.gguf>}"
DENSE="${E2E_DENSE_MODEL:-models/smollm2-q8_0.gguf}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8711}"
URL="http://127.0.0.1:$PORT"
PY="${PYTHON:-python3}"
TMP=$(mktemp -d)
n_pass=0
n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SPID=""
cleanup() {
    [ -n "$SPID" ] && kill -9 "$SPID" 2>/dev/null
    find "$TMP" -mindepth 1 -delete 2>/dev/null
    rmdir "$TMP" 2>/dev/null
}
trap cleanup EXIT

[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release' first)"; exit 1; }
[ -f "$MODEL" ] || { echo "  (no model at $MODEL) skipped"; echo "0 passed, 0 failed"; exit 0; }

BASE=(--model "$MODEL" --prompt "The capital of France is" --temperature 0 --threads 4
      --no-update-check)
ARGS=("${BASE[@]}" --max-tokens 32)
text() { grep "capital of France" "$1" | head -1; }
# 128 tokens past any end-of-sequence, the whole reply: a 32-token reply that
# ends after 20 words does not show two kernels that part at word 40 (row
# 5-324: the experts as GGUF rows against the loader's x8 form).
LARGS=("${BASE[@]}" --max-tokens 128 --ignore-eos)
long() { awk 'f || /capital of France/ { f = 1; print }' "$1"; }

echo "=== 1. CLI: the same text through a small cache ==="
"$BIN" "${ARGS[@]}" > "$TMP/ref.txt" 2> "$TMP/ref.err"
# The engine thread prints the expert summary while the CLI thread may still
# hold the last text piece, so the summary goes to stderr, never into stdout.
grep -q 'Expert Utilisation' "$TMP/ref.err" && ! grep -q 'Expert Utilisation' "$TMP/ref.txt" \
    && pass "expert summary on stderr only" || fail "expert summary on stderr only"
# The cache sizes come from the model: its top-k (stdout's [MoE] line) and
# its routed experts, MoE layers x experts (the summary on stderr). The
# text is compared on stdout only: the engine thread's stderr lines can land
# inside the last text piece of a merged stream.
k=$(grep -o 'top_k=[0-9]*' "$TMP/ref.txt" | head -1 | cut -d= -f2)
all=$(grep -o 'Summary ([0-9]* MoE layers [^0-9]* [0-9]* experts' "$TMP/ref.err" |
      awk '{ print substr($2, 2) * $6 }')
# The cache's size in MiB for n experts: one expert's matrices, from the
# plan line of an auto run. A small cache holds 2 x top-k experts.
"$BIN" "${ARGS[@]}" --expert-stream > "$TMP/auto.txt" 2> "$TMP/auto.err"
one=$(grep -o 'experts of [0-9.]* MiB' "$TMP/auto.txt" | awk '{ print $3 }')
cache_mb() { echo "$one" | awk -v n="$1" '{ printf "%d", $1 * n + 1 }'; }
mb=$(cache_mb $((2 * ${k:-2})))
"$BIN" "${ARGS[@]}" --expert-stream --expert-cache-mb "$mb" > "$TMP/small.txt" 2> "$TMP/small.err"
"$BIN" "${ARGS[@]}" --expert-stream --expert-cache-mb "$mb" --expert-prefetch on \
    > "$TMP/ahead.txt" 2> "$TMP/ahead.err"
[ -n "$(text "$TMP/ref.txt")" ] && pass "mapped run answers" || fail "mapped run answers"
for f in auto small ahead; do
    if [ "$(text "$TMP/ref.txt")" = "$(text "$TMP/$f.txt")" ]; then pass "$f: same text"
    else fail "$f: same text"; fi
done
reads=$(grep -o '\] run: [0-9]* experts asked, [0-9.]*% hits, [0-9]* read' "$TMP/small.err" |
        awk '{ print $8 }')
[ "${reads:-0}" -gt 32 ] && pass "small cache reads experts ($reads)" \
    || fail "small cache reads ($reads)"
grep -q "read ahead (" "$TMP/ahead.err" && pass "read-ahead reported" || fail "read-ahead reported"

# --expert-hotlist: a run with no file writes one at exit; the next run
# with the file preloads the cache from it before the prompt, gives the
# same text, and has more hits than a cold run of the same cache (a cache
# of half the model's routed experts). A file for another model is
# refused.
HL=$TMP/run.hotlist
HARGS=("${ARGS[@]}" --expert-stream --expert-cache-mb "$(cache_mb $((${all:-48} / 2)))")
"$BIN" "${HARGS[@]}" > "$TMP/cold.txt" 2> "$TMP/cold.err"
"$BIN" "${HARGS[@]}" --expert-hotlist "$HL" > "$TMP/rec.txt" 2> "$TMP/rec.err"
head -1 "$HL" 2>/dev/null | grep -q '^davros-hotlist 1 ' &&
    grep -q 'hotlist written to' "$TMP/rec.err" \
    && pass "hotlist: written at exit ($(($(wc -l < "$HL") - 1)) experts)" \
    || fail "hotlist: not written ($(grep -m1 hotlist "$TMP/rec.err"))"
"$BIN" "${HARGS[@]}" --expert-hotlist "$HL" > "$TMP/pre.txt" 2> "$TMP/pre.err"
hits() { grep -o '\] run: [0-9]* experts asked, [0-9.]*% hits' "${1%.txt}.err" |
         awk '{ print $6 }' | tr -d '%'; }
loaded=$(grep -o 'preloaded [0-9]* of its [0-9]*' "$TMP/pre.txt")
grep -q 'hotlist .*: preloaded [1-9][0-9]* of its' "$TMP/pre.txt" \
    && [ "$(text "$TMP/ref.txt")" = "$(text "$TMP/pre.txt")" ] \
    && pass "hotlist: $loaded, same text" \
    || fail "hotlist: preload ($(grep -m1 hotlist "$TMP/pre.txt"))"
awk -v a="$(hits "$TMP/cold.txt")" -v b="$(hits "$TMP/pre.txt")" 'BEGIN { exit !(b > a) }' \
    && pass "hotlist: more hits than cold ($(hits "$TMP/cold.txt")% -> $(hits "$TMP/pre.txt")%)" \
    || fail "hotlist: hits $(hits "$TMP/cold.txt")% -> $(hits "$TMP/pre.txt")%"
printf 'davros-hotlist 1 3 5\n' > "$TMP/other.hotlist"
"$BIN" "${ARGS[@]}" --expert-stream --expert-hotlist "$TMP/other.hotlist" > "$TMP/oth.txt" 2>&1
rc=$?
[ $rc -ne 0 ] && grep -q 'expert-hotlist .*: made for 3 layers' "$TMP/oth.txt" \
    && pass "hotlist: another model's file refused" || fail "hotlist: other shape (rc $rc)"
"$BIN" "${ARGS[@]}" --expert-hotlist "$HL" > "$TMP/nost.txt" 2>&1
rc=$?
[ $rc -ne 0 ] && grep -q -- '--expert-hotlist needs --expert-stream' "$TMP/nost.txt" \
    && pass "hotlist: refused without --expert-stream" || fail "hotlist alone (rc $rc)"

# The experts' form is a matter of speed: a mapped run repacks Q4_K experts
# into the x8 form when it has room for the copies, and keeps GGUF rows when
# it has not or under --expert-stream. One reply, whichever it ran.
"$BIN" "${LARGS[@]}" > "$TMP/lref.txt" 2> /dev/null
DAVROS_TEST_FREE_RAM=300000000 "$BIN" "${LARGS[@]}" > "$TMP/lrows.txt" 2> /dev/null
"$BIN" "${LARGS[@]}" --expert-stream > "$TMP/lstr.txt" 2> /dev/null
[ -n "$(long "$TMP/lref.txt")" ] && [ "$(long "$TMP/lref.txt")" = "$(long "$TMP/lstr.txt")" ] \
    && pass "128 tokens: streamed, the mapped run's reply" || fail "128 tokens: streamed"
if grep -q 'Q4_K experts: .* repacked' "$TMP/lref.txt"; then
    ! grep -q 'Q4_K experts: .* repacked' "$TMP/lrows.txt" \
        && [ "$(long "$TMP/lref.txt")" = "$(long "$TMP/lrows.txt")" ] \
        && pass "128 tokens: GGUF rows for lack of room, the x8 run's reply" \
        || fail "128 tokens: GGUF rows for lack of room"
else
    echo "  (no x8 expert repack on this host or model) rows-for-lack-of-room check skipped"
fi

echo "=== 2. server: the same text, 4 at once, /v1/config ==="
serve() {
    timeout 600 "$BIN" --model "$MODEL" --server --port "$PORT" --threads 4 --parallel 4 \
        --no-update-check --web-ui off "$@" > "$TMP/server.log" 2>&1 < /dev/null &
    SPID=$!
    for _ in $(seq 1 300); do
        curl -sf "$URL/health" > /dev/null 2>&1 && return 0
        sleep 0.2
    done
    stop   # a slow start would hold the port for the next server
    return 1
}
stop() { kill "$SPID" 2>/dev/null; wait "$SPID" 2>/dev/null; SPID=""; }
ask() {
    local body="{\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],"
    body+="\"max_tokens\":24,\"temperature\":0}"
    curl -sf "$URL/v1/chat/completions" -H 'Content-Type: application/json' -d "$body" |
        "$PY" -c 'import json,sys; print(json.load(sys.stdin)["choices"][0]["message"]["content"])'
}
Q=("Name a colour." "Count to five." "Say hello." "What is two plus two?")
serve || fail "server starts"
for i in 0 1 2 3; do ask "${Q[$i]}" > "$TMP/ref$i.txt" || true; done
stop
serve --expert-stream --expert-cache-mb "$mb" || fail "streaming server starts"
cfg=$(curl -sf "$URL/v1/config")
echo "$cfg" | "$PY" -c '
import json, sys
r = json.load(sys.stdin)["runtime"]["expert_stream"]
sys.exit(0 if r["on"] and r["slots"] >= 3 and r["direct"] in (True, False) else 1)' \
    && pass "/v1/config: expert_stream on, slots, direct" || fail "/v1/config: expert_stream"
for i in 0 1 2 3; do ask "${Q[$i]}" > "$TMP/one$i.txt" || true; done
pids=()
for i in 0 1 2 3; do
    (ask "${Q[$i]}" > "$TMP/par$i.txt" || true) &
    pids+=($!)
done
wait "${pids[@]}"   # not a bare wait: that would wait for the server too
same=1
kill -0 "$SPID" 2>/dev/null || { fail "streaming server alive"; tail -20 "$TMP/server.log"; }
for i in 0 1 2 3; do
    cmp -s "$TMP/ref$i.txt" "$TMP/one$i.txt" || same=0
    [ -s "$TMP/ref$i.txt" ] || same=0
done
[ $same = 1 ] && pass "one at a time: the mapped server's text" || fail "one at a time: same text"
same=1
for i in 0 1 2 3; do cmp -s "$TMP/one$i.txt" "$TMP/par$i.txt" || same=0; done
[ $same = 1 ] && pass "4 at once: each its own text" || fail "4 at once: each its own text"
stop
# Top-k + 1 slots, the fewest the cache takes: a batched step of 4 rows can
# pin more experts than that, and the server says the overflow comes from
# the mapping.
serve --expert-stream --expert-cache-mb "$(cache_mb $((${k:-2} + 1)))" ||
    fail "top-k + 1 slot server starts"
grep -q "rows a step can pin up to" "$TMP/server.log" \
    && pass "a cache below a step's picks is noted" || fail "a cache below a step's picks is noted"
stop

# The served model's mapping, right after start and before any request to
# it: populated at open (most of the file resident; the loader drops only
# the pages it converted), not left to its first touch.
if [ -f "$DENSE" ] && [ -r /proc/self/smaps ]; then
    real=$(readlink -f "$DENSE")
    serve --expert-stream --expert-cache-mb "$mb" --serve-model "dense=$real" ||
        fail "server with --serve-model starts"
    dpid=$(pgrep -P "$SPID" -x davros | head -1)   # SPID is the timeout wrapper
    rss=$(awk -v f="$real" '$NF == f { on = 1; next } /^[0-9a-f]+-[0-9a-f]+ / { on = 0 }
                            on && /^Rss:/ { s += $2 } END { print s + 0 }' "/proc/${dpid:-0}/smaps")
    size=$(( $(stat -c %s "$real") / 1024 ))
    [ "$rss" -gt $(( size / 2 )) ] && pass "served model read in at open ($rss of $size KiB)" \
        || fail "served model read in at open ($rss of $size KiB)"
    stop
fi

echo "=== 3. a split GGUF (E2E_SPLIT_MODEL: the -00001-of-N file of this model split) ==="
SPLIT="${E2E_SPLIT_MODEL:-}"
if [ -n "$SPLIT" ] && [ -f "$SPLIT" ]; then
    SARGS=("${ARGS[@]}")
    SARGS[1]="$SPLIT"
    # stdout alone, as ref.txt: the text's last piece can land after stderr's lines.
    "$BIN" "${SARGS[@]}" --expert-stream --expert-cache-mb "$mb" > "$TMP/split.txt" \
        2> "$TMP/split.err"
    rc=$?
    [ $rc -eq 0 ] && [ "$(text "$TMP/ref.txt")" = "$(text "$TMP/split.txt")" ] \
        && pass "split GGUF streamed: the one file's text" || fail "split GGUF streamed (rc $rc)"
    sreads=$(grep -o '\] run: [0-9]* experts asked, [0-9.]*% hits, [0-9]* read' "$TMP/split.err" |
             awk '{ print $8 }')
    [ "${sreads:-0}" -gt 32 ] && pass "split GGUF: the small cache reads ($sreads)" \
        || fail "split GGUF: the small cache reads ($sreads)"
else
    echo "  (E2E_SPLIT_MODEL unset or missing) skipped"
fi

echo "=== 4. refusals ==="
if [ -f "$DENSE" ]; then
    "$BIN" --model "$DENSE" --prompt hi --max-tokens 2 --expert-stream --no-update-check \
        > "$TMP/dense.txt" 2>&1
    rc=$?
    [ $rc -ne 0 ] && grep -q "mixture-of-experts" "$TMP/dense.txt" && pass "dense model refused" \
        || fail "dense model refused (rc $rc)"
fi
# Beside a GPU --device it runs as the MoE split only (e2e_moe_split); what
# it cannot run beside is refused before any device opens.
for bad in "--device vulkan:0,vulkan:1"; do
    # shellcheck disable=SC2086  # $bad is two or three words on purpose
    timeout 60 "$BIN" --model "$MODEL" --server --port "$PORT" --no-update-check --expert-stream \
        $bad > "$TMP/dev.txt" 2>&1 < /dev/null
    rc=$?
    [ $rc -ne 0 ] && grep -q "does not run with" "$TMP/dev.txt" && pass "$bad refused" \
        || fail "$bad refused (rc $rc)"
done
timeout 60 "$BIN" "${ARGS[@]}" --expert-stream --fit auto > "$TMP/fit.txt" 2>&1 < /dev/null
rc=$?
[ $rc -ne 0 ] && grep -q "does not run with --fit" "$TMP/fit.txt" && pass "--fit refused" \
    || fail "--fit refused (rc $rc)"
DAVROS_MOE_FUSED=0 timeout 120 "$BIN" "${ARGS[@]}" --expert-stream > "$TMP/unfused.txt" 2>&1 \
    < /dev/null
rc=$?
[ $rc -ne 0 ] && grep -q "DAVROS_MOE_FUSED=0" "$TMP/unfused.txt" \
    && pass "DAVROS_MOE_FUSED=0 refused" || fail "DAVROS_MOE_FUSED=0 refused (rc $rc)"

echo "$n_pass passed, $n_fail failed"
[ $n_fail -eq 0 ]
