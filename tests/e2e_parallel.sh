#!/usr/bin/env bash
# e2e_parallel.sh — Phase 23 stage 2b: the --parallel N server over real
# sockets. Checks that N concurrent chat requests all run (no 429), give
# byte-for-byte the text a sequential server gives, that a whole-engine
# request (best_of) waits its turn among them, that the cancel endpoint
# stops only the request it names, that /v1/config and /metrics publish the
# slots, that --spec ngram gives the same text, that a model whose slots
# keep contiguous KV refuses --admission estimate and serves with reserve,
# that --admission reserve on a tight pool preempts nothing, and that
# --engines 2 serves the same text from both engines and keeps a repeated
# prompt on the engine that cached it; --prompt-cache-admit second keeps a
# prompt seen twice in the block cache past one-off prompts. With a
# recurrent model (Qwen3.5/3.6), --spec ngram and a draft model give the
# text and logprobs of --spec off while the verifier rejects some drafts.
#
# Usage: tests/e2e_parallel.sh <dense-model.gguf> [contiguous-slot-model.gguf]
#        [recurrent-model.gguf [its-draft.gguf]]
# (the second: a Mamba or Nemotron-H file, for the --admission checks, or
# ""; the third: a Qwen3.5/3.6 file for the recurrent speculation leg, the
# fourth its draft, default the model itself; a smaller Qwen3.5, e.g.
# Qwen3.5-0.8B for Qwen3.5-2B, makes the draft leg reject drafts too; for
# Qwen4, its MTP sidecar, mtp-*.gguf)
# Requires real downloaded models; not part of `make test`.
# E2E_PARALLEL_ARGS: extra flags for the parallel server only, e.g.
# "--device vulkan" (the sequential reference stays on the CPU, so the GPU
# must give the same text; use an F16 model, whose CPU path has no 8-bit
# activation rounding). E2E_PARALLEL_N: concurrent requests (default 4).
# E2E_RECURRENT_ARGS: a device for the recurrent model too, e.g. "--device
# vulkan": N requests at once there with --spec ngram give each one's --spec off
# text alone (logprobs within 1e-3): each slot's state is its own, and the device
# undoes the drafts the verifier rejects, or (a device without the undo) spec is
# off with its reason in /v1/config and nothing drafts.
# E2E_DFLASH_TARGET and E2E_DFLASH_DRAFT: a model and the DFlash draft made for
# it (e.g. Qwen3-4B and z-lab's Qwen3-4B-DFlash-b16 converted by llama.cpp): N
# requests at once with the draft give the sequential server's text and keep
# some drafts.
set -u

MODEL="${1:?usage: e2e_parallel.sh <dense-model.gguf> [contiguous-slot-model.gguf]}"
FALLBACK_MODEL="${2:-}"
RECURRENT_MODEL="${3:-}"
RECURRENT_DRAFT="${4:-$RECURRENT_MODEL}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8099}"
N="${E2E_PARALLEL_N:-4}"

n_pass=0
n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }

[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release' first)" >&2; exit 1; }
TMP=$(mktemp -d)
SERVER_PID=
stop_server() {
    [ -n "$SERVER_PID" ] && { kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; }
    SERVER_PID=
}
trap 'stop_server; rm -rf "$TMP"' EXIT

start_server() {   # model, extra args...
    local model="$1"; shift
    # shellcheck disable=SC2086  # E2E_SERVER_ARGS is a flag list
    $BIN --model "$model" --port "$PORT" --server --web-ui off --metrics ${E2E_SERVER_ARGS:-} "$@" \
        > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 120); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        sleep 0.5
    done
    fail "server never became ready (see $TMP/server.log)"
    stop_server   # a slow start would hold the port for the next server
    return 1
}

body() {   # i [extra json]
    printf '{"messages":[{"role":"user","content":"Count from 1 to %d in words, then name a colour."}],"max_tokens":40,"temperature":0%s}' \
        "$(( $1 + 3 ))" "${2:-}"
}

content() {   # file -> message content
    python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["choices"][0]["message"]["content"], end="")' "$1" 2>/dev/null
}

# --- Reference: the same requests on a sequential server. ---------------
start_server "$MODEL" || exit 1
for i in $(seq 1 $N); do
    curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
        -d "$(body "$i")" > "$TMP/seq$i.json"
done
stop_server

# --- Parallel server. -----------------------------------------------------
# shellcheck disable=SC2086  # E2E_PARALLEL_ARGS is a flag list
start_server "$MODEL" --parallel $N --queue-size 8 ${E2E_PARALLEL_ARGS:-} || exit 1
slots=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys; print(json.load(sys.stdin)["features"]["parallel"]["slots"])')
# The paged-pool checks need slots that share the KV pool; recurrent
# models' slots keep their own state (kv_block_tokens 0) and skip them.
paged=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys; print(json.load(sys.stdin)["features"]["parallel"].get("kv_block_tokens", 0))')
[ "$slots" = "$N" ] && pass "/v1/config features.parallel.slots = $N" || fail "/v1/config parallel slots = $slots, want $N"
curl -s "http://127.0.0.1:$PORT/metrics" | grep -q "^davros_generation_slots $N$" \
    && pass "/metrics davros_generation_slots $N" || fail "/metrics does not report $N slots"

for i in $(seq 1 $N); do
    curl -s -o "$TMP/par$i.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" -d "$(body "$i")" > "$TMP/par$i.code" &
    PIDS="${PIDS:-} $!"
done
wait $PIDS   # not a bare wait: that would also wait for the server
ok=1; same=1
for i in $(seq 1 $N); do
    [ "$(cat "$TMP/par$i.code")" = "200" ] || ok=0
    [ "$(content "$TMP/par$i.json")" = "$(content "$TMP/seq$i.json")" ] || {
        same=0
        echo "    request $i: sequential=$(content "$TMP/seq$i.json" | head -c 80)"
        echo "    request $i: parallel  =$(content "$TMP/par$i.json" | head -c 80)"
    }
done
[ $ok = 1 ] && pass "$N concurrent requests all answered 200 (none rejected)" || fail "a concurrent request was not 200"
[ $same = 1 ] && pass "parallel text is identical to the sequential server's" || fail "parallel text differs from sequential"
aw=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_engine_admit_waits_total /{print $2}')
[ "$aw" = 0 ] && pass "no admission waited for room in the engine's mailbox" \
    || fail "davros_engine_admit_waits_total '${aw:-missing}' after $N concurrent requests (want 0)"

# Whole-engine request (best_of) among batched ones: it waits, nobody fails.
for i in 1 2; do
    curl -s -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" -d "$(body "$i")" > "$TMP/mix$i.code" &
    MIX="${MIX:-} $!"
done
curl -s -o "$TMP/bo.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
    -H "Content-Type: application/json" -d "$(body 3 ',"best_of":2')" > "$TMP/bo.code" &
wait $MIX $!
if [ "$(cat "$TMP/mix1.code")$(cat "$TMP/mix2.code")$(cat "$TMP/bo.code")" = "200200200" ] &&
   python3 -c 'import json,sys; assert json.load(open(sys.argv[1]))["best_of"]["n"] == 2' "$TMP/bo.json" 2>/dev/null; then
    pass "best_of request runs between batched ones (all 200)"
else
    fail "mixed best_of + batched requests: codes $(cat "$TMP/mix1.code") $(cat "$TMP/mix2.code") $(cat "$TMP/bo.code")"
fi

if [ "${paged:-0}" -gt 0 ]; then
# Block prefix cache (ROADMAP 3.3b): a long prompt, then the same prompt
# while a long request keeps a slot busy, reuses the first one's cached
# blocks (prompt_tokens_details.cached_tokens) and gives the same text.
LONGQ="Read this list carefully: $(seq -s ' ' 1 160). Which number comes after 41?"
lbody() { printf '{"messages":[{"role":"user","content":"%s"}],"max_tokens":24,"temperature":0}' "$LONGQ"; }
curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d "$(lbody)" > "$TMP/pc1.json"
curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Tell a long story about a river."}],"max_tokens":300,"temperature":0}' \
    > /dev/null &
BUSY=$!
sleep 0.5
curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d "$(lbody)" > "$TMP/pc2.json"
wait $BUSY
cached=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["usage"]["prompt_tokens_details"]["cached_tokens"])' "$TMP/pc2.json" 2>/dev/null)
if [ "${cached:-0}" -gt 100 ] && [ "$(content "$TMP/pc1.json")" = "$(content "$TMP/pc2.json")" ]; then
    pass "a repeated prompt reuses cached KV while another slot is busy (cached_tokens $cached)"
else
    fail "repeated prompt: cached_tokens ${cached:-none}, text same: $([ "$(content "$TMP/pc1.json")" = "$(content "$TMP/pc2.json")" ] && echo yes || echo no)"
fi
else
    echo "  (block-cache check skipped: this model's slots keep their own KV)"
fi

# Cancel one streaming request by id; the other finishes normally.
curl -s -N -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Tell a long story about a lighthouse."}],"max_tokens":400,"temperature":0,"stream":true}' \
    > "$TMP/c1.sse" &
P1=$!
curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d '{"messages":[{"role":"user","content":"Tell a long story about a forest."}],"max_tokens":60,"temperature":0}' \
    > "$TMP/c2.json" &
P2=$!
id=
for _ in $(seq 1 100); do
    id=$(grep -o '"id":"chatcmpl-[^"]*"' "$TMP/c1.sse" 2>/dev/null | head -1 | cut -d'"' -f4)
    [ -n "$id" ] && break
    sleep 0.1
done
code=$(curl -s -o /dev/null -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions/cancel" \
    -H "Content-Type: application/json" -d "{\"id\":\"$id\"}")
wait $P1 $P2
if [ "$code" = "200" ] && grep -q '"finish_reason":"cancelled"' "$TMP/c1.sse" &&
   python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); assert d["choices"][0]["finish_reason"] in ("length","stop")' "$TMP/c2.json" 2>/dev/null; then
    pass "cancel stops only the named request"
else
    fail "cancel: endpoint $code, stream $(grep -o '"finish_reason":"[a-z]*"' "$TMP/c1.sse" | tail -1)"
fi
stop_server

# --- Preemption (ROADMAP 3.3c): a KV pool of one 256-position context for
# 8 requests that each grow to about 150 positions (ignore_eos). Running
# requests are preempted and recomputed; every one is answered with the
# text a sequential server gives. Then (ROADMAP 3.6) steps of at most 16
# tokens for 3 requests.
run_all() {   # tag ref n [extra json]: n concurrent requests -> $TMP/<tag>$i.json, compared
              # with $TMP/<ref>$i.json; prints "ok same"
    local tag=$1 ref=$2 n=$3 extra=${4:-} pids='' ok=1 same=1
    for i in $(seq 1 "$n"); do
        curl -s -o "$TMP/$tag$i.json" -w '%{http_code}' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
            -H "Content-Type: application/json" -d "$(body "$i" "$extra")" > "$TMP/$tag$i.code" &
        pids="$pids $!"
    done
    # shellcheck disable=SC2086  # a list of pids
    wait $pids
    for i in $(seq 1 "$n"); do
        [ "$(cat "$TMP/$tag$i.code")" = "200" ] || ok=0
        [ "$(content "$TMP/$tag$i.json")" = "$(content "$TMP/$ref$i.json")" ] || {
            same=0
            echo "    request $i: $ref=$(content "$TMP/$ref$i.json" | head -c 80)" >&2
            echo "    request $i: $tag=$(content "$TMP/$tag$i.json" | head -c 80)" >&2
        }
    done
    echo "$ok $same"
}
LONG=',"ignore_eos":true,"max_tokens":120'
admission() {   # the --admission /v1/config reports
    curl -s "http://127.0.0.1:$PORT/v1/config" |
        python3 -c 'import json, sys
print(json.load(sys.stdin)["features"]["parallel"]["admission"])'
}
if [ "${paged:-0}" -gt 0 ]; then
start_server "$MODEL" --ctx-size 256 || exit 1
for i in $(seq 1 8); do
    curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
        -d "$(body "$i" "$LONG")" > "$TMP/lseq$i.json"
done
stop_server
start_server "$MODEL" --parallel 8 --queue-size 8 --ctx-size 256 --kv-ram-fraction 0.00001 || exit 1
res=$(run_all pre lseq 8 "$LONG")
pre=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_preemptions_total /{print $2}')
adm=$(admission)
if [ "$res" = "1 1" ] && [ "${pre:-0}" -gt 0 ] && [ "$adm" = "estimate" ]; then
    pass "a pool for one context: 8 requests, the sequential text ($pre preemptions, $adm)"
else
    fail "small pool: all 200 and same text '$res', preemptions ${pre:-none}, $adm (want estimate)"
fi
stop_server
# --admission reserve (ROADMAP 3.6): the same pool, a request starts only
# once its max_tokens fit too; none is preempted, every one gets its text.
start_server "$MODEL" --parallel 8 --queue-size 8 --ctx-size 256 --kv-ram-fraction 0.00001 \
    --admission reserve || exit 1
res=$(run_all res lseq 8 "$LONG")
pre=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_preemptions_total /{print $2}')
adm=$(admission)
if [ "$res" = "1 1" ] && [ "${pre:-x}" = "0" ] && [ "$adm" = "reserve" ]; then
    pass "--admission reserve: the same pool, 8 requests, the sequential text, 0 preemptions"
else
    fail "--admission reserve: all 200 and same text '$res', preemptions ${pre:-none}, $adm"
fi
stop_server
start_server "$MODEL" --parallel "$N" --queue-size 8 --max-batched-tokens 16 --max-seqs 3 \
    --prefill-budget 6 || exit 1
cfg=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c '
import json, sys
p = json.load(sys.stdin)["features"]["parallel"]
print(p["batch_tokens"], p["max_seqs"], p["kv_block_tokens"], p["prefill_budget"])')
res=$(run_all cap seq "$N")
if [ "$cfg" = "16 3 16 6" ] && [ "$res" = "1 1" ]; then
    pass "16 tokens, 3 requests, a 6-row prefill budget (/v1/config): $N requests, sequential text"
else
    fail "--max-batched-tokens 16 --max-seqs 3 --prefill-budget 6: /v1/config '$cfg'" \
         "(want '16 3 16 6'), all 200 and same text '$res'"
fi
stop_server
# --prompt-cache-admit second (ROADMAP libxtc facilities, xtc_prob): idle
# cached blocks for about 22 blocks (--prompt-cache-mb 16). A prompt sent
# twice, then 8 one-off prompts, then the first prompt again: with the
# plain LRU the one-offs push its blocks out; seen twice, they stay.
admit_req() {   # content -> $TMP/adm.json
    curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
        -H "Content-Type: application/json" \
        -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$1\"}],\"max_tokens\":4}" \
        > "$TMP/adm.json"
}
admit_run() {   # mode -> "<cached tokens> <prompt tokens> <mode in /v1/config>" of the last send
    start_server "$MODEL" --parallel 2 --prompt-cache-mb 16 --prompt-cache-admit "$1" || return
    local shared i c m
    shared="You are a careful assistant. Rules: $(seq -s ' ' 200 260). Answer briefly."
    admit_req "$shared"; admit_req "$shared"
    for i in $(seq 1 8); do
        admit_req "One-off question number $i: $(seq -s ' ' $((i * 1000)) $((i * 1000 + 25)))"
    done
    admit_req "$shared"
    c=$(python3 -c 'import json,sys
u = json.load(open(sys.argv[1]))["usage"]
print(u["prompt_tokens_details"]["cached_tokens"], u["prompt_tokens"])' "$TMP/adm.json")
    m=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys
print(json.load(sys.stdin)["features"]["parallel"]["kv_block_admit"])')
    stop_server
    echo "$c $m"
}
lru=$(admit_run first); two=$(admit_run second)
read -r lru_c lru_n lru_m <<< "$lru"; read -r two_c two_n two_m <<< "$two"
msg="--prompt-cache-admit second keeps a prompt seen twice past 8 one-offs"
if [ "$lru_m" = first ] && [ "$two_m" = second ] && [ "${lru_c:-0}" -lt 64 ] &&
   [ "${two_c:-0}" -ge $(( (${two_n:-0} - 1) / 16 * 16 )) ] && [ "${two_c:-0}" -gt 0 ]; then
    pass "$msg (cached $two_c of $two_n tokens; first: $lru_c of $lru_n)"
else
    fail "--prompt-cache-admit: first '$lru', second '$two' (cached, prompt tokens, mode)"
fi
else
    echo "  (paged-pool checks skipped: this model's slots keep their own KV)"
fi

# --- Speculative decoding (ROADMAP 3.7): --spec ngram drafts tokens from
# each request's own text; the text is the sequential server's (greedy),
# /v1/config says so, /metrics counts the drafts, and a request's
# "speculative": false opts out (no drafts).
# shellcheck disable=SC2086  # E2E_PARALLEL_ARGS is a flag list
# --spec-tokens above the server's 8 is clamped to 8, with a notice.
start_server "$MODEL" --parallel "$N" --queue-size 8 --spec ngram --spec-tokens 12 ${E2E_PARALLEL_ARGS:-} || exit 1
cfg=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys; p=json.load(sys.stdin)["features"]["parallel"]; print(p["spec"], p["spec_tokens"])')
res=$(run_all spec seq "$N")
m=$(curl -s "http://127.0.0.1:$PORT/metrics")
prop=$(echo "$m" | awk '/^davros_spec_proposed_total /{print $2}')
acc=$(echo "$m" | awk '/^davros_spec_accepted_total /{print $2}')
if [ "$cfg" = "ngram 8" ] && grep -q "drafts at most 8 tokens per step" "$TMP/server.log" && [ "$res" = "1 1" ] && [ "${prop:-0}" -gt 0 ] && [ "${acc:--1}" -ge 0 ]; then
    pass "--spec ngram: $N requests, the sequential text ($prop drafts, $acc accepted)"
else
    fail "--spec ngram: /v1/config '$cfg' (want 'ngram 8' and the clamp notice), all 200 and same text '$res', drafts '${prop:-}' accepted '${acc:-}'"
fi
res=$(run_all nospec seq "$N" ',"speculative":false')
prop2=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_spec_proposed_total /{print $2}')
if [ "$res" = "1 1" ] && [ "${prop2:-x}" = "${prop:-y}" ]; then
    pass "\"speculative\": false: no drafts, the sequential text"
else
    fail "\"speculative\": false: same text '$res', drafts before $prop after $prop2"
fi
stop_server

# --spec auto (the default): prompt lookup with a GPU device (vulkan, cuda or
# hip), off on the CPU.
# shellcheck disable=SC2086  # E2E_PARALLEL_ARGS is a flag list
start_server "$MODEL" --parallel "$N" --queue-size 8 ${E2E_PARALLEL_ARGS:-} || exit 1
auto=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys; print(json.load(sys.stdin)["features"]["parallel"]["spec"])')
want=off
case " ${E2E_PARALLEL_ARGS:-} " in *" --device "*) want=ngram;; esac
[ "$auto" = "$want" ] && pass "--spec auto: $auto" || fail "--spec auto: /v1/config spec '$auto', want '$want'"
stop_server

# A draft model (--draft-model, here the model itself): drafts by default,
# /v1/config names it, the text is the sequential server's. It drafts where
# the core has the SIMD pool to itself (e2e_gpu_spec covers a GPU part), so
# this runs without E2E_PARALLEL_ARGS.
start_server "$MODEL" --parallel "$N" --queue-size 8 --draft-model "$MODEL" --spec-tokens 4 || exit 1
cfg=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys; p=json.load(sys.stdin)["features"]["parallel"]; print(p["spec"], p["draft_model"] is not None)')
res=$(run_all draft seq "$N")
acc=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_spec_accepted_total /{print $2}')
if [ "$cfg" = "draft True" ] && [ "$res" = "1 1" ] && [ "${acc:-0}" -gt 0 ]; then
    pass "--draft-model with --parallel: $N requests, the sequential text ($acc draft tokens kept)"
else
    fail "--draft-model: /v1/config '$cfg' (want 'draft True'), all 200 and same text '$res', kept '${acc:-}'"
fi
stop_server

# A DFlash draft (row 3-113) drafts a block per pass from its model's hidden
# states: the text is the sequential server's, drafts are kept, and
# /v1/config says "dflash". The reference runs here, on its own model.
if [ -n "${E2E_DFLASH_TARGET:-}" ] && [ -n "${E2E_DFLASH_DRAFT:-}" ]; then
    start_server "$E2E_DFLASH_TARGET" || exit 1
    for i in $(seq 1 "$N"); do
        curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
            -H "Content-Type: application/json" -d "$(body "$i" "$LONG")" > "$TMP/dfseq$i.json"
    done
    stop_server
    start_server "$E2E_DFLASH_TARGET" --parallel "$N" --queue-size 8 \
        --draft-model "$E2E_DFLASH_DRAFT" --spec-tokens 8 || exit 1
    cfg=$(curl -s "http://127.0.0.1:$PORT/v1/config" |
        python3 -c 'import json,sys; print(json.load(sys.stdin)["features"]["parallel"]["spec"])')
    res=$(run_all dfpar dfseq "$N" "$LONG")
    acc=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_spec_accepted_total /{print $2}')
    if [ "$cfg" = "dflash" ] && [ "$res" = "1 1" ] && [ "${acc:-0}" -gt 0 ]; then
        pass "DFlash draft with --parallel: $N requests, the sequential text ($acc drafts kept)"
    else
        fail "DFlash draft: /v1/config spec '$cfg' (want dflash), all 200 and same text '$res',\
 kept '${acc:-}'"
    fi
    stop_server
fi

# --- --kv-offload: the KV pool on disk (2026-11-17); the blocks and the
# sequential text as without it.
mkdir -p "$TMP/kv"
start_server "$MODEL" --parallel "$N" --queue-size 8 --kv-offload "$TMP/kv" || exit 1
blk=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys; print(json.load(sys.stdin)["features"]["parallel"]["kv_block_tokens"])')
# The mapping is visible in Linux's /proc/<pid>/maps; elsewhere only the
# block size and the replies are checked.
# (Git Bash on Windows has a /proc/<pid>/maps without the native mappings.)
if [ -r "/proc/$SERVER_PID/maps" ] && [ ! -e "/proc/$SERVER_PID/winpid" ]; then
    mapped=$(grep -c "$TMP/kv/davros-kv-" "/proc/$SERVER_PID/maps" 2>/dev/null)
else
    mapped="n/a"
fi
res=$(run_all off seq "$N")
if [ "$blk" = "16" ] && { [ "$mapped" = "n/a" ] || [ "${mapped:-0}" -gt 0 ]; } && [ "$res" = "1 1" ]; then
    pass "--kv-offload: the KV pool (16-token blocks) is a file in the offload dir; $N requests, the sequential text"
else
    fail "--kv-offload: kv_block_tokens '$blk' (want 16), mappings in the dir ${mapped:-0}, all 200 and same text '$res'"
fi
stop_server

# --- --max-queued-tokens (ROADMAP 3.6): while one request still runs its
# prompt (a long one), a second is answered 503 with a Retry-After and a
# message naming the backlog; /v1/config and /metrics report the cap and
# the backlog; once the first is done the second is served.
start_server "$MODEL" --parallel "$N" --queue-size 8 --max-queued-tokens 64 || exit 1
BIGQ="Summarise this: $(seq -s ' ' 1 1500)"
bigbody="{\"messages\":[{\"role\":\"user\",\"content\":\"$BIGQ\"}],"
bigbody="$bigbody\"max_tokens\":8,\"temperature\":0}"
curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
    -d "$bigbody" -o /dev/null &
BIG=$!
qt=0
for _ in $(seq 1 100); do
    qt=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_queued_prompt_tokens /{print $2}')
    [ "${qt:-0}" -gt 64 ] && break
    sleep 0.05
done
code=$(curl -s -D "$TMP/mqt.hdr" -o "$TMP/mqt.json" -w '%{http_code}' -X POST \
    "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" -d "$(body 1)")
ra=$(awk -F': ' 'tolower($1)=="retry-after"{print $2+0}' "$TMP/mqt.hdr")
cap=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c '
import json, sys
print(json.load(sys.stdin)["features"]["max_queued_tokens"])' 2>/dev/null)
wait $BIG
after=$(curl -s -o /dev/null -w '%{http_code}' -X POST \
    "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" -d "$(body 1)")
if [ "$code" = "503" ] && [ "${ra:-0}" -ge 1 ] && [ "${ra:-0}" -le 60 ] && [ "$cap" = "64" ] &&
   grep -q "prompt backlog is full" "$TMP/mqt.json" && [ "$after" = "200" ]; then
    pass "--max-queued-tokens 64: 503, Retry-After $ra s while $qt prompt tokens wait; then 200"
else
    why="code $code Retry-After '${ra:-}' backlog '$qt' cap '$cap' after '$after'"
    fail "--max-queued-tokens: $why; $(head -c 200 "$TMP/mqt.json")"
fi
stop_server

# --- --engines 2 (ROADMAP 3.9): two engines, each its own device thread and
# pool. Every request gets the sequential text, both engines run some of
# them (davros_device_jobs_total cpu0 and cpu1), and a conversation's second
# turn finds its prefix in the engine that served the first.
start_server "$MODEL" --parallel "$N" --queue-size 8 --engines 2 || exit 1
eng=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys; print(json.load(sys.stdin)["features"]["parallel"]["engines"])')
res=$(run_all eng seq "$N")
jobs=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk -F'[ "]' '/^davros_device_jobs_total\{device="cpu[01]"/{if ($(NF) > 0) n++} END{print n+0}')
if [ "$eng" = "2" ] && [ "$res" = "1 1" ] && [ "$jobs" = "2" ]; then
    pass "--engines 2: $N requests, the sequential text, both engines (cpu0, cpu1) ran jobs"
else
    fail "--engines 2: /v1/config engines '$eng', all 200 and same text '$res', engines that ran jobs $jobs of 2"
fi
LONGQ="Read this list carefully: $(seq -s ' ' 1 160). Which number comes after 41?"
for t in 1 2; do
    curl -s -X POST "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
        -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$LONGQ\"}],\"max_tokens\":16,\"temperature\":0}" > "$TMP/eng-pc$t.json"
done
cached=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["usage"]["prompt_tokens_details"]["cached_tokens"])' "$TMP/eng-pc2.json" 2>/dev/null)
if [ "${cached:-0}" -gt 100 ]; then
    pass "--engines 2: a repeated prompt goes to the engine that cached it (cached_tokens $cached)"
else
    fail "--engines 2: repeated prompt cached_tokens ${cached:-none}"
fi
stop_server

# --engines 2 x --parallel 4 has 8 slots: 6 requests at once must all run,
# however their prefixes hash (a full engine sends the rest to the other),
# with no queue to hide a refusal; and the metrics sum both engines.
start_server "$MODEL" --parallel 4 --engines 2 --threads 4 || exit 1
codes=''
for round in $(seq 1 10); do
    pids=''
    for i in $(seq 1 6); do
        curl -s -o /dev/null -w '%{http_code}\n' -X POST "http://127.0.0.1:$PORT/v1/chat/completions" \
            -H "Content-Type: application/json" \
            -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Round $round question $i: name a colour\"}],\"max_tokens\":24,\"temperature\":0}" \
            > "$TMP/rt$round-$i.code" &
        pids="$pids $!"
    done
    # shellcheck disable=SC2086  # a list of pids
    wait $pids
    codes="$codes $(cat "$TMP"/rt"$round"-*.code | tr '\n' ' ')"
done
n200=$(echo "$codes" | tr ' ' '\n' | grep -c '^200$')
cfg=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys; p=json.load(sys.stdin); q=p["features"]["parallel"]; print(q["engines"], q["engine_threads"], p["runtime"]["threads"])')
met=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_generation_slots /{s=$2} /^davros_engine_routed_total/{r+=$2} END{print s, r}')
if [ "$n200" = "60" ] && [ "$cfg" = "2 2 4" ] && [ "$met" = "8 60" ]; then
    pass "--engines 2 x --parallel 4: 6 requests at once, 10 rounds, 60 x 200; 2 threads each; /metrics 8 slots, 60 routed"
else
    fail "--engines 2 x --parallel 4: $n200 of 60 got 200 ($codes); engines, threads each, threads '$cfg'; slots, routed '$met'"
fi
stop_server

# --engines 2 without --parallel runs one engine, and it keeps every thread.
start_server "$MODEL" --engines 2 --threads 4 || exit 1
cfg=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json,sys; p=json.load(sys.stdin); q=p["features"]["parallel"]; print(q["engines"], q["engine_threads"], p["runtime"]["threads"])')
grep -q "one engine on all 4 threads" "$TMP/server.log" && warned=1 || warned=0
if [ "$cfg" = "1 4 4" ] && [ "$warned" = 1 ]; then
    pass "--engines 2 without --parallel: one engine on all 4 threads, with a warning"
else
    fail "--engines 2 without --parallel: engines, threads each, threads '$cfg', warning $warned"
fi
stop_server

# Priority across engines (--engines 2 --parallel 2): all 4 slots busy
# with long requests, four of priority 0 queued (the router balances them,
# two per engine), then one of -1. The urgent one ties on both engines (no
# urgent work ahead anywhere), so it starts first on the engine it goes
# to, but that engine may free its slots last: which engine finishes its
# running work first depends on host load, which the router cannot see.
# Then the other engine runs its two queued requests before the urgent one
# starts. So the bound is: it finishes before the two queued on its own
# engine, i.e., first, second or third of the queued. It asks for fewer
# tokens than they do, so a start in the same step as one of them still
# finishes first. /load sums both engines.
start_server "$MODEL" --engines 2 --parallel 2 --queue-size 8 --threads 4 || exit 1
prio=$(python3 - "$PORT" <<'PY'
import json, sys, threading, time, urllib.request
base = "http://127.0.0.1:%s" % sys.argv[1]
def post(body):
    req = urllib.request.Request(base + "/v1/completions", json.dumps(body).encode(),
                                 {"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r: return r.read()
def load():
    try:
        with urllib.request.urlopen(base + "/load", timeout=5) as r: return json.loads(r.read())
    except urllib.error.HTTPError as e: return json.loads(e.read())
order, lock = [], threading.Lock()
def run(name, prio, n):
    post({"prompt": "Story %s:" % name, "max_tokens": n, "temperature": 0, "ignore_eos": True, "priority": prio})
    with lock: order.append(name)
def wait_for(key, n):
    for _ in range(400):
        if load()[key] >= n: return
        time.sleep(0.02)
ths = []
for i, (name, prio, n) in enumerate([("hold%d" % j, 0, 160) for j in range(4)]):
    th = threading.Thread(target=run, args=(name, prio, n)); th.start(); ths.append(th); wait_for("running", i + 1)
for i, name in enumerate(["a", "b", "c", "d"]):
    th = threading.Thread(target=run, args=(name, 0, 24)); th.start(); ths.append(th); wait_for("waiting", i + 1)
l = load()
th = threading.Thread(target=run, args=("urgent", -1, 8)); th.start(); ths.append(th)
[t.join() for t in ths]
rest = [x for x in order if not x.startswith("hold")]
print(l["running"], l["waiting"], l["slots"], rest.index("urgent"))
PY
)
read -r p_run p_wait p_slots p_place <<< "$prio"
if [ "${p_run:-}" = 4 ] && [ "${p_wait:-}" = 4 ] && [ "${p_slots:-}" = 4 ] && [ "${p_place:-9}" -le 2 ]; then
    pass "--engines 2: priority -1 behind four queued priority 0 finishes before the two on its engine (place $p_place); /load 4 running, 4 waiting, 4 slots"
else
    fail "--engines 2 priority: /load running, waiting, slots and urgent's place among the queued '$prio'"
fi
stop_server

# N engines each need KV for a whole context: with a KV budget (a small
# --kv-ram-fraction) that holds 1.5 contexts, --engines 2 refuses to start
# and says why, and one engine starts.
kvb=$(python3 - "$MODEL" <<'PY'
import struct, sys
# Bytes per KV position (F32 K and V, every layer) from the GGUF header.
f = open(sys.argv[1], 'rb'); f.read(8); nt, nkv = struct.unpack('<QQ', f.read(16))
def s(): (n,) = struct.unpack('<Q', f.read(8)); return f.read(n).decode()
SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
def v(t):
    if t == 8: return s()
    if t == 9:
        (et,) = struct.unpack('<I', f.read(4)); (n,) = struct.unpack('<Q', f.read(8))
        return [v(et) for _ in range(n)]
    b = f.read(SZ[t]); return struct.unpack('<f', b)[0] if t == 6 else int.from_bytes(b, 'little')
kv = {}
for _ in range(nkv):
    k = s(); (t,) = struct.unpack('<I', f.read(4)); kv[k] = v(t)
a = kv['general.architecture']; L = kv[a + '.block_count']; H = kv[a + '.attention.head_count']
KH = kv.get(a + '.attention.head_count_kv', H); D = kv[a + '.embedding_length'] // H
print(L * KH * D * 4 * 2)
PY
)
# MemAvailable is Linux's: elsewhere (Git Bash's /proc/meminfo lacks it) this check is skipped.
if grep -q '^MemAvailable:' /proc/meminfo 2>/dev/null; then
avail=$(awk '/MemAvailable/{print $2 * 1024}' /proc/meminfo)
frac=$(python3 -c "print('%.6f' % (1.5 * 1024 * $kvb / $avail))")
timeout 120 $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --parallel 2 --engines 2 \
    --ctx-size 1024 --kv-ram-fraction "$frac" > "$TMP/kv2.log" 2>&1
rc=$?
start_server "$MODEL" --parallel 2 --ctx-size 1024 --kv-ram-fraction "$frac" && one=1 || one=0
stop_server
if [ "$rc" != 0 ] && [ "$rc" != 124 ] && grep -q "each engine needs KV for one whole context" "$TMP/kv2.log" &&
    [ "$one" = 1 ]; then
    pass "--engines 2 refuses a KV budget of 1.5 contexts (exit $rc, with the numbers); one engine starts"
else
    fail "--engines 2, KV for 1.5 contexts (--kv-ram-fraction $frac): exit $rc, one engine started $one; $(tail -2 "$TMP/kv2.log")"
fi
else
    echo "  (skipped: --engines 2 KV refusal needs /proc/meminfo)"
fi

# --- A model whose batched slots keep contiguous KV (Mamba,
# Nemotron-H): it refuses --admission estimate by name, and serves --parallel
# batched with reserve in effect and no block pool. ---
if [ -n "$FALLBACK_MODEL" ]; then
    timeout 120 $BIN --model "$FALLBACK_MODEL" --port "$PORT" --server --web-ui off --parallel $N \
        --admission estimate > "$TMP/adm.log" 2>&1
    rc=$?
    if [ "$rc" != 0 ] && [ "$rc" != 124 ] && grep -q "use --admission reserve" "$TMP/adm.log"; then
        pass "--admission estimate on a model with contiguous slots is refused at start (exit $rc)"
    else
        fail "--admission estimate on the fallback model: exit $rc; $(tail -1 "$TMP/adm.log")"
    fi
    start_server "$FALLBACK_MODEL" --parallel $N || exit 1
    out=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c '
import json, sys
p = json.load(sys.stdin)["features"]["parallel"]
print(p["slots"], p["admission"], p["kv_block_tokens"])')
    if [ "$out" = "$N reserve 0" ]; then
        pass "contiguous-slot model: $N slots, admission reserve, no block pool"
    else
        fail "contiguous-slot model: slots, admission, kv_block_tokens '$out' (want $N reserve 0)"
    fi
    stop_server
fi

# --- Speculative decoding on a recurrent model (ROADMAP 3.7): Qwen3.5's
# DeltaNet and conv state undo the draft rows the verifier rejects
# (Q35Rollback), so with prompt lookup and with a draft model each request's
# text and every token's logprob equal --spec off's; drafts were rejected
# as well as kept, so the undo ran (the draft leg rejects only with a
# draft other than the model itself). ---
if [ -n "$RECURRENT_MODEL" ]; then
    rq() {   # tag [serial]: N requests -> $TMP/r<tag><i>.txt (code, content, logprobs)
        local pids='' msg opts
        opts='"max_tokens":64,"temperature":0,"logprobs":true'
        opts="$opts"',"chat_template_kwargs":{"enable_thinking":false}'
        for i in $(seq 1 "$N"); do
            msg="Repeat this list $((i + 2)) times exactly: alpha, beta, gamma, delta."
            curl -s -o "$TMP/r$1$i.json" -w '%{http_code}' -X POST \
                "http://127.0.0.1:$PORT/v1/chat/completions" -H "Content-Type: application/json" \
                -d "{\"messages\":[{\"role\":\"user\",\"content\":\"$msg\"}],$opts}" \
                > "$TMP/r$1$i.code" &
            pids="$pids $!"
            # serial: each waits for the one before (a one-slot server on a slow device would
            # time the last ones out in its queue)
            [ -n "${2:-}" ] && wait $!
        done
        # shellcheck disable=SC2086  # a list of pids
        wait $pids
        for i in $(seq 1 "$N"); do
            python3 -c 'import json, sys
c = json.load(open(sys.argv[1]))["choices"][0]
lp = [t["logprob"] for t in c["logprobs"]["content"]]
print(sys.argv[2], repr(c["message"].get("content")), lp)' \
                "$TMP/r$1$i.json" "$(cat "$TMP/r$1$i.code")" > "$TMP/r$1$i.txt" 2>/dev/null ||
                echo bad > "$TMP/r$1$i.txt"
        done
    }
    same_as_off() {   # tag -> how many of the N replies equal --spec off's
        local k=0
        for i in $(seq 1 "$N"); do
            cmp -s "$TMP/r$1$i.txt" "$TMP/roff$i.txt" && k=$((k + 1))
        done
        echo $k
    }
    drafts() {   # "proposed accepted" from /metrics
        curl -s "http://127.0.0.1:$PORT/metrics" |
            awk '/^davros_spec_proposed_total /{p=$2}
                 /^davros_spec_accepted_total /{a=$2} END{print p+0, a+0}'
    }
    start_server "$RECURRENT_MODEL" --parallel "$N" --queue-size 8 --spec off || exit 1
    rq off
    stop_server
    ok_off=$(grep -c '^200 ' "$TMP"/roff*.txt | awk -F: '{s+=$2} END{print s}')
    [ "$ok_off" = "$N" ] || fail "recurrent --spec off: $ok_off of $N replies read"
    if [ -n "${E2E_RECURRENT_ARGS:-}" ]; then
        # The device's text, one request at a time, is the reference: its f32 activations part
        # from the CPU's 8-bit ones at near ties, so the CPU's text is not. A context of 4096:
        # at Qwen3.5's own 262144 the KV of 4 slots is one 6.4 GB buffer, past llvmpipe's and
        # many GPUs' largest allocation, which nothing clamps the context to yet. Both device
        # servers keep Vulkan's steps on the matvec, whose rows do not depend on the step's
        # other rows: with cooperative matrices a step past 4 rows takes f16 inputs, and which
        # prompt rows meet in one step follows how the N requests arrive, which moved an A10G's
        # logprobs 2e-2 to 1.4e-1 from the one-at-a-time run, texts equal (row 5-267).
        export DAVROS_VK_MV_ROWS=256 DAVROS_VK_MV_Q8_ROWS=256
        # shellcheck disable=SC2086  # a flag list
        start_server "$RECURRENT_MODEL" --parallel 1 --queue-size 8 --spec off --ctx-size 4096 \
            $E2E_RECURRENT_ARGS || exit 1
        rq dev1 serial
        stop_server
        # shellcheck disable=SC2086  # a flag list
        start_server "$RECURRENT_MODEL" --parallel "$N" --queue-size 8 --spec ngram \
            --spec-tokens 4 --ctx-size 4096 $E2E_RECURRENT_ARGS || exit 1
        cfg=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json, sys
p = json.load(sys.stdin)["features"]["parallel"]
print(p["spec"], "note" if p.get("spec_note") else "none")')
        rq dev
        read -r prop acc <<< "$(drafts)"
        stop_server
        unset DAVROS_VK_MV_ROWS DAVROS_VK_MV_Q8_ROWS
        # The same text; logprobs within 1e-3: on a GPU a row's last bits follow the kernels
        # its step's row count picks (vk_model_same_kernel_rows), as for any model.
        k=0
        for i in $(seq 1 "$N"); do
            python3 - "$TMP/rdev$i.txt" "$TMP/rdev1$i.txt" <<'PY' && k=$((k + 1))
import ast, sys
def parse(path):
    code, rest = open(path).read().split(" ", 1)
    text, lp = rest.rsplit(" [", 1)
    return code, ast.literal_eval(text), ast.literal_eval("[" + lp)
a, b = parse(sys.argv[1]), parse(sys.argv[2])
sys.exit(0 if a[0] == b[0] == "200" and a[1] == b[1] and len(a[2]) == len(b[2]) and
         all(abs(x - y) < 1e-3 for x, y in zip(a[2], b[2])) else 1)
PY
        done
        # The device undoes the rejected drafts (seq_arm, seq_settle): drafts run, some kept and
        # some rejected, and each reply is the one-at-a-time --spec off text. A device without
        # the undo (no seq_arm in its module) turns spec off with the reason in /v1/config's
        # spec_note: then no drafts, and the same text.
        if [ "$cfg" = "ngram none" ] && [ "$k" = "$N" ] && [ "$acc" -gt 0 ] &&
           [ "$prop" -gt "$acc" ]; then
            pass "recurrent model, $E2E_RECURRENT_ARGS, --spec ngram: $N requests at once, each\
 one's --spec off text alone (logprobs within 1e-3; $prop drafts, $acc kept)"
        elif [ "$cfg" = "off note" ] && [ "$k" = "$N" ] && [ "$prop" = 0 ]; then
            pass "recurrent model, $E2E_RECURRENT_ARGS, --spec ngram: spec off with its reason\
 (the device cannot undo drafts), $N requests at once, each one's --spec off text alone"
        else
            fail "recurrent model, $E2E_RECURRENT_ARGS: /v1/config '$cfg', $k of $N replies equal\
 the device's one-at-a-time --spec off text, drafts $prop kept $acc (want 'ngram none' with some\
 drafts kept and some not, or 'off note' with none)"
            for i in $(seq 1 "$N"); do
                cmp -s "$TMP/rdev$i.txt" "$TMP/rdev1$i.txt" && continue
                { head -c 160 "$TMP/rdev1$i.txt"; echo; head -c 160 "$TMP/rdev$i.txt"; echo; } >&2
            done
        fi
    fi
    for leg in ngram draft; do
        if [ $leg = ngram ]; then
            start_server "$RECURRENT_MODEL" --parallel "$N" --queue-size 8 --spec ngram \
                --spec-tokens 4 || exit 1
        else
            start_server "$RECURRENT_MODEL" --parallel "$N" --queue-size 8 \
                --draft-model "$RECURRENT_DRAFT" --spec-tokens 4 || exit 1
        fi
        spec=$(curl -s "http://127.0.0.1:$PORT/v1/config" | python3 -c 'import json, sys
print(json.load(sys.stdin)["features"]["parallel"]["spec"])')
        rq $leg
        read -r prop acc <<< "$(drafts)"
        stop_server
        k=$(same_as_off $leg)
        # The model as its own draft proposes only what it then picks.
        want_rej=1; [ $leg = draft ] && [ "$RECURRENT_DRAFT" = "$RECURRENT_MODEL" ] && want_rej=0
        # /v1/config names a Qwen4 MTP sidecar's draft "mtp". The block reads
        # the model's own last streams, so on these repeated lists it keeps
        # most of its drafts (42 of 47 on Qwen4-35B-A3B; 4 of 30 when the
        # streams it reads are not the model's): at least half.
        mtp_ok=1
        if [ $leg = draft ] && [ "$spec" = mtp ]; then
            spec=draft
            [ $((2 * acc)) -gt "$prop" ] || mtp_ok=0
        fi
        if [ "$spec" = $leg ] && [ "$k" = "$N" ] && [ "$acc" -gt 0 ] && [ $mtp_ok = 1 ] &&
           { [ $want_rej = 0 ] || [ "$prop" -gt "$acc" ]; }; then
            pass "recurrent model, --spec $leg: $N requests, --spec off's text and logprobs\
 ($prop drafts, $acc kept)"
        else
            fail "recurrent model, --spec $leg: /v1/config spec '$spec', $k of $N replies\
 equal --spec off's, drafts $prop kept $acc (want some kept and some rejected)"
            for i in $(seq 1 "$N"); do
                cmp -s "$TMP/r$leg$i.txt" "$TMP/roff$i.txt" && continue
                { head -c 160 "$TMP/roff$i.txt"; echo; head -c 160 "$TMP/r$leg$i.txt"; echo; } >&2
            done
        fi
    done
fi

echo
echo "=== $n_pass passed, $n_fail failed ==="
[ $n_fail -eq 0 ]
