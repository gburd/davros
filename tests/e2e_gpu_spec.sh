#!/usr/bin/env bash
# tests/e2e_gpu_spec.sh — speculative decoding on a GPU gives the text of
# decoding without it (ROADMAP 3.7/3.18, 2026-11-21). One request at a time
# against a server with the whole model on one Vulkan device
# (--placement single, so no request is served on the CPU), --spec off and
# then --spec ngram: the non-streamed and the streamed replies of each case
# must be byte for byte the same, and drafts must have been kept. The cases
# are where a draft row once changed its decode row's kernel (the reviewer's
# probe, 2026-11-21): greedy with repetition, presence and frequency
# penalties, and a CJK and emoji prompt (multibyte characters across token
# boundaries, the streamed text held back to whole characters).
# --draft-model (the model as its own draft) gives the same text too.
# reasoning_content (a thinking model's <think> block, e.g. Qwen3) must be
# the same too, not only content. One CJK case turns thinking off
# (chat_template_kwargs), so a thinking model, whose other replies spend
# their tokens on reasoning, still compares content; the run fails when no
# reply had content.
# Skips (exit 0) without a Vulkan module or device. E2E_DEVICE=cuda (or
# hip) runs the same cases on davros-cuda.so (davros-hip.so) with 8 draft
# tokens a step (the server's most): its kernels switch at 8 rows
# (cuBLAS), which 1 + 5 rows never reach.
# Usage: tests/e2e_gpu_spec.sh <model.gguf> [device index, default: the
# first discrete GPU]
# E2E_HIDDEN_DRAFT: a draft that reads the part's hidden rows (a DFlash draft
# made for the model, or its MTP sidecar), run as one more leg.
set -u
MODEL="${1:?usage: e2e_gpu_spec.sh <model.gguf> [device]}"
DEV="${2:-}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8099}"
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

KIND="${E2E_DEVICE:-vulkan}"
[ -x "$BIN" ] || { echo "FAIL: $BIN not found (run 'make release VULKAN=1' first)" >&2; exit 1; }
"$BIN" --list-devices > "$TMP/devices.txt" 2>&1
want=$(case $KIND in cuda) echo CUDA;; hip) echo HIP;; *) echo Vulkan;; esac)
if ! grep -q "^[0-9]* $want device" "$TMP/devices.txt"; then
    echo "  (skipped: $(grep -m1 "^No $want" "$TMP/devices.txt" || echo "no $want device"))"
    exit 0
fi
DEVICE="$KIND${DEV:+:$DEV}"

start_server() {   # extra args...
    timeout 900 "$BIN" --model "$MODEL" --port "$PORT" --server --web-ui off --metrics --no-update-check \
        --device "$DEVICE" --gpu-layers all --placement single --parallel 4 "$@" > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null "http://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || break
        sleep 0.5
    done
    fail "server ($*) never became ready:"; tail -5 "$TMP/server.log"
    stop_server   # a slow start would hold the port for the next server
    return 1
}

# Each case: non-streamed content, then the streamed deltas joined, one
# request at a time. Written as raw bytes (hex) so a bad byte cannot hide.
# RUN_BODY: JSON fields every request adds (e.g. {"speculative": true}).
run_cases() {   # out-file
    python3 - "$PORT" "${RUN_BODY:-{\}}" > "$1" <<'EOF'
import http.client, json, sys
port = int(sys.argv[1])
every = json.loads(sys.argv[2])
LIST = "Repeat this list five times exactly: alpha, beta, gamma, delta, alpha, beta, gamma, delta."
CJK = "请把下面这句话重复五遍：我喜欢吃苹果和香蕉。🍎🍌 我喜欢吃苹果和香蕉。🍎🍌"
PEN = {"temperature": 0, "repetition_penalty": 1.3, "presence_penalty": 0.8, "frequency_penalty": 0.5}
NOTHINK = {"temperature": 0, "chat_template_kwargs": {"enable_thinking": False}}
cases = [("list-penalties", LIST, PEN), ("cjk-greedy", CJK, {"temperature": 0}), ("cjk-penalties", CJK, PEN),
         ("cjk-seeded", CJK, {"temperature": 0.9, "top_p": 0.9, "seed": 7}), ("cjk-nothink", CJK, NOTHINK)]
for name, prompt, extra in cases:
    for stream in (False, True):
        body = dict({"messages": [{"role": "user", "content": prompt}], "max_tokens": 120,
                     "stream": stream}, **extra, **every)
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
        c.request("POST", "/v1/chat/completions", json.dumps(body), {"Content-Type": "application/json"})
        raw = c.getresponse().read()
        if not stream:
            msg = json.loads(raw)["choices"][0]["message"]
            text = msg.get("content") or ""
            think = msg.get("reasoning_content") or ""
        else:
            text = think = ""
            for line in raw.split(b"\n"):
                if line.startswith(b"data: {"):
                    for ch in json.loads(line[6:]).get("choices", []):
                        text += ch.get("delta", {}).get("content") or ""
                        think += ch.get("delta", {}).get("reasoning_content") or ""
        # "-" for an empty field, so awk always sees four.
        print(name, "stream" if stream else "plain", text.encode("utf-8").hex() or "-",
              think.encode("utf-8").hex() or "-")
EOF
}

start_server --spec off || exit 1
mode=$(curl -s "http://127.0.0.1:$PORT/v1/config" |
       python3 -c 'import json,sys; f=json.load(sys.stdin)["features"]; print(f["device"]["kind"], f["placement"]["mode"])')
run_cases "$TMP/off.txt"
stop_server
if [ "$mode" != "$KIND single" ]; then
    fail "the reference server runs '$mode', want '$KIND single'"
fi
start_server --spec ngram --spec-tokens "$([ "$KIND" = vulkan ] && echo 5 || echo 8)" || exit 1
run_cases "$TMP/ngram.txt"
kept=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_spec_accepted_total /{print $2}')
stop_server

for f in off ngram; do
    n=$(wc -l < "$TMP/$f.txt")
    [ "$n" -eq 10 ] || fail "--spec $f: $n of 10 replies read (a reply that is not UTF-8 JSON?)"
done
show() {   # label off-hex ngram-hex
    python3 -c 'import sys
h = lambda x: bytes.fromhex("" if x == "-" else x).decode("utf-8", "replace")[:200]
print("    " + sys.argv[1] + " off:  ", h(sys.argv[2])); print("    " + sys.argv[1] + " ngram:", h(sys.argv[3]))' "$@"
}
n_think=0; n_content=0
while read -r name kind off off_think; do
    line=$(awk -v n="$name" -v k="$kind" '$1 == n && $2 == k {print $3, $4}' "$TMP/ngram.txt")
    got=${line% *}; got_think=${line#* }
    [ "$off_think" != "-" ] && n_think=$((n_think + 1))
    [ "$off" != "-" ] && n_content=$((n_content + 1))
    if [ -n "$off" ] && [ "$got" = "$off" ] && [ "$got_think" = "$off_think" ]; then
        pass "$name ($kind): --spec ngram gives the --spec off content and reasoning"
    else
        fail "$name ($kind): --spec ngram text differs from --spec off"
        [ "$got" = "$off" ] || show content "$off" "${got:--}"
        [ "$got_think" = "$off_think" ] || show reasoning "$off_think" "${got_think:--}"
    fi
done < "$TMP/off.txt"
echo "  (reasoning_content compared in $n_think of 10 replies)"
if [ "$n_content" -gt 0 ]; then
    pass "content compared in $n_content of 10 replies"
else
    fail "no reply had content: only reasoning was compared"
fi
if [ "${kept:-0}" -gt 0 ] 2>/dev/null; then pass "drafts kept: $kept"; else fail "no drafts kept ('${kept:-}')"; fi

# A draft model beside the GPU part (ROADMAP 3.7, the model as its own
# draft): it drafts on the SIMD pool, which a GPU-only start leaves to the
# core's plan thread, and gives the --spec off text.
start_server --draft-model "$MODEL" --spec-tokens 4 || exit 1
dm=$(curl -s "http://127.0.0.1:$PORT/v1/config" |
     python3 -c 'import json,sys; p=json.load(sys.stdin)["features"]["parallel"]; print(p["spec"])')
run_cases "$TMP/draft.txt"
dkept=$(curl -s "http://127.0.0.1:$PORT/metrics" | awk '/^davros_spec_accepted_total /{print $2}')
stop_server
if [ "$dm" = draft ] && [ "${dkept:-0}" -gt 0 ] 2>/dev/null &&
   cmp -s "$TMP/off.txt" "$TMP/draft.txt"; then
    pass "--draft-model beside the GPU: the --spec off text, $dkept draft tokens kept"
else
    fail "--draft-model beside the GPU: /v1/config spec '$dm', kept '${dkept:-}',\
 text $(cmp -s "$TMP/off.txt" "$TMP/draft.txt" && echo same || echo differs)"
fi

# A draft that reads the GPU part's hidden rows (rows 3-113, 5-265:
# DvBackendOps set_taps and end_taps), E2E_HIDDEN_DRAFT: a DFlash draft made
# for MODEL, or MODEL's MTP sidecar (Qwen4's mtp-*.gguf). It drafts only for a
# request that asks: by default /v1/config says spec off with the note and
# nothing drafts; with "speculative": true the text is --spec off's and drafts
# are kept. E2E_DEVICE_DRAFT=1 (a DFlash draft on a module with a device draft,
# row 3-134): the note and the load line say the draft runs on the device.
if [ -n "${E2E_HIDDEN_DRAFT:-}" ]; then
    hn=$(basename "$E2E_HIDDEN_DRAFT")
    start_server --draft-model "$E2E_HIDDEN_DRAFT" --spec-tokens 8 || exit 1
    hk=$(curl -s "http://127.0.0.1:$PORT/v1/config" |
         python3 -c 'import json,sys
p = json.load(sys.stdin)["features"]["parallel"]
note = p.get("spec_note") or ""
print(p["spec"], "on-request" if "on request" in note else note or None)')
    hnote=$(curl -s "http://127.0.0.1:$PORT/v1/config" |
            python3 -c 'import json,sys
print(json.load(sys.stdin)["features"]["parallel"].get("spec_note"))')
    hdev=$(echo "$hnote" | grep -c "draft runs on the device")
    grep -q "the DFlash draft goes on the device" "$TMP/server.log" || hdev=0
    cp "$TMP/server.log" "$TMP/server-hidden-default.log"
    run_cases "$TMP/hidden-default.txt"
    hprop=$(curl -s "http://127.0.0.1:$PORT/metrics" |
            awk '/^davros_spec_proposed_total /{print $2}')
    stop_server
    # A fresh server: a prompt another request cached without drafting gives
    # the draft no context (it drafts nothing), and a cache hit runs the
    # prompt's last row alone, with other bits on Vulkan than --spec off's run.
    start_server --draft-model "$E2E_HIDDEN_DRAFT" --spec-tokens 8 || exit 1
    RUN_BODY='{"speculative": true}' run_cases "$TMP/hidden.txt"
    hkept=$(curl -s "http://127.0.0.1:$PORT/metrics" |
            awk '/^davros_spec_accepted_total /{print $2}')
    stop_server
    if [ "${E2E_DEVICE_DRAFT:-0}" = 1 ]; then
        if [ "$hdev" = 1 ]; then pass "$hn runs on the device (load line, /v1/config note)"
        else
            fail "$hn: no load line or /v1/config note says the draft runs on the device:"
            grep -a '\[GPU\]' "$TMP/server-hidden-default.log" | head -4
            echo "  /v1/config spec_note: $hnote"
        fi
    fi
    if [ "$hk" = "off on-request" ] && [ "${hprop:-1}" = 0 ] &&
       cmp -s "$TMP/off.txt" "$TMP/hidden-default.txt"; then
        pass "$hn beside the GPU, default requests: spec off with the on-request note, no drafts,\
 the --spec off text"
    else
        fail "$hn beside the GPU, default requests: /v1/config '$hk', drafts '${hprop:-}', text\
 $(cmp -s "$TMP/off.txt" "$TMP/hidden-default.txt" && echo same || echo differs)"
    fi
    if [ "${hkept:-0}" -gt 0 ] 2>/dev/null && cmp -s "$TMP/off.txt" "$TMP/hidden.txt"; then
        pass "$hn beside the GPU, \"speculative\": true: the --spec off text, $hkept kept"
    else
        fail "$hn beside the GPU, \"speculative\": true: kept '${hkept:-}', text\
 $(cmp -s "$TMP/off.txt" "$TMP/hidden.txt" && echo same || echo differs)"
    fi
fi

echo ""
echo "=== $n_pass passed, $n_fail failed ==="
[ "$n_fail" -eq 0 ]
