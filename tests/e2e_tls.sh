#!/usr/bin/env bash
# tests/e2e_tls.sh — HTTPS with --tls-cert/--tls-key (ROADMAP 3.19,
# 2026-11-21): libxtc's xtc_tls on the same listener and request procs.
#   - a self-signed certificate made here: curl --cacert gets /health and a
#     chat answer ("Paris") over HTTPS;
#   - a streamed chat over TLS: SSE chunks and [DONE];
#   - curl without the CA refuses the certificate;
#   - a plain-HTTP client on the TLS port gets no answer and is closed
#     within --client-timeout; /health still answers over TLS meanwhile;
#   - a client that connects and sends nothing is closed after
#     --client-timeout (the handshake has the read deadline);
#   - a certificate that does not match its key, and a missing file, stop
#     the server at start with an error naming the files.
# Skips (exit 0) when the binary has no TLS (`make TLS=0`, or no OpenSSL).
# Usage: tests/e2e_tls.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_tls.sh <model.gguf>}"
BIN="./davros"
PORT="${E2E_PORT:-8099}"
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
SERVER_PID=
cleanup() { [ -n "$SERVER_PID" ] && kill -9 "$SERVER_PID" 2>/dev/null; rm -rf "$TMP"; }
trap cleanup EXIT

command -v openssl > /dev/null || { echo "SKIP: no openssl command"; exit 0; }
mkcert() {   # mkcert <name>: a self-signed certificate for 127.0.0.1
    openssl req -x509 -newkey ec -pkeyopt ec_paramgen_curve:P-256 -nodes -days 2 \
        -subj "/CN=127.0.0.1" -addext "subjectAltName=IP:127.0.0.1" \
        -keyout "$TMP/$1.key" -out "$TMP/$1.crt" > /dev/null 2>&1
}
mkcert a && mkcert b || { echo "SKIP: openssl could not make a certificate"; exit 0; }

start_server() {
    $BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check "$@" \
        > "$TMP/server.log" 2>&1 &
    SERVER_PID=$!
    for _ in $(seq 1 240); do
        curl -s -o /dev/null --cacert "$TMP/a.crt" "https://127.0.0.1:$PORT/health" 2>/dev/null && return 0
        kill -0 "$SERVER_PID" 2>/dev/null || return 1
        sleep 0.5
    done
    return 1
}

# 0. A build without TLS refuses --tls-cert: skip.
if ! start_server --tls-cert "$TMP/a.crt" --tls-key "$TMP/a.key" --client-timeout 2; then
    if grep -q "this build has no TLS" "$TMP/server.log"; then echo "SKIP: built without TLS"; exit 0; fi
    fail "the TLS server did not start"; tail -5 "$TMP/server.log"
    echo "RESULT: $n_pass passed, $n_fail failed"; exit 1
fi
grep -q "https://127.0.0.1:$PORT" "$TMP/server.log" && pass "the banner says https" \
    || fail "banner: $(grep -m1 listening "$TMP/server.log")"
H="https://127.0.0.1:$PORT"
CA=(--cacert "$TMP/a.crt")

# 1. A chat over HTTPS, verified against the test's CA.
body='{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":16,"temperature":0}'
code=$(curl -s "${CA[@]}" -o "$TMP/chat.json" -w '%{http_code}' -X POST "$H/v1/chat/completions" \
    -H "Content-Type: application/json" -d "$body")
[ "$code" = 200 ] && grep -q Paris "$TMP/chat.json" && pass "chat over HTTPS: 200, Paris" \
    || fail "chat over HTTPS: $code $(head -c 200 "$TMP/chat.json")"

# 2. A streamed chat over TLS.
sbody='{"messages":[{"role":"user","content":"Count to five."}],"max_tokens":24,"temperature":0,"stream":true}'
curl -s -N "${CA[@]}" -X POST "$H/v1/chat/completions" -H "Content-Type: application/json" \
    -d "$sbody" > "$TMP/stream.txt"
chunks=$(grep -c '^data: {' "$TMP/stream.txt")
[ "$chunks" -ge 3 ] && grep -q '^data: \[DONE\]' "$TMP/stream.txt" \
    && pass "a streamed chat over TLS: $chunks chunks and [DONE]" || fail "stream: $chunks chunks"

# 3. The certificate is checked: curl without the CA refuses it.
curl -s -o /dev/null "$H/health" && fail "curl accepted an unknown CA" \
    || pass "curl without --cacert refuses the self-signed certificate"

# 4. A plain-HTTP client on the TLS port gets no HTTP answer and is closed
#    within --client-timeout (2 s); /health over TLS answers meanwhile.
python3 - "$PORT" > "$TMP/plain.out" 2>&1 <<'PY' &
import socket, sys, time
s = socket.create_connection(("127.0.0.1", int(sys.argv[1])))
s.sendall(b"GET /health HTTP/1.1\r\nHost: x\r\n\r\n")
s.settimeout(10)
t0 = time.time()
data = b""
try:
    while True:
        b = s.recv(4096)
        if not b: break
        data += b
except Exception:
    pass
print("closed" if time.time() - t0 < 8 else "hung", b"HTTP/1.1 200" in data)
PY
PLAIN=$!
python3 - "$PORT" > "$TMP/idle.out" 2>&1 <<'PY' &
import socket, sys, time
s = socket.create_connection(("127.0.0.1", int(sys.argv[1])))
s.settimeout(10)
t0 = time.time()
try:
    s.recv(1)
except Exception:
    pass
print("%.1f" % (time.time() - t0))
PY
IDLE=$!
sleep 0.3
code=$(curl -s "${CA[@]}" -o /dev/null -w '%{http_code}' "$H/health")
[ "$code" = 200 ] && pass "/health over TLS beside a plain and a silent client" || fail "/health: $code"
wait $PLAIN $IDLE
read -r res got200 < "$TMP/plain.out"
[ "$res" = closed ] && [ "$got200" = False ] && pass "a plain-HTTP client is closed, not answered" \
    || fail "plain client: $(cat "$TMP/plain.out")"
secs=$(cat "$TMP/idle.out")
python3 -c "import sys; sys.exit(0 if 1.5 <= float('$secs') < 6 else 1)" 2>/dev/null \
    && pass "a silent client is closed after --client-timeout (${secs}s)" || fail "silent client: ${secs}s"
code=$(curl -s "${CA[@]}" -o /dev/null -w '%{http_code}' "$H/health")
[ "$code" = 200 ] && pass "the server still answers after both" || fail "/health after: $code"
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; rc=$?; SERVER_PID=
[ "$rc" = 0 ] && pass "SIGTERM: exits 0" || fail "SIGTERM: exit $rc"

# 5. A certificate that does not match its key, and a missing key, stop the
#    start with an error that names the files.
$BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
    --tls-cert "$TMP/a.crt" --tls-key "$TMP/b.key" > "$TMP/bad.log" 2>&1 &
BAD=$!
for _ in $(seq 1 120); do kill -0 "$BAD" 2>/dev/null || break; sleep 0.5; done
if kill -0 "$BAD" 2>/dev/null; then kill -9 "$BAD"; fail "a mismatched key: the server started"
else
    wait "$BAD"; rc=$?
    [ "$rc" != 0 ] && grep -q "b.key" "$TMP/bad.log" && pass "a mismatched key stops the start (exit $rc)" \
        || fail "mismatched key: exit $rc, $(grep -m1 -i tls "$TMP/bad.log")"
fi
$BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
    --tls-cert "$TMP/a.crt" > "$TMP/half.log" 2>&1
rc=$?
[ "$rc" != 0 ] && grep -q -- "--tls-key" "$TMP/half.log" && pass "--tls-cert without --tls-key is refused" \
    || fail "--tls-cert alone: exit $rc"

echo "RESULT: $n_pass passed, $n_fail failed"
[ "$n_fail" -eq 0 ]
