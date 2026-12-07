#!/usr/bin/env bash
# tests/e2e_tls.sh — HTTPS with --tls-cert/--tls-key (ROADMAP 3.19,
# 2026-11-21): libxtc's xtc_tls on the same listener and request procs.
#   - a self-signed certificate made here: curl --cacert gets /health and a
#     chat answer ("Paris") over HTTPS; where the kernel has TLS, it sends
#     the connection's records (kTLS; /proc/net/tls_stat counts it);
#   - a streamed chat over TLS: SSE chunks and [DONE];
#   - a client that sends part of a TLS record mid-stream (the rest 3 s
#     later) still gets the whole stream;
#   - keep-alive: several requests on one TLS connection;
#   - curl without the CA refuses the certificate;
#   - a plain-HTTP client on the TLS port gets no answer and is closed
#     within --client-timeout; /health still answers over TLS meanwhile;
#   - a client that connects and sends nothing is closed after
#     --client-timeout (the handshake has the read deadline);
#   - a shutdown while a client is mid-handshake leaks no session;
#   - --tls-session-tickets: a reconnecting client resumes its session
#     (TLS 1.3 and 1.2); without it, it does not;
#   - a certificate that does not match its key, and a missing file, stop
#     the server at start with an error naming the files.
# Skips (exit 0) when the binary has no TLS (`make TLS=0`, or no OpenSSL).
# Usage: tests/e2e_tls.sh <model.gguf>
set -u
MODEL="${1:?usage: e2e_tls.sh <model.gguf>}"
BIN="./davros"
# shellcheck source=tests/e2e_warm.sh
. "$(dirname "$0")/e2e_warm.sh"   # a first run's calibration, before the timed waits
PORT="${E2E_PORT:-8099}"
TMP=$(mktemp -d)
n_pass=0; n_fail=0
pass() { echo "  [PASS] $1"; n_pass=$((n_pass + 1)); }
fail() { echo "  [FAIL] $1"; n_fail=$((n_fail + 1)); }
skip() { echo "  [SKIP] $1"; }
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
    # A slow start would hold the port for the next server.
    kill -TERM "$SERVER_PID" 2>/dev/null; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
    return 1
}

# 0. A build without TLS refuses --tls-cert: skip.
if ! start_server --tls-cert "$TMP/a.crt" --tls-key "$TMP/a.key" --client-timeout 2; then
    if grep -q "this build has no TLS" "$TMP/server.log"; then
        $BIN --version | grep -q "^TLS (--tls-cert): none" || { echo "  [FAIL] --version: no TLS line"; exit 1; }
        echo "SKIP: built without TLS (--version says so)"; exit 0
    fi
    fail "the TLS server did not start"; tail -5 "$TMP/server.log"
    echo "RESULT: $n_pass passed, $n_fail failed"; exit 1
fi
grep -q "https://127.0.0.1:$PORT" "$TMP/server.log" && pass "the banner says https" \
    || fail "banner: $(grep -m1 listening "$TMP/server.log")"
H="https://127.0.0.1:$PORT"
CA=(--cacert "$TMP/a.crt")
$BIN --version | grep -q "^TLS (--tls-cert): openssl" && pass "--version says the build has TLS" \
    || fail "--version: $($BIN --version | grep TLS)"
curl -s "${CA[@]}" "$H/v1/config" | python3 -c '
import json, sys; f = json.load(sys.stdin)["features"]; sys.exit(0 if f["tls"] and f["tls_available"] else 1)' \
    && pass "/v1/config: tls and tls_available" || fail "/v1/config tls fields"

# 1. A chat over HTTPS, verified against the test's CA. Where the kernel
#    has TLS (Linux with tls.ko: /proc/net/tls_stat), the server hands each
#    connection's sending side to it (kTLS), so TlsTxSw counts it. The
#    receiving side too where OpenSSL can (TLS 1.3 needs OpenSSL 3.2), so
#    TlsRxSw is only reported.
ktls() { awk -v k="$1" '$1 == k { print $2 }' /proc/net/tls_stat 2>/dev/null; }
tx0=$(ktls TlsTxSw) rx0=$(ktls TlsRxSw)
body='{"messages":[{"role":"user","content":"What is the capital of France?"}],"max_tokens":16,"temperature":0}'
code=$(curl -s "${CA[@]}" -o "$TMP/chat.json" -w '%{http_code}' -X POST "$H/v1/chat/completions" \
    -H "Content-Type: application/json" -d "$body")
[ "$code" = 200 ] && grep -q Paris "$TMP/chat.json" && pass "chat over HTTPS: 200, Paris" \
    || fail "chat over HTTPS: $code $(head -c 200 "$TMP/chat.json")"
if [ -z "$tx0" ]; then
    skip "kTLS: no /proc/net/tls_stat (no tls.ko, or not Linux)"
elif [ "$(ktls TlsTxSw)" -gt "$tx0" ]; then
    pass "kTLS: the kernel sends (TlsTxSw $tx0 -> $(ktls TlsTxSw), TlsRxSw $rx0 -> $(ktls TlsRxSw))"
else
    fail "kTLS: TlsTxSw $tx0 -> $(ktls TlsTxSw), TlsRxSw $rx0 -> $(ktls TlsRxSw)"
fi

# 2. A streamed chat over TLS.
sbody='{"messages":[{"role":"user","content":"Count to five."}],"max_tokens":24,"temperature":0,"stream":true}'
curl -s -N "${CA[@]}" -X POST "$H/v1/chat/completions" -H "Content-Type: application/json" \
    -d "$sbody" > "$TMP/stream.txt"
chunks=$(grep -c '^data: {' "$TMP/stream.txt")
[ "$chunks" -ge 3 ] && grep -q '^data: \[DONE\]' "$TMP/stream.txt" \
    && pass "a streamed chat over TLS: $chunks chunks and [DONE]" || fail "stream: $chunks chunks"

# 2b. A client that sends one TLS record split over 3 s mid-stream (the
#     socket is readable, but no whole record is there) keeps its stream:
#     the hang-up check must not read that as the client leaving.
python3 - "$PORT" > "$TMP/split.out" 2>&1 <<'PY'
import json, socket, ssl, sys, time
port = int(sys.argv[1])
ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_CLIENT); ctx.check_hostname = False; ctx.verify_mode = ssl.CERT_NONE
inc, out = ssl.MemoryBIO(), ssl.MemoryBIO()
obj = ctx.wrap_bio(inc, out, server_hostname="127.0.0.1")
s = socket.create_connection(("127.0.0.1", port))
def pump():
    d = out.read()
    if d: s.sendall(d)
while True:
    try: obj.do_handshake(); break
    except ssl.SSLWantReadError:
        pump(); inc.write(s.recv(65536))
pump()
body = json.dumps({"messages": [{"role": "user", "content": "Count from 1 to 200."}], "max_tokens": 64,
                   "ignore_eos": True, "stream": True, "temperature": 0})
obj.write(("POST /v1/chat/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
           "Content-Length: %d\r\n\r\n%s" % (len(body), body)).encode())
pump()
s.settimeout(0.2); got = b""; t0 = time.time(); pending = b""; sent = False; ts = 0
while time.time() - t0 < 120 and b"[DONE]" not in got:
    if not sent and got.count(b"data:") >= 3:
        obj.write(b"\n"); rec = out.read(); s.sendall(rec[:3]); pending = rec[3:]; sent = True; ts = time.time()
    if pending and time.time() - ts > 3: s.sendall(pending); pending = b""
    try: d = s.recv(65536)
    except socket.timeout: continue
    if not d: break
    inc.write(d)
    try:
        while True:
            c = obj.read(65536)
            if not c: break
            got += c
    except (ssl.SSLWantReadError, ssl.SSLZeroReturnError): pass
print(sent, got.count(b"data: {"), b"[DONE]" in got)
PY
read -r sent n done < "$TMP/split.out"
[ "$sent" = True ] && [ "$done" = True ] && [ "$n" -ge 60 ] \
    && pass "a TLS record split over 3 s mid-stream: $n chunks and [DONE]" \
    || fail "split record: $(tail -2 "$TMP/split.out")"

# 2b. Keep-alive over TLS: 10 requests on one TLS connection, one handshake.
python3 - "$PORT" "$TMP/a.crt" > "$TMP/ka.out" 2>&1 <<'PY'
import http.client, ssl, sys
ctx = ssl.create_default_context(cafile=sys.argv[2])
c = http.client.HTTPSConnection("127.0.0.1", int(sys.argv[1]), context=ctx, timeout=30)
socks = set()
for i in range(10):
    c.request("GET", "/health")
    r = c.getresponse(); r.read()
    if r.status != 200: print("bad", r.status); sys.exit(1)
    socks.add(id(c.sock))
print(len(socks))
PY
[ "$(cat "$TMP/ka.out")" = 1 ] && pass "10 requests on one kept-alive TLS connection" \
    || fail "TLS keep-alive: $(tail -2 "$TMP/ka.out")"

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

# 4b. A shutdown while a client is mid-handshake kills its request proc in
#     the handshake: the session is freed (a debug build's LeakSanitizer
#     reports nothing) and the server exits 0.
start_server --tls-cert "$TMP/a.crt" --tls-key "$TMP/a.key" --client-timeout 60 \
    || fail "the TLS server did not start again"
python3 - "$PORT" <<'PY' &
import socket, sys, time
s = socket.create_connection(("127.0.0.1", int(sys.argv[1])))
s.sendall(b"\x16\x03\x01")   # the start of a ClientHello, then nothing
time.sleep(20)
PY
HALF=$!
sleep 1
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; rc=$?; SERVER_PID=
kill "$HALF" 2>/dev/null; wait "$HALF" 2>/dev/null
[ "$rc" = 0 ] && ! grep -q "LeakSanitizer" "$TMP/server.log" \
    && pass "SIGTERM mid-handshake: exits 0, no leaked session" \
    || { fail "SIGTERM mid-handshake: exit $rc"; grep -A12 "LeakSanitizer" "$TMP/server.log" | head -20; }

# 4c. --tls-session-tickets: a client that reconnects with the session of
#     its last connection resumes it (TLS 1.3 by ticket, 1.2 by the session
#     cache); without the flag (the servers above) it never does.
# reconnect <tls flag>: two s_client connections, the second offering the
# first's session; prints "Reused" or "New" for the second ("New" too when
# the first got no session to offer: a TLS 1.2 server with no cache).
reconnect() {
    rm -f "$TMP/sess"
    echo | timeout 10 openssl s_client -connect "127.0.0.1:$PORT" "$1" -CAfile "$TMP/a.crt" \
        -sess_out "$TMP/sess" -ign_eof > /dev/null 2>&1
    [ -s "$TMP/sess" ] || { echo New; return; }
    echo | timeout 10 openssl s_client -connect "127.0.0.1:$PORT" "$1" -CAfile "$TMP/a.crt" \
        -sess_in "$TMP/sess" 2>/dev/null | grep -m1 -oE '^(Reused|New)'
}
start_server --tls-cert "$TMP/a.crt" --tls-key "$TMP/a.key" \
    || fail "the TLS server did not start (off)"
r13=$(reconnect -tls1_3); r12=$(reconnect -tls1_2)
[ "$r13" = New ] && [ "$r12" = New ] \
    && pass "no --tls-session-tickets: a reconnect is a full handshake" \
    || fail "resumption off: TLS 1.3 '$r13', 1.2 '$r12'"
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
start_server --tls-cert "$TMP/a.crt" --tls-key "$TMP/a.key" --tls-session-tickets 300 \
    || fail "the TLS server did not start (tickets)"
r13=$(reconnect -tls1_3); r12=$(reconnect -tls1_2)
[ "$r13" = Reused ] && [ "$r12" = Reused ] \
    && pass "--tls-session-tickets 300: a reconnect resumes (TLS 1.3 and 1.2)" \
    || fail "resumption on: TLS 1.3 '$r13', 1.2 '$r12'"
curl -s "${CA[@]}" "$H/v1/config" | grep -q '"tls_session_tickets_s":300' \
    && pass "/v1/config: tls_session_tickets_s 300" || fail "/v1/config tls_session_tickets_s"
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=
$BIN --model "$MODEL" --port "$PORT" --server --web-ui off --no-update-check \
    --tls-session-tickets 300 > "$TMP/nocert.log" 2>&1
rc=$?
[ "$rc" != 0 ] && grep -q -- "--tls-session-tickets needs --tls-cert" "$TMP/nocert.log" \
    && pass "--tls-session-tickets without --tls-cert is refused" || fail "tickets alone: exit $rc"

# 4d. The ticket key rotates every period (DAVROS_TEST_TLS_ROTATE_MS: 3 s
#     here, --tls-session-tickets seconds otherwise), the one before kept
#     for decryption: a ticket from the previous period resumes, one from
#     two periods back does not. The rotations are counted in the debug
#     log, so each step runs inside a known period.
rotations() { grep -c 'ticket key rotated' "$TMP/server.log"; }
wait_rotation() {  # wait_rotation <count>: until the log shows that many rotations
    for _ in $(seq 1 100); do [ "$(rotations)" -ge "$1" ] && return 0; sleep 0.1; done
    return 1
}
resume() {  # resume <tls flag> <session file>: "Reused" or "New"
    echo | timeout 10 openssl s_client -connect "127.0.0.1:$PORT" "$1" -CAfile "$TMP/a.crt" \
        -sess_in "$2" 2>/dev/null | grep -m1 -oE '^(Reused|New)'
}
DAVROS_TEST_TLS_ROTATE_MS=3000 start_server --tls-cert "$TMP/a.crt" --tls-key "$TMP/a.key" \
    --tls-session-tickets 300 --log-level debug || fail "the TLS server did not start (rotation)"
if wait_rotation 1; then
    # A request with Connection: close ends the connection once the server
    # answers, after the TLS 1.3 ticket arrives (an idle -ign_eof client
    # waits for the server's idle close, which spans rotation periods).
    n=$(rotations)
    for v in 1_3 1_2; do
        printf 'GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n' |
            timeout 10 openssl s_client -connect "127.0.0.1:$PORT" "-tls$v" -quiet \
            -CAfile "$TMP/a.crt" -sess_out "$TMP/rot$v" -ign_eof > /dev/null 2>&1
    done
    [ "$(rotations)" = "$n" ] || fail "rotation: the key rotated while the tickets were issued"
    wait_rotation $((n + 1))
    r13=$(resume -tls1_3 "$TMP/rot1_3"); r12=$(resume -tls1_2 "$TMP/rot1_2")
    [ "$r13" = Reused ] && [ "$r12" = Reused ] \
        && pass "a ticket from the previous key period resumes (TLS 1.3 and 1.2)" \
        || fail "previous period: TLS 1.3 '$r13', 1.2 '$r12'"
    wait_rotation $((n + 2))
    r13=$(resume -tls1_3 "$TMP/rot1_3"); r12=$(resume -tls1_2 "$TMP/rot1_2")
    [ "$r13" = New ] && [ "$r12" = New ] \
        && pass "a ticket from two key periods back is a full handshake" \
        || fail "two periods back: TLS 1.3 '$r13', 1.2 '$r12'"
else
    fail "no ticket key rotation in 10 s: $(grep -m2 '\[TLS\]' "$TMP/server.log")"
fi
kill -TERM "$SERVER_PID"; wait "$SERVER_PID" 2>/dev/null; SERVER_PID=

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
