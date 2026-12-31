/*
 * tests/test_server_procs.c — request procs of the HTTP server (2026-11-12).
 *
 * Runs the HTTP server (api_server_start, the real listener, request procs
 * and engine) with no model: the engine's exclusive runner is a fake that
 * streams pieces from the device thread, and requests use /v1/completions,
 * which needs no tokenizer. Every request proc is inside ctx.req_gate
 * (xtc_gate); at shutdown the listener closes and drains it.
 *   1. A streamed request parked mid-stream finishes (the engine cancels it,
 *      the proc writes its last event and [DONE]); a queued request gets its
 *      503; a connection that never sent a request is closed; the gate count
 *      reaches 0 and nothing is killed at the deadline.
 *   2. A request whose generation ignores the cancel is still in the gate at
 *      the drain deadline: it is killed, its connection closes without
 *      [DONE], the count reaches 0, and the engine frees the job it held
 *      (LSan: no leak).
 *   3. A contained fault (SIGSEGV, fault guard on as DAVROS_FAULT_GUARD=1
 *      forces under ASan) in a request proc while the engine holds its job:
 *      the proc's xtc_scope frees the request buffers and output state but
 *      not the job, which the engine frees when the generation stops; the
 *      connection closes and the server keeps serving.
 *   4. The same fault after the job was handed back: the scope frees the job
 *      and the reply text too. LSan (at exit) and ASan (a double free) check
 *      both; the connection count returns to 0 (the at-exit hook ran).
 * The faulting proc's xtc_proc_userdata names its request (case 3), and in
 * case 1 /debug/procs names the procs (engine, listener, request) and labels
 * the streaming request proc with its request id.
 *   5. Token ids from a client (a token-id prompt, stop_token_ids) are
 *      checked against the smaller of the tokenizer's list and the
 *      embedding rows: with 50 tokens and 100 rows, id 60 gets 400 naming
 *      the field, id 10 runs. A token-id prompt longer than the context
 *      (64) gets 400 naming "prompt"; one of 64 ids runs.
 *   6. n 3 with seed INT64_MAX: the choices get seeds INT64_MAX, 0, 1 (the
 *      add wraps within 63 bits; UBSan: no signed overflow).
 *   7. A json_schema request whose session fails on a grammar limit after
 *      a few tokens (the fake sets the error as gen_session does): 400 with
 *      the limit's text and param response_format; streamed, an error event
 *      with that param, then [DONE].
 *   8. Tools refused before the engine (no model: the chat template is
 *      only looked at, never rendered): 400 naming tools, tool_choice, or
 *      messages for a history tool_calls that is not an array.
 *   9. The grammar-limit failure of case 7 on /v1/responses and /v1/messages
 *      streams: each API's own error events, no [DONE].
 *  10. /v1/responses ids are 128 random bits (review F1): two ids are 32 hex
 *      digits each and differ in most of them; previous_response_id finds
 *      the stored response, and an id one digit off gets 404.
 *  11. HTTP/1.1 keep-alive: two pipelined requests on one connection are
 *      answered in order with the connection kept open, a stream on it is
 *      chunked and leaves it open; Connection: close ends it. At
 *      --max-connections a kept-alive connection waiting for its next
 *      request is closed so a new client is served at once.
 *  12. A server stopped as soon as it has started ends, however late its
 *      app's thread comes to run the app; an app that ends before it ran
 *      is a start that failed.
 * The clients of cases 1-10 send Connection: close and read to EOF.
 */
#include "test_harness.h"
#include "api/api_server.h"
#include "api/debug_endpoints.h"
#include "api/engine_child.h"
#include "api/served_model.h"
#include "cli/model_load.h"
#include "kv_cache/kv_strategy.h"
#include "math/simd_dispatch.h"
#include "memory/mapped_file.h"
#include "runtime/xtc_rt.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer_gguf.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_inject.h>
#include <xtc_inspect.h>
#include <xtc_proc.h>
#include <xtc_reg.h>
#include <xtc_res.h>
#include <xtc_sync.h>

#include <limits.h>
#include <signal.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#if defined(_WIN32)
#include <winsock2.h>
#include <windows.h>
#else
#include <arpa/inet.h>
#include <netinet/in.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>
#endif
#if defined(__linux__)
#include <sys/wait.h>
#endif
#include "test_rss.h"

/* The test's client sockets: Winsock calls on Windows (a socket is not a
 * CRT fd there), the POSIX ones elsewhere. */
#if defined(_WIN32)
typedef WSAPOLLFD cli_pollfd;
static int cli_poll(cli_pollfd *p, int ms) { return WSAPoll(p, 1, ms); }
static long cli_read(int fd, char *buf, size_t n) { return recv((SOCKET)fd, buf, (int)n, 0); }
static long cli_write(int fd, const char *buf, size_t n) { return send((SOCKET)fd, buf, (int)n, 0); }
static void cli_close(int fd) { closesocket((SOCKET)fd); }
static long test_pid(void) { return (long)GetCurrentProcessId(); }
#else
typedef struct pollfd cli_pollfd;
static int cli_poll(cli_pollfd *p, int ms) { return poll(p, 1, ms); }
static long cli_read(int fd, char *buf, size_t n) { return (long)read(fd, buf, n); }
static long cli_write(int fd, const char *buf, size_t n) { return (long)write(fd, buf, n); }
static void cli_close(int fd) { close(fd); }
static long test_pid(void) { return (long)getpid(); }
#endif

/* A contained fault: the Windows guard is a vectored exception handler,
 * which sees hardware exceptions, not CRT signals (test_engine_restart). */
static void fault_now(void) {
#if defined(_WIN32)
    RaiseException(EXCEPTION_ACCESS_VIOLATION, 0, 0, NULL);
#else
    raise(SIGSEGV);
#endif
}

static ApiContext CTX;
static int g_port;
/* The model the next server_up hands the server (NULL: none). */
static const Config *g_cfg;
static Tokenizer *g_tok;

static void sleep_ms(int ms) {
    (void)xtc_thrd_sleep_ns((int64_t)ms * 1000000LL);
}

/* Device thread. "stubborn" in the prompt: ignore the cancel for 2.5 s by
 * the clock, counted from when the job first sees it (a count of 5 ms
 * sleeps is no measure: on Windows each takes a 15.6 ms timer tick or
 * more, so 500 of them ran 7.8 to 15 s and the stop's 10 s bound failed);
 * "short": three pieces. Pieces are framed as the server's sessions frame
 * them (gen_params.h piece_tag): "T", the tag, the text. */
/* Seeds of the jobs whose prompt holds "seeds", in the order they ran. */
static long long g_seeds[8];
static atomic_int g_n_seeds;

/* What the jobs whose prompt holds "state" carried, in the order they ran:
 * the session id ("" for none) and whether a grammar constrained them. */
static char g_state_session[4][32];
static int g_state_grammar[4];
static const char *g_state_template[4];
static atomic_int g_n_state;

static void fake_exclusive(EngineJob *job, void *ud) {
    (void)ud;
    /* "templatefail": the template failed to render, as gen_session reports
     * it (no prompt tokens, no pieces, the template's message). */
    if (job->prompt && strstr(job->prompt, "templatefail")) {
        job->stats.finish_reason = GEN_FINISH_ERROR;
        snprintf(job->stats.template_error, sizeof(job->stats.template_error),
                 "line 3: 'undefined' has no method 'items'");
        return;
    }
    if (job->prompt && strstr(job->prompt, "state")) {
        int k = atomic_fetch_add(&g_n_state, 1);
        if (k < 4) {
            snprintf(g_state_session[k], sizeof(g_state_session[k]), "%s",
                     job->gp.session_id ? job->gp.session_id : "");
            g_state_grammar[k] = job->gp.grammar != NULL;
            g_state_template[k] = job->gp.chat_template;
        }
    }
    if (job->prompt && strstr(job->prompt, "seeds")) {
        int k = atomic_fetch_add(&g_n_seeds, 1);
        if (k < 8) g_seeds[k] = job->gp.seed;
    }
    int stubborn = job->prompt && strstr(job->prompt, "stubborn") != NULL;
    int n = (job->prompt && strstr(job->prompt, "short")) || job->gp.prompt_ids ? 3 : 4000;
    int64_t deaf_until = 0;   /* stubborn: when it stops ignoring the cancel */
    job->stats.finish_reason = GEN_FINISH_LENGTH;
    for (int i = 0; i < n; i++) {
        char piece[] = { 'T', (char)job->gp.piece_tag, ' ', 'x', '\0' };
        if (engine_job_piece(job, piece)) {
            if (!stubborn) { job->stats.finish_reason = GEN_FINISH_CANCELLED; break; }
            if (!deaf_until) deaf_until = xtc_clock_mono() + 2500LL * 1000 * 1000;
            if (xtc_clock_mono() >= deaf_until) break;
        }
        job->stats.completion_tokens++;
        sleep_ms(5);
    }
    if (job->prompt && strstr(job->prompt, "grammarlimit")) {
        job->stats.finish_reason = GEN_FINISH_ERROR;
        snprintf(job->stats.grammar_error, sizeof(job->stats.grammar_error),
                 "grammar needs too much work per token");
    }
}

/* --no-request-template for the next server_up when 1; --max-connections
 * and --timeout-keep-alive when > 0; --api-key k and --cors-origin
 * http://a when g_auth_cors. */
static int g_no_request_template;
static int g_max_conn, g_keepalive_s;
static int g_auth_cors;

/* Starts the server on CTX as it stands. */
static void server_listen(void) {
    /* xtc_net_listen refuses port 0 (no kernel-chosen port): try a few. */
    TernaryError rc = TN_ERR_SOCKET_BIND;
    for (int i = 0; i < 50 && rc != TN_OK; i++) {
        g_port = 30000 + (int)((test_pid() * 7 + i * 131) % 20000);
        rc = api_server_start(g_port, &CTX);
    }
    TEST_ASSERT(rc == TN_OK, "server starts");
}

static void server_up(int64_t drain_ns, int queue) {
    api_context_init(&CTX, g_cfg, NULL, NULL, NULL, g_tok, NULL);
    CTX.server_config.allow_request_template = !g_no_request_template;
    CTX.server_config.web_ui = WEBUI_MODE_OFF;
    CTX.server_config.queue_size = queue;
    if (g_max_conn > 0) CTX.server_config.max_connections = g_max_conn;
    if (g_keepalive_s > 0) CTX.server_config.keepalive_timeout_s = g_keepalive_s;
    if (g_auth_cors) {
        CTX.server_config.auth.api_key = strdup("k");
        CTX.server_config.cors.enabled = 1;
        (void)server_config_add_cors_origin(&CTX.server_config, "http://a");
    }
    CTX.engine.run_exclusive = fake_exclusive;
    CTX.request_drain_ns = drain_ns;
    server_listen();
}

static int dial(void) {
    int fd = (int)socket(AF_INET, SOCK_STREAM, 0);
    struct sockaddr_in a;
    memset(&a, 0, sizeof(a));
    a.sin_family = AF_INET;
    a.sin_port = htons((uint16_t)g_port);
    a.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(fd, (struct sockaddr *)&a, sizeof(a)) != 0) { cli_close(fd); return -1; }
    return fd;
}

static int post_completion_ex(const char *prompt, int stream) {
    int fd = dial();
    if (fd < 0) return -1;
    char body[256], req[512];
    int bl = snprintf(body, sizeof(body), "{\"prompt\":\"%s\",\"max_tokens\":4000,\"stream\":%s}", prompt,
                      stream ? "true" : "false");
    int rl = snprintf(req, sizeof(req),
                      "POST /v1/completions HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                      "Connection: close\r\nContent-Length: %d\r\n\r\n%s", bl, body);
    if (cli_write(fd, req, (size_t)rl) != rl) { cli_close(fd); return -1; }
    return fd;
}

static int post_completion(const char *prompt) { return post_completion_ex(prompt, 1); }

/* Reads into buf (NUL-terminated) until `want` appears, EOF, or timeout_ms.
 * Returns 1 at EOF, 0 otherwise. */
static int read_until(int fd, char *buf, size_t cap, size_t *len, const char *want, int timeout_ms) {
    int64_t end = xtc_clock_mono() + (int64_t)timeout_ms * 1000000LL;
    for (;;) {
        buf[*len] = '\0';
        if (want && strstr(buf, want)) return 0;
        int64_t left = (end - xtc_clock_mono()) / 1000000LL;
        if (left <= 0) return 0;
        cli_pollfd p;
        memset(&p, 0, sizeof(p));
        p.fd = fd;
        p.events = POLLIN;
        if (cli_poll(&p, (int)left) <= 0) return 0;
        if (*len + 1 >= cap) *len = 0;               /* keep the tail only */
        long n = cli_read(fd, buf + *len, cap - 1 - *len);
        if (n <= 0) return 1;
        *len += (size_t)n;
    }
}

static int gate_count(void) { return xtc_gate_count(CTX.req_gate); }

static void wait_gate(int n) {
    for (int i = 0; i < 400 && gate_count() != n; i++) sleep_ms(5);
}

static void drain_finishes_streams(void) {
    server_up(5LL * 1000 * 1000 * 1000, 2);
    static char a_buf[1 << 20], q_buf[1 << 16], b_buf[256];
    size_t a_len = 0, q_len = 0, b_len = 0;
    int a = post_completion("running");
    TEST_ASSERT(a >= 0, "request A sent");
    (void)read_until(a, a_buf, sizeof(a_buf), &a_len, "\"text\":\" x\"", 5000);
    TEST_ASSERT(strstr(a_buf, "\"text\":\" x\"") != NULL, "A is streaming (parked mid-stream)");
    int q = post_completion("queued");
    (void)read_until(q, q_buf, sizeof(q_buf), &q_len, ": queued 1", 5000);
    TEST_ASSERT(strstr(q_buf, ": queued 1") != NULL, "B is queued behind A");
    int idle = dial();                            /* sends nothing */
    TEST_ASSERT(idle >= 0, "an idle connection");
    wait_gate(3);
    TEST_ASSERT_EQ(gate_count(), 3, "three request procs inside the gate");
    /* The app registry names the server's long-lived procs. */
    xtc_reg_t *reg = xtc_app_registry(CTX.app);
    xtc_pid_t p = XTC_PID_NONE;
    TEST_ASSERT(xtc_reg_get(reg, "engine", &p) == XTC_OK &&
                xtc_pid_eq(p, xtc_atomic_pid_load(&CTX.engine.pid)), "\"engine\" is registered");
    xtc_proc_info_t pi = XTC_PROC_INFO_INIT;
    TEST_ASSERT(xtc_reg_get(reg, "listener", &p) == XTC_OK && xtc_proc_info(p, &pi) == XTC_OK &&
                strcmp(pi.name, "listener") == 0, "\"listener\" is registered");
    /* /debug/procs names every proc from libxtc's own record: the children
     * by their spec names, request procs by their spawn name, and the
     * streaming one carries its request id as its label once parsed. */
    char want[80];
    const char *idp = strstr(a_buf, "\"id\":\"cmpl-");
    snprintf(want, sizeof(want), "\"label\":\"%.*s\"", idp ? (int)strcspn(idp + 6, "\"") : 0,
             idp ? idp + 6 : "");
    char *procs = debug_procs_json(&CTX);
    TEST_ASSERT(procs && strstr(procs, "\"name\":\"engine\"") && strstr(procs, "\"name\":\"listener\"") &&
                strstr(procs, "\"name\":\"request\""), "/debug/procs names the engine, listener and requests");
    TEST_ASSERT(procs && idp && strstr(procs, want), "the streaming request proc is labelled with its id");
    TEST_ASSERT(procs && strstr(procs, "\"crit_depth\":0"), "/debug/procs shows the critical-section depth");
    free(procs);

    int64_t t0 = xtc_clock_mono();
    api_server_stop(&CTX);
    double secs = (double)(xtc_clock_mono() - t0) / 1e9;
    TEST_ASSERT(secs < 4.0, "shutdown took less than the drain budget");
    /* The engine gets the shutdown message first and may answer the queued
     * request (503) before the listener closes the gate; the idle
     * connection is always still inside. */
    int drained = atomic_load(&CTX.requests_drained);
    TEST_ASSERT(drained >= 1 && drained <= 3, "the drain found the procs still in the gate");
    TEST_ASSERT_EQ(atomic_load(&CTX.requests_killed), 0, "none was still running at the deadline");
    TEST_ASSERT_EQ(atomic_load(&CTX.requests_left), 0, "the gate count reached 0");

    int eof = read_until(a, a_buf, sizeof(a_buf), &a_len, NULL, 2000);
    TEST_ASSERT(strstr(a_buf, "data: [DONE]") != NULL, "A finished its stream ([DONE])");
    TEST_ASSERT(strstr(a_buf, "\"finish_reason\":\"cancelled\"") != NULL, "A reports the shutdown cancel");
    TEST_ASSERT(eof, "A's connection closed");
    eof = read_until(q, q_buf, sizeof(q_buf), &q_len, NULL, 2000);
    TEST_ASSERT(strstr(q_buf, "shutting down") != NULL, "the queued request got its 503");
    TEST_ASSERT(eof, "its connection closed");
    TEST_ASSERT(read_until(idle, b_buf, sizeof(b_buf), &b_len, NULL, 2000) && b_len == 0,
                "the idle connection was closed without a reply");
    cli_close(a);
    cli_close(q);
    cli_close(idle);
}

static void drain_deadline_kills(void) {
    server_up(1LL * 1000 * 1000 * 1000, 0);
    static char buf[1 << 16];
    size_t len = 0;
    int s = post_completion("stubborn");
    TEST_ASSERT(s >= 0, "request sent");
    (void)read_until(s, buf, sizeof(buf), &len, "\"text\":\" x\"", 5000);
    TEST_ASSERT(strstr(buf, "\"text\":\" x\"") != NULL, "the stubborn request streams");
    wait_gate(1);

    int64_t t0 = xtc_clock_mono();
    api_server_stop(&CTX);
    double secs = (double)(xtc_clock_mono() - t0) / 1e9;
    TEST_ASSERT_EQ(atomic_load(&CTX.requests_drained), 1, "one request in the gate");
    TEST_ASSERT_EQ(atomic_load(&CTX.requests_killed), 1, "it was still running at the deadline, so killed");
    TEST_ASSERT_EQ(atomic_load(&CTX.requests_left), 0, "the gate count reached 0");
    TEST_ASSERT(secs < 10.0, "the stop waited for the device, not the 30 s drain");

    int eof = read_until(s, buf, sizeof(buf), &len, NULL, 2000);
    TEST_ASSERT(eof, "its connection closed");
    TEST_ASSERT(strstr(buf, "[DONE]") == NULL, "without [DONE]");
    cli_close(s);
}

/* ── Contained faults in a request proc ─────────────────────────────── */

static atomic_int g_armed;
static atomic_int g_done_queued;   /* mailbox depth when segv_after_done_queued faulted */
static char g_seen_id[64];     /* xtc_proc_userdata of the proc that faulted */

static void segv_if_armed(const char *name, void *user) {
    (void)name; (void)user;
    if (!atomic_exchange(&g_armed, 0)) return;
    const char *id = (const char *)xtc_proc_userdata();   /* the request id on the proc */
    snprintf(g_seen_id, sizeof(g_seen_id), "%s", id ? id : "(none)");
    fault_now();                                          /* contained: this request proc unwinds */
}

/* On the third pieces message of a "short" (3-piece) job: wait until the
 * engine's DONE is in this proc's mailbox, then fault. The wait is for the
 * mailbox, for at most 3 s (less than the test's 5 s read): a fixed 100 ms
 * was not always enough for the device thread's last sleep and the engine's
 * send beside other tests (Windows, ctest -j 4). */
static atomic_int g_pieces_seen;
static void segv_after_done_queued(const char *name, void *user) {
    (void)name; (void)user;
    if (!atomic_load(&g_armed) || atomic_fetch_add(&g_pieces_seen, 1) != 2) return;
    atomic_store(&g_armed, 0);
    xtc_mailbox_stats_t st = XTC_MAILBOX_STATS_INIT;
    const int64_t give_up = xtc_clock_mono() + 3000LL * 1000 * 1000;
    while (st.depth == 0 && xtc_clock_mono() < give_up) {
        (void)xtc_proc_sleep(10LL * 1000 * 1000);   /* the device finishes; the engine sends DONE */
        (void)xtc_proc_mailbox_stats(xtc_self(), &st);
    }
    atomic_store(&g_done_queued, (int)st.depth);
    fault_now();
}

static int connections(void) { return (int)xtc_gauge_read(CTX.metrics.active_connections); }

/* Request-buffer bytes in the request procs' memory contexts (xtc_mctx,
 * metered by xtc_res_attach_mctx). */
static long long req_bytes(void) { return (long long)xtc_res_used(&CTX.req_mem, XTC_RES_MEM_BYTES); }

static void wait_connections(int n) {
    for (int i = 0; i < 400 && connections() != n; i++) sleep_ms(5);
}

/* A short request answers 200 (the server still serves). */
static int short_request_ok(void) {
    static char buf[1 << 16];
    size_t len = 0;
    int fd = post_completion_ex("short", 0);
    if (fd < 0) return 0;
    int eof = read_until(fd, buf, sizeof(buf), &len, NULL, 5000);
    cli_close(fd);
    return eof && strstr(buf, "HTTP/1.1 200") && strstr(buf, "\"text\":\" x x x\"");
}

static void fault_while_engine_holds_job(void) {
    server_up(5LL * 1000 * 1000 * 1000, 2);
    TEST_ASSERT(xtc_inject_attach("davros.request.pieces", segv_if_armed, NULL) == XTC_OK, "attach");
    static char buf[1 << 20];
    size_t len = 0;
    int s = post_completion("running");
    (void)read_until(s, buf, sizeof(buf), &len, "\"text\":\" x\"", 5000);
    TEST_ASSERT(strstr(buf, "\"text\":\" x\"") != NULL, "the request streams");
    atomic_store(&g_armed, 1);       /* the next pieces message faults the proc */
    int eof = read_until(s, buf, sizeof(buf), &len, NULL, 5000);
    TEST_ASSERT(eof && atomic_load(&g_armed) == 0, "the proc faulted and its connection closed");
    TEST_ASSERT(strstr(buf, "[DONE]") == NULL, "without [DONE]");
    char want[80];
    const char *idp = strstr(buf, "\"id\":\"cmpl-");
    snprintf(want, sizeof(want), "%.*s", idp ? (int)strcspn(idp + 6, "\"") : 0, idp ? idp + 6 : "");
    TEST_ASSERT(want[0] && strcmp(g_seen_id, want) == 0,
                "the faulting proc's xtc_proc_userdata is its request id (as in the stream)");
    cli_close(s);
    wait_connections(0);
    TEST_ASSERT_EQ(connections(), 0, "the faulted proc's at-exit hook ran");
    TEST_ASSERT(xtc_res_high(&CTX.req_mem, XTC_RES_MEM_BYTES) >= 8192,
                "the request buffer was in the proc's metered memory context");
    TEST_ASSERT_EQ(req_bytes(), 0, "a faulted proc's memory context was given back");
    /* The engine saw the DOWN, cancelled the generation and freed the job:
     * the slot is free again for the next request. */
    for (int i = 0; i < 400 && atomic_load(&CTX.engine.in_use) != 0; i++) sleep_ms(5);
    TEST_ASSERT_EQ(atomic_load(&CTX.engine.in_use), 0, "the engine let go of the job");
    TEST_ASSERT(short_request_ok(), "the server still serves");
    (void)xtc_inject_detach("davros.request.pieces");
    api_server_stop(&CTX);
}

static void fault_after_handback(void) {
    server_up(5LL * 1000 * 1000 * 1000, 2);
    TEST_ASSERT(xtc_inject_attach("davros.request.done", segv_if_armed, NULL) == XTC_OK, "attach");
    static char buf[1 << 16];
    size_t len = 0;
    atomic_store(&g_armed, 1);
    int s = post_completion_ex("short", 0);  /* not streamed: the reply text accumulates */
    int eof = read_until(s, buf, sizeof(buf), &len, NULL, 5000);
    TEST_ASSERT(eof && atomic_load(&g_armed) == 0, "the proc faulted once the job was its own");
    TEST_ASSERT(len == 0, "nothing was sent");
    cli_close(s);
    wait_connections(0);
    TEST_ASSERT_EQ(connections(), 0, "the faulted proc's at-exit hook ran");
    TEST_ASSERT(short_request_ok(), "the server still serves");
    wait_connections(0);
    TEST_ASSERT_EQ(req_bytes(), 0, "request buffers given back after normal and faulted requests");
    (void)xtc_inject_detach("davros.request.done");
    api_server_stop(&CTX);
}

/* The proc faults with the engine's DONE unread in its mailbox: the job is
 * the request's again (match_handback in request_release), so the scope
 * frees it once and the engine does not (LSan: no leak; ASan: no double
 * free). */
static void fault_with_done_unread(void) {
    server_up(5LL * 1000 * 1000 * 1000, 2);
    TEST_ASSERT(xtc_inject_attach("davros.request.pieces", segv_after_done_queued, NULL) == XTC_OK, "attach");
    static char buf[1 << 16];
    size_t len = 0;
    atomic_store(&g_pieces_seen, 0);
    atomic_store(&g_armed, 1);
    int s = post_completion_ex("short", 0);
    int eof = read_until(s, buf, sizeof(buf), &len, NULL, 5000);
    TEST_ASSERT(eof && atomic_load(&g_armed) == 0, "the proc faulted at its last piece");
    TEST_ASSERT(atomic_load(&g_done_queued) >= 1, "the engine's DONE was waiting in its mailbox");
    cli_close(s);
    wait_connections(0);
    for (int i = 0; i < 400 && atomic_load(&CTX.engine.in_use) != 0; i++) sleep_ms(5);
    TEST_ASSERT_EQ(atomic_load(&CTX.engine.in_use), 0, "the engine let go of the job");
    TEST_ASSERT(short_request_ok(), "the server still serves");
    (void)xtc_inject_detach("davros.request.pieces");
    api_server_stop(&CTX);
}

/* POSTs body to path and reads the whole reply into buf (the server closes
 * the connection after it). Returns 1 when the reply came. */
static int post_read(const char *path, const char *body, char *buf, size_t cap) {
    int fd = dial();
    if (fd < 0) return 0;
    char req[4096];
    int rl = snprintf(req, sizeof(req),
                      "POST %s HTTP/1.1\r\nHost: x\r\nContent-Type: application/json\r\n"
                      "Connection: close\r\nContent-Length: %zu\r\n\r\n%s", path, strlen(body),
                      body);
    size_t len = 0;
    int eof = cli_write(fd, req, (size_t)rl) == rl && read_until(fd, buf, cap, &len, NULL, 5000);
    cli_close(fd);
    return eof;
}

static int refused_naming(const char *buf, const char *param) {
    char want[64];
    snprintf(want, sizeof(want), "\"param\":\"%s\"", param);
    return strstr(buf, "HTTP/1.1 400") && strstr(buf, want);
}

/* {"prompt":[1, 2, ...] (n ids), "n":4} */
static void id_prompt_body(char *body, size_t cap, int n) {
    size_t o = (size_t)snprintf(body, cap, "{\"prompt\":[");
    for (int i = 0; i < n; i++) o += (size_t)snprintf(body + o, cap - o, "%s%d", i ? "," : "", 1 + i % 40);
    snprintf(body + o, cap - o, "],\"n\":4}");
}

static void token_ids_within_both_vocabularies(void) {
    static Config cfg;
    static Tokenizer tok;
    memset(&cfg, 0, sizeof(cfg));
    memset(&tok, 0, sizeof(tok));
    cfg.vocab_size = 100;   /* embedding rows, padded past the tokenizer's list */
    cfg.seq_len = 64;
    tok.vocab_size = 50;
    g_cfg = &cfg;
    g_tok = &tok;
    server_up(5LL * 1000 * 1000 * 1000, 2);
    static char buf[1 << 16];
    TEST_ASSERT(post_read("/v1/completions", "{\"prompt\":[1,60],\"echo\":true}", buf, sizeof(buf)) &&
                refused_naming(buf, "prompt"), "a prompt id past the tokenizer's list: 400 param prompt");
    TEST_ASSERT(post_read("/v1/completions", "{\"prompt\":\"x\",\"stop_token_ids\":[60]}", buf,
                          sizeof(buf)) && refused_naming(buf, "stop_token_ids"),
                "a stop id past the tokenizer's list: 400 param stop_token_ids");
    TEST_ASSERT(post_read("/v1/completions", "{\"prompt\":[1,10],\"max_tokens\":3}", buf, sizeof(buf)) &&
                strstr(buf, "HTTP/1.1 200") && strstr(buf, "\"text\":\" x x x\""),
                "ids below both sizes run");
    char body[1024];
    id_prompt_body(body, sizeof(body), 65);
    TEST_ASSERT(post_read("/v1/completions", body, buf, sizeof(buf)) && refused_naming(buf, "prompt") &&
                strstr(buf, "does not fit in the model's context"), "65 prompt ids, context 64: 400 param prompt");
    id_prompt_body(body, sizeof(body), 64);
    TEST_ASSERT(post_read("/v1/completions", body, buf, sizeof(buf)) && strstr(buf, "HTTP/1.1 200"),
                "64 prompt ids run");
    api_server_stop(&CTX);
    g_cfg = NULL;
    g_tok = NULL;
}

static void seed_plus_choice_wraps(void) {
    server_up(5LL * 1000 * 1000 * 1000, 2);
    static char buf[1 << 16];
    atomic_store(&g_n_seeds, 0);
    TEST_ASSERT(post_read("/v1/completions", "{\"prompt\":\"short seeds\",\"n\":3,"
                          "\"seed\":9223372036854775807}", buf, sizeof(buf)) && strstr(buf, "HTTP/1.1 200"),
                "n 3 with seed INT64_MAX answers 200");
    long long got[3] = { -1, -1, -1 };
    for (int i = 0; i < 3 && i < atomic_load(&g_n_seeds); i++) got[i] = g_seeds[i];
    TEST_ASSERT(atomic_load(&g_n_seeds) == 3 && got[0] == LLONG_MAX && got[1] == 0 && got[2] == 1,
                "the choices' seeds are INT64_MAX, 0, 1");
    api_server_stop(&CTX);
}

static void grammar_limit_is_400(void) {
    server_up(5LL * 1000 * 1000 * 1000, 2);
    static char buf[1 << 16];
    const char *rf = "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"x\","
                     "\"schema\":{\"type\":\"string\"}}}";
    char body[512];
    snprintf(body, sizeof(body), "{\"prompt\":\"short grammarlimit\",%s}", rf);
    TEST_ASSERT(post_read("/v1/completions", body, buf, sizeof(buf)) && refused_naming(buf, "response_format") &&
                strstr(buf, "too much work per token"), "a grammar limit: 400 param response_format, its text");
    snprintf(body, sizeof(body), "{\"prompt\":\"short grammarlimit\",\"stream\":true,%s}", rf);
    int ok = post_read("/v1/completions", body, buf, sizeof(buf));
    const char *ev = strstr(buf, "data: {\"error\"");
    TEST_ASSERT(ok && strstr(buf, "HTTP/1.1 200") && ev && strstr(ev, "\"param\":\"response_format\"") &&
                strstr(ev, "too much work per token") && strstr(ev, "data: [DONE]"),
                "streamed: an error event naming response_format, then [DONE]");
    api_server_stop(&CTX);
}

/* A chat template that fails to render answers 400 with the template's
 * message, never "does not fit in the model's context". */
static void template_error_is_400(void) {
    static Config cfg;
    static Tokenizer tok;
    memset(&cfg, 0, sizeof(cfg));
    memset(&tok, 0, sizeof(tok));
    cfg.vocab_size = 50;
    cfg.seq_len = 64;
    tok.vocab_size = 50;
    tok.chat_template = (char *)"{{ messages }}";
    g_cfg = &cfg;
    g_tok = &tok;
    server_up(5LL * 1000 * 1000 * 1000, 2);
    static char buf[1 << 16];
    int ok = post_read("/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":"
                       "\"templatefail\"}]}", buf, sizeof(buf)) && strstr(buf, "HTTP/1.1 400") &&
             strstr(buf, "chat template failed to render the request: line 3: 'undefined' has no "
                         "method 'items'") && !strstr(buf, "does not fit");
    TEST_ASSERT(ok, "a template error: 400 with the template's message");
    if (!ok) printf("    got %.300s\n", buf);
    api_server_stop(&CTX);
    g_cfg = NULL;
    g_tok = NULL;
}

/* Review F4: the same failure on /v1/responses and /v1/messages streams
 * ends in each API's own error events, without the chat path's [DONE]. */
static void dialect_stream_errors(void) {
    static Config cfg;
    static Tokenizer tok;
    memset(&cfg, 0, sizeof(cfg));
    memset(&tok, 0, sizeof(tok));
    cfg.vocab_size = 50;
    cfg.seq_len = 64;
    tok.vocab_size = 50;
    tok.chat_template = (char *)"{{ messages }}";
    g_cfg = &cfg;
    g_tok = &tok;
    server_up(5LL * 1000 * 1000 * 1000, 2);
    static char buf[1 << 16];
    int ok = post_read("/v1/responses", "{\"input\":\"short grammarlimit\",\"stream\":true}", buf, sizeof(buf));
    const char *ev = strstr(buf, "event: error\ndata: {\"type\":\"error\"");
    ok = ok && strstr(buf, "HTTP/1.1 200") && strstr(buf, "response.output_text.delta") && ev &&
         strstr(ev, "too much work per token") && strstr(ev, "event: response.failed") && !strstr(buf, "[DONE]");
    TEST_ASSERT(ok, "responses stream: error and response.failed events, no [DONE]");
    if (!ok) printf("    got %.600s\n", buf);
    ok = post_read("/v1/messages", "{\"max_tokens\":8,\"stream\":true,\"messages\":[{\"role\":\"user\","
                   "\"content\":\"short grammarlimit\"}]}", buf, sizeof(buf));
    ev = strstr(buf, "event: error\ndata: {\"type\":\"error\",\"error\":{\"type\":\"invalid_request_error\"");
    ok = ok && strstr(buf, "HTTP/1.1 200") && strstr(buf, "event: content_block_delta") && ev &&
         strstr(ev, "too much work per token") && !strstr(buf, "[DONE]") && !strstr(buf, "message_stop");
    TEST_ASSERT(ok, "messages stream: event: error {type: error, error: {type, message}}, no [DONE]");
    if (!ok) printf("    got %.600s\n", buf);
    api_server_stop(&CTX);
    g_cfg = NULL;
    g_tok = NULL;
}

static void tools_400s_name_their_param(void) {
    static Config cfg;
    static Tokenizer tok;
    memset(&cfg, 0, sizeof(cfg));
    memset(&tok, 0, sizeof(tok));
    cfg.vocab_size = 50;
    cfg.seq_len = 64;
    tok.vocab_size = 50;
    tok.chat_template = (char *)"{{ messages }}";
    g_cfg = &cfg;
    g_tok = &tok;
    server_up(5LL * 1000 * 1000 * 1000, 2);
    static char buf[1 << 16];
    const char *fn = "{\"type\":\"function\",\"function\":{\"name\":\"f\"}}";
    static const char *cases[][2] = {
        { "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[{\"type\":\"code\"}]}", "tools" },
        { "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tool_choice\":\"required\"}", "tool_choice" },
        { "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[%s],"
          "\"tool_choice\":{\"type\":\"function\",\"function\":{\"name\":\"nope\"}}}", "tool_choice" },
        { "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],\"tools\":[%s],"
          "\"response_format\":{\"type\":\"json_object\"}}", "tools" },
        { "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"tool_calls\":5}],"
          "\"tools\":[%s]}", "messages" },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char body[1024];
        snprintf(body, sizeof(body), cases[i][0], fn);
        int ok = post_read("/v1/chat/completions", body, buf, sizeof(buf)) && refused_naming(buf, cases[i][1]);
        TEST_ASSERT(ok, cases[i][0]);
        if (!ok) printf("    got %.300s\n", buf);
    }
    api_server_stop(&CTX);
    /* Review F3: a server that refuses per-request templates refuses
     * template variables too. */
    g_no_request_template = 1;
    server_up(5LL * 1000 * 1000 * 1000, 2);
    int ok = post_read("/v1/chat/completions", "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                       "\"chat_template_kwargs\":{\"who\":\"x\"}}", buf, sizeof(buf)) &&
             refused_naming(buf, "chat_template_kwargs");
    TEST_ASSERT(ok, "--no-request-template: chat_template_kwargs gets 400 naming it");
    if (!ok) printf("    got %.300s\n", buf);
    api_server_stop(&CTX);
    g_no_request_template = 0;
    g_cfg = NULL;
    g_tok = NULL;
}

/* A GGUF's tokenizer.chat_template.tool_use (aya-23, Command-R) renders a
 * request that offers tools, as llama.cpp picks it; one without tools, or
 * with tool_choice none, renders through the default template. */
static void tool_use_template_for_tools(void) {
    static Config cfg;
    static Tokenizer tok;
    memset(&cfg, 0, sizeof(cfg));
    memset(&tok, 0, sizeof(tok));
    cfg.vocab_size = 50;
    cfg.seq_len = 64;
    tok.vocab_size = 50;
    tok.chat_template = (char *)"{{ messages }}";
    tok.chat_template_tool_use = (char *)"{{ tools }}{{ messages }}";
    g_cfg = &cfg;
    g_tok = &tok;
    server_up(5LL * 1000 * 1000 * 1000, 2);
    atomic_store(&g_n_state, 0);
    static char buf[1 << 16];
    static const char *bodies[] = {
        "{\"messages\":[{\"role\":\"user\",\"content\":\"short state\"}],\"max_tokens\":3,"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"short state\"}],\"max_tokens\":3}",
        "{\"messages\":[{\"role\":\"user\",\"content\":\"short state\"}],\"max_tokens\":3,"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"f\"}}],"
        "\"tool_choice\":\"none\"}",
        /* tool_choice none after a tool turn: the history renders, still
         * through the default template. */
        "{\"messages\":[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\","
        "\"content\":null,\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":"
        "{\"name\":\"f\",\"arguments\":\"{}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"c1\","
        "\"content\":\"short state\"}],\"max_tokens\":3,\"tools\":[{\"type\":\"function\","
        "\"function\":{\"name\":\"f\"}}],\"tool_choice\":\"none\"}",
    };
    for (size_t i = 0; i < sizeof(bodies) / sizeof(bodies[0]); i++)
        TEST_ASSERT(post_read("/v1/chat/completions", bodies[i], buf, sizeof(buf)) &&
                    strstr(buf, "HTTP/1.1 200"), bodies[i]);
    TEST_ASSERT_EQ(atomic_load(&g_n_state), 4, "four requests reached the engine");
    TEST_ASSERT(g_state_template[0] == tok.chat_template_tool_use, "tools: the tool_use template");
    TEST_ASSERT(g_state_template[1] == NULL && g_state_template[2] == NULL &&
                g_state_template[3] == NULL,
                "no tools, or tool_choice none (with a tool turn too): the default template");
    api_server_stop(&CTX);
    g_cfg = NULL;
    g_tok = NULL;
}

/* The "id" of a /v1/responses reply in buf into id (cap 64), or "". */
static void response_id(const char *buf, char *id) {
    const char *p = strstr(buf, "{\"id\":\"");
    id[0] = '\0';
    if (!p) return;
    p += 7;
    size_t n = 0;
    while (p[n] && p[n] != '"' && n < 63) n++;
    memcpy(id, p, n);
    id[n] = '\0';
}

static int is_hex32(const char *s) {
    if (strlen(s) != 32) return 0;
    for (; *s; s++) if (!strchr("0123456789abcdef", *s)) return 0;
    return 1;
}

static void responses_ids_unguessable(void) {
    static Config cfg;
    static Tokenizer tok;
    memset(&cfg, 0, sizeof(cfg));
    memset(&tok, 0, sizeof(tok));
    cfg.vocab_size = 50;
    cfg.seq_len = 64;
    tok.vocab_size = 50;
    tok.chat_template = (char *)"{{ messages }}";
    g_cfg = &cfg;
    g_tok = &tok;
    server_up(5LL * 1000 * 1000 * 1000, 2);
    static char buf[1 << 16];
    char a[64], b[64], body[256];
    TEST_ASSERT(post_read("/v1/responses", "{\"input\":\"short\"}", buf, sizeof(buf)) &&
                strstr(buf, "HTTP/1.1 200"), "a response is stored");
    response_id(buf, a);
    TEST_ASSERT(post_read("/v1/responses", "{\"input\":\"short\"}", buf, sizeof(buf)) &&
                strstr(buf, "HTTP/1.1 200"), "a second one");
    response_id(buf, b);
    int ok = strncmp(a, "resp-", 5) == 0 && is_hex32(a + 5) && strncmp(b, "resp-", 5) == 0 && is_hex32(b + 5);
    int differ = 0;
    for (int i = 5; ok && i < 37; i++) differ += a[i] != b[i];
    /* Two random 128-bit ids agree in about 2 of 32 digits. */
    TEST_ASSERT(ok && differ >= 16, "resp- and 32 random hex digits; two ids differ in most of them");
    if (!(ok && differ >= 16)) printf("    ids %s %s\n", a, b);
    snprintf(body, sizeof(body), "{\"input\":\"short\",\"previous_response_id\":\"%s\"}", a);
    TEST_ASSERT(post_read("/v1/responses", body, buf, sizeof(buf)) && strstr(buf, "HTTP/1.1 200"),
                "previous_response_id finds the stored response");
    a[strlen(a) - 1] = a[strlen(a) - 1] == '0' ? '1' : '0';
    snprintf(body, sizeof(body), "{\"input\":\"short\",\"previous_response_id\":\"%s\"}", a);
    TEST_ASSERT(post_read("/v1/responses", body, buf, sizeof(buf)) && strstr(buf, "HTTP/1.1 404") &&
                strstr(buf, "\"param\":\"previous_response_id\""), "an id one digit off: 404 naming the field");
    api_server_stop(&CTX);
    g_cfg = NULL;
    g_tok = NULL;
}

/* Counts non-overlapping occurrences of `needle` in `hay`. */
static int count_of(const char *hay, const char *needle) {
    int n = 0;
    for (const char *p = strstr(hay, needle); p; p = strstr(p + strlen(needle), needle)) n++;
    return n;
}

/* HTTP/1.1 keep-alive (ROADMAP 3.20): two pipelined requests on one
 * connection are answered in order and the connection stays open; a third
 * with Connection: close is answered and closed. */
static void keep_alive_pipelined(void) {
    server_up(5LL * 1000 * 1000 * 1000, 2);
    static char buf[1 << 16];
    size_t len = 0;
    int fd = dial();
    TEST_ASSERT(fd >= 0, "connected");
    char body[128], req[1024];
    int bl = snprintf(body, sizeof(body), "{\"prompt\":\"short\",\"max_tokens\":3}");
    int one = snprintf(req, sizeof(req),
                       "POST /v1/completions HTTP/1.1\r\nHost: x\r\n"
                       "Content-Type: application/json\r\n"
                       "Content-Length: %d\r\n\r\n%s", bl, body);
    memcpy(req + one, req, (size_t)one);   /* the same request twice, in one write */
    TEST_ASSERT(cli_write(fd, req, (size_t)(2 * one)) == 2 * one, "two pipelined requests sent");
    for (int i = 0; i < 100 && count_of(buf, "\"text\":\" x x x\"") < 2; i++)
        (void)read_until(fd, buf, sizeof(buf), &len, NULL, 50);
    TEST_ASSERT_EQ(count_of(buf, "HTTP/1.1 200"), 2, "both answered");
    TEST_ASSERT_EQ(count_of(buf, "Connection: keep-alive"), 2, "both say keep-alive");
    TEST_ASSERT_EQ(connections(), 1, "the connection is still open");
    /* A stream on the kept-alive connection is chunked and ends with the
     * last chunk; the connection stays open for the next request. */
    len = 0;
    buf[0] = '\0';
    bl = snprintf(body, sizeof(body), "{\"prompt\":\"short\",\"max_tokens\":3,\"stream\":true}");
    int st = snprintf(req, sizeof(req),
                      "POST /v1/completions HTTP/1.1\r\nHost: x\r\n"
                      "Content-Type: application/json\r\n"
                      "Content-Length: %d\r\n\r\n%s", bl, body);
    TEST_ASSERT(cli_write(fd, req, (size_t)st) == st, "a streamed request sent");
    (void)read_until(fd, buf, sizeof(buf), &len, "[DONE]\n\n\r\n0\r\n\r\n", 5000);
    TEST_ASSERT(strstr(buf, "Transfer-Encoding: chunked") && strstr(buf, "Connection: keep-alive"),
                "the stream is chunked and kept alive");
    TEST_ASSERT(strstr(buf, "data: [DONE]\n\n\r\n0\r\n\r\n") != NULL,
                "it ends with [DONE] and the last chunk");
    TEST_ASSERT_EQ(connections(), 1, "the connection is still open after the stream");
    bl = snprintf(body, sizeof(body), "{\"prompt\":\"short\",\"max_tokens\":3}");
    len = 0;
    buf[0] = '\0';
    int three = snprintf(req, sizeof(req),
                         "POST /v1/completions HTTP/1.1\r\nHost: x\r\n"
                         "Content-Type: application/json\r\n"
                         "Connection: close\r\nContent-Length: %d\r\n\r\n%s", bl, body);
    TEST_ASSERT(cli_write(fd, req, (size_t)three) == three, "a third request sent");
    int eof = read_until(fd, buf, sizeof(buf), &len, NULL, 5000);
    TEST_ASSERT(eof && strstr(buf, "HTTP/1.1 200") && strstr(buf, "Connection: close"),
                "Connection: close is answered and closed");
    cli_close(fd);
    wait_connections(0);
    TEST_ASSERT_EQ(req_bytes(), 0, "request buffers given back between requests");
    api_server_stop(&CTX);
}

/* Writes req on a new connection and reads to EOF (3 s at most) into buf.
 * Returns 1 when the server closed the connection. */
static int raw_exchange(const char *req, char *buf, size_t cap) {
    size_t len = 0;
    buf[0] = '\0';
    int fd = dial();
    if (fd < 0) return 0;
    int eof = cli_write(fd, req, strlen(req)) == (long)strlen(req) &&
              read_until(fd, buf, cap, &len, NULL, 3000);
    cli_close(fd);
    return eof;
}

/* Request framing (RFC 9112 6.3): one parser decides where a request ends
 * and what its headers say, so a pipelined next request starts where the
 * handler's body ends. A Content-Length that is not digits, two that
 * differ, or a Transfer-Encoding is refused and the connection closed, and
 * the request after it is never served; a bare \n ends a line wherever
 * \r\n does. */
static void request_framing(void) {
    server_up(5LL * 1000 * 1000 * 1000, 2);
    static char buf[1 << 16];
    const char *next = "GET /health HTTP/1.1\r\nHost: x\r\n\r\n";
    static const struct { const char *cl; const char *status; } bad[] = {
        { "Content-Length: 0\r\nContent-Length: 33", "400" },
        { "Content-Length: +33", "400" },
        { "Content-Length: 33abc", "400" },
        { "Content-Length: -1", "400" },
        { "Content-Length: 33, 34", "400" },
        { "Content-Length : 34", "400" },
        { "Content-Length: 2147483648", "413" },
        { "Transfer-Encoding: chunked\r\nContent-Length: 33", "501" },
        { "Transfer-Encoding: chunked", "501" },
    };
    char req[1024], what[160];
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        /* The body is the next request's bytes, so a server that framed
         * this one by another length would answer /health too. */
        snprintf(req, sizeof(req), "POST /v1/completions HTTP/1.1\r\nHost: x\r\n%s\r\n\r\n%s%s",
                 bad[i].cl, next, next);
        char want[32];
        snprintf(want, sizeof(want), "HTTP/1.1 %s", bad[i].status);
        int eof = raw_exchange(req, buf, sizeof(buf));
        snprintf(what, sizeof(what), "\"%s\": %s, closed, nothing else served", bad[i].cl,
                 bad[i].status);
        TEST_ASSERT(eof && strncmp(buf, want, strlen(want)) == 0 && count_of(buf, "HTTP/1.1 ") == 1,
                    what);
        if (!(eof && strncmp(buf, want, strlen(want)) == 0)) printf("    got %.200s\n", buf);
    }
    const char *body = "{\"prompt\":\"short\",\"max_tokens\":3}";
    static const char *good[] = {
        "Content-Length: 33\r\nContent-Length: 33",         /* equal duplicates: one value */
        "X-Note: content-length: 0\r\nContent-Length: 33",  /* the name, not a value's text */
        "Content-Length: 033",
    };
    for (size_t i = 0; i < sizeof(good) / sizeof(good[0]); i++) {
        snprintf(req, sizeof(req),
                 "POST /v1/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\n%s\r\n\r\n%s",
                 good[i], body);
        int eof = raw_exchange(req, buf, sizeof(buf));
        snprintf(what, sizeof(what), "\"%s\": one 200 with the body's completion", good[i]);
        TEST_ASSERT(eof && strncmp(buf, "HTTP/1.1 200", 12) == 0 &&
                    strstr(buf, "\"text\":\" x x x\"") && count_of(buf, "HTTP/1.1 ") == 1, what);
    }
    /* Line ends: a request whose headers end in \n\n, pipelined before one
     * that ends in \r\n\r\n, is two requests. */
    snprintf(req, sizeof(req),
             "GET /health HTTP/1.1\nHost: x\n\nGET /health HTTP/1.1\r\nHost: x\r\n"
             "Connection: close\r\n\r\n");
    int eof = raw_exchange(req, buf, sizeof(buf));
    TEST_ASSERT(eof && count_of(buf, "HTTP/1.1 200") == 2,
                "\\n\\n then \\r\\n\\r\\n: two requests, both answered");
    api_server_stop(&CTX);
}

/* Review A4: nothing one request sets carries into the next on a kept-alive
 * connection. Every HttpRequest field is reset by http_parse's memset; of
 * Conn's, id, the buffers and the chat state go in request_reset, keep in
 * read_request, chunked after each reply, and owner and session_hdr are
 * set again before each dispatch. Three pipelined requests: the first
 * with an Origin, X-Session-ID and a json_schema; the second with only the
 * key; the third with nothing. */
static void keep_alive_state_reset(void) {
    g_auth_cors = 1;
    server_up(5LL * 1000 * 1000 * 1000, 2);
    atomic_store(&g_n_state, 0);
    static char buf[1 << 16];
    char req[2048], body[256];
    int bl = snprintf(body, sizeof(body),
                      "{\"prompt\":\"short state\",\"max_tokens\":3,\"response_format\":"
                      "{\"type\":\"json_schema\","
                      "\"json_schema\":{\"schema\":{\"type\":\"string\"}}}}");
    const char *plain = "{\"prompt\":\"short state\",\"max_tokens\":3}";
    snprintf(req, sizeof(req),
             "POST /v1/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\n"
             "Origin: http://a\r\nX-Session-ID: s1\r\nContent-Length: %d\r\n\r\n%s"
             "POST /v1/completions HTTP/1.1\r\nHost: x\r\nAuthorization: Bearer k\r\n"
             "Content-Length: %zu\r\n\r\n%s"
             "POST /v1/completions HTTP/1.1\r\nHost: x\r\nConnection: close\r\n"
             "Content-Length: %zu\r\n\r\n%s",
             bl, body, strlen(plain), plain, strlen(plain), plain);
    int eof = raw_exchange(req, buf, sizeof(buf));
    const char *second = strstr(buf + 1, "HTTP/1.1 ");
    const char *third = second ? strstr(second + 1, "HTTP/1.1 ") : NULL;
    TEST_ASSERT(eof && strncmp(buf, "HTTP/1.1 200", 12) == 0 && second &&
                strncmp(second, "HTTP/1.1 200", 12) == 0 && third &&
                strncmp(third, "HTTP/1.1 401", 12) == 0,
                "200, 200, then 401 for the request without the key");
    TEST_ASSERT(second && strstr(buf, "Access-Control-Allow-Origin: http://a") < second &&
                !strstr(second, "Access-Control-Allow-Origin"),
                "only the first reply has the CORS header");
    TEST_ASSERT_EQ(atomic_load(&g_n_state), 2, "two requests reached the engine");
    TEST_ASSERT(strcmp(g_state_session[0], "s1") == 0 && g_state_session[1][0] == '\0',
                "the session id was the first request's only");
    TEST_ASSERT(g_state_grammar[0] == 1 && g_state_grammar[1] == 0, "and so was the grammar");
    api_server_stop(&CTX);
    g_auth_cors = 0;
}

/* At --max-connections (2), a kept-alive connection waiting for its next
 * request is closed for a new client, which is answered at once instead of
 * after --timeout-keep-alive (30 s here); a connection that has not sent its
 * first request yet is not touched. */
static void keep_alive_idle_gives_way(void) {
    g_max_conn = 2;
    g_keepalive_s = 30;
    server_up(5LL * 1000 * 1000 * 1000, 2);
    static char buf[1 << 16];
    size_t len = 0;
    int idle = dial();
    const char *get = "GET /health HTTP/1.1\r\nHost: x\r\n\r\n";
    TEST_ASSERT(idle >= 0 && cli_write(idle, get, strlen(get)) == (long)strlen(get),
                "request on A");
    (void)read_until(idle, buf, sizeof(buf), &len, "\"ok\"}", 5000);
    TEST_ASSERT(strstr(buf, "Connection: keep-alive") != NULL, "A is kept alive");
    int silent = dial();                     /* B: connected, sends nothing */
    wait_connections(2);
    int64_t t0 = xtc_clock_mono();
    int c = dial();
    const char *getc = "GET /health HTTP/1.1\r\nHost: x\r\nConnection: close\r\n\r\n";
    TEST_ASSERT(c >= 0 && cli_write(c, getc, strlen(getc)) == (long)strlen(getc), "request on C");
    len = 0;
    buf[0] = '\0';
    int eof = read_until(c, buf, sizeof(buf), &len, NULL, 10000);
    double secs = (double)(xtc_clock_mono() - t0) / 1e9;
    TEST_ASSERT(eof && strstr(buf, "HTTP/1.1 200"), "C is answered");
    TEST_ASSERT(secs < 2.0, "C did not wait for A's keep-alive to run out");
    len = 0;
    TEST_ASSERT(read_until(idle, buf, sizeof(buf), &len, NULL, 1000) && len == 0,
                "A was closed for it");
    cli_close(c);
    cli_close(idle);
    cli_close(silent);
    api_server_stop(&CTX);
    g_max_conn = g_keepalive_s = 0;
}

/* A --serve-model model loads before the server starts (main.c's
 * server_models), and the primary's pools are sized from the free memory
 * after it: off Linux its file must still be unread then (reading a file
 * in takes its pages off those systems' free counts). Start-up's own
 * read-in covers it, and a model loaded while the server runs is read in
 * by its own load. With a model only (DAVROS_TEST_MODEL or
 * models/smollm2-q8_0.gguf). */
static void served_model_read_in_order(void) {
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path || !*path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    if (!f) {
        printf("  (no model at %s; set DAVROS_TEST_MODEL) skipped\n", path);
        return;
    }
    fclose(f);
    tn_simd_init();
    /* Room for the file whatever the host has free: the mapping is resident. */
    setenv("DAVROS_TEST_FREE_RAM", "8589934592", 1);
    ThreadPool *tp = threadpool_create(2);
    api_context_init(&CTX, NULL, NULL, NULL, NULL, NULL, tp);
    CTX.server_config.web_ui = WEBUI_MODE_OFF;
    CTX.engine.run_exclusive = fake_exclusive;
    /* The registry, as server_models sets it up (no budget). */
    ModelLoaderOps ops = served_model_ops(&CTX);
    const int reg = model_registry_init(&CTX.models, &ops, 0) == 0 &&
                    xtc_gate_create(&CTX.models_gate) == XTC_OK &&
                    xtc_notify_create(NULL, &CTX.models_note) == XTC_OK;
    pthread_mutex_init(&CTX.models_mu, NULL);
    CTX.models_on = 1;
    char why[256] = "";
    ModelLoadSpec spec;
    memset(&spec, 0, sizeof(spec));
    spec.name = "s";
    TEST_ASSERT(reg && model_registry_load(&CTX.models, "s", path, &spec, MODEL_REG_PINNED, why,
                                           sizeof(why)) == MODEL_REG_OK,
                "a model loads before the server starts");
#if !defined(__linux__)
    TEST_ASSERT(mapped_file_hints_wanted(),
                "its file is not read in before the primary's pools are sized");
#endif
#if !defined(__linux__)
    const long long waiting = mapped_file_pending_bytes();
#endif
    server_listen();
    TEST_ASSERT(!mapped_file_hints_wanted(), "start-up's read-in covers its file");
#if !defined(__linux__)
    /* Where that read-in sits: after the pools are sized, which the free
     * count alone cannot show (FreeBSD's holds a file's pages read or not). */
    TEST_ASSERT(waiting > 0 && CTX.sized_pending == waiting,
                "the pools are sized before start-up's read-in");
#endif
    spec.name = "t";
    TEST_ASSERT(model_registry_load(&CTX.models, "t", path, &spec, 0, why, sizeof(why)) ==
                MODEL_REG_OK, "a second model loads while the server runs");
    TEST_ASSERT(!mapped_file_hints_wanted(), "a model loaded at run time is read in by its load");
    api_server_stop(&CTX);
    threadpool_destroy(tp);
    unsetenv("DAVROS_TEST_FREE_RAM");
}

/* A --parallel server holds two contexts of KV or more at ready (the run
 * state's own and the pool) and has written none of it: the process's
 * resident size grows by the model, not by the KV. With a model only, as
 * served_model_read_in_order. */
static void parallel_kv_not_committed(void) {
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path || !*path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    const long r0 = tn_test_rss_kib();
    if (!f || r0 < 0) {
        if (f) fclose(f);
        printf("  (%s) skipped\n", f ? "no resident size on this platform" : "no model");
        return;
    }
    fseek(f, 0, SEEK_END);
    const long long file_kib = (long long)ftell(f) / 1024;
    fclose(f);
    static LoadedModel m;
    static Tokenizer t;
    memset(&m, 0, sizeof(m));
    memset(&t, 0, sizeof(t));
    tn_simd_init();
    ThreadPool *tp = threadpool_create(2);
    kv_strategy_set_slots(4);
    const int ok = load_gguf_model(&m, path, true, 0, tp, false) == TN_OK &&
                   tokenizer_load_from_gguf(&t, &m.gguf_hdr) == TN_OK;
    TEST_ASSERT(ok, "the model loads");
    if (ok) {
        api_context_init(&CTX, &m.config, &m.weights, m.state, &m.moe_config, &t, tp);
        CTX.server_config.web_ui = WEBUI_MODE_OFF;
        CTX.server_config.parallel = 4;
        server_listen();
        const long grown = tn_test_rss_kib() - r0;
        const long long kv_kib = (m.state->max_seq_len + CTX.parallel_kv_budget) *
                                 kv_strategy_bytes_per_token(&m.config, &m.moe_config) / 1024;
        /* The file, its converted copies and the server's own state are
         * well under four times the file. */
        if (CTX.parallel_slots != 4 || kv_kib < (1 << 20))
            printf("  (%d slots, %lld MiB of KV: too little to tell) skipped\n",
                   CTX.parallel_slots, kv_kib / 1024);
        else
            TEST_ASSERT(grown < kv_kib / 2 + 4 * file_kib,
                        "a --parallel server's KV is not committed at ready");
        printf("  resident +%ld MiB at ready; KV %lld MiB; file %lld MiB\n", grown / 1024,
               kv_kib / 1024, file_kib / 1024);
        api_server_stop(&CTX);
    }
    kv_strategy_set_slots(1);
    if (t.vocab_size) tokenizer_free(&t);
    if (ok) loaded_model_free(&m);
    threadpool_destroy(tp);
}

/* The app's thread, held where it is about to run the app (a loaded host
 * takes its CPU there now and then). */
static atomic_int g_held, g_stopped;

static void hold_app(const char *name, void *user) {
    (void)name; (void)user;
    sleep_ms(300);
    atomic_store(&g_held, 1);
}

static void *stop_main(void *arg) {
    api_server_stop(&CTX);
    atomic_store(&g_stopped, 1);
    return arg;
}

/* A server stopped as soon as it has started, however late its app comes to
 * run: the start waits for that, since an app that does not run refuses its
 * drain, and the stop would then wait for the app's thread without end. */
static void stop_at_once_after_start(void) {
    TEST_ASSERT(xtc_inject_attach("davros.app.before_run", hold_app, NULL) == XTC_OK, "attach");
    server_up(0, 0);
    TEST_ASSERT(atomic_load(&g_held), "the server has started once its app runs");
    pthread_t th;
    const int up = davros_rt_thread_create(&th, stop_main, NULL) == 0;
    TEST_ASSERT(up, "a thread to stop it");
    for (int i = 0; up && i < 2000 && !atomic_load(&g_stopped); i++) sleep_ms(5);
    TEST_ASSERT(atomic_load(&g_stopped), "a stop right after the start ends");
    /* By now the app runs, so a drain lets a stop that waits come back. */
    if (up && !atomic_load(&g_stopped)) (void)xtc_app_shutdown(CTX.app, 0, 1000000000LL, NULL);
    if (up) pthread_join(th, NULL);
    (void)xtc_inject_detach("davros.app.before_run");
}

/* xtc_app_destroy() waits 5 s for a supervisor that never ran, then keeps
 * it: held here, LeakSanitizer does not count it as the server's leak. */
static xtc_supervisor_t *g_unrun_sup;

static void end_app(const char *name, void *user) {
    (void)name; (void)user;
    g_unrun_sup = xtc_app_supervisor(CTX.app);
    (void)xtc_loop_stop(xtc_app_loop(CTX.app));
}

/* An app that ends before its loop ran anything: the start fails, and does
 * not wait for a report that will not come. */
static void app_that_never_ran_is_no_start(void) {
    TEST_ASSERT(xtc_inject_attach("davros.app.before_run", end_app, NULL) == XTC_OK, "attach");
    api_context_init(&CTX, NULL, NULL, NULL, NULL, NULL, NULL);
    CTX.server_config.web_ui = WEBUI_MODE_OFF;
    TEST_ASSERT_EQ(api_server_start(0, &CTX), TN_ERR_THREAD_CREATE, "the start fails");
    TEST_ASSERT(g_unrun_sup, "the app was ended before its loop ran");
    TEST_ASSERT(!CTX.app && !CTX.app_thread_started, "and leaves no app to stop");
    (void)xtc_inject_detach("davros.app.before_run");
}

/* A supervisor that gave up has ended its app, which refuses the drain of
 * the stop that follows: the stop ends and frees the server all the same.
 * The give-up's SIGTERM comes to this thread, as to davros batch's. */
static void stop_after_a_give_up(void) {
    void (*term)(int) = signal(SIGTERM, SIG_IGN);
    server_up(0, 0);
    xtc_pid_t dead = XTC_PID_NONE, p = XTC_PID_NONE;
    for (int i = 0; i < 2000 && !atomic_load(&CTX.app_failed); i++) {
        if (xtc_reg_get(xtc_app_registry(CTX.app), "engine", &p) == XTC_OK &&
            !xtc_pid_eq(p, dead)) {
            (void)xtc_exit_pid(p, 7);
            dead = p;
        }
        sleep_ms(5);
    }
    TEST_ASSERT(atomic_load(&CTX.app_failed), "the supervisor gives up on an engine that dies");
    api_server_stop(&CTX);
    TEST_ASSERT(!CTX.app && !CTX.app_thread_started, "a stop after that ends");
    (void)signal(SIGTERM, term);
}

#if defined(__linux__)
static int status_text_keep(const char *text, int64_t now, int64_t *until) {
    FILE *f = tmpfile();
    if (!f) return -1;
    fputs(text, f);
    rewind(f);
    const int keep = engine_child_status_keep(f, now, until);
    fclose(f);
    return keep;
}

/* Which stopped engine processes the link leaves alone, by their status: one
 * whose core is being written for as long as that takes, one in its exit (a
 * real zombie's status) for a bounded time, and no other. */
static void stopped_engine_process_keep(void) {
    const int64_t s = 1000LL * 1000 * 1000;
    const char *dump = "State:\tD (disk sleep)\nVmSize:\t  100 kB\nCoreDumping:\t1\n";
    const char *map = "State:\tT (stopped)\nVmSize:\t  100 kB\nCoreDumping:\t0\n";
    int64_t until = 0;
    TEST_ASSERT_EQ(status_text_keep(map, 5 * s, &until), 0, "a stopped process is not kept");
    TEST_ASSERT_EQ(engine_child_status_keep(NULL, 5 * s, &until), 0,
                   "nor one whose status cannot be read");
    TEST_ASSERT_EQ(status_text_keep("", 5 * s, &until), 0, "nor one with an empty status");
    TEST_ASSERT(status_text_keep(dump, 5 * s, &until) == 1 &&
                status_text_keep(dump, 500 * s, &until) == 1,
                "a core being written is kept, however long it takes");
    TEST_ASSERT_EQ(status_text_keep(map, 501 * s, &until), 1, "kept just after its dump");
    TEST_ASSERT_EQ(status_text_keep(map, 600 * s, &until), 0, "not for ever after it");

    const pid_t pid = fork();
    if (pid == 0) _exit(0);
    siginfo_t si;
    TEST_ASSERT(pid > 0 && waitid(P_PID, (id_t)pid, &si, WEXITED | WNOWAIT) == 0, "a zombie");
    char path[64];
    snprintf(path, sizeof(path), "/proc/%ld/status", (long)pid);
    int keep[3] = { -1, -1, -1 };
    until = 0;
    for (int i = 0; i < 3; i++) {
        FILE *f = fopen(path, "r");
        keep[i] = engine_child_status_keep(f, (5 + 15 * i) * s, &until);
        if (f) fclose(f);
    }
    TEST_ASSERT(keep[0] == 1 && keep[1] == 1, "a process in its exit is kept");
    TEST_ASSERT_EQ(keep[2], 0, "for a bounded time from the first look");
    (void)waitpid(pid, NULL, 0);
}
#endif

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== server request procs (xtc_gate, xtc_scope) ===\n");
    /* Contain faults in procs even under ASan (the server turns the guard
     * off there by default); the fault cases below need it. */
    setenv("DAVROS_FAULT_GUARD", "1", 1);
    davros_rt_init();
    RUN_TEST(drain_finishes_streams);
    RUN_TEST(drain_deadline_kills);
    RUN_TEST(fault_while_engine_holds_job);
    RUN_TEST(fault_after_handback);
    RUN_TEST(fault_with_done_unread);
    RUN_TEST(token_ids_within_both_vocabularies);
    RUN_TEST(seed_plus_choice_wraps);
    RUN_TEST(grammar_limit_is_400);
    RUN_TEST(template_error_is_400);
    RUN_TEST(dialect_stream_errors);
    RUN_TEST(tools_400s_name_their_param);
    RUN_TEST(tool_use_template_for_tools);
    RUN_TEST(responses_ids_unguessable);
    RUN_TEST(keep_alive_pipelined);
    RUN_TEST(keep_alive_idle_gives_way);
    RUN_TEST(request_framing);
    RUN_TEST(keep_alive_state_reset);
    RUN_TEST(served_model_read_in_order);
    RUN_TEST(parallel_kv_not_committed);
    RUN_TEST(stop_at_once_after_start);
    RUN_TEST(app_that_never_ran_is_no_start);
    RUN_TEST(stop_after_a_give_up);
#if defined(__linux__)
    RUN_TEST(stopped_engine_process_keep);
#endif
    davros_rt_shutdown();
    TEST_SUMMARY();
}
