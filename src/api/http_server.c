/*
 * Phase 21 — OpenAI-Compatible API Layer
 * Phase 22 — CORS/auth/metrics/OpenAPI/cancel hardening
 * 2026-11-09 — on libxtc (migration P1/P2, docs/design/libxtc-architecture.md)
 * src/api/http_server.c
 *
 * Minimal HTTP/1.1 server. Supported routes
 * ─────────────────────────────────────────
 *   GET  /v1/models                       → JSON model list (+ model metadata)
 *   GET  /v1/config                       → Server generation defaults, valid
 *                                            ranges and feature flags (drives
 *                                            every web UI control)
 *   POST /v1/config/defaults              → Phase 40.3 save one default to the
 *                                            `davros config` file (next start)
 *   POST /v1/watermark/detect             → Phase 33 watermark z-score for text
 *   GET  /v1/prompt_cache                 → Phase 26 prompt-cache stats
 *   POST /v1/prompt_cache/clear           → drop all cached prompt snapshots
 *   GET  /v1/update                       → Phase 38 update-check state (notify only)
 *   POST /v1/update/check                 → re-check now (rate-limited)
 *   POST /v1/chat/completions             → Chat completion (streaming + non-streaming;
 *                                            image_url content parts run the vision
 *                                            pipeline when --vision/--proj are set)
 *   POST /v1/chat/completions/cancel      → Cancel an in-flight generation
 *   POST /v1/responses                    → OpenAI Responses on the chat path (api_dialect.h)
 *   POST /v1/messages                     → Anthropic Messages on the chat path
 *   GET  /health                          → {"status":"ok"} (never gated by auth)
 *   GET  /metrics                         → Prometheus text exposition (if --metrics)
 *   GET  /docs                            → Hand-rolled API docs page
 *   GET  /openapi.json                    → Static OpenAPI 3.0 description
 *   GET  / and files under /assets/        → Web chat UI (Phase 22.2, unless --web-ui off)
 *   OPTIONS *                             → CORS preflight (if --cors)
 *
 * Concurrency (libxtc, 2026-11-09)
 * ────────────────────────────────
 * api_server_run binds the socket and runs one xtc_app on the calling (main)
 * thread until SIGINT/SIGTERM (on Windows Ctrl-C, Ctrl-Break or closing the
 * console) drains it; api_server_start (davros batch, tests) runs the same
 * app on a server thread. Its root supervisor has two children: the `engine` proc (engine/engine.c:
 * admission FIFO, cancellation, --parallel batch core, device worker) and the
 * `listener` proc, which accepts connections and spawns one request proc (a
 * fiber) per connection, up to --max-connections. A request proc reads and
 * answers its connection with deadline-bounded non-blocking I/O
 * (api/conn_io), so a slow client parks only its own fiber. Chat requests go
 * to the engine with engine_admit(); the request then streams the pieces the
 * engine (or the device thread) sends it. Model compute, prompt rendering and
 * tokenization never run on a fiber; file and network side work (static
 * files from disk, config saves, update checks, watermark scoring) runs on
 * libxtc's blocking pool. The listener counts every request proc in an
 * xtc_gate (ApiContext.req_gate); at shutdown the listener closes and drains it, so
 * the requests in flight finish before the loop stops (drain_requests).
 *
 * Security notes
 * ──────────────
 *   • Listens on 127.0.0.1 (loopback) by default; --host binds another
 *     address, and off loopback the server refuses to start without
 *     --api-key (api/bind_addr.h).
 *   • Request body size is capped at HTTP_MAX_BODY_BYTES.
 *   • Reads and writes give up after --client-timeout seconds of silence.
 *   • CORS and API-key auth are both OFF by default (opt-in via --cors /
 *     --api-key) so existing loopback workflows are unaffected.
 */

/* _GNU_SOURCE for strcasestr / strncasecmp on Linux —
 * defined before any system header to take effect. */
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif

/* glibc 2.43 makes strchr/strstr/... C23 const-preserving macros built on
 * _Generic whenever _GNU_SOURCE turns on its C23 features; under -std=c99
 * -Wpedantic clang reports each use as a C11 extension. The plain functions
 * are what this file means. */
#include <string.h>
#undef strchr
#undef strrchr
#undef strstr
#undef strpbrk
#undef memchr

#include "threading/cpu_plan.h"
#include "api/config_endpoint.h"
#include "runtime/xtc_rt.h"
#include "api/api_server.h"
#include "api/engine_route.h"
#include "api/chat_request.h"
#include "api/chat_compile.h"
#include "api/sse_stream.h"
#include "api/conn_io.h"
#include "api/cors.h"
#include "api/auth.h"
#include "api/metrics.h"
#include "runtime/rt_stats.h"
#include "runtime/tail_kinds.h"
#include "core/log.h"
#include "api/openapi.h"
#include "api/static_assets.h"
#include "api/data_url.h"
#include "api/api_info.h"
#include "api/update_endpoint.h"
#include "api/request_params.h"
#include "api/watermark_endpoint.h"
#include "reasoning/best_of.h"
#include "reasoning/mcts.h"
#include "api/json_fields.h"
#include "api/tokenize_endpoint.h"
#include "api/lora_endpoint.h"
#include "api/served_model.h"
#include "sampling/rng.h"
#include "sampling/logprob.h"
#include "core/os_random.h"
#include "api/json_write.h"
#include "api/grammar_ref.h"
#include "api/tool_calls.h"
#include "api/tool_replay.h"
#include "api/reasoning_split.h"
#include "api/api_dialect.h"
#include "api/ollama_api.h"
#include "api/json_value.h"
#include <stdatomic.h>
#include "tokenizer/vocab_trie.h"
#include "engine/engine.h"
#include "engine/engine_link.h"
#include "api/engine_child.h"
#include "engine/job_spec.h"
#include "api/job_wire.h"
#include "transformer/embed.h"
#include "engine/batch_core.h"
#include "transformer/gen_session.h"
#include "engine/spec_policy.h"
#include "engine/device_worker.h"
#include "kv_cache/kv_strategy.h"
#include "memory/mapped_file.h"
#include "kv_cache/kvstore.h"
#include "kv_cache/kv_quant_ops.h"
#include "core/lora.h"
#include "distributed/dist_plan.h"
#include "multimodal/vision_pipeline.h"
#include "transformer/generate.h"
#include "core/debug.h"
#include "api/debug_endpoints.h"
#include "api/req_trace.h"
#include "api/embeddings.h"
#include "api/systemone.h"
#include "api/rerank.h"
#include "api/bind_addr.h"
#include "api/kv_events.h"
#include "kv_cache/kv_records.h"
#include "api/otlp.h"
#include "api/http_request.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_blocking.h>
#include <xtc_exec.h>
#include <xtc_fs.h>
#include <xtc_future.h>
#include <xtc_dump.h>
#include <xtc_inject.h>
#include <xtc_mctx.h>
#include <xtc_net.h>
#include <xtc_pg.h>
#include <xtc_proc.h>
#include <xtc_res.h>
#include <xtc_slab.h>
#include <xtc_sync.h>
#include <xtc_tail.h>
#include <xtc_tls.h>

#include <unistd.h>
#include <pthread.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <ctype.h>
#include <errno.h>
#include <limits.h>
#include <stdint.h>
#include <stdarg.h>
#include <time.h>
#include <signal.h>
#include "core/compat.h"

/* ── Tuning constants ────────────────────────────────────────────────────── */
#define HTTP_RECV_BUF        8192       /* receive buffer per connection */
#define HTTP_MAX_PROMPT_BYTES (65536)   /* compiled prompt size cap       */
#define HTTP_PARSE_ON_POOL   (256*1024) /* parse larger chat bodies off the loop */
#define SHUTDOWN_DRAIN_NS    (30LL * 1000 * 1000 * 1000)
/* A request whose engine went DOWN waits this long for the restarted one. */
#define ENGINE_RESTART_WAIT_NS (10LL * 1000 * 1000 * 1000)
/* --isolate-engine: /ready is 503 once the engine process has sent nothing
 * this long (EngineLink.silence_ns). It sends a snapshot at least once a
 * second; the longest gap measured on a c7i.4xlarge was 1006 ms, through
 * run-time loads of SmolLM2-1.7B Q8_0 (26 s, 16-row repack) and a Q4_K MoE
 * (x8 repack), a load replayed after a crash, 3 MB prompts and four long
 * prompts at --parallel 4 (loads run on the blocking pool, not the loop
 * the snapshots come from). Ten times that leaves room for a loaded host. */
#define ENGINE_SILENCE_NS    (10LL * 1000 * 1000 * 1000)
/* --isolate-engine, Linux: an engine process still unreaped this long after
 * the server saw it stop (the end of its channel, or the silence above) is
 * ended (EngineLink.stuck_ns), unless its core is being written or it is in
 * its exit (engine_child.c's parent_keep(), asked again this often). One that
 * ends by itself is reaped 0.13 s after its channel's end with no core and
 * 1.14 to 1.27 s after it with a core or a core pipe; one that faulted with
 * the allocator's lock held never is (libxtc's crash handler allocates).
 * Measured: a stopped engine process is gone 22 s after its last message
 * (SIGKILL after SIGTERM's 2 s), one stopped in its handler 10 s after it. */
#define ENGINE_STUCK_NS      (10LL * 1000 * 1000 * 1000)
#define SHUTDOWN_FORCE_NS    (2LL * 1000 * 1000 * 1000)
/* The listener's drain of the request procs, then of the ones it had to
 * kill, ends inside xtc_app_shutdown's drain phase, so the listener returns
 * before it would be force-killed. */
#define REQUEST_DRAIN_NS     (SHUTDOWN_DRAIN_NS - SHUTDOWN_FORCE_NS)
#define REQUEST_KILL_WAIT_NS (1LL * 1000 * 1000 * 1000)
#define REQUEST_READ_GRACE_NS (500LL * 1000 * 1000)
/* xtc_pg groups (in the app registry) of the request procs: every one, and
 * those still reading their request. At shutdown the readers are killed at
 * once (nothing in flight); the rest are killed if the drain runs out. */
#define REQ_GROUP            "davros.requests"
#define REQ_GROUP_READING    "davros.requests.reading"
/* Request procs kept alive between two requests. At --max-connections the
 * listener sends one of them REQ_MSG_IDLE_CLOSE, so new clients are not held
 * in the backlog behind connections that only wait. */
#define REQ_GROUP_IDLE       "davros.requests.idle"
/* Listener -> idle request proc (engine kinds are 0x10..0x26). */
#define REQ_MSG_IDLE_CLOSE   0x30
/* Request procs streaming GET /v1/kv_events; an engine that published a
 * batch sends the group REQ_MSG_KV_EVENTS (a wake-up, no payload). */
#define REQ_GROUP_KV_EVENTS  "davros.kv_events"
#define REQ_MSG_KV_EVENTS    0x31
/* A /v1/kv_events stream sends at most this much per write, and a comment
 * line after this much silence, so a proxy does not time it out. */
#define KV_EVENTS_WRITE_MAX  (256 * 1024)
#define KV_EVENTS_PING_NS    (15LL * 1000 * 1000 * 1000)
/* Bytes of a pipelined next request a connection keeps while its current
 * reply is made; past this the connection closes after the reply. */
#define HTTP_PIPELINE_MAX    (64 * 1024)
/* GET /v1/update waits this long for the "update" server (it answers from
 * memory; the wait covers a restart). */
#define UPDATE_CALL_NS       (2LL * 1000 * 1000 * 1000)
/* POST /v1/config/defaults: saves queue behind each other in the "config"
 * server; one is a few file operations. */
#define CONFIG_CALL_NS       (10LL * 1000 * 1000 * 1000)

struct ChatOut;

/* One connection, owned by its request proc (heap: the listener allocates
 * it; the proc's at-exit hook frees it): the fd and the deadline for the
 * current read or write (refreshed before each one), then the heap objects
 * the proc holds across parks. Those are released by one xtc_scope finalizer
 * (request_release), on the normal return and after a contained fault or a
 * kill; the code that frees one early sets its slot to NULL. */
typedef struct {
    int         fd;
    ApiContext *ctx;
    int64_t     dl;
    int         finished;       /* handle_connection returned (not unwound) */
    int         tls;            /* a TLS session is attached to fd (conn_io) */
    /* HTTP/1.1 keep-alive: 1 while this connection may take another request
     * after the current one (the request asked for it, the response was
     * delimited, and --keep-alive-requests is not used up); each response's
     * Connection header says which. `served` counts requests answered;
     * `extra` holds the bytes read past the current request (the start of a
     * pipelined next one), carried to its read. */
    int         keep;
    int         served;
    char       *extra;
    size_t      extra_len;
    /* The reply in progress is a stream with Transfer-Encoding: chunked
     * (an HTTP/1.1 request on a connection kept alive): every body write is
     * a chunk (body_write), and request_main ends it with the last chunk. */
    int         chunked;
    /* The request's public id ("chatcmpl-...", "cmpl-...") once known, ""
     * before. xtc_proc_userdata() of the request proc points here, so any
     * code on the proc can name the request (req_log). */
    char        id[48];
    char        owner[65];      /* auth_request_owner: whose stored responses it may read */
    char        session_hdr[128];   /* X-Session-ID of the current request, "" when absent */
    struct xtc_mctx *mem;       /* xtc_proc_mctx: the request buffers below (req_alloc) */
    char       *recv_buf;       /* the request as read (mem) */
    char       *body;           /* a NUL-terminated copy of its body (copy_body, mem) */
    char       *out;            /* a response being written (send_owned) */
    struct ChatOut *chat;       /* a chat request's output state and job */
    /* --otlp-endpoint: a generation request's span, filled as it runs and
     * submitted by request_release (every exit, faults and kills too). */
    int         status;         /* the response's HTTP status (send_response_ex) */
    int         span_on;        /* a generation request: export its span */
    int         ollama;         /* an Ollama route (/api/...): errors are {"error": message} */
    OtlpSpan    span;
} Conn;

/* Request buffers (the request as read, its body copy) live in the request
 * proc's memory context (xtc_proc_mctx), which libxtc meters in
 * ApiContext.req_mem (XTC_RES_MEM_BYTES), resets on recovery and destroys
 * when the proc exits. Without a context they are plain heap. */
static void *req_alloc(Conn *c, size_t n) {
    return c->mem ? xtc_mctx_alloc(c->mem, n) : malloc(n);
}

static void req_free(Conn *c, void *p) {
    if (!p) return;
    if (c->mem) xtc_mctx_free(c->mem, p);
    else free(p);
}

/* An ERROR line about the request the calling proc serves: "[API] <id>: ...". */
static void req_log(const char *fmt, ...) {
    const char *id = (const char *)xtc_proc_userdata();
    char line[512];
    va_list ap;
    va_start(ap, fmt);
    vsnprintf(line, sizeof(line), fmt, ap);
    va_end(ap);
    DLOG_ERROR("[API] {}: {}", id && id[0] ? id : "request", line);
}

static int64_t io_deadline(const ApiContext *ctx) {
    return conn_deadline(ctx->server_config.client_timeout_s);
}

/* The Connection header of a delimited response: keep-alive while the
 * connection takes another request (Conn.keep), else close. */
static const char *conn_header(const Conn *c) {
    return c->keep ? "Connection: keep-alive\r\n" : "Connection: close\r\n";
}

/* conn_write_all for the response helpers: a reply that did not go out
 * whole ends the connection after it. */
static void conn_write(Conn *c, const void *buf, size_t len) {
    if (conn_write_all(c->fd, buf, len, c->dl) != 0) c->keep = 0;
}

/* Writes len bytes of a stream's body: as one chunk when the stream is
 * chunked (Conn.chunked), else as they are. Returns 0, or -1 when the
 * client is gone (the connection then closes after the reply). */
static int body_write(Conn *c, const void *buf, size_t len, int64_t dl) {
    if (len == 0) return 0;
    char size[24];
    int n = c->chunked ? snprintf(size, sizeof(size), "%zx\r\n", len) : 0;
    int rc = (n > 0 ? conn_write_all(c->fd, size, (size_t)n, dl) : 0) == 0 &&
             conn_write_all(c->fd, buf, len, dl) == 0 &&
             (!c->chunked || conn_write_all(c->fd, "\r\n", 2, dl) == 0) ? 0 : -1;
    if (rc != 0) c->keep = 0;
    return rc;
}

/* Keeps the bytes past the current request (the start of a pipelined next
 * one) for the next read. More than HTTP_PIPELINE_MAX ends the connection
 * after this reply instead. */
static void keep_extra(Conn *c, const char *p, size_t n) {
    if (n == 0) return;
    if (c->extra_len + n > HTTP_PIPELINE_MAX) { c->keep = 0; return; }
    char *nb = (char *)realloc(c->extra, c->extra_len + n);
    if (!nb) { c->keep = 0; return; }
    memcpy(nb + c->extra_len, p, n);
    c->extra = nb;
    c->extra_len += n;
}

/* ── Request ids ─────────────────────────────────────────────────────────── */

/* A request's id: 128 bits from the OS random source as 32 hex digits
 * (cap >= 33). A stored /v1/responses conversation is read back by its id
 * alone, so the id must not be guessable from another client's (it was the
 * time and a counter). Returns 0, or -1 when the source cannot be read. */
static int make_id(char *buf, size_t cap) {
    unsigned char r[16];
    if (cap < 2 * sizeof(r) + 1 || tn_os_random(r, sizeof(r)) != 0) return -1;
    for (size_t i = 0; i < sizeof(r); i++) snprintf(buf + 2 * i, 3, "%02x", r[i]);
    return 0;
}

/* ── HTTP response helpers ───────────────────────────────────────────────── */

/* extra_headers, if non-NULL, must already be "\r\n"-terminated per line
 * (e.g. from cors_format_headers()) and is spliced in ahead of the blank
 * line that ends the header block. */
static void send_response_ex(Conn *c, int status, const char *content_type,
                             const char *body, int streaming,
                             const char *extra_headers) {
    char hdr[1024];
    if (!c->status) c->status = status;
    size_t body_len = body ? strlen(body) : 0;
    const char *extra = extra_headers ? extra_headers : "";
    int n;
    if (streaming) {
        /* A stream's length is not known up front: on a connection kept
         * alive its body is chunked (RFC 9112 §7.1), so the client finds
         * its end and may send the next request; otherwise the connection
         * closes when done and EOF delimits the body (RFC 7230 §3.3.3 case
         * 7; an HTTP/1.0 client cannot read chunks). */
        c->chunked = c->keep;
        n = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 %d OK\r\n"
            "Content-Type: %s\r\n"
            "Cache-Control: no-cache\r\n"
            "%s%s"
            "%s"
            "\r\n", status, content_type, c->chunked ? "Transfer-Encoding: chunked\r\n" : "",
            conn_header(c), extra);
    } else {
        n = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 %d OK\r\n"
            "Content-Type: %s\r\n"
            "Content-Length: %zu\r\n"
            "%s"
            "%s"
            "\r\n", status, content_type, body_len, conn_header(c), extra);
    }
    c->dl = io_deadline(c->ctx);
    if (n > 0) conn_write(c, hdr, (size_t)n);
    if (body && !streaming) conn_write(c, body, body_len);
}

/* Error type for a message: a restart of the engine is retryable, and says
 * so in a field clients can test instead of parsing the text (P3). */
static const char *error_type(const char *msg, int *retryable) {
    *retryable = msg && strstr(msg, "retry the request") != NULL;
    if (*retryable && (strstr(msg, "--grammar-memory-mb") || strstr(msg, "--max-queued-tokens")))
        return "rate_limit_error";
    return *retryable ? "engine_restarted" : "server_error";
}

/* send_error_ex with a 503's Retry-After of retry_s seconds (1 when < 1). */
static void send_error_retry(Conn *c, int status, const char *msg, const char *extra_headers,
                             int retry_s) {
    char body[640];
    if (!c->status) c->status = status;
    int retryable;
    const char *type = error_type(msg, &retryable);
    /* OpenAI's and vLLM's type for a request the client must change. */
    if (status >= 400 && status < 500 && status != 429 && !retryable) type = "invalid_request_error";
    /* The message may quote the request (a tool name): escaped, not pasted. */
    JsonBuf jm;
    jb_init(&jm);
    jb_str(&jm, msg);
    char *qmsg = jb_finish(&jm);
    if (c->ollama)   /* Ollama's error shape (docs/api/errors.mdx) */
        snprintf(body, sizeof(body), "{\"error\":%s}", qmsg ? qmsg : "\"error\"");
    else
        snprintf(body, sizeof(body),
                 "{\"error\":{\"message\":%s,\"type\":\"%s\"%s}}", qmsg ? qmsg : "\"error\"", type,
                 retryable ? ",\"retryable\":true" : "");
    free(qmsg);
    const char *extra = extra_headers ? extra_headers : "";
    char retry[40] = "";
    if (status == 503)   /* restart, shutdown, a full prompt backlog: retryable */
        snprintf(retry, sizeof(retry), "Retry-After: %d\r\n", retry_s > 1 ? retry_s : 1);
    char hdr[1024];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d Error\r\n"
        "Content-Type: application/json\r\n"
        "Content-Length: %zu\r\n"
        "%s%s%s"
        "\r\n", status, strlen(body), conn_header(c), retry, extra);
    c->dl = io_deadline(c->ctx);
    if (n > 0) {
        conn_write(c, hdr, (size_t)n);
        conn_write(c, body, strlen(body));
    }
}

static void send_error_ex(Conn *c, int status, const char *msg, const char *extra_headers) {
    send_error_retry(c, status, msg, extra_headers, 1);
}

static void send_error(Conn *c, int status, const char *msg) {
    send_error_ex(c, status, msg, NULL);
}

static void send_json_heap(Conn *c, int status, char *body, const char *extra_headers) {
    if (!body) { send_error_ex(c, 500, "OOM", extra_headers); return; }
    c->out = body;                  /* the writes below park; see Conn */
    if (status == 200) send_response_ex(c, 200, "application/json", body, 0, extra_headers);
    else {
        char hdr[1024];
        if (!c->status) c->status = status;
        int n = snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 %d Error\r\nContent-Type: application/json\r\n"
            "Content-Length: %zu\r\n%s%s\r\n",
            status, strlen(body), conn_header(c), extra_headers ? extra_headers : "");
        c->dl = io_deadline(c->ctx);
        if (n > 0) conn_write(c, hdr, (size_t)n);
        conn_write(c, body, strlen(body));
    }
    c->out = NULL;
    free(body);
}

/* An SSE error event, for failures after the event-stream headers went out. */
static void send_sse_error(Conn *c, const char *why) {
    int retryable;
    const char *type = error_type(why, &retryable);
    JsonBuf jb;   /* the message may quote the request: escaped */
    jb_init(&jb);
    jb_raw(&jb, "data: {\"error\":{\"message\":"); jb_str(&jb, why);
    jb_raw(&jb, ",\"type\":"); jb_str(&jb, type);
    jb_raw(&jb, retryable ? ",\"retryable\":true}}\n\n" : "}}\n\n");
    char *ev = jb_finish(&jb);
    if (ev) (void)body_write(c, ev, strlen(ev), io_deadline(c->ctx));
    free(ev);
}

/* ── Blocking-pool helpers (file / network side work off the loop) ──────── */

typedef struct { const ApiContext *ctx; const char *body; int status; char *json; int force; } PoolCall;

static int pool_watermark(void *arg) {
    PoolCall *p = (PoolCall *)arg;
    p->json = api_watermark_detect(p->ctx, p->body, &p->status);
    return 0;
}

static int pool_tokenize(void *arg) {
    PoolCall *p = (PoolCall *)arg;
    p->json = p->force ? api_detokenize(p->ctx, p->body, &p->status)
                       : api_tokenize(p->ctx, p->body, &p->status);
    return 0;
}

/* Runs fn on the blocking pool inside the request window (rt_stats.h:
 * at most DAVROS_POOL_WINDOW in flight). Returns 0, or -1 when fn did not
 * run: no credit within 10 s, or the pool refused it (65 536 calls queued,
 * no thread); the caller answers 503. 2026-11-11: fn ran on the fiber
 * instead, which put tokenization and file I/O on the loop exactly when it
 * was most loaded. */
static int run_on_pool(int (*fn)(void *), void *arg) {
    int r = 0;
    return davros_blocking_run(fn, arg, &r) == XTC_OK ? 0 : -1;   /* records the queue wait */
}

static int pool_busy(Conn *c, const char *extra_headers) {
    send_error_ex(c, 503, "Server busy; retry the request", extra_headers);
    return 503;
}

/* ── Route handlers ──────────────────────────────────────────────────────── */

/* 2026-10-18: previously a hardcoded {"id":"local-adaptive-engine"} with no
 * "vision" flag, so the web UI's image-upload control (gated on
 * modelInfo.vision) could never appear even with --vision/--proj set. */
static void handle_get_models(Conn *c, ApiContext *ctx, const char *extra_headers) {
    send_json_heap(c, 200, api_models_json(ctx), extra_headers);
}

static void handle_get_config(Conn *c, ApiContext *ctx, const char *extra_headers) {
    send_json_heap(c, 200, api_config_json(ctx), extra_headers);
}

/* "engine" in the app registry (engine_lookup). */
static xtc_pid_t engine_pid(ApiContext *ctx) {
    return engine_lookup(&ctx->engine);
}

/* --engines N: an engine beside ctx->engine, with everything a batch core
 * needs of its own. The model's weights and tokenizer are shared. */
typedef struct ApiEngine {
    EngineShared sh;
    char         name[24];     /* "engine<k>", its registry name */
    char         dev[24];      /* "cpu<k>", its device thread */
    RunState     slot0;
    int          slot0_ok;
    PrefixCache  cache;
    PromptStore  store;
    ThreadPool  *tp;
    int          kid;          /* its index among the app's children */
} ApiEngine;

/* The server of --isolate-engine: its engines run in the engine process. */
static int isolated_parent(const ApiContext *ctx) {
    return ctx->server_config.isolate_engine && !engine_child_is();
}

/* GET /v1/prompt_cache's body. Under --isolate-engine the caches and the
 * disk store are the engine process's, so the counters are asked of it;
 * while none is up, the server's own (empty) ones, as /metrics does. */
static char *prompt_cache_json(ApiContext *ctx) {
    char *j = isolated_parent(ctx)
            ? engine_link_text(&ctx->elink, EP_TEXT_PROMPT_CACHE, 2000LL * 1000 * 1000) : NULL;
    return j ? j : api_prompt_cache_json(ctx);
}

/* GET /v1/prompt_cache — Phase 26 store stats (informational counters). */
static void handle_prompt_cache_stats(Conn *c, ApiContext *ctx, const char *extra_headers) {
    send_json_heap(c, 200, prompt_cache_json(ctx), extra_headers);
}

/* The engine runs batched jobs: it has a batch core, here or (under
 * --isolate-engine) in the engine process, whose hello says so of engine
 * 0. */
static int engine_batched(const EngineShared *sh) {
    if (sh->core) return 1;
    /* A served model's engine always has a core (served_model_load). */
    if (sh->link && sh->link_index >= EP_FIRST_SERVED) return 1;
    return sh->link && atomic_load(&sh->link->have_hello) && sh->link->hello.has_core;
}

/* Engines serving requests: 1 + the extra ones. */
static int engines_n(const ApiContext *ctx) {
    return ctx->xeng ? ctx->n_engines : 1;
}

/* Engine k (0 = ctx->engine). */
static EngineShared *engine_at(ApiContext *ctx, int k) {
    return k == 0 ? &ctx->engine : &ctx->xeng[k - 1].sh;
}

int api_engines_count(const ApiContext *ctx) { return engines_n(ctx); }
EngineShared *api_engine_at(ApiContext *ctx, int k) { return engine_at(ctx, k); }

/* The prefix key's length in bytes when there are no chat messages
 * (/v1/completions, a model without a chat template): a rendered prompt
 * starts with the system prompt and the first turn, which every later turn
 * of the conversation repeats. */
#define ENGINE_PREFIX_KEY_BYTES 512

/* The engine among n whose cache most likely holds the job's prefix: the
 * one its first user message hashes to (or the first bytes of its prompt
 * when there are no messages), so every turn of a conversation lands on
 * one engine. */
static int engine_by_prefix(const EngineJob *job, int n) {
    /* A session_id names the conversation outright: every turn of it goes
     * to one engine, even when its first message changes (a summarized
     * history). */
    if (job->gp.session_id)
        return (int)(rng_seed_from_string(job->gp.session_id) % (unsigned long long)n);
    for (int i = 0; i < job->gp.n_messages && job->gp.contents; i++)
        if (job->gp.roles && strcmp(job->gp.roles[i], "user") == 0)
            return (int)(rng_seed_from_string(job->gp.contents[i]) % (unsigned long long)n);
    unsigned long long h = 1469598103934665603ULL;   /* FNV-1a */
    for (int i = 0; job->prompt && job->prompt[i] && i < ENGINE_PREFIX_KEY_BYTES; i++)
        h = (h ^ (unsigned char)job->prompt[i]) * 1099511628211ULL;
    return (int)(h % (unsigned long long)n);
}

/*
 * The engine a job goes to, as an index for engine_at(). Every admission
 * asks this, and the job's cancels and restart waits follow its answer, so
 * a different policy (per model, per load) goes here. Exclusive jobs
 * (best-of, tree search, images, embeddings) use the server's own run
 * state, so they run on engine 0. A batched one goes to the engine its
 * prefix hashes to while that engine has slots for its `units` choices;
 * otherwise to the engine where it would start soonest for its "priority"
 * (engine_route_pick), since a cache hit is worth less than a 429 or a
 * wait in one queue while another engine could run it. The units count as
 * that engine's load in the priority's bucket until engine_unroute() gives
 * them back; *units is set to 0 when nothing was charged (one engine, an
 * exclusive job).
 */
static int engine_for_job(ApiContext *ctx, const EngineJob *job, int *units) {
    int n = engines_n(ctx);
    if (n == 1 || job->kind != ENGINE_JOB_BATCHED) { *units = 0; return 0; }
    int load[DAVROS_ENGINES_MAX][ENGINE_ROUTE_BUCKETS], cap[DAVROS_ENGINES_MAX];
    for (int k = 0; k < n; k++) {
        cap[k] = engine_at(ctx, k)->capacity;
        for (int j = 0; j < ENGINE_ROUTE_BUCKETS; j++) load[k][j] = atomic_load(&ctx->engine_load[k][j]);
    }
    int h = engine_by_prefix(job, n), b = engine_route_bucket(job->priority);
    int k = engine_route_pick(n, (const int (*)[ENGINE_ROUTE_BUCKETS])load, cap, h, b, *units);
    /* --log-level debug: what the router saw for each engine (units charged,
     * units of this priority or more urgent, slots), to diagnose a pick. */
    if (davros_log_level() <= XTC_LOG_DEBUG) {
        char seen[DAVROS_ENGINES_MAX * 16];
        size_t off = 0;
        for (int e = 0; e < n && off < sizeof(seen); e++) {
            int all = 0, ahead = 0;
            for (int j = 0; j < ENGINE_ROUTE_BUCKETS; j++) {
                all += load[e][j];
                if (j <= b) ahead += load[e][j];
            }
            off += (size_t)snprintf(seen + off, sizeof(seen) - off, " %d/%d/%d",
                                    all, ahead, cap[e]);
        }
        DLOG_DEBUG("[route] {} priority {} -> engine {} (hashed {}; load/ahead/slots:{})",
                   job->public_id, job->priority, k, h, seen);
    }
    if (k != h) xtc_counter_inc(ctx->eng_moved);
    atomic_fetch_add(&ctx->engine_load[k][b], *units);
    xtc_counter_inc(ctx->eng_routed[k]);
    return k;
}

/* Gives back the units engine_for_job() charged to engine k for a job of
 * that priority. */
static void engine_unroute(ApiContext *ctx, int k, int priority, int units) {
    if (units > 0) atomic_fetch_sub(&ctx->engine_load[k][engine_route_bucket(priority)], units);
}

/* The engine's position in app_thread_main's child array. */
#define KID_ENGINE 0

/* Engine restarts, as the app's supervisor counts them. */
static int engine_restarts(const ApiContext *ctx) {
    int n = 0, total = 0;
    if (!ctx->app) return 0;
    (void)xtc_sup_child_restarts(xtc_app_supervisor(ctx->app), KID_ENGINE, &total);
    for (int k = 1; ctx->xeng && !isolated_parent(ctx) && k < ctx->n_engines; k++) {
        n = 0;
        (void)xtc_sup_child_restarts(xtc_app_supervisor(ctx->app), ctx->xeng[k - 1].kid, &n);
        total += n;
    }
    /* --isolate-engine: the link's own restarts above, then each engine
     * process's restarts of its engine procs, and the processes' deaths. */
    if (isolated_parent(ctx)) {
        EpSnapshot snap;
        if (engine_link_snapshot((EngineLink *)&ctx->elink, &snap) == 0) total += snap.restarts;
        total += atomic_load(&ctx->elink.child_deaths);
    }
    return total;
}


/* POST /v1/prompt_cache/clear — drops every snapshot and the live prefix
 * record. The engine does it only when no generation holds or waits for it
 * (429 otherwise, same as a second chat request). With --engines N every
 * idle engine clears; the reply is 429 (or 503) if any one could not. */
static int handle_prompt_cache_clear(Conn *c, ApiContext *ctx, const char *extra_headers) {
    int ok = 1;
    for (int k = 0; k < engines_n(ctx); k++) {
        int r = engine_call(engine_at(ctx, k), ENGINE_CLEAR_CACHES, NULL, 5LL * 1000 * 1000 * 1000);
        if (r != 1 && ok >= 0) ok = r;
    }
    if (ok != 1) {
        send_error_ex(c, ok < 0 ? 503 : 429, ok < 0 ? "Engine unavailable" : "A generation is in flight",
                      extra_headers);
        return ok < 0 ? 503 : 429;
    }
    send_json_heap(c, 200, prompt_cache_json(ctx), extra_headers);
    return 200;
}

/* The copy is c->body until free_body (or the request proc's exit). */
static char *copy_body(Conn *c, const char *body_start, size_t body_len) {
    char *body = (char *)req_alloc(c, body_len + 1);
    if (!body) return NULL;
    memcpy(body, body_start, body_len);
    body[body_len] = '\0';
    req_free(c, c->body);
    c->body = body;
    return body;
}

static void free_body(Conn *c) {
    req_free(c, c->body);
    c->body = NULL;
}

/* POST /tokenize (detok = 0) and /detokenize (detok = 1): tokenizer work on
 * the blocking pool, like watermark detection. */
static int handle_tokenize(Conn *c, const char *body_start, size_t body_len, ApiContext *ctx,
                           const char *extra_headers, int detok) {
    char *body = copy_body(c, body_start, body_len);
    if (!body) { send_error_ex(c, 500, "OOM", extra_headers); return 500; }
    PoolCall pc = { ctx, body, 500, NULL, detok };
    int busy = run_on_pool(pool_tokenize, &pc);
    free_body(c);
    if (busy) return pool_busy(c, extra_headers);
    send_json_heap(c, pc.status, pc.json, extra_headers);
    return pc.status;
}

/* POST /v1/lora/load (unload = 0) and /v1/lora/unload: a load reads the
 * file on the blocking pool; an unload only unlinks (libxtc's rcu
 * reclaimer frees the weights). */
static int pool_lora(void *arg) {
    PoolCall *p = (PoolCall *)arg;
    ApiContext *ctx = (ApiContext *)p->ctx;
    p->json = p->force ? api_lora_unload(ctx, p->body, &p->status) : api_lora_load(ctx, p->body, &p->status);
    return 0;
}

static int handle_lora(Conn *c, const char *body_start, size_t body_len, ApiContext *ctx,
                       const char *extra_headers, int unload) {
    char *body = copy_body(c, body_start, body_len);
    if (!body) { send_error_ex(c, 500, "OOM", extra_headers); return 500; }
    PoolCall pc = { ctx, body, 500, NULL, unload };
    int busy = unload ? (pool_lora(&pc), 0) : run_on_pool(pool_lora, &pc);
    /* --isolate-engine: the engine process follows the server's registry. */
    int follow = pc.status;
    if (!busy && isolated_parent(ctx))
        follow = api_lora_engine_follow(ctx, body, !unload, pc.status);
    char hdrs[640];   /* the caller's 512 plus the Retry-After line */
    if (follow == 503 && pc.status == 200) {
        /* No engine process answered: one is starting, and a retry finds it. */
        free(pc.json);
        pc.status = 503;
        pc.json = strdup("{\"error\":{\"message\":\"The engine is restarting; retry the "
                         "request\",\"type\":\"engine_restarted\",\"retryable\":true}}");
        snprintf(hdrs, sizeof(hdrs), "%sRetry-After: 1\r\n", extra_headers ? extra_headers : "");
        extra_headers = hdrs;
    } else if (follow != pc.status) {
        free(pc.json);
        pc.status = 500;
        pc.json = strdup("{\"error\":{\"message\":\"the engine process could not load the "
                         "adapter (see the server log)\",\"type\":\"server_error\"}}");
    }
    free_body(c);
    if (busy) return pool_busy(c, extra_headers);
    send_json_heap(c, pc.status, pc.json, extra_headers);
    return pc.status;
}

/* POST /v1/models/load (unload = 0) and /v1/models/unload: both on the
 * blocking pool (a load maps and reads a model; an unload's reclaim waits
 * for an RCU grace period). Without models serving, 404. */
static int pool_models(void *arg) {
    PoolCall *p = (PoolCall *)arg;
    ApiContext *ctx = (ApiContext *)p->ctx;
    if (xtc_gate_enter(ctx->models_gate) != XTC_OK) {   /* the server is stopping */
        p->status = 503;
        p->json = strdup("{\"error\":{\"message\":\"Server is shutting down\",\"type\":\"server_error\"}}");
        return 0;
    }
    p->json = p->force ? api_models_unload(ctx, p->body, &p->status) : api_models_load(ctx, p->body, &p->status);
    (void)xtc_gate_leave(ctx->models_gate);
    return 0;
}

static int handle_models(Conn *c, const char *body_start, size_t body_len, ApiContext *ctx,
                         const char *extra_headers, int unload) {
    if (!ctx->models_on) {
        send_error_ex(c, 404, "This server serves one model (start it with --serve-model or --models-dir)",
                      extra_headers);
        return 404;
    }
    char *body = copy_body(c, body_start, body_len);
    if (!body) { send_error_ex(c, 500, "OOM", extra_headers); return 500; }
    PoolCall pc = { ctx, body, 500, NULL, unload };
    int busy = run_on_pool(pool_models, &pc);
    free_body(c);
    if (busy) return pool_busy(c, extra_headers);
    /* A 503 (an unloaded model's device memory not back yet) says when to
     * retry, as every other davros 503 does. */
    char hdrs[640];   /* the caller's 512 plus the Retry-After line */
    if (pc.status == 503) {
        snprintf(hdrs, sizeof(hdrs), "%sRetry-After: %d\r\n", extra_headers ? extra_headers : "",
                 SERVED_RETRY_AFTER_S);
        extra_headers = hdrs;
    }
    send_json_heap(c, pc.status, pc.json, extra_headers);
    return pc.status;
}

static int handle_watermark_detect(Conn *c, const char *body_start, size_t body_len,
                                   ApiContext *ctx, const char *extra_headers) {
    char *body = copy_body(c, body_start, body_len);
    if (!body) { send_error_ex(c, 500, "OOM", extra_headers); return 500; }
    PoolCall pc = { ctx, body, 500, NULL, 0 };
    int busy = run_on_pool(pool_watermark, &pc);   /* tokenizes the text: CPU work off the loop */
    free_body(c);
    if (busy) return pool_busy(c, extra_headers);
    send_json_heap(c, pc.status, pc.json, extra_headers);
    return pc.status;
}

/* Phase 40.3: save a server default to the config file: an xtc_svr_call to
 * the "config" server, which runs the file I/O on the pool, one save at a time. */
static int handle_config_save(Conn *c, const char *body_start, size_t body_len,
                              const char *content_type, const char *origin, const char *host,
                              ApiContext *ctx, const char *extra_headers) {
    if (!api_config_write_allowed(content_type, origin, host, &ctx->server_config.cors)) {
        send_error_ex(c, 403, "Cross-site request refused (send Content-Type: application/json "
                              "from the server's own origin)", extra_headers);
        return 403;
    }
    char *body = copy_body(c, body_start, body_len);
    if (!body) { send_error_ex(c, 500, "OOM", extra_headers); return 500; }
    int status = 500;
    char *json = atomic_load(&ctx->services_up)   /* the subtree is down: no 10 s wait */
                 ? config_writer_save(&ctx->config_writer, body, CONFIG_CALL_NS, &status) : NULL;
    free_body(c);
    if (!json) {
        send_error_ex(c, 503, "Config writer unavailable; retry the request", extra_headers);
        return 503;
    }
    send_json_heap(c, status, json, extra_headers);
    return status;
}

/* GET /v1/update, POST /v1/update/check: an xtc_svr_call to the "update"
 * server, which answers from its last result; a check runs off the loop. */
static void handle_update(Conn *c, ApiContext *ctx, int force, const char *extra_headers) {
    UpdateInfo ui;
    UpdateOptions uo;
    int checking = 0;
    if (!atomic_load(&ctx->services_up) ||
        update_svr_get(&ctx->update, force, UPDATE_CALL_NS, &ui, &uo, &checking) != 0) {
        send_error_ex(c, 503, "Update checker unavailable; retry the request", extra_headers);
        return;
    }
    send_json_heap(c, 200, api_update_render(&ui, &uo, checking), extra_headers);
}

static void handle_health(Conn *c, const char *extra_headers) {
    send_response_ex(c, 200, "application/json", "{\"status\":\"ok\"}", 0, extra_headers);
}

/* /metrics and /v1/config totals over the engines of --engines N. */
typedef struct {
    int       slots, in_use, waiting, pressure_drops;
    long long kv_committed, preemptions, spec_proposed, spec_accepted, queued_tokens;
    long long demotes, demotes_abandoned, demotes_wasted, demotes_refused, demotes_lost;
    long long admit_waits;
    long long kv_waits, kv_peak;   /* --engines N: the sums; each engine's own peak */
} EngineTotals;

static EngineTotals engine_totals(ApiContext *ctx) {
    EngineTotals t;
    memset(&t, 0, sizeof(t));
    for (int k = 0; k < engines_n(ctx); k++) {
        EngineShared *sh = engine_at(ctx, k);
        t.in_use += atomic_load(&sh->in_use);
        t.waiting += atomic_load(&sh->waiting);
        t.queued_tokens += atomic_load(&sh->queued_tokens);
        t.pressure_drops += atomic_load(&sh->pressure_drops);
        t.admit_waits += atomic_load(&sh->admit_waits);
        t.kv_committed += (long long)atomic_load(&sh->kv_committed);
        EpEngineSnap ec;   /* the core's counters, in process or from the child */
        engine_counters(sh, &ec);
        t.preemptions += ec.preemptions;
        t.kv_waits += ec.kv_waits;
        t.kv_peak += ec.kv_peak;
        t.demotes += ec.demotes[0];
        t.demotes_abandoned += ec.demotes[1];
        t.demotes_lost += ec.demotes[2];
        t.demotes_wasted += ec.demotes[3];
        t.demotes_refused += ec.demotes[4];
        t.spec_proposed += ec.spec_proposed;
        t.spec_accepted += ec.spec_accepted;
    }
    long long sp, sa;
    served_models_spec(ctx, &sp, &sa);
    t.spec_proposed += sp;
    t.spec_accepted += sa;
    t.slots = (ctx->parallel_slots > 0 ? ctx->parallel_slots : 1) * engines_n(ctx);
    return t;
}

/* --engines N's families in libxtc's registry (ApiContext.eng_fam), made
 * with a child per engine; engine k's child is labelled engine="k". */
static void engines_metrics_create(ApiContext *ctx) {
    static const char *const fam[4][2] = {
        { "davros_engine_slots_busy", "Generation slots in use, per engine (--engines)." },
        { "davros_engine_queue_waiting", "Chat requests waiting for a slot, per engine." },
        { "davros_engine_kv_tokens", "KV positions held by the engine's slots." },
        { "davros_engine_routed_total", "Requests the router sent to the engine." },
    };
    static const char *const label = "engine";
    for (int f = 0; f < 4; f++) {
        xtc_metric_family_opts_t o = XTC_METRIC_FAMILY_OPTS_INIT;
        o.kind = f == 3 ? XTC_METRIC_COUNTER : XTC_METRIC_GAUGE;
        o.name = fam[f][0];
        o.help = fam[f][1];
        o.label_names = &label;
        o.n_labels = 1;
        o.max_children = DAVROS_ENGINES_MAX;
        if (xtc_metric_family_create(&o, &ctx->eng_fam[f]) != XTC_OK) ctx->eng_fam[f] = NULL;
        for (int k = 0; ctx->eng_fam[f] && k < ctx->n_engines; k++) {
            char v[12];
            snprintf(v, sizeof(v), "%d", k);
            const char *vp = v;
            if (f == 3) (void)xtc_metric_family_counter(ctx->eng_fam[f], &vp, &ctx->eng_routed[k]);
            else (void)xtc_metric_family_gauge(ctx->eng_fam[f], &vp, &ctx->eng_gauge[f][k]);
        }
    }
    if (xtc_counter_create("davros_engine_moved_total", &ctx->eng_moved) == XTC_OK &&
        xtc_metrics_set_help(ctx->eng_moved, "Requests routed away from the engine their prefix "
                                             "hashes to, because it was full.") != XTC_OK) {
        xtc_counter_destroy(ctx->eng_moved);
        ctx->eng_moved = NULL;
    }
}

static void engines_metrics_destroy(ApiContext *ctx) {
    for (int f = 0; f < 4; f++) {
        xtc_metric_family_destroy(ctx->eng_fam[f]);   /* and its children */
        ctx->eng_fam[f] = NULL;
    }
    memset(ctx->eng_gauge, 0, sizeof(ctx->eng_gauge));
    memset(ctx->eng_routed, 0, sizeof(ctx->eng_routed));
    xtc_counter_destroy(ctx->eng_moved);
    ctx->eng_moved = NULL;
}

/* Before a scrape: each engine's gauges from its live counts. */
static void engines_metrics_set(ApiContext *ctx) {
    for (int k = 0; k < engines_n(ctx); k++) {
        EngineShared *sh = engine_at(ctx, k);
        xtc_gauge_set(ctx->eng_gauge[0][k], atomic_load(&sh->in_use));
        xtc_gauge_set(ctx->eng_gauge[1][k], atomic_load(&sh->waiting));
        xtc_gauge_set(ctx->eng_gauge[2][k], (int64_t)atomic_load(&sh->kv_committed));
    }
}

/* Whether every engine accepts work: not draining, hung or restarting. */
static int engines_ready(ApiContext *ctx) {
    int up = atomic_load(&ctx->running);
    for (int k = 0; k < engines_n(ctx) && up; k++) {
        EngineShared *sh = engine_at(ctx, k);
        up = !atomic_load(&sh->shutdown) && !atomic_load(&sh->hung) &&
             !xtc_pid_is_none(engine_lookup(sh)) && !atomic_load(&sh->recovering);
    }
    return up;
}

/* GET /ready — 200 while the engine accepts work; 503 while it restarts or
 * the server drains (P3), and under --isolate-engine from the end of the
 * engine process's channel (a crash: before its core and its reaping) or
 * while it is silent (stopped, or dying with no such notice). /health
 * stays the liveness check. */
static int handle_ready(Conn *c, ApiContext *ctx, const char *extra_headers) {
    int up = engines_ready(ctx) &&
             !(isolated_parent(ctx) && atomic_load(&ctx->elink.child_silent));
    if (up) {
        send_response_ex(c, 200, "application/json", "{\"status\":\"ready\"}", 0, extra_headers);
        return 200;
    }
    send_error_ex(c, 503, "Engine not ready", extra_headers);
    return 503;
}

/* GET /v1/responses/{id}: a stored response (OpenAI's "store", the
 * default), as it finished; 404 for an unknown id, one dropped from the
 * store, or one stored under another API key (one answer for all three). */
static int handle_get_response(Conn *c, const char *id, const char *extra_headers) {
    char *json = id[0] ? resp_store_get_response(id, c->owner) : NULL;
    if (!json) {
        char err[160];
        snprintf(err, sizeof(err), "response %.64s was not found (davros keeps the last %d stored responses)", id,
                 RESP_STORE_MAX);
        send_error_ex(c, 404, err, extra_headers);
        return 404;
    }
    send_json_heap(c, 200, json, extra_headers);
    return 200;
}

/* GET /load[?max_waiting=N] — for a load balancer: what the engine runs and
 * holds, 200 while a new request would start soon and 503 when it would
 * not (the engine is not ready, more than N requests wait (default: the
 * --parallel slots), or the queue is full, so a request would get 429).
 * The status and these counts are --model's engines'; served models'
 * engines are summed apart (models_running, models_waiting), since a
 * request for one does not wait on --model's. Open like /health and
 * /ready. */
static int handle_load(Conn *c, ApiContext *ctx, const char *query, const char *extra_headers) {
    EngineShared *sh = &ctx->engine;
    EngineTotals et = engine_totals(ctx);   /* --engines N: every engine's */
    int slots = et.slots;
    int running = et.in_use, waiting = et.waiting;
    /* --isolate-engine: the pool is the running engine process's, which
     * sized it at its start (a restarted one sizes its own). */
    long long kv_used = et.kv_committed, kv_budget = engines_n(ctx) *
        (isolated_parent(ctx) ? atomic_load(&ctx->elink.child_kv_budget) : ctx->parallel_kv_budget);
    int max_waiting = slots;
    const char *q = query ? strstr(query, "max_waiting=") : NULL;
    if (q) max_waiting = atoi(q + 12);
    int ready = engines_ready(ctx);
    int full = running >= slots && waiting >= sh->max_waiting * engines_n(ctx);
    const char *status = !ready ? "unavailable" : (waiting > max_waiting || full) ? "busy" : "ok";
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"status\":"); jb_str(&jb, status);
    jb_raw(&jb, ",\"running\":"); jb_int(&jb, running);
    jb_raw(&jb, ",\"waiting\":"); jb_int(&jb, waiting);
    jb_raw(&jb, ",\"slots\":"); jb_int(&jb, slots);
    jb_raw(&jb, ",\"queue_size\":"); jb_int(&jb, sh->max_waiting * engines_n(ctx));
    jb_raw(&jb, ",\"max_waiting\":"); jb_int(&jb, max_waiting);
    jb_raw(&jb, ",\"kv_used_tokens\":"); jb_int(&jb, kv_used);
    /* The peak is the batch core's own; a scrape between two of its notes
     * may hold a newer current value: never less than that. */
    jb_raw(&jb, ",\"kv_used_tokens_peak\":");
    jb_int(&jb, et.kv_peak > kv_used ? et.kv_peak : kv_used);
    jb_raw(&jb, ",\"kv_admission_waits\":"); jb_int(&jb, et.kv_waits);
    jb_raw(&jb, ",\"kv_budget_tokens\":"); jb_int(&jb, kv_budget);
    jb_raw(&jb, ",\"kv_use\":"); jb_num(&jb, kv_budget > 0 ? (double)kv_used / (double)kv_budget : 0.0);
    if (ctx->models_on) {
        int mr = 0, mw = 0;
        served_models_load(ctx, &mr, &mw);
        jb_raw(&jb, ",\"models_running\":"); jb_int(&jb, mr);
        jb_raw(&jb, ",\"models_waiting\":"); jb_int(&jb, mw);
    }
    jb_raw(&jb, "}");
    int code = strcmp(status, "ok") == 0 ? 200 : 503;
    send_json_heap(c, code, jb_finish(&jb), extra_headers);
    return code;
}

/* /metrics: each device thread's busy time, jobs and idle-with-work time
 * (device_worker_busy): divided by wall time, the share of time the device
 * ran a job. cpu0 runs exclusive jobs and a CPU batch core; gpu<k>, when
 * there is one, the batch core of a model whose last part is on a GPU;
 * cpu<k> engine k's device thread under --engines N. */
static void device_threads_mirror(ApiContext *ctx) {
    MetricsState *m = &ctx->metrics;
    for (int d = 0; d < ENGINE_MAX_DEVICES + engines_n(ctx) - 1; d++) {
        char name[24];
        DeviceWorker *dw = NULL;
        long long idle = 0;
        if (d < ENGINE_MAX_DEVICES) {
            if (d > 0 && !ctx->engine.device[d]) continue;
            snprintf(name, sizeof(name), d ? "gpu%d" : "cpu0", d - 1);
            dw = ctx->engine.device[d];
            idle = atomic_load(&ctx->engine.idle_with_work_ns[d]);
        } else {
            ApiEngine *x = &ctx->xeng[d - ENGINE_MAX_DEVICES];
            snprintf(name, sizeof(name), "%s", x->dev);
            dw = x->sh.device[0];
            idle = atomic_load(&x->sh.idle_with_work_ns[0]);
        }
        int64_t busy_ns = 0, jobs = 0;
        device_worker_busy(dw, &busy_ns, &jobs);
        /* A MoE split's host experts run on the GPU's device thread and
         * the SIMD pool, so they count as cpu0's busy time too. */
        if (d == 0 && ctx->moe_split_n > 0) busy_ns += atomic_load(&ctx->moe_split.busy_ns);
        const char *lv[1] = { name };
        metrics_mirror(m, MX_DEVICE_BUSY, lv, busy_ns);
        metrics_mirror(m, MX_DEVICE_JOBS, lv, jobs);
        metrics_mirror(m, MX_DEVICE_IDLE_WITH_WORK, lv, idle);
    }
}

/* /metrics: the SIMD pools' dispatch and barrier time, summed over every
 * engine's pool, where a CPU part runs. */
static void simd_pools_mirror(ApiContext *ctx) {
    long long pool_ns = 0, pool_barrier_ns = 0, pool_n = 0;
    for (int e = 0; e < engines_n(ctx); e++) {
        long long a = 0, b = 0, d = 0;
        threadpool_load(e == 0 ? ctx->engine.tp : ctx->xeng[e - 1].tp, &a, &b, &d);
        if (e == 0 && ctx->engine0_tp) {   /* batched work; exclusive jobs ran on ctx->tp */
            long long a0 = 0, b0 = 0, d0 = 0;
            threadpool_load(ctx->engine0_tp, &a0, &b0, &d0);
            a += a0; b += b0; d += d0;
        }
        pool_ns += a; pool_barrier_ns += b; pool_n += d;
    }
    if ((ctx->gpu_part && ctx->n_parts <= 1) || pool_n == 0) return;
    metrics_mirror(&ctx->metrics, MX_POOL_DISPATCH, NULL, pool_ns);
    metrics_mirror(&ctx->metrics, MX_POOL_BARRIER, NULL, pool_barrier_ns);
    metrics_mirror(&ctx->metrics, MX_POOL_DISPATCHES, NULL, pool_n);
}

/* /metrics: each GPU's command-buffer time (the module's busy op): the one
 * GPU of a single-device model or an encoder, or every GPU of a --device
 * list in layer order, a tensor-parallel part's GPUs in group order. */
static void gpus_mirror(ApiContext *ctx) {
    MetricsState *m = &ctx->metrics;
    /* An encoder on the device holds no parts. */
    const int gpu_on = (ctx->gpu_part && !ctx->multi_device) || ctx->enc_dev.enc;
    unsigned long long gpu_ns = 0, gpu_steps = 0;
    if (gpu_on) ctx->gpu_ops->busy(ctx->gpu_dev, &gpu_ns, &gpu_steps);
    if (gpu_on && gpu_steps > 0) {
        const char *lv[2] = { "gpu0", ctx->gpu_name ? ctx->gpu_name : "" };
        metrics_mirror(m, MX_GPU_BUSY, lv, (long long)gpu_ns);
        metrics_mirror(m, MX_GPU_SUBMITS, lv, (long long)gpu_steps);
    }
    if (!ctx->multi_device) return;
    for (int i = 0, k = 0; i < ctx->n_parts; i++) {
        if (strcmp(ctx->part_ops[i]->name, "cpu") == 0) continue;
        for (int r = 0; r < (ctx->part_tp[i] > 1 ? ctx->part_tp[i] : 1); r++) {
            DvDevice *dv = r == 0 ? ctx->part_dev[i] : ctx->part_tp_dev[i][r - 1];
            unsigned long long ns = 0, steps = 0;
            ctx->part_ops[i]->busy(dv, &ns, &steps);
            char dev[16];
            snprintf(dev, sizeof(dev), "gpu%d", k++);
            const char *lv[2] = { dev, ctx->part_ops[i]->device_name(dv) };
            metrics_mirror(m, MX_GPU_BUSY, lv, (long long)ns);
        }
    }
}

/* /metrics: the prefill device's chunks (--device openvino, ROADMAP 5.7),
 * and each part's own time in a split model, so the CPU/GPU balance of
 * --gpu-layers shows (the device thread's busy time is both). */
static void parts_mirror(ApiContext *ctx) {
    MetricsState *m = &ctx->metrics;
    if (ctx->prefill_part) {
        unsigned long long pf_ns = 0, pf_chunks = 0;
        ctx->prefill_ops->busy(ctx->prefill_dev, &pf_ns, &pf_chunks);
        const char *lv[1] = { ctx->prefill_name ? ctx->prefill_name : "" };
        metrics_mirror(m, MX_PREFILL_BUSY, lv, (long long)pf_ns);
        metrics_mirror(m, MX_PREFILL_CHUNKS, NULL, (long long)pf_chunks);
        EpEngineSnap ec;
        engine_counters(&ctx->engine, &ec);
        metrics_mirror(m, MX_PREFILL_ROWS, NULL, ec.prefill_rows);
        metrics_mirror(m, MX_PREFILL_DECLINED, NULL, ec.prefill_declined);
        /* Prompt chunks by what ran them (row 5-48: the device, or the CPU
         * while it was off, under its floor or declined). */
        const char *dv[1] = { "device" }, *cv[1] = { "cpu" };
        metrics_mirror(m, MX_PREFILL_BY, dv, ec.prefill_chunks[0]);
        metrics_mirror(m, MX_PREFILL_BY, cv, ec.prefill_chunks[1]);
    }
    if (ctx->n_parts <= 1) return;
    const int data = ctx->placement && strcmp(ctx->placement, "data") == 0;
    int n_cpu = 0, n_gpu = 0;
    for (int i = 0; i < ctx->n_parts; i++) {
        unsigned long long ns = 0, steps = 0;
        ctx->part_ops[i]->busy(ctx->part_dev[i], &ns, &steps);
        const int cpu = strcmp(ctx->part_ops[i]->name, "cpu") == 0;
        /* Each part's range from its first layer to the next part's; in
         * data mode every part the whole model. */
        const int l0 = data ? 0 : ctx->part_l0[i];
        const int l1 = data || i == ctx->n_parts - 1 ? ctx->cfg->n_layers : ctx->part_l0[i + 1];
        char dev[16], layers[32];
        snprintf(dev, sizeof(dev), "%s%d", cpu ? "cpu" : "gpu", cpu ? n_cpu++ : n_gpu++);
        snprintf(layers, sizeof(layers), "%d-%d", l0, l1 - 1);
        const char *lv[2] = { dev, layers };
        metrics_mirror(m, MX_PART_BUSY, lv, (long long)ns);
    }
}

/* /metrics, before the registry renders: every mirrored total brought up
 * to date, and --placement data's requests per device copy. */
static void devices_metrics_mirror(ApiContext *ctx) {
    device_threads_mirror(ctx);
    simd_pools_mirror(ctx);
    gpus_mirror(ctx);
    parts_mirror(ctx);
    EpEngineSnap ec;
    engine_counters(&ctx->engine, &ec);
    if (ec.n_groups > 1 && ctx->placement && strcmp(ctx->placement, "data") == 0) {
        for (int g = 0; g < ec.n_groups; g++) {
            const char *lv[1] = { ctx->part_device[g] ? "gpu0" : "cpu0" };
            metrics_mirror(&ctx->metrics, MX_PLACEMENT_REQUESTS, lv, ec.started[g]);
        }
    }
    if (kvstore_enabled(&ctx->kv_store)) {
        metrics_mirror(&ctx->metrics, MX_KV_DISK_LOADS, NULL, atomic_load(&ctx->kv_store.loads));
        metrics_mirror(&ctx->metrics, MX_KV_DISK_LOAD_SKIPS, NULL, ec.kv_disk_skips);
        metrics_mirror(&ctx->metrics, MX_KV_DISK_WRITES, NULL, atomic_load(&ctx->kv_store.puts));
        for (int c = 0; c < KV_DROP_N; c++) {
            const char *lv[1] = { kvstore_drop_cause[c] };
            metrics_mirror(&ctx->metrics, MX_KV_DISK_WRITE_DROPS, lv,
                           atomic_load(&ctx->kv_store.drops[c]));
        }
    }
}

/* The metric name of a "# TYPE <name>", "# HELP <name>" or sample line:
 * up to its first space or '{'. */
static size_t metric_name(const char *line, size_t n, const char **name) {
    const char *p = line;
    if (n > 7 && (strncmp(p, "# TYPE ", 7) == 0 || strncmp(p, "# HELP ", 7) == 0)) p += 7;
    const char *e = p;
    while (e < line + n && *e != ' ' && *e != '{' && *e != '\n') e++;
    *name = p;
    return (size_t)(e - p);
}

/* 1 when page declares the family a line named (name, len) belongs to: a
 * "# TYPE" of the name itself, or of the name less a histogram's or
 * summary's _bucket, _sum or _count. */
static int page_has_family(const char *page, const char *name, size_t len) {
    static const char *const sfx[] = { "", "_bucket", "_sum", "_count" };
    for (size_t k = 0; k < sizeof(sfx) / sizeof(sfx[0]); k++) {
        size_t sl = strlen(sfx[k]);
        if (sl >= len || (sl && strncmp(name + len - sl, sfx[k], sl) != 0)) continue;
        size_t fl = len - sl;
        for (const char *t = strstr(page, "# TYPE "); t; t = strstr(t + 1, "# TYPE ")) {
            const char *f = t + 7;
            if (strncmp(f, name, fl) == 0 && f[fl] == ' ') return 1;
        }
    }
    return 0;
}

/* 1 when (name, len) is a family the server records itself (or one of its
 * series), which it keeps from its own page: the blocking pool's waits,
 * the delivery delay of the engine process's frames, and --engines'
 * routing (the server routes; each engine's gauges come from the engine
 * process). */
static int server_family(const char *name, size_t len) {
    static const char *const fam[] = { "davros_blocking_pool_wait_seconds",
                                       "davros_engine_delivery_seconds",
                                       "davros_engine_routed_total", "davros_engine_moved_total" };
    for (size_t i = 0; i < sizeof(fam) / sizeof(fam[0]); i++)
        if (len >= strlen(fam[i]) && strncmp(name, fam[i], strlen(fam[i])) == 0) return 1;
    return 0;
}

/* --isolate-engine's /metrics: the engine process renders its registry
 * (the engine and device families) and device mirrors on request, and the
 * page joins the server's so that each family appears once. Both processes
 * make the rt_stats histograms (davros_stats_init()), so a family both pages
 * hold is taken from the engine process, which runs the steps, except the
 * ones the server records (server_family()). page is the engine process's
 * (handle_get_metrics() asked for it); freed here. */
static int metrics_child_page(char *page, char *buf, size_t cap, size_t *len) {
    char *own = (char *)malloc(*len + 1);
    if (!own) { free(page); return -1; }
    memcpy(own, buf, *len + 1);
    size_t out = 0;
    /* The server's lines, less the families the engine process has, except
     * the pool waits, which the server records. */
    for (const char *l = own; *l;) {
        const char *nl = strchr(l, '\n');
        size_t n = nl ? (size_t)(nl - l) + 1 : strlen(l);
        const char *fam;
        size_t fl = metric_name(l, n, &fam);
        int keep = !page_has_family(page, fam, fl) || server_family(fam, fl);
        if (keep) {
            if (out + n >= cap) { free(own); free(page); return -1; }
            memcpy(buf + out, l, n);
            out += n;
        }
        l += n;
    }
    buf[out] = '\0';
    /* The engine process's lines, less the families the server kept (tested
     * against the server's part alone: the child's own lines follow it). */
    char *kept = strdup(buf);
    if (!kept) { free(own); free(page); return -1; }
    for (const char *l = page; *l;) {
        const char *nl = strchr(l, '\n');
        size_t n = nl ? (size_t)(nl - l) + 1 : strlen(l);
        const char *fam;
        size_t fl = metric_name(l, n, &fam);
        if (!page_has_family(kept, fam, fl)) {
            if (out + n >= cap) { free(kept); free(own); free(page); return -1; }
            memcpy(buf + out, l, n);
            out += n;
            buf[out] = '\0';
        }
        l += n;
    }
    *len = out;
    free(kept);
    free(own);
    free(page);
    return 0;
}

static void handle_get_metrics(Conn *c, ApiContext *ctx, const char *extra_headers) {
    /* Heap, not the 256 KiB fiber stack, and not static: sending can park
     * this proc on a slow client while another scrape runs. */
    enum { METRICS_CAP = 256 * 1024 };   /* the page was 22.5 KiB on 2026-11-18 */
    char *buf = c->out = (char *)malloc(METRICS_CAP);
    if (!buf) { send_error_ex(c, 500, "OOM", extra_headers); return; }
    /* --isolate-engine: the engine process's page, asked for before anything
     * below reads the engines' counters. Its answer comes behind a snapshot
     * of the same moment (child_text_main), so the totals below count all
     * the engine process did before this scrape, not what its last timed
     * snapshot held (up to a second old once the engines are idle). NULL:
     * no engine process is up, or it did not answer: the server's page. */
    char *child = isolated_parent(ctx)
                      ? engine_link_text(&ctx->elink, EP_TEXT_METRICS, 2000LL * 1000 * 1000)
                      : NULL;
    size_t n = metrics_render(&ctx->metrics, buf, METRICS_CAP);
    /* Phase 23: generation slots (engine units) and the parallel KV, summed
     * over --engines N (per engine: davros_engine_* below). */
    EngineTotals et = engine_totals(ctx);
    if (n < METRICS_CAP)
        snprintf(buf + n, METRICS_CAP - n,
            "# HELP davros_generation_slots Requests the server generates at once (--parallel, times --engines).\n"
            "# TYPE davros_generation_slots gauge\n"
            "davros_generation_slots %d\n"
            "# HELP davros_generation_slots_busy Generation slots in use.\n"
            "# TYPE davros_generation_slots_busy gauge\n"
            "davros_generation_slots_busy %d\n"
            "# HELP davros_queue_waiting Chat requests waiting for a slot.\n"
            "# TYPE davros_queue_waiting gauge\n"
            "davros_queue_waiting %d\n"
            "# HELP davros_queued_prompt_tokens Prompt tokens of requests that have not run their "
            "prompt yet (--max-queued-tokens).\n"
            "# TYPE davros_queued_prompt_tokens gauge\n"
            "davros_queued_prompt_tokens %lld\n"
            "# HELP davros_parallel_kv_tokens KV-cache positions held by parallel slots.\n"
            "# TYPE davros_parallel_kv_tokens gauge\n"
            "davros_parallel_kv_tokens %lld\n"
            "# HELP davros_parallel_kv_tokens_peak The most KV-cache positions parallel slots have "
            "held at once since the server started.\n"
            "# TYPE davros_parallel_kv_tokens_peak gauge\n"
            "davros_parallel_kv_tokens_peak %lld\n"
            "# HELP davros_preemptions_total Running requests whose KV blocks were taken back for another request's next token and recomputed later.\n"
            "# TYPE davros_preemptions_total counter\n"
            "davros_preemptions_total %lld\n"
            "# HELP davros_kv_admission_waits_total Requests that could not start when they "
            "reached the head of the queue because the KV pool had no room for them (counted once "
            "a request; they start when a running request ends).\n"
            "# TYPE davros_kv_admission_waits_total counter\n"
            "davros_kv_admission_waits_total %lld\n"
            "# HELP davros_spec_proposed_total Draft tokens speculative decoding added to batched steps (--spec ngram, \"speculative\": true).\n"
            "# TYPE davros_spec_proposed_total counter\n"
            "davros_spec_proposed_total %lld\n"
            "# HELP davros_spec_accepted_total Draft tokens that were the token the model chose, each a step saved.\n"
            "# TYPE davros_spec_accepted_total counter\n"
            "davros_spec_accepted_total %lld\n"
            "# HELP davros_connections Client connections open (--max-connections caps it).\n"
            "# TYPE davros_connections gauge\n"
            "davros_connections %d\n"
            "# HELP davros_prompt_cache_pressure_drops_total Prompt-snapshot stores dropped for host memory pressure (Linux PSI).\n"
            "# TYPE davros_prompt_cache_pressure_drops_total counter\n"
            "davros_prompt_cache_pressure_drops_total %d\n"
            "# HELP davros_memory_pressure_listener 1 while the Linux PSI memory-pressure listener runs (needs --prompt-cache-mb and PSI).\n"
            "# TYPE davros_memory_pressure_listener gauge\n"
            "davros_memory_pressure_listener %d\n"
            "# HELP davros_engine_restarts_total Times the scheduler was restarted after a crash.\n"
            "# TYPE davros_engine_restarts_total counter\n"
            "davros_engine_restarts_total %d\n"
            "# HELP davros_services_up 1 while the supervisor of the update checker and config"
            " writer runs; 0 while it waits to be restarted (GET /v1/update and POST"
            " /v1/config/defaults then answer 503).\n"
            "# TYPE davros_services_up gauge\n"
            "davros_services_up %d\n"
            "# HELP davros_services_crashes_total Crashes of the update checker and config writer"
            " (a fault or an error exit); each is restarted after a delay that doubles from 0.1 s"
            " to 30 s.\n"
            "# TYPE davros_services_crashes_total counter\n"
            "davros_services_crashes_total %d\n"
            "# HELP davros_loop_stalls_total Server event-loop runs over the 20 ms budget.\n"
            "# TYPE davros_loop_stalls_total counter\n"
            "davros_loop_stalls_total %lld\n"
            "# HELP davros_log_dropped_total Log records dropped because the log ring was full (stderr could not keep up).\n"
            "# TYPE davros_log_dropped_total counter\n"
            "davros_log_dropped_total %d\n"
            "# HELP davros_gpu_fence_waits_total GPU steps whose completion a proc waited for on the step's fence (libxtc xtc_accel_wait_fence).\n"
            "# TYPE davros_gpu_fence_waits_total counter\n"
            "davros_gpu_fence_waits_total %llu\n"
            "# HELP davros_engine_admit_waits_total Admissions whose wake to the engine waited more"
            " than 10 ms for room in its mailbox.\n"
            "# TYPE davros_engine_admit_waits_total counter\n"
            "davros_engine_admit_waits_total %lld\n",
            et.slots, et.in_use, et.waiting, et.queued_tokens, et.kv_committed,
            et.kv_peak > et.kv_committed ? et.kv_peak : et.kv_committed, et.preemptions,
            et.kv_waits, et.spec_proposed, et.spec_accepted,
            (int)(xtc_res_used(&ctx->net_res, XTC_RES_FDS) > 0 ? xtc_res_used(&ctx->net_res, XTC_RES_FDS) - 1 : 0),
            et.pressure_drops,
            ctx->pressure != NULL,
            engine_restarts(ctx),
            atomic_load(&ctx->services_up), atomic_load(&ctx->services_crashes),
            ctx->app ? (long long)xtc_loop_stall_count(xtc_app_loop(ctx->app)) : 0LL,
            davros_log_dropped(),
            (unsigned long long)atomic_load(&ctx->engine.fence_waits), et.admit_waits);
    size_t len = strlen(buf);
    /* The demote counters (row 3-62), with --kv-disk-dir: a format string of
     * their own keeps the one above under C99's 4095 characters. */
    if (kvstore_enabled(&ctx->kv_store) && len < METRICS_CAP) {
        snprintf(buf + len, METRICS_CAP - len,
                 "# HELP davros_kv_disk_demotes_total Block-cache sequences copied to the disk"
                 " store ahead of their eviction (--kv-disk-dir with --parallel).\n"
                 "# TYPE davros_kv_disk_demotes_total counter\n"
                 "davros_kv_disk_demotes_total %lld\n"
                 "# HELP davros_kv_disk_demote_abandoned_total Demotes stopped because a request"
                 " took the sequence again while it was copied.\n"
                 "# TYPE davros_kv_disk_demote_abandoned_total counter\n"
                 "davros_kv_disk_demote_abandoned_total %lld\n"
                 "# HELP davros_kv_disk_demote_wasted_total Demoted sequences a request took again"
                 " from the block cache (a disk write it did not need).\n"
                 "# TYPE davros_kv_disk_demote_wasted_total counter\n"
                 "davros_kv_disk_demote_wasted_total %lld\n"
                 "# HELP davros_kv_disk_demote_refused_total Demotes not begun because the"
                 " checkpoints waiting for the disk filled the demotes' share of its queue.\n"
                 "# TYPE davros_kv_disk_demote_refused_total counter\n"
                 "davros_kv_disk_demote_refused_total %lld\n"
                 "# HELP davros_kv_disk_demote_lost_total Demotes cancelled because the block"
                 " cache handed the sequence's blocks out before the copy was done.\n"
                 "# TYPE davros_kv_disk_demote_lost_total counter\n"
                 "davros_kv_disk_demote_lost_total %lld\n"
                 "# HELP davros_kv_disk_demote_missed_total Block-cache sequences evicted before a"
                 " demote wrote them (the disk may still hold their prompt's checkpoint).\n"
                 "# TYPE davros_kv_disk_demote_missed_total counter\n"
                 "davros_kv_disk_demote_missed_total %lld\n",
                 et.demotes, et.demotes_abandoned, et.demotes_wasted, et.demotes_refused,
                 et.demotes_lost,
                 (long long)atomic_load(&ctx->kv_store.demote_missed));
        len = strlen(buf);
    }
    if (otlp_enabled() && len < METRICS_CAP) {
        long long ex = 0, dr = 0, fb = 0;
        otlp_stats(&ex, &dr, &fb);
        snprintf(buf + len, METRICS_CAP - len,
                 "# HELP davros_otlp_spans_exported_total Request spans the OTLP collector"
                 " (--otlp-endpoint) took.\n"
                 "# TYPE davros_otlp_spans_exported_total counter\n"
                 "davros_otlp_spans_exported_total %lld\n"
                 "# HELP davros_otlp_spans_dropped_total Request spans dropped: the export queue"
                 " was full, or the collector refused or did not answer their batch.\n"
                 "# TYPE davros_otlp_spans_dropped_total counter\n"
                 "davros_otlp_spans_dropped_total %lld\n"
                 "# HELP davros_otlp_batches_failed_total Span batches the collector refused or did"
                 " not answer within 2 s.\n"
                 "# TYPE davros_otlp_batches_failed_total counter\n"
                 "davros_otlp_batches_failed_total %lld\n", ex, dr, fb);
    }
    if (engines_n(ctx) > 1) engines_metrics_set(ctx);   /* libxtc renders them, below */
    /* Totals other objects keep (device threads, the SIMD pools, the GPU
     * modules, the parts of a split model): mirrored into libxtc counters,
     * which render with the registry below. Under --isolate-engine they are
     * the engine process's, in its page (metrics_child_page). */
    if (!isolated_parent(ctx)) devices_metrics_mirror(ctx);
    len = strlen(buf);
    xtc_mailbox_stats_t mb = XTC_MAILBOX_STATS_INIT;
    if (len < METRICS_CAP &&
        xtc_proc_mailbox_stats(engine_pid(ctx), &mb) == XTC_OK)
        snprintf(buf + len, METRICS_CAP - len,
            "# HELP davros_engine_mailbox_depth Messages waiting in the engine's mailbox.\n"
            "# TYPE davros_engine_mailbox_depth gauge\n"
            "davros_engine_mailbox_depth %zu\n"
            "# HELP davros_engine_mailbox_peak Highest engine mailbox depth since the engine started.\n"
            "# TYPE davros_engine_mailbox_peak gauge\n"
            "davros_engine_mailbox_peak %zu\n",
            mb.depth, mb.peak);
    /* libxtc's resource accountant for sockets: the listener is one unit. */
    len = strlen(buf);
    long long fd_high = (long long)xtc_res_high(&ctx->net_res, XTC_RES_FDS);
    if (len < METRICS_CAP)
        snprintf(buf + len, METRICS_CAP - len,
            "# HELP davros_connections_peak Most client connections open at once (libxtc XTC_RES_FDS high-water).\n"
            "# TYPE davros_connections_peak gauge\n"
            "davros_connections_peak %lld\n"
            "# HELP davros_connections_deferred_total Accepts deferred at --max-connections (libxtc XTC_RES_FDS rejects).\n"
            "# TYPE davros_connections_deferred_total counter\n"
            "davros_connections_deferred_total %lld\n"
            "# HELP davros_request_buffer_bytes Bytes of request buffers held by connections (libxtc XTC_RES_MEM_BYTES of the request procs' memory contexts).\n"
            "# TYPE davros_request_buffer_bytes gauge\n"
            "davros_request_buffer_bytes %lld\n"
            "# HELP davros_request_buffer_bytes_peak Most request-buffer bytes held at once.\n"
            "# TYPE davros_request_buffer_bytes_peak gauge\n"
            "davros_request_buffer_bytes_peak %lld\n",
            fd_high > 0 ? fd_high - 1 : 0, (long long)xtc_res_rejects(&ctx->net_res, XTC_RES_FDS),
            (long long)xtc_res_used(&ctx->req_mem, XTC_RES_MEM_BYTES),
            (long long)xtc_res_high(&ctx->req_mem, XTC_RES_MEM_BYTES));
    len = strlen(buf);
    unsigned pc_now = 0, pc_peak = 0, pc_win = 0;
    davros_pool_credit(&pc_now, &pc_peak, &pc_win);
    if (len < METRICS_CAP)
        snprintf(buf + len, METRICS_CAP - len,
            "# HELP davros_blocking_pool_calls_in_flight Request blocking-pool calls holding a credit (libxtc xtc_credit).\n"
            "# TYPE davros_blocking_pool_calls_in_flight gauge\n"
            "davros_blocking_pool_calls_in_flight %u\n"
            "# HELP davros_blocking_pool_calls_peak Most request blocking-pool calls in flight at once.\n"
            "# TYPE davros_blocking_pool_calls_peak gauge\n"
            "davros_blocking_pool_calls_peak %u\n"
            "# HELP davros_blocking_pool_window Request blocking-pool calls allowed in flight (DAVROS_POOL_WINDOW).\n"
            "# TYPE davros_blocking_pool_window gauge\n"
            "davros_blocking_pool_window %u\n",
            pc_now, pc_peak, pc_win);
    len = strlen(buf);
    /* Everything in libxtc's metric registry: the latency histograms and
     * the plain counters and gauges, each with its help text; under
     * --isolate-engine the engine process's families from its page. */
    int fits = len < METRICS_CAP - 1 && davros_stats_render(buf, METRICS_CAP, &len) == 0;
    if (!fits) free(child);
    else if (child) fits = metrics_child_page(child, buf, METRICS_CAP, &len) == 0;
    if (!fits) {
        /* A truncated page would drop metrics without a sign: refuse it. */
        DLOG_ERROR("[API] /metrics: the page does not fit in {} bytes", (int)METRICS_CAP);
        c->out = NULL;
        free(buf);
        send_error_ex(c, 500, "metrics page too large", extra_headers);
        return;
    }
    send_response_ex(c, 200, "text/plain; version=0.0.4", buf, 0, extra_headers);
    c->out = NULL;
    free(buf);
}

/* GET /debug/<what> (--debug-endpoints): libxtc's view of this server. The
 * dumps write to a file descriptor, so they run on the blocking pool. */
typedef struct { int dial9; char *buf; size_t len; int rc; } DebugCapture;

static int pool_debug_capture(void *arg) {
    DebugCapture *d = (DebugCapture *)arg;
    d->rc = d->dial9 ? debug_tail_dial9(&d->buf, &d->len) : debug_dump_text(&d->buf, &d->len);
    return 0;
}

static int pool_debug_runtime(void *arg) {
    *(char **)arg = debug_runtime_json();   /* reads /proc and /sys */
    return 0;
}

/* GET /debug/trace?id=<request id>: one request's chain (debug_endpoints.h).
 * A request id is the short ASCII one the server made, sent back as is. */
static int handle_request_trace(Conn *c, const char *query, const char *extra_headers) {
    const char *id = strncmp(query, "?id=", 4) == 0 ? query + 4 : NULL;
    size_t n = id ? strlen(id) : 0;
    int ok = n > 0 && n < sizeof(c->id);
    for (size_t i = 0; ok && i < n; i++)
        ok = isalnum((unsigned char)id[i]) || id[i] == '-' || id[i] == '_';
    if (!ok) {
        send_error_ex(c, 400, "id: a request id (chatcmpl-..., cmpl-..., resp-..., msg-...)",
                      extra_headers);
        return 400;
    }
    int found = 0;
    char *json = debug_request_trace_json(id, &found);
    send_json_heap(c, found ? 200 : 404, json, extra_headers);
    return found ? 200 : 404;
}

static int handle_debug(Conn *c, ApiContext *ctx, const char *what, const char *extra_headers) {
    if (strncmp(what, "trace?", 6) == 0 &&
        (ctx->server_config.trace_requests || ctx->server_config.debug_endpoints))
        return handle_request_trace(c, what + 5, extra_headers);
    if (!ctx->server_config.debug_endpoints) {
        send_error_ex(c, 404, ctx->server_config.trace_requests
                                  ? "Only /debug/trace?id= is on (start with "
                                    "--debug-endpoints for the rest)"
                                  : "Debug endpoints disabled (start with --debug-endpoints)",
                      extra_headers);
        return 404;
    }
    if (strcmp(what, "procs") == 0) { send_json_heap(c, 200, debug_procs_json(ctx), extra_headers); return 200; }
    if (strcmp(what, "loops") == 0) { send_json_heap(c, 200, debug_loops_json(ctx), extra_headers); return 200; }
    if (strcmp(what, "trace") == 0) { send_json_heap(c, 200, debug_trace_json(ctx), extra_headers); return 200; }
    if (strcmp(what, "runtime") == 0) {
        char *json = NULL;
        if (run_on_pool(pool_debug_runtime, &json) != 0) return pool_busy(c, extra_headers);
        send_json_heap(c, 200, json, extra_headers);
        return 200;
    }
    int dial9 = strcmp(what, "tail") == 0;
    if (!dial9 && strcmp(what, "dump") != 0) {
        send_error_ex(c, 404, "Not found (procs, loops, trace, runtime, tail, dump)", extra_headers);
        return 404;
    }
    DebugCapture d = { dial9, NULL, 0, -1 };
    if (run_on_pool(pool_debug_capture, &d) != 0) return pool_busy(c, extra_headers);
    c->out = d.buf;
    if (d.rc != 0) { send_error_ex(c, 500, "Could not capture the runtime state", extra_headers); return 500; }
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 200 OK\r\nContent-Type: %s\r\nContent-Length: %zu\r\n%s%s%s\r\n",
        dial9 ? "application/octet-stream" : "text/plain; charset=utf-8", d.len,
        dial9 ? "Content-Disposition: attachment; filename=\"davros.d9\"\r\n" : "", conn_header(c),
        extra_headers);
    c->dl = io_deadline(ctx);
    if (n > 0 && (size_t)n < sizeof(hdr)) conn_write(c, hdr, (size_t)n);
    else c->keep = 0;
    conn_write(c, d.buf, d.len);
    c->out = NULL;
    free(d.buf);
    return 200;
}

static void handle_get_docs(Conn *c, const char *extra_headers) {
    send_response_ex(c, 200, "text/html", openapi_docs_html(), 0, extra_headers);
}

static void handle_get_openapi(Conn *c, const char *extra_headers) {
    send_response_ex(c, 200, "application/json", openapi_json(), 0, extra_headers);
}

/* Minimal extraction of {"id":"..."} — the cancel endpoint's only field.
 * Deliberately not routed through json_parse.c (whose helpers are file-
 * static and scoped to the fuller ChatRequest grammar); this mirrors the
 * lightweight hand-rolled scanning style already used by http_parse(). */
static int extract_id_field(const char *json_body, char *out, size_t out_cap) {
    if (!json_body || !out || out_cap == 0) return 0;
    const char *key = strstr(json_body, "\"id\"");
    if (!key) return 0;
    const char *colon = strchr(key, ':');
    if (!colon) return 0;
    const char *p = colon + 1;
    while (*p == ' ' || *p == '\t') p++;
    if (*p != '"') return 0;
    p++;
    size_t i = 0;
    while (*p && *p != '"' && i < out_cap - 1) out[i++] = *p++;
    out[i] = '\0';
    return i > 0;
}

static void handle_cancel(Conn *c, const char *body_start, size_t body_len,
                          ApiContext *ctx, const char *extra_headers) {
    char *body = copy_body(c, body_start, body_len);
    if (!body) { send_error_ex(c, 500, "OOM", extra_headers); return; }
    char id[48];
    if (!extract_id_field(body, id, sizeof(id))) {
        free_body(c);
        send_error_ex(c, 400, "Missing 'id' field", extra_headers);
        return;
    }
    free_body(c);
    int matched = 0;
    for (int k = 0; k < engines_n(ctx) && matched != 1; k++)
        matched = engine_call(engine_at(ctx, k), ENGINE_CANCEL_BY_ID, id, 5LL * 1000 * 1000 * 1000);
    if (matched == 1) {
        metrics_record_cancel(&ctx->metrics);
        send_response_ex(c, 200, "application/json", "{\"cancelled\":true}", 0, extra_headers);
    } else {
        send_error_ex(c, 404, "No matching in-flight request", extra_headers);
    }
}

/* ── Chat completions ────────────────────────────────────────────────────── */

/* Phase 30: adds "best_of": {"n", "chosen", "scores": [...], "completion_tokens_total"}
 * to a finished response object (consumes and returns the heap string). */
static char *append_best_of_json(char *json, const BestOfResult *r) {
    size_t len = strlen(json);
    if (len < 2 || json[len - 1] != '}') return json;
    JsonBuf jb;
    jb_init(&jb);
    json[len - 1] = '\0';
    jb_raw(&jb, json);
    jb_raw(&jb, ",\"best_of\":{\"n\":"); jb_int(&jb, r->n);
    jb_raw(&jb, ",\"chosen\":"); jb_int(&jb, r->chosen);
    jb_raw(&jb, ",\"completion_tokens_total\":"); jb_int(&jb, r->tokens_total);
    jb_raw(&jb, ",\"scores\":[");
    for (int i = 0; i < r->n && i < BEST_OF_N_MAX; i++) { if (i) jb_raw(&jb, ","); jb_num(&jb, r->scores[i]); }
    jb_raw(&jb, "]}}");
    char *out = jb_finish(&jb);
    if (!out) { json[len - 1] = '}'; return json; }
    free(json);
    return out;
}

/* Phase 30: adds "mcts": {"simulations", "nodes", "steps", "path_value",
 * "scorer", "search_tokens"} to a finished response object. */
static char *append_mcts_json(char *json, const MctsResult *r) {
    size_t len = strlen(json);
    if (len < 2 || json[len - 1] != '}') return json;
    JsonBuf jb;
    jb_init(&jb);
    json[len - 1] = '\0';
    jb_raw(&jb, json);
    jb_raw(&jb, ",\"mcts\":{\"simulations\":"); jb_int(&jb, r->simulations);
    jb_raw(&jb, ",\"nodes\":"); jb_int(&jb, r->nodes);
    jb_raw(&jb, ",\"steps\":"); jb_int(&jb, r->steps);
    jb_raw(&jb, ",\"path_value\":"); jb_num(&jb, r->path_value);
    jb_raw(&jb, ",\"scorer\":"); jb_str(&jb, r->used_prm ? "prm" : "self");
    jb_raw(&jb, ",\"search_tokens\":"); jb_int(&jb, r->tokens_total);
    jb_raw(&jb, "}}");
    char *out = jb_finish(&jb);
    if (!out) { json[len - 1] = '}'; return json; }
    free(json);
    return out;
}

/* The prompt tokens --max-queued-tokens counts for job: its token ids, or
 * its text (messages, tools, system prompt, raw prompt) at 4 bytes a
 * token, at least 1. */
#define PROMPT_BYTES_PER_TOKEN 4
static int prompt_token_estimate(const EngineJob *job) {
    const GenerationParams *gp = &job->gp;
    if (gp->prompt_ids) return gp->n_prompt_ids;
    size_t bytes = 0;
    if (gp->messages_json) bytes += strlen(gp->messages_json);
    else
        for (int i = 0; i < gp->n_messages; i++)
            bytes += gp->contents[i] ? strlen(gp->contents[i]) : 0;
    if (gp->tools_json) bytes += strlen(gp->tools_json);
    if (gp->system_prompt) bytes += strlen(gp->system_prompt);
    if (!gp->n_messages && !gp->messages_json && job->prompt) bytes += strlen(job->prompt);
    size_t t = (bytes + PROMPT_BYTES_PER_TOKEN - 1) / PROMPT_BYTES_PER_TOKEN;
    return t < 1 ? 1 : t > (size_t)INT_MAX ? INT_MAX : (int)t;
}

/* What a chat request keeps alive while the engine holds its job. */
typedef struct {
    EngineJob    job;
    ChatRequest  req;
    ApiContext  *ctx;
    char        *prompt;            /* owned when free_prompt */
    int          free_prompt;
    int         *prompt_ids;        /* /v1/completions token-id prompt (owned), or NULL */
    int          n_prompt_ids;
    int          completions;       /* POST /v1/completions: raw prompt, text_completion output */
    int          dialect;           /* DIALECT_*: the endpoint whose shape the reply takes */
    int          echo;              /* /v1/completions "echo" */
    const char  *roles[CHAT_MAX_MESSAGES];
    const char  *contents[CHAT_MAX_MESSAGES];
    /* The request's compiled grammar (json_schema, tool calls): every choice
     * holds a reference, so whichever job is freed last frees it. */
    GrammarRef  *grammar;
    /* Tools: the normalised tools and messages the template renders (owned),
     * and the format the reply's calls are parsed in (0 = no tools). */
    char        *tools_json;
    char        *messages_json;
    char        *tmpl_tools;        /* the tools in the template's Cohere shape (owned), or NULL */
    int          tool_fmt;
    char         why[256];          /* a 400's message built for this request */
    const char  *why_param;         /* the field a 400 from chat_job_build names, or NULL */
    const char  *owner;             /* Conn.owner: whose replayed tool turns it may use */
    const char  *session_hdr;       /* Conn.session_hdr: the X-Session-ID header */
    int          tool_replayed;     /* assistant tool-call turns rendered from their sampled text */
    const LoRAWeights *lora;        /* the adapter's reference (job.gp.lora), or NULL */
    /* The model the request runs: the primary, or a served model whose
     * reference (mref) the job holds until chat_job_free. */
    ModelView    mv;
    ModelEntry  *mref;
} ChatJob;

static void chat_job_free(EngineJob *job) {
    ChatJob *cj = (ChatJob *)job;
    lora_registry_release(cj->mv.loras, cj->lora);   /* before mref: the registry is the model's */
    model_registry_release(cj->mref);
    grammar_ref_release(cj->grammar);
    free(cj->tools_json);
    free(cj->messages_json);
    free(cj->tmpl_tools);
    if (cj->free_prompt) free(cj->prompt);
    free(cj->prompt_ids);
    chat_request_free(&cj->req);
    free(cj);
}

static ModelView primary_view(ApiContext *ctx);
static ChatJob *chat_job_new(ApiContext *ctx, int completions, const char *owner);
static int api_test_fault_arm_if_marked(const char *body);

/* ── --isolate-engine: a job across the process boundary ─────────────
 * A job's JobSpec carries what the engine reads besides the
 * GenerationParams as a payload whose first byte names the job's kind
 * (WIRE_*). A chat job's is the request's messages (vision reads a
 * user message's image, tree search the last user message), as
 * [role NUL content NUL image NUL] per message. */
/* A payload's first byte. */
enum { WIRE_CHAT = 'C', WIRE_EMBED = 'E', WIRE_RERANK = 'R', WIRE_SYSTEMONE = 'S',
       WIRE_ROW = 'P' };

static void *chat_payload(const ChatRequest *req, size_t *len) {
    size_t n = 1;
    for (int i = 0; i < req->num_messages; i++)
        n += strlen(req->messages[i].role) + 3 +
             (req->messages[i].content ? strlen(req->messages[i].content) : 0) +
             (req->messages[i].image_data_url ? strlen(req->messages[i].image_data_url) : 0);
    char *b = (char *)malloc(n), *p = b;
    if (!b) return NULL;
    *p++ = WIRE_CHAT;
    for (int i = 0; i < req->num_messages; i++) {
        const ChatMessage *m = &req->messages[i];
        const char *f[3] = { m->role, m->content ? m->content : "",
                             m->image_data_url ? m->image_data_url : "" };
        for (int k = 0; k < 3; k++) {
            size_t l = strlen(f[k]) + 1;
            memcpy(p, f[k], l);
            p += l;
        }
    }
    *len = n;
    return b;
}

/* An encoder job's (or a prompt-only row's) kind byte and inputs, the
 * payload it crosses with. */
static void encoder_payload(const EngineJob *job, JobWire *w) {
    if (api_embeddings_is_job(job)) {
        job_wire_byte(w, WIRE_EMBED);
        api_embeddings_wire_in((const EmbedJob *)(const void *)job, w);
    } else if (api_rerank_is_job(job)) {
        job_wire_byte(w, WIRE_RERANK);
        api_rerank_wire_in((const RerankJob *)(const void *)job, w);
    } else if (api_systemone_is_job(job)) {
        job_wire_byte(w, WIRE_SYSTEMONE);
        api_systemone_wire_in((const SystemOneJob *)(const void *)job, w);
    } else {
        /* A row's prompt ids and pooling cross in its GenerationParams. */
        job_wire_byte(w, WIRE_ROW);
    }
}

void api_job_refs(ApiContext *ctx, const EngineJob *job, JobSpecRefs *refs) {
    (void)ctx;
    memset(refs, 0, sizeof(*refs));
    /* The payload is freed by the link once the spec is written
     * (job_spec_write copies it). */
    static TN_THREAD_LOCAL void *payload;
    free(payload);
    payload = NULL;
    if (job->request != NULL || job->gp.pool_out) {
        JobWire w;
        memset(&w, 0, sizeof(w));
        encoder_payload(job, &w);
        if (w.oom) { free(w.p); return; }   /* no payload: the engine process refuses it */
        payload = w.p;
        refs->payload = payload;
        refs->payload_len = w.n;
        return;
    }
    const ChatJob *cj = (const ChatJob *)(const void *)job;
    refs->grammar_text = cj->grammar ? cj->grammar->text : NULL;
    refs->lora_name = lora_registry_name_of(cj->lora);
    refs->model_id = cj->mref ? cj->mv.id : NULL;
    /* The messages, for an exclusive body. */
    payload = chat_payload(&cj->req, &refs->payload_len);
    refs->payload = payload;
}

/* A prompt-only row in the engine process (WIRE_ROW): the spec's job and
 * the output its pooling fills. */
typedef struct {
    EngineJob job;   /* first: the engine hands back &job */
    float    *pool;  /* [dim] */
    int       dim;
} RowJob;

static void row_job_free(EngineJob *job) {
    free(((RowJob *)job)->pool);
    free(job);
}

/* The engine process's job for an encoder payload (any but WIRE_CHAT),
 * with the spec's fields: NULL when the payload is malformed. */
static EngineJob *encoder_from_spec(ApiContext *ctx, const EngineJob *spec, JobSpecRead *rd) {
    JobWireRd r = { (const unsigned char *)rd->payload + 1, rd->payload_len - 1, 0, 0 };
    EngineJob *job = NULL;
    switch (((const unsigned char *)rd->payload)[0]) {
    case WIRE_EMBED: job = api_embeddings_from_wire(ctx, &r); break;
    case WIRE_RERANK: job = api_rerank_from_wire(ctx, &r); break;
    case WIRE_SYSTEMONE: job = api_systemone_from_wire(ctx, &r); break;
    case WIRE_ROW: {
        if (!(rd->want & JOB_SPEC_WANT_POOL_OUT)) return NULL;
        RowJob *rj = (RowJob *)calloc(1, sizeof(*rj));
        if (rj) rj->pool = (float *)calloc((size_t)ctx->cfg->dim, sizeof(float));
        if (!rj || !rj->pool) { free(rj); return NULL; }
        rj->dim = ctx->cfg->dim;
        rj->job.free_fn = row_job_free;
        job = &rj->job;
        break;
    }
    default: return NULL;
    }
    if (!job || r.bad) {
        if (job) job->free_fn(job);
        return NULL;
    }
    void *request = job->request;
    void (*free_fn)(EngineJob *) = job->free_fn;
    *job = *spec;   /* its pointers point into rd, which the child keeps with the job */
    job->request = request;
    job->free_fn = free_fn;
    job->gp.stats = &job->stats;
    if (free_fn == row_job_free) job->gp.pool_out = ((RowJob *)(void *)job)->pool;
    return job;
}

/* Which KV a job's prompt may reuse, decided where the engine runs (the
 * server in process, else --isolate-engine's engine process, which alone
 * places the devices and opens the disk store).
 * kv_dev: prompts on the prefill device are the primary model's batched
 * jobs only (an exclusive job runs on the CPU and keeps the CPU's key); on
 * --device parts the parts' arithmetic keys them likewise.
 * kv_store (ROADMAP 3.15): the disk checkpoints, for jobs that reuse
 * cached KV on the primary model (the store is keyed by its weights). With
 * --device parts only batched jobs: an exclusive one runs on slot 0's host
 * state, which holds none of the parts' KV. */
static void job_kv_use(ApiContext *ctx, const ChatJob *cj, EngineJob *job) {
    job->gp.kv_dev = !cj->mref && job->kind == ENGINE_JOB_BATCHED
                   ? (ctx->prefill_part ? ctx->prefill_kv_key : ctx->parts_kv_key) : 0;
    job->gp.kv_store = job->use_cache && !cj->mref && kvstore_enabled(&ctx->kv_store) &&
                       (!ctx->n_parts || job->kind == ENGINE_JOB_BATCHED)
                     ? &ctx->kv_store : NULL;
}

/* The child's ChatJob: its ChatRequest's messages from the payload, the
 * GenerationParams from the spec (pointing into rd), the adapter and
 * control vector looked up by name. An encoder job or a row is built by
 * encoder_from_spec(). */
EngineJob *api_job_from_spec(ApiContext *ctx, int eng, const EngineJob *spec, JobSpecRead *rd) {
    if (!rd->payload || rd->payload_len < 1) return NULL;
    if (((const unsigned char *)rd->payload)[0] != WIRE_CHAT)
        return encoder_from_spec(ctx, spec, rd);
    ChatJob *cj = chat_job_new(ctx, 0, NULL);
    if (!cj) return NULL;
    cj->mv = primary_view(ctx);
    /* A served model's job: the model this process loaded under the name,
     * whose engine holds the frame's link index (a swap since gives the
     * name another index, and the job is refused: its request retries). */
    if (rd->model_id) {
        char key[MODEL_NAME_MAX];
        served_model_child_key(rd->model_id, eng, key, sizeof(key));
        cj->mref = ctx->models_on ? model_registry_acquire(&ctx->models, key) : NULL;
        if (!cj->mref && ctx->models_on)   /* a --serve-model model: its own name */
            cj->mref = model_registry_acquire(&ctx->models, rd->model_id);
        if (!cj->mref || served_model_link_k(cj->mref) != eng ||
            served_model_start(ctx, cj->mref) != 0) {
            chat_job_free(&cj->job);
            return NULL;
        }
        cj->mv = served_model_view(cj->mref);
    }
    const char *p = (const char *)rd->payload + 1;
    const char *end = (const char *)rd->payload + rd->payload_len;
    while (p < end && cj->req.num_messages < CHAT_MAX_MESSAGES) {
        ChatMessage *m = &cj->req.messages[cj->req.num_messages++];
        snprintf(m->role, sizeof(m->role), "%s", p);
        p += strlen(p) + 1;
        m->content = *p ? strdup(p) : NULL;
        p += strlen(p) + 1;
        m->image_data_url = *p ? strdup(p) : NULL;
        p += strlen(p) + 1;
    }
    /* DAVROS_TEST_FAULT's marker reaches the engine process in the
     * request's messages: armed here as the parent arms it from the body.
     * The line names the job, so a test can tell a re-admitted crash request
     * (a second death on the same job) from any other death. */
    int marked = 0;
    for (int i = 0; i < cj->req.num_messages && !marked; i++)
        if (cj->req.messages[i].content &&
            (strstr(cj->req.messages[i].content, "@@davros-crash-engine@@") ||
             strstr(cj->req.messages[i].content, "@@davros-stall@@"))) {
            marked = api_test_fault_arm_if_marked(cj->req.messages[i].content);
        }
    EngineJob *job = &cj->job;
    *job = *spec;   /* its pointers point into rd, which the child keeps with the job */
    if (marked) {
        DLOG_INFO("[API] test fault armed by job {}", job->public_id);
        davros_log_flush();   /* the fault ends the process before the next drain */
    }
    job->request = NULL;
    job->gp.stats = &job->stats;
    if (rd->lora_name) {
        cj->lora = lora_registry_acquire(cj->mv.loras, rd->lora_name);
        if (!cj->lora) { chat_job_free(job); return NULL; }
        job->gp.lora = cj->lora;
    }
    if (rd->steer_name) {
        job->gp.steer.v = rd->steer_name[0] ? steer_set_find(cj->mv.steer, rd->steer_name)
                                            : steer_set_default(cj->mv.steer).v;
        if (!job->gp.steer.v) { chat_job_free(job); return NULL; }
    }
    job_kv_use(ctx, cj, job);
    if (rd->want & JOB_SPEC_WANT_POOL_OUT) { chat_job_free(job); return NULL; }
    job->free_fn = chat_job_free;
    return job;
}

/* The engine process: a finished job's outputs besides its EpDone (an
 * encoder job's result, a row's pooled state), for the server's
 * api_job_take_output(); none for a chat job. */
void api_job_output(const ApiContext *ctx, const EngineJob *job, void **out, size_t *len) {
    JobWire w;
    memset(&w, 0, sizeof(w));
    if (api_embeddings_is_job(job)) api_embeddings_wire_out(job, &w);
    else if (api_rerank_is_job(job)) api_rerank_wire_out(job, &w);
    else if (api_systemone_is_job(job)) api_systemone_wire_out(job, &w);
    else if (job->gp.pool_out) {   /* a RowJob: the only engine-process job with one */
        const RowJob *rj = (const RowJob *)(const void *)job;
        /* A causal reranker's pair: its scores, so the server reads no
         * weight (api_rerank_rows_done). */
        if (job->gp.pool_mode == ENC_POOL_RANK && ctx->weights->rank) {
            const int n_out = ctx->weights->rank->n_out;
            float *o = (float *)malloc((size_t)n_out * sizeof(float));
            if (o) {
                embed_rank_finish(ctx->weights, rj->pool, o, ctx->tp);
                job_wire_floats(&w, o, n_out);
            } else {
                w.oom = 1;
            }
            free(o);
        } else {
            job_wire_floats(&w, job->gp.pool_out, rj->dim);
        }
    }
    if (w.oom) { free(w.p); w.p = NULL; w.n = 0; }
    *out = w.p;
    *len = w.n;
}

/* The server: a DONE's outputs into the request's job. An encoder job or
 * a row whose outputs are missing or malformed finishes as an error, so
 * its reply is a 500, not a vector of zeros. */
void api_job_take_output(ApiContext *ctx, EngineJob *job, const void *out, size_t len) {
    JobWireRd r = { (const unsigned char *)out, len, 0, 0 };
    int rc = 0;
    if (api_embeddings_is_job(job)) rc = api_embeddings_take_out(job, &r);
    else if (api_rerank_is_job(job)) rc = api_rerank_take_out(job, &r);
    else if (api_systemone_is_job(job)) rc = api_systemone_take_out(job, &r);
    else if (job->gp.pool_out && job->gp.pool_mode == ENC_POOL_RANK && ctx->weights->rank)
        job_wire_get_floats(&r, job->gp.pool_out, ctx->weights->rank->n_out);   /* its scores */
    else if (job->gp.pool_out) job_wire_get_floats(&r, job->gp.pool_out, ctx->cfg->dim);
    if (rc != 0 || r.bad) job->stats.finish_reason = GEN_FINISH_ERROR;
}

/* Device thread: one exclusive generation — the sequential path, best-of,
 * tree search, image input — exactly as the pre-libxtc handler ran it while
 * holding the whole engine. */
static int exclusive_piece(const char *piece, void *ud) {
    return engine_job_piece((EngineJob *)ud, piece);
}

/* For best-of and tree search, which deliver plain text: frames it the way
 * a tagged session does ("T<tag>" + text, gen_params.h piece_tag). */
static int exclusive_plain_piece(const char *piece, void *ud) {
    EngineJob *job = (EngineJob *)ud;
    size_t n = strlen(piece);
    char *buf = (char *)malloc(n + 3);
    if (!buf) return 1;
    buf[0] = 'T';
    buf[1] = (char)job->gp.piece_tag;
    memcpy(buf + 2, piece, n + 1);
    int rc = engine_job_piece(job, buf);
    free(buf);
    return rc;
}

static int exclusive_abort(void *ud) {
    return engine_job_cancelled((EngineJob *)ud);
}

/* An encoder job and its riders (ENGINE_JOB_ENCODER): each API's jobs
 * of the group in one group run, in the group's order of APIs met. */
static void run_encoder_group(EngineJob *head, ApiContext *ctx) {
    int n = 0;
    for (EngineJob *j = head; j; j = j->ride) n++;
    EngineJob **all = (EngineJob **)malloc((size_t)n * sizeof(EngineJob *));
    EngineJob **one = (EngineJob **)malloc((size_t)n * sizeof(EngineJob *));
    if (!all || !one) {
        for (EngineJob *j = head; j; j = j->ride) j->stats.finish_reason = GEN_FINISH_ERROR;
        free(all); free(one);
        return;
    }
    n = 0;
    for (EngineJob *j = head; j; j = j->ride) all[n++] = j;
    int (*const is[3])(const EngineJob *) = { api_embeddings_is_job, api_rerank_is_job,
                                              api_systemone_is_job };
    void (*const run[3])(EngineJob *const *, int, ApiContext *) = {
        api_embeddings_run_group, api_rerank_run_group, api_systemone_run_group };
    for (int t = 0; t < 3; t++) {
        int m = 0;
        for (int i = 0; i < n; i++) if (is[t](all[i])) one[m++] = all[i];
        if (m) run[t](one, m, ctx);
    }
    free(all);
    free(one);
}

static void run_exclusive(EngineJob *job, void *ud) {
    ApiContext *ctx = (ApiContext *)ud;
    if (job->kind == ENGINE_JOB_ENCODER) { run_encoder_group(job, ctx); return; }
    if (api_embeddings_is_job(job)) { api_embeddings_run(job, ctx); return; }
    if (api_systemone_is_job(job)) { api_systemone_run(job, ctx); return; }
    if (api_rerank_is_job(job)) { api_rerank_run(job, ctx); return; }
    ChatJob *cj = (ChatJob *)job;
    ChatRequest *req = &cj->req;
    GenerationParams *gp = &job->gp;
    /* The model of the engine the job runs on: the primary's (engine 0,
     * since engine_for_job sends every exclusive job there) or a served
     * model's (its own weights, slot 0 and caches). */
    const EngineShared *sh = job->eng;
    const Config *cfg = sh->cfg;
    const TransformerWeights *w = sh->w;
    RunState *rs = sh->slot0;

    /* Every request is a fresh conversation rendered from its full message
     * history, so start from KV position 0. (2026-10-18: current_pos was
     * never reset — after one image request (vision prefill advances it) every
     * later text request silently started after the stale image prefix.) */
    rs->current_pos = 0;
    rs->active_lora = gp->lora;

    /* Phase 22.2: image upload via the web UI's image_url content parts —
     * inject the vision pipeline into the KV cache before generating. An image
     * sent to a server with no --vision/--proj is skipped (text only). */
    int had_image = 0;
    for (int i = req->num_messages - 1; i >= 0; i--) {
        if (strcmp(req->messages[i].role, "user") != 0 || !req->messages[i].image_data_url) continue;
        if (!ctx->server_config.vision_path || !ctx->server_config.proj_path) {
            DLOG_WARN("[vision] image_url provided but server has no --vision/--proj configured; ignoring image");
            break;
        }
        unsigned char *img_bytes = NULL;
        size_t img_len = 0;
        if (data_url_decode(req->messages[i].image_data_url, &img_bytes, &img_len) != TN_OK) {
            DLOG_WARN("[vision] failed to decode image_url data");
            break;
        }
        char tmpdir[400], tmp_path[512];
        int tmp_fd = -1;
        if (xtc_fs_tmpdir(tmpdir, sizeof(tmpdir)) == XTC_OK) {
            snprintf(tmp_path, sizeof(tmp_path), "%s/davros-vision-upload-XXXXXX", tmpdir);
            if (xtc_fs_mkstemp(tmp_path, &tmp_fd) != XTC_OK) tmp_fd = -1;
        }
        if (tmp_fd < 0) {
            DLOG_WARN("[vision] failed to create temp file for uploaded image");
            free(img_bytes);
            break;
        }
        ssize_t written = write(tmp_fd, img_bytes, img_len);
        close(tmp_fd);
        free(img_bytes);
        if (written < 0 || (size_t)written != img_len) {
            DLOG_WARN("[vision] failed to write temp image file");
            unlink(tmp_path);
            break;
        }
        char stripped_buf[8192];
        const char *stripped_prompt = req->messages[i].content;
        /* cfg/weights are const in ApiContext (text generation never mutates
         * them); the vision pipeline's KV injection takes non-const pointers
         * to the same objects main.c's CLI path passes. */
        had_image = 1;
        vision_pipeline_run(tmp_path, ctx->server_config.vision_path, ctx->server_config.proj_path,
                            (Config *)ctx->cfg, (TransformerWeights *)ctx->weights, ctx->run_state,
                            ctx->moe_cfg, ctx->tok, ctx->tp,
                            req->messages[i].content, stripped_buf, sizeof(stripped_buf),
                            &stripped_prompt, gp->progress);
        unlink(tmp_path);
        if (stripped_prompt != req->messages[i].content) {
            char *nc = strdup(stripped_prompt);
            if (nc) {
                for (int k = 0; k < gp->n_messages; k++)
                    if (cj->contents[k] == req->messages[i].content) cj->contents[k] = nc;
                if (job->prompt == req->messages[i].content) job->prompt = nc;
                free(req->messages[i].content);
                req->messages[i].content = nc;
            }
        }
        break;
    }

    /* Phase 21.5: reuse the KV prefix shared with the previous request. */
    if (had_image) prefix_cache_reset(sh->slot0_cache);   /* vision prefill rewrote KV */
    if (job->use_cache && sh->slot0_cache->tokens) {
        gp->prefix_cache = sh->slot0_cache;
        gp->prompt_store = sh->pstore;
    } else {
        prefix_cache_reset(sh->slot0_cache);   /* KV is about to be overwritten */
    }

    /* Best-of and tree search run sessions of their own and hand back
     * plain text (they are never combined with logprobs: chat_job_build). */
    GenerationParams plain = *gp;
    plain.piece_tag = 0;
    if (job->mcts.simulations > 0) {
        const char *question = "";
        for (int i = req->num_messages - 1; i >= 0; i--)
            if (req->messages[i].content && strcmp(req->messages[i].role, "user") == 0) {
                question = req->messages[i].content;
                break;
            }
        /* NB: --prm's forward runs on the primary's SIMD pool, which one
         * caller may use at a time; a served model's exclusive job runs while
         * the primary's batched steps use that pool, so it self-scores. */
        PrmModel *prm = sh == &ctx->engine ? ctx->prm : NULL;
        if (generate_mcts(cfg, w, rs, sh->mc, sh->tok, sh->tp,
                          job->prompt, question, &plain, &job->mcts, prm,
                          exclusive_plain_piece, job,
                          exclusive_abort, &job->mcts_result) != TN_OK &&
            job->stats.completion_tokens == 0)
            job->stats.finish_reason = GEN_FINISH_ERROR;
    } else if (job->best_of > 1) {
        generate_best_of(cfg, w, rs, sh->mc, sh->tok, sh->tp, job->prompt, &plain, job->best_of,
                         BEST_OF_SCORE_MEAN_LOGPROB,
                         exclusive_plain_piece, job, exclusive_abort, &job->best_of_result);
    } else {
        generate_ex(cfg, w, rs, sh->mc, sh->tok, sh->tp, job->prompt, gp, exclusive_piece, job);
    }
    rs->active_lora = NULL;   /* the reference ends with the job */
}

/* Tools on the template path: the tools are checked and offered to the
 * template, the history is rendered from the request's own messages (tool
 * calls and results), and the reply is parsed in the template's format.
 * tool_choice "none" offers no tools (OpenAI: the model will not call one).
 * Returns 0, or 400 with *why. */
/* The request's own constraint (json_schema, regex, choice, GBNF), as
 * opposed to the grammar its tool calls make. */
static int has_constraint(const ChatRequest *req) {
    return req->json_schema || req->guided_kind != GUIDED_NONE;
}

static int chat_job_tools(ChatJob *cj, const char **why) {
    char *err = cj->why;
    size_t err_cap = sizeof(cj->why);
    ChatRequest *req = &cj->req;
    EngineJob *job = &cj->job;
    int offer = req->tools_json && req->tool_choice != TOOL_CHOICE_NONE;
    if (req->tools_json) {
        char e[200];
        cj->tools_json = tools_normalize(req->tools_json, req->tools_legacy, e, sizeof(e));
        if (!cj->tools_json) { snprintf(err, err_cap, "%s", e); *why = err; cj->why_param = "tools"; return 400; }
    }
    if ((req->tool_choice == TOOL_CHOICE_REQUIRED || req->tool_choice == TOOL_CHOICE_NAMED) && !cj->tools_json) {
        *why = "tool_choice needs tools";
        cj->why_param = "tool_choice";
        return 400;
    }
    if (req->tool_choice == TOOL_CHOICE_NAMED && !tools_have(cj->tools_json, req->tool_choice_name)) {
        snprintf(err, err_cap, "tool_choice names %s, which is not in tools", req->tool_choice_name);
        *why = err;
        cj->why_param = "tool_choice";
        return 400;
    }
    if (offer && (job->best_of > 1 || job->mcts.simulations > 0)) {
        *why = "tools cannot be combined with best_of or mcts";
        cj->why_param = "tools";
        return 400;
    }
    if (offer && (req->json_mode || req->json_schema || req->guided_kind != GUIDED_NONE)) {
        *why = "tools cannot be combined with a structured output constraint (response_format, "
               "structured_outputs, guided_*)";
        cj->why_param = "tools";
        return 400;
    }
    if (!offer && !req->has_tool_turns) return 0;
    /* A request that offers tools renders through the GGUF's tool_use
     * template when it has one and the request names no template of its
     * own, as llama.cpp's common_chat_templates_apply picks it (aya-23,
     * Command-R). Not with tool_choice none: the tools are not shown then,
     * and that template asks for an Action every turn. */
    if (offer && !job->gp.chat_template && cj->mv.tok->chat_template_tool_use)
        job->gp.chat_template = cj->mv.tok->chat_template_tool_use;
    const char *tmpl = job->gp.chat_template ? job->gp.chat_template : cj->mv.tok->chat_template;
    ToolFormat fmt = offer ? tool_format_detect(tmpl, cj->mv.tok) : (ToolFormat)0;
    char e[200];
    cj->messages_json = tool_messages_json(req->messages_json ? req->messages_json : "[]",
                                           job->gp.system_prompt,
                                           fmt == TOOL_FMT_PHI4 ? cj->tools_json : NULL, e,
                                           sizeof(e));
    if (!cj->messages_json) { snprintf(err, err_cap, "%s", e); *why = err; cj->why_param = "messages"; return 400; }
    /* Exact replay (api/tool_replay.h): assistant tool-call turns this
     * server sampled go back into the prompt as the text it sampled. */
    char *replayed = tool_replay_apply(cj->messages_json, cj->owner, &cj->tool_replayed);
    if (replayed) { free(cj->messages_json); cj->messages_json = replayed; }
    job->gp.messages_json = cj->messages_json;
    if (!offer) return 0;
    job->gp.tools_json = cj->tools_json;
    /* aya-23's GGUF tool_use template reads Cohere's legacy tool shape, not
     * OpenAI's; the reply's calls are still typed by the OpenAI schema. */
    if (tool_template_wants_cohere_tools(tmpl)) {
        cj->tmpl_tools = tools_cohere_legacy(cj->tools_json);
        if (!cj->tmpl_tools) { *why = "OOM"; return 500; }
        job->gp.tools_json = cj->tmpl_tools;
    }
    cj->tool_fmt = (int)fmt;
    /* A template that never reads `tools` (bartowski's Mistral-7B v0.3 GGUF
     * has the pre-tools one) renders the prompt without them, and the model
     * cannot know they exist; llama.cpp does the same. Say so once. */
    static atomic_int warned;
    if (!tool_template_reads_tools(tmpl) && !atomic_exchange(&warned, 1))
        DLOG_WARN("[tools] the chat template does not render `tools`, so the model is not told "
                  "about them; pass a template that does with --chat-template-file");
    return 0;
}

/* tool_choice auto (row 3-108): the lazy grammar of the template's format
 * and its trigger. A schema the grammar cannot take (an unsupported
 * keyword) leaves the calls unconstrained, said once in the log, unless a
 * tool sets strict: then the request is refused, as OpenAI refuses a
 * strict schema it cannot enforce (row 3-110). Returns 0, or -1 with err. */
static int chat_job_lazy_grammar(ChatJob *cj, const char *tmpl, char *err, size_t err_size) {
    const ToolFormat f = (ToolFormat)cj->tool_fmt;
    char *text = tool_grammar_lazy(f, cj->tools_json, cj->req.parallel_tool_calls,
                                   tool_template_bare_calls(f, tmpl), err, err_size);
    cj->grammar = text ? grammar_ref_from_gbnf(text, err, err_size) : NULL;
    if (!cj->grammar) {
        if (tools_strict(cj->tools_json)) return -1;
        static atomic_int warned;
        if (!atomic_exchange(&warned, 1))
            DLOG_WARN("[tools] tool calls under tool_choice auto are not constrained: {}", err);
        err[0] = '\0';
        return 0;
    }
    cj->job.gp.grammar = cj->grammar->grammar;
    cj->job.gp.grammar_trigger = tool_grammar_trigger(f, tmpl);
    return 0;
}

/* The request's tool-call grammar: for tool_choice "required" or a named
 * function the reply must be a call (or several, with
 * parallel_tool_calls) in the template's format; for auto (row 3-108) a
 * call is constrained from its marker on (tool_grammar_lazy). Under auto
 * a schema the grammar cannot take leaves the calls unconstrained, as
 * before, unless a tool asks for strict (row 3-110). */
static int chat_job_tool_grammar(ChatJob *cj, char *err, size_t err_size) {
    ChatRequest *req = &cj->req;
    if (!cj->tool_fmt) return 0;
    const char *tmpl = cj->job.gp.chat_template ? cj->job.gp.chat_template : cj->mv.tok->chat_template;
    if (req->tool_choice != TOOL_CHOICE_REQUIRED && req->tool_choice != TOOL_CHOICE_NAMED)
        return chat_job_lazy_grammar(cj, tmpl, err, err_size);
    const char *only = req->tool_choice == TOOL_CHOICE_NAMED ? req->tool_choice_name : NULL;
    int think = tmpl && (strstr(tmpl, "<think>") || strstr(tmpl, "<|channel>thought") ||
                         strstr(tmpl, "<|START_THINKING|>") ||
                         strstr(tmpl, "<|content_thinking|>"));
    char *text = tool_grammar((ToolFormat)cj->tool_fmt, cj->tools_json, only,
                              req->parallel_tool_calls && !only, think, err, err_size);
    if (!text) return -1;
    cj->grammar = grammar_ref_from_gbnf(text, err, err_size);
    if (!cj->grammar) return -1;
    cj->job.gp.grammar = cj->grammar->grammar;
    cj->job.gp.grammar_think = think != 0;
    return 0;
}

/* Builds the engine job from a parsed request: generation settings, prompt
 * (or the message list for the model's own template), batching. Returns 0,
 * or an HTTP status with *why set. */
/* "steering": one of the server's control vectors by name, as loaded for
 * the request's model, with the request's scale, mode and layers, in place
 * of the default (a vector of null: none). Steered KV is cached apart
 * (KvKey.steer). Returns 0, or -1 with *why for an unknown vector. */
static int chat_job_steering(ChatJob *cj, const ApiContext *ctx, const char **why) {
    const ChatRequest *req = &cj->req;
    EngineJob *job = &cj->job;
    if (req->has_steering) {
        const SteerSet *set = cj->mv.steer;
        SteerUse u = { NULL, req->steer_scale, req->steer_project ? STEER_PROJECT : STEER_ADD,
                       set ? set->l0 : 0, set ? set->l1 : -1 };
        if (req->steer_vector[0]) {
            u.v = steer_set_find(set, req->steer_vector);
            if (!u.v) {
                cj->why_param = "steering";
                *why = set && set->n ? "steering.vector is not one of the server's --control-vector files "
                                       "(GET /v1/config lists them)"
                     : cj->mref && ctx->server_config.steer
                     ? "the server's --control-vector files do not fit this model "
                       "(its width or layers)"
                     : "steering needs the server started with --control-vector";
                return -1;
            }
        }
        if (req->steer_l0 >= 0) { u.l0 = req->steer_l0; u.l1 = req->steer_l1; }
        job->gp.steer = u;
    }
    return 0;
}

/* The primary model as a ModelView: its id as the replies name it. */
static ModelView primary_view(ApiContext *ctx) {
    ModelView v = { ctx->cfg, ctx->weights, ctx->moe_cfg, ctx->tok, &ctx->engine,
                    ctx->server_config.model_id ? ctx->server_config.model_id : "local",
                    &ctx->loras, ctx->server_config.steer };
    return v;
}

/* An on-demand load (--models-dir) on the blocking pool: it maps the file
 * and builds the model's engine state, and room for it may wait for an
 * evicted model's engine to stop, which runs on the loop. */
typedef struct { ApiContext *ctx; const char *name; int status; char why[256]; } NamedLoad;

static int pool_load_named(void *arg) {
    NamedLoad *nl = (NamedLoad *)arg;
    if (xtc_gate_enter(nl->ctx->models_gate) != XTC_OK) {
        nl->status = 503;
        snprintf(nl->why, sizeof(nl->why), "Server is shutting down");
        return 0;
    }
    nl->status = api_models_load_named(nl->ctx, nl->name, NULL, NULL, nl->why, sizeof(nl->why));
    (void)xtc_gate_leave(nl->ctx->models_gate);
    return 0;
}

/* 1 when name runs on the primary model: its id, or a LoRA adapter on it
 * ("<adapter>" or "<anything>:<adapter>", api_lora_resolve). */
static int primary_named(ApiContext *ctx, const char *name) {
    if (strcmp(name, api_model_id(ctx)) == 0) return 1;
    const char *colon = strrchr(name, ':');
    const LoRAWeights *w = lora_registry_acquire(&ctx->loras, colon && colon[1] ? colon + 1 : name);
    lora_registry_release(&ctx->loras, w);
    return w != NULL;
}

/* Which model the request's "model" names: a served model (by its name,
 * or, with --models-dir, a DIR/<name>.gguf or DIR/<name>/ loaded now), else the primary.
 * A served model's reference goes into cj->mref. With served models, a
 * name that is none of them, no file in --models-dir and not the
 * primary's (its id or an adapter's) is a 404, as OpenAI, vLLM and Ollama
 * answer: the client is choosing among models. A server of one model
 * runs any name (clients send what they were configured with). Returns 0,
 * or an HTTP status with *why: 404 for an unknown name, the load's 409
 * (memory budget) or 422 (a file the server cannot run) for a file in
 * --models-dir that did not load, never another model's text; 503 when
 * the model's engine cannot start or the pool is busy. */
static int chat_job_model(ChatJob *cj, const char **why) {
    ApiContext *ctx = cj->ctx;
    cj->mv = primary_view(ctx);
    if (!ctx->models_on || !cj->req.model[0]) return 0;
    cj->mref = model_registry_acquire(&ctx->models, cj->req.model);
    /* "<served>:<adapter>" runs that adapter on a served model already
     * loaded (api_lora_resolve takes the adapter after the colon). */
    const char *colon = strrchr(cj->req.model, ':');
    if (!cj->mref && colon && colon != cj->req.model && colon[1]) {
        char base[sizeof(cj->req.model)];
        snprintf(base, sizeof(base), "%.*s", (int)(colon - cj->req.model), cj->req.model);
        cj->mref = model_registry_acquire(&ctx->models, base);
    }
    int st = 404;   /* the load's status: 404 (and 400, a name no file can have) = no such file */
    if (!cj->mref && ctx->models_dir) {
        NamedLoad nl = { ctx, cj->req.model, 500, "" };
        if (run_on_pool(pool_load_named, &nl) != 0) {
            *why = "Server busy; retry the request";
            return 503;
        }
        if (nl.status == 0) cj->mref = model_registry_acquire(&ctx->models, cj->req.model);
        st = nl.status == 400 ? 404 : nl.status;
        snprintf(cj->why, sizeof(cj->why), "%s", nl.why);
    }
    if (!cj->mref && st != 404 && st != 0) {
        *why = cj->why;
        return st;
    }
    /* An explicit "lora" runs on the primary, whatever "model" says
     * (api_lora_resolve's step 1). */
    if (!cj->mref && (cj->req.lora[0] || primary_named(ctx, cj->req.model))) return 0;
    if (!cj->mref) {
        snprintf(cj->why, sizeof(cj->why), "The model %.128s does not exist (GET /v1/models lists the models "
                 "this server runs)", cj->req.model);
        *why = cj->why;
        return 404;
    }
    if (served_model_start(ctx, cj->mref) != 0) {
        *why = "the model's engine could not start";
        return 503;
    }
    cj->mv = served_model_view(cj->mref);
    return 0;
}

static int chat_job_build(ChatJob *cj, const char **why) {
    ApiContext *ctx = cj->ctx;
    ChatRequest *req = &cj->req;
    EngineJob *job = &cj->job;
    int mst = chat_job_model(cj, why);
    if (mst) { cj->why_param = "model"; return mst; }

    /* Phase 30: best-of-N (server default --best-of, capped by --best-of-max)
     * and step-level tree search (server --mcts*, request "mcts"). */
    int best_of = (req->set_mask & CHAT_SET_BEST_OF) ? req->best_of : ctx->server_config.best_of;
    if (best_of < 1) best_of = 1;
    if (best_of > ctx->server_config.best_of_max) best_of = ctx->server_config.best_of_max;
    job->best_of = best_of;
    request_mcts_resolve(req, &ctx->server_config.mcts, ctx->server_config.mcts_max, &job->mcts);
    int has_image = 0;
    for (int i = 0; i < req->num_messages; i++)
        if (strcmp(req->messages[i].role, "user") == 0 && req->messages[i].image_data_url) has_image = 1;
    int vision = ctx->server_config.vision_path && ctx->server_config.proj_path;
    if (has_image && !vision)
        DLOG_WARN("[vision] image_url provided but server has no --vision/--proj configured; ignoring image");
    /* Phase 23 stage 2b: plain chat requests share the engine through the
     * batch core (one unit each); the rest need all of it. */
    job->kind = (engine_batched(cj->mv.engine) && best_of <= 1 && job->mcts.simulations <= 0 &&
                 !(has_image && vision))
                ? ENGINE_JOB_BATCHED : ENGINE_JOB_EXCLUSIVE;
    /* An image's projector (--vision, --proj) is the primary's, sized to its
     * width. */
    if (cj->mref && has_image && vision) {
        *why = "images run on the primary model only";
        cj->why_param = "model";
        return 400;
    }

    /* Resolve generation settings: server defaults (CLI flags) overlaid with
     * whatever the client sent, clamped to valid ranges. */
    request_params_resolve(req, &ctx->server_config.gen_defaults,
                           cj->mref ? cj->mv.cfg->seq_len : api_max_tokens_limit(ctx), &job->gp);
    const char *mid = cj->mref ? cj->mv.id : api_model_id(ctx);   /* /v1/models' id */
    int lst = api_lora_resolve(cj->mv.loras, mid, req, &cj->lora, why);
    if (lst) { cj->why_param = "lora"; return lst; }
    job->gp.lora = cj->lora;
    /* Per-request templates only when the operator allows them. */
    if (!ctx->server_config.allow_request_template) job->gp.chat_template = NULL;
    /* Every piece comes framed (chat_out_pieces); logprobs per endpoint:
     * chat "logprobs": true + "top_logprobs" N, completions "logprobs": N. */
    job->gp.piece_tag = 1;
    if (cj->completions ? req->logprobs_kind == 2 : req->logprobs_value == 1) {
        job->gp.token_logprobs = true;
        job->gp.top_logprobs = cj->completions ? req->logprobs_value : req->top_logprobs;
        if (best_of > 1 || job->mcts.simulations > 0) {
            *why = "logprobs cannot be combined with best_of or mcts";
            return 400;
        }
    }

    if (cj->completions) {
        /* /v1/completions: the prompt is fed as it is (BOS + text), no chat
         * template and no chat turn stops; it was parsed into cj->prompt. */
        job->gp.raw_prompt = true;
        job->gp.chat_template = NULL;
        job->gp.n_messages = 0;
        job->prompt = cj->prompt ? cj->prompt : "";
        job->gp.prompt_ids = cj->prompt_ids;
        job->gp.n_prompt_ids = cj->n_prompt_ids;
        /* "echo": the prompt's text (and with logprobs its tokens' log-
         * probabilities, which need every prompt row's logits: the batch
         * core keeps one row's per slot, so such a job runs alone, and the
         * prefix cache is off so every row is computed). */
        job->gp.echo = cj->echo;
        if (cj->echo && job->gp.token_logprobs) job->kind = ENGINE_JOB_EXCLUSIVE;
        if (cj->echo && (best_of > 1 || job->mcts.simulations > 0)) {
            *why = "echo cannot be combined with best_of or mcts";
            return 400;
        }
    } else if (cj->mv.tok->chat_template || job->gp.chat_template) {
        /* GGUF tokenizer: the model's own Jinja template renders the whole
         * conversation (system/user/assistant turns). 2026-10-18: this used
         * to forward only the last user message, silently dropping all
         * earlier turns and any system message. */
        int n = 0;
        for (int i = 0; i < req->num_messages && n < CHAT_MAX_MESSAGES; i++) {
            if (!req->messages[i].content) continue;
            cj->roles[n] = req->messages[i].role[0] ? req->messages[i].role : "user";
            cj->contents[n++] = req->messages[i].content;
        }
        job->gp.roles = cj->roles;
        job->gp.contents = cj->contents;
        job->gp.n_messages = n;
        job->prompt = n > 0 ? cj->contents[n - 1] : "";
        int st = chat_job_tools(cj, why);
        if (st != 0) return st;
        /* chat_template_kwargs render through the structured input, which
         * needs the messages as JSON. */
        if (req->template_kwargs && !ctx->server_config.allow_request_template) {
            *why = "chat_template_kwargs is not accepted: the server runs with --no-request-template";
            cj->why_param = "chat_template_kwargs";
            return 400;
        }
        if (req->template_kwargs) {
            job->gp.template_kwargs = req->template_kwargs;
            if (!job->gp.messages_json) {
                char e[200];
                cj->messages_json = tool_messages_json(req->messages_json ? req->messages_json
                                                                          : "[]",
                                                       job->gp.system_prompt, NULL, e, sizeof(e));
                if (!cj->messages_json) {
                    snprintf(cj->why, sizeof(cj->why), "%s", e);
                    *why = cj->why;
                    cj->why_param = "messages";
                    return 400;
                }
                job->gp.messages_json = cj->messages_json;
            }
        }
        job->gp.reasoning_budget = req->reasoning_budget >= -1 ? req->reasoning_budget
                                                               : ctx->server_config.reasoning_budget;
    } else if (req->tools_json && req->tool_choice != TOOL_CHOICE_NONE) {
        *why = "tools need a model with a chat template";
        cj->why_param = "tools";
        return 400;
    } else {
        /* Legacy tokenizer: compile all messages into a formatted prompt. */
        char *compiled = (char *)malloc(HTTP_MAX_PROMPT_BYTES);
        if (!compiled) { *why = "OOM"; return 500; }
        ChatTemplateType tmpl = ctx->server_config.chat_format >= 0
                                ? (ChatTemplateType)ctx->server_config.chat_format
                                : chat_template_detect_vocab(cj->mv.tok);
        /* Message text is content, never chat markup (prompt-injection
         * defence, 2026-10-22): neutralise control tokens before the
         * built-in formats wrap it in their own. Fails closed. */
        for (int i = 0; i < req->num_messages; i++) {
            if (!req->messages[i].content) continue;
            char *safe = tokenizer_neutralize_control(cj->mv.tok, req->messages[i].content);
            if (!safe) { free(compiled); *why = "OOM"; return 500; }
            free(req->messages[i].content);
            req->messages[i].content = safe;
        }
        if (chat_compile_prompt(req, tmpl, compiled, HTTP_MAX_PROMPT_BYTES) != TN_OK) {
            free(compiled);
            *why = "Prompt compilation failed";
            return 500;
        }
        cj->prompt = compiled;
        cj->free_prompt = 1;
        job->prompt = compiled;
    }

    /* --max-queued-tokens (ROADMAP 3.6): the prompt's tokens for the
     * engine's backlog. The request proc does not tokenize (tokenization
     * runs on the device thread), so a text prompt counts its bytes at 4 a
     * token; token-id prompts count exactly. */
    job->prompt_tokens = prompt_token_estimate(job);

    /* ROADMAP 3.7: prompt-lookup drafts (batched jobs only), as --spec
     * says unless the request's "speculative" does. A draft that reads a
     * GPU part's hidden rows (it replaces prompt lookup) drafts only when
     * the request asks. */
    const int on_request = !cj->mref && batch_core_drafts_on_request(ctx->engine.core);
    int spec = (req->set_mask & CHAT_SET_SPECULATIVE) ? req->speculative
             : !on_request && (ctx->server_config.spec_ngram || (ctx->spec_draft && !cj->mref));
    job->gp.spec_tokens = spec && job->kind == ENGINE_JOB_BATCHED ? ctx->server_config.spec_tokens : 0;

    /* Phase 21.5: reuse the KV prefix unless disabled server-wide
     * (--prompt-cache off) or for this request. */
    job->use_cache = (req->set_mask & CHAT_SET_CACHE_PROMPT) ? req->cache_prompt
                                                             : ctx->server_config.prompt_cache;
    if (job->gp.echo && job->gp.token_logprobs) job->use_cache = 0;
    job->gp.cache_salt = req->cache_salt;
    /* session_id: the body's, else the X-Session-ID header's (vLLM's order). */
    if (!req->session_id[0] && cj->session_hdr)
        snprintf(req->session_id, sizeof(req->session_id), "%s", cj->session_hdr);
    job->gp.session_id = req->session_id[0] ? req->session_id : NULL;
    job_kv_use(ctx, cj, job);
    job->priority = req->priority;
    /* A served model runs no default steering (the default is the primary's
     * sum, at its width); a request's "steering" names its own copy. */
    if (cj->mref) job->gp.steer.v = NULL;
    if (chat_job_steering(cj, ctx, why) != 0) return 400;
    char id[40];
    if (make_id(id, sizeof(id)) != 0) {
        *why = "No random source for the request id";
        return 500;
    }
    /* The client sees "chatcmpl-<id>" ("cmpl-<id>" for /v1/completions) in
     * the response and may send it back to POST /v1/chat/completions/cancel. */
    static const char *const prefix[] = { "chatcmpl", "resp", "msg", "chatcmpl", "chatcmpl" };
    snprintf(job->public_id, sizeof(job->public_id), "%s-%s",
             cj->completions ? "cmpl" : prefix[cj->dialect], id);
    /* ROADMAP Stage 1.7: a request without a seed (and no --seed default)
     * samples from one derived from its id, so every request draws its own
     * numbers and the run can be repeated by sending that seed back; the
     * response reports it in X-Davros-Seed. */
    if (job->gp.seed < 0) job->gp.seed = (long long)rng_seed_from_string(job->public_id);
    job->requester = xtc_self();
    job->free_fn = chat_job_free;
    return 0;
}

typedef struct {
    ChatJob *cj;
    const char *body;
    int rc;
} ParseCall;

static int pool_parse(void *arg) {
    ParseCall *p = (ParseCall *)arg;
    p->rc = chat_request_parse(p->body, &p->cj->req);
    return 0;
}

/* /v1/completions "prompt": a string, an array of strings, an array of
 * token ids, or an array of token-id arrays, each one a prompt of its own
 * (vLLM's shapes). At most CHAT_MAX_N prompts. */
typedef struct {
    int    n;
    char  *text[CHAT_MAX_N];        /* text prompts (heap), or NULL */
    int   *ids[CHAT_MAX_N];         /* token-id prompts (heap), or NULL */
    int    n_ids[CHAT_MAX_N];
} PromptList;

static void prompt_list_free(PromptList *pl) {
    for (int i = 0; i < pl->n; i++) { free(pl->text[i]); free(pl->ids[i]); }
    memset(pl, 0, sizeof(*pl));
}

#define PROMPT_TOO_LONG "The prompt does not fit in the model's context; shorten it or raise --ctx-size"

/* Who owns a choice's ChatJob (engine.h: the engine from engine_admit until
 * it hands the job back with DONE or REJECTED). */
enum { CJ_NONE = 0, CJ_OURS, CJ_ENGINE };

/* One choice of a request ("n" > 1 gives several): its job and its output.
 * Choice i's pieces carry piece_tag i + 1 (gen_params.h). */
typedef struct {
    ChatJob     *cj;
    int          job_state;        /* CJ_*: who owns cj */
    int          admitted;         /* handed to the engine at least once */
    int          finished;         /* its DONE came back; stats are final */
    int          failed;           /* its DONE came back with GEN_FINISH_ERROR */
    char        *accum;            /* non-streaming text */
    size_t       accum_len, accum_cap;
    /* "logprobs": rows received from the session; lp_sent rows already
     * streamed, lp_offset the completions text_offset of the next one. */
    LogprobList  lp;
    int          lp_sent;
    long         lp_offset;
    /* Tools offered: the reply split into content and calls; calls_sent
     * calls already streamed. NULL without tools. */
    ToolStream  *ts;
    int          calls_sent;
    /* With tools: the text sampled (raw) and the content the client was
     * given (tcontent), kept for exact replay when the reply calls tools
     * (api/tool_replay.h). raw_over: the reply outgrew TOOL_REPLAY_RAW_MAX. */
    JsonBuf      raw, tcontent;
    int          raw_over;
    /* reasoning_format deepseek: the reply's <think> block goes out as
     * reasoning_content (racc: the whole reply's), the rest as content.
     * NULL when the format is none or the endpoint is /v1/completions. */
    ReasonSplit *rs;
    char        *racc;
    size_t       racc_len, racc_cap;
} ChatChoice;

/* Output side of one chat request, on the request proc (heap: Conn.chat). */
typedef struct ChatOut {
    Conn        *c;
    ApiContext  *ctx;
    EngineShared *esh;             /* the engine its jobs go to (engine_for_job) */
    int          eng_k, eng_units, eng_prio; /* its index, the load charged and its priority (engine_unroute) */
    uint64_t     eref;             /* the request's monitor of the engine, 0 = none */
    ChatChoice  *ch;               /* prompts x n choices */
    int          n;
    int          n_prompts;        /* /v1/completions prompts (1 for chat) */
    PromptList  *prompts;          /* /v1/completions: the prompts as parsed */
    int          in_flight;        /* choices the engine holds */
    void        *msg;              /* the engine message being handled (xtc_free'd by its handler) */
    const char  *extra_headers;
    int          stream;
    int          headers_sent;
    int          client_gone;
    int          want_lp;
    int          include_usage;    /* stream_options.include_usage */
    int          last_done;        /* 1 + the choice whose finish chunk carries the usage, or 0 */
    const char  *reason_delta;     /* the reasoning of the chunk being built (chat_out_json_reason) */
    const char  *think_open;       /* the template's thinking tag (static; reasoning_format none) */
    /* /v1/responses and /v1/messages: the reply in that endpoint's shape
     * (api_dialect.h), NULL for chat and completions. store_messages: the
     * conversation the reply continues (Responses with store), kept under
     * the response's id with the reply appended. */
    DialectOut  *dl;
    char        *store_messages;
    OllamaReq    oq;               /* Ollama: what the body asked for beside the chat body */
    long long    created;          /* "created": one value for every chunk of a stream */
    /* Serving metrics (xtc_clock_mono ns): arrival, start, first and last token. */
    int64_t      t_arrival, t_started, t_first, t_last;
    char         ok_headers[640];  /* extra_headers + X-Davros-Seed, for 200 responses */
} ChatOut;

/* The request's description (choice 0's job holds the id; every choice has
 * the same settings apart from the seed). */
static ChatJob *chat_head(const ChatOut *o) { return o->ch[0].cj; }

/* A response body or chunk (api/sse_stream.h shapes). Choices: `only` >= 0
 * gives that one choice (a streamed chunk), else all of them (a whole body);
 * a chunk with only < 0 (the include_usage chunk) has none. text: the
 * chunk's text (NULL = no content), unused for a whole body, which takes
 * each choice's accum. */
/* finish_reason of a finished choice: "tool_calls" when it stopped on its
 * own after calling a tool (OpenAI). */
static const char *choice_finish(const ChatChoice *ch) {
    GenFinishReason fr = ch->cj->job.stats.finish_reason;
    if (fr == GEN_FINISH_STOP && ch->ts && ch->ts->n_calls > 0) return "tool_calls";
    return gen_finish_reason_str(fr);
}

static char *chat_out_json_ex(ChatOut *o, int only, const char *text, const char *finish_reason,
                              int usage, int chunk, const char *tool_delta) {
    const ChatJob *head = chat_head(o);
    RespChoice *rc = (RespChoice *)calloc((size_t)o->n, sizeof(RespChoice));   /* off the fiber stack */
    char **calls = (char **)calloc((size_t)o->n, sizeof(char *));
    if (!rc || !calls) { free(rc); free(calls); return NULL; }
    int nc = 0;
    for (int i = 0; i < o->n && !(chunk && only < 0); i++) {
        if (only >= 0 && i != only) continue;
        ChatChoice *ch = &o->ch[i];
        RespChoice *r = &rc[nc++];
        r->index = i;
        r->text = chunk ? text : ch->accum ? ch->accum : "";
        r->reasoning = chunk ? o->reason_delta : ch->racc;
        r->finish_reason = chunk ? finish_reason : choice_finish(ch);
        if (!chunk && ch->ts && ch->ts->n_calls > 0) {
            r->tool_calls = calls[i] = tool_calls_json(ch->ts->calls, 0, ch->ts->n_calls, 0);
            if (!calls[i]) { nc = -1; break; }
        } else if (chunk && tool_delta) {
            r->tool_calls = tool_delta;
        }
        if (o->want_lp && (!chunk || ch->lp.n > ch->lp_sent)) {
            r->lp = &ch->lp;
            r->lp_from = chunk ? ch->lp_sent : 0;
            r->lp_to = ch->lp.n;
            r->text_offset = &ch->lp_offset;
            if (chunk) ch->lp_sent = ch->lp.n;
        }
    }
    RespDesc d;
    memset(&d, 0, sizeof(d));
    d.id = head->job.public_id;
    d.model = head->mv.id;
    d.created = o->created;
    d.completions = head->completions;
    d.chunk = chunk;
    d.sse = chunk;
    d.tok = head->mv.tok;
    d.choices = rc;
    d.n_choices = nc < 0 ? 0 : nc;
    d.with_usage = usage;
    /* Usage counts each prompt once (from the first of its choices that ran
     * it) and every choice's tokens (vLLM). */
    /* Read only for the usage event, which follows every choice's DONE: a
     * streamed chunk comes while the device thread may still be writing a
     * job's stats (gen_session_end), and TSan saw the race. */
    int per = o->n_prompts > 0 && o->n % o->n_prompts == 0 ? o->n / o->n_prompts : o->n;
    for (int p0 = 0; usage && p0 < o->n; p0 += per)
        for (int i = p0; i < p0 + per && i < o->n; i++) {
            const GenerationStats *gs = &o->ch[i].cj->job.stats;
            if (!gs->prompt_tokens) continue;
            d.prompt_tokens += gs->prompt_tokens;
            d.cached_tokens += gs->cached_tokens;
            break;
        }
    for (int i = 0; usage && i < o->n; i++) d.completion_tokens += o->ch[i].cj->job.stats.completion_tokens;
    /* timings (llama.cpp): prompt from the engine's start to the first
     * token, generation from there to the last; times on this proc. */
    RespTimings tm;
    memset(&tm, 0, sizeof(tm));
    if (usage && o->t_started && o->t_first >= o->t_started) {
        tm.cache_n = d.cached_tokens;
        tm.prompt_n = d.prompt_tokens - d.cached_tokens;
        tm.prompt_ms = (double)(o->t_first - o->t_started) / 1e6;
        tm.predicted_n = d.completion_tokens;
        tm.predicted_ms = (double)(o->t_last - o->t_first) / 1e6;
        d.timings = &tm;
    }
    char *json = nc < 0 ? NULL : resp_json(&d);
    for (int i = 0; i < o->n; i++) free(calls[i]);
    free(calls);
    free(rc);
    return json;
}

static char *chat_out_json(ChatOut *o, int only, const char *text, const char *finish_reason,
                           int usage, int chunk) {
    return chat_out_json_ex(o, only, text, finish_reason, usage, chunk, NULL);
}

/* A streamed chunk of choice `only`'s reasoning (delta.reasoning_content). */
static char *chat_out_json_reason(ChatOut *o, int only, const char *reason) {
    o->reason_delta = reason;
    char *ev = chat_out_json_ex(o, only, NULL, NULL, 0, 1, NULL);
    o->reason_delta = NULL;
    return ev;
}

/* Writes one SSE event built by chat_out_json (freed here). Returns 0, or -1
 * when the client left. */
static int sse_event(Conn *c, char *ev, int64_t dl) {
    if (!ev) return -1;
    c->out = ev;
    int rc = body_write(c, ev, strlen(ev), dl);
    c->out = NULL;
    free(ev);
    return rc;
}

static void chat_out_headers(ChatOut *o) {
    if (o->headers_sent) return;
    const char *type = o->c->ollama ? "application/x-ndjson" : "text/event-stream";
    send_response_ex(o->c, 200, type, NULL, 1, o->ok_headers);
    o->headers_sent = 1;
}

/* Stops every choice the engine still holds (the client left, or one choice
 * was cancelled through the cancel endpoint, which matches the shared id).
 * The flags first: the device polls them, so a running job stops even if a
 * message is lost with a dying engine. The message names each job (the
 * choices share the id), so the engine takes queued ones out at once. */
static void cancel_own_jobs(ChatOut *o) {
    for (int i = 0; i < o->n; i++) {
        if (o->ch[i].job_state != CJ_ENGINE) continue;
        atomic_store(&o->ch[i].cj->job.cancel, 1);
        EngineCancelMsg m;
        memset(&m, 0, sizeof(m));
        m.kind = ENGINE_CANCEL;
        m.reply_to = xtc_self();
        snprintf(m.public_id, sizeof(m.public_id), "%s", o->ch[i].cj->job.public_id);
        m.job = &o->ch[i].cj->job;
        (void)xtc_send(engine_lookup(o->esh), &m, sizeof(m));
    }
}

/* Counts the text pieces in one ENGINE_PIECES message and records their
 * timing: the gap since the previous message is shared evenly by its pieces
 * (they left the engine together). */
static void chat_out_timing(ChatOut *o, const char *p, size_t len) {
    int k = 0;
    for (const char *q = p, *e = p + len; q < e; q += strnlen(q, (size_t)(e - q)) + 1)
        k += q[0] == 'T';   /* text pieces, not logprob records */
    if (k == 0) return;
    int64_t now = xtc_clock_mono();
    if (!o->t_first) {
        o->t_first = now;
        for (int i = 1; i < k; i++) metrics_record_itl(&o->ctx->metrics, 0.0);
    } else {
        double gap = (double)(now - o->t_last) / 1e9 / k;
        for (int i = 0; i < k; i++) metrics_record_itl(&o->ctx->metrics, gap);
    }
    o->t_last = now;
}

/* Appends generated text for a whole (non-streamed) response. */
static void chat_out_accum(ChatOut *o, ChatChoice *ch, const char *p, size_t n) {
    if (ch->accum_len + n + 1 > ch->accum_cap) {
        size_t cap = ch->accum_cap ? ch->accum_cap * 2 : 4096;
        while (cap < ch->accum_len + n + 1) cap *= 2;
        char *nb = (char *)realloc(ch->accum, cap);
        if (!nb) { o->client_gone = 1; cancel_own_jobs(o); return; }
        ch->accum = nb;
        ch->accum_cap = cap;
    }
    memcpy(ch->accum + ch->accum_len, p, n);
    ch->accum_len += n;
    ch->accum[ch->accum_len] = '\0';
}

/* Writes a dialect's events (freed here). The stream's headers go out
 * first. Returns 0, or -1 when the client left (the jobs are cancelled). */
static int dialect_write(ChatOut *o, char *ev) {
    if (!ev) return 0;
    if (!o->stream || o->client_gone) { free(ev); return 0; }
    chat_out_headers(o);
    o->c->out = ev;
    int rc = body_write(o->c, ev, strlen(ev), io_deadline(o->ctx));
    o->c->out = NULL;
    free(ev);
    if (rc < 0) { o->client_gone = 1; cancel_own_jobs(o); }
    return rc;
}

/* Sends (or accumulates) what a choice's ToolStream has ready: content,
 * then each call completed since the last time, as its own delta. */
/* Appends text to a replay buffer, or gives up on replay for the choice
 * (*over) once it passes TOOL_REPLAY_RAW_MAX. */
#define TOOL_REPLAY_RAW_MAX (1u << 20)
static void chat_out_keep(JsonBuf *b, int *over, const char *text, size_t n) {
    if (b->len + n > TOOL_REPLAY_RAW_MAX) { *over = 1; return; }
    char *t = (char *)malloc(n + 1);
    if (!t) { *over = 1; return; }
    memcpy(t, text, n);
    t[n] = '\0';
    jb_raw(b, t);
    free(t);
    if (b->err) *over = 1;
}

static void chat_out_reasoning(ChatOut *o, int idx, char *reason);

static void chat_out_tool_flush(ChatOut *o, int idx) {
    ChatChoice *ch = &o->ch[idx];
    if (ch->ts->oom) { o->client_gone = 1; cancel_own_jobs(o); return; }
    chat_out_reasoning(o, idx, tool_stream_take_reasoning(ch->ts));
    char *content = tool_stream_take_content(ch->ts);
    if (content && !ch->raw_over) chat_out_keep(&ch->tcontent, &ch->raw_over, content, strlen(content));
    if (o->dl) {
        if (content) (void)dialect_write(o, dialect_out_text(o->dl, content));
        for (; !o->client_gone && ch->calls_sent < ch->ts->n_calls; ch->calls_sent++) {
            const ToolCall *tc = &ch->ts->calls[ch->calls_sent];
            (void)dialect_write(o, dialect_out_tool_call(o->dl, tc->id, tc->name, tc->arguments));
        }
        free(content);
        return;
    }
    if (content && !o->stream) chat_out_accum(o, ch, content, strlen(content));
    if (o->stream && !o->client_gone && (content || ch->calls_sent < ch->ts->n_calls)) {
        chat_out_headers(o);
        int64_t dl = io_deadline(o->ctx);
        int rc = content ? sse_event(o->c, chat_out_json(o, idx, content, NULL, 0, 1), dl) : 0;
        for (; rc == 0 && ch->calls_sent < ch->ts->n_calls; ch->calls_sent++) {
            char *delta = tool_calls_json(ch->ts->calls, ch->calls_sent, ch->calls_sent + 1, 1);
            rc = delta ? sse_event(o->c, chat_out_json_ex(o, idx, NULL, NULL, 0, 1, delta), dl) : -1;
            free(delta);
        }
        if (rc < 0) { o->client_gone = 1; cancel_own_jobs(o); }
    }
    free(content);
}

/* Delivers a choice's reply text (content, or a reply that may hold tool
 * calls) to the client or its accumulator. */
static void chat_out_text(ChatOut *o, int idx, const char *text, size_t n) {
    ChatChoice *ch = &o->ch[idx];
    if (ch->ts && !o->client_gone) {
        tool_stream_feed(ch->ts, text, n);
        chat_out_tool_flush(o, idx);
        return;
    }
    if (o->client_gone) return;
    if (o->dl) {
        char *t = (char *)malloc(n + 1);
        if (!t) { o->client_gone = 1; cancel_own_jobs(o); return; }
        memcpy(t, text, n);
        t[n] = '\0';
        (void)dialect_write(o, dialect_out_text(o->dl, t));
        free(t);
        return;
    }
    if (o->stream) {
        chat_out_headers(o);
        /* 2026-10-22: a failed write means the client left — stop instead
         * of generating the rest of the reply for nobody. */
        if (sse_event(o->c, chat_out_json(o, idx, text, NULL, 0, 1), io_deadline(o->ctx)) < 0) {
            o->client_gone = 1;
            cancel_own_jobs(o);
        }
    } else {
        chat_out_accum(o, ch, text, n);
    }
}

/* Sends (or accumulates) a choice's reasoning text as
 * delta.reasoning_content; frees it. */
static void chat_out_reasoning(ChatOut *o, int idx, char *reason) {
    ChatChoice *ch = &o->ch[idx];
    if (reason && o->dl) {
        (void)dialect_write(o, dialect_out_reasoning(o->dl, reason));
    } else if (reason && !o->stream) {
        size_t n = strlen(reason);
        if (ch->racc_len + n + 1 > ch->racc_cap) {
            size_t cap = ch->racc_cap ? ch->racc_cap * 2 : 1024;
            while (cap < ch->racc_len + n + 1) cap *= 2;
            char *nb = (char *)realloc(ch->racc, cap);
            if (!nb) { free(reason); o->client_gone = 1; cancel_own_jobs(o); return; }
            ch->racc = nb;
            ch->racc_cap = cap;
        }
        memcpy(ch->racc + ch->racc_len, reason, n + 1);
        ch->racc_len += n;
    } else if (reason && !o->client_gone) {
        chat_out_headers(o);
        if (sse_event(o->c, chat_out_json_reason(o, idx, reason), io_deadline(o->ctx)) < 0) {
            o->client_gone = 1;
            cancel_own_jobs(o);
        }
    }
    free(reason);
}

/* Sends (or accumulates) what a choice's ReasonSplit has ready: the
 * reasoning as delta.reasoning_content, then the content as text. */
static void chat_out_reason_flush(ChatOut *o, int idx) {
    ChatChoice *ch = &o->ch[idx];
    if (ch->rs->oom) { o->client_gone = 1; cancel_own_jobs(o); return; }
    chat_out_reasoning(o, idx, reason_split_take_reasoning(ch->rs));
    char *content = reason_split_take_content(ch->rs);
    if (content) chat_out_text(o, idx, content, strlen(content));
    free(content);
}

/* Delivers NUL-separated pieces to the client (or the accumulators). Every
 * piece is framed (piece_tag, gen_params.h): "T<tag>" + text, "E<tag>" + the
 * echoed prompt, or "L<tag>" + a logprob record, which is kept and goes out
 * with the next text; the tag names the choice. */
static void chat_out_pieces(ChatOut *o, const char *p, size_t len) {
    chat_out_timing(o, p, len);
    const char *end = p + len;
    while (p < end) {
        size_t n = strnlen(p, (size_t)(end - p));
        const char *piece = p;
        p += n + 1;
        int idx = n >= 2 ? (unsigned char)piece[1] - 1 : -1;
        if (idx < 0 || idx >= o->n) continue;
        ChatChoice *ch = &o->ch[idx];
        if (piece[0] == 'L') {
            if (o->want_lp && lp_list_add_record(&ch->lp, piece + 2) != 0) {
                o->client_gone = 1;   /* out of memory: give up on this reply */
                cancel_own_jobs(o);
            }
            continue;
        }
        if (piece[0] == 'R') {   /* the prompt opened a <think> block */
            if (ch->rs) {
                reason_split_init_tags(ch->rs, 1, ch->rs->open, ch->rs->close);
            } else if (o->think_open && !o->client_gone) {
                /* reasoning_format none: the content keeps the block as the
                 * model sees it, opening tag included, as llama.cpp's does (its
                 * parser starts before the generation prompt's <think>\n,
                 * common/parsers/qwen3-coder.cpp:7,85). */
                char tag[64];
                snprintf(tag, sizeof(tag), "%s\n", o->think_open);
                if (ch->ts && !ch->raw_over)
                    chat_out_keep(&ch->raw, &ch->raw_over, tag, strlen(tag));
                chat_out_text(o, idx, tag, strlen(tag));
            }
            continue;
        }
        if (piece[0] == 'T' && ch->ts && !ch->raw_over) chat_out_keep(&ch->raw, &ch->raw_over, piece + 2, n - 2);
        if (ch->rs && !o->client_gone) {
            reason_split_feed(ch->rs, piece + 2, n - 2);
            chat_out_reason_flush(o, idx);
            continue;
        }
        chat_out_text(o, idx, piece + 2, n - 2);
    }
}

/* A streamed choice finished: its finish_reason chunk (with any
 * log-probabilities still held). Without stream_options.include_usage the
 * last one also carries the usage, so chat_out_finish sends it: a chunk
 * with no choices breaks the usual client loop that reads choices[0]. */
static void chat_out_choice_done(ChatOut *o, int idx) {
    if (o->ch[idx].rs && !o->client_gone && !o->ch[idx].failed) {
        reason_split_finish(o->ch[idx].rs);
        chat_out_reason_flush(o, idx);
    }
    if (o->ch[idx].ts && !o->client_gone && !o->ch[idx].failed) {
        ChatChoice *ch = &o->ch[idx];
        tool_stream_finish(ch->ts);
        chat_out_tool_flush(o, idx);
        /* The reply called tools: keep what was sampled, so the client's
         * next turn can carry it back byte for byte. Not Gemma 4's: its
         * template writes the role:tool results inside the model turn, found
         * through that turn's tool_calls, which a replayed turn has not.
         * Nor harmony's: its template refuses channel text in a content and
         * finds a tool result's function from the turn's tool_calls. Nor
         * Command-R7B's: its template wraps a content in <|START_RESPONSE|>.
         * Nor Inkling 2's: its template writes each content in its own
         * block markers. */
        if (ch->ts->n_calls > 0 && !ch->raw_over && ch->raw.buf && ch->ts->fmt != TOOL_FMT_GEMMA4 &&
            ch->ts->fmt != TOOL_FMT_HARMONY && ch->ts->fmt != TOOL_FMT_COMMAND_R7B &&
            ch->ts->fmt != TOOL_FMT_INKLING)
            tool_replay_put(o->c->owner, ch->raw.buf, ch->tcontent.buf ? ch->tcontent.buf : "", ch->ts->calls,
                            ch->ts->n_calls);
    }
    if (o->dl || !o->stream || o->client_gone || o->ch[idx].failed) return;
    int all = 1;
    for (int i = 0; i < o->n; i++) all &= o->ch[i].finished;
    if (all && !o->include_usage) { o->last_done = idx + 1; return; }
    chat_out_headers(o);
    if (sse_event(o->c, chat_out_json(o, idx, chat_head(o)->completions ? "" : NULL,
                                      choice_finish(&o->ch[idx]), 0, 1),
                  io_deadline(o->ctx)) < 0) {
        o->client_gone = 1;
        cancel_own_jobs(o);
    }
}

/* /v1/responses and /v1/messages: a stream that fails after its headers
 * went out ends with that API's own error events (dialect_out_error), not
 * the chat path's error chunk and [DONE]. type NULL: error_type(why);
 * param: the field at fault, or NULL. Returns 1 when sent (a dialect
 * request), 0 for chat and completions. */
static int dialect_stream_error(ChatOut *o, const char *why, const char *type, const char *param) {
    if (!o->dl) return 0;
    int retryable;
    (void)dialect_write(o, dialect_out_error(o->dl, type ? type : error_type(why, &retryable), why, param));
    return 1;
}

static void send_invalid(Conn *c, const char *param, const char *why, const char *extra_headers);
static int handle_kv_events(Conn *c, ApiContext *ctx, const char *query, const char *last_id,
                            const char *extra_headers);
static int handle_kv_blocks(Conn *c, ApiContext *ctx, const char *extra_headers);
static int handle_embeddings(Conn *c, const char *body, size_t body_len, ApiContext *ctx,
                             const char *extra_headers);
static int handle_systemone(Conn *c, const char *body, size_t body_len, ApiContext *ctx,
                            int batch, const char *extra_headers);
static int handle_rerank(Conn *c, const char *body, size_t body_len, ApiContext *ctx,
                         const char *extra_headers);
static void send_invalid_status(Conn *c, int status, const char *param, const char *why,
                                const char *extra_headers);

/* A choice failed on a limit of the request's grammar (json_schema, tool
 * calls): the request's fault, so a 400 naming the field with the limit's
 * text, or in a stream an error event and the end. The server-wide grammar
 * memory budget is not the request's fault: that is a 429 to retry.
 * Returns 1 when sent. */
static int chat_out_grammar_failed(ChatOut *o) {
    const char *why = NULL;
    for (int i = 0; i < o->n && !why; i++)
        if (o->ch[i].failed && o->ch[i].cj->job.stats.grammar_error[0])
            why = o->ch[i].cj->job.stats.grammar_error;
    if (!why) return 0;
    const ChatRequest *hr = &chat_head(o)->req;
    const char *param = "tools";
    if (has_constraint(hr)) param = hr->constraint_param ? hr->constraint_param : "response_format";
    char msg[256];
    snprintf(msg, sizeof(msg), "%s: %s during generation", param, why);
    int busy = strstr(why, "--grammar-memory-mb") != NULL;
    if (busy && !o->headers_sent) {
        send_error_ex(o->c, 429, msg, o->extra_headers);
        return 1;
    }
    if (busy) {
        if (dialect_stream_error(o, msg, NULL, NULL)) return 1;
        send_sse_error(o->c, msg);
        (void)body_write(o->c, "data: [DONE]\n\n", 14, io_deadline(o->ctx));
        return 1;
    }
    if (!o->headers_sent) {
        send_invalid(o->c, param, msg, o->extra_headers);
        return 1;
    }
    if (dialect_stream_error(o, msg, "invalid_request_error", param)) return 1;
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "data: {\"error\":{\"message\":"); jb_str(&jb, msg);
    jb_raw(&jb, ",\"type\":\"invalid_request_error\",\"param\":"); jb_str(&jb, param);
    jb_raw(&jb, "}}\n\n");
    int64_t dl = io_deadline(o->ctx);
    if (sse_event(o->c, jb_finish(&jb), dl) == 0)
        (void)body_write(o->c, "data: [DONE]\n\n", 14, dl);
    return 1;
}

static void chat_out_finish(ChatOut *o) {
    ChatJob *head = chat_head(o);
    EngineJob *job = &head->job;
    GenerationStats *gs = &job->stats;
    int failed = 0;
    for (int i = 0; i < o->n; i++) failed |= o->ch[i].failed;
    if (o->t_first && !failed) {
        MetricsRequest r;
        memset(&r, 0, sizeof(r));
        r.ttft = (double)(o->t_first - o->t_arrival) / 1e9;
        r.e2e = (double)(o->t_last - o->t_arrival) / 1e9;
        r.queue_time = o->t_started ? (double)(o->t_started - o->t_arrival) / 1e9 : 0.0;
        r.prefill_time = o->t_started && o->t_first >= o->t_started
                       ? (double)(o->t_first - o->t_started) / 1e9 : 0.0;
        r.prompt_tokens = gs->prompt_tokens;
        for (int i = 0; i < o->n; i++) r.completion_tokens += o->ch[i].cj->job.stats.completion_tokens;
        r.cached_tokens = gs->cached_tokens;
        r.cache_eligible = job->use_cache;
        metrics_record_generation(&o->ctx->metrics, &r);
    }
    /* The sessions' counts: a token that ends inside a character sends no
     * text piece of its own (gen_session.c holds it for the next one). */
    long long generated = 0;
    for (int i = 0; i < o->n; i++) generated += o->ch[i].cj->job.stats.completion_tokens;
    metrics_add_tokens(&o->ctx->metrics, generated);
    if (o->client_gone) return;
    if (failed && (!o->headers_sent || o->stream)) {
        if (chat_out_grammar_failed(o)) return;
        /* Nothing was generated: a session that never started (prompt_tokens
         * still 0) could not render its prompt (template_error says why) or
         * tokenize it, which happens only when it does not fit the context;
         * one that started failed in a forward pass. Either way an error,
         * not an empty 200, streamed or not; a stream whose headers already
         * went out (a queue-position comment, or another choice's tokens)
         * gets it as its final event. */
        int bad_prompt = 0;
        const char *tmpl_err = NULL;
        for (int i = 0; i < o->n; i++) {
            const GenerationStats *st = &o->ch[i].cj->job.stats;
            bad_prompt |= o->ch[i].failed && st->prompt_tokens == 0;
            if (o->ch[i].failed && st->template_error[0] && !tmpl_err)
                tmpl_err = st->template_error;
        }
        /* A template that failed to render says why, in its own words, as
         * llama-server's "Failed to format input" 400 does. */
        char tbuf[224];
        if (tmpl_err)
            snprintf(tbuf, sizeof(tbuf), "The chat template failed to render the request: %s",
                     tmpl_err);
        const char *why = tmpl_err ? tbuf : bad_prompt ? PROMPT_TOO_LONG
                        : "Generation failed on the server (see its log)";
        if (!o->headers_sent) send_error_ex(o->c, bad_prompt ? 400 : 500, why, o->extra_headers);
        else if (!dialect_stream_error(o, why, NULL, NULL)) send_sse_error(o->c, why);
        return;
    }
    if (o->dl) {
        const GenerationStats *s0 = &o->ch[0].cj->job.stats;
        /* Ollama's durations: the request's time, its prompt's (start to
         * first token) and its generation's (first token to last). */
        int64_t now = xtc_clock_mono(), t0 = o->t_started ? o->t_started : o->t_arrival;
        dialect_out_timing(o->dl, now - o->t_arrival, o->t_first ? o->t_first - t0 : 0,
                           o->t_first ? o->t_last - o->t_first : 0);
        char *ev = dialect_out_end(o->dl, choice_finish(&o->ch[0]), s0->prompt_tokens, s0->completion_tokens,
                                   s0->cached_tokens);
        if (o->store_messages && !failed) {
            char *mine = dialect_out_as_messages(o->dl);
            char *all = mine ? dialect_join_arrays(o->store_messages, mine) : NULL;
            char *resp = dialect_out_response_json(o->dl, choice_finish(&o->ch[0]), s0->prompt_tokens,
                                                   s0->completion_tokens, s0->cached_tokens);
            if (all) resp_store_put(head->job.public_id, o->c->owner, all, resp);
            free(mine);
            free(all);
            free(resp);
        }
        if (o->stream) {
            (void)dialect_write(o, ev);
        } else {
            o->c->out = ev;
            if (ev) send_response_ex(o->c, 200, "application/json", ev, 0, o->ok_headers);
            else send_error_ex(o->c, 500, "OOM", o->extra_headers);
            o->c->out = NULL;
            free(ev);
        }
        return;
    }
    if (o->stream) {
        /* Each choice sent its finish_reason chunk when it finished, but the
         * last; then the usage: with include_usage on a chunk with no
         * choices (OpenAI, vLLM), else on that last finish chunk. */
        chat_out_headers(o);
        int64_t dl = io_deadline(o->ctx);
        int last = o->include_usage ? -1 : o->last_done - 1;
        const char *fr = last >= 0 ? choice_finish(&o->ch[last]) : NULL;
        if (sse_event(o->c, chat_out_json(o, last, head->completions && last >= 0 ? "" : NULL, fr, 1, 1),
                      dl) == 0)
            (void)body_write(o->c, "data: [DONE]\n\n", 14, dl);
    } else {
        /* 2026-07-15: build the JSON body first so Content-Length is right. */
        char *json = chat_out_json(o, -1, NULL, NULL, 1, 0);
        if (json && job->mcts.simulations > 0) json = append_mcts_json(json, &job->mcts_result);
        else if (json && job->best_of > 1) json = append_best_of_json(json, &job->best_of_result);
        o->c->out = json;
        send_response_ex(o->c, 200, "application/json", json, 0, o->ok_headers);
        o->c->out = NULL;
        free(json);
    }
}

/* DAVROS_TEST_FAULT=engine: the engine faults (SIGSEGV) at its next device
 * completion whenever a chat request contains "@@davros-crash-engine@@".
 * For tests/e2e_engine_restart.sh only; unset, nothing is attached. */
static ApiContext *g_fault_ctx;
static atomic_int g_fault_armed;

/* Page 1, which no process maps (Linux mmap_min_addr, the reserved low
 * 64 KiB on Windows, __PAGEZERO on macOS): the store is a real SIGSEGV,
 * and not null, so UBSan's null check does not end the process first.
 * Read through a volatile, so the compiler sees no constant address to
 * warn about. */
static volatile int *volatile g_bad_ptr = (volatile int *)(uintptr_t)4096;

/* A store through g_bad_ptr, not raise(SIGSEGV): on Windows raise() runs
 * only a CRT signal handler, and the fault guard there is a vectored
 * exception handler that sees hardware faults. */
static void test_fault_cb(const char *name, void *user) {
    (void)name; (void)user;
    if (atomic_exchange(&g_fault_armed, 0)) *g_bad_ptr = 1;
}

/* DAVROS_TEST_FAULT=abort or segv: a marked request makes the device
 * thread call abort(), or fault on a bad store, in its next step. Neither
 * is containable (no proc runs there): the process ends with libxtc's
 * crash dump. For tests/e2e_crash_dump.sh only. */
static void test_abort_cb(const char *name, void *user) {
    (void)name; (void)user;
    if (atomic_exchange(&g_fault_armed, 0)) abort();
}

static void test_segv_cb(const char *name, void *user) {
    (void)name; (void)user;
    if (atomic_exchange(&g_fault_armed, 0)) *g_bad_ptr = 1;
}

/* DAVROS_TEST_FAULT=free: the marked step frees a chunk twice, so glibc
 * aborts inside free() with the arena's lock held (a chunk this large is
 * checked under the lock once the process has a second thread). libxtc's
 * crash handler allocates, so the process may then stop in the handler,
 * with no exit, until something kills it. An allocator that lets the
 * second free pass reaches the plain abort(). The pointers are volatile
 * so that no compiler sees the second free. For
 * tests/e2e_engine_process.sh only. */
static void test_free_cb(const char *name, void *user) {
    (void)name; (void)user;
    if (!atomic_exchange(&g_fault_armed, 0)) return;
    void *volatile chunk = malloc(4000);
    void *volatile next = malloc(4000);   /* keeps `chunk` off the top of the heap */
    free(chunk);
    free(chunk);
    (void)next;
    abort();
}

/* DAVROS_TEST_FAULT=pool-segv: the marked step first runs a dispatch on
 * the SIMD pool whose chunks fault on the pool's own threads (xtc_par
 * workers, where most kernel work runs). The dispatcher holds its own
 * chunk for 0.5 s so the pool's threads claim the others, and every one
 * of them faults, as a bad index in a kernel does: libxtc 2.7 writes the
 * dump on the first faulting thread while the others wait (report 37).
 * Needs a pool of 2 or more threads. */
static void pool_fault_task(void *arg, int thread_id, int start, int end) {
    (void)arg; (void)start; (void)end;
    if (thread_id == 0) (void)xtc_thrd_sleep_ns(500LL * 1000000LL);
    else *g_bad_ptr = 1;
}

static void test_pool_segv_cb(const char *name, void *user) {
    (void)name; (void)user;
    if (!atomic_exchange(&g_fault_armed, 0)) return;
    ThreadPool *tp = g_fault_ctx->tp;
    threadpool_dispatch_chunked(tp, pool_fault_task, NULL, tp->num_threads, 1);
}

/* DAVROS_TEST_FAULT=blocking-segv: the fault runs on a thread of libxtc's
 * blocking pool, where a GPU step's wait runs (DvHost.wait_offload). */
static int blocking_fault_fn(void *arg) {
    (void)arg;
    *g_bad_ptr = 1;
    return 0;
}

static void test_blocking_segv_cb(const char *name, void *user) {
    (void)name; (void)user;
    if (atomic_exchange(&g_fault_armed, 0)) (void)xtc_blocking_submit(blocking_fault_fn, NULL);
}

/* The before_run callback of a DAVROS_TEST_FAULT that faults a device
 * step, or NULL. */
static xtc_inject_fn test_step_fault_cb(const char *tf) {
    if (!tf) return NULL;
    if (strcmp(tf, "abort") == 0) return test_abort_cb;
    if (strcmp(tf, "segv") == 0) return test_segv_cb;
    if (strcmp(tf, "free") == 0) return test_free_cb;
    if (strcmp(tf, "pool-segv") == 0) return test_pool_segv_cb;
    if (strcmp(tf, "blocking-segv") == 0) return test_blocking_segv_cb;
    return NULL;
}

/* DAVROS_TEST_LINK_FLUSH_MS=N: --isolate-engine's engine process writes
 * each frame to the server N ms late, so a step that ends the process
 * right after a job started would beat that job's STARTED to the server
 * if the engine did not wait for it (engine.c's sync_started). For
 * tests/e2e_engine_process.sh only. */
static int g_link_flush_ms;
static void test_link_flush_cb(const char *name, void *user) {
    (void)name; (void)user;
    (void)xtc_proc_sleep((int64_t)g_link_flush_ms * 1000000LL);
}

/* DAVROS_TEST_DOWN_MS=N: the server handles an engine process's DOWN N ms
 * late, as when the process is reaped only after its core is written
 * (minutes for a large model). What the server does meanwhile must come
 * from the channel's end notice. For tests/e2e_engine_process.sh only. */
static int g_child_down_ms;
static void test_child_down_cb(const char *name, void *user) {
    (void)name; (void)user;
    (void)xtc_proc_sleep((int64_t)g_child_down_ms * 1000000LL);
}

/* DAVROS_TEST_FAULT=update: the update server faults in init on every
 * start (contained: its services subtree restarts it after a delay that
 * doubles to 30 s, and never gives up). For tests/e2e_engine_restart.sh
 * only. */
static void test_crash_cb(const char *name, void *user) {
    (void)name; (void)user;
    *g_bad_ptr = 1;
}

/* DAVROS_TEST_STALL_MS=N: the device thread's next step after a request
 * containing "@@davros-stall@@" sleeps N ms before it runs, as a hung
 * kernel would (no forward pass ends). For tests/e2e_server_io.sh only. */
static int g_stall_ms;
static atomic_int g_stall_armed;

static void test_stall_cb(const char *name, void *user) {
    (void)name; (void)user;
    if (atomic_exchange(&g_stall_armed, 0))
        (void)xtc_thrd_sleep_ns((int64_t)g_stall_ms * 1000000LL);
}

/* DAVROS_TEST_KV_LOAD_MS=N: the disk KV store's every read takes N ms more
 * (the kvstore proc parks), as a slow disk would. For tests/e2e_kv_disk.sh. */
static int g_kv_load_ms;

static void test_kv_load_cb(const char *name, void *user) {
    (void)name; (void)user;
    (void)xtc_proc_sleep((int64_t)g_kv_load_ms * 1000000LL);
}

/* DAVROS_TEST_KV_WRITE_MS=N: the disk KV store's every checkpoint write
 * takes N ms more (the writer parks inside its masked write), as a slow
 * disk would. For tests/e2e_engine_process.sh. */
static int g_kv_write_ms;

static void test_kv_write_cb(const char *name, void *user) {
    (void)name; (void)user;
    (void)xtc_proc_sleep((int64_t)g_kv_write_ms * 1000000LL);
}

/* DAVROS_TEST_RETIRE_MS=N: an unloaded served model's parts are freed N ms
 * after its engine stops (the collector, on the blocking pool, sleeps), as
 * a slow driver teardown would. For tests/e2e_models.sh section 8. */
static int g_retire_ms;

static void test_retire_cb(const char *name, void *user) {
    (void)name; (void)user;
    (void)xtc_thrd_sleep_ns((int64_t)g_retire_ms * 1000000LL);
}

/* Arms the test fault (or stall) when body holds its marker; 1 when it armed one. */
static int api_test_fault_arm_if_marked(const char *body) {
    int armed = 0;
    if (g_fault_ctx && body && strstr(body, "@@davros-crash-engine@@")) {
        atomic_store(&g_fault_armed, 1);
        armed = 1;
    }
    if (g_stall_ms > 0 && body && strstr(body, "@@davros-stall@@")) {
        atomic_store(&g_stall_armed, 1);
        armed = 1;
    }
    return armed;
}

/* Returns 0, or -1 with *why set (400 naming "prompt"). Token-id prompts'
 * ids and lengths need the model, which is not known yet: request_ids_check
 * checks them once it is. */
static int prompt_list_parse(const char *body, PromptList *pl, const char **why) {
    memset(pl, 0, sizeof(*pl));
    char *s = json_field_string(body, "prompt");
    if (s) { pl->text[0] = s; pl->n = 1; return 0; }
    int n = json_field_token_prompts(body, "prompt", pl->ids, pl->n_ids, CHAT_MAX_N);
    if (n > 0) {
        pl->n = n;
        for (int i = 0; i < n; i++)
            if (pl->n_ids[i] == 0) { *why = "prompt is empty"; return -1; }
        return 0;
    }
    if (n == -2) { *why = "Too many prompts (the limit is 64)"; return -1; }
    if (n == -1) { *why = "prompt must be a string, strings, token ids, or arrays of token ids"; return -1; }
    n = json_field_string_list(body, "prompt", pl->text, CHAT_MAX_N);
    if (n > 0) { pl->n = n; return 0; }
    *why = n == 0 ? "prompt is empty"
         : strstr(body, "\"prompt\"") ? "prompt must be a string, strings, token ids, or arrays of token ids (at most 64)"
         : "Missing 'prompt'";
    return -1;
}

/* Gives cj a copy of prompt p of the list. Returns 0 or -1 (out of memory). */
static int prompt_take(ChatJob *cj, const PromptList *pl, int p) {
    if (pl->text[p]) {
        cj->prompt = strdup(pl->text[p]);
        cj->free_prompt = 1;
        return cj->prompt ? 0 : -1;
    }
    size_t bytes = (size_t)pl->n_ids[p] * sizeof(int);
    cj->prompt_ids = (int *)malloc(bytes);
    if (!cj->prompt_ids) return -1;
    memcpy(cj->prompt_ids, pl->ids[p], bytes);
    cj->n_prompt_ids = pl->n_ids[p];
    return 0;
}

/* 1 when every id is a token of the model's vocabulary. */
static int ids_in_vocab(const int *ids, int n, int vocab) {
    for (int i = 0; i < n; i++) if (ids[i] < 0 || ids[i] >= vocab) return 0;
    return 1;
}

/* The vocabulary requests may name ids of: the smaller of the model's and
 * its tokenizer's (api_vocab_size for the primary). */
static int view_vocab(const ModelView *mv) {
    int n = mv->cfg ? mv->cfg->vocab_size : 0;
    if (mv->tok && mv->tok->vocab_size < n) n = mv->tok->vocab_size;
    return n;
}

/* The checks of token ids against the model the request runs (chat_job_
 * model resolved it): logit_bias and stop_token_ids ids, and token-id
 * prompts' ids and lengths (pl: NULL or the list). Returns 0, or -1 with
 * *param and *why set (a 400). */
static int request_ids_check(const ChatJob *cj, const PromptList *pl, const char **param, const char **why) {
    int vocab = view_vocab(&cj->mv);
    const ChatRequest *req = &cj->req;
    *param = NULL;
    if (!ids_in_vocab(req->bias_ids, req->n_bias, vocab))
        *param = "logit_bias", *why = "logit_bias has a token id outside the vocabulary";
    else if (!ids_in_vocab(req->stop_ids, req->n_stop_ids, vocab))
        *param = "stop_token_ids", *why = "stop_token_ids has a token id outside the vocabulary";
    for (int i = 0; !*param && pl && i < pl->n; i++) {
        if (!pl->ids[i]) continue;
        if (pl->n_ids[i] > (cj->mv.cfg ? cj->mv.cfg->seq_len : 0)) *param = "prompt", *why = PROMPT_TOO_LONG;
        else if (!ids_in_vocab(pl->ids[i], pl->n_ids[i], vocab))
            *param = "prompt", *why = "prompt has a token id outside the vocabulary";
    }
    return *param ? -1 : 0;
}

/* Range and type checks that need the endpoint (vLLM's check_logprobs and
 * SamplingParams validation): sets req->invalid. */
static void request_check(ChatRequest *req, int completions) {
    if (req->min_tokens < 0)
        req->invalid = "min_tokens", req->invalid_why = "min_tokens must be >= 0";
    else if ((req->set_mask & CHAT_SET_MAX_TOKENS) && req->min_tokens > req->max_tokens)
        req->invalid = "min_tokens", req->invalid_why = "min_tokens must not exceed max_tokens";
    if (req->invalid) return;
    if (completions) {
        if (req->logprobs_kind == 1)
            req->invalid = "logprobs", req->invalid_why = "logprobs must be an integer (0..20) on /v1/completions";
        else if (req->logprobs_kind == 2 && (req->logprobs_value < 0 || req->logprobs_value > LOGPROB_TOP_MAX))
            req->invalid = "logprobs", req->invalid_why = "logprobs must be between 0 and 20";
        return;
    }
    if (req->logprobs_kind == 2)
        req->invalid = "logprobs", req->invalid_why = "logprobs must be a boolean on /v1/chat/completions";
    else if (req->top_logprobs < 0 || req->top_logprobs > LOGPROB_TOP_MAX)
        req->invalid = "top_logprobs", req->invalid_why = "top_logprobs must be between 0 and 20";
    else if (req->top_logprobs > 0 && req->logprobs_value != 1)
        req->invalid = "top_logprobs", req->invalid_why = "top_logprobs requires logprobs: true";
}

/* A ChatJob for one choice of this request, its request not parsed yet. */
static ChatJob *chat_job_new(ApiContext *ctx, int completions, const char *owner) {
    ChatJob *cj = (ChatJob *)calloc(1, sizeof(*cj));
    if (!cj) return NULL;
    cj->ctx = ctx;
    cj->owner = owner;
    cj->completions = completions;
    chat_request_init(&cj->req);
    return cj;
}

/* Parses body into cj->req (large bodies on the blocking pool). Returns the
 * parse result, or TN_ERR_BUSY when the pool is full (the caller answers). */
static TernaryError chat_job_parse(ChatJob *cj, const char *body, size_t body_len) {
    ParseCall pc = { cj, body, TN_OK };
    if (body_len > HTTP_PARSE_ON_POOL) {   /* image uploads */
        if (run_on_pool(pool_parse, &pc) != 0) return TN_ERR_BUSY;
    } else {
        pool_parse(&pc);
    }
    return (TernaryError)pc.rc;
}

static int choice_of(const ChatOut *o, const EngineJob *job) {
    for (int i = 0; i < o->n; i++) if (&o->ch[i].cj->job == job) return i;
    return -1;
}

/* Hands choices that have not run yet to the engine while fewer than cap are
 * in flight. Returns 0, or -1 when the engine refused (it is shutting down). */
static int admit_choices(ChatOut *o, int cap) {
    for (int i = 0; i < o->n && o->in_flight < cap; i++) {
        ChatChoice *ch = &o->ch[i];
        if (ch->finished || ch->job_state == CJ_ENGINE) continue;
        ch->cj->job.reject_status = 0;      /* a choice refused with 429 earlier goes again */
        ch->cj->job.reject_why = NULL;
        if (engine_admit(o->esh, &ch->cj->job) != 0) return -1;
        (void)xtc_tail_app(DV_TAIL_ADMIT, (uint64_t)i);
        ch->job_state = CJ_ENGINE;          /* until DONE / REJECTED hands it back */
        ch->admitted = 1;
        o->in_flight++;
    }
    return 0;
}

/* Choices that will not run any more (the request failed or was cancelled)
 * count as cancelled; a stream gets their finish chunks. */
static void close_unrun_choices(ChatOut *o) {
    for (int i = 0; i < o->n; i++) {
        ChatChoice *ch = &o->ch[i];
        if (ch->finished || ch->job_state == CJ_ENGINE) continue;
        ch->finished = 1;
        ch->cj->job.stats.finish_reason = GEN_FINISH_CANCELLED;
        chat_out_choice_done(o, i);
    }
}

static void send_invalid(Conn *c, const char *param, const char *why, const char *extra_headers) {
    send_invalid_status(c, 400, param, why, extra_headers);
}

static void send_invalid_status(Conn *c, int status, const char *param, const char *why,
                                const char *extra_headers) {
    /* why may quote the request (a schema keyword): escaped, not pasted. */
    JsonBuf jb;
    jb_init(&jb);
    if (c->ollama) {
        jb_raw(&jb, "{\"error\":"); jb_str(&jb, why); jb_raw(&jb, "}");
    } else {
        jb_raw(&jb, "{\"error\":{\"message\":"); jb_str(&jb, why);
        jb_raw(&jb, ",\"type\":\"invalid_request_error\",\"param\":"); jb_str(&jb, param);
        jb_raw(&jb, "}}");
    }
    char *eb = jb_finish(&jb);
    if (!eb) { send_error_ex(c, 500, "OOM", extra_headers); return; }
    c->out = eb;
    send_response_ex(c, status, "application/json", eb, 0, extra_headers);
    c->out = NULL;
    free(eb);
}

typedef struct {
    ChatJob    *cj;
    int         failed_tools;
    char        err[256];
} GrammarCall;

static int pool_grammar(void *arg) {
    GrammarCall *gc = (GrammarCall *)arg;
    const ChatRequest *req = &gc->cj->req;
    if (has_constraint(req)) {
        char *err = gc->err;
        size_t es = sizeof(gc->err);
        const char *gt = req->guided_text;
        GrammarRef *r = req->json_schema ? grammar_ref_from_schema(req->json_schema, err, es)
                      : req->guided_kind == GUIDED_REGEX ? grammar_ref_from_regex(gt, err, es)
                      : req->guided_kind == GUIDED_CHOICE ? grammar_ref_from_choices(gt, err, es)
                      : grammar_ref_from_gbnf(strdup(gt), err, es);
        if (r) {
            gc->cj->grammar = r;
            gc->cj->job.gp.grammar = r->grammar;
            (void)tokenizer_vocab_trie(gc->cj->mv.tok);
        }
        return 0;
    }
    gc->failed_tools = chat_job_tool_grammar(gc->cj, gc->err, sizeof(gc->err)) != 0;
    if (!gc->failed_tools) (void)tokenizer_vocab_trie(gc->cj->mv.tok);
    return 0;
}

/* Compiles the request's grammar (json_schema, or the tool calls of
 * tool_choice required / named) into cj->grammar, before admission.
 * Returns 0, 1 when refused (400 sent), or -1 when the pool is full (503
 * sent). */
static const char *constraint_name(const ChatRequest *req) {
    return req->json_schema ? "json_schema" : req->guided_kind == GUIDED_REGEX ? "regex"
         : req->guided_kind == GUIDED_CHOICE ? "choice" : "grammar";
}

static int chat_job_grammar(Conn *c, ChatJob *cj, const char *extra_headers) {
    int own = has_constraint(&cj->req);
    if (!own && !cj->tool_fmt) return 0;
    GrammarCall gc;
    memset(&gc, 0, sizeof(gc));
    gc.cj = cj;
    /* On the pool: a schema can be large, and the first grammar of a model
     * builds its vocabulary trie (tens of ms), which then is not done on
     * the device thread. */
    if (run_on_pool(pool_grammar, &gc) != 0) { (void)pool_busy(c, extra_headers); return -1; }
    if (own ? !cj->grammar : gc.failed_tools) {
        char why[320];
        const char *param = own ? cj->req.constraint_param : "tools";
        if (!param) param = "response_format";
        snprintf(why, sizeof(why), "%s %s: %s", param, own ? constraint_name(&cj->req) : "",
                 gc.err);
        if (!own) snprintf(why, sizeof(why), "tools: %s", gc.err);
        if (strstr(gc.err, "--grammar-memory-mb")) send_error_ex(c, 429, why, extra_headers);   /* the server's, not the request's */
        else send_invalid(c, param, why, extra_headers);
        return 1;
    }
    return 0;
}

/* /v1/responses, /v1/messages and Ollama's /api/chat and /api/generate: the
 * body as a chat body (on c->body), and for Responses the stored
 * conversation it continues (o->store_messages, with previous_response_id)
 * when the reply is to be stored. Ollama's request is in o->oq. Returns 0,
 * or 1 when a 400 was sent. */
static int dialect_body(Conn *c, ChatOut *o, int dialect, char **body, size_t *body_len,
                        const char *extra_headers, char *prev_id, size_t prev_id_size) {
    const char *param = NULL;
    char err[200];
    int stream = 0, store = 0;
    char *chat;
    if (dialect_is_ollama(dialect)) {
        chat = dialect_ollama_to_chat(*body, dialect == DIALECT_OLLAMA_GENERATE, &o->oq, &param,
                                      err, sizeof(err));
    } else if (dialect == DIALECT_MESSAGES) {
        chat = dialect_messages_to_chat(*body, &stream, &param, err, sizeof(err));
    } else {
        chat = dialect_responses_to_chat(*body, NULL, &stream, &store, prev_id, prev_id_size, &param, err,
                                         sizeof(err));
        char *prev = chat && prev_id[0] ? resp_store_get(prev_id, c->owner) : NULL;
        if (chat && prev_id[0] && !prev) {
            /* Unknown, dropped, or stored under another API key: one answer
             * for all three, a 404 as OpenAI gives for an unknown response. */
            free(chat);
            snprintf(err, sizeof(err), "previous_response_id %s was not found (davros keeps the last %d stored "
                     "responses)", prev_id, RESP_STORE_MAX);
            send_invalid_status(c, 404, "previous_response_id", err, extra_headers);
            return 1;
        } else if (prev) {
            free(chat);
            chat = dialect_responses_to_chat(*body, prev, &stream, &store, prev_id, prev_id_size, &param, err,
                                             sizeof(err));
        }
        /* The conversation this reply continues, as chat messages: the
         * translated body's own messages. */
        if (chat && store) {
            JsonValue *cv = json_value_parse(chat, strlen(chat), NULL, NULL, 0);
            o->store_messages = cv ? json_value_dump(json_value_get(cv, "messages")) : NULL;
            json_value_free(cv);
        }
        free(prev);
    }
    if (!chat) {
        if (param) send_invalid(c, param, err, extra_headers);
        else send_error_ex(c, 400, err, extra_headers);
        return 1;
    }
    *body_len = strlen(chat);
    *body = copy_body(c, chat, *body_len);
    free(chat);
    if (!*body) { send_error_ex(c, 500, "OOM", extra_headers); return 1; }
    return 0;
}

/* POST /v1/messages/count_tokens (row 3-109): the Messages body's prompt
 * tokens, {"input_tokens": N}, counted as /v1/messages would feed them:
 * the same translation, request build and tool setup, then the session's
 * own prompt build (template render and tokenization) on the blocking
 * pool, so the count equals that call's usage.input_tokens. */
typedef struct { ChatJob *cj; int n; } CountCall;

static int pool_count_tokens(void *arg) {
    CountCall *cc = (CountCall *)arg;
    ChatJob *cj = cc->cj;
    GenSession g;
    /* No MoEConfig: the prompt build needs none, and with one the prepare
     * resets the engine's expert-use counters. */
    cc->n = gen_session_prepare(&g, cj->mv.cfg, cj->mv.w, NULL, cj->mv.tok, NULL,
                                cj->job.prompt, &cj->job.gp, NULL, NULL) == 0 ? g.n_prompt : -1;
    gen_session_end(&g);
    return 0;
}

static void handle_count_tokens(Conn *c, const char *body_start, size_t body_len, ApiContext *ctx,
                                const char *extra_headers) {
    char *body = copy_body(c, body_start, body_len);
    if (!body) { send_error_ex(c, 500, "OOM", extra_headers); return; }
    const char *param = NULL;
    char err[200];
    char *chat = dialect_count_tokens_to_chat(body, &param, err, sizeof(err));
    if (!chat) {
        if (param) send_invalid(c, param, err, extra_headers);
        else send_error_ex(c, 400, err, extra_headers);
        return;
    }
    body_len = strlen(chat);
    body = copy_body(c, chat, body_len);
    free(chat);
    /* The job hangs off c->chat, so request_release frees it on every exit. */
    ChatOut *o = body ? c->chat = (ChatOut *)calloc(1, sizeof(*o)) : NULL;
    if (o) o->ch = (ChatChoice *)calloc(1, sizeof(ChatChoice));
    ChatJob *cj = o && o->ch ? chat_job_new(ctx, 0, c->owner) : NULL;
    if (!cj) { send_error_ex(c, 500, "OOM", extra_headers); return; }
    cj->dialect = DIALECT_MESSAGES;
    o->ch[0].cj = cj;
    o->ch[0].job_state = CJ_OURS;
    o->n = 1;
    TernaryError prc = chat_job_parse(cj, body, body_len);
    if (prc == TN_ERR_BUSY) { (void)pool_busy(c, extra_headers); return; }
    if (prc != TN_OK) {
        send_error_ex(c, 400, "Invalid JSON in request body", extra_headers);
        return;
    }
    if (!cj->req.invalid) request_check(&cj->req, 0);
    if (cj->req.invalid) {
        send_invalid(c, cj->req.invalid, cj->req.invalid_why, extra_headers);
        return;
    }
    if (cj->req.unsupported) {
        send_invalid(c, cj->req.unsupported, cj->req.unsupported_why, extra_headers);
        return;
    }
    const char *why = NULL;
    int st = chat_job_build(cj, &why);
    if (st != 0) {
        if (st >= 400 && st < 500 && cj->why_param)
            send_invalid_status(c, st, cj->why_param, why, extra_headers);
        else
            send_error_ex(c, st, why, extra_headers);
        return;
    }
    CountCall cc = { cj, -1 };
    if (run_on_pool(pool_count_tokens, &cc) != 0) { (void)pool_busy(c, extra_headers); return; }
    if (cc.n < 0) {
        send_invalid(c, "messages", "The messages do not render through the model's chat template, "
                     "or do not fit in its context", extra_headers);
        return;
    }
    char out[48];
    snprintf(out, sizeof(out), "{\"input_tokens\":%d}", cc.n);
    send_response_ex(c, 200, "application/json", out, 0, extra_headers);
}

static void handle_chat_completions(Conn *c, const char *body_start, size_t body_len,
                                    ApiContext *ctx, const char *extra_headers, int completions,
                                    int dialect) {
    int64_t t_arrival = xtc_clock_mono();   /* TTFT / e2e start: the body is read */
    if (ctx->cfg && ctx->cfg->is_encoder) {
        /* An encoder holds no decoder weights (gguf_loader.c). */
        send_error_ex(c, 501, api_systemone_supported(ctx)
                                  ? "This model is a decision model without text generation, use /v1/systemone"
                                  : "This model only produces embeddings (POST /v1/embeddings)", extra_headers);
        return;
    }
    if (ctx->cfg && ctx->cfg->pooling == ENC_POOL_RANK) {
        /* A causal reranker's converter keeps only the head's "yes" and "no"
         * rows of an untied LM head (Qwen3-Reranker-8B): its text would be
         * the tied table's, not the model's. */
        send_error_ex(c, 501, "This model is a reranker without text generation, use /v1/rerank",
                      extra_headers);
        return;
    }
    /* Everything below that the proc holds across a park hangs off c (body,
     * c->chat with the jobs and the reply text, c->out): request_release
     * frees it on every exit, so the early returns free nothing here. */
    char *body = copy_body(c, body_start, body_len);
    if (!body) { send_error_ex(c, 500, "OOM", extra_headers); return; }
    ChatOut *o = c->chat = (ChatOut *)calloc(1, sizeof(*o));
    if (o) o->ch = (ChatChoice *)calloc(CHAT_MAX_N, sizeof(ChatChoice));
    char prev_id[64] = "";
    if (o && o->ch && dialect != DIALECT_CHAT &&
        dialect_body(c, o, dialect, &body, &body_len, extra_headers, prev_id, sizeof(prev_id)) != 0)
        return;
    /* /api/generate's raw prompt runs as a completion: no template. */
    if (o && o->oq.raw) completions = 1;
    ChatJob *cj = o && o->ch ? chat_job_new(ctx, completions, c->owner) : NULL;
    if (!cj) { send_error_ex(c, 500, "OOM", extra_headers); return; }
    cj->session_hdr = c->session_hdr;
    cj->dialect = dialect;
    o->c = c; o->ctx = ctx; o->extra_headers = extra_headers;
    o->ch[0].cj = cj;
    o->ch[0].job_state = CJ_OURS;
    o->n = 1;
    TernaryError prc = chat_job_parse(cj, body, body_len);
    if (prc == TN_ERR_BUSY) { (void)pool_busy(c, extra_headers); return; }
    (void)api_test_fault_arm_if_marked(body);
    const char *prompt_why = NULL;
    int prompt_bad = 0;
    o->n_prompts = 1;
    if (completions && prc == TN_OK) {
        o->prompts = (PromptList *)calloc(1, sizeof(PromptList));
        if (!o->prompts) { send_error_ex(c, 500, "OOM", extra_headers); return; }
        prompt_bad = prompt_list_parse(body, o->prompts, &prompt_why) != 0;
        if (!prompt_bad) o->n_prompts = o->prompts->n;
        if (!prompt_bad && prompt_take(cj, o->prompts, 0) != 0) {
            send_error_ex(c, 500, "OOM", extra_headers);
            return;
        }
        int b = 0;
        if (json_field_bool(body, "echo", &b)) cj->echo = b;
    }
    if (completions && !cj->req.unsupported && cj->req.tools_json)
        cj->req.unsupported = "tools", cj->req.unsupported_why = "tools are only supported on /v1/chat/completions";
    if (completions && !cj->req.unsupported) {
        /* Completion-only fields davros does not implement. */
        char *sfx = json_field_string(body, "suffix");
        if (sfx && sfx[0])
            cj->req.unsupported = "suffix", cj->req.unsupported_why = "suffix is not supported";
        free(sfx);
    }
    if (prc != TN_OK) {
        send_error_ex(c, 400, "Invalid JSON in request body", extra_headers);
        return;
    }
    if (prompt_bad) { send_invalid(c, "prompt", prompt_why, extra_headers); return; }
    if (o->oq.ping) {
        /* Ollama's load: an empty prompt or no messages resolves (and with
         * --models-dir loads) the model and runs nothing. keep_alive is
         * accepted and not acted on (--keep-alive governs unloads), so even
         * keep_alive 0, Ollama's unload, answers "load". */
        const char *why = NULL;
        int st = prc == TN_OK ? chat_job_model(cj, &why) : 0;
        if (st) { send_invalid_status(c, st, "model", why, extra_headers); return; }
        char *ping = dialect_ollama_ping(dialect == DIALECT_OLLAMA_GENERATE, o->oq.model, "load");
        send_json_heap(c, 200, ping, extra_headers);
        return;
    }
    if (!completions && cj->req.num_messages == 0) {
        send_error_ex(c, 400, "No messages in request", extra_headers);
        return;
    }
    if (!cj->req.invalid)
        request_check(&cj->req, completions);
    if (!cj->req.invalid && (cj->req.n < 1 || cj->req.n > ctx->server_config.max_n))
        cj->req.invalid = "n", cj->req.invalid_why = "n must be between 1 and the server's --max-n";
    if (!cj->req.invalid && cj->req.n * o->n_prompts > CHAT_MAX_N)
        cj->req.invalid = "n", cj->req.invalid_why = "prompts x n may be at most 64 choices";
    /* max_tokens 0 asks for the echo alone (vLLM); otherwise it is the
     * server's default, as before. */
    int echo_only = cj->echo && (cj->req.set_mask & CHAT_SET_MAX_TOKENS) && cj->req.max_tokens == 0;
    if (cj->req.invalid) { send_invalid(c, cj->req.invalid, cj->req.invalid_why, extra_headers); return; }
    if (cj->req.unsupported && c->ollama) {
        send_invalid(c, cj->req.unsupported, cj->req.unsupported_why, extra_headers);
        return;
    }
    if (cj->req.unsupported) {
        /* A known field set to something this server cannot do: refuse it
         * (OpenAI error shape, "param" names the field) rather than return
         * output that silently ignores it. */
        char eb[384];
        snprintf(eb, sizeof(eb),
                 "{\"error\":{\"message\":\"%s\",\"type\":\"invalid_request_error\","
                 "\"param\":\"%s\",\"code\":\"unsupported_parameter\"}}",
                 cj->req.unsupported_why, cj->req.unsupported);
        send_response_ex(c, 400, "application/json", eb, 0, extra_headers);
        return;
    }
    const char *why = NULL;
    int st = chat_job_build(cj, &why);
    if (st != 0) {
        if (st >= 400 && st < 500 && cj->why_param) send_invalid_status(c, st, cj->why_param, why, extra_headers);
        else send_error_ex(c, st, why, extra_headers);
        return;
    }
    const char *id_param = NULL;
    if (request_ids_check(cj, completions ? o->prompts : NULL, &id_param, &why) != 0) {
        send_invalid(c, id_param, why, extra_headers);
        return;
    }
    if (chat_job_grammar(c, cj, extra_headers) != 0) return;
    if (echo_only) cj->job.gp.max_tokens = 0;
    int n = cj->req.n;
    if (n > 1 && dialect != DIALECT_CHAT) {   /* neither API has choices */
        send_invalid(c, "n", "n is not a field of this endpoint", extra_headers);
        return;
    }
    if ((n > 1 || o->n_prompts > 1) && (cj->job.best_of > 1 || cj->job.mcts.simulations > 0)) {
        send_invalid(c, "n", "several choices cannot be combined with best_of or mcts", extra_headers);
        return;
    }
    /* Choice i = prompt i / n, sample i % n (vLLM's order). Every choice but
     * the first is a job of its own, with the request parsed again (so each
     * job owns what it points at, engine.h), the same public id (the cancel
     * endpoint and the response name the request), seed + sample (vLLM's
     * parallel sampling) and its own piece tag. */
    int total = n * o->n_prompts;
    for (int i = 1; i < total; i++) {
        ChatJob *ci = chat_job_new(ctx, completions, c->owner);
        if (!ci) { send_error_ex(c, 500, "OOM", extra_headers); return; }
        ci->session_hdr = c->session_hdr;
        ci->dialect = dialect;
        o->ch[i].cj = ci;
        o->ch[i].job_state = CJ_OURS;
        o->n = i + 1;
        ci->echo = cj->echo;
        prc = chat_job_parse(ci, body, body_len);
        if (prc == TN_ERR_BUSY) { (void)pool_busy(c, extra_headers); return; }
        if (prc != TN_OK || (completions && prompt_take(ci, o->prompts, i / n) != 0) ||
            chat_job_build(ci, &why) != 0) {
            send_error_ex(c, 500, "Could not set up the request's choices", extra_headers);
            return;
        }
        snprintf(ci->job.public_id, sizeof(ci->job.public_id), "%s", cj->job.public_id);
        /* Unsigned, kept to 63 bits: a client seed near LLONG_MAX wraps
         * to a small one instead of overflowing (a negative seed would
         * mean "pick one at random"). */
        ci->job.gp.seed = (long long)(((unsigned long long)cj->job.gp.seed + (unsigned)(i % n)) & LLONG_MAX);
        ci->job.gp.piece_tag = (unsigned char)(i + 1);
        if (echo_only) ci->job.gp.max_tokens = 0;
        if (cj->grammar) {
            ci->grammar = grammar_ref_retain(cj->grammar);
            ci->job.gp.grammar = cj->grammar->grammar;
            ci->job.gp.grammar_think = cj->job.gp.grammar_think;
            ci->job.gp.grammar_trigger = cj->job.gp.grammar_trigger;
        }
    }
    free_body(c);
    snprintf(c->id, sizeof(c->id), "%s", cj->job.public_id);   /* xtc_proc_userdata */
    (void)xtc_proc_set_label(c->id);   /* /debug/procs, xtc_dump, the tail's LABEL event */
    (void)xtc_tail_app(DV_TAIL_REQUEST, req_trace_key(c->id));   /* /debug/trace?id= */

    o->eng_units = o->n;
    o->eng_prio = cj->job.priority;
    if (cj->mref) {
        /* A served model has one engine; the router's load counts are the
         * primary's engines'. */
        o->eng_units = 0;
        o->eng_k = 0;
        o->esh = cj->mv.engine;
    } else {
        o->eng_k = engine_for_job(ctx, &cj->job, &o->eng_units);
        o->esh = engine_at(ctx, o->eng_k);
    }
    xtc_pid_t eng = engine_lookup(o->esh);
    uint64_t eref = 0;
    /* No engine yet (it has not started), or a dead one (it is restarting:
     * the monitor's immediate DOWN sends us after the new one below). */
    if (xtc_pid_is_none(eng) && atomic_load(&ctx->running))
        eng = engine_wait_restart(o->esh, XTC_PID_NONE, ENGINE_RESTART_WAIT_NS);
    else if (!xtc_pid_is_none(eng) && xtc_monitor(eng, &eref) != XTC_OK)
        eng = XTC_PID_NONE;
    o->eref = eref;
    /* Monitored first: a DOWN of this engine then reaches us even if it dies
     * right after taking a job (its successor answers; see the DOWN case).
     * The jobs are admitted at the top of the loop below. */
    if (!atomic_load(&ctx->running) || xtc_pid_is_none(eng)) {
        send_error_ex(c, 503, "Server is shutting down", extra_headers);
        return;
    }
    /* Choices in flight at once: a batched job takes one unit, so up to the
     * engine's units run together; an exclusive one takes them all. */
    int cap = cj->job.kind == ENGINE_JOB_BATCHED && o->esh->capacity > 1 ? o->esh->capacity : 1;

    o->t_arrival = t_arrival;
    snprintf(o->ok_headers, sizeof(o->ok_headers), "%sX-Davros-Seed: %lld\r\n",
             extra_headers ? extra_headers : "", cj->job.gp.seed);
    o->created = (long long)time(NULL);
    o->stream = cj->req.stream;
    o->include_usage = cj->req.include_usage;
    if (dialect != DIALECT_CHAT) {
        /* Ollama's lines repeat the model as the request named it. */
        const char *model = dialect_is_ollama(dialect) && o->oq.model[0] ? o->oq.model : cj->mv.id;
        DialectInfo di = { dialect, o->stream, cj->job.public_id, model, o->created,
                           prev_id[0] ? prev_id : NULL };
        o->dl = dialect_out_new(&di);
        if (!o->dl) { send_error_ex(c, 500, "OOM", extra_headers); return; }
    }
    o->want_lp = cj->job.gp.token_logprobs;
    int rfmt = cj->req.reasoning_format >= 0 ? cj->req.reasoning_format : ctx->server_config.reasoning_format;
    const char *think_open = "<think>", *think_close = "</think>";
    const char *tmpl = cj->job.gp.chat_template ? cj->job.gp.chat_template
                     : cj->mv.tok ? cj->mv.tok->chat_template : NULL;
    (void)reason_split_template_tags(tmpl, &think_open, &think_close);
    o->think_open = think_open;
    /* Harmony (GPT-OSS) writes every reply in channels, tools or not: its
     * stream splits them (analysis to reasoning, final to content), so it
     * runs for every chat reply and takes the ReasonSplit's place.
     * Command-R7B wraps every answer in <|START_RESPONSE|> markers, which its
     * stream drops; its thinking block goes through the ReasonSplit first. */
    ToolFormat own = completions ? (ToolFormat)0 : tool_format_detect(tmpl, NULL);
    /* Inkling 2 writes every reply in message blocks, which its stream
     * splits as harmony's does (thinking to reasoning, text to content). */
    int harmony = own == TOOL_FMT_HARMONY || own == TOOL_FMT_INKLING;
    int tool_fmt = harmony || own == TOOL_FMT_COMMAND_R7B ? (int)own : cj->tool_fmt;
    for (int i = 0; i < o->n; i++) {
        o->ch[i].lp.stride = 1 + cj->job.gp.top_logprobs;
        if (!completions && !harmony && rfmt == REASONING_FORMAT_DEEPSEEK) {
            o->ch[i].rs = (ReasonSplit *)malloc(sizeof(ReasonSplit));
            if (!o->ch[i].rs) { send_error_ex(c, 500, "OOM", extra_headers); return; }
            reason_split_init_tags(o->ch[i].rs, 0, think_open, think_close);
        }
        if (!tool_fmt) continue;
        o->ch[i].ts = (ToolStream *)malloc(sizeof(ToolStream));
        if (!o->ch[i].ts) { send_error_ex(c, 500, "OOM", extra_headers); return; }
        tool_stream_init(o->ch[i].ts, (ToolFormat)tool_fmt,
                         rng_seed_from_string(cj->job.public_id) + (unsigned long long)i);
        o->ch[i].ts->keep_reasoning = rfmt == REASONING_FORMAT_DEEPSEEK;
        o->ch[i].ts->calls_off = !cj->tool_fmt;
        o->ch[i].ts->bare_calls = tool_template_bare_calls((ToolFormat)tool_fmt, tmpl);
        if (tool_stream_set_tools(o->ch[i].ts, cj->tools_json) != 0) {
            send_error_ex(c, 500, "OOM", extra_headers);
            return;
        }
    }
    /* stop: no more admissions (failed, cancelled, client gone). hold: a
     * choice was refused for lack of room while siblings run; it goes again
     * when one of them finishes. */
    int stop = 0, hold = 0, fail_status = 0, fail_retry = 0;
    const char *fail_why = NULL;
    for (;;) {
        if (!stop && !hold && !o->client_gone && admit_choices(o, cap) != 0) {
            stop = 1;
            fail_status = 503;
            fail_why = "Server is shutting down";
            cancel_own_jobs(o);
        }
        if (o->in_flight == 0) break;
        /* Wait for engine messages; also notice the client hanging up. */
        uint32_t rev = 0;
        int rc = o->client_gone ? XTC_E_INVAL
                               : xtc_proc_wait_fd(c->fd, XTC_IO_READABLE | XTC_IO_HUP | XTC_IO_ERR, -1, &rev);
        if (rc == XTC_OK && (rev & (XTC_IO_READABLE | XTC_IO_HUP | XTC_IO_ERR))) {
            char tmp[256];
            long nr = conn_probe(c->fd, tmp, sizeof(tmp));
            if (nr > 0) keep_extra(c, tmp, (size_t)nr);   /* a pipelined next request */
            if ((nr != CONN_NO_DATA && nr <= 0) || (rev & (XTC_IO_HUP | XTC_IO_ERR))) {   /* gone */
                o->client_gone = 1;
                cancel_own_jobs(o);
            }
        }
        void *msg = NULL;
        size_t sz = 0;
        int handed_back = 0;
        while (!handed_back && xtc_recv(&msg, &sz, o->client_gone ? -1 : 0) == XTC_OK) {
            xtc_down_info_t di = XTC_DOWN_INFO_INIT;
            uint8_t kind = sz ? ((uint8_t *)msg)[0] : 0;
            o->msg = msg;
            if (xtc_down_info(msg, sz, &di) == XTC_OK) {
                o->msg = NULL;
                xtc_free(msg);
                if (xtc_pid_eq(di.pid, eng)) {
                    /* The engine went down holding our jobs. Its successor
                     * finds them in the shared tables and hands them back
                     * (P3), so follow the restart. */
                    eng = engine_wait_restart(o->esh, eng, ENGINE_RESTART_WAIT_NS);
                    if (xtc_pid_is_none(eng)) {
                        /* shortcut: the jobs the engine holds are leaked
                         * (request_release leaves them): no engine came back
                         * (the app is stopping or gave up restarting), and the
                         * device may still hold one; the process is about to
                         * exit. */
                        req_log("the engine went down and none came back; answering 503");
                        c->keep = 0;   /* the engine may still send pieces of the leaked jobs */
                        if (!o->client_gone) {
                            if (!o->headers_sent) send_error_ex(c, 503, "Engine unavailable", extra_headers);
                            else if (!dialect_stream_error(o, "Engine unavailable", NULL, NULL))
                                send_sse_error(c, "Engine unavailable");
                        }
                        return;
                    }
                }
                continue;
            }
            int idx = kind != ENGINE_PIECES && sz >= sizeof(EngineJobMsg)
                      ? choice_of(o, ((EngineJobMsg *)msg)->job) : -1;
            if (kind == ENGINE_PIECES) {
                (void)xtc_tail_app(DV_TAIL_PIECES, (uint64_t)sz);
                chat_out_pieces(o, (const char *)msg + 1, sz - 1);
                XTC_INJECTION_POINT("davros.request.pieces");   /* tests: fault while the engine holds the job */
            } else if (kind == ENGINE_QUEUED && sz >= sizeof(EngineQueuedMsg)) {
                (void)xtc_tail_app(DV_TAIL_QUEUED, (uint64_t)((EngineQueuedMsg *)msg)->position);
                /* Phase 23 stage 1: streaming clients see their position
                 * (also a keep-alive). A failed write means they left.
                 * NDJSON has no comment line: an Ollama client waits. */
                if (o->stream && !o->client_gone && !c->ollama) {
                    chat_out_headers(o);
                    char line[64];
                    int ln = snprintf(line, sizeof(line), ": queued %d\n\n",
                                      ((EngineQueuedMsg *)msg)->position);
                    if (body_write(c, line, (size_t)ln, io_deadline(ctx)) != 0) {
                        o->client_gone = 1;
                        cancel_own_jobs(o);
                    }
                }
            } else if (kind == ENGINE_STARTED) {
                /* Its engine's core: the trace counts that core's steps. */
                (void)xtc_tail_app(DV_TAIL_STARTED, batch_core_trace_id(o->esh->core));
                if (!o->t_started) o->t_started = xtc_clock_mono();
                (void)xtc_proc_set_class(ctx->cls_stream);   /* tokens follow: latency class */
                /* The stream's 200 waits for the first token (chat_out_pieces)
                 * or the end: the prompt is rendered and tokenized after
                 * STARTED, and one that does not fit must still get its 400. */
            } else if ((kind == ENGINE_DONE || kind == ENGINE_REJECTED) && idx >= 0) {
                ChatChoice *ch = &o->ch[idx];
                ch->job_state = CJ_OURS;
                o->in_flight--;
                handed_back = 1;
                EngineJob *job = &ch->cj->job;
                if (job->stats.trace_steps > 0)   /* --isolate-engine: the engine process's count */
                    (void)xtc_tail_app(DV_TAIL_STEPS,
                                       DV_TAIL_STEP_DETAIL(job->stats.trace_rows,
                                                           job->stats.trace_steps));
                (void)xtc_tail_app(kind == ENGINE_DONE ? DV_TAIL_DONE : DV_TAIL_REJECTED,
                                   kind == ENGINE_DONE ? (uint64_t)idx
                                                       : (uint64_t)job->reject_status);
                if (kind == ENGINE_DONE) {
                    ch->finished = 1;
                    hold = 0;
                    GenFinishReason fr = job->stats.finish_reason;
                    ch->failed = fr == GEN_FINISH_ERROR;
                    if ((ch->failed || fr == GEN_FINISH_CANCELLED) && !stop) {
                        /* One choice failed, or was cancelled through the
                         * cancel endpoint (which names the shared id): the
                         * request ends, its other choices too. */
                        stop = 1;
                        cancel_own_jobs(o);
                    }
                    chat_out_choice_done(o, idx);
                } else if (job->reject_status == 429 && o->in_flight > 0 && !stop) {
                    hold = 1;   /* no room now: again when a sibling finishes */
                } else if (!stop || !fail_status) {
                    stop = 1;
                    fail_status = job->reject_status;
                    fail_why = job->reject_why;
                    fail_retry = job->retry_after_s;
                    metrics_record_rejection(&ctx->metrics, job->reject_status);
                    cancel_own_jobs(o);
                }
            }
            o->msg = NULL;
            xtc_free(msg);
        }
    }
    XTC_INJECTION_POINT("davros.request.done");   /* tests: fault once the job is ours again */
    if (fail_status) {
        if (!o->client_gone) {
            if (!o->headers_sent)
                send_error_retry(c, fail_status, fail_why, extra_headers, fail_retry);
            else if (!dialect_stream_error(o, fail_why, NULL, NULL)) send_sse_error(c, fail_why);
        }
        return;
    }
    close_unrun_choices(o);
    chat_out_finish(o);
}

/* --otlp-endpoint: a generation request's span starts when its route is
 * known, in the trace its traceparent names (or a new one). */
static void otlp_span_begin(Conn *c, const char *path, const char *traceparent) {
    if (!otlp_enabled()) return;
    memset(&c->span, 0, sizeof(c->span));
    (void)otlp_traceparent_parse(traceparent, c->span.trace_id, c->span.parent_id);
    if (otlp_span_ids(&c->span) != 0) return;
    c->span.start_unix_ns = xtc_clock_real();
    c->span.start_mono_ns = xtc_clock_mono();
    snprintf(c->span.name, sizeof(c->span.name), "POST %.40s", path);   /* the routes are short */
    c->span.ttft_s = c->span.queue_s = -1;
    c->span_on = 1;
}

/* A choice's tokens, while the request proc owns its job (request_release
 * calls it for each choice it has taken back from the engine). */
static void otlp_span_count(Conn *c, const ChatJob *cj) {
    const GenerationStats *gs = &cj->job.stats;
    if (gs->prompt_tokens > c->span.prompt_tokens) c->span.prompt_tokens = gs->prompt_tokens;
    c->span.completion_tokens += gs->completion_tokens;
}

/* The span's end and its timings, then the export queue. */
static void otlp_span_end(Conn *c, const ChatOut *o) {
    OtlpSpan *s = &c->span;
    c->span_on = 0;
    s->end_unix_ns = xtc_clock_real();
    s->status = c->status ? c->status : 500;   /* none sent: the proc faulted or was killed */
    snprintf(s->request_id, sizeof(s->request_id), "%s", c->id);
    if (o && o->t_first && o->t_arrival) s->ttft_s = (double)(o->t_first - o->t_arrival) / 1e9;
    if (o && o->t_started && o->t_arrival) s->queue_s = (double)(o->t_started - o->t_arrival) / 1e9;
    otlp_submit(s);   /* an encoder route's queue_s and prompt_tokens: exclusive_wait */
}

/* ── Per-connection request proc ─────────────────────────────────────────── */

/* The request head parser is api/http_request.c. */
/* Reads one request, after any bytes a previous request read past its
 * end: the head, parsed once by http_parse into *req, then the
 * Content-Length bytes of body it names (none without the header). Returns
 * the buffer (NUL-terminated at the request's end, req->body into it; bytes
 * after it go to Conn.extra), or NULL after answering 400, 413 or 501
 * (the connection then closes: what follows cannot be framed) or giving up
 * (EOF, deadline). */
static char *read_request(Conn *c, HttpRequest *req) {
    size_t cap = HTTP_RECV_BUF, total = 0, end = 0;
    while (cap < c->extra_len + 1024) cap *= 2;
    char *buf = (char *)req_alloc(c, cap);
    c->recv_buf = buf;                   /* the Conn owns it from here */
    c->keep = 0;                         /* until the request says otherwise */
    if (!buf) return NULL;
    if (c->extra_len) memcpy(buf, c->extra, c->extra_len);
    total = c->extra_len;
    buf[total] = '\0';
    free(c->extra);
    c->extra = NULL;
    c->extra_len = 0;
    int64_t dl = io_deadline(c->ctx);
    long head = 0;
    size_t scan = 0;
    int status = 0;
    for (;;) {
        if (!head) {
            head = http_head_length(buf, total, &scan);
            if (head < 0) { status = 400; break; }
            if (head > 0) {
                status = http_parse(buf, req);
                if (status) break;
                end = (size_t)head + (size_t)(req->content_length > 0 ? req->content_length : 0);
            }
        }
        if (head && total >= end) break;
        if (cap - total < 1024) {
            size_t new_cap = cap * 2;
            if (new_cap > HTTP_MAX_BODY_BYTES + 8192) { status = 413; break; }
            char *nb = (char *)req_alloc(c, new_cap);   /* an mctx has no realloc */
            if (!nb) return NULL;
            memcpy(nb, buf, total + 1);
            req_free(c, buf);
            buf = c->recv_buf = nb;
            cap = new_cap;
        }
        long n = conn_read_some(c->fd, buf + total, cap - total - 1, dl);
        if (n <= 0) return NULL;
        total += (size_t)n;
        buf[total] = '\0';
    }
    if (status) {
        const char *msg = "Malformed HTTP request";
        if (status == 413) msg = "Request body too large";
        if (status == 501)
            msg = "Transfer-Encoding request bodies are not supported; send Content-Length";
        send_error(c, status, msg);
        return NULL;
    }
    keep_extra(c, buf + end, total - end);
    buf[end] = '\0';
    req->body = buf + head;
    req->body_len = end - (size_t)head;
    return buf;
}

/* ── Ollama's native routes (row 3-98, api/ollama_api.h) ─────────────────────── */

static int run_rows(Conn *c, ApiContext *ctx, EngineJob **rows, int n, const char *id_prefix,
                    int *status, const char *extra_headers);
static int exclusive_wait(Conn *c, ApiContext *ctx, EngineJob *job, const char *id_prefix,
                          const char *extra_headers);

/* A model listing or show on the blocking pool: it stats and lists files. */
typedef struct {
    ApiContext *ctx;
    int         which;      /* 0 tags, 1 ps, 2 show */
    const char *name;       /* show: the model */
    int         verbose;
    int         status;
    char       *json;
} OllamaCall;

static int pool_ollama(void *arg) {
    OllamaCall *p = (OllamaCall *)arg;
    p->status = 200;
    if (p->which == 2) p->json = ollama_show_json(p->ctx, p->name, p->verbose, &p->status);
    else p->json = ollama_models_json(p->ctx, p->which == 1);
    return 0;
}

/* GET /api/tags (which 0), /api/ps (1), POST /api/show (2). */
static int handle_ollama_models(Conn *c, ApiContext *ctx, int which, const char *body,
                                const char *extra_headers) {
    char *name = which == 2 ? json_field_string(body, "model") : NULL;
    if (which == 2 && !name) name = json_field_string(body, "name");   /* the older field */
    int verbose = 0;
    if (which == 2) (void)json_field_bool(body, "verbose", &verbose);
    OllamaCall pc = { ctx, which, name, verbose, 500, NULL };
    int busy = run_on_pool(pool_ollama, &pc);
    free(name);
    if (busy) return pool_busy(c, extra_headers);
    send_json_heap(c, pc.status, pc.json, extra_headers);
    return pc.status;
}

/* POST /api/embed: the body as /v1/embeddings', run as that route runs it,
 * the reply in Ollama's shape. */
static int handle_ollama_embed(Conn *c, const HttpRequest *req, ApiContext *ctx,
                               const char *extra_headers) {
    int64_t t0 = xtc_clock_mono();
    char model[CHAT_MAX_MODEL_LEN], why[200];
    const char *param = NULL;
    char *oai = ollama_embed_to_openai(req->body, model, sizeof(model), &param, why, sizeof(why));
    if (!oai) { send_invalid(c, param ? param : "input", why, extra_headers); return 400; }
    int status = 400;
    const char *ewhy = NULL;
    EmbedJob *ej = api_embeddings_parse(ctx, oai, strlen(oai), &status, &ewhy, &param);
    free(oai);
    if (!ej) {
        if (status == 400) send_invalid(c, param, ewhy, extra_headers);
        else send_error_ex(c, status, ewhy, extra_headers);
        return status;
    }
    int r;
    if (api_embeddings_batched(ctx)) {
        int n = 0;
        EngineJob **rows = api_embeddings_rows(ej, &n);
        r = run_rows(c, ctx, rows, n, "embd", &status, extra_headers);
        if (r == 1) api_embeddings_rows_done(ctx, ej, 1);
    } else {
        EngineJob *job = api_embeddings_job(ej);
        r = exclusive_wait(c, ctx, job, "embd", extra_headers);
        if (r == 2) status = job->reject_status ? job->reject_status : 503;
        else if (r != 1 && r != -503) status = r;
    }
    if (r == -503) return 503;   /* leaked with the stopping engine */
    if (r != 1) { api_embeddings_free(ej); return status; }
    char *json = api_embeddings_reply(ctx, ej, &status);
    api_embeddings_free(ej);
    if (status != 200) {
        JsonValue *ev = json ? json_value_parse(json, strlen(json), NULL, NULL, 0) : NULL;
        const JsonValue *m = json_value_get(json_value_get(ev, "error"), "message");
        send_error_ex(c, status, m && m->type == JV_STR ? m->s : "embedding failed", extra_headers);
        json_value_free(ev);
        free(json);
        return status;
    }
    char *out = ollama_embed_json(json, model, xtc_clock_mono() - t0);
    free(json);
    send_json_heap(c, out ? 200 : 500, out, extra_headers);
    return out ? 200 : 500;
}

static int handle_ollama(Conn *c, const HttpRequest *req, ApiContext *ctx,
                         const char *extra_headers, int get, int post) {
    const char *p = req->path + 5;
    /* A span for each generation request, as the OpenAI routes have. */
    if (post && (strcmp(p, "chat") == 0 || strcmp(p, "generate") == 0 || strcmp(p, "embed") == 0))
        otlp_span_begin(c, req->path, req->traceparent);
    if (post && (strcmp(p, "chat") == 0 || strcmp(p, "generate") == 0)) {
        int dialect = p[0] == 'c' ? DIALECT_OLLAMA_CHAT : DIALECT_OLLAMA_GENERATE;
        handle_chat_completions(c, req->body, req->body_len, ctx, extra_headers, 0, dialect);
        return c->status ? c->status : 200;
    }
    if (post && strcmp(p, "embed") == 0) return handle_ollama_embed(c, req, ctx, extra_headers);
    if (get && strcmp(p, "tags") == 0) return handle_ollama_models(c, ctx, 0, NULL, extra_headers);
    if (get && strcmp(p, "ps") == 0) return handle_ollama_models(c, ctx, 1, NULL, extra_headers);
    if (post && strcmp(p, "show") == 0)
        return handle_ollama_models(c, ctx, 2, req->body, extra_headers);
    if (get && strcmp(p, "version") == 0) {
        const char *v = ctx->update.current[0] ? ctx->update.current : "dev";
        send_json_heap(c, 200, ollama_version_json(v), extra_headers);
        return 200;
    }
    /* pull, push, create, copy, delete, blobs, the old /api/embeddings:
     * a server of davros's does not manage models. */
    send_error_ex(c, 404, "Not found: davros serves /api/chat, /api/generate, /api/embed, "
                  "/api/tags, /api/show, /api/ps and /api/version of Ollama's API", extra_headers);
    return 404;
}

static void handle_connection(Conn *c) {
    ApiContext *ctx = c->ctx;
    HttpRequest req;
    if (!read_request(c, &req)) return;   /* the buffer is c's (freed when the proc exits) */
    /* The request is in: from here the shutdown drain waits for this proc. */
    (void)xtc_pg_unsubscribe(xtc_app_registry(ctx->app), REQ_GROUP_READING, xtc_self());

    /* Keep-alive (HTTP/1.1's default, an HTTP/1.0 client's opt-in) while
     * the connection has requests left and the server is not stopping. */
    const ServerConfig *scfg = &ctx->server_config;
    c->keep = (req.http11 ? !req.conn_close : req.conn_keep) && scfg->keepalive_timeout_s > 0 &&
              c->served + 1 < scfg->keepalive_requests && atomic_load(&ctx->running) &&
              !atomic_load(&ctx->engine.shutdown);

    /* ── CORS + auth gate (applied ahead of dispatch; /health always open) ── */
    char extra_headers[512];
    extra_headers[0] = '\0';
    if (ctx->server_config.cors.enabled) {
        cors_format_headers(&ctx->server_config.cors,
                            req.has_origin ? req.origin : NULL,
                            extra_headers, sizeof(extra_headers));
    }
    int is_health = (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/health") == 0);
    int is_ready = (strcmp(req.method, "GET") == 0 && strcmp(req.path, "/ready") == 0);
    int is_load = strcmp(req.method, "GET") == 0 && strncmp(req.path, "/load", 5) == 0 &&
                  (req.path[5] == '\0' || req.path[5] == '?');
    if (strcmp(req.method, "OPTIONS") == 0) {
        send_response_ex(c, 204, "text/plain", NULL, 0, extra_headers);
        return;
    }
    if (!is_health && !is_ready && !is_load &&
        !auth_check_request(&ctx->server_config.auth,
                            req.has_authorization ? req.authorization : NULL)) {
        metrics_record_request(&ctx->metrics, 401);
        send_error_ex(c, 401, "Unauthorized", extra_headers);
        return;
    }
    auth_request_owner(&ctx->server_config.auth, req.has_authorization ? req.authorization : NULL, c->owner);
    snprintf(c->session_hdr, sizeof(c->session_hdr), "%s", req.session_id);

    /* ── Route dispatch ──────────────────────────────────────────────────── */
    int status = 200;
    int get = strcmp(req.method, "GET") == 0, post = strcmp(req.method, "POST") == 0;
    if (ctx->server_config.batch_routes_only && !is_health && !(post && api_batch_route(req.path))) {
        metrics_record_request(&ctx->metrics, 404);
        send_error_ex(c, 404, "davros batch serves only its batch routes", extra_headers);
        return;
    }
    if (get && strcmp(req.path, "/v1/models") == 0) {
        handle_get_models(c, ctx, extra_headers);
    } else if (get && strcmp(req.path, "/v1/config") == 0) {
        handle_get_config(c, ctx, extra_headers);
    } else if (post && strcmp(req.path, "/v1/config/defaults") == 0) {
        status = handle_config_save(c, req.body, req.body_len, req.content_type,
                                    req.has_origin ? req.origin : NULL, req.host, ctx, extra_headers);
    } else if (get && strcmp(req.path, "/v1/update") == 0) {
        handle_update(c, ctx, 0, extra_headers);
    } else if (post && strcmp(req.path, "/v1/update/check") == 0) {
        handle_update(c, ctx, 1, extra_headers);
    } else if (get && strcmp(req.path, "/v1/prompt_cache") == 0) {
        handle_prompt_cache_stats(c, ctx, extra_headers);
    } else if (post && strcmp(req.path, "/v1/prompt_cache/clear") == 0) {
        status = handle_prompt_cache_clear(c, ctx, extra_headers);
    } else if (get && strcmp(req.path, "/v1/lora") == 0) {
        send_json_heap(c, 200, api_lora_list(ctx), extra_headers);
    } else if (post && strcmp(req.path, "/v1/lora/load") == 0) {
        status = handle_lora(c, req.body, req.body_len, ctx, extra_headers, 0);
    } else if (post && strcmp(req.path, "/v1/lora/unload") == 0) {
        status = handle_lora(c, req.body, req.body_len, ctx, extra_headers, 1);
    } else if (post && strcmp(req.path, "/v1/models/load") == 0) {
        status = handle_models(c, req.body, req.body_len, ctx, extra_headers, 0);
    } else if (post && strcmp(req.path, "/v1/models/unload") == 0) {
        status = handle_models(c, req.body, req.body_len, ctx, extra_headers, 1);
    } else if (post && strcmp(req.path, "/v1/watermark/detect") == 0) {
        status = handle_watermark_detect(c, req.body, req.body_len, ctx, extra_headers);
    } else if (is_health) {
        /* Always available, regardless of --web-ui — distinct from "/". */
        handle_health(c, extra_headers);
    } else if (is_ready) {
        status = handle_ready(c, ctx, extra_headers);
    } else if (is_load) {
        status = handle_load(c, ctx, req.path + 5, extra_headers);
    } else if (get && strcmp(req.path, "/metrics") == 0) {
        if (ctx->server_config.metrics.enabled) {
            handle_get_metrics(c, ctx, extra_headers);
        } else {
            status = 404;
            send_error_ex(c, 404, "Metrics disabled (start with --metrics)", extra_headers);
        }
    } else if (get && strncmp(req.path, "/v1/kv_events", 13) == 0 &&
               (req.path[13] == '\0' || req.path[13] == '?')) {
        status = handle_kv_events(c, ctx, req.path + 13, req.last_event_id, extra_headers);
    } else if (get && strcmp(req.path, "/v1/kv_blocks") == 0) {
        status = handle_kv_blocks(c, ctx, extra_headers);
    } else if (get && strncmp(req.path, "/debug/", 7) == 0) {
        status = handle_debug(c, ctx, req.path + 7, extra_headers);
    } else if (get && strcmp(req.path, "/docs") == 0) {
        handle_get_docs(c, extra_headers);
    } else if (get && strcmp(req.path, "/openapi.json") == 0) {
        handle_get_openapi(c, extra_headers);
    } else if (post && strcmp(req.path, "/v1/chat/completions") == 0) {
        otlp_span_begin(c, req.path, req.traceparent);
        handle_chat_completions(c, req.body, req.body_len, ctx, extra_headers, 0, DIALECT_CHAT);
    } else if (post && strcmp(req.path, "/v1/completions") == 0) {
        otlp_span_begin(c, req.path, req.traceparent);
        handle_chat_completions(c, req.body, req.body_len, ctx, extra_headers, 1, DIALECT_CHAT);
    } else if (get && strncmp(req.path, "/v1/responses/", 14) == 0) {
        status = handle_get_response(c, req.path + 14, extra_headers);
    } else if (post && strcmp(req.path, "/v1/responses") == 0) {
        otlp_span_begin(c, req.path, req.traceparent);
        handle_chat_completions(c, req.body, req.body_len, ctx, extra_headers, 0, DIALECT_RESPONSES);
    } else if (post && strcmp(req.path, "/v1/messages/count_tokens") == 0) {
        handle_count_tokens(c, req.body, req.body_len, ctx, extra_headers);
    } else if (post && strcmp(req.path, "/v1/messages") == 0) {
        otlp_span_begin(c, req.path, req.traceparent);
        handle_chat_completions(c, req.body, req.body_len, ctx, extra_headers, 0, DIALECT_MESSAGES);
    } else if (strncmp(req.path, "/api/", 5) == 0) {
        c->ollama = 1;
        status = handle_ollama(c, &req, ctx, extra_headers, get, post);
    } else if (post && strcmp(req.path, "/v1/embeddings") == 0) {
        otlp_span_begin(c, req.path, req.traceparent);
        status = handle_embeddings(c, req.body, req.body_len, ctx, extra_headers);
    } else if (post && strcmp(req.path, "/v1/systemone") == 0) {
        otlp_span_begin(c, req.path, req.traceparent);
        status = handle_systemone(c, req.body, req.body_len, ctx, 0, extra_headers);
    } else if (post && strcmp(req.path, "/v1/systemone/batch") == 0) {
        otlp_span_begin(c, req.path, req.traceparent);
        status = handle_systemone(c, req.body, req.body_len, ctx, 1, extra_headers);
    } else if (post && (strcmp(req.path, "/v1/rerank") == 0 || strcmp(req.path, "/rerank") == 0 ||
                        strcmp(req.path, "/v1/reranking") == 0 || strcmp(req.path, "/reranking") == 0)) {
        otlp_span_begin(c, req.path, req.traceparent);
        status = handle_rerank(c, req.body, req.body_len, ctx, extra_headers);
    } else if (post && strcmp(req.path, "/tokenize") == 0) {
        status = handle_tokenize(c, req.body, req.body_len, ctx, extra_headers, 0);
    } else if (post && strcmp(req.path, "/detokenize") == 0) {
        status = handle_tokenize(c, req.body, req.body_len, ctx, extra_headers, 1);
    } else if (post && strcmp(req.path, "/v1/chat/completions/cancel") == 0) {
        handle_cancel(c, req.body, req.body_len, ctx, extra_headers);
    } else if (get && ctx->server_config.web_ui != WEBUI_MODE_OFF) {
        /* Web UI (Phase 22.2): "/" and files under "/assets/", after every
         * API route so nothing above is shadowed. Other unmatched GETs fall
         * through here for client-side SPA routing. Files from --static-dir
         * are read with xtc_aio, which parks this proc, not a pool thread.
         * shortcut: these replies say Connection: close (static_assets.c
         * writes its own headers); keep them alive if the web UI's page
         * loads show up in a profile. */
        c->keep = 0;
        status = static_assets_serve_dl(c->fd, req.path, &ctx->server_config, extra_headers,
                                        io_deadline(ctx));
    } else {
        status = 404;
        send_error_ex(c, 404, "Not found", extra_headers);
    }
    metrics_record_request(&ctx->metrics, status);
}

/* Admits an exclusive job (embeddings, systemone, rerank) to engine 0 and
 * waits for it to come back, following a restart. A client that hangs up
 * cancels the job (it stops before its next input); the engine still
 * hands it back, and only then may it be freed. Returns 1 (DONE), 2
 * (REJECTED: job->reject_status / reject_why), 499 (the client is gone:
 * the caller frees the job and answers nothing), or 503 (shutting down or
 * no engine: an error was sent; with no engine the job is leaked, since
 * the process is stopping: -503, the caller must not free it); a 503
 * before admission leaves the job to the caller. */
/* Prompt-only jobs (decoder embeddings and causal rerank, ROADMAP 3.21/
 * 5.9): jobs[0..n) are ENGINE_JOB_BATCHED, one per input, each pooling
 * into its own gp.pool_out; they run in the batch core beside generation.
 * At most the engine's slots are admitted at a time, the rest as each one
 * finishes; a hang-up cancels every admitted job. Returns 1 when every job
 * was DONE, 2 when one was REJECTED (its status in *status), 499 on a
 * hang-up, or -503 when no engine came back (the jobs are leaked, the
 * process is stopping: the caller must not free them). The first job's
 * public_id names the request. */
static int batched_wait(Conn *c, ApiContext *ctx, EngineJob *const *jobs, int n,
                        const char *id_prefix, int *status, const char *extra_headers) {
    const int64_t t_arrival = xtc_clock_mono();
    for (int i = 0; i < n; i++) {
        jobs[i]->requester = xtc_self();
        snprintf(jobs[i]->public_id, sizeof(jobs[i]->public_id), "%s-%llx-%d", id_prefix,
                 (unsigned long long)t_arrival, i);
    }
    snprintf(c->id, sizeof(c->id), "%s", jobs[0]->public_id);
    (void)xtc_proc_set_label(c->id);
    (void)xtc_tail_app(DV_TAIL_REQUEST, req_trace_key(c->id));
    EngineShared *esh = engine_at(ctx, 0);
    xtc_pid_t eng = engine_lookup(esh);
    uint64_t eref = 0;
    if (xtc_pid_is_none(eng) && atomic_load(&ctx->running))
        eng = engine_wait_restart(esh, XTC_PID_NONE, ENGINE_RESTART_WAIT_NS);
    else if (!xtc_pid_is_none(eng) && xtc_monitor(eng, &eref) != XTC_OK)
        eng = XTC_PID_NONE;
    const int cap = esh->capacity > 1 ? esh->capacity : 1;
    int admitted = 0, done = 0, rc = 1, gone = 0;
    while (done < admitted || (admitted < n && rc == 1 && !gone)) {
        while (admitted < n && admitted - done < cap && rc == 1 && !gone) {
            if (!atomic_load(&ctx->running) || xtc_pid_is_none(eng) ||
                engine_admit(esh, jobs[admitted]) != 0) {
                rc = admitted == 0 ? -503 : 2;
                *status = 503;
                break;
            }
            admitted++;
        }
        if (done >= admitted) break;
        uint32_t rev = 0;
        const uint32_t ev = XTC_IO_READABLE | XTC_IO_HUP | XTC_IO_ERR;
        if (!gone && xtc_proc_wait_fd(c->fd, ev, -1, &rev) == XTC_OK && (rev & ev)) {
            char tmp[256];
            long nr = conn_probe(c->fd, tmp, sizeof(tmp));
            if (nr > 0) keep_extra(c, tmp, (size_t)nr);
            if ((nr != CONN_NO_DATA && nr <= 0) || (rev & (XTC_IO_HUP | XTC_IO_ERR))) {
                gone = 1;
                rc = 499;
                for (int i = 0; i < admitted; i++) {
                    atomic_store(&jobs[i]->cancel, 1);
                    EngineCancelMsg cm;
                    memset(&cm, 0, sizeof(cm));
                    cm.kind = ENGINE_CANCEL;
                    cm.reply_to = xtc_self();
                    snprintf(cm.public_id, sizeof(cm.public_id), "%s", jobs[i]->public_id);
                    cm.job = jobs[i];
                    (void)xtc_send(eng, &cm, sizeof(cm));
                }
            }
        }
        void *m = NULL;
        size_t sz = 0;
        while (done < admitted && xtc_recv(&m, &sz, gone ? -1 : 0) == XTC_OK) {
            xtc_down_info_t di = XTC_DOWN_INFO_INIT;
            const uint8_t kind = sz ? ((uint8_t *)m)[0] : 0;
            if (xtc_down_info(m, sz, &di) == XTC_OK) {
                if (xtc_pid_eq(di.pid, eng)) {
                    eng = engine_wait_restart(esh, eng, ENGINE_RESTART_WAIT_NS);
                    if (xtc_pid_is_none(eng)) { xtc_free(m); rc = -503; goto out; }
                }
            } else if ((kind == ENGINE_DONE || kind == ENGINE_REJECTED) &&
                       sz >= sizeof(EngineJobMsg)) {
                const EngineJob *j = ((EngineJobMsg *)m)->job;
                for (int i = 0; i < admitted; i++)
                    if (jobs[i] == j) {
                        done++;
                        if (kind == ENGINE_REJECTED && rc == 1) {
                            rc = 2;
                            *status = j->reject_status ? j->reject_status : 503;
                        }
                    }
            }
            xtc_free(m);
        }
    }
out:
    if (eref) (void)xtc_demonitor(eref, XTC_DEMONITOR_FLUSH);
    c->span.queue_s = (double)(xtc_clock_mono() - t_arrival) / 1e9;
    if (rc == -503) {
        c->keep = 0;
        send_error_ex(c, 503, "Engine unavailable", extra_headers);
    }
    return rc;
}

/* batched_wait over rows[0..n) (NULL: out of memory), which it frees; on
 * anything but 1 the error went out (or the client left) and *status says
 * which, except -503, where the jobs are leaked with the stopping engine. */
static int run_rows(Conn *c, ApiContext *ctx, EngineJob **rows, int n, const char *id_prefix,
                    int *status, const char *extra_headers) {
    if (!rows) {
        *status = 500;
        send_error_ex(c, 500, "out of memory", extra_headers);
        return 500;
    }
    *status = 500;
    const int r = batched_wait(c, ctx, rows, n, id_prefix, status, extra_headers);
    free(rows);
    if (r == 2) send_error_ex(c, *status, "The engine refused the request", extra_headers);
    else if (r == 499) *status = 499;
    else if (r == -503) *status = 503;
    return r;
}

static int exclusive_wait(Conn *c, ApiContext *ctx, EngineJob *job, const char *id_prefix,
                          const char *extra_headers) {
    job->requester = xtc_self();
    const int64_t t_arrival = xtc_clock_mono();
    snprintf(job->public_id, sizeof(job->public_id), "%s-%llx", id_prefix,
             (unsigned long long)t_arrival);
    snprintf(c->id, sizeof(c->id), "%s", job->public_id);   /* req_log, the span, /debug/procs */
    (void)xtc_proc_set_label(c->id);
    (void)xtc_tail_app(DV_TAIL_REQUEST, req_trace_key(c->id));
    c->span.prompt_tokens = job->stats.prompt_tokens;   /* the parse counted them */
    gen_params_default(&job->gp);
    int units = job->kind == ENGINE_JOB_BATCHED ? 1 : 0;
    const int eng_k = engine_for_job(ctx, job, &units);
    EngineShared *esh = engine_at(ctx, eng_k);
    xtc_pid_t eng = engine_lookup(esh);
    uint64_t eref = 0;
    if (xtc_pid_is_none(eng) && atomic_load(&ctx->running))
        eng = engine_wait_restart(esh, XTC_PID_NONE, ENGINE_RESTART_WAIT_NS);
    else if (!xtc_pid_is_none(eng) && xtc_monitor(eng, &eref) != XTC_OK)
        eng = XTC_PID_NONE;
    if (!atomic_load(&ctx->running) || xtc_pid_is_none(eng) || engine_admit(esh, job) != 0) {
        if (eref) (void)xtc_demonitor(eref, XTC_DEMONITOR_FLUSH);
        send_error_ex(c, 503, "Server is shutting down", extra_headers);
        return 503;
    }
    (void)xtc_tail_app(DV_TAIL_ADMIT, 0);
    int got = 0, gone = 0;
    while (!got) {
        uint32_t rev = 0;
        int rc = gone ? XTC_E_INVAL
                      : xtc_proc_wait_fd(c->fd, XTC_IO_READABLE | XTC_IO_HUP | XTC_IO_ERR, -1, &rev);
        if (rc == XTC_OK && (rev & (XTC_IO_READABLE | XTC_IO_HUP | XTC_IO_ERR))) {
            char tmp[256];
            long nr = conn_probe(c->fd, tmp, sizeof(tmp));
            if (nr > 0) keep_extra(c, tmp, (size_t)nr);   /* a pipelined next request */
            if ((nr != CONN_NO_DATA && nr <= 0) || (rev & (XTC_IO_HUP | XTC_IO_ERR))) {   /* gone */
                gone = 1;
                atomic_store(&job->cancel, 1);
                EngineCancelMsg cm;
                memset(&cm, 0, sizeof(cm));
                cm.kind = ENGINE_CANCEL;
                cm.reply_to = xtc_self();
                snprintf(cm.public_id, sizeof(cm.public_id), "%s", job->public_id);
                cm.job = job;
                (void)xtc_send(eng, &cm, sizeof(cm));
            }
        }
        void *m = NULL;
        size_t sz = 0;
        while (!got && xtc_recv(&m, &sz, gone ? -1 : 0) == XTC_OK) {
            xtc_down_info_t di = XTC_DOWN_INFO_INIT;
            uint8_t kind = sz ? ((uint8_t *)m)[0] : 0;
            if (xtc_down_info(m, sz, &di) == XTC_OK) {
                if (xtc_pid_eq(di.pid, eng)) {
                    eng = engine_wait_restart(esh, eng, ENGINE_RESTART_WAIT_NS);
                    if (xtc_pid_is_none(eng)) got = -1;
                }
            } else if (kind == ENGINE_STARTED && sz >= sizeof(EngineJobMsg) &&
                       ((EngineJobMsg *)m)->job == job) {
                (void)xtc_tail_app(DV_TAIL_STARTED, 0);
                c->span.queue_s = (double)(xtc_clock_mono() - t_arrival) / 1e9;
            } else if ((kind == ENGINE_DONE || kind == ENGINE_REJECTED) && sz >= sizeof(EngineJobMsg) &&
                       ((EngineJobMsg *)m)->job == job) {
                got = kind == ENGINE_DONE ? 1 : 2;
                (void)xtc_tail_app(got == 1 ? DV_TAIL_DONE : DV_TAIL_REJECTED,
                                   got == 1 ? 0 : (uint64_t)job->reject_status);
            }
            xtc_free(m);
        }
        if (gone && !got) break;   /* xtc_recv failed: not in a proc, nothing more to wait for */
    }
    if (eref) (void)xtc_demonitor(eref, XTC_DEMONITOR_FLUSH);
    engine_unroute(ctx, eng_k, job->priority, units);
    if (got <= 0) {   /* shortcut: no engine came back; its job is leaked, the process is stopping */
        c->keep = 0;
        send_error_ex(c, 503, "Engine unavailable", extra_headers);
        return -503;
    }
    if (gone) return 499;   /* client closed the request */
    if (got == 2) {
        const int status = job->reject_status ? job->reject_status : 503;
        send_error_ex(c, status, job->reject_why ? job->reject_why : "Rejected", extra_headers);
        return 2;
    }
    return 1;
}

/* POST /v1/embeddings (api/embeddings.h): parse and tokenize here, run
 * every input as one exclusive engine job, answer from here. 2026-11-20. */
static int handle_embeddings(Conn *c, const char *body, size_t body_len, ApiContext *ctx,
                             const char *extra_headers) {
    int status = 400;
    const char *why = NULL, *param = NULL;
    EmbedJob *ej = api_embeddings_parse(ctx, body, body_len, &status, &why, &param);
    if (!ej) {
        if (status == 400) send_invalid(c, param, why, extra_headers);
        else send_error_ex(c, status, why, extra_headers);
        return status;
    }
    EngineJob *job = api_embeddings_job(ej);
    if (api_embeddings_batched(ctx)) {
        /* Beside generation: a prompt-only batched job per input. */
        int n = 0;
        EngineJob **rows = api_embeddings_rows(ej, &n);
        const int r = run_rows(c, ctx, rows, n, "embd", &status, extra_headers);
        if (r == -503) return 503;   /* leaked with the stopping engine */
        if (r != 1) {
            api_embeddings_free(ej);
            return status;
        }
        api_embeddings_rows_done(ctx, ej, 1);
        char *json = api_embeddings_reply(ctx, ej, &status);
        api_embeddings_free(ej);
        send_json_heap(c, status, json, extra_headers);
        return status;
    }
    const int r = exclusive_wait(c, ctx, job, "embd", extra_headers);
    if (r == -503) return 503;   /* leaked with the stopping engine */
    if (r != 1) {
        status = r == 2 ? (job->reject_status ? job->reject_status : 503) : r;
        api_embeddings_free(ej);
        return status;
    }
    char *json = api_embeddings_reply(ctx, ej, &status);
    api_embeddings_free(ej);
    send_json_heap(c, status, json, extra_headers);
    return status;
}

typedef struct {
    ApiContext   *ctx;
    int           fd;       /* the client's socket, for the hang-up check */
    const char   *body;
    size_t        len;
    int           batch, status;
    int           gone;     /* the parse stopped because the client hung up */
    SystemOneJob *sj;
    char          why[256];   /* the parse's message is thread-local to the thread that ran it */
} SystemOneParse;

/* The parse's stop poll, on the pool thread between prompts: the server is
 * stopping (the engine has its shutdown message), or the client hung up.
 * libxtc cannot kill a proc while it waits in xtc_blocking_run, so without
 * this a long parse held the shutdown drain past its deadline. */
static int systemone_parse_stop(void *arg) {
    SystemOneParse *p = (SystemOneParse *)arg;
    if (!atomic_load(&p->ctx->running) || atomic_load(&p->ctx->engine.shutdown)) return 1;
    p->gone = conn_peer_closed(p->fd);
    return p->gone;
}

static int pool_systemone_parse(void *arg) {
    SystemOneParse *p = (SystemOneParse *)arg;
    const char *why = NULL;
    const SystemOneParseOpts o = { p->batch, systemone_parse_stop, p };
    p->sj = api_systemone_parse(p->ctx, p->body, p->len, &o, &p->status, &why);
    snprintf(p->why, sizeof(p->why), "%s", why ? why : "");
    return 0;
}

/* POST /v1/systemone and (batch) /v1/systemone/batch (api/systemone.h),
 * as /v1/embeddings: parse, render and tokenize, every question of every
 * state in one exclusive engine job. Each question renders and tokenizes
 * the whole state, so one request may tokenize 64 (or, batched, 64 x 64)
 * long prompts: 64 states of 700 tokens took 73 ms, so the parse runs on
 * the blocking pool, off the request loop. */
static int handle_systemone(Conn *c, const char *body, size_t body_len, ApiContext *ctx,
                            int batch, const char *extra_headers) {
    SystemOneParse sp = { ctx, c->fd, body, body_len, batch, 400, 0, NULL, "" };
    if (run_on_pool(pool_systemone_parse, &sp) != 0) return pool_busy(c, extra_headers);
    int status = sp.status;
    const char *why = sp.why;
    SystemOneJob *sj = sp.sj;
    if (!sj && sp.gone) {
        c->keep = 0;
        return 499;   /* client closed the request */
    }
    if (!sj) {
        send_error_ex(c, status, why, extra_headers);
        return status;
    }
    EngineJob *job = api_systemone_job(sj);
    const int r = exclusive_wait(c, ctx, job, "so", extra_headers);
    if (r == -503) return 503;
    if (r != 1) {
        status = r == 2 ? (job->reject_status ? job->reject_status : 503) : r;
        api_systemone_free(sj);
        return status;
    }
    char *json = api_systemone_reply(ctx, sj, &status);
    api_systemone_free(sj);
    send_json_heap(c, status, json, extra_headers);
    return status;
}

/* POST /v1/rerank (api/rerank.h), as /v1/embeddings. */
static int handle_rerank(Conn *c, const char *body, size_t body_len, ApiContext *ctx,
                         const char *extra_headers) {
    int status = 400;
    const char *why = NULL;
    RerankJob *rj = api_rerank_parse(ctx, body, body_len, &status, &why);
    if (!rj) {
        send_error_ex(c, status, why, extra_headers);
        return status;
    }
    EngineJob *job = api_rerank_job(rj);
    if (api_rerank_batched(ctx)) {
        /* Beside generation: a prompt-only batched job per document. */
        int n = 0;
        EngineJob **rows = api_rerank_rows(ctx, rj, &n);
        const int r = run_rows(c, ctx, rows, n, "rr", &status, extra_headers);
        if (r == -503) return 503;   /* leaked with the stopping engine */
        if (r != 1) {
            api_rerank_free(rj);
            return status;
        }
        api_rerank_rows_done(ctx, rj);
        char *json = api_rerank_reply(ctx, rj, &status);
        api_rerank_free(rj);
        send_json_heap(c, status, json, extra_headers);
        return status;
    }
    const int r = exclusive_wait(c, ctx, job, "rr", extra_headers);
    if (r == -503) return 503;
    if (r != 1) {
        status = r == 2 ? (job->reject_status ? job->reject_status : 503) : r;
        api_rerank_free(rj);
        return status;
    }
    char *json = api_rerank_reply(ctx, rj, &status);
    api_rerank_free(rj);
    send_json_heap(c, status, json, extra_headers);
    return status;
}

static int match_handback(const void *data, size_t size, void *ud) {
    if (size < sizeof(EngineJobMsg)) return 0;
    EngineJobMsg m;
    memcpy(&m, data, sizeof(m));
    return (m.kind == ENGINE_DONE || m.kind == ENGINE_REJECTED) && m.job == (EngineJob *)ud;
}

/* xtc_scope finalizer of a request proc (2026-11-12): frees what the proc
 * holds across parks, on xtc_scope_leave and when a contained fault or a kill
 * unwinds it. Before, these were freed on the normal path only; a fault or a
 * kill mid-request leaked them. The chat job is freed only while it is the
 * request's (engine.h ownership): one the engine holds is the engine's to
 * free (its DONE send fails, or it sees this proc's DOWN), unless its
 * DONE / REJECTED already reached this mailbox, which makes it ours again. */
static void request_release(void *arg) {
    Conn *c = (Conn *)arg;
    ChatOut *o = c->chat;
    /* /debug/trace?id=: the request is over (none sent: a fault or a kill) */
    if (c->id[0]) (void)xtc_tail_app(DV_TAIL_END, (uint64_t)(c->status ? c->status : 500));
    if (o) {
        if (o->esh) engine_unroute(o->ctx, o->eng_k, o->eng_prio, o->eng_units);
        if (o->msg) xtc_free(o->msg);
        for (int i = 0; o->ch && i < o->n; i++) {
            ChatChoice *ch = &o->ch[i];
            void *m = NULL;
            size_t sz = 0;
            if (ch->job_state == CJ_ENGINE &&
                xtc_recv_match(match_handback, &ch->cj->job, &m, &sz, 0) == XTC_OK) {
                xtc_free(m);
                ch->job_state = CJ_OURS;
            }
            if (c->span_on && ch->job_state == CJ_OURS) otlp_span_count(c, ch->cj);
            if (ch->job_state == CJ_OURS) chat_job_free(&ch->cj->job);
            free(ch->accum);
            lp_list_free(&ch->lp);
            if (ch->ts) tool_stream_free(ch->ts);
            free(ch->ts);
            jb_free(&ch->raw);
            jb_free(&ch->tcontent);
            if (ch->rs) reason_split_free(ch->rs);
            free(ch->rs);
            free(ch->racc);
        }
        free(o->ch);
        dialect_out_free(o->dl);
        free(o->store_messages);
        if (o->prompts) prompt_list_free(o->prompts);
        free(o->prompts);
        if (c->span_on) otlp_span_end(c, o);
        free(o);
        c->chat = NULL;
    }
    if (c->span_on) otlp_span_end(c, NULL);   /* refused before a job existed */
    free(c->out);
    c->out = NULL;
    free_body(c);
    req_free(c, c->recv_buf);
    c->recv_buf = NULL;
}

/* At-exit hook of a request proc: runs on a normal return, after a contained
 * fault and after a kill (the shutdown drain kills request procs that are
 * still reading, and any left at its deadline), so the connection count, the
 * groups and the gate stay right and the Conn is freed on every path. Runs
 * after the scope's request_release (libxtc releases tracked resources and
 * scopes before the at-exit hooks). */
static void request_exited(void *arg) {
    Conn *c = (Conn *)arg;
    ApiContext *ctx = c->ctx;
    xtc_reg_t *reg = xtc_app_registry(ctx->app);
    if (!c->finished && c->id[0])
        req_log("ended before its reply was complete (a contained fault or a kill); "
                "its buffers were released");
    (void)xtc_pg_unsubscribe(reg, REQ_GROUP_READING, xtc_self());
    (void)xtc_pg_unsubscribe(reg, REQ_GROUP_IDLE, xtc_self());
    (void)xtc_pg_unsubscribe(reg, REQ_GROUP_KV_EVENTS, xtc_self());
    (void)xtc_pg_unsubscribe(reg, REQ_GROUP, xtc_self());
    (void)xtc_proc_set_userdata(NULL);   /* c->id is freed below */
    metrics_connection_closed(&ctx->metrics);
    (void)xtc_gate_leave(ctx->req_gate);   /* the listener entered it for this proc */
    free(c->extra);
    free(c);
}

/* Recovery-tracked: frees the connection's TLS session before libxtc closes
 * the tracked fd (LIFO) after a fault or a kill. On the normal path
 * request_main has already freed it, and this does nothing. */
static void request_tls_release(void *arg) {
    Conn *c = (Conn *)arg;
    if (c->tls) conn_tls_close(c->fd);
    c->tls = 0;
}

/* 1 when every choice's job is the request's again (none is the engine's,
 * which would still send it pieces) and the client is still there. */
static int chat_jobs_back(const ChatOut *o) {
    for (int i = 0; o->ch && i < o->n; i++)
        if (o->ch[i].job_state == CJ_ENGINE) return 0;
    return !o->client_gone;
}

/* Between two requests on a kept-alive connection: frees what the last one
 * held (as request_release does at the end), drops its engine monitor, and
 * gives the proc back its request label and scheduling class. */
static void request_reset(Conn *c) {
    if (c->chat && c->chat->eref) (void)xtc_demonitor(c->chat->eref, XTC_DEMONITOR_FLUSH);
    request_release(c);
    c->status = 0;   /* the next request's span takes its own reply's status */
    c->ollama = 0;
    c->id[0] = '\0';
    (void)xtc_proc_set_label(NULL);
    (void)xtc_proc_set_class(c->ctx->cls_request);
}

/* A kept-alive connection between requests: waits up to
 * --timeout-keep-alive for the next request's first bytes, in the readers'
 * group (a shutdown kills it at once, as a connection that never sent
 * anything) and the idle group (at --max-connections the listener tells one
 * idle connection to close, so it does not hold a place a new client
 * needs). A non-blocking read comes first: TLS may already hold the bytes.
 * Messages that arrive meanwhile are dropped (an engine's DOWN, a stale
 * close request). Returns 1 when the next request has begun (its bytes are
 * in Conn.extra), 0 when the connection is to close. */
static int await_next_request(Conn *c) {
    ApiContext *ctx = c->ctx;
    xtc_reg_t *reg = xtc_app_registry(ctx->app);
    (void)xtc_pg_subscribe(reg, REQ_GROUP_READING, xtc_self());
    if (c->extra_len) return 1;   /* pipelined: read while the last reply was made */
    (void)xtc_pg_subscribe(reg, REQ_GROUP_IDLE, xtc_self());
    int64_t end = xtc_clock_mono() + (int64_t)ctx->server_config.keepalive_timeout_s * 1000000000LL;
    for (;;) {
        char tmp[4096];
        long n = conn_probe(c->fd, tmp, sizeof(tmp));
        if (n > 0) keep_extra(c, tmp, (size_t)n);
        if (n != CONN_NO_DATA) break;   /* data, the client's close, or an error */
        int close_now = 0;
        void *msg = NULL;
        size_t sz = 0;
        while (xtc_recv(&msg, &sz, 0) == XTC_OK) {
            close_now |= sz == 1 && ((const uint8_t *)msg)[0] == REQ_MSG_IDLE_CLOSE;
            xtc_free(msg);
        }
        int64_t left = end - xtc_clock_mono();
        uint32_t rev = 0;
        if (close_now || left <= 0 ||
            xtc_proc_wait_fd(c->fd, XTC_IO_READABLE | XTC_IO_HUP | XTC_IO_ERR, left, &rev) !=
                XTC_OK)
            break;
    }
    (void)xtc_pg_unsubscribe(reg, REQ_GROUP_IDLE, xtc_self());
    return c->extra_len > 0;
}

static void request_main(void *arg) {
    Conn *c = (Conn *)arg;
    ApiContext *ctx = c->ctx;
    (void)xtc_proc_set_userdata(c->id);
    /* Request buffers: this proc's memory context, metered server-wide and
     * reset by recovery (and destroyed by libxtc when the proc exits). */
    c->mem = xtc_proc_mctx();
    if (c->mem && (xtc_res_attach_mctx(&ctx->req_mem, c->mem) != XTC_OK ||
                   xtc_proc_recovery_track_mctx(c->mem) != XTC_OK))
        c->mem = NULL;
    metrics_connection_opened(&ctx->metrics);
    /* A fault in this proc unwinds only it (fault guard): libxtc closes the
     * tracked fd and runs the hook; the engine sees DOWN and cancels its job. */
    int hooked = xtc_proc_at_exit(request_exited, c) == XTC_OK;
    (void)xtc_proc_recovery_track_fd(c->fd);
    xtc_reg_t *reg = xtc_app_registry(ctx->app);
    (void)xtc_pg_subscribe(reg, REQ_GROUP, xtc_self());
    (void)xtc_pg_subscribe(reg, REQ_GROUP_READING, xtc_self());   /* left once the request is read */
    /* Recovery runs LIFO: this scope's finalizer before the fd close. */
    xtc_scope_t *sc = xtc_scope_enter();
    if (sc && xtc_scope_defer(sc, request_release, c) != XTC_OK) { xtc_scope_leave(sc); sc = NULL; }
    /* --tls-cert: the handshake runs here, on the connection's own proc,
     * within --client-timeout; a client that is not TLS fails it and is
     * closed. */
    if (ctx->tls && xtc_proc_recovery_track(request_tls_release, c) == XTC_OK) {
        c->tls = 1;   /* the session is attached while the handshake parks */
        c->tls = conn_tls_accept(ctx->tls, c->fd, io_deadline(ctx)) == 0;
    }
    if (!ctx->tls || c->tls) {
        for (;;) {
            handle_connection(c);
            c->served++;
            /* A chunked stream ends with the last chunk, whichever path
             * ended the reply. */
            if (c->chunked && conn_write_all(c->fd, "0\r\n\r\n", 5, io_deadline(ctx)) != 0)
                c->keep = 0;
            c->chunked = 0;
            if (c->chat && !chat_jobs_back(c->chat)) c->keep = 0;
            if (!c->keep) break;
            request_reset(c);
            if (!await_next_request(c)) break;
        }
    }
    c->finished = 1;
    if (sc) xtc_scope_leave(sc);
    else request_release(c);    /* no scope (registry full): the normal path still frees */
    request_tls_release(c);
    (void)xtc_proc_recovery_untrack_fd(c->fd);
    xtc_net_close(c->fd);
    if (!hooked) request_exited(c);
}

/* ── Listener proc ───────────────────────────────────────────────────────── */

static int kill_request(xtc_pid_t pid, void *user) {
    (void)user;
    (void)xtc_exit_pid(pid, XTC_APP_SHUTDOWN_REASON);   /* its at-exit hook leaves the gate */
    return 0;
}

/* Shutdown, on the listener (2026-11-12): wait for the request procs in
 * flight. The engine got the same shutdown message, so it rejects queued
 * requests (503) and cancels running ones, and each request proc writes its
 * last bytes and leaves ctx->req_gate. Procs still reading a request after
 * a 0.5 s grace (an idle keep-open connection) have nothing in flight and
 * are killed; a proc still in the gate at the
 * deadline (a client that stopped reading) is killed then. Before, the
 * listener returned at once and the loop stopped as soon as the engine
 * returned, freezing any request proc still writing: its fd, memory and
 * at-exit hook were never run (xtc_loop_destroy frees a fiber without them).
 * Runs here, not in api_server_stop's plain thread (where xtc_gate_drain
 * would also work, on a condition variable): the drain must start after the
 * engine has its shutdown message and end before xtc_app_shutdown's drain
 * deadline, and the listener is the static child that sees both. */
static void drain_requests(ApiContext *ctx) {
    xtc_reg_t *reg = xtc_app_registry(ctx->app);
    const int64_t total = ctx->request_drain_ns > 0 ? ctx->request_drain_ns : REQUEST_DRAIN_NS;
    int64_t budget = total;
    (void)xtc_gate_shutdown(ctx->req_gate);   /* the listener accepts no more */
    int n = xtc_gate_count(ctx->req_gate);
    atomic_store(&ctx->requests_drained, n);
    /* A short grace first: a proc whose request is already in the socket
     * buffer reads it and leaves the readers' group. */
    int64_t grace = budget < REQUEST_READ_GRACE_NS ? budget : REQUEST_READ_GRACE_NS;
    if (xtc_gate_drain(ctx->req_gate, grace) != XTC_OK) {
        (void)xtc_pg_members(reg, REQ_GROUP_READING, kill_request, NULL);
        budget -= grace;
    }
    if (xtc_gate_drain(ctx->req_gate, budget) != XTC_OK) {
        int left = xtc_gate_count(ctx->req_gate);
        atomic_store(&ctx->requests_killed, left);
        DLOG_WARN("[API] shutdown: {} request{} still running after {:.1} s; stopping {}",
                  left, left == 1 ? "" : "s", (double)total / 1e9, left == 1 ? "it" : "them");
        (void)xtc_pg_members(reg, REQ_GROUP, kill_request, NULL);
        (void)xtc_gate_drain(ctx->req_gate, REQUEST_KILL_WAIT_NS);
    }
    atomic_store(&ctx->requests_left, xtc_gate_count(ctx->req_gate));
    if (n > 0)
        DLOG_INFO("[API] shutdown: {} request{} in flight, {} left", n, n == 1 ? "" : "s",
                  atomic_load(&ctx->requests_left));
}

static void listener_stop(ApiContext *ctx) {
    /* A request waiting for an engine's next incarnation reads the flag
     * (engine_wait_restart): nothing that sets it runs then, and in a drain
     * nothing starts. --isolate-engine's link also serves the shells of the
     * served models. */
    const EngineLink *l = &ctx->elink;
    for (int k = 0; k < engines_n(ctx); k++) atomic_store(&engine_at(ctx, k)->shutdown, 1);
    for (int k = 0; isolated_parent(ctx) && k < l->n_eng; k++)
        if (l->eng[k]) atomic_store(&l->eng[k]->shutdown, 1);
    drain_requests(ctx);
}

static int first_member(xtc_pid_t pid, void *user) {
    *(xtc_pid_t *)user = pid;
    return 1;   /* stop the walk */
}

/* At --max-connections: asks one kept-alive connection that waits between
 * requests to close (await_next_request), so the connection in the backlog
 * gets its place. Sent outside the registry walk (xtc_pg_members holds the
 * registry lock). */
static void close_one_idle(ApiContext *ctx) {
    xtc_pid_t pid = XTC_PID_NONE;
    (void)xtc_pg_members(xtc_app_registry(ctx->app), REQ_GROUP_IDLE, first_member, &pid);
    uint8_t m = REQ_MSG_IDLE_CLOSE;
    if (!xtc_pid_is_none(pid)) (void)xtc_send(pid, &m, 1);
}

/* --isolate-engine: the contexts the engine process sized after its load
 * (its first hello), in place of the ones this process sized against its
 * own free RAM, so the request caps, /v1/models and /v1/config are the
 * engine's. The listener's, before it accepts the first request. */
static void elink_take_ctx(ApiContext *ctx) {
    const int got = ctx->elink.hello.seq_len[0];
    if (got > 0 && ctx->cfg && got != ctx->cfg->seq_len) {
        DLOG_INFO("[API] the engine process sized a context of {} tokens (the server sized {})",
                  got, ctx->cfg->seq_len);
        /* ctx->cfg is main()'s Config, which only this process's setup
         * writes; no request reads it yet. A --max-tokens-limit main() set
         * to the old context (none given) follows it. */
        if (ctx->server_config.max_tokens_limit == ctx->cfg->seq_len)
            ctx->server_config.max_tokens_limit = got;
        ((Config *)ctx->cfg)->seq_len = got;
        if (ctx->run_state) ctx->run_state->max_seq_len = got;
    }
    served_models_take_ctx(ctx, ctx->elink.hello.seq_len);
}

/* Accepts connections and spawns one monitored request proc each. The
 * connection cap is libxtc's: the listen socket and every accepted socket
 * are charged to ctx->net_res (XTC_RES_FDS, xtc_res_attach_net), capped at
 * --max-connections + 1, so at the cap xtc_net_accept returns XTC_E_RESOURCE
 * and the connection waits in the kernel backlog; xtc_net_close gives the
 * unit back. A request proc's DOWN (it is monitored) wakes the listener to
 * try again; the timeout covers request procs a previous listener spawned,
 * whose DOWNs went to it. On XTC_APP_SHUTDOWN_MSG it drains the request
 * procs (drain_requests) and returns. */
static void listener_main(void *arg) {
    ApiContext *ctx = (ApiContext *)arg;
    xtc_loop_t *loop = xtc_app_loop(ctx->app);
    /* --isolate-engine: nothing is accepted until the engine process has
     * loaded the model and said hello, so /health means "loaded" as in
     * process; a client that connects early waits in the accept queue. */
    while (isolated_parent(ctx) && !atomic_load(&ctx->elink.have_hello)) {
        if (atomic_load(&ctx->elink.start_failed)) {
            DLOG_ERROR("[API] the engine process failed before it loaded the model; stopping");
            (void)xtc_app_stop(ctx->app);   /* the start fails: exit 1 */
            return;
        }
        void *msg = NULL;
        size_t sz = 0;
        if (xtc_recv(&msg, &sz, 20LL * 1000 * 1000) != XTC_OK) continue;
        int stop = xtc_app_is_shutdown_msg(msg, sz);
        xtc_free(msg);
        if (stop) { listener_stop(ctx); return; }
    }
    /* The slots the engine process runs (it may run fewer than asked),
     * as the requests and /load count them, and its engines (--engines N
     * may fall back to one there, engines_plan()): requests go only to
     * those. */
    if (isolated_parent(ctx) && ctx->elink.hello.slots > 0)
        ctx->parallel_slots = ctx->engine.capacity = ctx->elink.hello.slots;
    if (isolated_parent(ctx) && ctx->xeng && ctx->elink.hello.n_engines < ctx->n_engines) {
        DLOG_WARN("[API] the engine process runs {} engines of the {} asked for",
                  ctx->elink.hello.n_engines, ctx->n_engines);
        ctx->n_engines = ctx->elink.hello.n_engines > 0 ? ctx->elink.hello.n_engines : 1;
    }
    /* Whether requests ask for drafts: --spec auto is resolved where the
     * parts are (api_engine_setup, in the engine process). */
    if (isolated_parent(ctx)) {
        ctx->server_config.spec_ngram = ctx->elink.hello.spec_ngram;
        ctx->spec_draft = ctx->elink.hello.spec_draft;
        elink_take_ctx(ctx);
    }
    for (;;) {
        /* Drain the mailbox: DOWNs of finished request procs (wake-ups only),
         * shutdown. */
        void *msg = NULL;
        size_t sz = 0;
        while (xtc_recv(&msg, &sz, 0) == XTC_OK) {
            int stop = xtc_app_is_shutdown_msg(msg, sz);
            xtc_free(msg);
            if (stop) { listener_stop(ctx); return; }
        }
        int fd = -1;
        int rc = xtc_net_accept(ctx->server_fd, &fd);
        if (rc == XTC_E_AGAIN) {
            uint32_t rev = 0;
            (void)xtc_proc_wait_fd(ctx->server_fd, XTC_IO_READABLE, -1, &rev);
            continue;
        }
        if (rc == XTC_E_RESOURCE) {      /* at --max-connections */
            close_one_idle(ctx);
            if (xtc_recv(&msg, &sz, 50LL * 1000 * 1000) == XTC_OK) {
                int stop = xtc_app_is_shutdown_msg(msg, sz);
                xtc_free(msg);
                if (stop) { listener_stop(ctx); return; }
            }
            continue;
        }
        if (rc != XTC_OK) {               /* EMFILE and friends: back off */
            (void)xtc_proc_sleep(10LL * 1000 * 1000);
            continue;
        }
        /* A peer that vanishes (no FIN, no ACKs) while a reply is in the
         * kernel's send buffer: TCP_USER_TIMEOUT drops it after
         * --client-timeout, as conn_io's deadlines do for reads and writes
         * that block. Keepalive finds one that went away while idle. */
        xtc_tcp_opts_t co = XTC_TCP_OPTS_INIT;
        co.reuseaddr = 0;
        co.keepalive = 1;
        co.keepidle_s = ctx->server_config.client_timeout_s > 0 ? ctx->server_config.client_timeout_s : 30;
        co.keepintvl_s = 5;
        co.keepcnt = 3;
        co.user_timeout_ms = (ctx->server_config.client_timeout_s > 0 ? ctx->server_config.client_timeout_s : 30) * 1000;
        (void)xtc_net_apply_tcp_opts(fd, &co, NULL);
        Conn *c = (Conn *)calloc(1, sizeof(*c));   /* the request proc's from here */
        xtc_pid_t pid;
        uint64_t ref;
        xtc_proc_opts_t po = XTC_PROC_OPTS_INIT;
        po.name = "request";
        po.sched_class = ctx->cls_request;
        if (!c) { xtc_net_close(fd); continue; }
        c->fd = fd;
        c->ctx = ctx;
        /* Counted in the drain from before it is spawned, so a proc that has
         * not run when the shutdown message arrives is waited for too. The
         * listener closes the gate itself, after it stops accepting. */
        if (xtc_gate_enter(ctx->req_gate) != XTC_OK) {
            free(c);
            xtc_net_close(fd);
            continue;
        }
        if (xtc_proc_spawn_monitor(loop, request_main, c, &po, &pid, &ref) != XTC_OK) {
            (void)xtc_gate_leave(ctx->req_gate);
            free(c);
            xtc_net_close(fd);
            continue;
        }
    }
}

/* Memory pressure (Linux PSI, libxtc's listener thread): tell the engine,
 * which drops its prompt snapshots when the device is idle. */
static void on_mem_pressure(int level, void *user) {
    (void)level;
    ApiContext *ctx = (ApiContext *)user;
    uint8_t m = ENGINE_MEM_PRESSURE;
    for (int k = 0; k < engines_n(ctx); k++)
        (void)xtc_send(engine_lookup(engine_at(ctx, k)), &m, 1);   /* a full mailbox: the next event retries; any thread may look up */
}

/* --step-timeout: spill the scheduler trace, then the engine's default
 * (log, xtc_dump, _exit 70). On the engine proc; the process ends. */
static void on_engine_hang(EngineShared *sh, int64_t ran_ns) {
    (void)debug_tail_spill("hung device job");
    davros_log_flush();   /* the default ends in _exit, which runs no atexit drain */
    engine_default_on_hang(sh, ran_ns);
}

/* ── App thread and lifecycle ────────────────────────────────────────────── */

/* api_server_start()'s wait for its app, on that caller's stack: gone once
 * the caller has seen ready. */
typedef struct {
    ApiContext     *ctx;
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    int             ready;    /* 1 = running, -1 = failed */
} AppStart;

/* Stall watchdog (design §3.3(e)): a fiber that runs past the budget means
 * compute or a blocking call leaked onto the loop. Counted for /metrics. */
#define LOOP_STALL_BUDGET_NS (20LL * 1000 * 1000)

static void on_loop_stall(xtc_loop_t *loop, xtc_task_t *task, int64_t ran_ns, int64_t budget_ns,
                          void *user) {
    (void)task;
    (void)user;
    long long n = (long long)xtc_loop_stall_count(loop);   /* this one included */
    if (n <= 10 || (n & (n - 1)) == 0)    /* the first ten, then powers of two */
        DLOG_WARN("[API] loop stall: a proc ran {:.1} ms (budget {:.1} ms), {} so far",
                  (double)ran_ns / 1e6, (double)budget_ns / 1e6, n);
}

/* Whether a fault in a server proc is contained (the proc unwinds, the rest
 * keeps serving) or kills the process. On by default; off under the
 * sanitizers, which need their own SIGSEGV handler to report, unless
 * DAVROS_FAULT_GUARD=1 (tests of the containment path). */
static int fault_guard_wanted(void) {
    const char *v = getenv("DAVROS_FAULT_GUARD");
    if (v && *v) return strcmp(v, "0") != 0;
#if defined(__SANITIZE_ADDRESS__) || defined(__SANITIZE_THREAD__)
    return 0;
#elif defined(__has_feature)
#  if __has_feature(address_sanitizer) || __has_feature(thread_sanitizer)
    return 0;
#  else
    return 1;
#  endif
#else
    return 1;
#endif
}

#if defined(_WIN32)
/* Windows has no thread-directed signals: the C runtime's SIGTERM, which
 * only raise() delivers, starts xtc_app_drain_on_signal's drain from any
 * thread (libxtc 2.7). */
#define wake_owner(ctx) ((void)(ctx), (void)raise(SIGTERM))
#else
#define wake_owner(ctx) ((void)pthread_kill((ctx)->owner_thread, SIGTERM))
#endif

/* A GPU device was lost (EngineShared.on_lost, 5-132): the engine gives
 * the requests it ends their 503s once this returns; drain the server as
 * SIGTERM does, so those are written, and exit 70 (EX_SOFTWARE, as the
 * hang watchdog) for a service manager to start a new process with a
 * fresh device.
 *
 * --isolate-engine's engine process ends here instead, as on a hung step:
 * no signal drains it (its app stops when the server says so), and the
 * server starts a new one, which opens the device afresh. It still holds
 * every job, so the server's link gives the started ones its retryable
 * 503 and keeps the queued ones for the new process. */
static void on_engine_lost(EngineShared *sh) {
    ApiContext *ctx = (ApiContext *)sh->run_exclusive_ud;
    if (engine_child_is()) {
        DLOG_ERROR("[engine] the GPU device was lost: ending the engine process for a new one");
        davros_log_flush();   /* _exit runs no atexit drain */
        _exit(70);
    }
    if (atomic_exchange(&ctx->device_lost, 1)) return;
    DLOG_ERROR("[engine] the GPU device was lost; restart the server, or run it with "
               "--isolate-engine to recover on its own");
    wake_owner(ctx);
}

/* First proc on the loop: installs the fault guard on the loop thread (the
 * handler's alternate stack is per thread), then exits.
 *
 * Crash dumps (2026-11-12; libxtc 2.2.0, report 02): the guard takes
 * SIGSEGV/SIGBUS/SIGFPE/SIGILL and contains faults in procs; a fault it
 * cannot contain (on a device or SIMD thread, in a critical section, a
 * stack overflow) goes to libxtc's crash handler, which writes its dump
 * (backtrace, loops, procs) before the core. The crash handler also keeps
 * SIGABRT, so an abort() anywhere (an XTC_ASSERT_F, glibc's heap checks,
 * an assert in a driver) leaves the dump. The two install in either order,
 * any number of times, and the guard keeps a thread's alternate stack
 * (ASan's) when it has one. */
static void guard_main(void *arg) {
    ApiContext *ctx = (ApiContext *)arg;
    if (!fault_guard_wanted() && getenv("DAVROS_TEST_FAULT"))
        DLOG_WARN("[API] fault guard is off in this build (sanitizers); no crash dump");
    if (fault_guard_wanted()) {
        if (xtc_crash_handler_install() != XTC_OK)
            DLOG_WARN("[API] libxtc crash handler unavailable; an abort leaves no dump");
        if (xtc_fault_guard_install() != XTC_OK)
            DLOG_WARN("[API] could not install the fault guard; a crash in a request ends the server");
    }
    const char *lf = getenv("DAVROS_TEST_LINK_FLUSH_MS");
    if (lf && atoi(lf) > 0) {
        g_link_flush_ms = atoi(lf);
        (void)xtc_inject_attach("davros.link.child_flush", test_link_flush_cb, NULL);
    }
    const char *dm = getenv("DAVROS_TEST_DOWN_MS");
    if (dm && atoi(dm) > 0) {
        g_child_down_ms = atoi(dm);
        (void)xtc_inject_attach("davros.link.child_down", test_child_down_cb, NULL);
    }
    /* engine: the fault fires at a device completion; fence: right after a
     * GPU step's fence went to the waiter (the step still in flight). */
    const char *tf = getenv("DAVROS_TEST_FAULT");
    const xtc_inject_fn step_fault = test_step_fault_cb(tf);
    if (step_fault && xtc_inject_attach("davros.device.before_run", step_fault, NULL) == XTC_OK) {
        g_fault_ctx = ctx;
        DLOG_INFO("[API] DAVROS_TEST_FAULT={}: test fault armed by marked requests", tf);
    } else if (tf && (strcmp(tf, "engine") == 0 || strcmp(tf, "fence") == 0) &&
        xtc_inject_attach(strcmp(tf, "fence") == 0 ? "davros.engine.fence_sent" : "davros.engine.device_done",
                          test_fault_cb, NULL) == XTC_OK) {
        g_fault_ctx = ctx;
        DLOG_INFO("[API] DAVROS_TEST_FAULT={}: test fault armed by marked requests", tf);
    } else if (getenv("DAVROS_TEST_STALL_MS") && atoi(getenv("DAVROS_TEST_STALL_MS")) > 0 &&
               xtc_inject_attach("davros.device.before_run", test_stall_cb, NULL) == XTC_OK) {
        g_stall_ms = atoi(getenv("DAVROS_TEST_STALL_MS"));
        DLOG_INFO("[API] DAVROS_TEST_STALL_MS={}: a marked request's device step stalls",
                  g_stall_ms);
    } else if (tf && strcmp(tf, "update") == 0 &&
               xtc_inject_attach("davros.update.init", test_crash_cb, NULL) == XTC_OK) {
        DLOG_INFO("[API] DAVROS_TEST_FAULT=update: the update server crashes on every start");
    }
    if (getenv("DAVROS_TEST_KV_LOAD_MS") && atoi(getenv("DAVROS_TEST_KV_LOAD_MS")) > 0 &&
        xtc_inject_attach("davros.kvstore.load", test_kv_load_cb, NULL) == XTC_OK) {
        g_kv_load_ms = atoi(getenv("DAVROS_TEST_KV_LOAD_MS"));
        DLOG_INFO("[API] DAVROS_TEST_KV_LOAD_MS={}: every disk KV read takes that much longer",
                  g_kv_load_ms);
    }
    if (getenv("DAVROS_TEST_KV_WRITE_MS") && atoi(getenv("DAVROS_TEST_KV_WRITE_MS")) > 0 &&
        xtc_inject_attach("davros.kvstore.write", test_kv_write_cb, NULL) == XTC_OK) {
        g_kv_write_ms = atoi(getenv("DAVROS_TEST_KV_WRITE_MS"));
        DLOG_INFO("[API] DAVROS_TEST_KV_WRITE_MS={}: every disk KV write takes that much longer",
                  g_kv_write_ms);
    }
    if (getenv("DAVROS_TEST_RETIRE_MS") && atoi(getenv("DAVROS_TEST_RETIRE_MS")) > 0 &&
        xtc_inject_attach("davros.models.retire", test_retire_cb, NULL) == XTC_OK) {
        g_retire_ms = atoi(getenv("DAVROS_TEST_RETIRE_MS"));
        DLOG_INFO("[API] DAVROS_TEST_RETIRE_MS={}: an unloaded model's memory comes back that "
                  "much later", g_retire_ms);
    }
}

/* Served models (--serve-model, --models-dir): every 5 s, or the
 * keep-alive's tenth if that is shorter, and whenever an unloaded model's
 * engine stops (served_model_engine_down sends a byte), idle run-time
 * models go (--keep-alive) and what unloads retired is freed, on the
 * blocking pool: model_registry_reclaim waits for RCU grace periods, and
 * xtc_rcu has no grace-period callback (libxtc report 21.8). A TRANSIENT
 * child of the app that returns on the drain message, so the app's
 * shutdown waits for a sweep in flight (2026-11-22: as a bare proc it
 * could be parked in the pool call when the loop stopped, and was freed
 * with the call's bracket and the models it was freeing). Each sweep also
 * runs inside ctx->models_gate, which the teardown drains. */
static int pool_models_sweep(void *arg) {
    ApiContext *ctx = (ApiContext *)arg;
    if (xtc_gate_enter(ctx->models_gate) != XTC_OK) return 0;
    served_models_sweep(ctx);
    (void)xtc_gate_leave(ctx->models_gate);
    return 0;
}

static void models_keeper_main(void *arg) {
    ApiContext *ctx = (ApiContext *)arg;
    long long period = 5LL * 1000 * 1000 * 1000;
    if (ctx->keep_alive_ns > 0 && ctx->keep_alive_ns / 10 < period) period = ctx->keep_alive_ns / 10;
    if (period < 10LL * 1000 * 1000) period = 10LL * 1000 * 1000;
    while (atomic_load(&ctx->running)) {
        void *msg = NULL;
        size_t sz = 0;
        int rc = xtc_recv(&msg, &sz, period);
        int stop = rc == XTC_OK && xtc_app_is_shutdown_msg(msg, sz);
        if (rc == XTC_OK) xtc_free(msg);
        if (stop || (rc != XTC_OK && !xtc_err_is_timeout(rc))) return;
        if (atomic_load(&ctx->running)) (void)run_on_pool(pool_models_sweep, ctx);
    }
}

static void free_engines(ApiContext *ctx);
static void free_engine(ApiContext *ctx, ApiEngine *x);
static TernaryError engines_plan(ApiContext *ctx);
static int engines_planned(const ApiContext *ctx);
static TernaryError start_engines(ApiContext *ctx);

/* The app (and its registry) is gone: no engine may look names up in it. */
static void engines_reg_clear(ApiContext *ctx) {
    for (int k = 0; k < engines_n(ctx); k++) engine_at(ctx, k)->reg = NULL;
}

static int engine_device_cpu(const ApiContext *ctx, int k);

/* The device threads (engine.h EngineShared.device): cpu0 always, gpu0
 * when an accelerator holds the batch core's last part. Returns 0, or -1
 * with none left running. */
static int start_devices(ApiContext *ctx) {
    EngineShared *sh = &ctx->engine;
    sh->device[0] = device_worker_start_on("cpu0", engine_device_cpu(ctx, 0));
    /* gpu0 .. gpu<k>: one thread per engine device the parts name
     * (start_parallel's part_device), at least gpu0 for a GPU core. */
    int top = ctx->gpu_part ? 1 : 0;
    for (int i = 0; sh->core && batch_core_gpu(sh->core) && i < ctx->n_parts; i++)
        if (ctx->part_device[i] > top) top = ctx->part_device[i];
    if (!sh->core || !batch_core_gpu(sh->core)) top = 0;
    for (int d = 1; sh->device[0] && d <= top && d < ENGINE_MAX_DEVICES; d++) {
        char name[16];
        snprintf(name, sizeof(name), "gpu%d", d - 1);
        sh->device[d] = device_worker_start(name);
        if (!sh->device[d]) {
            for (int k = d - 1; k >= 0; k--) {
                device_worker_stop_join(sh->device[k]);
                sh->device[k] = NULL;
            }
        }
    }
    return sh->device[0] ? 0 : -1;
}

static void set_devices_loop(ApiContext *ctx, xtc_loop_t *loop) {
    for (int k = 0; k < engines_n(ctx); k++) {
        EngineShared *sh = engine_at(ctx, k);
        for (int d = 0; d < ENGINE_MAX_DEVICES; d++)
            if (sh->device[d]) device_worker_set_loop(sh->device[d], loop);
    }
}

static void stop_devices(ApiContext *ctx) {
    for (int d = 0; d < ENGINE_MAX_DEVICES; d++) {
        device_worker_stop_join(ctx->engine.device[d]);
        ctx->engine.device[d] = NULL;
    }
    free_engines(ctx);
}

/* The update and config servers restart after a delay that doubles from
 * 0.1 s to 30 s, back to 0.1 s once one has stayed up a minute (libxtc's
 * restart backoff, child spec restart_delay_ns). A server that crashes on
 * every start therefore restarts at most 10 times in a minute (0.1 + 0.2 +
 * ... + 25.6 s = 51.1 s), then every 30 s, for as long as the process
 * runs; the other server is not touched. Their restarts spend this
 * subtree's budget, never the root's (which ends the whole server when
 * used up). The budget is above what the two servers' backoff can spend,
 * so a crash loop never stops the subtree; should the subtree itself end,
 * the root restarts it (TRANSIENT) after 30 s, doubling to 10 minutes, so
 * it spends at most two of the root's five restarts a minute. While a
 * server waits for its restart, its route waits for it (GET /v1/update up
 * to 2 s, POST /v1/config/defaults up to 10 s) and then answers 503. */
#define SERVICE_RESTART_DELAY_NS     (100LL * 1000 * 1000)
#define SERVICE_RESTART_DELAY_MAX_NS (30LL * 1000 * 1000 * 1000)
#define SERVICES_MAX_RESTARTS        25
#define SERVICES_RESTART_DELAY_NS     (30LL * 1000 * 1000 * 1000)
#define SERVICES_RESTART_DELAY_MAX_NS (600LL * 1000 * 1000 * 1000)

/* How a supervised child ended, for a log line. */
static void down_text(const xtc_down_info_t *d, char *buf, size_t cap) {
    switch (d->kind) {
    case XTC_DOWN_KIND_SIGNAL: snprintf(buf, cap, "crashed (signal %d)", d->signal); break;
    case XTC_DOWN_KIND_EXIT:   snprintf(buf, cap, "exited with code %d", d->exit_code); break;
    case XTC_DOWN_KIND_KILLED: snprintf(buf, cap, "was killed"); break;
    default:                   snprintf(buf, cap, "ended (kind %d)", (int)d->kind); break;
    }
}

/* The services subtree's on_child_down. libxtc calls it on the subtree's
 * fiber for each exit of the update or config server, before it decides on
 * a restart, so the line cannot say whether one follows: the subtree's
 * give-up has its own line (on_root_child_down). A clean exit is a drain
 * and says nothing. Must not park (xtc_orc.h). */
static void on_service_down(xtc_supervisor_t *sup, const xtc_child_spec_t *spec,
                            const xtc_down_info_t *d, void *user) {
    (void)sup;
    ApiContext *ctx = (ApiContext *)user;
    if (d->kind == XTC_DOWN_KIND_CLEAN) return;
    if (d->kind == XTC_DOWN_KIND_SIGNAL || d->kind == XTC_DOWN_KIND_EXIT)
        atomic_fetch_add(&ctx->services_crashes, 1);
    char how[48];
    down_text(d, how, sizeof(how));
    DLOG_WARN("[services] {} server {}", spec->name, how);
}

/* The root supervisor's on_child_down: the end of the "services" child,
 * which the root restarts after SERVICES_RESTART_DELAY_NS (services_main
 * marks it up again). It exits with XTC_E_RESOURCE if its budget runs out.
 * The engine and the listener log their own restarts. */
static void on_root_child_down(xtc_supervisor_t *sup, const xtc_child_spec_t *spec,
                               const xtc_down_info_t *d, void *user) {
    (void)sup;
    ApiContext *ctx = (ApiContext *)user;
    if (spec->name && strncmp(spec->name, "model.", 6) == 0) {   /* a served model's engine */
        served_model_engine_down(ctx, spec->arg, d->kind == XTC_DOWN_KIND_CLEAN);
        return;
    }
    if (!spec->name || strcmp(spec->name, "services") != 0) return;
    atomic_store(&ctx->services_up, 0);
    /* Clean: the drain. Killed: the root is stopping (a drain past its
     * deadline, or its own give-up, which has its own line). */
    if (d->kind == XTC_DOWN_KIND_CLEAN || d->kind == XTC_DOWN_KIND_KILLED) return;
    char how[64];
    if (d->kind == XTC_DOWN_KIND_EXIT && d->exit_code == XTC_E_RESOURCE)
        snprintf(how, sizeof(how), "more than %d crashes in a minute", SERVICES_MAX_RESTARTS);
    else
        down_text(d, how, sizeof(how));
    DLOG_ERROR("[services] the update and config servers stopped ({}); GET /v1/update and "
               "POST /v1/config/defaults answer 503 until they restart", how);
}

/* The "services" child's body: up from here, then the nested supervisor. */
static void services_main(void *arg) {
    ApiContext *ctx = (ApiContext *)arg;
    atomic_store(&ctx->services_up, 1);
    xtc_sup_child_main(&ctx->svc);
}

/* Zeroes secret key bytes through a volatile pointer, so the compiler
 * cannot drop the stores as dead. */
static void tls_key_wipe(void *p, size_t n) {
    volatile unsigned char *b = (volatile unsigned char *)p;
    while (n--) *b++ = 0;
}

/* --tls-session-tickets: loads a new random ticket key into ctx->tls, with
 * the current one (ctx->tls_ticket_key) second for decryption only when
 * keep_old is set. A ticket then resumes for one to two rotation periods,
 * and a key learned from the process opens at most those two periods'
 * sessions. Returns XTC_OK, XTC_E_IO when the OS has no random bytes, or
 * what xtc_tls_ctx_set_ticket_keys returns (XTC_E_NOSYS: the TLS library
 * keeps its own key, LibreSSL and BoringSSL). */
static int tls_ticket_key_new(ApiContext *ctx, int keep_old) {
    unsigned char keys[2 * XTC_TLS_TICKET_KEY_LEN];
    memcpy(keys + XTC_TLS_TICKET_KEY_LEN, ctx->tls_ticket_key, XTC_TLS_TICKET_KEY_LEN);
    int rc = XTC_E_IO;
    if (tn_os_random(keys, XTC_TLS_TICKET_KEY_LEN) == 0)
        rc = xtc_tls_ctx_set_ticket_keys(ctx->tls, keys,
                                         (keep_old ? 2 : 1) * XTC_TLS_TICKET_KEY_LEN);
    if (rc == XTC_OK) memcpy(ctx->tls_ticket_key, keys, XTC_TLS_TICKET_KEY_LEN);
    tls_key_wipe(keys, sizeof(keys));
    return rc;
}

/* The "tls-keys" child (--tls-session-tickets): rotates the ticket key
 * every tls_session_tickets seconds, as libxtc's xtc_tls.h asks (at least
 * as often as a ticket's life), until the drain. DAVROS_TEST_TLS_ROTATE_MS
 * sets a shorter period for tests, which must tell a rotated key from an
 * expired ticket. */
static void tls_keys_main(void *arg) {
    ApiContext *ctx = (ApiContext *)arg;
    int64_t period = (int64_t)ctx->server_config.tls_session_tickets * 1000000000LL;
    const char *t = getenv("DAVROS_TEST_TLS_ROTATE_MS");
    if (t && atoi(t) > 0) period = (int64_t)atoi(t) * 1000000LL;
    for (;;) {
        void *msg = NULL;
        size_t sz = 0;
        int rc = xtc_recv(&msg, &sz, period);
        int stop = rc == XTC_OK && xtc_app_is_shutdown_msg(msg, sz);
        if (rc == XTC_OK) xtc_free(msg);
        if (stop || (rc != XTC_OK && !xtc_err_is_timeout(rc))) return;
        if (!xtc_err_is_timeout(rc)) continue;
        rc = tls_ticket_key_new(ctx, 1);
        if (rc == XTC_OK)
            DLOG_DEBUG("[TLS] ticket key rotated");
        else
            DLOG_WARN("[TLS] cannot rotate the ticket key ({}); the current one stays in use",
                      xtc_strerror(rc));
    }
}

/* The "services" child: a nested supervisor (xtc_sup_child_main) whose
 * children are the update server (when the server has one) and the config
 * writer, each an xtc_svr as the child itself (xtc_svr_child_main), named
 * "update" and "config" in the app registry for their clients. */
static xtc_child_spec_t services_spec(ApiContext *ctx, xtc_loop_t *loop) {
    xtc_reg_t *reg = xtc_app_registry(ctx->app);
    int n = 0;
    if (ctx->update.child.state) {
        update_svr_prepare(&ctx->update, loop, ctx->cls_background, reg);
        xtc_child_spec_t k = XTC_CHILD_SPEC_INIT;
        k.name = k.reg_name = "update";
        k.fn = xtc_svr_child_main;
        k.arg = &ctx->update.child;
        k.policy = XTC_RESTART_TRANSIENT;
        k.sched_class = ctx->cls_background;
        k.restart_delay_ns = SERVICE_RESTART_DELAY_NS;
        k.restart_delay_max_ns = SERVICE_RESTART_DELAY_MAX_NS;
        ctx->svc_kids[n++] = k;
    }
    config_writer_prepare(&ctx->config_writer, reg);
    xtc_child_spec_t k = XTC_CHILD_SPEC_INIT;
    k.name = k.reg_name = "config";
    k.fn = xtc_svr_child_main;
    k.arg = &ctx->config_writer.child;
    k.policy = XTC_RESTART_TRANSIENT;
    k.sched_class = ctx->cls_background;
    k.restart_delay_ns = SERVICE_RESTART_DELAY_NS;
    k.restart_delay_max_ns = SERVICE_RESTART_DELAY_MAX_NS;
    ctx->svc_kids[n++] = k;
    xtc_sup_opts_t so = XTC_SUP_OPTS_INIT;
    so.max_restarts = SERVICES_MAX_RESTARTS;
    so.period_ns = 60LL * 1000 * 1000 * 1000;
    so.registry = reg;
    so.on_child_down = on_service_down;
    so.on_child_down_user = ctx;
    ctx->svc_opts = so;
    xtc_sup_child_t svc = XTC_SUP_CHILD_INIT;
    svc.opts = &ctx->svc_opts;
    svc.children = ctx->svc_kids;
    svc.n_children = n;
    ctx->svc = svc;
    xtc_child_spec_t spec = XTC_CHILD_SPEC_INIT;
    spec.name = "services";
    spec.fn = services_main;
    spec.arg = ctx;
    spec.policy = XTC_RESTART_TRANSIENT;
    spec.restart_delay_ns = SERVICES_RESTART_DELAY_NS;
    spec.restart_delay_max_ns = SERVICES_RESTART_DELAY_MAX_NS;
    return spec;
}

/* The link in the engines' place: each EngineShared request procs admit
 * to (engine 0 and the shells of --engines N) is one of its engines. */
static void elink_prepare(ApiContext *ctx, xtc_reg_t *reg) {
    EngineLink *l = &ctx->elink;
    l->n_eng = engines_n(ctx);
    for (int k = 0; k < l->n_eng; k++) {
        EngineShared *sh = engine_at(ctx, k);
        l->eng[k] = sh;
        sh->link = l;
        sh->link_index = k;
        sh->reg = reg;
    }
    l->ops = engine_child_link_ops(ctx);
    l->reg = reg;
    l->kv_dir = ctx->server_config.kv_disk_dir;
    /* DAVROS_TEST_SILENCE_MS=N: the silence deadline, for tests. */
    const char *quiet = getenv("DAVROS_TEST_SILENCE_MS");
    l->silence_ns = quiet && atoi(quiet) > 0 ? (int64_t)atoi(quiet) * 1000000LL
                                             : ENGINE_SILENCE_NS;
    /* shortcut: Linux only, since elsewhere nothing tells an engine process
     * whose core is being written from a stopped one and ending it would
     * cut the core; add a host when its parent_keep() can tell.
     * DAVROS_TEST_STUCK_MS=N: the wait, for tests. */
    l->stuck_ns = 0;
#if defined(__linux__)
    const char *stuck = getenv("DAVROS_TEST_STUCK_MS");
    l->stuck_ns = stuck && atoi(stuck) > 0 ? (int64_t)atoi(stuck) * 1000000LL : ENGINE_STUCK_NS;
#endif
    (void)served_models_link(ctx, l);   /* the --serve-model shells, at their indices */
}

/* Creates and starts the server's app on the calling thread, which then
 * runs its loop (xtc_app_run). on_run (NULL: none) is called with arg on a
 * proc of that loop, before the engine and the listener run: a stop reaches
 * the app from then on, and not before, since xtc_app_shutdown() refuses an
 * app that is not inside xtc_app_run(). An app that ends before its loop
 * runs never calls it. Returns 1, or 0 when it could not start (app_undo()
 * frees what there is). */
static int app_prepare(ApiContext *ctx, void (*on_run)(void *arg), void *arg) {
    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    xtc_sup_opts_t so = XTC_SUP_OPTS_INIT;
    ao.name = "davros";
    ao.no_tuning_check = 1;
    so.max_restarts = 5;
    so.period_ns = 60LL * 1000 * 1000 * 1000;
    so.on_child_down = on_root_child_down;
    so.on_child_down_user = ctx;
    ao.sup = &so;
    /* TRANSIENT: restarted after a crash or kill, not after the clean return
     * that ends a drain. Five restarts a minute, then the app gives up. The
     * supervisor names every incarnation of the engine and the listener in
     * the app registry (reg_name) and drops the name when it dies; the
     * app's own reaper drops the names procs put with XTC_REG_MONITOR. */
    /* engine, listener, models keeper, services, kvstore and its writer, tls-keys */
    xtc_child_spec_t kids[7 + DAVROS_ENGINES_MAX];
    for (int i = 0; i < (int)(sizeof(kids) / sizeof(kids[0])); i++) kids[i] = (xtc_child_spec_t)XTC_CHILD_SPEC_INIT;
    /* --isolate-engine: the server runs the engine link in the engine's
     * place, and the engine process runs no listener (api/engine_child.h). */
    const int parent = isolated_parent(ctx), child = engine_child_is();
    int n_kids = child ? 1 : 2;
    kids[KID_ENGINE].name = kids[KID_ENGINE].reg_name = "engine";
    kids[KID_ENGINE].fn = parent ? engine_link_main : engine_main;
    kids[KID_ENGINE].arg = parent ? (void *)&ctx->elink : (void *)&ctx->engine;
    kids[KID_ENGINE].policy = XTC_RESTART_TRANSIENT;
    kids[KID_ENGINE].mailbox_cap = 65536;
    if (parent) {
        /* A child's restarts: 100 ms doubling to 5 s apart (the root's
         * budget, 5 a minute, then gives up and the server exits 70).
         * DAVROS_TEST_RESTART_MS=N: N ms each, for tests that act while
         * no link runs. */
        const char *gap = getenv("DAVROS_TEST_RESTART_MS");
        const int64_t gap_ns = gap && atoi(gap) > 0 ? (int64_t)atoi(gap) * 1000000LL : 0;
        kids[KID_ENGINE].restart_delay_ns = gap_ns ? gap_ns : 100LL * 1000 * 1000;
        kids[KID_ENGINE].restart_delay_max_ns = gap_ns ? gap_ns : 5LL * 1000 * 1000 * 1000;
    }
    kids[1].name = kids[1].reg_name = "listener";
    kids[1].fn = listener_main;
    kids[1].arg = ctx;
    kids[1].policy = XTC_RESTART_TRANSIENT;
    xtc_app_t *app = NULL;
    int ok = xtc_app_create(&ao, &app) == XTC_OK;
    ctx->app = app;
    if (ok) {
        xtc_loop_t *loop = xtc_app_loop(app);
        xtc_pid_t gp;
        xtc_loop_set_stall_budget(loop, LOOP_STALL_BUDGET_NS);
        xtc_loop_set_stall_cb(loop, on_loop_stall, ctx);
        ok = xtc_exec_class_create(loop, 4, 1000LL * 1000, &ctx->cls_stream) == XTC_OK &&
             xtc_exec_class_create(loop, 2, 0, &ctx->cls_request) == XTC_OK &&
             xtc_exec_class_create(loop, 1, 0, &ctx->cls_background) == XTC_OK;
        ctx->engine.sched_class = ctx->cls_stream;
        kids[KID_ENGINE].sched_class = ctx->cls_stream;
        kids[1].sched_class = ctx->cls_background;
        ctx->engine.loop = loop;   /* the engine spawns its GPU fence waiter here */
        set_devices_loop(ctx, loop);   /* completion fibers run here */
        ok = ok && xtc_proc_spawn(loop, guard_main, ctx, NULL, &gp) == XTC_OK;
        ok = ok && (!on_run || xtc_proc_spawn(loop, on_run, arg, NULL, NULL) == XTC_OK);
        if (ctx->models_on) {   /* keep-alive and reclaim: in the server, the shells' */
            xtc_child_spec_t k = XTC_CHILD_SPEC_INIT;
            k.name = k.reg_name = SERVED_MODELS_KEEPER;
            k.fn = models_keeper_main;
            k.arg = ctx;
            k.policy = XTC_RESTART_TRANSIENT;
            k.sched_class = ctx->cls_background;
            kids[n_kids++] = k;
        }
        ctx->engine.reg = xtc_app_registry(app);
        if (parent) elink_prepare(ctx, xtc_app_registry(app));
        /* --engines N: each extra engine a TRANSIENT child of its own, so
         * one that crashes restarts alone and its requests follow it. In
         * the parent of --isolate-engine the link stands for all of them. */
        for (int k = 1; k < engines_n(ctx) && !parent; k++) {
            ApiEngine *x = &ctx->xeng[k - 1];
            xtc_child_spec_t e = kids[KID_ENGINE];
            e.name = e.reg_name = x->name;
            e.arg = &x->sh;
            x->sh.sched_class = ctx->cls_stream;
            x->sh.loop = loop;
            x->sh.reg = ctx->engine.reg;
            x->kid = n_kids;
            kids[n_kids++] = e;
        }
        if (ctx->server_config.debug_endpoints) debug_tail_start();
        else if (ctx->server_config.trace_requests) debug_trace_requests_start();
        else (void)debug_tail_from_env();   /* XTC_TAIL_ENABLE: spilled at exit */
        if (!child) kids[n_kids++] = services_spec(ctx, loop);
        if (kvstore_enabled(&ctx->kv_store) && !parent) {
            /* The disk KV checkpoints' owner (ROADMAP 3.15) and its
             * writer (row 3-68). Static children of the app, so the
             * drain reaches them, and they wait there for the engine's
             * shutdown checkpoints. */
            kvstore_prepare(&ctx->kv_store, ctx->engine.reg);
            n_kids += kvstore_child_specs(&ctx->kv_store, ctx->cls_background, &kids[n_kids]);
        }
        if (ctx->tls_rotate && !child) {
            kids[n_kids].name = kids[n_kids].reg_name = "tls-keys";
            kids[n_kids].fn = tls_keys_main;
            kids[n_kids].arg = ctx;
            kids[n_kids].policy = XTC_RESTART_TRANSIENT;
            kids[n_kids].sched_class = ctx->cls_background;
            n_kids++;
        }
        /* --otlp-endpoint: the span exporter, on a thread of its own (a
         * host name's lookup blocks); server_teardown stops it, after the
         * drain's requests have queued their spans. */
        if (otlp_exporter_start() != 0) {
            DLOG_ERROR("[API] cannot start the OTLP exporter thread (--otlp-endpoint)");
            ok = 0;
        }
    }
    if (ok) ok = xtc_app_start(app, kids, n_kids) == XTC_OK;
    /* libxtc watches the process's own cgroup v2 memory.pressure, else
     * /proc/pressure/memory (150 ms of stall in 2 s); an unprivileged
     * process may set that trigger. It is off only where the kernel has no
     * PSI (XTC_E_NOSYS) or refuses the file (XTC_E_INVAL, XTC_E_IO). */
    int prc = XTC_OK;
    if (ok && ctx->prompt_store.budget_bytes > 0 &&
        (prc = xtc_slab_pressure_create(NULL, on_mem_pressure, ctx, &ctx->pressure)) != XTC_OK)
        DLOG_WARN("[API] memory-pressure listener unavailable ({}); the prompt cache is not "
                  "shrunk under host memory pressure", xtc_strerror(prc));
    return ok;
}

/* Frees an app that did not start, or that ended before it ran. No thread
 * runs it. */
static void app_undo(ApiContext *ctx) {
    if (ctx->pressure) { xtc_slab_pressure_destroy(ctx->pressure); ctx->pressure = NULL; }
    set_devices_loop(ctx, NULL);
    if (ctx->app) xtc_app_destroy(ctx->app);
    ctx->app = NULL;
    engines_reg_clear(ctx);
}

/* Drains the app, so that xtc_app_run() returns. An app that is not inside
 * xtc_app_run() refuses the drain: its supervisor is then asked to stop
 * instead, which one that ended ignores and one that has not run yet obeys
 * once it does. A caller may join the app's thread after either. */
static void app_shutdown(xtc_app_t *app, int64_t drain_ns) {
    xtc_app_drain_report_t rep = XTC_APP_DRAIN_REPORT_INIT;
    const int rc = xtc_app_shutdown(app, drain_ns, SHUTDOWN_FORCE_NS, &rep);
    if (rc == XTC_OK || rc == XTC_E_AGAIN) return;   /* it stopped, with every child or not */
    DLOG_WARN("[API] shutdown: no drain, the server's app is not running ({})", xtc_strerror(rc));
    (void)xtc_app_stop(app);
}

/* Tells api_server_start() how its app came up, once: *slot is the app
 * thread's pointer to the caller's AppStart, which may be gone after this. */
static void app_start_report(AppStart **slot, int ready) {
    AppStart *as = *slot;
    if (!as) return;
    *slot = NULL;
    pthread_mutex_lock(&as->mu);
    as->ready = ready;
    pthread_cond_broadcast(&as->cv);
    pthread_mutex_unlock(&as->mu);
}

static void app_start_running(void *arg) { app_start_report((AppStart **)arg, 1); }

static void *app_thread_main(void *arg) {
    AppStart *as = (AppStart *)arg;
    ApiContext *ctx = as->ctx;
    if (app_prepare(ctx, app_start_running, &as)) {
        XTC_INJECTION_POINT("davros.app.before_run");   /* tests: a stop that comes early */
        (void)xtc_app_run(ctx->app);   /* until api_server_stop drains it */
        if (!as && atomic_load(&ctx->running)) {
            /* Not a drain: the supervisor gave up (too many restarts). Wake
             * main's shutdown wait so the process shuts down and exits 1. */
            DLOG_ERROR("[API] the server's supervisor gave up after repeated crashes; stopping");
            atomic_store(&ctx->app_failed, 1);
            wake_owner(ctx);
        }
    }
    app_start_report(&as, -1);   /* it did not start, or ended before it ran */
    /* Not destroyed here: xtc_app_shutdown (api_server_stop, another thread)
     * may still be reading the app after the loop stops. The app is freed
     * once that call returned and this thread was joined. */
    return NULL;
}

void api_context_init(ApiContext *ctx,
                      const Config *cfg,
                      const TransformerWeights *weights,
                      RunState *run_state,
                      const MoEConfig *moe_cfg,
                      Tokenizer *tok,
                      ThreadPool *tp) {
    if (!ctx) return;
    memset(ctx, 0, sizeof(*ctx));
    ctx->cfg        = cfg;
    ctx->weights    = weights;
    ctx->run_state  = run_state;
    ctx->moe_cfg    = moe_cfg;
    ctx->tok        = tok;
    ctx->tp         = tp;
    ctx->server_fd  = -1;
    atomic_init(&ctx->running, 0);
    server_config_init(&ctx->server_config);
    metrics_init(&ctx->metrics);
}

static void start_parallel(ApiContext *ctx);
static TernaryError admission_check(const ApiContext *ctx);

/* After the last connection: xtc_tls_ctx_destroy needs every session gone. */
static void tls_ctx_free(ApiContext *ctx) {
    xtc_tls_ctx_destroy(ctx->tls);
    ctx->tls = NULL;
    tls_key_wipe(ctx->tls_ticket_key, sizeof(ctx->tls_ticket_key));
    ctx->tls_rotate = 0;
}

/* Everything before the app: the socket, the gate, caches, the engine's
 * tables, the batch core and the device threads. */
/* Why the --device parts cannot keep disk checkpoints (batch_core_kv_disk,
 * a tensor-parallel part, whose KV is split over its devices), or NULL. */
static const char *kv_disk_parts(const ApiContext *ctx) {
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.ops = ctx->part_ops;
    o.n_parts = ctx->n_parts;
    o.routes = ctx->placement && strcmp(ctx->placement, "data") == 0 && ctx->n_parts == 2 ? 2 : 1;
    for (int i = 0; i < ctx->n_parts; i++)
        if (ctx->part_tp[i] > 1) return "--tensor-parallel";
    return batch_core_kv_disk(&o);
}

/* What computes the parts' KV, as a KvKey.dev (prefill_kv_key's FNV-1a):
 * each part's module, device, driver, first layer and KV type. A CPU part
 * adds "kvio2": its kv_read and kv_write moved to backend.h's DvKvIo
 * order (per layer, K then V) after a week of master that wrote all K
 * rows, then all V rows. Its checkpoints from then carry the old key and
 * are never matched, so none is read in the wrong order. A part that keeps
 * prompt rows only (dv_keeps_prompt_rows) adds "canon1" likewise: its
 * checkpoints end before the prompt's last row, which older ones hold, and
 * a MoE split's still do. */
unsigned long long api_parts_kv_key(const ApiContext *ctx) {
    unsigned long long h = 0xcbf29ce484222325ULL;
    for (int i = 0; i < ctx->n_parts; i++) {
        const DvBackendOps *ops = ctx->part_ops[i];
        char drv[256] = "", id[640];
        dv_device_driver(ops, ctx->part_dev[i], drv, sizeof(drv));
        snprintf(id, sizeof(id), "%s|%s|%s|%d|%s%s;", ops->name, ops->device_name(ctx->part_dev[i]),
                 drv, ctx->part_l0[i], ctx->part_kv[i] ? ctx->part_kv[i] : "?",
                 strcmp(ops->name, "cpu") == 0 ? "|kvio2"
                 : dv_keeps_prompt_rows(ops, ctx->moe_split_n > 0) ? "|canon1" : "");
        for (const char *c = id; *c; c++) h = (h ^ (unsigned char)*c) * 0x100000001b3ULL;
    }
    return h ? h : 1;
}

/* The element type of a --device parts' store (KvDiskKvType): the parts'
 * own when they all keep one (a device's F16 or 8-bit KV moves as bytes),
 * else F32, which holds every part's rows exactly (a CPU part's F32 beside
 * a GPU part's F16). */
static int parts_kv_type(const ApiContext *ctx) {
    int type = -1;
    for (int i = 0; i < ctx->n_parts; i++) {
        DvKvIo io;
        if (ctx->part_ops[i]->kv_io_info(ctx->parts[i], &io) != 0) return KV_DISK_F32;
        if (type >= 0 && io.type != type) return KV_DISK_F32;
        type = io.type;
    }
    return type == DV_KV_F16 || type == DV_KV_Q8 ? type : KV_DISK_F32;
}

/* --kv-disk-dir: the store, keyed by the model and the LoRA adapter (a
 * checkpoint of one is wrong for another). Snapshots, which copy F32 rows,
 * are what it holds: off where they are (MLA, Qwen3, hybrid, SSM, --kv-type
 * i8/i4, --remote-layers). With --device parts the KV lives in the parts:
 * the batch core reads and writes it there (DV_ABI_KV_IO), when every
 * part's module has those ops (kv_disk_parts). */
static void kv_store_setup(ApiContext *ctx) {
    const ServerConfig *sc = &ctx->server_config;
    int want = sc->kv_disk_dir && *sc->kv_disk_dir && sc->kv_disk_mb > 0;
    const char *no_parts = ctx->n_parts ? kv_disk_parts(ctx) : NULL;
    int ok = want && ctx->run_state && !no_parts &&
             (ctx->n_parts ||
              (ctx->run_state->kv_type == KV_TYPE_F32 && ctx->run_state->key_cache)) &&
             (!ctx->moe_cfg || prompt_store_supported(ctx->moe_cfg)) && !dist_plan_active();
    KvDiskModel m;
    memset(&m, 0, sizeof(m));
    if (want && no_parts) {
        DLOG_WARN("[kv-disk] --kv-disk-dir is ignored with --device: {} keeps no disk checkpoints",
                  no_parts);
    } else if (ok) {
        /* The adapter is per request: each checkpoint carries its job's
         * KvKey (kvstore_key), not one fixed at setup. */
        kv_disk_model(&m, ctx->cfg, sc->kv_disk_weights_id, 0);
        if (ctx->n_parts) {
            ctx->parts_kv_key = api_parts_kv_key(ctx);
            kv_disk_model_kv_type(&m, parts_kv_type(ctx));
        }
    } else if (sc->kv_disk_dir && *sc->kv_disk_dir) {
        DLOG_WARN("[kv-disk] --kv-disk-dir is ignored: this model's KV cache (or --kv-type, or "
                  "--remote-layers) has no F32 rows to checkpoint");
    }
    (void)kvstore_init(&ctx->kv_store, ok ? sc->kv_disk_dir : NULL,
                       (uint64_t)(sc->kv_disk_mb > 0 ? sc->kv_disk_mb : 0) << 20, &m,
                       sc->prompt_cache_min_tokens);
    /* DAVROS_TEST_KV_INFLIGHT_MB=N: N MiB of puts may wait for the disk, not
     * KVSTORE_INFLIGHT_CAP, so a small model reaches the cap. For
     * tests/e2e_kv_disk.sh. */
    const char *cap = getenv("DAVROS_TEST_KV_INFLIGHT_MB");
    if (cap && atoi(cap) > 0) ctx->kv_store.inflight_cap = (uint64_t)atoi(cap) << 20;
    /* DAVROS_TEST_KV_READ_MB=N: likewise for the reads' buffers (read_cap). */
    const char *rcap = getenv("DAVROS_TEST_KV_READ_MB");
    if (rcap && atoi(rcap) > 0) ctx->kv_store.read_cap = (uint64_t)atoi(rcap) << 20;
    /* The prompt store's snapshots copy host rows: none with --device parts. */
    ctx->prompt_store.spill =
        kvstore_enabled(&ctx->kv_store) && !ctx->n_parts ? &ctx->kv_store : NULL;
}

/* The engine has drained (every job finished, the devices idle): the KV
 * each slot still holds goes to the disk store, so the next server finds
 * it (ROADMAP 3.15). Runs on the engine proc; the kvstore server stays up
 * until the engine is gone, so these puts are written. */
static void put_cached(void *ud, const RunState *s, const int *tokens, int n, KvKey key) {
    (void)kvstore_put_state((KvStore *)ud, key, s, tokens, n, KV_DISK_SHUTDOWN);
}

/* Paged engine cores demote what they evict to the disk store. */
static void kv_demote_setup(ApiContext *ctx) {
    if (!kvstore_enabled(&ctx->kv_store)) return;
    for (int k = 0; k < engines_n(ctx); k++) {
        EngineShared *sh = engine_at(ctx, k);
        /* -1 also for a core with no block cache (contiguous slots, device
         * parts), which evicts nothing. */
        if (sh->core) (void)batch_core_demote_to(sh->core, &ctx->kv_store);
    }
}

/* The index of engine sh (0 = ctx->engine), -1 when it is none of them
 * (a served model's engine). */
static int engine_index(ApiContext *ctx, const EngineShared *sh) {
    for (int k = 0; k < engines_n(ctx); k++)
        if (engine_at(ctx, k) == sh) return k;
    return -1;
}

typedef struct { KvEvents *hub; int engine; } KvEventsFwd;

static void kv_event_fwd(void *ud, const KvPoolEvent *e, const int *tokens) {
    const KvEventsFwd *f = (const KvEventsFwd *)ud;
    kv_events_add(f->hub, f->engine, e, tokens);
}

static int core_blocks_each(void *core, KvPoolBlockFn fn, void *ud) {
    return batch_core_kv_blocks_each((const BatchCore *)core, fn, ud);
}

/* Prompt-store snapshots described per engine, at most (they share the
 * tracker with the slots). shortcut: a store holding more entries than
 * this publishes its first KV_RECORDS_STORE only; raise it or track the
 * store by entry identity when a server keeps that many snapshots. */
#define KV_RECORDS_STORE 64

/* The prefix records of a contiguous engine, in the order kv_records
 * tracks them: slot 0 (the engine's own state, also the batch core's
 * slot 0), the batch core's other slots, then the prompt store's entries.
 * Fills tok/n/key (KvKey of each); returns the count. */
static int engine_records(EngineShared *sh, const int **tok, int *n, KvKey *key, int cap) {
    int r = 0;
    const PrefixCache *pc = sh->slot0_cache;
    tok[r] = pc ? pc->tokens : NULL; n[r] = pc ? pc->n : 0;
    key[r] = pc ? pc->key : (KvKey){ 0, 0, 0, 0 };
    r++;
    for (int i = 1; sh->core && r < cap; i++) {
        RunState *s = NULL;
        PrefixCache *spc = NULL;
        if (batch_core_slot_kv(sh->core, i, &s, &spc) != 0) break;
        tok[r] = spc->tokens; n[r] = spc->n; key[r] = spc->key;
        r++;
    }
    const PromptStore *ps = sh->pstore;
    for (int i = 0; r < cap; i++, r++) {
        const int live = ps && i < ps->n;
        tok[r] = live ? ps->entries[i].tokens : NULL;
        n[r] = live ? ps->entries[i].len : 0;
        key[r] = live ? ps->entries[i].key : (KvKey){ 0, 0, 0, 0 };
    }
    return r;
}

/* The tracker size for an engine: slot 0, the core's other slots, the
 * snapshots. */
static int engine_record_slots(EngineShared *sh) {
    int n = 1;
    RunState *s = NULL;
    PrefixCache *pc = NULL;
    while (sh->core && batch_core_slot_kv(sh->core, n, &s, &pc) == 0) n++;
    return n + KV_RECORDS_STORE;
}

/* --kv-events: on the engine proc, between steps (EngineShared.on_kv_events):
 * the KV's new block events go to the hub as one batch. A paged engine's
 * come from its pool; when the pool's ring dropped events since the last
 * batch, the hub's view of this engine's blocks is rebuilt from the pool
 * first, so the snapshot a subscriber reads after the "lost" batch is
 * right. A contiguous engine's come from comparing its prefix records
 * with what was last published (kv_records). */
static void on_engine_kv_events(EngineShared *sh) {
    ApiContext *ctx = (ApiContext *)sh->run_exclusive_ud;
    KvEventsFwd f = { ctx->kv_events, engine_index(ctx, sh) };
    if (!f.hub || f.engine < 0) return;
    long long lost = 0;
    long long before = kv_events_seq(f.hub);
    KvRecords *rec = ctx->kv_records[f.engine];
    if (rec) {
        const int cap = engine_record_slots(sh);
        const int **tok = (const int **)calloc((size_t)cap, sizeof(int *));
        int *n = (int *)calloc((size_t)cap, sizeof(int));
        KvKey *key = (KvKey *)calloc((size_t)cap, sizeof(KvKey));
        const int cnt = tok && n && key ? engine_records(sh, tok, n, key, cap) : 0;
        /* A failed update keeps the old view; the next one retries. */
        if (cnt > 0 && kv_records_update_many(rec, 0, cnt, (const int *const *)tok, n, key,
                                              kv_event_fwd, &f) > 0)
            kv_events_commit(f.hub, f.engine, 0);
        free(tok);
        free(n);
        free(key);
    } else if (batch_core_take_kv_events(sh->core, kv_event_fwd, &f, &lost) > 0 || lost) {
        kv_events_resync(f.hub, f.engine, lost, core_blocks_each, sh->core);
        kv_events_commit(f.hub, f.engine, lost);
    }
    uint8_t m = REQ_MSG_KV_EVENTS;
    if (kv_events_seq(f.hub) != before && ctx->app)
        (void)xtc_pg_send(xtc_app_registry(ctx->app), REQ_GROUP_KV_EVENTS, &m, 1);
}

static int count_member(xtc_pid_t pid, void *user) {
    (void)pid;
    (void)user;
    return 0;
}

/* GET /v1/kv_events[?since=N] (--kv-events): the block events as SSE, from
 * sequence `since` (or the Last-Event-ID header; default: from now) for as
 * long as the client listens. The stream is chunked on a kept-alive
 * connection; it ends when the client hangs up or the server stops. The
 * proc waits in the readers' group so a shutdown kills it at once, as a
 * connection with nothing in flight. Returns the status. */
static int handle_kv_events(Conn *c, ApiContext *ctx, const char *query, const char *last_id,
                            const char *extra_headers) {
    if (!ctx->kv_events) {
        send_error_ex(c, 404, "KV events are off (start with --kv-events)",
                      extra_headers);
        return 404;
    }
    /* ?since=N, else Last-Event-ID, else from now. A value that is not a
     * whole number from 0 up is a 400; a sequence the hub never issued
     * (another process's, or ahead of the stream) gets a gap event. */
    long long since = kv_events_seq(ctx->kv_events);
    const char *q = NULL;
    const char *p = query && *query == '?' ? query + 1 : NULL;
    while (p && *p) {
        if (strncmp(p, "since=", 6) == 0) q = p + 6;
        p = strchr(p, '&');
        if (p) p++;
    }
    const char *text = q ? q : last_id && *last_id ? last_id : NULL;
    if (text) {
        char *end = NULL;
        errno = 0;
        since = *text >= '0' && *text <= '9' ? strtoll(text, &end, 10) : -1;
        if (since < 0 || errno || (*end != '\0' && *end != '&')) {
            send_invalid(c, q ? "since" : "Last-Event-ID",
                         "a KV event sequence is a whole number, 0 or more", extra_headers);
            return 400;
        }
    }
    /* At most KV_EVENTS_MAX_SUBSCRIBERS streams: each wake-up from the
     * engine costs every subscriber a copy under the hub mutex the engine
     * takes next. The group is the count: its members leave it on every
     * exit, a fault or a kill included (request_exited). */
    xtc_reg_t *reg = xtc_app_registry(ctx->app);
    if (xtc_pg_members(reg, REQ_GROUP_KV_EVENTS, count_member, NULL) >= KV_EVENTS_MAX_SUBSCRIBERS) {
        char why[96];
        snprintf(why, sizeof(why), "%d KV event subscribers already (the most at once)",
                 KV_EVENTS_MAX_SUBSCRIBERS);
        send_error_ex(c, 503, why, extra_headers);
        return 503;
    }
    (void)xtc_pg_subscribe(reg, REQ_GROUP_KV_EVENTS, xtc_self());
    (void)xtc_pg_subscribe(reg, REQ_GROUP_READING, xtc_self());
    send_response_ex(c, 200, "text/event-stream", NULL, 1, extra_headers);
    int64_t quiet_since = xtc_clock_mono();
    int ok = body_write(c, ": davros kv events\n\n", 20, io_deadline(ctx)) == 0;
    while (ok && atomic_load(&ctx->running)) {
        long long next = since;
        char *batch = kv_events_since(ctx->kv_events, since, KV_EVENTS_WRITE_MAX, &next);
        if (!batch) break;
        if (batch[0]) {
            c->out = batch;
            ok = body_write(c, batch, strlen(batch), io_deadline(ctx)) == 0;
            c->out = NULL;
            since = next;
            quiet_since = xtc_clock_mono();
        }
        free(batch);
        /* More than one write's worth. */
        if (!ok || kv_events_seq(ctx->kv_events) > since) continue;
        int64_t left = quiet_since + KV_EVENTS_PING_NS - xtc_clock_mono();
        if (left <= 0) {
            ok = body_write(c, ": ping\n\n", 8, io_deadline(ctx)) == 0;
            quiet_since = xtc_clock_mono();
            continue;
        }
        uint32_t rev = 0;
        int rc = xtc_proc_wait_fd(c->fd, XTC_IO_READABLE | XTC_IO_HUP | XTC_IO_ERR, left, &rev);
        if (rc == XTC_OK && (rev & (XTC_IO_READABLE | XTC_IO_HUP | XTC_IO_ERR))) {
            char tmp[256];
            long nr = conn_probe(c->fd, tmp, sizeof(tmp));
            if ((nr != CONN_NO_DATA && nr <= 0) || (rev & (XTC_IO_HUP | XTC_IO_ERR))) ok = 0;
        }
        void *msg = NULL;
        size_t sz = 0;
        while (xtc_recv(&msg, &sz, 0) == XTC_OK) xtc_free(msg);   /* wake-ups */
    }
    (void)xtc_pg_unsubscribe(reg, REQ_GROUP_KV_EVENTS, xtc_self());
    (void)xtc_pg_unsubscribe(reg, REQ_GROUP_READING, xtc_self());
    c->keep = 0;   /* the client hung up, or the server is stopping */
    return 200;
}

/* GET /v1/kv_blocks (--kv-events): the blocks every engine caches now and
 * the event sequence they are as of. */
static int handle_kv_blocks(Conn *c, ApiContext *ctx, const char *extra_headers) {
    if (!ctx->kv_events) {
        send_error_ex(c, 404, "KV events are off (start with --kv-events)",
                      extra_headers);
        return 404;
    }
    send_json_heap(c, 200, kv_events_snapshot(ctx->kv_events), extra_headers);
    return 200;
}

/* --kv-events: one hub for every engine. A paged engine's pool records
 * its block events; any other (--parallel 1, device parts, Mamba,
 * Nemotron-H) gets a tracker of its prefix records. KV on device
 * parts is named "GPU". */
/* The hub and the trackers go (every engine that published to them is
 * gone, or never ran). */
static void kv_events_teardown(ApiContext *ctx) {
    for (int k = 0; k < DAVROS_ENGINES_MAX; k++) {
        kv_records_free(ctx->kv_records[k]);
        ctx->kv_records[k] = NULL;
    }
    kv_events_free(ctx->kv_events);
    ctx->kv_events = NULL;
}

/* The disk checkpoints' events (kvstore_events), on the kvstore proc. */
static void kv_storage_event(void *ud, const KvPoolEvent *e, const int *tokens) {
    kv_events_add(((ApiContext *)ud)->kv_events, KV_EVENTS_STORAGE, e, tokens);
}

static void kv_storage_commit(void *ud) {
    ApiContext *ctx = (ApiContext *)ud;
    long long before = kv_events_seq(ctx->kv_events);
    kv_events_commit(ctx->kv_events, KV_EVENTS_STORAGE, 0);
    uint8_t m = REQ_MSG_KV_EVENTS;
    if (kv_events_seq(ctx->kv_events) != before && ctx->app)
        (void)xtc_pg_send(xtc_app_registry(ctx->app), REQ_GROUP_KV_EVENTS, &m, 1);
}

static void kv_events_setup(ApiContext *ctx) {
    if (!ctx->server_config.kv_events) return;
    int n = engines_n(ctx);
    const int bs = ctx->engine.core && batch_core_kv_block(ctx->engine.core) > 0
                 ? batch_core_kv_block(ctx->engine.core) : BATCH_CORE_KV_BLOCK_DEFAULT;
    ctx->kv_events = kv_events_new(n, bs, xtc_clock_real() / 1000);
    for (int k = 0; ctx->kv_events && k < n; k++) {
        EngineShared *sh = engine_at(ctx, k);
        if (sh->core && batch_core_gpu(sh->core)) kv_events_set_medium(ctx->kv_events, k, "GPU");
        const int paged = sh->core && batch_core_kv_block(sh->core) > 0;
        int ok = paged ? batch_core_kv_events_enable(sh->core, KV_EVENTS_POOL) == 0
                       : (ctx->kv_records[k] = kv_records_new(engine_record_slots(sh), bs)) != NULL;
        if (!ok) {
            DLOG_WARN("[API] --kv-events: off (out of memory)");
            for (int j = 0; j < k; j++) engine_at(ctx, j)->on_kv_events = NULL;
            kv_events_teardown(ctx);
            return;
        }
        sh->on_kv_events = on_engine_kv_events;
    }
    /* --kv-disk-dir: the checkpoints as the "STORAGE" tier. */
    if (ctx->kv_events &&
        kvstore_events(&ctx->kv_store, bs, kv_storage_event, kv_storage_commit, ctx) != 0)
        DLOG_WARN("[API] --kv-events: the disk checkpoints publish no events (out of memory)");
}

static void on_engine_drained(EngineShared *sh) {
    ApiContext *ctx = (ApiContext *)sh->run_exclusive_ud;
    KvStore *k = &ctx->kv_store;
    const PrefixCache *pc = &ctx->prefix_cache;
    /* With --device parts slot 0's KV is in the parts, not in run_state:
     * its cold checkpoint went out after its prompt (batch_core). */
    if (pc->n > 0 && !ctx->n_parts)
        (void)kvstore_put_state(k, pc->key, ctx->run_state, pc->tokens, pc->n, KV_DISK_SHUTDOWN);
    /* The snapshots of the other conversations (ROADMAP 2.12). */
    (void)prompt_store_spill_all(sh->pstore);
    /* Paged (--parallel N): the slots gave their blocks back when their
     * jobs ended; the block cache still holds each sequence's full
     * blocks (a last partial block is not kept, so up to a block of
     * positions is lost). */
    if (batch_core_each_cached(sh->core, put_cached, k) >= 0) return;
    for (int i = 1; sh->core; i++) {   /* slot 0 is the engine's own state, above */
        RunState *s = NULL;
        PrefixCache *spc = NULL;
        if (batch_core_slot_kv(sh->core, i, &s, &spc) != 0) break;
        if (spc->n > 0)
            (void)kvstore_put_state(k, spc->key, s, spc->tokens, spc->n, KV_DISK_SHUTDOWN);
    }
}

/* The server's engine half (api_server.h): everything server_setup sets up
 * after its listener, which the CLI's --device run uses without one. */
TernaryError api_engine_setup(ApiContext *ctx) {
    /* Phase 21.5 / 26: the live prefix record and snapshot store exist for
     * the server's lifetime (the batch core's slot 0 shares them). */
    if (!ctx->prefix_cache.tokens && ctx->run_state)
        prefix_cache_init(&ctx->prefix_cache, ctx->run_state->max_seq_len);
    if (!ctx->prompt_store_ready) {
        prompt_store_init(&ctx->prompt_store,
                          (size_t)(ctx->server_config.prompt_cache_mb > 0
                                   ? ctx->server_config.prompt_cache_mb : 0) * 1024u * 1024u,
                          ctx->server_config.prompt_cache_min_tokens);
        ctx->prompt_store_ready = 1;
    }

    config_writer_init(&ctx->config_writer, ctx);
    kv_store_setup(ctx);

    EngineShared *sh = &ctx->engine;
    sh->cfg = ctx->cfg;
    sh->w = ctx->weights;
    sh->mc = ctx->moe_cfg;
    sh->tok = ctx->tok;
    sh->tp = ctx->tp;
    sh->slot0 = ctx->run_state;
    sh->slot0_cache = &ctx->prefix_cache;
    sh->pstore = &ctx->prompt_store;
    sh->max_waiting = ctx->server_config.queue_size;
    sh->max_queued_tokens = ctx->server_config.max_queued_tokens;
    sh->queue_timeout_s = ctx->server_config.queue_timeout_s;
    sh->step_timeout_s = ctx->server_config.step_timeout_s;
    if (!sh->run_exclusive) { sh->run_exclusive = run_exclusive; sh->run_exclusive_ud = ctx; }
    if (!sh->on_hang) sh->on_hang = on_engine_hang;
    if (!sh->on_lost) sh->on_lost = on_engine_lost;
    if (kvstore_enabled(&ctx->kv_store)) sh->on_drained = on_engine_drained;
    TernaryError pe = admission_check(ctx);
    if (pe == TN_OK) pe = engines_plan(ctx);
    if (pe == TN_OK) {
        start_parallel(ctx);
#if !defined(__linux__)
        ctx->sized_pending = mapped_file_pending_bytes();
#endif
        sh->capacity = ctx->parallel_slots > 0 ? ctx->parallel_slots : 1;
        pe = start_devices(ctx) != 0 ? TN_ERR_THREAD_CREATE : start_engines(ctx);
        if (pe == TN_OK) kv_events_setup(ctx);
        if (pe == TN_OK) kv_demote_setup(ctx);
    }
    /* Everything start-up sizes from the free memory is sized: the mapped
     * files are read in, the --serve-model models' too. */
    if (pe == TN_OK) {
        ctx->startup_sized = 1;
        mapped_file_read_in();
    }
    if (pe == TN_OK) {
        /* The startup probes (placement, the MoE split's groups, an
         * encoder's rounds) ran on the GPU and the SIMD pools: each
         * mirrored series starts from their totals, so /metrics counts
         * serving alone (review w8-place-4, F2). */
        ctx->metrics.mirror_seed = 1;
        devices_metrics_mirror(ctx);
        ctx->metrics.mirror_seed = 0;
    }
    if (pe != TN_OK) {
        stop_devices(ctx);
        batch_core_destroy(sh->core);
        sh->core = NULL;
        threadpool_destroy(ctx->engine0_tp);
        ctx->engine0_tp = NULL;
        threadpool_destroy(ctx->draft_tp);
        ctx->draft_tp = NULL;
        free(ctx->engine_cpus);
        ctx->engine_cpus = NULL;
    }
    return pe;
}

/* The server's side of --isolate-engine's engines: the settings request
 * procs and the link read from EngineShared (the queue's, which the link
 * applies while no child serves), and what api_engine_setup makes that the
 * server's own routes use (the config writer, the prompt cache's counters
 * stay empty here: they are the child's). */
static TernaryError elink_engine_setup(ApiContext *ctx) {
    config_writer_init(&ctx->config_writer, ctx);
    EngineShared *sh = &ctx->engine;
    sh->cfg = ctx->cfg;
    sh->w = ctx->weights;
    sh->mc = ctx->moe_cfg;
    sh->tok = ctx->tok;
    sh->tp = ctx->tp;
    sh->max_waiting = ctx->server_config.queue_size;
    sh->max_queued_tokens = ctx->server_config.max_queued_tokens;
    sh->queue_timeout_s = ctx->server_config.queue_timeout_s;
    sh->step_timeout_s = ctx->server_config.step_timeout_s;
    sh->capacity = ctx->server_config.parallel > 1 ? ctx->server_config.parallel : 1;
    ctx->parallel_slots = sh->capacity;
    /* --engines N: the engine process plans them (engines_plan) and its
     * hello says how many it runs; the server keeps a shell of each, the
     * EngineShared request procs admit to and the link serves. */
    if (ctx->n_engines > 1) {
        if (ctx->n_engines > EP_MAX_ENGINES) ctx->n_engines = EP_MAX_ENGINES;
        ctx->xeng = (ApiEngine *)calloc((size_t)(ctx->n_engines - 1), sizeof(ApiEngine));
        if (!ctx->xeng) return TN_ERR_OOM;
        for (int k = 1; k < ctx->n_engines; k++) {
            ApiEngine *x = &ctx->xeng[k - 1];
            snprintf(x->name, sizeof(x->name), "engine%d", k);
            x->sh.cfg = sh->cfg; x->sh.w = sh->w; x->sh.mc = sh->mc; x->sh.tok = sh->tok;
            x->sh.max_waiting = sh->max_waiting;
            x->sh.max_queued_tokens = sh->max_queued_tokens;
            x->sh.queue_timeout_s = sh->queue_timeout_s;
            x->sh.step_timeout_s = sh->step_timeout_s;
            x->sh.capacity = sh->capacity;
            x->sh.reg_name = x->name;
        }
        engines_metrics_create(ctx);
    }
    return TN_OK;
}

static TernaryError server_setup(int port, ApiContext *ctx) {
    if (!ctx) return TN_ERR_INVALID_ARGS;

    /* 2026-07-15: a client that disconnects mid-response would otherwise
     * deliver SIGPIPE to the whole process. Sends also use MSG_NOSIGNAL. */
#ifdef SIGPIPE   /* Winsock has no SIGPIPE */
    signal(SIGPIPE, SIG_IGN);
#endif

    /* Connection cap (--max-connections): every xtc_net socket is charged
     * one XTC_RES_FDS unit; the listen socket below is one of them. */
    int max_conn = ctx->server_config.max_connections > 0
                   ? ctx->server_config.max_connections : DAVROS_MAX_CONNECTIONS_DEFAULT;
    xtc_res_caps_t caps = XTC_RES_CAPS_INIT;
    caps.fds = max_conn + 1;
    if (xtc_res_init(&ctx->net_res, &caps) != XTC_OK || xtc_res_attach_net(&ctx->net_res) != XTC_OK)
        return TN_ERR_INVALID_CONFIG;
    /* Request-buffer bytes of every request proc's memory context: counted
     * (used, high-water) for /metrics, not capped (the body limit bounds
     * each request; a server-wide cap is not a setting yet). */
    xtc_res_caps_t mcaps = XTC_RES_CAPS_INIT;
    mcaps.mem_bytes = 0;
    (void)xtc_res_init(&ctx->req_mem, &mcaps);

    /* --tls-cert/--tls-key: loaded here so a bad or mismatched pair stops
     * the start with an error instead of failing every handshake. */
    if (ctx->server_config.tls_cert && !ctx->tls) {
        if (!conn_tls_available()) {
            fprintf(stderr, "Error: --tls-cert: this build has no TLS (rebuild with OpenSSL's "
                            "headers installed, or make TLS=1)\n");
            (void)xtc_res_attach_net(NULL);
            return TN_ERR_UNSUPPORTED;
        }
        xtc_tls_opts_t topts = XTC_TLS_OPTS_INIT;
        topts.cert_file = ctx->server_config.tls_cert;
        topts.key_file = ctx->server_config.tls_key;
        topts.min_version = XTC_TLS_VER_12;
        topts.alpn_protos = "\x08http/1.1";
        /* --tls-session-tickets: TLS 1.3 resumes by ticket, 1.2 also by the
         * server's session-ID cache. The ticket key is ours, so the
         * tls-keys child can rotate it (tls_keys_main). */
        topts.session_tickets = ctx->server_config.tls_session_tickets;
        topts.session_cache_size = ctx->server_config.tls_session_tickets > 0
                                       ? DAVROS_TLS_SESSION_CACHE : 0;
        int trc = xtc_tls_ctx_create(XTC_TLS_SERVER, &topts, &ctx->tls);
        if (trc != XTC_OK) {
            fprintf(stderr, "Error: --tls-cert %s / --tls-key %s: %s (want a PEM certificate "
                            "chain and its matching, unencrypted PEM private key)\n",
                    ctx->server_config.tls_cert, ctx->server_config.tls_key, xtc_strerror(trc));
            ctx->tls = NULL;
            (void)xtc_res_attach_net(NULL);
            return TN_ERR_INVALID_ARGS;
        }
        if (topts.session_tickets > 0) {
            trc = tls_ticket_key_new(ctx, 0);
            ctx->tls_rotate = trc == XTC_OK;
            if (trc == XTC_E_NOSYS) {
                DLOG_WARN("[TLS] this TLS library keeps its own ticket key: it is not rotated, "
                          "and a restart is the way to change it");
            } else if (trc != XTC_OK) {
                fprintf(stderr, "Error: --tls-session-tickets: cannot make a ticket key (%s)\n",
                        xtc_strerror(trc));
                tls_ctx_free(ctx);
                (void)xtc_res_attach_net(NULL);
                return TN_ERR_INVALID_ARGS;
            }
        }
    }

    /* --host (127.0.0.1 by default). Off loopback every route but /health,
     * /ready and /load is open to the network, so an API key is required
     * there (a refusal, not a warning: a warning in a service log is not
     * read before the port is reached). The test is on the address the
     * resolver gives, the one the socket binds, not on the text: a name, or
     * a spelling the resolver reads its own way ("0127.0.0.1" is octal for
     * 87.0.0.1), is judged by where it binds. When the lookup fails (on
     * Windows before Winsock is set up) the text decides, and the listen
     * reports the bad address. Bound here, on the caller's thread, so a
     * busy port or a bad address is reported synchronously. */
    BindAddr ba, bound;
    if (bind_addr_parse(ctx->server_config.host, &ba) != 0) {
        fprintf(stderr, "Error: --host %s is not an address\n", ctx->server_config.host);
        tls_ctx_free(ctx);
        (void)xtc_res_attach_net(NULL);
        return TN_ERR_INVALID_ARGS;
    }
    char addr[64];
    xtc_net_family_t family = ba.ipv6 ? XTC_NET_INET6 : XTC_NET_INET;
    if (xtc_dns_resolve(ba.host, port, family, addr, sizeof(addr)) != XTC_OK ||
        bind_addr_parse(addr, &bound) != 0)
        bound = ba;
    if (!bound.loopback && !ctx->server_config.auth.api_key) {
        int differs = strcmp(ba.host, bound.host) != 0;
        fprintf(stderr, "Error: --host %s%s%s%s is reachable from other hosts; start with "
                        "--api-key <key> (clients send Authorization: Bearer <key>), or use "
                        "--host 127.0.0.1\n",
                ba.host, differs ? " (" : "", differs ? bound.host : "", differs ? ")" : "");
        tls_ctx_free(ctx);
        (void)xtc_res_attach_net(NULL);
        return TN_ERR_INVALID_CONFIG;
    }
    if (!bound.loopback && !ctx->tls)
        DLOG_WARN("[API] listening on {} without --tls-cert: the API key and every request "
                  "cross the network in clear text", ba.host);
    xtc_tcp_opts_t to = XTC_TCP_OPTS_INIT;
#if defined(_WIN32)
    /* Windows' SO_REUSEADDR binds a port another server listens on, and
     * the two split its connections (libxtc report 46); without it a port
     * in TIME_WAIT binds there anyway, and one in use is refused, as on
     * POSIX with it. */
    to.reuseaddr = 0;
#endif
    int fd = -1;
    int rc = xtc_net_listen(ba.ipv6 ? XTC_NET_INET6 : XTC_NET_INET, ba.host, port, &to, &fd);
    if (rc != XTC_OK) {
        tls_ctx_free(ctx);
        (void)xtc_res_attach_net(NULL);
        return rc == XTC_E_INVAL ? TN_ERR_SOCKET_BIND : TN_ERR_SOCKET_CREATE;
    }
    ctx->server_fd = fd;
    if (xtc_gate_create(&ctx->req_gate) != XTC_OK) {
        tls_ctx_free(ctx);
        xtc_net_close(ctx->server_fd);
        ctx->server_fd = -1;
        (void)xtc_res_attach_net(NULL);
        return TN_ERR_OOM;
    }

    /* --isolate-engine: the engines run in the engine process; the link
     * stands for them here (app_prepare). */
    TernaryError pe = isolated_parent(ctx) ? elink_engine_setup(ctx) : api_engine_setup(ctx);
    if (pe != TN_OK) {
        tls_ctx_free(ctx);
        xtc_gate_destroy(ctx->req_gate);
        ctx->req_gate = NULL;
        xtc_net_close(ctx->server_fd);
        ctx->server_fd = -1;
        (void)xtc_res_attach_net(NULL);
        return pe;
    }

    return TN_OK;
}

static void print_endpoints(int port, const ApiContext *ctx);
static void server_teardown(ApiContext *ctx);

/* Undoes server_setup when no app ran. */
static void setup_undo(ApiContext *ctx) {
    atomic_store(&ctx->running, 0);
    stop_devices(ctx);
    kv_events_teardown(ctx);
    xtc_gate_destroy(ctx->req_gate);
    ctx->req_gate = NULL;
    tls_ctx_free(ctx);
    xtc_net_close(ctx->server_fd);
    ctx->server_fd = -1;
    (void)xtc_res_attach_net(NULL);
}

TernaryError api_server_run(int port, ApiContext *ctx) {
    TernaryError e = server_setup(port, ctx);
    if (e != TN_OK) return e;
    atomic_store(&ctx->running, 1);
    ctx->owner_thread = pthread_self();   /* on_engine_lost's SIGTERM: the drain below */
    /* SIGINT/SIGTERM drain the app (libxtc's self-pipe handler and watcher
     * proc), so no thread waits for signals. */
    xtc_app_drain_report_t rep = XTC_APP_DRAIN_REPORT_INIT;
    /* DAVROS_TEST_DRAIN_MS=N: the drain's deadline, for tests. */
    const char *drain = getenv("DAVROS_TEST_DRAIN_MS");
    const int64_t drain_ns = drain && atoi(drain) > 0 ? (int64_t)atoi(drain) * 1000000LL
                                                      : SHUTDOWN_DRAIN_NS;
    if (!app_prepare(ctx, NULL, NULL) ||
        xtc_app_drain_on_signal(ctx->app, drain_ns, SHUTDOWN_FORCE_NS, &rep) != XTC_OK) {
        app_undo(ctx);
        setup_undo(ctx);
        return TN_ERR_THREAD_CREATE;
    }
    print_endpoints(port, ctx);
    printf("Press Ctrl+C to stop.\n");
    fflush(stdout);
    (void)xtc_app_run(ctx->app);   /* until a signal's drain, or the supervisor gives up */
    /* A signal's drain fills the report before xtc_app_run returns; an empty
     * one means the supervisor gave up (too many restarts). */
    if (rep.n_children == 0) {
        DLOG_ERROR("[API] the server's supervisor gave up after repeated crashes; stopping");
        atomic_store(&ctx->app_failed, 1);
        /* --isolate-engine: the engine process used its restart budget, as a
         * lost device does: 70 (EX_SOFTWARE) for the service manager. */
        if (isolated_parent(ctx) && atomic_load(&ctx->elink.child_deaths) > 0 &&
            !atomic_load(&ctx->elink.start_failed))
            atomic_store(&ctx->device_lost, 1);
    }
    printf("\nShutting down...\n");
    atomic_store(&ctx->running, 0);
    if (ctx->pressure) { xtc_slab_pressure_destroy(ctx->pressure); ctx->pressure = NULL; }
    server_teardown(ctx);
    return TN_OK;
}

/* The engine process (api/engine_child.h): the engines' app, no listener.
 * ready() is called on the app's loop once it runs (with the app's registry
 * set on each engine), and the app runs until the engine child's root asks it to drain
 * (api_engine_child_stop) or its supervisor gives up. */
/* The running app, for api_engine_child_stop(); cleared (under the lock)
 * before the app is torn down, so a stop never reaches a freed app. */
static xtc_app_t *g_child_app;
static ApiContext *g_child_ctx;   /* the engine process's, for its snapshot's restarts */

static int child_restarts(void) { return g_child_ctx ? engine_restarts(g_child_ctx) : 0; }
static int child_unwritten(int *busy) { return kvstore_unwritten(&g_child_ctx->kv_store, busy); }
static pthread_mutex_t g_child_app_mu = PTHREAD_MUTEX_INITIALIZER;

typedef struct {
    ApiContext *ctx;
    void      (*ready)(ApiContext *ctx);
} ChildStart;

static void child_running(void *arg) {
    ChildStart *cs = (ChildStart *)arg;
    cs->ready(cs->ctx);
}

int api_engine_child_run(ApiContext *ctx, void (*ready)(ApiContext *ctx)) {
    if (api_engine_setup(ctx) != TN_OK) return 1;
    atomic_store(&ctx->running, 1);
    ctx->owner_thread = pthread_self();
    ChildStart cs = { ctx, ready };
    if (!app_prepare(ctx, child_running, &cs)) {
        app_undo(ctx);
        return 1;
    }
    pthread_mutex_lock(&g_child_app_mu);
    g_child_app = ctx->app;
    pthread_mutex_unlock(&g_child_app_mu);
    g_child_ctx = ctx;
    engine_child_restarts = child_restarts;
    engine_child_unwritten = child_unwritten;
    /* DAVROS_TEST_APP_RUN_MS=N: the engines' app runs N ms after it was
     * made, so a server stopped at once stops it that early (tests/
     * e2e_engine_process.sh). */
    const char *hold = getenv("DAVROS_TEST_APP_RUN_MS");
    if (hold && atoi(hold) > 0) (void)xtc_thrd_sleep_ns((int64_t)atoi(hold) * 1000000LL);
    (void)xtc_app_run(ctx->app);
    pthread_mutex_lock(&g_child_app_mu);
    g_child_app = NULL;
    pthread_mutex_unlock(&g_child_app_mu);
    atomic_store(&ctx->running, 0);
    server_teardown(ctx);
    return 0;
}

/* The engine process's /metrics page (EP_TEXT_METRICS): its device
 * mirrors brought up to date, then its whole registry. */
char *api_engine_child_metrics(ApiContext *ctx) {
    enum { CAP = 256 * 1024 };
    char *buf = (char *)malloc(CAP);
    if (!buf) return NULL;
    devices_metrics_mirror(ctx);
    size_t len = 0;
    buf[0] = '\0';
    if (davros_stats_render(buf, CAP, &len) != 0) { free(buf); return NULL; }
    return buf;
}

/* The engine process's GET /v1/prompt_cache body (EP_TEXT_PROMPT_CACHE).
 * The prompt store's and the prefix cache's counters are plain fields the
 * engine writes on the app's loop, and the caller is a proc of the engine
 * child's root, on another thread: a proc on the app's loop renders them.
 * NULL when the app is stopping or its loop did not run the proc within
 * the server's own bound for the call (the server then answers from its
 * own, empty, counters). */
static void child_prompt_cache_main(void *arg) {
    (void)xtc_promise_set((xtc_promise_t *)arg, (intptr_t)api_prompt_cache_json(g_child_ctx),
                          XTC_OK);
}

char *api_engine_child_prompt_cache(void) {
    xtc_promise_t *done = NULL;
    xtc_future_t *fut = NULL;
    if (xtc_future_create(&done, &fut) != XTC_OK) return NULL;
    pthread_mutex_lock(&g_child_app_mu);
    if (!g_child_app || xtc_proc_spawn(xtc_app_loop(g_child_app), child_prompt_cache_main, done,
                                       NULL, NULL) != XTC_OK)
        xtc_promise_destroy(done);   /* the future completes, with no body */
    pthread_mutex_unlock(&g_child_app_mu);
    intptr_t json = 0;
    /* shortcut: a wait that runs out leaves the future (and a body set
     * later) unfreed; only an app that is stopping does not run the proc,
     * and its process exits next. Own the pair by reference if a live
     * app's loop can ever stall this long. */
    return xtc_future_wait(fut, &json, 2000LL * 1000 * 1000) == XTC_OK ? (char *)json : NULL;
}

void api_engine_child_stop(void) {
    pthread_mutex_lock(&g_child_app_mu);
    /* The engines had their drain: only the forced phase is left. */
    if (g_child_app) app_shutdown(g_child_app, 0);
    pthread_mutex_unlock(&g_child_app_mu);
}

int api_batch_route(const char *path) {
    static const char *const ok[] = { "/v1/chat/completions", "/v1/completions", "/v1/embeddings",
                                      "/v1/responses", "/v1/messages", "/v1/rerank",
                                      "/v1/systemone", "/v1/systemone/batch" };
    for (size_t i = 0; i < sizeof(ok) / sizeof(ok[0]); i++)
        if (strcmp(path, ok[i]) == 0) return 1;
    return 0;
}

TernaryError api_server_start(int port, ApiContext *ctx) {
    TernaryError e = server_setup(port, ctx);
    if (e != TN_OK) return e;
    atomic_store(&ctx->running, 1);
    AppStart as;
    memset(&as, 0, sizeof(as));
    as.ctx = ctx;
    pthread_mutex_init(&as.mu, NULL);
    pthread_cond_init(&as.cv, NULL);
    ctx->owner_thread = pthread_self();
    /* The app thread blocks every signal (inherited mask): SIGINT/SIGTERM
     * belong to the thread that waits for them (main.c). */
    int ok = davros_rt_thread_create(&ctx->app_thread, app_thread_main, &as) == 0;
    if (ok) {
        pthread_mutex_lock(&as.mu);
        while (as.ready == 0) pthread_cond_wait(&as.cv, &as.mu);
        ok = as.ready == 1;
        pthread_mutex_unlock(&as.mu);
        if (!ok) {
            pthread_join(ctx->app_thread, NULL);
            app_undo(ctx);
        }
    }
    pthread_cond_destroy(&as.cv);
    pthread_mutex_destroy(&as.mu);
    if (!ok) {
        setup_undo(ctx);
        return TN_ERR_THREAD_CREATE;
    }
    ctx->app_thread_started = 1;
    if (port != 0) print_endpoints(port, ctx);   /* 0: davros batch's private port */
    return TN_OK;
}

static void print_endpoints(int port, const ApiContext *ctx) {
    const char *sch = ctx->tls ? "https" : "http";
    BindAddr ba;
    char h[300];
    if (bind_addr_parse(ctx->server_config.host, &ba) != 0) (void)bind_addr_parse(NULL, &ba);
    bind_addr_url_host(&ba, h, sizeof(h));
    printf("[API] Server listening on %s://%s:%d\n", sch, h, port);
    printf("[API] Endpoints:\n");
    printf("[API]   GET  %s://%s:%d/v1/models\n", sch, h, port);
    printf("[API]   POST %s://%s:%d/v1/chat/completions\n", sch, h, port);
    printf("[API]   POST %s://%s:%d/v1/chat/completions/cancel\n", sch, h, port);
    printf("[API]   GET  %s://%s:%d/health\n", sch, h, port);
    printf("[API]   GET  %s://%s:%d/docs\n", sch, h, port);
    if (ctx->server_config.web_ui != WEBUI_MODE_OFF)
        printf("[API]   GET  %s://%s:%d/  (web chat UI%s)\n", sch, h, port,
               ctx->server_config.static_dir ? ", served from disk" : "");
    if (ctx->server_config.metrics.enabled)
        printf("[API]   GET  %s://%s:%d/metrics\n", sch, h, port);
    if (ctx->server_config.cors.enabled)
        printf("[API]   CORS enabled (%d allowed origin%s)\n", ctx->server_config.cors.num_origins,
               ctx->server_config.cors.num_origins == 1 ? "" : "s");
    if (ctx->server_config.auth.api_key)
        printf("[API]   Auth enabled (Authorization: Bearer <key> required)\n");
}

/* What batch_core_paged reads of the server's parts (n_parts of them, 0: none), as
 * start_parallel will give them: their ops, the route count and the disk store. */
static void parts_paging(const ApiContext *ctx, int n_parts, BatchCoreOptions *o) {
    memset(o, 0, sizeof(*o));
    o->n_parts = n_parts;
    o->ops = ctx->part_ops;
    o->part = ctx->parts;
    o->routes = ctx->placement && strcmp(ctx->placement, "data") == 0 && n_parts == 2 ? 2 : 1;
    if (n_parts && kvstore_enabled(&ctx->kv_store)) o->kv_store = (KvStore *)&ctx->kv_store;
}

/* --admission for the batch core of the primary model (BatchCoreOptions.
 * admission): the asked mode, or, unset, estimate where the KV is paged and
 * reserve where the slots keep it contiguous. */
static int core_admission(const ApiContext *ctx, const MoEConfig *mc, int n_parts) {
    BatchCoreOptions o;
    parts_paging(ctx, n_parts, &o);
    if (ctx->server_config.admission >= 0) return ctx->server_config.admission;
    return batch_core_paged(mc, &o) ? BATCH_CORE_ADMIT_ESTIMATE : BATCH_CORE_ADMIT_RESERVE;
}

/* --admission estimate on a model whose batched slots keep contiguous KV
 * (MLA, the recurrent models, device parts): refused at start with the
 * reason, not ignored (TN_ERR_INVALID_CONFIG). Only when the batch core will
 * run: a sequential server has no admission to choose. */
static TernaryError admission_check(const ApiContext *ctx) {
    int batched = ctx->server_config.parallel > 1 || ctx->n_parts || ctx->prefill_part;
    if (!batched || ctx->server_config.admission < 0) return TN_OK;
    BatchCoreOptions o;
    parts_paging(ctx, ctx->n_parts, &o);
    o.admission = ctx->server_config.admission;
    const char *why = batch_core_admission_refusal(ctx->moe_cfg, &o);
    if (!why) return TN_OK;
    DLOG_ERROR("[API] {}", why);
    return TN_ERR_INVALID_CONFIG;
}

/* Phase 23 stage 2b: --parallel N > 1 builds the batch core when the model
 * can run batched; otherwise (or if it cannot be set up) the server stays
 * sequential and /v1/config says why. */
static void start_parallel(ApiContext *ctx) {
    int want = ctx->server_config.parallel;
    ctx->parallel_slots = 1;
    ctx->parallel_note = NULL;
    /* With device parts every request goes through the batch core (the
     * parts' forward pass), even one at a time; so with a prefill device. */
    if ((ctx->n_parts || ctx->prefill_part) && want < 1) want = 1;
    if (want > 1 && !batch_core_supported(ctx->weights, ctx->moe_cfg)) {
        ctx->parallel_note = "this model architecture runs one request at a time "
                             "(batched serving covers dense, Qwen3, Qwen3.5, MLA, Mamba, "
                             "Nemotron-H and routed-expert models)";
    } else if (want > 1 || ctx->n_parts || ctx->prefill_part) {
        /* The batch core drafts at most SPEC_POLICY_MAX_DEPTH rows per job
         * and step; the CLI's --draft-model loop takes up to 64. */
        if (ctx->server_config.spec_tokens > SPEC_POLICY_MAX_DEPTH) {
            printf("[spec] --spec-tokens %d: the server drafts at most %d tokens per step; using %d\n",
                   ctx->server_config.spec_tokens, SPEC_POLICY_MAX_DEPTH, SPEC_POLICY_MAX_DEPTH);
            ctx->server_config.spec_tokens = SPEC_POLICY_MAX_DEPTH;
        }
        int rows = ctx->server_config.parallel_batch;
        if (rows < want) rows = want;    /* every slot needs a row per step */
        /* All slots share the KV budget one context was sized from, or the
         * larger pool --kv-ram-fraction of free memory holds. */
        long long budget = kv_strategy_budget_tokens(ctx->cfg, ctx->moe_cfg, tn_get_free_ram());
        if (budget < ctx->run_state->max_seq_len) budget = ctx->run_state->max_seq_len;
        budget /= engines_planned(ctx);   /* --engines N: each its share (engines_plan) */
        BatchCoreOptions o;
        memset(&o, 0, sizeof(o));
        o.n_slots = want; o.max_batch_rows = rows; o.kv_budget_tokens = budget; o.groups = 1;
        o.max_seqs = ctx->server_config.max_seqs;
        o.prefill_budget = ctx->server_config.prefill_budget;
        o.admission = core_admission(ctx, ctx->moe_cfg, ctx->n_parts);
        o.admit_second = ctx->server_config.prompt_cache_admit_second;
        o.spec_tokens = ctx->server_config.spec_tokens;
        /* A draft model runs on the SIMD pool from the core's plan thread:
         * the core keeps it only where no CPU part shares the pool
         * (batch_core_drafts). */
        o.draft_cfg = ctx->draft_cfg;
        o.draft_w = ctx->draft_w;
        o.draft_mc = ctx->draft_mc;
        o.draft_on_part = ctx->draft_on_part;
        /* --draft-threads: a pool for the draft beside a CPU part, whose
         * forward pass holds the main pool on cpu0's thread. Only on cores
         * the main pool leaves free: sharing them would slow the CPU part
         * by more than the draft saves. Unpinned, as the main pool is. */
        if (ctx->draft_cfg && ctx->server_config.draft_threads > 0 && ctx->n_parts > 0 &&
            !ctx->draft_tp) {
            const int want = ctx->server_config.draft_threads, cores = tn_cpu_physical_cores();
            const int spare = cores - ctx->tp->num_threads;
            if (want > spare)
                DLOG_WARN("[spec] --draft-threads {}: only {} of the {} cores are free beside "
                          "the {} threads of the main pool; no draft beside the CPU part",
                          want, spare > 0 ? spare : 0, cores, ctx->tp->num_threads);
            else if (!(ctx->draft_tp = threadpool_create(want)))
                DLOG_WARN("[spec] --draft-threads {}: the draft's pool could not start", want);
        }
        o.draft_tp = ctx->draft_tp;
        static int route[6];
        if (ctx->prefill_part) {
            o.prefill_ops = ctx->prefill_ops;
            o.prefill_part = ctx->prefill_part;
            o.prefill_min_rows = ctx->prefill_min_rows;
            o.prefill_max_rows = ctx->prefill_max_rows;
            o.prefill_cpu_w = ctx->prefill_cpu_w;
            o.prefill_cpu_r = ctx->prefill_cpu_r;
            o.prefill_may_off = ctx->prefill_may_off;
        }
        if (ctx->n_parts) {
            api_parts_options(ctx, want, &o, route);
            /* kv_store_setup enabled the store only for parts that keep it. */
            if (kvstore_enabled(&ctx->kv_store)) o.kv_store = &ctx->kv_store;
        }
        ctx->engine.core = batch_core_create(ctx->cfg, ctx->weights, ctx->run_state,
                                             &ctx->prefix_cache, &ctx->prompt_store, ctx->moe_cfg,
                                             ctx->tok, ctx->engine0_tp ? ctx->engine0_tp : ctx->tp,
                                             &o);
        if (ctx->engine.core) {
            ctx->engine.auto_mode = ctx->auto_mode;
            ctx->engine.auto_pred_step = ctx->auto_pred_step;
            ctx->parallel_slots = want;
            /* Paged, the pool's positions; else the budget computed above. */
            long long pool = batch_core_kv_budget(ctx->engine.core);
            ctx->parallel_kv_budget = pool > 0 ? pool : budget;
            ctx->parallel_kv_block = batch_core_kv_block(ctx->engine.core);
            ctx->spec_draft = batch_core_drafts(ctx->engine.core);
        } else {
            ctx->parallel_note = "could not allocate the parallel slots (out of memory?)";
        }
    }
    /* --spec auto (2026-11-21, floki): on the RTX 3070 Ti prompt lookup
     * gave 1.1-1.8x at 1 and 4 requests and the same at 16; on the CPU a
     * chat prompt at 1 request ran within noise of no drafts, so there it
     * stays off. */
    if (ctx->server_config.spec_ngram < 0) ctx->server_config.spec_ngram = ctx->engine.core && ctx->n_parts > 0;
    if (ctx->draft_cfg && !ctx->spec_draft)
        DLOG_WARN("[spec] --draft-model drafts in the batched server only (--parallel 2 or more, "
                  "or a GPU --device), and beside a CPU part (a layer split, data mode) only "
                  "with --draft-threads; requests run without it");
    if (want > 1)
        printf("[API] Parallel: %d request%s at once%s%s%s\n", ctx->parallel_slots,
               ctx->parallel_slots == 1 ? "" : "s", ctx->parallel_note ? " — " : "",
               ctx->parallel_note ? ctx->parallel_note : "",
               ctx->parallel_note ? "" : " (batched)");
}

/* --engines N (ROADMAP 2.11): each engine's own physical cores, one NUMA
 * node's while it has room (threading/cpu_plan.h), when the host has
 * N x engine_threads of them; else no pinning, with a notice.
 * DAVROS_ENGINE_PIN=0 turns it off (A/B aid). */
static void engines_pin_plan(ApiContext *ctx) {
    int n = ctx->n_engines, per = ctx->engine_threads;
    const char *pin = getenv("DAVROS_ENGINE_PIN");
    if (pin && strcmp(pin, "0") == 0) {
        printf("[API] Engines: not pinned (DAVROS_ENGINE_PIN=0)\n");
        return;
    }
    CpuPlanCpu *host = NULL;
    int nh = cpu_plan_topology(&host);
    int *cpus = nh > 0 ? (int *)malloc((size_t)n * (size_t)per * sizeof(int)) : NULL;
    if (cpus && cpu_plan_engines(host, nh, n, per, cpus) == 0) {
        ctx->engine_cpus = cpus;
        printf("[API] Engines: planned on %d cores each (engine 0 from CPU %d, engine %d from "
               "CPU %d)\n", per, cpus[0], n - 1, cpus[(n - 1) * per]);
    } else {
        free(cpus);
        printf("[API] Engines: not pinned (%d engines x %d threads need that many physical "
               "cores)\n", n, per);
    }
    free(host);
}

/* Engine k's pool threads' CPUs (all but its device thread's), or NULL. */
static const int *engine_pool_cpus(const ApiContext *ctx, int k) {
    return ctx->engine_cpus ? ctx->engine_cpus + (size_t)k * ctx->engine_threads + 1 : NULL;
}

/* Engine k's device thread's CPU, or -1. */
static int engine_device_cpu(const ApiContext *ctx, int k) {
    return ctx->engine_cpus ? ctx->engine_cpus[(size_t)k * ctx->engine_threads] : -1;
}

/* Engine k's SIMD pool, pinned as planned. A plan the OS refuses (a CPU
 * gone offline since the plan; on Windows a CPU outside the process's
 * affinity mask, which libxtc's topology lists there) drops the plan for
 * every engine, so none is pinned and the server starts as it would
 * unpinned; engines already made keep their pins, which the OS accepted. */
static ThreadPool *engine_pool(ApiContext *ctx, int k) {
    ThreadPool *tp = threadpool_create_ex(ctx->engine_threads, engine_pool_cpus(ctx, k));
    if (tp || !ctx->engine_cpus) return tp;
    DLOG_WARN("[API] Engines: not pinned (the OS refused engine {}'s CPUs, from CPU {})", k,
              engine_device_cpu(ctx, k));
    free(ctx->engine_cpus);
    ctx->engine_cpus = NULL;
    return threadpool_create_ex(ctx->engine_threads, NULL);
}

/*
 * --engines N, before engine 0's batch core is made: whether N engines can
 * run, and on how many threads each. They need a CPU model served batched
 * (--parallel >= 2, no device parts, an architecture batch_core_supported()
 * covers); otherwise the server warns and runs one engine on all of main's
 * threads. With N engines, engine 0's batch core gets a pool of its own
 * (engine0_tp) of --engine-threads, or main's threads / N; exclusive jobs
 * keep main's pool. Each engine's KV pool gets 1/N of the budget
 * (start_parallel), so N engines need N contexts of KV: TN_ERR_OOM, with
 * the numbers, when the budget holds fewer.
 */
static TernaryError engines_plan(ApiContext *ctx) {
    int n = ctx->n_engines;
    if (n <= 1) return TN_OK;
    /* A prefill device's part takes one chunk at a time and belongs to
     * engine 0's core: engines 1..n-1 would run their prompts on the CPU. */
    if (ctx->n_parts || ctx->prefill_part || ctx->server_config.parallel < 2 ||
        !batch_core_supported(ctx->weights, ctx->moe_cfg)) {
        DLOG_WARN("[API] --engines {}: one engine on all {} threads (several engines need a "
                  "model on the CPU served batched, --parallel >= 2, and no --device)", n,
                  ctx->tp->num_threads);
        ctx->n_engines = 1;
        return TN_OK;
    }
    long long ctx_len = ctx->run_state->max_seq_len;
    long long budget = kv_strategy_budget_tokens(ctx->cfg, ctx->moe_cfg, tn_get_free_ram());
    if (budget / n < ctx_len) {
        DLOG_ERROR("[API] --engines {}: each engine needs KV for one whole context ({} tokens), "
                   "but the KV budget holds {} tokens in all ({} per engine); use fewer engines, "
                   "a smaller --ctx-size or a larger --kv-ram-fraction", n, ctx_len, budget,
                   budget / n);
        return TN_ERR_OOM;
    }
    int t = ctx->engine_threads > 0 ? ctx->engine_threads : ctx->tp->num_threads / n;
    ctx->engine_threads = t < 1 ? 1 : t;
    engines_pin_plan(ctx);
    ctx->engine0_tp = engine_pool(ctx, 0);
    return ctx->engine0_tp ? TN_OK : TN_ERR_THREAD_CREATE;
}

/* Engines the KV budget is shared by: n_engines once engines_plan() kept it. */
static int engines_planned(const ApiContext *ctx) {
    return ctx->engine0_tp ? ctx->n_engines : 1;
}

/*
 * --engines N: engines 1..N-1, each a CPU batch core of --parallel slots on
 * its own run state, caches, SIMD pool (engine_threads) and device thread
 * cpu<k>, after engines_plan() and engine 0's core. Fails the server's
 * start when one cannot be made (TN_ERR_OOM): N engines were asked for.
 */
static TernaryError start_engines(ApiContext *ctx) {
    int n = ctx->n_engines;
    if (!ctx->engine0_tp) return TN_OK;
    if (!ctx->engine.core) {   /* start_parallel could not make engine 0's core */
        DLOG_ERROR("[API] --engines {}: engine 0 could not be set up ({})", n,
                   ctx->parallel_note ? ctx->parallel_note : "out of memory?");
        return TN_ERR_OOM;
    }
    ctx->xeng = (ApiEngine *)calloc((size_t)(n - 1), sizeof(ApiEngine));
    if (!ctx->xeng) return TN_ERR_OOM;
    int want = ctx->parallel_slots, rows = ctx->server_config.parallel_batch;
    if (rows < want) rows = want;
    for (int k = 1; k < n; k++) {
        ApiEngine *x = &ctx->xeng[k - 1];
        EngineShared *sh = &x->sh;
        snprintf(x->name, sizeof(x->name), "engine%d", k);
        snprintf(x->dev, sizeof(x->dev), "cpu%d", k);
        int ok = run_state_alloc_model(&x->slot0, ctx->cfg, ctx->moe_cfg, ctx->run_state->max_seq_len) == TN_OK;
        x->slot0_ok = ok;
        ok = ok && prefix_cache_init(&x->cache, ctx->run_state->max_seq_len) == 0;
        prompt_store_init(&x->store, (size_t)(ctx->server_config.prompt_cache_mb > 0
                                              ? ctx->server_config.prompt_cache_mb : 0) * 1024u * 1024u,
                          ctx->server_config.prompt_cache_min_tokens);
        x->slot0.active_lora = ctx->run_state->active_lora;
        if (ok) x->tp = engine_pool(ctx, k);
        BatchCoreOptions o;
        memset(&o, 0, sizeof(o));
        o.n_slots = want; o.max_batch_rows = rows; o.groups = 1;
        o.kv_budget_tokens = ctx->parallel_kv_budget;   /* engine 0's share */
        o.max_seqs = ctx->server_config.max_seqs;
        o.prefill_budget = ctx->server_config.prefill_budget;
        o.admission = core_admission(ctx, ctx->moe_cfg, 0);
        o.admit_second = ctx->server_config.prompt_cache_admit_second;
        if (x->tp)
            sh->core = batch_core_create(ctx->cfg, ctx->weights, &x->slot0, &x->cache, &x->store,
                                         ctx->moe_cfg, ctx->tok, x->tp, &o);
        if (sh->core) sh->device[0] = device_worker_start_on(x->dev, engine_device_cpu(ctx, k));
        if (!sh->device[0]) {
            DLOG_ERROR("[API] --engines {}: engine {} could not be set up (out of memory?)", n, k);
            ctx->n_engines = k + 1;   /* free_engines frees 1..k */
            return TN_ERR_OOM;
        }
        sh->cfg = ctx->cfg; sh->w = ctx->weights; sh->mc = ctx->moe_cfg; sh->tok = ctx->tok;
        sh->tp = x->tp; sh->slot0 = &x->slot0; sh->slot0_cache = &x->cache; sh->pstore = &x->store;
        sh->max_waiting = ctx->engine.max_waiting;
        sh->max_queued_tokens = ctx->engine.max_queued_tokens;
        sh->queue_timeout_s = ctx->engine.queue_timeout_s;
        sh->step_timeout_s = ctx->engine.step_timeout_s;
        sh->run_exclusive = ctx->engine.run_exclusive;
        sh->run_exclusive_ud = ctx->engine.run_exclusive_ud;
        sh->on_hang = ctx->engine.on_hang;
        sh->capacity = ctx->engine.capacity;
        sh->reg_name = x->name;
    }
    engines_metrics_create(ctx);
    printf("[API] Engines: %d, each %d request%s at once on %d threads, KV for %lld tokens\n", n,
           want, want == 1 ? "" : "s", ctx->engine_threads, ctx->parallel_kv_budget);
    return TN_OK;
}

/* Frees one extra engine (its device thread is stopped here). */
static void free_engine(ApiContext *ctx, ApiEngine *x) {
    device_worker_stop_join(x->sh.device[0]);
    x->sh.device[0] = NULL;
    batch_core_destroy(x->sh.core);
    x->sh.core = NULL;
    engine_shared_fini(&x->sh);
    threadpool_destroy(x->tp);
    if (x->slot0_ok) run_state_free_model(&x->slot0, ctx->cfg, ctx->moe_cfg);
    prefix_cache_free(&x->cache);
    prompt_store_free(&x->store);
}

/* Frees what start_engines made. After the app has stopped. */
static void free_engines(ApiContext *ctx) {
    if (!ctx->xeng) return;
    for (int k = 1; k < ctx->n_engines; k++) free_engine(ctx, &ctx->xeng[k - 1]);
    engines_metrics_destroy(ctx);
    free(ctx->xeng);
    ctx->xeng = NULL;
}

void api_server_stop(ApiContext *ctx) {
    if (!ctx || !ctx->app_thread_started) return;
    atomic_store(&ctx->running, 0);
    /* Drain: the listener stops accepting and waits for the request procs
     * (drain_requests, ctx->req_gate); the engine rejects queued requests
     * (503), cancels running ones and returns once each has been handed
     * back; then the app's loop stops. Called from a plain thread. */
    app_shutdown(ctx->app, SHUTDOWN_DRAIN_NS);
    if (ctx->pressure) { xtc_slab_pressure_destroy(ctx->pressure); ctx->pressure = NULL; }
    pthread_join(ctx->app_thread, NULL);
    ctx->app_thread_started = 0;
    server_teardown(ctx);
}

void api_engine_set_loop(ApiContext *ctx, xtc_loop_t *loop) { set_devices_loop(ctx, loop); }

void api_engine_teardown(ApiContext *ctx) {
    stop_devices(ctx);
    batch_core_destroy(ctx->engine.core);
    ctx->engine.core = NULL;
    threadpool_destroy(ctx->engine0_tp);   /* after the core that ran on it */
    ctx->engine0_tp = NULL;
    threadpool_destroy(ctx->draft_tp);
    ctx->draft_tp = NULL;
    free(ctx->engine_cpus);
    ctx->engine_cpus = NULL;
    engine_shared_fini(&ctx->engine);
    /* What api_engine_setup made beside the engine: the prefix record, the
     * snapshot store, the disk KV store and the KV events hub. */
    prefix_cache_free(&ctx->prefix_cache);
    if (ctx->prompt_store_ready) {
        prompt_store_free(&ctx->prompt_store);
        ctx->prompt_store_ready = 0;
    }
    kvstore_fini(&ctx->kv_store);
    kv_events_teardown(ctx);   /* the engines that published to it are gone */
}

/* After the app's loop stopped: frees the app and everything server_setup
 * made. */
static void server_teardown(ApiContext *ctx) {
    (void)debug_tail_spill("shutdown");   /* the scheduler trace up to the drain */
    otlp_exporter_stop();   /* every request has queued its span: send them, within 2 s */
    /* The loop is stopped: a device job finishing from here reports on its
     * own thread (and nobody takes it), not through a fiber on a loop
     * about to be freed. */
    set_devices_loop(ctx, NULL);
    /* Every model load, unload and sweep on the blocking pool has
     * finished, and none starts (2026-11-22: a sweep still freeing models
     * while the teardown ran left six served models' KV pools unfreed at
     * exit). */
    if (ctx->models_gate) {
        (void)xtc_gate_shutdown(ctx->models_gate);
        (void)xtc_gate_drain(ctx->models_gate, -1);
    }
    served_models_detach(ctx);
    /* Waits for a proc still parked in xtc_blocking_run (a save, an update
     * check) before it frees the loop (libxtc 2.2.0, report 17). */
    if (ctx->app) xtc_app_destroy(ctx->app);   /* and its registry */
    ctx->app = NULL;
    /* --isolate-engine: the link proc and its senders went with the loop (a
     * sender freed there ran no exit hook, so its frame is still held). */
    engine_link_fini(&ctx->elink);
    engines_reg_clear(ctx);
    /* No proc is left to enter or leave it. */
    xtc_gate_destroy(ctx->req_gate);
    ctx->req_gate = NULL;
    tls_ctx_free(ctx);   /* no connection is left either */
    /* No fiber is left, so the device thread finishes its job (if any) and
     * stops before main frees the model: the 2026-10-22 shutdown
     * use-after-free cannot happen. */
    api_engine_teardown(ctx);
    xtc_net_close(ctx->server_fd);
    ctx->server_fd = -1;
    (void)xtc_res_attach_net(NULL);   /* net_res lives in ctx; stop charging to it */
    /* main's strdup'd settings (LSan found these after a full server run,
     * 2026-11-10). */
    server_config_free(&ctx->server_config);
    metrics_fini(&ctx->metrics);
    lora_registry_fini(&ctx->loras);   /* no job holds an adapter any more */
    /* The app is gone (its supervisor killed the served engines): every
     * model's device thread and weights go now. */
    served_models_fini(ctx);
    free(ctx->models_dir);
    ctx->models_dir = NULL;
}
