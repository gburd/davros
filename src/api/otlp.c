/*
 * api/otlp.c: per-request spans to an OpenTelemetry collector. See
 * api/otlp.h.
 */
#include "api/otlp.h"

#include "api/conn_io.h"
#include "api/json_write.h"
#include "core/log.h"
#include "core/os_random.h"
#include "runtime/tail_kinds.h"

#include "runtime/xtc_rt.h"

#include <xtc.h>
#include <xtc_net.h>
#include <xtc_sync.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OTLP_QUEUE_CAP   1024   /* spans waiting for the exporter; more are dropped */
#define OTLP_BATCH_MAX   64     /* spans per POST */
#define OTLP_FLUSH_NS    (1000LL * 1000 * 1000)   /* a batch at least this often */
/* One attempt per batch: resolve, connect, send and read the status line
 * within this (the lookup is bounded only by the resolver; it blocks the
 * exporter's thread, nothing else). A collector slower than that loses
 * the batch, not requests. */
#define OTLP_POST_NS     (2LL * 1000 * 1000 * 1000)
/* The whole last flush at shutdown: what is still queued after it (a
 * collector that drops connects) is dropped and counted. The stop waits
 * this long, plus the grace, for the exporter; one still inside a host
 * name's lookup (which no deadline bounds) is left to the process exit. */
#define OTLP_STOP_NS     (2LL * 1000 * 1000 * 1000)
#define OTLP_STOP_GRACE_NS (500LL * 1000 * 1000)

static struct {
    int             on;
    char            host[256], path[256];
    int             port;
    pthread_mutex_t mu;
    OtlpSpan        q[OTLP_QUEUE_CAP];   /* ring */
    int             head, n;
    xtc_notify_t   *wake;                /* a batch is full, or the exporter is to stop */
    xtc_notify_t   *done;                /* the exporter's last flush is over */
    pthread_t       thread;
    int             started;
    atomic_int      stopping;
    atomic_llong    stop_until;          /* the last flush's deadline (xtc_clock_mono) */
    int64_t         test_delay_ns;       /* DAVROS_TEST_OTLP_RESOLVE_DELAY */
    atomic_llong    exported, dropped, failed;
    int             traces;              /* otlp_request_traces: spans carry the recorded path */
} g = { .mu = PTHREAD_MUTEX_INITIALIZER };

/* ── Pure parts (tests call these) ───────────────────────────────────── */

int otlp_endpoint_parse(const char *url, char *host, int host_cap, int *port, char *path,
                        int path_cap, const char **why) {
    *why = NULL;
    if (!url || strncmp(url, "http://", 7) != 0) {
        *why = url && strncmp(url, "https://", 8) == 0
                   ? "https is not supported: point --otlp-endpoint at a collector's plain"
                     " HTTP port"
                   : "--otlp-endpoint must look like http://host:4318";
        return -1;
    }
    const char *h = url + 7, *slash = strchr(h, '/'), *end = slash ? slash : h + strlen(h);
    const char *colon = memchr(h, ':', (size_t)(end - h));
    size_t hn = (size_t)((colon ? colon : end) - h);
    if (hn == 0 || (int)hn >= host_cap) { *why = "--otlp-endpoint has no host"; return -1; }
    memcpy(host, h, hn);
    host[hn] = '\0';
    *port = 4318;   /* OTLP/HTTP's registered port */
    if (colon) {
        char *e = NULL;
        long p = strtol(colon + 1, &e, 10);
        if (e != end || p < 1 || p > 65535) { *why = "--otlp-endpoint has a bad port"; return -1; }
        *port = (int)p;
    }
    /* The collector's traces path: the base path, then /v1/traces (the
     * OTLP/HTTP convention for an endpoint without a signal path). */
    const char *base = slash ? slash : "";
    size_t bn = strlen(base);
    while (bn > 0 && base[bn - 1] == '/') bn--;
    int k = bn >= 10 && strncmp(base + bn - 10, "/v1/traces", 10) == 0
                ? snprintf(path, (size_t)path_cap, "%.*s", (int)bn, base)
                : snprintf(path, (size_t)path_cap, "%.*s/v1/traces", (int)bn, base);
    if (k < 0 || k >= path_cap) { *why = "--otlp-endpoint's path is too long"; return -1; }
    return 0;
}

static int hex_val(char c) {
    if (c >= '0' && c <= '9') return c - '0';
    if (c >= 'a' && c <= 'f') return c - 'a' + 10;
    return -1;   /* W3C requires lowercase */
}

static int hex_bytes(const char *s, uint8_t *out, int n) {
    int any = 0;
    for (int i = 0; i < n; i++) {
        int a = hex_val(s[2 * i]), b = hex_val(s[2 * i + 1]);
        if (a < 0 || b < 0) return -1;
        out[i] = (uint8_t)(a * 16 + b);
        any |= out[i];
    }
    return any ? 0 : -1;   /* all zeros is invalid */
}

int otlp_traceparent_parse(const char *v, uint8_t trace_id[16], uint8_t parent_id[8]) {
    if (!v) return 0;
    while (*v == ' ') v++;
    /* version "00": 2 + 1 + 32 + 1 + 16 + 1 + 2 = 55 characters */
    if (strlen(v) < 55 || v[2] != '-' || v[35] != '-' || v[52] != '-') return 0;
    if (hex_val(v[0]) < 0 || hex_val(v[1]) < 0 || (v[0] == 'f' && v[1] == 'f')) return 0;
    if (strncmp(v, "00", 2) == 0 && v[55] != '\0' && v[55] != ' ' && v[55] != '\r' &&
        v[55] != '\n')
        return 0;
    uint8_t t[16], p[8];
    if (hex_bytes(v + 3, t, 16) != 0 || hex_bytes(v + 36, p, 8) != 0) return 0;
    if (hex_val(v[53]) < 0 || hex_val(v[54]) < 0) return 0;   /* trace-flags */
    memcpy(trace_id, t, 16);
    memcpy(parent_id, p, 8);
    return 1;
}

static int is_zero(const uint8_t *b, int n) {
    for (int i = 0; i < n; i++)
        if (b[i]) return 0;
    return 1;
}

int otlp_span_ids(OtlpSpan *s) {
    if (is_zero(s->trace_id, 16)) {
        do {
            if (tn_os_random(s->trace_id, 16) != 0) return -1;
        } while (is_zero(s->trace_id, 16));
    }
    do {
        if (tn_os_random(s->span_id, 8) != 0) return -1;
    } while (is_zero(s->span_id, 8));
    return 0;
}

static void jb_hex(JsonBuf *jb, const uint8_t *b, int n) {
    char s[33];
    for (int i = 0; i < n; i++) snprintf(s + 2 * i, 3, "%02x", b[i]);
    jb_str(jb, s);
}

/* OTLP/JSON encodes 64-bit integers as strings. */
static void jb_u64s(JsonBuf *jb, int64_t v) {
    char s[24];
    snprintf(s, sizeof(s), "%lld", (long long)v);
    jb_str(jb, s);
}

static void attr_str(JsonBuf *jb, int *first, const char *k, const char *v) {
    jb_raw(jb, *first ? "{" : ",{");
    *first = 0;
    jb_key(jb, "key"); jb_str(jb, k);
    jb_raw(jb, ","); jb_key(jb, "value"); jb_raw(jb, "{"); jb_key(jb, "stringValue"); jb_str(jb, v);
    jb_raw(jb, "}}");
}

static void attr_int(JsonBuf *jb, int *first, const char *k, long long v) {
    jb_raw(jb, *first ? "{" : ",{");
    *first = 0;
    jb_key(jb, "key"); jb_str(jb, k);
    jb_raw(jb, ","); jb_key(jb, "value"); jb_raw(jb, "{"); jb_key(jb, "intValue"); jb_u64s(jb, v);
    jb_raw(jb, "}}");
}

static void attr_dbl(JsonBuf *jb, int *first, const char *k, double v) {
    jb_raw(jb, *first ? "{" : ",{");
    *first = 0;
    jb_key(jb, "key"); jb_str(jb, k);
    jb_raw(jb, ","); jb_key(jb, "value"); jb_raw(jb, "{"); jb_key(jb, "doubleValue"); jb_num(jb, v);
    jb_raw(jb, "}}");
}

/* An OTLP span event at the monotonic time t_ns (placed on the span's
 * wall clock), with at most one integer attribute (key NULL: none). */
static void span_event(JsonBuf *jb, int *first, const OtlpSpan *s, int64_t t_ns, const char *name,
                       const char *key, long long v) {
    jb_raw(jb, *first ? "{" : ",{");
    *first = 0;
    jb_key(jb, "timeUnixNano"); jb_u64s(jb, s->start_unix_ns + (t_ns - s->start_mono_ns));
    jb_raw(jb, ","); jb_key(jb, "name"); jb_str(jb, name);
    if (key) {
        int f = 1;
        jb_raw(jb, ","); jb_key(jb, "attributes"); jb_raw(jb, "[");
        attr_int(jb, &f, key, v);
        jb_raw(jb, "]");
    }
    jb_raw(jb, "}");
}

/* The recorded path's counts, as attributes (inside the attributes array). */
static void trace_attrs(JsonBuf *jb, int *first, const ReqTrace *t) {
    if (!t->found) {
        attr_int(jb, first, "davros.trace.lost", 1);
        return;
    }
    long long pieces = 0;
    for (int i = 0; i < t->n_events; i++) pieces += t->events[i].kind == DV_TAIL_PIECES;
    attr_int(jb, first, "davros.trace.token_messages", pieces);
    attr_int(jb, first, "davros.trace.steps", t->n_steps);
    attr_int(jb, first, "davros.trace.step_rows", t->step_rows);
}

/* The recorded path's events: every one of the request proc's but the
 * request's start and the token messages, of which only the first is an
 * event (first_token); the counts above cover the rest. */
static void trace_events(JsonBuf *jb, const OtlpSpan *s, const ReqTrace *t) {
    jb_raw(jb, ","); jb_key(jb, "events"); jb_raw(jb, "[");
    int first = 1, seen_piece = 0;
    for (int i = 0; i < t->n_events; i++) {
        const ReqTraceEvent *e = &t->events[i];
        long long d = (long long)e->detail;
        switch (e->kind) {
        case DV_TAIL_ADMIT:
            span_event(jb, &first, s, e->t_ns, "admit", "davros.choice", d);
            break;
        case DV_TAIL_QUEUED:
            span_event(jb, &first, s, e->t_ns, "queued", "davros.queue_position", d);
            break;
        case DV_TAIL_STARTED:
            span_event(jb, &first, s, e->t_ns, "started", NULL, 0);
            break;
        case DV_TAIL_DONE:
            span_event(jb, &first, s, e->t_ns, "done", "davros.choice", d);
            break;
        case DV_TAIL_REJECTED:
            span_event(jb, &first, s, e->t_ns, "rejected", "http.response.status_code", d);
            break;
        case DV_TAIL_END:
            span_event(jb, &first, s, e->t_ns, "end", "http.response.status_code", d);
            break;
        case DV_TAIL_PIECES:
            if (!seen_piece++) span_event(jb, &first, s, e->t_ns, "first_token", NULL, 0);
            break;
        default: break;
        }
    }
    jb_raw(jb, "]");
}

static void span_json(JsonBuf *jb, const OtlpSpan *s, const ReqTrace *t) {
    jb_raw(jb, "{"); jb_key(jb, "traceId"); jb_hex(jb, s->trace_id, 16);
    jb_raw(jb, ","); jb_key(jb, "spanId"); jb_hex(jb, s->span_id, 8);
    if (!is_zero(s->parent_id, 8)) {
        jb_raw(jb, ","); jb_key(jb, "parentSpanId"); jb_hex(jb, s->parent_id, 8);
    }
    jb_raw(jb, ","); jb_key(jb, "name"); jb_str(jb, s->name);
    jb_raw(jb, ","); jb_key(jb, "kind"); jb_int(jb, 2);   /* SPAN_KIND_SERVER */
    jb_raw(jb, ","); jb_key(jb, "startTimeUnixNano"); jb_u64s(jb, s->start_unix_ns);
    jb_raw(jb, ","); jb_key(jb, "endTimeUnixNano"); jb_u64s(jb, s->end_unix_ns);
    jb_raw(jb, ","); jb_key(jb, "attributes"); jb_raw(jb, "[");
    int first = 1;
    attr_int(jb, &first, "http.response.status_code", s->status);
    if (s->request_id[0]) attr_str(jb, &first, "gen_ai.response.id", s->request_id);
    if (s->prompt_tokens > 0) attr_int(jb, &first, "gen_ai.usage.input_tokens", s->prompt_tokens);
    if (s->completion_tokens > 0)
        attr_int(jb, &first, "gen_ai.usage.output_tokens", s->completion_tokens);
    if (s->ttft_s >= 0) attr_dbl(jb, &first, "davros.time_to_first_token_s", s->ttft_s);
    if (s->queue_s >= 0) attr_dbl(jb, &first, "davros.queue_time_s", s->queue_s);
    if (t) trace_attrs(jb, &first, t);
    jb_raw(jb, "]");
    if (t && t->found) trace_events(jb, s, t);
    /* STATUS_CODE_ERROR (2) for a server error; OK otherwise is left
     * unset, as the spec advises for SERVER spans with 4xx. */
    if (s->status >= 500) { jb_raw(jb, ","); jb_key(jb, "status"); jb_raw(jb, "{\"code\":2}"); }
    jb_raw(jb, "}");
}

char *otlp_json(const OtlpSpan *spans, const ReqTrace *traces, int n, const char *service) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"resourceSpans\":[{\"resource\":{\"attributes\":[");
    int first = 1;
    attr_str(&jb, &first, "service.name", service);
    jb_raw(&jb, "]},\"scopeSpans\":[{\"scope\":{\"name\":\"davros\"},\"spans\":[");
    for (int i = 0; i < n; i++) {
        if (i) jb_raw(&jb, ",");
        span_json(&jb, &spans[i], traces && spans[i].request_id[0] ? &traces[i] : NULL);
    }
    jb_raw(&jb, "]}]}]}");
    return jb_finish(&jb);
}

/* ── Queue ───────────────────────────────────────────────────────────── */

int otlp_start(const char *url, const char **why) {
    if (otlp_endpoint_parse(url, g.host, sizeof(g.host), &g.port, g.path, sizeof(g.path), why) != 0)
        return -1;
    if (xtc_notify_create(NULL, &g.wake) != XTC_OK || xtc_notify_create(NULL, &g.done) != XTC_OK) {
        *why = "--otlp-endpoint: out of memory";
        return -1;
    }
    /* Test only: each batch's connect first sleeps this many ms, as a slow
     * resolver would (tests/e2e_otlp.sh). */
    const char *delay = getenv("DAVROS_TEST_OTLP_RESOLVE_DELAY");
    g.test_delay_ns = delay ? atoll(delay) * 1000000LL : 0;
    g.on = 1;
    return 0;
}

int otlp_enabled(void) { return g.on; }

void otlp_request_traces(int on) { g.traces = on; }

void otlp_submit(const OtlpSpan *s) {
    if (!g.on) return;
    pthread_mutex_lock(&g.mu);
    int full = g.n == OTLP_QUEUE_CAP, wake = 0;
    if (!full) {
        g.q[(g.head + g.n) % OTLP_QUEUE_CAP] = *s;
        wake = ++g.n == OTLP_BATCH_MAX;
    }
    pthread_mutex_unlock(&g.mu);
    if (full) atomic_fetch_add(&g.dropped, 1);
    if (wake) (void)xtc_notify_signal(g.wake);   /* never blocks */
}

/* Takes up to max spans off the queue into out. */
static int take(OtlpSpan *out, int max) {
    pthread_mutex_lock(&g.mu);
    int k = g.n < max ? g.n : max;
    for (int i = 0; i < k; i++) out[i] = g.q[(g.head + i) % OTLP_QUEUE_CAP];
    g.head = (g.head + k) % OTLP_QUEUE_CAP;
    g.n -= k;
    pthread_mutex_unlock(&g.mu);
    return k;
}

/* ── Export (its own thread) ─────────────────────────────────────────── */

/* One POST of body, by the deadline dl; 0 when the collector answered
 * 2xx. On the exporter's thread: the host name's lookup (getaddrinfo in
 * xtc_net_dial_deadline) and every wait block only this thread. */
static int post(const char *body, int64_t dl) {
    if (g.test_delay_ns > 0) (void)xtc_thrd_sleep_ns(g.test_delay_ns);
    xtc_tcp_opts_t to = XTC_TCP_OPTS_INIT;
    int fd = -1;
    if (xtc_net_dial_deadline(XTC_NET_INET, g.host, g.port, &to, dl, &fd) != XTC_OK) return -1;
    size_t n = strlen(body);
    char hdr[640];
    int hn = snprintf(hdr, sizeof(hdr),
                      "POST %s HTTP/1.1\r\nHost: %s:%d\r\nContent-Type: application/json\r\n"
                      "Content-Length: %zu\r\nConnection: close\r\n\r\n",
                      g.path, g.host, g.port, n);
    int ok = hn > 0 && hn < (int)sizeof(hdr) && conn_write_all(fd, hdr, (size_t)hn, dl) == 0 &&
             conn_write_all(fd, body, n, dl) == 0;
    char st[16] = "";
    long got = 0;
    while (ok && got < 12) {
        long r = conn_read_some(fd, st + got, (size_t)(12 - got), dl);
        if (r <= 0) break;
        got += r;
    }
    xtc_net_close(fd);
    /* "HTTP/1.1 2xx" */
    return ok && got >= 12 && strncmp(st, "HTTP/1.", 7) == 0 && st[9] == '2' ? 0 : -1;
}

static void batch_failed(int k) {
    long long f = atomic_fetch_add(&g.failed, 1) + 1;
    atomic_fetch_add(&g.dropped, k);
    if (f <= 3 || (f & (f - 1)) == 0)   /* the first three, then powers of two */
        DLOG_WARN("[otlp] the collector at {}:{} did not take a batch of {} span{}"
                  " ({} failed so far)", g.host, g.port, k, k == 1 ? "" : "s", f);
}

/* Sends what is queued, a batch at a time, each within OTLP_POST_NS; once
 * the stop has begun, all of it by the stop's deadline, and what is left
 * then is dropped and counted. */
static void flush(void) {
    static OtlpSpan batch[OTLP_BATCH_MAX];   /* one exporter thread */
    static ReqTrace traces[OTLP_BATCH_MAX];
    int k;
    while ((k = take(batch, OTLP_BATCH_MAX)) > 0) {
        int64_t until = atomic_load(&g.stop_until);   /* 0 until the stop */
        int64_t now = xtc_clock_mono(), dl = now + OTLP_POST_NS;
        if (until && dl > until) dl = until;
        if (until && now >= until) {
            batch_failed(k);
            continue;
        }
        /* The batch's recorded paths, in one pass over the tail ring; a
         * failed pass leaves what it found (the rest is lost). */
        if (g.traces) {
            memset(traces, 0, sizeof(traces));
            for (int i = 0; i < k; i++)
                traces[i].key = batch[i].request_id[0] ? req_trace_key(batch[i].request_id) : 0;
            (void)req_trace_collect(traces, k);
        }
        char *body = otlp_json(batch, g.traces ? traces : NULL, k, "davros");
        if (g.traces) req_trace_free(traces, k);
        int rc = body ? post(body, dl) : -1;
        free(body);
        if (rc == 0) atomic_fetch_add(&g.exported, k);
        else batch_failed(k);
    }
}

/* The exporter thread: a batch a flush interval, or sooner when one
 * fills; at the stop, what is queued then, by the stop's deadline. */
static void *exporter_main(void *arg) {
    (void)arg;
    while (!atomic_load(&g.stopping)) {
        int64_t end = xtc_clock_mono() + OTLP_FLUSH_NS;
        for (;;) {
            int64_t left = end - xtc_clock_mono();
            if (left <= 0 || atomic_load(&g.stopping)) break;
            if (xtc_notify_wait(g.wake, left) == XTC_OK) break;   /* a full batch, or the stop */
        }
        if (atomic_load(&g.stopping)) break;
        flush();
    }
    flush();
    (void)xtc_notify_signal(g.done);
    return NULL;
}

int otlp_exporter_start(void) {
    if (!g.on || g.started) return 0;
    if (davros_rt_thread_create(&g.thread, exporter_main, NULL) != 0) return -1;
    g.started = 1;
    return 0;
}

void otlp_exporter_stop(void) {
    if (!g.started) return;
    g.started = 0;
    atomic_store(&g.stop_until, xtc_clock_mono() + OTLP_STOP_NS);
    atomic_store(&g.stopping, 1);
    (void)xtc_notify_signal(g.wake);
    if (xtc_notify_wait(g.done, OTLP_STOP_NS + OTLP_STOP_GRACE_NS) == XTC_OK) {
        pthread_join(g.thread, NULL);
        return;
    }
    /* Still in a lookup or a write past its deadline: the spans it has not
     * taken are lost, and the thread ends with the process. */
    pthread_detach(g.thread);
    OtlpSpan rest[OTLP_BATCH_MAX];
    int k;
    while ((k = take(rest, OTLP_BATCH_MAX)) > 0) atomic_fetch_add(&g.dropped, k);
    DLOG_WARN("[otlp] the collector at {}:{} did not answer within {:.1} s of the shutdown; "
              "the spans still queued are dropped", g.host, g.port,
              (double)(OTLP_STOP_NS + OTLP_STOP_GRACE_NS) / 1e9);
}

void otlp_stats(long long *exported, long long *dropped, long long *failed_batches) {
    *exported = atomic_load(&g.exported);
    *dropped = atomic_load(&g.dropped);
    *failed_batches = atomic_load(&g.failed);
}
