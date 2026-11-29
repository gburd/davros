/*
 * api/otlp.c: per-request spans to an OpenTelemetry collector. See
 * api/otlp.h.
 */
#include "api/otlp.h"

#include "api/conn_io.h"
#include "api/json_write.h"
#include "core/log.h"
#include "core/os_random.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_net.h>
#include <xtc_proc.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define OTLP_QUEUE_CAP   1024   /* spans waiting for the exporter; more are dropped */
#define OTLP_BATCH_MAX   64     /* spans per POST */
#define OTLP_FLUSH_NS    (1000LL * 1000 * 1000)   /* a batch at least this often */
/* One attempt per batch: connect, send and read the status line within
 * this. A collector slower than that loses the batch, not requests. */
#define OTLP_POST_NS     (2LL * 1000 * 1000 * 1000)
#define OTLP_WAKE        'w'   /* a batch is full */

static struct {
    int             on;
    char            host[256], path[256];
    int             port;
    pthread_mutex_t mu;
    OtlpSpan        q[OTLP_QUEUE_CAP];   /* ring */
    int             head, n;
    xtc_atomic_pid_t exporter;           /* woken with a byte when a batch is full */
    atomic_llong    exported, dropped, failed;
} g = { .mu = PTHREAD_MUTEX_INITIALIZER };

/* ── Pure parts (tests call these) ───────────────────────────────────── */

int otlp_endpoint_parse(const char *url, char *host, int host_cap, int *port, char *path, int path_cap,
                        const char **why) {
    *why = NULL;
    if (!url || strncmp(url, "http://", 7) != 0) {
        *why = url && strncmp(url, "https://", 8) == 0
                   ? "https is not supported: point --otlp-endpoint at a collector's plain HTTP port"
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
    if (strncmp(v, "00", 2) == 0 && v[55] != '\0' && v[55] != ' ' && v[55] != '\r' && v[55] != '\n') return 0;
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

static void span_json(JsonBuf *jb, const OtlpSpan *s) {
    jb_raw(jb, "{"); jb_key(jb, "traceId"); jb_hex(jb, s->trace_id, 16);
    jb_raw(jb, ","); jb_key(jb, "spanId"); jb_hex(jb, s->span_id, 8);
    if (!is_zero(s->parent_id, 8)) { jb_raw(jb, ","); jb_key(jb, "parentSpanId"); jb_hex(jb, s->parent_id, 8); }
    jb_raw(jb, ","); jb_key(jb, "name"); jb_str(jb, s->name);
    jb_raw(jb, ","); jb_key(jb, "kind"); jb_int(jb, 2);   /* SPAN_KIND_SERVER */
    jb_raw(jb, ","); jb_key(jb, "startTimeUnixNano"); jb_u64s(jb, s->start_unix_ns);
    jb_raw(jb, ","); jb_key(jb, "endTimeUnixNano"); jb_u64s(jb, s->end_unix_ns);
    jb_raw(jb, ","); jb_key(jb, "attributes"); jb_raw(jb, "[");
    int first = 1;
    attr_int(jb, &first, "http.response.status_code", s->status);
    if (s->request_id[0]) attr_str(jb, &first, "gen_ai.response.id", s->request_id);
    if (s->prompt_tokens > 0) attr_int(jb, &first, "gen_ai.usage.input_tokens", s->prompt_tokens);
    if (s->completion_tokens > 0) attr_int(jb, &first, "gen_ai.usage.output_tokens", s->completion_tokens);
    if (s->ttft_s >= 0) attr_dbl(jb, &first, "davros.time_to_first_token_s", s->ttft_s);
    if (s->queue_s >= 0) attr_dbl(jb, &first, "davros.queue_time_s", s->queue_s);
    jb_raw(jb, "]");
    /* STATUS_CODE_ERROR (2) for a server error; OK otherwise is left
     * unset, as the spec advises for SERVER spans with 4xx. */
    if (s->status >= 500) { jb_raw(jb, ","); jb_key(jb, "status"); jb_raw(jb, "{\"code\":2}"); }
    jb_raw(jb, "}");
}

char *otlp_json(const OtlpSpan *spans, int n, const char *service) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"resourceSpans\":[{\"resource\":{\"attributes\":[");
    int first = 1;
    attr_str(&jb, &first, "service.name", service);
    jb_raw(&jb, "]},\"scopeSpans\":[{\"scope\":{\"name\":\"davros\"},\"spans\":[");
    for (int i = 0; i < n; i++) {
        if (i) jb_raw(&jb, ",");
        span_json(&jb, &spans[i]);
    }
    jb_raw(&jb, "]}]}]}");
    return jb_finish(&jb);
}

/* ── Queue ───────────────────────────────────────────────────────────── */

int otlp_start(const char *url, const char **why) {
    if (otlp_endpoint_parse(url, g.host, sizeof(g.host), &g.port, g.path, sizeof(g.path), why) != 0) return -1;
    xtc_atomic_pid_store(&g.exporter, XTC_PID_NONE);
    g.on = 1;
    return 0;
}

int otlp_enabled(void) { return g.on; }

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
    xtc_pid_t ex = xtc_atomic_pid_load(&g.exporter);
    uint8_t b = OTLP_WAKE;
    if (wake && !xtc_pid_is_none(ex)) (void)xtc_send(ex, &b, 1);   /* full mailbox: the timer flushes */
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

/* ── Export ──────────────────────────────────────────────────────────── */

/* One POST of body; 0 when the collector answered 2xx within the bound. */
static int post(const char *body) {
    int64_t dl = xtc_clock_mono() + OTLP_POST_NS;
    xtc_tcp_opts_t to = XTC_TCP_OPTS_INIT;
    int fd = -1;
    if (xtc_net_dial_deadline(XTC_NET_INET, g.host, g.port, &to, dl, &fd) != XTC_OK) return -1;
    size_t n = strlen(body);
    char hdr[640];
    int hn = snprintf(hdr, sizeof(hdr),
                      "POST %s HTTP/1.1\r\nHost: %s:%d\r\nContent-Type: application/json\r\n"
                      "Content-Length: %zu\r\nConnection: close\r\n\r\n", g.path, g.host, g.port, n);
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

/* Sends what is queued, a batch at a time. */
static void flush(void) {
    static OtlpSpan batch[OTLP_BATCH_MAX];   /* one exporter proc */
    int k;
    while ((k = take(batch, OTLP_BATCH_MAX)) > 0) {
        char *body = otlp_json(batch, k, "davros");
        int rc = body ? post(body) : -1;
        free(body);
        if (rc == 0) {
            atomic_fetch_add(&g.exported, k);
            continue;
        }
        long long f = atomic_fetch_add(&g.failed, 1) + 1;
        atomic_fetch_add(&g.dropped, k);
        if (f <= 3 || (f & (f - 1)) == 0)   /* the first three, then powers of two */
            DLOG_WARN("[otlp] the collector at {}:{} did not take a batch of {} span{} ({} failed so far)",
                      g.host, g.port, k, k == 1 ? "" : "s", f);
    }
}

void otlp_exporter_main(void *arg) {
    (void)arg;
    xtc_atomic_pid_store(&g.exporter, xtc_self());
    for (;;) {
        /* A batch a flush interval, or sooner when one fills (a wake
         * byte), or at the app's drain message, after the last flush. */
        int64_t end = xtc_clock_mono() + OTLP_FLUSH_NS;
        int stop = 0;
        for (;;) {
            int64_t left = end - xtc_clock_mono();
            void *m = NULL;
            size_t n = 0;
            if (left <= 0 || xtc_recv(&m, &n, left) != XTC_OK) break;
            stop = xtc_app_is_shutdown_msg(m, n);
            int woken = n == 1 && *(const uint8_t *)m == OTLP_WAKE;
            xtc_free(m);
            if (stop || woken) break;
        }
        flush();
        if (stop) return;
    }
}

void otlp_stats(long long *exported, long long *dropped, long long *failed_batches) {
    *exported = atomic_load(&g.exported);
    *dropped = atomic_load(&g.dropped);
    *failed_batches = atomic_load(&g.failed);
}
