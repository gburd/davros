#ifndef DAVROS_API_OTLP_H
#define DAVROS_API_OTLP_H

/*
 * api/otlp: per-request traces to an OpenTelemetry collector (ROADMAP 2.15,
 * 3.26; 2026-11-29). Off unless --otlp-endpoint is given.
 *
 * Every generation request (/v1/chat/completions, /v1/completions,
 * /v1/responses, /v1/messages) becomes one span: "POST <path>", kind
 * SERVER, its start and end on the wall clock, the HTTP status, and the
 * serving figures as attributes (time to first token, queue time, prompt
 * and completion tokens, the request id). A request that carries a W3C
 * traceparent header joins that trace as a child of the caller's span;
 * otherwise it starts a trace of its own. Ids come from the OS random
 * source.
 *
 * Spans are exported as OTLP/HTTP JSON (POST <endpoint>/v1/traces) in
 * batches, by one exporter thread: the request proc only appends to a
 * bounded queue, and when the queue is full the span is dropped and
 * counted (davros_otlp_spans_dropped_total). The exporter resolves the
 * collector's name for each batch (so it follows a collector that moves),
 * connects and posts on its own thread, so a slow resolver or a collector
 * that is down or slow costs requests and the server's loop nothing; its
 * spans are dropped after one bounded attempt per batch. At shutdown the
 * spans of every request, the drained ones included, get one last flush
 * of at most 2 s.
 *
 * The encoder routes (/v1/embeddings, /v1/rerank and its aliases,
 * /v1/systemone, /v1/systemone/batch) are spans too, with the status, the
 * request id, the input tokens and the queue time.
 *
 * With --trace-requests (or --debug-endpoints) too, each span carries the
 * request's path that libxtc recorded (api/req_trace.h): span events for
 * each choice admitted, queued, started, its first token and its hand-back,
 * and the reply's end, at their times; and attributes counting the token
 * messages and the device steps it ran in. The exporter reads them from the
 * tail ring once per batch, on its own thread; a request the ring no longer
 * holds goes without them (davros.trace.lost).
 */

#include "api/req_trace.h"

#include <stdint.h>

/* One span, as the request proc fills it. */
typedef struct {
    uint8_t     trace_id[16];
    uint8_t     span_id[8];
    uint8_t     parent_id[8];   /* zero: a root span */
    int64_t     start_unix_ns, end_unix_ns;
    int64_t     start_mono_ns;  /* xtc_clock_mono() at the start: places the trace's events */
    char        name[48];       /* "POST /v1/chat/completions" */
    char        request_id[48]; /* "chatcmpl-..." ("" when none was made) */
    int         status;         /* HTTP status */
    double      ttft_s, queue_s;   /* < 0: not reached */
    int         prompt_tokens, completion_tokens;
} OtlpSpan;

/* Parses --otlp-endpoint's value (http://host[:port][/path]); 0, or -1
 * with the reason in why. https is refused: the exporter speaks plain HTTP
 * to a local collector. */
int otlp_endpoint_parse(const char *url, char *host, int host_cap, int *port, char *path,
                        int path_cap, const char **why);

/* The trace and parent span of a W3C traceparent header value
 * ("00-<32 hex>-<16 hex>-<2 hex>"). Returns 1 when it is valid (and not
 * all zeros), else 0 and leaves the ids alone. */
int otlp_traceparent_parse(const char *v, uint8_t trace_id[16], uint8_t parent_id[8]);

/* A new span's ids: trace_id stays when it is non-zero (a joined trace),
 * else a fresh one; span_id is always fresh. Returns 0, or -1 when the OS
 * random source failed. */
int otlp_span_ids(OtlpSpan *s);

/* OTLP/HTTP JSON for spans[0..n) (resource service.name, scope "davros")
 * into a heap string the caller frees, or NULL. traces, if not NULL, holds
 * each span's recorded path (traces[i] for spans[i]; one not found gets
 * davros.trace.lost). */
char *otlp_json(const OtlpSpan *spans, const ReqTrace *traces, int n, const char *service);

/* --trace-requests or --debug-endpoints: spans carry the recorded path. */
void otlp_request_traces(int on);

/* Starts the export queue for --otlp-endpoint url. Returns 0, or -1 with
 * the reason in why. Spans queue from then on; otlp_exporter_start sends
 * them. */
int otlp_start(const char *url, const char **why);
int otlp_enabled(void);

/* Queues one span (any proc or thread); a full queue drops it. */
void otlp_submit(const OtlpSpan *s);

/* Starts the exporter thread (a no-op without --otlp-endpoint): a batch
 * at least once a second, or at 64 spans. Returns 0, or -1 when the thread
 * could not start. */
int otlp_exporter_start(void);

/* Stops the exporter after one last flush of what is queued, bounded to
 * 2 s as a whole (what is left then is dropped and counted); returns within
 * 2.5 s even when the collector's lookup hangs. From a plain thread, once
 * no request queues spans. */
void otlp_exporter_stop(void);

/* Spans exported, dropped (queue full or the collector refused or did
 * not answer), and the batches that failed; for /metrics. */
void otlp_stats(long long *exported, long long *dropped, long long *failed_batches);

#endif /* DAVROS_API_OTLP_H */
