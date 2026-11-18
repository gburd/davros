#ifndef TN_METRICS_H
#define TN_METRICS_H

/*
 * Phase 22 — Prometheus-style metrics for GET /metrics.
 * Off by default (nothing increments the counters' visibility, but tracking
 * itself is always-on and cheap; --metrics only gates whether the route
 * exists and returns data).
 */

#include "core/hist.h"

#include <stdatomic.h>
#include <stddef.h>
#include <time.h>
#include <xtc_stats.h>

/* Counters and the connection gauge are libxtc xtc_counter / xtc_gauge
 * (per-CPU sharded adds; summed when /metrics reads them), 2026-11-12, in
 * libxtc's registry with their help text: /metrics shows them through
 * xtc_metrics_write_prometheus (runtime/rt_stats.h). A NULL handle
 * (allocation failed) counts nothing and reads 0. The two labelled
 * families (requests by status class, rejections by code) are plain
 * atomics that metrics_render writes: libxtc's exposition has no labels. */
typedef struct {
    atomic_llong   requests[3];   /* davros_requests_total{status}: 2xx, 4xx, 5xx */
    xtc_counter_t *tokens_generated_total;
    xtc_gauge_t   *active_connections;
    xtc_counter_t *generations_cancelled_total;
    time_t       start_time;
    /* 2026-11-10 serving metrics (ROADMAP Stage 2.4), vLLM's meanings:
     * recorded by the request proc for every generation that ran. */
    Hist         ttft;              /* request arrival -> first token sent */
    Hist         itl;               /* between tokens sent to one client */
    Hist         e2e;               /* request arrival -> last token */
    Hist         queue_time;        /* waiting for an engine slot */
    Hist         tpot;              /* (e2e - ttft) / (tokens - 1), per request */
    Hist         prompt_tokens;     /* prompt length per request */
    Hist         generation_tokens; /* completion length per request */
    xtc_counter_t *prompt_tokens_total;
    xtc_counter_t *prefix_cache_queries_total;   /* prompt tokens of cache-eligible requests */
    xtc_counter_t *prefix_cache_hits_total;      /* of those, read from the cache */
    atomic_llong   rejections[2];   /* davros_admission_rejections_total{code}: 429, 503 */
} MetricsState;

/* One finished generation, as the request proc saw it (seconds, tokens). */
typedef struct {
    double ttft, e2e, queue_time;
    int    prompt_tokens, completion_tokens, cached_tokens, cache_eligible;
} MetricsRequest;

void metrics_init(MetricsState *m);
void metrics_fini(MetricsState *m);   /* takes the libxtc counters out of the registry */
void metrics_record_request(MetricsState *m, int status_code);
void metrics_add_tokens(MetricsState *m, long long n);
void metrics_connection_opened(MetricsState *m);
void metrics_connection_closed(MetricsState *m);
void metrics_record_cancel(MetricsState *m);
void metrics_record_generation(MetricsState *m, const MetricsRequest *r);
void metrics_record_itl(MetricsState *m, double seconds);
void metrics_record_rejection(MetricsState *m, int status);

/* Renders the families davros writes itself (uptime, requests by status)
 * in Prometheus text-exposition format into buf (truncates safely, always
 * NUL-terminated if cap > 0). Returns the number of bytes written
 * (excluding the NUL terminator). */
size_t metrics_render(const MetricsState *m, char *buf, size_t cap);

/* Appends the serving histograms (davros_time_to_first_token_seconds
 * etc.) and the rejections by code at *len; returns -1 if buf filled up. */
int metrics_render_serving(const MetricsState *m, char *buf, size_t cap, size_t *len);

#endif /* TN_METRICS_H */
