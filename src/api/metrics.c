/*
 * Phase 22 — src/api/metrics.c
 * See include/api/metrics.h for responsibility.
 */

#include "api/metrics.h"
#include <stdio.h>
#include <string.h>

/* xtc_counter_read sums the shards as uint64; the counters only grow. */
static long long rd(const xtc_counter_t *c) { return (long long)xtc_counter_read(c); }

void metrics_init(MetricsState *m) {
    if (!m) return;
    memset(m, 0, sizeof(*m));
    /* Registered in libxtc's metric registry under their Prometheus names. */
    (void)xtc_counter_create("davros_requests_total", &m->requests_total);
    (void)xtc_counter_create("davros_requests_2xx", &m->requests_2xx);
    (void)xtc_counter_create("davros_requests_4xx", &m->requests_4xx);
    (void)xtc_counter_create("davros_requests_5xx", &m->requests_5xx);
    (void)xtc_counter_create("davros_tokens_generated_total", &m->tokens_generated_total);
    (void)xtc_gauge_create("davros_active_connections", &m->active_connections);
    (void)xtc_counter_create("davros_generations_cancelled_total", &m->generations_cancelled_total);
    m->start_time = time(NULL);
    hist_init(&m->ttft, HIST_BOUNDS_TTFT, HIST_N_TTFT);
    hist_init(&m->itl, HIST_BOUNDS_ITL, HIST_N_ITL);
    hist_init(&m->e2e, HIST_BOUNDS_E2E, HIST_N_E2E);
    hist_init(&m->queue_time, HIST_BOUNDS_E2E, HIST_N_E2E);
    hist_init(&m->tpot, HIST_BOUNDS_ITL, HIST_N_ITL);
    hist_init(&m->prompt_tokens, HIST_BOUNDS_TOKENS, HIST_N_TOKENS);
    hist_init(&m->generation_tokens, HIST_BOUNDS_TOKENS, HIST_N_TOKENS);
    (void)xtc_counter_create("davros_prompt_tokens_total", &m->prompt_tokens_total);
    (void)xtc_counter_create("davros_prefix_cache_queries_total", &m->prefix_cache_queries_total);
    (void)xtc_counter_create("davros_prefix_cache_hits_total", &m->prefix_cache_hits_total);
    (void)xtc_counter_create("davros_admission_rejections_429", &m->rejections_429);
    (void)xtc_counter_create("davros_admission_rejections_503", &m->rejections_503);
}

void metrics_fini(MetricsState *m) {
    if (!m) return;
    xtc_counter_t *cs[] = { m->requests_total, m->requests_2xx, m->requests_4xx, m->requests_5xx,
                            m->tokens_generated_total, m->generations_cancelled_total,
                            m->prompt_tokens_total, m->prefix_cache_queries_total,
                            m->prefix_cache_hits_total, m->rejections_429, m->rejections_503 };
    for (size_t i = 0; i < sizeof(cs) / sizeof(cs[0]); i++) xtc_counter_destroy(cs[i]);
    xtc_gauge_destroy(m->active_connections);
    m->requests_total = m->requests_2xx = m->requests_4xx = m->requests_5xx = NULL;
    m->tokens_generated_total = m->generations_cancelled_total = m->prompt_tokens_total = NULL;
    m->prefix_cache_queries_total = m->prefix_cache_hits_total = NULL;
    m->rejections_429 = m->rejections_503 = NULL;
    m->active_connections = NULL;
}

void metrics_record_request(MetricsState *m, int status_code) {
    if (!m) return;
    xtc_counter_inc(m->requests_total);
    if (status_code >= 200 && status_code < 300) xtc_counter_inc(m->requests_2xx);
    else if (status_code >= 400 && status_code < 500) xtc_counter_inc(m->requests_4xx);
    else if (status_code >= 500) xtc_counter_inc(m->requests_5xx);
}

void metrics_add_tokens(MetricsState *m, long long n) {
    if (!m) return;
    xtc_counter_add(m->tokens_generated_total, n);
}

void metrics_connection_opened(MetricsState *m) {
    if (!m) return;
    xtc_gauge_add(m->active_connections, 1);
}

void metrics_connection_closed(MetricsState *m) {
    if (!m) return;
    xtc_gauge_add(m->active_connections, -1);
}

void metrics_record_cancel(MetricsState *m) {
    if (!m) return;
    xtc_counter_inc(m->generations_cancelled_total);
}

void metrics_record_generation(MetricsState *m, const MetricsRequest *r) {
    if (!m || !r) return;
    hist_observe(&m->ttft, r->ttft);
    hist_observe(&m->e2e, r->e2e);
    hist_observe(&m->queue_time, r->queue_time);
    if (r->completion_tokens > 1) hist_observe(&m->tpot, (r->e2e - r->ttft) / (r->completion_tokens - 1));
    hist_observe(&m->prompt_tokens, r->prompt_tokens);
    hist_observe(&m->generation_tokens, r->completion_tokens);
    xtc_counter_add(m->prompt_tokens_total, r->prompt_tokens);
    if (r->cache_eligible) {
        xtc_counter_add(m->prefix_cache_queries_total, r->prompt_tokens);
        xtc_counter_add(m->prefix_cache_hits_total, r->cached_tokens);
    }
}

void metrics_record_itl(MetricsState *m, double seconds) {
    if (m) hist_observe(&m->itl, seconds);
}

void metrics_record_rejection(MetricsState *m, int status) {
    if (!m) return;
    if (status == 429) xtc_counter_inc(m->rejections_429);
    else if (status == 503) xtc_counter_inc(m->rejections_503);
}

int metrics_render_serving(const MetricsState *m, char *buf, size_t cap, size_t *len) {
    if (!m || !buf || !len) return -1;
    int rc = 0;
    rc |= hist_render(&m->ttft, "davros_time_to_first_token_seconds",
                      "Seconds from a generation request's arrival to its first token.", buf, cap, len);
    rc |= hist_render(&m->itl, "davros_inter_token_latency_seconds",
                      "Seconds between consecutive tokens sent to one client.", buf, cap, len);
    rc |= hist_render(&m->e2e, "davros_e2e_request_latency_seconds",
                      "Seconds from a generation request's arrival to its last token.", buf, cap, len);
    rc |= hist_render(&m->queue_time, "davros_request_queue_time_seconds",
                      "Seconds a generation request waited for an engine slot.", buf, cap, len);
    rc |= hist_render(&m->tpot, "davros_request_time_per_output_token_seconds",
                      "Per request: (end-to-end - time to first token) / (tokens - 1).", buf, cap, len);
    rc |= hist_render(&m->prompt_tokens, "davros_request_prompt_tokens",
                      "Prompt tokens per generation request.", buf, cap, len);
    rc |= hist_render(&m->generation_tokens, "davros_request_generation_tokens",
                      "Generated tokens per request.", buf, cap, len);
    if (*len >= cap) return -1;
    int n = snprintf(buf + *len, cap - *len,
        "# HELP davros_prompt_tokens_total Prompt tokens processed, cached ones included.\n"
        "# TYPE davros_prompt_tokens_total counter\n"
        "davros_prompt_tokens_total %lld\n"
        "# HELP davros_prefix_cache_queries_total Prompt tokens of requests that could reuse the prefix cache.\n"
        "# TYPE davros_prefix_cache_queries_total counter\n"
        "davros_prefix_cache_queries_total %lld\n"
        "# HELP davros_prefix_cache_hits_total Of those, tokens read from the cache instead of computed.\n"
        "# TYPE davros_prefix_cache_hits_total counter\n"
        "davros_prefix_cache_hits_total %lld\n"
        "# HELP davros_admission_rejections_total Generation requests refused: 429 busy/queue full/timeout, 503 shutdown/restart.\n"
        "# TYPE davros_admission_rejections_total counter\n"
        "davros_admission_rejections_total{code=\"429\"} %lld\n"
        "davros_admission_rejections_total{code=\"503\"} %lld\n",
        rd(m->prompt_tokens_total), rd(m->prefix_cache_queries_total),
        rd(m->prefix_cache_hits_total), rd(m->rejections_429), rd(m->rejections_503));
    if (n < 0 || (size_t)n >= cap - *len) { buf[*len] = '\0'; *len = cap; return -1; }
    *len += (size_t)n;
    return rc ? -1 : 0;
}

size_t metrics_render(const MetricsState *m, char *buf, size_t cap) {
    if (!buf || cap == 0) return 0;
    buf[0] = '\0';
    if (!m) return 0;

    long long uptime = (long long)(time(NULL) - m->start_time);
    int n = snprintf(buf, cap,
        "# HELP davros_uptime_seconds Seconds since the API server started.\n"
        "# TYPE davros_uptime_seconds counter\n"
        "davros_uptime_seconds %lld\n"
        "# HELP davros_requests_total Total HTTP requests handled, by status class.\n"
        "# TYPE davros_requests_total counter\n"
        "davros_requests_total{status=\"2xx\"} %lld\n"
        "davros_requests_total{status=\"4xx\"} %lld\n"
        "davros_requests_total{status=\"5xx\"} %lld\n"
        "# HELP davros_tokens_generated_total Total tokens generated across all requests.\n"
        "# TYPE davros_tokens_generated_total counter\n"
        "davros_tokens_generated_total %lld\n"
        "# HELP davros_active_connections Currently open HTTP connections.\n"
        "# TYPE davros_active_connections gauge\n"
        "davros_active_connections %d\n"
        "# HELP davros_generations_cancelled_total Total generations stopped via the cancel endpoint.\n"
        "# TYPE davros_generations_cancelled_total counter\n"
        "davros_generations_cancelled_total %lld\n",
        uptime,
        rd(m->requests_2xx), rd(m->requests_4xx), rd(m->requests_5xx),
        rd(m->tokens_generated_total), (int)xtc_gauge_read(m->active_connections),
        rd(m->generations_cancelled_total));
    if (n < 0) { buf[0] = '\0'; return 0; }
    if ((size_t)n >= cap) return cap - 1; /* truncated but still NUL-terminated by snprintf */
    return (size_t)n;
}
