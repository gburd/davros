/*
 * Phase 22 — src/api/metrics.c
 * See include/api/metrics.h for responsibility.
 */

#include "api/metrics.h"
#include <stdio.h>
#include <string.h>

void metrics_init(MetricsState *m) {
    if (!m) return;
    atomic_init(&m->requests_total, 0);
    atomic_init(&m->requests_2xx, 0);
    atomic_init(&m->requests_4xx, 0);
    atomic_init(&m->requests_5xx, 0);
    atomic_init(&m->tokens_generated_total, 0);
    atomic_init(&m->active_connections, 0);
    atomic_init(&m->generations_cancelled_total, 0);
    m->start_time = time(NULL);
    hist_init(&m->ttft, HIST_BOUNDS_TTFT, HIST_N_TTFT);
    hist_init(&m->itl, HIST_BOUNDS_ITL, HIST_N_ITL);
    hist_init(&m->e2e, HIST_BOUNDS_E2E, HIST_N_E2E);
    hist_init(&m->queue_time, HIST_BOUNDS_E2E, HIST_N_E2E);
    hist_init(&m->tpot, HIST_BOUNDS_ITL, HIST_N_ITL);
    hist_init(&m->prompt_tokens, HIST_BOUNDS_TOKENS, HIST_N_TOKENS);
    hist_init(&m->generation_tokens, HIST_BOUNDS_TOKENS, HIST_N_TOKENS);
    atomic_init(&m->prompt_tokens_total, 0);
    atomic_init(&m->prefix_cache_queries_total, 0);
    atomic_init(&m->prefix_cache_hits_total, 0);
    atomic_init(&m->rejections_429, 0);
    atomic_init(&m->rejections_503, 0);
}

void metrics_record_request(MetricsState *m, int status_code) {
    if (!m) return;
    atomic_fetch_add(&m->requests_total, 1);
    if (status_code >= 200 && status_code < 300) atomic_fetch_add(&m->requests_2xx, 1);
    else if (status_code >= 400 && status_code < 500) atomic_fetch_add(&m->requests_4xx, 1);
    else if (status_code >= 500) atomic_fetch_add(&m->requests_5xx, 1);
}

void metrics_add_tokens(MetricsState *m, long long n) {
    if (!m) return;
    atomic_fetch_add(&m->tokens_generated_total, n);
}

void metrics_connection_opened(MetricsState *m) {
    if (!m) return;
    atomic_fetch_add(&m->active_connections, 1);
}

void metrics_connection_closed(MetricsState *m) {
    if (!m) return;
    atomic_fetch_sub(&m->active_connections, 1);
}

void metrics_record_cancel(MetricsState *m) {
    if (!m) return;
    atomic_fetch_add(&m->generations_cancelled_total, 1);
}

void metrics_record_generation(MetricsState *m, const MetricsRequest *r) {
    if (!m || !r) return;
    hist_observe(&m->ttft, r->ttft);
    hist_observe(&m->e2e, r->e2e);
    hist_observe(&m->queue_time, r->queue_time);
    if (r->completion_tokens > 1) hist_observe(&m->tpot, (r->e2e - r->ttft) / (r->completion_tokens - 1));
    hist_observe(&m->prompt_tokens, r->prompt_tokens);
    hist_observe(&m->generation_tokens, r->completion_tokens);
    atomic_fetch_add(&m->prompt_tokens_total, r->prompt_tokens);
    if (r->cache_eligible) {
        atomic_fetch_add(&m->prefix_cache_queries_total, r->prompt_tokens);
        atomic_fetch_add(&m->prefix_cache_hits_total, r->cached_tokens);
    }
}

void metrics_record_itl(MetricsState *m, double seconds) {
    if (m) hist_observe(&m->itl, seconds);
}

void metrics_record_rejection(MetricsState *m, int status) {
    if (!m) return;
    if (status == 429) atomic_fetch_add(&m->rejections_429, 1);
    else if (status == 503) atomic_fetch_add(&m->rejections_503, 1);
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
        (long long)atomic_load(&m->prompt_tokens_total),
        (long long)atomic_load(&m->prefix_cache_queries_total),
        (long long)atomic_load(&m->prefix_cache_hits_total),
        (long long)atomic_load(&m->rejections_429),
        (long long)atomic_load(&m->rejections_503));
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
        (long long)atomic_load(&m->requests_2xx),
        (long long)atomic_load(&m->requests_4xx),
        (long long)atomic_load(&m->requests_5xx),
        (long long)atomic_load(&m->tokens_generated_total),
        atomic_load(&m->active_connections),
        (long long)atomic_load(&m->generations_cancelled_total));
    if (n < 0) { buf[0] = '\0'; return 0; }
    if ((size_t)n >= cap) return cap - 1; /* truncated but still NUL-terminated by snprintf */
    return (size_t)n;
}
