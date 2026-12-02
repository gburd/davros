/*
 * Phase 22 — src/api/metrics.c
 * See include/api/metrics.h for responsibility.
 */

#include "api/metrics.h"
#include "runtime/rt_stats.h"

#include <stdio.h>
#include <string.h>

/* vLLM's bucket sets (vllm/v1/metrics/buckets.py), so every `le` label a
 * vLLM dashboard selects exists here too. ITL (and TPOT) and E2E add bounds
 * below vLLM's first, where a CPU engine on small models decodes. Prompt
 * and generation tokens are vLLM's 1-2-5 series, which vLLM caps at the
 * model's context; here at 1M tokens, so the bounds do not depend on the
 * model and those above its context stay empty. */
static const double TTFT_BOUNDS[] = { 0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75,
                                      1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0 };
static const double ITL_BOUNDS[] = { 0.001, 0.0025, 0.005, 0.0075, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15,
                                     0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0 };
static const double E2E_BOUNDS[] = { 0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0,
                                     40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0 };
static const double TOKEN_BOUNDS[] = { 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000,
                                       20000, 50000, 100000, 200000, 500000, 1000000 };
#define N_OF(a) ((int)(sizeof(a) / sizeof((a)[0])))

/* A histogram in libxtc's registry; NULL on failure (it records nothing). */
static xtc_hist_t *hist(const char *name, const char *help, const double *bounds, int n) {
    xtc_hist_t *h = NULL;
    (void)davros_hist_create(name, help, bounds, n, &h);
    return h;
}

/* A labelled counter family in libxtc's registry with one label and a
 * child per value, made now: *fam and kids[0..n) stay NULL when it cannot
 * be made (they count nothing and the family is not shown). */
static void counter_family(xtc_metric_family_t **fam, xtc_counter_t **kids, const char *name,
                           const char *help, const char *label, const char *const *values,
                           int n) {
    xtc_metric_family_opts_t o = XTC_METRIC_FAMILY_OPTS_INIT;
    o.kind = XTC_METRIC_COUNTER;
    o.name = name;
    o.help = help;
    o.label_names = &label;
    o.n_labels = 1;
    o.max_children = n;
    if (xtc_metric_family_create(&o, fam) != XTC_OK) {
        *fam = NULL;
        return;
    }
    for (int i = 0; i < n; i++)
        if (xtc_metric_family_counter(*fam, &values[i], &kids[i]) != XTC_OK) kids[i] = NULL;
}

/* A counter in libxtc's registry with its # HELP text; NULL when either
 * step fails (the counter then counts nothing and is not shown). */
static xtc_counter_t *counter(const char *name, const char *help) {
    xtc_counter_t *c = NULL;
    if (xtc_counter_create(name, &c) != XTC_OK) return NULL;
    if (xtc_metrics_set_help(c, help) != XTC_OK) {
        xtc_counter_destroy(c);
        return NULL;
    }
    return c;
}

void metrics_init(MetricsState *m) {
    if (!m) return;
    memset(m, 0, sizeof(*m));
    static const char *const classes[3] = { "2xx", "4xx", "5xx" };
    static const char *const codes[2] = { "429", "503" };
    counter_family(&m->requests_fam, m->requests, "davros_requests_total",
                   "Total HTTP requests handled, by status class.", "status", classes, 3);
    counter_family(&m->rejections_fam, m->rejections, "davros_admission_rejections_total",
                   "Generation requests refused: 429 busy/queue full/timeout, "
                   "503 shutdown/restart.", "code", codes, 2);
    m->tokens_generated_total = counter("davros_tokens_generated_total",
        "Total tokens generated across all requests.");
    if (xtc_gauge_create("davros_active_connections", &m->active_connections) == XTC_OK &&
        xtc_metrics_set_help(m->active_connections, "Currently open HTTP connections.") != XTC_OK) {
        xtc_gauge_destroy(m->active_connections);
        m->active_connections = NULL;
    }
    m->generations_cancelled_total = counter("davros_generations_cancelled_total",
        "Total generations stopped via the cancel endpoint.");
    m->start_time = time(NULL);
    m->ttft = hist("davros_time_to_first_token_seconds",
        "Seconds from a generation request's arrival to its first token.", TTFT_BOUNDS, N_OF(TTFT_BOUNDS));
    m->itl = hist("davros_inter_token_latency_seconds",
        "Seconds between consecutive tokens sent to one client.", ITL_BOUNDS, N_OF(ITL_BOUNDS));
    m->e2e = hist("davros_e2e_request_latency_seconds",
        "Seconds from a generation request's arrival to its last token.", E2E_BOUNDS, N_OF(E2E_BOUNDS));
    m->queue_time = hist("davros_request_queue_time_seconds",
        "Seconds a generation request waited for an engine slot.", E2E_BOUNDS, N_OF(E2E_BOUNDS));
    m->prefill_time = hist("davros_request_prefill_time_seconds",
        "Seconds from a generation request's start in the engine to its first token.",
        E2E_BOUNDS, N_OF(E2E_BOUNDS));
    m->tpot = hist("davros_request_time_per_output_token_seconds",
        "Per request: (end-to-end - time to first token) / (tokens - 1).", ITL_BOUNDS, N_OF(ITL_BOUNDS));
    m->prompt_tokens = hist("davros_request_prompt_tokens",
        "Prompt tokens per generation request.", TOKEN_BOUNDS, N_OF(TOKEN_BOUNDS));
    m->generation_tokens = hist("davros_request_generation_tokens",
        "Generated tokens per request.", TOKEN_BOUNDS, N_OF(TOKEN_BOUNDS));
    m->prompt_tokens_total = counter("davros_prompt_tokens_total",
        "Prompt tokens processed, cached ones included.");
    m->prefix_cache_queries_total = counter("davros_prefix_cache_queries_total",
        "Prompt tokens of requests that could reuse the prefix cache.");
    m->prefix_cache_hits_total = counter("davros_prefix_cache_hits_total",
        "Of those, tokens read from the cache instead of computed.");
}

void metrics_fini(MetricsState *m) {
    if (!m) return;
    xtc_counter_t *cs[] = { m->tokens_generated_total, m->generations_cancelled_total,
                            m->prompt_tokens_total, m->prefix_cache_queries_total,
                            m->prefix_cache_hits_total };
    for (size_t i = 0; i < sizeof(cs) / sizeof(cs[0]); i++) xtc_counter_destroy(cs[i]);
    xtc_gauge_destroy(m->active_connections);
    xtc_hist_t *hs[] = { m->ttft, m->itl, m->e2e, m->queue_time, m->prefill_time, m->tpot,
                         m->prompt_tokens, m->generation_tokens };
    for (size_t i = 0; i < sizeof(hs) / sizeof(hs[0]); i++) xtc_hist_destroy(hs[i]);
    xtc_metric_family_destroy(m->requests_fam);   /* and its children */
    xtc_metric_family_destroy(m->rejections_fam);
    m->requests_fam = m->rejections_fam = NULL;
    memset(m->requests, 0, sizeof(m->requests));
    memset(m->rejections, 0, sizeof(m->rejections));
    m->tokens_generated_total = m->generations_cancelled_total = m->prompt_tokens_total = NULL;
    m->prefix_cache_queries_total = m->prefix_cache_hits_total = NULL;
    m->active_connections = NULL;
    m->ttft = m->itl = m->e2e = m->queue_time = m->prefill_time = m->tpot = NULL;
    m->prompt_tokens = m->generation_tokens = NULL;
}

void metrics_record_request(MetricsState *m, int status_code) {
    if (!m) return;
    int k = status_code >= 200 && status_code < 300 ? 0
          : status_code >= 400 && status_code < 500 ? 1
          : status_code >= 500 ? 2 : -1;
    if (k >= 0) xtc_counter_inc(m->requests[k]);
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
    xtc_hist_record_value(m->ttft, r->ttft);
    xtc_hist_record_value(m->e2e, r->e2e);
    xtc_hist_record_value(m->queue_time, r->queue_time);
    xtc_hist_record_value(m->prefill_time, r->prefill_time);
    if (r->completion_tokens > 1)
        xtc_hist_record_value(m->tpot, (r->e2e - r->ttft) / (r->completion_tokens - 1));
    xtc_hist_record_value(m->prompt_tokens, r->prompt_tokens);
    xtc_hist_record_value(m->generation_tokens, r->completion_tokens);
    xtc_counter_add(m->prompt_tokens_total, r->prompt_tokens);
    if (r->cache_eligible) {
        xtc_counter_add(m->prefix_cache_queries_total, r->prompt_tokens);
        xtc_counter_add(m->prefix_cache_hits_total, r->cached_tokens);
    }
}

void metrics_record_itl(MetricsState *m, double seconds) {
    if (m) xtc_hist_record_value(m->itl, seconds);
}

void metrics_record_rejection(MetricsState *m, int status) {
    if (!m) return;
    if (status == 429) xtc_counter_inc(m->rejections[0]);
    else if (status == 503) xtc_counter_inc(m->rejections[1]);
}

size_t metrics_render(const MetricsState *m, char *buf, size_t cap) {
    if (!buf || cap == 0) return 0;
    buf[0] = '\0';
    if (!m) return 0;

    long long uptime = (long long)(time(NULL) - m->start_time);
    int n = snprintf(buf, cap,
        "# HELP davros_uptime_seconds Seconds since the API server started.\n"
        "# TYPE davros_uptime_seconds gauge\n"
        "davros_uptime_seconds %lld\n",
        uptime);
    if (n < 0) { buf[0] = '\0'; return 0; }
    if ((size_t)n >= cap) return cap - 1; /* truncated but still NUL-terminated by snprintf */
    return (size_t)n;
}
