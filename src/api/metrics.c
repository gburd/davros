/*
 * Phase 22 — src/api/metrics.c
 * See include/api/metrics.h for responsibility.
 */

#include "api/metrics.h"
#include "runtime/rt_stats.h"

#include <pthread.h>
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
    for (int i = 0; i < MX_N; i++) {
        xtc_metric_family_destroy(m->mirror_fam[i]);   /* and its children */
        xtc_counter_destroy(m->mirror_ctr[i]);
        m->mirror_fam[i] = NULL;
        m->mirror_ctr[i] = NULL;
    }
    memset(m->mirror_seen, 0, sizeof(m->mirror_seen));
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

/* ── mirrors of totals another object keeps ───────────────────────────────
 * One row per MetricsMirror: the name, help, labels (NULL: a plain
 * counter) and whether it holds nanoseconds shown as seconds. */
typedef struct {
    const char *name, *help;
    const char *const *labels;
    int n_labels, ns;
} MirrorDef;

static const char *const L_DEVICE[] = { "device" };
static const char *const L_DEVICE_NAME[] = { "device", "name" };
static const char *const L_NAME[] = { "name" };
static const char *const L_BY[] = { "by" };
static const char *const L_DEVICE_LAYERS[] = { "device", "layers" };
static const char *const L_CAUSE[] = { "cause" };

static const MirrorDef MIRRORS[MX_N] = {
    [MX_DEVICE_BUSY] = { "davros_device_busy_seconds_total",
        "Seconds each device thread spent running device jobs (a GPU step's submit and "
        "collect, or a CPU forward pass); in a MoE split, cpu0 also counts the host's "
        "expert layers, which run inside the GPU's steps.", L_DEVICE, 1, 1 },
    [MX_DEVICE_JOBS] = { "davros_device_jobs_total", "Device jobs each device thread ran.",
        L_DEVICE, 1, 0 },
    [MX_DEVICE_IDLE_WITH_WORK] = { "davros_device_idle_with_work_seconds_total",
        "Seconds from the engine learning a device's step finished to its next submit, while "
        "requests waited or ran: the engine's own scheduling latency. On the GPU fence path it "
        "starts after the fence wake and the collect; davros_gpu_step_gap_seconds is the GPU's "
        "idle time.", L_DEVICE, 1, 1 },
    [MX_POOL_DISPATCH] = { "davros_simd_pool_dispatch_seconds_total",
        "Seconds inside SIMD-pool dispatches (matmuls and other parallel kernels on the CPU), "
        "every engine's pool.", NULL, 0, 1 },
    [MX_POOL_BARRIER] = { "davros_simd_pool_barrier_seconds_total",
        "Of those, seconds the dispatching thread waited for the other workers after its own "
        "slice (load imbalance, a preempted worker).", NULL, 0, 1 },
    [MX_POOL_DISPATCHES] = { "davros_simd_pool_dispatches_total", "SIMD-pool dispatches.",
        NULL, 0, 0 },
    [MX_GPU_BUSY] = { "davros_gpu_busy_seconds_total",
        "GPU time of the device's command buffers (timestamps at each submit's start and end).",
        L_DEVICE_NAME, 2, 1 },
    [MX_GPU_SUBMITS] = { "davros_gpu_submits_total", "GPU command buffers timed.",
        L_DEVICE, 1, 0 },
    [MX_PREFILL_BUSY] = { "davros_prefill_device_seconds_total",
        "Time the prefill device ran prompt chunks (start to finish).", L_NAME, 1, 1 },
    [MX_PREFILL_CHUNKS] = { "davros_prefill_device_chunks_total",
        "Prompt chunks the prefill device ran.", NULL, 0, 0 },
    [MX_PREFILL_ROWS] = { "davros_prefill_device_rows_total",
        "Prompt rows the prefill device ran.", NULL, 0, 0 },
    [MX_PREFILL_DECLINED] = { "davros_prefill_device_declined_rows_total",
        "Prompt rows the CPU ran because the device had no graph ready for them.", NULL, 0, 0 },
    [MX_PREFILL_BY] = { "davros_prefill_chunks_total",
        "Prompt chunks on a server with a prefill device, by what ran them: the device, or the "
        "CPU (a chunk under the floor, declined, or the device off under --placement auto).",
        L_BY, 1, 0 },
    [MX_PART_BUSY] = { "davros_part_busy_seconds_total",
        "Seconds each part of a split model (--gpu-layers) spent in its steps: the CPU part's "
        "forward pass, the GPU part's command buffers (GPU clock).", L_DEVICE_LAYERS, 2, 1 },
    [MX_PLACEMENT_REQUESTS] = { "davros_placement_requests_total",
        "Requests each device's copy of the model started (--placement data).", L_DEVICE, 1, 0 },
    [MX_KV_DISK_LOADS] = { "davros_kv_disk_loads_total",
        "Prompt KV checkpoints loaded from --kv-disk-dir.", NULL, 0, 0 },
    [MX_KV_DISK_LOAD_SKIPS] = { "davros_kv_disk_load_skips_total",
        "Checkpoints held for a prompt and not loaded: with --device parts, computing the "
        "prompt rows was estimated to cost less.", NULL, 0, 0 },
    [MX_KV_DISK_WRITES] = { "davros_kv_disk_writes_total",
        "Prompt KV checkpoints written to --kv-disk-dir.", NULL, 0, 0 },
    [MX_KV_DISK_WRITE_DROPS] = { "davros_kv_disk_write_drops_total",
        "Prompt KV checkpoints not written, by cause: cap (1 GiB already waiting for the "
        "disk), write (it failed, or does not fit --kv-disk-mb), writer (no checkpoint writer "
        "took it), server (the store's server was gone), busy (the store's server had no room in "
        "its mailbox).", L_CAUSE, 1, 0 },
};

/* Serializes metrics_mirror's calls (concurrent scrapes); one
 * MetricsState at a time, as for the families' names. */
static pthread_mutex_t g_mirror_mu = PTHREAD_MUTEX_INITIALIZER;

/* Mirror id's counter for labels, made on first use; NULL when it cannot
 * be made. Under g_mirror_mu. */
static xtc_counter_t *mirror_counter(MetricsState *m, MetricsMirror id,
                                     const char *const *labels) {
    const MirrorDef *d = &MIRRORS[id];
    const double scale = d->ns ? 1e-9 : 0.0;
    if (d->n_labels == 0) {
        if (!m->mirror_ctr[id]) {
            m->mirror_ctr[id] = counter(d->name, d->help);
            if (m->mirror_ctr[id] && d->ns &&
                xtc_metrics_set_scale(m->mirror_ctr[id], scale) != XTC_OK) {
                xtc_counter_destroy(m->mirror_ctr[id]);
                m->mirror_ctr[id] = NULL;
            }
        }
        return m->mirror_ctr[id];
    }
    if (!m->mirror_fam[id]) {
        xtc_metric_family_opts_t o = XTC_METRIC_FAMILY_OPTS_INIT;
        o.kind = XTC_METRIC_COUNTER;
        o.name = d->name;
        o.help = d->help;
        o.label_names = d->labels;
        o.n_labels = d->n_labels;
        o.max_children = METRICS_MIRROR_SERIES;
        o.scale = scale;
        if (xtc_metric_family_create(&o, &m->mirror_fam[id]) != XTC_OK) {
            m->mirror_fam[id] = NULL;
            return NULL;
        }
    }
    xtc_counter_t *c = NULL;
    return labels && xtc_metric_family_counter(m->mirror_fam[id], labels, &c) == XTC_OK ? c : NULL;
}

void metrics_mirror(MetricsState *m, MetricsMirror id, const char *const *labels,
                    long long total) {
    if (!m || id < 0 || id >= MX_N) return;
    pthread_mutex_lock(&g_mirror_mu);
    xtc_counter_t *c = mirror_counter(m, id, labels);
    /* The series' slot: its counter, or the first free one. The family's
     * bound is the table's, so a series that has a counter has a slot. */
    int k = 0;
    while (c && k < METRICS_MIRROR_SERIES && m->mirror_seen[id][k].c &&
           m->mirror_seen[id][k].c != c)
        k++;
    if (c && k < METRICS_MIRROR_SERIES) {
        const long long last = m->mirror_seen[id][k].c ? m->mirror_seen[id][k].last : 0;
        const long long gained = total >= last ? total - last : total;
        if (gained > 0 && !m->mirror_seed) xtc_counter_add(c, gained);
        m->mirror_seen[id][k].c = c;
        m->mirror_seen[id][k].last = total;
    }
    pthread_mutex_unlock(&g_mirror_mu);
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
