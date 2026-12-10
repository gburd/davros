#ifndef TN_METRICS_H
#define TN_METRICS_H

/*
 * Phase 22 — Prometheus-style metrics for GET /metrics.
 * Off by default (nothing increments the counters' visibility, but tracking
 * itself is always-on and cheap; --metrics only gates whether the route
 * exists and returns data).
 */

#include <stddef.h>
#include <time.h>
#include <xtc_stats.h>

/* Counters whose totals another object keeps: a device thread's busy
 * time, a GPU module's submits (a module links no libxtc), the SIMD pool's
 * dispatch time. Each is a libxtc counter that metrics_mirror brings up to
 * the owner's total before a scrape; the _seconds_total ones hold
 * nanoseconds and render as seconds (an exposition scale of 1e-9). */
typedef enum {
    MX_DEVICE_BUSY,           /* {device} seconds */
    MX_DEVICE_JOBS,           /* {device} */
    MX_DEVICE_IDLE_WITH_WORK, /* {device} seconds */
    MX_POOL_DISPATCH,         /* seconds */
    MX_POOL_BARRIER,          /* seconds */
    MX_POOL_DISPATCHES,
    MX_GPU_BUSY,              /* {device,name} seconds */
    MX_GPU_SUBMITS,           /* {device} */
    MX_PREFILL_BUSY,          /* {name} seconds */
    MX_PREFILL_CHUNKS,
    MX_PREFILL_ROWS,
    MX_PREFILL_DECLINED,
    MX_PREFILL_BY,            /* {by} */
    MX_PART_BUSY,             /* {device,layers} seconds */
    MX_PLACEMENT_REQUESTS,    /* {device} */
    MX_KV_DISK_LOADS,
    MX_KV_DISK_LOAD_SKIPS,
    MX_KV_DISK_WRITES,
    MX_KV_DISK_WRITE_DROPS,   /* {cause}: kvstore_drop_cause */
    MX_N
} MetricsMirror;

/* Series per mirror: the most is every GPU of a --device list, 16 parts
 * of up to 8 tensor-parallel GPUs each. */
#define METRICS_MIRROR_SERIES 128

/* Counters, the connection gauge and the histograms are libxtc
 * xtc_counter / xtc_gauge / xtc_hist (per-CPU sharded adds; summed when
 * /metrics reads them), 2026-11-12, in libxtc's registry with their help
 * text: /metrics shows them through xtc_metrics_write_prometheus
 * (runtime/rt_stats.h). A NULL handle (allocation failed) counts nothing
 * and is not shown. The two labelled families (requests by status class,
 * rejections by code) are libxtc metric families (2026-12-02), each child
 * made at init so recording is one counter add. A family's name is unique
 * in the registry: one MetricsState at a time (metrics_fini before the
 * next metrics_init), or the second gets no families. */
typedef struct {
    xtc_metric_family_t *requests_fam;     /* davros_requests_total{status} */
    xtc_counter_t        *requests[3];     /* its 2xx, 4xx, 5xx children */
    xtc_counter_t *tokens_generated_total;
    xtc_gauge_t   *active_connections;
    xtc_counter_t *generations_cancelled_total;
    time_t       start_time;
    /* 2026-11-10 serving metrics (ROADMAP Stage 2.4), vLLM's meanings:
     * recorded by the request proc for every generation that ran. Fixed-
     * bound xtc_hist in libxtc's registry (seconds or tokens). */
    xtc_hist_t  *ttft;              /* request arrival -> first token sent */
    xtc_hist_t  *itl;               /* between tokens sent to one client */
    xtc_hist_t  *e2e;               /* request arrival -> last token */
    xtc_hist_t  *queue_time;        /* waiting for an engine slot */
    xtc_hist_t  *prefill_time;      /* engine start -> first token (vLLM's PREFILL phase) */
    xtc_hist_t  *tpot;              /* (e2e - ttft) / (tokens - 1), per request */
    xtc_hist_t  *prompt_tokens;     /* prompt length per request */
    xtc_hist_t  *generation_tokens; /* completion length per request */
    xtc_counter_t *prompt_tokens_total;
    xtc_counter_t *prefix_cache_queries_total;   /* prompt tokens of cache-eligible requests */
    xtc_counter_t *prefix_cache_hits_total;      /* of those, read from the cache */
    xtc_metric_family_t *rejections_fam;   /* davros_admission_rejections_total{code} */
    xtc_counter_t        *rejections[2];   /* its 429, 503 children */
    /* The mirrors (metrics_mirror): a family, or a plain counter for one
     * without labels, each made at its first call, and each series' owner
     * total at the last call. */
    xtc_metric_family_t *mirror_fam[MX_N];
    xtc_counter_t        *mirror_ctr[MX_N];
    struct { xtc_counter_t *c; long long last; } mirror_seen[MX_N][METRICS_MIRROR_SERIES];
    /* Set while the server seeds the mirrors before it serves: a call
     * records the owner's total as its series' start and counts none of
     * it (startup probes stay out of the serving counters). */
    int mirror_seed;
} MetricsState;

/* One finished generation, as the request proc saw it (seconds, tokens). */
typedef struct {
    double ttft, e2e, queue_time;
    int    prompt_tokens, completion_tokens, cached_tokens, cache_eligible;
    double prefill_time;
} MetricsRequest;

void metrics_init(MetricsState *m);
void metrics_fini(MetricsState *m);   /* takes the libxtc metrics out of the registry */
void metrics_record_request(MetricsState *m, int status_code);
void metrics_add_tokens(MetricsState *m, long long n);
void metrics_connection_opened(MetricsState *m);
void metrics_connection_closed(MetricsState *m);
void metrics_record_cancel(MetricsState *m);
void metrics_record_generation(MetricsState *m, const MetricsRequest *r);
void metrics_record_itl(MetricsState *m, double seconds);
void metrics_record_rejection(MetricsState *m, int status);


/* Brings mirror id's series for these label values (NULL for one without
 * labels) up to total, the owner's own count: adds what the owner gained
 * since the last call, or all of total when it is below the last (the
 * owner started again from zero), so the counter never goes down. Makes
 * the family or counter, and the child, on first use; one that cannot be
 * made is not shown. Safe from concurrent scrapes. */
void metrics_mirror(MetricsState *m, MetricsMirror id, const char *const *labels,
                    long long total);

/* Renders the one family davros writes itself here (uptime) in Prometheus
 * text-exposition format into buf (truncates safely, always NUL-terminated
 * if cap > 0). Returns the number of bytes written (excluding the NUL
 * terminator). */
size_t metrics_render(const MetricsState *m, char *buf, size_t cap);

#endif /* TN_METRICS_H */
