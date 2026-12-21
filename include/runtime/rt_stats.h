#ifndef DAVROS_RUNTIME_RT_STATS_H
#define DAVROS_RUNTIME_RT_STATS_H

/*
 * runtime/rt_stats — internal latencies on libxtc's xtc_stats (2026-11-12).
 *
 * Fixed-bound xtc_hist histograms in libxtc's metric registry (per-CPU
 * shards), recorded from the device thread, the engine proc and request
 * procs without contention:
 *   step       davros_step_seconds: one batched engine step, engine submit
 *              to the step's completion (seconds)
 *   handoff    davros_device_handoff_seconds: engine submit to the device
 *              thread starting the job (recorded in ns)
 *   pool_wait  davros_blocking_pool_wait_seconds: a proc's davros_blocking_run
 *              call to a pool thread starting fn (recorded in ns)
 *   step_rows  davros_iteration_tokens: tokens (rows) per batched step
 *   idle_gap   davros_device_idle_gap_seconds: a device idle between a step's
 *              completion and the next submit while requests waited or ran
 *   gpu_gap    davros_gpu_step_gap_seconds: a GPU idle between a step's end and
 *              the next chained step's start, on the GPU's clock (seconds,
 *              from the backend module through DvHost.step_gap)
 * GET /metrics renders the whole registry with xtc_metrics_write_prometheus
 * (davros_stats_render): each histogram as a Prometheus histogram,
 * _bucket{le=...}, _sum and _count, in seconds, with its help text.
 *
 * A NULL handle (before davros_stats_init, or in the simulation build) makes
 * xtc_hist_record a no-op, so the record sites need no checks.
 */

#include <stddef.h>
#include <xtc_credit.h>
#include <xtc_stats.h>

typedef struct {
    xtc_hist_t *step;       /* davros_step_seconds, seconds */
    xtc_hist_t *handoff;    /* davros_device_handoff_seconds, ns */
    xtc_hist_t *pool_wait;  /* davros_blocking_pool_wait_seconds, ns */
    xtc_hist_t *step_rows;  /* davros_iteration_tokens, tokens */
    xtc_hist_t *idle_gap;   /* davros_device_idle_gap_seconds, seconds */
    xtc_hist_t *gpu_gap;    /* davros_gpu_step_gap_seconds, seconds */
    xtc_hist_t *delivery;   /* davros_engine_delivery_seconds, seconds (--isolate-engine) */
    xtc_credit_t *pool_credit;   /* davros_blocking_run's window */
} DavrosStats;

extern DavrosStats davros_stats;

/* Creates the histograms once (davros_rt_init calls it). 0, or an XTC_E_* code. */
int  davros_stats_init(void);
void davros_stats_fini(void);

/* xtc_blocking_run for request procs, inside an xtc_credit window of
 * DAVROS_POOL_WINDOW calls in flight (DAVROS_POOL_WINDOW=N sets it): a
 * burst of large uploads or tokenize calls waits for a credit on its own
 * fiber instead of filling the pool's queue ahead of the update checker,
 * the config writer and the trace capture, which call xtc_blocking_run
 * directly. A caller that waits longer than DAVROS_POOL_CREDIT_WAIT_NS gets
 * XTC_E_TIMEDOUT (the route answers 503). The time until a pool thread starts
 * fn goes into davros_stats.pool_wait. Off a proc fn runs inline. Same
 * returns as xtc_blocking_run. */
#define DAVROS_POOL_WINDOW_DEFAULT 48
#define DAVROS_POOL_CREDIT_WAIT_NS (10LL * 1000 * 1000 * 1000)
int  davros_blocking_run(int (*fn)(void *), void *arg, int *out_result);

/* The window's state for /metrics: calls in flight now, the most at once,
 * and the window size (all 0 before davros_stats_init). */
void davros_pool_credit(unsigned *in_flight, unsigned *peak, unsigned *window);

/* A fixed-bound histogram (xtc_hist_create_bounds: n of 1..64 ascending
 * upper bounds, in the unit the record sites use) registered under name
 * with its help text. *out is NULL on failure. 0, or an XTC_E_* code. */
int  davros_hist_create(const char *name, const char *help, const double *bounds, int n,
                        xtc_hist_t **out);

/* Appends libxtc's rendering of its whole metric registry (every
 * davros_ histogram, counter and gauge registered there) to buf at *len,
 * cap bytes in all. Returns 0, or -1 when the page did not fit (nothing
 * appended; buf stays NUL-terminated). */
int  davros_stats_render(char *buf, size_t cap, size_t *len);

#endif /* DAVROS_RUNTIME_RT_STATS_H */
