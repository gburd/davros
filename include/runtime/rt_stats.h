#ifndef DAVROS_RUNTIME_RT_STATS_H
#define DAVROS_RUNTIME_RT_STATS_H

/*
 * runtime/rt_stats — internal latencies on libxtc's xtc_stats (2026-11-12).
 *
 * Per-CPU-sharded xtc_hist (nanoseconds), recorded from the device thread,
 * the engine proc and request procs without contention:
 *   step       one batched engine step: engine submit to the step's completion
 *              (the same span as the Prometheus histogram davros_step_seconds)
 *   handoff    engine submit to the device thread starting the job
 *   pool_wait  a proc's davros_blocking_run call to a pool thread starting fn
 * GET /metrics shows each as gauges <name>_p50, _p99, _max and a counter
 * <name>_samples_total (davros_stats_render walks xtc_metrics_iterate). They
 * are not Prometheus histograms: xtc_hist has no sum and no bucket access,
 * and libxtc's own exposition is not valid Prometheus
 * (/tmp/libxtc-reports/04). The vLLM-compatible histograms stay in core/hist.
 *
 * A NULL handle (before davros_stats_init, or in the simulation build) makes
 * xtc_hist_record a no-op, so the record sites need no checks.
 */

#include <stddef.h>
#include <xtc_credit.h>
#include <xtc_stats.h>

typedef struct {
    xtc_hist_t *step;       /* davros_device_step_seconds */
    xtc_hist_t *handoff;    /* davros_device_handoff_seconds */
    xtc_hist_t *pool_wait;  /* davros_blocking_pool_wait_seconds */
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
 * XTC_E_AGAIN (the route answers 503). The time until a pool thread starts
 * fn goes into davros_stats.pool_wait. Off a proc fn runs inline. Same
 * returns as xtc_blocking_run. */
#define DAVROS_POOL_WINDOW_DEFAULT 48
#define DAVROS_POOL_CREDIT_WAIT_NS (10LL * 1000 * 1000 * 1000)
int  davros_blocking_run(int (*fn)(void *), void *arg, int *out_result);

/* The window's state for /metrics: calls in flight now, the most at once,
 * and the window size (all 0 before davros_stats_init). */
void davros_pool_credit(unsigned *in_flight, unsigned *peak, unsigned *window);

/* Appends the libxtc-registry lines (every "davros_" xtc_hist) to buf at
 * *len, cap bytes in all. Returns 0, or -1 when buf filled up (still
 * NUL-terminated). */
int  davros_stats_render(char *buf, size_t cap, size_t *len);

#endif /* DAVROS_RUNTIME_RT_STATS_H */
