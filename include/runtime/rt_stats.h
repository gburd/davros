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
#include <xtc_stats.h>

typedef struct {
    xtc_hist_t *step;       /* davros_device_step_seconds */
    xtc_hist_t *handoff;    /* davros_device_handoff_seconds */
    xtc_hist_t *pool_wait;  /* davros_blocking_pool_wait_seconds */
} DavrosStats;

extern DavrosStats davros_stats;

/* Creates the histograms once (davros_rt_init calls it). 0, or an XTC_E_* code. */
int  davros_stats_init(void);
void davros_stats_fini(void);

/* xtc_blocking_run, with the time until a pool thread starts fn recorded in
 * davros_stats.pool_wait (only when called from a proc). Same returns. */
int  davros_blocking_run(int (*fn)(void *), void *arg, int *out_result);

/* Appends the libxtc-registry lines (every "davros_" xtc_hist) to buf at
 * *len, cap bytes in all. Returns 0, or -1 when buf filled up (still
 * NUL-terminated). */
int  davros_stats_render(char *buf, size_t cap, size_t *len);

#endif /* DAVROS_RUNTIME_RT_STATS_H */
