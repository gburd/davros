#ifndef DAVROS_CORE_HIST_H
#define DAVROS_CORE_HIST_H

/*
 * core/hist — a fixed-bucket histogram for Prometheus exposition
 * (2026-11-10, ROADMAP Stage 2.4 serving metrics).
 *
 * Prometheus histograms need cumulative bucket counts, a sum and a count;
 * libxtc's xtc_hist answers quantiles over log-linear buckets but exposes
 * neither, so davros keeps this small one. Buckets are the caller's upper
 * bounds (ascending, at most HIST_MAX_BOUNDS), chosen to match vLLM's so
 * dashboards transfer. Recording is lock-free (relaxed atomics) and may run
 * on any thread; rendering reads without locking, so one scrape can see a
 * count and sum a few observations apart, as with any Prometheus client.
 */

#include <stdatomic.h>
#include <stddef.h>

#define HIST_MAX_BOUNDS 32

typedef struct {
    const double *bounds;          /* upper bounds, ascending; +Inf is implicit */
    int           n_bounds;
    atomic_llong  counts[HIST_MAX_BOUNDS + 1];   /* per bucket (not cumulative); last = +Inf */
    atomic_llong  count;
    atomic_llong  sum_micro;       /* sum of observations x 1e6, for fractional values */
} Hist;

/* bounds must outlive the histogram (static arrays). n_bounds is clamped to
 * HIST_MAX_BOUNDS. */
void hist_init(Hist *h, const double *bounds, int n_bounds);

/* One observation (seconds, tokens, ...). Negative or NaN values count as 0. */
void hist_observe(Hist *h, double v);

/* Appends "# HELP", "# TYPE <name> histogram", the cumulative
 * <name>_bucket{le="..."} lines, <name>_sum and <name>_count to buf at
 * offset *len (cap bytes in total). Stops cleanly when buf is full.
 * Returns 0, or -1 if the output was truncated. */
int hist_render(const Hist *h, const char *name, const char *help, char *buf, size_t cap,
                size_t *len);

/* Bucket sets used by the server (seconds or tokens). */
extern const double HIST_BOUNDS_TTFT[];
extern const int    HIST_N_TTFT;
extern const double HIST_BOUNDS_ITL[];
extern const int    HIST_N_ITL;
extern const double HIST_BOUNDS_E2E[];
extern const int    HIST_N_E2E;
extern const double HIST_BOUNDS_STEP[];
extern const int    HIST_N_STEP;
extern const double HIST_BOUNDS_GAP[];
extern const int    HIST_N_GAP;
extern const double HIST_BOUNDS_TOKENS[];
extern const int    HIST_N_TOKENS;

#endif /* DAVROS_CORE_HIST_H */
