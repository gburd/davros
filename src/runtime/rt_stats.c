/*
 * runtime/rt_stats.c — see runtime/rt_stats.h.
 */
#include "runtime/rt_stats.h"

#include <xtc.h>
#include <xtc_blocking.h>
#include <xtc_proc.h>

#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

DavrosStats davros_stats;

/* The registry keeps no help text (/tmp/libxtc-reports/04): it lives here. */
static const char *const g_help[][2] = {
    { "davros_device_step_seconds", "one batched engine step, engine submit to completion" },
    { "davros_device_handoff_seconds", "engine submit to the device thread starting the job" },
    { "davros_blocking_pool_wait_seconds", "a server proc's blocking-pool call to a pool thread starting it" },
};

int davros_stats_init(void) {
    if (davros_stats.step) return 0;
    int rc = xtc_hist_create(g_help[0][0], &davros_stats.step);
    if (rc == XTC_OK) rc = xtc_hist_create(g_help[1][0], &davros_stats.handoff);
    if (rc == XTC_OK) rc = xtc_hist_create(g_help[2][0], &davros_stats.pool_wait);
    if (rc == XTC_OK) {
        const char *w = getenv("DAVROS_POOL_WINDOW");
        int n = w && atoi(w) > 0 ? atoi(w) : DAVROS_POOL_WINDOW_DEFAULT;
        rc = xtc_credit_create((unsigned)n, &davros_stats.pool_credit);
    }
    if (rc != XTC_OK) davros_stats_fini();
    return rc;
}

void davros_stats_fini(void) {
    xtc_hist_destroy(davros_stats.step);
    xtc_hist_destroy(davros_stats.handoff);
    xtc_hist_destroy(davros_stats.pool_wait);
    if (davros_stats.pool_credit) xtc_credit_destroy(davros_stats.pool_credit);
    memset(&davros_stats, 0, sizeof(davros_stats));
}

typedef struct { int (*fn)(void *); void *arg; int64_t t0; int *out; int rc; } PoolHop;

static int pool_hop(void *p) {
    PoolHop *h = (PoolHop *)p;
    xtc_hist_record(davros_stats.pool_wait, xtc_clock_mono() - h->t0);
    return h->fn(h->arg);
}

/* xtc_bracket's three steps: the credit is taken masked and given back on
 * every exit of the call, including a kill of the proc (its scope runs the
 * release), so the window cannot leak credits. */
static int credit_take(void **res, void *ud) {
    (void)ud;
    int rc = xtc_credit_acquire(davros_stats.pool_credit, DAVROS_POOL_CREDIT_WAIT_NS);
    *res = davros_stats.pool_credit;
    return rc;
}

static int credit_use(void *res, void *ud) {
    (void)res;
    PoolHop *h = (PoolHop *)ud;
    h->t0 = xtc_clock_mono();
    h->rc = xtc_blocking_run(pool_hop, h, h->out);
    return h->rc;
}

static void credit_give(void *res, void *ud) {
    (void)ud;
    (void)xtc_credit_release((xtc_credit_t *)res);
}

int davros_blocking_run(int (*fn)(void *), void *arg, int *out_result) {
    if (!fn || xtc_pid_is_none(xtc_self()))   /* runs inline: nothing waits */
        return xtc_blocking_run(fn, arg, out_result);
    PoolHop h = { fn, arg, 0, out_result, XTC_OK };
    if (!davros_stats.pool_credit) {          /* no window (the simulation build) */
        h.t0 = xtc_clock_mono();
        return xtc_blocking_run(pool_hop, &h, out_result);
    }
    return xtc_bracket(credit_take, credit_use, credit_give, &h);
}

void davros_pool_credit(unsigned *in_flight, unsigned *peak, unsigned *window) {
    xtc_credit_t *c = davros_stats.pool_credit;
    *in_flight = c ? xtc_credit_in_flight(c) : 0;
    *peak = c ? xtc_credit_peak(c) : 0;
    *window = c ? xtc_credit_window(c) : 0;
}

typedef struct { char *buf; size_t cap; size_t *len; int full; } Out;

static void out(Out *o, const char *fmt, ...) {
    if (o->full) return;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(o->buf + *o->len, o->cap - *o->len, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= o->cap - *o->len) {
        o->buf[*o->len] = '\0';
        o->full = 1;
        return;
    }
    *o->len += (size_t)n;
}

static int render_one(const char *name, xtc_metric_kind_t kind, const void *handle, void *user) {
    Out *o = (Out *)user;
    if (kind != XTC_METRIC_HIST || strncmp(name, "davros_", 7) != 0) return 0;
    const char *what = name;
    for (size_t i = 0; i < sizeof(g_help) / sizeof(g_help[0]); i++)
        if (strcmp(g_help[i][0], name) == 0) what = g_help[i][1];
    const xtc_hist_t *h = (const xtc_hist_t *)handle;
    out(o, "# HELP %s_p50 Seconds, median: %s (libxtc xtc_hist; at most 1/16 above the true value).\n"
           "# TYPE %s_p50 gauge\n%s_p50 %.9g\n"
           "# HELP %s_p99 Seconds, 99th percentile: %s.\n"
           "# TYPE %s_p99 gauge\n%s_p99 %.9g\n"
           "# HELP %s_max Seconds, longest: %s.\n"
           "# TYPE %s_max gauge\n%s_max %.9g\n"
           "# HELP %s_samples_total Observations of %s.\n"
           "# TYPE %s_samples_total counter\n%s_samples_total %llu\n",
        name, what, name, name, (double)xtc_hist_quantile(h, 0.50) / 1e9,
        name, what, name, name, (double)xtc_hist_quantile(h, 0.99) / 1e9,
        name, what, name, name, (double)xtc_hist_max(h) / 1e9,
        name, name, name, name, (unsigned long long)xtc_hist_count(h));
    return o->full;   /* nonzero stops the walk */
}

int davros_stats_render(char *buf, size_t cap, size_t *len) {
    if (!buf || !len || *len >= cap) return -1;
    Out o = { buf, cap, len, 0 };
    if (xtc_metrics_iterate(render_one, &o) < 0) return -1;
    return o.full ? -1 : 0;
}
