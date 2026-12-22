/*
 * runtime/rt_stats.c — see runtime/rt_stats.h.
 */
#include "runtime/rt_stats.h"

#include <xtc.h>
#include <xtc_blocking.h>
#include <xtc_proc.h>

#include <stdlib.h>
#include <string.h>

DavrosStats davros_stats;

/* Step bounds in seconds: 0.5 ms to 10 s (a 135M model's decode step through
 * a large model's long prompt chunk). Hand-off and pool-wait bounds in ns,
 * 1 us to 1 s: either above a few ms means the device or pool thread was
 * busy. A device's idle gap between steps (engine overhead) in seconds:
 * 10 us to 100 ms. */
static const double STEP_BOUNDS[] = { 0.0005, 0.001, 0.0025, 0.005, 0.0075, 0.01, 0.025, 0.05,
                                      0.075, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0 };
static const double WAIT_BOUNDS_NS[] = { 1e3, 2.5e3, 5e3, 1e4, 2.5e4, 5e4, 1e5, 2.5e5, 5e5, 1e6,
                                         2.5e6, 5e6, 1e7, 2.5e7, 5e7, 1e8, 2.5e8, 5e8, 1e9 };
static const double GAP_BOUNDS[] = { 0.00001, 0.000025, 0.00005, 0.0001, 0.00025, 0.0005, 0.001,
                                       0.0025, 0.005, 0.01, 0.025, 0.05, 0.1 };
/* --isolate-engine's delivery delay: fine steps to 50 ms, so a delay that
 * waits out a 20 ms relay slice (libxtc before v2026.12.21, report 44)
 * shows as such. */
static const double DELIVERY_BOUNDS[] = { 0.00005, 0.0001, 0.00025, 0.0005, 0.001, 0.002, 0.003,
                                          0.005, 0.0075, 0.01, 0.0125, 0.015, 0.0175, 0.02, 0.0225,
                                          0.025, 0.03, 0.04, 0.05, 0.1 };
/* Rows per step: vLLM's iteration-token bounds (vllm:iteration_tokens_total)
 * plus 2 and 4, the batch sizes of a small --parallel. */
static const double ROW_BOUNDS[] = { 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192,
                                     16384 };
#define N_OF(a) ((int)(sizeof(a) / sizeof((a)[0])))

int davros_hist_create(const char *name, const char *help, const double *bounds, int n,
                       xtc_hist_t **out) {
    int rc = xtc_hist_create_bounds(name, bounds, n, out);
    if (rc != XTC_OK) {
        *out = NULL;
        return rc;
    }
    rc = xtc_metrics_set_help(*out, help);
    if (rc != XTC_OK) {
        xtc_hist_destroy(*out);
        *out = NULL;
    }
    return rc;
}

/* A histogram the record sites feed nanoseconds (xtc_hist_record), shown
 * in seconds. */
static int ns_hist_create(const char *name, const char *help, const double *bounds_ns, int n,
                          xtc_hist_t **out) {
    int rc = davros_hist_create(name, help, bounds_ns, n, out);
    return rc == XTC_OK ? xtc_hist_set_scale(*out, 1e-9) : rc;
}

int davros_stats_init(void) {
    if (davros_stats.step) return 0;
    int rc = davros_hist_create("davros_step_seconds",
        "Seconds per batched engine step (one forward pass over every running request), "
        "engine submit to completion.", STEP_BOUNDS, N_OF(STEP_BOUNDS), &davros_stats.step);
    if (rc == XTC_OK)
        rc = ns_hist_create("davros_device_handoff_seconds",
            "Seconds from the engine submitting a job to the device thread starting it.",
            WAIT_BOUNDS_NS, N_OF(WAIT_BOUNDS_NS), &davros_stats.handoff);
    if (rc == XTC_OK)
        rc = ns_hist_create("davros_blocking_pool_wait_seconds",
            "Seconds from a server proc's blocking-pool call to a pool thread starting it.",
            WAIT_BOUNDS_NS, N_OF(WAIT_BOUNDS_NS), &davros_stats.pool_wait);
    if (rc == XTC_OK)
        rc = davros_hist_create("davros_iteration_tokens",
            "Tokens (rows) per batched engine step: decode rows plus prompt chunks.",
            ROW_BOUNDS, N_OF(ROW_BOUNDS), &davros_stats.step_rows);
    if (rc == XTC_OK)
        rc = davros_hist_create("davros_device_idle_gap_seconds",
            "Per gap: seconds from the engine learning a step finished to the next submit, "
            "while requests waited or ran (the engine's scheduling latency; on the GPU "
            "fence path davros_gpu_step_gap_seconds is the device's idle time).",
            GAP_BOUNDS, N_OF(GAP_BOUNDS), &davros_stats.idle_gap);
    if (rc == XTC_OK)
        rc = davros_hist_create("davros_gpu_step_gap_seconds",
            "Per GPU step that followed another: seconds the GPU sat idle from the previous "
            "step's end to this one's start (GPU clock): fence wake-up, collect, sampling, "
            "planning, submit.", GAP_BOUNDS, N_OF(GAP_BOUNDS), &davros_stats.gpu_gap);
    if (rc == XTC_OK)
        rc = davros_hist_create("davros_engine_delivery_seconds",
            "--isolate-engine: per frame of tokens, seconds from the engine process sending it "
            "to the server reading it (one monotonic clock).", DELIVERY_BOUNDS,
            N_OF(DELIVERY_BOUNDS), &davros_stats.delivery);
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
    xtc_hist_destroy(davros_stats.step_rows);
    xtc_hist_destroy(davros_stats.idle_gap);
    xtc_hist_destroy(davros_stats.gpu_gap);
    xtc_hist_destroy(davros_stats.delivery);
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

typedef struct { char *buf; size_t cap; size_t *len; } Out;

/* xtc_metrics_write_prometheus's sink: the page in one piece, no lock held. */
static int append_page(const char *page, size_t n, void *user) {
    Out *o = (Out *)user;
    if (n >= o->cap - *o->len) return -1;
    memcpy(o->buf + *o->len, page, n);
    *o->len += n;
    o->buf[*o->len] = '\0';
    return 0;
}

int davros_stats_render(char *buf, size_t cap, size_t *len) {
    if (!buf || !len || *len >= cap) return -1;
    Out o = { buf, cap, len };
    return xtc_metrics_write_prometheus(append_page, &o) < 0 ? -1 : 0;
}
