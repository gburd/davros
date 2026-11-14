/*
 * core/hist.c — see core/hist.h.
 */
#include "core/hist.h"

#include <math.h>
#include <stdarg.h>
#include <stdio.h>

/* vLLM's bucket sets (vllm/v1/metrics/loggers.py), extended downward where a
 * CPU engine on small models reaches below vLLM's first bucket. */
const double HIST_BOUNDS_TTFT[] = { 0.001, 0.005, 0.01, 0.02, 0.04, 0.06, 0.08, 0.1, 0.25, 0.5, 0.75,
                                    1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0, 160.0, 640.0, 2560.0 };
const int    HIST_N_TTFT = (int)(sizeof(HIST_BOUNDS_TTFT) / sizeof(HIST_BOUNDS_TTFT[0]));
const double HIST_BOUNDS_ITL[] = { 0.001, 0.0025, 0.005, 0.0075, 0.01, 0.025, 0.05, 0.075, 0.1, 0.15,
                                   0.2, 0.3, 0.4, 0.5, 0.75, 1.0, 2.5, 5.0, 7.5, 10.0, 20.0, 40.0, 80.0 };
const int    HIST_N_ITL = (int)(sizeof(HIST_BOUNDS_ITL) / sizeof(HIST_BOUNDS_ITL[0]));
const double HIST_BOUNDS_E2E[] = { 0.1, 0.3, 0.5, 0.8, 1.0, 1.5, 2.0, 2.5, 5.0, 10.0, 15.0, 20.0, 30.0,
                                   40.0, 50.0, 60.0, 120.0, 240.0, 480.0, 960.0, 1920.0, 7680.0 };
const int    HIST_N_E2E = (int)(sizeof(HIST_BOUNDS_E2E) / sizeof(HIST_BOUNDS_E2E[0]));
const double HIST_BOUNDS_STEP[] = { 0.0005, 0.001, 0.0025, 0.005, 0.0075, 0.01, 0.025, 0.05, 0.075, 0.1,
                                    0.25, 0.5, 1.0, 2.5, 5.0, 10.0 };
const int    HIST_N_STEP = (int)(sizeof(HIST_BOUNDS_STEP) / sizeof(HIST_BOUNDS_STEP[0]));
/* The device's idle gap between steps (engine overhead): 10 us .. 100 ms. */
const double HIST_BOUNDS_GAP[] = { 0.00001, 0.000025, 0.00005, 0.0001, 0.00025, 0.0005, 0.001,
                                   0.0025, 0.005, 0.01, 0.025, 0.05, 0.1 };
const int    HIST_N_GAP = (int)(sizeof(HIST_BOUNDS_GAP) / sizeof(HIST_BOUNDS_GAP[0]));
const double HIST_BOUNDS_TOKENS[] = { 1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192 };
const int    HIST_N_TOKENS = (int)(sizeof(HIST_BOUNDS_TOKENS) / sizeof(HIST_BOUNDS_TOKENS[0]));

void hist_init(Hist *h, const double *bounds, int n_bounds) {
    if (!h) return;
    if (n_bounds > HIST_MAX_BOUNDS) n_bounds = HIST_MAX_BOUNDS;
    if (n_bounds < 0) n_bounds = 0;
    h->bounds = bounds;
    h->n_bounds = n_bounds;
    for (int i = 0; i <= HIST_MAX_BOUNDS; i++) atomic_init(&h->counts[i], 0);
    atomic_init(&h->count, 0);
    atomic_init(&h->sum_micro, 0);
}

void hist_observe(Hist *h, double v) {
    if (!h || !h->bounds) return;
    if (!(v > 0.0)) v = 0.0;                       /* negative and NaN */
    int i = 0;
    while (i < h->n_bounds && v > h->bounds[i]) i++;   /* le="bound" holds v <= bound */
    atomic_fetch_add_explicit(&h->counts[i], 1, memory_order_relaxed);
    atomic_fetch_add_explicit(&h->count, 1, memory_order_relaxed);
    double micro = v * 1e6;
    if (micro > 9.0e15) micro = 9.0e15;             /* keep the sum in range */
    atomic_fetch_add_explicit(&h->sum_micro, (long long)llround(micro), memory_order_relaxed);
}

static int put(char *buf, size_t cap, size_t *len, const char *fmt, ...) {
    if (*len >= cap) return -1;
    va_list ap;
    va_start(ap, fmt);
    int n = vsnprintf(buf + *len, cap - *len, fmt, ap);
    va_end(ap);
    if (n < 0 || (size_t)n >= cap - *len) {
        buf[*len] = '\0';                           /* drop the partial line */
        *len = cap;
        return -1;
    }
    *len += (size_t)n;
    return 0;
}

int hist_render(const Hist *h, const char *name, const char *help, char *buf, size_t cap,
                size_t *len) {
    if (!h || !name || !buf || !len || cap == 0) return -1;
    if (put(buf, cap, len, "# HELP %s %s\n# TYPE %s histogram\n", name, help ? help : name, name)) return -1;
    long long cum = 0;
    for (int i = 0; i < h->n_bounds; i++) {
        cum += atomic_load_explicit(&h->counts[i], memory_order_relaxed);
        if (put(buf, cap, len, "%s_bucket{le=\"%g\"} %lld\n", name, h->bounds[i], cum)) return -1;
    }
    cum += atomic_load_explicit(&h->counts[h->n_bounds], memory_order_relaxed);
    long long count = atomic_load_explicit(&h->count, memory_order_relaxed);
    if (count < cum) count = cum;                   /* a concurrent observe: keep count >= +Inf */
    if (put(buf, cap, len, "%s_bucket{le=\"+Inf\"} %lld\n", name, count)) return -1;
    double sum = (double)atomic_load_explicit(&h->sum_micro, memory_order_relaxed) / 1e6;
    if (put(buf, cap, len, "%s_sum %.6f\n%s_count %lld\n", name, sum, name, count)) return -1;
    return 0;
}
