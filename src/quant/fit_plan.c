/*
 * quant/fit_plan.c: see quant/fit_plan.h.  fit_knapsack() follows
 * LookAtMyQuant's compiler.py knapsack() (MIT, Copyright (c) 2026 Shin Megami
 * Boson; see NOTICE) step for step, in double precision like its numpy
 * arrays, so tests/test_fit_plan.c can require the same choice.
 */
#include "quant/fit_plan.h"

#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* The cheapest option's cost of each group, summed into *lo_sum. */
static int group_floors(const FitGroup *g, int n, double *lo, double *lo_sum) {
    *lo_sum = 0;
    for (int i = 0; i < n; i++) {
        if (g[i].n_opt < 1 || g[i].n_opt > FIT_MAX_OPTIONS || !g[i].opt) return -1;
        lo[i] = g[i].opt[0].cost;
        for (int o = 1; o < g[i].n_opt; o++)
            if (g[i].opt[o].cost < lo[i]) lo[i] = g[i].opt[o].cost;
        *lo_sum += lo[i];
    }
    return 0;
}

/* One group's pass: next[c] is the least loss of the groups so far with
 * this group at some option, at most c steps used; pick[c] that option. */
static void relax(const FitGroup *g, const int *steps, const double *dp, double *next,
                  unsigned char *pick, int cells) {
    for (int c = 0; c <= cells; c++) next[c] = INFINITY;
    memset(pick, 0, (size_t)cells + 1);
    for (int o = 0; o < g->n_opt; o++) {
        int w = steps[o];
        if (w > cells) continue;
        double v = g->opt[o].loss;
        for (int c = w; c <= cells; c++) {
            double cand = dp[c - w] + v;
            if (cand < next[c]) {
                next[c] = cand;
                pick[c] = (unsigned char)o;
            }
        }
    }
}

int fit_knapsack(const FitGroup *groups, int n, double budget, int cells, int *choice,
                 double *short_by) {
    if (n < 0 || cells < 1 || !choice || (n > 0 && !groups)) return -2;
    if (n == 0) return 0;
    double *lo = malloc(sizeof(double) * (size_t)n), lo_sum;
    if (!lo) return -2;
    if (group_floors(groups, n, lo, &lo_sum) != 0) {
        free(lo);
        return -2;
    }
    double room = budget - lo_sum;
    if (room < 0) {
        if (short_by) *short_by = -room;
        free(lo);
        return -1;
    }
    double unit = room > 0 ? room / cells : 1.0;
    int *steps = malloc(sizeof(int) * (size_t)n * FIT_MAX_OPTIONS);
    double *dp = calloc((size_t)cells + 1, sizeof(double));
    double *next = malloc(sizeof(double) * ((size_t)cells + 1));
    unsigned char *pick = malloc((size_t)n * ((size_t)cells + 1));
    int rc = -2;
    if (!steps || !dp || !next || !pick) goto done;
    /* Step sizes, rounded up (less a hair, as the original) and capped
     * past cells so an option too dear for the whole room is skipped. */
    for (int i = 0; i < n; i++)
        for (int o = 0; o < groups[i].n_opt; o++) {
            double s = ceil((groups[i].opt[o].cost - lo[i]) / unit - 1e-9);
            steps[i * FIT_MAX_OPTIONS + o] = s > cells ? cells + 1 : (int)s;
        }
    for (int i = 0; i < n; i++) {
        unsigned char *pi = pick + (size_t)i * ((size_t)cells + 1);
        relax(&groups[i], steps + i * FIT_MAX_OPTIONS, dp, next, pi, cells);
        double *t = dp;
        dp = next;
        next = t;
    }
    /* Walk back from the full room. */
    int c = cells;
    for (int i = n - 1; i >= 0; i--) {
        int o = pick[(size_t)i * ((size_t)cells + 1) + (size_t)c];
        choice[i] = o;
        c -= steps[i * FIT_MAX_OPTIONS + o];
    }
    rc = 0;
done:
    free(lo);
    free(steps);
    free(dp);
    free(next);
    free(pick);
    return rc;
}
