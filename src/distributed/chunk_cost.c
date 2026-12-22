/*
 * distributed/chunk_cost.c — see distributed/chunk_cost.h.
 */
#include "distributed/chunk_cost.h"

#include <stdlib.h>

void chunk_cost_add(ChunkCost *c, int k, double t) {
    if (k < 1 || !(t >= 0.0)) return;
    /* Step 1: the slope against the held point furthest from k in rows,
     * the newest of equals (walking from the newest back). Rows that differ
     * by less than a quarter of the larger count (8 and 9) give a slope that
     * is mostly timing noise: those keep the slope held. */
    int best = -1, dist = 0;
    for (int i = 0; i < c->n; i++) {
        const int j = (c->head - 1 - i + 2 * CHUNK_COST_POINTS) % CHUNK_COST_POINTS;
        const int d = abs(c->k[j] - k);
        if (d > dist) {
            dist = d;
            best = j;
        }
    }
    if (best >= 0 && 4 * dist >= (k > c->k[best] ? k : c->k[best])) {
        const double s = (t - c->t[best]) / (double)(k - c->k[best]);
        /* A slope from two close counts is mostly the noise of two times:
         * one chunk that ran fast read a slope near 0, and the next chunk,
         * sized by it, took twice the cap (sizes 9, 25, 7). So a point
         * lowers a held slope at most to half; a host that really sped up
         * gets there in a few chunks. A rising slope (smaller chunks) and
         * the first one are taken whole: before a slope, t / k counts the
         * weight pass in every row. */
        if (s > 0.0) c->r = s < c->r / 2.0 ? c->r / 2.0 : s;
    }
    /* Step 2: the point itself, over the oldest when the ring is full. */
    c->k[c->head] = k;
    c->t[c->head] = t;
    c->head = (c->head + 1) % CHUNK_COST_POINTS;
    if (c->n < CHUNK_COST_POINTS) c->n++;
}

int chunk_cost_fit(const ChunkCost *c, ChunkFit *f) {
    if (c->n == 0) return 0;
    const int j = (c->head - 1 + CHUNK_COST_POINTS) % CHUNK_COST_POINTS;
    const double k = (double)c->k[j], t = c->t[j];
    f->r = c->r;
    f->w = t - k * c->r;
    if (c->r <= 0.0 || f->w < 0.0) {
        f->w = 0.0;
        f->r = t / k;
    }
    return 1;
}

/* One side's rows after a chunk of k (chunk_cost_next). */
static int side_rows(const ChunkFit *f, int k, int max_rows) {
    double frame = 2.0 * f->w < CHUNK_CAP_S ? 2.0 * f->w : CHUNK_CAP_S;
    if (frame < CHUNK_BUDGET_S) frame = CHUNK_BUDGET_S;
    double extra = frame - f->w;
    if (extra < CHUNK_BUDGET_S / 4.0) extra = CHUNK_BUDGET_S / 4.0;
    double want = f->r > 0.0 ? extra / f->r : (double)max_rows;
    if (want > (double)CHUNK_GROWTH * k) want = (double)CHUNK_GROWTH * k;
    return want < 1.0 ? 1 : want > (double)max_rows ? max_rows : (int)want;
}

/* The seconds of c's newest chunk (0 when it holds none). */
static double newest_t(const ChunkCost *c) {
    return c->n ? c->t[(c->head - 1 + CHUNK_COST_POINTS) % CHUNK_COST_POINTS] : 0.0;
}

/* Whether another chunk of k rows would leave c's slope where it is: c's
 * newest chunk had k rows, and c has no slope yet, or k is under the first
 * chunk's 4 rows with every held point at k. A slope read once stays good
 * while the sizes sit at the cap with equal counts; sizes this far down
 * mean the slope that put them there may be a slow chunk's, not the
 * host's (review w8-api8c-3 F11). */
static int side_stuck(const ChunkCost *c, int k) {
    if (c->n == 0 || c->k[(c->head - 1 + CHUNK_COST_POINTS) % CHUNK_COST_POINTS] != k) return 0;
    if (c->r <= 0.0) return 1;
    if (k >= 4 || c->n < CHUNK_COST_POINTS) return 0;
    for (int i = 0; i < c->n; i++)
        if (c->k[i] != k) return 0;
    return 1;
}

/* The seconds a chunk of more rows would take on c, from its newest
 * chunk of k: one marginal row per row added when c holds a slope, else
 * the newest time scaled (no slope tells a weight pass from rows). Scaling
 * always would count a weight-bound side's pass again per k rows, and a
 * one-row chunk of 3.75 s would never take two (review w8-api8c-4 F13). */
static double more_t(const ChunkCost *c, int k, int more) {
    const double t = newest_t(c);
    return c->r > 0.0 ? t + (more - k) * c->r : t * more / k;
}

int chunk_cost_next(const ChunkCost *lo, const ChunkCost *up, const ChunkCost *wk, int k,
                    int max_rows) {
    ChunkFit a = { 0.0, 0.0 }, b = { 0.0, 0.0 }, f;
    (void)chunk_cost_fit(lo, &a);
    (void)chunk_cost_fit(up, &b);
    const ChunkFit here = { a.w + b.w, a.r + b.r };
    const int here_rows = side_rows(&here, k, max_rows);
    const int wk_on = wk && chunk_cost_fit(wk, &f);
    const int there = wk_on ? side_rows(&f, k, max_rows) : max_rows;
    int rows = here_rows < there ? here_rows : there;
    /* The side that sets the size asks for k again and cannot read a slope
     * from it (on the coordinator, its lower or upper layers, whichever
     * took longer): take a third more rows, rounded up (the least the
     * slope's quarter rule reads against k), unless the slower host's
     * chunk of them would pass 1.5 caps (more_t; still under the worker's
     * 10 s TCP user timeout). */
    const double t_lo = newest_t(lo), t_up = newest_t(up);
    const int stuck = (here_rows == k && side_stuck(t_lo >= t_up ? lo : up, k)) ||
                      (wk_on && there == k && side_stuck(wk, k));
    const int more = k + (k + 2) / 3;
    const double t_here = more_t(lo, k, more) + more_t(up, k, more);
    const double t_there = wk_on ? more_t(wk, k, more) : 0.0;
    if (rows == k && stuck && (t_here > t_there ? t_here : t_there) <= 1.5 * CHUNK_CAP_S)
        rows = more < max_rows ? more : max_rows;
    return rows;
}
