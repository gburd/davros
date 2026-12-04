#ifndef DAVROS_DISTRIBUTED_CHUNK_COST_H
#define DAVROS_DISTRIBUTED_CHUNK_COST_H

/*
 * distributed/chunk_cost: how many prompt rows the next --remote-layers
 * chunk takes (dist_prefill.c), from what each host's chunks cost so far.
 *
 * A chunk of k rows costs a host about w + k * r seconds: w is one pass
 * over the host's layers' weights, which every chunk pays whatever its rows
 * (the cost that sending several rows a frame exists to share), r the
 * compute a row adds. dist_prefill keeps three sides' recent (k, t) points,
 * the coordinator's layers below the remote range and above it, and the
 * worker's flights; chunk_cost_next fits each side's line and sizes the
 * next chunk from them.
 *
 * NB: sizing by the average cost per row, t / k, settles at (budget - w) /
 * r rows: once w takes most of the budget it lands on one row and stays
 * there, which is one-row speed (review w8-api8c-3 F6, a one-thread 7B
 * coordinator: w 1.7-2.8 s against a 2 s budget).
 */

/* A frame aims at CHUNK_BUDGET_S of a side's time, or up to twice one pass
 * over the weights where that pass is most of the budget, never more than
 * CHUNK_CAP_S; and grows at most CHUNK_GROWTH times a chunk. The cap is half
 * the worker's 10 s TCP user timeout for an unread reply (the reply waits
 * while the coordinator runs the next chunk's lower layers), well inside
 * the --client-timeout both hosts allow for the next frame (30 s by
 * default). */
#define CHUNK_BUDGET_S 2.0
#define CHUNK_CAP_S    5.0
#define CHUNK_GROWTH   4

#define CHUNK_COST_POINTS 6

/* One side's recent chunks. Zero it to start. */
typedef struct {
    int    n;                      /* points held, at most CHUNK_COST_POINTS */
    int    head;                   /* where the next point goes */
    int    k[CHUNK_COST_POINTS];
    double t[CHUNK_COST_POINTS];   /* seconds */
    double r;                      /* the last slope measured (s a row), 0: none yet */
} ChunkCost;

/* The line through a side's points: t = w + k * r. */
typedef struct {
    double w, r;
} ChunkFit;

/* Records that a chunk of k rows took t seconds on this side (k >= 1,
 * t >= 0; others are dropped). The slope between the new point and the
 * held one furthest from it in rows (the newest of equals) becomes c->r
 * when the two counts differ by a quarter of the larger one or more and the
 * slope is above 0: a run of equal or near-equal chunks keeps the slope
 * seen before it. */
void chunk_cost_add(ChunkCost *c, int k, double t);

/* The fit at c's newest point (k, t): r = c->r and w = t - k * r, so a host
 * that slows or speeds up is followed from its newest chunk. Without a
 * slope yet, or when it would put w below 0, w = 0 and r = t / k (the cost
 * per row, as measured). Returns 0 when c holds no point, else 1. */
int chunk_cost_fit(const ChunkCost *c, ChunkFit *f);

/* The rows of the chunk after one of k rows. The coordinator's side is lo
 * and up together (both run on it between two frames), the worker's is far
 * (NULL or empty: not measured); for each, as many rows as make a frame of
 * max(CHUNK_BUDGET_S, min(2 w, CHUNK_CAP_S)) seconds, but at least a
 * quarter budget of rows beyond w. The slower side's count wins, at most
 * CHUNK_GROWTH * k, and 1 to max_rows. With a light w that is the budget.
 * When one pass over the weights takes most of the budget or more, rows
 * are cheap beside it, so the frame spends up to w again on them (two
 * rows' worth of time buys many rows) and stays under the cap. When the
 * side that sets the size would take k again without a way to read its
 * slope (none yet, or k under 4 rows with every held point at k), the next
 * chunk takes a third more rows, so a host whose first chunks ran slow is
 * measured again (review w8-api8c-3 F11). */
int chunk_cost_next(const ChunkCost *lo, const ChunkCost *up, const ChunkCost *far, int k,
                    int max_rows);

#endif /* DAVROS_DISTRIBUTED_CHUNK_COST_H */
