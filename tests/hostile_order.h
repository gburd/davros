/*
 * hostile_order.h — the order of n elements that costs this C library's
 * qsort() the most (McIlroy, "A killer adversary for quicksort", 1999).
 * Microsoft's is quadratic, so a request that sends its elements in this
 * order must not reach it: tn_sort() (core/sort.h) sorts those.
 */
#ifndef DAVROS_HOSTILE_ORDER_H
#define DAVROS_HOSTILE_ORDER_H

#include <stdlib.h>
#include <time.h>

static struct { int *rank, gas, solid, cand; } g_hostile;

static int hostile_cmp(const void *a, const void *b) {
    const int x = *(const int *)a, y = *(const int *)b;
    int *r = g_hostile.rank;
    if (r[x] == g_hostile.gas && r[y] == g_hostile.gas)
        r[x == g_hostile.cand ? x : y] = g_hostile.solid++;
    if (r[x] == g_hostile.gas) g_hostile.cand = x;
    else if (r[y] == g_hostile.gas) g_hostile.cand = y;
    return (r[x] > r[y]) - (r[x] < r[y]);
}

/* Fills rank[0 .. n) with the ranks, 0 to n - 1, of the hostile order. */
static void hostile_order(int *rank, int n) {
    int *v = (int *)malloc((size_t)n * sizeof(int));
    g_hostile.rank = rank;
    g_hostile.gas = n - 1;
    g_hostile.solid = g_hostile.cand = 0;
    for (int i = 0; i < n; i++) { v[i] = i; rank[i] = n - 1; }
    qsort(v, (size_t)n, sizeof(int), hostile_cmp);
    free(v);
}

/* CPU seconds since t0. */
static double cpu_since(clock_t t0) { return (double)(clock() - t0) / CLOCKS_PER_SEC; }

#endif /* DAVROS_HOSTILE_ORDER_H */
