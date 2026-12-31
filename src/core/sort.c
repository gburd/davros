/*
 * core/sort.c — see core/sort.h. A bottom-up merge sort.
 */
#include "core/sort.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Merges the sorted a[0 .. na) and b[0 .. nb), which follows it, to out. */
static inline void merge(char *out, const char *a, size_t na, const char *b, size_t nb,
                         size_t size, int (*cmp)(const void *, const void *)) {
    /* In order already, as the runs of a sorted input are. */
    if (nb == 0 || cmp(b - size, b) <= 0) {
        memcpy(out, a, (na + nb) * size);
        return;
    }
    while (na && nb) {
        const int left = cmp(a, b) <= 0;
        memcpy(out, left ? a : b, size);
        out += size;
        if (left) { a += size; na--; }
        else { b += size; nb--; }
    }
    memcpy(out, na ? a : b, (na + nb) * size);
}

/* Runs of this many elements are sorted by insertion before the merges. */
#define RUN 8

static inline void insertion_sort(char *base, size_t n, size_t size,
                                  int (*cmp)(const void *, const void *), char *held) {
    for (size_t i = 1; i < n; i++) {
        char *at = base + i * size;
        if (cmp(at - size, at) <= 0) continue;
        memcpy(held, at, size);
        do {
            memcpy(at, at - size, size);
            at -= size;
        } while (at > base && cmp(at - size, held) > 0);
        memcpy(at, held, size);
    }
}

/* Sorts base[0 .. n) with room for as many in tmp. */
static inline void merge_sort(char *base, char *tmp, size_t n, size_t size,
                              int (*cmp)(const void *, const void *)) {
    for (size_t i = 0; i < n; i += RUN)
        insertion_sort(base + i * size, n - i < RUN ? n - i : RUN, size, cmp, tmp);
    char *from = base, *to = tmp;
    for (size_t run = RUN; run < n; run = run > n / 2 ? n : run * 2) {
        for (size_t i = 0; i < n;) {
            const size_t na = n - i < run ? n - i : run, left = n - i - na;
            const size_t nb = left < run ? left : run;
            merge(to + i * size, from + i * size, na, from + (i + na) * size, nb, size, cmp);
            i += na + nb;
        }
        char *t = from;
        from = to;
        to = t;
    }
    if (from != base) memcpy(base, from, n * size);
}

void tn_sort(void *base, size_t n, size_t size, int (*cmp)(const void *, const void *)) {
    uint64_t small[128];   /* most inputs need no allocation */
    if (n < 2) return;
    char *tmp = n <= sizeof(small) / size ? (char *)small
              : n <= SIZE_MAX / size ? (char *)malloc(n * size) : NULL;
    if (!tmp) { qsort(base, n, size, cmp); return; }
    /* The usual sizes as constants: each element is then one move. */
    if (size == 4) merge_sort((char *)base, tmp, n, 4, cmp);
    else if (size == 8) merge_sort((char *)base, tmp, n, 8, cmp);
    else merge_sort((char *)base, tmp, n, size, cmp);
    if (tmp != (char *)small) free(tmp);
}
