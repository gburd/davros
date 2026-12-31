/*
 * core/sort.h — a sort whose cost its input's order cannot raise.
 */
#ifndef DAVROS_CORE_SORT_H
#define DAVROS_CORE_SORT_H

#include <stddef.h>

/* Sorts n elements of `size` bytes as qsort() does, in at most
 * n * (log2(n) + 2) compares and keeping the order of equal elements. For
 * anything a request can order: the C library's qsort() may be quadratic
 * (Microsoft's is). Out of memory for its copy of the elements it calls
 * qsort(). cmp also gets elements of that copy, which is aligned to 8
 * bytes: no element may need more. */
void tn_sort(void *base, size_t n, size_t size, int (*cmp)(const void *, const void *));

#endif /* DAVROS_CORE_SORT_H */
