/*
 * engine/spec_ngram.c — see engine/spec_ngram.h.
 */
#include "engine/spec_ngram.h"

#include <string.h>

/* The start of the most recent occurrence of ctx's last m tokens that ends
 * before the suffix itself and has at least one token after it, or -1. */
static int last_match(const int *ctx, int n, int m) {
    const int *suf = ctx + n - m;
    for (int i = n - m - 1; i >= 0; i--)
        if (ctx[i] == suf[0] && memcmp(ctx + i, suf, (size_t)m * sizeof(int)) == 0) return i;
    return -1;
}

int spec_ngram_propose(const int *ctx, int n, int k, int *out) {
    if (!ctx || !out || k <= 0) return 0;
    for (int m = SPEC_NGRAM_MAX; m >= SPEC_NGRAM_MIN; m--) {
        if (n < m + 1) continue;
        int i = last_match(ctx, n, m);
        if (i < 0) continue;
        /* The continuation: what followed the match, up to the context's
         * end (it may run into the suffix itself, as a repeat does). */
        int from = i + m, got = n - from < k ? n - from : k;
        memcpy(out, ctx + from, (size_t)got * sizeof(int));
        return got;
    }
    return 0;
}
