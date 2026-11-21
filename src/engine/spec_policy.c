/*
 * engine/spec_policy.c — see engine/spec_policy.h.
 */
#include "engine/spec_policy.h"

#include <string.h>

/* The weight of a new step in its average, and how often a step explores
 * a depth next to the best. */
#define RATE_ALPHA 0.1
#define EXPLORE 32

void spec_policy_init(SpecPolicy *p) {
    memset(p, 0, sizeof(*p));
}

/* 1, 2, 3-4, 5-8, 9-16, 17-32, 33 and more. */
static int bucket(int n) {
    int b = 0;
    while (b < SPEC_POLICY_BUCKETS - 1 && (1 << b) < n) b++;
    return b;
}

int spec_policy_depth(SpecPolicy *p, int n, int k) {
    if (n <= 0 || k <= 0) return 0;
    if (k > SPEC_POLICY_MAX_DEPTH) k = SPEC_POLICY_MAX_DEPTH;
    const double *r = p->rate[bucket(n)];
    int best = 0;
    for (int d = 0; d <= k; d++) {
        if (r[d] <= 0) return d;   /* not tried yet */
        if (r[d] > r[best]) best = d;
    }
    if (++p->steps % EXPLORE == 0) {
        /* Alternate between the depth below and the one above. */
        int up = (p->steps / EXPLORE) & 1;
        if (up && best < k) return best + 1;
        if (!up && best > 0) return best - 1;
    }
    return best;
}

void spec_policy_step(SpecPolicy *p, int n, int d, int tokens, double secs) {
    if (n <= 0 || d < 0 || d > SPEC_POLICY_MAX_DEPTH || tokens <= 0 || !(secs > 0)) return;
    double *r = &p->rate[bucket(n)][d], v = tokens / secs;
    *r = *r > 0 ? *r + RATE_ALPHA * (v - *r) : v;
}
