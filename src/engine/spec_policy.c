/*
 * engine/spec_policy.c — see engine/spec_policy.h.
 */
#include "engine/spec_policy.h"

#include <string.h>

/* A depth's average is the plain mean of its first RATE_MEAN_STEPS
 * steps, then a running one in which each new step weighs 1/RATE_MEAN_STEPS;
 * every EXPLORE-th step tries another depth. */
#define RATE_MEAN_STEPS 10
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
        /* In turn the depth below, the one above, and no drafts: depth 0's
         * first samples can come from a bucket's slow first steps, and a
         * walk one depth at a time from a better-looking best never gets
         * back to it. */
        switch ((p->steps / EXPLORE) % 3) {
        case 0: if (best > 0) return best - 1; break;
        case 1: if (best < k) return best + 1; break;
        default: return 0;
        }
    }
    return best;
}

void spec_policy_step(SpecPolicy *p, int n, int d, int tokens, double secs) {
    if (n <= 0 || d < 0 || d > SPEC_POLICY_MAX_DEPTH || tokens <= 0 || !(secs > 0)) return;
    const int b = bucket(n);
    double *r = &p->rate[b][d];
    unsigned *c = &p->samples[b][d];
    if (*c < RATE_MEAN_STEPS) (*c)++;
    *r += (tokens / secs - *r) / *c;
}
