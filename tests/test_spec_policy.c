/*
 * tests/test_spec_policy.c — the draft-depth policy (engine/spec_policy.h)
 * and the prompt-lookup proposer (engine/spec_ngram.h).
 *
 * The policy is fed a simulated device: on a bandwidth-bound one (step
 * time nearly flat in rows) it must settle on the depth whose drafts are
 * kept, on a compute-bound one (time proportional to rows) and when no
 * draft is ever kept on none.
 */
#include "test_harness.h"
#include "engine/spec_ngram.h"
#include "engine/spec_policy.h"

/* Runs 400 decode steps of n requests on a device whose step takes
 * a + b * rows seconds, where each request but the last keeps its first
 * `kept` drafts (at most the depth) and the last keeps none. Returns the depth chosen most often over the last
 * 100 steps. */
static int simulate(double a, double b, int kept, int n, int k) {
    SpecPolicy p;
    spec_policy_init(&p);
    int count[SPEC_POLICY_MAX_DEPTH + 1] = { 0 };
    for (int step = 0; step < 400; step++) {
        int d = spec_policy_depth(&p, n, k);
        if (step >= 300) count[d]++;
        int keep = kept < d ? kept : d;
        spec_policy_step(&p, n, d, n + (n - 1) * keep, a + b * n * (1 + d));
    }
    int best = 0;
    for (int d = 1; d <= k; d++) if (count[d] > count[best]) best = d;
    return best;
}

static void test_policy(void) {
    TEST_ASSERT_EQ(simulate(0.030, 0.0005, 3, 2, 4), 3, "flat steps, 3 drafts kept: depth 3");
    TEST_ASSERT_EQ(simulate(0.001, 0.010, 3, 4, 4), 0, "steps proportional to rows: no drafts");
    TEST_ASSERT_EQ(simulate(0.030, 0.0005, 0, 2, 4), 0, "drafts never kept: no drafts");
    SpecPolicy p;
    spec_policy_init(&p);
    TEST_ASSERT_EQ(spec_policy_depth(&p, 4, 4), 0, "nothing measured: depth 0 first");
    spec_policy_step(&p, 4, 0, 4, 0.1);
    TEST_ASSERT_EQ(spec_policy_depth(&p, 4, 4), 1, "then the next depth not tried");
    TEST_ASSERT_EQ(spec_policy_depth(&p, 16, 4), 0, "another request count learns on its own");
    TEST_ASSERT_EQ(spec_policy_depth(&p, 4, 0), 0, "k 0: none");
}

/* A bucket's first steps are slow (the server is still warming up, or an
 * isolated engine's reply waits for a 20 ms slice), and those are the
 * steps that try depths 0, 1 and 2. On this device no draft pays (one row
 * of 8 keeps one draft), so the policy must get back to depth 0: by
 * re-trying it, and by letting the retry outweigh the slow first sample. */
static void test_slow_start(void) {
    SpecPolicy p;
    spec_policy_init(&p);
    int count[SPEC_POLICY_MAX_DEPTH + 1] = { 0 };
    for (int step = 0; step < 300; step++) {
        int d = spec_policy_depth(&p, 8, 5);
        if (step >= 250) count[d]++;
        double secs = 0.015 + 0.0004 * 8 * (1 + d) + (step < 3 ? 0.015 : 0);
        spec_policy_step(&p, 8, d, d > 0 ? 9 : 8, secs);
    }
    int best = 0;
    for (int d = 1; d <= 5; d++) if (count[d] > count[best]) best = d;
    TEST_ASSERT_EQ(best, 0, "slow first steps: back to no drafts");
}

static void test_ngram(void) {
    int out[8];
    const int ctx[] = { 5, 6, 7, 8, 9, 1, 2, 5, 6, 7 };
    TEST_ASSERT_EQ(spec_ngram_propose(ctx, 10, 4, out), 4, "suffix 5 6 7 seen before: 4 tokens");
    TEST_ASSERT(out[0] == 8 && out[1] == 9 && out[2] == 1 && out[3] == 2, "what followed it");
    const int rep[] = { 3, 4, 3, 4, 3, 4 };
    TEST_ASSERT_EQ(spec_ngram_propose(rep, 6, 3, out), 2, "a repeat runs to the context's end");
    TEST_ASSERT(out[0] == 3 && out[1] == 4, "the repeat continues");
    const int none[] = { 1, 2, 3, 4, 5 };
    TEST_ASSERT_EQ(spec_ngram_propose(none, 5, 4, out), 0, "no earlier occurrence: nothing");
    TEST_ASSERT_EQ(spec_ngram_propose(ctx, 2, 4, out), 0, "too short: nothing");
}

int main(void) {
    RUN_TEST(test_policy);
    RUN_TEST(test_slow_start);
    RUN_TEST(test_ngram);
    TEST_SUMMARY();
}
