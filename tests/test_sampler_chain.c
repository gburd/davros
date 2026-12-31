/*
 * tests/test_sampler_chain.c — configurable sampling pipeline.
 */
#include "test_harness.h"
#include "hostile_order.h"
#include "sampling/sampler_chain.h"
#include "sampling/logprob.h"
#include "sampling/sampling.h"
#include "sampling/rng.h"
#include "math/simd_dispatch.h"
#include <math.h>

#define V 16

static void fill(float *l) { for (int i = 0; i < V; i++) l[i] = (float)i * 0.1f; }

static void test_defaults_neutral(void) {
    SamplerSettings ss;
    sampler_settings_default(&ss);
    TEST_ASSERT_FLOAT_EQ(ss.temperature, 1.0f, 1e-6, "temp 1");
    TEST_ASSERT_FLOAT_EQ(ss.top_p, 1.0f, 1e-6, "top_p 1");
    TEST_ASSERT_EQ(ss.top_k, 0, "top_k off");
    TEST_ASSERT(!sampler_penalties_active(&ss), "penalties off by default");
}

static void test_sanitize(void) {
    SamplerSettings ss;
    sampler_settings_default(&ss);
    ss.temperature = -1; ss.top_p = 3; ss.top_k = -5; ss.min_p = 2;
    ss.repetition_penalty = 0; ss.presence_penalty = 9; ss.frequency_penalty = NAN;
    ss.penalty_last_n = -9;
    sampler_settings_sanitize(&ss);
    TEST_ASSERT_FLOAT_EQ(ss.temperature, 0.0f, 1e-6, "temp clamped");
    TEST_ASSERT_FLOAT_EQ(ss.top_p, 1.0f, 1e-6, "top_p reset");
    TEST_ASSERT_EQ(ss.top_k, 0, "top_k clamped");
    TEST_ASSERT_FLOAT_EQ(ss.min_p, 0.0f, 1e-6, "min_p reset");
    TEST_ASSERT_FLOAT_EQ(ss.repetition_penalty, 1.0f, 1e-6, "rep reset");
    TEST_ASSERT_FLOAT_EQ(ss.presence_penalty, 0.0f, 1e-6, "presence reset");
    TEST_ASSERT_FLOAT_EQ(ss.frequency_penalty, 0.0f, 1e-6, "freq reset");
    TEST_ASSERT_EQ(ss.penalty_last_n, -1, "last_n clamped");
}

static void test_greedy_matches_argmax(void) {
    SamplerSettings ss;
    sampler_settings_default(&ss);
    ss.temperature = 0.0f;
    float l[V]; fill(l);
    unsigned long long rng = 1;
    TEST_ASSERT_EQ(sampler_chain_sample(l, V, &ss, NULL, 0, NULL, -1, &rng), V - 1, "greedy = argmax");
}

/* Default settings must reproduce the legacy temperature+top-p path exactly. */
static void test_bit_identical_to_legacy(void) {
    SamplerSettings ss;
    sampler_settings_default(&ss);
    ss.temperature = 0.7f; ss.top_p = 0.9f;
    for (int seed = 1; seed < 50; seed++) {
        float a[V], b[V]; fill(a); fill(b);
        unsigned long long r1 = (unsigned long long)seed, r2 = r1;
        int x = sampler_chain_sample(a, V, &ss, NULL, 0, NULL, -1, &r1);
        apply_temperature(b, V, 0.7f);
        int y = sample_top_p(b, V, 0.9f, &r2);
        if (x != y) { TEST_ASSERT(0, "diverged from legacy path"); return; }
    }
    TEST_ASSERT(1, "identical to legacy temperature+top-p");
}

static void test_top_k_restricts(void) {
    SamplerSettings ss;
    sampler_settings_default(&ss);
    ss.temperature = 5.0f; ss.top_k = 2;
    unsigned long long rng = 3;
    int ok = 1;
    for (int t = 0; t < 200; t++) {
        float l[V]; fill(l);
        int x = sampler_chain_sample(l, V, &ss, NULL, 0, NULL, -1, &rng);
        if (x < V - 2) ok = 0;
    }
    TEST_ASSERT(ok, "top_k=2 only samples the two best tokens");
}

static void test_min_p_restricts(void) {
    float l[V];
    for (int i = 0; i < V; i++) l[i] = 0.0f;
    l[3] = 10.0f; /* dominant */
    sampler_apply_truncation(l, V, 0, 0.5f, 1.0f);
    int kept = 0;
    for (int i = 0; i < V; i++) kept += isfinite(l[i]);
    TEST_ASSERT_EQ(kept, 1, "min_p keeps only tokens near the max");
}

static void test_penalties(void) {
    SamplerSettings ss;
    sampler_settings_default(&ss);
    ss.repetition_penalty = 2.0f;
    ss.frequency_penalty = 0.5f;
    ss.presence_penalty = 0.25f;
    float l[V]; fill(l);
    l[4] = 2.0f; l[5] = -2.0f;
    int hist[] = {4, 4, 5, 9, 4};
    sampler_apply_penalties(l, V, &ss, hist, 5);
    /* token 4: 2.0/2 - 0.5*3 - 0.25 = -0.75 ; token 5: -2*2 - 0.5 - 0.25 = -4.75 */
    TEST_ASSERT_FLOAT_EQ(l[4], -0.75f, 1e-5, "positive logit penalised");
    TEST_ASSERT_FLOAT_EQ(l[5], -4.75f, 1e-5, "negative logit penalised");
    TEST_ASSERT_FLOAT_EQ(l[0], 0.0f, 1e-6, "unseen token untouched");

    /* window: last_n = 1 only sees the final '4' */
    float m[V]; fill(m); m[9] = 1.0f;
    ss.penalty_last_n = 1;
    sampler_apply_penalties(m, V, &ss, hist, 5);
    TEST_ASSERT_FLOAT_EQ(m[9], 1.0f, 1e-6, "outside window untouched");
}

/* The penalties count each token of the history whatever its order, and the
 * order that makes Microsoft's qsort() quadratic is no slower. */
static void test_penalties_hostile_history(void) {
    enum { N = 32768 };
    int *hist = (int *)malloc(N * sizeof(int));
    float *l = (float *)calloc(N, sizeof(float));
    SamplerSettings ss;
    sampler_settings_default(&ss);
    ss.frequency_penalty = 1.0f;
    ss.penalty_last_n = -1;
    hostile_order(hist, N);
    clock_t t0 = clock();
    for (int i = 0; i < 8; i++) sampler_apply_penalties(l, N, &ss, hist, N);
    const double hostile = cpu_since(t0) / 8;
    int once = 1;
    for (int i = 0; i < N; i++) once &= l[i] == -8.0f;
    for (int i = 0; i < N; i++) hist[i] = (int)((long long)i * 7919 % N);
    t0 = clock();
    for (int i = 0; i < 8; i++) sampler_apply_penalties(l, N, &ss, hist, N);
    const double mixed = cpu_since(t0) / 8;
    printf("    penalties over %d tokens: hostile order %.4f s, mixed %.4f s\n", N, hostile, mixed);
    TEST_ASSERT(once, "each token of the history is penalised once");
    TEST_ASSERT(hostile <= 10.0 * mixed + 0.05,
                "the order of the history does not make a step slow");
    free(hist);
    free(l);
}

static void test_seed_reproducible(void) {
    SamplerSettings ss;
    sampler_settings_default(&ss);
    ss.temperature = 1.0f;
    unsigned long long r1, r2;
    rng_seed(&r1, 42); rng_seed(&r2, 42);
    int same = 1;
    for (int t = 0; t < 100; t++) {
        float a[V], b[V]; fill(a); fill(b);
        if (sampler_chain_sample(a, V, &ss, NULL, 0, NULL, -1, &r1) !=
            sampler_chain_sample(b, V, &ss, NULL, 0, NULL, -1, &r2)) same = 0;
    }
    TEST_ASSERT(same, "same seed -> same samples");
}

static void test_logsumexp(void) {
    float l[3] = {0.0f, 0.0f, 0.0f};
    TEST_ASSERT(fabs(logprob_logsumexp(l, 3) - log(3.0)) < 1e-9, "lse of zeros = ln n");
    float big[2] = {1000.0f, 1000.0f};
    TEST_ASSERT(fabs(logprob_logsumexp(big, 2) - (1000.0 + log(2.0))) < 1e-6, "stable for large logits");
    TEST_ASSERT(isinf(logprob_logsumexp(l, 0)), "empty -> -inf");

    /* Qwen3.5's vocabulary (the largest davros loads), against a sum of
     * exp() in double: a peaked row and a flat one (the flat one is where
     * a float sum drifts most). Masked (-inf) entries add nothing. */
    enum { N = 248320 };
    static float row[N];
    unsigned long long st = 7;
    for (int shape = 0; shape < 2; shape++) {
        for (int i = 0; i < N; i++) {
            st = st * 6364136223846793005ULL + 1442695040888963407ULL;
            float u = (float)(st >> 40) / (float)(1ULL << 24);
            row[i] = shape == 0 ? 8.0f * u - 4.0f : 0.001f * u;
        }
        if (shape == 0) row[N / 3] = 30.0f;
        row[11] = -INFINITY;
        double mx = -INFINITY, s = 0.0;
        for (int i = 0; i < N; i++) if (row[i] > mx) mx = row[i];
        for (int i = 0; i < N; i++) s += exp((double)row[i] - mx);
        double got = logprob_logsumexp(row, N), want = mx + log(s);
        if (fabs(got - want) >= 1e-5) printf("    shape %d: %.9f vs %.9f\n", shape, got, want);
        TEST_ASSERT(fabs(got - want) < 1e-5, "248320 entries: within 1e-5 of the double sum");
    }
    float masked[5] = { 1.0f, -INFINITY, 2.0f, -INFINITY, -INFINITY };
    TEST_ASSERT(fabs(logprob_logsumexp(masked, 5) - log(exp(1.0) + exp(2.0))) < 1e-6, "masked entries add nothing");
    float none[2] = { -INFINITY, -INFINITY };
    TEST_ASSERT(isinf(logprob_logsumexp(none, 2)) && logprob_logsumexp(none, 2) < 0, "all masked -> -inf");
    row[N - 5] = NAN;   /* past the 16-lane blocks' first lanes, as a broken model gives it */
    TEST_ASSERT(isnan(logprob_logsumexp(row, N)), "a NaN logit -> NaN");
}

/* Partial top-k: descending order, ties to the lower id, k clamped. */
static void test_logprob_top_k(void) {
    float l[8] = { 0.5f, 3.0f, -1.0f, 3.0f, 2.0f, -INFINITY, 0.5f, 9.0f };
    int ids[LOGPROB_TOP_MAX];
    int n = logprob_top_k(l, 8, 4, ids);
    TEST_ASSERT(n == 4 && ids[0] == 7 && ids[1] == 1 && ids[2] == 3 && ids[3] == 4,
                "top 4 in order, tie 1 before 3");
    n = logprob_top_k(l, 8, 6, ids);
    TEST_ASSERT(n == 6 && ids[4] == 0 && ids[5] == 6, "equal 0.5s keep vocabulary order");
    TEST_ASSERT(logprob_top_k(l, 3, 20, ids) == 3, "k clamped to n");
    TEST_ASSERT(logprob_top_k(l, 8, 0, ids) == 0, "k 0");

    /* A row long enough for the 16-entry block skip, with many ties (values
     * on a coarse grid), a NaN and masked entries, against a selection by
     * repeated scans (largest value, lowest id first). */
    enum { N = 1003 };
    static float r[N];
    unsigned long long st = 3;
    for (int i = 0; i < N; i++) {
        st = st * 6364136223846793005ULL + 1442695040888963407ULL;
        r[i] = (float)((st >> 33) % 40) * 0.25f;
    }
    r[17] = NAN; r[400] = -INFINITY; r[999] = 12.0f; r[1001] = 12.0f;
    r[512] = NAN; r[513] = 11.0f;   /* a block that starts with a NaN */
    for (int k = 1; k <= LOGPROB_TOP_MAX; k++) {
        int got = logprob_top_k(r, N, k, ids), ok = got == k;
        unsigned char taken[N] = { 0 };
        for (int t = 0; ok && t < k; t++) {
            int best = -1;
            for (int i = 0; i < N; i++)
                if (!taken[i] && r[i] == r[i] && (best < 0 || r[i] > r[best])) best = i;
            taken[best] = 1;
            ok = ids[t] == best;
        }
        if (!ok) printf("    k=%d differs\n", k);
        TEST_ASSERT(ok, "1003 entries with ties and a NaN: same as repeated scans");
    }
}

int main(void) {
    tn_simd_init();
    printf("=== Sampler Chain Tests ===\n");
    RUN_TEST(test_defaults_neutral);
    RUN_TEST(test_sanitize);
    RUN_TEST(test_greedy_matches_argmax);
    RUN_TEST(test_bit_identical_to_legacy);
    RUN_TEST(test_top_k_restricts);
    RUN_TEST(test_min_p_restricts);
    RUN_TEST(test_penalties);
    RUN_TEST(test_penalties_hostile_history);
    RUN_TEST(test_seed_reproducible);
    RUN_TEST(test_logsumexp);
    RUN_TEST(test_logprob_top_k);
    TEST_SUMMARY();
}
