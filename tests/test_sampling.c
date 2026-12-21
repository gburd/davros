/**
 * test_sampling.c — Unit tests for Phase 7: Sampling & Text Generation
 *
 * Tests:
 *  1. RNG reproducibility and range
 *  2. Argmax sampler correctness
 *  3. Temperature scaling
 *  4. Top-p (nucleus) sampling
 *  5. Top-k sampling
 *  6. Sampling distribution properties
 */

#include "sampling/rng.h"
#include "sampling/sampling.h"
#include "test_harness.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ================================================================
 * TEST: RNG (Phase 7.5)
 * ================================================================ */

static void test_rng_seed_and_range(void) {
  unsigned long long state;
  rng_seed(&state, 42);

  /* Generate many values and check they are in [0, 1) */
  for (int i = 0; i < 1000; i++) {
    float v = rng_float(&state);
    TEST_ASSERT(v >= 0.0f, "rng_float >= 0");
    TEST_ASSERT(v < 1.0f, "rng_float < 1");
  }
  /* This state's next draw has all 31 bits set, which a float rounds to 1. */
  state = 0xbfc500a80ccc7f38ULL;
  TEST_ASSERT(rng_float(&state) < 1.0f, "rng_float < 1 at the top of its range");
}

static void test_rng_reproducibility(void) {
  unsigned long long state1, state2;
  rng_seed(&state1, 12345);
  rng_seed(&state2, 12345);

  for (int i = 0; i < 100; i++) {
    float a = rng_float(&state1);
    float b = rng_float(&state2);
    TEST_ASSERT_FLOAT_EQ(a, b, 1e-9f, "same seed produces same sequence");
  }
}

static void test_rng_different_seeds(void) {
  unsigned long long state1, state2;
  rng_seed(&state1, 111);
  rng_seed(&state2, 222);

  /* Different seeds should produce different sequences */
  int differs = 0;
  for (int i = 0; i < 10; i++) {
    float a = rng_float(&state1);
    float b = rng_float(&state2);
    if (fabsf(a - b) > 1e-9f)
      differs = 1;
  }
  TEST_ASSERT(differs, "different seeds produce different sequences");
}

static void test_rng_zero_seed(void) {
  /* Zero seed should be handled (converted to non-zero) */
  unsigned long long state;
  rng_seed(&state, 0);
  float v = rng_float(&state);
  TEST_ASSERT(v >= 0.0f && v < 1.0f, "zero seed still produces valid output");
}

/* ================================================================
 * TEST: Argmax (Phase 7.1)
 * ================================================================ */

static void test_argmax_basic(void) {
  float logits[] = {1.0f, 3.0f, 2.0f, 0.5f};
  int result = sample_argmax(logits, 4);
  TEST_ASSERT_EQ(result, 1, "argmax finds index 1");
}

static void test_argmax_first_element(void) {
  float logits[] = {10.0f, 3.0f, 2.0f, 0.5f};
  int result = sample_argmax(logits, 4);
  TEST_ASSERT_EQ(result, 0, "argmax finds first element");
}

static void test_argmax_last_element(void) {
  float logits[] = {1.0f, 2.0f, 3.0f, 100.0f};
  int result = sample_argmax(logits, 4);
  TEST_ASSERT_EQ(result, 3, "argmax finds last element");
}

/* The lane-parallel scan (2026-11-15) returns what the scalar loop did:
 * the first maximum on ties, NaN never chosen past index 0, on lengths
 * around and past the 16 lanes, with the maximum in every lane position. */
static int argmax_ref(const float *l, int n) {
  int b = 0;
  for (int i = 1; i < n; i++) if (l[i] > l[b]) b = i;
  return b;
}

static void test_argmax_matches_scalar(void) {
  static float l[49157];
  unsigned s = 7;
  int bad = 0;
  const int lens[] = { 31, 32, 33, 47, 48, 64, 100, 1000, 49152, 49157 };
  for (size_t li = 0; li < sizeof(lens) / sizeof(lens[0]); li++) {
    int n = lens[li];
    for (int trial = 0; trial < 40; trial++) {
      for (int i = 0; i < n; i++) { s = s * 1103515245u + 12345u; l[i] = (float)((s >> 9) % 64) - 32.0f; }
      if (trial % 4 == 1) l[(s >> 3) % n] = 1000.0f;                 /* one max, anywhere */
      if (trial % 4 == 2) { l[n / 3] = 999.0f; l[n - 1] = 999.0f; }  /* ties: first wins */
      if (trial % 4 == 3) { l[0] = NAN; }                           /* NaN at 0 */
      if (trial % 5 == 0) l[(s >> 5) % n] = NAN;                  /* NaN elsewhere */
      if (sample_argmax(l, n) != argmax_ref(l, n)) bad++;
    }
  }
  TEST_ASSERT_EQ(bad, 0, "lane-parallel argmax == scalar loop (ties, NaN, all lengths)");
}

static void test_argmax_negative(void) {
  float logits[] = {-5.0f, -1.0f, -3.0f, -2.0f};
  int result = sample_argmax(logits, 4);
  TEST_ASSERT_EQ(result, 1, "argmax works with all negative logits");
}

static void test_argmax_single(void) {
  float logits[] = {42.0f};
  int result = sample_argmax(logits, 1);
  TEST_ASSERT_EQ(result, 0, "argmax with single element");
}

/* ================================================================
 * TEST: Temperature (Phase 7.2)
 * ================================================================ */

static void test_temperature_scaling(void) {
  float logits[] = {2.0f, 4.0f, 6.0f, 8.0f};
  float expected[] = {1.0f, 2.0f, 3.0f, 4.0f};

  apply_temperature(logits, 4, 2.0f);

  for (int i = 0; i < 4; i++) {
    TEST_ASSERT_FLOAT_EQ(logits[i], expected[i], 1e-6f, "temp=2 halves logits");
  }
}

static void test_temperature_one(void) {
  float logits[] = {1.0f, 2.0f, 3.0f};
  float original[] = {1.0f, 2.0f, 3.0f};

  apply_temperature(logits, 3, 1.0f);

  for (int i = 0; i < 3; i++) {
    TEST_ASSERT_FLOAT_EQ(logits[i], original[i], 1e-6f,
                         "temp=1 preserves logits");
  }
}

static void test_temperature_low(void) {
  /* Low temperature should sharpen the distribution */
  float logits[] = {1.0f, 2.0f, 3.0f};
  apply_temperature(logits, 3, 0.5f);

  TEST_ASSERT_FLOAT_EQ(logits[0], 2.0f, 1e-6f, "temp=0.5 doubles logits[0]");
  TEST_ASSERT_FLOAT_EQ(logits[1], 4.0f, 1e-6f, "temp=0.5 doubles logits[1]");
  TEST_ASSERT_FLOAT_EQ(logits[2], 6.0f, 1e-6f, "temp=0.5 doubles logits[2]");
}

static void test_temperature_preserves_argmax(void) {
  /* Temperature should not change which element is max */
  float logits[] = {1.0f, 5.0f, 3.0f, 2.0f};
  apply_temperature(logits, 4, 0.7f);
  int max_idx = sample_argmax(logits, 4);
  TEST_ASSERT_EQ(max_idx, 1, "temperature preserves argmax");
}

/* ================================================================
 * TEST: Top-p Sampling (Phase 7.3)
 * ================================================================ */

static void test_top_p_deterministic_peak(void) {
  /* With one overwhelmingly dominant logit and top_p close to 0,
   * sampling should always pick it */
  float logits[] = {-100.0f, 100.0f, -100.0f, -100.0f};
  unsigned long long rng;
  rng_seed(&rng, 42);

  for (int trial = 0; trial < 20; trial++) {
    float tmp[4];
    memcpy(tmp, logits, sizeof(logits));
    int result = sample_top_p(tmp, 4, 0.5f, &rng);
    TEST_ASSERT_EQ(result, 1, "top_p picks dominant logit");
  }
}

static void test_top_p_full_distribution(void) {
  /* With top_p = 1.0, all tokens are candidates */
  float logits[] = {0.0f, 0.0f, 0.0f, 0.0f};
  unsigned long long rng;
  rng_seed(&rng, 42);

  int seen[4] = {0};
  for (int trial = 0; trial < 200; trial++) {
    float tmp[4];
    memcpy(tmp, logits, sizeof(logits));
    int result = sample_top_p(tmp, 4, 1.0f, &rng);
    TEST_ASSERT(result >= 0 && result < 4, "top_p result in range");
    seen[result] = 1;
  }

  /* With uniform logits and enough trials, we should see all tokens */
  int total_seen = seen[0] + seen[1] + seen[2] + seen[3];
  TEST_ASSERT(total_seen >= 3,
              "top_p=1.0 explores most of uniform distribution");
}

/* 2026-11-11: sample_top_p sorts only a prefix that holds the nucleus. It
 * must pick exactly the token a full sort would: a reference that sorts
 * every candidate (same filter, normalisation, order and rng draw) is run
 * on peaked, flat and tied distributions of many sizes. */
typedef struct { float p; int i; } RefPI;
static int ref_cmp(const void *a, const void *b) {
  float x = ((const RefPI *)a)->p, y = ((const RefPI *)b)->p;
  if (x > y) return -1;
  if (x < y) return 1;
  int i = ((const RefPI *)a)->i, j = ((const RefPI *)b)->i;
  return (i > j) - (i < j);
}
static int ref_top_p(const float *l, int V, float top_p, unsigned long long *rng) {
  static RefPI c[70000];
  float mx = l[0];
  for (int i = 1; i < V; i++) if (l[i] > mx) mx = l[i];
  int n = 0; float sum = 0.0f;
  for (int i = 0; i < V; i++)
    if (l[i] >= mx - 20.0f) { c[n].p = expf(l[i] - mx); c[n].i = i; sum += c[n].p; n++; }
  float inv = 1.0f / sum;
  for (int i = 0; i < n; i++) c[i].p *= inv;
  qsort(c, n, sizeof(RefPI), ref_cmp);
  float cum = 0.0f; int cut = n;
  for (int i = 0; i < n; i++) { cum += c[i].p; if (cum >= top_p) { cut = i + 1; break; } }
  float ts = 0.0f;
  for (int i = 0; i < cut; i++) ts += c[i].p;
  float r = rng_float(rng) * ts, cdf = 0.0f;
  for (int i = 0; i < cut; i++) { cdf += c[i].p; if (r < cdf) return c[i].i; }
  return c[0].i;
}

static void test_top_p_matches_full_sort(void) {
  static float base[70000], a[70000];
  unsigned long long g;
  rng_seed(&g, 2026);
  int bad = 0, trials = 0;
  for (int t = 0; t < 600; t++) {
    int kind = t % 5;
    int V = 2 + (int)(rng_float(&g) * (kind < 2 ? 400.0f : 60000.0f));
    float spread = kind == 0 ? 0.01f : kind == 1 ? 1.0f : kind == 2 ? 3.0f : kind == 3 ? 8.0f : 25.0f;
    for (int i = 0; i < V; i++) base[i] = spread * (2.0f * rng_float(&g) - 1.0f);
    if (kind >= 3)
      for (int k = 0; k < 1 + (int)(rng_float(&g) * 20.0f); k++)
        base[(int)(rng_float(&g) * (float)V)] += 15.0f * rng_float(&g);
    if (t % 7 == 0) for (int i = 1; i < V; i += 2) base[i] = base[i - 1];   /* ties */
    float tp = t % 11 == 0 ? 0.999f : t % 13 == 0 ? 0.05f : 0.5f + 0.49f * rng_float(&g);
    for (int rep = 0; rep < 2; rep++) {
      unsigned long long r1, r2;
      rng_seed(&r1, (unsigned long long)(t * 3 + rep)); r2 = r1;
      memcpy(a, base, (size_t)V * sizeof(float));
      int want = ref_top_p(base, V, tp, &r1), got = sample_top_p(a, V, tp, &r2);
      trials++;
      if (want != got) bad++;
    }
  }
  TEST_ASSERT(trials == 1200, "1200 top-p draws");
  TEST_ASSERT_EQ(bad, 0, "sample_top_p picks the token a full sort picks");
}

/* 2026-11-15: vocabularies past 200000 entries (Qwen3.5: 248320) sampled
 * greedily under top-p, the size of the old static candidate buffer. Two
 * equal top logits past that index: both must come up. */
static void test_top_p_large_vocab_samples(void) {
  enum { V = 248320 };
  static float a[V];
  unsigned long long rng;
  rng_seed(&rng, 7);
  int seen_lo = 0, seen_hi = 0;
  for (int trial = 0; trial < 40; trial++) {
    for (int i = 0; i < V; i++) a[i] = -30.0f;
    a[210000] = 5.0f;
    a[240000] = 5.0f;
    int r = sample_top_p(a, V, 0.9f, &rng);
    seen_lo |= r == 210000;
    seen_hi |= r == 240000;
  }
  TEST_ASSERT(seen_lo && seen_hi, "top-p samples a 248320-entry vocabulary");
}

/* ================================================================
 * TEST: Top-k Sampling (Phase 7.4)
 * ================================================================ */

static void test_top_k_deterministic(void) {
  /* k=1 should behave like argmax */
  float logits[] = {1.0f, 5.0f, 3.0f, 2.0f};
  unsigned long long rng;
  rng_seed(&rng, 42);

  for (int trial = 0; trial < 20; trial++) {
    float tmp[4];
    memcpy(tmp, logits, sizeof(logits));
    int result = sample_top_k(tmp, 4, 1, &rng);
    TEST_ASSERT_EQ(result, 1, "top_k=1 is argmax");
  }
}

static void test_top_k_range(void) {
  /* All sampled tokens should be valid indices */
  float logits[] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f};
  unsigned long long rng;
  rng_seed(&rng, 42);

  for (int trial = 0; trial < 100; trial++) {
    float tmp[8];
    memcpy(tmp, logits, sizeof(logits));
    int result = sample_top_k(tmp, 8, 3, &rng);
    TEST_ASSERT(result >= 0 && result < 8, "top_k result in valid range");
  }
}

static void test_top_k_restricts_candidates(void) {
  /* With k=2 on [1, 10, 100, 0.1], only indices 1 and 2 should be picked */
  float logits[] = {1.0f, 10.0f, 100.0f, 0.1f};
  unsigned long long rng;
  rng_seed(&rng, 42);

  for (int trial = 0; trial < 50; trial++) {
    float tmp[4];
    memcpy(tmp, logits, sizeof(logits));
    int result = sample_top_k(tmp, 4, 2, &rng);
    TEST_ASSERT(result == 1 || result == 2, "top_k=2 only picks top 2");
  }
}

static void test_top_k_exceeds_vocab(void) {
  /* k > vocab_size should be clamped */
  float logits[] = {1.0f, 2.0f};
  unsigned long long rng;
  rng_seed(&rng, 42);

  int result = sample_top_k(logits, 2, 100, &rng);
  TEST_ASSERT(result >= 0 && result < 2, "top_k clamped to vocab_size");
}

/* ================================================================ */

int main(void) {
  RUN_TEST(test_rng_seed_and_range);
  RUN_TEST(test_rng_reproducibility);
  RUN_TEST(test_rng_different_seeds);
  RUN_TEST(test_rng_zero_seed);

  RUN_TEST(test_argmax_basic);
  RUN_TEST(test_argmax_first_element);
  RUN_TEST(test_argmax_last_element);
  RUN_TEST(test_argmax_matches_scalar);
  RUN_TEST(test_argmax_negative);
  RUN_TEST(test_argmax_single);

  RUN_TEST(test_temperature_scaling);
  RUN_TEST(test_temperature_one);
  RUN_TEST(test_temperature_low);
  RUN_TEST(test_temperature_preserves_argmax);

  RUN_TEST(test_top_p_deterministic_peak);
  RUN_TEST(test_top_p_full_distribution);
  RUN_TEST(test_top_p_matches_full_sort);
  RUN_TEST(test_top_p_large_vocab_samples);

  RUN_TEST(test_top_k_deterministic);
  RUN_TEST(test_top_k_range);
  RUN_TEST(test_top_k_restricts_candidates);
  RUN_TEST(test_top_k_exceeds_vocab);

  TEST_SUMMARY();
}
