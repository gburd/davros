#include "sampling/rng.h"
#include "sampling/sampling.h"
#include "memory/thread_buf.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* Sort helper: index + probability pair for descending sort */
typedef struct {
  float prob;
  int index;
} ProbIndex;

/* Descending probability, ties by ascending token id: a total order, so the
 * result does not depend on the C library's qsort (glibc's merge sort is
 * stable, musl's and the BSDs' are not). */
static int compare_prob_desc(const void *a, const void *b) {
  float pa = ((const ProbIndex *)a)->prob;
  float pb = ((const ProbIndex *)b)->prob;
  if (pa > pb)
    return -1;
  if (pa < pb)
    return 1;
  int ia = ((const ProbIndex *)a)->index, ib = ((const ProbIndex *)b)->index;
  return (ia > ib) - (ia < ib);
}

/* Moves the candidates with prob >= tau to the front; returns their count. */
static int partition_ge(ProbIndex *c, int n, float tau) {
  int k = 0;
  for (int i = 0; i < n; i++)
    if (c[i].prob >= tau) {
      ProbIndex t = c[k]; c[k] = c[i]; c[i] = t;
      k++;
    }
  return k;
}

/* Threshold buckets for the nucleus prefix: bucket k (1 .. TOP_P_BUCKETS - 1)
 * holds the candidates whose weight expf(logit - max) lies in
 * [2^-k, 2^(1-k)), the last bucket everything smaller. */
#define TOP_P_BUCKETS 64

/* The bucket of e = expf(logit - max) in (0, 1]: the k >= 1 with
 * e >= 2^-k first, from its exponent bits (e in [2^-k, 2^(1-k)) has biased
 * exponent 127 - k), capped at TOP_P_BUCKETS - 1. e = 1 goes to 1. */
static int top_p_bucket(float e) {
  uint32_t b;
  memcpy(&b, &e, sizeof(b));
  int k = 127 - (int)(b >> 23);
  if (k < 1) return 1;
  return k < TOP_P_BUCKETS - 1 ? k : TOP_P_BUCKETS - 1;
}

/* How many candidates to sort, from the buckets of their unnormalised
 * weights (cnt[k], mass[k]: top_p_bucket) and their sum: moves those at or
 * above the first threshold 2^-k (k >= 1, in normalised terms
 * inv_sum / 2^k) that holds top_p (+ 1e-3) to the front and returns their
 * count; n when no threshold does before it would take more than a
 * quarter of the candidates (a flat distribution: sort it all), or for
 * small n. Any threshold that holds top_p gives the full sort's token
 * (the caller falls back to sorting everything if rounding says
 * otherwise), so the masses' summation order does not matter. */
static int top_p_prefix(ProbIndex *cand, int n, const int *cnt, const float *mass, float sum,
                        float inv_sum, float top_p) {
  if (n <= 64) return n;
  double want = ((double)top_p + 1e-3) * (double)sum, h = 0.0;
  int c = 0;
  for (int k = 1; k < TOP_P_BUCKETS - 1; k++) {
    h += mass[k];
    c += cnt[k];
    if (c > n / 4) return n;
    if (h >= want) return partition_ge(cand, n, ldexpf(inv_sum, -k));
  }
  return n;
}

/*
 * Candidate buffer kept between calls, one per thread (memory/thread_buf.h):
 * avoids a per-call malloc/free (which cost ~1 ms at 128K vocab), and two
 * threads sampling at once do not share it. Grown to the vocabulary, so
 * no vocabulary size falls back to argmax (2026-11-15: a 200000-entry
 * static did, for Qwen3.5's 248320).
 */
static TN_THREAD_LOCAL TnThreadBuf s_candidates;

int sample_top_p(float *logits, int vocab_size, float top_p,
                 unsigned long long *rng_state) {
  ProbIndex *cand =
      (ProbIndex *)tn_thread_buf(&s_candidates, (size_t)vocab_size * sizeof(ProbIndex));
  if (!cand)
    return sample_argmax(logits, vocab_size);   /* out of memory (or vocab_size <= 0) */

  /* Step 1: Find max for numerical stability: eight running maxima the
   * compiler keeps in one vector register (the same value as one chain
   * for non-NaN logits; one chain does not vectorise). */
  float mx8[8];
  for (int k = 0; k < 8; k++) mx8[k] = logits[0];
  int i8 = 0;
  for (; i8 + 8 <= vocab_size; i8 += 8)
    for (int k = 0; k < 8; k++)
      mx8[k] = logits[i8 + k] > mx8[k] ? logits[i8 + k] : mx8[k];
  float max_val = mx8[0];
  for (int k = 1; k < 8; k++) max_val = mx8[k] > max_val ? mx8[k] : max_val;
  for (; i8 < vocab_size; i8++) max_val = logits[i8] > max_val ? logits[i8] : max_val;

  /*
   * Step 2: Pre-filter tokens unlikely to be in the top-p nucleus.
   *
   * Tokens where exp(logit - max) < exp(-20) ≈ 2e-9 contribute negligibly
   * (< 2e-9 / sum) to any reasonable distribution.  Skipping them avoids
   * ~90-95% of expf() calls and proportionally reduces qsort() cost.
   *
   * The filter is conservative: with top_p=0.9 and temperature=0.7, any token
   * that could ever enter the top-p nucleus must have logit ≥ max - 20.
   * Each logit is written and kept only when it passes (no branch on
   * the data: half the 40k comparisons mispredicted), then the kept ones
   * are exponentiated and summed in index order, as before.
   */
  float log_threshold = max_val - 20.0f;
  int n = 0;
  for (int i = 0; i < vocab_size; i++) {
    cand[n].prob  = logits[i] - max_val;
    cand[n].index = i;
    n += logits[i] >= log_threshold;
  }

  /* Edge case: all logits below threshold (shouldn't happen in practice) */
  if (n == 0)
    return sample_argmax(logits, vocab_size);

  /* Exponentiate and sum in index order (the sum the old code took);
   * each weight's threshold bucket is counted on the way (step 3). */
  float sum = 0.0f, mass[TOP_P_BUCKETS] = { 0 };
  int cnt[TOP_P_BUCKETS] = { 0 };
  for (int i = 0; i < n; i++) {
    float e = expf(cand[i].prob);
    int k = top_p_bucket(e);
    cand[i].prob = e;
    sum += e;
    mass[k] += e;
    cnt[k]++;
  }

  /* Normalize to probabilities. */
  float inv_sum = 1.0f / sum;
  for (int i = 0; i < n; i++)
    cand[i].prob *= inv_sum;

  /* Step 3: sort only a prefix that holds the nucleus. Real logits leave
   * thousands of candidates within 20 nats (40k of SmolLM2's 49k) while the
   * nucleus is a few dozen tokens, and sorting them all cost 2.5 ms per
   * token (2026-11-11). The prefix is the candidates at or above the first
   * threshold inv_sum / 2^k (k >= 1; the largest probability is inv_sum)
   * whose candidates hold top_p (plus a margin for float rounding); they
   * are exactly the first m of the full sorted order, so sorting and
   * walking them gives the same cutoff and token as sorting everything. If
   * their float running sum still falls short of top_p, sort everything.
   * The buckets come from the exp pass (2026-11-20: walking the thresholds
   * one pass each took 9 passes, 207 us of 450 per SmolLM2 token). A weight
   * e >= 2^-k has e * inv_sum >= inv_sum / 2^k (rounding is monotone and
   * inv_sum / 2^k is exact), so a bucket's candidates all pass its
   * threshold. */
  int m = top_p_prefix(cand, n, cnt, mass, sum, inv_sum, top_p);
  qsort(cand, m, sizeof(ProbIndex), compare_prob_desc);

  /* Step 4: Accumulate until cumulative >= top_p, find cutoff */
  float cumulative = 0.0f;
  int cutoff = -1;
  for (int i = 0; i < m; i++) {
    cumulative += cand[i].prob;
    if (cumulative >= top_p) {
      cutoff = i + 1;
      break;
    }
  }
  if (cutoff < 0 && m < n) {                      /* rounding: fall back to the full sort */
    qsort(cand, n, sizeof(ProbIndex), compare_prob_desc);
    cumulative = 0.0f;
    for (int i = 0; i < n; i++) {
      cumulative += cand[i].prob;
      if (cumulative >= top_p) { cutoff = i + 1; break; }
    }
  }
  if (cutoff < 0) cutoff = n;

  /* Step 5: Re-normalize the truncated distribution */
  float trunc_sum = 0.0f;
  for (int i = 0; i < cutoff; i++)
    trunc_sum += cand[i].prob;

  /* Step 6: Sample from the truncated distribution */
  float r = rng_float(rng_state) * trunc_sum;
  float cdf = 0.0f;
  int result = cand[0].index; /* default to top */
  for (int i = 0; i < cutoff; i++) {
    cdf += cand[i].prob;
    if (r < cdf) {
      result = cand[i].index;
      break;
    }
  }

  return result;
}
