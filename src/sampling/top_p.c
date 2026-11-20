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
 * holds the candidates with pmax / 2^k <= prob < pmax / 2^(k - 1), the
 * last bucket everything smaller. */
#define TOP_P_BUCKETS 64

/* The k >= 1 for which prob >= pmax / 2^k first holds, capped at
 * TOP_P_BUCKETS - 1, from the floats' bits (both positive and normal:
 * candidates hold at least exp(-20) / vocab of the mass): prob * 2^k >=
 * pmax compares exponents, then mantissas. Exact; no libm call. */
static int top_p_bucket(float prob, int e_max, uint32_t m_max) {
  uint32_t b;
  memcpy(&b, &prob, sizeof(b));
  int e = (int)(b >> 23), k = e_max - e + ((b & 0x7fffffu) < m_max ? 1 : 0);
  if (e == 0 || k >= TOP_P_BUCKETS - 1) return TOP_P_BUCKETS - 1;
  return k < 1 ? 1 : k;
}

/* How many candidates to sort: moves those at or above the first threshold
 * pmax / 2^k (k >= 1) that holds top_p (+ 1e-3) to the front and returns
 * their count; n when no threshold does before it would take more than a
 * quarter of the candidates (a flat distribution: sort it all), or for
 * small n. */
static int top_p_prefix(ProbIndex *cand, int n, float pmax, float top_p) {
  if (n <= 64 || !(pmax > 0.0f)) return n;
  double held[TOP_P_BUCKETS] = { 0 };
  int cnt[TOP_P_BUCKETS] = { 0 };
  uint32_t pb;
  memcpy(&pb, &pmax, sizeof(pb));
  int e_max = (int)(pb >> 23);
  uint32_t m_max = pb & 0x7fffffu;
  for (int i = 0; i < n; i++) {
    int k = top_p_bucket(cand[i].prob, e_max, m_max);
    held[k] += cand[i].prob;
    cnt[k]++;
  }
  double h = 0.0;
  int c = 0;
  for (int k = 1; k < TOP_P_BUCKETS - 1; k++) {
    h += held[k];
    c += cnt[k];
    if (c > n / 4) return n;
    if (h >= (double)top_p + 1e-3) return partition_ge(cand, n, ldexpf(pmax, -k));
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

  /* Step 1: Find max for numerical stability (a select the compiler
   * vectorises; the same value as an if-chain for any non-NaN logits). */
  float max_val = logits[0];
  for (int i = 1; i < vocab_size; i++)
    max_val = logits[i] > max_val ? logits[i] : max_val;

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

  float sum = 0.0f;
  for (int i = 0; i < n; i++) {
    cand[i].prob = expf(cand[i].prob);
    sum += cand[i].prob;
  }

  /* Normalize to probabilities. The largest is the max logit's,
   * expf(0) * inv_sum = inv_sum. */
  float inv_sum = 1.0f / sum;
  for (int i = 0; i < n; i++)
    cand[i].prob *= inv_sum;

  /* Step 3: sort only a prefix that holds the nucleus. Real logits leave
   * thousands of candidates within 20 nats (40k of SmolLM2's 49k) while the
   * nucleus is a few dozen tokens, and sorting them all cost 2.5 ms per
   * token (2026-11-11). The prefix is the candidates at or above the first
   * threshold tau = pmax / 2^k (k >= 1) whose candidates hold top_p (plus a
   * margin for float rounding); they are exactly the first m of the full
   * sorted order, so sorting and walking them gives the same cutoff and
   * token as sorting everything. If their float running sum still falls
   * short of top_p, sort everything. One pass buckets each candidate by
   * the first k whose tau it reaches (2026-11-20: walking the thresholds
   * one pass each took 9 passes, 207 us of 450 per SmolLM2 token). */
  int m = top_p_prefix(cand, n, inv_sum, top_p);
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
