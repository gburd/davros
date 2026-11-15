#include "sampling/rng.h"
#include "sampling/sampling.h"
#include "memory/thread_buf.h"
#include <math.h>
#include <stdlib.h>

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

  /* Step 1: Find max for numerical stability */
  float max_val = logits[0];
  for (int i = 1; i < vocab_size; i++) {
    if (logits[i] > max_val)
      max_val = logits[i];
  }

  /*
   * Step 2: Pre-filter tokens unlikely to be in the top-p nucleus.
   *
   * Tokens where exp(logit - max) < exp(-20) ≈ 2e-9 contribute negligibly
   * (< 2e-9 / sum) to any reasonable distribution.  Skipping them avoids
   * ~90-95% of expf() calls and proportionally reduces qsort() cost.
   *
   * The filter is conservative: with top_p=0.9 and temperature=0.7, any token
   * that could ever enter the top-p nucleus must have logit ≥ max - 20.
   */
  float log_threshold = max_val - 20.0f;
  int n = 0;
  float sum = 0.0f;

  for (int i = 0; i < vocab_size; i++) {
    if (logits[i] >= log_threshold) {
      float e = expf(logits[i] - max_val);
      cand[n].prob  = e;
      cand[n].index = i;
      sum += e;
      n++;
    }
  }

  /* Edge case: all logits below threshold (shouldn't happen in practice) */
  if (n == 0)
    return sample_argmax(logits, vocab_size);

  /* Normalize to probabilities */
  float inv_sum = 1.0f / sum;
  for (int i = 0; i < n; i++)
    cand[i].prob *= inv_sum;

  /* Step 3: sort only a prefix that holds the nucleus. Real logits leave
   * thousands of candidates within 20 nats (40k of SmolLM2's 49k) while the
   * nucleus is a few dozen tokens, and sorting them all cost 2.5 ms per
   * token (2026-11-11). Halve a probability threshold from the top until the
   * candidates at or above it hold top_p (plus a margin for float
   * rounding); they are exactly the first m of the full sorted order, so
   * sorting and walking them gives the same cutoff and token as sorting
   * everything. If their float running sum still falls short of top_p,
   * sort everything (the old path). */
  float pmax = 0.0f;
  for (int i = 0; i < n; i++)
    if (cand[i].prob > pmax) pmax = cand[i].prob;
  int m = n;
  for (float tau = pmax * 0.5f; tau > 0.0f && n > 64; tau *= 0.5f) {
    double held = 0.0;
    int cnt = 0;
    for (int i = 0; i < n; i++)
      if (cand[i].prob >= tau) { held += cand[i].prob; cnt++; }
    if (cnt > n / 4) break;                       /* flat distribution: sort it all */
    if (held >= (double)top_p + 1e-3) { m = partition_ge(cand, n, tau); break; }
  }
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
