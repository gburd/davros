#ifndef TN_LOGPROB_H
#define TN_LOGPROB_H

/*
 * logprob.h — log-probabilities of sampled tokens under the model's raw
 * (temperature-1, unpenalised) distribution. Used to score candidates for
 * Phase 30 best-of-N selection, reported in usage stats, and returned to API
 * clients as "logprobs" (vLLM's default logprobs mode, raw_logprobs).
 */

/* Most alternatives one position reports (OpenAI's top_logprobs limit). */
#define LOGPROB_TOP_MAX 20

/* log(sum_i exp(logits[i])), numerically stable (max subtracted), within
 * about 1e-6 of the exact value: the exponentials are float, the sum is
 * folded into double. -INFINITY for n <= 0; +-INFINITY when the largest
 * logit is infinite; NaN when any logit is NaN. */
double logprob_logsumexp(const float *logits, int n);

/* The k (<= LOGPROB_TOP_MAX) largest logits: their ids in ids[0..k) in
 * descending logit order, ties broken by the lower id. One pass over the
 * vocabulary with an insertion into a k-entry list, so O(n * k) worst case
 * and close to O(n) on real logits; the vocabulary is never sorted. Returns
 * the count written (min(k, n)). */
int logprob_top_k(const float *logits, int n, int k, int *ids);

#endif /* TN_LOGPROB_H */
