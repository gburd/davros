#include "sampling/logprob.h"
#include <math.h>

double logprob_logsumexp(const float *logits, int n) {
    if (!logits || n <= 0) return -INFINITY;
    float mx = logits[0];
    for (int i = 1; i < n; i++) if (logits[i] > mx) mx = logits[i];
    if (!isfinite(mx)) return (double)mx;
    double sum = 0.0;
    for (int i = 0; i < n; i++) sum += exp((double)(logits[i] - mx));
    return (double)mx + log(sum);
}

int logprob_top_k(const float *logits, int n, int k, int *ids) {
    if (!logits || !ids || n <= 0 || k <= 0) return 0;
    if (k > LOGPROB_TOP_MAX) k = LOGPROB_TOP_MAX;
    if (k > n) k = n;
    float val[LOGPROB_TOP_MAX];
    int have = 0;
    for (int i = 0; i < n; i++) {
        float v = logits[i];
        /* Strictly greater: an equal logit later in the vocabulary loses
         * the tie, so the order is stable. */
        if (have == k && !(v > val[k - 1])) continue;
        int j = have < k ? have++ : k - 1;
        while (j > 0 && v > val[j - 1]) { val[j] = val[j - 1]; ids[j] = ids[j - 1]; j--; }
        val[j] = v;
        ids[j] = i;
    }
    return have;
}
