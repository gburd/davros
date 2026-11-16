#include "sampling/logprob.h"
#include <math.h>
#include <stdint.h>
#include <string.h>

/* Lanes for the row maximum and the partial sums; entries per block of the
 * exponential pass. */
#define LSE_LANES 16
#define LSE_BLOCK 256

/* exp(x) for x <= 0, relative error about 2.4e-7 (glibc expf: 1 ulp).
 * x = n ln2 + r with |r| <= ln2 / 2; exp(r) by its degree-6 Taylor
 * polynomial; 2^n through the exponent bits. Below -87 it gives exp(-87),
 * about 1.6e-38, which adds nothing to a sum that holds a 1 (the maximum);
 * -inf lands there too. Plain float arithmetic, so the loops that call it
 * vectorize (libm's expf does not, and exp in double cost 258 us per
 * 49152-entry row on the EC2 dev host). Note that fmaf() would be faster
 * where the target has FMA (gcc's -std=c99 does not contract a * b + c),
 * but it is a libm call on the x86-64-v2 release baseline. */
static inline float exp_nonpos(float x) {
    x = x > -87.0f ? x : -87.0f;
    float n = rintf(x * 1.44269504f);
    float r = x - n * 0.693145752f - n * 1.42860677e-6f;   /* ln2 split in two */
    float p = 1.0f / 720.0f;
    p = p * r + 1.0f / 120.0f;
    p = p * r + 1.0f / 24.0f;
    p = p * r + 1.0f / 6.0f;
    p = p * r + 0.5f;
    p = p * r + 1.0f;
    p = p * r + 1.0f;
    int32_t bits = ((int32_t)n + 127) * (1 << 23);   /* n >= -126: a normal float */
    float scale;
    memcpy(&scale, &bits, sizeof(scale));
    return p * scale;
}

/* The largest logit (NaN entries skipped unless logits[0] is one), and in
 * *total the sum of the row: NaN when any entry is NaN. The sum costs less
 * than a per-entry NaN test (9 against 23 us on 128256 entries, gcc). */
static float row_max(const float *logits, int n, float *total) {
    float m[LSE_LANES], s[LSE_LANES];
    for (int j = 0; j < LSE_LANES; j++) { m[j] = logits[0]; s[j] = 0.0f; }
    int i = 0;
    for (; i + LSE_LANES <= n; i += LSE_LANES)
        for (int j = 0; j < LSE_LANES; j++) {
            float v = logits[i + j];
            m[j] = v > m[j] ? v : m[j];
            s[j] += v;
        }
    float mx = m[0], t = 0.0f;
    for (int j = 0; j < LSE_LANES; j++) { mx = m[j] > mx ? m[j] : mx; t += s[j]; }
    for (; i < n; i++) { mx = logits[i] > mx ? logits[i] : mx; t += logits[i]; }
    *total = t;
    return mx;
}

double logprob_logsumexp(const float *logits, int n) {
    if (!logits || n <= 0) return -INFINITY;
    float total;
    float mx = row_max(logits, n, &total);
    if (!isfinite(mx)) return (double)mx;   /* an infinite maximum, or NaN at [0] */
    if (total != total) return NAN;          /* a NaN logit: the model is broken */
    /* exp(l - max) in float, as llama.cpp's server computes its
     * probabilities. Each block's exponentials are stored first and summed
     * in LSE_LANES float lanes after (gcc vectorizes the exponential only
     * in a loop that stores), and every block's lanes are added into a
     * double, so no float sum holds more than 16 terms: about 1e-6 off the
     * double result at 248320 entries, where one float sum was 3e-4 off. */
    float e[LSE_BLOCK];
    double sum = 0.0;
    int i = 0;
    for (; i + LSE_BLOCK <= n; i += LSE_BLOCK) {
        float lane[LSE_LANES] = { 0.0f };
        for (int k = 0; k < LSE_BLOCK; k++) e[k] = exp_nonpos(logits[i + k] - mx);
        for (int k = 0; k < LSE_BLOCK; k += LSE_LANES)
            for (int j = 0; j < LSE_LANES; j++) lane[j] += e[k + j];
        for (int j = 0; j < LSE_LANES; j++) sum += (double)lane[j];
    }
    for (; i < n; i++) sum += (double)exp_nonpos(logits[i] - mx);
    return (double)mx + log(sum);
}

/* Inserts logit v of token i into the k-entry list (val, ids) of which
 * *have are filled, descending. Strictly greater: an equal logit later in
 * the vocabulary loses the tie, so the order is stable. A NaN is never
 * inserted (in the list it would stop every later insertion below it). */
static void top_insert(float *val, int *ids, int *have, int k, float v, int i) {
    if (v != v || (*have == k && !(v > val[k - 1]))) return;
    int j = *have < k ? (*have)++ : k - 1;
    while (j > 0 && v > val[j - 1]) { val[j] = val[j - 1]; ids[j] = ids[j - 1]; j--; }
    val[j] = v;
    ids[j] = i;
}

int logprob_top_k(const float *logits, int n, int k, int *ids) {
    if (!logits || !ids || n <= 0 || k <= 0) return 0;
    if (k > LOGPROB_TOP_MAX) k = LOGPROB_TOP_MAX;
    if (k > n) k = n;
    float val[LOGPROB_TOP_MAX];
    int have = 0;
    int i = 0;
    /* Once the list is full, a block of LSE_LANES whose maximum is not
     * above the k-th value has nothing to insert; the block maximum
     * vectorizes, so most of the row is skipped at memory speed (69 -> 23 us
     * for top 20 of Llama 3.2's 128256 logits on the EC2 dev host). The
     * maximum starts at -inf so a NaN in the block cannot hide the rest. */
    for (; i + LSE_LANES <= n; i += LSE_LANES) {
        const float *b = logits + i;
        if (have == k) {
            float bm = -INFINITY;
            for (int j = 0; j < LSE_LANES; j++) bm = b[j] > bm ? b[j] : bm;
            if (!(bm > val[k - 1])) continue;
        }
        for (int j = 0; j < LSE_LANES; j++) top_insert(val, ids, &have, k, b[j], i + j);
    }
    for (; i < n; i++) top_insert(val, ids, &have, k, logits[i], i);
    return have;
}
