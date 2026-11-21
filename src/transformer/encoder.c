/*
 * encoder.c — BERT / nomic-bert encoder forward pass and pooling
 * (2026-11-20). Design and the reference graph: include/transformer/encoder.h.
 *
 * A sequence runs as one batch of n rows: every projection reads its
 * weights once for all rows (tn_dense_matmul_dispatch_batch), attention is
 * the full n x n softmax per head (no mask: the model is bidirectional).
 */
#include "transformer/encoder.h"
#include "transformer/dense_matmul_dispatch.h"
#include "math/rope.h"
#include "math/simd_dispatch.h"
#include "memory/thread_buf.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static TN_THREAD_LOCAL TnThreadBuf s_enc_buf;

void encoder_layernorm(float *out, const float *x, const float *w, const float *b, int n, float eps) {
    double mean = 0.0, var = 0.0;
    for (int i = 0; i < n; i++) mean += x[i];
    mean /= n;
    for (int i = 0; i < n; i++) { double d = x[i] - mean; var += d * d; }
    var /= n;
    const float inv = (float)(1.0 / sqrt(var + (double)eps));
    for (int i = 0; i < n; i++) {
        float v = (x[i] - (float)mean) * inv;
        out[i] = (w ? v * w[i] : v) + (b ? b[i] : 0.0f);
    }
}

/* out[n][rows] = x[n][cols] W^T + b. */
static void enc_linear(float *out, const float *x, const EncLinear *L, int cols, int rows, int n,
                       ThreadPool *tp) {
    tn_dense_matmul_dispatch_batch(out, x, L->w, L->type, cols, rows, n, tp);
    if (L->b)
        for (int k = 0; k < n; k++) tn_vec_add(out + (size_t)k * rows, out + (size_t)k * rows, L->b, rows);
}

static float enc_gelu(float v) {
    return 0.5f * v * (1.0f + tanhf(0.79788456080286535587989211986876f * v * (1.0f + 0.044715f * v * v)));
}

typedef struct {
    const float *q, *k, *v;
    float *out, *att;
    int n, dim, hd, n_heads;
} EncAttnArgs;

/* Items are (head, query row) pairs; att holds one row of scores per thread. */
static void enc_attn_task(void *arg, int thread_id, int start, int end) {
    const EncAttnArgs *a = (const EncAttnArgs *)arg;
    float *sc = a->att + (size_t)thread_id * (size_t)a->n;
    const float scale = 1.0f / sqrtf((float)a->hd);
    for (int it = start; it < end; it++) {
        const int h = it % a->n_heads, i = it / a->n_heads;
        const float *qi = a->q + (size_t)i * a->dim + (size_t)h * a->hd;
        for (int j = 0; j < a->n; j++)
            sc[j] = tn_vec_dot(qi, a->k + (size_t)j * a->dim + (size_t)h * a->hd, a->hd) * scale;
        tn_softmax(sc, a->n);
        float *o = a->out + (size_t)i * a->dim + (size_t)h * a->hd;
        memset(o, 0, (size_t)a->hd * sizeof(float));
        for (int j = 0; j < a->n; j++) tn_vec_saxpy(o, sc[j], a->v + (size_t)j * a->dim + (size_t)h * a->hd, a->hd);
    }
}

TernaryError encoder_embed(const EncoderWeights *ew, const int *tokens, int n, int pooling,
                           float *out, ThreadPool *tp) {
    const int dim = ew->dim, ff = ew->ff, hd = dim / ew->n_heads;
    if (!tokens || n <= 0 || !out || (!ew->rope && n > ew->n_pos)) return TN_ERR_INVALID_ARGS;
    for (int k = 0; k < n; k++) if (tokens[k] < 0 || tokens[k] >= ew->vocab) return TN_ERR_INVALID_ARGS;

    /* Step 1: scratch: x, q, k, v, attn out, ffn up and gate, scores. */
    const int threads = tp ? tp->num_threads : 1;
    const size_t nd = (size_t)n * dim, nf = (size_t)n * ff;
    float *x = (float *)tn_thread_buf(&s_enc_buf, (5 * nd + 2 * nf + (size_t)threads * n) * sizeof(float));
    if (!x) return TN_ERR_OOM;
    float *q = x + nd, *kk = q + nd, *v = kk + nd, *ao = v + nd, *hu = ao + nd, *hg = hu + nf;
    float *att = hg + nf;

    /* Step 2: embeddings and the embedding LayerNorm. */
    for (int k = 0; k < n; k++) {
        float *xk = x + (size_t)k * dim;
        memcpy(xk, ew->tok_embd + (size_t)tokens[k] * dim, (size_t)dim * sizeof(float));
        if (ew->type_row0) tn_vec_add(xk, xk, ew->type_row0, dim);
        if (ew->pos_embd) tn_vec_add(xk, xk, ew->pos_embd + (size_t)k * dim, dim);
        encoder_layernorm(xk, xk, ew->embd_norm_w, ew->embd_norm_b, dim, ew->eps);
    }

    float *freq = NULL;
    if (ew->rope) {
        freq = (float *)malloc((size_t)(hd / 2) * sizeof(float));
        if (!freq) return TN_ERR_OOM;
        rope_precompute_freqs(freq, hd, ew->rope_theta);
    }
    const float corr[2] = { 0.0f, 0.0f };
    for (int l = 0; l < ew->n_layers; l++) {
        const EncLayer *L = &ew->layers[l];
        /* Step 3: attention over the whole sequence. */
        enc_linear(q, x, &L->q, dim, dim, n, tp);
        enc_linear(kk, x, &L->k, dim, dim, n, tp);
        enc_linear(v, x, &L->v, dim, dim, n, tp);
        for (int k = 0; freq && k < n; k++)
            apply_rope_ex(q + (size_t)k * dim, kk + (size_t)k * dim, freq, hd, k, ew->n_heads,
                          ew->n_heads, 1.0f, 0.0f, 1.0f, corr, ROPE_LAYOUT_NEOX);
        EncAttnArgs aa = { q, kk, v, ao, att, n, dim, hd, ew->n_heads };
        threadpool_dispatch_chunked(tp, enc_attn_task, &aa, n * ew->n_heads, 1);
        enc_linear(q, ao, &L->o, dim, dim, n, tp);
        for (int k = 0; k < n; k++) {
            float *xk = x + (size_t)k * dim;
            tn_vec_add(xk, xk, q + (size_t)k * dim, dim);
            encoder_layernorm(xk, xk, L->attn_norm_w, L->attn_norm_b, dim, ew->eps);
        }
        /* Step 4: FFN, GELU (bert) or SwiGLU (nomic-bert). */
        enc_linear(hu, x, &L->up, dim, ff, n, tp);
        if (L->gate.w) {
            enc_linear(hg, x, &L->gate, dim, ff, n, tp);
            tn_silu(hg, (int)nf);
            tn_vec_mul(hu, hu, hg, (int)nf);
        } else {
            for (size_t i = 0; i < nf; i++) hu[i] = enc_gelu(hu[i]);
        }
        enc_linear(q, hu, &L->down, ff, dim, n, tp);
        for (int k = 0; k < n; k++) {
            float *xk = x + (size_t)k * dim;
            tn_vec_add(xk, xk, q + (size_t)k * dim, dim);
            encoder_layernorm(xk, xk, L->out_norm_w, L->out_norm_b, dim, ew->eps);
        }
    }
    free(freq);

    /* Step 5: pooling. */
    if (pooling == ENC_POOL_CLS) {
        memcpy(out, x, (size_t)dim * sizeof(float));
    } else if (pooling == ENC_POOL_LAST) {
        memcpy(out, x + (size_t)(n - 1) * dim, (size_t)dim * sizeof(float));
    } else {
        memset(out, 0, (size_t)dim * sizeof(float));
        for (int k = 0; k < n; k++) tn_vec_add(out, out, x + (size_t)k * dim, dim);
        tn_vec_scale(out, 1.0f / (float)n, dim);
    }
    return TN_OK;
}

void encoder_weights_free(EncoderWeights *ew) {
    if (!ew) return;
    free(ew->layers);
    free(ew);
}
