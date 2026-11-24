/*
 * encoder.c — BERT, nomic-bert and ModernBERT encoder forward passes,
 * pooling, the rank head and the laya decision head (2026-11-20,
 * ModernBERT and the heads 2026-11-24). Design and the reference graphs:
 * include/transformer/encoder.h.
 *
 * A sequence runs as one batch of n rows: every projection reads its
 * weights once for all rows (tn_dense_matmul_dispatch_batch), attention is
 * the n x n softmax per head (no causal mask: the model is bidirectional;
 * ModernBERT's windowed layers mask positions more than swa_window/2 away).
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

/* GELU with the exact erf, as ggml_vec_gelu_erf_f32. */
static float enc_gelu_erf(float v) {
    return 0.5f * v * (1.0f + erff(v * 0.70710678118654752440f));
}

/* LayerNorm of each of n rows of width dim, in place (w, b may be NULL). */
static void enc_norm_rows(float *x, int n, int dim, const float *w, const float *b, float eps) {
    for (int k = 0; k < n; k++) encoder_layernorm(x + (size_t)k * dim, x + (size_t)k * dim, w, b, dim, eps);
}

/* x += y, n rows of width dim. */
static void enc_add_rows(float *x, const float *y, int n, int dim) {
    tn_vec_add(x, x, y, n * dim);
}

typedef struct {
    const float *q, *k, *v;
    float *out, *att;
    int n, dim, hd, n_heads;
    int half_window;     /* > 0: key j is seen from query i only when |i - j| <= half_window */
} EncAttnArgs;

/* Items are (head, query row) pairs; att holds one row of scores per thread. */
static void enc_attn_task(void *arg, int thread_id, int start, int end) {
    const EncAttnArgs *a = (const EncAttnArgs *)arg;
    float *sc = a->att + (size_t)thread_id * (size_t)a->n;
    const float scale = 1.0f / sqrtf((float)a->hd);
    for (int it = start; it < end; it++) {
        const int h = it % a->n_heads, i = it / a->n_heads;
        int j0 = 0, j1 = a->n;
        if (a->half_window > 0) {
            j0 = i - a->half_window < 0 ? 0 : i - a->half_window;
            j1 = i + a->half_window + 1 > a->n ? a->n : i + a->half_window + 1;
        }
        const float *qi = a->q + (size_t)i * a->dim + (size_t)h * a->hd;
        for (int j = j0; j < j1; j++)
            sc[j] = tn_vec_dot(qi, a->k + (size_t)j * a->dim + (size_t)h * a->hd, a->hd) * scale;
        tn_softmax(sc + j0, j1 - j0);
        float *o = a->out + (size_t)i * a->dim + (size_t)h * a->hd;
        memset(o, 0, (size_t)a->hd * sizeof(float));
        for (int j = j0; j < j1; j++)
            tn_vec_saxpy(o, sc[j], a->v + (size_t)j * a->dim + (size_t)h * a->hd, a->hd);
    }
}

/* Scratch of one forward pass: x (the hidden rows) and the buffers every
 * layer reuses. ff is the widest FFN half of any layer. */
typedef struct {
    float *x, *t, *q, *k, *v, *ao, *hu, *hg, *att;
    float *freq, *freq_swa;      /* RoPE frequencies, NULL when unused */
} EncScratch;

static TernaryError enc_scratch(EncScratch *s, const EncoderWeights *ew, int n, int ff, ThreadPool *tp) {
    const int threads = tp ? tp->num_threads : 1;
    const size_t nd = (size_t)n * ew->dim;
    /* The GLU's fused up projection writes 2 * ff per row into hu. */
    const size_t nf = (size_t)n * ff * 2;
    const size_t hd2 = (size_t)(ew->dim / ew->n_heads / 2);
    float *p = (float *)tn_thread_buf(&s_enc_buf, (6 * nd + 2 * nf + (size_t)threads * n + 2 * hd2) *
                                                      sizeof(float));
    if (!p) return TN_ERR_OOM;
    s->x = p; s->t = p + nd; s->q = s->t + nd; s->k = s->q + nd; s->v = s->k + nd; s->ao = s->v + nd;
    s->hu = s->ao + nd; s->hg = s->hu + nf; s->att = s->hg + nf;
    s->freq = s->freq_swa = NULL;
    if (ew->rope) {
        const int hd = ew->dim / ew->n_heads;
        s->freq = s->att + (size_t)threads * n;
        s->freq_swa = s->freq + hd2;
        rope_precompute_freqs(s->freq, hd, ew->rope_theta);
        rope_precompute_freqs(s->freq_swa, hd, ew->rope_theta_swa > 0.0f ? ew->rope_theta_swa : ew->rope_theta);
    }
    return TN_OK;
}

/* Self-attention of layer L over the n rows of `in` into s->ao (before the
 * output projection), with RoPE from freq (NULL: none). */
static void enc_attention(const EncoderWeights *ew, const EncLayer *L, const float *in, int n,
                          const float *freq, int half_window, EncScratch *s, ThreadPool *tp) {
    const int dim = ew->dim, hd = dim / ew->n_heads;
    const float corr[2] = { 0.0f, 0.0f };
    enc_linear(s->q, in, &L->q, dim, dim, n, tp);
    enc_linear(s->k, in, &L->k, dim, dim, n, tp);
    enc_linear(s->v, in, &L->v, dim, dim, n, tp);
    for (int k = 0; freq && k < n; k++)
        apply_rope_ex(s->q + (size_t)k * dim, s->k + (size_t)k * dim, freq, hd, k, ew->n_heads,
                      ew->n_heads, 1.0f, 0.0f, 1.0f, corr, ROPE_LAYOUT_NEOX);
    EncAttnArgs aa = { s->q, s->k, s->v, s->ao, s->att, n, dim, hd, ew->n_heads, half_window };
    threadpool_dispatch_chunked(tp, enc_attn_task, &aa, n * ew->n_heads, 1);
}

/* The FFN of layer L on the n rows of `in` into s->q (dim wide). */
static void enc_ffn(const EncLayer *L, int act, const float *in, int n, int dim, EncScratch *s,
                    ThreadPool *tp) {
    const int ff = L->ff;
    const size_t nf = (size_t)n * ff;
    if (act == ENC_ACT_GEGLU_ERF || act == ENC_ACT_GEGLU || (act == ENC_ACT_SWIGLU && !L->gate.w)) {
        /* modern-bert: one up projection of 2 * ff rows, value half first
         * (ggml_geglu / ggml_swiglu on the fused tensor, not swapped). */
        enc_linear(s->hu, in, &L->up, dim, 2 * ff, n, tp);
        for (int k = 0; k < n; k++) {
            const float *u = s->hu + (size_t)k * 2 * ff;
            float *o = s->hg + (size_t)k * ff;
            for (int i = 0; i < ff; i++) {
                const float a = u[i], g = u[ff + i];
                o[i] = act == ENC_ACT_SWIGLU ? a / (1.0f + expf(-a)) * g
                     : (act == ENC_ACT_GEGLU ? enc_gelu(a) : enc_gelu_erf(a)) * g;
            }
        }
        enc_linear(s->q, s->hg, &L->down, ff, dim, n, tp);
        return;
    }
    enc_linear(s->hu, in, &L->up, dim, ff, n, tp);
    if (L->gate.w) {
        enc_linear(s->hg, in, &L->gate, dim, ff, n, tp);
        tn_silu(s->hg, (int)nf);
        tn_vec_mul(s->hu, s->hu, s->hg, (int)nf);
    } else if (act == ENC_ACT_RELU) {
        for (size_t i = 0; i < nf; i++) s->hu[i] = s->hu[i] > 0.0f ? s->hu[i] : 0.0f;
    } else {
        for (size_t i = 0; i < nf; i++) s->hu[i] = enc_gelu(s->hu[i]);
    }
    enc_linear(s->q, s->hu, &L->down, ff, dim, n, tp);
}

/* One post-norm bert / nomic-bert layer on s->x. */
static void enc_layer_post(const EncoderWeights *ew, const EncLayer *L, int n, EncScratch *s,
                           ThreadPool *tp) {
    const int dim = ew->dim;
    enc_attention(ew, L, s->x, n, ew->rope ? s->freq : NULL, 0, s, tp);
    enc_linear(s->q, s->ao, &L->o, dim, dim, n, tp);
    enc_add_rows(s->x, s->q, n, dim);
    enc_norm_rows(s->x, n, dim, L->attn_norm_w, L->attn_norm_b, ew->eps);
    enc_ffn(L, ew->act, s->x, n, dim, s, tp);
    enc_add_rows(s->x, s->q, n, dim);
    enc_norm_rows(s->x, n, dim, L->out_norm_w, L->out_norm_b, ew->eps);
}

/* One pre-norm layer on s->x: x += attn(norm(x)); x += ffn(norm(x)).
 * ModernBERT's encoder layers (RoPE, windows) and the decision head's
 * blocks (rope 0, full attention, ReLU) both run here. */
static void enc_layer_pre(const EncoderWeights *ew, const EncLayer *L, int act, int rope, int n,
                          EncScratch *s, ThreadPool *tp) {
    const int dim = ew->dim;
    const size_t nd = (size_t)n * dim;
    float *t = s->t;
    memcpy(t, s->x, nd * sizeof(float));
    if (L->attn_norm_w) enc_norm_rows(t, n, dim, L->attn_norm_w, L->attn_norm_b, ew->eps);
    const float *freq = !rope ? NULL : L->swa ? s->freq_swa : s->freq;
    enc_attention(ew, L, t, n, freq, L->swa ? ew->swa_window / 2 : 0, s, tp);
    enc_linear(s->q, s->ao, &L->o, dim, dim, n, tp);
    enc_add_rows(s->x, s->q, n, dim);
    memcpy(s->ao, s->x, nd * sizeof(float));
    enc_norm_rows(s->ao, n, dim, L->out_norm_w, L->out_norm_b, ew->eps);
    enc_ffn(L, act, s->ao, n, dim, s, tp);
    enc_add_rows(s->x, s->q, n, dim);
}

/* The widest FFN of the encoder layers and of the decision head. */
static int enc_max_ff(const EncoderWeights *ew) {
    int ff = ew->ff;
    for (int l = 0; ew->decision && l < ew->decision->n_layers; l++)
        if (ew->decision->layers[l].ff > ff) ff = ew->decision->layers[l].ff;
    return ff;
}

/* Embeddings, every encoder layer and the final norm: s->x holds the n
 * final hidden rows afterwards. */
static TernaryError encoder_hidden(const EncoderWeights *ew, const int *tokens, int n, EncScratch *s,
                                   ThreadPool *tp) {
    const int dim = ew->dim;
    if (!tokens || n <= 0 || (!ew->rope && n > ew->n_pos)) return TN_ERR_INVALID_ARGS;
    for (int k = 0; k < n; k++) if (tokens[k] < 0 || tokens[k] >= ew->vocab) return TN_ERR_INVALID_ARGS;
    TernaryError e = enc_scratch(s, ew, n, enc_max_ff(ew), tp);
    if (e != TN_OK) return e;

    /* Step 1: embeddings and the embedding LayerNorm. */
    for (int k = 0; k < n; k++) {
        float *xk = s->x + (size_t)k * dim;
        memcpy(xk, ew->tok_embd + (size_t)tokens[k] * dim, (size_t)dim * sizeof(float));
        if (ew->type_row0) tn_vec_add(xk, xk, ew->type_row0, dim);
        if (ew->pos_embd) tn_vec_add(xk, xk, ew->pos_embd + (size_t)k * dim, dim);
        encoder_layernorm(xk, xk, ew->embd_norm_w, ew->embd_norm_b, dim, ew->eps);
    }

    /* Step 2: the layers, then ModernBERT's final norm. */
    for (int l = 0; l < ew->n_layers; l++) {
        if (ew->kind == ENC_KIND_MODERN) enc_layer_pre(ew, &ew->layers[l], ew->act, 1, n, s, tp);
        else enc_layer_post(ew, &ew->layers[l], n, s, tp);
    }
    if (ew->out_norm_w) enc_norm_rows(s->x, n, dim, ew->out_norm_w, NULL, ew->eps);
    return TN_OK;
}

/* Mean of the n rows of x (pooling MEAN), or row 0 (CLS) / n-1 (LAST). */
static void enc_pool(float *out, const float *x, int n, int dim, int pooling) {
    if (pooling == ENC_POOL_CLS) {
        memcpy(out, x, (size_t)dim * sizeof(float));
    } else if (pooling == ENC_POOL_LAST) {
        memcpy(out, x + (size_t)(n - 1) * dim, (size_t)dim * sizeof(float));
    } else {
        memset(out, 0, (size_t)dim * sizeof(float));
        for (int k = 0; k < n; k++) tn_vec_add(out, out, x + (size_t)k * dim, dim);
        tn_vec_scale(out, 1.0f / (float)n, dim);
    }
}

TernaryError encoder_embed(const EncoderWeights *ew, const int *tokens, int n, int pooling,
                           float *out, ThreadPool *tp) {
    if (!out) return TN_ERR_INVALID_ARGS;
    EncScratch s;
    TernaryError e = encoder_hidden(ew, tokens, n, &s, tp);
    if (e != TN_OK) return e;
    enc_pool(out, s.x, n, ew->dim, pooling);
    return TN_OK;
}

TernaryError encoder_rank(const EncoderWeights *ew, const int *tokens, int n, float *out,
                          ThreadPool *tp) {
    const EncRankHead *r = ew ? ew->rank : NULL;
    if (!r || !r->cls_out.w) return TN_ERR_UNSUPPORTED;
    if (!out) return TN_ERR_INVALID_ARGS;
    EncScratch s;
    TernaryError e = encoder_hidden(ew, tokens, n, &s, tp);
    if (e != TN_OK) return e;
    const int dim = ew->dim;
    /* Step 1: pool, then cls -> activation -> cls_norm (llama.cpp's order). */
    float *p = s.q, *h = s.k;
    enc_pool(p, s.x, n, dim, r->pooling);
    if (r->cls.w) {
        enc_linear(h, p, &r->cls, dim, dim, 1, tp);
        for (int i = 0; i < dim; i++)
            h[i] = r->act == ENC_RANK_ACT_GELU ? enc_gelu_erf(h[i])
                 : r->act == ENC_RANK_ACT_SILU ? h[i] / (1.0f + expf(-h[i])) : tanhf(h[i]);
        if (r->cls_norm_w) encoder_layernorm(h, h, r->cls_norm_w, r->cls_norm_b, dim, ew->eps);
        p = h;
    }
    /* Step 2: the output projection. */
    enc_linear(out, p, &r->cls_out, dim, r->n_out, 1, tp);
    return TN_OK;
}

TernaryError encoder_decide(const EncoderWeights *ew, const int *tokens, int n, int qtype,
                            const int *rows, int n_rows, float *out, ThreadPool *tp) {
    const EncDecisionHead *d = ew ? ew->decision : NULL;
    if (!d) return TN_ERR_UNSUPPORTED;
    if (qtype < 0 || qtype >= ENC_DECISION_TYPES || !rows || n_rows <= 0 || !out) return TN_ERR_INVALID_ARGS;
    for (int i = 0; i < n_rows; i++) if (rows[i] < 0 || rows[i] >= n) return TN_ERR_INVALID_ARGS;
    EncScratch s;
    TernaryError e = encoder_hidden(ew, tokens, n, &s, tp);
    if (e != TN_OK) return e;
    const int dim = ew->dim;
    /* Step 1: the question type's row, then the head's blocks (no RoPE,
     * full attention, ReLU). */
    for (int k = 0; k < n; k++)
        tn_vec_add(s.x + (size_t)k * dim, s.x + (size_t)k * dim, d->type_rows + (size_t)qtype * dim, dim);
    for (int l = 0; l < d->n_layers; l++) enc_layer_pre(ew, &d->layers[l], ENC_ACT_RELU, 0, n, &s, tp);
    /* Step 2: the scorer at the rows read. llama.cpp scores every row with
     * each type's head and the server reads column qtype at the markers;
     * the scorer is per row, so only those rows are computed here. */
    float *h = s.q, *g = s.k;
    for (int i = 0; i < n_rows; i++) {
        encoder_layernorm(h, s.x + (size_t)rows[i] * dim, d->cls_norm_w, d->cls_norm_b, dim, ew->eps);
        enc_linear(g, h, &d->cls, dim, dim, 1, tp);
        for (int j = 0; j < dim; j++) g[j] = enc_gelu_erf(g[j]);
        enc_linear(out + i, g, &d->cls_out, dim, 1, 1, tp);
    }
    return TN_OK;
}

void encoder_weights_free(EncoderWeights *ew) {
    if (!ew) return;
    if (ew->decision) {
        free(ew->decision->layers);
        free((char *)ew->decision->tmpl);
    }
    free(ew->decision);
    free(ew->rank);
    free(ew->layers);
    free(ew);
}
