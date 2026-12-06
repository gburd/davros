/*
 * gemma3n.c: Gemma 3n's AltUp streams and LAuReL around Gemma 4's layer
 * (see transformer/gemma3n.h), written from llama.cpp's gemma3n.cpp
 * (altup_predict, altup_correct, laurel and the layer loop) and checked
 * against transformers' Gemma3nTextAltUp and Gemma3nTextDecoderLayer.
 *
 * Stream 0 of a row lives in the caller's x (s->x, sb->x), so the
 * attention and FFN paths read and update it as for every other model;
 * streams 1..n-1 live in alt ([rows][n - 1][dim]).
 */
#include "transformer/gemma3n.h"
#include "core/run_state.h"
#include "transformer/attention.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/ffn.h"
#include "transformer/gemma4.h"
#include "math/simd_dispatch.h"
#include "memory/thread_buf.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Every step's scratch: the predictions and the per-row router values. */
static TN_THREAD_LOCAL TnThreadBuf s_g3n_buf;

void gemma3n_weights_free(Gemma3nWeights *g) {
    if (!g) return;
    free(g->proj); free(g->proj_type); free(g->unembd); free(g->unembd_type);
    free(g->router); free(g->router_type); free(g->router_norm);
    free(g->predict_coef); free(g->correct_coef); free(g->correct_scale);
    free(g->laurel_l); free(g->laurel_r); free(g->laurel_l_type); free(g->laurel_r_type);
    free(g->laurel_norm);
    free(g);
}

/* GELU, tanh form (ggml_gelu), in place over n values. */
static void gelu_tanh(float *x, size_t n) {
    const float c = 0.79788456080286535587989211986876f, a = 0.044715f;
    for (size_t i = 0; i < n; i++) {
        const float v = x[i];
        x[i] = 0.5f * v * (1.0f + tanhf(c * v * (1.0f + a * v * v)));
    }
}

/* The root mean square of n values. */
static float rms_of(const float *x, int n) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    return (float)sqrt(ss / n);
}

/* v *= target / max(rms(v), sqrt(1e-5)): transformers' rescale of a
 * projected stream to stream 0's magnitude (llama.cpp's L2 norms give
 * the same ratio; transformers floors the mean square at 1e-5). */
static void rescale_to(float *v, float target, int n) {
    const float r = fmaxf(rms_of(v, n), sqrtf(1e-5f));
    tn_vec_scale(v, target / r, n);
}

/*
 * The router's tanh modalities of n rows of x ([n][dim]) into m
 * ([n][altup_n]): tanh(router x rmsnorm(x, router_norm) / dim). tmp holds
 * [n][dim] floats.
 */
static void router_modalities(float *m, float *tmp, const float *x, int n, int l,
                              const Config *cfg, const Gemma3nWeights *g, ThreadPool *tp) {
    const int dim = cfg->dim, na = cfg->altup_n;
    for (int k = 0; k < n; k++) {
        float *t = tmp + (size_t)k * dim;
        tn_rmsnorm(t, x + (size_t)k * dim, g->router_norm[l], dim, cfg->rms_norm_eps);
        tn_vec_scale(t, 1.0f / (float)dim, dim);
    }
    tn_dense_matmul_dispatch_batch(m, tmp, g->router[l], g->router_type[l], dim, na, n, tp);
    for (int i = 0; i < n * na; i++) m[i] = tanhf(m[i]);
}

/* Stream j of row k: x's row for j = 0, else its slot in alt. */
static float *stream_of(float *x, float *alt, int k, int j, const Config *cfg) {
    const size_t dim = (size_t)cfg->dim, ns = (size_t)cfg->altup_n - 1;
    return j == 0 ? x + (size_t)k * dim : alt + ((size_t)k * ns + (size_t)(j - 1)) * dim;
}

TernaryError gemma3n_streams_begin(float *alt, const float *x, int n, const Config *cfg,
                                   const TransformerWeights *w, ThreadPool *tp) {
    const int dim = cfg->dim, ns = cfg->altup_n - 1;
    const Gemma3nWeights *g = w->g3n;
    float *col = (float *)tn_thread_buf(&s_g3n_buf, (size_t)n * (size_t)dim * sizeof(float));
    if (!col) return TN_ERR_OOM;
    for (int j = 0; j < ns; j++) {
        tn_dense_matmul_dispatch_batch(col, x, g->proj[j], g->proj_type[j], dim, dim, n, tp);
        for (int k = 0; k < n; k++) {
            float *d = alt + ((size_t)k * ns + (size_t)j) * dim;
            memcpy(d, col + (size_t)k * dim, (size_t)dim * sizeof(float));
            rescale_to(d, rms_of(x + (size_t)k * dim, dim), dim);
        }
    }
    return TN_OK;
}

TernaryError gemma3n_streams_end(float *x, float *alt, int n, const Config *cfg,
                                 const TransformerWeights *w, ThreadPool *tp) {
    const int dim = cfg->dim, ns = cfg->altup_n - 1;
    const Gemma3nWeights *g = w->g3n;
    float *buf = (float *)tn_thread_buf(&s_g3n_buf, 2 * (size_t)n * (size_t)dim * sizeof(float));
    if (!buf) return TN_ERR_OOM;
    float *in = buf, *out = buf + (size_t)n * dim;

    /* Step 1: each stream past the first through its unembedding,
     * rescaled to stream 0's RMS, back into its slot. */
    for (int j = 1; j <= ns; j++) {
        for (int k = 0; k < n; k++)
            memcpy(in + (size_t)k * dim, stream_of(x, alt, k, j, cfg), (size_t)dim * sizeof(float));
        tn_dense_matmul_dispatch_batch(out, in, g->unembd[j - 1], g->unembd_type[j - 1], dim, dim,
                                       n, tp);
        for (int k = 0; k < n; k++) {
            float *o = out + (size_t)k * dim;
            rescale_to(o, rms_of(x + (size_t)k * dim, dim), dim);
            memcpy(stream_of(x, alt, k, j, cfg), o, (size_t)dim * sizeof(float));
        }
    }

    /* Step 2: the mean of all the streams into stream 0. */
    for (int k = 0; k < n; k++) {
        float *xk = x + (size_t)k * dim;
        for (int j = 1; j <= ns; j++) tn_vec_add(xk, xk, stream_of(x, alt, k, j, cfg), dim);
        tn_vec_scale(xk, 1.0f / (float)cfg->altup_n, dim);
    }
    return TN_OK;
}

/*
 * AltUp's predict step for n rows: every stream j becomes s_j + sum_i
 * C[j][i] s_i, where C (altup_n x altup_n, row j at C + j * altup_n) is
 * predict_coef times the router's modalities on stream 0. The predicted
 * streams go to pred ([n][altup_n][dim]); stream 0's prediction also
 * replaces x's row, and the others alt's. scratch holds [n][dim] floats,
 * mod [n][altup_n] and coef [altup_n^2].
 */
static void altup_predict(float *pred, float *x, float *alt, float *scratch, float *mod, int n,
                          int l, const Config *cfg, const Gemma3nWeights *g, ThreadPool *tp) {
    const int dim = cfg->dim, na = cfg->altup_n;
    router_modalities(mod, scratch, x, n, l, cfg, g, tp);
    for (int k = 0; k < n; k++) {
        /* predict_coef is [na * na][na] (a row per coefficient), so
         * coef[c] = row c . m, and C[j][i] = coef[j * na + i] (llama.cpp's
         * mul_mat of the permuted streams by the reshaped coefficients;
         * transformers' permute (0, 1, 3, 2) then matmul). na <= 8 (the
         * loader's limit). */
        float coef[64];
        const float *m = mod + (size_t)k * na;
        for (int c = 0; c < na * na; c++) {
            float acc = 0.0f;
            for (int i = 0; i < na; i++) acc += g->predict_coef[l][(size_t)c * na + i] * m[i];
            coef[c] = acc;
        }
        float *pk = pred + (size_t)k * na * dim;
        for (int j = 0; j < na; j++) {
            float *pj = pk + (size_t)j * dim;
            memcpy(pj, stream_of(x, alt, k, j, cfg), (size_t)dim * sizeof(float));
            for (int i = 0; i < na; i++) {
                const float cji = coef[j * na + i];
                const float *si = stream_of(x, alt, k, i, cfg);
                for (int d = 0; d < dim; d++) pj[d] += cji * si[d];
            }
        }
    }
    for (int k = 0; k < n; k++)
        for (int j = 0; j < na; j++)
            memcpy(stream_of(x, alt, k, j, cfg), pred + ((size_t)k * na + (size_t)j) * dim,
                   (size_t)dim * sizeof(float));
}

/*
 * LAuReL for n rows of x (the predicted stream 0) into lau ([n][dim]):
 * h + laurel_post_norm(laurel_r(laurel_l(h))) with h = attn_norm(x).
 * low holds [n][rank] floats.
 */
static void laurel(float *lau, float *low, const float *x, int n, int l, const Config *cfg,
                   const TransformerWeights *w, ThreadPool *tp) {
    const int dim = cfg->dim;
    const Gemma3nWeights *g = w->g3n;
    float *h = lau;
    for (int k = 0; k < n; k++)
        tn_rmsnorm(h + (size_t)k * dim, x + (size_t)k * dim, w->rms_att_weight[l], dim,
                   cfg->rms_norm_eps);
    tn_dense_matmul_dispatch_batch(low, h, g->laurel_l[l], g->laurel_l_type[l], dim,
                                   g->laurel_rank, n, tp);
    float *back = low + (size_t)n * g->laurel_rank;
    tn_dense_matmul_dispatch_batch(back, low, g->laurel_r[l], g->laurel_r_type[l], g->laurel_rank,
                                   dim, n, tp);
    for (int k = 0; k < n; k++) {
        float *bk = back + (size_t)k * dim;
        tn_rmsnorm(bk, bk, g->laurel_norm[l], dim, cfg->rms_norm_eps);
        tn_vec_add(h + (size_t)k * dim, h + (size_t)k * dim, bk, dim);
    }
}

/*
 * AltUp's correct step and the per-layer embedding, for n rows: x holds
 * the layer's output for stream 0 (y); every stream j becomes pred_j +
 * (cc_j + 1) * (y - pred_0), cc = correct_coef times the router's
 * modalities on y; then streams 1 and up add post_norm(proj(GELU(
 * inp_gate(corr_0 * correct_scale)) * ple_l)). scratch holds 2 [n][dim]
 * and an [n][ple_dim] floats, mod [n][altup_n].
 */
static void altup_correct(float *x, float *alt, const float *pred, const float *ple,
                          float *scratch, float *mod, int n, int l, const Config *cfg,
                          const TransformerWeights *w, ThreadPool *tp) {
    const int dim = cfg->dim, na = cfg->altup_n, pd = cfg->ple_dim;
    const Gemma3nWeights *g = w->g3n;
    const Gemma4Weights *g4 = w->g4;
    float *a = scratch, *b = scratch + (size_t)n * dim, *gate = b + (size_t)n * dim;

    /* Step 1: the correction of every stream. */
    router_modalities(mod, a, x, n, l, cfg, g, tp);
    for (int k = 0; k < n; k++) {
        const float *pk = pred + (size_t)k * na * dim, *m = mod + (size_t)k * na;
        float *inno = a + (size_t)k * dim;
        const float *y = x + (size_t)k * dim;
        for (int d = 0; d < dim; d++) inno[d] = y[d] - pk[d];
        for (int j = 0; j < na; j++) {
            float cc = 1.0f;
            for (int i = 0; i < na; i++) cc += g->correct_coef[l][(size_t)j * na + i] * m[i];
            float *sj = stream_of(x, alt, k, j, cfg);
            const float *pj = pk + (size_t)j * dim;
            for (int d = 0; d < dim; d++) sj[d] = pj[d] + cc * inno[d];
        }
    }

    /* Step 2: the per-layer embedding, from the corrected stream 0, into
     * streams 1 and up. */
    const size_t width = (size_t)cfg->n_layers * (size_t)pd;
    for (int k = 0; k < n; k++)
        tn_vec_mul(a + (size_t)k * dim, x + (size_t)k * dim, g->correct_scale[l], dim);
    tn_dense_matmul_dispatch_batch(gate, a, g4->gate[l], g4->gate_type[l], dim, pd, n, tp);
    gelu_tanh(gate, (size_t)n * (size_t)pd);
    for (int k = 0; k < n; k++)
        tn_vec_mul(gate + (size_t)k * pd, gate + (size_t)k * pd,
                   ple + (size_t)k * width + (size_t)l * (size_t)pd, pd);
    tn_dense_matmul_dispatch_batch(b, gate, g4->proj[l], g4->proj_type[l], pd, dim, n, tp);
    for (int k = 0; k < n; k++) {
        float *bk = b + (size_t)k * dim;
        tn_rmsnorm(bk, bk, g4->post_norm[l], dim, cfg->rms_norm_eps);
        for (int j = 1; j < na; j++) {
            float *sj = stream_of(x, alt, k, j, cfg);
            tn_vec_add(sj, sj, bk, dim);
        }
    }
}

/* The scratch of one layer over n rows: the predictions, LAuReL's output
 * and low-rank rows, and the correct step's. NULL on OOM. */
static float *layer_scratch(int n, const Config *cfg, const Gemma3nWeights *g, float **pred,
                            float **lau, float **low, float **mod, float **corr) {
    const size_t dim = (size_t)cfg->dim, na = (size_t)cfg->altup_n, rn = (size_t)n;
    const size_t f_pred = rn * na * dim, f_lau = rn * dim;
    const size_t f_low = rn * ((size_t)g->laurel_rank + dim), f_mod = rn * na;
    const size_t f_corr = 2 * rn * dim + rn * (size_t)cfg->ple_dim;
    float *p = (float *)tn_thread_buf(&s_g3n_buf, (f_pred + f_lau + f_low + f_mod + f_corr) *
                                                     sizeof(float));
    if (!p) return NULL;
    *pred = p;
    *lau = *pred + f_pred;
    *low = *lau + f_lau;
    *mod = *low + f_low;
    *corr = *mod + f_mod;
    return p;
}

/* x = (x + lau) / sqrt(2) over n rows: the attention's residual and
 * LAuReL averaged. */
static void merge_laurel(float *x, const float *lau, int n, int dim) {
    tn_vec_add(x, x, lau, n * dim);
    tn_vec_scale(x, 1.0f / sqrtf(2.0f), n * dim);
}

TernaryError gemma3n_layer(RunState *s, float *alt, const float *ple, int l, int pos,
                           const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                           ThreadPool *tp) {
    float *pred, *lau, *low, *mod, *corr;
    if (!layer_scratch(1, cfg, w->g3n, &pred, &lau, &low, &mod, &corr)) return TN_ERR_OOM;
    altup_predict(pred, s->x, alt, corr, mod, 1, l, cfg, w->g3n, tp);
    laurel(lau, low, s->x, 1, l, cfg, w, tp);
    attention_forward(s, w, cfg, mc, l, pos, tp);
    merge_laurel(s->x, lau, 1, cfg->dim);
    TernaryError e = ffn_forward(s, w, cfg, mc, l, tp);
    if (e != TN_OK) return e;
    altup_correct(s->x, alt, pred, ple, corr, mod, 1, l, cfg, w, tp);
    return TN_OK;
}

TernaryError gemma3n_layer_rows(RunState *const *states, const int *pos_arr,
                                SpecBatchScratch *sb, float *alt, const float *ple, int n, int l,
                                const Config *cfg, const TransformerWeights *w,
                                const MoEConfig *mc, ThreadPool *tp) {
    float *pred, *lau, *low, *mod, *corr;
    if (!layer_scratch(n, cfg, w->g3n, &pred, &lau, &low, &mod, &corr)) return TN_ERR_OOM;
    altup_predict(pred, sb->x, alt, corr, mod, n, l, cfg, w->g3n, tp);
    laurel(lau, low, sb->x, n, l, cfg, w, tp);
    TernaryError e = attention_forward_multi(states, pos_arr, sb, w, cfg, mc, l, n, tp);
    if (e != TN_OK) return e;
    merge_laurel(sb->x, lau, n, cfg->dim);
    e = ffn_forward_batch(states[0], sb, w, cfg, mc, l, n, tp);
    if (e != TN_OK) return e;
    altup_correct(sb->x, alt, pred, ple, corr, mod, n, l, cfg, w, tp);
    return TN_OK;
}
