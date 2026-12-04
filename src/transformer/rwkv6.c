/*
 * transformer/rwkv6.c — RWKV-6 one position at a time. Design:
 * include/transformer/rwkv6.h.
 */

#include "transformer/rwkv6.h"
#include "memory/thread_buf.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/encoder.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void rwkv6_weights_free(Rwkv6Weights *rw) {
    if (!rw) return;
    free(rw->layers);
    free(rw);
}

static float sigmoidf(float v) { return 1.0f / (1.0f + expf(-v)); }

/* out[d] = W x for one row: x of n, W [d][n] of type t. */
static void mv(float *out, const float *x, const uint8_t *w, int t, int n, int d,
               ThreadPool *tp) {
    tn_dense_matmul_dispatch_batch(out, x, (const tn_i8 *)w, t, n, d, 1, tp);
}

/* The scratch of one forward, per calling thread: dim-sized rows, the
 * token-shift LoRA's 5 x extra and the decay LoRA's and the FFN's rows. */
static TN_THREAD_LOCAL TnThreadBuf s_rwkv6;

enum { R6_XW, R6_XK, R6_XV, R6_XR, R6_XG, R6_XXX, R6_R, R6_K, R6_V, R6_G, R6_W, R6_Y, R6_N };

/* The WKV-6 recurrence on head h's state S [hs][hs] (rwkv6.h; row i the key
 * channel): y_j = sum_i r_i (u_i k_i v_j + S_ij), S_ij = S_ij w_i + k_i v_j. */
static void wkv6_head(float *S, int hs, const float *r, const float *w, const float *k,
                      const float *v, const float *u, float *y) {
    for (int j = 0; j < hs; j++) y[j] = 0.0f;
    for (int i = 0; i < hs; i++) {
        float *row = S + (size_t)i * hs;
        const float ri = r[i], ki = k[i], uki = u[i] * ki, wi = w[i];
        for (int j = 0; j < hs; j++) {
            const float kv = ki * v[j];
            y[j] += ri * (uki * v[j] + row[j]);
            row[j] = row[j] * wi + kv;
        }
    }
}

/* The time mix of layer l on its normed input a (rwkv6.h). out [dim]; lora
 * holds 5 x extra (and the decay rank, which is reused after). */
static void time_mix(float *out, const float *a, float *prev, float *S, const Rwkv6Layer *L,
                     const Rwkv6Weights *rw, float *buf, float *lora, ThreadPool *tp) {
    const int D = rw->dim, hs = rw->head_size, nh = D / hs, E = rw->n_extra;
    float *b[R6_N];
    for (int i = 0; i < R6_N; i++) b[i] = buf + (size_t)i * D;
    /* Step 1: sx = prev - a; the data-dependent lerps (LoRA over xxx). */
    float *sx = out;   /* out is free until the last step */
    for (int i = 0; i < D; i++) sx[i] = prev[i] - a[i];
    for (int i = 0; i < D; i++) b[R6_XXX][i] = a[i] + sx[i] * L->lerp_x[i];
    mv(lora, b[R6_XXX], L->w1, L->w1_t, D, 5 * E, tp);
    for (int i = 0; i < 5 * E; i++) lora[i] = tanhf(lora[i]);
    for (int m = 0; m < 5; m++) {
        const float *w2 = L->w2 + (size_t)m * D * E, *t = lora + (size_t)m * E;
        float *xm = b[R6_XW + m];
        for (int i = 0; i < D; i++) {
            float acc = 0.0f;
            for (int e = 0; e < E; e++) acc += w2[(size_t)i * E + e] * t[e];
            xm[i] = a[i] + sx[i] * (acc + L->lerp[(size_t)m * D + i]);
        }
    }
    memcpy(prev, a, (size_t)D * sizeof(float));
    /* Step 2: r, k, v, the gate and the decay. */
    mv(b[R6_R], b[R6_XR], L->wr, L->wr_t, D, D, tp);
    mv(b[R6_K], b[R6_XK], L->wk, L->wk_t, D, D, tp);
    mv(b[R6_V], b[R6_XV], L->wv, L->wv_t, D, D, tp);
    mv(b[R6_G], b[R6_XG], L->wg, L->wg_t, D, D, tp);
    for (int i = 0; i < D; i++) b[R6_G][i] *= sigmoidf(b[R6_G][i]);
    mv(lora, b[R6_XW], L->d1, L->d1_t, D, rw->n_decay, tp);
    for (int i = 0; i < rw->n_decay; i++) lora[i] = tanhf(lora[i]);
    mv(b[R6_W], lora, L->d2, L->d2_t, rw->n_decay, D, tp);
    for (int i = 0; i < D; i++) b[R6_W][i] = expf(-expf(b[R6_W][i] + L->decay[i]));
    /* Step 3: per head, the recurrence and its group norm; then the gate. */
    for (int h = 0; h < nh; h++) {
        const size_t o = (size_t)h * hs;
        float *y = b[R6_Y] + o;
        wkv6_head(S + (size_t)h * hs * hs, hs, b[R6_R] + o, b[R6_W] + o, b[R6_K] + o,
                  b[R6_V] + o, L->first + o, y);
        encoder_layernorm(y, y, L->ln + o, L->ln_b + o, hs, 64e-5f);
    }
    for (int i = 0; i < D; i++) b[R6_Y][i] *= b[R6_G][i];
    mv(out, b[R6_Y], L->wo, L->wo_t, D, D, tp);
}

/* The channel mix of layer l on its normed input f. out [dim]; hid [ffn];
 * xk, xr [dim]. */
static void channel_mix(float *out, const float *f, float *prev, const Rwkv6Layer *L,
                        const Rwkv6Weights *rw, float *xk, float *xr, float *hid,
                        ThreadPool *tp) {
    const int D = rw->dim;
    for (int i = 0; i < D; i++) {
        const float sx = prev[i] - f[i];
        xk[i] = f[i] + sx * L->cm_lerp_k[i];
        xr[i] = f[i] + sx * L->cm_lerp_r[i];
    }
    memcpy(prev, f, (size_t)D * sizeof(float));
    mv(hid, xk, L->ck, L->ck_t, D, rw->ffn, tp);
    for (int i = 0; i < rw->ffn; i++) hid[i] = hid[i] > 0.0f ? hid[i] * hid[i] : 0.0f;
    mv(out, hid, L->cv, L->cv_t, rw->ffn, D, tp);
    mv(xk, xr, L->cr, L->cr_t, D, D, tp);
    for (int i = 0; i < D; i++) out[i] *= sigmoidf(xk[i]);
}

TernaryError rwkv6_forward(float *x, int pos, const Rwkv6Weights *rw, Rwkv7State *st,
                           ThreadPool *tp) {
    if (!x || !rw || !st || pos < 0 || (pos != 0 && pos != st->pos)) return TN_ERR_INVALID_ARGS;
    const int D = rw->dim;
    if (pos == 0) {
        memset(st->att_prev, 0, (size_t)rw->n_layers * (size_t)D * sizeof(float));
        memset(st->ffn_prev, 0, (size_t)rw->n_layers * (size_t)D * sizeof(float));
        memset(st->wkv, 0, (size_t)rw->n_layers * (size_t)D * (size_t)rw->head_size *
                               sizeof(float));
    }
    const int lw = 5 * rw->n_extra > rw->n_decay ? 5 * rw->n_extra : rw->n_decay;
    const size_t nf = (size_t)(R6_N + 4) * D + (size_t)lw + (size_t)rw->ffn;
    float *buf = (float *)tn_thread_buf(&s_rwkv6, nf * sizeof(float));
    if (!buf) return TN_ERR_OOM;
    float *nx = buf + (size_t)R6_N * D, *mix = nx + D, *xk = mix + D, *xr = xk + D;
    float *lora = xr + D, *hid = lora + lw;
    encoder_layernorm(x, x, rw->emb_norm, rw->emb_norm_b, D, rw->norm_eps);
    for (int l = 0; l < rw->n_layers; l++) {
        const Rwkv6Layer *L = &rw->layers[l];
        float *ap = st->att_prev + (size_t)l * D, *fp = st->ffn_prev + (size_t)l * D;
        float *S = st->wkv + (size_t)l * D * rw->head_size;
        encoder_layernorm(nx, x, L->att_norm, L->att_norm_b, D, rw->norm_eps);
        time_mix(mix, nx, ap, S, L, rw, buf, lora, tp);
        for (int i = 0; i < D; i++) x[i] += mix[i];
        encoder_layernorm(nx, x, L->ffn_norm, L->ffn_norm_b, D, rw->norm_eps);
        channel_mix(mix, nx, fp, L, rw, xk, xr, hid, tp);
        for (int i = 0; i < D; i++) x[i] += mix[i];
        if (rw->rescale_every > 0 && (l + 1) % rw->rescale_every == 0)
            for (int i = 0; i < D; i++) x[i] *= 0.5f;
    }
    st->pos = pos + 1;
    return TN_OK;
}
