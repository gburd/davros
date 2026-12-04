/*
 * transformer/rwkv7.c — RWKV-7 one position at a time. Design:
 * include/transformer/rwkv7.h.
 */

#include "transformer/rwkv7.h"
#include "transformer/rwkv6.h"
#include "memory/aligned_alloc.h"
#include "memory/safe_alloc.h"
#include "memory/thread_buf.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/encoder.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

void rwkv7_weights_free(Rwkv7Weights *rw) {
    if (!rw) return;
    rwkv6_weights_free(rw->v6);
    free(rw->layers);
    free(rw);
}

static long long wkv_floats(const Rwkv7Weights *rw) {
    return (long long)rw->n_layers * rw->dim * rw->head_size;
}

long long rwkv7_state_bytes(const Rwkv7Weights *rw) {
    return (2LL * rw->n_layers * rw->dim + wkv_floats(rw)) * (long long)sizeof(float);
}

void rwkv7_state_free(Rwkv7State *st) {
    if (!st) return;
    tn_aligned_free(st->att_prev);
    tn_aligned_free(st->ffn_prev);
    tn_aligned_free(st->wkv);
    free(st);
}

static float *zbuf(long long n) {
    if (n <= 0 || tn_alloc_too_large((size_t)n, sizeof(float))) return NULL;
    return (float *)tn_aligned_calloc((size_t)n, sizeof(float), TN_SIMD_ALIGN);
}

TernaryError rwkv7_state_alloc(Rwkv7State **out, const Rwkv7Weights *rw) {
    if (!out || !rw || rw->n_layers <= 0 || rw->dim <= 0) return TN_ERR_INVALID_ARGS;
    Rwkv7State *st = (Rwkv7State *)calloc(1, sizeof(*st));
    if (!st) return TN_ERR_OOM;
    st->att_prev = zbuf((long long)rw->n_layers * rw->dim);
    st->ffn_prev = zbuf((long long)rw->n_layers * rw->dim);
    st->wkv = zbuf(wkv_floats(rw));
    if (!st->att_prev || !st->ffn_prev || !st->wkv) {
        rwkv7_state_free(st);
        return TN_ERR_OOM;
    }
    *out = st;
    return TN_OK;
}

static void state_reset(const Rwkv7Weights *rw, Rwkv7State *st) {
    memset(st->att_prev, 0, (size_t)rw->n_layers * (size_t)rw->dim * sizeof(float));
    memset(st->ffn_prev, 0, (size_t)rw->n_layers * (size_t)rw->dim * sizeof(float));
    memset(st->wkv, 0, (size_t)wkv_floats(rw) * sizeof(float));
    st->pos = 0;
}

static float sigmoidf(float v) { return 1.0f / (1.0f + expf(-v)); }

/* out[d] = W x for one row: x of n, W [d][n] of type t. */
static void mv(float *out, const float *x, const uint8_t *w, int t, int n, int d,
               ThreadPool *tp) {
    tn_dense_matmul_dispatch_batch(out, x, (const tn_i8 *)w, t, n, d, 1, tp);
}

/* The scratch of one forward, per calling thread: dim-sized rows and the
 * widest LoRA and FFN rows. */
static TN_THREAD_LOCAL TnThreadBuf s_rwkv7;

enum { R7_XR, R7_XW, R7_XK, R7_XV, R7_XA, R7_XG, R7_R, R7_W, R7_K, R7_V, R7_A, R7_G, R7_KK,
       R7_Y, R7_O, R7_T, R7_N };

/* The WKV-7 recurrence on head h's state S [hs][hs] (rwkv7.h), y = S r. */
static void wkv7_head(float *S, int hs, const float *r, const float *w, const float *k,
                      const float *v, const float *kk, const float *a, float *y) {
    for (int i = 0; i < hs; i++) {
        float *row = S + (size_t)i * hs;
        float sa = 0.0f;
        for (int j = 0; j < hs; j++) sa -= kk[j] * row[j];
        float acc = 0.0f;
        for (int j = 0; j < hs; j++) {
            row[j] = row[j] * w[j] + v[i] * k[j] + sa * (kk[j] * a[j]);
            acc += row[j] * r[j];
        }
        y[i] = acc;
    }
}

/* The time mix of layer l on its normed input a (rwkv7.h); v_first holds the
 * first layer's v (written by layer 0). out [dim]. */
static void time_mix(float *out, const float *a, float *prev, float *S, const Rwkv7Layer *L,
                     const Rwkv7Weights *rw, int l, float *v_first, float *buf, float *lora,
                     ThreadPool *tp) {
    const int D = rw->dim, hs = rw->head_size, nh = D / hs;
    float *b[R7_N];
    for (int i = 0; i < R7_N; i++) b[i] = buf + (size_t)i * D;
    /* Step 1: the six lerps toward the previous position's input. */
    for (int m = 0; m < 6; m++)
        for (int i = 0; i < D; i++) b[m][i] = a[i] + (prev[i] - a[i]) * L->lerp[(size_t)m * D + i];
    memcpy(prev, a, (size_t)D * sizeof(float));
    /* Step 2: r, k, v and the LoRA terms. */
    mv(b[R7_R], b[R7_XR], L->wr, L->wr_t, D, D, tp);
    mv(b[R7_K], b[R7_XK], L->wk, L->wk_t, D, D, tp);
    mv(b[R7_V], b[R7_XV], L->wv, L->wv_t, D, D, tp);
    mv(lora, b[R7_XW], L->w1, L->w1_t, D, rw->n_decay, tp);
    for (int i = 0; i < rw->n_decay; i++) lora[i] = tanhf(lora[i]);
    mv(b[R7_W], lora, L->w2, L->w2_t, rw->n_decay, D, tp);
    for (int i = 0; i < D; i++) b[R7_W][i] = expf(-0.606531f * sigmoidf(b[R7_W][i] + L->w0[i]));
    mv(lora, b[R7_XA], L->a1, L->a1_t, D, rw->n_iclr, tp);
    mv(b[R7_A], lora, L->a2, L->a2_t, rw->n_iclr, D, tp);
    for (int i = 0; i < D; i++) b[R7_A][i] = sigmoidf(b[R7_A][i] + L->a0[i]);
    mv(lora, b[R7_XG], L->g1, L->g1_t, D, rw->n_gate, tp);
    for (int i = 0; i < rw->n_gate; i++) lora[i] = sigmoidf(lora[i]);
    mv(b[R7_G], lora, L->g2, L->g2_t, rw->n_gate, D, tp);
    if (l == 0) {
        memcpy(v_first, b[R7_V], (size_t)D * sizeof(float));
    } else {
        mv(lora, b[R7_XV], L->v1, L->v1_t, D, rw->n_vres, tp);
        mv(b[R7_T], lora, L->v2, L->v2_t, rw->n_vres, D, tp);
        for (int i = 0; i < D; i++)
            b[R7_V][i] += (v_first[i] - b[R7_V][i]) * sigmoidf(b[R7_T][i] + L->v0[i]);
    }
    /* Step 3: kk = per-head L2-normalized k * k_k; k += (a - 1) * k * k_a. */
    for (int h = 0; h < nh; h++) {
        float *kk = b[R7_KK] + (size_t)h * hs;
        const float *k = b[R7_K] + (size_t)h * hs, *kkw = L->k_k + (size_t)h * hs;
        double ss = 0.0;
        for (int j = 0; j < hs; j++) { kk[j] = k[j] * kkw[j]; ss += (double)kk[j] * kk[j]; }
        const float sc = 1.0f / fmaxf(sqrtf((float)ss), 1e-12f);
        for (int j = 0; j < hs; j++) kk[j] *= sc;
    }
    for (int i = 0; i < D; i++) b[R7_K][i] += (b[R7_A][i] - 1.0f) * b[R7_K][i] * L->k_a[i];
    /* Step 4: per head, the recurrence, its group norm and the bonus. */
    for (int h = 0; h < nh; h++) {
        const size_t o = (size_t)h * hs;
        float *y = b[R7_Y] + o;
        wkv7_head(S + (size_t)h * hs * hs, hs, b[R7_R] + o, b[R7_W] + o, b[R7_K] + o,
                  b[R7_V] + o, b[R7_KK] + o, b[R7_A] + o, y);
        encoder_layernorm(y, y, L->ln + o, L->ln_b + o, hs, 64e-5f);
        float rk = 0.0f;
        for (int j = 0; j < hs; j++) rk += b[R7_K][o + j] * b[R7_R][o + j] * L->r_k[o + j];
        for (int i = 0; i < hs; i++) y[i] = (y[i] + b[R7_V][o + i] * rk) * b[R7_G][o + i];
    }
    mv(out, b[R7_Y], L->wo, L->wo_t, D, D, tp);
}

/* The channel mix of layer l on its normed input f. out [dim]; hid [ffn]. */
static void channel_mix(float *out, const float *f, float *prev, const Rwkv7Layer *L,
                        const Rwkv7Weights *rw, float *xk, float *hid, ThreadPool *tp) {
    const int D = rw->dim;
    for (int i = 0; i < D; i++) xk[i] = f[i] + (prev[i] - f[i]) * L->cm_lerp[i];
    memcpy(prev, f, (size_t)D * sizeof(float));
    mv(hid, xk, L->ck, L->ck_t, D, rw->ffn, tp);
    for (int i = 0; i < rw->ffn; i++) hid[i] = hid[i] > 0.0f ? hid[i] * hid[i] : 0.0f;
    mv(out, hid, L->cv, L->cv_t, rw->ffn, D, tp);
}

TernaryError rwkv7_forward(float *x, int pos, const Rwkv7Weights *rw, Rwkv7State *st,
                           ThreadPool *tp) {
    if (rw && rw->v6) return rwkv6_forward(x, pos, rw->v6, st, tp);
    if (!x || !rw || !st || pos < 0 || (pos != 0 && pos != st->pos)) return TN_ERR_INVALID_ARGS;
    if (pos == 0) state_reset(rw, st);
    const int D = rw->dim;
    int lw = rw->n_decay;
    if (rw->n_iclr > lw) lw = rw->n_iclr;
    if (rw->n_vres > lw) lw = rw->n_vres;
    if (rw->n_gate > lw) lw = rw->n_gate;
    const size_t nf = (size_t)(R7_N + 3) * D + (size_t)lw + (size_t)rw->ffn;
    float *buf = (float *)tn_thread_buf(&s_rwkv7, nf * sizeof(float));
    if (!buf) return TN_ERR_OOM;
    float *nx = buf + (size_t)R7_N * D, *mix = nx + D, *v_first = mix + D;
    float *lora = v_first + D, *hid = lora + lw;
    encoder_layernorm(x, x, rw->emb_norm, rw->emb_norm_b, D, rw->norm_eps);
    for (int l = 0; l < rw->n_layers; l++) {
        const Rwkv7Layer *L = &rw->layers[l];
        float *ap = st->att_prev + (size_t)l * D, *fp = st->ffn_prev + (size_t)l * D;
        float *S = st->wkv + (size_t)l * D * rw->head_size;
        encoder_layernorm(nx, x, L->att_norm, L->att_norm_b, D, rw->norm_eps);
        time_mix(mix, nx, ap, S, L, rw, l, v_first, buf, lora, tp);
        for (int i = 0; i < D; i++) x[i] += mix[i];
        encoder_layernorm(nx, x, L->ffn_norm, L->ffn_norm_b, D, rw->norm_eps);
        channel_mix(mix, nx, fp, L, rw, buf, hid, tp);
        for (int i = 0; i < D; i++) x[i] += mix[i];
    }
    st->pos = pos + 1;
    return TN_OK;
}
