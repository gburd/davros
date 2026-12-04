#ifndef TN_RWKV6_H
#define TN_RWKV6_H

/*
 * rwkv6.h — RWKV-6 "Finch" (GGUF arch rwkv6), 2026-12-04, as llama.cpp's
 * rwkv6.cpp and rwkv6-base.cpp graphs.
 *
 * x = LayerNorm(embed(token)) (token_embd_norm with bias), then per layer:
 *   a  = LayerNorm(x) (attn_norm),     x += time_mix(a, a_prev)
 *   f  = LayerNorm(x) (attn_norm_2),   x += channel_mix(f, f_prev)
 *   every rescale_every_n_layers-th layer (1-based), x *= 0.5
 * where a_prev and f_prev are the previous position's a and f (the token
 * shift; zero at position 0). Then LayerNorm (output_norm) and the head.
 *
 * time_mix: sx = a_prev - a; xxx = a + sx * lerp_x;
 *   t = tanh(W1 xxx) ([5][extra]), m_i = W2_i t_i ([5] x [dim][extra]);
 *   x_i = a + sx * (m_i + lerp_i) for i in w, k, v, r, g (lerp_fused [5][dim]);
 *   r = Wr xr, k = Wk xk, v = Wv xv, g = silu(Wg xg),
 *   w = exp(-exp(decay + D2 tanh(D1 xw))),
 * then per head of head_size the WKV-6 state S [head_size][head_size]
 * (row i the key channel, column j the value channel), u = time_mix_first:
 *   y_j = sum_i r_i (u_i k_i v_j + S_ij),  S_ij = S_ij w_i + k_i v_j,
 * then per-head group norm (eps 64e-5) with time_mix_ln and its bias,
 * y *= g, out = Wo y.
 * channel_mix: xk = f + (f_prev - f) * mu_k, xr = f + (f_prev - f) * mu_r,
 *   out = sigmoid(Wr xr) * (Wv relu(Wk xk)^2).
 *
 * A file of either arch loads as an Rwkv7Weights (TransformerWeights.rwkv7):
 * for RWKV-6 its v6 member holds these weights and rwkv7_forward() runs
 * rwkv6_forward(), so every path that knows the RWKV-7 stack (its recurrent
 * state, the GPU and batching refusals) takes RWKV-6 too. The state is the
 * same Rwkv7State: two token shifts and a WKV state of dim x head_size floats
 * per layer; a sequence starts at position 0 and advances one position at a
 * time.
 */

#include "core/config.h"
#include "core/error.h"
#include "threading/thread_pool.h"
#include "transformer/rwkv7.h"
#include <stdint.h>

typedef struct {
    const float *att_norm, *att_norm_b, *ffn_norm, *ffn_norm_b;   /* [dim] each */
    const float *lerp_x;                /* [dim] */
    const float *lerp;                  /* [5][dim]: w, k, v, r, g */
    const float *decay;                 /* [dim] */
    const float *first;                 /* [dim] (u, head-major) */
    const float *ln, *ln_b;             /* [dim] group norm */
    const float *cm_lerp_k, *cm_lerp_r; /* [dim] */
    /* The projections, WEIGHT_TYPE_* each; [rows x cols] as named. */
    const uint8_t *wr, *wk, *wv, *wg, *wo;   /* [dim x dim] */
    const uint8_t *w1;                  /* [5 * extra x dim] */
    const float *w2;                    /* [5][dim][extra], F32 */
    const uint8_t *d1, *d2;             /* [decay x dim], [dim x decay] */
    const uint8_t *ck, *cv, *cr;        /* [ffn x dim], [dim x ffn], [dim x dim] */
    int wr_t, wk_t, wv_t, wg_t, wo_t, w1_t, d1_t, d2_t, ck_t, cv_t, cr_t;
} Rwkv6Layer;

typedef struct Rwkv6Weights {
    int n_layers, dim, head_size, ffn;
    int n_extra, n_decay;                    /* time_mix_extra_dim, time_decay_extra_dim */
    int rescale_every;                       /* rescale_every_n_layers; 0 = none */
    float norm_eps;                          /* the LayerNorms' epsilon */
    const float *emb_norm, *emb_norm_b;      /* token_embd_norm [dim] */
    Rwkv6Layer *layers;                      /* [n_layers] */
} Rwkv6Weights;

/* Frees the weights' tables (tensor data belongs to the mmap or the store). */
void rwkv6_weights_free(Rwkv6Weights *rw);

/*
 * The layers for position pos of the sequence in st, in place on x ([dim]:
 * the embedded token in, before token_embd_norm; the last hidden state
 * out, before output_norm). pos must equal st->pos, or 0 (which resets
 * st). Returns TN_OK, TN_ERR_INVALID_ARGS, TN_ERR_OOM.
 */
TernaryError rwkv6_forward(float *x, int pos, const Rwkv6Weights *rw, Rwkv7State *st,
                           ThreadPool *tp);

#endif /* TN_RWKV6_H */
