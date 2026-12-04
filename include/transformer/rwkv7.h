#ifndef TN_RWKV7_H
#define TN_RWKV7_H

/*
 * rwkv7.h — RWKV-7 "Goose" (GGUF arch rwkv7), 2026-12-03, as llama.cpp's
 * rwkv7.cpp and rwkv7-base.cpp graphs.
 *
 * x = LayerNorm(embed(token)) (token_embd_norm with bias), then per layer:
 *   a  = LayerNorm(x) (attn_norm),     x += time_mix(a, a_prev)
 *   f  = LayerNorm(x) (attn_norm_2),   x += channel_mix(f, f_prev)
 * where a_prev and f_prev are the previous position's a and f (the token
 * shift; zero at position 0). Then LayerNorm (output_norm) and the head.
 *
 * time_mix: sx = a_prev - a and six lerps a + sx * mu_i (time_mix_lerp_fused
 * [6][dim]) give xr, xw, xk, xv, xa, xg;
 *   r = Wr xr, k = Wk xk, v = Wv xv,
 *   w = exp(-0.606531 * sigmoid(w0 + W2 tanh(W1 xw)))         (the decay)
 *   a = sigmoid(a0 + A2 A1 xa)                                 (in-context rate)
 *   g = G2 sigmoid(G1 xg)                                      (the gate)
 *   v += (v_first - v) * sigmoid(v0 + V2 V1 xv) on layers past the first,
 *        v_first the first layer's v (the value residual),
 *   kk = per-head L2-normalized k * k_k, k += (a - 1) * k * k_a,
 * then per head of head_size the WKV-7 state S [head_size][head_size]
 * (row i the value channel, column j the key channel):
 *   sa_i = sum_j (-kk_j) S_ij,  S_ij = S_ij w_j + v_i k_j + sa_i (kk_j a_j),
 *   y_i = sum_j S_ij r_j,
 * then per-head group norm (eps 64e-5) with time_mix_ln and its bias,
 * y += v * sum_j(k_j r_j r_k_j) per head, y *= g, out = Wo y.
 * channel_mix: k = relu(Wk (f + (f_prev - f) * mu_k))^2, out = Wv k.
 *
 * The state of one sequence (the two token shifts and the WKV state per
 * layer) lives in an Rwkv7State hung off RunState.rwkv7; it is recurrent,
 * like Mamba's: a sequence starts at position 0 and advances one position
 * at a time.
 */

#include "core/config.h"
#include "core/error.h"
#include "threading/thread_pool.h"
#include <stdint.h>

typedef struct {
    const float *att_norm, *att_norm_b, *ffn_norm, *ffn_norm_b;   /* [dim] each */
    const float *lerp;                  /* [6][dim]: r, w, k, v, a, g */
    const float *w0, *a0, *v0;          /* [dim] */
    const float *k_k, *k_a, *r_k;       /* [dim] */
    const float *ln, *ln_b;             /* [dim] group norm */
    const float *cm_lerp;               /* [dim] channel mix's mu_k */
    /* The projections, WEIGHT_TYPE_* each; [rows x cols] as named. */
    const uint8_t *wr, *wk, *wv, *wo;   /* [dim x dim] */
    const uint8_t *w1, *w2;             /* [decay x dim], [dim x decay] */
    const uint8_t *a1, *a2;             /* [iclr x dim], [dim x iclr] */
    const uint8_t *v1, *v2;             /* [vres x dim], [dim x vres]; layer 0: NULL */
    const uint8_t *g1, *g2;             /* [gate x dim], [dim x gate] */
    const uint8_t *ck, *cv;             /* [ffn x dim], [dim x ffn] */
    int wr_t, wk_t, wv_t, wo_t, w1_t, w2_t, a1_t, a2_t, v1_t, v2_t, g1_t, g2_t, ck_t, cv_t;
} Rwkv7Layer;

typedef struct Rwkv7Weights {
    int n_layers, dim, head_size, ffn;
    int n_decay, n_iclr, n_vres, n_gate;     /* the LoRA ranks */
    float norm_eps;                          /* the LayerNorms' epsilon */
    const float *emb_norm, *emb_norm_b;      /* token_embd_norm [dim] */
    Rwkv7Layer *layers;                      /* [n_layers]; NULL for RWKV-6 */
    struct Rwkv6Weights *v6;                 /* RWKV-6 (rwkv6.h): its layers, else NULL */
} Rwkv7Weights;

typedef struct Rwkv7State {
    int pos;                   /* positions held: [0, pos) */
    float *att_prev, *ffn_prev;   /* [n_layers][dim]: the last position's a and f */
    float *wkv;                /* [n_layers][dim / head_size][head_size][head_size] */
} Rwkv7State;

/* Frees the weights' tables (tensor data belongs to the mmap). */
void rwkv7_weights_free(Rwkv7Weights *rw);

/* State for one sequence. Returns TN_OK, TN_ERR_INVALID_ARGS, TN_ERR_OOM. */
TernaryError rwkv7_state_alloc(Rwkv7State **out, const Rwkv7Weights *rw);
void rwkv7_state_free(Rwkv7State *st);
/* Bytes rwkv7_state_alloc takes. */
long long rwkv7_state_bytes(const Rwkv7Weights *rw);

/*
 * The layers for position pos of the sequence in st, in place on x ([dim]:
 * the embedded token in, before token_embd_norm; the last hidden state
 * out, before output_norm). pos must equal st->pos, or 0 (which resets
 * st). Returns TN_OK, TN_ERR_INVALID_ARGS, TN_ERR_OOM.
 */
TernaryError rwkv7_forward(float *x, int pos, const Rwkv7Weights *rw, Rwkv7State *st,
                           ThreadPool *tp);

#endif /* TN_RWKV7_H */
