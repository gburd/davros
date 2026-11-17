#ifndef TN_LATENT_MOE_H
#define TN_LATENT_MOE_H

/*
 * latent_moe.h — Nemotron-H's latent mixture-of-experts FFN (2026-11-17).
 *
 * For a row xn (already RMS-normed by the block) of width dim:
 *
 *   p = sigmoid(W_router xn)                         [n_expert], F32 router
 *   pick the top_k experts by p + sel_bias (the bias steers the choice only)
 *   w_i = p[e_i] / max(sum_j p[e_j], 2^-14) * scale  (norm + scale per metadata)
 *   lat = W_latent_down xn                           [latent]
 *   moe = sum_i w_i * down_e( relu2(up_e lat) )      in the latent space
 *   out = W_latent_up moe + down_sh( relu2(up_sh xn) )
 *
 * as llama.cpp's nemotron_h build_ffn_layer + build_moe_ffn compute it.
 * The routed experts and the shared expert run through
 * moe_experts_forward_rows (non-gated jobs, act_type ReLU²): the shared
 * expert on xn with weight 1, the routed ones on lat. Several rows of one
 * step run together, each expert once for every row that picked it.
 */

#include "core/error.h"
#include "transformer/moe_router.h"
#include "threading/thread_pool.h"
#include <stdint.h>

typedef struct {
    int n_expert, top_k, hdim, latent;
    const float *router;        /* [n_expert][dim] F32 */
    const float *sel_bias;      /* [n_expert], or NULL */
    const uint8_t *up_exps;     /* [n_expert][hdim][latent] of up_type */
    const uint8_t *down_exps;   /* [n_expert][latent][hdim] of down_type */
    int up_type, down_type;     /* GGUFType */
    const uint8_t *latent_down; int latent_down_type;   /* WEIGHT_TYPE_*: dim -> latent */
    const uint8_t *latent_up;   int latent_up_type;     /* latent -> dim */
    const uint8_t *up_sh, *down_sh;                     /* shared expert, or NULL */
    int sh_type, sh_down_type, sh_hdim;                 /* GGUFType, GGUFType */
    MoERouterOpts ropts;        /* gating, norm, scale; sel_bias above */
} LatentMoELayer;

/* 1 if the layer's shapes and types are ones this code runs for width dim. */
int latent_moe_layer_ok(const LatentMoELayer *L, int dim);

/* out[r][0..dim) = the FFN of row r of xn ([n_rows][dim]); out is written,
 * not accumulated. Scratch per calling thread. Returns TN_OK,
 * TN_ERR_INVALID_ARGS, TN_ERR_OOM. */
TernaryError latent_moe_forward_rows(float *out, const float *xn, int n_rows, int dim,
                                     const LatentMoELayer *L, ThreadPool *tp);

#endif /* TN_LATENT_MOE_H */
