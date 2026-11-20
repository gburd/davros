/*
 * latent_moe.c — Nemotron-H latent MoE FFN, n rows at once (2026-11-17).
 * Math: include/transformer/latent_moe.h.
 */

#include "transformer/latent_moe.h"
#include "core/gguf_reader.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "math/batched_matmul.h"
#include "math/simd_dispatch.h"
#include "memory/aligned_alloc.h"
#include "memory/thread_buf.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/moe_experts.h"
#include <string.h>

/* Bytes of one row of `n` weights of GGUF type `type` (the expert types). */
static size_t expert_row_bytes(int type, int n) {
    switch (type) {
    case GGUF_TYPE_IQ2_XXS: return (size_t)(n / 256) * 66;
    case GGUF_TYPE_Q4_K:    return (size_t)(n / 256) * 144;
    case GGUF_TYPE_Q6_K:    return (size_t)(n / 256) * 210;
    case GGUF_TYPE_Q8_0:    return (size_t)(n / 32) * 34;
    default:                return 0;
    }
}

static TnMoEExpertJob job(const uint8_t *up, int up_type, const uint8_t *down, int down_type,
                          int hdim) {
    TnMoEExpertJob j = { NULL, up, down, up_type, up_type, down_type, hdim, 1.0f, NULL, NULL, NULL };
    return j;
}

static int latent_proj_ok(int type) {
    return type == WEIGHT_TYPE_Q8_0 || type == WEIGHT_TYPE_F16 || type == WEIGHT_TYPE_F32;
}

int latent_moe_layer_ok(const LatentMoELayer *L, int dim) {
    if (!L || dim <= 0 || L->n_expert <= 0 || L->n_expert > MOE_MAX_EXPERTS || L->top_k <= 0 ||
        L->top_k > L->n_expert || L->hdim <= 0 || L->latent <= 0 || !L->router ||
        !L->up_exps || !L->down_exps || !L->latent_down || !L->latent_up ||
        !latent_proj_ok(L->latent_down_type) || !latent_proj_ok(L->latent_up_type) ||
        expert_row_bytes(L->up_type, L->latent) == 0 || expert_row_bytes(L->down_type, L->hdim) == 0)
        return 0;
    TnMoEExpertJob e = job(L->up_exps, L->up_type, L->down_exps, L->down_type, L->hdim);
    if (!moe_experts_job_ok(&e, L->latent)) return 0;
    if (!L->up_sh) return 1;
    TnMoEExpertJob s = job(L->up_sh, L->sh_type, L->down_sh, L->sh_down_type, L->sh_hdim);
    return L->down_sh && moe_experts_job_ok(&s, dim);
}

/* Scratch, one set per calling thread. */
static TN_THREAD_LOCAL TnThreadBuf s_logits, s_lat, s_moe, s_pick, s_jobs;

TernaryError latent_moe_forward_rows(float *out, const float *xn, int n_rows, int dim,
                                     const LatentMoELayer *L, ThreadPool *tp) {
    if (!out || !xn || n_rows <= 0 || !latent_moe_layer_ok(L, dim)) return TN_ERR_INVALID_ARGS;
    const int ne = L->n_expert, k = L->top_k, lat = L->latent;
    size_t nl, nlat, nmoe, npk;
    if (tn_size_mul3((size_t)n_rows, (size_t)ne, sizeof(float), &nl) ||
        tn_size_mul3((size_t)n_rows, (size_t)lat, sizeof(float), &nlat) ||
        tn_size_mul3((size_t)n_rows, (size_t)(lat > dim ? lat : dim), sizeof(float), &nmoe) ||
        tn_size_mul3((size_t)n_rows, (size_t)k, sizeof(int) + sizeof(float), &npk))
        return TN_ERR_OOM;
    float *logits = (float *)tn_thread_buf(&s_logits, nl);
    float *latx = (float *)tn_thread_buf(&s_lat, nlat);
    float *moe = (float *)tn_thread_buf(&s_moe, nmoe);
    int *pick = (int *)tn_thread_buf(&s_pick, npk);
    TnMoEExpertJob *jobs = (TnMoEExpertJob *)tn_thread_buf(&s_jobs, (size_t)ne * sizeof(TnMoEExpertJob));
    if (!logits || !latx || !moe || !pick || !jobs) return TN_ERR_OOM;
    float *wgt = (float *)(pick + (size_t)n_rows * (size_t)k);

    /* Step 1: route every row (F32 router, then gating, biased top-k,
     * norm, scale on each row's logits). */
    tn_matmul_f32_batch(logits, xn, L->router, dim, ne, n_rows, tp);
    MoERouterOpts ro = L->ropts;
    ro.sel_bias = L->sel_bias;
    for (int r = 0; r < n_rows; r++)
        moe_router_select(logits + (size_t)r * (size_t)ne, pick + (size_t)r * (size_t)k,
                          wgt + (size_t)r * (size_t)k, ne, k, &ro);

    /* Step 2: the routed experts in the latent space, every row at once. */
    tn_dense_matmul_dispatch_batch(latx, xn, (const tn_i8 *)L->latent_down, L->latent_down_type,
                                   dim, lat, n_rows, tp);
    const size_t up_stride = (size_t)L->hdim * expert_row_bytes(L->up_type, lat);
    const size_t down_stride = (size_t)lat * expert_row_bytes(L->down_type, L->hdim);
    for (int e = 0; e < ne; e++)
        jobs[e] = job(L->up_exps + (size_t)e * up_stride, L->up_type,
                      L->down_exps + (size_t)e * down_stride, L->down_type, L->hdim);
    memset(moe, 0, nlat);
    TnMoERows rows = { moe, latx, (size_t)lat, (size_t)lat, n_rows, jobs, ne, pick, wgt, k };
    if (moe_experts_forward_rows(&rows, lat, 1, tp) != 0) return TN_ERR_OOM;
    tn_dense_matmul_dispatch_batch(out, moe, (const tn_i8 *)L->latent_up, L->latent_up_type,
                                   lat, dim, n_rows, tp);

    /* Step 3: the shared expert on the un-projected rows, added. */
    if (L->up_sh) {
        TnMoEExpertJob sj = job(L->up_sh, L->sh_type, L->down_sh, L->sh_down_type, L->sh_hdim);
        for (int r = 0; r < n_rows; r++) { pick[r] = 0; wgt[r] = 1.0f; }
        TnMoERows sr = { out, xn, (size_t)dim, (size_t)dim, n_rows, &sj, 1, pick, wgt, 1 };
        if (moe_experts_forward_rows(&sr, dim, 1, tp) != 0) return TN_ERR_OOM;
    }
    return TN_OK;
}
