/*
 * gemma4.c: Gemma 4's per-layer embeddings (see transformer/gemma4.h),
 * written from llama.cpp's gemma4.cpp (build_inp_per_layer,
 * project_per_layer_inputs, and the "per-layer embedding" and
 * "layer_scalar" steps of the layer loop).
 */
#include "transformer/gemma4.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/embedding.h"
#include "transformer/moe_experts.h"
#include "transformer/moe_ffn.h"
#include "transformer/moe_router.h"
#include "math/simd_dispatch.h"
#include "memory/thread_buf.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

static TN_THREAD_LOCAL TnThreadBuf s_g4_proj_buf, s_g4_gate_buf;

void gemma4_weights_free(Gemma4Weights *g) {
    if (!g) return;
    free(g->gate);
    free(g->gate_type);
    free(g->gate_s);
    free(g->proj);
    free(g->proj_type);
    free(g->proj_s);
    free(g->post_norm);
    free((void *)g->out_scale);
    free((void *)g->router_scale);
    free((void *)g->expert_scale);
    free(g->pre_norm_2);
    free(g->post_norm_1);
    free(g->post_norm_2);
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

TernaryError gemma4_ple_rows(float *ple, const int *tokens, const float *x, int n,
                             const Config *cfg, const Gemma4Weights *g, ThreadPool *tp) {
    const int dim = cfg->dim, pd = cfg->ple_dim, nl = cfg->n_layers;
    const size_t width = (size_t)nl * (size_t)pd;
    float *proj = (float *)tn_thread_buf(&s_g4_proj_buf, (size_t)n * width * sizeof(float));
    if (!proj) return TN_ERR_OOM;

    /* Step 1: the projection of the scaled embeddings, per layer slice
     * RMS-normed. llama.cpp normalizes proj / sqrt(dim) with eps; RMS
     * norm is scale-free, so the slice of proj itself with eps * dim is
     * the same, and its weight carries the 1 / sqrt(2). */
    tn_dense_matmul_dispatch_batch(proj, x, g->model_proj[0], g->model_proj_type[0], dim,
                                   (int)width, n, tp);
    const float eps = cfg->rms_norm_eps * (float)dim, inv_sqrt2 = 1.0f / sqrtf(2.0f);
    for (size_t r = 0; r < (size_t)n * (size_t)nl; r++) {
        float *v = proj + r * (size_t)pd;
        float ss = 0.0f;
        for (int i = 0; i < pd; i++) ss += v[i] * v[i];
        const float inv = 1.0f / sqrtf(ss / (float)pd + eps);
        for (int i = 0; i < pd; i++) v[i] = v[i] * inv * g->proj_norm[i] * inv_sqrt2;
    }

    /* Step 2: plus each token's own row of per_layer_token_embd. */
    const float tok_scale = sqrtf((float)pd) * inv_sqrt2;
    for (int k = 0; k < n; k++) {
        float *out = ple + (size_t)k * width;
        const float *pk = proj + (size_t)k * width;
        const int tok = tokens[k] >= 0 && tokens[k] < cfg->vocab_size ? tokens[k] : 0;
        embed_token_raw(out, tok, g->tok, g->tok_type, (int)width);
        for (size_t i = 0; i < width; i++) out[i] = out[i] * tok_scale + pk[i];
    }
    return TN_OK;
}

TernaryError gemma4_layer_tail(float *x, const float *ple, int n, int l, const Config *cfg,
                               const Gemma4Weights *g, ThreadPool *tp) {
    const int dim = cfg->dim, pd = cfg->ple_dim;
    const size_t width = (size_t)cfg->n_layers * (size_t)pd;
    if (pd > 0) {
        /* gate = GELU(inp_gate x) * ple[l], then x += norm(proj gate). */
        const size_t gate_bytes = (size_t)n * ((size_t)pd + (size_t)dim) * sizeof(float);
        float *gate = (float *)tn_thread_buf(&s_g4_gate_buf, gate_bytes);
        if (!gate) return TN_ERR_OOM;
        float *back = gate + (size_t)n * (size_t)pd;
        tn_dense_matmul_dispatch_batch(gate, x, g->gate[l], g->gate_type[l], dim, pd, n, tp);
        gelu_tanh(gate, (size_t)n * (size_t)pd);
        for (int k = 0; k < n; k++) {
            const float *pl = ple + (size_t)k * width + (size_t)l * (size_t)pd;
            tn_vec_mul(gate + (size_t)k * pd, gate + (size_t)k * pd, pl, pd);
        }
        tn_dense_matmul_dispatch_batch(back, gate, g->proj[l], g->proj_type[l], pd, dim, n, tp);
        for (int k = 0; k < n; k++) {
            float *bk = back + (size_t)k * dim;
            tn_rmsnorm(bk, bk, g->post_norm[l], dim, cfg->rms_norm_eps);
        }
        tn_vec_add(x, x, back, n * dim);
    }
    if (g->out_scale[l]) tn_vec_scale(x, *g->out_scale[l], n * dim);
    return TN_OK;
}

/* Scratch of gemma4_moe_ffn: the branches' rows and the router's. */
static TN_THREAD_LOCAL TnThreadBuf s_g4_moe_buf;

/* The dense branch of n rows of x into out ([n][dim]): post_norm_1 of the
 * GeGLU FFN of ffn_norm(x), with hb [n][2 * hidden] as scratch. Each row's
 * activation is its own call, as ffn.c's rows (a row's bits do not depend
 * on n). */
static void g4_dense_branch(float *out, float *hb, const float *x, int n, int l,
                            const Config *cfg, const TransformerWeights *w, ThreadPool *tp) {
    const int dim = cfg->dim, hid = w->ffn_dim ? w->ffn_dim[l] : cfg->hidden_dim;
    float *up = hb + (size_t)n * (size_t)hid;
    for (int k = 0; k < n; k++)
        tn_rmsnorm(out + (size_t)k * dim, x + (size_t)k * dim, w->rms_ffn_weight[l], dim,
                   cfg->rms_norm_eps);
    tn_dense_matmul_dispatch_batch(hb, out, w->w1[l], w->w1_type[l], dim, hid, n, tp);
    tn_dense_matmul_dispatch_batch(up, out, w->w3[l], w->w3_type[l], dim, hid, n, tp);
    for (int k = 0; k < n; k++) {
        float *g = hb + (size_t)k * hid;
        gelu_tanh(g, (size_t)hid);
        tn_vec_mul(g, g, up + (size_t)k * hid, hid);
    }
    tn_dense_matmul_dispatch_batch(out, hb, w->w2[l], w->w2_type[l], hid, dim, n, tp);
    for (int k = 0; k < n; k++)
        tn_rmsnorm(out + (size_t)k * dim, out + (size_t)k * dim, w->g4->post_norm_1[l], dim,
                   cfg->rms_norm_eps);
}

/* Row k's top-k experts and weights from the router: softmax over
 * gate_inp . (rms(x) * router_scale / sqrt(dim)), the top-k renormalized
 * (moe_router_select), each weight times its expert's scale. rx is [dim]
 * scratch, logits [num_experts]. */
static void g4_route(int *pick, float *weight, float *rx, float *logits, const float *x, int l,
                     const Config *cfg, const TransformerWeights *w, const MoEConfig *mc) {
    const int dim = cfg->dim, ne = mc->num_experts, k = mc->num_experts_per_tok;
    const Gemma4Weights *g = w->g4;
    float ss = 0.0f;
    for (int i = 0; i < dim; i++) ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(ss / (float)dim + cfg->rms_norm_eps) / sqrtf((float)dim);
    for (int i = 0; i < dim; i++) rx[i] = x[i] * inv * g->router_scale[l][i];
    const float *gw = (const float *)w->moe_gate_w[l];
    for (int e = 0; e < ne; e++) logits[e] = tn_vec_dot(gw + (size_t)e * dim, rx, dim);
    const MoERouterOpts o = { MOE_GATING_SOFTMAX, 1, 0.0f, NULL, NULL, 0, 0 };
    moe_router_select(logits, pick, weight, ne, k, &o);
    for (int j = 0; j < k; j++) {
        if (pick[j] < 0 || pick[j] >= ne) continue;
        weight[j] *= g->expert_scale[l][pick[j]];
        moe_expert_count_hit(l, pick[j]);
    }
}

TernaryError gemma4_moe_ffn(float *x, int n, int l, const Config *cfg, const TransformerWeights *w,
                            const MoEConfig *mc, ThreadPool *tp) {
    const int dim = cfg->dim, ne = mc->num_experts, k = mc->num_experts_per_tok;
    const int hid = w->ffn_dim ? w->ffn_dim[l] : cfg->hidden_dim;
    const Gemma4Weights *g = w->g4;

    /* Step 1: scratch: the dense branch, the expert branch's input and
     * output, the dense FFN's hidden rows, and the router's picks. */
    const size_t nd = (size_t)n * (size_t)dim;
    const size_t floats = 3 * nd + 2 * (size_t)n * (size_t)hid + (size_t)dim + (size_t)ne +
                          (size_t)n * (size_t)k;
    float *dense = (float *)tn_thread_buf(&s_g4_moe_buf, floats * sizeof(float) +
                                                         (size_t)n * (size_t)k * sizeof(int));
    if (!dense) return TN_ERR_OOM;
    float *x2 = dense + nd, *moe = x2 + nd, *hb = moe + nd;
    float *rx = hb + 2 * (size_t)n * (size_t)hid, *logits = rx + dim, *wt = logits + ne;
    int *pick = (int *)(wt + (size_t)n * (size_t)k);

    /* Step 2: the dense branch. */
    g4_dense_branch(dense, hb, x, n, l, cfg, w, tp);

    /* Step 3: the routed branch: every row's picks, then all rows' experts
     * in one executor call, then post_norm_2. */
    for (int r = 0; r < n; r++) {
        const float *xr = x + (size_t)r * dim;
        tn_rmsnorm(x2 + (size_t)r * dim, xr, g->pre_norm_2[l], dim, cfg->rms_norm_eps);
        g4_route(pick + (size_t)r * k, wt + (size_t)r * k, rx, logits, xr, l, cfg, w, mc);
    }
    TnMoEExpertJob *jobs = (TnMoEExpertJob *)calloc((size_t)ne, sizeof(TnMoEExpertJob));
    if (!jobs) return TN_ERR_OOM;
    const int w13 = w->expert_w13_quant_per_layer[l], w2 = w->expert_w2_quant_per_layer[l];
    for (int e = 0; e < ne; e++) {
        const TnMoEExpertJob j = { (const uint8_t *)w->moe_w1[l][e],
                                   (const uint8_t *)w->moe_w3[l][e],
                                   (const uint8_t *)w->moe_w2[l][e], w13, w13, w2,
                                   mc->expert_hidden_dim, 0.0f, NULL, NULL, NULL };
        jobs[e] = j;
    }
    memset(moe, 0, nd * sizeof(float));
    const TnMoERows rows = { moe, x2, (size_t)dim, (size_t)dim, n, jobs, ne, pick, wt, k };
    const int rc = moe_experts_forward_rows(&rows, dim, 2, tp);
    free(jobs);
    if (rc != 0) return TN_ERR_UNSUPPORTED;

    /* Step 4: x += post_ffw_norm(dense + post_norm_2(experts)). */
    for (int r = 0; r < n; r++) {
        float *mr = moe + (size_t)r * dim, *dr = dense + (size_t)r * dim;
        tn_rmsnorm(mr, mr, g->post_norm_2[l], dim, cfg->rms_norm_eps);
        tn_vec_add(dr, dr, mr, dim);
        tn_rmsnorm(dr, dr, w->rms_post_ffn_weight[l], dim, cfg->rms_norm_eps);
    }
    tn_vec_add(x, x, dense, n * dim);
    return TN_OK;
}
