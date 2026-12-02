/*
 * gemma4.c: Gemma 4's per-layer embeddings (see transformer/gemma4.h),
 * written from llama.cpp's gemma4.cpp (build_inp_per_layer,
 * project_per_layer_inputs, and the "per-layer embedding" and
 * "layer_scalar" steps of the layer loop).
 */
#include "transformer/gemma4.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/embedding.h"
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
