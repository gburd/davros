#ifndef TN_GEMMA4_H
#define TN_GEMMA4_H
/*
 * gemma4.h: Gemma 4's per-layer embeddings (PLE), 2026-12-02, as
 * llama.cpp's gemma4.cpp builds them for the dense E2B/E4B models.
 *
 * Each token has, besides its embedding, ple_dim values for every layer
 * (Config.ple_dim): its row of per_layer_token_embd times
 * sqrt(ple_dim) / sqrt(2), plus the RMS norm (weight per_layer_proj_norm,
 * over each layer's ple_dim slice) of per_layer_model_proj times the
 * scaled token embedding, over sqrt(2). After a layer's FFN residual the
 * layer adds
 *     RMSNorm(proj(GELU(inp_gate x) * ple[l])) * post_norm
 * to x, then multiplies x by its layer_output_scale.
 *
 * The rest of Gemma 4's layer (the Gemma 3 attention with a V norm, per
 * layer head and FFN widths and KV head counts, layers that read an
 * earlier layer's KV) runs in qwen3moe_attention.c and ffn.c on
 * Config/MoEConfig fields; 26B-A4B's MoE FFN is gemma4_moe_ffn below.
 */
#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "core/platform.h"
#include "threading/thread_pool.h"
#include <stdint.h>

/* The projections are in the loader's LOAD_PROJ form: a pointer, a
 * WEIGHT_TYPE_* and an I2_S scale per entry. The model-wide projection
 * has one entry. Every table is NULL without per-layer embeddings but
 * out_scale. */
typedef struct Gemma4Weights {
    const void *tok;            /* per_layer_token_embd [vocab][n_layers * ple_dim], raw */
    int tok_type;               /* its GGUF type (embed_token_raw) */
    tn_i8 *model_proj[1];       /* per_layer_model_proj [n_layers * ple_dim][dim] */
    int model_proj_type[1];
    float model_proj_s[1];
    const float *proj_norm;     /* per_layer_proj_norm [ple_dim] */
    tn_i8 **gate;               /* [n_layers] inp_gate [ple_dim][dim] */
    int *gate_type;
    float *gate_s;
    tn_i8 **proj;               /* [n_layers] proj [dim][ple_dim] */
    int *proj_type;
    float *proj_s;
    float **post_norm;          /* [n_layers] post_norm [dim] */
    const float **out_scale;    /* [n_layers] layer_output_scale (1 value) or NULL */
    /* 26B-A4B's MoE layers (gemma4_moe_ffn), [n_layers], NULL on a dense
     * model: the router's input scale (ffn_gate_inp.scale [dim]), each
     * expert's output scale (ffn_down_exps.scale [n_experts]), and the
     * norms before the experts and after each branch. */
    const float **router_scale, **expert_scale;
    float **pre_norm_2, **post_norm_1, **post_norm_2;
} Gemma4Weights;

/* Frees the tables (tensor data belongs to the mmap). */
void gemma4_weights_free(Gemma4Weights *g);

/*
 * The per-layer embeddings of n rows into ple ([n][n_layers * ple_dim],
 * row k layer l at ple + k * n_layers * ple_dim + l * ple_dim), from the
 * rows' tokens and their scaled token embeddings x ([n][dim], as
 * transformer_embed_token gives them). A token outside the vocabulary (an
 * injected embedding) takes token 0's row, as llama.cpp does for images.
 * NB: only for a model with per-layer embeddings (Config.ple_dim > 0).
 * Returns TN_OK or TN_ERR_OOM.
 */
TernaryError gemma4_ple_rows(float *ple, const int *tokens, const float *x, int n,
                             const Config *cfg, const Gemma4Weights *g, ThreadPool *tp);

/*
 * The tail of layer l for n rows of x ([n][dim]), after the FFN's
 * residual add: the per-layer embedding when the model has them (ple as
 * gemma4_ple_rows wrote it; unread otherwise) and the layer's output
 * scale when it has one. Returns TN_OK or TN_ERR_OOM.
 */
TernaryError gemma4_layer_tail(float *x, const float *ple, int n, int l, const Config *cfg,
                               const Gemma4Weights *g, ThreadPool *tp);

/*
 * The FFN of a 26B-A4B MoE layer l for n rows of x ([n][dim], x after the
 * attention's residual), as llama.cpp's gemma4.cpp: a dense GeGLU branch
 * (ffn_norm, then post_norm_1) and a routed one (pre_norm_2; the router on
 * rms(x) * router_scale / sqrt(dim), softmax top-k renormalized, each
 * weight times its expert's expert_scale; GELU experts; post_norm_2), the
 * two summed, then the layer's post-FFN norm and the residual: x += that.
 * Runs the experts on the fused executor (moe_experts.h); every expert
 * type must have its dot there (the loader checks). Returns TN_OK,
 * TN_ERR_OOM, or TN_ERR_UNSUPPORTED when the executor refuses a step.
 */
TernaryError gemma4_moe_ffn(float *x, int n, int l, const Config *cfg, const TransformerWeights *w,
                            const MoEConfig *mc, ThreadPool *tp);

#endif /* TN_GEMMA4_H */
