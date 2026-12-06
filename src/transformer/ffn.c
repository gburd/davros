#include "transformer/ffn.h"
#include "transformer/gemma4.h"
#include "transformer/moe_ffn.h"
#include "transformer/moe_router.h"
#include "math/parallel_matmul.h"
#include "math/simd_dispatch.h"
#include "math/batched_matmul.h"
#include "math/lora_matmul.h"
#include "core/debug.h"
#include "core/step_timing.h"
#include "core/weights.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/forward.h"
#include <math.h>
#include <string.h>

/* Maximum input dimension supported for layer-level preq stack buffer. */
#define FFN_PREQ_BUF_SIZE 16384

/* The gate activation of Config.act_type over n values: 0 SiLU, 1 ReLU²,
 * 2 GELU in its tanh form (Gemma's GeGLU, ggml_gelu_f32; llama.cpp's CPU
 * path looks the same function up in an F16 table, so values differ in
 * the last bits). */
static void ffn_activate(float *x, int n, int act_type) {
    if (act_type == 1) {
        tn_relu2(x, n);
    } else if (act_type == 2) {
        const float c = 0.79788456080286535587989211986876f, a = 0.044715f;
        for (int i = 0; i < n; i++) {
            const float v = x[i];
            x[i] = 0.5f * v * (1.0f + tanhf(c * v * (1.0f + a * v * v)));
        }
    } else {
        tn_silu(x, n);
    }
}

/* Gemma 3n's gaussian top-k (activation_sparsity_scale), in place over
 * the n gate values of one row before the activation: x = max(0, x -
 * (mean + k * std)), the standard deviation over the n values (unbiased
 * = False, as transformers' Gemma3nTextMLP; llama.cpp divides by n - 1). */
static void ffn_sparsify(float *x, int n, float k) {
    double sum = 0.0, sq = 0.0;
    for (int i = 0; i < n; i++) sum += x[i];
    const double mean = sum / n;
    for (int i = 0; i < n; i++) sq += (x[i] - mean) * (x[i] - mean);
    const float cut = (float)(mean + (double)k * sqrt(sq / n));
    for (int i = 0; i < n; i++) x[i] = x[i] > cut ? x[i] - cut : 0.0f;
}

/* ffn_activate then hb *= hb2 (no product without a gate: hb2 NULL) over
 * rows [start, end) of hidden_dim each, one call per row: a SIMD activation
 * finishes a call with a scalar tail (silu_avx512 with expf), so a call
 * over several rows would give a row's last values other bits than the
 * single-token path does, by where the call starts. */
typedef struct {
    float       *hb;
    const float *hb2;
    int          hidden_dim, act_type;
    float        sparsity;   /* ffn_sparsify's k; -INFINITY for none */
} FfnActArgs;

static void ffn_act_rows_task(void *arg, int thread_id, int start, int end) {
    const FfnActArgs *a = (const FfnActArgs *)arg;
    const int hd = a->hidden_dim;
    (void)thread_id;
    for (int k = start; k < end; k++) {
        float *h = a->hb + (size_t)k * hd;
        if (a->sparsity > -INFINITY) ffn_sparsify(h, hd, a->sparsity);
        ffn_activate(h, hd, a->act_type);
        if (a->hb2) tn_vec_mul(h, h, a->hb2 + (size_t)k * hd, hd);
    }
}

/* y += b over n_rows rows of n; no-op without a bias. */
static void ffn_add_bias(float *y, const float *b, int n, int n_rows) {
    for (int k = 0; b && k < n_rows; k++) tn_vec_add(y + (size_t)k * n, y + (size_t)k * n, b, n);
}

/* A gateless FFN (Phi-2: w3 NULL), one row: down(act(w1 xb + b1)) + b2
 * into xb. */
static void ffn_gateless(RunState *s, const TransformerWeights *w, const Config *cfg, int layer,
                         ThreadPool *tp) {
    const int dim = cfg->dim, hidden_dim = cfg->hidden_dim;
    tn_dense_matmul_dispatch(s->hb, s->xb, w->w1[layer], w->w1_type[layer], dim, hidden_dim, tp);
    if (s->active_lora)
        lora_apply(s->hb, s->xb, lora_mod(s->active_lora->up, layer), dim, hidden_dim, tp);
    ffn_add_bias(s->hb, w->b1 ? w->b1[layer] : NULL, hidden_dim, 1);
    ffn_activate(s->hb, hidden_dim, cfg->act_type);
    tn_dense_matmul_dispatch(s->xb, s->hb, w->w2[layer], w->w2_type[layer], hidden_dim, dim, tp);
    if (s->active_lora)
        lora_apply(s->xb, s->hb, lora_mod(s->active_lora->down, layer), hidden_dim, dim, tp);
    ffn_add_bias(s->xb, w->b2 ? w->b2[layer] : NULL, dim, 1);
}

TernaryError ffn_forward(RunState *s, const TransformerWeights *w,
                         const Config *cfg, const MoEConfig *mc,
                         int layer, ThreadPool *tp) {
    /* Phase 17: Route MoE layers to their specialist handler.
     * Dense layers (and all BitNet/Llama models) fall through to the
     * standard SwiGLU path below — zero overhead for dense models. */
    if (moe_layer_is_moe(mc, layer) && w->g4)   /* Gemma 4 26B-A4B */
        return gemma4_moe_ffn(s->x, 1, layer, cfg, w, mc, tp);
    if (moe_layer_is_moe(mc, layer)) {
        moe_route_fix_layer(layer);   /* one row: row0 (--fit-measure only) */
        return moe_ffn_forward(s, w, cfg, mc, layer, tp);
    }

    int dim        = cfg->dim;
    int hidden_dim = w->ffn_dim ? w->ffn_dim[layer] : cfg->hidden_dim;   /* Gemma 4 */

    /* Step 1: RMSNorm — normalize s->x into s->xb. A parallel FFN (Phi-2)
     * reads the attention's normed input, which the attention left in xb. */
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    if (!cfg->parallel_ffn && w->rms_ffn_weight[layer])
        transformer_norm(s->xb, s->x, w->rms_ffn_weight[layer],
                         w->ffn_norm_b ? w->ffn_norm_b[layer] : NULL, dim, cfg);
    else if (!cfg->parallel_ffn)   /* OLMo2: no pre-norm */
        memcpy(s->xb, s->x, (size_t)dim * sizeof(float));
    if (t_step) {
        tn_step_timing_add(TN_STEP_13_PRE_FFN_RMSNORM,
                           tn_step_timing_now_ns() - t_step);
    }
    if (!w->w3[layer]) {
        t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
        ffn_gateless(s, w, cfg, layer, tp);
        tn_vec_add(s->x, s->x, s->xb, dim);
        if (t_step) tn_step_timing_add(TN_STEP_14_DENSE_FFN, tn_step_timing_now_ns() - t_step);
        return TN_OK;
    }
    /* Step 13: pre-FFN RMSNorm output (dense layer) */
    DBG_DUMP(layer, "dense_ffn_norm", s->xb, dim);

    /* Step 2: Gate & Up projections
     * Layer-level preq: quantise s->xb once, reuse for both projections.
     * Saves 1 redundant quantisation per FFN layer (2 calls → 1 quantise). */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    if (w->layers_are_ternary) {
        int8_t preq_buf[FFN_PREQ_BUF_SIZE];
        TnPreqActivation preq;
        tn_preq_prepare(&preq, preq_buf, s->xb, dim);
        parallel_ternary_matmul_packed_preq(s->hb,  s->xb, (const tn_u8 *)w->w1[layer], dim, hidden_dim, w->s1[layer], &preq, tp);
        parallel_ternary_matmul_packed_preq(s->hb2, s->xb, (const tn_u8 *)w->w3[layer], dim, hidden_dim, w->s3[layer], &preq, tp);
    } else if (tn_is_q4k_family(w->w1_type[layer]) && tn_is_q4k_family(w->w3_type[layer])) {
        /* Gate and up both read s->xb — quantize to Q8K once and reuse.
         * Bug fixed 2026-07-31: this branch previously called
         * tn_dense_matmul_dispatch() twice, each independently re-quantizing
         * s->xb via parallel_matmul_q4k, despite the comment above already
         * claiming the shared-quantize optimization — it had only ever been
         * wired up for the ternary branch, not this (Q4_K dense) one.
         * Extended 2026-07-31 to also cover WEIGHT_TYPE_Q4K_X8 (the repacked
         * multi-row-GEMV variant, matmul_q4k_x8.c) — both consume the same
         * Q8K activation format, so the shared-quantize win applies to either. */
        TnQ8KActBlock acts[FFN_PREQ_BUF_SIZE / TN_Q8K_BLOCK];
        int n_blocks = dim / TN_Q8K_BLOCK;
        tn_quantize_q8k(acts, s->xb, n_blocks);
        tn_dense_matmul_dispatch_preq(s->hb,  acts, w->w1[layer], w->w1_type[layer], dim, hidden_dim, tp);
        tn_dense_matmul_dispatch_preq(s->hb2, acts, w->w3[layer], w->w3_type[layer], dim, hidden_dim, tp);
    } else if (tn_q8_0_shared_input(w->w1_type[layer], w->w3_type[layer], w->w1_type[layer]) &&
               tn_q8_0_multi((float *const[]){ s->hb, s->hb2 }, s->xb,
                             (const tn_i8 *const[]){ w->w1[layer], w->w3[layer] },
                             (const int[]){ hidden_dim, hidden_dim }, 2, dim, w->w1_type[layer],
                             tp) == 0) {
        /* Q8_0 gate and up (2026-11-15): one dispatch, one quantization */
    } else {
        tn_dense_matmul_dispatch(s->hb,  s->xb, w->w1[layer], w->w1_type[layer], dim, hidden_dim, tp);
        tn_dense_matmul_dispatch(s->hb2, s->xb, w->w3[layer], w->w3_type[layer], dim, hidden_dim, tp);
    }
    /* Phase 19: LoRA correction on gate/up (see attention.c's Q/K/V comment
     * for the general convention). */
    if (s->active_lora) {
        lora_apply(s->hb,  s->xb, lora_mod(s->active_lora->gate, layer), dim, hidden_dim, tp);
        lora_apply(s->hb2, s->xb, lora_mod(s->active_lora->up,   layer), dim, hidden_dim, tp);
    }

    /* Apply activation to Gate */
    if (w->ffn_sparsity && w->ffn_sparsity[layer] > -INFINITY)
        ffn_sparsify(s->hb, hidden_dim, w->ffn_sparsity[layer]);
    ffn_activate(s->hb, hidden_dim, cfg->act_type);
    /* Step 14: gate projection after SiLU activation */
    DBG_DUMP(layer, "dense_gate_act", s->hb, hidden_dim);
    /* Step 14: up projection (before multiply) */
    DBG_DUMP(layer, "dense_up", s->hb2, hidden_dim);

    /* Step 4: Element-wise multiply (SwiGLU/ReGLU gate) — s->hb = s->hb * s->hb2 */
    tn_vec_mul(s->hb, s->hb, s->hb2, hidden_dim);
    /* Step 14: gate * up (SwiGLU intermediate) */
    DBG_DUMP(layer, "dense_swiglu", s->hb, hidden_dim);

    /* Step 5: Apply ffn_sub_norm (BitNet) if present */
    if (w->rms_ffn_sub_norm && w->rms_ffn_sub_norm[layer]) {
        tn_rmsnorm(s->hb, s->hb, w->rms_ffn_sub_norm[layer], hidden_dim, cfg->rms_norm_eps);
    }

    /* Step 6: Down projection with Dynamic Dispatch */
    if (w->layers_are_ternary) {
        parallel_ternary_matmul_packed(s->xb, s->hb, (const tn_u8 *)w->w2[layer], hidden_dim, dim, w->s2[layer], tp);
    } else {
        tn_dense_matmul_dispatch(s->xb, s->hb, w->w2[layer], w->w2_type[layer], hidden_dim, dim, tp);
    }
    /* Phase 19: LoRA correction on the down projection. */
    if (s->active_lora) {
        lora_apply(s->xb, s->hb, lora_mod(s->active_lora->down, layer), hidden_dim, dim, tp);
    }
    /* Step 14: dense down projection output (pre-residual) */
    DBG_DUMP(layer, "dense_down", s->xb, dim);

    if (w->rms_post_ffn_weight && w->rms_post_ffn_weight[layer])   /* Gemma post-norm */
        tn_rmsnorm(s->xb, s->xb, w->rms_post_ffn_weight[layer], dim, cfg->rms_norm_eps);
    if (cfg->residual_scale > 0.0f) tn_vec_scale(s->xb, cfg->residual_scale, dim);   /* Granite */

    /* Step 7: Residual connection — s->x += s->xb */
    tn_vec_add(s->x, s->x, s->xb, dim);
    if (t_step) {
        tn_step_timing_add(TN_STEP_14_DENSE_FFN,
                           tn_step_timing_now_ns() - t_step);
    }
    return TN_OK;
}

/* ── Phase 18 (speculative decoding): batched multi-token FFN ──────────────
 * See include/transformer/ffn.h for the MoE-fallback rationale. */
TernaryError ffn_forward_batch(RunState *s, SpecBatchScratch *sb,
                                const TransformerWeights *w, const Config *cfg,
                                const MoEConfig *mc, int layer, int n_tokens, ThreadPool *tp) {
    int dim = cfg->dim;
    int hidden_dim = w->ffn_dim ? w->ffn_dim[layer] : cfg->hidden_dim;   /* Gemma 4 */

    if (moe_layer_is_moe(mc, layer) && w->g4)   /* Gemma 4 26B-A4B */
        return gemma4_moe_ffn(sb->x, n_tokens, layer, cfg, w, mc, tp);
    if (moe_layer_is_moe(mc, layer)) {
        if (moe_ffn_forward_rows(sb, n_tokens, w, cfg, mc, layer, tp) == 0) return TN_OK;
        /* The per-row fallback: rows row0, row0 + 1, ... of the layer for
         * --fit-measure's fixed routing, so the reset is once, here. */
        moe_route_fix_layer(layer);
        for (int k = 0; k < n_tokens; k++) {
            memcpy(s->x, sb->x + (size_t)k * dim, (size_t)dim * sizeof(float));
            TernaryError e = moe_ffn_forward(s, w, cfg, mc, layer, tp);
            if (e != TN_OK) return e;
            memcpy(sb->x + (size_t)k * dim, s->x, (size_t)dim * sizeof(float));
        }
        return TN_OK;
    }

    /* Whole-batch-call step-timing granularity (Stage 5.5): mirrors
     * ffn_forward()'s two step calls (13 pre-FFN RMSNorm, 14 dense FFN) at
     * the equivalent batched call boundaries. */
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;

    /* Dense SwiGLU FFN — fully batched. A parallel FFN reads the
     * attention's normed rows in xb (as ffn_forward). */
    for (int k = 0; !cfg->parallel_ffn && w->rms_ffn_weight[layer] && k < n_tokens; k++) {
        transformer_norm(sb->xb + (size_t)k * dim, sb->x + (size_t)k * dim,
                         w->rms_ffn_weight[layer], w->ffn_norm_b ? w->ffn_norm_b[layer] : NULL,
                         dim, cfg);
    }
    if (!cfg->parallel_ffn && !w->rms_ffn_weight[layer])
        memcpy(sb->xb, sb->x, (size_t)n_tokens * dim * sizeof(float));
    if (t_step) {
        tn_step_timing_add(TN_STEP_13_PRE_FFN_RMSNORM,
                           tn_step_timing_now_ns() - t_step);
    }

    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    const int gated = w->w3[layer] != NULL;   /* gateless (Phi-2): w1 is the up projection */
    if (w->layers_are_ternary) {
        tn_ternary_matmul_packed_batch(sb->hb,  sb->xb, (const tn_u8 *)w->w1[layer],
                                        dim, hidden_dim, w->s1[layer], n_tokens, tp);
        tn_ternary_matmul_packed_batch(sb->hb2, sb->xb, (const tn_u8 *)w->w3[layer],
                                        dim, hidden_dim, w->s3[layer], n_tokens, tp);
    } else {
        tn_dense_matmul_dispatch_batch(sb->hb,  sb->xb, w->w1[layer], w->w1_type[layer],
                                        dim, hidden_dim, n_tokens, tp);
        if (gated)
            tn_dense_matmul_dispatch_batch(sb->hb2, sb->xb, w->w3[layer], w->w3_type[layer],
                                            dim, hidden_dim, n_tokens, tp);
    }
    if (sb->any_lora && gated) {   /* Phase 19: gate/up deltas, as the single-token path */
        lora_apply_rows(sb->hb,  sb->xb, sb->row_lora, LORA_TARGET_GATE, layer, dim, hidden_dim, n_tokens, tp);
        lora_apply_rows(sb->hb2, sb->xb, sb->row_lora, LORA_TARGET_UP,   layer, dim, hidden_dim, n_tokens, tp);
    } else if (sb->any_lora) {
        lora_apply_rows(sb->hb, sb->xb, sb->row_lora, LORA_TARGET_UP, layer, dim, hidden_dim,
                        n_tokens, tp);
    }
    ffn_add_bias(sb->hb, w->b1 ? w->b1[layer] : NULL, hidden_dim, n_tokens);

    /* Activation + SwiGLU gate, each row computed alone, so a row's bits
     * do not depend on the row count or the split over the pool. A decode
     * step's few rows stay on this thread (a dispatch costs more than
     * they do). */
    FfnActArgs aa = { sb->hb, gated ? sb->hb2 : NULL, hidden_dim, cfg->act_type,
                      w->ffn_sparsity ? w->ffn_sparsity[layer] : -INFINITY };
    if (n_tokens >= 8) threadpool_dispatch_chunked(tp, ffn_act_rows_task, &aa, n_tokens, 0);
    else ffn_act_rows_task(&aa, 0, 0, n_tokens);

    if (w->rms_ffn_sub_norm && w->rms_ffn_sub_norm[layer]) {
        for (int k = 0; k < n_tokens; k++) {
            float *hb_k = sb->hb + (size_t)k * hidden_dim;
            tn_rmsnorm(hb_k, hb_k, w->rms_ffn_sub_norm[layer], hidden_dim, cfg->rms_norm_eps);
        }
    }

    if (w->layers_are_ternary) {
        tn_ternary_matmul_packed_batch(sb->xb, sb->hb, (const tn_u8 *)w->w2[layer],
                                        hidden_dim, dim, w->s2[layer], n_tokens, tp);
    } else {
        tn_dense_matmul_dispatch_batch(sb->xb, sb->hb, w->w2[layer], w->w2_type[layer],
                                        hidden_dim, dim, n_tokens, tp);
    }
    if (sb->any_lora)
        lora_apply_rows(sb->xb, sb->hb, sb->row_lora, LORA_TARGET_DOWN, layer, hidden_dim, dim, n_tokens, tp);
    ffn_add_bias(sb->xb, w->b2 ? w->b2[layer] : NULL, dim, n_tokens);
    for (int k = 0; w->rms_post_ffn_weight && w->rms_post_ffn_weight[layer] && k < n_tokens; k++)
        tn_rmsnorm(sb->xb + (size_t)k * dim, sb->xb + (size_t)k * dim, w->rms_post_ffn_weight[layer],
                   dim, cfg->rms_norm_eps);
    if (cfg->residual_scale > 0.0f) tn_vec_scale(sb->xb, cfg->residual_scale, n_tokens * dim);

    tn_vec_add(sb->x, sb->x, sb->xb, n_tokens * dim);
    if (t_step) {
        tn_step_timing_add(TN_STEP_14_DENSE_FFN,
                           tn_step_timing_now_ns() - t_step);
    }

    return TN_OK;
}
