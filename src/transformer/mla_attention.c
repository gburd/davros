/**
 * mla_attention.c — Phase 17.8
 *
 * Multi-head Latent Attention (MLA) forward pass.
 *
 * Buffer order (avoids overflow; hb/hb2 are hidden_dim floats each):
 *   Step 1. RMSNorm → xb
 *   Step 2. KV compress:   kvc      = wkv_a @ xb  → hb2 (576 f)
 *              split: kv_latent = hb2[:lora], k_rope_cur = hb2[lora:]
 *   Step 3. KV expand:     kv_full  = wkv_b @ kv_latent → hb (4096 f)
 *              split: k_nope[kv_h][nope], v[kv_h][v_dim]  → caches
 *   Step 4. Q projection:  q_full   = wq   @ xb  → hb (3072 f) *overwrites* kv_full
 *              (safe: kv_full already stored to cache in step 3)
 *   Step 5. Apply RoPE to k_rope_cur (in hb2) and q_rope per head (in hb)
 *   Step 6. Store k_rope_cur → k_rope_cache
 *   Step 7. Attention: score[h][t] = q_nope·k_nope + q_rope·k_rope; softmax; V-sum → xb2
 *   Step 8. wo proj: xb = wo @ xb2;  residual: x += xb
 */

#include "transformer/mla_attention.h"
#include "math/parallel_matmul.h"
#include "math/matmul_q4k.h"
#include "math/simd_dispatch.h"
#include "math/batched_matmul.h"
#include "core/run_state.h"
#include "core/debug.h"
#include "core/step_timing.h"
#include "kv_cache/kv_quant_ops.h"
#include "memory/thread_buf.h"
#include "transformer/attn_tiled.h"
#include "transformer/dense_matmul_dispatch.h"
#include "core/log.h"

#include <math.h>
#include <string.h>
#include <stdlib.h>

/* ── YaRN RoPE helpers ─────────────────────────────────────────────────── */

/* Compute per-dimension ramp blend: 1=extrapolate (no scale), 0=interpolate (scaled).
 * i0 is the raw dimension index (0..n_dims-1), not half-index. */
static float rope_yarn_ramp(float low, float high, int i0) {
    float y = ((float)(i0 / 2) - low) / (high - low > 0.001f ? high - low : 0.001f);
    if (y < 0.0f) y = 0.0f;
    if (y > 1.0f) y = 1.0f;
    return 1.0f - y;  /* 1=extrapolate, 0=interpolate */
}

/* Compute YaRN correction dimension bounds for the blend zone.
 * corr[0]=low, corr[1]=high: dims below low are fully extrapolated (no scaling),
 * dims above high are fully interpolated (scaled by freq_scale).
 * Matches ggml_rope_yarn_corr_dims() from llama.cpp exactly. */
static void yarn_corr_dims(int n_dims, int n_ctx_orig, float freq_base,
                            float beta_fast, float beta_slow, float corr[2]) {
    static const float M_PI_F = 3.14159265358979323846f;
    float log_base = logf(freq_base);
    float start = floorf((float)n_dims * logf((float)n_ctx_orig / (beta_fast * 2.0f * M_PI_F))
                         / (2.0f * log_base));
    float end   = ceilf ((float)n_dims * logf((float)n_ctx_orig / (beta_slow * 2.0f * M_PI_F))
                         / (2.0f * log_base));
    corr[0] = (start < 0.0f) ? 0.0f : (start > (float)(n_dims - 1) ? (float)(n_dims - 1) : start);
    corr[1] = (end   < 0.0f) ? 0.0f : (end   > (float)(n_dims - 1) ? (float)(n_dims - 1) : end);
}

/*
 * Apply NORMAL-type RoPE with full YaRN frequency interpolation.
 * NORMAL = interleaved pairs (v[2i], v[2i+1]) — NOT NEOX layout.
 *
 * YaRN blends theta per-dimension:
 *   - low-freq dims (i < corr[0]/2): use theta_extrap (no scaling)
 *   - high-freq dims (i > corr[1]/2): use theta_interp = freq_scale * theta_extrap
 *   - mid dims: linear blend
 * attn_factor scales the cos/sin amplitude: compensates for energy change from scaling.
 *
 * Parameters come from Config YaRN fields, set by config_from_gguf().
 */
static void rope_apply_yarn(float *v, const float *freq, int d, int pos,
                             float freq_scale, float ext_factor, float attn_factor,
                             const float corr[2]) {
    int half = d / 2;
    for (int i = 0; i < half; i++) {
        float theta_extrap = (float)pos * freq[i];          /* base angle */
        float theta_interp = freq_scale * theta_extrap;     /* scaled angle */

        float theta;
        float mscale = attn_factor;
        if (ext_factor != 0.0f) {
            float ramp = rope_yarn_ramp(corr[0], corr[1], 2 * i) * ext_factor;
            theta = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
            /* energy compensation: mscale *= (1 + 0.1 * ln(1/freq_scale)) */
            mscale *= 1.0f + 0.1f * logf(1.0f / freq_scale);
        } else {
            theta = theta_interp;
        }

        float c = cosf(theta) * mscale;
        float s = sinf(theta) * mscale;
        float x0 = v[2 * i];
        float x1 = v[2 * i + 1];
        v[2 * i]     = x0 * c - x1 * s;
        v[2 * i + 1] = x0 * s + x1 * c;
    }
}

/* Dispatch helper for MLA projection matmuls.
 * Three paths, selected at runtime from weight flags set by gguf_loader:
 *   1. has_mla_quant=true  → zero-copy Q4_K kernel (best performance for GGUF)
 *   2. is_float=true       → F32 dequantized path  (fallback for non-Q4K GGUF)
 *   3. else                → packed ternary path   (native .bin models)
 * Adding a new quant type: add a flag to TransformerWeights, set in gguf_loader,
 * add a branch here. Never hardcode tensor names or dimension checks. */
#define MLA_MATMUL(out, in, wptr, sptr, n_in, n_out)                       \
    do {                                                                    \
        if (w->has_mla_quant) {                                             \
            parallel_matmul_q4k((out), (in),                               \
                (const uint8_t *)(wptr), (n_in), (n_out), tp);             \
        } else if (is_float) {                                              \
            parallel_matmul_float32((out), (in), (const float *)(wptr),    \
                                    (n_in), (n_out), tp);                   \
        } else {                                                            \
            parallel_ternary_matmul_packed((out), (in),                    \
                (const tn_u8 *)(wptr), (n_in), (n_out), (sptr), tp);      \
        }                                                                   \
    } while (0)

/* The attention shape both paths share. */
typedef struct {
    int nope, rope, v_dim, n_kv_h, head_dim;   /* head_dim: the KV cache's row stride */
    float iscale;
} MlaDims;

/* The split layout's rows at (layer, kv_h, physical position p): k_nope
 * and v in the generic K/V cache, the shared rope key in k_rope_cache.
 * Paged (s->kv_table, ROADMAP 3.3), the pool keeps one head more than the
 * model (n_kv_h + 1), and the rope key is that extra head's K row; the
 * pool's rows are kv_row_floats wide (kv_pool_shape_for). */
static float *mla_k_row(const RunState *s, int layer, int kv_h, int p, const MlaDims *d) {
    if (!s->kv_table)
        return s->key_cache +
               KV_CACHE_IDX(layer, kv_h, p, 0, d->n_kv_h, s->max_seq_len, d->head_dim);
    return s->key_cache + kv_row(s, layer, kv_h, p, d->n_kv_h + 1) * (size_t)s->kv_row_floats;
}

static float *mla_v_row(const RunState *s, int layer, int kv_h, int p, const MlaDims *d) {
    if (!s->kv_table)
        return s->value_cache +
               KV_CACHE_IDX(layer, kv_h, p, 0, d->n_kv_h, s->max_seq_len, d->head_dim);
    return s->value_cache + kv_row(s, layer, kv_h, p, d->n_kv_h + 1) * (size_t)s->kv_row_floats;
}

static float *mla_rope_row(const RunState *s, int layer, int p, const MlaDims *d) {
    if (!s->kv_table) return s->k_rope_cache[layer] + (size_t)p * d->rope;
    return mla_k_row(s, layer, d->n_kv_h, p, d);
}

/* The absorbed layout's [latent | rope key] row at (layer, physical
 * position p): mla_kv_cache, or paged the K row of the pool's one head. */
static float *mla_latent_row(const RunState *s, int layer, int p, int row_w) {
    if (!s->kv_table) return s->mla_kv_cache + ((size_t)layer * s->max_seq_len + p) * row_w;
    return s->key_cache + kv_row(s, layer, 0, p, 1) * (size_t)s->kv_row_floats;
}

/* q . K scores of one head for query position pos over its valid_ctx
 * positions: att[t] = (q_nope . k_nope[t] + q_rope . k_rope[t]) * iscale.
 * The single-token and the rows path both call this (and mla_head_values),
 * so a row gets the same bits whichever path computes it. */
static void mla_head_scores(float *att, const float *q_h, const RunState *s, int layer,
                            int kv_h, int pos, int valid_ctx, const MlaDims *d) {
    for (int t = 0; t < valid_ctx; t++) {
        int hist     = (pos >= valid_ctx) ? (pos - valid_ctx + 1 + t) : t;
        int mapped_t = sw_map_position(&s->sw, hist);
        float score  = tn_vec_dot(q_h, mla_k_row(s, layer, kv_h, mapped_t, d), d->nope);
        score += tn_vec_dot(q_h + d->nope, mla_rope_row(s, layer, mapped_t, d), d->rope);
        att[t] = score * d->iscale;
    }
}

/* out_h += sum_t att[t] * V[t] over the same positions (out_h zeroed by the caller). */
static void mla_head_values(float *out_h, const float *att, const RunState *s, int layer,
                            int kv_h, int pos, int valid_ctx, const MlaDims *d) {
    for (int t = 0; t < valid_ctx; t++) {
        int hist     = (pos >= valid_ctx) ? (pos - valid_ctx + 1 + t) : t;
        int mapped_t = sw_map_position(&s->sw, hist);
        float  a     = att[t];
        const float *v_vec = mla_v_row(s, layer, kv_h, mapped_t, d);
        for (int i = 0; i < d->v_dim; i++) out_h[i] += a * v_vec[i];
    }
}

static TernaryError mla_absorbed_forward_rows(RunState *const *states, const int *pos_arr,
                                              SpecBatchScratch *sb, const TransformerWeights *w,
                                              const Config *cfg, const MoEConfig *mc, int layer,
                                              int n_tokens, ThreadPool *tp);

void mla_attention_forward(RunState *s, const TransformerWeights *w,
                            const Config *cfg, const MoEConfig *mc,
                            int layer, int pos, ThreadPool *tp) {
    /* The absorbed layout has one path: this token is a one-row step over
     * the state's own buffers (x, xb, xb2 are dim wide, as the rows path
     * needs). */
    if (mc->mla_absorbed) {
        SpecBatchScratch one;
        memset(&one, 0, sizeof(one));
        one.n_tokens = 1;
        one.dim = cfg->dim;
        one.x = s->x;
        one.xb = s->xb;
        one.xb2 = s->xb2;
        RunState *st[1] = { s };
        if (mla_absorbed_forward_rows(st, &pos, &one, w, cfg, mc, layer, 1, tp) != TN_OK)
            DLOG_ERROR("[mla] layer {}: out of memory for the attention scratch", layer);
        return;
    }
    const int dim      = cfg->dim;
    const int n_heads  = cfg->n_heads;
    const int n_kv_h   = cfg->n_kv_heads;
    const int nope     = mc->qk_nope_head_dim;
    const int rope     = mc->qk_rope_head_dim;
    const int lora     = mc->kv_lora_rank;
    const int v_dim    = mc->v_head_dim;
    const int max_seq  = s->max_seq_len;
    const int kv_mul   = n_heads / n_kv_h;
    const int head_dim = dim / n_heads;        /* KV cache stride */

    /* kq_scale: matches llama.cpp deepseek2.cpp formula.
     * mscale_kq = 1 + rope_yarn_log_mul * ln(1/freq_scale)
     *           = 1 + 0.0707 * ln(40) = 1.2608  (for DeepSeek-V2-Lite)
     * iscale = mscale_kq^2 / sqrt(nope + rope)
     * When YaRN is inactive (ext_factor==0 or log_mul==0), use standard 1/sqrt(d). */
    float iscale;
    {
        float mscale_kq = 1.0f;
        if (cfg->rope_yarn_ext_factor != 0.0f && cfg->rope_yarn_log_mul != 0.0f
                && cfg->rope_freq_scale < 1.0f) {
            /* freq_scale = 1/factor; ln(factor) = ln(1/freq_scale) = -ln(freq_scale) */
            mscale_kq = 1.0f + cfg->rope_yarn_log_mul * logf(1.0f / cfg->rope_freq_scale);
        }
        iscale = mscale_kq * mscale_kq / sqrtf((float)(nope + rope));
    }

    const int q_rows   = n_heads * (nope + rope);  /* 3072 */
    const int kva_rows = lora + rope;               /*  576 */
    const int kvb_rows = n_kv_h * (nope + v_dim);  /* 4096 */
    const MlaDims dims = { nope, rope, v_dim, n_kv_h, head_dim, iscale };

    /* Dispatch to float32 or ternary matmul */
    const bool is_float = !w->layers_are_ternary;

    /* YaRN RoPE parameters from config */
    float corr[2];
    yarn_corr_dims(rope, cfg->rope_orig_ctx_len, cfg->rope_theta,
                   cfg->rope_yarn_beta_fast, cfg->rope_yarn_beta_slow, corr);
    float yarn_freq_scale  = cfg->rope_freq_scale;
    float yarn_ext_factor  = cfg->rope_yarn_ext_factor;
    float yarn_attn_factor = cfg->rope_yarn_attn_factor;

    int mapped_pos = sw_map_position(&s->sw, pos);

    /* Step 1: RMSNorm */
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    tn_rmsnorm(s->xb, s->x, w->rms_att_weight[layer], dim, cfg->rms_norm_eps);
    if (t_step) {
        tn_step_timing_add(TN_STEP_4_PRE_ATTN_RMSNORM,
                           tn_step_timing_now_ns() - t_step);
    }
    DBG_DUMP(layer, "attn_norm", s->xb, dim);

    /* Step 2: KV compress → hb2 (kva_rows ≤ hidden_dim) */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    MLA_MATMUL(s->hb2, s->xb, w->mla_wkv_a[layer], w->mla_skv_a[layer],
               dim, kva_rows);
    if (t_step) {
        tn_step_timing_add(TN_STEP_6_KV_A_COMPRESSION,
                           tn_step_timing_now_ns() - t_step);
    }
    float *kv_latent  = s->hb2;           /* hb2[0..lora-1]  */
    float *k_rope_cur = s->hb2 + lora;    /* hb2[lora..lora+rope-1] */

    /* Step 2b: Apply KV-A norm to kv_latent (before KV-B expansion) */
    if (w->rms_attn_sub_norm && w->rms_attn_sub_norm[layer]) {
        t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
        tn_rmsnorm(kv_latent, kv_latent, w->rms_attn_sub_norm[layer], lora, cfg->rms_norm_eps);
        if (t_step) {
            tn_step_timing_add(TN_STEP_7_KV_A_LATENT_NORM,
                               tn_step_timing_now_ns() - t_step);
        }
    }
    DBG_DUMP(layer, "kv_cmpr", kv_latent, lora);

    /* Step 3: KV expand → hb  (kvb_rows ≤ hidden_dim; e.g. 4096 << 11008) */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    MLA_MATMUL(s->hb, kv_latent, w->mla_wkv_b[layer], w->mla_skv_b[layer],
               lora, kvb_rows);
    if (t_step) {
        tn_step_timing_add(TN_STEP_8_KV_B_EXPANSION,
                           tn_step_timing_now_ns() - t_step);
    }
    DBG_DUMP(layer, "kv", s->hb, kvb_rows);
    /* Store k_nope and v to caches before hb is overwritten */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    for (int kv_h = 0; kv_h < n_kv_h; kv_h++) {
        float *k_nope_src = s->hb + kv_h * (nope + v_dim);
        float *v_src      = k_nope_src + nope;
        memcpy(mla_k_row(s, layer, kv_h, mapped_pos, &dims), k_nope_src,
               (size_t)nope * sizeof(float));
        memcpy(mla_v_row(s, layer, kv_h, mapped_pos, &dims), v_src, (size_t)v_dim * sizeof(float));
    }
    if (t_step) {
        tn_step_timing_add(TN_STEP_10_KV_CACHE_WRITE,
                           tn_step_timing_now_ns() - t_step);
    }

    /* Step 4: Q projection → hb  (q_rows ≤ hidden_dim; overwrites kv_full, already cached) */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    MLA_MATMUL(s->hb, s->xb, w->mla_wq[layer], w->mla_sq[layer], dim, q_rows);
    if (t_step) {
        tn_step_timing_add(TN_STEP_5_Q_PROJECTION,
                           tn_step_timing_now_ns() - t_step);
    }
    float *q_full = s->hb;   /* [n_heads][nope + rope] */
    DBG_DUMP(layer, "q", q_full, q_rows);

    /* Step 5: Apply RoPE to k_rope_cur (in hb2, shared) and q_rope per head (in hb).
     * CRITICAL: use mla_rope_freq (computed for rope_dim=64), NOT s->rope_freq
     * (which is computed for head_dim=128 and gives wrong frequencies).
     * Full YaRN per-dimension blending: low-freq dims use unscaled theta,
     * high-freq dims use scaled theta (freq_scale), blend zone in between. */
    const float *rf = s->mla_rope_freq;
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    rope_apply_yarn(k_rope_cur, rf, rope, pos, yarn_freq_scale, yarn_ext_factor,
                    yarn_attn_factor, corr);
    DBG_DUMP(layer, "k_pe", k_rope_cur, rope);
    for (int h = 0; h < n_heads; h++)
        rope_apply_yarn(q_full + h * (nope + rope) + nope, rf, rope, pos,
                        yarn_freq_scale, yarn_ext_factor, yarn_attn_factor, corr);
    if (t_step) {
        tn_step_timing_add(TN_STEP_9_YARN_ROPE,
                           tn_step_timing_now_ns() - t_step);
    }
    /* Dump q_pe: first head's rope portion */
    DBG_DUMP(layer, "q_pe", q_full + nope, rope);

    /* Step 6: Store k_rope_cur to k_rope_cache */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    memcpy(mla_rope_row(s, layer, mapped_pos, &dims), k_rope_cur, (size_t)rope * sizeof(float));
    if (t_step) {
        tn_step_timing_add(TN_STEP_10_KV_CACHE_WRITE,
                           tn_step_timing_now_ns() - t_step);
    }

    /* Step 7: Attention */
    sw_advance(&s->sw);
    int valid_ctx = sw_valid_count(&s->sw, pos);

    memset(s->xb2, 0, (size_t)(n_heads * v_dim) * sizeof(float));

    for (int h = 0; h < n_heads; h++) {
        float *q_nope_h   = q_full + h * (nope + rope);
        int    kv_h       = h / kv_mul;
        float *att        = s->att + h * max_seq;

        t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
        mla_head_scores(att, q_nope_h, s, layer, kv_h, pos, valid_ctx, &dims);
        /* Step 11: dump pre-softmax attention scores for head 0 */
        if (h == 0) { DBG_DUMP(layer, "attn_score_h0", att, valid_ctx); }
        tn_softmax(att, valid_ctx);
        /* Step 11: dump post-softmax attention weights for head 0 */
        if (h == 0) { DBG_DUMP(layer, "attn_soft_h0", att, valid_ctx); }
        if (t_step) {
            tn_step_timing_add(TN_STEP_11_ATTN_SCORE,
                               tn_step_timing_now_ns() - t_step);
        }

        float *out_h = s->xb2 + h * v_dim;
        t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
        mla_head_values(out_h, att, s, layer, kv_h, pos, valid_ctx, &dims);
        if (t_step) {
            tn_step_timing_add(TN_STEP_12_POST_ATTN,
                               tn_step_timing_now_ns() - t_step);
        }
    }

    /* Step 12: V-weighted sum output (pre-W_o projection) */
    DBG_DUMP(layer, "attn_v_out", s->xb2, n_heads * v_dim);

    /* Step 8: wo projection → xb; residual */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    MLA_MATMUL(s->xb, s->xb2, w->wo[layer], w->so[layer], n_heads * v_dim, dim);
    /* Step 12: W_o projection output (pre-residual) */
    DBG_DUMP(layer, "attn_wo_out", s->xb, dim);
    for (int i = 0; i < dim; i++) s->x[i] += s->xb[i];
    if (t_step) {
        tn_step_timing_add(TN_STEP_12_POST_ATTN,
                           tn_step_timing_now_ns() - t_step);
    }
    /* Step 12: post-attention residual (x after += xb) */
    DBG_DUMP(layer, "attn_resid", s->x, dim);

    if (g_tn_verbose) {
        char tag[48];
        snprintf(tag, sizeof(tag), "L%02d mla-attn out x", layer);
        dbg_vec_stats(tag, s->x, dim);
    }
}

/* ── MLA attention over rows of several sequences (2026-11-17, ROADMAP 3.1) ──
 *
 * Row k belongs to states[k] at position pos_arr[k]: one sequence's
 * consecutive tokens (prefill, speculative verify) and one token from each of
 * several sequences (continuous batching) are the same computation, as in
 * attention_forward_rows() (attention.c; see its header comment for why the
 * write phase can run for every row before any row reads). The projections
 * run once over all rows; the KV-A norm, RoPE, the cache writes and the
 * attention read are per row, in that row's own state. Each row gets the
 * single-token path's bits: the batched Q4_K and F32 kernels equal their
 * one-row forms per row, and the attention arithmetic is the shared
 * mla_head_scores()/mla_head_values(). Ternary weights take the batched
 * ternary kernel, whose sums round differently from the one-row kernel's. */

/* rows x the projection widths, and the read phase's score slices */
static TN_THREAD_LOCAL TnThreadBuf s_mla_rows_buf;
static TN_THREAD_LOCAL TnThreadBuf s_mla_att_buf;

/* out[k][n_out] = W in[k] for n_tokens rows, in the format the loader gave
 * the MLA projections (the batched form of MLA_MATMUL). */
static void mla_matmul_rows(const TransformerWeights *w, float *out, const float *in,
                            const tn_i8 *wptr, float scale, int n_in, int n_out, int n_tokens,
                            ThreadPool *tp) {
    if (w->has_mla_quant)
        parallel_matmul_q4k_tokens(out, in, (const uint8_t *)wptr, n_in, n_out, n_tokens, tp);
    else if (!w->layers_are_ternary)
        tn_matmul_f32_batch(out, in, (const float *)wptr, n_in, n_out, n_tokens, tp);
    else
        tn_ternary_matmul_packed_batch(out, in, (const tn_u8 *)wptr, n_in, n_out, scale,
                                       n_tokens, tp);
}

typedef struct {
    RunState *const *states;
    const int *pos_arr;
    const float *q;      /* [n_tokens][n_heads * (nope + rope)] */
    float *out;          /* [n_tokens][n_heads * v_dim] */
    const MlaDims *d;
    int layer, n_heads, kv_mul, n_tokens, att_stride;
    float *att;          /* [threads][att_stride] */
} MlaReadArgs;

/* Item i is (head i % n_heads, row i / n_heads); scores go to this thread's
 * slice of a->att, so any two items can run at once. */
static void mla_read_items(void *arg, int thread_id, int start, int end) {
    const MlaReadArgs *a = (const MlaReadArgs *)arg;
    const MlaDims *d = a->d;
    float *att = a->att + (size_t)thread_id * (size_t)a->att_stride;
    for (int i = start; i < end; i++) {
        const int h = i % a->n_heads, k = i / a->n_heads;
        const RunState *s = a->states[k];
        const int pos = a->pos_arr[k], valid_ctx = sw_valid_count(&s->sw, pos);
        const float *q_h = a->q + ((size_t)k * a->n_heads + h) * (size_t)(d->nope + d->rope);
        float *out_h = a->out + ((size_t)k * a->n_heads + h) * (size_t)d->v_dim;
        mla_head_scores(att, q_h, s, a->layer, h / a->kv_mul, pos, valid_ctx, d);
        tn_softmax(att, valid_ctx);
        memset(out_h, 0, (size_t)d->v_dim * sizeof(float));
        mla_head_values(out_h, att, s, a->layer, h / a->kv_mul, pos, valid_ctx, d);
    }
}

TernaryError mla_attention_forward_rows(RunState *const *states, const int *pos_arr,
                                        SpecBatchScratch *sb, const TransformerWeights *w,
                                        const Config *cfg, const MoEConfig *mc, int layer,
                                        int n_tokens, ThreadPool *tp) {
    if (mc->mla_absorbed)
        return mla_absorbed_forward_rows(states, pos_arr, sb, w, cfg, mc, layer, n_tokens, tp);
    const int dim      = cfg->dim;
    const int n_heads  = cfg->n_heads;
    const int n_kv_h   = cfg->n_kv_heads;
    const int nope     = mc->qk_nope_head_dim;
    const int rope     = mc->qk_rope_head_dim;
    const int lora     = mc->kv_lora_rank;
    const int v_dim    = mc->v_head_dim;
    const int kv_mul   = n_heads / n_kv_h;
    const int head_dim = dim / n_heads;
    const int q_rows   = n_heads * (nope + rope);
    const int kva_rows = lora + rope;
    const int kvb_rows = n_kv_h * (nope + v_dim);
    const int out_w    = n_heads * v_dim;

    /* Every row's state needs the MLA caches (mla_run_state_alloc, or the
     * batch core's pool: kv_table) as F32 rows, no --kv-type. */
    for (int k = 0; k < n_tokens; k++) {
        const RunState *s = states[k];
        if ((!s->kv_table && !s->k_rope_cache) || !s->mla_rope_freq || !s->key_cache ||
            !s->value_cache || s->kv_type != KV_TYPE_F32)
            return TN_ERR_UNSUPPORTED;
    }
    float iscale;
    {
        float mscale_kq = 1.0f;
        if (cfg->rope_yarn_ext_factor != 0.0f && cfg->rope_yarn_log_mul != 0.0f
                && cfg->rope_freq_scale < 1.0f) {
            mscale_kq = 1.0f + cfg->rope_yarn_log_mul * logf(1.0f / cfg->rope_freq_scale);
        }
        iscale = mscale_kq * mscale_kq / sqrtf((float)(nope + rope));
    }
    const MlaDims dims = { nope, rope, v_dim, n_kv_h, head_dim, iscale };
    float corr[2];
    yarn_corr_dims(rope, cfg->rope_orig_ctx_len, cfg->rope_theta,
                   cfg->rope_yarn_beta_fast, cfg->rope_yarn_beta_slow, corr);

    /* Scratch: [rows][kva | lora | kvb | q | out] floats. */
    const size_t nt = (size_t)n_tokens;
    const size_t per_row = (size_t)kva_rows + (size_t)lora + (size_t)kvb_rows + (size_t)q_rows +
                           (size_t)out_w;
    float *kva = (float *)tn_thread_buf(&s_mla_rows_buf, nt * per_row * sizeof(float));
    if (!kva) return TN_ERR_OOM;
    float *latent = kva + nt * (size_t)kva_rows;
    float *kvb = latent + nt * (size_t)lora;
    float *q = kvb + nt * (size_t)kvb_rows;
    float *attn_out = q + nt * (size_t)q_rows;

    /* Step 1: RMSNorm, per row. */
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    for (int k = 0; k < n_tokens; k++)
        tn_rmsnorm(sb->xb + (size_t)k * dim, sb->x + (size_t)k * dim,
                   w->rms_att_weight[layer], dim, cfg->rms_norm_eps);
    if (t_step) tn_step_timing_add(TN_STEP_4_PRE_ATTN_RMSNORM, tn_step_timing_now_ns() - t_step);

    /* Step 2: KV compress over all rows, then each row's latent normed and
     * packed for the KV expand. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    mla_matmul_rows(w, kva, sb->xb, w->mla_wkv_a[layer], w->mla_skv_a[layer], dim, kva_rows,
                    n_tokens, tp);
    if (t_step) tn_step_timing_add(TN_STEP_6_KV_A_COMPRESSION, tn_step_timing_now_ns() - t_step);
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    for (int k = 0; k < n_tokens; k++) {
        float *lat_k = kva + (size_t)k * kva_rows;
        if (w->rms_attn_sub_norm && w->rms_attn_sub_norm[layer])
            tn_rmsnorm(lat_k, lat_k, w->rms_attn_sub_norm[layer], lora, cfg->rms_norm_eps);
        memcpy(latent + (size_t)k * lora, lat_k, (size_t)lora * sizeof(float));
    }
    if (t_step) tn_step_timing_add(TN_STEP_7_KV_A_LATENT_NORM, tn_step_timing_now_ns() - t_step);

    /* Step 3: KV expand over all rows. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    mla_matmul_rows(w, kvb, latent, w->mla_wkv_b[layer], w->mla_skv_b[layer], lora, kvb_rows,
                    n_tokens, tp);
    if (t_step) tn_step_timing_add(TN_STEP_8_KV_B_EXPANSION, tn_step_timing_now_ns() - t_step);

    /* Step 4: Q projection over all rows. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    mla_matmul_rows(w, q, sb->xb, w->mla_wq[layer], w->mla_sq[layer], dim, q_rows, n_tokens, tp);
    if (t_step) tn_step_timing_add(TN_STEP_5_Q_PROJECTION, tn_step_timing_now_ns() - t_step);

    /* Step 5: RoPE on each row's shared k_rope and per-head q_rope at the
     * row's own position. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    for (int k = 0; k < n_tokens; k++) {
        const float *rf = states[k]->mla_rope_freq;
        rope_apply_yarn(kva + (size_t)k * kva_rows + lora, rf, rope, pos_arr[k],
                        cfg->rope_freq_scale, cfg->rope_yarn_ext_factor,
                        cfg->rope_yarn_attn_factor, corr);
        for (int h = 0; h < n_heads; h++)
            rope_apply_yarn(q + (size_t)k * q_rows + (size_t)h * (nope + rope) + nope, rf, rope,
                            pos_arr[k], cfg->rope_freq_scale, cfg->rope_yarn_ext_factor,
                            cfg->rope_yarn_attn_factor, corr);
    }
    if (t_step) tn_step_timing_add(TN_STEP_9_YARN_ROPE, tn_step_timing_now_ns() - t_step);

    /* Step 6: k_nope, v and k_rope into each row's own cache. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    for (int k = 0; k < n_tokens; k++) {
        RunState *s = states[k];
        const int mapped_pos = sw_map_position(&s->sw, pos_arr[k]);
        const float *kv_k = kvb + (size_t)k * kvb_rows;
        for (int kv_h = 0; kv_h < n_kv_h; kv_h++) {
            const float *k_nope_src = kv_k + (size_t)kv_h * (nope + v_dim);
            memcpy(mla_k_row(s, layer, kv_h, mapped_pos, &dims), k_nope_src,
                   (size_t)nope * sizeof(float));
            memcpy(mla_v_row(s, layer, kv_h, mapped_pos, &dims), k_nope_src + nope,
                   (size_t)v_dim * sizeof(float));
        }
        memcpy(mla_rope_row(s, layer, mapped_pos, &dims), kva + (size_t)k * kva_rows + lora,
               (size_t)rope * sizeof(float));
        sw_advance(&s->sw);   /* kept for parity; see attention_forward_rows()'s comment */
    }
    if (t_step) tn_step_timing_add(TN_STEP_10_KV_CACHE_WRITE, tn_step_timing_now_ns() - t_step);

    /* Step 7: the read phase, (head, row) items over the pool once the rows
     * hold --attn-parallel-min-ctx positions of context in all. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    {
        int work = 0, max_valid = 1;
        for (int k = 0; k < n_tokens; k++) {
            int v = sw_valid_count(&states[k]->sw, pos_arr[k]);
            work += v;
            if (v > max_valid) max_valid = v;
        }
        const int min_ctx = attn_parallel_min_ctx_get();
        const int pooled = tp && min_ctx > 0 && work >= min_ctx;
        const int threads = pooled ? tp->num_threads : 1;
        MlaReadArgs ra = { states, pos_arr, q, attn_out, &dims, layer, n_heads, kv_mul, n_tokens,
                           (max_valid + 15) & ~15, NULL };
        ra.att = (float *)tn_thread_buf(&s_mla_att_buf, (size_t)threads * (size_t)ra.att_stride *
                                                        sizeof(float));
        if (!ra.att) return TN_ERR_OOM;
        const int items = n_heads * n_tokens;
        if (pooled && items > 1) threadpool_dispatch_chunked(tp, mla_read_items, &ra, items, 1);
        else                     mla_read_items(&ra, 0, 0, items);
    }
    if (t_step) tn_step_timing_add(TN_STEP_11_ATTN_SCORE, tn_step_timing_now_ns() - t_step);

    /* Step 8: output projection over all rows, then the residual. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    mla_matmul_rows(w, sb->xb2, attn_out, w->wo[layer], w->so[layer], out_w, dim, n_tokens, tp);
    tn_vec_add(sb->x, sb->x, sb->xb2, n_tokens * dim);
    if (t_step) tn_step_timing_add(TN_STEP_12_POST_ATTN, tn_step_timing_now_ns() - t_step);
    return TN_OK;
}

/* ── Absorbed MLA over a latent cache (2026-11-29, B14b) ─────────────────
 *
 * The split layout of current llama.cpp conversions (llama.cpp
 * deepseek2.cpp, is_mla): per position the cache keeps the normed KV latent
 * c (kv_lora_rank) and the roped shared key k_pe (RunState.mla_kv_cache).
 * Head h's key projection k_b[h] is absorbed into its query and its value
 * projection v_b[h] applied after the weighted sum of latents:
 *
 *   q_abs = k_b[h] q_nope                       (kv_lora_rank)
 *   s[t]  = (q_abs . c[t] + q_pe . k_pe[t]) * kq_scale
 *   o_h   = v_b[h] (sum_t softmax(s)[t] c[t])   (v_head_dim)
 *
 * This is the attention of the legacy path with k_nope = k_b^T c and
 * v = v_b c, without materializing either: the cache holds kv_lora_rank +
 * rope floats per position and layer instead of n_heads (nope + v). Rows
 * as in the legacy rows path: the projections run once over all rows, then
 * each row's latent is normed, roped and written to its own state, then
 * (head, row) items run on the pool. An item runs its head's two small
 * matmuls inline (tp = NULL: the pool is not reentrant), so a row's result
 * does not depend on which rows share its step. */

/* Rows scratch of the dispatching thread and per-thread item scratch. */
static TN_THREAD_LOCAL TnThreadBuf s_mla_abs_buf;
static TN_THREAD_LOCAL TnThreadBuf s_mla_abs_items;

typedef struct {
    RunState *const *states;
    const int *pos_arr;
    const float *q;          /* [n_tokens][n_heads * (nope + rope)], q_pe roped */
    float *out;              /* [n_tokens][n_heads * v_dim] */
    const tn_i8 *k_b, *v_b;  /* this layer's per-head stacks */
    int k_b_type, v_b_type;
    size_t k_b_head, v_b_head;   /* bytes of one head's matrix */
    int layer, n_heads, nope, rope, lora, v_dim, item_stride;
    float scale;
    float *scratch;          /* [threads][item_stride]: q_abs | latent sum | scores */
} MlaAbsArgs;

/* Item i is (head i % n_heads, row i / n_heads). */
static void mla_absorbed_items(void *arg, int thread_id, int start, int end) {
    const MlaAbsArgs *a = (const MlaAbsArgs *)arg;
    const int row_w = a->lora + a->rope, qw = a->nope + a->rope;
    float *q_abs = a->scratch + (size_t)thread_id * (size_t)a->item_stride;
    float *lat = q_abs + a->lora;
    float *att = lat + a->lora;
    for (int i = start; i < end; i++) {
        const int h = i % a->n_heads, k = i / a->n_heads;
        const RunState *s = a->states[k];
        const int pos = a->pos_arr[k], valid = sw_valid_count(&s->sw, pos);
        const float *q_h = a->q + ((size_t)k * a->n_heads + h) * (size_t)qw;
        tn_dense_matmul_dispatch(q_abs, q_h, a->k_b + (size_t)h * a->k_b_head, a->k_b_type,
                                 a->nope, a->lora, NULL);
        for (int t = 0; t < valid; t++) {
            const int hist = pos >= valid ? pos - valid + 1 + t : t;
            const float *r = mla_latent_row(s, a->layer, sw_map_position(&s->sw, hist), row_w);
            att[t] = (tn_vec_dot(q_abs, r, a->lora) + tn_vec_dot(q_h + a->nope, r + a->lora,
                                                                 a->rope)) * a->scale;
        }
        tn_softmax(att, valid);
        memset(lat, 0, (size_t)a->lora * sizeof(float));
        for (int t = 0; t < valid; t++) {
            const int hist = pos >= valid ? pos - valid + 1 + t : t;
            tn_vec_saxpy(lat, att[t], mla_latent_row(s, a->layer, sw_map_position(&s->sw, hist),
                                                     row_w),
                         a->lora);
        }
        tn_dense_matmul_dispatch(a->out + ((size_t)k * a->n_heads + h) * (size_t)a->v_dim, lat,
                                 a->v_b + (size_t)h * a->v_b_head, a->v_b_type, a->lora,
                                 a->v_dim, NULL);
    }
}

/* q[k] (all heads, q_pe not yet roped) for every row of xb: attn_q, or the
 * query LoRA attn_q_a, its RMSNorm and attn_q_b (qa: [n_tokens][q_lora]). */
static void mla_absorbed_query(float *q, float *qa, const float *xb, const TransformerWeights *w,
                               const Config *cfg, const MoEConfig *mc, int layer, int q_rows,
                               int n_tokens, ThreadPool *tp) {
    const int ql = mc->q_lora_rank;
    if (ql <= 0) {
        tn_dense_matmul_dispatch_batch(q, xb, w->mla_wq[layer], w->mla_wq_type[layer], cfg->dim,
                                       q_rows, n_tokens, tp);
        return;
    }
    tn_dense_matmul_dispatch_batch(qa, xb, w->mla_wq_a[layer], w->mla_wq_a_type[layer], cfg->dim,
                                   ql, n_tokens, tp);
    for (int k = 0; k < n_tokens; k++)
        tn_rmsnorm(qa + (size_t)k * ql, qa + (size_t)k * ql, w->mla_q_a_norm[layer], ql,
                   cfg->rms_norm_eps);
    tn_dense_matmul_dispatch_batch(q, qa, w->mla_wq_b[layer], w->mla_wq_b_type[layer], ql, q_rows,
                                   n_tokens, tp);
}

/* The write phase: each row's latent normed, its k_pe and q_pe roped at the
 * row's position, and [latent | k_pe] stored at that position of the row's
 * own cache. Every row writes before any row reads (see
 * attention_forward_rows()), so a sequence's later rows see its earlier
 * ones of the same step. */
static void mla_absorbed_write(RunState *const *states, const int *pos_arr, float *kva, float *q,
                               const TransformerWeights *w, const Config *cfg,
                               const MoEConfig *mc, int layer, int n_tokens) {
    const int lora = mc->kv_lora_rank, rope = mc->qk_rope_head_dim, nope = mc->qk_nope_head_dim;
    const int row_w = lora + rope, n_heads = cfg->n_heads;
    float corr[2];
    yarn_corr_dims(rope, cfg->rope_orig_ctx_len, cfg->rope_theta, cfg->rope_yarn_beta_fast,
                   cfg->rope_yarn_beta_slow, corr);
    for (int k = 0; k < n_tokens; k++) {
        RunState *s = states[k];
        const float *rf = s->mla_rope_freq;
        float *kv_k = kva + (size_t)k * row_w;
        tn_rmsnorm(kv_k, kv_k, w->rms_attn_sub_norm[layer], lora, cfg->rms_norm_eps);
        rope_apply_yarn(kv_k + lora, rf, rope, pos_arr[k], cfg->rope_freq_scale,
                        cfg->rope_yarn_ext_factor, cfg->rope_yarn_attn_factor, corr);
        for (int h = 0; h < n_heads; h++)
            rope_apply_yarn(q + ((size_t)k * n_heads + h) * (nope + rope) + nope, rf, rope,
                            pos_arr[k], cfg->rope_freq_scale, cfg->rope_yarn_ext_factor,
                            cfg->rope_yarn_attn_factor, corr);
        const int mapped = sw_map_position(&s->sw, pos_arr[k]);
        memcpy(mla_latent_row(s, layer, mapped, row_w), kv_k,
               (size_t)row_w * sizeof(float));
        sw_advance(&s->sw);   /* kept for parity with the legacy path */
    }
}

/* kq_scale of llama.cpp deepseek2.cpp: mscale^2 / sqrt(nope + rope), with
 * mscale = 1 + rope_yarn_log_mul ln(1 / freq_scale) under YaRN, else 1. */
static float mla_kq_scale(const Config *cfg, const MoEConfig *mc) {
    float mscale = 1.0f;
    if (cfg->rope_yarn_ext_factor != 0.0f && cfg->rope_yarn_log_mul != 0.0f &&
        cfg->rope_freq_scale < 1.0f)
        mscale = 1.0f + cfg->rope_yarn_log_mul * logf(1.0f / cfg->rope_freq_scale);
    return mscale * mscale / sqrtf((float)(mc->qk_nope_head_dim + mc->qk_rope_head_dim));
}

static TernaryError mla_absorbed_forward_rows(RunState *const *states, const int *pos_arr,
                                              SpecBatchScratch *sb, const TransformerWeights *w,
                                              const Config *cfg, const MoEConfig *mc, int layer,
                                              int n_tokens, ThreadPool *tp) {
    const int dim = cfg->dim, n_heads = cfg->n_heads, lora = mc->kv_lora_rank;
    const int nope = mc->qk_nope_head_dim, rope = mc->qk_rope_head_dim, v_dim = mc->v_head_dim;
    const int q_rows = n_heads * (nope + rope), kva_rows = lora + rope, out_w = n_heads * v_dim;
    const int ql = mc->q_lora_rank > 0 ? mc->q_lora_rank : 0;
    for (int k = 0; k < n_tokens; k++)
        if ((!states[k]->mla_kv_cache && !(states[k]->kv_table && states[k]->key_cache)) ||
            !states[k]->mla_rope_freq)
            return TN_ERR_UNSUPPORTED;

    /* Scratch: [rows][kva | q_lora | q | out] floats. */
    const size_t nt = (size_t)n_tokens;
    float *kva = (float *)tn_thread_buf(&s_mla_abs_buf, nt * ((size_t)kva_rows + (size_t)ql +
                                                              (size_t)q_rows + (size_t)out_w) *
                                                            sizeof(float));
    if (!kva) return TN_ERR_OOM;
    float *qa = kva + nt * (size_t)kva_rows;
    float *q = qa + nt * (size_t)ql;
    float *attn_out = q + nt * (size_t)q_rows;

    /* Step 1: RMSNorm, the query and the KV compression over all rows. */
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    for (int k = 0; k < n_tokens; k++)
        tn_rmsnorm(sb->xb + (size_t)k * dim, sb->x + (size_t)k * dim, w->rms_att_weight[layer],
                   dim, cfg->rms_norm_eps);
    mla_absorbed_query(q, qa, sb->xb, w, cfg, mc, layer, q_rows, n_tokens, tp);
    tn_dense_matmul_dispatch_batch(kva, sb->xb, w->mla_wkv_a[layer], w->mla_wkv_a_type[layer], dim,
                                   kva_rows, n_tokens, tp);
    if (t_step) tn_step_timing_add(TN_STEP_5_Q_PROJECTION, tn_step_timing_now_ns() - t_step);

    /* Step 2: norm, RoPE and the cache writes, row by row. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    mla_absorbed_write(states, pos_arr, kva, q, w, cfg, mc, layer, n_tokens);
    if (t_step) tn_step_timing_add(TN_STEP_10_KV_CACHE_WRITE, tn_step_timing_now_ns() - t_step);

    /* Step 3: the (head, row) items, always on the pool: each runs two
     * matmuls of kv_lora_rank x head width, worth a dispatch even at a
     * short context. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    int max_valid = 1;
    for (int k = 0; k < n_tokens; k++) {
        const int v = sw_valid_count(&states[k]->sw, pos_arr[k]);
        if (v > max_valid) max_valid = v;
    }
    const int items = n_heads * n_tokens;
    const int pooled = tp && tp->num_threads > 1 && items > 1;
    const int k_b_t = w->mla_wk_b_type[layer], v_b_t = w->mla_wv_b_type[layer];
    MlaAbsArgs a = { states, pos_arr, q, attn_out, w->mla_wk_b[layer], w->mla_wv_b[layer], k_b_t,
                     v_b_t, (size_t)lora * tn_dense_row_bytes(k_b_t, nope),
                     (size_t)v_dim * tn_dense_row_bytes(v_b_t, lora), layer, n_heads, nope, rope,
                     lora, v_dim, (2 * lora + max_valid + 15) & ~15, mla_kq_scale(cfg, mc), NULL };
    a.scratch = (float *)tn_thread_buf(&s_mla_abs_items, (size_t)(pooled ? tp->num_threads : 1) *
                                                             (size_t)a.item_stride * sizeof(float));
    if (!a.scratch) return TN_ERR_OOM;
    if (pooled) threadpool_dispatch_chunked(tp, mla_absorbed_items, &a, items, 1);
    else        mla_absorbed_items(&a, 0, 0, items);
    if (t_step) tn_step_timing_add(TN_STEP_11_ATTN_SCORE, tn_step_timing_now_ns() - t_step);

    /* Step 4: output projection over all rows, then the residual. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    tn_dense_matmul_dispatch_batch(sb->xb2, attn_out, w->wo[layer], w->wo_type[layer], out_w, dim,
                                   n_tokens, tp);
    tn_vec_add(sb->x, sb->x, sb->xb2, n_tokens * dim);
    if (t_step) tn_step_timing_add(TN_STEP_12_POST_ATTN, tn_step_timing_now_ns() - t_step);
    return TN_OK;
}
