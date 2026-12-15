/**
 * qwen35_attention.c
 *
 * Qwen3.5/3.6 hybrid attention: two structurally different per-layer
 * sub-paths selected by q35_layer_is_full_attn() (see moe_config.h).
 *
 * Full-attention layers (1 in every `full_attention_interval`):
 *   GQA with per-head RMSNorm on Q/K ("QK-norm"), partial rotary (only the
 *   first attn_rope_dim of attn_head_dim gets RoPE, NEOX/rotate-half pairing
 *   — NOT this codebase's default interleaved-pair convention, see
 *   rope_apply_neox_partial below), and a sigmoid output gate: the Q
 *   projection produces [Q | gate] doubled-width per head.
 *
 * Linear-attention layers (Gated DeltaNet):
 *   combined q/k/v projection -> short causal depthwise conv1d (kernel=4)
 *   + SiLU -> per-head L2-norm on q/k -> cyclic head-repeat (NOT the usual
 *   block-repeat GQA convention — see q35_head_repeat_index) -> scalar
 *   per-head decay-gated delta-rule recurrence (persistent state matrix,
 *   O(1) per token, no growing KV cache) -> gated RMSNorm (SiLU output
 *   gate) -> output projection.
 *
 * Every projection runs through the dense dispatch in its own type
 * (WEIGHT_TYPE_*: PrismML Q2_0 for the Bonsai models, Q4_K/Q5_K/Q6_K/Q8_0
 * for the common quants).
 *
 * Reference: llama.cpp src/models/qwen35.cpp + src/models/delta-net-base.cpp
 * (build_layer_attn / build_layer_attn_linear / build_delta_net_autoregressive),
 * cross-checked against a real Ternary-Bonsai-27B-Q2_0.gguf header dump —
 * see docs/ai/decision-log.md for the full derivation.
 */

#include "transformer/qwen35_attention.h"
#include "transformer/qwen4.h"
#include "transformer/qwen4_qsa.h"
#include "transformer/attn_tiled.h"
#include "transformer/dense_matmul_dispatch.h"
#include "memory/aligned_alloc.h"
#include "memory/thread_buf.h"
#include "math/simd_dispatch.h"
#include "core/platform.h"
#include "core/step_timing.h"
#include <math.h>
#include <string.h>

/* Q35_MAX_* (shape bounds) are in the header; moe_config_from_gguf()
 * refuses shapes past them. v_pred/delta below are stack arrays of
 * Q35_MAX_HEAD_DIM. */

/* ── Partial-rotary RoPE, NEOX/rotate-half pairing ───────────────────────
 * Pairs dimension i with i+rope_dim/2 (NOT this file's sibling rope.c /
 * mla_attention.c, which both use interleaved (2i,2i+1) pairs — Qwen3.5/3.6
 * (M-RoPE mode GGML_ROPE_TYPE_IMROPE upstream) applies cos/sin in NEOX
 * ordering per ggml's own comment: "cos/sin are applied in NEOX ordering").
 * Only the first rope_dim of the head's dims are touched; the rest pass
 * through unchanged (partial_rotary_factor < 1). No YaRN: this model ships
 * no rope.scaling.* metadata (native 262144 context, no extension needed).
 */
void rope_apply_neox_partial(float *v, const float *freq, int rope_dim, int pos) {
    int half = rope_dim / 2;
    for (int i = 0; i < half; i++) {
        float theta = (float)pos * freq[i];
        float c = cosf(theta), s = sinf(theta);
        float x0 = v[i], x1 = v[i + half];
        v[i]        = x0 * c - x1 * s;
        v[i + half] = x0 * s + x1 * c;
    }
}

/* ── Full attention: GQA + QK-norm + partial rotary + sigmoid gate ──────── */

/* Per-head Q/K RMSNorm, then partial NEOX rotary at pos, on one token's
 * [Q | gate] projection (q_full, 2 * head_dim per head) and K projection.
 * The one-row and the rows path both call this and the two helpers below,
 * so a row gets the same bits on either. */
static void q35_full_qk(float *q_full, float *k_buf, const TransformerWeights *w,
                        const Config *cfg, const MoEConfig *mc, const float *rope_freq,
                        int layer, int pos) {
    const int head_dim = mc->attn_head_dim;
    const int rope_dim = mc->attn_rope_dim > 0 ? mc->attn_rope_dim : head_dim;
    for (int h = 0; h < cfg->n_heads; h++) {
        float *q_h = q_full + (size_t)h * 2 * head_dim;
        tn_rmsnorm(q_h, q_h, w->q35_attn_q_norm[layer], head_dim, cfg->rms_norm_eps);
        rope_apply_neox_partial(q_h, rope_freq, rope_dim, pos);
    }
    for (int kh = 0; kh < cfg->n_kv_heads; kh++) {
        float *k_h = k_buf + (size_t)kh * head_dim;
        tn_rmsnorm(k_h, k_h, w->q35_attn_k_norm[layer], head_dim, cfg->rms_norm_eps);
        rope_apply_neox_partial(k_h, rope_freq, rope_dim, pos);
    }
}

/* K and V of (layer, KV head kh, physical position p): the full-attention
 * layer's own [kv_head][pos][head_dim] buffers, or, for a slot on the
 * batch core's KV pool (s->kv_table, ROADMAP 3.3), the pool's F32 rows,
 * which hold the full-attention layers only (layer / interval:
 * kv_pool_shape_for). */
static float *q35_k_row(const RunState *s, const MoEConfig *mc, int layer, int kh, int p,
                        int n_kv_h, int head_dim) {
    if (!s->kv_table)
        return s->q35_key_cache[layer] + ((size_t)kh * s->max_seq_len + (size_t)p) * head_dim;
    return s->key_cache + kv_row(s, q35_full_index(mc, layer), kh, p, n_kv_h) * (size_t)head_dim;
}

static float *q35_v_row(const RunState *s, const MoEConfig *mc, int layer, int kh, int p,
                        int n_kv_h, int head_dim) {
    if (!s->kv_table)
        return s->q35_value_cache[layer] + ((size_t)kh * s->max_seq_len + (size_t)p) * head_dim;
    return s->value_cache + kv_row(s, q35_full_index(mc, layer), kh, p, n_kv_h) * (size_t)head_dim;
}

/* One token's K/V into s's cache of this layer at pos. */
static void q35_full_store(RunState *s, const MoEConfig *mc, int layer, const float *k_buf,
                           const float *v_buf, int n_kv_h, int head_dim, int pos) {
    int mapped_pos = sw_map_position(&s->sw, pos);
    for (int kh = 0; kh < n_kv_h; kh++) {
        memcpy(q35_k_row(s, mc, layer, kh, mapped_pos, n_kv_h, head_dim),
               &k_buf[(size_t)kh * head_dim],
               (size_t)head_dim * sizeof(float));
        memcpy(q35_v_row(s, mc, layer, kh, mapped_pos, n_kv_h, head_dim),
               &v_buf[(size_t)kh * head_dim],
               (size_t)head_dim * sizeof(float));
    }
    sw_advance(&s->sw);
}

/* Step 6: sigmoid output gate (per-element, matches build_layer_attn). */
static void q35_gate_head(float *out_h, const float *gate_h, int head_dim) {
    for (int d = 0; d < head_dim; d++) {
        float g = 1.0f / (1.0f + expf(-gate_h[d]));
        out_h[d] *= g;
    }
}

/* Head h of one token at pos against s's cache (scores, softmax, weighted
 * sum, sigmoid output gate) into out_h; s->att's row h is its scratch.
 * n_sel > 0: only the cells sel[0..n_sel) (ascending, Qwen4's sparse
 * attention), else every visible one. */
static void q35_full_head(RunState *s, const MoEConfig *mc, int layer, int h, int kv_mul,
                          int n_kv_h, int head_dim, const float *q_full, float *out_h, int pos,
                          const int *sel, int n_sel) {
    const int max_seq = s->max_seq_len;
    const int valid_ctx = sw_valid_count(&s->sw, pos);
    const float inv_sqrt_hd = 1.0f / sqrtf((float)head_dim);
    const float *q_h = q_full + (size_t)h * 2 * head_dim;
    const float *gate_h = q_h + head_dim;
    const int kh = h / kv_mul;
    float *att = s->att + (size_t)h * max_seq;

    if (n_sel > 0) {
        for (int t = 0; t < n_sel; t++) {
            const int p = sw_map_position(&s->sw, sel[t]);
            att[t] = tn_vec_dot(q_h, q35_k_row(s, mc, layer, kh, p, n_kv_h, head_dim), head_dim) *
                     inv_sqrt_hd;
        }
        tn_softmax(att, n_sel);
        memset(out_h, 0, (size_t)head_dim * sizeof(float));
        for (int t = 0; t < n_sel; t++) {
            const int p = sw_map_position(&s->sw, sel[t]);
            tn_vec_saxpy(out_h, att[t], q35_v_row(s, mc, layer, kh, p, n_kv_h, head_dim),
                         head_dim);
        }
        q35_gate_head(out_h, gate_h, head_dim);
        return;
    }
    for (int t = 0; t < valid_ctx; t++) {
        int hist     = (pos >= valid_ctx) ? (pos - valid_ctx + 1 + t) : t;
        int mapped_t = sw_map_position(&s->sw, hist);
        att[t] = tn_vec_dot(q_h, q35_k_row(s, mc, layer, kh, mapped_t, n_kv_h, head_dim),
                            head_dim) * inv_sqrt_hd;
    }
    tn_softmax(att, valid_ctx);

    memset(out_h, 0, (size_t)head_dim * sizeof(float));
    for (int t = 0; t < valid_ctx; t++) {
        int hist     = (pos >= valid_ctx) ? (pos - valid_ctx + 1 + t) : t;
        int mapped_t = sw_map_position(&s->sw, hist);
        tn_vec_saxpy(out_h, att[t], q35_v_row(s, mc, layer, kh, mapped_t, n_kv_h, head_dim),
                     head_dim);
    }
    q35_gate_head(out_h, gate_h, head_dim);
}

static void q35_full_attn_forward(RunState *s, const TransformerWeights *w,
                                   const Config *cfg, const MoEConfig *mc,
                                   int layer, int pos, ThreadPool *tp) {
    int dim       = cfg->dim;
    int n_head    = cfg->n_heads;
    int n_kv_h    = cfg->n_kv_heads;
    int head_dim  = mc->attn_head_dim;
    int kv_mul    = n_head / n_kv_h;
    int q_width   = 2 * n_head * head_dim;   /* [Q | gate] doubled per head */
    int kv_width  = n_kv_h * head_dim;

    /* this RunState's scratch, sized by q35_run_state_alloc() */
    float *q_full = s->q35_q;
    float *k_buf = s->q35_k;
    float *v_buf = s->q35_v;
    float *attn_concat = s->q35_attn_out;

    /* Step 1: RMSNorm */
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    tn_rmsnorm(s->xb, s->x, w->rms_att_weight[layer], dim, cfg->rms_norm_eps);
    if (t_step)
        tn_step_timing_add(TN_STEP_4_PRE_ATTN_RMSNORM, tn_step_timing_now_ns() - t_step);

    /* Step 2: projections */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    tn_dense_matmul_dispatch(q_full, s->xb, w->wq[layer], w->wq_type[layer], dim, q_width, tp);
    if (t_step) {
        tn_step_timing_add(TN_STEP_5_Q_PROJECTION, tn_step_timing_now_ns() - t_step);
        t_step = tn_step_timing_now_ns();
    }
    tn_dense_matmul_dispatch(k_buf, s->xb, w->wk[layer], w->wk_type[layer], dim, kv_width, tp);
    tn_dense_matmul_dispatch(v_buf, s->xb, w->wv[layer], w->wv_type[layer], dim, kv_width, tp);
    if (t_step)
        tn_step_timing_add(TN_STEP_6_KV_A_COMPRESSION, tn_step_timing_now_ns() - t_step);

    /* Step 3: per-head Q/K RMSNorm, then partial NEOX rotary */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    q35_full_qk(q_full, k_buf, w, cfg, mc, s->q35_rope_freq, layer, pos);
    if (t_step)
        tn_step_timing_add(TN_STEP_9_YARN_ROPE, tn_step_timing_now_ns() - t_step);

    /* Step 4: write K/V into this layer's own correctly-sized cache */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    q35_full_store(s, mc, layer, k_buf, v_buf, n_kv_h, head_dim, pos);
    if (t_step)
        tn_step_timing_add(TN_STEP_10_KV_CACHE_WRITE, tn_step_timing_now_ns() - t_step);

    /* Step 5: attention per head (scores+softmax+weighted sum+gate together —
     * one bucket; splitting inside the per-head loop would add timer calls on
     * a per-head granularity for little attribution value) */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    for (int h = 0; h < n_head; h++)
        q35_full_head(s, mc, layer, h, kv_mul, n_kv_h, head_dim, q_full,
                      attn_concat + (size_t)h * head_dim, pos, NULL, 0);
    if (t_step)
        tn_step_timing_add(TN_STEP_11_ATTN_SCORE, tn_step_timing_now_ns() - t_step);

    /* Step 7: output projection + residual */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    tn_dense_matmul_dispatch(s->xb, attn_concat, w->wo[layer], w->wo_type[layer], n_head * head_dim,
                             dim, tp);
    tn_vec_add(s->x, s->x, s->xb, dim);
    if (t_step)
        tn_step_timing_add(TN_STEP_12_POST_ATTN, tn_step_timing_now_ns() - t_step);
}

/* ── Linear attention: Gated DeltaNet ────────────────────────────────────
 * Qwen3.5's head repeat is cyclic (NOT block): ggml_repeat tiles its source
 * periodically (dst[j] = src[j % src_len]), unlike the block-style
 * repeat_kv used by ordinary GQA elsewhere in this codebase, so v-head hv
 * reads q/k-head hv % n_k. Qwen3-Next (q35_block_heads) repeats each
 * q/k-head over a block of n_v / n_k v-heads (qwen3next.cpp's
 * ggml_repeat_4d over [head, 1, n_k]): v-head hv reads hv / (n_v / n_k). */
static inline int q35_head_repeat_index(const MoEConfig *mc, int v_head, int n_k_heads) {
    if (mc->q35_block_heads) return v_head / (mc->ssm_time_step_rank / n_k_heads);
    return v_head % n_k_heads;
}

/* A sequence starts from an empty conv history and state, as Mamba's
 * layers do: the previous prompt's state is not this one's. */
static void q35_linear_reset(RunState *s, const MoEConfig *mc, int layer) {
    const int conv_dim = mc->ssm_group_count * mc->ssm_state_size * 2 + mc->ssm_inner_size;
    const int state_sz = mc->ssm_state_size;
    memset(s->q35_conv_state[layer], 0,
           (size_t)(mc->ssm_conv_kernel - 1) * conv_dim * sizeof(float));
    memset(s->q35_recur_state[layer], 0,
           (size_t)mc->ssm_time_step_rank * state_sz * state_sz * sizeof(float));
}

/* Step 3: per-head scalar decay gate of one token, in place: beta becomes
 * sigmoid(beta), and g_exp = exp(ssm_a * softplus(alpha + dt_bias)).
 * ssm_a/dt_bias already carry whatever sign/scale the conversion baked in
 * (build_layer_attn_linear multiplies them directly, no extra negation) —
 * matched verbatim, not re-derived. */
static void q35_linear_gate(float *beta, const float *alpha, float *g_exp,
                            const TransformerWeights *w, int layer, int n_v_heads) {
    for (int hv = 0; hv < n_v_heads; hv++) {
        float sig = 1.0f / (1.0f + expf(-beta[hv]));
        beta[hv] = sig;
        float ab = alpha[hv] + w->q35_ssm_dt_bias[layer][hv];
        float softplus = (ab > 20.0f) ? ab : log1pf(expf(ab));
        float gate = w->q35_ssm_a[layer][hv] * softplus;
        g_exp[hv] = expf(gate);
    }
}

/* Step 4, one channel c of one token: the depthwise causal conv1d over
 * the channel's (conv_k-1)-timestep history and the new sample x, then
 * SiLU; the history slides (drop the oldest, append x, the *pre-conv*
 * sample). Channels are independent, so the rows path runs them over the
 * pool, each channel's rows in position order.
 *
 * ssm_conv1d.weight's GGUF shape is [conv_k, conv_dim] in ne[] order
 * (ne0=conv_k is the fast/contiguous dimension — confirmed both from
 * the real Ternary-Bonsai-27B.gguf's tensor dims and from llama.cpp's
 * own create_tensor(..., {ssm_d_conv, conv_dim}, ...) — ne0 listed
 * first is always the fastest-varying axis). So per channel c, the
 * conv_k tap weights are contiguous: kernel[c*conv_k + i], NOT
 * kernel[i*conv_dim + c] (channel-major, not tap-major) — the
 * transposed indexing this file originally used silently read the
 * wrong weight for every tap/channel pair except the diagonal-ish
 * overlap, corrupting every linear-attention layer's q/k/v inputs
 * while still producing finite, plausible-looking numbers (see
 * docs/ai/mistakes.md). The history is this file's own buffer,
 * [conv_k-1][conv_dim] tap-major, no GGUF layout constraint. */
static inline float q35_conv_channel(float *hist, int conv_dim, int c, const float *kernel,
                                     float x, int conv_k) {
    const float *kc = kernel + (size_t)c * conv_k;
    float acc = 0.0f;
    for (int i = 0; i < conv_k - 1; i++)
        acc += kc[i] * hist[(size_t)i * conv_dim + c];
    acc += kc[conv_k - 1] * x;
    for (int i = 0; i < conv_k - 2; i++)
        hist[(size_t)i * conv_dim + c] = hist[(size_t)(i + 1) * conv_dim + c];
    if (conv_k - 1 > 0) hist[(size_t)(conv_k - 2) * conv_dim + c] = x;
    return acc / (1.0f + expf(-acc));  /* SiLU */
}

/* Step 5: split one token's conv output into q/k/v and L2-normalize q/k
 * per head (unit vectors). */
static void q35_linear_qk_norm(float *conv_out, int n_k_heads, int state_sz, float eps) {
    const int key_dim = n_k_heads * state_sz;
    float *q_lin = conv_out;               /* [n_k_heads][state_sz] */
    float *k_lin = conv_out + key_dim;     /* [n_k_heads][state_sz] */
    for (int kh = 0; kh < n_k_heads; kh++) {
        float *qh = q_lin + (size_t)kh * state_sz;
        float *kh_ = k_lin + (size_t)kh * state_sz;
        float qn = 0.0f, kn = 0.0f;
        for (int d = 0; d < state_sz; d++) { qn += qh[d]*qh[d]; kn += kh_[d]*kh_[d]; }
        float qs = 1.0f / fmaxf(sqrtf(qn), eps);
        float ks = 1.0f / fmaxf(sqrtf(kn), eps);
        for (int d = 0; d < state_sz; d++) { qh[d] *= qs; kh_[d] *= ks; }
    }
}

/* Step 6, v-head hv of one token: the gated delta-rule recurrence on its
 * persistent state ([state_sz][state_sz], [i][d]) and the read-out into
 * out_h (NULL: none). conv_out is the token's normalized [q | k | v]. The
 * state is read from S_in and written to S: the same buffer, or out of
 * place for a draft row (Q35Rollback). */
static void q35_delta_head(float *S, const float *S_in, const float *conv_out, int hv, int kh,
                           int n_k_heads, int state_sz, float gamma, float bh, float *out_h) {
    const int key_dim = n_k_heads * state_sz;
    const float *q_h = conv_out + (size_t)kh * state_sz;
    const float *k_h = conv_out + key_dim + (size_t)kh * state_sz;
    const float *v_h = conv_out + 2 * key_dim + (size_t)hv * state_sz;
    const float q_scale = 1.0f / sqrtf((float)state_sz);

    /* decay (two loops: one with S_in == S would fail a vectorizer's
     * overlap check and run scalar) */
    if (S_in != S)
        for (int idx = 0; idx < state_sz * state_sz; idx++) S[idx] = S_in[idx] * gamma;
    else
        for (int idx = 0; idx < state_sz * state_sz; idx++) S[idx] *= gamma;

    /* v_pred[d] = sum_i S[i][d]*k[i]; delta[d] = beta*(v[d]-v_pred[d]) */
    float v_pred[Q35_MAX_HEAD_DIM];
    for (int d = 0; d < state_sz; d++) v_pred[d] = 0.0f;
    for (int i = 0; i < state_sz; i++) {
        float ki = k_h[i];
        if (ki == 0.0f) continue;
        const float *Srow = S + (size_t)i * state_sz;
        for (int d = 0; d < state_sz; d++) v_pred[d] += Srow[d] * ki;
    }
    float delta[Q35_MAX_HEAD_DIM];
    for (int d = 0; d < state_sz; d++) delta[d] = bh * (v_h[d] - v_pred[d]);

    /* rank-1 update: S[i][d] += k[i]*delta[d] */
    for (int i = 0; i < state_sz; i++) {
        float ki = k_h[i];
        float *Srow = S + (size_t)i * state_sz;
        for (int d = 0; d < state_sz; d++) Srow[d] += ki * delta[d];
    }

    /* read out: out[d] = sum_i S[i][d] * (q[i]*q_scale); none for a replay */
    if (!out_h) return;
    for (int d = 0; d < state_sz; d++) out_h[d] = 0.0f;
    for (int i = 0; i < state_sz; i++) {
        float qi = q_h[i] * q_scale;
        if (qi == 0.0f) continue;
        const float *Srow = S + (size_t)i * state_sz;
        for (int d = 0; d < state_sz; d++) out_h[d] += Srow[d] * qi;
    }
}

/* Step 7, one v-head: gated RMSNorm, norm(out_h) * silu(z_h). */
/* Qwen4 gates with sigmoid(z) (llama.cpp qwen4exp.cpp build_norm_gated). */
static void q35_gated_norm_head(float *out_h, const float *z_h, const float *norm, int state_sz,
                                float eps, int sigmoid_gate) {
    tn_rmsnorm(out_h, out_h, norm, state_sz, eps);
    for (int d = 0; d < state_sz; d++) {
        const float g = 1.0f / (1.0f + expf(-z_h[d]));
        out_h[d] *= sigmoid_gate ? g : z_h[d] * g; /* SiLU(z) */
    }
}

/* ── Draft rows' rollback record (Q35Rollback, run_state.h) ────────────────
 * While s's record is armed, every row at a position in [p0, p0 + n) is a
 * draft row: its conv sample, and for a replay its recurrence's inputs,
 * are recorded, and its recurrence runs out of place, so the state before
 * p0 survives the step until qwen35_rollback_settle says how many rows
 * the verifier kept. Rows before p0 (the decode row) run as before. */

/* The armed row index of s's row at pos, or -1 (none armed, or outside). */
static inline int q35_rb_row(const RunState *s, int pos) {
    const Q35Rollback *rb = s->q35_rb;
    if (!rb || rb->n <= 0) return -1;
    const int j = pos - rb->p0;
    return j >= 0 && j < rb->n ? j : -1;
}

/* Channel c of armed row j in layer (linear index li): the history before
 * p0 (row 0, before its conv slides it) and the row's pre-conv sample x. */
static inline void q35_rb_conv(RunState *s, int layer, int li, int j, int c, int conv_dim,
                               int conv_k, float x) {
    Q35Rollback *rb = s->q35_rb;
    if (j == 0) {
        const float *h = s->q35_conv_state[layer];
        float *h0 = rb->conv0 + (size_t)li * (size_t)(conv_k - 1) * conv_dim;
        for (int i = 0; i < conv_k - 1; i++)
            h0[(size_t)i * conv_dim + c] = h[(size_t)i * conv_dim + c];
    }
    rb->x[((size_t)j * rb->n_lin + li) * conv_dim + c] = x;
}

/* A replay record's inputs to armed row j's recurrence (layer li): its
 * normed conv output and each v-head's decay and beta. */
static inline void q35_rb_inputs(RunState *s, int li, int j, const float *conv_out,
                                 const float *g, const float *beta, int conv_dim, int n_v) {
    Q35Rollback *rb = s->q35_rb;
    const size_t r = (size_t)j * rb->n_lin + li;
    memcpy(rb->xn + r * conv_dim, conv_out, (size_t)conv_dim * sizeof(float));
    memcpy(rb->gb + r * 2 * n_v, g, (size_t)n_v * sizeof(float));
    memcpy(rb->gb + r * 2 * n_v + n_v, beta, (size_t)n_v * sizeof(float));
}

/* Where row j (q35_rb_row; -1: not armed) of layer reads and writes its
 * recurrence: in place, or for an armed row out of place into the record's
 * buffer, the first of them from the state before p0. */
static inline void q35_rb_states(RunState *s, int layer, int j, const float **in, float **out) {
    if (j < 0) {
        *in = *out = s->q35_recur_state[layer];
        return;
    }
    *out = s->q35_rb->buf[layer];
    *in = j == 0 ? s->q35_recur_state[layer] : *out;
}

static void q35_linear_attn_forward(RunState *s, const TransformerWeights *w,
                                     const Config *cfg, const MoEConfig *mc,
                                     int layer, int pos, ThreadPool *tp) {
    int dim        = cfg->dim;
    int conv_k     = mc->ssm_conv_kernel;
    int n_k_heads  = mc->ssm_group_count;
    int n_v_heads  = mc->ssm_time_step_rank;
    int state_sz   = mc->ssm_state_size;      /* head_k_dim == head_v_dim */
    int key_dim    = n_k_heads * state_sz;
    int value_dim  = mc->ssm_inner_size;      /* n_v_heads * state_sz */
    int conv_dim   = key_dim * 2 + value_dim;
    float eps      = cfg->rms_norm_eps;

    if (pos == 0) q35_linear_reset(s, mc, layer);

    /* this RunState's scratch, sized by q35_run_state_alloc() */
    float *qkv_mixed = s->q35_qkv;
    float *z = s->q35_z;
    float *beta = s->q35_beta;
    float *alpha = s->q35_alpha;
    float *g_exp = s->q35_g_exp;
    float *conv_out = s->q35_conv_out;
    float *core_out = s->q35_core_out;

    /* Step 1: RMSNorm */
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    tn_rmsnorm(s->xb, s->x, w->rms_att_weight[layer], dim, eps);
    if (t_step)
        tn_step_timing_add(TN_STEP_4_PRE_ATTN_RMSNORM, tn_step_timing_now_ns() - t_step);

    /* Step 2: projections — combined q|k|v (pre-conv), separate output gate.
     * Attribution note: the combined qkv projection bills to step 5 and the
     * gate/beta/alpha projections to step 6 — the closest available buckets;
     * DeltaNet has no literal "Q projection"/"KV compression". */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    tn_dense_matmul_dispatch(qkv_mixed, s->xb, w->q35_ssm_qkv[layer], w->q35_ssm_type[0][layer],
                             dim, conv_dim, tp);
    if (t_step) {
        tn_step_timing_add(TN_STEP_5_Q_PROJECTION, tn_step_timing_now_ns() - t_step);
        t_step = tn_step_timing_now_ns();
    }
    tn_dense_matmul_dispatch(z, s->xb, w->q35_ssm_gate[layer], w->q35_ssm_type[1][layer], dim,
                             value_dim, tp);
    tn_dense_matmul_dispatch(beta, s->xb, w->q35_ssm_beta[layer], w->q35_ssm_type[3][layer], dim,
                             n_v_heads, tp);
    tn_dense_matmul_dispatch(alpha, s->xb, w->q35_ssm_alpha[layer], w->q35_ssm_type[2][layer], dim,
                             n_v_heads, tp);
    if (t_step)
        tn_step_timing_add(TN_STEP_6_KV_A_COMPRESSION, tn_step_timing_now_ns() - t_step);

    /* Step 3: per-head scalar decay gate. */
    q35_linear_gate(beta, alpha, g_exp, w, layer, n_v_heads);

    /* Step 4: depthwise causal conv1d (kernel=conv_k) + SiLU, per channel. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    const int rbj = q35_rb_row(s, pos);
    const int li = q35_linear_index(mc, layer);
    for (int c = 0; c < conv_dim; c++) {
        if (rbj >= 0) q35_rb_conv(s, layer, li, rbj, c, conv_dim, conv_k, qkv_mixed[c]);
        conv_out[c] = q35_conv_channel(s->q35_conv_state[layer], conv_dim, c,
                                       w->q35_ssm_conv1d[layer], qkv_mixed[c], conv_k);
    }
    if (t_step)
        tn_step_timing_add(TN_STEP_22_DELTANET_CONV, tn_step_timing_now_ns() - t_step);

    /* Step 5: L2-normalize q/k per head; step 6: the recurrence per v-head
     * (persistent state) — billed to the recurrence bucket together */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    q35_linear_qk_norm(conv_out, n_k_heads, state_sz, eps);
    if (rbj >= 0) q35_rb_inputs(s, li, rbj, conv_out, g_exp, beta, conv_dim, n_v_heads);
    const float *S_in;
    float *S_out;
    q35_rb_states(s, layer, rbj, &S_in, &S_out);
    const size_t head_sz = (size_t)state_sz * state_sz;
    for (int hv = 0; hv < n_v_heads; hv++)
        q35_delta_head(S_out + (size_t)hv * head_sz, S_in + (size_t)hv * head_sz, conv_out, hv,
                       q35_head_repeat_index(mc, hv, n_k_heads), n_k_heads, state_sz,
                       g_exp[hv], beta[hv],
                       core_out + (size_t)hv * state_sz);
    if (t_step)
        tn_step_timing_add(TN_STEP_23_DELTANET_RECURRENCE, tn_step_timing_now_ns() - t_step);

    /* Step 7: gated RMSNorm per head — norm(core_out) * silu(z), both per-head */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    for (int hv = 0; hv < n_v_heads; hv++)
        q35_gated_norm_head(core_out + (size_t)hv * state_sz, z + (size_t)hv * state_sz,
                            w->q35_ssm_norm[layer], state_sz, eps, 0);

    /* Step 8: output projection + residual (gated norm above included) */
    tn_dense_matmul_dispatch(s->xb, core_out, w->q35_ssm_out[layer], w->q35_ssm_type[4][layer],
                             value_dim, dim, tp);
    tn_vec_add(s->x, s->x, s->xb, dim);
    if (t_step)
        tn_step_timing_add(TN_STEP_12_POST_ATTN, tn_step_timing_now_ns() - t_step);
}

/* ── Rows of several sequences (2026-12-01, ROADMAP 3.1) ──────────────────
 * Row k belongs to states[k] at position pos_arr[k], as in
 * attention_forward_multi(): one sequence's consecutive tokens (a prompt
 * chunk) and one token from each of several sequences (a decode step) are
 * the same computation. Every projection runs once over all rows
 * (tn_dense_matmul_dispatch_batch); the per-token work (QK-norm, RoPE, the
 * KV writes and reads, the conv, the recurrence, the gated norm) runs per
 * row through the helpers the one-row path calls, so a row gets the one-row
 * bits wherever the batched projection kernel gives them (Q8_0, Q4_K, Q6_K,
 * F32). Rows of one state come in position order. */

/* A block's input rows in sb->xb: RMS-normed from sb->x, or as given under
 * Qwen4's hyper-connections (their mixer is the norm). */
static void q35_block_in(SpecBatchScratch *sb, const TransformerWeights *w, const Config *cfg,
                         int layer, int n) {
    const int dim = cfg->dim;
    if (w->q4) {
        memcpy(sb->xb, sb->x, (size_t)n * dim * sizeof(float));
        return;
    }
    for (int k = 0; k < n; k++)
        tn_rmsnorm(sb->xb + (size_t)k * dim, sb->x + (size_t)k * dim, w->rms_att_weight[layer], dim,
                   cfg->rms_norm_eps);
}

/* The block's output in sb->xb2 added to the residual sb->x, or under Qwen4
 * returned in sb->x (the streams combine it). */
static void q35_block_out(SpecBatchScratch *sb, const TransformerWeights *w, int dim, int n) {
    if (w->q4) memcpy(sb->x, sb->xb2, (size_t)n * dim * sizeof(float));
    else tn_vec_add(sb->x, sb->x, sb->xb2, n * dim);
}

/* [rows][...] scratch of one rows call, grown on the dispatching thread. */
static TN_THREAD_LOCAL TnThreadBuf s_q35_rows_buf;
static TN_THREAD_LOCAL TnThreadBuf s_q35_rbj_buf;   /* [rows] q35_rb_row of each */
static TN_THREAD_LOCAL TnThreadBuf s_q35_nsel_buf;  /* [rows] qwen4_qsa_rows' counts */

typedef struct {
    RunState *const *states;
    const int *pos_arr;
    const TransformerWeights *w;
    const MoEConfig *mc;
    int layer, n, n_k_heads, n_v_heads, state_sz, conv_dim, conv_k, value_dim;
    int head_dim, kv_mul, n_kv_h, q_width, out_width;
    int li;              /* the layer's linear index (q35_linear_index) */
    const int *rbj;      /* [n] each row's armed index (q35_rb_row), -1: none */
    const float *q_all, *qkv_all, *g_all, *beta_all;
    const float *z_all;  /* [n][value_dim] the linear layer's gate projection */
    float *conv_all, *core_all, *out_all;
    const int *sel, *n_sel;   /* Qwen4's picked cells per row (qwen4_qsa_rows), or NULL */
    int sel_stride;
    float eps;           /* the gated norm's */
} Q35RowsArgs;

/* Full attention, heads [start, end) of every row, rows in order: a head
 * owns its s->att row and its slice of each row's output, so rows sharing
 * a state never touch the same score row at once. */
static void q35_rows_heads_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const Q35RowsArgs *a = (const Q35RowsArgs *)arg;
    for (int h = start; h < end; h++)
        for (int k = 0; k < a->n; k++)
            q35_full_head(a->states[k], a->mc, a->layer, h, a->kv_mul, a->n_kv_h, a->head_dim,
                          a->q_all + (size_t)k * a->q_width,
                          a->out_all + (size_t)k * a->out_width + (size_t)h * a->head_dim,
                          a->pos_arr[k], a->sel ? a->sel + (size_t)k * a->sel_stride : NULL,
                          a->n_sel ? a->n_sel[k] : 0);
}

/* Linear attention, channels [start, end) of every row's conv, rows in
 * order, so rows of one state slide its history in position order. */
static void q35_rows_conv_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const Q35RowsArgs *a = (const Q35RowsArgs *)arg;
    const float *kernel = a->w->q35_ssm_conv1d[a->layer];
    for (int c = start; c < end; c++)
        for (int k = 0; k < a->n; k++) {
            const size_t r = (size_t)k * a->conv_dim;
            if (a->rbj[k] >= 0)
                q35_rb_conv(a->states[k], a->layer, a->li, a->rbj[k], c, a->conv_dim, a->conv_k,
                            a->qkv_all[r + c]);
            a->conv_all[r + c] = q35_conv_channel(a->states[k]->q35_conv_state[a->layer],
                                                  a->conv_dim, c, kernel, a->qkv_all[r + c],
                                                  a->conv_k);
        }
}

/* Linear attention, v-heads [start, end) of every row's recurrence, rows
 * in order (a v-head's state is its own), then each row's gated norm of
 * the head's output. */
static void q35_rows_delta_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const Q35RowsArgs *a = (const Q35RowsArgs *)arg;
    const int ss = a->state_sz, nv = a->n_v_heads;
    const float *norm = a->w->q35_ssm_norm[a->layer];
    for (int hv = start; hv < end; hv++)
        for (int k = 0; k < a->n; k++) {
            const float *S_in;
            float *S;
            q35_rb_states(a->states[k], a->layer, a->rbj[k], &S_in, &S);
            const size_t off = (size_t)hv * ss * ss;
            const size_t o = (size_t)k * a->value_dim + (size_t)hv * ss;
            q35_delta_head(S + off, S_in + off, a->conv_all + (size_t)k * a->conv_dim, hv,
                           q35_head_repeat_index(a->mc, hv, a->n_k_heads), a->n_k_heads, ss,
                           a->g_all[(size_t)k * nv + hv], a->beta_all[(size_t)k * nv + hv],
                           a->core_all + o);
            q35_gated_norm_head(a->core_all + o, a->z_all + o, norm, ss, a->eps,
                                a->w->q4 != NULL);
        }
}

/* Floats of one row's scratch: the larger of a full-attention row
 * ([Q | gate], K, V, heads' output) and a linear-attention row (qkv, conv
 * output, z, recurrence output, beta, alpha, decay). */
static size_t q35_row_floats(const Config *cfg, const MoEConfig *mc) {
    const size_t hd = (size_t)mc->attn_head_dim, nh = (size_t)cfg->n_heads;
    const size_t full = 2 * nh * hd + 2 * (size_t)cfg->n_kv_heads * hd + nh * hd;
    const size_t conv_dim = 2 * (size_t)mc->ssm_group_count * (size_t)mc->ssm_state_size +
                            (size_t)mc->ssm_inner_size;
    const size_t lin = 2 * conv_dim + 2 * (size_t)mc->ssm_inner_size +
                       3 * (size_t)mc->ssm_time_step_rank;
    return full > lin ? full : lin;
}

static TernaryError q35_full_rows(RunState *const *states, const int *pos_arr,
                                  SpecBatchScratch *sb, const TransformerWeights *w,
                                  const Config *cfg, const MoEConfig *mc, int layer, int n,
                                  float *buf, ThreadPool *tp) {
    const int dim = cfg->dim, n_head = cfg->n_heads, n_kv_h = cfg->n_kv_heads;
    const int head_dim = mc->attn_head_dim;
    const int q_width = 2 * n_head * head_dim, kv_width = n_kv_h * head_dim;
    const int out_width = n_head * head_dim;
    float *q_all = buf, *k_all = q_all + (size_t)n * q_width, *v_all = k_all + (size_t)n * kv_width;
    float *out_all = v_all + (size_t)n * kv_width;

    /* Step 1: RMSNorm per row; step 2: the projections over all rows. */
    q35_block_in(sb, w, cfg, layer, n);
    tn_dense_matmul_dispatch_batch(q_all, sb->xb, w->wq[layer], w->wq_type[layer], dim, q_width, n,
                                   tp);
    tn_dense_matmul_dispatch_batch(k_all, sb->xb, w->wk[layer], w->wk_type[layer], dim, kv_width, n,
                                   tp);
    tn_dense_matmul_dispatch_batch(v_all, sb->xb, w->wv[layer], w->wv_type[layer], dim, kv_width, n,
                                   tp);

    /* Steps 3-4: QK-norm and rotary at each row's position, then its K/V
     * into its own cache: every row's KV is written before any row reads,
     * and a row reads only positions up to its own. */
    for (int k = 0; k < n; k++) {
        float *kk = k_all + (size_t)k * kv_width;
        q35_full_qk(q_all + (size_t)k * q_width, kk, w, cfg, mc, states[k]->q35_rope_freq, layer,
                    pos_arr[k]);
        q35_full_store(states[k], mc, layer, kk, v_all + (size_t)k * kv_width, n_kv_h, head_dim,
                       pos_arr[k]);
    }

    /* Step 5: Qwen4's indexer picks each row's cells (none: dense). */
    Q35RowsArgs a;
    memset(&a, 0, sizeof(a));
    const Qwen4Indexer *ix = w->q4 && w->q4->qsa ? &w->q4->qsa[layer] : NULL;
    if (ix && ix->k_proj) {
        int *n_sel = (int *)tn_thread_buf(&s_q35_nsel_buf, (size_t)n * sizeof(int));
        if (!n_sel) return TN_ERR_OOM;
        TernaryError e = qwen4_qsa_rows(states, pos_arr, n, sb->xb, ix, cfg, mc, layer, &a.sel,
                                        n_sel, tp);
        if (e != TN_OK) return e;
        a.n_sel = n_sel;
        a.sel_stride = mc->qsa_top_k + mc->qsa_ratio - 1;
    }

    /* Step 6: the heads over the pool once the rows read enough positions. */
    a.states = states; a.pos_arr = pos_arr; a.w = w; a.mc = mc; a.layer = layer; a.n = n;
    a.head_dim = head_dim; a.kv_mul = n_head / n_kv_h; a.n_kv_h = n_kv_h; a.q_width = q_width;
    a.out_width = out_width; a.q_all = q_all; a.out_all = out_all;
    int work = 0;
    for (int k = 0; k < n; k++)
        work += a.n_sel && a.n_sel[k] ? a.n_sel[k] : sw_valid_count(&states[k]->sw, pos_arr[k]);
    const int min_ctx = attn_parallel_min_ctx_get();
    if (tp && n_head > 1 && min_ctx > 0 && work >= min_ctx)
        threadpool_dispatch(tp, q35_rows_heads_task, &a, n_head);
    else
        q35_rows_heads_task(&a, 0, 0, n_head);

    /* Step 7: the output projection over all rows, and the residual. */
    tn_dense_matmul_dispatch_batch(sb->xb2, out_all, w->wo[layer], w->wo_type[layer], out_width,
                                   dim, n, tp);
    q35_block_out(sb, w, dim, n);
    return TN_OK;
}

static void q35_linear_rows(RunState *const *states, const int *pos_arr, SpecBatchScratch *sb,
                            const TransformerWeights *w, const Config *cfg, const MoEConfig *mc,
                            int layer, int n, float *buf, const int *rbj, ThreadPool *tp) {
    const int dim = cfg->dim, n_k_heads = mc->ssm_group_count, n_v_heads = mc->ssm_time_step_rank;
    const int state_sz = mc->ssm_state_size, value_dim = mc->ssm_inner_size;
    const int conv_dim = 2 * n_k_heads * state_sz + value_dim;
    const float eps = cfg->rms_norm_eps;
    float *qkv_all = buf, *conv_all = qkv_all + (size_t)n * conv_dim;
    float *z_all = conv_all + (size_t)n * conv_dim, *core_all = z_all + (size_t)n * value_dim;
    float *beta_all = core_all + (size_t)n * value_dim;
    float *alpha_all = beta_all + (size_t)n * n_v_heads;
    float *g_all = alpha_all + (size_t)n * n_v_heads;

    /* A row at position 0 starts its sequence: clear that state's layer
     * before any of its rows run. */
    for (int k = 0; k < n; k++)
        if (pos_arr[k] == 0) q35_linear_reset(states[k], mc, layer);

    /* Steps 1-2: RMSNorm per row, the projections over all rows. */
    q35_block_in(sb, w, cfg, layer, n);
    tn_dense_matmul_dispatch_batch(qkv_all, sb->xb, w->q35_ssm_qkv[layer],
                                   w->q35_ssm_type[0][layer], dim, conv_dim, n, tp);
    tn_dense_matmul_dispatch_batch(z_all, sb->xb, w->q35_ssm_gate[layer], w->q35_ssm_type[1][layer],
                                   dim, value_dim, n, tp);
    tn_dense_matmul_dispatch_batch(beta_all, sb->xb, w->q35_ssm_beta[layer],
                                   w->q35_ssm_type[3][layer], dim, n_v_heads, n, tp);
    tn_dense_matmul_dispatch_batch(alpha_all, sb->xb, w->q35_ssm_alpha[layer],
                                   w->q35_ssm_type[2][layer], dim, n_v_heads, n, tp);
    for (int k = 0; k < n; k++)
        q35_linear_gate(beta_all + (size_t)k * n_v_heads, alpha_all + (size_t)k * n_v_heads,
                        g_all + (size_t)k * n_v_heads, w, layer, n_v_heads);

    /* Steps 4-6: the conv per channel, q/k normalized per row, then the
     * recurrence per v-head, each over the pool. */
    Q35RowsArgs a;
    memset(&a, 0, sizeof(a));
    a.states = states; a.pos_arr = pos_arr; a.w = w; a.mc = mc; a.layer = layer; a.n = n;
    a.n_k_heads = n_k_heads; a.n_v_heads = n_v_heads; a.state_sz = state_sz;
    a.conv_dim = conv_dim; a.conv_k = mc->ssm_conv_kernel; a.value_dim = value_dim;
    a.qkv_all = qkv_all; a.g_all = g_all; a.beta_all = beta_all; a.z_all = z_all; a.eps = eps;
    a.conv_all = conv_all; a.core_all = core_all;
    a.li = q35_linear_index(mc, layer); a.rbj = rbj;
    threadpool_dispatch_chunked(tp, q35_rows_conv_task, &a, conv_dim, 0);
    for (int k = 0; k < n; k++) {
        q35_linear_qk_norm(conv_all + (size_t)k * conv_dim, n_k_heads, state_sz, eps);
        if (rbj[k] >= 0)
            q35_rb_inputs(states[k], a.li, rbj[k], conv_all + (size_t)k * conv_dim,
                          g_all + (size_t)k * n_v_heads, beta_all + (size_t)k * n_v_heads,
                          conv_dim, n_v_heads);
    }
    if (tp) threadpool_dispatch(tp, q35_rows_delta_task, &a, n_v_heads);
    else    q35_rows_delta_task(&a, 0, 0, n_v_heads);

    /* Steps 7-8 (the gated norm ran with the recurrence): the output
     * projection over all rows, and the residual. */
    tn_dense_matmul_dispatch_batch(sb->xb2, core_all, w->q35_ssm_out[layer],
                                   w->q35_ssm_type[4][layer], value_dim, dim, n, tp);
    q35_block_out(sb, w, dim, n);
}

TernaryError qwen35_attention_forward_rows(RunState *const *states, const int *pos_arr,
                                           SpecBatchScratch *sb, const TransformerWeights *w,
                                           const Config *cfg, const MoEConfig *mc, int layer,
                                           int n_tokens, ThreadPool *tp) {
    if (!states || !pos_arr || !sb || n_tokens <= 0 || !mc || !mc->has_linear_attn)
        return TN_ERR_INVALID_ARGS;
    for (int k = 0; k < n_tokens; k++)
        if (!states[k]->q35_conv_state || !states[k]->q35_q) return TN_ERR_INVALID_ARGS;
    size_t bytes;
    if (tn_size_mul3((size_t)n_tokens, q35_row_floats(cfg, mc), sizeof(float), &bytes))
        return TN_ERR_OOM;
    float *buf = (float *)tn_thread_buf(&s_q35_rows_buf, bytes);
    int *rbj = (int *)tn_thread_buf(&s_q35_rbj_buf, (size_t)n_tokens * sizeof(int));
    if (!buf || !rbj) return TN_ERR_OOM;
    for (int k = 0; k < n_tokens; k++) rbj[k] = q35_rb_row(states[k], pos_arr[k]);
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    TernaryError e = TN_OK;
    if (q35_layer_is_full_attn(mc, layer))
        e = q35_full_rows(states, pos_arr, sb, w, cfg, mc, layer, n_tokens, buf, tp);
    else
        q35_linear_rows(states, pos_arr, sb, w, cfg, mc, layer, n_tokens, buf, rbj, tp);
    /* One bracket per call: the rows' steps interleave per row. */
    if (t_step) tn_step_timing_add(TN_STEP_11_ATTN_SCORE, tn_step_timing_now_ns() - t_step);
    return e;
}

void qwen35_attention_forward(RunState *s, const TransformerWeights *w,
                               const Config *cfg, const MoEConfig *mc,
                               int layer, int pos, ThreadPool *tp) {
    if (q35_layer_is_full_attn(mc, layer)) {
        q35_full_attn_forward(s, w, cfg, mc, layer, pos, tp);
    } else {
        q35_linear_attn_forward(s, w, cfg, mc, layer, pos, tp);
    }
}

/* Layer's conv history after the first keep armed rows: the last conv_k - 1
 * samples of the history before p0 followed by those rows' samples. */
static void q35_rb_conv_settle(RunState *s, int layer, int li, int keep, int conv_dim,
                               int conv_k) {
    const Q35Rollback *rb = s->q35_rb;
    const size_t row = (size_t)conv_dim * sizeof(float);
    const float *h0 = rb->conv0 + (size_t)li * (size_t)(conv_k - 1) * conv_dim;
    float *h = s->q35_conv_state[layer];
    for (int i = 0; i < conv_k - 1; i++) {
        const int at = keep + i;   /* in [h0 rows, x rows] */
        const float *src = at < conv_k - 1
                         ? h0 + (size_t)at * conv_dim
                         : rb->x + ((size_t)(at - (conv_k - 1)) * rb->n_lin + li) * conv_dim;
        memcpy(h + (size_t)i * conv_dim, src, row);
    }
}

/* Layer's recurrence after the first keep armed rows (keep > 0): with all
 * kept, the record's buffer (swapped in); else the kept rows replayed in
 * place on the state before p0 from their recorded inputs (q35_delta_head
 * again, so the same bits). Measured on Qwen3.5-0.8B (arnold, 4 threads):
 * 5-15 ms for 1-3 kept rows beside a 250 ms verify step; a copy of every
 * row's recurrence instead settles in 0.2 ms but holds the draft depth's
 * worth of recurrences per sequence (Qwen4: 63 MB each). */
static void q35_rb_recur_settle(RunState *s, const MoEConfig *mc, int layer, int li, int keep,
                                int conv_dim) {
    Q35Rollback *rb = s->q35_rb;
    const int n_k = mc->ssm_group_count, n_v = mc->ssm_time_step_rank, ss = mc->ssm_state_size;
    if (keep == rb->n) {
        float *t = s->q35_recur_state[layer];
        s->q35_recur_state[layer] = rb->buf[layer];
        rb->buf[layer] = t;
        return;
    }
    float *S = s->q35_recur_state[layer];
    for (int j = 0; j < keep; j++) {
        const size_t r = (size_t)j * rb->n_lin + li;
        const float *xn = rb->xn + r * conv_dim, *g = rb->gb + r * 2 * n_v;
        for (int hv = 0; hv < n_v; hv++) {
            float *Sh = S + (size_t)hv * ss * ss;
            q35_delta_head(Sh, Sh, xn, hv, q35_head_repeat_index(mc, hv, n_k), n_k, ss, g[hv],
                           g[n_v + hv], NULL);
        }
    }
}

void qwen35_rollback_settle(RunState *s, const Config *cfg, const MoEConfig *mc, int keep) {
    Q35Rollback *rb = s ? s->q35_rb : NULL;
    if (!rb || rb->n <= 0) return;
    if (keep < 0) keep = 0;
    if (keep > rb->n) keep = rb->n;
    qwen4_rollback_settle(s, keep);   /* Qwen4's n-gram embedding, when recorded */
    const int conv_dim = 2 * mc->ssm_group_count * mc->ssm_state_size + mc->ssm_inner_size;
    for (int l = 0; l < cfg->n_layers; l++) {
        if (q35_layer_is_full_attn(mc, l)) continue;
        const int li = q35_linear_index(mc, l);
        if (keep < rb->n) q35_rb_conv_settle(s, l, li, keep, conv_dim, mc->ssm_conv_kernel);
        if (keep > 0) q35_rb_recur_settle(s, mc, l, li, keep, conv_dim);
    }
    rb->n = 0;
}
