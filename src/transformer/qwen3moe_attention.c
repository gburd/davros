/**
 * qwen3moe_attention.c
 *
 * Qwen3-MoE (e.g. Qwen3-30B-A3B) attention: plain GQA with per-head
 * RMSNorm on Q/K ("QK-norm") applied before RoPE, standard full
 * (non-partial) rotary embedding — every layer uses this same attention
 * shape (no linear-attention layers, unlike Qwen3.5/3.6's hybrid model),
 * and there's no latent KV compression (unlike DeepSeek-V2's MLA).
 *
 * A dedicated forward function (rather than reusing attention_forward()'s
 * generic GQA branch) is required because this arch's head_dim is
 * independent of dim/n_heads (e.g. Qwen3-30B-A3B: dim=2048, n_heads=32 ->
 * dim/n_heads=64, but the model's actual head_dim is 128) — reusing the
 * generic branch's dim-sized s->q/s->xb/s->xb2 scratch buffers and
 * s->key_cache/value_cache (sized with config_head_dim(cfg)==dim/n_heads)
 * would silently overflow them whenever n_heads*attn_head_dim > dim. Same
 * class of bug already fixed for MLA (mla_run_state.c) and Qwen3.5/3.6
 * (qwen35_run_state.c) — see docs/ai/mistakes.md. Mirrors
 * qwen35_attention.c's q35_full_attn_forward() pattern (scratch and KV
 * cache of its own in the RunState, sized by qwen3moe_run_state_alloc())
 * minus the gate-doubling, partial-rotary, and Q2_0-only quant specifics
 * that don't apply here.
 */

#include "transformer/qwen3moe_attention.h"
#include "transformer/forward.h"
#include "math/parallel_matmul.h"
#include "math/rope.h"
#include "math/simd_dispatch.h"
#include "math/batched_matmul.h"
#include "core/platform.h"
#include "core/step_timing.h"
#include "transformer/dense_matmul_dispatch.h"
#include "math/lora_matmul.h"
#include "core/lora.h"
#include "transformer/attn_tiled.h"
#include "memory/thread_buf.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>

#define QWEN3MOE_PREQ_BUF_SIZE 16384

/* Score scratch of the read phase: [threads][group][max valid context]. */
static TN_THREAD_LOCAL TnThreadBuf s_q3_att_buf;

typedef struct {
    RunState *const *states;
    const int *pos_arr;
    const float *q_all;
    float *out_all;
    int layer, n_tokens, head_dim, kv_mul, q_width;
    float inv_sqrt_hd;   /* query scale (1/sqrt(head_dim) unless Config.attn_scale) */
    float softcap;       /* scores -> softcap * tanh(score / softcap); 0 = none (Gemma 2) */
    const float *sinks;  /* [n_heads] sink logits in each head's softmax; NULL = none (GPT-OSS) */
    int window;          /* attend to the last `window` positions only; 0 = all (Gemma SWA) */
    int chunk;           /* attend within the row's chunk of `chunk` positions; 0 = all (Llama 4) */
    int group;           /* query heads per item: 1, or kv_mul (a whole KV group) */
    int n_units;         /* n_heads / group */
    int att_stride;      /* floats per head in att (>= every row's valid context) */
    float *att;          /* [threads][group][att_stride] */
    int kv_layer;        /* the layer whose cache is read (Config.kv_layers: Gemma 4) */
    const int *attn_end; /* [n_tokens] or NULL: SpecBatchScratch.attn_end (a DFlash block) */
} Q3RowsHeadArgs;

/* K and V of (layer, KV head kh, physical position pos) in s's wide-head
 * cache, whose rows are hd floats (the layer's own head width, q3_head_dim):
 * the per-layer [kv_head][pos][hd] buffers, or, for a slot on the batch
 * core's KV pool (s->kv_table, 2026-11-17), the pool's F32 row. A pool
 * block keeps each layer's rows at kv_layer_off[layer], ordered [kv_head]
 * [position in block], each layer with its own KV heads and width. */
static inline size_t q3_pool_row(const RunState *s, int layer, int kh, int pos, size_t hd) {
    const int sh = s->kv_block_shift;
    return (size_t)s->kv_table[pos >> sh] * s->kv_block_floats + s->kv_layer_off[layer] +
           (((size_t)kh << sh) | (size_t)(pos & ((1 << sh) - 1))) * hd;
}

static inline float *q3_k(const RunState *s, int layer, int kh, int pos, size_t hd) {
    if (s->kv_table) return s->key_cache + q3_pool_row(s, layer, kh, pos, hd);
    return s->qwen3moe_key_cache[layer] + ((size_t)kh * (size_t)s->max_seq_len + (size_t)pos) * hd;
}

static inline float *q3_v(const RunState *s, int layer, int kh, int pos, size_t hd) {
    if (s->kv_table) return s->value_cache + q3_pool_row(s, layer, kh, pos, hd);
    return s->qwen3moe_value_cache[layer] +
           ((size_t)kh * (size_t)s->max_seq_len + (size_t)pos) * hd;
}

/* Layer l's head width: Gemma 4's sliding layers have their own. */
static inline int q3_head_dim(const Config *cfg, const MoEConfig *mc, int l) {
    return config_layer_head_dim(cfg, mc->attn_head_dim, mc->attn_head_dim_swa, l);
}

/* Item i is (unit i % n_units, row i / n_units): `group` query heads that
 * share one KV head, for one row. The scores of each head go to this
 * thread's slice of a->att, so any two items can run at once. With a group
 * of kv_mul heads each K and V row is read once for the group instead of
 * once per head; every head still gets the same dot, softmax and saxpy
 * calls in the same order, so the result has the same bits for any group. */
/* Softmax of x[0..n) with one more logit, sink, in the sum but not in x
 * (llama.cpp ggml_soft_max_add_sinks): the weights sum to less than one. */
static void q3_softmax_sink(float *x, int n, float sink) {
    float mx = sink;
    for (int i = 0; i < n; i++) if (x[i] > mx) mx = x[i];
    float sum = expf(sink - mx);
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - mx); sum += x[i]; }
    const float inv = 1.0f / sum;
    for (int i = 0; i < n; i++) x[i] *= inv;
}

/* x <- x / rms(x) (ggml_rms_norm without a weight). */
static void rms_norm_unit(float *x, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) x[i] *= inv;
}

static void q3_rows_one_item(const Q3RowsHeadArgs *a, int thread_id, int item) {
    const int head_dim = a->head_dim, layer = a->kv_layer, g = a->group;
    const int h0 = (item % a->n_units) * g, k = item / a->n_units;
    const int kh = h0 / a->kv_mul;
    RunState *s = a->states[k];
    const int tok_pos = a->pos_arr[k];
    const float *q0 = a->q_all + (size_t)k * a->q_width + (size_t)h0 * head_dim;
    float *out0 = a->out_all + (size_t)k * a->q_width + (size_t)h0 * head_dim;
    float *att = a->att + (size_t)thread_id * (size_t)g * (size_t)a->att_stride;
    int valid_ctx = sw_valid_count(&s->sw, tok_pos);
    /* A sliding-window layer reads only the last a->window of them; a
     * chunked one (Llama 4) the positions of its own chunk. */
    int t0 = a->window > 0 && valid_ctx > a->window ? valid_ctx - a->window : 0;
    if (a->chunk > 0) {
        const int c0 = valid_ctx - 1 - tok_pos % a->chunk;
        if (c0 > t0) t0 = c0;
    }
    /* A DFlash block row reads the rows of its block after it too, its
     * window still counted back from its own position. */
    int last = tok_pos;
    if (a->attn_end && a->attn_end[k] > tok_pos + 1) {
        last = a->attn_end[k] - 1;
        valid_ctx = sw_valid_count(&s->sw, last);
    }
    /* Without a sliding-window wrap the t-th attended position is t, and
     * rows follow one another to the end of t's block (paged) or of the
     * context: one row lookup per run, as attention.c's head_rows. */
    const int linear = last < s->sw.window_size;

    /* Step 1: scores of every head in the group, one K row at a time. */
    for (int t = t0; t < valid_ctx; ) {
        int n = 1;
        const float *krow;
        if (linear) {
            int run = kv_run(s, t);
            n = run < valid_ctx - t ? run : valid_ctx - t;
            krow = q3_k(s, layer, kh, t, (size_t)head_dim);
        } else {
            krow = q3_k(s, layer, kh, sw_map_position(&s->sw, last - valid_ctx + 1 + t),
                        (size_t)head_dim);
        }
        for (int r = 0; r < n; r++, t++, krow += head_dim)
            for (int j = 0; j < g; j++)
                att[(size_t)j * a->att_stride + t] =
                    tn_vec_dot(q0 + (size_t)j * head_dim, krow, head_dim) * a->inv_sqrt_hd;
    }
    if (a->softcap > 0.0f) {
        const float c = a->softcap, inv = 1.0f / a->softcap;
        for (int j = 0; j < g; j++)
            for (int t = t0; t < valid_ctx; t++) {
                float *sc = &att[(size_t)j * a->att_stride + t];
                *sc = c * tanhf(*sc * inv);
            }
    }
    for (int j = 0; j < g; j++) {
        float *sj = att + (size_t)j * a->att_stride + t0;
        if (a->sinks) q3_softmax_sink(sj, valid_ctx - t0, a->sinks[h0 + j]);
        else          tn_softmax(sj, valid_ctx - t0);
    }

    /* Step 2: each head's weighted sum of the V rows, one V row at a time. */
    memset(out0, 0, (size_t)g * (size_t)head_dim * sizeof(float));
    for (int t = t0; t < valid_ctx; ) {
        int n = 1;
        const float *vrow;
        if (linear) {
            int run = kv_run(s, t);
            n = run < valid_ctx - t ? run : valid_ctx - t;
            vrow = q3_v(s, layer, kh, t, (size_t)head_dim);
        } else {
            vrow = q3_v(s, layer, kh, sw_map_position(&s->sw, last - valid_ctx + 1 + t),
                        (size_t)head_dim);
        }
        for (int r = 0; r < n; r++, t++, vrow += head_dim)
            for (int j = 0; j < g; j++)
                tn_vec_saxpy(out0 + (size_t)j * head_dim, att[(size_t)j * a->att_stride + t], vrow,
                             head_dim);
    }
}

static void q3_rows_items_task(void *arg, int thread_id, int start, int end) {
    for (int i = start; i < end; i++) q3_rows_one_item((const Q3RowsHeadArgs *)arg, thread_id, i);
}

/* The read phase for n_tokens rows (one row: the single-token path). The
 * pool takes it once the rows hold min_ctx positions of context in all
 * (--attn-parallel-min-ctx). A whole KV group per item reads each KV row
 * once per group; it is used when the step has enough groups x rows to keep
 * every thread busy (two per thread), else one head per item. Returns
 * TN_ERR_OOM when the score scratch cannot be had. */
static TernaryError q3_read_phase(Q3RowsHeadArgs *ra, int n_heads, ThreadPool *tp) {
    int work = 0, max_valid = 1;
    for (int k = 0; k < ra->n_tokens; k++) {
        const int last = ra->attn_end && ra->attn_end[k] > ra->pos_arr[k] + 1
                       ? ra->attn_end[k] - 1 : ra->pos_arr[k];
        int v = sw_valid_count(&ra->states[k]->sw, last);
        work += v;
        if (v > max_valid) max_valid = v;
    }
    const int min_ctx = attn_parallel_min_ctx_get();
    const int pooled = tp && min_ctx > 0 && work >= min_ctx;
    const int threads = pooled ? tp->num_threads : 1;
    const int n_groups = n_heads / ra->kv_mul;
    ra->group = (long long)n_groups * ra->n_tokens >= 2LL * threads ? ra->kv_mul : 1;
    ra->n_units = n_heads / ra->group;
    ra->att_stride = (max_valid + 15) & ~15;
    ra->att = (float *)tn_thread_buf(&s_q3_att_buf, (size_t)threads * (size_t)ra->group *
                                                    (size_t)ra->att_stride * sizeof(float));
    if (!ra->att) return TN_ERR_OOM;
    const int items = ra->n_units * ra->n_tokens;
    if (pooled && items > 1) threadpool_dispatch_chunked(tp, q3_rows_items_task, ra, items, 1);
    else                     q3_rows_items_task(ra, 0, 0, items);
    return TN_OK;
}

/* The read-phase settings of one layer: the query scale, Gemma 2's score
 * soft-cap, and the window of a sliding-window layer (Config, 2026-11-20). */
static void q3_layer_args(Q3RowsHeadArgs *ra, const Config *cfg, const TransformerWeights *w,
                          int layer, int head_dim) {
    ra->inv_sqrt_hd = cfg->attn_scale > 0.0f ? cfg->attn_scale : 1.0f / sqrtf((float)head_dim);
    ra->softcap = cfg->attn_softcap;
    ra->sinks = w->attn_sinks ? w->attn_sinks[layer] : NULL;
    ra->window = config_layer_is_swa(cfg, layer) ? cfg->swa_window : 0;
    ra->kv_layer = config_kv_source(cfg, layer);
    ra->chunk = cfg->attn_chunk > 0 && !config_layer_is_nope(cfg, layer) ? cfg->attn_chunk : 0;
}

/* y += b (n floats); no-op without a bias. */
static inline void q3_add_bias(float *y, const float *b, int n) {
    if (b) tn_vec_add(y, y, b, n);
}

/* Packed copies of the rotated dims of every head, for partial rotary. */
static TN_THREAD_LOCAL TnThreadBuf s_q3_rot_buf;

/* Partial rotary (Phi-3, Config.rope_dim < head_dim): the first rot dims of
 * each Q and K head rotate, NEOX pairs (i, i + rot/2), the rest pass
 * through. The heads' rotated parts are packed so apply_rope_ex computes
 * the angles once for all of them. */
static void q3_rope_partial(float *q, float *k, const float *freq, const Config *cfg,
                            int nk, int head_dim, int rot, int pos, const float corr[2]) {
    const int nq = cfg->n_heads;
    float *pq = (float *)tn_thread_buf(&s_q3_rot_buf, (size_t)(nq + nk) * (size_t)rot * sizeof(float));
    /* shortcut: with no scratch the row keeps unrotated Q/K (wrong output, no
     * crash); the 1-2 KB per thread has not failed to allocate in practice. */
    if (!pq) return;
    float *pk = pq + (size_t)nq * rot;
    for (int h = 0; h < nq; h++) memcpy(pq + (size_t)h * rot, q + (size_t)h * head_dim, (size_t)rot * sizeof(float));
    for (int h = 0; h < nk; h++) memcpy(pk + (size_t)h * rot, k + (size_t)h * head_dim, (size_t)rot * sizeof(float));
    apply_rope_ex(pq, pk, freq, rot, pos, nq, nk, cfg->rope_freq_scale, cfg->rope_yarn_ext_factor,
                  cfg->rope_yarn_attn_factor, corr, cfg->rope_layout);
    for (int h = 0; h < nq; h++) memcpy(q + (size_t)h * head_dim, pq + (size_t)h * rot, (size_t)rot * sizeof(float));
    for (int h = 0; h < nk; h++) memcpy(k + (size_t)h * head_dim, pk + (size_t)h * rot, (size_t)rot * sizeof(float));
}

/* RoPE of one row's Q and K: full rotary with YaRN, from the layer's table
 * (a sliding-window layer of Gemma 3 has its own base and no scaling;
 * Phi-3 rotates only the first Config.rope_dim dims). */
static void q3_rope_rotate(float *q, float *k, const float *freq, const Config *cfg,
                           const TransformerWeights *w, int layer, int head_dim, int pos) {
    float corr[2] = {0.0f, 0.0f};
    float freq_scale  = cfg->rope_freq_scale;
    float ext_factor  = cfg->rope_yarn_ext_factor;
    float attn_factor = cfg->rope_yarn_attn_factor;
    const int nk = config_layer_kv_heads(cfg, layer);
    if (w->rope_freq_swa && config_layer_is_swa(cfg, layer)) {
        apply_rope_ex(q, k, w->rope_freq_swa, head_dim, pos, cfg->n_heads, nk,
                      1.0f, 0.0f, 1.0f, corr, cfg->rope_layout);
        return;
    }
    const int rd = cfg->rope_dim > 0 && cfg->rope_dim < head_dim ? cfg->rope_dim : head_dim;
    if (ext_factor != 0.0f) {
        static const float M_PI_F = 3.14159265358979323846f;
        float log_base = logf(cfg->rope_theta);
        float start = floorf((float)rd * logf((float)cfg->rope_orig_ctx_len
                             / (cfg->rope_yarn_beta_fast * 2.0f * M_PI_F)) / (2.0f * log_base));
        float end   = ceilf ((float)rd * logf((float)cfg->rope_orig_ctx_len
                             / (cfg->rope_yarn_beta_slow * 2.0f * M_PI_F)) / (2.0f * log_base));
        corr[0] = start < 0.0f ? 0.0f : (start > (float)(rd-1) ? (float)(rd-1) : start);
        corr[1] = end   < 0.0f ? 0.0f : (end   > (float)(rd-1) ? (float)(rd-1) : end  );
    }
    if (cfg->rope_dim > 0 && cfg->rope_dim < head_dim) {
        q3_rope_partial(q, k, freq, cfg, nk, head_dim, cfg->rope_dim, pos, corr);
        return;
    }
    apply_rope_ex(q, k, freq, head_dim, pos, cfg->n_heads, nk,
                  freq_scale, ext_factor, attn_factor, corr, cfg->rope_layout);
}

/* One row's QK-norm before RoPE (absent in dense files whose only reason
 * for this path is key_length != dim/n_heads): RMSNorm of each head of Q
 * and K with the per-head weights (Qwen3, Gemma 3), or with
 * Config.qk_norm_full of all of Q and all of K at once (OLMo2). */
static void q3_qk_norm(float *q, float *k, const TransformerWeights *w, const Config *cfg,
                       int layer, int head_dim) {
    const float *qn = w->qwen3moe_attn_q_norm[layer], *kn = w->qwen3moe_attn_k_norm[layer];
    const int nq = cfg->qk_norm_full ? 1 : cfg->n_heads;
    const int nk = cfg->qk_norm_full ? 1 : config_layer_kv_heads(cfg, layer);
    const int wq = cfg->qk_norm_full ? cfg->n_heads * head_dim : head_dim;
    const int wk = cfg->qk_norm_full ? cfg->n_kv_heads * head_dim : head_dim;
    for (int h = 0; qn && h < nq; h++)
        tn_rmsnorm(q + (size_t)h * wq, q + (size_t)h * wq, qn, wq, cfg->rms_norm_eps);
    for (int h = 0; kn && h < nk; h++)
        tn_rmsnorm(k + (size_t)h * wk, k + (size_t)h * wk, kn, wk, cfg->rms_norm_eps);
}

/* The positions of one row's Q and K: q3_rope_rotate, except on a NoPE
 * layer (Llama 4, llama.cpp llama4.cpp; SmolLM3), which leaves Q and K
 * unrotated; Llama 4's also scales Q by the temperature
 * log(floor((pos + 1) / attn_temp_floor) + 1) * attn_temp_scale + 1. Llama
 * 4's other layers rotate, then RMS-normalize every head of Q and K
 * without a weight (qk_l2_norm). */
static void q3_rope(float *q, float *k, const float *freq, const Config *cfg,
                    const TransformerWeights *w, int layer, int head_dim, int pos) {
    if (config_layer_is_nope(cfg, layer)) {
        if (cfg->attn_temp_floor <= 0) return;
        const float t = logf(floorf((float)(pos + 1) / (float)cfg->attn_temp_floor) + 1.0f) *
                        cfg->attn_temp_scale + 1.0f;
        tn_vec_scale(q, t, cfg->n_heads * head_dim);
        return;
    }
    q3_rope_rotate(q, k, freq, cfg, w, layer, head_dim, pos);
    if (!cfg->qk_l2_norm) return;
    for (int h = 0; h < cfg->n_heads; h++)
        rms_norm_unit(q + (size_t)h * head_dim, head_dim, cfg->rms_norm_eps);
    for (int h = 0; h < config_layer_kv_heads(cfg, layer); h++)
        rms_norm_unit(k + (size_t)h * head_dim, head_dim, cfg->rms_norm_eps);
}

void qwen3moe_attention_forward(RunState *s, const TransformerWeights *w,
                                 const Config *cfg, const MoEConfig *mc,
                                 int layer, int pos, ThreadPool *tp) {
    int dim      = cfg->dim;
    int n_heads  = cfg->n_heads;
    int layer_kv = config_layer_kv_heads(cfg, layer);
    int head_dim = q3_head_dim(cfg, mc, layer);
    int kv_mul   = n_heads / layer_kv;
    int q_width  = n_heads * head_dim;
    int kv_width = layer_kv * head_dim;
    /* A Gemma 4 layer that reads an earlier layer's KV computes only Q. */
    const int own_kv = config_kv_source(cfg, layer) == layer;

    /* this RunState's scratch, sized by qwen3moe_run_state_alloc() */
    float *q_buf = s->qwen3moe_q;
    float *k_buf = s->qwen3moe_k;
    float *v_buf = s->qwen3moe_v;
    float *attn_concat = s->qwen3moe_attn_out;

    /* Step 1: RMSNorm (LayerNorm for Phi-2; none for OLMo2: x as it is) */
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    if (w->rms_att_weight[layer])
        transformer_norm(s->xb, s->x, w->rms_att_weight[layer],
                         w->att_norm_b ? w->att_norm_b[layer] : NULL, dim, cfg);
    else
        memcpy(s->xb, s->x, (size_t)dim * sizeof(float));
    if (t_step) {
        tn_step_timing_add(TN_STEP_4_PRE_ATTN_RMSNORM,
                           tn_step_timing_now_ns() - t_step);
    }

    /* Step 2: Q/K/V projections — 3-way dispatch, same convention as
     * attention.c's generic path (this arch is not Q2_0-locked). */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    if (w->layers_are_ternary) {
        int8_t preq_buf[QWEN3MOE_PREQ_BUF_SIZE];
        TnPreqActivation preq;
        tn_preq_prepare(&preq, preq_buf, s->xb, dim);
        parallel_ternary_matmul_packed_preq(q_buf, s->xb, (const tn_u8 *)w->wq[layer], dim, q_width,  w->sq[layer], &preq, tp);
        parallel_ternary_matmul_packed_preq(k_buf, s->xb, (const tn_u8 *)w->wk[layer], dim, kv_width, w->sk[layer], &preq, tp);
        parallel_ternary_matmul_packed_preq(v_buf, s->xb, (const tn_u8 *)w->wv[layer], dim, kv_width, w->sv[layer], &preq, tp);
    } else if (!own_kv) {
        tn_dense_matmul_dispatch(q_buf, s->xb, w->wq[layer], w->wq_type[layer], dim, q_width, tp);
        memset(k_buf, 0, (size_t)kv_width * sizeof(float));
    } else if (w->wv[layer] &&
               tn_q8_0_shared_input(w->wq_type[layer], w->wk_type[layer], w->wv_type[layer]) &&
               tn_q8_0_multi((float *const[]){ q_buf, k_buf, v_buf }, s->xb,
                             (const tn_i8 *const[]){ w->wq[layer], w->wk[layer], w->wv[layer] },
                             (const int[]){ q_width, kv_width, kv_width }, 3, dim,
                             w->wq_type[layer], tp) == 0) {
        /* Q8_0 Q/K/V: one dispatch, one quantization of s->xb (as attention.c) */
    } else {
        tn_dense_matmul_dispatch(q_buf, s->xb, w->wq[layer], w->wq_type[layer], dim, q_width,  tp);
        tn_dense_matmul_dispatch(k_buf, s->xb, w->wk[layer], w->wk_type[layer], dim, kv_width, tp);
        if (w->wv[layer])
            tn_dense_matmul_dispatch(v_buf, s->xb, w->wv[layer], w->wv_type[layer], dim, kv_width,
                                     tp);
    }
    /* Phase 19-B (2026-10-19): LoRA deltas on the wide Q (n_heads*head_dim)
     * and K/V, before QK-norm — Qwen3 adapters were silently ignored. */
    if (s->active_lora) {
        lora_apply(q_buf, s->xb, lora_mod(s->active_lora->q, layer), dim, q_width,  tp);
        lora_apply(k_buf, s->xb, lora_mod(s->active_lora->k, layer), dim, kv_width, tp);
        lora_apply(v_buf, s->xb, lora_mod(s->active_lora->v, layer), dim, kv_width, tp);
    }
    /* A Gemma 4 global layer without attn_v takes V from K's projection,
     * before K's norm (llama.cpp gemma4.cpp). */
    if (own_kv && !w->wv[layer]) memcpy(v_buf, k_buf, (size_t)kv_width * sizeof(float));
    for (int h = 0; cfg->v_norm && own_kv && h < layer_kv; h++)   /* Gemma 4 */
        rms_norm_unit(v_buf + (size_t)h * head_dim, head_dim, cfg->rms_norm_eps);
    q3_add_bias(q_buf, w->bq ? w->bq[layer] : NULL, q_width);   /* GPT-OSS */
    q3_add_bias(k_buf, w->bk ? w->bk[layer] : NULL, kv_width);
    q3_add_bias(v_buf, w->bv ? w->bv[layer] : NULL, kv_width);

    /* Step 3: QK-norm, before RoPE */
    q3_qk_norm(q_buf, k_buf, w, cfg, layer, head_dim);
    if (t_step) {
        tn_step_timing_add(TN_STEP_5_Q_PROJECTION,
                           tn_step_timing_now_ns() - t_step);
    }

    /* Step 4: full (non-partial) RoPE with YaRN support, sized for this
     * arch's real head_dim via s->qwen3moe_rope_freq
     * (qwen3moe_run_state_alloc) — identical convention to
     * attention_forward()'s generic Step 3. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    q3_rope(q_buf, k_buf, s->qwen3moe_rope_freq, cfg, w, layer, head_dim, pos);
    if (t_step) {
        tn_step_timing_add(TN_STEP_9_YARN_ROPE,
                           tn_step_timing_now_ns() - t_step);
    }

    /* Step 5: write K/V into this layer's own correctly-sized cache
     * (qwen3moe_run_state_alloc) — flat per-layer buffer, [kv_head][pos][d]. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    int mapped_pos = sw_map_position(&s->sw, pos);
    for (int kh = 0; own_kv && kh < layer_kv; kh++) {
        memcpy(q3_k(s, layer, kh, mapped_pos, (size_t)head_dim), &k_buf[(size_t)kh * head_dim],
               (size_t)head_dim * sizeof(float));
        memcpy(q3_v(s, layer, kh, mapped_pos, (size_t)head_dim), &v_buf[(size_t)kh * head_dim],
               (size_t)head_dim * sizeof(float));
    }
    sw_advance(&s->sw);
    if (t_step) {
        tn_step_timing_add(TN_STEP_10_KV_CACHE_WRITE,
                           tn_step_timing_now_ns() - t_step);
    }

    /* Step 6: attention per head (scores + softmax + weighted sum), the
     * row path's read phase on this one row. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    {
        RunState *const one[1] = { s };
        Q3RowsHeadArgs ra = { one, &pos, q_buf, attn_concat, layer, 1, head_dim, kv_mul,
                              q_width, 0.0f, 0.0f, NULL, 0, 0, 0, 0, 0, NULL, 0, NULL };
        q3_layer_args(&ra, cfg, w, layer, head_dim);
        /* shortcut: an OOM for the score scratch leaves this layer's attention
         * output stale (this function returns void; the row path reports
         * TN_ERR_OOM); give it an error return if a caller ever needs one. */
        (void)q3_read_phase(&ra, n_heads, tp);
    }
    if (t_step) {
        tn_step_timing_add(TN_STEP_11_ATTN_SCORE,
                           tn_step_timing_now_ns() - t_step);
    }

    /* Step 7: output projection (q_width -> dim) + residual. wo's input
     * width is q_width (n_heads*head_dim), NOT dim — attn_output.weight is
     * shaped [dim x q_width] for this arch, unlike the generic dense path's
     * [dim x dim] assumption (see weights_from_gguf_qwen3moe). */
    /* With a parallel FFN (Phi-2) the output goes to xb2: the FFN reads the
     * normed input still in xb. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    float *out = cfg->parallel_ffn ? s->xb2 : s->xb;
    if (w->layers_are_ternary) {
        parallel_ternary_matmul_packed(out, attn_concat, (const tn_u8 *)w->wo[layer], q_width, dim,
                                       w->so[layer], tp);
    } else {
        tn_dense_matmul_dispatch(out, attn_concat, w->wo[layer], w->wo_type[layer], q_width, dim,
                                 tp);
    }
    if (s->active_lora)
        lora_apply(out, attn_concat, lora_mod(s->active_lora->o, layer), q_width, dim, tp);
    q3_add_bias(out, w->bo ? w->bo[layer] : NULL, dim);
    if (w->rms_post_att_weight && w->rms_post_att_weight[layer])   /* Gemma post-norm */
        tn_rmsnorm(out, out, w->rms_post_att_weight[layer], dim, cfg->rms_norm_eps);
    if (cfg->residual_scale > 0.0f) tn_vec_scale(out, cfg->residual_scale, dim);   /* Granite */
    tn_vec_add(s->x, s->x, out, dim);
    if (t_step) {
        tn_step_timing_add(TN_STEP_12_POST_ATTN,
                           tn_step_timing_now_ns() - t_step);
    }
}

/* ── Batched Qwen3 / Qwen3-MoE attention over rows ───────────────────────
 *
 * Same write-phase/read-phase restructuring as attention_forward_rows()
 * (attention.c); see that function's header comment for the design and the
 * correctness argument. Row k belongs to states[k] at position pos_arr[k]:
 * one sequence's consecutive tokens (prefill, speculative verify) and one
 * token from each of several sequences (continuous batching) are the same
 * computation. Weight matmuls are batched over all rows; QK-norm, RoPE and
 * the KV writes and reads are per row, in that row's own cache.
 *
 * This arch's q_width/kv_width are independent of dim/hidden_dim (they may
 * exceed both, see this file's top-of-file comment), so it cannot reuse
 * SpecBatchScratch's dim/hidden_dim-wide buffers the way the dense path
 * does. It allocates its own N-wide Q/K/V/attention-output scratch here,
 * sized by the layer's q_width/kv_width, and frees it at the end of the call. */

TernaryError qwen3moe_attention_forward_rows(RunState *const *states, const int *pos_arr,
                                              SpecBatchScratch *sb,
                                              const TransformerWeights *w, const Config *cfg,
                                              const MoEConfig *mc, int layer, int n_tokens,
                                              ThreadPool *tp) {
    int dim      = cfg->dim;
    int n_heads  = cfg->n_heads;
    int layer_kv = config_layer_kv_heads(cfg, layer);
    int head_dim = q3_head_dim(cfg, mc, layer);
    int kv_mul   = n_heads / layer_kv;
    int q_width  = n_heads * head_dim;
    int kv_width = layer_kv * head_dim;
    const int own_kv = config_kv_source(cfg, layer) == layer;   /* as the one-row path */

    float *q_buf_all = (float *)malloc((size_t)n_tokens * q_width * sizeof(float));
    float *k_buf_all = (float *)malloc((size_t)n_tokens * kv_width * sizeof(float));
    float *v_buf_all = (float *)malloc((size_t)n_tokens * kv_width * sizeof(float));
    float *attn_concat_all = (float *)malloc((size_t)n_tokens * q_width * sizeof(float));
    if (!q_buf_all || !k_buf_all || !v_buf_all || !attn_concat_all) {
        free(q_buf_all); free(k_buf_all); free(v_buf_all); free(attn_concat_all);
        return TN_ERR_OOM;
    }

    /* Whole-batch-call step-timing granularity (Stage 5.5); same 4/5/9/10/11/12
     * mapping as attention_forward_rows() -- see that function's comment. */
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;

    /* Step 1: rmsnorm (LayerNorm for Phi-2), per token */
    for (int k = 0; w->rms_att_weight[layer] && k < n_tokens; k++) {
        transformer_norm(sb->xb + (size_t)k * dim, sb->x + (size_t)k * dim,
                         w->rms_att_weight[layer], w->att_norm_b ? w->att_norm_b[layer] : NULL,
                         dim, cfg);
    }
    if (!w->rms_att_weight[layer]) memcpy(sb->xb, sb->x, (size_t)n_tokens * dim * sizeof(float));
    if (t_step) {
        tn_step_timing_add(TN_STEP_4_PRE_ATTN_RMSNORM,
                           tn_step_timing_now_ns() - t_step);
    }

    /* Step 2: Q/K/V projections, batched over the rows. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    if (w->layers_are_ternary) {
        tn_ternary_matmul_packed_batch(q_buf_all, sb->xb, (const tn_u8 *)w->wq[layer],
                                        dim, q_width, w->sq[layer], n_tokens, tp);
        tn_ternary_matmul_packed_batch(k_buf_all, sb->xb, (const tn_u8 *)w->wk[layer],
                                        dim, kv_width, w->sk[layer], n_tokens, tp);
        tn_ternary_matmul_packed_batch(v_buf_all, sb->xb, (const tn_u8 *)w->wv[layer],
                                        dim, kv_width, w->sv[layer], n_tokens, tp);
    } else if (!own_kv) {
        tn_dense_matmul_dispatch_batch(q_buf_all, sb->xb, w->wq[layer], w->wq_type[layer],
                                        dim, q_width, n_tokens, tp);
        memset(k_buf_all, 0, (size_t)n_tokens * kv_width * sizeof(float));
    } else {
        tn_dense_matmul_dispatch_batch(q_buf_all, sb->xb, w->wq[layer], w->wq_type[layer],
                                        dim, q_width, n_tokens, tp);
        tn_dense_matmul_dispatch_batch(k_buf_all, sb->xb, w->wk[layer], w->wk_type[layer],
                                        dim, kv_width, n_tokens, tp);
        if (w->wv[layer])
            tn_dense_matmul_dispatch_batch(v_buf_all, sb->xb, w->wv[layer], w->wv_type[layer],
                                            dim, kv_width, n_tokens, tp);
    }
    if (sb->any_lora) {
        lora_apply_rows(q_buf_all, sb->xb, sb->row_lora, LORA_TARGET_Q, layer, dim, q_width,  n_tokens, tp);
        lora_apply_rows(k_buf_all, sb->xb, sb->row_lora, LORA_TARGET_K, layer, dim, kv_width, n_tokens, tp);
        lora_apply_rows(v_buf_all, sb->xb, sb->row_lora, LORA_TARGET_V, layer, dim, kv_width, n_tokens, tp);
    }
    if (own_kv && !w->wv[layer])   /* V from K's projection, as the one-row path */
        memcpy(v_buf_all, k_buf_all, (size_t)n_tokens * kv_width * sizeof(float));
    for (int r = 0; cfg->v_norm && own_kv && r < n_tokens * layer_kv; r++)   /* Gemma 4 */
        rms_norm_unit(v_buf_all + (size_t)r * head_dim, head_dim, cfg->rms_norm_eps);
    for (int k = 0; w->bq && w->bq[layer] && k < n_tokens; k++) {
        q3_add_bias(q_buf_all + (size_t)k * q_width, w->bq[layer], q_width);
        q3_add_bias(k_buf_all + (size_t)k * kv_width, w->bk ? w->bk[layer] : NULL, kv_width);
        q3_add_bias(v_buf_all + (size_t)k * kv_width, w->bv ? w->bv[layer] : NULL, kv_width);
    }
    if (t_step) {
        tn_step_timing_add(TN_STEP_5_Q_PROJECTION,
                           tn_step_timing_now_ns() - t_step);
    }

    /* Step 3 (QK-norm) + Step 4 (RoPE), per token -- bracketed together as
     * step 9 (see attention_forward_rows()'s comment on why QK-norm's small
     * remaining cost is grouped with RoPE rather than reopening step 5). */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    for (int k = 0; k < n_tokens; k++) {
        int tok_pos = pos_arr[k];
        float *q_k = q_buf_all + (size_t)k * q_width;
        float *k_k = k_buf_all + (size_t)k * kv_width;

        /* Step 3: QK-norm, before RoPE */
        q3_qk_norm(q_k, k_k, w, cfg, layer, head_dim);

        /* Step 4: full (non-partial) RoPE with YaRN support */
        q3_rope(q_k, k_k, states[k]->qwen3moe_rope_freq, cfg, w, layer, head_dim, tok_pos);
    }
    if (t_step) {
        tn_step_timing_add(TN_STEP_9_YARN_ROPE,
                           tn_step_timing_now_ns() - t_step);
    }

    /* Step 5: write K/V into each row's own cache */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    for (int k = 0; k < n_tokens; k++) {
        RunState *s = states[k];
        float *k_k = k_buf_all + (size_t)k * kv_width;
        float *v_k = v_buf_all + (size_t)k * kv_width;
        int mapped_pos = sw_map_position(&s->sw, pos_arr[k]);
        for (int kh = 0; own_kv && kh < layer_kv; kh++) {
            memcpy(q3_k(s, layer, kh, mapped_pos, (size_t)head_dim), &k_k[(size_t)kh * head_dim],
                   (size_t)head_dim * sizeof(float));
            memcpy(q3_v(s, layer, kh, mapped_pos, (size_t)head_dim), &v_k[(size_t)kh * head_dim],
                   (size_t)head_dim * sizeof(float));
        }
        sw_advance(&s->sw); /* kept for parity; see attention_forward_rows()'s comment */
    }
    if (t_step) {
        tn_step_timing_add(TN_STEP_10_KV_CACHE_WRITE,
                           tn_step_timing_now_ns() - t_step);
    }

    /* Read phase: (KV group or head, row) items over the pool. */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    {
        Q3RowsHeadArgs ra = { states, pos_arr, q_buf_all, attn_concat_all, layer, n_tokens,
                              head_dim, kv_mul, q_width, 0.0f, 0.0f, NULL,
                              0, 0, 0, 0, 0, NULL, 0, sb->attn_end };
        q3_layer_args(&ra, cfg, w, layer, head_dim);
        if (q3_read_phase(&ra, n_heads, tp) != TN_OK) {
            free(q_buf_all); free(k_buf_all); free(v_buf_all); free(attn_concat_all);
            return TN_ERR_OOM;
        }
    }
    if (t_step) {
        tn_step_timing_add(TN_STEP_11_ATTN_SCORE,
                           tn_step_timing_now_ns() - t_step);
    }

    /* Step 7: output projection (q_width -> dim), batched; + residual */
    t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    /* xb2 with a parallel FFN, as the single-token path. */
    float *out = cfg->parallel_ffn ? sb->xb2 : sb->xb;
    if (w->layers_are_ternary) {
        tn_ternary_matmul_packed_batch(out, attn_concat_all, (const tn_u8 *)w->wo[layer],
                                        q_width, dim, w->so[layer], n_tokens, tp);
    } else {
        tn_dense_matmul_dispatch_batch(out, attn_concat_all, w->wo[layer], w->wo_type[layer],
                                        q_width, dim, n_tokens, tp);
    }
    if (sb->any_lora)
        lora_apply_rows(out, attn_concat_all, sb->row_lora, LORA_TARGET_O, layer, q_width, dim,
                        n_tokens, tp);
    for (int k = 0; w->bo && w->bo[layer] && k < n_tokens; k++)
        q3_add_bias(out + (size_t)k * dim, w->bo[layer], dim);
    for (int k = 0; w->rms_post_att_weight && w->rms_post_att_weight[layer] && k < n_tokens; k++)
        tn_rmsnorm(out + (size_t)k * dim, out + (size_t)k * dim, w->rms_post_att_weight[layer],
                   dim, cfg->rms_norm_eps);
    if (cfg->residual_scale > 0.0f) tn_vec_scale(out, cfg->residual_scale, n_tokens * dim);
    tn_vec_add(sb->x, sb->x, out, n_tokens * dim);
    if (t_step) {
        tn_step_timing_add(TN_STEP_12_POST_ATTN,
                           tn_step_timing_now_ns() - t_step);
    }

    free(q_buf_all);
    free(k_buf_all);
    free(v_buf_all);
    free(attn_concat_all);
    return TN_OK;
}
