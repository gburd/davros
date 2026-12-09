#include "transformer/attention.h"
#include "transformer/attn_tiled.h"
#include "kv_cache/kv_quant_ops.h"
#include "transformer/mla_attention.h"
#include "transformer/qwen35_attention.h"
#include "transformer/qwen3moe_attention.h"
#include "math/parallel_matmul.h"
#include "math/rope.h"
#include "transformer/dense_matmul_dispatch.h"
#include "math/simd_dispatch.h"
#include "math/batched_matmul.h"
#include "math/lora_matmul.h"
#include "math/attn_tile.h"
#include "math/act_rows.h"
#include "memory/thread_buf.h"
#include "speculative/spec_scratch.h"
#include "core/platform.h"
#include "core/weights.h"
#include "core/step_timing.h"
#include "transformer/forward.h"
#include <math.h>
#include <string.h>

/* Maximum input dimension supported for layer-level preq stack buffer.
 * BitNet-b1.58-2B-4T: dim=2048. Guard against future larger models. */
#define ATTN_PREQ_BUF_SIZE 16384

/* Quantized KV rows (plan 8.5, i8/i4): row r = KV_SCALE_IDX(...) -> its data
 * bytes and its F32 scales (see RunState.kv_row_bytes/kv_row_scales). */
static inline tn_i8 *kvq_k(const RunState *s, size_t r) { return s->key_cache_q + r * (size_t)s->kv_row_bytes; }
static inline tn_i8 *kvq_v(const RunState *s, size_t r) { return s->value_cache_q + r * (size_t)s->kv_row_bytes; }
static inline float *kvq_ks(const RunState *s, size_t r) { return s->key_scale + r * (size_t)s->kv_row_scales; }
static inline float *kvq_vs(const RunState *s, size_t r) { return s->value_scale + r * (size_t)s->kv_row_scales; }

/* y += b (n floats); no-op when the model has no bias for this projection. */

static inline void attn_add_bias(float *y, const float *b, int n) {
  if (!b) return;
  for (int i = 0; i < n; i++) y[i] += b[i];
}

/* A K or V row into the F32 cache. Plain stores: the attention that
 * follows reads the row back at once (in a prompt chunk, every row it just
 * wrote). The AVX-512 non-temporal stores with an sfence per row that this
 * replaced took 1.0 ms of a 128-row chunk's layer on a Xeon 8488C, plain
 * stores 0.23 ms (2026-11-29). */
static void kv_store_row(float *dst, const float *src, int n) {
    memcpy(dst, src, (size_t)n * sizeof(float));
}

/* ── Per-head attention (Step 5 of attention_forward) ───────────────────── */

/* Row of the t-th position a head attends to at query position pos
 * (valid_ctx positions in all), and in *n how many of the next attended
 * positions follow it row after row. Without a sliding-window wrap the
 * t-th attended position is t itself, so the run lasts to the end of its
 * block (paged) or of the context. */
static inline size_t head_rows(const RunState *s, int layer, int kv_h, int n_kv_heads, int pos,
                               int valid_ctx, int t, int *n) {
  if (pos < s->sw.window_size) {
    int run = kv_run(s, t), left = valid_ctx - t;
    *n = run < left ? run : left;
    return kv_row(s, layer, kv_h, t, n_kv_heads);
  }
  *n = 1;
  return kv_row(s, layer, kv_h, sw_map_position(&s->sw, pos - valid_ctx + 1 + t), n_kv_heads);
}

/* scores[j] = q . K(row r + j) * scale for j < n. */
static inline void head_scores(const RunState *s, const float *q, size_t r, int n, int head_dim,
                               float scale, float *scores) {
  if (s->kv_type != KV_TYPE_F32) {
    /* Plan 8.5: quantized row · F32 query, scales folded in. */
    for (int j = 0; j < n; j++)
      scores[j] = kvq_dot_row((KVCacheType)s->kv_type, q, kvq_k(s, r + j), kvq_ks(s, r + j),
                              head_dim) * scale;
    return;
  }
  const float *k = s->key_cache + r * (size_t)head_dim;
  for (int j = 0; j < n; j++) scores[j] = tn_vec_dot(q, k + (size_t)j * head_dim, head_dim) * scale;
}

/* out += w[j] * V(row r + j) for j < n. */
static inline void head_values(const RunState *s, float *out, const float *w, size_t r, int n,
                               int head_dim) {
  if (s->kv_type != KV_TYPE_F32) {
    for (int j = 0; j < n; j++)
      kvq_axpy_row((KVCacheType)s->kv_type, out, w[j], kvq_v(s, r + j), kvq_vs(s, r + j), head_dim);
    return;
  }
  const float *v = s->value_cache + r * (size_t)head_dim;
  for (int j = 0; j < n; j++) tn_vec_saxpy(out, w[j], v + (size_t)j * head_dim, head_dim);
}

typedef struct {
  RunState *s;
  int layer, pos, head_dim, kv_mul, n_kv_heads, max_seq;
  float inv_sqrt_head_dim;
  int use_tiled, tile;
  int window;   /* the layer attends to its last `window` positions; 0 = all (Mistral v0.1) */
} AttnHeadArgs;

/* The first of valid_ctx attended positions a layer with a sliding window
 * of `window` reads: the last `window` positions, the row's own included
 * (llama.cpp masks p1 - p0 >= n_swa). */
static inline int attn_window_start(int valid_ctx, int window) {
  return window > 0 && valid_ctx > window ? valid_ctx - window : 0;
}

static void attn_one_head(const AttnHeadArgs *a, int h) {
  RunState *s = a->s;
  const int head_dim = a->head_dim, max_seq = a->max_seq, pos = a->pos;
  const int layer = a->layer, n_kv_heads = a->n_kv_heads;
  const float inv_sqrt_head_dim = a->inv_sqrt_head_dim;

  /* Pointer to this head's query vector */
  float *q_head = s->q + h * head_dim;

  /* Resolve which KV head this query head maps to (GQA) */
  int kv_h = h / a->kv_mul;

  /* Number of valid context tokens, and the first one a sliding-window
   * layer reads */
  int valid_ctx = sw_valid_count(&s->sw, pos);
  const int t0 = attn_window_start(valid_ctx, a->window);

  /* Phase 27.3: single-pass tiled online-softmax kernel (opt-in; F32 KV
   * only). It reads the last valid_ctx positions, so a window is a shorter
   * count. */
  if (a->use_tiled && s->kv_type == KV_TYPE_F32 && !s->kv_table) {
    size_t slab = KV_CACHE_IDX(layer, kv_h, 0, 0, n_kv_heads, max_seq, head_dim);
    attn_head_tiled(s->xb + h * head_dim, q_head, &s->key_cache[slab],
                    &s->value_cache[slab], head_dim, &s->sw, pos, valid_ctx - t0,
                    inv_sqrt_head_dim, a->tile);
    return;
  }

  /* Pointer to this head's attention scores (valid_ctx entries) */
  float *att_scores = s->att + h * max_seq;

  /* Step 5a: attention scores: score[t] = Q · K[t] / sqrt(head_dim), over
   * the logical history mapped to physical rows. */
  for (int t = t0, n; t < valid_ctx; t += n) {
    size_t r = head_rows(s, layer, kv_h, n_kv_heads, pos, valid_ctx, t, &n);
    head_scores(s, q_head, r, n, head_dim, inv_sqrt_head_dim, att_scores + t);
  }

  /* Step 5b: Softmax over attention scores [t0..valid_ctx-1] */
  tn_softmax(att_scores + t0, valid_ctx - t0);

  /* Step 5c: weighted sum of the value rows (the same rows as Step 5a) ->
   * s->xb[h * head_dim .. (h+1)*head_dim) */
  float *out_head = s->xb + h * head_dim;
  memset(out_head, 0, head_dim * sizeof(float));
  for (int t = t0, n; t < valid_ctx; t += n) {
    size_t r = head_rows(s, layer, kv_h, n_kv_heads, pos, valid_ctx, t, &n);
    head_values(s, out_head, att_scores + t, r, n, head_dim);
  }
}

static void attn_heads_task(void *arg, int thread_id, int start, int end) {
  (void)thread_id;
  for (int h = start; h < end; h++) attn_one_head((const AttnHeadArgs *)arg, h);
}

/* ── Grouped decode (2026-12-05, row 1-07) ──────────────────────────────────
 *
 * attn_one_head reads its KV head's K and V once per query head, so with
 * GQA (kv_mul query heads a KV head) a decode step reads each row kv_mul
 * times: 7 for Qwen2.5-7B, where attention was 3/4 of a decode step at 16k
 * tokens. The grouped decode reads each row once for the group, in three
 * passes over the pool:
 *   scores: an item is one KV head and a run of ATTN_DEC_KEYS keys; the
 *     group's query vectors through the score tile into each head's s->att
 *     row (tn_vec_dot's bits, times the scale);
 *   softmax: one item per query head, tn_softmax over its row;
 *   values: an item is one KV head and 16 columns of its V rows; the value
 *     tile adds every key's row in key order, which is attn_one_head's
 *     tn_vec_saxpy() sequence column by column, so every output keeps its
 *     bits.
 * Used where the tiles run, the KV is F32, the step reads no wrapped
 * window (as rows_read_tiled) and attends to ATTN_DEC_MIN_CTX positions or
 * more (below that the three dispatches cost more than the reads they
 * save: SmolLM2-135M at 100 tokens ran 5.8% slower, 2026-12-05); else
 * attn_one_head runs per head. */
#define ATTN_DEC_KEYS 256
#define ATTN_DEC_MIN_CTX 512

typedef struct {
  const AttnHeadArgs *a;
  int t0, valid_ctx, key_items, col_items;
} AttnDecArgs;

static void attn_dec_scores_task(void *arg, int thread_id, int start, int end) {
  (void)thread_id;
  const AttnDecArgs *d = (const AttnDecArgs *)arg;
  const AttnHeadArgs *a = d->a;
  RunState *s = a->s;
  const int hd = a->head_dim;
  for (int item = start; item < end; item++) {
    const int kvh = item / d->key_items, k0 = d->t0 + (item % d->key_items) * ATTN_DEC_KEYS;
    const int k1 = k0 + ATTN_DEC_KEYS < d->valid_ctx ? k0 + ATTN_DEC_KEYS : d->valid_ctx;
    const int h0 = kvh * a->kv_mul;
    float *S = s->att + (size_t)h0 * a->max_seq;
    for (int t = k0, n; t < k1; t += n) {
      size_t r = head_rows(s, a->layer, kvh, a->n_kv_heads, a->pos, d->valid_ctx, t, &n);
      if (n > k1 - t) n = k1 - t;
      tn_attn_tile_scores(S + t, (size_t)a->max_seq, s->q + (size_t)h0 * hd, a->kv_mul,
                          s->key_cache + r * (size_t)hd, n, hd, a->inv_sqrt_head_dim);
    }
  }
}

static void attn_dec_softmax_task(void *arg, int thread_id, int start, int end) {
  (void)thread_id;
  const AttnDecArgs *d = (const AttnDecArgs *)arg;
  for (int h = start; h < end; h++)
    tn_softmax(d->a->s->att + (size_t)h * d->a->max_seq + d->t0, d->valid_ctx - d->t0);
}

static void attn_dec_values_task(void *arg, int thread_id, int start, int end) {
  (void)thread_id;
  const AttnDecArgs *d = (const AttnDecArgs *)arg;
  const AttnHeadArgs *a = d->a;
  RunState *s = a->s;
  const int hd = a->head_dim;
  for (int item = start; item < end; item++) {
    const int kvh = item / d->col_items, c0 = (item % d->col_items) * 16, h0 = kvh * a->kv_mul;
    float *O = s->xb + (size_t)h0 * hd + c0;
    for (int q = 0; q < a->kv_mul; q++) memset(O + (size_t)q * hd, 0, 16 * sizeof(float));
    for (int t = d->t0, n; t < d->valid_ctx; t += n) {
      size_t r = head_rows(s, a->layer, kvh, a->n_kv_heads, a->pos, d->valid_ctx, t, &n);
      tn_attn_tile_values(O, (size_t)hd, s->att + (size_t)h0 * a->max_seq + t,
                          (size_t)a->max_seq, a->kv_mul, s->value_cache + r * (size_t)hd + c0,
                          (size_t)hd, n, 16);
    }
  }
}

/* The grouped decode for a's step when it applies (see above); 0 when
 * attn_one_head must run per head instead. */
static int attn_decode_grouped(const AttnHeadArgs *a, int n_heads, ThreadPool *tp) {
  RunState *s = a->s;
  if (a->kv_mul < 2 || a->use_tiled || s->kv_type != KV_TYPE_F32 ||
      a->pos >= s->sw.window_size || !tn_attn_tile_ok(a->head_dim))
    return 0;
  const int valid_ctx = sw_valid_count(&s->sw, a->pos);
  if (valid_ctx < ATTN_DEC_MIN_CTX) return 0;
  AttnDecArgs d = { a, attn_window_start(valid_ctx, a->window), valid_ctx, 0, a->head_dim / 16 };
  d.key_items = (valid_ctx - d.t0 + ATTN_DEC_KEYS - 1) / ATTN_DEC_KEYS;
  threadpool_dispatch(tp, attn_dec_scores_task, &d, a->n_kv_heads * d.key_items);
  threadpool_dispatch(tp, attn_dec_softmax_task, &d, n_heads);
  threadpool_dispatch(tp, attn_dec_values_task, &d, a->n_kv_heads * d.col_items);
  return 1;
}

void attention_forward(RunState *s, const TransformerWeights *w,
                       const Config *cfg, const MoEConfig *mc,
                       int layer, int pos, ThreadPool *tp) {
  /* Phase 17.8: Route to MLA forward pass when has_mla=1.
   * This guard is a single pointer deref + int compare — branch predictor handles it
   * in 0-1 cycles for all non-MLA models (BitNet, Llama, Mixtral). */
  if (mc && mc->has_mla) {
    mla_attention_forward(s, w, cfg, mc, layer, pos, tp);
    return;
  }

  /* Qwen3.5/3.6 hybrid attention (Gated DeltaNet + Gated Attention) — a
   * third, mutually-exclusive attention family alongside MLA above. */
  if (mc && mc->has_linear_attn) {
    qwen35_attention_forward(s, w, cfg, mc, layer, pos, tp);
    return;
  }

  /* Qwen3-MoE attention (plain GQA + QK-norm) — a fourth, mutually-exclusive
   * family: independent head_dim like the two above, but no MLA compression
   * and no linear-attention layers, so it gets its own dedicated function
   * rather than being folded into the generic branch below (see
   * qwen3moe_attention.c's header comment for why). */
  if (mc && mc->has_qk_norm) {
    qwen3moe_attention_forward(s, w, cfg, mc, layer, pos, tp);
    return;
  }

  int dim = cfg->dim;
  int n_heads = cfg->n_heads;
  int n_kv_heads = cfg->n_kv_heads;
  int head_dim = config_head_dim(cfg);
  int kv_dim = config_kv_dim(cfg);
  int max_seq = s->max_seq_len;
  int kv_mul = n_heads / n_kv_heads; /* GQA multiplier */

  /* Map logical position to physical circular buffer slot */
  int mapped_pos = sw_map_position(&s->sw, pos);

  /* Step 1: RMSNorm (LayerNorm for StarCoder2) — normalize s->x into s->xb */
  int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
  transformer_norm(s->xb, s->x, w->rms_att_weight[layer],
                   w->att_norm_b ? w->att_norm_b[layer] : NULL, dim, cfg);
  if (t_step) {
      tn_step_timing_add(TN_STEP_4_PRE_ATTN_RMSNORM,
                         tn_step_timing_now_ns() - t_step);
  }

  /* Temp buffers for K and V (reuse RunState scratch buffers):
   * k_buf: kv_dim floats — xb2 is dim floats, kv_dim <= dim, safe
   * v_buf: kv_dim floats — hb2 is hidden_dim floats, >= kv_dim, safe */
  float *k_buf = s->xb2;
  float *v_buf = s->hb2;

  /* Step 2: Compute Q, K, V projections
   * Layer-level preq: quantise s->xb once, reuse for all three projections.
   * Saves 2 redundant quantisations per attention layer (3 calls → 1 quantise). */
  t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
  if (w->layers_are_ternary) {
    int8_t preq_buf[ATTN_PREQ_BUF_SIZE];
    TnPreqActivation preq;
    tn_preq_prepare(&preq, preq_buf, s->xb, dim);
    parallel_ternary_matmul_packed_preq(s->q,  s->xb, (const tn_u8 *)w->wq[layer], dim, dim,    w->sq[layer], &preq, tp);
    parallel_ternary_matmul_packed_preq(k_buf, s->xb, (const tn_u8 *)w->wk[layer], dim, kv_dim, w->sk[layer], &preq, tp);
    parallel_ternary_matmul_packed_preq(v_buf, s->xb, (const tn_u8 *)w->wv[layer], dim, kv_dim, w->sv[layer], &preq, tp);
  } else if (tn_is_q4k_family(w->wq_type[layer]) &&
             tn_is_q4k_family(w->wk_type[layer]) &&
             tn_is_q4k_family(w->wv_type[layer])) {
    /* All three read the same s->xb — quantize to Q8K once and reuse, same
     * layer-level-preq idea as the ternary branch above. Bug fixed 2026-07-31:
     * this branch previously called tn_dense_matmul_dispatch() three times,
     * each of which (via parallel_matmul_q4k) independently re-quantized
     * s->xb, despite the comment above already claiming the shared-quantize
     * optimization — it had only ever been wired up for the ternary path.
     * Extended 2026-07-31 to also cover WEIGHT_TYPE_Q4K_X8 (the repacked
     * multi-row-GEMV variant, matmul_q4k_x8.c) — both consume the same Q8K
     * activation format, so the shared-quantize win applies to either. */
    TnQ8KActBlock acts[ATTN_PREQ_BUF_SIZE / TN_Q8K_BLOCK];
    int n_blocks = dim / TN_Q8K_BLOCK;
    tn_quantize_q8k(acts, s->xb, n_blocks);
    tn_dense_matmul_dispatch_preq(s->q,  acts, w->wq[layer], w->wq_type[layer], dim, dim,    tp);
    tn_dense_matmul_dispatch_preq(k_buf, acts, w->wk[layer], w->wk_type[layer], dim, kv_dim, tp);
    tn_dense_matmul_dispatch_preq(v_buf, acts, w->wv[layer], w->wv_type[layer], dim, kv_dim, tp);
  } else if (tn_q8_0_shared_input(w->wq_type[layer], w->wk_type[layer], w->wv_type[layer]) &&
             tn_q8_0_multi((float *const[]){ s->q, k_buf, v_buf }, s->xb,
                           (const tn_i8 *const[]){ w->wq[layer], w->wk[layer], w->wv[layer] },
                           (const int[]){ dim, kv_dim, kv_dim }, 3, dim, w->wq_type[layer],
                           tp) == 0) {
    /* Q8_0 Q/K/V (2026-11-15): one dispatch, one quantization of s->xb */
  } else {
    tn_dense_matmul_dispatch(s->q,  s->xb, w->wq[layer], w->wq_type[layer], dim, dim,    tp);
    tn_dense_matmul_dispatch(k_buf, s->xb, w->wk[layer], w->wk_type[layer], dim, kv_dim, tp);
    tn_dense_matmul_dispatch(v_buf, s->xb, w->wv[layer], w->wv_type[layer], dim, kv_dim, tp);
  }

  /* Phase 19: LoRA correction on top of the base Q/K/V projections (one
   * call each, once here, regardless of which dispatch branch just ran --
   * see docs/ai/decision-log.md for why this is a no-op for every model
   * that doesn't set s->active_lora). Applied before QK-norm/RoPE below,
   * matching standard LoRA semantics: the adapter modifies the linear
   * projection's output, and any subsequent normalization/rotation acts on
   * the combined (base + LoRA) result, same as a real fine-tuned weight
   * would produce. */
  if (s->active_lora) {
    lora_apply(s->q,  s->xb, lora_mod(s->active_lora->q, layer), dim, dim,    tp);
    lora_apply(k_buf, s->xb, lora_mod(s->active_lora->k, layer), dim, kv_dim, tp);
    lora_apply(v_buf, s->xb, lora_mod(s->active_lora->v, layer), dim, kv_dim, tp);
  }

  /* Q/K/V biases (Qwen2/2.5), after any LoRA delta, before QK-norm/RoPE. */
  attn_add_bias(s->q,  w->bq ? w->bq[layer] : NULL, dim);
  attn_add_bias(k_buf, w->bk ? w->bk[layer] : NULL, kv_dim);
  attn_add_bias(v_buf, w->bv ? w->bv[layer] : NULL, kv_dim);

  /* Step 2b: Qwen3 (dense) per-head QK-norm — RMSNorm applied to each Q/K
   * head individually, before RoPE. Absent (NULL) for architectures without
   * it (Llama/Mistral/Gemma/Phi); a no-op branch for those models. */
  if (w->q35_attn_q_norm && w->q35_attn_q_norm[layer]) {
    for (int h = 0; h < n_heads; h++) {
      float *q_h = s->q + (size_t)h * head_dim;
      tn_rmsnorm(q_h, q_h, w->q35_attn_q_norm[layer], head_dim, cfg->rms_norm_eps);
    }
    for (int kh = 0; kh < n_kv_heads; kh++) {
      float *k_h = k_buf + (size_t)kh * head_dim;
      tn_rmsnorm(k_h, k_h, w->q35_attn_k_norm[layer], head_dim, cfg->rms_norm_eps);
    }
  }
  if (t_step) {
      tn_step_timing_add(TN_STEP_5_Q_PROJECTION,
                         tn_step_timing_now_ns() - t_step);
  }

  /* Step 3: Apply RoPE to Q and K with full YaRN if configured */
  t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
  {
    float corr[2] = {0.0f, 0.0f};
    float freq_scale  = cfg->rope_freq_scale;
    float ext_factor  = cfg->rope_yarn_ext_factor;
    float attn_factor = cfg->rope_yarn_attn_factor;
    if (ext_factor != 0.0f) {
        /* Compute per-dimension YaRN blend boundaries */
        static const float M_PI_F = 3.14159265358979323846f;
        float log_base = logf(cfg->rope_theta);
        float start = floorf((float)head_dim * logf((float)cfg->rope_orig_ctx_len
                             / (cfg->rope_yarn_beta_fast * 2.0f * M_PI_F)) / (2.0f * log_base));
        float end   = ceilf ((float)head_dim * logf((float)cfg->rope_orig_ctx_len
                             / (cfg->rope_yarn_beta_slow * 2.0f * M_PI_F)) / (2.0f * log_base));
        corr[0] = start < 0.0f ? 0.0f : (start > (float)(head_dim-1) ? (float)(head_dim-1) : start);
        corr[1] = end   < 0.0f ? 0.0f : (end   > (float)(head_dim-1) ? (float)(head_dim-1) : end  );
    }
    apply_rope_ex(s->q, k_buf, s->rope_freq, head_dim, pos, n_heads, n_kv_heads,
                  freq_scale, ext_factor, attn_factor, corr, cfg->rope_layout);
  }
  if (t_step) {
      tn_step_timing_add(TN_STEP_9_YARN_ROPE,
                         tn_step_timing_now_ns() - t_step);
  }

  /* Step 4: Store K and V into the transposed KV cache at
   * [layer][kv_head][mapped_pos][:]. */
  t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
  for (int kv_h = 0; kv_h < n_kv_heads; kv_h++) {
    size_t row = kv_row(s, layer, kv_h, mapped_pos, n_kv_heads);
    if (s->kv_type != KV_TYPE_F32) {
      kvq_store((KVCacheType)s->kv_type, kvq_k(s, row), kvq_ks(s, row), &k_buf[kv_h * head_dim], head_dim);
      kvq_store((KVCacheType)s->kv_type, kvq_v(s, row), kvq_vs(s, row), &v_buf[kv_h * head_dim], head_dim);
    } else {
      kv_store_row(&s->key_cache[row * head_dim],   &k_buf[kv_h * head_dim], head_dim);
      kv_store_row(&s->value_cache[row * head_dim], &v_buf[kv_h * head_dim], head_dim);
    }
  }

  /* Advance the sliding window write head */
  sw_advance(&s->sw);
  if (t_step) {
      tn_step_timing_add(TN_STEP_10_KV_CACHE_WRITE,
                         tn_step_timing_now_ns() - t_step);
  }

  /* Step 5: Compute attention for each query head */
  float inv_sqrt_head_dim = 1.0f / sqrtf((float)head_dim);

  t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
  {
    AttnHeadArgs ha = { s, layer, pos, head_dim, kv_mul, n_kv_heads, max_seq,
                        inv_sqrt_head_dim, attn_kernel_get() == ATTN_KERNEL_TILED,
                        attn_tile_get(),
                        config_layer_is_swa(cfg, layer) ? cfg->swa_window : 0 };
    /* Phase 27: heads are independent (own score row in s->att, own output
     * slice of s->xb) — spread them over the pool once the context is long
     * enough for the dispatch to pay off (--attn-parallel-min-ctx). */
    int valid_ctx = sw_valid_count(&s->sw, pos);
    int min_ctx = attn_parallel_min_ctx_get();
    if (tp && n_heads > 1 && min_ctx > 0 && valid_ctx >= min_ctx) {
      if (!attn_decode_grouped(&ha, n_heads, tp))
        threadpool_dispatch(tp, attn_heads_task, &ha, n_heads);
    } else {
      attn_heads_task(&ha, 0, 0, n_heads);
    }
  }
  if (t_step) {
      tn_step_timing_add(TN_STEP_11_ATTN_SCORE,
                         tn_step_timing_now_ns() - t_step);
  }

  /* Step 6: Apply attn_sub_norm (BitNet) if present */
  t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
  if (w->rms_attn_sub_norm && w->rms_attn_sub_norm[layer]) {
    tn_rmsnorm(s->xb, s->xb, w->rms_attn_sub_norm[layer], dim, cfg->rms_norm_eps);
  }

  /* Step 7: Output projection — s->xb (concatenated head outputs) → s->xb2 */
  if (w->layers_are_ternary) {
    parallel_ternary_matmul_packed(s->xb2, s->xb, (const tn_u8 *)w->wo[layer], dim, dim, w->so[layer], tp);
  } else {
    tn_dense_matmul_dispatch(s->xb2, s->xb, w->wo[layer], w->wo_type[layer], dim, dim, tp);
  }
  /* Phase 19: LoRA correction on the output projection (see the Q/K/V
   * comment above for the general convention). */
  if (s->active_lora) {
    lora_apply(s->xb2, s->xb, lora_mod(s->active_lora->o, layer), dim, dim, tp);
  }
  attn_add_bias(s->xb2, w->bo ? w->bo[layer] : NULL, dim);   /* StarCoder2 */


  /* Step 8: Residual connection — s->x += s->xb2 */
  tn_vec_add(s->x, s->x, s->xb2, dim);
  if (t_step) {
      tn_step_timing_add(TN_STEP_12_POST_ATTN,
                         tn_step_timing_now_ns() - t_step);
  }
}

/* ── Phase 18 (speculative decoding): batched multi-token attention ────────
 *
 * Restructures the generic dense/GQA path above into two phases, mirroring
 * the single-token version step-for-step but batched:
 *   WRITE phase (per token k, independent across k): rmsnorm, Q/K/V
 *     projection (one batched matmul call across all n_tokens, not a
 *     per-token loop -- this is what saves RAM bandwidth), optional QK-norm,
 *     RoPE at position pos+k, KV cache store at sw_map_position(pos+k).
 *   READ phase (per token k, NOT batched across k): causal attention scan
 *     over sw_valid_count(pos+k) keys. This step has no weight matrix to
 *     amortize (the KV cache is small and already resident), and each
 *     token's causal window has a different length, so a plain loop over k
 *     reusing s->att is correct and simple -- matches the design plan.
 *
 * Two phases can be fully separated (not interleaved token-by-token) because
 * sw_map_position()/sw_valid_count() are pure functions of the logical
 * position argument alone (see src/kv_cache/sliding_window.c -- they never
 * read sw->write_head/sw->wrapped, only sw_advance() mutates those and
 * nothing reads the mutation back). So the read phase for token k, run
 * after every token's write phase has completed, still sees exactly the
 * causal window it should: real prior history plus the earlier same-batch
 * positions 0..k-1 (already written to the KV cache by the write phase).
 *
 * Q/K/V/O projections: ternary weights get the real batched kernel
 * (tn_ternary_matmul_packed_batch); F16 weights get the real batched kernel
 * via tn_dense_matmul_dispatch_batch(); every other format (Q4_K, Q4_K_X8,
 * Q2_0, F32) falls back to n_tokens sequential single-token calls inside
 * that same dispatch helper -- correct, documented, not the full bandwidth
 * win (Phase 18-B follow-up). The layer-level preq (shared Q8K
 * quantisation across Q/K/V) optimisation used by the single-token path is
 * intentionally not replicated here -- a real perf refinement, not a
 * correctness concern, left for Phase 18-B alongside the Q4_K/Q2_0/F32
 * batched kernels themselves. */
/* One head of the batched read phase for every row (see the call site in
 * attention_forward_rows). */
typedef struct {
  RunState *const *states;
  const int *pos_arr;
  SpecBatchScratch *sb;
  int layer, n_tokens, dim, head_dim, kv_mul, n_kv_heads;
  float inv_sqrt_head_dim;
  int window;   /* as AttnHeadArgs.window */
} RowsHeadArgs;

static void rows_one_head(const RowsHeadArgs *a, int h) {
  const int head_dim = a->head_dim, layer = a->layer, n_kv_heads = a->n_kv_heads;
  const int kv_h = h / a->kv_mul;
  for (int k = 0; k < a->n_tokens; k++) {
    RunState *s = a->states[k];
    int max_seq = s->max_seq_len;
    int tok_pos = a->pos_arr[k];
    const float *q_head = a->sb->q + (size_t)k * a->dim + h * head_dim;
    float *out_head = a->sb->xb + (size_t)k * a->dim + h * head_dim;
    int valid_ctx = sw_valid_count(&s->sw, tok_pos);
    const int t0 = attn_window_start(valid_ctx, a->window);
    float *att_scores = s->att + h * max_seq;

    for (int t = t0, n; t < valid_ctx; t += n) {
      size_t r = head_rows(s, layer, kv_h, n_kv_heads, tok_pos, valid_ctx, t, &n);
      head_scores(s, q_head, r, n, head_dim, a->inv_sqrt_head_dim, att_scores + t);
    }
    tn_softmax(att_scores + t0, valid_ctx - t0);

    memset(out_head, 0, head_dim * sizeof(float));
    for (int t = t0, n; t < valid_ctx; t += n) {
      size_t r = head_rows(s, layer, kv_h, n_kv_heads, tok_pos, valid_ctx, t, &n);
      head_values(s, out_head, att_scores + t, r, n, head_dim);
    }
  }
}

static void rows_heads_task(void *arg, int thread_id, int start, int end) {
  (void)thread_id;
  for (int h = start; h < end; h++) rows_one_head((const RowsHeadArgs *)arg, h);
}

/* ── Tiled read phase (2026-12-02, ROADMAP 3.2) ─────────────────────────────
 *
 * rows_one_head reads a head's whole K and V once per row, so a prompt
 * chunk of n rows at context c reads n * c rows of each, and every score is
 * a separate reduction: at 4096 tokens attention was 67% of a SmolLM2-1.7B
 * prefill on a Xeon. Here an item is one block of consecutive rows of one
 * sequence (a prompt chunk) and one KV group, or one head when the groups
 * are too few for the pool, and it runs the block's query vectors (rows x
 * heads) through math/attn_tile.h: sixteen keys' scores reduced at once,
 * and the values summed in registers across keys.
 *
 * Every result keeps rows_one_head's bits: the tiles give each score
 * tn_vec_dot()'s bits and each output the same tn_vec_saxpy() calls in key
 * order (attn_tile.h); each row gets the same tn_softmax over its own
 * valid_ctx scores. Scores a row cannot see (keys past its position, within
 * the block) are computed and never read.
 *
 * Used when the tiles run (AVX-512 or AVX2, head_dim a multiple of 16), the
 * step's KV is F32 and no row's window has wrapped; else rows_one_head runs. */

/* Query vectors per item. An item reads its KV head's K and V once for all
 * its queries and writes, softmaxes and reads back a score row per query,
 * so more queries share the K and V reads but spill more scores out of L2.
 * At 4k to 32k tokens the best block on a Xeon 8488C held 13 rows of a
 * 7-head group, about 96 queries, whatever the context (2026-12-05,
 * Qwen2.5-7B, 8 threads; a 512 KiB score budget gave 1 row at 16k). A
 * thread's scratch for its block (scores, Q and O) stays under
 * ROWS_TILE_THREAD_MAX bytes and the pool's under ROWS_TILE_POOL_MAX, but
 * holds at least one row of the group: at 32k tokens 128 MiB leaves 8
 * threads their 13-row blocks and 192 threads blocks of one row, as the
 * 512 KiB budget gave (review w8-cpuk-5: a per-thread cap alone kept
 * 1.4 GiB at 192 threads). The scratch is kept for the dispatching
 * thread's life and lies outside the KV budget (kv_strategy.c). */
#define ROWS_TILE_QUERIES     96
#define ROWS_TILE_THREAD_MAX  ((size_t)16 * 1024 * 1024)
#define ROWS_TILE_POOL_MAX    ((size_t)128 * 1024 * 1024)
#define ROWS_TILE_MAX_ROWS    64

typedef struct {
  const RowsHeadArgs *ra;
  const int *blk_k0, *blk_n;   /* block b: rows blk_k0[b] .. + blk_n[b] - 1 */
  int n_blocks;
  int group, n_units;          /* query heads per item (kv_mul or 1), n_heads / group */
  float *scratch;              /* per thread: scores [nq_max][ld], Q and O [nq_max][head_dim] */
  size_t ld, per_thread, q_off, o_off;
} RowsTileArgs;

static void rows_tile_item(const RowsTileArgs *a, int thread_id, int item) {
  const RowsHeadArgs *ra = a->ra;
  const int hd = ra->head_dim, g_n = a->group, n_kv = ra->n_kv_heads, dim = ra->dim;
  /* Items go unit by unit, so a thread's run of items reuses one unit's K
   * and V from its L2 (as rows_one_head does) instead of fetching another
   * head's for every block. */
  const int b = item % a->n_blocks, h0 = (item / a->n_blocks) * g_n;
  const int kvh = h0 / ra->kv_mul;
  const int k0 = a->blk_k0[b], nr = a->blk_n[b], nq = nr * g_n;
  RunState *s = ra->states[k0];
  const int p0 = ra->pos_arr[k0];
  const size_t ld = a->ld;
  float *S = a->scratch + (size_t)thread_id * a->per_thread;
  float *Q = S + a->q_off, *O = S + a->o_off;

  /* Step 1: the block's query vectors in a row, q = row * group + head. */
  for (int j = 0; j < nr; j++)
    memcpy(Q + (size_t)j * g_n * hd, ra->sb->q + (size_t)(k0 + j) * dim + (size_t)h0 * hd,
           (size_t)g_n * hd * sizeof(float));

  /* Step 2: every vector's scores against the keys of the block's last
   * row, one run of consecutive cache rows at a time; softmax over each
   * row's own keys. */
  const int vmax = p0 + nr;
  for (int t = 0, n; t < vmax; t += n) {
    size_t r = head_rows(s, ra->layer, kvh, n_kv, vmax - 1, vmax, t, &n);
    tn_attn_tile_scores(S + t, ld, Q, nq, s->key_cache + r * (size_t)hd, n, hd,
                        ra->inv_sqrt_head_dim);
  }
  for (int q = 0; q < nq; q++) tn_softmax(S + (size_t)q * ld, p0 + q / g_n + 1);

  /* Step 3: the outputs, in O then copied out. Keys up to p0 every vector
   * sees; past it, row j sees keys up to p0 + j, which it takes one at a
   * time (as tn_vec_saxpy would) after the shared part. */
  memset(O, 0, (size_t)nq * hd * sizeof(float));
  for (int t = 0, n; t <= p0; t += n) {
    size_t r = head_rows(s, ra->layer, kvh, n_kv, vmax - 1, vmax, t, &n);
    if (n > p0 + 1 - t) n = p0 + 1 - t;
    tn_attn_tile_values(O, (size_t)hd, S + t, ld, nq, s->value_cache + r * (size_t)hd,
                        (size_t)hd, n, hd);
  }
  for (int t = p0 + 1, n; t < vmax; t += n) {
    size_t r = head_rows(s, ra->layer, kvh, n_kv, vmax - 1, vmax, t, &n);
    for (int i = 0; i < n; i++)
      for (int q = (t + i - p0) * g_n; q < nq; q++)
        tn_vec_saxpy(O + (size_t)q * hd, S[(size_t)q * ld + t + i],
                     s->value_cache + (r + (size_t)i) * hd, hd);
  }
  for (int j = 0; j < nr; j++)
    memcpy(ra->sb->xb + (size_t)(k0 + j) * dim + (size_t)h0 * hd, O + (size_t)j * g_n * hd,
           (size_t)g_n * hd * sizeof(float));
}

static void rows_tile_task(void *arg, int thread_id, int start, int end) {
  for (int i = start; i < end; i++) rows_tile_item((const RowsTileArgs *)arg, thread_id, i);
}

/* Most rows per block: ROWS_TILE_QUERIES query vectors (group a row),
 * the block's scratch (ld score floats and 2 head_dim floats a query)
 * within ROWS_TILE_THREAD_MAX and the pool's share of ROWS_TILE_POOL_MAX,
 * at least 1 and at most ROWS_TILE_MAX_ROWS. */
static int rows_tile_block_rows(size_t ld, int hd, int group, int threads) {
  size_t room = ROWS_TILE_POOL_MAX / (size_t)threads;
  if (room > ROWS_TILE_THREAD_MAX) room = ROWS_TILE_THREAD_MAX;
  int rb = ROWS_TILE_QUERIES / group;
  const size_t cap = room / ((ld + 2 * (size_t)hd) * sizeof(float) * (size_t)group);
  if ((size_t)rb > cap) rb = (int)cap;
  if (rb < 1) rb = 1;
  return rb > ROWS_TILE_MAX_ROWS ? ROWS_TILE_MAX_ROWS : rb;
}

/* Rows per block for a step of n_rows rows whose blocks each make `units`
 * items (KV groups or heads) on `threads` threads, at most rb: the fewest
 * blocks whose items fill the pool evenly (a multiple of the thread count,
 * two or more a thread), so no thread waits on a last short round; else
 * the fewest that give two items a thread; else the most blocks of
 * min_rows rows or more (rb itself when rb is under min_rows).
 * SmolLM2-135M (3 KV heads) at 4096
 * tokens and 8 threads: 4 blocks (12 items) took 0.20 s a 128-row chunk, 8
 * blocks (24 items) 0.16 s (2026-12-05). With no even split, returning rb
 * left Qwen2.5-7B 56 items for 192 threads and its chunk 12-23% slower
 * than master (review w8-cpuk-5). */
static int rows_tile_even(int n_rows, int rb, int units, int threads, int min_rows) {
  int r = rb, fill = 0;
  for (int nb = (n_rows + rb - 1) / rb; nb <= n_rows / min_rows; nb++) {
    r = (n_rows + nb - 1) / nb;
    const long long items = (long long)((n_rows + r - 1) / r) * units;
    if (items >= 2LL * threads && items % threads == 0) return r;
    if (!fill && items >= 2LL * threads) fill = r;
  }
  return fill ? fill : r;
}

int attention_tile_rows(size_t ld, int hd, int group, int n_heads, int n_rows, int threads) {
  const int rb = rows_tile_block_rows(ld, hd, group, threads);
  /* A head an item keeps blocks of 8 rows or more. A whole group an item
   * may go down to one row: it still reads K and V once for the group's
   * heads, where falling back to a head an item reads them once a head.
   * With an 8-row floor on both, Qwen2.5-7B at 8k tokens and 96 threads
   * fell back to a head an item and its chunk ran 10% slower than master
   * (review w8-cpuk-5b, F5). */
  const int min_rows = group > 1 ? 1 : 8;
  return threads > 1 ? rows_tile_even(n_rows, rb, n_heads / group, threads, min_rows) : rb;
}

/* Splits ra's rows into blocks of at most rb consecutive rows of one
 * sequence at consecutive positions, each run of such rows into blocks of
 * near-equal size (so a pool's items come out even): block b starts at row
 * blk[b] and holds blk[n_tokens + b] rows. Returns the number of blocks. */
static int rows_tile_blocks(const RowsHeadArgs *ra, int rb, int *blk) {
  const int n_tokens = ra->n_tokens;
  int nb = 0;
  for (int k = 0; k < n_tokens; ) {
    int run = 1;
    while (k + run < n_tokens && ra->states[k + run] == ra->states[k] &&
           ra->pos_arr[k + run] == ra->pos_arr[k] + run)
      run++;
    const int parts = (run + rb - 1) / rb;
    for (int p = 0; p < parts; p++) {
      const int a = (int)((long long)run * p / parts), b = (int)((long long)run * (p + 1) / parts);
      blk[nb] = k + a;
      blk[n_tokens + nb] = b - a;
      nb++;
    }
    k += run;
  }
  return nb;
}

/* The tiled read phase for ra's rows when it applies (F32 KV, no wrapped
 * cache, no row past the layer's sliding window: the tiles read every key
 * from position 0); 0 when rows_one_head must run instead (that, or no
 * memory for the scratch). */
static int rows_read_tiled(const RowsHeadArgs *ra, ThreadPool *tp, int pooled) {
  static TN_THREAD_LOCAL TnThreadBuf s_blk, s_scr;
  const int n_tokens = ra->n_tokens, hd = ra->head_dim;
  if (!tn_attn_tile_ok(hd)) return 0;
  int vmax = 1;
  for (int k = 0; k < n_tokens; k++) {
    const RunState *s = ra->states[k];
    if (s->kv_type != KV_TYPE_F32 || ra->pos_arr[k] >= s->sw.window_size) return 0;
    if (ra->window > 0 && ra->pos_arr[k] + 1 > ra->window) return 0;
    if (ra->pos_arr[k] + 1 > vmax) vmax = ra->pos_arr[k] + 1;
  }
  /* A whole KV group per item reads each K and V row once for all its
   * heads; with too few items for the pool (a few KV heads and short
   * blocks) one head per item instead. */
  const int threads = pooled ? tp->num_threads : 1;
  /* Score rows a whole number of cache lines apart, an odd number of them,
   * so the block's rows do not crowd a few cache sets. */
  size_t ld = ((size_t)vmax + 15) & ~(size_t)15;
  if ((ld / 16) % 2 == 0) ld += 16;
  int *blk = (int *)tn_thread_buf(&s_blk, 2 * (size_t)n_tokens * sizeof(int));
  if (!blk) return 0;
  int group = ra->kv_mul, rb = 1, nb = 0;
  for (int pass = 0; pass < 2; pass++) {
    rb = attention_tile_rows(ld, hd, group, ra->n_kv_heads * ra->kv_mul, n_tokens, threads);
    nb = rows_tile_blocks(ra, rb, blk);
    if (group == 1 || (long long)nb * ra->n_kv_heads >= 2LL * threads) break;
    group = 1;
  }
  const size_t nq_max = (size_t)rb * (size_t)group;
  RowsTileArgs ta = { ra, blk, blk + n_tokens, nb, group, ra->n_kv_heads * ra->kv_mul / group,
                      NULL, ld, 0, nq_max * ld, nq_max * (ld + (size_t)hd) };
  ta.per_thread = ta.o_off + nq_max * (size_t)hd;
  ta.scratch = (float *)tn_thread_buf(&s_scr, (size_t)threads * ta.per_thread * sizeof(float));
  if (!ta.scratch) return 0;
  /* With units enough for the pool, a unit's blocks are one chunk; else
   * one contiguous run of items per thread. */
  const int items = nb * ta.n_units;
  const int chunk = ta.n_units >= 2 * threads ? nb : (items + threads - 1) / threads;
  if (pooled) threadpool_dispatch_chunked(tp, rows_tile_task, &ta, items, chunk);
  else rows_tile_task(&ta, 0, 0, items);
  return 1;
}

/* Generic dense/GQA batched attention over n_tokens rows whose K/V live in
 * states[k] at position pos_arr[k] (Phase 23, 2026-10-19). One sequence's
 * consecutive tokens (speculative verify) and one token from each of several
 * sequences (continuous batching) are the same computation: weight matmuls
 * batched over all rows, KV writes then reads per row in its own cache. Each
 * row's LoRA adapter is sb->row_lora[k]. */
/* The write phase's per-row steps over the pool (row 4-20's prefill
 * stream, P-2): each row's work reads and writes only that row's q, k and v
 * and its own KV cache rows, so the split leaves every row's floats as a
 * lone row's. */
typedef struct {
  RunState *const *states;
  const int *pos_arr;
  SpecBatchScratch *sb;
  const TransformerWeights *w;
  const Config *cfg;
  float *k_buf_all, *v_buf_all;
  int layer, dim, kv_dim, n_heads, n_kv_heads, head_dim;
} RowsWriteArgs;

/* Rows [start, end): the q and k biases, QK-norm and RoPE at the row's
 * position. */
static void rows_qk_task(void *arg, int thread_id, int start, int end) {
  (void)thread_id;
  const RowsWriteArgs *a = (const RowsWriteArgs *)arg;
  RunState *const *states = a->states;
  const int *pos_arr = a->pos_arr;
  SpecBatchScratch *sb = a->sb;
  const TransformerWeights *w = a->w;
  const Config *cfg = a->cfg;
  float *k_buf_all = a->k_buf_all, *v_buf_all = a->v_buf_all;
  const int layer = a->layer, dim = a->dim, kv_dim = a->kv_dim, n_heads = a->n_heads;
  const int n_kv_heads = a->n_kv_heads, head_dim = a->head_dim;
  for (int k = start; k < end; k++) {
    float *q_k = sb->q + (size_t)k * dim;
    float *kbuf_k = k_buf_all + (size_t)k * kv_dim;
    attn_add_bias(q_k,    w->bq ? w->bq[layer] : NULL, dim);
    attn_add_bias(kbuf_k, w->bk ? w->bk[layer] : NULL, kv_dim);
    attn_add_bias(v_buf_all + (size_t)k * kv_dim, w->bv ? w->bv[layer] : NULL, kv_dim);

    /* Optional per-head QK-norm (Qwen3 dense), same as the single-token path */
    if (w->q35_attn_q_norm && w->q35_attn_q_norm[layer]) {
      for (int h = 0; h < n_heads; h++) {
        float *q_h = q_k + (size_t)h * head_dim;
        tn_rmsnorm(q_h, q_h, w->q35_attn_q_norm[layer], head_dim, cfg->rms_norm_eps);
      }
      for (int kh = 0; kh < n_kv_heads; kh++) {
        float *k_h = kbuf_k + (size_t)kh * head_dim;
        tn_rmsnorm(k_h, k_h, w->q35_attn_k_norm[layer], head_dim, cfg->rms_norm_eps);
      }
    }

    /* RoPE at this token's own position */
    int tok_pos = pos_arr[k];
    float corr[2] = {0.0f, 0.0f};
    float freq_scale  = cfg->rope_freq_scale;
    float ext_factor  = cfg->rope_yarn_ext_factor;
    float attn_factor = cfg->rope_yarn_attn_factor;
    if (ext_factor != 0.0f) {
      static const float M_PI_F = 3.14159265358979323846f;
      float log_base = logf(cfg->rope_theta);
      float start = floorf((float)head_dim * logf((float)cfg->rope_orig_ctx_len
                           / (cfg->rope_yarn_beta_fast * 2.0f * M_PI_F)) / (2.0f * log_base));
      float end   = ceilf ((float)head_dim * logf((float)cfg->rope_orig_ctx_len
                           / (cfg->rope_yarn_beta_slow * 2.0f * M_PI_F)) / (2.0f * log_base));
      corr[0] = start < 0.0f ? 0.0f : (start > (float)(head_dim-1) ? (float)(head_dim-1) : start);
      corr[1] = end   < 0.0f ? 0.0f : (end   > (float)(head_dim-1) ? (float)(head_dim-1) : end  );
    }
    apply_rope_ex(q_k, kbuf_k, states[k]->rope_freq, head_dim, tok_pos, n_heads, n_kv_heads,
                  freq_scale, ext_factor, attn_factor, corr, cfg->rope_layout);
  }
}

/* Rows [start, end): k and v into the row's KV cache rows. */
static void rows_kv_store_task(void *arg, int thread_id, int start, int end) {
  (void)thread_id;
  const RowsWriteArgs *a = (const RowsWriteArgs *)arg;
  RunState *const *states = a->states;
  const int *pos_arr = a->pos_arr;
  float *k_buf_all = a->k_buf_all, *v_buf_all = a->v_buf_all;
  const int layer = a->layer, kv_dim = a->kv_dim, n_kv_heads = a->n_kv_heads;
  const int head_dim = a->head_dim;
  for (int k = start; k < end; k++) {
    RunState *s = states[k];
    int tok_pos = pos_arr[k];
    float *kbuf_k = k_buf_all + (size_t)k * kv_dim;
    float *v_k = v_buf_all + (size_t)k * kv_dim;
    int mapped_pos = sw_map_position(&s->sw, tok_pos);
    for (int kv_h = 0; kv_h < n_kv_heads; kv_h++) {
      size_t row = kv_row(s, layer, kv_h, mapped_pos, n_kv_heads);
      if (s->kv_type != KV_TYPE_F32) {
        kvq_store((KVCacheType)s->kv_type, kvq_k(s, row), kvq_ks(s, row),
                  &kbuf_k[kv_h * head_dim], head_dim);
        kvq_store((KVCacheType)s->kv_type, kvq_v(s, row), kvq_vs(s, row),
                  &v_k[kv_h * head_dim], head_dim);
      } else {
        kv_store_row(&s->key_cache[row * head_dim],   &kbuf_k[kv_h * head_dim], head_dim);
        kv_store_row(&s->value_cache[row * head_dim], &v_k[kv_h * head_dim], head_dim);
      }
    }
  }
}

/* Whether the rows' KV stores may run in any order: every row is one
 * state's (one sequence's prefill chunk) at rising positions inside its
 * window, so each writes a cache row no other row writes. Rows of several
 * states keep the serial store: two states can share cache blocks. */
static int rows_kv_disjoint(RunState *const *states, const int *pos_arr, int n_tokens) {
  for (int k = 0; k < n_tokens; k++) {
    if (states[k] != states[0] || pos_arr[k] >= states[k]->sw.window_size) return 0;
    if (k > 0 && pos_arr[k] <= pos_arr[k - 1]) return 0;
  }
  return 1;
}

static TernaryError attention_forward_rows(RunState *const *states, const int *pos_arr,
                                           SpecBatchScratch *sb,
                                           const TransformerWeights *w, const Config *cfg,
                                           int layer, int n_tokens, ThreadPool *tp) {
  int dim = cfg->dim;
  int n_heads = cfg->n_heads;
  int n_kv_heads = cfg->n_kv_heads;
  int head_dim = config_head_dim(cfg);
  int kv_dim = config_kv_dim(cfg);
  int kv_mul = n_heads / n_kv_heads;

  /* k_buf/v_buf: reuse sb->xb2/sb->hb2 exactly like the single-token path
   * reuses s->xb2/s->hb2 (kv_dim <= dim <= width(xb2), kv_dim <= hidden_dim
   * <= width(hb2)). */
  float *k_buf_all = sb->xb2;
  float *v_buf_all = sb->hb2;

  /* ── Write phase ── */

  /* Whole-batch-call step-timing granularity (Stage 5.5): one bracket per
   * architectural step spanning all n_tokens in this call, mirroring
   * attention_forward()'s single-token step IDs so the two can be compared
   * directly -- not per-token instrumentation (that would defeat the point
   * of batching). */
  int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;

  /* rmsnorm is per-row (each token normalizes against its own mean square):
   * the rows split over the pool, each with a lone row's floats. */
  transformer_norm_rows(sb->xb, sb->x, w->rms_att_weight[layer],
                        w->att_norm_b ? w->att_norm_b[layer] : NULL, dim, n_tokens, cfg, tp);
  if (t_step) {
      tn_step_timing_add(TN_STEP_4_PRE_ATTN_RMSNORM,
                         tn_step_timing_now_ns() - t_step);
  }

  t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
  if (w->layers_are_ternary) {
    tn_ternary_matmul_packed_batch(sb->q, sb->xb, (const tn_u8 *)w->wq[layer],
                                    dim, dim, w->sq[layer], n_tokens, tp);
    tn_ternary_matmul_packed_batch(k_buf_all, sb->xb, (const tn_u8 *)w->wk[layer],
                                    dim, kv_dim, w->sk[layer], n_tokens, tp);
    tn_ternary_matmul_packed_batch(v_buf_all, sb->xb, (const tn_u8 *)w->wv[layer],
                                    dim, kv_dim, w->sv[layer], n_tokens, tp);
  } else {
    tn_dense_matmul_dispatch_batch(sb->q, sb->xb, w->wq[layer], w->wq_type[layer],
                                    dim, dim, n_tokens, tp);
    tn_dense_matmul_dispatch_batch(k_buf_all, sb->xb, w->wk[layer], w->wk_type[layer],
                                    dim, kv_dim, n_tokens, tp);
    tn_dense_matmul_dispatch_batch(v_buf_all, sb->xb, w->wv[layer], w->wv_type[layer],
                                    dim, kv_dim, n_tokens, tp);
  }
  /* Phase 19: same LoRA deltas as the single-token path, each row its own adapter. */
  if (sb->any_lora) {
    lora_apply_rows(sb->q,     sb->xb, sb->row_lora, LORA_TARGET_Q, layer, dim, dim,    n_tokens, tp);
    lora_apply_rows(k_buf_all, sb->xb, sb->row_lora, LORA_TARGET_K, layer, dim, kv_dim, n_tokens, tp);
    lora_apply_rows(v_buf_all, sb->xb, sb->row_lora, LORA_TARGET_V, layer, dim, kv_dim, n_tokens, tp);
  }
  if (t_step) {
      tn_step_timing_add(TN_STEP_5_Q_PROJECTION,
                         tn_step_timing_now_ns() - t_step);
  }

  /* Per-head QK-norm + RoPE, per token -- bracketed together as step 9
   * (mirrors the single-token path, where QK-norm is folded into the same
   * step-5 bracket as the projections but RoPE is its own step; here the
   * projections already closed their own bracket above, so QK-norm's small
   * remaining cost is grouped with RoPE instead of reopening step 5). */
  t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
  RowsWriteArgs wa = { states, pos_arr, sb, w, cfg, k_buf_all, v_buf_all, layer, dim, kv_dim,
                       n_heads, n_kv_heads, head_dim };
  if (tn_act_rows_pooled(tp, dim, n_tokens))
    threadpool_dispatch_chunked(tp, rows_qk_task, &wa, n_tokens, 0);
  else
    rows_qk_task(&wa, 0, 0, n_tokens);
  if (t_step) {
      tn_step_timing_add(TN_STEP_9_YARN_ROPE,
                         tn_step_timing_now_ns() - t_step);
  }

  /* KV cache store, per token */
  t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
  if (tn_act_rows_pooled(tp, kv_dim, n_tokens) && rows_kv_disjoint(states, pos_arr, n_tokens))
    threadpool_dispatch_chunked(tp, rows_kv_store_task, &wa, n_tokens, 0);
  else
    rows_kv_store_task(&wa, 0, 0, n_tokens);
  for (int k = 0; k < n_tokens; k++) {
    RunState *s = states[k];
    sw_advance(&s->sw); /* kept for parity with the single-token path; see
                          * the function's header comment on why read-phase
                          * correctness does not depend on this call. */
  }
  if (t_step) {
      tn_step_timing_add(TN_STEP_10_KV_CACHE_WRITE,
                         tn_step_timing_now_ns() - t_step);
  }

  /* ── Read phase ── */
  t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
  {
    /* 2026-10-22 (Phase 23 batched decode): spread heads over the pool like
     * the single-token path. A head owns its own s->att row and its slice of
     * every row's output, and walks the rows in order, so rows that share a
     * state (a prefill chunk) never touch the same score row at once. */
    RowsHeadArgs ra = { states, pos_arr, sb, layer, n_tokens, dim, head_dim, kv_mul,
                        n_kv_heads, 1.0f / sqrtf((float)head_dim),
                        config_layer_is_swa(cfg, layer) ? cfg->swa_window : 0 };
    int work = 0;
    for (int k = 0; k < n_tokens; k++) work += sw_valid_count(&states[k]->sw, pos_arr[k]);
    int min_ctx = attn_parallel_min_ctx_get();
    const int pooled = tp && n_heads > 1 && min_ctx > 0 && work >= min_ctx;
    if (rows_read_tiled(&ra, tp, pooled)) {
      /* done */
    } else if (pooled) {
      threadpool_dispatch(tp, rows_heads_task, &ra, n_heads);
    } else {
      rows_heads_task(&ra, 0, 0, n_heads);
    }
  }
  if (t_step) {
      tn_step_timing_add(TN_STEP_11_ATTN_SCORE,
                         tn_step_timing_now_ns() - t_step);
  }

  t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
  /* attn_sub_norm (BitNet) — per token, elementwise-independent stats per row */
  if (w->rms_attn_sub_norm && w->rms_attn_sub_norm[layer]) {
    for (int k = 0; k < n_tokens; k++) {
      float *xb_k = sb->xb + (size_t)k * dim;
      tn_rmsnorm(xb_k, xb_k, w->rms_attn_sub_norm[layer], dim, cfg->rms_norm_eps);
    }
  }

  /* Output projection — one batched call across all n_tokens */
  if (w->layers_are_ternary) {
    tn_ternary_matmul_packed_batch(sb->xb2, sb->xb, (const tn_u8 *)w->wo[layer],
                                    dim, dim, w->so[layer], n_tokens, tp);
  } else {
    tn_dense_matmul_dispatch_batch(sb->xb2, sb->xb, w->wo[layer], w->wo_type[layer],
                                    dim, dim, n_tokens, tp);
  }
  if (sb->any_lora)
    lora_apply_rows(sb->xb2, sb->xb, sb->row_lora, LORA_TARGET_O, layer, dim, dim, n_tokens, tp);
  for (int k = 0; w->bo && w->bo[layer] && k < n_tokens; k++)
    attn_add_bias(sb->xb2 + (size_t)k * dim, w->bo[layer], dim);

  /* Residual: elementwise, so one call over the full n_tokens*dim span is
   * equivalent to n_tokens per-row calls (row boundaries don't matter for
   * a purely elementwise op). */
  tn_vec_add(sb->x, sb->x, sb->xb2, n_tokens * dim);
  if (t_step) {
      tn_step_timing_add(TN_STEP_12_POST_ATTN,
                         tn_step_timing_now_ns() - t_step);
  }

  return TN_OK;
}

TernaryError attention_forward_batch(RunState *s, SpecBatchScratch *sb,
                                      const TransformerWeights *w, const Config *cfg,
                                      const MoEConfig *mc, int layer, int pos,
                                      int n_tokens, ThreadPool *tp) {
  if (mc && mc->has_linear_attn) {
    /* Qwen3.5/3.6 hybrid's Gated-DeltaNet layers hold a recurrent state
     * (q35_recur_state) that a verify pass would advance over rows the
     * draft gets wrong, with no way back. Refuse cleanly;
     * speculative_generate() checks this once at startup, so callers
     * should not reach this branch (multi-sequence rows go through
     * attention_forward_multi). */
    return TN_ERR_UNSUPPORTED;
  }
  enum { ROWS_ON_STACK = 64 };
  RunState *st_stack[ROWS_ON_STACK] = {0};
  int pos_stack[ROWS_ON_STACK] = {0};
  RunState **st = st_stack;
  int *ps = pos_stack;
  if (n_tokens > ROWS_ON_STACK) {
    st = (RunState **)malloc((size_t)n_tokens * sizeof(*st));
    ps = (int *)malloc((size_t)n_tokens * sizeof(*ps));
    if (!st || !ps) { free(st); free(ps); return TN_ERR_OOM; }
  }
  for (int k = 0; k < n_tokens; k++) { st[k] = s; ps[k] = pos + k; }
  TernaryError e = attention_forward_multi(st, ps, sb, w, cfg, mc, layer, n_tokens, tp);
  if (st != st_stack) { free(st); free(ps); }
  return e;
}

TernaryError attention_forward_multi(RunState *const *states, const int *pos_arr,
                                     SpecBatchScratch *sb, const TransformerWeights *w,
                                     const Config *cfg, const MoEConfig *mc, int layer,
                                     int n_tokens, ThreadPool *tp) {
  if (!states || !pos_arr || n_tokens <= 0) return TN_ERR_INVALID_ARGS;
  if (mc && mc->is_ssm)
    return TN_ERR_UNSUPPORTED;   /* Mamba's rows run in mamba_block_forward_rows */
  if (mc && mc->has_linear_attn)
    return qwen35_attention_forward_rows(states, pos_arr, sb, w, cfg, mc, layer, n_tokens, tp);
  if (mc && mc->has_mla)
    return mla_attention_forward_rows(states, pos_arr, sb, w, cfg, mc, layer, n_tokens, tp);
  if (mc && mc->has_qk_norm)
    return qwen3moe_attention_forward_rows(states, pos_arr, sb, w, cfg, mc, layer, n_tokens, tp);
  return attention_forward_rows(states, pos_arr, sb, w, cfg, layer, n_tokens, tp);
}
