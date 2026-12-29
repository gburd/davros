#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <stdatomic.h>
#include <xtc.h>
#include "transformer/forward.h"
#include "core/log.h"
#include "kv_cache/sliding_window.h"
#include "transformer/mamba.h"
#include "transformer/nemotron_h.h"
#include "transformer/rwkv7.h"
#include "memory/thread_buf.h"
#include "transformer/gemma4.h"
#include "transformer/gemma3n.h"
#include "transformer/qwen4.h"
#include "distributed/dist_plan.h"
#include "core/moe_config.h"
#include "core/debug.h"
#include "core/platform.h"
#include "core/step_timing.h"
#include "math/parallel_matmul.h"
#include "math/matmul_q2_0.h"
#include "math/matmul_q4k.h"
#include "math/matmul_q6k.h"
#include "math/act_rows.h"
#include "transformer/dense_matmul_dispatch.h"
#include "core/gguf_reader.h"
#include "math/simd_dispatch.h"
#include "math/batched_matmul.h"
#include "transformer/attention.h"
#include "transformer/embedding.h"
#include "transformer/ffn.h"
#include "transformer/encoder.h"
#include "core/hardware_profile.h"

/*
 * Lightweight per-component profiling, activated by TN_PROFILE=1.
 * Accumulates time across all tokens, prints summary on every Nth token.
 * Zero cost when disabled (checked once at first call). The sums are per
 * thread: each thread running forward passes prints its own.
 */
static atomic_int g_profile_enabled = -1; /* -1 = unchecked */
static TN_THREAD_LOCAL int64_t g_prof_embed_ns, g_prof_attn_ns;
static TN_THREAD_LOCAL int64_t g_prof_norm_ns, g_prof_cls_ns, g_prof_total_ns;
static TN_THREAD_LOCAL int64_t g_prof_attn_only_ns, g_prof_ffn_only_ns;
static TN_THREAD_LOCAL int g_prof_tokens;

static inline int64_t prof_now(void) {
    return xtc_clock_mono();
}

/* Row `token` of the model's token embedding into out (dim floats), from
 * whichever table the loader kept, times Config.embd_scale when the model
 * has one (Gemma: sqrt(dim)). */
void transformer_embed_token(float *out, int token, const Config *cfg,
                             const TransformerWeights *w) {
  const int dim = cfg->dim;
  if (w->embd_raw)
    embed_token_raw(out, token, w->embd_raw, w->embd_raw_type, dim);
  else if (w->q35_is_q2_0_model)
    embed_token_q2_0(out, token, w->q35_token_embd_raw, dim);
  else
    embed_token(out, token, w->embd_f32, w->token_embedding_table, dim);
  if (cfg->embd_scale > 0.0f)
    for (int i = 0; i < dim; i++) out[i] *= cfg->embd_scale;
}

void transformer_norm(float *out, const float *x, const float *w, const float *b, int n,
                      const Config *cfg) {
  if (cfg->layer_norm) {
    encoder_layernorm(out, x, w, b, n, cfg->rms_norm_eps);
    return;
  }
  tn_rmsnorm(out, x, w, n, cfg->rms_norm_eps);
  if (b) tn_vec_add(out, out, b, n);
}

typedef struct {
  float *out;
  const float *x, *w, *b;
  int n;
  const Config *cfg;
} NormRowsArgs;

static void norm_rows_task(void *arg, int thread_id, int start, int end) {
  (void)thread_id;
  const NormRowsArgs *a = (const NormRowsArgs *)arg;
  for (int k = start; k < end; k++)
    transformer_norm(a->out + (size_t)k * a->n, a->x + (size_t)k * a->n, a->w, a->b, a->n, a->cfg);
}

void transformer_norm_rows(float *out, const float *x, const float *w, const float *b, int n,
                           int n_rows, const Config *cfg, ThreadPool *tp) {
  NormRowsArgs a = { out, x, w, b, n, cfg };
  if (tn_act_rows_pooled(tp, n, n_rows))
    threadpool_dispatch_chunked(tp, norm_rows_task, &a, n_rows, 0);
  else
    norm_rows_task(&a, 0, 0, n_rows);
}

/* Gemma's final soft-cap: logits -> c * tanh(logit / c), n_rows rows. */
static void logits_softcap(float *logits, const Config *cfg, int n_rows) {
  if (cfg->final_softcap <= 0.0f) return;
  const float c = cfg->final_softcap, inv = 1.0f / c;
  const size_t n = (size_t)n_rows * (size_t)cfg->vocab_size;
  for (size_t i = 0; i < n; i++) logits[i] = c * tanhf(logits[i] * inv);
}

/* The classifier's bias (Phi-2), the logit scale (Granite), then the soft
 * cap, over n_rows rows. */
static void logits_finish(float *logits, const Config *cfg, const TransformerWeights *w,
                          int n_rows) {
  for (int k = 0; w->wcls_b && k < n_rows; k++) {
    float *row = logits + (size_t)k * cfg->vocab_size;
    tn_vec_add(row, row, w->wcls_b, cfg->vocab_size);
  }
  if (cfg->logit_scale > 0.0f)
    tn_vec_scale(logits, cfg->logit_scale, n_rows * cfg->vocab_size);
  logits_softcap(logits, cfg, n_rows);
}

float *transformer_forward(int token, int pos, const Config *cfg,
                           const TransformerWeights *w, RunState *s,
                           const MoEConfig *mc, ThreadPool *tp) {
  int dim = cfg->dim;

  /* 2026-10-18: a RunState whose sliding window was never initialised maps
   * every position to slot 0 (garbage attention). generate_ex() sets it up,
   * but direct callers (the Phase 28 worker, --perplexity) got it wrong
   * twice — default to a plain window over the whole cache instead. */
  if (s->sw.window_size == 0) sw_init(&s->sw, s->max_seq_len, 0);

  /* One-time check for profiling env var */
  int prof = atomic_load(&g_profile_enabled);
  if (prof < 0) {
      const char *env = getenv("TN_PROFILE");
      prof = (env && env[0] == '1') ? 1 : 0;
      atomic_store(&g_profile_enabled, prof);
  }

  int64_t t0 = 0, t1 = 0, t2 = 0, t3 = 0, t4 = 0;
  if (prof) t0 = prof_now();

    /* Step 1: Embed token → s->x (skip if token < 0, assuming caller injected s->x) */
    if (token >= 0) {
      if (token >= cfg->vocab_size) {
          return s->logits;
      }
      int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
      transformer_embed_token(s->x, token, cfg, w);
      if (t_step) {
          tn_step_timing_add(TN_STEP_3_TOKEN_EMBEDDING,
                             tn_step_timing_now_ns() - t_step);
      }
      DBG_MSG("token=%d  pos=%d\n", token, pos);
    }

  if (prof) t1 = prof_now();

    /* Gemma 4: this token's per-layer embeddings (an injected x takes
     * token 0's rows, as llama.cpp does for image rows). */
    float *ple = NULL;
    if (cfg->ple_dim > 0) {
      ple = (float *)run_state_scratch(&s->g4_ple, (size_t)cfg->n_layers * (size_t)cfg->ple_dim *
                                                   sizeof(float));
      const int tok = token >= 0 ? token : 0;
      if (!ple || gemma4_ple_rows(ple, &tok, s->x, 1, cfg, w->g4, tp) != TN_OK) return NULL;
    }
    /* Gemma 3n: this token's AltUp streams past the first. */
    float *alt = NULL;
    if (w->g3n) {
      alt = (float *)run_state_scratch(&s->g3n_alt, (size_t)(cfg->altup_n - 1) * (size_t)dim *
                                                    sizeof(float));
      if (!alt || gemma3n_streams_begin(alt, s->x, 1, cfg, w, tp) != TN_OK) return NULL;
    }

    /* Step 2: Run through all transformer layers */
    DistPlan *dist = dist_plan_active();
    if (w->nemo) {
      /* Nemotron-H: the hybrid stack keeps its own per-sequence state. A
       * position that is not the next one leaves the previous logits, as a
       * failed remote range does; callers feed positions in order. */
      if (!s->nemo || nemotron_h_forward_rows(s->x, pos, 1, w->nemo, s->nemo, cfg, tp) != TN_OK)
        return s->logits;
    }
    /* RWKV-7: its own stack and recurrent state (rwkv7.h), as Nemotron-H. */
    if (w->rwkv7 && (!s->rwkv7 || rwkv7_forward(s->x, pos, w->rwkv7, s->rwkv7, tp) != TN_OK))
      return s->logits;
    /* Qwen4: the hyper-connection streams around every layer (qwen4.h); an
     * injected embedding has no token for the n-gram rows. */
    if (w->q4 && (token < 0 || qwen4_forward_one(s, token, pos, cfg, w, mc, tp) != TN_OK))
      return NULL;
    for (int l = 0; !w->nemo && !w->rwkv7 && !w->q4 && l < cfg->n_layers; l++) {
      /* Phase 28: a contiguous range assigned to a remote worker runs there. */
      RemoteNode *rn = dist ? dist_plan_node_starting_at(dist, l) : NULL;
      if (rn) {
        if (dist_forward_remote(dist, rn, s, token, pos) != TN_OK)
          return s->logits;
        l = rn->end - 1;
        continue;
      }
      int64_t la = 0, lb = 0;
      if (prof) la = prof_now();
      if (mc && mc->is_ssm) {
        /* Phase 22-SSM: a Mamba block replaces attention + FFN. */
        mamba_block_forward(s->x, s->xb, s->xb2, s->mamba, w->mamba, cfg, mc, l, pos, tp);
        if (prof) lb = prof_now();
      } else {
      /* Phase 31: disk-backed KV — start reading the next layer's rows now. */
      if (s->kv_offload_base) {
        if (l == 0) run_state_kv_prefetch_layer(s, cfg, 0, pos + 1);
        run_state_kv_prefetch_layer(s, cfg, l + 1, pos + 1);
      }
      if (w->g3n) {
        if (gemma3n_layer(s, alt, ple, l, pos, cfg, w, mc, tp) != TN_OK) return NULL;
        if (prof) lb = prof_now();
      } else {
        attention_forward(s, w, cfg, mc, l, pos, tp);
        if (prof) lb = prof_now();
        if (ffn_forward(s, w, cfg, mc, l, tp) != TN_OK) return NULL;
        if (w->g4 && gemma4_layer_tail(s->x, ple, 1, l, cfg, w->g4, tp) != TN_OK) return NULL;
      }
      }
      steer_apply(&s->steer, l, s->x, 1);
      if (prof) {
          int64_t lc = prof_now();
          g_prof_attn_only_ns += (lb - la);
          g_prof_ffn_only_ns += (lc - lb);
      }
      DBG_DUMP(l, "l_out", s->x, dim);
      if (g_tn_verbose) {
          char tag[48];
          snprintf(tag, sizeof(tag), "L%02d post-layer x[dim=%d]", l, dim);
          dbg_vec_stats(tag, s->x, dim);
      }
    }

  if (prof) t2 = prof_now();
    if (w->g3n && gemma3n_streams_end(s->x, alt, 1, cfg, w, tp) != TN_OK) return NULL;

    /* Step 3: Final RMSNorm */
    if (w->rms_final_weight) {
      int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
      transformer_norm(s->x, s->x, w->rms_final_weight, w->final_norm_b, dim, cfg);
      if (t_step) {
          tn_step_timing_add(TN_STEP_18_FINAL_RMSNORM,
                             tn_step_timing_now_ns() - t_step);
      }
    }
    DBG_DUMP(-1, "result_norm", s->x, dim);

  if (prof) t3 = prof_now();

  /* Verbose: logits stats before classifier */
  DBG_VEC("final-norm x", s->x, dim);

  /* Step 4: Classifier matmul → logits
   *
   * Hardware-aware dispatch via TnHardwareProfile:
   *   - INT4 when VNNI available (0.5 bytes/weight, 164 MB bandwidth)
   *   - INT8 when VNNI or ARM dotprod available (1 byte, 328 MB)
   *   - BF16 fallback for all other hardware (2 bytes, 656 MB)
   *
   * The hardware profile auto-selects the optimal format at startup.
   * Weights are only quantized to the selected format (saves startup time).
   * Quality preserved: LM head only needs relative ordering for sampling.
   */
  if (w->q35_is_q2_0_model) {
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    /* Use a materialized BF16/INT8/INT4 classifier copy when one was built
     * (only happens when the user explicitly passed --classifier — see
     * gguf_loader.c) instead of always falling back to the raw zero-copy
     * Q2_0 path regardless of the requested format (the bug this replaces;
     * see docs/ai/mistakes.md). Absent an explicit request, stay zero-copy. */
    const TnHardwareProfile *hp_q2 = tn_hardware_profile_get();
    TnClassifierFormat fmt_q2 = hp_q2 ? hp_q2->classifier_fmt : TN_CLS_BF16;
    bool used_materialized = false;
    if (hp_q2 && hp_q2->classifier_explicit) {
      if (fmt_q2 == TN_CLS_INT4 && w->wcls_i4 && w->wcls_i4_scales) {
        parallel_matmul_i4(s->logits, s->x, w->wcls_i4, w->wcls_i4_scales,
                            dim, cfg->vocab_size, tp);
        used_materialized = true;
      } else if (fmt_q2 >= TN_CLS_INT8 && w->wcls_i8 && w->wcls_i8_scales) {
        parallel_matmul_i8(s->logits, s->x, w->wcls_i8, w->wcls_i8_scales,
                            dim, cfg->vocab_size, tp);
        used_materialized = true;
      } else if (w->wcls) {
        parallel_matmul_bf16(s->logits, s->x, w->wcls, dim, cfg->vocab_size, tp);
        used_materialized = true;
      }
    }
    if (!used_materialized) {
      parallel_matmul_q2_0(s->logits, s->x, (const uint8_t *)w->q35_output_raw,
                            dim, cfg->vocab_size, tp);
    }
    if (t_step) {
      tn_step_timing_add(TN_STEP_19_LM_HEAD, tn_step_timing_now_ns() - t_step);
    }
  } else if (w->wcls_is_ternary) {
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
    parallel_ternary_matmul_packed(s->logits, s->x, (const tn_u8 *)w->wcls, dim, cfg->vocab_size,
                            w->wcls_scale, tp);
    if (t_step) {
      tn_step_timing_add(TN_STEP_19_LM_HEAD, tn_step_timing_now_ns() - t_step);
    }
  } else {
    const TnHardwareProfile *hp = tn_hardware_profile_get();
    TnClassifierFormat fmt = hp ? hp->classifier_fmt : TN_CLS_BF16;
    int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;

    if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q6_K) {
      /* zero-copy quantized head (2026-10-21, see weights.h) */
      parallel_matmul_q6k(s->logits, s->x, (const uint8_t *)w->wcls_raw,
                          dim, cfg->vocab_size, tp);
    } else if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q8_0) {
      /* the projections' dispatch: 8-bit activations (tests: F32 ones) */
      tn_dense_matmul_dispatch(s->logits, s->x, (const tn_i8 *)w->wcls_raw, WEIGHT_TYPE_Q8_0,
                               dim, cfg->vocab_size, tp);
    } else if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q4_K) {
      parallel_matmul_q4k(s->logits, s->x, (const uint8_t *)w->wcls_raw,
                          dim, cfg->vocab_size, tp);
    } else if (fmt == TN_CLS_INT4 && w->wcls_i4 && w->wcls_i4_scales) {
      parallel_matmul_i4(s->logits, s->x, w->wcls_i4, w->wcls_i4_scales,
                          dim, cfg->vocab_size, tp);
    } else if (fmt >= TN_CLS_INT8 && w->wcls_i8 && w->wcls_i8_scales) {
      parallel_matmul_i8(s->logits, s->x, w->wcls_i8, w->wcls_i8_scales,
                          dim, cfg->vocab_size, tp);
    } else {
      /* The batched head's kernel at one row: a row's logits do not depend on
       * whether it shares its step (ROADMAP 3.18). */
      parallel_matmul_bf16_tokens(s->logits, s->x, w->wcls, dim, cfg->vocab_size, 1, tp);
    }
    if (t_step) {
      tn_step_timing_add(TN_STEP_19_LM_HEAD, tn_step_timing_now_ns() - t_step);
    }
  }

  logits_finish(s->logits, cfg, w, 1);

  /* Step 19: dump top-8 logit values + their token indices for LM head verification */
  if (g_dump_fp) {
      /* Find top-8 logit indices by partial selection sort */
      float top_vals[8];
      int   top_idx[8];
      int   visited[8] = {0,0,0,0,0,0,0,0};
      /* store top-8 by scanning vocab once per pick (8 passes, each O(vocab)) */
      int vocab = cfg->vocab_size;
      for (int k = 0; k < 8; k++) {
          float best = -1e30f; int bi = 0;
          for (int i = 0; i < vocab; i++) {
              int already = 0;
              for (int j = 0; j < k; j++) if (top_idx[j] == i) { already=1; break; }
              if (!already && s->logits[i] > best) { best = s->logits[i]; bi = i; }
          }
          top_vals[k] = best; top_idx[k] = bi;
          (void)visited;
      }
      /* Dump as a synthetic 8-element vector tagged "lm_head_top8" */
      DBG_DUMP(-1, "lm_head_top8", top_vals, 8);
      /* Also dump the corresponding token indices as floats for reference */
      float idx_f[8];
      for (int k = 0; k < 8; k++) idx_f[k] = (float)top_idx[k];
      DBG_DUMP(-1, "lm_head_top8_idx", idx_f, 8);
  }

  if (prof) {
      t4 = prof_now();
      g_prof_embed_ns += (t1 - t0);
      g_prof_attn_ns  += (t2 - t1);  /* attn + ffn combined (layers) */
      g_prof_norm_ns  += (t3 - t2);
      g_prof_cls_ns   += (t4 - t3);
      g_prof_total_ns += (t4 - t0);
      g_prof_tokens++;

      if (g_prof_tokens % 20 == 0) {
          double ms = 1e-6;
          DLOG_INFO("[PROFILE {} tok] embed={:.2} ms  layers={:.2} ms "
                    "(attn={:.2} ffn={:.2})  "
                    "norm={:.2} ms  classifier={:.2} ms  TOTAL={:.2} ms",
                    g_prof_tokens,
                    g_prof_embed_ns * ms / g_prof_tokens,
                    g_prof_attn_ns  * ms / g_prof_tokens,
                    g_prof_attn_only_ns * ms / g_prof_tokens,
                    g_prof_ffn_only_ns * ms / g_prof_tokens,
                    g_prof_norm_ns  * ms / g_prof_tokens,
                    g_prof_cls_ns   * ms / g_prof_tokens,
                    g_prof_total_ns * ms / g_prof_tokens);
      }
  }

  return s->logits;
}

/* Final RMSNorm + classifier over n_tokens rows of sb->x -> logits_out
 * ([n_tokens][vocab]); shared by the speculative batch and multi-sequence
 * steps. */
static void forward_rows_logits(SpecBatchScratch *sb, const TransformerWeights *w,
                                const Config *cfg, int n_tokens, ThreadPool *tp,
                                float *logits_out) {
  int dim = cfg->dim;
  /* final RMSNorm, per token (per-row statistic, not batchable) */
  int64_t t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
  if (w->rms_final_weight) {
    for (int k = 0; k < n_tokens; k++) {
      float *x_k = sb->x + (size_t)k * dim;
      transformer_norm(x_k, x_k, w->rms_final_weight, w->final_norm_b, dim, cfg);
    }
  }
  if (t_step) {
    tn_step_timing_add(TN_STEP_18_FINAL_RMSNORM, tn_step_timing_now_ns() - t_step);
  }

  /* classifier matmul -> logits_out, batched. Mirrors
   * transformer_forward()'s non-q35 branches (wcls_is_ternary, then the
   * hardware-profile-selected INT4/INT8/BF16 generic path); the
   * q35_is_q2_0_model branch there is unreachable here (see Step 1). */
  t_step = tn_step_timing_enabled() ? tn_step_timing_now_ns() : 0;
  if (w->wcls_is_ternary) {
    tn_ternary_matmul_packed_batch(logits_out, sb->x, (const tn_u8 *)w->wcls,
                                    dim, cfg->vocab_size, w->wcls_scale, n_tokens, tp);
  } else {
    const TnHardwareProfile *hp = tn_hardware_profile_get();
    TnClassifierFormat fmt = hp ? hp->classifier_fmt : TN_CLS_BF16;

    if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q6_K) {
      parallel_matmul_q6k_tokens(logits_out, sb->x, (const uint8_t *)w->wcls_raw,
                                 dim, cfg->vocab_size, n_tokens, tp);
    } else if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q8_0) {
      tn_dense_matmul_dispatch_batch(logits_out, sb->x, (const tn_i8 *)w->wcls_raw, WEIGHT_TYPE_Q8_0,
                                     dim, cfg->vocab_size, n_tokens, tp);
    } else if (w->wcls_raw && w->wcls_raw_type == GGUF_TYPE_Q4_K) {
      parallel_matmul_q4k_tokens(logits_out, sb->x, (const uint8_t *)w->wcls_raw,
                                 dim, cfg->vocab_size, n_tokens, tp);
    } else if (fmt == TN_CLS_INT4 && w->wcls_i4 && w->wcls_i4_scales) {
      tn_matmul_i4_batch(logits_out, sb->x, w->wcls_i4, w->wcls_i4_scales,
                          dim, cfg->vocab_size, n_tokens, tp);
    } else if (fmt >= TN_CLS_INT8 && w->wcls_i8 && w->wcls_i8_scales) {
      tn_matmul_i8_batch(logits_out, sb->x, w->wcls_i8, w->wcls_i8_scales,
                          dim, cfg->vocab_size, n_tokens, tp);
    } else {
      tn_matmul_bf16_batch(logits_out, sb->x, w->wcls, dim, cfg->vocab_size, n_tokens, tp);
    }
  }
  logits_finish(logits_out, cfg, w, n_tokens);
  if (t_step) {
    tn_step_timing_add(TN_STEP_19_LM_HEAD, tn_step_timing_now_ns() - t_step);
  }
}

/* transformer_forward_batch for Gemma 4 and Gemma 3n: n_tokens rows of the
 * one sequence in s at pos..pos + n_tokens - 1, every layer and the head, by
 * transformer_forward_layers, which builds the per-layer embeddings from the
 * tokens and runs the layer tail and the AltUp streams the plain layer loop
 * below lacks.  Every row gets logits, as transformer_forward_batch's
 * contract says. */
static TernaryError forward_batch_layers(const int *tokens, int pos, int n_tokens,
                                         const Config *cfg, const TransformerWeights *w,
                                         RunState *s, SpecBatchScratch *sb, const MoEConfig *mc,
                                         ThreadPool *tp, float *logits_out) {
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
  TernaryError e = transformer_forward_layers(tokens, NULL, ps, st, n_tokens, 0, cfg->n_layers, 1,
                                              NULL, cfg, w, sb, mc, tp, logits_out);
  if (st != st_stack) { free(st); free(ps); }
  return e;
}

/* ── Phase 18 (speculative decoding): batched multi-token forward pass ─────
 * See include/transformer/forward.h for the full contract. Orchestrates:
 * embed all n_tokens, loop layers calling the batched attention/FFN
 * functions, batched final RMSNorm, batched classifier matmul.
 *
 * Step-timing coverage (Stage 5.5, 2026-09-24): TN_STEP_TIMING=1 brackets
 * are threaded through this path and every batched sub-function it calls
 * (attention_forward_batch()/mla_attention_forward_rows()/
 * qwen3moe_attention_forward_rows(), ffn_forward_batch()) at
 * whole-batch-call granularity -- one measurement per architectural step
 * spanning all n_tokens in the call, not per-token (per-token timing here
 * would defeat the point of batching). They reuse the exact same step IDs
 * as their single-token counterparts (transformer_forward()/
 * attention_forward()/ffn_forward()) so "cost of this step per token,
 * sequential vs. batched" is directly comparable from one report. DBG_DUMP
 * and TN_PROFILE remain single-token-only (no batched analogue defined for
 * either; not needed for this function's correctness). */
TernaryError transformer_forward_batch(const int *tokens, int pos, int n_tokens,
                                        const Config *cfg, const TransformerWeights *w,
                                        RunState *s, SpecBatchScratch *sb,
                                        const MoEConfig *mc, ThreadPool *tp,
                                        float *logits_out) {
  if (s->sw.window_size == 0) sw_init(&s->sw, s->max_seq_len, 0); /* see transformer_forward */
  if (moe_is_recurrent(mc) || dist_plan_active()) {
    return TN_ERR_UNSUPPORTED;
  }
  /* Gemma 4 and 3n: the per-layer embeddings, the layer tail and the AltUp
   * streams run in transformer_forward_layers, here over one sequence. */
  if (w->g4) return forward_batch_layers(tokens, pos, n_tokens, cfg, w, s, sb, mc, tp, logits_out);

  int dim = cfg->dim;
  /* One sequence: every row runs its adapter. */
  for (int k = 0; k < n_tokens; k++) sb->row_lora[k] = s->active_lora;
  sb->any_lora = s->active_lora != NULL;

  /* Step 1: embed all tokens into sb->x */
  for (int k = 0; k < n_tokens; k++) {
    int token = tokens[k];
    if (token < 0 || token >= cfg->vocab_size) {
      memset(sb->x + (size_t)k * dim, 0, (size_t)dim * sizeof(float));
      continue;
    }
    transformer_embed_token(sb->x + (size_t)k * dim, token, cfg, w);
  }

  /* Step 2: run through all transformer layers */
  for (int l = 0; l < cfg->n_layers; l++) {
    if (s->kv_offload_base) {
      if (l == 0) run_state_kv_prefetch_layer(s, cfg, 0, pos + n_tokens);
      run_state_kv_prefetch_layer(s, cfg, l + 1, pos + n_tokens);
    }
    TernaryError err = attention_forward_batch(s, sb, w, cfg, mc, l, pos, n_tokens, tp);
    if (err != TN_OK) return err;
    err = ffn_forward_batch(s, sb, w, cfg, mc, l, n_tokens, tp);
    if (err != TN_OK) return err;
    steer_apply(&s->steer, l, sb->x, n_tokens);
  }

  forward_rows_logits(sb, w, cfg, n_tokens, tp, logits_out);
  return TN_OK;
}

/* Phase 23 (2026-10-19): one decode/prefill step for rows from several
 * sequences (see forward.h). Embedding, every weight matmul, the final norm
 * and the classifier are batched across rows; attention runs per row against
 * states[k]'s own KV. */
int transformer_rows_supported(const TransformerWeights *w, const MoEConfig *mc) {
  if (!w || w->q35_is_q2_0_model) return 0;
  /* Mamba, Qwen3.5's linear attention and the Nemotron-H hybrid stack run
   * their rows per sequence in order (mamba_block_forward_rows,
   * qwen35_attention_forward_rows, nemotron_h_forward_multi); the PrismML
   * Q2_0 Bonsai files have no batched head. */
  if (mc && mc->is_nemotron_h && !w->nemo) return 0;
  if (w->rwkv7) return 0;   /* RWKV-7 runs one position at a time */
  if (mc && mc->is_ssm && !w->mamba) return 0;
  return 1;
}

int transformer_spec_rollback(const MoEConfig *mc) {
  if (!moe_is_recurrent(mc)) return 1;
  return mc->has_linear_attn && !mc->is_ssm && !mc->is_nemotron_h && !mc->is_rwkv7;
}

int transformer_forward_multi_supported(const TransformerWeights *w, const MoEConfig *mc) {
  return !dist_plan_active() && transformer_rows_supported(w, mc);
}

TernaryError transformer_forward_multi(const int *tokens, const int *pos_arr,
                                       RunState *const *states, int n_tokens,
                                       const Config *cfg, const TransformerWeights *w,
                                       SpecBatchScratch *sb, const MoEConfig *mc,
                                       ThreadPool *tp, float *logits_out) {
  return transformer_forward_multi_ex(tokens, pos_arr, states, n_tokens, NULL,
                                      cfg, w, sb, mc, tp, logits_out);
}

TernaryError transformer_forward_multi_ex(const int *tokens, const int *pos_arr,
                                          RunState *const *states, int n_tokens,
                                          const unsigned char *want_logits,
                                          const Config *cfg, const TransformerWeights *w,
                                          SpecBatchScratch *sb, const MoEConfig *mc,
                                          ThreadPool *tp, float *logits_out) {
  if (!tokens) return TN_ERR_INVALID_ARGS;
  return transformer_forward_multi_rows(tokens, NULL, pos_arr, states, n_tokens, 1, want_logits,
                                        cfg, w, sb, mc, tp, logits_out);
}

TernaryError transformer_forward_multi_rows(const int *tokens, const float *x_in,
                                            const int *pos_arr, RunState *const *states,
                                            int n_tokens, int head,
                                            const unsigned char *want_logits,
                                            const Config *cfg, const TransformerWeights *w,
                                            SpecBatchScratch *sb, const MoEConfig *mc,
                                            ThreadPool *tp, float *logits_out) {
  return transformer_forward_layers(tokens, x_in, pos_arr, states, n_tokens, 0,
                                    cfg ? cfg->n_layers : 0, head, want_logits, cfg, w, sb, mc,
                                    tp, logits_out);
}

/* Nemotron-H rows of several sequences in x ([n][dim], in place): each
 * row's state is states[k]->nemo. */
static TN_THREAD_LOCAL TnThreadBuf s_nemo_states;

static TernaryError nemotron_rows(float *x, RunState *const *states, const int *pos_arr, int n,
                                  const Config *cfg, const TransformerWeights *w, ThreadPool *tp) {
  NemotronHState **st = (NemotronHState **)tn_thread_buf(&s_nemo_states, (size_t)n * sizeof(*st));
  if (!st) return TN_ERR_OOM;
  for (int k = 0; k < n; k++) {
    if (!states[k]->nemo) return TN_ERR_INVALID_ARGS;
    st[k] = states[k]->nemo;
  }
  return nemotron_h_forward_multi(x, st, pos_arr, n, w->nemo, cfg, tp);
}

/* A DFlash draft's taps (SpecBatchScratch.tap_out): every row's input of
 * layer l, x as it enters the layer, into the columns of each tap of l. */
void forward_taps(SpecBatchScratch *sb, int l, int n_tokens, int dim) {
  for (int j = 0; sb->tap_out && j < sb->n_taps; j++) {
    if (sb->tap_layer[j] != l) continue;
    const size_t wide = (size_t)sb->n_taps * dim;
    for (int k = 0; k < n_tokens; k++)
      memcpy(sb->tap_out + (size_t)k * wide + (size_t)j * dim, sb->x + (size_t)k * dim,
             (size_t)dim * sizeof(float));
  }
}

TernaryError transformer_forward_layers(const int *tokens, const float *x_in,
                                        const int *pos_arr, RunState *const *states,
                                        int n_tokens, int l0, int l1, int head,
                                        const unsigned char *want_logits,
                                        const Config *cfg, const TransformerWeights *w,
                                        SpecBatchScratch *sb, const MoEConfig *mc,
                                        ThreadPool *tp, float *logits_out) {
  if ((!tokens) == (!x_in) || !pos_arr || !states || n_tokens <= 0 || !sb || !cfg ||
      (head && !logits_out) || l0 < 0 || l1 < l0 || l1 > cfg->n_layers || (tokens && l0 != 0))
    return TN_ERR_INVALID_ARGS;
  if (n_tokens > sb->n_tokens) return TN_ERR_INVALID_ARGS;
  /* Under --remote-layers only local ranges run here (dist_prefill). */
  if (!transformer_rows_supported(w, mc) || dist_plan_overlaps(dist_plan_active(), l0, l1))
    return TN_ERR_UNSUPPORTED;
  int dim = cfg->dim;
  sb->any_lora = 0;
  for (int k = 0; k < n_tokens; k++) {
    sb->row_lora[k] = states[k]->active_lora;   /* multi-LoRA: each sequence its own adapter */
    sb->any_lora |= sb->row_lora[k] != NULL;
    if (states[k]->sw.window_size == 0) sw_init(&states[k]->sw, states[k]->max_seq_len, 0);
    if (pos_arr[k] < 0 || pos_arr[k] >= states[k]->max_seq_len) return TN_ERR_INVALID_ARGS;
    if (!tokens) continue;
    int token = tokens[k];
    if (token < 0 || token >= cfg->vocab_size)
      memset(sb->x + (size_t)k * dim, 0, (size_t)dim * sizeof(float));
    else
      transformer_embed_token(sb->x + (size_t)k * dim, token, cfg, w);
  }
  if (x_in && x_in != sb->x) memcpy(sb->x, x_in, (size_t)n_tokens * dim * sizeof(float));
  if (w->nemo) {
    /* The hybrid stack runs as one unit (no per-layer entry point). */
    if (l0 != 0 || l1 != cfg->n_layers) return TN_ERR_INVALID_ARGS;
    TernaryError err = nemotron_rows(sb->x, states, pos_arr, n_tokens, cfg, w, tp);
    if (err != TN_OK) return err;
    l1 = l0;
  }
  /* Qwen4: the streams live within one call and the n-gram rows need the
   * tokens, so it runs every layer or none (the head alone). */
  if (w->q4 && l1 > l0) {
    if (!tokens || l0 != 0 || l1 != cfg->n_layers) return TN_ERR_UNSUPPORTED;
    TernaryError err = qwen4_forward_rows(tokens, states, pos_arr, n_tokens, sb, cfg, w, mc, tp);
    if (err != TN_OK) return err;
    l1 = l0;
  }
  /* Gemma 4: the rows' per-layer embeddings come from their tokens and
   * embeddings, so a call from a later layer (x_in) cannot rebuild them. A
   * call with no layers (the head alone) needs none. */
  float *ple = NULL;
  if (cfg->ple_dim > 0 && l1 > l0) {
    if (!tokens) return TN_ERR_UNSUPPORTED;
    ple = (float *)run_state_scratch(&states[0]->g4_ple, (size_t)n_tokens * (size_t)cfg->n_layers *
                                                         (size_t)cfg->ple_dim * sizeof(float));
    if (!ple) return TN_ERR_OOM;
    TernaryError pe = gemma4_ple_rows(ple, tokens, sb->x, n_tokens, cfg, w->g4, tp);
    if (pe != TN_OK) return pe;
  }
  /* Gemma 3n: the AltUp streams live only within one call, so it runs
   * every layer or none (the head alone). */
  float *alt = NULL;
  if (w->g3n && l1 > l0) {
    if (l0 != 0 || l1 != cfg->n_layers) return TN_ERR_UNSUPPORTED;
    alt = (float *)run_state_scratch(&states[0]->g3n_alt, (size_t)n_tokens *
                                     (size_t)(cfg->altup_n - 1) * (size_t)dim * sizeof(float));
    if (!alt) return TN_ERR_OOM;
    TernaryError ae = gemma3n_streams_begin(alt, sb->x, n_tokens, cfg, w, tp);
    if (ae != TN_OK) return ae;
  }
  for (int l = l0; l < l1; l++) {
    if (sb->abort && atomic_load(sb->abort)) return TN_ERR_INVALID_ARGS;
    forward_taps(sb, l, n_tokens, dim);
    TernaryError err = TN_OK;
    if (mc && mc->is_ssm) {
      err = mamba_block_forward_rows(sb, states, pos_arr, n_tokens, w->mamba, cfg, l, tp);
    } else if (w->g3n) {
      err = gemma3n_layer_rows(states, pos_arr, sb, alt, ple, n_tokens, l, cfg, w, mc, tp);
    } else {
      err = attention_forward_multi(states, pos_arr, sb, w, cfg, mc, l, n_tokens, tp);
      if (err == TN_OK) err = ffn_forward_batch(states[0], sb, w, cfg, mc, l, n_tokens, tp);
      if (err == TN_OK && w->g4) err = gemma4_layer_tail(sb->x, ple, n_tokens, l, cfg, w->g4, tp);
    }
    if (err != TN_OK) return err;
    /* Each row has its own sequence's steering (rows of one sequence are
     * adjacent, but nothing here relies on it). */
    for (int k = 0; k < n_tokens; k++) steer_apply(&states[k]->steer, l, sb->x + (size_t)k * dim, 1);
  }
  if (alt) {
    TernaryError ae = gemma3n_streams_end(sb->x, alt, n_tokens, cfg, w, tp);
    if (ae != TN_OK) return ae;
  }
  if (!head) return TN_OK;
  /* Embedding and rerank rows: their final-norm hidden state, as the head
   * would normalize it (embed_decoder's pooling input). */
  if (sb->row_hidden && sb->hidden_out) {
    int h = 0;
    for (int k = 0; k < n_tokens; k++) {
      if (!sb->row_hidden[k]) continue;
      float *o = sb->hidden_out + (size_t)(h++) * dim;
      const float *xk = sb->x + (size_t)k * dim;
      if (w->rms_final_weight) tn_rmsnorm(o, xk, w->rms_final_weight, dim, cfg->rms_norm_eps);
      else memcpy(o, xk, (size_t)dim * sizeof(float));
    }
  }
  /* 2026-10-22: rows that only feed the KV cache (all but the last row of a
   * prefill chunk) skip the final norm and classifier — move the wanted
   * rows' hidden states to the front, in order, and run the head on those. */
  int n_out = n_tokens;
  if (want_logits) {
    n_out = 0;
    for (int k = 0; k < n_tokens; k++) {
      if (!want_logits[k]) continue;
      if (n_out != k)
        memmove(sb->x + (size_t)n_out * dim, sb->x + (size_t)k * dim, (size_t)dim * sizeof(float));
      n_out++;
    }
  }
  if (n_out > 0) forward_rows_logits(sb, w, cfg, n_out, tp, logits_out);
  return TN_OK;
}

/* One layer (attention + FFN, or a Mamba block) — the unit both the local
 * layer loop and a distributed worker (Phase 28) execute. */
TernaryError transformer_layer_forward(RunState *s, const TransformerWeights *w,
                                       const Config *cfg, const MoEConfig *mc, int layer,
                                       int pos, ThreadPool *tp) {
  if (mc && mc->is_ssm) {
    mamba_block_forward(s->x, s->xb, s->xb2, s->mamba, w->mamba, cfg, mc, layer, pos, tp);
    return TN_OK;
  }
  /* Gemma 4's per-layer embeddings need the token (dist_plan refuses it);
   * Qwen4's streams span every layer. */
  if (cfg->ple_dim > 0 || w->q4) return TN_ERR_UNSUPPORTED;
  attention_forward(s, w, cfg, mc, layer, pos, tp);
  TernaryError e = ffn_forward(s, w, cfg, mc, layer, tp);
  if (e == TN_OK && w->g4) e = gemma4_layer_tail(s->x, NULL, 1, layer, cfg, w->g4, tp);
  return e;
}

/* Nemotron-H prompt rows (2026-11-17): positions pos..pos+n_tokens-1 of
 * the one sequence in s, every weight read once for the chunk; the last
 * row's logits into logits_out (vocab floats) when it is not NULL. */
/* The output head over n rows of x ([n][dim]): output_norm in place, then
 * the raw quantized classifier into logits ([n][vocab]). */
static void nemotron_head_rows(float *x, int n, const Config *cfg, const TransformerWeights *w,
                               ThreadPool *tp, float *logits) {
  const int dim = cfg->dim;
  for (int k = 0; k < n; k++)
    tn_rmsnorm(x + (size_t)k * dim, x + (size_t)k * dim, w->rms_final_weight, dim, cfg->rms_norm_eps);
  if (!w->wcls_raw) {   /* an F32, F16 or BF16 head, widened to BF16 at load */
    tn_matmul_bf16_batch(logits, x, w->wcls, dim, cfg->vocab_size, n, tp);
  } else {
    const int wt = w->wcls_raw_type == GGUF_TYPE_Q6_K ? WEIGHT_TYPE_Q6K
                 : w->wcls_raw_type == GGUF_TYPE_Q4_K ? WEIGHT_TYPE_Q4K : WEIGHT_TYPE_Q8_0;
    tn_dense_matmul_dispatch_batch(logits, x, (const tn_i8 *)w->wcls_raw, wt, dim, cfg->vocab_size,
                                   n, tp);
  }
  logits_finish(logits, cfg, w, n);   /* Granite-4.0-H's logit scale */
}

TernaryError transformer_forward_nemotron_rows(const int *tokens, int pos, int n_tokens,
                                               const Config *cfg, const TransformerWeights *w,
                                               RunState *s, ThreadPool *tp, float *logits_out) {
  return transformer_forward_nemotron_rows_ex(tokens, pos, n_tokens, 0, cfg, w, s, tp, logits_out);
}

TernaryError transformer_forward_nemotron_rows_ex(const int *tokens, int pos, int n_tokens, int all_rows,
                                                  const Config *cfg, const TransformerWeights *w,
                                                  RunState *s, ThreadPool *tp, float *logits_out) {
  if (!w->nemo || !s->nemo || !tokens || n_tokens <= 0 || n_tokens > s->nemo->max_rows)
    return TN_ERR_INVALID_ARGS;
  const int dim = cfg->dim;
  float *x = s->nemo->x;
  for (int k = 0; k < n_tokens; k++) {
    if (tokens[k] < 0 || tokens[k] >= cfg->vocab_size) return TN_ERR_INVALID_ARGS;
    transformer_embed_token(x + (size_t)k * dim, tokens[k], cfg, w);
  }
  TernaryError e = nemotron_h_forward_rows(x, pos, n_tokens, w->nemo, s->nemo, cfg, tp);
  if (e != TN_OK || !logits_out) return e;
  if (all_rows) nemotron_head_rows(x, n_tokens, cfg, w, tp, logits_out);
  else          nemotron_head_rows(x + (size_t)(n_tokens - 1) * dim, 1, cfg, w, tp, logits_out);
  return TN_OK;
}
