#ifndef TN_RUN_STATE_H
#define TN_RUN_STATE_H

#include "core/config.h"
#include "core/error.h"
#include "core/lora.h"
#include "transformer/steering.h"
#include "kv_cache/sliding_window.h"
#include <stdbool.h>

/**
 * KV Cache Memory Layout (TRANSPOSED for cache-line efficiency):
 *   [layer][head][position][dim]
 *
 * This ensures all positions for a single head are contiguous,
 * enabling linear SIMD sweeps during attention score computation.
 */
#define KV_CACHE_IDX(layer, head, pos, d, n_kv_heads, max_seq, head_dim)       \
  ((size_t)(layer) * (n_kv_heads) * (max_seq) * (head_dim) +                   \
   (size_t)(head) * (max_seq) * (head_dim) + (size_t)(pos) * (head_dim) + (d))

/* Row index of a (layer, kv_head, pos) entry in key_scale/value_scale. */
#define KV_SCALE_IDX(layer, head, pos, n_kv_heads, max_seq)                       \
  (((size_t)(layer) * (n_kv_heads) + (size_t)(head)) * (max_seq) + (size_t)(pos))

/* Qwen3.5 linear attention: what undoing a sequence's draft rows needs
 * (q35_rollback_reserve, q35_rollback_arm, qwen35_rollback_settle). Armed
 * (n > 0) for the rows at positions [p0, p0 + n), the forward runs those
 * rows' recurrences out of place, each row from where the row before left
 * it into one buffer per layer (buf), so q35_recur_state keeps the state
 * before p0; and it records each row's conv sample and its recurrence's
 * inputs. A settle that keeps some of the rows replays them from those
 * inputs. Per-row records are indexed by linear-attention layer
 * (q35_linear_index). Qwen4's n-gram embedding (qwen4.h) keeps its own
 * part: its predecessor tokens and conv history before p0, and each armed
 * row's token and conv sample (q4_*; NULL until its first armed row). */
typedef struct Q35Rollback {
  int p0, n, cap, n_layers, n_lin;
  float *conv0;   /* [n_lin][conv_k - 1][conv_dim]: each conv history before p0 */
  float **buf;    /* [n_layers] a recurrence (NULL: a full-attention layer) */
  float *x;       /* [cap][n_lin][conv_dim]: each row's pre-conv sample */
  float *xn;      /* [cap][n_lin][conv_dim]: each row's normed conv output */
  float *gb;      /* [cap][n_lin][2][n_v_heads]: each row's decay and beta */
  int q4_prev0[8];    /* q4_prev before p0 */
  int *q4_tok;        /* [cap] each armed row's token */
  float *q4_hist0;    /* q4_hist before p0 ([q4_wide * hist rows]) */
  float *q4_x;        /* [cap][q4_wide] each armed row's conv sample */
  size_t q4_hist_floats, q4_wide;
} Q35Rollback;

/* A grow-only scratch buffer owned by a RunState (run_state_scratch()). */
typedef struct {
  void  *p;    /* TN_SIMD_ALIGN-aligned, or NULL */
  size_t cap;  /* bytes at p */
} RunStateBuf;

typedef struct {
  /* Scratch vectors (dim) */
  float *x;   /* current activation */
  float *xb;  /* scratch after rmsnorm / attention output */
  float *xb2; /* scratch for residual branch */

  /* FFN hidden buffers (hidden_dim) */
  float *hb;  /* hidden state after gate + SiLU */
  float *hb2; /* hidden state after up projection */

  /* Attention per-head buffers */
  float *q; /* query vector (dim) */

  /* Attention scores: n_heads * max_seq_len */
  float *att;

  /* Output logits: vocab_size */
  float *logits;

  /* KV Cache — transposed: [layer][head][pos][head_dim] */
  float *key_cache;
  float *value_cache;

  /* Phase 17.7: MLA k_rope_cache — shared RoPE key cache for MLA models.
   * Layout: k_rope_cache[layer][pos * qk_rope_head_dim]
   * NULL for non-MLA models (has_mla == 0); allocated by mla_run_state_alloc(). */
  float **k_rope_cache;

  /* MLA RoPE frequency table computed for qk_rope_head_dim (NOT full head_dim).
   * freq[i] = 1/pow(rope_theta, 2i/qk_rope_head_dim) for i in [0, rope_dim/2).
   * NULL for non-MLA models. Allocated by mla_run_state_alloc(). */
  float *mla_rope_freq;

  /* Absorbed MLA (MoEConfig.mla_absorbed): one row per position and layer,
   * [normed KV latent (kv_lora_rank) | roped k_pe (qk_rope_head_dim)]:
   * mla_kv_cache[(layer * max_seq_len + pos) * (kv_lora_rank + qk_rope_head_dim)].
   * Replaces k_rope_cache and the generic key/value cache for those models;
   * NULL otherwise. Allocated by mla_run_state_alloc(). */
  float *mla_kv_cache;
  int    mla_kv_row;   /* floats per mla_kv_cache row: kv_lora_rank + qk_rope_head_dim */

  /* Precomputed RoPE frequency table: freq[i] = 1/pow(10000, 2i/head_dim) */
  float *rope_freq;
  int rope_freq_len; /* head_dim / 2 */

  /* Qwen3.5/3.6 hybrid attention state (see MoEConfig.has_linear_attn).
   * NULL for all other models. This arch's true attn_head_dim doesn't
   * divide evenly from dim/n_heads (unlike MLA's DeepSeek-Lite case), so
   * it CANNOT reuse key_cache/value_cache/rope_freq above — those are sized
   * with config_head_dim(cfg)==dim/n_heads, which is wrong here (truncates
   * to a non-integer). Allocated by q35_run_state_alloc(). Per-layer arrays
   * follow the same NULL-for-inapplicable-layer-type convention as weights.h
   * (q35_key_cache[l] is NULL for linear-attention layers and vice versa). */
  float **q35_key_cache;    /* [n_layers] full-attn: [n_kv_heads][max_seq][attn_head_dim] */
  float **q35_value_cache;  /* [n_layers] full-attn: same shape */
  float **q35_conv_state;   /* [n_layers] linear-attn: [conv_kernel-1][conv_dim] history */
  float **q35_recur_state;  /* [n_layers] linear-attn: [n_v_heads][state_size][state_size] */
  float  *q35_rope_freq;    /* [attn_rope_dim/2] shared partial-rotary freq table */
  int     q35_head_dim;     /* attn_head_dim the K/V caches above were sized with */
  /* One token's scratch (qwen35_attention.c), sized from the MoEConfig.
   * Full-attention layers: */
  float  *q35_q;            /* [2 * n_heads * attn_head_dim] [Q | gate] per head */
  float  *q35_k, *q35_v;    /* [n_kv_heads * attn_head_dim] */
  float  *q35_attn_out;     /* [n_heads * attn_head_dim] */
  /* linear-attention (Gated DeltaNet) layers: */
  float  *q35_qkv, *q35_conv_out;   /* [conv_dim] before / after the conv1d */
  float  *q35_z, *q35_core_out;     /* [ssm_inner_size] gate, recurrence output */
  float  *q35_beta, *q35_alpha, *q35_g_exp;   /* [ssm_time_step_rank] */
  Q35Rollback *q35_rb;      /* draft rows' record (speculative decoding), or NULL */

  /* Qwen3-MoE attention state (see MoEConfig.has_qk_norm). NULL for all
   * other models. Same class of fix as q35_key_cache above: this arch's
   * head_dim is independent of dim/n_heads, so it cannot reuse
   * key_cache/value_cache/rope_freq. Allocated by qwen3moe_run_state_alloc(). */
  float **qwen3moe_key_cache;    /* [n_layers] [layer's KV heads][max_seq][layer's head width] */
  float **qwen3moe_value_cache;  /* [n_layers] same shape */
  float  *qwen3moe_rope_freq;    /* [attn_head_dim/2] full-rotary freq table */
  float  *qwen3moe_q;            /* [n_heads * attn_head_dim] one token's Q */
  float  *qwen3moe_k;            /* [n_kv_heads * attn_head_dim] */
  float  *qwen3moe_v;            /* [n_kv_heads * attn_head_dim] */
  float  *qwen3moe_attn_out;     /* [n_heads * attn_head_dim] heads' outputs */
  int     qwen3moe_head_dim;     /* attn_head_dim the caches above were sized with */
  int     qwen3moe_head_dim_swa; /* a Gemma 4 sliding layer's head width, or 0 */

  /* State tracking */
  int current_pos;
  int max_seq_len;

  /* Sliding Window state for circular KV cache mapping */
  SlidingWindow sw;

  /* Phase 19: LoRA adapter active for this RunState's generation, or NULL
   * (the default -- zeroed by run_state_alloc_ex()'s memset). Not owned:
   * points at a LoRAWeights the caller loaded and outlives this RunState.
   * Read directly by attention_forward()/ffn_forward() (single-token
   * dense/GQA path only -- see docs/ai/decision-log.md for scope); every
   * other RunState in the process (RAG's embedder, vision prefill, the
   * draft model's own state, every test) simply never sets this and pays
   * zero cost. */
  const LoRAWeights *active_lora;
  /* Activation steering applied after each layer of this RunState's rows
   * (transformer/steering.h); set from GenerationParams.steer when a
   * session binds the state. Zeroed = none. */
  SteerUse steer;
  /* Phase 22-SSM: Mamba recurrent state (MoEConfig.is_ssm), NULL otherwise.
   * Allocated by mamba_state_alloc() after run_state_alloc*(); released by
   * run_state_free(). */
  struct MambaState *mamba;
  /* Nemotron-H sequence state (MoEConfig.is_nemotron_h), NULL otherwise.
   * Allocated by nemotron_h_state_alloc() after run_state_alloc*();
   * released by run_state_free(). */
  struct NemotronHState *nemo;
  struct Rwkv7State *rwkv7;          /* RWKV-7's recurrent state (transformer/rwkv7.h) */
  /* Plan 8.5: int8 KV storage for the generic dense/GQA cache (--kv-type i8).
   * When kv_type == KV_TYPE_I8, key_cache/value_cache are NULL and these hold
   * the same KV_CACHE_IDX layout as int8, plus one absmax scale per
   * (layer, kv_head, position) row at index KV_SCALE_IDX. */
  int    kv_type;
  int    kv_row_bytes;   /* quantized: data bytes per head_dim row (i8: hd, i4: hd/2) */
  int    kv_row_scales;  /* quantized: F32 scales per row (i8: 1, i4: 2*hd/32); row r's
                            data at key_cache_q + r*kv_row_bytes, scales at
                            key_scale + r*kv_row_scales, r = KV_SCALE_IDX(...) */
  tn_i8 *key_cache_q;
  tn_i8 *value_cache_q;
  float *key_scale;
  float *value_scale;
  /* Phase 31: when --kv-offload DIR is set, the generic KV buffers above are
   * carved out of one disk-backed mapping (memory/file_backed.h) instead of
   * tn_aligned_calloc; run_state_free() unmaps it. NULL otherwise. */
  void  *kv_offload_base;
  size_t kv_offload_bytes;
  /* Positions [0, kv_committed) of the generic KV cache are known resident
   * (run_state_kv_reserve); the buffers are committed lazily otherwise. */
  int    kv_committed;
  /* Paged KV (kv_cache/kv_pool.h, 2026-11-17): when kv_table is set, the
   * generic KV buffers above belong to a KvPool (not freed here) and
   * position p's rows live in block kv_table[p >> kv_block_shift]; see
   * kv_row(). NULL: the contiguous KV_CACHE_IDX layout. */
  const int *kv_table;
  int    kv_block_shift;
  size_t kv_rows_per_block;
  int    kv_row_floats;   /* paged F32: floats per pool row (KvPool.head_dim) */
  /* Paged Gemma 4 (KvPool.layer_off): layer l's rows start kv_layer_off[l]
   * floats into a block of kv_block_floats, each at the layer's own width
   * and head count. NULL: kv_row()'s uniform rows. */
  const size_t *kv_layer_off;
  size_t kv_block_floats;
  /* MoE FFN scratch (moe_ffn.c), grown on first use rather than sized at
   * allocation: run_state_alloc() has no MoEConfig, and the decoded-expert
   * matrix (dim x expert_hidden_dim floats, 11.5 MB on DeepSeek-V2-Lite) is
   * needed only for expert types without a fused kernel. Freed by
   * run_state_free(). One set per RunState, so two forward passes on two
   * RunStates never share them. */
  RunStateBuf moe_dequant;   /* one expert weight matrix decoded to F32 */
  RunStateBuf moe_gate, moe_up, moe_down;   /* [top_k][expert_hdim], [top_k][dim] */
  RunStateBuf moe_xb_q8k;    /* xb as Q8K blocks */
  RunStateBuf g4_ple;        /* Gemma 4: this token's per-layer embeddings (gemma4.h) */
  RunStateBuf g3n_alt;       /* Gemma 3n: the rows' AltUp streams past the first (gemma3n.h) */
  RunStateBuf q4_hist;       /* Qwen4: the n-gram embedding's conv history (qwen4.h) */
  int q4_prev[8];            /* Qwen4: the tokens before, newest first, -1 before the start */
  /* Qwen4's sparse attention (qwen4_qsa.h): per full-attention layer the
   * indexer's raw key of every position, then the pooled key of every
   * block (q35_run_state_alloc; NULL without an indexer). */
  float *q4_qsa;
} RunState;

/* Row index of (layer, kv_head, physical position pos) in s's generic KV
 * cache: F32 data at key_cache + row * head_dim, quantized data and scales
 * as RunState.kv_row_bytes/kv_row_scales describe. Contiguous states use
 * KV_SCALE_IDX; paged ones (kv_table) the block holding pos, whose rows are
 * [layer][kv_head][position in block]. */
static inline size_t kv_row(const RunState *s, int layer, int kv_head, int pos, int n_kv_heads) {
  if (!s->kv_table) return KV_SCALE_IDX(layer, kv_head, pos, n_kv_heads, s->max_seq_len);
  int sh = s->kv_block_shift;
  return (size_t)s->kv_table[pos >> sh] * s->kv_rows_per_block +
         ((((size_t)layer * (size_t)n_kv_heads + (size_t)kv_head) << sh) |
          (size_t)(pos & ((1 << sh) - 1)));
}

/* How many positions from pos on have their rows right after pos's row
 * (one head of one layer): the rest of the context, or of pos's block. */
static inline int kv_run(const RunState *s, int pos) {
  if (!s->kv_table) return s->max_seq_len - pos;
  int bs = 1 << s->kv_block_shift;
  return bs - (pos & (bs - 1));
}

/**
 * Allocate all RunState buffers using 64-byte aligned allocation.
 * KV cache uses transposed [layer][head][pos][dim] layout.
 */
TernaryError run_state_alloc(RunState *s, const Config *cfg, int max_seq_len);

/**
 * Same as run_state_alloc(), but when skip_kv_cache is true, key_cache/
 * value_cache are left NULL (not calloc'd at all — not a calloc-then-free,
 * see below) instead of their usual [n_layers][n_kv_heads][max_seq][head_dim]
 * sizing. run_state_alloc() is a thin wrapper calling this with false, so
 * every existing caller is unaffected.
 *
 * For Qwen3.5/3.6 hybrid models this buffer is 100% dead weight — the
 * qwen35 forward path never reads it (it uses its own correctly-sized
 * q35_key_cache/q35_value_cache instead, see q35_run_state_alloc) — but at
 * this arch's native 262144 context the generic sizing alone reaches
 * several GB. Freeing it immediately after allocating (the first fix
 * attempted here) still isn't enough: tn_aligned_calloc's explicit
 * `memset(ptr, 0, total)` forces the OS to commit real physical pages for
 * the *entire* buffer immediately (unlike libc calloc's lazy zero-page
 * optimization for large anonymous allocations), so the RSS spike happens
 * during the allocation itself, not in the (brief) window before freeing —
 * confirmed by a real near-OOM during verification, see docs/ai/mistakes.md.
 * Skipping the calloc entirely is the only way to avoid the spike.
 */
TernaryError run_state_alloc_ex(RunState *s, const Config *cfg, int max_seq_len,
                                 bool skip_kv_cache);

/* Gives s an F32 generic K/V cache in place of a --kv-type i8/i4 one, for
 * a layout whose forward writes F32 rows through key_cache (split MLA).
 * A no-op on an F32 cache, no cache, or a paged state. On failure the
 * caller frees s (run_state_free). */
TernaryError run_state_kv_f32(RunState *s, const Config *cfg);

/**
 * Free all RunState buffers.
 */
void run_state_free(RunState *s);

/* At least `bytes` of b (a RunStateBuf of s), growing it if needed; the
 * contents are not kept when it grows. NULL on allocation failure (b keeps
 * its old buffer) or for bytes == 0. */
void *run_state_scratch(RunStateBuf *b, size_t bytes);

/* Commit the generic KV cache rows (or the Qwen3 wide-head cache rows,
 * qwen3moe_key_cache, or the absorbed MLA latent rows, mla_kv_cache) for
 * positions [0, n_pos) of every layer and KV head
 * (no-op for rows already committed, disk-backed KV, or NULL caches). Contents are preserved. generate_ex() calls it with prompt +
 * max_tokens so decode never takes first-touch page faults (2026-10-19:
 * otherwise ~100 faults per token on SmolLM2-1.7B land in the decode loop;
 * the tok/s effect was within this VM's +-4% noise, but per-token latency
 * stays flat). RSS still only grows with the positions actually used. */
void run_state_kv_reserve(RunState *s, const Config *cfg, int n_pos);

/* Phase 23 (2026-10-22): give the generic (or Qwen3 wide-head, or absorbed
 * MLA latent) KV cache's committed rows back to the OS (they read back as
 * zero) and reset kv_committed to 0 — an idle parallel-serving slot's KV
 * memory is reclaimed this way. Returns the
 * number of positions released (0 for disk-backed or NULL caches, or where
 * the platform cannot release memory). Contents are lost: callers must
 * invalidate whatever indexes them (the slot's prefix cache) first. */
int run_state_kv_release(RunState *s, const Config *cfg);

/* Phase 31: async read-ahead of layer `layer`'s KV rows [0, n_pos) when the
 * cache is disk-backed (no-op otherwise). Called one layer ahead. */
void run_state_kv_prefetch_layer(const RunState *s, const Config *cfg, int layer, int n_pos);

/* ---- MLA extension (Phase 17.7) ----------------------------------------- */
#include "core/moe_config.h"

/**
 * Allocate k_rope_cache for MLA models.
 * Must be called after run_state_alloc() when mc->has_mla is true.
 * k_rope_cache[l] has (max_seq_len * mc->qk_rope_head_dim) floats.
 * No-op (returns TN_OK) when mc == NULL or mc->has_mla == 0.
 */
TernaryError mla_run_state_alloc(RunState *s, const Config *cfg,
                                  const MoEConfig *mc, int max_seq_len);
/* The same; with_kv 0 allocates the rope table only (a paged slot: its
 * caches are the batch core's pool, kv_pool_attach). */
TernaryError mla_run_state_alloc_ex(RunState *s, const Config *cfg, const MoEConfig *mc,
                                    int max_seq_len, int with_kv);

/**
 * Free k_rope_cache per-layer buffers.
 * Call before run_state_free() when has_mla was true at alloc time.
 */
void mla_run_state_free(RunState *s, int n_layers);

/* ---- Qwen3.5/3.6 hybrid attention extension ------------------------------ */

/**
 * Allocate per-layer KV cache (full-attention layers) and conv/recurrent
 * state (linear-attention layers) for Qwen3.5/3.6 hybrid models.
 * Must be called after run_state_alloc() when mc->has_linear_attn is true.
 * No-op (returns TN_OK) when mc == NULL or mc->has_linear_attn == 0.
 */
TernaryError q35_run_state_alloc(RunState *s, const Config *cfg,
                                  const MoEConfig *mc, int max_seq_len);
/* The same; with_kv 0 skips the full-attention layers' K/V and their
 * 600 MB ceiling (a paged slot: its K/V are the batch core's pool,
 * kv_pool_attach). */
TernaryError q35_run_state_alloc_ex(RunState *s, const Config *cfg, const MoEConfig *mc,
                                    int max_seq_len, int with_kv);

/**
 * Free q35_key_cache/q35_value_cache/q35_conv_state/q35_recur_state/q35_rope_freq.
 * Call before run_state_free() when has_linear_attn was true at alloc time.
 */
void q35_run_state_free(RunState *s, const Config *cfg, const MoEConfig *mc);

/* Gives s (q35_run_state_alloc state) a rollback record for up to `rows`
 * rows a step (Q35Rollback), unarmed; a no-op when it has one that large.
 * Freed by q35_run_state_free. TN_ERR_OOM leaves s without one. */
TernaryError q35_rollback_reserve(RunState *s, const Config *cfg, const MoEConfig *mc, int rows);

/* Arms s's record (q35_rollback_reserve; n at most its rows) for the rows
 * at positions [p0, p0 + n): the forward passes record them as they run
 * them, and qwen35_rollback_settle undoes the ones rejected. Returns n, or
 * 0 (unarmed) for a state without a record or an n past it. */
int q35_rollback_arm(RunState *s, int p0, int n);

/* ---- Qwen3-MoE attention extension --------------------------------------- */

/**
 * Allocate per-layer KV cache and RoPE frequency table for Qwen3-MoE models,
 * correctly sized with mc->attn_head_dim (independent of dim/n_heads).
 * Must be called after run_state_alloc() when mc->has_qk_norm is true.
 * No-op (returns TN_OK) when mc == NULL or mc->has_qk_norm == 0.
 */
TernaryError qwen3moe_run_state_alloc(RunState *s, const Config *cfg,
                                       const MoEConfig *mc, int max_seq_len);
/* with_kv 0: everything but qwen3moe_key_cache/qwen3moe_value_cache, for a
 * state whose KV lives in a KvPool (kv_pool_attach; the attention then
 * reads the pool's F32 rows of attn_head_dim through kv_row()). */
TernaryError qwen3moe_run_state_alloc_ex(RunState *s, const Config *cfg, const MoEConfig *mc,
                                         int max_seq_len, int with_kv);
/* The same with the KV of layers [l0, l1) only, each at the layer's own
 * index (a CPU part's range, backend/cpu_backend): the other layers'
 * qwen3moe_key_cache entries stay NULL. l0 == l1 is with_kv 0. */
TernaryError qwen3moe_run_state_alloc_layers(RunState *s, const Config *cfg, const MoEConfig *mc,
                                             int max_seq_len, int l0, int l1);

/**
 * Free qwen3moe_key_cache/qwen3moe_value_cache/qwen3moe_rope_freq and the
 * per-token Q/K/V/output scratch.
 * Call before run_state_free() when has_qk_norm was true at alloc time.
 */
void qwen3moe_run_state_free(RunState *s, const Config *cfg);

/* A RunState for a model the batched forward runs
 * (transformer_forward_multi_supported): run_state_alloc(), or, when
 * mc->has_qk_norm, the wide-head Qwen3 attention state
 * (qwen3moe_run_state_alloc) in place of the generic KV cache, or, when
 * mc->has_mla, the generic cache plus the MLA caches (mla_run_state_alloc),
 * or, when mc->is_ssm, the Mamba state (mamba_state_alloc) and no KV cache,
 * or, when mc->has_linear_attn, the Qwen3.5 caches and state
 * (q35_run_state_alloc) in place of the generic KV cache; for
 * mc->is_nemotron_h no KV cache (the caller adds s->nemo with
 * nemotron_h_state_alloc, which needs the weights).
 * Free with run_state_free_model() and the same mc. */
TernaryError run_state_alloc_model(RunState *s, const Config *cfg, const MoEConfig *mc,
                                   int max_seq_len);
void run_state_free_model(RunState *s, const Config *cfg, const MoEConfig *mc);

#endif /* TN_RUN_STATE_H */
