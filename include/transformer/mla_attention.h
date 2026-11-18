#ifndef TN_MLA_ATTENTION_H
#define TN_MLA_ATTENTION_H

/**
 * mla_attention.h — Phase 17.8
 *
 * Multi-head Latent Attention (MLA) forward pass for DeepSeek-style models.
 *
 * MLA decomposes Q/K/V via low-rank latent projections to reduce KV cache size:
 *
 *   q_full   = mla_wq   @ x     → split: q_nope (n_heads*nope) + q_rope (n_heads*rope)
 *   kvc      = mla_wkv_a @ x    → split: kv_latent (kv_lora_rank) + k_rope_shared (rope)
 *   kv_full  = mla_wkv_b @ kv_latent → split: k_nope (n_kv_heads*nope) + v (n_kv_heads*v_dim)
 *
 *   attn_score[h][t] = (q_nope[h] · k_nope[h][t] + q_rope[h] · k_rope[t]) / sqrt(nope+rope)
 *
 * k_rope is shared across all heads (applied once, not per-head).
 * Stored in s->k_rope_cache[layer][pos * qk_rope_head_dim].
 */

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"

/**
 * MLA attention forward pass for a single layer.
 * Only called when mc->has_mla == 1.
 * Writes result to s->x (residual-added in place).
 */
void mla_attention_forward(RunState *s, const TransformerWeights *w,
                            const Config *cfg, const MoEConfig *mc,
                            int layer, int pos, ThreadPool *tp);

/**
 * MLA attention for n_tokens rows (2026-11-17): row k is sb->x row k of
 * states[k] at position pos_arr[k], as attention_forward_multi() (attention.h).
 * MLA's KV compression is per position, so the projections run once over
 * all rows and the cache writes and reads are per row in its own state.
 * Every state needs mla_run_state_alloc()'s caches and a contiguous F32
 * generic cache (TN_ERR_UNSUPPORTED otherwise, before anything is written).
 * Q4_K and F32 projections give each row the single-token path's bits.
 */
TernaryError mla_attention_forward_rows(RunState *const *states, const int *pos_arr,
                                        SpecBatchScratch *sb, const TransformerWeights *w,
                                        const Config *cfg, const MoEConfig *mc, int layer,
                                        int n_tokens, ThreadPool *tp);

#endif /* TN_MLA_ATTENTION_H */
