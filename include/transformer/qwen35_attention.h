#ifndef TN_QWEN35_ATTENTION_H
#define TN_QWEN35_ATTENTION_H

#include "core/config.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"

/* Largest shape qwen35_attention.c accepts (Bonsai-27B's largest is
 * q_full = 12288, conv_dim = 10240). gguf_loader.c refuses files whose
 * shape exceeds them (2026-11-10). The per-token scratch is sized from the
 * model (q35_run_state_alloc); Q35_MAX_HEAD_DIM also bounds two stack
 * arrays of the recurrence. */
#define Q35_MAX_Q_WIDTH   16384   /* 2 * n_heads * head_dim ([Q | gate]) */
#define Q35_MAX_KV_WIDTH   8192   /* n_kv_heads * head_dim; ssm.inner_size */
#define Q35_MAX_CONV_DIM  16384   /* 2 * group_count * state_size + inner_size */
#define Q35_MAX_HEADS       128   /* ssm.time_step_rank (value heads) */
#define Q35_MAX_HEAD_DIM    512   /* ssm.state_size */

/**
 * Qwen3.5/3.6 hybrid attention forward pass — dispatches per-layer to either
 * the full-attention (GQA + QK-norm + partial-rotary + sigmoid output gate)
 * or linear-attention (Gated DeltaNet: causal conv1d + gated delta-rule
 * recurrence + SiLU output gate) sub-path, per q35_layer_is_full_attn().
 * Called from attention_forward() when mc->has_linear_attn is set.
 */
void qwen35_attention_forward(RunState *s, const TransformerWeights *w,
                               const Config *cfg, const MoEConfig *mc,
                               int layer, int pos, ThreadPool *tp);

/**
 * Qwen3.5/3.6 hybrid attention over n_tokens rows (2026-12-01, ROADMAP 3.1):
 * row k belongs to states[k] at position pos_arr[k], the contract of
 * attention_forward_multi() (attention.h); rows of one state come in
 * position order. The projections run once over all rows; QK-norm, rotary,
 * the KV writes and reads, the conv, the delta-rule recurrence and the gated
 * norm run per row in that row's own state, through the code the one-row
 * path runs. A row at position 0 clears its state's linear-attention layer
 * first. Every state needs q35_run_state_alloc() state. Returns
 * TN_ERR_INVALID_ARGS for a state without it, TN_ERR_OOM when the rows'
 * scratch cannot be had.
 */
TernaryError qwen35_attention_forward_rows(RunState *const *states, const int *pos_arr,
                                           SpecBatchScratch *sb, const TransformerWeights *w,
                                           const Config *cfg, const MoEConfig *mc, int layer,
                                           int n_tokens, ThreadPool *tp);

/* Ends s's armed rollback record (q35_rollback_arm, run_state.h) after
 * the step that ran its rows: s's linear-attention state becomes the state
 * after the first `keep` of them (0: the state before p0; the record's n:
 * all), with the bits running only those rows would give. Every armed row
 * must have run. The full-attention layers' K/V past the kept rows stays,
 * to be written over. A no-op for a state with no record armed. */
void qwen35_rollback_settle(RunState *s, const Config *cfg, const MoEConfig *mc, int keep);

/* NEOX (rotate-half) rotary of v's first rope_dim values at pos, freq the
 * rope_dim / 2 frequencies (RunState.q35_rope_freq); the full-attention
 * layers' and Qwen4's indexer's rotation. */
void rope_apply_neox_partial(float *v, const float *freq, int rope_dim, int pos);

#endif /* TN_QWEN35_ATTENTION_H */
