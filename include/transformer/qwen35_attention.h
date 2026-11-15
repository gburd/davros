#ifndef TN_QWEN35_ATTENTION_H
#define TN_QWEN35_ATTENTION_H

#include "core/config.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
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

#endif /* TN_QWEN35_ATTENTION_H */
