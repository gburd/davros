#ifndef TN_QWEN3MOE_ATTENTION_H
#define TN_QWEN3MOE_ATTENTION_H

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"

/* Largest attention shape this path accepts, well beyond real shapes
 * (Qwen3-30B-A3B: q_width 32*128 = 4096, kv_width 4*128 = 512).
 * gguf_loader.c refuses files whose head shape exceeds them (2026-11-10).
 * The scratch itself is sized from the model (qwen3moe_run_state_alloc). */
#define QWEN3MOE_MAX_Q_WIDTH   16384   /* n_heads    * head_dim */
#define QWEN3MOE_MAX_KV_WIDTH   8192   /* n_kv_heads * head_dim */
#define QWEN3MOE_MAX_HEADS       128
#define QWEN3MOE_MAX_HEAD_DIM    512

/**
 * Qwen3-MoE (e.g. Qwen3-30B-A3B) attention forward pass — plain GQA with
 * per-head RMSNorm on Q/K ("QK-norm") before RoPE, standard full rotary
 * embedding. Called from attention_forward() when mc->has_qk_norm is set.
 *
 * A dedicated function (rather than attention_forward()'s generic GQA
 * branch) is required because this arch's head_dim is independent of
 * dim/n_heads — see qwen3moe_attention.c's header comment and
 * qwen3moe_run_state_alloc() for the buffer-sizing rationale.
 */
void qwen3moe_attention_forward(RunState *s, const TransformerWeights *w,
                                 const Config *cfg, const MoEConfig *mc,
                                 int layer, int pos, ThreadPool *tp);

/**
 * Batched Qwen3 / Qwen3-MoE attention over n_tokens rows: row k belongs to
 * states[k] at position pos_arr[k] (its K/V are written to and read from
 * states[k]'s own qwen3moe cache), the contract of attention_forward_multi()
 * (attention.h). Rows may share a state (one sequence's consecutive tokens).
 * QK-norm is a per-position in-place RMSNorm with no cross-position read, so
 * this arch batches the same write-phase/read-phase way as the generic
 * dense/GQA path. Its N-wide Q/K/V scratch is allocated per call, not taken
 * from SpecBatchScratch, since q_width/kv_width are independent of
 * dim/hidden_dim (see qwen3moe_attention_forward()). Every state must have
 * qwen3moe_run_state_alloc() state; each row's adapter is sb->row_lora[k].
 */
TernaryError qwen3moe_attention_forward_rows(RunState *const *states, const int *pos_arr,
                                              SpecBatchScratch *sb,
                                              const TransformerWeights *w, const Config *cfg,
                                              const MoEConfig *mc, int layer, int n_tokens,
                                              ThreadPool *tp);

#endif /* TN_QWEN3MOE_ATTENTION_H */
