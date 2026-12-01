#ifndef TN_MOE_FFN_H
#define TN_MOE_FFN_H

#include "core/config.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"
#include <stdint.h>

/**
 * moe_ffn_forward — Execute the MoE FFN for one token in one layer.
 * Returns TN_OK, or TN_ERR_UNSUPPORTED with s->x unchanged when a layer that
 * has only the fused executor's path (Llama 4) cannot run on it.
 */
TernaryError moe_ffn_forward(RunState              *s,
                             const TransformerWeights *w,
                             const Config          *cfg,
                             const MoEConfig       *mc,
                             int                    layer,
                             ThreadPool            *tp);

/*
 * The MoE FFN of one layer for n_rows rows at once (sb->x [n_rows][dim], in
 * place, as ffn_forward_batch): RMSNorm and routing per row, then each
 * expert any row picked runs once over the rows that picked it, the shared
 * expert once over all rows (moe_experts_forward_rows). Each row gets the
 * bits moe_ffn_forward gives it alone. Uses sb->xb and sb->xb2. Returns 0,
 * or -1 with sb->x unchanged when a layer's expert types have no fused
 * kernel, DAVROS_MOE_FUSED=0, or on allocation failure: the caller then
 * runs the rows one at a time.
 */
int moe_ffn_forward_rows(SpecBatchScratch *sb, int n_rows, const TransformerWeights *w,
                         const Config *cfg, const MoEConfig *mc, int layer, ThreadPool *tp);

/* 0 when DAVROS_MOE_FUSED=0 turns the fused expert kernels off (the
 * per-expert loops run instead), else 1. Read once. */
int moe_fused_enabled(void);

/* ---- Expert hit tracking (Phase 17 diagnostics) ---- */

/**
 * Reset expert hit counters before a new prompt.
 * n_layers × num_experts matrix, all zeroed.
 * No-op when expert tracking is disabled or not compiled for MoE.
 */
void moe_expert_tracking_reset(int n_layers, int num_experts);

/**
 * Print per-layer expert utilisation summary to stdout.
 * Shows: total invocations, unique expert count, top-5 expert IDs.
 * Call after generation completes.
 */
void moe_expert_tracking_print(int n_layers, int num_experts);

/**
 * Free expert tracking tables (call at model unload).
 */
void moe_expert_tracking_free(void);

#endif /* TN_MOE_FFN_H */
