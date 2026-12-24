#ifndef TN_MOE_FFN_H
#define TN_MOE_FFN_H

#include "core/config.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"
#include "transformer/moe_experts.h"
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

/*
 * moe_ffn_forward_rows for a MoE split whose device runs some experts (the
 * GPU's hot-expert cache, ROADMAP 5.4): routes every row as the host
 * does, but runs only the picks whose expert e has skip[e] == 0 (skip
 * NULL: every pick), so x gets the residual plus those picks' sum; the
 * device adds the rest. picks and weights (NULL: not wanted) get every
 * row's top_k picks and their weights, [n_rows][top_k] in pick order.
 * A skipped pick counts as a hit (moe_expert_tracking). The shared expert,
 * where there is one, runs here. Same returns as moe_ffn_forward_rows.
 */
int moe_ffn_forward_rows_partial(SpecBatchScratch *sb, int n_rows, const TransformerWeights *w,
                                 const Config *cfg, const MoEConfig *mc, int layer, ThreadPool *tp,
                                 const unsigned char *skip, int *picks, float *weights);

/*
 * moe_ffn_forward_rows with the picks of the experts ext->ext_of names run
 * by another side and summed here (moe_experts_forward_rows_ext: x gets
 * the bits moe_ffn_forward_rows gives when the other side's outputs equal
 * the CPU's), for the MoE split's GPU cache with the host's bits (row
 * 5-245). picks and weights as moe_ffn_forward_rows_partial's. Returns 0,
 * or -1 with sb->x unchanged (also for Llama 4's weight-before-FFN
 * experts, which it does not take).
 */
int moe_ffn_forward_rows_ext(SpecBatchScratch *sb, int n_rows, const TransformerWeights *w,
                             const Config *cfg, const MoEConfig *mc, int layer, ThreadPool *tp,
                             const TnMoEExternal *ext, int *picks, float *weights);

/* Expert `expert` of layer for n normed rows x: moe_expert_reference on the
 * layer's own expert table (its down bias left out); expert num_experts is
 * the layer's shared expert. 0, or -1 when the layer runs no batched
 * experts, has no such expert, or the expert's types read no Q8_K (and are
 * not all Q8_0). */
int moe_ffn_expert_reference(const TransformerWeights *w, const Config *cfg, const MoEConfig *mc,
                             int layer, int expert, const float *x, int n, void *xq, float *y);

/* 1 when moe_ffn_forward_rows_partial runs layer (the batched rows path,
 * the only one that reports picks), 0 when the layer has no fused kernels
 * (DAVROS_MOE_FUSED=0, an expert or shared-expert type without one) and
 * would fall back to rows one at a time. */
int moe_ffn_rows_partial_ok(const TransformerWeights *w, const Config *cfg, const MoEConfig *mc,
                            int layer);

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
 * Count one routed pick of expert e in layer layer (every MoE FFN path
 * calls it for each pick it runs). No-op before a reset or out of range.
 */
void moe_expert_count_hit(int layer, int e);

/**
 * Print per-layer expert utilisation summary to stderr, beside the [gen] rate.
 * Shows: total invocations, unique expert count, top-5 expert IDs.
 * Call after generation completes.
 */
void moe_expert_tracking_print(int n_layers, int num_experts);

/**
 * Free expert tracking tables (call at model unload).
 */
void moe_expert_tracking_free(void);

#endif /* TN_MOE_FFN_H */
