#ifndef TN_NEXTN_H
#define TN_NEXTN_H
/*
 * nextn.h: the nextn (MTP) layer DeepSeek-V3 and GLM-4.5/4.7 ship as their last block, run as a
 * speculative draft. gguf_nextn_view (core/gguf_loader.h) loads the layer as a one-layer MoE
 * model whose TransformerWeights.nextn holds the layer's input projection and norms. Its rows
 * pair each token with the trunk's final-normed hidden of the row before (llama.cpp
 * deepseek2.cpp graph_mtp, t_h_nextn): eh_proj([enorm(embedding) | hnorm(h)]) is the layer's
 * input, and the layer's own final-normed hidden feeds the next draft step.
 */

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"

/* The nextn layer over n rows: row k is token tokens[k] at pos_arr[k] of
 * states[k] (the layer's own KV), paired with h_in's row k, [n][dim].
 * h_out [n][dim] gets each row's final-normed hidden (the next step's h),
 * logits [n][vocab] each row's logits. sb (sized for n rows) is scratch;
 * its row_hidden and hidden_out are kept. */
TernaryError nextn_rows(const int *tokens, const float *h_in, float *h_out,
                        RunState *const *states, const int *pos_arr, int n, SpecBatchScratch *sb,
                        const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                        ThreadPool *tp, float *logits);

#endif /* TN_NEXTN_H */
