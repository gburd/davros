#ifndef TN_DFLASH_H
#define TN_DFLASH_H
/*
 * dflash.h: a DFlash block-diffusion draft (Chen, Liang, Liu, ICML 2026; llama.cpp
 * src/models/dflash.cpp, z-lab's modeling_dflash.py), the draft model of a
 * --draft-model file of arch "dflash".
 *
 * The draft is a short Qwen3-shaped stack that drafts a whole block per pass. Its
 * KV cache holds one context row per token the target kept: the target's inputs
 * of the draft's tap layers (DflashWeights.tap_layer), side by side, projected by
 * fc to the draft's width and RMS-normed, then each layer's own K and V
 * projection (K normed and rotated at the row's position) of that one vector.
 * To draft after position pos, the block [the token at pos, MASK x (B - 1)] runs
 * at positions pos .. pos + B - 1 over that cache: each block row's Q, K and V
 * come from the row, its attention reads the context rows before pos and every
 * row of the block (both ways, unless the file says causal), and block row j's
 * argmax through the target's head is the draft of position pos + j. The
 * block's own K and V sit at positions pos .. in the cache only for the pass:
 * the next injection writes the kept rows' context over them.
 *
 * The draft has no embedding or head: dflash_bind() lends it the target's.
 */

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"

/* The draft's weights with the target's embedding and classifier fields
 * (dc's vocab must be tc's). out is a shallow copy: it frees nothing. */
void dflash_bind(TransformerWeights *out, const TransformerWeights *draft,
                 const TransformerWeights *target);

/* NULL when a draft of config dc and weights dw can draft for a target of
 * config tc (taps within its layers, the same vocab), else why not. */
const char *dflash_check(const Config *dc, const TransformerWeights *dw, const Config *tc);

/* The context rows of n kept target rows: row k (position pos_arr[k] of
 * states[k], the draft's KV) from taps' row k, [n][n_taps * target dim].
 * sb (the draft's scratch, sized for n rows) is scratch. */
TernaryError dflash_inject(const float *taps, int tdim, const int *pos_arr,
                           RunState *const *states, int n, SpecBatchScratch *sb,
                           const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                           ThreadPool *tp);

/* Copies the context rows of positions [0, n) of draft state src into dst
 * (another state of the same draft config and max_seq_len): what
 * dflash_inject wrote there, so dst drafts after them as src would. */
void dflash_context_copy(RunState *dst, const RunState *src, int n, const Config *cfg);

/* One block pass for each of n_blocks sessions: block b is the token
 * anchor[b] at position pos0[b] of states[b] and B - 1 mask tokens after
 * it, B the file's block size. drafts[b * (B - 1) + j] gets the argmax
 * of block row j + 1 for the first want[b] rows (at most B - 1). sb is
 * sized for n_blocks * B rows; logits [n_blocks * (B - 1)][vocab] is
 * scratch. The caller reserves the states' KV to pos0 + B. */
TernaryError dflash_propose(const int *anchor, const int *pos0, const int *want,
                            RunState *const *states, int n_blocks, SpecBatchScratch *sb,
                            const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                            ThreadPool *tp, float *logits, int *drafts);

#endif /* TN_DFLASH_H */
