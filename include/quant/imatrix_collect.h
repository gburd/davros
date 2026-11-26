#ifndef DAVROS_QUANT_IMATRIX_COLLECT_H
#define DAVROS_QUANT_IMATRIX_COLLECT_H

/*
 * quant/imatrix_collect: `davros --model m.gguf --imatrix-collect text.txt
 * --imatrix-out imatrix.gguf`, llama-imatrix's measurement on davros's CPU
 * forward pass.  The text is cut into chunks of n_ctx tokens (the first of
 * each replaced by BOS when the model adds one), every token of a chunk
 * runs through the batched forward from position 0, and the input rows of
 * every attention and FFN projection are summed per column (x^2, x) with
 * the row count.  The result is llama.cpp's GGUF imatrix.
 *
 * The measurement rides on tn_imatrix_hook (transformer/
 * dense_matmul_dispatch.h), NULL outside this mode.  MoE layers: each
 * routed expert's inputs go to its own matrix of the stacked
 * ffn_{gate,up,down}_exps entry (llama-imatrix's per-expert counts), a
 * shared expert's to ffn_{gate,up,down}_shexp; an expert no row picked
 * keeps a count of 0.  MLA (DeepSeek-V2) models are refused.
 */

#include "core/config.h"
#include "core/error.h"
#include "core/gguf_reader.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "quant/imatrix.h"
#include "threading/thread_pool.h"

#include <stdatomic.h>

typedef struct {
    int n_ctx;                 /* tokens per chunk (llama-imatrix -c, default 512) */
    int max_chunks;            /* 0: every whole chunk */
    int bos_token;             /* < 0: keep each chunk's first token */
    const char *dataset;       /* the text file's name, stored in the imatrix */
    const atomic_int *abort;   /* non-NULL: stop when it reads non-zero */
} ImatCollectOptions;

/* Runs the chunks of tokens through the model and fills *out (zeroed
 * first).  hdr is the model's GGUF header (it names the fused tensors).
 * progress (may be NULL) is called after each chunk. */
TernaryError imatrix_collect(const int *tokens, int n_tokens, const ImatCollectOptions *opt,
                             const GGUFHeader *hdr, const Config *cfg,
                             const TransformerWeights *w, RunState *s, const MoEConfig *mc,
                             ThreadPool *tp, void (*progress)(int chunk, void *user), void *user,
                             ImatSet *out);

#endif /* DAVROS_QUANT_IMATRIX_COLLECT_H */
