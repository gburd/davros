#ifndef TN_SPEC_SCRATCH_H
#define TN_SPEC_SCRATCH_H

#include <stdatomic.h>
#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"

/**
 * Phase 18 (speculative decoding): N-token-wide scratch buffers for
 * transformer_forward_batch(). Owned entirely outside RunState so every
 * existing single-token caller (vision_bridge.c, agent/output_inject.c,
 * every pre-existing test, plain generate()) is completely unaffected —
 * RunState's struct layout and memory footprint do not change. Allocated
 * once, sized by --spec-length, only when --draft-model is given.
 *
 * Layout: each buffer is row-major [n_tokens][width] (token k's row starts
 * at buf + k*width) — matches include/math/batched_matmul.h's convention,
 * so these buffers can be passed directly as batched-matmul inputs/outputs.
 *
 * k/v projection scratch reuses xb2/hb2 exactly like the single-token path
 * does (RunState.xb2 doubles as k_buf, RunState.hb2 as v_buf in
 * attention_forward() — kv_dim <= dim <= width(xb2), kv_dim <= hidden_dim
 * <= width(hb2)); the same reuse trick applies here, just N-wide.
 */
typedef struct {
    int n_tokens;
    int dim;
    int hidden_dim;
    int vocab_size;

    float *x;      /* [n_tokens][dim]        post-embedding / residual stream */
    float *xb;     /* [n_tokens][dim]        rmsnorm / attention-out scratch */
    float *xb2;     /* [n_tokens][dim]        residual branch scratch; doubles as k_buf */
    float *hb;      /* [n_tokens][hidden_dim] FFN gate; doubles as MLA kv_full/q_full */
    float *hb2;      /* [n_tokens][hidden_dim] FFN up; doubles as v_buf / MLA kv-compress */
    float *q;       /* [n_tokens][dim]        query projections (all heads) */
    /* Each row's LoRA adapter (NULL: the base model), set by the batched
     * forward passes from their rows' RunState.active_lora before the
     * layers run; any_lora 0 when every row is NULL. */
    const struct LoRAWeights **row_lora;   /* [n_tokens] */
    int any_lora;
    /* Prompt-only rows of embedding and rerank jobs (ROADMAP 3.21/5.9): when
     * row_hidden is set, transformer_forward_multi_rows (head 1) writes the
     * final-norm hidden state of each row with row_hidden[k] != 0 to
     * hidden_out, packed in row order ([dim] floats each), before the
     * classifier; the caller sets both for one step and clears them. */
    const unsigned char *row_hidden;   /* [n_tokens], or NULL */
    float               *hidden_out;
    /* Qwen4 with an MTP draft (qwen4_forward_rows): when set, each row's
     * hc streams before the head's mixer, [n_tokens][hc * dim], the MTP
     * block's trunk input. The caller sets it for one call and clears it. */
    float               *hc_res_out;
    /* A DFlash draft's taps of the target (transformer/dflash.h): when
     * tap_out is set, the batched forward copies every row's input of layer
     * tap_layer[j] (Qwen4: the mean of its hc streams) to tap_out's row k at column
     * j * dim, rows [n_tokens][n_taps * dim]. The caller sets them for one
     * call and clears tap_out. */
    const int           *tap_layer;
    int                  n_taps;
    float               *tap_out;
    /* A DFlash draft's block (transformer/dflash.h): when set, row k's
     * attention reads positions [0, attn_end[k]) of its cache instead of
     * [0, pos + 1), so the rows of one block see each other both ways (its
     * sliding window still ends at the row's own position). The caller
     * sets it for one call and clears it. */
    const int           *attn_end;
    /* A caller's stop flag (NULL: never), checked by the batched forward
     * before each layer: once it is non-zero the pass returns
     * TN_ERR_INVALID_ARGS, with the rows' KV written for the layers before
     * it only. So a long prompt's Ctrl-C (CLI prefill, --perplexity) waits
     * for one layer of a chunk, not the whole chunk (row 2-32). The caller
     * sets it for the passes it owns: a server step mixes several
     * requests, and one request's cancel must not fail the others. */
    const atomic_int *abort;
    /* No logits buffer here: transformer_forward_batch() always writes the
     * classifier output to its own explicit `logits_out` parameter (a
     * separate caller-owned [n_tokens][vocab_size] buffer, per
     * transformer/forward.h) -- an earlier revision of this struct
     * allocated an unused `logits` field here that nothing ever read or
     * wrote (2026-09-22, see docs/ai/mistakes.md); removed rather than
     * left as dead weight. */
} SpecBatchScratch;

/**
 * Allocate all buffers for a batch width of `n_tokens`. Returns TN_ERR_OOM
 * on allocation failure (all-or-nothing: any partial allocation is freed
 * before returning).
 */
TernaryError spec_batch_scratch_alloc(SpecBatchScratch *sb, const Config *cfg, int n_tokens);

/**
 * The bytes a forward pass of n_tokens rows holds beside the KV cache:
 * spec_batch_scratch_alloc's buffers, the wide-head attention's per-pass Q,
 * K, V and output rows (qwen3moe_attention_forward_batch, at the widest
 * layer), and Gemma 4's per-layer embedding rows (forward.c). The KV sizer
 * subtracts it from the room the cache may take (row 5-177: Gemma 4 31B's
 * 128-row prompt passes held about 0.2 GiB). mc may be NULL (dense).
 */
size_t spec_batch_scratch_bytes(const Config *cfg, const MoEConfig *mc, int n_tokens);

/**
 * Free all buffers. Safe to call on a zero-initialized or already-freed
 * SpecBatchScratch (idempotent).
 */
void spec_batch_scratch_free(SpecBatchScratch *sb);

#endif /* TN_SPEC_SCRATCH_H */
