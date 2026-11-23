#ifndef DAVROS_QUANT_TRELLIS_HESSIAN_H
#define DAVROS_QUANT_TRELLIS_HESSIAN_H

/*
 * quant/trellis_hessian: the inputs' second moment H = sum x x^T of every
 * attention and FFN projection, measured on a calibration text through the
 * source model's batched CPU forward pass (2026-11-23), for block LDLQ
 * (quant/trellis.h tr_encode_ldlq).  One H per input of a layer: the
 * attention input (q, k, v), the attention output (o), the FFN input (gate,
 * up) and the down projection's input.  They are large (ffn_down: hidden^2
 * floats), so a pass collects a range of layers and the caller encodes
 * those before the next pass.
 *
 * shortcut: H comes from the full-precision model, not re-measured after
 * the layers before are quantized (LookAtMyQuant's sequential order); the
 * fit mode can add that.  The rows ride on tn_imatrix_hook, so one
 * collection (or --imatrix-collect) runs at a time in a process.
 */

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "threading/thread_pool.h"

#define TRH_PER_LAYER 4    /* attn input, attn output, FFN input, down input */

/* The source model and its calibration tokens, borrowed. */
typedef struct {
    const Config *cfg;
    const TransformerWeights *w;
    const MoEConfig *mc;
    RunState *s;
    const int *tokens;     /* n_chunks * n_ctx tokens; the first of each chunk is replaced by BOS */
    int n_ctx, n_chunks, bos;
} TrhSource;

/* 1 when src can be measured (a dense model on the batched forward). */
int trh_supported(const TrhSource *src);

/* Which input of its layer a projection reads: 0..3, or -1 for a tensor
 * name that is not an attention or FFN projection (blk.N.attn_q.weight
 * ..., a fused attn_qkv).  *layer gets N. */
int trh_input_of(const char *name, int *layer);

/* Input width of input i (0..3) of a layer. */
int trh_input_width(const Config *cfg, int i);

/* Bytes the H of layers [l0, l1) take. */
size_t trh_bytes(const Config *cfg, int l0, int l1);

/* Runs every chunk through the model and returns the H of layers [l0, l1)
 * as h[(l - l0) * TRH_PER_LAYER + i] (n x n floats, symmetric, malloc'd;
 * the caller frees each and h).  TN_OK, TN_ERR_OOM, TN_ERR_UNSUPPORTED, or
 * the forward pass's error. */
TernaryError trh_collect(const TrhSource *src, int l0, int l1, ThreadPool *tp, float ***h);

#endif /* DAVROS_QUANT_TRELLIS_HESSIAN_H */
