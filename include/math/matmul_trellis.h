#ifndef TN_MATMUL_TRELLIS_H
#define TN_MATMUL_TRELLIS_H

/*
 * Trellis-coded weights (quant/trellis.h) times F32 activations
 * (2026-11-22).  y = diag(scale) T (R x): each token's x is rotated once
 * (quant/rht.h), then every row walks its packed bit stream and sums
 * table[state_j] * x'_j.  The design follows LookAtMyQuant's decode
 * kernels (runtime_mlx/fast_q35.py, runtime_cuda/inkling/gemv.py; MIT,
 * Copyright (c) 2026 Shin Megami Boson; see NOTICE): a chunk of columns
 * reads one window of the stream and extracts each 12-bit state with fixed
 * shifts.  Here a chunk is 8 columns: one unaligned 64-bit load of the
 * stream, then (AVX2) one 32-bit variable shift and one 8-lane gather from
 * the 16 KB table, two rows at a time so their gathers overlap, or (NEON)
 * eight lane loads.
 *
 * Several tokens (prefill, batched decode): each row is decoded once to
 * F32 (tr_decode_row's values) and dotted with every token's rotated x, so
 * the stream is read once per batch.  A token's result does not depend on
 * how many tokens share the call (both paths sum the same products in the
 * same order).
 */

#include "quant/trellis.h"
#include "threading/thread_pool.h"

/* out[t][0..d) = W x[t] for t < n_tokens; x is [n_tokens][n].  The
 * matrix's input width n must have a Hadamard construction (tr_rht_factor:
 * true of every matrix the encoder and the converter produce).  Rows are
 * split across tp (NULL: the caller).  Returns 0, -1 for a bad shape or an
 * allocation failure (out untouched).  Any thread may call it. */
int tr_matmul(float *out, const float *x, const TrMatrix *m, int n_tokens, ThreadPool *tp);

/* The same with the scalar row kernel (tests). */
int tr_matmul_scalar(float *out, const float *x, const TrMatrix *m, int n_tokens,
                     ThreadPool *tp);

#endif /* TN_MATMUL_TRELLIS_H */
