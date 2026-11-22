#ifndef DAVROS_QUANT_KQUANT_H
#define DAVROS_QUANT_KQUANT_H

/*
 * quant/kquant: F32 rows to GGUF blocks (F32, F16, BF16, Q4_0, Q4_1, Q5_0,
 * Q5_1, Q8_0, Q2_K, Q3_K, Q4_K, Q5_K, Q6_K), llama.cpp's quantizers
 * (ggml-quants.c at 7d7f028) ported so the bytes are the same as
 * llama-quantize's for the same input and importance weights.
 *
 * Importance weights ("imatrix", quant/imatrix.h) are one float per input
 * column of a matrix: the mean squared activation that column sees.  With
 * them, the K-quants and the legacy 32-element types choose scales that
 * minimize the weighted error (llama.cpp's quantize_*_impl); without them
 * they use the reference algorithm (quantize_row_*_ref).  Q8_0, F16 and
 * BF16 ignore them, as llama.cpp does.
 */

#include "threading/thread_pool.h"

#include <stddef.h>
#include <stdint.h>

/* Elements per block of a GGUF type this module writes, else 0. */
int kq_type_block(int type);

/* Bytes of one row of n_per_row elements of type, or 0 if the type is not
 * one this module writes or n_per_row is not a whole number of blocks. */
size_t kq_row_size(int type, int64_t n_per_row);

/* nrow rows of n_per_row F32 values at src as type into dst
 * (nrow * kq_row_size bytes), single-threaded.  imatrix is NULL or
 * n_per_row weights used for every row.  Returns the bytes written, 0 when
 * kq_row_size is 0. */
size_t kq_quantize_rows(int type, const float *src, void *dst, int64_t nrow,
                        int64_t n_per_row, const float *imatrix);

/* A whole tensor: nrow rows, of which each run of rows_per_expert rows is
 * one expert (a 3-D MoE tensor) with its own n_per_row imatrix weights
 * (imatrix holds nrow / rows_per_expert of them); rows_per_expert 0 means
 * one matrix. */
typedef struct {
    int type;
    const float *src;
    void *dst;
    int64_t nrow, n_per_row, rows_per_expert;
    const float *imatrix;
} KqTensorArgs;

/* Quantizes a tensor over tp's threads (tp NULL: on the caller).  The bytes
 * do not depend on the thread count.  Returns the bytes written, 0 on a bad
 * type or shape (nrow must fit an int). */
size_t kq_quantize_tensor(const KqTensorArgs *a, ThreadPool *tp);

#endif /* DAVROS_QUANT_KQUANT_H */
