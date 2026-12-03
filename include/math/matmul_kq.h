#ifndef TN_MATMUL_KQ_H
#define TN_MATMUL_KQ_H

/*
 * matmul_kq.h: Q5_K, Q3_K and Q2_K weights against Q8K activations
 * (2026-11-20).  These k-quants were dequantized to an F32 copy at load
 * (5.8x to 12x their bytes); they now stay in the file's format and run
 * integer row dots, as Q4_K and Q6_K do.
 *
 * Each row dot computes, per 256-element block, an exact int32 sum of
 * code x activation products (scaled per sub-block), then one float
 * update in a fixed order, so the scalar, AVX2 and NEON forms give the
 * same bits.  Block layouts are ggml's (block_q5_K, block_q3_K,
 * block_q2_K); src/core/gguf_quant.c has the matching dequantizers.
 */

#include "math/matmul_q4k.h"   /* TnQ8KActBlock, tn_quantize_q8k */
#include "threading/thread_pool.h"
#include <stdint.h>

#define TN_Q5K_BYTES 176
#define TN_Q3K_BYTES 110
#define TN_Q2K_BYTES 84
#define TN_IQ4XS_BYTES 136

/* IQ4_XS (2026-12-02): 256 elements as 8 sub-blocks of 32 4-bit indices
 * into llama.cpp's kvalues_iq4nl codebook, each sub-block scaled by a
 * 6-bit (scale - 32), the block by an f16 d. It loaded as an F32 copy. */

/* Row dots: row = n_blocks 256-element blocks of the named type. */
float tn_dot_q5k_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks);
float tn_dot_q3k_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks);
float tn_dot_q2k_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks);
float tn_dot_iq4xs_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks);

/* x [n_tokens][n] -> out [n_tokens][d] for a d x n weight of GGUF type
 * gguf_type (GGUF_TYPE_Q5_K, Q3_K, Q2_K, IQ4_XS, or IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S, IQ1_M of
 * math/matmul_iq23.h; n % 256 == 0).  Each weight row
 * is read once for all tokens.  Returns 0, or -1 for an unsupported type,
 * a bad shape or OOM (out untouched). */
int parallel_matmul_kq_tokens(float *out, const float *x, const uint8_t *w, int gguf_type,
                              int n, int d, int n_tokens, ThreadPool *tp);

#endif /* TN_MATMUL_KQ_H */
