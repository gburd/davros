#ifndef TN_MATMUL_NVFP4_H
#define TN_MATMUL_NVFP4_H

/*
 * NVFP4 weights (GGML type 40) against Q8_0 activations (2026-11-17), for
 * the Mamba-2 projections of Nemotron-H.
 *
 * A block holds 64 weights in 36 bytes: d[4], one UE4M3 scale per 16
 * weights, then qs[32], 4-bit E2M1 codes. In sub-block s, weight j < 8 is
 * the low nibble of qs[8s + j] and weight j >= 8 the high nibble of
 * qs[8s + j - 8]; its value is kvalues_fp4[code] * tn_ue4m3_half_to_f32(d[s])
 * (llama.cpp ggml-common.h block_nvfp4, ggml-quants.c dequantize_row_nvfp4).
 * A tensor also carries one F32 scale (`<name>.scale`) that multiplies the
 * matmul's output (llama.cpp build_lora_mm's w_s).
 *
 * The dot follows ggml_vec_dot_nvfp4_q8_0: exact int32 sums per sub-block,
 * each scaled by the weight and activation scales. Activations are this
 * engine's Q8_0 blocks (math/q8_0_act.h), two per NVFP4 block.
 */

#include "math/q8_0_act.h"
#include "threading/thread_pool.h"
#include <stdint.h>

#define TN_NVFP4_BLOCK 64
#define TN_NVFP4_BYTES 36

/* E2M1 code -> doubled value (llama.cpp kvalues_fp4). */
extern const int8_t tn_kvalues_fp4[16];

/* One row of n_blocks NVFP4 blocks dotted with 2 * n_blocks Q8_0
 * activation blocks. */
float tn_dot_nvfp4_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks);
/* The scalar reference of the same dot (tests). */
float tn_dot_nvfp4_q8_0_scalar(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks);

/*
 * out[k][0..d) = scale * W x[k] for k < n_tokens, W a d x n NVFP4 matrix
 * (n % 64 == 0), x [n_tokens][n]. Each token is quantized once; each weight
 * row is read once for all tokens and the rows are split across the pool.
 * A token's result does not depend on n_tokens. Returns 0, or -1 for a bad
 * shape or an allocation failure (out untouched). Any thread may call it.
 */
int parallel_matmul_nvfp4(float *out, const float *x, const uint8_t *w, float scale,
                          int n, int d, int n_tokens, ThreadPool *tp);

#endif /* TN_MATMUL_NVFP4_H */
