#ifndef TN_MXFP4_DOT_H
#define TN_MXFP4_DOT_H

/*
 * MXFP4 (GGML type 39, GPT-OSS's expert weights, 2026-11-20).
 *
 * A block holds 32 weights in 17 bytes: one E8M0 exponent e, then 16 bytes
 * of E2M1 codes, weight j < 16 in the low nibble of qs[j] and weight j + 16
 * in its high nibble. Weight = tn_kvalues_fp4[code] * 2^(e - 128), the
 * halved scale matching the doubled code values (llama.cpp
 * dequantize_row_mxfp4, ggml_e8m0_to_fp32_half).
 *
 * The row dot takes the activation quantized to Q8_0 blocks (math/q8_0_act.h),
 * as llama.cpp's ggml_vec_dot_mxfp4_q8_0 does: MXFP4's block is 32 wide too.
 */

#include "math/q8_0_act.h"
#include <stddef.h>
#include <stdint.h>

#define TN_MXFP4_BLOCK 32
#define TN_MXFP4_BYTES 17

/* 2^(e - 128) for an E8M0 byte, as llama.cpp's ggml_e8m0_to_fp32_half. */
float tn_e8m0_half_to_f32(uint8_t e);

/* row . a over n_blocks MXFP4 blocks of row and Q8_0 activation blocks of a.
 * vnni: tn_q8_0_act_vnni_ok() (math/q8_0_act.h); every value gives the
 * same bits. */
float tn_dot_mxfp4_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks, int vnni);

/* out[k] = row . acts[k] for k < n_acts: tn_dot_mxfp4_q8_0's bits for each,
 * with the row's codes decoded once for several activations (an expert's
 * uses in a prompt step). */
void tn_dot_mxfp4_q8_0_multi(const uint8_t *row, const TnQ8_0ActBlock *const *acts, int n_acts,
                             int n_blocks, int vnni, float *out);

/* n_elems weights (a multiple of 32) to F32. */
void tn_dequant_mxfp4(float *out, const void *data, size_t n_elems);

#endif /* TN_MXFP4_DOT_H */
