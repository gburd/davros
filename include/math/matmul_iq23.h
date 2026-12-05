#ifndef TN_MATMUL_IQ23_H
#define TN_MATMUL_IQ23_H

/*
 * IQ3_XXS, IQ3_S, IQ2_XS, IQ2_S and IQ1_M row dots on Q8K activations (row 5-95, part 2):
 * these types ran as F32 copies of the dequantized weights (4-8x the file's bytes).
 *
 * Each is llama.cpp's ggml_vec_dot_<type>_q8_K (ggml-cpu/quants.c, the generic form): per
 * 32-weight sub-block (IQ1_M: per 16) an exact int32 sum of grid * sign * q8, times the
 * sub-block's odd scale (2 ls + 1); per 256-weight super-block that sum times d * d_act, in
 * block order; the row's sum times the type's constant (IQ2_XS, IQ2_S 0.125, IQ3_XXS 0.25).
 * IQ1_M's delta term (llama.cpp's sumi2 * IQ1M_DELTA, 1/8) is folded into its decoded
 * weights (8 g + delta sign), and its 1/8 into the row constant: the same real sum, one
 * integer per block. The float step per block is fixed, (d * d_act) * isum, then the add,
 * neither fused. The AVX2 and NEON paths decode each group of 8 weights to int8 (grid times
 * sign) and sum it against the activations. They give the scalar path's integers and take
 * the same float steps in the same order, so all three return the same bits.
 *
 * Layouts (llama.cpp ggml-common.h; core/gguf_quant.c's dequantizers):
 *   IQ2_XS  74 B: f16 d, u16 qs[32] (9-bit grid index, 7-bit sign index), u8 scales[8]
 *   IQ2_S   82 B: f16 d, u8 qs[32] (grid index low bytes), u8 signs[32], u8 qh[8], u8 scales[8]
 *   IQ3_XXS 98 B: f16 d, u8 qs[64] (grid indices), u32 per sub-block (4 sign indices, ls)
 *   IQ3_S  110 B: f16 d, u8 qs[64], u8 qh[8], u8 signs[32], u8 scales[4]
 *   IQ1_M   56 B: u8 qs[32], u8 qh[16], u16 scales[4] (3-bit scales; the f16 d in the top
 *                 nibbles)
 */

#include "math/matmul_q4k.h"
#include <stdint.h>

#define TN_IQ2XS_BYTES 74
#define TN_IQ2S_BYTES 82
#define TN_IQ3XXS_BYTES 98
#define TN_IQ3S_BYTES 110
#define TN_IQ1M_BYTES 56

float tn_dot_iq2xs_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);
float tn_dot_iq2s_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);
float tn_dot_iq3xxs_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);
float tn_dot_iq3s_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);
float tn_dot_iq1m_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);

/* Rows per prompt unit (tn_iq23_unit): one decode of 16 rows serves every token. */
#define TN_IQ23_UNIT_ROWS 16

/* Bytes of one participant's tn_iq23_unit scratch for rows of n_blocks super-blocks. */
size_t tn_iq23_unit_scratch_bytes(int n_blocks);

/* nr <= TN_IQ23_UNIT_ROWS rows (row r at w + r * row_bytes) of a matmul_kq type this file
 * decodes (the five above, IQ2_XXS, IQ1_S and IQ4_XS) against nt tokens (token t's
 * n_blocks blocks at acts + t * n_blocks): out[t * out_stride + r]. The rows are decoded
 * once into scratch (tn_iq23_unit_scratch_bytes), then dotted with every token in register
 * tiles. Every result has the bits of the type's row dot. */
void tn_iq23_unit(int gguf_type, const uint8_t *w, size_t row_bytes, int nr,
                  const TnQ8KActBlock *acts, int n_blocks, int nt, float *out,
                  size_t out_stride, void *scratch);

/* The row dot of any type tn_iq23_unit decodes, IQ2_XXS and IQ1_S included (row 5-136: the
 * dense projections of those two). NB: matmul_iq2xxs.h's tn_dot_iq2xxs_q8k and
 * tn_dot_iq1s_q8k, which the MoE experts run, round differently; a dense projection takes
 * this one, so its decode and its prompt units agree bit for bit. */
float tn_dot_iq23_q8k(int gguf_type, const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);

/* The same dots on the plain C path (tests compare the SIMD paths with these). */
float tn_dot_iq23_q8k_scalar(int gguf_type, const uint8_t *row, const TnQ8KActBlock *a,
                             int n_blocks);

#endif /* TN_MATMUL_IQ23_H */
