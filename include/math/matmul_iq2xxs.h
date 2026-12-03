#ifndef TN_MATMUL_IQ2XXS_H
#define TN_MATMUL_IQ2XXS_H

/*
 * IQ2_XXS weights against Q8K activations (2026-11-17), for the routed and
 * shared experts of Nemotron-3.5-Bolt, which are used in place from the
 * mmap (dequantized to F32 they would need about 300 GB).
 *
 * A 256-weight super-block is 66 bytes: an fp16 scale d, then eight
 * 32-weight groups of 8 bytes. In group g, bytes 0..3 index the 256-entry
 * grid (tn_iq2xxs_grid, 8 magnitudes each) for weights 8l..8l+7, and the
 * little-endian u32 at bytes 4..7 holds four 7-bit sign indices (bits
 * 7l..7l+6) and a 4-bit scale ls (bits 28..31). The eighth sign of each
 * 8-weight run is the parity of the other seven. Weight value:
 *   d * (0.5 + ls) * 0.25 * grid * sign
 * (llama.cpp ggml-quants.c dequantize_row_iq2_xxs).
 *
 * The dot is llama.cpp's ggml_vec_dot_iq2_xxs_q8_K: per group an exact
 * int32 of grid * sign * q8, times (2 ls + 1); per super-block the sum of
 * those times d * d_act; the row's sum times 0.125. Both paths below give
 * the same integers; the float sums differ only in summation order.
 */

#include "math/matmul_q4k.h"
#include <stdint.h>

#define TN_IQ2XXS_BYTES 66

/* A 7-bit sign index (IQ2_XXS, IQ2_XS, IQ3_XXS) as eight +1/-1 bytes, byte j for weight j:
 * bit j of the index, or the parity of the index for j = 7, selects -1 (llama.cpp's
 * keven_signs_q2xs). For _mm256_sign_epi8 on the activations. */
extern const uint64_t tn_iq_even_signs[128];

/* IQ1_S (2026-12-03, for MoE experts: MiniMax-M2's small quants, row
 * 5-106): 50 bytes a 256-weight super-block, an fp16 d, 32 grid-index low
 * bytes and 8 u16 qh (per 32-weight sub-block: bits 3l..3l+2 the high bits
 * of group l's 11-bit index into tn_iq1s_grid, 12-14 a scale ls, 15 the
 * sign of the shared delta 0.125). Weight value: d (2 ls + 1) (grid +-
 * 0.125). The dot is llama.cpp's ggml_vec_dot_iq1_s_q8_K: per sub-block
 * the exact int32 sum of grid * q8 and the q8 sum (two bsums), each times
 * (2 ls + 1); per super-block d * d_act * (isum + delta * qsum). */
#define TN_IQ1S_BYTES 50
float tn_dot_iq1s_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);

/* TQ1_0 (2026-12-03, also row 5-106): ternary, 54 bytes a 256-weight block
 * (core/gguf_quant.h tn_tq1_0_digit has the layout). Per block the exact
 * int32 sum of digit * q8, times d * d_act, summed in block order. */
#define TN_TQ1_0_BYTES 54
float tn_dot_tq1_0_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);

/* One row of n_blocks super-blocks dotted with n_blocks Q8K blocks. */
float tn_dot_iq2xxs_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);
/* The same dot of one row against n_acts activation vectors, out[t] for
 * acts[t] (2026-12-03, row 5-72: prefill of the routed experts): the grid
 * and sign gathers, which depend on the row only, run once per group pair
 * for up to four vectors. Each out[t] has the bits of
 * tn_dot_iq2xxs_q8k(row, acts[t], n_blocks). */
void tn_dot_iq2xxs_q8k_multi(const uint8_t *row, const TnQ8KActBlock *const *acts, int n_acts,
                             int n_blocks, float *out);
/* The scalar reference of the same dot (tests). */
float tn_dot_iq2xxs_q8k_scalar(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);

#endif /* TN_MATMUL_IQ2XXS_H */
