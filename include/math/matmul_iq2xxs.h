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

/* One row of n_blocks super-blocks dotted with n_blocks Q8K blocks. */
float tn_dot_iq2xxs_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);
/* The scalar reference of the same dot (tests). */
float tn_dot_iq2xxs_q8k_scalar(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);

#endif /* TN_MATMUL_IQ2XXS_H */
