#ifndef TN_Q6K_AMX_H
#define TN_Q6K_AMX_H
/*
 * Q6_K x Q8K GEMM tiles on Intel AMX (TDPBSSD), 2026-11-29.
 *
 * One unit is 16 Q6_K weight rows (GGUF layout, in place) against groups of
 * 16 tokens. Q6_K scales every 16 elements, so one tile product covers one
 * 16-element scale group: the A tile is the 16 tokens' 16 activation bytes
 * of that group, read in place from the Q8K blocks; the B tile is the 16
 * rows' codes of the group as q - 32 (signed, so no bias term), in the VNNI
 * order, decoded once per unit and call. Each group's int32 product is
 * multiplied by its scale in int32, which gives the row dot's exact block
 * sum, and the float step per block is the row dot's own C expression
 * (dot += dw * d_a * (float)isum), so every result has the bits of
 * tn_dot_q6k_row_q8k at any batch size.
 *
 * Built into x86-64 Linux builds with gcc >= 11 or clang >= 12 (target
 * attributes); runs only where tn_q8_0_amx_ok() says so. Elsewhere the
 * functions are stubs.
 */
#include "math/matmul_q4k.h"
#include <stddef.h>
#include <stdint.h>

/* Bytes of one thread's scratch for a unit of nb blocks (64-byte aligned). */
size_t tn_q6k_amx_scratch_bytes(int nb);

/* Per thread, around a run of tn_q6k_amx_unit calls: the tile configuration
 * of this kernel (not the Q8_0 one), and its release. */
void tn_q6k_amx_begin(void);
void tn_q6k_amx_end(void);

/* out[t * out_stride + r] for the 16 rows at w (row r at w + r * row_bytes)
 * and the tokens [0, 16 * n_groups) of acts ([tokens][nb]). */
void tn_q6k_amx_unit(const uint8_t *w, size_t row_bytes, int nb, const TnQ8KActBlock *acts,
                     int n_groups, float *out, size_t out_stride, void *scratch);

#endif /* TN_Q6K_AMX_H */
