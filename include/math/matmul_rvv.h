#ifndef TN_MATMUL_RVV_H
#define TN_MATMUL_RVV_H

/*
 * matmul_rvv.h: RISC-V Vector (RVV 1.0) row kernels for the decode
 * types: Q8_0, Q4_K, Q6_K and F16 (2026-11-24); Q4_0, Q4_1, Q5_0, Q5_1,
 * Q5_K, Q3_K and Q2_K (2026-11-25).
 *
 * src/math/matmul_rvv.c is built with -march=rv64gcv_zvfhmin while the rest
 * of a riscv64 build stays at RV64GC, so these must be called only when
 * tn_cpu_use_rvv() said yes on the dispatching thread (and, for the F16
 * kernel, the CPU also has Zvfhmin).  The callers pass that choice down as
 * the kernels' existing level argument (q8_0_act.c's vnni, matmul_q4k.c's
 * vnni), a field of their task arguments (matmul_f16.c), or, for Q6_K,
 * whose row dot has no level argument, tn_cpu_use_rvv() per row, and for
 * Q5_K, Q3_K and Q2_K per block (a cached flag).
 *
 * The integer dots compute the scalar path's integer block sums exactly
 * and then apply its float formula in its order, so their results equal
 * the scalar kernels' bit for bit.  The Q5_K and Q2_K entries are block
 * dots: matmul_kq.c keeps the scale decoding and the float update.  Q3_K
 * has a row dot (2026-12-01) that decodes its scales itself.
 * The F16 row dot accumulates in vector lanes and differs from the scalar
 * sum by rounding only.
 *
 * Off RISC-V (or with a compiler without RVV) the functions do not exist.
 */

#include "core/platform.h"
#include "math/matmul_q4k.h"
#include "math/matmul_q6k.h"
#include "math/q8_0_act.h"
#include <stdint.h>

#if TN_ARCH_RISCV
float tn_rvv_dot_q8_0_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks);
float tn_rvv_dot_q4_0_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks);
float tn_rvv_dot_q4_1_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks);
float tn_rvv_dot_q5_0_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks);
float tn_rvv_dot_q5_1_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int n_blocks);
float tn_rvv_dot_q4k_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);
float tn_rvv_dot_q6k_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);
/* One Q4_K row against nt <= 4 tokens; out[t] is tn_rvv_dot_q4k_q8k of
 * token t, bit for bit (the scale decode and nibble loads shared). */
void tn_rvv_dot_q4k_q8k_multi4(const uint8_t *row, const TnQ8KActBlock *const *acts, int nt,
                               int n_blocks, float *out);
/* The same for Q6_K: out[t] is tn_rvv_dot_q6k_q8k of token t, bit for bit. */
void tn_rvv_dot_q6k_q8k_multi4(const uint8_t *row, const TnQ8KActBlock *const *acts, int nt,
                               int n_blocks, float *out);
float tn_rvv_dot_q3k_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);
/* One 256-element block: sum of sc[sub] * code * a (Q5_K), and of
 * s[sub] * 2-bit code * a (Q2_K). */
int32_t tn_rvv_q5k_block_dot(const uint8_t *qh, const uint8_t *qs, const uint8_t *sc,
                             const int8_t *a);
int32_t tn_rvv_q2k_block_dot(const uint8_t *qs, const int *s, const int8_t *a);
/* out[i] = dot(row i of w, x) for rows [start, end); w is d x n F16.
 * It has a vector body only where matmul_rvv.c's compiler has Zvfhmin's f16
 * vector intrinsics (clang 17+, gcc 14+; gcc 13 defines __riscv_zvfhmin 0):
 * call it only when tn_rvv_has_f16() is 1. */
void tn_rvv_f16_rows(float *out, const float *x, const tn_u16 *w, int n, int start, int end);
int tn_rvv_has_f16(void);
#endif

#endif /* TN_MATMUL_RVV_H */
