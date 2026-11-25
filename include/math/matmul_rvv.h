#ifndef TN_MATMUL_RVV_H
#define TN_MATMUL_RVV_H

/*
 * matmul_rvv.h: RISC-V Vector (RVV 1.0) row kernels for the hot decode
 * types, Q8_0, Q4_K, Q6_K and F16 (2026-11-24).
 *
 * src/math/matmul_rvv.c is built with -march=rv64gcv_zvfhmin while the rest
 * of a riscv64 build stays at RV64GC, so these must be called only when
 * tn_cpu_use_rvv() said yes on the dispatching thread (and, for the F16
 * kernel, the CPU also has Zvfhmin).  The callers pass that choice down as
 * the kernels' existing level argument (q8_0_act.c's vnni, matmul_q4k.c's
 * vnni), a field of their task arguments (matmul_f16.c), or, for Q6_K,
 * whose row dot has no level argument, tn_cpu_use_rvv() per call (a cached
 * flag).
 *
 * The Q8_0, Q4_K and Q6_K dots compute the scalar path's integer block sums
 * exactly and then apply its float formula in its order, so their results
 * equal the scalar kernels' bit for bit.  The F16 row dot accumulates in
 * vector lanes and differs from the scalar sum by rounding only.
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
float tn_rvv_dot_q4k_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);
float tn_rvv_dot_q6k_q8k(const uint8_t *row, const TnQ8KActBlock *a, int n_blocks);
/* out[i] = dot(row i of w, x) for rows [start, end); w is d x n F16. */
void tn_rvv_f16_rows(float *out, const float *x, const tn_u16 *w, int n, int start, int end);
#endif

#endif /* TN_MATMUL_RVV_H */
