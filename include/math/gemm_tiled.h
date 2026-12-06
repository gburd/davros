#ifndef TN_GEMM_TILED_H
#define TN_GEMM_TILED_H

/*
 * Register-tiled F32/F16 GEMM for the batched dense matmuls (2026-11-25).
 *
 * out[t][i] = dot(w row i, x row t) for x [n_tokens][n], w [d][n], out
 * [n_tokens][d] (the layout of math/batched_matmul.h). A tile of a few
 * weight rows by a few tokens keeps one accumulator per pair in registers,
 * so each loaded vector feeds several FMAs; F16 weights are converted to
 * F32 once per block of rows and reused across a block of tokens that
 * stays in L2.
 *
 * Each pair is summed in exactly the order tn_vec_dot() sums it (the same
 * lanes, the same horizontal add, the same scalar tail), so a row gets the
 * same bits as from the row-at-a-time kernels at any token count: the CPU
 * backend promises that (cpu_backend.c cpu_same_kernel_rows). The tiled
 * path therefore runs only where tn_vec_dot() is the form it mirrors
 * (vec_dot_avx2 or vec_dot_avx512 on x86, the NEON vec_dot on aarch64).
 */

#include "core/platform.h"
#include "threading/thread_pool.h"

/* Fewest tokens for which the tiled path is used. */
#define TN_GEMM_TILED_MIN_TOKENS 8

/* Each returns 1 when the tiled kernel wrote out, 0 when the caller must
 * run its row-at-a-time path (fewer than TN_GEMM_TILED_MIN_TOKENS tokens,
 * no matching tn_vec_dot, or no memory for the F16 row scratch). */
int tn_gemm_tiled_f32(float *out, const float *x, const float *w,
                      int n, int d, int n_tokens, ThreadPool *tp);
int tn_gemm_tiled_f16(float *out, const float *x, const tn_u16 *w,
                      int n, int d, int n_tokens, ThreadPool *tp);
/* BF16 weights (2026-11-29), widened to F32 once per block of rows as the
 * F16 ones are. */
int tn_gemm_tiled_bf16(float *out, const float *x, const tn_u16 *w,
                       int n, int d, int n_tokens, ThreadPool *tp);

/* One token against F16 (bf16 0) or BF16 (bf16 1) weights [d][n], each
 * row's result with tn_vec_dot's bits, so the same as the batched path
 * (2026-12-02, ROADMAP 3.18). Returns 1 when it wrote out, 0 when no tile
 * matches tn_vec_dot here (RVV, x86 below AVX2, a forced scalar backend):
 * then tn_dense_matmul_dispatch runs the batched kernel at one token if the
 * scalar backend is forced, else parallel_matmul_f16/bf16 (row 3-61). */
int tn_gemv_tiled_f16(float *out, const float *x, const tn_u16 *w, int n, int d, int bf16,
                      ThreadPool *tp);

#endif /* TN_GEMM_TILED_H */
