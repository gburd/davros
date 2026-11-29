#ifndef TN_GEMM_TILED_KERNELS_H
#define TN_GEMM_TILED_KERNELS_H

/*
 * The per-ISA pool tasks of the tiled GEMM (math/gemm_tiled.h), for the
 * gemm_tiled*.c files only (2026-11-26).
 *
 * Each ISA's tile lives in its own TU, built with that ISA's flags
 * (Makefile AVX2_TUS / AVX512_TUS, CMake DAVROS_AVX2_SRCS /
 * DAVROS_AVX512_SRCS), so the portable dist build carries every form.
 * gemm_tiled.c, built at the baseline ISA, picks at run time the one whose
 * summation order is tn_vec_dot()'s, and runs it over row blocks.
 */

#include "core/platform.h"
#include <stddef.h>

#define GT_TM 4      /* weight rows per tile */
#define GT_TN 3      /* tokens per tile */

typedef struct {
    float          *out;
    const float    *x;
    const float    *w32;    /* F32 weights, or NULL */
    const tn_u16   *w16;    /* F16 (or, with bf16, BF16) weights, or NULL */
    float          *scratch;   /* [threads][rb][n] F32 rows (w16 only) */
    int             bf16;   /* w16 holds BF16, not F16 */
    int n, d, n_tokens, rb, tb;
} GemmArgs;

/* Pool tasks over the row blocks [start, end) of a GemmArgs, rb rows each,
 * one per ISA form. Each exists only in a build whose TU has that ISA. */
void tn_gemm_tiled_task_avx2(void *arg, int thread_id, int start, int end);
void tn_gemm_tiled_task_avx512(void *arg, int thread_id, int start, int end);
void tn_gemm_tiled_task_neon(void *arg, int thread_id, int start, int end);

#endif /* TN_GEMM_TILED_KERNELS_H */
