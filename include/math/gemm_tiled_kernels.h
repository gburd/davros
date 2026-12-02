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

/* Floats of one tile's carried accumulators (GtTile.acc): TM x TN chains of
 * up to 16 lanes. */
#define GT_ACC_FLOATS (GT_TM * GT_TN * 16)

typedef struct {
    float          *out;
    const float    *x;
    const float    *w32;    /* F32 weights, or NULL */
    const tn_u16   *w16;    /* F16 (or, with bf16, BF16) weights, or NULL */
    float          *scratch;   /* [threads][per] (see per) */
    int             bf16;   /* w16 holds BF16, not F16 */
    int n, d, n_tokens, rb, tb;
    /* kb 0: each pass runs a tile over all n columns, and a thread's slice
     * of scratch holds its row block as F32 ([rb][n], w16 only). kb > 0 (a
     * multiple of 16): the passes run over panels of kb columns (the last
     * shorter), and a slice holds one panel of the row block as F32
     * ([rb][kb], w16 only), then the carried accumulators of one token
     * block's tiles. */
    int             kb;
    size_t          per;    /* floats of one thread's slice */
} GemmArgs;

/* One tile pass: out[t * ld + i] = dot(row i, token t) for i < rm, t < rn,
 * over columns [j0, j1) of n. w[i][0] is row i's column wcol, x[t][0]
 * token t's column 0. acc NULL: one pass, j0 = 0 and j1 = n. Otherwise
 * the pass starts from the accumulators in acc (zero when j0 is 0) and,
 * unless j1 is n, leaves them there for the next panel; j0 and, below n,
 * j1 are multiples of 16, so each lane's chain runs in the order it runs
 * in one pass. Only the pass that ends at n writes out. */
typedef struct {
    const float *w[GT_TM];
    const float *x[GT_TN];
    int rm, rn, n, j0, j1, wcol;
    float *acc;
} GtTile;

/* Pool tasks over the row blocks [start, end) of a GemmArgs, rb rows each,
 * one per ISA form. Each exists only in a build whose TU has that ISA. */
void tn_gemm_tiled_task_avx2(void *arg, int thread_id, int start, int end);
void tn_gemm_tiled_task_avx512(void *arg, int thread_id, int start, int end);
void tn_gemm_tiled_task_neon(void *arg, int thread_id, int start, int end);

#endif /* TN_GEMM_TILED_KERNELS_H */
