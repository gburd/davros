/*
 * gemm_tiled.c: register-tiled F32/F16 GEMM for 8+ tokens. See
 * include/math/gemm_tiled.h for the contract.
 *
 * Shape of the work. The pool splits the weight rows into blocks of RB
 * rows (RB * n floats, about 64 KiB, so a block stays in L2 while every
 * token passes over it). F16 rows are converted to F32 once per block into
 * the thread's scratch. Inside a block the tokens go by in blocks of TB
 * (about 96 KiB of activations), and each (TM weight rows, TN tokens) tile
 * runs one pass over n with TM * TN accumulators held in registers: one
 * weight load feeds TN FMAs and one activation load feeds TM.
 *
 * Summation order. Each accumulator is the one tn_vec_dot() keeps for that
 * pair (AVX2: one 8-lane chain; NEON: two 4-lane chains; AVX-512: a
 * 16-lane chain and an 8-lane step), reduced by the same horizontal adds
 * and finished by the same scalar tail, so the result
 * has the same bits as tn_vec_dot(w row, x row). The tiling only changes
 * which pairs run side by side, never the order within a pair.
 *
 * Tiles at the edges (fewer than TM rows or TN tokens left) point the
 * missing rows and tokens at row 0 / token 0 of the tile and drop their
 * results, so one kernel covers every shape.
 *
 * Files. The tiles and the block loop are per ISA, in gemm_tiled_avx2.c,
 * gemm_tiled_avx512.c and gemm_tiled_neon.c (each built with its ISA's
 * flags; math/gemm_tiled_kernels.h). This file holds the entry points and
 * is built at the baseline ISA, so the portable dist build checks which
 * tn_vec_dot() runs before any AVX instruction does, and an AVX-512 CPU
 * gets the AVX-512 tile there too.
 */
#include "math/gemm_tiled.h"
#include "math/gemm_tiled_kernels.h"
#include "math/elementwise.h"
#include "math/simd_dispatch.h"
#include "memory/thread_buf.h"
#include <stddef.h>

/* The portable dist build compiles this file at the baseline ISA and
 * defines TN_FORCE_DISPATCH_ALL (as for simd_dispatch.c), so every x86
 * form below is present; tn_vec_dot, chosen at run time by CPUID, decides
 * which runs. This file has no intrinsics, so the macros cannot make the
 * compiler emit AVX here. */
#ifdef TN_FORCE_DISPATCH_ALL
#undef  TN_HAS_AVX2
#define TN_HAS_AVX2 1
#undef  TN_HAS_AVX512
#define TN_HAS_AVX512 1
#endif

#if TN_HAS_AVX2
extern float vec_dot_avx2(const float *a, const float *b, int n);
#endif
#if TN_HAS_AVX512
extern float vec_dot_avx512(const float *a, const float *b, int n);
#endif

/* The pool task whose tile sums a pair in tn_vec_dot's order, or NULL
 * (the caller keeps its row-at-a-time kernel: forced scalar on x86, or an
 * ISA with no tile). */
static tn_task_fn gt_task(void) {
#if TN_HAS_AVX512
    if (tn_vec_dot == vec_dot_avx512) return tn_gemm_tiled_task_avx512;
#endif
#if TN_HAS_AVX2
    if (tn_vec_dot == vec_dot_avx2) return tn_gemm_tiled_task_avx2;
#elif TN_HAS_NEON
    if (tn_vec_dot == vec_dot) return tn_gemm_tiled_task_neon;
#endif
    return NULL;
}

/* Weight rows per pool item: about 64 KiB of F32 rows, a multiple of GT_TM,
 * and small enough that each of the pool's threads gets about four items
 * (a 192-row K projection would otherwise be seven items for any pool). */
static int gt_row_block(int n, int d, int threads) {
    int rb = (16384 / n) / GT_TM * GT_TM;
    if (rb > 64) rb = 64;
    const int share = (d / (4 * threads)) / GT_TM * GT_TM;
    if (rb > share) rb = share;
    return rb < GT_TM ? GT_TM : rb;
}

/* Tokens per inner block: about 96 KiB of activations, at least one tile. */
static int gt_token_block(int n) {
    int tb = (24576 / n) / GT_TN * GT_TN;
    return tb < GT_TN ? GT_TN : tb;
}

static int gt_run(GemmArgs *a, ThreadPool *tp) {
    const tn_task_fn task = gt_task();
    if (a->n_tokens < TN_GEMM_TILED_MIN_TOKENS || a->n < 1 || a->d < 1 || !task) return 0;
    const int threads = tp && tp->num_threads > 1 ? tp->num_threads : 1;
    a->rb = gt_row_block(a->n, a->d, threads);
    a->tb = gt_token_block(a->n);
    if (a->w16) {
        /* Workers do not grow buffers (memory/thread_buf.h): the dispatching
         * thread sizes one slice per participant. */
        static TN_THREAD_LOCAL TnThreadBuf s_rows;
        a->scratch = (float *)tn_thread_buf(&s_rows, (size_t)threads * a->rb * a->n * sizeof(float));
        if (!a->scratch) return 0;
    }
    const int blocks = (a->d + a->rb - 1) / a->rb;
    if (!tp) task(a, 0, 0, blocks);
    else threadpool_dispatch_chunked(tp, task, a, blocks, 1);
    return 1;
}

int tn_gemm_tiled_f32(float *out, const float *x, const float *w,
                      int n, int d, int n_tokens, ThreadPool *tp) {
    GemmArgs a = { out, x, w, NULL, NULL, 0, n, d, n_tokens, 0, 0 };
    return gt_run(&a, tp);
}

int tn_gemm_tiled_f16(float *out, const float *x, const tn_u16 *w,
                      int n, int d, int n_tokens, ThreadPool *tp) {
    GemmArgs a = { out, x, NULL, w, NULL, 0, n, d, n_tokens, 0, 0 };
    return gt_run(&a, tp);
}

int tn_gemm_tiled_bf16(float *out, const float *x, const tn_u16 *w,
                       int n, int d, int n_tokens, ThreadPool *tp) {
    GemmArgs a = { out, x, NULL, w, NULL, 1, n, d, n_tokens, 0, 0 };
    return gt_run(&a, tp);
}
