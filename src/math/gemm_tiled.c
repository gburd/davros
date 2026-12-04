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
#include "threading/cache_probe.h"
#include <stddef.h>
#include <stdlib.h>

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

/* Weight rows per pool item: `budget` floats of F32 rows of the given
 * width (64 KiB for whole rows, 128 KiB for a panel), a multiple of
 * GT_TM, and small enough that each of the pool's threads gets about four
 * items (a 192-row K projection would otherwise be seven items for any
 * pool). */
static int gt_row_block(int width, int budget, int d, int threads) {
    int rb = (budget / width) / GT_TM * GT_TM;
    if (rb > 64) rb = 64;
    const int share = (d / (4 * threads)) / GT_TM * GT_TM;
    if (rb > share) rb = share;
    return rb < GT_TM ? GT_TM : rb;
}

/* Tokens per inner block: `budget` floats of activations of the given
 * width, at least one tile. */
static int gt_token_block(int width, int budget) {
    int tb = (budget / width) / GT_TN * GT_TN;
    return tb < GT_TN ? GT_TN : tb;
}

/* Panels over n (2026-12-02, ROADMAP 5.13). From n = 4096 a row block is
 * 4 rows and a token block 3 tokens, so every 4 rows stream all of x:
 * fine while x stays in L3, and memory-bound once it does not (c7i 8488C,
 * 105 MiB L3, 16 threads, F16 2048 x n: 2048 tokens 281 GFLOP/s at n =
 * 28672 against 726 at n = 2048; 512 tokens, whose x fits, 760 at both).
 * So when the tokens' x is larger than 60% of the L3 (or the L3 is
 * unknown) and the rows are wider than GT_PANEL_MIN_N, the passes run over
 * panels of GT_PANEL columns: a row block is then 32 rows (128 KiB of a
 * panel), a token block 96 KiB of a panel's tokens, and x streams once
 * per 32 rows.
 * Measured on that host, 3 rounds: 2048 tokens, n = 16384 282 -> 626
 * GFLOP/s, 28672 280 -> 647; 1024 tokens (x 61% of L3) at n = 16384 581
 * -> 637. Panels of 512 or 2048 columns, or 192 KiB of tokens, were
 * slower. Where x fits they lose: 512 tokens at n = 28672 (x 53% of L3)
 * 702 -> 641, hence the L3 test, set between those two points. */
#define GT_PANEL_MIN_N 4096
#define GT_PANEL 1024

/* 1 when the tokens' activations outgrow the L3 the panels are for.
 * DAVROS_TEST_GEMM_PANELS (0 or 1) decides instead, for tests. */
static int gt_x_spills(const GemmArgs *a) {
    const char *force = getenv("DAVROS_TEST_GEMM_PANELS");
    if (force && *force) return atoi(force) != 0;
    const long long l3 = tn_cache_info()->l3_bytes;
    const double x_bytes = (double)a->n * (double)a->n_tokens * sizeof(float);
    return l3 <= 0 || x_bytes > 0.6 * (double)l3;
}

/* Sizes the blocks: kb, rb, tb and per. */
static void gt_shape(GemmArgs *a, int threads) {
    a->kb = a->n > GT_PANEL_MIN_N && gt_x_spills(a) ? GT_PANEL : 0;
    if (a->kb) {
        a->rb = gt_row_block(a->kb, 32768, a->d, threads);
        a->tb = gt_token_block(a->kb, 24576);
        const size_t tiles = (size_t)((a->rb + GT_TM - 1) / GT_TM) * ((a->tb + GT_TN - 1) / GT_TN);
        a->per = (a->w16 ? (size_t)a->rb * (size_t)a->kb : 0) + tiles * GT_ACC_FLOATS;
        return;
    }
    a->rb = gt_row_block(a->n, 16384, a->d, threads);
    a->tb = gt_token_block(a->n, 24576);
    a->per = a->w16 ? (size_t)a->rb * (size_t)a->n : 0;
}

static int gt_run(GemmArgs *a, ThreadPool *tp) {
    const tn_task_fn task = gt_task();
    if (a->n_tokens < TN_GEMM_TILED_MIN_TOKENS || a->n < 1 || a->d < 1 || !task) return 0;
    const int threads = tp && tp->num_threads > 1 ? tp->num_threads : 1;
    gt_shape(a, threads);
    if (a->per) {
        /* Workers do not grow buffers (memory/thread_buf.h): the dispatching
         * thread sizes one slice per participant. */
        static TN_THREAD_LOCAL TnThreadBuf s_rows;
        a->scratch = (float *)tn_thread_buf(&s_rows, (size_t)threads * a->per * sizeof(float));
        if (!a->scratch) return 0;
    }
    const int blocks = (a->d + a->rb - 1) / a->rb;
    if (!tp) task(a, 0, 0, blocks);
    else threadpool_dispatch_chunked(tp, task, a, blocks, 1);
    return 1;
}

/* The one-token task in tn_vec_dot's order for this CPU, or NULL. */
static tn_task_fn gt_gemv_task(int bf16) {
#if TN_HAS_AVX512
    if (tn_vec_dot == vec_dot_avx512)
        return bf16 ? tn_gemv_tiled_bf16_avx512 : tn_gemv_tiled_f16_avx512;
#endif
#if TN_HAS_AVX2
    if (tn_vec_dot == vec_dot_avx2) return bf16 ? tn_gemv_tiled_bf16_avx2 : tn_gemv_tiled_f16_avx2;
#elif TN_HAS_NEON
    if (tn_vec_dot == vec_dot) return bf16 ? tn_gemv_tiled_bf16_neon : tn_gemv_tiled_f16_neon;
#endif
    (void)bf16;   /* no AVX2 or NEON kernels in this build */
    return NULL;
}

int tn_gemv_tiled_f16(float *out, const float *x, const tn_u16 *w, int n, int d, int bf16,
                      ThreadPool *tp) {
    const tn_task_fn task = gt_gemv_task(bf16);
    if (!task || n < 1 || d < 1) return 0;
    GemmArgs a = { out, x, NULL, w, NULL, bf16, n, d, 1, 0, 0, 0, 0 };
    const int groups = (d + GT_RM1 - 1) / GT_RM1;
    if (!tp) task(&a, 0, 0, groups);
    else threadpool_dispatch(tp, task, &a, groups);
    return 1;
}

int tn_gemm_tiled_f32(float *out, const float *x, const float *w,
                      int n, int d, int n_tokens, ThreadPool *tp) {
    GemmArgs a = { out, x, w, NULL, NULL, 0, n, d, n_tokens, 0, 0, 0, 0 };
    return gt_run(&a, tp);
}

int tn_gemm_tiled_f16(float *out, const float *x, const tn_u16 *w,
                      int n, int d, int n_tokens, ThreadPool *tp) {
    GemmArgs a = { out, x, NULL, w, NULL, 0, n, d, n_tokens, 0, 0, 0, 0 };
    return gt_run(&a, tp);
}

int tn_gemm_tiled_bf16(float *out, const float *x, const tn_u16 *w,
                       int n, int d, int n_tokens, ThreadPool *tp) {
    GemmArgs a = { out, x, NULL, w, NULL, 1, n, d, n_tokens, 0, 0, 0, 0 };
    return gt_run(&a, tp);
}
