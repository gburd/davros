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
 */
#include "math/gemm_tiled.h"
#include "core/f16.h"
#include "math/elementwise.h"
#include "math/simd_dispatch.h"
#include "memory/thread_buf.h"
#include <stddef.h>
#include <stdint.h>

#if TN_HAS_AVX2
#  include <immintrin.h>
#  define GT_TM 4      /* weight rows per tile */
#  define GT_TN 3      /* tokens per tile: 12 accumulators + 3 loads + 1 of 16 ymm */
#elif TN_HAS_NEON
#  include <arm_neon.h>
#  define GT_TM 4
#  define GT_TN 3      /* 24 accumulators (two per pair) + 6 loads + 2 of 32 q regs */
#endif

#if TN_HAS_AVX2 || TN_HAS_NEON

#if TN_HAS_AVX2
extern float vec_dot_avx2(const float *a, const float *b, int n);
#endif
#if TN_HAS_AVX512
extern float vec_dot_avx512(const float *a, const float *b, int n);
#endif

/* Which tile sums a pair in tn_vec_dot's order: 1 the 8-lane AVX2 or the
 * NEON form, 2 the AVX-512 form, 0 none (the caller keeps its kernel). */
static int gt_form(void) {
#if TN_HAS_AVX512
    if (tn_vec_dot == vec_dot_avx512) return 2;
#endif
#if TN_HAS_AVX2
    return tn_vec_dot == vec_dot_avx2;
#else
    return tn_vec_dot == vec_dot;
#endif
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

/* One tile: out[t * ld + i] = dot(w[i], x[t]) for i < rm, t < rn, each in
 * tn_vec_dot's order. w[] and x[] always hold GT_TM / GT_TN pointers. */
static inline void gt_tile(float *out, size_t ld, const float *const w[GT_TM],
                           const float *const x[GT_TN], int rm, int rn, int n) {
    float r[GT_TN][GT_TM];
    int j = 0;
#if TN_HAS_AVX2
    __m256 acc[GT_TN][GT_TM];
    for (int t = 0; t < GT_TN; t++)
        for (int i = 0; i < GT_TM; i++) acc[t][i] = _mm256_setzero_ps();
    for (; j + 7 < n; j += 8) {
        __m256 xv[GT_TN];
        for (int t = 0; t < GT_TN; t++) xv[t] = _mm256_loadu_ps(x[t] + j);
        for (int i = 0; i < GT_TM; i++) {
            const __m256 wv = _mm256_loadu_ps(w[i] + j);
            for (int t = 0; t < GT_TN; t++) acc[t][i] = _mm256_fmadd_ps(wv, xv[t], acc[t][i]);
        }
    }
    /* vec_dot_avx2's horizontal sum. */
    for (int t = 0; t < GT_TN; t++)
        for (int i = 0; i < GT_TM; i++) {
            const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc[t][i]),
                                         _mm256_extractf128_ps(acc[t][i], 1));
            const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
            r[t][i] = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
        }
#else
    float32x4_t lo[GT_TN][GT_TM], hi[GT_TN][GT_TM];
    for (int t = 0; t < GT_TN; t++)
        for (int i = 0; i < GT_TM; i++) lo[t][i] = hi[t][i] = vdupq_n_f32(0.0f);
    for (; j + 8 <= n; j += 8) {
        float32x4_t xl[GT_TN], xh[GT_TN];
        for (int t = 0; t < GT_TN; t++) {
            xl[t] = vld1q_f32(x[t] + j);
            xh[t] = vld1q_f32(x[t] + j + 4);
        }
        for (int i = 0; i < GT_TM; i++) {
            const float32x4_t wl = vld1q_f32(w[i] + j), wh = vld1q_f32(w[i] + j + 4);
            for (int t = 0; t < GT_TN; t++) {
                lo[t][i] = vfmaq_f32(lo[t][i], wl, xl[t]);
                hi[t][i] = vfmaq_f32(hi[t][i], wh, xh[t]);
            }
        }
    }
    /* vec_dot's reduction. */
    for (int t = 0; t < GT_TN; t++)
        for (int i = 0; i < GT_TM; i++) r[t][i] = vaddvq_f32(vaddq_f32(lo[t][i], hi[t][i]));
#endif
    /* The scalar tail, one element at a time as tn_vec_dot adds it. */
    for (int t = 0; t < rn; t++)
        for (int i = 0; i < rm; i++) {
            float s = r[t][i];
            for (int k = j; k < n; k++) s += w[i][k] * x[t][k];
            out[(size_t)t * ld + i] = s;
        }
}

#if TN_HAS_AVX512
/* gt_tile in vec_dot_avx512's order: a 16-lane chain reduced by
 * _mm512_reduce_add_ps, then at most one 8-lane step whose horizontal sum
 * is added even when the step does not run (as vec_dot_avx512 adds its
 * zero acc8), then the scalar tail. */
static inline void gt_tile512(float *out, size_t ld, const float *const w[GT_TM],
                              const float *const x[GT_TN], int rm, int rn, int n) {
    float r[GT_TN][GT_TM];
    int j = 0;
    __m512 acc[GT_TN][GT_TM];
    for (int t = 0; t < GT_TN; t++)
        for (int i = 0; i < GT_TM; i++) acc[t][i] = _mm512_setzero_ps();
    for (; j + 15 < n; j += 16) {
        __m512 xv[GT_TN];
        for (int t = 0; t < GT_TN; t++) xv[t] = _mm512_loadu_ps(x[t] + j);
        for (int i = 0; i < GT_TM; i++) {
            const __m512 wv = _mm512_loadu_ps(w[i] + j);
            for (int t = 0; t < GT_TN; t++) acc[t][i] = _mm512_fmadd_ps(wv, xv[t], acc[t][i]);
        }
    }
    /* After the 16-lane loop at most one 8-lane step is left (n - j < 16). */
    const int j8 = j + 8 <= n ? j : -1;
    if (j8 >= 0) j += 8;
    for (int t = 0; t < GT_TN; t++)
        for (int i = 0; i < GT_TM; i++) {
            r[t][i] = _mm512_reduce_add_ps(acc[t][i]);
            __m256 a8 = _mm256_setzero_ps();
            if (j8 >= 0)
                a8 = _mm256_fmadd_ps(_mm256_loadu_ps(w[i] + j8), _mm256_loadu_ps(x[t] + j8), a8);
            const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(a8), _mm256_extractf128_ps(a8, 1));
            const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
            r[t][i] += _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
        }
    for (int t = 0; t < rn; t++)
        for (int i = 0; i < rm; i++) {
            float s = r[t][i];
            for (int k = j; k < n; k++) s += w[i][k] * x[t][k];
            out[(size_t)t * ld + i] = s;
        }
}
#endif

typedef struct {
    float          *out;
    const float    *x;
    const float    *w32;    /* F32 weights, or NULL */
    const tn_u16   *w16;    /* F16 weights, or NULL */
    float          *scratch;   /* [threads][rb][n] F32 rows (F16 only) */
    int n, d, n_tokens, rb, tb;
    int form;               /* gt_form() */
} GemmArgs;

/* count F16 weights as F32 into dst (exact, as every conversion here). */
static void gt_f16_rows(float *dst, const tn_u16 *src, size_t count) {
    size_t j = 0;
#if TN_HAS_AVX2
    for (; j + 8 <= count; j += 8)
        _mm256_storeu_ps(dst + j, _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + j))));
#else
    for (; j + 4 <= count; j += 4)
        vst1q_f32(dst + j, vcvt_f32_f16(vreinterpret_f16_u16(vld1_u16(src + j))));
#endif
    for (; j < count; j++) dst[j] = tn_f16_to_f32(src[j]);
}

/* Pool task over row blocks [start, end) of a->rb rows each. */
static void gemm_task(void *arg, int thread_id, int start, int end) {
    const GemmArgs *a = (const GemmArgs *)arg;
    const int n = a->n;
    for (int blk = start; blk < end; blk++) {
        const int r0 = blk * a->rb;
        const int r1 = r0 + a->rb < a->d ? r0 + a->rb : a->d;
        const float *rows;
        if (a->w32) {
            rows = a->w32 + (size_t)r0 * n;
        } else {
            float *buf = a->scratch + (size_t)thread_id * a->rb * n;
            gt_f16_rows(buf, a->w16 + (size_t)r0 * n, (size_t)(r1 - r0) * n);
            rows = buf;
        }
        for (int t0 = 0; t0 < a->n_tokens; t0 += a->tb) {
            const int t1 = t0 + a->tb < a->n_tokens ? t0 + a->tb : a->n_tokens;
            for (int i = r0; i < r1; i += GT_TM) {
                const int rm = r1 - i < GT_TM ? r1 - i : GT_TM;
                const float *wp[GT_TM];
                for (int q = 0; q < GT_TM; q++) wp[q] = rows + (size_t)(i - r0 + (q < rm ? q : 0)) * n;
                for (int t = t0; t < t1; t += GT_TN) {
                    const int rn = t1 - t < GT_TN ? t1 - t : GT_TN;
                    const float *xp[GT_TN];
                    for (int q = 0; q < GT_TN; q++) xp[q] = a->x + (size_t)(t + (q < rn ? q : 0)) * n;
                    float *o = a->out + (size_t)t * a->d + i;
#if TN_HAS_AVX512
                    if (a->form == 2) { gt_tile512(o, (size_t)a->d, wp, xp, rm, rn, n); continue; }
#endif
                    gt_tile(o, (size_t)a->d, wp, xp, rm, rn, n);
                }
            }
        }
    }
}

static int gt_run(GemmArgs *a, ThreadPool *tp) {
    a->form = gt_form();
    if (a->n_tokens < TN_GEMM_TILED_MIN_TOKENS || a->n < 1 || a->d < 1 || !a->form) return 0;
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
    if (!tp) gemm_task(a, 0, 0, blocks);
    else threadpool_dispatch_chunked(tp, gemm_task, a, blocks, 1);
    return 1;
}

int tn_gemm_tiled_f32(float *out, const float *x, const float *w,
                      int n, int d, int n_tokens, ThreadPool *tp) {
    GemmArgs a = { out, x, w, NULL, NULL, n, d, n_tokens, 0, 0, 0 };
    return gt_run(&a, tp);
}

int tn_gemm_tiled_f16(float *out, const float *x, const tn_u16 *w,
                      int n, int d, int n_tokens, ThreadPool *tp) {
    GemmArgs a = { out, x, NULL, w, NULL, n, d, n_tokens, 0, 0, 0 };
    return gt_run(&a, tp);
}

#else  /* no AVX2 or NEON: the callers keep their row-at-a-time kernels */

int tn_gemm_tiled_f32(float *out, const float *x, const float *w,
                      int n, int d, int n_tokens, ThreadPool *tp) {
    (void)out; (void)x; (void)w; (void)n; (void)d; (void)n_tokens; (void)tp;
    return 0;
}

int tn_gemm_tiled_f16(float *out, const float *x, const tn_u16 *w,
                      int n, int d, int n_tokens, ThreadPool *tp) {
    (void)out; (void)x; (void)w; (void)n; (void)d; (void)n_tokens; (void)tp;
    return 0;
}

#endif
