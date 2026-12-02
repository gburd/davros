/*
 * gemm_tiled_avx512.c: the AVX-512 tile of the tiled GEMM
 * (math/gemm_tiled.c), each pair summed in vec_dot_avx512()'s order. Built
 * with the AVX-512 flags (Makefile AVX512_TUS), so the portable dist build
 * runs it on AVX-512 CPUs; empty in a build without AVX-512.
 */
#include "math/gemm_tiled_kernels.h"
#include "core/f16.h"

#if TN_HAS_AVX512

#include <immintrin.h>
#include <string.h>

/* XXX: gcc at -mtune=generic (the dist build's) folds each weight load
 * into its three FMAs, 12 loads a step instead of 4 + 3; that made this
 * tile slower than the AVX2 one in `make dist` (Xeon 8259CL, 16 threads,
 * 2048 x 8192 x 512 F16: 33-37 ms, against 27-28 ms built -march=native).
 * The empty asm keeps the loaded vector in a register. */
#if defined(__GNUC__)
#  define GT_IN_REG(v) __asm__("" : "+v"(v))
#else
#  define GT_IN_REG(v) ((void)0)
#endif

/* One tile pass (GtTile) in vec_dot_avx512's order: a 16-lane chain
 * reduced by _mm512_reduce_add_ps, then at most one 8-lane step whose
 * horizontal sum is added even when the step does not run (as
 * vec_dot_avx512 adds its zero acc8), then the scalar tail. 12
 * accumulators + 3 loads + 1 of 32 zmm. tl->w and tl->x always hold GT_TM
 * / GT_TN pointers. */
static inline void gt_tile(float *out, size_t ld, const GtTile *tl) {
    const float *const *w = tl->w, *const *x = tl->x;
    const int n = tl->n, j1 = tl->j1, wc = tl->wcol;
    float r[GT_TN][GT_TM];
    int j = tl->j0;
    __m512 acc[GT_TN][GT_TM];
    for (int t = 0; t < GT_TN; t++)
        for (int i = 0; i < GT_TM; i++)
            acc[t][i] = tl->acc && j > 0 ? _mm512_loadu_ps(tl->acc + (t * GT_TM + i) * 16)
                                         : _mm512_setzero_ps();
    for (; j + 15 < j1; j += 16) {
        __m512 xv[GT_TN];
        for (int t = 0; t < GT_TN; t++) xv[t] = _mm512_loadu_ps(x[t] + j);
        for (int i = 0; i < GT_TM; i++) {
            __m512 wv = _mm512_loadu_ps(w[i] + (j - wc));
            GT_IN_REG(wv);
            for (int t = 0; t < GT_TN; t++) acc[t][i] = _mm512_fmadd_ps(wv, xv[t], acc[t][i]);
        }
    }
    if (j1 < n) {
        for (int t = 0; t < GT_TN; t++)
            for (int i = 0; i < GT_TM; i++)
                _mm512_storeu_ps(tl->acc + (t * GT_TM + i) * 16, acc[t][i]);
        return;
    }
    /* After the 16-lane loop at most one 8-lane step is left (n - j < 16). */
    const int j8 = j + 8 <= n ? j : -1;
    if (j8 >= 0) j += 8;
    for (int t = 0; t < GT_TN; t++)
        for (int i = 0; i < GT_TM; i++) {
            r[t][i] = _mm512_reduce_add_ps(acc[t][i]);
            __m256 a8 = _mm256_setzero_ps();
            if (j8 >= 0)
                a8 = _mm256_fmadd_ps(_mm256_loadu_ps(w[i] + (j8 - wc)), _mm256_loadu_ps(x[t] + j8),
                                     a8);
            const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(a8), _mm256_extractf128_ps(a8, 1));
            const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
            r[t][i] += _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
        }
    /* The scalar tail, one element at a time as tn_vec_dot adds it. */
    for (int t = 0; t < tl->rn; t++)
        for (int i = 0; i < tl->rm; i++) {
            float s = r[t][i];
            for (int k = j; k < n; k++) s += w[i][k - wc] * x[t][k];
            out[(size_t)t * ld + i] = s;
        }
}

/* 16 F16 or BF16 weights as F32 (exact). */
static inline __m512 gt_w16x16(const tn_u16 *p, int bf16) {
    const __m256i h = _mm256_loadu_si256((const __m256i *)p);
    if (bf16) return _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16));
    return _mm512_cvtph_ps(h);
}

/* 8 F16 or BF16 weights as F32 (exact). */
static inline __m256 gt_w16x8(const tn_u16 *p, int bf16) {
    const __m128i h = _mm_loadu_si128((const __m128i *)p);
    if (bf16) return _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16));
    return _mm256_cvtph_ps(h);
}

/* One F16 or BF16 weight as F32 (exact). */
static inline float gt_w16x1(tn_u16 v, int bf16) {
    if (!bf16) return tn_f16_to_f32(v);
    const uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* GT_RM1 rows against one token in vec_dot_avx512's order (gt_tile's, with
 * one token): the rows' chains run side by side, which hides the FMA
 * latency a lone row's single chain would wait on. */
static inline void gt_rows1(float out[GT_RM1], const tn_u16 *const w[GT_RM1], const float *x,
                            int n, int bf16) {
    __m512 acc[GT_RM1];
    for (int i = 0; i < GT_RM1; i++) acc[i] = _mm512_setzero_ps();
    int j = 0;
    for (; j + 15 < n; j += 16) {
        const __m512 xv = _mm512_loadu_ps(x + j);
        for (int i = 0; i < GT_RM1; i++) gt_prefetch_next(w[i] + j, n);
        for (int i = 0; i < GT_RM1; i++)
            acc[i] = _mm512_fmadd_ps(gt_w16x16(w[i] + j, bf16), xv, acc[i]);
    }
    const int j8 = j + 8 <= n ? j : -1;
    if (j8 >= 0) j += 8;
    for (int i = 0; i < GT_RM1; i++) {
        float r = _mm512_reduce_add_ps(acc[i]);
        __m256 a8 = _mm256_setzero_ps();
        if (j8 >= 0) a8 = _mm256_fmadd_ps(gt_w16x8(w[i] + j8, bf16), _mm256_loadu_ps(x + j8), a8);
        const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(a8), _mm256_extractf128_ps(a8, 1));
        const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
        r += _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
        for (int k = j; k < n; k++) r += gt_w16x1(w[i][k], bf16) * x[k];
        out[i] = r;
    }
}

#define GT_TASK tn_gemm_tiled_task_avx512
#define GT_GEMV_F16 tn_gemv_tiled_f16_avx512
#define GT_GEMV_BF16 tn_gemv_tiled_bf16_avx512
#include "gemm_tiled_task.inc"

#endif /* TN_HAS_AVX512 */
