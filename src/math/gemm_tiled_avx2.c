/*
 * gemm_tiled_avx2.c: the AVX2 tile of the tiled GEMM (math/gemm_tiled.c),
 * each pair summed in vec_dot_avx2()'s order. Built with -mavx2 -mfma
 * -mf16c (Makefile AVX2_TUS); empty in a build without AVX2.
 */
#include "math/gemm_tiled_kernels.h"
#include "core/f16.h"

#if TN_HAS_AVX2

#include <immintrin.h>
#include <string.h>

/* One tile: out[t * ld + i] = dot(w[i], x[t]) for i < rm, t < rn. One
 * 8-lane FMA chain per pair: 12 accumulators + 3 loads + 1 of 16 ymm.
 * w[] and x[] always hold GT_TM / GT_TN pointers. */
static inline void gt_tile(float *out, size_t ld, const GtTile *tl) {
    const float *const *w = tl->w, *const *x = tl->x;
    const int n = tl->n, j1 = tl->j1, wc = tl->wcol;
    float r[GT_TN][GT_TM];
    int j = tl->j0;
    __m256 acc[GT_TN][GT_TM];
    for (int t = 0; t < GT_TN; t++)
        for (int i = 0; i < GT_TM; i++)
            acc[t][i] = tl->acc && j > 0 ? _mm256_loadu_ps(tl->acc + (t * GT_TM + i) * 16)
                                         : _mm256_setzero_ps();
    for (; j + 7 < j1; j += 8) {
        __m256 xv[GT_TN];
        for (int t = 0; t < GT_TN; t++) xv[t] = _mm256_loadu_ps(x[t] + j);
        for (int i = 0; i < GT_TM; i++) {
            const __m256 wv = _mm256_loadu_ps(w[i] + (j - wc));
            for (int t = 0; t < GT_TN; t++) acc[t][i] = _mm256_fmadd_ps(wv, xv[t], acc[t][i]);
        }
    }
    if (j1 < n) {
        for (int t = 0; t < GT_TN; t++)
            for (int i = 0; i < GT_TM; i++)
                _mm256_storeu_ps(tl->acc + (t * GT_TM + i) * 16, acc[t][i]);
        return;
    }
    /* vec_dot_avx2's horizontal sum. */
    for (int t = 0; t < GT_TN; t++)
        for (int i = 0; i < GT_TM; i++) {
            const __m128 s4 = _mm_add_ps(_mm256_castps256_ps128(acc[t][i]),
                                         _mm256_extractf128_ps(acc[t][i], 1));
            const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
            r[t][i] = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
        }
    /* The scalar tail, one element at a time as tn_vec_dot adds it. */
    for (int t = 0; t < tl->rn; t++)
        for (int i = 0; i < tl->rm; i++) {
            float s = r[t][i];
            for (int k = j; k < n; k++) s += w[i][k - wc] * x[t][k];
            out[(size_t)t * ld + i] = s;
        }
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

/* GT_RM1 rows against one token in vec_dot_avx2's order (gt_tile's, with
 * one token): the rows' chains run side by side. */
static inline void gt_rows1(float out[GT_RM1], const tn_u16 *const w[GT_RM1], const float *x,
                            int n, int bf16) {
    __m256 acc[GT_RM1];
    for (int i = 0; i < GT_RM1; i++) acc[i] = _mm256_setzero_ps();
    int j = 0;
    for (; j + 7 < n; j += 8) {
        const __m256 xv = _mm256_loadu_ps(x + j);
        for (int i = 0; i < GT_RM1; i++) gt_prefetch_next(w[i] + j, n);
        for (int i = 0; i < GT_RM1; i++)
            acc[i] = _mm256_fmadd_ps(gt_w16x8(w[i] + j, bf16), xv, acc[i]);
    }
    for (int i = 0; i < GT_RM1; i++) {
        const __m128 s4 =
            _mm_add_ps(_mm256_castps256_ps128(acc[i]), _mm256_extractf128_ps(acc[i], 1));
        const __m128 s2 = _mm_add_ps(s4, _mm_movehdup_ps(s4));
        float r = _mm_cvtss_f32(_mm_add_ss(s2, _mm_movehl_ps(s2, s2)));
        for (int k = j; k < n; k++) r += gt_w16x1(w[i][k], bf16) * x[k];
        out[i] = r;
    }
}

#define GT_TASK tn_gemm_tiled_task_avx2
#define GT_GEMV_F16 tn_gemv_tiled_f16_avx2
#define GT_GEMV_BF16 tn_gemv_tiled_bf16_avx2
#include "gemm_tiled_task.inc"

#endif /* TN_HAS_AVX2 */
