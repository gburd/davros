/*
 * gemm_tiled_avx2.c: the AVX2 tile of the tiled GEMM (math/gemm_tiled.c),
 * each pair summed in vec_dot_avx2()'s order. Built with -mavx2 -mfma
 * -mf16c (Makefile AVX2_TUS); empty in a build without AVX2.
 */
#include "math/gemm_tiled_kernels.h"
#include "core/f16.h"

#if TN_HAS_AVX2

#include <immintrin.h>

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

#define GT_TASK tn_gemm_tiled_task_avx2
#include "gemm_tiled_task.inc"

#endif /* TN_HAS_AVX2 */
