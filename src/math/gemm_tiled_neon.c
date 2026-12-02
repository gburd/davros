/*
 * gemm_tiled_neon.c: the NEON tile of the tiled GEMM (math/gemm_tiled.c),
 * each pair summed in the NEON vec_dot()'s order. Empty on x86.
 */
#include "math/gemm_tiled_kernels.h"
#include "core/f16.h"

#if TN_HAS_NEON && !TN_HAS_AVX2

#include <arm_neon.h>

/* One tile: out[t * ld + i] = dot(w[i], x[t]) for i < rm, t < rn. Two
 * 4-lane FMA chains per pair (vec_dot's s0 and s1): 24 accumulators + 6
 * loads + 2 of 32 q registers. w[] and x[] always hold GT_TM / GT_TN
 * pointers. */
static inline void gt_tile(float *out, size_t ld, const GtTile *tl) {
    const float *const *w = tl->w, *const *x = tl->x;
    const int n = tl->n, j1 = tl->j1, wc = tl->wcol;
    float r[GT_TN][GT_TM];
    int j = tl->j0;
    float32x4_t lo[GT_TN][GT_TM], hi[GT_TN][GT_TM];
    for (int t = 0; t < GT_TN; t++)
        for (int i = 0; i < GT_TM; i++) {
            lo[t][i] = hi[t][i] = vdupq_n_f32(0.0f);
            if (tl->acc && j > 0) {
                lo[t][i] = vld1q_f32(tl->acc + (t * GT_TM + i) * 16);
                hi[t][i] = vld1q_f32(tl->acc + (t * GT_TM + i) * 16 + 4);
            }
        }
    for (; j + 8 <= j1; j += 8) {
        float32x4_t xl[GT_TN], xh[GT_TN];
        for (int t = 0; t < GT_TN; t++) {
            xl[t] = vld1q_f32(x[t] + j);
            xh[t] = vld1q_f32(x[t] + j + 4);
        }
        for (int i = 0; i < GT_TM; i++) {
            const float32x4_t wl = vld1q_f32(w[i] + (j - wc)), wh = vld1q_f32(w[i] + (j - wc) + 4);
            for (int t = 0; t < GT_TN; t++) {
                lo[t][i] = vfmaq_f32(lo[t][i], wl, xl[t]);
                hi[t][i] = vfmaq_f32(hi[t][i], wh, xh[t]);
            }
        }
    }
    if (j1 < n) {
        for (int t = 0; t < GT_TN; t++)
            for (int i = 0; i < GT_TM; i++) {
                vst1q_f32(tl->acc + (t * GT_TM + i) * 16, lo[t][i]);
                vst1q_f32(tl->acc + (t * GT_TM + i) * 16 + 4, hi[t][i]);
            }
        return;
    }
    /* vec_dot's reduction. */
    for (int t = 0; t < GT_TN; t++)
        for (int i = 0; i < GT_TM; i++) r[t][i] = vaddvq_f32(vaddq_f32(lo[t][i], hi[t][i]));
    /* The scalar tail, one element at a time as tn_vec_dot adds it. */
    for (int t = 0; t < tl->rn; t++)
        for (int i = 0; i < tl->rm; i++) {
            float s = r[t][i];
            for (int k = j; k < n; k++) s += w[i][k - wc] * x[t][k];
            out[(size_t)t * ld + i] = s;
        }
}

#define GT_TASK tn_gemm_tiled_task_neon
#include "gemm_tiled_task.inc"

#endif /* TN_HAS_NEON && !TN_HAS_AVX2 */
