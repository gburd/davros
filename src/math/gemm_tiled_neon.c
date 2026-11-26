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
static inline void gt_tile(float *out, size_t ld, const float *const w[GT_TM],
                           const float *const x[GT_TN], int rm, int rn, int n) {
    float r[GT_TN][GT_TM];
    int j = 0;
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
    /* The scalar tail, one element at a time as tn_vec_dot adds it. */
    for (int t = 0; t < rn; t++)
        for (int i = 0; i < rm; i++) {
            float s = r[t][i];
            for (int k = j; k < n; k++) s += w[i][k] * x[t][k];
            out[(size_t)t * ld + i] = s;
        }
}

#define GT_TASK tn_gemm_tiled_task_neon
#include "gemm_tiled_task.inc"

#endif /* TN_HAS_NEON && !TN_HAS_AVX2 */
