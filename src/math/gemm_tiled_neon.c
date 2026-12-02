/*
 * gemm_tiled_neon.c: the NEON tile of the tiled GEMM (math/gemm_tiled.c),
 * each pair summed in the NEON vec_dot()'s order. Empty on x86.
 */
#include "math/gemm_tiled_kernels.h"
#include "core/f16.h"

#if TN_HAS_NEON && !TN_HAS_AVX2

#include <arm_neon.h>
#include <string.h>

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

/* 4 F16 or BF16 weights as F32 (exact). */
static inline float32x4_t gt_w16x4(const tn_u16 *p, int bf16) {
    const uint16x4_t h = vld1_u16(p);
    if (bf16) return vreinterpretq_f32_u32(vshll_n_u16(h, 16));
    return vcvt_f32_f16(vreinterpret_f16_u16(h));
}

/* One F16 or BF16 weight as F32 (exact). */
static inline float gt_w16x1(tn_u16 v, int bf16) {
    if (!bf16) return tn_f16_to_f32(v);
    const uint32_t u = (uint32_t)v << 16;
    float f;
    memcpy(&f, &u, sizeof(f));
    return f;
}

/* GT_RM1 rows against one token in vec_dot's order (two 4-lane chains a
 * row, gt_tile's with one token). */
static inline void gt_rows1(float out[GT_RM1], const tn_u16 *const w[GT_RM1], const float *x,
                            int n, int bf16) {
    float32x4_t lo[GT_RM1], hi[GT_RM1];
    for (int i = 0; i < GT_RM1; i++) lo[i] = hi[i] = vdupq_n_f32(0.0f);
    int j = 0;
    for (; j + 8 <= n; j += 8) {
        const float32x4_t xl = vld1q_f32(x + j), xh = vld1q_f32(x + j + 4);
        for (int i = 0; i < GT_RM1; i++) gt_prefetch_next(w[i] + j, n);
        for (int i = 0; i < GT_RM1; i++) {
            lo[i] = vfmaq_f32(lo[i], gt_w16x4(w[i] + j, bf16), xl);
            hi[i] = vfmaq_f32(hi[i], gt_w16x4(w[i] + j + 4, bf16), xh);
        }
    }
    for (int i = 0; i < GT_RM1; i++) {
        float r = vaddvq_f32(vaddq_f32(lo[i], hi[i]));
        for (int k = j; k < n; k++) r += gt_w16x1(w[i][k], bf16) * x[k];
        out[i] = r;
    }
}

#define GT_TASK tn_gemm_tiled_task_neon
#define GT_GEMV_F16 tn_gemv_tiled_f16_neon
#define GT_GEMV_BF16 tn_gemv_tiled_bf16_neon
#include "gemm_tiled_task.inc"

#endif /* TN_HAS_NEON && !TN_HAS_AVX2 */
