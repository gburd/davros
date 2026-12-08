/*
 * math/kvq8_neon.c — NEON int8 KV-cache kernels (see math/kvq4_kernels.h,
 * --kv-type i8; row 5-150).
 *
 * dot: sum_i q_i * k_i over int8 k widened to float 4 lanes at a time in
 * four chains, the lanes reduced once a row; axpy: out_i += a * v_i. A tail
 * of fewer than 16 values runs in scalar code.
 */
#include "core/platform.h"
#include "kv_cache/kv_quant_ops.h"
#include "math/kvq4_kernels.h"

#if TN_HAS_NEON

#include <arm_neon.h>

/* The 16 int8 values at b as four 4-float vectors. */
static inline void widen16(const tn_i8 *b, float32x4_t c[4]) {
    const int8x16_t x = vld1q_s8(b);
    const int16x8_t lo = vmovl_s8(vget_low_s8(x)), hi = vmovl_s8(vget_high_s8(x));
    c[0] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(lo)));
    c[1] = vcvtq_f32_s32(vmovl_s16(vget_high_s16(lo)));
    c[2] = vcvtq_f32_s32(vmovl_s16(vget_low_s16(hi)));
    c[3] = vcvtq_f32_s32(vmovl_s16(vget_high_s16(hi)));
}

float kvq8_dot_neon(const float *q, const tn_i8 *k, int n) {
    float32x4_t acc[4] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f), vdupq_n_f32(0.0f),
                           vdupq_n_f32(0.0f) };
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t c[4];
        widen16(k + i, c);
        for (int j = 0; j < 4; j++) acc[j] = vfmaq_f32(acc[j], vld1q_f32(q + i + 4 * j), c[j]);
    }
    float t = vaddvq_f32(vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3])));
    for (; i < n; i++) t += q[i] * (float)k[i];
    return t;
}

void kvq8_axpy_neon(float *out, float a, const tn_i8 *v, int n) {
    const float32x4_t av = vdupq_n_f32(a);
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        float32x4_t c[4];
        widen16(v + i, c);
        for (int j = 0; j < 4; j++) {
            float *o = out + i + 4 * j;
            vst1q_f32(o, vfmaq_f32(vld1q_f32(o), av, c[j]));
        }
    }
    for (; i < n; i++) out[i] += a * (float)v[i];
}

#endif /* TN_HAS_NEON */
