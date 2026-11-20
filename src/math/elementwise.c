#include "math/elementwise.h"
#include <math.h>
#include "core/platform.h"
#if TN_HAS_NEON
#include <arm_neon.h>
#endif

void vec_add(float *out, const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = a[i] + b[i];
    }
}

void vec_mul(float *out, const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++) {
        out[i] = a[i] * b[i];
    }
}

void vec_scale(float *x, float s, int n) {
    for (int i = 0; i < n; i++) {
        x[i] *= s;
    }
}

void silu(float *x, int n) {
    for (int i = 0; i < n; i++) {
        x[i] = x[i] / (1.0f + expf(-x[i]));
    }
}

void relu2_scalar(float *x, int n) {
    for (int i = 0; i < n; i++) {
        float v = x[i] < 0.0f ? 0.0f : x[i];
        x[i] = v * v;
    }
}

float vec_dot(const float *a, const float *b, int n) {
    float sum = 0.0f;
    int i = 0;
#if TN_HAS_NEON
    /* The attention score dot on ARM builds (no AVX tier): gcc keeps the
     * scalar loop's strict order and does not vectorize it.  Two FMA chains
     * of four lanes, as vec_dot_avx2 reorders the sum on x86. */
    float32x4_t s0 = vdupq_n_f32(0.0f), s1 = vdupq_n_f32(0.0f);
    for (; i + 8 <= n; i += 8) {
        s0 = vfmaq_f32(s0, vld1q_f32(a + i), vld1q_f32(b + i));
        s1 = vfmaq_f32(s1, vld1q_f32(a + i + 4), vld1q_f32(b + i + 4));
    }
    sum = vaddvq_f32(vaddq_f32(s0, s1));
#endif
    for (; i < n; i++) {
        sum += a[i] * b[i];
    }
    return sum;
}

void vec_saxpy(float *out, float scale, const float *v, int n) {
    for (int i = 0; i < n; i++) out[i] += scale * v[i];
}
