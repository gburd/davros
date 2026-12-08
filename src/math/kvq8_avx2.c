/*
 * math/kvq8_avx2.c — AVX2 int8 KV-cache kernels (see math/kvq4_kernels.h,
 * --kv-type i8; row 5-150).
 *
 * dot: sum_i q_i * k_i over int8 k widened to float 8 lanes at a time in two
 * chains, the lanes reduced once a row; axpy: out_i += a * v_i. A tail of
 * fewer than 16 values runs in scalar code.
 */
#include "core/platform.h"
#include "kv_cache/kv_quant_ops.h"
#include "math/kvq4_kernels.h"

#if TN_HAS_AVX2

#include <immintrin.h>

/* The 8 int8 values at b as a float vector. */
static inline __m256 widen8(const tn_i8 *b) {
    return _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)b)));
}

static inline float hsum8(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}

float kvq8_dot_avx2(const float *q, const tn_i8 *k, int n) {
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) {
        a0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), widen8(k + i), a0);
        a1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8), widen8(k + i + 8), a1);
    }
    float t = hsum8(_mm256_add_ps(a0, a1));
    for (; i < n; i++) t += q[i] * (float)k[i];
    return t;
}

void kvq8_axpy_avx2(float *out, float a, const tn_i8 *v, int n) {
    const __m256 av = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 8 <= n; i += 8)
        _mm256_storeu_ps(out + i, _mm256_fmadd_ps(av, widen8(v + i), _mm256_loadu_ps(out + i)));
    for (; i < n; i++) out[i] += a * (float)v[i];
}

#if TN_KV_I8_GROUP != 32
#error "kvq8g AVX2 kernels assume 32-value blocks"
#endif

/* A scale per 32 values: a block's products sum in its own vector, and the
 * block's scale folds in with one FMA on the 8-lane sum. */
float kvq8g_dot_avx2(const float *q, const tn_i8 *k, const float *scales, int n) {
    __m256 acc = _mm256_setzero_ps();
    for (int g = 0; g < n / 32; g++) {
        const float *qq = q + g * 32;
        const tn_i8 *kk = k + g * 32;
        __m256 b = _mm256_mul_ps(_mm256_loadu_ps(qq), widen8(kk));
        b = _mm256_fmadd_ps(_mm256_loadu_ps(qq + 8), widen8(kk + 8), b);
        b = _mm256_fmadd_ps(_mm256_loadu_ps(qq + 16), widen8(kk + 16), b);
        b = _mm256_fmadd_ps(_mm256_loadu_ps(qq + 24), widen8(kk + 24), b);
        acc = _mm256_fmadd_ps(_mm256_set1_ps(scales[g]), b, acc);
    }
    return hsum8(acc);
}

void kvq8g_axpy_avx2(float *out, float a, const tn_i8 *v, const float *scales, int n) {
    for (int g = 0; g < n / 32; g++)
        kvq8_axpy_avx2(out + g * 32, a * scales[g], v + g * 32, 32);
}

#endif /* TN_HAS_AVX2 */
