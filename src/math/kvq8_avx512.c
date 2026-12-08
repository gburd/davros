/*
 * math/kvq8_avx512.c — AVX-512 int8 KV-cache kernels (see math/kvq4_kernels.h,
 * --kv-type i8; row 5-150).
 *
 * dot: sum_i q_i * k_i over int8 k widened to float 16 lanes at a time, the
 * lanes reduced once a row; axpy: out_i += a * v_i. A tail of fewer than 16
 * values runs in scalar code.
 */
#include "core/platform.h"
#include "kv_cache/kv_quant_ops.h"
#include "math/kvq4_kernels.h"

#if TN_HAS_AVX512

#include <immintrin.h>

/* The 16 int8 values at b as a float vector. */
static inline __m512 widen16(const tn_i8 *b) {
    return _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)b)));
}

float kvq8_dot_avx512(const float *q, const tn_i8 *k, int n) {
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 16 <= n; i += 16) acc = _mm512_fmadd_ps(_mm512_loadu_ps(q + i), widen16(k + i), acc);
    float t = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) t += q[i] * (float)k[i];
    return t;
}

void kvq8_axpy_avx512(float *out, float a, const tn_i8 *v, int n) {
    const __m512 av = _mm512_set1_ps(a);
    int i = 0;
    for (; i + 16 <= n; i += 16)
        _mm512_storeu_ps(out + i, _mm512_fmadd_ps(av, widen16(v + i), _mm512_loadu_ps(out + i)));
    for (; i < n; i++) out[i] += a * (float)v[i];
}

#if TN_KV_I8_GROUP != 32
#error "kvq8g AVX-512 kernels assume 32-value blocks"
#endif

/* A scale per 32 values: a block's products sum in its own vector, and the
 * block's scale folds in with one FMA on the 16-lane sum. */
float kvq8g_dot_avx512(const float *q, const tn_i8 *k, const float *scales, int n) {
    __m512 acc = _mm512_setzero_ps();
    for (int g = 0; g < n / 32; g++) {
        const float *qq = q + g * 32;
        const __m512 b = _mm512_fmadd_ps(_mm512_loadu_ps(qq + 16), widen16(k + g * 32 + 16),
                                         _mm512_mul_ps(_mm512_loadu_ps(qq), widen16(k + g * 32)));
        acc = _mm512_fmadd_ps(_mm512_set1_ps(scales[g]), b, acc);
    }
    return _mm512_reduce_add_ps(acc);
}

void kvq8g_axpy_avx512(float *out, float a, const tn_i8 *v, const float *scales, int n) {
    for (int g = 0; g < n / 32; g++) {
        float *oo = out + g * 32;
        const __m512 as = _mm512_set1_ps(a * scales[g]);
        _mm512_storeu_ps(oo, _mm512_fmadd_ps(as, widen16(v + g * 32), _mm512_loadu_ps(oo)));
        _mm512_storeu_ps(oo + 16,
                         _mm512_fmadd_ps(as, widen16(v + g * 32 + 16), _mm512_loadu_ps(oo + 16)));
    }
}

#endif /* TN_HAS_AVX512 */
