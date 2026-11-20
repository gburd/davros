/*
 * mxfp4_dot.c — MXFP4 decode and the MXFP4 x Q8_0 row dot (2026-11-20).
 * Format and numerics: include/transformer/mxfp4_dot.h.
 *
 * The AVX2 path is llama.cpp's ggml_vec_dot_mxfp4_q8_0: a 16-entry byte
 * shuffle turns the codes into int8 values, a signed byte multiply-add
 * against the activation, one float scale (E8M0 x Q8_0 d) per block.
 */
#include "transformer/mxfp4_dot.h"
#include "math/matmul_nvfp4.h"
#include "core/platform.h"
#include <string.h>

#if TN_HAS_AVX2
#include <immintrin.h>
#endif

float tn_e8m0_half_to_f32(uint8_t e) {
    /* e < 2 is a subnormal: 2^-128 and 2^-127 */
    uint32_t bits = e < 2 ? 0x00200000u << e : (uint32_t)(e - 1) << 23;
    float f;
    memcpy(&f, &bits, sizeof(f));
    return f;
}

void tn_dequant_mxfp4(float *out, const void *data, size_t n_elems) {
    const uint8_t *p = (const uint8_t *)data;
    const size_t nb = n_elems / TN_MXFP4_BLOCK;
    for (size_t b = 0; b < nb; b++) {
        const uint8_t *blk = p + b * TN_MXFP4_BYTES;
        const float d = tn_e8m0_half_to_f32(blk[0]);
        float *y = out + b * TN_MXFP4_BLOCK;
        for (int j = 0; j < 16; j++) {
            y[j]      = (float)tn_kvalues_fp4[blk[1 + j] & 0x0F] * d;
            y[j + 16] = (float)tn_kvalues_fp4[blk[1 + j] >> 4] * d;
        }
    }
}

float tn_dot_mxfp4_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
#if TN_HAS_AVX2
    const __m128i values = _mm_loadu_si128((const __m128i *)tn_kvalues_fp4);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_MXFP4_BYTES;
        const __m128i q4 = _mm_loadu_si128((const __m128i *)(blk + 1));
        const __m256i qw = _mm256_set_m128i(
            _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(q4, 4), m4)),
            _mm_shuffle_epi8(values, _mm_and_si128(q4, m4)));
        const __m256i qa = _mm256_loadu_si256((const __m256i *)a[b].qs);
        const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(qw, qw), _mm256_sign_epi8(qa, qw));
        const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
        const __m256 sc = _mm256_set1_ps(tn_e8m0_half_to_f32(blk[0]) * a[b].d);
        acc = _mm256_fmadd_ps(sc, _mm256_cvtepi32_ps(p32), acc);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
#else
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_MXFP4_BYTES;
        int32_t si = 0;
        for (int j = 0; j < 16; j++)
            si += tn_kvalues_fp4[blk[1 + j] & 0x0F] * a[b].qs[j] +
                  tn_kvalues_fp4[blk[1 + j] >> 4] * a[b].qs[j + 16];
        sum += tn_e8m0_half_to_f32(blk[0]) * a[b].d * (float)si;
    }
    return sum;
#endif
}
