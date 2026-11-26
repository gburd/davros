/*
 * matmul_nvfp4.c — NVFP4 x Q8_0 row dot and GEMV (2026-11-17).
 * Layout and numerics: include/math/matmul_nvfp4.h.
 *
 * The AVX2 path is llama.cpp's ggml_vec_dot_nvfp4_q8_0 (arch/x86/quants.c):
 * the codes go through a 16-byte table lookup (pshufb), the low and high
 * nibbles of two sub-blocks are interleaved so they line up with one Q8_0
 * activation block, and maddubs + madd give one int32 per 4 weights, so the
 * eight lanes of a 32-weight half hold sub-block 2h in lanes 0..3 and
 * sub-block 2h + 1 in lanes 4..7.
 */

#include "math/matmul_nvfp4.h"
#include "core/fp8.h"
#include "core/platform.h"
#include "memory/thread_buf.h"
#include "memory/safe_alloc.h"
#include <string.h>

#if TN_HAS_AVX2
#  include <immintrin.h>
#endif

#include "math/kernel_copies.h"
#if TN_KERNEL_OWNS_DATA
const int8_t tn_kvalues_fp4[16] = { 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12 };
#endif

float tn_dot_nvfp4_q8_0_scalar(const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
    float sum = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_NVFP4_BYTES;
        for (int sb = 0; sb < 4; sb++) {
            const TnQ8_0ActBlock *ab = &a[2 * b + sb / 2];
            const int8_t *q8 = ab->qs + (sb % 2) * 16;
            int32_t si = 0;
            for (int j = 0; j < 8; j++) {
                const uint8_t q = blk[4 + 8 * sb + j];
                si += q8[j] * tn_kvalues_fp4[q & 0x0F] + q8[j + 8] * tn_kvalues_fp4[q >> 4];
            }
            sum += ab->d * tn_ue4m3_half_to_f32(blk[sb]) * (float)si;
        }
    }
    return sum;
}

float tn_dot_nvfp4_q8_0(const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
#if TN_HAS_AVX2
    const __m128i values = _mm_loadu_si128((const __m128i *)tn_kvalues_fp4);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_NVFP4_BYTES;
        const uint8_t *qs = blk + 4;
        __m256i p[2];
        for (int h = 0; h < 2; h++) {
            const __m128i bits = _mm_loadu_si128((const __m128i *)(qs + 16 * h));
            const __m128i lo = _mm_shuffle_epi8(values, _mm_and_si128(bits, m4));
            const __m128i hi = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4));
            const __m256i w = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi));
            const __m256i qa = _mm256_loadu_si256((const __m256i *)a[2 * b + h].qs);
            const __m256i prod = _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(qa, w));
            p[h] = _mm256_madd_epi16(prod, ones);
        }
        const float da0 = a[2 * b].d, da1 = a[2 * b + 1].d;
        const __m256 s01 = _mm256_set_m128(_mm_set1_ps(tn_ue4m3_half_to_f32(blk[1]) * da0),
                                           _mm_set1_ps(tn_ue4m3_half_to_f32(blk[0]) * da0));
        const __m256 s23 = _mm256_set_m128(_mm_set1_ps(tn_ue4m3_half_to_f32(blk[3]) * da1),
                                           _mm_set1_ps(tn_ue4m3_half_to_f32(blk[2]) * da1));
        acc = _mm256_fmadd_ps(s01, _mm256_cvtepi32_ps(p[0]), acc);
        acc = _mm256_fmadd_ps(s23, _mm256_cvtepi32_ps(p[1]), acc);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
#else
    return tn_dot_nvfp4_q8_0_scalar(row, a, nb);
#endif
}

typedef struct {
    float *out;
    const uint8_t *w;
    const TnQ8_0ActBlock *acts;   /* [n_tokens][n / 32] */
    size_t row_bytes;
    int n_blocks, d, n_tokens;
    float scale;
} NvFp4Args;

#if TN_HAS_AVX2
/* Rows of NVFP4_TILE_T tokens at once (2026-11-17, prompt chunks): each
 * block's codes are looked up and interleaved once and dotted against every
 * token's two activation blocks, and the four sub-block scales decoded
 * once. Per token the arithmetic is tn_dot_nvfp4_q8_0's, in its order, so
 * the result is bit-identical to it whatever the number of tokens. */
#define NVFP4_TILE_T 4
static void nvfp4_row_tokens(const uint8_t *row, const TnQ8_0ActBlock *acts, int nb, int n_tok,
                             float scale, float *out, size_t out_stride) {
    const __m128i values = _mm_loadu_si128((const __m128i *)tn_kvalues_fp4);
    const __m128i m4 = _mm_set1_epi8(0x0F);
    const __m256i ones = _mm256_set1_epi16(1);
    const size_t astride = (size_t)(2 * nb);
    __m256 acc[NVFP4_TILE_T];
    for (int t = 0; t < n_tok; t++) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_NVFP4_BYTES;
        __m256i w[2], aw[2];
        for (int h = 0; h < 2; h++) {
            const __m128i bits = _mm_loadu_si128((const __m128i *)(blk + 4 + 16 * h));
            const __m128i lo = _mm_shuffle_epi8(values, _mm_and_si128(bits, m4));
            const __m128i hi = _mm_shuffle_epi8(values, _mm_and_si128(_mm_srli_epi16(bits, 4), m4));
            w[h] = _mm256_set_m128i(_mm_unpackhi_epi64(lo, hi), _mm_unpacklo_epi64(lo, hi));
            aw[h] = _mm256_sign_epi8(w[h], w[h]);
        }
        const float d0 = tn_ue4m3_half_to_f32(blk[0]), d1 = tn_ue4m3_half_to_f32(blk[1]);
        const float d2 = tn_ue4m3_half_to_f32(blk[2]), d3 = tn_ue4m3_half_to_f32(blk[3]);
        for (int t = 0; t < n_tok; t++) {
            const TnQ8_0ActBlock *a = acts + (size_t)t * astride + 2 * (size_t)b;
            __m256i p[2];
            for (int h = 0; h < 2; h++) {
                const __m256i qa = _mm256_loadu_si256((const __m256i *)a[h].qs);
                p[h] = _mm256_madd_epi16(_mm256_maddubs_epi16(aw[h], _mm256_sign_epi8(qa, w[h])), ones);
            }
            const __m256 s01 = _mm256_set_m128(_mm_set1_ps(d1 * a[0].d), _mm_set1_ps(d0 * a[0].d));
            const __m256 s23 = _mm256_set_m128(_mm_set1_ps(d3 * a[1].d), _mm_set1_ps(d2 * a[1].d));
            acc[t] = _mm256_fmadd_ps(s01, _mm256_cvtepi32_ps(p[0]), acc[t]);
            acc[t] = _mm256_fmadd_ps(s23, _mm256_cvtepi32_ps(p[1]), acc[t]);
        }
    }
    for (int t = 0; t < n_tok; t++) {
        __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
        s = _mm_add_ps(s, _mm_movehl_ps(s, s));
        out[(size_t)t * out_stride] = scale * _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
    }
}
#endif

static void nvfp4_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const NvFp4Args *a = (const NvFp4Args *)arg;
    const size_t astride = (size_t)(2 * a->n_blocks);
    for (int r = start; r < end; r++) {
        const uint8_t *row = a->w + (size_t)r * a->row_bytes;
        int k = 0;
#if TN_HAS_AVX2
        if (a->n_tokens > 1)
            for (; k < a->n_tokens; k += NVFP4_TILE_T) {
                const int n = a->n_tokens - k < NVFP4_TILE_T ? a->n_tokens - k : NVFP4_TILE_T;
                nvfp4_row_tokens(row, a->acts + (size_t)k * astride, a->n_blocks, n, a->scale,
                                 a->out + (size_t)k * (size_t)a->d + (size_t)r, (size_t)a->d);
            }
#endif
        for (; k < a->n_tokens; k++)
            a->out[(size_t)k * (size_t)a->d + (size_t)r] =
                a->scale * tn_dot_nvfp4_q8_0(row, a->acts + (size_t)k * astride, a->n_blocks);
    }
}

/* the tokens quantized, one buffer per dispatching thread */
static TN_THREAD_LOCAL TnThreadBuf s_nvfp4_acts;

int parallel_matmul_nvfp4(float *out, const float *x, const uint8_t *w, float scale,
                          int n, int d, int n_tokens, ThreadPool *tp) {
    if (!out || !x || !w || n <= 0 || n % TN_NVFP4_BLOCK != 0 || d <= 0 || n_tokens <= 0)
        return -1;
    const int nb = n / TN_NVFP4_BLOCK, na = n / TN_Q8_0_BLOCK;
    size_t bytes;
    if (tn_size_mul3((size_t)na, (size_t)n_tokens, sizeof(TnQ8_0ActBlock), &bytes)) return -1;
    TnQ8_0ActBlock *acts = (TnQ8_0ActBlock *)tn_thread_buf(&s_nvfp4_acts, bytes);
    if (!acts) return -1;
    for (int k = 0; k < n_tokens; k++)
        tn_quantize_q8_0_act(acts + (size_t)k * (size_t)na, x + (size_t)k * (size_t)n, na);
    NvFp4Args a = { out, w, acts, (size_t)nb * TN_NVFP4_BYTES, nb, d, n_tokens, scale };
    if (tp) threadpool_dispatch(tp, nvfp4_task, &a, d);
    else    nvfp4_task(&a, 0, 0, d);
    return 0;
}
