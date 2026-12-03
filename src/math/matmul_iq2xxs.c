/*
 * matmul_iq2xxs.c — IQ2_XXS x Q8K row dot (2026-11-17).
 * Layout and numerics: include/math/matmul_iq2xxs.h.
 *
 * The AVX2 path is llama.cpp's ggml_vec_dot_iq2_xxs_q8_K (arch/x86/quants.c):
 * two groups (64 weights) per step; the grid bytes are gathered as four
 * u64 per group, the signs applied to the activations with psignb from a
 * table of +1/-1 bytes per 7-bit sign index (k_even_signs: bit j of the
 * index, or the parity of the index for j = 7, selects -1), and the
 * products summed with maddubs, then madd by the group scale 2 ls + 1.
 */

#include "math/matmul_iq2xxs.h"
#include "core/f16.h"
#include "core/gguf_quant.h"
#include "core/platform.h"
#include <string.h>

#if TN_HAS_AVX2
#  include <immintrin.h>
#endif

#include "math/kernel_copies.h"
#if TN_KERNEL_OWNS_DATA
/* Sign index i -> eight bytes, 0x01 or 0xFF (-1), byte j for weight j (matmul_iq2xxs.h). */
const uint64_t tn_iq_even_signs[128] = {
    0x0101010101010101ull, 0xff010101010101ffull, 0xff0101010101ff01ull, 0x010101010101ffffull,
    0xff01010101ff0101ull, 0x0101010101ff01ffull, 0x0101010101ffff01ull, 0xff01010101ffffffull,
    0xff010101ff010101ull, 0x01010101ff0101ffull, 0x01010101ff01ff01ull, 0xff010101ff01ffffull,
    0x01010101ffff0101ull, 0xff010101ffff01ffull, 0xff010101ffffff01ull, 0x01010101ffffffffull,
    0xff0101ff01010101ull, 0x010101ff010101ffull, 0x010101ff0101ff01ull, 0xff0101ff0101ffffull,
    0x010101ff01ff0101ull, 0xff0101ff01ff01ffull, 0xff0101ff01ffff01ull, 0x010101ff01ffffffull,
    0x010101ffff010101ull, 0xff0101ffff0101ffull, 0xff0101ffff01ff01ull, 0x010101ffff01ffffull,
    0xff0101ffffff0101ull, 0x010101ffffff01ffull, 0x010101ffffffff01ull, 0xff0101ffffffffffull,
    0xff01ff0101010101ull, 0x0101ff01010101ffull, 0x0101ff010101ff01ull, 0xff01ff010101ffffull,
    0x0101ff0101ff0101ull, 0xff01ff0101ff01ffull, 0xff01ff0101ffff01ull, 0x0101ff0101ffffffull,
    0x0101ff01ff010101ull, 0xff01ff01ff0101ffull, 0xff01ff01ff01ff01ull, 0x0101ff01ff01ffffull,
    0xff01ff01ffff0101ull, 0x0101ff01ffff01ffull, 0x0101ff01ffffff01ull, 0xff01ff01ffffffffull,
    0x0101ffff01010101ull, 0xff01ffff010101ffull, 0xff01ffff0101ff01ull, 0x0101ffff0101ffffull,
    0xff01ffff01ff0101ull, 0x0101ffff01ff01ffull, 0x0101ffff01ffff01ull, 0xff01ffff01ffffffull,
    0xff01ffffff010101ull, 0x0101ffffff0101ffull, 0x0101ffffff01ff01ull, 0xff01ffffff01ffffull,
    0x0101ffffffff0101ull, 0xff01ffffffff01ffull, 0xff01ffffffffff01ull, 0x0101ffffffffffffull,
    0xffff010101010101ull, 0x01ff0101010101ffull, 0x01ff01010101ff01ull, 0xffff01010101ffffull,
    0x01ff010101ff0101ull, 0xffff010101ff01ffull, 0xffff010101ffff01ull, 0x01ff010101ffffffull,
    0x01ff0101ff010101ull, 0xffff0101ff0101ffull, 0xffff0101ff01ff01ull, 0x01ff0101ff01ffffull,
    0xffff0101ffff0101ull, 0x01ff0101ffff01ffull, 0x01ff0101ffffff01ull, 0xffff0101ffffffffull,
    0x01ff01ff01010101ull, 0xffff01ff010101ffull, 0xffff01ff0101ff01ull, 0x01ff01ff0101ffffull,
    0xffff01ff01ff0101ull, 0x01ff01ff01ff01ffull, 0x01ff01ff01ffff01ull, 0xffff01ff01ffffffull,
    0xffff01ffff010101ull, 0x01ff01ffff0101ffull, 0x01ff01ffff01ff01ull, 0xffff01ffff01ffffull,
    0x01ff01ffffff0101ull, 0xffff01ffffff01ffull, 0xffff01ffffffff01ull, 0x01ff01ffffffffffull,
    0x01ffff0101010101ull, 0xffffff01010101ffull, 0xffffff010101ff01ull, 0x01ffff010101ffffull,
    0xffffff0101ff0101ull, 0x01ffff0101ff01ffull, 0x01ffff0101ffff01ull, 0xffffff0101ffffffull,
    0xffffff01ff010101ull, 0x01ffff01ff0101ffull, 0x01ffff01ff01ff01ull, 0xffffff01ff01ffffull,
    0x01ffff01ffff0101ull, 0xffffff01ffff01ffull, 0xffffff01ffffff01ull, 0x01ffff01ffffffffull,
    0xffffffff01010101ull, 0x01ffffff010101ffull, 0x01ffffff0101ff01ull, 0xffffffff0101ffffull,
    0x01ffffff01ff0101ull, 0xffffffff01ff01ffull, 0xffffffff01ffff01ull, 0x01ffffff01ffffffull,
    0x01ffffffff010101ull, 0xffffffffff0101ffull, 0xffffffffff01ff01ull, 0x01ffffffff01ffffull,
    0xffffffffffff0101ull, 0x01ffffffffff01ffull, 0x01ffffffffffff01ull, 0xffffffffffffffffull,
};
#endif


static inline float iq2_f16(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return tn_f16_to_f32(h);
}

float tn_dot_iq2xxs_q8k_scalar(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_IQ2XXS_BYTES;
        const float d = iq2_f16(blk) * a[b].d;
        const int8_t *q8 = a[b].qs;
        int32_t bsum = 0;
        for (int g = 0; g < 8; g++) {
            const uint8_t *grp = blk + 2 + 8 * g;
            uint32_t sg;
            memcpy(&sg, grp + 4, 4);
            int32_t sumi = 0;
            for (int l = 0; l < 4; l++) {
                const uint64_t gv = tn_iq2xxs_grid[grp[l]];
                const uint32_t si = (sg >> (7 * l)) & 127u;
                uint32_t par = si ^ (si >> 4);
                par ^= par >> 2;
                par ^= par >> 1;
                const uint32_t signs = si | ((par & 1u) << 7);   /* 8th sign: parity */
                for (int j = 0; j < 8; j++) {
                    const int m = (int)((gv >> (8 * j)) & 0xFF);
                    sumi += ((signs >> j) & 1u) ? -m * q8[j] : m * q8[j];
                }
                q8 += 8;
            }
            bsum += sumi * (int32_t)(2 * (sg >> 28) + 1);
        }
        sumf += d * (float)bsum;
    }
    return 0.125f * sumf;
}

float tn_dot_iq2xxs_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
#if TN_HAS_AVX2
    __m256 acc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_IQ2XXS_BYTES;
        const float d = iq2_f16(blk) * a[b].d;
        const uint8_t *q2 = blk + 2;
        const int8_t *q8 = a[b].qs;
        __m256i s1 = _mm256_setzero_si256(), s2 = _mm256_setzero_si256();
        for (int g = 0; g < 8; g += 2) {
            const __m256i q8a = _mm256_loadu_si256((const __m256i *)q8);
            const __m256i q8b = _mm256_loadu_si256((const __m256i *)(q8 + 32));
            q8 += 64;
            uint32_t aux[4];
            memcpy(aux, q2, 16);
            q2 += 16;
            const uint8_t *i8 = (const uint8_t *)aux;
            const __m256i ga = _mm256_set_epi64x((long long)tn_iq2xxs_grid[i8[3]], (long long)tn_iq2xxs_grid[i8[2]],
                                                 (long long)tn_iq2xxs_grid[i8[1]], (long long)tn_iq2xxs_grid[i8[0]]);
            const __m256i gb = _mm256_set_epi64x((long long)tn_iq2xxs_grid[i8[11]], (long long)tn_iq2xxs_grid[i8[10]],
                                                 (long long)tn_iq2xxs_grid[i8[9]], (long long)tn_iq2xxs_grid[i8[8]]);
            const __m256i sa = _mm256_set_epi64x((long long)tn_iq_even_signs[(aux[1] >> 21) & 127],
                                                 (long long)tn_iq_even_signs[(aux[1] >> 14) & 127],
                                                 (long long)tn_iq_even_signs[(aux[1] >> 7) & 127],
                                                 (long long)tn_iq_even_signs[aux[1] & 127]);
            const __m256i sb = _mm256_set_epi64x((long long)tn_iq_even_signs[(aux[3] >> 21) & 127],
                                                 (long long)tn_iq_even_signs[(aux[3] >> 14) & 127],
                                                 (long long)tn_iq_even_signs[(aux[3] >> 7) & 127],
                                                 (long long)tn_iq_even_signs[aux[3] & 127]);
            const __m256i da = _mm256_maddubs_epi16(ga, _mm256_sign_epi8(q8a, sa));
            const __m256i db = _mm256_maddubs_epi16(gb, _mm256_sign_epi8(q8b, sb));
            s1 = _mm256_add_epi32(s1, _mm256_madd_epi16(da, _mm256_set1_epi16((short)(2 * (aux[1] >> 28) + 1))));
            s2 = _mm256_add_epi32(s2, _mm256_madd_epi16(db, _mm256_set1_epi16((short)(2 * (aux[3] >> 28) + 1))));
        }
        acc = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(s1, s2)), acc);
    }
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    return 0.125f * _mm_cvtss_f32(_mm_add_ss(s, _mm_movehdup_ps(s)));
#else
    return tn_dot_iq2xxs_q8k_scalar(row, a, nb);
#endif
}

/* ── IQ1_S (2026-12-03) ───────────────────────────────────────────────────── */

/* Super-block b's exact sums: *isum = sum over sub-blocks of (2 ls + 1)
 * * sum(grid * q8), *qsum = sum over sub-blocks of +-(2 ls + 1) * sum(q8),
 * the sign the sub-block's delta's. */
static void iq1s_block_sums(const uint8_t *blk, const TnQ8KActBlock *a, int32_t *isum,
                            int32_t *qsum) {
    const uint8_t *qs = blk + 2;
    int32_t si = 0, sq = 0;
    for (int ib = 0; ib < 8; ib++) {
        uint16_t qh;
        memcpy(&qh, blk + 34 + 2 * ib, 2);
        const int ls = 2 * ((qh >> 12) & 7) + 1;
        const int8_t *q8 = a->qs + 32 * ib;
        int32_t s = 0;
#if TN_HAS_AVX2
        /* Group l's index: qs[l] | ((qh >> 3l) & 7) << 8. */
        const __m256i g = _mm256_set_epi64x(
            (long long)tn_iq1s_grid[qs[3] | (((unsigned)qh >> 1) & 0x700u)],
            (long long)tn_iq1s_grid[qs[2] | (((unsigned)qh << 2) & 0x700u)],
            (long long)tn_iq1s_grid[qs[1] | (((unsigned)qh << 5) & 0x700u)],
            (long long)tn_iq1s_grid[qs[0] | (((unsigned)qh << 8) & 0x700u)]);
        const __m256i qv = _mm256_loadu_si256((const __m256i *)q8);
        /* grid values are -1, 0, 1: sign_epi8 applies them to q8 exactly. */
        const __m256i p = _mm256_sign_epi8(qv, g);
        const __m256i s16 = _mm256_maddubs_epi16(_mm256_set1_epi8(1), p);
        const __m256i s32 = _mm256_madd_epi16(s16, _mm256_set1_epi16(1));
        __m128i r = _mm_add_epi32(_mm256_castsi256_si128(s32), _mm256_extracti128_si256(s32, 1));
        r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4E));
        r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xB1));
        s = _mm_cvtsi128_si32(r);
#else
        for (int l = 0; l < 4; l++) {
            const unsigned idx = qs[l] | ((((unsigned)qh >> (3 * l)) & 7u) << 8);
            const int8_t *g = (const int8_t *)(tn_iq1s_grid + idx);
            for (int j = 0; j < 8; j++) s += g[j] * q8[8 * l + j];
        }
#endif
        const int32_t qs16 = a->bsums[2 * ib] + a->bsums[2 * ib + 1];
        si += ls * s;
        sq += (qh & 0x8000 ? -ls : ls) * qs16;
        qs += 4;
    }
    *isum = si;
    *qsum = sq;
}

float tn_dot_iq1s_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_IQ1S_BYTES;
        int32_t isum, qsum;
        iq1s_block_sums(blk, a + b, &isum, &qsum);
        sumf += iq2_f16(blk) * a[b].d * ((float)isum + 0.125f * (float)qsum);
    }
    return sumf;
}

/* ── TQ1_0 (2026-12-03) ───────────────────────────────────────────────────── */

/* Block blk's exact sum of digit * q8 (the weight order of
 * gguf_dequant_tq1_0). */
static int32_t tq1_0_block_sum(const uint8_t *blk, const int8_t *q8) {
    int32_t s = 0;
    for (int n = 0; n < 5; n++)
        for (int m = 0; m < 32; m++) s += tn_tq1_0_digit(blk[m], n) * q8[32 * n + m];
    for (int n = 0; n < 5; n++)
        for (int m = 0; m < 16; m++) s += tn_tq1_0_digit(blk[32 + m], n) * q8[160 + 16 * n + m];
    for (int n = 0; n < 4; n++)
        for (int j = 0; j < 4; j++) s += tn_tq1_0_digit(blk[48 + j], n) * q8[240 + 4 * n + j];
    return s;
}

/* shortcut: a scalar digit decode per weight; a SIMD form (llama.cpp's
 * vec_dot_tq1_0_q8_K multiplies by 3^n in 8-bit lanes) when a TQ1_0 model
 * is run for speed rather than to load at all. */
float tn_dot_tq1_0_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_TQ1_0_BYTES;
        sumf += iq2_f16(blk + 52) * a[b].d * (float)tq1_0_block_sum(blk, a[b].qs);
    }
    return sumf;
}

#if TN_HAS_AVX2
/* Vectors per row decode in tn_dot_iq2xxs_q8k_multi (16 ymm registers:
 * the four gathered vectors, a sum and an accumulator per vector). */
#define IQ2_MULTI_T 4

#if defined(__GNUC__)
#  define IQ2_MULTI_INLINE static inline __attribute__((always_inline))
#else
#  define IQ2_MULTI_INLINE static inline
#endif

/* tn_dot_iq2xxs_q8k for nt <= IQ2_MULTI_T vectors at once. Per vector the
 * group-pair integer sums go into one accumulator instead of two (exact
 * int32 additions, so the same lanes), then the same float update per
 * block and the same horizontal sum. */
IQ2_MULTI_INLINE void iq2xxs_multi4(const uint8_t *row, const TnQ8KActBlock *const *acts,
                                    const int nt, int nb, float *out) {
    __m256 acc[IQ2_MULTI_T];
    for (int t = 0; t < nt; t++) acc[t] = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_IQ2XXS_BYTES;
        const float dw = iq2_f16(blk);
        const uint8_t *q2 = blk + 2;
        __m256i s[IQ2_MULTI_T];
        for (int t = 0; t < nt; t++) s[t] = _mm256_setzero_si256();
        for (int g = 0; g < 8; g += 2) {
            uint32_t aux[4];
            memcpy(aux, q2, 16);
            q2 += 16;
            const uint8_t *i8 = (const uint8_t *)aux;
            const __m256i ga = _mm256_set_epi64x((long long)tn_iq2xxs_grid[i8[3]],
                                                 (long long)tn_iq2xxs_grid[i8[2]],
                                                 (long long)tn_iq2xxs_grid[i8[1]],
                                                 (long long)tn_iq2xxs_grid[i8[0]]);
            const __m256i gb = _mm256_set_epi64x((long long)tn_iq2xxs_grid[i8[11]],
                                                 (long long)tn_iq2xxs_grid[i8[10]],
                                                 (long long)tn_iq2xxs_grid[i8[9]],
                                                 (long long)tn_iq2xxs_grid[i8[8]]);
            const __m256i sa = _mm256_set_epi64x((long long)tn_iq_even_signs[(aux[1] >> 21) & 127],
                                                 (long long)tn_iq_even_signs[(aux[1] >> 14) & 127],
                                                 (long long)tn_iq_even_signs[(aux[1] >> 7) & 127],
                                                 (long long)tn_iq_even_signs[aux[1] & 127]);
            const __m256i sb = _mm256_set_epi64x((long long)tn_iq_even_signs[(aux[3] >> 21) & 127],
                                                 (long long)tn_iq_even_signs[(aux[3] >> 14) & 127],
                                                 (long long)tn_iq_even_signs[(aux[3] >> 7) & 127],
                                                 (long long)tn_iq_even_signs[aux[3] & 127]);
            const __m256i la = _mm256_set1_epi16((short)(2 * (aux[1] >> 28) + 1));
            const __m256i lb = _mm256_set1_epi16((short)(2 * (aux[3] >> 28) + 1));
            for (int t = 0; t < nt; t++) {
                const int8_t *q8 = acts[t][b].qs + 32 * g;
                const __m256i q8a = _mm256_loadu_si256((const __m256i *)q8);
                const __m256i q8b = _mm256_loadu_si256((const __m256i *)(q8 + 32));
                const __m256i da = _mm256_maddubs_epi16(ga, _mm256_sign_epi8(q8a, sa));
                const __m256i db = _mm256_maddubs_epi16(gb, _mm256_sign_epi8(q8b, sb));
                s[t] = _mm256_add_epi32(s[t], _mm256_add_epi32(_mm256_madd_epi16(da, la),
                                                               _mm256_madd_epi16(db, lb)));
            }
        }
        for (int t = 0; t < nt; t++)
            acc[t] = _mm256_fmadd_ps(_mm256_set1_ps(dw * acts[t][b].d), _mm256_cvtepi32_ps(s[t]),
                                     acc[t]);
    }
    for (int t = 0; t < nt; t++) {
        __m128 v = _mm_add_ps(_mm256_castps256_ps128(acc[t]), _mm256_extractf128_ps(acc[t], 1));
        v = _mm_add_ps(v, _mm_movehl_ps(v, v));
        out[t] = 0.125f * _mm_cvtss_f32(_mm_add_ss(v, _mm_movehdup_ps(v)));
    }
}
#endif

void tn_dot_iq2xxs_q8k_multi(const uint8_t *row, const TnQ8KActBlock *const *acts, int n_acts,
                             int n_blocks, float *out) {
    int t = 0;
#if TN_HAS_AVX2
    for (; t + 4 <= n_acts; t += 4) iq2xxs_multi4(row, acts + t, 4, n_blocks, out + t);
    switch (n_acts - t) {
    case 3: iq2xxs_multi4(row, acts + t, 3, n_blocks, out + t); return;
    case 2: iq2xxs_multi4(row, acts + t, 2, n_blocks, out + t); return;
    default: break;
    }
#endif
    for (; t < n_acts; t++) out[t] = tn_dot_iq2xxs_q8k(row, acts[t], n_blocks);
}
