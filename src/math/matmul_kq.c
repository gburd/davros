/*
 * matmul_kq.c: Q5_K, Q3_K and Q2_K x Q8K integer row dots (2026-11-20).
 * See include/math/matmul_kq.h for why.
 *
 * Block layouts (ggml, little-endian), 256 elements each:
 *   Q5_K (176 B): d f16 | dmin f16 | sc12[12] | qh[32] | qs[128]
 *     Element 64g + i (i < 32): low nibble of qs[32g + i] | bit 2g of qh[i] << 4,
 *     sub-block 2g; element 64g + 32 + i: high nibble, bit 2g + 1, sub-block
 *     2g + 1.  w = d * sc * q - dmin * mn (sc12 decoded as Q4_K's).
 *   Q3_K (110 B): hmask[32] | qs[64] | scales[12] | d f16
 *     Element 128h + 32j + i (i < 32): low = (qs[32h + i] >> 2j) & 3,
 *     high bit (hmask[i] >> (4h + j)) & 1, q = low + 4 * high - 4 in [-4, 3];
 *     sub-block (element / 16) with a 6-bit scale minus 32.  w = d * s * q.
 *   Q2_K (84 B): scales[16] | qs[64] | d f16 | dmin f16
 *     Element 128h + 32j + i: q = (qs[32h + i] >> 2j) & 3, sub-block
 *     element / 16 with scale = scales[s] & 15, min = scales[s] >> 4.
 *     w = d * sc * q - dmin * mn.
 *
 * Per block every form computes the same exact int32 sums (the code x
 * activation dot weighted by the sub-block scales, and for Q5_K / Q2_K the
 * mins weighted by the activation bsums), then the same float expression,
 * so scalar, AVX2 and NEON give the same bits.  Q3_K's signed codes are
 * taken as low + 4 * high (0..7) and the -4 comes off as 4 * bsums, which
 * cover exactly one 16-element sub-block each.  On RISC-V with vectors
 * the block sums come from matmul_rvv.c (the same integers), and Q3_K's
 * whole row dot.
 */

#include "math/matmul_kq.h"
#include "core/f16.h"
#include "core/gguf_reader.h"
#include "core/platform.h"
#include "memory/aligned_alloc.h"
#include "memory/thread_buf.h"
#include "math/neon_dot.h"
#include "math/cpu_features.h"
#include "math/matmul_rvv.h"
#include <string.h>

#if TN_HAS_AVX2 || defined(__F16C__)
#  include <immintrin.h>
#endif

/* ── Shared helpers ──────────────────────────────────────────────────────── */

static inline float kq_f16(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
#if TN_HAS_NEON
    return tn_neon_f16_to_f32(h);
#elif defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return tn_f16_to_f32(h);
#endif
}

/* Q4_K / Q5_K 12-byte scales -> 8 six-bit scales and 8 mins. */
static void kq_decode_sc12(const uint8_t *sc12, uint8_t *sc, uint8_t *mn) {
    for (int j = 0; j < 4; j++) {
        sc[j] = sc12[j] & 63;
        mn[j] = sc12[j + 4] & 63;
        sc[j + 4] = (uint8_t)((sc12[j + 8] & 0x0F) | ((sc12[j] >> 6) << 4));
        mn[j + 4] = (uint8_t)((sc12[j + 8] >> 4) | ((sc12[j + 4] >> 6) << 4));
    }
}

/* Q3_K 12-byte scales -> 16 signed scales (6-bit value minus 32). */
static void kq_decode_q3_scales(const uint8_t *p, int8_t *s) {
    for (int j = 0; j < 16; j++) {
        const int lo = j < 8 ? (p[j] & 0x0F) : (p[j - 8] >> 4);
        const int hi = (p[8 + j % 4] >> (2 * (j / 4))) & 3;
        s[j] = (int8_t)((lo | (hi << 4)) - 32);
    }
}

#if TN_HAS_AVX2
static inline int32_t kq_hsum_i32(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

/* sum over 32 elements of u[i] * a[i] * (i < 16 ? s0 : s1); u in 0..63 */
static inline __m256i kq_dot32_2sc(__m256i u, const int8_t *a, int s0, int s1) {
    const __m256i p16 = _mm256_maddubs_epi16(u, _mm256_loadu_si256((const __m256i *)a));
    const __m256i sc = _mm256_set_m128i(_mm_set1_epi16((short)s1), _mm_set1_epi16((short)s0));
    return _mm256_madd_epi16(p16, sc);
}
#endif

#if TN_HAS_NEON && !TN_HAS_AVX2
/* sum over 16 elements of c[i] * a[i], times s, added to acc */
static inline int32x4_t kq_dot16(int32x4_t acc, uint8x16_t c, const int8_t *a, int s) {
    const int32x4_t d = tn_neon_dot_s8(vdupq_n_s32(0), vreinterpretq_s8_u8(c), vld1q_s8(a));
    return vmlaq_n_s32(acc, d, s);
}
#endif

/* sum_j mn[j] * (bsums[2j] + bsums[2j + 1]) for 8 sub-blocks of 32 */
static inline int32_t kq_min_term8(const uint8_t *mn, const int16_t *bsums) {
    int32_t m = 0;
    for (int j = 0; j < 8; j++) m += (int32_t)mn[j] * ((int32_t)bsums[2 * j] + bsums[2 * j + 1]);
    return m;
}

/* ── Q5_K ─────────────────────────────────────────────────────────────────── */

/* Exact sum over the block of sc[sub] * q * a. */
static int32_t q5k_block_dot(const uint8_t *qh, const uint8_t *qs, const uint8_t *sc,
                             const int8_t *a) {
#if TN_HAS_AVX2
    const __m256i m4 = _mm256_set1_epi8(0x0F), b5 = _mm256_set1_epi8(0x10);
    const __m256i hb = _mm256_loadu_si256((const __m256i *)qh);
    __m256i acc = _mm256_setzero_si256();
    for (int g = 0; g < 4; g++) {
        const __m256i q = _mm256_loadu_si256((const __m256i *)(qs + 32 * g));
        /* bit 2g (and 2g + 1) of each qh byte moved to bit 4 */
        const __m256i h0 = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(hb, 2 * g), 4), b5);
        const __m256i h1 = _mm256_and_si256(_mm256_slli_epi16(_mm256_srli_epi16(hb, 2 * g + 1), 4), b5);
        const __m256i lo = _mm256_or_si256(_mm256_and_si256(q, m4), h0);
        const __m256i hi = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q, 4), m4), h1);
        acc = _mm256_add_epi32(acc, kq_dot32_2sc(lo, a + 64 * g, sc[2 * g], sc[2 * g]));
        acc = _mm256_add_epi32(acc, kq_dot32_2sc(hi, a + 64 * g + 32, sc[2 * g + 1], sc[2 * g + 1]));
    }
    return kq_hsum_i32(acc);
#elif TN_HAS_NEON
    const uint8x16_t m4 = vdupq_n_u8(0x0F), b5 = vdupq_n_u8(0x10);
    int32x4_t acc = vdupq_n_s32(0);
    for (int k = 0; k < 2; k++) {
        const uint8x16_t hb = vld1q_u8(qh + 16 * k);
        for (int g = 0; g < 4; g++) {
            const uint8x16_t q = vld1q_u8(qs + 32 * g + 16 * k);
            const uint8x16_t h0 = vandq_u8(vshlq_u8(hb, vdupq_n_s8((int8_t)(4 - 2 * g))), b5);
            const uint8x16_t h1 = vandq_u8(vshlq_u8(hb, vdupq_n_s8((int8_t)(3 - 2 * g))), b5);
            acc = kq_dot16(acc, vorrq_u8(vandq_u8(q, m4), h0), a + 64 * g + 16 * k, sc[2 * g]);
            acc = kq_dot16(acc, vorrq_u8(vshrq_n_u8(q, 4), h1), a + 64 * g + 32 + 16 * k,
                           sc[2 * g + 1]);
        }
    }
    return vaddvq_s32(acc);
#else
#  if TN_ARCH_RISCV
    if (tn_cpu_use_rvv()) return tn_rvv_q5k_block_dot(qh, qs, sc, a);
#  endif
    int32_t sum = 0;
    for (int g = 0; g < 4; g++)
        for (int i = 0; i < 32; i++) {
            const int lo = (qs[32 * g + i] & 0x0F) | (((qh[i] >> (2 * g)) & 1) << 4);
            const int hi = (qs[32 * g + i] >> 4) | (((qh[i] >> (2 * g + 1)) & 1) << 4);
            sum += sc[2 * g] * lo * a[64 * g + i] + sc[2 * g + 1] * hi * a[64 * g + 32 + i];
        }
    return sum;
#endif
}

float tn_dot_q5k_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks) {
    float dot = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row + (size_t)b * TN_Q5K_BYTES;
        const TnQ8KActBlock *act = acts + b;
        uint8_t sc[8], mn[8];
        kq_decode_sc12(blk + 4, sc, mn);
        const int32_t int_dot = q5k_block_dot(blk + 16, blk + 48, sc, act->qs);
        const int32_t int_min = kq_min_term8(mn, act->bsums);
        dot += act->d * (kq_f16(blk) * (float)int_dot - kq_f16(blk + 2) * (float)int_min);
    }
    return dot;
}

/* ── Q3_K / Q2_K: 2-bit planes over 128-element halves ───────────────────── */

/* Exact sum over the block of s[sub] * u * a, with u = the 2-bit code
 * (+ 4 * the hmask bit when hm != NULL) in 0..7. */
static int32_t q2plane_block_dot(const uint8_t *qs, const uint8_t *hm, const int *s,
                                 const int8_t *a) {
#if TN_HAS_AVX2
    const __m256i m3 = _mm256_set1_epi8(0x03), b2 = _mm256_set1_epi8(0x04);
    const __m256i hb = hm ? _mm256_loadu_si256((const __m256i *)hm) : _mm256_setzero_si256();
    __m256i acc = _mm256_setzero_si256();
    for (int h = 0; h < 2; h++) {
        const __m256i q = _mm256_loadu_si256((const __m256i *)(qs + 32 * h));
        for (int j = 0; j < 4; j++) {
            __m256i u = _mm256_and_si256(_mm256_srli_epi16(q, 2 * j), m3);
            if (hm) {
                const int sh = 4 * h + j;   /* hmask bit sh moved to bit 2 */
                const __m256i hbit = sh >= 2 ? _mm256_srli_epi16(hb, sh - 2) : _mm256_slli_epi16(hb, 2 - sh);
                u = _mm256_or_si256(u, _mm256_and_si256(hbit, b2));
            }
            const int s0 = s[8 * h + 2 * j];
            acc = _mm256_add_epi32(acc, kq_dot32_2sc(u, a + 128 * h + 32 * j, s0, s[8 * h + 2 * j + 1]));
        }
    }
    return kq_hsum_i32(acc);
#elif TN_HAS_NEON
    const uint8x16_t m3 = vdupq_n_u8(0x03), b2 = vdupq_n_u8(0x04);
    int32x4_t acc = vdupq_n_s32(0);
    for (int h = 0; h < 2; h++)
        for (int k = 0; k < 2; k++) {
            const uint8x16_t q = vld1q_u8(qs + 32 * h + 16 * k);
            const uint8x16_t hb = hm ? vld1q_u8(hm + 16 * k) : vdupq_n_u8(0);
            for (int j = 0; j < 4; j++) {
                uint8x16_t u = vandq_u8(vshlq_u8(q, vdupq_n_s8((int8_t)(-2 * j))), m3);
                if (hm)
                    u = vorrq_u8(u, vandq_u8(vshlq_u8(hb, vdupq_n_s8((int8_t)(2 - 4 * h - j))), b2));
                acc = kq_dot16(acc, u, a + 128 * h + 32 * j + 16 * k, s[8 * h + 2 * j + k]);
            }
        }
    return vaddvq_s32(acc);
#else
#  if TN_ARCH_RISCV
    /* Q3_K (hm set) has a row dot of its own there. */
    if (!hm && tn_cpu_use_rvv()) return tn_rvv_q2k_block_dot(qs, s, a);
#  endif
    int32_t sum = 0;
    for (int h = 0; h < 2; h++)
        for (int j = 0; j < 4; j++)
            for (int i = 0; i < 32; i++) {
                int u = (qs[32 * h + i] >> (2 * j)) & 3;
                if (hm) u |= ((hm[i] >> (4 * h + j)) & 1) << 2;
                sum += s[8 * h + 2 * j + i / 16] * u * a[128 * h + 32 * j + i];
            }
    return sum;
#endif
}

float tn_dot_q3k_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks) {
#if TN_ARCH_RISCV
    if (tn_cpu_use_rvv()) return tn_rvv_dot_q3k_q8k(row, acts, n_blocks);
#endif
    float dot = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row + (size_t)b * TN_Q3K_BYTES;
        const TnQ8KActBlock *act = acts + b;
        int8_t s8[16];
        int s[16];
        kq_decode_q3_scales(blk + 96, s8);
        int32_t bias = 0;   /* the -4 of every code: 4 * sum s * bsum */
        for (int j = 0; j < 16; j++) { s[j] = s8[j]; bias += s[j] * act->bsums[j]; }
        const int32_t int_dot = q2plane_block_dot(blk + 32, blk, s, act->qs) - 4 * bias;
        dot += kq_f16(blk + 108) * act->d * (float)int_dot;
    }
    return dot;
}

float tn_dot_q2k_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks) {
    float dot = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row + (size_t)b * TN_Q2K_BYTES;
        const TnQ8KActBlock *act = acts + b;
        int s[16];
        int32_t int_min = 0;
        for (int j = 0; j < 16; j++) {
            s[j] = blk[j] & 0x0F;
            int_min += (blk[j] >> 4) * act->bsums[j];
        }
        const int32_t int_dot = q2plane_block_dot(blk + 16, NULL, s, act->qs);
        dot += act->d * (kq_f16(blk + 80) * (float)int_dot - kq_f16(blk + 82) * (float)int_min);
    }
    return dot;
}

/* ── IQ4_XS (2026-12-02) ─────────────────────────────────────────────────── */

/* llama.cpp's kvalues_iq4nl (ggml-common.h), the codebook core/gguf_quant.c
 * dequantizes IQ4_NL and IQ4_XS with. */
static const int8_t kq_iq4nl[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                                     1,    13,   25,  38,  53,  69,  89,  113 };

/* Sub-block ib's 6-bit scale minus 32. */
static inline int iq4xs_scale(const uint8_t *blk, int ib) {
    uint16_t h;
    memcpy(&h, blk + 2, 2);
    return (((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F) | (((h >> (2 * ib)) & 3) << 4)) - 32;
}

/* Exact sum over the block of ls[sub] * kvalues[q] * a. Sub-block ib holds
 * its 32 indices in 16 bytes: element j the low nibble of byte j, element
 * j + 16 the high nibble. */
static int32_t iq4xs_block_dot(const uint8_t *blk, const int8_t *a) {
    const uint8_t *qs = blk + 8;
#if TN_HAS_AVX2
    const __m128i tab = _mm_loadu_si128((const __m128i *)kq_iq4nl), m4 = _mm_set1_epi8(0x0F);
    __m256i acc = _mm256_setzero_si256();
    for (int ib = 0; ib < 8; ib++) {
        const __m128i q = _mm_loadu_si128((const __m128i *)(qs + 16 * ib));
        const __m128i lo = _mm_shuffle_epi8(tab, _mm_and_si128(q, m4));
        const __m128i hi = _mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16(q, 4), m4));
        const __m256i v = _mm256_set_m128i(hi, lo);   /* signed values, element order */
        const __m256i av = _mm256_loadu_si256((const __m256i *)(a + 32 * ib));
        /* sign(v) moves to a, so maddubs sees |v| (<= 127) unsigned */
        const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(v, v), _mm256_sign_epi8(av, v));
        const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
        const __m256i ls = _mm256_set1_epi32(iq4xs_scale(blk, ib));
        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(p32, ls));
    }
    return kq_hsum_i32(acc);
#elif TN_HAS_NEON
    const int8x16_t tab = vld1q_s8(kq_iq4nl);
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    int32x4_t acc = vdupq_n_s32(0);
    for (int ib = 0; ib < 8; ib++) {
        const uint8x16_t q = vld1q_u8(qs + 16 * ib);
        const int8x16_t lo = vqtbl1q_s8(tab, vandq_u8(q, m4));
        const int8x16_t hi = vqtbl1q_s8(tab, vshrq_n_u8(q, 4));
        int32x4_t d = tn_neon_dot_s8(vdupq_n_s32(0), lo, vld1q_s8(a + 32 * ib));
        d = tn_neon_dot_s8(d, hi, vld1q_s8(a + 32 * ib + 16));
        acc = vmlaq_n_s32(acc, d, iq4xs_scale(blk, ib));
    }
    return vaddvq_s32(acc);
#else
    int32_t sum = 0;
    for (int ib = 0; ib < 8; ib++) {
        int32_t s = 0;
        for (int j = 0; j < 16; j++)
            s += kq_iq4nl[qs[16 * ib + j] & 0x0F] * a[32 * ib + j] +
                 kq_iq4nl[qs[16 * ib + j] >> 4] * a[32 * ib + j + 16];
        sum += iq4xs_scale(blk, ib) * s;
    }
    return sum;
#endif
}

float tn_dot_iq4xs_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks) {
    float dot = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row + (size_t)b * TN_IQ4XS_BYTES;
        dot += acts[b].d * kq_f16(blk) * (float)iq4xs_block_dot(blk, acts[b].qs);
    }
    return dot;
}

/* Tokens per decode in the multi-token IQ4_XS dot. */
#define IQ4XS_MT 4

/* One IQ4_XS row against nt <= IQ4XS_MT tokens (token t's blocks at
 * acts[t * stride]), each block's values decoded once for all of them; each
 * out[t] has tn_dot_iq4xs_row_q8k's bits (the same exact int32 block sums,
 * then the same float step per block, in order). */
static void iq4xs_row_multi(const uint8_t *row, const TnQ8KActBlock *acts, size_t stride, int nb,
                            int nt, float *out, size_t out_stride) {
    float dot[IQ4XS_MT] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_IQ4XS_BYTES;
        int32_t isum[IQ4XS_MT] = { 0, 0, 0, 0 };
#if TN_HAS_AVX2
        const uint8_t *qs = blk + 8;
        const __m128i tab = _mm_loadu_si128((const __m128i *)kq_iq4nl), m4 = _mm_set1_epi8(0x0F);
        __m256i acc[IQ4XS_MT];
        for (int t = 0; t < nt; t++) acc[t] = _mm256_setzero_si256();
        for (int ib = 0; ib < 8; ib++) {
            const __m128i q = _mm_loadu_si128((const __m128i *)(qs + 16 * ib));
            const __m256i v = _mm256_set_m128i(
                _mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16(q, 4), m4)),
                _mm_shuffle_epi8(tab, _mm_and_si128(q, m4)));
            const __m256i av = _mm256_sign_epi8(v, v), ls = _mm256_set1_epi32(iq4xs_scale(blk, ib));
            for (int t = 0; t < nt; t++) {
                const __m256i a = _mm256_loadu_si256(
                    (const __m256i *)(acts[(size_t)t * stride + b].qs + 32 * ib));
                const __m256i p16 = _mm256_maddubs_epi16(av, _mm256_sign_epi8(a, v));
                const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
                acc[t] = _mm256_add_epi32(acc[t], _mm256_mullo_epi32(p32, ls));
            }
        }
        for (int t = 0; t < nt; t++) isum[t] = kq_hsum_i32(acc[t]);
#elif TN_HAS_NEON
        const uint8_t *qs = blk + 8;
        const int8x16_t tab = vld1q_s8(kq_iq4nl);
        const uint8x16_t m4 = vdupq_n_u8(0x0F);
        int32x4_t acc[IQ4XS_MT];
        for (int t = 0; t < nt; t++) acc[t] = vdupq_n_s32(0);
        for (int ib = 0; ib < 8; ib++) {
            const uint8x16_t q = vld1q_u8(qs + 16 * ib);
            const int8x16_t lo = vqtbl1q_s8(tab, vandq_u8(q, m4));
            const int8x16_t hi = vqtbl1q_s8(tab, vshrq_n_u8(q, 4));
            const int ls = iq4xs_scale(blk, ib);
            for (int t = 0; t < nt; t++) {
                const int8_t *a = acts[(size_t)t * stride + b].qs + 32 * ib;
                int32x4_t d = tn_neon_dot_s8(vdupq_n_s32(0), lo, vld1q_s8(a));
                d = tn_neon_dot_s8(d, hi, vld1q_s8(a + 16));
                acc[t] = vmlaq_n_s32(acc[t], d, ls);
            }
        }
        for (int t = 0; t < nt; t++) isum[t] = vaddvq_s32(acc[t]);
#else
        for (int t = 0; t < nt; t++)
            isum[t] = iq4xs_block_dot(blk, acts[(size_t)t * stride + b].qs);
#endif
        const float dw = kq_f16(blk);
        for (int t = 0; t < nt; t++) dot[t] += acts[(size_t)t * stride + b].d * dw * (float)isum[t];
    }
    for (int t = 0; t < nt; t++) out[(size_t)t * out_stride] = dot[t];
}

/* ── Multi-token GEMM over the thread pool ───────────────────────────────── */

typedef struct {
    float *out;                   /* [n_tokens][d] */
    const uint8_t *w;
    const TnQ8KActBlock *acts;    /* [n_tokens][n_blocks] */
    size_t row_bytes;
    int n_blocks, d, n_tokens, type;
} KqTokensArgs;

/* shortcut: Q5_K, Q3_K and Q2_K run one row dot per (row, token), the row
 * re-decoded for each token; a shared-decode multi form (as IQ4_XS, Q4_K
 * and Q6_K have) when these types carry prefill-heavy load. */
static void kq_tokens_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const KqTokensArgs *a = (const KqTokensArgs *)arg;
    for (int r = start; r < end; r++) {
        const uint8_t *row = a->w + (size_t)r * a->row_bytes;
        if (a->type == GGUF_TYPE_IQ4_XS) {
            for (int t0 = 0; t0 < a->n_tokens; t0 += IQ4XS_MT) {
                const int nt = a->n_tokens - t0 < IQ4XS_MT ? a->n_tokens - t0 : IQ4XS_MT;
                iq4xs_row_multi(row, a->acts + (size_t)t0 * a->n_blocks, (size_t)a->n_blocks,
                                a->n_blocks, nt, a->out + (size_t)t0 * a->d + r, (size_t)a->d);
            }
            continue;
        }
        for (int t = 0; t < a->n_tokens; t++) {
            const TnQ8KActBlock *at = a->acts + (size_t)t * a->n_blocks;
            float v;
            switch (a->type) {
            case GGUF_TYPE_Q5_K: v = tn_dot_q5k_row_q8k(row, at, a->n_blocks); break;
            case GGUF_TYPE_Q3_K: v = tn_dot_q3k_row_q8k(row, at, a->n_blocks); break;
            case GGUF_TYPE_IQ4_XS: v = tn_dot_iq4xs_row_q8k(row, at, a->n_blocks); break;
            default:             v = tn_dot_q2k_row_q8k(row, at, a->n_blocks); break;
            }
            a->out[(size_t)t * a->d + r] = v;
        }
    }
}

/* The tokens quantized to Q8K, one buffer per dispatching thread. */
static TN_THREAD_LOCAL TnThreadBuf s_kq_acts;

int parallel_matmul_kq_tokens(float *out, const float *x, const uint8_t *w, int gguf_type,
                              int n, int d, int n_tokens, ThreadPool *tp) {
    size_t blk;
    switch (gguf_type) {
    case GGUF_TYPE_Q5_K: blk = TN_Q5K_BYTES; break;
    case GGUF_TYPE_Q3_K: blk = TN_Q3K_BYTES; break;
    case GGUF_TYPE_Q2_K: blk = TN_Q2K_BYTES; break;
    case GGUF_TYPE_IQ4_XS: blk = TN_IQ4XS_BYTES; break;
    default: return -1;
    }
    if (n <= 0 || n % 256 != 0 || d <= 0 || n_tokens <= 0) return -1;
    const int nb = n / 256;
    size_t bytes;
    if (tn_size_mul3((size_t)nb, (size_t)n_tokens, sizeof(TnQ8KActBlock), &bytes)) return -1;
    TnQ8KActBlock *acts = (TnQ8KActBlock *)tn_thread_buf(&s_kq_acts, bytes);
    if (!acts) return -1;
    for (int t = 0; t < n_tokens; t++)
        tn_quantize_q8k(acts + (size_t)t * nb, x + (size_t)t * n, nb);
    KqTokensArgs a = { out, w, acts, (size_t)nb * blk, nb, d, n_tokens, gguf_type };
    if (tp) threadpool_dispatch(tp, kq_tokens_task, &a, d);
    else    kq_tokens_task(&a, 0, 0, d);
    return 0;
}
