#include "math/matmul_q6k.h"
#include "core/platform.h"
#include <stdlib.h>
#include <string.h>
#if TN_HAS_AVX2 || defined(__F16C__)
#include <immintrin.h>
#endif
#include "math/neon_dot.h"
#include "math/cpu_features.h"
#include "math/matmul_rvv.h"
#include "memory/thread_buf.h"
#include "math/q6k_amx.h"
#include "math/q8_0_amx.h"

/* Block layout (ggml block_q6_K): ql[128] low nibbles, qh[64] high 2-bit
 * pairs, scales[16] int8, d fp16. Element e of half h (0..127):
 *   l = e % 32, part = e / 32 (0..3)
 *   low  = part&1 ? ql[64h + l + 32] : ql[64h + l],  shifted >> 4 when part >= 2
 *   high = (qh[32h + l] >> (2*part)) & 3
 *   q = (low | high << 4) - 32,  scale = scales[8h + 2*part + l/16]. */

static inline float fp16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16;
    uint32_t exp = (h >> 10) & 0x1F, mant = h & 0x3FF, bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else {
            exp = 127 - 15 + 1;
            while (!(mant & 0x400)) { mant <<= 1; exp--; }
            mant &= 0x3FF;
            bits = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) bits = sign | 0x7F800000u | (mant << 13);
    else bits = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    float f; memcpy(&f, &bits, 4);
    return f;
}

float tn_dot_q6k_row_q8k_scalar(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks) {
    float dot = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row + (size_t)b * TN_Q6K_BYTES;
        const uint8_t *ql0 = blk, *qh0 = blk + 128;
        const int8_t *sc0 = (const int8_t *)(blk + 192);
        uint16_t dh; memcpy(&dh, blk + 208, 2);
        const int8_t *a = acts[b].qs;
        int32_t isum = 0;
        for (int h = 0; h < 2; h++) {
            const uint8_t *ql = ql0 + 64 * h, *qh = qh0 + 32 * h;
            const int8_t *sc = sc0 + 8 * h;
            const int8_t *ah = a + 128 * h;
            for (int g = 0; g < 8; g++) {          /* 16-element sub-blocks */
                int part = g / 2, base = (g % 2) * 16;
                int32_t s = 0;
                for (int k = 0; k < 16; k++) {
                    int l = base + k;
                    int low = (part & 1) ? ql[l + 32] : ql[l];
                    low = (part >= 2) ? (low >> 4) : (low & 0xF);
                    int hi = (qh[l] >> (2 * part)) & 3;
                    int q = (low | (hi << 4)) - 32;
                    s += q * ah[32 * part + l];
                }
                isum += s * sc[2 * part + (g % 2)];
            }
        }
        dot += fp16_to_f32(dh) * acts[b].d * (float)isum;
    }
    return dot;
}

#if TN_HAS_AVX2
static inline int32_t hsum_i32_8(__m256i v) {
    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(v), _mm256_extracti128_si256(v, 1));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0x4E));
    s = _mm_add_epi32(s, _mm_shuffle_epi32(s, 0xB1));
    return _mm_cvtsi128_si32(s);
}

/* 2026-10-21: per-block scale vectors come from one byte shuffle of the
 * loaded scales (was 8 x _mm256_setr_epi16 of 16 scalars each — the bulk of
 * the kernel's instructions), the -32 bias is one vpmaddwd of scales x
 * bsums (was a 16-iteration scalar loop), and the fp16 scale uses F16C.
 * The integer block sum is unchanged, so the result stays bit-identical to
 * tn_dot_q6k_row_q8k_scalar() (tests/test_q6k_matmul.c). The LM head of
 * DeepSeek-V2-Lite (Q6_K, 172 MB) ran at ~15 GB/s on 4 threads. */
static inline float q6k_fp16(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    return fp16_to_f32(h);
#endif
}

float tn_dot_q6k_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), m3 = _mm256_set1_epi8(0x03);
    /* low 128-bit lane takes int16 scale 2p, high lane scale 2p+1 */
    static const int8_t k_scale_shuf[4][32] = {
        { 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,  2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3 },
        { 4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,  6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7 },
        { 8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9,  10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11 },
        { 12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,  14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15 },
    };
    float dot = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row + (size_t)b * TN_Q6K_BYTES;
        const int8_t *sc = (const int8_t *)(blk + 192);
        uint16_t dh; memcpy(&dh, blk + 208, 2);
        const TnQ8KActBlock *act = &acts[b];
        const __m128i sc8 = _mm_loadu_si128((const __m128i *)sc);
        /* bias term: sum_j sc[j] * bsums[j] (scale index j covers bsums[j]) */
        const __m256i sc16_all = _mm256_cvtepi8_epi16(sc8);
        __m256i acc = _mm256_slli_epi32(
            _mm256_madd_epi16(sc16_all, _mm256_loadu_si256((const __m256i *)act->bsums)), 5);
        acc = _mm256_sub_epi32(_mm256_setzero_si256(), acc);
        for (int h = 0; h < 2; h++) {
            const uint8_t *ql = blk + 64 * h, *qh = blk + 128 + 32 * h;
            const int8_t *a = act->qs + 128 * h;
            const __m128i sh8 = _mm_cvtepi8_epi16(h ? _mm_unpackhi_epi64(sc8, sc8) : sc8);
            const __m256i sh  = _mm256_broadcastsi128_si256(sh8);
            __m256i l0 = _mm256_loadu_si256((const __m256i *)ql);
            __m256i l1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
            __m256i hh = _mm256_loadu_si256((const __m256i *)qh);
            /* unsigned 6-bit codes 0..63 for the four 32-element parts */
            __m256i q[4];
            q[0] = _mm256_or_si256(_mm256_and_si256(l0, m4),
                                   _mm256_slli_epi16(_mm256_and_si256(hh, m3), 4));
            q[1] = _mm256_or_si256(_mm256_and_si256(l1, m4),
                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 2), m3), 4));
            q[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4),
                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 4), m3), 4));
            q[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4),
                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 6), m3), 4));
            for (int p = 0; p < 4; p++) {
                __m256i av  = _mm256_loadu_si256((const __m256i *)(a + 32 * p));
                __m256i p16 = _mm256_maddubs_epi16(q[p], av);   /* <= 2*63*127 */
                __m256i scv = _mm256_shuffle_epi8(sh, _mm256_loadu_si256((const __m256i *)k_scale_shuf[p]));
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, scv));
            }
        }
        int32_t isum = hsum_i32_8(acc);
        dot += q6k_fp16(dh) * act->d * (float)isum;
    }
    return dot;
}

/* Tokens per weight decode in tn_dot_q6k_row_q8k_multi (register budget). */
#define Q6K_MULTI_T 4

/* Inlined at each call with a constant nt (see matmul_q4k.c's twin). */
#if defined(__GNUC__)
#  define Q6K_MULTI_INLINE static inline __attribute__((always_inline))
#else
#  define Q6K_MULTI_INLINE static inline
#endif

/* One Q6_K row against nt <= Q6K_MULTI_T activation vectors: per token the
 * integer block sum of tn_dot_q6k_row_q8k (exact, so its order is free) and
 * the same float update per block. The 6-bit codes and scale vectors are
 * decoded once per block for all the tokens. */
Q6K_MULTI_INLINE void dot_q6k_row_q8k_multi4(const uint8_t *row, const TnQ8KActBlock *const *acts,
                                             const int nt, int n_blocks, float *out) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), m3 = _mm256_set1_epi8(0x03);
    static const int8_t k_scale_shuf[4][32] = {
        { 0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,  2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3 },
        { 4,5,4,5,4,5,4,5,4,5,4,5,4,5,4,5,  6,7,6,7,6,7,6,7,6,7,6,7,6,7,6,7 },
        { 8,9,8,9,8,9,8,9,8,9,8,9,8,9,8,9,  10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11 },
        { 12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,  14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15 },
    };
    float dot[Q6K_MULTI_T];
    for (int t = 0; t < nt; t++) dot[t] = 0.0f;
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row + (size_t)b * TN_Q6K_BYTES;
        const int8_t *sc = (const int8_t *)(blk + 192);
        uint16_t dh; memcpy(&dh, blk + 208, 2);
        const __m128i sc8 = _mm_loadu_si128((const __m128i *)sc);
        const __m256i sc16_all = _mm256_cvtepi8_epi16(sc8);
        __m256i acc[Q6K_MULTI_T];
        for (int t = 0; t < nt; t++) {
            acc[t] = _mm256_slli_epi32(
                _mm256_madd_epi16(sc16_all, _mm256_loadu_si256((const __m256i *)acts[t][b].bsums)), 5);
            acc[t] = _mm256_sub_epi32(_mm256_setzero_si256(), acc[t]);
        }
        for (int h = 0; h < 2; h++) {
            const uint8_t *ql = blk + 64 * h, *qh = blk + 128 + 32 * h;
            const __m128i sh8 = _mm_cvtepi8_epi16(h ? _mm_unpackhi_epi64(sc8, sc8) : sc8);
            const __m256i sh  = _mm256_broadcastsi128_si256(sh8);
            __m256i l0 = _mm256_loadu_si256((const __m256i *)ql);
            __m256i l1 = _mm256_loadu_si256((const __m256i *)(ql + 32));
            __m256i hh = _mm256_loadu_si256((const __m256i *)qh);
            __m256i q[4];
            q[0] = _mm256_or_si256(_mm256_and_si256(l0, m4),
                                   _mm256_slli_epi16(_mm256_and_si256(hh, m3), 4));
            q[1] = _mm256_or_si256(_mm256_and_si256(l1, m4),
                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 2), m3), 4));
            q[2] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l0, 4), m4),
                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 4), m3), 4));
            q[3] = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(l1, 4), m4),
                                   _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 6), m3), 4));
            for (int p = 0; p < 4; p++) {
                __m256i scv = _mm256_shuffle_epi8(sh, _mm256_loadu_si256((const __m256i *)k_scale_shuf[p]));
                for (int t = 0; t < nt; t++) {
                    __m256i av  = _mm256_loadu_si256((const __m256i *)(acts[t][b].qs + 128 * h + 32 * p));
                    acc[t] = _mm256_add_epi32(acc[t], _mm256_madd_epi16(_mm256_maddubs_epi16(q[p], av), scv));
                }
            }
        }
        const float dw = q6k_fp16(dh);
        for (int t = 0; t < nt; t++) dot[t] += dw * acts[t][b].d * (float)hsum_i32_8(acc[t]);
    }
    for (int t = 0; t < nt; t++) out[t] = dot[t];
}

void tn_dot_q6k_row_q8k_multi(const uint8_t *row, const TnQ8KActBlock *const *acts,
                              int n_acts, int n_blocks, float *out) {
    int t = 0;
    for (; t + 4 <= n_acts; t += 4) dot_q6k_row_q8k_multi4(row, acts + t, 4, n_blocks, out + t);
    switch (n_acts - t) {
    case 3: dot_q6k_row_q8k_multi4(row, acts + t, 3, n_blocks, out + t); break;
    case 2: dot_q6k_row_q8k_multi4(row, acts + t, 2, n_blocks, out + t); break;
    case 1: out[t] = tn_dot_q6k_row_q8k(row, acts[t], n_blocks); break;
    default: break;
    }
}
#elif TN_HAS_NEON
/* NEON (2026-11-20): the 6-bit codes (0..63) are signed bytes, so the
 * scalar path's q - 32 becomes the code dot minus 32 * sum(scale * bsum).
 * The block's integer sum is exact either way, and the float update is
 * the scalar path's, so the result equals tn_dot_q6k_row_q8k_scalar's bit
 * for bit (tests/test_q6k_matmul.c).  The row's codes are built once per
 * block and dotted against up to four tokens (the multi form). */
#define Q6K_NEON_MULTI_T 4

static void dot_q6k_row_q8k_multi4(const uint8_t *row, const TnQ8KActBlock *const *acts,
                                   int nt, int n_blocks, float *out) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m3 = vdupq_n_u8(0x03);
    float dot[Q6K_NEON_MULTI_T] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int b = 0; b < n_blocks; b++) {
        const uint8_t *blk = row + (size_t)b * TN_Q6K_BYTES;
        const int8_t *sc = (const int8_t *)(blk + 192);
        uint16_t dh; memcpy(&dh, blk + 208, 2);
        const float dw = tn_neon_f16_to_f32(dh);
        const int8x16_t sc8 = vld1q_s8(sc);
        const int16x8_t sc_lo = vmovl_s8(vget_low_s8(sc8)), sc_hi = vmovl_high_s8(sc8);
        /* q[16 * h + 4 * k + p]: half h, elements l = 16k..16k+15, part p */
        int8x16_t q[16];
        for (int h = 0; h < 2; h++) {
            const uint8_t *ql = blk + 64 * h, *qh = blk + 128 + 32 * h;
            for (int k = 0; k < 2; k++) {
                const uint8x16_t l0 = vld1q_u8(ql + 16 * k), l1 = vld1q_u8(ql + 32 + 16 * k);
                const uint8x16_t hh = vld1q_u8(qh + 16 * k);
                int8x16_t *o = q + 8 * h + 4 * k;
                o[0] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(vandq_u8(hh, m3), 4)));
                o[1] = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(l1, m4),
                                                    vshlq_n_u8(vandq_u8(vshrq_n_u8(hh, 2), m3), 4)));
                o[2] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l0, 4),
                                                    vshlq_n_u8(vandq_u8(vshrq_n_u8(hh, 4), m3), 4)));
                o[3] = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vshrq_n_u8(hh, 6), 4)));
            }
        }
        for (int t = 0; t < nt; t++) {
            const TnQ8KActBlock *act = acts[t] + b;
            int32x4_t bias = vmull_s16(vget_low_s16(sc_lo), vld1_s16(act->bsums));
            bias = vmlal_high_s16(bias, sc_lo, vld1q_s16(act->bsums));
            bias = vmlal_s16(bias, vget_low_s16(sc_hi), vld1_s16(act->bsums + 8));
            bias = vmlal_high_s16(bias, sc_hi, vld1q_s16(act->bsums + 8));
            int32x4_t acc = vnegq_s32(vshlq_n_s32(bias, 5));
            for (int h = 0; h < 2; h++) {
                const int8_t *a = act->qs + 128 * h;
                const int8_t *s = sc + 8 * h;
                for (int k = 0; k < 2; k++)
                    for (int p = 0; p < 4; p++) {
                        const int32x4_t d = tn_neon_dot_s8(vdupq_n_s32(0), q[8 * h + 4 * k + p],
                                                           vld1q_s8(a + 32 * p + 16 * k));
                        acc = vmlaq_n_s32(acc, d, s[2 * p + k]);
                    }
            }
            dot[t] += dw * act->d * (float)vaddvq_s32(acc);
        }
    }
    for (int t = 0; t < nt; t++) out[t] = dot[t];
}

float tn_dot_q6k_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks) {
    float out;
    dot_q6k_row_q8k_multi4(row, &acts, 1, n_blocks, &out);
    return out;
}

void tn_dot_q6k_row_q8k_multi(const uint8_t *row, const TnQ8KActBlock *const *acts,
                              int n_acts, int n_blocks, float *out) {
    for (int t = 0; t < n_acts; t += Q6K_NEON_MULTI_T) {
        const int nt = n_acts - t < Q6K_NEON_MULTI_T ? n_acts - t : Q6K_NEON_MULTI_T;
        dot_q6k_row_q8k_multi4(row, acts + t, nt, n_blocks, out + t);
    }
}

#if TN_HAS_ARM_DOTPROD
#define Q6K_LANE 1
/* Four tokens' Q8K block, interleaved for the lane tile below: q[i] holds
 * bytes 4i..4i+3 of tokens 0..3 in turn; bs[j] the four tokens' bsums[j]. */
typedef struct {
    int8_t  q[64][16];
    float   d[4];
    int16_t bs[16][4];
} Q6kLanePack;

static void q6k_lane_pack(Q6kLanePack *p, const TnQ8KActBlock *act0, int nb) {
    for (int b = 0; b < nb; b++)
        for (int t = 0; t < 4; t++) {
            const TnQ8KActBlock *a = act0 + (size_t)t * (size_t)nb + b;
            for (int i = 0; i < 64; i++) memcpy(p[b].q[i] + 4 * t, a->qs + 4 * i, 4);
            p[b].d[t] = a->d;
            for (int j = 0; j < 16; j++) p[b].bs[j][t] = a->bsums[j];
        }
}

/* Rows and blocks per lane tile (rows as the Q4_K tile, matmul_q4k.c); the
 * blocks bound the stack the deferred sums take. */
#define Q6KL_R 4
#define Q6KL_B 16

/* Q6KL_R Q6_K rows x 4 tokens of tn_dot_q6k_row_q8k (2026-11-29). The
 * 6-bit codes of a 16-element group are built once per row and block, and
 * one sdot by lane multiplies 4 of them with the same 4 positions of the
 * four interleaved tokens, so each int32 lane is one token's exact group
 * sum; the -32 bias is 32 * sum(scale * bsum) per token, as in the row dot.
 * The float step is the row dot's C expression dw * d_a * (float)isum, per
 * token in block order, run per Q6KL_B blocks after their integer sums, so
 * every result keeps the row dot's bits.
 * NB: under FMA contraction (clang by default, gcc under gnu99) the bits
 * match only because the reference (dot_q6k_row_q8k_multi4 above) is the
 * same C expression in this file, which the compiler contracts alike. */
static void q6k_lane_tile(const uint8_t *row0, size_t row_bytes, const Q6kLanePack *pk,
                          int nb, float *out, size_t out_stride) {
    const uint8x16_t m4 = vdupq_n_u8(0x0F), m3 = vdupq_n_u8(0x03);
    float dot[Q6KL_R][4];
    int32_t isum[Q6KL_B][Q6KL_R][4];
    float dw[Q6KL_B][Q6KL_R];
    for (int r = 0; r < Q6KL_R; r++)
        for (int t = 0; t < 4; t++) dot[r][t] = 0.0f;
    for (int b0 = 0; b0 < nb; b0 += Q6KL_B) {
        const int nbc = nb - b0 < Q6KL_B ? nb - b0 : Q6KL_B;
        for (int bb = 0; bb < nbc; bb++) {
            const int b = b0 + bb;
            const Q6kLanePack *p = pk + b;
            int32x4_t acc[Q6KL_R];
            for (int r = 0; r < Q6KL_R; r++) {
                const uint8_t *blk = row0 + (size_t)r * row_bytes + (size_t)b * TN_Q6K_BYTES;
                const int8_t *sc = (const int8_t *)(blk + 192);
                uint16_t dh; memcpy(&dh, blk + 208, 2);
                dw[bb][r] = tn_neon_f16_to_f32(dh);
                int32x4_t bias = vdupq_n_s32(0);
                for (int j = 0; j < 16; j++) bias = vmlal_n_s16(bias, vld1_s16(p->bs[j]), sc[j]);
                acc[r] = vnegq_s32(vshlq_n_s32(bias, 5));
            }
            /* Group (h, k, part): elements 128h + 32part + 16k .. + 15. */
            for (int h = 0; h < 2; h++)
                for (int k = 0; k < 2; k++) {
                    int8x16_t a[16];   /* [part][4]: the four tokens' bytes of the group */
                    for (int part = 0; part < 4; part++)
                        for (int i = 0; i < 4; i++)
                            a[4 * part + i] = vld1q_s8(p->q[32 * h + 8 * part + 4 * k + i]);
                    for (int r = 0; r < Q6KL_R; r++) {
                        const uint8_t *blk = row0 + (size_t)r * row_bytes +
                                             (size_t)b * TN_Q6K_BYTES;
                        const int8_t *sc = (const int8_t *)(blk + 192) + 8 * h;
                        const uint8_t *ql = blk + 64 * h, *qh = blk + 128 + 32 * h;
                        const uint8x16_t l0 = vld1q_u8(ql + 16 * k);
                        const uint8x16_t l1 = vld1q_u8(ql + 32 + 16 * k);
                        const uint8x16_t hh = vld1q_u8(qh + 16 * k);
                        int8x16_t q[4];
                        q[0] = vreinterpretq_s8_u8(
                            vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(vandq_u8(hh, m3), 4)));
                        q[1] = vreinterpretq_s8_u8(
                            vorrq_u8(vandq_u8(l1, m4),
                                     vshlq_n_u8(vandq_u8(vshrq_n_u8(hh, 2), m3), 4)));
                        q[2] = vreinterpretq_s8_u8(
                            vorrq_u8(vshrq_n_u8(l0, 4),
                                     vshlq_n_u8(vandq_u8(vshrq_n_u8(hh, 4), m3), 4)));
                        q[3] = vreinterpretq_s8_u8(
                            vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vshrq_n_u8(hh, 6), 4)));
                        for (int part = 0; part < 4; part++) {
                            int32x4_t s = vdupq_n_s32(0);
                            s = vdotq_laneq_s32(s, a[4 * part + 0], q[part], 0);
                            s = vdotq_laneq_s32(s, a[4 * part + 1], q[part], 1);
                            s = vdotq_laneq_s32(s, a[4 * part + 2], q[part], 2);
                            s = vdotq_laneq_s32(s, a[4 * part + 3], q[part], 3);
                            acc[r] = vmlaq_n_s32(acc[r], s, sc[2 * part + k]);
                        }
                    }
                }
            for (int r = 0; r < Q6KL_R; r++) vst1q_s32(isum[bb][r], acc[r]);
        }
        for (int r = 0; r < Q6KL_R; r++)
            for (int t = 0; t < 4; t++) {
                float v = dot[r][t];
                for (int bb = 0; bb < nbc; bb++)
                    v += dw[bb][r] * pk[b0 + bb].d[t] * (float)isum[bb][r][t];
                dot[r][t] = v;
            }
    }
    for (int r = 0; r < Q6KL_R; r++)
        for (int t = 0; t < 4; t++) out[(size_t)t * out_stride + r] = dot[r][t];
}
#endif /* TN_HAS_ARM_DOTPROD */
#else
float tn_dot_q6k_row_q8k(const uint8_t *row, const TnQ8KActBlock *acts, int n_blocks) {
#if TN_ARCH_RISCV
    if (tn_cpu_use_rvv()) return tn_rvv_dot_q6k_q8k(row, acts, n_blocks);
#endif
    return tn_dot_q6k_row_q8k_scalar(row, acts, n_blocks);
}

void tn_dot_q6k_row_q8k_multi(const uint8_t *row, const TnQ8KActBlock *const *acts,
                              int n_acts, int n_blocks, float *out) {
#if TN_ARCH_RISCV
    /* shortcut: at most 4 tokens, as matmul_q4k.c's twin (1.47-1.81x on the
     * Ky X1 there; 0.72x for 64-token prompts of 2048-wide rows). */
    if (n_acts <= 4 && tn_cpu_use_rvv()) {
        tn_rvv_dot_q6k_q8k_multi4(row, acts, n_acts, n_blocks, out);
        return;
    }
#endif
    for (int t = 0; t < n_acts; t++) out[t] = tn_dot_q6k_row_q8k(row, acts[t], n_blocks);
}
#endif

typedef struct {
    float *out;
    const uint8_t *w;
    const TnQ8KActBlock *acts;   /* [n_tokens][n_blocks] */
    int n_blocks, d, n_tokens;
    const void *lane;            /* Q6kLanePack groups of 4 tokens (NEON dotprod), or NULL */
} MatmulQ6KArgs;

static void matmul_q6k_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MatmulQ6KArgs *a = (const MatmulQ6KArgs *)arg;
    size_t row_bytes = (size_t)a->n_blocks * TN_Q6K_BYTES;
    /* Groups of tokens per row through the shared-decode multi dot (each
     * result equals tn_dot_q6k_row_q8k's). */
    enum { GROUP = 16 };
    const TnQ8KActBlock *ap[GROUP];
    float o[GROUP];
    for (int i = start; i < end; i++) {
        const uint8_t *row = a->w + (size_t)i * row_bytes;
        for (int t0 = 0; t0 < a->n_tokens; t0 += GROUP) {
            const int nt = a->n_tokens - t0 < GROUP ? a->n_tokens - t0 : GROUP;
            for (int t = 0; t < nt; t++) ap[t] = a->acts + (size_t)(t0 + t) * a->n_blocks;
            tn_dot_q6k_row_q8k_multi(row, ap, nt, a->n_blocks, o);
            for (int t = 0; t < nt; t++) a->out[(size_t)(t0 + t) * a->d + i] = o[t];
        }
    }
}

#ifndef Q6K_LANE
#define Q6K_LANE 0
#endif
#if Q6K_LANE
/* Units of Q6KL_R rows x every token: whole groups of 4 tokens on the lane
 * tile; the tokens past the last group, and a last unit of fewer rows, on
 * the multi dot (the same bits). */
static void matmul_q6k_lane_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MatmulQ6KArgs *a = (const MatmulQ6KArgs *)arg;
    const Q6kLanePack *pk = (const Q6kLanePack *)a->lane;
    const size_t row_bytes = (size_t)a->n_blocks * TN_Q6K_BYTES;
    const int groups = a->n_tokens / 4;
    const TnQ8KActBlock *ap[4];
    float o[4];
    for (int u = start; u < end; u++) {
        const int r0 = u * Q6KL_R, r1 = r0 + Q6KL_R < a->d ? r0 + Q6KL_R : a->d;
        int k0 = 0;
        if (r1 - r0 == Q6KL_R)
            for (; k0 < 4 * groups; k0 += 4)
                q6k_lane_tile(a->w + (size_t)r0 * row_bytes, row_bytes,
                              pk + (size_t)(k0 / 4) * a->n_blocks, a->n_blocks,
                              a->out + (size_t)k0 * a->d + r0, (size_t)a->d);
        for (int r = r0; r < r1; r++)
            for (int t0 = k0; t0 < a->n_tokens; t0 += 4) {
                const int nt = a->n_tokens - t0 < 4 ? a->n_tokens - t0 : 4;
                for (int t = 0; t < nt; t++) ap[t] = a->acts + (size_t)(t0 + t) * a->n_blocks;
                tn_dot_q6k_row_q8k_multi(a->w + (size_t)r * row_bytes, ap, nt, a->n_blocks, o);
                for (int t = 0; t < nt; t++) a->out[(size_t)(t0 + t) * a->d + r] = o[t];
            }
    }
}

/* The whole groups of 4 tokens in lane form, or NULL (fewer than 4 tokens,
 * OOM: the multi dot runs). */
static TN_THREAD_LOCAL TnThreadBuf s_q6k_lane;
static const void *q6k_lane_pack_tokens(const TnQ8KActBlock *acts, int nb, int n_tokens) {
    const int groups = n_tokens / 4;
    if (groups == 0) return NULL;
    Q6kLanePack *pk = (Q6kLanePack *)tn_thread_buf(
        &s_q6k_lane, (size_t)groups * (size_t)nb * sizeof(Q6kLanePack));
    if (!pk) return NULL;
    for (int g = 0; g < groups; g++)
        q6k_lane_pack(pk + (size_t)g * nb, acts + (size_t)g * 4 * nb, nb);
    return pk;
}
#endif

#if TN_HAS_AVX2
/* Tokens from which the multi-token GEMM runs on AMX (q6k_amx.h): one tile
 * group is 16 tokens. */
#define Q6K_AMX_MIN_TOKENS 16

typedef struct {
    MatmulQ6KArgs m;
    uint8_t *scratch;        /* one tn_q6k_amx_scratch_bytes slice per participant */
    size_t   scratch_bytes;
} Q6kAmxArgs;

/* Units of 16 rows x every token: whole groups of 16 tokens on the tile
 * unit; the tokens past them and a last unit of fewer rows on the multi
 * dot (the same bits, q6k_amx.h). */
static void matmul_q6k_amx_task(void *arg, int thread_id, int start, int end) {
    const Q6kAmxArgs *a = (const Q6kAmxArgs *)arg;
    const MatmulQ6KArgs *m = &a->m;
    const size_t row_bytes = (size_t)m->n_blocks * TN_Q6K_BYTES;
    const int tg = m->n_tokens / 16;
    void *scratch = a->scratch + (size_t)thread_id * a->scratch_bytes;
    const TnQ8KActBlock *ap[16];
    float o[16];
    tn_q6k_amx_begin();
    for (int u = start; u < end; u++) {
        const int r0 = 16 * u, r1 = r0 + 16 < m->d ? r0 + 16 : m->d;
        int k0 = 0;
        if (r1 - r0 == 16) {
            tn_q6k_amx_unit(m->w + (size_t)r0 * row_bytes, row_bytes, m->n_blocks, m->acts, tg,
                            m->out + r0, (size_t)m->d, scratch);
            k0 = 16 * tg;
        }
        for (int r = r0; r < r1; r++)
            for (int t0 = k0; t0 < m->n_tokens; t0 += 16) {
                const int nt = m->n_tokens - t0 < 16 ? m->n_tokens - t0 : 16;
                for (int t = 0; t < nt; t++) ap[t] = m->acts + (size_t)(t0 + t) * m->n_blocks;
                tn_dot_q6k_row_q8k_multi(m->w + (size_t)r * row_bytes, ap, nt, m->n_blocks, o);
                for (int t = 0; t < nt; t++) m->out[(size_t)(t0 + t) * m->d + r] = o[t];
            }
    }
    tn_q6k_amx_end();
}

/* The AMX run of a multi-token GEMM, or 0 when it does not apply (no AMX,
 * fewer than Q6K_AMX_MIN_TOKENS tokens, no scratch). */
static int q6k_amx_run(const MatmulQ6KArgs *m, ThreadPool *tp) {
    static TN_THREAD_LOCAL TnThreadBuf s_scratch;
    if (m->n_tokens < Q6K_AMX_MIN_TOKENS || !tn_q8_0_amx_ok()) return 0;
    const int threads = tp && tp->num_threads > 1 ? tp->num_threads : 1;
    const size_t per = (tn_q6k_amx_scratch_bytes(m->n_blocks) + 63) / 64 * 64;
    uint8_t *scratch = (uint8_t *)tn_thread_buf(&s_scratch, per * (size_t)threads);
    if (!scratch) return 0;
    Q6kAmxArgs a = { *m, scratch, per };
    const int units = (m->d + 15) / 16;
    if (!tp) matmul_q6k_amx_task(&a, 0, 0, units);
    else threadpool_dispatch_chunked(tp, matmul_q6k_amx_task, &a, units, 1);
    return 1;
}
#endif

void parallel_matmul_q6k_tokens(float *out, const float *x, const uint8_t *w_q6k,
                                int n, int d, int n_tokens, ThreadPool *tp) {
    int n_blocks = n / 256;
    if (n_blocks <= 0 || n_tokens <= 0) return;
    TnQ8KActBlock stack_acts[16];
    size_t need = (size_t)n_tokens * n_blocks;
    TnQ8KActBlock *acts = need <= 16 ? stack_acts
                        : (TnQ8KActBlock *)malloc(need * sizeof(TnQ8KActBlock));
    if (!acts) return;   /* OOM: leave out untouched (caller-visible zeros/garbage) */
    for (int t = 0; t < n_tokens; t++)
        tn_quantize_q8k(acts + (size_t)t * n_blocks, x + (size_t)t * n, n_blocks);
    MatmulQ6KArgs args = { out, w_q6k, acts, n_blocks, d, n_tokens, NULL };
#if TN_HAS_AVX2
    if (q6k_amx_run(&args, tp)) {
        if (acts != stack_acts) free(acts);
        return;
    }
#endif
#if Q6K_LANE
    if ((args.lane = q6k_lane_pack_tokens(acts, n_blocks, n_tokens)) != NULL) {
        const int units = (d + Q6KL_R - 1) / Q6KL_R;
        if (!tp) matmul_q6k_lane_task(&args, 0, 0, units);
        else threadpool_dispatch_chunked(tp, matmul_q6k_lane_task, &args, units, 0);
        if (acts != stack_acts) free(acts);
        return;
    }
#endif
    if (!tp) matmul_q6k_task(&args, 0, 0, d);
    else threadpool_dispatch(tp, matmul_q6k_task, &args, d);
    if (acts != stack_acts) free(acts);
}

void parallel_matmul_q6k(float *out, const float *x, const uint8_t *w_q6k,
                         int n, int d, ThreadPool *tp) {
    parallel_matmul_q6k_tokens(out, x, w_q6k, n, d, 1, tp);
}
