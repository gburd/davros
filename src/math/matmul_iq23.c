/*
 * matmul_iq23.c: IQ2_XS, IQ2_S, IQ3_XXS, IQ3_S and IQ1_M row dots on Q8K activations
 * (row 5-95, part 2). Layouts and numerics: include/math/matmul_iq23.h.
 *
 * Every type here takes the same shape: per group of 8 weights a grid entry (unsigned
 * magnitudes for IQ2/IQ3, -1/0/1 for IQ1_M) and 8 sign bits; per 32-weight sub-block an odd
 * scale. sub8() turns one group into 8 signed bytes; the group sums are exact int32, so the
 * SIMD forms of dot32 (AVX2, NEON), which sum 32 such bytes against 32 activations at once,
 * give the plain C path's integers and the same float result.
 *
 * shortcut: the groups are decoded to bytes in C, then summed with SIMD; llama.cpp's AVX2
 * forms gather grid entries and signs straight into registers. Upgrade when one of these
 * types carries load that matters.
 */

#include "math/matmul_iq23.h"
#include "math/matmul_kq.h"
#include "math/matmul_iq2xxs.h"
#include "core/f16.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "core/platform.h"
#include "core/isa_check.h"
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#if TN_HAS_AVX2
#  include <immintrin.h>
#elif TN_HAS_NEON
#  include <arm_neon.h>
#  include "math/neon_dot.h"
#endif

static inline float iq_f16(const uint8_t *p) {
    uint16_t h;
    memcpy(&h, p, 2);
    return tn_f16_to_f32(h);
}

/* The 7-bit sign index of IQ2_XS and IQ3_XXS as an 8-bit mask: the eighth sign is the
 * parity of the other seven (llama.cpp's ksigns_iq2xs). */
static inline uint32_t iq_signs7(uint32_t si) {
    uint32_t par = si ^ (si >> 4);
    par ^= par >> 2;
    par ^= par >> 1;
    return si | ((par & 1u) << 7);
}

/* One group: 8 grid bytes g (unsigned, at most 62), 8 sign bits, written to v as signed
 * bytes, branch-free. AVX2: the sign bits spread to one bit per byte (bit j of byte j),
 * compared against that bit to make 0xFF or 0x00, ORed with 1 to make -1 or +1, and
 * applied with psignb. Otherwise byte j is (g ^ m) - m with m = 0 or -1. */
static inline void sub8(int8_t *v, const uint8_t *g, uint32_t signs) {
#if TN_HAS_AVX2
    const __m128i bit = _mm_set_epi8(0, 0, 0, 0, 0, 0, 0, 0, -128, 64, 32, 16, 8, 4, 2, 1);
    const __m128i sb = _mm_and_si128(_mm_set1_epi8((char)signs), bit);
    const __m128i pm = _mm_or_si128(_mm_cmpeq_epi8(sb, bit), _mm_set1_epi8(1));
    const __m128i gv = _mm_loadl_epi64((const __m128i *)(const void *)g);
    _mm_storel_epi64((__m128i *)(void *)v, _mm_sign_epi8(gv, pm));
#elif TN_HAS_NEON
    /* The same spread: byte j's bit j selects -g (vtst) or g. */
    static const uint8_t bit[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };
    const uint8x8_t neg = vtst_u8(vdup_n_u8((uint8_t)signs), vld1_u8(bit));
    const int8x8_t gv = vreinterpret_s8_u8(vld1_u8(g));
    vst1_s8(v, vbsl_s8(neg, vneg_s8(gv), gv));
#else
    for (int j = 0; j < 8; j++) {
        const int m = -(int)((signs >> j) & 1u);
        v[j] = (int8_t)(((int)g[j] ^ m) - m);
    }
#endif
}

/* sum over 32 of v[i] * q[i]: the exact int32 the dots add per sub-block. */
static inline int32_t dot32(const int8_t *v, const int8_t *q) {
#if TN_HAS_AVX2
    /* |v| <= 62 (the largest grid magnitude) and |q| <= 127 (Q8K's clamp), so maddubs on
     * |v| and sign(q, v) neither saturates its int16 pairs nor meets -128. */
    const __m256i a = _mm256_loadu_si256((const __m256i *)v);
    const __m256i b = _mm256_loadu_si256((const __m256i *)q);
    const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(a, a), _mm256_sign_epi8(b, a));
    const __m256i p32 = _mm256_madd_epi16(p16, _mm256_set1_epi16(1));
    __m128i r = _mm_add_epi32(_mm256_castsi256_si128(p32), _mm256_extracti128_si256(p32, 1));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4E));
    r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xB1));
    return _mm_cvtsi128_si32(r);
#elif TN_HAS_NEON
    int32x4_t d = tn_neon_dot_s8(vdupq_n_s32(0), vld1q_s8(v), vld1q_s8(q));
    d = tn_neon_dot_s8(d, vld1q_s8(v + 16), vld1q_s8(q + 16));
    return vaddvq_s32(d);
#else
    int32_t s = 0;
    for (int i = 0; i < 32; i++) s += (int32_t)v[i] * q[i];
    return s;
#endif
}

static inline int32_t dot32_scalar(const int8_t *v, const int8_t *q) {
    int32_t s = 0;
    for (int i = 0; i < 32; i++) s += (int32_t)v[i] * q[i];
    return s;
}

typedef int32_t (*dot32_fn)(const int8_t *v, const int8_t *q);

/* ── One super-block decoded ─────────────────────────────────────────────── */
/* A super-block's 256 weights as signed bytes (grid times sign) in v, and per 16-weight
 * half sub-block j its scale ls[j] (2 l + 1; IQ4_XS's l - 32). IQ1_M's weights carry their
 * delta: 8 g + s for grid value g (-1, 0, 1) and the group's delta sign s, so the block sum
 * is 8 times llama.cpp's sumi1 + IQ1M_DELTA * sumi2, and the row constant takes the 1/8.
 * Decoding once serves every token a GEMM dots it against. */
typedef struct {
    int8_t v[256];
    int16_t ls[16];
    float d;
} IqBlock;

static void dec_iq2xs(IqBlock *o, const uint8_t *blk) {
    const uint8_t *qs = blk + 2, *sc = blk + 66;
    o->d = iq_f16(blk);
    for (int ib = 0; ib < 8; ib++) {
        for (int l = 0; l < 4; l++) {
            uint16_t w;
            memcpy(&w, qs + 2 * (4 * ib + l), 2);
            sub8(o->v + 32 * ib + 8 * l, (const uint8_t *)(tn_iq2xs_grid + (w & 511)),
                 iq_signs7(w >> 9));
        }
        /* Groups 0-1 take the low nibble's scale, 2-3 the high one's. */
        o->ls[2 * ib] = (int16_t)(2 * (sc[ib] & 0xF) + 1);
        o->ls[2 * ib + 1] = (int16_t)(2 * (sc[ib] >> 4) + 1);
    }
}

static void dec_iq2s(IqBlock *o, const uint8_t *blk) {
    const uint8_t *qs = blk + 2, *signs = blk + 34, *qh = blk + 66, *sc = blk + 74;
    o->d = iq_f16(blk);
    for (int ib = 0; ib < 8; ib++) {
        for (int l = 0; l < 4; l++) {
            const unsigned idx = qs[4 * ib + l] | (((unsigned)qh[ib] << (8 - 2 * l)) & 0x300u);
            sub8(o->v + 32 * ib + 8 * l, (const uint8_t *)(tn_iq2s_grid + idx),
                 signs[4 * ib + l]);
        }
        o->ls[2 * ib] = (int16_t)(2 * (sc[ib] & 0xF) + 1);
        o->ls[2 * ib + 1] = (int16_t)(2 * (sc[ib] >> 4) + 1);
    }
}

/* IQ3 groups: two 4-byte grid entries make the 8 magnitudes. */
static inline void grid3(uint8_t *g, const uint32_t *grid, unsigned i1, unsigned i2) {
    memcpy(g, grid + i1, 4);
    memcpy(g + 4, grid + i2, 4);
}

static void dec_iq3xxs(IqBlock *o, const uint8_t *blk) {
    const uint8_t *qs = blk + 2, *gas = blk + 66;
    o->d = iq_f16(blk);
    for (int ib = 0; ib < 8; ib++) {
        uint32_t aux;
        memcpy(&aux, gas + 4 * ib, 4);
        for (int l = 0; l < 4; l++) {
            uint8_t g[8];
            grid3(g, tn_iq3xxs_grid, qs[8 * ib + 2 * l], qs[8 * ib + 2 * l + 1]);
            sub8(o->v + 32 * ib + 8 * l, g, iq_signs7((aux >> (7 * l)) & 127u));
        }
        o->ls[2 * ib] = o->ls[2 * ib + 1] = (int16_t)(2 * (aux >> 28) + 1);
    }
}

static void dec_iq3s(IqBlock *o, const uint8_t *blk) {
    const uint8_t *qs = blk + 2, *qh = blk + 66, *signs = blk + 74, *sc = blk + 106;
    o->d = iq_f16(blk);
    for (int ib = 0; ib < 8; ib++) {
        for (int l = 0; l < 4; l++) {
            const unsigned i1 = qs[8 * ib + 2 * l] | (((unsigned)qh[ib] << (8 - 2 * l)) & 256u);
            const unsigned i2 = qs[8 * ib + 2 * l + 1] |
                                (((unsigned)qh[ib] << (7 - 2 * l)) & 256u);
            uint8_t g[8];
            grid3(g, tn_iq3s_grid, i1, i2);
            sub8(o->v + 32 * ib + 8 * l, g, signs[4 * ib + l]);
        }
        const int ls = ib % 2 ? sc[ib / 2] >> 4 : sc[ib / 2] & 0xF;
        o->ls[2 * ib] = o->ls[2 * ib + 1] = (int16_t)(2 * ls + 1);
    }
}

static void dec_iq1m(IqBlock *o, const uint8_t *blk) {
    const uint8_t *qs = blk, *qh = blk + 32;
    uint16_t sc[4];
    memcpy(sc, blk + 48, 8);
    const uint16_t h = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00F0u) |
                                  ((sc[2] >> 4) & 0x0F00u) | (sc[3] & 0xF000u));
    o->d = tn_f16_to_f32(h);
    for (int ib = 0; ib < 8; ib++) {
        for (int l = 0; l < 4; l++) {
            const unsigned idx = qs[4 * ib + l] |
                                 ((((unsigned)qh[2 * ib + l / 2]) << (8 - 4 * (l % 2))) & 0x700u);
            const int s = ((qh[2 * ib + l / 2] >> (l % 2 ? 7 : 3)) & 1) ? -1 : 1;
            int8_t *v = o->v + 32 * ib + 8 * l;
#if TN_HAS_AVX2
            const __m128i g = _mm_loadl_epi64((const __m128i *)(const void *)(tn_iq1s_grid + idx));
            /* 8 g by bytewise doubling: a 16-bit shift would carry between bytes. */
            const __m128i g2 = _mm_add_epi8(g, g), g4 = _mm_add_epi8(g2, g2);
            _mm_storel_epi64((__m128i *)(void *)v,
                             _mm_add_epi8(_mm_add_epi8(g4, g4), _mm_set1_epi8((char)s)));
#elif TN_HAS_NEON
            const int8x8_t g = vld1_s8((const int8_t *)(tn_iq1s_grid + idx));
            vst1_s8(v, vadd_s8(vshl_n_s8(g, 3), vdup_n_s8((int8_t)s)));
#else
            int8_t g[8];
            memcpy(g, tn_iq1s_grid + idx, 8);
            for (int j = 0; j < 8; j++) v[j] = (int8_t)(8 * g[j] + s);
#endif
        }
        o->ls[2 * ib] = (int16_t)(2 * ((sc[ib / 2] >> (6 * (ib % 2))) & 7) + 1);
        o->ls[2 * ib + 1] = (int16_t)(2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 7) + 1);
    }
}

/* IQ2_XXS: IQ2_XS without the scales bytes. Per 32-weight sub-block 8 bytes: 4 indices
 * into tn_iq2xxs_grid, then a u32 of four 7-bit sign indices and a 4-bit scale on top, one
 * scale for the whole sub-block. The row constant is IQ2_XS's 1/8. */
static void dec_iq2xxs(IqBlock *o, const uint8_t *blk) {
    const uint8_t *qs = blk + 2;
    o->d = iq_f16(blk);
    for (int ib = 0; ib < 8; ib++) {
        const uint8_t *grp = qs + 8 * ib;
        uint32_t sg;
        memcpy(&sg, grp + 4, 4);
        for (int l = 0; l < 4; l++)
            sub8(o->v + 32 * ib + 8 * l, (const uint8_t *)(tn_iq2xxs_grid + grp[l]),
                 iq_signs7((sg >> (7 * l)) & 127u));
        o->ls[2 * ib] = o->ls[2 * ib + 1] = (int16_t)(2 * (sg >> 28) + 1);
    }
}

/* IQ1_S: IQ1_M's grid with one scale and one delta sign a 32-weight sub-block (qh: bits
 * 3l..3l+2 the high index bits of group l, 12-14 the scale, 15 the delta's sign) and a
 * plain fp16 d. The weights carry the delta as IQ1_M's do (8 g + s, the row constant 1/8),
 * which is tn_dot_iq1s_q8k's d (isum + qsum / 8) exactly: 8 isum + qsum stays below 2^24. */
static void dec_iq1s(IqBlock *o, const uint8_t *blk) {
    const uint8_t *qs = blk + 2;
    o->d = iq_f16(blk);
    for (int ib = 0; ib < 8; ib++) {
        uint16_t qh;
        memcpy(&qh, blk + 34 + 2 * ib, 2);
        const int s = qh & 0x8000 ? -1 : 1;
        for (int l = 0; l < 4; l++) {
            const unsigned idx = qs[4 * ib + l] | ((((unsigned)qh >> (3 * l)) & 7u) << 8);
            int8_t g[8], *v = o->v + 32 * ib + 8 * l;
            memcpy(g, tn_iq1s_grid + idx, 8);
            for (int j = 0; j < 8; j++) v[j] = (int8_t)(8 * g[j] + s);
        }
        o->ls[2 * ib] = o->ls[2 * ib + 1] = (int16_t)(2 * ((qh >> 12) & 7) + 1);
    }
}

/* IQ4_XS: 16 bytes of 4-bit indices into kvalues_iq4nl a 32-weight sub-block (element j
 * the low nibble of byte j, j + 16 the high one) and a 6-bit scale minus 32. */
static void dec_iq4xs(IqBlock *o, const uint8_t *blk) {
    static const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                                   1,    13,   25,  38,  53,  69,  89,  113 };
    uint16_t h;
    memcpy(&h, blk + 2, 2);
    o->d = iq_f16(blk);
    for (int ib = 0; ib < 8; ib++) {
        const uint8_t *qs = blk + 8 + 16 * ib;
        int8_t *v = o->v + 32 * ib;
#if TN_HAS_AVX2
        const __m128i tab = _mm_loadu_si128((const __m128i *)kv), m4 = _mm_set1_epi8(0x0F);
        const __m128i q = _mm_loadu_si128((const __m128i *)qs);
        _mm_storeu_si128((__m128i *)v, _mm_shuffle_epi8(tab, _mm_and_si128(q, m4)));
        _mm_storeu_si128((__m128i *)(v + 16),
                         _mm_shuffle_epi8(tab, _mm_and_si128(_mm_srli_epi16(q, 4), m4)));
#elif TN_HAS_NEON
        const int8x16_t tab = vld1q_s8(kv);
        const uint8x16_t q = vld1q_u8(qs);
        vst1q_s8(v, vqtbl1q_s8(tab, vandq_u8(q, vdupq_n_u8(0x0F))));
        vst1q_s8(v + 16, vqtbl1q_s8(tab, vshrq_n_u8(q, 4)));
#else
        for (int j = 0; j < 16; j++) {
            v[j] = kv[qs[j] & 0x0F];
            v[16 + j] = kv[qs[j] >> 4];
        }
#endif
        const int ls = ((blk[4 + ib / 2] >> (4 * (ib % 2))) & 0x0F) |
                       (((h >> (2 * ib)) & 3) << 4);
        o->ls[2 * ib] = o->ls[2 * ib + 1] = (int16_t)(ls - 32);
    }
}

static void decode(int type, IqBlock *o, const uint8_t *blk) {
    switch (type) {
    case GGUF_TYPE_IQ4_XS:  dec_iq4xs(o, blk); break;
    case GGUF_TYPE_IQ2_XS:  dec_iq2xs(o, blk); break;
    case GGUF_TYPE_IQ2_S:   dec_iq2s(o, blk); break;
    case GGUF_TYPE_IQ3_XXS: dec_iq3xxs(o, blk); break;
    case GGUF_TYPE_IQ3_S:   dec_iq3s(o, blk); break;
    case GGUF_TYPE_IQ2_XXS: dec_iq2xxs(o, blk); break;
    case GGUF_TYPE_IQ1_S:   dec_iq1s(o, blk); break;
    default:                dec_iq1m(o, blk); break;
    }
}

static size_t block_bytes(int type) {
    switch (type) {
    case GGUF_TYPE_IQ4_XS:  return TN_IQ4XS_BYTES;
    case GGUF_TYPE_IQ2_XS:  return TN_IQ2XS_BYTES;
    case GGUF_TYPE_IQ2_S:   return TN_IQ2S_BYTES;
    case GGUF_TYPE_IQ3_XXS: return TN_IQ3XXS_BYTES;
    case GGUF_TYPE_IQ3_S:   return TN_IQ3S_BYTES;
    case GGUF_TYPE_IQ2_XXS: return TN_IQ2XXS_BYTES;
    case GGUF_TYPE_IQ1_S:   return TN_IQ1S_BYTES;
    default:                return TN_IQ1M_BYTES;
    }
}

/* The decoded block against one token's activations: the exact int32 sum over the 16 half
 * sub-blocks j of ls[j] times the dot of v and the activations over half j. The plain C
 * form dots a half as the 32-byte sub-block with the other half zeroed, so the types with
 * two scales a sub-block need no 16-byte form. */
static int32_t block_dot(const IqBlock *o, const TnQ8KActBlock *a, dot32_fn dot) {
#if TN_HAS_AVX2
    /* Per sub-block maddubs gives 16 int16 pair sums and madd against the scales (the first
     * half's in the low 128 bits, the second's in the high) 8 int32 lanes already scaled;
     * the lanes are summed once per super-block. |v| <= 127 and |q| <= 127 (Q8K's clamp), so
     * a pair sum is at most 32258 and maddubs does not saturate. */
    if (dot == dot32) {
        __m256i acc = _mm256_setzero_si256();
        for (int ib = 0; ib < 8; ib++) {
            const __m256i v = _mm256_loadu_si256((const __m256i *)(o->v + 32 * ib));
            const __m256i q = _mm256_loadu_si256((const __m256i *)(a->qs + 32 * ib));
            const __m256i p16 = _mm256_maddubs_epi16(_mm256_sign_epi8(v, v),
                                                     _mm256_sign_epi8(q, v));
            const __m256i ls = _mm256_set_m128i(_mm_set1_epi16(o->ls[2 * ib + 1]),
                                                _mm_set1_epi16(o->ls[2 * ib]));
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(p16, ls));
        }
        __m128i r = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0x4E));
        r = _mm_add_epi32(r, _mm_shuffle_epi32(r, 0xB1));
        return _mm_cvtsi128_si32(r);
    }
#endif
    int32_t si = 0;
    for (int ib = 0; ib < 8; ib++) {
        const int8_t *q8 = a->qs + 32 * ib;
        if (o->ls[2 * ib] == o->ls[2 * ib + 1]) {
            si += o->ls[2 * ib] * dot(o->v + 32 * ib, q8);
        } else {
            int8_t lo[32], hi[32];
            memcpy(lo, o->v + 32 * ib, 16);
            memset(lo + 16, 0, 16);
            memset(hi, 0, 16);
            memcpy(hi + 16, o->v + 32 * ib + 16, 16);
            si += o->ls[2 * ib] * dot(lo, q8) + o->ls[2 * ib + 1] * dot(hi, q8);
        }
    }
    return si;
}

/* The float step per super-block: the product of the two scales, times the block sum, then
 * the add, each rounded and never fused (two statements, and the file builds with
 * -ffp-contract=off under CMake's gnu99 too). The tiles below take these steps in this order,
 * so every form gives the same bits on every compiler. */
static inline float block_step(float sumf, float dw, float da, int32_t isum) {
    const float p = (dw * da) * (float)isum;
    return sumf + p;
}

/* The type's constant, applied once to the row's sum. IQ1_M's and IQ1_S's 1/8 undoes the
 * 8 g + s of their decoded weights. */
static inline float row_scale(int type, float sumf) {
    switch (type) {
    case GGUF_TYPE_IQ2_XS:
    case GGUF_TYPE_IQ2_S:
    case GGUF_TYPE_IQ2_XXS:
    case GGUF_TYPE_IQ1_S:
    case GGUF_TYPE_IQ1_M: return 0.125f * sumf;
    case GGUF_TYPE_IQ3_XXS: return 0.25f * sumf;
    default: return sumf;
    }
}

/* ── Row dots ─────────────────────────────────────────────────────────────── */

static float row_dot(int type, const uint8_t *row, const TnQ8KActBlock *a, int nb,
                     dot32_fn dot) {
    const size_t bb = block_bytes(type);
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++) {
        IqBlock o;
        decode(type, &o, row + (size_t)b * bb);
        sumf = block_step(sumf, o.d, a[b].d, block_dot(&o, a + b, dot));
    }
    return row_scale(type, sumf);
}

/* ── Prompt units: decoded rows x tokens ─────────────────────────────────── */
/* A unit decodes its rows once into the caller's scratch (row r's blocks at dec + r * nb),
 * then runs register tiles of IQT_R rows x IQT_T tokens over them: each tile keeps its 8
 * pairs' int32 block sums in vector lanes across a super-block's 8 sub-blocks and reduces
 * them together, where a row dot reduces once per (block, token). The rows and tokens past
 * the last whole tile take the row dot's per-pair form on the same decoded blocks. */
#define IQT_R 2
#define IQT_T 4

/* One (row, token) pair on the decoded row. */
static float pair_dot(int type, const IqBlock *row, const TnQ8KActBlock *a, int nb) {
    float sumf = 0.0f;
    for (int b = 0; b < nb; b++)
        sumf = block_step(sumf, row[b].d, a[b].d, block_dot(row + b, a + b, dot32));
    return row_scale(type, sumf);
}

#if TN_HAS_AVX2
/* Lane i of the result is the sum of v[i]'s 8 lanes. */
static inline __m256i iq_reduce8(const __m256i v[8]) {
    const __m256i ab = _mm256_hadd_epi32(_mm256_hadd_epi32(v[0], v[1]),
                                         _mm256_hadd_epi32(v[2], v[3]));
    const __m256i cd = _mm256_hadd_epi32(_mm256_hadd_epi32(v[4], v[5]),
                                         _mm256_hadd_epi32(v[6], v[7]));
    return _mm256_add_epi32(_mm256_permute2x128_si256(ab, cd, 0x20),
                            _mm256_permute2x128_si256(ab, cd, 0x31));
}

/* Rows r0, r0 + nb (decoded) x tokens a0 + t * stride, t < 4: res[4 r + t]. Pair (r, t) is
 * lane 4 r + t of the int32 block sums and of the float sums. */
static void tile_2x4(const IqBlock *w0, int nb, const TnQ8KActBlock *a0, size_t stride,
                     float res[8]) {
    __m256 facc = _mm256_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const IqBlock *w[IQT_R] = { w0 + b, w0 + nb + b };
        const TnQ8KActBlock *at[IQT_T];
        for (int t = 0; t < IQT_T; t++) at[t] = a0 + (size_t)t * stride + b;
        __m256i acc[IQT_R * IQT_T];
        for (int k = 0; k < IQT_R * IQT_T; k++) acc[k] = _mm256_setzero_si256();
        for (int ib = 0; ib < 8; ib++)
            for (int r = 0; r < IQT_R; r++) {
                const __m256i v = _mm256_loadu_si256((const __m256i *)(w[r]->v + 32 * ib));
                const __m256i av = _mm256_sign_epi8(v, v);
                const __m256i ls = _mm256_set_m128i(_mm_set1_epi16(w[r]->ls[2 * ib + 1]),
                                                    _mm_set1_epi16(w[r]->ls[2 * ib]));
                for (int t = 0; t < IQT_T; t++) {
                    const __m256i q = _mm256_loadu_si256((const __m256i *)(at[t]->qs + 32 * ib));
                    const __m256i p16 = _mm256_maddubs_epi16(av, _mm256_sign_epi8(q, v));
                    acc[IQT_T * r + t] = _mm256_add_epi32(acc[IQT_T * r + t],
                                                          _mm256_madd_epi16(p16, ls));
                }
            }
        const __m256 dw = _mm256_setr_ps(w[0]->d, w[0]->d, w[0]->d, w[0]->d,
                                         w[1]->d, w[1]->d, w[1]->d, w[1]->d);
        const __m256 da = _mm256_setr_ps(at[0]->d, at[1]->d, at[2]->d, at[3]->d,
                                         at[0]->d, at[1]->d, at[2]->d, at[3]->d);
        const __m256 p = _mm256_mul_ps(_mm256_mul_ps(dw, da), _mm256_cvtepi32_ps(iq_reduce8(acc)));
        facc = _mm256_add_ps(facc, p);
    }
    _mm256_storeu_ps(res, facc);
}
#elif TN_HAS_NEON
/* Rows r0, r0 + nb (decoded) x tokens a0 + t * stride, t < 4: res[4 r + t]. Each pair's
 * int32 lanes take the half sub-blocks' sdot times their scales; per block the four pairs
 * of a row are reduced together by pairwise adds (lane t of the sum: pair (r, t)). */
static void tile_2x4(const IqBlock *w0, int nb, const TnQ8KActBlock *a0, size_t stride,
                     float res[8]) {
    float32x4_t facc[IQT_R] = { vdupq_n_f32(0.0f), vdupq_n_f32(0.0f) };
    for (int b = 0; b < nb; b++) {
        const IqBlock *w[IQT_R] = { w0 + b, w0 + nb + b };
        const TnQ8KActBlock *at[IQT_T];
        for (int t = 0; t < IQT_T; t++) at[t] = a0 + (size_t)t * stride + b;
        int32x4_t acc[IQT_R][IQT_T];
        for (int r = 0; r < IQT_R; r++)
            for (int t = 0; t < IQT_T; t++) acc[r][t] = vdupq_n_s32(0);
        for (int ib = 0; ib < 8; ib++) {
            int8x16_t qlo[IQT_T], qhi[IQT_T];
            for (int t = 0; t < IQT_T; t++) {
                qlo[t] = vld1q_s8(at[t]->qs + 32 * ib);
                qhi[t] = vld1q_s8(at[t]->qs + 32 * ib + 16);
            }
            for (int r = 0; r < IQT_R; r++) {
                const int8x16_t vlo = vld1q_s8(w[r]->v + 32 * ib);
                const int8x16_t vhi = vld1q_s8(w[r]->v + 32 * ib + 16);
                const int32_t l0 = w[r]->ls[2 * ib], l1 = w[r]->ls[2 * ib + 1];
                for (int t = 0; t < IQT_T; t++) {
                    const int32x4_t dl = tn_neon_dot_s8(vdupq_n_s32(0), vlo, qlo[t]);
                    const int32x4_t dh = tn_neon_dot_s8(vdupq_n_s32(0), vhi, qhi[t]);
                    acc[r][t] = vmlaq_n_s32(vmlaq_n_s32(acc[r][t], dl, l0), dh, l1);
                }
            }
        }
        const float32x4_t da = { at[0]->d, at[1]->d, at[2]->d, at[3]->d };
        for (int r = 0; r < IQT_R; r++) {
            const int32x4_t s = vpaddq_s32(vpaddq_s32(acc[r][0], acc[r][1]),
                                           vpaddq_s32(acc[r][2], acc[r][3]));
            const float32x4_t p = vmulq_f32(vmulq_n_f32(da, w[r]->d), vcvtq_f32_s32(s));
            facc[r] = vaddq_f32(facc[r], p);
        }
    }
    vst1q_f32(res, facc[0]);
    vst1q_f32(res + 4, facc[1]);
}
#endif

#if TN_HAS_AVX2 && defined(__x86_64__) && \
    ((defined(__clang__) && __clang_major__ >= 12) || (!defined(__clang__) && __GNUC__ >= 11))
/* The unit on AVX-512 VNNI (2026-12-04): the 16 rows in the 16 int32 lanes of a register.
 * Per half sub-block j (16 weights) the rows' weights are offset to unsigned (v + 128,
 * 1..255) and laid out by 4-byte column k (64 bytes: the 16 rows' 4 weights there), so one
 * vpdpbusd multiplies them by one token's 4 activations, broadcast. Started at -128 times
 * the half's activation sum (Q8K's bsums[j]), the lanes end at the exact signed sums; times
 * the rows' scales for j (vpmulld), summed over j, they are the block sums the other forms
 * give, and the float step per block is block_step's, lane by lane. So the same bits. */
#  define IQ_VNNI 1
#  define IQ_VNNI_TARGET \
    __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")))

/* Bytes of one block's VNNI layout: the B columns [16 halves][4 k][64], the scales
 * [16 halves][16 rows] int32, the rows' d [16] float. */
#  define IQV_BLOCK (16 * 4 * 64 + 16 * 16 * 4 + 16 * 4)

/* 1 where the CPU runs the VNNI unit. DAVROS_IQ_VNNI=0 turns it off (an A/B aid against
 * the AVX2 tile). Asked by tn_iq23_unit_scratch_bytes on each dispatching thread and by
 * the pool's workers, so the first call may come from several at once: each stores the
 * same value. */
static int iq_vnni_ok(void) {
    static atomic_int ok = -1;
    int v = atomic_load(&ok);
    if (v < 0) {
        const uint32_t need = TN_ISA_AVX2 | TN_ISA_FMA | TN_ISA_F16C | TN_ISA_AVX512F |
                              TN_ISA_AVX512BW | TN_ISA_AVX512VL | TN_ISA_AVX512VNNI;
        const char *e = getenv("DAVROS_IQ_VNNI");
        v = !(e && e[0] == '0') && (tn_isa_cpu() & need) == need;
        atomic_store(&ok, v);
    }
    return v;
}

/* The 16 decoded rows (row r's blocks at dec + r * nb) into the VNNI layout at lay. */
IQ_VNNI_TARGET static void iqv_layout(const IqBlock *dec, int nb, uint8_t *lay) {
    const __m512i rows = _mm512_mullo_epi32(
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        _mm512_set1_epi32(nb * (int)sizeof(IqBlock)));
    const __m512i off = _mm512_set1_epi8((char)0x80);
    for (int b = 0; b < nb; b++) {
        uint8_t *bt = lay + (size_t)b * IQV_BLOCK;
        int32_t *ls = (int32_t *)(void *)(bt + 16 * 4 * 64);
        float *dw = (float *)(void *)(ls + 16 * 16);
        const uint8_t *base = (const uint8_t *)(dec + b);
        for (int c = 0; c < 64; c++) {   /* 4-byte column c: half c / 4, k = c % 4 */
            const __m512i g = _mm512_i32gather_epi32(
                _mm512_add_epi32(rows, _mm512_set1_epi32(4 * c)), (const void *)base, 1);
            _mm512_storeu_si512((void *)(bt + (size_t)c * 64), _mm512_xor_si512(g, off));
        }
        for (int r = 0; r < 16; r++) {
            const IqBlock *o = dec + (size_t)r * nb + b;
            for (int j = 0; j < 16; j++) ls[16 * j + r] = o->ls[j];
            dw[r] = o->d;
        }
    }
}

/* NT tokens (a0 + t * nb, t < NT) against the unit: res[t] the 16 rows' row sums. */
IQ_VNNI_TARGET static inline __attribute__((always_inline)) void iqv_tokens(
    const uint8_t *lay, int nb, const TnQ8KActBlock *a0, int NT, __m512 *res) {
    for (int t = 0; t < NT; t++) res[t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; b++) {
        const uint8_t *bt = lay + (size_t)b * IQV_BLOCK;
        const int32_t *ls = (const int32_t *)(const void *)(bt + 16 * 4 * 64);
        const __m512 dw = _mm512_loadu_ps((const float *)(const void *)(ls + 16 * 16));
        __m512i isum[4];
        for (int t = 0; t < NT; t++) isum[t] = _mm512_setzero_si512();
        for (int j = 0; j < 16; j++) {
            __m512i w[4];
            for (int k = 0; k < 4; k++)
                w[k] = _mm512_loadu_si512((const void *)(bt + (size_t)(4 * j + k) * 64));
            const __m512i s = _mm512_loadu_si512((const void *)(ls + 16 * j));
            for (int t = 0; t < NT; t++) {
                const TnQ8KActBlock *a = a0 + (size_t)t * nb + b;
                __m512i h = _mm512_set1_epi32(-128 * (int32_t)a->bsums[j]);
                for (int k = 0; k < 4; k++) {
                    int32_t q;
                    memcpy(&q, a->qs + 16 * j + 4 * k, 4);
                    h = _mm512_dpbusd_epi32(h, w[k], _mm512_set1_epi32(q));
                }
                isum[t] = _mm512_add_epi32(isum[t], _mm512_mullo_epi32(h, s));
            }
        }
        for (int t = 0; t < NT; t++) {
            const __m512 da = _mm512_set1_ps(a0[(size_t)t * nb + b].d);
            const __m512 p = _mm512_mul_ps(_mm512_mul_ps(dw, da), _mm512_cvtepi32_ps(isum[t]));
            res[t] = _mm512_add_ps(res[t], p);
        }
    }
}

/* Every token of a 16-row unit; out[t * out_stride + r]. */
IQ_VNNI_TARGET static void iqv_unit(int type, const uint8_t *lay, int nb,
                                    const TnQ8KActBlock *acts, int nt, float *out,
                                    size_t out_stride) {
    const __m512 c = _mm512_set1_ps(row_scale(type, 1.0f));
    __m512 res[4];
    int t0 = 0;
    for (; t0 + 4 <= nt; t0 += 4) {
        iqv_tokens(lay, nb, acts + (size_t)t0 * nb, 4, res);
        for (int t = 0; t < 4; t++)
            _mm512_storeu_ps(out + (size_t)(t0 + t) * out_stride, _mm512_mul_ps(c, res[t]));
    }
    for (; t0 < nt; t0++) {
        iqv_tokens(lay, nb, acts + (size_t)t0 * nb, 1, res);
        _mm512_storeu_ps(out + (size_t)t0 * out_stride, _mm512_mul_ps(c, res[0]));
    }
}
#else
#  define IQ_VNNI 0
#endif

size_t tn_iq23_unit_scratch_bytes(int nb) {
    size_t bytes = (size_t)TN_IQ23_UNIT_ROWS * (size_t)nb * sizeof(IqBlock);
#if IQ_VNNI
    if (iq_vnni_ok()) bytes += (size_t)nb * IQV_BLOCK;
#endif
    return bytes;
}

void tn_iq23_unit(int type, const uint8_t *w, size_t row_bytes, int nr,
                  const TnQ8KActBlock *acts, int nb, int nt, float *out, size_t out_stride,
                  void *scratch) {
    const size_t bb = block_bytes(type);
    IqBlock *dec = (IqBlock *)scratch;
    for (int r = 0; r < nr; r++)
        for (int b = 0; b < nb; b++)
            decode(type, dec + (size_t)r * nb + b, w + (size_t)r * row_bytes + (size_t)b * bb);
#if IQ_VNNI
    if (nr == TN_IQ23_UNIT_ROWS && iq_vnni_ok()) {
        uint8_t *lay = (uint8_t *)scratch + (size_t)TN_IQ23_UNIT_ROWS * nb * sizeof(IqBlock);
        iqv_layout(dec, nb, lay);
        iqv_unit(type, lay, nb, acts, nt, out, out_stride);
        return;
    }
#endif
    int r0 = 0, t0 = 0;
#if TN_HAS_AVX2 || TN_HAS_NEON
    /* Tokens outer: a group's activations stay in L1 while the unit's rows pass. */
    for (; t0 + IQT_T <= nt; t0 += IQT_T)
        for (r0 = 0; r0 + IQT_R <= nr; r0 += IQT_R) {
            float res[IQT_R * IQT_T];
            tile_2x4(dec + (size_t)r0 * nb, nb, acts + (size_t)t0 * nb, (size_t)nb, res);
            for (int r = 0; r < IQT_R; r++)
                for (int t = 0; t < IQT_T; t++)
                    out[(size_t)(t0 + t) * out_stride + r0 + r] =
                        row_scale(type, res[IQT_T * r + t]);
        }
#endif
    /* The rows past the last whole pair for the tiled tokens, then every row for the rest. */
    for (int r = r0; r < nr && t0 > 0; r++)
        for (int t = 0; t < t0; t++)
            out[(size_t)t * out_stride + r] = pair_dot(type, dec + (size_t)r * nb,
                                                       acts + (size_t)t * nb, nb);
    for (int r = 0; r < nr; r++)
        for (int t = t0; t < nt; t++)
            out[(size_t)t * out_stride + r] = pair_dot(type, dec + (size_t)r * nb,
                                                       acts + (size_t)t * nb, nb);
}

float tn_dot_iq2xs_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return row_dot(GGUF_TYPE_IQ2_XS, row, a, nb, dot32);
}
float tn_dot_iq2s_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return row_dot(GGUF_TYPE_IQ2_S, row, a, nb, dot32);
}
float tn_dot_iq3xxs_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return row_dot(GGUF_TYPE_IQ3_XXS, row, a, nb, dot32);
}
float tn_dot_iq3s_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return row_dot(GGUF_TYPE_IQ3_S, row, a, nb, dot32);
}
float tn_dot_iq1m_q8k(const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return row_dot(GGUF_TYPE_IQ1_M, row, a, nb, dot32);
}
float tn_dot_iq23_q8k(int type, const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return row_dot(type, row, a, nb, dot32);
}
float tn_dot_iq23_q8k_scalar(int type, const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    return row_dot(type, row, a, nb, dot32_scalar);
}
