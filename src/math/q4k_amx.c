/*
 * q4k_amx.c: see include/math/q4k_amx.h.
 *
 * Tiles (the shapes tn_q8_0_amx_begin() configures): C (tmm0/1) is 16 tokens
 * x 16 weight rows of int32; A (tmm2/3) is 16 tokens x 32 int8, one
 * sub-block of each token's Q8K block, loaded in place (stride: one token's
 * blocks); B (tmm4/5) is 8 x 64 int8, the 16 rows' 32 nibbles of that
 * sub-block in the VNNI order. A unit's B tiles are built once per call into
 * the thread's scratch, then every group of 16 tokens reuses them.
 */
#include "math/q4k_amx.h"
#include "math/q8_0_amx.h"
#include "core/isa_check.h"

#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#if defined(__x86_64__) && defined(__linux__) && \
    ((defined(__clang__) && __clang_major__ >= 12) || (!defined(__clang__) && __GNUC__ >= 11))
#  define Q4K_AMX 1
#  define AMX_TARGET \
    __attribute__((target("amx-tile,amx-int8,avx512f,avx512bw,avx512vl,avx2,fma,f16c")))
/* The VNNI unit inlines the AMX unit's decode and float steps: a superset
 * of their target, though it runs no tile instruction. */
#  define VNNI_TARGET __attribute__((target( \
    "amx-tile,amx-int8,avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")))
#  include <immintrin.h>
#else
#  define Q4K_AMX 0
#endif

#define SUBS     8        /* 32-element sub-blocks per super-block */
#define BT_BYTES 512      /* one sub-block's B tile: 8 rows x 64 bytes */

/* The scratch: see Q4kAmxScratch below for its parts. */
size_t tn_q4k_amx_scratch_bytes(int nb) {
    return (size_t)nb * ((size_t)SUBS * BT_BYTES + SUBS * 64 + 4 * 64 + 64 + 64) +
           2 * SUBS * 1024 + 2 * 1024;
}

#if Q4K_AMX

/* Scratch layout for nb blocks, every part 64-byte aligned: the B tiles
 * [nb][8][512], the scales [nb][8][16] int32, the min pairs [nb][4][16]
 * int32 (two int16 mins of sub-blocks 2j, 2j + 1), the fp32 d and dmin
 * [nb][16] each, two C buffers [2][8][16][16] int32, and the float
 * accumulators acc and accm [16][16] each. */
typedef struct {
    uint8_t *bt;
    int32_t *sc, *mn;
    float   *dw, *dm;
    int32_t *c;
    float   *acc, *accm;
} Q4kAmxScratch;

static Q4kAmxScratch scratch_parts(void *p, int nb) {
    Q4kAmxScratch s;
    uint8_t *q = (uint8_t *)p;
    s.bt = q;                q += (size_t)nb * SUBS * BT_BYTES;
    s.sc = (int32_t *)q;     q += (size_t)nb * SUBS * 64;
    s.mn = (int32_t *)q;     q += (size_t)nb * 4 * 64;
    s.dw = (float *)q;       q += (size_t)nb * 64;
    s.dm = (float *)q;       q += (size_t)nb * 64;
    s.c = (int32_t *)q;      q += 2 * SUBS * 1024;
    s.acc = (float *)q;      q += 1024;
    s.accm = (float *)q;
    return s;
}

/* The 6-bit scales (bytes 0..7, rows 0..7) and mins (bytes 8..15) of one
 * sub-block of an x8 group, as gemv8_q4k_x8_q8k decodes them. */
static void x8_scales(const uint8_t *sc12, uint8_t out[16]) {
    uint32_t u[4];
    memcpy(u, sc12, 12);
    u[3] = ((u[2] >> 4) & 0x0f0f0f0fu) | (((u[1] >> 6) & 0x03030303u) << 4);
    const uint32_t aux = u[1] & 0x3f3f3f3fu;
    u[1] = (u[2] & 0x0f0f0f0fu) | (((u[0] >> 6) & 0x03030303u) << 4);
    u[2] = aux;
    u[0] &= 0x3f3f3f3fu;
    memcpy(out, u, 16);
}

/* The unit's B tiles, scales, mins and fp32 scales into s. */
AMX_TARGET static void unit_decode(const TnQ4KX8Block *g0, const TnQ4KX8Block *g1, int nb,
                                   const Q4kAmxScratch *s) {
    /* A 64-byte line of the x8 qs holds, per row r, 8 bytes: dword 2r is
     * the row's 4 bytes of an even VNNI row, dword 2r + 1 of the next odd
     * one. The permutes gather the 8 + 8 rows' dwords of one VNNI row. */
    const __m512i even = _mm512_setr_epi32(0, 2, 4, 6, 8, 10, 12, 14,
                                           16, 18, 20, 22, 24, 26, 28, 30);
    const __m512i odd = _mm512_setr_epi32(1, 3, 5, 7, 9, 11, 13, 15,
                                          17, 19, 21, 23, 25, 27, 29, 31);
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    for (int b = 0; b < nb; b++) {
        uint8_t *bt = s->bt + (size_t)b * SUBS * BT_BYTES;
        /* g: the 32-byte row group of sub-blocks 2g (lo) and 2g + 1 (hi). */
        for (int g = 0; g < 4; g++)
            for (int m = 0; m < 4; m++) {    /* elements 8m .. 8m + 7: VNNI rows 2m, 2m + 1 */
                const __m512i l0 = _mm512_loadu_si512(g0[b].qs + (4 * g + m) * 64);
                const __m512i l1 = _mm512_loadu_si512(g1[b].qs + (4 * g + m) * 64);
                const __m512i ev = _mm512_permutex2var_epi32(l0, even, l1);
                const __m512i od = _mm512_permutex2var_epi32(l0, odd, l1);
                uint8_t *lo = bt + (size_t)(2 * g) * BT_BYTES, *hi = lo + BT_BYTES;
                _mm512_storeu_si512(lo + (2 * m) * 64, _mm512_and_si512(ev, m4));
                _mm512_storeu_si512(lo + (2 * m + 1) * 64, _mm512_and_si512(od, m4));
                _mm512_storeu_si512(hi + (2 * m) * 64,
                                    _mm512_and_si512(_mm512_srli_epi16(ev, 4), m4));
                _mm512_storeu_si512(hi + (2 * m + 1) * 64,
                                    _mm512_and_si512(_mm512_srli_epi16(od, 4), m4));
            }
        uint8_t sm[2][SUBS][16];
        for (int i = 0; i < SUBS; i++) {
            x8_scales(g0[b].scales + 12 * i, sm[0][i]);
            x8_scales(g1[b].scales + 12 * i, sm[1][i]);
        }
        int32_t *sc = s->sc + (size_t)b * SUBS * 16, *mn = s->mn + (size_t)b * 4 * 16;
        for (int r = 0; r < 16; r++) {
            const int h = r / 8, rr = r % 8;
            for (int i = 0; i < SUBS; i++) sc[i * 16 + r] = sm[h][i][rr];
            for (int j = 0; j < 4; j++)
                mn[j * 16 + r] = (int32_t)((uint32_t)sm[h][2 * j][8 + rr] |
                                           ((uint32_t)sm[h][2 * j + 1][8 + rr] << 16));
        }
        _mm512_store_ps(s->dw + (size_t)b * 16, _mm512_cvtph_ps(_mm256_set_m128i(
            _mm_loadu_si128((const __m128i *)g1[b].d), _mm_loadu_si128((const __m128i *)g0[b].d))));
        _mm512_store_ps(s->dm + (size_t)b * 16, _mm512_cvtph_ps(_mm256_set_m128i(
            _mm_loadu_si128((const __m128i *)g1[b].dmin),
            _mm_loadu_si128((const __m128i *)g0[b].dmin))));
    }
}

/* Block b's 8 sub-block products for 16 tokens (A from acts, block b of
 * token 0 at a0, stride astride) into C buffer c ([8][16][16]). */
AMX_TARGET static void issue_block(const Q4kAmxScratch *s, int b, const TnQ8KActBlock *a0,
                                   size_t astride, int32_t *c) {
    const uint8_t *bt = s->bt + (size_t)b * SUBS * BT_BYTES;
    const int8_t *aq = a0[b].qs;
    /* The tile intrinsics take literal register numbers: two sets alternate. */
    for (int i = 0; i < SUBS; i += 2) {
        _tile_zero(0);
        _tile_loadd(2, aq + 32 * i, astride);
        _tile_loadd(4, bt + (size_t)i * BT_BYTES, 64);
        _tile_dpbssd(0, 2, 4);
        _tile_stored(0, c + (size_t)i * 256, 64);
        _tile_zero(1);
        _tile_loadd(3, aq + 32 * (i + 1), astride);
        _tile_loadd(5, bt + (size_t)(i + 1) * BT_BYTES, 64);
        _tile_dpbssd(1, 3, 5);
        _tile_stored(1, c + (size_t)(i + 1) * 256, 64);
    }
}

/* Block b's float steps for the nt <= 16 tokens of a0, from its C buffer. */
AMX_TARGET static void finish_block(const Q4kAmxScratch *s, int b, const TnQ8KActBlock *a0,
                                    size_t a_stride_blocks, const int32_t *c, int nt) {
    __m512i vsc[SUBS], vmn[4];
    for (int i = 0; i < SUBS; i++) vsc[i] = _mm512_load_si512(s->sc + ((size_t)b * SUBS + i) * 16);
    for (int j = 0; j < 4; j++) vmn[j] = _mm512_load_si512(s->mn + ((size_t)b * 4 + j) * 16);
    const __m512 vdw = _mm512_load_ps(s->dw + (size_t)b * 16);
    const __m512 vdm = _mm512_load_ps(s->dm + (size_t)b * 16);
    for (int t = 0; t < nt; t++) {
        const TnQ8KActBlock *a = a0 + (size_t)t * a_stride_blocks + b;
        /* The row's int32 sum: each sub-block's product times its scale. */
        __m512i is = _mm512_mullo_epi32(_mm512_load_si512(c + t * 16), vsc[0]);
        for (int i = 1; i < SUBS; i++)
            is = _mm512_add_epi32(
                is, _mm512_mullo_epi32(_mm512_load_si512(c + (size_t)i * 256 + t * 16), vsc[i]));
        /* The mins: sum_i min[i] * (bsums[2i] + bsums[2i + 1]), pairs of i. */
        const __m256i q8 = _mm256_loadu_si256((const __m256i *)a->bsums);
        const __m128i bs = _mm_hadd_epi16(_mm256_castsi256_si128(q8),
                                          _mm256_extracti128_si256(q8, 1));
        __m512i im = _mm512_madd_epi16(_mm512_set1_epi32(_mm_extract_epi32(bs, 0)), vmn[0]);
        im = _mm512_add_epi32(
            im, _mm512_madd_epi16(_mm512_set1_epi32(_mm_extract_epi32(bs, 1)), vmn[1]));
        im = _mm512_add_epi32(
            im, _mm512_madd_epi16(_mm512_set1_epi32(_mm_extract_epi32(bs, 2)), vmn[2]));
        im = _mm512_add_epi32(
            im, _mm512_madd_epi16(_mm512_set1_epi32(_mm_extract_epi32(bs, 3)), vmn[3]));
        /* gemv8_q4k_x8_q8k's float steps for this block. */
        const __m512 da = _mm512_set1_ps(a->d);
        float *acc = s->acc + t * 16, *accm = s->accm + t * 16;
        _mm512_store_ps(acc, _mm512_fmadd_ps(_mm512_cvtepi32_ps(is), _mm512_mul_ps(vdw, da),
                                             _mm512_load_ps(acc)));
        _mm512_store_ps(accm, _mm512_fmadd_ps(_mm512_cvtepi32_ps(im), _mm512_mul_ps(vdm, da),
                                              _mm512_load_ps(accm)));
    }
}

AMX_TARGET void tn_q4k_amx_unit(const TnQ4KX8Block *g0, const TnQ4KX8Block *g1, int nb,
                                const TnQ8KActBlock *acts, int n_groups, float *out,
                                size_t out_stride, void *scratch) {
    const Q4kAmxScratch s = scratch_parts(scratch, nb);
    unit_decode(g0, g1, nb, &s);
    const size_t astride = (size_t)nb * sizeof(TnQ8KActBlock);
    for (int grp = 0; grp < n_groups; grp++) {
        const TnQ8KActBlock *a0 = acts + (size_t)grp * 16 * nb;
        for (int k = 0; k < 256; k++) { s.acc[k] = 0.0f; s.accm[k] = 0.0f; }
        /* Block b + 1's tile products run while block b's float steps do. */
        issue_block(&s, 0, a0, astride, s.c);
        for (int b = 0; b < nb; b++) {
            int32_t *cur = s.c + (size_t)(b & 1) * SUBS * 256;
            if (b + 1 < nb)
                issue_block(&s, b + 1, a0, astride, s.c + (size_t)((b + 1) & 1) * SUBS * 256);
            finish_block(&s, b, a0, (size_t)nb, cur, 16);
        }
        float *o = out + (size_t)grp * 16 * out_stride;
        for (int t = 0; t < 16; t++)
            _mm512_storeu_ps(o + (size_t)t * out_stride,
                             _mm512_sub_ps(_mm512_load_ps(s.acc + t * 16),
                                           _mm512_load_ps(s.accm + t * 16)));
    }
}

int tn_q4k_vnni_unit_ok(void) {
    const uint32_t need = TN_ISA_AVX2 | TN_ISA_FMA | TN_ISA_F16C | TN_ISA_AVX512F |
                          TN_ISA_AVX512BW | TN_ISA_AVX512VL | TN_ISA_AVX512VNNI;
    /* DAVROS_Q4K_VNNI=0 turns it off with the VNNI row dot, for an A/B
     * against the AVX2 kernel. The pool's threads ask too, so the first
     * call may come from several at once: each stores the same value. */
    static atomic_int env = -1;
    int v = atomic_load(&env);
    if (v < 0) {
        const char *e = getenv("DAVROS_Q4K_VNNI");
        v = e && e[0] == '0' ? 0 : 1;
        atomic_store(&env, v);
    }
    return v && (tn_isa_cpu() & need) == need;
}

/* Block b's 8 sub-block products for nt <= 16 tokens into C buffer c, in
 * the AMX unit's layout ([8][16][16]): per B-tile line k, the 16 rows' four
 * weights of elements 4k .. 4k + 3 (unsigned, 0 .. 15) against the token's
 * four activations there, by vpdpbusd. The int32 sums are exact, so they
 * are the tile unit's. */
VNNI_TARGET static void vnni_block(const Q4kAmxScratch *s, int b, const TnQ8KActBlock *a0,
                                   size_t a_stride_blocks, int nt, int32_t *c) {
    const uint8_t *bt = s->bt + (size_t)b * SUBS * BT_BYTES;
    for (int i = 0; i < SUBS; i++) {
        __m512i w[8];
        for (int k = 0; k < 8; k++) w[k] = _mm512_loadu_si512(bt + (size_t)i * BT_BYTES + k * 64);
        for (int t = 0; t < nt; t++) {
            const int8_t *aq = a0[(size_t)t * a_stride_blocks + b].qs + 32 * i;
            __m512i acc = _mm512_setzero_si512();
            for (int k = 0; k < 8; k++) {
                int32_t v;
                memcpy(&v, aq + 4 * k, 4);
                acc = _mm512_dpbusd_epi32(acc, w[k], _mm512_set1_epi32(v));
            }
            _mm512_store_si512(c + (size_t)i * 256 + t * 16, acc);
        }
    }
}

VNNI_TARGET void tn_q4k_vnni_unit(const TnQ4KX8Block *g0, const TnQ4KX8Block *g1, int nb,
                                  const TnQ8KActBlock *acts, int n_tokens, float *out,
                                  size_t out_stride, void *scratch) {
    const Q4kAmxScratch s = scratch_parts(scratch, nb);
    unit_decode(g0, g1, nb, &s);
    for (int t0 = 0; t0 < n_tokens; t0 += 16) {
        const int nt = n_tokens - t0 < 16 ? n_tokens - t0 : 16;
        const TnQ8KActBlock *a0 = acts + (size_t)t0 * nb;
        for (int k = 0; k < 16 * nt; k++) { s.acc[k] = 0.0f; s.accm[k] = 0.0f; }
        for (int b = 0; b < nb; b++) {
            vnni_block(&s, b, a0, (size_t)nb, nt, s.c);
            finish_block(&s, b, a0, (size_t)nb, s.c, nt);
        }
        float *o = out + (size_t)t0 * out_stride;
        for (int t = 0; t < nt; t++)
            _mm512_storeu_ps(o + (size_t)t * out_stride,
                             _mm512_sub_ps(_mm512_load_ps(s.acc + t * 16),
                                           _mm512_load_ps(s.accm + t * 16)));
    }
}

#else  /* no AMX in this build */

int tn_q4k_vnni_unit_ok(void) { return 0; }

void tn_q4k_vnni_unit(const TnQ4KX8Block *g0, const TnQ4KX8Block *g1, int nb,
                      const TnQ8KActBlock *acts, int n_tokens, float *out, size_t out_stride,
                      void *scratch) {
    (void)g0; (void)g1; (void)nb; (void)acts; (void)n_tokens; (void)out; (void)out_stride;
    (void)scratch;
}

void tn_q4k_amx_unit(const TnQ4KX8Block *g0, const TnQ4KX8Block *g1, int nb,
                     const TnQ8KActBlock *acts, int n_groups, float *out, size_t out_stride,
                     void *scratch) {
    (void)g0; (void)g1; (void)nb; (void)acts; (void)n_groups; (void)out; (void)out_stride;
    (void)scratch;
}

#endif
