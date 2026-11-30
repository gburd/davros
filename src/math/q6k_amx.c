/*
 * q6k_amx.c: see include/math/q6k_amx.h.
 *
 * Tiles (this file's own configuration, tn_q6k_amx_begin): C (tmm0/1) is 16
 * tokens x 16 rows of int32; A (tmm2/3) is 16 tokens x 16 int8, one scale
 * group of each token's Q8K block, loaded in place (stride: one token's
 * blocks); B (tmm4/5) is 4 x 64 int8, the 16 rows' 16 codes of that group
 * in the VNNI order. A unit's B tiles and scales are built once per call
 * into the thread's scratch, then every group of 16 tokens reuses them.
 */
#include "math/q6k_amx.h"
#include "math/q8_0_amx.h"

#include <string.h>

#if defined(__x86_64__) && defined(__linux__) && \
    ((defined(__clang__) && __clang_major__ >= 12) || (!defined(__clang__) && __GNUC__ >= 11))
#  define Q6K_AMX 1
#  define AMX_TARGET \
    __attribute__((target("amx-tile,amx-int8,avx512f,avx512bw,avx512vl,avx2,fma,f16c")))
#  include <immintrin.h>
#else
#  define Q6K_AMX 0
#endif

#define Q6K_BYTES 210
#define GROUPS    16      /* 16-element scale groups per super-block */
#define BT_BYTES  256     /* one group's B tile: 4 VNNI rows x 64 bytes */

/* Scratch layout for nb blocks, 64-byte aligned parts: the B tiles
 * [nb][16][256], the scales [nb][16][16] int32, the fp32 d [nb][16] and two
 * C buffers [2][16][16][16] int32. */
size_t tn_q6k_amx_scratch_bytes(int nb) {
    return (size_t)nb * ((size_t)GROUPS * BT_BYTES + GROUPS * 64 + 64) + 2 * GROUPS * 1024;
}

#if Q6K_AMX

typedef struct {
    uint8_t  palette, start_row, reserved[14];
    uint16_t colsb[16];
    uint8_t  rows[16];
} TileConfig;

AMX_TARGET void tn_q6k_amx_begin(void) {
    TileConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.palette = 1;
    for (int i = 0; i < 2; i++) {
        cfg.rows[i] = 16;     cfg.colsb[i] = 64;       /* C: 16 tokens x 16 int32 */
        cfg.rows[2 + i] = 16; cfg.colsb[2 + i] = 16;   /* A: 16 tokens x 16 int8 */
        cfg.rows[4 + i] = 4;  cfg.colsb[4 + i] = 64;   /* B: 4 x (16 rows x 4) */
    }
    _tile_loadconfig(&cfg);
}

AMX_TARGET void tn_q6k_amx_end(void) {
    _tile_release();
}

/* The unit's B tiles, scales and fp32 d into the scratch. Row r's codes of
 * block b come out in element order as in the AVX2 row dot (half h, part p:
 * elements 128h + 32p .. + 31 from ql, qh), minus 32; the B tile of group g,
 * VNNI row k, is dword 4g + k of the 16 rows, one gather. */
AMX_TARGET static void unit_decode(const uint8_t *w, size_t row_bytes, int nb, uint8_t *bt,
                                   int32_t *sc, float *dw) {
    const __m256i m4 = _mm256_set1_epi8(0x0F), m3 = _mm256_set1_epi8(0x03);
    const __m256i k32 = _mm256_set1_epi8(32);
    const __m512i idx = _mm512_mullo_epi32(
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        _mm512_set1_epi32(64));
    int8_t rows[16][256] __attribute__((aligned(64)));
    for (int b = 0; b < nb; b++) {
        for (int r = 0; r < 16; r++) {
            const uint8_t *blk = w + (size_t)r * row_bytes + (size_t)b * Q6K_BYTES;
            for (int h = 0; h < 2; h++) {
                const __m256i l0 = _mm256_loadu_si256((const __m256i *)(blk + 64 * h));
                const __m256i l1 = _mm256_loadu_si256((const __m256i *)(blk + 64 * h + 32));
                const __m256i hh = _mm256_loadu_si256((const __m256i *)(blk + 128 + 32 * h));
                __m256i q[4];
                q[0] = _mm256_or_si256(_mm256_and_si256(l0, m4),
                                       _mm256_slli_epi16(_mm256_and_si256(hh, m3), 4));
                q[1] = _mm256_or_si256(
                    _mm256_and_si256(l1, m4),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 2), m3), 4));
                q[2] = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(l0, 4), m4),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 4), m3), 4));
                q[3] = _mm256_or_si256(
                    _mm256_and_si256(_mm256_srli_epi16(l1, 4), m4),
                    _mm256_slli_epi16(_mm256_and_si256(_mm256_srli_epi16(hh, 6), m3), 4));
                for (int p = 0; p < 4; p++)
                    _mm256_store_si256((__m256i *)(rows[r] + 128 * h + 32 * p),
                                       _mm256_sub_epi8(q[p], k32));
            }
            const int8_t *s8 = (const int8_t *)(blk + 192);
            for (int g = 0; g < GROUPS; g++) sc[((size_t)b * GROUPS + g) * 16 + r] = s8[g];
            uint16_t dh;
            memcpy(&dh, blk + 208, 2);
            dw[(size_t)b * 16 + r] = _cvtsh_ss(dh);
        }
        uint8_t *t = bt + (size_t)b * GROUPS * BT_BYTES;
        for (int j = 0; j < 64; j++)   /* group j / 4, VNNI row j % 4 */
            _mm512_store_si512(t + (size_t)(j / 4) * BT_BYTES + (j % 4) * 64,
                               _mm512_i32gather_epi32(_mm512_add_epi32(idx, _mm512_set1_epi32(j)),
                                                      (const void *)rows, 4));
    }
}

/* Block b's 16 group products for 16 tokens into C buffer c ([16][16][16]). */
AMX_TARGET static void issue_block(const uint8_t *bt, int b, const TnQ8KActBlock *a0,
                                   size_t astride, int32_t *c) {
    const int8_t *aq = a0[b].qs;
    const uint8_t *tb = bt + (size_t)b * GROUPS * BT_BYTES;
    for (int g = 0; g < GROUPS; g += 2) {
        _tile_zero(0);
        _tile_loadd(2, aq + 16 * g, astride);
        _tile_loadd(4, tb + (size_t)g * BT_BYTES, 64);
        _tile_dpbssd(0, 2, 4);
        _tile_stored(0, c + (size_t)g * 256, 64);
        _tile_zero(1);
        _tile_loadd(3, aq + 16 * (g + 1), astride);
        _tile_loadd(5, tb + (size_t)(g + 1) * BT_BYTES, 64);
        _tile_dpbssd(1, 3, 5);
        _tile_stored(1, c + (size_t)(g + 1) * 256, 64);
    }
}

/* Block b's float step for 16 tokens: the row dot's dot += dw * d_a * isum,
 * per (token, row) in that C order (scalar, as the row dot compiles it).
 * NB: the reference (matmul_q6k.c) is another translation unit, so under
 * FMA contraction (clang by default, gcc under gnu99) the bits hold only
 * while the compiler contracts the same expression alike in both. */
AMX_TARGET static void finish_block(const int32_t *sc, const float *dw, int b,
                                    const TnQ8KActBlock *a0, int nb, const int32_t *c,
                                    float *dot) {
    __m512i vsc[GROUPS];
    for (int g = 0; g < GROUPS; g++) vsc[g] = _mm512_load_si512(sc + ((size_t)b * GROUPS + g) * 16);
    const float *d = dw + (size_t)b * 16;
    for (int t = 0; t < 16; t++) {
        __m512i is = _mm512_mullo_epi32(_mm512_load_si512(c + t * 16), vsc[0]);
        for (int g = 1; g < GROUPS; g++)
            is = _mm512_add_epi32(
                is, _mm512_mullo_epi32(_mm512_load_si512(c + (size_t)g * 256 + t * 16), vsc[g]));
        int32_t isum[16];
        _mm512_storeu_si512(isum, is);
        const float d_a = a0[(size_t)t * nb + b].d;
        float *o = dot + t * 16;
        for (int r = 0; r < 16; r++) o[r] += d[r] * d_a * (float)isum[r];
    }
}

AMX_TARGET void tn_q6k_amx_unit(const uint8_t *w, size_t row_bytes, int nb,
                                const TnQ8KActBlock *acts, int n_groups, float *out,
                                size_t out_stride, void *scratch) {
    uint8_t *bt = (uint8_t *)scratch;
    int32_t *sc = (int32_t *)(bt + (size_t)nb * GROUPS * BT_BYTES);
    float *dw = (float *)(sc + (size_t)nb * GROUPS * 16);
    int32_t *c = (int32_t *)(dw + (size_t)nb * 16);
    unit_decode(w, row_bytes, nb, bt, sc, dw);
    const size_t astride = (size_t)nb * sizeof(TnQ8KActBlock);
    for (int grp = 0; grp < n_groups; grp++) {
        const TnQ8KActBlock *a0 = acts + (size_t)grp * 16 * nb;
        float dot[16 * 16];
        memset(dot, 0, sizeof(dot));
        /* Block b + 1's tile products run while block b's float steps do. */
        issue_block(bt, 0, a0, astride, c);
        for (int b = 0; b < nb; b++) {
            const int32_t *cur = c + (size_t)(b & 1) * GROUPS * 256;
            if (b + 1 < nb)
                issue_block(bt, b + 1, a0, astride, c + (size_t)((b + 1) & 1) * GROUPS * 256);
            finish_block(sc, dw, b, a0, nb, cur, dot);
        }
        float *o = out + (size_t)grp * 16 * out_stride;
        for (int t = 0; t < 16; t++)
            memcpy(o + (size_t)t * out_stride, dot + t * 16, 16 * sizeof(float));
    }
}

#else  /* no AMX in this build */

void tn_q6k_amx_begin(void) {}
void tn_q6k_amx_end(void) {}
void tn_q6k_amx_unit(const uint8_t *w, size_t row_bytes, int nb, const TnQ8KActBlock *acts,
                     int n_groups, float *out, size_t out_stride, void *scratch) {
    (void)w; (void)row_bytes; (void)nb; (void)acts; (void)n_groups; (void)out; (void)out_stride;
    (void)scratch;
}

#endif
