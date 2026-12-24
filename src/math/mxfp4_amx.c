/*
 * mxfp4_amx.c: see include/math/mxfp4_amx.h.
 *
 * Tiles (tn_q8_0_amx_begin's shapes): C (tmm0/1) is 16 vectors x 16 rows of
 * int32; A (tmm2/3) is 16 vectors x the 32 activation bytes of one block,
 * loaded in place (stride: one vector's blocks); B (tmm4/5) is 8 x 64 int8,
 * line k holding each of the 16 rows' weights of elements 4k .. 4k + 3:
 * dword k of a block's codes holds elements 4k .. 4k + 3 in its low
 * nibbles (line k) and 16 + 4k .. 19 + 4k in its high nibbles (line k + 4).
 */
#include "math/mxfp4_amx.h"
#include "math/q8_0_amx.h"
#include "core/isa_check.h"

#include <stdatomic.h>
#include <string.h>

#if defined(__x86_64__) && defined(__linux__) && \
    ((defined(__clang__) && __clang_major__ >= 12) || (!defined(__clang__) && __GNUC__ >= 11))
#  define MXFP4_AMX 1
#  define BE_TARGET __attribute__((target( \
    "amx-tile,amx-int8,avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")))
#  include <immintrin.h>
#else
#  define MXFP4_AMX 0
#endif

#define MX_BYTES 17       /* E8M0 exponent + 16 bytes of codes */
#define BT_BYTES 512      /* one block's B tile: 8 lines x 64 bytes */

/* Scratch for nb blocks, 64-byte aligned parts: the B tiles [nb][8][64],
 * the corrections [nb][16] int32 (block_lines), the row scales [nb][16]
 * float and two C buffers [2][16][16] int32. */
size_t tn_mxfp4_be_scratch_bytes(int nb) {
    return (size_t)nb * (BT_BYTES + 64 + 64) + 2 * 1024;
}

#if MXFP4_AMX

int tn_mxfp4_be_ok(void) {
    static atomic_int s = -1;   /* read once: callers ask every MoE layer */
    int v = atomic_load(&s);
    if (v < 0) {
        const uint32_t need = TN_ISA_AVX512F | TN_ISA_AVX512BW | TN_ISA_AVX512VL |
                              TN_ISA_AVX512VNNI;
        v = tn_q8_0_amx_ok() && (tn_isa_cpu() & need) == need;
        atomic_store(&s, v);
    }
    return v;
}

/* The 16 rows' E8M0 exponents of block b as tn_e8m0_half_to_f32 gives them:
 * 2^(e - 128) built from its bits (e < 2: the subnormals 0x00200000 << e). */
BE_TARGET static inline __m512 row_scales(const uint8_t *w, __m512i offs, int b) {
    const __m512i e = _mm512_and_si512(
        _mm512_i32gather_epi32(offs, (const void *)(w + (size_t)b * MX_BYTES), 1),
        _mm512_set1_epi32(0xFF));
    const __m512i norm = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
    const __m512i sub = _mm512_sllv_epi32(_mm512_set1_epi32(0x00200000), e);
    const __mmask16 lo = _mm512_cmplt_epi32_mask(e, _mm512_set1_epi32(2));
    return _mm512_castsi512_ps(_mm512_mask_blend_epi32(lo, norm, sub));
}

/* Block b's eight B-tile lines for the 16 rows (line[k], k < 4: elements
 * 4k .. 4k + 3 from the low nibbles of code dword k; line[k + 4]: elements
 * 16 + 4k .. 19 + 4k from its high nibbles) as int8 values, and 128 times
 * each row's sum of them (the unsigned offset vnni_sums takes off). The
 * codes come in 16-byte row loads, z[g] holding rows g, g + 4, g + 8 and
 * g + 12, so the two unpack steps leave dword k of rows 0 .. 15 in order. */
BE_TARGET static inline __m512i block_lines(const uint8_t *w, size_t row_bytes, int b,
                                            __m512i line[8]) {
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(0, 1, 2, 3, 4, 6, 8, 12,
                                                              0, -1, -2, -3, -4, -6, -8, -12));
    const __m512i m4 = _mm512_set1_epi8(0x0F), ones = _mm512_set1_epi8(1);
    const uint8_t *blk = w + (size_t)b * MX_BYTES + 1;
    __m512i z[4];
    for (int g = 0; g < 4; g++) {
        const uint8_t *r = blk + (size_t)g * row_bytes;
        z[g] = _mm512_castsi128_si512(_mm_loadu_si128((const __m128i *)r));
        z[g] = _mm512_inserti32x4(z[g], _mm_loadu_si128((const __m128i *)(r + 4 * row_bytes)), 1);
        z[g] = _mm512_inserti32x4(z[g], _mm_loadu_si128((const __m128i *)(r + 8 * row_bytes)), 2);
        z[g] = _mm512_inserti32x4(z[g], _mm_loadu_si128((const __m128i *)(r + 12 * row_bytes)),
                                  3);
    }
    const __m512i u0 = _mm512_unpacklo_epi32(z[0], z[1]), u1 = _mm512_unpackhi_epi32(z[0], z[1]);
    const __m512i u2 = _mm512_unpacklo_epi32(z[2], z[3]), u3 = _mm512_unpackhi_epi32(z[2], z[3]);
    const __m512i v[4] = { _mm512_unpacklo_epi64(u0, u2), _mm512_unpackhi_epi64(u0, u2),
                           _mm512_unpacklo_epi64(u1, u3), _mm512_unpackhi_epi64(u1, u3) };
    __m512i sum = _mm512_setzero_si512();
    for (int k = 0; k < 4; k++) {
        line[k] = _mm512_shuffle_epi8(lut, _mm512_and_si512(v[k], m4));
        line[k + 4] = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(v[k], 4), m4));
        sum = _mm512_dpbusd_epi32(sum, ones, line[k]);
        sum = _mm512_dpbusd_epi32(sum, ones, line[k + 4]);
    }
    return _mm512_slli_epi32(sum, 7);
}

/* One vector's int32 sums of a block against the 16 rows' lines: the
 * activation bytes offset to unsigned (a + 128) by vpdpbusd, less corr
 * (block_lines). Exact, so the tile unit's sums. */
BE_TARGET static inline __m512i vnni_sums(const __m512i line[8], __m512i corr,
                                          const int8_t *aq) {
    uint8_t ua[32] __attribute__((aligned(32)));
    _mm256_store_si256((__m256i *)ua, _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)aq),
                                                       _mm256_set1_epi8((char)0x80)));
    __m512i acc = _mm512_sub_epi32(_mm512_setzero_si512(), corr);
    for (int k = 0; k < 8; k++) {
        int32_t v;
        memcpy(&v, ua + 4 * k, 4);
        acc = _mm512_dpbusd_epi32(acc, _mm512_set1_epi32(v), line[k]);
    }
    return acc;
}

/* The float step of one vector and block: acc + isum * (row scale * d). */
BE_TARGET static inline __m512 fstep(__m512 acc, __m512i isum, __m512 vs, float d) {
    return _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), _mm512_mul_ps(vs, _mm512_set1_ps(d)), acc);
}

BE_TARGET static void store_rows(const __m512 *acc, int nt, float *out, size_t out_stride) {
    for (int t = 0; t < nt; t++) _mm512_storeu_ps(out + (size_t)t * out_stride, acc[t]);
}

/* Block b of vector t: vectors are as bytes apart. */
static inline const TnQ8_0ActBlock *vec_block(const uint8_t *acts, size_t as, int t, int b) {
    return (const TnQ8_0ActBlock *)(acts + (size_t)t * as) + b;
}

/* Blocks ahead of the one being dotted that unit_vnni prefetches in each of
 * its 16 rows. */
#define BE_AHEAD 6

/* Fewer than 16 vectors: each block's lines are built in registers and
 * dotted against every vector. With few vectors a unit waits on memory:
 * its 16 rows' loads stride the matrix, which the hardware prefetcher does
 * not follow. So every third block (51 bytes, so each line of a row is
 * touched) prefetches block b + BE_AHEAD of each row, and each block's step
 * also prefetches its share of the next unit's rows (next, NULL for none)
 * as one linear range. */
BE_TARGET static void unit_vnni(const uint8_t *w, size_t row_bytes, __m512i offs, int nb,
                                const uint8_t *acts, size_t as, int n, float *out,
                                size_t out_stride, const uint8_t *next) {
    __m512 acc[16];
    for (int t = 0; t < n; t++) acc[t] = _mm512_setzero_ps();
    const size_t lines = (16 * row_bytes + 63) / 64;
    for (int b = 0; b < nb; b++) {
        __m512i line[8];
        const size_t l1 = lines * (size_t)(b + 1) / (size_t)nb;
        for (size_t l = lines * (size_t)b / (size_t)nb; next && l < l1; l++)
            _mm_prefetch((const char *)(next + 64 * l), _MM_HINT_T0);
        if (b % 3 == 0 && b + BE_AHEAD < nb)
            for (int r = 0; r < 16; r++)
                _mm_prefetch((const char *)(w + (size_t)r * row_bytes +
                                            (size_t)(b + BE_AHEAD) * MX_BYTES),
                             _MM_HINT_T0);
        const __m512i corr = block_lines(w, row_bytes, b, line);
        const __m512 vs = row_scales(w, offs, b);
        for (int t = 0; t < n; t++) {
            const TnQ8_0ActBlock *a = vec_block(acts, as, t, b);
            acc[t] = fstep(acc[t], vnni_sums(line, corr, a->qs), vs, a->d);
        }
    }
    store_rows(acc, n, out, out_stride);
}

/* 16 or more vectors: the lines go into the scratch as B tiles (and the
 * corrections and row scales beside them), groups of 16 vectors run on
 * the tiles, and the vectors past them on vnni_sums from the same lines. */
BE_TARGET static void unit_tiles(const uint8_t *w, size_t row_bytes, __m512i offs, int nb,
                                 const uint8_t *acts, size_t as, int n, float *out,
                                 size_t out_stride, void *scratch) {
    uint8_t *bt = (uint8_t *)scratch;
    int32_t *cr = (int32_t *)(bt + (size_t)nb * BT_BYTES);
    float *sc = (float *)(cr + (size_t)nb * 16);
    int32_t *c = (int32_t *)(sc + (size_t)nb * 16);
    for (int b = 0; b < nb; b++) {
        __m512i line[8];
        _mm512_store_si512(cr + (size_t)b * 16, block_lines(w, row_bytes, b, line));
        for (int k = 0; k < 8; k++) _mm512_store_si512(bt + (size_t)b * BT_BYTES + k * 64, line[k]);
        _mm512_store_ps(sc + (size_t)b * 16, row_scales(w, offs, b));
    }
    int t0 = 0;
    /* Block b + 1's tile product runs while block b's float steps do. */
    for (; t0 + 16 <= n; t0 += 16) {
        const uint8_t *a0 = acts + (size_t)t0 * as;
        __m512 acc[16];
        for (int t = 0; t < 16; t++) acc[t] = _mm512_setzero_ps();
#define ISSUE(T, A, B, BLK) do { _tile_zero(T); _tile_loadd(A, vec_block(a0, as, 0, BLK)->qs, as); \
            _tile_loadd(B, bt + (size_t)(BLK) * BT_BYTES, 64); _tile_dpbssd(T, A, B); } while (0)
        ISSUE(0, 2, 4, 0);
        for (int b = 0; b < nb; b++) {
            int32_t *cur = c + (size_t)(b & 1) * 256;
            if (b & 1) {
                _tile_stored(1, cur, 64);
                if (b + 1 < nb) ISSUE(0, 2, 4, b + 1);
            } else {
                _tile_stored(0, cur, 64);
                if (b + 1 < nb) ISSUE(1, 3, 5, b + 1);
            }
            const __m512 vs = _mm512_load_ps(sc + (size_t)b * 16);
            for (int t = 0; t < 16; t++)
                acc[t] = fstep(acc[t], _mm512_load_si512(cur + t * 16), vs,
                               vec_block(a0, as, t, b)->d);
        }
#undef ISSUE
        store_rows(acc, 16, out + (size_t)t0 * out_stride, out_stride);
    }
    if (t0 == n) return;
    const uint8_t *a0 = acts + (size_t)t0 * as;
    const int nt = n - t0;
    __m512 acc[16];
    for (int t = 0; t < nt; t++) acc[t] = _mm512_setzero_ps();
    for (int b = 0; b < nb; b++) {
        __m512i line[8];
        for (int k = 0; k < 8; k++) line[k] = _mm512_load_si512(bt + (size_t)b * BT_BYTES + k * 64);
        const __m512i corr = _mm512_load_si512(cr + (size_t)b * 16);
        const __m512 vs = _mm512_load_ps(sc + (size_t)b * 16);
        for (int t = 0; t < nt; t++) {
            const TnQ8_0ActBlock *a = vec_block(a0, as, t, b);
            acc[t] = fstep(acc[t], vnni_sums(line, corr, a->qs), vs, a->d);
        }
    }
    store_rows(acc, nt, out + (size_t)t0 * out_stride, out_stride);
}

BE_TARGET void tn_mxfp4_be_unit(const uint8_t *w, size_t row_bytes, int nb,
                                const TnQ8_0ActBlock *acts, size_t act_stride, int n,
                                float *out, size_t out_stride, const uint8_t *next,
                                void *scratch) {
    const __m512i offs = _mm512_mullo_epi32(
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        _mm512_set1_epi32((int)row_bytes));
    const uint8_t *a = (const uint8_t *)acts;
    if (n < 16) unit_vnni(w, row_bytes, offs, nb, a, act_stride, n, out, out_stride, next);
    else        unit_tiles(w, row_bytes, offs, nb, a, act_stride, n, out, out_stride, scratch);
}

#else  /* no AMX in this build */

int tn_mxfp4_be_ok(void) { return 0; }

void tn_mxfp4_be_unit(const uint8_t *w, size_t row_bytes, int nb, const TnQ8_0ActBlock *acts,
                      size_t act_stride, int n, float *out, size_t out_stride,
                      const uint8_t *next, void *scratch) {
    (void)w; (void)row_bytes; (void)nb; (void)acts; (void)act_stride; (void)n; (void)out;
    (void)out_stride; (void)next; (void)scratch;
}

#endif
