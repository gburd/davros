/*
 * mxfp4_amx.c: see include/math/mxfp4_amx.h.
 *
 * Tiles (tn_q8_0_amx_begin's shapes): C (tmm0/1) is 16 vectors x 16 rows of
 * int32; A (tmm2/3) is 16 vectors x the 32 activation bytes of one block,
 * loaded in place (stride: one vector's blocks); B (tmm4/5) is 8 x 64 int8,
 * line k holding each of the 16 rows' weights of elements 4k .. 4k + 3:
 * dword k of a block's codes holds elements 4k .. 4k + 3 in its low
 * nibbles (line k) and 16 + 4k .. 19 + 4k in its high nibbles (line k + 4).
 * The AVX-512 and AVX2 forms dot the same eight lines against each vector's
 * dwords, 16 or 8 rows a register.
 */
#include "math/mxfp4_amx.h"
#include "math/q8_0_amx.h"
#include "core/isa_check.h"

#include <stdatomic.h>
#include <string.h>

/* Every form sits under its own target attribute, so a build whose -march
 * has none of them (the portable build) still carries them all, and
 * tn_mxfp4_be_ok() picks by the CPU. MSVC compiles the intrinsics as
 * written without one. */
#if TN_MXFP4_BE_BUILT
#  include <immintrin.h>
#  if defined(_MSC_VER) && !defined(__clang__)
#    define BE512
#    define BE256
#  else
#    define BE512 __attribute__((target("avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma")))
#    define BE256 __attribute__((target("avx2,fma")))
#  endif
#  if defined(__linux__) && !defined(_MSC_VER)
#    define MXFP4_AMX 1   /* the tiles need Linux's permission call (tn_q8_0_amx_ok) */
#    define BE_AMX __attribute__((target( \
    "amx-tile,amx-int8,avx512f,avx512bw,avx512vl,avx512vnni,avx2,fma,f16c")))
#  else
#    define MXFP4_AMX 0
#  endif
#endif

#define MX_BYTES 17       /* E8M0 exponent + 16 bytes of codes */
#define BT_BYTES 512      /* one block's B tile: 8 lines x 64 bytes */

/* Scratch for nb blocks, 64-byte aligned parts (SCRATCH_PARTS). */
size_t tn_mxfp4_be_scratch_bytes(int nb) {
    return (size_t)nb * (BT_BYTES + 64 + 64) + 2 * 1024;
}

int tn_mxfp4_be_next_ok(int threads, int amd) { return threads < 32 && !amd; }

#if TN_MXFP4_BE_BUILT
#include "core/x86_cpuid.h"

int tn_mxfp4_be_amd(void) {
    static atomic_int s = -1;   /* read once: CPUID exits to the hypervisor in a VM */
    int v = atomic_load(&s);
    if (v < 0) {
        unsigned int a, b, c, d;
        v = __get_cpuid(0, &a, &b, &c, &d) && b == 0x68747541u && c == 0x444d4163u;
        atomic_store(&s, v);   /* "Auth" .. "cAMD" */
    }
    return v;
}

int tn_mxfp4_be_ok(void) {
    static atomic_int s = -1;   /* read once: callers ask every MoE layer */
    int v = atomic_load(&s);
    if (v < 0) {
        const uint32_t isa = tn_isa_cpu(), v2 = TN_ISA_AVX2 | TN_ISA_FMA;
        const uint32_t v512 = v2 | TN_ISA_AVX512F | TN_ISA_AVX512BW | TN_ISA_AVX512VL |
                              TN_ISA_AVX512VNNI;
        if ((isa & v512) == v512)
            v = MXFP4_AMX && tn_q8_0_amx_ok() ? TN_MXFP4_BE_AMX : TN_MXFP4_BE_AVX512;
        else
            v = (isa & v2) == v2 ? TN_MXFP4_BE_AVX2 : TN_MXFP4_BE_NONE;
        atomic_store(&s, v);
    }
    return v;
}

/* The 16 rows' E8M0 exponents of block b as tn_e8m0_half_to_f32 gives them:
 * 2^(e - 128) built from its bits (e < 2: the subnormals 0x00200000 << e). */
BE512 static inline __m512 row_scales(const uint8_t *w, __m512i offs, int b) {
    const __m512i e = _mm512_and_si512(
        _mm512_i32gather_epi32(offs, (const void *)(w + (size_t)b * MX_BYTES), 1),
        _mm512_set1_epi32(0xFF));
    const __m512i norm = _mm512_slli_epi32(_mm512_sub_epi32(e, _mm512_set1_epi32(1)), 23);
    const __m512i sub = _mm512_sllv_epi32(_mm512_set1_epi32(0x00200000), e);
    const __mmask16 lo = _mm512_cmplt_epi32_mask(e, _mm512_set1_epi32(2));
    return _mm512_castsi512_ps(_mm512_mask_blend_epi32(lo, norm, sub));
}

/* The weights of each code as int8 (the tiles' lines, and AVX2's from 16
 * vectors), and as unsigned bytes 12 higher (every other line: usums). */
#define LUT_S8 0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
#define LUT_U8 12, 13, 14, 15, 16, 18, 20, 24, 12, 11, 10, 9, 8, 6, 4, 0

/* The sum of a block's 32 activation bytes times 12: what lines of LUT_U8
 * add to each row's sum of that block. */
BE256 static inline int act_bias(const int8_t *aq) {
    const __m256i a = _mm256_loadu_si256((const __m256i *)aq);
    const __m256i s = _mm256_sad_epu8(_mm256_xor_si256(a, _mm256_set1_epi8((char)0x80)),
                                      _mm256_setzero_si256());
    __m128i s2 = _mm_add_epi64(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
    s2 = _mm_add_epi64(s2, _mm_unpackhi_epi64(s2, s2));
    return 12 * (_mm_cvtsi128_si32(s2) - 32 * 128);
}

/* Block b's codes of the 16 rows, v[k] holding code dword k of rows 0 .. 15
 * in order. The codes come in 16-byte row loads, z[g] holding rows g, g + 4,
 * g + 8 and g + 12, so the two unpack steps leave each dword's rows in
 * order. */
BE512 static inline void block_codes(const uint8_t *w, size_t row_bytes, int b, __m512i v[4]) {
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
    v[0] = _mm512_unpacklo_epi64(u0, u2);
    v[1] = _mm512_unpackhi_epi64(u0, u2);
    v[2] = _mm512_unpacklo_epi64(u1, u3);
    v[3] = _mm512_unpackhi_epi64(u1, u3);
}

/* The eight B-tile lines of block_codes()'s dwords through lut (line[k],
 * k < 4: elements 4k .. 4k + 3 from the low nibbles of code dword k;
 * line[k + 4]: elements 16 + 4k .. 19 + 4k from its high nibbles). */
BE512 static inline void code_lines(const __m512i v[4], __m512i lut, __m512i line[8]) {
    const __m512i m4 = _mm512_set1_epi8(0x0F);
    for (int k = 0; k < 4; k++) {
        line[k] = _mm512_shuffle_epi8(lut, _mm512_and_si512(v[k], m4));
        line[k + 4] = _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_srli_epi16(v[k], 4), m4));
    }
}

/* Block b's lines for the 16 rows as int8 values, and 128 times each row's
 * sum of them (the unsigned offset vnni_sums takes off). */
BE512 static inline __m512i block_lines(const uint8_t *w, size_t row_bytes, int b,
                                        __m512i line[8]) {
    const __m512i ones = _mm512_set1_epi8(1);
    __m512i v[4];
    block_codes(w, row_bytes, b, v);
    code_lines(v, _mm512_broadcast_i32x4(_mm_setr_epi8(LUT_S8)), line);
    __m512i sum = _mm512_setzero_si512();
    for (int k = 0; k < 8; k++) sum = _mm512_dpbusd_epi32(sum, ones, line[k]);
    return _mm512_slli_epi32(sum, 7);
}

/* One vector's int32 sums of a block against the 16 rows' lines: the
 * activation bytes offset to unsigned (a + 128) by vpdpbusd, less corr
 * (block_lines). Exact, so the tile unit's sums. */
BE512 static inline __m512i vnni_sums(const __m512i line[8], __m512i corr, const int8_t *aq) {
    uint8_t ua[32];
    _mm256_storeu_si256((__m256i *)ua, _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)aq),
                                                        _mm256_set1_epi8((char)0x80)));
    __m512i acc = _mm512_sub_epi32(_mm512_setzero_si512(), corr);
    for (int k = 0; k < 8; k++) {
        int32_t v;
        memcpy(&v, ua + 4 * k, 4);
        acc = _mm512_dpbusd_epi32(acc, _mm512_set1_epi32(v), line[k]);
    }
    return acc;
}

/* vnni_sums() from lines of LUT_U8, with the activation bytes as stored as
 * vpdpbusd's signed operand: nothing per row but the eight products, which
 * is what a unit of few vectors spends its time on. Exact, so the same
 * sums. */
BE512 static inline __m512i usums(const __m512i line[8], const int8_t *aq) {
    __m512i acc = _mm512_set1_epi32(-act_bias(aq));
    for (int k = 0; k < 8; k++) {
        int32_t v;
        memcpy(&v, aq + 4 * k, 4);
        acc = _mm512_dpbusd_epi32(acc, line[k], _mm512_set1_epi32(v));
    }
    return acc;
}

/* The float step of one vector and block: acc + isum * (row scale * d). */
BE512 static inline __m512 fstep(__m512 acc, __m512i isum, __m512 vs, float d) {
    return _mm512_fmadd_ps(_mm512_cvtepi32_ps(isum), _mm512_mul_ps(vs, _mm512_set1_ps(d)), acc);
}

BE512 static void store_rows(const __m512 *acc, int nt, float *out, size_t out_stride) {
    for (int t = 0; t < nt; t++) _mm512_storeu_ps(out + (size_t)t * out_stride, acc[t]);
}

/* Block b of vector t: vectors are as bytes apart. */
static inline const TnQ8_0ActBlock *vec_block(const uint8_t *acts, size_t as, int t, int b) {
    return (const TnQ8_0ActBlock *)(acts + (size_t)t * as) + b;
}

/* Blocks ahead of the one being dotted that unit_vnni prefetches in each of
 * its 16 rows. */
#define BE_AHEAD 6

/* Fewer than 16 vectors: each block's lines are built in registers (as
 * LUT_U8's bytes: usums) and dotted against every vector. With few vectors
 * a unit waits on memory: its 16 rows' loads stride the matrix, which the
 * hardware prefetcher does not follow. So every third block (51 bytes, so
 * each line of a row is touched) prefetches block b + BE_AHEAD of each row,
 * and each block's step also prefetches its share of the next unit's rows
 * (next, NULL for none) as one linear range. */
BE512 static void unit_vnni(const uint8_t *w, size_t row_bytes, __m512i offs, int nb,
                            const uint8_t *acts, size_t as, int n, float *out,
                            size_t out_stride, const uint8_t *next) {
    __m512 acc[16];
    for (int t = 0; t < n; t++) acc[t] = _mm512_setzero_ps();
    const size_t lines = (16 * row_bytes + 63) / 64;
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(LUT_U8));
    for (int b = 0; b < nb; b++) {
        __m512i v[4], line[8];
        const size_t l1 = lines * (size_t)(b + 1) / (size_t)nb;
        for (size_t l = lines * (size_t)b / (size_t)nb; next && l < l1; l++)
            _mm_prefetch((const char *)(next + 64 * l), _MM_HINT_T0);
        if (b % 3 == 0 && b + BE_AHEAD < nb)
            for (int r = 0; r < 16; r++)
                _mm_prefetch((const char *)(w + (size_t)r * row_bytes +
                                            (size_t)(b + BE_AHEAD) * MX_BYTES),
                             _MM_HINT_T0);
        block_codes(w, row_bytes, b, v);
        code_lines(v, lut, line);
        const __m512 vs = row_scales(w, offs, b);
        for (int t = 0; t < n; t++) {
            const TnQ8_0ActBlock *a = vec_block(acts, as, t, b);
            acc[t] = fstep(acc[t], usums(line, a->qs), vs, a->d);
        }
    }
    store_rows(acc, n, out, out_stride);
}

/* The scratch of a unit of nb blocks: the lines of every block as B tiles
 * [nb][8][64], then the corrections [nb][16] int32 (the forms with signed
 * lines), the row scales [nb][16] float and two C buffers [2][16][16]
 * int32 (the tiles). */
#define SCRATCH_PARTS(scratch, nb) \
    uint8_t *bt = (uint8_t *)(scratch); \
    int32_t *cr = (int32_t *)(bt + (size_t)(nb) * BT_BYTES); \
    float *sc = (float *)(cr + (size_t)(nb) * 16)

/* The unit's lines and row scales into the scratch: for the tiles as int8
 * values with their corrections (block_lines), else as LUT_U8's bytes
 * (usums). */
BE512 static void decode512(const uint8_t *w, size_t row_bytes, __m512i offs, int nb,
                            void *scratch, int tiles) {
    SCRATCH_PARTS(scratch, nb);
    const __m512i lut = _mm512_broadcast_i32x4(_mm_setr_epi8(LUT_U8));
    for (int b = 0; b < nb; b++) {
        __m512i v[4], line[8];
        if (tiles) {
            _mm512_store_si512(cr + (size_t)b * 16, block_lines(w, row_bytes, b, line));
        } else {
            block_codes(w, row_bytes, b, v);
            code_lines(v, lut, line);
        }
        for (int k = 0; k < 8; k++) _mm512_store_si512(bt + (size_t)b * BT_BYTES + k * 64, line[k]);
        _mm512_store_ps(sc + (size_t)b * 16, row_scales(w, offs, b));
    }
}

/* Vectors [t0, n) against the scratch's lines as decode512(tiles) left
 * them, 16 at a time (their sums stay in registers). */
BE512 static void groups512(int nb, const uint8_t *acts, size_t as, int t0, int n, float *out,
                            size_t out_stride, void *scratch, int tiles) {
    SCRATCH_PARTS(scratch, nb);
    for (; t0 < n; t0 += 16) {
        const uint8_t *a0 = acts + (size_t)t0 * as;
        const int nt = n - t0 < 16 ? n - t0 : 16;
        __m512 acc[16];
        for (int t = 0; t < nt; t++) acc[t] = _mm512_setzero_ps();
        for (int b = 0; b < nb; b++) {
            __m512i line[8];
            for (int k = 0; k < 8; k++)
                line[k] = _mm512_load_si512(bt + (size_t)b * BT_BYTES + k * 64);
            const __m512i corr = tiles ? _mm512_load_si512(cr + (size_t)b * 16)
                                       : _mm512_setzero_si512();
            const __m512 vs = _mm512_load_ps(sc + (size_t)b * 16);
            for (int t = 0; t < nt; t++) {
                const TnQ8_0ActBlock *a = vec_block(a0, as, t, b);
                acc[t] = fstep(acc[t], tiles ? vnni_sums(line, corr, a->qs) : usums(line, a->qs),
                               vs, a->d);
            }
        }
        store_rows(acc, nt, out + (size_t)t0 * out_stride, out_stride);
    }
}

BE512 static __m512i row_offsets(size_t row_bytes) {
    return _mm512_mullo_epi32(
        _mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15),
        _mm512_set1_epi32((int)row_bytes));
}

/* The AVX-512 form: below 16 vectors the lines stay in registers; from 16
 * they are decoded once into the scratch for every group of vectors. */
BE512 static void unit512(const uint8_t *w, size_t row_bytes, int nb, const uint8_t *acts,
                          size_t as, int n, float *out, size_t out_stride,
                          const uint8_t *next, void *scratch) {
    const __m512i offs = row_offsets(row_bytes);
    if (n < 16) {
        unit_vnni(w, row_bytes, offs, nb, acts, as, n, out, out_stride, next);
        return;
    }
    decode512(w, row_bytes, offs, nb, scratch, 0);
    groups512(nb, acts, as, 0, n, out, out_stride, scratch, 0);
}

#if MXFP4_AMX
/* Whole groups of 16 vectors on the tiles against the scratch's lines.
 * Returns the vectors done. */
BE_AMX static int groups_tiles(int nb, const uint8_t *acts, size_t as, int n, float *out,
                               size_t out_stride, void *scratch) {
    SCRATCH_PARTS(scratch, nb);
    int32_t *c = (int32_t *)(sc + (size_t)nb * 16);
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
    return t0;
}

/* The AMX form: unit512 with the whole groups of 16 vectors on the tiles. */
BE_AMX static void unit_amx(const uint8_t *w, size_t row_bytes, int nb, const uint8_t *acts,
                            size_t as, int n, float *out, size_t out_stride,
                            const uint8_t *next, void *scratch) {
    const __m512i offs = row_offsets(row_bytes);
    if (n < 16) {
        unit_vnni(w, row_bytes, offs, nb, acts, as, n, out, out_stride, next);
        return;
    }
    decode512(w, row_bytes, offs, nb, scratch, 1);
    const int t0 = groups_tiles(nb, acts, as, n, out, out_stride, scratch);
    groups512(nb, acts, as, t0, n, out, out_stride, scratch, 1);
}
#endif

/* The AVX2 form: the same lines, row scales and float steps on 8 rows a
 * register, so a unit is two halves (rows 0 .. 7 and 8 .. 15). A half's
 * line is the first or second 32 bytes of the line above. Below 16 vectors
 * the lines are LUT_U8's (usums256); from 16 they are signed with a
 * correction a row (sums256), which costs less a vector there than a bias
 * a vector and block. */

/* row_scales() for the 8 rows from w. The exponent bytes come by scalar
 * loads: AVX2's gather is microcoded on Zen 3 and slow where the gather
 * data sampling mitigation is on, and a unit of one vector would wait on
 * it. */
BE256 static inline __m256 row_scales256(const uint8_t *w, size_t row_bytes, int b) {
    const uint8_t *p = w + (size_t)b * MX_BYTES;
    uint64_t x = 0;
    for (int r = 0; r < 8; r++) x |= (uint64_t)p[(size_t)r * row_bytes] << (8 * r);
    const __m256i e = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)x));
    const __m256i norm = _mm256_slli_epi32(_mm256_sub_epi32(e, _mm256_set1_epi32(1)), 23);
    const __m256i sub = _mm256_sllv_epi32(_mm256_set1_epi32(0x00200000), e);
    const __m256i lo = _mm256_cmpgt_epi32(_mm256_set1_epi32(2), e);
    return _mm256_castsi256_ps(_mm256_blendv_epi8(norm, sub, lo));
}

/* block_codes() for the 8 rows from w: z[g] holds rows g and g + 4. */
BE256 static inline void block_codes256(const uint8_t *w, size_t row_bytes, int b,
                                        __m256i v[4]) {
    const uint8_t *blk = w + (size_t)b * MX_BYTES + 1;
    __m256i z[4];
    for (int g = 0; g < 4; g++) {
        const uint8_t *r = blk + (size_t)g * row_bytes;
        z[g] = _mm256_inserti128_si256(
            _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)r)),
            _mm_loadu_si128((const __m128i *)(r + 4 * row_bytes)), 1);
    }
    const __m256i u0 = _mm256_unpacklo_epi32(z[0], z[1]), u1 = _mm256_unpackhi_epi32(z[0], z[1]);
    const __m256i u2 = _mm256_unpacklo_epi32(z[2], z[3]), u3 = _mm256_unpackhi_epi32(z[2], z[3]);
    v[0] = _mm256_unpacklo_epi64(u0, u2);
    v[1] = _mm256_unpackhi_epi64(u0, u2);
    v[2] = _mm256_unpacklo_epi64(u1, u3);
    v[3] = _mm256_unpackhi_epi64(u1, u3);
}

/* code_lines() for 8 rows. */
BE256 static inline void code_lines256(const __m256i v[4], __m256i lut, __m256i line[8]) {
    const __m256i m4 = _mm256_set1_epi8(0x0F);
    for (int k = 0; k < 4; k++) {
        line[k] = _mm256_shuffle_epi8(lut, _mm256_and_si256(v[k], m4));
        line[k + 4] = _mm256_shuffle_epi8(lut, _mm256_and_si256(_mm256_srli_epi16(v[k], 4), m4));
    }
}

/* block_lines() for the 8 rows from w. */
BE256 static inline __m256i block_lines256(const uint8_t *w, size_t row_bytes, int b,
                                           __m256i line[8]) {
    const __m256i ones = _mm256_set1_epi8(1);
    __m256i v[4];
    block_codes256(w, row_bytes, b, v);
    code_lines256(v, _mm256_broadcastsi128_si256(_mm_setr_epi8(LUT_S8)), line);
    __m256i sum = _mm256_setzero_si256();   /* int16 pairs: at most 8 x 24 a lane */
    for (int k = 0; k < 8; k++) sum = _mm256_add_epi16(sum, _mm256_maddubs_epi16(ones, line[k]));
    return _mm256_slli_epi32(_mm256_madd_epi16(sum, _mm256_set1_epi16(1)), 7);
}

/* The activation bytes of one block offset to unsigned (a + 128), as
 * vnni_sums takes them. */
BE256 static inline void unsigned_acts(uint8_t ua[32], const int8_t *aq) {
    _mm256_storeu_si256((__m256i *)ua, _mm256_xor_si256(_mm256_loadu_si256((const __m256i *)aq),
                                                        _mm256_set1_epi8((char)0x80)));
}

/* vnni_sums() for 8 rows: vpmaddubsw's int16 pair sums are at most
 * 2 x 255 x 12 in magnitude, so four lines' fit an int16 lane (24480) and
 * the sums are exact. */
BE256 static inline __m256i sums256(const __m256i line[8], __m256i corr, const uint8_t ua[32]) {
    __m256i s16[2];
    for (int h = 0; h < 2; h++) {
        s16[h] = _mm256_setzero_si256();
        for (int k = 4 * h; k < 4 * h + 4; k++) {
            int32_t v;
            memcpy(&v, ua + 4 * k, 4);
            s16[h] = _mm256_add_epi16(s16[h],
                                      _mm256_maddubs_epi16(_mm256_set1_epi32(v), line[k]));
        }
    }
    const __m256i one = _mm256_set1_epi16(1);
    return _mm256_sub_epi32(_mm256_add_epi32(_mm256_madd_epi16(s16[0], one),
                                             _mm256_madd_epi16(s16[1], one)), corr);
}

/* usums() for 8 rows: sums256()'s pair sums with the lines as vpmaddubsw's
 * unsigned operand (at most 2 x 24 x 128 a pair, 24576 for four lines), less
 * bias (act_bias). */
BE256 static inline __m256i usums256(const __m256i line[8], int bias, const int8_t *aq) {
    __m256i lo = _mm256_setzero_si256(), hi = _mm256_setzero_si256();
    for (int k = 0; k < 4; k++) {
        int32_t v0, v1;
        memcpy(&v0, aq + 4 * k, 4);
        memcpy(&v1, aq + 4 * k + 16, 4);
        lo = _mm256_add_epi16(lo, _mm256_maddubs_epi16(line[k], _mm256_set1_epi32(v0)));
        hi = _mm256_add_epi16(hi, _mm256_maddubs_epi16(line[k + 4], _mm256_set1_epi32(v1)));
    }
    const __m256i one = _mm256_set1_epi16(1);
    return _mm256_sub_epi32(_mm256_add_epi32(_mm256_madd_epi16(lo, one),
                                             _mm256_madd_epi16(hi, one)),
                            _mm256_set1_epi32(bias));
}

BE256 static inline __m256 fstep256(__m256 acc, __m256i isum, __m256 vs, float d) {
    return _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum), _mm256_mul_ps(vs, _mm256_set1_ps(d)), acc);
}

/* unit_vnni() on the two halves. */
BE256 static void unit_few256(const uint8_t *w, size_t row_bytes, int nb, const uint8_t *acts,
                              size_t as, int n, float *out, size_t out_stride,
                              const uint8_t *next) {
    __m256 acc[16][2];
    for (int t = 0; t < n; t++) acc[t][0] = acc[t][1] = _mm256_setzero_ps();
    const size_t lines = (16 * row_bytes + 63) / 64;
    const __m256i lut = _mm256_broadcastsi128_si256(_mm_setr_epi8(LUT_U8));
    for (int b = 0; b < nb; b++) {
        const size_t l1 = lines * (size_t)(b + 1) / (size_t)nb;
        for (size_t l = lines * (size_t)b / (size_t)nb; next && l < l1; l++)
            _mm_prefetch((const char *)(next + 64 * l), _MM_HINT_T0);
        if (b % 3 == 0 && b + BE_AHEAD < nb)
            for (int r = 0; r < 16; r++)
                _mm_prefetch((const char *)(w + (size_t)r * row_bytes +
                                            (size_t)(b + BE_AHEAD) * MX_BYTES),
                             _MM_HINT_T0);
        int bias[16];
        for (int t = 0; t < n; t++) bias[t] = act_bias(vec_block(acts, as, t, b)->qs);
        for (int h = 0; h < 2; h++) {
            const uint8_t *wh = w + (size_t)(8 * h) * row_bytes;
            __m256i v[4], line[8];
            block_codes256(wh, row_bytes, b, v);
            code_lines256(v, lut, line);
            const __m256 vs = row_scales256(wh, row_bytes, b);
            for (int t = 0; t < n; t++) {
                const TnQ8_0ActBlock *a = vec_block(acts, as, t, b);
                acc[t][h] = fstep256(acc[t][h], usums256(line, bias[t], a->qs), vs, a->d);
            }
        }
    }
    for (int t = 0; t < n; t++) {
        _mm256_storeu_ps(out + (size_t)t * out_stride, acc[t][0]);
        _mm256_storeu_ps(out + (size_t)t * out_stride + 8, acc[t][1]);
    }
}

/* The AVX2 form's unit: unit512()'s two cases; from 16 vectors the scratch
 * holds what decode512() stores for the tiles. */
BE256 static void unit256(const uint8_t *w, size_t row_bytes, int nb, const uint8_t *acts,
                          size_t as, int n, float *out, size_t out_stride,
                          const uint8_t *next, void *scratch) {
    if (n < 16) {
        unit_few256(w, row_bytes, nb, acts, as, n, out, out_stride, next);
        return;
    }
    SCRATCH_PARTS(scratch, nb);
    for (int b = 0; b < nb; b++)
        for (int h = 0; h < 2; h++) {
            const uint8_t *wh = w + (size_t)(8 * h) * row_bytes;
            __m256i line[8];
            _mm256_store_si256((__m256i *)(cr + (size_t)b * 16 + 8 * h),
                               block_lines256(wh, row_bytes, b, line));
            for (int k = 0; k < 8; k++)
                _mm256_store_si256((__m256i *)(bt + (size_t)b * BT_BYTES + k * 64 + 32 * h),
                                   line[k]);
            _mm256_store_ps(sc + (size_t)b * 16 + 8 * h, row_scales256(wh, row_bytes, b));
        }
    for (int t0 = 0; t0 < n; t0 += 16) {
        const uint8_t *a0 = acts + (size_t)t0 * as;
        const int nt = n - t0 < 16 ? n - t0 : 16;
        __m256 acc[16][2];
        for (int t = 0; t < nt; t++) acc[t][0] = acc[t][1] = _mm256_setzero_ps();
        for (int b = 0; b < nb; b++) {
            uint8_t ua[16][32];
            for (int t = 0; t < nt; t++) unsigned_acts(ua[t], vec_block(a0, as, t, b)->qs);
            for (int h = 0; h < 2; h++) {
                __m256i line[8];
                for (int k = 0; k < 8; k++)
                    line[k] = _mm256_load_si256(
                        (const __m256i *)(bt + (size_t)b * BT_BYTES + k * 64 + 32 * h));
                const __m256i corr =
                    _mm256_load_si256((const __m256i *)(cr + (size_t)b * 16 + 8 * h));
                const __m256 vs = _mm256_load_ps(sc + (size_t)b * 16 + 8 * h);
                for (int t = 0; t < nt; t++)
                    acc[t][h] = fstep256(acc[t][h], sums256(line, corr, ua[t]), vs,
                                         vec_block(a0, as, t, b)->d);
            }
        }
        for (int t = 0; t < nt; t++) {
            float *o = out + (size_t)(t0 + t) * out_stride;
            _mm256_storeu_ps(o, acc[t][0]);
            _mm256_storeu_ps(o + 8, acc[t][1]);
        }
    }
}

void tn_mxfp4_be_unit(int form, const uint8_t *w, size_t row_bytes, int nb,
                      const TnQ8_0ActBlock *acts, size_t act_stride, int n, float *out,
                      size_t out_stride, const uint8_t *next, void *scratch) {
    const uint8_t *a = (const uint8_t *)acts;
#if MXFP4_AMX
    if (form == TN_MXFP4_BE_AMX) {
        unit_amx(w, row_bytes, nb, a, act_stride, n, out, out_stride, next, scratch);
        return;
    }
#endif
    if (form >= TN_MXFP4_BE_AVX512)
        unit512(w, row_bytes, nb, a, act_stride, n, out, out_stride, next, scratch);
    else
        unit256(w, row_bytes, nb, a, act_stride, n, out, out_stride, next, scratch);
}

#else  /* no unit in this build */

int tn_mxfp4_be_ok(void) { return TN_MXFP4_BE_NONE; }
int tn_mxfp4_be_amd(void) { return 0; }

void tn_mxfp4_be_unit(int form, const uint8_t *w, size_t row_bytes, int nb,
                      const TnQ8_0ActBlock *acts, size_t act_stride, int n, float *out,
                      size_t out_stride, const uint8_t *next, void *scratch) {
    (void)form; (void)w; (void)row_bytes; (void)nb; (void)acts; (void)act_stride; (void)n;
    (void)out; (void)out_stride; (void)next; (void)scratch;
}

#endif
