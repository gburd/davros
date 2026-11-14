/*
 * q8_0_amx.c — see include/math/q8_0_amx.h.
 *
 * Tile layout per call: C0/C1 (tmm0/1) are 16 rows x 16 int32 (rows =
 * weight rows, columns = tokens); A0/A1 (tmm2/3) are 16 weight rows x 32
 * int8, loaded in place from the GGUF blocks (stride = the row's bytes,
 * skipping the 2-byte scale); B0/B1 (tmm4/5) are the 16 tokens' 32 int8 in
 * the VNNI order TDPBSSD wants (8 rows of 16 x 4). Two sets alternate, so
 * block b+1's TDPBSSD runs while block b's int32 sums are scaled.
 */
#if defined(__linux__) && !defined(_GNU_SOURCE)
#  define _GNU_SOURCE   /* syscall() */
#endif
#include "math/q8_0_amx.h"

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

/* The kernel functions carry their ISA in a target attribute, so this file
 * builds at any baseline (the dist build's x86-64-v2 too); nothing here runs
 * an AMX or AVX-512 instruction unless tn_q8_0_amx_ok() said so. */
#if defined(__x86_64__) && defined(__linux__) && \
    ((defined(__clang__) && __clang_major__ >= 12) || (!defined(__clang__) && __GNUC__ >= 11))
#  define Q8_AMX 1
#  define AMX_TARGET __attribute__((target("amx-tile,amx-int8,avx512f,avx512bw,avx512vl,avx2,fma,f16c")))
#  include <cpuid.h>
#  include <immintrin.h>
#  include <sys/syscall.h>
#  include <unistd.h>
#else
#  define Q8_AMX 0
#endif

#define BLK_BYTES 34             /* Q8_0: fp16 scale + 32 int8 */
#define B_BYTES   512            /* one block of 16 tokens: 8 x 64 int8 */

size_t tn_q8_0_amx_group_bytes(int nb) {
    return (size_t)nb * (B_BYTES + 16 * sizeof(float));
}

void tn_q8_0_amx_pack(void *dst, const TnQ8_0ActBlock *acts, int nb, int n_tok) {
    int8_t *b = (int8_t *)dst;
    float *da = (float *)(b + (size_t)nb * B_BYTES);
    memset(dst, 0, tn_q8_0_amx_group_bytes(nb));   /* tokens past n_tok: zero */
    for (int blk = 0; blk < nb; blk++) {
        int8_t *o = b + (size_t)blk * B_BYTES;
        for (int t = 0; t < n_tok; t++) {
            const TnQ8_0ActBlock *a = acts + (size_t)t * nb + blk;
            for (int k4 = 0; k4 < 8; k4++) memcpy(o + k4 * 64 + t * 4, a->qs + k4 * 4, 4);
            da[(size_t)blk * 16 + t] = a->d;
        }
    }
}

#if Q8_AMX

/* XCR0 via xgetbv (the byte encoding, as in cpu_features.c). */
static unsigned long long read_xcr0(void) {
    unsigned int lo, hi;
    __asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(lo), "=d"(hi) : "c"(0));
    return ((unsigned long long)hi << 32) | lo;
}

static int detect(void) {
    const char *env = getenv("DAVROS_AMX");
    if (env && env[0] == '0') return 0;
    unsigned int a, b, c, d;
    if (!__get_cpuid(1, &a, &b, &c, &d) || !((c >> 27) & 1)) return 0;   /* OSXSAVE */
    if (!__get_cpuid_count(7, 0, &a, &b, &c, &d)) return 0;
    if (!((d >> 24) & 1) || !((d >> 25) & 1)) return 0;   /* AMX-TILE, AMX-INT8 */
    if (((read_xcr0() >> 17) & 3) != 3) return 0;          /* XTILECFG, XTILEDATA */
    /* Linux enables the 8 KiB tile state per process, on request (5.16+).
     * It refuses while some thread's signal stack is too small for the
     * larger signal frame; then the VNNI kernels run. */
    return syscall(SYS_arch_prctl, 0x1023 /* ARCH_REQ_XCOMP_PERM */, 18 /* XTILEDATA */) == 0;
}

int tn_q8_0_amx_ok(void) {
    static atomic_int s = -1;
    int v = atomic_load(&s);
    if (v < 0) {
        v = detect();
        atomic_store(&s, v);
    }
    return v;
}

typedef struct {
    uint8_t  palette, start_row, reserved[14];
    uint16_t colsb[16];
    uint8_t  rows[16];
} TileConfig;

AMX_TARGET void tn_q8_0_amx_begin(void) {
    TileConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.palette = 1;
    for (int i = 0; i < 2; i++) {
        cfg.rows[i] = 16;     cfg.colsb[i] = 64;       /* C: 16 x 16 int32 */
        cfg.rows[2 + i] = 16; cfg.colsb[2 + i] = 32;   /* A: 16 rows x 32 int8 */
        cfg.rows[4 + i] = 8;  cfg.colsb[4 + i] = 64;   /* B: 8 x (16 tokens x 4) */
    }
    _tile_loadconfig(&cfg);
}

AMX_TARGET void tn_q8_0_amx_end(void) {
    _tile_release();
}

/* The 16 rows' fp16 scales of block b: a 4-byte gather per row (scale plus
 * the first two weights, inside the block), truncated to the low half. */
AMX_TARGET static inline __m512 row_scales(const uint8_t *w, __m512i offs, int b) {
    __m512i v = _mm512_i32gather_epi32(offs, (const void *)(w + (size_t)b * BLK_BYTES), 1);
    return _mm512_cvtph_ps(_mm512_cvtepi32_epi16(v));
}

AMX_TARGET void tn_q8_0_amx_16x16(const uint8_t *w, size_t row_bytes, int nb, const void *group,
                                  int n_tok, float *out, size_t out_stride) {
    const int8_t *bp = (const int8_t *)group;
    const float *da = (const float *)(bp + (size_t)nb * B_BYTES);
    const uint8_t *wq = w + 2;
    const __m512i offs = _mm512_mullo_epi32(_mm512_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
                                                              12, 13, 14, 15),
                                            _mm512_set1_epi32((int)row_bytes));
    __m512 acc[16];
    for (int r = 0; r < 16; r++) acc[r] = _mm512_setzero_ps();
    int32_t c[2][16][16] __attribute__((aligned(64)));
    /* The tile intrinsics take literal register numbers. */
#define ISSUE0(B) do { _tile_zero(0); _tile_loadd(2, wq + (size_t)(B) * BLK_BYTES, row_bytes); \
                       _tile_loadd(4, bp + (size_t)(B) * B_BYTES, 64); _tile_dpbssd(0, 2, 4); } while (0)
#define ISSUE1(B) do { _tile_zero(1); _tile_loadd(3, wq + (size_t)(B) * BLK_BYTES, row_bytes); \
                       _tile_loadd(5, bp + (size_t)(B) * B_BYTES, 64); _tile_dpbssd(1, 3, 5); } while (0)
    ISSUE0(0);
    for (int b = 0; b < nb; b++) {
        const int cur = b & 1;
        if (cur == 0) { _tile_stored(0, c[0], 64); if (b + 1 < nb) ISSUE1(b + 1); }
        else          { _tile_stored(1, c[1], 64); if (b + 1 < nb) ISSUE0(b + 1); }
        const __m512 dat = _mm512_loadu_ps(da + (size_t)b * 16);
        float dw[16] __attribute__((aligned(64)));
        _mm512_store_ps(dw, row_scales(w, offs, b));
        for (int r = 0; r < 16; r++)
            acc[r] = _mm512_fmadd_ps(_mm512_mul_ps(_mm512_set1_ps(dw[r]), dat),
                                     _mm512_cvtepi32_ps(_mm512_load_si512(c[cur][r])), acc[r]);
    }
#undef ISSUE0
#undef ISSUE1
    /* acc[r] holds row r for the 16 tokens: write it transposed. */
    float o[16][16] __attribute__((aligned(64)));
    for (int r = 0; r < 16; r++) _mm512_store_ps(o[r], acc[r]);
    for (int t = 0; t < n_tok; t++)
        for (int r = 0; r < 16; r++) out[(size_t)t * out_stride + r] = o[r][t];
}

#else  /* no AMX in this build */

int tn_q8_0_amx_ok(void) { return 0; }
void tn_q8_0_amx_begin(void) {}
void tn_q8_0_amx_end(void) {}
void tn_q8_0_amx_16x16(const uint8_t *w, size_t row_bytes, int nb, const void *group,
                       int n_tok, float *out, size_t out_stride) {
    (void)w; (void)row_bytes; (void)nb; (void)group; (void)n_tok; (void)out; (void)out_stride;
}

#endif
