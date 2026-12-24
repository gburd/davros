/*
 * tests/test_kq_matmul.c: the Q5_K, Q3_K and Q2_K x Q8K row dots
 * (math/matmul_kq.c, 2026-11-20) against dequantize-then-dot through
 * core/gguf_quant.c's dequantizers, with the activation taken as its Q8K
 * values, so the only difference left is float rounding.  The tokens GEMM
 * equals the row dot bit for bit.
 */
#include "test_harness.h"
#include "math/matmul_kq.h"
#include "math/matmul_iq23.h"
#include "math/matmul_iq2xxs.h"
#include "math/matmul_rvv.h"
#include "math/cpu_features.h"
#include "core/f16.h"
#include "core/gguf_quant.h"
#include "core/f16.h"
#include "core/gguf_reader.h"
#include "threading/thread_pool.h"
#include "sampling/rng.h"
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static uint16_t f32_to_fp16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000, exp = (u >> 23) & 0xFF, mant = u & 0x7FFFFF;
    if (exp >= 143) return (uint16_t)(sign | 0x7BFF);
    if (exp <= 102) return (uint16_t)sign;
    return (uint16_t)(sign | ((exp - 112) << 10) | (mant >> 13));
}

/* A block of random bytes with sane f16 scales at the type's offsets. */
static void make_block(int type, uint8_t *blk, size_t bytes, unsigned long long *r) {
    for (size_t i = 0; i < bytes; i++) blk[i] = (uint8_t)(rng_float(r) * 256.0f);
    uint16_t d = f32_to_fp16(0.002f + rng_float(r) * 0.02f);
    uint16_t m = f32_to_fp16(0.001f + rng_float(r) * 0.01f);
    switch (type) {
    case GGUF_TYPE_Q5_K: memcpy(blk, &d, 2); memcpy(blk + 2, &m, 2); break;
    case GGUF_TYPE_Q3_K: memcpy(blk + 108, &d, 2); break;
    case GGUF_TYPE_IQ4_XS: memcpy(blk, &d, 2); break;
    case GGUF_TYPE_IQ2_XS: case GGUF_TYPE_IQ2_S: case GGUF_TYPE_IQ3_XXS: case GGUF_TYPE_IQ3_S:
    case GGUF_TYPE_IQ2_XXS: case GGUF_TYPE_IQ1_S:
        memcpy(blk, &d, 2);
        break;
    case GGUF_TYPE_IQ1_M: {   /* d sits in the top nibbles of the four scale u16s */
        uint16_t sc[4];
        memcpy(sc, blk + 48, 8);
        for (int k = 0; k < 4; k++)
            sc[k] = (uint16_t)((sc[k] & 0x0FFFu) | (((d >> (4 * k)) & 0xFu) << 12));
        memcpy(blk + 48, sc, 8);
        break;
    }
    default:             memcpy(blk + 80, &d, 2); memcpy(blk + 82, &m, 2); break;
    }
}

static size_t type_bytes(int type) {
    switch (type) {
    case GGUF_TYPE_Q5_K: return TN_Q5K_BYTES;
    case GGUF_TYPE_Q3_K: return TN_Q3K_BYTES;
    case GGUF_TYPE_IQ4_XS: return TN_IQ4XS_BYTES;
    case GGUF_TYPE_IQ2_XS: return TN_IQ2XS_BYTES;
    case GGUF_TYPE_IQ2_S: return TN_IQ2S_BYTES;
    case GGUF_TYPE_IQ3_XXS: return TN_IQ3XXS_BYTES;
    case GGUF_TYPE_IQ3_S: return TN_IQ3S_BYTES;
    case GGUF_TYPE_IQ1_M: return TN_IQ1M_BYTES;
    case GGUF_TYPE_IQ2_XXS: return TN_IQ2XXS_BYTES;
    case GGUF_TYPE_IQ1_S: return TN_IQ1S_BYTES;
    default: return TN_Q2K_BYTES;
    }
}

static float row_dot(int type, const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    switch (type) {
    case GGUF_TYPE_Q5_K: return tn_dot_q5k_row_q8k(row, a, nb);
    case GGUF_TYPE_Q3_K: return tn_dot_q3k_row_q8k(row, a, nb);
    case GGUF_TYPE_IQ4_XS: return tn_dot_iq4xs_row_q8k(row, a, nb);
    case GGUF_TYPE_IQ2_XS: return tn_dot_iq2xs_q8k(row, a, nb);
    case GGUF_TYPE_IQ2_S: return tn_dot_iq2s_q8k(row, a, nb);
    case GGUF_TYPE_IQ3_XXS: return tn_dot_iq3xxs_q8k(row, a, nb);
    case GGUF_TYPE_IQ3_S: return tn_dot_iq3s_q8k(row, a, nb);
    case GGUF_TYPE_IQ1_M: return tn_dot_iq1m_q8k(row, a, nb);
    case GGUF_TYPE_IQ2_XXS: case GGUF_TYPE_IQ1_S: return tn_dot_iq23_q8k(type, row, a, nb);
    default:             return tn_dot_q2k_row_q8k(row, a, nb);
    }
}

static void dequant(int type, float *out, const uint8_t *row, size_t n) {
    switch (type) {
    case GGUF_TYPE_Q5_K: gguf_dequant_q5_k(out, row, n); break;
    case GGUF_TYPE_Q3_K: gguf_dequant_q3_k(out, row, n); break;
    case GGUF_TYPE_IQ4_XS: gguf_dequant_iq4_xs(out, row, n); break;
    case GGUF_TYPE_IQ2_XS: gguf_dequant_iq2_xs(out, row, n); break;
    case GGUF_TYPE_IQ2_S: gguf_dequant_iq2_s(out, row, n); break;
    case GGUF_TYPE_IQ3_XXS: gguf_dequant_iq3_xxs(out, row, n); break;
    case GGUF_TYPE_IQ3_S: gguf_dequant_iq3_s(out, row, n); break;
    case GGUF_TYPE_IQ1_M: gguf_dequant_iq1_m(out, row, n); break;
    case GGUF_TYPE_IQ2_XXS: gguf_dequant_iq2_xxs(out, row, n); break;
    case GGUF_TYPE_IQ1_S: gguf_dequant_iq1_s(out, row, n); break;
    default:             gguf_dequant_q2_k(out, row, n); break;
    }
}

static int check_type(int type) {
    unsigned long long r; rng_seed(&r, 900 + (unsigned)type);
    const size_t bb = type_bytes(type);
    int ok = 1;
    for (int nb = 1; nb <= 4; nb++) {
        const int n = nb * 256;
        uint8_t *row = (uint8_t *)malloc((size_t)nb * bb);
        for (int b = 0; b < nb; b++) make_block(type, row + (size_t)b * bb, bb, &r);
        float *x = (float *)malloc((size_t)n * sizeof(float));
        float *wf = (float *)malloc((size_t)n * sizeof(float));
        for (int i = 0; i < n; i++) x[i] = rng_float(&r) * 4.0f - 2.0f;
        TnQ8KActBlock *acts = (TnQ8KActBlock *)malloc((size_t)nb * sizeof(TnQ8KActBlock));
        tn_quantize_q8k(acts, x, nb);
        dequant(type, wf, row, (size_t)n);
        double ref = 0.0;
        for (int i = 0; i < n; i++) ref += (double)wf[i] * acts[i / 256].d * acts[i / 256].qs[i % 256];
        const float got = row_dot(type, row, acts, nb);
        if (fabs((double)got - ref) > 1e-3 * (1.0 + fabs(ref))) {
            printf("    type %d nb %d: %.7g vs reference %.7g\n", type, nb, got, ref);
            ok = 0;
        }
        free(row); free(x); free(wf); free(acts);
    }
    return ok;
}

static void test_row_dots_match_dequant(void) {
    TEST_ASSERT(check_type(GGUF_TYPE_Q5_K), "Q5_K row dot == dequantize-then-dot");
    TEST_ASSERT(check_type(GGUF_TYPE_Q3_K), "Q3_K row dot == dequantize-then-dot");
    TEST_ASSERT(check_type(GGUF_TYPE_Q2_K), "Q2_K row dot == dequantize-then-dot");
    TEST_ASSERT(check_type(GGUF_TYPE_IQ4_XS), "IQ4_XS row dot == dequantize-then-dot");
    TEST_ASSERT(check_type(GGUF_TYPE_IQ2_XS), "IQ2_XS row dot == dequantize-then-dot");
    TEST_ASSERT(check_type(GGUF_TYPE_IQ2_S), "IQ2_S row dot == dequantize-then-dot");
    TEST_ASSERT(check_type(GGUF_TYPE_IQ3_XXS), "IQ3_XXS row dot == dequantize-then-dot");
    TEST_ASSERT(check_type(GGUF_TYPE_IQ3_S), "IQ3_S row dot == dequantize-then-dot");
    TEST_ASSERT(check_type(GGUF_TYPE_IQ1_M), "IQ1_M row dot == dequantize-then-dot");
    TEST_ASSERT(check_type(GGUF_TYPE_IQ2_XXS), "IQ2_XXS row dot == dequantize-then-dot");
    TEST_ASSERT(check_type(GGUF_TYPE_IQ1_S), "IQ1_S row dot == dequantize-then-dot");
}

/* IQ4_XS (2026-12-02): the row dot equals its definition bit for bit, the
 * exact int32 block sum of (6-bit scale - 32) * kvalues_iq4nl[index] *
 * activation, then dot += (dw * da) * (float)isum per block (unfused), so
 * every ISA's form gives these bits. */
static void test_iq4xs_row_dot_bits(void) {
    static const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                                   1,    13,   25,  38,  53,  69,  89,  113 };
    unsigned long long r; rng_seed(&r, 4242);
    int ok = 1;
    for (int trial = 0; trial < 20 && ok; trial++) {
        const int nb = 1 + trial % 4, n = nb * 256;
        uint8_t row[4 * TN_IQ4XS_BYTES];
        for (int b = 0; b < nb; b++) make_block(GGUF_TYPE_IQ4_XS, row + b * TN_IQ4XS_BYTES,
                                                TN_IQ4XS_BYTES, &r);
        float x[4 * 256];
        for (int i = 0; i < n; i++) x[i] = rng_float(&r) * 4.0f - 2.0f;
        TnQ8KActBlock acts[4];
        tn_quantize_q8k(acts, x, nb);
        float want = 0.0f;
        for (int b = 0; b < nb; b++) {
            const uint8_t *blk = row + b * TN_IQ4XS_BYTES;
            uint16_t h, dh;
            memcpy(&dh, blk, 2);
            memcpy(&h, blk + 2, 2);
            int32_t isum = 0;
            for (int ib = 0; ib < 8; ib++) {
                const int ls = (((blk[4 + ib / 2] >> (4 * (ib % 2))) & 15) |
                                (((h >> (2 * ib)) & 3) << 4)) - 32;
                int32_t s = 0;
                for (int j = 0; j < 16; j++) {
                    const uint8_t q = blk[8 + 16 * ib + j];
                    const int8_t *aq = acts[b].qs + 32 * ib;
                    s += kv[q & 15] * aq[j] + kv[q >> 4] * aq[j + 16];
                }
                isum += ls * s;
            }
            /* The product, then the add, never fused (a row dot's fixed float step). */
            const float prod = (tn_f16_to_f32(dh) * acts[b].d) * (float)isum;
            want += prod;
        }
        const float got = tn_dot_iq4xs_row_q8k(row, acts, nb);
        if (memcmp(&got, &want, sizeof(got)) != 0) {
            printf("    trial %d: %.9g, definition %.9g\n", trial, got, want);
            ok = 0;
        }
    }
    TEST_ASSERT(ok, "IQ4_XS row dot == its definition, bit for bit");
}

/* Row 5-95 part 2: the SIMD row dots of the matmul_iq23.h types give the plain C path's bits
 * (the same exact integers, the same float steps). */
static void test_iq23_simd_equals_scalar(void) {
    static const int types[] = { GGUF_TYPE_IQ2_XS, GGUF_TYPE_IQ2_S, GGUF_TYPE_IQ3_XXS,
                                 GGUF_TYPE_IQ3_S, GGUF_TYPE_IQ1_M, GGUF_TYPE_IQ2_XXS,
                                 GGUF_TYPE_IQ1_S };
    int ok = 1;
    for (size_t ti = 0; ti < sizeof types / sizeof *types; ti++) {
        unsigned long long r; rng_seed(&r, 313 + (unsigned)ti);
        const int type = types[ti], nb = 3;
        const size_t bb = type_bytes(type);
        uint8_t row[3 * 110];
        for (int b = 0; b < nb; b++) make_block(type, row + (size_t)b * bb, bb, &r);
        float x[3 * 256];
        for (int i = 0; i < nb * 256; i++) x[i] = rng_float(&r) * 6.0f - 3.0f;
        TnQ8KActBlock acts[3];
        tn_quantize_q8k(acts, x, nb);
        const float want = tn_dot_iq23_q8k_scalar(type, row, acts, nb);
        const float got = row_dot(type, row, acts, nb);
        if (memcmp(&want, &got, sizeof(float)) != 0) {
            printf("    type %d: %.9g vs scalar %.9g\n", type, got, want);
            ok = 0;
        }
    }
    TEST_ASSERT(ok, "IQ2_XXS/IQ2_XS/IQ2_S/IQ3_XXS/IQ3_S/IQ1_S/IQ1_M SIMD row dot == scalar");
}

static void test_tokens_equal_row_dot(void) {
    static const int types[] = { GGUF_TYPE_Q5_K, GGUF_TYPE_Q3_K, GGUF_TYPE_Q2_K, GGUF_TYPE_IQ4_XS,
                                 GGUF_TYPE_IQ2_XS, GGUF_TYPE_IQ2_S, GGUF_TYPE_IQ3_XXS,
                                 GGUF_TYPE_IQ3_S, GGUF_TYPE_IQ1_M, GGUF_TYPE_IQ2_XXS,
                                 GGUF_TYPE_IQ1_S };
    ThreadPool *tp = threadpool_create(3);
    int ok = 1;
    /* Shapes: one unit with partial tiles; then several units (the IQ types' 16 rows) with
     * whole tiles, a partial last unit, and tokens past the last tile of 4. */
    static const int shapes[][2] = { { 7, 5 }, { 37, 9 }, { 33, 2 } };
    for (size_t si = 0; si < 3 * sizeof types / sizeof *types; si++) {
        const size_t ti = si % (sizeof types / sizeof *types);
        unsigned long long r; rng_seed(&r, 77 + (unsigned)si);
        const int type = types[ti], nb = 2, n = nb * 256;
        const int d = shapes[si / (sizeof types / sizeof *types)][0];
        const int nt = shapes[si / (sizeof types / sizeof *types)][1];
        const size_t bb = type_bytes(type);
        uint8_t *w = (uint8_t *)malloc((size_t)d * nb * bb);
        for (int i = 0; i < d * nb; i++) make_block(type, w + (size_t)i * bb, bb, &r);
        float *x = (float *)malloc((size_t)nt * n * sizeof(float));
        for (int i = 0; i < nt * n; i++) x[i] = rng_float(&r) - 0.5f;
        float *out = (float *)malloc((size_t)nt * d * sizeof(float));
        ok &= parallel_matmul_kq_tokens(out, x, w, type, n, d, nt, tp) == 0;
        TnQ8KActBlock acts[2];
        for (int t = 0; t < nt; t++) {
            tn_quantize_q8k(acts, x + (size_t)t * n, nb);
            for (int i = 0; i < d; i++) {
                const float want = row_dot(type, w + (size_t)i * nb * bb, acts, nb);
                ok &= memcmp(&want, &out[(size_t)t * d + i], sizeof(float)) == 0;
            }
        }
        free(w); free(x); free(out);
    }
    threadpool_destroy(tp);
    TEST_ASSERT(ok, "tokens GEMM == row dot, bit for bit");
    TEST_ASSERT(parallel_matmul_kq_tokens(NULL, NULL, NULL, GGUF_TYPE_Q4_K, 256, 1, 1, NULL) == -1,
                "unsupported type refused");
}

/* matmul_kq.c's scalar block sums, restated: the SIMD block sums (and the
 * RVV block dots, matmul_rvv.c) must return exactly these integers. */
static int32_t ref_q5k_block(const uint8_t *qh, const uint8_t *qs, const uint8_t *sc,
                             const int8_t *a) {
    int32_t sum = 0;
    for (int g = 0; g < 4; g++)
        for (int i = 0; i < 32; i++) {
            const int lo = (qs[32 * g + i] & 0x0F) | (((qh[i] >> (2 * g)) & 1) << 4);
            const int hi = (qs[32 * g + i] >> 4) | (((qh[i] >> (2 * g + 1)) & 1) << 4);
            sum += sc[2 * g] * lo * a[64 * g + i] + sc[2 * g + 1] * hi * a[64 * g + 32 + i];
        }
    return sum;
}

/* matmul_kq.c's scalar Q5_K row dot: the scales and mins decoded one at a
 * time, the two block sums, then the float expression block by block. */
static float ref_q5k_row(const uint8_t *row, const TnQ8KActBlock *acts, int nb) {
    float dot = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_Q5K_BYTES, *p = blk + 4;
        uint8_t sc[8], mn[8];
        for (int j = 0; j < 4; j++) {
            sc[j] = p[j] & 63;
            mn[j] = p[j + 4] & 63;
            sc[j + 4] = (uint8_t)((p[j + 8] & 0x0F) | ((p[j] >> 6) << 4));
            mn[j + 4] = (uint8_t)((p[j + 8] >> 4) | ((p[j + 4] >> 6) << 4));
        }
        int32_t mins = 0;
        for (int j = 0; j < 8; j++)
            mins += mn[j] * ((int32_t)acts[b].bsums[2 * j] + acts[b].bsums[2 * j + 1]);
        const int32_t idot = ref_q5k_block(blk + 16, blk + 48, sc, acts[b].qs);
        uint16_t d, dm;
        memcpy(&d, blk, 2);
        memcpy(&dm, blk + 2, 2);
        /* One rounding a step, as matmul_kq.c (built with -ffp-contract=off) takes them:
         * separate statements, which clang does not fuse into an FMA. */
        const float sd = tn_f16_to_f32(d) * (float)idot;
        const float sm = tn_f16_to_f32(dm) * (float)mins;
        const float blk_dot = acts[b].d * (sd - sm);
        dot += blk_dot;
    }
    return dot;
}

/* The Q5_K row dot equals the scalar one bit for bit (the same integer
 * sums, then the same float steps), over random blocks, every scale byte
 * at its extremes in turn (all 0, all 0xFF) and activations of +-127:
 * a scale or min taken from the wrong sub-block shows. */
static void test_q5k_row_dot_bits(void) {
    unsigned long long r; rng_seed(&r, 5150);
    enum { NB = 8 };
    uint8_t *row = (uint8_t *)malloc((size_t)NB * TN_Q5K_BYTES);
    TnQ8KActBlock *acts = (TnQ8KActBlock *)malloc(NB * sizeof(TnQ8KActBlock));
    float *x = (float *)malloc((size_t)NB * 256 * sizeof(float));
    int ok = 1;
    for (int it = 0; it < 300 && row && acts && x; it++) {
        const int nb = 1 + it % NB;
        for (int b = 0; b < nb; b++) {
            uint8_t *blk = row + (size_t)b * TN_Q5K_BYTES;
            make_block(GGUF_TYPE_Q5_K, blk, TN_Q5K_BYTES, &r);
            if (it % 3) memset(blk + 4, it % 3 == 1 ? 0x00 : 0xFF, 12);
        }
        for (int i = 0; i < nb * 256; i++)
            x[i] = it % 4 == 1 ? (i % 3 ? 3.0f : -3.0f) : rng_float(&r) * 4.0f - 2.0f;
        tn_quantize_q8k(acts, x, nb);
        const float got = tn_dot_q5k_row_q8k(row, acts, nb);
        const float want = ref_q5k_row(row, acts, nb);
        if (memcmp(&got, &want, sizeof got) != 0) {
            if (ok) printf("    Q5_K row %d (%d blocks): %.9g vs scalar %.9g\n", it, nb, got, want);
            ok = 0;
        }
    }
    free(row); free(acts); free(x);
    TEST_ASSERT(ok, "Q5_K row dot == scalar row dot, bit for bit");
}

#if TN_ARCH_RISCV

static int32_t ref_q2plane_block(const uint8_t *qs, const uint8_t *hm, const int *s,
                                 const int8_t *a) {
    int32_t sum = 0;
    for (int h = 0; h < 2; h++)
        for (int j = 0; j < 4; j++)
            for (int i = 0; i < 32; i++) {
                int u = (qs[32 * h + i] >> (2 * j)) & 3;
                if (hm) u |= ((hm[i] >> (4 * h + j)) & 1) << 2;
                sum += s[8 * h + 2 * j + i / 16] * u * a[128 * h + 32 * j + i];
            }
    return sum;
}

/* matmul_kq.c's scalar tn_dot_q3k_row_q8k: the scales decoded one at a
 * time, the codes as 0..7 and the -4 taken off as 4 * bsums. */
static float ref_q3k_row(const uint8_t *row, const TnQ8KActBlock *acts, int nb) {
    float dot = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * TN_Q3K_BYTES, *p = blk + 96;
        int s[16];
        int32_t bias = 0;
        for (int j = 0; j < 16; j++) {
            const int lo = j < 8 ? (p[j] & 0x0F) : (p[j - 8] >> 4);
            s[j] = (lo | (((p[8 + j % 4] >> (2 * (j / 4))) & 3) << 4)) - 32;
            bias += s[j] * acts[b].bsums[j];
        }
        const int32_t int_dot = ref_q2plane_block(blk + 32, blk, s, acts[b].qs) - 4 * bias;
        uint16_t h;
        memcpy(&h, blk + 108, 2);
        dot += tn_f16_to_f32(h) * acts[b].d * (float)int_dot;
    }
    return dot;
}

/* Random codes, scales at their extremes (63; -32 and 31) and activations
 * of +-127: every block sum equals the reference, and the Q3_K row dot
 * (which decodes its own scales) equals the scalar row dot bit for bit,
 * over rows longer than its 8-block chunk, with every scale byte at its
 * extremes in turn (all 0: every scale -32; all 0xFF: 31). */
static void test_rvv_block_dots(void) {
    if (!tn_cpu_use_rvv()) { printf("    no RVV: skipped\n"); return; }
    unsigned long long r; rng_seed(&r, 31337);
    int ok5 = 1, ok3 = 1, ok2 = 1;
    for (int it = 0; it < 200; it++) {
        uint8_t qh[32], qs[128], sc[8];
        int8_t a[256];
        int s[16];
        for (int i = 0; i < 32; i++) qh[i] = (uint8_t)(rng_float(&r) * 256.0f);
        for (int i = 0; i < 128; i++) qs[i] = (uint8_t)(rng_float(&r) * 256.0f);
        for (int i = 0; i < 8; i++) sc[i] = it % 2 ? 63 : (uint8_t)(rng_float(&r) * 64.0f);
        for (int i = 0; i < 16; i++)
            s[i] = it % 2 ? (i % 2 ? 31 : -32) : (int)(rng_float(&r) * 64.0f) - 32;
        for (int i = 0; i < 256; i++)
            a[i] = it % 4 == 1 ? (int8_t)(i % 3 ? 127 : -127)
                               : (int8_t)(rng_float(&r) * 255.0f - 127.0f);
        ok5 &= tn_rvv_q5k_block_dot(qh, qs, sc, a) == ref_q5k_block(qh, qs, sc, a);
        ok2 &= tn_rvv_q2k_block_dot(qs, s, a) == ref_q2plane_block(qs, NULL, s, a);
    }
    enum { NB3 = 11 };
    uint8_t *row = (uint8_t *)malloc((size_t)NB3 * TN_Q3K_BYTES);
    TnQ8KActBlock *acts = (TnQ8KActBlock *)malloc(NB3 * sizeof(TnQ8KActBlock));
    float *x = (float *)malloc((size_t)NB3 * 256 * sizeof(float));
    for (int it = 0; it < 60; it++) {
        for (int b = 0; b < NB3; b++) {
            uint8_t *blk = row + (size_t)b * TN_Q3K_BYTES;
            make_block(GGUF_TYPE_Q3_K, blk, TN_Q3K_BYTES, &r);
            if (it % 3) memset(blk + 96, it % 3 == 1 ? 0x00 : 0xFF, 12);
        }
        for (int i = 0; i < NB3 * 256; i++)
            x[i] = it % 4 == 1 ? (i % 3 ? 3.0f : -3.0f) : rng_float(&r) * 4.0f - 2.0f;
        tn_quantize_q8k(acts, x, NB3);
        const float got = tn_rvv_dot_q3k_q8k(row, acts, NB3);
        const float want = ref_q3k_row(row, acts, NB3);
        if (memcmp(&got, &want, sizeof got) != 0) {
            if (ok3) printf("    Q3_K row %d: RVV %.9g vs scalar %.9g\n", it, got, want);
            ok3 = 0;
        }
    }
    free(row); free(acts); free(x);
    TEST_ASSERT(ok5, "Q5_K RVV block dot == scalar integer sum");
    TEST_ASSERT(ok3, "Q3_K RVV row dot == scalar row dot, bit for bit");
    TEST_ASSERT(ok2, "Q2_K RVV block dot == scalar integer sum");
}
#endif

int main(void) {
#if TN_ARCH_RISCV
    RUN_TEST(test_rvv_block_dots);
#endif
    RUN_TEST(test_row_dots_match_dequant);
    RUN_TEST(test_q5k_row_dot_bits);
    RUN_TEST(test_iq4xs_row_dot_bits);
    RUN_TEST(test_iq23_simd_equals_scalar);
    RUN_TEST(test_tokens_equal_row_dot);
    TEST_SUMMARY();
}
