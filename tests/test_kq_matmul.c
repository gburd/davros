/*
 * tests/test_kq_matmul.c: the Q5_K, Q3_K and Q2_K x Q8K row dots
 * (math/matmul_kq.c, 2026-11-20) against dequantize-then-dot through
 * core/gguf_quant.c's dequantizers, with the activation taken as its Q8K
 * values, so the only difference left is float rounding.  The tokens GEMM
 * equals the row dot bit for bit.
 */
#include "test_harness.h"
#include "math/matmul_kq.h"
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
    default:             memcpy(blk + 80, &d, 2); memcpy(blk + 82, &m, 2); break;
    }
}

static size_t type_bytes(int type) {
    return type == GGUF_TYPE_Q5_K ? TN_Q5K_BYTES : type == GGUF_TYPE_Q3_K ? TN_Q3K_BYTES
         : type == GGUF_TYPE_IQ4_XS ? TN_IQ4XS_BYTES : TN_Q2K_BYTES;
}

static float row_dot(int type, const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    switch (type) {
    case GGUF_TYPE_Q5_K: return tn_dot_q5k_row_q8k(row, a, nb);
    case GGUF_TYPE_Q3_K: return tn_dot_q3k_row_q8k(row, a, nb);
    case GGUF_TYPE_IQ4_XS: return tn_dot_iq4xs_row_q8k(row, a, nb);
    default:             return tn_dot_q2k_row_q8k(row, a, nb);
    }
}

static void dequant(int type, float *out, const uint8_t *row, size_t n) {
    switch (type) {
    case GGUF_TYPE_Q5_K: gguf_dequant_q5_k(out, row, n); break;
    case GGUF_TYPE_Q3_K: gguf_dequant_q3_k(out, row, n); break;
    case GGUF_TYPE_IQ4_XS: gguf_dequant_iq4_xs(out, row, n); break;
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
}

/* IQ4_XS (2026-12-02): the row dot equals its definition bit for bit, the
 * exact int32 block sum of (6-bit scale - 32) * kvalues_iq4nl[index] *
 * activation, then dot += da * dw * (float)isum per block, so every ISA's
 * form gives these bits. */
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
            want += acts[b].d * tn_f16_to_f32(dh) * (float)isum;
        }
        const float got = tn_dot_iq4xs_row_q8k(row, acts, nb);
        if (memcmp(&got, &want, sizeof(got)) != 0) {
            printf("    trial %d: %.9g, definition %.9g\n", trial, got, want);
            ok = 0;
        }
    }
    TEST_ASSERT(ok, "IQ4_XS row dot == its definition, bit for bit");
}

static void test_tokens_equal_row_dot(void) {
    static const int types[] = { GGUF_TYPE_Q5_K, GGUF_TYPE_Q3_K, GGUF_TYPE_Q2_K, GGUF_TYPE_IQ4_XS };
    ThreadPool *tp = threadpool_create(3);
    int ok = 1;
    for (size_t ti = 0; ti < sizeof types / sizeof *types; ti++) {
        unsigned long long r; rng_seed(&r, 77);
        const int type = types[ti], nb = 2, n = nb * 256, d = 7, nt = 5;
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

#if TN_ARCH_RISCV
/* matmul_kq.c's scalar block sums, restated: the RVV block dots
 * (matmul_rvv.c) must return exactly these integers. */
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
    RUN_TEST(test_iq4xs_row_dot_bits);
    RUN_TEST(test_tokens_equal_row_dot);
    TEST_SUMMARY();
}
