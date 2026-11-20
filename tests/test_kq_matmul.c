/*
 * tests/test_kq_matmul.c: the Q5_K, Q3_K and Q2_K x Q8K row dots
 * (math/matmul_kq.c, 2026-11-20) against dequantize-then-dot through
 * core/gguf_quant.c's dequantizers, with the activation taken as its Q8K
 * values, so the only difference left is float rounding.  The tokens GEMM
 * equals the row dot bit for bit.
 */
#include "test_harness.h"
#include "math/matmul_kq.h"
#include "core/gguf_quant.h"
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
    default:             memcpy(blk + 80, &d, 2); memcpy(blk + 82, &m, 2); break;
    }
}

static size_t type_bytes(int type) {
    return type == GGUF_TYPE_Q5_K ? TN_Q5K_BYTES : type == GGUF_TYPE_Q3_K ? TN_Q3K_BYTES
                                                                          : TN_Q2K_BYTES;
}

static float row_dot(int type, const uint8_t *row, const TnQ8KActBlock *a, int nb) {
    switch (type) {
    case GGUF_TYPE_Q5_K: return tn_dot_q5k_row_q8k(row, a, nb);
    case GGUF_TYPE_Q3_K: return tn_dot_q3k_row_q8k(row, a, nb);
    default:             return tn_dot_q2k_row_q8k(row, a, nb);
    }
}

static void dequant(int type, float *out, const uint8_t *row, size_t n) {
    switch (type) {
    case GGUF_TYPE_Q5_K: gguf_dequant_q5_k(out, row, n); break;
    case GGUF_TYPE_Q3_K: gguf_dequant_q3_k(out, row, n); break;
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
}

static void test_tokens_equal_row_dot(void) {
    static const int types[] = { GGUF_TYPE_Q5_K, GGUF_TYPE_Q3_K, GGUF_TYPE_Q2_K };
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

int main(void) {
    RUN_TEST(test_row_dots_match_dequant);
    RUN_TEST(test_tokens_equal_row_dot);
    TEST_SUMMARY();
}
