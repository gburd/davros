/*
 * tests/test_q6k_matmul.c — fused Q6_K kernel: AVX2 dot == scalar dot
 * (exact integer path), both match dequantise-then-dot through the existing
 * gguf_dequant_q6_k(), and batched == per-token.
 */
#include "test_harness.h"
#include "math/matmul_q6k.h"
#include "core/gguf_quant.h"
#include "math/simd_dispatch.h"
#include "math/q8_0_amx.h"
#include "threading/thread_pool.h"
#include "sampling/rng.h"
#include <stdint.h>
#if defined(__linux__)
#include <sys/resource.h>
#endif

static uint16_t f32_to_fp16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000, exp = (u >> 23) & 0xFF, mant = u & 0x7FFFFF;
    if (exp >= 143) return (uint16_t)(sign | 0x7BFF);
    if (exp <= 102) return (uint16_t)sign;
    return (uint16_t)(sign | ((exp - 112) << 10) | (mant >> 13));
}

static void make_block(uint8_t *blk, unsigned long long *r) {
    for (int i = 0; i < 192; i++) blk[i] = (uint8_t)(rng_float(r) * 256.0f);  /* ql + qh */
    for (int i = 0; i < 16; i++) blk[192 + i] = (uint8_t)(int8_t)((int)(rng_float(r) * 255.0f) - 127);
    uint16_t d = f32_to_fp16(0.001f + rng_float(r) * 0.01f);
    memcpy(blk + 208, &d, 2);
}

static void test_row_dot(void) {
    unsigned long long r; rng_seed(&r, 606);
    /* 17 blocks: past two RVV_CHUNKs of eight, whose float updates run per chunk. */
    for (int nb = 1; nb <= 17; nb += nb < 6 ? 1 : 11) {
        int n = nb * 256;
        uint8_t *row = (uint8_t *)malloc((size_t)nb * TN_Q6K_BYTES);
        for (int b = 0; b < nb; b++) make_block(row + (size_t)b * TN_Q6K_BYTES, &r);
        float *x = (float *)malloc((size_t)n * sizeof(float));
        for (int i = 0; i < n; i++) x[i] = rng_float(&r) * 4.0f - 2.0f;
        TnQ8KActBlock *acts = (TnQ8KActBlock *)malloc((size_t)nb * sizeof(TnQ8KActBlock));
        tn_quantize_q8k(acts, x, nb);

        float simd = tn_dot_q6k_row_q8k(row, acts, nb);
        float scal = tn_dot_q6k_row_q8k_scalar(row, acts, nb);
        TEST_ASSERT(simd == scal, "SIMD dot == scalar dot (same integer math)");

        /* Independent reference: dequantise weights and activations to F32. */
        float *wf = (float *)malloc((size_t)n * sizeof(float));
        gguf_dequant_q6_k(wf, row, (size_t)n);
        double ref = 0;
        for (int b = 0; b < nb; b++)
            for (int i = 0; i < 256; i++)
                ref += (double)wf[b * 256 + i] * (double)acts[b].qs[i] * acts[b].d;
        TEST_ASSERT(fabs(scal - ref) <= 1e-3 * (1.0 + fabs(ref)), "matches dequantise-then-dot");
        free(row); free(x); free(acts); free(wf);
    }
}

/* Batched == per-token, bit for bit. The second shape has 18 blocks (past
 * one 16-block run of the NEON lane tile), 9 tokens (a tail past the
 * 4-token lane groups) and rows that are not a multiple of the tile. */
static void check_batched(int nb, int d, int nt, unsigned long long seed) {
    unsigned long long r; rng_seed(&r, seed);
    int n = nb * 256;
    uint8_t *w = (uint8_t *)malloc((size_t)d * nb * TN_Q6K_BYTES);
    for (int i = 0; i < d * nb; i++) make_block(w + (size_t)i * TN_Q6K_BYTES, &r);
    float *x = (float *)malloc((size_t)nt * n * sizeof(float));
    for (int i = 0; i < nt * n; i++) x[i] = rng_float(&r) - 0.5f;
    float *seq = (float *)malloc((size_t)nt * d * sizeof(float));
    float *bat = (float *)malloc((size_t)nt * d * sizeof(float));
    ThreadPool *tp = threadpool_create(3);
    for (int t = 0; t < nt; t++) parallel_matmul_q6k(seq + (size_t)t * d, x + (size_t)t * n, w, n, d, tp);
    parallel_matmul_q6k_tokens(bat, x, w, n, d, nt, tp);
    TEST_ASSERT(memcmp(seq, bat, (size_t)nt * d * sizeof(float)) == 0, "batched == per-token");
    threadpool_destroy(tp);
    free(w); free(x); free(seq); free(bat);
}

#if defined(__linux__)
/* Without ASan's fake stack, as test_q4k_batch_tokens.c says why. */
const char *__asan_default_options(void);
const char *__asan_default_options(void) { return "detect_stack_use_after_return=0"; }

/* Like test_q4k_batch_tokens.c's test_tokens_scratch_kept(): the Q8K
 * activations of a 512-token call stay in a per-thread buffer, so the third
 * call of one shape faults in no new scratch. */
static void test_tokens_scratch_kept(void) {
    const int nb = 8, n = nb * 256, d = 8, nt = 512;
    unsigned long long r; rng_seed(&r, 4343);
    uint8_t *w = (uint8_t *)malloc((size_t)d * nb * TN_Q6K_BYTES);
    for (int i = 0; i < d * nb; i++) make_block(w + (size_t)i * TN_Q6K_BYTES, &r);
    float *x = (float *)malloc((size_t)nt * n * sizeof(float));
    for (int i = 0; i < nt * n; i++) x[i] = rng_float(&r) - 0.5f;
    float *out = (float *)malloc((size_t)nt * d * sizeof(float));
    struct rusage r0, r1;
    parallel_matmul_q6k_tokens(out, x, w, n, d, nt, NULL);
    parallel_matmul_q6k_tokens(out, x, w, n, d, nt, NULL);
    getrusage(RUSAGE_SELF, &r0);
    parallel_matmul_q6k_tokens(out, x, w, n, d, nt, NULL);
    getrusage(RUSAGE_SELF, &r1);
    const long took = r1.ru_minflt - r0.ru_minflt;
    printf("    third call: %ld minor faults\n", took);
    TEST_ASSERT(took < 32, "Q6_K token GEMM: a repeat call faults in no new scratch");
    free(w); free(x); free(out);
}
#endif

static void test_batched_tokens(void) {
    check_batched(3, 11, 4, 707);
    check_batched(18, 10, 9, 808);
    /* On an AMX CPU from 16 tokens the GEMM runs 16-row units on the tile
     * unit (q6k_amx.h): 40 rows are two units and 8 rows past them, 37
     * tokens two tile groups and a tail of 5. */
    printf("    AMX tiles: %s\n", tn_q8_0_amx_ok() ? "yes" : "no");
    {
        /* Without AMX these shapes run the AVX2/VNNI (or NEON) kernels: an
         * AMX regression shows only on an AMX CPU, where DAVROS_REQUIRE_AMX=1
         * makes sure the tiles really ran. */
        const char *req = getenv("DAVROS_REQUIRE_AMX");
        TEST_ASSERT(tn_q8_0_amx_ok() || !req || strcmp(req, "1") != 0,
                    "DAVROS_REQUIRE_AMX=1: the AMX tiles are in use");
    }
    check_batched(3, 40, 37, 909);
    check_batched(2, 32, 16, 1010);
}

int main(void) {
    tn_simd_init();
    printf("=== Fused Q6_K matmul Tests ===\n");
    RUN_TEST(test_row_dot);
    RUN_TEST(test_batched_tokens);
#if defined(__linux__)
    RUN_TEST(test_tokens_scratch_kept);
#endif
    TEST_SUMMARY();
}
