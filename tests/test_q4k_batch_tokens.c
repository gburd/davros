/*
 * tests/test_q4k_batch_tokens.c — Phase 18-B: batched Q4_K, Q4_K-x8 and F32
 * matmuls over n_tokens activations are bit-identical to per-token calls.
 */
#include "test_harness.h"
#include "math/q4k_amx.h"
#include "math/matmul_q4k.h"
#include "math/matmul_q4k_x8.h"
#include "math/batched_matmul.h"
#include "math/q8_0_amx.h"
#include "math/parallel_matmul.h"
#include "math/simd_dispatch.h"
#include "threading/thread_pool.h"
#include "sampling/rng.h"
#include <stdint.h>
#if defined(__linux__)
#include <sys/resource.h>
#endif

#define Q4K_BYTES 144

static uint16_t f32_to_fp16(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000, exp = (u >> 23) & 0xFF, mant = u & 0x7FFFFF;
    if (exp >= 143) return (uint16_t)(sign | 0x7BFF);
    if (exp <= 102) return (uint16_t)sign;
    return (uint16_t)(sign | ((exp - 112) << 10) | (mant >> 13));
}

/* Valid Q4_K block: small positive d/dmin, arbitrary 6-bit scales and nibbles. */
static void make_block(uint8_t *blk, unsigned long long *r) {
    uint16_t d = f32_to_fp16(0.01f + rng_float(r) * 0.05f);
    uint16_t dm = f32_to_fp16(0.002f + rng_float(r) * 0.01f);
    memcpy(blk, &d, 2); memcpy(blk + 2, &dm, 2);
    for (int i = 4; i < Q4K_BYTES; i++) blk[i] = (uint8_t)(rng_float(r) * 256.0f);
}

static void check(int n_blocks, int d, int n_tokens, ThreadPool *tp) {
    unsigned long long r; rng_seed(&r, (unsigned long long)(n_blocks * 977 + d * 31 + n_tokens));
    int n = n_blocks * 256;
    size_t row_bytes = (size_t)n_blocks * Q4K_BYTES;
    uint8_t *w = (uint8_t *)malloc((size_t)d * row_bytes);
    for (int i = 0; i < d * n_blocks; i++) make_block(w + (size_t)i * Q4K_BYTES, &r);
    float *x = (float *)malloc((size_t)n_tokens * n * sizeof(float));
    for (int i = 0; i < n_tokens * n; i++) x[i] = rng_float(&r) * 2.0f - 1.0f;
    /* An all-zero block (activation scale 0, which the dots skip). */
    if (n_tokens > 1 && n_blocks > 1) memset(x + (size_t)n + 256, 0, 256 * sizeof(float));
    float *seq = (float *)malloc((size_t)n_tokens * d * sizeof(float));
    float *bat = (float *)malloc((size_t)n_tokens * d * sizeof(float));

    for (int t = 0; t < n_tokens; t++)
        parallel_matmul_q4k(seq + (size_t)t * d, x + (size_t)t * n, w, n, d, tp);
    parallel_matmul_q4k_tokens(bat, x, w, n, d, n_tokens, tp);
    TEST_ASSERT(memcmp(seq, bat, (size_t)n_tokens * d * sizeof(float)) == 0,
                "Q4_K batched == per-token (bit-identical)");

    if (d % 8 == 0) {
        TnQ4KX8Block *rp = (TnQ4KX8Block *)malloc((size_t)(d / 8) * n_blocks * sizeof(TnQ4KX8Block));
        for (int g = 0; g < d / 8; g++) {
            const uint8_t *rows[8];
            for (int k = 0; k < 8; k++) rows[k] = w + (size_t)(g * 8 + k) * row_bytes;
            tn_q4k_repack_x8(rp + (size_t)g * n_blocks, rows, n_blocks);
        }
        TnQ8KActBlock *acts = (TnQ8KActBlock *)malloc((size_t)n_tokens * n_blocks * sizeof(TnQ8KActBlock));
        for (int t = 0; t < n_tokens; t++) {
            tn_quantize_q8k(acts + (size_t)t * n_blocks, x + (size_t)t * n, n_blocks);
            parallel_matmul_q4k_x8_preq(seq + (size_t)t * d, acts + (size_t)t * n_blocks, rp, n_blocks, d, tp);
        }
        parallel_matmul_q4k_x8_tokens_preq(bat, acts, rp, n_blocks, d, n_tokens, tp);
        TEST_ASSERT(memcmp(seq, bat, (size_t)n_tokens * d * sizeof(float)) == 0,
                    "Q4_K x8 batched == per-token (bit-identical)");
        free(rp); free(acts);
    }
    free(w); free(x); free(seq); free(bat);
}

#if defined(__linux__)
/* ASan's fake stack (detect_stack_use_after_return, on by default in the
 * runtime make test links) gives each call of a function with addressable
 * locals the next frame of a per-thread region, so a GEMM's many small
 * calls fault in new fake-stack pages call after call: 44-57 on the third
 * call of test_tokens_scratch_kept's Q6_K shape on meh's scalar kernels,
 * 0 with it off. make test runs the tests only under ASan, and the check
 * counts scratch pages, so these binaries run without it. */
const char *__asan_default_options(void);
const char *__asan_default_options(void) { return "detect_stack_use_after_return=0"; }

/* Minor page faults this process has taken so far. */
static long minor_faults(void) {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_minflt;
}

/* A prompt step's Q8K activations (here 512 tokens x 8 blocks, 1.2 MB) stay
 * in a per-thread buffer between calls: freed and allocated again, a large
 * buffer is a fresh mapping each time (under make test's ASan always, under
 * glibc when the frees trim the heap), and every call faulted it in again
 * (2.3 M minor faults a 512-row Qwen3-Coder pass on 48 threads). The third
 * call of one shape must take almost no new pages. */
static void test_tokens_scratch_kept(void) {
    const int n_blocks = 8, n = n_blocks * 256, d = 8, n_tokens = 512;
    unsigned long long r; rng_seed(&r, 4242);
    uint8_t *w = (uint8_t *)malloc((size_t)d * n_blocks * Q4K_BYTES);
    for (int i = 0; i < d * n_blocks; i++) make_block(w + (size_t)i * Q4K_BYTES, &r);
    float *x = (float *)malloc((size_t)n_tokens * n * sizeof(float));
    for (int i = 0; i < n_tokens * n; i++) x[i] = rng_float(&r) * 2.0f - 1.0f;
    float *out = (float *)malloc((size_t)n_tokens * d * sizeof(float));
    parallel_matmul_q4k_tokens(out, x, w, n, d, n_tokens, NULL);
    parallel_matmul_q4k_tokens(out, x, w, n, d, n_tokens, NULL);
    const long f0 = minor_faults();
    parallel_matmul_q4k_tokens(out, x, w, n, d, n_tokens, NULL);
    const long took = minor_faults() - f0;
    printf("    third call: %ld minor faults\n", took);
    TEST_ASSERT(took < 32, "Q4_K token GEMM: a repeat call faults in no new scratch");
    free(w); free(x); free(out);
}
#endif

static void test_f32_batch(void) {
    ThreadPool *tp = threadpool_create(3);
    unsigned long long r; rng_seed(&r, 4242);
    int n = 300, d = 37, nt = 5;
    float *w = (float *)malloc((size_t)n * d * sizeof(float));
    float *x = (float *)malloc((size_t)nt * n * sizeof(float));
    float *seq = (float *)malloc((size_t)nt * d * sizeof(float));
    float *bat = (float *)malloc((size_t)nt * d * sizeof(float));
    for (int i = 0; i < n * d; i++) w[i] = rng_float(&r) - 0.5f;
    for (int i = 0; i < nt * n; i++) x[i] = rng_float(&r) - 0.5f;
    for (int t = 0; t < nt; t++) parallel_matmul_float32(seq + (size_t)t * d, x + (size_t)t * n, w, n, d, tp);
    tn_matmul_f32_batch(bat, x, w, n, d, nt, tp);
    TEST_ASSERT(memcmp(seq, bat, (size_t)nt * d * sizeof(float)) == 0, "F32 batched == per-token (bit-identical)");
    free(w); free(x); free(seq); free(bat);
    threadpool_destroy(tp);
}

static void test_shapes(void) {
    ThreadPool *tp = threadpool_create(3);
    check(1, 8, 1, NULL);
    check(2, 16, 5, NULL);
    check(3, 24, 4, tp);
    check(4, 13, 6, tp);   /* d not a multiple of 8: plain Q4_K only */
    check(18, 12, 9, tp);  /* blocks past one run of the NEON lane tile */
    /* On an AMX CPU the x8 kernel runs 16-token groups on the tile unit
     * from 16 tokens (q4k_amx.h): 40 rows are two 16-row units and one
     * group of 8, 37 tokens two tile groups and a tail of 5. */
    printf("    AMX tiles: %s\n", tn_q8_0_amx_ok() ? "yes" : "no");
    {
        /* Without AMX these shapes run the AVX2/VNNI (or NEON) kernels: an
         * AMX regression shows only on an AMX CPU, where DAVROS_REQUIRE_AMX=1
         * makes sure the tiles really ran. */
        const char *req = getenv("DAVROS_REQUIRE_AMX");
        TEST_ASSERT(tn_q8_0_amx_ok() || !req || strcmp(req, "1") != 0,
                    "DAVROS_REQUIRE_AMX=1: the AMX tiles are in use");
    }
    check(3, 40, 37, tp);
    check(2, 32, 16, NULL);
    /* The AVX-512 VNNI unit (q4k_amx.h) takes the AMX unit's tail of 5
     * above, and with DAVROS_AMX=0 every shape from 4 tokens: 4 (its
     * minimum), 21 (a group of 16 and one of 5) and 3 (the AVX2 kernel). */
    printf("    AVX-512 VNNI unit: %s\n", tn_q4k_vnni_unit_ok() ? "yes" : "no");
    check(2, 32, 4, tp);
    check(3, 48, 21, NULL);
    check(2, 16, 3, NULL);
    /* Where AMX and the AVX-512 VNNI unit do not run (an AVX-VNNI client
     * CPU, or DAVROS_AMX=0 DAVROS_Q4K_VNNI=0), every shape above runs the
     * AVX-VNNI form of the multi-token GEMM against the AVX2 GEMV per
     * token; DAVROS_REQUIRE_AVXVNNI=1 makes sure it really ran. */
    printf("    AVX-VNNI multi-token form: %s\n", tn_q4k_x8_vnni_ok() ? "yes" : "no");
    {
        const char *req = getenv("DAVROS_REQUIRE_AVXVNNI");
        TEST_ASSERT(tn_q4k_x8_vnni_ok() || !req || strcmp(req, "1") != 0,
                    "DAVROS_REQUIRE_AVXVNNI=1: the AVX-VNNI form is in use");
    }
    threadpool_destroy(tp);
}

int main(void) {
    tn_simd_init();
    printf("=== Q4_K batched-over-tokens (Phase 18-B) Tests ===\n");
    RUN_TEST(test_shapes);
    RUN_TEST(test_f32_batch);
#if defined(__linux__)
    RUN_TEST(test_tokens_scratch_kept);
#endif
    TEST_SUMMARY();
}
