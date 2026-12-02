/*
 * test_q8_0_r16.c: the 16-row interleaved Q8_0 form (backend/q8_0_r16.h,
 * math/q8_0_r16.h, 2026-12-01).
 *
 * The pack and unpack give back the GGUF rows byte for byte. Where the CPU
 * runs the R16 kernels (AVX-512 VNNI), every R16 result has the bits of
 * parallel_matmul_q8a on the GGUF rows: the GEMV, the multi-matrix GEMV
 * with matrices of different heights, and the GEMM at token counts below,
 * at and past the 4-token tile and the 16-token AMX tile, with and without
 * a pool. Weight bytes of -128 and +127 (the ends of the w + 128 offset)
 * and activations with zeros are mixed in. The F32-activation form has
 * parallel_matmul_q8_0's bits on any host.
 *
 * DAVROS_REQUIRE_R16=1 fails the test where the kernels do not run, and
 * DAVROS_REQUIRE_AMX=1 where the AMX tiles do not, so a c7i run cannot
 * pass by skipping them.
 */
#include "test_harness.h"
#include "backend/q8_0_r16.h"
#include "core/gguf_reader.h"
#include "math/matmul_q8_0.h"
#include "math/q8_0_act.h"
#include "math/q8_0_amx.h"
#include "math/q8_0_r16.h"
#include "math/simd_dispatch.h"
#include "threading/thread_pool.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static unsigned g_seed = 4242;
static unsigned rnd(void) { g_seed = g_seed * 1103515245u + 12345u; return g_seed >> 8; }

/* d x n GGUF Q8_0 rows; f16 block scales in [~0.004, ~0.06]; some blocks
 * all -128 and some all +127. */
static uint8_t *make_rows(int n, int d) {
    const size_t rb = (size_t)(n / 32) * 34;
    uint8_t *w = (uint8_t *)malloc(rb * (size_t)d);
    for (size_t i = 0; i < rb * (size_t)d; i++) w[i] = (uint8_t)rnd();
    for (int r = 0; r < d; r++)
        for (int b = 0; b < n / 32; b++) {
            uint8_t *p = w + (size_t)r * rb + (size_t)b * 34;
            uint16_t h = (uint16_t)(0x1C00 + rnd() % 0x0C00);
            memcpy(p, &h, 2);
            if ((r + b) % 5 == 0) memset(p + 2, 0x80, 32);
            if ((r + 2 * b) % 7 == 0) memset(p + 2, 0x7F, 32);
        }
    return w;
}

static uint8_t *pack(const uint8_t *rows, int n, int d) {
    uint8_t *p = (uint8_t *)malloc(dv_q8_0_r16_bytes(n, d));
    dv_q8_0_pack_r16(p, rows, n, d);
    return p;
}

static float *make_x(int n, int n_tok) {
    float *x = (float *)malloc(sizeof(float) * (size_t)n * (size_t)n_tok);
    for (int i = 0; i < n * n_tok; i++) x[i] = (float)((int)(rnd() % 2001) - 1000) / 250.0f;
    for (int k = 0; k < n_tok; k += 3) x[(size_t)k * n + 7] = 0.0f;
    return x;
}

/* First differing float of n, or -1. */
static int first_diff(const float *a, const float *b, int n) {
    for (int i = 0; i < n; i++)
        if (memcmp(&a[i], &b[i], sizeof(float)) != 0) return i;
    return -1;
}

static void test_roundtrip(void) {
    static const int shapes[][2] = { { 32, 16 }, { 576, 48 }, { 2048, 32 } };
    int ok = 1;
    for (size_t s = 0; s < sizeof shapes / sizeof *shapes; s++) {
        const int n = shapes[s][0], d = shapes[s][1];
        uint8_t *rows = make_rows(n, d), *p = pack(rows, n, d);
        const size_t rb = (size_t)(n / 32) * 34 * (size_t)d;
        uint8_t *back = (uint8_t *)malloc(rb);
        dv_q8_0_unpack_r16(back, p, n, d);
        ok &= memcmp(rows, back, rb) == 0;
        free(rows); free(p); free(back);
    }
    TEST_ASSERT(ok, "R16 pack then unpack gives back the GGUF rows byte for byte");
    TEST_ASSERT(dv_q8_0_r16_group_bytes(1) % 64 == 0 && dv_q8_0_r16_group_bytes(18) % 64 == 0,
                "every group starts on a 64-byte line");
}

/* The GEMV and the GEMM against parallel_matmul_q8a on the rows. */
static int check_tokens(int n, int d, int n_tok, ThreadPool *tp) {
    uint8_t *rows = make_rows(n, d), *p = pack(rows, n, d);
    float *x = make_x(n, n_tok);
    float *got = (float *)malloc(sizeof(float) * (size_t)d * (size_t)n_tok);
    float *want = (float *)malloc(sizeof(float) * (size_t)d);
    int bad = parallel_matmul_q8_0_r16_tokens(got, x, p, n, d, n_tok, tp) != 0;
    for (int k = 0; k < n_tok && !bad; k++) {
        if (parallel_matmul_q8a(want, x + (size_t)k * n, rows, GGUF_TYPE_Q8_0, n, d, tp) != 0) {
            bad = 1;
            break;
        }
        const int r = first_diff(want, got + (size_t)k * d, d);
        if (r >= 0) {
            printf("    n=%d d=%d tokens=%d: token %d row %d: %.9g vs %.9g\n", n, d, n_tok, k, r,
                   want[r], got[(size_t)k * d + r]);
            bad = 1;
        }
    }
    free(rows); free(p); free(x); free(got); free(want);
    return !bad;
}

static void test_r16_bits(void) {
    printf("    R16 kernels: %s, AMX tiles: %s\n", tn_q8_0_r16_ok() ? "yes" : "no",
           tn_q8_0_amx_ok() ? "yes" : "no");
    const char *req = getenv("DAVROS_REQUIRE_R16");
    TEST_ASSERT(tn_q8_0_r16_ok() || !req || strcmp(req, "1") != 0,
                "DAVROS_REQUIRE_R16=1: the R16 kernels run here");
    req = getenv("DAVROS_REQUIRE_AMX");
    TEST_ASSERT(tn_q8_0_amx_ok() || !req || strcmp(req, "1") != 0,
                "DAVROS_REQUIRE_AMX=1: the AMX tiles are in use");
    if (!tn_q8_0_r16_ok()) {
        float o[16], x[32] = { 0 };
        uint8_t w[544] = { 0 };
        TEST_ASSERT(parallel_matmul_q8_0_r16(o, x, w, 32, 16, NULL) == -1,
                    "without the kernels the R16 GEMV refuses (-1)");
        printf("    (no AVX-512 VNNI R16 kernels here) bit checks skipped\n");
        return;
    }
    ThreadPool *tp = threadpool_create(4);
    static const int shapes[][2] = { { 64, 16 }, { 256, 48 }, { 2048, 64 }, { 576, 1536 } };
    static const int toks[] = { 1, 2, 3, 4, 5, 8, 15, 16, 17, 33 };
    int ok_pool = 1, ok_one = 1;
    for (size_t s = 0; s < sizeof shapes / sizeof *shapes; s++)
        for (size_t t = 0; t < sizeof toks / sizeof *toks; t++) {
            ok_one &= check_tokens(shapes[s][0], shapes[s][1], toks[t], NULL);
            ok_pool &= check_tokens(shapes[s][0], shapes[s][1], toks[t], tp);
        }
    TEST_ASSERT(ok_one, "R16 GEMV and GEMM == parallel_matmul_q8a on the rows (no pool)");
    TEST_ASSERT(ok_pool, "R16 GEMV and GEMM == parallel_matmul_q8a on the rows (4 threads)");
    TEST_ASSERT(parallel_matmul_q8_0_r16(NULL, NULL, NULL, 32, 24, tp) == -1,
                "a row count that is not a multiple of 16 is refused (-1)");
    threadpool_destroy(tp);
}

/* Q/K/V of different heights in one dispatch: each matrix's bits, with no
 * spill of one matrix's groups into the next. */
static void test_r16_multi(void) {
    if (!tn_q8_0_r16_ok()) return;
    ThreadPool *tp = threadpool_create(4);
    static const int ds[][3] = { { 64, 16, 16 }, { 576, 192, 192 }, { 16, 48, 32 } };
    const int n = 512;
    int ok = 1;
    for (size_t si = 0; si < sizeof ds / sizeof *ds; si++)
        for (int pool = 0; pool < 2; pool++) {
            uint8_t *rows[3], *p[3];
            float *got[3], *want[3];
            for (int i = 0; i < 3; i++) {
                rows[i] = make_rows(n, ds[si][i]);
                p[i] = pack(rows[i], n, ds[si][i]);
                got[i] = (float *)malloc(sizeof(float) * (size_t)ds[si][i]);
                want[i] = (float *)malloc(sizeof(float) * (size_t)ds[si][i]);
            }
            float *x = make_x(n, 1);
            ThreadPool *use = pool ? tp : NULL;
            ok &= parallel_matmul_q8_0_r16_multi(got, x, (const uint8_t *const *)p, ds[si], 3, n,
                                                 use) == 0;
            for (int i = 0; i < 3; i++) {
                ok &= parallel_matmul_q8a(want[i], x, rows[i], GGUF_TYPE_Q8_0, n, ds[si][i],
                                          use) == 0;
                ok &= first_diff(want[i], got[i], ds[si][i]) < 0;
                free(rows[i]); free(p[i]); free(got[i]); free(want[i]);
            }
            free(x);
        }
    TEST_ASSERT(ok, "R16 multi-matrix GEMV == each matrix's parallel_matmul_q8a, bit for bit");
    threadpool_destroy(tp);
}

/* The F32-activation form, on any host: parallel_matmul_q8_0's bits. */
static void test_r16_f32(void) {
    const int n = 256, d = 48;
    uint8_t *rows = make_rows(n, d), *p = pack(rows, n, d);
    float *x = make_x(n, 1), got[48], want[48];
    parallel_matmul_q8_0(want, x, rows, n, d, NULL);
    TEST_ASSERT(parallel_matmul_q8_0_r16_f32(got, x, p, n, d, NULL) == 0 &&
                    first_diff(want, got, d) < 0,
                "R16 F32-activation GEMV == parallel_matmul_q8_0 on the rows, bit for bit");
    free(rows); free(p); free(x);
}

int main(void) {
    tn_simd_init();
    RUN_TEST(test_roundtrip);
    RUN_TEST(test_r16_bits);
    RUN_TEST(test_r16_multi);
    RUN_TEST(test_r16_f32);
    TEST_SUMMARY();
}
