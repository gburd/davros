/*
 * test_q8a_tokens.c — the multi-token Q5_0/Q5_1/Q8_0 GEMM
 * (parallel_matmul_q8a_tokens) gives, for every token, exactly the bits of the
 * single-token GEMV (parallel_matmul_q8a). Batched decode relies on this:
 * the same request must produce the same text whatever else is in its batch.
 *
 * Shapes cover full register tiles, a row count that is not a multiple of
 * the tile, token counts below, at and past a tile, and weight bytes of
 * -128 (the one value whose sign trick and unsigned offset differ). On a
 * CPU with AMX (q8_0_amx.h) Q8_0 runs of 4+ tokens go through the tile
 * unit, so the same checks hold AMX to the GEMV's bits (2026-11-14); the
 * 64 x 40 shape has two 16-row AMX units and 8 rows past them. The
 * multi-matrix GEMV (Q/K/V in one dispatch) holds to the same bits.
 */
#include "test_harness.h"
#include "math/q8_0_act.h"
#include "math/q8_0_amx.h"
#include "core/gguf_reader.h"
#include "threading/thread_pool.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

static unsigned g_seed = 12345;
static unsigned rnd(void) { g_seed = g_seed * 1103515245u + 12345u; return g_seed >> 8; }

/* d x n weight of a 32-element block type; block scale an f16 in [~0.004, ~0.06]. */
static uint8_t *make_weights(int type, int n, int d, int with_min128, size_t *row_bytes) {
    size_t blk = type == GGUF_TYPE_Q8_0 ? 34 : type == GGUF_TYPE_Q5_0 ? 22 : 24;
    *row_bytes = (size_t)(n / 32) * blk;
    uint8_t *w = (uint8_t *)malloc(*row_bytes * (size_t)d);
    for (size_t i = 0; i < *row_bytes * (size_t)d; i++) w[i] = (uint8_t)rnd();
    for (int r = 0; r < d; r++)
        for (int b = 0; b < n / 32; b++) {
            uint8_t *p = w + (size_t)r * *row_bytes + (size_t)b * blk;
            uint16_t h = (uint16_t)(0x1C00 + rnd() % 0x0C00);
            memcpy(p, &h, 2);
            if (type == GGUF_TYPE_Q5_1) { h = (uint16_t)(0x9C00 + rnd() % 0x0400); memcpy(p + 2, &h, 2); }
            if (type == GGUF_TYPE_Q8_0 && with_min128 && (r + b) % 3 == 0)
                memset(p + 2, 0x80, 32);   /* every weight -128 */
        }
    return w;
}

static int check(int type, int n, int d, int n_tokens, int with_min128, ThreadPool *tp) {
    size_t rb;
    uint8_t *w = make_weights(type, n, d, with_min128, &rb);
    float *x = (float *)malloc(sizeof(float) * (size_t)n * (size_t)n_tokens);
    float *got = (float *)malloc(sizeof(float) * (size_t)d * (size_t)n_tokens);
    float *want = (float *)malloc(sizeof(float) * (size_t)d);
    for (int i = 0; i < n * n_tokens; i++) x[i] = (float)((int)(rnd() % 2001) - 1000) / 250.0f;
    for (int k = 0; k < n_tokens; k += 3) x[(size_t)k * n + 5] = 0.0f;   /* zeros mixed in */
    int bad = 0;
    if (parallel_matmul_q8a_tokens(got, x, w, type, n, d, n_tokens, tp) != 0) bad = 1;
    for (int k = 0; k < n_tokens && !bad; k++) {
        if (parallel_matmul_q8a(want, x + (size_t)k * n, w, type, n, d, tp) != 0) { bad = 1; break; }
        if (memcmp(want, got + (size_t)k * d, sizeof(float) * (size_t)d) != 0) {
            for (int r = 0; r < d; r++)
                if (memcmp(&want[r], &got[(size_t)k * d + r], sizeof(float)) != 0) {
                    printf("    type %d n=%d d=%d tokens=%d: token %d row %d: %.9g vs %.9g\n",
                           type, n, d, n_tokens, k, r, want[r], got[(size_t)k * d + r]);
                    break;
                }
            bad = 1;
        }
    }
    free(w); free(x); free(got); free(want);
    return !bad;
}

static void run_shapes(int type, ThreadPool *tp, const char *what) {
    static const int dims[][2] = { {64, 4}, {64, 7}, {256, 13}, {2048, 64}, {96, 3}, {64, 40} };
    static const int toks[] = { 2, 3, 4, 5, 8, 9, 16, 17 };
    int ok = 1;
    for (size_t i = 0; i < sizeof dims / sizeof *dims; i++)
        for (size_t j = 0; j < sizeof toks / sizeof *toks; j++)
            ok &= check(type, dims[i][0], dims[i][1], toks[j], 1, tp);
    TEST_ASSERT(ok, what);
}

static void test_q8_0_tokens_bit_identical(void) {
    printf("    AMX tiles: %s\n", tn_q8_0_amx_ok() ? "yes" : "no (VNNI/AVX2 tile)");
    ThreadPool *tp = threadpool_create(4);
    run_shapes(GGUF_TYPE_Q8_0, NULL, "Q8_0 tokens == single token, bit for bit (no pool)");
    run_shapes(GGUF_TYPE_Q8_0, tp, "Q8_0 tokens == single token, bit for bit (4 threads)");
    threadpool_destroy(tp);
}

static void test_q5_tokens_bit_identical(void) {
    ThreadPool *tp = threadpool_create(4);
    run_shapes(GGUF_TYPE_Q5_0, tp, "Q5_0 tokens == single token, bit for bit");
    run_shapes(GGUF_TYPE_Q5_1, tp, "Q5_1 tokens == single token, bit for bit");
    threadpool_destroy(tp);
}

/* parallel_matmul_q8a_multi (Q/K/V, gate/up in one dispatch, 2026-11-15)
 * gives each matrix exactly parallel_matmul_q8a's bits, row counts that are
 * not multiples of 4 included (their units must not spill into the next
 * matrix), with and without a pool. */
static void test_q8_0_multi_bit_identical(void) {
    ThreadPool *tp = threadpool_create(4);
    static const int ds[][3] = { { 64, 16, 16 }, { 7, 13, 5 }, { 96, 3, 33 } };
    const int n = 256;
    int ok = 1;
    for (size_t si = 0; si < sizeof ds / sizeof *ds; si++)
        for (int pool = 0; pool < 2; pool++) {
            size_t rb;
            uint8_t *w[3];
            float *got[3], *want[3];
            for (int i = 0; i < 3; i++) {
                w[i] = make_weights(GGUF_TYPE_Q8_0, n, ds[si][i], 1, &rb);
                got[i] = (float *)malloc(sizeof(float) * (size_t)ds[si][i]);
                want[i] = (float *)malloc(sizeof(float) * (size_t)ds[si][i]);
            }
            float x[256];
            for (int i = 0; i < n; i++) x[i] = (float)((int)(rnd() % 2001) - 1000) / 250.0f;
            ok &= parallel_matmul_q8a_multi(got, x, (const uint8_t *const *)w, ds[si], 3, n,
                                            pool ? tp : NULL) == 0;
            for (int i = 0; i < 3; i++) {
                ok &= parallel_matmul_q8a(want[i], x, w[i], GGUF_TYPE_Q8_0, n, ds[si][i], tp) == 0;
                ok &= memcmp(got[i], want[i], sizeof(float) * (size_t)ds[si][i]) == 0;
                free(w[i]); free(got[i]); free(want[i]);
            }
        }
    TEST_ASSERT(ok, "Q8_0 multi-matrix GEMV == one GEMV per matrix, bit for bit");
    threadpool_destroy(tp);
}

int main(void) {
    RUN_TEST(test_q8_0_tokens_bit_identical);
    RUN_TEST(test_q8_0_multi_bit_identical);
    RUN_TEST(test_q5_tokens_bit_identical);
    TEST_SUMMARY();
}
