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
#include "math/act_rows.h"
#include "math/q8_0_amx.h"
#include "math/cpu_features.h"
#include "core/gguf_reader.h"
#include "threading/thread_pool.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "core/f16.h"

static unsigned g_seed = 12345;
static unsigned rnd(void) { g_seed = g_seed * 1103515245u + 12345u; return g_seed >> 8; }

/* d x n weight of a 32-element block type; block scale an f16 in [~0.004, ~0.06]. */
static size_t block_bytes(int type) {
    switch (type) {
    case GGUF_TYPE_Q8_0: return 34;
    case GGUF_TYPE_Q5_0: return 22;
    case GGUF_TYPE_Q5_1: return 24;
    case GGUF_TYPE_Q4_0: return 18;
    case GGUF_TYPE_IQ4_NL: return 18;
    default:             return 20;   /* Q4_1 */
    }
}

static uint8_t *make_weights(int type, int n, int d, int with_min128, size_t *row_bytes) {
    size_t blk = block_bytes(type);
    *row_bytes = (size_t)(n / 32) * blk;
    uint8_t *w = (uint8_t *)malloc(*row_bytes * (size_t)d);
    for (size_t i = 0; i < *row_bytes * (size_t)d; i++) w[i] = (uint8_t)rnd();
    for (int r = 0; r < d; r++)
        for (int b = 0; b < n / 32; b++) {
            uint8_t *p = w + (size_t)r * *row_bytes + (size_t)b * blk;
            uint16_t h = (uint16_t)(0x1C00 + rnd() % 0x0C00);
            memcpy(p, &h, 2);
            if (type == GGUF_TYPE_Q5_1 || type == GGUF_TYPE_Q4_1) {
                h = (uint16_t)(0x9C00 + rnd() % 0x0400);
                memcpy(p + 2, &h, 2);
            }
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
    {
        /* Without AMX these shapes run the AVX2/VNNI (or NEON) kernels: an
         * AMX regression shows only on an AMX CPU, where DAVROS_REQUIRE_AMX=1
         * makes sure the tiles really ran. */
        const char *req = getenv("DAVROS_REQUIRE_AMX");
        TEST_ASSERT(tn_q8_0_amx_ok() || !req || strcmp(req, "1") != 0,
                    "DAVROS_REQUIRE_AMX=1: the AMX tiles are in use");
        printf("    NEON i8mm tile: %s\n", tn_q8_0_i8mm_ok() ? "yes" : "no");
        req = getenv("DAVROS_REQUIRE_I8MM");
        TEST_ASSERT(tn_q8_0_i8mm_ok() || !req || strcmp(req, "1") != 0,
                    "DAVROS_REQUIRE_I8MM=1: the i8mm tile is in use");
        /* Review w8-cpuk-3 F3: an i8mm build on a CPU without it must take the sdot tile. */
        TEST_ASSERT(!tn_q8_0_i8mm_ok() || tn_cpu_features_detect()->arm_i8mm,
                    "the i8mm tile runs only where the CPU reports i8mm");
    }
    ThreadPool *tp = threadpool_create(4);
    run_shapes(GGUF_TYPE_Q8_0, NULL, "Q8_0 tokens == single token, bit for bit (no pool)");
    run_shapes(GGUF_TYPE_Q8_0, tp, "Q8_0 tokens == single token, bit for bit (4 threads)");
    threadpool_destroy(tp);
}

static void test_q5_tokens_bit_identical(void) {
    ThreadPool *tp = threadpool_create(4);
    run_shapes(GGUF_TYPE_Q5_0, tp, "Q5_0 tokens == single token, bit for bit");
    run_shapes(GGUF_TYPE_Q5_1, tp, "Q5_1 tokens == single token, bit for bit");
    run_shapes(GGUF_TYPE_Q4_0, tp, "Q4_0 tokens == single token, bit for bit");
    run_shapes(GGUF_TYPE_Q4_1, tp, "Q4_1 tokens == single token, bit for bit");
    run_shapes(GGUF_TYPE_IQ4_NL, tp, "IQ4_NL tokens == single token, bit for bit");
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

/* The row dots against a plain scalar reference of the block formulas
 * (q8_0_act.c's header), on activations quantized by tn_quantize_q8_0_act.
 * The tokens checks above compare kernels with kernels; this one catches a
 * dot that is wrong in every kernel alike (2026-11-20, NEON paths). */
static double ref_dot(int type, const uint8_t *row, const TnQ8_0ActBlock *a, int nb) {
    double sum = 0.0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * block_bytes(type);
        uint16_t h; memcpy(&h, blk, 2);
        const double dw = (double)tn_f16_to_f32(h);
        int32_t si = 0, sa = 0;
        for (int j = 0; j < 32; j++) {
            int q;
            if (type == GGUF_TYPE_Q8_0) {
                q = (int8_t)blk[2 + j];
            } else if (type == GGUF_TYPE_IQ4_NL) {
                static const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                                               1,    13,   25,  38,  53,  69,  89,  113 };
                q = kv[j < 16 ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4)];
            } else if (type == GGUF_TYPE_Q4_0 || type == GGUF_TYPE_Q4_1) {
                const uint8_t *qs = blk + (type == GGUF_TYPE_Q4_0 ? 2 : 4);
                q = j < 16 ? (qs[j] & 0x0F) : (qs[j - 16] >> 4);
                if (type == GGUF_TYPE_Q4_0) q -= 8;
            } else {
                const uint8_t *qh = blk + (type == GGUF_TYPE_Q5_0 ? 2 : 4);
                const uint8_t *qs = qh + 4;
                int nib = j < 16 ? (qs[j] & 0x0F) : (qs[j - 16] >> 4);
                q = nib | (((qh[j / 8] >> (j % 8)) & 1) << 4);
                if (type == GGUF_TYPE_Q5_0) q -= 16;
            }
            si += q * a[b].qs[j];
            sa += a[b].qs[j];
        }
        sum += dw * (double)a[b].d * (double)si;
        if (type == GGUF_TYPE_Q5_1 || type == GGUF_TYPE_Q4_1) {
            memcpy(&h, blk + 2, 2);
            sum += (double)tn_f16_to_f32(h) * (double)a[b].d * (double)sa;
        }
    }
    return sum;
}

/* The Q8_0 row dot's float steps are fixed: per block, in order,
 * acc = fmaf(dw * da, (float)isum, acc).  Every kernel (AVX2, VNNI, AMX, NEON,
 * RVV, scalar) keeps them, and on a CPU without FMA the scalar path forms
 * the fused multiply-add itself (2026-11-26): it must give libm's bits. */
static void test_q8_0_dot_is_block_fmaf(void) {
    const int n = 4096, d = 32, nb = n / 32;
    const int vnni = tn_q8_0_act_vnni_ok();
    size_t rb;
    uint8_t *w = make_weights(GGUF_TYPE_Q8_0, n, d, 1, &rb);
    float *x = (float *)malloc(sizeof(float) * (size_t)n);
    TnQ8_0ActBlock *acts = (TnQ8_0ActBlock *)malloc(sizeof(TnQ8_0ActBlock) * (size_t)nb);
    int bad = 0;
    for (int trial = 0; trial < 8 && !bad; trial++) {
        /* Mixed scales and signs, so the running sum cancels and the
         * fused and the unfused forms differ in the last bit. */
        for (int i = 0; i < n; i++)
            x[i] = (float)((int)(rnd() % 20001) - 10000) / (i % 7 == 0 ? 3.0f : 977.0f);
        tn_quantize_q8_0_act(acts, x, nb);
        for (int r = 0; r < d && !bad; r++) {
            const uint8_t *row = w + (size_t)r * rb;
            float want = 0.0f;
            for (int b = 0; b < nb; b++) {
                const uint8_t *blk = row + (size_t)b * 34;
                uint16_t h; memcpy(&h, blk, 2);
                int32_t si = 0;
                for (int j = 0; j < 32; j++) si += (int8_t)blk[2 + j] * acts[b].qs[j];
                want = fmaf(tn_f16_to_f32(h) * acts[b].d, (float)si, want);
            }
            const float got = tn_dot_q8_0_q8_0(row, acts, nb, vnni);
            if (memcmp(&got, &want, sizeof(got)) != 0) {
                printf("    row %d: %.9g, block fmaf %.9g\n", r, got, want);
                bad = 1;
            }
        }
    }
    free(acts);
    free(x);
    free(w);
    TEST_ASSERT(!bad, "Q8_0 row dot == per-block fmaf, bit for bit");
}

/* IQ4_NL (2026-12-02) is block-exact on every ISA: per block fmaf(dw *
 * da, isum, acc) with isum the exact dot of kvalues_iq4nl[index] and the
 * activations. */
static void test_iq4nl_dot_is_block_fmaf(void) {
    static const int8_t kv[16] = { -127, -104, -83, -65, -49, -35, -22, -10,
                                   1,    13,   25,  38,  53,  69,  89,  113 };
    const int n = 4096, d = 16, nb = n / 32;
    size_t rb;
    uint8_t *w = make_weights(GGUF_TYPE_IQ4_NL, n, d, 0, &rb);
    float *x = (float *)malloc(sizeof(float) * (size_t)n);
    TnQ8_0ActBlock *acts = (TnQ8_0ActBlock *)malloc(sizeof(TnQ8_0ActBlock) * (size_t)nb);
    int bad = 0;
    for (int trial = 0; trial < 4 && !bad; trial++) {
        for (int i = 0; i < n; i++)
            x[i] = (float)((int)(rnd() % 20001) - 10000) / (i % 7 == 0 ? 3.0f : 977.0f);
        tn_quantize_q8_0_act(acts, x, nb);
        for (int r = 0; r < d && !bad; r++) {
            const uint8_t *row = w + (size_t)r * rb;
            float want = 0.0f;
            for (int b = 0; b < nb; b++) {
                const uint8_t *blk = row + (size_t)b * 18;
                uint16_t h; memcpy(&h, blk, 2);
                int32_t si = 0;
                for (int j = 0; j < 16; j++)
                    si += kv[blk[2 + j] & 15] * acts[b].qs[j] +
                          kv[blk[2 + j] >> 4] * acts[b].qs[j + 16];
                want = fmaf(tn_f16_to_f32(h) * acts[b].d, (float)si, want);
            }
            const float got = tn_dot_iq4nl_q8_0(row, acts, nb);
            if (memcmp(&got, &want, sizeof(got)) != 0) {
                printf("    row %d: %.9g, block fmaf %.9g\n", r, got, want);
                bad = 1;
            }
        }
    }
    free(acts);
    free(x);
    free(w);
    TEST_ASSERT(!bad, "IQ4_NL row dot == per-block fmaf, bit for bit");
}

#if TN_HAS_NEON && !defined(__AVX2__)
/* 1 when got is the per-block fmaf form of the type's dot (see
 * test_q45_dot_is_block_fmaf_neon); prints the first mismatch. */
static int block_fmaf_dot_q45(int type, const uint8_t *row, const TnQ8_0ActBlock *a, int nb,
                              float got) {
    float want = 0.0f;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = row + (size_t)b * block_bytes(type);
        uint16_t h; memcpy(&h, blk, 2);
        int32_t si = 0;
        for (int j = 0; j < 32; j++) {
            int q;
            if (type == GGUF_TYPE_Q4_0) {
                q = (j < 16 ? (blk[2 + j] & 0x0F) : (blk[2 + j - 16] >> 4)) - 8;
            } else {
                const uint8_t *qh = blk + 2, *qs = blk + 6;
                const int nib = j < 16 ? (qs[j] & 0x0F) : (qs[j - 16] >> 4);
                q = (nib | (((qh[j / 8] >> (j % 8)) & 1) << 4)) - 16;
            }
            si += q * a[b].qs[j];
        }
        want = fmaf(tn_f16_to_f32(h) * a[b].d, (float)si, want);
    }
    if (memcmp(&got, &want, sizeof(got)) == 0) return 1;
    printf("    type %d: %.9g, block fmaf %.9g\n", type, got, want);
    return 0;
}
#endif

/* Block-exact Q4_0 and Q5_0 on NEON (2026-12-02), so the lane tile can give
 * the row dot's bits: fmaf(dw * da, isum, acc) per block, in order, with
 * isum the integers ref_dot multiplies. (The AVX2 forms accumulate
 * per lane, and their tile follows that order instead.) */
static void test_q45_dot_is_block_fmaf_neon(void) {
#if TN_HAS_NEON && !defined(__AVX2__)
    static const int types[] = { GGUF_TYPE_Q4_0, GGUF_TYPE_Q5_0 };
    const int n = 4096, d = 16, nb = n / 32;
    float *x = (float *)malloc(sizeof(float) * (size_t)n);
    TnQ8_0ActBlock *acts = (TnQ8_0ActBlock *)malloc(sizeof(TnQ8_0ActBlock) * (size_t)nb);
    int bad = 0;
    for (size_t ti = 0; ti < sizeof types / sizeof *types; ti++) {
        size_t rb;
        uint8_t *w = make_weights(types[ti], n, d, 1, &rb);
        for (int trial = 0; trial < 4 && !bad; trial++) {
            for (int i = 0; i < n; i++)
                x[i] = (float)((int)(rnd() % 20001) - 10000) / (i % 7 == 0 ? 3.0f : 977.0f);
            tn_quantize_q8_0_act(acts, x, nb);
            for (int r = 0; r < d && !bad; r++) {
                const uint8_t *row = w + (size_t)r * rb;
                const float got = types[ti] == GGUF_TYPE_Q4_0
                    ? tn_dot_q4_0_q8_0(row, acts, nb, 0) : tn_dot_q5_0_q8_0(row, acts, nb, 0);
                bad = !block_fmaf_dot_q45(types[ti], row, acts, nb, got);
            }
        }
        free(w);
    }
    free(acts);
    free(x);
    TEST_ASSERT(!bad, "NEON Q4_0/Q5_0 row dots == per-block fmaf, bit for bit");
#else
    printf("  (not a NEON build) skipped\n");
#endif
}

/* tn_quantize_q8_0_act against its definition: d = amax / 127, q =
 * nearbyint(x * 127 / amax), s = d * sum(q).  Every SIMD form must give the
 * scalar bits (the AVX2 one and, below AVX2, the SSSE3 one, 2026-11-26),
 * including values that land halfway between two integers. */
static void test_quantize_act_matches_scalar(void) {
    enum { NB = 64 };
    float x[NB * 32];
    for (int i = 0; i < NB * 32; i++) x[i] = (float)((int)(rnd() % 20001) - 10000) / 77.0f;
    for (int i = 0; i < 32; i++) x[i] = (float)(i - 16) * 0.5f;   /* q = 127 * k / 16: no halves */
    for (int i = 0; i < 32; i++) x[32 + i] = (i == 0) ? 127.0f : (float)i + 0.5f; /* halves */
    for (int i = 0; i < 32; i++) x[64 + i] = 0.0f;                  /* amax 0 */
    TnQ8_0ActBlock got[NB];
    tn_quantize_q8_0_act(got, x, NB);
    int bad = 0;
    for (int b = 0; b < NB && !bad; b++) {
        const float *xb = x + 32 * b;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) amax = fabsf(xb[i]) > amax ? fabsf(xb[i]) : amax;
        const float d = amax / 127.0f, id = amax > 0.0f ? 127.0f / amax : 0.0f;
        int sum = 0;
        for (int i = 0; i < 32; i++) {
            int q = (int)nearbyintf(xb[i] * id);
            q = q > 127 ? 127 : q < -127 ? -127 : q;
            sum += q;
            if (got[b].qs[i] != q) {
                printf("    block %d [%d]: %d, want %d\n", b, i, got[b].qs[i], q);
                bad = 1;
            }
        }
        const float s = d * (float)sum;
        if (memcmp(&got[b].d, &d, sizeof(d)) != 0 || memcmp(&got[b].s, &s, sizeof(s)) != 0) {
            printf("    block %d: d %.9g s %.9g, want %.9g %.9g\n", b, got[b].d, got[b].s, d, s);
            bad = 1;
        }
    }
    TEST_ASSERT(!bad, "tn_quantize_q8_0_act == its scalar definition, bit for bit");
}

static void test_row_dots_match_reference(void) {
    static const int types[] = { GGUF_TYPE_Q8_0, GGUF_TYPE_Q5_0, GGUF_TYPE_Q5_1,
                                 GGUF_TYPE_Q4_0, GGUF_TYPE_Q4_1, GGUF_TYPE_IQ4_NL };
    const int n = 512, d = 8, nb = n / 32;
    const int vnni = tn_q8_0_act_vnni_ok();
    int ok = 1;
    for (size_t ti = 0; ti < sizeof types / sizeof *types; ti++) {
        size_t rb;
        uint8_t *w = make_weights(types[ti], n, d, 1, &rb);
        float x[512];
        for (int i = 0; i < n; i++) x[i] = (float)((int)(rnd() % 2001) - 1000) / 250.0f;
        TnQ8_0ActBlock acts[16];
        tn_quantize_q8_0_act(acts, x, nb);
        for (int r = 0; r < d; r++) {
            const uint8_t *row = w + (size_t)r * rb;
            double want = ref_dot(types[ti], row, acts, nb);
            float got = types[ti] == GGUF_TYPE_Q8_0 ? tn_dot_q8_0_q8_0(row, acts, nb, vnni)
                      : types[ti] == GGUF_TYPE_Q5_0 ? tn_dot_q5_0_q8_0(row, acts, nb, vnni)
                      : types[ti] == GGUF_TYPE_Q5_1 ? tn_dot_q5_1_q8_0(row, acts, nb, vnni)
                      : types[ti] == GGUF_TYPE_Q4_0 ? tn_dot_q4_0_q8_0(row, acts, nb, vnni)
                      : types[ti] == GGUF_TYPE_IQ4_NL ? tn_dot_iq4nl_q8_0(row, acts, nb)
                      : tn_dot_q4_1_q8_0(row, acts, nb, vnni);
            if (fabs((double)got - want) > 1e-4 * (1.0 + fabs(want))) {
                printf("    type %d row %d: %.9g vs reference %.9g\n", types[ti], r, got, want);
                ok = 0;
            }
#if TN_ARCH_RISCV
            /* The RVV dots (matmul_rvv.c) sum the same integers in the same
             * float expression as the scalar path: the same bits. */
            float sc = types[ti] == GGUF_TYPE_Q8_0 ? tn_dot_q8_0_q8_0(row, acts, nb, 0)
                     : types[ti] == GGUF_TYPE_Q5_0 ? tn_dot_q5_0_q8_0(row, acts, nb, 0)
                     : types[ti] == GGUF_TYPE_Q5_1 ? tn_dot_q5_1_q8_0(row, acts, nb, 0)
                     : types[ti] == GGUF_TYPE_Q4_0 ? tn_dot_q4_0_q8_0(row, acts, nb, 0)
                     : types[ti] == GGUF_TYPE_IQ4_NL ? tn_dot_iq4nl_q8_0(row, acts, nb)
                     : tn_dot_q4_1_q8_0(row, acts, nb, 0);
            if (memcmp(&sc, &got, sizeof sc) != 0) {
                printf("    type %d row %d: vector %.9g vs scalar %.9g\n", types[ti], r, got, sc);
                ok = 0;
            }
#endif
        }
        free(w);
    }
    TEST_ASSERT(ok, "Q8_0/Q5_0/Q5_1/Q4_0/Q4_1/IQ4_NL row dots == scalar reference");
}

/* The prompt GEMMs quantize their rows over the pool (math/act_rows.h): row
 * k's blocks must be those of the one-row quantizer on row k alone, past
 * the pool gate and below it, on any thread count. */
static void test_act_rows_pooled_match_one_row(void) {
    enum { N = 2048, T = 37 };   /* 75k floats: over the gate */
    float *x = (float *)malloc((size_t)N * T * sizeof(float));
    TnQ8_0ActBlock *g0 = malloc((size_t)T * (N / 32) * sizeof(*g0)), *w0 = malloc(
        (size_t)T * (N / 32) * sizeof(*w0));
    TnQ8KActBlock *gk = malloc((size_t)T * (N / 256) * sizeof(*gk)), *wk = malloc(
        (size_t)T * (N / 256) * sizeof(*wk));
    TEST_ASSERT(x && g0 && w0 && gk && wk, "allocations");
    if (!x || !g0 || !w0 || !gk || !wk) return;
    for (int i = 0; i < N * T; i++) x[i] = (float)((int)(rnd() % 20001) - 10000) / 77.0f;
    for (int k = 0; k < T; k++) {
        tn_quantize_q8_0_act(w0 + (size_t)k * (N / 32), x + (size_t)k * N, N / 32);
        tn_quantize_q8k(wk + (size_t)k * (N / 256), x + (size_t)k * N, N / 256);
    }
    static const int threads[] = { 1, 2, 5 };
    int ok = 1, pooled = 0;
    for (size_t i = 0; i < sizeof threads / sizeof *threads; i++) {
        ThreadPool *tp = threadpool_create(threads[i]);
        for (int t = 2; t <= T; t += 35) {   /* 2 rows: below the gate; 37: over it */
            pooled |= tn_act_rows_pooled(tp, N, t);
            memset(g0, 0x5a, (size_t)T * (N / 32) * sizeof(*g0));
            memset(gk, 0x5a, (size_t)T * (N / 256) * sizeof(*gk));
            tn_quantize_q8_0_act_rows(g0, x, N, t, tp);
            tn_quantize_q8k_rows(gk, x, N, t, tp);
            ok &= memcmp(g0, w0, (size_t)t * (N / 32) * sizeof(*g0)) == 0;
            ok &= memcmp(gk, wk, (size_t)t * (N / 256) * sizeof(*gk)) == 0;
        }
        threadpool_destroy(tp);
    }
    TEST_ASSERT(pooled, "a case ran over the pool");
    TEST_ASSERT(ok, "pooled Q8_0 and Q8K row quantizes == one row at a time, bit for bit");
    free(x); free(g0); free(w0); free(gk); free(wk);
}

int main(void) {
    RUN_TEST(test_act_rows_pooled_match_one_row);
    RUN_TEST(test_row_dots_match_reference);
    RUN_TEST(test_quantize_act_matches_scalar);
    RUN_TEST(test_q8_0_dot_is_block_fmaf);
    RUN_TEST(test_iq4nl_dot_is_block_fmaf);
    RUN_TEST(test_q45_dot_is_block_fmaf_neon);
    RUN_TEST(test_q8_0_tokens_bit_identical);
    RUN_TEST(test_q8_0_multi_bit_identical);
    RUN_TEST(test_q5_tokens_bit_identical);
    TEST_SUMMARY();
}
