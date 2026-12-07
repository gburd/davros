/*
 * test_batched_matmul.c — Stage 1 of Phase 18 (speculative decoding):
 * correctness of the new batched-matmul kernels (include/math/batched_matmul.h)
 * against this project's existing single-vector reference kernels.
 *
 * Idiom mirrors tests/test_threading.c's test_parallel_matmul_matches_scalar():
 * compute with the reference path (single-vector, called once per token),
 * compute with the path under test (batched, one call for all tokens),
 * assert element-wise closeness for every (token, output-row) pair.
 */
#include "test_harness.h"
#include "core/f16.h"
#include "math/batched_matmul.h"
#include "math/gemm_tiled.h"
#include "math/attn_tile.h"
#include "threading/thread_pool.h"
#include "math/parallel_matmul.h"
#include "math/matmul_f16.h"
#include "math/ternary_matmul_packed.h"
#include "math/simd_dispatch.h"
#include "core/unpack.h"
#include "core/weights.h"
#include "math/elementwise.h"
#include "transformer/dense_matmul_dispatch.h"
#include "math/cpu_features.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

#define TOL 1e-4f

static void fill_ternary(tn_i8 *w, int count, unsigned seed) {
    for (int i = 0; i < count; i++) {
        seed = seed * 1103515245 + 12345;
        int r = (seed >> 16) % 3;
        w[i] = (tn_i8)(r - 1);
    }
}

static void fill_floats(float *x, int count, unsigned seed) {
    for (int i = 0; i < count; i++) {
        seed = seed * 1103515245 + 12345;
        x[i] = ((float)(seed >> 16) / 32768.0f) - 1.0f;
    }
}

/* Activations with a full 24-bit mantissa (32 random bits each), so a
 * product of one with a small integer weight rounds: a fused multiply-add
 * and a multiply then an add give different bits, which fill_floats' 16-bit
 * values (exact products) cannot show. */
static void fill_floats_full(float *x, int count, unsigned seed) {
    for (int i = 0; i < count; i++) {
        seed = seed * 1103515245 + 12345;
        const unsigned hi = seed >> 16;
        seed = seed * 1103515245 + 12345;
        x[i] = (float)((double)((hi << 16) ^ (seed >> 16)) / 4294967296.0 * 2.0 - 1.0);
    }
}

/* Random RAW u16 bit patterns can land on F16/BF16's NaN/Inf encodings
 * (all-ones exponent field) -- comparing NaN via `diff > tol` is always
 * false in C, which would silently let a real kernel mismatch pass. These
 * fillers constrain the exponent field away from 0 and all-ones so every
 * generated value is a finite, normal float, with sign/mantissa still
 * randomized. */
static void fill_f16_safe(tn_u16 *w, int count, unsigned seed) {
    for (int i = 0; i < count; i++) {
        seed = seed * 1103515245 + 12345;
        unsigned r = seed >> 16;
        unsigned sign = (r >> 15) & 1u;
        unsigned exp  = 10u + (r % 10u);   /* [10,19]: away from 0 and 31 */
        unsigned mant = (r >> 5) & 0x3FFu; /* 10 bits */
        w[i] = (tn_u16)((sign << 15) | (exp << 10) | mant);
    }
}

static void fill_bf16_safe(tn_u16 *w, int count, unsigned seed) {
    for (int i = 0; i < count; i++) {
        seed = seed * 1103515245 + 12345;
        unsigned r = seed >> 16;
        unsigned sign = (r >> 15) & 1u;
        unsigned exp  = 120u + (r % 16u);  /* [120,135]: away from 0 and 255 */
        unsigned mant = (r >> 7) & 0x7Fu;  /* 7 bits */
        w[i] = (tn_u16)((sign << 15) | (exp << 7) | mant);
    }
}

/* ── Ternary-packed batched vs. N single-vector reference calls ─────────── */
static void test_ternary_batch_matches_single(void) {
    int n = 96, d = 20, n_tokens = 5;
    float scale = 1.7f;

    tn_i8 weights[96 * 20];
    fill_ternary(weights, n * d, 111);
    size_t row_bytes = packed_bytes(n);
    tn_u8 *packed = (tn_u8 *)calloc((size_t)d * row_bytes, 1);
    for (int i = 0; i < d; i++)
        for (int j = 0; j < n; j++)
            pack_ternary(&packed[(size_t)i * row_bytes], j, weights[i * n + j]);

    float *x = (float *)malloc((size_t)n_tokens * n * sizeof(float));
    fill_floats(x, n_tokens * n, 222);

    float *out_batch = (float *)malloc((size_t)n_tokens * d * sizeof(float));
    tn_ternary_matmul_packed_batch(out_batch, x, packed, n, d, scale, n_tokens, NULL);

    float *out_ref = (float *)malloc((size_t)d * sizeof(float));
    int all_match = 1;
    for (int k = 0; k < n_tokens; k++) {
        ternary_matmul_packed(out_ref, x + (size_t)k * n, packed, n, d, &scale, 0);
        for (int i = 0; i < d; i++) {
            if (fabsf(out_ref[i] - out_batch[(size_t)k * d + i]) > TOL) all_match = 0;
        }
    }
    TEST_ASSERT(all_match, "ternary batched matmul matches N single-vector calls");

    free(packed); free(x); free(out_batch); free(out_ref);
}

/* ── F16 batched vs. N single-vector reference calls ─────────────────────── */
static void test_f16_batch_matches_single(void) {
    int n = 64, d = 12, n_tokens = 4;

    tn_u16 *w = (tn_u16 *)malloc((size_t)n * d * sizeof(tn_u16));
    fill_f16_safe(w, n * d, 333);

    float *x = (float *)malloc((size_t)n_tokens * n * sizeof(float));
    fill_floats(x, n_tokens * n, 444);

    float *out_batch = (float *)malloc((size_t)n_tokens * d * sizeof(float));
    tn_matmul_f16_batch(out_batch, x, w, n, d, n_tokens, NULL);

    float *out_ref = (float *)malloc((size_t)d * sizeof(float));
    int all_match = 1;
    for (int k = 0; k < n_tokens; k++) {
        parallel_matmul_f16(out_ref, x + (size_t)k * n, w, n, d, NULL);
        for (int i = 0; i < d; i++) {
            float diff = fabsf(out_ref[i] - out_batch[(size_t)k * d + i]);
            float mag = fabsf(out_ref[i]) + 1.0f;
            if (diff > TOL * mag) all_match = 0;
        }
    }
    TEST_ASSERT(all_match, "F16 batched matmul matches N single-vector calls");

    free(w); free(x); free(out_batch); free(out_ref);
}

/* ── F16 GEMV vs. a scalar reference (2026-11-20, NEON path) ────────────────
 * n = 91 runs every loop of each form: the 32-wide, 8-wide and scalar-tail
 * loops of AVX and AVX2, the 64-, 16- and 8-wide loops and the tail of
 * AVX-512, and the 16-wide, 4-wide and tail loops of NEON. */
static void test_f16_gemv_matches_reference(void) {
    int n = 91, d = 5;
    tn_u16 *w = (tn_u16 *)malloc((size_t)n * d * sizeof(tn_u16));
    fill_f16_safe(w, n * d, 777);
    float *x = (float *)malloc((size_t)n * sizeof(float));
    fill_floats(x, n, 888);
    float out[5];
    parallel_matmul_f16(out, x, w, n, d, NULL);
    int all_match = 1;
    for (int i = 0; i < d; i++) {
        double ref = 0.0;
        for (int j = 0; j < n; j++) ref += (double)tn_f16_to_f32(w[(size_t)i * n + j]) * x[j];
        if (fabs((double)out[i] - ref) > TOL * (fabs(ref) + 1.0)) all_match = 0;
    }
    TEST_ASSERT(all_match, "F16 GEMV matches a scalar reference (n = 91)");
    free(w); free(x);
}

/* ── BF16 batched vs. N single-vector reference calls ─────────────────────── */
static void test_bf16_batch_matches_single(void) {
    int n = 48, d = 10, n_tokens = 3;

    tn_u16 *w = (tn_u16 *)malloc((size_t)n * d * sizeof(tn_u16));
    fill_bf16_safe(w, n * d, 555);

    float *x = (float *)malloc((size_t)n_tokens * n * sizeof(float));
    fill_floats(x, n_tokens * n, 666);

    float *out_batch = (float *)malloc((size_t)n_tokens * d * sizeof(float));
    tn_matmul_bf16_batch(out_batch, x, w, n, d, n_tokens, NULL);

    float *out_ref = (float *)malloc((size_t)d * sizeof(float));
    int all_match = 1;
    for (int k = 0; k < n_tokens; k++) {
        parallel_matmul_bf16(out_ref, x + (size_t)k * n, w, n, d, NULL);
        for (int i = 0; i < d; i++) {
            float diff = fabsf(out_ref[i] - out_batch[(size_t)k * d + i]);
            float mag = fabsf(out_ref[i]) + 1.0f;
            if (diff > TOL * mag) all_match = 0;
        }
    }
    TEST_ASSERT(all_match, "BF16 batched matmul matches N single-vector calls");

    /* ROADMAP 3.18: one token through parallel_matmul_bf16_tokens (the
     * one-row classifier, its own task in groups of 4 rows) has the bits of
     * the same token in a batched call. n = 93: an AVX-512 chain, an 8-lane
     * remainder and a tail. d = 1..13 and 37: every last group of 1 to 4
     * rows, and a 3-thread pool's uneven splits. The ISA branch is the
     * build's (a `make dist` binary picks its copy by TN_CPU_DISABLE). */
    {
        enum { N1 = 93, D1 = 37, T1 = 5 };
        static tn_u16 w1[D1 * N1];
        static float x1[T1 * N1], all[T1 * D1], one[D1];
        fill_bf16_safe(w1, D1 * N1, 777);
        fill_floats(x1, T1 * N1, 888);
        ThreadPool *tp = threadpool_create(3);
        int same = 1;
        for (int d1 = 1; d1 <= D1; d1 = d1 == 13 ? D1 : d1 + 1)
            for (int p = 0; p < 2; p++) {
                parallel_matmul_bf16_tokens(all, x1, w1, N1, d1, T1, p ? tp : NULL);
                for (int k = 0; k < T1; k++) {
                    parallel_matmul_bf16_tokens(one, x1 + (size_t)k * N1, w1, N1, d1, 1,
                                                p ? tp : NULL);
                    same &= memcmp(one, all + (size_t)k * d1, (size_t)d1 * sizeof(float)) == 0;
                }
            }
        threadpool_destroy(tp);
        TEST_ASSERT(same, "BF16 tokens kernel: one token == the same token in 5 (bits)");
    }

    free(w); free(x); free(out_batch); free(out_ref);
}

/* ── INT8 (block-quantized) batched vs. N single-vector reference calls ──── */
/* Bit for bit (ROADMAP 3.18, row 3-65) where parallel_matmul_i8_tokens runs
 * (no AVX-512): n = 85 has a last block of 21 (an 8-lane part and a scalar
 * tail), and 5 tokens a last tile of one. With AVX-512 the batched kernel
 * keeps its own order (row 3-65's AVX-512 INT8 leg): within TOL there. */
static void test_i8_batch_matches_single(void) {
    /* 2, 5 and 11 tokens: a partial tile alone, and whole tiles plus one. */
    static const int counts[3] = { 2, 5, 11 };
    int n = 85, d = 6, n_tokens = 11;
    int n_blocks = (n + TN_CLS_QUANT_BLOCK - 1) / TN_CLS_QUANT_BLOCK;

    tn_u8 *w = (tn_u8 *)malloc((size_t)n * d);
    for (int i = 0; i < n * d; i++) w[i] = (tn_u8)((i * 37 + 5) & 0xFF);

    float *scales = (float *)malloc((size_t)d * n_blocks * sizeof(float));
    for (int i = 0; i < d * n_blocks; i++) scales[i] = 0.01f + 0.001f * (float)i;

    float *x = (float *)malloc((size_t)n_tokens * n * sizeof(float));
    fill_floats_full(x, n_tokens * n, 777);

    float *out_batch = (float *)malloc((size_t)n_tokens * d * sizeof(float));
    float *out_ref = (float *)malloc((size_t)d * sizeof(float));
    const int same_order = parallel_matmul_i8_tokens(out_ref, x, w, scales, n, 1, 1, NULL);
    int all_match = 1;
    for (int c = 0; c < 3; c++) {
        tn_matmul_i8_batch(out_batch, x, w, scales, n, d, counts[c], NULL);
        for (int k = 0; k < counts[c]; k++) {
            parallel_matmul_i8(out_ref, x + (size_t)k * n, w, scales, n, d, NULL);
            for (int i = 0; i < d; i++) {
                const float got = out_batch[(size_t)k * d + i];
                if (same_order ? memcmp(&got, &out_ref[i], sizeof(got)) != 0
                               : fabsf(out_ref[i] - got) > TOL)
                    all_match = 0;
            }
        }
    }
    if (same_order)
        TEST_ASSERT(all_match, "INT8 batched matmul has the bits of N single-vector calls");
    else
        TEST_ASSERT(all_match, "INT8 batched matmul matches N single-vector calls (AVX-512: "
                               "its own order, row 3-65)");
    tn_matmul_i8_batch(out_batch, x, w, scales, n, d, 1, NULL);
    parallel_matmul_i8(out_ref, x, w, scales, n, d, NULL);
    TEST_ASSERT(memcmp(out_batch, out_ref, (size_t)d * sizeof(float)) == 0,
                "a one-token INT8 batched call has the single call's bits (every ISA)");

    free(w); free(scales); free(x); free(out_batch); free(out_ref);
}

/* ── INT4 (packed, block-quantized) batched vs. N single-vector calls ────── */
/* Bit for bit, as the INT8 case (an odd n: a last packed byte half used). */
static void test_i4_batch_matches_single(void) {
    static const int counts[3] = { 2, 5, 11 };
    int n = 85, d = 6, n_tokens = 11;
    int n_blocks = (n + TN_CLS_QUANT_BLOCK - 1) / TN_CLS_QUANT_BLOCK;
    size_t row_bytes = ((size_t)n + 1) / 2;

    tn_u8 *w = (tn_u8 *)malloc((size_t)d * row_bytes);
    for (size_t i = 0; i < (size_t)d * row_bytes; i++) w[i] = (tn_u8)((i * 53 + 3) & 0xFF);

    float *scales = (float *)malloc((size_t)d * n_blocks * sizeof(float));
    for (int i = 0; i < d * n_blocks; i++) scales[i] = 0.02f + 0.002f * (float)i;

    float *x = (float *)malloc((size_t)n_tokens * n * sizeof(float));
    fill_floats_full(x, n_tokens * n, 888);

    float *out_batch = (float *)malloc((size_t)n_tokens * d * sizeof(float));
    float *out_ref = (float *)malloc((size_t)d * sizeof(float));
    int all_match = 1;
    for (int c = 0; c < 3; c++) {
        tn_matmul_i4_batch(out_batch, x, w, scales, n, d, counts[c], NULL);
        for (int k = 0; k < counts[c]; k++) {
            parallel_matmul_i4(out_ref, x + (size_t)k * n, w, scales, n, d, NULL);
            all_match &= memcmp(out_ref, out_batch + (size_t)k * d,
                                (size_t)d * sizeof(float)) == 0;
        }
    }
    TEST_ASSERT(all_match, "INT4 batched matmul has the bits of N single-vector calls");

    free(w); free(scales); free(x); free(out_batch); free(out_ref);
}

/* ── n_tokens == 1 degenerates cleanly (sanity edge case) ─────────────────── */
static void test_batch_single_token_edge_case(void) {
    int n = 32, d = 5;
    float scale = 1.0f;

    tn_i8 weights[32 * 5];
    fill_ternary(weights, n * d, 999);
    size_t row_bytes = packed_bytes(n);
    tn_u8 *packed = (tn_u8 *)calloc(d * row_bytes, 1);
    for (int i = 0; i < d; i++)
        for (int j = 0; j < n; j++)
            pack_ternary(&packed[i * row_bytes], j, weights[i * n + j]);

    float x[32];
    fill_floats(x, n, 1010);

    float out_batch[5], out_ref[5];
    tn_ternary_matmul_packed_batch(out_batch, x, packed, n, d, scale, 1, NULL);
    ternary_matmul_packed(out_ref, x, packed, n, d, &scale, 0);

    int all_match = 1;
    for (int i = 0; i < d; i++)
        if (fabsf(out_ref[i] - out_batch[i]) > TOL) all_match = 0;
    TEST_ASSERT(all_match, "n_tokens=1 batched call matches the single-vector call");

    free(packed);
}

/* ── Tiled GEMM (8+ tokens): the same bits as one tn_vec_dot per pair ─────
 * The CPU backend promises a row the same bits at any row count, so the
 * tiled path must sum each pair as tn_vec_dot does: bits, not a tolerance.
 * A tolerance check against a double sum guards both. n = 83 runs the SIMD
 * loop and a scalar tail; d = 13 and 11 tokens leave partial tiles; 70
 * rows with a 3-thread pool give several row blocks. */
#if TN_HAS_AVX2
extern float vec_dot_avx2(const float *a, const float *b, int n);
#endif
#if TN_HAS_AVX512
extern float vec_dot_avx512(const float *a, const float *b, int n);
#endif

/* f16: 0 F32 weights, 1 F16, 2 BF16 (WEIGHT_TYPE_BF16 projections). */
static int tiled_case(int n, int d, int n_tokens, ThreadPool *tp, int f16) {
    tn_u16 *w16 = (tn_u16 *)malloc((size_t)n * d * sizeof(tn_u16));
    float *w32 = (float *)malloc((size_t)n * d * sizeof(float));
    float *x = (float *)malloc((size_t)n_tokens * n * sizeof(float));
    float *got = (float *)malloc((size_t)n_tokens * d * sizeof(float));
    float *want = (float *)malloc((size_t)n_tokens * d * sizeof(float));
    /* BF16: the F16 values' range, truncated (fill_bf16_safe's 2^-7..2^8
     * cancels past the double-sum tolerance below). */
    fill_f16_safe(w16, n * d, 4242);
    for (int i = 0; i < n * d; i++) {
        w32[i] = tn_f16_to_f32(w16[i]);
        if (f16 == 2) {
            uint32_t u;
            memcpy(&u, &w32[i], 4);
            w16[i] = (tn_u16)(u >> 16);
            u &= 0xFFFF0000u;
            memcpy(&w32[i], &u, 4);
        }
    }
    fill_floats(x, n_tokens * n, 4343);
    if (f16 == 2) tn_matmul_bf16w_batch(got, x, w16, n, d, n_tokens, tp);
    else if (f16) tn_matmul_f16_batch(got, x, w16, n, d, n_tokens, tp);
    else     tn_matmul_f32_batch(got, x, w32, n, d, n_tokens, tp);
    /* F16 where the one-row kernel is its own (AVX+F16C below AVX2, RVV):
     * the batched path's pairs are that kernel's (tn_f16_row_dot, row 3-61),
     * not tn_vec_dot's. */
    const TnF16RowDot f16_dot = f16 == 1 ? tn_f16_row_dot() : NULL;
    for (int t = 0; t < n_tokens; t++)
        for (int i = 0; i < d; i++)
            want[(size_t)t * d + i] =
                f16_dot ? f16_dot(w16 + (size_t)i * n, x + (size_t)t * n, n)
                        : tn_vec_dot(w32 + (size_t)i * n, x + (size_t)t * n, n);
    int same = memcmp(got, want, (size_t)n_tokens * d * sizeof(float)) == 0;
    /* And near a double-precision scalar sum, so the row path and the
     * tiled one cannot agree on a wrong answer. The bound grows with n: a
     * float sum's rounding does (the scalar tn_vec_dot over 7157 terms). */
    const double tol = TOL * (n > 1000 ? n / 1000.0 : 1.0);
    for (int t = 0; same && t < n_tokens; t++)
        for (int i = 0; same && i < d; i++) {
            double ref = 0.0;
            for (int j = 0; j < n; j++) ref += (double)w32[(size_t)i * n + j] * x[(size_t)t * n + j];
            same = fabs((double)got[(size_t)t * d + i] - ref) <= tol * (fabs(ref) + 1.0);
        }
    free(w16); free(w32); free(x); free(got); free(want);
    return same;
}

/* BF16 rows are widened to F32 exactly (each value the high half of its
 * F32), for every bit pattern, NaNs and infinities included: row i holds
 * BF16 value i at column i % 7 and zeros elsewhere, x is all ones, and
 * 3 tokens keep the batched kernel on its row path (bf16_row_to_f32), so
 * each output is the one widened value (zeros add nothing; -0 sums to +0). */
static void test_bf16_widen_every_value(void) {
    const int n = 7, d = 65536, n_tokens = 3;
    tn_u16 *w = (tn_u16 *)calloc((size_t)n * d, sizeof(tn_u16));
    float *x = (float *)malloc((size_t)n_tokens * n * sizeof(float));
    float *out = (float *)malloc((size_t)n_tokens * d * sizeof(float));
    for (int i = 0; i < d; i++) w[(size_t)i * n + i % n] = (tn_u16)i;
    for (int j = 0; j < n_tokens * n; j++) x[j] = 1.0f;
    tn_matmul_bf16w_batch(out, x, w, n, d, n_tokens, NULL);
    int bad = 0;
    for (int t = 0; t < n_tokens; t++)
        for (int i = 0; i < d; i++) {
            const uint32_t u = (uint32_t)i << 16;
            float want;
            memcpy(&want, &u, sizeof(want));
            const float got = out[(size_t)t * d + i];
            if (want != want) bad += got == got;   /* a NaN stays a NaN */
            else if (want == 0.0f) bad += got != 0.0f;
            else bad += memcmp(&got, &want, sizeof(got)) != 0;
        }
    if (bad) printf("  %d of %d widened values wrong\n", bad, n_tokens * d);
    TEST_ASSERT(bad == 0, "every BF16 value widens to the F32 with it as the high half");
    free(w); free(x); free(out);
}

static void test_tiled_gemm_same_bits(void) {
    ThreadPool *tp = threadpool_create(3);
    int ok = 1;
    for (int f16 = 0; f16 < 3; f16++) {
        ok &= tiled_case(83, 13, 3, NULL, f16);   /* below the tiled path: the row kernel */
        ok &= tiled_case(83, 13, 11, NULL, f16);
        ok &= tiled_case(83, 70, 8, tp, f16);
        ok &= tiled_case(64, 70, 37, tp, f16);
        ok &= tiled_case(5, 9, 9, NULL, f16);
        ok &= tiled_case(93, 12, 9, NULL, f16);   /* AVX-512: 16-lane loop, one 8-lane step, tail */
        ok &= tiled_case(40, 12, 9, tp, f16);
        ok &= tiled_case(700, 13, 37, tp, f16);   /* 33 tokens a block: two token blocks */
        /* Past 4096 columns, panels of 1024 that carry the accumulators
         * (2026-12-02; forced: these tokens fit any L3): a short last panel
         * with the 8-lane step and the tail, and whole panels only. */
        setenv("DAVROS_TEST_GEMM_PANELS", "1", 1);
        ok &= tiled_case(4096 + 1000 + 13, 9, 10, tp, f16);
        ok &= tiled_case(5 * 1024, 6, 8, NULL, f16);
        unsetenv("DAVROS_TEST_GEMM_PANELS");
        ok &= tiled_case(4096 + 1000 + 13, 9, 10, tp, f16);
    }
    TEST_ASSERT(ok, "F16/BF16/F32 batched matmul, any token count: same bits as tn_vec_dot per pair");
    /* The tiled kernel must have run, or the comparison proved nothing. */
    int tiled_form = 0;
#if TN_HAS_AVX512
    tiled_form |= tn_vec_dot == vec_dot_avx512;
#endif
#if TN_HAS_AVX2
    tiled_form |= tn_vec_dot == vec_dot_avx2;
#elif TN_HAS_NEON
    tiled_form |= tn_vec_dot == vec_dot;
#endif
    if (tiled_form) {
        float w[16] = { 1 }, x[8 * 16] = { 0 }, out[8];
        TEST_ASSERT(tn_gemm_tiled_f32(out, x, w, 16, 1, 8, NULL) == 1,
                    "the tiled kernel runs at 8 tokens on this build");
        TEST_ASSERT(tn_gemm_tiled_f32(out, x, w, 16, 1, 7, NULL) == 0,
                    "and leaves 7 tokens to the row kernel");
    }
    if (tp) threadpool_destroy(tp);
}

/* One row of F16 or BF16 weights through the projection dispatch has the
 * bits a batched step gives that row (2026-12-02, ROADMAP 3.18): both sum
 * in tn_vec_dot's order. n = 93 runs the 16-lane, 8-lane and tail parts;
 * d = 7 a last group of three rows. Where no one-row tile runs (row 3-61),
 * both run tn_f16_row_dot()'s kernel (AVX+F16C below AVX2, RVV) or
 * tn_vec_dot's order (the scalar loop, TN_FORCE_BACKEND=scalar). */
static void test_one_row_f16_matches_batch(void) {
    const int n = 93, d = 7, n_tokens = 9;
    ThreadPool *tp = threadpool_create(3);
    tn_u16 *w = (tn_u16 *)malloc((size_t)n * d * sizeof(tn_u16));
    float *x = (float *)malloc((size_t)n_tokens * n * sizeof(float));
    float *batch = (float *)malloc((size_t)n_tokens * d * sizeof(float));
    float one[7];
    int ok = 1;
    for (int bf16 = 0; bf16 < 2; bf16++) {
        fill_f16_safe(w, n * d, 5151u + (unsigned)bf16);
        if (bf16)
            for (int i = 0; i < n * d; i++) {
                const float f = tn_f16_to_f32(w[i]);
                uint32_t u;
                memcpy(&u, &f, 4);
                w[i] = (tn_u16)(u >> 16);
            }
        fill_floats(x, n_tokens * n, 5252u);
        const int wt = bf16 ? WEIGHT_TYPE_BF16 : WEIGHT_TYPE_F16;
        tn_dense_matmul_dispatch_batch(batch, x, (const tn_i8 *)w, wt, n, d, n_tokens, tp);
        for (int t = 0; t < n_tokens; t++) {
            tn_dense_matmul_dispatch(one, x + (size_t)t * n, (const tn_i8 *)w, wt, n, d,
                                     t % 2 ? tp : NULL);
            ok &= memcmp(one, batch + (size_t)t * d, sizeof(one)) == 0;
        }
    }
    TEST_ASSERT(ok, "one F16/BF16 row has the bits of the same row in a batched step");
    free(w); free(x); free(batch);
    threadpool_destroy(tp);
}

/* The attention tiles (math/attn_tile.h, 2026-12-02): every score equals
 * tn_vec_dot * scale and every output the per-key tn_vec_saxpy loop, bit
 * for bit, at head_dim 64, 128, 80 and 16 (the generic offsets, a last
 * column piece of 16), with key counts off 16 and query counts off the
 * value tile's 6. Scores of zero vectors check the row dot's -0 to +0. */
static void test_attn_tiles_same_bits(void) {
    static const int hds[4] = { 64, 128, 80, 16 };
    enum { NQ = 13, NK = 37 };
    if (!tn_attn_tile_ok(64)) {
        printf("  (no attention tiles here) skipped\n");
        return;
    }
    TEST_ASSERT(!tn_attn_tile_ok(72), "head_dim 72 (not a multiple of 16) has no tile");
    int ok_s = 1, ok_v = 1;
    for (int c = 0; c < 4; c++) {
        const int hd = hds[c];
        static float Q[NQ * 128], K[NK * 128], V[NK * 128], S[NQ * 48], O[NQ * 128], R[128];
        fill_floats(Q, NQ * hd, 77u + (unsigned)hd);
        fill_floats(K, NK * hd, 78u + (unsigned)hd);
        fill_floats(V, NK * hd, 79u + (unsigned)hd);
        memset(Q + 3 * hd, 0, (size_t)hd * sizeof(float));   /* query 3: -0 * x sums */
        for (int i = 0; i < hd; i++) K[5 * hd + i] = -0.0f;
        /* Query 4 x key 6: every product underflows to -0 in the FMA, so
         * the 16-lane sums are -0, and tn_vec_dot's empty 8-lane step adds
         * +0 (review w8-cpuk-2 F4: the tiles must too). */
        for (int i = 0; i < hd; i++) {
            Q[4 * hd + i] = 1e-30f;
            K[6 * hd + i] = -1e-30f;
        }
        tn_attn_tile_scores(S, 48, Q, NQ, K, NK, hd, 0.125f);
        for (int q = 0; q < NQ; q++)
            for (int j = 0; j < NK; j++) {
                const float want = tn_vec_dot(Q + q * hd, K + j * hd, hd) * 0.125f;
                if (memcmp(&want, &S[q * 48 + j], sizeof want) != 0) ok_s = 0;
            }
        fill_floats(O, NQ * hd, 80u + (unsigned)hd);
        float O0[NQ * 128];
        memcpy(O0, O, sizeof(O0));
        tn_attn_tile_values(O, (size_t)hd, S, 48, NQ, V, (size_t)hd, NK, hd);
        for (int q = 0; q < NQ; q++) {
            memcpy(R, O0 + q * hd, (size_t)hd * sizeof(float));
            for (int j = 0; j < NK; j++) tn_vec_saxpy(R, S[q * 48 + j], V + j * hd, hd);
            if (memcmp(R, O + q * hd, (size_t)hd * sizeof(float)) != 0) ok_v = 0;
        }
    }
    TEST_ASSERT(ok_s, "attention score tile == tn_vec_dot * scale (bits)");
    TEST_ASSERT(ok_v, "attention value tile == tn_vec_saxpy per key in order (bits)");
}

/* A forced scalar backend reaches the F16 one-row paths (row 3-61): with
 * TN_FORCE_BACKEND=scalar set for tn_simd_init() and unset right after, as
 * the --isolate-engine device process does, tn_cpu_force_scalar() holds,
 * and a lone F16 row through the dispatch (and, where parallel_matmul_f16
 * has no compile-time vector branch, a direct call) has the bits of the
 * widened row through tn_vec_dot. A later tn_simd_init() without the
 * variable clears it. The caller's TN_FORCE_BACKEND is restored after. */
static void test_forced_scalar_reaches_f16(void) {
    const int n = 93, d = 7;
    char saved[32] = "";
    const char *env = getenv("TN_FORCE_BACKEND");
    if (env) snprintf(saved, sizeof(saved), "%s", env);
    tn_u16 w[93 * 7];
    float x[93], row[93], want[7], got[7];
    fill_f16_safe(w, n * d, 6161u);
    fill_floats(x, n, 6262u);
    ThreadPool *tp = threadpool_create(3);

    setenv("TN_FORCE_BACKEND", "scalar", 1);
    tn_simd_init();
    unsetenv("TN_FORCE_BACKEND");
    TEST_ASSERT(tn_cpu_force_scalar(), "tn_simd_init() records a forced scalar backend");
    for (int i = 0; i < d; i++) {
        for (int j = 0; j < n; j++) row[j] = tn_f16_to_f32(w[i * n + j]);
        want[i] = tn_vec_dot(row, x, n);
    }
    int ok = 1;
    for (int pool = 0; pool < 2; pool++) {
        tn_dense_matmul_dispatch(got, x, (const tn_i8 *)w, WEIGHT_TYPE_F16, n, d,
                                 pool ? tp : NULL);
        ok &= memcmp(got, want, sizeof(got)) == 0;
    }
    TEST_ASSERT(ok, "forced scalar: a lone F16 row through the dispatch == tn_vec_dot (bits)");
#if !TN_HAS_AVX2 && !TN_HAS_NEON
    parallel_matmul_f16(got, x, w, n, d, tp);
    TEST_ASSERT(memcmp(got, want, sizeof(got)) == 0,
                "forced scalar: parallel_matmul_f16 == tn_vec_dot (bits)");
#endif

    tn_simd_init();
    TEST_ASSERT(!tn_cpu_force_scalar(), "a tn_simd_init() without the variable clears it");
    if (saved[0]) setenv("TN_FORCE_BACKEND", saved, 1);
    tn_simd_init();
    threadpool_destroy(tp);
}

int main(void) {
    /* The 2026-09-24 SIMD rewrite of the batched kernels routes their
     * per-token dot products through tn_vec_dot (math/simd_dispatch.h), a
     * function pointer that stays NULL until tn_simd_init() runs -- matching
     * the same requirement test_forward.c/test_forward_batch.c/
     * test_threading.c already have for exercising SIMD-dispatched code. */
    tn_simd_init();

    RUN_TEST(test_ternary_batch_matches_single);
    RUN_TEST(test_f16_batch_matches_single);
    RUN_TEST(test_f16_gemv_matches_reference);
    RUN_TEST(test_bf16_batch_matches_single);
    RUN_TEST(test_bf16_widen_every_value);
    RUN_TEST(test_i8_batch_matches_single);
    RUN_TEST(test_i4_batch_matches_single);
    RUN_TEST(test_batch_single_token_edge_case);
    RUN_TEST(test_tiled_gemm_same_bits);
    RUN_TEST(test_one_row_f16_matches_batch);
    RUN_TEST(test_attn_tiles_same_bits);
    RUN_TEST(test_forced_scalar_reaches_f16);
    TEST_SUMMARY();
}
