/*
 * tests/test_quant_nvfp4_iq2.c — 2026-11-17, the Nemotron-H weight formats.
 *
 * Expected values come from llama.cpp 7d7f028 itself: .agent's
 * ggml_quant_ref.c builds the same inputs, links ggml-base/ggml-cpu and
 * prints to_float / vec_dot results (floki, AVX2 build).
 *
 *  1. NVFP4 dequant (with the special UE4M3 scale bytes 0x00, 0x7F, 0x80,
 *     0xFF, subnormals) is bit-identical to dequantize_row_nvfp4.
 *  2. NVFP4 x Q8_0 dot: the AVX2 kernel is bit-identical to
 *     ggml_vec_dot_nvfp4_q8_0; the scalar kernel agrees within float
 *     summation order; both equal sum(dequant * activation).
 *  3. IQ2_XXS x Q8K dot: the same against ggml_vec_dot_iq2_xxs_q8_K, and
 *     against this engine's IQ2_XXS dequant.
 *  4. parallel_matmul_nvfp4: a token's row equals its single-token result
 *     and the per-tensor scale multiplies it.
 */
#include "test_harness.h"
#include "core/f16.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "core/platform.h"
#include "math/matmul_iq2xxs.h"
#include "math/matmul_nvfp4.h"
#include "math/q8_0_act.h"
#include "threading/thread_pool.h"
#include <stdint.h>
#include <string.h>

static void ref_fill(uint8_t *b, size_t n, uint32_t seed) {
    uint32_t s = seed;
    for (size_t i = 0; i < n; i++) { s ^= s << 13; s ^= s >> 17; s ^= s << 5; b[i] = (uint8_t)(s >> 24); }
}
static uint64_t fnv(const float *y, size_t n) {
    uint64_t h = 1469598103934665603ull;
    for (size_t i = 0; i < n; i++) {
        uint32_t u; memcpy(&u, &y[i], 4);
        for (int k = 0; k < 4; k++) { h ^= (u >> (8 * k)) & 0xff; h *= 1099511628211ull; }
    }
    return h;
}
/* fp16 bits of an activation scale in [2^-8, 2^-4) */
static uint16_t act_d16(uint8_t a, uint8_t b) {
    return (uint16_t)(((7 + (a & 3)) << 10) | ((a >> 2) << 4) | (b & 15));
}

#define NB_NV 16   /* NVFP4 blocks per row: 1024 weights */
#define NB_IQ 4    /* IQ2_XXS super-blocks per row: 1024 weights */

static void test_nvfp4_dequant(void) {
    uint8_t w[NB_NV * TN_NVFP4_BYTES];
    float y[NB_NV * 64];
    ref_fill(w, sizeof(w), 0x4e5646u);
    static const uint8_t special[8] = { 0x00, 0x7F, 0x80, 0xFF, 0x01, 0x07, 0x08, 0x78 };
    for (int i = 0; i < 8; i++) w[36 * i + (i & 3)] = special[i];
    TEST_ASSERT(gguf_dequant(y, w, GGUF_TYPE_NVFP4, NB_NV * 64) == 0, "NVFP4 has a decoder");
    TEST_ASSERT(fnv(y, NB_NV * 64) == 0xf81776ea4dba7090ull,
                "NVFP4 dequant: 1024 floats bit-identical to llama.cpp");
    TEST_ASSERT(y[393] == 0x1p-5f && y[524] == 0x1.8p+2f && y[917] == 0x1.cp+10f,
                "NVFP4 dequant spot values == llama.cpp");
    TEST_ASSERT(gguf_type_bpe(GGUF_TYPE_NVFP4) == 36.0f / 64.0f, "NVFP4 is 36 bytes per 64");
}

/* The activations ggml_quant_ref.c builds, as this engine's blocks. */
static void nv_acts(TnQ8_0ActBlock *a, uint32_t seed) {
    uint8_t raw[2 * NB_NV * 34];
    ref_fill(raw, sizeof(raw), 0x2000u + seed);
    for (int b = 0; b < 2 * NB_NV; b++) {
        a[b].d = tn_f16_to_f32(act_d16(raw[34 * b], raw[34 * b + 1]));
        a[b].s = 0.0f;
        for (int i = 0; i < 32; i++) {
            int8_t v = (int8_t)raw[34 * b + 2 + i];
            a[b].qs[i] = v == -128 ? -127 : v;
        }
    }
}

static void test_nvfp4_dot(void) {
    static const float want[4] = { -0x1.09c3b2p+16f, 0x1.df67ap+13f, 0x1.b9821p+12f, 0x1.4e3e7ap+12f };
    for (uint32_t seed = 1; seed <= 4; seed++) {
        uint8_t w[NB_NV * TN_NVFP4_BYTES];
        TnQ8_0ActBlock a[2 * NB_NV];
        float y[NB_NV * 64];
        ref_fill(w, sizeof(w), 0x1000u + seed);
        nv_acts(a, seed);
        const float got = tn_dot_nvfp4_q8_0(w, a, NB_NV);
        const float sc = tn_dot_nvfp4_q8_0_scalar(w, a, NB_NV);
        gguf_dequant_nvfp4(y, w, NB_NV * 64);
        double ref = 0.0;
        for (int i = 0; i < NB_NV * 64; i++) ref += (double)y[i] * a[i / 32].qs[i % 32] * a[i / 32].d;
#if TN_HAS_AVX2
        TEST_ASSERT(got == want[seed - 1], "NVFP4 AVX2 dot bit-identical to llama.cpp");
#endif
        TEST_ASSERT(fabsf(got - want[seed - 1]) <= 1e-6f * fabsf(want[seed - 1]),
                    "NVFP4 dot == llama.cpp within summation order");
        TEST_ASSERT(fabsf(sc - got) <= 1e-6f * fabsf(got), "NVFP4 scalar dot == SIMD dot");
        TEST_ASSERT(fabs(ref - got) <= 1e-5 * fabs(ref), "NVFP4 dot == dequant . activation");
    }
}

static void iq_case(uint8_t *w, TnQ8KActBlock *a, uint32_t seed) {
    ref_fill(w, NB_IQ * TN_IQ2XXS_BYTES, 0x3000u + seed);
    for (int b = 0; b < NB_IQ; b++) {
        uint16_t d = act_d16(w[66 * b], w[66 * b + 1]);
        memcpy(w + 66 * b, &d, 2);
    }
    uint8_t raw[NB_IQ * 292];
    ref_fill(raw, sizeof(raw), 0x4000u + seed);
    for (int b = 0; b < NB_IQ; b++) {
        a[b].d = (float)(1 + (raw[292 * b] & 63)) / 4096.0f;
        for (int i = 0; i < 256; i++) {
            int8_t v = (int8_t)raw[292 * b + 4 + i];
            a[b].qs[i] = v == -128 ? -127 : v;
        }
        for (int j = 0; j < 16; j++) {
            int sum = 0;
            for (int i = 0; i < 16; i++) sum += a[b].qs[16 * j + i];
            a[b].bsums[j] = (int16_t)sum;
        }
    }
}

/* IQ1_S (2026-12-03, row 5-106): the dot against dequantize-then-dot, and
 * the AVX2 form against the plain C one (exact integer sums, one float
 * expression, so the same bits). Random blocks: both delta signs and every
 * scale occur. */
static void test_iq1s_dot(void) {
    for (uint32_t seed = 1; seed <= 8; seed++) {
        uint8_t w[NB_IQ * TN_IQ1S_BYTES], scratch[NB_IQ * TN_IQ2XXS_BYTES];
        TnQ8KActBlock a[NB_IQ];
        float y[NB_IQ * 256];
        iq_case(scratch, a, seed);   /* the activations; IQ1_S bytes below */
        ref_fill(w, sizeof(w), 0x5000u + seed);
        for (int b = 0; b < NB_IQ; b++) {
            const uint16_t d = act_d16(w[50 * b], w[50 * b + 1]);
            memcpy(w + 50 * b, &d, 2);
        }
        const float got = tn_dot_iq1s_q8k(w, a, NB_IQ);
        gguf_dequant_iq1_s(y, w, NB_IQ * 256);
        double ref = 0.0, mag = 0.0;
        for (int i = 0; i < NB_IQ * 256; i++) {
            const double p = (double)y[i] * a[i / 256].qs[i % 256] * a[i / 256].d;
            ref += p;
            mag += fabs(p);
        }
        TEST_ASSERT(fabs(ref - got) <= 1e-5 * mag, "IQ1_S dot == dequant . activation");
    }
}

/* Pack digits t[k] (0, 1, 2 for -1, 0, 1) as llama.cpp's
 * quantize_row_tq1_0_ref does: weight m + 32 n of the first 160 in byte m,
 * 160 + m + 16 n in byte 32 + m, 240 + j + 4 n in qh byte j; digit n first
 * (most significant), then ceil(q * 256 / 243). */
static uint8_t tq1_pack(const uint8_t *t, int n_digits, int stride) {
    unsigned q = 0;
    for (int n = 0; n < n_digits; n++) q = q * 3 + t[n * stride];
    for (int n = n_digits; n < 5; n++) q *= 3;
    return (uint8_t)((q * 256 + 242) / 243);
}

/* TQ1_0 (2026-12-03, row 5-106): dequant recovers llama.cpp-packed
 * ternary weights exactly, and the dot equals dequant . activation. */
static void test_tq1_0(void) {
    for (uint32_t seed = 1; seed <= 4; seed++) {
        uint8_t w[NB_IQ * TN_TQ1_0_BYTES], scratch[NB_IQ * TN_IQ2XXS_BYTES], t[256];
        TnQ8KActBlock a[NB_IQ];
        float y[NB_IQ * 256];
        int exact = 1;
        iq_case(scratch, a, seed);
        for (int b = 0; b < NB_IQ; b++) {
            uint8_t *blk = w + TN_TQ1_0_BYTES * b;
            ref_fill(t, sizeof(t), 0x6000u + 16 * seed + (uint32_t)b);
            for (int k = 0; k < 256; k++) t[k] %= 3;
            for (int m = 0; m < 32; m++) blk[m] = tq1_pack(t + m, 5, 32);
            for (int m = 0; m < 16; m++) blk[32 + m] = tq1_pack(t + 160 + m, 5, 16);
            for (int j = 0; j < 4; j++) blk[48 + j] = tq1_pack(t + 240 + j, 4, 4);
            const uint16_t d = 0x3c00 - (uint16_t)(0x400 * b);   /* 1, 0.5, 0.25, ... */
            memcpy(blk + 52, &d, 2);
            gguf_dequant_tq1_0(y + 256 * b, blk, 256);
            for (int k = 0; k < 256; k++)
                exact &= y[256 * b + k] == (float)(t[k] - 1) / (float)(1 << b);
        }
        TEST_ASSERT(exact, "TQ1_0 dequant == llama.cpp-packed ternary weights");
        const float got = tn_dot_tq1_0_q8k(w, a, NB_IQ);
        double ref = 0.0;
        for (int i = 0; i < NB_IQ * 256; i++)
            ref += (double)y[i] * a[i / 256].qs[i % 256] * a[i / 256].d;
        TEST_ASSERT(fabs(ref - got) <= 1e-5 * fabs(ref) + 1e-6,
                    "TQ1_0 dot == dequant . activation");
    }
}

static void test_iq2xxs_dot(void) {
    static const float want[4] = { -0x1.a2ed74p+1f, -0x1.382414p+4f, -0x1.b0348cp+0f, 0x1.caeddp+0f };
    for (uint32_t seed = 1; seed <= 4; seed++) {
        uint8_t w[NB_IQ * TN_IQ2XXS_BYTES];
        TnQ8KActBlock a[NB_IQ];
        float y[NB_IQ * 256];
        iq_case(w, a, seed);
        const float got = tn_dot_iq2xxs_q8k(w, a, NB_IQ);
        const float sc = tn_dot_iq2xxs_q8k_scalar(w, a, NB_IQ);
        gguf_dequant_iq2_xxs(y, w, NB_IQ * 256);
        double ref = 0.0;
        for (int i = 0; i < NB_IQ * 256; i++) ref += (double)y[i] * a[i / 256].qs[i % 256] * a[i / 256].d;
#if TN_HAS_AVX2
        TEST_ASSERT(got == want[seed - 1], "IQ2_XXS AVX2 dot bit-identical to llama.cpp");
#endif
        TEST_ASSERT(fabsf(got - want[seed - 1]) <= 1e-6f * fabsf(want[seed - 1]),
                    "IQ2_XXS dot == llama.cpp within summation order");
        TEST_ASSERT(fabsf(sc - got) <= 1e-6f * fabsf(got), "IQ2_XXS scalar dot == SIMD dot");
        TEST_ASSERT(fabs(ref - got) <= 1e-5 * fabs(ref), "IQ2_XXS dot == dequant . activation");
    }
    /* The multi-vector dot (5-72): one row against 1 to 7 vectors (a tile
     * of 4 and each rest), every result the single dot's bits. */
    uint8_t w[NB_IQ * TN_IQ2XXS_BYTES];
    static TnQ8KActBlock acts[7][NB_IQ];
    for (uint32_t v = 0; v < 7; v++) iq_case(w, acts[v], 11 + v);
    iq_case(w, acts[0], 11);   /* the row of seed 11; acts[v] from seed 11 + v */
    const TnQ8KActBlock *ap[7];
    for (int v = 0; v < 7; v++) ap[v] = acts[v];
    int same = 1;
    for (int n = 1; n <= 7; n++) {
        float out[7];
        tn_dot_iq2xxs_q8k_multi(w, ap, n, NB_IQ, out);
        for (int v = 0; v < n; v++) same &= out[v] == tn_dot_iq2xxs_q8k(w, ap[v], NB_IQ);
    }
    TEST_ASSERT(same, "IQ2_XXS multi-vector dot: each vector the single dot's bits");
}

static void test_nvfp4_matmul(void) {
    enum { N = 256, D = 37, T = 7 };   /* a 4-token tile and a 3-token rest */
    static uint8_t w[D * (N / 64) * TN_NVFP4_BYTES];
    static float x[T * N], out[T * D], one[D];
    ref_fill(w, sizeof(w), 0x5150u);
    for (size_t b = 0; b < sizeof(w) / TN_NVFP4_BYTES; b++)   /* scales 2^-3 .. 2^1 */
        for (int s = 0; s < 4; s++) w[b * TN_NVFP4_BYTES + s] = (uint8_t)(0x20 + (w[b * TN_NVFP4_BYTES + s] & 0x1F));
    uint8_t xr[T * N];
    ref_fill(xr, sizeof(xr), 0x6160u);
    for (int i = 0; i < T * N; i++) x[i] = ((float)xr[i] - 128.0f) / 64.0f;
    ThreadPool *tp = threadpool_create(3);
    TEST_ASSERT(parallel_matmul_nvfp4(out, x, w, 0.5f, N, D, T, tp) == 0, "NVFP4 GEMM runs");
    int same = 1, close = 1;
    for (int k = 0; k < T; k++) {
        TEST_ASSERT(parallel_matmul_nvfp4(one, x + k * N, w, 0.5f, N, D, 1, NULL) == 0, "one token");
        for (int r = 0; r < D; r++) {
            if (one[r] != out[k * D + r]) same = 0;
            float y[N];
            gguf_dequant_nvfp4(y, w + (size_t)r * (N / 64) * TN_NVFP4_BYTES, N);
            /* the activation rounding error scales with sum |w x|, not the sum */
            double ref = 0.0, mag = 0.0;
            for (int i = 0; i < N; i++) {
                ref += (double)y[i] * x[k * N + i];
                mag += fabs((double)y[i] * x[k * N + i]);
            }
            if (fabs(0.5 * ref - out[k * D + r]) > 0.01 * 0.5 * mag) close = 0;
        }
    }
    TEST_ASSERT(same, "a token's NVFP4 rows do not depend on the batch");
    TEST_ASSERT(close, "NVFP4 GEMM == scale * dequant . x within activation rounding");
    TEST_ASSERT(parallel_matmul_nvfp4(out, x, w, 1.0f, 100, D, 1, NULL) == -1,
                "NVFP4 GEMM refuses n % 64 != 0");
    threadpool_destroy(tp);
}

int main(void) {
    RUN_TEST(test_nvfp4_dequant);
    RUN_TEST(test_nvfp4_dot);
    RUN_TEST(test_iq2xxs_dot);
    RUN_TEST(test_iq1s_dot);
    RUN_TEST(test_tq1_0);
    RUN_TEST(test_nvfp4_matmul);
    TEST_SUMMARY();
}
