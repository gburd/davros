/*
 * tests/portable/vnni_reach.c: `make check-dist-vnni` links this with make dist's
 * objects.  On a CPU with AVX-512 VNNI the portable build must run the VNNI
 * kernels that a -march=native build runs; the kernel copies of
 * math/kernel_copies.h get no VNNI flag, so a kernel gated on the compile-time
 * macro alone is in none of them.  On any other CPU it prints a skip line and
 * checks that the public entries take their other path: one that ran the VNNI
 * kernel there would die with SIGILL.
 */
#include "../test_harness.h"
#include "core/gguf_quant.h"
#include "math/cpu_features.h"
#include "math/kernel_copies.h"
#include "math/matmul_q2_0.h"
#include "math/matmul_q4k.h"

#define Q2_N 256
#define Q2_D 8
#define Q2_ROW (Q2_N / 128 * 34)

static void fill_x(float *x, int n) {
    for (int i = 0; i < n; i++) x[i] = (float)((i * 17 + 3) % 23 - 11) * 0.37f;
}

static void fill_q2_0(uint8_t *w) {
    for (int i = 0; i < Q2_ROW * Q2_D; i++) w[i] = (uint8_t)((i * 37 + 11) & 0x55);
    for (int b = 0; b < Q2_ROW * Q2_D; b += 34) { w[b] = 0x00; w[b + 1] = 0x3c; }   /* scale 1 */
}

/* The public entry gives the VNNI kernel's floats, which are not the float
 * path's (it rounds x to int8). */
static void test_q2_0_runs_vnni(void) {
    uint8_t w[Q2_ROW * Q2_D];
    float x[Q2_N], got[Q2_D], want[Q2_D];
    fill_q2_0(w);
    fill_x(x, Q2_N);
    TEST_ASSERT(matmul_q2_0_uses_vnni(), "matmul_q2_0_uses_vnni() on a VNNI CPU");
    TEST_ASSERT(parallel_matmul_q2_0_vnni(want, x, w, Q2_N, Q2_D, NULL), "the kernel is built");
    parallel_matmul_q2_0(got, x, w, Q2_N, Q2_D, NULL);
    TEST_ASSERT(memcmp(got, want, sizeof(got)) == 0, "parallel_matmul_q2_0 runs the VNNI kernel");
}

static void test_q4k_runs_vnni(void) {
    TEST_ASSERT(tn_q4k_vnni_ok(), "tn_q4k_vnni_ok() on a VNNI CPU");
}

/* Without VNNI both Q2_0 entries give the float path's dots: the tolerance is
 * far below what rounding x to int8 moves them by. */
static void test_q2_0_float_path(void) {
    uint8_t w[Q2_ROW * Q2_D];
    float x[Q2_N], dec[Q2_N], one[Q2_D], two[2][Q2_D];
    float *outs[2] = { two[0], two[1] }, *xs[2] = { x, x };
    const uint8_t *ws[2] = { w, w };
    fill_q2_0(w);
    fill_x(x, Q2_N);
    parallel_matmul_q2_0(one, x, w, Q2_N, Q2_D, NULL);
    parallel_matmul_q2_0_batch(outs, xs, ws, Q2_N, Q2_D, 2, NULL);
    int ok = 1, ok_batch = 1;
    for (int r = 0; r < Q2_D; r++) {
        double want = 0.0;
        gguf_dequant_q2_0(dec, w + r * Q2_ROW, Q2_N);
        for (int i = 0; i < Q2_N; i++) want += (double)dec[i] * x[i];
        if (!(fabs(one[r] - want) < 1e-3)) ok = 0;
        if (!(fabs(two[0][r] - want) < 1e-3) || !(fabs(two[1][r] - want) < 1e-3)) ok_batch = 0;
    }
    TEST_ASSERT(ok, "parallel_matmul_q2_0 without VNNI gives the float dots");
    TEST_ASSERT(ok_batch, "parallel_matmul_q2_0_batch without VNNI gives the float dots");
}

#define Q4_NB 3
#define Q4_NT 9   /* the multi entry's groups of eight, four and a rest */

/* The Q4_K row entries with tn_q4k_vnni_ok()'s answer, against the dequantized
 * row times the quantized activations. */
static void test_q4k_row_entries(void) {
    uint8_t row[Q4_NB * 144];
    float x[Q4_NB * 256], dec[Q4_NB * 256], got[Q4_NT];
    TnQ8KActBlock act[Q4_NB];
    const TnQ8KActBlock *acts[Q4_NT];
    for (int i = 0; i < Q4_NB * 144; i++) row[i] = (uint8_t)(i * 37 + 11);
    for (int b = 0; b < Q4_NB * 144; b += 144) {   /* scale 2^-9, min 2^-8 */
        row[b] = 0x00; row[b + 1] = 0x18; row[b + 2] = 0x00; row[b + 3] = 0x1c;
    }
    fill_x(x, Q4_NB * 256);
    tn_quantize_q8k(act, x, Q4_NB);
    for (int t = 0; t < Q4_NT; t++) acts[t] = act;
    gguf_dequant_q4_k(dec, row, Q4_NB * 256);
    double want = 0.0, size = 0.0;
    for (int i = 0; i < Q4_NB * 256; i++) {
        const double p = (double)dec[i] * act[i / 256].d * act[i / 256].qs[i % 256];
        want += p;
        size += fabs(p);
    }
    const int vnni = tn_q4k_vnni_ok();
    TEST_ASSERT(fabs(tn_dot_q4k_row_q8k(row, act, Q4_NB, vnni) - want) < 1e-5 * size,
                "tn_dot_q4k_row_q8k gives the row's dot");
    tn_dot_q4k_row_q8k_multi(row, acts, Q4_NT, Q4_NB, vnni, got);
    int ok = 1;
    for (int t = 0; t < Q4_NT; t++) if (!(fabs(got[t] - want) < 1e-5 * size)) ok = 0;
    TEST_ASSERT(ok, "tn_dot_q4k_row_q8k_multi gives each token's dot");
}

int main(void) {
    printf("model kernels: %s\n", tn_kernel_copy_name());
    TEST_ASSERT(tn_kernel_copy_level() != 0, "linked with the portable build's kernel copies");
    if (!tn_cpu_features_detect()->avx512vnni) {
        printf("(no AVX-512 VNNI on this CPU: the VNNI kernels) skipped\n");
        TEST_ASSERT(!matmul_q2_0_uses_vnni() && !tn_q4k_vnni_ok(), "no VNNI kernel is chosen");
        RUN_TEST(test_q2_0_float_path);
    } else {
        RUN_TEST(test_q2_0_runs_vnni);
        RUN_TEST(test_q4k_runs_vnni);
    }
    RUN_TEST(test_q4k_row_entries);
    TEST_SUMMARY();
}
