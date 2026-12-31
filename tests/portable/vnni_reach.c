/*
 * tests/portable/vnni_reach.c: `make check-dist-vnni` links this with make dist's
 * objects.  On a CPU with AVX-512 VNNI the portable build must run the VNNI
 * kernels that a -march=native build runs; the kernel copies of
 * math/kernel_copies.h get no VNNI flag, so a kernel gated on the compile-time
 * macro alone is in none of them.  On any other CPU it prints a skip line.
 */
#include "../test_harness.h"
#include "math/cpu_features.h"
#include "math/kernel_copies.h"
#include "math/matmul_q2_0.h"
#include "math/matmul_q4k.h"

#define Q2_N 256
#define Q2_D 8
#define Q2_ROW (Q2_N / 128 * 34)

/* The public entry gives the VNNI kernel's floats, which are not the float
 * path's (it rounds x to int8). */
static void test_q2_0_runs_vnni(void) {
    uint8_t w[Q2_ROW * Q2_D];
    float x[Q2_N], got[Q2_D], want[Q2_D];
    for (int i = 0; i < Q2_ROW * Q2_D; i++) w[i] = (uint8_t)((i * 37 + 11) & 0x55);
    for (int b = 0; b < Q2_ROW * Q2_D; b += 34) { w[b] = 0x00; w[b + 1] = 0x3c; }   /* scale 1 */
    for (int i = 0; i < Q2_N; i++) x[i] = (float)((i * 17 + 3) % 23 - 11) * 0.37f;
    TEST_ASSERT(matmul_q2_0_uses_vnni(), "matmul_q2_0_uses_vnni() on a VNNI CPU");
    TEST_ASSERT(parallel_matmul_q2_0_vnni(want, x, w, Q2_N, Q2_D, NULL), "the kernel is built");
    parallel_matmul_q2_0(got, x, w, Q2_N, Q2_D, NULL);
    TEST_ASSERT(memcmp(got, want, sizeof(got)) == 0, "parallel_matmul_q2_0 runs the VNNI kernel");
}

static void test_q4k_runs_vnni(void) {
    TEST_ASSERT(tn_q4k_vnni_ok(), "tn_q4k_vnni_ok() on a VNNI CPU");
}

int main(void) {
    printf("model kernels: %s\n", tn_kernel_copy_name());
    TEST_ASSERT(tn_kernel_copy_level() != 0, "linked with the portable build's kernel copies");
    if (!tn_cpu_features_detect()->avx512vnni) {
        printf("(no AVX-512 VNNI on this CPU: the VNNI kernels) skipped\n");
    } else {
        RUN_TEST(test_q2_0_runs_vnni);
        RUN_TEST(test_q4k_runs_vnni);
    }
    TEST_SUMMARY();
}
