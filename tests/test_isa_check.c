#include "test_harness.h"
#include "core/isa_check.h"
#include "core/platform.h"
#include "math/cpu_features.h"
#include <stdlib.h>
#include <string.h>

/*
 * The start-up ISA check (core/isa_check.h).  TN_CPU_DISABLE stands in for
 * an older CPU: with AVX2 "missing", a build whose kernels use AVX2 must
 * refuse with a message naming it, and tn_cpu_features_detect() must not
 * offer the AVX2 or AVX-512 kernels.  The process-level path (the
 * constructor, exit 1 instead of SIGILL) is in tests/golden_regression.sh.
 */

static void test_this_cpu_passes(void) {
    char msg[1024] = "";
    unsetenv("TN_CPU_DISABLE");
    TEST_ASSERT(tn_isa_check(msg, (int)sizeof(msg)) == 0,
                "the CPU running the tests has every feature the build uses");
    TEST_ASSERT((tn_isa_needed() & ~tn_isa_cpu()) == 0, "needed is a subset of the CPU's set");
}

static void test_names(void) {
    char buf[256];
    TEST_ASSERT(strcmp(tn_isa_names(0, buf, (int)sizeof(buf)), "none") == 0, "empty mask: none");
    tn_isa_names(TN_ISA_AVX2 | TN_ISA_FMA, buf, (int)sizeof(buf));
    TEST_ASSERT(strcmp(buf, "FMA, AVX2") == 0, "names in bit order");
}

#if TN_ARCH_X86
static void test_disable_fires(void) {
    char msg[1024] = "";
    int needs_avx2 = (tn_isa_needed() & TN_ISA_AVX2) != 0;
    setenv("TN_CPU_DISABLE", "fma,AVX2", 1);
    TEST_ASSERT(!(tn_isa_cpu() & (TN_ISA_AVX2 | TN_ISA_FMA)), "TN_CPU_DISABLE drops the features");
    TEST_ASSERT(!(tn_isa_cpu() & TN_ISA_AVX512F), "no AVX2: no AVX-512 either");
    if (needs_avx2) {
        TEST_ASSERT(tn_isa_check(msg, (int)sizeof(msg)) == -1, "an AVX2 build refuses");
        TEST_ASSERT(strstr(msg, "lacks FMA, AVX2") != NULL, "the message names what is missing");
        TEST_ASSERT(strstr(msg, "make dist") != NULL, "the message says what runs");
    }
    setenv("TN_CPU_DISABLE", "sse4.1", 1);
    TEST_ASSERT(!(tn_isa_cpu() & TN_ISA_SSE41), "dotted names parse");
    setenv("TN_CPU_DISABLE", "avx", 1);
    TEST_ASSERT(!(tn_isa_cpu() & (TN_ISA_AVX2 | TN_ISA_F16C)), "no AVX: nothing that needs YMM");
    unsetenv("TN_CPU_DISABLE");
}

/* A build that needs nothing above x86-64-v2 (the portable build) cannot
 * send the user to the portable build. */
static void test_message_below_v2(void) {
    char msg[1024] = "";
    const uint32_t v2 = TN_ISA_SSE3 | TN_ISA_SSSE3 | TN_ISA_SSE41 | TN_ISA_SSE42 | TN_ISA_POPCNT;
    setenv("TN_CPU_DISABLE", "sse4.2,popcnt", 1);
    TEST_ASSERT(tn_isa_check_for(v2, msg, (int)sizeof(msg)) == -1, "a v2 build refuses");
    TEST_ASSERT(strstr(msg, "lacks SSE4.2, POPCNT") != NULL, "it names what is missing");
    TEST_ASSERT(strstr(msg, "below x86-64-v2") != NULL, "it says the CPU is below the floor");
    TEST_ASSERT(strstr(msg, "make dist") == NULL, "it does not point at the portable build");
    setenv("TN_CPU_DISABLE", "avx2", 1);
    TEST_ASSERT(tn_isa_check_for(v2 | TN_ISA_AVX2, msg, (int)sizeof(msg)) == -1,
                "an AVX2 build refuses");
    TEST_ASSERT(strstr(msg, "make dist") != NULL, "an AVX2 build points at the portable build");
    TEST_ASSERT(strstr(msg, "below x86-64-v2") == NULL, "and does not call the CPU below v2");
    unsetenv("TN_CPU_DISABLE");
}

/* The first call of tn_cpu_features_detect() caches its answer: this test
 * owns it, so it runs before anything else in the binary asks. */
static void test_features_masked(void) {
    setenv("TN_CPU_DISABLE", "avx2", 1);
    const TnCpuFeatures *f = tn_cpu_features_detect();
    TEST_ASSERT(!f->avx2 && !f->avx512f && !f->avx512vnni && !f->avx_vnni,
                "with AVX2 off, no AVX2/AVX-512/VNNI kernel set is offered");
    unsetenv("TN_CPU_DISABLE");
}
#endif

#if TN_ARCH_ARM
/* As test_features_masked: TN_CPU_DISABLE=dotprod takes the dotprod kernels
 * away on any AArch64 CPU, which the portable build's copy choice follows. */
static void test_dotprod_masked(void) {
    setenv("TN_CPU_DISABLE", "dotprod", 1);
    TEST_ASSERT(tn_isa_disabled() == TN_ISA_DOTPROD, "TN_CPU_DISABLE names DOTPROD");
    TEST_ASSERT(!tn_cpu_features_detect()->arm_dotprod, "with dotprod off, no dotprod kernels");
    unsetenv("TN_CPU_DISABLE");
}
#endif

int main(void) {
    printf("=== core/isa_check ===\n");
#if TN_ARCH_ARM
    RUN_TEST(test_dotprod_masked);
#endif
#if TN_ARCH_X86
    RUN_TEST(test_features_masked);
    RUN_TEST(test_disable_fires);
    RUN_TEST(test_message_below_v2);
#endif
    RUN_TEST(test_this_cpu_passes);
    RUN_TEST(test_names);
    TEST_SUMMARY();
}
