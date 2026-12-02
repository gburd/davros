#ifndef DAVROS_CORE_ISA_CHECK_H
#define DAVROS_CORE_ISA_CHECK_H

/*
 * core/isa_check: the x86 instruction-set features this binary was built to
 * use, against the ones the CPU running it has.
 *
 * Code compiled with -mavx2 (or -march=native on an AVX2 host) dies with
 * SIGILL on a CPU without AVX2, often deep in a kernel after the model has
 * loaded.  isa_check.c runs at start-up, before main, and refuses to go on
 * when a feature the build needs is missing: it names the feature and says
 * what does run.  It is compiled for plain x86-64 so the check itself runs
 * on any 64-bit x86 CPU.  Off x86 everything here is a no-op.
 *
 * TN_CPU_DISABLE=avx2,fma,... (a test switch) makes the CPU look as if it
 * lacked the named features: the start-up check and tn_cpu_features_detect()
 * both see the reduced set.
 */

#include <stdint.h>

/* One bit per feature, in the order of the names in isa_check.c. */
enum {
    TN_ISA_SSE3 = 1u << 0,
    TN_ISA_SSSE3 = 1u << 1,
    TN_ISA_SSE41 = 1u << 2,
    TN_ISA_SSE42 = 1u << 3,
    TN_ISA_POPCNT = 1u << 4,
    TN_ISA_AVX = 1u << 5,
    TN_ISA_F16C = 1u << 6,
    TN_ISA_FMA = 1u << 7,
    TN_ISA_BMI1 = 1u << 8,
    TN_ISA_BMI2 = 1u << 9,
    TN_ISA_AVX2 = 1u << 10,
    TN_ISA_AVX512F = 1u << 11,
    TN_ISA_AVX512DQ = 1u << 12,
    TN_ISA_AVX512CD = 1u << 13,
    TN_ISA_AVX512BW = 1u << 14,
    TN_ISA_AVX512VL = 1u << 15,
    TN_ISA_AVX512VNNI = 1u << 16,
    TN_ISA_AVX512VBMI = 1u << 17,
    TN_ISA_AVX512BF16 = 1u << 18,
    TN_ISA_AVX512FP16 = 1u << 19,
    TN_ISA_AVXVNNI = 1u << 20,
    TN_ISA_DOTPROD = 1u << 21,   /* AArch64 SDOT/UDOT: TN_CPU_DISABLE only (tn_isa_disabled) */
    TN_ISA_COUNT = 22
};

/* The features the CPU has (CPUID and the OS's XCR0 register state), less
 * those TN_CPU_DISABLE names.  0 off x86. */
uint32_t tn_isa_cpu(void);

/* The features TN_CPU_DISABLE names, on any architecture.  tn_isa_cpu()
 * leaves them out on x86; on AArch64 tn_cpu_features_detect() drops dotprod
 * when it names DOTPROD. */
uint32_t tn_isa_disabled(void);

/* The features some code in this binary was compiled to use without asking
 * the CPU first (from the compilers' predefined macros).  0 off x86. */
uint32_t tn_isa_needed(void);

/* Writes the names of the features in mask, comma-separated, into buf.
 * Returns buf ("none" for an empty mask). */
const char *tn_isa_names(uint32_t mask, char *buf, int cap);

/* 0 when every needed feature is present.  Otherwise writes the message
 * (what is missing, what runs instead) into msg and returns -1. */
int tn_isa_check(char *msg, int cap);

/* tn_isa_check() for the given needed set in place of tn_isa_needed(), so a
 * test can check the message of a build other than its own. */
int tn_isa_check_for(uint32_t needed, char *msg, int cap);

/* tn_isa_check(); on failure prints its message to stderr and exits 1. */
void tn_isa_require(void);

#endif /* DAVROS_CORE_ISA_CHECK_H */
