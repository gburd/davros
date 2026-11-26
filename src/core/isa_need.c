/*
 * core/isa_need.c: the features the compiler was told it may use for this
 * file.  It is built with the most demanding flags any TU in the binary gets
 * without a run-time check (the Makefile lists it with the AVX2 kernels), so
 * its macros are the binary's floor.  Kernels that check the CPU before they
 * run (VNNI, AMX, the target-attribute functions) do not count.
 */
#include "core/isa_check.h"

uint32_t tn_isa_needed(void) {
    uint32_t m = 0;
#if defined(__SSE3__)
    m |= TN_ISA_SSE3;
#endif
#if defined(__SSSE3__)
    m |= TN_ISA_SSSE3;
#endif
#if defined(__SSE4_1__)
    m |= TN_ISA_SSE41;
#endif
#if defined(__SSE4_2__)
    m |= TN_ISA_SSE42;
#endif
#if defined(__POPCNT__)
    m |= TN_ISA_POPCNT;
#endif
#if defined(__AVX__)
    m |= TN_ISA_AVX;
#endif
#if defined(__F16C__)
    m |= TN_ISA_F16C;
#endif
#if defined(__FMA__)
    m |= TN_ISA_FMA;
#endif
#if defined(__BMI__)
    m |= TN_ISA_BMI1;
#endif
#if defined(__BMI2__)
    m |= TN_ISA_BMI2;
#endif
#if defined(__AVX2__)
    m |= TN_ISA_AVX2;
#endif
#if defined(__AVX512F__)
    m |= TN_ISA_AVX512F;
#endif
#if defined(__AVX512DQ__)
    m |= TN_ISA_AVX512DQ;
#endif
#if defined(__AVX512CD__)
    m |= TN_ISA_AVX512CD;
#endif
#if defined(__AVX512BW__)
    m |= TN_ISA_AVX512BW;
#endif
#if defined(__AVX512VL__)
    m |= TN_ISA_AVX512VL;
#endif
#if defined(__AVX512VNNI__)
    m |= TN_ISA_AVX512VNNI;
#endif
#if defined(__AVX512VBMI__)
    m |= TN_ISA_AVX512VBMI;
#endif
#if defined(__AVX512BF16__)
    m |= TN_ISA_AVX512BF16;
#endif
#if defined(__AVX512FP16__)
    m |= TN_ISA_AVX512FP16;
#endif
#if defined(__AVXVNNI__)
    m |= TN_ISA_AVXVNNI;
#endif
    return m;
}
