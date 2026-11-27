/*
 * core/isa_need.c: the features the compiler was told it may use for this
 * file.  It is built with the build's global flags, which every TU gets; a
 * TU built with more (the simd_dispatch kernels, VNNI, AMX, the portable
 * build's kernel copies) runs only after a run-time check of the CPU.  So
 * these macros are the binary's floor.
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
/* MSVC's /arch:AVX2 defines only __AVX__ and __AVX2__, and the build uses
 * FMA, F16C, BMI1 and BMI2 with it: the AVX2 kernels call the FMA and F16C
 * intrinsics, and cl emits andn, blsi, shlx and shrx from plain C. */
#if defined(__F16C__) || (defined(_MSC_VER) && defined(__AVX2__))
    m |= TN_ISA_F16C;
#endif
#if defined(__FMA__) || (defined(_MSC_VER) && defined(__AVX2__))
    m |= TN_ISA_FMA;
#endif
#if defined(__BMI__) || (defined(_MSC_VER) && defined(__AVX2__))
    m |= TN_ISA_BMI1;
#endif
#if defined(__BMI2__) || (defined(_MSC_VER) && defined(__AVX2__))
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
