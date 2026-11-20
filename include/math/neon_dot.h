#ifndef TN_NEON_DOT_H
#define TN_NEON_DOT_H

/*
 * neon_dot.h: the int8 dot step shared by the AArch64 quant kernels
 * (matmul_q4k.c, matmul_q6k.c, q8_0_act.c).
 *
 * tn_neon_dot_s8() adds the products of 16 signed byte pairs into four
 * int32 lanes.  With the dotprod extension (ARMv8.2-A, Cortex-A75+, Apple
 * M1+) it is one sdot; without it, two widening multiplies and pairwise
 * adds.  The lanes hold different partial sums in the two forms, so callers
 * reduce the vector with vaddvq_s32() and use only the total, which is the
 * exact integer sum either way.
 */

#include "core/platform.h"

#if TN_HAS_NEON
#include <arm_neon.h>

static inline int32x4_t tn_neon_dot_s8(int32x4_t acc, int8x16_t a, int8x16_t b) {
#if TN_HAS_ARM_DOTPROD
    return vdotq_s32(acc, a, b);
#else
    /* Each product fits in int16: |a * b| <= 128 * 128. */
    const int16x8_t lo = vmull_s8(vget_low_s8(a), vget_low_s8(b));
    const int16x8_t hi = vmull_high_s8(a, b);
    return vaddq_s32(acc, vaddq_s32(vpaddlq_s16(lo), vpaddlq_s16(hi)));
#endif
}
#endif /* TN_HAS_NEON */

#endif /* TN_NEON_DOT_H */
