#ifndef TN_CORE_F16_H
#define TN_CORE_F16_H

/*
 * IEEE half -> float, exact for every input: zeros, subnormals, normals,
 * inf and NaN. 2026-11-11: ten private copies treated a subnormal half
 * (exponent 0, mantissa != 0) as a float subnormal, which made it about
 * 2^-112 of its value; Qwen2.5 Q8_0 files have thousands of subnormal block
 * scales. They now call this.
 */
#include <stdint.h>
#include <string.h>

static inline float tn_f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp  = (h >> 10) & 0x1fu;
    uint32_t mant = h & 0x3ffu;
    uint32_t bits;
    if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (mant << 13);          /* inf / NaN */
    } else if (exp != 0) {
        bits = sign | ((exp + 112u) << 23) | (mant << 13); /* normal */
    } else if (mant == 0) {
        bits = sign;                                       /* signed zero */
    } else {                                               /* subnormal: renormalise */
        exp = 113u;
        while (!(mant & 0x400u)) { mant <<= 1; exp--; }
        bits = sign | (exp << 23) | ((mant & 0x3ffu) << 13);
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

#endif /* TN_CORE_F16_H */
