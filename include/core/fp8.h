#ifndef TN_CORE_FP8_H
#define TN_CORE_FP8_H

/*
 * UE4M3, the unsigned 8-bit float NVFP4 uses for its block scales
 * (2026-11-17): exponent bits 3..6 (bias 7), mantissa bits 0..2; bit 7 is
 * ignored and 0x7F (NaN) decodes as 0. The value is returned halved, as
 * llama.cpp's ggml_ue4m3_to_fp32 does, because the E2M1 code table
 * (kvalues_fp4) holds doubled values. Exact for every input: the result
 * is built from its bits, without ldexpf.
 */
#include <stdint.h>
#include <string.h>

static inline float tn_ue4m3_half_to_f32(uint8_t x) {
    if (x == 0 || x == 0x7F) return 0.0f;
    const uint32_t e = (x >> 3) & 0xFu, m = x & 0x7u;
    if (e == 0) return (float)m * 0x1p-10f;    /* m * 2^-9, halved */
    const uint32_t bits = ((e + 119u) << 23) | (m << 20);   /* (1 + m/8) * 2^(e-7), halved */
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

/*
 * E4M3 ("float8_e4m3fn"), the 8-bit float of FP8 checkpoints (2026-11-29):
 * sign bit 7, exponent bits 3..6 (bias 7), mantissa bits 0..2, no
 * infinities; exponent 15 with mantissa 7 (0x7F, 0xFF) is NaN. Exact for
 * every input, as torch's float8_e4m3fn -> float32.
 */
static inline float tn_e4m3_to_f32(uint8_t x) {
    const uint32_t s = (uint32_t)(x & 0x80u) << 24, e = (x >> 3) & 0xFu, m = x & 0x7u;
    uint32_t bits;
    if (e == 15 && m == 7) {
        bits = s | 0x7FC00000u;
    } else if (e == 0) {
        float f = (float)m * 0x1p-9f;    /* subnormal: m * 2^-9 */
        memcpy(&bits, &f, 4);
        bits |= s;
    } else {
        bits = s | ((e + 120u) << 23) | (m << 20);   /* (1 + m/8) * 2^(e-7) */
    }
    float f;
    memcpy(&f, &bits, 4);
    return f;
}

#endif /* TN_CORE_FP8_H */
