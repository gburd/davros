#ifndef DAVROS_BACKEND_TO_Q8_0_H
#define DAVROS_BACKEND_TO_Q8_0_H

/*
 * backend/to_q8_0: the weight types a device module converts to Q8_0 at
 * upload (2026-11-21), header-only because modules link nothing of
 * davros. The conversion is gpu/vk_model.c's vk_to_q8_0 with the host's
 * dequantizer (DvHost.dequant, ABI 6) passed in; the CUDA module uses it.
 */

#include "core/gguf_reader.h"
#include "core/weights.h"

#include <math.h>
#include <stddef.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* The GGUF type of a projection of loader type weight_type that converts
 * to Q8_0 (Q4_0, Q4_1, Q5_0, Q5_1, Q5_K, Q3_K, Q2_K, IQ4_XS, IQ4_NL), else
 * -1. */
static inline int dv_q8_0_source_type(int weight_type) {
    switch (weight_type) {
    case WEIGHT_TYPE_Q4_0: return GGUF_TYPE_Q4_0;
    case WEIGHT_TYPE_Q4_1: return GGUF_TYPE_Q4_1;
    case WEIGHT_TYPE_Q5_0: return GGUF_TYPE_Q5_0;
    case WEIGHT_TYPE_Q5_1: return GGUF_TYPE_Q5_1;
    case WEIGHT_TYPE_Q5K:  return GGUF_TYPE_Q5_K;
    case WEIGHT_TYPE_Q3K:  return GGUF_TYPE_Q3_K;
    case WEIGHT_TYPE_Q2K:  return GGUF_TYPE_Q2_K;
    case WEIGHT_TYPE_IQ4XS: return GGUF_TYPE_IQ4_XS;
    case WEIGHT_TYPE_IQ4NL: return GGUF_TYPE_IQ4_NL;
    case WEIGHT_TYPE_IQ2XS: return GGUF_TYPE_IQ2_XS;
    case WEIGHT_TYPE_IQ2S: return GGUF_TYPE_IQ2_S;
    case WEIGHT_TYPE_IQ3XXS: return GGUF_TYPE_IQ3_XXS;
    case WEIGHT_TYPE_IQ3S: return GGUF_TYPE_IQ3_S;
    case WEIGHT_TYPE_IQ1M: return GGUF_TYPE_IQ1_M;
    case WEIGHT_TYPE_IQ2XXS: return GGUF_TYPE_IQ2_XXS;
    case WEIGHT_TYPE_IQ1S: return GGUF_TYPE_IQ1_S;
    default: return -1;
    }
}

/* f as an f16, round to nearest even. */
static inline uint16_t dv_float_to_half(float f) {
    uint32_t u;
    memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u, ex = (u >> 23) & 0xff, mant = u & 0x7fffffu;
    if (ex == 0xff) return (uint16_t)(sign | 0x7c00u | (mant ? 0x200u : 0));
    int e = (int)ex - 127 + 15;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    if (e <= 0) {
        if (e < -10) return (uint16_t)sign;
        mant |= 0x800000u;
        uint32_t shift = (uint32_t)(14 - e);
        uint32_t hm = mant >> shift, rem = mant & ((1u << shift) - 1), halfway = 1u << (shift - 1);
        if (rem > halfway || (rem == halfway && (hm & 1))) hm++;
        return (uint16_t)(sign | hm);
    }
    uint32_t hm = mant >> 13, rem = mant & 0x1fffu;
    uint16_t v = (uint16_t)(sign | ((uint32_t)e << 10) | hm);
    if (rem > 0x1000u || (rem == 0x1000u && (hm & 1))) v++;
    return v;
}

/* n BF16 values as f16 into dst, for the GPU modules' F16 copy of a BF16
 * projection (2026-11-29). A finite value past f16's range saturates to
 * +-65504 (a weight of +-inf would make every product it meets inf or
 * NaN); returns how many did. */
static inline size_t dv_bf16_to_f16(uint16_t *dst, const uint16_t *src, size_t n) {
    size_t sat = 0;
    for (size_t i = 0; i < n; i++) {
        const uint32_t u = (uint32_t)src[i] << 16;
        float f;
        memcpy(&f, &u, 4);
        uint16_t h = dv_float_to_half(f);
        if ((h & 0x7fffu) == 0x7c00u && (u & 0x7f800000u) != 0x7f800000u) {
            h = (uint16_t)((h & 0x8000u) | 0x7bffu);
            sat++;
        }
        dst[i] = h;
    }
    return sat;
}

typedef int (*DvDequantFn)(float *out, const void *data, int gguf_type, size_t n_elems);

/* 32 floats as one GGUF Q8_0 block (34 bytes) into o, as llama.cpp's
 * quantize_row_q8_0 (scale amax / 127). */
static inline void dv_q8_0_block(unsigned char *o, const float *x) {
    float amax = 0.0f;
    for (int k = 0; k < 32; k++) amax = fmaxf(amax, fabsf(x[k]));
    const float sc = amax / 127.0f, id = sc != 0.0f ? 1.0f / sc : 0.0f;
    uint16_t h = dv_float_to_half(sc);
    memcpy(o, &h, 2);
    for (int k = 0; k < 32; k++) o[2 + k] = (unsigned char)(int8_t)roundf(x[k] * id);
}

/* d rows of n elements of GGUF type gguf_type (dv_q8_0_source_type's
 * value) as GGUF Q8_0 blocks into dst (d * n / 32 * 34 bytes). Q4_0 and
 * Q5_0 convert exactly (the same scale, shifted codes); the others are
 * requantized from dequant's floats as llama.cpp's quantize_row_q8_0
 * does (scale amax / 127). Returns 0, or -1 for another type, a dequant
 * failure or out of memory. */
static inline int dv_to_q8_0(unsigned char *dst, const void *src, int gguf_type, int n, int d,
                             DvDequantFn dequant) {
    const size_t nb = (size_t)n / 32;
    const unsigned char *s = (const unsigned char *)src;
    if (gguf_type == GGUF_TYPE_Q4_0 || gguf_type == GGUF_TYPE_Q5_0) {
        const size_t bb = gguf_type == GGUF_TYPE_Q4_0 ? 18 : 22;
        const int off = gguf_type == GGUF_TYPE_Q4_0 ? 8 : 16;
        for (size_t i = 0; i < (size_t)d * nb; i++) {
            const unsigned char *b = s + i * bb, *qs = b + bb - 16;
            unsigned char *o = dst + i * 34;
            uint32_t qh = 0;
            if (gguf_type == GGUF_TYPE_Q5_0) memcpy(&qh, b + 2, 4);
            memcpy(o, b, 2);
            for (int j = 0; j < 16; j++) {
                int lo = (qs[j] & 15) | (int)(((qh >> j) & 1u) << 4);
                int hi = (qs[j] >> 4) | (int)(((qh >> (j + 16)) & 1u) << 4);
                o[2 + j] = (unsigned char)(int8_t)(lo - off);
                o[18 + j] = (unsigned char)(int8_t)(hi - off);
            }
        }
        return 0;
    }
    size_t row_src = 0;
    switch (gguf_type) {
    case GGUF_TYPE_Q4_1: row_src = nb * 20; break;
    case GGUF_TYPE_Q5_1: row_src = nb * 24; break;
    case GGUF_TYPE_Q5_K: row_src = (size_t)n / 256 * 176; break;
    case GGUF_TYPE_Q3_K: row_src = (size_t)n / 256 * 110; break;
    case GGUF_TYPE_Q2_K: row_src = (size_t)n / 256 * 84; break;
    case GGUF_TYPE_IQ4_XS: row_src = (size_t)n / 256 * 136; break;
    case GGUF_TYPE_IQ4_NL: row_src = nb * 18; break;
    case GGUF_TYPE_IQ2_XS: row_src = (size_t)n / 256 * 74; break;
    case GGUF_TYPE_IQ2_S: row_src = (size_t)n / 256 * 82; break;
    case GGUF_TYPE_IQ3_XXS: row_src = (size_t)n / 256 * 98; break;
    case GGUF_TYPE_IQ3_S: row_src = (size_t)n / 256 * 110; break;
    case GGUF_TYPE_IQ1_M: row_src = (size_t)n / 256 * 56; break;
    case GGUF_TYPE_IQ2_XXS: row_src = (size_t)n / 256 * 66; break;
    case GGUF_TYPE_IQ1_S: row_src = (size_t)n / 256 * 50; break;
    default: return -1;
    }
    float *row = (float *)malloc((size_t)n * sizeof(float));
    if (!row || !dequant) { free(row); return -1; }
    for (size_t j = 0; j < (size_t)d; j++) {
        if (dequant(row, s + j * row_src, gguf_type, (size_t)n) != 0) { free(row); return -1; }
        for (size_t b = 0; b < nb; b++) dv_q8_0_block(dst + (j * nb + b) * 34, row + b * 32);
    }
    free(row);
    return 0;
}

#endif /* DAVROS_BACKEND_TO_Q8_0_H */
