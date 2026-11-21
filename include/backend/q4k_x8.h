#ifndef DAVROS_BACKEND_Q4K_X8_H
#define DAVROS_BACKEND_Q4K_X8_H

/*
 * backend/q4k_x8: Q4_K rows in the loader's x8-interleaved layout
 * (TnQ4KX8Block, groups of 8 rows, math/matmul_q4k_x8.h) back into GGUF
 * Q4_K blocks, 144 bytes per row and super-block: the inverse of
 * tn_q4k_repack_x8, for a weight of d rows (d % 8 == 0) of n elements
 * (n % 256 == 0). Header-only, for the device modules, which link nothing
 * of davros (2026-11-21; gpu/vk_model.c has the same code as
 * vk_q4k_unpack_x8).
 */

#include <stddef.h>
#include <string.h>

static inline void dv_q4k_unpack_x8(unsigned char *dst, const unsigned char *src, int n, int d) {
    int nb = n / 256;
    for (int g = 0; g < d / 8; g++)
        for (int b = 0; b < nb; b++) {
            const unsigned char *x = src + ((size_t)g * nb + b) * 1152;
            for (int r = 0; r < 8; r++) {
                unsigned char *o = dst + ((size_t)(g * 8 + r) * nb + b) * 144;
                memcpy(o, x + 2 * r, 2);          /* d */
                memcpy(o + 2, x + 16 + 2 * r, 2); /* dmin */
                for (int q = 0; q < 16; q++) memcpy(o + 16 + 8 * q, x + 128 + 64 * q + 8 * r, 8);
                /* 6-bit (scale, min) of sub-blocks 0-3 and 4-7, in the
                 * row-major 12-byte form: see tn_q4k_repack_x8. */
                unsigned char sc[8], mn[8];
                for (int h = 0; h < 2; h++)
                    for (int i = 0; i < 4; i++) {
                        const unsigned char *s = x + 32 + 48 * h + 12 * i;
                        int lo = r & 3, hi4 = r >= 4;
                        unsigned s6 = hi4 ? (unsigned)((s[8 + lo] & 15) | ((s[lo] >> 6) << 4)) : (unsigned)(s[lo] & 63);
                        unsigned m6 = hi4 ? (unsigned)((s[8 + lo] >> 4) | ((s[4 + lo] >> 6) << 4)) : (unsigned)(s[4 + lo] & 63);
                        sc[4 * h + i] = (unsigned char)s6;
                        mn[4 * h + i] = (unsigned char)m6;
                    }
                unsigned char *k = o + 4;
                for (int i = 0; i < 4; i++) {
                    k[i] = (unsigned char)(sc[i] | ((sc[4 + i] >> 4) << 6));
                    k[4 + i] = (unsigned char)(mn[i] | ((mn[4 + i] >> 4) << 6));
                    k[8 + i] = (unsigned char)((sc[4 + i] & 15) | ((mn[4 + i] & 15) << 4));
                }
            }
        }
}

#endif /* DAVROS_BACKEND_Q4K_X8_H */
