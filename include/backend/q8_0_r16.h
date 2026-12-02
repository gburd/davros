#ifndef DAVROS_BACKEND_Q8_0_R16_H
#define DAVROS_BACKEND_Q8_0_R16_H

/*
 * backend/q8_0_r16: the 16-row interleaved form of a Q8_0 weight
 * (WEIGHT_TYPE_Q8_0_R16, 2026-12-01) that the loader builds for the AVX-512
 * VNNI kernels (math/q8_0_r16.h), and its inverse back to GGUF Q8_0 rows.
 * Header-only, for the host and for the device modules, which link nothing
 * of davros: a module that reads the host's weights turns an R16 projection
 * back into GGUF rows first, as it does for Q4K_X8 (backend/q4k_x8.h).
 *
 * A weight of d rows (d % 16 == 0) of n elements (n % 32 == 0) is d / 16
 * groups of 16 rows, each dv_q8_0_r16_group_bytes(n / 32) long:
 *
 *   q: nb blocks of 512 bytes. Byte k4 * 64 + r * 4 + j of block b is
 *      element 32 b + 4 k4 + j of row r, plus 128 (stored as w ^ 0x80), so
 *      one 64-byte line holds 4 consecutive weights of all 16 rows: the
 *      operand order of a 512-bit vpdpbusd, and of an AMX B tile (8 rows x
 *      64 bytes) per block.
 *   d: nb x 16 f16 scales, block b's 16 rows at d + 32 b, then padding to a
 *      multiple of 64 bytes, so every group's q starts on a cache line.
 *
 * The bytes are the GGUF rows' bytes moved (and offset), so the unpack
 * gives back the file's rows exactly.
 */

#include <stddef.h>
#include <stdint.h>
#include <string.h>

#define DV_Q8_0_R16_ROWS 16

/* Bytes of one group of 16 rows of nb blocks. */
static inline size_t dv_q8_0_r16_group_bytes(int nb) {
    return (size_t)nb * 512 + (((size_t)nb * 32 + 63) & ~(size_t)63);
}

/* Bytes of a d x n weight in the R16 form. */
static inline size_t dv_q8_0_r16_bytes(int n, int d) {
    return (size_t)(d / DV_Q8_0_R16_ROWS) * dv_q8_0_r16_group_bytes(n / 32);
}

/* d rows of n elements of GGUF Q8_0 blocks (src) into the R16 form (dst,
 * dv_q8_0_r16_bytes(n, d)). The padding is zeroed. */
static inline void dv_q8_0_pack_r16(unsigned char *dst, const unsigned char *src, int n, int d) {
    const int nb = n / 32;
    const size_t gb = dv_q8_0_r16_group_bytes(nb), rb = (size_t)nb * 34;
    for (int g = 0; g < d / DV_Q8_0_R16_ROWS; g++) {
        unsigned char *q = dst + (size_t)g * gb, *sc = q + (size_t)nb * 512;
        memset(sc, 0, gb - (size_t)nb * 512);
        for (int r = 0; r < DV_Q8_0_R16_ROWS; r++) {
            const unsigned char *row = src + (size_t)(g * DV_Q8_0_R16_ROWS + r) * rb;
            for (int b = 0; b < nb; b++) {
                const unsigned char *blk = row + (size_t)b * 34;
                memcpy(sc + (size_t)b * 32 + 2 * r, blk, 2);
                for (int k4 = 0; k4 < 8; k4++) {
                    uint32_t v;
                    memcpy(&v, blk + 2 + 4 * k4, 4);
                    v ^= 0x80808080u;
                    memcpy(q + (size_t)b * 512 + k4 * 64 + r * 4, &v, 4);
                }
            }
        }
    }
}

/* The inverse of dv_q8_0_pack_r16: GGUF Q8_0 rows (d * n / 32 * 34 bytes). */
static inline void dv_q8_0_unpack_r16(unsigned char *dst, const unsigned char *src, int n, int d) {
    const int nb = n / 32;
    const size_t gb = dv_q8_0_r16_group_bytes(nb), rb = (size_t)nb * 34;
    for (int g = 0; g < d / DV_Q8_0_R16_ROWS; g++) {
        const unsigned char *q = src + (size_t)g * gb, *sc = q + (size_t)nb * 512;
        for (int r = 0; r < DV_Q8_0_R16_ROWS; r++) {
            unsigned char *row = dst + (size_t)(g * DV_Q8_0_R16_ROWS + r) * rb;
            for (int b = 0; b < nb; b++) {
                unsigned char *blk = row + (size_t)b * 34;
                memcpy(blk, sc + (size_t)b * 32 + 2 * r, 2);
                for (int k4 = 0; k4 < 8; k4++) {
                    uint32_t v;
                    memcpy(&v, q + (size_t)b * 512 + k4 * 64 + r * 4, 4);
                    v ^= 0x80808080u;
                    memcpy(blk + 2 + 4 * k4, &v, 4);
                }
            }
        }
    }
}

#endif /* DAVROS_BACKEND_Q8_0_R16_H */
