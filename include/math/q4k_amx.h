#ifndef TN_Q4K_AMX_H
#define TN_Q4K_AMX_H
/*
 * Q4_K (x8-repacked) x Q8K GEMM tiles on Intel AMX (TDPBSSD), 2026-11-29.
 *
 * One unit is 16 weight rows (two TnQ4KX8Block groups) against groups of 16
 * tokens. The activations are the A tile, read in place from the Q8K blocks
 * (16 tokens x the 32 bytes of one sub-block); the weights are the B tile,
 * built once per unit and call from the x8 layout (one 32-bit permute per
 * 64-byte line puts it in the VNNI order, then the nibbles are split). The
 * tile unit gives each (token, row) pair's exact int32 sub-block sum; the
 * sub-block scales and the mins are applied in int32 (exact), and the float
 * steps per block are the x8 GEMV's (gemv8_q4k_x8_q8k):
 *   acc += (float)isum * (d_w * d_a);  accm += (float)imin * (dmin_w * d_a)
 * with fused multiply-adds, and out = acc - accm. So each result has the
 * bits of the x8 GEMV and of the AVX2 multi-token kernel, at any batch.
 *
 * Built into x86-64 Linux builds with gcc >= 11 or clang >= 12 (target
 * attributes, no per-file flags); runs only where tn_q8_0_amx_ok() says so,
 * between tn_q8_0_amx_begin() and tn_q8_0_amx_end() (the tile shapes are
 * the Q8_0 kernel's). Elsewhere the functions are stubs.
 */
#include "math/matmul_q4k_x8.h"
#include <stddef.h>

/* Bytes of one thread's scratch for a unit of nb blocks (64-byte aligned). */
size_t tn_q4k_amx_scratch_bytes(int nb);

/* out[t * out_stride + r] = row r of the unit (g0's 8 rows, then g1's) dotted
 * with token t, for t < 16 * n_groups: acts is [tokens][nb], token t at
 * acts + t * nb. scratch: tn_q4k_amx_scratch_bytes(nb), 64-byte aligned. */
void tn_q4k_amx_unit(const TnQ4KX8Block *g0, const TnQ4KX8Block *g1, int nb,
                     const TnQ8KActBlock *acts, int n_groups, float *out, size_t out_stride,
                     void *scratch);

/* The same unit on AVX-512 VNNI (2026-12-02), for CPUs without AMX and for
 * the tokens past the AMX groups: n_tokens tokens of any count, the tile
 * unit's B layout, int32 sums by vpdpbusd (exact, so the tile unit's) and
 * its float steps, so the same bits. Same scratch. Runs where
 * tn_q4k_vnni_unit_ok() (AVX-512 F, BW, VL and VNNI, as tn_isa_cpu() sees
 * them); a stub elsewhere. */
int tn_q4k_vnni_unit_ok(void);
void tn_q4k_vnni_unit(const TnQ4KX8Block *g0, const TnQ4KX8Block *g1, int nb,
                      const TnQ8KActBlock *acts, int n_tokens, float *out, size_t out_stride,
                      void *scratch);

#endif /* TN_Q4K_AMX_H */
