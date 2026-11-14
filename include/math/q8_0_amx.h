#ifndef TN_Q8_0_AMX_H
#define TN_Q8_0_AMX_H
/*
 * Q8_0 x Q8_0 GEMM tiles on Intel AMX (TDPBSSD), 2026-11-14.
 *
 * One call computes 16 weight rows x 16 tokens. For every block of 32 the
 * tile unit forms the exact int32 dot of each (row, token) pair; the block's
 * float scale product (dw * da) is then applied with one FMA per block, in
 * block order: out = fma(dw_B * da_B, isum_B, ... fma(dw_0 * da_0, isum_0, 0)).
 * That is the "block-exact" order the AVX2/VNNI Q8_0 kernels in q8_0_act.c
 * use too, so a token's result does not depend on which kernel (or batch)
 * computed it.
 *
 * Compiled into x86-64 Linux builds with gcc >= 11 or clang >= 12 (the
 * kernels carry a target attribute, so no per-file flags); used only where
 * tn_q8_0_amx_ok() says the CPU allows it (Sapphire Rapids and later) and
 * the kernel granted the tile state (arch_prctl(ARCH_REQ_XCOMP_PERM)).
 * Elsewhere the functions are stubs and tn_q8_0_amx_ok() is 0.
 * DAVROS_AMX=0 turns it off.
 */
#include "math/q8_0_act.h"
#include <stddef.h>
#include <stdint.h>

/* 1 when the AMX tiles may be used in this process. The first call (any
 * thread; later calls are a load) checks CPUID and XCR0 and asks the kernel
 * for the tile-data permission. */
int tn_q8_0_amx_ok(void);

/* Bytes of the packed activations for one group of 16 tokens and nb blocks:
 * the tile layout (nb x 8 x 64 int8) then the token scales (nb x 16 float). */
size_t tn_q8_0_amx_group_bytes(int nb);

/* Packs tokens [0, n_tok) of acts ([n_tok][nb], n_tok <= 16) into dst
 * (tn_q8_0_amx_group_bytes); the remaining tokens are zero. */
void tn_q8_0_amx_pack(void *dst, const TnQ8_0ActBlock *acts, int nb, int n_tok);

/* Per thread, around a run of tile calls: loads the tile configuration,
 * and releases the tile state. */
void tn_q8_0_amx_begin(void);
void tn_q8_0_amx_end(void);

/* out[t * out_stride + r] for 16 rows (row r at w + r * row_bytes) and the
 * first n_tok tokens of one packed group. Between begin and end only. */
void tn_q8_0_amx_16x16(const uint8_t *w, size_t row_bytes, int nb, const void *group,
                       int n_tok, float *out, size_t out_stride);

#endif /* TN_Q8_0_AMX_H */
