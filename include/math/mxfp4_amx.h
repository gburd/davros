#ifndef TN_MXFP4_AMX_H
#define TN_MXFP4_AMX_H
/*
 * MXFP4 x Q8_0 block-exact units on Intel AMX and AVX-512 VNNI (row 5-298).
 *
 * One unit is 16 MXFP4 weight rows (GGUF layout, read in place) against n
 * Q8_0 activation vectors. Each (row, vector) pair's int32 sum over a
 * 32-element block is exact, and the float step per block, in block order,
 * is
 *   acc = fma((float)isum, e8m0_half(e_row) * d_vec, acc)
 * (llama.cpp's interleaved MXFP4 GEMV and GEMM take the same step). Groups
 * of 16 vectors run on the tile unit (TDPBSSD: the vectors' blocks are the
 * A tile, read in place; the 16 rows' codes decoded once per unit and call
 * are the B tile), the vectors past them on AVX-512 VNNI with the same
 * int32 sums and float steps, so a result has the same bits at any vector
 * count.
 *
 * NB: these are not the bits of tn_dot_mxfp4_q8_0 (transformer/mxfp4_dot.h),
 * which keeps eight float lanes a row and sums them at the end. The MoE
 * experts take this form only where tn_mxfp4_be_ok(), for every use count,
 * so the choice is the device's (the AMX tier), never a step's.
 *
 * Built into x86-64 Linux builds with gcc >= 11 or clang >= 12 (target
 * attributes, no per-file flags). Elsewhere tn_mxfp4_be_ok() is 0 and the
 * unit is a stub.
 */
#include "math/q8_0_act.h"
#include <stddef.h>
#include <stdint.h>

/* 1 when the units run on this CPU: where the AMX tiles may be used
 * (tn_q8_0_amx_ok(), so DAVROS_AMX=0 turns them off too). */
int tn_mxfp4_be_ok(void);

/* Bytes of one thread's scratch for a unit of nb blocks (64-byte aligned). */
size_t tn_mxfp4_be_scratch_bytes(int nb);

/* out[t * out_stride + r] for the 16 rows at w (row r at w + r * row_bytes,
 * nb blocks of 17 bytes) and n vectors of nb blocks, vector t act_stride
 * bytes after acts. next names the 16 rows the caller runs next (read
 * ahead below 16 vectors), or NULL. NB: from 16 vectors the caller holds
 * the Q8_0 tile configuration (tn_q8_0_amx_begin) on this thread. */
void tn_mxfp4_be_unit(const uint8_t *w, size_t row_bytes, int nb, const TnQ8_0ActBlock *acts,
                      size_t act_stride, int n, float *out, size_t out_stride,
                      const uint8_t *next, void *scratch);

#endif /* TN_MXFP4_AMX_H */
