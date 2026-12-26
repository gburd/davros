#ifndef TN_MXFP4_AMX_H
#define TN_MXFP4_AMX_H
/*
 * MXFP4 x Q8_0 block-exact units on x86: Intel AMX, AVX-512 VNNI and AVX2
 * (rows 5-298 and 5-320).
 *
 * One unit is 16 MXFP4 weight rows (GGUF layout, read in place) against n
 * Q8_0 activation vectors. Each (row, vector) pair's int32 sum over a
 * 32-element block is exact, and the float step per block, in block order,
 * is
 *   acc = fma((float)isum, e8m0_half(e_row) * d_vec, acc)
 * (llama.cpp's interleaved MXFP4 GEMV and GEMM take the same step). The
 * forms differ only in how they reach the int32 sums, so a result has the
 * same bits on every form and at any vector count:
 *   TN_MXFP4_BE_AMX     groups of 16 vectors on the tile unit (TDPBSSD: the
 *                       vectors' blocks are the A tile, read in place; the
 *                       16 rows' codes decoded once per unit and call are
 *                       the B tile), the vectors past them as AVX512 does;
 *   TN_MXFP4_BE_AVX512  vpdpbusd on 16 rows a register (F, BW, VL, VNNI);
 *   TN_MXFP4_BE_AVX2    vpmaddubsw on 8 rows a register (AVX2 and FMA).
 *
 * NB: these are not the bits of tn_dot_mxfp4_q8_0 (transformer/mxfp4_dot.h),
 * which keeps eight float lanes a row and sums them at the end. The MoE
 * experts take the units wherever tn_mxfp4_be_ok(), for every use count, so
 * the choice is the device's (an x86 CPU with AVX2 and FMA or more), never
 * a step's.
 *
 * Built into x86-64 builds (TN_MXFP4_BE_BUILT) with gcc >= 11, clang >= 12
 * or MSVC: target attributes and a run-time check, no per-file flags (MSVC
 * needs neither, as in math/q8_0_act.c); the tile unit only on Linux.
 * Elsewhere tn_mxfp4_be_ok() is 0 and the unit is a stub.
 */
#include "math/q8_0_act.h"
#include <stddef.h>
#include <stdint.h>

#if (defined(__x86_64__) || defined(_M_X64)) && \
    ((defined(__clang__) && __clang_major__ >= (defined(__apple_build_version__) ? 13 : 12)) || \
     (!defined(__clang__) && defined(__GNUC__) && __GNUC__ >= 11) || \
     (!defined(__clang__) && defined(_MSC_VER)))
#  define TN_MXFP4_BE_BUILT 1
#else
#  define TN_MXFP4_BE_BUILT 0
#endif

enum { TN_MXFP4_BE_NONE = 0, TN_MXFP4_BE_AVX2, TN_MXFP4_BE_AVX512, TN_MXFP4_BE_AMX };

/* The form the units take on this CPU, TN_MXFP4_BE_NONE (0) where they do
 * not run. AMX only where the tiles may be used (tn_q8_0_amx_ok(), so
 * DAVROS_AMX=0 gives AVX512 there). */
int tn_mxfp4_be_ok(void);

/* 1 when a unit of few vectors should read ahead the matrix's next unit
 * (tn_mxfp4_be_unit's next) on a pool of `threads` threads, on a CPU of
 * AMD's make (amd) or not. Callers hand units out one at a time, so the
 * next unit is often another thread's. Reading it ahead still speeds up
 * decode on Intel CPUs below 32 threads; from 32 threads there, and on
 * Zen 3 and Zen 4 at 16 threads, it slows decode down. */
int tn_mxfp4_be_next_ok(int threads, int amd);

/* 1 on a CPU of AMD's make (CPUID vendor AuthenticAMD). */
int tn_mxfp4_be_amd(void);

/* Bytes of one thread's scratch for a unit of nb blocks (64-byte aligned). */
size_t tn_mxfp4_be_scratch_bytes(int nb);

/* out[t * out_stride + r] for the 16 rows at w (row r at w + r * row_bytes,
 * nb blocks of 17 bytes) and n vectors of nb blocks, vector t act_stride
 * bytes after acts, on form: tn_mxfp4_be_ok()'s, or one below it (a CPU
 * with a form has those below it). next names the 16 rows the caller runs
 * next (read ahead below 16 vectors), or NULL. NB: on the AMX form the
 * caller holds the Q8_0 tile configuration (tn_q8_0_amx_begin) on this
 * thread from 16 vectors. */
void tn_mxfp4_be_unit(int form, const uint8_t *w, size_t row_bytes, int nb,
                      const TnQ8_0ActBlock *acts, size_t act_stride, int n, float *out,
                      size_t out_stride, const uint8_t *next, void *scratch);

#endif /* TN_MXFP4_AMX_H */
