#ifndef TN_Q8_0_R16_H
#define TN_Q8_0_R16_H
/*
 * math/q8_0_r16: Q8_0 projections in the 16-row interleaved form
 * (WEIGHT_TYPE_Q8_0_R16, backend/q8_0_r16.h), on AVX-512 VNNI and AMX
 * (2026-12-01, ROADMAP 3.2 "Q8_0 repacked for the AMX/VNNI decode GEMV").
 *
 * Why: the decode GEMV over GGUF rows (q8_0_act.c, four rows at a time)
 * streams four 34-byte-strided rows per core and read about 65 GB/s on 8
 * cores of a Xeon 8488C, where llama.cpp's packed weights read 90+. In the
 * R16 form one 64-byte line holds 4 weights of 16 rows, so a core reads
 * one sequential stream, and one 512-bit vpdpbusd per line does the work
 * of four 256-bit ones.
 *
 * Numerics: every result is block-exact, as tn_dot_q8_0_q8_0 is: per block
 * the exact int32 dot of the weights with the Q8_0-quantized activation,
 * then acc = fmaf(dw * da, (float)isum, acc) in block order. So a
 * projection gives the same bits in either form, from any of these
 * kernels, whatever the batch (tests/test_q8_0_r16.c checks each against
 * parallel_matmul_q8a on the GGUF rows).
 *
 * The weights go in unsigned (w + 128); each block's dot starts at
 * -128 * sum(a), which leaves the exact signed sum.
 */
#include "threading/thread_pool.h"
#include <stdint.h>

/* 1 when the kernels below run here: an x86-64 build whose compiler has
 * the target attributes (gcc >= 11, clang >= 12; not on Windows, whose
 * weight store frees with free()), on a CPU with AVX-512 F, BW, VL and VNNI
 * (as tn_isa_cpu() sees it, so TN_CPU_DISABLE counts). Any thread. */
int tn_q8_0_r16_ok(void);

/* 1 when the loader should keep Q8_0 projections in the R16 form:
 * tn_q8_0_r16_ok() and DAVROS_Q8_R16 not "0" (an A/B aid). Read at load
 * only, so the kernels never see a weight they cannot run. */
int tn_q8_0_r16_wanted(void);

/* out[d] = W x for an R16 weight of d rows (d % 16 == 0) of n columns
 * (n % 32 == 0); x is quantized to Q8_0 once. Any thread may call it (the
 * scratch is per thread). Returns 0, or -1 for a bad shape, no R16 kernel
 * in this build, or out of memory (out untouched). */
int parallel_matmul_q8_0_r16(float *out, const float *x, const uint8_t *w, int n, int d,
                             ThreadPool *tp);

/* Up to 4 R16 matrices of n columns over the same x (Q/K/V, gate/up) in
 * one dispatch: outs[i][ds[i]] = W_i x, each with parallel_matmul_q8_0_r16's
 * bits. Returns 0, or -1 as above (outs untouched). */
int parallel_matmul_q8_0_r16_multi(float *const *outs, const float *x, const uint8_t *const *ws,
                                   const int *ds, int m, int n, ThreadPool *tp);

/* x [n_tokens][n] -> out [n_tokens][d]: each token's row has
 * parallel_matmul_q8_0_r16's bits. AMX tiles from 16 tokens where the CPU
 * has them (tn_q8_0_amx_ok), else 16 rows x 4 tokens of vpdpbusd. Returns
 * 0, or -1 as above. */
int parallel_matmul_q8_0_r16_tokens(float *out, const float *x, const uint8_t *w, int n, int d,
                                    int n_tokens, ThreadPool *tp);

/* out[d] = W x with F32 activations, with parallel_matmul_q8_0's bits on
 * the GGUF rows: for the tests that compare the CPU with a GPU
 * (tn_q8_0_f32_activations). It unpacks each group first, so it is slow.
 * Runs on any host. Returns 0, or -1 for a bad shape or out of memory. */
int parallel_matmul_q8_0_r16_f32(float *out, const float *x, const uint8_t *w, int n, int d,
                                 ThreadPool *tp);

#endif /* TN_Q8_0_R16_H */
