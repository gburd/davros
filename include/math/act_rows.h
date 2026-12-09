#ifndef TN_MATH_ACT_ROWS_H
#define TN_MATH_ACT_ROWS_H
/*
 * math/act_rows: a prompt step's activation rows quantized over the SIMD
 * pool (row 4-20's prefill stream, P-1).
 *
 * A multi-token GEMM quantizes its n_tokens input rows before it dispatches
 * the weight work. Done on the dispatching thread alone, that was a third
 * of a 512-row prompt pass on a 16-core Xeon with the other 15 threads
 * parked. These run the same one-row quantizer for each row, the rows split
 * over the pool when there are enough of them, so a row's blocks do not
 * depend on the split, the thread count, or the other rows of the step.
 *
 * NB: like the GEMMs that call them, they dispatch on tp: never call one
 * from inside a pool task with a non-NULL tp.
 */
#include "math/matmul_q4k.h"   /* TnQ8KActBlock, tn_quantize_q8k */
#include "math/q8_0_act.h"     /* TnQ8_0ActBlock, tn_quantize_q8_0_act */
#include "threading/thread_pool.h"

/* Row k of x (n floats at x + k * n, n a multiple of 256) into the n / 256
 * blocks at out + k * (n / 256), for k in 0 .. n_tokens - 1. */
void tn_quantize_q8k_rows(TnQ8KActBlock *out, const float *x, int n, int n_tokens,
                          ThreadPool *tp);

/* The same for Q8_0 activation blocks (n a multiple of 32). */
void tn_quantize_q8_0_act_rows(TnQ8_0ActBlock *out, const float *x, int n, int n_tokens,
                               ThreadPool *tp);

/* Whether n_tokens rows of n floats go over the pool (else the caller's
 * thread quantizes them): exposed so the tests size a case past it. */
int tn_act_rows_pooled(const ThreadPool *tp, int n, int n_tokens);

#endif /* TN_MATH_ACT_ROWS_H */
