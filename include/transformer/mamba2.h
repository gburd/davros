#ifndef TN_MAMBA2_H
#define TN_MAMBA2_H

/*
 * mamba2.h — the Mamba-2 (SSD) mixer of Nemotron-H (2026-11-17).
 *
 * One layer, for n rows that are consecutive positions of one sequence
 * (n = 1 is a decode step, n > 1 a prompt chunk). With d_inner = n_head *
 * head_dim, conv_dim = d_inner + 2 * n_group * d_state, and xn a row
 * already RMS-normed by the block:
 *
 *   [z | xBC | dt] = in_scale * W_in xn        (2 d_inner + 2 n_group d_state + n_head)
 *   xBC = SiLU(conv1d(xBC) + conv_b)           depthwise, kernel d_conv, state = the
 *                                              last d_conv - 1 inputs per channel
 *   x = xBC[0, d_inner), B = next n_group * d_state, C = the last n_group * d_state
 *   per head h (group g = h / (n_head / n_group)):
 *     dt_h = max(softplus(dt[h] + dt_b[h]), dt_min);  dA = exp(dt_h * A[h])
 *     S_h = S_h * dA + (dt_h * x_h) B_g^T      S_h is head_dim x d_state
 *     y_h = S_h C_g + D[h] * x_h
 *   y = SiLU(z) * y, then RMSNorm over each of the n_group groups of
 *   d_inner / n_group values, times ssm_norm (if present)
 *   out = out_scale * W_out y
 *
 * This is llama.cpp's build_mamba2_layer with ggml_ssm_conv and
 * ggml_ssm_scan (scalar A per head), in the same order of operations.
 * A is stored already negated (the converter writes -exp(A_log)).
 */

#include "core/error.h"
#include "threading/thread_pool.h"
#include <stdint.h>

typedef struct {
    int d_inner, d_state, n_group, n_head, d_conv;
    float norm_eps;   /* the grouped RMSNorm's epsilon */
    float dt_min;     /* dt_h clamped below at this (Zamba2's time_step_min); 0: none */
} Mamba2Shape;

/* One layer's weights. Projections are WEIGHT_TYPE_* (core/weights.h) or
 * MAMBA2_W_NVFP4; *_scale multiplies the projection's output (1 = none). */
typedef struct {
    const uint8_t *in_proj;  int in_type;  float in_scale;    /* dim -> d_in_proj */
    const float   *conv_w;   /* [conv_dim][d_conv], oldest tap first */
    const float   *conv_b;   /* [conv_dim], or NULL */
    const float   *dt_b;     /* [n_head] */
    const float   *A;        /* [n_head], negative */
    const float   *D;        /* [n_head] */
    const float   *ssm_norm; /* [d_inner], or NULL: no grouped norm */
    const uint8_t *out_proj; int out_type; float out_scale;   /* d_inner -> dim */
} Mamba2Layer;

/* Weight type tag for NVFP4 projections (math/matmul_nvfp4.h); outside the
 * WEIGHT_TYPE_* range. */
#define MAMBA2_W_NVFP4 100

/* Floats of recurrent state one layer needs. */
static inline long long mamba2_conv_state_len(const Mamba2Shape *sh) {
    return (long long)(sh->d_inner + 2 * sh->n_group * sh->d_state) * (sh->d_conv - 1);
}
static inline long long mamba2_ssm_state_len(const Mamba2Shape *sh) {
    return (long long)sh->d_inner * sh->d_state;
}

/* Bounds on a file's Mamba-2 shape (the widths fit an int with room, the
 * conv window is small): Nemotron-H 74B has an in-projection of 18560 rows
 * and a conv window of 4. */
#define MAMBA2_MAX_WIDTH (1LL << 20)
#define MAMBA2_MAX_CONV  64

/* 1 if the shape is one this file computes: positive sizes, d_conv in
 * [2, MAMBA2_MAX_CONV], the in-projection and conv widths and the state
 * within MAMBA2_MAX_WIDTH (so no int arithmetic on them overflows), n_head
 * divides d_inner, n_group divides n_head. */
int mamba2_shape_ok(const Mamba2Shape *sh);

/*
 * out[r][0..dim) = the mixer's output for row r of xn ([n_rows][dim]).
 * conv_state ([conv_dim][d_conv - 1]) and ssm_state ([n_head][head_dim]
 * [d_state]) hold the sequence's state before row 0 and are advanced past
 * the last row; zero them before a sequence's first row. Scratch is per
 * calling thread. Returns TN_OK, TN_ERR_INVALID_ARGS for a bad shape or
 * weight type, TN_ERR_OOM.
 */
TernaryError mamba2_forward_rows(float *out, const float *xn, int n_rows, int dim,
                                 const Mamba2Layer *L, const Mamba2Shape *sh,
                                 float *conv_state, float *ssm_state, ThreadPool *tp);

/* Rows [r0, r0 + n) of one sequence, whose state is conv_state and
 * ssm_state (laid out as for mamba2_forward_rows). */
typedef struct {
    int    r0, n;
    float *conv_state, *ssm_state;
} Mamba2Run;

/*
 * mamba2_forward_rows over the rows of several sequences (2026-12-02,
 * ROADMAP 3.1): the in- and out-projections run once over all n_rows rows,
 * the conv and the scan per run on that run's state, rows in order. Each
 * row gets the bits mamba2_forward_rows gives it. runs [n_runs] lie in
 * [0, n_rows), each with its own state. Returns as mamba2_forward_rows.
 */
TernaryError mamba2_forward_runs(float *out, const float *xn, int n_rows, int dim,
                                 const Mamba2Layer *L, const Mamba2Shape *sh,
                                 const Mamba2Run *runs, int n_runs, ThreadPool *tp);

#endif /* TN_MAMBA2_H */
