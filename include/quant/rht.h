#ifndef DAVROS_QUANT_RHT_H
#define DAVROS_QUANT_RHT_H

/*
 * quant/rht: the randomized Hadamard transform the trellis codes rotate
 * their input columns with (2026-11-22).  Port of LookAtMyQuant's
 * opgraph/codes.py hadamard_factors / _paley / rht (MIT, Copyright (c) 2026
 * Shin Megami Boson; see NOTICE).
 *
 *     R x = H (s .* x),   H = (A kron B) / sqrt(n),   n = a * p
 *
 * a = 2^alpha with A Sylvester's +-1 matrix; p is 1, 2 or q + 1 for a prime
 * q = 3 (mod 4), with B Paley's first construction of order q + 1 (S + I,
 * S[0][l>0] = 1, S[l>0][0] = -1, S[i][j] = chi(j - i) for i, j >= 1, chi the
 * quadratic character mod q).  alpha is the largest that leaves a supported
 * p, as hadamard_factors chooses (2560 = 128 * 20, 1536 = 128 * 12, 960 =
 * 16 * 60).  For p = 1 or 2, A kron B is Sylvester's matrix of order n.
 * For the row-major [a][p] view V of a vector, (A kron B) v = vec(A V B^T):
 * a p x p product per row (O(n p)), then a fast Walsh-Hadamard transform
 * along a (O(n log a)), its butterflies on whole rows of p floats.
 *
 * The signs s are stored per matrix, one bit a column (bit set: -1).
 */

#include <stddef.h>
#include <stdint.h>

/* The factorization of n: *a (a power of two) and *p with n = a * p, p one
 * of 1, 2, q + 1.  0, or -1 when n has none (e.g. n odd and not q + 1). */
int tr_rht_factor(int n, int *a, int *p);

/* One width's transform, built once (B for p > 2) and shared by every
 * matrix of that input width.  Read-only after tr_rht_plan_init. */
typedef struct {
    int n, a, p;
    float *bt;        /* p > 2: B transposed, p * p floats; else NULL */
} TrRhtPlan;

/* 0, or -1 for an n tr_rht_factor refuses or an allocation failure. */
int tr_rht_plan_init(TrRhtPlan *pl, int n);
void tr_rht_plan_free(TrRhtPlan *pl);

/* The shared plan for width n, built on first use and kept for the life of
 * the process (a model has a handful of widths).  Any thread.  NULL when
 * tr_rht_plan_init fails. */
const TrRhtPlan *tr_rht_plan_get(int n);

/* x[0..n) := R x with the sign bits (ceil(n / 32) words), in float32.
 * tmp: p floats (unused when p <= 2).  Picks AVX2 / NEON / scalar. */
void tr_rht(const TrRhtPlan *pl, float *x, const uint32_t *sign_bits, float *tmp);
/* The scalar reference (tests). */
void tr_rht_scalar(const TrRhtPlan *pl, float *x, const uint32_t *sign_bits, float *tmp);

/* Sign bits for n columns from a seed (splitmix64).  davros's own encoder
 * uses these; LookAtMyQuant's files carry theirs (from torch's generator). */
void tr_signs_from_seed(uint32_t *sign_bits, int n, uint64_t seed);

#endif /* DAVROS_QUANT_RHT_H */
