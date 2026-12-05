#ifndef TN_ATTN_TILE_H
#define TN_ATTN_TILE_H

/*
 * attn_tile.h: score and value tiles for the CPU prompt attention
 * (2026-12-02, ROADMAP 3.2), for a block of query vectors that read the
 * same keys (transformer/attention.c, the tiled read phase).
 *
 * Each result has the bits the row path gives it: a score is
 * tn_vec_dot(q, k, hd) * scale, an output the same tn_vec_saxpy() calls in
 * key order. The tiles exist for AVX-512 (math/attn_tile_avx512.c) and
 * AVX2 (attn_tile_avx2.c), each used where tn_vec_dot is that ISA's form:
 * one FMA chain per pair, 16 or 8 lanes, reduced by the dot's own
 * horizontal sum, which the score tile runs for 16 or 8 pairs at once with
 * shuffles. Elsewhere (NEON, scalar) tn_attn_tile_ok() is 0 and the caller
 * keeps its own path.
 *
 * NB: for finite inputs. With a NaN in two lanes of one sum the payload of
 * the NaN that comes out can differ from the row path's.
 */

#include "core/platform.h"
#include <stddef.h>

/* 1 when the tiles run here for head_dim hd: tn_vec_dot and tn_vec_saxpy
 * are the AVX-512 or AVX2 forms they mirror and hd is a multiple of 16. */
int tn_attn_tile_ok(int hd);

/* S[q * ld + j] = tn_vec_dot(Q + q * hd, K + j * hd, hd) * scale for q < nq,
 * j < nk, bit for bit. Needs tn_attn_tile_ok(hd). */
void tn_attn_tile_scores(float *S, size_t ld, const float *Q, int nq, const float *K, int nk,
                         int hd, float scale);

/* For each q < nq, for j = 0 .. nk - 1 in order:
 * tn_vec_saxpy(O + q * o_ld, P[q * p_ld + j], V + j * v_ld, ncols), bit for
 * bit: ncols columns of V's rows, v_ld floats apart, so a caller may split a
 * head's columns between threads. Needs tn_attn_tile_ok(ncols). */
void tn_attn_tile_values(float *O, size_t o_ld, const float *P, size_t p_ld, int nq,
                         const float *V, size_t v_ld, int nk, int ncols);

/* The kernels behind the two calls above (attn_tile_avx512.c and
 * attn_tile_avx2.c, each in a build with its ISA). Call them through
 * tn_attn_tile_*. */
void tn_attn_scores_avx512(float *S, size_t ld, const float *Q, int nq, const float *K, int nk,
                           int hd, float scale);
void tn_attn_values_avx512(float *O, size_t o_ld, const float *P, size_t p_ld, int nq,
                           const float *V, size_t v_ld, int nk, int ncols);
void tn_attn_scores_avx2(float *S, size_t ld, const float *Q, int nq, const float *K, int nk,
                         int hd, float scale);
void tn_attn_values_avx2(float *O, size_t o_ld, const float *P, size_t p_ld, int nq,
                         const float *V, size_t v_ld, int nk, int ncols);

#endif /* TN_ATTN_TILE_H */
