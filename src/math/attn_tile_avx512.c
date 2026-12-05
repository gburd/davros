/*
 * attn_tile_avx512.c: the AVX-512 score and value tiles of the CPU prompt
 * attention (math/attn_tile.h), each result in the row path's bits. Built
 * with the AVX-512 flags (Makefile AVX512_TUS), so the portable dist build
 * runs it on AVX-512 CPUs; empty in a build without AVX-512.
 */
#include "math/attn_tile.h"

#if TN_HAS_AVX512

#include <immintrin.h>

#if defined(__GNUC__)
#  define AT_INLINE static inline __attribute__((always_inline))
#else
#  define AT_INLINE static inline
#endif

extern float vec_dot_avx512(const float *a, const float *b, int n);

/* Lane j of the result is the sum of a[j]'s 16 lanes by the tree that
 * _mm512_reduce_add_ps uses in vec_dot_avx512 (gcc and clang: a[i] +
 * a[i + 8], then + 4, + 2, + 1; probe/reduce_tree.c checked 2M vectors),
 * run for 16 vectors at once. Each level adds two halves of the pairs it
 * shuffles together; the last leaves the sums in the order kAtPerm undoes. */
static const int kAtPerm[16] = { 0, 2, 1, 3, 8, 10, 9, 11, 4, 6, 5, 7, 12, 14, 13, 15 };

AT_INLINE __m512 at_reduce16(const __m512 a[16]) {
    __m512 x[8], y[4], z[2];
    for (int j = 0; j < 8; j++)
        x[j] = _mm512_add_ps(_mm512_shuffle_f32x4(a[j], a[j + 8], _MM_SHUFFLE(1, 0, 1, 0)),
                             _mm512_shuffle_f32x4(a[j], a[j + 8], _MM_SHUFFLE(3, 2, 3, 2)));
    for (int j = 0; j < 4; j++)
        y[j] = _mm512_add_ps(_mm512_shuffle_f32x4(x[j], x[j + 4], _MM_SHUFFLE(2, 0, 2, 0)),
                             _mm512_shuffle_f32x4(x[j], x[j + 4], _MM_SHUFFLE(3, 1, 3, 1)));
    for (int j = 0; j < 2; j++)
        z[j] = _mm512_add_ps(_mm512_shuffle_ps(y[j], y[j + 2], _MM_SHUFFLE(1, 0, 1, 0)),
                             _mm512_shuffle_ps(y[j], y[j + 2], _MM_SHUFFLE(3, 2, 3, 2)));
    const __m512 f = _mm512_add_ps(_mm512_shuffle_ps(z[0], z[1], _MM_SHUFFLE(2, 0, 2, 0)),
                                   _mm512_shuffle_ps(z[0], z[1], _MM_SHUFFLE(3, 1, 3, 1)));
    return _mm512_permutexvar_ps(_mm512_loadu_si512((const void *)kAtPerm), f);
}

/* 16 consecutive keys (rows hd apart) against one query: each key's
 * vec_dot_avx512 chain (one 16-lane FMA per 16 elements, in order), the
 * 16 trees at once, then + 0.0f (vec_dot_avx512 adds its unused 8-lane
 * sum, which is +0, and that turns a -0 into +0) and the scale. */
AT_INLINE __m512 at_score16(const float *q, const float *k, int hd, float scale) {
    __m512 acc[16];
    for (int j = 0; j < 16; j++) acc[j] = _mm512_setzero_ps();
    for (int c = 0; c < hd; c += 16) {
        const __m512 qv = _mm512_loadu_ps(q + c);
        for (int j = 0; j < 16; j++)
            acc[j] = _mm512_fmadd_ps(qv, _mm512_loadu_ps(k + (size_t)j * hd + c), acc[j]);
    }
    const __m512 s = _mm512_add_ps(at_reduce16(acc), _mm512_setzero_ps());
    return _mm512_mul_ps(s, _mm512_set1_ps(scale));
}

/* The tiles with hd known at the call (64 and 128 inline the offsets). */
AT_INLINE void at_scores(float *S, size_t ld, const float *Q, int nq, const float *K, int nk,
                         int hd, float scale) {
    int j0 = 0;
    for (; j0 + 16 <= nk; j0 += 16)
        for (int q = 0; q < nq; q++)
            _mm512_storeu_ps(S + (size_t)q * ld + j0,
                             at_score16(Q + (size_t)q * hd, K + (size_t)j0 * hd, hd, scale));
    /* Fewer than 16 keys left: the row dot itself. */
    for (; j0 < nk; j0++)
        for (int q = 0; q < nq; q++)
            S[(size_t)q * ld + j0] = vec_dot_avx512(Q + (size_t)q * hd, K + (size_t)j0 * hd, hd) *
                                     scale;
}

void tn_attn_scores_avx512(float *S, size_t ld, const float *Q, int nq, const float *K, int nk,
                           int hd, float scale) {
    if (hd == 64) at_scores(S, ld, Q, nq, K, nk, 64, scale);
    else if (hd == 128) at_scores(S, ld, Q, nq, K, nk, 128, scale);
    else at_scores(S, ld, Q, nq, K, nk, hd, scale);
}

/* Queries per value tile and keys per pass: AT_VQ queries x 64 columns
 * are 24 accumulators, and AT_VK rows (32 KiB at head_dim 128) stay in L1
 * while every query tile and column piece reads them. */
#define AT_VQ 6
#define AT_VK 64

/* O[q][0 .. 16 nc) += P[q][j] * V[j][0 ..] for q < nq (<= AT_VQ), j < nk in
 * order: vec_saxpy_avx512's fmadd(p, v, out) per 16 lanes, the sum kept in
 * registers between keys (the same roundings as its stores). O, P and V
 * point at the tile's first column and key; nc is 1 to 4. */
AT_INLINE void at_values_tile(float *O, size_t o_ld, const float *P, size_t p_ld, const int nq,
                              const float *V, int nk, int hd, const int nc) {
    __m512 acc[AT_VQ][4];
    for (int t = 0; t < nq; t++)
        for (int c = 0; c < nc; c++) acc[t][c] = _mm512_loadu_ps(O + (size_t)t * o_ld + 16 * c);
    for (int j = 0; j < nk; j++) {
        __m512 v[4];
        for (int c = 0; c < nc; c++) v[c] = _mm512_loadu_ps(V + (size_t)j * hd + 16 * c);
        for (int t = 0; t < nq; t++) {
            const __m512 p = _mm512_set1_ps(P[(size_t)t * p_ld + j]);
            for (int c = 0; c < nc; c++) acc[t][c] = _mm512_fmadd_ps(p, v[c], acc[t][c]);
        }
    }
    for (int t = 0; t < nq; t++)
        for (int c = 0; c < nc; c++) _mm512_storeu_ps(O + (size_t)t * o_ld + 16 * c, acc[t][c]);
}

/* One query tile of nq <= AT_VQ queries, with nq and nc constant at each
 * call so the tile's sums stay in registers. */
AT_INLINE void at_values_nc(float *O, size_t o_ld, const float *P, size_t p_ld, int nq,
                            const float *V, int nk, int hd, const int nc) {
    switch (nq) {
    case 6: at_values_tile(O, o_ld, P, p_ld, 6, V, nk, hd, nc); break;
    case 5: at_values_tile(O, o_ld, P, p_ld, 5, V, nk, hd, nc); break;
    case 4: at_values_tile(O, o_ld, P, p_ld, 4, V, nk, hd, nc); break;
    case 3: at_values_tile(O, o_ld, P, p_ld, 3, V, nk, hd, nc); break;
    case 2: at_values_tile(O, o_ld, P, p_ld, 2, V, nk, hd, nc); break;
    default: at_values_tile(O, o_ld, P, p_ld, 1, V, nk, hd, nc); break;
    }
}

void tn_attn_values_avx512(float *O, size_t o_ld, const float *P, size_t p_ld, int nq,
                           const float *V, size_t v_ld, int nk, int ncols) {
    /* Keys in passes of AT_VK, each pass's columns in pieces of 64, the last
     * of 16 to 64 (ncols is a multiple of 16): a pass's V rows are read once
     * from memory and again from L1 for the other pieces. */
    const int hd = (int)v_ld;   /* the tile's row stride */
    for (int j0 = 0; j0 < nk; j0 += AT_VK) {
        const int kn = nk - j0 < AT_VK ? nk - j0 : AT_VK;
        for (int c0 = 0; c0 < ncols; c0 += 64) {
            const int nc = ncols - c0 < 64 ? (ncols - c0) / 16 : 4;
            const float *Vj = V + (size_t)j0 * hd + c0;
            for (int q0 = 0; q0 < nq; q0 += AT_VQ) {
                float *Oq = O + (size_t)q0 * o_ld + c0;
                const float *Pq = P + (size_t)q0 * p_ld + j0;
                const int tq = nq - q0 < AT_VQ ? nq - q0 : AT_VQ;
                switch (nc) {
                case 4: at_values_nc(Oq, o_ld, Pq, p_ld, tq, Vj, kn, hd, 4); break;
                case 3: at_values_nc(Oq, o_ld, Pq, p_ld, tq, Vj, kn, hd, 3); break;
                case 2: at_values_nc(Oq, o_ld, Pq, p_ld, tq, Vj, kn, hd, 2); break;
                default: at_values_nc(Oq, o_ld, Pq, p_ld, tq, Vj, kn, hd, 1); break;
                }
            }
        }
    }
}

#endif /* TN_HAS_AVX512 */
