/*
 * attn_tile_avx2.c: the AVX2 score and value tiles of the CPU prompt
 * attention (math/attn_tile.h), each result in the row path's bits. Built
 * with the AVX2 flags (Makefile AVX2_TUS), so the portable dist build runs
 * it on AVX2 CPUs; empty in a build without AVX2.
 */
#include "math/attn_tile.h"

#if TN_HAS_AVX2

#include <immintrin.h>

#if defined(__GNUC__)
#  define AT_INLINE static inline __attribute__((always_inline))
#else
#  define AT_INLINE static inline
#endif

/* Lane j of the result is vec_dot_avx2's horizontal sum of a[j]:
 * s4[i] = a[i] + a[i + 4], then (s4[0] + s4[1]) + (s4[2] + s4[3]), for 8
 * vectors at once. The 128-bit swap gives each vector's s4 (a[j] in the
 * low half, a[j + 4] in the high), and two hadds the pair sums in order. */
AT_INLINE __m256 at2_reduce8(const __m256 a[8]) {
    __m256 x[4];
    for (int j = 0; j < 4; j++)
        x[j] = _mm256_add_ps(_mm256_permute2f128_ps(a[j], a[j + 4], 0x20),
                             _mm256_permute2f128_ps(a[j], a[j + 4], 0x31));
    const __m256 y0 = _mm256_hadd_ps(x[0], x[1]), y1 = _mm256_hadd_ps(x[2], x[3]);
    return _mm256_hadd_ps(y0, y1);
}

/* 8 consecutive keys (rows hd apart) against one query: each key's
 * vec_dot_avx2 chain (one 8-lane FMA per 8 elements, in order), the 8
 * sums at once, then the scale. hd is a multiple of 8, so there is no
 * scalar tail. */
AT_INLINE __m256 at2_score8(const float *q, const float *k, int hd, float scale) {
    __m256 acc[8];
    for (int j = 0; j < 8; j++) acc[j] = _mm256_setzero_ps();
    for (int c = 0; c < hd; c += 8) {
        const __m256 qv = _mm256_loadu_ps(q + c);
        for (int j = 0; j < 8; j++)
            acc[j] = _mm256_fmadd_ps(qv, _mm256_loadu_ps(k + (size_t)j * hd + c), acc[j]);
    }
    return _mm256_mul_ps(at2_reduce8(acc), _mm256_set1_ps(scale));
}

extern float vec_dot_avx2(const float *a, const float *b, int n);

AT_INLINE void at2_scores(float *S, size_t ld, const float *Q, int nq, const float *K, int nk,
                          int hd, float scale) {
    int j0 = 0;
    for (; j0 + 8 <= nk; j0 += 8)
        for (int q = 0; q < nq; q++)
            _mm256_storeu_ps(S + (size_t)q * ld + j0,
                             at2_score8(Q + (size_t)q * hd, K + (size_t)j0 * hd, hd, scale));
    /* Fewer than 8 keys left: the row dot itself. */
    for (; j0 < nk; j0++)
        for (int q = 0; q < nq; q++)
            S[(size_t)q * ld + j0] = vec_dot_avx2(Q + (size_t)q * hd, K + (size_t)j0 * hd, hd) *
                                     scale;
}

void tn_attn_scores_avx2(float *S, size_t ld, const float *Q, int nq, const float *K, int nk,
                         int hd, float scale) {
    if (hd == 64) at2_scores(S, ld, Q, nq, K, nk, 64, scale);
    else if (hd == 128) at2_scores(S, ld, Q, nq, K, nk, 128, scale);
    else at2_scores(S, ld, Q, nq, K, nk, hd, scale);
}

/* Queries per value tile, columns per tile and keys per pass: 6 queries x
 * 16 columns are 12 accumulators of the 16 YMM registers, and AT2_VK rows
 * stay in L1 while every query tile reads them. */
#define AT2_VQ 6
#define AT2_VK 64

/* O[q][0 .. 16) += P[q][j] * V[j][0 .. 16) for q < nq (<= AT2_VQ), j < nk
 * in order: vec_saxpy_avx2's fmadd(p, v, out) per 8 lanes, the sum kept in
 * registers between keys (the same roundings as its stores). */
AT_INLINE void at2_values_tile(float *O, size_t o_ld, const float *P, size_t p_ld, const int nq,
                               const float *V, int nk, int hd) {
    __m256 acc[AT2_VQ][2];
    for (int t = 0; t < nq; t++)
        for (int c = 0; c < 2; c++) acc[t][c] = _mm256_loadu_ps(O + (size_t)t * o_ld + 8 * c);
    for (int j = 0; j < nk; j++) {
        const __m256 v0 = _mm256_loadu_ps(V + (size_t)j * hd);
        const __m256 v1 = _mm256_loadu_ps(V + (size_t)j * hd + 8);
        for (int t = 0; t < nq; t++) {
            const __m256 p = _mm256_set1_ps(P[(size_t)t * p_ld + j]);
            acc[t][0] = _mm256_fmadd_ps(p, v0, acc[t][0]);
            acc[t][1] = _mm256_fmadd_ps(p, v1, acc[t][1]);
        }
    }
    for (int t = 0; t < nq; t++)
        for (int c = 0; c < 2; c++) _mm256_storeu_ps(O + (size_t)t * o_ld + 8 * c, acc[t][c]);
}

void tn_attn_values_avx2(float *O, size_t o_ld, const float *P, size_t p_ld, int nq,
                         const float *V, size_t v_ld, int nk, int ncols) {
    const int hd = (int)v_ld;   /* the tile's row stride */
    for (int j0 = 0; j0 < nk; j0 += AT2_VK) {
        const int kn = nk - j0 < AT2_VK ? nk - j0 : AT2_VK;
        for (int c0 = 0; c0 < ncols; c0 += 16) {
            const float *Vj = V + (size_t)j0 * hd + c0;
            for (int q0 = 0; q0 < nq; q0 += AT2_VQ) {
                float *Oq = O + (size_t)q0 * o_ld + c0;
                const float *Pq = P + (size_t)q0 * p_ld + j0;
                /* A constant query count each, so the tile's sums stay in registers. */
                switch (nq - q0 < AT2_VQ ? nq - q0 : AT2_VQ) {
                case 6: at2_values_tile(Oq, o_ld, Pq, p_ld, 6, Vj, kn, hd); break;
                case 5: at2_values_tile(Oq, o_ld, Pq, p_ld, 5, Vj, kn, hd); break;
                case 4: at2_values_tile(Oq, o_ld, Pq, p_ld, 4, Vj, kn, hd); break;
                case 3: at2_values_tile(Oq, o_ld, Pq, p_ld, 3, Vj, kn, hd); break;
                case 2: at2_values_tile(Oq, o_ld, Pq, p_ld, 2, Vj, kn, hd); break;
                default: at2_values_tile(Oq, o_ld, Pq, p_ld, 1, Vj, kn, hd); break;
                }
            }
        }
    }
}

#endif /* TN_HAS_AVX2 */
