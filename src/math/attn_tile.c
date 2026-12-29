/*
 * attn_tile.c: the entry points of the attention tiles (math/attn_tile.h).
 * Built at the baseline ISA with the dispatch macros (as gemm_tiled.c), so
 * the portable dist build checks which tn_vec_dot runs before any AVX-512
 * instruction does.
 */
#include "math/attn_tile.h"
#include "math/simd_dispatch.h"
#include <stdatomic.h>
#include <stdlib.h>

/* The portable dist build compiles this file at the baseline ISA and
 * defines TN_FORCE_DISPATCH_ALL, so the AVX-512 form below is present;
 * tn_vec_dot, chosen at run time by CPUID, decides whether it runs. This
 * file has no intrinsics, so the macro cannot make the compiler emit AVX
 * here. */
#ifdef TN_FORCE_DISPATCH_ALL
#undef  TN_HAS_AVX2
#define TN_HAS_AVX2 1
#undef  TN_HAS_AVX512
#define TN_HAS_AVX512 1
#endif

#if TN_HAS_AVX512
extern float vec_dot_avx512(const float *a, const float *b, int n);
extern void vec_saxpy_avx512(float *out, float scale, const float *v, int n);
#endif
#if TN_HAS_AVX2
extern float vec_dot_avx2(const float *a, const float *b, int n);
extern void vec_saxpy_avx2(float *out, float scale, const float *v, int n);
#endif

/* Which tile form mirrors the dot and saxpy simd_dispatch chose. */
enum { AT_NONE, AT_AVX2, AT_AVX512 };
static int at_form(void) {
#if TN_HAS_AVX512
    if (tn_vec_dot == vec_dot_avx512 && tn_vec_saxpy == vec_saxpy_avx512) return AT_AVX512;
#endif
#if TN_HAS_AVX2
    if (tn_vec_dot == vec_dot_avx2 && tn_vec_saxpy == vec_saxpy_avx2) return AT_AVX2;
#endif
    return AT_NONE;
}

int tn_attn_tile_ok(int hd) {
    /* DAVROS_ATTN_TILES=0 keeps the row path, for an A/B. Every thread that
     * runs a forward pass asks, so the first call may come from several at
     * once: each stores the same value. */
    static atomic_int env = -1;
    int v = atomic_load(&env);
    if (v < 0) {
        const char *e = getenv("DAVROS_ATTN_TILES");
        v = e && e[0] == '0' ? 0 : 1;
        atomic_store(&env, v);
    }
    return v && hd > 0 && hd % 16 == 0 && at_form() != AT_NONE;
}

void tn_attn_tile_scores(float *S, size_t ld, const float *Q, int nq, const float *K, int nk,
                         int hd, float scale) {
    switch (at_form()) {
#if TN_HAS_AVX512
    case AT_AVX512: tn_attn_scores_avx512(S, ld, Q, nq, K, nk, hd, scale); break;
#endif
#if TN_HAS_AVX2
    case AT_AVX2: tn_attn_scores_avx2(S, ld, Q, nq, K, nk, hd, scale); break;
#endif
    default: break;
    }
#if !TN_HAS_AVX2 && !TN_HAS_AVX512
    (void)S; (void)ld; (void)Q; (void)nq; (void)K; (void)nk; (void)hd; (void)scale;
#endif
}

void tn_attn_tile_values(float *O, size_t o_ld, const float *P, size_t p_ld, int nq,
                         const float *V, size_t v_ld, int nk, int ncols) {
    switch (at_form()) {
#if TN_HAS_AVX512
    case AT_AVX512: tn_attn_values_avx512(O, o_ld, P, p_ld, nq, V, v_ld, nk, ncols); break;
#endif
#if TN_HAS_AVX2
    case AT_AVX2: tn_attn_values_avx2(O, o_ld, P, p_ld, nq, V, v_ld, nk, ncols); break;
#endif
    default: break;
    }
#if !TN_HAS_AVX2 && !TN_HAS_AVX512
    (void)O; (void)o_ld; (void)P; (void)p_ld; (void)nq; (void)V; (void)v_ld; (void)nk;
    (void)ncols;
#endif
}
