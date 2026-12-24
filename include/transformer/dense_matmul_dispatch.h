#ifndef TN_DENSE_MATMUL_DISPATCH_H
#define TN_DENSE_MATMUL_DISPATCH_H

/* Shared per-projection matmul dispatch for the generic dense forward path
 * (attention.c / ffn.c). Each projection (wq/wk/wv/wo/w1/w2/w3) carries its
 * own WEIGHT_TYPE_* (see weights.h) since mixed-precision GGUF schemes such
 * as Q4_K_M assign different quant types to different tensor roles within
 * the same model. Centralized here so the dispatch logic exists in exactly
 * one place, not duplicated (and liable to drift) across both call sites. */

#include "core/weights.h"
#include "math/parallel_matmul.h"
#include "math/matmul_f16.h"
#include "math/matmul_q2_0.h"
#include "math/matmul_q4k.h"
#include "math/matmul_q4k_x8.h"
#include "math/matmul_q6k.h"
#include "math/matmul_kq.h"
#include "math/q8_0_act.h"
#include "math/q8_0_r16.h"
#include "math/matmul_q8_0.h"
#include "math/matmul_trellis.h"
#include "core/gguf_reader.h"
#include "math/batched_matmul.h"
#include "math/cpu_features.h"
#include "math/gemm_tiled.h"
#include "threading/thread_pool.h"
#include "math/act_rows.h"
#include <stdlib.h>

/* Bound for the stack Q8K activation buffer below — matches
 * ATTN_PREQ_BUF_SIZE/FFN_PREQ_BUF_SIZE's 16384-element cap (attention.c,
 * ffn.c) expressed in 256-element Q8K blocks. */
#define TN_DENSE_DISPATCH_MAX_Q8K_BLOCKS 64

/* Tests only: 1 = Q8_0 projections use F32 activations (matmul_q8_0.c)
 * instead of the 8-bit-activation integer dots, on the single-row path and
 * (row by row) on the batched one, so a reference without activation
 * rounding can be compared bit-close with the GPU (tests/test_vk_model.c,
 * tests/test_backend_split.c). The MoE executor honors it too: Q8_0 experts
 * then dot F32 activations with the bits of F32 copies of their weights
 * (moe_experts.c's q8_0_f32_rows); K-quant experts keep their 8-bit ones,
 * as dense K-quant projections do. Defined in parallel_matmul.c. */
extern int tn_q8_0_f32_activations;

/* GGUF type of a projection parallel_matmul_kq_tokens() runs (matmul_kq.h: Q5_K, Q3_K, Q2_K,
 * IQ4_XS, and the IQ2/IQ3/IQ1 types of matmul_iq23.h), or -1 for another WEIGHT_TYPE_*. */
static inline int tn_kq_gguf_type(int wtype) {
    switch (wtype) {
    case WEIGHT_TYPE_Q5K:    return GGUF_TYPE_Q5_K;
    case WEIGHT_TYPE_Q3K:    return GGUF_TYPE_Q3_K;
    case WEIGHT_TYPE_Q2K:    return GGUF_TYPE_Q2_K;
    case WEIGHT_TYPE_IQ4XS:  return GGUF_TYPE_IQ4_XS;
    case WEIGHT_TYPE_IQ2XS:  return GGUF_TYPE_IQ2_XS;
    case WEIGHT_TYPE_IQ2S:   return GGUF_TYPE_IQ2_S;
    case WEIGHT_TYPE_IQ3XXS: return GGUF_TYPE_IQ3_XXS;
    case WEIGHT_TYPE_IQ3S:   return GGUF_TYPE_IQ3_S;
    case WEIGHT_TYPE_IQ1M:   return GGUF_TYPE_IQ1_M;
    case WEIGHT_TYPE_IQ2XXS: return GGUF_TYPE_IQ2_XXS;
    case WEIGHT_TYPE_IQ1S:   return GGUF_TYPE_IQ1_S;
    default:                 return -1;
    }
}

/* Bytes of one row of n_inner weights of a WEIGHT_TYPE_* projection, so a
 * caller can step through a stack of matrices (MLA's per-head attn_k_b /
 * attn_v_b); 0 for the types that are not plain rows (Q4_K_X8, Q8_0_R16,
 * Q2_0, ternary, trellis). */
static inline size_t tn_dense_row_bytes(int wtype, int n_inner) {
    const size_t n = (size_t)n_inner;
    switch (wtype) {
    case WEIGHT_TYPE_F32:  return n * 4;
    case WEIGHT_TYPE_F16:  return n * 2;
    case WEIGHT_TYPE_BF16: return n * 2;
    case WEIGHT_TYPE_Q4K:  return n / 256 * 144;
    case WEIGHT_TYPE_Q6K:  return n / 256 * 210;
    case WEIGHT_TYPE_Q5K:  return n / 256 * 176;
    case WEIGHT_TYPE_Q3K:  return n / 256 * 110;
    case WEIGHT_TYPE_Q2K:  return n / 256 * 84;
    case WEIGHT_TYPE_IQ4XS: return n / 256 * 136;
    case WEIGHT_TYPE_IQ2XS: return n / 256 * 74;
    case WEIGHT_TYPE_IQ2S:  return n / 256 * 82;
    case WEIGHT_TYPE_IQ3XXS: return n / 256 * 98;
    case WEIGHT_TYPE_IQ3S:  return n / 256 * 110;
    case WEIGHT_TYPE_IQ1M:  return n / 256 * 56;
    case WEIGHT_TYPE_IQ2XXS: return n / 256 * 66;
    case WEIGHT_TYPE_IQ1S:  return n / 256 * 50;
    case WEIGHT_TYPE_IQ4NL: return n / 32 * 18;
    case WEIGHT_TYPE_Q8_0: return n / 32 * 34;
    case WEIGHT_TYPE_Q5_0: return n / 32 * 22;
    case WEIGHT_TYPE_Q5_1: return n / 32 * 24;
    case WEIGHT_TYPE_Q4_0: return n / 32 * 18;
    case WEIGHT_TYPE_Q4_1: return n / 32 * 20;
    default:               return 0;
    }
}

static inline void tn_dense_matmul_dispatch(float *out, const float *x,
                                             const tn_i8 *w, int wtype,
                                             int n, int d, ThreadPool *tp) {
    switch (wtype) {
    /* One row in tn_vec_dot's order, as the batched steps (ROADMAP 3.18):
     * a row's bits do not depend on whether it shares its step. With the
     * scalar backend forced, the batched kernel at one token (row 3-61). */
    case WEIGHT_TYPE_F16:
        if (tn_gemv_tiled_f16(out, x, (const tn_u16 *)w, n, d, 0, tp)) break;
        if (tn_cpu_force_scalar()) tn_matmul_f16_batch(out, x, (const tn_u16 *)w, n, d, 1, tp);
        else parallel_matmul_f16(out, x, (const tn_u16 *)w, n, d, tp);
        break;
    case WEIGHT_TYPE_BF16:
        if (tn_gemv_tiled_f16(out, x, (const tn_u16 *)w, n, d, 1, tp)) break;
        if (tn_cpu_force_scalar()) tn_matmul_bf16w_batch(out, x, (const tn_u16 *)w, n, d, 1, tp);
        else parallel_matmul_bf16(out, x, (const tn_u16 *)w, n, d, tp);
        break;
    case WEIGHT_TYPE_Q4K:
        parallel_matmul_q4k(out, x, (const uint8_t *)w, n, d, tp);
        break;
    case WEIGHT_TYPE_Q4K_X8: {
        /* Inputs past the stack bound (Gemma 4 31B's ffn_down: 21504) take
         * a heap buffer; on OOM out is left untouched, as
         * parallel_matmul_q4k does. */
        int n_blocks = n / 256;
        TnQ8KActBlock stack_acts[TN_DENSE_DISPATCH_MAX_Q8K_BLOCKS];
        TnQ8KActBlock *acts = n_blocks <= TN_DENSE_DISPATCH_MAX_Q8K_BLOCKS
                            ? stack_acts
                            : (TnQ8KActBlock *)malloc((size_t)n_blocks * sizeof(TnQ8KActBlock));
        if (!acts) break;
        tn_quantize_q8k(acts, x, n_blocks);
        parallel_matmul_q4k_x8_preq(out, acts, (const TnQ4KX8Block *)w, n_blocks, d, tp);
        if (acts != stack_acts) free(acts);
        break;
    }
    case WEIGHT_TYPE_Q2_0:
        parallel_matmul_q2_0(out, x, (const uint8_t *)w, n, d, tp);
        break;
    case WEIGHT_TYPE_Q6K:
        parallel_matmul_q6k(out, x, (const uint8_t *)w, n, d, tp);
        break;
    case WEIGHT_TYPE_Q5_0:
        parallel_matmul_q8a(out, x, (const uint8_t *)w, GGUF_TYPE_Q5_0, n, d, tp);
        break;
    case WEIGHT_TYPE_Q5_1:
        parallel_matmul_q8a(out, x, (const uint8_t *)w, GGUF_TYPE_Q5_1, n, d, tp);
        break;
    case WEIGHT_TYPE_IQ4NL:
        parallel_matmul_q8a(out, x, (const uint8_t *)w, GGUF_TYPE_IQ4_NL, n, d, tp);
        break;
    case WEIGHT_TYPE_Q4_0:
        parallel_matmul_q8a(out, x, (const uint8_t *)w, GGUF_TYPE_Q4_0, n, d, tp);
        break;
    case WEIGHT_TYPE_Q4_1:
        parallel_matmul_q8a(out, x, (const uint8_t *)w, GGUF_TYPE_Q4_1, n, d, tp);
        break;
    case WEIGHT_TYPE_Q8_0:
        if (tn_q8_0_f32_activations) parallel_matmul_q8_0(out, x, (const uint8_t *)w, n, d, tp);
        else parallel_matmul_q8a(out, x, (const uint8_t *)w, GGUF_TYPE_Q8_0, n, d, tp);
        break;
    case WEIGHT_TYPE_Q8_0_R16:
        if (tn_q8_0_f32_activations)
            parallel_matmul_q8_0_r16_f32(out, x, (const uint8_t *)w, n, d, tp);
        else
            parallel_matmul_q8_0_r16(out, x, (const uint8_t *)w, n, d, tp);
        break;
    case WEIGHT_TYPE_Q5K:
    case WEIGHT_TYPE_Q3K:
    case WEIGHT_TYPE_Q2K:
    case WEIGHT_TYPE_IQ4XS:
    case WEIGHT_TYPE_IQ2XS:
    case WEIGHT_TYPE_IQ2S:
    case WEIGHT_TYPE_IQ3XXS:
    case WEIGHT_TYPE_IQ3S:
    case WEIGHT_TYPE_IQ1M:
    case WEIGHT_TYPE_IQ2XXS:
    case WEIGHT_TYPE_IQ1S:
        parallel_matmul_kq_tokens(out, x, (const uint8_t *)w, tn_kq_gguf_type(wtype), n, d, 1, tp);
        break;
    case WEIGHT_TYPE_TRELLIS:
        /* n and d were checked against the matrix at load. */
        tr_matmul(out, x, (const TrMatrix *)(const void *)w, 1, tp);
        break;
    default: /* WEIGHT_TYPE_F32 */
        parallel_matmul_float32(out, x, (const float *)w, n, d, tp);
        break;
    }
}

/* True when three projections over one input are all Q8_0, or all
 * Q8_0_R16, on the 8-bit activation path, so tn_q8_0_multi can run them in
 * one dispatch (pass t0 again for an unused third). */
static inline int tn_q8_0_shared_input(int t0, int t1, int t2) {
    return !tn_q8_0_f32_activations && (t0 == WEIGHT_TYPE_Q8_0 || t0 == WEIGHT_TYPE_Q8_0_R16) &&
           t1 == t0 && t2 == t0;
}

/* The m matrices of type wtype (tn_q8_0_shared_input) over x in one
 * dispatch, as parallel_matmul_q8a_multi. Returns 0, or -1 (outs
 * untouched). */
static inline int tn_q8_0_multi(float *const *outs, const float *x, const tn_i8 *const *ws,
                                const int *ds, int m, int n, int wtype, ThreadPool *tp) {
    const uint8_t *const *w8 = (const uint8_t *const *)(const void *)ws;
    if (wtype == WEIGHT_TYPE_Q8_0_R16)
        return parallel_matmul_q8_0_r16_multi(outs, x, w8, ds, m, n, tp);
    return parallel_matmul_q8a_multi(outs, x, w8, ds, m, n, tp);
}

/* True for weight types that consume pre-quantized Q8K activation blocks
 * (Q4K and its x8-repacked variant) — used by attention.c/ffn.c to decide
 * whether Q/K/V (or gate/up) share a single quantize-once Q8K buffer
 * instead of each independently re-quantizing the same input. */
static inline int tn_is_q4k_family(int wtype) {
    return wtype == WEIGHT_TYPE_Q4K || wtype == WEIGHT_TYPE_Q4K_X8;
}

/* Like tn_dense_matmul_dispatch but takes pre-quantized Q8K activation
 * blocks — caller must have already checked tn_is_q4k_family(wtype). */
static inline void tn_dense_matmul_dispatch_preq(float *out, const TnQ8KActBlock *acts,
                                                  const tn_i8 *w, int wtype,
                                                  int n, int d, ThreadPool *tp) {
    if (wtype == WEIGHT_TYPE_Q4K_X8) {
        parallel_matmul_q4k_x8_preq(out, acts, (const TnQ4KX8Block *)w, n / 256, d, tp);
    } else {
        parallel_matmul_q4k_preq(out, acts, (const uint8_t *)w, n, d, tp);
    }
}

/* Phase 18 (speculative decoding): batched variant of
 * tn_dense_matmul_dispatch() — `x` is [n_tokens][n] row-major, `out` is
 * [n_tokens][d] row-major (see include/math/batched_matmul.h).
 *
 * WEIGHT_TYPE_F16, F32, Q4_K, Q4_K_X8, Q6_K and (2026-10-22) Q8_0/Q5_0/Q5_1 get real batched kernels
 * (each weight row read from RAM once, reused across all n_tokens
 * candidates). Q2_0 still falls back to n_tokens sequential single-token
 * calls through the exact same per-token dispatch above -- correct (matches
 * the non-batched forward pass bit-for-bit), but without the RAM-bandwidth
 * win for those formats. Documented Phase 18-B follow-up, not silently
 * accepted -- see docs/architecture/IMPLEMENTATION_PLAN.md's Phase 18
 * section and docs/ai/decision-log.md. */
/* --imatrix-collect (quant/imatrix_collect.h): sees the n_tokens input rows
 * of n columns of every batched projection of weight w. NULL otherwise. */
extern void (*tn_imatrix_hook)(const tn_i8 *w, const float *x, int n, int n_tokens);

static inline void tn_dense_matmul_dispatch_batch(float *out, const float *x,
                                                    const tn_i8 *w, int wtype,
                                                    int n, int d, int n_tokens,
                                                    ThreadPool *tp) {
    if (tn_imatrix_hook) tn_imatrix_hook(w, x, n, n_tokens);
    if (wtype == WEIGHT_TYPE_F16) {
        tn_matmul_f16_batch(out, x, (const tn_u16 *)w, n, d, n_tokens, tp);
        return;
    }
    if (wtype == WEIGHT_TYPE_BF16) {
        tn_matmul_bf16w_batch(out, x, (const tn_u16 *)w, n, d, n_tokens, tp);
        return;
    }
    if (wtype == WEIGHT_TYPE_TRELLIS &&
        tr_matmul(out, x, (const TrMatrix *)(const void *)w, n_tokens, tp) == 0)
        return;
    /* Phase 18-B: Q4_K and its x8-repacked form read the weights once per
     * batch too (bit-identical to the per-token loop below). */
    if (wtype == WEIGHT_TYPE_F32) {
        tn_matmul_f32_batch(out, x, (const float *)w, n, d, n_tokens, tp);
        return;
    }
    if (wtype == WEIGHT_TYPE_Q6K) {
        parallel_matmul_q6k_tokens(out, x, (const uint8_t *)w, n, d, n_tokens, tp);
        return;
    }
    if (wtype == WEIGHT_TYPE_Q4K) {
        parallel_matmul_q4k_tokens(out, x, (const uint8_t *)w, n, d, n_tokens, tp);
        return;
    }
    /* 2026-10-22 (Phase 23 batched decode): Q8_0/Q5_0/Q5_1 read each weight
     * row once per batch as well. */
    if ((wtype == WEIGHT_TYPE_Q8_0 && !tn_q8_0_f32_activations) ||
        wtype == WEIGHT_TYPE_Q5_0 || wtype == WEIGHT_TYPE_Q5_1 ||
        wtype == WEIGHT_TYPE_Q4_0 || wtype == WEIGHT_TYPE_Q4_1 || wtype == WEIGHT_TYPE_IQ4NL) {
        int gt = wtype == WEIGHT_TYPE_Q8_0 ? GGUF_TYPE_Q8_0
               : wtype == WEIGHT_TYPE_Q5_0 ? GGUF_TYPE_Q5_0
               : wtype == WEIGHT_TYPE_Q5_1 ? GGUF_TYPE_Q5_1
               : wtype == WEIGHT_TYPE_Q4_0 ? GGUF_TYPE_Q4_0
               : wtype == WEIGHT_TYPE_IQ4NL ? GGUF_TYPE_IQ4_NL : GGUF_TYPE_Q4_1;
        if (parallel_matmul_q8a_tokens(out, x, (const uint8_t *)w, gt, n, d, n_tokens, tp) == 0)
            return;
    }
    if (wtype == WEIGHT_TYPE_Q8_0_R16 && !tn_q8_0_f32_activations &&
        parallel_matmul_q8_0_r16_tokens(out, x, (const uint8_t *)w, n, d, n_tokens, tp) == 0)
        return;
    if (tn_kq_gguf_type(wtype) >= 0 &&
        parallel_matmul_kq_tokens(out, x, (const uint8_t *)w, tn_kq_gguf_type(wtype), n, d,
                                  n_tokens, tp) == 0)
        return;
    if (wtype == WEIGHT_TYPE_Q4K_X8) {
        int n_blocks = n / 256;
        TnQ8KActBlock *acts = (TnQ8KActBlock *)malloc((size_t)n_tokens * n_blocks * sizeof(TnQ8KActBlock));
        if (acts) {
            tn_quantize_q8k_rows(acts, x, n, n_tokens, tp);
            parallel_matmul_q4k_x8_tokens_preq(out, acts, (const TnQ4KX8Block *)w,
                                               n_blocks, d, n_tokens, tp);
            free(acts);
            return;
        }
    }
    for (int k = 0; k < n_tokens; k++) {
        tn_dense_matmul_dispatch(out + (size_t)k * d, x + (size_t)k * n, w, wtype, n, d, tp);
    }
}

#endif /* TN_DENSE_MATMUL_DISPATCH_H */
