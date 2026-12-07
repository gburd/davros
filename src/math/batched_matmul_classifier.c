#include "math/batched_matmul.h"
#include "math/parallel_matmul.h"
#include "math/simd_dispatch.h"
#include "core/weights.h"
#include <stdlib.h>

/**
 * Batched classifier-format matmuls (BF16 / block-quantized INT8 / packed
 * INT4). See include/math/batched_matmul.h for the layout convention and
 * the bandwidth-reuse rationale. Each format runs parallel_matmul.c's
 * tokens kernel, which streams a weight row once for a tile of tokens and
 * sums each token in its one-row kernel's order (ROADMAP 3.18).
 */

/* ── BF16 ────────────────────────────────────────────────────────────────── */

void tn_matmul_bf16_batch(float *out, const float *x, const tn_u16 *w,
                           int n, int d, int n_tokens, ThreadPool *tp) {
    /* 2026-10-22: the fused SIMD kernel in parallel_matmul.c (an AVX2 TU)
     * replaces the convert-then-dot task below, which was ~20x slower than
     * the single-token kernel at one row (Phase 23 batched decode). */
    parallel_matmul_bf16_tokens(out, x, w, n, d, n_tokens, tp);
}

/* ── INT8 and INT4 (block-quantized, TN_CLS_QUANT_BLOCK elements/block) ──── */

/* Each token summed block by block as parallel_matmul_i8/i4 sum one row, so
 * a row's logits do not depend on whether it shares its step (row 3-65).
 * INT8 with AVX-512 keeps the task below: each row widened to F32 once, then
 * tn_vec_dot per token, faster there than any form in the one-row order
 * (see parallel_matmul.c), with bits that differ from the one-row kernel's. */
typedef struct {
    float       *out;
    const float *x;
    const tn_u8 *w;
    const float *scales;
    int n, d, n_tokens, n_blocks;
} I8BatchArgs;

static void matmul_i8_batch_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const I8BatchArgs *a = (const I8BatchArgs *)arg;
    const int nb = a->n_blocks;

    float *row_f32 = (float *)malloc((size_t)a->n * sizeof(float));
    if (!row_f32) {
        for (int i = start; i < end; i++) {
            const tn_u8 *row = a->w + (size_t)i * a->n;
            const float *row_scales = a->scales + (size_t)i * nb;
            for (int k = 0; k < a->n_tokens; k++) {
                const float *xk = a->x + (size_t)k * a->n;
                float total = 0.0f;
                for (int b = 0; b < nb; b++) {
                    int blk_start = b * TN_CLS_QUANT_BLOCK;
                    int blk_len = a->n - blk_start;
                    if (blk_len > TN_CLS_QUANT_BLOCK) blk_len = TN_CLS_QUANT_BLOCK;
                    const tn_u8 *brow = row + blk_start;
                    const float *bx = xk + blk_start;
                    float val = 0.0f;
                    for (int j = 0; j < blk_len; j++) {
                        val += (float)((int)brow[j] - 128) * bx[j];
                    }
                    total += val * row_scales[b];
                }
                a->out[(size_t)k * a->d + i] = total;
            }
        }
        return;
    }

    for (int i = start; i < end; i++) {
        const tn_u8 *row = a->w + (size_t)i * a->n;
        const float *row_scales = a->scales + (size_t)i * nb;
        /* Dequantize this row to F32 ONCE, folding each block's scale in
         * directly -- turns the per-token cost below into a single plain
         * dot product over the whole row, not a nested block/element loop
         * repeated per token. */
        for (int b = 0; b < nb; b++) {
            int blk_start = b * TN_CLS_QUANT_BLOCK;
            int blk_len = a->n - blk_start;
            if (blk_len > TN_CLS_QUANT_BLOCK) blk_len = TN_CLS_QUANT_BLOCK;
            float s = row_scales[b];
            for (int j = 0; j < blk_len; j++) {
                row_f32[blk_start + j] = (float)((int)row[blk_start + j] - 128) * s;
            }
        }
        for (int k = 0; k < a->n_tokens; k++) {
            const float *xk = a->x + (size_t)k * a->n;
            a->out[(size_t)k * a->d + i] = tn_vec_dot(row_f32, xk, a->n);
        }
    }
    free(row_f32);
}

void tn_matmul_i8_batch(float *out, const float *x, const tn_u8 *w,
                         const float *scales, int n, int d, int n_tokens, ThreadPool *tp) {
    /* One token: the one-row kernel, whose bits the tokens kernel copies. */
    if (n_tokens == 1) { parallel_matmul_i8(out, x, w, scales, n, d, tp); return; }
    if (parallel_matmul_i8_tokens(out, x, w, scales, n, d, n_tokens, tp)) return;
    int n_blocks = (n + TN_CLS_QUANT_BLOCK - 1) / TN_CLS_QUANT_BLOCK;
    I8BatchArgs args = {
        .out = out, .x = x, .w = w, .scales = scales,
        .n = n, .d = d, .n_tokens = n_tokens, .n_blocks = n_blocks
    };
    if (!tp) {
        matmul_i8_batch_task(&args, 0, 0, d);
        return;
    }
    threadpool_dispatch(tp, matmul_i8_batch_task, &args, d);
}

void tn_matmul_i4_batch(float *out, const float *x, const tn_u8 *w,
                         const float *scales, int n, int d, int n_tokens, ThreadPool *tp) {
    if (n_tokens == 1) { parallel_matmul_i4(out, x, w, scales, n, d, tp); return; }
    parallel_matmul_i4_tokens(out, x, w, scales, n, d, n_tokens, tp);
}
