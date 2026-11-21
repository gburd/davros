#include "math/lora_matmul.h"
#include "math/simd_dispatch.h"
#include "core/platform.h"
#include "memory/thread_buf.h"
#include <stdlib.h>
#include <string.h>

/*
 * lora_apply() computes out += scale * (B @ (A @ x)) in two small steps:
 *
 *   1. tmp[r] = dot(A_row_r, x)  for r in [0, rank)  -- A is [rank x n]
 *   2. out[i] += scale * dot(B_row_i, tmp)  for i in [0, d) -- B is [d x rank]
 *
 * Both dot products go through tn_vec_dot() (math/simd_dispatch.h), the
 * same SIMD-dispatched kernel the single-token dense/GQA attention path's
 * own dot products already use -- and the exact lesson learned fixing
 * Phase 18's scalar-batched-kernel regression (docs/ai/mistakes.md,
 * 2026-09-24): never hand-roll a scalar accumulator loop on this hardware.
 *
 * Step 1 (rank rows, each an O(n) dot product) is small by construction
 * (rank is typically 8-128) and run directly, not thread-dispatched --
 * dispatching a handful of rows across worker threads would add more
 * overhead than it saves. Step 2 (up to `d` rows, e.g. thousands for a
 * large FFN down-projection) is row-distributed across the thread pool,
 * mirroring src/math/parallel_matmul.c's own task-per-output-row pattern.
 */

typedef struct {
    float       *out;
    const float *tmp;
    const float *B;
    int          rank;
    float        scale;
} LoraBStepArgs;

static void lora_b_step_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    LoraBStepArgs *a = (LoraBStepArgs *)arg;
    for (int i = start; i < end; i++) {
        const float *b_row = a->B + (size_t)i * a->rank;
        a->out[i] += a->scale * tn_vec_dot(b_row, a->tmp, a->rank);
    }
}

void lora_apply(float *out, const float *x, const LoRAModule *mod,
                 int n, int d, ThreadPool *tp) {
    if (!mod || mod->rank == 0) return;

    float *tmp = (float *)malloc((size_t)mod->rank * sizeof(float));
    if (!tmp) return; /* OOM: skip the correction rather than crash generation */

    for (int r = 0; r < mod->rank; r++) {
        const float *a_row = mod->A + (size_t)r * n;
        tmp[r] = tn_vec_dot(a_row, x, n);
    }

    LoraBStepArgs args = { .out = out, .tmp = tmp, .B = mod->B,
                            .rank = mod->rank, .scale = mod->scale };
    if (!tp) {
        lora_b_step_task(&args, 0, 0, d);
    } else {
        threadpool_dispatch(tp, lora_b_step_task, &args, d);
    }

    free(tmp);
}

/* lora_apply_rows(): the rows that share one adapter form a group, and each
 * group runs as one low-rank GEMM: tmp[j][r] = dot(A_r, x_j) for every row
 * j of the group, then out_j[i] += scale * dot(B_i, tmp[j]) with each B row
 * read once for all of the group's rows. Each row gets the same dot products
 * lora_apply() would give it alone, so a row's output does not depend on
 * which other adapters share the step. */

typedef struct {
    float       *out;
    const float *x;
    const float *tmp;
    const float *A, *B;
    const int   *rows;
    int          n_rows, rank, n, d;
    float        scale;
    float       *tmp_out;
} LoraRowsArgs;

/* A step: task index t is (row j = t / rank, rank r = t % rank). */
static void lora_rows_a_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    LoraRowsArgs *a = (LoraRowsArgs *)arg;
    for (int t = start; t < end; t++) {
        int j = t / a->rank, r = t % a->rank;
        a->tmp_out[t] = tn_vec_dot(a->A + (size_t)r * a->n, a->x + (size_t)a->rows[j] * a->n, a->n);
    }
}

/* B step: task index i is an output row, for every row of the group. */
static void lora_rows_b_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    LoraRowsArgs *a = (LoraRowsArgs *)arg;
    for (int i = start; i < end; i++) {
        const float *b_row = a->B + (size_t)i * a->rank;
        for (int j = 0; j < a->n_rows; j++)
            a->out[(size_t)a->rows[j] * a->d + i] +=
                a->scale * tn_vec_dot(b_row, a->tmp + (size_t)j * a->rank, a->rank);
    }
}

/* One group: rows[0..n_rows) all run module mod. */
static void lora_rows_group(float *out, const float *x, const LoRAModule *mod, const int *rows,
                            int n_rows, int n, int d, float *tmp, ThreadPool *tp) {
    LoraRowsArgs a = { .out = out, .x = x, .tmp = tmp, .A = mod->A, .B = mod->B, .rows = rows,
                       .n_rows = n_rows, .rank = mod->rank, .n = n, .d = d, .scale = mod->scale,
                       .tmp_out = tmp };
    int total_a = n_rows * mod->rank;
    /* One row's rank dot products are too few to be worth a dispatch
     * (lora_apply() runs them directly too). */
    if (!tp || n_rows == 1) lora_rows_a_task(&a, 0, 0, total_a);
    else threadpool_dispatch(tp, lora_rows_a_task, &a, total_a);
    if (!tp) lora_rows_b_task(&a, 0, 0, d);
    else threadpool_dispatch(tp, lora_rows_b_task, &a, d);
}

void lora_apply_rows(float *out, const float *x, const LoRAWeights *const *row_lora,
                     LoRaTargetBit target, int layer, int n, int d, int n_rows, ThreadPool *tp) {
    static TN_THREAD_LOCAL TnThreadBuf s_rows, s_seen, s_tmp;
    if (!row_lora || n_rows <= 0) return;
    int *rows = (int *)tn_thread_buf(&s_rows, (size_t)n_rows * sizeof(int));
    unsigned char *seen = (unsigned char *)tn_thread_buf(&s_seen, (size_t)n_rows);
    if (!rows || !seen) return; /* OOM: skip the correction rather than crash generation */
    memset(seen, 0, (size_t)n_rows);
    for (int k = 0; k < n_rows; k++) {
        if (seen[k] || !row_lora[k]) continue;
        const LoRAWeights *l = row_lora[k];
        int g = 0;
        for (int j = k; j < n_rows; j++)
            if (row_lora[j] == l) { rows[g++] = j; seen[j] = 1; }
        const LoRAModule *mod = lora_target(l, target, layer);
        if (!mod || mod->rank == 0) continue;
        float *tmp = (float *)tn_thread_buf(&s_tmp, (size_t)g * mod->rank * sizeof(float));
        if (!tmp) return;
        lora_rows_group(out, x, mod, rows, g, n, d, tmp, tp);
    }
}
