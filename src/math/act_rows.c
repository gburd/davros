/*
 * act_rows.c: see include/math/act_rows.h.
 */
#include "math/act_rows.h"

/* Rows times width, in floats, from which a quantize goes over the pool. A
 * 2048-float row takes about 1.3 us on one Xeon 8488C core; a dispatch's
 * wake and join cost about 10-20 us, so below 32k floats (16 such rows) the
 * caller's thread alone is as fast, and a decode step's rows stay there. */
#define ACT_ROWS_POOL_FLOATS 32768

int tn_act_rows_pooled(const ThreadPool *tp, int n, int n_tokens) {
    return tp && tp->num_threads > 1 && n_tokens > 1 &&
           (long long)n * n_tokens >= ACT_ROWS_POOL_FLOATS;
}

typedef struct {
    void *out;          /* TnQ8KActBlock or TnQ8_0ActBlock rows */
    const float *x;
    int n;              /* floats a row */
} ActRowsArgs;

/* Rows [start, end) one at a time with the one-row quantizer, so a row's
 * blocks are those of a lone call on that row. */
static void q8k_rows_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const ActRowsArgs *a = (const ActRowsArgs *)arg;
    const int nb = a->n / 256;
    for (int k = start; k < end; k++)
        tn_quantize_q8k((TnQ8KActBlock *)a->out + (size_t)k * nb, a->x + (size_t)k * a->n, nb);
}

static void q8_0_rows_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const ActRowsArgs *a = (const ActRowsArgs *)arg;
    const int nb = a->n / TN_Q8_0_BLOCK;
    for (int k = start; k < end; k++)
        tn_quantize_q8_0_act((TnQ8_0ActBlock *)a->out + (size_t)k * nb,
                             a->x + (size_t)k * a->n, nb);
}

void tn_quantize_q8k_rows(TnQ8KActBlock *out, const float *x, int n, int n_tokens,
                          ThreadPool *tp) {
    ActRowsArgs a = { out, x, n };
    if (tn_act_rows_pooled(tp, n, n_tokens))
        threadpool_dispatch_chunked(tp, q8k_rows_task, &a, n_tokens, 0);
    else
        q8k_rows_task(&a, 0, 0, n_tokens);
}

void tn_quantize_q8_0_act_rows(TnQ8_0ActBlock *out, const float *x, int n, int n_tokens,
                               ThreadPool *tp) {
    ActRowsArgs a = { out, x, n };
    if (tn_act_rows_pooled(tp, n, n_tokens))
        threadpool_dispatch_chunked(tp, q8_0_rows_task, &a, n_tokens, 0);
    else
        q8_0_rows_task(&a, 0, 0, n_tokens);
}
