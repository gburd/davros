#include "eval/perplexity.h"
#include "sampling/logprob.h"
#include "transformer/forward.h"
#include "transformer/nemotron_h.h"
#include "core/run_state.h"
#include <stdlib.h>
#include "kv_cache/sliding_window.h"
#include "distributed/dist_plan.h"
#include <math.h>
#include <string.h>
#include <time.h>

double ppl_token_nll(const float *logits, int vocab, int target) {
    if (!logits || target < 0 || target >= vocab) return NAN;
    return logprob_logsumexp(logits, vocab) - (double)logits[target];
}

void ppl_finish(PplResult *r, double sum_nll, double sum_nll2, int n) {
    r->n_scored = n;
    if (n <= 0) { r->mean_nll = r->ppl = r->ppl_err = NAN; return; }
    double mean = sum_nll / n;
    double var = sum_nll2 / n - mean * mean;
    if (var < 0.0) var = 0.0;
    r->mean_nll = mean;
    r->ppl = exp(mean);
    r->ppl_err = n > 1 ? r->ppl * sqrt(var / (n - 1)) : 0.0;
}

/* One chunk through the Nemotron-H stack, max_rows rows per forward. Row
 * j predicts chunk[j + 1]; rows j >= first are scored, as in the loop of
 * perplexity_eval. */
static TernaryError ppl_chunk_rows(const int *chunk, int n_ctx, int first, int bos, const Config *cfg,
                                   const TransformerWeights *w, RunState *s, ThreadPool *tp,
                                   float *rows, double *sum, double *sum2, int *n) {
    const int R = s->nemo->max_rows;
    int tok[256];
    if (R > 256) return TN_ERR_INVALID_ARGS;
    for (int j0 = 0; j0 < n_ctx - 1; j0 += R) {
        const int m = n_ctx - 1 - j0 < R ? n_ctx - 1 - j0 : R;
        for (int k = 0; k < m; k++) tok[k] = (j0 + k == 0 && bos >= 0) ? bos : chunk[j0 + k];
        TernaryError e = transformer_forward_nemotron_rows_ex(tok, j0, m, 1, cfg, w, s, tp, rows);
        if (e != TN_OK) return e;
        for (int k = 0; k < m; k++) {
            if (j0 + k < first) continue;
            double nll = ppl_token_nll(rows + (size_t)k * cfg->vocab_size, cfg->vocab_size, chunk[j0 + k + 1]);
            if (!isfinite(nll)) return TN_ERR_INVALID_ARGS;
            *sum += nll;
            *sum2 += nll * nll;
            (*n)++;
        }
    }
    return TN_OK;
}

static double now_s(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec + (double)ts.tv_nsec * 1e-9;
}

TernaryError perplexity_eval(const int *tokens, int n_tokens, const PplOptions *opt,
                             const Config *cfg, const TransformerWeights *w, RunState *s,
                             const MoEConfig *mc, ThreadPool *tp,
                             PplProgressFn progress, void *user, PplResult *out) {
    if (!tokens || !opt || !cfg || !w || !s || !out) return TN_ERR_INVALID_ARGS;
    memset(out, 0, sizeof(*out));
    int n_ctx = opt->n_ctx > 0 ? opt->n_ctx : 512;
    if (n_ctx > s->max_seq_len) n_ctx = s->max_seq_len;
    if (n_ctx < 4) return TN_ERR_INVALID_ARGS;
    int n_chunks = n_tokens / n_ctx;
    if (opt->max_chunks > 0 && n_chunks > opt->max_chunks) n_chunks = opt->max_chunks;
    if (n_chunks <= 0) return TN_ERR_INVALID_ARGS;   /* fewer tokens than one chunk */

    double t0 = now_s(), sum = 0.0, sum2 = 0.0;
    int n = 0;
    int first = n_ctx / 2;
    /* Nemotron-H: prompt rows in chunks through the hybrid stack, every
     * row's logits kept (the same values as one row at a time). */
    float *rows = NULL;
    if (w->nemo && s->nemo) {
        rows = (float *)malloc((size_t)s->nemo->max_rows * (size_t)cfg->vocab_size * sizeof(float));
        if (!rows) return TN_ERR_OOM;
    }
    for (int c = 0; c < n_chunks; c++) {
        const int *chunk = tokens + (size_t)c * (size_t)n_ctx;
        sw_init(&s->sw, s->max_seq_len, 0);   /* fresh window per chunk, from position 0 */
        if (rows) {
            TernaryError e = ppl_chunk_rows(chunk, n_ctx, first, opt->bos_token, cfg, w, s, tp, rows,
                                            &sum, &sum2, &n);
            if (e != TN_OK) { free(rows); return e; }
            out->n_chunks = c + 1;
            out->seconds = now_s() - t0;
            ppl_finish(out, sum, sum2, n);
            if (progress) progress(c, out, user);
            continue;
        }
        for (int j = 0; j < n_ctx - 1; j++) {
            int tok = (j == 0 && opt->bos_token >= 0) ? opt->bos_token : chunk[j];
            const float *logits = transformer_forward(tok, j, cfg, w, s, mc, tp);
            if (!logits) return TN_ERR_INVALID_ARGS;
            /* A failed remote layer range leaves the previous logits. */
            if (dist_plan_failed()) return TN_ERR_SOCKET_CREATE;
            if (j >= first) {
                double nll = ppl_token_nll(logits, cfg->vocab_size, chunk[j + 1]);
                if (!isfinite(nll)) return TN_ERR_INVALID_ARGS;
                sum += nll;
                sum2 += nll * nll;
                n++;
            }
        }
        out->n_chunks = c + 1;
        out->seconds = now_s() - t0;
        ppl_finish(out, sum, sum2, n);
        if (progress) progress(c, out, user);
    }
    free(rows);
    return TN_OK;
}
