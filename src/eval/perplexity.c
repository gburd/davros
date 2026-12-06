#include "eval/perplexity.h"
#include "sampling/logprob.h"
#include "transformer/forward.h"
#include "transformer/nemotron_h.h"
#include "speculative/spec_scratch.h"
#include "core/run_state.h"
#include <stdlib.h>
#include "kv_cache/sliding_window.h"
#include "distributed/dist_plan.h"
#include <math.h>
#include <string.h>
#include <xtc.h>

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

/* 1 once the caller asked the run to stop (PplOptions.abort). */
static int ppl_aborted(const atomic_int *abort) {
    return abort && atomic_load(abort) != 0;
}

/* One chunk through the Nemotron-H stack, max_rows rows per forward. Row
 * j predicts chunk[j + 1]; rows j >= first are scored, as in the loop of
 * perplexity_eval. */
static TernaryError ppl_chunk_rows(const int *chunk, int n_ctx, int first, const PplOptions *opt,
                                   const Config *cfg, const TransformerWeights *w, RunState *s,
                                   ThreadPool *tp, float *rows, double *sum, double *sum2, int *n) {
    const int bos = opt->bos_token;
    const int R = s->nemo->max_rows;
    int tok[256];
    if (R > 256) return TN_ERR_INVALID_ARGS;
    for (int j0 = 0; j0 < n_ctx - 1; j0 += R) {
        if (ppl_aborted(opt->abort)) return TN_OK;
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

/* Rows per batched pass: as generate_ex's chunked prefill. */
#define PPL_BATCH_ROWS 64

/* Scratch for ppl_chunk_batched: rows' tokens, positions and states, which
 * rows want logits, their logits, and the forward's own buffers. */
typedef struct {
    int            tok[PPL_BATCH_ROWS], pos[PPL_BATCH_ROWS];
    RunState      *st[PPL_BATCH_ROWS];
    unsigned char  want[PPL_BATCH_ROWS];
    float         *logits;   /* [PPL_BATCH_ROWS][vocab] */
    SpecBatchScratch sb;
} PplBatch;

/* One chunk through the batched forward (transformer_forward_multi_ex),
 * PPL_BATCH_ROWS rows a pass; only the scored rows (j >= first) get logits.
 * Row j predicts chunk[j + 1], as in the loop of perplexity_eval. */
static TernaryError ppl_chunk_batched(const int *chunk, int n_ctx, int first, const PplOptions *opt,
                                      const Config *cfg, const TransformerWeights *w, RunState *s,
                                      const MoEConfig *mc, ThreadPool *tp, PplBatch *b,
                                      double *sum, double *sum2, int *n) {
    const int bos = opt->bos_token;
    for (int j0 = 0; j0 < n_ctx - 1; j0 += PPL_BATCH_ROWS) {
        if (ppl_aborted(opt->abort)) return TN_OK;
        const int m = n_ctx - 1 - j0 < PPL_BATCH_ROWS ? n_ctx - 1 - j0 : PPL_BATCH_ROWS;
        for (int k = 0; k < m; k++) {
            b->tok[k] = (j0 + k == 0 && bos >= 0) ? bos : chunk[j0 + k];
            b->pos[k] = j0 + k;
            b->st[k] = s;
            b->want[k] = j0 + k >= first;
        }
        TernaryError e = transformer_forward_multi_ex(b->tok, b->pos, b->st, m, b->want, cfg, w,
                                                      &b->sb, mc, tp, b->logits);
        if (ppl_aborted(opt->abort)) return TN_OK;   /* stopped inside the pass */
        if (e != TN_OK) return e;
        const float *row = b->logits;
        for (int k = 0; k < m; k++) {
            if (!b->want[k]) continue;
            double nll = ppl_token_nll(row, cfg->vocab_size, chunk[j0 + k + 1]);
            if (!isfinite(nll)) return TN_ERR_INVALID_ARGS;
            *sum += nll;
            *sum2 += nll * nll;
            (*n)++;
            row += cfg->vocab_size;
        }
    }
    return TN_OK;
}

static double now_s(void) {
    return (double)xtc_clock_mono() * 1e-9;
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
    /* Models the batched forward runs (it is local-only: --remote-layers
     * goes token by token): the chunk's rows in passes, as a prompt's
     * prefill. Falls back to one row at a time when the scratch does not fit. */
    PplBatch *batch = NULL;
    if (!rows && transformer_forward_multi_supported(w, mc)) {
        run_state_kv_reserve(s, cfg, n_ctx);
        batch = (PplBatch *)calloc(1, sizeof(*batch));
        if (batch) batch->logits = (float *)malloc((size_t)PPL_BATCH_ROWS * (size_t)cfg->vocab_size * sizeof(float));
        if (batch && (!batch->logits || spec_batch_scratch_alloc(&batch->sb, cfg, PPL_BATCH_ROWS) != TN_OK)) {
            spec_batch_scratch_free(&batch->sb);
            free(batch->logits);
            free(batch);
            batch = NULL;
        }
        if (batch) batch->sb.abort = opt->abort;   /* a Ctrl-C stops a pass at its next layer */
    }
    for (int c = 0; c < n_chunks; c++) {
        const int *chunk = tokens + (size_t)c * (size_t)n_ctx;
        sw_init(&s->sw, s->max_seq_len, 0);   /* fresh window per chunk, from position 0 */
        if (rows) {
            TernaryError e = ppl_chunk_rows(chunk, n_ctx, first, opt, cfg, w, s, tp, rows,
                                            &sum, &sum2, &n);
            if (e != TN_OK) { free(rows); return e; }
            if (ppl_aborted(opt->abort)) break;
            out->n_chunks = c + 1;
            out->seconds = now_s() - t0;
            ppl_finish(out, sum, sum2, n);
            if (progress) progress(c, out, user);
            continue;
        }
        if (batch) {
            TernaryError e = ppl_chunk_batched(chunk, n_ctx, first, opt, cfg, w, s, mc, tp,
                                               batch, &sum, &sum2, &n);
            if (e != TN_OK || ppl_aborted(opt->abort)) break;
            out->n_chunks = c + 1;
            out->seconds = now_s() - t0;
            ppl_finish(out, sum, sum2, n);
            if (progress) progress(c, out, user);
            continue;
        }
        for (int j = 0; j < n_ctx - 1 && !ppl_aborted(opt->abort); j++) {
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
        if (ppl_aborted(opt->abort)) break;
        out->n_chunks = c + 1;
        out->seconds = now_s() - t0;
        ppl_finish(out, sum, sum2, n);
        if (progress) progress(c, out, user);
    }
    free(rows);
    out->cancelled = ppl_aborted(opt->abort);
    if (batch) {
        TernaryError e = out->n_chunks == n_chunks || out->cancelled ? TN_OK : TN_ERR_INVALID_ARGS;
        spec_batch_scratch_free(&batch->sb);
        free(batch->logits);
        free(batch);
        return e;
    }
    return TN_OK;
}
