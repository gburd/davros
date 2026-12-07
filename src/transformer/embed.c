/*
 * embed.c — text embeddings from a loaded model (2026-11-20). See
 * include/transformer/embed.h.
 */
#include "transformer/embed.h"
#include "transformer/encoder.h"
#include "transformer/forward.h"
#include "kv_cache/sliding_window.h"
#include "math/simd_dispatch.h"
#include "speculative/spec_scratch.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

/* Rows per decoder forward pass over a text. */
#define EMBED_CHUNK 128

int embed_supported(const Config *cfg, const TransformerWeights *w) {
    if (!cfg || !w) return 0;
    if (cfg->is_encoder) return w->enc != NULL;
    return cfg->pooling >= ENC_POOL_MEAN && cfg->pooling <= ENC_POOL_LAST;
}

int embed_tokenize(const Config *cfg, Tokenizer *tok, const char *text, size_t len, int *ids, int cap) {
    if (!cfg || !tok || !text || !ids || cap < 3) return -1;
    int n = 0;
    /* llama.cpp tokenizes with add_special: BOS ([CLS]) where the vocab
     * adds one, then [SEP] for WordPiece or EOS where add_eos_token says
     * (EuroBERT: no separator, EOS <|end_of_text|> last). */
    const int bos = tok->add_bos_token ? (cfg->bos_token_id >= 0 ? cfg->bos_token_id : tok->bos_token_id) : -1;
    if (bos >= 0) ids[n++] = bos;
    int k = tokenizer_encode(tok, text, len, ids + n, cap - n - 1);
    if (k < 0) return -1;
    n += k;
    const int eos = cfg->add_eos_token ? cfg->eos_token_id : -1;
    const int tail = cfg->is_encoder && cfg->sep_token_id >= 0 ? cfg->sep_token_id : eos;
    if (tail >= 0) ids[n++] = tail;
    return n;
}

static void l2_normalize(float *v, int n) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)v[i] * v[i];
    const float inv = ss > 0.0 ? (float)(1.0 / sqrt(ss)) : 0.0f;
    for (int i = 0; i < n; i++) v[i] *= inv;
}

/* Decoder: the causal pass in chunks of rows, every row's final-norm
 * hidden state pooled (pooling: mean, first or last). */
static TernaryError embed_decoder(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                                  RunState *s, const int *ids, int n, int pooling, float *out,
                                  ThreadPool *tp, EmbedAbortFn aborted, void *abort_arg) {
    const int dim = cfg->dim;
    if (!s || n > s->max_seq_len || !transformer_forward_multi_supported(w, mc)) return TN_ERR_UNSUPPORTED;
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    const int chunk = n < EMBED_CHUNK ? n : EMBED_CHUNK;
    if (spec_batch_scratch_alloc(&sb, cfg, chunk) != TN_OK) return TN_ERR_OOM;
    int pos[EMBED_CHUNK];
    RunState *st[EMBED_CHUNK];
    for (int k = 0; k < chunk; k++) st[k] = s;
    sw_init(&s->sw, s->max_seq_len, 0);
    s->current_pos = 0;
    memset(out, 0, (size_t)dim * sizeof(float));
    TernaryError e = TN_OK;
    for (int p0 = 0; p0 < n && e == TN_OK; p0 += chunk) {
        if (aborted && aborted(abort_arg)) { e = TN_ERR_INVALID_ARGS; break; }
        const int m = n - p0 < chunk ? n - p0 : chunk;
        for (int k = 0; k < m; k++) pos[k] = p0 + k;
        e = transformer_forward_multi_rows(ids + p0, NULL, pos, st, m, 0, NULL, cfg, w, &sb, mc, tp, NULL);
        for (int k = 0; e == TN_OK && k < m; k++) {
            const int p = p0 + k;
            const int take = pooling == ENC_POOL_MEAN || (pooling == ENC_POOL_CLS && p == 0) ||
                             (pooling == ENC_POOL_LAST && p == n - 1);
            if (!take) continue;
            float *xk = sb.x + (size_t)k * dim;
            if (w->rms_final_weight) tn_rmsnorm(xk, xk, w->rms_final_weight, dim, cfg->rms_norm_eps);
            tn_vec_add(out, out, xk, dim);
        }
    }
    spec_batch_scratch_free(&sb);
    if (e == TN_OK && pooling == ENC_POOL_MEAN) tn_vec_scale(out, 1.0f / (float)n, dim);
    return e;
}

int embed_rank_decoder_supported(const Config *cfg, const TransformerWeights *w,
                                 const MoEConfig *mc) {
    return cfg && w && !cfg->is_encoder && w->rank && w->rank->cls_out.w &&
           transformer_forward_multi_supported(w, mc);
}

TernaryError embed_rank_decoder(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                                RunState *s, const int *ids, int n, float *out, ThreadPool *tp,
                                EmbedAbortFn aborted, void *abort_arg) {
    if (!embed_rank_decoder_supported(cfg, w, mc) || !ids || n <= 0 || !out)
        return TN_ERR_INVALID_ARGS;
    /* The last row's final-norm hidden state (llama.cpp reads a causal
     * reranker's last token), then the head. */
    float *x = (float *)malloc((size_t)cfg->dim * sizeof(float));
    if (!x) return TN_ERR_OOM;
    TernaryError e = embed_decoder(cfg, w, mc, s, ids, n, ENC_POOL_LAST, x, tp, aborted, abort_arg);
    if (e == TN_OK) embed_rank_finish(w, x, out, tp);
    free(x);
    return e;
}

void embed_rank_finish(const TransformerWeights *w, const float *x, float *out, ThreadPool *tp) {
    const EncRun run = { tp, NULL, NULL, NULL, NULL };
    rank_head_out(w->rank, x, 1, out, &run);
}

/* Rows and sequences of one encoder pass, at most (the rerank batch's).
 * The encoder scratch is grow-only and lives as long as the device
 * thread, so a full pass keeps it at 4096 rows: about 145 MB for
 * bge-small (dim 384, ff 1536), against about 18 MB for one 512-token
 * input. */
#define EMBED_BATCH_ROWS 4096
#define EMBED_BATCH_SEQS 64

TernaryError embed_ids_batch(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                             RunState *s, const int *const *ids, const int *lens, int n_in, float *out,
                             ThreadPool *tp, EmbedAbortFn aborted, void *abort_arg, const EncDevice *dev) {
    if (!embed_supported(cfg, w) || !ids || !lens || n_in <= 0 || !out) return TN_ERR_INVALID_ARGS;
    TernaryError e = TN_OK;
    if (!cfg->is_encoder) {
        for (int i = 0; i < n_in && e == TN_OK; i++)
            e = embed_ids(cfg, w, mc, s, ids[i], lens[i], out + (size_t)i * cfg->dim, tp, aborted, abort_arg);
        return e;
    }
    /* Encoders: the inputs from i whose rows fit one pass (always one)
     * share it, as /v1/rerank's pairs do. */
    const EncRun run = { tp, aborted, abort_arg, dev, NULL };
    EncSeq seqs[EMBED_BATCH_SEQS];
    for (int i = 0; i < n_in && e == TN_OK;) {
        if (aborted && aborted(abort_arg)) return TN_ERR_INVALID_ARGS;
        int k = 0, rows = 0;
        while (i + k < n_in && k < EMBED_BATCH_SEQS && (k == 0 || rows + lens[i + k] <= EMBED_BATCH_ROWS)) {
            if (!ids[i + k] || lens[i + k] <= 0) return TN_ERR_INVALID_ARGS;
            seqs[k] = (EncSeq){ ids[i + k], lens[i + k] };
            rows += lens[i + k];
            k++;
        }
        float *o = out + (size_t)i * cfg->dim;
        e = encoder_embed_seqs(w->enc, seqs, k, cfg->pooling, o, &run);
        for (int j = 0; e == TN_OK && j < k; j++) l2_normalize(o + (size_t)j * cfg->dim, cfg->dim);
        i += k;
    }
    return e;
}

void embed_pool_finish(const Config *cfg, float *v, int n) {
    if (cfg->pooling == ENC_POOL_MEAN) tn_vec_scale(v, 1.0f / (float)n, cfg->dim);
    l2_normalize(v, cfg->dim);
}

TernaryError embed_ids(const Config *cfg, const TransformerWeights *w, const MoEConfig *mc,
                       RunState *s, const int *ids, int n, float *out, ThreadPool *tp,
                       EmbedAbortFn aborted, void *abort_arg) {
    if (!embed_supported(cfg, w) || !ids || n <= 0 || !out) return TN_ERR_INVALID_ARGS;
    const EncRun run = { tp, aborted, abort_arg, NULL, NULL };
    TernaryError e = cfg->is_encoder ? encoder_embed(w->enc, ids, n, cfg->pooling, out, &run)
                                     : embed_decoder(cfg, w, mc, s, ids, n, cfg->pooling, out, tp,
                                                     aborted, abort_arg);
    if (e == TN_OK) l2_normalize(out, cfg->dim);
    return e;
}
