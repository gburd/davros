/*
 * qwen4.c: Qwen4's hyper-connections and n-gram embedding around the
 * Qwen3.5-MoE blocks (see include/transformer/qwen4.h), as llama.cpp's
 * qwen4exp.cpp (279ba5e94) build_hc_mix, build_hc_combine, build_ple and
 * llm_graph_input_qwen4exp_ple::set_input compute them.
 */
#include "transformer/qwen4.h"

#include "core/gguf_quant.h"
#include "math/simd_dispatch.h"
#include "memory/aligned_alloc.h"
#include "memory/thread_buf.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/forward.h"
#include "transformer/moe_ffn.h"
#include "transformer/qwen35_attention.h"

#include <math.h>
#include <stdlib.h>
#include <string.h>

void qwen4_weights_free(Qwen4Weights *q) {
    if (!q) return;
    free(q->attn);
    free(q->ffn);
    free(q->qsa);
    free(q);
}

/* State s's conv history of the n-gram embedding, made (and cleared, with
 * no predecessors) on first use, or cleared when pos is 0 (a new sequence).
 * NULL when out of memory. */
static float *ple_state(RunState *s, int pos, size_t hist_floats) {
    const size_t bytes = hist_floats * sizeof(float);
    const int fresh = s->q4_hist.cap < bytes;
    float *hist = (float *)run_state_scratch(&s->q4_hist, bytes);
    if (hist && (fresh || pos == 0)) {
        memset(hist, 0, bytes);
        for (int j = 0; j < Q4_MAX_NGRAM; j++) s->q4_prev[j] = -1;
    }
    return hist;
}

static float sigmoidf(float v) { return 1.0f / (1.0f + expf(-v)); }

/* The armed row index of s's row at pos in its rollback record (Q35Rollback,
 * run_state.h), or -1. */
static int rb_row(const RunState *s, int pos) {
    const Q35Rollback *rb = s->q35_rb;
    if (!rb || rb->n <= 0 || !rb->q4_tok) return -1;
    const int j = pos - rb->p0;
    return j >= 0 && j < rb->n ? j : -1;
}

TernaryError qwen4_rollback_reserve(RunState *s, const Qwen4Weights *q, const Config *cfg) {
    Q35Rollback *rb = s ? s->q35_rb : NULL;
    if (!rb || !q || !cfg) return TN_ERR_INVALID_ARGS;
    if (rb->q4_tok || q->ple_layer < 0) return TN_OK;
    const size_t wide = (size_t)q->hc * (size_t)cfg->dim;
    const size_t hist = (size_t)(q->conv_k - 1) * (size_t)q->ngram * wide;
    rb->q4_hist0 = (float *)tn_aligned_alloc(hist * sizeof(float), 64);
    rb->q4_x = (float *)tn_aligned_alloc((size_t)rb->cap * wide * sizeof(float), 64);
    rb->q4_tok = (int *)malloc((size_t)rb->cap * sizeof(int));
    if (!rb->q4_hist0 || !rb->q4_x || !rb->q4_tok) {
        tn_aligned_free(rb->q4_hist0);
        tn_aligned_free(rb->q4_x);
        free(rb->q4_tok);
        rb->q4_hist0 = rb->q4_x = NULL;
        rb->q4_tok = NULL;
        return TN_ERR_OOM;
    }
    rb->q4_hist_floats = hist;
    rb->q4_wide = wide;
    return TN_OK;
}

void qwen4_rollback_settle(RunState *s, int keep) {
    const Q35Rollback *rb = s ? s->q35_rb : NULL;
    if (!rb || rb->n <= 0 || !rb->q4_tok || keep >= rb->n) return;
    if (keep < 0) keep = 0;
    /* The predecessors: those before p0 shifted by the kept rows' tokens. */
    for (int j = Q4_MAX_NGRAM - 1; j >= 0; j--)
        s->q4_prev[j] = j < keep ? rb->q4_tok[keep - 1 - j] : rb->q4_prev0[j - keep];
    /* The history: its newest rows of [the history before p0, the kept
     * rows' samples], as keep slides would leave it. */
    const size_t wide = rb->q4_wide, rows = rb->q4_hist_floats / wide;
    float *hist = (float *)s->q4_hist.p;
    for (size_t i = 0; i < rows; i++) {
        const size_t at = i + (size_t)keep;
        const float *src = at < rows ? rb->q4_hist0 + at * wide : rb->q4_x + (at - rows) * wide;
        memcpy(hist + i * wide, src, wide * sizeof(float));
    }
}

/* Each of the hc streams of row x [hc * dim] RMS-normed, times its gamma
 * (llama.cpp's grouped ggml_rms_norm then the [n_embd, hc] multiply). */
static void hc_norm(float *out, const float *x, const float *gamma, int hc, int dim, float eps) {
    for (int s = 0; s < hc; s++)
        tn_rmsnorm(out + (size_t)s * dim, x + (size_t)s * dim, gamma + (size_t)s * dim, dim, eps);
}

/* The scratch of one rows call: xn [n][hc * dim], lo [n][low_rank + hc],
 * gate [n][hc * dim], and the n-gram embedding's rows. */
static TN_THREAD_LOCAL TnThreadBuf s_q4_buf;

typedef struct {
    float *xn, *lo, *gate;
} MixBufs;

/* fn over rows [0, n) on the pool, or inline for one row, so a decode
 * step pays no dispatch. Each row's arithmetic is the same either way. */
static void q4_rows(ThreadPool *tp, tn_task_fn fn, void *arg, int n) {
    if (n > 1) threadpool_dispatch_chunked(tp, fn, arg, n, 0);
    else fn(arg, 0, 0, n);
}

/* One mixer's per-row steps (hc_mix), handed to the pool by rows. */
typedef struct {
    float *out, *inject;
    const float *res;
    const Qwen4Mixer *m;
    const MixBufs *b;
    float eps;
    int hc, dim, lr, n_down, has_inject;
} MixArgs;

/* Rows [start, end): each stream RMS-normed into xn. */
static void mix_norm_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MixArgs *a = (const MixArgs *)arg;
    const size_t wide = (size_t)a->hc * (size_t)a->dim;
    for (int k = start; k < end; k++)
        hc_norm(a->b->xn + (size_t)k * wide, a->res + (size_t)k * wide, a->m->norm, a->hc,
                a->dim, a->eps);
}

/* Rows [start, end) of lo: divided by hc, the injection logits copied out,
 * SiLU on the low-rank part in place (hc_mix packs the rows after). */
static void mix_act_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MixArgs *a = (const MixArgs *)arg;
    for (int k = start; k < end; k++) {
        float *lo = a->b->lo + (size_t)k * a->n_down;
        for (int i = 0; i < a->n_down; i++) lo[i] *= 1.0f / (float)a->hc;
        if (a->has_inject)
            memcpy(a->inject + (size_t)k * a->hc, lo + a->lr, (size_t)a->hc * sizeof(float));
        for (int i = 0; i < a->lr; i++) lo[i] = lo[i] * sigmoidf(lo[i]);
    }
}

/* Rows [start, end): out = the mean over streams of xn_s * sigmoid(gate_s). */
static void mix_gate_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const MixArgs *a = (const MixArgs *)arg;
    const size_t wide = (size_t)a->hc * (size_t)a->dim;
    for (int k = start; k < end; k++) {
        const float *xn = a->b->xn + (size_t)k * wide, *g = a->b->gate + (size_t)k * wide;
        float *o = a->out + (size_t)k * a->dim;
        for (int d = 0; d < a->dim; d++) {
            float acc = 0.0f;
            for (int s = 0; s < a->hc; s++) {
                const size_t i = (size_t)s * a->dim + (size_t)d;
                acc += xn[i] * sigmoidf(g[i]);
            }
            o[d] = acc * (1.0f / (float)a->hc);
        }
    }
}

/* One mixer over n rows of res [n][hc * dim]: out [n][dim] the block's
 * input, inject [n][hc] (when the mixer has injection rows) the scatter
 * logits. llama.cpp build_hc_mix: [lo | inject] = down(xn) / hc,
 * gate = up(silu(lo)), out = mean_s(xn_s * sigmoid(gate_s)). */
static void hc_mix(float *out, float *inject, const float *res, int n, const Qwen4Mixer *m,
                   int has_inject, const Qwen4Weights *q, const Config *cfg, MixBufs *b,
                   ThreadPool *tp) {
    const int dim = cfg->dim, hc = q->hc, wide = hc * dim, lr = q->low_rank;
    const int n_down = lr + (has_inject ? hc : 0);
    MixArgs a = { out, inject, res, m, b, cfg->rms_norm_eps, hc, dim, lr, n_down, has_inject };
    q4_rows(tp, mix_norm_task, &a, n);
    tn_dense_matmul_dispatch_batch(b->lo, b->xn, m->down, m->down_type, wide, n_down, n, tp);
    q4_rows(tp, mix_act_task, &a, n);
    /* The up projection reads lr of every n_down values: pack the rows, in
     * row order (a row's packed place can overlap an earlier row's values). */
    for (int k = 1; has_inject && k < n; k++)
        memmove(b->lo + (size_t)k * lr, b->lo + (size_t)k * n_down, (size_t)lr * sizeof(float));
    tn_dense_matmul_dispatch_batch(b->gate, b->lo, m->up, m->up_type, lr, wide, n, tp);
    q4_rows(tp, mix_gate_task, &a, n);
}

/* res_s += 2 sigmoid(inject_s) * block_out for every stream (llama.cpp
 * build_hc_combine with the identity comb). */
typedef struct {
    float *res;
    const float *block_out, *inject;
    int hc, dim;
} CombineArgs;

static void combine_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const CombineArgs *a = (const CombineArgs *)arg;
    const int hc = a->hc, dim = a->dim;
    for (int k = start; k < end; k++) {
        const float *b = a->block_out + (size_t)k * dim;
        for (int s = 0; s < hc; s++) {
            const float wgt = 2.0f * sigmoidf(a->inject[(size_t)k * hc + s]);
            float *r = a->res + ((size_t)k * hc + s) * dim;
            for (int d = 0; d < dim; d++) r[d] += wgt * b[d];
        }
    }
}

static void hc_combine(float *res, const float *block_out, const float *inject, int n, int hc,
                       int dim, ThreadPool *tp) {
    CombineArgs a = { res, block_out, inject, hc, dim };
    q4_rows(tp, combine_task, &a, n);
}

/* The n-gram embedding at its layer, on n rows of res. The rows of one
 * state come in position order, so each reads its predecessors and conv
 * history from that state and leaves them for the next. */
static TernaryError ple_apply(float *res, const int *tokens, RunState *const *states,
                              const int *pos_arr, int n, const Qwen4Weights *q,
                              const Config *cfg, float *buf, ThreadPool *tp) {
    const int dim = cfg->dim, hc = q->hc, wide = hc * dim, nh = q->n_heads;
    const int emb_w = nh * q->row_dim;
    const float eps = cfg->rms_norm_eps;
    float *emb = buf, *key = emb + (size_t)n * emb_w, *val = key + (size_t)n * wide;
    float *qn = val + (size_t)n * dim, *gv = qn + (size_t)wide, *cn = gv + (size_t)wide;

    const int hist_rows = (q->conv_k - 1) * q->ngram;

    /* Step 1: the table rows of every row's n-gram hash, decoded. */
    for (int k = 0; k < n; k++) {
        RunState *st = states[k];
        if (!ple_state(st, pos_arr[k], (size_t)hist_rows * (size_t)wide)) return TN_ERR_OOM;
        uint64_t rows[Q4_MAX_PLE_HEADS];
        const int j = rb_row(st, pos_arr[k]);
        if (j == 0) memcpy(st->q35_rb->q4_prev0, st->q4_prev, sizeof(st->q4_prev));
        if (j >= 0) st->q35_rb->q4_tok[j] = tokens[k];
        qwen4_ngram_rows(rows, tokens[k], st->q4_prev, q);
        for (int h = 0; h < nh; h++) {
            if (rows[h] >= q->table_rows) return TN_ERR_INVALID_WEIGHTS;
            const uint8_t *src = q->table + rows[h] * q->table_row_bytes;
            if (gguf_dequant(emb + (size_t)k * emb_w + (size_t)h * q->row_dim, src, q->table_type,
                             (size_t)q->row_dim) != 0)
                return TN_ERR_UNSUPPORTED;
        }
        for (int j = Q4_MAX_NGRAM - 1; j > 0; j--) st->q4_prev[j] = st->q4_prev[j - 1];
        st->q4_prev[0] = tokens[k];
    }

    /* Step 2: key and value over all rows. */
    tn_dense_matmul_dispatch_batch(key, emb, q->key, q->key_type, emb_w, wide, n, tp);
    tn_dense_matmul_dispatch_batch(val, emb, q->value, q->value_type, emb_w, dim, n, tp);

    /* Step 3, per row: the gate of each stream from the normed key and
     * streams, the gated value, then the dilated conv over the normed gated
     * value with this state's history, SiLU; the streams gain both. */
    const float inv_sqrt = 1.0f / sqrtf((float)dim);
    const int dil = q->ngram, kern = q->conv_k;
    for (int k = 0; k < n; k++) {
        float *hist = (float *)states[k]->q4_hist.p;
        float *r = res + (size_t)k * wide, *kk = key + (size_t)k * wide;
        const float *v = val + (size_t)k * dim;
        hc_norm(kk, kk, q->norm_key, hc, dim, eps);
        hc_norm(qn, r, q->norm_query, hc, dim, eps);
        for (int s = 0; s < hc; s++) {
            float dot = 0.0f;
            for (int d = 0; d < dim; d++) dot += kk[(size_t)s * dim + d] * qn[(size_t)s * dim + d];
            dot *= inv_sqrt;
            const float mag = sqrtf(fmaxf(fabsf(dot), 1e-6f));
            const float g = sigmoidf(dot > 0.0f ? mag : (dot < 0.0f ? -mag : 0.0f));
            for (int d = 0; d < dim; d++) gv[(size_t)s * dim + d] = v[d] * g;
        }
        hc_norm(cn, gv, q->norm_conv, hc, dim, eps);
        /* out[c] = sum_j w[c][j] * x[c][t - (kern - 1 - j) * dil]; history
         * row hist_rows - m is m positions back. */
        for (int c = 0; c < wide; c++) {
            const float *wc = q->conv + (size_t)c * kern;
            float acc = wc[kern - 1] * cn[c];
            for (int j = 0; j < kern - 1; j++) {
                const int back = (kern - 1 - j) * dil;
                acc += wc[j] * hist[(size_t)(hist_rows - back) * wide + c];
            }
            r[c] += gv[c] + acc * sigmoidf(acc);
        }
        const int j = rb_row(states[k], pos_arr[k]);
        if (j == 0)
            memcpy(states[k]->q35_rb->q4_hist0, hist, (size_t)hist_rows * wide * sizeof(float));
        if (j >= 0)
            memcpy(states[k]->q35_rb->q4_x + (size_t)j * wide, cn, (size_t)wide * sizeof(float));
        memmove(hist, hist + wide, (size_t)(hist_rows - 1) * wide * sizeof(float));
        memcpy(hist + (size_t)(hist_rows - 1) * wide, cn, (size_t)wide * sizeof(float));
    }
    return TN_OK;
}

/* A DFlash draft's taps of layer l (forward_taps): each row's hc streams
 * res [n][hc * dim] at the layer's input, averaged, as llama.cpp's
 * qwen4exp.cpp hc_stream_mean (the incoai drafts' hc_mixed feature). sb->x
 * holds them meanwhile: the layer's mixer writes it next. */
static void taps_hc_mean(SpecBatchScratch *sb, const float *res, int l, int n, int hc, int dim) {
    int tapped = 0;
    for (int j = 0; j < sb->n_taps; j++) tapped |= sb->tap_layer[j] == l;
    if (!tapped) return;
    const float inv = 1.0f / (float)hc;
    for (int k = 0; k < n; k++) {
        float *x = sb->x + (size_t)k * dim;
        const float *r = res + (size_t)k * hc * dim;
        memcpy(x, r, (size_t)dim * sizeof(float));
        for (int s = 1; s < hc; s++) tn_vec_add(x, x, r + (size_t)s * dim, dim);
        tn_vec_scale(x, inv, dim);
    }
    forward_taps(sb, l, n, dim);
}

TernaryError qwen4_forward_rows(const int *tokens, RunState *const *states, const int *pos_arr,
                                int n, SpecBatchScratch *sb, const Config *cfg,
                                const TransformerWeights *w, const MoEConfig *mc,
                                ThreadPool *tp) {
    const Qwen4Weights *q = w ? w->q4 : NULL;
    if (!q || !tokens || !states || !pos_arr || n <= 0 || !sb || n > sb->n_tokens)
        return TN_ERR_INVALID_ARGS;
    for (int k = 0; k < n; k++)
        if (tokens[k] < 0 || tokens[k] >= cfg->vocab_size) return TN_ERR_INVALID_ARGS;
    const int dim = cfg->dim, hc = q->hc, wide = hc * dim, lr = q->low_rank;
    const int emb_w = q->n_heads * q->row_dim;

    /* Step 1: scratch: the streams [n][hc * dim], the mixers' buffers and
     * the n-gram embedding's. */
    const size_t nr = (size_t)n;
    size_t f_res = nr * wide, f_xn = nr * wide, f_lo = nr * (size_t)(lr + hc), f_gate = nr * wide;
    size_t f_inj = nr * (size_t)hc;
    size_t f_ple = q->ple_layer >= 0 ? nr * ((size_t)emb_w + wide + dim) + 3 * (size_t)wide : 0;
    float *buf = (float *)tn_thread_buf(&s_q4_buf, (f_res + f_xn + f_lo + f_gate + f_inj + f_ple) *
                                                       sizeof(float));
    if (!buf) return TN_ERR_OOM;
    float *res = buf, *inject = res + f_res;
    MixBufs mb = { inject + f_inj, inject + f_inj + f_xn, inject + f_inj + f_xn + f_lo };
    float *ple_buf = mb.gate + f_gate;

    /* Step 2: hc copies of each row's embedding. */
    for (int k = 0; k < n; k++)
        for (int s = 0; s < hc; s++)
            memcpy(res + (size_t)k * wide + (size_t)s * dim, sb->x + (size_t)k * dim,
                   (size_t)dim * sizeof(float));

    /* Step 3: the layers. The attention and MoE blocks read their input
     * in sb->x and, under w->q4, leave their output there without a norm
     * or a residual. */
    for (int l = 0; l < cfg->n_layers; l++) {
        if (sb->abort && atomic_load(sb->abort)) return TN_ERR_INVALID_ARGS;
        if (sb->tap_out) taps_hc_mean(sb, res, l, n, hc, dim);
        if (l == q->ple_layer) {
            TernaryError e = ple_apply(res, tokens, states, pos_arr, n, q, cfg, ple_buf, tp);
            if (e != TN_OK) return e;
        }
        hc_mix(sb->x, inject, res, n, &q->attn[l], 1, q, cfg, &mb, tp);
        TernaryError e = qwen35_attention_forward_rows(states, pos_arr, sb, w, cfg, mc, l, n, tp);
        if (e != TN_OK) return e;
        hc_combine(res, sb->x, inject, n, hc, dim, tp);
        hc_mix(sb->x, inject, res, n, &q->ffn[l], 1, q, cfg, &mb, tp);
        if (moe_ffn_forward_rows(sb, n, w, cfg, mc, l, tp) != 0) return TN_ERR_UNSUPPORTED;
        hc_combine(res, sb->x, inject, n, hc, dim, tp);
    }

    /* Step 4: the head's mixer is the output norm. */
    if (sb->hc_res_out) memcpy(sb->hc_res_out, res, nr * (size_t)wide * sizeof(float));
    hc_mix(sb->x, NULL, res, n, &q->head, 0, q, cfg, &mb, tp);
    return TN_OK;
}

TernaryError qwen4_mtp_rows(const int *tokens, const float *h_in, float *h_out,
                            RunState *const *states, const int *pos_arr, int n,
                            SpecBatchScratch *sb, const Config *cfg, const TransformerWeights *w,
                            const MoEConfig *mc, ThreadPool *tp) {
    const Qwen4Weights *q = w ? w->q4 : NULL;
    if (!q || !q->mtp_eh || !tokens || !h_in || !h_out || !states || !pos_arr || n <= 0 || !sb ||
        n > sb->n_tokens || cfg->n_layers != 1)
        return TN_ERR_INVALID_ARGS;
    const int dim = cfg->dim, hc = q->hc, wide = hc * dim, lr = q->low_rank;
    const float eps = cfg->rms_norm_eps;
    const size_t nr = (size_t)n;
    for (int k = 0; k < n; k++)
        if (tokens[k] < 0 || tokens[k] >= cfg->vocab_size || pos_arr[k] < 0 ||
            pos_arr[k] >= states[k]->max_seq_len)
            return TN_ERR_INVALID_ARGS;

    /* Step 1: scratch: the streams, the mixers' buffers, and the eh
     * projection's input [n][hc][2 * dim] (enorm(e) then hnorm(h)_s). */
    size_t f_res = nr * wide, f_xn = nr * wide, f_lo = nr * (size_t)(lr + hc), f_gate = nr * wide;
    size_t f_inj = nr * (size_t)hc, f_eh = nr * (size_t)hc * 2 * (size_t)dim;
    float *buf = (float *)tn_thread_buf(&s_q4_buf, (f_res + f_xn + f_lo + f_gate + f_inj + f_eh) *
                                                       sizeof(float));
    if (!buf) return TN_ERR_OOM;
    float *res = buf, *inject = res + f_res;
    MixBufs mb = { inject + f_inj, inject + f_inj + f_xn, inject + f_inj + f_xn + f_lo };
    float *eh = mb.gate + f_gate;

    /* Step 2: per row, the token's embedding RMS-normed (enorm) beside each
     * stream of the trunk's row RMS-normed as one hc * dim vector (hnorm),
     * then eh_proj over all n * hc rows: the block's streams. */
    for (int k = 0; k < n; k++) {
        float *e = sb->xb + (size_t)k * dim;
        transformer_embed_token(e, tokens[k], cfg, w);
        tn_rmsnorm(e, e, q->mtp_enorm, dim, eps);
        float *row = eh + (size_t)k * hc * 2 * dim;
        float *hn = res + (size_t)k * wide;   /* res is free until the projection */
        tn_rmsnorm(hn, h_in + (size_t)k * wide, q->mtp_hnorm, wide, eps);
        for (int s = 0; s < hc; s++) {
            memcpy(row + (size_t)s * 2 * dim, e, (size_t)dim * sizeof(float));
            memcpy(row + (size_t)s * 2 * dim + dim, hn + (size_t)s * dim,
                   (size_t)dim * sizeof(float));
        }
    }
    tn_dense_matmul_dispatch_batch(res, eh, q->mtp_eh, q->mtp_eh_type, 2 * dim, dim, n * hc, tp);

    /* Step 3: the one full-attention layer and its MoE, as the trunk's
     * layers run them; the streams it leaves are the next draft step's h. */
    hc_mix(sb->x, inject, res, n, &q->attn[0], 1, q, cfg, &mb, tp);
    TernaryError e = qwen35_attention_forward_rows(states, pos_arr, sb, w, cfg, mc, 0, n, tp);
    if (e != TN_OK) return e;
    hc_combine(res, sb->x, inject, n, hc, dim, tp);
    hc_mix(sb->x, inject, res, n, &q->ffn[0], 1, q, cfg, &mb, tp);
    if (moe_ffn_forward_rows(sb, n, w, cfg, mc, 0, tp) != 0) return TN_ERR_UNSUPPORTED;
    hc_combine(res, sb->x, inject, n, hc, dim, tp);
    memcpy(h_out, res, nr * (size_t)wide * sizeof(float));

    /* Step 4: the head's mixer, as the trunk's. */
    hc_mix(sb->x, NULL, res, n, &q->head, 0, q, cfg, &mb, tp);
    return TN_OK;
}

TernaryError qwen4_forward_one(RunState *s, int token, int pos, const Config *cfg,
                               const TransformerWeights *w, const MoEConfig *mc, ThreadPool *tp) {
    SpecBatchScratch one;
    memset(&one, 0, sizeof(one));
    one.n_tokens = 1;
    one.dim = cfg->dim;
    one.x = s->x;
    one.xb = s->xb;
    one.xb2 = s->xb2;
    RunState *st[1] = { s };
    const int p[1] = { pos };
    const int t[1] = { token };
    return qwen4_forward_rows(t, st, p, 1, &one, cfg, w, mc, tp);
}
