/*
 * quant/trellis_hessian.c: see quant/trellis_hessian.h.  The pass is
 * imatrix_collect's (quant/imatrix_collect.c): chunks of n_ctx tokens from
 * position 0, 64 rows a batched forward, no logits.
 */
#include "quant/trellis_hessian.h"
#include "kv_cache/sliding_window.h"
#include "speculative/spec_scratch.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/forward.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TRH_ROWS 64

/* The collection's state for the hook (one at a time). */
typedef struct {
    const tn_i8 *w;        /* the first reader of the input: its rows are added once */
    int n;
    float *h;
} TrhSlot;

static TrhSlot *g_slots;
static int g_n_slots;
static ThreadPool *g_tp;

typedef struct {
    float *h;
    const float *x;
    int n, n_tokens;
} TrhAdd;

/* Rows r of the lower triangle: h[r][c] += sum_t x_t[r] x_t[c], c <= r. */
static void add_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const TrhAdd *a = arg;
    for (int r = start; r < end; r++) {
        float *row = a->h + (size_t)r * a->n;
        for (int t = 0; t < a->n_tokens; t++) {
            const float *xt = a->x + (size_t)t * a->n;
            const float xr = xt[r];
            for (int c = 0; c <= r; c++) row[c] += xr * xt[c];
        }
    }
}

static void hook(const tn_i8 *w, const float *x, int n, int n_tokens) {
    for (int i = 0; i < g_n_slots; i++) {
        if (g_slots[i].w != w) continue;
        if (g_slots[i].n != n) return;
        TrhAdd a = { g_slots[i].h, x, n, n_tokens };
        if (g_tp) threadpool_dispatch(g_tp, add_task, &a, n);
        else add_task(&a, 0, 0, n);
        return;
    }
}

int trh_supported(const TrhSource *src) {
    return transformer_forward_multi_supported(src->w, src->mc) && !src->w->layers_are_ternary &&
           src->w->wq &&
           !(src->mc && (src->mc->is_moe || src->mc->has_linear_attn || src->mc->is_nemotron_h));
}

int trh_input_of(const char *name, int *layer) {
    int l = -1, off = 0;
    if (sscanf(name, "blk.%d.%n", &l, &off) != 1 || off == 0) return -1;
    const char *r = name + off;
    *layer = l;
    if (!strcmp(r, "attn_q.weight") || !strcmp(r, "attn_k.weight") || !strcmp(r, "attn_v.weight") ||
        !strcmp(r, "attn_qkv.weight"))
        return 0;
    if (!strcmp(r, "attn_output.weight")) return 1;
    if (!strcmp(r, "ffn_gate.weight") || !strcmp(r, "ffn_up.weight")) return 2;
    if (!strcmp(r, "ffn_down.weight")) return 3;
    return -1;
}

int trh_input_width(const Config *cfg, int i) {
    return i == 1 ? cfg->n_heads * config_head_dim(cfg) : i == 3 ? cfg->hidden_dim : cfg->dim;
}

size_t trh_bytes(const Config *cfg, int l0, int l1) {
    size_t b = 0;
    for (int i = 0; i < TRH_PER_LAYER; i++) {
        const size_t n = (size_t)trh_input_width(cfg, i);
        b += n * n * sizeof(float);
    }
    return b * (size_t)(l1 - l0);
}

/* The weight the forward pass hands the hook first for input i of layer l. */
static const tn_i8 *first_reader(const TransformerWeights *w, int l, int i) {
    return i == 0 ? w->wq[l] : i == 1 ? w->wo[l] : i == 2 ? w->w1[l] : w->w2[l];
}

static TernaryError run_chunks(const TrhSource *src, ThreadPool *tp) {
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    if (spec_batch_scratch_alloc(&sb, src->cfg, TRH_ROWS) != TN_OK) return TN_ERR_OOM;
    RunState *s = src->s;
    run_state_kv_reserve(s, src->cfg, src->n_ctx);
    TernaryError e = TN_OK;
    for (int c = 0; c < src->n_chunks && e == TN_OK; c++) {
        sw_init(&s->sw, s->max_seq_len, 0);
        for (int j0 = 0; j0 < src->n_ctx && e == TN_OK; j0 += TRH_ROWS) {
            const int m = src->n_ctx - j0 < TRH_ROWS ? src->n_ctx - j0 : TRH_ROWS;
            int tok[TRH_ROWS], pos[TRH_ROWS];
            RunState *st[TRH_ROWS];
            unsigned char want[TRH_ROWS] = { 0 };
            float dummy;
            for (int k = 0; k < m; k++) {
                const int j = j0 + k;
                tok[k] = j == 0 && src->bos >= 0 ? src->bos : src->tokens[(size_t)c * src->n_ctx + j];
                pos[k] = j;
                st[k] = s;
            }
            e = transformer_forward_multi_ex(tok, pos, st, m, want, src->cfg, src->w, &sb, src->mc,
                                             tp, &dummy);
        }
    }
    spec_batch_scratch_free(&sb);
    return e;
}

TernaryError trh_collect(const TrhSource *src, int l0, int l1, ThreadPool *tp, float ***h) {
    *h = NULL;
    if (!trh_supported(src)) return TN_ERR_UNSUPPORTED;
    if (l0 < 0 || l1 > src->cfg->n_layers || l0 >= l1) return TN_ERR_INVALID_ARGS;
    const int n = (l1 - l0) * TRH_PER_LAYER;
    float **out = calloc((size_t)n, sizeof(float *));
    g_slots = calloc((size_t)n, sizeof(TrhSlot));
    TernaryError e = out && g_slots ? TN_OK : TN_ERR_OOM;
    for (int k = 0; k < n && e == TN_OK; k++) {
        const int l = l0 + k / TRH_PER_LAYER, i = k % TRH_PER_LAYER;
        const size_t w = (size_t)trh_input_width(src->cfg, i);
        out[k] = calloc(w * w, sizeof(float));
        g_slots[k] = (TrhSlot){ first_reader(src->w, l, i), (int)w, out[k] };
        if (!out[k]) e = TN_ERR_OOM;
    }
    if (e == TN_OK) {
        g_n_slots = n;
        g_tp = tp;
        tn_imatrix_hook = hook;
        e = run_chunks(src, tp);
        tn_imatrix_hook = NULL;
        g_tp = NULL;
        g_n_slots = 0;
    }
    /* Mirror the lower triangles; an input no row reached is a bug (the
     * projection did not run through the batched dispatch). */
    for (int k = 0; k < n && e == TN_OK; k++) {
        const int w = g_slots[k].n;
        float *m = out[k];
        double tr = 0.0;
        for (int r = 0; r < w; r++) {
            tr += m[(size_t)r * w + r];
            for (int c = r + 1; c < w; c++) m[(size_t)r * w + c] = m[(size_t)c * w + r];
        }
        if (tr == 0.0) {
            fprintf(stderr, "Error: layer %d input %d saw no calibration rows\n",
                    l0 + k / TRH_PER_LAYER, k % TRH_PER_LAYER);
            e = TN_ERR_UNSUPPORTED;
        }
    }
    free(g_slots);
    g_slots = NULL;
    if (e != TN_OK) {
        for (int k = 0; out && k < n; k++) free(out[k]);
        free(out);
        return e;
    }
    *h = out;
    return TN_OK;
}
