/*
 * quant/fit_proxy.c: see quant/fit_proxy.h.  The priors are fitted from
 * LookAtMyQuant's published measurements (MIT, Copyright (c) 2026 Shin
 * Megami Boson; see NOTICE) by tools/fit_priors.py.
 */
#include "quant/fit_proxy.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "quant/kquant.h"
#include "quant/quant_mix.h"
#include "quant/trellis.h"

#include <math.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "fit_priors.inc"

double fit_proxy_prior_of(const char *name, int type, int n_layers) {
    double k = fit_proxy_prior(name, n_layers);
    return qmix_trellis_k(type) ? k * k_trellis_prior[qmix_trellis_k(type)] : k;
}

double fit_proxy_prior(const char *name, int n_layers) {
    if (strcmp(name, "token_embd.weight") == 0 || strcmp(name, "output.weight") == 0)
        return k_embed_prior;
    /* Routed experts: their own prior per depth eighth, fitted on a MoE
     * model's routing-fixed measurement (fit_priors.inc), where it has one. */
    static const char *const exps[3] = { ".ffn_gate_exps.", ".ffn_up_exps.", ".ffn_down_exps." };
    int el = -1;
    for (int r = 0; r < 3; r++)
        if (strstr(name, exps[r]) && sscanf(name, "blk.%d.", &el) == 1 && n_layers > 0 && el >= 0) {
            const int b = el * 8 / n_layers;
            const double k = k_moe_prior[r][b < 8 ? b : 7];
            if (k > 0) return k;
        }
    /* A MoE layer's routed (ffn_down_exps) and shared (ffn_down_shexp)
     * experts take the prior of the projection they hold. */
    static const char *const suffix[] = { ".", "_exps.", "_shexp." };
    double k = k_role_prior_other;
    int found = 0;
    for (size_t i = 0; !found && i < sizeof(k_role_prior) / sizeof(k_role_prior[0]); i++)
        for (size_t s = 0; !found && s < sizeof(suffix) / sizeof(suffix[0]); s++) {
            char want[48];
            snprintf(want, sizeof(want), ".%s%s", k_role_prior[i].role, suffix[s]);
            if (strstr(name, want)) {
                k = k_role_prior[i].k;
                found = 1;
            }
        }
    int l = -1;
    if (sscanf(name, "blk.%d.", &l) == 1 && n_layers > 0 && l >= 0) {
        int b = l * 8 / n_layers;
        k *= k_depth_prior[b < 8 ? b : 7];
    }
    return k;
}

/* A trellis code's relative error: tr_encode on the rows, its squared
 * error (in the rotated basis, which the orthonormal RHT leaves equal to
 * the error in the original one) over the rows' energy.  Unweighted: the
 * rotation mixes the columns the importance weights tell apart.
 * shortcut: scored with the per-row MSE encoder, which fit_write also uses
 * unless --fit-calib asks for block LDLQ (lower output error); upgrade by
 * scoring with LDLQ once the encoding cost allows it. */
static double trellis_rel(int k, const float *x, int64_t nrow, int64_t ncol) {
    /* The Viterbi search costs ~100x a K-quant row: a quarter of the rows. */
    if (nrow > FIT_PROXY_TRELLIS_ROWS) nrow = FIT_PROXY_TRELLIS_ROWS;
    TrEncoded e;
    if (tr_encode(&e, x, (int)ncol, (int)nrow, k, 0x7e110000u, NULL) != TN_OK) return -1;
    double den = 0;
    for (int64_t i = 0; i < nrow * ncol; i++) den += (double)x[i] * x[i];
    double rel = den > 0 ? e.sq_err / den : 0;
    tr_encoded_free(&e);
    return rel;
}

double fit_proxy_rel(int type, const float *x, int64_t nrow, int64_t ncol, const float *w) {
    if (qmix_trellis_k(type)) return trellis_rel(qmix_trellis_k(type), x, nrow, ncol);
    size_t row = kq_row_size(type, ncol);
    if (row == 0) return -1;
    void *q = malloc(row * (size_t)nrow);
    float *back = malloc(sizeof(float) * (size_t)(nrow * ncol));
    double num = 0, den = 0;
    int ok = q && back && kq_quantize_rows(type, x, q, nrow, ncol, w) == row * (size_t)nrow &&
             gguf_dequant(back, q, type, (size_t)(nrow * ncol)) == 0;
    for (int64_t r = 0; ok && r < nrow; r++)
        for (int64_t j = 0; j < ncol; j++) {
            double v = x[r * ncol + j], e = v - back[r * ncol + j], c = w ? w[j] : 1.0;
            num += c * e * e;
            den += c * v * v;
        }
    free(q);
    free(back);
    if (!ok) return -1;
    return den > 0 ? num / den : 0;
}

void fit_proxy_monotone(FitItem *x) {
    /* With a few columns of huge importance (Qwen2.5's ffn_down inputs),
     * an importance-aware Q2_K can fit those columns exactly and score
     * below Q3_K or Q6_K, which the measured KL does not bear out.
     * Options are cheapest first. */
    for (int o = x->n_opt - 2; o >= 0; o--)
        if (x->opt[o].loss < x->opt[o + 1].loss) x->opt[o].loss = x->opt[o + 1].loss;
}

typedef struct {
    FitItems *it;
    const SrcModel *m;
    const ImatSet *im;
    int n_layers;
    atomic_int failed; /* an item could not be measured (any thread sets it) */
} ProxyJob;

/* Rows [r0, r0 + span) of t, n of them evenly spaced, as F32 into x
 * (n * ncol floats).  0, or -1 for a type gguf_dequant does not read. */
static int sample_span(const SrcTensor *t, int64_t r0, int64_t span, int64_t n, float *x) {
    const int64_t ncol = (int64_t)t->dims[0];
    const int64_t total = (int64_t)(t->dims[1] * t->dims[2] * t->dims[3]);
    const size_t row_bytes = t->size_bytes / (size_t)total;
    for (int64_t k = 0; k < n; k++) {
        const int64_t r = r0 + k * span / n;
        if (gguf_dequant(x + k * ncol, (const char *)t->data + (size_t)r * row_bytes, t->dtype,
                         (size_t)ncol) != 0)
            return -1;
    }
    return 0;
}

/* One tensor's sample: n_mat matrices (the experts of a stacked 3-D tensor,
 * else 1) of nrow rows each, the importance weights of each (NULL when the
 * imatrix has none for the tensor), and each matrix's share of the loss
 * (its routed rows over all, from the imatrix counts; equal shares
 * without them). */
typedef struct {
    float *x, *w, *share;
    int64_t nrow, ncol;
    int n_mat;
} Sample;

static void sample_free(Sample *s) {
    free(s->x);
    free(s->w);
    free(s->share);
    memset(s, 0, sizeof(*s));
}

/* FIT_PROXY_ROWS rows in all, split evenly across the experts of a 3-D
 * tensor (at least 32 each). */
static int sample_rows(const ProxyJob *j, const SrcTensor *t, Sample *s) {
    memset(s, 0, sizeof(*s));
    s->ncol = (int64_t)t->dims[0];
    s->n_mat = t->dims[2] > 1 ? (int)(t->dims[2] * t->dims[3]) : 1;
    const int64_t span = s->n_mat > 1 ? (int64_t)t->dims[1]
                                      : (int64_t)(t->dims[1] * t->dims[2] * t->dims[3]);
    int64_t n = FIT_PROXY_ROWS / s->n_mat;
    if (n < 32) n = 32;
    s->nrow = n < span ? n : span;
    s->x = malloc(sizeof(float) * (size_t)(s->nrow * s->ncol) * (size_t)s->n_mat);
    s->share = malloc(sizeof(float) * (size_t)s->n_mat);
    if (!s->x || !s->share) return -1;
    for (int e = 0; e < s->n_mat; e++)
        if (sample_span(t, (int64_t)e * span, span, s->nrow,
                        s->x + (size_t)e * (size_t)(s->nrow * s->ncol)) != 0)
            return -1;
    const ImatEntry *e = j->im ? imat_find(j->im, t->name) : NULL;
    double total = 0;
    for (int m = 0; m < s->n_mat; m++) {
        s->share[m] = e && e->n_mat == s->n_mat ? (float)e->counts[m] : 1.0f;
        total += s->share[m];
    }
    /* No expert saw a row: equal shares. */
    for (int m = 0; m < s->n_mat; m++)
        s->share[m] = total > 0 ? (float)(s->share[m] / total) : 1.0f / (float)s->n_mat;
    if (e && e->ne0 == s->ncol && e->n_mat == s->n_mat) {
        s->w = malloc(sizeof(float) * (size_t)(e->ne0 * e->n_mat));
        if (!s->w) return -1;
        imat_weights(j->im, e, s->w);
    }
    return 0;
}

/* The proxy's rel for one option over a sample: each matrix's rel, weighted
 * by its share.  -1 when the type does not fit. */
static double sample_rel(int type, const Sample *s) {
    double rel = 0;
    for (int m = 0; m < s->n_mat; m++) {
        if (s->share[m] <= 0) continue;
        const double r = fit_proxy_rel(type, s->x + (size_t)m * (size_t)(s->nrow * s->ncol),
                                       s->nrow, s->ncol, s->w ? s->w + (size_t)m * (size_t)s->ncol : NULL);
        if (r < 0) return -1;
        rel += s->share[m] * r;
    }
    return rel;
}

static int find_tensor(const SrcModel *m, const char *name, SrcTensor *t) {
    for (size_t i = 0; i < src_model_n_tensors(m); i++) {
        src_model_tensor(m, i, t);
        if (strcmp(t->name, name) == 0) return 0;
    }
    return -1;
}

static void proxy_task(void *arg, int tid, int start, int end) {
    (void)tid;
    ProxyJob *j = arg;
    for (int i = start; i < end; i++) {
        FitItem *x = &j->it->items[i];
        SrcTensor t;
        Sample sm[2];
        memset(sm, 0, sizeof(sm));
        /* A gate item carries its layer's up tensor (FitItem.also): the
         * error of the pair is the sum of the two. */
        const int n_t = x->also ? 2 : 1;
        int ok = 1;
        for (int k = 0; k < n_t && ok; k++)
            ok = find_tensor(j->m, k ? x->also : x->name, &t) == 0 && sample_rows(j, &t, &sm[k]) == 0;
        for (int o = 0; ok && o < x->n_opt; o++) {
            double prior = fit_proxy_prior_of(x->name, x->type[o], j->n_layers), rel = 0;
            for (int k = 0; k < n_t && rel >= 0; k++) {
                const double r = x->type[o] == GGUF_TYPE_F16 ? 0 : sample_rel(x->type[o], &sm[k]);
                rel = r < 0 ? -1 : rel + r;
            }
            if (rel < 0) ok = 0;
            x->opt[o].loss = rel < 0 ? 0 : rel * prior;
        }
        if (!ok) atomic_store(&j->failed, 1);
        fit_proxy_monotone(x);
        sample_free(&sm[0]);
        sample_free(&sm[1]);
    }
}

int fit_proxy_losses(FitItems *it, const SrcModel *m, const ImatSet *im, ThreadPool *tp) {
    const GGUFHeader *h = src_model_header(m);
    char key[GGUF_MAX_KEY_LEN];
    snprintf(key, sizeof(key), "%s.block_count", h->arch);
    ProxyJob j;
    j.it = it;
    j.m = m;
    j.im = im;
    j.n_layers = (int)gguf_meta_u32(h, key, 0);
    atomic_init(&j.failed, 0);
    threadpool_dispatch_chunked(tp, proxy_task, &j, it->n, 1);
    if (atomic_load(&j.failed)) {
        fprintf(stderr, "Error: --fit: the proxy could not quantize every tensor\n");
        return -1;
    }
    return 0;
}
