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
    double k = k_role_prior_other;
    for (size_t i = 0; i < sizeof(k_role_prior) / sizeof(k_role_prior[0]); i++) {
        char want[48];
        snprintf(want, sizeof(want), ".%s.", k_role_prior[i].role);
        if (strstr(name, want)) {
            k = k_role_prior[i].k;
            break;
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
 * shortcut: the per-row MSE encoder, not the LDLQ one --quantize --calib
 * uses; upgrade when fit passes a calibration source to the writer. */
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

/* The tensor's sampled rows as F32 into *x (malloc'd), *nrow of them, and
 * the importance weights of the expert those rows belong to into *w (NULL
 * when there are none). */
static int sample_rows(const ProxyJob *j, const SrcTensor *t, float **x, int64_t *nrow, float **w) {
    int64_t ncol = (int64_t)t->dims[0], total = (int64_t)(t->dims[1] * t->dims[2] * t->dims[3]);
    int64_t n = total < FIT_PROXY_ROWS ? total : FIT_PROXY_ROWS;
    /* A 3-D tensor: rows of the first expert, whose weights apply to them. */
    int64_t span = t->dims[2] > 1 ? (int64_t)t->dims[1] : total;
    if (n > span) n = span;
    size_t row_bytes = t->size_bytes / (size_t)total;
    *x = malloc(sizeof(float) * (size_t)(n * ncol));
    *w = NULL;
    if (!*x) return -1;
    for (int64_t k = 0; k < n; k++) {
        int64_t r = k * span / n;
        if (gguf_dequant(*x + k * ncol, (const char *)t->data + (size_t)r * row_bytes, t->dtype,
                         (size_t)ncol) != 0)
            return -1;
    }
    *nrow = n;
    const ImatEntry *e = j->im ? imat_find(j->im, t->name) : NULL;
    if (e && e->ne0 == ncol) {
        float *all = malloc(sizeof(float) * (size_t)(e->ne0 * e->n_mat));
        if (!all) return -1;
        imat_weights(j->im, e, all);
        *w = all; /* the first expert's weights come first */
    }
    return 0;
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
        float *rows = NULL, *w = NULL;
        int64_t nrow = 0;
        if (find_tensor(j->m, x->name, &t) != 0 || sample_rows(j, &t, &rows, &nrow, &w) != 0) {
            atomic_store(&j->failed, 1);
            free(rows);
            free(w);
            continue;
        }
        for (int o = 0; o < x->n_opt; o++) {
            double prior = fit_proxy_prior_of(x->name, x->type[o], j->n_layers);
            double rel = x->type[o] == GGUF_TYPE_F16
                             ? 0
                             : fit_proxy_rel(x->type[o], rows, nrow, (int64_t)t.dims[0], w);
            if (rel < 0) atomic_store(&j->failed, 1);
            x->opt[o].loss = rel < 0 ? 0 : rel * prior;
        }
        fit_proxy_monotone(x);
        free(rows);
        free(w);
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
