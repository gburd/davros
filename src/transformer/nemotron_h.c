/*
 * nemotron_h.c — the Nemotron-H hybrid stack (2026-11-17).
 * Design: include/transformer/nemotron_h.h.
 *
 * The attention layers have no rotary embedding (llama.cpp's
 * llama_model_rope_type is NONE for nemotron_h / nemotron_h_moe): order
 * comes from the Mamba layers, and the 8 attention layers attend over
 * plain K/V. Their KV cache is F32 in this module, [layer][kv_head][pos]
 * [head_dim] for the attention layers only (8 of 88), so a 4096-position
 * context costs 8 * 2 * 4096 * 128 * 4 * 2 = 64 MiB.
 */

#include "transformer/nemotron_h.h"
#include "core/weights.h"
#include "math/simd_dispatch.h"
#include "memory/aligned_alloc.h"
#include "memory/safe_alloc.h"
#include "transformer/dense_matmul_dispatch.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int nemotron_h_arch(const char *arch) {
    return arch && strcmp(arch, "nemotron_h_moe") == 0;
}

void nemotron_h_weights_free(NemotronHWeights *nw) {
    if (!nw) return;
    free(nw->layers);
    free(nw);
}

static long long kv_floats(const NemotronHWeights *nw, int max_seq) {
    return (long long)nw->n_attn * nw->n_kv_heads * max_seq * nw->head_dim;
}

long long nemotron_h_state_bytes(const NemotronHWeights *nw, const Config *cfg, int max_seq) {
    (void)cfg;
    long long f = 2 * kv_floats(nw, max_seq) +
                  (long long)nw->n_ssm * (mamba2_conv_state_len(&nw->ssm) + mamba2_ssm_state_len(&nw->ssm)) +
                  0;
    return f * (long long)sizeof(float);
}

void nemotron_h_state_free(NemotronHState *st) {
    if (!st) return;
    tn_aligned_free(st->k); tn_aligned_free(st->v);
    tn_aligned_free(st->conv); tn_aligned_free(st->ssm);
    tn_aligned_free(st->x); tn_aligned_free(st->xn); tn_aligned_free(st->tmp);
    tn_aligned_free(st->q); tn_aligned_free(st->kb); tn_aligned_free(st->vb); tn_aligned_free(st->ao);
    free(st);
}

static float *fbuf(long long n) {
    if (n <= 0) n = 1;
    if (tn_alloc_too_large((size_t)n, sizeof(float))) return NULL;
    return (float *)tn_aligned_calloc((size_t)n, sizeof(float), TN_SIMD_ALIGN);
}

TernaryError nemotron_h_state_alloc(NemotronHState **out, const NemotronHWeights *nw,
                                    const Config *cfg, int max_seq, int max_rows) {
    if (!out || !nw || !cfg || max_seq <= 0 || max_rows <= 0) return TN_ERR_INVALID_ARGS;
    NemotronHState *st = (NemotronHState *)calloc(1, sizeof(*st));
    if (!st) return TN_ERR_OOM;
    st->max_seq = max_seq;
    st->max_rows = max_rows;
    st->dim = cfg->dim;
    const long long R = max_rows, qd = (long long)nw->n_heads * nw->head_dim;
    const long long kvd = (long long)nw->n_kv_heads * nw->head_dim;
    st->k = fbuf(kv_floats(nw, max_seq));
    st->v = fbuf(kv_floats(nw, max_seq));
    st->conv = fbuf((long long)nw->n_ssm * mamba2_conv_state_len(&nw->ssm));
    st->ssm = fbuf((long long)nw->n_ssm * mamba2_ssm_state_len(&nw->ssm));
    st->x = fbuf(R * cfg->dim);
    st->xn = fbuf(R * cfg->dim);
    st->tmp = fbuf(R * cfg->dim);
    st->q = fbuf(R * qd);
    st->kb = fbuf(R * kvd);
    st->vb = fbuf(R * kvd);
    st->ao = fbuf(R * qd);
    if (!st->k || !st->v || !st->conv || !st->ssm || !st->x || !st->xn ||
        !st->tmp || !st->q || !st->kb || !st->vb || !st->ao) {
        nemotron_h_state_free(st);
        return TN_ERR_OOM;
    }
    *out = st;
    return TN_OK;
}

/* ── attention (no rotary embedding) ─────────────────────────────────── */

typedef struct {
    const NemotronHWeights *nw;
    NemotronHState *st;
    const float *kc, *vc;      /* this layer's caches: [n_kv_heads][max_seq][head_dim] */
    int pos, n_rows;
} AttnArgs;

/* Scores computed per tile of positions, with an online softmax, so no
 * [rows][heads][context] score buffer is needed. */
#define NEMO_ATTN_TILE 256

/* Items are (row, head) pairs; each writes its own slice of st->ao. */
static void attn_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const AttnArgs *a = (const AttnArgs *)arg;
    const NemotronHWeights *nw = a->nw;
    const int nh = nw->n_heads, hd = nw->head_dim, ms = a->st->max_seq;
    const int kv_mul = nh / nw->n_kv_heads;
    const float scale = 1.0f / sqrtf((float)hd);
    float sc[NEMO_ATTN_TILE];
    for (int it = start; it < end; it++) {
        const int r = it / nh, h = it % nh, kvh = h / kv_mul;
        const int n_ctx = a->pos + r + 1;   /* causal: positions 0..pos+r */
        const float *q = a->st->q + ((size_t)r * nh + h) * hd;
        const float *K = a->kc + (size_t)kvh * ms * hd, *V = a->vc + (size_t)kvh * ms * hd;
        float *o = a->st->ao + ((size_t)r * nh + h) * hd;
        memset(o, 0, (size_t)hd * sizeof(float));
        float m = -INFINITY, l = 0.0f;
        for (int t0 = 0; t0 < n_ctx; t0 += NEMO_ATTN_TILE) {
            const int n = n_ctx - t0 < NEMO_ATTN_TILE ? n_ctx - t0 : NEMO_ATTN_TILE;
            float tm = -INFINITY;
            for (int i = 0; i < n; i++) {
                sc[i] = tn_vec_dot(q, K + (size_t)(t0 + i) * hd, hd) * scale;
                if (sc[i] > tm) tm = sc[i];
            }
            const float mn = tm > m ? tm : m;
            if (m != -INFINITY && mn != m) {
                const float c = expf(m - mn);
                l *= c;
                tn_vec_scale(o, c, hd);
            }
            for (int i = 0; i < n; i++) {
                const float p = expf(sc[i] - mn);
                l += p;
                tn_vec_saxpy(o, p, V + (size_t)(t0 + i) * hd, hd);
            }
            m = mn;
        }
        tn_vec_scale(o, 1.0f / l, hd);
    }
}

static TernaryError attn_rows(float *out, const float *xn, int pos, int n_rows, const NemoLayer *L,
                              const NemotronHWeights *nw, NemotronHState *st, int dim,
                              ThreadPool *tp) {
    const int hd = nw->head_dim, qd = nw->n_heads * hd, kvd = nw->n_kv_heads * hd;
    const NemoAttnLayer *A = &L->attn;
    tn_dense_matmul_dispatch_batch(st->q, xn, (const tn_i8 *)A->wq, A->wq_type, dim, qd, n_rows, tp);
    tn_dense_matmul_dispatch_batch(st->kb, xn, (const tn_i8 *)A->wk, A->wk_type, dim, kvd, n_rows, tp);
    tn_dense_matmul_dispatch_batch(st->vb, xn, (const tn_i8 *)A->wv, A->wv_type, dim, kvd, n_rows, tp);
    const size_t layer_off = (size_t)L->attn_index * nw->n_kv_heads * st->max_seq * hd;
    float *kc = st->k + layer_off, *vc = st->v + layer_off;
    for (int r = 0; r < n_rows; r++)
        for (int h = 0; h < nw->n_kv_heads; h++) {
            const size_t dst = ((size_t)h * st->max_seq + (size_t)(pos + r)) * hd;
            memcpy(kc + dst, st->kb + (size_t)r * kvd + (size_t)h * hd, (size_t)hd * sizeof(float));
            memcpy(vc + dst, st->vb + (size_t)r * kvd + (size_t)h * hd, (size_t)hd * sizeof(float));
        }
    AttnArgs aa = { nw, st, kc, vc, pos, n_rows };
    const int items = n_rows * nw->n_heads;
    if (tp) threadpool_dispatch(tp, attn_task, &aa, items);
    else    attn_task(&aa, 0, 0, items);
    tn_dense_matmul_dispatch_batch(out, st->ao, (const tn_i8 *)A->wo, A->wo_type, qd, dim, n_rows, tp);
    return TN_OK;
}

/* ── the stack ───────────────────────────────────────────────────────── */

static void state_reset(const NemotronHWeights *nw, NemotronHState *st) {
    memset(st->conv, 0, (size_t)nw->n_ssm * (size_t)mamba2_conv_state_len(&nw->ssm) * sizeof(float));
    memset(st->ssm, 0, (size_t)nw->n_ssm * (size_t)mamba2_ssm_state_len(&nw->ssm) * sizeof(float));
    st->pos = 0;
}

TernaryError nemotron_h_forward_rows(float *x, int pos, int n_rows, const NemotronHWeights *nw,
                                     NemotronHState *st, const Config *cfg, ThreadPool *tp) {
    if (!x || !nw || !st || !cfg || n_rows <= 0 || n_rows > st->max_rows || pos < 0 ||
        pos + n_rows > st->max_seq)
        return TN_ERR_INVALID_ARGS;
    if (pos == 0) state_reset(nw, st);
    if (pos != st->pos) return TN_ERR_INVALID_ARGS;   /* recurrent: only the next position */
    const int dim = cfg->dim;
    const size_t row_n = (size_t)n_rows * (size_t)dim;
    for (int l = 0; l < nw->n_layers; l++) {
        const NemoLayer *L = &nw->layers[l];
        for (int r = 0; r < n_rows; r++)
            tn_rmsnorm(st->xn + (size_t)r * dim, x + (size_t)r * dim, L->norm, dim, cfg->rms_norm_eps);
        TernaryError e;
        if (L->kind == NEMO_MAMBA) {
            e = mamba2_forward_rows(st->tmp, st->xn, n_rows, dim, &L->mamba, &nw->ssm,
                                    st->conv + (size_t)L->ssm_index * (size_t)mamba2_conv_state_len(&nw->ssm),
                                    st->ssm + (size_t)L->ssm_index * (size_t)mamba2_ssm_state_len(&nw->ssm),
                                    tp);
        } else if (L->kind == NEMO_ATTN) {
            e = attn_rows(st->tmp, st->xn, pos, n_rows, L, nw, st, dim, tp);
        } else {
            e = latent_moe_forward_rows(st->tmp, st->xn, n_rows, dim, &L->moe, tp);
        }
        if (e != TN_OK) return e;
        for (size_t i = 0; i < row_n; i++) x[i] += st->tmp[i];
    }
    st->pos = pos + n_rows;
    return TN_OK;
}
