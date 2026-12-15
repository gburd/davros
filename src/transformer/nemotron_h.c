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
#include "core/gguf_reader.h"
#include "math/batched_matmul.h"
#include "transformer/moe_router.h"
#include "transformer/moe_experts.h"
#include "transformer/inkling2.h"
#include "core/weights.h"
#include "math/rope.h"
#include "math/simd_dispatch.h"
#include "memory/aligned_alloc.h"
#include "memory/safe_alloc.h"
#include "memory/thread_buf.h"
#include "transformer/dense_matmul_dispatch.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int nemotron_h_arch(const char *arch) {
    return arch && strcmp(arch, "nemotron_h_moe") == 0;
}

void nemotron_h_weights_free(NemotronHWeights *nw) {
    if (!nw) return;
    inkling2_weights_free(nw->ink);
    free(nw->layers);
    free(nw->rope_freq);
    free(nw);
}

static long long kv_floats(const NemotronHWeights *nw, int max_seq) {
    if (nw->ink) return inkling2_kv_floats(nw->ink, max_seq);
    return (long long)nw->n_attn * nw->n_kv_heads * max_seq * nw->head_dim;
}

/* LFM2's short-conv state: the last conv_len - 1 inputs of every channel;
 * Inkling 2's conv histories. */
static long long sconv_floats(const NemotronHWeights *nw, int dim) {
    if (nw->ink) return inkling2_conv_floats(nw->ink);
    return nw->n_conv > 0 ? (long long)nw->n_conv * dim * (nw->conv_len - 1) : 0;
}

long long nemotron_h_state_bytes(const NemotronHWeights *nw, const Config *cfg, int max_seq) {
    long long f = 2 * kv_floats(nw, max_seq) +
                  (long long)nw->n_ssm * (mamba2_conv_state_len(&nw->ssm) + mamba2_ssm_state_len(&nw->ssm)) +
                  (long long)nw->n_ssm1 * (mamba1_conv_state_len(&nw->ssm1) +
                                           mamba1_ssm_state_len(&nw->ssm1)) +
                  sconv_floats(nw, cfg->dim);
    return f * (long long)sizeof(float);
}

void nemotron_h_state_free(NemotronHState *st) {
    if (!st) return;
    tn_aligned_free(st->k); tn_aligned_free(st->v);
    tn_aligned_free(st->conv); tn_aligned_free(st->ssm);
    tn_aligned_free(st->conv1); tn_aligned_free(st->ssm1); tn_aligned_free(st->sconv);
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
    /* Inkling 2's KV is not [n_attn][kv_heads][max_seq][hd]: none to
     * commit or release by that layout (run_state.c). shortcut: Inkling's
     * KV pages stay committed, until a kv layout hook exists. */
    st->n_attn = nw->ink ? 0 : nw->n_attn;
    st->n_kv_heads = nw->n_kv_heads;
    st->head_dim = nw->head_dim;
    const long long R = max_rows, qd = (long long)nw->n_heads * nw->head_dim;
    const long long kvd = (long long)nw->n_kv_heads * nw->head_dim;
    st->k = fbuf(kv_floats(nw, max_seq));
    st->v = fbuf(kv_floats(nw, max_seq));
    st->conv = fbuf((long long)nw->n_ssm * mamba2_conv_state_len(&nw->ssm));
    st->ssm = fbuf((long long)nw->n_ssm * mamba2_ssm_state_len(&nw->ssm));
    st->conv1 = fbuf((long long)nw->n_ssm1 * mamba1_conv_state_len(&nw->ssm1));
    st->ssm1 = fbuf((long long)nw->n_ssm1 * mamba1_ssm_state_len(&nw->ssm1));
    st->sconv = fbuf(sconv_floats(nw, cfg->dim));
    st->x = fbuf(R * cfg->dim);
    st->xn = fbuf(R * cfg->dim);
    st->tmp = fbuf(R * cfg->dim);
    st->q = fbuf(R * qd);
    st->kb = fbuf(R * kvd);
    st->vb = fbuf(R * kvd);
    st->ao = fbuf(R * qd);
    if (!st->k || !st->v || !st->conv || !st->ssm || !st->conv1 || !st->ssm1 || !st->sconv ||
        !st->x || !st->xn ||
        !st->tmp || !st->q || !st->kb || !st->vb || !st->ao) {
        nemotron_h_state_free(st);
        return TN_ERR_OOM;
    }
    *out = st;
    return TN_OK;
}

/* ── runs of rows ────────────────────────────────────────────────────── */


/* A call's [rows][...] scratch: a one-sequence call uses its state's,
 * a call over several sequences per-thread buffers. */
typedef struct {
    float *xn, *tmp, *q, *kb, *vb, *ao;
    int   *row_run;            /* [n_rows]: each row's run; NULL: all run 0 */
    Mamba2Run *m2;             /* [n_runs] */
    Mamba1Run *m1;             /* [n_runs]: Jamba's Mamba-1 runs */
} NemoScratch;

/* ── attention (no rotary embedding) ─────────────────────────────────── */

typedef struct {
    const NemotronHWeights *nw;
    const NemoRun *runs;
    const NemoScratch *sc;
    size_t layer;              /* the attention layer's slot (NemoLayer.attn_index) */
} AttnArgs;

/* Scores computed per tile of positions, with an online softmax, so no
 * [rows][heads][context] score buffer is needed. */
#define NEMO_ATTN_TILE 256

/* Items are (row, head) pairs; each writes its own slice of the output. */
static void attn_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const AttnArgs *a = (const AttnArgs *)arg;
    const NemotronHWeights *nw = a->nw;
    const int nh = nw->n_heads, hd = nw->head_dim;
    const int kv_mul = nh / nw->n_kv_heads;
    const float scale = nw->attn_scale > 0.0f ? nw->attn_scale : 1.0f / sqrtf((float)hd);
    float sc[NEMO_ATTN_TILE];
    for (int it = start; it < end; it++) {
        const int r = it / nh, h = it % nh, kvh = h / kv_mul;
        const NemoRun *run = &a->runs[a->sc->row_run ? a->sc->row_run[r] : 0];
        const int ms = run->st->max_seq;
        const size_t layer_off = a->layer * (size_t)nw->n_kv_heads * (size_t)ms * (size_t)hd;
        const float *kc = run->st->k + layer_off, *vc = run->st->v + layer_off;
        const int n_ctx = run->pos + (r - run->r0) + 1;   /* causal: positions 0..its own */
        const float *q = a->sc->q + ((size_t)r * nh + h) * hd;
        const float *K = kc + (size_t)kvh * ms * hd, *V = vc + (size_t)kvh * ms * hd;
        float *o = a->sc->ao + ((size_t)r * nh + h) * hd;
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

/* ── Zamba2's adapters ────────────────────────────────────────────────── */

static TN_THREAD_LOCAL TnThreadBuf s_lora, s_lora_out;

/* y[r] += up (down x[r]) over n_rows rows: x [n_rows][in], y
 * [n_rows][out], rank nw->lora_rank. */
static TernaryError lora_add(float *y, const float *x, int n_rows, int in, int out,
                             const NemoLora *A, int rank, ThreadPool *tp) {
    float *mid = (float *)tn_thread_buf(&s_lora, (size_t)n_rows * (size_t)rank * sizeof(float));
    float *add = (float *)tn_thread_buf(&s_lora_out, (size_t)n_rows * (size_t)out * sizeof(float));
    if (!mid || !add) return TN_ERR_OOM;
    tn_dense_matmul_dispatch_batch(mid, x, (const tn_i8 *)A->down, A->down_type, in, rank,
                                   n_rows, tp);
    tn_dense_matmul_dispatch_batch(add, mid, (const tn_i8 *)A->up, A->up_type, rank, out,
                                   n_rows, tp);
    const size_t n = (size_t)n_rows * (size_t)out;
    for (size_t i = 0; i < n; i++) y[i] += add[i];
    return TN_OK;
}

/* Attention over n_rows rows of xn ([n_rows][in], in = dim, or 2 dim for
 * Zamba2's shared block, whose adapters add into Q, K and V before the
 * rotation) into out ([n_rows][dim]). */
static TernaryError attn_rows(float *out, const float *xn, int n_rows, const NemoLayer *L,
                              const NemotronHWeights *nw, const NemoRun *runs, int n_runs,
                              const NemoScratch *sc, int in, ThreadPool *tp) {
    const int hd = nw->head_dim, qd = nw->n_heads * hd, kvd = nw->n_kv_heads * hd;
    const int dim = L->kind == NEMO_ZAMBA ? in / 2 : in;
    const NemoAttnLayer *A = &L->attn;
    tn_dense_matmul_dispatch_batch(sc->q, xn, (const tn_i8 *)A->wq, A->wq_type, in, qd, n_rows,
                                   tp);
    tn_dense_matmul_dispatch_batch(sc->kb, xn, (const tn_i8 *)A->wk, A->wk_type, in, kvd, n_rows,
                                   tp);
    tn_dense_matmul_dispatch_batch(sc->vb, xn, (const tn_i8 *)A->wv, A->wv_type, in, kvd, n_rows,
                                   tp);
    if (L->kind == NEMO_ZAMBA) {
        const NemoZamba *Z = &L->zamba;
        TernaryError e = lora_add(sc->q, xn, n_rows, in, qd, &Z->q, nw->lora_rank, tp);
        if (e == TN_OK) e = lora_add(sc->kb, xn, n_rows, in, kvd, &Z->k, nw->lora_rank, tp);
        if (e == TN_OK) e = lora_add(sc->vb, xn, n_rows, in, kvd, &Z->v, nw->lora_rank, tp);
        if (e != TN_OK) return e;
    }
    /* LFM2: each head's Q and K RMSNormed before the rotation. */
    for (int r = 0; A->q_norm && r < n_rows; r++) {
        for (int h = 0; h < nw->n_heads; h++) {
            float *qh = sc->q + (size_t)r * qd + (size_t)h * hd;
            tn_rmsnorm(qh, qh, A->q_norm, hd, nw->qk_norm_eps);
        }
        for (int h = 0; h < nw->n_kv_heads; h++) {
            float *kh = sc->kb + (size_t)r * kvd + (size_t)h * hd;
            tn_rmsnorm(kh, kh, A->k_norm, hd, nw->qk_norm_eps);
        }
    }
    /* Falcon-H1 and LFM2: NEOX RoPE on each row's Q and K at the row's
     * position. */
    for (int ri = 0; nw->rope_freq && ri < n_runs; ri++) {
        const NemoRun *R = &runs[ri];
        static const float corr[2] = { 0.0f, 0.0f };
        for (int r = R->r0; r < R->r0 + R->n; r++)
            apply_rope_ex(sc->q + (size_t)r * qd, sc->kb + (size_t)r * kvd, nw->rope_freq, hd,
                          R->pos + r - R->r0, nw->n_heads, nw->n_kv_heads, 1.0f, 0.0f, 1.0f,
                          corr, ROPE_LAYOUT_NEOX);
    }
    /* Every row's K/V into its own sequence's cache before any row reads. */
    for (int ri = 0; ri < n_runs; ri++) {
        const NemoRun *R = &runs[ri];
        const size_t ms = (size_t)R->st->max_seq;
        const size_t layer_off = (size_t)L->attn_index * nw->n_kv_heads * ms * hd;
        float *kc = R->st->k + layer_off, *vc = R->st->v + layer_off;
        for (int r = R->r0; r < R->r0 + R->n; r++)
            for (int h = 0; h < nw->n_kv_heads; h++) {
                const size_t dst = ((size_t)h * ms + (size_t)(R->pos + r - R->r0)) * hd;
                const size_t src = (size_t)r * kvd + (size_t)h * hd;
                memcpy(kc + dst, sc->kb + src, (size_t)hd * sizeof(float));
                memcpy(vc + dst, sc->vb + src, (size_t)hd * sizeof(float));
            }
    }
    AttnArgs aa = { nw, runs, sc, (size_t)L->attn_index };
    const int items = n_rows * nw->n_heads;
    if (tp) threadpool_dispatch(tp, attn_task, &aa, items);
    else    attn_task(&aa, 0, 0, items);
    tn_dense_matmul_dispatch_batch(out, sc->ao, (const tn_i8 *)A->wo, A->wo_type, qd, dim, n_rows,
                                   tp);
    return TN_OK;
}

/* ── LFM2's short convolution ────────────────────────────────────────── */

/* Scratch of shortconv_rows, [rows][3 dim] per thread. */
static TN_THREAD_LOCAL TnThreadBuf s_sconv_bcx;

/*
 * out[r] = out_proj(c * conv(b * x)) for row r of xn ([n_rows][dim],
 * normed), [b | c | x] = in_proj xn (llama.cpp build_lfm_shortconv). The
 * conv is causal and depthwise: channel i of a row sums taps 0 .. K-2 over
 * the K-1 previous b * x values (its run's state, then the run's own
 * earlier rows) and tap K-1 over the row's own, K = nw->conv_len. Each run
 * advances its state. Returns TN_OK or TN_ERR_OOM.
 */
static TernaryError shortconv_rows(float *out, const float *xn, int n_rows, const NemoLayer *L,
                                   const NemotronHWeights *nw, const NemoRun *runs, int n_runs,
                                   int dim, ThreadPool *tp) {
    const NemoShortConv *C = &L->conv;
    const int K = nw->conv_len, d3 = 3 * dim;
    float *bcx = (float *)tn_thread_buf(&s_sconv_bcx,
                                        (size_t)n_rows * (size_t)d3 * sizeof(float));
    if (!bcx) return TN_ERR_OOM;
    tn_dense_matmul_dispatch_batch(bcx, xn, (const tn_i8 *)C->in_proj, C->in_type, dim, d3,
                                   n_rows, tp);
    /* Step 1: bx = b * x in the x third of each row, in place. */
    for (int r = 0; r < n_rows; r++) {
        float *row = bcx + (size_t)r * d3;
        for (int i = 0; i < dim; i++) row[2 * dim + i] *= row[i];
    }
    /* Step 2: per run, per channel, the conv over the state and the run's
     * rows, y = c * conv into the b third (free now), then the state keeps
     * the run's last K - 1 values of bx. */
    for (int ri = 0; ri < n_runs; ri++) {
        const NemoRun *R = &runs[ri];
        float *st = R->st->sconv + (size_t)L->ssm_index * (size_t)dim * (size_t)(K - 1);
        for (int i = 0; i < dim; i++) {
            float *si = st + (size_t)i * (size_t)(K - 1);
            const float *w = C->conv + (size_t)i * (size_t)K;
            for (int r = R->r0; r < R->r0 + R->n; r++) {
                float *row = bcx + (size_t)r * d3;
                const float u = row[2 * dim + i];
                float acc = w[K - 1] * u;
                for (int k = 0; k < K - 1; k++) acc += w[k] * si[k];
                for (int k = 0; k < K - 2; k++) si[k] = si[k + 1];
                if (K > 1) si[K - 2] = u;
                row[i] = row[dim + i] * acc;
            }
        }
    }
    /* Step 3: the out projection of y (each row's first third). */
    float *y = bcx;   /* compact the y thirds into [rows][dim] at the front */
    for (int r = 1; r < n_rows; r++)
        memmove(y + (size_t)r * dim, bcx + (size_t)r * d3, (size_t)dim * sizeof(float));
    tn_dense_matmul_dispatch_batch(out, y, (const tn_i8 *)C->out_proj, C->out_type, dim, dim,
                                   n_rows, tp);
    return TN_OK;
}

/* ── the stack ───────────────────────────────────────────────────────── */

/* Scratch of the Granite-4.0-H FFN, [rows][hidden] each, per thread. */
static TN_THREAD_LOCAL TnThreadBuf s_ffn_g, s_ffn_u;

/* x[r] += rs * down(SiLU(gate xn) * up xn), xn = RMSNorm(x[r]) * ffn_norm,
 * over n_rows rows of x ([n_rows][dim]); xn is scratch of the same shape. */
static TN_THREAD_LOCAL TnThreadBuf s_moe_lg, s_moe_pk, s_moe_jb;

/* LFM2-MoE's routed FFN on the normed rows xn into tmp (NemoFfn.router). */
static TernaryError routed_rows(float *tmp, const float *xn, int n_rows, int dim, const NemoFfn *F,
                                ThreadPool *tp) {
    const int ne = F->n_expert, k = F->top_k;
    float *lg = (float *)tn_thread_buf(&s_moe_lg, (size_t)n_rows * (size_t)ne * sizeof(float));
    int *pick = (int *)tn_thread_buf(&s_moe_pk, (size_t)n_rows * (size_t)k *
                                                (sizeof(int) + sizeof(float)));
    TnMoEExpertJob *jobs = (TnMoEExpertJob *)tn_thread_buf(&s_moe_jb,
                                                           (size_t)ne * sizeof(TnMoEExpertJob));
    if (!lg || !pick || !jobs) return TN_ERR_OOM;
    float *wgt = (float *)(pick + (size_t)n_rows * (size_t)k);
    tn_matmul_f32_batch(lg, xn, F->router, dim, ne, n_rows, tp);
    MoERouterOpts ro;
    memset(&ro, 0, sizeof(ro));
    ro.gating_func = MOE_GATING_SIGMOID;
    ro.norm_weights = 1;
    ro.weights_scale = F->w_scale;
    ro.sel_bias = F->sel_bias;
    for (int r = 0; r < n_rows; r++)
        moe_router_select(lg + (size_t)r * ne, pick + (size_t)r * k, wgt + (size_t)r * k, ne, k,
                          &ro);
    const size_t gu = (size_t)F->hidden * gguf_row_bytes((GGUFType)F->gate_type, (size_t)dim);
    const size_t dn = (size_t)dim * gguf_row_bytes((GGUFType)F->down_type, (size_t)F->hidden);
    for (int e = 0; e < ne; e++) {
        const TnMoEExpertJob j = { F->gate + (size_t)e * gu, F->up + (size_t)e * gu,
                                   F->down + (size_t)e * dn, F->gate_type, F->up_type,
                                   F->down_type, F->hidden, 0.0f, NULL, NULL, NULL };
        jobs[e] = j;
    }
    memset(tmp, 0, (size_t)n_rows * (size_t)dim * sizeof(float));
    const TnMoERows rows = { tmp, xn, (size_t)dim, (size_t)dim, n_rows, jobs, ne, pick, wgt, k };
    return moe_experts_forward_rows(&rows, dim, 0, tp) == 0 ? TN_OK : TN_ERR_OOM;
}

static TernaryError ffn_rows(float *x, float *xn, int n_rows, int dim, const NemoFfn *F,
                             float eps, float rs, float *tmp, ThreadPool *tp) {
    if (F->router) {
        for (int r = 0; r < n_rows; r++)
            tn_rmsnorm(xn + (size_t)r * dim, x + (size_t)r * dim, F->norm, dim, eps);
        TernaryError e = routed_rows(tmp, xn, n_rows, dim, F, tp);
        if (e != TN_OK) return e;
        const size_t n = (size_t)n_rows * (size_t)dim;
        for (size_t i = 0; i < n; i++) x[i] += rs * tmp[i];
        return TN_OK;
    }
    const size_t nh = (size_t)n_rows * (size_t)F->hidden;
    float *g = (float *)tn_thread_buf(&s_ffn_g, nh * sizeof(float));
    float *u = (float *)tn_thread_buf(&s_ffn_u, nh * sizeof(float));
    if (!g || !u) return TN_ERR_OOM;
    for (int r = 0; r < n_rows; r++)
        tn_rmsnorm(xn + (size_t)r * dim, x + (size_t)r * dim, F->norm, dim, eps);
    tn_dense_matmul_dispatch_batch(g, xn, (const tn_i8 *)F->gate, F->gate_type, dim, F->hidden,
                                   n_rows, tp);
    tn_dense_matmul_dispatch_batch(u, xn, (const tn_i8 *)F->up, F->up_type, dim, F->hidden,
                                   n_rows, tp);
    tn_silu(g, (int)nh);   /* rows * hidden: under 64 x the loader's width bound */
    tn_vec_mul(g, g, u, (int)nh);
    tn_dense_matmul_dispatch_batch(tmp, g, (const tn_i8 *)F->down, F->down_type, F->hidden, dim,
                                   n_rows, tp);
    const size_t n = (size_t)n_rows * (size_t)dim;
    for (size_t i = 0; i < n; i++) x[i] += rs * tmp[i];
    return TN_OK;
}

/* ── Zamba2's shared block ────────────────────────────────────────────── */

static TN_THREAD_LOCAL TnThreadBuf s_zh, s_zgu, s_zemb;

/* GELU with the exact erf (transformers' "gelu"), in place over n values. */
static void gelu_erf(float *v, size_t n) {
    for (size_t i = 0; i < n; i++) v[i] = 0.5f * v[i] * (1.0f + erff(v[i] * 0.70710678118654752f));
}

/* t[r] = the shared block's output for row r (NemoZamba), from x[r] and
 * emb[r] ([n_rows][dim] each), into sc->tmp. Uses sc->xn as scratch. */
static TernaryError zamba_block(const float *x, const float *emb, int n_rows, const NemoLayer *L,
                                const NemotronHWeights *nw, const NemoRun *runs, int n_runs,
                                const NemoScratch *sc, const Config *cfg, ThreadPool *tp) {
    const NemoZamba *Z = &L->zamba;
    const int dim = cfg->dim, hid = nw->zamba_hidden;
    const size_t rows = (size_t)n_rows;
    float *h = (float *)tn_thread_buf(&s_zh, rows * 2 * (size_t)dim * sizeof(float));
    float *gu = (float *)tn_thread_buf(&s_zgu, rows * 2 * (size_t)hid * sizeof(float));
    if (!h || !gu) return TN_ERR_OOM;
    /* Step 1: hn = RMSNorm(concat(x, e)) * in_norm, in place in h. */
    for (size_t r = 0; r < rows; r++) {
        float *hr = h + r * 2 * (size_t)dim;
        memcpy(hr, x + r * (size_t)dim, (size_t)dim * sizeof(float));
        memcpy(hr + dim, emb + r * (size_t)dim, (size_t)dim * sizeof(float));
        tn_rmsnorm(hr, hr, Z->in_norm, 2 * dim, cfg->rms_norm_eps);
    }
    /* Step 2: attention on the 2 dim rows, its output in tmp, then
     * an = RMSNorm(a) * ffn_norm into xn. */
    TernaryError e = attn_rows(sc->tmp, h, n_rows, L, nw, runs, n_runs, sc, 2 * dim, tp);
    if (e != TN_OK) return e;
    for (size_t r = 0; r < rows; r++)
        tn_rmsnorm(sc->xn + r * (size_t)dim, sc->tmp + r * (size_t)dim, Z->ffn_norm, dim,
                   cfg->rms_norm_eps);
    /* Step 3: [g | u] = Wgu an + lora(an), m = GELU(g) * u into the first
     * half of each row, then down m into h (as [rows][dim]), then the
     * layer's linear into tmp. */
    tn_dense_matmul_dispatch_batch(gu, sc->xn, (const tn_i8 *)Z->gate_up, Z->gate_up_type, dim,
                                   2 * hid, n_rows, tp);
    e = lora_add(gu, sc->xn, n_rows, dim, 2 * hid, &Z->gate_up_lora, nw->lora_rank, tp);
    if (e != TN_OK) return e;
    for (size_t r = 0; r < rows; r++) {
        float *g = gu + r * 2 * (size_t)hid;
        gelu_erf(g, (size_t)hid);
        tn_vec_mul(gu + r * (size_t)hid, g, g + hid, hid);
    }
    tn_dense_matmul_dispatch_batch(h, gu, (const tn_i8 *)Z->down, Z->down_type, hid, dim, n_rows,
                                   tp);
    tn_dense_matmul_dispatch_batch(sc->tmp, h, (const tn_i8 *)Z->linear, Z->linear_type, dim, dim,
                                   n_rows, tp);
    return TN_OK;
}

static void state_reset(const NemotronHWeights *nw, NemotronHState *st) {
    memset(st->conv, 0, (size_t)nw->n_ssm * (size_t)mamba2_conv_state_len(&nw->ssm) * sizeof(float));
    memset(st->ssm, 0, (size_t)nw->n_ssm * (size_t)mamba2_ssm_state_len(&nw->ssm) * sizeof(float));
    memset(st->conv1, 0, (size_t)nw->n_ssm1 * (size_t)mamba1_conv_state_len(&nw->ssm1) *
                         sizeof(float));
    memset(st->ssm1, 0, (size_t)nw->n_ssm1 * (size_t)mamba1_ssm_state_len(&nw->ssm1) *
                        sizeof(float));
    memset(st->sconv, 0, (size_t)sconv_floats(nw, st->dim) * sizeof(float));
    st->pos = 0;
}

/* The layers over n_rows rows of x in place, each run of rows on its own
 * sequence's state, which advances past the run. The callers checked the
 * runs (positions, room). */
static TernaryError stack_runs(float *x, int n_rows, const NemoRun *runs, int n_runs,
                               const NemoScratch *sc, const NemotronHWeights *nw,
                               const Config *cfg, ThreadPool *tp) {
    if (nw->ink) {
        TernaryError ie = inkling2_stack(x, n_rows, runs, n_runs, nw->ink, tp);
        if (ie != TN_OK) return ie;
        for (int ri = 0; ri < n_runs; ri++) runs[ri].st->pos = runs[ri].pos + runs[ri].n;
        return TN_OK;
    }
    const int dim = cfg->dim;
    const size_t row_n = (size_t)n_rows * (size_t)dim;
    const long long conv_len = mamba2_conv_state_len(&nw->ssm);
    const long long ssm_len = mamba2_ssm_state_len(&nw->ssm);
    /* Zamba2: the rows' embeddings, which every shared block reads. */
    float *emb = NULL;
    if (nw->zamba_hidden > 0) {
        emb = (float *)tn_thread_buf(&s_zemb, row_n * sizeof(float));
        if (!emb) return TN_ERR_OOM;
        memcpy(emb, x, row_n * sizeof(float));
    }
    for (int l = 0; l < nw->n_layers; l++) {
        const NemoLayer *L = &nw->layers[l];
        for (int r = 0; r < n_rows; r++)
            tn_rmsnorm(sc->xn + (size_t)r * dim, x + (size_t)r * dim, L->norm, dim,
                       cfg->rms_norm_eps);
        TernaryError e = TN_OK;
        if (L->kind == NEMO_ZAMBA) {
            /* Zamba2: the shared block's t, then xn = RMSNorm(x + t) for
             * the Mamba-2 mixer below; the residual stays x. */
            e = zamba_block(x, emb, n_rows, L, nw, runs, n_runs, sc, cfg, tp);
            for (size_t i = 0; e == TN_OK && i < row_n; i++) sc->xn[i] = x[i] + sc->tmp[i];
            for (int r = 0; e == TN_OK && r < n_rows; r++)
                tn_rmsnorm(sc->xn + (size_t)r * dim, sc->xn + (size_t)r * dim, L->norm, dim,
                           cfg->rms_norm_eps);
        }
        if (e != TN_OK) return e;
        if (L->kind == NEMO_MAMBA || L->kind == NEMO_ZAMBA) {
            for (int ri = 0; ri < n_runs; ri++) {
                NemotronHState *st = runs[ri].st;
                sc->m2[ri] = (Mamba2Run){ runs[ri].r0, runs[ri].n,
                                          st->conv + (size_t)L->ssm_index * (size_t)conv_len,
                                          st->ssm + (size_t)L->ssm_index * (size_t)ssm_len };
            }
            e = mamba2_forward_runs(sc->tmp, sc->xn, n_rows, dim, &L->mamba, &nw->ssm, sc->m2,
                                    n_runs, tp);
        } else if (L->kind == NEMO_MAMBA1) {
            /* Jamba: the Mamba-1 mixer. */
            Mamba1Run *m1 = sc->m1;
            const long long c1 = mamba1_conv_state_len(&nw->ssm1);
            const long long s1 = mamba1_ssm_state_len(&nw->ssm1);
            for (int ri = 0; ri < n_runs; ri++) {
                NemotronHState *st = runs[ri].st;
                m1[ri] = (Mamba1Run){ runs[ri].r0, runs[ri].n,
                                      st->conv1 + (size_t)L->ssm_index * (size_t)c1,
                                      st->ssm1 + (size_t)L->ssm_index * (size_t)s1 };
            }
            e = mamba1_forward_runs(sc->tmp, sc->xn, n_rows, dim, &L->mamba1, &nw->ssm1, m1,
                                    n_runs, tp);
        } else if (L->kind == NEMO_SHORTCONV) {
            e = shortconv_rows(sc->tmp, sc->xn, n_rows, L, nw, runs, n_runs, dim, tp);
        } else if (L->kind == NEMO_ATTN) {
            e = attn_rows(sc->tmp, sc->xn, n_rows, L, nw, runs, n_runs, sc, dim, tp);
        } else if (L->kind == NEMO_PARALLEL) {
            /* Falcon-H1: the Mamba-2 output into x first, then attention's
             * into tmp (added below): both read the same xn. */
            for (int ri = 0; ri < n_runs; ri++) {
                NemotronHState *st = runs[ri].st;
                sc->m2[ri] = (Mamba2Run){ runs[ri].r0, runs[ri].n,
                                          st->conv + (size_t)L->ssm_index * (size_t)conv_len,
                                          st->ssm + (size_t)L->ssm_index * (size_t)ssm_len };
            }
            e = mamba2_forward_runs(sc->tmp, sc->xn, n_rows, dim, &L->mamba, &nw->ssm, sc->m2,
                                    n_runs, tp);
            for (size_t i = 0; e == TN_OK && i < row_n; i++) x[i] += sc->tmp[i];
            if (e == TN_OK)
                e = attn_rows(sc->tmp, sc->xn, n_rows, L, nw, runs, n_runs, sc, dim, tp);
        } else {
            e = latent_moe_forward_rows(sc->tmp, sc->xn, n_rows, dim, &L->moe, tp);
        }
        if (e != TN_OK) return e;
        const float rs = nw->residual_scale > 0.0f ? nw->residual_scale : 1.0f;
        for (size_t i = 0; i < row_n; i++) x[i] += rs * sc->tmp[i];
        if (L->ffn.gate) {
            e = ffn_rows(x, sc->xn, n_rows, dim, &L->ffn, cfg->rms_norm_eps, rs, sc->tmp, tp);
            if (e != TN_OK) return e;
        }
    }
    for (int ri = 0; ri < n_runs; ri++) runs[ri].st->pos = runs[ri].pos + runs[ri].n;
    return TN_OK;
}

/* A run may start: positions within its state, starting at 0 or at the
 * next position the state holds (recurrent). 1 or 0. */
static int run_ok(const NemoRun *R) {
    const NemotronHState *st = R->st;
    return st && R->pos >= 0 && R->n > 0 && R->pos + R->n <= st->max_seq &&
           (R->pos == 0 || R->pos == st->pos);
}

TernaryError nemotron_h_forward_rows(float *x, int pos, int n_rows, const NemotronHWeights *nw,
                                     NemotronHState *st, const Config *cfg, ThreadPool *tp) {
    if (!x || !nw || !st || !cfg || n_rows <= 0 || n_rows > st->max_rows)
        return TN_ERR_INVALID_ARGS;
    const NemoRun run = { 0, n_rows, pos, st };
    if (!run_ok(&run)) return TN_ERR_INVALID_ARGS;
    if (pos == 0) state_reset(nw, st);
    Mamba2Run m2;
    Mamba1Run m1;
    const NemoScratch sc = { st->xn, st->tmp, st->q, st->kb, st->vb, st->ao, NULL, &m2,
                             &m1 };
    return stack_runs(x, n_rows, &run, 1, &sc, nw, cfg, tp);
}

/* Scratch of a call over several sequences, grown on the calling thread. */
static TN_THREAD_LOCAL TnThreadBuf s_multi_f, s_multi_i;

TernaryError nemotron_h_forward_multi(float *x, NemotronHState *const *states, const int *pos_arr,
                                      int n_rows, const NemotronHWeights *nw, const Config *cfg,
                                      ThreadPool *tp) {
    if (!x || !states || !pos_arr || !nw || !cfg || n_rows <= 0) return TN_ERR_INVALID_ARGS;
    /* Step 1: the runs, rows of one state together and in position order;
     * a state in two runs is refused (its second run would start where
     * the first left it only by luck). */
    const size_t qd = (size_t)nw->n_heads * nw->head_dim;
    const size_t kvd = (size_t)nw->n_kv_heads * nw->head_dim;
    const size_t per_row = 2 * (size_t)cfg->dim + 2 * qd + 2 * kvd;
    size_t fbytes, ibytes;
    if (tn_size_mul3((size_t)n_rows, per_row, sizeof(float), &fbytes) ||
        tn_size_mul3((size_t)n_rows,
                     sizeof(int) + sizeof(NemoRun) + sizeof(Mamba2Run) + sizeof(Mamba1Run), 1,
                     &ibytes))
        return TN_ERR_OOM;
    float *f = (float *)tn_thread_buf(&s_multi_f, fbytes);
    unsigned char *ib = (unsigned char *)tn_thread_buf(&s_multi_i, ibytes);
    if (!f || !ib) return TN_ERR_OOM;
    NemoRun *runs = (NemoRun *)ib;
    Mamba2Run *m2 = (Mamba2Run *)(runs + n_rows);
    Mamba1Run *m1 = (Mamba1Run *)(m2 + n_rows);
    int *row_run = (int *)(m1 + n_rows);
    int n_runs = 0;
    for (int r = 0; r < n_rows; r++) {
        NemoRun *last = n_runs ? &runs[n_runs - 1] : NULL;
        if (last && states[r] == last->st && pos_arr[r] == last->pos + last->n) {
            last->n++;
        } else {
            for (int i = 0; i < n_runs; i++)
                if (runs[i].st == states[r]) return TN_ERR_INVALID_ARGS;
            runs[n_runs++] = (NemoRun){ r, 1, pos_arr[r], states[r] };
        }
        row_run[r] = n_runs - 1;
    }
    for (int i = 0; i < n_runs; i++)
        if (!run_ok(&runs[i])) return TN_ERR_INVALID_ARGS;
    for (int i = 0; i < n_runs; i++)
        if (runs[i].pos == 0) state_reset(nw, runs[i].st);

    /* Step 2: the layers, every row at once. */
    const size_t n = (size_t)n_rows, d = (size_t)cfg->dim;
    const NemoScratch sc = { f, f + n * d, f + 2 * n * d, f + 2 * n * d + n * qd,
                             f + 2 * n * d + n * qd + n * kvd, f + 2 * n * d + n * qd + 2 * n * kvd,
                             row_run, m2, m1 };
    return stack_runs(x, n_rows, runs, n_runs, &sc, nw, cfg, tp);
}
