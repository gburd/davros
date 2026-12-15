/*
 * inkling2.c: Inkling 2's layers (GGUF arch inkling2_loop), 2026-12-15.
 * Design: include/transformer/inkling2.h.
 */

#include "transformer/inkling2.h"
#include "core/gguf_reader.h"
#include "core/weights.h"
#include "math/batched_matmul.h"
#include "math/simd_dispatch.h"
#include "memory/safe_alloc.h"
#include "memory/thread_buf.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/moe_experts.h"
#include "transformer/moe_router.h"
#include "transformer/nemotron_h.h"
#include <math.h>
#include <stdlib.h>
#include <string.h>

int inkling2_arch(const char *arch) {
    return arch && strcmp(arch, "inkling2_loop") == 0;
}

void inkling2_weights_free(InklingWeights *ink) {
    if (!ink) return;
    free(ink->layers);
    free(ink->slot_layer);
    free(ink->slot_full);
    free(ink);
}

/* Rows of a slot's KV in a state of max_seq positions: a sliding slot
 * keeps a ring of its window plus one wave of rows. */
static long long slot_rows(const InklingWeights *ink, int slot, int max_seq) {
    if (!ink->layers[ink->slot_layer[slot]].swa) return max_seq;
    const long long ring = (long long)ink->n_swa + INK_RING_MARGIN;
    return ring < max_seq ? ring : max_seq;
}

/* A slot's first KV row: the full slots first, then the sliding ones. */
static long long slot_kv_row(const InklingWeights *ink, int slot, int max_seq) {
    if (!ink->layers[ink->slot_layer[slot]].swa) return (long long)ink->slot_full[slot] * max_seq;
    const long long n_swa_before = (long long)(slot - ink->slot_full[slot]);
    return (long long)ink->n_full * max_seq + n_swa_before * slot_rows(ink, slot, max_seq);
}

long long inkling2_kv_floats(const InklingWeights *ink, int max_seq) {
    long long rows = 0;
    for (int s = 0; s < ink->n_slots; s++) rows += slot_rows(ink, s, max_seq);
    return rows * ink->kv_max;
}

long long inkling2_conv_floats(const InklingWeights *ink) {
    return (long long)ink->n_slots * ink->conv_ch * (ink->l_cache - 1);
}

/* ── the call's scratch ────────────────────────────────────────────── */

/* Per-call buffers, [rows][...] each, from one per-thread allocation.
 * The block lists keep each state RMS-normed (the mixes read only that). */
typedef struct {
    float *in[3];        /* the attention inputs (Q, K, V), [rows][dim] */
    float *q, *k, *v;    /* [rows][heads * hd], [rows][kv_max] x 2 */
    float *r, *sink;     /* [rows][heads][n_rel], [rows][heads] */
    float *gate, *ao;    /* [rows][heads * hd] */
    float *kc, *vc;      /* dynamic conv taps [rows][kv_heads][l_cache] */
    float *tmp, *norm;   /* [rows][dim] */
    float *blocks;       /* [max_blocks][rows][dim], normed block states */
    float *bank;         /* [max_blocks][rows][dim], the previous pass's bank */
    float *pre_blocks;   /* [max_blocks][rows][dim], the prelude's list */
    float *prelude;      /* [rows][dim], the prelude's output */
    float *bank_out;     /* [rows][dim], the previous pass's output */
    float *msg;          /* [INK_CTRL_N][rows][dim] */
    float *ctl;          /* [rows][2 dim], then [rows][rank] x 3 */
    float *tau;          /* [rows] */
    float *logits, *wgt; /* [rows][n_expert], [rows][top_k] */
    int *pick;           /* [rows][top_k] */
    TnMoEExpertJob *jobs;   /* [n_expert] */
    int max_blocks, qd;
} InkScratch;

static TN_THREAD_LOCAL TnThreadBuf s_ink;

static TernaryError scratch_get(InkScratch *S, const InklingWeights *ink, int n) {
    const size_t d = (size_t)ink->dim, R = (size_t)n, hd = (size_t)ink->head_dim;
    size_t nh = 0;
    for (int l = 0; l < ink->n_phys; l++)
        if ((size_t)ink->layers[l].n_heads > nh) nh = (size_t)ink->layers[l].n_heads;
    const size_t qd = nh * hd, kv = (size_t)ink->kv_max, kvh = kv / hd;
    const size_t mb = (size_t)(ink->n_phys / ink->block + 2);
    const size_t rank = (size_t)(ink->gate_rank > 0 ? ink->gate_rank : 1);
    const size_t K = (size_t)ink->l_cache;
    const size_t per_row = 3 * d + 3 * qd + 2 * kv + nh * (size_t)ink->n_rel + nh +
                           2 * kvh * K + 2 * d + 3 * mb * d + 2 * d + INK_CTRL_N * d +
                           2 * d + 3 * rank + 1 + (size_t)ink->n_expert + (size_t)ink->top_k;
    size_t fl, ib;
    if (tn_size_mul3(R, per_row, sizeof(float), &fl) ||
        tn_size_mul3(R, (size_t)ink->top_k, sizeof(int), &ib))
        return TN_ERR_OOM;
    const size_t jb = (size_t)ink->n_expert * sizeof(TnMoEExpertJob);
    unsigned char *base = (unsigned char *)tn_thread_buf(&s_ink, fl + ib + jb + 64);
    if (!base) return TN_ERR_OOM;
    float *f = (float *)base;
#define TAKE(p, cnt) (S->p = f, f += (cnt))
    for (int j = 0; j < 3; j++) TAKE(in[j], R * d);
    TAKE(q, R * qd); TAKE(k, R * kv); TAKE(v, R * kv);
    TAKE(r, R * nh * (size_t)ink->n_rel); TAKE(sink, R * nh);
    TAKE(gate, R * qd); TAKE(ao, R * qd);
    TAKE(kc, R * kvh * K); TAKE(vc, R * kvh * K);
    TAKE(tmp, R * d); TAKE(norm, R * d);
    TAKE(blocks, mb * R * d); TAKE(bank, mb * R * d); TAKE(pre_blocks, mb * R * d);
    TAKE(prelude, R * d); TAKE(bank_out, R * d); TAKE(msg, INK_CTRL_N * R * d);
    TAKE(ctl, R * (2 * d + 3 * rank)); TAKE(tau, R);
    TAKE(logits, R * (size_t)ink->n_expert); TAKE(wgt, R * (size_t)ink->top_k);
#undef TAKE
    S->pick = (int *)f;
    S->jobs = (TnMoEExpertJob *)(((uintptr_t)(S->pick + R * (size_t)ink->top_k) + 15) &
                                 ~(uintptr_t)15);
    S->max_blocks = (int)mb;
    S->qd = (int)qd;
    return TN_OK;
}

/* ── small kernels ─────────────────────────────────────────────────── */

/* RMSNorm without a gain (llama.cpp ggml_rms_norm). */
static void rms_plain(float *out, const float *x, int n, float eps) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float sc = 1.0f / sqrtf((float)(ss / n) + eps);
    for (int i = 0; i < n; i++) out[i] = x[i] * sc;
}

/* x * min(1, t / |x|) after an optional per-channel gain (llama.cpp
 * inkling2 clip: t x / max(|x|, t)). */
static void clip_l2(float *x, const float *gain, int n, float t) {
    if (gain)
        for (int i = 0; i < n; i++) x[i] *= gain[i];
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float nrm = sqrtf((float)ss);
    const float sc = t / (nrm > t ? nrm : t);
    for (int i = 0; i < n; i++) x[i] *= sc;
}

static float sigm(float x) { return 1.0f / (1.0f + expf(-x)); }

/* ── depth mixing ──────────────────────────────────────────────────── */

/* A block list: nb normed states of rows rows each. */
typedef struct {
    float *b;            /* [cap][rows][dim] */
    int nb, rows, dim;
} InkBlocks;

static const float *block_row(const InkBlocks *B, int j, int r) {
    return B->b + ((size_t)j * (size_t)B->rows + (size_t)r) * (size_t)B->dim;
}

static void blocks_push(InkBlocks *B, const float *x) {
    float *dst = B->b + (size_t)B->nb * (size_t)B->rows * (size_t)B->dim;
    for (int r = 0; r < B->rows; r++)
        rms_plain(dst + (size_t)r * B->dim, x + (size_t)r * B->dim, B->dim, 1e-6f);
    B->nb++;
}

/* out[q] ([rows][dim]) = the mix of B's states and the normed rows of cur
 * against query q of n_q ([n_q][dim]); norm [rows][dim] is scratch. One
 * row a pool item. */
typedef struct {
    float *const *out;
    const InkBlocks *B;
    const float *cur, *query;
    int n_q;
    float *norm;
} InkMix;

static void mix_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const InkMix *m = (const InkMix *)arg;
    const InkBlocks *B = m->B;
    const int dim = B->dim;
    const float inv = 1.0f / sqrtf((float)dim);
    for (int r = start; r < end; r++) {
        float *cn = m->norm + (size_t)r * dim;
        rms_plain(cn, m->cur + (size_t)r * dim, dim, 1e-6f);
        for (int qi = 0; qi < m->n_q; qi++) {
            const float *qv = m->query + (size_t)qi * dim;
            float sc[INK_MAX_SLOTS + 1], mx = -INFINITY, sum = 0.0f;
            for (int j = 0; j <= B->nb; j++) {
                const float *st = j < B->nb ? block_row(B, j, r) : cn;
                sc[j] = tn_vec_dot(st, qv, dim) * inv;
                if (sc[j] > mx) mx = sc[j];
            }
            for (int j = 0; j <= B->nb; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
            float *o = m->out[qi] + (size_t)r * dim;
            memset(o, 0, (size_t)dim * sizeof(float));
            for (int j = 0; j <= B->nb; j++)
                tn_vec_saxpy(o, sc[j] / sum, j < B->nb ? block_row(B, j, r) : cn, dim);
        }
    }
}

static void mix_rows(float *const *out, const InkBlocks *B, const float *cur, const float *query,
                     int n_q, float *norm, ThreadPool *tp) {
    InkMix m = { out, B, cur, query, n_q, norm };
    if (tp && B->rows > 1) threadpool_dispatch(tp, mix_task, &m, B->rows);
    else                   mix_task(&m, 0, 0, B->rows);
}

/* ── short convolutions ────────────────────────────────────────────── */

/*
 * The causal short conv with a residual over channels [0, ch) of x
 * ([rows][ch], in place): with in = the K - 1 earlier values (the run's
 * history, then its own earlier rows) and the row's own last, channel i
 * becomes (x + sum_k w[i][k] in[k] + sum_lag tap[lag] in[K - 1 - lag]) /
 * norm, taps ([rows][n_heads][K]) the dynamic taps of channel i's head or
 * NULL. The history of each run, hist_off floats into its state's sconv
 * ([ch][K - 1]), advances past the run. One channel a pool item.
 */
typedef struct {
    float *x;
    int ch, n_heads, n_runs, K;
    const float *w, *taps;
    const NemoRun *runs;
    long long hist_off;
    float norm;
} InkConv;

static void conv_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const InkConv *c = (const InkConv *)arg;
    const int K = c->K, ch = c->ch, per_head = c->taps ? ch / c->n_heads : 1;
    for (int ri = 0; ri < c->n_runs; ri++) {
        const NemoRun *R = &c->runs[ri];
        float *hist = R->st->sconv + c->hist_off;
        for (int i = start; i < end; i++) {
            float win[INK_MAX_CONV];
            float *hi = hist + (size_t)i * (size_t)(K - 1);
            memcpy(win, hi, (size_t)(K - 1) * sizeof(float));
            const float *wi = c->w + (size_t)i * (size_t)K;
            for (int r = R->r0; r < R->r0 + R->n; r++) {
                float *xr = c->x + (size_t)r * ch;
                win[K - 1] = xr[i];
                float acc = 0.0f;
                for (int k = 0; k < K; k++) acc += wi[k] * win[k];
                if (c->taps) {
                    const float *tp = c->taps + ((size_t)r * c->n_heads + i / per_head) * (size_t)K;
                    for (int lag = 0; lag < K; lag++) acc += tp[lag] * win[K - 1 - lag];
                }
                xr[i] = (win[K - 1] + acc) / c->norm;
                memmove(win, win + 1, (size_t)(K - 1) * sizeof(float));
            }
            memcpy(hi, win, (size_t)(K - 1) * sizeof(float));
        }
    }
}

static void conv_rows(float *x, int ch, const float *w, const float *taps, int n_heads,
                      const NemoRun *runs, int n_runs, long long hist_off, int K, float norm,
                      ThreadPool *tp) {
    InkConv c = { x, ch, n_heads, n_runs, K, w, taps, runs, hist_off, norm };
    if (tp) threadpool_dispatch(tp, conv_task, &c, ch);
    else    conv_task(&c, 0, 0, ch);
}

/* ── attention ─────────────────────────────────────────────────────── */

typedef struct {
    const InklingWeights *ink;
    const InkLayer *L;
    const NemoRun *runs;
    const int *row_run;
    const InkScratch *S;
    int slot, n_heads, kv_mul;
} InkAttn;

/* A slot's KV of one state: its first row and its rows (a ring when that
 * is fewer than the state's positions). */
static void slot_kv(const InklingWeights *ink, int slot, const NemotronHState *st,
                    float **k, float **v, long long *rows) {
    const long long r0 = slot_kv_row(ink, slot, st->max_seq);
    *k = st->k + (size_t)r0 * (size_t)ink->kv_max;
    *v = st->v + (size_t)r0 * (size_t)ink->kv_max;
    *rows = slot_rows(ink, slot, st->max_seq);
}

/* One (row, head) pair an item: the softmax over the visible keys of
 * q.k / sqrt(hd) + bias[d] . r - sink, with a sink of logit 0. */
static void attn_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const InkAttn *a = (const InkAttn *)arg;
    const InklingWeights *ink = a->ink;
    const InkLayer *L = a->L;
    const int hd = ink->head_dim, nr = ink->n_rel, kvm = ink->kv_max;
    const float scale = 1.0f / sqrtf((float)hd);
    for (int it = start; it < end; it++) {
        const int row = it / a->n_heads, h = it % a->n_heads, kvh = h / a->kv_mul;
        const NemoRun *R = &a->runs[a->row_run[row]];
        const int pos = R->pos + (row - R->r0);
        float *K, *V;
        long long ring;
        slot_kv(ink, a->slot, R->st, &K, &V, &ring);
        const float *q = a->S->q + ((size_t)row * a->n_heads + h) * hd;
        const float *rr = a->S->r + ((size_t)row * a->n_heads + h) * nr;
        const float sink = a->S->sink[(size_t)row * a->n_heads + h];
        float *o = a->S->ao + ((size_t)row * a->n_heads + h) * hd;
        const int lo = L->swa && pos - ink->n_swa + 1 > 0 ? pos - ink->n_swa + 1 : 0;
        /* The zero-logit sink is in the sum from the start. */
        float m = 0.0f, l = 1.0f;
        memset(o, 0, (size_t)hd * sizeof(float));
        for (int p = lo; p <= pos; p++) {
            const size_t rp = (size_t)(p % ring);
            const int d = pos - p;
            float s = tn_vec_dot(q, K + rp * kvm + (size_t)kvh * hd, hd) * scale - sink;
            if (d < L->extent) s += tn_vec_dot(L->rel_bias + (size_t)d * nr, rr, nr);
            if (s > m) {
                const float c = expf(m - s);
                l *= c;
                tn_vec_scale(o, c, hd);
                m = s;
            }
            const float e = expf(s - m);
            l += e;
            tn_vec_saxpy(o, e, V + rp * kvm + (size_t)kvh * hd, hd);
        }
        tn_vec_scale(o, 1.0f / l, hd);
    }
}

/* The projections of one layer's attention inputs: q, k, v, r, sink and
 * gate rows, and on full layers the dynamic conv taps. */
static void attn_project(const InkScratch *S, const InkLayer *L, const InklingWeights *ink, int n,
                         ThreadPool *tp) {
    const int dim = ink->dim, hd = ink->head_dim;
    const int qd = L->n_heads * hd, kvd = L->n_kv_heads * hd, K = ink->l_cache;
    tn_dense_matmul_dispatch_batch(S->q, S->in[0], (const tn_i8 *)L->wq, L->wq_type, dim, qd, n,
                                   tp);
    tn_dense_matmul_dispatch_batch(S->k, S->in[1], (const tn_i8 *)L->wk, L->wk_type, dim, kvd, n,
                                   tp);
    tn_dense_matmul_dispatch_batch(S->v, S->in[2], (const tn_i8 *)L->wv, L->wv_type, dim, kvd, n,
                                   tp);
    tn_dense_matmul_dispatch_batch(S->r, S->in[0], (const tn_i8 *)L->wrel, L->wrel_type, dim,
                                   L->n_heads * ink->n_rel, n, tp);
    tn_dense_matmul_dispatch_batch(S->sink, S->in[0], (const tn_i8 *)L->wsink, L->wsink_type, dim,
                                   L->n_heads, n, tp);
    tn_dense_matmul_dispatch_batch(S->gate, S->in[0], (const tn_i8 *)L->wgate, L->wgate_type, dim,
                                   qd, n, tp);
    if (!L->swa) {
        tn_dense_matmul_dispatch_batch(S->kc, S->in[1], (const tn_i8 *)L->wkc, L->wkc_type, dim,
                                       L->n_kv_heads * K, n, tp);
        tn_dense_matmul_dispatch_batch(S->vc, S->in[2], (const tn_i8 *)L->wvc, L->wvc_type, dim,
                                       L->n_kv_heads * K, n, tp);
    }
}

/* Clips, norms and the log-scaled positions on the projected rows. */
static void attn_shape(const InkScratch *S, const InkLayer *L, const InklingWeights *ink, int n) {
    const int hd = ink->head_dim, nr = ink->n_rel;
    for (int r = 0; r < n; r++) {
        for (int h = 0; h < L->n_heads; h++) {
            float *q = S->q + ((size_t)r * L->n_heads + h) * hd;
            float *rr = S->r + ((size_t)r * L->n_heads + h) * nr;
            clip_l2(q, L->q_clip + (size_t)h * hd, hd, ink->qk_clip);
            clip_l2(rr, L->rel_clip + (size_t)h * nr, nr, ink->rel_clip);
            if (!L->swa) {
                tn_vec_scale(q, S->tau[r], hd);
                tn_vec_scale(rr, S->tau[r], nr);
            }
        }
        for (int h = 0; h < L->n_kv_heads; h++) {
            float *k = S->k + ((size_t)r * L->n_kv_heads + h) * hd;
            float *v = S->v + ((size_t)r * L->n_kv_heads + h) * hd;
            clip_l2(k, NULL, hd, ink->qk_clip);
            rms_plain(v, v, hd, ink->eps);
        }
    }
}

/* The heads' output times sigmoid(gate), items [start, end). */
typedef struct {
    float *ao;
    const float *gate;
} InkGate;

static void gate_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const InkGate *g = (const InkGate *)arg;
    for (int i = start; i < end; i++) g->ao[i] *= sigm(g->gate[i]);
}

/* The attention of layer L at slot over the rows of S->in, into out
 * ([rows][dim], before the residual). */
static void attn_rows(float *out, const InkScratch *S, const InkLayer *L, int slot,
                      const InklingWeights *ink, const NemoRun *runs, int n_runs,
                      const int *row_run, int n, ThreadPool *tp) {
    const int dim = ink->dim, hd = ink->head_dim, K = ink->l_cache;
    const int qd = L->n_heads * hd, kvd = L->n_kv_heads * hd;
    const long long hist = (long long)slot * ink->conv_ch * (K - 1);
    attn_project(S, L, ink, n, tp);
    const float nk = sqrtf((float)((L->swa ? 1 : 2) * K + 1));
    conv_rows(S->k, kvd, L->k_conv, L->swa ? NULL : S->kc, L->n_kv_heads, runs, n_runs, hist, K,
              nk, tp);
    conv_rows(S->v, kvd, L->v_conv, L->swa ? NULL : S->vc, L->n_kv_heads, runs, n_runs,
              hist + (long long)ink->kv_max * (K - 1), K, nk, tp);
    attn_shape(S, L, ink, n);
    /* Every row's K and V into its state's slot before any row reads. */
    for (int r = 0; r < n; r++) {
        const NemoRun *R = &runs[row_run[r]];
        float *Kc, *Vc;
        long long ring;
        slot_kv(ink, slot, R->st, &Kc, &Vc, &ring);
        const size_t at = (size_t)((R->pos + (r - R->r0)) % ring) * (size_t)ink->kv_max;
        memcpy(Kc + at, S->k + (size_t)r * kvd, (size_t)kvd * sizeof(float));
        memcpy(Vc + at, S->v + (size_t)r * kvd, (size_t)kvd * sizeof(float));
    }
    InkAttn aa = { ink, L, runs, row_run, S, slot, L->n_heads, L->n_heads / L->n_kv_heads };
    const int items = n * L->n_heads;
    if (tp) threadpool_dispatch(tp, attn_task, &aa, items);
    else    attn_task(&aa, 0, 0, items);
    InkGate ga = { S->ao, S->gate };
    if (tp && n > 1) threadpool_dispatch_chunked(tp, gate_task, &ga, n * qd, 0);
    else             gate_task(&ga, 0, 0, n * qd);
    tn_dense_matmul_dispatch_batch(out, S->ao, (const tn_i8 *)L->wo, L->wo_type, qd, dim, n, tp);
    conv_rows(out, dim, L->attn_conv, NULL, 1, runs, n_runs,
              hist + 2LL * ink->kv_max * (K - 1), K, sqrtf((float)(K + 1)), tp);
}

/* ── routed experts ────────────────────────────────────────────────── */

static size_t exp_row_bytes(int type, int n) { return gguf_row_bytes((GGUFType)type, (size_t)n); }

/* The MoE of layer L over the normed rows xn into out ([rows][dim]). */
static TernaryError moe_rows(float *out, const float *xn, const InkScratch *S, const InkLayer *L,
                             const InklingWeights *ink, int n, ThreadPool *tp) {
    const int dim = ink->dim, ne = ink->n_expert, k = ink->top_k, ff = L->ff;
    tn_matmul_f32_batch(S->logits, xn, L->router, dim, ne, n, tp);
    MoERouterOpts ro;
    memset(&ro, 0, sizeof(ro));
    ro.gating_func = MOE_GATING_SIGMOID;
    ro.sel_bias = L->sel_bias;
    for (int r = 0; r < n; r++) {
        float *wr = S->wgt + (size_t)r * k;
        moe_router_select(S->logits + (size_t)r * ne, S->pick + (size_t)r * k, wr, ne, k, &ro);
        /* llama.cpp: weights / (sum + 1e-20) * expert_weights_scale. */
        float sum = 0.0f;
        for (int i = 0; i < k; i++) sum += wr[i];
        for (int i = 0; i < k; i++) wr[i] = wr[i] / (sum + 1e-20f) * ink->w_scale;
    }
    const size_t gu_row = exp_row_bytes(L->gate_up_type, dim);
    const size_t dn_stride = (size_t)dim * exp_row_bytes(L->down_type, ff);
    for (int e = 0; e < ne; e++) {
        const uint8_t *gu = L->gate_up + (size_t)e * 2 * (size_t)ff * gu_row;
        const TnMoEExpertJob j = { gu, gu + (size_t)ff * gu_row, L->down + (size_t)e * dn_stride,
                                   L->gate_up_type, L->gate_up_type, L->down_type, ff, 0.0f,
                                   NULL, NULL, NULL };
        S->jobs[e] = j;
    }
    memset(out, 0, (size_t)n * dim * sizeof(float));
    const TnMoERows rows = { out, xn, (size_t)dim, (size_t)dim, n, S->jobs, ne, S->pick, S->wgt,
                             k };
    return moe_experts_forward_rows_situ(&rows, dim, ink->situ_beta, ink->situ_lbeta, tp) == 0
               ? TN_OK : TN_ERR_OOM;
}

/* ── loop controllers ──────────────────────────────────────────────── */

/* The controller's update over items [start, end) of the call's rows:
 * x -= tanh(forget) x, x += tanh(gain) m. */
typedef struct {
    float *x;
    const float *m, *gain, *forget;
} InkCtrlApply;

static void ctrl_apply_task(void *arg, int thread_id, int start, int end) {
    (void)thread_id;
    const InkCtrlApply *a = (const InkCtrlApply *)arg;
    for (int i = start; i < end; i++)
        a->x[i] = a->x[i] - tanhf(a->forget[i]) * a->x[i] + tanhf(a->gain[i]) * a->m[i];
}

/* x (rows [n][dim], in place) += tanh(gain g) m - tanh(forget g) x, with
 * g = down [rms(x); rms(m)] of rank values (llama.cpp inkling2 control).
 * S->tmp and S->norm are its scratch. */
static void control_rows(float *x, const float *m, const InkCtrl *C, const InkScratch *S,
                         const InklingWeights *ink, int n, ThreadPool *tp) {
    const int dim = ink->dim, rk = ink->gate_rank;
    float *cat = S->ctl, *g = cat + (size_t)n * 2 * dim;
    for (int r = 0; r < n; r++) {
        rms_plain(cat + (size_t)r * 2 * dim, x + (size_t)r * dim, dim, 1e-6f);
        rms_plain(cat + (size_t)r * 2 * dim + dim, m + (size_t)r * dim, dim, 1e-6f);
    }
    tn_matmul_f32_batch(g, cat, C->down, 2 * dim, rk, n, tp);
    tn_matmul_f32_batch(S->tmp, g, C->gain, rk, dim, n, tp);
    tn_matmul_f32_batch(S->norm, g, C->forget, rk, dim, n, tp);
    InkCtrlApply a = { x, m, S->tmp, S->norm };
    if (tp && n > 1) threadpool_dispatch_chunked(tp, ctrl_apply_task, &a, n * dim, 0);
    else             ctrl_apply_task(&a, 0, 0, n * dim);
}

/* ── one layer visit ───────────────────────────────────────────────── */

typedef struct {
    const NemoRun *runs;
    const int *row_run;
    int n_runs, n;
    const InkBlocks *bank;   /* the previous pass's bank, or NULL */
    const float *bank_out;   /* its output rows */
} InkCall;

/* The messages of a looped layer: the mix of the bank and the previous
 * pass's output against its four message queries. */
static void messages(const InkScratch *S, const InkLayer *L, const InkCall *C,
                     const InklingWeights *ink, ThreadPool *tp) {
    float *out[INK_CTRL_N];
    for (int c = 0; c < INK_CTRL_N; c++) out[c] = S->msg + (size_t)c * C->n * ink->dim;
    mix_rows(out, C->bank, C->bank_out, L->msg_query, INK_CTRL_N, S->norm, tp);
}

static TernaryError layer_visit(float *x, InkBlocks *B, int ip, int slot, const InkScratch *S,
                                const InkCall *C, const InklingWeights *ink, ThreadPool *tp) {
    const InkLayer *L = &ink->layers[ip];
    const int dim = ink->dim, n = C->n;
    const size_t nd = (size_t)n * dim;
    /* Step 1: the attention inputs: a mix (one query or three), then the
     * loop's Q, K and V messages, then the norms. */
    float *in[3] = { S->in[0], S->in[1], S->in[2] };
    if (L->attn_res_q) {
        float *outs[3] = { in[0], in[1], in[2] };
        mix_rows(outs, B, x, L->attn_res_q, L->swa ? 1 : 3, S->norm, tp);
        if (L->swa) { memcpy(in[1], in[0], nd * 4); memcpy(in[2], in[0], nd * 4); }
    } else {
        for (int j = 0; j < 3; j++) memcpy(in[j], x, nd * sizeof(float));
    }
    const int looped = C->bank != NULL;
    if (looped) {
        messages(S, L, C, ink, tp);
        for (int j = 0; j < 3; j++)
            control_rows(in[j], S->msg + (size_t)j * nd, &L->ctrl[j], S, ink, n, tp);
    }
    for (int r = 0; r < n; r++) {
        for (int j = 0; j < 3; j++) {
            const float *g = L->swa ? L->attn_norm : j == 0 ? L->q_norm : j == 1 ? L->k_norm
                                                                                 : L->v_norm;
            float *row = in[j] + (size_t)r * dim;
            if (L->swa && !looped && j > 0) {
                memcpy(row, in[0] + (size_t)r * dim, dim * 4);
                continue;
            }
            tn_rmsnorm(row, row, g, dim, ink->eps);
        }
    }
    /* Step 2: attention; the first layer of a block restarts the stream. */
    attn_rows(S->tmp, S, L, slot, ink, C->runs, C->n_runs, C->row_run, n, tp);
    if (ip % ink->block == 0) {
        blocks_push(B, x);
        memcpy(x, S->tmp, nd * sizeof(float));
    } else {
        for (size_t i = 0; i < nd; i++) x[i] += S->tmp[i];
    }
    /* Step 3: the MoE on the mix, the FFN message, the norm; its conv. */
    float *mo[1] = { S->in[0] };
    mix_rows(mo, B, x, L->ffn_res_q, 1, S->norm, tp);
    if (looped) control_rows(S->in[0], S->msg + (size_t)INK_CTRL_FFN * nd, &L->ctrl[INK_CTRL_FFN],
                             S, ink, n, tp);
    for (int r = 0; r < n; r++)
        tn_rmsnorm(S->in[0] + (size_t)r * dim, S->in[0] + (size_t)r * dim, L->ffn_norm, dim,
                   ink->eps);
    TernaryError e = moe_rows(S->tmp, S->in[0], S, L, ink, n, tp);
    if (e != TN_OK) return e;
    const int K = ink->l_cache;
    const long long hist = (long long)slot * ink->conv_ch * (K - 1) +
                           (2LL * ink->kv_max + dim) * (K - 1);
    conv_rows(S->tmp, dim, L->ffn_conv, NULL, 1, C->runs, C->n_runs, hist, K, sqrtf((float)(K + 1)),
              tp);
    for (size_t i = 0; i < nd; i++) x[i] += S->tmp[i];
    return TN_OK;
}

/* ── the stack ─────────────────────────────────────────────────────── */

/* The stack over n rows whose runs each hold at most INK_RING_MARGIN rows
 * (the sliding rings keep their window plus that many). */
static TernaryError stack_wave(float *x, int n, const NemoRun *runs, int n_runs, const int *row_run,
                               const InklingWeights *ink, ThreadPool *tp) {
    InkScratch S;
    TernaryError e = scratch_get(&S, ink, n);
    if (e != TN_OK) return e;
    const int dim = ink->dim;
    const size_t nd = (size_t)n * dim;
    for (int r = 0; r < n; r++) {
        const NemoRun *R = &runs[row_run[r]];
        const float p = (float)(R->pos + (r - R->r0) + 1) / ink->tau_floor;
        S.tau[r] = 1.0f + ink->tau_alpha * logf(p > 1.0f ? p : 1.0f);
        tn_rmsnorm(x + (size_t)r * dim, x + (size_t)r * dim, ink->tok_norm, dim, ink->eps);
    }
    InkBlocks B = { S.blocks, 0, n, dim };
    InkBlocks bank = { S.bank, 0, n, dim };
    InkCall C = { runs, row_run, n_runs, n, NULL, NULL };
    const int start = ink->loop_start, end = ink->loop_end;
    /* Step 1: the prelude. */
    for (int il = 0; il < start && e == TN_OK; il++)
        e = layer_visit(x, &B, il, il, &S, &C, ink, tp);
    /* Step 2: the passes over the core, each from the prelude's output and
     * block list; a later pass reads the previous one's bank: its blocks
     * after the first core block, and its output. */
    memcpy(S.prelude, x, nd * sizeof(float));
    const int pre_nb = B.nb;
    memcpy(S.pre_blocks, S.blocks, (size_t)pre_nb * nd * sizeof(float));
    for (int pass = 0; pass < ink->n_passes && e == TN_OK; pass++) {
        if (pass > 0) {
            bank.nb = B.nb - pre_nb - 1;
            memcpy(bank.b, B.b + (size_t)(pre_nb + 1) * nd, (size_t)bank.nb * nd * sizeof(float));
            memcpy(S.bank_out, x, nd * sizeof(float));
            memcpy(x, S.prelude, nd * sizeof(float));
            memcpy(B.b, S.pre_blocks, (size_t)pre_nb * nd * sizeof(float));
            B.nb = pre_nb;
            C.bank = &bank;
            C.bank_out = S.bank_out;
        }
        for (int ip = start; ip < end && e == TN_OK; ip++) {
            const int slot = pass == 0 ? ip
                                       : ink->n_phys + (pass - 1) * (end - start) + (ip - start);
            e = layer_visit(x, &B, ip, slot, &S, &C, ink, tp);
        }
    }
    /* Step 3: the coda, then the head's mix. */
    C.bank = NULL;
    for (int il = end; il < ink->n_phys && e == TN_OK; il++)
        e = layer_visit(x, &B, il, il, &S, &C, ink, tp);
    if (e != TN_OK) return e;
    float *out[1] = { S.tmp };
    mix_rows(out, &B, x, ink->res_query, 1, S.norm, tp);
    memcpy(x, S.tmp, nd * sizeof(float));
    return TN_OK;
}

static TN_THREAD_LOCAL TnThreadBuf s_wave;

TernaryError inkling2_stack(float *x, int n_rows, const NemoRun *runs, int n_runs,
                            const InklingWeights *ink, ThreadPool *tp) {
    if (!x || n_rows <= 0 || !runs || n_runs <= 0 || !ink) return TN_ERR_INVALID_ARGS;
    const int dim = ink->dim, W = INK_RING_MARGIN;
    int longest = 0;
    for (int i = 0; i < n_runs; i++)
        if (runs[i].n > longest) longest = runs[i].n;
    /* Step 1: the waves: rows [w W, (w + 1) W) of every run, gathered to the
     * front of a per-thread buffer (the whole call when every run fits). */
    size_t bytes;
    if (tn_size_mul3((size_t)n_rows, (size_t)dim, sizeof(float), &bytes)) return TN_ERR_OOM;
    const size_t ib = (size_t)n_rows * sizeof(int) + (size_t)n_runs * sizeof(NemoRun);
    unsigned char *buf = (unsigned char *)tn_thread_buf(&s_wave, bytes + ib + 16);
    if (!buf) return TN_ERR_OOM;
    float *xw = (float *)buf;
    int *row_run = (int *)(buf + bytes);
    NemoRun *wr = (NemoRun *)(((uintptr_t)(row_run + n_rows) + 15) & ~(uintptr_t)15);
    for (int w0 = 0; w0 < longest; w0 += W) {
        int n = 0, nr = 0;
        for (int i = 0; i < n_runs; i++) {
            if (runs[i].n <= w0) continue;
            const int take = runs[i].n - w0 < W ? runs[i].n - w0 : W;
            wr[nr] = (NemoRun){ n, take, runs[i].pos + w0, runs[i].st };
            for (int k = 0; k < take; k++) {
                memcpy(xw + (size_t)(n + k) * dim, x + (size_t)(runs[i].r0 + w0 + k) * dim,
                       (size_t)dim * sizeof(float));
                row_run[n + k] = nr;
            }
            n += take;
            nr++;
        }
        /* Step 2: the wave, then its rows back in place. */
        TernaryError e = stack_wave(xw, n, wr, nr, row_run, ink, tp);
        if (e != TN_OK) return e;
        for (int i = 0, at = 0; i < n_runs; i++) {
            if (runs[i].n <= w0) continue;
            const int take = runs[i].n - w0 < W ? runs[i].n - w0 : W;
            memcpy(x + (size_t)(runs[i].r0 + w0) * dim, xw + (size_t)at * dim,
                   (size_t)take * dim * sizeof(float));
            at += take;
        }
    }
    return TN_OK;
}
