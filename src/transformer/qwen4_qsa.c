/*
 * qwen4_qsa.c: Qwen4's sparse attention indexer (see
 * include/transformer/qwen4_qsa.h for the algorithm and its reference).
 */
#include "transformer/qwen4_qsa.h"

#include "math/simd_dispatch.h"
#include "memory/thread_buf.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/qwen35_attention.h"

#include <math.h>
#include <string.h>

/* Blocks a state of max_seq positions can complete, plus one so a block
 * index never needs a bound check. */
static size_t qsa_blocks(const MoEConfig *mc, int max_seq) {
    return (size_t)max_seq / (size_t)mc->qsa_ratio + 1;
}

size_t qwen4_qsa_floats(const Config *cfg, const MoEConfig *mc, int max_seq) {
    if (!mc || mc->qsa_ratio <= 0 || max_seq <= 0) return 0;
    const size_t per_layer = ((size_t)max_seq + qsa_blocks(mc, max_seq)) * (size_t)mc->qsa_dim;
    return (size_t)q35_full_layers(mc, cfg->n_layers) * per_layer;
}

size_t qwen4_qsa_bytes_per_pos(const Config *cfg, const MoEConfig *mc) {
    if (!mc || mc->qsa_ratio <= 0) return 0;
    /* A raw key per position and a pooled key per ratio positions. */
    const size_t per_layer = (size_t)mc->qsa_dim * sizeof(float);
    const size_t layer_bytes = per_layer + (per_layer + (size_t)mc->qsa_ratio - 1) /
                                               (size_t)mc->qsa_ratio;
    return (size_t)q35_full_layers(mc, cfg->n_layers) * layer_bytes;
}

/* Layer `layer`'s raw keys [max_seq][qsa_dim]; its pooled keys follow. */
static float *qsa_raw(const RunState *s, const MoEConfig *mc, int layer) {
    const size_t per_layer =
        ((size_t)s->max_seq_len + qsa_blocks(mc, s->max_seq_len)) * (size_t)mc->qsa_dim;
    return s->q4_qsa + (size_t)q35_full_index(mc, layer) * per_layer;
}

static float *qsa_pooled(const RunState *s, const MoEConfig *mc, int layer) {
    return qsa_raw(s, mc, layer) + (size_t)s->max_seq_len * (size_t)mc->qsa_dim;
}

void qwen4_qsa_store(RunState *s, const MoEConfig *mc, const Qwen4Indexer *ix, int layer,
                     const float *k_raw, int pos, float eps) {
    const int d = mc->qsa_dim, r = mc->qsa_ratio;
    float *raw = qsa_raw(s, mc, layer);
    memcpy(raw + (size_t)pos * d, k_raw, (size_t)d * sizeof(float));
    if ((pos + 1) % r != 0) return;

    /* The row completes block b: the mean of its raw keys, normed, rotated
     * at its first cell. The sum runs in member order, as llama.cpp's. */
    const int b = pos / r, first = b * r;
    float *pooled = qsa_pooled(s, mc, layer) + (size_t)b * d;
    memcpy(pooled, raw + (size_t)first * d, (size_t)d * sizeof(float));
    for (int i = 1; i < r; i++) tn_vec_add(pooled, pooled, raw + (size_t)(first + i) * d, d);
    const float inv = 1.0f / (float)r;
    for (int j = 0; j < d; j++) pooled[j] *= inv;
    tn_rmsnorm(pooled, pooled, ix->k_norm, d, eps);
    rope_apply_neox_partial(pooled, s->q35_rope_freq, mc->attn_rope_dim, first);
}

/* The k-th largest of v[0..n) (k in 1..n), v reordered (Hoare select). */
static float kth_largest(float *v, int n, int k) {
    int lo = 0, hi = n - 1;
    const int want = k - 1;
    while (lo < hi) {
        const float pivot = v[lo + (hi - lo) / 2];
        int i = lo, j = hi;
        while (i <= j) {
            while (v[i] > pivot) i++;
            while (v[j] < pivot) j--;
            if (i <= j) {
                const float t = v[i];
                v[i] = v[j];
                v[j] = t;
                i++;
                j--;
            }
        }
        if (want <= j) hi = j;
        else if (want >= i) lo = i;
        else return v[want];
    }
    return v[want];
}

int qwen4_qsa_pick(const RunState *s, const MoEConfig *mc, int layer, const float *q, int pos,
                   float *scratch, int *sel) {
    const int d = mc->qsa_dim, r = mc->qsa_ratio, nh = mc->qsa_heads;
    const int nv = (pos + 1) / r, n_top = mc->qsa_top_k / r;
    if (nv <= n_top) return 0;

    /* Step 1: each visible block's score, the rectified head sum. */
    const float *pooled = qsa_pooled(s, mc, layer);
    const float w = 1.0f / sqrtf((float)d);
    float *score = scratch, *tmp = scratch + nv;
    for (int b = 0; b < nv; b++) {
        float sc = 0.0f;
        for (int h = 0; h < nh; h++) {
            const float qk = tn_vec_dot(q + (size_t)h * d, pooled + (size_t)b * d, d);
            sc += (qk > 0.0f ? qk : 0.0f) * w;
        }
        score[b] = sc;
    }

    /* Step 2: the n_top best blocks: every block above the n_top-th score,
     * then blocks at that score, earliest first, until n_top are taken. */
    memcpy(tmp, score, (size_t)nv * sizeof(float));
    const float cut = kth_largest(tmp, nv, n_top);
    int above = 0;
    for (int b = 0; b < nv; b++) above += score[b] > cut;
    int ties = n_top - above, n = 0;
    for (int b = 0; b < nv; b++) {
        if (score[b] < cut || (score[b] == cut && ties-- <= 0)) continue;
        for (int i = 0; i < r; i++) sel[n++] = b * r + i;
    }

    /* Step 3: the incomplete tail, the newest (pos + 1) % r cells. */
    for (int c = nv * r; c <= pos; c++) sel[n++] = c;
    return n;
}

typedef struct {
    RunState *const *states;
    const int *pos_arr;
    const MoEConfig *mc;
    int layer, stride;
    const float *q_all;   /* [n][heads * dim] normed and rotated queries */
    float *scratch;       /* [threads][2 * max blocks] */
    size_t scratch_per;
    int *sel, *n_sel;
} QsaPickArgs;

static void qsa_pick_task(void *arg, int thread_id, int start, int end) {
    const QsaPickArgs *a = (const QsaPickArgs *)arg;
    float *scratch = a->scratch + (size_t)thread_id * a->scratch_per;
    const size_t q_w = (size_t)a->mc->qsa_heads * (size_t)a->mc->qsa_dim;
    for (int k = start; k < end; k++)
        a->n_sel[k] = qwen4_qsa_pick(a->states[k], a->mc, a->layer, a->q_all + (size_t)k * q_w,
                                     a->pos_arr[k], scratch, a->sel + (size_t)k * a->stride);
}

static TN_THREAD_LOCAL TnThreadBuf s_qsa_buf;
static TN_THREAD_LOCAL TnThreadBuf s_qsa_sel_buf;

TernaryError qwen4_qsa_rows(RunState *const *states, const int *pos_arr, int n, const float *xb,
                            const Qwen4Indexer *ix, const Config *cfg, const MoEConfig *mc,
                            int layer, const int **sel, int *n_sel, ThreadPool *tp) {
    const int dim = cfg->dim, d = mc->qsa_dim, r = mc->qsa_ratio;
    const int q_w = mc->qsa_heads * d, stride = mc->qsa_top_k + r - 1;
    int sparse = 0, max_nv = 0;
    for (int k = 0; k < n; k++) {
        if (!states[k]->q4_qsa || pos_arr[k] >= states[k]->max_seq_len) return TN_ERR_INVALID_ARGS;
        const int nv = (pos_arr[k] + 1) / r;
        sparse |= nv > mc->qsa_top_k / r;
        if (nv > max_nv) max_nv = nv;
    }
    const int threads = tp && tp->num_threads > 1 ? tp->num_threads : 1;
    const size_t scratch_per = sparse ? 2 * (size_t)max_nv : 0;
    float *buf = (float *)tn_thread_buf(&s_qsa_buf,
                                        ((size_t)n * (size_t)(d + (sparse ? q_w : 0)) +
                                         (size_t)threads * scratch_per) * sizeof(float));
    int *sel_buf = (int *)tn_thread_buf(&s_qsa_sel_buf,
                                        (size_t)n * (size_t)(sparse ? stride : 1) * sizeof(int));
    if (!buf || !sel_buf) return TN_ERR_OOM;

    /* Step 1: every row's raw key into its state, pooling the blocks the
     * rows complete, before any row picks. */
    float *k_all = buf;
    tn_dense_matmul_dispatch_batch(k_all, xb, ix->k_proj, ix->k_type, dim, d, n, tp);
    for (int k = 0; k < n; k++)
        qwen4_qsa_store(states[k], mc, ix, layer, k_all + (size_t)k * d, pos_arr[k],
                        cfg->rms_norm_eps);
    memset(n_sel, 0, (size_t)n * sizeof(int));
    *sel = sel_buf;
    if (!sparse) return TN_OK;

    /* Step 2: the queries, per head normed and rotated at the row's position. */
    float *q_all = k_all + (size_t)n * d;
    tn_dense_matmul_dispatch_batch(q_all, xb, ix->q_proj, ix->q_type, dim, q_w, n, tp);
    for (int k = 0; k < n; k++)
        for (int h = 0; h < mc->qsa_heads; h++) {
            float *qh = q_all + (size_t)k * q_w + (size_t)h * d;
            tn_rmsnorm(qh, qh, ix->q_norm, d, cfg->rms_norm_eps);
            rope_apply_neox_partial(qh, states[k]->q35_rope_freq, mc->attn_rope_dim,
                                    pos_arr[k]);
        }

    /* Step 3: each row's cells. */
    QsaPickArgs a = { states, pos_arr, mc, layer, stride, q_all, q_all + (size_t)n * q_w,
                      scratch_per, sel_buf, n_sel };
    if (tp && threads > 1 && n > 1) threadpool_dispatch(tp, qsa_pick_task, &a, n);
    else qsa_pick_task(&a, 0, 0, n);
    return TN_OK;
}
