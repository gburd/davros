/*
 * distributed/dist_prefill.c — prompt rows through a --remote-layers plan a
 * chunk at a time (dist_prefill, see distributed/dist_plan.h).
 */
#include "distributed/dist_plan.h"
#include "api/conn_io.h"
#include "core/log.h"
#include "distributed/tensor_rpc.h"
#include "kv_cache/sliding_window.h"
#include "speculative/spec_scratch.h"
#include "transformer/embedding.h"
#include "transformer/forward.h"

#include <stdlib.h>
#include <xtc.h>
#include <string.h>

/* Chunk sizes (review w8-api8c-1 F2): the first chunk's rows, then as many
 * as about DIST_CHUNK_BUDGET_S of compute (chunk_rows). The budget sits
 * well inside every wait on the other host: the worker's 10 s TCP user
 * timeout for an unread reply, and the --client-timeout both hosts allow
 * for the next frame (30 s by default). */
#define DIST_CHUNK_FIRST_ROWS 16
#define DIST_CHUNK_BUDGET_S   2.0

/* After a chunk of k rows took t seconds, the next chunk's rows: as many as
 * fit DIST_CHUNK_BUDGET_S. Every wait on the other host (the worker's
 * --client-timeout for the next frame, its TCP user timeout while a reply
 * waits unread, the reply deadlines) is then about one budget, not one
 * fixed 64-row chunk, however slow either host is. The frame carries its
 * k, so a worker needs nothing new. */
static int chunk_rows(int k, double t) {
    double want = t > 0.0 ? (double)k * DIST_CHUNK_BUDGET_S / t : (double)RPC_ROWS_MAX;
    /* At most double per chunk: a first chunk that ran from a cold cache
     * must not swing the next to the maximum. */
    if (want > 2.0 * k) want = 2.0 * k;
    return want < 1.0 ? 1 : want > RPC_ROWS_MAX ? RPC_ROWS_MAX : (int)want;
}

/* A frame or a run of local layers on the way through the model: layers
 * [l0, l1), run here (node NULL) or by node. */
typedef struct {
    int         l0, l1;
    RemoteNode *node;
} Segment;

/* Splits [0, n_layers) into the plan's segments in layer order. Returns
 * the count. */
static int plan_segments(DistPlan *dp, Segment *seg) {
    int n = 0;
    for (int l = 0; l < dp->cfg->n_layers;) {
        RemoteNode *rn = dist_plan_node_starting_at(dp, l);
        int end = rn ? rn->end : dp->cfg->n_layers;
        if (!rn) {
            for (int i = 0; i < dp->n; i++)
                if (dp->nodes[i].start > l && dp->nodes[i].start < end) end = dp->nodes[i].start;
        }
        seg[n++] = (Segment){ l, end, rn };
        l = end;
    }
    return n;
}

/* A FORWARD_ROWS request: rows x[0..k) ([k][dim]) at positions pos..,
 * encoded into buf (2 + k * words words). Returns the frame's words. */
static uint32_t rows_encode(const DistPlan *dp, const float *x, int k, int sw_pinned,
                            float *buf) {
    const RpcWire wire = (RpcWire)dp->wire;
    const uint32_t words = rpc_wire_words(wire, dp->dim);
    uint32_t kk = (uint32_t)k;
    memcpy(buf, &kk, sizeof(kk));
    for (int r = 0; r < k; r++)
        rpc_wire_encode(wire, x + (size_t)r * dp->dim, dp->dim, buf + 1 + (size_t)r * words);
    buf[1 + (size_t)k * words] = (float)sw_pinned;
    return 2 + kk * words;
}

/* Reads node's FORWARD_ROWS reply for k rows at pos into x ([k][dim]),
 * through buf (1 + k * words words). An ERROR frame returns its code and
 * sets *answered: the stream is still in step. */
static TernaryError rows_recv(DistPlan *dp, RemoteNode *node, int pos, int k, float *buf,
                              float *x, int64_t dl, int *answered) {
    const RpcWire wire = (RpcWire)dp->wire;
    const uint32_t words = rpc_wire_words(wire, dp->dim);
    RpcHeader h;
    TernaryError e = rpc_recv_by(node->fd, &h, buf, 1 + (uint32_t)k * words, dl);
    if (e != TN_OK) return e;
    if (h.type == RPC_ERROR) {
        *answered = 1;
        return (TernaryError)h.arg;
    }
    uint32_t got = 0;
    if (h.count >= 1) memcpy(&got, buf, sizeof(got));
    if (h.type != RPC_FORWARD_ROWS || h.arg != pos || got != (uint32_t)k ||
        h.count != 1 + (uint32_t)k * words)
        return TN_ERR_DIMENSION_MISMATCH;   /* a garbled reply */
    for (int r = 0; r < k; r++)
        rpc_wire_decode(wire, buf + 1 + (size_t)r * words, dp->dim, x + (size_t)r * dp->dim);
    return TN_OK;
}

/* What one dist_prefill call holds: the segments, a batched pass's scratch
 * for one chunk, and the frame buffer. */
typedef struct {
    DistPlan        *dp;
    RunState        *s;
    Segment          seg[2 * DIST_MAX_NODES + 1];
    int              n_seg;
    SpecBatchScratch sb;
    float           *frame;    /* 2 + RPC_ROWS_MAX * dim words */
    float           *logits;   /* vocab floats */
    int              pos[RPC_ROWS_MAX];
    RunState        *st[RPC_ROWS_MAX];
} Prefill;

static void prefill_free(Prefill *p) {
    spec_batch_scratch_free(&p->sb);
    free(p->frame);
    free(p->logits);
}

static TernaryError prefill_init(Prefill *p, DistPlan *dp, RunState *s) {
    memset(p, 0, sizeof(*p));
    p->dp = dp;
    p->s = s;
    p->n_seg = plan_segments(dp, p->seg);
    for (int i = 0; i < p->n_seg; i++)
        if (p->seg[i].node && (!p->seg[i].node->rows || p->seg[i].node->fd < 0))
            return TN_ERR_UNSUPPORTED;
    for (int k = 0; k < RPC_ROWS_MAX; k++) p->st[k] = s;
    p->frame = (float *)malloc((2 + (size_t)RPC_ROWS_MAX * (size_t)dp->dim) * sizeof(float));
    p->logits = (float *)malloc((size_t)dp->cfg->vocab_size * sizeof(float));
    if (!p->frame || !p->logits || spec_batch_scratch_alloc(&p->sb, dp->cfg, RPC_ROWS_MAX) != TN_OK) {
        prefill_free(p);
        return TN_ERR_OOM;
    }
    return TN_OK;
}

/* A node's FORWARD_ROWS for k rows at pos failed with e. A worker that
 * answered with an ERROR frame (refused the frame, or a layer could not run
 * the rows) keeps its connection and gets one-row frames from then on: the
 * caller's token-by-token path recomputes these rows in order, and on a
 * model without recurrent state (dist_prefill takes no other) the KV a
 * partly run chunk left behind is rewritten before it is read. A transport
 * failure closes the connection, whose stream is no longer in step; the
 * next FORWARD then reconnects and replays (dist_forward_remote). */
static void node_failed(RemoteNode *node, int pos, int k, TernaryError e, int answered) {
    DLOG_ERROR("[dist] layers {}-{} on {}:{} failed at positions {}-{}: {}", node->start,
               node->end, node->host, node->port, pos, pos + k - 1, tn_error_str(e));
    if (answered) {
        node->rows = 0;
        return;
    }
    rpc_close(node->fd);
    node->fd = -1;
}

/* Runs segment i of a chunk of k rows from positions pos0.. on the rows in
 * p->sb.x (the tokens for the first segment). last: the head runs on the
 * chunk's last row into p->logits. */
static TernaryError prefill_segment(Prefill *p, int i, const int *tokens, int pos0, int k,
                                    int last) {
    DistPlan *dp = p->dp;
    const Segment *sg = &p->seg[i];
    for (int r = 0; r < k; r++) p->pos[r] = pos0 + r;
    if (!sg->node) {
        unsigned char want[RPC_ROWS_MAX];
        for (int r = 0; r < k; r++) want[r] = last && r == k - 1;
        int head = last && i == p->n_seg - 1;
        return transformer_forward_layers(i == 0 ? tokens : NULL, i == 0 ? NULL : p->sb.x, p->pos,
                                          p->st, k, sg->l0, sg->l1, head, want, dp->cfg, dp->w,
                                          &p->sb, dp->mc, dp->tp, p->logits);
    }
    if (i == 0) {   /* a remote first range: embed here, as transformer_forward_layers does */
        for (int r = 0; r < k; r++) {
            float *row = p->sb.x + (size_t)r * dp->dim;
            if (tokens[r] < 0 || tokens[r] >= dp->cfg->vocab_size)
                memset(row, 0, (size_t)dp->dim * sizeof(float));
            else
                transformer_embed_token(row, tokens[r], dp->cfg, dp->w);
        }
    }
    int64_t dl = dp->step_timeout_s > 0 ? conn_deadline(dp->step_timeout_s) : 0;
    uint32_t words = rows_encode(dp, p->sb.x, k, p->s->sw.system_prompt_len, p->frame);
    int answered = 0;
    TernaryError e = rpc_send_by(sg->node->fd, RPC_FORWARD_ROWS, pos0, p->frame, words, dl);
    /* The read's deadline times the wait for the worker, from the send. */
    if (e == TN_OK) dl = dp->step_timeout_s > 0 ? conn_deadline(dp->step_timeout_s) : 0;
    if (e == TN_OK) e = rows_recv(dp, sg->node, pos0, k, p->frame, p->sb.x, dl, &answered);
    if (e != TN_OK) node_failed(sg->node, pos0, k, e, answered);
    return e;
}

/* The head after a remote last segment: final norm and classifier on the
 * chunk's last row. */
static TernaryError prefill_head(Prefill *p, int pos, int k) {
    DistPlan *dp = p->dp;
    unsigned char one = 1;
    p->pos[0] = pos;
    return transformer_forward_layers(NULL, p->sb.x + (size_t)(k - 1) * dp->dim, p->pos, p->st, 1,
                                      dp->cfg->n_layers, dp->cfg->n_layers, 1, &one, dp->cfg,
                                      dp->w, &p->sb, dp->mc, dp->tp, p->logits);
}

TernaryError dist_prefill(DistPlan *dp, RunState *s, const int *tokens, int pos0, int n,
                          int want_last, DistRowsDone done, void *ud) {
    if (!dp || !s || !tokens || n <= 0 || dp->failed) return TN_ERR_INVALID_ARGS;
    /* shortcut: recurrent models (Mamba, Qwen3.5, Nemotron-H) keep one-row
     * frames: a chunk that fails part way has advanced their local state,
     * which only a replay from position 0 rebuilds (and Qwen3.5 refuses
     * that); batch them once the fallback replays. */
    if (!transformer_rows_supported(dp->w, dp->mc) || moe_is_recurrent(dp->mc))
        return TN_ERR_UNSUPPORTED;
    if (pos0 < 0 || pos0 + n > dp->cfg->seq_len) return TN_ERR_INVALID_ARGS;
    if (s->sw.window_size == 0) sw_init(&s->sw, s->max_seq_len, 0);   /* as transformer_forward */
    Prefill p;
    TernaryError e = prefill_init(&p, dp, s);
    if (e != TN_OK) return e;
    int frames = 0, rows = DIST_CHUNK_FIRST_ROWS;
    for (int first = 0; first < n && e == TN_OK; frames++) {
        int k = n - first < rows ? n - first : rows;
        int last = want_last && first + k == n;
        int pos = pos0 + first;
        const int64_t t0 = xtc_clock_mono();
        for (int r = 0; r < k; r++) dp->tokens[pos + r] = tokens[first + r];
        for (int i = 0; i < p.n_seg && e == TN_OK; i++)
            e = prefill_segment(&p, i, tokens + first, pos, k, last);
        if (e == TN_OK && last && p.seg[p.n_seg - 1].node) e = prefill_head(&p, pos + k - 1, k);
        rows = chunk_rows(k, (double)(xtc_clock_mono() - t0) / 1e9);
        if (e == TN_OK && done(ud, first, k, last ? p.logits : NULL) != 0) break;
        first += k;
    }
    prefill_free(&p);
    DLOG_DEBUG("[dist] prefill: {} rows from position {} in {} frames per stage: {}", n, pos0,
               frames, tn_error_str(e));
    return e;
}
