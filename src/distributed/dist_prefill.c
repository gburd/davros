/*
 * distributed/dist_prefill.c — prompt rows through a --remote-layers plan a
 * chunk at a time (dist_prefill, see distributed/dist_plan.h).
 */
#include "distributed/dist_plan.h"
#include "api/conn_io.h"
#include "distributed/chunk_cost.h"
#include "core/log.h"
#include "distributed/tensor_rpc.h"
#include "kv_cache/sliding_window.h"
#include "speculative/spec_scratch.h"
#include "transformer/embedding.h"
#include "transformer/forward.h"

#include <stdlib.h>
#include <xtc.h>
#include <string.h>

/* Chunk sizes (reviews w8-api8c-1 F2, w8-api8c-2 F1, w8-api8c-3 F6): the
 * first chunk's rows, then from each side's fixed-plus-per-row cost
 * (distributed/chunk_cost.h, chunk_resize). */
#define DIST_CHUNK_FIRST_ROWS 4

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
 * for one chunk, the frame buffer, and two chunks' hidden states (the
 * pipeline's chunk at the worker and the one after it). */
typedef struct {
    DistPlan        *dp;
    RunState        *s;
    Segment          seg[2 * DIST_MAX_NODES + 1];
    int              n_seg;
    SpecBatchScratch sb;
    float           *frame;    /* 2 + RPC_ROWS_MAX * dim words */
    float           *hs;       /* 2 * RPC_ROWS_MAX * dim floats */
    float           *logits;   /* vocab floats */
    int              pos[RPC_ROWS_MAX];
    RunState        *st[RPC_ROWS_MAX];
    int              ri;       /* the only remote segment, or -1 when there are several */
    int              rows;     /* the next chunk's rows, 1..RPC_ROWS_MAX (chunk_take) */
    int              next;     /* the first row of the call no chunk has taken yet */
    int              frames;   /* chunks sent to each stage */
    /* The pipeline's clock: when the frame in flight went out, and for the
     * last reply read, its flight (sent to read) and the part of it this
     * host spent waiting in remote_recv, in seconds. */
    int64_t          sent;
    double           flight, wait;
    /* Each side's recent chunks (chunk_resize): this host's layers below
     * and above the remote range, and the worker's flights. */
    ChunkCost        lo, up, far;
    double           t_lo;     /* run_segments' seconds before its remote segment's send */
    /* The call: rows tokens[0..n) from position pos0, and its report. */
    const int       *tokens;
    int              pos0, n, want_last;
    DistRowsDone     done;
    void            *ud;
} Prefill;

static void prefill_free(Prefill *p) {
    spec_batch_scratch_free(&p->sb);
    free(p->frame);
    free(p->hs);
    free(p->logits);
}

static TernaryError prefill_init(Prefill *p, DistPlan *dp, RunState *s) {
    memset(p, 0, sizeof(*p));
    p->dp = dp;
    p->s = s;
    p->n_seg = plan_segments(dp, p->seg);
    p->ri = -1;
    int remote = 0;
    for (int i = 0; i < p->n_seg; i++) {
        if (!p->seg[i].node) continue;
        if (!p->seg[i].node->rows || p->seg[i].node->fd < 0) return TN_ERR_UNSUPPORTED;
        p->ri = i;
        remote++;
    }
    if (remote > 1) p->ri = -1;
    for (int k = 0; k < RPC_ROWS_MAX; k++) p->st[k] = s;
    const size_t frame_bytes = (2 + (size_t)RPC_ROWS_MAX * (size_t)dp->dim) * sizeof(float);
    p->frame = (float *)malloc(frame_bytes);
    p->hs = (float *)malloc(2 * (size_t)RPC_ROWS_MAX * (size_t)dp->dim * sizeof(float));
    p->logits = (float *)malloc((size_t)dp->cfg->vocab_size * sizeof(float));
    if (!p->frame || !p->hs || !p->logits ||
        spec_batch_scratch_alloc(&p->sb, dp->cfg, RPC_ROWS_MAX) != TN_OK) {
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

/* Runs the local segment i on the k rows in x ([k][dim], updated in place;
 * the tokens instead when i is the first segment) at positions pos0... last:
 * the head runs on the chunk's last row into p->logits. */
static TernaryError local_segment(Prefill *p, int i, float *x, int pos0, int k, int last) {
    DistPlan *dp = p->dp;
    const Segment *sg = &p->seg[i];
    unsigned char want[RPC_ROWS_MAX];
    for (int r = 0; r < k; r++) {
        p->pos[r] = pos0 + r;
        want[r] = last && r == k - 1;
    }
    int head = last && i == p->n_seg - 1;
    const int *tok = i == 0 ? p->tokens + (pos0 - p->pos0) : NULL;
    TernaryError e = transformer_forward_layers(tok, tok ? NULL : x, p->pos, p->st, k, sg->l0,
                                                sg->l1, head, want, dp->cfg, dp->w, &p->sb, dp->mc,
                                                dp->tp, p->logits);
    /* The pass leaves the rows in its scratch; the caller's chunk keeps them. */
    if (e == TN_OK && !head) memcpy(x, p->sb.x, (size_t)k * dp->dim * sizeof(float));
    return e;
}

/* Seconds since t0 (xtc_clock_mono). */
static double secs_since(int64_t t0) {
    return (double)(xtc_clock_mono() - t0) / 1e9;
}

/* Sends the remote segment i the k rows in x at positions pos0... A remote
 * first segment embeds the tokens here first, as transformer_forward_layers
 * would. */
static TernaryError remote_send(Prefill *p, int i, float *x, int pos0, int k) {
    DistPlan *dp = p->dp;
    if (i == 0) {
        const int *tok = p->tokens + (pos0 - p->pos0);
        for (int r = 0; r < k; r++) {
            float *row = x + (size_t)r * dp->dim;
            if (tok[r] < 0 || tok[r] >= dp->cfg->vocab_size)
                memset(row, 0, (size_t)dp->dim * sizeof(float));
            else
                transformer_embed_token(row, tok[r], dp->cfg, dp->w);
        }
    }
    const int64_t dl = dp->step_timeout_s > 0 ? conn_deadline(dp->step_timeout_s) : 0;
    uint32_t words = rows_encode(dp, x, k, p->s->sw.system_prompt_len, p->frame);
    RemoteNode *node = p->seg[i].node;
    p->sent = xtc_clock_mono();
    TernaryError e = rpc_send_by(node->fd, RPC_FORWARD_ROWS, pos0, p->frame, words, dl);
    if (e != TN_OK) node_failed(node, pos0, k, e, 0);
    return e;
}

/* Reads the remote segment i's reply to remote_send(p, i, x, pos0, k) into
 * x, and times it (p->flight, p->wait). */
static TernaryError remote_recv(Prefill *p, int i, float *x, int pos0, int k) {
    int answered = 0;
    RemoteNode *node = p->seg[i].node;
    /* From now: the wait for the worker, not this host's compute since the
     * send (the pipeline runs a chunk's lower layers in between). */
    const int64_t t0 = xtc_clock_mono();
    const int64_t dl = p->dp->step_timeout_s > 0 ? conn_deadline(p->dp->step_timeout_s) : 0;
    TernaryError e = rows_recv(p->dp, node, pos0, k, p->frame, x, dl, &answered);
    p->wait = secs_since(t0);
    p->flight = secs_since(p->sent);
    if (e != TN_OK) node_failed(node, pos0, k, e, answered);
    return e;
}

/* Runs segments [from, to) of the chunk at pos0 (k rows in x), each in turn.
 * last: the head runs on the chunk's last row, after a remote final
 * segment too. */
static TernaryError run_segments(Prefill *p, int from, int to, float *x, int pos0, int k,
                                 int last) {
    TernaryError e = TN_OK;
    const int64_t t0 = xtc_clock_mono();
    for (int i = from; i < to && e == TN_OK; i++) {
        if (!p->seg[i].node) {
            e = local_segment(p, i, x, pos0, k, last);
            continue;
        }
        p->t_lo = secs_since(t0);
        e = remote_send(p, i, x, pos0, k);
        if (e == TN_OK) e = remote_recv(p, i, x, pos0, k);
    }
    if (e != TN_OK || !last || to != p->n_seg || !p->seg[p->n_seg - 1].node) return e;
    /* The head after a remote last segment: final norm and classifier on
     * the chunk's last row. */
    unsigned char one = 1;
    p->pos[0] = pos0 + k - 1;
    return transformer_forward_layers(NULL, x + (size_t)(k - 1) * p->dp->dim, p->pos, p->st, 1,
                                      p->dp->cfg->n_layers, p->dp->cfg->n_layers, 1, &one,
                                      p->dp->cfg, p->dp->w, &p->sb, p->dp->mc, p->dp->tp,
                                      p->logits);
}

/* Chunk c of the call: its first row (relative to the call), its row count,
 * its position, and whether it holds the call's last row and wants its
 * logits. */
typedef struct {
    int first, k, pos, last;
} Chunk;

/* The next chunk of the call: p->rows rows (fewer at the end) from the
 * first row no chunk has taken. */
static Chunk chunk_take(Prefill *p) {
    Chunk ch;
    ch.first = p->next;
    ch.k = p->n - ch.first < p->rows ? p->n - ch.first : p->rows;
    ch.pos = p->pos0 + ch.first;
    ch.last = p->want_last && ch.first + ch.k == p->n;
    p->next += ch.k;
    return ch;
}

/* Sizes the chunks after the one of k rows just taken from the three
 * sides' points (chunk_cost_next). Every wait on the other host (the
 * worker's --client-timeout for the next frame, its TCP user timeout while
 * a reply waits unread, the reply deadlines) is then about one frame of the
 * budget, not one fixed 64-row chunk, however slow either host is. The
 * frame carries its k, so a worker needs nothing new. */
static void chunk_resize(Prefill *p, int k) {
    p->rows = chunk_cost_next(&p->lo, &p->up, &p->far, k, RPC_ROWS_MAX);
}

/* Reports chunk ch to the caller. Returns nonzero to stop. */
static int report(Prefill *p, Chunk ch) {
    return p->done(p->ud, ch.first, ch.k, ch.last ? p->logits : NULL);
}

/* One chunk through every segment in turn, then its report; its time sizes
 * the next chunks. Sets *stop when the caller stopped. */
static TernaryError serial_chunk(Prefill *p, int *stop) {
    Chunk ch = chunk_take(p);
    const int64_t t0 = xtc_clock_mono();
    TernaryError e = run_segments(p, 0, p->n_seg, p->hs, ch.pos, ch.k, ch.last);
    p->frames++;
    const double t = secs_since(t0);
    /* Several remote ranges: the whole chunk is one side. One: its lower
     * and upper layers here, and the frame's flight at the worker. */
    if (p->ri < 0) {
        chunk_cost_add(&p->lo, ch.k, t);
    } else {
        chunk_cost_add(&p->lo, ch.k, p->t_lo);
        chunk_cost_add(&p->up, ch.k, t - p->t_lo - p->flight);
        chunk_cost_add(&p->far, ch.k, p->flight);
    }
    chunk_resize(p, ch.k);
    DLOG_DEBUG("[dist] chunk {} rows at {}: {:.3} s; then {} rows", ch.k, ch.pos, t, p->rows);
    *stop = e == TN_OK && report(p, ch) != 0;
    return e;
}

/* One chunk after another through every segment. */
static TernaryError prefill_serial(Prefill *p) {
    TernaryError e = TN_OK;
    int stop = 0;
    while (p->next < p->n && e == TN_OK && !stop) e = serial_chunk(p, &stop);
    return e;
}

/* Chunk c's hidden states: the pipeline holds two chunks, c and c + 1. */
static float *chunk_x(const Prefill *p, int c) {
    return p->hs + (size_t)(c & 1) * (size_t)RPC_ROWS_MAX * (size_t)p->dp->dim;
}

/* Records a pipeline step's times and sizes the chunks after it. This
 * host's lower layers ran the next chunk's rows (t_lo seconds), its upper
 * layers cur's (t_up): each is a point of its own line. The worker's point
 * is cur's flight, counted only when this host waited a clear part of it
 * for the reply: otherwise the reply was there first, and the flight is
 * this host's own compute (review w8-api8c-2 F1: chunks of 64, 1, 64, 1 on
 * a slow coordinator when it was taken as the worker's). */
static void pipe_resize(Prefill *p, const Chunk *cur, const Chunk *next, double t_lo,
                        double t_up) {
    if (next) chunk_cost_add(&p->lo, next->k, t_lo);
    chunk_cost_add(&p->up, cur->k, t_up);
    if (p->wait > p->flight / 8.0) chunk_cost_add(&p->far, cur->k, p->flight);
    chunk_resize(p, next ? next->k : cur->k);
    DLOG_DEBUG("[dist] chunk {} rows at {}: flight {:.3} s (waited {:.3}), next {} rows lower "
               "{:.3} s, upper {:.3} s; then {} rows", cur->k, cur->pos, p->flight, p->wait,
               next ? next->k : 0, t_lo, t_up, p->rows);
}

/* Step c of the pipeline, with chunk cur's frame at the worker: takes the
 * next chunk and runs its segments below the remote one, reads cur's reply,
 * sends the next, then runs cur's segments above and reports cur. A frame
 * still in flight when something fails or the caller stops is read before
 * the return, so the stream stays in step. Sets *stop when the caller
 * stopped, and *cur to the chunk now at the worker. */
static TernaryError pipe_step(Prefill *p, int c, Chunk *cur, int *stop) {
    const int R = p->ri;
    const int64_t t0 = xtc_clock_mono();
    int has_next = p->next < p->n;
    Chunk next = has_next ? chunk_take(p) : *cur;
    float *x = chunk_x(p, c), *xn = chunk_x(p, c + 1);
    TernaryError el = has_next ? run_segments(p, 0, R, xn, next.pos, next.k, 0) : TN_OK;
    const double t_lo = secs_since(t0);
    TernaryError e = remote_recv(p, R, x, cur->pos, cur->k);
    p->frames++;
    if (e == TN_OK) e = el;
    if (e == TN_OK && has_next) e = remote_send(p, R, xn, next.pos, next.k);
    if (e != TN_OK) return e;
    const int64_t t2 = xtc_clock_mono();
    e = run_segments(p, R + 1, p->n_seg, x, cur->pos, cur->k, cur->last);
    *stop = e == TN_OK && report(p, *cur) != 0;
    pipe_resize(p, cur, has_next ? &next : NULL, t_lo, secs_since(t2));
    if (has_next && (e != TN_OK || *stop)) {
        TernaryError ed = remote_recv(p, R, xn, next.pos, next.k);
        if (e == TN_OK) e = ed;
    }
    *cur = next;
    if (!has_next) *stop = 1;
    return e;
}

/* A plan with one remote segment: while the worker runs chunk c, this host
 * runs chunk c + 1's layers below the remote range, and then chunk c's
 * layers above it while the worker runs c + 1. One frame is in flight at a
 * time, so the two never deadlock on each other's writes; a reply does wait
 * unread in the socket while this host runs the next chunk's lower layers,
 * which pipe_resize keeps under CHUNK_CAP_S. The first two chunks run
 * alone, so the pipeline is sized from measured times, not a guess, and
 * every side has two sizes, so a slope, before it starts: once it runs, the
 * worker's flight is measured only when this host waits for it, which it
 * never does when this host is the slower one (review w8-api8c-3 F12: the
 * worker's side kept its first chunk's cost per row and capped every
 * chunk). Nothing waits unread on those two. Every stage still sees the
 * chunks in order, so the KV each writes is that of prefill_serial. */
static TernaryError prefill_pipelined(Prefill *p) {
    int stop = 0;
    TernaryError e = serial_chunk(p, &stop);
    if (e == TN_OK && !stop && p->next < p->n) e = serial_chunk(p, &stop);
    if (e != TN_OK || stop || p->next >= p->n) return e;
    Chunk cur = chunk_take(p);
    const int64_t t0 = xtc_clock_mono();
    e = run_segments(p, 0, p->ri, chunk_x(p, 0), cur.pos, cur.k, 0);
    chunk_cost_add(&p->lo, cur.k, secs_since(t0));   /* a second size: the lower layers' slope */
    if (e == TN_OK) e = remote_send(p, p->ri, chunk_x(p, 0), cur.pos, cur.k);
    for (int c = 0; e == TN_OK && !stop; c++) e = pipe_step(p, c, &cur, &stop);
    return e;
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
    p.tokens = tokens;
    p.pos0 = pos0;
    p.n = n;
    p.want_last = want_last;
    p.done = done;
    p.ud = ud;
    p.rows = DIST_CHUNK_FIRST_ROWS < n ? DIST_CHUNK_FIRST_ROWS : n;
    p.next = 0;
    for (int r = 0; r < n; r++) dp->tokens[pos0 + r] = tokens[r];
    /* shortcut: plans with several remote ranges run the chunks one after
     * another; chain the pipeline through each stage when one is measured. */
    int piped = p.ri >= 0 && n > p.rows;
    e = piped ? prefill_pipelined(&p) : prefill_serial(&p);
    DLOG_DEBUG("[dist] prefill: {} rows from position {} in {} frames per stage: {}{}", n, pos0,
               p.frames, tn_error_str(e), piped ? " (pipelined)" : "");
    prefill_free(&p);
    return e;
}
