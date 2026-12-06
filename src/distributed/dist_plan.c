#include "distributed/dist_plan.h"
#include "core/log.h"
#include "distributed/tensor_rpc.h"
#include "api/conn_io.h"
#include "transformer/embedding.h"
#include "transformer/forward.h"
#include "kv_cache/sliding_window.h"
#include <xtc.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "core/compat.h"

static DistPlan *g_active;

void dist_plan_set_active(DistPlan *dp) { g_active = dp; }
DistPlan *dist_plan_active(void) { return g_active; }
int dist_plan_failed(void) { return g_active && g_active->failed; }

int dist_plan_parse(DistPlan *dp, const char *spec, int n_layers) {
    if (!dp || !spec) return -1;
    memset(dp, 0, sizeof(*dp));
    char buf[1024];
    snprintf(buf, sizeof(buf), "%s", spec);
    char *save = NULL;
    for (char *tok = strtok_r(buf, ",", &save); tok; tok = strtok_r(NULL, ",", &save)) {
        if (dp->n >= DIST_MAX_NODES) { fprintf(stderr, "[dist] too many nodes (max %d)\n", DIST_MAX_NODES); return -1; }
        RemoteNode *nd = &dp->nodes[dp->n];
        char *at = strchr(tok, '@'), *colon = strrchr(tok, ':');
        if (!at || !colon || colon > at) { fprintf(stderr, "[dist] bad node '%s' (want host:port@A-B)\n", tok); return -1; }
        *colon = '\0';
        *at = '\0';
        snprintf(nd->host, sizeof(nd->host), "%s", tok);
        nd->port = atoi(colon + 1);
        if (sscanf(at + 1, "%d-%d", &nd->start, &nd->end) != 2 || nd->port <= 0 || nd->port > 65535 ||
            nd->start < 0 || nd->end > n_layers || nd->start >= nd->end) {
            fprintf(stderr, "[dist] bad range/port in '%s:%s@%s' (model has %d layers)\n",
                    nd->host, colon + 1, at + 1, n_layers);
            return -1;
        }
        nd->fd = -1;
        nd->scratch = NULL;
        for (int i = 0; i < dp->n; i++) {
            if (nd->start < dp->nodes[i].end && dp->nodes[i].start < nd->end) {
                fprintf(stderr, "[dist] overlapping layer ranges\n");
                return -1;
            }
        }
        dp->n++;
    }
    return dp->n > 0 ? 0 : -1;
}

void dist_plan_layers_by_ram(int n_layers, const long long *ram, int n_nodes,
                             int *starts, int *ends) {
    if (n_nodes <= 0 || n_layers <= 0) return;
    double total = 0, avg = 0;
    int known = 0;
    for (int i = 0; i < n_nodes; i++) if (ram && ram[i] > 0) { avg += (double)ram[i]; known++; }
    avg = known ? avg / known : 1.0;
    for (int i = 0; i < n_nodes; i++) total += (ram && ram[i] > 0) ? (double)ram[i] : avg;
    int pos = 0;
    double acc = 0;
    for (int i = 0; i < n_nodes; i++) {
        acc += (ram && ram[i] > 0) ? (double)ram[i] : avg;
        int end = (i == n_nodes - 1) ? n_layers : (int)((double)n_layers * acc / total + 0.5);
        int min_end = pos + (n_layers >= n_nodes ? 1 : 0);
        int max_end = n_layers - (n_layers >= n_nodes ? (n_nodes - 1 - i) : 0);
        if (end < min_end) end = min_end;
        if (end > max_end) end = max_end;
        starts[i] = pos;
        ends[i] = end;
        pos = end;
    }
}

/* Opens nd->fd and checks the worker's INFO answer against the plan's model.
 * deadline_ns bounds the connect and the handshake (0 = none). On failure
 * the socket is closed and `why` says what happened. TN_ERR_BUSY means the
 * worker serves another coordinator; TN_ERR_DIMENSION_MISMATCH and
 * TN_ERR_INVALID_CONFIG mean it serves another model or range, and
 * TN_ERR_INVALID_MAGIC that the peer is not a davros worker. */
static TernaryError connect_node(DistPlan *dp, RemoteNode *nd, int64_t deadline_ns,
                                 char *why, size_t why_n) {
    const Config *cfg = dp->cfg;
    TernaryError e = rpc_connect_by(nd->host, nd->port, deadline_ns, &nd->fd);
    if (e != TN_OK) {
        nd->fd = -1;
        snprintf(why, why_n, "cannot connect to %s:%d", nd->host, nd->port);
        return e;
    }
    RpcInfo info;
    memset(&info, 0, sizeof(info));
    RpcHeader h;
    TernaryError re = rpc_send_by(nd->fd, RPC_INFO, dp->wire, NULL, 0, deadline_ns);
    if (re == TN_OK) re = rpc_recv_by(nd->fd, &h, &info, sizeof(info) / 4, deadline_ns);
    if (re == TN_ERR_INVALID_MAGIC) {
        snprintf(why, why_n, "%s:%d is not a davros --rpc-worker (bad handshake magic)",
                 nd->host, nd->port);
        e = TN_ERR_INVALID_MAGIC;
    } else if (re == TN_OK && h.type == RPC_ERROR) {   /* e.g. TN_ERR_BUSY */
        snprintf(why, why_n, "%s:%d refused the connection: %s", nd->host, nd->port,
                 tn_error_str((TernaryError)h.arg));
        e = (TernaryError)h.arg;
    } else if (re != TN_OK || h.type != RPC_INFO || h.count != sizeof(info) / 4) {
        /* Closed or timed out: a worker starting or restarting; retried. */
        snprintf(why, why_n, "handshake with %s:%d failed", nd->host, nd->port);
        e = TN_ERR_SOCKET_CREATE;
    } else if (info.n_layers != cfg->n_layers || info.dim != cfg->dim ||
               info.vocab_size != cfg->vocab_size ||
               info.is_ssm != (dp->mc && dp->mc->is_ssm ? 1 : 0)) {
        snprintf(why, why_n, "%s:%d serves a different model (%d layers, dim %d, vocab %d)",
                 nd->host, nd->port, info.n_layers, info.dim, info.vocab_size);
        e = TN_ERR_DIMENSION_MISMATCH;
    } else if (info.layer_start != nd->start || info.layer_end != nd->end) {
        snprintf(why, why_n, "%s:%d serves layers %d-%d, expected %d-%d", nd->host, nd->port,
                 info.layer_start, info.layer_end, nd->start, nd->end);
        e = TN_ERR_INVALID_CONFIG;
    } else if (dp->wire != RPC_WIRE_F32 && !(info.wire & RPC_WIRE_BIT(dp->wire))) {
        snprintf(why, why_n, "%s:%d does not take --remote-wire %s (a worker from before "
                 "2026-12-02 takes f32 only)", nd->host, nd->port,
                 dp->wire == RPC_WIRE_F16 ? "f16" : "q8");
        e = TN_ERR_INVALID_CONFIG;
    } else if (!(info.caps & RPC_CAP_ROWS)) {
        /* A worker without FORWARD_ROWS. Never back on, as one that refused a
         * FORWARD_ROWS: rows is set once, at dist_plan_connect. */
        nd->rows = 0;
    }
    /* Non-blocking when FORWARDs have a deadline (conn_io waits with
     * poll(2) only after a read or write returns EAGAIN), else blocking. */
    if (e == TN_OK && (dp->step_timeout_s > 0 ? rpc_set_nonblocking(nd->fd) : rpc_set_blocking(nd->fd)) != 0) {
        snprintf(why, why_n, "cannot configure the socket to %s:%d", nd->host, nd->port);
        e = TN_ERR_SOCKET_CREATE;
    }
    if (e != TN_OK) {
        rpc_close(nd->fd);
        nd->fd = -1;
    }
    return e;
}

/* A connect_node() error that no retry changes: the peer is not a davros
 * worker, or serves another model or range. */
static int connect_final(TernaryError e) {
    return e == TN_ERR_DIMENSION_MISMATCH || e == TN_ERR_INVALID_CONFIG ||
           e == TN_ERR_INVALID_MAGIC;
}

static TernaryError reconnect(DistPlan *dp, RemoteNode *node, int64_t deadline_ns,
                              char *why, size_t why_n);

#define NS_PER_S (1000LL * 1000 * 1000)

TernaryError dist_plan_connect(DistPlan *dp, const Config *cfg, const TransformerWeights *w,
                               const MoEConfig *mc, ThreadPool *tp) {
    /* The per-layer embeddings of Gemma 4 and Gemma 3n come from the token,
     * which a remote layer range does not get (transformer_layer_forward
     * refuses them). */
    if (cfg->ple_dim > 0) {
        fprintf(stderr, "[dist] --remote-layers: per-layer embeddings (Gemma 4 and Gemma 3n) are "
                        "not supported across layer ranges yet\n");
        return TN_ERR_UNSUPPORTED;
    }
    dp->dim = cfg->dim;
    dp->cfg = cfg;
    dp->w = w;
    dp->mc = mc;
    dp->tp = tp;
    dp->tokens = (int *)malloc((size_t)cfg->seq_len * sizeof(int));
    if (!dp->tokens) return TN_ERR_OOM;
    for (int i = 0; i < cfg->seq_len; i++) dp->tokens[i] = -1;
    for (int i = 0; i < dp->n; i++) {
        RemoteNode *nd = &dp->nodes[i];
        nd->scratch = (float *)malloc(((size_t)cfg->dim + 1) * sizeof(float));
        if (!nd->scratch) return TN_ERR_OOM;
        nd->rows = 1;   /* until the worker's INFO says otherwise (connect_node) */
        char why[256];
        /* One deadline bounds the node's whole start-up, the first attempt
         * included: without one, a host that drops SYNs held it for the
         * kernel's SYN retries (about 130 s), and a hung worker or another
         * service for good (review F2/F3, 2026-11-26). With no wait, one
         * attempt has --client-timeout. */
        int window_s = dp->startup_s > 0 ? dp->startup_s : dp->step_timeout_s;
        int64_t t0 = xtc_clock_mono();
        int64_t deadline = window_s > 0 ? t0 + (int64_t)window_s * NS_PER_S : 0;
        TernaryError e = connect_node(dp, nd, deadline, why, sizeof(why));
        /* A worker not up yet, or still holding a coordinator that died
         * without closing its connection (it frees the slot once TCP
         * keepalive or its --client-timeout gives up on that one), is
         * waited for as a lost one is: libcmc finding F1, 2026-11-25. */
        if (e != TN_OK && !connect_final(e) && dp->startup_s > 0) {
            /* A first attempt that took the whole window (a hung peer) is
             * not retried. */
            int64_t left = deadline - xtc_clock_mono();
            if (left > 0) {
                fprintf(stderr, "[dist] %s; retrying for up to %lld s\n", why,
                        (long long)((left + NS_PER_S - 1) / NS_PER_S));
                e = reconnect(dp, nd, deadline, why, sizeof(why));
            }
            if (e != TN_OK && !connect_final(e)) {
                fprintf(stderr, "[dist] %s; gave up after %.1f s\n", why,
                        (double)(xtc_clock_mono() - t0) / 1e9);
                return e;
            }
        }
        if (e != TN_OK) {
            fprintf(stderr, "[dist] %s\n", why);
            return e;
        }
        printf("[dist] layers %d-%d -> %s:%d\n", nd->start, nd->end, nd->host, nd->port);
    }
    return TN_OK;
}

void dist_plan_close(DistPlan *dp) {
    if (!dp) return;
    for (int i = 0; i < dp->n; i++) {
        if (dp->nodes[i].fd >= 0) {
            rpc_send(dp->nodes[i].fd, RPC_BYE, 0, NULL, 0);
            rpc_close(dp->nodes[i].fd);
            dp->nodes[i].fd = -1;
        }
        free(dp->nodes[i].scratch);
        dp->nodes[i].scratch = NULL;
    }
    free(dp->tokens);
    dp->tokens = NULL;
    if (g_active == dp) g_active = NULL;
}

RemoteNode *dist_plan_node_starting_at(DistPlan *dp, int layer) {
    if (!dp) return NULL;
    for (int i = 0; i < dp->n; i++) if (dp->nodes[i].start == layer) return &dp->nodes[i];
    return NULL;
}

int dist_plan_overlaps(const DistPlan *dp, int l0, int l1) {
    if (!dp || l0 >= l1) return 0;
    for (int i = 0; i < dp->n; i++)
        if (l0 < dp->nodes[i].end && dp->nodes[i].start < l1) return 1;
    return 0;
}

/* One FORWARD round trip: x[dim] in, the node's output in place. On an
 * error x may hold part of a reply. */
static TernaryError send_forward(DistPlan *dp, RemoteNode *node, float *x, int pos,
                                 int sw_pinned) {
    RpcHeader h;
    /* Payload: hidden state + the coordinator's sliding-window pinned length,
     * so the worker maps positions to KV slots identically (2026-10-18: the
     * worker never initialised its window and read/wrote the wrong slots). */
    const RpcWire wire = (RpcWire)dp->wire;
    const uint32_t words = rpc_wire_words(wire, dp->dim);
    float *msg = node->scratch;
    rpc_wire_encode(wire, x, dp->dim, msg);
    msg[words] = (float)sw_pinned;
    if (node->fd < 0) return TN_ERR_SOCKET_CREATE;
    /* A deadline per round trip: a worker that hangs (SIGSTOP, a host that
     * lost power or the network) never closes the socket, and a receive
     * without one blocked recovery forever (review 2026-11-15). */
    int64_t dl = dp->step_timeout_s > 0 ? conn_deadline(dp->step_timeout_s) : 0;
    TernaryError e = rpc_send_by(node->fd, RPC_FORWARD, pos, msg, words + 1, dl);
    if (e == TN_OK) e = rpc_recv_by(node->fd, &h, msg, words, dl);
    if (e == TN_OK && h.type == RPC_ERROR) {
        e = (TernaryError)h.arg;
        if (e == TN_ERR_DIMENSION_MISMATCH) e = TN_ERR_INVALID_ARGS;   /* the worker refused the frame */
    } else if (e == TN_OK && (h.type != RPC_FORWARD || h.count != words)) {
        e = TN_ERR_DIMENSION_MISMATCH;   /* a garbled reply: a reconnect may fix it */
    }
    if (e == TN_OK) rpc_wire_decode(wire, msg, dp->dim, x);
    return e;
}

/* Reconnects to `node` with backoff (100 ms doubling to 1 s) until it
 * answers the handshake or deadline_ns passes. A peer that is not a davros
 * worker, or serves another model or range, is final; one that is busy is
 * retried (it may not have seen the old connection close yet). Returns
 * TN_OK or the last error. */
static TernaryError reconnect(DistPlan *dp, RemoteNode *node, int64_t deadline_ns,
                              char *why, size_t why_n) {
    /* A 1 s cap reaches a worker within a second of its slot freeing. */
    const int64_t max_backoff = NS_PER_S;
    int64_t backoff = 100LL * 1000 * 1000;
    rpc_close(node->fd);
    node->fd = -1;
    for (;;) {
        /* Each attempt gets at least 1 s for its connect and handshake, even
         * past the deadline: the attempt made at the deadline otherwise
         * failed before it began, and a worker freeing its slot then (its
         * --client-timeout equal to this window) was never reached
         * (review F1, 2026-11-26). */
        int64_t floor_ns = xtc_clock_mono() + NS_PER_S;
        TernaryError e = connect_node(dp, node, deadline_ns > floor_ns ? deadline_ns : floor_ns,
                                      why, why_n);
        if (e == TN_OK || connect_final(e)) return e;
        int64_t left = deadline_ns - xtc_clock_mono();
        if (left <= 0) return e;
        (void)xtc_thrd_sleep_ns(backoff < left ? backoff : left);
        backoff = backoff * 2 > max_backoff ? max_backoff : backoff * 2;
    }
}

/* Why positions 0..pos cannot be replayed, or NULL. */
static const char *replay_blocker(const DistPlan *dp, const RunState *s, int pos) {
    /* Linear-attention state (Qwen3.5) resets at position 0 as Mamba's
     * does, so a replay from position 0 may rebuild it; that has not been
     * tested through a remote range, so it stays refused. Mamba layers
     * replay exactly. */
    if (dp->mc && dp->mc->has_linear_attn)
        return "linear-attention state cannot be rebuilt by a replay";
    /* Once the window wraps, later positions overwrite KV slots that earlier
     * ones read, so a recomputed layer would not give its first output. */
    if (pos >= s->sw.window_size || pos >= dp->cfg->seq_len) return "the context window has wrapped";
    for (int q = 0; q <= pos; q++)
        if (dp->tokens[q] < 0) return "an injected embedding (image) cannot be replayed";
    return NULL;
}

/* Runs positions 0..pos through layers [0, node->end) and leaves the node's
 * output at pos in s->x: the retried step. The layers before the range
 * (local ones and earlier nodes) are recomputed from the recorded tokens:
 * attention layers rewrite their KV with the values it already holds, and
 * Mamba layers reset at position 0 and end in the state they had. The node
 * rebuilds its KV; its outputs before pos are dropped. Costs one forward
 * pass through layers [0, node->end) per position, on top of the node's
 * own work. Returns TN_OK, or the error of the node that failed (*at), or
 * of a local layer (*at NULL). */
static TernaryError replay(DistPlan *dp, RemoteNode *node, RunState *s, int pos,
                           RemoteNode **at) {
    const Config *cfg = dp->cfg;
    const TransformerWeights *w = dp->w;
    /* attention_forward advances the window's write head; nothing reads it
     * back (sliding_window.c maps positions purely), but keep it as it was. */
    SlidingWindow sw = s->sw;
    int pinned = sw.system_prompt_len;
    TernaryError e = TN_OK;
    for (int q = 0; q <= pos && e == TN_OK; q++) {
        transformer_embed_token(s->x, dp->tokens[q], cfg, w);
        int l = 0;
        while (l < node->start && e == TN_OK) {
            RemoteNode *rn = dist_plan_node_starting_at(dp, l);
            if (!rn) {
                e = transformer_layer_forward(s, w, cfg, dp->mc, l, q, dp->tp);
                if (e != TN_OK) *at = NULL;   /* a local layer: no node failed */
                l++;
            } else if ((e = send_forward(dp, rn, s->x, q, pinned)) != TN_OK) {
                *at = rn;
            } else {
                l = rn->end;
            }
        }
        if (e == TN_OK && (e = send_forward(dp, node, s->x, q, pinned)) != TN_OK) *at = node;
    }
    s->sw = sw;
    return e;
}

/* After a failed FORWARD at pos: reconnect and replay through pos, within
 * --remote-retry-s seconds. A failure of the node itself during the replay
 * starts over while time remains; another node failing is final. */
static TernaryError recover(DistPlan *dp, RemoteNode *node, RunState *s, int pos) {
    const char *blocker = replay_blocker(dp, s, pos);
    if (blocker) {
        DLOG_ERROR("[dist] cannot recover {}:{}: {}", node->host, node->port, blocker);
        return TN_ERR_UNSUPPORTED;
    }
    DLOG_WARN("[dist] reconnecting to {}:{} (up to {} s)", node->host, node->port,
              dp->retry_s);
    int64_t t0 = xtc_clock_mono();
    int64_t deadline = t0 + (int64_t)dp->retry_s * 1000 * 1000 * 1000;
    char why[256];
    for (;;) {
        TernaryError e = reconnect(dp, node, deadline, why, sizeof(why));
        if (e != TN_OK) {
            DLOG_ERROR("[dist] {}:{} did not come back within {} s: {}",
                       node->host, node->port, dp->retry_s, why);
            return e;
        }
        int64_t t1 = xtc_clock_mono();
        RemoteNode *at = node;
        e = replay(dp, node, s, pos, &at);
        if (e == TN_OK) {
            DLOG_INFO("[dist] reconnected to {}:{} after {:.1} s; replayed {} positions "
                      "in {:.2} s", node->host, node->port, (double)(t1 - t0) / 1e9, pos + 1,
                      (double)(xtc_clock_mono() - t1) / 1e9);
            return TN_OK;
        }
        if (!at) {
            DLOG_ERROR("[dist] a local layer failed during the replay: {}", tn_error_str(e));
            return e;
        }
        DLOG_ERROR("[dist] layers {}-{} on {}:{} failed during the replay: {}",
                   at->start, at->end, at->host, at->port, tn_error_str(e));
        if (at != node || xtc_clock_mono() >= deadline) return e;
    }
}

TernaryError dist_forward_remote(DistPlan *dp, RemoteNode *node, RunState *s, int token,
                                 int pos) {
    if (dp->failed) return TN_ERR_SOCKET_CREATE;
    if (pos >= 0 && pos < dp->cfg->seq_len) dp->tokens[pos] = token;
    TernaryError e = send_forward(dp, node, s->x, pos, s->sw.system_prompt_len);
    if (e == TN_OK) return TN_OK;
    DLOG_ERROR("[dist] layers {}-{} on {}:{} failed at position {}: {}",
               node->start, node->end, node->host, node->port, pos, tn_error_str(e));
    /* An ERROR frame refusing the frame itself (send_forward maps it to
     * INVALID_ARGS), or a layer the worker cannot run: a reconnect would get
     * the same answer. */
    int refused = e == TN_ERR_INVALID_ARGS || e == TN_ERR_UNSUPPORTED;
    if (dp->retry_s > 0 && !refused) e = recover(dp, node, s, pos);
    if (e != TN_OK) dp->failed = 1;
    return e;
}
