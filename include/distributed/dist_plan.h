#ifndef TN_DIST_PLAN_H
#define TN_DIST_PLAN_H

/*
 * dist_plan.h — Phase 28.1 / 28.3: pipeline-parallel layer split across
 * processes or machines.
 *
 * A worker (`--rpc-worker PORT --layers A-B`) loads the same model file and
 * runs layers [A, B) for whoever sends it a hidden state. The coordinator
 * (`--remote-layers host:port@A-B[,...]`) runs embedding, its own layers and
 * the classifier; whenever the layer loop reaches a remote range it ships the
 * hidden state there and continues with the reply. Each worker keeps its own
 * KV/SSM state for its layers, keyed by position exactly like local layers,
 * so caching and resets stay consistent while one coordinator drives it.
 *
 * Recovery (ROADMAP 3.13, 2026-11-15): the coordinator records the token it
 * ran at each position. When a FORWARD to a node fails it reconnects with
 * backoff for up to --remote-retry-s seconds, checks the node serves the
 * same model and range, and replays positions 0..pos (the failed step
 * last) through the layers up to the node's end so the node rebuilds its KV. Only a node that does not come
 * back in time (or a run that cannot be replayed) sets `failed`.
 */

#include "core/config.h"
#include "core/moe_config.h"
#include "core/error.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "threading/thread_pool.h"

#define DIST_MAX_NODES 8

typedef struct {
    char host[128];
    int  port;
    int  start, end;   /* layers [start, end) */
    int  fd;           /* -1 until connected */
    int  rows;         /* takes FORWARD_ROWS (RpcInfo.caps); cleared when one is refused */
    float *scratch;    /* dim + 1 words: outgoing FORWARD payload, then the reply's */
} RemoteNode;

typedef struct {
    int        n;
    RemoteNode nodes[DIST_MAX_NODES];
    int        dim;
    int        retry_s;   /* --remote-retry-s: reconnect window, 0 = fail at once */
    /* Seconds dist_plan_connect() waits for a worker that is down or busy
     * (0 = one attempt). */
    int        startup_s;
    /* --client-timeout: a FORWARD whose reply has not arrived after this
     * many seconds counts as a lost worker (a hung or partitioned host
     * never closes the connection). 0 = wait forever. */
    int        step_timeout_s;
    int        failed;    /* a node did not come back: generation stops */
    /* --remote-wire: the activations' format both ways (RpcWire; set after
     * dist_plan_parse). A worker that does not decode it is refused. */
    int        wire;
    /* Set by dist_plan_connect; replay recomputes layers with them. */
    const Config             *cfg;
    const TransformerWeights *w;
    const MoEConfig          *mc;
    ThreadPool               *tp;
    int       *tokens;    /* [cfg->seq_len]: token run at each position, -1 = none */
} DistPlan;

/* Default --remote-retry-s. */
#define DIST_RETRY_S_DEFAULT 30
#define DIST_RETRY_S_MAX     86400

/* "host:port@A-B,host:port@C-D". Ranges must be within [0, n_layers), non-empty,
 * non-overlapping. Returns 0 or -1 (message on stderr). */
int dist_plan_parse(DistPlan *dp, const char *spec, int n_layers);

/* 28.1: split n_layers over n_nodes proportionally to ram[i] (bytes; <= 0
 * counts as the average). Writes contiguous [starts[i], ends[i]) ranges that
 * cover every layer, each node >= 1 layer when n_layers >= n_nodes. */
void dist_plan_layers_by_ram(int n_layers, const long long *ram, int n_nodes,
                             int *starts, int *ends);

/* Connects to every node and validates its INFO handshake against cfg/mc.
 * Keeps cfg, w, mc and tp for replay after a reconnect: the plan serves this
 * one model (set dp->retry_s and startup_s after dist_plan_parse, before
 * this call). */
TernaryError dist_plan_connect(DistPlan *dp, const Config *cfg, const TransformerWeights *w,
                               const MoEConfig *mc, ThreadPool *tp);
void         dist_plan_close(DistPlan *dp);

/* Process-wide plan used by transformer_forward() (NULL = all layers local). */
void      dist_plan_set_active(DistPlan *dp);
DistPlan *dist_plan_active(void);
/* 1 when the active plan lost a worker. transformer_forward() then returns
 * the previous logits, so every caller that loops over it checks this. */
int       dist_plan_failed(void);

/* Node whose range starts at `layer`, else NULL. */
RemoteNode *dist_plan_node_starting_at(DistPlan *dp, int layer);
/* 1 when a node of dp (NULL: none) runs a layer of [l0, l1). */
int         dist_plan_overlaps(const DistPlan *dp, int l0, int l1);

/* Ships s->x through the node's layers at position pos (in place). token is
 * the token embedded at pos (-1 for an injected embedding, which cannot be
 * replayed). The frame carries s->sw's pinned length, which the worker
 * mirrors so both sides map positions to the same KV slots. On a failure
 * it reconnects and replays (see above); an error return means the node is
 * gone for good and dp->failed is set. */
TernaryError dist_forward_remote(DistPlan *dp, RemoteNode *node, RunState *s, int token, int pos);

/* dist_prefill's report of one chunk that has passed every layer: rows
 * [first, first + n) of the call, in order. logits holds the call's last
 * row's logits (vocab floats) in the chunk that has it when the call asked
 * for them, else NULL. Returns 0 to go on, nonzero to stop. */
typedef int (*DistRowsDone)(void *ud, int first, int n, float *logits);

/* Prompt rows tokens[0..n) at positions pos0, pos0 + 1, ... of s through
 * every layer, RPC_ROWS_MAX at a time: the local ranges batched here,
 * the remote ones as FORWARD_ROWS frames (each weight read once per chunk
 * on each host instead of once per row). With want_last, the head runs on
 * the last row. Returns TN_OK once every chunk was reported or done
 * stopped it; TN_ERR_UNSUPPORTED, before anything ran, when a node does
 * not take FORWARD_ROWS or the model has no batched forward or has
 * recurrent state; or the error of a node or local layer that failed. The
 * rows not reported are then left to the token-by-token path: a node that
 * answered with an ERROR gets one-row frames from then on, and the first
 * FORWARD to one whose connection failed reconnects and replays
 * (dist_forward_remote). */
TernaryError dist_prefill(DistPlan *dp, RunState *s, const int *tokens, int pos0, int n,
                          int want_last, DistRowsDone done, void *ud);

/* The worker side (--rpc-worker) is distributed/dist_worker.h. */

#endif /* TN_DIST_PLAN_H */
