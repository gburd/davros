#ifndef DAVROS_ENGINE_ENGINE_H
#define DAVROS_ENGINE_ENGINE_H

/*
 * engine/engine — the server's generation engine as a libxtc proc
 * (2026-11-09, libxtc migration P2, docs/design/libxtc-architecture.md §3).
 *
 * One `engine` proc owns everything that schedules generations: the
 * strict-FIFO admission queue (units, --queue-size, --queue-timeout), the job
 * table and cancellation, and the --parallel batch core. It replaces
 * generation_mutex, GenQueue, CancelState and the batch-scheduler thread with
 * one owner and messages. Model compute runs on a DeviceWorker thread, one
 * job at a time:
 *   - an exclusive job (sequential generate_ex, best-of, tree search, image
 *     input) takes every unit and runs whole on the device thread, its pieces
 *     sent straight to the request proc;
 *   - batched jobs (--parallel N) take one unit each and advance together, one
 *     batch_core_iterate() per device job; the engine forwards each job's
 *     pieces after every iteration.
 *
 * Requests talk to the engine only through messages (EngineMsg kinds below)
 * and own their EngineJob except between ENGINE_ADMIT and ENGINE_DONE /
 * ENGINE_REJECTED, when it belongs to the engine.
 */

#include "engine/batch_core.h"
#include "engine/device_worker.h"
#include "transformer/generate.h"
#include "reasoning/best_of.h"
#include "reasoning/mcts.h"

#include <xtc.h>
#include <xtc_proc.h>
#include <stdatomic.h>
#include <stdint.h>

/* Message kinds (first byte). Distinct from libxtc's DOWN 'D' / EXIT 'E',
 * the app shutdown message '$' and DEVICE_MSG_DONE. */
enum {
    ENGINE_ADMIT = 0x10,      /* request -> engine: EngineAdmitMsg */
    ENGINE_CANCEL,            /* request -> engine: EngineCancelMsg (client left) */
    ENGINE_CANCEL_BY_ID,      /* request -> engine: EngineCancelMsg, replies ENGINE_REPLY */
    ENGINE_CLEAR_CACHES,      /* request -> engine: EngineCancelMsg (reply_to only), replies ENGINE_REPLY */
    ENGINE_QUEUED = 0x20,     /* engine -> request: EngineQueuedMsg */
    ENGINE_STARTED,           /* engine -> request: EngineJobMsg */
    ENGINE_PIECES,            /* engine/device -> request: kind byte, then NUL-separated pieces */
    ENGINE_DONE,              /* engine -> request: EngineJobMsg; the job is the request's again */
    ENGINE_REJECTED,          /* engine -> request: EngineJobMsg (job->reject_status/why) */
    ENGINE_REPLY              /* engine -> request: EngineReplyMsg */
};

typedef enum {
    ENGINE_JOB_EXCLUSIVE = 0,   /* takes every unit; runs whole on the device thread */
    ENGINE_JOB_BATCHED          /* takes one unit; runs in the batch core */
} EngineJobKind;

typedef struct EngineJob EngineJob;
struct EngineShared;

/* Runs an exclusive job on the device thread (engine_run_exclusive_default
 * in the server). Must deliver pieces with engine_job_piece() and set
 * job->stats. Tests substitute their own. */
typedef void (*EngineExclusiveFn)(EngineJob *job, void *ud);

struct EngineJob {
    /* Filled by the request before ENGINE_ADMIT. */
    EngineJobKind     kind;
    xtc_pid_t         requester;
    char              public_id[48];     /* "chatcmpl-<id>": what the cancel endpoint matches */
    void             *request;           /* the request's own data (ChatRequest etc.) */
    const char       *prompt;
    GenerationParams  gp;                /* gp.stats points at .stats below */
    GenerationStats   stats;
    int               use_cache;
    int               best_of;           /* > 1: best-of-N (exclusive) */
    MctsOptions       mcts;              /* simulations > 0: tree search (exclusive) */
    BestOfResult      best_of_result;
    MctsResult        mcts_result;
    void             *extra;             /* request-defined, e.g. image data for vision */
    /* Frees the job and its request data; the engine calls it only when the
     * request proc is gone (DOWN) and cannot take the job back. The engine
     * releases its own buffers (ex_out, core.out) before a job leaves it. */
    void            (*free_fn)(EngineJob *job);

    /* Engine-owned while admitted. */
    struct EngineShared *eng;
    atomic_int        cancel;            /* cancel, client gone, shutdown */
    int               units;
    int               queued;            /* waiting in the FIFO */
    int               reject_status;     /* 429 | 503 with ENGINE_REJECTED */
    const char       *reject_why;
    int64_t           deadline_ns;       /* queue timeout (xtc_clock_mono), 0 = none */
    int               last_position;
    BatchCoreJob      core;              /* batched jobs: the core's view */
    /* Exclusive pieces not yet delivered (device thread while running). */
    char             *ex_out;
    size_t            ex_len, ex_cap;
    int               orphaned;          /* the request proc is gone; engine frees on finish */
    int               finishing;         /* finished; DONE/REJECTED not delivered yet */
    uint8_t           hb_kind;           /* ENGINE_DONE or ENGINE_REJECTED, once finishing */
    int               started;           /* granted (holds units) */
    EngineJob        *next;              /* engine's job list */
    EngineJob        *qnext;             /* FIFO queue */
};

typedef struct { uint8_t kind; EngineJob *job; } EngineAdmitMsg;
typedef struct { uint8_t kind; EngineJob *job; } EngineJobMsg;
typedef struct { uint8_t kind; EngineJob *job; int position; } EngineQueuedMsg;
typedef struct { uint8_t kind; xtc_pid_t reply_to; char public_id[48]; } EngineCancelMsg;
typedef struct { uint8_t kind; int ok; } EngineReplyMsg;

/* Everything the engine needs, created by the server before the app runs. It
 * outlives engine restarts. */
typedef struct EngineShared {
    const Config             *cfg;
    const TransformerWeights *w;
    const MoEConfig          *mc;
    Tokenizer                *tok;
    ThreadPool               *tp;
    RunState                 *slot0;
    PrefixCache              *slot0_cache;
    PromptStore              *pstore;
    BatchCore                *core;          /* NULL = sequential (every job exclusive) */
    DeviceWorker             *device;
    int                       capacity;      /* units: --parallel slots, >= 1 */
    int                       max_waiting;   /* --queue-size (0 = 429 when busy) */
    int                       queue_timeout_s;
    EngineExclusiveFn         run_exclusive;
    void                     *run_exclusive_ud;

    /* Published by the engine (read anywhere). */
    xtc_atomic_pid_t          pid;
    atomic_int                in_use;        /* units held */
    atomic_int                waiting;       /* requests in the queue */
    atomic_llong              kv_committed;  /* batch core KV positions */
    atomic_int                cancelled_total;
    atomic_int                shutdown;      /* sticky */
} EngineShared;

/* The engine proc body (an xtc_child_spec fn); arg is the EngineShared. It
 * returns after XTC_APP_SHUTDOWN_MSG once every admitted job has finished. */
void engine_main(void *arg);

/* Device thread, inside run_exclusive: queue a piece for the requester (sent
 * at once when its mailbox has room). Returns non-zero when the job should
 * stop (cancelled). */
int engine_job_piece(EngineJob *job, const char *piece);

/* 1 when the job was cancelled (poll from long-running exclusive work). */
int engine_job_cancelled(EngineJob *job);

#endif /* DAVROS_ENGINE_ENGINE_H */
