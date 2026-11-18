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
 * one owner and messages. Model compute runs on DeviceWorker threads (one
 * per device, EngineShared.device), one job at a time:
 *   - an exclusive job (sequential generate_ex, best-of, tree search, image
 *     input) takes every unit and runs whole on the device thread, its pieces
 *     sent straight to the request proc;
 *   - batched jobs (--parallel N) take one unit each and advance together, one
 *     batch_core_iterate() per device job; the engine forwards each job's
 *     pieces after every iteration.
 *
 * Requests talk to the engine through engine_admit() and messages (EngineMsg
 * kinds below) and own their EngineJob except between engine_admit() and
 * ENGINE_DONE / ENGINE_REJECTED, when it belongs to the engine.
 *
 * Restarts (P3, design §3.3(h)). The engine's tables live in EngineShared,
 * not on the proc's stack, so when the engine is killed or faults and the
 * supervisor restarts it, the new incarnation finds its predecessor's jobs:
 *   1. it takes over the device's completion (device_worker_set_owner) and
 *      cancels every job that was running, then waits for the device to go
 *      idle, serving the mailbox meanwhile (new requests queue);
 *   2. jobs that were running are handed back as ENGINE_REJECTED 503
 *      ("engine restarted", retryable); jobs still queued keep their place;
 *      finished jobs not yet delivered are delivered;
 *   3. every prefix cache and the prompt store are reset (they may have
 *      been mid-update) and the batch core is emptied;
 *   4. then it serves. Requests waiting on a job re-monitor the new engine
 *      when they see the old one DOWN (engine_wait_restart).
 * Mutations of the job list and queue run inside libxtc critical sections:
 * a fault there cannot be unwound safely, so it aborts the process.
 */

#include "core/hist.h"
#include "engine/batch_core.h"
#include "engine/device_worker.h"
#include "transformer/generate.h"
#include "reasoning/best_of.h"
#include "reasoning/mcts.h"

#include <xtc.h>
#include <xtc_proc.h>
#include <xtc_reg.h>
#include <stdatomic.h>
#include <stdint.h>

/* Message kinds (first byte). Distinct from libxtc's DOWN 'D' / EXIT 'E',
 * the app shutdown message '$' and DEVICE_MSG_DONE. */
enum {
    ENGINE_ADMIT = 0x10,      /* request -> engine: wake-up after engine_admit() (no payload needed) */
    ENGINE_CANCEL,            /* request -> engine: EngineCancelMsg (client left) */
    ENGINE_CANCEL_BY_ID,      /* request -> engine: EngineCancelMsg, replies ENGINE_REPLY */
    ENGINE_CLEAR_CACHES,      /* request -> engine: EngineCancelMsg (reply_to only), replies ENGINE_REPLY */
    ENGINE_MEM_PRESSURE,      /* libxtc PSI listener -> engine: drop the prompt-snapshot store (no reply) */
    ENGINE_FENCE_WAIT,        /* engine -> fence waiter: EngineFenceMsg (wait on fd) */
    ENGINE_FENCE_DONE,        /* fence waiter -> engine: EngineFenceMsg (fd signalled; rc) */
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
    long long         grant_seq;         /* 1, 2, ... in the order the engine granted jobs */
    EngineJob        *inbox_next;        /* EngineShared.inbox link (engine_admit) */
    EngineJob        *next;              /* engine's job list */
    EngineJob        *qnext;             /* FIFO queue */
};

typedef struct { uint8_t kind; EngineJob *job; } EngineJobMsg;
typedef struct { uint8_t kind; EngineJob *job; int position; } EngineQueuedMsg;
/* ENGINE_CANCEL names one job when job is set (the choices of an n > 1
 * request share their id), else the first live job with public_id. */
typedef struct { uint8_t kind; xtc_pid_t reply_to; char public_id[48]; EngineJob *job; } EngineCancelMsg;
typedef struct { uint8_t kind; int ok; } EngineReplyMsg;
typedef struct { uint8_t kind; int fd; uint64_t tag; int rc; } EngineFenceMsg;

/* How the engine reaches its devices: the DeviceWorkers by default (ops
 * NULL). Tests substitute devices that run as libxtc procs on the virtual
 * clock, so the engine can be driven under deterministic simulation
 * (tests/dst/engine.c). Same contract as device_worker.h, per device: one
 * job at a time, DeviceDone{tag} to the current owner when fn returns. */
typedef struct {
    int  (*submit)(void *dev, void (*fn)(void *), void *arg, xtc_pid_t reply_to, uint64_t tag);
    int  (*idle)(void *dev);
    void (*set_owner)(void *dev, xtc_pid_t pid);
} EngineDeviceOps;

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
    /* One worker thread per device (2026-11-16, ROADMAP 5.4). device[0] is
     * cpu0: exclusive jobs and a batch core on the CPU. device[1] is gpu0
     * (NULL: none): a batch core whose last part is an accelerator's runs
     * there, so its submits never wait behind CPU work. The DeviceDone tag
     * names the device (engine.c ENGINE_TAG). */
#define ENGINE_MAX_DEVICES 2
    DeviceWorker             *device[ENGINE_MAX_DEVICES];
    const EngineDeviceOps    *device_ops;    /* NULL = device_worker_* on `device` */
    void                     *device_ctx[ENGINE_MAX_DEVICES];   /* the ops' devices, when device_ops is set */
    /* GPU steps (2026-11-12): the device thread submits and returns; a
     * fence-waiter proc on this loop parks on the step's sync_file with
     * xtc_accel_wait_fence (no OS thread held while the GPU runs) and tells
     * the engine; the device thread then collects the logits. NULL loop, or
     * a libxtc built without accel support: the device thread waits. */
    xtc_loop_t               *loop;
    /* The app registry (xtc_app_registry), with an xtc_reg_reaper running:
     * the engine registers itself as "engine" and its fence waiter as
     * "gpu-fence" (xtc_reg_put with XTC_REG_MONITOR, so a dead one's name
     * is dropped), and requests find the engine by name (engine_lookup). NULL (tests
     * without an app registry): `pid` below is used instead. */
    xtc_reg_t                *reg;
    int                       capacity;      /* units: --parallel slots, >= 1 */
    int                       max_waiting;   /* --queue-size (0 = 429 when busy) */
    int                       queue_timeout_s;
    int                       step_timeout_s;  /* hung device job limit; 0 = off */
    /* Called on the engine proc when a device job exceeds step_timeout_s;
     * NULL = engine_default_on_hang. The server spills its xtc_tail ring
     * first; tests substitute their own. */
    void                    (*on_hang)(struct EngineShared *sh, int64_t ran_ns);
    EngineExclusiveFn         run_exclusive;
    void                     *run_exclusive_ud;
    /* libxtc scheduling class the engine runs in (each incarnation sets it
     * on itself: a supervised child spec cannot carry one yet,
     * /tmp/libxtc-reports/05). NULL = the loop's plain FIFO class. */
    xtc_exec_class_t          sched_class;

    /* Engine-owned tables (jobs, queue, device state). Allocated by the first
     * engine_main, kept across restarts, freed by engine_shared_fini. */
    struct EngineState       *state;
    /* Admissions not yet taken by the engine: a lock-free stack that
     * survives an engine restart. (2026-11-10, found by tests/dst: an
     * ENGINE_ADMIT message in the mailbox of an engine that was killed was
     * lost, and its request waited forever.) */
    atomic_uintptr_t          inbox;   /* EngineJob * (the -std=c99 build has no _Atomic(T *)) */

    /* Published by the engine (read anywhere). pid: the engine's, kept for
     * readers without the registry (/debug/procs role labels, tests); a
     * killed engine's stays here until its successor stores its own. */
    xtc_atomic_pid_t          pid;
    atomic_int                in_use;        /* units held */
    atomic_int                waiting;       /* requests in the queue */
    atomic_llong              kv_committed;  /* batch core KV positions */
    atomic_int                cancelled_total;
    atomic_int                restarts;      /* engine incarnations after the first */
    xtc_atomic_pid_t          fence_waiter;  /* the GPU fence-waiter proc, or none (/debug/procs) */
    atomic_ullong             fence_waits;   /* GPU steps completed through a fence wait */
    atomic_int                recovering;    /* 1 between a restart and the device going idle */
    atomic_int                hung;          /* a device job passed step_timeout_s */
    atomic_int                pressure_drops; /* prompt stores dropped for memory pressure */
    /* Batched steps (one batch_core_iterate each): duration and rows (tokens
     * through the forward pass). hist_init'd by engine_main on first start. */
    Hist                      step_seconds;
    Hist                      step_rows;
    /* Device idle while the engine had work for it, from a step's
     * completion to the next submit (davros_device_idle_with_work_*):
     * per-gap histogram and running total. */
    Hist                      idle_gap;
    atomic_llong              idle_with_work_ns[ENGINE_MAX_DEVICES];
    atomic_int                shutdown;      /* sticky */
} EngineShared;

/* The engine proc body (an xtc_child_spec fn, TRANSIENT); arg is the
 * EngineShared. It returns after XTC_APP_SHUTDOWN_MSG once every admitted job
 * has finished. Started again after an abnormal exit, it recovers (above). */
void engine_main(void *arg);

/* Frees the engine's tables. After the app has stopped. */
void engine_shared_fini(EngineShared *sh);

/* Request side: hands job to the engine (job->requester set). The job joins
 * EngineShared.inbox, where whichever engine incarnation is alive takes it,
 * and an ENGINE_ADMIT message wakes the engine. From here until DONE /
 * REJECTED the job is the engine's. Returns 0, or -1 when the engine has
 * shut down (or, without a registry, no engine pid is published); the job is
 * then not queued. */
int engine_admit(EngineShared *sh, EngineJob *job);

/* Request side: sends kind (ENGINE_CANCEL_BY_ID or ENGINE_CLEAR_CACHES; id
 * may be NULL) to the engine and waits up to timeout_ns for its ENGINE_REPLY.
 * Returns the reply's ok (0/1), or -1 when the engine did not answer. The
 * engine is monitored for the call, so its death ends the wait at once.
 * Messages other than the reply stay in the caller's mailbox. */
int engine_call(EngineShared *sh, uint8_t kind, const char *id, int64_t timeout_ns);

/* Request side: the engine `old` went DOWN while it held our job (or, with
 * old XTC_PID_NONE, no engine is registered: it is between incarnations).
 * Waits (on the calling proc, up to timeout_ns) for "engine" to name a
 * different pid, monitors it and returns it; XTC_PID_NONE when none came (the
 * app is stopping). */
xtc_pid_t engine_wait_restart(EngineShared *sh, xtc_pid_t old, int64_t timeout_ns);

/* The engine's pid: xtc_reg_get(sh->reg, "engine"), else the last pid
 * the engine published (sh->pid): between a crash and the restart that is
 * the dead engine's, which a send or xtc_monitor reports at once.
 * XTC_PID_NONE only before the first engine started. Any thread. */
xtc_pid_t engine_lookup(EngineShared *sh);

/* Registers `name` -> pid in reg with xtc_reg_put(XTC_REG_MONITOR) (a no-op for NULL
 * reg). For procs of which one runs at a time (supervised children, the fence
 * waiter): a name still held by a predecessor the reaper has not dropped yet
 * is taken over. Without a reaper the name is registered unmonitored. Returns
 * 0 or -1. */
int engine_register_name(xtc_reg_t *reg, const char *name, xtc_pid_t pid);

/* Device thread, inside run_exclusive: queue a piece for the requester (sent
 * at once when its mailbox has room). Returns non-zero when the job should
 * stop (cancelled). */
int engine_job_piece(EngineJob *job, const char *piece);

/* 1 when the job was cancelled (poll from long-running exclusive work). */
int engine_job_cancelled(EngineJob *job);

/* The hang watchdog's default: log, xtc_dump to stderr, _exit(70). */
void engine_default_on_hang(EngineShared *sh, int64_t ran_ns);

#endif /* DAVROS_ENGINE_ENGINE_H */
