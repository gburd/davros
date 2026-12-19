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
    ENGINE_FENCE_WAIT,        /* engine -> fence waiter: EngineFenceMsg (wait on fence) */
    ENGINE_FENCE_DONE,        /* fence waiter -> engine: EngineFenceMsg (fence done; rc) */
    ENGINE_KV_LOADED,         /* checkpoint read -> engine: wake-up (reads in sh->kv_loaded) */
    ENGINE_QUEUED = 0x20,     /* engine -> request: EngineQueuedMsg */
    ENGINE_STARTED,           /* engine -> request: EngineJobMsg */
    ENGINE_PIECES,            /* engine/device -> request: kind byte, then NUL-separated pieces
                               * (in --isolate-engine's child, the job's link_id first) */
    ENGINE_DONE,              /* engine -> request: EngineJobMsg; the job is the request's again */
    ENGINE_REJECTED,          /* engine -> request: EngineJobMsg (job->reject_status/why) */
    ENGINE_REPLY              /* engine -> request: EngineReplyMsg */
};

typedef enum {
    ENGINE_JOB_EXCLUSIVE = 0,   /* takes every unit; runs whole on the device thread */
    ENGINE_JOB_BATCHED,         /* takes one unit; runs in the batch core */
    /* Exclusive, and one of a group: when it starts, the encoder jobs
     * queued right behind it start with it as riders (EngineJob.ride), and
     * the run_exclusive call of the first runs them all in shared passes
     * (embeddings, rerank and decisions of an encoder model). */
    ENGINE_JOB_ENCODER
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
    /* --max-queued-tokens (ROADMAP 3.6): the request's prompt tokens, counted
     * in the engine's prompt backlog from admission until the job has run
     * its prompt; 0: not counted and never refused for the backlog. */
    int               prompt_tokens;
    int               priority;          /* "priority": lower starts first; FIFO within one (0) */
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
    int               queued;            /* waiting in the queue */
    int               reject_status;     /* 429 | 503 with ENGINE_REJECTED */
    const char       *reject_why;
    int               retry_after_s;     /* a 503's Retry-After when > 0 (else 1) */
    char              reject_buf[160];   /* reject_why's text when the engine formats one */
    int               backlog;           /* counted in the engine's prompt backlog now (zero
                                          * it with the job: the engine clears it on exit) */
    int64_t           deadline_ns;       /* queue timeout (xtc_clock_mono), 0 = none */
    int64_t           run_deadline_ns;   /* exclusive work stops past this (xtc_clock_mono), 0 = none */
    /* Running exclusive: xtc_clock_mono when the job's work last moved on
     * (a forward pass ended; gp.progress points here), 0 = not since it
     * started. The hang watchdog counts from it (engine_job_progress). */
    atomic_llong      progress_ns;
    int               last_position;
    BatchCoreJob      core;              /* batched jobs: the core's view */
    /* Exclusive pieces not yet delivered (device thread while running). */
    char             *ex_out;
    size_t            ex_len, ex_cap;
    int               orphaned;          /* the request proc is gone; engine frees on finish */
    int               finishing;         /* finished; DONE/REJECTED not delivered yet */
    uint8_t           hb_kind;           /* ENGINE_DONE or ENGINE_REJECTED, once finishing */
    uint64_t          room_ref;          /* finishing, its mailbox full: the xtc_send_notify ref, 0 = none */
    int               started;           /* granted (holds units) */
    /* One sequence for both events: the engine admitted the job (it was
     * queued or started) at admit_seq and granted it at grant_seq. */
    long long         admit_seq;
    long long         grant_seq;
    EngineJob        *inbox_next;        /* EngineShared.inbox link (engine_admit) */
    EngineJob        *next;              /* engine's job list */
    EngineJob        *qnext;             /* queue: by priority, then admission */
    /* ENGINE_JOB_ENCODER: the next job of the group that started with this
     * one and runs in the first one's run_exclusive call (a NULL-terminated
     * list from the first; read by the device thread while it runs). */
    EngineJob        *ride;
    /* --isolate-engine (engine/engine_link.h): the parent's id for the job,
     * which every frame about it carries (0 in process), and in the parent
     * the child deaths it waited through unstarted. */
    uint64_t          link_id;
    int               link_deaths;
    /* Its --queue-timeout counted from the first admission (xtc_clock_mono,
     * 0 = none): a child's engine keeps it instead of starting a new one. */
    int64_t           link_deadline_ns;
};

typedef struct { uint8_t kind; EngineJob *job; } EngineJobMsg;
typedef struct { uint8_t kind; EngineJob *job; int position; } EngineQueuedMsg;
/* ENGINE_CANCEL names one job when job is set (the choices of an n > 1
 * request share their id), else the first live job with public_id. */
typedef struct { uint8_t kind; xtc_pid_t reply_to; char public_id[48]; EngineJob *job; } EngineCancelMsg;
typedef struct { uint8_t kind; int ok; } EngineReplyMsg;
typedef struct { uint8_t kind; DvFence fence; uint64_t tag; int rc; } EngineFenceMsg;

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
     * there, so its submits never wait behind CPU work. With several GPUs
     * in the layer pipeline (ROADMAP 5.6), device[1 + k] is gpu<k>, the
     * thread of the model's k-th GPU part. The DeviceDone tag names the
     * device (engine.c ENGINE_TAG). */
#define ENGINE_MAX_DEVICES 17
    DeviceWorker             *device[ENGINE_MAX_DEVICES];
    /* GPU steps (2026-11-12): the device thread submits and returns; a
     * fence-waiter proc on this loop parks on the step's sync_file with
     * xtc_accel_wait_fence (no OS thread held while the GPU runs), or on
     * the module's wait in libxtc's blocking pool where the device has no
     * pollable completion (DvHost.wait_offload), and tells the engine; the
     * device thread then collects the logits. NULL loop, or a libxtc built
     * without accel support: the device thread waits. */
    xtc_loop_t               *loop;
    /* The app registry (xtc_app_registry). The supervisor names each
     * engine incarnation "engine" (its child spec's reg_name); the engine
     * names its fence waiter "gpu-fence" ("<reg_name>.gpu-fence" for the
     * others of --engines N; XTC_REG_MONITOR: the app's reaper
     * drops a dead one's name). Requests find the engine by name
     * (engine_lookup). NULL (tests without an app registry): `pid` below
     * is used instead. */
    xtc_reg_t                *reg;
    /* The name its supervisor gives it in reg: "engine" when NULL. With
     * --engines N the others are "engine1" .. "engine<N-1>". */
    const char               *reg_name;
    char                      fence_name[40];  /* its GPU fence waiter's name (engine.c fence_name) */
    int                       capacity;      /* units: --parallel slots, >= 1 */
    int                       max_waiting;   /* --queue-size (0 = 429 when busy) */
    /* --max-queued-tokens (ROADMAP 3.6, 0 = off): a job with prompt_tokens
     * is refused 503 while this engine's prompt backlog (the prompt tokens
     * of its jobs that have not run their prompt yet) is at least this. */
    long long                 max_queued_tokens;
    int                       queue_timeout_s;
    /* Hung device job limit; 0 = off. A device job that runs this long
     * without progress is hung: a batched step from its submit, an
     * exclusive job from its last engine_job_progress (its submit when it
     * reported none), so a long request that keeps running is not. */
    int                       step_timeout_s;
    /* Called on the engine proc when a device job exceeds step_timeout_s;
     * NULL = engine_default_on_hang. The server spills its xtc_tail ring
     * first; tests substitute their own. */
    void                    (*on_hang)(struct EngineShared *sh, int64_t ran_ns);
    /* --isolate-engine: the device runs in a child process, so a hung job
     * ends with that process (on_hang kills it) and the engine restarts.
     * The watchdog then never sets `hung`, and checks again a timeout
     * after each on_hang; the server's on_hang exits 70 when a killed
     * process stays (dv_isolate_kill_child). */
    int                       isolated;
    /* Called on the engine proc once, when a failed step found its GPU
     * device lost (DvBackendOps.device_lost), after every request it ended
     * was handed its 503 (NULL: nothing more; the engine refuses every
     * request from then on). The server drains and exits 70. */
    void                    (*on_lost)(struct EngineShared *sh);
    /* --isolate-engine: when the device process now running came up (an
     * xtc_clock_mono time, 0 while none runs; NULL: always live). A device
     * job submitted during a restart reaches the device only then, so the
     * hang watchdog counts its time from the later of the two: the new
     * process's start is not step time, and a step that hangs on the new
     * process is still killed a --step-timeout after it reached it. */
    int64_t                 (*device_live_since)(void);
    /* Called on the engine proc once a drain has finished every job and
     * the devices are idle, before the engine returns (NULL: nothing). The
     * server writes its shutdown KV checkpoints here (ROADMAP 3.15). */
    void                    (*on_drained)(struct EngineShared *sh);
    /* Called on the engine proc whenever the KV caches may have changed
     * and no device job runs for them: after a batch core step is
     * collected, after an exclusive job (slot 0's KV), after the caches
     * are cleared, after a restart's reset (NULL: nothing). The server
     * forwards the block events to api/kv_events. */
    void                    (*on_kv_events)(struct EngineShared *sh);
    /* --placement auto's choice for a model the GPU does not hold whole
     * (row 5-25): its mode and predicted step seconds. After the first
     * ENGINE_PRED_STEPS batch core steps the engine logs them beside the
     * served step (NULL mode: nothing logged). A server with no batch core
     * (--parallel 1 on the CPU alone) steps none, and logs nothing. */
    const char               *auto_mode;
    double                    auto_pred_step;
    EngineExclusiveFn         run_exclusive;
    void                     *run_exclusive_ud;
    /* libxtc scheduling class of the engine's GPU fence waiter (the
     * engine's own comes from its child spec). NULL = the loop's plain
     * FIFO class. */
    xtc_exec_class_t          sched_class;
    /* --isolate-engine's child (engine/engine_link.h): every job's
     * requester is the one parent link, so ENGINE_PIECES names its job:
     * the kind byte, then the job's link_id (8 bytes), then the pieces. */
    int                       link_child;
    /* --isolate-engine's parent: the link that stands for this engine, and
     * the engine's index in it (NULL in process). engine_counters() reads
     * the child's snapshot through it. */
    struct EngineLink        *link;
    int                       link_index;

    /* Engine-owned tables (jobs, queue, device state). Allocated by the first
     * engine_main, kept across restarts, freed by engine_shared_fini. */
    struct EngineState       *state;
    /* Admissions not yet taken by the engine: a lock-free stack that
     * survives an engine restart. (2026-11-10, found by tests/dst: an
     * ENGINE_ADMIT message in the mailbox of an engine that was killed was
     * lost, and its request waited forever.) */
    atomic_uintptr_t          inbox;   /* EngineJob * (the -std=c99 build has no _Atomic(T *)) */
    /* Checkpoint reads done (EngineFetch, engine.c), likewise: a read that
     * finishes while the engine restarts reaches its successor. */
    atomic_uintptr_t          kv_loaded;

    /* Published by the engine (read anywhere). pid: the engine's, kept for
     * readers without the registry (tests); a killed engine's stays here
     * until its successor stores its own. */
    xtc_atomic_pid_t          pid;
    atomic_int                in_use;        /* units held */
    atomic_int                waiting;       /* requests in the queue */
    atomic_llong              kv_committed;  /* batch core KV positions */
    atomic_llong              queued_tokens; /* the prompt backlog (--max-queued-tokens) */
    atomic_int                cancelled_total;
    atomic_ullong             fence_waits;   /* GPU steps completed through a fence wait */
    atomic_ullong             fence_signalled;  /* tag of the last fence the waiter saw signal, set before it reports */
    atomic_ullong             fence_failed;     /* tag of the last fence wait that timed out or failed, likewise */
    atomic_int                recovering;    /* 1 between a restart and the device going idle */
    atomic_int                hung;          /* a device job passed step_timeout_s */
    atomic_int                lost;          /* a GPU device was lost (sticky; 5-132) */
    atomic_int                pressure_drops; /* prompt stores dropped for memory pressure */
    atomic_llong              admit_waits;    /* engine_admit wake sends that waited > 10 ms */
    /* Device idle while the engine had work for it, from a step's
     * completion to the next submit (davros_device_idle_with_work_*):
     * running total. Each gap, and each batched step's duration and rows,
     * go to davros_stats (runtime/rt_stats.h). */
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
 * Parks the calling proc in xtc_reg_whereis_wait (up to timeout_ns) until
 * "engine" names a different live pid, monitors it and returns it;
 * XTC_PID_NONE when none came (the app is stopping or gave up), once the
 * engine has shut down, or without an app registry. */
xtc_pid_t engine_wait_restart(EngineShared *sh, xtc_pid_t old, int64_t timeout_ns);

/* The engine's registry name (EngineShared.reg_name, "engine" by default). */
const char *engine_name(const EngineShared *sh);

/* The engine's pid: xtc_reg_get(sh->reg, engine_name(sh)), else the last pid
 * the engine published (sh->pid): between a crash and the restart that is
 * the dead engine's, which a send or xtc_monitor reports at once.
 * XTC_PID_NONE only before the first engine started. Any thread. */
xtc_pid_t engine_lookup(EngineShared *sh);

/* Device thread, inside run_exclusive: queue a piece for the requester (sent
 * at once when its mailbox has room). Returns non-zero when the job should
 * stop (cancelled). */
int engine_job_piece(EngineJob *job, const char *piece);

/* 1 when the job was cancelled (poll from long-running exclusive work). */
int engine_job_cancelled(EngineJob *job);

/* Exclusive work that must not outrun the hang watchdog (--step-timeout)
 * calls engine_job_limit_run when it starts: the job may then run for half
 * of step_timeout_s (no limit when it is 0). It polls
 * engine_job_should_stop: 0 to go on, ENGINE_STOP_CANCELLED, or
 * ENGINE_STOP_DEADLINE once that time has passed. The poll is safe from
 * any thread (the thread pool's too). */
#define ENGINE_STOP_CANCELLED 1
#define ENGINE_STOP_DEADLINE  2
void engine_job_limit_run(EngineJob *job, int step_timeout_s);
int engine_job_should_stop(EngineJob *job);

/* Device thread, inside an exclusive job: its work moved on (a forward
 * pass ended), so the hang watchdog counts --step-timeout from now.
 * generate_ex reports through job->gp.progress, which the engine points at
 * job->progress_ns; other long exclusive work calls this. */
void engine_job_progress(EngineJob *job);

/* The hang watchdog's default: log, xtc_dump to stderr, _exit(70). */
void engine_default_on_hang(EngineShared *sh, int64_t ran_ns);

#endif /* DAVROS_ENGINE_ENGINE_H */
