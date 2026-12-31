#ifndef DAVROS_ENGINE_ENGINE_LINK_H
#define DAVROS_ENGINE_ENGINE_LINK_H

/*
 * engine/engine_link — the engine across a process boundary
 * (docs/design/engine-process.md sections 2 and 3, 2026-12-19).
 *
 * Under --isolate-engine the engines run in a child process. Two procs
 * carry the engine's messages between the processes, one at each end, and
 * neither the engine nor a request proc knows they are there:
 *
 *   - In the parent, the engine link (engine_link_main) takes the engine's
 *     place: a supervised child registered under each engine's name, which
 *     drains each engine's EngineShared.inbox as engine.c does. So
 *     engine_admit(), engine_lookup(), engine_wait_restart() and
 *     engine_call() work unchanged, and a request proc gets the ENGINE_*
 *     messages it gets in process, with its own EngineJob * in them. The
 *     link writes each admitted job as a JobSpec (engine/job_spec.h) into an
 *     EP_ADMIT frame and turns the child's frames back into messages.
 *   - In the child, the child root (engine_child_root) builds a job from
 *     each EP_ADMIT and admits it to its engine with requester the parent
 *     link (engine_child_link), which every ENGINE_* message for every job
 *     then reaches. The parent link coalesces what its mailbox holds into
 *     one frame of records and sends it.
 *
 * A frame is a run of records, each [kind u8][engine u8][pad u16][len u32]
 * [job id u64] then len payload bytes padded to 8. The job id is the
 * parent's EngineJob.link_id, never reused within the parent's life. The
 * transport is a function pair: engine_link_ops_t's send (parent to child)
 * and engine_child_ops_t's send (child to parent). The server's are
 * xtc_xproc's; the simulator's (tests/dst/engine.c) are messages between
 * procs of one process.
 *
 * Order and the child's death. Each direction keeps its frames in order,
 * and the parent learns of the child's death only after its last frame
 * (xtc_xproc_recv_from's contract; the simulator keeps the same). The link
 * then answers what the dead child held: a job the parent saw start gets
 * the retryable 503 ("The engine restarted; retry the request"), as a
 * restart in process gives; a job that had not started keeps its place and
 * goes to the next child, in priority and then admission order; a job that
 * was in the child unstarted at two deaths in a row gets a 503 of its own
 * ("the engine process died twice while this request was queued"). Then
 * the link exits abnormally, so its supervisor's intensity and backoff
 * govern child restarts; the link's tables (EngineLinkState) outlive its
 * incarnations as EngineShared.state does the engine's. While no child has
 * said hello, the link holds new jobs as the engine queues them while it
 * recovers: up to --queue-size, told their position, expired at
 * --queue-timeout.
 */

#include "engine/engine.h"
#include "engine/job_spec.h"

#include <xtc.h>
#include <xtc_reg.h>
#include <stddef.h>
#include <stdint.h>

/* Record kinds. Parent to child: */
enum {
    EP_ADMIT = 0x40,   /* payload: a JobSpec */
    EP_CANCEL,         /* the job's client left or its request proc died */
    EP_CALL,           /* payload: EpCall, answered by EP_REPLY */
    EP_SHUTDOWN,       /* the app's drain: the child's engines drain and it exits */
    /* Child to parent: */
    EP_HELLO = 0x50,   /* payload: EpHello; the child serves */
    EP_QUEUED,         /* payload: int32 position */
    EP_STARTED,        /* payload: EpStarted */
    EP_PIECES,         /* payload: the ENGINE_PIECES bytes after the kind byte */
    EP_DONE,           /* payload: EpDone */
    EP_REJECTED,       /* payload: EpRejected */
    EP_REPLY,          /* payload: EpReply */
    EP_SNAPSHOT,       /* payload: EpSnapshot */
    EP_CONFIG,         /* payload: the child's /v1/config document (JSON), once per child */
    EP_TEXT,           /* payload: a text call's answer (EP_TEXT_CALL's tag as the id) */
    EP_SENT,           /* a frame's first record: id = the child's xtc_clock_mono at the send */
    EP_CHUNK = 0x5F,   /* either way: a piece of a frame past the channel's cap; id = its length */
    /* Parent to child: */
    EP_TEXT_CALL = 0x48  /* payload: one byte, what (EP_TEXT_METRICS); answered by EP_TEXT */
};

#define EP_TEXT_METRICS 1   /* the child's /metrics page (its registry and device mirrors) */
#define EP_TEXT_SERVED  2   /* its served models' devices (served_models_child_text) */
#define EP_TEXT_PROMPT_CACHE 3   /* GET /v1/prompt_cache's body (api_prompt_cache_json) */
/* State calls (engine_link_state): the body is the key (a NUL-terminated
 * name), then what the change needs. */
#define EP_STATE_FIRST       16
#define EP_STATE_LORA_LOAD   16   /* key the adapter's name, then model, path, replace */
#define EP_STATE_LORA_UNLOAD 17   /* key the adapter's name, then model */
#define EP_STATE_MODEL_LOAD  18   /* key the served model's name, then its load spec */
#define EP_STATE_MODEL_UNLOAD 19  /* key the served model's name */
#define EP_STATE_REPLAY      0x80 /* or'd in when a new child replays the call */

#define EP_MAX_ENGINES 32     /* the engines one child runs (--engines N, then served models) */
#define EP_FIRST_SERVED 16    /* the link index of the first served model's engine */
#define EP_MAX_GROUPS  BATCH_CORE_MAX_GROUPS   /* batch core groups a snapshot counts */
#define EP_PROTOCOL    1

/* The child's hello: what the parent's server reads of the engines that is
 * fixed for the child's life (its /v1/config, a job's kind, the slots). */
typedef struct {
    uint32_t protocol;
    int32_t  n_engines;
    int32_t  capacity[EP_MAX_ENGINES];
    int32_t  has_core;        /* engine 0 has a batch core: chat jobs are batched */
    int32_t  slots;           /* ApiContext.parallel_slots */
    int32_t  kv_block, groups, paged, admission, drafts, drafts_mtp;
    int32_t  prefill_floor, prefill_off;
    int32_t  spec_ngram;      /* --spec as the child resolved it (auto: by its parts) */
    int32_t  spec_draft;      /* ApiContext.spec_draft: the batch core drafts with a draft model */
    int32_t  pool_rows;       /* engine 0 pools prompt-only rows beside generation (no parts) */
    /* Each engine's context in tokens as the child sized it (0: none):
     * the primary's at 0, the --serve-model models' from EP_FIRST_SERVED. */
    int32_t  seq_len[EP_MAX_ENGINES];
    int64_t  kv_budget;       /* ApiContext.parallel_kv_budget: one engine's KV budget (/load) */
    char     spec_note[96];   /* batch_core_spec_note(), "" for none */
} EpHello;

/* A call into the child: ENGINE_CANCEL_BY_ID or ENGINE_CLEAR_CACHES on
 * every engine of the child (a request names one engine, but every name
 * reaches the one link), answered with the engines' replies combined: a
 * cancel is 1 when one engine had the id, a clear when every engine
 * cleared; -1 when they did not answer in time. The record's job id is
 * the call's tag. */
typedef struct { uint8_t kind; uint8_t pad[7]; char public_id[48]; int64_t timeout_ns; } EpCall;
typedef struct { int32_t ok; int32_t pad; } EpReply;

/* What a finished job hands back. */
typedef struct {
    GenerationStats stats;
    BestOfResult    best_of_result;
    MctsResult      mcts_result;
} EpDone;

typedef struct { int32_t status; int32_t retry_after_s; char why[160]; } EpRejected;

/* The child engine's sequences for the job (EngineJob.admit_seq and
 * grant_seq) and the units it holds. */
typedef struct { long long admit_seq, grant_seq; int32_t units, pad; } EpStarted;

/* What the server reads of one engine without a message (docs/design/
 * engine-process.md section 4): EngineShared's published atomics and the
 * batch core's counters, filled from the engine in process by
 * engine_snapshot_fill() and, under isolation, sent by the child as
 * EP_SNAPSHOT at most every EP_SNAPSHOT_NS while it holds work, at once
 * when a state flag changes, and once a second when idle. */
typedef struct {
    int32_t   in_use, waiting, capacity, recovering, hung, lost, shutdown, pressure_drops;
    int64_t   kv_committed, queued_tokens, admit_waits, cancelled_total, fence_waits;
    int64_t   preemptions, spec_proposed, spec_accepted, kv_disk_skips;
    int64_t   kv_waits, kv_peak;   /* batch_core_kv_waits(), batch_core_kv_peak() */
    int64_t   prefill_rows, prefill_declined, prefill_chunks[2];
    int64_t   demotes[5];   /* BatchCoreDemotes: done, abandoned, lost, wasted, refused */
    int64_t   idle_with_work_ns[ENGINE_MAX_DEVICES];
    int32_t   n_groups, pad;
    int64_t   started[EP_MAX_GROUPS];   /* batch_core_started() per group (data placement) */
} EpEngineSnap;

typedef struct {
    int64_t       sent_ns;   /* the child's xtc_clock_mono at the send */
    int32_t       n_engines, seq;
    int32_t       restarts;  /* engine procs the child's supervisor restarted */
    int32_t       kv_unwritten;   /* kvstore_unwritten(); 0 from a build without it */
    EpEngineSnap  eng[EP_MAX_ENGINES];
} EpSnapshot;

#define EP_SNAPSHOT_NS (100LL * 1000 * 1000)

/* Fills one engine's snapshot from the engine itself (any thread). */
void engine_snapshot_fill(const EngineShared *sh, EpEngineSnap *s);

/* What the server reads of an engine's batch core (its counters, which
 * EngineShared does not publish): from the core in process, from the
 * child's last snapshot under --isolate-engine (EngineShared.link; zero
 * while no child serves). Any thread. */
void engine_counters(const EngineShared *sh, EpEngineSnap *out);

/* ── The parent's side ────────────────────────────────────────────────── */

/* What the server gives the link. NB: every function runs on the link's
 * proc (a fiber of the server's loop). */
typedef struct engine_link_ops {
    /* Sends one frame to the child: 0, or -1 when the channel is gone (the
     * child's death follows). May park the calling fiber. */
    int  (*send)(void *ud, const void *frame, size_t len);
    /* Starts a child and returns the pid its frames come from, as
     * ordinary messages to the calling proc, which also gets that pid's
     * DOWN after the last of them (start arranges both); XTC_PID_NONE
     * when no child could start. A transport that can tell when the
     * child's end of the channel closed sends libxtc's end notice
     * (xtc_xproc_end_info) from that pid, between the two. */
    xtc_pid_t (*start)(void *ud);
    /* Ends the child (the link is exiting). */
    void (*stop)(void *ud);
    /* Fills the JobSpecRefs of a job the request built. */
    void (*refs)(void *ud, const EngineJob *job, JobSpecRefs *refs);
    /* Copies a DONE's results into the request's job (the stats, best-of,
     * tree search, and the out_len bytes of the job's own outputs that
     * follow the EpDone, as engine_child_ops_t.output wrote them); NULL:
     * engine_link's default, which copies the EpDone's. */
    void (*done)(void *ud, EngineJob *job, const EpDone *d, const void *out, size_t out_len);
    /* A served model's engine left the link (engine_link_set_engine()
     * with NULL): the link holds no pointer to sh any more, so the server
     * may free it. Must not park. */
    void (*left)(void *ud, EngineShared *sh);
    void  *ud;
    /* 1 while the child, though it stopped sending, must not be ended:
     * the kernel is writing its core, which the kill would cut, or the
     * child is in its exit. NULL: never. Asked only by a link with
     * stuck_ns set. Must not park. */
    int  (*keep)(void *ud);
} engine_link_ops_t;

/* What one link serves: the parent-side EngineShared of each engine (the
 * ones request procs admit to), in engine order. */
typedef struct EngineLink {
    EngineShared             *eng[EP_MAX_ENGINES];
    int                       n_eng;
    const engine_link_ops_t  *ops;
    xtc_reg_t                *reg;              /* names each engine (the app's) */
    struct EngineLinkState   *state;            /* allocated by the first incarnation */
    /* The served models' engines the server wants at each index from
     * EP_FIRST_SERVED up (EngineShared *, 0: none), as opposed to eng[],
     * the ones the link serves now: each incarnation makes eng[] match at
     * its start and before each message it handles, so a change made
     * while no link runs is not lost. */
    atomic_uintptr_t          served[EP_MAX_ENGINES];
    /* Published: */
    atomic_int                child_up;         /* the current child said hello */
    atomic_int                child_deaths;
    atomic_llong              held;             /* jobs held for the next child */
    /* The child's /v1/config document (EP_CONFIG, char *), 0 until one
     * came. A new child's replaces it; the replaced ones are kept until
     * engine_link_fini(), so a reader's pointer stays valid (one document
     * per child start, a few KiB each). */
    atomic_uintptr_t          config_doc;
    struct EpConfigOld       *config_old;
    /* The first child's hello (kept across restarts: a new child runs the
     * same configuration). The listener builds the server's slots, engines
     * and contexts from it once; what a child sizes at its own start and
     * the server only reports is kept per child, below. */
    EpHello                   hello;
    atomic_int                have_hello;
    atomic_int                child_slots;      /* the current child's hello's slots */
    /* The last hello's kv_budget (/load): the current child's, and while
     * none is up the one before it. */
    atomic_llong              child_kv_budget;
    atomic_int                start_failed;     /* the first child died before its hello */
    /* The current child's last snapshot (snap_seq even: stable; odd: being
     * written), zeroed at each child's death. Read with
     * engine_link_snapshot(). */
    atomic_uint               snap_seq;
    EpSnapshot                snap;
    /* The longest a child that said hello may send nothing before
     * child_silent is set (0: never); the server sets it. A child sends a
     * snapshot at least once a second, so silence means it stopped (a
     * SIGSTOP, a wedged loop, a core written with no end notice before
     * it): /ready reads child_silent, since such a child's end comes only
     * after its reaping. */
    int64_t                   silence_ns;
    atomic_int                child_silent;
    /* The longest a child may stay unreaped after the link saw it stop (the
     * end of its channel, or child_silent) before the link ends it with
     * ops->stop (0: never); the server sets it. */
    int64_t                   stuck_ns;
    const char               *kv_dir;   /* --kv-disk-dir, for link_at_exit()'s line; or NULL */
} EngineLink;

/* A consistent copy of the link's last snapshot (any thread); 0, or -1 when
 * no child has sent one since its start. */
int engine_link_snapshot(EngineLink *l, EpSnapshot *out);

/* A copy (malloc'd) of the last child's /v1/config document, or NULL. */
char *engine_link_config(EngineLink *l);

/* Asks the current child for text (EP_TEXT_METRICS) and waits up to
 * timeout_ns for it: the malloc'd answer, or NULL when no child serves or
 * it did not answer in time. From a proc (it parks), not the link's. */
char *engine_link_text(EngineLink *l, uint8_t what, int64_t timeout_ns);

/* A state call: asks the current child to change what it serves (what,
 * >= EP_STATE_FIRST: load or unload a LoRA adapter or a served model; body
 * the request, n bytes) and waits up to timeout_ns for its answer, the
 * malloc'd text engine_child_state wrote, or NULL when no child serves or
 * it did not answer in time; NULL comes at once while no child serves,
 * never after the whole timeout. An unload made while no child serves, or
 * whose child died before answering, is done by the replay list alone and
 * answers "+". One that succeeded (the answer starts with
 * '+') is kept on the link's replay list with that body, and every later
 * child runs the list, in order, before its first request (replay_drop
 * names the earlier call a later one undoes, by its what and key, a
 * NUL-terminated name that starts the body). From a proc, not the link's. */
char *engine_link_state(EngineLink *l, uint8_t what, const void *body, size_t n,
                        int64_t timeout_ns);

/* The child: renders the answer to a text call, or makes a state call's
 * change (malloc'd, or NULL), what with EP_STATE_REPLAY when the call is
 * one a new child replays. Runs on a proc of its own in the child (a
 * replayed call on the root, before any job); a state call may run on the
 * blocking pool from there. */
extern char *(*engine_child_text)(uint8_t what, const void *body, size_t n);

/* The child: its /v1/config document, sent once after the hello (NULL:
 * none). Set before the root runs; the result is freed by the caller. */
extern char *(*engine_child_config_json)(void);

/* The link proc's body (an xtc_child_spec fn, TRANSIENT, in each engine's
 * place); arg is the EngineLink. Returns after XTC_APP_SHUTDOWN_MSG once
 * the child has drained; after the child's death it exits abnormally. */
void engine_link_main(void *arg);

/* Frees the link's tables. After the app has stopped. */
void engine_link_fini(EngineLink *l);

/* A served model's engine joins the link at index k (>= EP_FIRST_SERVED),
 * so request procs admit to sh as to any engine, or leaves it (sh NULL).
 * Any thread: the link makes the change before the next message it
 * handles, or at its next start when none runs; after a leave it calls
 * ops->left() with the engine that left, and until then the server must
 * keep that EngineShared, and index k, for it. */
void engine_link_set_engine(EngineLink *l, int k, EngineShared *sh);

/* ── The child's side ─────────────────────────────────────────────────── */

typedef struct {
    /* Sends one frame to the parent: 0, or -1 (the parent is gone). May
     * park the calling fiber. */
    int  (*send)(void *ud, const void *frame, size_t len);
    /* Builds a job from a read spec (the server's request structs); NULL
     * when it cannot. job_spec_read() has filled *spec, and spec->link_id
     * is the parent's id; the builder owns the returned job, which
     * job_free releases. */
    EngineJob *(*build)(void *ud, int eng, const EngineJob *spec, JobSpecRead *rd);
    void (*job_free)(void *ud, EngineJob *job);
    /* A finished job's outputs besides the EpDone (an encoder job's
     * vectors or scores), as a malloc'd buffer in *out (NULL: none); NULL
     * when the server's jobs have none. */
    void (*output)(void *ud, const EngineJob *job, void **out, size_t *len);
    void  *ud;
} engine_child_ops_t;

typedef struct EngineChild {
    EngineShared             *eng[EP_MAX_ENGINES];   /* the child's engines */
    int                       n_eng;
    const engine_child_ops_t *ops;
    xtc_pid_t                 link_pid;   /* the parent link, once it runs */
    struct EngineChildState  *state;
} EngineChild;

/* The child fills the fixed part of its hello (EpHello beyond protocol,
 * n_engines and capacity); NULL: nothing more. Set before the root runs. */
extern void (*engine_child_hello_fill)(EpHello *h);
/* The child's count of engine-proc restarts within it (each snapshot's
 * restarts); NULL: 0. Set before the root runs. */
extern int (*engine_child_restarts)(void);
/* The child's kvstore_unwritten() (each snapshot's kv_unwritten); NULL: 0,
 * never busy. Set before the root runs. */
extern int (*engine_child_unwritten)(int *busy);

/* The child's root: receives the parent's frames (as xtc_recv messages:
 * one frame each) and admits, cancels and calls. arg is the EngineChild;
 * it spawns the parent link on its own loop and sends EP_HELLO through it
 * once every engine runs. Returns at XTC_APP_SHUTDOWN_MSG after the engines
 * have drained, or when the parent link dies. */
void engine_child_root(void *arg);

/* The parent link's body (spawned by engine_child_root). */
void engine_child_link(void *arg);

/* Child side, for the builder's job_free: what a job read from a spec
 * keeps (JobSpecRead) is freed with it. */
void engine_child_fini(EngineChild *c);

#endif /* DAVROS_ENGINE_ENGINE_LINK_H */
