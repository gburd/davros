#ifndef DAVROS_ENGINE_BATCH_CORE_H
#define DAVROS_ENGINE_BATCH_CORE_H

/*
 * engine/batch_core — the --parallel N iteration-level scheduler (Phase 23
 * stage 2b), without threads (2026-11-09, libxtc migration P2).
 *
 * N slots, each a RunState plus its own prefix cache; their KV lives in one
 * shared block pool (kv_cache/kv_pool.h), blocks taken as a sequence grows,
 * or, where the pool does not apply, in each slot's own cache. Each
 * iteration admits waiting jobs that fit (prompt preparation, slot pick by
 * longest cached prefix, KV budget with idle-slot eviction), runs one
 * forward pass over every active job of a group (decode rows first, then
 * prompt chunks), and moves finished jobs to the done list. Jobs run the
 * same GenSession code as generate_ex(), so text is identical to
 * sequential serving.
 *
 * Paged KV (2026-11-17, ROADMAP 3.3): a job starts once the pool has
 * blocks for its prompt; when a running job's next row finds no free
 * block, the newest-admitted running job is preempted, as in vLLM, even
 * when its rows are already planned for this step (they are taken back
 * out), and the asking job itself only when it is the newest. Its blocks
 * go back (the full ones stay in the block cache), it waits ahead of every
 * new job, a staged one included, and when it starts again its KV is
 * recomputed (cached blocks first) and it goes on with the same tokens.
 *
 * Groups and devices (2026-11-16, ROADMAP 5.4; N groups 2026-11-29, 5.6).
 * With device parts, the active jobs form one group, or up to one per part
 * (opt.groups, the layer pipeline): each group has its own rows and hidden
 * states, so while the GPU runs group 0's last layers the CPU runs group
 * 1's first ones, and over four GPUs four groups keep all four busy. A job
 * joins the group with the fewest jobs when it starts; a boundary moves
 * jobs to keep the groups within one of each other. Each part belongs
 * to a device (opt.device[]); batch_core_run(g, d) runs group g's stages
 * on device d's thread, and batch_core_next tells the engine which device
 * group g needs next.
 *
 * Threading: the engine proc owns the core; device threads run
 * batch_core_run, at most one per group and one per device at a time (the
 * engine's hand-off orders them). The slot table, admission and sampling
 * belong to the group's iteration boundary, which runs on the last part's
 * device only, so with two groups they still run on one thread. The engine
 * adds jobs (batch_core_add, a lock-free stack) and takes finished ones
 * (batch_core_take_done) at any time; it reads a job's pieces and resets
 * caches only while no device job runs.
 */

#include "backend/backend.h"
#include "transformer/gen_session.h"
#include "kv_cache/prefix_cache.h"
#include "kv_cache/prompt_store.h"
#include "kv_cache/kv_pool.h"
#include <stdatomic.h>

typedef struct {
    int       n_slots;           /* concurrent requests (>= 2 to be useful) */
    int       max_batch_rows;    /* rows per forward pass (decode + prefill chunk) */
    long long kv_budget_tokens;  /* positions all slots may hold together; 0 = no limit */
    /* Device parts (backend/backend.h, 2026-11-15), in layer order: when
     * n_parts > 0 every step runs part 0 .. n_parts - 1, each feeding its
     * hidden states to the next, and the last part's logits go to the
     * sessions. Each part keeps the KV of its layers, one region per slot
     * (created with n_slots slots and max_batch_rows rows). Prompt
     * snapshots (PromptStore) are not used: they copy host KV. The arrays
     * must outlive the core. n_parts 0: the CPU forward pass directly. */
    const DvBackendOps *const *ops;
    DvPart *const *part;
    int       n_parts;
    int       host_experts;      /* the part is a MoE split's (dv_keeps_prompt_rows) */
    /* The engine device (0 cpu0, 1 + k gpu<k>) each part runs on (NULL:
     * all on device 0), and the groups: 1, or 2 up to n_parts (and
     * BATCH_CORE_MAX_GROUPS) for the layer pipeline (parts on two or more
     * devices: G groups run up to G stages at once). Only the last part's
     * stage is left in flight for the engine's fence waiter
     * (batch_core_run's may_fence); an earlier GPU part's fence is waited
     * for on its own device thread. */
    const int *device;
    int       groups;
    /* groups > 1: jobs spread over the groups (each new one to the group
     * with the fewest) only once this many are active (0: from the first);
     * below it the pipeline does not pay and every job runs in group 0,
     * and a group alone with jobs runs every stage on the last part's
     * device thread, one part after the other. */
    int       pipe_min_jobs;
    /* Rows by speed (2026-11-16, ROADMAP 5.4 data mode): routes > 1 splits
     * the parts into `routes` independent copies of the model, route r
     * being parts [route_part[r], route_part[r + 1]) (route_part[routes] =
     * n_parts) and slots [route_slot[r], route_slot[r + 1]) (route_slot
     * [routes] = n_slots). Each route is a group of its own (groups is
     * ignored); a part's slot index is the core's minus route_slot[r]. A
     * request goes to the route where one more row adds the most tokens
     * per second when it starts, or, when the gains are close and no idle
     * route would wake, to the one whose slot holds more of its prompt
     * (placement_pick_route_cached), and stays there (its KV lives there).
     * route_t1[r] / route_tn[r]: that route's step seconds at 1 row and at
     * route_probe_rows rows, measured at startup; the step times measured
     * since scale them. */
    int        routes;
    const int *route_part;
    const int *route_slot;
    const double *route_t1, *route_tn;
    int        route_probe_rows;
    /* route_drag[r] (NULL: none): how much slower the other routes step
     * while route r runs (1.18: 18% slower), from the startup probe with
     * every device running at once. A route's first job is charged that
     * loss on the others' current throughput. */
    const double *route_drag;
    /* Paged KV (ROADMAP 3.3a, 2026-11-17): positions per block of the
     * slots' shared KV pool (a power of two; 0: BATCH_CORE_KV_BLOCK_DEFAULT;
     * -1: every slot keeps a whole contiguous context). The pool holds
     * kv_budget_tokens positions (at least one context, at most n_slots
     * contexts; on disk with --kv-offload). With device parts the pool
     * is the parts' block allocator only, holding no KV (every part has
     * kv_budget_tokens / DV_KV_BLOCK blocks of its own, batch_core_paged);
     * parts that do not page keep contiguous slots. */
    int        kv_block_size;
    /* Paged, --prompt-cache-admit second: the block cache evicts blocks
     * seen once before any seen twice (kv_cache/kv_pool.h,
     * kv_pool_admit_second). 0: one LRU of cached blocks. */
    int        admit_second;
    /* Sequences that get rows in one step, at most (0: every running one;
     * --max-seqs, ROADMAP 3.6), oldest first as every step: decode rows,
     * then prompt chunks, up to max_batch_rows rows. */
    int        max_seqs;
    /* A step that has decode rows carries at most this many rows (decode
     * and draft rows first; a waiting prompt's chunk takes what is left,
     * at least one row), so a long prompt does not stretch the gap between
     * a reply's tokens (--prefill-budget, ROADMAP 3.6, row 3-52). A step
     * of prompt rows only still takes max_batch_rows. 0: no budget. */
    int        prefill_budget;
    /* Admission (--admission, ROADMAP 3.6). BATCH_CORE_ADMIT_ESTIMATE: a
     * paged job starts once the pool has blocks for its prompt and grows
     * block by block; when a block runs out the newest running job is
     * preempted. BATCH_CORE_ADMIT_RESERVE: a job starts only when the pool
     * holds its prompt plus max_tokens beside what every running job may
     * still grow to, so no job is ever preempted (slower to admit, never
     * recomputed). Contiguous slots reserve whatever this says. */
    int        admission;
    /* Speculative decoding (ROADMAP 3.7, --spec-tokens): the most draft
     * rows a job may add after its decode row in one step (its
     * GenerationParams.spec_tokens, up to this). Each step drafts as
     * deep as pays on the measured step times and acceptance rates
     * (engine/spec_policy.h), from none to this. 0: none. */
    int        spec_tokens;
    /* A draft model (--draft-model with --server, ROADMAP 3.7): when set,
     * draft tokens come from it instead of prompt lookup: each slot keeps
     * the draft's KV of its sequence, and at each step the draft catches
     * up on the tokens it lacks and proposes spec_tokens tokens (greedy),
     * batched over every slot that drafts. Same vocabulary as the model;
     * not a recurrent model. Must outlive the core. NULL: none. */
    const Config             *draft_cfg;
    const TransformerWeights *draft_w;
    const MoEConfig          *draft_mc;
    /* The draft's own SIMD pool (--draft-threads): with it the draft also
     * runs beside a CPU part, whose forward pass holds the core's pool
     * on another thread. NULL: the draft runs only where the plan thread
     * has the core's pool to itself. Must outlive the core. */
    ThreadPool               *draft_tp;
    /* A DFlash draft that runs on the one part's device (row 3-134: the
     * part's draft_create took it): its context rows and block passes go
     * to the part's draft_ctx and draft_block instead of the CPU, and the
     * slots keep no draft state of their own. 0: the CPU runs the draft. */
    int                       draft_on_part;
    /* A prefill device (ROADMAP 5.7, engine/prefill_dev.h): with no device
     * parts (the CPU forward pass), a step's prompt chunk of at least the
     * floor's rows (one sequence, at most prefill_max_rows) runs on
     * prefill_part instead, its KV written into the slot's RunState, while
     * the step's other rows run on the CPU. The floor is prefill_min_rows
     * until it is measured, then 1 to prefill_max_rows
     * (batch_core_prefill_floor). One chunk a step, the
     * oldest job's. A chunk the part declines (its graph not compiled yet)
     * runs on the CPU. NULL: none. */
    const DvBackendOps *prefill_ops;
    DvPart             *prefill_part;
    int                 prefill_min_rows, prefill_max_rows;
    /* The CPU's prompt step at start, w + k r seconds for k rows (r 0:
     * not probed): the CPU's side of the device's floor until served
     * prompt steps refine it (row 5-47). */
    double              prefill_cpu_w, prefill_cpu_r;
    /* --placement auto (row 5-48): while the device's measured chunk
     * costs more than the CPU's step over the same rows, the device is
     * off: new jobs run on the CPU as on a server without it (their KV
     * keyed as the CPU's, reused block by block), and the chunks of jobs
     * already started run on the CPU too. One chunk every
     * PREFILL_PROBE_STEPS CPU prompt steps goes to the device again, so a
     * device that got faster comes back. 0 (--placement single): never
     * off. */
    int                 prefill_may_off;
    /* --kv-disk-dir with device parts (ROADMAP 3.15): the store a job's
     * disk checkpoints go to, read out of and written into the parts with
     * their kv_read / kv_write (DV_ABI_KV_IO). The core uses it only when
     * every part has those ops and it runs one route
     * (batch_core_kv_disk). NULL: none. */
    struct KvStore     *kv_store;
} BatchCoreOptions;

enum { BATCH_CORE_ADMIT_ESTIMATE = 0, BATCH_CORE_ADMIT_RESERVE = 1 };

/* The most groups a core runs (BatchCoreOptions.groups, routes): one per
 * part of a model (api_server.h API_MAX_PARTS). */
#define BATCH_CORE_MAX_GROUPS 16
#define API_MAX_PARTS_CORE 16  /* parts per model (api_server.h API_MAX_PARTS) */

/* 2026-11-17: 16 positions per block, as vLLM's CPU default; measured
 * against 32 on decode tok/s (docs/ai/change-trace.md, same entry). */
#ifndef BATCH_CORE_KV_BLOCK_DEFAULT
#define BATCH_CORE_KV_BLOCK_DEFAULT 16
#endif

/* ROADMAP 3.15: a paged job whose prompt the disk KV store may hold more
 * of than the block cache leaves the core at admission, before it takes a
 * slot, so its read never waits on the device thread: the engine takes it
 * (batch_core_take_fetch), runs batch_core_fetch(job->fetch) on a proc of
 * its own, and adds the job back with the read done (batch_core_readd);
 * the slot it starts on then only copies the KV in. The read holds a copy
 * of the prompt, so it outlives the job. */
typedef struct BatchCoreFetch {
    struct KvStore *store;
    KvKey           key;
    int            *tokens;   /* the prompt, copied */
    int             n, have, max;
    void           *kv;       /* the result (kvstore_fetch): positions [0, m), NULL none */
    int             m, held;
    /* Bytes it holds against the store's read_cap (batch_core_fetch_reserve):
     * a bound on its buffer, lowered once the read is done (a miss holds
     * none) and given back when the read is freed. */
    uint64_t        charge;
    /* A device job's read (--device parts, kvio): the core the store's
     * server asks whether the read pays (kvio_pays) before it reads the
     * file, and whose read rate the fetch times. NULL: always read. */
    struct BatchCore *dev;
} BatchCoreFetch;

typedef struct BatchCoreJob {
    /* Set by the engine before batch_core_add; read-only afterwards. */
    const char             *prompt;
    const GenerationParams *gp;
    int                     use_cache;
    atomic_int             *abort;  /* non-zero: stop at the next step (cancel, client gone) */
    /* Pieces generated since the engine last took them: NUL-separated. Written
     * on the device thread, read and cleared by the engine between iterations. */
    char   *out;
    size_t  out_len, out_cap;
    int     out_pieces;
    int     out_oom;
    /* Core-private. */
    GenSession g;
    int        prepared;
    int        fetched;          /* back from its checkpoint read (batch_core_readd) */
    BatchCoreFetch *fetch;       /* that read: out with the job, then its result */
    atomic_int group;            /* the group it runs in, -1 until it starts */
    struct BatchCoreJob *next;
} BatchCoreJob;

typedef struct BatchCore BatchCore;

/* 1 when this model can be served batched. */
int batch_core_supported(const TransformerWeights *w, const MoEConfig *mc);

/* Slot 0 is slot0 / slot0_cache (shared with the engine's exclusive path,
 * which may only use them while the core is empty); slots 1..n-1 are
 * allocated here. pstore (may be NULL) holds prompt snapshots for all slots.
 * Returns NULL on failure (logged). */
BatchCore *batch_core_create(const Config *cfg, const TransformerWeights *w,
                             RunState *slot0, PrefixCache *slot0_cache,
                             PromptStore *pstore, const MoEConfig *mc,
                             Tokenizer *tok, ThreadPool *tp, const BatchCoreOptions *opt);
void batch_core_destroy(BatchCore *bc);

/* Prompt rows the prefill device ran, and the rows it declined (the CPU
 * ran them), since the core was made (/metrics). */
long long batch_core_prefill_rows(const BatchCore *bc);
long long batch_core_prefill_declined(const BatchCore *bc);
/* The prefill device's floor now (row 5-47): the fewest rows a prompt
 * chunk has to run there, measured once the device and the CPU each ran a
 * prompt step; opt.prefill_min_rows before. 0 without a device. */
int batch_core_prefill_floor(const BatchCore *bc);
/* Whether the prefill device is off now (opt.prefill_may_off, row 5-48);
 * 0 without a device. */
int batch_core_prefill_off(const BatchCore *bc);
/* Prompt chunks since the core was made: those the prefill device ran,
 * and the CPU's (one for each job whose prompt rows a CPU step ran). */
long long batch_core_prefill_chunks(const BatchCore *bc, int cpu);
/* --kv-disk-dir with device parts: the pieces of checkpoint reads run
 * between steps while jobs were active (a read is split so no step waits
 * long for it). */
long long batch_core_kvio_pieces(const BatchCore *bc);
/* --kv-disk-dir with device parts: the checkpoint loads skipped because
 * computing the prompt rows was estimated to cost less (/metrics). */
long long batch_core_kv_disk_skips(const BatchCore *bc);
/* Sets the rates that decide whether a load pays, as if measured: seconds
 * per position of the store's read and of each part's write, and the
 * prompt steps' line, step_s a step plus row_s a row (tests; 0 leaves one
 * unmeasured). Forgets the prompt steps seen. */
void batch_core_kvio_set_rates(BatchCore *bc, double read_s, double write_s, double step_s,
                               double row_s);
/* Tests: a step of prompt rows only, rows of them in secs, as if the last
 * part had just measured it (the prompt steps' line kvio_pays reads; a
 * device's timing is the one input a test cannot pin). The first after
 * the start or batch_core_kvio_set_rates is the cold step: the newest
 * point, never on the line. */
void batch_core_kvio_note_prompt_step(BatchCore *bc, int rows, double secs);

/* What a device job's load-or-compute choice weighs (--kv-disk-dir with
 * device parts, row 3-56 (b)); 0 where not measured yet. */
typedef struct {
    double read_s;    /* the store's read, seconds a position */
    double write_s;   /* the parts' writes, seconds a position, summed */
    double step_w;    /* the prompt steps' line t = w + k r: w (with row_r) */
    double row_r;     /* r, 0 while the steps show one row count only */
    double one_t;     /* the newest prompt step: its seconds, */
    int    one_k;     /* and its rows */
    int    cap;       /* max_batch_rows */
    int    others;    /* jobs already in the group the job joins */
} BatchCoreKvioCosts;

/* Whether loading positions [have, m) of a held checkpoint pays: the
 * store's read of [0, m) plus the parts' writes of [have, m) (*load_s)
 * against the m - have prompt rows computed in the steps plan() gives
 * them, ceil(rows / (cap - others)) (one decode row a step for each other
 * job), each w + others r, plus r a row. With the line's slope unread the
 * recompute is bounded from the newest step (k, t) instead, since t =
 * w + k r with w from 0 to t: *lo_s and *hi_s are the lower and the
 * upper of steps t and (rows + steps others) t / k (which is lower
 * depends on whether the steps hold more rows than k); with the slope
 * read both are the line's estimate. Returns 1 (load) when even *lo_s is
 * the load or more, or when anything is unmeasured (so it gets measured);
 * 0 (compute) when *hi_s is below the load; and between the two the side
 * whose worst case is the smaller: -1 (compute as a probe) when *hi_s -
 * *load_s is below *load_s - *lo_s, else 1. A probe's steps give the line
 * its slope (the mirror of the every-eighth skip that loads; the core
 * probes once until the next prompt step).
 * shortcut: another job's prompt counts as one row a step, though plan()
 * runs the oldest job's prompt first, so a job behind another's prompt
 * computes later than this says; count the rows ahead if served mixes
 * show skips that lose. */
int batch_core_kvio_pays(const BatchCoreKvioCosts *c, int have, int m, double *load_s,
                         double *lo_s, double *hi_s);
/* Tests: each part's read rate as if measured (seconds a position): 1.0 makes every
 * read piece the 16-position floor. */
void batch_core_kvio_set_pos_rate(BatchCore *bc, double pos_s);

/* Queues a job (FIFO). Engine side, any time. NB: a job is added once; not
 * again before batch_core_take_done has returned it or a reset has dropped
 * it (debug builds assert it when the core takes the job in). */
void batch_core_add(BatchCore *bc, BatchCoreJob *job);

/* The jobs that left for their checkpoint reads (BatchCoreFetch above),
 * oldest first, linked by next, or NULL; each one's job->fetch is its
 * read. Engine side, any time. The core counts such a job neither waiting
 * nor running until it is added back. */
BatchCoreJob *batch_core_take_fetch(BatchCore *bc);

/* The read: kvstore_fetch's kv, m and held. Any thread or proc but a
 * device thread: it waits for the store. */
void batch_core_fetch(BatchCoreFetch *f);

/* Charges read f, before it starts, against its store's read_cap (the
 * bytes of reads out or back and waiting for a slot: each buffer lives
 * until its job starts or ends). Returns 0, or -1 when the reads charged
 * already hold too much: the read waits until one is freed or comes back
 * with less. Engine side. */
int batch_core_fetch_reserve(BatchCoreFetch *f);

/* Adds back a job batch_core_take_fetch gave, with its read done (f, which
 * the core then owns), or with f NULL when the read is lost or still out
 * (the job starts without it; whoever holds the read frees it with
 * batch_core_fetch_free). Engine side, any time. */
void batch_core_readd(BatchCore *bc, BatchCoreJob *job, BatchCoreFetch *f);
void batch_core_fetch_free(BatchCoreFetch *f);

/* One iteration over every group, on the calling thread (device parts'
 * fences waited for here). Tests and the all-CPU path. A job that leaves
 * for its checkpoint read waits for the caller (batch_core_take_fetch):
 * give such callers no gp->kv_store. */
void batch_core_iterate(BatchCore *bc);

/* Device thread d, for group g: runs g's stages while they are on device d.
 * A stage whose part returned a fence (a pollable fd, or a module's wait:
 * DvFence) is left in flight: returns 1 with it in *fence, owned by the
 * caller, and g's next run on d (once the fence completed) collects it
 * first. Returns 0 when g's work on d is done for now (batch_core_next says
 * what comes next); *fence is DV_FENCE_NONE. may_fence 0: wait for the
 * fence on this thread instead. */
int  batch_core_run(BatchCore *bc, int g, int d, int may_fence, DvFence *fence);

/* The device group g needs next, or -1 when it has nothing to run (no
 * active jobs in it and nothing waiting to start). *collect is 1 when that
 * device must collect g's step in flight (the fence signalled) before it
 * begins anything else. Engine side, no job running for g. */
int  batch_core_next(const BatchCore *bc, int g, int *collect);
int  batch_core_groups(const BatchCore *bc);
int  batch_core_gpu(const BatchCore *bc);       /* the core steps on device parts */
/* 1 when the core drafts with opt.draft_cfg: it was given one and either
 * its plan thread has the SIMD pool to itself (no CPU part beside a
 * GPU's) or the draft has a pool of its own (opt.draft_tp). */
int  batch_core_drafts(const BatchCore *bc);
/* Why a core with opt would draft nothing (--spec, --draft-model), or NULL
 * when the model's state lets it. */
const char *batch_core_spec_refusal(const MoEConfig *mc, const BatchCoreOptions *opt);
/* batch_core_spec_refusal for bc's own model and options (NULL bc: NULL). */
const char *batch_core_spec_note(const BatchCore *bc);
/* 1 when that draft is an MTP layer (Qwen4's block, transformer/qwen4.h, or a
 * nextn layer). */
int  batch_core_drafts_mtp(const BatchCore *bc);
/* 1 when that draft is a DFlash block draft (transformer/dflash.h). */
int  batch_core_drafts_dflash(const BatchCore *bc);
/* 1 when that draft reads the model's hidden rows (an MTP layer or a DFlash
 * draft) from a device part: it drafts only for a request that asks
 * ("speculative": true), since on the CPU's threads beside a GPU's step it
 * is slower than no drafting (thor, 2026-12-22). */
int  batch_core_drafts_on_request(const BatchCore *bc);

/* 1 while any job is queued, staged or running. */
int batch_core_busy(const BatchCore *bc);

/* Next finished job (its stats are filled), or NULL. Engine side, any time. */
BatchCoreJob *batch_core_take_done(BatchCore *bc);

/* Slot i's state and prefix record (what its KV holds), for slots that
 * keep their KV between jobs (not paged: a paged slot's blocks go back to
 * the pool when its job ends). Returns 0, or -1 for a paged core or an i
 * out of range. Only while no device job runs. */
int batch_core_slot_kv(BatchCore *bc, int i, RunState **s, PrefixCache **pc);

/* Paged: calls fn for each sequence the pool's block cache still holds
 * (kv_pool_each_chain), with a state reading the chain's KV (positions
 * [0, n)) and its n token ids. Returns the sequences visited, or -1 for a
 * core that is not paged. Only while no device job runs. */
typedef void (*BatchCoreKvFn)(void *ud, const RunState *s, const int *tokens, int n, KvKey key);
int batch_core_each_cached(BatchCore *bc, BatchCoreKvFn fn, void *ud);

/* Paged: from now on the block cache demotes to store (row 3-62), the
 * tier below it. Each step the device thread copies a piece of the next
 * sequence the cache will evict (about 20 ms of copying a step while jobs
 * run, the whole of it when idle) and hands it to the store once whole,
 * so the eviction itself copies nothing. A copy starts only while the
 * checkpoints waiting for the disk and it fit in KVSTORE_DEMOTE_SHARE of
 * the store's inflight_cap (refused: counted). A sequence evicted before
 * its copy is done is missed (the store's demote_missed) and its copy
 * lost; one taken again while it is copied is abandoned
 * (batch_core_demotes). Before the engine
 * starts.
 * Returns 0, or -1 (not paged, or out of memory). */
int batch_core_demote_to(BatchCore *bc, struct KvStore *store);

/* Paged demotes so far (batch_core_demote_to). Any thread. */
typedef struct {
    long long done;        /* written to the store */
    long long abandoned;   /* the sequence was taken again mid-copy */
    long long lost;        /* the sequence was evicted mid-copy (the copy cancelled) */
    long long wasted;      /* written, then taken again from the block cache */
    long long refused;     /* not begun: the store's share for demotes was full */
} BatchCoreDemotes;
void batch_core_demotes(const BatchCore *bc, BatchCoreDemotes *out);
/* Tests: the demote's copy time a position, as if measured (pieces and
 * whole copies are sized from it), held: the copies' own times no longer
 * move it. */
void batch_core_demote_set_rate(BatchCore *bc, double pos_s);

/* KV block events (ROADMAP 3.25, kv_cache/kv_pool.h): a paged core's pool
 * records the blocks it caches and drops, up to cap at a time. Returns 0,
 * or -1 for a core that is not paged or out of memory. Before the first
 * step. */
int batch_core_kv_events_enable(BatchCore *bc, int cap);

/* Hands the events since the last call to fn, oldest first, and sets
 * *lost to the events the pool's ring dropped since create (it wrapped
 * before a drain). Returns the events taken. Only while no device job
 * runs (the engine, between steps). */
int batch_core_take_kv_events(BatchCore *bc, KvPoolEventFn fn, void *ud, long long *lost);

/* Calls fn for every block the pool's cache holds now (kv_pool_each_block),
 * for a router's snapshot. Returns the blocks visited, or -1 when not
 * paged. Only while no device job runs. */
int batch_core_kv_blocks_each(const BatchCore *bc, KvPoolBlockFn fn, void *ud);

/* Forget every slot's cached prefix. Only while the core is empty. */
void batch_core_reset_caches(BatchCore *bc);

/* After an engine restart, device idle: ends every session in the core
 * (without saving prompt snapshots), drops all queued, staged, running and
 * done jobs from it, and resets every slot's prefix cache and position. The
 * caller owns those jobs and answers them. */
void batch_core_reset(BatchCore *bc);

/* 1 once a part's failed step reported its device lost (DvBackendOps.
 * device_lost): no later step on that device can succeed. Sticky. */
int batch_core_device_lost(const BatchCore *bc);

/* Rows (tokens) group g's last step ran through the forward pass; 0 when it
 * ran none. Engine side, no job running for g. */
int batch_core_last_rows(const BatchCore *bc, int g);

/* Of those, the decode rows (with their draft rows); the rest were prompt
 * rows. Engine side, no job running for g. */
int batch_core_last_decode_rows(const BatchCore *bc, int g);

/* Steps group g completed (its last part collected), and the seconds from
 * planning to collecting the last one. Engine side, no job running for g. */
unsigned batch_core_steps(const BatchCore *bc, int g, double *last_secs);

/* Requests group (route) g has started, since create (any thread). */
long long batch_core_started(const BatchCore *bc, int g);

/* Positions held by all slots, and the budget. Boundary thread or idle
 * core; batch_core_kv_held is the same count as that thread last noted it
 * (after each step's plan and at each boundary), for any thread. */
long long batch_core_kv_committed(const BatchCore *bc);
long long batch_core_kv_held(const BatchCore *bc);
/* With sliding blocks (batch_core_swa): the positions the sequences' held
 * sliding blocks cover (0 without). Boundary thread or idle core. */
long long batch_core_kv_committed_swa(const BatchCore *bc);
long long batch_core_kv_budget(const BatchCore *bc);

/* Jobs preempted since create (paged KV: the pool ran out of blocks for a
 * running job's next row, so the newest running job gave its blocks back
 * and was recomputed later). Any thread. */
long long batch_core_preemptions(const BatchCore *bc);
/* Jobs that reached the head of the queue with a slot free and found no KV
 * room for them (each counted once; they start when a running job ends),
 * and the most KV positions held at once (batch_core_kv_committed's
 * quantity) since the core was made. */
long long batch_core_kv_waits(const BatchCore *bc);
long long batch_core_kv_peak(const BatchCore *bc);
/* Paged: step rows that began in a block the block cache holds (another
 * slot may read it); always 0 unless reuse goes wrong. Any thread. */
long long batch_core_cached_writes(const BatchCore *bc);

/* Speculative decoding (GenerationParams.spec_tokens): draft rows planned
 * and draft rows accepted (their token was the one sampled), since create. */
long long batch_core_spec_proposed(const BatchCore *bc);
long long batch_core_spec_accepted(const BatchCore *bc);

/* Group g's draft-depth policy (engine/spec_policy.h), for tests. Engine
 * side, no job running for g. */
const struct SpecPolicy *batch_core_spec_policy(const BatchCore *bc, int g);

/* Positions per KV block of the slots' pool, 0 when the slots keep
 * contiguous KV. */
int batch_core_kv_block(const BatchCore *bc);

/* The id the core's DV_TAIL_STEP events carry (runtime/tail_kinds.h), so
 * a request's trace counts the steps of the core its choices run on; 0
 * for no core. Fixed at create. */
unsigned batch_core_trace_id(const BatchCore *bc);

/* 1 when the core runs paged KV, so --admission estimate applies (0: its
 * slots keep contiguous KV and always reserve). Decided from the model and
 * the options alone, before a core exists. */
int batch_core_paged(const MoEConfig *mc, const BatchCoreOptions *opt);

/* 1 when the options' parts all keep cfg's sliding-window layers' KV in
 * blocks of their own (DvBackendOps.kv_blocks_swa, row 5-274): a paged core
 * then gives those blocks back behind each sequence's window, and serves no
 * block cache hits. */
int batch_core_swa(const Config *cfg, const BatchCoreOptions *opt);

/* With sliding blocks: the most of them a sequence of up to max_seq positions holds after
 * a step, for a window of `window` positions: blocks [lo, n) with lo = (next + 1 - window -
 * DV_SWA_MARGIN) / DV_KV_BLOCK and n at most next / DV_KV_BLOCK + 1 (swa_trim, spec_trim). A
 * core takes parts holding one more than that at least (or a context's, when that is less);
 * the planner sizes parts by it, so it is inline: the planner links without the core. */
static inline int batch_core_swa_keep(int window, int max_seq) {
    const int bs = DV_KV_BLOCK, per_ctx = (max_seq + bs - 1) / bs;
    const int keep = (window + DV_SWA_MARGIN - 1 + bs - 1) / bs + 1;
    return keep < per_ctx ? keep : per_ctx;
}

/* Why options with device parts cannot keep disk checkpoints (a short
 * reason: a part's module lacks the KV ops, or data mode), or NULL when
 * they can. Decided from the options alone, before a core exists; the
 * core uses opt->kv_store exactly when this is NULL. */
const char *batch_core_kv_disk(const BatchCoreOptions *opt);

/* The admission mode in effect (BatchCoreOptions.admission; contiguous
 * slots: BATCH_CORE_ADMIT_RESERVE). */
int batch_core_admission(const BatchCore *bc);

/* Why opt->admission cannot run for this model and options (estimate on
 * slots that keep contiguous KV: they cannot be preempted), or NULL when
 * it can. The text names what keeps the slots contiguous. */
const char *batch_core_admission_refusal(const MoEConfig *mc, const BatchCoreOptions *opt);

#endif /* DAVROS_ENGINE_BATCH_CORE_H */
