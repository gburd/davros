/*
 * tests/dst/fake_core.c — a batch core without a model, for the engine
 * under deterministic simulation (tests/dst/engine.c, 2026-11-16, ROADMAP
 * 5.4). Linked in place of src/engine/batch_core.c by `make check-dst`.
 *
 * It keeps batch_core.h's contract as the engine sees it: P parts (2 to
 * FAKE_MAX_PARTS, opt->n_parts; 0 means 2), part p on engine device p,
 * and G groups (opt->groups, 2 to P: the layer pipeline, ROADMAP 5.6). A
 * group's step runs part 0 on device 0, then part 1 on device 1, and so on,
 * and after the last part every job of the group gets one piece; a job is
 * done after gp->max_tokens pieces, or at the next boundary after its
 * abort is set. The boundary (finish, admit, plan) runs on the last
 * part's device, as the real core's does. Each part holds one group's
 * stage at a time. Jobs enter and leave through lock-free stacks, so the
 * engine may add and take at any time.
 *
 * It runs on the real device threads (src/engine/device_worker.c), in step
 * with the simulation: tests/dst/engine.c holds the simulator at each
 * submit until the job's work has returned, so batch_core_run takes no
 * virtual time, and the device job lasts until its completion's seeded due
 * time (xtc_sim_external_begin). A device job therefore holds its group
 * from batch_core_run until its worker is idle again (fake_core_bind's dev[d]),
 * which is what the engine must respect.
 *
 * Paged KV with preemption (2026-11-17, ROADMAP 3.3c): with
 * opt->kv_budget_tokens > 0 the jobs share a pool of that many blocks. A
 * job holds one block per piece it has emitted, plus one; a job starts
 * only when the pool has blocks for that, plus one spoken for per running
 * job (the real core's admission). When a job's next piece finds no free
 * block, the newest-admitted job of its group (or the job itself, if it is
 * the newest) is preempted: its blocks go back, it leaves its slot and its
 * group, and it waits ahead of every new job; when it starts again it takes
 * its blocks back (recompute) and goes on from the piece it reached, as the
 * real core resumes a session. DAVROS_DST_INJECT_BUG 7 drops a preempted
 * job instead of queueing it.
 *
 * --admission reserve (2026-12-02, ROADMAP 3.6): with opt->admission
 * BATCH_CORE_ADMIT_RESERVE a job starts only when the pool holds every
 * block it ends with (one per piece of gp->max_tokens, plus one) beside
 * what every running job may still take, so a block is always free for a
 * running job's next piece and none is preempted (tests/dst/engine.c I11).
 * DAVROS_DST_INJECT_BUG 14 admits as estimate in reserve runs.
 *
 * The GPU fence path (2026-11-19, libxtc 2.2.0): in the runs that fence
 * (fake_core_fence_on, drawn per run by tests/dst/engine.c) and when the
 * engine allows it (may_fence), the last part's stage is left in flight,
 * as a real GPU step is. The run returns a pipe's read end as the
 * stage's fence, and xtc_sim_fd_ready_at makes it readable a seeded 1-3 ms
 * of virtual time later; the engine's fence waiter parks on it in
 * xtc_accel_wait_fence. In half of those runs (fake_core_wait_fn) the
 * stage hands the engine a module's wait instead (DvFence.fn, as CUDA and
 * Vulkan without SYNC_FD do): it says "not yet" until the stage is due,
 * and the waiter runs it in slices (inline under the simulation's
 * xtc_blocking_run, sleeping between slices of virtual time). The
 * group's next run on the last device collects
 * the stage (its pieces), and the last part is the group's until then (no
 * other group begins it). In the other runs every stage finishes inside its run (fence
 * -1), as on a device that exports no fence (llvmpipe) or a build without
 * accel support: the engine's layer pipeline without fences.
 *
 * It also checks what the real core relies on the engine for, and counts
 * each breach in fake_core_violations (tests/dst/engine.c I7):
 *   - a group run while another device's job for it is not done;
 *   - a held group's pieces taken by the engine (out_len shrank between
 *     the run and the worker going idle);
 *   - batch_core_reset while a device job runs;
 * and, in fake_core_early_fences (I9), a stage in flight collected or reset
 * before its fence was due: the GPU would still be writing the rows.
 */
#include "engine/batch_core.h"
#include "engine/device_worker.h"
#include "api/engine_child.h"

#include <xtc.h>
#include <xtc_io.h>
#include <xtc_sim.h>

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define FAKE_SLOTS 16
#define FAKE_MAX_PARTS 4
#define MS (1000LL * 1000LL)

atomic_int fake_core_violations, fake_core_early_fences;
long long fake_core_fences;   /* GPU stages left in flight */
int fake_core_fence_on;       /* this run's GPU stages fence */
int fake_core_wait_fn;        /* ... through a module's wait, not an fd */
int64_t fake_core_fence_ns;   /* how long each stays in flight; 0: a seeded 1-3 ms */
void (*fake_core_on_pass)(void);   /* called on the engine's passes (batch_core_kv_held) */
int fake_core_loads;          /* this run's jobs of odd length leave for a checkpoint read */
long long fake_core_fetches;  /* jobs that left for one */
/* Reads charged at once (batch_core_fetch_reserve), at most FAKE_READ_CAP
 * in one simulated process (BatchCore.charged), so a burst of them waits
 * in the engine for room; and the refusals. */
#define FAKE_READ_CAP 2
long long fake_core_read_waits;
long long fake_core_wait_slices;   /* calls of that wait that said "not yet" */
/* The engine's device workers, set by tests/dst/engine.c for each run. */

typedef struct { BatchCoreJob *job; int emitted, held; unsigned long long admit_seq; } FakeSlot;

#ifndef DAVROS_DST_INJECT_BUG
#  define DAVROS_DST_INJECT_BUG 0
#endif
#define FAKE_BUG_PREEMPT_DROPS 7   /* a preempted job is never queued again */
#define FAKE_BUG_RESERVE_AS_ESTIMATE 14   /* --admission reserve admits as estimate */

typedef struct {
    int        stage;         /* next part to begin; n_parts = at the boundary */
    int        in_flight;     /* the last part's stage is on the "GPU": fence_wr, fence_due valid */
    int        fence_rd, fence_wr;   /* the fence pipe (rd: the engine's once returned) */
    int64_t    fence_due;     /* virtual time the fence becomes readable */
    size_t     out_after;     /* the jobs' out_len total when the last run returned */
    int        n_jobs;
    unsigned   steps;
    int        last_rows;
    long long  started;
} FakeGroup;

/* A checkpoint read, on its core's list from send_fetches until it is freed. */
typedef struct FakeFetch { BatchCoreFetch f; struct FakeFetch *next; } FakeFetch;

struct BatchCore {
    int              n_slots;
    int              n_parts, n_groups;   /* P parts on devices 0 .. P - 1; G groups */
    FakeSlot         slot[FAKE_SLOTS];
    FakeGroup        grp[FAKE_MAX_PARTS];
    int              dev_group[FAKE_MAX_PARTS];   /* the group of device d's last run, -1 none */
    /* The group whose stage holds part p: begun, not yet collected (the
     * last part's stage while its fence is out), -1 none. */
    int              holder[FAKE_MAX_PARTS];
    atomic_uintptr_t inbox, done, fetching;
    FakeFetch       *reads;            /* sent out and not freed */
    BatchCoreJob    *pend_head, *pend_tail, *done_head;
    atomic_int       n_waiting, n_active;
    int              pool, pool_free;  /* blocks; pool 0: no paged KV */
    atomic_llong     kv_held;          /* pool - pool_free as a run left it (batch_core_kv_held) */
    int              reserve;          /* --admission reserve */
    unsigned long long seq;
    long long        preemptions;
    DeviceWorker    *dev[FAKE_MAX_PARTS];   /* its engine's devices (fake_core_bind) */
    atomic_int      *charged;  /* its process's reads charged, as KvStore.reading counts them */
};

/* The device workers of the engine that runs bc, one per part: with
 * --engines N each engine has its own (tests/dst/engine.c). charged is the
 * count all engines of one process share, which ends with the process. */
void fake_core_bind(BatchCore *bc, DeviceWorker *const *dev, atomic_int *charged) {
    bc->charged = charged;
    for (int d = 0; d < bc->n_parts; d++) bc->dev[d] = dev[d];
}

static void violation(void) { atomic_fetch_add(&fake_core_violations, 1); }

int batch_core_supported(const TransformerWeights *w, const MoEConfig *mc) { (void)w; (void)mc; return 1; }

BatchCore *batch_core_create(const Config *cfg, const TransformerWeights *w, RunState *slot0,
                             PrefixCache *slot0_cache, PromptStore *pstore, const MoEConfig *mc,
                             Tokenizer *tok, ThreadPool *tp, const BatchCoreOptions *opt) {
    (void)cfg; (void)w; (void)slot0; (void)slot0_cache; (void)pstore; (void)mc; (void)tok; (void)tp;
    BatchCore *bc = (BatchCore *)calloc(1, sizeof(*bc));
    if (!bc) return NULL;
    bc->n_slots = opt && opt->n_slots > 0 && opt->n_slots <= FAKE_SLOTS ? opt->n_slots : FAKE_SLOTS;
    bc->pool = bc->pool_free = opt && opt->kv_budget_tokens > 0 ? (int)opt->kv_budget_tokens : 0;
    bc->reserve = opt && opt->admission == BATCH_CORE_ADMIT_RESERVE &&
                  DAVROS_DST_INJECT_BUG != FAKE_BUG_RESERVE_AS_ESTIMATE;
    bc->n_parts = opt && opt->n_parts >= 2 && opt->n_parts <= FAKE_MAX_PARTS ? opt->n_parts : 2;
    bc->n_groups = opt && opt->groups >= 2 && opt->groups <= bc->n_parts ? opt->groups : 2;
    for (int p = 0; p < bc->n_parts; p++) {
        bc->grp[p].stage = bc->n_parts;
        bc->dev_group[p] = -1;
        bc->holder[p] = -1;
    }
    return bc;
}

/* The fake core whose readiness schedule an fd number carries. The engine
 * closes a fence's read end before the group's collect ends the stage
 * here, so with --engines 2 another engine's next pipe can take the same
 * number in between; only the owner may withdraw the schedule. */
#define FENCE_FD_MAX 1024
static const BatchCore *g_fence_owner[FENCE_FD_MAX];

static void fence_withdraw(const BatchCore *bc, int fd) {
    if (fd < 0 || fd >= FENCE_FD_MAX || g_fence_owner[fd] != bc) return;
    (void)xtc_sim_fd_ready_at(fd, 0, 0);
    g_fence_owner[fd] = NULL;
}

/* Ends group g's stage in flight (collect or reset): before its fence was
 * due is a breach. The read end is the engine's; the write end and the
 * readiness schedule are ours. */
static void end_fence(BatchCore *bc, int g) {
    FakeGroup *gr = &bc->grp[g];
    if (!gr->in_flight) return;
    if (xtc_clock_mono() < gr->fence_due) atomic_fetch_add(&fake_core_early_fences, 1);
    fence_withdraw(bc, gr->fence_rd);
    if (gr->fence_wr >= 0) close(gr->fence_wr);
    gr->in_flight = 0;
    bc->holder[bc->n_parts - 1] = -1;
}

/* The module's wait of a stage in flight (fake_core_wait_fn; a DvWaitFn):
 * done once its due time has passed, else it waits out the slice in
 * virtual time and says "not yet". arg is the group's fence_due. */
static int fake_wait(void *arg, int64_t timeout_ns) {
    int64_t due = *(const int64_t *)arg, now = xtc_clock_mono();
    if (now >= due) return 0;
    fake_core_wait_slices++;
    int64_t t = timeout_ns < 0 || due - now < timeout_ns ? due - now : timeout_ns;
    (void)xtc_proc_sleep(t);
    return xtc_clock_mono() >= due ? 0 : 1;
}

static int64_t fence_delay(void) {
    return fake_core_fence_ns ? fake_core_fence_ns : (int64_t)(1 + xtc_sim_rand(3)) * MS;
}

/* Leaves group g's last-part stage in flight: *f is its fence (a pipe's
 * read end, or fake_wait), done a seeded while from now. Returns 0, or -1
 * when this run does not fence or no pipe could be made (the stage then
 * finishes on this thread). */
static int begin_fence(BatchCore *bc, int g, DvFence *f) {
    FakeGroup *gr = &bc->grp[g];
    int p[2];
    if (!fake_core_fence_on) return -1;
    if (fake_core_wait_fn) {
        gr->fence_due = xtc_clock_mono() + fence_delay();
        gr->fence_rd = gr->fence_wr = -1;
        f->fn = fake_wait;
        f->arg = &gr->fence_due;
        gr->in_flight = 1;
        bc->holder[bc->n_parts - 1] = g;
        fake_core_fences++;
        return 0;
    }
    if (pipe(p) != 0) return -1;
    if (p[0] >= FENCE_FD_MAX) {
        close(p[0]);
        close(p[1]);
        return -1;
    }
    gr->fence_due = xtc_clock_mono() + fence_delay();
    if (xtc_sim_fd_ready_at(p[0], gr->fence_due, XTC_IO_READABLE) != XTC_OK) {
        close(p[0]);
        close(p[1]);
        return -1;
    }
    g_fence_owner[p[0]] = bc;
    gr->fence_rd = f->fd = p[0];
    gr->fence_wr = p[1];
    gr->in_flight = 1;
    bc->holder[bc->n_parts - 1] = g;
    fake_core_fences++;
    return 0;
}

void batch_core_destroy(BatchCore *bc) {
    if (!bc) return;
    /* Reads of an engine killed with its child process, on whichever list
     * they were: a real process would take them with it. */
    while (bc->reads) batch_core_fetch_free(&bc->reads->f);
    for (int g = 0; g < bc->n_groups; g++)
        if (bc->grp[g].in_flight) {
            fence_withdraw(bc, bc->grp[g].fence_rd);
            if (bc->grp[g].fence_wr >= 0) close(bc->grp[g].fence_wr);
        }
    free(bc);
}

static void push(atomic_uintptr_t *stack, BatchCoreJob *j) {
    uintptr_t head = atomic_load(stack);
    do j->next = (BatchCoreJob *)head;
    while (!atomic_compare_exchange_weak(stack, &head, (uintptr_t)j));
}

void batch_core_add(BatchCore *bc, BatchCoreJob *job) {
    atomic_store(&job->group, -1);
    job->prepared = 0;
    if (job->gp && job->gp->stats) {
        memset(job->gp->stats, 0, sizeof(*job->gp->stats));
        job->gp->stats->finish_reason = GEN_FINISH_CANCELLED;
    }
    atomic_fetch_add(&bc->n_waiting, 1);
    push(&bc->inbox, job);
}

BatchCoreJob *batch_core_take_fetch(BatchCore *bc) {
    BatchCoreJob *lifo = (BatchCoreJob *)atomic_exchange(&bc->fetching, (uintptr_t)0), *fifo = NULL;
    while (lifo) { BatchCoreJob *nx = lifo->next; lifo->next = fifo; fifo = lifo; lifo = nx; }
    return fifo;
}

/* The stub read: a seeded 1-20 ms of virtual time, as a store's disk read
 * parks its caller's proc, and nothing found. */
void batch_core_fetch(BatchCoreFetch *f) {
    (void)xtc_proc_sleep((int64_t)(1 + xtc_sim_rand(20)) * MS);
    f->kv = NULL;
    f->m = 0;
}

void batch_core_fetch_free(BatchCoreFetch *f) {
    if (!f) return;
    if (f->charge) atomic_fetch_sub(f->dev->charged, 1);
    FakeFetch **link = &f->dev->reads;
    while (&(*link)->f != f) link = &(*link)->next;
    FakeFetch *ff = *link;
    *link = ff->next;
    free(ff);
}

/* As the real one, in reads rather than bytes: the charge lives until the
 * read is freed (batch_core_readd here, the slot's copy in the real core). */
int batch_core_fetch_reserve(BatchCoreFetch *f) {
    if (atomic_fetch_add(f->dev->charged, 1) >= FAKE_READ_CAP) {
        atomic_fetch_sub(f->dev->charged, 1);
        fake_core_read_waits++;
        return -1;
    }
    f->charge = 1;
    return 0;
}

void batch_core_readd(BatchCore *bc, BatchCoreJob *job, BatchCoreFetch *f) {
    batch_core_fetch_free(f);   /* nothing to copy: no model */
    job->fetch = NULL;
    job->fetched = 1;
    atomic_fetch_add(&bc->n_waiting, 1);
    push(&bc->inbox, job);
}

/* One piece into the job's buffer, as batch_core.c job_piece does. */
static void emit(BatchCoreJob *j) {
    if (j->out_len + 3 > j->out_cap) {
        size_t cap = j->out_cap ? j->out_cap * 2 : 64;
        char *nb = (char *)realloc(j->out, cap);
        if (!nb) { j->out_oom = 1; return; }
        j->out = nb;
        j->out_cap = cap;
    }
    memcpy(j->out + j->out_len, "t", 2);
    j->out_len += 2;
    j->out_pieces++;
}

/* The group with the fewest jobs (ties: the lowest), as the real core's
 * start_job picks. */
static int fewest(const BatchCore *bc) {
    int to = 0;
    for (int k = 1; k < bc->n_groups; k++)
        if (bc->grp[k].n_jobs < bc->grp[to].n_jobs) to = k;
    return to;
}

/* Blocks job j's pieces take at their end: one per piece but the last,
 * plus one (take_block's emitted + 2 before the last piece). */
static int blocks_at_end(const BatchCoreJob *j) {
    int target = j->gp && j->gp->max_tokens > 0 ? j->gp->max_tokens : 1;
    return target + 1;
}

/* Whether job j, which needs `need` blocks to start, may start now:
 * estimate, its start plus one spoken for per running job; reserve, its
 * end beside every running job's end. */
static int admit_fits(const BatchCore *bc, const BatchCoreJob *j, int need) {
    if (!bc->reserve) return need + atomic_load(&bc->n_active) <= bc->pool_free;
    int spoken = 0;
    for (int k = 0; k < bc->n_slots; k++) {
        const FakeSlot *s = &bc->slot[k];
        if (s->job) spoken += blocks_at_end(s->job) - s->held;
    }
    return blocks_at_end(j) + spoken <= bc->pool_free;
}

/* In the runs with reads (fake_core_loads), every new job of odd length
 * waiting to start leaves for its checkpoint read, as the real core's
 * fetch_leaves sends a job the disk store may hold more of, and comes
 * back through batch_core_readd. Without memory for the read it stays. */
static void send_fetches(BatchCore *bc) {
    BatchCoreJob **link = &bc->pend_head, *prev = NULL;
    while (fake_core_loads && *link) {
        BatchCoreJob *j = *link;
        int leaves = !j->fetched && j->prepared != 2 && j->gp && (j->gp->max_tokens & 1);
        FakeFetch *ff = leaves ? (FakeFetch *)calloc(1, sizeof(*ff)) : NULL;
        if (!ff) {
            prev = j;
            link = &j->next;
            continue;
        }
        *link = j->next;
        if (bc->pend_tail == j) bc->pend_tail = prev;
        ff->f.dev = bc;
        ff->next = bc->reads;
        bc->reads = ff;
        j->fetch = &ff->f;
        fake_core_fetches++;
        atomic_fetch_sub(&bc->n_waiting, 1);
        push(&bc->fetching, j);
    }
}

/* The boundary of group g: finish its done jobs, then admit waiting ones
 * (each into the group with the fewest jobs). Returns g's job count. */
static int boundary(BatchCore *bc, int g) {
    for (int i = 0; i < bc->n_slots; i++) {
        FakeSlot *s = &bc->slot[i];
        if (!s->job || atomic_load(&s->job->group) != g) continue;
        int target = s->job->gp ? s->job->gp->max_tokens : 1;
        int aborted = atomic_load(s->job->abort) != 0;
        if (!aborted && s->emitted < target) continue;
        if (s->job->gp && s->job->gp->stats) {
            s->job->gp->stats->finish_reason = aborted && s->emitted < target ? GEN_FINISH_CANCELLED
                                                                              : GEN_FINISH_LENGTH;
            s->job->gp->stats->completion_tokens = s->emitted;
        }
        push(&bc->done, s->job);
        s->job = NULL;
        bc->pool_free += s->held;
        s->held = 0;
        bc->grp[g].n_jobs--;
        atomic_fetch_sub(&bc->n_active, 1);
    }
    BatchCoreJob *lifo = (BatchCoreJob *)atomic_exchange(&bc->inbox, (uintptr_t)0), *fifo = NULL;
    while (lifo) { BatchCoreJob *nx = lifo->next; lifo->next = fifo; fifo = lifo; lifo = nx; }
    if (fifo) {
        if (bc->pend_tail) bc->pend_tail->next = fifo; else bc->pend_head = fifo;
        while (fifo->next) fifo = fifo->next;
        bc->pend_tail = fifo;
    }
    send_fetches(bc);
    for (int i = 0; i < bc->n_slots && bc->pend_head; i++) {
        if (bc->slot[i].job) continue;
        BatchCoreJob *j = bc->pend_head;
        /* A resumed job's emitted pieces live in its session's step. */
        int emitted = j->prepared == 2 ? j->g.step : 0, need = emitted + 1;
        if (bc->pool && !admit_fits(bc, j, need) && atomic_load(&bc->n_active) > 0)
            break;   /* wait for blocks */
        bc->pend_head = j->next;
        if (!bc->pend_head) bc->pend_tail = NULL;
        int to = fewest(bc);
        bc->slot[i].job = j;
        bc->slot[i].emitted = emitted;
        bc->slot[i].held = bc->pool ? need : 0;
        bc->slot[i].admit_seq = ++bc->seq;
        bc->pool_free -= bc->slot[i].held;
        atomic_store(&j->group, to);
        bc->grp[to].n_jobs++;
        bc->grp[to].started++;
        atomic_fetch_add(&bc->n_active, 1);
        atomic_fetch_sub(&bc->n_waiting, 1);
    }
    return bc->grp[g].n_jobs;
}

/* Preempts slot i's job (group g): blocks back, out of its slot and group,
 * at the head of the waiting jobs. */
static void preempt(BatchCore *bc, int g, int i) {
    FakeSlot *s = &bc->slot[i];
    BatchCoreJob *j = s->job;
    bc->pool_free += s->held;
    s->held = 0;
    s->job = NULL;
    j->prepared = 2;
    j->g.step = s->emitted;
    atomic_store(&j->group, -1);
    bc->grp[g].n_jobs--;
    atomic_fetch_sub(&bc->n_active, 1);
    bc->preemptions++;
    if (DAVROS_DST_INJECT_BUG == FAKE_BUG_PREEMPT_DROPS) return;
    atomic_fetch_add(&bc->n_waiting, 1);
    j->next = bc->pend_head;
    bc->pend_head = j;
    if (!bc->pend_tail) bc->pend_tail = j;
}

/* The block slot i's next piece needs, preempting the newest job of group
 * g when none is free. Returns 0 when slot i's own job was preempted. */
static int take_block(BatchCore *bc, int g, int i) {
    FakeSlot *s = &bc->slot[i];
    while (bc->pool && s->held < s->emitted + 2) {
        if (bc->pool_free > 0) { bc->pool_free--; s->held++; continue; }
        int victim = -1;
        for (int k = 0; k < bc->n_slots; k++)
            if (bc->slot[k].job && atomic_load(&bc->slot[k].job->group) == g &&
                (victim < 0 || bc->slot[k].admit_seq > bc->slot[victim].admit_seq)) victim = k;
        preempt(bc, g, victim);
        if (victim == i) return 0;
    }
    return 1;
}

/* The last part's output: one piece for every job of group g that is not
 * done (each needing a block for the next, paged). */
static void consume(BatchCore *bc, int g) {
    int rows = 0;
    for (int i = 0; i < bc->n_slots; i++) {
        FakeSlot *s = &bc->slot[i];
        if (!s->job || atomic_load(&s->job->group) != g) continue;
        int target = s->job->gp ? s->job->gp->max_tokens : 1;
        if (s->emitted < target && !atomic_load(s->job->abort)) {
            if (s->emitted + 1 < target && !take_block(bc, g, i)) continue;
            emit(s->job);
            s->emitted++;
        }
        rows++;
    }
    bc->grp[g].steps++;
    bc->grp[g].last_rows = rows;
}

/* The group's jobs' out_len, to catch the engine taking pieces mid-step. */
static size_t out_total(const BatchCore *bc, int g) {
    size_t t = 0;
    for (int i = 0; i < bc->n_slots; i++)
        if (bc->slot[i].job && atomic_load(&bc->slot[i].job->group) == g) t += bc->slot[i].job->out_len;
    return t;
}

/* 1 while device d's last job ran group g and its worker is not idle: the
 * engine has not had that job's DONE, so the group is still that job's. */
static int held(const BatchCore *bc, int g, int d) {
    return bc->dev_group[d] == g && !device_worker_idle(bc->dev[d]);
}

/* The engine took a held group's pieces. */
static void check_pieces(const BatchCore *bc) {
    for (int g = 0; g < bc->n_groups; g++)
        for (int d = 0; d < bc->n_parts; d++)
            if (held(bc, g, d) && out_total(bc, g) < bc->grp[g].out_after) { violation(); break; }
}

int batch_core_run(BatchCore *bc, int g, int d, int may_fence, DvFence *fence) {
    *fence = (DvFence)DV_FENCE_NONE;
    int last = bc->n_parts - 1;
    /* Device d's worker runs this job now: its previous one is done. */
    bc->dev_group[d] = -1;
    check_pieces(bc);
    for (int o = 0; o < bc->n_parts; o++)
        if (o != d && held(bc, g, o)) violation();
    bc->dev_group[d] = g;
    FakeGroup *gr = &bc->grp[g];
    int completed = 0, fenced = 0;
    if (gr->in_flight) {                                 /* collect the GPU stage */
        if (d != last) violation();
        end_fence(bc, g);
        consume(bc, g);
        completed = 1;
    }
    for (;;) {
        if (gr->stage == bc->n_parts) {
            if (d != last) break;
            int jobs = boundary(bc, g);
            if (completed || jobs == 0) break;
            gr->stage = 0;
        }
        if (gr->stage != d) break;                       /* part p runs on device p */
        if (bc->holder[d] >= 0 && bc->holder[d] != g) {  /* another group's stage holds the part */
            violation();
            break;
        }
        /* As the real core: the stage moves on when the part's begin
         * returns, and the collect (copy or sampling) follows on this
         * device's thread, so batch_core_next already names the next
         * device while this job still holds the group, and the step's
         * pieces sit in the jobs' buffers until the engine has its DONE.
         * A GPU stage the engine lets fly is collected by a later run. */
        gr->stage++;
        if (gr->stage == bc->n_parts && may_fence && begin_fence(bc, g, fence) == 0) {
            fenced = 1; break;
        }
        if (gr->stage == bc->n_parts) {
            consume(bc, g);
            completed = 1;
        }
    }
    gr->out_after = out_total(bc, g);
    atomic_store(&bc->kv_held, bc->pool - bc->pool_free);
    return fenced;
}

int batch_core_next(const BatchCore *bc, int g, int *collect) {
    const FakeGroup *gr = &bc->grp[g];
    int last = bc->n_parts - 1;
    *collect = gr->in_flight;
    if (gr->in_flight) return last;
    if (gr->stage < bc->n_parts) {
        int h = bc->holder[gr->stage];
        return h >= 0 && h != g ? -1 : gr->stage;
    }
    int admit = g == 0 && atomic_load(&bc->n_waiting) > 0 && atomic_load(&bc->n_active) < bc->n_slots;
    return gr->n_jobs > 0 || admit ? last : -1;
}

int batch_core_groups(const BatchCore *bc) { return bc ? bc->n_groups : 0; }
int batch_core_gpu(const BatchCore *bc) { (void)bc; return 1; }

void batch_core_iterate(BatchCore *bc) { (void)bc; violation(); }   /* the engine never calls it */

int batch_core_busy(const BatchCore *bc) {
    return bc && (atomic_load(&bc->n_waiting) > 0 || atomic_load(&bc->n_active) > 0);
}

BatchCoreJob *batch_core_take_done(BatchCore *bc) {
    if (!bc) return NULL;
    check_pieces(bc);
    if (!bc->done_head) {
        BatchCoreJob *lifo = (BatchCoreJob *)atomic_exchange(&bc->done, (uintptr_t)0), *fifo = NULL;
        while (lifo) { BatchCoreJob *nx = lifo->next; lifo->next = fifo; fifo = lifo; lifo = nx; }
        bc->done_head = fifo;
    }
    BatchCoreJob *j = bc->done_head;
    if (j) { bc->done_head = j->next; j->next = NULL; }
    return j;
}

void batch_core_reset_caches(BatchCore *bc) { (void)bc; }

void batch_core_reset(BatchCore *bc) {
    if (!bc) return;
    for (int d = 0; d < bc->n_parts; d++)
        if (!device_worker_idle(bc->dev[d])) violation();
    for (int g = 0; g < bc->n_groups; g++) end_fence(bc, g);
    memset(bc->slot, 0, sizeof(bc->slot));
    for (int d = 0; d < bc->n_parts; d++) bc->dev_group[d] = bc->holder[d] = -1;
    bc->pool_free = bc->pool;
    for (int g = 0; g < bc->n_groups; g++) {
        bc->grp[g].stage = bc->n_parts;
        bc->grp[g].n_jobs = 0;
        bc->grp[g].out_after = 0;
    }
    atomic_store(&bc->inbox, (uintptr_t)0);
    atomic_store(&bc->done, (uintptr_t)0);
    for (BatchCoreJob *j = batch_core_take_fetch(bc); j; j = j->next) {   /* not taken yet */
        batch_core_fetch_free(j->fetch);
        j->fetch = NULL;
    }
    bc->pend_head = bc->pend_tail = bc->done_head = NULL;
    atomic_store(&bc->n_waiting, 0);
    atomic_store(&bc->n_active, 0);
}

int batch_core_last_rows(const BatchCore *bc, int g) { return bc ? bc->grp[g].last_rows : 0; }
/* The fake's steps never fail, so its device is never lost. */
int batch_core_device_lost(const BatchCore *bc) { (void)bc; return 0; }

unsigned batch_core_steps(const BatchCore *bc, int g, double *last_secs) {
    *last_secs = 0.001;
    return bc ? bc->grp[g].steps : 0;
}

long long batch_core_started(const BatchCore *bc, int g) { return bc ? bc->grp[g].started : 0; }
long long batch_core_kv_committed(const BatchCore *bc) { return bc ? bc->pool - bc->pool_free : 0; }
/* The engine asks on every pass of its loop while a device job is out. */
long long batch_core_kv_held(const BatchCore *bc) {
    if (fake_core_on_pass) fake_core_on_pass();
    return bc ? atomic_load(&bc->kv_held) : 0;
}
long long batch_core_preemptions(const BatchCore *bc) { return bc ? bc->preemptions : 0; }
long long batch_core_kv_waits(const BatchCore *bc) { (void)bc; return 0; }
long long batch_core_kv_peak(const BatchCore *bc) { (void)bc; return 0; }
int batch_core_drafts(const BatchCore *bc) { (void)bc; return 0; }   /* never drafts */
int batch_core_drafts_mtp(const BatchCore *bc) { (void)bc; return 0; }
int batch_core_drafts_dflash(const BatchCore *bc) { (void)bc; return 0; }
int batch_core_drafts_on_request(const BatchCore *bc) { (void)bc; return 0; }
const char *batch_core_spec_refusal(const MoEConfig *mc, const BatchCoreOptions *opt) {
    (void)mc; (void)opt;
    return NULL;   /* the fake core never drafts (batch_core_drafts) */
}
const char *batch_core_spec_note(const BatchCore *bc) { (void)bc; return NULL; }
long long batch_core_spec_proposed(const BatchCore *bc) { (void)bc; return 0; }
long long batch_core_spec_accepted(const BatchCore *bc) { (void)bc; return 0; }
long long batch_core_kv_budget(const BatchCore *bc) { (void)bc; return 0; }
int batch_core_prefill_floor(const BatchCore *bc) { (void)bc; return 0; }   /* no prefill device */
int batch_core_prefill_off(const BatchCore *bc) { (void)bc; return 0; }
long long batch_core_prefill_chunks(const BatchCore *bc, int cpu) { (void)bc; (void)cpu; return 0; }
/* api/engine_child.c (the engine process's transport) is left out of the
 * simulation; api_info.o, served_model.o and lora_endpoint.o, which the
 * DST keeps, ask whether they run in an engine process (they do not) and
 * name the isolated server's calls, which no simulated server makes. */
int engine_child_is(void) { return 0; }
char *api_engine_state_call(ApiContext *ctx, uint8_t what, const void *body, size_t n,
                            int64_t timeout_ns) {
    (void)ctx; (void)what; (void)body; (void)n; (void)timeout_ns;
    return NULL;
}
void api_engine_state_post(ApiContext *ctx, uint8_t what, const void *body, size_t n,
                           int leave_k) {
    (void)ctx; (void)what; (void)body; (void)n; (void)leave_k;
}
int engine_child_set_engine(int k, EngineShared *sh) { (void)k; (void)sh; return -1; }
int api_engine_lora_call(ApiContext *ctx, int load, const char *name, const char *model,
                         const char *path, int replace, char *why, size_t why_cap) {
    (void)ctx; (void)load; (void)name; (void)model; (void)path; (void)replace; (void)why;
    (void)why_cap;
    return 0;
}

/* Read by the engine link's snapshots (engine_snapshot_fill): none here. */
long long batch_core_prefill_rows(const BatchCore *bc) { (void)bc; return 0; }
long long batch_core_prefill_declined(const BatchCore *bc) { (void)bc; return 0; }
long long batch_core_kv_disk_skips(const BatchCore *bc) { (void)bc; return 0; }
void batch_core_demotes(const BatchCore *bc, BatchCoreDemotes *out) {
    (void)bc;
    memset(out, 0, sizeof(*out));
}
int batch_core_paged(const MoEConfig *mc, const BatchCoreOptions *opt) {
    (void)mc;
    return opt && !opt->n_parts;
}
int batch_core_admission(const BatchCore *bc) {
    return bc && bc->reserve ? BATCH_CORE_ADMIT_RESERVE : BATCH_CORE_ADMIT_ESTIMATE;
}
const char *batch_core_admission_refusal(const MoEConfig *mc, const BatchCoreOptions *opt) {
    (void)mc; (void)opt;
    return NULL;
}


