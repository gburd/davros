/*
 * tests/dst/fake_core.c — a batch core without a model, for the engine
 * under deterministic simulation (tests/dst/engine.c, 2026-11-16, ROADMAP
 * 5.4). Linked in place of src/engine/batch_core.c by `make check-dst`.
 *
 * It keeps batch_core.h's contract as the engine sees it: two parts, part
 * p on engine device p, and two groups (the layer pipeline). A group's step
 * runs part 0 on device 0, then part 1 on device 1, and after the last part
 * every job of the group gets one piece; a job is done after
 * gp->max_tokens pieces, or at the next boundary after its abort is set.
 * The boundary (finish, admit, plan) runs on device 1, as the real core's
 * runs on the last part's device. Jobs enter and leave through lock-free
 * stacks, so the engine may add and take at any time.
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
 * The GPU fence path (2026-11-19, libxtc 2.2.0): in the runs that fence
 * (fake_core_fence_on, drawn per run by tests/dst/engine.c) and when the
 * engine allows it (may_fence), part 1's stage on device 1 is left in
 * flight, as a real GPU step is. The run returns a pipe's read end as the
 * stage's fence, and xtc_sim_fd_ready_at makes it readable a seeded 1-3 ms
 * of virtual time later; the engine's fence waiter parks on it in
 * xtc_accel_wait_fence. The group's next run on device 1 collects the
 * stage (its pieces), and part 1 is the group's until then (no other group
 * begins it). In the other runs every stage finishes inside its run (fence
 * -1), as on a device that exports no fence (llvmpipe) or a build without
 * accel support: the engine's layer pipeline without fences.
 *
 * It also checks what the real core relies on the engine for, and counts
 * each breach in fake_core_violations (tests/dst/engine.c I7):
 *   - a group run while the other device's job for it is not done;
 *   - a held group's pieces taken by the engine (out_len shrank between
 *     the run and the worker going idle);
 *   - batch_core_reset while a device job runs;
 * and, in fake_core_early_fences (I9), a stage in flight collected or reset
 * before its fence was due: the GPU would still be writing the rows.
 */
#include "engine/batch_core.h"
#include "engine/device_worker.h"

#include <xtc.h>
#include <xtc_io.h>
#include <xtc_sim.h>

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#define FAKE_SLOTS 16
#define MS (1000LL * 1000LL)

atomic_int fake_core_violations, fake_core_early_fences;
long long fake_core_fences;   /* GPU stages left in flight */
int fake_core_fence_on;       /* this run's GPU stages fence */
/* The engine's device workers, set by tests/dst/engine.c for each run. */

typedef struct { BatchCoreJob *job; int emitted, held; unsigned long long admit_seq; } FakeSlot;

#ifndef DAVROS_DST_INJECT_BUG
#  define DAVROS_DST_INJECT_BUG 0
#endif
#define FAKE_BUG_PREEMPT_DROPS 7   /* a preempted job is never queued again */

typedef struct {
    int        stage;         /* next part to begin; 2 = at the boundary */
    int        in_flight;     /* part 1's stage is on the "GPU": fence_wr, fence_due valid */
    int        fence_rd, fence_wr;   /* the fence pipe (rd: the engine's once returned) */
    int64_t    fence_due;     /* virtual time the fence becomes readable */
    size_t     out_after;     /* the jobs' out_len total when the last run returned */
    int        n_jobs;
    unsigned   steps;
    int        last_rows;
    long long  started;
} FakeGroup;

struct BatchCore {
    int              n_slots;
    FakeSlot         slot[FAKE_SLOTS];
    FakeGroup        grp[2];
    int              dev_group[2];   /* the group of device d's last run, -1 none */
    int              part1_holder;   /* the group whose part 1 stage is in flight, -1 none */
    atomic_uintptr_t inbox, done;
    BatchCoreJob    *pend_head, *pend_tail, *done_head;
    atomic_int       n_waiting, n_active;
    int              pool, pool_free;  /* blocks; pool 0: no paged KV */
    unsigned long long seq;
    long long        preemptions;
    DeviceWorker    *dev[2];         /* its engine's devices (fake_core_bind) */
};

/* The device workers of the engine that runs bc: with --engines N each
 * engine has its own (tests/dst/engine.c). */
void fake_core_bind(BatchCore *bc, DeviceWorker *const dev[2]) {
    bc->dev[0] = dev[0];
    bc->dev[1] = dev[1];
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
    bc->grp[0].stage = bc->grp[1].stage = 2;
    bc->dev_group[0] = bc->dev_group[1] = -1;
    bc->part1_holder = -1;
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
    close(gr->fence_wr);
    gr->in_flight = 0;
    bc->part1_holder = -1;
}

/* Leaves group g's part 1 stage in flight: *fd is its fence, readable a
 * seeded while from now. Returns 0, or -1 when this run does not fence or
 * no pipe could be made (the stage then finishes on this thread). */
static int begin_fence(BatchCore *bc, int g, int *fd) {
    FakeGroup *gr = &bc->grp[g];
    int p[2];
    if (!fake_core_fence_on || pipe(p) != 0) return -1;
    if (p[0] >= FENCE_FD_MAX) {
        close(p[0]);
        close(p[1]);
        return -1;
    }
    gr->fence_due = xtc_clock_mono() + (int64_t)(1 + xtc_sim_rand(3)) * MS;
    if (xtc_sim_fd_ready_at(p[0], gr->fence_due, XTC_IO_READABLE) != XTC_OK) {
        close(p[0]);
        close(p[1]);
        return -1;
    }
    g_fence_owner[p[0]] = bc;
    gr->fence_rd = *fd = p[0];
    gr->fence_wr = p[1];
    gr->in_flight = 1;
    bc->part1_holder = g;
    fake_core_fences++;
    return 0;
}

void batch_core_destroy(BatchCore *bc) {
    if (!bc) return;
    for (int g = 0; g < 2; g++)
        if (bc->grp[g].in_flight) { fence_withdraw(bc, bc->grp[g].fence_rd); close(bc->grp[g].fence_wr); }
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

/* The boundary of group g: finish its done jobs, then admit waiting ones
 * (each into the group with fewer jobs). Returns g's job count. */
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
    for (int i = 0; i < bc->n_slots && bc->pend_head; i++) {
        if (bc->slot[i].job) continue;
        BatchCoreJob *j = bc->pend_head;
        /* A resumed job's emitted pieces live in its session's step. */
        int emitted = j->prepared == 2 ? j->g.step : 0, need = emitted + 1;
        if (bc->pool && need + atomic_load(&bc->n_active) > bc->pool_free && atomic_load(&bc->n_active) > 0)
            break;   /* wait for blocks */
        bc->pend_head = j->next;
        if (!bc->pend_head) bc->pend_tail = NULL;
        int to = bc->grp[1].n_jobs < bc->grp[0].n_jobs ? 1 : 0;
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
    for (int g = 0; g < 2; g++)
        if ((held(bc, g, 0) || held(bc, g, 1)) && out_total(bc, g) < bc->grp[g].out_after) violation();
}

int batch_core_run(BatchCore *bc, int g, int d, int may_fence, int *fence_fd) {
    *fence_fd = -1;
    /* Device d's worker runs this job now: its previous one is done. */
    bc->dev_group[d] = -1;
    check_pieces(bc);
    if (held(bc, g, 1 - d)) violation();
    bc->dev_group[d] = g;
    FakeGroup *gr = &bc->grp[g];
    int completed = 0, fenced = 0;
    if (gr->in_flight) {                                 /* collect the GPU stage */
        if (d != 1) violation();
        end_fence(bc, g);
        consume(bc, g);
        completed = 1;
    }
    for (;;) {
        if (gr->stage == 2) {
            if (d != 1) break;
            int jobs = boundary(bc, g);
            if (completed || jobs == 0) break;
            gr->stage = 0;
        }
        if (gr->stage != d) break;                       /* part p runs on device p */
        if (d == 1 && bc->part1_holder >= 0) break;       /* another group's stage holds part 1 */
        /* As the real core: the stage moves on when the part's begin
         * returns, and the collect (copy or sampling) follows on this
         * device's thread, so batch_core_next already names the next
         * device while this job still holds the group, and the step's
         * pieces sit in the jobs' buffers until the engine has its DONE.
         * A GPU stage the engine lets fly is collected by a later run. */
        gr->stage++;
        if (gr->stage == 2 && may_fence && begin_fence(bc, g, fence_fd) == 0) { fenced = 1; break; }
        if (gr->stage == 2) {
            consume(bc, g);
            completed = 1;
        }
    }
    gr->out_after = out_total(bc, g);
    return fenced;
}

int batch_core_next(const BatchCore *bc, int g, int *collect) {
    const FakeGroup *gr = &bc->grp[g];
    *collect = gr->in_flight;
    if (gr->in_flight) return 1;
    if (gr->stage == 1 && bc->part1_holder >= 0) return -1;
    if (gr->stage < 2) return gr->stage;
    int admit = g == 0 && atomic_load(&bc->n_waiting) > 0 && atomic_load(&bc->n_active) < bc->n_slots;
    return gr->n_jobs > 0 || admit ? 1 : -1;
}

int batch_core_groups(const BatchCore *bc) { (void)bc; return 2; }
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
    if (!device_worker_idle(bc->dev[0]) || !device_worker_idle(bc->dev[1])) violation();
    for (int g = 0; g < 2; g++) end_fence(bc, g);
    memset(bc->slot, 0, sizeof(bc->slot));
    bc->dev_group[0] = bc->dev_group[1] = -1;
    bc->pool_free = bc->pool;
    for (int g = 0; g < 2; g++) { bc->grp[g].stage = 2; bc->grp[g].n_jobs = 0; bc->grp[g].out_after = 0; }
    atomic_store(&bc->inbox, (uintptr_t)0);
    atomic_store(&bc->done, (uintptr_t)0);
    bc->pend_head = bc->pend_tail = bc->done_head = NULL;
    atomic_store(&bc->n_waiting, 0);
    atomic_store(&bc->n_active, 0);
}

int batch_core_last_rows(const BatchCore *bc, int g) { return bc ? bc->grp[g].last_rows : 0; }

unsigned batch_core_steps(const BatchCore *bc, int g, double *last_secs) {
    *last_secs = 0.001;
    return bc ? bc->grp[g].steps : 0;
}

long long batch_core_started(const BatchCore *bc, int g) { return bc ? bc->grp[g].started : 0; }
long long batch_core_kv_committed(const BatchCore *bc) { return bc ? bc->pool - bc->pool_free : 0; }
long long batch_core_preemptions(const BatchCore *bc) { return bc ? bc->preemptions : 0; }
long long batch_core_kv_budget(const BatchCore *bc) { (void)bc; return 0; }


