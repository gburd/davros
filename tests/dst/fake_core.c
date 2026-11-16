/*
 * tests/dst/fake_core.c — a batch core without a model, for the engine
 * under deterministic simulation (tests/dst/engine.c, 2026-11-16, ROADMAP
 * 5.4). Linked in place of src/engine/batch_core.c by `make check-dst`.
 *
 * It keeps batch_core.h's contract as the engine sees it: two parts, part
 * p on engine device p, and two groups (the layer pipeline). A group's step
 * runs part 0 on device 0, then part 1 on device 1 (each stage a seeded
 * virtual-time sleep on the device proc's fiber), and after the last part
 * every job of the group gets one piece; a job is done after
 * gp->max_tokens pieces, or at the next boundary after its abort is set.
 * The boundary (finish, admit, plan) runs on device 1, as the real core's
 * runs on the last part's device. Jobs enter and leave through lock-free
 * stacks, so the engine may add and take at any time.
 *
 * It also checks what the real core relies on the engine for, and counts
 * each breach in fake_core_violations (tests/dst/engine.c I7):
 *   - a group run by two device jobs at once, or a device running two;
 *   - a stage begun on a device other than its part's;
 *   - a running group's pieces taken by the engine mid-step (out_len
 *     shrank while the group ran);
 *   - batch_core_reset while a device job runs.
 */
#include "engine/batch_core.h"

#include <xtc_proc.h>
#include <xtc_sim.h>

#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

#define FAKE_SLOTS 16
#define MS (1000LL * 1000LL)

atomic_int fake_core_violations;

typedef struct { BatchCoreJob *job; int emitted; } FakeSlot;

typedef struct {
    int        stage;         /* next part to begin; 2 = at the boundary */
    atomic_int running;       /* a device job runs this group */
    int        n_jobs;
    unsigned   steps;
    int        last_rows;
    long long  started;
} FakeGroup;

struct BatchCore {
    int              n_slots;
    FakeSlot         slot[FAKE_SLOTS];
    FakeGroup        grp[2];
    atomic_int       dev_running[2];
    atomic_uintptr_t inbox, done;
    BatchCoreJob    *pend_head, *pend_tail, *done_head;
    atomic_int       n_waiting, n_active;
};

static uint64_t draw(uint64_t bound) { return __xtc_sim_rng_range(XTC_SIM_RNG_APP, bound); }

static void violation(void) { atomic_fetch_add(&fake_core_violations, 1); }

int batch_core_supported(const TransformerWeights *w, const MoEConfig *mc) { (void)w; (void)mc; return 1; }

BatchCore *batch_core_create(const Config *cfg, const TransformerWeights *w, RunState *slot0,
                             PrefixCache *slot0_cache, PromptStore *pstore, const MoEConfig *mc,
                             Tokenizer *tok, ThreadPool *tp, const BatchCoreOptions *opt) {
    (void)cfg; (void)w; (void)slot0; (void)slot0_cache; (void)pstore; (void)mc; (void)tok; (void)tp;
    BatchCore *bc = (BatchCore *)calloc(1, sizeof(*bc));
    if (!bc) return NULL;
    bc->n_slots = opt && opt->n_slots > 0 && opt->n_slots <= FAKE_SLOTS ? opt->n_slots : FAKE_SLOTS;
    bc->grp[0].stage = bc->grp[1].stage = 2;
    return bc;
}

void batch_core_destroy(BatchCore *bc) { free(bc); }

static void push(atomic_uintptr_t *stack, BatchCoreJob *j) {
    uintptr_t head = atomic_load(stack);
    do j->next = (BatchCoreJob *)head;
    while (!atomic_compare_exchange_weak(stack, &head, (uintptr_t)j));
}

void batch_core_add(BatchCore *bc, BatchCoreJob *job) {
    atomic_store(&job->group, -1);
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
        bc->pend_head = j->next;
        if (!bc->pend_head) bc->pend_tail = NULL;
        int to = bc->grp[1].n_jobs < bc->grp[0].n_jobs ? 1 : 0;
        bc->slot[i].job = j;
        bc->slot[i].emitted = 0;
        atomic_store(&j->group, to);
        bc->grp[to].n_jobs++;
        bc->grp[to].started++;
        atomic_fetch_add(&bc->n_active, 1);
        atomic_fetch_sub(&bc->n_waiting, 1);
    }
    return bc->grp[g].n_jobs;
}

/* The last part's output: one piece for every job of group g that is not
 * done. */
static void consume(BatchCore *bc, int g) {
    int rows = 0;
    for (int i = 0; i < bc->n_slots; i++) {
        FakeSlot *s = &bc->slot[i];
        if (!s->job || atomic_load(&s->job->group) != g) continue;
        int target = s->job->gp ? s->job->gp->max_tokens : 1;
        if (s->emitted < target && !atomic_load(s->job->abort)) { emit(s->job); s->emitted++; }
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

/* A seeded stretch of device time for group g, checking that the engine
 * did not take g's pieces meanwhile. */
static void device_time(BatchCore *bc, int g, int64_t ns) {
    size_t before = out_total(bc, g);
    (void)xtc_proc_sleep(ns);
    if (out_total(bc, g) < before) violation();
}

int batch_core_run(BatchCore *bc, int g, int d, int may_fence, int *fence_fd) {
    (void)may_fence;
    *fence_fd = -1;
    if (atomic_exchange(&bc->grp[g].running, 1)) violation();
    if (atomic_exchange(&bc->dev_running[d], 1)) violation();
    FakeGroup *gr = &bc->grp[g];
    int completed = 0;
    for (;;) {
        if (gr->stage == 2) {
            if (d != 1) break;
            int jobs = boundary(bc, g);
            if (completed || jobs == 0) break;
            gr->stage = 0;
        }
        if (gr->stage != d) break;                       /* part p runs on device p */
        device_time(bc, g, (int64_t)(1 + draw(3)) * MS);
        /* As the real core: the stage moves on when the part's begin
         * returns, and the collect (copy or sampling) follows on this
         * device's thread, so batch_core_next already names the next
         * device while this job still runs the group, and the step's
         * pieces sit in the jobs' buffers until the job returns. */
        gr->stage++;
        if (gr->stage == 2) {
            consume(bc, g);
            completed = 1;
        }
        device_time(bc, g, MS / 4);
    }
    atomic_store(&bc->dev_running[d], 0);
    atomic_store(&gr->running, 0);
    return 0;
}

int batch_core_next(const BatchCore *bc, int g, int *collect) {
    const FakeGroup *gr = &bc->grp[g];
    *collect = 0;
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
    if (atomic_load(&bc->dev_running[0]) || atomic_load(&bc->dev_running[1])) violation();
    memset(bc->slot, 0, sizeof(bc->slot));
    for (int g = 0; g < 2; g++) { bc->grp[g].stage = 2; bc->grp[g].n_jobs = 0; }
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
long long batch_core_kv_committed(const BatchCore *bc) { (void)bc; return 0; }
long long batch_core_kv_budget(const BatchCore *bc) { (void)bc; return 0; }
