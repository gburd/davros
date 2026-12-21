/*
 * engine/device_worker.c — see engine/device_worker.h.
 */
#include "core/log.h"
#include "backend/backend.h"
#include "engine/device_worker.h"
#include "runtime/xtc_rt.h"
#include "runtime/rt_stats.h"

#include <xtc_dispatch.h>
#include <xtc_future.h>
#include <xtc_inject.h>
#include <xtc_sim.h>
#include <xtc_sync.h>
#include <xtc_thread.h>

#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* One job in flight. Written by the submitter before it signals `go`, read
 * by the device thread after its wait returns (the notify's lock orders
 * the two), and freed by the completion fiber. */
typedef struct {
    struct DeviceWorker *dw;
    void              (*fn)(void *);
    void               *arg;
    uint64_t            tag;
    int64_t             t_submit;   /* xtc_clock_mono at submit: davros_device_handoff_seconds */
    xtc_sim_external_t      *ext;        /* xtc_sim_external_begin's token: NULL outside a simulation run */
    xtc_future_t       *prev_done;  /* the previous completion fiber's future, consumed by this one's */
} DeviceJob;

struct DeviceWorker {
    pthread_t        thread;
    char             name[16];
    int              lane;          /* xtc_sim_external_begin lane: one FIFO per worker */
    int              cpu;           /* pinned to it (device_worker_start_on); -1: not pinned */
    atomic_uintptr_t loop;          /* xtc_loop_t *: where the completion fiber runs (the engine's loop) */
    xtc_notify_t    *go;            /* submit -> device thread: a job is in `job` */
    atomic_uintptr_t job;           /* DeviceJob *: the job handed over, 0 while none (-std=c99: no _Atomic(T *)) */
    xtc_atomic_pid_t owner;         /* gets DeviceDone; set_owner may move it mid-job */
    atomic_int       busy;          /* a job is queued, running or being reported */
    atomic_int       stopping;
    atomic_int       dispatching;   /* the device thread is inside xtc_dispatch on `loop` */
    /* Device-busy accounting for /metrics (runtime/rt_stats.h): the time
     * fn ran, and the number of jobs. */
    atomic_llong     busy_ns;
    atomic_llong     jobs;
    /* The last completion fiber's future (written by the delivery, which
     * runs one job at a time). libxtc has no public way to drop a future
     * unread, so each completion fiber consumes its predecessor's, and
     * stop_join the last one. */
    xtc_future_t    *last_done;
    /* DvHost.run_par's pool for this thread (backend.h): bound by
     * device_main, freed by stop_join after the join. */
    DvParPool        par;
};

/* A DONE nobody takes in this long is dropped (no engine came back). */
#define DEVICE_DONE_WAIT_NS (100LL * 1000 * 1000 * 1000)

/* Under a simulation run, a job's completion is delivered at a seeded
 * virtual time up to this long after its submit (xtc_sim_external_begin):
 * the device time the simulation models. */
#define DEVICE_SIM_MAX_DELAY_NS (4LL * 1000 * 1000)

/* The completion fiber, on the owner's loop: deliver DeviceDone to the
 * current owner, waiting for room in its mailbox (xtc_send_wait, woken by
 * the owner's receive), so the device thread is free for the next job as
 * soon as fn returns.
 * `busy` clears before the owner is read: the engine submits its next job
 * as soon as it reads the DONE, and that submit must find the worker free.
 * A restarted engine stores itself as owner before it reads `busy`, so a
 * DONE read after `busy` cleared goes to it; one sent to a dead owner
 * (XTC_E_INVAL) is one whose successor already found the device idle, and
 * is dropped (the restarted engine also polls for idle while it recovers).
 * It first waits for the previous job's completion fiber, which a full
 * mailbox may still hold, so DONEs leave in job order. stop_join waits for
 * the last fiber's future (dw->last_done) before freeing dw. */
static int report_done(void *arg) {
    DeviceJob *j = (DeviceJob *)arg;
    DeviceWorker *dw = j->dw;
    if (j->prev_done) (void)xtc_future_await(j->prev_done, NULL);
    DeviceDone done = { DEVICE_MSG_DONE, j->tag };
    free(j);
    atomic_store(&dw->busy, 0);
    (void)xtc_send_wait(xtc_atomic_pid_load(&dw->owner), &done, sizeof(done), DEVICE_DONE_WAIT_NS);
    return 0;
}

/* Waits up to timeout_ns for the last completion fiber (dw->last_done)
 * and consumes its future. Returns 1 when no fiber is left, or 0 when the
 * wait ran out and the fiber still runs: dw->last_done then stays, for the
 * next fiber or stop_join to consume. */
static int last_done_settled(DeviceWorker *dw, int64_t timeout_ns) {
    if (dw->last_done && xtc_err_is_timeout(xtc_future_wait(dw->last_done, NULL, timeout_ns)))
        return 0;
    dw->last_done = NULL;
    return 1;
}

/* The job's completion: hands report_done to the loop as a fiber
 * (xtc_dispatch), so neither the device thread nor the simulator's waits
 * on a full mailbox or on the previous fiber; with no loop (the worker was
 * started without one, or the app stopped) the DONE is sent here, after
 * the previous fiber finished. Runs on the device thread once fn returns
 * (xtc_sim_external_complete calls it at once outside a simulation run),
 * or, under a run, on the simulator's thread at the job's seeded due time,
 * where it must not block. One job at a time, so two of these never run
 * at once.
 * The wait for the previous fiber is bounded by its own send's bound
 * (DEVICE_DONE_WAIT_NS): past that the loop no longer runs it (stopped,
 * not finalized), and on the simulator's thread a timed wait expires at
 * once. The DONE then goes first, and the next fiber or stop_join
 * consumes the old future; the engine drops the late one by its tag. When
 * stopping, no DONE is sent and nothing waits. */
static void deliver_done(void *arg) {
    DeviceJob *j = (DeviceJob *)arg;
    DeviceWorker *dw = j->dw;
    xtc_future_t *fut = NULL;
    j->prev_done = dw->last_done;
    atomic_store(&dw->dispatching, 1);
    xtc_loop_t *loop = (xtc_loop_t *)atomic_load(&dw->loop);
    int sent = loop && !atomic_load(&dw->stopping) &&
               xtc_dispatch(loop, report_done, j, &fut, NULL) == XTC_OK;
    atomic_store(&dw->dispatching, 0);
    if (sent) { dw->last_done = fut; return; }
    if (dw->last_done && !atomic_load(&dw->stopping) && !last_done_settled(dw, DEVICE_DONE_WAIT_NS))
        DLOG_WARN("[device {}] the previous completion is still being delivered; "
                  "sending this one first", dw->name);
    DeviceDone done = { DEVICE_MSG_DONE, j->tag };
    free(j);
    atomic_store(&dw->busy, 0);
    if (!atomic_load(&dw->stopping))
        (void)xtc_send(xtc_atomic_pid_load(&dw->owner), &done, sizeof(done));
}

static void *device_main(void *arg) {
    DeviceWorker *dw = (DeviceWorker *)arg;
    int registered = 0;
    if (dw->cpu >= 0) (void)xtc_thread_set_cpus(&dw->cpu, 1);
    dv_par_pool_bind(&dw->par);
    for (;;) {
        (void)xtc_notify_wait(dw->go, -1);   /* a plain thread: spins briefly, then a condvar */
        DeviceJob *j = (DeviceJob *)atomic_exchange(&dw->job, (uintptr_t)0);
        if (!j) {
            if (atomic_load(&dw->stopping)) break;
            continue;
        }
        /* The thread's identity in libxtc's traces: its sends and its
         * xtc_tail_app events carry a pseudo-pid, and the tail records its
         * name. At the first job, not at start: the server turns the tail on
         * after it starts the device threads, and the name is recorded only
         * while the tail is on. */
        if (!registered) registered = xtc_thread_register(dw->name, NULL) == XTC_OK;
        int64_t t0 = xtc_clock_mono();
        xtc_hist_record(davros_stats.handoff, t0 - j->t_submit);
        /* tests and fault injection: a step about to run on the device */
        XTC_INJECTION_POINT("davros.device.before_run");
        j->fn(j->arg);
        atomic_fetch_add(&dw->busy_ns, xtc_clock_mono() - t0);
        atomic_fetch_add(&dw->jobs, 1);
        (void)xtc_sim_external_complete(j->ext, deliver_done, j);
        /* tests: the job's completion is handed over (tests/dst waits for
         * it before the simulation goes on) */
        XTC_INJECTION_POINT("davros.device.completed");
    }
    dv_par_pool_bind(NULL);
    return NULL;
}

DeviceWorker *device_worker_start(const char *name) { return device_worker_start_on(name, -1); }

DeviceWorker *device_worker_start_on(const char *name, int cpu) {
    DeviceWorker *dw = (DeviceWorker *)calloc(1, sizeof(*dw));
    if (!dw) return NULL;
    snprintf(dw->name, sizeof(dw->name), "%s", name ? name : "dev");
    dw->cpu = cpu;
    static atomic_int lanes;
    dw->lane = atomic_fetch_add(&lanes, 1) % 16;   /* libxtc keeps 16 lanes */
    if (xtc_notify_create(NULL, &dw->go) != XTC_OK) {
        free(dw);
        return NULL;
    }
    /* Created with every signal blocked (inherited mask), so process-directed
     * signals such as SIGINT/SIGTERM never land on the compute thread. */
    int rc = davros_rt_thread_create(&dw->thread, device_main, dw);
    if (rc != 0) {
        xtc_notify_destroy(dw->go);
        free(dw);
        return NULL;
    }
    return dw;
}

int device_worker_submit(DeviceWorker *dw, void (*fn)(void *), void *arg,
                         xtc_pid_t reply_to, uint64_t tag) {
    if (!dw || !fn || atomic_load(&dw->stopping)) return -1;
    int expect = 0;
    if (!atomic_compare_exchange_strong(&dw->busy, &expect, 1)) return -1;   /* one at a time */
    DeviceJob *j = (DeviceJob *)malloc(sizeof(*j));
    if (!j) { atomic_store(&dw->busy, 0); return -1; }
    j->dw = dw;
    j->fn = fn;
    j->arg = arg;
    j->tag = tag;
    j->t_submit = xtc_clock_mono();
    /* Outside a simulation run (and when the submitter is not on one of its
     * fibers) the token is NULL and the completion is delivered at once. */
    if (xtc_sim_external_begin(dw->lane, DEVICE_SIM_MAX_DELAY_NS, &j->ext) != XTC_OK) j->ext = NULL;
    xtc_atomic_pid_store(&dw->owner, reply_to);
    atomic_store(&dw->job, (uintptr_t)j);
    (void)xtc_notify_signal(dw->go);
    /* tests: the job is handed over (tests/dst waits here until the device
     * thread has run it, so the job runs in step with the simulation) */
    XTC_INJECTION_POINT("davros.device.submitted");
    return 0;
}

void device_worker_set_loop(DeviceWorker *dw, xtc_loop_t *loop) {
    if (!dw) return;
    atomic_store(&dw->loop, (uintptr_t)loop);
    /* Detaching (loop NULL, before the loop is destroyed): wait out a
     * dispatch that read the old loop, so none reaches a freed one. */
    if (!loop) while (atomic_load(&dw->dispatching)) sched_yield();
}

void device_worker_set_owner(DeviceWorker *dw, xtc_pid_t pid) {
    if (dw) xtc_atomic_pid_store(&dw->owner, pid);
}

int device_worker_idle(DeviceWorker *dw) {
    return !dw || !atomic_load(&dw->busy);
}

void device_worker_busy(DeviceWorker *dw, int64_t *busy_ns, int64_t *jobs) {
    *busy_ns = dw ? atomic_load(&dw->busy_ns) : 0;
    *jobs = dw ? atomic_load(&dw->jobs) : 0;
}

void device_worker_stop_join(DeviceWorker *dw) {
    if (!dw) return;
    /* Called after the app stopped: no fiber may be dispatched any more.
     * A job still running finishes (fn cannot be interrupted); the thread
     * then sees `stopping`, drops the completion and exits. */
    atomic_store(&dw->loop, (uintptr_t)0);
    atomic_store(&dw->stopping, 1);
    (void)xtc_notify_signal(dw->go);
    pthread_join(dw->thread, NULL);
    dv_par_pool_free(&dw->par);   /* the thread makes no more run_par calls */
    /* The last completion fiber may still run on the loop (its send, or
     * the return after `busy` went to 0): wait for its future, which
     * resolves when it returns, or when the loop is finalized with it
     * unrun (the dispatch's finalizer drops the promise). A bounded wait:
     * a loop that is stopped but not finalized would never run it. */
    if (!last_done_settled(dw, 5LL * 1000 * 1000 * 1000)) {
        DLOG_ERROR("[device {}] completion fiber did not finish; leaking the worker", dw->name);
        return;
    }
    free((DeviceJob *)atomic_exchange(&dw->job, (uintptr_t)0));   /* submitted, never started */
    xtc_notify_destroy(dw->go);
    free(dw);
}
