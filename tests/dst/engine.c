/*
 * tests/dst_engine.c — the engine proc under libxtc's deterministic
 * simulation (ROADMAP Stage 2.5, 2026-11-10). Built only by `make check-dst`
 * against a libxtc configured --with-io-backend=sim; not part of `make test`.
 *
 * Everything that schedules generations runs as in the server: the real
 * engine.c under a supervisor (TRANSIENT, as in http_server.c), the real
 * admission queue, cancellation, delivery retries and restart recovery.
 * What is simulated:
 *   - the devices: two procs on their own loops (EngineDeviceOps, cpu0 and
 *     gpu0), so device work takes seeded virtual time instead of running
 *     on OS threads;
 *   - the batch core (tests/dst/fake_core.c, 2026-11-16): two parts on the
 *     two devices and two groups, the layer pipeline (ROADMAP 5.4), each
 *     stage a seeded sleep; about half the requests are batched;
 *   - the requests: N procs on other loops, each with a seeded script:
 *     wait for the answer; cancel itself by id after a delay; exit early
 *     (the engine must free its job); read its mailbox late;
 *   - chaos: the engine is killed at seeded times (restart recovery).
 * The run is a pure function of the seed: same seed, same event log.
 *
 * Invariants checked when the run ends:
 *   I1 every request that stayed alive got exactly one DONE or REJECTED;
 *   I2 a request that exited early had its job either freed exactly once by
 *      the engine (free_fn) or handed back (an answer in its mailbox: then
 *      the request owned it), never both; no live request's job was freed;
 *   I3 units and the queue are back to 0 (in_use, waiting);
 *   I4 jobs started in the order they were admitted (strict FIFO), except
 *      across an engine restart, which rejects what was running;
 *   I5 restarts counted == kills that hit a live engine;
 *   I6 a job never ran on the device after its answer was delivered;
 *   I7 the fake core saw no breach of its contract (a group or device run
 *      by two jobs at once, a stage on the wrong device, pieces taken from
 *      a running group, a reset under a running device job);
 *   I8 a batched request answered DONE that ran to its length got all its
 *      pieces (a REJECTED one, after a restart, may lose the last ones).
 *
 * Paged KV (2026-11-17, ROADMAP 3.3c): in about half the runs the fake core
 * has 8 slots and a block pool sized for 3 of 8 batched requests at their
 * longest, so running requests are preempted and resumed; I1, I3 and I8
 * must still hold (every admitted job finishes, with all its pieces).
 * I4 compares the engine's grant order (EngineJob.grant_seq) with the
 * admission order. It used to compare the order the requests received
 * ENGINE_STARTED in, which requests on two loops read in an order the
 * engine did not send: it failed at capacity 8, and at 1-3 on seed
 * 0xd467e1bb89bbe2cd, with the engine's own order right.
 *
 * Usage: dst_engine [n_seeds] [base_seed]   (exit 1 on the first failure,
 * printing the seed; rerun with that seed as base and n_seeds 1 to replay)
 */
#include "engine/engine.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_exec.h>
#include <xtc_orc.h>
#include <xtc_proc.h>
#include <xtc_sim.h>
#include <xtc_inject.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N_LOOPS     3

/* engine.c's decision sites: how many runs reached each, and took its
 * pessimal branch. */
static const char *const SITES[] = { "davros.engine.admit", "davros.engine.grant",
                                     "davros.engine.deliver", "davros.engine.recover" };
#define N_SITES 4
static int g_site_reached[N_SITES], g_site_taken[N_SITES];

#define MAX_REQ     24
#define MS          (1000LL * 1000LL)

/* ── Seeded draws (the APP stream: independent of scheduling) ───────────── */

static uint64_t draw(uint64_t bound) { return xtc_sim_rand(bound); }

/* Attached to every decision site: sometimes park the engine there for a
 * seeded while, so a chaos kill can land in the middle of admit, grant,
 * deliver or recovery (the engine otherwise yields only at its receive).
 * Drawn from the APP stream, so it replays. */
static void site_yield(const char *name, void *user) {
    (void)name; (void)user;
    if (draw(4) == 0) (void)xtc_proc_sleep((int64_t)(1 + draw(5)) * MS);
}

/* ── Event log: the run's fingerprint ───────────────────────────────────── */

static uint64_t g_fp;
static void fp_add(uint64_t a, uint64_t b) {
    g_fp ^= a + 0x9E3779B97F4A7C15ULL + (g_fp << 6) + (g_fp >> 2);
    g_fp ^= b * 0xBF58476D1CE4E5B9ULL;
}

/* ── Simulated device ───────────────────────────────────────────────────── */

typedef struct {
    xtc_atomic_pid_t pid;          /* the device proc */
    xtc_atomic_pid_t owner;        /* gets DeviceDone */
    atomic_int       busy;
} SimDevice;

extern atomic_int fake_core_violations;   /* tests/dst/fake_core.c */

typedef struct { uint8_t kind; void (*fn)(void *); void *arg; uint64_t tag; } SimSubmit;
#define SIM_SUBMIT 0x7E

static SimDevice g_dev[2];

static int sim_submit(void *dev, void (*fn)(void *), void *arg, xtc_pid_t reply_to, uint64_t tag) {
    SimDevice *d = (SimDevice *)dev;
    int expect = 0;
    if (!atomic_compare_exchange_strong(&d->busy, &expect, 1)) return -1;
    xtc_atomic_pid_store(&d->owner, reply_to);
    SimSubmit m = { SIM_SUBMIT, fn, arg, tag };
    if (xtc_send(xtc_atomic_pid_load(&d->pid), &m, sizeof(m)) != XTC_OK) {
        atomic_store(&d->busy, 0);
        return -1;
    }
    return 0;
}
static int sim_idle(void *dev) { return atomic_load(&((SimDevice *)dev)->busy) == 0; }
static void sim_set_owner(void *dev, xtc_pid_t pid) { xtc_atomic_pid_store(&((SimDevice *)dev)->owner, pid); }
static const EngineDeviceOps SIM_OPS = { sim_submit, sim_idle, sim_set_owner };

/* A device proc: runs each submitted job "on the device" (a fiber here),
 * then reports DeviceDone to the current owner, retrying a dead owner the
 * way device_worker.c does (an engine restart is in progress). */
static void device_main(void *arg) {
    SimDevice *dev = (SimDevice *)arg;
    xtc_atomic_pid_store(&dev->pid, xtc_self());
    for (;;) {
        void *msg = NULL;
        size_t sz = 0;
        if (xtc_recv(&msg, &sz, -1) != XTC_OK) continue;
        if (xtc_app_is_shutdown_msg(msg, sz)) { xtc_free(msg); return; }
        if (sz != sizeof(SimSubmit) || ((uint8_t *)msg)[0] != SIM_SUBMIT) { xtc_free(msg); continue; }
        SimSubmit s = *(SimSubmit *)msg;
        xtc_free(msg);
        s.fn(s.arg);
        atomic_store(&dev->busy, 0);
        DeviceDone done = { DEVICE_MSG_DONE, s.tag };
        for (int tries = 0; tries < 2000; tries++) {
            if (xtc_send(xtc_atomic_pid_load(&dev->owner), &done, sizeof(done)) == XTC_OK) break;
            (void)xtc_proc_sleep(1 * MS);
        }
    }
}

/* ── Requests ───────────────────────────────────────────────────────────── */

typedef enum { SCRIPT_WAIT, SCRIPT_CANCEL, SCRIPT_EXIT, SCRIPT_LATE } Script;

typedef struct {
    EngineJob job;                 /* first */
    int       idx;
    Script    script;
    int       pieces;              /* device work: pieces to emit */
    int64_t   piece_ns;
    int64_t   delay_ns;            /* cancel / exit / late-read delay */
    /* observations */
    atomic_int terminals;          /* DONE + REJECTED received */
    atomic_int freed;              /* free_fn calls (engine-side free) */
    atomic_int ran_after_answer;   /* device touched it after delivery */
    int        delivered_unread;   /* left early with an answer in its mailbox */
    atomic_int answered;
    int        alive;              /* stayed until the answer */
    int        admit_order, start_order;
    int        rejected_restart;
    int        got_pieces;         /* pieces received (batched: one per token) */
    uint8_t    answer;             /* ENGINE_DONE or ENGINE_REJECTED, the first received */
} Req;

static Req g_req[MAX_REQ];
static int g_n_req;
static atomic_int g_admit_seq, g_start_seq;
static atomic_int g_reqs_done;
static atomic_int g_kills_hit;
static EngineShared SH;
static xtc_app_t *g_app;

static void req_free(EngineJob *job) {
    Req *r = (Req *)job;
    atomic_fetch_add(&r->freed, 1);
}

/* Device work for one exclusive job: pieces at seeded virtual intervals,
 * stopping when the engine cancels it. */
static void run_exclusive(EngineJob *job, void *ud) {
    (void)ud;
    Req *r = (Req *)job;
    if (atomic_load(&r->answered)) atomic_store(&r->ran_after_answer, 1);
    job->stats.finish_reason = GEN_FINISH_LENGTH;
    for (int i = 0; i < r->pieces; i++) {
        if (engine_job_piece(job, "t ")) { job->stats.finish_reason = GEN_FINISH_CANCELLED; break; }
        job->stats.completion_tokens++;
        (void)xtc_proc_sleep(r->piece_ns);
    }
}

static void request_main(void *arg) {
    Req *r = (Req *)arg;
    r->job.requester = xtc_self();
    xtc_pid_t eng = XTC_PID_NONE;
    for (int i = 0; i < 1000 && xtc_pid_is_none(eng); i++) {
        eng = xtc_atomic_pid_load(&SH.pid);
        if (xtc_pid_is_none(eng)) (void)xtc_proc_sleep(1 * MS);
    }
    uint64_t ref;
    (void)xtc_monitor(eng, &ref);
    r->admit_order = atomic_fetch_add(&g_admit_seq, 1);
    if (engine_admit(&SH, &r->job) != 0) { r->alive = 0; atomic_fetch_add(&g_reqs_done, 1); return; }
    fp_add(1, (uint64_t)r->idx);

    int64_t start = xtc_clock_mono();
    int sent_cancel = 0;
    r->alive = 1;
    for (;;) {
        int64_t timeout = 50 * MS;
        if (r->script == SCRIPT_EXIT && xtc_clock_mono() - start >= r->delay_ns) {
            r->alive = 0;                      /* leave without the answer */
            /* An answer already queued here means the engine handed the job
             * back: it is this request's, not the engine's, to free. */
            void *m = NULL;
            size_t ms = 0;
            while (xtc_recv(&m, &ms, 0) == XTC_OK) {
                uint8_t k = ms ? ((uint8_t *)m)[0] : 0;
                if (k == ENGINE_DONE || k == ENGINE_REJECTED) r->delivered_unread++;
                xtc_free(m);
            }
            fp_add(9, (uint64_t)r->idx);
            atomic_fetch_add(&g_reqs_done, 1);
            return;
        }
        if (r->script == SCRIPT_CANCEL && !sent_cancel && xtc_clock_mono() - start >= r->delay_ns) {
            EngineCancelMsg m;
            memset(&m, 0, sizeof(m));
            m.kind = ENGINE_CANCEL;
            snprintf(m.public_id, sizeof(m.public_id), "%s", r->job.public_id);
            (void)xtc_send(eng, &m, sizeof(m));
            sent_cancel = 1;
        }
        if (r->script == SCRIPT_LATE && xtc_clock_mono() - start < r->delay_ns) {
            (void)xtc_proc_sleep(r->delay_ns / 4 + 1);   /* not reading: messages pile up */
            continue;
        }
        void *msg = NULL;
        size_t sz = 0;
        if (xtc_recv(&msg, &sz, timeout) != XTC_OK) continue;
        xtc_down_info_t di = XTC_DOWN_INFO_INIT;
        if (xtc_down_decode_ex(msg, sz, &di) == XTC_OK) {
            xtc_free(msg);
            if (xtc_pid_eq(di.pid, eng)) {
                eng = engine_wait_restart(&SH, eng, 5000 * MS);
                if (xtc_pid_is_none(eng)) { atomic_fetch_add(&g_reqs_done, 1); return; }
            }
            continue;
        }
        uint8_t kind = sz ? ((uint8_t *)msg)[0] : 0;
        if (kind == ENGINE_PIECES) {
            for (size_t k = 1; k < sz; k++) r->got_pieces += ((const char *)msg)[k] == '\0';
        } else if (kind == ENGINE_STARTED) {
            r->start_order = atomic_fetch_add(&g_start_seq, 1);
            fp_add(2, (uint64_t)r->idx);
        } else if (kind == ENGINE_DONE || kind == ENGINE_REJECTED) {
            atomic_fetch_add(&r->terminals, 1);
            if (!r->answer) r->answer = kind;
            if (kind == ENGINE_REJECTED && r->job.reject_status == 503 && r->job.reject_why &&
                strstr(r->job.reject_why, "restarted"))
                r->rejected_restart = 1;
            fp_add(kind, (uint64_t)r->idx);
            xtc_free(msg);
            atomic_store(&r->answered, 1);
            /* Linger briefly: a second terminal message would show up here. */
            (void)xtc_proc_sleep(20 * MS);
            while (xtc_recv(&msg, &sz, 0) == XTC_OK) {
                uint8_t k = sz ? ((uint8_t *)msg)[0] : 0;
                if (k == ENGINE_DONE || k == ENGINE_REJECTED) atomic_fetch_add(&r->terminals, 1);
                xtc_free(msg);
            }
            atomic_fetch_add(&g_reqs_done, 1);
            return;
        }
        xtc_free(msg);
    }
}

/* ── Chaos and the coordinator ──────────────────────────────────────────── */

static int g_kills;
static atomic_int g_stopping;

static void chaos_main(void *arg) {
    (void)arg;
    for (int k = 0; k < g_kills; k++) {
        /* Sometimes kill at once, while the requests' ADMITs are still in
         * the engine's mailbox. */
        (void)xtc_proc_sleep(k == 0 && draw(4) == 0 ? (int64_t)draw(3) * MS
                                                    : (int64_t)(20 + draw(300)) * MS);
        /* Only while the app serves: a kill after the coordinator stopped the
         * app races the supervisor's own shutdown kill, and nothing restarts. */
        if (atomic_load(&g_stopping)) return;
        xtc_pid_t p = xtc_atomic_pid_load(&SH.pid);
        if (!xtc_pid_is_none(p) && xtc_exit_pid(p, 99) == XTC_OK) {
            atomic_fetch_add(&g_kills_hit, 1);
            fp_add(7, (uint64_t)k);
        }
    }
}

static void coordinator_main(void *arg) {
    (void)arg;
    for (int i = 0; i < 20000 && atomic_load(&g_reqs_done) < g_n_req; i++)
        (void)xtc_proc_sleep(5 * MS);
    (void)xtc_proc_sleep(100 * MS);          /* let late frees and restarts settle */
    atomic_store(&g_stopping, 1);
    (void)xtc_proc_sleep(1 * MS);            /* a chaos proc mid-kill finishes first */
    (void)xtc_app_stop(g_app);
}

/* ── One run ────────────────────────────────────────────────────────────── */

typedef struct { int ok; uint64_t fp; char why[160]; } RunResult;

static long long g_preemptions;
static int g_paged_runs;

static RunResult run_one(uint64_t seed) {
    RunResult res;
    memset(&res, 0, sizeof(res));
    memset(g_req, 0, sizeof(g_req));
    memset(g_dev, 0, sizeof(g_dev));
    atomic_store(&fake_core_violations, 0);
    atomic_store(&g_admit_seq, 0);
    atomic_store(&g_start_seq, 0);
    atomic_store(&g_reqs_done, 0);
    atomic_store(&g_kills_hit, 0);
    atomic_store(&g_stopping, 0);
    g_fp = seed;

    /* The workload is drawn after activation, from the APP stream. Buggify:
     * each of the engine's decision sites (engine.c decision_site) takes its
     * pessimal branch in about half the runs (a seeded coin per site). */
    xtc_sim_activate(seed);
    xtc_sim_buggify_enable(500);
    for (int k = 0; k < N_SITES; k++) (void)xtc_inject_attach(SITES[k], site_yield, NULL);
    memset(&SH, 0, sizeof(SH));
    SH.capacity = 1 + (int)draw(3);                 /* units */
    SH.max_waiting = (int)draw(6);                  /* 0 = 429 when busy */
    SH.queue_timeout_s = 1 + (int)draw(3);
    SH.run_exclusive = run_exclusive;
    SH.device_ops = &SIM_OPS;
    SH.device_ctx[0] = &g_dev[0];
    SH.device_ctx[1] = &g_dev[1];
    g_n_req = 6 + (int)draw(MAX_REQ - 6);
    g_kills = (int)draw(3);
    /* Paged runs (half): 8 slots, mostly batched requests of 16-30 pieces,
     * a pool for 3 of them at their longest. */
    int paged = (int)draw(2);
    for (int i = 0; i < g_n_req; i++) {
        Req *r = &g_req[i];
        r->idx = i;
        r->job.kind = draw(paged ? 8 : 2) ? ENGINE_JOB_BATCHED : ENGINE_JOB_EXCLUSIVE;
        snprintf(r->job.public_id, sizeof(r->job.public_id), "r%d", i);
        gen_params_default(&r->job.gp);
        r->job.free_fn = req_free;
        uint64_t s = draw(10);
        r->script = s < 5 ? SCRIPT_WAIT : s < 7 ? SCRIPT_CANCEL : s < 9 ? SCRIPT_EXIT : SCRIPT_LATE;
        r->pieces = paged ? 16 + (int)draw(15) : 1 + (int)draw(30);
        r->job.gp.max_tokens = r->pieces;   /* batched: the fake core's tokens */
        r->piece_ns = (int64_t)(1 + draw(8)) * MS;
        r->delay_ns = (int64_t)(1 + draw(200)) * MS;
    }
    /* The fake batch core (tests/dst/fake_core.c): two parts, part p on
     * device p, two groups. The engine's capacity is its slots. Paged:
     * 8 slots, blocks for 3 requests of 30 pieces (31 blocks each). */
    BatchCoreOptions bo;
    memset(&bo, 0, sizeof(bo));
    if (paged) { SH.capacity = 8; bo.kv_budget_tokens = 3 * 31; }
    bo.n_slots = SH.capacity;
    bo.groups = 2;
    SH.core = batch_core_create(NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, &bo);

    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    xtc_sup_opts_t so = XTC_SUP_OPTS_INIT;
    ao.n_loops = N_LOOPS;
    ao.no_tuning_check = 1;
    so.max_restarts = 100;
    so.period_ns = 60LL * 1000 * MS;
    ao.sup = &so;
    xtc_child_spec_t kids[3] = { XTC_CHILD_SPEC_INIT, XTC_CHILD_SPEC_INIT, XTC_CHILD_SPEC_INIT };
    kids[0].name = kids[0].reg_name = "engine"; kids[0].fn = engine_main; kids[0].arg = &SH;
    kids[0].policy = XTC_RESTART_TRANSIENT; kids[0].mailbox_cap = 65536; kids[0].loop = 0;
    kids[1].name = "cpu0"; kids[1].fn = device_main; kids[1].arg = &g_dev[0];
    kids[1].policy = XTC_RESTART_TEMPORARY; kids[1].loop = 1;
    kids[2].name = "gpu0"; kids[2].fn = device_main; kids[2].arg = &g_dev[1];
    kids[2].policy = XTC_RESTART_TEMPORARY; kids[2].loop = 2;
    if (xtc_app_create(&ao, &g_app) != XTC_OK || xtc_app_start(g_app, kids, 3) != XTC_OK) {
        snprintf(res.why, sizeof(res.why), "app start failed");
        return res;
    }
    /* As the server: the supervisor names each engine "engine", and a
     * request whose engine died waits for the next name (engine_wait_restart). */
    SH.reg = xtc_app_registry(g_app);
    xtc_loop_t *l1 = xtc_exec_loop(xtc_app_exec(g_app), 1), *l2 = xtc_exec_loop(xtc_app_exec(g_app), 2);
    for (int i = 0; i < g_n_req; i++) {
        xtc_proc_opts_t po = XTC_PROC_OPTS_INIT;
        if (g_req[i].script == SCRIPT_LATE) po.mailbox_cap = 4;   /* exercise delivery retries */
        (void)xtc_proc_spawn(i % 2 ? l1 : l2, request_main, &g_req[i], &po, NULL);
    }
    (void)xtc_proc_spawn(xtc_app_loop(g_app), chaos_main, NULL, NULL, NULL);
    (void)xtc_proc_spawn(xtc_app_loop(g_app), coordinator_main, NULL, NULL, NULL);
    int rc = xtc_sim_exec_run(xtc_app_exec(g_app), seed, 20000000);
    int restarts = -1;   /* the engine is child 0 */
    (void)xtc_sup_child_restarts(xtc_app_supervisor(g_app), 0, &restarts);
    xtc_app_destroy(g_app);
    g_app = NULL;
    SH.reg = NULL;
    for (int i = 0; i < xtc_sim_buggify_reached_count(); i++) {
        char name[64];
        int on = 0;
        if (xtc_sim_buggify_site(i, name, sizeof(name), &on) != XTC_OK) continue;
        for (int k = 0; k < N_SITES; k++)
            if (strcmp(name, SITES[k]) == 0) { g_site_reached[k]++; g_site_taken[k] += on != 0; }
    }
    xtc_sim_buggify_disable();
    for (int k = 0; k < N_SITES; k++) (void)xtc_inject_detach(SITES[k]);
    xtc_sim_deactivate();

    /* ── Invariants ── */
    res.fp = g_fp;
    if (rc != XTC_OK) { snprintf(res.why, sizeof(res.why), "run did not quiesce (rc %d)", rc); goto out; }
    for (int i = 0; i < g_n_req; i++) {
        Req *r = &g_req[i];
        int t = atomic_load(&r->terminals), f = atomic_load(&r->freed);
        if (r->alive && t != 1) {
            snprintf(res.why, sizeof(res.why), "I1: r%d got %d answers (script %d, queued %d started %d finishing %d, reqs_done %d/%d, kills %d)",
                     i, t, r->script, r->job.queued, r->job.started, r->job.finishing,
                     atomic_load(&g_reqs_done), g_n_req, atomic_load(&g_kills_hit));
            goto out;
        }
        if (r->alive && f != 0) { snprintf(res.why, sizeof(res.why), "I2: live r%d freed by the engine", i); goto out; }
        if (!r->alive && t == 0 && f + (r->delivered_unread > 0) != 1) {
            snprintf(res.why, sizeof(res.why), "I2: r%d left early: freed %d times, %d answers unread (queued %d started %d finishing %d orphaned %d)",
                     i, f, r->delivered_unread, r->job.queued, r->job.started, r->job.finishing, r->job.orphaned);
            goto out;
        }
        if (atomic_load(&r->ran_after_answer)) { snprintf(res.why, sizeof(res.why), "I6: r%d ran after its answer", i); goto out; }
        if (r->alive && r->answer == ENGINE_DONE && r->job.kind == ENGINE_JOB_BATCHED &&
            r->job.stats.finish_reason == GEN_FINISH_LENGTH && r->got_pieces != r->pieces) {
            snprintf(res.why, sizeof(res.why), "I8: batched r%d got %d of %d pieces", i, r->got_pieces, r->pieces);
            goto out;
        }
    }
    if (atomic_load(&fake_core_violations)) {
        snprintf(res.why, sizeof(res.why), "I7: the fake core saw %d contract breaches",
                 atomic_load(&fake_core_violations));
        goto out;
    }
    if (atomic_load(&SH.in_use) != 0 || atomic_load(&SH.waiting) != 0) {
        snprintf(res.why, sizeof(res.why), "I3: in_use %d waiting %d at the end",
                 atomic_load(&SH.in_use), atomic_load(&SH.waiting));
        goto out;
    }
    if (restarts != atomic_load(&g_kills_hit)) {
        snprintf(res.why, sizeof(res.why), "I5: %d restarts for %d kills", restarts,
                 atomic_load(&g_kills_hit));
        goto out;
    }
    if (atomic_load(&g_kills_hit) == 0) {
        /* I4: with no restart, the engine grants jobs in admission order
         * (among the jobs it granted). */
        for (int a = 0; a < g_n_req; a++)
            for (int b = 0; b < g_n_req; b++) {
                Req *x = &g_req[a], *y = &g_req[b];
                long long gx = x->job.grant_seq, gy = y->job.grant_seq;
                if (!gx || !gy) continue;
                if (x->admit_order < y->admit_order && gx > gy &&
                    x->script == SCRIPT_WAIT && y->script == SCRIPT_WAIT) {
                    snprintf(res.why, sizeof(res.why), "I4: r%d admitted before r%d but started after", a, b);
                    goto out;
                }
            }
    }
    res.ok = 1;
out:
    g_preemptions += batch_core_preemptions(SH.core);
    g_paged_runs += bo.kv_budget_tokens > 0;
    engine_shared_fini(&SH);
    batch_core_destroy(SH.core);
    return res;
}

int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 200;
    uint64_t base = argc > 2 ? strtoull(argv[2], NULL, 0) : 0xDA7505ULL;
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== engine under deterministic simulation: %d seeds from 0x%llx ===\n", n,
           (unsigned long long)base);
    int distinct = 0;
    uint64_t last = 0;
    for (int i = 0; i < n; i++) {
        uint64_t seed = base + (uint64_t)i * 0x9E3779B97F4A7C15ULL;
        RunResult a = run_one(seed);
        if (!a.ok) {
            printf("FAIL seed 0x%llx: %s\n  replay: dst_engine 1 0x%llx\n", (unsigned long long)seed, a.why,
                   (unsigned long long)seed);
            return 1;
        }
        if (i < 5 || i % 50 == 0) {           /* replay check on a sample */
            RunResult b = run_one(seed);
            if (!b.ok || b.fp != a.fp) {
                printf("FAIL seed 0x%llx: replay differs (fingerprint %llx vs %llx)\n",
                       (unsigned long long)seed, (unsigned long long)a.fp, (unsigned long long)b.fp);
                return 1;
            }
        }
        if (a.fp != last) distinct++;
        last = a.fp;
    }
    printf("=== %d seeds passed (I1-I8 hold, replays identical), %d distinct schedules ===\n", n, distinct);
    printf("  paged KV: %d runs with a pool for 3 of 8 requests, %lld preemptions\n", g_paged_runs, g_preemptions);
    for (int k = 0; k < N_SITES; k++)
        printf("  buggify %-24s reached %d times, taken %d\n", SITES[k], g_site_reached[k], g_site_taken[k]);
    return 0;
}
