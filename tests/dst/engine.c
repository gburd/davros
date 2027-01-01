/*
 * tests/dst_engine.c — the engine proc under libxtc's deterministic
 * simulation (ROADMAP Stage 2.5, 2026-11-10). Built only by `make check-dst`
 * against a libxtc configured --with-io-backend=sim; not part of `make test`.
 *
 * Everything that schedules generations runs as in the server: the real
 * engine.c under a supervisor (TRANSIENT, as in http_server.c), the real
 * admission queue, cancellation, delivery retries and restart recovery,
 * and the real device workers (src/engine/device_worker.c, cpu0, gpu0 and more:
 * OS threads, 2026-11-19). Each device job runs in step with the
 * simulation: the engine fiber waits at the submit until the device thread
 * has run the job (device_submitted), so the job takes no virtual time, and
 * its DONE arrives at the seeded virtual time libxtc gives the completion
 * (xtc_sim_external_begin/_complete, device_worker.c), when it was a real
 * device's job to finish. What is simulated:
 *   - the device work (tests/dst/fake_core.c, 2026-11-16): a batch core
 *     with two parts on the two devices and two groups, the layer pipeline
 *     (ROADMAP 5.4), or in half the runs 3 or 4 parts on as many devices
 *     with 2 up to that many groups (5.6, 2026-11-29: pipe_shape); about
 *     half the requests are batched; an exclusive job emits its pieces
 *     (run_exclusive);
 *   - the requests: N procs on other loops, each with a seeded script:
 *     wait for the answer; cancel itself by id after a delay; exit early
 *     (the engine must free its job); read its mailbox late. Since device
 *     work takes no virtual time, a cancel or a requester's DOWN always
 *     reaches an exclusive job after its pieces; so for three in four
 *     requests that cancel or leave with an exclusive job, the cancel
 *     lands at a seeded piece of the running job too (Req.cancel_at,
 *     run_exclusive), as one arriving mid-run does in the server. The
 *     summary counts the jobs stopped that way;
 *   - chaos: the engine is killed at seeded times (restart recovery).
 * The run is a pure function of the seed: same seed, same event log.
 *
 * Invariants checked when the run ends:
 *   I1 every request that stayed alive got exactly one DONE or REJECTED,
 *      and got it before the coordinator gave up waiting and drained the
 *      server: a drain answers what nothing else ever would;
 *   I2 a request that exited early had its job either freed exactly once by
 *      the engine (free_fn) or handed back (an answer in its mailbox: then
 *      the request owned it), never both; no live request's job was freed;
 *   I3 units and the queue are back to 0 (in_use, waiting);
 *   I4 jobs started in the order of their "priority" (lower first), and in
 *      the order they were admitted within one priority: a job the engine
 *      admitted before another of the same or a higher value started
 *      first, and so did a job of a lower value admitted while the other
 *      still waited; except across an engine restart, which rejects what
 *      was running. In half the runs every request has priority 0 (strict
 *      FIFO), in the others one of 0, 1 and 2;
 *   I5 restarts counted == kills that hit a live engine;
 *   I6 a job never ran on the device after its answer was delivered;
 *   I7 the fake core saw no breach of its contract (a group run by both
 *      devices' jobs at once, pieces taken from a group a device job holds,
 *      a reset under a running device job);
 *   I8 a batched request answered DONE that ran to its length got all its
 *      pieces (a REJECTED one, after a restart, may lose the last ones);
 *   I9 no GPU stage was collected, or reset away, before its fence was due
 *      (the GPU fence path, below);
 *   I10 in the watchdog runs (watchdog_run: about a quarter of the
 *      one-engine seeds; with two engines one engine's 300 ms pieces would
 *      age the other's in-flight step on the shared virtual clock) no hang
 *      was reported: the engines have step_timeout_s 1, and every
 *      piece of an exclusive job takes 300 ms of virtual time and reports
 *      progress (engine_job_progress, as generate_ex does after a forward
 *      pass), so a 30-piece job runs 9 s while each step stays under the
 *      limit. What the watchdog makes of work that ended while the engine
 *      was away, of work that hangs, and of a long job that reports its
 *      progress (planted bug 13 times the whole job), has runs of its own
 *      (WATCH_CASES): here a job's DONE is out as soon as it has run.
 *   I11 a paged run with --admission reserve preempted no job (the paged
 *      runs, below).
 *
 * Before each run, under the simulator: the host's run_par (DvHost, row
 * 5-186) over 2 to 4 items runs each once on xtc_par's virtual workers,
 * and its seeded order joins the fingerprint.
 *
 * The GPU fence path (2026-11-19, libxtc 2.2.0): the engine runs as in the
 * server with a loop for its fence waiter (EngineShared.loop), so in about
 * half the runs (fake_core_fence_on) the fake core's GPU stages are left in
 * flight with a pipe as their fence, made readable at a seeded virtual time
 * by xtc_sim_fd_ready_at, or (half of those, fake_core_wait_fn) with a
 * module's wait (DvFence.fn) that is done at that time. The engine's real
 * fence waiter proc parks on the pipe in xtc_accel_wait_fence, or runs the
 * wait in slices, and reports ENGINE_FENCE_DONE; the next device
 * job on gpu0 collects the stage. The chaos proc sometimes kills the waiter
 * instead of the engine, so the engine starts a new one on the same fence.
 * The other runs take the pipeline without fences (llvmpipe, a build
 * without accel support). Planted bug 10 (kick_device's rotation per call)
 * starves a group only there: 3000 runs that all fenced passed with it. It
 * also needs two groups: with three or more the rotation still reaches
 * every group (400 runs each of 3x2, 3x3 and 4x4 passed with it), so
 * check-dst-bugs runs it with DST_SHAPE=2x2.
 *
 * Paged KV (2026-11-17, ROADMAP 3.3c): in about half the runs the fake core
 * has 8 slots and a block pool sized for 3 of 8 batched requests at their
 * longest, so running requests are preempted and resumed; I1, I3 and I8
 * must still hold (every admitted job finishes, with all its pieces). Half
 * of the paged runs admit with --admission reserve (2026-12-02, ROADMAP
 * 3.6): a job starts only when the pool holds it at its end beside every
 * running job's end, so I11 requires no preemption in them, and I1, I3
 * and I8 hold there too.
 * I4 compares the engine's grant order (EngineJob.grant_seq) with its
 * admission order (EngineJob.admit_seq, the same sequence). It used to
 * compare the order the requests received
 * ENGINE_STARTED in, which requests on two loops read in an order the
 * engine did not send: it failed at capacity 8, and at 1-3 on seed
 * 0xd467e1bb89bbe2cd, with the engine's own order right.
 *
 * --engines 2 (2026-11-21, ROADMAP 3.9): in half the runs two engines run
 * side by side as http_server.c runs them, children "engine" and "engine1"
 * of one supervisor, each with its own devices and fake core; requests go
 * to them in turn and the chaos proc kills either. Every invariant holds
 * per engine; I4 compares grant orders within one engine, I5 sums both
 * engines' restarts.
 *
 * Usage: dst_engine [n_seeds] [base_seed]   (exit 1 on the first failure,
 * printing the seed; rerun with that seed as base and n_seeds 1 to replay)
 */
#include "backend/backend.h"
#include "engine/engine.h"
#include "engine/engine_link.h"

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
#include <time.h>

#define N_LOOPS     3

/* engine.c's decision sites: how many runs reached each, and took its
 * pessimal branch. */
static const char *const SITES[] = { "davros.engine.admit", "davros.engine.grant",
                                     "davros.engine.deliver", "davros.engine.recover" };
#define N_SITES 4
static int g_site_reached[N_SITES], g_site_taken[N_SITES];

#define MAX_REQ     24
#define MAX_PIECES  30   /* of one request */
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

/* ── The devices: the real workers, in step with the simulation ───────── */

/* DvHost.run_par under the simulator (row 5-186): a TP step's per-rank
 * launches, here 2 to 4 items, each run once by the pool's virtual
 * workers on the calling thread, in an order the seed draws; the order
 * goes into the fingerprint, so the replay check covers it. Returns 0, or
 * -1 with why set. */
static int g_par_order[DV_TP_MAX], g_par_next;   /* the main thread only */

static void par_probe_item(void *arg, int i) {
    int *ran = (int *)arg;
    ran[i]++;
    if (g_par_next < DV_TP_MAX) g_par_order[g_par_next++] = i;
}

static int run_par_probe(int n, char *why, size_t cap) {
    int ran[DV_TP_MAX] = { 0 };
    g_par_next = 0;
    if (dv_backend_host()->run_par(par_probe_item, ran, n) != 0) {
        snprintf(why, cap, "run_par refused %d items under the simulator", n);
        return -1;
    }
    for (int i = 0; i < n; i++)
        if (ran[i] != 1) {
            snprintf(why, cap, "run_par ran item %d of %d %d times", i, n, ran[i]);
            return -1;
        }
    for (int k = 0; k < g_par_next; k++) fp_add(0x5186, (uint64_t)g_par_order[k]);
    return 0;
}

extern atomic_int fake_core_violations, fake_core_early_fences;   /* tests/dst/fake_core.c */
extern long long fake_core_fences;
extern int fake_core_fence_on, fake_core_wait_fn, fake_core_loads;
extern int64_t fake_core_fence_ns;
extern void (*fake_core_on_pass)(void);
extern long long fake_core_wait_slices, fake_core_fetches, fake_core_read_waits;
void fake_core_bind(BatchCore *bc, DeviceWorker *const *dev, atomic_int *charged);

/* Device jobs submitted (engine fiber) and run with their completion
 * handed to libxtc (device threads). */
static int g_dev_submitted;
static atomic_int g_dev_completed;

static uint64_t g_seed;   /* the run's, for a failure from inside it */

/* A run of one request under step_timeout_s 1 (WATCH_CASES), about its
 * first device job, or the first that leaves a GPU stage in flight when
 * stage_ns is set. */
typedef struct {
    const char *what;
    uint8_t     kind;        /* the request's: ENGINE_JOB_* */
    int         away;        /* the engine parks CASE_AWAY_NS: AWAY_* */
    int         full;        /* and its mailbox is full by then */
    int         lost;        /* the job's DONE goes to done_keeper_main, as a hung job's: LOST_* */
    int         flood;       /* the engine's mailbox is full on every pass, 1 ms a message */
    int64_t     stage_ns;    /* > 0: how long the GPU stage stays in flight */
    int64_t     kill_ns;     /* > 0: the engine is killed this long after the submit */
    int64_t     hang_ns;     /* the watchdog must report it this long after the submit, or 0 */
} WatchCase;
enum { LOST_NO, LOST, LOST_BUT_WORKING };     /* the last: the job still reports progress */
enum { AWAY_NO, AWAY_SUBMIT, AWAY_FENCE };   /* in the submit: the DONE waits; once the
                                              * waiter has the fence: its report waits */
#define CASE_AWAY_NS (3000LL * 1000 * 1000)
static const WatchCase *g_case;  /* this run's, or NULL */
static int64_t g_case_submit;    /* its job's submit, or -1 */
static long long g_case_fences;  /* fake_core_fences before the run */
static void case_submitted(void);

/* How long, in real time, a submit waits for its device thread: libxtc's
 * own limit for an external completion (XTC_SIM_EXT_WAIT_MS). */
#define DEVICE_RUN_WAIT_S 60

/* davros.device.submitted, on the engine fiber: wait, in real time, until
 * the device thread has run the job. Nothing else of the run moves
 * meanwhile, so the device thread's work (the fake core, an exclusive
 * job's pieces) lands at one point of the schedule and replays. A device
 * thread that has not finished the job after DEVICE_RUN_WAIT_S waits on
 * something only the run can do, which never comes: the sweep fails with
 * the seed, as libxtc fails a run for an external completion never made. */
static void device_submitted(const char *name, void *user) {
    (void)name; (void)user;
    g_dev_submitted++;
    struct timespec t0, now;
    clock_gettime(CLOCK_MONOTONIC, &t0);
    while (atomic_load(&g_dev_completed) < g_dev_submitted) {
        struct timespec ts = { 0, 20000 };
        nanosleep(&ts, NULL);
        clock_gettime(CLOCK_MONOTONIC, &now);
        if (now.tv_sec - t0.tv_sec > DEVICE_RUN_WAIT_S) {
            printf("FAIL seed 0x%llx: device job %d did not finish in %d s of real time (its thread "
                   "waits on the run?)\n  replay: dst_engine 1 0x%llx\n", (unsigned long long)g_seed,
                   g_dev_submitted, DEVICE_RUN_WAIT_S, (unsigned long long)g_seed);
            abort();
        }
    }
    if (g_case && g_case_submit < 0) case_submitted();
}

/* davros.device.completed, on a device thread. */
static void device_completed(const char *name, void *user) {
    (void)name; (void)user;
    atomic_fetch_add(&g_dev_completed, 1);
}

/* ── Requests ───────────────────────────────────────────────────────────── */

typedef enum { SCRIPT_WAIT, SCRIPT_CANCEL, SCRIPT_EXIT, SCRIPT_LATE } Script;

typedef struct {
    EngineJob job;                 /* first */
    int       idx;
    Script    script;
    int       pieces;              /* device work: pieces to emit */
    int64_t   delay_ns;            /* cancel / exit / late-read delay */
    int       cancel_at;           /* exclusive: the piece the cancel lands at, 0 none */
    /* observations */
    atomic_int terminals;          /* DONE + REJECTED received */
    atomic_int freed;              /* free_fn calls (engine-side free) */
    atomic_int ran_after_answer;   /* device touched it after delivery */
    int        delivered_unread;   /* left early with an answer in its mailbox */
    atomic_int answered;
    int        alive;              /* stayed until the answer */
    int        stuck;              /* alive without it when the coordinator gave up */
    int        admit_order, start_order;
    int        rejected_restart;
    int        got_pieces;         /* pieces received (batched: one per token) */
    uint8_t    answer;             /* ENGINE_DONE or ENGINE_REJECTED, the first received */
    EngineShared *sh;              /* the engine it goes to (--engines N: idx % n) */
} Req;

static Req g_req[MAX_REQ];
static int g_n_req;
static atomic_int g_admit_seq, g_start_seq;
static atomic_int g_reqs_done;
static atomic_int g_kills_hit;
/* The engines: one, or two in the runs that take --engines 2 (engine_count),
 * each with its own devices, fake core and supervisor child ("engine",
 * "engine1"), as http_server.c runs them. */
#define MAX_ENG 2
#define MAX_DEV 4   /* parts, each on its own device (tests/dst/fake_core.c FAKE_MAX_PARTS) */
static EngineShared E[MAX_ENG];
static atomic_int g_charged;     /* their checkpoint reads charged (fake_core_bind) */
static int g_n_dev, g_n_grp;   /* this run's pipeline: parts (devices) and groups */
static int g_n_eng;
static const char *const ENG_NAME[MAX_ENG] = { "engine", "engine1" };
static xtc_app_t *g_app;

static void req_free(EngineJob *job) {
    Req *r = (Req *)job;
    atomic_fetch_add(&r->freed, 1);
}

/* ── The engine across a process boundary (DST_LINK=1) ─────────────────
 * The engines run behind engine/engine_link's two procs, as under
 * --isolate-engine, with the process boundary simulated: each "child" is a
 * set of procs on the app's loops with engines, devices and a fake core
 * of its own (the requests' EngineShared P[k] belong to the parent's
 * link), and a relay proc stands in for libxtc's shadow, which forwards
 * the child's frames to the link and reports the child's death after the
 * last of them. A child incarnation is made before the run (its device
 * workers are OS threads); the chaos proc kills whole children. */
#define MAX_INC 6
typedef struct ChildInc {
    EngineShared  E[MAX_ENG];
    EngineChild   C;
    engine_child_ops_t ops;     /* CHILD_OPS with this child as ud */
    atomic_int    charged;      /* its checkpoint reads charged: they end with the process */
    xtc_reg_t    *reg;
    /* The child's supervisor: a nested one (xtc_sup_child_main) whose
     * children are the engines; it releases itself when it ends. */
    xtc_sup_opts_t    sup_opts;
    xtc_child_spec_t  sup_kids[MAX_ENG];
    xtc_sup_child_t   sup_arg;
    xtc_pid_t     sup, root, relay;
    int           dead;         /* its parent link ended: no frame crosses any more */
    int           killed;       /* its procs were ended (child_kill), as a process exit does */
    int           chaos_killed; /* by the chaos proc (not the stop) */
    int           engine_kills; /* its engines the chaos proc killed */
    uint64_t      last_admit;   /* EP_ADMIT ids this child got, increasing (L2) */
} ChildInc;
static int g_kills;              /* the chaos proc's kills this run */
static atomic_int g_stopping;    /* the coordinator is stopping the run */
static int g_link;               /* this run goes through the link */
static ChildInc g_inc[MAX_INC];
static int g_n_inc, g_next_inc;
static EngineShared P[MAX_ENG];  /* the parent's side of each engine */
static EngineLink g_el;
static atomic_int g_child_kills, g_admit_unordered, g_double_start, g_stale_snap;
static int g_link_runs;
static long long g_link_child_kills, g_link_engine_restarts;

/* DST_LINK=1: every run goes through the link (make check-dst runs both
 * sweeps, so the in-process runs keep their schedules). */
static int link_mode(void) {
    const char *v = getenv("DST_LINK");
    return v && strcmp(v, "1") == 0;
}

/* A job in a child: the request it stands for. */
typedef struct { EngineJob job; Req *r; ChildInc *inc; } ChildReq;

static Req *req_of(EngineJob *job) {
    return g_link ? ((ChildReq *)job)->r : (Req *)job;
}

/* Exclusive jobs run, and stopped by a cancel after some of their pieces
 * (device threads; read after the workers are joined). */
static long long g_excl_runs, g_excl_mid_stops;
static long long g_enc_groups, g_enc_riders;   /* ENGINE_JOB_ENCODER groups, their riders */
static int g_enc_runs;                          /* runs whose exclusive jobs are encoder jobs */
static int g_load_runs;                         /* runs whose jobs leave for checkpoint reads */

/* Watchdog runs: virtual time each exclusive piece takes, and the hangs the
 * engines reported (their on_hang). */
#define WATCHDOG_PIECE_NS (300LL * 1000 * 1000)
static int g_watchdog;
static atomic_int g_hangs;
static int g_watchdog_runs;
static long long g_hang_ran_ns;
static int64_t g_hang_at;

static void count_hang(EngineShared *sh, int64_t ran_ns) {
    (void)sh;
    atomic_fetch_add(&g_hangs, 1);
    g_hang_ran_ns = (long long)ran_ns;
    g_hang_at = xtc_clock_mono();
}

/* Fills the engine's mailbox with messages it ignores. */
static void fill_mailbox(void) {
    const uint8_t junk = ENGINE_SYNCED;
    while (xtc_send(xtc_atomic_pid_load(&E[0].pid), &junk, 1) == XTC_OK) { }
}

/* Traffic that no reading outruns, until the report: on each pass of the
 * engine its mailbox is full again, and a message takes 1 ms to handle. */
static void flood_pass(void) {
    if (g_case_submit < 0 || atomic_load(&g_hangs)) return;
    fill_mailbox();
    (void)xtc_proc_sleep(1 * MS);
}

/* Keeps a lost DONE until long after the report is due, then passes it on
 * so that the run ends. */
static xtc_pid_t g_done_keeper;
static void done_keeper_main(void *arg) {
    (void)arg;
    void *m = NULL;
    size_t sz = 0;
    if (xtc_recv(&m, &sz, -1) != XTC_OK) return;
    for (int i = 0; i < 10; i++) {
        (void)xtc_proc_sleep(CASE_AWAY_NS / 10);
        if (g_case->lost == LOST_BUT_WORKING) engine_job_progress(&g_req[0].job);
    }
    (void)xtc_send_wait(xtc_atomic_pid_load(&E[0].pid), m, sz, 5000 * MS);
    xtc_free(m);
}

static void case_killer_main(void *arg) {
    (void)arg;
    (void)xtc_proc_sleep(g_case->kill_ns);
    if (xtc_exit_pid(xtc_atomic_pid_load(&E[0].pid), 99) == XTC_OK)
        atomic_fetch_add(&g_kills_hit, 1);
}

static void case_away(void) {
    if (g_case->full) fill_mailbox();
    (void)xtc_proc_sleep(CASE_AWAY_NS);
}

/* On the engine fiber, in the submit, after the job ran. */
static void case_submitted(void) {
    const int fenced = fake_core_fences > g_case_fences;
    if (g_case->stage_ns > 0 && !fenced) return;
    g_case_submit = xtc_clock_mono();
    if (g_case->lost)   /* a batched request's first job runs on the last part's device */
        device_worker_set_owner(E[0].device[g_case->kind == ENGINE_JOB_BATCHED ? g_n_dev - 1 : 0],
                                g_done_keeper);
    if (g_case->kill_ns > 0)
        (void)xtc_proc_spawn(xtc_app_loop(g_app), case_killer_main, NULL, NULL, NULL);
    if (g_case->away == AWAY_SUBMIT) case_away();
}

/* davros.engine.fence_sent, on the engine fiber: the first time only. */
static void case_fence_sent(const char *name, void *user) {
    (void)name; (void)user;
    (void)xtc_inject_detach("davros.engine.fence_sent");
    case_away();
}

/* About a quarter of the seeds, from a hash of the seed (not an APP draw,
 * so the other runs' draws stay where they were; the salt picks none of
 * the seeds docs/ai/mistakes.md names). */
static int watchdog_run(uint64_t seed) {
    uint64_t h = (seed ^ 0x57E9ULL) * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 31;
    h *= 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 29;
    return (h & 3) == 0;
}

/* Device work for one exclusive job (a device thread): its pieces,
 * stopping when the engine cancels it. At piece cancel_at the request's
 * cancel lands: job->cancel is set as cancel_job() sets it for a running
 * job, so the engine's path from there is the server's. */
static void run_one_exclusive(EngineJob *job) {
    Req *r = req_of(job);
    /* A dead child's device may finish a step after the next child
     * answered the request: that is a process dying, not I6. */
    int dead = g_link && ((ChildReq *)job)->inc->dead;
    if (atomic_load(&r->answered) && !dead) atomic_store(&r->ran_after_answer, 1);
    g_excl_runs++;
    job->stats.finish_reason = GEN_FINISH_LENGTH;
    for (int i = 0; i < r->pieces; i++) {
        if (r->cancel_at && i == r->cancel_at) atomic_store(&job->cancel, 1);
        if (engine_job_piece(job, "t ")) {
            g_excl_mid_stops += i > 0;
            job->stats.finish_reason = GEN_FINISH_CANCELLED;
            break;
        }
        job->stats.completion_tokens++;
        if (g_watchdog) {
            xtc_sim_clock_advance(WATCHDOG_PIECE_NS);   /* the forward pass this piece stands for */
            engine_job_progress(job);
        }
    }
}

/* An encoder job runs its group (EngineJob.ride: the jobs that started
 * with it) in this one call, each job its own pieces and cancels. */
static void run_exclusive(EngineJob *job, void *ud) {
    (void)ud;
    if (job->ride) g_enc_groups++;
    for (EngineJob *j = job; j; j = j->kind == ENGINE_JOB_ENCODER ? j->ride : NULL) {
        if (j != job) g_enc_riders++;
        run_one_exclusive(j);
    }
}

/* The piece at which the exclusive job of a request that cancels or
 * leaves is cancelled mid-run, for three in four of them: 1..pieces-1, or
 * 0 for none (the cancel message or the DOWN then comes after the job). A
 * hash of the seed rather than an APP draw, so the run's other draws, and
 * the schedules of the seeds named in docs/ai/mistakes.md, stay where they
 * were. */
static int cancel_piece(uint64_t seed, int idx, int pieces) {
    uint64_t h = seed + (uint64_t)(idx + 1) * 0x9E3779B97F4A7C15ULL;
    h = (h ^ (h >> 30)) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 27)) * 0x94D049BB133111EBULL;
    h ^= h >> 31;
    if (pieces < 2 || (h & 3) == 0) return 0;
    return 1 + (int)((h >> 2) % (uint64_t)(pieces - 1));
}

/* A request's priority: 0 for every request in half the seeds, else 0, 1 or
 * 2. A hash of the seed, like cancel_piece, so the APP draws stay put. */
static int request_priority(uint64_t seed, int idx) {
    uint64_t h = (seed ^ 0x5DEECE66DULL) * 0x9E3779B97F4A7C15ULL;
    h ^= h >> 29;
    if ((h & 1) == 0) return 0;
    h += (uint64_t)(idx + 1) * 0xBF58476D1CE4E5B9ULL;
    h = (h ^ (h >> 31)) * 0x94D049BB133111EBULL;
    return (int)((h >> 7) % 3);
}

/* How long a request waits for a restarted engine. In a watchdog run an
 * exclusive job's pieces move the clock while every proc stands still, so
 * a wait can run out before the waiter looks once at the engine that is
 * there. Such a wait outlasts all the work the run's requests can hold. */
static int64_t restart_wait_ns(void) {
    return 5000 * MS + (g_watchdog ? g_n_req * MAX_PIECES * WATCHDOG_PIECE_NS : 0);
}

static void request_main(void *arg) {
    Req *r = (Req *)arg;
    r->job.requester = xtc_self();
    xtc_pid_t eng = XTC_PID_NONE;
    for (int i = 0; i < 1000 && xtc_pid_is_none(eng); i++) {
        eng = xtc_atomic_pid_load(&r->sh->pid);
        if (xtc_pid_is_none(eng)) (void)xtc_proc_sleep(1 * MS);
    }
    uint64_t ref;
    (void)xtc_monitor(eng, &ref);
    r->admit_order = atomic_fetch_add(&g_admit_seq, 1);
    if (engine_admit(r->sh, &r->job) != 0) { r->alive = 0; atomic_fetch_add(&g_reqs_done, 1); return; }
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
        if (xtc_down_info(msg, sz, &di) == XTC_OK) {
            xtc_free(msg);
            if (xtc_pid_eq(di.pid, eng)) {
                eng = engine_wait_restart(r->sh, eng, restart_wait_ns());
                if (xtc_pid_is_none(eng)) { atomic_fetch_add(&g_reqs_done, 1); return; }
            }
            continue;
        }
        uint8_t kind = sz ? ((uint8_t *)msg)[0] : 0;
        if (kind == ENGINE_PIECES) {
            for (size_t k = 1; k < sz; k++) r->got_pieces += ((const char *)msg)[k] == '\0';
        } else if (kind == ENGINE_STARTED) {
            if (r->start_order) atomic_fetch_add(&g_double_start, 1);   /* L1 */
            r->start_order = atomic_fetch_add(&g_start_seq, 1) + 1;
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

/* ── The simulated child process (DST_LINK=1) ─────────────────────────── */

/* A job the child releases: answered (the engine gave its buffers back),
 * or still in a dead child's engine at the end of the run, whose buffers
 * a real process would take with it. */
static void child_req_free(void *ud, EngineJob *job) {
    (void)ud;
    free(job->ex_out);
    free(job->core.out);
    free(job);
}

/* The builder: a child job standing for the request the spec came from
 * (its public id names it), with the request's device work. */
/* About one link run in four refuses to build one request in eight, chosen
 * by its index: a hash, so no draw of the run's stream moves. */
static int unbuildable(uint64_t seed, int idx) {
    uint64_t h = (seed ^ 0xB0D1ULL ^ (uint64_t)idx * 0x9E3779B97F4A7C15ULL) * 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31;
    return (int)(((seed * 0xBF58476D1CE4E5B9ULL) >> 41) % 4 == 0 && (h >> 13) % 8 == 0);
}

static EngineJob *child_build(void *ud, int eng, const EngineJob *spec, JobSpecRead *rd) {
    (void)eng; (void)rd;
    ChildInc *inc = (ChildInc *)ud;
    int idx = -1;
    if (sscanf(spec->public_id, "r%d", &idx) != 1 || idx < 0 || idx >= g_n_req) return NULL;
    /* A request the engine process cannot build (malformed inputs, out of
     * memory): the parent's request must still get its one REJECTED (I1). */
    if (unbuildable(g_seed, idx)) return NULL;
    ChildReq *c = (ChildReq *)calloc(1, sizeof(*c));
    if (!c) return NULL;
    c->job = *spec;
    c->r = &g_req[idx];
    c->inc = inc;
    c->job.gp.max_tokens = c->r->pieces;
    return &c->job;
}

/* The child's frames to the parent: through the relay, which stands for
 * libxtc's shadow proc. */
static int child_send(void *ud, const void *frame, size_t len) {
    ChildInc *inc = (ChildInc *)ud;
    if (inc->dead) return -1;
    return xtc_send_wait(inc->relay, frame, len, -1) == XTC_OK ? 0 : -1;
}

static const engine_child_ops_t CHILD_OPS = { child_send, child_build, child_req_free, NULL, NULL };

/* EP_ADMIT ids reach one child in increasing order (L2): held jobs are sent
 * oldest first, and a new job's id is above every held one's. */
static void check_admit(const void *frame, size_t len, ChildInc *inc) {
    const unsigned char *p = (const unsigned char *)frame;
    size_t off = 0;
    while (off + 16 <= len) {
        uint8_t kind = p[off];
        uint32_t n;
        uint64_t id;
        memcpy(&n, p + off + 4, sizeof(n));
        memcpy(&id, p + off + 8, sizeof(id));
        if (kind == EP_ADMIT) {
            if (id <= inc->last_admit) atomic_fetch_add(&g_admit_unordered, 1);
            inc->last_admit = id;
        }
        off += 16 + n + (8 - n % 8) % 8;
    }
}

/* The parent's frames to the child: to its root, as xtc_xproc's pump
 * delivers them. */
static int link_send(void *ud, const void *frame, size_t len) {
    (void)ud;
    ChildInc *inc = &g_inc[g_next_inc - 1];
    if (g_next_inc == 0 || inc->dead) return -1;
    check_admit(frame, len, inc);
    return xtc_send_wait(inc->root, frame, len, -1) == XTC_OK ? 0 : -1;
}

/* libxtc's shadow: every frame of the child to the link, in order, then
 * the child's death, after the last. The child's frames come from its
 * parent link, whose death ends the child (the root's end, a kill). */
typedef struct { ChildInc *inc; xtc_pid_t to; } RelayArg;
static RelayArg g_relay_arg[MAX_INC];

static void relay_main(void *arg) {
    RelayArg *ra = (RelayArg *)arg;
    ChildInc *inc = ra->inc;
    uint64_t ref;
    (void)xtc_monitor(inc->root, &ref);
    int watching_link = 0;
    for (;;) {
        void *m = NULL;
        size_t n = 0;
        if (xtc_recv(&m, &n, -1) != XTC_OK) continue;
        xtc_down_info_t di = XTC_DOWN_INFO_INIT;
        if (xtc_down_info(m, n, &di) == XTC_OK) {
            xtc_free(m);
            int link_down = watching_link && xtc_pid_eq(di.pid, inc->C.link_pid);
            if (xtc_pid_eq(di.pid, inc->root) && !watching_link &&
                !xtc_pid_is_none(inc->C.link_pid) && xtc_monitor(inc->C.link_pid, &ref) == XTC_OK) {
                watching_link = 1;   /* the root ended first: the link's frames may follow */
                continue;
            }
            if (link_down || xtc_pid_eq(di.pid, inc->root)) break;
            continue;
        }
        if (!watching_link && !xtc_pid_is_none(inc->C.link_pid)) {
            (void)xtc_monitor(inc->C.link_pid, &ref);
            watching_link = 1;
        }
        (void)xtc_send_wait(ra->to, m, n, -1);
        xtc_free(m);
    }
    inc->dead = 1;
    (void)xtc_exit_self(9);   /* the child's death, as its DOWN */
}

/* A child's engines' supervisor and registry, the root on the app's loop. */
static xtc_pid_t link_start(void *ud) {
    (void)ud;
    if (g_next_inc >= g_n_inc) return XTC_PID_NONE;
    ChildInc *inc = &g_inc[g_next_inc++];
    inc->sup_opts = (xtc_sup_opts_t)XTC_SUP_OPTS_INIT;
    inc->sup_opts.max_restarts = 100;
    inc->sup_opts.period_ns = 60LL * 1000 * MS;
    inc->sup_opts.registry = inc->reg;
    for (int k = 0; k < g_n_eng; k++) {
        xtc_child_spec_t *c = &inc->sup_kids[k];
        *c = (xtc_child_spec_t)XTC_CHILD_SPEC_INIT;
        c->name = c->reg_name = ENG_NAME[k];
        c->fn = engine_main;
        c->arg = &inc->E[k];
        c->policy = XTC_RESTART_TRANSIENT;
        c->mailbox_cap = 65536;
    }
    inc->sup_arg = (xtc_sup_child_t)XTC_SUP_CHILD_INIT;
    inc->sup_arg.opts = &inc->sup_opts;
    inc->sup_arg.children = inc->sup_kids;
    inc->sup_arg.n_children = g_n_eng;
    if (xtc_proc_spawn(xtc_proc_loop(), xtc_sup_child_main, &inc->sup_arg, NULL, &inc->sup) !=
        XTC_OK)
        return XTC_PID_NONE;
    for (int k = 0; k < g_n_eng; k++) {
        xtc_pid_t p = XTC_PID_NONE;
        for (int i = 0; i < 1000 && xtc_pid_is_none(p); i++) {
            p = xtc_atomic_pid_load(&inc->E[k].pid);
            if (xtc_pid_is_none(p)) (void)xtc_proc_sleep(1 * MS);
        }
    }
    if (xtc_proc_spawn(xtc_proc_loop(), engine_child_root, &inc->C, NULL, &inc->root) != XTC_OK)
        return XTC_PID_NONE;
    RelayArg *ra = &g_relay_arg[inc - g_inc];
    ra->inc = inc;
    ra->to = xtc_self();
    uint64_t ref;
    if (xtc_proc_spawn(xtc_proc_loop(), relay_main, ra, NULL, &inc->relay) != XTC_OK ||
        xtc_monitor(inc->relay, &ref) != XTC_OK)
        return XTC_PID_NONE;
    fp_add(0x11, (uint64_t)(inc - g_inc));
    return inc->relay;
}

/* Ends a child: its engines (and their fence waiters, which would otherwise
 * park on their fences for ever) and its root. */
static void child_kill(ChildInc *inc) {
    inc->dead = 1;   /* no more frames either way */
    if (inc->killed) return;
    inc->killed = 1;
    if (!xtc_pid_is_none(inc->sup)) (void)xtc_exit_pid(inc->sup, 99);   /* and its engines */
    for (int k = 0; k < g_n_eng; k++) {
        char wname[48];
        snprintf(wname, sizeof(wname), "%s.gpu-fence", ENG_NAME[k]);
        xtc_pid_t w = XTC_PID_NONE;
        if (xtc_reg_get(inc->reg, k ? wname : "gpu-fence", &w) == XTC_OK) (void)xtc_exit_pid(w, 99);
    }
    if (!xtc_pid_is_none(inc->root)) (void)xtc_exit_pid(inc->root, 99);
    if (!xtc_pid_is_none(inc->C.link_pid)) (void)xtc_exit_pid(inc->C.link_pid, 99);
}

static void link_stop(void *ud) {
    (void)ud;
    if (g_next_inc > 0) child_kill(&g_inc[g_next_inc - 1]);
}

static void link_refs(void *ud, const EngineJob *job, JobSpecRefs *refs) {
    (void)ud; (void)job; (void)refs;
}

static const engine_link_ops_t LINK_OPS = {
    link_send, link_start, link_stop, link_refs, NULL, NULL, NULL, NULL
};

/* Reads the link's snapshot as the server's /ready and /metrics do: while
 * no child serves (child_up 0) there must be none (L4), else a dead
 * child's state would pass for a live one's. */
static void snap_reader_main(void *arg) {
    (void)arg;
    while (!atomic_load(&g_stopping)) {
        EpSnapshot snap;
        int up = atomic_load(&g_el.child_up);
        if (!up && engine_link_snapshot(&g_el, &snap) == 0 && !atomic_load(&g_el.child_up))
            atomic_fetch_add(&g_stale_snap, 1);
        (void)xtc_proc_sleep(3 * MS);
    }
}

/* Makes the run's child incarnations: each child's engines take the
 * in-process engines' settings, with devices and a fake core of their
 * own. The parent's engines (P) hold only what the link reads. */
static int link_prepare(const BatchCoreOptions *bo, const char *const *dev_name) {
    memset(g_inc, 0, sizeof(g_inc));
    memset(P, 0, sizeof(P));
    memset(&g_el, 0, sizeof(g_el));
    g_n_inc = g_kills + 2;
    g_next_inc = 0;
    for (int k = 0; k < g_n_eng; k++) {
        P[k].capacity = E[k].capacity;
        P[k].max_waiting = E[k].max_waiting;
        P[k].queue_timeout_s = E[k].queue_timeout_s;
        P[k].reg_name = E[k].reg_name;
        g_el.eng[k] = &P[k];
    }
    g_el.n_eng = g_n_eng;
    g_el.ops = &LINK_OPS;
    for (int i = 0; i < g_n_inc; i++) {
        ChildInc *inc = &g_inc[i];
        if (xtc_reg_create(&inc->reg) != XTC_OK) return -1;
        inc->ops = CHILD_OPS;
        inc->ops.ud = inc;
        inc->C.ops = &inc->ops;
        inc->C.n_eng = g_n_eng;
        inc->sup = inc->root = inc->relay = inc->C.link_pid = XTC_PID_NONE;
        for (int k = 0; k < g_n_eng; k++) {
            EngineShared *sh = &inc->E[k];
            sh->capacity = E[k].capacity;
            sh->max_waiting = E[k].max_waiting;
            sh->queue_timeout_s = E[k].queue_timeout_s;
            sh->step_timeout_s = E[k].step_timeout_s;
            sh->on_hang = E[k].on_hang;
            sh->run_exclusive = E[k].run_exclusive;
            sh->reg_name = E[k].reg_name;
            sh->reg = inc->reg;
            sh->link_child = 1;
            for (int d = 0; d < g_n_dev; d++) {
                sh->device[d] = device_worker_start(dev_name[d]);
                if (!sh->device[d]) return -1;
            }
            sh->core = batch_core_create(NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, bo);
            if (!sh->core) return -1;
            fake_core_bind(sh->core, sh->device, &inc->charged);
            inc->C.eng[k] = sh;
        }
    }
    return 0;
}

/* After the run: every child's devices idle (else *busy), then freed. */
static void link_teardown(int *busy) {
    for (int i = 0; i < g_n_inc; i++) {
        ChildInc *inc = &g_inc[i];
        for (int k = 0; k < g_n_eng; k++)
            for (int d = 0; d < g_n_dev; d++) {
                if (!inc->E[k].device[d]) continue;
                device_worker_set_loop(inc->E[k].device[d], NULL);
                if (!device_worker_idle(inc->E[k].device[d])) *busy = 1;
                device_worker_stop_join(inc->E[k].device[d]);
                inc->E[k].device[d] = NULL;
            }
        /* The cores first: what they still hold points into the jobs. */
        for (int k = 0; k < g_n_eng; k++) {
            engine_shared_fini(&inc->E[k]);
            batch_core_destroy(inc->E[k].core);
            inc->E[k].core = NULL;
        }
        engine_child_fini(&inc->C);
        if (inc->reg) xtc_reg_destroy(inc->reg);
        inc->reg = NULL;
    }
    engine_link_fini(&g_el);
    g_n_inc = g_next_inc = 0;
}

/* The link runs' own checks; NULL when they hold. */
static const char *link_invariants(int link_restarts, char *why, size_t cap) {
    if (atomic_load(&g_double_start)) {
        snprintf(why, cap, "L1: %d requests got ENGINE_STARTED twice",
                 atomic_load(&g_double_start));
        return why;
    }
    if (atomic_load(&g_stale_snap)) {
        snprintf(why, cap, "L4: %d reads saw a snapshot while no child served",
                 atomic_load(&g_stale_snap));
        return why;
    }
    if (atomic_load(&g_admit_unordered)) {
        snprintf(why, cap, "L2: a child got %d EP_ADMITs out of admission order",
                 atomic_load(&g_admit_unordered));
        return why;
    }
    if (link_restarts != atomic_load(&g_child_kills)) {
        snprintf(why, cap, "L3: the link restarted %d times for %d child deaths", link_restarts,
                 atomic_load(&g_child_kills));
        return why;
    }
    return NULL;
}

/* ── Chaos and the coordinator ──────────────────────────────────────────── */

static long long g_waiter_kills;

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
        if (g_link && (g_next_inc == 0 || g_inc[g_next_inc - 1].dead)) continue;   /* restarting */
        /* Link runs: the whole child process, sometimes, else one of its
         * engines (a proc fault the child survives). */
        if (g_link && g_next_inc > 0 && !g_inc[g_next_inc - 1].dead && draw(2) == 0) {
            g_inc[g_next_inc - 1].chaos_killed = 1;
            child_kill(&g_inc[g_next_inc - 1]);
            atomic_fetch_add(&g_child_kills, 1);
            fp_add(0x12, (uint64_t)k);
            continue;
        }
        /* Sometimes the GPU fence waiter instead: the engine must hand the
         * fence it holds to a new one. */
        xtc_pid_t w = XTC_PID_NONE;
        EngineShared *eng = g_link ? (g_next_inc > 0 ? g_inc[g_next_inc - 1].E : NULL) : E;
        if (!eng) continue;
        EngineShared *sh = &eng[g_n_eng > 1 ? (int)draw((uint64_t)g_n_eng) : 0];
        char wname[48];
        snprintf(wname, sizeof(wname), "%s%s", sh->reg_name ? sh->reg_name : "",
                 sh->reg_name ? ".gpu-fence" : "gpu-fence");
        if (draw(3) == 0 && xtc_reg_get(sh->reg, wname, &w) == XTC_OK && xtc_exit_pid(w, 99) == XTC_OK) {
            g_waiter_kills++;
            fp_add(8, (uint64_t)k);
            continue;
        }
        xtc_pid_t p = xtc_atomic_pid_load(&sh->pid);
        if (!xtc_pid_is_none(p) && xtc_exit_pid(p, 99) == XTC_OK) {
            atomic_fetch_add(&g_kills_hit, 1);
            if (g_link) g_inc[g_next_inc - 1].engine_kills++;
            fp_add(7, (uint64_t)k);
        }
    }
}

/* Sends msg (when set) to pid and waits a bounded while for its DOWN. */
static void wait_down(xtc_pid_t pid, const void *msg, size_t n) {
    uint64_t ref;
    if (xtc_pid_is_none(pid) || xtc_monitor(pid, &ref) != XTC_OK) return;
    /* The drain request is never refused for a full mailbox (xtc_app's own
     * send), so it waits for room rather than give up on a spurious full. */
    if (msg) (void)xtc_send_wait(pid, msg, n, 5000 * MS);
    for (;;) {
        void *m = NULL;
        size_t sz = 0;
        if (xtc_recv(&m, &sz, 5000 * MS) != XTC_OK) return;
        xtc_down_info_t di = XTC_DOWN_INFO_INIT;
        int down = xtc_down_info(m, sz, &di) == XTC_OK && xtc_pid_eq(di.pid, pid);
        xtc_free(m);
        if (down) return;
    }
}

static void coordinator_main(void *arg) {
    (void)arg;
    for (int i = 0; i < 20000 && atomic_load(&g_reqs_done) < g_n_req; i++)
        (void)xtc_proc_sleep(5 * MS);
    if (atomic_load(&g_reqs_done) < g_n_req)
        for (int i = 0; i < g_n_req; i++)
            g_req[i].stuck = g_req[i].alive && !atomic_load(&g_req[i].answered);
    (void)xtc_proc_sleep(100 * MS);          /* let late frees and restarts settle */
    atomic_store(&g_stopping, 1);
    (void)xtc_proc_sleep(1 * MS);            /* a chaos proc mid-kill finishes first */
    /* A link run ends with the server's drain: the link tells the child,
     * whose engines drain and whose parent link then ends, and the link
     * returns (no restart). Then the child's supervisor, which ends after
     * its engines, so its exit completes inside the run. */
    if (g_link) {
        xtc_pid_t lk = xtc_atomic_pid_load(&P[0].pid);
        wait_down(lk, XTC_APP_SHUTDOWN_MSG, sizeof(XTC_APP_SHUTDOWN_MSG));
        for (int i = 0; i < g_next_inc; i++) {
            child_kill(&g_inc[i]);
            wait_down(g_inc[i].sup, NULL, 0);
        }
    }
    (void)xtc_app_stop(g_app);
}

/* ── One run ────────────────────────────────────────────────────────────── */

typedef struct { int ok; uint64_t fp; char why[160]; } RunResult;

static long long g_preemptions, g_device_jobs;
static int g_reserve_runs;
static int g_paged_runs, g_fenced_runs, g_wait_fn_runs, g_two_engine_runs;
static int g_shape_runs[MAX_DEV + 1][MAX_DEV + 1];   /* runs per (parts, groups) */

/* --engines 2 in half the runs (2026-11-21, ROADMAP 3.9): the requests go
 * to the two engines in turn, each engine with its own devices and fake
 * core; the chaos proc kills either. A hash of the seed rather than an APP
 * draw, so the one-engine runs keep the draws, and the schedules, of the
 * seeds named in docs/ai/mistakes.md. */
static int engine_count(uint64_t seed) {
    uint64_t h = (seed ^ 0xE9C1EULL) * 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31;
    return (h >> 7) & 1 ? 2 : 1;
}

/* --admission reserve in half the paged runs (2026-12-02, ROADMAP 3.6): a
 * hash of the seed like engine_count, not an APP draw, so the paged runs
 * keep the draws, and the schedules, they had before reserve existed. An
 * APP draw here shifted every later draw of a paged run, and planted bug 10
 * went uncaught in 1000 seeds: the one seed of the first 2000 that catches
 * it with DST_SHAPE=2x2, 0x8441b84bf696f904, is a paged run, and the bit
 * taken here keeps it on estimate admission. */
/* Encoder jobs (ENGINE_JOB_ENCODER, 2026-12-03, ROADMAP 3.21) in a third
 * of the runs: their exclusive jobs start in groups. A hash of the seed, so
 * the APP draws and every other run's schedule stay as they were. */
static int encoder_run(uint64_t seed) {
    uint64_t h = (seed ^ 0xE4C0DEULL) * 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31;
    return (int)((h >> 17) % 3 == 0);
}

static int reserve_admission(uint64_t seed) {
    uint64_t h = (seed ^ 0x5E5EULL) * 0x94D049BB133111EBULL;
    h ^= h >> 31;
    return (int)((h >> 13) & 1);
}

/* Checkpoint reads (2026-12-04, ROADMAP 3.15) in half the runs: the fake
 * core sends each new batched job of odd length out for one at admission
 * (fake_core_loads), the engine runs the stub read on a proc of its own and
 * adds the job back when it returns; at most 2 reads at once (the read
 * budget), so the others wait in the engine for room. A hash of the seed, like
 * reserve_admission, so the APP draws stay where they were. I1 and I3
 * cover the read: a job whose read is lost, or whose wait for room never
 * ends, is never answered (planted bug 15). */
static int load_run(uint64_t seed) {
    uint64_t h = (seed ^ 0x10ADULL) * 0xBF58476D1CE4E5B9ULL;
    h ^= h >> 31;
    return (int)((h >> 23) & 1);
}

/* Seeds that found engine bugs, replayed in their shape before every
 * default sweep (2026-12-03): both lay beyond the sweep's 200 seeds.
 *   0x674de43e241bda38, 2x2: every ENGINE_ADMIT wake to the second engine
 *     refused (libxtc's proc.mbox.spurious_full), its jobs never admitted.
 *   0xf1ce27fb0ed664ae, 3x2 (its own shape): the engine restarted with no
 *     GPU stage in flight never monitored the fence waiter again, and the
 *     waiter's later death left a stage nobody collected.
 *   Under DST_LINK=1 only, 2x2 (their own shape), the watchdog reported
 *   work that had ended while the engine waited 2 s for an ENGINE_SYNCED
 *   its mailbox had refused:
 *   0x74e4409bff816069: a CPU part's DONE was unread;
 *   0x3061ccd4f74c9d6: the DONE of a job that left a GPU stage in flight;
 *   0xa566c8d21cbdf4e5: the fence waiter's report.
 *   0x6c1419d1a2e9be7a, 3x3 (its own shape), DST_LINK=1, found a fault of
 *   this harness: a killed child's reads stayed charged against the next
 *   child's, so a request had no answer until the drain.
 *   0x21125657135961e5, 3x2 (its own shape), without the link, another:
 *   the 9 s of one job used up three requests' 5 s wait for a restart.
 * And two that catch planted bug 10 (kick_device rotating its first group
 * per call starves a group of two), whose catch at 0x8441b84bf696f904
 * (DST_SHAPE=2x2) went with the fixes for the two above: index 3281 and
 * 4490 of the default stream. */
static const struct { uint64_t seed; const char *shape; } REPLAYS[] = {
    { 0x674de43e241bda38ULL, "2x2" },
    { 0xf1ce27fb0ed664aeULL, "3x2" },
    { 0x74e4409bff816069ULL, "2x2" },
    { 0x3061ccd4f74c9d6ULL, "2x2" },
    { 0xa566c8d21cbdf4e5ULL, "2x2" },
    { 0x6c1419d1a2e9be7aULL, "3x3" },
    { 0x21125657135961e5ULL, "3x2" },
    { 0xc4ff12686a7abe2aULL, "3x2" },
    { 0xf8fcef72913ebd57ULL, "4x2" },
};
static const char *g_shape_force;   /* a replay's shape, over DST_SHAPE */

/* The layer pipeline's shape (2026-11-29, ROADMAP 5.6: as many groups as
 * stages): half the runs keep two parts and two groups, as before; the
 * others take 3 or 4 parts (devices cpu0, gpu0, gpu1, ...) and 2 up to
 * that many groups. A hash of the seed like engine_count, so the APP
 * draws, and the replays named in docs/ai/mistakes.md, stay where they
 * were (those seeds keep 2 x 2 when the hash says so: replay them with
 * DST_SHAPE=2x2). DST_SHAPE=PxG forces a shape. */
static void pipe_shape(uint64_t seed, int *parts, int *groups) {
    const char *f = g_shape_force ? g_shape_force : getenv("DST_SHAPE");
    if (f && sscanf(f, "%dx%d", parts, groups) == 2 && *parts >= 2 && *parts <= MAX_DEV &&
        *groups >= 2 && *groups <= *parts)
        return;
    uint64_t h = (seed ^ 0x5A1E5ULL) * 0x94D049BB133111EBULL;
    h ^= h >> 29;
    *parts = 2;
    *groups = 2;
    if ((h & 1) == 0) return;
    *parts = 3 + (int)((h >> 3) & 1);
    *groups = 2 + (int)((h >> 5) % (uint64_t)(*parts - 1));
}

/* The case's one request and its device work, over what the seed drew. */
static void case_setup(uint64_t seed) {
    Req *r = &g_req[0];
    g_n_req = 1;
    g_kills = 0;
    r->job.kind = g_case->kind;
    r->script = SCRIPT_WAIT;
    r->pieces = r->job.gp.max_tokens = 1;
    r->cancel_at = 0;
    fake_core_loads = 0;
    fake_core_fence_on = g_case->stage_ns > 0;
    fake_core_wait_fn = fake_core_fence_on && (seed & 1);   /* a module's wait, or a pipe */
    if (g_case->flood) fake_core_on_pass = flood_pass;
    if (g_case->away == AWAY_FENCE)
        (void)xtc_inject_attach("davros.engine.fence_sent", case_fence_sent, NULL);
}

static RunResult run_one(uint64_t seed) {
    RunResult res;
    memset(&res, 0, sizeof(res));
    memset(g_req, 0, sizeof(g_req));
    atomic_store(&fake_core_violations, 0);
    atomic_store(&fake_core_early_fences, 0);
    g_dev_submitted = 0;
    atomic_store(&g_dev_completed, 0);
    atomic_store(&g_admit_seq, 0);
    atomic_store(&g_start_seq, 0);
    atomic_store(&g_reqs_done, 0);
    atomic_store(&g_charged, 0);
    atomic_store(&g_kills_hit, 0);
    atomic_store(&g_stopping, 0);
    atomic_store(&g_child_kills, 0);
    atomic_store(&g_admit_unordered, 0);
    atomic_store(&g_double_start, 0);
    atomic_store(&g_stale_snap, 0);
    g_fp = seed;
    g_seed = seed;

    /* The workload is drawn after activation, from the APP stream. Buggify:
     * each of the engine's decision sites (engine.c decision_site) takes its
     * pessimal branch in about half the runs (a seeded coin per site). */
    xtc_sim_activate(seed);
    if (run_par_probe(2 + (int)(seed % 3), res.why, sizeof(res.why)) != 0) {
        xtc_sim_deactivate();
        return res;
    }
    if (!g_case) xtc_sim_buggify_enable(500);   /* a case times the watchdog: nothing refused */
    for (int k = 0; k < N_SITES; k++) (void)xtc_inject_attach(SITES[k], site_yield, NULL);
    (void)xtc_inject_attach("davros.device.submitted", device_submitted, NULL);
    (void)xtc_inject_attach("davros.device.completed", device_completed, NULL);
    memset(E, 0, sizeof(E));
    g_n_eng = g_case ? 1 : engine_count(seed);
    E[0].capacity = 1 + (int)draw(3);                 /* units */
    E[0].max_waiting = (int)draw(6);                  /* 0 = 429 when busy */
    E[0].queue_timeout_s = 1 + (int)draw(3);
    E[0].run_exclusive = run_exclusive;
    g_watchdog = !g_case && g_n_eng == 1 && watchdog_run(seed);
    atomic_store(&g_hangs, 0);
    if (g_watchdog || g_case) {
        E[0].step_timeout_s = 1;
        E[0].on_hang = count_hang;
    }
    for (int k = 1; k < g_n_eng; k++) {
        E[k] = E[0];
        E[k].reg_name = ENG_NAME[k];
    }
    pipe_shape(seed, &g_n_dev, &g_n_grp);
    static const char *const DEV_NAME[MAX_DEV] = { "cpu0", "gpu0", "gpu1", "gpu2" };
    for (int k = 0; k < g_n_eng; k++)
        for (int d = 0; d < g_n_dev; d++) E[k].device[d] = device_worker_start(DEV_NAME[d]);
    g_link = link_mode();
    g_n_req = 6 + (int)draw(MAX_REQ - 6);
    g_kills = (int)draw(3);
    /* Paged runs (half): 8 slots, mostly batched requests of 16-30 pieces,
     * a pool for 3 of them at their longest. */
    int paged = (int)draw(2);
    int reserve = paged && reserve_admission(seed);
    const int encoder = encoder_run(seed);   /* exclusive jobs are encoder jobs */
    g_enc_runs += encoder;
    for (int i = 0; i < g_n_req; i++) {
        Req *r = &g_req[i];
        r->idx = i;
        r->sh = g_link ? &P[i % g_n_eng] : &E[i % g_n_eng];
        r->job.kind = draw(paged ? 8 : 2) ? ENGINE_JOB_BATCHED
                      : encoder ? ENGINE_JOB_ENCODER : ENGINE_JOB_EXCLUSIVE;
        snprintf(r->job.public_id, sizeof(r->job.public_id), "r%d", i);
        gen_params_default(&r->job.gp);
        r->job.free_fn = req_free;
        uint64_t s = draw(10);
        r->script = s < 5 ? SCRIPT_WAIT : s < 7 ? SCRIPT_CANCEL : s < 9 ? SCRIPT_EXIT : SCRIPT_LATE;
        r->pieces = paged ? 16 + (int)draw(15) : 1 + (int)draw(MAX_PIECES);
        r->job.gp.max_tokens = r->pieces;   /* batched: the fake core's tokens */
        r->delay_ns = (int64_t)(1 + draw(200)) * MS;
        if ((r->script == SCRIPT_CANCEL || r->script == SCRIPT_EXIT) &&
            r->job.kind != ENGINE_JOB_BATCHED)
            r->cancel_at = cancel_piece(seed, i, r->pieces);
        r->job.priority = request_priority(seed, i);
    }
    fake_core_fence_on = (int)draw(2);
    fake_core_wait_fn = fake_core_fence_on && draw(2);
    fake_core_loads = load_run(seed);
    if (g_case) case_setup(seed);
    g_load_runs += fake_core_loads;
    /* The fake batch core (tests/dst/fake_core.c): g_n_dev parts, part p
     * on device p, g_n_grp groups. The engine's capacity is its slots.
     * Paged: 8 slots, blocks for 3 requests of 30 pieces (31 blocks each). */
    BatchCoreOptions bo;
    memset(&bo, 0, sizeof(bo));
    if (paged) { E[0].capacity = 8; bo.kv_budget_tokens = 3 * 31; }
    bo.admission = reserve ? BATCH_CORE_ADMIT_RESERVE : BATCH_CORE_ADMIT_ESTIMATE;
    bo.n_slots = E[0].capacity;
    bo.n_parts = g_n_dev;
    bo.groups = g_n_grp;
    for (int k = 0; k < g_n_eng; k++) {
        E[k].capacity = E[0].capacity;
        E[k].core = batch_core_create(NULL, NULL, NULL, NULL, NULL, NULL, NULL, NULL, &bo);
        fake_core_bind(E[k].core, E[k].device, &g_charged);
    }
    if (g_link && link_prepare(&bo, DEV_NAME) != 0) {
        snprintf(res.why, sizeof(res.why), "link run: child incarnations failed to start");
        return res;
    }

    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    xtc_sup_opts_t so = XTC_SUP_OPTS_INIT;
    ao.n_loops = N_LOOPS;
    ao.no_tuning_check = 1;
    so.max_restarts = 100;
    so.period_ns = 60LL * 1000 * MS;
    ao.sup = &so;
    xtc_child_spec_t kids[MAX_ENG] = { XTC_CHILD_SPEC_INIT, XTC_CHILD_SPEC_INIT };
    int devs_ok = 1;
    for (int k = 0; k < g_n_eng; k++) {
        kids[k].name = kids[k].reg_name = ENG_NAME[k]; kids[k].fn = engine_main; kids[k].arg = &E[k];
        kids[k].policy = XTC_RESTART_TRANSIENT; kids[k].mailbox_cap = g_case ? 64 : 65536;
        kids[k].loop = 0;
        for (int d = 0; d < g_n_dev; d++) devs_ok &= E[k].device[d] != NULL;
        devs_ok &= E[k].core != NULL;
    }
    int n_kids = g_n_eng;
    if (g_link) {   /* the link in the engines' place, under the first engine's name */
        kids[0].fn = engine_link_main;
        kids[0].arg = &g_el;
        n_kids = 1;
    }
    if (!devs_ok || xtc_app_create(&ao, &g_app) != XTC_OK) {
        snprintf(res.why, sizeof(res.why), "app or device workers failed to start");
        return res;
    }
    /* As the server: the workers' completion fibers and the GPU fence
     * waiter run on the engine's loop. */
    for (int k = 0; k < g_n_eng; k++) {
        for (int d = 0; d < g_n_dev; d++)
            device_worker_set_loop(E[k].device[d], xtc_app_loop(g_app));
        E[k].loop = xtc_app_loop(g_app);
    }
    for (int i = 0; g_link && i < g_n_inc; i++)
        for (int k = 0; k < g_n_eng; k++) {
            for (int d = 0; d < g_n_dev; d++)
                device_worker_set_loop(g_inc[i].E[k].device[d], xtc_app_loop(g_app));
            g_inc[i].E[k].loop = xtc_app_loop(g_app);
        }
    if (g_link) {
        g_el.reg = xtc_app_registry(g_app);
        for (int k = 0; k < g_n_eng; k++) P[k].reg = g_el.reg;
    }
    if (xtc_app_start(g_app, kids, n_kids) != XTC_OK) {
        snprintf(res.why, sizeof(res.why), "app start failed");
        return res;
    }
    /* As the server: the supervisor names each engine "engine", and a
     * request whose engine died waits for the next name (engine_wait_restart). */
    for (int k = 0; k < g_n_eng; k++) E[k].reg = xtc_app_registry(g_app);
    xtc_loop_t *l1 = xtc_exec_loop(xtc_app_exec(g_app), 1), *l2 = xtc_exec_loop(xtc_app_exec(g_app), 2);
    for (int i = 0; i < g_n_req; i++) {
        xtc_proc_opts_t po = XTC_PROC_OPTS_INIT;
        if (g_req[i].script == SCRIPT_LATE) po.mailbox_cap = 4;   /* exercise delivery retries */
        (void)xtc_proc_spawn(i % 2 ? l1 : l2, request_main, &g_req[i], &po, NULL);
    }
    (void)xtc_proc_spawn(xtc_app_loop(g_app), chaos_main, NULL, NULL, NULL);
    if (g_case && g_case->lost)
        (void)xtc_proc_spawn(xtc_app_loop(g_app), done_keeper_main, NULL, NULL, &g_done_keeper);
    if (g_link) (void)xtc_proc_spawn(l1, snap_reader_main, NULL, NULL, NULL);
    (void)xtc_proc_spawn(xtc_app_loop(g_app), coordinator_main, NULL, NULL, NULL);
    int rc = xtc_sim_exec_run(xtc_app_exec(g_app), seed, 20000000);
    int restarts = 0;   /* engine k is child k; in a link run the link is child 0 */
    for (int k = 0; k < n_kids; k++) {
        int n = -1000;
        (void)xtc_sup_child_restarts(xtc_app_supervisor(g_app), k, &n);
        restarts += n;
    }
    for (int i = 0; g_link && i < g_next_inc; i++) g_link_engine_restarts += g_inc[i].engine_kills;
    fp_add(11, xtc_sim_state_hash(xtc_app_exec(g_app)));   /* the runtime's own state */
    for (int k = 0; k < g_n_eng; k++)
        for (int d = 0; d < g_n_dev; d++) device_worker_set_loop(E[k].device[d], NULL);
    xtc_app_destroy(g_app);
    g_app = NULL;
    for (int k = 0; k < g_n_eng; k++) E[k].reg = NULL;
    for (int i = 0; i < xtc_sim_buggify_reached_count(); i++) {
        char name[64];
        int on = 0;
        if (xtc_sim_buggify_site(i, name, sizeof(name), &on) != XTC_OK) continue;
        for (int k = 0; k < N_SITES; k++)
            if (strcmp(name, SITES[k]) == 0) { g_site_reached[k]++; g_site_taken[k] += on != 0; }
    }
    xtc_sim_buggify_disable();
    for (int k = 0; k < N_SITES; k++) (void)xtc_inject_detach(SITES[k]);
    (void)xtc_inject_detach("davros.device.submitted");
    (void)xtc_inject_detach("davros.device.completed");
    (void)xtc_inject_detach("davros.engine.fence_sent");
    fake_core_on_pass = NULL;
    xtc_sim_deactivate();
    int dev_idle0 = 1, dev_idle1 = 1;   /* cpu0, and every GPU device */
    for (int k = 0; k < g_n_eng; k++) {
        dev_idle0 &= device_worker_idle(E[k].device[0]);
        for (int d = 1; d < g_n_dev; d++) dev_idle1 &= device_worker_idle(E[k].device[d]);
    }
    int dev_idle = dev_idle0 && dev_idle1;
    for (int k = 0; k < g_n_eng; k++)
        for (int d = 0; d < g_n_dev; d++) {
            device_worker_stop_join(E[k].device[d]);
            E[k].device[d] = NULL;
        }
    int child_busy = 0;
    char link_why[160];
    const char *link_bad = g_link ? link_invariants(restarts, link_why, sizeof(link_why)) : NULL;
    if (g_link) {
        g_link_runs++;
        g_link_child_kills += atomic_load(&g_child_kills);
        /* A dead child's device thread may still hold a step; a live one's
         * must be idle once its last job was answered. */
        link_teardown(&child_busy);
        dev_idle &= !child_busy;
    }

    /* ── Invariants ── */
    res.fp = g_fp;
    if (rc != XTC_OK) { snprintf(res.why, sizeof(res.why), "run did not quiesce (rc %d)", rc); goto out; }
    if (!dev_idle) {
        snprintf(res.why, sizeof(res.why),
                 "a device job's DONE was never delivered (cpu0 %s, gpus %s, "
                 "%d jobs, kills %d, restarts %d, shutdown %d, engine pid %s)",
                 dev_idle0 ? "idle" : "busy", dev_idle1 ? "idle" : "busy", g_dev_submitted,
                 atomic_load(&g_kills_hit), restarts, atomic_load(&E[0].shutdown),
                 xtc_pid_is_none(xtc_atomic_pid_load(&E[0].pid)) ? "none" : "set");
        goto out;
    }
    for (int i = 0; i < g_n_req; i++) {
        Req *r = &g_req[i];
        int t = atomic_load(&r->terminals), f = atomic_load(&r->freed);
        if (r->stuck) {
            snprintf(res.why, sizeof(res.why),
                     "I1: r%d had no answer after 100 s (script %d, kind %d, started %d, kills %d, "
                     "child kills %d)", i, r->script, (int)r->job.kind, r->job.started,
                     atomic_load(&g_kills_hit), atomic_load(&g_child_kills));
            goto out;
        }
        if (r->alive && t != 1) {
            snprintf(res.why, sizeof(res.why), "I1: r%d got %d answers (script %d, kind %d, engine %d of %d, queued %d started %d finishing %d, reqs_done %d/%d, kills %d)",
                     i, t, r->script, (int)r->job.kind, (int)(r->sh - E), g_n_eng, r->job.queued, r->job.started, r->job.finishing,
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
    /* A stage that hangs in a case: the server exits at the report, where
     * this run goes on and collects the stage. */
    if (atomic_load(&fake_core_early_fences) && !(g_case && g_case->hang_ns)) {
        snprintf(res.why, sizeof(res.why), "I9: %d GPU stages collected or reset before their fence",
                 atomic_load(&fake_core_early_fences));
        goto out;
    }
    if (g_watchdog && atomic_load(&g_hangs)) {
        snprintf(res.why, sizeof(res.why), "I10: %d hangs reported for exclusive jobs that "
                 "progressed (the last after %.3f s; %d engine%s, kills %d, fenced %d)",
                 atomic_load(&g_hangs), (double)g_hang_ran_ns / 1e9, g_n_eng,
                 g_n_eng > 1 ? "s" : "", atomic_load(&g_kills_hit), fake_core_fence_on);
        goto out;
    }
    if (atomic_load(&fake_core_violations)) {
        snprintf(res.why, sizeof(res.why), "I7: the fake core saw %d contract breaches",
                 atomic_load(&fake_core_violations));
        goto out;
    }
    for (int k = 0; reserve && k < g_n_eng; k++)
        if (batch_core_preemptions(E[k].core) != 0) {
            snprintf(res.why, sizeof(res.why),
                     "I11: engine %d preempted %lld jobs with --admission reserve", k,
                     batch_core_preemptions(E[k].core));
            goto out;
        }
    for (int k = 0; k < g_n_eng; k++) {
        EngineShared *sh = g_link ? &P[k] : &E[k];   /* the link publishes the parent's */
        if (atomic_load(&sh->in_use) != 0 || atomic_load(&sh->waiting) != 0) {
            snprintf(res.why, sizeof(res.why), "I3: engine %d in_use %d waiting %d at the end", k,
                     atomic_load(&sh->in_use), atomic_load(&sh->waiting));
            goto out;
        }
    }
    if (link_bad) { snprintf(res.why, sizeof(res.why), "%s", link_bad); goto out; }
    if (!g_link && restarts != atomic_load(&g_kills_hit)) {
        snprintf(res.why, sizeof(res.why), "I5: %d restarts for %d kills", restarts,
                 atomic_load(&g_kills_hit));
        goto out;
    }
    if (atomic_load(&g_kills_hit) == 0 && atomic_load(&g_child_kills) == 0) {
        /* I4: with no restart, the engine grants jobs by priority, then in
         * admission order (among the jobs it granted). x must start before
         * y when x came first and y's value is not lower, or when x's value
         * is lower and x came while y still waited. */
        for (int a = 0; a < g_n_req; a++)
            for (int b = 0; b < g_n_req; b++) {
                Req *x = &g_req[a], *y = &g_req[b];
                long long gx = x->job.grant_seq, gy = y->job.grant_seq;
                long long ax = x->job.admit_seq, ay = y->job.admit_seq;   /* per engine */
                if (!gx || !gy || x->sh != y->sh || x->script != SCRIPT_WAIT || y->script != SCRIPT_WAIT || gx < gy) continue;
                int px = x->job.priority, py = y->job.priority;
                if (ax < ay && px <= py) {
                    snprintf(res.why, sizeof(res.why), "I4: r%d (priority %d) admitted before r%d (priority %d) "
                             "but started after", a, px, b, py);
                    goto out;
                }
                if (px < py && ax < gy) {
                    snprintf(res.why, sizeof(res.why), "I4: r%d (priority %d) waited behind r%d (priority %d)",
                             a, px, b, py);
                    goto out;
                }
            }
    }
    res.ok = 1;
out:
    g_two_engine_runs += g_n_eng > 1;
    g_shape_runs[g_n_dev][g_n_grp]++;
    g_watchdog_runs += g_watchdog;
    for (int k = 0; k < g_n_eng; k++) g_preemptions += batch_core_preemptions(E[k].core);
    g_paged_runs += bo.kv_budget_tokens > 0;
    g_reserve_runs += reserve;
    g_fenced_runs += fake_core_fence_on;
    g_wait_fn_runs += fake_core_wait_fn;
    g_device_jobs += g_dev_submitted;
    for (int k = 0; k < g_n_eng; k++) {
        engine_shared_fini(&E[k]);
        batch_core_destroy(E[k].core);
    }
    return res;
}

/* A planted bug is for the sweep to catch, but for 13. */
#if !defined(DAVROS_DST_INJECT_BUG) || DAVROS_DST_INJECT_BUG == 13
#define WATCH_CASES_RUN 1
#define EXCL ENGINE_JOB_EXCLUSIVE
#define CORE ENGINE_JOB_BATCHED
#define SEC  (1000 * MS)
static const WatchCase WATCH_CASES[] = {
    /* what, kind, away, full, lost, flood, stage_ns, kill_ns, hang_ns */
    { "ended: an exclusive job, DONE unread", EXCL, AWAY_SUBMIT, 0, 0, 0, 0, 0, 0 },
    { "ended: a CPU step, DONE unread", CORE, AWAY_SUBMIT, 0, 0, 0, 0, 0, 0 },
    { "ended: a GPU stage, DONE unread", CORE, AWAY_SUBMIT, 0, 0, 0, MS, 0, 0 },
    { "ended: a GPU stage, the waiter's report unread", CORE, AWAY_FENCE, 0, 0, 0, MS, 0, 0 },
    { "ended: an exclusive job, DONE refused", EXCL, AWAY_SUBMIT, 1, 0, 0, 0, 0, 0 },
    { "ended: a CPU step, DONE refused", CORE, AWAY_SUBMIT, 1, 0, 0, 0, 0, 0 },
    { "ended: a GPU stage, DONE refused", CORE, AWAY_SUBMIT, 1, 0, 0, MS, 0, 0 },
    { "ended: a GPU stage, the waiter's report refused", CORE, AWAY_FENCE, 1, 0, 0, MS, 0, 0 },
    { "working: an exclusive job of 3 s", EXCL, AWAY_NO, 0, LOST_BUT_WORKING, 0, 0, 0, 0 },
    { "hung: an exclusive job", EXCL, AWAY_NO, 0, LOST, 0, 0, 0, SEC },
    { "hung: a CPU step", CORE, AWAY_NO, 0, LOST, 0, 0, 0, SEC },
    { "hung: a GPU stage", CORE, AWAY_NO, 0, 0, 0, 10 * SEC, 0, SEC },
    { "hung: an exclusive job, under traffic", EXCL, AWAY_NO, 0, LOST, 1, 0, 0, SEC },
    { "hung: a CPU step, under traffic", CORE, AWAY_NO, 0, LOST, 1, 0, 0, SEC },
    { "hung: a GPU stage, under traffic", CORE, AWAY_NO, 0, 0, 1, 10 * SEC, 0, SEC },
    /* A limit from when the engine read the DONE (adopt_submitted_step). */
    { "hung: a GPU stage, DONE read late", CORE, AWAY_SUBMIT, 0, 0, 0, 10 * SEC, 0,
      CASE_AWAY_NS + SEC },
    { "hung: a GPU stage, the engine killed in the first look", CORE, AWAY_NO, 0, 0, 0, 10 * SEC,
      1003 * MS, SEC },
};

/* Every case over WATCH_SEEDS seeds and three shapes. */
#define WATCH_SEEDS 4
static int watch_cases(uint64_t base) {
    static const char *const SHAPE[] = { "2x2", "3x2", "4x3" };
    const int n = (int)(sizeof(WATCH_CASES) / sizeof(WATCH_CASES[0]));
    for (int k = 0; k < n * 3 * WATCH_SEEDS; k++) {
        const WatchCase *w = g_case = &WATCH_CASES[k % n];
        const uint64_t seed = base + (uint64_t)(k / n / 3);
        g_case_submit = -1;
        g_case_fences = fake_core_fences;
        fake_core_fence_ns = w->stage_ns;
        g_shape_force = SHAPE[k / n % 3];
        RunResult a = run_one(seed);
        g_case = NULL;
        fake_core_fence_ns = 0;
        const int hangs = atomic_load(&g_hangs);
        const int64_t at = hangs ? g_hang_at - g_case_submit : 0;
        /* Two looks of 5 ms, and under traffic 64 messages read after each.
         * The time reported runs from the submit, or from the late read. */
        const int64_t slack = (w->flood ? 200 : 50) * MS;
        if (a.ok && g_case_submit >= 0 && hangs == (w->hang_ns > 0) && at >= w->hang_ns &&
            at <= w->hang_ns + slack &&
            (!hangs || (g_hang_ran_ns >= SEC && g_hang_ran_ns <= SEC + slack))) {
            g_shape_force = NULL;
            continue;
        }
        printf("FAIL watchdog case \"%s\" (seed 0x%llx, %s): %d hangs reported, the last %.3f s "
               "after the submit (said %.3f s); want %s%.3f s (%s)\n", w->what,
               (unsigned long long)seed, g_shape_force, hangs, (double)at / 1e9,
               hangs ? (double)g_hang_ran_ns / 1e9 : 0.0, w->hang_ns ? "one at " : "none, ",
               (double)w->hang_ns / 1e9,
               !a.ok ? a.why : g_case_submit < 0 ? "no such job ran" : "the run is ok");
        return -1;
    }
    printf("  watchdog cases: %d runs of %d cases\n", n * 3 * WATCH_SEEDS, n);
    return 0;
}
#endif

int main(int argc, char **argv) {
    int n = argc > 1 ? atoi(argv[1]) : 200;
    uint64_t base = argc > 2 ? strtoull(argv[2], NULL, 0) : 0xDA7505ULL;
    setvbuf(stdout, NULL, _IONBF, 0);
    /* The default sweep first replays the seeds that found engine bugs,
     * in the shapes that found them. */
    for (int k = 0; argc <= 2 && k < (int)(sizeof(REPLAYS) / sizeof(REPLAYS[0])); k++) {
        g_shape_force = REPLAYS[k].shape;
        RunResult a = run_one(REPLAYS[k].seed);
        g_shape_force = NULL;
        if (!a.ok) {
            printf("FAIL seed 0x%llx: %s\n  replay: %sDST_SHAPE=%s dst_engine 1 0x%llx\n",
                   (unsigned long long)REPLAYS[k].seed, a.why, g_link ? "DST_LINK=1 " : "",
                   REPLAYS[k].shape,
                   (unsigned long long)REPLAYS[k].seed);
            return 1;
        }
    }
    /* A replay must not depend on the seeds run before it in the process:
     * 0xb48152b0967f2953's run_par order differed on its replay when
     * 0x3ba36bca995538ff ran first, the run_par pool's virtual workers
     * keeping their state from one run to the next (row 5-208). */
    if (argc <= 2) {
        RunResult p = run_one(0x3ba36bca995538ffULL);
        RunResult a = run_one(0xb48152b0967f2953ULL), b = run_one(0xb48152b0967f2953ULL);
        if (!p.ok || !a.ok || !b.ok || a.fp != b.fp) {
            const char *why = "replay differs";
            if (!p.ok) why = p.why;
            else if (!a.ok) why = a.why;
            else if (!b.ok) why = b.why;
            printf("FAIL seed 0xb48152b0967f2953 after 0x3ba36bca995538ff: %s (fingerprint "
                   "%llx vs %llx)\n", why, (unsigned long long)a.fp, (unsigned long long)b.fp);
            return 1;
        }
    }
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
    printf("=== %d seeds passed (I1-I11 hold, replays identical), %d distinct schedules ===\n", n,
           distinct);
    printf("  device workers (cpu0, gpu0 threads): %lld jobs\n", g_device_jobs);
    printf("  GPU fence path: %d of %d runs fenced (%d by a module's wait, %lld slices not done), "
           "%lld stages in flight, %lld fence waiters killed\n",
           g_fenced_runs, n, g_wait_fn_runs, fake_core_wait_slices, fake_core_fences,
           g_waiter_kills);
    printf("  exclusive jobs: %lld run, %lld stopped by a cancel mid-run\n", g_excl_runs, g_excl_mid_stops);
    printf("  encoder jobs: %d runs, %lld groups of two or more, %lld riders\n", g_enc_runs,
           g_enc_groups, g_enc_riders);
    printf("  --engines 2: %d of %d runs\n", g_two_engine_runs, n);
    if (g_link_runs)
        printf("  engine link (DST_LINK=1): %d runs, %lld child processes killed, %lld engine "
               "restarts inside a child\n",
               g_link_runs, g_link_child_kills, g_link_engine_restarts);
    printf("  pipeline shapes (parts x groups):");
    for (int p = 2; p <= MAX_DEV; p++)
        for (int g = 2; g <= p; g++) printf(" %dx%d %d", p, g, g_shape_runs[p][g]);
    printf("\n");
    printf("  hang watchdog: %d of %d runs with step_timeout_s 1 and 300 ms exclusive pieces\n",
           g_watchdog_runs, n);
    printf("  paged KV: %d runs with a pool for 3 of 8 requests (%d with --admission reserve), "
           "%lld preemptions\n", g_paged_runs, g_reserve_runs, g_preemptions);
    printf("  checkpoint reads: %d runs, %lld jobs out for one and back, %lld waits for room\n",
           g_load_runs, fake_core_fetches, fake_core_read_waits);
    for (int k = 0; k < N_SITES; k++)
        printf("  buggify %-24s reached %d times, taken %d\n", SITES[k], g_site_reached[k], g_site_taken[k]);
#if defined(WATCH_CASES_RUN)
    if (argc <= 2 && !g_link && watch_cases(base) != 0) return 1;
#endif
    return 0;
}
