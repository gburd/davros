/*
 * tests/test_engine_restart.c — engine restart semantics (libxtc migration P3,
 * docs/design/libxtc-architecture.md §3.3(h)), 2026-11-10.
 *
 * The engine proc runs under a supervisor (TRANSIENT, as in the server) with
 * a fake exclusive runner on a real device worker, so no model is needed:
 *   - killed while a job runs: that job comes back REJECTED 503 (retryable),
 *     a queued job keeps its place and runs on the new engine, a new request
 *     is served, the restart counter moves, and the requests follow the
 *     restart (engine_wait_restart);
 *   - a contained fault inside the engine (SIGSEGV raised at the libxtc
 *     injection point "davros.engine.device_done"; the test installs the
 *     fault guard itself) restarts it the same way;
 *   - restart intensity: more crashes than the supervisor allows end the app
 *     (xtc_app_run returns without anyone stopping it);
 *   - a fault in one request proc unwinds only that proc; the engine and the
 *     other procs keep running;
 *   - hang watchdog: a device job longer than step_timeout_s calls on_hang
 *     once (the server's default exits the process), and /ready's flag is set;
 *     an exclusive job that reports progress (engine_job_progress, as
 *     generate_ex does after each forward pass) runs past step_timeout_s
 *     untouched, and one that stops reporting trips it about
 *     step_timeout_s after its last report;
 *   - 100 engine_calls from one long-lived proc, then the engine dies: no
 *     stale DOWN is left in that proc's mailbox (engine_call demonitors).
 */
#include "test_harness.h"
#include "engine/engine.h"
#include "runtime/xtc_rt.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_exec.h>
#include <xtc_inject.h>
#include <xtc_orc.h>
#include <xtc_proc.h>

#include <signal.h>
#include <stdio.h>
#if defined(_WIN32)
#include <windows.h>
#endif
#include <stdlib.h>
#include <string.h>

static EngineShared SH;
static xtc_app_t *APP;
static int g_restarts;   /* the last run's engine restarts (set after xtc_app_run) */

/* Engine restarts as the app's supervisor counts them (the engine is
 * child 0). */
static int restarts(void) {
    int n = -1;
    (void)xtc_sup_child_restarts(xtc_app_supervisor(APP), 0, &n);
    return n;
}

/* The engine's class, given by its child spec. The engine is the only
 * proc in it (the fake device has no fence waiter), so the class's run
 * count moves only when an engine incarnation runs in it. */
static xtc_exec_class_t g_cls;

typedef struct {
    EngineJob job;          /* first: EngineJob* == TestJob* */
    int       pieces;
    int       stop_after;
    int       report;       /* engine_job_progress after each piece */
    int       stall_at;     /* > 0: at this piece, sleep stall_ms without reporting */
    int       stall_ms;
    int       done;         /* 1 DONE, 2 REJECTED */
    int       started;
} TestJob;

/* Device thread: stop_after pieces, one every 2 ms, early stop on cancel.
 * Piece i is due 2 ms * i after the start and the thread sleeps only while
 * the next one is not due: a 2 ms sleep lasts a whole timer tick on Windows
 * (15.6 ms by default), and the hang test needs the job to take about
 * 2.2 s, as it does on Linux. */
static void fake_exclusive(EngineJob *job, void *ud) {
    (void)ud;
    TestJob *t = (TestJob *)job;
    job->stats.finish_reason = GEN_FINISH_LENGTH;
    int64_t t0 = xtc_clock_mono();
    for (int i = 0; i < t->stop_after; i++) {
        while (xtc_clock_mono() < t0 + (int64_t)i * 2000000LL) (void)xtc_thrd_sleep_ns(1000000LL);
        if (t->stall_at && i == t->stall_at) {
            (void)xtc_thrd_sleep_ns((int64_t)t->stall_ms * 1000000LL);
            t0 += (int64_t)t->stall_ms * 1000000LL;
        }
        if (engine_job_piece(job, "x ")) { job->stats.finish_reason = GEN_FINISH_CANCELLED; break; }
        job->stats.completion_tokens++;
        if (t->report) engine_job_progress(job);
    }
}

static void tj_init(TestJob *t, const char *id, int pieces) {
    memset(t, 0, sizeof(*t));
    t->job.kind = ENGINE_JOB_EXCLUSIVE;
    t->job.requester = xtc_self();
    snprintf(t->job.public_id, sizeof(t->job.public_id), "%s", id);
    gen_params_default(&t->job.gp);
    t->stop_after = pieces;
}

/* Admits t and monitors the engine, like the server's request procs. */
static xtc_pid_t admit(TestJob *t) {
    xtc_pid_t eng = xtc_atomic_pid_load(&SH.pid);
    uint64_t ref;
    (void)xtc_monitor(eng, &ref);
    (void)engine_admit(&SH, &t->job);
    return eng;
}

/* Handles one message for this driver; follows an engine restart like
 * chat_completion does. */
static void pump(xtc_pid_t *eng, int64_t timeout_ns) {
    void *msg = NULL;
    size_t sz = 0;
    if (xtc_recv(&msg, &sz, timeout_ns) != XTC_OK) return;
    xtc_down_info_t di = XTC_DOWN_INFO_INIT;
    if (xtc_down_info(msg, sz, &di) == XTC_OK) {
        if (xtc_pid_eq(di.pid, *eng)) *eng = engine_wait_restart(&SH, *eng, 5LL * 1000000000LL);
    } else if (sz >= sizeof(EngineJobMsg)) {
        uint8_t kind = ((uint8_t *)msg)[0];
        TestJob *t = (TestJob *)((EngineJobMsg *)msg)->job;
        if (kind == ENGINE_STARTED) t->started = 1;
        else if (kind == ENGINE_DONE) t->done = 1;
        else if (kind == ENGINE_REJECTED) t->done = 2;
    }
    xtc_free(msg);
}

static void wait_all(xtc_pid_t *eng, TestJob **ts, int n, int64_t budget_ms) {
    int64_t end = xtc_clock_mono() + budget_ms * 1000000LL;
    for (;;) {
        int all = 1;
        for (int i = 0; i < n; i++) if (!ts[i]->done) all = 0;
        if (all || xtc_clock_mono() > end) return;
        pump(eng, 20LL * 1000000LL);
    }
}

static void wait_started(xtc_pid_t *eng, TestJob *t) {
    for (int i = 0; i < 200 && !t->started; i++) pump(eng, 10LL * 1000000LL);
}

/* ── Kill the engine mid-job ─────────────────────────────────────────── */

typedef enum { CRASH_KILL, CRASH_FAULT } CrashHow;

/* A fault the guard contains. POSIX: SIGSEGV, as a bad load raises it.
 * Windows: the guard is a vectored exception handler, which sees hardware
 * exceptions, not CRT signals (raise() only runs a signal() handler), so
 * the fault is an access violation. */
static void fault_now(void) {
#if defined(_WIN32)
    RaiseException(EXCEPTION_ACCESS_VIOLATION, 0, 0, NULL);
#else
    raise(SIGSEGV);
#endif
}

static void segv_at_point(const char *name, void *user) {
    (void)name; (void)user;
    xtc_inject_detach("davros.engine.device_done");   /* fire once */
    fault_now();
}

static void restart_case(CrashHow how) {
    TestJob a, b, c;
    TestJob *all[3] = { &a, &b, &c };
    int restarts0 = restarts();
    SH.max_waiting = 4;

    tj_init(&a, "running", 2000);      /* ~4 s: still running when the engine dies */
    tj_init(&b, "queued", 3);
    xtc_pid_t eng = admit(&a);
    wait_started(&eng, &a);
    TEST_ASSERT(a.started, "first job started");
    (void)admit(&b);
    for (int i = 0; i < 10; i++) pump(&eng, 5LL * 1000000LL);   /* b is queued */

    xtc_pid_t old = eng;
    if (how == CRASH_KILL) {
        TEST_ASSERT(xtc_exit_pid(old, 99) == XTC_OK, "kill the engine");
    } else {
        /* The point fires on the next device completion; cancel the running
         * job by id so the device finishes soon and the engine faults. */
        TEST_ASSERT(xtc_inject_attach("davros.engine.device_done", segv_at_point, NULL) == XTC_OK,
                    "attach the fault");
        EngineCancelMsg m;
        memset(&m, 0, sizeof(m));
        m.kind = ENGINE_CANCEL;
        snprintf(m.public_id, sizeof(m.public_id), "running");
        (void)xtc_send(old, &m, sizeof(m));
    }
    wait_all(&eng, all, 2, 10000);
    TEST_ASSERT(!xtc_pid_is_none(eng) && !xtc_pid_eq(eng, old), "a new engine took over");
    xtc_pid_t named = XTC_PID_NONE;
    TEST_ASSERT(xtc_reg_get(SH.reg, "engine", &named) == XTC_OK && !xtc_pid_eq(named, old) &&
                xtc_pid_eq(named, xtc_atomic_pid_load(&SH.pid)),
                "\"engine\" in the app registry names the new engine, not the dead one");
    TEST_ASSERT_EQ(restarts(), restarts0 + 1, "restart counted once");
    uint64_t runs0 = xtc_exec_class_runs(g_cls);
    if (how == CRASH_KILL) {
        TEST_ASSERT(a.done == 2 && a.job.reject_status == 503 &&
                    strstr(a.job.reject_why, "retry") != NULL,
                    "the running job is handed back as 503 retryable");
    } else {
        /* The cancel may finish it before the fault fires: either answer is
         * a handed-back job, never a lost one. */
        TEST_ASSERT(a.done == 1 || (a.done == 2 && a.job.reject_status == 503),
                    "the running job is handed back (done or 503)");
    }
    TEST_ASSERT(b.done == 1 && b.job.stats.completion_tokens == 3,
                "the queued job kept its place and ran on the new engine");

    tj_init(&c, "after", 2);
    (void)admit(&c);
    wait_all(&eng, &all[2], 1, 5000);
    TEST_ASSERT(c.done == 1 && c.job.stats.completion_tokens == 2, "a new request is served");
    TEST_ASSERT(xtc_exec_class_runs(g_cls) > runs0, "the new engine runs in the class its spec gives");
    TEST_ASSERT(atomic_load(&SH.in_use) == 0 && atomic_load(&SH.waiting) == 0,
                "engine idle afterwards");
}

/* ── Hang watchdog ───────────────────────────────────────────────────── */

static atomic_int g_hangs;
static atomic_llong g_hang_ns;
static void count_hang(EngineShared *sh, int64_t ran_ns) {
    (void)sh;
    atomic_fetch_add(&g_hangs, 1);
    atomic_store(&g_hang_ns, ran_ns);
}

static void hang_test(void) {
    TestJob t;
    SH.step_timeout_s = 1;
    SH.on_hang = count_hang;
    atomic_store(&g_hangs, 0);
    tj_init(&t, "slow", 1100);          /* about 2.2 s on the device */
    xtc_pid_t eng = admit(&t);
    TestJob *one[1] = { &t };
    wait_all(&eng, one, 1, 10000);
    TEST_ASSERT(t.done == 1, "the slow job still finishes (the test hook does not exit)");
    TEST_ASSERT_EQ(atomic_load(&g_hangs), 1, "on_hang called once");
    long long ns = (long long)atomic_load(&g_hang_ns);
    TEST_ASSERT(ns >= 1000000000LL && ns < 1600000000LL, "called about step_timeout_s after submit");
    TEST_ASSERT(atomic_load(&SH.hung) == 1, "the engine reports itself hung (/ready answers 503)");
    SH.step_timeout_s = 0;
    SH.on_hang = NULL;
    atomic_store(&SH.hung, 0);
}

/* The watchdog's clock is the exclusive job's last progress report: a job
 * that reports after each piece runs 2.2 s against a 1 s limit untouched;
 * one that reports for 0.4 s and then sleeps 1.6 s without a report is
 * hung about 1 s after that report. */
static void hang_progress_test(void) {
    TestJob t;
    SH.step_timeout_s = 1;
    SH.on_hang = count_hang;
    atomic_store(&g_hangs, 0);
    tj_init(&t, "long", 1100);           /* about 2.2 s, a report every 2 ms */
    t.report = 1;
    xtc_pid_t eng = admit(&t);
    TestJob *one[1] = { &t };
    wait_all(&eng, one, 1, 10000);
    TEST_ASSERT(t.done == 1 && t.job.stats.completion_tokens == 1100,
                "the progressing job finishes");
    TEST_ASSERT_EQ(atomic_load(&g_hangs), 0, "a job that reports progress is not hung");
    TEST_ASSERT(atomic_load(&SH.hung) == 0, "and /ready stays up");

    tj_init(&t, "stalls", 300);           /* 0.4 s of reports, a 1.6 s stall, 0.2 s more */
    t.report = 1;
    t.stall_at = 200;
    t.stall_ms = 1600;
    eng = admit(&t);
    wait_all(&eng, one, 1, 10000);
    TEST_ASSERT(t.done == 1, "the stalled job still finishes (the test hook does not exit)");
    TEST_ASSERT_EQ(atomic_load(&g_hangs), 1, "a job that stops reporting trips the watchdog");
    long long ns = (long long)atomic_load(&g_hang_ns);
    TEST_ASSERT(ns >= 1000000000LL && ns < 1600000000LL,
                "about step_timeout_s after its last report");
    SH.step_timeout_s = 0;
    SH.on_hang = NULL;
    atomic_store(&SH.hung, 0);
}

static void kill_test(void) { restart_case(CRASH_KILL); }
static void fault_test(void) { restart_case(CRASH_FAULT); }

/* ── A fault in one request proc ─────────────────────────────────────── */

static atomic_int g_bystander_ran;

static void faulting_request(void *arg) {
    (void)arg;
    fault_now();                            /* contained: only this proc unwinds */
}

static void bystander(void *arg) {
    (void)arg;
    (void)xtc_proc_sleep(50LL * 1000000LL);
    atomic_store(&g_bystander_ran, 1);
}

static void request_fault_test(void) {
    xtc_pid_t fp, bp;
    uint64_t ref;
    atomic_store(&g_bystander_ran, 0);
    TEST_ASSERT(xtc_proc_spawn(xtc_app_loop(APP), bystander, NULL, NULL, &bp) == XTC_OK, "bystander");
    TEST_ASSERT(xtc_proc_spawn_monitor(xtc_app_loop(APP), faulting_request, NULL, NULL, &fp, &ref) == XTC_OK,
                "faulting proc");
    int down = 0, reason = 0;
    for (int i = 0; i < 100 && !down; i++) {
        void *msg = NULL;
        size_t sz = 0;
        if (xtc_recv(&msg, &sz, 20LL * 1000000LL) != XTC_OK) continue;
        xtc_down_info_t di = XTC_DOWN_INFO_INIT;
        if (xtc_down_info(msg, sz, &di) == XTC_OK && xtc_pid_eq(di.pid, fp)) {
            down = 1;
            reason = di.reason;
        }
        xtc_free(msg);
    }
    TEST_ASSERT(down && reason == SIGSEGV, "the faulting proc went DOWN with SIGSEGV");
    for (int i = 0; i < 100 && !atomic_load(&g_bystander_ran); i++) xtc_proc_sleep(5LL * 1000000LL);
    TEST_ASSERT(atomic_load(&g_bystander_ran), "another proc on the loop kept running");
    TestJob t;
    tj_init(&t, "still-serving", 2);
    xtc_pid_t eng = admit(&t);
    TestJob *one[1] = { &t };
    wait_all(&eng, one, 1, 5000);
    TEST_ASSERT(t.done == 1, "the engine still serves");
}

/* engine_call against an engine that dies before replying: the caller
 * monitors the engine, so the call fails at once instead of after its
 * timeout. The engine is suspended in a fault-injection point (a callback
 * that parks it) when the call arrives, then killed. */
static atomic_int g_call_rc = 99;
static atomic_llong g_call_ns;
static atomic_int g_hold;

static void hold_engine(const char *name, void *user) {
    (void)name; (void)user;
    while (atomic_load(&g_hold)) xtc_proc_sleep(1000000LL);   /* the engine parks here */
}

static void caller(void *arg) {
    (void)arg;
    int64_t t0 = xtc_clock_mono();
    int rc = engine_call(&SH, ENGINE_CLEAR_CACHES, NULL, 10LL * 1000 * 1000 * 1000);
    atomic_store(&g_call_ns, xtc_clock_mono() - t0);
    atomic_store(&g_call_rc, rc);
}

static void call_dies_test(void) {
    xtc_pid_t eng = xtc_atomic_pid_load(&SH.pid);
    TestJob t;
    tj_init(&t, "held", 1);
    atomic_store(&g_hold, 1);
    TEST_ASSERT(xtc_inject_attach("davros.engine.admit", hold_engine, NULL) == XTC_OK, "attach the hold");
    (void)admit(&t);                       /* the engine parks in davros.engine.admit */
    xtc_proc_sleep(50LL * 1000000LL);
    xtc_pid_t cp;
    TEST_ASSERT(xtc_proc_spawn(xtc_app_loop(APP), caller, NULL, NULL, &cp) == XTC_OK, "caller");
    xtc_proc_sleep(50LL * 1000000LL);      /* the call is in the held engine's mailbox */
    TEST_ASSERT(xtc_exit_pid(eng, 99) == XTC_OK, "kill the engine before it replies");
    for (int i = 0; i < 400 && atomic_load(&g_call_rc) == 99; i++) xtc_proc_sleep(5LL * 1000000LL);
    TEST_ASSERT(atomic_load(&g_call_rc) == -1, "engine_call fails when the engine dies");
    TEST_ASSERT(atomic_load(&g_call_ns) < 1000LL * 1000000LL,
                "and fails at once (the DOWN), not at its 10 s timeout");
    atomic_store(&g_hold, 0);
    (void)xtc_inject_detach("davros.engine.admit");
    TestJob *all[1] = { &t };
    wait_all(&eng, all, 1, 10000);
    TEST_ASSERT(t.done != 0, "the held job is answered by the restarted engine");
}

/* A forged DOWN: a peer sends the caller the bytes of a real DOWN, with
 * the ref of the caller's monitor on the engine, while the engine is held
 * before it replies. engine_call takes only the DOWN libxtc sent
 * (XTC_MSG_SYS), so the call goes on and gets the engine's reply. The
 * bytes come from a real DOWN: a proc the caller monitors exits. */
static atomic_int g_forge_rc = 99;
static void *g_down_bytes;
static size_t g_down_len;
static xtc_atomic_pid_t g_forge_caller;

static void quick_exit_proc(void *arg) { (void)arg; }

static void forging_caller(void *arg) {
    (void)arg;
    /* Step 1: a real DOWN's bytes, from a short-lived proc. */
    xtc_pid_t q;
    uint64_t qref;
    if (xtc_proc_spawn(xtc_app_loop(APP), quick_exit_proc, NULL, NULL, &q) == XTC_OK &&
        xtc_monitor(q, &qref) == XTC_OK) {
        void *m = NULL;
        size_t n = 0;
        if (xtc_recv(&m, &n, 2000000000LL) == XTC_OK) {
            g_down_bytes = malloc(n);
            if (g_down_bytes) { memcpy(g_down_bytes, m, n); g_down_len = n; }
            xtc_free(m);
        }
    }
    /* Step 2: the call; the forger sends the copy meanwhile. */
    xtc_atomic_pid_store(&g_forge_caller, xtc_self());
    atomic_store(&g_forge_rc, engine_call(&SH, ENGINE_CLEAR_CACHES, NULL, 10LL * 1000 * 1000 * 1000));
}

static void forged_down_test(void) {
    xtc_pid_t eng = xtc_atomic_pid_load(&SH.pid);
    TestJob t;
    tj_init(&t, "held-forge", 1);
    atomic_store(&g_hold, 1);
    TEST_ASSERT(xtc_inject_attach("davros.engine.admit", hold_engine, NULL) == XTC_OK, "attach the hold");
    (void)admit(&t);
    xtc_proc_sleep(50LL * 1000000LL);
    xtc_pid_t cp;
    TEST_ASSERT(xtc_proc_spawn(xtc_app_loop(APP), forging_caller, NULL, NULL, &cp) == XTC_OK, "caller");
    for (int i = 0; i < 400 && xtc_pid_is_none(xtc_atomic_pid_load(&g_forge_caller)); i++)
        xtc_proc_sleep(5LL * 1000000LL);
    xtc_proc_sleep(50LL * 1000000LL);      /* the call is in the held engine's mailbox */
    TEST_ASSERT(g_down_bytes != NULL, "a real DOWN was captured");
    /* Every ref the caller's monitor could have: the forged DOWN must match
     * any of them, so it is the flag, not the ref, that turns it away. */
    xtc_down_info_t di = XTC_DOWN_INFO_INIT;
    TEST_ASSERT(g_down_bytes && xtc_down_info(g_down_bytes, g_down_len, &di) == XTC_OK,
                "the copy decodes as a DOWN");
    /* libxtc's DOWN is packed: a kind byte, then the 64-bit monitor ref.
     * Monitor refs count up per process, so the caller's monitor on the
     * engine is within a few of the captured one: forge each of them. */
    uint64_t base_ref = 0;
    if (g_down_bytes && g_down_len >= 1 + sizeof(base_ref)) memcpy(&base_ref, (char *)g_down_bytes + 1, sizeof(base_ref));
    for (uint64_t k = 0; g_down_bytes && k < 64; k++) {
        uint64_t ref = base_ref + k;
        memcpy((char *)g_down_bytes + 1, &ref, sizeof(ref));
        (void)xtc_send(xtc_atomic_pid_load(&g_forge_caller), g_down_bytes, g_down_len);
    }
    xtc_proc_sleep(50LL * 1000000LL);
    atomic_store(&g_hold, 0);              /* the engine replies */
    (void)xtc_inject_detach("davros.engine.admit");
    for (int i = 0; i < 400 && atomic_load(&g_forge_rc) == 99; i++) xtc_proc_sleep(5LL * 1000000LL);
    /* 0: the engine's reply (it refuses to clear its caches while the held
     * job runs); -1 would be the call ended by a DOWN. */
    TEST_ASSERT(atomic_load(&g_forge_rc) == 0, "engine_call ignores a forged DOWN and gets the reply");
    TestJob *all[1] = { &t };
    wait_all(&eng, all, 1, 10000);
    free(g_down_bytes);
    g_down_bytes = NULL;
}

/* A long-lived proc (a router, say) makes 100 engine_calls, then the
 * engine is killed: each call's monitor ended with the call, so no DOWN of
 * that engine reaches the proc. Without the demonitor it holds 100. */
static atomic_int g_calls_ok = -1, g_stale_downs = -1;
static atomic_int g_router_go;

static void router(void *arg) {
    xtc_pid_t eng = *(xtc_pid_t *)arg;
    int ok = 0;
    for (int i = 0; i < 100; i++) ok += engine_call(&SH, ENGINE_CLEAR_CACHES, NULL, 5LL * 1000000000LL) == 1;
    atomic_store(&g_calls_ok, ok);
    while (!atomic_load(&g_router_go)) xtc_proc_sleep(1000000LL);   /* the driver kills the engine */
    xtc_proc_sleep(50LL * 1000000LL);
    int downs = 0;
    void *msg = NULL;
    size_t sz = 0;
    while (xtc_recv(&msg, &sz, 0) == XTC_OK) {
        xtc_down_info_t di = XTC_DOWN_INFO_INIT;
        if (xtc_down_info(msg, sz, &di) == XTC_OK && xtc_pid_eq(di.pid, eng)) downs++;
        xtc_free(msg);
    }
    atomic_store(&g_stale_downs, downs);
}

static void call_demonitor_test(void) {
    static xtc_pid_t eng;
    eng = xtc_atomic_pid_load(&SH.pid);
    xtc_pid_t rp;
    atomic_store(&g_router_go, 0);
    TEST_ASSERT(xtc_proc_spawn(xtc_app_loop(APP), router, &eng, NULL, &rp) == XTC_OK, "router");
    for (int i = 0; i < 2000 && atomic_load(&g_calls_ok) < 0; i++) xtc_proc_sleep(5LL * 1000000LL);
    TEST_ASSERT_EQ(atomic_load(&g_calls_ok), 100, "100 calls answered (idle engine: clear ok)");
    TEST_ASSERT(xtc_exit_pid(eng, 99) == XTC_OK, "kill the engine after the calls");
    atomic_store(&g_router_go, 1);
    for (int i = 0; i < 400 && atomic_load(&g_stale_downs) < 0; i++) xtc_proc_sleep(5LL * 1000000LL);
    TEST_ASSERT_EQ(atomic_load(&g_stale_downs), 0, "no stale DOWN of the engine in the caller's mailbox");
    xtc_pid_t next = engine_wait_restart(&SH, eng, 5LL * 1000000000LL);
    TEST_ASSERT(!xtc_pid_is_none(next), "the engine came back");
}

/* engine_wait_restart() with no successor: the whole timeout when nothing
 * says stop, and within a slice of EngineShared.shutdown being set (the
 * registry wakes a waiter only for a live holder of the name). */
static void set_shutdown_soon(void *arg) {
    (void)arg;
    xtc_proc_sleep(150LL * 1000000LL);
    atomic_store(&SH.shutdown, 1);
}

static void wait_shutdown_test(void) {
    xtc_pid_t eng = xtc_atomic_pid_load(&SH.pid), sp;
    int64_t t0 = xtc_clock_mono();
    xtc_pid_t p = engine_wait_restart(&SH, eng, 300LL * 1000000LL);
    long long ms = (long long)((xtc_clock_mono() - t0) / 1000000LL);
    TEST_ASSERT(xtc_pid_is_none(p) && ms >= 300 && ms < 1000,
                "no successor: the wait runs its whole timeout, then none");
    TEST_ASSERT(xtc_proc_spawn(xtc_app_loop(APP), set_shutdown_soon, NULL, NULL, &sp) == XTC_OK,
                "the proc that sets shutdown");
    t0 = xtc_clock_mono();
    p = engine_wait_restart(&SH, eng, 5LL * 1000000000LL);
    ms = (long long)((xtc_clock_mono() - t0) / 1000000LL);
    atomic_store(&SH.shutdown, 0);
    TEST_ASSERT(xtc_pid_is_none(p) && ms < 1000,
                "shutdown set during the wait: the waiter leaves within a second");
}

/* ── Harness ──────────────────────────────────────────────────────────── */

static int g_phase;

static void guard(void *arg) {
    (void)arg;
    (void)xtc_fault_guard_install();
}

static void driver(void *arg) {
    (void)arg;
    for (int i = 0; i < 200 && xtc_pid_is_none(xtc_atomic_pid_load(&SH.pid)); i++)
        xtc_proc_sleep(5LL * 1000000LL);
    if (g_phase == 0) {
        RUN_TEST(kill_test);
        RUN_TEST(fault_test);
        RUN_TEST(request_fault_test);
        RUN_TEST(hang_test);
        RUN_TEST(hang_progress_test);
        RUN_TEST(call_dies_test);
        RUN_TEST(forged_down_test);
        RUN_TEST(wait_shutdown_test);
        RUN_TEST(call_demonitor_test);
        xtc_app_stop(APP);
    } else {
        /* Intensity: kill the engine until the supervisor gives up. */
        for (int i = 0; i < 8; i++) {
            xtc_pid_t p = xtc_atomic_pid_load(&SH.pid);
            for (int k = 0; k < 200 && (xtc_pid_is_none(p)); k++) {
                xtc_proc_sleep(2LL * 1000000LL);
                p = xtc_atomic_pid_load(&SH.pid);
            }
            if (xtc_pid_is_none(p)) break;
            (void)xtc_exit_pid(p, 99);
            xtc_proc_sleep(20LL * 1000000LL);
        }
        /* The supervisor has exited; this driver is killed with it or
         * returns here. Nothing stops the app explicitly. */
    }
}

static int run_app(int max_restarts) {
    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    xtc_sup_opts_t so = XTC_SUP_OPTS_INIT;
    ao.no_tuning_check = 1;
    so.max_restarts = max_restarts;
    so.period_ns = 60LL * 1000000000LL;
    ao.sup = &so;
    xtc_child_spec_t kids[2] = { XTC_CHILD_SPEC_INIT, XTC_CHILD_SPEC_INIT };
    kids[0].name = kids[0].reg_name = "engine"; kids[0].fn = engine_main; kids[0].arg = &SH;
    kids[0].policy = XTC_RESTART_TRANSIENT; kids[0].mailbox_cap = 65536;
    kids[1].name = "driver"; kids[1].fn = driver; kids[1].arg = NULL;
    kids[1].policy = XTC_RESTART_TEMPORARY;
    TEST_ASSERT(xtc_app_create(&ao, &APP) == XTC_OK, "app");
    TEST_ASSERT(xtc_exec_class_create(xtc_app_loop(APP), 4, 1000000LL, &g_cls) == XTC_OK, "class");
    kids[0].sched_class = g_cls;
    /* This test installs the guard even under ASan (the server does not:
     * ASan needs SIGSEGV to report); it replaces ASan's handler here only. */
    xtc_pid_t gp;
    TEST_ASSERT(xtc_proc_spawn(xtc_app_loop(APP), guard, NULL, NULL, &gp) == XTC_OK, "guard");
    /* As the server: the supervisor names each engine incarnation "engine"
     * and drops a dead one's name. */
    SH.reg = xtc_app_registry(APP);
    TEST_ASSERT(xtc_app_start(APP, kids, 2) == XTC_OK, "start");
    device_worker_set_loop(SH.device[0], xtc_app_loop(APP));
    int rc = xtc_app_run(APP);
    g_restarts = restarts();
    device_worker_set_loop(SH.device[0], NULL);
    xtc_app_destroy(APP);
    APP = NULL;
    SH.reg = NULL;
    return rc;
}

static void setup(void) {
    memset(&SH, 0, sizeof(SH));
    SH.capacity = 1;
    SH.queue_timeout_s = 120;
    SH.run_exclusive = fake_exclusive;
    SH.device[0] = device_worker_start("test");
}

static void teardown(void) {
    device_worker_stop_join(SH.device[0]);
    engine_shared_fini(&SH);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== engine restart (libxtc P3) ===\n");
    davros_rt_init();

    setup();
    g_phase = 0;
    (void)run_app(5);
    teardown();

    setup();
    g_phase = 1;
    int64_t t0 = xtc_clock_mono();
    (void)run_app(3);
    int64_t ms = (xtc_clock_mono() - t0) / 1000000LL;
    TEST_ASSERT(g_restarts == 3, "max_restarts restarts; the refused one is not counted");
    TEST_ASSERT(ms < 10000, "the app ended on its own once the limit was passed");
    teardown();

    davros_rt_shutdown();
    TEST_SUMMARY();
}
