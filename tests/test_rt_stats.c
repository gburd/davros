/*
 * tests/test_rt_stats.c — internal latencies on libxtc xtc_stats
 * (runtime/rt_stats.h, 2026-11-12):
 *   - a proc's davros_blocking_run records the blocking-pool queue wait;
 *   - a device-worker job records the engine->device hand-off;
 *   - davros_stats_render prints each as a Prometheus histogram in seconds
 *     (cumulative _bucket{le}, _sum, _count, # HELP) through libxtc's
 *     xtc_metrics_write_prometheus, and appends nothing to a full buffer;
 *   - /debug/runtime's JSON (libxtc's tuning findings);
 *   - a device thread's app event and send carry its registered pseudo-pid;
 *   - /debug/trace?id= picks one request's events and steps from the tail.
 */
#include "test_harness.h"
#include "api/debug_endpoints.h"
#include "api/req_trace.h"
#include "engine/device_worker.h"
#include "runtime/rt_stats.h"
#include "runtime/tail_kinds.h"
#include "runtime/xtc_rt.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_proc.h>
#include <xtc_tail.h>
#include <xtc_trace.h>

#include <xtc_fs.h>
#include <xtc_dispatch.h>
#include <xtc_future.h>
#include <xtc_inject.h>
#include <xtc_loop.h>
#include <stdatomic.h>

#include <pthread.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

typedef struct { xtc_app_t *app; int rc, result, device_done; } St;

static int square(void *arg) {
    int v = *(int *)arg;
    return v * v;
}

static void nop_job(void *arg) { (void)arg; }

static void child(void *arg) {
    St *st = (St *)arg;
    int seven = 7;
    st->rc = davros_blocking_run(square, &seven, &st->result);
    DeviceWorker *dw = device_worker_start("t");
    device_worker_set_loop(dw, xtc_app_loop(st->app));
    if (dw && device_worker_submit(dw, nop_job, NULL, xtc_self(), 42) == 0) {
        void *m = NULL;
        size_t sz = 0;
        if (xtc_recv(&m, &sz, 5LL * 1000000000LL) == XTC_OK) {
            st->device_done = sz == sizeof(DeviceDone) && ((DeviceDone *)m)->tag == 42;
            xtc_free(m);
        }
    }
    for (int i = 0; i < 200 && !device_worker_idle(dw); i++) (void)xtc_proc_sleep(1000000LL);
    device_worker_set_loop(dw, NULL);
    device_worker_stop_join(dw);
    xtc_app_stop(st->app);
}

static void test_records_and_render(void) {
    TEST_ASSERT_EQ(davros_rt_init(), 0, "davros_rt_init creates the histograms");
    TEST_ASSERT(davros_stats.step && davros_stats.handoff && davros_stats.pool_wait, "handles");
    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    ao.no_tuning_check = 1;
    xtc_app_t *app = NULL;
    TEST_ASSERT_EQ(xtc_app_create(&ao, &app), XTC_OK, "app");
    if (!app) return;
    St st = { app, -1, 0, 0 };
    xtc_child_spec_t k = XTC_CHILD_SPEC_INIT;
    k.name = "child";
    k.fn = child;
    k.arg = &st;
    k.policy = XTC_RESTART_TEMPORARY;
    TEST_ASSERT_EQ(xtc_app_start(app, &k, 1), XTC_OK, "start");
    xtc_app_run(app);
    xtc_app_destroy(app);

    TEST_ASSERT(st.rc == XTC_OK && st.result == 49, "davros_blocking_run ran fn on the pool");
    TEST_ASSERT(st.device_done, "device worker answered");
    TEST_ASSERT_EQ(xtc_hist_count(davros_stats.pool_wait), 1, "pool wait recorded once");
    TEST_ASSERT_EQ(xtc_hist_count(davros_stats.handoff), 1, "hand-off recorded once");
    TEST_ASSERT_EQ(xtc_hist_count(davros_stats.step), 0, "no engine step ran");
    int r = 0, nine = 3;
    TEST_ASSERT(davros_blocking_run(square, &nine, &r) == XTC_OK && r == 9, "plain thread: inline");
    TEST_ASSERT_EQ(xtc_hist_count(davros_stats.pool_wait), 1, "inline call records nothing");
    xtc_hist_record_value(davros_stats.step, 0.0025);   /* seconds */
    xtc_hist_record_value(davros_stats.step, 0.003);

    char *buf = (char *)malloc(16384);
    size_t len = 0;
    buf[0] = '\0';
    TEST_ASSERT_EQ(davros_stats_render(buf, 16384, &len), 0, "render");
    /* le is inclusive: 2.5 ms counts in le="0.0025", 3 ms first in
     * le="0.005". The hand-off (ns) shows in seconds through its scale:
     * its bounds run from 1e-06 to 1.0. Which bucket the one hand-off fell
     * in is the host's doing (a new thread's first run: 3.56 s once, beside
     * other tests on Windows), so only its count is asked for. */
    const char *want[] = {
        "# HELP davros_step_seconds Seconds per batched engine step",
        "# TYPE davros_step_seconds histogram\n",
        "davros_step_seconds_bucket{le=\"0.001\"} 0\n",
        "davros_step_seconds_bucket{le=\"0.0025\"} 1\n",
        "davros_step_seconds_bucket{le=\"0.005\"} 2\n",
        "davros_step_seconds_bucket{le=\"+Inf\"} 2\n",
        "davros_step_seconds_sum 0.0055\n",
        "davros_step_seconds_count 2\n",
        "# TYPE davros_device_handoff_seconds histogram\n",
        "davros_device_handoff_seconds_bucket{le=\"1e-06\"} ",
        "davros_device_handoff_seconds_bucket{le=\"1.0\"} ",
        "davros_device_handoff_seconds_bucket{le=\"+Inf\"} 1\n",
        "davros_device_handoff_seconds_count 1\n",
        "# HELP davros_blocking_pool_wait_seconds ",
        "davros_blocking_pool_wait_seconds_count 1\n",
        /* vLLM's iteration-token bounds (vllm:iteration_tokens_total) */
        "\ndavros_iteration_tokens_bucket{le=\"1.0\"} 0\n",
        "\ndavros_iteration_tokens_bucket{le=\"8.0\"} 0\n",
        "\ndavros_iteration_tokens_bucket{le=\"16384.0\"} 0\n",
    };
    for (size_t i = 0; i < sizeof(want) / sizeof(want[0]); i++)
        if (!strstr(buf, want[i])) { printf("%s\nmissing: %s", buf, want[i]); TEST_ASSERT(0, "render content"); }
    TEST_ASSERT(strstr(buf, "_p50") == NULL && strstr(buf, "_samples_total") == NULL, "no quantile gauges");
    TEST_ASSERT_EQ(strlen(buf), len, "length matches");

    char small[200];
    len = 0;
    small[0] = '\0';
    TEST_ASSERT_EQ(davros_stats_render(small, sizeof(small), &len), -1, "full buffer reported");
    TEST_ASSERT(small[0] == '\0' && len == 0, "nothing appended");
    free(buf);
    davros_rt_shutdown();
    TEST_ASSERT(davros_stats.step == NULL, "shutdown frees the histograms");
    davros_stats_fini();   /* idempotent */
}

static void test_debug_runtime(void) {
    char *a = debug_runtime_json();
    char *b = debug_runtime_json();
    TEST_ASSERT(a && strncmp(a, "{\"tuning\":[", 11) == 0, "tuning array first");
    /* The release name, which is CalVer since 2026.11.23 (not the ABI level). */
    TEST_ASSERT(a && strstr(a, "\"checked\":true") && strstr(a, "\"libxtc\":\"") &&
                    strstr(a, xtc_version_string()), "fields");
    TEST_ASSERT(a && strstr(a, "\"findings\":["), "structured findings");
    TEST_ASSERT(a && (strstr(a, "\"count\":0") || strstr(a, "\"probe\":\"")), "a finding names its probe");
    /* The same host answers the same twice; findings, when present, are
     * the advisor's own lines without the "[tuning] " prefix. */
    TEST_ASSERT(a && b && strcmp(a, b) == 0, "repeatable");
    TEST_ASSERT(a && !strstr(a, "[tuning]"), "prefix stripped");
    printf("  %s\n", a ? a : "(null)");
    free(a);
    free(b);
}

/* Tail spill (xtc_tail_spill_dial9) into <state dir>/traces: nothing while
 * recording is off; a dial9 segment once on and the ring holds events. */
static void events_child(void *arg) {
    xtc_app_t *app = (xtc_app_t *)arg;
    for (int i = 0; i < 5; i++) (void)xtc_proc_sleep(1000000LL);   /* park/wake events */
    xtc_app_stop(app);
}

static void test_tail_spill(void) {
    char dir[256], traces[300], got[300];
    char name[64];
    snprintf(name, sizeof(name), "davros-spill-%d", (int)getpid());
    snprintf(dir, sizeof(dir), "%s", tn_test_tmp(name));
    setenv("DAVROS_STATE_DIR", dir, 1);
    snprintf(traces, sizeof(traces), "%s/traces", dir);
    TEST_ASSERT(debug_traces_dir(got, sizeof(got)) == 0 && strcmp(got, traces) == 0, "state dir from DAVROS_STATE_DIR");
    TEST_ASSERT_EQ(debug_tail_spill("test"), 0, "recording off: nothing written");
    unsetenv("XTC_TAIL_ENABLE");
    TEST_ASSERT_EQ(debug_tail_from_env(), 0, "XTC_TAIL_ENABLE unset: off");

    debug_tail_start();   /* as --debug-endpoints does */
    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    ao.no_tuning_check = 1;
    xtc_app_t *app = NULL;
    TEST_ASSERT_EQ(xtc_app_create(&ao, &app), XTC_OK, "app");
    if (!app) return;
    xtc_child_spec_t k = XTC_CHILD_SPEC_INIT;
    k.name = "events"; k.fn = events_child; k.arg = app; k.policy = XTC_RESTART_TEMPORARY;
    TEST_ASSERT_EQ(xtc_app_start(app, &k, 1), XTC_OK, "start");
    (void)xtc_app_run(app);
    xtc_app_destroy(app);

    TEST_ASSERT(xtc_tail_count() > 0, "the ring has events");
    TEST_ASSERT_EQ(debug_tail_spill("test"), 1, "spilled");
    xtc_fs_dir_t *d = NULL;
    int files = 0;
    const char *e = NULL;
    char path[600] = "";
    if (xtc_fs_dir_open(traces, &d) == XTC_OK) {
        while (xtc_fs_dir_next(d, &e) == XTC_OK && e)
            if (strncmp(e, "xtc-tail-", 9) == 0) {
                files++;
                snprintf(path, sizeof(path), "%s/%s", traces, e);
            }
        xtc_fs_dir_close(d);
    }
    TEST_ASSERT_EQ(files, 1, "one dial9 segment in <state dir>/traces");
    FILE *f = path[0] ? fopen(path, "rb") : NULL;
    char magic[4] = { 0 };
    if (f) { if (fread(magic, 1, 4, f) != 4) magic[0] = 0; fclose(f); }
    TEST_ASSERT(memcmp(magic, "TRC", 3) == 0, "dial9 magic");
    xtc_tail_disable();
    (void)xtc_trace_enable(0);
    (void)xtc_trace_causal_enable(0);
    if (path[0]) remove(path);
    rmdir(traces);
    rmdir(dir);
    unsetenv("DAVROS_STATE_DIR");
}

/* The request window: with DAVROS_POOL_WINDOW=2, eight procs that each
 * hold the pool for 50 ms run at most two at a time, all eight complete,
 * and every credit comes back, including the one a proc held when it was
 * killed in its call (xtc_bracket releases it on the unwind). */
static atomic_int g_running, g_max_running, g_done;

static int hold_50ms(void *arg) {
    (void)arg;
    int now = atomic_fetch_add(&g_running, 1) + 1;
    int m = atomic_load(&g_max_running);
    while (now > m && !atomic_compare_exchange_weak(&g_max_running, &m, now)) {}
    struct timespec ts = { 0, 50L * 1000000L };
    nanosleep(&ts, NULL);
    atomic_fetch_sub(&g_running, 1);
    return 0;
}

static void window_user(void *arg) {
    (void)arg;
    int r = 0;
    if (davros_blocking_run(hold_50ms, NULL, &r) == XTC_OK) atomic_fetch_add(&g_done, 1);
}

typedef struct { xtc_app_t *app; unsigned peak, after, window; int killed_ok; } Win;

static void window_driver(void *arg) {
    Win *w = (Win *)arg;
    xtc_loop_t *loop = xtc_app_loop(w->app);
    xtc_pid_t p, victim = XTC_PID_NONE;
    for (int i = 0; i < 8; i++) (void)xtc_proc_spawn(loop, window_user, NULL, NULL, &p);
    for (int i = 0; i < 400 && atomic_load(&g_done) < 8; i++) (void)xtc_proc_sleep(5LL * 1000000LL);
    unsigned now;
    davros_pool_credit(&now, &w->peak, &w->window);
    /* A proc killed while it waits on the pool: the kill is held until the
     * call returns, then the bracket's release runs on the unwind. */
    (void)xtc_proc_spawn(loop, window_user, NULL, NULL, &victim);
    (void)xtc_proc_sleep(10LL * 1000000LL);
    w->killed_ok = xtc_exit_pid(victim, 9) == XTC_OK;
    /* The bound only ends a run whose credit never comes back: on a busy
     * host the 50 ms call can take far longer. */
    for (int i = 0; i < 2000; i++) {
        (void)xtc_proc_sleep(5LL * 1000000LL);
        davros_pool_credit(&w->after, &w->peak, &w->window);
        if (w->after == 0) break;
    }
    xtc_app_stop(w->app);
}

static void test_pool_window(void) {
    setenv("DAVROS_POOL_WINDOW", "2", 1);
    TEST_ASSERT_EQ(davros_rt_init(), 0, "init with a window of 2");
    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    ao.no_tuning_check = 1;
    Win w = { 0 };
    TEST_ASSERT_EQ(xtc_app_create(&ao, &w.app), XTC_OK, "app");
    xtc_child_spec_t k = XTC_CHILD_SPEC_INIT;
    k.name = "driver"; k.fn = window_driver; k.arg = &w; k.policy = XTC_RESTART_TEMPORARY;
    TEST_ASSERT_EQ(xtc_app_start(w.app, &k, 1), XTC_OK, "start");
    (void)xtc_app_run(w.app);
    xtc_app_destroy(w.app);
    TEST_ASSERT_EQ(atomic_load(&g_done), 8, "all eight calls ran");
    TEST_ASSERT(atomic_load(&g_max_running) <= 2, "never more than the window on the pool at once");
    TEST_ASSERT_EQ(w.window, 2, "window size");
    TEST_ASSERT_EQ(w.peak, 2, "peak in flight is the window");
    TEST_ASSERT(w.killed_ok, "killed a proc during its call");
    TEST_ASSERT_EQ(w.after, 0, "every credit came back, the killed proc's too");
    davros_rt_shutdown();
    unsetenv("DAVROS_POOL_WINDOW");
}

/* Device threads in libxtc's traces (report 03): a device job's own
 * xtc_tail_app event and xtc_send carry the thread's registered pseudo-pid
 * (xtc_thread_register at its first job), and the tail records the
 * thread's name. The job here sends its owner a message from the device
 * thread, as an exclusive job's pieces do. */
static xtc_pid_t g_owner;
static void app_event_job(void *arg) {
    (void)arg;
    (void)xtc_tail_app(7, 3);
    (void)xtc_send(g_owner, "piece", 5);
}

typedef struct { xtc_app_t *app; int done, piece; } Ev;

static void device_events_child(void *arg) {
    Ev *ev = (Ev *)arg;
    g_owner = xtc_self();
    DeviceWorker *dw = device_worker_start("cpu7");
    device_worker_set_loop(dw, xtc_app_loop(ev->app));
    if (dw && device_worker_submit(dw, app_event_job, NULL, xtc_self(), 9) == 0) {
        for (int i = 0; i < 2; i++) {
            void *m = NULL;
            size_t sz = 0;
            if (xtc_recv(&m, &sz, 5LL * 1000000000LL) != XTC_OK) break;
            if (sz == 5 && memcmp(m, "piece", 5) == 0) ev->piece = 1;
            if (sz == sizeof(DeviceDone) && ((DeviceDone *)m)->tag == 9) ev->done = 1;
            xtc_free(m);
        }
    }
    for (int i = 0; i < 200 && !device_worker_idle(dw); i++) (void)xtc_proc_sleep(1000000LL);
    device_worker_set_loop(dw, NULL);
    device_worker_stop_join(dw);
    xtc_app_stop(ev->app);
}

typedef struct { xtc_pid_t app_pid, spawn_pid; int apps; } TailScan;

static int scan_tail(const xtc_tail_rec_t *r, void *user) {
    TailScan *t = (TailScan *)user;
    if (r->source == XTC_TAIL_APP && r->kind == 7 && r->detail == 3) { t->apps++; t->app_pid = r->pid; }
    if (r->source == XTC_TAIL_SCHED && r->kind == XTC_TAIL_SPAWN && r->pid.loop_id == XTC_LOOP_FOREIGN)
        t->spawn_pid = r->pid;
    return 0;
}

typedef struct { xtc_pid_t owner, sender; } TraceScan;

static int scan_trace(const xtc_trace_rec_t *r, void *user) {
    TraceScan *t = (TraceScan *)user;
    if (r->kind == XTC_TRACE_RECV && xtc_pid_eq(r->self, t->owner) && r->detail == 5) t->sender = r->peer;
    return 0;
}

/* A davros_rt_thread_create_stack() thread has the stack it asked for: this
 * one asks for 24 MiB and uses 20, more than a default thread has (Linux
 * gives the most, 8 MiB unless the stack limit was raised), so a create
 * that drops the size faults here. Windows gives every thread the
 * executable's reserve, whatever is asked. */
#if !defined(_WIN32)
#define STACK_ASK_BYTES  (24u * 1024u * 1024u)
#define STACK_USE_BYTES  (20u * 1024u * 1024u)
static void *stack_probe(void *arg) {
    volatile char buf[STACK_USE_BYTES];
    for (size_t i = 0; i < sizeof(buf); i += 4096) buf[i] = (char)i;
    *(int *)arg = 1;
    return NULL;
}

static void test_thread_stack_size(void) {
    pthread_t th;
    int used = 0;
    int rc = davros_rt_thread_create_stack(&th, STACK_ASK_BYTES, stack_probe, &used);
    TEST_ASSERT_EQ(rc, 0, "a thread with 24 MiB of stack starts");
    if (rc == 0) (void)pthread_join(th, NULL);
    TEST_ASSERT(used, "it used 20 MiB of its stack");
}
#endif

static void test_device_thread_identity(void) {
    TEST_ASSERT_EQ(davros_rt_init(), 0, "init");
    (void)xtc_tail_reset();
    (void)xtc_trace_reset();
    (void)xtc_tail_enable(XTC_TAIL_SCHED | XTC_TAIL_MSG | XTC_TAIL_APP);
    (void)xtc_trace_enable(1);
    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    ao.no_tuning_check = 1;
    Ev ev = { NULL, 0, 0 };
    TEST_ASSERT_EQ(xtc_app_create(&ao, &ev.app), XTC_OK, "app");
    if (!ev.app) return;
    xtc_child_spec_t k = XTC_CHILD_SPEC_INIT;
    k.name = "owner"; k.fn = device_events_child; k.arg = &ev; k.policy = XTC_RESTART_TEMPORARY;
    TEST_ASSERT_EQ(xtc_app_start(ev.app, &k, 1), XTC_OK, "start");
    (void)xtc_app_run(ev.app);
    xtc_app_destroy(ev.app);
    TEST_ASSERT(ev.done && ev.piece, "the job's message and its DONE arrived");

    TailScan ts = { XTC_PID_NONE, XTC_PID_NONE, 0 };
    (void)xtc_tail_read(scan_tail, &ts);
    TraceScan tr = { g_owner, XTC_PID_NONE };
    (void)xtc_trace_dump(scan_trace, &tr);
    TEST_ASSERT_EQ(ts.apps, 1, "one app event from the device job");
    TEST_ASSERT(ts.app_pid.loop_id == XTC_LOOP_FOREIGN, "the app event carries the thread's pseudo-pid");
    TEST_ASSERT(xtc_pid_eq(ts.spawn_pid, ts.app_pid), "the tail's SPAWN of that pid names the thread");
    TEST_ASSERT(xtc_pid_eq(tr.sender, ts.app_pid), "xtc_trace names the device thread as the sender");
    xtc_tail_disable();
    (void)xtc_trace_enable(0);
    davros_rt_shutdown();
}

/* stop_join while the last completion fiber has not run: its loop is not
 * running, so the 5 s wait for the fiber's future runs out, and the worker
 * must stay allocated for the fiber, which runs once the loop does. A run-out
 * read as a completion frees the worker under the fiber, which then writes
 * freed memory (an ASan report): libxtc 3.0's XTC_E_TIMEDOUT tested against
 * 2.x's XTC_E_AGAIN did that. */
static DeviceWorker *g_kept;   /* the worker stop_join keeps: reachable, for LSan */
static atomic_int g_dispatched;

static void job_completed(const char *name, void *user) {
    (void)name; (void)user;
    atomic_store(&g_dispatched, 1);
}

static int stop_loop(void *arg) { return xtc_loop_stop((xtc_loop_t *)arg); }

static void test_stop_join_keeps_a_live_fiber(void) {
    TEST_ASSERT_EQ(davros_rt_init(), 0, "init");
    xtc_loop_t *loop = NULL;
    TEST_ASSERT_EQ(xtc_loop_create(&loop), XTC_OK, "loop");
    DeviceWorker *dw = loop ? device_worker_start("stuck") : NULL;
    TEST_ASSERT(dw != NULL, "worker");
    if (!dw) { if (loop) xtc_loop_destroy(loop); return; }
    TEST_ASSERT_EQ(xtc_inject_attach("davros.device.completed", job_completed, NULL), XTC_OK,
                   "attach");
    device_worker_set_loop(dw, loop);
    TEST_ASSERT_EQ(device_worker_submit(dw, nop_job, NULL, XTC_PID_NONE, 7), 0, "submit");
    for (int i = 0; i < 5000 && !atomic_load(&g_dispatched); i++)
        (void)xtc_thrd_sleep_ns(1000000LL);
    TEST_ASSERT(atomic_load(&g_dispatched), "the completion went to the loop");
    (void)xtc_inject_detach("davros.device.completed");

    /* The fiber is queued on the idle loop: stop_join gives up on it and
     * keeps the worker. Then the loop runs the fiber, and a second one that
     * stops the loop. */
    device_worker_stop_join(dw);
    g_kept = dw;
    xtc_future_t *stopped = NULL;
    TEST_ASSERT_EQ(xtc_dispatch(loop, stop_loop, loop, &stopped, NULL), XTC_OK, "stopper");
    (void)xtc_loop_run(loop);
    if (stopped) (void)xtc_future_wait(stopped, NULL, 1000000000LL);
    TEST_ASSERT(device_worker_idle(g_kept), "the late fiber finished on the kept worker");
    xtc_loop_destroy(loop);
    davros_rt_shutdown();
}

/* /debug/trace?id=: a request's events are its proc's, from its
 * DV_TAIL_REQUEST to its DV_TAIL_END (or the proc's next request); device
 * steps count only while one of its choices runs; another proc's events and
 * an unknown id stay out. The "procs" are two registered plain threads. */
static void *other_request(void *arg) {
    (void)arg;
    (void)xtc_thread_register("other", NULL);
    (void)xtc_tail_app(DV_TAIL_REQUEST, req_trace_key("cmpl-b"));
    (void)xtc_tail_app(DV_TAIL_ADMIT, 0);
    (void)xtc_tail_app(DV_TAIL_PIECES, 77);
    return NULL;
}

static int count_of(const char *s, const char *what) {
    int n = 0;
    for (const char *p = s; (p = strstr(p, what)) != NULL; p += strlen(what)) n++;
    return n;
}

static void test_request_trace(void) {
    (void)xtc_tail_reset();
    unsetenv("XTC_TAIL_ENABLE");
    debug_trace_requests_start();   /* as --trace-requests does */
    TEST_ASSERT(xtc_thread_register("main", NULL) == XTC_OK, "register");
    (void)xtc_tail_app(DV_TAIL_REQUEST, req_trace_key("cmpl-a"));
    (void)xtc_tail_app(DV_TAIL_ADMIT, 0);
    (void)xtc_tail_app(DV_TAIL_STEP, 7);      /* before it runs: not its step */
    (void)xtc_tail_app(DV_TAIL_STARTED, 0);
    (void)xtc_tail_app(DV_TAIL_STEP, 3);
    pthread_t t;
    TEST_ASSERT(pthread_create(&t, NULL, other_request, NULL) == 0, "thread");
    pthread_join(t, NULL);
    (void)xtc_tail_app(DV_TAIL_PIECES, 9);
    (void)xtc_tail_app(DV_TAIL_STEP, 2);
    (void)xtc_tail_app(DV_TAIL_DONE, 0);
    (void)xtc_tail_app(DV_TAIL_STEP, 5);      /* after its choice is back: not its step */
    (void)xtc_tail_app(DV_TAIL_END, 200);
    /* The same proc's next request on a kept-alive connection, never ended. */
    (void)xtc_tail_app(DV_TAIL_REQUEST, req_trace_key("cmpl-c"));
    (void)xtc_tail_app(DV_TAIL_ADMIT, 0);
    (void)xtc_tail_app(DV_TAIL_REQUEST, req_trace_key("cmpl-d"));

    int found = 0;
    char *a = debug_request_trace_json("cmpl-a", &found);
    TEST_ASSERT(found && a, "cmpl-a found");
    TEST_ASSERT(a && strstr(a, "\"complete\":true,\"status\":200,"), "cmpl-a ended with 200");
    TEST_ASSERT(a && count_of(a, "\"kind\":") == 6, "its six events, none of the other thread's");
    TEST_ASSERT(a && !strstr(a, "\"detail\":77"), "no event of the other request");
    TEST_ASSERT(a && strstr(a, "\"steps\":{\"count\":2,\"rows\":5,"), "the two steps it ran in");
    char *b = debug_request_trace_json("cmpl-b", &found);
    TEST_ASSERT(found && b && strstr(b, "\"complete\":false,\"status\":null,"), "cmpl-b open");
    TEST_ASSERT(b && count_of(b, "\"kind\":") == 3 && strstr(b, "\"count\":0,"),
                "cmpl-b: 3 events, no step");
    char *c = debug_request_trace_json("cmpl-c", &found);
    TEST_ASSERT(found && c && count_of(c, "\"kind\":") == 2 && strstr(c, "\"complete\":false"),
                "cmpl-c ends at the proc's next request");
    char *x = debug_request_trace_json("cmpl-x", &found);
    TEST_ASSERT(!found && x && strstr(x, "{\"id\":\"cmpl-x\",\"overwritten\":"),
                "unknown id: not found");
    free(a);
    free(b);
    free(c);
    free(x);
    /* --engines 2 (review finding 2): each engine's batch core tags its
     * steps with its trace id, and a request started on core 1 counts
     * core 1's steps only, not core 2's that ran meanwhile. */
    (void)xtc_tail_reset();
    (void)xtc_tail_app(DV_TAIL_REQUEST, req_trace_key("cmpl-e1"));
    (void)xtc_tail_app(DV_TAIL_ADMIT, 0);
    (void)xtc_tail_app(DV_TAIL_STARTED, 1);
    (void)xtc_tail_app(DV_TAIL_STEP, DV_TAIL_STEP_DETAIL(4, 1));
    (void)xtc_tail_app(DV_TAIL_STEP, DV_TAIL_STEP_DETAIL(6, 2));   /* engine 2's step */
    (void)xtc_tail_app(DV_TAIL_STEP, DV_TAIL_STEP_DETAIL(1, 1));
    (void)xtc_tail_app(DV_TAIL_DONE, 0);
    (void)xtc_tail_app(DV_TAIL_END, 200);
    char *e = debug_request_trace_json("cmpl-e1", &found);
    TEST_ASSERT(found && e && strstr(e, "\"steps\":{\"count\":2,\"rows\":5,"),
                "--engines 2: only its own engine's two steps (5 rows)");
    TEST_ASSERT(e && count_of(e, "\"rows\":6") == 0, "not the other engine's step");
    free(e);
    xtc_tail_disable();
    (void)xtc_trace_enable(0);
}

int main(void) {
    printf("=== libxtc stats (runtime/rt_stats) ===\n");
    RUN_TEST(test_records_and_render);
    RUN_TEST(test_pool_window);
    RUN_TEST(test_debug_runtime);
    RUN_TEST(test_tail_spill);
#if !defined(_WIN32)
    RUN_TEST(test_thread_stack_size);
#endif
    RUN_TEST(test_device_thread_identity);
    RUN_TEST(test_stop_join_keeps_a_live_fiber);
    RUN_TEST(test_request_trace);
    TEST_SUMMARY();
}
