/*
 * tests/test_update_svr.c — the server's update checker as an xtc_svr that
 * is itself a supervised child (update/update_svr.h; xtc_svr_child_main in a
 * "services" subtree, as the server runs it), 2026-11-12.
 *
 * With a fetcher stub that sleeps 2 s (update_set_fetcher):
 *   - the first GET starts a check and answers at once (checking = true);
 *   - a concurrent GET while the check runs also answers within 100 ms, from
 *     the server's copy (the fetch is on the blocking pool, not the server);
 *   - the result lands; "check now" is rate-limited (no second fetch);
 *   - the periodic timer ticks (tick_ns override) and starts a check when
 *     the answer went stale;
 *   - killing the server: the subtree starts a new one, which answers with
 *     the old state, named "update" again;
 *   - killing it 6 times in a row (more than the root's 5 restarts a minute):
 *     the subtree's own budget absorbs them, the root supervisor counts no
 *     restart, and the server keeps answering;
 *   - four more kills, past the subtree's 10: the subtree stops (TEMPORARY,
 *     the root does not restart it), GET fails, and the app runs on;
 *   - the app drains: every child that is left leaves.
 */
#include "test_harness.h"
#include "runtime/xtc_rt.h"
#include "update/update_check.h"
#include "update/update_svr.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_orc.h>
#include <xtc_proc.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

static const char *RELEASES =
    "[{\"tag_name\":\"v0.2.0\",\"draft\":false,\"prerelease\":false,"
    "\"html_url\":\"https://codeberg.org/o/r/releases/tag/v0.2.0\"}]";

static atomic_int g_fetches;
static atomic_int g_sleep_ms;

static int slow_fetch(const char *url, int timeout_s, const char *ua, char **body) {
    (void)url; (void)timeout_s; (void)ua;
    atomic_fetch_add(&g_fetches, 1);
    int ms = atomic_load(&g_sleep_ms);
    struct timespec ts = { ms / 1000, (long)(ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);   /* on a blocking-pool thread */
    *body = strdup(RELEASES);
    return *body ? 0 : -1;
}

static UpdateSvr U;
static xtc_app_t *APP;
static char g_dir[256];

static atomic_int g_driver_done;

/* The "update" server's pid as the subtree names it, waiting for a new
 * incarnation other than `old`. */
static xtc_pid_t server_pid(xtc_pid_t old) {
    xtc_pid_t p = XTC_PID_NONE;
    (void)xtc_reg_whereis_wait(xtc_app_registry(APP), "update", old, 3LL * 1000000000LL, &p);
    return p;
}

static int root_restarts(void) {
    int n = -1;
    (void)xtc_sup_child_restarts(xtc_app_supervisor(APP), 0, &n);
    return n;
}

static int64_t ms_since(int64_t t0) { return (xtc_clock_mono() - t0) / 1000000LL; }

static int get(int force, UpdateInfo *ui, int *checking, int64_t *took_ms) {
    UpdateOptions uo;
    int64_t t0 = xtc_clock_mono();
    int rc = update_svr_get(&U, force, 3LL * 1000000000LL, ui, &uo, checking);
    if (took_ms) *took_ms = ms_since(t0);
    return rc;
}

typedef struct { int done; int rc; int checking; int64_t took_ms; } Side;

static void side_get(void *arg) {   /* a second request proc */
    Side *s = (Side *)arg;
    UpdateInfo ui;
    s->rc = get(0, &ui, &s->checking, &s->took_ms);
    s->done = 1;
}

static void driver(void *arg) {
    (void)arg;
    UpdateInfo ui;
    int checking = 0;
    int64_t took = 0;

    /* The server's continuation started the first check (stale cache). */
    TEST_ASSERT_EQ(get(0, &ui, &checking, &took), 0, "first GET answered");
    TEST_ASSERT(checking, "a check is running");
    TEST_ASSERT(took < 100, "first GET did not wait for the 2 s fetch");
    TEST_ASSERT_EQ(ui.status, UPDATE_STATUS_UNKNOWN, "no answer yet");

    Side s = { 0, -1, 0, 0 };
    xtc_pid_t sp;
    TEST_ASSERT(xtc_proc_spawn(xtc_app_loop(APP), side_get, &s, NULL, &sp) == XTC_OK, "side proc");
    for (int i = 0; i < 200 && !s.done; i++) (void)xtc_proc_sleep(5LL * 1000000LL);
    TEST_ASSERT(s.done && s.rc == 0 && s.checking, "concurrent GET answered while the check runs");
    TEST_ASSERT(s.took_ms < 100, "concurrent GET answered from the server's copy, without waiting");

    /* The bound only ends a run whose result never lands: on a busy host it
     * can land seconds after the stub's 2 s. */
    int64_t t0 = xtc_clock_mono();
    do {
        (void)xtc_proc_sleep(50LL * 1000000LL);
        (void)get(0, &ui, &checking, NULL);
    } while (checking && ms_since(t0) < 60000);
    TEST_ASSERT(!checking && ui.status == UPDATE_STATUS_AVAILABLE, "result landed: update available");
    TEST_ASSERT(strcmp(ui.latest, "v0.2.0") == 0, "latest tag");
    TEST_ASSERT_EQ(atomic_load(&g_fetches), 1, "one fetch");

    (void)get(1, &ui, &checking, NULL);
    TEST_ASSERT(!checking && atomic_load(&g_fetches) == 1, "check now within force_min_interval_s: refused");

    /* Timer: with the answer older than the interval, the next tick checks. */
    atomic_store(&g_sleep_ms, 10);
    U.opts.interval_hours = 1;
    U.info.checked_at -= 2 * 3600;   /* server state: same loop thread, between its callbacks */
    (void)unlink(U.opts.cache_path); /* else update_check() answers from the fresh cache file */
    int ticks0 = U.ticks, checks0 = U.checks;
    t0 = xtc_clock_mono();
    while (atomic_load(&g_fetches) < 2 && ms_since(t0) < 3000) (void)xtc_proc_sleep(20LL * 1000000LL);
    TEST_ASSERT(U.ticks > ticks0, "the periodic timer ticked");
    TEST_ASSERT(U.checks > checks0, "a tick started a check");
    TEST_ASSERT_EQ(atomic_load(&g_fetches), 2, "a tick re-checked the stale answer");

    /* Crash the server: the subtree starts a new one on the same state. */
    xtc_pid_t old = server_pid(XTC_PID_NONE);
    TEST_ASSERT(xtc_exit_pid(old, 9) == XTC_OK, "kill the server");
    xtc_pid_t now = server_pid(old);
    TEST_ASSERT(!xtc_pid_is_none(now) && !xtc_pid_eq(now, old), "a new server is up, named \"update\"");
    TEST_ASSERT_EQ(get(0, &ui, &checking, &took), 0, "the new server answers");
    TEST_ASSERT(ui.status == UPDATE_STATUS_AVAILABLE && strcmp(ui.latest, "v0.2.0") == 0,
                "state survived the restart");

    /* A crash loop: six kills, each as soon as the new server is up. */
    int killed = 0;
    for (int k = 0; k < 6; k++) {
        old = server_pid(XTC_PID_NONE);
        if (xtc_pid_is_none(old) || xtc_exit_pid(old, 9) != XTC_OK) break;
        killed++;
        if (xtc_pid_is_none(server_pid(old))) break;
    }
    TEST_ASSERT_EQ(killed, 6, "the server was killed 6 times in a row");
    TEST_ASSERT_EQ(root_restarts(), 0, "the subtree spent its own budget: the root restarted nothing");
    TEST_ASSERT_EQ(get(0, &ui, &checking, &took), 0, "the server answers after the crash loop");

    /* Past the subtree's budget (7 restarts so far, 10 a minute). */
    for (int k = 0; k < 4; k++) {
        old = server_pid(XTC_PID_NONE);
        if (xtc_pid_is_none(old) || xtc_exit_pid(old, 9) != XTC_OK) break;
        (void)xtc_reg_whereis_wait(xtc_app_registry(APP), "update", old, 500LL * 1000000LL, &now);
    }
    TEST_ASSERT(get(0, &ui, &checking, &took) != 0, "past its budget the subtree stopped: GET fails");
    TEST_ASSERT_EQ(root_restarts(), 0, "the root did not restart the TEMPORARY subtree");
    TEST_ASSERT(xtc_sup_alive(xtc_app_supervisor(APP)), "the app's supervisor runs on");
    atomic_store(&g_driver_done, 1);
}

static void *stopper(void *arg) {
    (void)arg;
    /* Wait for the driver to finish, then drain like api_server_stop. */
    for (int i = 0; i < 1800 && !atomic_load(&g_driver_done); i++) {
        struct timespec ts = { 0, 50L * 1000000L };
        nanosleep(&ts, NULL);
    }
    xtc_app_drain_report_t rep = XTC_APP_DRAIN_REPORT_INIT;
    int rc = xtc_app_shutdown(APP, 5LL * 1000000000LL, 2LL * 1000000000LL, &rep);
    TEST_ASSERT(rc == XTC_OK && rep.n_survivors == 0, "drain: every child left");
    return NULL;
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== update checker as an xtc_svr (supervised) ===\n");
    /* A directory of this run's own (mkdtemp), removed at the end: one named
     * by the pid and left behind gave a later run with that pid a fresh
     * cached answer, and its server then started no check (row 1-111). */
    snprintf(g_dir, sizeof(g_dir), "%s", tn_test_tmp("davros_updsvr_XXXXXX"));
    if (!mkdtemp(g_dir)) { printf("cannot create temp dir\n"); return 1; }
    /* The checker is off where one of these is set, and a CI runner sets CI. */
    unsetenv("DAVROS_NO_UPDATE_CHECK"); unsetenv("DO_NOT_TRACK"); unsetenv("CI");
    davros_rt_init();
    update_set_fetcher(slow_fetch);
    atomic_store(&g_sleep_ms, 2000);

    UpdateOptions o;
    update_options_default(&o);
    snprintf(o.repo, sizeof(o.repo), "o/r");
    snprintf(o.cache_path, sizeof(o.cache_path), "%s/update-check", g_dir);
    update_svr_init(&U, &o, "v0.1.0");
    U.tick_ns = 100LL * 1000000LL;

    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    xtc_sup_opts_t so = XTC_SUP_OPTS_INIT;
    ao.no_tuning_check = 1;
    so.max_restarts = 5;
    so.period_ns = 60LL * 1000000000LL;
    ao.sup = &so;
    TEST_ASSERT(xtc_app_create(&ao, &APP) == XTC_OK, "app");
    update_svr_prepare(&U, xtc_app_loop(APP), NULL, xtc_app_registry(APP));
    /* A "services" subtree with its own budget (10 a minute) whose child is
     * the server, named "update". The server's own subtree also backs its
     * restarts off (http_server.c services_spec); this one does not, so the
     * kills below spend its budget at once. */
    static xtc_child_spec_t svc_kid = XTC_CHILD_SPEC_INIT;
    svc_kid.name = svc_kid.reg_name = "update";
    svc_kid.fn = xtc_svr_child_main;
    svc_kid.arg = &U.child;
    svc_kid.policy = XTC_RESTART_TRANSIENT;
    static xtc_sup_opts_t svc_opts = XTC_SUP_OPTS_INIT;
    svc_opts.max_restarts = 10;
    svc_opts.period_ns = 60LL * 1000000000LL;
    svc_opts.registry = xtc_app_registry(APP);
    static xtc_sup_child_t svc = XTC_SUP_CHILD_INIT;
    svc.opts = &svc_opts;
    svc.children = &svc_kid;
    svc.n_children = 1;
    xtc_child_spec_t kids[2] = { XTC_CHILD_SPEC_INIT, XTC_CHILD_SPEC_INIT };
    kids[0].name = "services"; kids[0].fn = xtc_sup_child_main; kids[0].arg = &svc;
    kids[0].policy = XTC_RESTART_TEMPORARY;
    kids[1].name = "driver"; kids[1].fn = driver; kids[1].arg = NULL;
    kids[1].policy = XTC_RESTART_TEMPORARY;
    TEST_ASSERT(xtc_app_start(APP, kids, 2) == XTC_OK, "start");
    pthread_t th;
    pthread_create(&th, NULL, stopper, NULL);
    (void)xtc_app_run(APP);
    pthread_join(th, NULL);
    xtc_app_destroy(APP);
    update_set_fetcher(NULL);
    davros_rt_shutdown();

    if (tn_test_rmtree(g_dir) != 0) { /* best effort */ }
    TEST_SUMMARY();
}
