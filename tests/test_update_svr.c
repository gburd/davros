/*
 * tests/test_update_svr.c — the server's update checker as an xtc_svr kept
 * by a supervised child (update/update_svr.h, runtime/svr_child.h), 2026-11-12.
 *
 * With a fetcher stub that sleeps 2 s (update_set_fetcher):
 *   - the first GET starts a check and answers at once (checking = true);
 *   - a concurrent GET while the check runs also answers within 100 ms, from
 *     the server's copy (the fetch is on the blocking pool, not the server);
 *   - the result lands; "check now" is rate-limited (no second fetch);
 *   - the periodic timer ticks (tick_ns override) and starts a check when
 *     the answer went stale;
 *   - killing the server: the keeper starts a new one, which answers with
 *     the old state (restarts = 1);
 *   - killing it 6 times in a row (more than the app's 5 restarts a minute):
 *     the keeper restarts it with growing pauses, the app's supervisor never
 *     sees a restart, and the server keeps answering;
 *   - the app drains: the keeper stops the server and returns.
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
static xtc_pid_t g_keeper;   /* the keeper proc: svr_child_main wrapped to note its pid */

static void keeper_main(void *arg) {
    g_keeper = xtc_self();
    svr_child_main(arg);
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

    int64_t t0 = xtc_clock_mono();
    do {
        (void)xtc_proc_sleep(50LL * 1000000LL);
        (void)get(0, &ui, &checking, NULL);
    } while (checking && ms_since(t0) < 6000);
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

    /* Crash the server: the supervisor restarts its keeper, which starts a
     * new server on the same state. */
    xtc_pid_t old = xtc_atomic_pid_load(&U.child.pid);
    TEST_ASSERT(xtc_exit_pid(old, 9) == XTC_OK, "kill the server");
    t0 = xtc_clock_mono();
    xtc_pid_t now = XTC_PID_NONE;
    while (ms_since(t0) < 3000) {
        now = xtc_atomic_pid_load(&U.child.pid);
        if (!xtc_pid_is_none(now) && !xtc_pid_eq(now, old)) break;
        (void)xtc_proc_sleep(5LL * 1000000LL);
    }
    TEST_ASSERT(!xtc_pid_is_none(now) && !xtc_pid_eq(now, old), "a new server is up");
    TEST_ASSERT_EQ(atomic_load(&U.child.restarts), 1, "restart counted");
    TEST_ASSERT_EQ(get(0, &ui, &checking, &took), 0, "the new server answers");
    TEST_ASSERT(ui.status == UPDATE_STATUS_AVAILABLE && strcmp(ui.latest, "v0.2.0") == 0,
                "state survived the restart");

    /* A crash loop: six kills, each as soon as the new server is up (the
     * backoff after the earlier kill: 0.2 + 0.4 + ... + 6.4 s). */
    xtc_pid_t keeper_before = g_keeper;
    int killed = 0;
    t0 = xtc_clock_mono();
    for (int k = 0; k < 6 && ms_since(t0) < 60000; k++) {
        old = xtc_atomic_pid_load(&U.child.pid);
        if (xtc_pid_is_none(old) || xtc_exit_pid(old, 9) != XTC_OK) break;
        killed++;
        while (ms_since(t0) < 60000) {
            now = xtc_atomic_pid_load(&U.child.pid);
            if (!xtc_pid_is_none(now) && !xtc_pid_eq(now, old)) break;
            (void)xtc_proc_sleep(5LL * 1000000LL);
        }
    }
    double took_s = (double)ms_since(t0) / 1000.0;
    printf("  6 kills in a row took %.1f s (backoff)\n", took_s);
    TEST_ASSERT_EQ(killed, 6, "the server was killed 6 times in a row");
    TEST_ASSERT_EQ(atomic_load(&U.child.restarts), 7, "the keeper restarted it each time");
    TEST_ASSERT(took_s > 10.0, "restarts were paced (backoff), not immediate");
    TEST_ASSERT(xtc_pid_eq(g_keeper, keeper_before), "the same keeper ran throughout (the app's supervisor restarted nothing)");
    TEST_ASSERT_EQ(get(0, &ui, &checking, &took), 0, "the server answers after the crash loop");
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
    const char *t = getenv("TMPDIR");
    snprintf(g_dir, sizeof(g_dir), "%s/davros-updsvr-%d", (t && *t) ? t : "/tmp", (int)getpid());
    davros_rt_init();
    update_set_fetcher(slow_fetch);
    atomic_store(&g_sleep_ms, 2000);

    UpdateOptions o;
    update_options_default(&o);
    snprintf(o.repo, sizeof(o.repo), "o/r");
    snprintf(o.cache_path, sizeof(o.cache_path), "%s/update-check", g_dir);
    update_svr_init(&U, &o, "v0.1.0");
    U.tick_ns = 100LL * 1000000LL;

    xtc_app_opts_t ao = XTC_APP_OPTS_DEFAULT;
    xtc_sup_opts_t so = XTC_SUP_OPTS_DEFAULT;
    ao.no_tuning_check = 1;
    so.max_restarts = 5;
    so.period_ns = 60LL * 1000000000LL;
    ao.sup = &so;
    TEST_ASSERT(xtc_app_create(&ao, &APP) == XTC_OK, "app");
    update_svr_prepare(&U, xtc_app_loop(APP), NULL);
    xtc_child_spec_t kids[2] = { XTC_CHILD_SPEC_INIT, XTC_CHILD_SPEC_INIT };
    kids[0].name = "update"; kids[0].fn = keeper_main; kids[0].arg = &U.child;
    kids[0].policy = XTC_RESTART_TRANSIENT;
    kids[1].name = "driver"; kids[1].fn = driver; kids[1].arg = NULL;
    kids[1].policy = XTC_RESTART_TEMPORARY;
    TEST_ASSERT(xtc_app_start(APP, kids, 2) == XTC_OK, "start");
    pthread_t th;
    pthread_create(&th, NULL, stopper, NULL);
    (void)xtc_app_run(APP);
    pthread_join(th, NULL);
    xtc_app_destroy(APP);
    update_svr_fini(&U);
    TEST_ASSERT(U.child.svr == NULL, "the server was stopped and freed");
    update_set_fetcher(NULL);
    davros_rt_shutdown();

    char cmd[300];
    snprintf(cmd, sizeof(cmd), "rm -r '%s' 2>/dev/null", g_dir);
    if (system(cmd) != 0) { /* best effort */ }
    TEST_SUMMARY();
}
