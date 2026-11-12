/*
 * tests/test_rt_stats.c — internal latencies on libxtc xtc_stats
 * (runtime/rt_stats.h, 2026-11-12):
 *   - a proc's davros_blocking_run records the blocking-pool queue wait;
 *   - a device-worker job records the engine->device hand-off;
 *   - davros_stats_render prints davros-named gauges (_p50/_p99/_max) and a
 *     _samples_total counter for each, in seconds, from xtc_metrics_iterate,
 *     and stops cleanly on a full buffer;
 *   - /debug/runtime's JSON (xtc_tuning_check captured through xtc_log).
 */
#include "test_harness.h"
#include "api/debug_endpoints.h"
#include "engine/device_worker.h"
#include "runtime/rt_stats.h"
#include "runtime/xtc_rt.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_proc.h>

#include <stdlib.h>
#include <string.h>
#include <time.h>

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
    if (dw && device_worker_submit(dw, nop_job, NULL, xtc_self(), 42) == 0) {
        void *m = NULL;
        size_t sz = 0;
        if (xtc_recv(&m, &sz, 5LL * 1000000000LL) == XTC_OK) {
            st->device_done = sz == sizeof(DeviceDone) && ((DeviceDone *)m)->tag == 42;
            xtc_free(m);
        }
    }
    device_worker_stop_join(dw);
    xtc_app_stop(st->app);
}

static void test_records_and_render(void) {
    TEST_ASSERT_EQ(davros_rt_init(), 0, "davros_rt_init creates the histograms");
    TEST_ASSERT(davros_stats.step && davros_stats.handoff && davros_stats.pool_wait, "handles");
    xtc_app_opts_t ao = XTC_APP_OPTS_DEFAULT;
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
    xtc_hist_record(davros_stats.step, 2500000);   /* 2.5 ms */

    char *buf = (char *)malloc(16384);
    size_t len = 0;
    buf[0] = '\0';
    TEST_ASSERT_EQ(davros_stats_render(buf, 16384, &len), 0, "render");
    const char *want[] = {
        "# TYPE davros_device_step_seconds_p50 gauge\n",
        "# TYPE davros_device_step_seconds_p99 gauge\n",
        "davros_device_step_seconds_max 0.0025\n",
        "# TYPE davros_device_step_seconds_samples_total counter\n",
        "davros_device_step_seconds_samples_total 1\n",
        "davros_device_handoff_seconds_samples_total 1\n",
        "davros_blocking_pool_wait_seconds_samples_total 1\n",
        "davros_blocking_pool_wait_seconds_p99 ",
    };
    for (size_t i = 0; i < sizeof(want) / sizeof(want[0]); i++)
        if (!strstr(buf, want[i])) { printf("%s\nmissing: %s", buf, want[i]); TEST_ASSERT(0, "render content"); }
    /* p50 of one 2.5 ms value: the bucket's upper bound, never below it and
     * at most 1/16 above (xtc_stats.h). */
    const char *p = strstr(buf, "\ndavros_device_step_seconds_p50 ");   /* the sample line, not HELP */
    double p50 = p ? atof(p + strlen("\ndavros_device_step_seconds_p50 ")) : 0;
    TEST_ASSERT(p50 >= 0.0025 * (1 - 1e-9) && p50 <= 0.0025 * 17 / 16, "p50 within one sub-bucket");
    TEST_ASSERT(strstr(buf, "histogram") == NULL, "no Prometheus histogram types (report 04)");
    TEST_ASSERT_EQ(strlen(buf), len, "length matches");

    char small[200];
    len = 0;
    small[0] = '\0';
    TEST_ASSERT_EQ(davros_stats_render(small, sizeof(small), &len), -1, "full buffer reported");
    TEST_ASSERT(strlen(small) < sizeof(small) && len < sizeof(small), "stays terminated");
    free(buf);
    davros_rt_shutdown();
    TEST_ASSERT(davros_stats.step == NULL, "shutdown frees the histograms");
    davros_stats_fini();   /* idempotent */
}

static void test_debug_runtime(void) {
    char *a = debug_runtime_json();
    char *b = debug_runtime_json();   /* the capture logger is reused */
    TEST_ASSERT(a && strncmp(a, "{\"tuning\":[", 11) == 0, "tuning array first");
    TEST_ASSERT(a && strstr(a, "\"checked\":true") && strstr(a, "\"libxtc\":\"2."), "fields");
    /* The same host answers the same twice; findings, when present, are
     * the advisor's own lines without the "[tuning] " prefix. */
    TEST_ASSERT(a && b && strcmp(a, b) == 0, "repeatable");
    TEST_ASSERT(a && !strstr(a, "[tuning]"), "prefix stripped");
    printf("  %s\n", a ? a : "(null)");
    free(a);
    free(b);
}

int main(void) {
    printf("=== libxtc stats (runtime/rt_stats) ===\n");
    RUN_TEST(test_records_and_render);
    RUN_TEST(test_debug_runtime);
    TEST_SUMMARY();
}
