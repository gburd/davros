/*
 * tests/test_xtc_runtime.c — libxtc is linked and davros's runtime settings
 * hold (design docs/design/libxtc-architecture.md P0): an xtc_app runs a
 * supervised child that sees the 256 KiB fiber stack, round-trips a message
 * through its mailbox, offloads a call to the blocking pool, and the app tears
 * down cleanly (LSan runs at exit under `make test`).
 */
#include "test_harness.h"
#include "runtime/xtc_rt.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_async.h>
#include <xtc_blocking.h>
#include <xtc_proc.h>

typedef struct {
    xtc_app_t *app;
    size_t     stack_size;
    int        echo_ok;
    int        blocking_rc;
    int        blocking_result;
} ChildState;

static int blocking_square(void *arg) {
    int v = *(int *)arg;
    return v * v;
}

static void child(void *arg) {
    ChildState *st = (ChildState *)arg;
    st->stack_size = xtc_stack_size();

    if (xtc_send(xtc_self(), "ping", 5) == XTC_OK) {
        void *msg = NULL;
        size_t sz = 0;
        if (xtc_recv(&msg, &sz, 1000LL * 1000 * 1000) == XTC_OK) {
            st->echo_ok = sz == 5 && memcmp(msg, "ping", 5) == 0;
            xtc_free(msg);
        }
    }

    int seven = 7;
    st->blocking_rc = xtc_blocking_run(blocking_square, &seven, &st->blocking_result);
    xtc_app_stop(st->app);
}

static void test_app_child_runs_with_davros_settings(void) {
    TEST_ASSERT_EQ(davros_rt_init(), 0, "davros_rt_init");
    TEST_ASSERT_EQ(davros_rt_init(), 0, "davros_rt_init is idempotent");
    TEST_ASSERT(davros_rt_version() && davros_rt_version()[0] >= '2', "libxtc 2.x linked");

    xtc_app_opts_t opts = XTC_APP_OPTS_DEFAULT;
    opts.name = "test_xtc_runtime";
    opts.no_tuning_check = 1;
    xtc_app_t *app = NULL;
    TEST_ASSERT_EQ(xtc_app_create(&opts, &app), XTC_OK, "xtc_app_create");
    if (!app) return;

    ChildState st;
    memset(&st, 0, sizeof(st));
    st.app = app;
    st.blocking_rc = -1;
    xtc_child_spec_t spec = XTC_CHILD_SPEC_INIT;
    spec.name = "child";
    spec.fn = child;
    spec.arg = &st;
    spec.policy = XTC_RESTART_TEMPORARY;
    TEST_ASSERT_EQ(xtc_app_start(app, &spec, 1), XTC_OK, "xtc_app_start");
    xtc_app_run(app);
    xtc_app_destroy(app);
    davros_rt_shutdown();

    TEST_ASSERT_EQ(st.stack_size, (size_t)DAVROS_RT_STACK_BYTES, "fiber stack is 256 KiB");
    TEST_ASSERT(st.echo_ok, "mailbox round trip");
    TEST_ASSERT_EQ(st.blocking_rc, XTC_OK, "xtc_blocking_run");
    TEST_ASSERT_EQ(st.blocking_result, 49, "blocking pool ran the call");
}

int main(void) {
    printf("=== libxtc runtime ===\n");
    RUN_TEST(test_app_child_runs_with_davros_settings);
    TEST_SUMMARY();
}
