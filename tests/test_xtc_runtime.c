/*
 * tests/test_xtc_runtime.c — libxtc is linked and davros's runtime settings
 * hold (design docs/design/libxtc-architecture.md P0): an xtc_app runs a
 * supervised child that sees the 256 KiB fiber stack, round-trips a message
 * through its mailbox, offloads a call to the blocking pool, parks after using
 * a deep stack and has its unused tail reclaimed (2026-11-12), and the app tears
 * down cleanly (LSan runs at exit under `make test`).
 */
#include "test_harness.h"
#include "runtime/xtc_rt.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_async.h>
#include <xtc_blocking.h>
#include <xtc_proc.h>
#include <xtc_runtime.h>

typedef struct {
    xtc_app_t *app;
    size_t     stack_size;
    int        echo_ok;
    int        blocking_rc;
    int        blocking_result;
    int        reclaim_on;
    uint64_t   reclaims_before, reclaims_after;
    long       depth_used;
} ChildState;

static void *deep_top;     /* the child's frame, near the top of its stack */
static long  deep_used;    /* bytes between deep_top and the deepest frame */

/* Moves the stack pointer about 128 KiB down and touches each page on the
 * way. alloca, not arrays: under ASan, locals may live on its fake stack
 * (detect_stack_use_after_return), which would leave the fiber's own stack
 * untouched and nothing to reclaim. */
#if defined(_MSC_VER)
#include <malloc.h>
#include <intrin.h>
#define DEEP_NOINLINE __declspec(noinline)
#define DEEP_ALLOCA(n) _alloca(n)
#define FRAME_ADDRESS() _AddressOfReturnAddress()
#else
#define DEEP_NOINLINE __attribute__((noinline))
#define DEEP_ALLOCA(n) __builtin_alloca(n)
#define FRAME_ADDRESS() __builtin_frame_address(0)
#endif
static DEEP_NOINLINE int deep(void) {
    volatile char *p = (volatile char *)DEEP_ALLOCA(128 * 1024);
    for (size_t i = 0; i < 128 * 1024; i += 1024) p[i] = (char)i;
    deep_used = (long)((char *)deep_top - (char *)p);
    return p[4096];
}

static int blocking_square(void *arg) {
    int v = *(int *)arg;
    return v * v;
}

static void child(void *arg) {
    ChildState *st = (ChildState *)arg;
    st->stack_size = xtc_runtime_get_stack_size();
    st->reclaim_on = xtc_runtime_get_stack_reclaim() > 0;
    st->reclaims_before = xtc_stack_reclaim_count();
    deep_top = FRAME_ADDRESS();
    (void)deep();
    (void)xtc_proc_sleep(1000000LL);   /* park: the untouched-again tail is reclaimed */
    st->reclaims_after = xtc_stack_reclaim_count();
    st->depth_used = deep_used;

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

    xtc_app_opts_t opts = XTC_APP_OPTS_INIT;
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
#if defined(_WIN32)
    /* Win32 fibers have no stack reclaim (xtc_runtime_set_stack_reclaim is
     * XTC_E_NOSYS there; davros_rt_init allows it). */
    printf("  (Windows fibers: no stack reclaim) reclaim checks skipped\n");
#else
    TEST_ASSERT(st.reclaim_on, "stack reclamation is on (davros_rt_init)");
    printf("  stack touched by deep(): %ld bytes; reclaims %llu -> %llu\n", st.depth_used,
           (unsigned long long)st.reclaims_before, (unsigned long long)st.reclaims_after);
    TEST_ASSERT(st.reclaims_after > st.reclaims_before, "a parked fiber gave its unused stack back");
#endif
}

int main(void) {
    printf("=== libxtc runtime ===\n");
    RUN_TEST(test_app_child_runs_with_davros_settings);
    TEST_SUMMARY();
}
