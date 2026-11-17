/*
 * runtime/xtc_rt.c — see runtime/xtc_rt.h.
 */
#include "runtime/xtc_rt.h"
#include "runtime/rt_stats.h"

#include <xtc.h>
#include <xtc_async.h>
#include <xtc_blocking.h>

#include <stdio.h>
#include <stdlib.h>

#if defined(__has_feature)
#  if __has_feature(address_sanitizer)
#    define DAVROS_RT_ASAN 1
#  endif
#endif
#if defined(__SANITIZE_ADDRESS__)
#  define DAVROS_RT_ASAN 1
#endif
#if defined(DAVROS_RT_ASAN)
/* The ASan runtime's detect_stack_use_after_return flag (exported by the
 * gcc and clang runtimes; asan_interface_internal.h). */
extern int __asan_option_detect_stack_use_after_return;
#endif

static int g_rt_ready;

/* 1 when locals will live on ASan's fake stack (detect_stack_use_after_return
 * on): libxtc's stack reclaim then takes a heap address for a fiber's SP and
 * can madvise away other fibers' live stacks (/tmp/libxtc-reports/16, update
 * 2026-11-13). Read from the flag, not __asan_get_current_fake_stack(), which
 * is NULL until a thread first needs a fake frame. */
static int asan_fake_stack(void) {
#if defined(DAVROS_RT_ASAN)
    return __asan_option_detect_stack_use_after_return != 0;
#else
    return 0;
#endif
}

int davros_rt_init(void) {
    if (g_rt_ready) return 0;
    int rc = xtc_set_stack_size(DAVROS_RT_STACK_BYTES);
    if (rc != XTC_OK) return rc;
    /* The blocking pool sizes itself (libxtc: max(4, CPUs), growing to 64
     * when work queues): prompt preparation and tokenization from many
     * requests no longer queue behind a fixed 4 threads. DAVROS_BLOCKING_POOL
     * pins a size (for measurements). */
    const char *bp = getenv("DAVROS_BLOCKING_POOL");
    if (bp && atoi(bp) > 0 && (rc = xtc_blocking_pool_size(atoi(bp))) != XTC_OK) return rc;
    /* A parked fiber gives the untouched tail of its 256 KiB stack back to
     * the OS (madvise), so idle connections cost only the pages they used.
     * DAVROS_STACK_RECLAIM=0 turns it off (for measurements); so does an
     * ASan fake stack, where libxtc's reclaim corrupts live stacks. */
    const char *sr = getenv("DAVROS_STACK_RECLAIM");
    if (asan_fake_stack() && !(sr && sr[0] == '1'))
        fprintf(stderr, "[runtime] stack reclaim off under ASan's fake stack (libxtc report 16)\n");
    else if (!(sr && sr[0] == '0') && (rc = xtc_stack_reclaim_enable(0)) != XTC_OK)
        return rc;
    rc = davros_stats_init();
    if (rc != XTC_OK) return rc;
    g_rt_ready = 1;
    return 0;
}

void davros_rt_shutdown(void) {
    xtc_blocking_shutdown();
    davros_stats_fini();   /* after the pool threads, the last recorders, are joined */
    g_rt_ready = 0;
}

const char *davros_rt_version(void) {
    return xtc_version_string();
}

void davros_rt_thread_sigmask(sigset_t *set) {
    sigfillset(set);
    static const int keep[] = { SIGSEGV, SIGBUS, SIGFPE, SIGILL, SIGABRT };
    for (size_t i = 0; i < sizeof(keep) / sizeof(keep[0]); i++) sigdelset(set, keep[i]);
}
