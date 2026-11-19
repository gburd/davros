/*
 * runtime/xtc_rt.c — see runtime/xtc_rt.h.
 */
#include "runtime/xtc_rt.h"
#include "runtime/rt_stats.h"
#include "core/log.h"

#include <xtc.h>
#include <xtc_async.h>
#include <xtc_blocking.h>
#include <xtc_runtime.h>

#include <stdio.h>
#include <stdlib.h>

static int g_rt_ready;

int davros_rt_init(void) {
    if (g_rt_ready) return 0;
    /* First, so libxtc's own messages from here on have a logger. A no-op
     * when main already started it, but for a stopped drainer. */
    int rc = davros_log_start(NULL);
    if (rc != 0) return rc > 0 ? -rc : rc;
    rc = xtc_runtime_set_stack_size(DAVROS_RT_STACK_BYTES);
    if (rc != XTC_OK) return rc;
    /* The blocking pool sizes itself (libxtc: max(4, CPUs), growing to 64
     * when work queues): prompt preparation and tokenization from many
     * requests no longer queue behind a fixed 4 threads. DAVROS_BLOCKING_POOL
     * pins a size (for measurements). */
    const char *bp = getenv("DAVROS_BLOCKING_POOL");
    if (bp && atoi(bp) > 0 && (rc = xtc_runtime_set_blocking_threads(atoi(bp))) != XTC_OK) return rc;
    /* A parked fiber gives the untouched tail of its 256 KiB stack back to
     * the OS (madvise), so idle connections cost only the pages they used.
     * One page stays mapped below the SP. DAVROS_STACK_RECLAIM=0 turns it
     * off (for measurements). Win32 fibers have no reclaim (XTC_E_NOSYS):
     * their stacks stay committed. */
    const char *sr = getenv("DAVROS_STACK_RECLAIM");
    if (!(sr && sr[0] == '0') && (rc = xtc_runtime_set_stack_reclaim(4096)) != XTC_OK &&
        rc != XTC_E_NOSYS)
        return rc;
    rc = davros_stats_init();
    if (rc != XTC_OK) return rc;
    g_rt_ready = 1;
    return 0;
}

void davros_rt_shutdown(void) {
    xtc_blocking_shutdown();
    davros_stats_fini();   /* after the pool threads, the last recorders, are joined */
    davros_log_stop();     /* the server's last lines; a later record waits for exit's drain */
    g_rt_ready = 0;
}

const char *davros_rt_version(void) {
    return xtc_version_string();
}
