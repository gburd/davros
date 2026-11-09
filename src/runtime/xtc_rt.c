/*
 * runtime/xtc_rt.c — see runtime/xtc_rt.h.
 */
#include "runtime/xtc_rt.h"

#include <xtc.h>
#include <xtc_async.h>
#include <xtc_blocking.h>

static int g_rt_ready;

int davros_rt_init(void) {
    if (g_rt_ready) return 0;
    int rc = xtc_set_stack_size(DAVROS_RT_STACK_BYTES);
    if (rc != XTC_OK) return rc;
    rc = xtc_blocking_pool_size(DAVROS_RT_BLOCKING_POOL);
    if (rc != XTC_OK) return rc;
    g_rt_ready = 1;
    return 0;
}

void davros_rt_shutdown(void) {
    xtc_blocking_shutdown();
    g_rt_ready = 0;
}

const char *davros_rt_version(void) {
    return xtc_version_string();
}
