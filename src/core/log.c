/*
 * core/log.c: see core/log.h.
 */
#include "core/log.h"
#include "runtime/xtc_rt.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdlib.h>
#include <string.h>

static xtc_log_t *g_log;
static xtc_log_level_t g_floor = XTC_LOG_INFO;
static pthread_t g_drainer;
static int g_drainer_running;   /* main's thread only: start, stop */
static atomic_int g_stop;
static int g_atexit_done;

/* The drainer: write the ring every DAVROS_LOG_DRAIN_MS until told to
 * stop. davros_log_stop() drains once more after joining it, so a record
 * written just before the stop is not lost. */
static void *drain_main(void *arg) {
    (void)arg;
    while (!atomic_load(&g_stop)) {
        (void)xtc_log_drain(g_log);
        (void)xtc_thrd_sleep_ns((int64_t)DAVROS_LOG_DRAIN_MS * 1000000LL);
    }
    return NULL;
}

static void stop_at_exit(void) { davros_log_stop(); }

int davros_log_start(const xtc_log_opts_t *opts) {
    /* Step 1: the logger, once per process. */
    if (!g_log) {
        xtc_log_opts_t o = XTC_LOG_OPTS_INIT;
        if (opts) {
            o = *opts;
        } else {
            o.ring_size = DAVROS_LOG_RING;
            o.record_max = DAVROS_LOG_RECORD_MAX;
            o.floor = g_floor;
            o.sink_fd = 2;
        }
        int rc = xtc_log_create(&o, &g_log);
        if (rc != XTC_OK) return rc;
        g_floor = o.floor;
        (void)xtc_log_set_default(g_log);
    }
    /* Step 2: the drainer, with the mask of every davros-owned thread. */
    if (!g_drainer_running) {
        atomic_store(&g_stop, 0);
        int rc = davros_rt_thread_create(&g_drainer, drain_main, NULL);
        if (rc != 0) return rc;
        g_drainer_running = 1;
    }
    if (!g_atexit_done && atexit(stop_at_exit) == 0) g_atexit_done = 1;
    return 0;
}

void davros_log_stop(void) {
    if (g_drainer_running) {
        atomic_store(&g_stop, 1);
        pthread_join(g_drainer, NULL);
        g_drainer_running = 0;
    }
    davros_log_flush();
}

void davros_log_flush(void) {
    if (g_log) (void)xtc_log_drain(g_log);
}

int davros_log_dropped(void) { return xtc_log_drop_count(g_log); }

void davros_log_set_level(xtc_log_level_t lvl) {
    g_floor = lvl;
    if (g_log) (void)xtc_log_set_floor(g_log, lvl);
}

xtc_log_level_t davros_log_level(void) { return g_floor; }

static const struct { const char *name; xtc_log_level_t lvl; } g_levels[] = {
    { "error", XTC_LOG_ERROR }, { "warn", XTC_LOG_WARN },
    { "info", XTC_LOG_INFO },   { "debug", XTC_LOG_DEBUG },
};

int davros_log_level_parse(const char *s) {
    for (size_t i = 0; s && i < sizeof(g_levels) / sizeof(g_levels[0]); i++)
        if (strcmp(s, g_levels[i].name) == 0) return (int)g_levels[i].lvl;
    return -1;
}

const char *davros_log_level_name(xtc_log_level_t lvl) {
    for (size_t i = 0; i < sizeof(g_levels) / sizeof(g_levels[0]); i++)
        if (g_levels[i].lvl == lvl) return g_levels[i].name;
    return "info";
}
