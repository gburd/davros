/*
 * core/log.c: see core/log.h.
 */
#include "core/log.h"
#include "runtime/xtc_rt.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static xtc_log_t *g_log;
static xtc_log_level_t g_floor = XTC_LOG_INFO;
static pthread_t g_drainer;
static int g_drainer_running;   /* main's thread only: start, stop */
static atomic_int g_stop;
static int g_atexit_done;
static int g_cli;

/* The default sink. libxtc's drain hands over each record as
 * "[s.ns] LEVEL text\n" (ptc/log.c: a 5-character level name, then a
 * space). In CLI mode only the text is written; otherwise the newlines
 * that lead the text (a CLI line that starts on a fresh line, as "\n[gen]")
 * move before the prefix, so every record stays one line. One write(2)
 * per record, so lines from other writers of the fd never land inside it. */
static int stderr_sink(void *user, xtc_log_level_t lvl, const char *buf, size_t len) {
    (void)lvl;
    int fd = (int)(intptr_t)user;
    const char *close = memchr(buf, ']', len);
    size_t head = close ? (size_t)(close - buf) + 8 : 0;   /* "] LEVEL " */
    if (head > len) head = 0;
    if (g_cli) return write(fd, buf + head, len - head) < 0 ? -1 : 0;
    size_t nl = 0;
    while (head + nl + 1 < len && buf[head + nl] == '\n') nl++;
    if (nl == 0) return write(fd, buf, len) < 0 ? -1 : 0;
    char line[DAVROS_LOG_RECORD_MAX + 64];
    if (len > sizeof(line)) return write(fd, buf, len) < 0 ? -1 : 0;
    memset(line, '\n', nl);
    memcpy(line + nl, buf, head);
    memcpy(line + nl + head, buf + head + nl, len - head - nl);
    return write(fd, line, len) < 0 ? -1 : 0;
}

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
            o.sink = stderr_sink;
            o.sink_user = (void *)(intptr_t)2;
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

void davros_log_set_cli(int on) { g_cli = on; }

void davros_log_written(void) {
    if (g_cli && g_log) (void)xtc_log_drain(g_log);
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
