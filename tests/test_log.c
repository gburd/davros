/*
 * tests/test_log.c: core/log (davros's logger over libxtc xtc_log, 2.2.0).
 *   - a process that logs and calls exit() without stopping the logger
 *     still prints every record (the atexit drain);
 *   - four writer threads into a 64-record ring with the drainer running:
 *     records printed plus records dropped equals records written, and
 *     every printed line is whole (libxtc report 09's example);
 *   - davros_log_stop() writes what the drainer had not reached yet;
 *   - the logger is libxtc's default, and the level floor and the
 *     --log-level names.
 */
#include "test_harness.h"
#include "core/log.h"

#include <pthread.h>
#include <stdatomic.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

enum { WRITERS = 4, PER_WRITER = 20000 };

static atomic_int g_printed;     /* lines the sink saw */
static atomic_int g_torn;        /* lines that were not one whole record */
static atomic_int g_warn_lines;  /* lines at WARN */

static int count_sink(void *user, xtc_log_level_t lvl, const char *buf, size_t len) {
    (void)user;
    atomic_fetch_add(&g_printed, 1);
    if (lvl == XTC_LOG_WARN) atomic_fetch_add(&g_warn_lines, 1);
    if (len < 2 || buf[0] != '[' || buf[len - 1] != '\n' || !memchr(buf, '{', len) ||
        !memchr(buf, '}', len))
        atomic_fetch_add(&g_torn, 1);
    return 0;
}

/* A child logs 200 records to a pipe and calls exit(0): the parent must
 * read all 200, the last one included. The child stops the drainer first,
 * so only the exit drain can print them (a running drainer would race the
 * exit, and win under ASan, whose leak scan runs inside exit()). */
static void test_exit_drains(void) {
    int fds[2];
    TEST_ASSERT(pipe(fds) == 0, "pipe");
    fflush(stdout);   /* the child's exit() would print the parent's buffer again */
    pid_t pid = fork();
    if (pid == 0) {
        close(fds[0]);
        xtc_log_opts_t o = XTC_LOG_OPTS_INIT;
        o.sink_fd = fds[1];
        if (davros_log_start(&o) != 0) _exit(2);
        davros_log_stop();
        for (int i = 0; i < 200; i++) DLOG_WARN("[t] record {}", i);
        exit(0);
    }
    close(fds[1]);
    char buf[65536];
    size_t n = 0;
    ssize_t r;
    while (n < sizeof(buf) - 1 && (r = read(fds[0], buf + n, sizeof(buf) - 1 - n)) > 0) n += (size_t)r;
    buf[n] = '\0';
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    int lines = 0;
    for (const char *p = buf; (p = strstr(p, "[t] record ")) != NULL; p++) lines++;
    TEST_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == 0, "the child exited 0");
    TEST_ASSERT_EQ(lines, 200, "every record written before exit() is printed");
    TEST_ASSERT(strstr(buf, "WARN  [t] record 199\n") != NULL, "the last record, at WARN, on its own line");
}

static void *writer(void *arg) {
    int w = (int)(intptr_t)arg;
    for (int i = 0; i < PER_WRITER; i++) DLOG_INFO("[w] {{writer {} record {}}}", w, i);
    return NULL;
}

/* Must run first in this process: it creates the process's logger. */
static void test_writers_vs_drainer(void) {
    xtc_log_opts_t o = XTC_LOG_OPTS_INIT;
    o.ring_size = 64;
    o.record_max = DAVROS_LOG_RECORD_MAX;
    o.sink = count_sink;
    TEST_ASSERT_EQ(davros_log_start(&o), 0, "logger and drainer start");
    TEST_ASSERT(xtc_log_default() != NULL, "the logger is libxtc's default");
    pthread_t th[WRITERS];
    for (int w = 0; w < WRITERS; w++) pthread_create(&th[w], NULL, writer, (void *)(intptr_t)w);
    for (int w = 0; w < WRITERS; w++) pthread_join(th[w], NULL);
    davros_log_stop();
    int printed = atomic_load(&g_printed), dropped = davros_log_dropped();
    printf("  %d written, %d printed, %d dropped\n", WRITERS * PER_WRITER, printed, dropped);
    TEST_ASSERT_EQ(printed + dropped, WRITERS * PER_WRITER, "printed plus dropped equals written");
    TEST_ASSERT_EQ(atomic_load(&g_torn), 0, "no torn line");
}

/* Records written just before the stop are in the ring, not yet seen by
 * the sleeping drainer: the stop writes them. */
static void test_stop_drains(void) {
    TEST_ASSERT_EQ(davros_log_start(NULL), 0, "the drainer restarts");
    int before = atomic_load(&g_printed), dropped = davros_log_dropped();
    for (int i = 0; i < 50; i++) DLOG_WARN("[s] {stop} {}", i);
    davros_log_stop();
    TEST_ASSERT_EQ(davros_log_dropped(), dropped, "50 records fit the ring");
    TEST_ASSERT_EQ(atomic_load(&g_printed) - before, 50, "the stop prints every record still in the ring");
}

static void test_levels(void) {
    TEST_ASSERT_EQ(davros_log_level_parse("error"), XTC_LOG_ERROR, "error");
    TEST_ASSERT_EQ(davros_log_level_parse("warn"), XTC_LOG_WARN, "warn");
    TEST_ASSERT_EQ(davros_log_level_parse("info"), XTC_LOG_INFO, "info");
    TEST_ASSERT_EQ(davros_log_level_parse("debug"), XTC_LOG_DEBUG, "debug");
    TEST_ASSERT_EQ(davros_log_level_parse("trace"), -1, "trace is not a --log-level");
    TEST_ASSERT_EQ(davros_log_level_parse(NULL), -1, "NULL");
    TEST_ASSERT(strcmp(davros_log_level_name(XTC_LOG_WARN), "warn") == 0, "name of warn");

    int printed = atomic_load(&g_printed), warns = atomic_load(&g_warn_lines);
    davros_log_set_level(XTC_LOG_WARN);
    TEST_ASSERT_EQ(davros_log_level(), XTC_LOG_WARN, "the floor is warn");
    DLOG_INFO("[l] {below}");
    DLOG_DEBUG("[l] {below}");
    DLOG_WARN("[l] {at} {}", 1);
    XTC_LOG_ERROR_F("[l] {libxtc's own macro}");   /* what libxtc's diagnostics use */
    davros_log_flush();
    TEST_ASSERT_EQ(atomic_load(&g_printed) - printed, 2, "info and debug are below a warn floor");
    TEST_ASSERT_EQ(atomic_load(&g_warn_lines) - warns, 1, "one WARN line");
    davros_log_set_level(XTC_LOG_INFO);
}

int main(void) {
    printf("=== core/log ===\n");
    RUN_TEST(test_exit_drains);
    RUN_TEST(test_writers_vs_drainer);
    RUN_TEST(test_stop_drains);
    RUN_TEST(test_levels);
    TEST_SUMMARY();
}
