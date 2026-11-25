/*
 * tests/test_log.c: core/log (davros's logger over libxtc xtc_log, 2.2.0).
 *   - a process that logs and calls exit() without stopping the logger
 *     still prints every record (the atexit drain), each as one
 *     "[s.ns] LEVEL text" line, a leading newline moved before it;
 *   - in CLI mode a record is written before DLOG_* returns, as the bare
 *     text, in order with the process's own stderr writes;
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
#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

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

#if !defined(_WIN32)
/* Runs fn in a child whose stderr is a pipe, then exit(0); returns what
 * the child wrote to stderr (static buffer) and checks the exit status. */
static const char *child_stderr(void (*fn)(void)) {
    static char buf[65536];
    int fds[2];
    buf[0] = '\0';
    if (pipe(fds) != 0) return buf;
    fflush(stdout);   /* the child's exit() would print the parent's buffer again */
    pid_t pid = fork();
    if (pid == 0) {
        dup2(fds[1], 2);
        close(fds[0]);
        close(fds[1]);
        fn();
        exit(0);
    }
    close(fds[1]);
    size_t n = 0;
    ssize_t r;
    while (n < sizeof(buf) - 1 && (r = read(fds[0], buf + n, sizeof(buf) - 1 - n)) > 0) n += (size_t)r;
    buf[n] = '\0';
    close(fds[0]);
    int status = 0;
    waitpid(pid, &status, 0);
    TEST_ASSERT(WIFEXITED(status) && WEXITSTATUS(status) == 0, "the child exited 0");
    return buf;
}

/* The drainer is stopped first, so only the exit drain can print the
 * records (a running drainer would race the exit, and win under ASan,
 * whose leak scan runs inside exit()). */
static void log_then_exit(void) {
    if (davros_log_start(NULL) != 0) _exit(2);
    davros_log_stop();
    for (int i = 0; i < 200; i++) DLOG_WARN("[t] record {}", i);
    DLOG_INFO("\n[gen] {:.2} tok/s", 12.345);
}

static void test_exit_drains(void) {
    const char *out = child_stderr(log_then_exit);
    int lines = 0;
    for (const char *p = out; (p = strstr(p, "[t] record ")) != NULL; p++) lines++;
    TEST_ASSERT_EQ(lines, 200, "every record written before exit() is printed");
    TEST_ASSERT(out[0] == '[' && strstr(out, "] WARN  [t] record 0\n") != NULL, "\"[s.ns] WARN  text\" lines");
    TEST_ASSERT(strstr(out, "] WARN  [t] record 199\n\n[") != NULL &&
                strstr(out, "] INFO  [gen] 12.35 tok/s\n") != NULL,
                "the last record, then a leading newline moved before its line");
}

/* CLI mode: each record is on stderr when DLOG_* returns, as its text. */
static void cli_lines(void) {
    davros_log_set_cli(1);
    if (davros_log_start(NULL) != 0) _exit(2);
    fputs("before\n", stderr);
    DLOG_ERROR("[error] the {} does not fit", "prompt");
    fputs("between\n", stderr);
    DLOG_INFO("\n[gen] {} tokens", 3);
    DLOG_DEBUG("[DBG] below the floor");
    fputs("after\n", stderr);
}

static void test_cli_mode(void) {
    const char *out = child_stderr(cli_lines);
    TEST_ASSERT(strcmp(out, "before\n[error] the prompt does not fit\nbetween\n\n[gen] 3 tokens\nafter\n") == 0,
                "CLI mode: bare text, in order with the other stderr writes");
    if (strncmp(out, "before", 6) != 0) printf("  got: %s\n", out);
}

#endif /* !_WIN32 */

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
#if defined(_WIN32)
    /* Both need a child process whose stderr the test reads (fork + pipe;
     * libxtc's xtc_osproc is POSIX-only). */
    printf("  (Windows: no fork) exit drain and CLI-mode ordering skipped\n");
#else
    RUN_TEST(test_exit_drains);
    RUN_TEST(test_cli_mode);
#endif
    RUN_TEST(test_writers_vs_drainer);
    RUN_TEST(test_stop_drains);
    RUN_TEST(test_levels);
    TEST_SUMMARY();
}
