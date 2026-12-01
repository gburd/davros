/*
 * tests/test_conn_io.c — conn_io's fd waits on a fiber (2026-11-18, libxtc
 * report 07).
 *
 * A request proc writes to a slow client while the engine keeps sending it
 * pieces: conn_write_all must park on the socket until the client reads
 * (XTC_WAIT_FD_ONLY), not wake for every message. Here a proc with one
 * message already queued writes to a full pipe while a sender proc mails it
 * 20 more over the next 200 ms, and a plain thread drains the pipe after
 * 200 ms. The write must finish once the pipe drains (the fd is not missed),
 * the 21 messages must still be queued, and the proc must have run only a
 * few times meanwhile (it is the only proc in its scheduling class, and
 * xtc_exec_class_runs counts its runs) with the loop's thread nearly idle.
 * Without the flag the wait returned at once on every pass while mail was
 * queued: conn_io slept 1 ms between passes (about 200 runs), and with no
 * sleep the loop spins for the whole 200 ms. Also conn_peer_closed, the
 * non-consuming hang-up check a blocking-pool thread runs.
 */
#include "test_harness.h"
#include "api/conn_io.h"
#include "runtime/xtc_rt.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_exec.h>
#include <xtc_proc.h>

#if defined(_WIN32)
int main(void) {
    printf("=== conn_io fd waits: skipped (pipes; no POSIX fcntl on Windows) ===\n");
    return 0;
}
#else
#include <fcntl.h>
#include <pthread.h>
#include <sys/socket.h>
#include <time.h>
#include <unistd.h>

#define MS 1000000LL
#define CHUNK 4096   /* PIPE_BUF: the write needs this much room at once */

typedef struct {
    xtc_app_t       *app;
    xtc_exec_class_t cls;
    int              rd, wr;      /* the pipe; wr non-blocking and full */
    size_t           filled;      /* bytes in the pipe before the write */
    xtc_pid_t        writer;
    int              write_rc;
    int64_t          write_ns;    /* how long conn_write_all took */
    uint64_t         runs;        /* the writer's runs during the write */
    int64_t          cpu_ns;      /* CPU time of the loop's thread during the write */
    size_t           depth;       /* its mailbox depth after the write */
    int              done;
} St;

static St S;

/* CPU time of the calling thread: the loop's, which runs the writer, the
 * sender and nothing else here. */
static int64_t thread_cpu_ns(void) {
    struct timespec ts;
    clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts);
    return (int64_t)ts.tv_sec * 1000000000LL + ts.tv_nsec;
}

/* The slow client: reads nothing for 200 ms, then everything. */
static void *drain_later(void *arg) {
    St *s = (St *)arg;
    struct timespec ts = { 0, 200 * MS };
    nanosleep(&ts, NULL);
    char buf[CHUNK];
    size_t want = s->filled + CHUNK, got = 0;
    while (got < want) {
        ssize_t n = read(s->rd, buf, sizeof(buf));
        if (n <= 0) break;
        got += (size_t)n;
    }
    return NULL;
}

/* The engine's pieces: 20 messages, 10 ms apart. */
static void sender(void *arg) {
    St *s = (St *)arg;
    for (int i = 0; i < 20; i++) {
        (void)xtc_proc_sleep(10 * MS);
        (void)xtc_send(s->writer, "piece", 5);
    }
}

static void writer(void *arg) {
    St *s = (St *)arg;
    (void)xtc_send(xtc_self(), "pre", 3);   /* mail queued before the wait */
    xtc_pid_t sp;
    (void)xtc_proc_spawn(xtc_app_loop(s->app), sender, s, NULL, &sp);
    pthread_t th;
    int started = pthread_create(&th, NULL, drain_later, s) == 0;
    char chunk[CHUNK];
    memset(chunk, 'x', sizeof(chunk));
    uint64_t r0 = xtc_exec_class_runs(s->cls);
    int64_t c0 = thread_cpu_ns(), t0 = xtc_clock_mono();
    s->write_rc = started ? conn_write_all(s->wr, chunk, sizeof(chunk), conn_deadline(5)) : -1;
    s->write_ns = xtc_clock_mono() - t0;
    s->cpu_ns = thread_cpu_ns() - c0;
    s->runs = xtc_exec_class_runs(s->cls) - r0;
    if (started) pthread_join(th, NULL);
    /* The sender's last messages land (they may come after the write). */
    for (int i = 0; i < 200 && s->depth < 21; i++) {
        xtc_mailbox_stats_t st = XTC_MAILBOX_STATS_INIT;
        if (xtc_proc_mailbox_stats(xtc_self(), &st) == XTC_OK) s->depth = st.depth;
        if (s->depth < 21) (void)xtc_proc_sleep(5 * MS);
    }
    s->done = 1;
    xtc_app_stop(s->app);
}

static void starter(void *arg) {
    St *s = (St *)arg;
    xtc_proc_opts_t po = XTC_PROC_OPTS_INIT;
    po.name = "writer";
    po.sched_class = s->cls;
    if (xtc_proc_spawn(xtc_app_loop(s->app), writer, s, &po, &s->writer) != XTC_OK)
        xtc_app_stop(s->app);
}

/* Fills the non-blocking write end until the kernel refuses more. */
static size_t fill_pipe(int wr) {
    char buf[CHUNK];
    memset(buf, 'f', sizeof(buf));
    size_t total = 0;
    for (;;) {
        ssize_t n = write(wr, buf, sizeof(buf));
        if (n <= 0) return total;
        total += (size_t)n;
    }
}

static void test_slow_write_with_mail_parks(void) {
    TEST_ASSERT_EQ(davros_rt_init(), 0, "davros_rt_init");
    int p[2];
    TEST_ASSERT_EQ(pipe(p), 0, "pipe");
    S.rd = p[0];
    S.wr = p[1];
    (void)fcntl(S.wr, F_SETFL, fcntl(S.wr, F_GETFL) | O_NONBLOCK);
    S.filled = fill_pipe(S.wr);
    TEST_ASSERT(S.filled > 0, "the pipe is full");

    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    ao.name = "test_conn_io";
    ao.no_tuning_check = 1;
    TEST_ASSERT_EQ(xtc_app_create(&ao, &S.app), XTC_OK, "xtc_app_create");
    if (!S.app) return;
    TEST_ASSERT_EQ(xtc_exec_class_create(xtc_app_loop(S.app), 1, 0, &S.cls), XTC_OK, "a class for the writer");
    xtc_child_spec_t spec = XTC_CHILD_SPEC_INIT;
    spec.name = "starter";
    spec.fn = starter;
    spec.arg = &S;
    spec.policy = XTC_RESTART_TEMPORARY;
    TEST_ASSERT_EQ(xtc_app_start(S.app, &spec, 1), XTC_OK, "xtc_app_start");
    xtc_app_run(S.app);
    xtc_app_destroy(S.app);
    davros_rt_shutdown();
    close(S.rd);
    close(S.wr);

    printf("  write took %.1f ms, %.2f ms CPU; the writer ran %llu times, %zu messages queued after\n",
           (double)S.write_ns / 1e6, (double)S.cpu_ns / 1e6, (unsigned long long)S.runs, S.depth);
    TEST_ASSERT(S.done, "the writer finished");
    TEST_ASSERT_EQ(S.write_rc, 0, "the write completes once the client reads");
    TEST_ASSERT(S.write_ns >= 150 * MS && S.write_ns < 2000 * MS, "it waited for the client, not the deadline");
    TEST_ASSERT(S.runs <= 10, "the writer parked through the mail instead of waking for it");
    TEST_ASSERT(S.cpu_ns < 20 * MS, "the loop did not spin during the 200 ms wait");
    TEST_ASSERT_EQ(S.depth, (size_t)21, "every message is still queued for after the write");
}

/* conn_peer_closed (the systemone parse's hang-up check) on a socket pair:
 * 0 while the client is there, also with a pipelined request unread
 * (which it must not consume); 1 once the client has closed. */
static void test_peer_closed(void) {
    int sv[2];
    TEST_ASSERT_EQ(socketpair(AF_UNIX, SOCK_STREAM, 0, sv), 0, "socketpair");
    TEST_ASSERT_EQ(conn_peer_closed(sv[0]), 0, "an idle client is there");
    TEST_ASSERT_EQ(write(sv[1], "GET", 3), 3, "the client sends more");
    TEST_ASSERT_EQ(conn_peer_closed(sv[0]), 0, "a client with a pipelined request is there");
    char b[8];
    TEST_ASSERT_EQ(read(sv[0], b, sizeof(b)), 3, "the check consumed nothing");
    close(sv[1]);
    TEST_ASSERT_EQ(conn_peer_closed(sv[0]), 1, "a client that closed is gone");
    close(sv[0]);
}

int main(void) {
    printf("=== conn_io fd waits ===\n");
    RUN_TEST(test_slow_write_with_mail_parks);
    RUN_TEST(test_peer_closed);
    TEST_SUMMARY();
}
#endif
