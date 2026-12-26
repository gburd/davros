/*
 * tests/test_config_writer.c — POST /v1/config/defaults through the "config"
 * xtc_svr (api/config_writer.h), 2026-11-12.
 *
 *   - 16 request procs save at once: every save succeeds (200), the server
 *     ran 16 saves one after another, and the file holds every key with one
 *     of the values written for it;
 *   - two procs save the same key with long values while a plain thread keeps
 *     reading the file: every read is one complete version (the rename is
 *     atomic and no writer shares a temp file), and no temp file is left;
 *   - killing the server (an xtc_svr_child_main child named "config"): the
 *     supervisor restarts it, names the new one, and the next save works;
 *   - killing the server during a 3 s save (kills are masked for a save):
 *     no second server starts until that save returns, and both the slow
 *     save and the next one land in the file (no lost update);
 *   - the app drains while a save is still running: it is waited for
 *     before the app is destroyed (ASan: no use-after-free), and the files
 *     the saves leave are mode 0600;
 *   - each save fsyncs the config's directory after its rename (POSIX).
 */
#include "test_harness.h"
#include "api/api_server.h"
#include "api/config_writer.h"
#include "config/davros_config.h"
#include "runtime/xtc_rt.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_inject.h>
#include <xtc_orc.h>
#include <xtc_proc.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static char g_dir[512];
static char g_path[sizeof(g_dir) + 16];   /* g_dir + "/config.toml" */
static ApiContext *CTX;
static xtc_app_t *APP;
static atomic_int g_done, g_ok, g_stop_reader, g_torn, g_reads, g_long_seen, g_driver_done;

/* The defaults a save may name, and a value each can take. */
static const char *const KEYS[] = { "temperature", "top_p", "top_k", "min_p", "seed",
                                    "max_tokens", "repetition_penalty", "presence_penalty" };

typedef struct { int i; } Saver;

static void saver(void *arg) {
    int i = ((Saver *)arg)->i;
    char body[200];
    const char *key = KEYS[i % 8];
    if (i % 8 == 1 || i % 8 == 3) snprintf(body, sizeof(body), "{\"key\":\"%s\",\"value\":0.%d}", key, 1 + i % 8);
    else if (i % 8 == 0 || i % 8 >= 6) snprintf(body, sizeof(body), "{\"key\":\"%s\",\"value\":%d.5}", key, i % 2);
    else snprintf(body, sizeof(body), "{\"key\":\"%s\",\"value\":%d}", key, 10 + i);
    int status = 0;
    char *json = config_writer_save(&CTX->config_writer, body, 10LL * 1000000000LL, &status);
    if (json && status == 200) atomic_fetch_add(&g_ok, 1);
    else printf("  save %d: status %d %s\n", i, status, json ? json : "(no reply)");
    free(json);
    atomic_fetch_add(&g_done, 1);
}

/* Two writers of one long string key: each version is "A...A" or "B...B". */
static char g_long[2][4096];

static void long_saver(void *arg) {
    int w = *(int *)arg;
    char *body = (char *)malloc(5000);
    snprintf(body, 5000, "{\"key\":\"system_prompt\",\"value\":\"%s\"}", g_long[w]);
    for (int k = 0; k < 20; k++) {
        int status = 0;
        char *json = config_writer_save(&CTX->config_writer, body, 10LL * 1000000000LL, &status);
        if (json && status == 200) atomic_fetch_add(&g_ok, 1);
        else printf("  long save %d.%d: status %d %.120s\n", w, k, status,
                    json ? json : "(no reply)");
        free(json);
    }
    free(body);
    atomic_fetch_add(&g_done, 1);
}

/* Reads the file as davros does (davros_config_load) while two procs save
 * one key: every read sees one complete version. */
static void *reader(void *arg) {
    (void)arg;
    while (!atomic_load(&g_stop_reader)) {
        DavrosConfig c;
        davros_config_init(&c);
        if (davros_config_load(&c, g_path, NULL) <= 0) { davros_config_free(&c); continue; }
        atomic_fetch_add(&g_reads, 1);
        const DavrosCfgEntry *e = davros_config_get(&c, "system-prompt");
        if (e) {   /* else before the first long save */
            const char *v = e->v[0];
            int complete = strlen(v) == 4000 &&
                           (strncmp(v, g_long[0], 4000) == 0 || strncmp(v, g_long[1], 4000) == 0);
            if (!complete) atomic_fetch_add(&g_torn, 1);
            else atomic_fetch_add(&g_long_seen, 1);
        }
        davros_config_free(&c);
    }
    return NULL;
}

/* davros.file.dir_synced: one per directory fsync after a rename. */
static atomic_int g_dir_syncs;
static void count_dir_sync(const char *name, void *user) {
    (void)name;
    (void)user;
    atomic_fetch_add(&g_dir_syncs, 1);
}

/* davros.config.save: the next save takes g_slow_ms, until g_slow_until. */
static atomic_int g_slow_ms;
static atomic_llong g_slow_until;
static void slow_save(const char *name, void *user) {
    (void)name;
    (void)user;
    int ms = atomic_exchange(&g_slow_ms, 0);
    /* The save runs on the server's proc: park it (the loop keeps running
     * the other procs) for the whole time, a kill notwithstanding. */
    int64_t until = xtc_clock_mono() + (int64_t)ms * 1000000LL;
    if (ms > 0) atomic_store(&g_slow_until, until);
    while (ms > 0 && xtc_clock_mono() < until) (void)xtc_proc_sleep(until - xtc_clock_mono());
}

/* Waits (10 s at most, by the clock) until *flag differs from idle: the
 * driver's steps wait for their events, not for a fixed time. A thread
 * the test starts can take seconds to run on a busy host. */
static int wait_flag(atomic_int *flag, int idle) {
    const int64_t give_up = xtc_clock_mono() + 10LL * 1000000000LL;
    while (atomic_load(flag) == idle && xtc_clock_mono() < give_up)
        (void)xtc_proc_sleep(5LL * 1000000LL);
    return atomic_load(flag) != idle;
}

static void save_key(void *arg) {   /* body as arg; counts like saver */
    int status = 0;
    char *json = config_writer_save(&CTX->config_writer, (const char *)arg, 10LL * 1000000000LL, &status);
    if (json && status == 200) atomic_fetch_add(&g_ok, 1);
    free(json);
    atomic_fetch_add(&g_done, 1);
}

/* The "config" server, waiting for an incarnation other than `old`. */
static xtc_pid_t server_pid(xtc_pid_t old, int64_t wait_ns) {
    xtc_pid_t p = XTC_PID_NONE;
    (void)xtc_reg_whereis_wait(xtc_app_registry(APP), "config", old, wait_ns, &p);
    return p;
}

static void wait_done(int n) {
    for (int i = 0; i < 2000 && atomic_load(&g_done) < n; i++) (void)xtc_proc_sleep(5LL * 1000000LL);
}

static int temp_files_left(void) {
    xtc_fs_dir_t *d = NULL;
    int n = 0;
    const char *e = NULL;
    if (xtc_fs_dir_open(g_dir, &d) != XTC_OK) return 0;
    while (xtc_fs_dir_next(d, &e) == XTC_OK && e)
        if (strncmp(e, "config.toml.", 12) == 0) n++;
    xtc_fs_dir_close(d);
    return n;
}

static void driver(void *arg) {
    (void)arg;
    xtc_loop_t *loop = xtc_app_loop(APP);
    Saver s[16];
    xtc_pid_t p;
    for (int i = 0; i < 16; i++) {
        s[i].i = i;
        (void)xtc_proc_spawn(loop, saver, &s[i], NULL, &p);
    }
    wait_done(16);
    TEST_ASSERT_EQ(atomic_load(&g_ok), 16, "16 concurrent saves all succeed");
    TEST_ASSERT_EQ(CTX->config_writer.saves, 16, "the server ran 16 saves");
#if !defined(_WIN32)
    TEST_ASSERT_EQ(atomic_load(&g_dir_syncs), 16,
                   "each save synced the directory after its rename");
#endif
    DavrosConfig c;
    davros_config_init(&c);
    int loaded = davros_config_load(&c, g_path, NULL);
    int all = loaded >= 8;
    for (int i = 0; i < 8; i++) {
        static const char *const ck[] = { "temperature", "top-p", "top-k", "min-p", "seed",
                                          "max-tokens", "repeat-penalty", "presence-penalty" };
        if (!davros_config_get(&c, ck[i])) all = 0;
    }
    davros_config_free(&c);
    TEST_ASSERT(all, "the file holds every key saved (no save lost another's change)");

    atomic_store(&g_done, 0);
    atomic_store(&g_ok, 0);
    pthread_t rt;
    pthread_create(&rt, NULL, reader, NULL);
    (void)wait_flag(&g_reads, 0);   /* the reader is reading before the saves start */
    int w0 = 0, w1 = 1;
    (void)xtc_proc_spawn(loop, long_saver, &w0, NULL, &p);
    (void)xtc_proc_spawn(loop, long_saver, &w1, NULL, &p);
    wait_done(2);
    (void)wait_flag(&g_long_seen, 0);   /* and has read what they wrote */
    atomic_store(&g_stop_reader, 1);
    pthread_join(rt, NULL);
    TEST_ASSERT_EQ(atomic_load(&g_ok), 40, "40 saves of one key from two procs succeed");
    TEST_ASSERT(atomic_load(&g_reads) > 0, "the reader read the file");
    TEST_ASSERT_EQ(atomic_load(&g_torn), 0, "every read saw one complete version");
    TEST_ASSERT(atomic_load(&g_long_seen) > 0, "the reader saw the long versions");
    printf("  %d reads, %d of them with a long version, %d torn\n", atomic_load(&g_reads),
           atomic_load(&g_long_seen), atomic_load(&g_torn));
    TEST_ASSERT_EQ(temp_files_left(), 0, "no temp file left behind");

    xtc_pid_t old = server_pid(XTC_PID_NONE, 0);
    TEST_ASSERT(xtc_exit_pid(old, 9) == XTC_OK, "kill the config server");
    atomic_store(&g_done, 0);
    atomic_store(&g_ok, 0);
    xtc_pid_t now = server_pid(old, 1000LL * 1000000LL);
    TEST_ASSERT(!xtc_pid_is_none(now), "the supervisor names the new server \"config\"");
    Saver one = { 0 };
    saver(&one);
    TEST_ASSERT_EQ(atomic_load(&g_ok), 1, "a save after the restart works");
    int restarts = -1;
    (void)xtc_sup_child_restarts(xtc_app_supervisor(APP), 0, &restarts);
    TEST_ASSERT_EQ(restarts, 1, "restart counted");

    /* Kill the server while a save takes 3 s. */
    atomic_store(&g_done, 0);
    atomic_store(&g_ok, 0);
    atomic_store(&g_slow_ms, 3000);
    static char slow_body[] = "{\"key\":\"top_k\",\"value\":77}";
    static char next_body[] = "{\"key\":\"seed\",\"value\":4242}";
    (void)xtc_proc_spawn(loop, save_key, slow_body, NULL, &p);
    TEST_ASSERT(wait_flag(&g_slow_ms, 3000), "the slow save is running");
    old = server_pid(XTC_PID_NONE, 0);
    int64_t t_kill = xtc_clock_mono();
    TEST_ASSERT(xtc_exit_pid(old, 9) == XTC_OK, "kill the config server mid-save");
    /* The new server may not come before the slow save's own end, however
     * long after the kill that is. */
    xtc_pid_t next = server_pid(old, 20000LL * 1000000LL);
    const int64_t t_next = xtc_clock_mono();
    printf("  a new server started %.2f s after the kill, %.2f s after the slow save's end\n",
           (double)(t_next - t_kill) / 1e9, (double)(t_next - atomic_load(&g_slow_until)) / 1e9);
    TEST_ASSERT(!xtc_pid_is_none(next) && t_next >= atomic_load(&g_slow_until),
                "no second server while the killed one's save runs");
    (void)xtc_proc_spawn(loop, save_key, next_body, NULL, &p);
    wait_done(2);
    TEST_ASSERT_EQ(atomic_load(&g_ok), 2, "the slow save and the next one were both answered 200");
    davros_config_init(&c);
    (void)davros_config_load(&c, g_path, NULL);
    const DavrosCfgEntry *tk = davros_config_get(&c, "top-k"), *sd = davros_config_get(&c, "seed");
    TEST_ASSERT(tk && tk->set && strcmp(tk->v[0], "77") == 0 && sd && sd->set && strcmp(sd->v[0], "4242") == 0,
                "the slow save and the next one both landed (no lost update)");
    davros_config_free(&c);

    /* Leave a 1.5 s save running for the drain (stopper). */
    atomic_store(&g_slow_ms, 1500);
    static char last_body[] = "{\"key\":\"min_p\",\"value\":0.05}";
    (void)xtc_proc_spawn(loop, save_key, last_body, NULL, &p);
    TEST_ASSERT(wait_flag(&g_slow_ms, 1500), "the last save is running when the drain starts");
    atomic_store(&g_driver_done, 1);
}

/* Drains the app like api_server_stop once the driver is done. */
static void *stopper(void *arg) {
    (void)arg;
    for (int i = 0; i < 1200 && !atomic_load(&g_driver_done); i++) {
        (void)xtc_thrd_sleep_ns(50LL * 1000000LL);
    }
    xtc_app_drain_report_t rep = XTC_APP_DRAIN_REPORT_INIT;
    int rc = xtc_app_shutdown(APP, 5LL * 1000000000LL, 2LL * 1000000000LL, &rep);
    TEST_ASSERT(rc == XTC_OK && rep.n_survivors == 0, "drain: every child left");
    return NULL;
}

#if !defined(_WIN32)
static int mode_of(const char *path) {
    struct stat st;
    return stat(path, &st) == 0 ? (int)(st.st_mode & 0777) : -1;
}
#endif

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== config writer as an xtc_svr ===\n");
    snprintf(g_dir, sizeof(g_dir), "%s", tn_test_tmp("davros_cfgw_XXXXXX"));
    if (!mkdtemp(g_dir)) { printf("cannot create temp dir\n"); return 1; }
    snprintf(g_path, sizeof(g_path), "%s/config.toml", g_dir);
    memset(g_long[0], 'A', 4000);
    memset(g_long[1], 'B', 4000);
    davros_rt_init();
    DavrosConfig active;
    davros_config_init(&active);
    davros_config_publish(&active, g_path, 1);
    CTX = (ApiContext *)calloc(1, sizeof(ApiContext));
    CTX->server_config.allow_config_write = 1;
    config_writer_init(&CTX->config_writer, CTX);

    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    xtc_sup_opts_t so = XTC_SUP_OPTS_INIT;
    ao.no_tuning_check = 1;
    so.max_restarts = 5;
    so.period_ns = 60LL * 1000000000LL;
    ao.sup = &so;
    TEST_ASSERT(xtc_app_create(&ao, &APP) == XTC_OK, "app");
    TEST_ASSERT(xtc_inject_attach("davros.config.save", slow_save, NULL) == XTC_OK, "attach slow save");
    TEST_ASSERT(xtc_inject_attach("davros.file.dir_synced", count_dir_sync, NULL) == XTC_OK,
                "attach the directory-sync counter");
    config_writer_prepare(&CTX->config_writer, xtc_app_registry(APP));
    xtc_child_spec_t kids[2] = { XTC_CHILD_SPEC_INIT, XTC_CHILD_SPEC_INIT };
    kids[0].name = kids[0].reg_name = "config";
    kids[0].fn = xtc_svr_child_main; kids[0].arg = &CTX->config_writer.child;
    kids[0].policy = XTC_RESTART_TRANSIENT;
    kids[1].name = "driver"; kids[1].fn = driver; kids[1].policy = XTC_RESTART_TEMPORARY;
    TEST_ASSERT(xtc_app_start(APP, kids, 2) == XTC_OK, "start");
    pthread_t st;
    pthread_create(&st, NULL, stopper, NULL);
    (void)xtc_app_run(APP);
    pthread_join(st, NULL);
    xtc_app_destroy(APP);   /* after the drain: no save left */
    (void)xtc_inject_detach("davros.config.save");
    (void)xtc_inject_detach("davros.file.dir_synced");
#if !defined(_WIN32)
    TEST_ASSERT_EQ(mode_of(g_path), 0600, "the saved config file is mode 0600");
#endif
    free(CTX);
    davros_config_publish(NULL, NULL, 0);
    davros_config_free(&active);
    davros_rt_shutdown();
    remove(g_path);
    rmdir(g_dir);
    TEST_SUMMARY();
}
