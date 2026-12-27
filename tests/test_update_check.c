/*
 * tests/test_update_check.c — Phase 38 update notifications: SemVer parsing
 * and precedence (incl. git-describe builds), release selection from a GitHub
 * /releases payload (drafts, channels), cache round trip + freshness, opt-outs,
 * error back-off keeping the last good answer, the CLI's checker (the
 * "update" xtc_svr as a child of the CLI app, cli/cli_app.h), and input validation.
 * Network is replaced by a fake fetcher. Part of TSAN_TESTS.
 */
#include "test_harness.h"
#include "update/semver.h"
#include "update/update_check.h"
#include "cli/cli_app.h"
#include "memory/mapped_file.h"
#include "api/json_fields.h"
#include "runtime/file_io.h"
#include "runtime/xtc_rt.h"
#include <stdatomic.h>
#include <sys/stat.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
#if defined(_WIN32)
#include <windows.h>
#include <tlhelp32.h>
#include <xtc_fs.h>
#pragma comment(lib, "user32")
#endif

static void test_semver(void) {
    SemVer a, b;
    TEST_ASSERT_EQ(semver_parse("v1.2.3", &a), 0, "v-prefixed release");
    TEST_ASSERT(a.major == 1 && a.minor == 2 && a.patch == 3 && !a.pre[0], "fields");
    TEST_ASSERT_EQ(semver_parse("0.1.0-rc.1", &a), 0, "pre-release");
    TEST_ASSERT(strcmp(a.pre, "rc.1") == 0, "pre identifiers");
    TEST_ASSERT_EQ(semver_parse("v0.1.0-4-gabc123", &a), 0, "git describe");
    TEST_ASSERT(a.commits_ahead == 4 && !a.pre[0], "describe distance, not a pre-release");
    TEST_ASSERT_EQ(semver_parse("v0.1.0-4-gabc123-dirty", &a), 0, "describe dirty");
    TEST_ASSERT_EQ(semver_parse("v1.0.0-rc.1-2-gdeadbee", &a), 0, "describe on a pre-release");
    TEST_ASSERT(strcmp(a.pre, "rc.1") == 0 && a.commits_ahead == 2, "pre kept, distance split off");
    TEST_ASSERT_EQ(semver_parse("1.2.3+build.7", &a), 0, "build metadata ignored");
    TEST_ASSERT(semver_parse("e95dd94-dirty", &a) != 0, "commit hash is not a version");
    TEST_ASSERT(semver_parse("dev", &a) != 0, "dev is not a version");
    TEST_ASSERT(semver_parse("1.2", &a) != 0, "two components rejected");
    TEST_ASSERT(semver_parse("1.2.3-", &a) != 0, "empty pre rejected");

    /* SemVer 2.0 §11 precedence chain. */
    const char *chain[] = { "1.0.0-alpha", "1.0.0-alpha.1", "1.0.0-alpha.beta", "1.0.0-beta",
                            "1.0.0-beta.2", "1.0.0-beta.11", "1.0.0-rc.1", "1.0.0", "1.0.1", "1.1.0", "2.0.0" };
    int ok = 1;
    for (size_t i = 0; i + 1 < sizeof(chain) / sizeof(chain[0]); i++) {
        semver_parse(chain[i], &a);
        semver_parse(chain[i + 1], &b);
        if (semver_cmp(&a, &b) >= 0 || semver_cmp(&b, &a) <= 0) ok = 0;
    }
    TEST_ASSERT(ok, "SemVer precedence chain");
    char buf[48];
    semver_parse("v3.4.5-rc.2", &a);
    semver_format(&a, buf, sizeof(buf));
    TEST_ASSERT(strcmp(buf, "3.4.5-rc.2") == 0, "format");
}

static const char *RELEASES =
    "[{\"tag_name\":\"v0.3.0\",\"draft\":true,\"prerelease\":false,\"html_url\":\"https://x/d\"},"
    " {\"tag_name\":\"v0.2.0-rc.1\",\"draft\":false,\"prerelease\":true,"
    "  \"html_url\":\"https://github.com/o/r/releases/tag/v0.2.0-rc.1\",\"published_at\":\"2026-10-01T00:00:00Z\","
    "  \"body\":\"notes with \\\"quotes\\\", [brackets] and {braces}\",\"assets\":[{\"name\":\"a\"}]},"
    " {\"tag_name\":\"v0.1.1\",\"draft\":false,\"prerelease\":false,"
    "  \"html_url\":\"https://github.com/o/r/releases/tag/v0.1.1\",\"published_at\":\"2026-09-01T00:00:00Z\"},"
    " {\"tag_name\":\"nightly\",\"draft\":false,\"prerelease\":true,\"html_url\":\"https://x/n\"},"
    " {\"tag_name\":\"v0.1.0\",\"draft\":false,\"prerelease\":false,\"html_url\":\"javascript:alert(1)\"}]";

static void test_pick_latest(void) {
    UpdateInfo u;
    memset(&u, 0, sizeof(u));
    TEST_ASSERT_EQ(update_pick_latest(RELEASES, "v0.1.0", UPDATE_CHANNEL_AUTO, &u), 0, "parse releases");
    TEST_ASSERT(strcmp(u.latest, "v0.2.0-rc.1") == 0, "auto on 0.x includes pre-releases, skips drafts");
    TEST_ASSERT_EQ(u.status, UPDATE_STATUS_AVAILABLE, "newer -> available");
    TEST_ASSERT(u.latest_prerelease, "flagged pre-release");
    TEST_ASSERT(strcmp(u.published, "2026-10-01T00:00:00Z") == 0, "published_at");

    memset(&u, 0, sizeof(u));
    update_pick_latest(RELEASES, "v0.1.0", UPDATE_CHANNEL_STABLE, &u);
    TEST_ASSERT(strcmp(u.latest, "v0.1.1") == 0, "stable channel skips pre-releases");

    memset(&u, 0, sizeof(u));
    update_pick_latest(RELEASES, "v0.2.0-rc.1-3-gabc1234", UPDATE_CHANNEL_AUTO, &u);
    TEST_ASSERT_EQ(u.status, UPDATE_STATUS_UP_TO_DATE, "build past the latest tag is up to date");

    memset(&u, 0, sizeof(u));
    update_pick_latest(RELEASES, "e95dd94-dirty", UPDATE_CHANNEL_AUTO, &u);
    TEST_ASSERT_EQ(u.status, UPDATE_STATUS_UNKNOWN, "dev build: latest known, status unknown");
    TEST_ASSERT(u.latest[0] != '\0', "latest still reported for dev builds");

    memset(&u, 0, sizeof(u));
    update_pick_latest("[{\"tag_name\":\"v0.1.0\",\"html_url\":\"javascript:alert(1)\"}]", "v0.0.1",
                       UPDATE_CHANNEL_AUTO, &u);
    TEST_ASSERT(u.url[0] == '\0', "non-https release URL dropped");
    TEST_ASSERT(update_pick_latest("{\"message\":\"rate limited\"}", "v0.1.0", 0, &u) != 0, "non-array rejected");
    TEST_ASSERT_EQ(update_pick_latest("[]", "v0.1.0", 0, &u), 0, "empty list ok");
    TEST_ASSERT_EQ(u.status, UPDATE_STATUS_UNKNOWN, "no releases -> unknown");
}

static void test_validation_and_env(void) {
    TEST_ASSERT(update_repo_valid("gregburd/davros"), "repo ok");
    TEST_ASSERT(!update_repo_valid("a/b/c"), "extra slash");
    TEST_ASSERT(!update_repo_valid("/b"), "empty owner");
    TEST_ASSERT(!update_repo_valid("a/b;rm -rf"), "shell chars");
    TEST_ASSERT(!update_repo_valid("../etc"), "dot-dot");
    TEST_ASSERT(update_api_base_valid("https://api.github.com"), "api ok");
    TEST_ASSERT(!update_api_base_valid("http://api.github.com"), "plain http refused");
    TEST_ASSERT(!update_api_base_valid("https://a b"), "whitespace refused");
    TEST_ASSERT_EQ(update_channel_parse("stable"), UPDATE_CHANNEL_STABLE, "channel parse");
    TEST_ASSERT_EQ(update_channel_parse("nope"), -1, "bad channel");

    unsetenv("DAVROS_NO_UPDATE_CHECK"); unsetenv("DO_NOT_TRACK"); unsetenv("CI");
    TEST_ASSERT(update_env_opt_out() == NULL, "no opt-out env");
    setenv("CI", "true", 1);
    TEST_ASSERT(update_env_opt_out() && strcmp(update_env_opt_out(), "CI") == 0, "CI disables");
    setenv("CI", "0", 1);
    TEST_ASSERT(update_env_opt_out() == NULL, "CI=0 does not");
    unsetenv("CI");
    setenv("DAVROS_NO_UPDATE_CHECK", "1", 1);
    TEST_ASSERT(update_env_opt_out() != NULL, "DAVROS_NO_UPDATE_CHECK disables");
    unsetenv("DAVROS_NO_UPDATE_CHECK");

    /* Pre-existing JSON parser bug found here: trailing backslash read past the NUL. */
    char *v = json_field_string("{\"a\":\"x\\", "a");
    TEST_ASSERT(v == NULL, "unterminated escape rejected without over-read");
    free(v);
}

/* ---- fake network ---- */
static atomic_int g_fetches;   /* the CLI checker's fetch counts on a pool thread */
static int g_fail;
/* The CLI checker's fetch (on a blocking-pool thread) stays in flight while
 * g_hold is set, for 5 s at most. */
static atomic_int g_hold;
static char g_seen_url[400], g_seen_ua[128];

static int fake_fetch(const char *url, int timeout_s, const char *ua, char **body) {
    (void)timeout_s;
    const int64_t let_go = xtc_clock_mono() + 5LL * 1000000000LL;
    while (atomic_load(&g_hold) && xtc_clock_mono() < let_go) {
        struct timespec ts = { 0, 10L * 1000000L };
        nanosleep(&ts, NULL);
    }
    atomic_fetch_add(&g_fetches, 1);
    snprintf(g_seen_url, sizeof(g_seen_url), "%s", url);
    snprintf(g_seen_ua, sizeof(g_seen_ua), "%s", ua);
    if (g_fail) { *body = NULL; return -1; }
    *body = strdup(RELEASES);
    return *body ? 0 : -1;
}

static char g_dir[256];

static void setup_opts(UpdateOptions *o) {
    update_options_default(o);
    snprintf(o->repo, sizeof(o->repo), "o/r");
    snprintf(o->cache_path, sizeof(o->cache_path), "%s/sub/update-check", g_dir);
}

static void test_check_and_cache(void) {
    UpdateOptions o;
    UpdateInfo u;
    setup_opts(&o);
    update_set_fetcher(fake_fetch);
    g_fetches = 0; g_fail = 0;

    TEST_ASSERT_EQ(update_check(&o, "v0.1.0", 0, &u), 0, "first check");
    TEST_ASSERT_EQ(g_fetches, 1, "fetched once");
    TEST_ASSERT(strstr(g_seen_url, UPDATE_DEFAULT_API_BASE "/repos/o/r/releases") == g_seen_url, "releases URL");
    TEST_ASSERT(strcmp(g_seen_ua, "davros/v0.1.0") == 0, "UA carries only the version");
    TEST_ASSERT_EQ(u.status, UPDATE_STATUS_AVAILABLE, "available");
    TEST_ASSERT(xtc_fs_exists(o.cache_path), "cache written (parent dirs created)");

    TEST_ASSERT_EQ(update_check(&o, "v0.1.0", 0, &u), 0, "second check");
    TEST_ASSERT_EQ(g_fetches, 1, "served from cache within the interval");
    TEST_ASSERT(u.from_cache && strcmp(u.latest, "v0.2.0-rc.1") == 0, "cached answer");

    TEST_ASSERT_EQ(update_check(&o, "v0.2.0-rc.1", 0, &u), 0, "after upgrading");
    TEST_ASSERT_EQ(u.status, UPDATE_STATUS_UP_TO_DATE, "status recomputed vs new current, no fetch");
    TEST_ASSERT_EQ(g_fetches, 1, "still no fetch");

    o.channel = UPDATE_CHANNEL_STABLE;
    update_check(&o, "v0.1.0", 0, &u);
    TEST_ASSERT_EQ(g_fetches, 2, "channel change invalidates the cache");
    TEST_ASSERT(strcmp(u.latest, "v0.1.1") == 0, "stable answer");

    g_fail = 1;
    update_check(&o, "v0.1.0", 1, &u);
    TEST_ASSERT_EQ(g_fetches, 3, "forced check fetches");
    TEST_ASSERT(u.error[0] && strcmp(u.latest, "v0.1.1") == 0, "failure keeps the last good answer");
    TEST_ASSERT_EQ(u.status, UPDATE_STATUS_AVAILABLE, "known update stays visible offline");
    update_check(&o, "v0.1.0", 0, &u);
    TEST_ASSERT_EQ(g_fetches, 3, "failed check backs off");

    o.enabled = 0;
    update_check(&o, "v0.1.0", 0, &u);
    TEST_ASSERT_EQ(u.status, UPDATE_STATUS_DISABLED, "--no-update-check");
    TEST_ASSERT_EQ(g_fetches, 3, "disabled never fetches");
    o.enabled = 1;
    o.interval_hours = 0;
    update_check(&o, "v0.1.0", 0, &u);
    TEST_ASSERT_EQ(u.status, UPDATE_STATUS_DISABLED, "--update-interval 0");

    char notice[512];
    memset(&u, 0, sizeof(u));
    update_pick_latest(RELEASES, "v0.1.0", UPDATE_CHANNEL_AUTO, &u);
    update_format_notice(&u, notice, sizeof(notice));
    TEST_ASSERT(strstr(notice, "v0.1.0 -> v0.2.0-rc.1") && strstr(notice, "--no-update-check"), "notice text");
    u.status = UPDATE_STATUS_UP_TO_DATE;
    update_format_notice(&u, notice, sizeof(notice));
    TEST_ASSERT(notice[0] == '\0', "silent when up to date");
}

#if defined(__linux__)
/* The update check's curl inherits no descriptor beyond stdin, stdout and
 * stderr. A fake curl first on PATH lists /proc/self/fd while this
 * process holds a file open through xtc_fs_open, then answers an empty
 * release list. */
static void test_curl_inherits_no_fd(void) {
    char bin[300], curl[320], seen[320], held[320], path_env[4096];
    snprintf(bin, sizeof(bin), "%s/bin", g_dir);
    snprintf(curl, sizeof(curl), "%s/curl", bin);
    snprintf(seen, sizeof(seen), "%s/curl-fds", g_dir);
    snprintf(held, sizeof(held), "%s/held-open", g_dir);
    davros_mkdir_parents(curl);
    FILE *f = fopen(curl, "w");
    TEST_ASSERT(f != NULL, "write the fake curl");
    if (!f) return;
    fprintf(f, "#!/bin/sh\nls -l /proc/self/fd > '%s' 2>&1\necho '[]'\n", seen);
    fclose(f);
    TEST_ASSERT_EQ(chmod(curl, 0700), 0, "make it executable");
    f = fopen(held, "w");
    if (f) fclose(f);
    int fd = -1;
    TEST_ASSERT(xtc_fs_open(held, XTC_FS_READ, &fd) == XTC_OK, "hold a file open (xtc_fs_open)");
    const char *old = getenv("PATH");
    char *saved = old ? strdup(old) : NULL;
    snprintf(path_env, sizeof(path_env), "%s:%s", bin, old ? old : "/usr/bin:/bin");
    setenv("PATH", path_env, 1);
    update_set_fetcher(NULL);   /* the real one: curl from PATH */
    UpdateOptions o;
    UpdateInfo u;
    setup_opts(&o);
    snprintf(o.cache_path, sizeof(o.cache_path), "%s/fd-cache", g_dir);
    TEST_ASSERT_EQ(update_check(&o, "v0.1.0", 1, &u), 0, "the check ran the fake curl");
    if (saved) setenv("PATH", saved, 1); else unsetenv("PATH");
    free(saved);
    (void)xtc_fs_close(fd);
    char *list = NULL;
    TEST_ASSERT(davros_file_read(seen, 1 << 16, &list, NULL) == 0 && list, "curl listed its fds");
    TEST_ASSERT(list && !strstr(list, "held-open"), "curl does not hold the server's open file");
    int extra = 0;
    for (const char *p = list; p && (p = strstr(p, " -> ")) != NULL; p += 4) {
        /* "lr-x------ 1 u g 64 date N -> target": the number before " -> ". */
        const char *q = p;
        while (q > list && q[-1] != ' ') q--;
        int n = atoi(q);
        if (n > 2 && !strstr(p, "/proc/")) extra++;   /* ls's own /proc/self/fd is fd 3 */
    }
    if (extra) printf("    curl's fds:\n%s", list);
    TEST_ASSERT_EQ(extra, 0, "curl holds nothing past stdin, stdout and stderr");
    free(list);
}
#endif

/* The CLI app's mode (the user's generation; arg: the update server).
 * With g_mode_until_checked it returns once the server's check has ended
 * (10 s at most), else at once. */
static int g_mode_until_checked;
static int idle_mode(CliApp *app, void *arg) {
    (void)app;
    const int64_t give_up = xtc_clock_mono() + 10LL * 1000000000LL;
    while (g_mode_until_checked && xtc_clock_mono() < give_up) {
        UpdateInfo ui;
        int checking = 1;
        if (update_svr_get((UpdateSvr *)arg, 0, 1000000000LL, &ui, NULL, &checking) == 0 &&
            !checking && ui.status != UPDATE_STATUS_UNKNOWN)
            break;
        (void)xtc_proc_sleep(20LL * 1000000LL);
    }
    return 7;
}

/* One CLI run with the update server: its answer when the mode returned. */
static int cli_run(const UpdateOptions *o, UpdateInfo *u) {
    static UpdateSvr svr;
    update_svr_init(&svr, o, "v0.1.0");
    CliAppModel m;
    memset(&m, 0, sizeof(m));
    m.update = &svr;
    m.update_info = u;
    return cli_app_run(&m, idle_mode, &svr);
}

static void test_cli_checker(void) {
    UpdateOptions o;
    UpdateInfo u;
    setup_opts(&o);
    snprintf(o.cache_path, sizeof(o.cache_path), "%s/cli-cache", g_dir);
    unlink(o.cache_path);
    update_set_fetcher(fake_fetch);
    g_fetches = 0; g_fail = 0;
    TEST_ASSERT_EQ(davros_rt_init(), 0, "runtime");

    /* Stale cache: the check starts at once. A run that ends while it waits
     * on the network says nothing and does not wait for it: the fetch is
     * held open here until the run has returned. */
    g_mode_until_checked = 0;
    atomic_store(&g_hold, 1);
    TEST_ASSERT_EQ(cli_run(&o, &u), 7, "the mode's exit code");
    TEST_ASSERT_EQ(u.status, UPDATE_STATUS_UNKNOWN, "no answer yet");
    TEST_ASSERT_EQ(atomic_load(&g_fetches), 0, "the check in flight is not waited for");
    atomic_store(&g_hold, 0);
    int64_t give_up = xtc_clock_mono() + 10LL * 1000000000LL;
    while (g_fetches == 0 && xtc_clock_mono() < give_up) {
        struct timespec ts = { 0, 50L * 1000000L };
        nanosleep(&ts, NULL);
    }
    TEST_ASSERT_EQ(g_fetches, 1, "it fetched in the background");
    /* The fetcher counts before it returns; the background check writes the
     * cache after that. Unlinked before the write, the cache came back and
     * the next run answered from it (meh, 2026-11-30: 5 runs in 10). */
    give_up = xtc_clock_mono() + 10LL * 1000000000LL;
    while (!xtc_fs_exists(o.cache_path) && xtc_clock_mono() < give_up) {
        struct timespec ts = { 0, 50L * 1000000L };
        nanosleep(&ts, NULL);
    }
    TEST_ASSERT(xtc_fs_exists(o.cache_path), "the background check wrote the cache");

    /* A run long enough for the check: its answer. */
    unlink(o.cache_path);
    g_mode_until_checked = 1;
    TEST_ASSERT_EQ(cli_run(&o, &u), 7, "second run");
    TEST_ASSERT_EQ(u.status, UPDATE_STATUS_AVAILABLE, "the check's answer");
    TEST_ASSERT_EQ(g_fetches, 2, "one fetch more");

    /* Fresh cache: answered from it, no fetch. */
    g_mode_until_checked = 0;
    TEST_ASSERT_EQ(cli_run(&o, &u), 7, "third run");
    TEST_ASSERT(u.from_cache && u.status == UPDATE_STATUS_AVAILABLE, "cached answer without network");
    TEST_ASSERT_EQ(g_fetches, 2, "still two fetches");
    davros_rt_shutdown();
    update_set_fetcher(NULL);
}

#if defined(_WIN32)
/* The real fetcher on Windows (curl.exe through xtc_osproc): a check of an
 * address nothing answers on fails within curl's --max-time, reports an
 * error, and leaves no temp file behind. */
static int count_update_temps(void) {
    char dir[512], pat[600];
    if (xtc_fs_tmpdir(dir, sizeof(dir)) != XTC_OK) return -1;
    snprintf(pat, sizeof(pat), "%s\\davros-update-*", dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    int n = 0;
    do n++; while (FindNextFileA(h, &fd));
    FindClose(h);
    return n;
}

static void test_curl_fetch_windows(void) {
    UpdateOptions o;
    UpdateInfo u;
    setup_opts(&o);
    snprintf(o.cache_path, sizeof(o.cache_path), "%s/win-cache", g_dir);
    snprintf(o.api_base, sizeof(o.api_base), "https://10.255.255.1");
    o.timeout_s = 2;
    update_set_fetcher(NULL);   /* the real one: System32\curl.exe */
    int before = count_update_temps();
    int64_t t0 = xtc_clock_mono();
    int rc = update_check(&o, "v0.1.0", 1, &u);
    int64_t ms = (xtc_clock_mono() - t0) / 1000000;
    printf("    check of an unreachable host: rc %d, status %s, %lld ms\n", rc,
           update_status_name(u.status), (long long)ms);
    TEST_ASSERT(rc == 0 && u.status == UPDATE_STATUS_ERROR, "an unreachable host is an error");
    TEST_ASSERT(ms >= 1500 && ms < 10000, "curl ran and its --max-time ended it");
    TEST_ASSERT_EQ(count_update_temps(), before, "no temp file left behind");
}

/* The detached half of test_curl_no_window: a check of an unreachable host
 * from a process with no console of its own, as a service or a detached
 * server runs one. Exits 0 when the check reported its error. */
static int detached_check(void) {
    UpdateOptions o;
    UpdateInfo u;
    setup_opts(&o);
    snprintf(o.api_base, sizeof(o.api_base), "https://10.255.255.1");
    o.timeout_s = 2;
    update_set_fetcher(NULL);
    int rc = update_check(&o, "v0.1.0", 1, &u);
    (void)tn_test_rmtree(g_dir);
    return rc == 0 && u.status == UPDATE_STATUS_ERROR ? 0 : 1;
}

/* The pid of a running child of `parent` named `name`, or 0 if none. */
static DWORD child_pid(DWORD parent, const wchar_t *name) {
    HANDLE s = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
    if (s == INVALID_HANDLE_VALUE) return 0;
    PROCESSENTRY32W e;
    e.dwSize = sizeof(e);
    DWORD pid = 0;
    for (BOOL ok = Process32FirstW(s, &e); ok && !pid; ok = Process32NextW(s, &e))
        if (e.th32ParentProcessID == parent && _wcsicmp(e.szExeFile, name) == 0)
            pid = e.th32ProcessID;
    CloseHandle(s);
    return pid;
}

typedef struct {
    DWORD pids[2];   /* curl, and its console host if it has one */
    int   n;
    int   windows;   /* top-level windows those own, shown or not */
} CurlWindows;

static BOOL CALLBACK count_curl_window(HWND h, LPARAM lp) {
    CurlWindows *c = (CurlWindows *)lp;
    DWORD pid = 0;
    (void)GetWindowThreadProcessId(h, &pid);
    for (int i = 0; i < c->n; i++)
        if (pid == c->pids[i]) c->windows++;
    return TRUE;
}

/* A davros with no console gives curl a console but no window: this binary
 * again, started DETACHED_PROCESS, runs a check (detached_check), and while
 * its curl runs we count the windows curl and its conhost.exe own. Without
 * CREATE_NO_WINDOW Windows makes curl a new console with a window. */
static void test_curl_no_window(void) {
    char self[MAX_PATH], cmd[MAX_PATH + 32];
    if (GetModuleFileNameA(NULL, self, MAX_PATH) == 0) {
        TEST_ASSERT(0, "this test's own path");
        return;
    }
    snprintf(cmd, sizeof(cmd), "\"%s\" --detached-check", self);
    STARTUPINFOA si;
    memset(&si, 0, sizeof(si));
    si.cb = sizeof(si);
    PROCESS_INFORMATION pi;
    if (!CreateProcessA(NULL, cmd, NULL, NULL, FALSE, DETACHED_PROCESS, NULL, NULL, &si, &pi)) {
        TEST_ASSERT(0, "start the detached checker");
        return;
    }
    CloseHandle(pi.hThread);
    int seen = 0, windows = 0, polls = 0;
    while (WaitForSingleObject(pi.hProcess, 10) == WAIT_TIMEOUT && ++polls < 3000) {
        CurlWindows c = {{0}, 0, 0};
        DWORD curl = child_pid(pi.dwProcessId, L"curl.exe");
        if (!curl) continue;
        seen = 1;
        c.pids[c.n++] = curl;
        DWORD host = child_pid(curl, L"conhost.exe");
        if (host) c.pids[c.n++] = host;
        (void)EnumWindows(count_curl_window, (LPARAM)&c);
        if (c.windows > windows) windows = c.windows;
    }
    DWORD code = 1;
    if (polls >= 3000) (void)TerminateProcess(pi.hProcess, 1);
    (void)GetExitCodeProcess(pi.hProcess, &code);
    CloseHandle(pi.hProcess);
    printf("    detached check: exit %lu, curl seen %d, its windows %d\n", (unsigned long)code,
           seen, windows);
    TEST_ASSERT_EQ(code, 0, "the detached check ran and reported the error");
    TEST_ASSERT(seen, "the detached check ran curl");
    TEST_ASSERT_EQ(windows, 0, "curl's console has no window");
}
#endif

/* The CLI app's mode for test_cli_reads_in: whether the MoE layers would
 * still ask the OS to read ahead (arg: an int). */
static int hints_mode(CliApp *app, void *arg) {
    (void)app;
    *(int *)arg = mapped_file_hints_wanted();
    return 0;
}

/* cli_app_run reads the mapped files in before the mode runs: every CLI
 * mode that runs a forward pass (a prompt, the REPL, --perplexity, --embed,
 * --imatrix-collect, --eval-vectors) starts there, with its context sized.
 * Off Linux the open leaves the file to that call; without it the hints
 * stay on for the life of the process. */
static void test_cli_reads_in(void) {
    const char *path = tn_test_tmp("tn_test_cli_read_in.bin");
    FILE *f = fopen(path, "wb");
    char page[4096];
    memset(page, 7, sizeof(page));
    TEST_ASSERT(f && fwrite(page, 1, sizeof(page), f) == sizeof(page), "cli: file written");
    if (f) fclose(f);
    setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);
    MappedFile mf;
    TEST_ASSERT(mapped_file_open(&mf, path) == TN_OK, "cli: mapped");
#if !defined(__linux__)
    TEST_ASSERT(mapped_file_hints_wanted(), "cli: the open alone reads nothing in");
#endif
    int wanted = -1;
    CliAppModel m;
    memset(&m, 0, sizeof(m));
    TEST_ASSERT_EQ(davros_rt_init(), 0, "runtime");
    TEST_ASSERT_EQ(cli_app_run(&m, hints_mode, &wanted), 0, "cli: the mode ran");
    TEST_ASSERT_EQ(wanted, 0, "cli: the mapped files are read in before the mode runs");
    davros_rt_shutdown();
    mapped_file_close(&mf);
    unsetenv("DAVROS_TEST_FREE_RAM");
    remove(path);
}

int main(int argc, char **argv) {
    const char *t = getenv("TMPDIR");
    snprintf(g_dir, sizeof(g_dir), "%s/davros-upd-%d", (t && *t) ? t : "/tmp", (int)getpid());
#if defined(_WIN32)
    if (argc > 1 && strcmp(argv[1], "--detached-check") == 0) return detached_check();
#else
    (void)argc;
    (void)argv;
#endif
    printf("=== Update Check (Phase 38) Tests ===\n");
    RUN_TEST(test_semver);
    RUN_TEST(test_pick_latest);
    RUN_TEST(test_validation_and_env);
    RUN_TEST(test_check_and_cache);
    RUN_TEST(test_cli_checker);
    RUN_TEST(test_cli_reads_in);
#if defined(__linux__)
    RUN_TEST(test_curl_inherits_no_fd);
#endif
#if defined(_WIN32)
    RUN_TEST(test_curl_fetch_windows);
    RUN_TEST(test_curl_no_window);
#endif
    if (tn_test_rmtree(g_dir) != 0) { /* best effort */ }
    TEST_SUMMARY();
}
