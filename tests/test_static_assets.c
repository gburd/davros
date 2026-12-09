/*
 * tests/test_static_assets.c
 *
 * Phase 22.2 — web UI asset manifest lookup/SPA-fallback logic.
 * Uses a hand-written 2-entry fake manifest, NOT the real embedded webui
 * bundle — keeps this test independent of whatever happens to be built
 * into src/api/webui_bundle_generated.c at any given time, and keeps
 * `make test` Node-free.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "api/static_assets.h"
#include "runtime/xtc_rt.h"
#include "core/compat.h"

#include <xtc.h>
#include <xtc_fs.h>
#include <xtc_loop.h>
#include <xtc_net.h>
#include <xtc_proc.h>

#if defined(_WIN32)
#include <winsock2.h>
#else
#include <sys/socket.h>
#include <unistd.h>
#endif

static int mkdir_p_ok(const char *p) { return xtc_fs_mkdir(p) == XTC_OK; }

/* A connected stream pair: socketpair where there is one; on Windows a
 * loopback TCP connection through xtc_net. Returns 0. */
static int stream_pair(int sv[2]) {
#if defined(_WIN32)
    xtc_tcp_opts_t to = XTC_TCP_OPTS_INIT;
    to.reuseaddr = 0;   /* Windows' SO_REUSEADDR binds a port another test listens on */
    int lfd = -1;
    for (int port = 39100 + (int)(GetCurrentProcessId() % 400); port < 39900 && lfd < 0; port++)
        if (xtc_net_listen(XTC_NET_INET, "127.0.0.1", port, &to, &lfd) == XTC_OK) {
            if (xtc_net_dial(XTC_NET_INET, "127.0.0.1", port, &to, &sv[1]) != XTC_OK) return -1;
        }
    if (lfd < 0) return -1;
    int rc = -1;
    for (int i = 0; i < 500 && rc != XTC_OK; i++) {
        rc = xtc_net_accept(lfd, &sv[0]);
        if (rc != XTC_OK) Sleep(10);
    }
    xtc_net_close(lfd);
    if (rc != XTC_OK) { xtc_net_close(sv[1]); return -1; }
    u_long blocking = 0;   /* the test reads sv[1] to EOF */
    (void)ioctlsocket((SOCKET)sv[1], FIONBIO, &blocking);
    return 0;
#else
    return socketpair(AF_UNIX, SOCK_STREAM, 0, sv);
#endif
}

static long pair_read(int fd, char *buf, size_t cap) {
#if defined(_WIN32)
    return recv((SOCKET)fd, buf, (int)cap, 0);
#else
    return (long)read(fd, buf, cap);
#endif
}

static void pair_close(int fd) {
#if defined(_WIN32)
    xtc_net_close(fd);
#else
    close(fd);
#endif
}

#define PASS(name)  printf("[PASS] %s\n", name)
#define FAIL(name, msg) do { printf("[FAIL] %s: %s\n", name, msg); g_failures++; } while(0)

static int g_failures = 0;

static const unsigned char FAKE_HTML[] = "<html>fake index</html>";
static const unsigned char FAKE_JS[]   = "console.log('fake');";

static const WebuiAsset FAKE_MANIFEST[] = {
    { "/", FAKE_HTML, sizeof(FAKE_HTML) - 1, "text/html" },
    { "/assets/app.js", FAKE_JS, sizeof(FAKE_JS) - 1, "application/javascript" },
};
static const size_t FAKE_COUNT = sizeof(FAKE_MANIFEST) / sizeof(FAKE_MANIFEST[0]);

static void test_exact_match_root(void) {
    const WebuiAsset *a = static_assets_find_in(FAKE_MANIFEST, FAKE_COUNT, "/");
    if (!a || strcmp(a->mime_type, "text/html") != 0) { FAIL("exact_match_root", "expected index.html"); return; }
    PASS("exact_match_root");
}

static void test_exact_match_asset(void) {
    const WebuiAsset *a = static_assets_find_in(FAKE_MANIFEST, FAKE_COUNT, "/assets/app.js");
    if (!a || strcmp(a->mime_type, "application/javascript") != 0) { FAIL("exact_match_asset", "expected app.js"); return; }
    PASS("exact_match_asset");
}

static void test_unknown_asset_returns_null(void) {
    const WebuiAsset *a = static_assets_find_in(FAKE_MANIFEST, FAKE_COUNT, "/assets/missing.css");
    if (a != NULL) { FAIL("unknown_asset_returns_null", "expected 404 (NULL), not a fallback"); return; }
    PASS("unknown_asset_returns_null");
}

static void test_unknown_top_level_falls_back_to_index(void) {
    /* Client-side SPA routes (e.g. a future "/chat/123") aren't real files —
     * must fall back to "/" so the app's own router can handle them. */
    const WebuiAsset *a = static_assets_find_in(FAKE_MANIFEST, FAKE_COUNT, "/some/spa/route");
    if (!a || strcmp(a->mime_type, "text/html") != 0) { FAIL("unknown_top_level_falls_back_to_index", "expected index.html fallback"); return; }
    PASS("unknown_top_level_falls_back_to_index");
}

static void test_empty_manifest_no_crash(void) {
    const WebuiAsset *a = static_assets_find_in(FAKE_MANIFEST, 0, "/");
    if (a != NULL) { FAIL("empty_manifest_no_crash", "expected NULL with zero-length manifest"); return; }
    PASS("empty_manifest_no_crash");
}

/* Regression coverage for the --static-dir path-traversal bug: serve_from_disk()
 * used to concatenate the raw request path onto static_dir with no ".." check,
 * letting "GET /../../../../etc/passwd" read arbitrary files. See docs/ai/mistakes.md. */
static void test_path_traversal_rejected(void) {
    static const char *bad[] = {
        "/../etc/passwd",
        "/../../../../etc/passwd",
        "/assets/../../etc/passwd",
        "/a/../../b",
        "..",
        "/a/..",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        if (static_assets_path_is_safe(bad[i])) {
            FAIL("path_traversal_rejected", bad[i]);
            return;
        }
    }
    PASS("path_traversal_rejected");
}

static void test_normal_paths_still_allowed(void) {
    static const char *good[] = {
        "/", "/index.html", "/assets/app.js", "/some/spa/route", "/foo..bar", "/a.b/c",
    };
    for (size_t i = 0; i < sizeof(good) / sizeof(good[0]); i++) {
        if (!static_assets_path_is_safe(good[i])) {
            FAIL("normal_paths_still_allowed", good[i]);
            return;
        }
    }
    PASS("normal_paths_still_allowed");
}

/* --static-dir: a file read through xtc_aio (on a proc it parks the fiber)
 * comes back whole, with its MIME type; a missing asset is a 404. */
typedef struct { const char *dir; const char *path; int status; char resp[1 << 18]; size_t n; xtc_loop_t *loop; } DiskCase;

static void disk_serve(DiskCase *dc) {
    int sv[2];
    if (stream_pair(sv) != 0) { dc->status = -1; return; }
    /* The whole response is written before it is read: the pair must hold
     * it (FreeBSD's default is 64 KiB, Linux's about 200 KiB). */
    int buf = 1 << 19;
    (void)setsockopt(sv[0], SOL_SOCKET, SO_SNDBUF, (const char *)&buf, sizeof(buf));
    (void)setsockopt(sv[1], SOL_SOCKET, SO_RCVBUF, (const char *)&buf, sizeof(buf));
    ServerConfig cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.static_dir = (char *)dc->dir;
    dc->status = static_assets_serve(sv[0], dc->path, &cfg, NULL);
    pair_close(sv[0]);
    dc->n = 0;
    long r;
    while (dc->n < sizeof(dc->resp) - 1 && (r = pair_read(sv[1], dc->resp + dc->n, sizeof(dc->resp) - 1 - dc->n)) > 0)
        dc->n += (size_t)r;
    dc->resp[dc->n] = '\0';
    pair_close(sv[1]);
}

static void disk_proc(void *arg) {
    DiskCase *dc = (DiskCase *)arg;
    disk_serve(dc);
    (void)xtc_loop_stop(dc->loop);
}

static void test_disk_mode(void) {
    char tdir[256], base[200];
    if (xtc_fs_tmpdir(base, sizeof(base)) != XTC_OK) snprintf(base, sizeof(base), "/tmp");
    snprintf(tdir, sizeof(tdir), "%s/static-XXXXXX", base);
    char *d = mkdtemp(tdir);
    if (!d) { FAIL("disk_mode", "mkdtemp"); return; }
    char p[512];
    snprintf(p, sizeof(p), "%s/assets", d);
    (void)mkdir_p_ok(p);
    snprintf(p, sizeof(p), "%s/assets/app.js", d);
    FILE *f = fopen(p, "wb");
    if (!f) { FAIL("disk_mode", "write app.js"); return; }
    for (int i = 0; i < 20000; i++) fputs("x=1;\n", f);   /* 100 000 bytes */
    fclose(f);

    static DiskCase dc;
    dc.dir = d;
    dc.path = "/assets/app.js";
    disk_serve(&dc);   /* off a loop: the reads run inline */
    int ok = dc.status == 200 && strstr(dc.resp, "Content-Type: application/javascript") &&
             strstr(dc.resp, "Content-Length: 100000\r\n");
    const char *body = strstr(dc.resp, "\r\n\r\n");
    ok = ok && body && dc.n - (size_t)(body + 4 - dc.resp) == 100000 && strncmp(body + 4, "x=1;", 4) == 0;
    if (!ok) FAIL("disk_mode", "off-loop read"); else PASS("disk_mode off a loop");

    /* On a proc: xtc_aio parks the fiber (io_uring natively, or the pool). */
    davros_rt_init();
    xtc_loop_t *loop = NULL;
    xtc_pid_t pid;
    memset(dc.resp, 0, sizeof(dc.resp));
    dc.status = 0;
    if (xtc_loop_create(&loop) != XTC_OK) { FAIL("disk_mode", "loop"); return; }
    dc.loop = loop;
    (void)xtc_proc_spawn(loop, disk_proc, &dc, NULL, &pid);
    (void)xtc_loop_run(loop);
    xtc_loop_destroy(loop);
    body = strstr(dc.resp, "\r\n\r\n");
    ok = dc.status == 200 && body && dc.n - (size_t)(body + 4 - dc.resp) == 100000;
    if (!ok) FAIL("disk_mode", "read on a proc"); else PASS("disk_mode on a proc");

    dc.path = "/assets/missing.js";
    disk_serve(&dc);
    if (dc.status != 404 || !strstr(dc.resp, "404")) FAIL("disk_mode", "missing asset");
    else PASS("disk_mode missing asset 404");
    dc.path = "/assets";   /* a directory is not a file */
    disk_serve(&dc);
    if (dc.status != 404) FAIL("disk_mode", "directory"); else PASS("disk_mode directory 404");

    remove(p);
    snprintf(p, sizeof(p), "%s/assets", d);
    (void)xtc_fs_rmdir(p);
    (void)xtc_fs_rmdir(d);
    davros_rt_shutdown();
}

int main(void) {
    printf("=== Phase 22.2 Static Assets Tests ===\n");
    test_exact_match_root();
    test_exact_match_asset();
    test_unknown_asset_returns_null();
    test_unknown_top_level_falls_back_to_index();
    test_empty_manifest_no_crash();
    test_path_traversal_rejected();
    test_normal_paths_still_allowed();
    test_disk_mode();

    printf("\n");
    if (g_failures == 0) { printf("=== All static assets tests passed ===\n"); return 0; }
    printf("=== %d test(s) FAILED ===\n", g_failures);
    return 1;
}
