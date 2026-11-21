/*
 * Phase 22.2 — src/api/static_assets.c
 * See include/api/static_assets.h for responsibility.
 */

#include "api/static_assets.h"
#include "api/conn_io.h"
#include "api/webui_bundle.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "runtime/file_io.h"
#include <xtc.h>
#include <xtc_fs.h>

/* The largest file --static-dir serves (it is read whole into memory). */
#define STATIC_MAX_BYTES ((size_t)256 << 20)

static const char *mime_for_path(const char *path) {
    if (strcmp(path, "/") == 0) return "text/html";
    const char *dot = strrchr(path, '.');
    if (!dot) return "application/octet-stream";
    if (strcmp(dot, ".html") == 0) return "text/html";
    if (strcmp(dot, ".js") == 0)   return "application/javascript";
    if (strcmp(dot, ".css") == 0)  return "text/css";
    if (strcmp(dot, ".json") == 0) return "application/json";
    if (strcmp(dot, ".svg") == 0)  return "image/svg+xml";
    if (strcmp(dot, ".png") == 0)  return "image/png";
    if (strcmp(dot, ".ico") == 0)  return "image/x-icon";
    if (strcmp(dot, ".woff2") == 0) return "font/woff2";
    return "application/octet-stream";
}

static int is_asset_path(const char *path) {
    return strncmp(path, "/assets/", 8) == 0;
}

/* Rejects any request path that could escape static_dir once concatenated:
 * a literal ".." path segment (checked component-wise, not substring search,
 * so a legitimate filename like "foo..bar" isn't blocked) or a path that
 * doesn't start with '/'. http_server.c does no other decoding of req.path,
 * so this alone closes the traversal in serve_from_disk() below. */
int static_assets_path_is_safe(const char *path) {
    if (path[0] != '/') return 0;
    const char *p = path;
    while (*p) {
        const char *seg_end = strchr(p, '/');
        size_t seg_len = seg_end ? (size_t)(seg_end - p) : strlen(p);
        if (seg_len == 2 && p[0] == '.' && p[1] == '.') return 0;
        if (!seg_end) break;
        p = seg_end + 1;
    }
    return 1;
}

static void write_headers(int fd, int status, const char *mime_type, size_t body_len,
                           const char *extra_headers, int64_t dl) {
    char hdr[512];
    int n = snprintf(hdr, sizeof(hdr),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n"
        "%s"
        "\r\n",
        status, status == 200 ? "OK" : "Not Found", mime_type, body_len,
        extra_headers ? extra_headers : "");
    if (n > 0) (void)conn_write_all(fd, hdr, (size_t)n, dl);
}

static void serve_404(int fd, const char *extra_headers, int64_t dl) {
    const char *body = "Not found";
    write_headers(fd, 404, "text/plain", strlen(body), extra_headers, dl);
    (void)conn_write_all(fd, body, strlen(body), dl);
}

/* ── Disk mode (--static-dir) ─────────────────────────────────────────────── */

static int serve_from_disk(int fd, const char *static_dir, const char *path,
                            const char *extra_headers, int64_t dl) {
    char fs_path[1024];
    if (!static_assets_path_is_safe(path)) {
        serve_404(fd, extra_headers, dl);
        return 404;
    }
    if (strcmp(path, "/") == 0) {
        snprintf(fs_path, sizeof(fs_path), "%s/index.html", static_dir);
    } else {
        snprintf(fs_path, sizeof(fs_path), "%s%s", static_dir, path);
    }

    /* Read with xtc_aio (runtime/file_io.h): on the request proc a read
     * parks it, not a blocking-pool thread. */
    int f = -1;
    if (xtc_fs_open(fs_path, XTC_FS_READ, &f) != XTC_OK && !is_asset_path(path)) {
        /* SPA fallback: unknown top-level route -> index.html */
        snprintf(fs_path, sizeof(fs_path), "%s/index.html", static_dir);
        if (xtc_fs_open(fs_path, XTC_FS_READ, &f) != XTC_OK) f = -1;
    }
    char *buf = NULL;
    size_t got = 0;
    if (f < 0 || davros_file_read_fd(f, STATIC_MAX_BYTES, &buf, &got) != 0) {
        if (f >= 0) (void)xtc_fs_close(f);
        serve_404(fd, extra_headers, dl);
        return 404;
    }
    (void)xtc_fs_close(f);
    write_headers(fd, 200, mime_for_path(fs_path), got, extra_headers, dl);
    (void)conn_write_all(fd, buf, got, dl);
    free(buf);
    return 200;
}

/* ── Embedded-bundle mode (default) ──────────────────────────────────────── */

static const WebuiAsset *find_asset(const WebuiAsset *assets, size_t count, const char *path) {
    for (size_t i = 0; i < count; i++) {
        if (strcmp(assets[i].path, path) == 0) return &assets[i];
    }
    return NULL;
}

const WebuiAsset *static_assets_find_in(const WebuiAsset *assets, size_t count, const char *path) {
    const WebuiAsset *asset = find_asset(assets, count, path);
    if (!asset && !is_asset_path(path)) {
        asset = find_asset(assets, count, "/"); /* SPA fallback for unknown top-level routes */
    }
    return asset;
}

static int serve_from_bundle(int fd, const char *path, const char *extra_headers, int64_t dl) {
    const WebuiAsset *asset = static_assets_find_in(g_webui_assets, g_webui_assets_count, path);
    if (!asset) {
        serve_404(fd, extra_headers, dl);
        return 404;
    }
    write_headers(fd, 200, asset->mime_type, asset->len, extra_headers, dl);
    (void)conn_write_all(fd, asset->data, asset->len, dl);
    return 200;
}

/* ── Public API ───────────────────────────────────────────────────────────── */

int static_assets_serve(int fd, const char *path, const ServerConfig *cfg,
                         const char *extra_headers) {
    return static_assets_serve_dl(fd, path, cfg, extra_headers, 0);
}

int static_assets_serve_dl(int fd, const char *path, const ServerConfig *cfg,
                           const char *extra_headers, int64_t deadline_ns) {
    if (cfg && cfg->static_dir) {
        return serve_from_disk(fd, cfg->static_dir, path, extra_headers, deadline_ns);
    }
    return serve_from_bundle(fd, path, extra_headers, deadline_ns);
}
