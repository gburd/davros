/*
 * runtime/file_io.c — see runtime/file_io.h.
 */
#include "runtime/file_io.h"
#include "core/platform.h"

#include <xtc.h>
#include <xtc_aio.h>
#include <xtc_blocking.h>
#include <xtc_fs.h>
#include <xtc_inject.h>

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Bytes per xtc_aio op: its length is 32 bits. */
#define FILE_IO_CHUNK ((size_t)1 << 20)

int davros_file_read_fd(int fd, size_t max_bytes, char **out, size_t *len) {
    *out = NULL;
    int64_t size = 0;
    if (xtc_fs_fsize(fd, &size) != XTC_OK || size < 0 || (uint64_t)size > max_bytes) return -1;
    char *buf = (char *)malloc((size_t)size + 1);
    if (!buf) return -1;
    size_t done = 0;
    while (done < (size_t)size) {
        size_t want = (size_t)size - done < FILE_IO_CHUNK ? (size_t)size - done : FILE_IO_CHUNK;
        int r = xtc_aio_pread(fd, buf + done, (uint32_t)want, (int64_t)done);
        if (r <= 0) break;   /* an error (a directory: EISDIR), or the file shrank */
        done += (size_t)r;
    }
    if (done != (size_t)size) { free(buf); return -1; }
    buf[done] = '\0';
    *out = buf;
    if (len) *len = done;
    return 0;
}

int davros_file_read(const char *path, size_t max_bytes, char **out, size_t *len) {
    *out = NULL;
    int fd = -1, rc = xtc_fs_open(path, XTC_FS_READ, &fd);
    if (rc == XTC_E_NOTFOUND) return 1;
    if (rc != XTC_OK) return -1;
    rc = davros_file_read_fd(fd, max_bytes, out, len);
    (void)xtc_fs_close(fd);
    return rc;
}

#if defined(_WIN32)
#include <direct.h>
static int is_sep(char c) { return c == '/' || c == '\\'; }
static void mkdir_private(const char *p) { (void)_mkdir(p); }
#else
#include <sys/stat.h>
static int is_sep(char c) { return c == '/'; }
/* shortcut: mkdir(2), since xtc_fs_mkdir has no mode (0755); use it once
 * it takes one. */
static void mkdir_private(const char *p) { (void)mkdir(p, 0700); }
#endif

void davros_mkdir_parents(const char *path) {
    char tmp[1100];
    if (!path || (size_t)snprintf(tmp, sizeof(tmp), "%s", path) >= sizeof(tmp)) return;
    for (char *p = tmp + 1; *p; p++) {
        if (!is_sep(*p)) continue;
        char c = *p;
        *p = '\0';
        mkdir_private(tmp);   /* "C:" or an existing directory fails harmlessly */
        *p = c;
    }
}

#if TN_POSIX
/* xtc_fs_sync_dir on a blocking-pool thread (xtc_blocking_run). */
static int sync_dir(void *dir) { return xtc_fs_sync_dir((const char *)dir) == XTC_OK ? 0 : -1; }
#endif

/* Makes a rename into path's directory durable: without it a power loss
 * can bring the old file back. POSIX only; NTFS journals the rename. The
 * sync blocks, so on a proc it runs on the blocking pool and the fiber
 * parks meanwhile (off a loop xtc_blocking_run runs it inline). */
int davros_sync_parent(const char *path) {
#if TN_POSIX
    char dir[1100];
    const char *slash = strrchr(path, '/');
    size_t n = slash ? (size_t)(slash - path) : 0;
    if (n >= sizeof(dir)) return -1;
    if (slash && n == 0) n = 1;   /* a file in "/" */
    memcpy(dir, slash ? path : ".", slash ? n : 1);
    dir[slash ? n : 1] = '\0';
    int rc = -1;
    if (xtc_blocking_run(sync_dir, dir, &rc) != XTC_OK) return -1;
    if (rc == 0) XTC_INJECTION_POINT("davros.file.dir_synced");   /* tests count these */
    return rc;
#else
    (void)path;
    return 0;
#endif
}

int davros_file_replace(const char *path, const void *data, size_t len) {
    char tmp[1100];
    if ((size_t)snprintf(tmp, sizeof(tmp), "%s.XXXXXX", path) >= sizeof(tmp)) return -1;
    int fd = -1;
    if (xtc_fs_mkstemp(tmp, &fd) != XTC_OK) return -1;
    size_t done = 0;
    int ok = 1;
    while (ok && done < len) {
        size_t want = len - done < FILE_IO_CHUNK ? len - done : FILE_IO_CHUNK;
        int r = xtc_aio_pwrite(fd, (const char *)data + done, (uint32_t)want, (int64_t)done);
        if (r <= 0) ok = 0;
        else done += (size_t)r;
    }
    ok = ok && xtc_aio_fdatasync(fd) == 0;
    ok = xtc_fs_close(fd) == XTC_OK && ok;
    if (!ok || xtc_fs_rename(tmp, path) != XTC_OK) { (void)xtc_fs_unlink(tmp); return -1; }
    /* The new file is in place; a failed directory sync only weakens
     * durability, so it is not an error. */
    (void)davros_sync_parent(path);
    return 0;
}
