/*
 * runtime/file_io.c — see runtime/file_io.h.
 */
#include "runtime/file_io.h"

#include <xtc.h>
#include <xtc_aio.h>
#include <xtc_fs.h>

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
    return 0;
}
