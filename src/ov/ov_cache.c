/*
 * ov/ov_cache.c: the size cap on the OpenVINO module's graph cache. See
 * ov/ov_cache.h.
 */
#include "ov/ov_cache.h"

#include <ctype.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
#include <windows.h>
#else
#include <dirent.h>
#include <fcntl.h>
#include <sys/stat.h>
#if defined(__APPLE__)
#define STAT_MTIME_NSEC(st) ((st).st_mtimespec.tv_nsec)
#else
#define STAT_MTIME_NSEC(st) ((st).st_mtim.tv_nsec)
#endif
#endif

/* One .ovblob file of the cache directory: its name, size and when it was
 * last used (modified, or touched by ov_cache_touch() when loaded). */
typedef struct {
    char               name[OV_CACHE_NAME_LEN + 1];
    unsigned long long bytes, used;
} CacheFile;

#define OV_CACHE_FILES 512   /* files one pass sorts; any past it wait for the next pass */

void ov_cache_touch(const char *path) {
#if defined(_WIN32)
    HANDLE h = CreateFileA(path, FILE_WRITE_ATTRIBUTES, FILE_SHARE_READ | FILE_SHARE_WRITE |
                           FILE_SHARE_DELETE, NULL, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (h == INVALID_HANDLE_VALUE) return;
    FILETIME ft;
    GetSystemTimeAsFileTime(&ft);
    (void)SetFileTime(h, NULL, NULL, &ft);
    CloseHandle(h);
#else
    (void)utimensat(AT_FDCWD, path, NULL, 0);
#endif
}

/* 16 hex digits, '-', 16 hex digits, .ovblob. */
int ov_cache_blob_name(const char *name) {
    if (strlen(name) != OV_CACHE_NAME_LEN || strcmp(name + 33, ".ovblob") != 0 || name[16] != '-')
        return 0;
    for (int i = 0; i < 33; i++)
        if (i != 16 && !isxdigit((unsigned char)name[i])) return 0;
    return 1;
}

/* The cache's .ovblob files, up to cap of them, into f; their total bytes
 * into *total (all of them, past cap too). Returns how many f holds. */
static int list_blobs(const char *dir, CacheFile *f, int cap, unsigned long long *total) {
    int n = 0;
    *total = 0;
#if defined(_WIN32)
    char pat[1100];
    snprintf(pat, sizeof(pat), "%s/*.ovblob", dir);
    WIN32_FIND_DATAA fd;
    HANDLE h = FindFirstFileA(pat, &fd);
    if (h == INVALID_HANDLE_VALUE) return 0;
    do {
        if ((fd.dwFileAttributes & FILE_ATTRIBUTE_DIRECTORY) || !ov_cache_blob_name(fd.cFileName))
            continue;
        unsigned long long b = ((unsigned long long)fd.nFileSizeHigh << 32) | fd.nFileSizeLow;
        *total += b;
        if (n == cap) continue;
        memcpy(f[n].name, fd.cFileName, OV_CACHE_NAME_LEN + 1);
        f[n].bytes = b;
        f[n++].used = ((unsigned long long)fd.ftLastWriteTime.dwHighDateTime << 32) |
                      fd.ftLastWriteTime.dwLowDateTime;
    } while (FindNextFileA(h, &fd));
    FindClose(h);
#else
    DIR *d = opendir(dir);
    if (!d) return 0;
    struct dirent *e;
    char path[1100];
    while ((e = readdir(d))) {
        struct stat st;
        if (!ov_cache_blob_name(e->d_name)) continue;
        snprintf(path, sizeof(path), "%s/%s", dir, e->d_name);
        if (stat(path, &st) != 0 || !S_ISREG(st.st_mode)) continue;
        *total += (unsigned long long)st.st_size;
        if (n == cap) continue;
        memcpy(f[n].name, e->d_name, OV_CACHE_NAME_LEN + 1);   /* ov_cache_blob_name's length */
        f[n].bytes = (unsigned long long)st.st_size;
        f[n++].used = (unsigned long long)st.st_mtime * 1000000000ull +
                      (unsigned long long)STAT_MTIME_NSEC(st);
    }
    closedir(d);
#endif
    return n;
}

static int by_used(const void *a, const void *b) {
    const CacheFile *x = (const CacheFile *)a, *y = (const CacheFile *)b;
    return x->used < y->used ? -1 : x->used > y->used;
}

/* Removes dir's least recently used .ovblob files down to cap bytes.
 * The list holds the oldest OV_CACHE_FILES files only when the directory
 * holds more; a later pass reaches the rest. */
unsigned long long ov_cache_evict(const char *dir, unsigned long long cap, const char *const *keep,
                                  int n_keep) {
    unsigned long long total = 0;
    CacheFile *f = (CacheFile *)malloc(OV_CACHE_FILES * sizeof(*f));
    if (!f) return 0;
    int n = list_blobs(dir, f, OV_CACHE_FILES, &total);
    qsort(f, (size_t)n, sizeof(*f), by_used);
    char path[1100];
    for (int i = 0; i < n && total > cap; i++) {
        int own = 0;
        for (int k = 0; k < n_keep && !own; k++) own = strcmp(keep[k], f[i].name) == 0;
        snprintf(path, sizeof(path), "%s/%s", dir, f[i].name);
        if (own || remove(path) != 0) continue;
        total -= f[i].bytes;
        fprintf(stderr, "[openvino] evicted %s (%.1f GB) from the graph cache (cap %.1f GB, "
                "--device-cache-mb)\n", path, (double)f[i].bytes / 1e9, (double)cap / 1e9);
    }
    free(f);
    return total;
}
