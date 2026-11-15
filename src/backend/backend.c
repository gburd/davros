/*
 * backend/backend.c: dv_backend_load(), the module loader. See
 * backend/backend.h.
 *
 * A module is davros-<name>.so in the executable's directory, in a
 * $DAVROS_BACKEND_PATH directory, or in build/ under the executable's
 * directory (./davros in a source tree, whose module is build/), searched
 * in that order. Nothing is looked up relative to the working directory: a
 * davros started in someone else's directory must not load their code. It is opened RTLD_NOW | RTLD_LOCAL, its
 * entry symbol gets the host table, and the ops it returns are checked for
 * this binary's ABI. Results are cached per name for the process.
 */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif
#include "backend/backend.h"

#include "math/rope.h"
#include "transformer/embedding.h"

#include <dlfcn.h>
#include <limits.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#elif defined(__FreeBSD__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

#ifndef PATH_MAX
#define PATH_MAX 4096
#endif

#define MAX_CACHED 8

static const DvHost g_host = {
    sizeof(DvHost), DV_BACKEND_ABI, embed_token, rope_precompute_freqs_ff,
};

const DvHost *dv_backend_host(void) { return &g_host; }

static struct {
    char                name[32];
    const DvBackendOps *ops;
} g_cache[MAX_CACHED];
static int g_n_cached;
static pthread_mutex_t g_lock = PTHREAD_MUTEX_INITIALIZER;

static void set_err(char *err, size_t cap, const char *msg) {
    if (err && cap) snprintf(err, cap, "%s", msg);
}

/* The directory of the running executable into dir (no trailing slash).
 * Returns 0, or -1 when the platform cannot say. */
static int exe_dir(char *dir, size_t cap) {
    char path[PATH_MAX];
    path[0] = '\0';
#if defined(__linux__)
    ssize_t n = readlink("/proc/self/exe", path, sizeof(path) - 1);
    if (n <= 0) return -1;
    path[n] = '\0';
#elif defined(__APPLE__)
    uint32_t sz = (uint32_t)sizeof(path);
    if (_NSGetExecutablePath(path, &sz) != 0) return -1;
#elif defined(__FreeBSD__)
    int mib[4] = { CTL_KERN, KERN_PROC, KERN_PROC_PATHNAME, -1 };
    size_t sz = sizeof(path);
    if (sysctl(mib, 4, path, &sz, NULL, 0) != 0) return -1;
#elif defined(__sun)
    ssize_t n = readlink("/proc/self/path/a.out", path, sizeof(path) - 1);
    if (n <= 0) return -1;
    path[n] = '\0';
#else
    return -1;
#endif
    char *slash = strrchr(path, '/');
    if (!slash) return -1;
    *slash = '\0';
    if (strlen(path) + 1 > cap) return -1;
    memcpy(dir, path, strlen(path) + 1);
    return 0;
}

/* Tries dir/file: 0 with the handle, 1 when there is no such file, -1 when
 * it exists but would not load (reason in err). */
static int try_open(const char *dir, const char *file, void **handle, char *err, size_t cap) {
    char path[PATH_MAX];
    if (snprintf(path, sizeof(path), "%s/%s", dir, file) >= (int)sizeof(path)) return 1;
    if (access(path, F_OK) != 0) return 1;
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        const char *why = dlerror();
        if (err && cap) snprintf(err, cap, "%s: %s", path, why ? why : "dlopen failed");
        return -1;
    }
    *handle = h;
    return 0;
}

/* Finds and opens davros-<name>.so. Returns the handle, or NULL with err set. */
static void *open_module(const char *name, char *err, size_t cap) {
    char file[64], dir[PATH_MAX];
    snprintf(file, sizeof(file), "davros-%s.so", name);
    char exe[PATH_MAX];
    void *h = NULL;
    int r = 1, have_exe = exe_dir(exe, sizeof(exe)) == 0;
    if (have_exe) r = try_open(exe, file, &h, err, cap);
    const char *env = getenv("DAVROS_BACKEND_PATH");
    while (r == 1 && env && *env) {
        const char *end = strchr(env, ':');
        size_t len = end ? (size_t)(end - env) : strlen(env);
        if (len > 0 && len < sizeof(dir)) {
            memcpy(dir, env, len);
            dir[len] = '\0';
            r = try_open(dir, file, &h, err, cap);
        }
        env = end ? end + 1 : NULL;
    }
    if (r == 1 && have_exe && snprintf(dir, sizeof(dir), "%s/build", exe) < (int)sizeof(dir))
        r = try_open(dir, file, &h, err, cap);
    if (r == 1 && err && cap)
        snprintf(err, cap, "%s not found next to the binary or in $DAVROS_BACKEND_PATH", file);
    return r == 0 ? h : NULL;
}

/* The checks every module's ops pass before the engine sees them. */
static const DvBackendOps *check_module(void *h, const char *name, char *err, size_t cap) {
    void *sym = dlsym(h, DV_BACKEND_ENTRY_SYMBOL);
    if (!sym) {
        if (err && cap) snprintf(err, cap, "davros-%s.so has no %s", name, DV_BACKEND_ENTRY_SYMBOL);
        return NULL;
    }
    DvBackendEntryFn entry;
    memcpy(&entry, &sym, sizeof(entry));   /* object to function pointer, as POSIX allows */
    const DvBackendOps *ops = entry(&g_host, DV_BACKEND_ABI);
    if (!ops) {
        if (err && cap)
            snprintf(err, cap, "davros-%s.so cannot serve backend ABI %d (built for another davros?)",
                     name, DV_BACKEND_ABI);
        return NULL;
    }
    if (ops->abi != DV_BACKEND_ABI || ops->size != sizeof(DvBackendOps)) {
        if (err && cap)
            snprintf(err, cap, "davros-%s.so is built for backend ABI %u (size %u); this davros needs "
                     "ABI %d (size %u): rebuild the module", name, ops->abi, ops->size,
                     DV_BACKEND_ABI, (unsigned)sizeof(DvBackendOps));
        return NULL;
    }
    return ops;
}

const DvBackendOps *dv_backend_load(const char *name, char *err, size_t err_cap) {
    if (!name || !*name || strlen(name) >= sizeof(g_cache[0].name) || strchr(name, '/')) {
        set_err(err, err_cap, "bad backend name");
        return NULL;
    }
    if (strcmp(name, "cpu") == 0) return dv_backend_cpu();
    pthread_mutex_lock(&g_lock);
    for (int i = 0; i < g_n_cached; i++)
        if (strcmp(g_cache[i].name, name) == 0) {
            const DvBackendOps *ops = g_cache[i].ops;
            pthread_mutex_unlock(&g_lock);
            return ops;
        }
    const DvBackendOps *ops = NULL;
    void *h = open_module(name, err, err_cap);
    if (h) ops = check_module(h, name, err, err_cap);
    /* A refused module is closed; a loaded one stays for the process. */
    if (h && !ops) dlclose(h);
    if (ops && g_n_cached < MAX_CACHED) {
        snprintf(g_cache[g_n_cached].name, sizeof(g_cache[0].name), "%s", name);
        g_cache[g_n_cached].ops = ops;
        g_n_cached++;
    }
    pthread_mutex_unlock(&g_lock);
    return ops;
}
