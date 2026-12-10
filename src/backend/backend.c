/*
 * backend/backend.c: dv_backend_load(), the module loader. See
 * backend/backend.h.
 *
 * A module is davros-<name>.so (davros-<name>.dll on Windows, loaded with
 * LoadLibrary) in the executable's directory, in a $DAVROS_BACKEND_PATH
 * directory (absolute paths only; relative entries are skipped; ';'
 * separates them on Windows), or in build/ under the executable's directory when that is a
 * source tree (./davros beside Makefile and src/, whose module is in
 * build/), searched in that order. Nothing is looked up relative to the
 * working directory: a davros started in someone else's directory must not
 * load their code. A candidate is opened RTLD_NOW | RTLD_LOCAL, its entry
 * symbol gets the host table, and the ops it returns are checked for this
 * binary's ABI; one that does not load or is refused is closed and the
 * search goes on, so a broken module beside the binary does not hide a good
 * one later in the path. Results are cached per name for the process.
 */
#if defined(__APPLE__)
#define _DARWIN_C_SOURCE 1
#endif
#include "backend/backend.h"
#include "backend/to_q8_0.h"
#include "core/f16.h"
#include "core/gguf_quant.h"

#include "kv_cache/kv_strategy.h"
#include "math/rope.h"
#include "runtime/rt_stats.h"
#include "transformer/embedding.h"

#include <errno.h>
#include <math.h>
#include <limits.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <xtc.h>
#include <xtc_par.h>

#if defined(_WIN32)
#include <io.h>
#include <windows.h>
/* A module is davros-<name>.dll; LoadLibrary stands in for dlopen. */
#define MODULE_SUFFIX ".dll"
#define PATH_LIST_SEP ';'
#define F_OK 0
#define access(p, m) _access((p), (m))
#define dlopen(p, flags) ((void *)LoadLibraryA(p))
#define dlclose(h) FreeLibrary((HMODULE)(h))
#define dlsym(h, s) ((void *)GetProcAddress((HMODULE)(h), (s)))
static const char *dlerror(void) {
    static char msg[256];
    DWORD e = GetLastError();
    if (!FormatMessageA(FORMAT_MESSAGE_FROM_SYSTEM | FORMAT_MESSAGE_IGNORE_INSERTS, NULL, e, 0,
                        msg, (DWORD)sizeof(msg), NULL))
        snprintf(msg, sizeof(msg), "LoadLibrary failed (error %lu)", (unsigned long)e);
    return msg;
}
/* An absolute directory: a drive ("C:\" or "C:/") or a UNC path. */
static int path_is_absolute(const char *p) {
    return (p[0] && p[1] == ':' && (p[2] == '\\' || p[2] == '/')) || (p[0] == '\\' && p[1] == '\\');
}
#else
#include <dlfcn.h>
#include <poll.h>
#define MODULE_SUFFIX ".so"
#define PATH_LIST_SEP ':'
static int path_is_absolute(const char *p) { return p[0] == '/'; }
#endif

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

static void step_gap(double seconds) { xtc_hist_record_value(davros_stats.gpu_gap, seconds); }

/* The wait a module's begin hands over (DvHost.wait_offload) goes to the
 * DvFence of the dv_part_begin running on this thread; begin's other
 * callers have none here, so their module keeps the wait (end waits). */
static TN_THREAD_LOCAL DvFence *t_capture;

static int wait_offload(DvWaitFn fn, void *arg) {
    if (!t_capture || !fn) return -1;
    t_capture->fn = fn;
    t_capture->arg = arg;
    return 0;
}

/* DvHost.run_par: the calls run on an xtc_par pool with one worker per
 * item (a tensor-parallel group's ranks) up to the CPUs this process may
 * use (xtc_ncpus), the caller being worker 0. On a device thread the pool
 * is that worker's (DvParPool, bound by dv_par_pool_bind): made at its
 * first run_par, freed after the thread stops (dv_par_pool_free), so a
 * restarted engine or an --isolate-engine child, each with its own device
 * workers, gets a fresh one. Off a device thread a pool is made and freed
 * per call. The pool polls 20 us between dispatches (a step's launches
 * come once a step, not back to back), so its threads sleep while the GPU
 * runs. One dispatch at a time in the process: run_par refuses a second
 * at once, with an atomic it takes first. Under the simulator xtc_par
 * steps its workers on the caller's thread, in the run's seeded order.
 * A process-lifetime pool here (row 5-186) carried its virtual workers'
 * state from one DST seed to the next, so a seed's replay differed by
 * the seeds before it (row 5-208). */
typedef struct {
    void (*fn)(void *arg, int i);
    void *arg;
} RunPar;

static TN_THREAD_LOCAL DvParPool *t_par_pool;   /* this device thread's, or NULL */
static atomic_int g_run_par_busy;

void dv_par_pool_bind(DvParPool *pool) { t_par_pool = pool; }

void dv_par_pool_free(DvParPool *pool) {
    if (pool && pool->par) xtc_par_destroy(pool->par);
    if (pool) memset(pool, 0, sizeof(*pool));
}

static void run_par_items(void *arg, int worker, int start, int end) {
    (void)worker;
    const RunPar *rp = (const RunPar *)arg;
    for (int i = start; i < end; i++) rp->fn(rp->arg, i);
}

/* A pool for items calls, or NULL when one cannot be made. */
static xtc_par_t *run_par_create(int items) {
    int n = xtc_ncpus();
    xtc_par_opts_t o = XTC_PAR_OPTS_INIT;
    o.n_workers = n < items ? n : items;
    o.spin_ns = 20000;
    o.name = "dv-par";
    xtc_par_t *p = NULL;
    return xtc_par_create(&o, &p) == XTC_OK ? p : NULL;
}

static int run_par(void (*fn)(void *arg, int i), void *arg, int n) {
    if (!fn || n < 1 || n > DV_TP_MAX) return -1;
    int idle = 0;
    if (!atomic_compare_exchange_strong(&g_run_par_busy, &idle, 1)) return -1;
    DvParPool *pool = t_par_pool;
    if (pool && !pool->par && !pool->failed) {
        pool->par = run_par_create(n);
        pool->failed = pool->par == NULL;
    }
    xtc_par_t *p = pool ? pool->par : run_par_create(n);
    RunPar rp = { fn, arg };
    int rc = p ? xtc_par_run(p, run_par_items, &rp, n, 1) : XTC_E_STATE;
    if (!pool && p) xtc_par_destroy(p);
    atomic_store(&g_run_par_busy, 0);
    return rc == XTC_OK ? 0 : -1;
}

/* --device-cache-mb (DvHost.device_cache_bytes): -1 unset, 0 no cap. */
static atomic_llong g_device_cache_mb = -1;

void dv_backend_set_device_cache_mb(long long mb) { atomic_store(&g_device_cache_mb, mb); }
long long dv_backend_device_cache_mb(void) { return atomic_load(&g_device_cache_mb); }

static uint64_t device_cache_bytes(void) {
    const long long mb = atomic_load(&g_device_cache_mb);
    return mb < 0 ? 0 : mb == 0 ? UINT64_MAX : (uint64_t)mb << 20;
}

static const DvHost g_host = {
    sizeof(DvHost), DV_BACKEND_ABI, DV_BUILD_THIS, embed_token, rope_precompute_freqs_ff, step_gap,
    gguf_dequant, (uint32_t)sizeof(EncoderWeights), (uint32_t)sizeof(EncLayer), kv_strategy_kv_type,
    wait_offload, run_par, device_cache_bytes,
};

const DvHost *dv_backend_host(void) { return &g_host; }

/* g_host as each older ABI a module may want (DV_BACKEND_ABI_MIN ..
 * DV_BACKEND_ABI - 1), made on first use under g_lock: a module keeps the
 * host pointer for its life. DvHost only grows, so the newer table serves
 * every older reader. */
static DvHost g_host_at[DV_BACKEND_ABI - DV_BACKEND_ABI_MIN + 1];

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
#elif defined(_WIN32)
    DWORD n = GetModuleFileNameA(NULL, path, (DWORD)sizeof(path));
    if (n == 0 || n >= sizeof(path)) return -1;
    for (char *c = path; *c; c++) if (*c == '\\') *c = '/';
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

/* The checks every module's ops pass before the engine sees them. NULL
 * with the reason in err. */
static const DvBackendOps *check_module(void *h, const char *path, char *err, size_t cap) {
    void *sym = dlsym(h, DV_BACKEND_ENTRY_SYMBOL);
    if (!sym) {
        snprintf(err, cap, "%s has no %s", path, DV_BACKEND_ENTRY_SYMBOL);
        return NULL;
    }
    DvBackendEntryFn entry;
    memcpy(&entry, &sym, sizeof(entry));   /* object to function pointer, as POSIX allows */
    char why[320] = "";   /* a module's reason (256 at most) and the ABI note */
    const DvBackendOps *ops = entry(&g_host, DV_BACKEND_ABI, why, 256);
    /* A module built for an older ABI checks for its own and refuses a
     * newer host: offer each older one this host still serves, newest
     * first. A module that refuses every offer says why at each; the
     * reason kept is the first one that is not about the ABI offered
     * (another build, another struct size), which only a module of that
     * older ABI can give, else the refusal of this host's own ABI. */
    int why_abi = !ops;
    for (int a = DV_BACKEND_ABI - 1; !ops && a >= DV_BACKEND_ABI_MIN; a--) {
        DvHost *h = &g_host_at[a - DV_BACKEND_ABI_MIN];
        *h = g_host;
        h->abi = (uint32_t)a;
        char older[256] = "";
        ops = entry(h, (uint32_t)a, older, sizeof(older));
        if (!ops && why_abi && older[0] && !strstr(older, "backend ABI")) {
            snprintf(why, sizeof(why), "%s (it is a module of backend ABI %d)", older, a);
            why_abi = 0;
        }
    }
    if (!ops) {
        snprintf(err, cap, "%s refused this davros: %s", path,
                 why[0] ? why : "built for another backend ABI; rebuild the module");
        return NULL;
    }
    /* An older table in DV_BACKEND_ABI_MIN .. DV_BACKEND_ABI is shorter,
     * or as long when the bumps since grew only DvHost (an ABI 10 table
     * under ABI 11): its missing ops read as absent (dv_op_has). */
    int abi_ok = ops->abi >= DV_BACKEND_ABI_MIN && ops->abi <= DV_BACKEND_ABI;
    int size_ok = ops->abi == DV_BACKEND_ABI ? ops->size == sizeof(DvBackendOps)
                : ops->size >= DV_BACKEND_OPS_MIN_SIZE && ops->size <= sizeof(DvBackendOps);
    if (!abi_ok || !size_ok) {
        snprintf(err, cap, "%s is built for backend ABI %u (size %u); this davros needs ABI %d to %d "
                 "(size %u at %d): rebuild the module", path, ops->abi, ops->size, DV_BACKEND_ABI_MIN,
                 DV_BACKEND_ABI, (unsigned)sizeof(DvBackendOps), DV_BACKEND_ABI);
        return NULL;
    }
    return ops;
}

/* The search's state: the module file name, and the first reason a
 * candidate was rejected (reported if no later one loads). */
typedef struct {
    const char *file;
    char       *err;
    size_t      cap;
    int         rejected;
} Search;

/* Tries dir/file. Returns its ops, or NULL: no such file, or it would not
 * load or was refused (the first such reason kept in the search's err). */
static const DvBackendOps *try_dir(Search *se, const char *dir) {
    char path[PATH_MAX];
    if (snprintf(path, sizeof(path), "%s/%s", dir, se->file) >= (int)sizeof(path)) return NULL;
    if (access(path, F_OK) != 0) return NULL;
    char why[PATH_MAX + 512] = "";
    const DvBackendOps *ops = NULL;
    void *h = dlopen(path, RTLD_NOW | RTLD_LOCAL);
    if (!h) {
        const char *e = dlerror();
        /* glibc's message starts with the module's path; a missing
         * dependency is named after it. */
        int named = e && strncmp(e, path, strlen(path)) == 0;
        const char *dep = named ? e + strlen(path) : e;
        snprintf(why, sizeof(why), "%s%s%s%s", named ? "" : path, named ? "" : ": ",
                 e ? e : "dlopen failed",
                 dep && strstr(dep, "libvulkan")
                     ? " (install the Vulkan loader, e.g. libvulkan1 or vulkan-loader, and a driver)"
                     : "");
    } else if (!(ops = check_module(h, path, why, sizeof(why)))) {
        dlclose(h);   /* a refused module is closed; a loaded one stays for the process */
    }
    if (!ops && !se->rejected) {
        se->rejected = 1;
        if (se->err && se->cap) snprintf(se->err, se->cap, "%s", why);
    }
    return ops;
}

/* Whether dir is a davros source tree (where ./davros keeps its module in
 * build/), not an install directory such as ~/.local/bin. */
static int is_source_tree(const char *dir) {
    char p[PATH_MAX];
    if (snprintf(p, sizeof(p), "%s/Makefile", dir) >= (int)sizeof(p) || access(p, F_OK) != 0) return 0;
    return snprintf(p, sizeof(p), "%s/src/backend/backend.c", dir) < (int)sizeof(p) && access(p, F_OK) == 0;
}

/* Finds davros-<name>.so and loads it. Returns its ops, or NULL with err set. */
static const DvBackendOps *load_module(const char *name, char *err, size_t cap) {
    char file[64], dir[PATH_MAX], exe[PATH_MAX];
    snprintf(file, sizeof(file), "davros-%s" MODULE_SUFFIX, name);
    Search se = { file, err, cap, 0 };
    const DvBackendOps *ops = NULL;
    int have_exe = exe_dir(exe, sizeof(exe)) == 0;
    if (have_exe) ops = try_dir(&se, exe);
    const char *env = getenv("DAVROS_BACKEND_PATH");
    while (!ops && env && *env) {
        const char *end = strchr(env, PATH_LIST_SEP);
        size_t len = end ? (size_t)(end - env) : strlen(env);
        if (len > 0 && len < sizeof(dir) && path_is_absolute(env)) {
            memcpy(dir, env, len);
            dir[len] = '\0';
            ops = try_dir(&se, dir);
        }
        env = end ? end + 1 : NULL;
    }
    if (!ops && have_exe && is_source_tree(exe) &&
        snprintf(dir, sizeof(dir), "%s/build", exe) < (int)sizeof(dir))
        ops = try_dir(&se, dir);
    if (!ops && !se.rejected && err && cap)
        snprintf(err, cap, "%s not found next to the binary or in $DAVROS_BACKEND_PATH "
                 "(absolute directories)", file);
    return ops;
}

const DvBackendOps *dv_backend_load(const char *name, char *err, size_t err_cap) {
    if (!name || !*name || strlen(name) >= sizeof(g_cache[0].name) || strchr(name, '/') || strchr(name, '\\')) {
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
    const DvBackendOps *ops = load_module(name, err, err_cap);
    if (ops && g_n_cached < MAX_CACHED) {
        snprintf(g_cache[g_n_cached].name, sizeof(g_cache[0].name), "%s", name);
        g_cache[g_n_cached].ops = ops;
        g_n_cached++;
    }
    pthread_mutex_unlock(&g_lock);
    return ops;
}

int dv_fence_wait_ms(int fd, int timeout_ms) {
#if defined(_WIN32)
    (void)timeout_ms;
    return fd < 0 ? 0 : -1;
#else
    struct pollfd pf = { fd, POLLIN, 0 };
    int r;
    do r = poll(&pf, 1, timeout_ms);
    while (r < 0 && errno == EINTR);
    close(fd);
    return r > 0 ? 0 : -1;
#endif
}

int dv_fence_wait(int fd) { return dv_fence_wait_ms(fd, 60 * 1000); }

int dv_part_begin(const DvBackendOps *ops, DvPart *p, const DvStep *s, DvFence *f) {
    f->fd = -1;
    f->fn = NULL;
    f->arg = NULL;
    t_capture = f;
    int rc = ops->begin(p, s, &f->fd);
    t_capture = NULL;
    return rc;
}

int dv_part_prefill_begin(const DvBackendOps *ops, DvPart *p, const DvPrefill *s, DvFence *f) {
    f->fd = -1;
    f->fn = NULL;
    f->arg = NULL;
    t_capture = f;
    int rc = ops->prefill_begin(p, s);
    t_capture = NULL;
    /* A chunk that did not start has nothing to wait for. */
    if (rc != 0) f->fn = NULL;
    return rc;
}

/* The slice a wait offload's fn waits at a time here: a step that never
 * completes is noticed at the limit, give or take one slice. */
#define DV_WAIT_SLICE_NS (100LL * 1000 * 1000)

int dv_fence_wait_any(DvFence *f, int timeout_ms) {
    if (f->fd >= 0) {
        int rc = dv_fence_wait_ms(f->fd, timeout_ms);
        f->fd = -1;
        return rc;
    }
    if (!f->fn) return 0;
    int64_t left = timeout_ms < 0 ? -1 : (int64_t)timeout_ms * 1000000;
    int rc;
    do {
        int64_t slice = left >= 0 && left < DV_WAIT_SLICE_NS ? left : DV_WAIT_SLICE_NS;
        rc = f->fn(f->arg, slice);
        if (left >= 0) left -= slice;
    } while (rc == 1 && left != 0);
    f->fn = NULL;
    return rc == 0 ? 0 : -1;
}

int dv_parts_begin(const DvBackendOps *const *ops, DvPart *const *part, int n, const DvStep *s,
                   int *fence_fd) {
    *fence_fd = -1;
    if (n < 1 || !s) return -1;
    DvStep st = *s;
    for (int i = 0; i < n; i++) {
        int fd = -1;
        if (ops[i]->begin(part[i], &st, &fd) != 0) return -1;
        if (i == n - 1) {
            *fence_fd = fd;
            return 0;
        }
        if (fd >= 0 && dv_fence_wait(fd) != 0) {
            (void)ops[i]->end(part[i]);
            return -1;
        }
        const float *h = ops[i]->end(part[i]);
        if (!h) return -1;
        st.tokens = NULL;
        st.x = h;
    }
    return -1;
}

/* ── KV by position (DvKvIo, ABI DV_ABI_KV_IO) ─────────────────────────── */

size_t dv_kv_bytes(int type, size_t n) {
    switch (type) {
    case DV_KV_F32: return n * 4;
    case DV_KV_F16: return n * 2;
    case DV_KV_Q8:  return n / 32 * 34;
    default:        return 0;
    }
}

int dv_kv_to_f32(int type, const void *src, size_t n, float *dst) {
    const unsigned char *b = (const unsigned char *)src;
    if (type == DV_KV_F32) {
        memcpy(dst, src, n * sizeof(float));
        return 0;
    }
    if (type == DV_KV_F16) {
        for (size_t i = 0; i < n; i++) {
            uint16_t h;
            memcpy(&h, b + 2 * i, 2);
            dst[i] = tn_f16_to_f32(h);
        }
        return 0;
    }
    if (type != DV_KV_Q8 || n % 32) return -1;
    for (size_t blk = 0; blk < n / 32; blk++, b += 34) {
        uint16_t h;
        memcpy(&h, b, 2);
        const float sc = tn_f16_to_f32(h);
        for (int i = 0; i < 32; i++) dst[blk * 32 + (size_t)i] = (float)(int8_t)b[2 + i] * sc;
    }
    return 0;
}

int dv_kv_from_f32(int type, const float *src, size_t n, void *dst) {
    unsigned char *b = (unsigned char *)dst;
    if (type == DV_KV_F32) {
        memcpy(dst, src, n * sizeof(float));
        return 0;
    }
    if (type == DV_KV_F16) {
        for (size_t i = 0; i < n; i++) {
            uint16_t h = dv_float_to_half(src[i]);
            memcpy(b + 2 * i, &h, 2);
        }
        return 0;
    }
    if (type != DV_KV_Q8 || n % 32) return -1;
    for (size_t blk = 0; blk < n / 32; blk++, b += 34) {
        const float *x = src + blk * 32;
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) amax = fabsf(x[i]) > amax ? fabsf(x[i]) : amax;
        const uint16_t h = dv_float_to_half(amax / 127.0f);
        const float sc = tn_f16_to_f32(h), inv = sc > 0.0f ? 1.0f / sc : 0.0f;
        memcpy(b, &h, 2);
        for (int i = 0; i < 32; i++) {
            float q = roundf(x[i] * inv);
            b[2 + i] = (unsigned char)(int8_t)(q > 127.0f ? 127.0f : q < -127.0f ? -127.0f : q);
        }
    }
    return 0;
}
