#include "threading/cache_probe.h"
#include "core/log.h"
#include "core/platform.h"
#include <xtc.h>
#include <xtc_fs.h>
#include <xtc_inject.h>
#include <xtc_sync.h>
#include <xtc_thread.h>
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <ctype.h>

#if TN_ARCH_X86
#include "core/x86_cpuid.h"
#endif

long long tn_cache_parse_size(const char *s) {
    if (!s) return -1;
    while (isspace((unsigned char)*s)) s++;
    if (!isdigit((unsigned char)*s)) return -1;
    char *end = NULL;
    long long v = strtoll(s, &end, 10);
    if (v < 0) return -1;
    while (end && isspace((unsigned char)*end)) end++;
    if (end && (*end == 'K' || *end == 'k')) v *= 1024LL;
    else if (end && (*end == 'M' || *end == 'm')) v *= 1024LL * 1024LL;
    else if (end && (*end == 'G' || *end == 'g')) v *= 1024LL * 1024LL * 1024LL;
    else if (end && *end && !isspace((unsigned char)*end)) return -1;
    return v;
}

static int read_line(const char *path, char *buf, size_t cap) {
    FILE *f = fopen(path, "r");
    if (!f) return 0;
    int ok = fgets(buf, (int)cap, f) != NULL;
    fclose(f);
    if (ok) buf[strcspn(buf, "\r\n")] = '\0';
    return ok;
}

void tn_cache_merge_max(CacheInfo *acc, const CacheInfo *one) {
    if (one->l1d_bytes > acc->l1d_bytes) acc->l1d_bytes = one->l1d_bytes;
    if (one->l2_bytes > acc->l2_bytes) acc->l2_bytes = one->l2_bytes;
    if (one->l3_bytes > acc->l3_bytes) acc->l3_bytes = one->l3_bytes;
    if (one->line_bytes > 0) acc->line_bytes = one->line_bytes;
}

/* The data and unified caches of one CPU's sysfs directory, cpu_dir
 * (".../cpu<N>"), into one. Returns 1 when any was found. */
static int sysfs_one_cpu(const char *cpu_dir, CacheInfo *one) {
    int found = 0;
    for (int idx = 0; idx < 8; idx++) {
        char path[640], level[16], type[32], size[32], line[16];
        snprintf(path, sizeof(path), "%s/cache/index%d/level", cpu_dir, idx);
        if (!read_line(path, level, sizeof(level))) break;
        snprintf(path, sizeof(path), "%s/cache/index%d/type", cpu_dir, idx);
        if (!read_line(path, type, sizeof(type))) continue;
        snprintf(path, sizeof(path), "%s/cache/index%d/size", cpu_dir, idx);
        if (!read_line(path, size, sizeof(size))) continue;
        long long bytes = tn_cache_parse_size(size);
        if (bytes <= 0) continue;
        int lv = atoi(level);
        if (strcmp(type, "Instruction") == 0) continue;
        if (lv == 1) one->l1d_bytes = (int)bytes;
        else if (lv == 2) one->l2_bytes = (int)bytes;
        else if (lv == 3) one->l3_bytes = bytes;
        snprintf(path, sizeof(path), "%s/cache/index%d/coherency_line_size", cpu_dir, idx);
        if (read_line(path, line, sizeof(line)) && atoi(line) > 0) one->line_bytes = atoi(line);
        found = 1;
    }
    return found;
}

/* 1 when name is "cpu" and digits only ("cpu12", not "cpufreq"). */
static int is_cpu_dir(const char *name) {
    if (strncmp(name, "cpu", 3) != 0 || !name[3]) return 0;
    for (const char *p = name + 3; *p; p++)
        if (!isdigit((unsigned char)*p)) return 0;
    return 1;
}

int tn_cache_probe_sysfs(const char *cpu_root, CacheInfo *ci) {
    xtc_fs_dir_t *d = NULL;
    if (xtc_fs_dir_open(cpu_root, &d) != XTC_OK) return 0;
    int found = 0;
    const char *name = NULL;
    while (xtc_fs_dir_next(d, &name) == XTC_OK && name) {
        if (!is_cpu_dir(name)) continue;
        char dir[512];
        snprintf(dir, sizeof(dir), "%s/%s", cpu_root, name);
        CacheInfo one;
        memset(&one, 0, sizeof(one));
        if (!sysfs_one_cpu(dir, &one)) continue;
        tn_cache_merge_max(ci, &one);
        found = 1;
    }
    xtc_fs_dir_close(d);
    return found && ci->l1d_bytes > 0;
}

#if TN_ARCH_X86
/* The CPUID leaf that describes this CPU's caches: 4, or AMD's 0x8000001D
 * with the same registers.  AMD leaves leaf 4 empty and has its own where
 * 0x80000001 ECX[22] (topology extensions) is set. */
static unsigned cpuid_cache_leaf(void) {
    unsigned eax, ebx, ecx, edx;
    if (__get_cpuid_count(4, 0, &eax, &ebx, &ecx, &edx) && (eax & 0x1f) != 0) return 4;
    if (__get_cpuid(0x80000001u, &eax, &ebx, &ecx, &edx) && ((ecx >> 22) & 1)) return 0x8000001Du;
    return 4;
}

/* The CPUID cache leaf (deterministic cache parameters) of the CPU the
 * calling thread runs on, merged into ci level by level as the larger size.
 * Returns 1 when it reported any data or unified cache. */
static int cpuid_this_cpu(CacheInfo *ci) {
    unsigned eax, ebx, ecx, edx;
    const unsigned leaf = cpuid_cache_leaf();
    int found = 0;
    CacheInfo one;
    memset(&one, 0, sizeof(one));
    for (unsigned sub = 0; sub < 8; sub++) {
        if (!__get_cpuid_count(leaf, sub, &eax, &ebx, &ecx, &edx)) break;
        unsigned type = eax & 0x1f;          /* 0 = no more caches, 2 = instruction */
        if (type == 0) break;
        if (type == 2) continue;
        unsigned level = (eax >> 5) & 0x7;
        long long ways = ((ebx >> 22) & 0x3ff) + 1, parts = ((ebx >> 12) & 0x3ff) + 1;
        long long line = (ebx & 0xfff) + 1, sets = (long long)ecx + 1;
        long long bytes = ways * parts * line * sets;
        if (level == 1) one.l1d_bytes = (int)bytes;
        else if (level == 2) one.l2_bytes = (int)bytes;
        else if (level == 3) one.l3_bytes = bytes;
        one.line_bytes = (int)line;
        found = 1;
    }
    tn_cache_merge_max(ci, &one);
    return found;
}

/* Whether two CPUs of this host can report different caches, so that each
 * must be read.  Intel says so in its hybrid flag, CPUID.07H:EDX[15] (an
 * i9-12900H's P-cores have 1280 KiB of L2, its E-cores 2048 KiB).  AMD has
 * no such flag, and some parts have core complexes with L3s of unlike size
 * (a 7950X3D's 96 and 32 MiB), so there it is always 1. */
static int x86_caches_may_differ(void) {
    unsigned eax, ebx, ecx, edx;
    if (cpuid_cache_leaf() != 4) return 1;
    if (!__get_cpuid(0, &eax, &ebx, &ecx, &edx) || eax < 7) return 0;
    if (!__get_cpuid_count(7, 0, &eax, &ebx, &ecx, &edx)) return 0;
    return (edx >> 15) & 1;
}

/* The walk over every CPU, shared by its thread and the caller: either may
 * be the last to let go (the caller stops waiting on a CPU that does not
 * run the thread), so it is on the heap and counted. */
typedef struct {
    pthread_mutex_t mu;
    xtc_notify_t   *tick;      /* signalled after each CPU and at the end */
    CacheInfo       ci;        /* what the thread read so far */
    int             read;      /* some CPU reported a data cache */
    int             n_done;    /* CPUs read */
    int             at_cpu;    /* the CPU the thread is pinning to next, or -1 */
    int             finished;
    int             refs;
} CpuidWalk;

static void walk_release(CpuidWalk *w) {
    pthread_mutex_lock(&w->mu);
    const int last = --w->refs == 0;
    pthread_mutex_unlock(&w->mu);
    if (!last) return;
    xtc_notify_destroy(w->tick);
    pthread_mutex_destroy(&w->mu);
    free(w);
}

/* One CPU's caches into the walk, under its lock. */
static void walk_add(CpuidWalk *w, const CacheInfo *one, int found, int next_cpu) {
    pthread_mutex_lock(&w->mu);
    tn_cache_merge_max(&w->ci, one);
    w->read |= found;
    w->n_done++;
    w->at_cpu = next_cpu;
    pthread_mutex_unlock(&w->mu);
    (void)xtc_notify_signal(w->tick);
}

/* The walk's thread: the cache leaf on every usable CPU in turn (xtc_topology
 * lists them, xtc_thread_set_cpus pins), so each level is the largest any core
 * reports whichever core the process started on.  Where the platform cannot
 * list or pin (macOS has no hard affinity), one read on whatever CPU this
 * thread is on.  Pinning on a thread of its own leaves the caller's
 * affinity alone. */
static void *cpuid_walk_main(void *arg) {
    CpuidWalk *w = (CpuidWalk *)arg;
    xtc_topology_cpu_t first = XTC_TOPOLOGY_CPU_INIT;
    int n = xtc_topology(&first, 1);
    xtc_topology_cpu_t *cpus =
        n > 0 ? (xtc_topology_cpu_t *)calloc((size_t)n, sizeof(*cpus)) : NULL;
    if (cpus) {
        cpus[0].size = sizeof(cpus[0]);
        int got = xtc_topology(cpus, n);   /* a CPU that came online since counts, unlisted */
        n = got < n ? got : n;
    }
    int pinned = 0;
    for (int i = 0; cpus && i < n; i++) {
        pthread_mutex_lock(&w->mu);
        w->at_cpu = cpus[i].cpu;
        pthread_mutex_unlock(&w->mu);
        XTC_INJECTION_POINT("davros.cache_probe.cpu");   /* tests: a CPU that never runs */
        if (xtc_thread_set_cpus(&cpus[i].cpu, 1) != XTC_OK) break;
        CacheInfo one;
        memset(&one, 0, sizeof(one));
        walk_add(w, &one, cpuid_this_cpu(&one), -1);
        pinned = 1;
    }
    free(cpus);
    if (!pinned) {
        CacheInfo one;
        memset(&one, 0, sizeof(one));
        walk_add(w, &one, cpuid_this_cpu(&one), -1);
    }
    pthread_mutex_lock(&w->mu);
    w->finished = 1;
    pthread_mutex_unlock(&w->mu);
    (void)xtc_notify_signal(w->tick);
    walk_release(w);
    return NULL;
}

/* Runs the walk and waits for it, at most CACHE_PROBE_CPU_TIMEOUT_MS per
 * CPU: a CPU that never runs the thread (another process spinning on it in
 * the kernel, nuc 2026-12-02) would otherwise stop the start for good.  On
 * a timeout it logs the CPU, keeps what the CPUs before it reported and
 * leaves the thread to finish, or not, on its own.  Returns 1 when some
 * CPU reported a data cache. */
static int cpuid_walk(CacheInfo *ci) {
    CpuidWalk *w = (CpuidWalk *)calloc(1, sizeof(*w));
    if (!w) return cpuid_this_cpu(ci);
    pthread_mutex_init(&w->mu, NULL);
    w->refs = 2;
    w->at_cpu = -1;
    pthread_t th;
    if (xtc_notify_create(NULL, &w->tick) != XTC_OK ||
        pthread_create(&th, NULL, cpuid_walk_main, w) != 0) {
        if (w->tick) xtc_notify_destroy(w->tick);
        pthread_mutex_destroy(&w->mu);
        free(w);
        return cpuid_this_cpu(ci);
    }
    (void)pthread_detach(th);
    const int64_t wait_ns = (int64_t)CACHE_PROBE_CPU_TIMEOUT_MS * 1000000;
    int last_done = 0, stalled = 0, at_cpu = -1;
    for (;;) {
        const int rc = xtc_notify_wait(w->tick, wait_ns);
        pthread_mutex_lock(&w->mu);
        const int finished = w->finished, done = w->n_done;
        at_cpu = w->at_cpu;
        pthread_mutex_unlock(&w->mu);
        if (finished) break;
        if (rc != XTC_OK && done == last_done) { stalled = 1; break; }
        last_done = done;
    }
    pthread_mutex_lock(&w->mu);
    tn_cache_merge_max(ci, &w->ci);
    const int read = w->read, done = w->n_done;
    pthread_mutex_unlock(&w->mu);
    if (stalled)
        DLOG_WARN("[cache] CPU {} did not run the cache probe in {} ms; using the caches of the "
                  "{} CPUs read before it", at_cpu, CACHE_PROBE_CPU_TIMEOUT_MS, done);
    walk_release(w);
    return read;
}
#endif

int tn_cache_probe_cpuid(CacheInfo *ci, int every_cpu) {
#if TN_ARCH_X86
    if (every_cpu) (void)cpuid_walk(ci);
    else (void)cpuid_this_cpu(ci);
    return ci->l1d_bytes > 0;
#else
    (void)ci;
    (void)every_cpu;
    return 0;
#endif
}

static int probe_cpuid(CacheInfo *ci) {
#if TN_ARCH_X86
    return tn_cache_probe_cpuid(ci, x86_caches_may_differ());
#else
    return tn_cache_probe_cpuid(ci, 0);
#endif
}

#if TN_WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>

/* The data and unified caches Windows reports, by level: L1d and L2 as
 * one core's, L3 as the largest shared one. Returns 1 when any was found. */
static int probe_windows(CacheInfo *ci) {
    DWORD len = 0;
    (void)GetLogicalProcessorInformationEx(RelationCache, NULL, &len);
    char *buf = len ? (char *)malloc(len) : NULL;
    if (!buf) return 0;
    int found = 0;
    if (GetLogicalProcessorInformationEx(RelationCache, (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)buf,
                                         &len)) {
        for (DWORD off = 0; off < len;) {
            PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX r = (PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX)(buf + off);
            const CACHE_RELATIONSHIP *c = &r->Cache;
            if (c->Type != CacheInstruction) {
                int bytes = (int)c->CacheSize;
                if (c->Level == 1 && bytes > ci->l1d_bytes) ci->l1d_bytes = bytes;
                if (c->Level == 2 && bytes > ci->l2_bytes) ci->l2_bytes = bytes;
                if (c->Level == 3 && bytes > ci->l3_bytes) ci->l3_bytes = bytes;
                if (c->LineSize) ci->line_bytes = c->LineSize;
                found = 1;
            }
            off += r->Size;
        }
    }
    free(buf);
    return found;
}
#endif

static CacheInfo g_cache;
static int g_cache_ready;

const CacheInfo *tn_cache_info(void) {
    if (g_cache_ready) return &g_cache;
    CacheInfo ci;
    memset(&ci, 0, sizeof(ci));
    ci.line_bytes = CACHE_PROBE_FALLBACK_LINE;
    if (tn_cache_probe_sysfs("/sys/devices/system/cpu", &ci)) ci.source = 1;
#if TN_WIN32
    else if (probe_windows(&ci)) ci.source = 3;
#endif
    else {
        memset(&ci, 0, sizeof(ci));
        ci.line_bytes = CACHE_PROBE_FALLBACK_LINE;
        if (probe_cpuid(&ci)) ci.source = 2;
    }
    if (ci.l1d_bytes <= 0) ci.l1d_bytes = CACHE_PROBE_FALLBACK_L1D;
    if (ci.l2_bytes <= 0) ci.l2_bytes = CACHE_PROBE_FALLBACK_L2;
    g_cache = ci;
    g_cache_ready = 1;
    return &g_cache;
}

int tn_cache_rows_fitting_l1(int row_bytes, double fraction) {
    if (row_bytes <= 0) return 1;
    if (fraction <= 0.0) fraction = 0.5;
    long long rows = (long long)((double)tn_cache_info()->l1d_bytes * fraction) / row_bytes;
    return rows < 1 ? 1 : (rows > 1 << 20 ? 1 << 20 : (int)rows);
}

const char *tn_cache_source_name(int source) {
    return source == 1 ? "sysfs" : source == 2 ? "cpuid" : source == 3 ? "windows" : "fallback";
}
