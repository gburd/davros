#include "threading/cache_probe.h"
#include "core/platform.h"
#include <xtc.h>
#include <xtc_fs.h>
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
/* CPUID leaf 4 (deterministic cache parameters) of the CPU the calling
 * thread runs on, merged into ci level by level as the larger size.
 * Returns 1 when it reported any data or unified cache. */
static int cpuid_this_cpu(CacheInfo *ci) {
    unsigned eax, ebx, ecx, edx;
    int found = 0;
    CacheInfo one;
    memset(&one, 0, sizeof(one));
    for (unsigned sub = 0; sub < 8; sub++) {
        if (!__get_cpuid_count(4, sub, &eax, &ebx, &ecx, &edx)) break;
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

/* Runs on a thread of its own, so pinning it leaves the caller's affinity
 * alone: leaf 4 on every usable CPU in turn (xtc_topology lists them,
 * xtc_thread_set_cpus pins), because a hybrid CPU's cores answer with
 * their own caches (an i9-12900H's P-cores 1280 KiB of L2, its E-cores
 * 2048 KiB) and the largest per level is the same whichever core the
 * process started on. Where the platform cannot list or pin (macOS has no
 * hard affinity), one read on whatever CPU this thread is on. */
static void *cpuid_all_main(void *arg) {
    CacheInfo *ci = (CacheInfo *)arg;
    xtc_topo_cpu_t first = XTC_TOPO_CPU_INIT;
    int n = xtc_topology(&first, 1);
    xtc_topo_cpu_t *cpus = n > 0 ? (xtc_topo_cpu_t *)calloc((size_t)n, sizeof(*cpus)) : NULL;
    if (cpus) {
        cpus[0].size = sizeof(cpus[0]);
        int got = xtc_topology(cpus, n);   /* a CPU that came online since counts, unlisted */
        n = got < n ? got : n;
    }
    int read = 0;
    for (int i = 0; cpus && i < n; i++) {
        if (xtc_thread_set_cpus(&cpus[i].cpu, 1) != XTC_OK) break;
        read |= cpuid_this_cpu(ci);
    }
    free(cpus);
    if (!read) (void)cpuid_this_cpu(ci);
    return NULL;
}
#endif

static int probe_cpuid(CacheInfo *ci) {
#if TN_ARCH_X86
    pthread_t th;
    if (pthread_create(&th, NULL, cpuid_all_main, ci) == 0) pthread_join(th, NULL);
    else (void)cpuid_this_cpu(ci);
    return ci->l1d_bytes > 0;
#else
    (void)ci;
    return 0;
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
