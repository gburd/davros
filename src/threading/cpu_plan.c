/*
 * threading/cpu_plan.c: see threading/cpu_plan.h.
 */
#include "threading/cpu_plan.h"
#include "core/platform.h"

#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xtc.h>
#include <xtc_thread.h>

#if TN_POSIX
#include <unistd.h>
#endif
#if defined(__FreeBSD__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif

/* The physical cores (one usable CPU each), fastest perf class first, then
 * node, then CPU number. */
static int cmp_core(const void *a, const void *b) {
    const CpuPlanCpu *x = (const CpuPlanCpu *)a, *y = (const CpuPlanCpu *)b;
    if (x->perf_class != y->perf_class) return x->perf_class - y->perf_class;
    if (x->node != y->node) return x->node - y->node;
    return x->cpu - y->cpu;
}

/* By core, then CPU: a core's usable siblings next to each other, its
 * lowest first. */
static int cmp_sibling(const void *a, const void *b) {
    const CpuPlanCpu *x = (const CpuPlanCpu *)a, *y = (const CpuPlanCpu *)b;
    if (x->core != y->core) return x->core - y->core;
    return x->cpu - y->cpu;
}

/* One entry per physical core into a malloc'd array (*out): the lowest
 * usable CPU of each. xtc_topology lists only the usable CPUs, but `core`
 * names the core's lowest sibling whether it is usable or not, so a mask
 * that holds a core's second sibling and not its first must still count
 * that core. A CPU whose core is unknown (-1) is its own core. Returns
 * the count, or -1 when memory ran out. */
static int distinct_cores(const CpuPlanCpu *host, int n, CpuPlanCpu **out) {
    CpuPlanCpu *c = (CpuPlanCpu *)malloc((size_t)(n > 0 ? n : 1) * sizeof(*c));
    *out = c;
    if (!c) return -1;
    /* Unknown cores first, each kept; then the known ones by core, and of
     * each run of siblings only the first (the lowest CPU). */
    int nc = 0;
    for (int i = 0; i < n; i++)
        if (host[i].core < 0) c[nc++] = host[i];
    int known = nc, m = nc;
    for (int i = 0; i < n; i++)
        if (host[i].core >= 0) c[m++] = host[i];
    qsort(c + known, (size_t)(m - known), sizeof(*c), cmp_sibling);
    for (int i = known; i < m; i++)
        if (nc == known || c[i].core != c[nc - 1].core) c[nc++] = c[i];
    return nc;
}

int cpu_plan_count_cores(const CpuPlanCpu *host, int n) {
    CpuPlanCpu *c = NULL;
    int nc = host && n > 0 ? distinct_cores(host, n, &c) : 0;
    free(c);
    return nc > 0 ? nc : 0;
}

int cpu_plan_engines(const CpuPlanCpu *host, int n, int n_eng, int per, int *cpus) {
    if (!host || n < 1 || n_eng < 1 || per < 1 || !cpus) return -1;
    /* Step 1: one entry per physical core, its lowest usable CPU. */
    CpuPlanCpu *core = NULL;
    int nc = distinct_cores(host, n, &core);
    if (nc < n_eng * per) {
        free(core);
        return -1;
    }
    qsort(core, (size_t)nc, sizeof(*core), cmp_core);
    /* Step 2: engine by engine, the first `per` unused cores of one node
     * when a node still has that many, else the first unused ones. */
    unsigned char *used = (unsigned char *)calloc((size_t)nc, 1);
    if (!used) {
        free(core);
        return -1;
    }
    for (int e = 0; e < n_eng; e++) {
        int node = -2;   /* the node to take from, once one has room */
        for (int i = 0; i < nc && node == -2; i++) {
            if (used[i]) continue;
            int room = 0;
            for (int j = i; j < nc; j++) room += !used[j] && core[j].node == core[i].node;
            if (room >= per) node = core[i].node;
        }
        for (int i = 0, k = 0; i < nc && k < per; i++) {
            if (used[i] || (node != -2 && core[i].node != node)) continue;
            used[i] = 1;
            cpus[e * per + k++] = core[i].cpu;
        }
        /* No node had room: the loop above took any unused cores (node -2). */
    }
    free(used);
    free(core);
    return 0;
}

int cpu_plan_topology(CpuPlanCpu **out) {
    *out = NULL;
    xtc_topology_cpu_t first = XTC_TOPOLOGY_CPU_INIT;
    int n = xtc_topology(&first, 1);
    if (n < 1) return -1;
    xtc_topology_cpu_t *t = (xtc_topology_cpu_t *)calloc((size_t)n, sizeof(*t));
    CpuPlanCpu *c = (CpuPlanCpu *)calloc((size_t)n, sizeof(*c));
    if (!t || !c) {
        free(t);
        free(c);
        return -1;
    }
    t[0].size = sizeof(t[0]);
    int got = xtc_topology(t, n);   /* a CPU that came online since counts, unlisted */
    if (got < n) n = got;
    for (int i = 0; i < n; i++)
        c[i] = (CpuPlanCpu){ t[i].cpu, t[i].core, t[i].node, t[i].perf_class };
    free(t);
    *out = c;
    return n;
}

/* Where xtc_topology has nothing (macOS): the platform's own count. */
static int physical_fallback(void) {
#if defined(__APPLE__)
    /* popen, not sysctlbyname: sys/sysctl.h clashes with strict C99. */
    FILE *f = popen("sysctl -n hw.physicalcpu 2>/dev/null", "r");
    if (f) {
        int n = 0;
        int ok = fscanf(f, "%d", &n) == 1 && n > 0;
        pclose(f);
        if (ok) return n;
    }
#endif
    int n = xtc_ncpus() / 2;
    return n > 0 ? n : 1;
}

int tn_cpu_physical_cores(void) {
    static atomic_int cached;
    int v = atomic_load(&cached);
    if (v > 0) return v;
    CpuPlanCpu *h = NULL;
    int n = cpu_plan_topology(&h);
    v = n > 0 ? cpu_plan_count_cores(h, n) : 0;
    free(h);
    if (v < 1) v = physical_fallback();
    atomic_store(&cached, v);
    return v;
}

#if defined(__linux__)
/* The first number of a sysfs CPU list ("0,8", "0-1"), or -1. */
static int first_cpu_of(const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return -1;
    int c = -1;
    if (fscanf(f, "%d", &c) != 1) c = -1;
    fclose(f);
    return c;
}

/* The distinct cores of the online CPUs: each online CPU's core named by
 * the lowest CPU of its core_cpus_list (thread_siblings_list on kernels
 * before 5.7). 0 when sysfs cannot say. */
static int linux_host_cores(void) {
    FILE *f = fopen("/sys/devices/system/cpu/online", "r");
    if (!f) return 0;
    char list[1024];
    char *ok = fgets(list, sizeof(list), f);
    fclose(f);
    if (!ok) return 0;
    enum { MAXC = 4096 };
    unsigned char *seen = (unsigned char *)calloc(MAXC, 1);
    if (!seen) return 0;
    int n = 0;
    for (char *p = list; *p && *p != '\n';) {
        char *end;
        long a = strtol(p, &end, 10), b = a;
        if (end == p) break;
        if (*end == '-') b = strtol(end + 1, &end, 10);
        for (long c = a; c <= b && c < MAXC; c++) {
            char path[96];
            snprintf(path, sizeof(path),
                     "/sys/devices/system/cpu/cpu%ld/topology/core_cpus_list", c);
            int core = first_cpu_of(path);
            if (core < 0) {
                snprintf(path, sizeof(path),
                         "/sys/devices/system/cpu/cpu%ld/topology/thread_siblings_list", c);
                core = first_cpu_of(path);
            }
            if (core < 0) core = (int)c;   /* no topology: a core of one */
            if (core < MAXC && !seen[core]) {
                seen[core] = 1;
                n++;
            }
        }
        p = *end == ',' ? end + 1 : end;
    }
    free(seen);
    return n;
}
#endif

int tn_cpu_host_cores(void) {
    static atomic_int cached;
    int v = atomic_load(&cached);
    if (v > 0) return v;
#if defined(__linux__)
    v = linux_host_cores();
#elif defined(__FreeBSD__)
    /* The machine's cores: libxtc's topology honours the cpuset (2.6). */
    int cores = 0;
    size_t len = sizeof(cores);
    if (sysctlbyname("kern.smp.cores", &cores, &len, NULL, 0) == 0 && cores > 0) v = cores;
#endif
    if (v < tn_cpu_physical_cores()) v = tn_cpu_physical_cores();
    atomic_store(&cached, v);
    return v;
}

void tn_cpu_model_name(char *buf, size_t n) {
    if (!buf || n == 0) return;
    buf[0] = '\0';
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (!f) return;
    char line[256];
    while (fgets(line, sizeof(line), f)) {
        if (strncmp(line, "model name", 10) != 0) continue;
        char *p = strchr(line, ':');
        if (p) {
            p++;
            while (*p == ' ') p++;
            p[strcspn(p, "\r\n")] = '\0';
            snprintf(buf, n, "%s", p);
        }
        break;
    }
    fclose(f);
}
