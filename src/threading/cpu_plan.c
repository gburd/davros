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

/* The physical cores (one CPU each, the lowest of its siblings: cpu ==
 * core), fastest perf class first, then node, then CPU number. */
static int cmp_core(const void *a, const void *b) {
    const CpuPlanCpu *x = (const CpuPlanCpu *)a, *y = (const CpuPlanCpu *)b;
    if (x->perf_class != y->perf_class) return x->perf_class - y->perf_class;
    if (x->node != y->node) return x->node - y->node;
    return x->cpu - y->cpu;
}

int cpu_plan_engines(const CpuPlanCpu *host, int n, int n_eng, int per, int *cpus) {
    if (!host || n < 1 || n_eng < 1 || per < 1 || !cpus) return -1;
    /* Step 1: one entry per physical core. A CPU whose core is unknown
     * (-1) counts as its own core. */
    CpuPlanCpu *core = (CpuPlanCpu *)malloc((size_t)n * sizeof(*core));
    if (!core) return -1;
    int nc = 0;
    for (int i = 0; i < n; i++)
        if (host[i].core < 0 || host[i].core == host[i].cpu) core[nc++] = host[i];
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
    xtc_topo_cpu_t first = XTC_TOPO_CPU_INIT;
    int n = xtc_topology(&first, 1);
    if (n < 1) return -1;
    xtc_topo_cpu_t *t = (xtc_topo_cpu_t *)calloc((size_t)n, sizeof(*t));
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
    v = 0;
    for (int i = 0; i < n; i++) v += h[i].core < 0 || h[i].core == h[i].cpu;
    free(h);
    if (v < 1) v = physical_fallback();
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
