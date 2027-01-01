/*
 * tests/test_cpu_plan.c: threading/cpu_plan (ROADMAP 2.11), which CPUs
 * each of --engines N engines' threads run on, on made-up hosts: one CPU
 * per physical core, the fastest cores first, one NUMA node per engine
 * while a node has room, and no plan when there are too few cores.
 */
#include "test_harness.h"
#include "core/calibration.h"
#include "threading/cpu_plan.h"
#include "threading/thread_pool.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdatomic.h>
#include <xtc.h>
#include <xtc_thread.h>

/* A host of n_cores cores with `smt` siblings each, cores split evenly over
 * n_nodes nodes; CPU numbering as Linux does it on Intel: the first
 * sibling of every core, then the second ones. */
static int make_host(CpuPlanCpu *h, int n_cores, int smt, int n_nodes) {
    int n = 0;
    for (int s = 0; s < smt; s++)
        for (int c = 0; c < n_cores; c++) {
            h[n] = (CpuPlanCpu){ s * n_cores + c, c, c * n_nodes / n_cores, 0 };
            n++;
        }
    return n;
}

static void test_one_socket_smt(void) {
    CpuPlanCpu h[32];
    int n = make_host(h, 8, 2, 1), cpus[16];
    TEST_ASSERT_EQ(cpu_plan_engines(h, n, 2, 4, cpus), 0, "2 engines x 4 on 8 cores");
    int ok = 1;
    for (int i = 0; i < 8; i++) ok = ok && cpus[i] == i;   /* first siblings, in order */
    TEST_ASSERT(ok, "each engine its own cores, no SMT sibling");
    TEST_ASSERT_EQ(cpu_plan_engines(h, n, 2, 5, cpus), -1, "10 threads on 8 cores: no plan");
}

static void test_two_nodes(void) {
    CpuPlanCpu h[64];
    int n = make_host(h, 16, 2, 2), cpus[32];
    TEST_ASSERT_EQ(cpu_plan_engines(h, n, 2, 8, cpus), 0, "2 engines x 8 on 2 nodes of 8");
    int same0 = 1, same1 = 1;
    for (int i = 0; i < 8; i++) {
        same0 = same0 && h[cpus[i]].node == 0;
        same1 = same1 && h[cpus[8 + i]].node == 1;
    }
    TEST_ASSERT(same0 && same1, "engine 0 on node 0, engine 1 on node 1");
    /* 3 engines of 6 on 2 nodes of 8: the first two fit a node each; the
     * third takes what is left on both. */
    TEST_ASSERT_EQ(cpu_plan_engines(h, n, 2, 6, cpus), 0, "2 engines x 6");
    int n0 = 0;
    for (int i = 0; i < 6; i++) n0 += h[cpus[i]].node == 0;
    TEST_ASSERT_EQ(n0, 6, "a node with room is used whole");
    /* 3 engines of 5 on 2 nodes of 8: engine 0 takes 5 of node 0, which
     * leaves 3 there; engine 1 must take node 1 whole rather than node
     * 0's last 3 plus 2 of node 1. */
    TEST_ASSERT_EQ(cpu_plan_engines(h, n, 3, 5, cpus), 0, "3 engines x 5 on 2 nodes of 8");
    int e1 = 1;
    for (int i = 0; i < 5; i++) e1 = e1 && h[cpus[5 + i]].node == 1;
    TEST_ASSERT(e1, "engine 1 on one node (node 1), not split over the rest of node 0");
}

/* A mask that holds only the second siblings (taskset -c 1,3,5,...): each
 * core is still a core, through the sibling the process may use. */
static void test_odd_siblings(void) {
    CpuPlanCpu h[32], odd[16];
    int n = make_host(h, 8, 2, 1), m = 0, cpus[8];
    for (int i = 0; i < n; i++)
        if (h[i].cpu != h[i].core) odd[m++] = h[i];
    TEST_ASSERT_EQ(cpu_plan_engines(odd, m, 2, 4, cpus), 0,
                   "2 engines x 4 on the second siblings of 8 cores");
    int ok = 1;
    for (int i = 0; i < 8; i++) ok &= cpus[i] == 8 + i;
    TEST_ASSERT(ok, "each engine on usable CPUs, one per core");
    TEST_ASSERT_EQ(cpu_plan_count_cores(odd, m), 8, "8 cores counted, not 0");
    /* CPUs 1, 2, 3 of a 4-core host numbered 0-3 then 4-7: cores 1, 2, 3. */
    CpuPlanCpu three[3] = { { 1, 1, 0, 0 }, { 2, 2, 0, 0 }, { 5, 1, 0, 0 } };
    TEST_ASSERT_EQ(cpu_plan_count_cores(three, 3), 2, "two siblings of one core count once");
}

static void test_hybrid(void) {
    /* 4 E-cores (class 1) listed first, then 4 P-cores (class 0). */
    CpuPlanCpu h[8];
    for (int i = 0; i < 8; i++) h[i] = (CpuPlanCpu){ i, i, 0, i < 4 ? 1 : 0 };
    int cpus[4];
    TEST_ASSERT_EQ(cpu_plan_engines(h, 8, 2, 2, cpus), 0, "2 engines x 2 on 8 cores");
    TEST_ASSERT(cpus[0] == 4 && cpus[1] == 5 && cpus[2] == 6 && cpus[3] == 7,
                "the P-cores first");
}

static void test_topology(void) {
    CpuPlanCpu *h = NULL;
    int n = cpu_plan_topology(&h);
#if defined(__APPLE__)
    /* xtc_topology has nothing on macOS: the count is the system's own. */
    TEST_ASSERT(n < 1 && h == NULL, "no topology on macOS");
    TEST_ASSERT(tn_cpu_physical_cores() > 0, "at least one physical core");
#else
    TEST_ASSERT(n > 0 && h != NULL, "this host's topology");
    int one = cpu_plan_count_cores(h, n);
    TEST_ASSERT(one > 0, "at least one physical core");
    TEST_ASSERT_EQ(tn_cpu_physical_cores(), one, "tn_cpu_physical_cores counts those cores");
#endif
    TEST_ASSERT(tn_cpu_physical_cores() <= xtc_ncpus(), "no more cores than usable CPUs");
    /* The machine's cores: never fewer than this process's (under a CPU
     * mask, more). Run under taskset to see them differ. */
    TEST_ASSERT(tn_cpu_host_cores() >= tn_cpu_physical_cores(),
                "the machine has at least the cores this process may use");
    char model[128];
    tn_cpu_model_name(model, sizeof(model));
    FILE *f = fopen("/proc/cpuinfo", "r");
    int has = 0;
    char line[256];
    while (f && fgets(line, sizeof(line), f)) has |= strncmp(line, "model name", 10) == 0;
    if (f) fclose(f);
    TEST_ASSERT(has ? model[0] != '\0' : model[0] == '\0', "the model name where /proc has one");
    free(h);
}

/* A cached sweep's best runs as it was found while the process may use
 * that many CPUs, SMT siblings included (a 16-vCPU c7i's best is 15
 * threads on 8 cores), and is capped at the CPUs it may use under a mask:
 * capping at physical cores ran an unmasked c7i 15-17% slower. A sweep
 * made in a smaller cpuset than the process now has gives no count. */
static void test_calibration_threads(void) {
    TnCalibrationResult r;
    memset(&r, 0, sizeof(r));
    r.valid = 1;
    r.sweep_cpus = xtc_ncpus();
    r.best_threads = xtc_ncpus();
    TEST_ASSERT_EQ(tn_calibration_threads(&r), xtc_ncpus(), "a best of every usable CPU is kept");
    r.best_threads = xtc_ncpus() + 8;
    TEST_ASSERT_EQ(tn_calibration_threads(&r), xtc_ncpus(), "capped at the usable CPUs");
    r.sweep_cpus = xtc_ncpus() + 8;
    TEST_ASSERT_EQ(tn_calibration_threads(&r), xtc_ncpus(), "a wider sweep is capped too");
    r.sweep_cpus = xtc_ncpus() - 1;
    r.best_threads = r.sweep_cpus > 0 ? r.sweep_cpus : 1;
    TEST_ASSERT_EQ(tn_calibration_threads(&r), 0, "a sweep over fewer CPUs gives no count");
    r.sweep_cpus = xtc_ncpus();
    r.valid = 0;
    TEST_ASSERT_EQ(tn_calibration_threads(&r), 0, "no thread count from an invalid calibration");
}

/* Each pool participant's view of its own CPUs: the only CPU xtc_topology
 * lists for it (its affinity mask), or -1 when it may run on several.
 * Linux only, as test_pool_pinned. */
#if defined(__linux__)
typedef struct { atomic_int cpu[8]; } SeenCpus;

static void see_cpu(void *arg, int thread_id, int start, int end) {
    (void)start; (void)end;
    xtc_topology_cpu_t t[2] = { XTC_TOPOLOGY_CPU_INIT, XTC_TOPOLOGY_CPU_INIT };
    int n = xtc_topology(t, 2);
    if (thread_id < 8) atomic_store(&((SeenCpus *)arg)->cpu[thread_id], n == 1 ? t[0].cpu : -1);
}
#endif

/* threadpool_create_ex puts pool thread i (worker i, the task's thread_id)
 * on cpus[i - 1], as 2-11's engines' pools are: each pool thread reports
 * the one CPU it was given. Linux only
 * (xtc_topology lists the thread's mask there; elsewhere every CPU). */
static void test_pool_pinned(void) {
#if defined(__linux__)
    CpuPlanCpu *h = NULL;
    int n = cpu_plan_topology(&h);
    if (n < 3) {
        printf("  (fewer than 3 usable CPUs) pool pinning skipped\n");
        free(h);
        return;
    }
    int cpus[2] = { h[n - 1].cpu, h[n - 2].cpu };   /* two pool threads, the last CPUs */
    free(h);
    ThreadPool *tp = threadpool_create_ex(3, cpus);
    TEST_ASSERT(tp != NULL, "a pool of 3, its 2 threads pinned");
    SeenCpus seen;
    for (int i = 0; i < 8; i++) atomic_init(&seen.cpu[i], -2);
    /* One item per participant per round, until both pool threads took one. */
    for (int round = 0; tp && round < 200; round++) {
        threadpool_dispatch_chunked(tp, see_cpu, &seen, 3, 1);
        if (atomic_load(&seen.cpu[1]) != -2 && atomic_load(&seen.cpu[2]) != -2) break;
    }
    int a = atomic_load(&seen.cpu[1]), b = atomic_load(&seen.cpu[2]);
    TEST_ASSERT(a == cpus[0] && b == cpus[1], "pool thread i runs on cpus[i - 1] alone");
    threadpool_destroy(tp);
#endif
}

int main(void) {
    RUN_TEST(test_one_socket_smt);
    RUN_TEST(test_two_nodes);
    RUN_TEST(test_odd_siblings);
    RUN_TEST(test_hybrid);
    RUN_TEST(test_topology);
    RUN_TEST(test_calibration_threads);
    RUN_TEST(test_pool_pinned);
    TEST_SUMMARY();
}
