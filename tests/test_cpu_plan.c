/*
 * tests/test_cpu_plan.c: threading/cpu_plan (ROADMAP 2.11), which CPUs
 * each of --engines N engines' threads run on, on made-up hosts: one CPU
 * per physical core, the fastest cores first, one NUMA node per engine
 * while a node has room, and no plan when there are too few cores.
 */
#include "test_harness.h"
#include "threading/cpu_plan.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xtc.h>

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
    TEST_ASSERT(n > 0 && h != NULL, "this host's topology");
    int one = 0;
    for (int i = 0; h && i < n; i++) one += h[i].core == h[i].cpu || h[i].core < 0;
    TEST_ASSERT(one > 0, "at least one physical core");
    TEST_ASSERT_EQ(tn_cpu_physical_cores(), one, "tn_cpu_physical_cores counts those cores");
    TEST_ASSERT(tn_cpu_physical_cores() <= xtc_ncpus(), "no more cores than usable CPUs");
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

int main(void) {
    RUN_TEST(test_one_socket_smt);
    RUN_TEST(test_two_nodes);
    RUN_TEST(test_hybrid);
    RUN_TEST(test_topology);
    TEST_SUMMARY();
}
