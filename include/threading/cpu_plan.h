#ifndef DAVROS_THREADING_CPU_PLAN_H
#define DAVROS_THREADING_CPU_PLAN_H

/*
 * threading/cpu_plan: which CPUs each of --engines N engines' threads run
 * on (ROADMAP 2.11), from libxtc's xtc_topology.
 *
 * Each engine gets its own physical cores: one logical CPU per core (the
 * lowest of its SMT siblings), cores of the fastest perf class first, and
 * engine k's cores taken from one NUMA node while that node has enough, so
 * on a host with N nodes and N engines each engine stays on its node.
 * Its device thread runs on the first CPU of the set (it dispatches the
 * SIMD pool and works as the pool's last participant); the pool's other
 * threads take the rest, one each.
 */

/* What cpu_plan_topology reads of one logical CPU (xtc_topo_cpu_t's
 * fields), so the planner can be tested on a made-up host. */
typedef struct {
    int cpu, core, node, perf_class;
} CpuPlanCpu;

/* Fills cpus[e * per + i] (i < per) with engine e's CPUs for n_eng
 * engines of `per` threads each, from the host's n CPUs. Returns 0, or -1
 * when the host has fewer than n_eng * per physical cores (then nothing is
 * planned: pinning two threads to one core helps no one). */
int cpu_plan_engines(const CpuPlanCpu *host, int n, int n_eng, int per, int *cpus);

/* The calling process's usable CPUs (xtc_topology) into a malloc'd
 * array (*out, free it); returns the count, or -1 where the platform has
 * no topology (macOS) or memory ran out. */
int cpu_plan_topology(CpuPlanCpu **out);

#endif /* DAVROS_THREADING_CPU_PLAN_H */
