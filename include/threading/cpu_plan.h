#ifndef DAVROS_THREADING_CPU_PLAN_H
#define DAVROS_THREADING_CPU_PLAN_H

#include <stddef.h>

/*
 * threading/cpu_plan: which CPUs each of --engines N engines' threads run
 * on (ROADMAP 2.11), from libxtc's xtc_topology.
 *
 * Each engine gets its own physical cores: one logical CPU per core (the
 * lowest of its siblings the process may use), cores of the fastest perf
 * class first, and engine k's cores taken from one NUMA node while that
 * node has enough, so on a host with N nodes and N engines each engine
 * stays on its node.
 * Its device thread runs on the first CPU of the set (it dispatches the
 * SIMD pool and works as the pool's last participant); the pool's other
 * threads take the rest, one each.
 */

/* What cpu_plan_topology reads of one logical CPU (xtc_topology_cpu_t's
 * fields), so the planner can be tested on a made-up host. */
typedef struct {
    int cpu, core, node, perf_class;
} CpuPlanCpu;

/* Fills cpus[e * per + i] (i < per) with engine e's CPUs for n_eng
 * engines of `per` threads each, from the host's n CPUs. Returns 0, or -1
 * when the host has fewer than n_eng * per physical cores (then nothing is
 * planned: pinning two threads to one core helps no one). */
int cpu_plan_engines(const CpuPlanCpu *host, int n, int n_eng, int per, int *cpus);

/* The distinct physical cores among host's n CPUs (a CPU whose core is
 * unknown, -1, counts as its own). */
int cpu_plan_count_cores(const CpuPlanCpu *host, int n);

/* The calling process's usable CPUs (xtc_topology) into a malloc'd
 * array (*out, free it); returns the count, or -1 where the platform has
 * no topology (macOS) or memory ran out. */
int cpu_plan_topology(CpuPlanCpu **out);

/* The one topology answer the rest of davros asks (ROADMAP 4.1, replacing
 * five /proc/cpuinfo parsers): the physical cores among the usable CPUs
 * (xtc_topology: the distinct cores they belong to), or, where
 * the platform has no topology, hw.physicalcpu on macOS and half the
 * online CPUs elsewhere; at least 1. Computed once and cached. */
int tn_cpu_physical_cores(void);

/* The machine's physical cores, whatever CPUs the process may use: what
 * describes the hardware (the calibration cache's fingerprint), where
 * tn_cpu_physical_cores is what this process can run on. Linux: the
 * distinct cores of every online CPU (sysfs core_cpus_list); FreeBSD:
 * kern.smp.cores; elsewhere tn_cpu_physical_cores' answer (illumos's
 * processor set is not counted: the cache then follows the set). At least
 * 1. Cached. */
int tn_cpu_host_cores(void);

/* The CPU's model name ("Intel(R) Xeon(R) Platinum 8488C"): /proc/cpuinfo's
 * first "model name" line, "" where there is none (other platforms, ARM
 * Linux). Into buf (always NUL-terminated if n > 0). The calibration and
 * bandwidth caches key by it. */
void tn_cpu_model_name(char *buf, size_t n);

#endif /* DAVROS_THREADING_CPU_PLAN_H */
