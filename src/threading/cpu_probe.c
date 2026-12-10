#include "threading/cpu_probe.h"
#include "threading/cpu_plan.h"
#include "math/cpu_features.h"
#include "core/platform.h"
#include <string.h>
#include <stdlib.h>

#if TN_POSIX
#include <unistd.h>
#include <stdio.h>
#endif

#if TN_WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#endif

int tn_threads_for_x86_avx2(int logical, int physical) {
    int threads = physical == logical ? logical : logical / 2;
    return threads < 1 ? 1 : threads;
}

int tn_get_optimal_thread_count(void) {
    int logical = 1;

#if TN_POSIX
    long n = sysconf(_SC_NPROCESSORS_ONLN);
    if (n > 0) logical = (int)n;
#elif TN_WIN32
    SYSTEM_INFO si;
    GetSystemInfo(&si);
    logical = (int)si.dwNumberOfProcessors;
#endif

#if TN_POSIX && TN_ARCH_X86
    /* 2026-10-18: runtime CPUID check instead of compile-time TN_HAS_AVX512,
     * so the portable dist binary (baseline-ISA TU) applies the same rule on
     * AVX-512 hosts as a -march=native build. */
    if (tn_cpu_features_detect()->avx512f) {
    /*
     * On AVX-512 VNNI capable x86 CPUs, hyperthreading causes severe
     * performance degradation due to contention on the shared AVX-512
     * execution port and L2 cache pressure.
     *
     * Empirical IPC sweep (Addendum M, 2026-03-17, i5-11300H, VNNI):
     *   T=4 (physical only): 19.48 tok/s, IPC 1.28  ← optimal
     *   T=5 (1 HT pair):     16.92 tok/s, IPC n/a   ← dip (scheduler asymmetry)
     *   T=6 (2 HT pairs):    19.05 tok/s, IPC 0.92  ← 2.3% slower, 40% more cycles
     *   T=7 (3 HT pairs):    19.44 tok/s, IPC n/a   ← high variance ±0.80
     *   T=8 (4 HT pairs):     2.61 tok/s, IPC n/a   ← HT cliff (port contention)
     *
     * Prior (Addendum E, AVX-512F scalar dispatch): T=6 was optimal because lower
     * per-core FLOP rate meant HT siblings provided a net gain. With VNNI dispatch,
     * each physical core's memory bandwidth demand saturates the L2/L3 at T=4.
     * HT siblings (T=6+) introduce cache-line contention and drop IPC from 1.28
     * to 0.92 — burning 40% more CPU cycles for <1% wall-clock difference.
     *
     * Optimal = physical cores only (= 4 on a 4-core HT CPU).
     *
     * Safety cap: never exceed logical - 2, leaving at least 2 logical
     * CPUs free for the OS and background tasks.
     */
    int physical = tn_cpu_physical_cores();
    if (physical <= 0) {
        /* Fallback: half of logical cores */
        int threads = logical / 2;
        if (threads < 1) threads = 1;
        return threads;
    }
    int optimal = physical;   /* physical cores only — VNNI saturates at T=4 */

    /*
     * Safety cap: leave headroom for OS and background tasks.
     *
     * On HT systems (logical > physical): cap at logical - 2 to leave 2
     * logical CPUs free.  Example: 4-core/8-thread → cap=6 → optimal=4.
     *
     * On non-HT systems (logical == physical): use all physical cores.
     * The old cap of logical-2 was wrong here — on a 4-core/4-thread
     * system it returned 2, halving throughput.  There are no HT siblings
     * to contend with, so every core should run a worker.
     */
    if (logical > physical) {
        int cap = logical - 2;
        if (cap < 1) cap = 1;
        if (optimal > cap) optimal = cap;
    }
    if (optimal < 1) optimal = 1;
    return optimal;
    }
    return tn_threads_for_x86_avx2(logical, tn_cpu_physical_cores());

#elif TN_HAS_NEON
    /*
     * ARM (Apple Silicon, Cortex-A): no AVX-512 throttle cliff.
     * Use all logical cores — the OS scheduler handles heterogeneous
     * big.LITTLE clusters correctly for compute-bound workloads.
     */
    return logical;

#elif TN_ARCH_X86
    /* Windows x86 (AVX-512 or not) takes the rule above. */
    return tn_threads_for_x86_avx2(logical, tn_cpu_physical_cores());

#else
    /*
     * Unknown architecture: half of logical cores is a safe heuristic for
     * SMT systems.
     */
    int threads = logical / 2;
    if (threads < 1) threads = 1;
    return threads;
#endif
}
