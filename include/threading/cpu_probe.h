#ifndef TN_CPU_PROBE_H
#define TN_CPU_PROBE_H

/**
 * CPU topology probing for optimal thread count.
 *
 * Returns the default number of threads for parallel work (--threads and a
 * calibration cache override it): on x86 with AVX-512 (Linux and the BSDs)
 * the physical cores, capped at logical - 2 on SMT hosts; on other x86
 * tn_threads_for_x86_avx2(); on ARM every logical CPU; elsewhere half.
 */
int tn_get_optimal_thread_count(void);

/*
 * tn_threads_for_x86_avx2 — the default thread count on x86 without
 * AVX-512 (and on Windows x86), from the usable logical CPUs and their
 * physical cores (tn_cpu_physical_cores, from xtc_topology). With SMT, half
 * of the logical CPUs (one per core on a 2-way SMT host); without SMT
 * (logical == physical, as on a hybrid client chip such as the Core Ultra 7
 * 258V: 4 P-cores and 4 LP-E cores, no SMT), every core. At least 1.
 */
int tn_threads_for_x86_avx2(int logical, int physical);

#endif /* TN_CPU_PROBE_H */
