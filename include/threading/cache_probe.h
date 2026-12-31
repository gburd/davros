#ifndef TN_CACHE_PROBE_H
#define TN_CACHE_PROBE_H

/*
 * cache_probe.h — Phase 27.1: CPU cache geometry.
 *
 * Sources, in order: Linux sysfs (/sys/devices/system/cpu/cpu<N>/cache/index*),
 * x86 CPUID leaf 4, or AMD's 0x8000001D (deterministic cache parameters), then
 * documented fallbacks (L1d 32 KiB, L2 1 MiB, L3 0 = unknown, line 64 B). Each level
 * is the largest any usable CPU reports: a hybrid CPU's P- and E-cores
 * have different L2s, some AMD core complexes different L3s, and the answer
 * must not depend on the core the process started on (the calibration cache
 * is keyed by it). On AMD, and on Intel's hybrid parts (CPUID's hybrid
 * flag), the leaf is read on each CPU in turn, at most
 * CACHE_PROBE_CPU_TIMEOUT_MS per CPU: a CPU that never runs the probe is
 * logged and the CPUs read before it stand.  Elsewhere the leaf is read
 * once, on the calling CPU. Results are probed once and cached. Used to
 * size cache-blocked kernels (tiled attention) and reported by GET
 * /v1/config.
 */

typedef struct {
    int l1d_bytes;
    int l2_bytes;
    long long l3_bytes;  /* can exceed 2 GiB-ish on big server parts; 0 = unknown */
    int line_bytes;
    int source;          /* 0 = fallback, 1 = sysfs, 2 = cpuid, 3 = windows */
} CacheInfo;

#define CACHE_PROBE_FALLBACK_L1D  (32 * 1024)
#define CACHE_PROBE_FALLBACK_L2   (1024 * 1024)
#define CACHE_PROBE_FALLBACK_LINE 64
#define CACHE_PROBE_CPU_TIMEOUT_MS 200   /* per CPU of the hybrid walk */

/* Probed once (thread-safe after the first call returns). */
const CacheInfo *tn_cache_info(void);

/* Parses a sysfs size string ("48K", "2048K", "260M", "64") into bytes; -1 on error. */
long long tn_cache_parse_size(const char *s);

/* Number of rows of `row_bytes` that fit in `fraction` of L1d (>= 1).
 * fraction <= 0 means 0.5 (leave room for the query/accumulators). */
int tn_cache_rows_fitting_l1(int row_bytes, double fraction);

/* Takes, level by level, the larger of acc's and one's sizes (and one's
 * line size when it has one). */
void tn_cache_merge_max(CacheInfo *acc, const CacheInfo *one);

/* The sysfs probe over every cpu<N> under cpu_root
 * ("/sys/devices/system/cpu"), merged with tn_cache_merge_max into ci.
 * Returns 1 when some CPU reported an L1d. For tests: a directory laid
 * out as sysfs. */
int tn_cache_probe_sysfs(const char *cpu_root, CacheInfo *ci);

/* The CPUID probe into ci (x86; returns 0 elsewhere): with every_cpu, the
 * cache leaf on each usable CPU, CACHE_PROBE_CPU_TIMEOUT_MS at most per CPU;
 * otherwise on the calling CPU.  Returns 1 when ci has an L1d.  For tests:
 * the davros.cache_probe.cpu injection point runs before each pin. */
int tn_cache_probe_cpuid(CacheInfo *ci, int every_cpu);

/* "sysfs" | "cpuid" | "fallback" */
const char *tn_cache_source_name(int source);

#endif /* TN_CACHE_PROBE_H */
