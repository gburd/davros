#include "kv_cache/kv_strategy.h"
#include "memory/file_backed.h"
#include "memory/mapped_file.h"
#include "kv_cache/kv_quant_ops.h"
#include "core/platform.h"
#include "core/config.h"
#include "speculative/spec_scratch.h"
#include "transformer/qwen4_qsa.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if TN_POSIX
#include <unistd.h>
#endif
#if defined(__FreeBSD__)
#include <sys/types.h>
#include <sys/sysctl.h>
#endif
#if defined(__sun)
#include <kstat.h>
#endif
#if defined(__APPLE__)
#include <mach/mach.h>
#endif

#if TN_WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#define PSAPI_VERSION 2   /* GetProcessMemoryInfo from kernel32 */
#include <windows.h>
#include <psapi.h>
#endif
#include <stdatomic.h>

/* Whether tn_get_free_ram() goes on counting a mapped file's pages as free
 * once the process has read them. Linux's MemAvailable and a cgroup's room
 * count all file pages reclaimable (2026-12-06: Gemma 4 31B's mapped rows,
 * 11 GB resident, sat inside an 11.8 GB MemAvailable), and FreeBSD's count
 * holds them on the inactive queue (2026-12-27, UFS and ZFS: a 6144 MiB
 * mapping read in whole took 223 and 273 MiB off it). Windows's available
 * count and illumos's _SC_AVPHYS_PAGES fall by the file as it is read (4098
 * of 4096 MiB, 3080 of 3072), so once mapped_file_read_in() has run they
 * need no term, and before it the term is what it will take
 * (pending_mapped). shortcut: macOS's count has not been measured with a
 * model mapped, measure it before turning either rule on there. */
#if defined(__linux__) || defined(__FreeBSD__)
#define KV_FREE_COUNTS_MAPPED 1
#else
#define KV_FREE_COUNTS_MAPPED 0
#endif

/*
 * RAM threshold constants — calibrated for MemAvailable (not MemFree).
 *
 * MemAvailable on a loaded 16 GB desktop is typically 6–12 GB.
 * MemFree on the same machine is typically 0.3–1 GB.
 *
 * K-3 threshold correction (Phase 16-S.6):
 *   The original GB_12 threshold (12 GB) was too high for 16 GB systems where
 *   MemAvailable is typically 7–9 GB after the OS + model load.  This caused
 *   a 16 GB machine with 8 GB available to fall into KV_SLIDING_I4 instead of
 *   the superior KV_SLIDING_I8 or KV_QUANT_I8, losing context window quality.
 *
 *   New thresholds (calibrated for MemAvailable, all system sizes):
 *   > 32 GB avail  →  KV_FULL_F32   (server / workstation: ~600 MB KV @ 4096 ctx)
 *   >  8 GB avail  →  KV_QUANT_I8   (≥16 GB desktop after load: full ctx, int8)
 *   >  5 GB avail  →  KV_SLIDING_I8 (8–16 GB desktop: sliding 1024, int8)
 *   >  2 GB avail  →  KV_SLIDING_I4 (4–8 GB: sliding 1024, int4)
 *   <= 2 GB avail  →  KV_SLIDING_I4 (minimal: 512 ctx)
 *
 * THROUGHPUT NOTE: KV_SLIDING_I4 is preferred over I8 on bandwidth-limited hardware.
 * On a bandwidth-constrained laptop (i5-11300H, 13.6 GB/s DRAM), I8 @ 1024 ctx
 * costs ~1–2 tok/s vs I4 @ same ctx.  Only use I8 when you have the bandwidth.
 *
 * KV cache allocation = n_layers * n_kv_heads * max_seq_len * head_dim * sizeof(float).
 * For BitNet b1.58-2B-4T: 24 * 8 * max_seq * 128 * 2 bytes (×2 for K+V).
 *   @ 4096 ctx: ~504 MB — exceeds L3, causes page-fault overhead at startup
 *   @ 1024 ctx: ~126 MB — 4× less startup cost and 4× less attention bandwidth
 *
 * Performance cliff: full QUANT_I8 @ 4096 context drops from ~15 tok/s to ~2.4 tok/s
 * on a 16 GB laptop (i5-11300H) due to calloc touching all pages at init.
 */
#define GB_32 ((tn_i64)32 * 1024 * 1024 * 1024)
#define GB_8  ((tn_i64) 8 * 1024 * 1024 * 1024)   /* K-3: was GB_12 (too high for 16 GB) */
#define GB_5  ((tn_i64) 5 * 1024 * 1024 * 1024)   /* K-3: was GB_10 */
#define GB_2  ((tn_i64) 2 * 1024 * 1024 * 1024)

/* Default sliding window sizes */
#define SW_WINDOW_LARGE 1024
#define SW_WINDOW_SMALL 512

#if defined(__linux__)
/* One "<key> <value>" of a cgroup's memory.stat, or -1. */
static long long memory_stat(const char *dir, const char *key) {
  char path[640], line[128];
  snprintf(path, sizeof(path), "%s/memory.stat", dir);
  FILE *f = fopen(path, "r");
  if (!f) return -1;
  long long v = -1;
  size_t n = strlen(key);
  while (v < 0 && fgets(line, sizeof(line), f))
    if (strncmp(line, key, n) == 0 && line[n] == ' ') v = atoll(line + n + 1);
  fclose(f);
  return v;
}

/* One number from a cgroup file, or -1 ("max", missing). */
static long long cgroup_num(const char *dir, const char *file) {
  char path[640], buf[64];
  snprintf(path, sizeof(path), "%s/%s", dir, file);
  FILE *f = fopen(path, "r");
  if (!f) return -1;
  long long v = -1;
  if (fgets(buf, sizeof(buf), f) && strncmp(buf, "max", 3) != 0) v = atoll(buf);
  fclose(f);
  return v;
}

/* The room the process's cgroup v2 ancestry leaves: the least, over its
 * cgroup and every parent with a memory.max, of max - current + the
 * cgroup's reclaimable page cache (memory.stat file - shmem; shmem, which
 * holds an integrated GPU's buffers, is not reclaimable), so a cached model
 * file counts as free, as in MemAvailable. -1 when no cgroup has a limit.
 * A server in a container or a systemd scope with MemoryMax= is killed at
 * that limit long before the host's MemAvailable runs out (2026-11-25:
 * --placement auto in a 16 GB scope on a 62 GB host). */
static tn_i64 cgroup_room(void) {
  char line[512];
  const char *rel = NULL;
  FILE *f = fopen("/proc/self/cgroup", "r");
  if (!f) return -1;
  while (!rel && fgets(line, sizeof(line), f))
    if (strncmp(line, "0::", 3) == 0) {
      line[strcspn(line, "\n")] = '\0';
      rel = line + 3;
    }
  fclose(f);
  return rel && rel[0] ? tn_cgroup_mem_room("/sys/fs/cgroup", rel) : -1;
}
#endif

tn_i64 tn_cgroup_mem_room(const char *root, const char *rel) {
#if defined(__linux__)
  tn_i64 room = -1;
  char dir[600];
  snprintf(dir, sizeof(dir), "%s%s", root, strcmp(rel, "/") == 0 ? "" : rel);
  size_t root_len = strlen(root);
  for (;;) {
    long long max = cgroup_num(dir, "memory.max"), cur = cgroup_num(dir, "memory.current");
    if (max > 0 && cur >= 0) {
      long long file = memory_stat(dir, "file"), shmem = memory_stat(dir, "shmem");
      long long cache = file > 0 ? file - (shmem > 0 ? shmem : 0) : 0;
      long long r = max - cur + (cache > 0 ? cache : 0);
      if (r < 0) r = 0;
      if (r > max) r = max;
      if (room < 0 || r < room) room = (tn_i64)r;
    }
    char *slash = strrchr(dir, '/');
    if (strlen(dir) <= root_len || !slash || slash < dir + root_len) break;
    *slash = '\0';
  }
  return room;
#else
  (void)root;
  (void)rel;
  return -1;
#endif
}

#if TN_WIN32
/* The system's commit is every process's, unlike a job's limit: what
 * davros leaves of it for the others. A server that took it to within 502
 * MiB had another process's 1 GiB refused (2026-12-30, Windows Server 2022,
 * no job, 6 of 6). Fixed by the host's commit limit and not a share of
 * what is left, which each model loaded later would cut further. */
#define KV_WIN_SYSTEM_KEEP ((unsigned long long)2 << 30)

/* The commit Windows still lets the process take: every allocation there
 * is charged against a commit limit at the call, touched or not, and fails
 * past it, whatever memory is available. The least of the system's
 * (ullAvailPageFile, which no job's limit moves), a job object's
 * per-process limit less this process's private bytes, and its job-wide
 * limit less what the job has committed: each was the largest commit that
 * succeeded, to 1 part in 513 (the page tables), on Windows Server 2022
 * (2026-12-29). From a job nested in another the query answers for the
 * inner job alone, so an outer job's limit is not seen (measured the same
 * day). The system's is taken less KV_WIN_SYSTEM_KEEP, or a sixteenth of
 * the commit limit where that is less. -1 when the system's figure cannot
 * be read, and 1 when nothing is left: callers read 0 as an unknown count
 * or as no limit. */
static tn_i64 win_commit_left(void) {
  MEMORYSTATUSEX ms;
  PROCESS_MEMORY_COUNTERS_EX pc;
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION li;
  JOBOBJECT_LIMIT_VIOLATION_INFORMATION vi;
  ms.dwLength = sizeof(ms);
  if (!GlobalMemoryStatusEx(&ms)) return -1;
  /* Unsigned: "no limit" is a limit of SIZE_MAX (2026-12-30: a negative one
   * in a tn_i64, which left a 512-token KV pool). */
  unsigned long long keep = ms.ullTotalPageFile / 16;
  if (keep > KV_WIN_SYSTEM_KEEP) keep = KV_WIN_SYSTEM_KEEP;
  unsigned long long room = ms.ullAvailPageFile > keep ? ms.ullAvailPageFile - keep : 0;
  if (QueryInformationJobObject(NULL, JobObjectExtendedLimitInformation, &li, sizeof(li), NULL)) {
    const DWORD flags = li.BasicLimitInformation.LimitFlags;
    if ((flags & JOB_OBJECT_LIMIT_PROCESS_MEMORY) &&
        GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&pc, sizeof(pc))) {
      const SIZE_T lim = li.ProcessMemoryLimit;
      const SIZE_T left = lim > pc.PrivateUsage ? lim - pc.PrivateUsage : 0;
      if (left < room) room = left;
    }
    if ((flags & JOB_OBJECT_LIMIT_JOB_MEMORY) &&
        QueryInformationJobObject(NULL, JobObjectLimitViolationInformation, &vi, sizeof(vi),
                                  NULL)) {
      const SIZE_T lim = li.JobMemoryLimit;
      const SIZE_T left = lim > vi.JobMemory ? lim - (SIZE_T)vi.JobMemory : 0;
      if (left < room) room = left;
    }
  }
  return room > 0 ? (tn_i64)room : 1;
}
#endif

tn_i64 tn_get_free_ram(void) {
#if defined(__linux__)
  tn_i64 avail = tn_get_host_free_ram();
  tn_i64 room = cgroup_room();
  return room >= 0 && (avail < 0 || room < avail) ? room : avail;
#elif TN_WIN32
  /* Available memory the process cannot commit is not its to take: a
   * --parallel 4 server on Qwen2.5-7B Q8_0 in a job with a 12300 MiB limit
   * and 27598 MiB available sized a 16558 MiB pool, could not allocate it,
   * and ran one request at a time (2026-12-29). */
  tn_i64 avail = tn_get_host_free_ram();
  tn_i64 left = win_commit_left();
  return left >= 0 && (avail < 0 || left < avail) ? left : avail;
#else
  return tn_get_host_free_ram();
#endif
}

tn_i64 tn_get_mappable_ram(void) {
#if TN_WIN32
  return tn_get_host_free_ram();   /* a mapped file takes no commit */
#else
  return tn_get_free_ram();
#endif
}

/* The available memory past the commit left (Windows): what
 * tn_get_free_ram() leaves out of tn_get_host_free_ram(). 0 where the
 * commit does not bound the count, off Windows, and for a count a test
 * made up (DAVROS_TEST_FREE_RAM). DAVROS_TEST_COMMIT_GAP (bytes) stands in
 * for the host's in tests. */
static tn_i64 commit_gap(void) {
  const char *fake = getenv("DAVROS_TEST_COMMIT_GAP");
  if (fake && *fake) return (tn_i64)atoll(fake);
#if TN_WIN32
  const tn_i64 left = getenv("DAVROS_TEST_FREE_RAM") ? -1 : win_commit_left();
  const tn_i64 avail = left >= 0 ? tn_get_host_free_ram() : -1;
  if (avail > left) return avail - left;
#endif
  return 0;
}

tn_i64 tn_get_host_free_ram(void) {
#if TN_POSIX
  /*
   * Use MemAvailable from /proc/meminfo, not _SC_AVPHYS_PAGES.
   *
   * _SC_AVPHYS_PAGES returns MemFree — only pages with no current owner.
   * On a typical Linux system with 16 GB RAM and active page cache, MemFree
   * may read 400–700 MB while MemAvailable (what the kernel will actually
   * hand to a new allocation, including reclaimable buffers/cache) reads
   * 7–14 GB. Using MemFree causes the KV strategy selector to pick I4
   * Sliding Window on systems that have ample RAM, collapsing throughput
   * from ~15 tok/s to ~1.8 tok/s.
   *
   * MemAvailable was added in Linux 3.14 (2014) and is always present on
   * any kernel we care about. Fall back to _SC_AVPHYS_PAGES only if the
   * parse fails.
   */
  FILE *f = fopen("/proc/meminfo", "r");
  if (f) {
    char line[128];
    while (fgets(line, sizeof(line), f)) {
      long long kb = 0;
      if (sscanf(line, "MemAvailable: %lld kB", &kb) == 1) {
        fclose(f);
        return (tn_i64)kb * 1024LL;
      }
    }
    fclose(f);
  }
#if defined(__FreeBSD__)
  /* FreeBSD has no /proc/meminfo and no _SC_AVPHYS_PAGES, so the fallback
   * below reported all of RAM as free (2026-11-25, FreeBSD 15.1: 8356000
   * pages, 34 GB). Free, inactive and laundry pages are what the kernel
   * hands to a new allocation, as MemAvailable counts. The mapped files'
   * pages that their open made active are in none of the three and are
   * added back (mapped_file_held_bytes): every caller takes the model's
   * mapped bytes off this count as if they were in it. */
  {
    static const char *const names[3] = { "vm.stats.vm.v_free_count", "vm.stats.vm.v_inactive_count",
                                          "vm.stats.vm.v_laundry_count" };
    tn_i64 pages_avail = 0;
    int got = 0;
    for (int i = 0; i < 3; i++) {
      unsigned int v = 0;   /* the vm.stats counters are u_int */
      size_t len = sizeof(v);
      if (sysctlbyname(names[i], &v, &len, NULL, 0) == 0) { pages_avail += (tn_i64)v; got++; }
    }
    long page_size = sysconf(_SC_PAGESIZE);
    if (got > 0 && page_size > 0)
      return pages_avail * (tn_i64)page_size + (tn_i64)mapped_file_held_bytes();
  }
#endif
#if defined(__APPLE__)
  /* macOS has neither /proc/meminfo nor _SC_AVPHYS_PAGES, so the fallback
   * below reported all of RAM as free (2026-11-27, M4: 24576 MiB of 24).
   * Free, inactive and purgeable pages are what vm_stat and Activity
   * Monitor count as available; speculative pages are inside free. */
  {
    vm_statistics64_data_t vs;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    if (host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t)&vs, &n) == KERN_SUCCESS) {
      tn_i64 pages_avail = (tn_i64)vs.free_count + (tn_i64)vs.inactive_count + (tn_i64)vs.purgeable_count;
      long page_size = sysconf(_SC_PAGESIZE);
      if (page_size > 0) return pages_avail * (tn_i64)page_size;
    }
  }
#endif
  /* Fallback: page count * page size. _SC_AVPHYS_PAGES (free pages) is
   * Linux/glibc; elsewhere _SC_PHYS_PAGES is total, not free. */
#if defined(_SC_AVPHYS_PAGES)
  long pages = sysconf(_SC_AVPHYS_PAGES);
#else
  long pages = sysconf(_SC_PHYS_PAGES);
#endif
  long page_size = sysconf(_SC_PAGESIZE);
  if (pages > 0 && page_size > 0) {
    return (tn_i64)pages * (tn_i64)page_size;
  }
  return -1;
#elif TN_WIN32
  MEMORYSTATUSEX ms;
  ms.dwLength = sizeof(ms);
  if (GlobalMemoryStatusEx(&ms)) {
    return (tn_i64)ms.ullAvailPhys;
  }
  return -1;
#else
  return -1;
#endif
}

static KVStrategyOptions g_kv_opts; /* zero = automatic */

/* The file bytes the loaded models read each token from a mapping
 * (kv_strategy_add_mapped). */
static atomic_llong g_w_mapped;

void kv_strategy_add_mapped(tn_i64 bytes) { atomic_fetch_add(&g_w_mapped, bytes); }

tn_i64 kv_strategy_mapped(void) { return atomic_load(&g_w_mapped); }

int kv_strategy_counts_mapped(void) {
  const char *fake = getenv("DAVROS_TEST_COUNTS_MAPPED");   /* 0 or 1, in tests */
  if (fake && *fake) return atoi(fake) != 0;
  return KV_FREE_COUNTS_MAPPED;
}

void kv_strategy_set_options(const KVStrategyOptions *opt) {
  if (opt) g_kv_opts = *opt;
  else memset(&g_kv_opts, 0, sizeof(g_kv_opts));
}

int kv_strategy_kv_type(void) { return g_kv_opts.kv_type; }
const char *kv_strategy_offload_dir(void) { return g_kv_opts.offload_dir; }

/* Bytes one position costs across all layers and KV heads (K + V).
 * Per head_dim row: F32 = 4/element; quantized (--kv-type i8|i4) = data
 * bytes + F32 scales (kvq_row_layout; i4 falls back to i8). Qwen3's
 * QK-norm cache (qwen3moe_key_cache) is F32 whatever --kv-type says. */
static tn_i64 kv_bytes_per_token(const Config *cfg, const MoEConfig *mc, int kv_type) {
  int head_dim = (mc && mc->attn_head_dim > 0) ? mc->attn_head_dim : config_head_dim(cfg);
  tn_i64 row_bytes = (tn_i64)head_dim * (tn_i64)sizeof(float);
  if (kv_type != KV_TYPE_F32 && !(mc && mc->has_qk_norm)) {
    int rb = 0, rs = 0;
    if (kvq_row_layout((KVCacheType)kv_type, head_dim, &rb, &rs) != 0)
      kvq_row_layout(KV_TYPE_I8, head_dim, &rb, &rs);
    row_bytes = (tn_i64)rb + (tn_i64)rs * (tn_i64)sizeof(float);
  }
  /* Absorbed MLA keeps one F32 [latent | k_pe] row per layer (mla_attention.c). */
  if (mc && mc->has_mla && mc->mla_absorbed)
    return (tn_i64)cfg->n_layers * (tn_i64)(mc->kv_lora_rank + mc->qk_rope_head_dim) * 4;
  /* Split MLA: F32 k_nope and v rows, and a rope key per position, which
   * the batch core's pool keeps in one K/V head more (kv_pool_shape_for);
   * a contiguous state's k_rope_cache holds a little less. */
  if (mc && mc->has_mla) {
    tn_i64 hd = head_dim > mc->qk_rope_head_dim ? head_dim : mc->qk_rope_head_dim;
    return (tn_i64)cfg->n_layers * (tn_i64)(cfg->n_kv_heads + 1) * hd * 4 * 2;
  }
  /* Nemotron-H keeps F32 K/V for its attention layers only (nemotron_h.c),
   * and so does Qwen3.5 (q35_run_state_alloc): its linear-attention layers
   * hold a fixed-size state instead. */
  if (mc && mc->is_nemotron_h)
    return (tn_i64)mc->n_attn_layers * (tn_i64)cfg->n_kv_heads * (tn_i64)head_dim * 4 * 2;
  if (mc && mc->has_linear_attn) {
    tn_i64 n_full = 0;
    for (int l = 0; l < cfg->n_layers; l++) n_full += q35_layer_is_full_attn(mc, l);
    return n_full * (tn_i64)cfg->n_kv_heads * (tn_i64)head_dim * 4 * 2 +
           (tn_i64)qwen4_qsa_bytes_per_pos(cfg, mc);
  }
  /* Gemma 4's layers from kv_layers on read an earlier layer's cache. The
   * wide-head cache (has_qk_norm, F32) keeps each layer's own KV heads at
   * its own width (Gemma 4's global layers' fewer heads, its sliding
   * layers' narrower rows), in the contiguous state and the batch core's
   * pool alike; the generic cache n_kv_heads rows of one width a layer. */
  const int kv_layers = cfg->kv_layers > 0 && cfg->kv_layers < cfg->n_layers ? cfg->kv_layers
                                                                             : cfg->n_layers;
  if (mc && mc->has_qk_norm) {
    tn_i64 floats = 0;
    for (int l = 0; l < kv_layers; l++)
      floats += (tn_i64)config_layer_kv_heads(cfg, l) *
                (tn_i64)config_layer_head_dim(cfg, head_dim, mc->attn_head_dim_swa, l);
    return floats * (tn_i64)sizeof(float) * 2;
  }
  return (tn_i64)kv_layers * (tn_i64)(cfg->n_kv_heads > 0 ? cfg->n_kv_heads : cfg->n_heads)
         * row_bytes * 2;
}

tn_i64 kv_strategy_bytes_per_token(const Config *cfg, const MoEConfig *mc) {
  return cfg ? kv_bytes_per_token(cfg, mc, g_kv_opts.kv_type) : 0;
}

#if defined(__linux__)
/* The memory Linux's reclaim keeps free beside a working set: each zone's
 * high watermark, raised by up to watermark_boost_factor / 10000 of it
 * while kswapd rebuilds large pages (mm/page_alloc.c boost_watermark), from
 * /proc/zoneinfo and /proc/sys/vm/watermark_boost_factor. MemAvailable
 * counts it free, but a KV cache that takes it evicts the weights (row
 * 5-177: 213 MiB on a 30.8 GiB c7i). -1 when it cannot be read. */
static tn_i64 reclaim_reserve(void) {
  static atomic_llong cached = -2;
  long long v = atomic_load(&cached);
  if (v != -2) return (tn_i64)v;
  long long boost = 15000;   /* the kernel's default factor */
  FILE *f = fopen("/proc/sys/vm/watermark_boost_factor", "r");
  if (f) {
    if (fscanf(f, "%lld", &boost) != 1) boost = 15000;
    fclose(f);
  }
  f = fopen("/proc/zoneinfo", "r");
  if (!f) {
    atomic_store(&cached, -1);
    return -1;
  }
  v = (long long)kv_reclaim_reserve_read(f, sysconf(_SC_PAGESIZE), boost);
  fclose(f);
  atomic_store(&cached, v);
  return (tn_i64)v;
}
#endif

/* The zones' "high" lines include the boost in force when the file is read
 * (high_wmark_pages() is _watermark[WMARK_HIGH] + watermark_boost), so each
 * zone's "boost" line comes off before the factor scales it: otherwise a
 * host boosted at load counts the boost twice (arnold: 908 MiB, not 483). */
tn_i64 kv_reclaim_reserve_read(FILE *zoneinfo, long page_size, long long boost_factor) {
  if (!zoneinfo || page_size <= 0) return -1;
  long long pages = 0;
  char line[256];
  while (fgets(line, sizeof(line), zoneinfo)) {
    long long x;
    if (sscanf(line, " high %lld", &x) == 1) pages += x;
    else if (sscanf(line, " boost %lld", &x) == 1) pages -= x;
  }
  if (pages < 0) pages = 0;
  return (tn_i64)(pages * (long long)page_size * (10000 + boost_factor) / 10000);
}

/* What a KV cache must leave of Windows's available count for the mapped
 * files to stay in memory. A context that fits the count to the megabyte
 * has the files read from disk again, whole: on a 32 GiB Windows 11 host
 * (2026-12-28, a 7723 MiB model whose pages stood by) a start read 6847 to
 * 7878 MiB back with 0, 64 or 128 MiB left over, 28 to 4248 MiB with 256,
 * and 3 to 132 MiB with 320 to 1024 (a host-wide counter: a 1.7 GiB model
 * with room to spare read up to 126). shortcut: a constant from that one
 * host, twice its marginal step; upgrade when a second host's step is
 * measured or the system figure behind it is found. */
#define KV_WIN_RESERVE ((tn_i64)512 << 20)

/* What a KV cache must leave above FreeBSD's free target. A context sized
 * to leave exactly the target has the load end under it: the process takes
 * page tables, pv entries and its own buffers after the sizer has run, and
 * the count holds a few inactive pages that are not the model's. The page
 * daemon then frees the oldest inactive pages, which are the model's, just
 * ahead of the read-in, and the file is read from disk again, whole. On a
 * 32 GiB FreeBSD 15.2 host (2026-12-28, a 7723 MiB model whose pages were
 * inactive, 12250 and 12950 MiB of room) the least free memory of a start
 * was 49 to 162 MiB under what the sizer had left. With the target alone
 * 5 of 16 starts read 7092 to 7187 MiB again in 59 to 61 s; with 64 MiB
 * over it 3 of 7 read 100 to 378 MiB; with 128, 192 or 256 none of 32
 * read more than 6. shortcut: a constant from that one
 * host and model, twice its first clean step; page tables and pv entries
 * grow with the context and the model (up to 40 MiB there): upgrade to a
 * term in them when a larger host is measured. */
#define KV_BSD_MARGIN ((tn_i64)256 << 20)

#if defined(__sun)
/* illumos's page scanner runs while fewer than lotsfree pages are free
 * (kstat unix:0:system_pages:lotsfree, 1/64 of memory by default), and the
 * count holds those pages. A KV cache that takes them has the scanner and
 * the ARC give memory up while the mapped file is read in (2026-12-28, a
 * 3649 MiB model, 12823 to 12985 MiB free: 71051 and 78826 pages scanned,
 * 373 and 414 MiB off the ARC, and by the page-reclaim count the read-in
 * found 1900 and 2170 MiB of the file still in memory, against 3798 and
 * 3817 with lotsfree left over). 0 when the kstat cannot be read. */
static tn_i64 sun_lotsfree(void) {
  tn_i64 bytes = 0;
  const long pg = sysconf(_SC_PAGESIZE);
  kstat_ctl_t *kc = pg > 0 ? kstat_open() : NULL;
  if (!kc) return 0;
  kstat_t *ks = kstat_lookup(kc, "unix", 0, "system_pages");
  kstat_named_t *kn = ks && kstat_read(kc, ks, NULL) != -1
                          ? (kstat_named_t *)kstat_data_lookup(ks, "lotsfree") : NULL;
  if (kn) bytes = (tn_i64)kn->value.ui64 * (tn_i64)pg;
  (void)kstat_close(kc);
  return bytes;
}
#endif

/* Says on stderr, the first time in a process (*said), that a figure the
 * true room needs cannot be read from `what`, and what the sizer does
 * without it. Such a failure used to be silent: with FreeBSD's free target
 * unread a start read 12950 MiB of its model from disk again in 104 s and
 * nothing said why. */
static void room_unread(atomic_int *said, const char *what, const char *then) {
  if (atomic_exchange(said, 1)) return;
  fprintf(stderr, "Warning: cannot read %s: %s\n", what, then);
}

/* The platform's own read: bytes, 0 where none is measured (macOS), -1
 * when the read fails. */
static tn_i64 reclaim_reserve_host(const char **what) {
#if defined(__linux__)
  *what = "/proc/zoneinfo";
  return reclaim_reserve();
#elif defined(__FreeBSD__)
  /* The page daemon frees inactive pages, a mapped model's among them,
   * while fewer than v_free_target pages are free; the count holds those
   * free pages too. KV_BSD_MARGIN keeps the load off that line. */
  unsigned int pages = 0;
  size_t len = sizeof(pages);
  *what = "vm.stats.vm.v_free_target";
  if (sysctlbyname(*what, &pages, &len, NULL, 0) != 0 || pages == 0) return -1;
  return (tn_i64)pages * (tn_i64)sysconf(_SC_PAGESIZE) + KV_BSD_MARGIN;
#elif TN_WIN32
  *what = "";
  return KV_WIN_RESERVE;
#elif defined(__sun)
  *what = "kstat unix:0:system_pages:lotsfree";
  const tn_i64 lotsfree = sun_lotsfree();
  return lotsfree > 0 ? lotsfree : -1;
#else
  /* macOS: not measured. */
  *what = "";
  return 0;
#endif
}

tn_i64 kv_reclaim_reserve(void) {
  /* DAVROS_TEST_RECLAIM: bytes in the host's place; negative, a read that
   * fails. */
  const char *fake = getenv("DAVROS_TEST_RECLAIM");
  const char *what = "the reclaim reserve";
  const tn_i64 r = fake && *fake ? (tn_i64)atoll(fake) : reclaim_reserve_host(&what);
  if (r >= 0) return r;
  static atomic_int said;
  room_unread(&said, what, "the KV cache is sized without the memory the system keeps free, "
              "and a context that fills the room may have the model read from disk again (a "
              "smaller --ctx-size or --kv-ram-fraction avoids it)");
  return 0;
}

/* Where the free count stops counting a mapped file's pages as they are
 * read (Windows, illumos): the bytes start-up has still to read in, which
 * the count holds until mapped_file_read_in() takes them. Start-up sizes
 * the KV cache before that call, so without this term a context could take
 * the room of the file it is about to read (2026-12-28, Windows, a 7723 MiB
 * model with 17296 MiB available: a 60864-token pool, and start-up read
 * 7218 MiB of the file from disk again). -1 where no such count is measured.
 * DAVROS_TEST_PENDING (bytes) stands in for the platform and the figure in
 * tests. */
static tn_i64 pending_mapped(void) {
  const char *fake = getenv("DAVROS_TEST_PENDING");
  if (fake && *fake) return (tn_i64)atoll(fake);
#if TN_WIN32 || defined(__sun)
  return (tn_i64)mapped_file_pending_bytes();
#else
  return -1;
#endif
}

/* What FreeBSD's count can hold of the mapped weights: its inactive and
 * laundry pages, the bytes the open made active and the count has back
 * (mapped_file_held_bytes), and the bytes of the files still to be read in
 * that were not in memory (the read-in takes those from free pages). A file's
 * ACTIVE pages are in no part of the count, so taking them off it again
 * cuts the context for nothing: after a checksum of the file, or any
 * read(2) of it, a 7723 MiB model in an 11230 MiB room got 11583 and 12804
 * tokens where 32768 fit (2026-12-28). -1: no cap (other platforms; a
 * count a test made up, DAVROS_TEST_FREE_RAM, which says nothing of what
 * is in it; a counter or kern.proc.vmmap that cannot be read: the whole
 * term then comes off, the safe side). DAVROS_TEST_MAPPED_CAP (bytes;
 * -1 no cap) stands in for the inactive and laundry pages in tests. */
tn_i64 kv_mapped_cap(void) {
  tn_i64 held = -1;
  const char *fake = getenv("DAVROS_TEST_MAPPED_CAP");
  if (fake && *fake) {
    held = (tn_i64)atoll(fake);
  } else if (!getenv("DAVROS_TEST_FREE_RAM")) {
#if defined(__FreeBSD__)
    static const char *const names[2] = { "vm.stats.vm.v_inactive_count",
                                          "vm.stats.vm.v_laundry_count" };
    unsigned int v[2] = { 0, 0 };
    size_t len = sizeof(v[0]);
    if (sysctlbyname(names[0], &v[0], &len, NULL, 0) == 0 &&
        sysctlbyname(names[1], &v[1], &len, NULL, 0) == 0)
      held = ((tn_i64)v[0] + (tn_i64)v[1]) * (tn_i64)sysconf(_SC_PAGESIZE);
#endif
  }
#if defined(__FreeBSD__)
  if (held >= 0) held += (tn_i64)mapped_file_held_bytes();
#endif
  /* No answer for the waiting files: no cap, the whole term comes off. */
  const tn_i64 absent = held < 0 ? -1 : (tn_i64)mapped_file_absent_bytes();
  if (held >= 0 && absent < 0) {
    static atomic_int said;
    room_unread(&said, "kern.proc.vmmap", "the model's file counts as memory the KV cache may "
                "not take whatever state its pages are in, and the context may come out "
                "smaller than the room allows");
  }
  return absent < 0 ? -1 : held + absent;
}

static int g_kv_slots = 1;

/* The gap is read after the caller's count, and is not worked out from it,
 * so what a caller took off its count stays off both figures. Memory taken
 * by another process between the two reads falls out of the difference;
 * commit it took and did not touch leaves both figures that much too
 * large, as it does any count a moment old. */
KVRoom kv_strategy_room(tn_i64 free_ram) {
  const tn_i64 gap = free_ram >= 0 ? commit_gap() : 0;
  KVRoom rm = { free_ram, -1, g_kv_slots };
  if (gap > 0) {
    rm.avail += gap;
    rm.commit = free_ram;
  }
  return rm;
}

/* What a KV cache leaves free: the largest forward pass's scratch
 * (spec_batch_scratch_bytes at --parallel-batch rows) and what the system
 * keeps (kv_reclaim_reserve). */
static tn_i64 kept_free(const Config *cfg, const MoEConfig *mc) {
  const int rows = g_kv_opts.pass_rows > 0 ? g_kv_opts.pass_rows : 128;
  return (tn_i64)spec_batch_scratch_bytes(cfg, mc, rows) + kv_reclaim_reserve();
}

/* The true room the KV cache may take: the available memory less the mapped
 * weights a token reads (counted free, though the cache could take them
 * only by evicting them; 5-161) and what a cache leaves free (kept_free).
 * Where the free count holds the mapped weights (kv_strategy_counts_mapped)
 * the weights are `mapped`, as far as the count can hold them
 * (kv_mapped_cap); where it drops a file's pages as they are read they are
 * what the read-in has still to take (pending_mapped), whatever was
 * published; elsewhere the bound is not applied (-1). The mapped weights
 * come off the available memory alone: they take no commit, and the commit
 * left, less what a cache leaves free, is the other bound (Windows). */
static tn_i64 true_room(const Config *cfg, const MoEConfig *mc, KVRoom rm, tn_i64 mapped) {
  if (rm.avail < 0) return -1;
  if (!kv_strategy_counts_mapped()) {
    mapped = pending_mapped();
    if (mapped < 0) return -1;
  } else {
    const tn_i64 cap = kv_mapped_cap();
    if (cap >= 0 && mapped > cap) mapped = cap;
  }
  tn_i64 room = rm.avail - mapped;
  if (rm.commit >= 0 && rm.commit < room) room = rm.commit;
  room -= kept_free(cfg, mc);
  return room > 0 ? room : 0;
}

/* The true room of a context that ctx_size (0: none) asks for. A server's
 * run state holds one context and its pool another at the least, both
 * committed when they are made: a context nobody asked for takes at most
 * half the commit left, so that --parallel does not fall to one request at
 * a time for want of the second (2026-12-30, Windows, Qwen2.5-7B Q8_0,
 * --parallel 4 under 6 to 10 GiB: 3584 MiB of context, then no pool). */
static tn_i64 ctx_room(const Config *cfg, const MoEConfig *mc, KVRoom rm, tn_i64 mapped,
                       int ctx_size) {
  tn_i64 room = true_room(cfg, mc, rm, mapped);
  if (rm.commit < 0 || rm.slots < 2 || ctx_size > 0) return room;
  tn_i64 half = (rm.commit - kept_free(cfg, mc)) / 2;
  if (half < 0) half = 0;
  return room < 0 || half < room ? half : room;
}

/* The positions the KV budget holds: --kv-ram-fraction of avail bytes (or
 * of free disk with --kv-offload), bounded by room bytes (-1: no bound). */
static tn_i64 budget_tokens_at(const Config *cfg, const MoEConfig *mc, tn_i64 avail,
                               tn_i64 room) {
  tn_i64 per_token = kv_strategy_bytes_per_token(cfg, mc);
  if (per_token <= 0 || avail <= 0) return 0;
  float frac = g_kv_opts.ram_fraction > 0.0f ? g_kv_opts.ram_fraction : KV_DEFAULT_RAM_FRACTION;
  if (frac > 0.95f) frac = 0.95f;
  tn_i64 base = avail;
  int on_disk = 0;
  if (g_kv_opts.offload_dir) {
    tn_i64 disk = file_backed_free_space(g_kv_opts.offload_dir);
    if (disk > 0) { base = disk; on_disk = 1; }
  }
  tn_i64 budget = (tn_i64)((double)base * (double)frac);
  /* The true room bounds the RAM share (select_kv_strategy_w). */
  if (!on_disk && room >= 0 && budget > room) budget = room;
  return budget / per_token;
}

tn_i64 kv_strategy_budget_tokens(const Config *cfg, const MoEConfig *mc, tn_i64 free_ram) {
  return kv_strategy_budget_tokens_w(cfg, mc, free_ram, atomic_load(&g_w_mapped));
}

tn_i64 kv_strategy_budget_tokens_w(const Config *cfg, const MoEConfig *mc, tn_i64 free_ram,
                                   tn_i64 mapped) {
  const KVRoom rm = kv_strategy_room(free_ram);
  return budget_tokens_at(cfg, mc, rm.avail, true_room(cfg, mc, rm, mapped));
}

static KVStrategyResult kv_select(const Config *cfg, tn_i64 free_ram, tn_i64 room,
                                  const MoEConfig *mc, const KVStrategyOptions *opt);

KVStrategyResult select_kv_strategy(const Config *cfg, tn_i64 free_ram, const MoEConfig *mc) {
  return select_kv_strategy_w(cfg, free_ram, atomic_load(&g_w_mapped), mc);
}

/* The tier and the context cap come from the available memory (free_ram as
 * the free count reads it; more on Windows where the commit left bounds
 * that count, kv_strategy_room), and --kv-ram-fraction stays a share of it.
 * The cap is then bounded by the true room: that memory less the mapped
 * weight pages the count holds as free, which a KV cache can take only by
 * evicting them (5-161), and the commit left. Where the cap is within the
 * true room nothing changes. */
KVStrategyResult select_kv_strategy_w(const Config *cfg, tn_i64 free_ram, tn_i64 mapped,
                                      const MoEConfig *mc) {
  const KVRoom rm = kv_strategy_room(free_ram);
  const tn_i64 room = ctx_room(cfg, mc, rm, mapped, g_kv_opts.ctx_size);
  return kv_select(cfg, rm.avail, room, mc, &g_kv_opts);
}

void kv_strategy_print(const KVStrategyResult *r, int max_seq_len) {
  /* 2026-10-18: this used to print e.g. "KV Strategy: Quantized I8" although
   * no attention path read a quantized cache. It now reports the storage the
   * generic cache really uses (--kv-type) and the tier for what it is: the
   * context-sizing tier. */
  float frac = g_kv_opts.ram_fraction > 0.0f ? g_kv_opts.ram_fraction : KV_DEFAULT_RAM_FRACTION;
  printf("KV cache: %s%s%s, max context: %d tokens (sizing tier: %s%s, %s budget %.0f%%)\n",
         kv_type_name((KVCacheType)g_kv_opts.kv_type),
         g_kv_opts.offload_dir ? " on disk in " : "",
         g_kv_opts.offload_dir ? g_kv_opts.offload_dir : "",
         max_seq_len, r ? kv_strategy_name(r->strategy) : "n/a",
         g_kv_opts.ctx_size > 0 ? ", --ctx-size" : "",
         g_kv_opts.offload_dir ? "disk" : "RAM", frac * 100.0f);
  /* The fraction is named only where it made the cut: where the true room
   * did, a larger fraction gives nothing (a 420 MiB cgroup, a 135M model,
   * --ctx-size 8192: 512 tokens at 0.60 and at 0.95). */
  if (r && r->ctx_asked > max_seq_len)
    fprintf(stderr, "Warning: --ctx-size %d: the context is %d tokens, what the free %s holds "
            "of its KV cache beside the model (%smore free %s gives more)\n", r->ctx_asked,
            max_seq_len, g_kv_opts.offload_dir ? "disk" : "memory",
            r->ctx_room ? "" : "a larger --kv-ram-fraction, up to 0.95, or ",
            g_kv_opts.offload_dir ? "disk" : "memory");
}

KVStrategyResult select_kv_strategy_ex(const Config *cfg, tn_i64 free_ram, const MoEConfig *mc,
                                       const KVStrategyOptions *opt) {
  return kv_select(cfg, free_ram, -1, mc, opt);
}

KVStrategyResult kv_strategy_size(const Config *cfg, const MoEConfig *mc, KVRoom rm,
                                  int ctx_size, tn_i64 *pool_tokens) {
  const tn_i64 mapped = atomic_load(&g_w_mapped);
  KVStrategyOptions o = g_kv_opts;
  if (ctx_size > 0) o.ctx_size = ctx_size;
  /* A served model does not start without its pool, so a context asked for
   * leaves the pool's commit too. */
  const tn_i64 room = ctx_room(cfg, mc, rm, mapped, 0);
  const KVStrategyResult r = kv_select(cfg, rm.avail, room, mc, &o);
  /* The model's state commits that context before its pool is made. */
  if (rm.commit >= 0) {
    rm.commit -= (tn_i64)r.max_seq_len * kv_strategy_bytes_per_token(cfg, mc);
    if (rm.commit < 0) rm.commit = 0;
  }
  if (pool_tokens)
    *pool_tokens = budget_tokens_at(cfg, mc, rm.avail, true_room(cfg, mc, rm, mapped));
  return r;
}

int kv_strategy_ctx_size(void) { return g_kv_opts.ctx_size; }

void kv_strategy_set_slots(int n) { g_kv_slots = n > 1 ? n : 1; }

int kv_strategy_slots(void) { return g_kv_slots; }

/* select_kv_strategy_ex with the RAM share of the context cap bounded by
 * room bytes (the true room, select_kv_strategy_w; -1 no bound). */
static KVStrategyResult kv_select(const Config *cfg, tn_i64 free_ram, tn_i64 room,
                                  const MoEConfig *mc, const KVStrategyOptions *opt) {
  KVStrategyResult result;
  int seq_len = cfg->seq_len;
  result.ctx_asked = 0;
  result.ctx_room = 0;

  if (free_ram > GB_32) {
    /* Server / workstation (>32 GB avail) — full float32 KV cache */
    result.strategy = KV_FULL_F32;
    result.max_seq_len = seq_len;
  } else if (free_ram > GB_8) {
    /* ≥16 GB desktop with >8 GB avail — full context, int8 KV quality.
     * K-3 fix: was GB_12 which excluded 16 GB machines (typically 7–9 GB avail).
     * Lowering to GB_8 allows 16 GB systems to use full context correctly. */
    result.strategy = KV_QUANT_I8;
    result.max_seq_len = seq_len;
  } else if (free_ram > GB_5) {
    /* 8–16 GB machines with 5–8 GB avail — sliding int8, 1024 ctx.
     * K-3 fix: was GB_10 — same rationale, range adjusted down. */
    result.strategy = KV_SLIDING_I8;
    result.max_seq_len = seq_len < SW_WINDOW_LARGE ? seq_len : SW_WINDOW_LARGE;
  } else if (free_ram > GB_2) {
    /* 4–8 GB machines — sliding int4, 1024 ctx.
     * I4 uses half the KV bandwidth — faster on bandwidth-limited hardware. */
    result.strategy = KV_SLIDING_I4;
    result.max_seq_len = seq_len < SW_WINDOW_LARGE ? seq_len : SW_WINDOW_LARGE;
  } else {
    /* Very low RAM (<2 GB avail) — sliding int4, 512 ctx */
    result.strategy = KV_SLIDING_I4;
    result.max_seq_len = seq_len < 512 ? seq_len : 512;
  }

  /* Explicit --ctx-size replaces the tier's default window (still bounded by
   * the model's own context and the RAM safety cap below). */
  if (opt && opt->ctx_size > 0)
    result.max_seq_len = opt->ctx_size < seq_len ? opt->ctx_size : seq_len;

  /*
   * Safety cap: compute the actual F32 KV cache cost for the chosen max_seq_len
   * and reduce it if the allocation would exceed 60% of free_ram.
   * This guards against models with large native seq_len (e.g. DeepSeek 163840)
   * on machines that have enough RAM to pass the GB_8 threshold but not enough
   * to hold the resulting cache (27 layers × 16 heads × 163840 × 128 × 4B × 2).
   *
   * Per-token KV cost (F32, K+V combined):
   *   n_layers * n_kv_heads * head_dim * 2 * sizeof(float)
   *
   * head_dim: use mc->attn_head_dim when set (qwen35 hybrid / qwen3moe —
   * these architectures' real per-head KV dimension is independent of
   * dim/n_heads; config_head_dim() silently underestimates it, e.g. 64 vs
   * the real 128 for Qwen3-30B-A3B, which under-clamps max_seq_len and can
   * still OOM on constrained hosts — GitHub issue #32, confirmed still
   * broken after the qwen3moe loader fix because this cap never saw the
   * true head_dim before). MLA counts its own rows (kv_bytes_per_token):
   * the absorbed latent, or the split layout's K/V and rope key.
   */
  {
    tn_i64 per_token = kv_bytes_per_token(cfg, mc, opt ? opt->kv_type : KV_TYPE_F32);
    if (per_token > 0) {
      float frac = (opt && opt->ram_fraction > 0.0f) ? opt->ram_fraction : KV_DEFAULT_RAM_FRACTION;
      if (frac > 0.95f) frac = 0.95f;
      /* Phase 31: a disk-backed cache is bounded by free disk space instead
       * (RAM then only holds the hot pages). Unknown disk space keeps RAM. */
      tn_i64 base = free_ram;
      int on_disk = 0;
      if (opt && opt->offload_dir) {
        tn_i64 disk = file_backed_free_space(opt->offload_dir);
        if (disk > 0) { base = disk; on_disk = 1; }
      }
      tn_i64 budget        = (tn_i64)((double)base * (double)frac);
      /* The true room (5-161) bounds the RAM share; a disk-backed cache
       * holds only its hot pages in RAM, so the bound does not apply. */
      const int by_room = room >= 0 && !on_disk && budget > room;
      if (by_room) budget = room;
      tn_i64 max_safe_ctx  = budget / per_token;
      if (max_safe_ctx < 512) max_safe_ctx = 512;  /* never below 512 */
      if (result.max_seq_len > (int)max_safe_ctx) {
        /* An ask the cap cuts is said where the context is announced
         * (kv_strategy_print): the loader sizes many times. */
        if (opt && opt->ctx_size > 0) {
          result.ctx_asked = result.max_seq_len;
          result.ctx_room = by_room;
        }
        result.max_seq_len = (int)max_safe_ctx;
      }
    }
  }

  return result;
}

const char *kv_strategy_name(KVStrategy s) {
  switch (s) {
  case KV_FULL_F32:
    return "Full F32";
  case KV_QUANT_I8:
    return "Quantized I8";
  case KV_QUANT_I4:
    return "Quantized I4";
  case KV_SLIDING_I8:
    return "Sliding Window I8";
  case KV_SLIDING_I4:
    return "Sliding Window I4";
  default:
    return "Unknown";
  }
}
