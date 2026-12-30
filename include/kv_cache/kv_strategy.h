#ifndef TN_KV_STRATEGY_H
#define TN_KV_STRATEGY_H

#include "core/config.h"
#include "core/moe_config.h"
#include "core/platform.h"

#include <stdio.h>

/**
 * KV cache strategy tiers, ordered by memory usage (low → high quality).
 */
typedef enum {
  KV_SLIDING_I4, /* Lowest memory: sliding window + int4 quantization */
  KV_SLIDING_I8, /* Low memory: sliding window + int8 quantization */
  KV_QUANT_I4,   /* Medium: full context + int4 quantization */
  KV_QUANT_I8,   /* Good: full context + int8 quantization */
  KV_FULL_F32    /* Best quality: full context + float32 (no compression) */
} KVStrategy;

/**
 * Result from strategy selection — includes both the chosen
 * strategy and the computed maximum sequence length.
 */
typedef struct {
  KVStrategy strategy;
  int max_seq_len; /* Effective max sequence length for this strategy */
  int ctx_asked;   /* the --ctx-size the RAM cap cut to max_seq_len; else 0 */
  int ctx_room;    /* with ctx_asked: the true room made the cut, not --kv-ram-fraction */
} KVStrategyResult;

/**
 * Select the optimal KV cache strategy based on model config and available RAM.
 *
 * Decision thresholds (see kv_strategy.c for the exact GB_* constants):
 *   free_ram > 32 GB  → KV_FULL_F32
 *   free_ram >  8 GB  → KV_QUANT_I8
 *   free_ram >  5 GB  → KV_SLIDING_I8 (window = min(seq_len, 1024))
 *   free_ram >  2 GB  → KV_SLIDING_I4 (window = min(seq_len, 1024))
 *   free_ram <= 2 GB  → KV_SLIDING_I4 (window = min(seq_len, 512))
 * plus a safety cap (see kv_strategy.c) that further reduces max_seq_len if
 * the resulting F32 KV cache would exceed 60% of free_ram.
 *
 * @param cfg       Model configuration
 * @param free_ram  Available system RAM in bytes
 * @param mc        Optional MoE/hybrid config (NULL for dense models). When
 *                  mc->attn_head_dim > 0 (qwen35 hybrid or qwen3moe — see
 *                  moe_config.h), the safety cap uses that instead of
 *                  config_head_dim(cfg) (== dim/n_heads), since both those
 *                  architectures' real per-head KV dimension is independent
 *                  of dim/n_heads and the naive formula silently
 *                  underestimates true KV cache cost (confirmed: 2x too
 *                  small for Qwen3-30B-A3B, 64 vs the real 128 — GitHub
 *                  issue #32, still segfaulting after the qwen3moe loader
 *                  fix because this safety cap couldn't see the real
 *                  head_dim). MLA (has_mla) counts its own rows: the
 *                  absorbed latent, or the split layout's K/V rows and
 *                  rope key (kv_pool_shape_for's shape).
 * @return          Strategy result with chosen strategy and max_seq_len
 */
KVStrategyResult select_kv_strategy(const Config *cfg, tn_i64 free_ram, const MoEConfig *mc);

/* The file bytes the loaded models' forward passes read each token from a
 * mapping (5-161). MemAvailable counts their resident pages as free, though
 * a KV cache can take that room only by evicting them. The loader adds a
 * model's at the end of its load and takes them back when it is freed. */
void kv_strategy_add_mapped(tn_i64 bytes);
tn_i64 kv_strategy_mapped(void);
/* Whether this platform's free count holds a mapping's resident pages, so
 * the sizer subtracts the mapped weights (Linux, FreeBSD).
 * DAVROS_TEST_COUNTS_MAPPED (0 or 1) stands in for it in tests. */
int kv_strategy_counts_mapped(void);
/* What the OS's reclaim keeps free beside a working set, which the true room
 * leaves out (row 5-177): Linux's zone high watermarks with their largest
 * boost (/proc/zoneinfo, vm.watermark_boost_factor); FreeBSD's
 * vm.stats.vm.v_free_target and 256 MiB over it (a load that ends on the
 * target has its file read again, kv_strategy.c); illumos's lotsfree; 512
 * MiB on Windows (the step measured there); 0 on macOS. Where the read
 * fails: 0, and one "Warning: cannot read ..." line on stderr, the first
 * time in a process. DAVROS_TEST_RECLAIM (bytes; a negative value is a
 * read that fails) stands in for it in tests. */
tn_i64 kv_reclaim_reserve(void);
/* The most of the mapped weights the free count can hold, which bounds the
 * term the true room takes off for them: on FreeBSD the inactive and
 * laundry pages (a file's active pages are in no part of its count) and
 * the bytes of the files still to be read in that are not in memory; -1
 * (no bound) on other platforms, where DAVROS_TEST_FREE_RAM fakes the
 * count, and where a counter or kern.proc.vmmap cannot be read (the
 * latter with one "Warning: cannot read ..." line on stderr, the first
 * time in a process). DAVROS_TEST_MAPPED_CAP (bytes; -1 no bound) stands
 * in for the inactive and laundry pages. */
tn_i64 kv_mapped_cap(void);
/* kv_reclaim_reserve()'s figure from a /proc/zoneinfo stream: the zones'
 * high watermarks less the boost in force, times 1 + boost_factor / 10000,
 * in bytes. -1 for a NULL stream or a page size <= 0. */
tn_i64 kv_reclaim_reserve_read(FILE *zoneinfo, long page_size, long long boost_factor);

/* select_kv_strategy() with `mapped` bytes of weights mapped: the tier and
 * the --kv-ram-fraction cap as before, from free_ram, and where the free
 * count holds mapped pages (kv_strategy_counts_mapped) the cap bounded by
 * the true room, free_ram - mapped, so a context never takes
 * the room of weight pages the free count holds as free.
 * select_kv_strategy() passes kv_strategy_mapped().
 * Where the count drops a file's pages as they are read (Windows, illumos)
 * `mapped` is not used: the room leaves out the bytes mapped_file_read_in()
 * has still to read (mapped_file_pending_bytes), and nothing once it has.
 * DAVROS_TEST_PENDING (bytes) stands in for that platform and figure in
 * tests, where DAVROS_TEST_COUNTS_MAPPED is 0. */
KVStrategyResult select_kv_strategy_w(const Config *cfg, tn_i64 free_ram, tn_i64 mapped,
                                      const MoEConfig *mc);

/**
 * User overrides for context sizing (CLI --ctx-size / --kv-ram-fraction).
 * Zero-initialised fields mean "automatic", so `KVStrategyOptions o = {0}`
 * reproduces select_kv_strategy() exactly.
 */
typedef struct {
  int   ctx_size;     /* > 0: requested context (capped at the model's seq_len
                         and by the RAM budget); 0 = tier default */
  float ram_fraction; /* (0, 0.95]: share of free RAM the F32 KV cache may use;
                         0 = default 0.60 */
  int   kv_type;      /* KVCacheType (kv_quant_ops.h): 0 = F32 (default), 1 = I8, 2 = I4 */
  const char *offload_dir; /* Phase 31 --kv-offload: non-NULL puts the generic KV
                              cache in a disk-backed mapping there; the safety
                              cap then budgets free disk space, not free RAM */
  int   pass_rows;    /* rows of the largest forward pass (--parallel-batch), whose
                         scratch the true room leaves out (row 5-177); 0 = 128 */
} KVStrategyOptions;

/* KV storage type chosen by --kv-type (KVCacheType); read by
 * run_state_alloc_ex() for the generic dense/GQA cache. */
int kv_strategy_kv_type(void);

/* --kv-offload directory, or NULL (KV in RAM). */
const char *kv_strategy_offload_dir(void);

#define KV_DEFAULT_RAM_FRACTION 0.60f

/* Bytes one context position costs in the KV cache (all layers, K + V) at
 * the configured --kv-type. */
tn_i64 kv_strategy_bytes_per_token(const Config *cfg, const MoEConfig *mc);

/* Phase 23 (2026-10-22): how many positions the KV budget (--kv-ram-fraction
 * of free_ram, at most free_ram less the mapped weights, or of free disk
 * with --kv-offload) holds in total — the pool that parallel-serving slots
 * share. 0 when unknown. */
tn_i64 kv_strategy_budget_tokens(const Config *cfg, const MoEConfig *mc, tn_i64 free_ram);
/* kv_strategy_budget_tokens() with `mapped` bytes of weights mapped, as
 * select_kv_strategy_w() is select_kv_strategy(). */
tn_i64 kv_strategy_budget_tokens_w(const Config *cfg, const MoEConfig *mc, tn_i64 free_ram,
                                   tn_i64 mapped);

KVStrategyResult select_kv_strategy_ex(const Config *cfg, tn_i64 free_ram, const MoEConfig *mc,
                                       const KVStrategyOptions *opt);

/* What a KV cache is sized from. avail: the memory its pages, and a mapped
 * file's, may take: the sizing tier and the --kv-ram-fraction share come
 * from it. commit: the commit left, which every allocation takes at the
 * call and a mapped file does not, where it is less than avail (Windows);
 * -1: no such bound. slots: the requests its pool serves (--parallel). */
typedef struct {
  tn_i64 avail;
  tn_i64 commit;
  int slots;
} KVRoom;

/* free_ram (tn_get_free_ram(), or that less memory the caller is about to
 * take) as a KVRoom, with --parallel's slots. */
KVRoom kv_strategy_room(tn_i64 free_ram);

/* select_kv_strategy() for a model loaded beside others (a served model,
 * row 3-125): rm is kv_strategy_room() of the free count less what the
 * other models will still take of each figure, and the tier, the
 * --kv-ram-fraction share and the true room come from it. ctx_size > 0 is asked for instead of
 * --ctx-size, capped as --ctx-size is. *pool_tokens (may be NULL): the
 * positions that budget holds (kv_strategy_budget_tokens()). */
KVStrategyResult kv_strategy_size(const Config *cfg, const MoEConfig *mc, KVRoom rm,
                                  int ctx_size, tn_i64 *pool_tokens);

/* --ctx-size (0: not given). */
int kv_strategy_ctx_size(void);

/* The requests a server's KV pool serves at once (--parallel; 1 for the
 * CLI and below 2), set before any model loads. The loader's x8 expert
 * repack sizes the pool with it (gguf_loader.c ex8_kv_ok). */
void kv_strategy_set_slots(int n);
int kv_strategy_slots(void);

/* Process-wide options used by select_kv_strategy() (set once from the CLI
 * before any model loads, so every load path — native, GGUF, draft — sizes
 * its context the same way). NULL restores the automatic defaults. */
void kv_strategy_set_options(const KVStrategyOptions *opt);

/* One honest startup line: the KV cache is stored as F32 on every path today
 * (the int8/int4 kernels in kv_compress.h are not wired into attention), so
 * the tier only determines the context length. Where the RAM cap cut an
 * explicit --ctx-size (r->ctx_asked) a second line, on stderr, says what
 * was asked, what is given and why. */
void kv_strategy_print(const KVStrategyResult *r, int max_seq_len);

/**
 * Get a human-readable name for a KV strategy.
 */
const char *kv_strategy_name(KVStrategy s);

/**
 * Probe available system RAM: the host's (tn_get_host_free_ram) or, on
 * Linux, the room left under the process's cgroup v2 memory limits when
 * that is less (a container, a systemd scope with MemoryMax=); on Windows,
 * the commit the process may still take (the system's, a job object's)
 * when that is less (1, never 0, when none is left).
 * Returns bytes of free RAM, or -1 on failure.
 */
tn_i64 tn_get_free_ram(void);

/* The memory a file's mapped pages may take: tn_get_free_ram(), but on
 * Windows the available memory whatever commit is left, which a mapped
 * file does not take. -1 on failure. */
tn_i64 tn_get_mappable_ram(void);

/* The host's available RAM alone (MemAvailable; GlobalMemoryStatusEx on
 * Windows), or -1. */
tn_i64 tn_get_host_free_ram(void);

/* The room cgroup v2 limits leave a process in cgroup rel ("/a/b", from
 * /proc/self/cgroup) under the hierarchy mounted at root: the least, over
 * rel and each ancestor up to root that has a memory.max, of max - current
 * plus its reclaimable page cache (memory.stat file - shmem). -1 when none
 * has a limit, and off Linux. */
tn_i64 tn_cgroup_mem_room(const char *root, const char *rel);

#endif /* TN_KV_STRATEGY_H */
