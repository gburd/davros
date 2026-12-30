/**
 * test_kv_cache.c — Unit tests for Phase 8: KV Cache Optimizations
 *
 * Tests:
 *  1. int8 compression/decompression roundtrip accuracy
 *  2. int4 compression/decompression roundtrip accuracy
 *  3. Zero vector handling
 *  4. Negative value handling
 *  5. Sliding window initialization and mapping
 *  6. Sliding window wraparound behavior
 *  7. System prompt pinning
 *  8. KV strategy selection based on RAM thresholds
 *  9. Strategy name lookup
 */

#include "kv_cache/kv_compress.h"
#include "kv_cache/kv_strategy.h"
#include "kv_cache/sliding_window.h"
#include "memory/aligned_alloc.h"
#include "memory/mapped_file.h"
#include "speculative/spec_scratch.h"
#include "test_harness.h"

#if defined(__FreeBSD__)
#include <sys/types.h>
#include <sys/mman.h>
#include <sys/sysctl.h>
#include <fcntl.h>
#include <unistd.h>
#endif
#include <stdio.h>
#include <string.h>
#if defined(__linux__)
#include <sys/stat.h>
#endif
#if defined(_WIN32)
#define PSAPI_VERSION 2   /* GetProcessMemoryInfo from kernel32 */
#include <windows.h>
#include <psapi.h>
#include <io.h>
#else
#include <unistd.h>
#endif

#include <math.h>
#include <stdlib.h>
#include <string.h>

/* ================================================================
 * TEST: int8 KV Compression (Phase 8.1)
 * ================================================================ */

static void test_kv_i8_roundtrip(void) {
  int dim = 16;
  float src[16] = {1.0f, -2.0f, 3.0f, -4.0f, 5.0f,  -6.0f, 7.0f,  -8.0f,
                   0.5f, -0.5f, 0.0f, 1.5f,  -1.5f, 2.5f,  -2.5f, 3.5f};

  CompressedKVSlot slot;
  memset(&slot, 0, sizeof(slot));
  slot.data = (tn_i8 *)calloc(dim, sizeof(tn_i8));

  kv_compress_to_8bit(src, &slot, dim);

  /* Scale should be max(|src|) / 127 = 8.0 / 127 */
  float expected_scale = 8.0f / 127.0f;
  TEST_ASSERT_FLOAT_EQ(slot.scale, expected_scale, 1e-5f, "i8 scale correct");

  float dst[16];
  kv_decompress_from_8bit(dst, &slot, dim);

  /* Roundtrip error should be small (within quantization error) */
  for (int i = 0; i < dim; i++) {
    float err = fabsf(dst[i] - src[i]);
    /* Max quantization error = scale / 2 = (8/127)/2 ≈ 0.031 */
    TEST_ASSERT(err < 0.1f, "i8 roundtrip error within tolerance");
  }

  free(slot.data);
}

static void test_kv_i8_zero_vector(void) {
  int dim = 8;
  float src[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

  CompressedKVSlot slot;
  memset(&slot, 0, sizeof(slot));
  slot.data = (tn_i8 *)calloc(dim, sizeof(tn_i8));

  kv_compress_to_8bit(src, &slot, dim);

  TEST_ASSERT_FLOAT_EQ(slot.scale, 0.0f, 1e-9f, "i8 zero vector scale = 0");

  float dst[8];
  kv_decompress_from_8bit(dst, &slot, dim);
  for (int i = 0; i < dim; i++) {
    TEST_ASSERT_FLOAT_EQ(dst[i], 0.0f, 1e-9f, "i8 zero roundtrip = 0");
  }

  free(slot.data);
}

static void test_kv_i8_negative_values(void) {
  int dim = 4;
  float src[4] = {-10.0f, -5.0f, -1.0f, -0.1f};

  CompressedKVSlot slot;
  memset(&slot, 0, sizeof(slot));
  slot.data = (tn_i8 *)calloc(dim, sizeof(tn_i8));

  kv_compress_to_8bit(src, &slot, dim);

  /* All quantized values should be negative */
  for (int i = 0; i < dim; i++) {
    TEST_ASSERT(slot.data[i] <= 0, "i8 negative values quantize negative");
  }

  float dst[4];
  kv_decompress_from_8bit(dst, &slot, dim);
  for (int i = 0; i < dim; i++) {
    TEST_ASSERT(dst[i] <= 0.0f, "i8 decompressed negatives are negative");
    float err = fabsf(dst[i] - src[i]);
    TEST_ASSERT(err < 0.2f, "i8 negative roundtrip within tolerance");
  }

  free(slot.data);
}

static void test_kv_i8_preserves_sign(void) {
  int dim = 6;
  float src[6] = {1.0f, -1.0f, 2.0f, -2.0f, 0.0f, 3.0f};

  CompressedKVSlot slot;
  memset(&slot, 0, sizeof(slot));
  slot.data = (tn_i8 *)calloc(dim, sizeof(tn_i8));
  kv_compress_to_8bit(src, &slot, dim);

  float dst[6];
  kv_decompress_from_8bit(dst, &slot, dim);

  TEST_ASSERT(dst[0] > 0.0f, "positive stays positive");
  TEST_ASSERT(dst[1] < 0.0f, "negative stays negative");
  TEST_ASSERT(dst[2] > 0.0f, "positive stays positive (2)");
  TEST_ASSERT(dst[3] < 0.0f, "negative stays negative (2)");

  free(slot.data);
}

/* ================================================================
 * TEST: int4 KV Compression (Phase 8.2)
 * ================================================================ */

static void test_kv_i4_roundtrip(void) {
  int dim = 8;
  float src[8] = {1.0f, -1.0f, 2.0f, -2.0f, 3.0f, -3.0f, 0.5f, -0.5f};

  int packed_len = (dim + 1) / 2;
  tn_u8 *packed = (tn_u8 *)calloc(packed_len, 1);
  float scale;

  kv_compress_to_4bit(src, packed, &scale, dim);

  /* Scale = max(|src|)/7 = 3.0/7 ≈ 0.4286 */
  TEST_ASSERT(scale > 0.0f, "i4 scale is positive");
  TEST_ASSERT_FLOAT_EQ(scale, 3.0f / 7.0f, 1e-5f, "i4 scale correct");

  float dst[8];
  kv_decompress_from_4bit(dst, packed, scale, dim);

  for (int i = 0; i < dim; i++) {
    float err = fabsf(dst[i] - src[i]);
    /* int4 has coarser quantization (7 levels), so larger error */
    TEST_ASSERT(err < 0.5f, "i4 roundtrip within tolerance");
  }

  free(packed);
}

static void test_kv_i4_zero_vector(void) {
  int dim = 4;
  float src[4] = {0.0f, 0.0f, 0.0f, 0.0f};

  int packed_len = (dim + 1) / 2;
  tn_u8 *packed = (tn_u8 *)calloc(packed_len, 1);
  float scale;

  kv_compress_to_4bit(src, packed, &scale, dim);

  TEST_ASSERT_FLOAT_EQ(scale, 0.0f, 1e-9f, "i4 zero scale = 0");

  float dst[4];
  kv_decompress_from_4bit(dst, packed, scale, dim);
  for (int i = 0; i < dim; i++) {
    TEST_ASSERT_FLOAT_EQ(dst[i], 0.0f, 1e-9f, "i4 zero roundtrip = 0");
  }

  free(packed);
}

static void test_kv_i4_odd_dimension(void) {
  /* Odd dim means the last byte has one valid nibble */
  int dim = 7;
  float src[7] = {1.0f, -1.0f, 2.0f, -2.0f, 3.0f, -3.0f, 0.5f};

  int packed_len = (dim + 1) / 2; /* = 4 bytes */
  tn_u8 *packed = (tn_u8 *)calloc(packed_len, 1);
  float scale;

  kv_compress_to_4bit(src, packed, &scale, dim);

  float dst[7];
  kv_decompress_from_4bit(dst, packed, scale, dim);

  for (int i = 0; i < dim; i++) {
    float err = fabsf(dst[i] - src[i]);
    TEST_ASSERT(err < 0.5f, "i4 odd dim roundtrip within tolerance");
  }

  free(packed);
}

static void test_kv_i4_preserves_sign(void) {
  int dim = 4;
  float src[4] = {5.0f, -5.0f, 3.0f, -3.0f};

  int packed_len = (dim + 1) / 2;
  tn_u8 *packed = (tn_u8 *)calloc(packed_len, 1);
  float scale;

  kv_compress_to_4bit(src, packed, &scale, dim);

  float dst[4];
  kv_decompress_from_4bit(dst, packed, scale, dim);

  TEST_ASSERT(dst[0] > 0.0f, "i4 positive stays positive");
  TEST_ASSERT(dst[1] < 0.0f, "i4 negative stays negative");
  TEST_ASSERT(dst[2] > 0.0f, "i4 positive stays positive (2)");
  TEST_ASSERT(dst[3] < 0.0f, "i4 negative stays negative (2)");

  free(packed);
}

/* ================================================================
 * TEST: Sliding Window (Phase 8.3)
 * ================================================================ */

static void test_sw_init(void) {
  SlidingWindow sw;
  sw_init(&sw, 64, 8);

  TEST_ASSERT_EQ(sw.window_size, 64, "window_size = 64");
  TEST_ASSERT_EQ(sw.system_prompt_len, 8, "system_prompt_len = 8");
  TEST_ASSERT_EQ(sw.write_head, 8, "write_head starts at spl");
  TEST_ASSERT(sw.wrapped == false, "not wrapped initially");
}

static void test_sw_pinned_positions(void) {
  SlidingWindow sw;
  sw_init(&sw, 32, 4);

  /* System prompt positions should map to themselves */
  for (int i = 0; i < 4; i++) {
    TEST_ASSERT_EQ(sw_map_position(&sw, i), i, "pinned position is identity");
  }
}

static void test_sw_non_prompt_mapping(void) {
  SlidingWindow sw;
  sw_init(&sw, 16, 4);

  /* Positions 4..15 should map into [4, 16) */
  for (int i = 4; i < 16; i++) {
    int mapped = sw_map_position(&sw, i);
    TEST_ASSERT(mapped >= 4, "mapped >= spl");
    TEST_ASSERT(mapped < 16, "mapped < window_size");
  }
}

static void test_sw_wraparound(void) {
  SlidingWindow sw;
  sw_init(&sw, 8, 2); /* 6 circular slots */

  /* Advance 6 times to fill, then 1 more to wrap */
  for (int i = 0; i < 7; i++) {
    sw_advance(&sw);
  }
  TEST_ASSERT(sw.wrapped == true, "should wrap after filling circular region");

  /* Position well beyond window should still map validly */
  int mapped = sw_map_position(&sw, 100);
  TEST_ASSERT(mapped >= 2 && mapped < 8,
              "wrapped position maps to valid range");
}

static void test_sw_valid_count(void) {
  SlidingWindow sw;
  sw_init(&sw, 16, 4);

  /* Before filling anything past prompt */
  TEST_ASSERT_EQ(sw_valid_count(&sw, 1), 2,
                 "logical pos 1 (2 tokens) = 2 valid");
  TEST_ASSERT_EQ(sw_valid_count(&sw, 3), 4,
                 "logical pos 3 (4 tokens) = prompt filled");

  /* Partially filling circular region */
  TEST_ASSERT_EQ(sw_valid_count(&sw, 6), 7,
                 "logical pos 6 (7 tokens) = 4 pinned + 3 circular");

  /* Full window */
  TEST_ASSERT_EQ(sw_valid_count(&sw, 20), 16,
                 "past window capacity = window_size");
}

static void test_sw_no_prompt(void) {
  SlidingWindow sw;
  sw_init(&sw, 8, 0); /* No pinned slots */

  TEST_ASSERT_EQ(sw.write_head, 0, "write_head starts at 0 with no prompt");

  int mapped = sw_map_position(&sw, 5);
  TEST_ASSERT(mapped >= 0 && mapped < 8, "no-prompt mapping is valid");
}

/* ================================================================
 * TEST: KV Strategy Selection (Phase 8.4)
 * ================================================================ */

/* --ctx-size / --kv-ram-fraction overrides (KVStrategyOptions). */
static void test_strategy_options(void) {
  Config cfg = {.dim = 4096, .hidden_dim = 11008, .n_layers = 32, .n_heads = 32,
                .n_kv_heads = 8, .vocab_size = 32000, .seq_len = 4096};
  tn_i64 ram = (tn_i64)3 * 1024 * 1024 * 1024; /* 3 GB: sliding tier, 1024 window */
  KVStrategyOptions none = {0, 0.0f, 0, NULL, 0};
  KVStrategyResult a = select_kv_strategy_ex(&cfg, ram, NULL, &none);
  KVStrategyResult b = select_kv_strategy(&cfg, ram, NULL);
  TEST_ASSERT_EQ(a.max_seq_len, b.max_seq_len, "zero options == automatic");
  TEST_ASSERT_EQ(a.max_seq_len, 1024, "tier default window");

  KVStrategyOptions big = {3000, 0.0f, 0, NULL, 0};
  KVStrategyResult c = select_kv_strategy_ex(&cfg, ram, NULL, &big);
  TEST_ASSERT_EQ(c.max_seq_len, 3000, "--ctx-size replaces the tier window");

  KVStrategyOptions huge = {100000, 0.0f, 0, NULL, 0};
  KVStrategyResult d = select_kv_strategy_ex(&cfg, ram, NULL, &huge);
  TEST_ASSERT_EQ(d.max_seq_len, 4096, "--ctx-size capped at model seq_len");

  /* per-token F32 KV = 32*8*128*2*4 = 256 KiB; 10% of 3 GB = ~1228 tokens */
  KVStrategyOptions tight = {4096, 0.10f, 0, NULL, 0};
  KVStrategyResult e = select_kv_strategy_ex(&cfg, ram, NULL, &tight);
  TEST_ASSERT(e.max_seq_len < 4096 && e.max_seq_len >= 512, "RAM fraction caps the context");

  kv_strategy_set_options(&big);
  TEST_ASSERT_EQ(select_kv_strategy(&cfg, ram, NULL).max_seq_len, 3000, "process-wide options apply");
  kv_strategy_set_options(NULL);
  TEST_ASSERT_EQ(select_kv_strategy(&cfg, ram, NULL).max_seq_len, 1024, "NULL restores automatic");

  /* Qwen3's QK-norm cache stays F32 under --kv-type i8, so its budget is
   * the F32 one: pricing it at i8 rows let --parallel slots overcommit. */
  KVStrategyOptions i8 = {0, 0.0f, 1, NULL, 0};
  MoEConfig qk;
  memset(&qk, 0, sizeof(qk));
  qk.has_qk_norm = 1;
  kv_strategy_set_options(NULL);
  tn_i64 f32_tok = kv_strategy_budget_tokens(&cfg, NULL, ram);
  kv_strategy_set_options(&i8);
  TEST_ASSERT(kv_strategy_budget_tokens(&cfg, NULL, ram) > f32_tok, "i8 rows hold more positions");
  TEST_ASSERT_EQ(kv_strategy_budget_tokens(&cfg, &qk, ram), f32_tok, "QK-norm KV is priced at F32");
  /* An i8 row of head_dim 128 keeps a scale per 32 values (row 5-150): 128
   * bytes and 4 F32 scales, 144 bytes, for each of 32 layers x 8 heads x K, V. */
  TEST_ASSERT_EQ(kv_strategy_bytes_per_token(&cfg, NULL), (tn_i64)32 * 8 * 144 * 2,
                 "i8 rows are priced with a scale per 32 values");
  kv_strategy_set_options(NULL);

  /* A served model (row 3-125): its own ctx_size beats --ctx-size, and the
   * pool it reports is the budget's positions at the free RAM given. */
  tn_i64 pool = 0;
  kv_strategy_set_options(&big);
  TEST_ASSERT_EQ(kv_strategy_size(&cfg, NULL, kv_strategy_room(ram), 0, &pool).max_seq_len, 3000,
                 "a served model without ctx_size takes --ctx-size");
  TEST_ASSERT_EQ(pool, kv_strategy_budget_tokens(&cfg, NULL, ram), "its pool is the budget's");
  TEST_ASSERT_EQ(kv_strategy_size(&cfg, NULL, kv_strategy_room(ram), 2000, NULL).max_seq_len, 2000,
                 "its ctx_size replaces --ctx-size");
  TEST_ASSERT_EQ(kv_strategy_size(&cfg, NULL, kv_strategy_room(ram), 100000, NULL).max_seq_len,
                 4096,
                 "ctx_size capped at the model's seq_len");
  TEST_ASSERT_EQ(kv_strategy_ctx_size(), 3000, "--ctx-size as set");
  kv_strategy_set_options(NULL);
}

static void test_strategy_full_f32(void) {
  Config cfg = {.dim = 4096,
                .hidden_dim = 11008,
                .n_layers = 32,
                .n_heads = 32,
                .n_kv_heads = 8,
                .vocab_size = 32000,
                .seq_len = 4096};

  /* 36 GB free RAM → should choose full F32 (K-3 threshold: > GB_32 = 32 GB) */
  tn_i64 ram = (tn_i64)36 * 1024 * 1024 * 1024;
  KVStrategyResult r = select_kv_strategy(&cfg, ram, NULL);
  TEST_ASSERT(r.strategy == KV_FULL_F32, "36GB → full F32");
  TEST_ASSERT_EQ(r.max_seq_len, 4096, "full F32 uses full seq_len");
}

static void test_strategy_quant_i8(void) {
  Config cfg = {.dim = 4096,
                .hidden_dim = 11008,
                .n_layers = 32,
                .n_heads = 32,
                .n_kv_heads = 8,
                .vocab_size = 32000,
                .seq_len = 4096};

  /* 10 GB free RAM → should choose quantized I8 (K-3 threshold: GB_8 < ram ≤ GB_32) */
  tn_i64 ram = (tn_i64)10 * 1024 * 1024 * 1024;
  KVStrategyResult r = select_kv_strategy(&cfg, ram, NULL);
  TEST_ASSERT(r.strategy == KV_QUANT_I8, "10GB → quant I8");
  TEST_ASSERT_EQ(r.max_seq_len, 4096, "quant I8 uses full seq_len");
}

static void test_strategy_sliding_i8(void) {
  Config cfg = {.dim = 4096,
                .hidden_dim = 11008,
                .n_layers = 32,
                .n_heads = 32,
                .n_kv_heads = 8,
                .vocab_size = 32000,
                .seq_len = 4096};

  /* 6 GB free RAM → sliding window I8 (K-3 threshold: GB_5 < ram ≤ GB_8) */
  tn_i64 ram = (tn_i64)6 * 1024 * 1024 * 1024;
  KVStrategyResult r = select_kv_strategy(&cfg, ram, NULL);
  TEST_ASSERT(r.strategy == KV_SLIDING_I8, "6GB → sliding I8");
  TEST_ASSERT(r.max_seq_len <= 2048, "sliding I8 limits seq_len to window");
}

static void test_strategy_sliding_i4(void) {
  Config cfg = {.dim = 4096,
                .hidden_dim = 11008,
                .n_layers = 32,
                .n_heads = 32,
                .n_kv_heads = 8,
                .vocab_size = 32000,
                .seq_len = 4096};

  /* 512 MB free RAM → sliding window I4 */
  tn_i64 ram = (tn_i64)512 * 1024 * 1024;
  KVStrategyResult r = select_kv_strategy(&cfg, ram, NULL);
  TEST_ASSERT(r.strategy == KV_SLIDING_I4, "512MB → sliding I4");
  TEST_ASSERT(r.max_seq_len <= 1024, "sliding I4 limits to small window");
}

static void test_strategy_names(void) {
  TEST_ASSERT(strcmp(kv_strategy_name(KV_FULL_F32), "Full F32") == 0,
              "name: Full F32");
  TEST_ASSERT(strcmp(kv_strategy_name(KV_QUANT_I8), "Quantized I8") == 0,
              "name: Quantized I8");
  TEST_ASSERT(strcmp(kv_strategy_name(KV_SLIDING_I4), "Sliding Window I4") == 0,
              "name: Sliding Window I4");
}

static void test_strategy_short_seq_len(void) {
  /* Model with very short seq_len shouldn't be enlarged by sliding window */
  Config cfg = {.dim = 256,
                .hidden_dim = 512,
                .n_layers = 4,
                .n_heads = 4,
                .n_kv_heads = 2,
                .vocab_size = 1000,
                .seq_len = 128};

  tn_i64 ram = (tn_i64)2 * 1024 * 1024 * 1024;
  KVStrategyResult r = select_kv_strategy(&cfg, ram, NULL);
  TEST_ASSERT(r.max_seq_len <= 128, "short seq_len not enlarged");
}

static void test_get_free_ram(void) {
  tn_i64 ram = tn_get_free_ram();
  /* On Linux, this should return a positive value */
  TEST_ASSERT(ram > 0, "tn_get_free_ram returns positive on Linux");
  /* Sanity: should be at least 100 MB on any reasonable system */
  TEST_ASSERT(ram > 100 * 1024 * 1024, "at least 100MB available");
  /* The two reads take MemAvailable at different instants, and it moves
   * between them (1 run in 40 on a busy host failed an exact ram <= host),
   * so allow 5%; test_cgroup_mem_room checks the min() on fixtures. */
  tn_i64 host = tn_get_host_free_ram();
  TEST_ASSERT(host > 0 && ram <= host + host / 20, "free RAM does not exceed the host's");
#if defined(__APPLE__)
  /* macOS (2026-11-27): free RAM comes from the Mach VM counters; before
   * the fix it was _SC_PHYS_PAGES * page size, all of physical memory. */
  {
    long long phys_mac = (long long)sysconf(_SC_PHYS_PAGES) * (long long)sysconf(_SC_PAGESIZE);
    TEST_ASSERT(ram < phys_mac, "macOS: free RAM is less than physical RAM");
  }
#endif
#if defined(__FreeBSD__)
  /* FreeBSD (2026-11-25): free RAM comes from the vm.stats free, inactive
   * and laundry page counts, and is never all of physical memory, which a
   * running system with a kernel, wired pages and this process cannot
   * have free. Before the fix it returned _SC_PHYS_PAGES * page size, and
   * the second assertion failed. */
  long long phys = (long long)sysconf(_SC_PHYS_PAGES) * (long long)sysconf(_SC_PAGESIZE);
  unsigned int fc = 0;
  size_t len = sizeof(fc);
  TEST_ASSERT(sysctlbyname("vm.stats.vm.v_free_count", &fc, &len, NULL, 0) == 0 && fc > 0,
              "vm.stats.vm.v_free_count reads");
  TEST_ASSERT(ram < phys, "FreeBSD: free RAM is less than physical RAM");
#endif
}

/* The commit left below the available memory (Windows; the count is the
 * commit left, DAVROS_TEST_COMMIT_GAP the rest). A limit under 9 GiB put a
 * --parallel 4 server on a 135M model at 1024 tokens a request and a 4096
 * pool where 8192 and 32768 fitted it, and one of 12288 MiB cut Qwen2.5-7B
 * Q8_0's pool from 51488 positions to 36016 (2026-12-30): the sizing tier
 * and the share are the available memory's, and the commit bounds the room. */
static void test_strategy_commit_left(void) {
  Config q7 = {.dim = 3584, .hidden_dim = 18944, .n_layers = 28, .n_heads = 28,
               .n_kv_heads = 4, .vocab_size = 152064, .seq_len = 32768};
  Config small = {.dim = 576, .hidden_dim = 1536, .n_layers = 30, .n_heads = 9,
                  .n_kv_heads = 3, .vocab_size = 49152, .seq_len = 8192};
  const tn_i64 mb = (tn_i64)1 << 20, avail = 16000 * mb, kept = 512 * mb;
  const tn_i64 per = kv_strategy_bytes_per_token(&q7, NULL);
  const tn_i64 scratch = (tn_i64)spec_batch_scratch_bytes(&q7, NULL, 128);
  setenv("DAVROS_TEST_RECLAIM", "536870912", 1);
  setenv("DAVROS_TEST_COUNTS_MAPPED", "0", 1);
  kv_strategy_set_slots(4);

  /* 3 GiB of commit, 16000 MiB available: the small model whole. */
  tn_i64 C = 2900 * mb;
  char gap[32];
  snprintf(gap, sizeof(gap), "%lld", (long long)(avail - C));
  setenv("DAVROS_TEST_COMMIT_GAP", gap, 1);
  setenv("DAVROS_TEST_PENDING", "144703488", 1);    /* 138 MiB */
  TEST_ASSERT_EQ(select_kv_strategy_w(&small, C, 0, NULL).max_seq_len, 8192,
                 "a small model under a commit limit: the context the host's memory gives");
  TEST_ASSERT(kv_strategy_budget_tokens_w(&small, NULL, C - 360 * mb, 0) >= 32768,
              "a small model under a commit limit: a pool of four whole contexts");

  /* 12288 MiB of limit, the 7B's context made: 6565 MiB of commit left
   * and 13350 available with its file still to read in. The available
   * memory is the tighter bound, as with no limit. */
  setenv("DAVROS_TEST_PENDING", "7519338496", 1);   /* 7171 MiB */
  snprintf(gap, sizeof(gap), "%lld", (long long)((13350 - 6565) * mb));
  setenv("DAVROS_TEST_COMMIT_GAP", gap, 1);
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, 6565 * mb, 0),
                 (long long)(((13350 - 7171) * mb - scratch - kept) / per),
                 "a commit limit the pool is within takes nothing off it");

  /* 8192 MiB of limit, 6050 left at the load: the context leaves the pool
   * the commit of one context, and both fit. Asked for, or for one
   * request at a time, it takes what one context may. */
  C = 6050 * mb;
  snprintf(gap, sizeof(gap), "%lld", (long long)(avail - C));
  setenv("DAVROS_TEST_COMMIT_GAP", gap, 1);
  const tn_i64 ctx = select_kv_strategy_w(&q7, C, 0, NULL).max_seq_len;
  const tn_i64 pool = kv_strategy_budget_tokens_w(&q7, NULL, C - ctx * per, 0);
  TEST_ASSERT(ctx > 20000 && pool >= ctx && (ctx + pool) * per <= C - scratch - kept,
              "a context and a pool of one context fit the commit left");
  tn_i64 served = 0;
  KVRoom rm = kv_strategy_room(C);
  TEST_ASSERT(rm.avail == avail && rm.commit == C && rm.slots == 4, "the room's two figures");
  TEST_ASSERT_EQ(kv_strategy_size(&q7, NULL, rm, 0, &served).max_seq_len, (int)ctx,
                 "a served model's context: the same rule");
  TEST_ASSERT_EQ((long long)served, (long long)pool, "a served model's pool: beside its context");
  TEST_ASSERT_EQ(kv_strategy_size(&q7, NULL, rm, 32768, NULL).max_seq_len, (int)ctx,
                 "a served model's context asked for: cut to leave its pool's commit");
  kv_strategy_set_slots(1);
  TEST_ASSERT_EQ(select_kv_strategy_w(&q7, C, 0, NULL).max_seq_len, 32768,
                 "one request at a time: the whole context");
  kv_strategy_set_slots(4);
  KVStrategyOptions ask = {.ctx_size = 32768};
  kv_strategy_set_options(&ask);
  TEST_ASSERT_EQ(select_kv_strategy_w(&q7, C, 0, NULL).max_seq_len, 32768,
                 "--ctx-size: the context asked for");
  kv_strategy_set_options(NULL);
  kv_strategy_set_slots(1);
  setenv("DAVROS_TEST_COMMIT_GAP", "0", 1);
  unsetenv("DAVROS_TEST_PENDING");
  unsetenv("DAVROS_TEST_COUNTS_MAPPED");
  unsetenv("DAVROS_TEST_RECLAIM");
}

#if defined(_WIN32)
/* Sets the limits of job (flags 0: none); 0 when it cannot. */
static int job_limit(HANDLE job, DWORD flags, tn_i64 bytes) {
  JOBOBJECT_EXTENDED_LIMIT_INFORMATION li;
  memset(&li, 0, sizeof(li));
  li.BasicLimitInformation.LimitFlags = flags;
  if (flags == JOB_OBJECT_LIMIT_PROCESS_MEMORY) li.ProcessMemoryLimit = (SIZE_T)bytes;
  if (flags == JOB_OBJECT_LIMIT_JOB_MEMORY) li.JobMemoryLimit = (SIZE_T)bytes;
  return SetInformationJobObject(job, JobObjectExtendedLimitInformation, &li, sizeof(li)) != 0;
}

static tn_i64 private_bytes(void) {
  PROCESS_MEMORY_COUNTERS_EX pc;
  if (!GetProcessMemoryInfo(GetCurrentProcess(), (PROCESS_MEMORY_COUNTERS *)&pc, sizeof(pc)))
    return -1;
  return (tn_i64)pc.PrivateUsage;
}

/* Whether the free count is the available memory, to the byte (read
 * between two reads of the host's that agree): no commit limit bounds it. */
static int count_is_available(void) {
  tn_i64 h1 = -1, f = -2, h2 = -3;
  for (int i = 0; i < 1000 && !(h1 == h2 && f == h1); i++) {
    h1 = tn_get_host_free_ram();
    f = tn_get_free_ram();
    h2 = tn_get_host_free_ram();
  }
  return h1 == h2 && f == h1;
}

/* Whether the commit left is 64 MiB or more above the available memory:
 * the count is still the available memory with that much committed. */
static int commit_past_available(void) {
  void *p = VirtualAlloc(NULL, (SIZE_T)64 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  const int yes = p && count_is_available();
  if (p) VirtualFree(p, 0, MEM_RELEASE);
  return yes;
}

/* What the free count falls by while 256 MiB are committed and not
 * touched; -1 when they cannot be committed. */
static tn_i64 untouched_commit_takes(void) {
  const tn_i64 before = tn_get_free_ram();
  void *p = VirtualAlloc(NULL, (SIZE_T)256 << 20, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
  if (!p) return -1;
  const tn_i64 took = before - tn_get_free_ram();
  VirtualFree(p, 0, MEM_RELEASE);
  return took;
}

/* 4-78: Windows charges every allocation against a commit limit at the
 * call, touched or not, and the free count was available physical memory
 * alone. A --parallel 4 server on Qwen2.5-7B Q8_0 in a job object with a
 * 12300 MiB limit and 27598 MiB available (2026-12-29) sized a 16558 MiB
 * pool, could not allocate it and ran one request at a time. The count is
 * now bounded by the commit left (a job's per-process limit, its job-wide
 * limit, the system's). A mapped file takes no commit, so the bytes still
 * to be read in come off the room only as far as the available memory
 * past the commit left does not hold them. This process stays in the job,
 * with no limit, when the test is over: it is main()'s last test, and
 * ctest and `make test` run each test binary as a process of its own. */
static void test_win_commit_room(void) {
  unsetenv("DAVROS_TEST_COMMIT_GAP");   /* main()'s: this test reads the host's */
  const tn_i64 mb = (tn_i64)1 << 20, L = 2048 * mb, slack = 16 * mb;
  if (tn_get_free_ram() < 2 * L) {
    printf("  (skipped: under 4 GiB free)\n");
    return;
  }
  HANDLE job = CreateJobObjectA(NULL, NULL);
  const int in_job = job &&
                     job_limit(job, JOB_OBJECT_LIMIT_PROCESS_MEMORY, private_bytes() + L) &&
                     AssignProcessToJobObject(job, GetCurrentProcess());
  TEST_ASSERT(in_job, "Windows: this process is in a job with a per-process commit limit");
  if (!in_job) return;
  const tn_i64 f = tn_get_free_ram();
  TEST_ASSERT(f < L + slack && f > L - slack,
              "Windows: a job's per-process commit limit bounds the count");

  /* Commit that nothing touched comes off, as it does off the limit. */
  tn_i64 took = untouched_commit_takes();
  TEST_ASSERT(took > 256 * mb - slack && took < 256 * mb + slack,
              "Windows: 256 MiB committed and not touched come off the count");

  /* A mapped file still to be read in takes no commit: with over 2 GiB of
   * available memory past the commit left, none of its 8 MiB comes off
   * the room (a 1 GiB reserve makes the room the bound, not the share). */
  Config small = {.dim = 576, .hidden_dim = 1536, .n_layers = 30, .n_heads = 9,
                  .n_kv_heads = 3, .vocab_size = 49152, .seq_len = 8192};
  const size_t n = 8 << 20;
  static char path[512], block[1 << 16];
  snprintf(path, sizeof(path), "%s", tn_test_tmp("tn_test_kv_commit.bin"));
  FILE *fp = fopen(path, "wb");
  int ok = fp != NULL;
  for (size_t o = 0; ok && o < n; o += sizeof(block))
    ok = fwrite(block, 1, sizeof(block), fp) == sizeof(block);
  if (fp) fclose(fp);
  setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);   /* the file fits: left for the read-in */
  MappedFile mf;
  ok = ok && mapped_file_open(&mf, path) == TN_OK;
  unsetenv("DAVROS_TEST_FREE_RAM");
  TEST_ASSERT(ok && mapped_file_pending_bytes() == (long long)n,
              "Windows: a mapped file waits for the read-in");
  setenv("DAVROS_TEST_RECLAIM", "1073741824", 1);
  const tn_i64 others = (tn_i64)spec_batch_scratch_bytes(&small, NULL, 128) + 1024 * mb;
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&small, NULL, f, 0),
                 (long long)((f - others) / kv_strategy_bytes_per_token(&small, NULL)),
                 "Windows: a file the available memory past the commit left holds takes no room");
  unsetenv("DAVROS_TEST_RECLAIM");
  if (ok) mapped_file_close(&mf);
  remove(path);

  TEST_ASSERT(job_limit(job, JOB_OBJECT_LIMIT_JOB_MEMORY, private_bytes() + L),
              "Windows: the job's limit is made job-wide");
  const tn_i64 fj = tn_get_free_ram();
  TEST_ASSERT(fj < L + slack && fj > L - slack,
              "Windows: a job-wide commit limit bounds the count");
  took = untouched_commit_takes();
  TEST_ASSERT(took > 256 * mb - slack && took < 256 * mb + slack,
              "Windows: 256 MiB committed and not touched come off a job-wide limit's count");

  /* A limit under what is committed: nothing left, which is not 0, since
   * --serve-model's budget reads 0 as no limit. */
  TEST_ASSERT(job_limit(job, JOB_OBJECT_LIMIT_PROCESS_MEMORY, private_bytes() / 2),
              "Windows: the job's limit is made less than the private bytes");
  const tn_i64 none = tn_get_free_ram();
  job_limit(job, 0, 0);
  TEST_ASSERT_EQ((long long)none, 1, "Windows: no commit left reads as 1 byte, not 0");

  /* "No limit" set as the largest limit there is. */
  TEST_ASSERT(job_limit(job, JOB_OBJECT_LIMIT_PROCESS_MEMORY, -1) && tn_get_free_ram() > 2 * L,
              "Windows: a per-process limit of SIZE_MAX takes nothing off the count");
  TEST_ASSERT(job_limit(job, JOB_OBJECT_LIMIT_JOB_MEMORY, -1) && tn_get_free_ram() > 2 * L,
              "Windows: a job-wide limit of SIZE_MAX takes nothing off the count");

  /* No limit: the count is the host's again, to the byte, until the
   * system's own commit runs short of it. Untouched commit takes the
   * system's available commit 2 GiB under the available memory. */
  TEST_ASSERT(job_limit(job, 0, 0), "Windows: the job's limit is lifted");
  MEMORYSTATUSEX ms;
  ms.dwLength = sizeof(ms);
  GlobalMemoryStatusEx(&ms);
  tn_i64 host = (tn_i64)ms.ullAvailPhys, spare = (tn_i64)ms.ullAvailPageFile - host;
  if (spare > 1024 * mb) {
    TEST_ASSERT(count_is_available(),
                "Windows: without a limit the count is the available memory, to the byte");
  } else {
    printf("  (skipped: the system's commit left is within 1 GiB of the available memory)\n");
  }
  void *p = NULL;
  if (spare > -2048 * mb) {
    p = VirtualAlloc(NULL, (SIZE_T)(spare + 2048 * mb), MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
    if (!p) {
      printf("  (skipped: the system's commit cannot be taken down to the available memory)\n");
      return;
    }
  }
  const tn_i64 fs = tn_get_free_ram();
  host = tn_get_host_free_ram();
  TEST_ASSERT(fs < host - 1024 * mb, "Windows: the system's available commit bounds the count");
  if (p) VirtualFree(p, 0, MEM_RELEASE);
}
#endif

#if defined(__linux__)
/* Writes text to root/rel/name, the directories made. */
static void put_cg(const char *root, const char *rel, const char *name, const char *text) {
  char p[700];
  snprintf(p, sizeof(p), "%s%s", root, rel);
  for (char *c = p + strlen(root) + 1; *c; c++)
    if (*c == '/') { *c = '\0'; mkdir(p, 0700); *c = '/'; }
  mkdir(p, 0700);
  snprintf(p, sizeof(p), "%s%s/%s", root, rel, name);
  FILE *f = fopen(p, "w");
  if (f) { fputs(text, f); fclose(f); }
}
#endif

/* cgroup v2 limits (2026-11-25): a server in a systemd scope with
 * MemoryMax=16G on a 62 GB host must see 16 GB less what the scope uses,
 * not the host's MemAvailable. A fixture tree stands in for
 * /sys/fs/cgroup. */
static void test_cgroup_mem_room(void) {
#if defined(__linux__)
  char root[600];
  snprintf(root, sizeof(root), "%s", tn_test_tmp("cg-fixture"));
  mkdir(root, 0700);
  /* The scope: 16 GiB max, 3 GiB current of which 1 GiB is page cache
   * and 0.5 GiB of that shmem (an integrated GPU's buffers). Its parent:
   * no limit. The slice above: 12 GiB max, 1 GiB current. */
  put_cg(root, "/u.slice", "memory.max", "12884901888\n");
  put_cg(root, "/u.slice", "memory.current", "1073741824\n");
  put_cg(root, "/u.slice", "memory.stat", "anon 0\nfile 0\nshmem 0\n");
  put_cg(root, "/u.slice/app", "memory.max", "max\n");
  put_cg(root, "/u.slice/app", "memory.current", "3221225472\n");
  put_cg(root, "/u.slice/app/s.scope", "memory.max", "17179869184\n");
  put_cg(root, "/u.slice/app/s.scope", "memory.current", "3221225472\n");
  put_cg(root, "/u.slice/app/s.scope", "memory.stat",
         "anon 2147483648\nfile 1073741824\nshmem 536870912\n");
  tn_i64 room = tn_cgroup_mem_room(root, "/u.slice/app/s.scope");
  TEST_ASSERT(room == (tn_i64)11 * 1024 * 1024 * 1024, "the slice's 11 GiB left is the least");
  put_cg(root, "/u.slice", "memory.max", "max\n");
  room = tn_cgroup_mem_room(root, "/u.slice/app/s.scope");
  TEST_ASSERT(room == (tn_i64)16 * 1024 * 1024 * 1024 - (tn_i64)3 * 1024 * 1024 * 1024 + 536870912,
              "the scope: 16 - 3 GiB plus its reclaimable cache (file less shmem)");
  put_cg(root, "/u.slice/app/s.scope", "memory.max", "max\n");
  TEST_ASSERT(tn_cgroup_mem_room(root, "/u.slice/app/s.scope") == -1, "no limit anywhere: -1");
#else
  TEST_ASSERT(tn_cgroup_mem_room("/", "/") == -1, "no cgroups here: -1");
#endif
}

/* ================================================================
 * TEST: RAM safety-cap head_dim fix for MoE/hybrid architectures
 * (GitHub issue #32 — qwen3moe segfaulted after the loader fix because
 * this safety cap used config_head_dim(cfg)==dim/n_heads, which silently
 * underestimates the real per-head KV dimension for qwen35/qwen3moe
 * architectures where it's independent of dim/n_heads and comes from
 * GGUF's attention.key_length instead — see kv_strategy.c/.h).
 *
 * Modeled directly on the reported repro: Qwen3-30B-A3B has dim=2048,
 * n_heads=32 (naive head_dim=64) but real head_dim=128 (2x). At a RAM
 * level where the true cache barely fits but the naive one would let it
 * grow to 2x that size, the fix must clamp using the true head_dim.
 * ================================================================ */

static void test_strategy_moe_head_dim_safety_cap(void) {
  Config cfg = {.dim = 2048,
                .hidden_dim = 6144,
                .n_layers = 48,
                .n_heads = 32,      /* naive head_dim = 2048/32 = 64 */
                .n_kv_heads = 4,
                .vocab_size = 151936,
                .seq_len = 40960};  /* native context, matches the real file */

  MoEConfig mc;
  memset(&mc, 0, sizeof(mc));
  mc.is_moe = true;
  mc.has_qk_norm = true;   /* qwen3moe */
  mc.attn_head_dim = 128;  /* real head_dim, from attention.key_length */

  /* 8.5 GB free: passes the KV_QUANT_I8 tier threshold (full seq_len
   * before the safety cap), but tight enough that the safety cap must
   * actually reduce max_seq_len once the TRUE (128) head_dim is used.
   * (The double multiplication must happen before the cast to tn_i64 --
   * (tn_i64)8.5 truncates to 8 first, silently landing in the wrong RAM
   * tier entirely.) */
  tn_i64 ram = (tn_i64)(8.5 * 1024.0 * 1024.0 * 1024.0);

  KVStrategyResult without_fix = select_kv_strategy(&cfg, ram, NULL);
  KVStrategyResult with_fix    = select_kv_strategy(&cfg, ram, &mc);

  /* Without the real head_dim, the safety cap underestimates cost and
   * doesn't clamp at all here -- reproducing the unsafe pre-fix behavior
   * (this assertion documents the bug, not just checks the fix). */
  TEST_ASSERT_EQ(without_fix.max_seq_len, 40960,
                 "pre-fix behavior: naive head_dim under-clamps to full seq_len");

  /* With the real head_dim, the cap must actually reduce max_seq_len --
   * the direct, observable signature of the fix. */
  TEST_ASSERT(with_fix.max_seq_len < 40960,
              "fixed: real head_dim clamps below native seq_len");

  /* The critical safety property: an allocation sized with the TRUE
   * head_dim at with_fix.max_seq_len must fit within the 60% budget --
   * i.e. this max_seq_len is actually safe to allocate, not just smaller
   * than before. */
  double true_kv_bytes = (double)cfg.n_layers * mc.attn_head_dim
                        * cfg.n_kv_heads * 2.0 * sizeof(float)
                        * (double)with_fix.max_seq_len;
  double budget = (double)ram * 0.6;
  char msg[160];
  snprintf(msg, sizeof(msg),
           "clamped max_seq_len=%d gives a real KV cache (%.2f GB) within the 60%% budget (%.2f GB)",
           with_fix.max_seq_len, true_kv_bytes / 1e9, budget / 1e9);
  TEST_ASSERT(true_kv_bytes <= budget * 1.01 /* float rounding slack */, msg);

  /* And confirm the UNFIXED number really would have exceeded budget --
   * proving this test scenario genuinely reproduces the OOM risk. */
  double unsafe_kv_bytes = (double)cfg.n_layers * mc.attn_head_dim
                          * cfg.n_kv_heads * 2.0 * sizeof(float)
                          * (double)without_fix.max_seq_len;
  TEST_ASSERT(unsafe_kv_bytes > budget,
              "pre-fix max_seq_len would have exceeded the RAM budget (the real bug)");
}

/* 5-161: the KV context cap (--kv-ram-fraction of the free count) is
 * bounded by the true room, the free count less the mapped weight pages it
 * holds as free. Gemma 4 31B Q4_K_M on a 30 GB c7i (2026-12-08): GGUF rows
 * read 25.4 GB free with all 17.1 GB of the file mapped, so 60% of it
 * (15.2 GB) is past the 8.3 GB the weights leave, and filling that context
 * evicted the weights (0.0077 tok/s); x8 reads 11.85 GB free with 3.9 GB
 * still mapped, and 60% of it (7.1 GB) is within the 7.95 GB left: master's
 * cap stands. */
static void test_strategy_mapped_weights(void) {
  Config cfg = {.dim = 5376, .hidden_dim = 21504, .n_layers = 60, .n_heads = 32,
                .n_kv_heads = 16, .vocab_size = 262144, .seq_len = 131072};
  const tn_i64 mb = (tn_i64)1 << 20;
  const tn_i64 F_rows = 25400 * mb, M_rows = 17100 * mb;
  const tn_i64 F_x8 = 11850 * mb, M_x8 = 3900 * mb;
  /* The reserve pinned at the c7i's 213 MiB: the host's own, from its live
   * watermarks, would move the x8 bound under the cap on a boosted host. */
  setenv("DAVROS_TEST_RECLAIM", "223346688", 1);
  KVStrategyResult rows = select_kv_strategy_w(&cfg, F_rows, M_rows, NULL);
  KVStrategyResult rows_old = select_kv_strategy_ex(&cfg, F_rows, NULL, NULL);
  KVStrategyResult x8 = select_kv_strategy_w(&cfg, F_x8, M_x8, NULL);
  KVStrategyResult x8_old = select_kv_strategy_ex(&cfg, F_x8, NULL, NULL);
  const tn_i64 per = kv_strategy_bytes_per_token(&cfg, NULL);
  /* Besides the weights the true room leaves out the largest pass's
   * scratch and what reclaim keeps free (5-177). */
  const tn_i64 others = (tn_i64)spec_batch_scratch_bytes(&cfg, NULL, 128) + kv_reclaim_reserve();
  (void)per; (void)others;   /* read by the Linux-only checks */
#if defined(__linux__)
  TEST_ASSERT(rows.max_seq_len == (int)((F_rows - M_rows - others) / per) &&
                  rows.max_seq_len < rows_old.max_seq_len,
              "GGUF rows: the context is cut to the room the mapped weights leave");
#endif
  TEST_ASSERT(x8.strategy == x8_old.strategy && x8.max_seq_len == x8_old.max_seq_len,
              "x8: within the room, the context is the --kv-ram-fraction cap as before");
  TEST_ASSERT(rows.strategy == rows_old.strategy, "the tier is the free count's, as before");
  KVStrategyResult none = select_kv_strategy_w(&cfg, F_x8, 0, NULL);
  TEST_ASSERT(none.max_seq_len == x8_old.max_seq_len, "no weights mapped: as before");
#if defined(__linux__)
  TEST_ASSERT(kv_strategy_mapped() == 0, "no weights published in this test");
  kv_strategy_add_mapped(M_rows);
  TEST_ASSERT(kv_strategy_budget_tokens(&cfg, NULL, F_rows) == (F_rows - M_rows - others) / per,
              "the parallel KV budget is bounded by the room too");
  TEST_ASSERT(select_kv_strategy(&cfg, F_rows, NULL).max_seq_len == rows.max_seq_len,
              "select_kv_strategy bounds by the published mapped bytes");
  kv_strategy_add_mapped(-M_rows);
#endif
  unsetenv("DAVROS_TEST_RECLAIM");
}

/* 5-177: the true room also leaves out the largest pass's scratch and what
 * reclaim keeps free, and counts the mapped read set as the OS holds it
 * (the loader's 2 MiB granules). Fixed inputs, the reserve pinned at the
 * c7i's 213 MiB (DAVROS_TEST_RECLAIM). Gemma 4 31B x8 on the 30.8 GiB c7i
 * read 11.2 to 11.6 GiB free and holds 4400 MiB of the file: at 11.5 GiB
 * the bound cuts master's 60% cap (whose 4,150 tokens paged one run in
 * seven), which the weights alone (5-161) did not. Where the
 * weights fit easily the cap is master's to the token: the same model with
 * 50 GB free (a c7i.8xlarge's room), and arnold's 62 GB host (48 GB free)
 * with Qwen3-30B-A3B's few mapped bytes. */
static void test_strategy_true_room_terms(void) {
  Config g4 = {.dim = 5376, .hidden_dim = 21504, .n_layers = 60, .n_heads = 32,
               .n_kv_heads = 16, .vocab_size = 262144, .seq_len = 131072};
  Config q30 = {.dim = 2048, .hidden_dim = 6144, .n_layers = 48, .n_heads = 32,
                .n_kv_heads = 4, .vocab_size = 151936, .seq_len = 40960};
  const tn_i64 mb = (tn_i64)1 << 20;
  setenv("DAVROS_TEST_RECLAIM", "223346688", 1);   /* 213 MiB */
  const tn_i64 F_c7i = 11500 * mb, M_c7i = 4400 * mb;
  KVStrategyResult cut = select_kv_strategy_w(&g4, F_c7i, M_c7i, NULL);
  KVStrategyResult cut_old = select_kv_strategy_ex(&g4, F_c7i, NULL, NULL);
  KVStrategyResult big = select_kv_strategy_w(&g4, 50000 * mb, M_c7i, NULL);
  KVStrategyResult big_old = select_kv_strategy_ex(&g4, 50000 * mb, NULL, NULL);
  KVStrategyResult arn = select_kv_strategy_w(&q30, 48000 * mb, 1500 * mb, NULL);
  KVStrategyResult arn_old = select_kv_strategy_ex(&q30, 48000 * mb, NULL, NULL);
#if defined(__linux__)
  const tn_i64 room = F_c7i - M_c7i - (tn_i64)spec_batch_scratch_bytes(&g4, NULL, 128) -
                      223346688;
  TEST_ASSERT(cut.max_seq_len == (int)(room / kv_strategy_bytes_per_token(&g4, NULL)) &&
                  cut.max_seq_len < cut_old.max_seq_len,
              "30 GB c7i, Gemma 4 x8: cut to the room the weights, scratch and reserve leave");
  setenv("DAVROS_TEST_RECLAIM", "0", 1);
  TEST_ASSERT(select_kv_strategy_w(&g4, F_c7i, 3900 * mb, NULL).max_seq_len ==
                  cut_old.max_seq_len,
              "5-161 count (the tensor bytes, no reserve): master's cap stood there");
#else
  (void)cut; (void)cut_old;
#endif
  TEST_ASSERT(big.max_seq_len == big_old.max_seq_len && big.strategy == big_old.strategy,
              "a c7i.8xlarge's room: master's cap");
  TEST_ASSERT(arn.max_seq_len == arn_old.max_seq_len && arn.strategy == arn_old.strategy,
              "arnold's room with Qwen3-30B-A3B: master's cap");
  unsetenv("DAVROS_TEST_RECLAIM");
}

/* 4-75: the bound is applied where the free count goes on holding a mapped
 * file's pages once they are read (Linux, FreeBSD; DAVROS_TEST_COUNTS_MAPPED
 * stands in for the platform) and nowhere else. Qwen2.5-7B Q8_0 on a 32 GiB
 * FreeBSD host (2026-12-27): the server's pool was sized at a count of 9690
 * MiB with the model's 7723 MiB mapped and inactive inside it; 60% of the
 * count (5814 MiB, 53157 positions) was past the 1940 MiB the file leaves,
 * FreeBSD freed the file's pages for the pool and start-up read 7255 MiB
 * back from disk. */
static void test_strategy_count_holds_mapped(void) {
  Config q7 = {.dim = 3584, .hidden_dim = 18944, .n_layers = 28, .n_heads = 28,
               .n_kv_heads = 4, .vocab_size = 152064, .seq_len = 32768};
  Config small = {.dim = 576, .hidden_dim = 1536, .n_layers = 30, .n_heads = 9,
                  .n_kv_heads = 3, .vocab_size = 49152, .seq_len = 8192};
  const tn_i64 mb = (tn_i64)1 << 20;
  const tn_i64 F = 9690 * mb, M = 7723 * mb;
  const tn_i64 per = kv_strategy_bytes_per_token(&q7, NULL);
  const tn_i64 cap = (tn_i64)((double)F * (double)KV_DEFAULT_RAM_FRACTION) / per;
  TEST_ASSERT(kv_strategy_mapped() == 0, "no weights published in this test");
  setenv("DAVROS_TEST_RECLAIM", "702545920", 1);   /* 670 MiB: FreeBSD's v_free_target there */
  /* The reserve is the platform's (0 where none is measured). */
  const tn_i64 others = (tn_i64)spec_batch_scratch_bytes(&q7, NULL, 128) + kv_reclaim_reserve();

  /* A count that holds the file: the pool is what the file leaves. */
  setenv("DAVROS_TEST_COUNTS_MAPPED", "1", 1);
  TEST_ASSERT(kv_strategy_counts_mapped() == 1, "count holds mapped pages: the loader publishes");
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, F, M),
                 (long long)((F - M - others) / per),
                 "count holds mapped pages: the pool is the room the file leaves");
  TEST_ASSERT(kv_strategy_budget_tokens_w(&q7, NULL, F, M) < cap / 2,
              "count holds mapped pages: far under the 60% share");
  /* A small model in the same room, and the same model in a large one, are
   * within the room: the 60% share to the token. */
  const tn_i64 small_cap = (tn_i64)((double)F * (double)KV_DEFAULT_RAM_FRACTION) /
                           kv_strategy_bytes_per_token(&small, NULL);
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&small, NULL, F, 138 * mb),
                 (long long)small_cap, "a 138 MiB model in that room: the 60% share");
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, 28000 * mb, M),
                 (long long)((tn_i64)((double)(28000 * mb) * (double)KV_DEFAULT_RAM_FRACTION) /
                             per),
                 "the 7.7 GiB model in a 28 GiB room: the 60% share");
  TEST_ASSERT(select_kv_strategy_w(&small, F, 138 * mb, NULL).max_seq_len ==
                  select_kv_strategy_ex(&small, F, NULL, NULL).max_seq_len,
              "a 138 MiB model in that room: its context as before");

  /* A count that drops the file's pages as they are read: no bound. */
  setenv("DAVROS_TEST_COUNTS_MAPPED", "0", 1);
  TEST_ASSERT(kv_strategy_counts_mapped() == 0, "count drops read pages: nothing to publish");
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, F, M), (long long)cap,
                 "count drops read pages: the 60% share, no term");

  /* This platform's own rule. */
  unsetenv("DAVROS_TEST_COUNTS_MAPPED");
#if defined(__linux__) || defined(__FreeBSD__)
  TEST_ASSERT(kv_strategy_counts_mapped() == 1, "Linux, FreeBSD: the count holds mapped pages");
  TEST_ASSERT_EQ((long long)kv_reclaim_reserve(), 702545920LL,
                 "Linux, FreeBSD: what reclaim keeps free comes off too");
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, F, M),
                 (long long)((F - M - others) / per),
                 "Linux, FreeBSD: the pool is the room the file leaves");
#else
  TEST_ASSERT(kv_strategy_counts_mapped() == 0, "Windows, illumos, macOS: no term");
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, F, M), (long long)cap,
                 "Windows, illumos, macOS: the 60% share");
#endif
  unsetenv("DAVROS_TEST_RECLAIM");
#if defined(__FreeBSD__)
  /* The reserve this host reads: the free target and 256 MiB over it. A
   * context that leaves the target alone ends the load under it, and the
   * file is read from disk again (2026-12-28: 5 of 16 starts). */
  unsigned int target = 0;
  size_t len = sizeof(target);
  TEST_ASSERT(sysctlbyname("vm.stats.vm.v_free_target", &target, &len, NULL, 0) == 0 && target > 0,
              "FreeBSD: vm.stats.vm.v_free_target reads");
  TEST_ASSERT_EQ((long long)kv_reclaim_reserve(),
                 (long long)target * (long long)sysconf(_SC_PAGESIZE) + 256 * (long long)mb,
                 "FreeBSD: the reserve is the free target and 256 MiB over it");
#endif
}

/* 4-75 on Windows and illumos: their free count drops a mapped file's pages
 * as they are read, and start-up reads the files in only after it has sized
 * the KV cache, so at the sizing the count still holds what the read-in will
 * take (mapped_file_pending_bytes; DAVROS_TEST_PENDING stands in for the
 * platform and the figure). Qwen2.5-7B Q8_0 on a 32 GiB Windows host
 * (2026-12-28): the server's pool was 60864 positions (6657 MiB), 60% of a
 * count of 11095 MiB, with the 7723 MiB file less its 552 MiB token table
 * still to read: past the 3924 MiB those leave, and start-up read 7218 MiB
 * of a file that was in memory back from disk. */
static void test_strategy_count_drops_mapped(void) {
  Config q7 = {.dim = 3584, .hidden_dim = 18944, .n_layers = 28, .n_heads = 28,
               .n_kv_heads = 4, .vocab_size = 152064, .seq_len = 32768};
  Config small = {.dim = 576, .hidden_dim = 1536, .n_layers = 30, .n_heads = 9,
                  .n_kv_heads = 3, .vocab_size = 49152, .seq_len = 8192};
  const tn_i64 mb = (tn_i64)1 << 20;
  const tn_i64 F = 11095 * mb, P = 7171 * mb;
  char pending[32];
  snprintf(pending, sizeof(pending), "%lld", (long long)P);
  const tn_i64 per = kv_strategy_bytes_per_token(&q7, NULL);
  const tn_i64 per_small = kv_strategy_bytes_per_token(&small, NULL);
  const tn_i64 cap = (tn_i64)((double)F * (double)KV_DEFAULT_RAM_FRACTION) / per;
  const tn_i64 scratch = (tn_i64)spec_batch_scratch_bytes(&q7, NULL, 128);
  TEST_ASSERT(kv_strategy_mapped() == 0, "no weights published in this test");
  setenv("DAVROS_TEST_RECLAIM", "0", 1);
  setenv("DAVROS_TEST_COUNTS_MAPPED", "0", 1);

  /* Before the read-in: the pool is what the bytes still to read leave,
   * whatever the loader published. */
  setenv("DAVROS_TEST_PENDING", pending, 1);
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, F, 0),
                 (long long)((F - P - scratch) / per),
                 "bytes still to read in: the pool is the room they leave");
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, F, 5000 * mb),
                 (long long)((F - P - scratch) / per),
                 "bytes still to read in: the published bytes are not the term");
  TEST_ASSERT(kv_strategy_budget_tokens_w(&q7, NULL, F, 0) < cap * 2 / 3,
              "bytes still to read in: well under the 60% share");
  TEST_ASSERT(select_kv_strategy_w(&q7, 9000 * mb, 0, NULL).max_seq_len ==
                  (int)((9000 * mb - P - scratch) / per),
              "bytes still to read in: the context is cut to that room too");
  /* The same model in a large room, and a small model in this one, are
   * within the room: the 60% share to the token. */
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, 28000 * mb, 0),
                 (long long)((tn_i64)((double)(28000 * mb) * (double)KV_DEFAULT_RAM_FRACTION) /
                             per),
                 "the 7.7 GiB model in a 28 GiB room: the 60% share");
  setenv("DAVROS_TEST_PENDING", "144703488", 1);   /* 138 MiB */
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&small, NULL, F, 0),
                 (long long)((tn_i64)((double)F * (double)KV_DEFAULT_RAM_FRACTION) / per_small),
                 "a 138 MiB model in that room: the 60% share");
  TEST_ASSERT(select_kv_strategy_w(&small, F, 0, NULL).max_seq_len ==
                  select_kv_strategy_ex(&small, F, NULL, NULL).max_seq_len,
              "a 138 MiB model in that room: its context as before");

  /* What the OS keeps free comes off with them (Windows: 512 MiB). */
  setenv("DAVROS_TEST_PENDING", pending, 1);
  setenv("DAVROS_TEST_RECLAIM", "536870912", 1);
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, F, 0),
                 (long long)((F - P - scratch - 512 * mb) / per),
                 "bytes still to read in: the reserve comes off the room too");
  setenv("DAVROS_TEST_RECLAIM", "0", 1);

  /* Once the files are read in the count has dropped by them: no term. */
  setenv("DAVROS_TEST_PENDING", "0", 1);
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, F - P, P),
                 (long long)((tn_i64)((double)(F - P) * (double)KV_DEFAULT_RAM_FRACTION) / per),
                 "read in: the 60% share of the count, which no longer holds the file");

  /* This platform's own rule and reserve. */
  unsetenv("DAVROS_TEST_COUNTS_MAPPED");
  unsetenv("DAVROS_TEST_PENDING");
  unsetenv("DAVROS_TEST_RECLAIM");
#if defined(_WIN32) || defined(__sun)
  /* A real mapping left for the read-in comes off the room, and nothing
   * once it is read in: in a count of twice the file, the scratch and the
   * reserve, the room is what the three leave. */
  const size_t n = 8 << 20;
  static char path[512], block[1 << 16];
  snprintf(path, sizeof(path), "%s", tn_test_tmp("tn_test_kv_pending.bin"));
  FILE *f = fopen(path, "wb");
  int ok = f != NULL;
  for (size_t o = 0; ok && o < n; o += sizeof(block))
    ok = fwrite(block, 1, sizeof(block), f) == sizeof(block);
  if (f) fclose(f);
  setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);   /* the file fits: left for the read-in */
  MappedFile mf;
  ok = ok && mapped_file_open(&mf, path) == TN_OK;
  unsetenv("DAVROS_TEST_FREE_RAM");
  TEST_ASSERT(ok && mapped_file_pending_bytes() == (long long)n,
              "Windows, illumos: a mapped file waits for the read-in");
  const tn_i64 reserve = kv_reclaim_reserve();
#if defined(_WIN32)
  TEST_ASSERT_EQ((long long)reserve, 512LL << 20, "Windows: the reserve is 512 MiB");
#else
  TEST_ASSERT(reserve > 0, "illumos: the reserve is lotsfree");
#endif
  const tn_i64 others = (tn_i64)spec_batch_scratch_bytes(&small, NULL, 128) + reserve;
  const tn_i64 X = 2 * ((tn_i64)n + others);
  const tn_i64 share = (tn_i64)((double)X * (double)KV_DEFAULT_RAM_FRACTION);
  const tn_i64 after = X - others < share ? X - others : share;
#if defined(_WIN32)
  /* Where the commit left is under the available memory (a job's limit, a
   * host with no page file), the memory past it holds the file
   * (test_win_commit_room). */
  if (!commit_past_available())
    printf("  (skipped: the commit left is under the available memory)\n");
  else
#endif
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&small, NULL, X, 0),
                 (long long)((X - (tn_i64)n - others) / per_small),
                 "Windows, illumos: the bytes still to read in come off the room");
  mapped_file_read_in();
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&small, NULL, X, 0),
                 (long long)(after / per_small),
                 "Windows, illumos: nothing of the file comes off once it is read in");
  if (ok) mapped_file_close(&mf);
  remove(path);
#elif defined(__linux__) || defined(__FreeBSD__)
  /* Their counts hold the file: the term is the published bytes, and a
   * figure of bytes to read in is not used. */
  setenv("DAVROS_TEST_PENDING", pending, 1);
  setenv("DAVROS_TEST_RECLAIM", "0", 1);
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, F, 0), (long long)cap,
                 "Linux, FreeBSD: the bytes to read in are not their term");
  unsetenv("DAVROS_TEST_PENDING");
#endif
  unsetenv("DAVROS_TEST_RECLAIM");
}

/* 4-75: the mapped term is bounded by what the count can hold of the file
 * (DAVROS_TEST_MAPPED_CAP stands in for FreeBSD's inactive and laundry
 * pages). FreeBSD's count is free + inactive + laundry: a file whose pages
 * are active was never in it. Qwen2.5-7B Q8_0 (2026-12-28) after `sha256`
 * of its file, 11225 MiB counted with 406 MiB inactive: the term took the
 * 7188 MiB off again and the context was 11583 tokens, with 7.9 GiB left
 * free; master gave 32768 and read nothing back either. */
/* Runs fn with stderr sent to a temporary file and returns how often
 * `needle` stands in what it printed there (-1: no temporary file). */
static int stderr_count(void (*fn)(void), const char *needle) {
  static char buf[8192];
  FILE *t = tmpfile();
  if (!t) return -1;
  fflush(stderr);
#if defined(_WIN32)
  const int saved = _dup(2);
  _dup2(_fileno(t), 2);
  fn();
  fflush(stderr);
  _dup2(saved, 2);
  _close(saved);
#else
  const int saved = dup(2);
  dup2(fileno(t), 2);
  fn();
  fflush(stderr);
  dup2(saved, 2);
  close(saved);
#endif
  rewind(t);
  const size_t n = fread(buf, 1, sizeof(buf) - 1, t);
  fclose(t);
  buf[n] = '\0';
  int hits = 0;
  for (const char *q = buf; (q = strstr(q, needle)) != NULL; q += strlen(needle)) hits++;
  return hits;
}

#if defined(__FreeBSD__)
/* Writes n bytes to path and leaves its pages in memory (in: read through
 * a mapping, unmapped) or out of it (dropped with msync MS_INVALIDATE).
 * 1 when done. */
static int bsd_file_state(const char *path, size_t n, int in) {
  static char block[1 << 16];
  memset(block, 7, sizeof(block));
  FILE *f = fopen(path, "wb");
  int ok = f != NULL;
  for (size_t o = 0; ok && o < n; o += sizeof(block))
    ok = fwrite(block, 1, sizeof(block), f) == sizeof(block);
  if (f) ok = fclose(f) == 0 && ok;
  const int fd = ok ? open(path, O_RDONLY) : -1;
  unsigned char *p = fd >= 0 ? mmap(NULL, n, PROT_READ, MAP_SHARED, fd, 0) : MAP_FAILED;
  if (fd >= 0) close(fd);
  if (p == MAP_FAILED) return 0;
  unsigned sum = 0;
  if (in)
    for (size_t o = 0; o < n; o += 4096) sum += p[o];
  else
    ok = msync(p, n, MS_SYNC | MS_INVALIDATE) == 0;
  munmap(p, n);
  return ok && (!in || sum == 7u * (unsigned)(n / 4096));
}
#endif

#if defined(__FreeBSD__)
/* kv_mapped_cap() twice. */
static tn_i64 g_cap[2];
static void mapped_cap_calls(void) {
  g_cap[0] = kv_mapped_cap();
  g_cap[1] = kv_mapped_cap();
}
#endif

static void test_strategy_mapped_term_cap(void) {
  Config q7 = {.dim = 3584, .hidden_dim = 18944, .n_layers = 28, .n_heads = 28,
               .n_kv_heads = 4, .vocab_size = 152064, .seq_len = 32768};
  const tn_i64 mb = (tn_i64)1 << 20;
  const tn_i64 F = 11225 * mb, M = 7188 * mb;
  const tn_i64 per = kv_strategy_bytes_per_token(&q7, NULL);
  const tn_i64 share = (tn_i64)((double)F * (double)KV_DEFAULT_RAM_FRACTION);
  TEST_ASSERT(kv_strategy_mapped() == 0, "no weights published in this test");
  setenv("DAVROS_TEST_RECLAIM", "970981376", 1);   /* 926 MiB: FreeBSD's reserve there */
  setenv("DAVROS_TEST_COUNTS_MAPPED", "1", 1);
  const tn_i64 others = (tn_i64)spec_batch_scratch_bytes(&q7, NULL, 128) + kv_reclaim_reserve();

  /* The file inactive (7200 MiB of the count): the whole term, as without a cap. */
  setenv("DAVROS_TEST_MAPPED_CAP", "7549747200", 1);
  const tn_i64 whole = kv_strategy_budget_tokens_w(&q7, NULL, F, M);
  TEST_ASSERT_EQ((long long)whole, (long long)((F - M - others) / per),
                 "file inactive: the whole mapped term comes off");
  setenv("DAVROS_TEST_MAPPED_CAP", "-1", 1);
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, F, M), (long long)whole,
                 "no cap: the whole mapped term comes off");

  /* The file active (406 MiB inactive): only what the count holds comes
   * off, and the 60% share binds as it did before the term. */
  setenv("DAVROS_TEST_MAPPED_CAP", "425721856", 1);
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, F, M), (long long)(share / per),
                 "file active: the 60% share, the file's pages are not in the count");
  TEST_ASSERT(select_kv_strategy_w(&q7, F, M, NULL).max_seq_len == 32768,
              "file active: the whole trained context");
  TEST_ASSERT(share / per > 2 * whole, "file active: more than twice the uncapped pool");

  /* Half of it active (3861 MiB inactive): that half comes off. */
  setenv("DAVROS_TEST_MAPPED_CAP", "4048551936", 1);
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, F, M),
                 (long long)((F - 3861 * mb - others) / per),
                 "file half active: the inactive half comes off");

  /* Where the count drops read pages the cap has no part. */
  setenv("DAVROS_TEST_COUNTS_MAPPED", "0", 1);
  setenv("DAVROS_TEST_PENDING", "7537164288", 1);   /* 7188 MiB */
  setenv("DAVROS_TEST_MAPPED_CAP", "425721856", 1);
  TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, F, 0),
                 (long long)((F - M - others) / per),
                 "count drops read pages: the bytes to read in are not capped");
  unsetenv("DAVROS_TEST_PENDING");
  unsetenv("DAVROS_TEST_COUNTS_MAPPED");

  /* This platform's own read, with no variable in its place. */
  unsetenv("DAVROS_TEST_MAPPED_CAP");
#if defined(__FreeBSD__)
  TEST_ASSERT(kv_mapped_cap() >= 0, "FreeBSD: the inactive and laundry counts read");
#else
  TEST_ASSERT(kv_mapped_cap() == -1, "Linux, Windows, illumos, macOS: no cap on the term");
#endif
  setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);
  TEST_ASSERT(kv_mapped_cap() == -1, "a made-up count: no cap on the term");
  unsetenv("DAVROS_TEST_FREE_RAM");

#if defined(__FreeBSD__)
  /* The kernel's own answer for a file that waits for the read-in. Out of
   * memory (its pages dropped): the read-in will take its bytes from free
   * pages, so they come off though nothing of it is inactive. In memory
   * (read through a mapping that is gone): nothing is absent, and only
   * what the count holds comes off: the open made the file's pages
   * active and holds them, and the count has them back
   * (mapped_file_held_bytes). In memory with kern.proc.vmmap failing (a
   * jail, a hardened sysctl): no answer, no cap, the whole term. */
  const size_t n = 64 << 20;
  const tn_i64 X = 2 * ((tn_i64)n + others);
  const tn_i64 X_share = (tn_i64)((double)X * (double)KV_DEFAULT_RAM_FRACTION);
  TEST_ASSERT(X - others < X_share, "FreeBSD: in that count the room binds, not the 60% share");
  for (int st = 0; st < 3; st++) {
    static char path[512];
    snprintf(path, sizeof(path), "%s", tn_test_tmp("tn_test_kv_absent.bin"));
    int ok = bsd_file_state(path, n, st > 0);
    setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);   /* the file fits: left for the read-in */
    MappedFile mf;
    ok = ok && mapped_file_open(&mf, path) == TN_OK;
    unsetenv("DAVROS_TEST_FREE_RAM");
    TEST_ASSERT(ok && mapped_file_pending_bytes() == (long long)n,
                "FreeBSD: a mapped file waits for the read-in");
    if (!ok) break;
    if (st == 2) setenv("DAVROS_TEST_VMMAP_FAIL", "1", 1);
    const long long absent = mapped_file_absent_bytes();
    unsetenv("DAVROS_TEST_VMMAP_FAIL");
    printf("  FreeBSD: a waiting file %s: %lld of %zu bytes absent\n",
           st == 0 ? "out of memory" : st == 1 ? "in memory" : "in memory, no vmmap", absent, n);
    if (st == 0) TEST_ASSERT(absent > (long long)n / 2, "FreeBSD: a file out of memory is absent");
    if (st == 1) TEST_ASSERT(absent < (long long)n / 8, "FreeBSD: a file in memory is not absent");
    if (st == 2) TEST_ASSERT(absent == -1, "FreeBSD: kern.proc.vmmap fails: no answer");
    TEST_ASSERT_EQ((long long)mapped_file_absent_bytes(), absent,
                   "FreeBSD: the answer for a waiting mapping is kept");
    setenv("DAVROS_TEST_MAPPED_CAP", "0", 1);   /* nothing inactive */
    if (st == 2) {
      TEST_ASSERT_EQ(stderr_count(mapped_cap_calls, "Warning: cannot read kern.proc.vmmap: "),
                     1, "FreeBSD: no answer from kern.proc.vmmap is said once, on stderr");
      TEST_ASSERT(g_cap[0] == -1 && g_cap[1] == -1, "FreeBSD: no answer: no cap");
    }
    const tn_i64 held = (tn_i64)mapped_file_held_bytes();
    if (st == 0) TEST_ASSERT(held < (tn_i64)n / 8, "FreeBSD: a file out of memory: nothing held");
    else TEST_ASSERT(held > (tn_i64)(n - n / 8), "FreeBSD: a file in memory is held by its open");
    const tn_i64 both = absent + held < (tn_i64)n ? absent + held : (tn_i64)n;
    const tn_i64 off = st == 2 ? (tn_i64)n : both;
    TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, X, (tn_i64)n),
                   (long long)((X - off - others) / per),
                   st == 2 ? "FreeBSD: no answer from kern.proc.vmmap: the whole term comes off"
                           : "FreeBSD: the absent and the held bytes come off, nothing inactive");
    /* A megabyte the loader gave back is not read in: it is not absent. */
    mapped_file_release((const char *)mf.data + (1 << 20), 1 << 20);
    if (st == 0 && absent == (long long)n)
      TEST_ASSERT_EQ((long long)mapped_file_absent_bytes(), (long long)n - (1 << 20),
                     "FreeBSD: a released range is not read in, so not absent");
    mapped_file_read_in();
    TEST_ASSERT_EQ((long long)mapped_file_absent_bytes(), 0LL,
                   "FreeBSD: nothing is absent once the read-in has run");
    TEST_ASSERT_EQ((long long)kv_strategy_budget_tokens_w(&q7, NULL, X, (tn_i64)n),
                   (long long)((X - (tn_i64)mapped_file_held_bytes() - others) / per),
                   "FreeBSD: after the read-in only what the count holds comes off");
    mapped_file_close(&mf);
    remove(path);
  }
#endif
  setenv("DAVROS_TEST_MAPPED_CAP", "-1", 1);   /* as main() left it */
  unsetenv("DAVROS_TEST_RECLAIM");
}

/* A read of the reserve that fails, twice, then one that works. */
static tn_i64 g_unread[3];
static void reserve_unread_calls(void) {
  setenv("DAVROS_TEST_RECLAIM", "-1", 1);
  g_unread[0] = kv_reclaim_reserve();
  g_unread[1] = kv_reclaim_reserve();
  setenv("DAVROS_TEST_RECLAIM", "1048576", 1);
  g_unread[2] = kv_reclaim_reserve();
  unsetenv("DAVROS_TEST_RECLAIM");
}

/* 4-75: each platform's own read of the reserve, with no variable in its
 * place, and what happens when it fails. FreeBSD's sysctl failing gave a
 * reserve of 0, every test passed (each one sets DAVROS_TEST_RECLAIM), and
 * a start read 12950 MiB of its model from disk again in 104 s with no
 * line that said why. */
static void test_reclaim_reserve_host(void) {
  unsetenv("DAVROS_TEST_RECLAIM");
  const tn_i64 r = kv_reclaim_reserve();
#if defined(__linux__)
  FILE *zi = fopen("/proc/zoneinfo", "r");
  if (zi) {
    fclose(zi);
    TEST_ASSERT(r > 0, "Linux: the reserve read from /proc/zoneinfo is not 0");
  } else {
    printf("  (skipped: /proc/zoneinfo cannot be opened here)\n");
  }
#elif defined(__FreeBSD__)
  TEST_ASSERT(r > 256LL << 20, "FreeBSD: the reserve read from the free target is over 256 MiB");
#elif defined(__sun)
  TEST_ASSERT(r > 0, "illumos: the reserve read from lotsfree is not 0");
#elif defined(_WIN32)
  TEST_ASSERT_EQ((long long)r, 512LL << 20, "Windows: the reserve is 512 MiB");
#else
  TEST_ASSERT(r == 0, "macOS: no reserve is measured");
#endif

  /* A read that fails: no reserve, and one line on stderr that says so,
   * the first time only. */
  TEST_ASSERT_EQ(stderr_count(reserve_unread_calls, "Warning: cannot read the reclaim reserve: "
                              "the KV cache is sized without the memory the system keeps free"),
                 1, "reserve: a read that fails is said once, on stderr");
  TEST_ASSERT(g_unread[0] == 0 && g_unread[1] == 0, "reserve: a read that fails gives none");
  TEST_ASSERT(g_unread[2] == 1048576, "reserve: a read that works gives its figure");
  TEST_ASSERT_EQ(stderr_count(reserve_unread_calls, "Warning"), 0,
                 "reserve: nothing is said the second time");
}

/* What kv_strategy_print() is given by print_ctx_line(). */
static KVStrategyResult g_print_r;
static void print_ctx_line(void) {
  kv_strategy_print(&g_print_r, g_print_r.max_seq_len);
  fflush(stdout);
}

/* 3-170: an explicit --ctx-size that the room cuts is said where the
 * context is announced. Qwen2.5-7B Q8_0 on FreeBSD (2026-12-28) with 10550
 * MiB to take and 7723 MiB of it the model: --ctx-size 8192 gave "max
 * context: 5151 tokens (..., --ctx-size" and no other line; on Linux the
 * same since the true room (row 5-161). */
static void test_ctx_size_cut_is_said(void) {
  Config q7 = {.dim = 3584, .hidden_dim = 18944, .n_layers = 28, .n_heads = 28,
               .n_kv_heads = 4, .vocab_size = 152064, .seq_len = 32768};
  const tn_i64 mb = (tn_i64)1 << 20;
  /* 9200 MiB counted: less the model, 926 MiB of reserve and the pass
   * scratch the room is 524 MiB, 4790 positions of that model. */
  const tn_i64 F = 9200 * mb, M = 7723 * mb;
  setenv("DAVROS_TEST_RECLAIM", "970981376", 1);   /* 926 MiB */
  setenv("DAVROS_TEST_COUNTS_MAPPED", "1", 1);
  KVStrategyOptions ask = {8192, 0.0f, 0, NULL, 0};
  kv_strategy_set_options(&ask);

  /* The room cuts the ask: the result names it, and the line is printed. */
  g_print_r = select_kv_strategy_w(&q7, F, M, NULL);
  TEST_ASSERT(g_print_r.max_seq_len < 8192 && g_print_r.max_seq_len >= 512,
              "--ctx-size 8192 in a room for less: the context is cut");
  TEST_ASSERT_EQ(g_print_r.ctx_asked, 8192, "a cut --ctx-size: the result names the ask");
  char want[96];
  snprintf(want, sizeof(want), "Warning: --ctx-size 8192: the context is %d tokens",
           g_print_r.max_seq_len);
  TEST_ASSERT_EQ(stderr_count(print_ctx_line, want), 1,
                 "a cut --ctx-size: one line names the ask and what is given");
  /* The room made this cut, so the line does not send the user to a knob
   * that gives nothing here; where the fraction made it, the line names it. */
  TEST_ASSERT_EQ(g_print_r.ctx_room, 1, "the room cut it: the result says so");
  TEST_ASSERT_EQ(stderr_count(print_ctx_line, "--kv-ram-fraction"), 0,
                 "the room cut it: the line does not name --kv-ram-fraction");
  /* 1% of 9200 MiB is 92 MiB, under the room. */
  KVStrategyOptions share = {8192, 0.01f, 0, NULL, 0};
  kv_strategy_set_options(&share);
  g_print_r = select_kv_strategy_w(&q7, F, 0, NULL);
  TEST_ASSERT(g_print_r.ctx_asked == 8192 && g_print_r.ctx_room == 0,
              "the fraction cut it: the result says so");
  TEST_ASSERT_EQ(stderr_count(print_ctx_line, "a larger --kv-ram-fraction"), 1,
                 "the fraction cut it: the line names --kv-ram-fraction");
  kv_strategy_set_options(&ask);

  /* The ask fits (no mapped weights in that count): nothing is said. */
  g_print_r = select_kv_strategy_w(&q7, F, 0, NULL);
  TEST_ASSERT_EQ(g_print_r.max_seq_len, 8192, "--ctx-size 8192 in a room for it: given whole");
  TEST_ASSERT_EQ(g_print_r.ctx_asked, 0, "an ask that fits: nothing to say");
  TEST_ASSERT_EQ(stderr_count(print_ctx_line, "Warning"), 0, "an ask that fits: no line");

  /* An ask past the trained context is the model's limit, not the room's. */
  KVStrategyOptions past = {100000, 0.0f, 0, NULL, 0};
  kv_strategy_set_options(&past);
  g_print_r = select_kv_strategy_w(&q7, 64000 * mb, M, NULL);
  TEST_ASSERT_EQ(g_print_r.max_seq_len, 32768, "--ctx-size past the trained context: trained");
  TEST_ASSERT_EQ(g_print_r.ctx_asked, 0, "the trained context is not the room's cut");

  /* No --ctx-size: the tier's context cut by the room is not an ask. */
  kv_strategy_set_options(NULL);
  g_print_r = select_kv_strategy_w(&q7, F, M, NULL);
  TEST_ASSERT(g_print_r.max_seq_len < 32768, "no --ctx-size in that room: the context is cut");
  TEST_ASSERT_EQ(g_print_r.ctx_asked, 0, "no --ctx-size: nothing was asked");
  TEST_ASSERT_EQ(stderr_count(print_ctx_line, "Warning"), 0, "no --ctx-size: no line");
  unsetenv("DAVROS_TEST_COUNTS_MAPPED");
  unsetenv("DAVROS_TEST_RECLAIM");
}

/* The reclaim reserve from a /proc/zoneinfo text: a zone's "high" line holds
 * the boost in force (arnold, 2026-12-11: Normal boost 43520 of high 92344
 * pages), which comes off before the boost factor scales the watermark.
 * Counting it twice made the reserve 908 MiB, not 483, and cut the x8 cap
 * in test_strategy_mapped_weights. */
static void test_reclaim_reserve_parse(void) {
  static const char zi[] =
      "Node 0, zone      DMA\n  pages free     3840\n        boost    0\n"
      "        min      3\n        low      6\n        high     9\n"
      "Node 0, zone    DMA32\n  pages free     229817\n        boost    0\n"
      "        min      203\n        low      398\n        high     593\n"
      "Node 0, zone   Normal\n  pages free     391617\n        boost    43520\n"
      "        min      60208\n        low      76276\n        high     92344\n"
      "Node 0, zone  Movable\n  pages free     0\n        boost    0\n"
      "        min      32\n        low      32\n        high     32\n";
  FILE *f = tmpfile();
  TEST_ASSERT(f != NULL, "reclaim: a temporary file");
  if (!f) return;
  fputs(zi, f);
  rewind(f);
  const tn_i64 got = kv_reclaim_reserve_read(f, 4096, 15000);
  fclose(f);
  const tn_i64 unboosted = (9 + 593 + (92344 - 43520) + 32) * (tn_i64)4096;
  TEST_ASSERT_EQ((long long)got, (long long)(unboosted * 25000 / 10000),
                 "reclaim: the boost in force comes off the high watermark");
  TEST_ASSERT(kv_reclaim_reserve_read(NULL, 4096, 15000) == -1 &&
                  kv_reclaim_reserve_read(stdin, 0, 15000) == -1,
              "reclaim: no stream or no page size, no figure");
}

/* ================================================================ */

int main(void) {
  /* The counts these cases size from are made up, so this host's inactive
   * pages and its commit say nothing of what is in them: no cap on the
   * mapped term and no commit bound but the one a case sets itself. */
  setenv("DAVROS_TEST_COMMIT_GAP", "0", 1);
  setenv("DAVROS_TEST_MAPPED_CAP", "-1", 1);
  RUN_TEST(test_kv_i8_roundtrip);
  RUN_TEST(test_kv_i8_zero_vector);
  RUN_TEST(test_kv_i8_negative_values);
  RUN_TEST(test_kv_i8_preserves_sign);

  RUN_TEST(test_kv_i4_roundtrip);
  RUN_TEST(test_kv_i4_zero_vector);
  RUN_TEST(test_kv_i4_odd_dimension);
  RUN_TEST(test_kv_i4_preserves_sign);

  RUN_TEST(test_sw_init);
  RUN_TEST(test_sw_pinned_positions);
  RUN_TEST(test_sw_non_prompt_mapping);
  RUN_TEST(test_sw_wraparound);
  RUN_TEST(test_sw_valid_count);
  RUN_TEST(test_sw_no_prompt);

  RUN_TEST(test_strategy_full_f32);
  RUN_TEST(test_strategy_quant_i8);
  RUN_TEST(test_strategy_sliding_i8);
  RUN_TEST(test_strategy_sliding_i4);
  RUN_TEST(test_strategy_names);
  RUN_TEST(test_strategy_short_seq_len);
  RUN_TEST(test_strategy_moe_head_dim_safety_cap);
  RUN_TEST(test_strategy_mapped_weights);
  RUN_TEST(test_strategy_true_room_terms);
  RUN_TEST(test_strategy_count_holds_mapped);
  RUN_TEST(test_strategy_count_drops_mapped);
  RUN_TEST(test_strategy_mapped_term_cap);
  RUN_TEST(test_reclaim_reserve_parse);
  RUN_TEST(test_reclaim_reserve_host);
  RUN_TEST(test_ctx_size_cut_is_said);
  RUN_TEST(test_strategy_options);
  RUN_TEST(test_strategy_commit_left);
  RUN_TEST(test_get_free_ram);
  RUN_TEST(test_cgroup_mem_room);
#if defined(_WIN32)
  RUN_TEST(test_win_commit_room);
#endif

  TEST_SUMMARY();
}
