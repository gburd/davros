/*
 * tests/test_cache_probe.c — Phase 27.1 cache geometry + 27.3 tiled
 * attention kernel equivalence with the standard softmax path.
 */
#include "test_harness.h"
#include "threading/cache_probe.h"
#include "transformer/attn_tiled.h"
#include "math/simd_dispatch.h"
#include "sampling/rng.h"
#include "core/platform.h"
#include <string.h>
#include <unistd.h>   /* mkdtemp on macOS */
#include <xtc.h>
#include <xtc_inject.h>

static void test_parse_size(void) {
    TEST_ASSERT_EQ(tn_cache_parse_size("48K"), 49152, "48K");
    TEST_ASSERT_EQ(tn_cache_parse_size("2048K\n"), 2097152, "2048K with newline");
    TEST_ASSERT_EQ(tn_cache_parse_size("260M"), 272629760LL, "260M");
    TEST_ASSERT_EQ(tn_cache_parse_size("64"), 64, "plain bytes");
    TEST_ASSERT_EQ(tn_cache_parse_size("abc"), -1, "garbage");
    TEST_ASSERT_EQ(tn_cache_parse_size("12Q"), -1, "bad unit");
    TEST_ASSERT_EQ(tn_cache_parse_size(NULL), -1, "NULL");
}

static void test_probe_sane(void) {
    const CacheInfo *ci = tn_cache_info();
    TEST_ASSERT(ci->l1d_bytes >= 4096 && ci->l1d_bytes <= (1 << 22), "L1d plausible");
    TEST_ASSERT(ci->l2_bytes >= ci->l1d_bytes, "L2 >= L1d");
    TEST_ASSERT(ci->line_bytes >= 16 && ci->line_bytes <= 512, "line size plausible");
    TEST_ASSERT(tn_cache_info() == ci, "probed once, cached");
    TEST_ASSERT(tn_cache_rows_fitting_l1(1 << 30, 0.5) == 1, "at least one row");
    TEST_ASSERT(tn_cache_rows_fitting_l1(512, 0.5) == ci->l1d_bytes / 2 / 512, "rows = fraction * L1d / row");
}

#if TN_ARCH_X86
/* The davros.cache_probe.cpu hook: the walk's second CPU "never runs" the
 * probe thread (it sleeps there five timeouts long), as on nuc, where a CPU
 * spun in the kernel for another process and every davros start hung. */
static int g_pins;
static void stuck_second_cpu(const char *name, void *ud) {
    (void)name; (void)ud;
    if (++g_pins == 2) (void)xtc_thrd_sleep_ns(5LL * CACHE_PROBE_CPU_TIMEOUT_MS * 1000000);
}
#endif

static void test_cpuid_walk_times_out(void) {
#if TN_ARCH_X86
    CacheInfo all, one;
    memset(&all, 0, sizeof(all));
    memset(&one, 0, sizeof(one));
    TEST_ASSERT(tn_cache_probe_cpuid(&one, 0) == 1, "this CPU's cache leaf has an L1d");
    TEST_ASSERT(xtc_inject_attach("davros.cache_probe.cpu", stuck_second_cpu, NULL) == XTC_OK,
                "attach");
    const int64_t t0 = xtc_clock_mono();
    const int got = tn_cache_probe_cpuid(&all, 1);
    const double ms = (double)(xtc_clock_mono() - t0) / 1e6;
    (void)xtc_inject_detach("davros.cache_probe.cpu");
    printf("  walk with CPU 2 stuck: %.0f ms, L1d %d\n", ms, all.l1d_bytes);
    if (xtc_ncpus() < 2) {
        printf("  (one CPU: nothing to time out) skipped\n");
        return;
    }
    TEST_ASSERT(got == 1 && all.l1d_bytes > 0, "the first CPU's caches stand");
    TEST_ASSERT(ms < 3.0 * CACHE_PROBE_CPU_TIMEOUT_MS, "the walk gives up on the stuck CPU");
    (void)xtc_thrd_sleep_ns(6LL * CACHE_PROBE_CPU_TIMEOUT_MS * 1000000);   /* the thread ends */
#else
    printf("  (no CPUID) skipped\n");
#endif
}

/* Writes one sysfs cache entry: <root>/cpu<cpu>/cache/index<idx>/{level,type,size}. */
static void put_cache(const char *root, int cpu, int idx, int level, const char *type, const char *size) {
    char p[600];
    snprintf(p, sizeof(p), "%s/cpu%d", root, cpu);
    (void)xtc_fs_mkdir(p);
    snprintf(p, sizeof(p), "%s/cpu%d/cache", root, cpu);
    (void)xtc_fs_mkdir(p);
    snprintf(p, sizeof(p), "%s/cpu%d/cache/index%d", root, cpu, idx);
    (void)xtc_fs_mkdir(p);
    const char *name[3] = { "level", "type", "size" };
    char lv[8];
    snprintf(lv, sizeof(lv), "%d", level);
    const char *val[3] = { lv, type, size };
    for (int i = 0; i < 3; i++) {
        char f[700];
        snprintf(f, sizeof(f), "%s/%s", p, name[i]);
        FILE *fp = fopen(f, "w");
        if (fp) { fprintf(fp, "%s\n", val[i]); fclose(fp); }
    }
}

/* A hybrid CPU (lixi's i9-12900H, floki's i7-12800H): the P-core cpu0 has
 * a 48K L1d and a 1280K L2, the E-core cpu12 a 32K L1d and a 2048K L2.
 * The probe must report the largest per level, whichever directory it
 * reads first, and ignore cpufreq and the like. */
static void test_hybrid_takes_max(void) {
    char root[512];
    snprintf(root, sizeof(root), "%s", tn_test_tmp("cache_probe_XXXXXX"));
    TEST_ASSERT(mkdtemp(root) != NULL, "scratch sysfs");
    put_cache(root, 0, 0, 1, "Data", "48K");
    put_cache(root, 0, 1, 1, "Instruction", "32K");
    put_cache(root, 0, 2, 2, "Unified", "1280K");
    put_cache(root, 0, 3, 3, "Unified", "24576K");
    put_cache(root, 12, 0, 1, "Data", "32K");
    put_cache(root, 12, 1, 1, "Instruction", "64K");
    put_cache(root, 12, 2, 2, "Unified", "2048K");
    put_cache(root, 12, 3, 3, "Unified", "24576K");
    char other[600];
    snprintf(other, sizeof(other), "%s/cpufreq", root);
    (void)xtc_fs_mkdir(other);
    CacheInfo ci;
    memset(&ci, 0, sizeof(ci));
    TEST_ASSERT(tn_cache_probe_sysfs(root, &ci) == 1, "found");
    TEST_ASSERT_EQ(ci.l1d_bytes, 48 * 1024, "L1d: the larger (P-core)");
    TEST_ASSERT_EQ(ci.l2_bytes, 2048 * 1024, "L2: the larger (E-core cluster)");
    TEST_ASSERT_EQ(ci.l3_bytes, 24576LL * 1024, "L3");
    CacheInfo a = { 32768, 1310720, 0, 64, 0 }, b = { 49152, 2097152, 25165824LL, 0, 0 };
    tn_cache_merge_max(&a, &b);
    TEST_ASSERT(a.l1d_bytes == 49152 && a.l2_bytes == 2097152 && a.l3_bytes == 25165824LL &&
                a.line_bytes == 64, "merge keeps the larger, and a line size of 0 changes nothing");
    TEST_ASSERT(tn_test_rmtree(root) == 0, "scratch removed");
}

static void standard(float *out, const float *q, const float *K, const float *V, int hd,
                     const SlidingWindow *sw, int pos, int n, float sc) {
    float *att = (float *)malloc((size_t)n * sizeof(float));
    for (int t = 0; t < n; t++) {
        int lg = (pos >= n) ? (pos - n + 1 + t) : t;
        att[t] = tn_vec_dot(q, K + (size_t)sw_map_position(sw, lg) * hd, hd) * sc;
    }
    tn_softmax(att, n);
    memset(out, 0, (size_t)hd * sizeof(float));
    for (int t = 0; t < n; t++) {
        int lg = (pos >= n) ? (pos - n + 1 + t) : t;
        tn_vec_saxpy(out, att[t], V + (size_t)sw_map_position(sw, lg) * hd, hd);
    }
    free(att);
}

static void check_attn(int window, int pinned, int pos, int tile) {
    enum { HD = 64 };
    unsigned long long rng;
    rng_seed(&rng, (unsigned long long)(window * 131 + pos));
    float *K = (float *)malloc((size_t)window * HD * sizeof(float));
    float *V = (float *)malloc((size_t)window * HD * sizeof(float));
    float q[HD], a[HD], b[HD];
    for (int i = 0; i < window * HD; i++) { K[i] = rng_float(&rng) * 4 - 2; V[i] = rng_float(&rng) * 2 - 1; }
    for (int i = 0; i < HD; i++) q[i] = rng_float(&rng) * 2 - 1;
    SlidingWindow sw;
    sw_init(&sw, window, pinned);
    int n = sw_valid_count(&sw, pos);
    standard(a, q, K, V, HD, &sw, pos, n, 0.125f);
    attn_head_tiled(b, q, K, V, HD, &sw, pos, n, 0.125f, tile);
    float md = 0;
    for (int i = 0; i < HD; i++) { float e = fabsf(a[i] - b[i]); if (e > md) md = e; }
    char msg[96];
    snprintf(msg, sizeof(msg), "window=%d pos=%d tile=%d maxdiff=%g", window, pos, tile, md);
    TEST_ASSERT(md < 1e-5f, msg);
    free(K); free(V);
}

static void test_tiled_matches_standard(void) {
    check_attn(1, 1, 0, 8);          /* single position */
    check_attn(100, 100, 99, 8);     /* tiles with a ragged tail */
    check_attn(300, 300, 299, 1024); /* one tile */
    check_attn(64, 8, 200, 16);      /* wrapped sliding window with pinned prefix */
}

static void test_kernel_config(void) {
    TEST_ASSERT_EQ(attn_kernel_parse("tiled"), ATTN_KERNEL_TILED, "parse tiled");
    TEST_ASSERT_EQ(attn_kernel_parse("standard"), ATTN_KERNEL_STANDARD, "parse standard");
    TEST_ASSERT_EQ(attn_kernel_parse("flash"), -1, "reject unknown");
    attn_kernel_configure(ATTN_KERNEL_TILED, 3, 64);
    TEST_ASSERT_EQ(attn_tile_get(), 8, "tile clamped up");
    attn_kernel_configure(ATTN_KERNEL_TILED, 100000, 64);
    TEST_ASSERT_EQ(attn_tile_get(), ATTN_TILE_MAX, "tile clamped down");
    attn_kernel_configure(ATTN_KERNEL_STANDARD, 0, 64);
    TEST_ASSERT(attn_tile_get() >= 8, "auto tile from L1d");
    attn_parallel_min_ctx_set(-5);
    TEST_ASSERT_EQ(attn_parallel_min_ctx_get(), 0, "negative -> never");
    attn_parallel_min_ctx_set(ATTN_PARALLEL_MIN_CTX_DEFAULT);
}

int main(void) {
    tn_simd_init();
    printf("=== Cache Probe + Tiled Attention (Phase 27) Tests ===\n");
    RUN_TEST(test_parse_size);
    RUN_TEST(test_probe_sane);
    RUN_TEST(test_hybrid_takes_max);
    RUN_TEST(test_cpuid_walk_times_out);
    RUN_TEST(test_tiled_matches_standard);
    RUN_TEST(test_kernel_config);
    TEST_SUMMARY();
}
