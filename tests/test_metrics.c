/*
 * tests/test_metrics.c
 *
 * Phase 22 — Prometheus metrics rendering + counter tracking.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "api/metrics.h"

#define PASS(name)  printf("[PASS] %s\n", name)
#define FAIL(name, msg) do { printf("[FAIL] %s: %s\n", name, msg); g_failures++; } while(0)

static int g_failures = 0;

/* The metrics state of the test that runs: one at a time, since a
 * labelled family's name is unique in libxtc's registry (metrics.h). */
static MetricsState g_ms;
static int g_ms_live;

static void fini_all(void) {
    if (g_ms_live) metrics_fini(&g_ms);
    g_ms_live = 0;
}

static MetricsState *new_metrics(void) {
    fini_all();
    metrics_init(&g_ms);
    g_ms_live = 1;
    return &g_ms;
}

/* xtc_metrics_write_prometheus's sink: the page into a PAGE_CAP buffer. */
enum { PAGE_CAP = 1 << 20 };
static int append(const char *page, size_t n, void *user) {
    char *dst = (char *)user;
    if (n >= PAGE_CAP) return -1;
    memcpy(dst, page, n);
    dst[n] = '\0';
    return 0;
}

/* The registry's page (heap; caller frees), or NULL. */
static char *registry_page(void) {
    char *page = (char *)malloc(PAGE_CAP);
    if (page && xtc_metrics_write_prometheus(append, page) <= 0) { free(page); page = NULL; }
    return page;
}

static void test_render_shape(void) {
    MetricsState *m = new_metrics();
    char buf[2048];
    size_t n = metrics_render(m, buf, sizeof(buf));
    if (n == 0) { FAIL("render_shape", "expected non-empty output"); return; }
    if (!strstr(buf, "# HELP")) { FAIL("render_shape", "missing HELP line"); return; }
    if (!strstr(buf, "# TYPE")) { FAIL("render_shape", "missing TYPE line"); return; }
    if (!strstr(buf, "davros_uptime_seconds")) {
        FAIL("render_shape", "missing uptime metric");
        return;
    }
    PASS("render_shape");
}

static void test_counters_reflect_increments(void) {
    MetricsState *m = new_metrics();
    metrics_record_request(m, 200);
    metrics_record_request(m, 200);
    metrics_record_request(m, 404);
    metrics_record_request(m, 500);
    metrics_add_tokens(m, 42);
    metrics_connection_opened(m);
    metrics_connection_opened(m);
    metrics_connection_closed(m);
    metrics_record_cancel(m);

    metrics_record_request(m, 302);   /* no class of its own: not counted */
    char *page = registry_page();
    int ok = page && strstr(page, "# HELP davros_requests_total Total HTTP requests handled,"
                                  " by status class.\n"
                                  "# TYPE davros_requests_total counter\n"
                                  "davros_requests_total{status=\"2xx\"} 2\n"
                                  "davros_requests_total{status=\"4xx\"} 1\n"
                                  "davros_requests_total{status=\"5xx\"} 1\n");
    free(page);
    if (!ok) { FAIL("counters_reflect_increments", "davros_requests_total{status} wrong"); return; }
    if (xtc_counter_read(m->tokens_generated_total) != 42) { FAIL("counters_reflect_increments", "tokens count wrong"); return; }
    if (xtc_gauge_read(m->active_connections) != 1) { FAIL("counters_reflect_increments", "active_connections wrong"); return; }
    if (xtc_counter_read(m->generations_cancelled_total) != 1) { FAIL("counters_reflect_increments", "cancel count wrong"); return; }
    PASS("counters_reflect_increments");
}

static void test_many_increments_no_overflow(void) {
    MetricsState *m = new_metrics();
    for (int i = 0; i < 100000; i++) metrics_record_request(m, 200);
    if (xtc_counter_read(m->requests[0]) != 100000) {
        FAIL("many_increments_no_overflow", "expected 100000");
        return;
    }
    PASS("many_increments_no_overflow");
}

static void test_tiny_buffer_stays_terminated(void) {
    MetricsState *m = new_metrics();
    char buf[8];
    size_t n = metrics_render(m, buf, sizeof(buf));
    if (n >= sizeof(buf)) { FAIL("tiny_buffer_stays_terminated", "return value exceeds cap"); return; }
    if (buf[sizeof(buf)-1] != '\0' && strlen(buf) >= sizeof(buf)) {
        FAIL("tiny_buffer_stays_terminated", "not NUL-terminated within cap"); return;
    }
    PASS("tiny_buffer_stays_terminated");
}

/* The serving histograms are libxtc fixed-bound histograms with vLLM's
 * bounds: le is inclusive, buckets are cumulative, +Inf equals _count, a
 * negative value counts as 0, and the token counts land in their own
 * family. The rejections by code are a libxtc family (one # TYPE, every
 * child at 0 from the start). */
static void test_serving_render(void) {
    MetricsState *m = new_metrics();
    MetricsRequest r = { 0.2, 1.5, 0.05, 37, 7, 30, 1, 0.15 };
    metrics_record_generation(m, &r);
    /* Exact in binary, so the per-CPU shard sums add up the same in any order. */
    const double itl[] = { 0.00390625, 0.0078125, 0.125, 3.0, -1.0 };
    for (size_t i = 0; i < sizeof(itl) / sizeof(itl[0]); i++) metrics_record_itl(m, itl[i]);
    metrics_record_rejection(m, 429);
    char *page = (char *)malloc(PAGE_CAP);
    int ok = page && xtc_metrics_write_prometheus(append, page) > 0;
    /* ITL <=0.005: 2^-8 and -1 (as 0); <=0.01: + 2^-7; <=0.15: + 0.125; 3.0 in le="5.0". */
    const char *want[] = { "# TYPE davros_time_to_first_token_seconds histogram\n",
                           "# HELP davros_time_to_first_token_seconds Seconds from",
                           "davros_time_to_first_token_seconds_bucket{le=\"0.1\"} 0\n",
                           "davros_time_to_first_token_seconds_bucket{le=\"0.25\"} 1\n",
                           "davros_time_to_first_token_seconds_count 1\n",
                           "davros_e2e_request_latency_seconds_bucket{le=\"1.5\"} 1\n",
                           "davros_request_time_per_output_token_seconds_count 1\n",
                           "davros_request_prefill_time_seconds_bucket{le=\"0.1\"} 0\n",
                           "davros_request_prefill_time_seconds_bucket{le=\"0.3\"} 1\n",
                           "davros_request_prefill_time_seconds_count 1\n",
                           "davros_inter_token_latency_seconds_bucket{le=\"0.005\"} 2\n",
                           "davros_inter_token_latency_seconds_bucket{le=\"0.01\"} 3\n",
                           "davros_inter_token_latency_seconds_bucket{le=\"0.1\"} 3\n",
                           "davros_inter_token_latency_seconds_bucket{le=\"0.15\"} 4\n",
                           "davros_inter_token_latency_seconds_bucket{le=\"2.5\"} 4\n",
                           "davros_inter_token_latency_seconds_bucket{le=\"5.0\"} 5\n",
                           "davros_inter_token_latency_seconds_bucket{le=\"+Inf\"} 5\n",
                           "davros_inter_token_latency_seconds_sum 3.13671875\n",
                           "davros_inter_token_latency_seconds_count 5\n",
                           "davros_request_generation_tokens_bucket{le=\"5.0\"} 0\n",
                           "davros_request_generation_tokens_bucket{le=\"10.0\"} 1\n",
                           "davros_request_prompt_tokens_sum 37.0\n" };
    for (size_t i = 0; ok && i < sizeof(want) / sizeof(want[0]); i++)
        if (!strstr(page, want[i])) { printf("missing: %s", want[i]); ok = 0; }
    ok = ok && strstr(page, "# TYPE davros_admission_rejections_total counter\n"
                            "davros_admission_rejections_total{code=\"429\"} 1\n"
                            "davros_admission_rejections_total{code=\"503\"} 0\n") &&
         xtc_counter_read(m->prefix_cache_hits_total) == 30 &&
         xtc_counter_read(m->prefix_cache_queries_total) == 37;
    free(page);
    if (ok) PASS("serving_render"); else FAIL("serving_render", "see above");
}

/* Every `le` label vLLM writes for the families davros shares with it
 * (vllm/v1/metrics/buckets.py; request tokens for a 2048-token model), so
 * a vLLM dashboard's bucket queries find their series. */
static void test_vllm_bounds(void) {
    static const struct { const char *family, *les; } want[] = {
        { "davros_time_to_first_token_seconds", "0.001 0.005 0.01 0.02 0.04 0.06 0.08 0.1 0.25 0.5 "
          "0.75 1.0 2.5 5.0 7.5 10.0 20.0 40.0 80.0 160.0 640.0 2560.0" },
        { "davros_inter_token_latency_seconds", "0.01 0.025 0.05 0.075 0.1 0.15 0.2 0.3 0.4 0.5 0.75 "
          "1.0 2.5 5.0 7.5 10.0 20.0 40.0 80.0" },
        { "davros_request_time_per_output_token_seconds", "0.01 0.025 0.05 0.075 0.1 0.15 0.2 0.3 0.4 "
          "0.5 0.75 1.0 2.5 5.0 7.5 10.0 20.0 40.0 80.0" },
        { "davros_e2e_request_latency_seconds", "0.3 0.5 0.8 1.0 1.5 2.0 2.5 5.0 10.0 15.0 20.0 30.0 "
          "40.0 50.0 60.0 120.0 240.0 480.0 960.0 1920.0 7680.0" },
        { "davros_request_queue_time_seconds", "0.3 0.5 0.8 1.0 1.5 2.0 2.5 5.0 10.0 15.0 20.0 30.0 "
          "40.0 50.0 60.0 120.0 240.0 480.0 960.0 1920.0 7680.0" },
        { "davros_request_prefill_time_seconds", "0.3 0.5 0.8 1.0 1.5 2.0 2.5 5.0 10.0 15.0 20.0 "
          "30.0 40.0 50.0 60.0 120.0 240.0 480.0 960.0 1920.0 7680.0" },
        { "davros_request_prompt_tokens", "1.0 2.0 5.0 10.0 20.0 50.0 100.0 200.0 500.0 1000.0 2000.0" },
        { "davros_request_generation_tokens", "1.0 2.0 5.0 10.0 20.0 50.0 100.0 200.0 500.0 1000.0 "
          "2000.0" },
    };
    (void)new_metrics();
    char *page = (char *)malloc(PAGE_CAP);
    int ok = page && xtc_metrics_write_prometheus(append, page) > 0;
    for (size_t i = 0; ok && i < sizeof(want) / sizeof(want[0]); i++) {
        char les[256], line[160];
        snprintf(les, sizeof(les), "%s", want[i].les);
        for (char *le = strtok(les, " "); le; le = strtok(NULL, " ")) {
            snprintf(line, sizeof(line), "\n%s_bucket{le=\"%s\"} ", want[i].family, le);
            if (!strstr(page, line)) { printf("missing:%s\n", line); ok = 0; }
        }
    }
    free(page);
    if (ok) PASS("vllm_bounds"); else FAIL("vllm_bounds", "see above");
}

/* 2026-11-12: the counters are libxtc xtc_counter/xtc_gauge in libxtc's
 * registry under their Prometheus names, with help text since 2026-11-18
 * (libxtc renders them); metrics_fini takes them out of the registry. */
typedef struct { const MetricsState *m; int n_davros; long long tokens; int families; } RegWalk;

/* Counts only this MetricsState's entries: the earlier tests' are still registered. */
static int reg_cb(const char *name, xtc_metric_kind_t kind, const void *h, void *user) {
    RegWalk *w = (RegWalk *)user;
    const MetricsState *m = w->m;
    const void *mine[] = { m->tokens_generated_total, m->active_connections,
                           m->generations_cancelled_total, m->prompt_tokens_total,
                           m->prefix_cache_queries_total, m->prefix_cache_hits_total };
    for (size_t i = 0; i < sizeof(mine) / sizeof(mine[0]); i++)
        if (h == mine[i] && strncmp(name, "davros_", 7) == 0) w->n_davros++;
    if (h == m->tokens_generated_total && kind == XTC_METRIC_COUNTER)
        w->tokens = (long long)xtc_counter_read((const xtc_counter_t *)h);
    if (kind == XTC_METRIC_FAMILY && (h == m->requests_fam || h == m->rejections_fam))
        w->families++;
    return 0;
}

static void test_libxtc_registry(void) {
    fini_all();   /* the families' names are free again */
    MetricsState m;
    metrics_init(&m);
    metrics_add_tokens(&m, 5);
    metrics_record_request(&m, 503);
    metrics_connection_opened(&m);
    metrics_connection_closed(&m);
    metrics_connection_closed(&m);   /* a gauge may go below zero; it renders as is */
    RegWalk w = { &m, 0, -1, 0 };
    xtc_metrics_iterate(reg_cb, &w);
    MetricsState before = m;   /* the handles, to look for after fini */
    char buf[2048];
    metrics_render(&m, buf, sizeof(buf));
    char *page = (char *)malloc(PAGE_CAP);
    int ok = page && xtc_metrics_write_prometheus(append, page) > 0;
    ok = ok && w.n_davros == 6 && w.tokens == 5 && w.families == 2 &&
         strstr(page, "davros_requests_total{status=\"5xx\"} 1\n") &&
         strstr(page, "# HELP davros_tokens_generated_total Total tokens generated") &&
         strstr(page, "# TYPE davros_active_connections gauge\ndavros_active_connections -1\n") &&
         strstr(page, "# HELP davros_prefix_cache_hits_total ") &&
         !strstr(buf, "davros_tokens_generated_total");   /* written once, by libxtc */
    free(page);
    metrics_fini(&m);
    RegWalk after = { &before, 0, -1, 0 };
    xtc_metrics_iterate(reg_cb, &after);
    metrics_fini(&m);   /* twice: no-op */
    if (ok && after.n_davros == 0 && after.families == 0) PASS("libxtc_registry");
    else {
        printf("davros metrics in registry %d (want 6), families %d (want 2), "
               "after fini %d and %d\n", w.n_davros, w.families, after.n_davros, after.families);
        FAIL("libxtc_registry", "see above");
    }
}

/* A mirror renders the owner's total, nanoseconds as seconds to the
 * nanosecond, each label tuple its own series; it follows the owner up
 * and, when the owner starts again from zero, keeps counting from where
 * it was instead of going down. fini takes the mirrors out. */
static void test_mirror(void) {
    MetricsState *m = new_metrics();
    const char *cpu0[1] = { "cpu0" }, *gpu0[1] = { "gpu0" };
    metrics_mirror(m, MX_DEVICE_BUSY, cpu0, 1500000001LL);
    metrics_mirror(m, MX_DEVICE_BUSY, gpu0, 7);
    metrics_mirror(m, MX_DEVICE_JOBS, cpu0, 3);
    metrics_mirror(m, MX_POOL_DISPATCHES, NULL, 10);
    metrics_mirror(m, MX_POOL_DISPATCHES, NULL, 25);
    metrics_mirror(m, MX_POOL_DISPATCHES, NULL, 4);   /* the owner restarted */
    char *page = registry_page();
    int ok = page &&
        strstr(page, "# TYPE davros_device_busy_seconds_total counter\n") &&
        strstr(page, "davros_device_busy_seconds_total{device=\"cpu0\"} 1.500000001\n") &&
        strstr(page, "davros_device_busy_seconds_total{device=\"gpu0\"} 7e-09\n") &&
        strstr(page, "davros_device_jobs_total{device=\"cpu0\"} 3\n") &&
        strstr(page, "davros_simd_pool_dispatches_total 29\n") &&
        !strstr(page, "davros_gpu_busy_seconds_total");   /* never mirrored: not shown */
    free(page);
    fini_all();
    page = registry_page();   /* NULL: the registry renders nothing at all */
    ok = ok && (!page || (!strstr(page, "davros_device_busy_seconds_total") &&
                          !strstr(page, "davros_simd_pool_dispatches_total")));
    free(page);
    if (ok) PASS("mirror");
    else FAIL("mirror", "see above");
}

int main(void) {
    printf("=== Phase 22 Metrics Tests ===\n");
    test_serving_render();
    test_vllm_bounds();
    test_render_shape();
    test_counters_reflect_increments();
    test_many_increments_no_overflow();
    test_tiny_buffer_stays_terminated();
    test_libxtc_registry();
    test_mirror();

    fini_all();
    printf("\n");
    if (g_failures == 0) { printf("=== All metrics tests passed ===\n"); return 0; }
    printf("=== %d test(s) FAILED ===\n", g_failures);
    return 1;
}
