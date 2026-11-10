/*
 * tests/test_metrics.c
 *
 * Phase 22 — Prometheus metrics rendering + counter tracking.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "api/metrics.h"
#include "core/hist.h"

#define PASS(name)  printf("[PASS] %s\n", name)
#define FAIL(name, msg) do { printf("[FAIL] %s: %s\n", name, msg); g_failures++; } while(0)

static int g_failures = 0;

static void test_render_shape(void) {
    MetricsState m;
    metrics_init(&m);
    char buf[2048];
    size_t n = metrics_render(&m, buf, sizeof(buf));
    if (n == 0) { FAIL("render_shape", "expected non-empty output"); return; }
    if (!strstr(buf, "# HELP")) { FAIL("render_shape", "missing HELP line"); return; }
    if (!strstr(buf, "# TYPE")) { FAIL("render_shape", "missing TYPE line"); return; }
    if (!strstr(buf, "davros_requests_total")) { FAIL("render_shape", "missing requests_total metric"); return; }
    PASS("render_shape");
}

static void test_counters_reflect_increments(void) {
    MetricsState m;
    metrics_init(&m);
    metrics_record_request(&m, 200);
    metrics_record_request(&m, 200);
    metrics_record_request(&m, 404);
    metrics_record_request(&m, 500);
    metrics_add_tokens(&m, 42);
    metrics_connection_opened(&m);
    metrics_connection_opened(&m);
    metrics_connection_closed(&m);
    metrics_record_cancel(&m);

    char buf[2048];
    metrics_render(&m, buf, sizeof(buf));
    if (!strstr(buf, "status=\"2xx\"} 2")) { FAIL("counters_reflect_increments", "2xx count wrong"); return; }
    if (!strstr(buf, "status=\"4xx\"} 1")) { FAIL("counters_reflect_increments", "4xx count wrong"); return; }
    if (!strstr(buf, "status=\"5xx\"} 1")) { FAIL("counters_reflect_increments", "5xx count wrong"); return; }
    if (!strstr(buf, "tokens_generated_total 42")) { FAIL("counters_reflect_increments", "tokens count wrong"); return; }
    if (!strstr(buf, "active_connections 1")) { FAIL("counters_reflect_increments", "active_connections wrong"); return; }
    if (!strstr(buf, "generations_cancelled_total 1")) { FAIL("counters_reflect_increments", "cancel count wrong"); return; }
    PASS("counters_reflect_increments");
}

static void test_many_increments_no_overflow(void) {
    MetricsState m;
    metrics_init(&m);
    for (int i = 0; i < 100000; i++) metrics_record_request(&m, 200);
    char buf[2048];
    metrics_render(&m, buf, sizeof(buf));
    if (!strstr(buf, "status=\"2xx\"} 100000")) { FAIL("many_increments_no_overflow", "expected 100000"); return; }
    PASS("many_increments_no_overflow");
}

static void test_tiny_buffer_stays_terminated(void) {
    MetricsState m;
    metrics_init(&m);
    char buf[8];
    size_t n = metrics_render(&m, buf, sizeof(buf));
    if (n >= sizeof(buf)) { FAIL("tiny_buffer_stays_terminated", "return value exceeds cap"); return; }
    if (buf[sizeof(buf)-1] != '\0' && strlen(buf) >= sizeof(buf)) {
        FAIL("tiny_buffer_stays_terminated", "not NUL-terminated within cap"); return;
    }
    PASS("tiny_buffer_stays_terminated");
}

/* 2026-11-10: Prometheus histogram semantics: le is inclusive, buckets are
 * cumulative and non-decreasing, +Inf equals _count, _sum adds up. */
static void test_hist_semantics(void) {
    static const double b[] = { 0.1, 0.5, 1.0 };
    Hist h;
    hist_init(&h, b, 3);
    const double v[] = { 0.05, 0.1, 0.2, 0.5, 0.7, 1.0, 3.0, -1.0 };
    for (size_t i = 0; i < sizeof(v) / sizeof(v[0]); i++) hist_observe(&h, v[i]);
    char buf[2048];
    size_t len = 0;
    if (hist_render(&h, "t_h", "help", buf, sizeof(buf), &len) != 0) { FAIL("hist_semantics", "render failed"); return; }
    /* <=0.1: 0.05, 0.1, -1 (as 0) = 3; <=0.5: +0.2, 0.5 = 5; <=1: +0.7, 1.0 = 7; +Inf 8 */
    const char *want[] = { "# TYPE t_h histogram", "t_h_bucket{le=\"0.1\"} 3\n", "t_h_bucket{le=\"0.5\"} 5\n",
                           "t_h_bucket{le=\"1\"} 7\n", "t_h_bucket{le=\"+Inf\"} 8\n", "t_h_count 8\n",
                           "t_h_sum 5.550000\n" };
    for (size_t i = 0; i < sizeof(want) / sizeof(want[0]); i++)
        if (!strstr(buf, want[i])) { printf("%s", buf); FAIL("hist_semantics", want[i]); return; }
    PASS("hist_semantics");
}

/* The serving block renders every histogram and stays terminated when the
 * buffer is too small. */
static void test_serving_render(void) {
    MetricsState m;
    metrics_init(&m);
    MetricsRequest r = { 0.2, 1.4, 0.05, 37, 7, 30, 1 };
    metrics_record_generation(&m, &r);
    metrics_record_itl(&m, 0.2);
    metrics_record_rejection(&m, 429);
    char *buf = (char *)malloc(32768);
    size_t len = 0;
    int rc = metrics_render_serving(&m, buf, 32768, &len);
    const char *want[] = { "davros_time_to_first_token_seconds_count 1", "davros_e2e_request_latency_seconds_bucket{le=\"1.5\"} 1",
                           "davros_request_time_per_output_token_seconds_count 1", "davros_inter_token_latency_seconds_count 1",
                           "davros_prefix_cache_hits_total 30", "davros_prefix_cache_queries_total 37",
                           "davros_admission_rejections_total{code=\"429\"} 1", "davros_request_generation_tokens_bucket{le=\"8\"} 1" };
    int ok = rc == 0;
    for (size_t i = 0; ok && i < sizeof(want) / sizeof(want[0]); i++)
        if (!strstr(buf, want[i])) { printf("missing: %s\n", want[i]); ok = 0; }
    char small[300];
    len = 0;
    int trc = metrics_render_serving(&m, small, sizeof(small), &len);
    if (trc != -1 || strlen(small) >= sizeof(small)) ok = 0;
    free(buf);
    if (ok) PASS("serving_render"); else FAIL("serving_render", "see above");
}

int main(void) {
    printf("=== Phase 22 Metrics Tests ===\n");
    test_hist_semantics();
    test_serving_render();
    test_render_shape();
    test_counters_reflect_increments();
    test_many_increments_no_overflow();
    test_tiny_buffer_stays_terminated();

    printf("\n");
    if (g_failures == 0) { printf("=== All metrics tests passed ===\n"); return 0; }
    printf("=== %d test(s) FAILED ===\n", g_failures);
    return 1;
}
