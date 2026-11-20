/*
 * tests/test_vk_prefill.c: the Vulkan prefill step's time (2026-11-19).
 * Needs a Vulkan build (make VULKAN=1) and DAVROS_VK_BENCH=1; skipped
 * otherwise, so the suite does not spend GPU time on it. Runs a prompt of
 * DAVROS_VK_BENCH_ROWS rows (default 512) of DAVROS_TEST_MODEL (default
 * models/smollm2-1.7b-q8_0.gguf) in one step, ROUNDS times after a warm-up,
 * and prints the median and the spread of the host's time and the GPU's
 * (timestamps: what clock changes between rounds do not hide); with DAVROS_VK_PROFILE=1 also the
 * per-kernel GPU times of the last round.
 */
#include "test_harness.h"
#include "backend/backend.h"
#include "cli/model_load.h"
#include "gpu/vk.h"
#include "gpu/vk_model.h"
#include "math/simd_dispatch.h"
#include "threading/thread_pool.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(DAVROS_HAS_VULKAN)
#define ROUNDS 15

static double now_ms(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* Times ROUNDS prefill steps of n rows on slot 0 from position 0. */
static void bench(VkCtx *vk, LoadedModel *M, int n) {
    char err[256] = "";
    VkModel *g = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, 1, n, n, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model");
    if (!g) { printf("  %s\n", err); return; }
    int *tk = (int *)malloc((size_t)n * sizeof(int)), *ps = (int *)malloc((size_t)n * sizeof(int));
    int *sl = (int *)calloc((size_t)n, sizeof(int));
    unsigned char *wt = (unsigned char *)calloc((size_t)n, 1);
    float *lg = (float *)malloc((size_t)M->config.vocab_size * sizeof(float));
    for (int i = 0; i < n; i++) { tk[i] = 1 + (i * 37) % 1000; ps[i] = i; }
    wt[n - 1] = 1;
    double t[ROUNDS], gt[ROUNDS];
    TEST_ASSERT(vk_model_forward(g, tk, ps, sl, wt, n, lg) == 0, "warm-up step");
    if (vk_profiling(vk)) vk_model_profile_report(g, stderr);
    for (int r = 0; r < ROUNDS; r++) {
        unsigned long long b0, b1, s0, s1;
        vk_busy(vk, &b0, &s0);
        double t0 = now_ms();
        TEST_ASSERT(vk_model_forward(g, tk, ps, sl, wt, n, lg) == 0, "prefill step");
        t[r] = now_ms() - t0;
        vk_busy(vk, &b1, &s1);
        gt[r] = (double)(b1 - b0) / 1e6;
    }
    qsort(t, ROUNDS, sizeof(double), cmp_d);
    qsort(gt, ROUNDS, sizeof(double), cmp_d);
    printf("  prefill %d rows: median %.2f ms (min %.2f, max %.2f), %.0f tok/s; gpu median %.2f ms "
           "(min %.2f, max %.2f)\n", n, t[ROUNDS / 2], t[0], t[ROUNDS - 1], n / t[ROUNDS / 2] * 1e3,
           gt[ROUNDS / 2], gt[0], gt[ROUNDS - 1]);
    if (vk_profiling(vk)) vk_model_profile_report(g, stdout);
    free(tk); free(ps); free(sl); free(wt); free(lg);
    vk_model_free(g);
}
#endif

int main(void) {
#if !defined(DAVROS_HAS_VULKAN)
    printf("  (built without Vulkan: make VULKAN=1) skipped\n");
    TEST_SUMMARY();
#else
    if (!getenv("DAVROS_VK_BENCH")) { printf("  (DAVROS_VK_BENCH unset) skipped\n"); TEST_SUMMARY(); }
    tn_simd_init();
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path) path = "models/smollm2-1.7b-q8_0.gguf";
    const char *rs = getenv("DAVROS_VK_BENCH_ROWS");
    int n = rs ? atoi(rs) : 512;
    char err[256] = "";
    const char *dv = getenv("DAVROS_VK_DEVICE");
    VkCtx *vk = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
    if (!vk) { printf("  (no Vulkan device: %s) skipped\n", err); TEST_SUMMARY(); }
    printf("  device: %s, model %s\n", vk_device_name(vk), path);
    vk_model_set_host(dv_backend_host());
    ThreadPool *tp = threadpool_create(4);
    static LoadedModel M;
    TEST_ASSERT(load_gguf_model(&M, path, true, 0, tp, false) == TN_OK, "load model");
    {
        /* Which projection formats the model has (layer 0 and its FFN down). */
        const TransformerWeights *w = &M.weights;
        printf("  layer 0 types (loader's): q %d k %d v %d o %d gate %d down %d up %d, head %s\n",
               w->wq_type[0], w->wk_type[0], w->wv_type[0], w->wo_type[0], w->w1_type[0],
               w->w2_type[0], w->w3_type[0], w->wcls_raw ? "raw" : "f16");
    }
    const char *why = vk_model_supported(&M.config, &M.weights, &M.moe_config);
    if (why) printf("  (model not supported on the GPU: %s) skipped\n", why);
    else bench(vk, &M, n);
    loaded_model_free(&M);
    threadpool_destroy(tp);
    vk_close(vk);
    TEST_SUMMARY();
#endif
}
