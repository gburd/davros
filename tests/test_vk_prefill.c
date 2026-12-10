/*
 * tests/test_vk_prefill.c: the Vulkan prefill step's time (2026-11-19).
 * Needs a Vulkan build (make VULKAN=1) and DAVROS_VK_BENCH=1; skipped
 * otherwise, so the suite does not spend GPU time on it. Runs a prompt of
 * DAVROS_VK_BENCH_ROWS rows (default 512) of DAVROS_TEST_MODEL (default
 * models/smollm2-1.7b-q8_0.gguf) in one step, ROUNDS times after a warm-up,
 * and prints the median and the spread of the host's time and the GPU's
 * (timestamps: what clock changes between rounds do not hide); with DAVROS_VK_PROFILE=1 also the
 * per-kernel GPU times of the last round. DAVROS_VK_BENCH_DECODE=S (2026-11-20)
 * times a decode step instead: S slots, one row each, at position
 * DAVROS_VK_BENCH_CTX (default 512) after a prefill of that context, as
 * a batched server step at concurrency S; DAVROS_VK_BENCH_CHUNK=c puts a
 * c-row prompt chunk in place of the last slot's row (a mixed step).
 * DAVROS_VK_BENCH_TAIL=c with DAVROS_VK_BENCH_DECODE=1 times one slot's
 * c-row chunk at positions ctx onward, after its history (2026-12-02).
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

#include <xtc.h>

#if defined(DAVROS_HAS_VULKAN)
#define ROUNDS 15

static double now_ms(void) { return (double)xtc_clock_mono() / 1e6; }

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

/* Times ROUNDS prefill steps of n rows on slot 0 from position 0; with
 * slots > 0, ROUNDS decode steps of one row per slot at position ctx,
 * each slot prefilled to ctx first. */
static void bench(VkCtx *vk, LoadedModel *M, int n, int slots, int ctx) {
    char err[256] = "";
    const char *tl = getenv("DAVROS_VK_BENCH_TAIL");
    int ns = slots > 0 ? slots : 1, seq = slots > 0 ? ctx + 1 + (tl ? atoi(tl) : 0) : n;
    int rows = slots > 0 ? (ctx > ns ? ctx : ns) : n;
    VkModel *g = vk_model_create(vk, &M->config, &M->weights, &M->moe_config, ns, seq, rows, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model");
    if (!g) { printf("  %s\n", err); return; }
    int *tk = (int *)malloc((size_t)n * sizeof(int)), *ps = (int *)malloc((size_t)n * sizeof(int));
    int *sl = (int *)calloc((size_t)n, sizeof(int));
    unsigned char *wt = (unsigned char *)calloc((size_t)n, 1);
    float *lg = (float *)malloc((size_t)M->config.vocab_size * sizeof(float));
    for (int i = 0; i < n; i++) { tk[i] = 1 + (i * 37) % 1000; ps[i] = i; }
    wt[n - 1] = 1;
    if (slots > 0) {
        /* Each slot's context, then the decode step's rows: one per slot. */
        free(tk); free(ps); free(sl); free(wt);
        tk = (int *)malloc((size_t)rows * sizeof(int)); ps = (int *)malloc((size_t)rows * sizeof(int));
        sl = (int *)malloc((size_t)rows * sizeof(int)); wt = (unsigned char *)calloc((size_t)rows, 1);
        for (int s = 0; s < ns; s++) {
            for (int i = 0; i < ctx; i++) { tk[i] = 1 + (i * 37 + s) % 1000; ps[i] = i; sl[i] = s; }
            TEST_ASSERT(vk_model_forward(g, tk, ps, sl, wt, ctx, NULL) == 0, "context prefill");
        }
        for (int s = 0; s < ns; s++) { tk[s] = 7 + s; ps[s] = ctx; sl[s] = s; wt[s] = 1; }
        n = ns;
        /* DAVROS_VK_BENCH_CHUNK=c: the step also holds c prompt rows of the
         * last slot from position 0, as the server's mixed steps do. */
        const char *cs = getenv("DAVROS_VK_BENCH_CHUNK");
        int chunk = cs ? atoi(cs) : 0;
        if (chunk > 0 && ns > 1 && n + chunk <= rows) {
            n = ns - 1;
            for (int i = 0; i < chunk; i++) { tk[n] = 1 + i; ps[n] = i; sl[n] = ns - 1; wt[n] = i == chunk - 1; n++; }
        }
        /* DAVROS_VK_BENCH_TAIL=c (2026-12-02): one slot, a c-row prompt chunk at positions
         * ctx .. ctx + c - 1 after its ctx-token history, as a long prompt's last chunk (the
         * case attn_rows' split-K is for). The model holds ctx + c positions. */
        const char *ts = getenv("DAVROS_VK_BENCH_TAIL");
        int tail = ts ? atoi(ts) : 0;
        if (tail > 0 && ns == 1 && tail <= rows) {
            n = 0;
            for (int i = 0; i < tail; i++) {
                tk[n] = 3 + i; ps[n] = ctx + i; sl[n] = 0; wt[n] = i == tail - 1; n++;
            }
        }
        free(lg);
        lg = (float *)malloc((size_t)ns * M->config.vocab_size * sizeof(float));
    }
    double t[ROUNDS], gt[ROUNDS];
    TEST_ASSERT(vk_model_forward(g, tk, ps, sl, wt, n, lg) == 0, "warm-up step");
    if (vk_profiling(vk)) vk_model_profile_report(g, stderr);
    /* DAVROS_VK_BENCH_CUTS=b (2026-12-10): the warm-up step's logits against the same step with
     * a submit budget of b multiply-adds (1: a submit a layer half), bit for bit; 0 runs it in
     * one submit. vk_model_set_submit_budget: the cuts must not change a bit. */
    const char *cb = getenv("DAVROS_VK_BENCH_CUTS");
    if (cb) {
        size_t lb = (size_t)ns * M->config.vocab_size * sizeof(float);
        float *ref = (float *)malloc(lb);
        double was = vk_model_submit_budget(g);
        if (ref) memcpy(ref, lg, lb);
        vk_model_set_submit_budget(g, atof(cb));
        unsigned long long c0, k0, c1, k1;
        vk_busy(vk, &c0, &k0);
        int ok = ref && vk_model_forward(g, tk, ps, sl, wt, n, lg) == 0;
        vk_busy(vk, &c1, &k1);
        vk_model_set_submit_budget(g, was);
        TEST_ASSERT(ok, "the step at the other submit budget");
        int same = ok && memcmp(ref, lg, lb) == 0;
        printf("  submit budget %.3g against %.3g: %llu submit(s), logits %s\n", atof(cb), was,
               k1 - k0, same ? "the same bits" : "differ");
        TEST_ASSERT(same, "a step's logits do not depend on its submit cuts");
        free(ref);
        if (vk_profiling(vk)) vk_model_profile_report(g, stderr);
    }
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
    printf("  %s %d rows: median %.2f ms (min %.2f, max %.2f), %.0f tok/s; gpu median %.2f ms "
           "(min %.2f, max %.2f)\n", slots > 0 ? "decode" : "prefill", n, t[ROUNDS / 2], t[0], t[ROUNDS - 1], n / t[ROUNDS / 2] * 1e3,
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
    const int loaded = load_gguf_model(&M, path, true, 0, tp, false) == TN_OK;
    TEST_ASSERT(loaded, "load model");
    if (!loaded) { threadpool_destroy(tp); vk_close(vk); TEST_SUMMARY(); }
    {
        /* Which projection formats the model has (layer 0 and its FFN down). */
        const TransformerWeights *w = &M.weights;
        printf("  layer 0 types (loader's): q %d k %d v %d o %d gate %d down %d up %d, head %s\n",
               w->wq_type[0], w->wk_type[0], w->wv_type[0], w->wo_type[0], w->w1_type[0],
               w->w2_type[0], w->w3_type[0], w->wcls_raw ? "raw" : "f16");
    }
    const char *why = vk_model_supported(&M.config, &M.weights, &M.moe_config);
    if (why) printf("  (model not supported on the GPU: %s) skipped\n", why);
    else {
        const char *ds = getenv("DAVROS_VK_BENCH_DECODE"), *cs = getenv("DAVROS_VK_BENCH_CTX");
        bench(vk, &M, n, ds ? atoi(ds) : 0, cs ? atoi(cs) : 512);
    }
    loaded_model_free(&M);
    threadpool_destroy(tp);
    vk_close(vk);
    TEST_SUMMARY();
#endif
}
