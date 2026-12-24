/*
 * tests/test_cu_prefill.c: the CUDA module's step time (2026-11-21), the
 * twin of test_vk_prefill. Needs a CUDA build (make CUDA=1) and
 * DAVROS_CU_BENCH=1; skipped otherwise. Runs a prompt of
 * DAVROS_CU_BENCH_ROWS rows (default 512) of DAVROS_TEST_MODEL (default
 * models/smollm2-1.7b-q8_0.gguf) in one step, ROUNDS times after a warm-up;
 * DAVROS_CU_BENCH_DECODE=S times a decode step instead (S slots, one row
 * each, at position DAVROS_CU_BENCH_CTX, default 512, in slots of
 * DAVROS_CU_BENCH_SEQ positions, default the context plus one: split
 * attention's chunks follow the slot's size). DAVROS_CU_BENCH_CHUNK=C with
 * DAVROS_CU_BENCH_DECODE=S adds a prompt chunk of C rows (positions 0 ..
 * C - 1 of one more slot, no logits) after the S decode rows: the mixed step
 * a server runs while a prompt arrives. DAVROS_CU_BENCH_GRAPHS=0 runs every
 * step uncaptured. DAVROS_CU_BENCH_DUMP=<file> writes the first step's
 * logits there (the decode rows', or the prompt's last row's). Prints the median
 * and spread of the host's time and the device's (events). The timed
 * rounds sit between cudaProfilerStart and Stop, for nsys's capture range.
 */
#include "test_harness.h"
#include "backend/backend.h"
#include "cli/model_load.h"
#include "cli/timer.h"
#include "math/simd_dispatch.h"
#include "threading/thread_pool.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#if defined(DAVROS_HAS_CUDA)
#include "cuda/cu_compat.h"
#include "cuda/cu_model.h"

const char *__asan_default_options(void);
const char *__asan_default_options(void) { return "protect_shadow_gap=0"; }   /* see test_cu_model.c */

#define ROUNDS 15

static double now_ms(void) { return (double)timer_now_us() / 1e3; }

static int cmp_d(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y;
}

static void bench(CuDev *d, LoadedModel *M, int n, int slots, int ctx, int max_seq) {
    char err[256] = "";
    const char *cs = getenv("DAVROS_CU_BENCH_CHUNK");
    const int chunk = slots > 0 && cs ? atoi(cs) : 0;
    int ns = slots > 0 ? slots : 1, seq = slots > 0 ? ctx + 1 : n, rows = slots > 0 ? (ctx > ns ? ctx : ns) : n;
    if (slots > 0 && max_seq > seq) seq = max_seq;
    if (chunk > seq) seq = chunk;
    if (ns + chunk > rows) rows = ns + chunk;
    CuModel *g = cu_model_create(d, &M->config, &M->weights, &M->moe_config, 0, M->config.n_layers,
                                 ns + (chunk > 0), seq, rows, err, sizeof(err));
    TEST_ASSERT(g != NULL, "upload the model");
    if (!g) { printf("  %s\n", err); return; }
    /* DAVROS_CU_BENCH_GRAPHS=0: the step runs uncaptured, as a step too large for a graph. */
    const char *gs = getenv("DAVROS_CU_BENCH_GRAPHS");
    if (gs && atoi(gs) == 0) cu_model_set_graphs(g, 0);
    int *tk = (int *)malloc((size_t)rows * sizeof(int)), *ps = (int *)malloc((size_t)rows * sizeof(int));
    int *sl = (int *)calloc((size_t)rows, sizeof(int));
    unsigned char *wt = (unsigned char *)calloc((size_t)rows, 1);
    float *lg = (float *)malloc((size_t)ns * M->config.vocab_size * sizeof(float));
    if (slots == 0) {
        for (int i = 0; i < n; i++) { tk[i] = 1 + (i * 37) % 1000; ps[i] = i; }
        wt[n - 1] = 1;
    } else {
        for (int s = 0; s < ns; s++) {
            for (int i = 0; i < ctx; i++) { tk[i] = 1 + (i * 37 + s) % 1000; ps[i] = i; sl[i] = s; }
            DvStep st = { ctx, tk, NULL, ps, sl, wt, NULL, NULL, NULL, NULL };
            TEST_ASSERT(cu_model_forward(g, &st, NULL) == 0, "context prefill");
        }
        for (int s = 0; s < ns; s++) { tk[s] = 7 + s; ps[s] = ctx; sl[s] = s; wt[s] = 1; }
        /* The prompt chunk of slot ns after the decode rows, as batch_core orders them. */
        for (int i = 0; i < chunk; i++) {
            tk[ns + i] = 1 + (i * 37) % 1000; ps[ns + i] = i; sl[ns + i] = ns; wt[ns + i] = 0;
        }
        n = ns + chunk;
    }
    DvStep st = { n, tk, NULL, ps, sl, wt, NULL, NULL, NULL, NULL };
    double t[ROUNDS], gt[ROUNDS];
    TEST_ASSERT(cu_model_forward(g, &st, lg) == 0, "warm-up step");
    const char *dump = getenv("DAVROS_CU_BENCH_DUMP");
    if (dump) {   /* the step's logits, for a bit compare against another build */
        FILE *f = fopen(dump, "wb");
        const size_t nl = (size_t)(slots > 0 ? ns : 1) * M->config.vocab_size;
        TEST_ASSERT(f && fwrite(lg, sizeof(float), nl, f) == nl, "write DAVROS_CU_BENCH_DUMP");
        if (f) fclose(f);
    }
    cudaProfilerStart();   /* nsys --capture-range=cudaProfilerApi: the timed rounds only */
    for (int r = 0; r < ROUNDS; r++) {
        unsigned long long b0, b1, s0, s1;
        cu_dev_busy(d, &b0, &s0);
        double t0 = now_ms();
        TEST_ASSERT(cu_model_forward(g, &st, lg) == 0, "timed step");
        t[r] = now_ms() - t0;
        cu_dev_busy(d, &b1, &s1);
        gt[r] = (double)(b1 - b0) / 1e6;
    }
    cudaProfilerStop();
    qsort(t, ROUNDS, sizeof(double), cmp_d);
    qsort(gt, ROUNDS, sizeof(double), cmp_d);
    printf("  %s %d rows: median %.2f ms (min %.2f, max %.2f), %.0f tok/s; gpu median %.2f ms "
           "(min %.2f, max %.2f)\n", chunk > 0 ? "mixed" : slots > 0 ? "decode" : "prefill", n,
           t[ROUNDS / 2], t[0], t[ROUNDS - 1],
           n / t[ROUNDS / 2] * 1e3, gt[ROUNDS / 2], gt[0], gt[ROUNDS - 1]);
    free(tk); free(ps); free(sl); free(wt); free(lg);
    cu_model_free(g);
}
#endif

int main(void) {
#if !defined(DAVROS_HAS_CUDA)
    printf("  (built without CUDA: make CUDA=1) skipped\n");
    TEST_SUMMARY();
#else
    if (!getenv("DAVROS_CU_BENCH")) { printf("  (DAVROS_CU_BENCH unset) skipped\n"); TEST_SUMMARY(); }
    tn_simd_init();
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path) path = "models/smollm2-1.7b-q8_0.gguf";
    const char *rs = getenv("DAVROS_CU_BENCH_ROWS");
    int n = rs ? atoi(rs) : 512;
    char err[256] = "";
    CuDev *d = cu_dev_open(-1, err, sizeof(err));
    if (!d) { printf("  (no " CU_API " device: %s) skipped\n", err); TEST_SUMMARY(); }
    printf("  device: %s, model %s\n", cu_dev_name(d), path);
    cu_set_host(dv_backend_host());
    ThreadPool *tp = threadpool_create(4);
    static LoadedModel M;
    TEST_ASSERT(load_gguf_model(&M, path, true, 0, tp, false) == TN_OK, "load model");
    const char *why = cu_model_supported(&M.config, &M.weights, &M.moe_config);
    if (why) printf("  (model not supported on " CU_API ": %s) skipped\n", why);
    else {
        const char *ds = getenv("DAVROS_CU_BENCH_DECODE"), *cs = getenv("DAVROS_CU_BENCH_CTX");
        const char *ss = getenv("DAVROS_CU_BENCH_SEQ");
        bench(d, &M, n, ds ? atoi(ds) : 0, cs ? atoi(cs) : 512, ss ? atoi(ss) : 0);
    }
    loaded_model_free(&M);
    threadpool_destroy(tp);
    cu_dev_close(d);
    TEST_SUMMARY();
#endif
}
