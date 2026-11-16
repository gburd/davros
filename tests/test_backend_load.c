/*
 * tests/test_backend_load.c: dv_backend_load (backend/backend.h,
 * 2026-11-15) and the CPU backend's whole-model part.
 *
 * Checked: "cpu" is the built-in backend and is not a module; an unknown
 * name and a bad name fail with a message naming the module and where it
 * was looked for; modules built for another ABI, against another
 * TransformerWeights size, or by another davros version (build/tests/
 * davros-fake{abi,size,id}.so, next to this binary; CMake puts them in
 * test-modules/ and sets DAVROS_BACKEND_PATH) are refused with a message
 * naming what differs, and one built with this tree (davros-fakeok.so)
 * loads. With a model (DAVROS_TEST_MODEL or
 * models/smollm2-q8_0.gguf), a CPU part holding every layer gives the bits
 * of transformer_forward_multi_ex for the same rows, across two steps that
 * mix two slots.
 */
#include "test_harness.h"
#include "backend/backend.h"
#include "backend/cpu_backend.h"
#include "cli/model_load.h"
#include "math/simd_dispatch.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"
#include "transformer/forward.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_loader(void) {
    char err[512] = "";
    const DvBackendOps *cpu = dv_backend_load("cpu", err, sizeof(err));
    TEST_ASSERT(cpu != NULL && cpu == dv_backend_cpu(), "cpu is the built-in backend");
    TEST_ASSERT(cpu && cpu->abi == DV_BACKEND_ABI && cpu->size == sizeof(DvBackendOps) &&
                strcmp(cpu->name, "cpu") == 0, "cpu ops carry this ABI");

    err[0] = '\0';
    TEST_ASSERT(dv_backend_load("nosuch", err, sizeof(err)) == NULL, "unknown backend fails");
    printf("  unknown: %s\n", err);
    TEST_ASSERT(strstr(err, "davros-nosuch.so") && strstr(err, "DAVROS_BACKEND_PATH"),
                "the message names the module and where it was looked for");

    err[0] = '\0';
    TEST_ASSERT(dv_backend_load("../x", err, sizeof(err)) == NULL && err[0], "a path is not a name");

    err[0] = '\0';
    TEST_ASSERT(dv_backend_load("fakeabi", err, sizeof(err)) == NULL, "wrong-ABI module refused");
    printf("  wrong ABI: %s\n", err);
    TEST_ASSERT(strstr(err, "ABI") && strstr(err, "rebuild"), "the message says the ABI and to rebuild");

    /* The module reads the host's model structs: another layout or another
     * build is refused by the module's entry, naming what differs. */
    err[0] = '\0';
    TEST_ASSERT(dv_backend_load("fakesize", err, sizeof(err)) == NULL,
                "a module built against a larger TransformerWeights is refused");
    printf("  other sizeof: %s\n", err);
    TEST_ASSERT(strstr(err, "TransformerWeights") && strstr(err, "rebuild"),
                "the message names the struct and says to rebuild");
    err[0] = '\0';
    TEST_ASSERT(dv_backend_load("fakeid", err, sizeof(err)) == NULL,
                "a module built by another davros version is refused");
    printf("  other build: %s\n", err);
    TEST_ASSERT(strstr(err, "v0.0.1-other-build") && strstr(err, dv_backend_host()->build.id),
                "the message names both versions");
    err[0] = '\0';
    const DvBackendOps *ok = dv_backend_load("fakeok", err, sizeof(err));
    TEST_ASSERT(ok != NULL && strcmp(ok->name, "fake") == 0,
                "a module built with this tree loads");
    if (!ok) printf("  same build: %s\n", err);
}

/* The whole model as one CPU part vs transformer_forward_multi_ex. */
static void test_cpu_whole_model(void) {
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    if (!f) { printf("  (no model at %s) CPU part skipped\n", path); return; }
    fclose(f);
    ThreadPool *tp = threadpool_create(4);
    static LoadedModel M;
    memset(&M, 0, sizeof(M));
    if (load_gguf_model(&M, path, true, 0, tp, false) != TN_OK) {
        TEST_ASSERT(0, "load model");
        threadpool_destroy(tp);
        return;
    }
    const DvBackendOps *ops = dv_backend_cpu();
    char err[256] = "";
    cpu_backend_set_pool(tp);
    DvDevice *d = ops->open(-1, err, sizeof(err));
    TEST_ASSERT(d != NULL, "open the CPU device");
    const char *why = d ? ops->supported(d, &M.config, &M.weights, &M.moe_config) : "no device";
    if (why) {
        printf("  (model not batchable: %s) CPU part skipped\n", why);
        ops->close(d); loaded_model_free(&M); threadpool_destroy(tp);
        return;
    }
    enum { ROWS = 6, SEQ = 64 };
    DvPartSpec spec = { 0, M.config.n_layers, 2, SEQ, ROWS };
    DvPart *p = ops->part_create(d, &M.config, &M.weights, &spec, err, sizeof(err));
    TEST_ASSERT(p != NULL, "whole-model CPU part");
    RunState ref[2];
    memset(ref, 0, sizeof(ref));
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    int V = M.config.vocab_size;
    float *want_l = (float *)malloc((size_t)ROWS * V * sizeof(float));
    int ok = p && want_l && run_state_alloc(&ref[0], &M.config, SEQ) == TN_OK &&
             run_state_alloc(&ref[1], &M.config, SEQ) == TN_OK &&
             spec_batch_scratch_alloc(&sb, &M.config, ROWS) == TN_OK;
    TEST_ASSERT(ok, "reference state");
    /* Step 1: slot 0 prefills 4 tokens, slot 1 two (last rows want logits).
     * Step 2: one decode row each. */
    static const int t1[ROWS] = { 1, 504, 3458, 314, 260, 3575 }, p1[ROWS] = { 0, 1, 2, 3, 0, 1 },
                     s1[ROWS] = { 0, 0, 0, 0, 1, 1 };
    static const unsigned char w1[ROWS] = { 0, 0, 0, 1, 0, 1 };
    static const int t2[2] = { 282, 4649 }, p2[2] = { 4, 2 }, s2[2] = { 0, 1 };
    for (int step = 0; ok && step < 2; step++) {
        int n = step ? 2 : ROWS;
        const int *tk = step ? t2 : t1, *ps = step ? p2 : p1, *sl = step ? s2 : s1;
        const unsigned char *wt = step ? NULL : w1;
        int n_want = step ? 2 : 2;
        RunState *st[ROWS];
        for (int r = 0; r < n; r++) st[r] = &ref[sl[r]];
        TEST_ASSERT(transformer_forward_multi_ex(tk, ps, st, n, wt, &M.config, &M.weights, &sb,
                                                 &M.moe_config, tp, want_l) == TN_OK, "reference step");
        DvStep s = { n, tk, NULL, ps, sl, wt };
        int fd = 0;
        TEST_ASSERT(ops->begin(p, &s, &fd) == 0 && fd == -1, "CPU step runs synchronously");
        float *got = ops->end(p);
        TEST_ASSERT(got && memcmp(got, want_l, (size_t)n_want * V * sizeof(float)) == 0,
                    "whole-model CPU part: same bits as transformer_forward_multi_ex");
    }
    unsigned long long busy = 0, steps = 0;
    ops->busy(d, &busy, &steps);
    TEST_ASSERT(steps == 2 && busy > 0, "busy time and steps counted");
    spec_batch_scratch_free(&sb);
    run_state_free(&ref[0]);
    run_state_free(&ref[1]);
    free(want_l);
    ops->part_free(p);
    ops->close(d);
    cpu_backend_set_pool(NULL);
    loaded_model_free(&M);
    threadpool_destroy(tp);
}

int main(void) {
    tn_simd_init();
    test_loader();
    test_cpu_whole_model();
    TEST_SUMMARY();
}
