/*
 * tests/test_fit_measure.c: --fit-measure (quant/fit_measure.h) on a real
 * F16 model (DAVROS_TEST_MODEL or models/smollm2.gguf; skipped without one):
 *   - the KL of two rows of logits against a double reference;
 *   - the whole model run from a layer's stored inputs gives the reference
 *     pass's bits (the floor is 0);
 *   - one tensor's KL falls as its type widens (Q2_K > Q4_K > Q8_0 > 0),
 *     the swapped weights are restored after each option, and a second run
 *     over items already measured adds nothing (a resumed run);
 *   - the records and the floor round-trip through a file, and the records
 *     set the fit items' losses.
 */
#include "test_harness.h"
#include "cli/model_load.h"
#include "core/gguf_reader.h"
#include "core/src_tensor.h"
#include "math/simd_dispatch.h"
#include "quant/fit.h"
#include "quant/fit_measure.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static void test_kl(void) {
    float a[5] = { 1.0f, 2.0f, 0.5f, -1.0f, 3.0f }, b[5] = { 1.1f, 1.8f, 0.4f, -0.7f, 3.2f };
    double la = 0, lb = 0, ma = 3.0, mb = 3.2;
    for (int i = 0; i < 5; i++) { la += exp(a[i] - ma); lb += exp(b[i] - mb); }
    la = ma + log(la);
    lb = mb + log(lb);
    double want = 0;
    for (int i = 0; i < 5; i++) want += exp(a[i] - la) * ((a[i] - la) - (b[i] - lb));
    double got = fit_measure_kl(a, b, 5);
    TEST_ASSERT(fabs(got - want) < 1e-6 * want && got > 0, "KL(p || q) of two rows of logits");
    TEST_ASSERT(fit_measure_kl(a, a, 5) < 1e-12, "KL of a row with itself is 0");
}

/* The records of item name, by type; -1 when absent. */
static double rec(const FitMeasureSet *s, const char *name, int type) {
    for (int i = 0; i < s->n; i++)
        if (strcmp(s->r[i].item, name) == 0 && s->r[i].type == type) return s->r[i].dkl;
    return -1;
}

static int g_saves;
static int count_save(const FitMeasureSet *set, double floor, void *user) {
    (void)set;
    *(double *)user = floor;
    g_saves++;
    return 0;
}

static void test_measure_model(void) {
    const char *path = getenv("DAVROS_TEST_MODEL_F16");
    if (!path || !*path) path = "models/smollm2.gguf";
    SrcModel *m = NULL;
    FILE *f = fopen(path, "rb");
    if (!f) {
        printf("  (no model at %s; set DAVROS_TEST_MODEL_F16) skipped\n", path);
        return;
    }
    fclose(f);
    ThreadPool *tp = threadpool_create(4);
    static LoadedModel M;
    static Tokenizer T;
    memset(&M, 0, sizeof(M));
    memset(&T, 0, sizeof(T));
    TEST_ASSERT(src_model_open(&m, path) == TN_OK, "source opens");
    TEST_ASSERT(load_gguf_model(&M, path, false, 64, tp, false) == TN_OK &&
                    tokenizer_load_from_gguf(&T, &M.gguf_hdr) == TN_OK,
                "model loads");
    static const char text[] = "The river town woke slowly that spring. Fishing boats left before "
                               "the light, and by the time the bakery opened its shutters the "
                               "harbor smelled of salt, diesel and warm bread.";
    int toks[128];
    int n = tokenizer_encode(&T, text, strlen(text), toks, 128);
    TEST_ASSERT(n >= 32, "the text has 32 tokens");
    FitMeasureSource src;
    memset(&src, 0, sizeof(src));
    src.cfg = &M.config;
    src.w = &M.weights;
    src.mc = &M.moe_config;
    src.s = M.state;
    src.src = m;
    src.tokens = toks;
    src.n_ctx = 32;
    src.n_chunks = 1;
    src.bos = -1;
    TEST_ASSERT(fit_measure_supported(&src), "the batched forward runs it");
    /* Two items of one layer and one of the last: kept small for the test. */
    FitItems all, it;
    TEST_ASSERT(fit_items_build(&all, m, "kquant", FIT_TARGET_DISK, -1) == 0, "items built");
    memset(&it, 0, sizeof(it));
    it.items = calloc(3, sizeof(FitItem));
    char last[64];
    snprintf(last, sizeof(last), "blk.%d.attn_v.weight", M.config.n_layers - 1);
    for (int i = 0; i < all.n; i++)
        if (!strcmp(all.items[i].name, "blk.3.ffn_down.weight") ||
            !strcmp(all.items[i].name, "blk.3.attn_q.weight") || !strcmp(all.items[i].name, last))
            it.items[it.n++] = all.items[i];
    TEST_ASSERT(it.n == 3, "three items picked");
    const tn_i8 *before = M.weights.w2[3];
    const int before_t = M.weights.w2_type[3];
    FitMeasureSet set;
    memset(&set, 0, sizeof(set));
    double floor = -1;
    g_saves = 0;
    TEST_ASSERT(fit_measure_run(&src, &it, &set, count_save, NULL, &floor, tp) == TN_OK,
                "measured");
    printf("  floor %.3g; ffn_down Q2_K %.4g Q4_K %.4g Q8_0 %.4g; attn_q Q4_0 %.4g\n", floor,
           rec(&set, "blk.3.ffn_down.weight", GGUF_TYPE_Q2_K),
           rec(&set, "blk.3.ffn_down.weight", GGUF_TYPE_Q4_K),
           rec(&set, "blk.3.ffn_down.weight", GGUF_TYPE_Q8_0),
           rec(&set, "blk.3.attn_q.weight", GGUF_TYPE_Q4_0));
    /* Rounding of the double sum: a few 1e-16 (a single differing logit
     * gives about 1e-9). */
    TEST_ASSERT(floor >= 0 && floor < 1e-12,
                "a rerun from a layer's stored inputs gives the reference's logits");
    TEST_ASSERT(g_saves == 3, "saved after each item");
    const double q2 = rec(&set, "blk.3.ffn_down.weight", GGUF_TYPE_Q2_K);
    const double q4 = rec(&set, "blk.3.ffn_down.weight", GGUF_TYPE_Q4_K);
    const double q8 = rec(&set, "blk.3.ffn_down.weight", GGUF_TYPE_Q8_0);
    TEST_ASSERT(q2 > q4 && q4 > q8 && q8 > 0, "the KL falls as the type widens");
    TEST_ASSERT(rec(&set, last, GGUF_TYPE_Q8_0) > 0, "the last layer's tensor is measured");
    TEST_ASSERT(M.weights.w2[3] == before && M.weights.w2_type[3] == before_t,
                "the source's weights are restored");
    /* A resumed run: every item is in the set, nothing is added. */
    const int had = set.n;
    TEST_ASSERT(fit_measure_run(&src, &it, &set, count_save, NULL, &floor, tp) == TN_OK &&
                    set.n == had && g_saves == 3,
                "a run over measured items adds nothing");
    /* Round trip and apply. */
    const char *file = tn_test_tmp("fit_measure.json");
    TEST_ASSERT(fit_measure_save(&set, file, "smollm2", &src, floor) == 0, "saved");
    FitMeasureSet back;
    const double q4b = fit_measure_load(&back, file) == 0 && back.n == set.n
                           ? rec(&back, "blk.3.ffn_down.weight", GGUF_TYPE_Q4_K)
                           : -1;
    TEST_ASSERT(fabs(q4b - q4) <= 1e-8 * q4, "the records round-trip (9 digits)");
    /* The floor too: a resume with nothing left to measure writes it back. */
    TEST_ASSERT(fabs(back.floor - floor) <= 1e-5 * fabs(floor), "the floor round-trips");
    int mapped = 0;
    fit_measure_apply(&all, &back, &mapped);
    double l4 = -1;
    for (int i = 0; i < all.n; i++)
        if (!strcmp(all.items[i].name, "blk.3.ffn_down.weight"))
            for (int o = 0; o < all.items[i].n_opt; o++)
                if (all.items[i].type[o] == GGUF_TYPE_Q4_K) l4 = all.items[i].opt[o].loss;
    TEST_ASSERT(mapped == 3 && l4 == q4b, "the records set the fit items' losses");
    fit_measure_set_free(&back);
    fit_measure_set_free(&set);
    free(it.items);
    fit_items_free(&all);
    tokenizer_free(&T);
    loaded_model_free(&M);
    src_model_close(m);
    threadpool_destroy(tp);
}

int main(void) {
    tn_simd_init();
    printf("=== quant/fit_measure ===\n");
    RUN_TEST(test_kl);
    RUN_TEST(test_measure_model);
    TEST_SUMMARY();
}
