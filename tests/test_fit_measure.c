/*
 * tests/test_fit_measure.c: --fit-measure (quant/fit_measure.h) on a real
 * F16 model (DAVROS_TEST_MODEL_F16 or models/smollm2.gguf; skipped without
 * one, or when its weights are quantized):
 *   - the KL of two rows of logits against a double reference;
 *   - the whole model run from a layer's stored inputs gives the reference
 *     pass's bits (the floor is 0);
 *   - one tensor's KL falls as its type widens (Q2_K > Q4_K > Q8_0 > 0),
 *     the swapped weights are restored after each option, and a second run
 *     over items already measured adds nothing (a resumed run);
 *   - the records and the floor round-trip through a file, and the records
 *     set the fit items' losses;
 *   - on a written two-layer Mixtral (F32), a routed-expert item (gate with
 *     up, and down) is measured, its KL falls with the type and the expert
 *     pointers are restored; shared experts, fused tensors and Phi-3's fused
 *     gate+up keep the proxy;
 *   - the reference pass's bytes are checked for overflow.
 */
#include "test_harness.h"
#include "cli/model_load.h"
#include "core/gguf_reader.h"
#include "core/src_tensor.h"
#include "math/simd_dispatch.h"
#include "quant/fit.h"
#include "quant/fit_measure.h"
#include "quant/gguf_write.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/tokenizer_gguf.h"

#include <math.h>
#include <stdint.h>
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

/* The GGUF type of the source's tensor called name, or -1 if it has none. */
static int src_tensor_type(const SrcModel *m, const char *name) {
    SrcTensor t;
    for (size_t i = 0; i < src_model_n_tensors(m); i++)
        if (src_model_tensor(m, i, &t) == 0 && strcmp(t.name, name) == 0) return t.dtype;
    return -1;
}

static int g_saves;

/* The last progress call's share of would-differ picks. */
static double g_differ;
static void note_differ(int done, int total, const char *item, double seconds, double floor,
                        double differ, void *user) {
    (void)done; (void)total; (void)item; (void)seconds; (void)floor; (void)user;
    g_differ = differ;
}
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
    TEST_ASSERT(src_model_open(&m, path) == TN_OK, "source opens");
    if (!m) return;
    /* The KL checks below need a source wider than every type they try:
     * from a Q8_0 file the Q8_0 option rewrites the tensor bit for bit and
     * its KL is exactly 0. */
    const int src_type = src_tensor_type(m, "blk.3.ffn_down.weight");
    if (src_type != GGUF_TYPE_F32 && src_type != GGUF_TYPE_F16 && src_type != GGUF_TYPE_BF16) {
        printf("  (%s: blk.3.ffn_down.weight is %s, not F32, F16 or BF16; set "
               "DAVROS_TEST_MODEL_F16 to SmolLM2-135M-Instruct-f16.gguf) skipped\n",
               path, src_type < 0 ? "missing" : gguf_type_name((GGUFType)src_type));
        src_model_close(m);
        return;
    }
    ThreadPool *tp = threadpool_create(4);
    static LoadedModel M;
    static Tokenizer T;
    memset(&M, 0, sizeof(M));
    memset(&T, 0, sizeof(T));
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
    TEST_ASSERT(fit_items_build(&all, m, "kquant", FIT_TARGET_DISK, NULL) == 0, "items built");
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

/* ── A mixture-of-experts item ───────────────────────────────────────── */

#define MD 256 /* width */
#define MF 256 /* expert width */
#define MV 64  /* vocabulary */
#define ME 4   /* experts, top 2 */

static uint32_t g_rng = 4242;
static float frand(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((float)(g_rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

static void put(GgufWriter *w, uint64_t n, float scale, int ones) {
    float *b = malloc(sizeof(float) * n);
    for (uint64_t i = 0; i < n; i++) b[i] = ones ? 1.0f : scale * frand();
    gw_tensor_data(w, b, sizeof(float) * n);
    free(b);
}

/* Two Mixtral layers (llama with stacked experts), F32: what --fit-measure
 * loads from a high-precision MoE source. */
static const char *write_moe(void) {
    const char *path = tn_test_tmp("fit_measure_moe.gguf");
    GgufWriter w;
    if (gw_init(&w, path) != 0) return NULL;
    gw_kv_str(&w, "general.architecture", "llama");
    gw_kv_u32(&w, "llama.block_count", 2);
    gw_kv_u32(&w, "llama.embedding_length", MD);
    gw_kv_u32(&w, "llama.feed_forward_length", MF);
    gw_kv_u32(&w, "llama.attention.head_count", 4);
    gw_kv_u32(&w, "llama.attention.head_count_kv", 2);
    gw_kv_u32(&w, "llama.context_length", 64);
    gw_kv_u32(&w, "llama.expert_count", ME);
    gw_kv_u32(&w, "llama.expert_used_count", 2);
    gw_kv_f32(&w, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    uint64_t d2[2], d3[3] = { MD, MF, ME }, d1[1] = { MD };
    d2[0] = MD; d2[1] = MV;
    gw_tensor(&w, "token_embd.weight", 2, d2, GGUF_TYPE_F32, 0);
    gw_tensor(&w, "output_norm.weight", 1, d1, GGUF_TYPE_F32, 0);
    char n[64];
    for (int l = 0; l < 2; l++) {
        static const char *const sq[] = { "attn_q", "attn_k", "attn_v", "attn_output" };
        snprintf(n, sizeof(n), "blk.%d.attn_norm.weight", l);
        gw_tensor(&w, n, 1, d1, GGUF_TYPE_F32, 0);
        snprintf(n, sizeof(n), "blk.%d.ffn_norm.weight", l);
        gw_tensor(&w, n, 1, d1, GGUF_TYPE_F32, 0);
        for (int i = 0; i < 4; i++) {
            d2[0] = MD;
            d2[1] = i == 1 || i == 2 ? MD / 2 : MD;
            snprintf(n, sizeof(n), "blk.%d.%s.weight", l, sq[i]);
            gw_tensor(&w, n, 2, d2, GGUF_TYPE_F32, 0);
        }
        d2[0] = MD;
        d2[1] = ME;
        snprintf(n, sizeof(n), "blk.%d.ffn_gate_inp.weight", l);
        gw_tensor(&w, n, 2, d2, GGUF_TYPE_F32, 0);
        static const char *const sx[] = { "ffn_gate_exps", "ffn_up_exps", "ffn_down_exps" };
        for (int i = 0; i < 3; i++) {
            snprintf(n, sizeof(n), "blk.%d.%s.weight", l, sx[i]);
            gw_tensor(&w, n, 3, d3, GGUF_TYPE_F32, 0);
        }
    }
    gw_begin(&w);
    put(&w, (uint64_t)MD * MV, 2.0f, 0);
    put(&w, MD, 0, 1);
    for (int l = 0; l < 2; l++) {
        put(&w, MD, 0, 1);
        put(&w, MD, 0, 1);
        put(&w, (uint64_t)MD * MD, 0.06f, 0);
        put(&w, (uint64_t)MD * MD / 2, 0.06f, 0);
        put(&w, (uint64_t)MD * MD / 2, 0.06f, 0);
        put(&w, (uint64_t)MD * MD, 0.06f, 0);
        put(&w, (uint64_t)MD * ME, 0.3f, 0);
        /* Large enough that the experts move the logits, unlike the
         * attention's 0.06. */
        for (int i = 0; i < 3; i++) put(&w, (uint64_t)MD * MF * ME, 0.5f, 0);
    }
    return gw_finish(&w) == 0 ? path : NULL;
}

/* A routed-expert item: the gate item carries its layer's up tensor
 * (FitItem.also), both are swapped in at one type, measured, and restored;
 * the KL falls as the type widens.  A shared expert and a fused tensor are
 * left to the proxy. */
static void test_measure_moe(void) {
    const char *path = write_moe();
    TEST_ASSERT(path != NULL, "MoE model written");
    if (!path) return;
    ThreadPool *tp = threadpool_create(2);
    static LoadedModel M;
    memset(&M, 0, sizeof(M));
    SrcModel *m = NULL;
    TEST_ASSERT(src_model_open(&m, path) == TN_OK &&
                    load_gguf_model(&M, path, false, 64, tp, false) == TN_OK && M.moe_config.is_moe,
                "MoE model loads");
    if (!m || !M.moe_config.is_moe) {
        if (m) src_model_close(m);
        threadpool_destroy(tp);
        return;
    }
    int toks[64];
    for (int i = 0; i < 64; i++) toks[i] = (i * 7 + 3) % MV;
    FitMeasureSource src;
    memset(&src, 0, sizeof(src));
    src.cfg = &M.config;
    src.w = &M.weights;
    src.mc = &M.moe_config;
    src.s = M.state;
    src.src = m;
    src.tokens = toks;
    src.n_ctx = 32;
    src.n_chunks = 2;
    src.bos = -1;
    FitItems all, it;
    TEST_ASSERT(fit_items_build(&all, m, "kquant", FIT_TARGET_DISK, NULL) == 0, "items built");
    memset(&it, 0, sizeof(it));
    it.items = calloc(2, sizeof(FitItem));
    for (int i = 0; i < all.n; i++)
        if (!strcmp(all.items[i].name, "blk.0.ffn_gate_exps.weight") ||
            !strcmp(all.items[i].name, "blk.0.ffn_down_exps.weight"))
            it.items[it.n++] = all.items[i];
    TEST_ASSERT(it.n == 2 && it.items[0].also, "the gate item carries the up tensor");
    TEST_ASSERT(fit_measure_supported(&src), "a Mixtral source can be measured");
    /* Gemma 4's MoE FFN routes on its own (no fixed routing): refused. */
    struct Gemma4Weights *g4 = M.weights.g4;
    M.weights.g4 = (struct Gemma4Weights *)&src;
    TEST_ASSERT(!fit_measure_supported(&src), "a Gemma 4 MoE source is refused");
    M.weights.g4 = g4;
    tn_i8 *w1 = M.weights.moe_w1[0][1], *w3 = M.weights.moe_w3[0][1];
    const int t13 = M.weights.expert_w13_quant_per_layer[0];
    FitMeasureSet set;
    memset(&set, 0, sizeof(set));
    TEST_ASSERT(fit_measure_run(&src, &it, &set, NULL, NULL, NULL, tp) == TN_OK, "measured");
    const double g2 = rec(&set, "blk.0.ffn_gate_exps.weight", GGUF_TYPE_Q2_K);
    const double g8 = rec(&set, "blk.0.ffn_gate_exps.weight", GGUF_TYPE_Q8_0);
    const double d2 = rec(&set, "blk.0.ffn_down_exps.weight", GGUF_TYPE_Q2_K);
    const double d8 = rec(&set, "blk.0.ffn_down_exps.weight", GGUF_TYPE_Q8_0);
    printf("  gate+up experts Q2_K %.4g Q8_0 %.4g; down experts Q2_K %.4g Q8_0 %.4g\n", g2, g8,
           d2, d8);
    TEST_ASSERT(g2 > g8 && g8 > 0 && d2 > d8 && d8 > 0, "the experts' KL falls as the type widens");
    /* Fixed routing (ROADMAP 5.17, LookAtMyQuant's FixedRouting): layer 1's
     * router sits after layer 0's experts, so quantizing them to Q2_K moves
     * some of its picks; the measurement runs the reference's experts with
     * this pass's weights and reports the share that would have differed.
     * The same measurement with the router left free gives another KL. */
    FitItems g0;
    memset(&g0, 0, sizeof(g0));
    FitItem gi = it.items[0];
    gi.n_opt = 1;
    gi.type[0] = GGUF_TYPE_Q2_K;
    g0.items = &gi;
    g0.n = 1;
    FitMeasureSet fixed;
    memset(&fixed, 0, sizeof(fixed));
    g_differ = -2;
    TEST_ASSERT(fit_measure_run(&src, &g0, &fixed, NULL, note_differ, NULL, tp) == TN_OK,
                "measured with fixed routing");
    const double gf = rec(&fixed, "blk.0.ffn_gate_exps.weight", GGUF_TYPE_Q2_K);
    char msg[160];
    snprintf(msg, sizeof(msg), "routing fixed: %.2f%% of later picks would differ (Q2_K gate+up)",
             100.0 * g_differ);
    TEST_ASSERT(g_differ > 0 && g_differ < 1, msg);
    printf("  fixed routing: gate+up Q2_K KL %.6g, %.4f of picks would differ\n", gf, g_differ);
    /* The KL with the reference's experts. With a replay that ignores the
     * kept ids (the experts follow the quantized router) this fixture gives
     * 4.0599; with them, 3.7305. Both runs are deterministic on the CPU;
     * the bound sits well inside the gap. */
    snprintf(msg, sizeof(msg), "the gate+up Q2_K KL with fixed routing is 3.7305 (%.6g)", gf);
    TEST_ASSERT(fabs(gf - 3.7305) < 0.05, msg);
    TEST_ASSERT(gf == g2, "a rerun with fixed routing gives the same KL");
    fit_measure_set_free(&fixed);
    TEST_ASSERT(M.weights.moe_w1[0][1] == w1 && M.weights.moe_w3[0][1] == w3 &&
                    M.weights.expert_w13_quant_per_layer[0] == t13,
                "the experts' pointers and type are restored");
    TEST_ASSERT(!fit_measure_item_ok("blk.0.ffn_gate_shexp.weight") &&
                    !fit_measure_item_ok("blk.0.attn_qkv.weight") &&
                    fit_measure_item_ok("blk.0.ffn_up_exps.weight"),
                "shared experts and fused tensors keep the proxy");
    /* Phi-3's layout, an ffn_up and no ffn_gate in a layer: left to the
     * proxy, not swapped whole into the up slot (this model has no dense up
     * slot, so a swap would fail the run). */
    FitItems phi;
    FitItem pi[1];
    memset(&phi, 0, sizeof(phi));
    memset(pi, 0, sizeof(pi));
    pi[0].name = "blk.0.ffn_up.weight";
    pi[0].n_opt = 1;
    pi[0].type[0] = GGUF_TYPE_Q4_K;
    phi.items = pi;
    phi.n = 1;
    const int had = set.n;
    TEST_ASSERT(fit_measure_run(&src, &phi, &set, NULL, NULL, NULL, tp) == TN_OK && set.n == had,
                "a fused gate+up tensor keeps the proxy");
    fit_measure_set_free(&set);
    free(it.items);
    fit_items_free(&all);
    loaded_model_free(&M);
    src_model_close(m);
    threadpool_destroy(tp);
}

/* The reference pass's bytes, checked: an overflowing text is refused. */
/* The prior's check: per role, the median of measured KL over the
 * estimate across items and options; F16 and roles with no measurement
 * give nothing. */
static void test_prior_check(void) {
    FitItem x[2];
    memset(x, 0, sizeof(x));
    x[0].name = "blk.0.attn_k.weight";
    x[1].name = "blk.1.attn_k.weight";
    for (int i = 0; i < 2; i++) {
        x[i].n_opt = 2;
        x[i].type[0] = GGUF_TYPE_Q4_K;
        x[i].type[1] = GGUF_TYPE_F16;
        x[i].opt[0].loss = 0.01;
        x[i].opt[1].loss = 0.001;
    }
    FitItems it;
    memset(&it, 0, sizeof(it));
    it.items = x;
    it.n = 2;
    FitMeasureRec r[3];
    memset(r, 0, sizeof(r));
    snprintf(r[0].item, sizeof(r[0].item), "blk.0.attn_k.weight");
    snprintf(r[1].item, sizeof(r[1].item), "blk.1.attn_k.weight");
    snprintf(r[2].item, sizeof(r[2].item), "blk.1.attn_k.weight");
    r[0].type = r[1].type = GGUF_TYPE_Q4_K;
    r[2].type = GGUF_TYPE_F16;
    r[0].dkl = 0.02;
    r[1].dkl = 0.04;
    r[2].dkl = 0.5;
    FitMeasureSet set;
    memset(&set, 0, sizeof(set));
    set.r = r;
    set.n = 3;
    double ratio[FIT_MEASURE_ROLES];
    const char *role[FIT_MEASURE_ROLES];
    const int n = fit_measure_prior_check(&it, &set, ratio, role);
    TEST_ASSERT(n == 1 && strcmp(role[1], "attn_k") == 0 && fabs(ratio[1] - 3.0) < 1e-12 &&
                    ratio[0] == 0 && ratio[7] == 0,
                "attn_k: the median of 2 and 4, F16 left out, the other roles empty");
}

static void test_measure_bytes(void) {
    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_layers = 28;
    cfg.dim = 1024;
    cfg.vocab_size = 151936;
    FitMeasureSource src;
    memset(&src, 0, sizeof(src));
    src.cfg = &cfg;
    src.n_ctx = 512;
    src.n_chunks = 4;
    size_t b = 0;
    TEST_ASSERT(fit_measure_bytes(&src, &b) == TN_OK &&
                    b == (size_t)2048 * 151936 * 4 + (size_t)28 * 2048 * 1024 * 4,
                "Qwen3-MoE at 4 chunks: 1.24 GB of p, 0.23 GB of inputs");
    src.n_chunks = 1 << 30;
    TEST_ASSERT(fit_measure_bytes(&src, &b) != TN_OK, "2^39 positions refused");
}

int main(void) {
    tn_simd_init();
    printf("=== quant/fit_measure ===\n");
    RUN_TEST(test_kl);
    RUN_TEST(test_measure_model);
    RUN_TEST(test_measure_moe);
    RUN_TEST(test_measure_bytes);
    RUN_TEST(test_prior_check);
    TEST_SUMMARY();
}
