/*
 * tests/test_fit.c: the fit mode's pieces (quant/fit.h, fit_proxy.h,
 * fit_sens.h) on a small synthetic model written with quant/gguf_write.h:
 *   - sizes parse ("6GB", "800MiB", bytes) and bad ones are refused;
 *   - prices: disk is the file bytes; a tied quantized embedding in RAM is
 *     its F32 lookup copy plus the head;
 *   - the proxy's error falls as the type widens, and importance weights
 *     move it toward the columns they weight;
 *   - a plan stays within its budget, a larger budget gives less loss, and
 *     a budget below the cheapest plan is refused;
 *   - fit_write's file holds the plan's types and the davros.fit.* keys;
 *   - LookAtMyQuant item and option names map to GGUF names and types;
 *   - the cache key changes with the budget and the codes;
 *   - a --fit-sens list's id covers every file in it, in order.
 */
#include "test_harness.h"
#include "core/gguf_reader.h"
#include "core/src_tensor.h"
#include "quant/fit.h"
#include "quant/fit_proxy.h"
#include "quant/fit_sens.h"
#include "quant/gguf_write.h"
#include "quant/quant_mix.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define COLS 256
#define ROWS 64

static uint32_t g_rng = 12345;
static float frand(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((float)(g_rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

/* A llama-shaped model of one layer: token_embd (tied, no output.weight),
 * the seven projections, two norms.  ffn_down is 4x larger in magnitude. */
static const char *write_model(void) {
    static const char *names[] = { "blk.0.attn_q.weight",   "blk.0.attn_k.weight",
                                   "blk.0.attn_v.weight",   "blk.0.attn_output.weight",
                                   "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
                                   "blk.0.ffn_down.weight", "token_embd.weight" };
    const char *path = tn_test_tmp("fit_model.gguf");
    GgufWriter w;
    if (gw_init(&w, path) != 0) return NULL;
    gw_kv_str(&w, "general.architecture", "llama");
    gw_kv_u32(&w, "llama.block_count", 1);
    uint64_t dm[2] = { COLS, ROWS }, dn[1] = { COLS };
    for (int i = 0; i < 8; i++) gw_tensor(&w, names[i], 2, dm, GGUF_TYPE_F32, 0);
    gw_tensor(&w, "blk.0.attn_norm.weight", 1, dn, GGUF_TYPE_F32, 0);
    gw_tensor(&w, "output_norm.weight", 1, dn, GGUF_TYPE_F32, 0);
    gw_begin(&w);
    float *m = malloc(sizeof(float) * COLS * ROWS);
    for (int i = 0; i < 8; i++) {
        float s = strstr(names[i], "ffn_down") ? 4.0f : 1.0f;
        for (int k = 0; k < COLS * ROWS; k++) m[k] = s * frand();
        gw_tensor_data(&w, m, sizeof(float) * COLS * ROWS);
    }
    for (int k = 0; k < COLS; k++) m[k] = 1.0f;
    gw_tensor_data(&w, m, sizeof(float) * COLS);
    gw_tensor_data(&w, m, sizeof(float) * COLS);
    free(m);
    return gw_finish(&w) == 0 ? path : NULL;
}

static void test_sizes(void) {
    int64_t v = 0;
    TEST_ASSERT(fit_parse_size("6GB", &v) == 0 && v == 6000000000LL, "6GB");
    TEST_ASSERT(fit_parse_size("800MiB", &v) == 0 && v == 800LL << 20, "800MiB");
    TEST_ASSERT(fit_parse_size("270590336", &v) == 0 && v == 270590336LL, "bytes");
    TEST_ASSERT(fit_parse_size("5.5GiB", &v) == 0 && v == (int64_t)(5.5 * 1073741824.0), "5.5GiB");
    TEST_ASSERT(fit_parse_size("6gb", &v) == 0 && v == 6000000000LL &&
                    fit_parse_size("6G", &v) == 0 && fit_parse_size("800mib", &v) == 0 &&
                    v == 800LL << 20,
                "units in any case");
    TEST_ASSERT(fit_parse_size("0x10", &v) != 0 && fit_parse_size("1e3", &v) != 0 &&
                    fit_parse_size("1.2.3GB", &v) != 0,
                "no hex, no exponent");
    TEST_ASSERT(fit_parse_size("6TB", &v) != 0 && fit_parse_size("GB", &v) != 0 &&
                    fit_parse_size("-1GB", &v) != 0 && fit_parse_size("auto", &v) != 0,
                "bad sizes");
}

static void test_prices(void) {
    SrcTensor t;
    memset(&t, 0, sizeof(t));
    t.name = "token_embd.weight";
    t.n_dims = 2;
    t.dims[0] = 256;
    t.dims[1] = 1000;
    t.dims[2] = t.dims[3] = 1;
    uint64_t n = 256000, q8 = n / 32 * 34;
    TEST_ASSERT(fit_price(&t, GGUF_TYPE_Q8_0, FIT_TARGET_DISK, 1) == q8, "disk: file bytes");
    TEST_ASSERT(fit_price(&t, GGUF_TYPE_Q8_0, FIT_TARGET_RAM, 1) == 4 * n + q8,
                "tied Q8_0 embedding in RAM: F32 copy + the raw head");
    TEST_ASSERT(fit_price(&t, GGUF_TYPE_Q5_0, FIT_TARGET_RAM, 1) == 4 * n + 2 * n,
                "tied Q5_0 embedding in RAM: F32 copy + a BF16 head");
    t.name = "blk.0.ffn_up.weight";
    TEST_ASSERT(fit_price(&t, GGUF_TYPE_Q3_K, FIT_TARGET_VRAM, 0) == q8,
                "Q3_K on the GPU is held as Q8_0");
    TEST_ASSERT(fit_price(&t, GGUF_TYPE_Q4_K, FIT_TARGET_VRAM, 0) == n / 256 * 144,
                "Q4_K on the GPU as it is");
}

static void test_proxy_rel(void) {
    float *x = malloc(sizeof(float) * COLS * 8), w[COLS];
    for (int k = 0; k < COLS * 8; k++) x[k] = frand();
    double q2 = fit_proxy_rel(GGUF_TYPE_Q2_K, x, 8, COLS, NULL);
    double q4 = fit_proxy_rel(GGUF_TYPE_Q4_K, x, 8, COLS, NULL);
    double q8 = fit_proxy_rel(GGUF_TYPE_Q8_0, x, 8, COLS, NULL);
    printf("  rel: Q2_K %.3g  Q4_K %.3g  Q8_0 %.3g\n", q2, q4, q8);
    TEST_ASSERT(q2 > q4 && q4 > q8 && q8 > 0 && q8 < 1e-3, "error falls as the type widens");
    TEST_ASSERT(fit_proxy_rel(GGUF_TYPE_Q4_K, x, 8, 100, NULL) < 0,
                "a row that is not whole blocks");
    for (int j = 0; j < COLS; j++) w[j] = j < 16 ? 100.0f : 0.01f;
    double qw = fit_proxy_rel(GGUF_TYPE_Q4_K, x, 8, COLS, w);
    TEST_ASSERT(qw > 0 && qw != q4, "importance weights change the error");
    TEST_ASSERT(fit_proxy_prior("blk.0.attn_k.weight", 32) >
                    fit_proxy_prior("blk.0.attn_output.weight", 32),
                "attn_k matters more than attn_output (the fitted priors)");
    /* Qwen2.5-1.5B's blk.1.ffn_down: Q2_K 3.5e-5 below Q3_K 1.3e-3. */
    FitItem it;
    memset(&it, 0, sizeof(it));
    double l[4] = { 3.5e-5, 1.3e-3, 1.8e-6, 0 };
    it.n_opt = 4;
    for (int o = 0; o < 4; o++) it.opt[o].loss = l[o];
    fit_proxy_monotone(&it);
    TEST_ASSERT(it.opt[0].loss == 1.3e-3 && it.opt[1].loss == 1.3e-3 && it.opt[2].loss == 1.8e-6 &&
                    it.opt[3].loss == 0,
                "a cheaper type never scores better");
    free(x);
}

static void plan_and_check(SrcModel *m) {
    FitItems it;
    TEST_ASSERT(fit_items_build(&it, m, "kquant", FIT_TARGET_DISK, -1) == 0, "items built");
    TEST_ASSERT(it.n == 8 && it.tied, "8 items, tied embedding");
    TEST_ASSERT(fit_proxy_losses(&it, m, NULL, NULL) == 0, "proxy losses");
    int mono = 1;
    for (int i = 0; i < it.n; i++)
        for (int o = 0; o + 1 < it.items[i].n_opt; o++)
            mono &= it.items[i].opt[o].loss >= it.items[i].opt[o + 1].loss;
    TEST_ASSERT(mono, "losses never rise with the type's size");
    uint64_t cost[2], small[2] = { 0, 0 }, big[2] = { 0, 0 };
    double loss_small, loss_big;
    /* Cheapest options: Q2_K everywhere but the embedding (floor Q6_K). */
    small[0] = it.fixed[0] + 7 * (uint64_t)(ROWS * 84) + (uint64_t)ROWS * 210 + 1000;
    TEST_ASSERT(fit_items_plan(&it, small, 1) == 0, "plan at a small budget");
    fit_items_totals(&it, cost, &loss_small);
    TEST_ASSERT(cost[0] <= small[0], "within the small budget");
    for (int i = 0; i < it.n; i++)
        if (strcmp(it.items[i].name, "token_embd.weight") == 0)
            TEST_ASSERT(it.items[i].type[it.items[i].choice] == GGUF_TYPE_Q6_K,
                        "the tied embedding (the head) stays at the Q6_K floor");
    big[0] = small[0] * 3;
    TEST_ASSERT(fit_items_plan(&it, big, 1) == 0, "plan at a large budget");
    fit_items_totals(&it, cost, &loss_big);
    TEST_ASSERT(cost[0] <= big[0] && loss_big < loss_small, "more room, less loss");
    uint64_t tiny[2] = { 100, 0 };
    TEST_ASSERT(fit_items_plan(&it, tiny, 1) != 0, "below the cheapest plan: refused");
    /* The large plan to a file. */
    (void)fit_items_plan(&it, big, 1);
    FitKey k;
    memset(&k, 0, sizeof(k));
    k.budget[0] = big[0];
    k.n_devices = 1;
    k.gpu_from = -1;
    snprintf(k.codes, sizeof(k.codes), "kquant");
    const char *out = tn_test_tmp("fit_out.gguf");
    FitWriteOptions wo = { tn_test_tmp("fit_model.gguf"), out, NULL, "proxy", &k, 1 };
    TEST_ASSERT(fit_write(&wo, &it) == 0, "written");
    SrcModel *f = NULL;
    TEST_ASSERT(src_model_open(&f, out) == TN_OK, "the file opens");
    if (f) {
        const GGUFHeader *h = src_model_header(f);
        int same = 1;
        for (int i = 0; i < it.n; i++) {
            const GGUFTensor *t = gguf_find_tensor(h, it.items[i].name);
            same &= t && (int)t->type == it.items[i].type[it.items[i].choice];
        }
        TEST_ASSERT(same, "every tensor has the plan's type");
        TEST_ASSERT(gguf_meta_u32(h, "davros.fit.version", 0) == FIT_QUANT_VERSION &&
                        gguf_meta_find(h, "davros.fit.plan_id") != NULL,
                    "davros.fit.* keys");
        src_model_close(f);
    }
    fit_items_free(&it);
}

/* Trellis options only with --fit-codes trellis|all, only for projections
 * on the CPU, and never for the embedding. */
static void test_trellis_options(SrcModel *m) {
    FitItems k, a, g;
    TEST_ASSERT(fit_items_build(&k, m, "kquant", FIT_TARGET_RAM, -1) == 0 &&
                    fit_items_build(&a, m, "all", FIT_TARGET_RAM, -1) == 0 &&
                    fit_items_build(&g, m, "all", FIT_TARGET_RAM, 0) == 0,
                "items built");
    int tr_k = 0, tr_a = 0, tr_gpu = 0, tr_embd = 0, sorted = 1;
    for (int i = 0; i < a.n; i++) {
        for (int o = 0; o < k.items[i].n_opt; o++) tr_k += qmix_trellis_k(k.items[i].type[o]) != 0;
        for (int o = 0; o < a.items[i].n_opt; o++) {
            int tr = qmix_trellis_k(a.items[i].type[o]) != 0;
            tr_a += tr;
            tr_embd += tr && strcmp(a.items[i].name, "token_embd.weight") == 0;
            if (o) sorted &= a.items[i].opt[o - 1].cost <= a.items[i].opt[o].cost;
        }
        for (int o = 0; o < g.items[i].n_opt; o++)
            tr_gpu += qmix_trellis_k(g.items[i].type[o]) != 0;
    }
    TEST_ASSERT(tr_k == 0 && tr_a == 7 * 3,
                "TR2..TR4 for the 7 projections with all, none with kquant");
    TEST_ASSERT(tr_embd == 0 && tr_gpu == 0, "never the embedding, never a GPU tensor");
    TEST_ASSERT(sorted, "options stay cheapest first");
    fit_items_free(&k);
    fit_items_free(&a);
    fit_items_free(&g);
}

/* --fit <size> --device <gpu> (FIT_GPU_ALL, or a split): whatever the
 * target, no trellis option when the run has a GPU, RAM prices are the
 * GPU's, a trellis choice is refused, and a split budget gives each device
 * at least its cheapest plan. */
static void test_gpu_options(SrcModel *m) {
    FitItems d, r, c;
    TEST_ASSERT(fit_items_build(&d, m, "all", FIT_TARGET_DISK, FIT_GPU_ALL) == 0 &&
                    fit_items_build(&r, m, "all", FIT_TARGET_RAM, FIT_GPU_ALL) == 0 &&
                    fit_items_build(&c, m, "all", FIT_TARGET_RAM, -1) == 0,
                "items built");
    int tr = 0, q3_as_q8 = 0;
    for (int i = 0; i < d.n; i++) {
        for (int o = 0; o < d.items[i].n_opt; o++) tr += qmix_trellis_k(d.items[i].type[o]) != 0;
        for (int o = 0; o < r.items[i].n_opt; o++)
            if (r.items[i].type[o] == GGUF_TYPE_Q3_K)
                q3_as_q8 = r.items[i].opt[o].cost == (double)(ROWS * COLS / 32 * 34);
    }
    TEST_ASSERT(tr == 0, "no trellis option on a GPU tensor, even with --fit-target disk");
    TEST_ASSERT(q3_as_q8, "a GPU tensor's Q3_K is priced as the Q8_0 the GPU holds");
    int at = -1;
    for (int i = 0; i < c.n && at < 0; i++)
        for (int o = 0; o < c.items[i].n_opt; o++)
            if (qmix_trellis_k(c.items[i].type[o])) {
                at = i;
                c.items[i].choice = o;
                break;
            }
    TEST_ASSERT(at >= 0 && fit_items_check(&c) == 0, "trellis on the CPU passes the check");
    if (at >= 0) c.items[at].gpu_types = 1;
    TEST_ASSERT(fit_items_check(&c) != 0, "trellis on a GPU tensor is refused");
    FitItems s;
    uint64_t b[2] = { 0, 0 };
    /* gpu_from 1: the one layer stays on the CPU, only the run has a GPU. */
    TEST_ASSERT(fit_items_build(&s, m, "all", FIT_TARGET_RAM, 1) == 0, "split items built");
    int tr_split = 0;
    for (int i = 0; i < s.n; i++)
        for (int o = 0; o < s.items[i].n_opt; o++)
            tr_split += qmix_trellis_k(s.items[i].type[o]) != 0;
    TEST_ASSERT(tr_split == 0, "no trellis on the CPU layers of a split either");
    fit_items_free(&s);
    TEST_ASSERT(fit_items_build(&s, m, "kquant", FIT_TARGET_RAM, 0) == 0, "split items built");
    uint64_t lo[2] = { s.fixed[0], s.fixed[1] };
    for (int i = 0; i < s.n; i++) lo[s.items[i].device] += (uint64_t)s.items[i].opt[0].cost;
    TEST_ASSERT(fit_items_split(&s, lo[0] + lo[1] + 100000, b) == 0 && b[0] >= lo[0] &&
                    b[1] >= lo[1] && b[0] + b[1] == lo[0] + lo[1] + 100000,
                "a split budget covers each device's cheapest plan");
    TEST_ASSERT(fit_items_split(&s, lo[0] + lo[1] - 1, b) != 0, "below both: refused");
    fit_items_free(&d);
    fit_items_free(&r);
    fit_items_free(&c);
    fit_items_free(&s);
}

/* In RAM no tensor whose rows Q8_0 holds is offered F16 (it would rewrite
 * a BF16 source at the same size); on disk F16 stays. */
static void test_no_f16_in_ram(SrcModel *m) {
    FitItems r, d;
    TEST_ASSERT(fit_items_build(&r, m, "kquant", FIT_TARGET_RAM, -1) == 0 &&
                    fit_items_build(&d, m, "kquant", FIT_TARGET_DISK, -1) == 0,
                "items built");
    int f16_ram = 0, f16_disk = 0;
    for (int i = 0; i < r.n; i++) {
        for (int o = 0; o < r.items[i].n_opt; o++) f16_ram += r.items[i].type[o] == GGUF_TYPE_F16;
        for (int o = 0; o < d.items[i].n_opt; o++) f16_disk += d.items[i].type[o] == GGUF_TYPE_F16;
    }
    TEST_ASSERT(f16_ram == 0 && f16_disk == r.n, "F16 only on disk");
    fit_items_free(&r);
    fit_items_free(&d);
}

/* fit_file_check: a written file passes with its key and its cost; another
 * key, a truncated copy and a zeroed header are refused. */
static void test_file_check(SrcModel *m) {
    FitItems it;
    TEST_ASSERT(fit_items_build(&it, m, "kquant", FIT_TARGET_DISK, -1) == 0, "items built");
    uint64_t lo[2], hi[2];
    fit_items_bounds(&it, lo, hi);
    FitKey k;
    memset(&k, 0, sizeof(k));
    k.budget[0] = hi[0];
    k.n_devices = 1;
    k.gpu_from = -1;
    k.target = FIT_TARGET_DISK;
    snprintf(k.codes, sizeof(k.codes), "kquant");
    TEST_ASSERT(fit_items_plan(&it, k.budget, 1) == 0, "planned");
    const char *out = tn_test_tmp("fit_check.gguf"), *cut = tn_test_tmp("fit_check_cut.gguf");
    FitWriteOptions wo = { tn_test_tmp("fit_model.gguf"), out, NULL, "lookatmyquant", &k, 1 };
    TEST_ASSERT(fit_write(&wo, &it) == 0, "written");
    FitFileInfo fi;
    uint64_t key = fit_cache_key(&k), cost[2];
    double loss;
    fit_items_totals(&it, cost, &loss);
    TEST_ASSERT(fit_file_check(out, key, &fi) == 0 && fi.cost[0] == cost[0] &&
                    strcmp(fi.sensitivity, "lookatmyquant") == 0,
                "the file passes, with its cost and sensitivity");
    TEST_ASSERT(fit_file_check(out, key + 1, &fi) == -2, "another key: refused");
    TEST_ASSERT(fit_file_check(tn_test_tmp("fit_none.gguf"), key, &fi) == -1, "no file");
    FILE *f = fopen(out, "rb"), *g = fopen(cut, "wb");
    long n = 0;
    if (f && g) {
        fseek(f, 0, SEEK_END);
        n = ftell(f);
        fseek(f, 0, SEEK_SET);
        for (long i = 0; i < n / 2; i++) fputc(fgetc(f), g);
    }
    if (f) fclose(f);
    if (g) fclose(g);
    TEST_ASSERT(n > 0 && fit_file_check(cut, key, &fi) == -2, "a truncated copy: refused");
    g = fopen(cut, "wb");
    if (g) {
        for (long i = 0; i < n; i++) fputc(0, g);
        fclose(g);
    }
    TEST_ASSERT(fit_file_check(cut, key, &fi) == -2, "a zeroed copy: refused");
    fit_items_free(&it);
}

static void test_plan_and_file(void) {
    const char *path = write_model();
    TEST_ASSERT(path != NULL, "model written");
    SrcModel *m = NULL;
    TEST_ASSERT(path && src_model_open(&m, path) == TN_OK, "model opens");
    if (m) plan_and_check(m);
    if (m) test_trellis_options(m);
    if (m) test_gpu_options(m);
    if (m) test_no_f16_in_ram(m);
    if (m) test_file_check(m);
    src_model_close(m);
}

static void test_sens_names(void) {
    char n[64];
    int a = -1;
    TEST_ASSERT(fit_sens_gguf_name("12.mlp.down_proj", n, sizeof(n)) == 0 &&
                    strcmp(n, "blk.12.ffn_down.weight") == 0,
                "12.mlp.down_proj");
    TEST_ASSERT(fit_sens_gguf_name("0.self_attn.o_proj", n, sizeof(n)) == 0 &&
                    strcmp(n, "blk.0.attn_output.weight") == 0,
                "0.self_attn.o_proj");
    TEST_ASSERT(fit_sens_gguf_name("embed.3", n, sizeof(n)) == 0 &&
                    strcmp(n, "token_embd.weight") == 0,
                "embed bucket");
    TEST_ASSERT(fit_sens_gguf_name("3.linear_attn.out_proj", n, sizeof(n)) != 0, "unknown role");
    TEST_ASSERT(fit_sens_option_type("Q4_K", &a) == GGUF_TYPE_Q4_K && a == 0, "a llama.cpp type");
    TEST_ASSERT(fit_sens_option_type("tr3", &a) == GGUF_TYPE_Q3_K && a == 1,
                "a trellis code, marked");
    TEST_ASSERT(fit_sens_option_type("IQ3_XXS", &a) < 0, "a type davros does not write");
}

static void test_cache_key(void) {
    FitKey a;
    memset(&a, 0, sizeof(a));
    a.src_id = 7;
    a.budget[0] = 1000;
    snprintf(a.codes, sizeof(a.codes), "kquant");
    FitKey b = a, c = a;
    b.budget[0] = 1001;
    snprintf(c.codes, sizeof(c.codes), "trellis");
    TEST_ASSERT(fit_cache_key(&a) == fit_cache_key(&a), "stable");
    TEST_ASSERT(fit_cache_key(&a) != fit_cache_key(&b) && fit_cache_key(&a) != fit_cache_key(&c),
                "budget and codes change it");
}

static void write_text(const char *path, const char *text) {
    FILE *f = fopen(path, "w");
    TEST_ASSERT(f != NULL, "scratch file opens");
    if (!f) return;
    fputs(text, f);
    fclose(f);
}

/* --fit-sens names every file of its list in the key: no list, one file
 * and two files give three ids, the order counts, an unreadable file fails. */
static void test_sens_id(void) {
    const char *a = tn_test_tmp("fit_sens_a.json"), *b = tn_test_tmp("fit_sens_b.json");
    write_text(a, "{\"records\": [1]}");
    write_text(b, "{\"records\": [2]}");
    char ab[600], ba[600], bad[600];
    snprintf(ab, sizeof(ab), "%s,%s", a, b);
    snprintf(ba, sizeof(ba), "%s,%s", b, a);
    snprintf(bad, sizeof(bad), "%s,%s.missing", a, a);
    uint64_t none = 1, one = 0, two = 0, two_r = 0, x = 0;
    TEST_ASSERT(fit_files_id(NULL, &none) == 0 && none == 0, "no list: 0");
    TEST_ASSERT(fit_files_id(a, &one) == 0 && fit_files_id(ab, &two) == 0 &&
                    fit_files_id(ba, &two_r) == 0,
                "lists read");
    TEST_ASSERT(one != 0 && two != 0 && one != two, "proxy, one file, two files: three ids");
    TEST_ASSERT(two != two_r, "the order counts");
    TEST_ASSERT(fit_files_id(bad, &x) != 0, "an unreadable file in the list fails");
}

/* --fit auto's steps: budgets a few MB apart share a step, the step's
 * budget is never above the measured one, and below the cheapest plan is
 * refused. */
static void test_auto_steps(void) {
    uint64_t lo = 100000000, hi = 260000000, step = (hi - lo) / FIT_AUTO_STEPS;
    int a = fit_budget_step(lo + 5 * step + 3000000, lo, hi);
    int b = fit_budget_step(lo + 5 * step + 4000000, lo, hi);
    TEST_ASSERT(a == 5 && b == 5, "two budgets 1 MB apart share a step");
    TEST_ASSERT(fit_step_budget(a, lo, hi) <= lo + 5 * step + 3000000, "the step fits the budget");
    TEST_ASSERT(fit_budget_step(lo - 1, lo, hi) < 0, "below the cheapest plan");
    TEST_ASSERT(fit_budget_step(hi * 50, lo, hi) == FIT_AUTO_STEPS &&
                    fit_step_budget(FIT_AUTO_STEPS, lo, hi) == hi,
                "ample room plans for the largest plan, whatever the free RAM");
}

int main(void) {
    printf("=== quant/fit ===\n");
    RUN_TEST(test_sizes);
    RUN_TEST(test_prices);
    RUN_TEST(test_proxy_rel);
    RUN_TEST(test_plan_and_file);
    RUN_TEST(test_sens_names);
    RUN_TEST(test_cache_key);
    RUN_TEST(test_sens_id);
    RUN_TEST(test_auto_steps);
    TEST_SUMMARY();
}
