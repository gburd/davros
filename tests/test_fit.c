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
 *   - a --fit-sens list's id covers every file in it, in order;
 *   - a MoE layer: gate and up experts are one item with one type, the
 *     router stays F32, the shared expert keeps Q6_K, and the proxy weighs
 *     each expert by its router frequency (the imatrix counts).
 */
#include "test_harness.h"
#include "core/gguf_reader.h"
#include "core/src_tensor.h"
#include "quant/fit.h"
#include "quant/fit_proxy.h"
#include "quant/fit_sens.h"
#include "quant/gguf_write.h"
#include "quant/quant_mix.h"

#include <math.h>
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

/* Vulkan GPUs: the whole model, or a split from layer 0 or 1. */
static const FitGpu k_whole = { FIT_GPU_ALL, FIT_GPU_VULKAN };
static const FitGpu k_split0 = { 0, FIT_GPU_VULKAN }, k_split1 = { 1, FIT_GPU_VULKAN };

static void test_prices(void) {
    SrcTensor t;
    memset(&t, 0, sizeof(t));
    t.name = "token_embd.weight";
    t.n_dims = 2;
    t.dims[0] = 256;
    t.dims[1] = 1000;
    t.dims[2] = t.dims[3] = 1;
    uint64_t n = 256000, q8 = n / 32 * 34;
    const int V = FIT_GPU_VULKAN, C = FIT_GPU_CUDA;
    TEST_ASSERT(fit_price(&t, GGUF_TYPE_Q8_0, FIT_TARGET_DISK, 1, V) == q8, "disk: file bytes");
    TEST_ASSERT(fit_price(&t, GGUF_TYPE_Q8_0, FIT_TARGET_RAM, 1, V) == 4 * n + q8,
                "tied Q8_0 embedding in RAM: F32 copy + the raw head");
    TEST_ASSERT(fit_price(&t, GGUF_TYPE_Q5_0, FIT_TARGET_RAM, 1, V) == 4 * n + 2 * n,
                "tied Q5_0 embedding in RAM: F32 copy + a BF16 head");
    t.name = "blk.0.ffn_up.weight";
    TEST_ASSERT(fit_price(&t, GGUF_TYPE_Q3_K, FIT_TARGET_VRAM, 0, V) == q8 &&
                    fit_price(&t, GGUF_TYPE_Q3_K, FIT_TARGET_VRAM, 0, C) == q8,
                "Q3_K on the GPU is held as Q8_0");
    TEST_ASSERT(fit_price(&t, GGUF_TYPE_Q4_K, FIT_TARGET_VRAM, 0, V) == n / 256 * 144,
                "Q4_K on the GPU as it is");
    TEST_ASSERT(fit_price(&t, GGUF_TYPE_Q4_0, FIT_TARGET_VRAM, 0, V) == q8 &&
                    fit_price(&t, GGUF_TYPE_Q5_1, FIT_TARGET_VRAM, 0, C) == q8,
                "Q4_0 on Vulkan and Q5_1 anywhere held as Q8_0");
    TEST_ASSERT(fit_price(&t, GGUF_TYPE_Q4_0, FIT_TARGET_VRAM, 0, C) == n / 32 * 18 &&
                    fit_price(&t, GGUF_TYPE_Q5_0, FIT_TARGET_VRAM, 0, C) == n / 32 * 22,
                "Q4_0 and Q5_0 on CUDA as they are");
    TEST_ASSERT(fit_gpu_kind("cuda") == C && fit_gpu_kind("cuda:1") == C &&
                    fit_gpu_kind("hip:0") == C && fit_gpu_kind("vulkan:1") == V &&
                    fit_gpu_kind("cudax") == V && fit_gpu_kind(NULL) == V,
                "the GPU kind of a --device");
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
    TEST_ASSERT(fit_proxy_prior("blk.0.ffn_gate_shexp.weight", 32) ==
                    fit_proxy_prior("blk.0.ffn_gate.weight", 32),
                "a shared expert takes its projection's prior");
    /* Routed experts take the MoE table (fit_priors.inc k_moe_prior), by
     * depth eighth: layer 31 of 32 is the last eighth. */
    TEST_ASSERT(fit_proxy_prior("blk.0.ffn_down_exps.weight", 32) == 0.017509 &&
                    fit_proxy_prior("blk.0.ffn_gate_exps.weight", 32) == 0.0205576 &&
                    fit_proxy_prior("blk.0.ffn_up_exps.weight", 32) == 0.0205576 &&
                    fit_proxy_prior("blk.31.ffn_down_exps.weight", 32) == 0.0148993 &&
                    fit_proxy_prior("blk.0.ffn_down_exps.weight", 32) !=
                        fit_proxy_prior("blk.0.ffn_down.weight", 32),
                "routed experts take the MoE prior of their role and depth");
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
    TEST_ASSERT(fit_items_build(&it, m, "kquant", FIT_TARGET_DISK, NULL) == 0, "items built");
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
    FitWriteOptions wo = { tn_test_tmp("fit_model.gguf"), out, NULL, "proxy", &k, 1, NULL };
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
    TEST_ASSERT(fit_items_build(&k, m, "kquant", FIT_TARGET_RAM, NULL) == 0 &&
                    fit_items_build(&a, m, "all", FIT_TARGET_RAM, NULL) == 0 &&
                    fit_items_build(&g, m, "all", FIT_TARGET_RAM, &k_split0) == 0,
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
    TEST_ASSERT(fit_items_build(&d, m, "all", FIT_TARGET_DISK, &k_whole) == 0 &&
                    fit_items_build(&r, m, "all", FIT_TARGET_RAM, &k_whole) == 0 &&
                    fit_items_build(&c, m, "all", FIT_TARGET_RAM, NULL) == 0,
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
    TEST_ASSERT(fit_items_build(&s, m, "all", FIT_TARGET_RAM, &k_split1) == 0,
                "split items built");
    int tr_split = 0;
    for (int i = 0; i < s.n; i++)
        for (int o = 0; o < s.items[i].n_opt; o++)
            tr_split += qmix_trellis_k(s.items[i].type[o]) != 0;
    TEST_ASSERT(tr_split == 0, "no trellis on the CPU layers of a split either");
    fit_items_free(&s);
    TEST_ASSERT(fit_items_build(&s, m, "kquant", FIT_TARGET_RAM, &k_split0) == 0,
                "split items built");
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
    TEST_ASSERT(fit_items_build(&r, m, "kquant", FIT_TARGET_RAM, NULL) == 0 &&
                    fit_items_build(&d, m, "kquant", FIT_TARGET_DISK, NULL) == 0,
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
    TEST_ASSERT(fit_items_build(&it, m, "kquant", FIT_TARGET_DISK, NULL) == 0, "items built");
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
    FitWriteOptions wo = { tn_test_tmp("fit_model.gguf"), out, NULL, "lookatmyquant", &k, 1, NULL };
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
    /* davros's own records: GGUF names and davros type names. */
    const char *path = write_model();
    SrcModel *m = NULL;
    FitItems it;
    const char *js = tn_test_tmp("fit_sens_davros.json");
    FILE *f = fopen(js, "w");
    if (f) {
        fputs("{\"method\": \"davros --fit-measure\", "
              "\"records\": [{\"item\": \"blk.0.attn_q.weight\", \"option\": \"Q4_0\", "
              "\"dkl\": 0.25}, {\"item\": \"blk.0.attn_q.weight\", \"option\": \"TR3\", "
              "\"dkl\": 0.5}]}", f);
        fclose(f);
    }
    int approx = 1, mapped = 0, own = 0;
    TEST_ASSERT(path && src_model_open(&m, path) == TN_OK &&
                    fit_items_build(&it, m, "all", FIT_TARGET_DISK, NULL) == 0,
                "items built");
    TEST_ASSERT(fit_sens_apply(&it, js, &approx, &mapped, &own) == 0 && mapped == 1 && approx == 0,
                "a --fit-measure file maps by GGUF name, not approximate");
    TEST_ASSERT(own, "a --fit-measure file is davros's own measurement");
    double l4 = -1, l3 = -1;
    for (int i = 0; i < it.n; i++)
        if (!strcmp(it.items[i].name, "blk.0.attn_q.weight"))
            for (int o = 0; o < it.items[i].n_opt; o++) {
                if (it.items[i].type[o] == GGUF_TYPE_Q4_K) l4 = it.items[i].opt[o].loss;
                if (it.items[i].type[o] == QMIX_TYPE_TR(3)) l3 = it.items[i].opt[o].loss;
            }
    TEST_ASSERT(l4 == 0.25 && l3 == 0.5, "Q4_0's KL stands in for Q4_K; TR3 is its own");
    /* LookAtMyQuant's files carry no davros "method". */
    const char *lj = tn_test_tmp("fit_sens_lamq.json");
    f = fopen(lj, "w");
    if (f) {
        fputs("{\"records\": [{\"item\": \"0.self_attn.q_proj\", \"option\": \"Q4_K\", "
              "\"dkl\": 0.25}]}", f);
        fclose(f);
    }
    TEST_ASSERT(fit_sens_apply(&it, lj, &approx, &mapped, &own) == 0 && mapped == 1 && !own,
                "a LookAtMyQuant file is not davros's own");
    fit_items_free(&it);
    src_model_close(m);
}

static void test_cache_key(void) {
    FitKey a;
    memset(&a, 0, sizeof(a));
    a.src_id = 7;
    a.budget[0] = 1000;
    snprintf(a.codes, sizeof(a.codes), "kquant");
    FitKey b = a, c = a, d = a;
    b.budget[0] = 1001;
    snprintf(c.codes, sizeof(c.codes), "trellis");
    d.gpu_kind = FIT_GPU_CUDA;
    TEST_ASSERT(fit_cache_key(&a) == fit_cache_key(&a), "stable");
    TEST_ASSERT(fit_cache_key(&a) != fit_cache_key(&b) && fit_cache_key(&a) != fit_cache_key(&c) &&
                    fit_cache_key(&a) != fit_cache_key(&d),
                "budget, codes and the GPU kind change it");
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

/* A one-layer MoE model: EXP experts stacked in ffn_{gate,up,down}_exps,
 * expert 0 heavy-tailed (a few large values in each row, which a 2-bit code
 * holds badly) and the others uniform, a router, a shared expert, and a
 * tied embedding. */
#define EXP 4
static float g_down_exps[COLS * ROWS * EXP]; /* the file's ffn_down_exps, for the expected loss */
static const char *write_moe_model(void) {
    const char *path = tn_test_tmp("fit_moe.gguf");
    GgufWriter w;
    if (gw_init(&w, path) != 0) return NULL;
    gw_kv_str(&w, "general.architecture", "qwen3moe");
    gw_kv_u32(&w, "qwen3moe.block_count", 1);
    gw_kv_u32(&w, "qwen3moe.expert_count", EXP);
    static const char *const ex[3] = { "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                                       "blk.0.ffn_down_exps.weight" };
    static const char *const sh[3] = { "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight",
                                       "blk.0.ffn_down_shexp.weight" };
    uint64_t d3[3] = { COLS, ROWS, EXP }, d2[2] = { COLS, ROWS }, dr[2] = { COLS, EXP };
    for (int i = 0; i < 3; i++) gw_tensor(&w, ex[i], 3, d3, GGUF_TYPE_F32, 0);
    for (int i = 0; i < 3; i++) gw_tensor(&w, sh[i], 2, d2, GGUF_TYPE_F32, 0);
    gw_tensor(&w, "blk.0.ffn_gate_inp.weight", 2, dr, GGUF_TYPE_F32, 0);
    gw_tensor(&w, "token_embd.weight", 2, d2, GGUF_TYPE_F32, 0);
    gw_begin(&w);
    float *m = malloc(sizeof(float) * COLS * ROWS * EXP);
    for (int i = 0; i < 3; i++) {
        for (int k = 0; k < COLS * ROWS * EXP; k++) {
            float v = frand();
            m[k] = k < COLS * ROWS ? v * v * v * (k % 37 == 0 ? 30.0f : 1.0f) : v;
        }
        if (i == 2) memcpy(g_down_exps, m, sizeof(g_down_exps));
        gw_tensor_data(&w, m, sizeof(float) * COLS * ROWS * EXP);
    }
    for (int i = 0; i < 3; i++) {
        for (int k = 0; k < COLS * ROWS; k++) m[k] = frand();
        gw_tensor_data(&w, m, sizeof(float) * COLS * ROWS);
    }
    for (int k = 0; k < COLS * EXP; k++) m[k] = frand();
    gw_tensor_data(&w, m, sizeof(float) * COLS * EXP);
    for (int k = 0; k < COLS * ROWS; k++) m[k] = frand();
    gw_tensor_data(&w, m, sizeof(float) * COLS * ROWS);
    free(m);
    return gw_finish(&w) == 0 ? path : NULL;
}

/* An imatrix for the model whose expert e saw rows[e] rows (flat weights). */
static void moe_imatrix(ImatSet *im, const int64_t *rows) {
    memset(im, 0, sizeof(*im));
    static const char *const ex[3] = { "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                                       "blk.0.ffn_down_exps.weight" };
    for (int i = 0; i < 3; i++) {
        ImatEntry *e = imat_get(im, ex[i], COLS, EXP);
        for (int x = 0; x < EXP; x++) {
            e->counts[x] = rows[x];
            for (int j = 0; j < COLS; j++) e->in_sum2[x * COLS + j] = (float)rows[x];
        }
    }
}

static double loss_of(const FitItems *it, const char *name, int type) {
    for (int i = 0; i < it->n; i++)
        if (strcmp(it->items[i].name, name) == 0)
            for (int o = 0; o < it->items[i].n_opt; o++)
                if (it->items[i].type[o] == type) return it->items[i].opt[o].loss;
    return -1;
}

static void test_moe_items(void) {
    const char *path = write_moe_model();
    SrcModel *m = NULL;
    TEST_ASSERT(path && src_model_open(&m, path) == TN_OK, "MoE model opens");
    if (!m) return;
    FitItems it;
    TEST_ASSERT(fit_items_build(&it, m, "kquant", FIT_TARGET_DISK, NULL) == 0, "items built");
    const FitItem *gate = NULL;
    int up = 0, router = 0, sh_floor = 1;
    for (int i = 0; i < it.n; i++) {
        const FitItem *x = &it.items[i];
        if (strcmp(x->name, "blk.0.ffn_gate_exps.weight") == 0) gate = x;
        up |= strcmp(x->name, "blk.0.ffn_up_exps.weight") == 0;
        router |= strstr(x->name, "ffn_gate_inp") != NULL;
        if (strstr(x->name, "_shexp."))
            for (int o = 0; o < x->n_opt; o++) sh_floor &= x->type[o] != GGUF_TYPE_Q4_K;
    }
    TEST_ASSERT(gate && gate->also && strcmp(gate->also, "blk.0.ffn_up_exps.weight") == 0 && !up,
                "gate and up experts are one item");
    TEST_ASSERT(gate && gate->opt[0].cost == 2.0 * (double)(COLS / 256 * 84 * ROWS * EXP),
                "the item costs both tensors");
    TEST_ASSERT(!router, "the router is not quantized");
    TEST_ASSERT(sh_floor, "the shared expert keeps Q6_K's bits");
    /* Router frequency: the loss is the prior times each expert's error
     * weighted by its share of the routed rows, so it moves when expert 0
     * (heavy-tailed, a different error from the others) goes from rare to
     * often, by the amount the shares say. */
    ImatSet rare, often;
    const int64_t r_rare[EXP] = { 1, 100, 100, 100 }, r_often[EXP] = { 100, 1, 1, 1 };
    moe_imatrix(&rare, r_rare);
    moe_imatrix(&often, r_often);
    TEST_ASSERT(fit_proxy_losses(&it, m, &rare, NULL) == 0, "proxy with expert 0 rare");
    double l_rare = loss_of(&it, "blk.0.ffn_down_exps.weight", GGUF_TYPE_Q2_K);
    TEST_ASSERT(fit_proxy_losses(&it, m, &often, NULL) == 0, "proxy with expert 0 often");
    double l_often = loss_of(&it, "blk.0.ffn_down_exps.weight", GGUF_TYPE_Q2_K);
    /* The imatrix's flat weights (1 per column), as the proxy passes them:
     * the quantizers take another path with weights than without. */
    double rel[EXP], prior = fit_proxy_prior_of("blk.0.ffn_down_exps.weight", GGUF_TYPE_Q2_K, 1);
    float ones[COLS];
    for (int j = 0; j < COLS; j++) ones[j] = 1.0f;
    for (int e = 0; e < EXP; e++)
        rel[e] = fit_proxy_rel(GGUF_TYPE_Q2_K, g_down_exps + e * COLS * ROWS, ROWS, COLS, ones);
    double want_rare = 0, want_often = 0;
    for (int e = 0; e < EXP; e++) {
        want_rare += prior * rel[e] * (double)r_rare[e] / 301.0;
        want_often += prior * rel[e] * (double)r_often[e] / 103.0;
    }
    printf("  ffn_down_exps Q2_K loss: expert 0 rare %.4g (want %.4g), often %.4g (want %.4g); "
           "rel expert 0 %.4g, expert 1 %.4g\n", l_rare, want_rare, l_often, want_often, rel[0], rel[1]);
    TEST_ASSERT(fabs(rel[0] - rel[1]) > 0.1 * rel[1], "expert 0's error differs from the others'");
    TEST_ASSERT(fabs(l_rare - want_rare) < 1e-3 * want_rare &&
                    fabs(l_often - want_often) < 1e-3 * want_often,
                "an expert's error counts by its share of the routed rows");
    /* Plan and write: gate and up get one type in the file. */
    uint64_t lo[2], hi[2];
    fit_items_bounds(&it, lo, hi);
    uint64_t b[2] = { (lo[0] + hi[0]) / 2, 0 };
    TEST_ASSERT(fit_items_plan(&it, b, 1) == 0, "planned");
    FitKey k;
    memset(&k, 0, sizeof(k));
    k.budget[0] = b[0];
    k.n_devices = 1;
    k.gpu_from = -1;
    snprintf(k.codes, sizeof(k.codes), "kquant");
    const char *out = tn_test_tmp("fit_moe_out.gguf");
    FitWriteOptions wo = { path, out, NULL, "proxy", &k, 1, NULL };
    TEST_ASSERT(fit_write(&wo, &it) == 0, "written");
    SrcModel *f = NULL;
    TEST_ASSERT(src_model_open(&f, out) == TN_OK, "the file opens");
    if (f) {
        const GGUFHeader *h = src_model_header(f);
        const GGUFTensor *tg = gguf_find_tensor(h, "blk.0.ffn_gate_exps.weight");
        const GGUFTensor *tu = gguf_find_tensor(h, "blk.0.ffn_up_exps.weight");
        const GGUFTensor *tr = gguf_find_tensor(h, "blk.0.ffn_gate_inp.weight");
        TEST_ASSERT(tg && tu && tg->type == tu->type && (int)tg->type == gate->type[gate->choice],
                    "gate and up experts have the plan's one type");
        TEST_ASSERT(tr && tr->type == GGUF_TYPE_F32, "the router is F32 in the file");
        src_model_close(f);
    }
    imat_free(&rare);
    imat_free(&often);
    fit_items_free(&it);
    src_model_close(m);
}

/* A Gemma 4 source with routed experts (blk.0.ffn_gate_inp) is refused:
 * gemma4_moe_ffn() routes on its own, so --fit-measure cannot fix its
 * routing and no item joins its fused ffn_gate_up_exps. */
static void test_gemma4_moe_refused(void) {
    const char *path = tn_test_tmp("fit_gemma4_moe.gguf");
    GgufWriter w;
    TEST_ASSERT(gw_init(&w, path) == 0, "writer opens");
    gw_kv_str(&w, "general.architecture", "gemma4");
    gw_kv_u32(&w, "gemma4.block_count", 1);
    uint64_t d2[2] = { COLS, ROWS }, dr[2] = { COLS, EXP };
    gw_tensor(&w, "blk.0.ffn_gate_inp.weight", 2, dr, GGUF_TYPE_F32, 0);
    gw_tensor(&w, "token_embd.weight", 2, d2, GGUF_TYPE_F32, 0);
    gw_begin(&w);
    float *v = calloc((size_t)COLS * ROWS, sizeof(float));
    gw_tensor_data(&w, v, sizeof(float) * COLS * EXP);
    gw_tensor_data(&w, v, sizeof(float) * COLS * ROWS);
    free(v);
    SrcModel *m = NULL;
    TEST_ASSERT(gw_finish(&w) == 0 && src_model_open(&m, path) == TN_OK, "Gemma 4 MoE opens");
    if (!m) return;
    FitItems it;
    const int rc = fit_items_build(&it, m, "kquant", FIT_TARGET_DISK, NULL);
    TEST_ASSERT(rc != 0, "--fit refuses Gemma 4's MoE layers");
    if (rc == 0) fit_items_free(&it);
    src_model_close(m);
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
    RUN_TEST(test_moe_items);
    RUN_TEST(test_gemma4_moe_refused);
    TEST_SUMMARY();
}
