/*
 * tests/test_imatrix_collect.c: quant/imatrix_collect.h on a Qwen3-shaped
 * model whose heads x head width (2 x 256 = 512) is not its width (256), as
 * in Qwen3-0.6B (16 x 128 against 1024):
 *   - attn_output's entry has one column per input of the matrix (512), and
 *     the projections reading the model's width have 256;
 *   - the file it writes is one --quantize --imatrix (and llama-quantize)
 *     accepts: requant_run to Q4_K_M with it succeeds.
 * The model is written with quant/gguf_write.h, loaded through
 * cli/model_load.h, and run on token ids (no tokenizer).
 */
#include "test_harness.h"
#include "cli/model_load.h"
#include "math/simd_dispatch.h"
#include "quant/gguf_write.h"
#include "quant/imatrix.h"
#include "quant/imatrix_collect.h"
#include "quant/requant.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DM 256  /* model width */
#define NH 2    /* heads */
#define HD 256  /* head width: NH * HD = 512 != DM */
#define FF 256
#define NV 64   /* vocabulary */

static uint32_t g_rng = 777;
static float frand(void) {
    g_rng = g_rng * 1664525u + 1013904223u;
    return ((float)(g_rng >> 8) / 16777216.0f) * 2.0f - 1.0f;
}

static void tensor(GgufWriter *w, const char *name, uint64_t ne0, uint64_t ne1) {
    uint64_t d[2] = { ne0, ne1 };
    gw_tensor(w, name, ne1 ? 2 : 1, d, GGUF_TYPE_F32, 0);
}

static void data(GgufWriter *w, uint64_t n, float scale, int ones) {
    float *b = malloc(sizeof(float) * n);
    for (uint64_t i = 0; i < n; i++) b[i] = ones ? 1.0f : scale * frand();
    gw_tensor_data(w, b, sizeof(float) * n);
    free(b);
}

/* One layer of qwen3: Q/K norms of the head width, wide Q and O. */
static const char *write_model(void) {
    const char *path = tn_test_tmp("imat_collect_qwen3.gguf");
    GgufWriter w;
    if (gw_init(&w, path) != 0) return NULL;
    gw_kv_str(&w, "general.architecture", "qwen3");
    gw_kv_u32(&w, "qwen3.block_count", 1);
    gw_kv_u32(&w, "qwen3.embedding_length", DM);
    gw_kv_u32(&w, "qwen3.feed_forward_length", FF);
    gw_kv_u32(&w, "qwen3.attention.head_count", NH);
    gw_kv_u32(&w, "qwen3.attention.head_count_kv", 1);
    gw_kv_u32(&w, "qwen3.attention.key_length", HD);
    gw_kv_u32(&w, "qwen3.attention.value_length", HD);
    gw_kv_u32(&w, "qwen3.context_length", 64);
    gw_kv_f32(&w, "qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
    gw_kv_f32(&w, "qwen3.rope.freq_base", 10000.0f);
    tensor(&w, "token_embd.weight", DM, NV);
    tensor(&w, "output_norm.weight", DM, 0);
    tensor(&w, "blk.0.attn_norm.weight", DM, 0);
    tensor(&w, "blk.0.ffn_norm.weight", DM, 0);
    tensor(&w, "blk.0.attn_q_norm.weight", HD, 0);
    tensor(&w, "blk.0.attn_k_norm.weight", HD, 0);
    tensor(&w, "blk.0.attn_q.weight", DM, NH * HD);
    tensor(&w, "blk.0.attn_k.weight", DM, HD);
    tensor(&w, "blk.0.attn_v.weight", DM, HD);
    tensor(&w, "blk.0.attn_output.weight", NH * HD, DM);
    tensor(&w, "blk.0.ffn_gate.weight", DM, FF);
    tensor(&w, "blk.0.ffn_up.weight", DM, FF);
    tensor(&w, "blk.0.ffn_down.weight", FF, DM);
    gw_begin(&w);
    data(&w, (uint64_t)DM * NV, 0.5f, 0);
    for (int i = 0; i < 3; i++) data(&w, DM, 0, 1);
    for (int i = 0; i < 2; i++) data(&w, HD, 0, 1);
    data(&w, (uint64_t)DM * NH * HD, 0.06f, 0);
    data(&w, (uint64_t)DM * HD, 0.06f, 0);
    data(&w, (uint64_t)DM * HD, 0.06f, 0);
    data(&w, (uint64_t)NH * HD * DM, 0.06f, 0);
    for (int i = 0; i < 3; i++) data(&w, (uint64_t)DM * FF, 0.06f, 0);
    return gw_finish(&w) == 0 ? path : NULL;
}

static void test_wide_heads(void) {
    const char *path = write_model();
    TEST_ASSERT(path != NULL, "model written");
    if (!path) return;
    ThreadPool *tp = threadpool_create(2);
    static LoadedModel M;
    memset(&M, 0, sizeof(M));
    TEST_ASSERT(load_gguf_model(&M, path, false, 64, tp, false) == TN_OK, "model loads");
    TEST_ASSERT(M.moe_config.attn_head_dim == HD, "head width from key_length");
    int toks[64];
    for (int i = 0; i < 64; i++) toks[i] = (i * 7 + 3) % NV;
    ImatCollectOptions o = { 32, 0, -1, "ids", NULL };
    ImatSet set;
    TEST_ASSERT(imatrix_collect(toks, 64, &o, &M.gguf_hdr, &M.config, &M.weights, M.state,
                                &M.moe_config, tp, NULL, NULL, &set) == TN_OK,
                "collected");
    const ImatEntry *eo = imat_find(&set, "blk.0.attn_output.weight");
    const ImatEntry *eq = imat_find(&set, "blk.0.attn_q.weight");
    printf("  attn_output ne0 %lld (want %d), attn_q ne0 %lld\n", eo ? (long long)eo->ne0 : -1LL,
           NH * HD, eq ? (long long)eq->ne0 : -1LL);
    TEST_ASSERT(eo && eo->ne0 == NH * HD && eo->counts[0] == 64,
                "attn_output's entry has heads x head width columns and every row");
    TEST_ASSERT(eq && eq->ne0 == DM, "attn_q's entry has the model's width");
    const char *im = tn_test_tmp("imat_collect_qwen3.imatrix.gguf");
    TEST_ASSERT(imat_save(&set, im) == 0, "saved");
    RequantOptions r;
    memset(&r, 0, sizeof(r));
    r.in_path = path;
    r.out_path = tn_test_tmp("imat_collect_qwen3.q4km.gguf");
    r.ftype = QMIX_FTYPE_Q4_K_M;
    r.imatrix_path = im;
    r.threads = 2;
    r.quiet = 1;
    TEST_ASSERT(requant_run(&r) == 0, "--quantize --imatrix accepts the file");
    imat_free(&set);
    loaded_model_free(&M);
    threadpool_destroy(tp);
}

int main(void) {
    tn_simd_init();
    printf("=== quant/imatrix_collect ===\n");
    RUN_TEST(test_wide_heads);
    TEST_SUMMARY();
}
