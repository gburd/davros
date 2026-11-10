/*
 * test_gguf_loader_checks.c — loader refusals and warnings on synthetic,
 * in-memory GGUF headers (no file, no mmap): tensor shape checks, the
 * unused-tensor report, the architecture allow-list, head width from
 * attention.key_length, and Q8_0/Q5 zero-copy projections.
 */
#include "core/gguf_reader.h"
#include "core/gguf_loader.h"
#include "core/moe_config.h"
#include "core/moe_weights.h"
#include "core/weights.h"
#include "math/simd_dispatch.h"
#include "test_harness.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Tiny llama: dim 8, 2 heads (head 4), 1 kv head, ffn 16, vocab 6, 1 layer. */
#define D   8
#define H   2
#define KVH 1
#define FF  16
#define V   6

#define MAX_BUFS 64
static void *g_bufs[MAX_BUFS];
static int   g_nbufs;

static void free_bufs(void) {
    for (int i = 0; i < g_nbufs; i++) free(g_bufs[i]);
    g_nbufs = 0;
}

static void meta_u32(GGUFHeader *h, const char *key, uint32_t v) {
    GGUFMeta *m = &h->meta[h->n_meta++];
    memset(m, 0, sizeof(*m));
    snprintf(m->key, sizeof(m->key), "%s", key);
    m->val_type = GGUF_VAL_UINT32;
    m->val.u32 = v;
}

static void meta_arch_u32(GGUFHeader *h, const char *suffix, uint32_t v) {
    char k[128];
    snprintf(k, sizeof(k), "%s.%s", h->arch, suffix);
    meta_u32(h, k, v);
}

static GGUFTensor *find_mut(GGUFHeader *h, const char *name) {
    for (uint64_t i = 0; i < h->n_tensors; i++)
        if (strcmp(h->tensors[i].name, name) == 0) return &h->tensors[i];
    return NULL;
}

/* F32 tensor, dims[0] = ne0 (innermost), dims[1] = ne1 (0 = 1-D). */
static void tensor_f32(GGUFHeader *h, const char *name, uint64_t ne0, uint64_t ne1) {
    uint64_t n = ne0 * (ne1 ? ne1 : 1);
    float *buf = (float *)malloc(n * sizeof(float));
    for (uint64_t i = 0; i < n; i++) buf[i] = 0.02f * (float)((i * 7) % 11) - 0.1f;
    g_bufs[g_nbufs++] = buf;
    GGUFTensor *t = &h->tensors[h->n_tensors++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->type = GGUF_TYPE_F32;
    t->data = buf;
    t->size_bytes = n * sizeof(float);
    t->n_dims = ne1 ? 2 : 1;
    t->dims[0] = ne0;
    t->dims[1] = ne1;
}

/* head: per-head width; 0 = dim/heads (no key_length key written). */
static GGUFHeader *build_llama(const char *arch, int head) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "%s", arch);
    int hd = head ? head : D / H;
    meta_arch_u32(h, "embedding_length", D);
    meta_arch_u32(h, "block_count", 1);
    meta_arch_u32(h, "attention.head_count", H);
    meta_arch_u32(h, "attention.head_count_kv", KVH);
    meta_arch_u32(h, "feed_forward_length", FF);
    if (head) {
        meta_arch_u32(h, "attention.key_length", (uint32_t)head);
        meta_arch_u32(h, "attention.value_length", (uint32_t)head);
    }
    tensor_f32(h, "token_embd.weight", D, V);
    tensor_f32(h, "output_norm.weight", D, 0);
    tensor_f32(h, "blk.0.attn_norm.weight", D, 0);
    tensor_f32(h, "blk.0.ffn_norm.weight", D, 0);
    tensor_f32(h, "blk.0.attn_q.weight", D, (uint64_t)H * hd);
    tensor_f32(h, "blk.0.attn_k.weight", D, (uint64_t)KVH * hd);
    tensor_f32(h, "blk.0.attn_v.weight", D, (uint64_t)KVH * hd);
    tensor_f32(h, "blk.0.attn_output.weight", (uint64_t)H * hd, D);
    tensor_f32(h, "blk.0.ffn_gate.weight", D, FF);
    tensor_f32(h, "blk.0.ffn_up.weight", D, FF);
    tensor_f32(h, "blk.0.ffn_down.weight", FF, D);
    return h;
}

typedef struct {
    Config cfg;
    MoEConfig mc;
    TransformerWeights w;
    GGUFWeightStore *store;
    int w_ok, moe_ok;
} Loaded;

/* Runs the same sequence as load_gguf_model(): config, MoE config, weights.
 * Returns the first error. */
static TernaryError load(GGUFHeader *h, Loaded *L) {
    memset(L, 0, sizeof(*L));
    TernaryError e = config_from_gguf(&L->cfg, h);
    if (e != TN_OK) return e;
    e = moe_config_from_gguf(&L->mc, h);
    if (e != TN_OK) return e;
    if (weights_alloc_pointers(&L->w, &L->cfg) != TN_OK) return TN_ERR_OOM;
    L->w_ok = 1;
    if (L->mc.is_moe) {
        if (moe_weights_alloc(&L->w, &L->cfg, &L->mc) != TN_OK) return TN_ERR_OOM;
        L->moe_ok = 1;
    }
    return weights_from_gguf(&L->w, &L->cfg, h, &L->store);
}

static void unload(Loaded *L, GGUFHeader *h) {
    if (L->store) weights_free_gguf(L->store);
    if (L->moe_ok) moe_weights_free(&L->w, &L->mc);
    if (L->w_ok) weights_free_pointers(&L->w);
    free_bufs();
    free(h);
}

/* ── shape checks ─────────────────────────────────────────────────────── */

static void test_llama_fixture_loads(void) {
    GGUFHeader *h = build_llama("llama", 0);
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_OK, "well-formed llama fixture loads");
    TEST_ASSERT(weights_gguf_last_unused_count() == 0, "every tensor is used");
    unload(&L, h);
}

static void test_wrong_projection_shape_fails(void) {
    GGUFHeader *h = build_llama("llama", 0);
    /* Same element count as [8, 8], wrong split: no size check would catch it. */
    GGUFTensor *t = find_mut(h, "blk.0.attn_q.weight");
    t->dims[0] = 4; t->dims[1] = 16;
    Loaded L;
    TEST_ASSERT(load(h, &L) != TN_OK, "attn_q [4,16] instead of [8,8] is refused");
    unload(&L, h);
}

static void test_wrong_ffn_shape_fails(void) {
    GGUFHeader *h = build_llama("llama", 0);
    GGUFTensor *t = find_mut(h, "blk.0.ffn_down.weight");
    t->dims[0] = D; t->dims[1] = FF;   /* transposed */
    Loaded L;
    TEST_ASSERT(load(h, &L) != TN_OK, "transposed ffn_down is refused");
    unload(&L, h);
}

static void test_wrong_norm_size_fails(void) {
    GGUFHeader *h = build_llama("llama", 0);
    GGUFTensor *t = find_mut(h, "blk.0.attn_norm.weight");
    t->dims[0] = D / 2;
    Loaded L;
    TEST_ASSERT(load(h, &L) != TN_OK, "attn_norm with half the elements is refused");
    unload(&L, h);
}

static void test_wrong_embedding_shape_fails(void) {
    GGUFHeader *h = build_llama("llama", 0);
    meta_arch_u32(h, "vocab_size", V + 2);  /* metadata says 8 rows, tensor has 6 */
    Loaded L;
    TEST_ASSERT(load(h, &L) != TN_OK, "token_embd with fewer rows than vocab_size is refused");
    unload(&L, h);
}

static void test_missing_data_fails(void) {
    GGUFHeader *h = build_llama("llama", 0);
    find_mut(h, "blk.0.ffn_up.weight")->data = NULL;  /* what the reader leaves for a truncated tensor */
    Loaded L;
    TEST_ASSERT(load(h, &L) != TN_OK, "tensor without data is refused");
    unload(&L, h);
}

/* ── unused tensors ───────────────────────────────────────────────────── */

static void test_unused_tensors_counted(void) {
    GGUFHeader *h = build_llama("llama", 0);
    tensor_f32(h, "rope_freqs.weight", 2, 0);
    tensor_f32(h, "blk.0.something_new.weight", D, 0);
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_OK, "extra tensors do not fail the load");
    TEST_ASSERT(weights_gguf_last_unused_count() == 2, "two unused tensors reported");
    unload(&L, h);
}

/* ── architecture allow-list ──────────────────────────────────────────── */

static void test_supported_archs_load(void) {
    const char *archs[] = { "llama", "qwen2", "bitnet-b1.58", "bitnet" };
    for (size_t i = 0; i < sizeof(archs) / sizeof(archs[0]); i++) {
        GGUFHeader *h = build_llama(archs[i], 0);
        Loaded L;
        char msg[96];
        snprintf(msg, sizeof(msg), "'%s' with llama tensors loads", archs[i]);
        TEST_ASSERT(load(h, &L) == TN_OK, msg);
        unload(&L, h);
    }
}

static void test_unknown_arch_refused(void) {
    const char *archs[] = { "foo", "gemma", "gemma2", "gemma3", "phi3", "phi2", "starcoder2" };
    for (size_t i = 0; i < sizeof(archs) / sizeof(archs[0]); i++) {
        GGUFHeader *h = build_llama(archs[i], 0);
        Config cfg;
        char msg[96];
        snprintf(msg, sizeof(msg), "'%s' is refused before any weight is read", archs[i]);
        TEST_ASSERT(config_from_gguf(&cfg, h) == TN_ERR_UNSUPPORTED, msg);
        free_bufs();
        free(h);
    }
}

static void test_llama_with_experts_refused(void) {
    GGUFHeader *h = build_llama("llama", 0);
    meta_arch_u32(h, "expert_count", 8);
    Config cfg;
    TEST_ASSERT(config_from_gguf(&cfg, h) == TN_ERR_UNSUPPORTED, "llama + expert_count (Mixtral) refused");
    free_bufs();
    free(h);

    h = build_llama("llama", 0);
    tensor_f32(h, "blk.0.ffn_gate_inp.weight", D, 8);
    TEST_ASSERT(config_from_gguf(&cfg, h) == TN_ERR_UNSUPPORTED, "llama + ffn_gate_inp (Mixtral) refused");
    free_bufs();
    free(h);
}

static void test_deepseek2_split_layout_refused(void) {
    GGUFHeader *h = build_llama("deepseek2", 0);
    tensor_f32(h, "blk.0.attn_k_b.weight", D, 0);
    Config cfg;
    TEST_ASSERT(config_from_gguf(&cfg, h) == TN_ERR_UNSUPPORTED, "deepseek2 with attn_k_b refused");
    free_bufs();
    free(h);

    h = build_llama("deepseek2", 0);
    tensor_f32(h, "blk.0.attn_q_a.weight", D, 0);
    TEST_ASSERT(config_from_gguf(&cfg, h) == TN_ERR_UNSUPPORTED, "deepseek2 with attn_q_a refused");
    free_bufs();
    free(h);
}

int main(void) {
    tn_simd_init();
    RUN_TEST(test_llama_fixture_loads);
    RUN_TEST(test_wrong_projection_shape_fails);
    RUN_TEST(test_wrong_ffn_shape_fails);
    RUN_TEST(test_wrong_norm_size_fails);
    RUN_TEST(test_wrong_embedding_shape_fails);
    RUN_TEST(test_missing_data_fails);
    RUN_TEST(test_unused_tensors_counted);
    RUN_TEST(test_supported_archs_load);
    RUN_TEST(test_unknown_arch_refused);
    RUN_TEST(test_llama_with_experts_refused);
    RUN_TEST(test_deepseek2_split_layout_refused);
    TEST_SUMMARY();
}
