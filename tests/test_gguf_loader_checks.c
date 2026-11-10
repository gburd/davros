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
#include "core/run_state.h"
#include "transformer/forward.h"
#include <math.h>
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

/* ── head width from attention.key_length ────────────────────────────── */

static const float *tdata(GGUFHeader *h, const char *name) { return (const float *)find_mut(h, name)->data; }

static void ref_rmsnorm(float *o, const float *x, const float *w, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + 1e-5f);
    for (int i = 0; i < n; i++) o[i] = x[i] * ss * w[i];
}

static void ref_matvec(float *o, const float *x, const float *w, int n, int d) {
    for (int r = 0; r < d; r++) {
        float acc = 0.0f;
        for (int i = 0; i < n; i++) acc += w[(size_t)r * n + i] * x[i];
        o[r] = acc;
    }
}

static float bf16_trunc(float f) {
    uint32_t u; memcpy(&u, &f, 4); u &= 0xFFFF0000u; memcpy(&f, &u, 4); return f;
}

/* Scalar llama forward (NORM rope, theta 10000, no output.weight -> tied
 * BF16 head) for a 1-layer model with head width hd; returns logits of the
 * last of n_pos tokens 1, 2, ... */
static void ref_forward(GGUFHeader *h, int hd, int n_pos, float *logits) {
    enum { MAXP = 4 };
    const int qw = H * hd, kw = KVH * hd;
    float kc[MAXP][KVH * 16], vc[MAXP][KVH * 16];
    float x[D], xb[D], q[H * 16], o[H * 16], ffa[FF], ffb[FF], tmp[D];
    for (int pos = 0; pos < n_pos; pos++) {
        int tok = pos + 1;
        for (int i = 0; i < D; i++) x[i] = bf16_trunc(tdata(h, "token_embd.weight")[tok * D + i]);
        ref_rmsnorm(xb, x, tdata(h, "blk.0.attn_norm.weight"), D);
        ref_matvec(q, xb, tdata(h, "blk.0.attn_q.weight"), D, qw);
        ref_matvec(kc[pos], xb, tdata(h, "blk.0.attn_k.weight"), D, kw);
        ref_matvec(vc[pos], xb, tdata(h, "blk.0.attn_v.weight"), D, kw);
        for (int hh = 0; hh < H + KVH; hh++) {     /* NORM rope: adjacent pairs */
            float *v = hh < H ? q + hh * hd : kc[pos] + (hh - H) * hd;
            for (int i = 0; i < hd / 2; i++) {
                float th = (float)pos / powf(10000.0f, (float)(2 * i) / (float)hd);
                float c = cosf(th), sn = sinf(th), a = v[2 * i], b = v[2 * i + 1];
                v[2 * i] = a * c - b * sn;
                v[2 * i + 1] = a * sn + b * c;
            }
        }
        for (int hh = 0; hh < H; hh++) {
            int kh = hh / (H / KVH);
            float att[MAXP], mx = -1e30f, sum = 0.0f;
            for (int t = 0; t <= pos; t++) {
                float sc = 0.0f;
                for (int i = 0; i < hd; i++) sc += q[hh * hd + i] * kc[t][kh * hd + i];
                att[t] = sc / sqrtf((float)hd);
                if (att[t] > mx) mx = att[t];
            }
            for (int t = 0; t <= pos; t++) { att[t] = expf(att[t] - mx); sum += att[t]; }
            for (int i = 0; i < hd; i++) {
                float acc = 0.0f;
                for (int t = 0; t <= pos; t++) acc += att[t] / sum * vc[t][kh * hd + i];
                o[hh * hd + i] = acc;
            }
        }
        ref_matvec(tmp, o, tdata(h, "blk.0.attn_output.weight"), qw, D);
        for (int i = 0; i < D; i++) x[i] += tmp[i];
        ref_rmsnorm(xb, x, tdata(h, "blk.0.ffn_norm.weight"), D);
        ref_matvec(ffa, xb, tdata(h, "blk.0.ffn_gate.weight"), D, FF);
        ref_matvec(ffb, xb, tdata(h, "blk.0.ffn_up.weight"), D, FF);
        for (int i = 0; i < FF; i++) ffa[i] = ffa[i] / (1.0f + expf(-ffa[i])) * ffb[i];
        ref_matvec(tmp, ffa, tdata(h, "blk.0.ffn_down.weight"), FF, D);
        for (int i = 0; i < D; i++) x[i] += tmp[i];
    }
    ref_rmsnorm(xb, x, tdata(h, "output_norm.weight"), D);
    for (int v = 0; v < V; v++) {
        float acc = 0.0f;
        for (int i = 0; i < D; i++) acc += bf16_trunc(tdata(h, "token_embd.weight")[v * D + i]) * xb[i];
        logits[v] = acc;
    }
}

/* Loads the fixture, runs n_pos tokens, compares the last logits with the
 * scalar reference. */
static float forward_vs_ref(GGUFHeader *h, int hd, int n_pos, int *ran) {
    Loaded L;
    RunState s;
    float ref[V], maxd = 0.0f;
    *ran = 0;
    if (load(h, &L) != TN_OK) { unload(&L, h); return INFINITY; }
    L.cfg.seq_len = 8;
    if (run_state_alloc_ex(&s, &L.cfg, L.cfg.seq_len, L.mc.has_qk_norm) == TN_OK) {
        if (qwen3moe_run_state_alloc(&s, &L.cfg, &L.mc, L.cfg.seq_len) == TN_OK) {
            float *lg = NULL;
            for (int pos = 0; pos < n_pos; pos++)
                lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
            ref_forward(h, hd, n_pos, ref);
            for (int v = 0; lg && v < V; v++) {
                float d = fabsf(lg[v] - ref[v]);
                if (!(d <= maxd)) maxd = isfinite(d) ? d : INFINITY;
            }
            *ran = lg != NULL;
            qwen3moe_run_state_free(&s, &L.cfg);
        }
        run_state_free(&s);
    }
    unload(&L, h);
    return maxd;
}

static void test_default_head_matches_reference(void) {
    int ran;
    float d = forward_vs_ref(build_llama("llama", 0), D / H, 3, &ran);
    TEST_ASSERT(ran && d < 1e-4f, "dim/n_heads llama matches the scalar reference");
}

static void test_key_length_head_matches_reference(void) {
    /* Mistral-Nemo shape in miniature: head width 8, dim/n_heads 4. */
    int ran;
    float d = forward_vs_ref(build_llama("llama", 8), 8, 3, &ran);
    TEST_ASSERT(ran && d < 1e-4f, "key_length head width (8 != 8/2) matches the scalar reference");
}

static void test_head_mismatches_refused(void) {
    GGUFHeader *h = build_llama("llama", 8);
    for (uint64_t i = 0; i < h->n_meta; i++)
        if (strcmp(h->meta[i].key, "llama.attention.value_length") == 0) { h->meta[i].val.u32 = 4; }
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_ERR_UNSUPPORTED, "value_length != key_length refused");
    unload(&L, h);

    h = build_llama("llama", 8);
    meta_arch_u32(h, "rope.dimension_count", 4);
    TEST_ASSERT(load(h, &L) == TN_ERR_UNSUPPORTED, "partial rotary (rope dims 4 of 8) refused");
    unload(&L, h);

    h = build_llama("qwen2", 8);
    tensor_f32(h, "blk.0.attn_q.bias", (uint64_t)H * 8, 0);
    TEST_ASSERT(load(h, &L) == TN_ERR_UNSUPPORTED, "Q bias with a key_length head width refused");
    unload(&L, h);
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
    RUN_TEST(test_default_head_matches_reference);
    RUN_TEST(test_key_length_head_matches_reference);
    RUN_TEST(test_head_mismatches_refused);
    TEST_SUMMARY();
}
