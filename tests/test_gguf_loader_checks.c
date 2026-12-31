/*
 * test_gguf_loader_checks.c — loader refusals and warnings on synthetic,
 * in-memory GGUF headers (no file, no mmap): tensor shape checks, the
 * unused-tensor report, the architecture allow-list, head width from
 * attention.key_length, and Q8_0/Q5 zero-copy projections; a DeepSeek-V2
 * shared expert widened to F32 at load runs as F32.
 */
#include "core/gguf_reader.h"
#include "core/gguf_loader.h"
#include "core/moe_config.h"
#include "core/moe_weights.h"
#include "core/weights.h"
#include "math/simd_dispatch.h"
#include "core/run_state.h"
#include "math/rope.h"
#include "transformer/forward.h"
#include "transformer/attn_tiled.h"
#include "transformer/moe_ffn.h"
#include "transformer/moe_experts.h"
#include "transformer/qwen3moe_attention.h"
#include "transformer/qwen35_attention.h"
#include "transformer/qwen4.h"
#include "transformer/inkling2.h"
#include "transformer/qwen4_qsa.h"
#include "transformer/nextn.h"
#include "transformer/dflash.h"
#include "transformer/moe_router.h"
#include "transformer/nemotron_h.h"
#include "transformer/rwkv7.h"
#include "transformer/rwkv6.h"
#include "kv_cache/kv_pool.h"
#include "kv_cache/kv_quant_ops.h"
#include "kv_cache/kv_strategy.h"
#include "kv_cache/sliding_window.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"
#include "eval/perplexity.h"
#include "core/gguf_quant.h"
#include "quant/kquant.h"
#include "quant/gguf_write.h"
#include "cli/model_load.h"
#include "transformer/generate.h"
#include "engine/batch_core.h"
#include "engine/spec_policy.h"
#include "math/q8_0_r16.h"
#include "math/matmul_q4k_x8.h"
#include "backend/q8_0_r16.h"
#include "backend/cpu_backend.h"
#include "memory/mapped_file.h"
#include "engine/placement.h"
#include "transformer/gemma3n.h"
#include "quant/fit_measure.h"
#include <math.h>
#include "test_harness.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "core/platform.h"
#if TN_POSIX
#include <unistd.h>
#include <sys/wait.h>
#if defined(__FreeBSD__)
#include <sys/mman.h>
#endif
#else
#include <io.h>
#endif

/* Tiny llama: dim D (8), 2 heads (head 4), 1 kv head, ffn 16, vocab 6, 1 layer. */
static int D = 8;   /* 32 for the Q8_0 test (32-element blocks) */
/* The largest D a test sets: the reference forwards' row buffers are this
 * wide (a fixed size: MSVC has no variable-length arrays). */
#define DMAX 256
#define H   2
#define KVH 1
#define FF  16
#define V   6

#define MAX_BUFS 512
static void *g_bufs[MAX_BUFS];
static int   g_nbufs;

static void free_bufs(void) {
    for (int i = 0; i < g_nbufs; i++) free(g_bufs[i]);
    g_nbufs = 0;
}

/* A copy of an array's bytes, one byte off alignment, as a GGUF file may place them. */
static const void *meta_array_copy(const void *v, size_t bytes) {
    char *buf = (char *)malloc(bytes + 1);
    memcpy(buf + 1, v, bytes);
    g_bufs[g_nbufs++] = buf;
    return buf + 1;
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
static GGUFHeader *build_llama_heads(const char *arch, int heads, int kv_heads, int head) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "%s", arch);
    int hd = head ? head : D / heads;
    meta_arch_u32(h, "embedding_length", D);
    meta_arch_u32(h, "block_count", 1);
    meta_arch_u32(h, "attention.head_count", (uint32_t)heads);
    meta_arch_u32(h, "attention.head_count_kv", (uint32_t)kv_heads);
    meta_arch_u32(h, "feed_forward_length", FF);
    if (head) {
        meta_arch_u32(h, "attention.key_length", (uint32_t)head);
        meta_arch_u32(h, "attention.value_length", (uint32_t)head);
    }
    tensor_f32(h, "token_embd.weight", D, V);
    tensor_f32(h, "output_norm.weight", D, 0);
    tensor_f32(h, "blk.0.attn_norm.weight", D, 0);
    tensor_f32(h, "blk.0.ffn_norm.weight", D, 0);
    tensor_f32(h, "blk.0.attn_q.weight", D, (uint64_t)heads * hd);
    tensor_f32(h, "blk.0.attn_k.weight", D, (uint64_t)kv_heads * hd);
    tensor_f32(h, "blk.0.attn_v.weight", D, (uint64_t)kv_heads * hd);
    tensor_f32(h, "blk.0.attn_output.weight", (uint64_t)heads * hd, D);
    tensor_f32(h, "blk.0.ffn_gate.weight", D, FF);
    tensor_f32(h, "blk.0.ffn_up.weight", D, FF);
    tensor_f32(h, "blk.0.ffn_down.weight", FF, D);
    return h;
}

static GGUFHeader *build_llama(const char *arch, int head) {
    return build_llama_heads(arch, H, KVH, head);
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

/* load() with the loader's stderr captured into msg (POSIX; elsewhere
 * msg stays empty). */
static TernaryError load_capture(GGUFHeader *h, Loaded *L, char *msg, size_t msg_sz) {
    msg[0] = '\0';
#if TN_POSIX
    int fds[2];
    if (pipe(fds) != 0) return load(h, L);
    fflush(stderr);
    int saved = dup(2);
    dup2(fds[1], 2);
    TernaryError e = load(h, L);
    fflush(stderr);
    dup2(saved, 2);
    close(saved);
    close(fds[1]);
    ssize_t r = read(fds[0], msg, msg_sz - 1);
    msg[r > 0 ? r : 0] = '\0';
    close(fds[0]);
    return e;
#else
    /* The CRT's stderr redirected into a temp file (no pipe() here). */
    FILE *t = tmpfile();
    if (!t) return load(h, L);
    fflush(stderr);
    int saved = _dup(2);
    _dup2(_fileno(t), 2);
    TernaryError e = load(h, L);
    fflush(stderr);
    _dup2(saved, 2);
    _close(saved);
    rewind(t);
    size_t r = fread(msg, 1, msg_sz - 1, t);
    msg[r] = '\0';
    fclose(t);
    return e;
#endif
}

static void unload(Loaded *L, GGUFHeader *h) {
    if (L->store) weights_free_gguf(L->store);
    if (L->moe_ok) moe_weights_free(&L->w, &L->mc);
    if (L->w_ok) weights_free_pointers(&L->w);
    free_bufs();
    free(h);
}

static void ref_forward(GGUFHeader *h, int hd, int n_pos, float *logits);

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

/* A table padded past the vocabulary (rows > vocab_size) loads, and the
 * first vocab_size rows are used, as before the shape checks. */
static void test_embedding_rows_past_vocab_load(void) {
    for (int with_output = 0; with_output < 2; with_output++) {
        GGUFHeader *h = build_llama("llama", 0);
        meta_arch_u32(h, "vocab_size", V - 2);
        /* same fill as token_embd: the tied-head reference below still holds */
        if (with_output) tensor_f32(h, "output.weight", D, V);
        Loaded L;
        RunState s;
        float ref[V], maxd = INFINITY;
        int loaded = load(h, &L) == TN_OK;
        TEST_ASSERT(loaded, with_output ? "token_embd and output.weight with rows > vocab_size load"
                                        : "token_embd with rows > vocab_size loads");
        L.cfg.seq_len = 8;
        if (loaded && L.cfg.vocab_size == V - 2 &&
            run_state_alloc_ex(&s, &L.cfg, L.cfg.seq_len, 0) == TN_OK) {
            float *lg = NULL;
            for (int pos = 0; pos < 3; pos++)
                lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
            ref_forward(h, D / H, 3, ref);
            maxd = 0.0f;
            for (int v = 0; lg && v < V - 2; v++) {
                float d = fabsf(lg[v] - ref[v]);
                if (!(d <= maxd)) maxd = isfinite(d) ? d : INFINITY;
            }
            run_state_free(&s);
        }
        TEST_ASSERT(maxd < 1e-4f, "the first vocab_size rows are used");
        unload(&L, h);
    }
}

static void test_missing_data_fails(void) {
    GGUFHeader *h = build_llama("llama", 0);
    find_mut(h, "blk.0.ffn_up.weight")->data = NULL;  /* what the reader leaves for a truncated tensor */
    Loaded L;
    TEST_ASSERT(load(h, &L) != TN_OK, "tensor without data is refused");
    unload(&L, h);
}

/* A Q2_K, Q3_K or Q4_1 token embedding beside its own output.weight (what
 * --quantize --type Q2_K and Q3_K_M, and llama-quantize Q4_1, write for an
 * untied llama model) loads, and the lookup table holds the decoded rows.
 * The generic loader refused Q2_K and Q3_K before 2026-11-26, and Q4_1
 * (TinyMixtral-4x248M Q4_1) before 2026-12-04 ("unsupported embedding
 * type"). */
static void test_k_quant_embedding_loads(void) {
    static const int types[3] = { GGUF_TYPE_Q2_K, GGUF_TYPE_Q3_K, GGUF_TYPE_Q4_1 };
    D = 256;
    for (int i = 0; i < 3; i++) {
        GGUFHeader *h = build_llama("llama", 0);
        tensor_f32(h, "output.weight", D, V);
        GGUFTensor *t = find_mut(h, "token_embd.weight");
        const size_t n = (size_t)D * V, bytes = kq_row_size(types[i], D) * V;
        float *want = (float *)malloc(n * sizeof(float));
        uint8_t *q = (uint8_t *)malloc(bytes);
        g_bufs[g_nbufs++] = want;
        g_bufs[g_nbufs++] = q;
        kq_quantize_rows(types[i], (const float *)t->data, q, V, D, NULL);
        gguf_dequant(want, q, types[i], n);
        t->type = (GGUFType)types[i];
        t->data = q;
        t->size_bytes = bytes;
        Loaded L;
        const int loaded = load(h, &L) == TN_OK;
        char msg[64];
        snprintf(msg, sizeof(msg), "an untied %s embedding loads",
                 gguf_type_name((GGUFType)types[i]));
        TEST_ASSERT(loaded, msg);
        TEST_ASSERT(loaded && L.w.embd_f32 && memcmp(L.w.embd_f32, want, n * sizeof(float)) == 0,
                    "the lookup table holds the decoded rows");
        unload(&L, h);
    }
    D = 8;
}

/* A token embedding in a buffer a Hugging Face SrcModel owns (an FP8 or
 * GPTQ embed_tokens converted at open, GGUFTensor.owned) keeps its bytes
 * through the load: the loader converts it, and dropping its pages
 * (MADV_DONTNEED) would leave zeros where a file mapping refaults. */
static void test_owned_embedding_kept(void) {
    D = 256;
    GGUFHeader *h = build_llama("llama", 0);
    GGUFTensor *t = find_mut(h, "token_embd.weight");
    /* Page-aligned, so the F32 table (6 KiB) covers one whole page. */
    uint8_t *raw = (uint8_t *)malloc(t->size_bytes + 8192);
    float *own = (float *)(((uintptr_t)raw + 4095) & ~(uintptr_t)4095);
    float *want = (float *)malloc(t->size_bytes);
    g_bufs[g_nbufs++] = raw;
    g_bufs[g_nbufs++] = want;
    memcpy(own, t->data, t->size_bytes);
    memcpy(want, t->data, t->size_bytes);
    t->data = own;
    t->owned = 1;
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_OK, "llama with an owned F32 embedding loads");
    TEST_ASSERT(memcmp(own, want, t->size_bytes) == 0, "the owned embedding keeps its bytes");
    unload(&L, h);
    D = 8;
}

/* ── unused tensors ───────────────────────────────────────────────────── */

static void test_unused_tensors_counted(void) {
    GGUFHeader *h = build_llama("llama", 0);
    tensor_f32(h, "rope_freqs.weight", 2, 0);   /* used since 2026-11-15 */
    tensor_f32(h, "blk.0.something_new.weight", D, 0);
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_OK, "extra tensors do not fail the load");
    TEST_ASSERT(weights_gguf_last_unused_count() == 1, "one unused tensor reported");
    unload(&L, h);
}

/* ── RoPE frequency factors (Llama 3.1+) ─────────────────────────────── */

/* The loader keeps the factors in Config, and every RunState's RoPE table
 * is the base table divided by them (what llama.cpp's freq_factors do to
 * each pair's angle), so attention rotates by the factored angles. The
 * forward pass itself is the same code with another table. */
static void test_rope_freqs_applied(void) {
    GGUFHeader *h = build_llama("llama", 0);
    tensor_f32(h, "rope_freqs.weight", (D / H) / 2, 0);
    float *f = (float *)find_mut(h, "rope_freqs.weight")->data;
    f[0] = 1.0f;
    f[1] = 8.0f;
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_OK, "a model with rope_freqs.weight loads");
    TEST_ASSERT(L.cfg.rope_freq_factors == f && L.cfg.rope_n_freq_factors == 2,
                "the factors are kept in the config");
    RunState s;
    L.cfg.seq_len = 8;
    TEST_ASSERT(run_state_alloc(&s, &L.cfg, L.cfg.seq_len) == TN_OK, "run state");
    float base[2];
    rope_precompute_freqs(base, D / H, L.cfg.rope_theta);
    TEST_ASSERT(s.rope_freq[0] == base[0] && fabsf(s.rope_freq[1] - base[1] / 8.0f) < 1e-9f,
                "the RoPE table is divided by the factors");
    run_state_free(&s);
    unload(&L, h);

    GGUFHeader *h2 = build_llama("llama", 0);
    TEST_ASSERT(load(h2, &L) == TN_OK && !L.cfg.rope_freq_factors, "no factors without the tensor");
    unload(&L, h2);
}

static void test_rope_freqs_wrong_size_refused(void) {
    GGUFHeader *h = build_llama("llama", 0);
    tensor_f32(h, "rope_freqs.weight", 3, 0);   /* head width 4: two pairs */
    Config cfg;
    TEST_ASSERT(config_from_gguf(&cfg, h) == TN_ERR_INVALID_WEIGHTS, "a rope_freqs of the wrong size is refused");
    free_bufs();
    free(h);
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
    const char *archs[] = { "foo", "gemma3x", "phi4mm", "starcoder" };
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

/* A model wider than the single-row paths' 16384-input stack buffers
 * (attention.c, ffn.c, the dense dispatch) is refused with the width named;
 * at the limit it loads its config. */
static void test_dim_past_stack_buffers_refused(void) {
    for (int c = 0; c < 2; c++) {
        GGUFHeader *h = build_llama("llama", 0);
        for (uint64_t i = 0; i < h->n_meta; i++)
            if (strcmp(h->meta[i].key, "llama.embedding_length") == 0)
                h->meta[i].val.u32 = c == 0 ? 16384 + 256 : 16384;
        Config cfg;
        TernaryError e = config_from_gguf(&cfg, h);
        TEST_ASSERT(c == 0 ? e == TN_ERR_UNSUPPORTED : e == TN_OK,
                    c == 0 ? "embedding_length 16640 refused (stack buffers hold 16384)"
                           : "embedding_length 16384 accepted");
        free_bufs();
        free(h);
    }
}

/* Experts in a generic arch other than llama (llama.cpp defines none). */
static void test_experts_in_other_archs_refused(void) {
    GGUFHeader *h = build_llama("qwen2", 0);
    meta_arch_u32(h, "expert_count", 8);
    Config cfg;
    TEST_ASSERT(config_from_gguf(&cfg, h) == TN_ERR_UNSUPPORTED, "qwen2 + expert_count refused");
    free_bufs();
    free(h);

    h = build_llama("qwen3", 0);
    tensor_f32(h, "blk.0.ffn_gate_inp.weight", D, 8);
    TEST_ASSERT(config_from_gguf(&cfg, h) == TN_ERR_UNSUPPORTED, "qwen3 + ffn_gate_inp refused");
    free_bufs();
    free(h);
}

/* ── Mixtral: routed experts in the generic llama loader ─────────────── */

/* build_llama with the dense FFN replaced by a router ([D, ne], the
 * default fill) and ne stacked experts of width FF, top-k routing. Each
 * expert gets other values (the fill does not repeat every FF x D). */
static GGUFHeader *build_moe_arch_head(const char *arch, int ne, int k, int head);
static GGUFHeader *build_moe_arch(const char *arch, int ne, int k) {
    return build_moe_arch_head(arch, ne, k, 0);
}
static GGUFHeader *build_mixtral(int ne, int k) { return build_moe_arch("llama", ne, k); }

/* The Mixtral fixture under another architecture name (OLMoE). */
/* head: the per-head width (0: D / H), as build_llama's. */
static GGUFHeader *build_moe_arch_head(const char *arch, int ne, int k, int head) {
    static const char *const from[3] = { "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
                                          "blk.0.ffn_down.weight" };
    static const char *const to[3] = { "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                                        "blk.0.ffn_down_exps.weight" };
    GGUFHeader *h = build_llama(arch, head);
    meta_arch_u32(h, "expert_count", (uint32_t)ne);
    meta_arch_u32(h, "expert_used_count", (uint32_t)k);
    for (int i = 0; i < 3; i++) {
        GGUFTensor *t = find_mut(h, from[i]);
        uint64_t n = t->dims[0] * t->dims[1] * (uint64_t)ne;
        float *buf = (float *)malloc(n * sizeof(float));
        for (uint64_t j = 0; j < n; j++)
            buf[j] = 0.05f * (float)((j * 13 + (uint64_t)i) % 17) - 0.4f;
        g_bufs[g_nbufs++] = buf;
        snprintf(t->name, sizeof(t->name), "%s", to[i]);
        t->data = buf;
        t->size_bytes = n * sizeof(float);
        t->n_dims = 3;
        t->dims[2] = (uint64_t)ne;
    }
    tensor_f32(h, "blk.0.ffn_gate_inp.weight", D, (uint64_t)ne);
    return h;
}

/* The loader wires the router and the softmax + top-k + renormalize
 * weighting: a hand-made router whose logits for x = ones are
 * 8 x {0.1, 0.4, -0.3, 0.3} picks experts 1 and 3 with weights
 * 1 / (1 + e^-0.8) and its complement. */
static void test_mixtral_loads_and_routes(void) {
    GGUFHeader *h = build_mixtral(4, 2);
    float *router = (float *)find_mut(h, "blk.0.ffn_gate_inp.weight")->data;
    static const float c[4] = { 0.1f, 0.4f, -0.3f, 0.3f };
    for (int e = 0; e < 4; e++)
        for (int i = 0; i < D; i++) router[e * D + i] = c[e];
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_OK, "Mixtral-shaped llama loads");
    TEST_ASSERT(weights_gguf_last_unused_count() == 0, "every Mixtral tensor is used");
    TEST_ASSERT(L.mc.is_moe && L.mc.num_experts == 4 && L.mc.num_experts_per_tok == 2 &&
                L.mc.expert_hidden_dim == FF && L.mc.first_k_dense_replace == 0 &&
                L.mc.n_shared_experts == 0, "experts of feed_forward_length width, every layer");
    TEST_ASSERT(L.mc.expert_gating_func == MOE_GATING_SOFTMAX && L.mc.expert_weights_norm,
                "softmax gating, renormalized top-k weights");
    TEST_ASSERT(transformer_forward_multi_supported(&L.w, &L.mc),
                "Mixtral runs in the batched forward (--parallel)");
    if (L.w.moe_gate_w && L.w.moe_gate_w[0]) {
        float x[8], scores[4], sel_sc[2];
        int sel[2];
        for (int i = 0; i < D; i++) x[i] = 1.0f;
        const MoERouterOpts o = { L.mc.expert_gating_func, L.mc.expert_weights_norm,
                                  L.mc.expert_weights_scale, NULL, NULL, 0, 0 };
        moe_router_forward_opts(scores, sel, sel_sc, x, (const float *)L.w.moe_gate_w[0], D, 4, 2,
                                &o, NULL);
        float w1 = 1.0f / (1.0f + expf(-0.8f));
        TEST_ASSERT(sel[0] == 1 && sel[1] == 3, "the router picks experts 1 and 3");
        TEST_ASSERT(fabsf(sel_sc[0] - w1) < 1e-5f && fabsf(sel_sc[1] - (1.0f - w1)) < 1e-5f,
                    "their weights are renormalized to sum to 1");
    } else {
        TEST_ASSERT(0, "router loaded");
    }
    unload(&L, h);
}

/* A file refused after some layers' experts are wired unwinds without
 * freeing the mapped expert data (review 2026-11-16: moe_weights_free
 * free()d pointers into the file; ASan reported it). */
static void test_mixtral_late_refusal_unwinds(void) {
    GGUFHeader *h = build_mixtral(4, 2);
    snprintf(find_mut(h, "output_norm.weight")->name, GGUF_MAX_KEY_LEN, "%s", "output_norm.gone");
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_ERR_INVALID_WEIGHTS, "a Mixtral file without output_norm is refused");
    TEST_ASSERT(L.w.has_expert_quant, "the experts are marked as mapped, so unloading leaves them");
    unload(&L, h);
}

/* Parts of other MoE designs are refused, not ignored. */
static void test_mixtral_unsupported_refused(void) {
    static const struct { const char *key, *tensor; uint32_t v; const char *what; } bad[] = {
        { "expert_gating_func", NULL, 2, "sigmoid gating refused" },
        { "expert_shared_count", NULL, 1, "shared experts refused" },
        { "expert_group_count", NULL, 2, "expert groups refused" },
        { "expert_weights_norm", NULL, 0, "expert_weights_norm false refused" },
        { NULL, "blk.0.exp_probs_b.bias", 0, "expert selection biases refused" },
        { NULL, "blk.0.ffn_gate_up_exps.weight", 0, "fused gate+up experts refused" },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        GGUFHeader *h = build_mixtral(4, 2);
        if (bad[i].key) meta_arch_u32(h, bad[i].key, bad[i].v);
        else tensor_f32(h, bad[i].tensor, 4, 0);
        Loaded L;
        TEST_ASSERT(load(h, &L) == TN_ERR_UNSUPPORTED, bad[i].what);
        unload(&L, h);
    }

    /* One tensor per expert (older conversions): no stacked tensors. */
    GGUFHeader *h = build_llama("llama", 0);
    meta_arch_u32(h, "expert_count", 4);
    meta_arch_u32(h, "expert_used_count", 2);
    tensor_f32(h, "blk.0.ffn_gate_inp.weight", D, 4);
    tensor_f32(h, "blk.0.ffn_gate.0.weight", D, FF);
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_ERR_UNSUPPORTED, "per-expert tensors refused");
    unload(&L, h);

    /* OLMoE and Qwen2-MoE do not renormalize their picks: a file asking
     * for it is refused, not run without it. */
    static const char *const no_norm[2] = { "olmoe", "qwen2moe" };
    for (int i = 0; i < 2; i++) {
        h = build_moe_arch(no_norm[i], 4, 2);
        meta_arch_u32(h, "expert_weights_norm", 1);
        char msg[96], why[512];
        snprintf(msg, sizeof(msg), "%s with expert_weights_norm true refused", no_norm[i]);
        TernaryError e = load_capture(h, &L, why, sizeof(why));
        TEST_ASSERT(e == TN_ERR_UNSUPPORTED && strstr(why, "expert_weights_norm") != NULL, msg);
        unload(&L, h);
    }

    h = build_mixtral(4, 2);
    find_mut(h, "blk.0.ffn_gate_inp.weight")->dims[1] = 2;   /* 2 router rows for 4 experts */
    TEST_ASSERT(load(h, &L) == TN_ERR_INVALID_WEIGHTS, "router with too few rows refused");
    unload(&L, h);
}

/* Split tensors without the key_length_mla metadata of the split layout
 * are refused (the absorbed path needs its widths). */
static void test_deepseek2_split_layout_refused(void) {
    GGUFHeader *h = build_llama("deepseek2", 0);
    tensor_f32(h, "blk.0.attn_k_b.weight", D, 0);
    Config cfg;
    TEST_ASSERT(config_from_gguf(&cfg, h) == TN_ERR_UNSUPPORTED,
                "deepseek2 attn_k_b without key_length_mla refused");
    free_bufs();
    free(h);
}

/* Metadata-only header (tensor entries without data) for checks that read
 * no weights: real model shapes without allocating them. */
static GGUFHeader *build_meta(const char *arch, int dim, int heads, int kv, int ff) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "%s", arch);
    meta_arch_u32(h, "embedding_length", (uint32_t)dim);
    meta_arch_u32(h, "block_count", 1);
    meta_arch_u32(h, "attention.head_count", (uint32_t)heads);
    meta_arch_u32(h, "attention.head_count_kv", (uint32_t)kv);
    meta_arch_u32(h, "feed_forward_length", (uint32_t)ff);
    meta_arch_u32(h, "vocab_size", V);
    return h;
}

static void tensor_stub(GGUFHeader *h, const char *name, uint64_t ne0, uint64_t ne1) {
    GGUFTensor *t = &h->tensors[h->n_tensors++];
    memset(t, 0, sizeof(*t));
    snprintf(t->name, sizeof(t->name), "%s", name);
    t->type = GGUF_TYPE_F16;
    t->n_dims = 2;
    t->dims[0] = ne0;
    t->dims[1] = ne1;
}

/* DeepSeek-V2-Lite (config.json: hidden 2048, intermediate 10944, 16 heads
 * and KV heads, kv_lora_rank 512, qk_nope/rope/v 128/64/128, 64 routed
 * experts of 1408, 2 shared, top-6) in the legacy layout: attn_q, unsplit
 * attn_kv_b, no key_length_mla. */
static GGUFHeader *build_v2_lite(void) {
    GGUFHeader *h = build_meta("deepseek2", 2048, 16, 16, 10944);
    meta_arch_u32(h, "expert_count", 64);
    meta_arch_u32(h, "expert_used_count", 6);
    meta_arch_u32(h, "expert_feed_forward_length", 1408);
    meta_arch_u32(h, "expert_shared_count", 2);
    meta_arch_u32(h, "leading_dense_block_count", 1);
    meta_arch_u32(h, "attention.kv_lora_rank", 512);
    meta_arch_u32(h, "attention.key_length", 192);
    meta_arch_u32(h, "attention.value_length", 128);
    meta_arch_u32(h, "rope.dimension_count", 64);
    tensor_stub(h, "blk.0.attn_q.weight", 2048, 16 * 192);
    tensor_stub(h, "blk.0.attn_kv_a_mqa.weight", 2048, 512 + 64);
    tensor_stub(h, "blk.0.attn_kv_b.weight", 512, 16 * (128 + 128));
    return h;
}

static void set_meta(GGUFHeader *h, const char *suffix, uint32_t v) {
    char k[128];
    snprintf(k, sizeof(k), "%s.%s", h->arch, suffix);
    for (uint64_t i = 0; i < h->n_meta; i++)
        if (strcmp(h->meta[i].key, k) == 0) { h->meta[i].val.u32 = v; return; }
    meta_u32(h, k, v);
}

/* The split-layout and query-LoRA refusals, and the MoE/MLA width checks,
 * must not catch a V2-Lite file. */
static void test_deepseek2_legacy_accepted(void) {
    GGUFHeader *h = build_v2_lite();
    Config cfg;
    MoEConfig mc;
    TEST_ASSERT(config_from_gguf(&cfg, h) == TN_OK, "legacy deepseek2 (V2-Lite) header passes config_from_gguf");
    TEST_ASSERT(moe_config_from_gguf(&mc, h) == TN_OK && mc.has_mla && mc.is_moe &&
                mc.qk_nope_head_dim == 128 && mc.num_experts == 64,
                "V2-Lite header reads as MLA + MoE");
    /* No query LoRA: the fused MLA, whose long prompt steps are faster
     * (5-171); the absorbed one runs the split layout and query LoRAs. */
    TEST_ASSERT(!mc.mla_absorbed && mc.q_lora_rank == 0, "V2-Lite keeps the fused MLA");
    free(h);
}

/* DeepSeek-V3 expert groups (expert_group_count / expert_group_used_count)
 * reach the MoE config; groups that do not divide the experts, or that use
 * every group, are refused. */
static void test_deepseek2_expert_groups(void) {
    GGUFHeader *h = build_v2_lite();
    MoEConfig mc;
    set_meta(h, "expert_group_count", 8);
    set_meta(h, "expert_group_used_count", 3);
    TEST_ASSERT(moe_config_from_gguf(&mc, h) == TN_OK && mc.n_expert_groups == 8 &&
                mc.n_group_used == 3, "deepseek2 expert groups are read");
    set_meta(h, "expert_group_count", 7);
    TEST_ASSERT(moe_config_from_gguf(&mc, h) == TN_ERR_INVALID_CONFIG,
                "7 groups of 64 experts refused");
    set_meta(h, "expert_group_count", 8);
    set_meta(h, "expert_group_used_count", 8);
    TEST_ASSERT(moe_config_from_gguf(&mc, h) == TN_ERR_INVALID_CONFIG,
                "using all 8 of 8 groups refused");
    set_meta(h, "expert_group_count", 1);
    set_meta(h, "expert_group_used_count", 1);
    TEST_ASSERT(moe_config_from_gguf(&mc, h) == TN_OK, "one group (GigaChat3, Moonlight) loads");
    free(h);
}

/* Expert and MLA widths past the buffers the forward pass writes into. */
static void test_moe_shape_limits(void) {
    static const struct { const char *key; uint32_t v; const char *what; } bad[] = {
        { "expert_count", MOE_MAX_EXPERTS + 1, "deepseek2: expert_count past MOE_MAX_EXPERTS refused" },
        { "expert_used_count", 65, "deepseek2: expert_used_count > expert_count refused" },
        { "expert_feed_forward_length", 10945, "deepseek2: expert width > feed_forward_length refused" },
        { "expert_shared_count", 8, "deepseek2: shared experts wider than feed_forward_length refused" },
        { "attention.kv_lora_rank", 10944, "deepseek2: kv_lora_rank + rope > feed_forward_length refused" },
        { "attention.value_length", 129, "deepseek2: value width > dim / heads refused" },
        { "attention.key_length", 64 + 129, "deepseek2: key width > dim / heads refused" },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        GGUFHeader *h = build_v2_lite();
        set_meta(h, bad[i].key, bad[i].v);
        MoEConfig mc;
        TEST_ASSERT(moe_config_from_gguf(&mc, h) == TN_ERR_UNSUPPORTED, bad[i].what);
        free(h);
    }

    /* The split (absorbed) layout: DeepSeek-V3's 128 heads pass; a head
     * count whose products with the widths overflow int is refused. */
    for (int i = 0; i < 2; i++) {
        GGUFHeader *h = build_v2_lite();
        set_meta(h, "attention.key_length_mla", 4112);
        set_meta(h, "attention.value_length_mla", 128);
        set_meta(h, "attention.head_count", i == 0 ? 128 : 1048576);
        MoEConfig mc;
        TernaryError e = moe_config_from_gguf(&mc, h);
        if (i == 0) TEST_ASSERT(e == TN_OK && mc.mla_absorbed, "split MLA, 128 heads accepted");
        if (i == 1) TEST_ASSERT(e == TN_ERR_UNSUPPORTED, "split MLA, 1048576 heads refused");
        free(h);
    }

    /* Qwen3-30B-A3B: hidden 2048, intermediate 6144, 32 heads, 4 KV heads,
     * head_dim 128, 128 experts of 768, top-8. */
    for (int i = 0; i < 3; i++) {
        GGUFHeader *h = build_meta("qwen3moe", 2048, 32, 4, 6144);
        meta_arch_u32(h, "expert_count", i == 1 ? 1024 : 128);
        meta_arch_u32(h, "expert_used_count", 8);
        meta_arch_u32(h, "expert_feed_forward_length", i == 2 ? 6145 : 768);
        meta_arch_u32(h, "attention.key_length", 128);
        MoEConfig mc;
        TernaryError e = moe_config_from_gguf(&mc, h);
        if (i == 0) TEST_ASSERT(e == TN_OK, "Qwen3-30B-A3B shape accepted");
        if (i == 1) TEST_ASSERT(e == TN_ERR_UNSUPPORTED, "qwen3moe: 1024 experts refused");
        if (i == 2) TEST_ASSERT(e == TN_ERR_UNSUPPORTED, "qwen3moe: expert width > feed_forward_length refused");
        free(h);
    }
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

/* f rounded to BF16, to nearest even, as the loader widens an F32/F16 head
   (gguf_loader.c f32_to_bf16_round; fixtures hold no NaN). */
static float bf16_round(float f) {
    uint32_t u; memcpy(&u, &f, 4);
    u += ((u >> 16) & 1u) + 0x7FFFu;
    u &= 0xFFFF0000u; memcpy(&f, &u, 4); return f;
}

/* f with its low 16 bits cleared (a BF16 value exactly, for the BF16
 * fixtures' data). */
static float bf16_trunc(float f) {
    uint32_t u; memcpy(&u, &f, 4); u &= 0xFFFF0000u; memcpy(&f, &u, 4); return f;
}

/* Mixtral FFN of layer 0 (llama.cpp build_moe_ffn): softmax over the
 * router logits, the top-k experts, their weights renormalized to sum to 1
 * (left as softmax probabilities when g_ref_renorm is 0), SwiGLU per expert,
 * the weighted sum into out. */
static int g_ref_renorm = 1;
/* > 0: NEOX rotation of the first g_ref_rot dims of each head only
 * (MiniMax-M2's partial rotary) */
static int g_ref_rot = 0;
/* 1: MiniMax-M2's routing (DeepSeek-V3's): sigmoid scores, the top-k picked
 * on the scores plus blk.0.exp_probs_b.bias, the picks' unbiased scores
 * (renormalized as g_ref_renorm says) */
static int g_ref_sigmoid = 0;
/* PhiMoE: sparsemixer routing (top-2, each pick its own softmax over the
 * logits within 2 * 0.01 relative of it) and LayerNorms with biases. */
static int g_ref_sparsemixer = 0, g_ref_layernorm = 0;
static void ref_layernorm(float *o, const float *x, const float *w, const float *b, int n);
/* The norm of a block: RMSNorm plus the bias when the fixture has one, or
 * LayerNorm (g_ref_layernorm). */
static void ref_block_norm(GGUFHeader *h, float *o, const float *x, const char *wn,
                           const char *bn);

static void ref_moe_ffn(GGUFHeader *h, const float *xb, float *out) {
    enum { MAXE = 8 };
    const int ne = (int)find_mut(h, "blk.0.ffn_gate_inp.weight")->dims[1];
    char kk[96];
    snprintf(kk, sizeof(kk), "%s.expert_used_count", h->arch);
    const int k = (int)gguf_meta_u32(h, kk, 0);
    float p[MAXE], mx = -1e30f, sum = 0.0f, wsum = 0.0f;
    float ga[2 * FF], up[2 * FF], tmp[64];
    int pick[MAXE], taken[MAXE] = { 0 };
    ref_matvec(p, xb, tdata(h, "blk.0.ffn_gate_inp.weight"), D, ne);
    float sel[MAXE];
    if (g_ref_sigmoid) {
        const float *b = tdata(h, "blk.0.exp_probs_b.bias");
        for (int e = 0; e < ne; e++) { p[e] = 1.0f / (1.0f + expf(-p[e])); sel[e] = p[e] + b[e]; }
    } else {
        for (int e = 0; e < ne; e++) if (p[e] > mx) mx = p[e];
        for (int e = 0; e < ne; e++) { p[e] = expf(p[e] - mx); sum += p[e]; }
        for (int e = 0; e < ne; e++) { p[e] /= sum; sel[e] = p[e]; }
    }
    for (int j = 0; j < k; j++) {
        int best = -1;
        for (int e = 0; e < ne; e++)
            if (!taken[e] && (best < 0 || sel[e] > sel[best])) best = e;
        pick[j] = best;
        taken[best] = 1;
        wsum += p[best];
    }
    float smw[MAXE] = { 0 };
    if (g_ref_sparsemixer) {
        /* transformers' sparsemixer on the raw logits, not p. */
        float lg[MAXE];
        int tk[MAXE] = { 0 };
        ref_matvec(lg, xb, tdata(h, "blk.0.ffn_gate_inp.weight"), D, ne);
        for (int j = 0; j < 2; j++) {
            int best = -1;
            for (int e = 0; e < ne; e++) if (!tk[e] && (best < 0 || lg[e] > lg[best])) best = e;
            double z = 0.0;
            for (int e = 0; e < ne; e++) {
                const float f = fmaxf(fabsf(lg[e]), lg[best]);
                if (!tk[e] && (lg[best] - lg[e]) / f <= 0.02f) z += exp(lg[e] - lg[best]);
            }
            pick[j] = best;
            smw[j] = (float)(1.0 / z);
            tk[best] = 1;
        }
    }
    for (int i = 0; i < D; i++) out[i] = 0.0f;
    for (int j = 0; j < k; j++) {
        const int e = pick[j];
        const float wt = g_ref_sparsemixer ? smw[j] : g_ref_renorm ? p[e] / wsum : p[e];
        ref_matvec(ga, xb, tdata(h, "blk.0.ffn_gate_exps.weight") + (size_t)e * FF * D, D, FF);
        ref_matvec(up, xb, tdata(h, "blk.0.ffn_up_exps.weight") + (size_t)e * FF * D, D, FF);
        for (int i = 0; i < FF; i++) ga[i] = ga[i] / (1.0f + expf(-ga[i])) * up[i];
        ref_matvec(tmp, ga, tdata(h, "blk.0.ffn_down_exps.weight") + (size_t)e * D * FF, FF, D);
        for (int i = 0; i < D; i++) out[i] += wt * tmp[i];
    }
    /* A shared expert of up to 2 FF rows (Qwen2-MoE: scaled by
     * sigmoid(gate . x)). */
    if (find_mut(h, "blk.0.ffn_up_shexp.weight")) {
        const int sf = (int)find_mut(h, "blk.0.ffn_up_shexp.weight")->dims[1];
        float g = 1.0f;
        const GGUFTensor *gt = find_mut(h, "blk.0.ffn_gate_inp_shexp.weight");
        if (gt) {
            double d = 0.0;
            for (int i = 0; i < D; i++) d += (double)((const float *)gt->data)[i] * xb[i];
            g = (float)(1.0 / (1.0 + exp(-d)));
        }
        ref_matvec(ga, xb, tdata(h, "blk.0.ffn_gate_shexp.weight"), D, sf);
        ref_matvec(up, xb, tdata(h, "blk.0.ffn_up_shexp.weight"), D, sf);
        for (int i = 0; i < sf; i++) ga[i] = ga[i] / (1.0f + expf(-ga[i])) * up[i];
        ref_matvec(tmp, ga, tdata(h, "blk.0.ffn_down_shexp.weight"), sf, D);
        for (int i = 0; i < D; i++) out[i] += g * tmp[i];
    }
}

/* Scalar llama forward (NORM rope, theta 10000, no output.weight -> tied
 * BF16 head, F32 embedding lookup) for a 1-layer model with head width hd,
 * dense or Mixtral FFN; returns logits of the last of n_pos tokens 1, 2, ... */
static int g_ref_window = 0;   /* > 0: each position attends to its last g_ref_window */
static int g_ref_nope = 0;     /* 1: no RoPE (a NoPE layer) */
/* OLMoE: RMSNorm of all of Q and all of K (attn_q_norm, attn_k_norm) before
 * NEOX rotation, instead of NORM rotation without a QK-norm */
static int g_ref_olmoe = 0;
static int g_ref_neox = 0;     /* 1: NEOX rotation without OLMoE's QK-norm (PhiMoE) */
/* Granite's multipliers in the reference: embedding, attention scale,
 * residual, logit divisor (0 = none) */
static float g_ref_gr[4];

/* y += the tensor `name` of h (n F32 values) when the fixture has it: the
 * biases of the families that carry them (PhiMoE's RMSNorm biases too). */
static void ref_add_bias(GGUFHeader *h, const char *name, float *y, int n) {
    const GGUFTensor *t = find_mut(h, name);
    for (int i = 0; t && i < n; i++) y[i] += ((const float *)t->data)[i];
}

static void ref_forward(GGUFHeader *h, int hd, int n_pos, float *logits) {
    enum { MAXP = 6 };
    const int qw = H * hd, kw = KVH * hd;
    float kc[MAXP][KVH * 16], vc[MAXP][KVH * 16];
    float x[DMAX], xb[DMAX], q[H * 16], o[H * 16], ffa[FF], ffb[FF], tmp[DMAX];
    for (int pos = 0; pos < n_pos; pos++) {
        int tok = pos + 1;
        for (int i = 0; i < D; i++) x[i] = tdata(h, "token_embd.weight")[tok * D + i];
        for (int i = 0; g_ref_gr[0] > 0.0f && i < D; i++) x[i] *= g_ref_gr[0];
        ref_block_norm(h, xb, x, "blk.0.attn_norm.weight", "blk.0.attn_norm.bias");
        ref_matvec(q, xb, tdata(h, "blk.0.attn_q.weight"), D, qw);
        ref_matvec(kc[pos], xb, tdata(h, "blk.0.attn_k.weight"), D, kw);
        ref_matvec(vc[pos], xb, tdata(h, "blk.0.attn_v.weight"), D, kw);
        ref_add_bias(h, "blk.0.attn_q.bias", q, qw);
        ref_add_bias(h, "blk.0.attn_k.bias", kc[pos], kw);
        ref_add_bias(h, "blk.0.attn_v.bias", vc[pos], kw);
        if (g_ref_olmoe) {
            ref_rmsnorm(q, q, tdata(h, "blk.0.attn_q_norm.weight"), qw);
            ref_rmsnorm(kc[pos], kc[pos], tdata(h, "blk.0.attn_k_norm.weight"), kw);
        }
        for (int hh = 0; (g_ref_olmoe || g_ref_neox) && hh < H + KVH; hh++) {   /* NEOX rope */
            float *v = hh < H ? q + hh * hd : kc[pos] + (hh - H) * hd;
            const int rot = g_ref_rot > 0 ? g_ref_rot : hd;
            for (int i = 0; i < rot / 2; i++) {
                float th = (float)pos / powf(10000.0f, (float)(2 * i) / (float)rot);
                float c = cosf(th), sn = sinf(th), a = v[i], b = v[i + rot / 2];
                v[i] = a * c - b * sn;
                v[i + rot / 2] = a * sn + b * c;
            }
        }
        for (int hh = 0; !g_ref_nope && !g_ref_olmoe && !g_ref_neox && hh < H + KVH; hh++) {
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
            const int t0 = g_ref_window > 0 && pos >= g_ref_window ? pos - g_ref_window + 1 : 0;
            for (int t = t0; t <= pos; t++) {
                float sc = 0.0f;
                for (int i = 0; i < hd; i++) sc += q[hh * hd + i] * kc[t][kh * hd + i];
                att[t] = g_ref_gr[1] > 0.0f ? sc * g_ref_gr[1] : sc / sqrtf((float)hd);
                if (att[t] > mx) mx = att[t];
            }
            for (int t = t0; t <= pos; t++) { att[t] = expf(att[t] - mx); sum += att[t]; }
            for (int i = 0; i < hd; i++) {
                float acc = 0.0f;
                for (int t = t0; t <= pos; t++) acc += att[t] / sum * vc[t][kh * hd + i];
                o[hh * hd + i] = acc;
            }
        }
        ref_matvec(tmp, o, tdata(h, "blk.0.attn_output.weight"), qw, D);
        ref_add_bias(h, "blk.0.attn_output.bias", tmp, D);
        const float rs = g_ref_gr[2] > 0.0f ? g_ref_gr[2] : 1.0f;
        for (int i = 0; i < D; i++) x[i] += rs * tmp[i];
        ref_block_norm(h, xb, x, "blk.0.ffn_norm.weight", "blk.0.ffn_norm.bias");
        if (find_mut(h, "blk.0.ffn_gate_inp.weight")) {
            ref_moe_ffn(h, xb, tmp);
        } else {
            ref_matvec(ffa, xb, tdata(h, "blk.0.ffn_gate.weight"), D, FF);
            ref_matvec(ffb, xb, tdata(h, "blk.0.ffn_up.weight"), D, FF);
            for (int i = 0; i < FF; i++) ffa[i] = ffa[i] / (1.0f + expf(-ffa[i])) * ffb[i];
            ref_matvec(tmp, ffa, tdata(h, "blk.0.ffn_down.weight"), FF, D);
        }
        for (int i = 0; i < D; i++) x[i] += rs * tmp[i];
    }
    ref_block_norm(h, xb, x, "output_norm.weight", "output_norm.bias");
    /* The head: output.weight when the fixture has one, else the tied
     * embedding (both widened to BF16 by the loader). */
    const float *head = find_mut(h, "output.weight") ? tdata(h, "output.weight")
                                                     : tdata(h, "token_embd.weight");
    for (int v = 0; v < V; v++) {
        float acc = 0.0f;
        for (int i = 0; i < D; i++) acc += bf16_round(head[v * D + i]) * xb[i];
        const GGUFTensor *ob = find_mut(h, "output.bias");
        if (ob) acc += ((const float *)ob->data)[v];
        logits[v] = g_ref_gr[3] > 0.0f ? acc / g_ref_gr[3] : acc;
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

/* Three tokens through the routed FFN against the scalar reference. The
 * fixture's logits are small (about 0.02: small tied head and final norm),
 * so the tolerance is relative; the reference without renormalization is
 * about 1 % off, so the comparison can tell. */
/* The routed FFN applies expert e's weights for pick e: moe_ffn_forward on
 * hand-chosen inputs, against ref_moe_ffn on the same input, with a router
 * that makes each input pick a known pair at weights far from 0.5 (review
 * 2026-11-16: through the whole model only the last token's FFN reached the
 * logits, at near-equal weights, so swapping two experts passed). Every
 * expert is picked by some input, so a swapped or misindexed expert misses. */
static void test_mixtral_ffn_applies_each_expert(void) {
    GGUFHeader *h = build_mixtral(4, 2);
    float *router = (float *)find_mut(h, "blk.0.ffn_gate_inp.weight")->data;
    /* expert e scores x[e] * 4 (+ x[e + 4] for a second component): input
     * "pick a, b" sets x[a] = 1, x[b] = 0.5, the rest 0. */
    for (int e = 0; e < 4; e++)
        for (int i = 0; i < D; i++) router[e * D + i] = (i == e) ? 4.0f : 0.0f;
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_OK, "Mixtral fixture loads");
    RunState s;
    L.cfg.seq_len = 8;
    TEST_ASSERT(run_state_alloc(&s, &L.cfg, L.cfg.seq_len) == TN_OK, "run state");
    static const int pairs[6][2] = { {0, 1}, {1, 0}, {2, 3}, {3, 2}, {0, 3}, {2, 1} };
    int ok = 1;
    float worst = 0.0f, scale = 0.0f;
    for (int c = 0; c < 6; c++) {
        float xb[8] = { 0 }, ref[8], ones[8] = { 0 };
        xb[pairs[c][0]] = 1.0f;
        xb[pairs[c][1]] = 0.5f;
        /* moe_ffn_forward normalizes s->x with ffn_norm first; feed it an x
         * whose normed value is xb by setting ffn_norm to 1 and x = xb
         * scaled so its RMS is 1. */
        for (int i = 0; i < D; i++) ones[i] = 1.0f;
        memcpy(L.w.rms_ffn_weight[0], ones, sizeof(ones));
        float ss = 0.0f;
        for (int i = 0; i < D; i++) ss += xb[i] * xb[i];
        float k = sqrtf(ss / (float)D + 1e-5f);
        float x0[8];
        for (int i = 0; i < D; i++) s.x[i] = x0[i] = xb[i] * k;
        moe_ffn_forward(&s, &L.w, &L.cfg, &L.mc, 0, NULL);
        /* The reference gets exactly what the model's rmsnorm produced. */
        ref_rmsnorm(xb, x0, L.w.rms_ffn_weight[0], D);
        ref_moe_ffn(h, xb, ref);
        /* moe_ffn_forward adds its output to the residual s->x. */
        for (int i = 0; i < D; i++) {
            float got = s.x[i] - x0[i], d = fabsf(got - ref[i]);
            if (d > worst) worst = d;
            if (fabsf(ref[i]) > scale) scale = fabsf(ref[i]);
        }
    }
    ok = scale > 0.0f && worst <= 1e-4f * scale + 1e-6f;
    printf("  routed FFN vs reference over 6 picks: max |diff| %.3g of %.3g\n", (double)worst, (double)scale);
    TEST_ASSERT(ok, "each pick applies that expert's weights (all four experts, both orders)");
    run_state_free(&s);
    unload(&L, h);
}

/* ── DeepSeek-V2 shared experts widened at load ──────────────────────── */

/* A one-layer deepseek2 (MLA + MoE) header of width 256: two zero routed
 * experts (F32), one shared expert whose gate and up are Q4_K (kept as
 * they are) and whose down is Q6_K (widened to F32 by the loader). */
static GGUFHeader *build_ds2_shexp(float **wg, float **wu, float **wd) {
    enum { SD = 256, SH = 256, NE = 2 };
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "deepseek2");
    meta_arch_u32(h, "embedding_length", SD);
    meta_arch_u32(h, "block_count", 1);
    meta_arch_u32(h, "attention.head_count", 2);
    meta_arch_u32(h, "attention.head_count_kv", 2);
    meta_arch_u32(h, "feed_forward_length", 2 * SH);   /* covers the MLA widths */
    meta_arch_u32(h, "expert_count", NE);
    meta_arch_u32(h, "expert_used_count", 1);
    meta_arch_u32(h, "expert_feed_forward_length", SH);
    meta_arch_u32(h, "expert_shared_count", 1);
    meta_arch_u32(h, "leading_dense_block_count", 0);
    meta_arch_u32(h, "attention.kv_lora_rank", 64);
    meta_arch_u32(h, "attention.key_length", 128);
    meta_arch_u32(h, "attention.value_length", 128);
    meta_arch_u32(h, "rope.dimension_count", 32);
    tensor_f32(h, "token_embd.weight", SD, V);
    tensor_f32(h, "output_norm.weight", SD, 0);
    tensor_f32(h, "blk.0.attn_norm.weight", SD, 0);
    tensor_f32(h, "blk.0.ffn_norm.weight", SD, 0);
    tensor_f32(h, "blk.0.attn_kv_a_norm.weight", 64, 0);
    tensor_f32(h, "blk.0.attn_q.weight", SD, 2 * 128);
    tensor_f32(h, "blk.0.attn_kv_a_mqa.weight", SD, 64 + 32);
    tensor_f32(h, "blk.0.attn_kv_b.weight", 64, 2 * (96 + 128));
    tensor_f32(h, "blk.0.attn_output.weight", 2 * 128, SD);
    tensor_f32(h, "blk.0.ffn_gate_inp.weight", SD, NE);
    tensor_f32(h, "blk.0.exp_probs_b.bias", NE, 0);
    static const char *const exps[3] = { "blk.0.ffn_gate_exps.weight", "blk.0.ffn_up_exps.weight",
                                         "blk.0.ffn_down_exps.weight" };
    for (int i = 0; i < 3; i++) {
        tensor_f32(h, exps[i], SD, SH);
        GGUFTensor *t = find_mut(h, exps[i]);
        float *buf = (float *)calloc((size_t)SD * SH * NE, sizeof(float));
        g_bufs[g_nbufs++] = buf;
        t->data = buf;
        t->size_bytes = (size_t)SD * SH * NE * sizeof(float);
        t->n_dims = 3;
        t->dims[2] = NE;
    }
    /* The shared expert: values in [-0.2, 0.2), quantized, and their
     * dequantized F32 copies (what the forward pass should multiply by). */
    static const char *const sh[3] = { "blk.0.ffn_gate_shexp.weight", "blk.0.ffn_up_shexp.weight",
                                       "blk.0.ffn_down_shexp.weight" };
    float **ref[3] = { wg, wu, wd };
    for (int i = 0; i < 3; i++) {
        const int ty = i < 2 ? GGUF_TYPE_Q4_K : GGUF_TYPE_Q6_K;
        const size_t n = (size_t)SD * SH, bytes = kq_row_size(ty, SD) * SH;
        float *f = (float *)malloc(n * sizeof(float));
        uint8_t *q = (uint8_t *)malloc(bytes);
        for (size_t j = 0; j < n; j++) f[j] = 0.4f * (float)((j * 37 + (size_t)i * 11) % 101) / 101.0f - 0.2f;
        kq_quantize_rows(ty, f, q, SH, SD, NULL);
        gguf_dequant(f, q, ty, n);
        g_bufs[g_nbufs++] = f;
        g_bufs[g_nbufs++] = q;
        *ref[i] = f;
        GGUFTensor *t = &h->tensors[h->n_tensors++];
        memset(t, 0, sizeof(*t));
        snprintf(t->name, sizeof(t->name), "%s", sh[i]);
        t->type = (GGUFType)ty;
        t->data = q;
        t->size_bytes = bytes;
        t->n_dims = 2;
        t->dims[0] = SD;
        t->dims[1] = SH;
    }
    return h;
}

/* The shared expert's Q6_K down projection is widened to F32 at load; the
 * MoE FFN must run it as F32.  With its file type recorded instead
 * (before 2026-11-25), the fused executor read the F32 copy as Q6_K blocks
 * and DeepSeek-V2-Lite Q4_K_M answered "!!!!". */
static void test_deepseek2_widened_shared_expert(void) {
    enum { SD = 256, SH = 256 };
    float *wg = NULL, *wu = NULL, *wd = NULL;
    GGUFHeader *h = build_ds2_shexp(&wg, &wu, &wd);
    Loaded L;
    const int loaded = load(h, &L) == TN_OK;
    TEST_ASSERT(loaded, "deepseek2 fixture with a Q6_K shared down loads");
    if (!loaded) {
        unload(&L, h);
        return;
    }
    TEST_ASSERT(L.w.moe_probs_b[0] == (const float *)find_mut(h, "blk.0.exp_probs_b.bias")->data,
                "the expert selection bias (exp_probs_b) is wired zero-copy");
    TEST_ASSERT(L.w.shared_w2_type_per_layer && L.w.shared_w2_type_per_layer[0] == GGUF_TYPE_F32 &&
                    L.w.shared_w1_type_per_layer[0] == GGUF_TYPE_Q4_K,
                "the widened shared down is recorded as F32, the kept Q4_K gate as Q4_K");
    RunState s;
    L.cfg.seq_len = 8;
    TEST_ASSERT(run_state_alloc(&s, &L.cfg, L.cfg.seq_len) == TN_OK, "run state");
    /* x of RMS 1 and ffn_norm 1: the FFN sees x itself. */
    static float x0[SD], hg[SH], hu[SH], ref[SD];
    for (int i = 0; i < SD; i++) x0[i] = (float)((i * 29) % 23) / 11.0f - 1.0f;
    float ss = 0.0f;
    for (int i = 0; i < SD; i++) { L.w.rms_ffn_weight[0][i] = 1.0f; ss += x0[i] * x0[i]; }
    for (int i = 0; i < SD; i++) x0[i] /= sqrtf(ss / SD);
    memcpy(s.x, x0, sizeof(x0));
    moe_ffn_forward(&s, &L.w, &L.cfg, &L.mc, 0, NULL);
    float xb[SD];
    ref_rmsnorm(xb, x0, L.w.rms_ffn_weight[0], SD);
    ref_matvec(hg, xb, wg, SD, SH);
    ref_matvec(hu, xb, wu, SD, SH);
    for (int o = 0; o < SH; o++) hg[o] = hg[o] / (1.0f + expf(-hg[o])) * hu[o];
    ref_matvec(ref, hg, wd, SH, SD);
    float worst = 0.0f, scale = 0.0f;
    for (int i = 0; i < SD; i++) {
        float d = fabsf((s.x[i] - x0[i]) - ref[i]);
        if (!(d <= worst)) worst = d;   /* NaN counts as worst */
        if (fabsf(ref[i]) > scale) scale = fabsf(ref[i]);
    }
    printf("  shared expert vs F32 reference: max |diff| %.3g of %.3g\n", (double)worst, (double)scale);
    TEST_ASSERT(scale > 0.0f && worst <= 0.03f * scale,
                "the shared expert (Q4_K gate/up, Q6_K down widened to F32) matches the reference");
    run_state_free(&s);
    unload(&L, h);
}

/* Re-encode an F32 tensor whose values are exact in BF16 as BF16. */
static void to_bf16_exact(GGUFHeader *h, const char *name) {
    GGUFTensor *t = find_mut(h, name);
    const float *f = (const float *)t->data;
    const size_t n = t->size_bytes / sizeof(float);
    uint16_t *b = (uint16_t *)malloc(n * 2);
    g_bufs[g_nbufs++] = b;
    for (size_t i = 0; i < n; i++) {
        uint32_t u;
        memcpy(&u, &f[i], 4);
        b[i] = (uint16_t)(u >> 16);
    }
    t->type = GGUF_TYPE_BF16;
    t->data = b;
    t->size_bytes = n * 2;
}

/* BF16 MLA projections in DeepSeek-V2's fused layout stay BF16, zero-copy
 * in the file (2026-12-02; they were widened to F32), and the forward pass
 * equals the same fixture with those values as F32 within the BF16/F32
 * kernels' summation difference. */
static void test_deepseek2_bf16_attention_kept(void) {
    static const char *const att[4] = { "blk.0.attn_q.weight", "blk.0.attn_kv_a_mqa.weight",
                                        "blk.0.attn_kv_b.weight", "blk.0.attn_output.weight" };
    float *wg, *wu, *wd, lg32[V], lg16[V];
    int ok32 = 0, ok16 = 0, kept = 0;
    for (int bf = 0; bf < 2; bf++) {
        GGUFHeader *h = build_ds2_shexp(&wg, &wu, &wd);
        for (int i = 0; i < 4; i++) {
            /* Values exact in BF16, so both loads multiply the same numbers. */
            GGUFTensor *t = find_mut(h, att[i]);
            float *f = (float *)t->data;
            for (size_t j = 0; j < t->size_bytes / sizeof(float); j++)
                f[j] = (float)((int)((j * 37 + (size_t)i * 13) % 61) - 30) / 256.0f;
            if (bf) to_bf16_exact(h, att[i]);
        }
        Loaded L;
        const int loaded = load(h, &L) == TN_OK;
        if (bf && loaded)
            kept = L.w.mla_wq_type[0] == WEIGHT_TYPE_BF16 &&
                   L.w.mla_wkv_a_type[0] == WEIGHT_TYPE_BF16 &&
                   L.w.mla_wkv_b_type[0] == WEIGHT_TYPE_BF16 &&
                   L.w.wo_type[0] == WEIGHT_TYPE_BF16 &&
                   L.w.mla_wkv_b[0] == (const tn_i8 *)find_mut(h, att[2])->data;
        RunState s;
        L.cfg.seq_len = 8;
        if (loaded && run_state_alloc_model(&s, &L.cfg, &L.mc, L.cfg.seq_len) == TN_OK) {
            const float *lg = NULL;
            for (int pos = 0; pos < 3; pos++)
                lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
            if (lg) memcpy(bf ? lg16 : lg32, lg, sizeof(lg32));
            if (bf) ok16 = lg != NULL; else ok32 = lg != NULL;
            run_state_free_model(&s, &L.cfg, &L.mc);
        }
        unload(&L, h);
    }
    TEST_ASSERT(kept, "BF16 MLA projections (fused layout) are kept BF16, zero-copy");
    float maxd = ok32 && ok16 ? 0.0f : INFINITY, scale = 0.0f;
    for (int v = 0; ok32 && ok16 && v < V; v++) {
        const float d = fabsf(lg16[v] - lg32[v]);
        if (!(d <= maxd)) maxd = isfinite(d) ? d : INFINITY;
        if (fabsf(lg32[v]) > scale) scale = fabsf(lg32[v]);
    }
    TEST_ASSERT(maxd <= 1e-4f * (scale + 1.0f), "BF16 MLA forward equals the F32 load's");
}

/* ── DeepSeek-V3 split MLA layout (2026-11-29, B14b) ─────────────────────
 * Two layers of a current llama.cpp deepseek2 conversion in miniature: dim
 * 32, 2 heads, query LoRA 16, KV latent 16, nope 8, rope 4 (YaRN off),
 * value 8, attn_k_b [nope, lora, heads] and attn_v_b [lora, v, heads],
 * dense FFN layers (leading_dense_block_count 2), F32 everywhere. Two
 * layers, so a KV row's layer index is checked. */
#define MDS3_LAYERS 2
enum { MD = 32, MH = 2, MQL = 16, MLR = 16, MNO = 8, MRO = 4, MVD = 8, MFF = 64, MV = 8 };

static void tensor_f32_3d(GGUFHeader *h, const char *name, uint64_t a, uint64_t b, uint64_t c) {
    tensor_f32(h, name, a, b * c);
    GGUFTensor *t = find_mut(h, name);
    t->n_dims = 3;
    t->dims[1] = b;
    t->dims[2] = c;
}

static GGUFHeader *build_ds3_split(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "deepseek2");
    meta_arch_u32(h, "embedding_length", MD);
    meta_arch_u32(h, "block_count", MDS3_LAYERS);
    meta_arch_u32(h, "attention.head_count", MH);
    meta_arch_u32(h, "attention.head_count_kv", 1);
    meta_arch_u32(h, "feed_forward_length", MFF);
    meta_arch_u32(h, "vocab_size", MV);
    meta_arch_u32(h, "expert_count", 2);
    meta_arch_u32(h, "expert_used_count", 1);
    meta_arch_u32(h, "expert_feed_forward_length", 16);
    meta_arch_u32(h, "expert_shared_count", 1);
    meta_arch_u32(h, "leading_dense_block_count", MDS3_LAYERS);
    meta_arch_u32(h, "attention.q_lora_rank", MQL);
    meta_arch_u32(h, "attention.kv_lora_rank", MLR);
    meta_arch_u32(h, "attention.key_length", MLR + MRO);
    meta_arch_u32(h, "attention.value_length", MLR);
    meta_arch_u32(h, "attention.key_length_mla", MNO + MRO);
    meta_arch_u32(h, "attention.value_length_mla", MVD);
    meta_arch_u32(h, "rope.dimension_count", MRO);
    tensor_f32(h, "token_embd.weight", MD, MV);
    tensor_f32(h, "output_norm.weight", MD, 0);
    for (int l = 0; l < MDS3_LAYERS; l++) {
        char n[64];
#define DS3_T(suffix) (snprintf(n, sizeof(n), "blk.%d." suffix, l), n)
        tensor_f32(h, DS3_T("attn_norm.weight"), MD, 0);
        tensor_f32(h, DS3_T("ffn_norm.weight"), MD, 0);
        tensor_f32(h, DS3_T("attn_q_a.weight"), MD, MQL);
        tensor_f32(h, DS3_T("attn_q_a_norm.weight"), MQL, 0);
        tensor_f32(h, DS3_T("attn_q_b.weight"), MQL, MH * (MNO + MRO));
        tensor_f32(h, DS3_T("attn_kv_a_mqa.weight"), MD, MLR + MRO);
        tensor_f32(h, DS3_T("attn_kv_a_norm.weight"), MLR, 0);
        tensor_f32_3d(h, DS3_T("attn_k_b.weight"), MNO, MLR, MH);
        tensor_f32_3d(h, DS3_T("attn_v_b.weight"), MLR, MVD, MH);
        tensor_f32(h, DS3_T("attn_output.weight"), MH * MVD, MD);
        tensor_f32(h, DS3_T("ffn_gate.weight"), MD, MFF);
        tensor_f32(h, DS3_T("ffn_up.weight"), MD, MFF);
        tensor_f32(h, DS3_T("ffn_down.weight"), MFF, MD);
#undef DS3_T
    }
    /* Distinct values per tensor (tensor_f32's fill repeats every 11), so a
     * head or a row read from the wrong place changes the logits. */
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        GGUFTensor *t = &h->tensors[i];
        float *d = (float *)t->data;
        const size_t n = t->size_bytes / sizeof(float);
        const int norm = strstr(t->name, "norm") != NULL;
        for (size_t j = 0; j < n; j++)
            d[j] = norm ? 1.0f + 0.05f * (float)((j * 5 + i) % 7)
                        : 0.3f * sinf(0.37f * (float)j + 1.3f * (float)i);
    }
    return h;
}

/* llama.cpp deepseek2.cpp's attention without the absorption (the
 * mathematically equal MHA form): per head k_nope = k_b^T c and v = v_b c
 * from each position's normed latent c, q from the LoRA, NORM RoPE on the
 * rope parts, scores (q_nope . k_nope + q_pe . k_pe) / sqrt(nope + rope);
 * then the dense SwiGLU FFN and the tied BF16 head. The embedding lookup
 * reads the F32 rows, as llama.cpp's get_rows does. Logits of the last of
 * n_pos tokens 1, 2, ... */
static void ref_ds3_forward(GGUFHeader *h, int n_pos, float *logits) {
    enum { MAXP = 4 };
    static float caches[MDS3_LAYERS][MAXP][MLR + MRO];
    float x[MD], xb[MD], qa[MQL], q[MH * (MNO + MRO)], o[MH * MVD], tmp[MD], ffa[MFF], ffb[MFF];
    char n[64];
#define DS3_W(suffix) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tdata(h, n))
    for (int pos = 0; pos < n_pos; pos++) {
        for (int i = 0; i < MD; i++) x[i] = tdata(h, "token_embd.weight")[(pos + 1) * MD + i];
        for (int l = 0; l < MDS3_LAYERS; l++) {
            float (*cache)[MLR + MRO] = caches[l];
            const float *k_b = DS3_W("attn_k_b.weight"), *v_b = DS3_W("attn_v_b.weight");
            ref_rmsnorm(xb, x, DS3_W("attn_norm.weight"), MD);
            ref_matvec(qa, xb, DS3_W("attn_q_a.weight"), MD, MQL);
            ref_rmsnorm(qa, qa, DS3_W("attn_q_a_norm.weight"), MQL);
            ref_matvec(q, qa, DS3_W("attn_q_b.weight"), MQL, MH * (MNO + MRO));
            ref_matvec(cache[pos], xb, DS3_W("attn_kv_a_mqa.weight"), MD, MLR + MRO);
            ref_rmsnorm(cache[pos], cache[pos], DS3_W("attn_kv_a_norm.weight"), MLR);
            for (int r = 0; r <= MH; r++) {      /* the heads' q_pe, then the shared k_pe */
                float *v = r < MH ? q + r * (MNO + MRO) + MNO : cache[pos] + MLR;
                for (int i = 0; i < MRO / 2; i++) {
                    float th = (float)pos / powf(10000.0f, (float)(2 * i) / (float)MRO);
                    float c = cosf(th), sn = sinf(th), a = v[2 * i], b = v[2 * i + 1];
                    v[2 * i] = a * c - b * sn;
                    v[2 * i + 1] = a * sn + b * c;
                }
            }
            for (int hh = 0; hh < MH; hh++) {
                const float *qh = q + hh * (MNO + MRO);
                const float *kb = k_b + (size_t)hh * MLR * MNO, *vb = v_b + (size_t)hh * MVD * MLR;
                float att[MAXP], mx = -1e30f, sum = 0.0f;
                for (int t = 0; t <= pos; t++) {
                    float sc = 0.0f;
                    for (int d = 0; d < MNO; d++) {     /* k_nope[d] = sum_r k_b[r][d] c[r] */
                        float kn = 0.0f;
                        for (int r = 0; r < MLR; r++) kn += kb[r * MNO + d] * cache[t][r];
                        sc += qh[d] * kn;
                    }
                    for (int d = 0; d < MRO; d++) sc += qh[MNO + d] * cache[t][MLR + d];
                    att[t] = sc / sqrtf((float)(MNO + MRO));
                    if (att[t] > mx) mx = att[t];
                }
                for (int t = 0; t <= pos; t++) { att[t] = expf(att[t] - mx); sum += att[t]; }
                for (int d = 0; d < MVD; d++) {
                    float acc = 0.0f;
                    for (int t = 0; t <= pos; t++) {
                        float vv = 0.0f;
                        for (int r = 0; r < MLR; r++) vv += vb[d * MLR + r] * cache[t][r];
                        acc += att[t] / sum * vv;
                    }
                    o[hh * MVD + d] = acc;
                }
            }
            ref_matvec(tmp, o, DS3_W("attn_output.weight"), MH * MVD, MD);
            for (int i = 0; i < MD; i++) x[i] += tmp[i];
            ref_rmsnorm(xb, x, DS3_W("ffn_norm.weight"), MD);
            ref_matvec(ffa, xb, DS3_W("ffn_gate.weight"), MD, MFF);
            ref_matvec(ffb, xb, DS3_W("ffn_up.weight"), MD, MFF);
            for (int i = 0; i < MFF; i++) ffa[i] = ffa[i] / (1.0f + expf(-ffa[i])) * ffb[i];
            ref_matvec(tmp, ffa, DS3_W("ffn_down.weight"), MFF, MD);
            for (int i = 0; i < MD; i++) x[i] += tmp[i];
        }
    }
#undef DS3_W
    ref_rmsnorm(xb, x, tdata(h, "output_norm.weight"), MD);
    for (int v = 0; v < MV; v++) {
        float acc = 0.0f;
        for (int i = 0; i < MD; i++)
            acc += bf16_round(tdata(h, "token_embd.weight")[v * MD + i]) * xb[i];
        logits[v] = acc;
    }
}

/* The split layout with a query LoRA loads, runs absorbed over a latent
 * cache (no generic K/V cache), and gives the unabsorbed reference's
 * logits: token by token, and as one 3-row step on a 2-thread pool (each
 * (head, row) item's own matmuls inline). A head reading another head's
 * k_b or v_b slice, the latent written before its norm, or a row reading a
 * position of its step not yet written all change the logits. */
/* A DeepSeek-V3 / GLM file's nextn layer (gguf_nextn_view): the split-MLA
 * fixture with a third layer, layer 2, given nextn.{eh_proj, enorm, hnorm,
 * shared_head_norm, shared_head_head} and nextn_predict_layers 1, loads as
 * that layer's one-layer model (its head as the model's, the trunk's
 * layers out of the way), and its rows run; the trunk file without the
 * view keeps its two layers. */
static void test_deepseek_nextn_view(void) {
    GGUFHeader *h = build_ds3_split();
    char n[96];
    snprintf(n, sizeof(n), "%s.block_count", h->arch);
    GGUFMeta *bc = (GGUFMeta *)gguf_meta_find(h, n);
    TEST_ASSERT(bc != NULL, "the fixture has a block_count");
    if (!bc) { free(h); free_bufs(); return; }
    TEST_ASSERT(gguf_nextn_view(h) == 0, "a file without a nextn layer is left as it is");
    /* Layer 1 again as layer 2 (the nextn layer), with its own nextn
     * tensors; a trunk of 2 layers and nextn_predict_layers 1. */
    const uint64_t n0 = h->n_tensors;
    for (uint64_t i = 0; i < n0; i++) {
        if (strncmp(h->tensors[i].name, "blk.1.", 6) != 0) continue;
        GGUFTensor *c = &h->tensors[h->n_tensors++];
        *c = h->tensors[i];
        c->name[4] = '2';   /* "blk.1." as "blk.2." */
    }
    bc->val.u32 = MDS3_LAYERS + 1;
    meta_arch_u32(h, "nextn_predict_layers", 1);
    tensor_f32(h, "blk.2.nextn.eh_proj.weight", 2 * MD, MD);
    tensor_f32(h, "blk.2.nextn.enorm.weight", MD, 0);
    tensor_f32(h, "blk.2.nextn.hnorm.weight", MD, 0);
    tensor_f32(h, "blk.2.nextn.shared_head_norm.weight", MD, 0);
    tensor_f32(h, "blk.2.nextn.shared_head_head.weight", MD, MV);
    Loaded T;
    TEST_ASSERT(load(h, &T) == TN_OK && T.cfg.n_layers == MDS3_LAYERS && !T.w.nextn,
                "the trunk loads its two layers (the nextn layer cut)");
    if (T.store) weights_free_gguf(T.store);
    if (T.moe_ok) moe_weights_free(&T.w, &T.mc);
    if (T.w_ok) weights_free_pointers(&T.w);
    TEST_ASSERT(gguf_nextn_view(h) == 1, "the nextn layer's view");
    Loaded L;
    const TernaryError le = load(h, &L);
    TEST_ASSERT(le == TN_OK && L.cfg.n_layers == 1 && L.w.nextn && L.w.nextn->eh &&
                    L.w.nextn->enorm && L.w.nextn->hnorm && L.mc.first_k_dense_replace == 1,
                "the nextn layer loads as a one-layer model with its eh_proj and norms");
    if (le == TN_OK) {
        RunState s;
        memset(&s, 0, sizeof(s));
        SpecBatchScratch sb;
        memset(&sb, 0, sizeof(sb));
        L.cfg.seq_len = 8;
        static float hin[2][MD], hout[2][MD], lg[2][MV];
        for (int i = 0; i < MD; i++) hin[0][i] = hin[1][i] = 0.1f * (float)(i % 5);
        int ok = run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK &&
                 spec_batch_scratch_alloc(&sb, &L.cfg, 2) == TN_OK;
        if (ok) {
            sw_init(&s.sw, 8, 0);
            const int toks[2] = { 1, 3 }, pos[2] = { 0, 1 };
            RunState *st[2] = { &s, &s };
            ok = nextn_rows(toks, &hin[0][0], &hout[0][0], st, pos, 2, &sb, &L.cfg, &L.w, &L.mc,
                            NULL, &lg[0][0]) == TN_OK;
            for (int i = 0; ok && i < MV; i++) ok = isfinite(lg[0][i]) && isfinite(lg[1][i]);
            ok = ok && memcmp(hin, hout, sizeof(hin)) != 0;
        }
        TEST_ASSERT(ok, "the nextn layer's rows run: finite logits, a hidden of its own");
        run_state_free_model(&s, &L.cfg, &L.mc);
        spec_batch_scratch_free(&sb);
    }
    unload(&L, h);
}

/* A DFlash draft (arch "dflash", transformer/dflash.h): DFD wide, 2 layers,
 * 2 heads of DFH and one KV head, block DFB, taps of target layers 1 and 2
 * (dflash.target_layers) of a DFT-wide target. No embedding or head: the
 * test lends it a table of its own (dflash_bind's job). */
enum { DFD = 8, DFH = 4, DFFF = 16, DFB = 4, DFT = 8, DFV = 6, DFL = 2, DFMASK = 5 };
static int g_df_ff = DFFF;   /* the next build_dflash()'s FFN width (a slow draft's is wider) */

static void meta_arch_i32_array(GGUFHeader *h, const char *suffix, const int32_t *v, int n);
static void ref_rope_neox(float *v, int hd, int pos, float theta);

static GGUFHeader *build_dflash(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "dflash");
    meta_arch_u32(h, "embedding_length", DFD);
    meta_arch_u32(h, "block_count", DFL);
    meta_arch_u32(h, "attention.head_count", 2);
    meta_arch_u32(h, "attention.head_count_kv", 1);
    meta_arch_u32(h, "attention.key_length", DFH);
    meta_arch_u32(h, "attention.value_length", DFH);
    meta_arch_u32(h, "feed_forward_length", (uint32_t)g_df_ff);
    meta_arch_u32(h, "vocab_size", DFV);
    meta_arch_u32(h, "block_size", DFB);
    meta_u32(h, "tokenizer.ggml.mask_token_id", DFMASK);
    static const int32_t taps[2] = { 1, 2 };
    meta_arch_i32_array(h, "target_layers", taps, 2);
    tensor_f32(h, "fc.weight", 2 * DFT, DFD);
    tensor_f32(h, "enc.output_norm.weight", DFD, 0);
    tensor_f32(h, "output_norm.weight", DFD, 0);
    for (int l = 0; l < DFL; l++) {
        const struct { const char *n; int a, b; } ts[] = {
            { "attn_norm.weight", DFD, 0 }, { "ffn_norm.weight", DFD, 0 },
            { "attn_q.weight", DFD, 2 * DFH }, { "attn_k.weight", DFD, DFH },
            { "attn_v.weight", DFD, DFH }, { "attn_output.weight", 2 * DFH, DFD },
            { "attn_q_norm.weight", DFH, 0 }, { "attn_k_norm.weight", DFH, 0 },
            { "ffn_gate.weight", DFD, g_df_ff }, { "ffn_up.weight", DFD, g_df_ff },
            { "ffn_down.weight", g_df_ff, DFD } };
        for (size_t i = 0; i < sizeof(ts) / sizeof(ts[0]); i++) {
            char n[64];
            snprintf(n, sizeof(n), "blk.%d.%s", l, ts[i].n);
            tensor_f32(h, n, (uint64_t)ts[i].a, (uint64_t)ts[i].b);
        }
    }
    /* Distinct values per tensor, so a swapped one shows. */
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        float *d = (float *)h->tensors[i].data;
        const uint64_t n = h->tensors[i].size_bytes / sizeof(float);
        for (uint64_t j = 0; j < n; j++)
            d[j] = 0.05f * (float)(((j + 3 * i) * 13 + i) % 17) - 0.35f +
                   (h->tensors[i].n_dims == 1 ? 1.0f : 0.0f);
    }
    return h;
}

static const float *df_t(GGUFHeader *h, const char *name) {
    GGUFTensor *t = find_mut(h, name);
    return t ? (const float *)t->data : NULL;
}

/* Per-head RMS norm (eps 1e-5) of n heads of DFH, with weight w. */
static void df_head_norm(float *v, int n, const float *w) {
    for (int k = 0; k < n; k++) ref_rmsnorm(v + k * DFH, v + k * DFH, w, DFH);
}

/* The scalar reference of a DFlash draft, from z-lab's modeling_dflash.py:
 * the context rows ctx (np rows of taps [2 * DFT], positions 0 .. np - 1)
 * through fc and its norm, then a block [anchor, mask x (DFB - 1)] at
 * positions np .. np + DFB - 1: each layer's K and V are the context rows'
 * (k_proj/v_proj of the context vector) then the block rows', every block
 * row attends to all of them (no causal mask), and the logits are those of
 * the final norm through the lent table emb. causal 1 masks within the
 * block (a plant). Returns logits [DFB - 1][DFV] of rows 1 .. DFB - 1. */
static void ref_dflash(GGUFHeader *h, const float *taps, int np, int anchor, const float *emb,
                       int causal, float *logits) {
    enum { MAXP = 16 };
    float c[MAXP][DFD], x[DFB][DFD], kc[DFL][MAXP + DFB][DFH], vc[DFL][MAXP + DFB][DFH];
    for (int p = 0; p < np; p++) {
        ref_matvec(c[p], taps + p * 2 * DFT, df_t(h, "fc.weight"), 2 * DFT, DFD);
        ref_rmsnorm(c[p], c[p], df_t(h, "enc.output_norm.weight"), DFD);
    }
    for (int j = 0; j < DFB; j++)
        memcpy(x[j], emb + (size_t)(j == 0 ? anchor : DFMASK) * DFD, sizeof(x[j]));
    char n[64];
#define DFN(s) (snprintf(n, sizeof(n), "blk.%d." s, l), df_t(h, n))
    for (int l = 0; l < DFL; l++) {
        for (int p = 0; p < np; p++) {
            ref_matvec(kc[l][p], c[p], DFN("attn_k.weight"), DFD, DFH);
            ref_matvec(vc[l][p], c[p], DFN("attn_v.weight"), DFD, DFH);
            df_head_norm(kc[l][p], 1, DFN("attn_k_norm.weight"));
            ref_rope_neox(kc[l][p], DFH, p, 10000.0f);
        }
        float xn[DFB][DFD], q[DFB][2 * DFH];
        for (int j = 0; j < DFB; j++) {
            const int p = np + j;
            ref_rmsnorm(xn[j], x[j], DFN("attn_norm.weight"), DFD);
            ref_matvec(q[j], xn[j], DFN("attn_q.weight"), DFD, 2 * DFH);
            ref_matvec(kc[l][p], xn[j], DFN("attn_k.weight"), DFD, DFH);
            ref_matvec(vc[l][p], xn[j], DFN("attn_v.weight"), DFD, DFH);
            df_head_norm(q[j], 2, DFN("attn_q_norm.weight"));
            df_head_norm(kc[l][p], 1, DFN("attn_k_norm.weight"));
            ref_rope_neox(q[j], DFH, p, 10000.0f);
            ref_rope_neox(q[j] + DFH, DFH, p, 10000.0f);
            ref_rope_neox(kc[l][p], DFH, p, 10000.0f);
        }
        for (int j = 0; j < DFB; j++) {
            const int nk = causal ? np + j + 1 : np + DFB;
            float att[2 * DFH] = { 0 }, o[DFD];
            for (int hh = 0; hh < 2; hh++) {
                float sc[MAXP + DFB], mx = -1e30f, sum = 0.0f;
                for (int t = 0; t < nk; t++) {
                    sc[t] = 0.0f;
                    for (int i = 0; i < DFH; i++) sc[t] += q[j][hh * DFH + i] * kc[l][t][i];
                    sc[t] /= sqrtf((float)DFH);
                    if (sc[t] > mx) mx = sc[t];
                }
                for (int t = 0; t < nk; t++) { sc[t] = expf(sc[t] - mx); sum += sc[t]; }
                for (int t = 0; t < nk; t++)
                    for (int i = 0; i < DFH; i++) att[hh * DFH + i] += sc[t] / sum * vc[l][t][i];
            }
            ref_matvec(o, att, DFN("attn_output.weight"), 2 * DFH, DFD);
            for (int i = 0; i < DFD; i++) xn[j][i] = x[j][i] + o[i];   /* xn: the residual now */
        }
        for (int j = 0; j < DFB; j++) {
            float f[DFD], g[DFFF], u[DFFF], d[DFD];
            ref_rmsnorm(f, xn[j], DFN("ffn_norm.weight"), DFD);
            ref_matvec(g, f, DFN("ffn_gate.weight"), DFD, DFFF);
            ref_matvec(u, f, DFN("ffn_up.weight"), DFD, DFFF);
            for (int i = 0; i < DFFF; i++) g[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
            ref_matvec(d, g, DFN("ffn_down.weight"), DFFF, DFD);
            for (int i = 0; i < DFD; i++) x[j][i] = xn[j][i] + d[i];
        }
    }
#undef DFN
    for (int j = 1; j < DFB; j++) {
        float y[DFD];
        ref_rmsnorm(y, x[j], df_t(h, "output_norm.weight"), DFD);
        for (int v = 0; v < DFV; v++) {
            float acc = 0.0f;
            for (int i = 0; i < DFD; i++) acc += bf16_round(emb[(size_t)v * DFD + i]) * y[i];
            logits[(j - 1) * DFV + v] = acc;
        }
    }
}

/* A DFlash draft loads (its taps, block, mask token and fc), injects the
 * context rows of a sequence and drafts a block whose logits are the
 * reference's (non-causal block, injected context at positions before the
 * block); two sequences' blocks in one call are each alone's; a file with
 * DFlash 2's convolution is refused. Plants this catches: a causal mask in
 * the block, a tap or fc norm dropped, the block's K/V left out. */
static void test_dflash_draft_matches_reference(void) {
    GGUFHeader *h = build_dflash();
    Loaded L;
    const TernaryError le = load(h, &L);
    const struct DflashWeights *d = L.w.dflash;
    TEST_ASSERT(le == TN_OK && d && d->n_taps == 2 && d->tap_layer[0] == 1 &&
                    d->tap_layer[1] == 2 && d->block_size == DFB && d->mask_token == DFMASK &&
                    !d->causal && d->target_dim == DFT && L.mc.attn_head_dim == DFH &&
                    L.cfg.vocab_size == DFV,
                "a DFlash draft loads its taps, block size, mask token and fc");
    if (le != TN_OK || !d) { unload(&L, h); return; }
    /* The embedding and head a target would lend (dflash_bind). */
    static float emb[DFV * DFD];
    static tn_u16 emb16[DFV * DFD];
    for (int i = 0; i < DFV * DFD; i++) {
        emb[i] = 0.03f * (float)((i * 5) % 13) - 0.2f;
        uint32_t u; memcpy(&u, &emb[i], 4);
        emb16[i] = (tn_u16)((u + ((u >> 16) & 1u) + 0x7FFFu) >> 16);
    }
    TransformerWeights tw;
    memset(&tw, 0, sizeof(tw));
    tw.embd_f32 = emb;
    tw.wcls = emb16;
    tw.wcls_scale = 1.0f;
    TransformerWeights bw;
    dflash_bind(&bw, &L.w, &tw);
    Config tc = L.cfg;
    tc.dim = DFT;
    tc.n_layers = 3;
    TEST_ASSERT(dflash_check(&L.cfg, &bw, &tc) == NULL, "dflash_check takes its target");
    tc.n_layers = 2;
    TEST_ASSERT(dflash_check(&L.cfg, &bw, &tc) != NULL,
                "a tap past the target's layers is refused");

    enum { NP = 5, NB = 2 };
    static float taps[NB][NP][2 * DFT];
    for (int b = 0; b < NB; b++)
        for (int p = 0; p < NP; p++)
            for (int i = 0; i < 2 * DFT; i++)
                taps[b][p][i] = 0.1f * (float)(((p + 2 * b) * 7 + i * 3) % 11) - 0.4f;
    RunState s[NB];
    SpecBatchScratch sb, sbb;
    memset(s, 0, sizeof(s));
    memset(&sb, 0, sizeof(sb));
    memset(&sbb, 0, sizeof(sbb));
    L.cfg.seq_len = 32;
    int ok = spec_batch_scratch_alloc(&sb, &L.cfg, NB * NP) == TN_OK &&
             spec_batch_scratch_alloc(&sbb, &L.cfg, NB * DFB) == TN_OK;
    for (int b = 0; ok && b < NB; b++) {
        ok = run_state_alloc_model(&s[b], &L.cfg, &L.mc, 32) == TN_OK;
        if (ok) sw_init(&s[b].sw, 32, 0);
    }
    static float lg[NB * (DFB - 1)][DFV], ref[NB][(DFB - 1) * DFV];
    int drafts[NB * (DFB - 1)], one[DFB - 1];
    if (ok) {
        /* Both sequences' context rows in one call. */
        int pos[NB * NP];
        RunState *st[NB * NP];
        for (int b = 0; b < NB; b++)
            for (int p = 0; p < NP; p++) { pos[b * NP + p] = p; st[b * NP + p] = &s[b]; }
        ok = dflash_inject(&taps[0][0][0], DFT, pos, st, NB * NP, &sb, &L.cfg, &bw, &L.mc,
                           NULL) == TN_OK;
    }
    const int anchor[NB] = { 2, 4 }, pos0[NB] = { NP, NP }, want[NB] = { DFB - 1, DFB - 1 };
    RunState *bst[NB] = { &s[0], &s[1] };
    if (ok)
        ok = dflash_propose(anchor, pos0, want, bst, NB, &sbb, &L.cfg, &bw, &L.mc, NULL,
                            &lg[0][0], drafts) == TN_OK;
    TEST_ASSERT(ok, "two sequences' context rows inject and their blocks draft");
    float err = 0.0f, mag = 0.0f;
    for (int b = 0; ok && b < NB; b++) {
        ref_dflash(h, &taps[b][0][0], NP, anchor[b], emb, 0, ref[b]);
        for (int i = 0; i < (DFB - 1) * DFV; i++) {
            err = fmaxf(err, fabsf((&lg[0][0])[(size_t)b * (DFB - 1) * DFV + i] - ref[b][i]));
            mag = fmaxf(mag, fabsf(ref[b][i]));
        }
    }
    TEST_ASSERT(ok && mag > 0.01f && err <= 1e-4f * (1.0f + mag),
                "the block's logits are the reference's (non-causal block over injected context)");
    if (ok) {
        float cref[(DFB - 1) * DFV], cdiff = 0.0f;
        ref_dflash(h, &taps[0][0][0], NP, anchor[0], emb, 1, cref);
        for (int i = 0; i < (DFB - 1) * DFV; i++) cdiff = fmaxf(cdiff, fabsf(cref[i] - ref[0][i]));
        TEST_ASSERT(cdiff > 10.0f * (err + 1e-6f), "a causal block would differ (the check bites)");
        /* Sequence 1 alone gives its drafts in the two-sequence call. */
        ok = dflash_propose(&anchor[1], &pos0[1], &want[1], &bst[1], 1, &sbb, &L.cfg, &bw, &L.mc,
                            NULL, &lg[0][0], one) == TN_OK;
        TEST_ASSERT(ok && memcmp(one, drafts + (DFB - 1), sizeof(one)) == 0,
                    "a sequence alone drafts what it drafts beside another");
        /* Row 3-142: sequence 1's context rows copied into the state that
         * held sequence 0's give its block sequence 1's logits, which that
         * state's own rows do not. */
        static float l1[(DFB - 1) * DFV], l0[(DFB - 1) * DFV];
        memcpy(l1, &lg[0][0], sizeof(l1));
        RunState *cst = &s[0];
        ok = ok && dflash_propose(&anchor[1], &pos0[1], &want[1], &cst, 1, &sbb, &L.cfg, &bw,
                                  &L.mc, NULL, &lg[0][0], one) == TN_OK;
        memcpy(l0, &lg[0][0], sizeof(l0));
        dflash_context_copy(cst, &s[1], NP, &L.cfg);
        ok = ok && dflash_propose(&anchor[1], &pos0[1], &want[1], &cst, 1, &sbb, &L.cfg, &bw,
                                  &L.mc, NULL, &lg[0][0], one) == TN_OK;
        TEST_ASSERT(ok && memcmp(l0, l1, sizeof(l1)) != 0 &&
                        memcmp(&lg[0][0], l1, sizeof(l1)) == 0,
                    "copied context rows give the logits of the rows they were copied from");
    }
    for (int b = 0; b < NB; b++) run_state_free_model(&s[b], &L.cfg, &L.mc);
    spec_batch_scratch_free(&sb);
    spec_batch_scratch_free(&sbb);
    unload(&L, h);

    /* The target's taps: the batched forward's tap_out holds each row's input
     * of the tapped layer, the rows' x after the layers before it. */
    {
        GGUFHeader *th = build_dflash();
        Loaded T;
        int tok = load(th, &T) == TN_OK;
        RunState ts;
        SpecBatchScratch tsb;
        memset(&ts, 0, sizeof(ts));
        memset(&tsb, 0, sizeof(tsb));
        T.cfg.seq_len = 8;
        TransformerWeights tbw;
        dflash_bind(&tbw, &T.w, &tw);
        tok = tok && run_state_alloc_model(&ts, &T.cfg, &T.mc, 8) == TN_OK &&
              spec_batch_scratch_alloc(&tsb, &T.cfg, 3) == TN_OK;
        static float tap[3][DFD], want_x[3][DFD], tl[3][DFV];
        const int tt[3] = { 1, 3, 2 }, tp3[3] = { 0, 1, 2 }, layer1 = 1;
        RunState *tst[3] = { &ts, &ts, &ts };
        if (tok) {
            sw_init(&ts.sw, 8, 0);
            tok = transformer_forward_layers(tt, NULL, tp3, tst, 3, 0, 1, 0, NULL, &T.cfg, &tbw,
                                             &tsb, &T.mc, NULL, NULL) == TN_OK;
            memcpy(want_x, tsb.x, sizeof(want_x));
            tsb.tap_layer = &layer1;
            tsb.n_taps = 1;
            tsb.tap_out = &tap[0][0];
            tok = tok && transformer_forward_layers(tt, NULL, tp3, tst, 3, 0, DFL, 1, NULL,
                                                    &T.cfg, &tbw, &tsb, &T.mc, NULL,
                                                    &tl[0][0]) == TN_OK;
            tsb.tap_out = NULL;
        }
        TEST_ASSERT(tok && memcmp(tap, want_x, sizeof(tap)) == 0,
                    "a tap of layer 1 is each row's x after layer 0");
        run_state_free_model(&ts, &T.cfg, &T.mc);
        spec_batch_scratch_free(&tsb);
        unload(&T, th);
    }

    /* DFlash 2's convolutions are another head: refused, not misread. */
    h = build_dflash();
    tensor_f32(h, "blk.0.attn_conv_proj.weight", DFD, 24);
    char msg[512];
    TEST_ASSERT(load_capture(h, &L, msg, sizeof(msg)) == TN_ERR_UNSUPPORTED,
                "a DFlash 2 draft is refused (not implemented yet)");
    unload(&L, h);
}

/* Row 3-113's device path through the batch core: a DFlash draft beside a
 * part that hands back its hidden rows (set_taps, end_taps), here the CPU
 * module's part holding every layer of a 3-layer DFT-wide llama target.
 * Each greedy request's tokens equal its tokens without drafts, the part's
 * rows reach the draft (drafts proposed and some kept: a draft with no
 * context would propose nothing), and a part without end_taps drafts
 * nothing, with the reason. Plants this catches: part_taps not asking the
 * part for taps, stage_collect not handing end_taps on (no drafts either way).
 * With slow set, the draft is always right (both heads' norms are zero, so
 * every row's argmax is token 0) and its block pass costs far more than
 * the part's step (its FFN is DFF_SLOW wide): the spec policy, which must
 * count that pass in a drafting step's time, settles at depth 0. A plant
 * of the step's time from after plan() keeps it drafting. */
enum { DFCN = 2, DFCP = 6, DFCT = 24, DFF_SLOW = 1 << 16 };

static int write_header(const GGUFHeader *h, const char *path);
static char g_dfc_text[DFCN][DFCT * 4];

static int dfc_piece(const char *piece, void *ud) {
    char *t = (char *)ud;
    size_t n = strlen(t);
    if (piece && n + strlen(piece) < sizeof(g_dfc_text[0])) strcat(t, piece);
    return 0;
}

/* Runs DFCN greedy requests of DFCT tokens on bc (spec_tokens spec, the
 * last request's last when last >= 0), each a DFCP-token prompt of ids, to
 * the end; their text into g_dfc_text. */
static int dfc_run(BatchCore *bc, int spec, int last) {
    static GenerationParams gp[DFCN];
    static BatchCoreJob jobs[DFCN];
    static atomic_int ab[DFCN];
    static int ids[DFCN][DFCP];
    for (int i = 0; i < DFCN; i++) {
        for (int p = 0; p < DFCP; p++) ids[i][p] = 1 + (3 * p + 2 * i) % (DFV - 1);
        memset(&jobs[i], 0, sizeof(jobs[i]));
        gen_params_default(&gp[i]);
        gp[i].prompt_ids = ids[i];
        gp[i].n_prompt_ids = DFCP;
        gp[i].max_tokens = DFCT;
        gp[i].ignore_eos = true;
        gp[i].sampler.temperature = 0.0f;
        gp[i].spec_tokens = i == DFCN - 1 && last >= 0 ? last : spec;
        atomic_store(&ab[i], 0);
        jobs[i].prompt = "";
        jobs[i].gp = &gp[i];
        jobs[i].abort = &ab[i];
        g_dfc_text[i][0] = '\0';
        batch_core_add(bc, &jobs[i]);
    }
    int finished = 0;
    for (int it = 0; finished < DFCN && it < 10000; it++) {
        batch_core_iterate(bc);
        for (int i = 0; i < DFCN; i++) {
            for (size_t p = 0; p < jobs[i].out_len; p += strlen(jobs[i].out + p) + 1)
                dfc_piece(jobs[i].out + p, g_dfc_text[i]);
            jobs[i].out_len = jobs[i].out_pieces = 0;
        }
        while (batch_core_take_done(bc)) finished++;
    }
    for (int i = 0; i < DFCN; i++) free(jobs[i].out);
    return finished;
}

/* The CPU module with each step's begin and end noting the draft pool's
 * dispatches (g_ov_tp): g_ov_gap counts those between a decode step's end
 * and the next step's begin, g_ov_pgap those after a step with prompt rows,
 * g_ov_in those while a step is on the part; g_ov_taps the end_taps calls,
 * g_ov_set the set_taps calls that give the part taps once the core runs
 * (g_ov_live: from the first dfc_run, after create's probe), g_ov_kept the
 * steps after which the part held taps (asked of the module itself). */
static ThreadPool *g_ov_tp;
static long long g_ov_mark = -1, g_ov_gap, g_ov_pgap, g_ov_in, g_ov_taps, g_ov_set, g_ov_kept;
static int g_ov_live;
static int g_ov_prompt;   /* the last step begun had a row that wants no logits */

static long long ov_dispatches(void) {
    long long busy, barrier, n;
    threadpool_load(g_ov_tp, &busy, &barrier, &n);
    return n;
}

static int ov_begin(DvPart *p, const DvStep *st, int *fence_fd) {
    const long long n = ov_dispatches();
    if (g_ov_mark >= 0) *(g_ov_prompt ? &g_ov_pgap : &g_ov_gap) += n - g_ov_mark;
    g_ov_mark = n;
    g_ov_prompt = 0;
    for (int r = 0; st->want && r < st->n; r++) g_ov_prompt |= !st->want[r];
    return dv_backend_cpu()->begin(p, st, fence_fd);
}

static int ov_set_taps(DvPart *p, const int *tap, int n) {
    g_ov_set += n > 0 && g_ov_live;
    return dv_backend_cpu()->set_taps(p, tap, n);
}

static const float *ov_end_taps(DvPart *p) {
    g_ov_taps++;
    return dv_backend_cpu()->end_taps(p);
}

static float *ov_end(DvPart *p) {
    g_ov_in += ov_dispatches() - g_ov_mark;
    float *out = dv_backend_cpu()->end(p);
    g_ov_kept += dv_backend_cpu()->end_taps(p) != NULL;
    g_ov_mark = ov_dispatches();
    return out;
}

/* Run 5's module: the CPU part with a draft "on the part" (row 3-134's ops): draft_ctx and
 * draft_block run dflash_inject and dflash_propose on states of its own, one a part slot, from
 * the taps of the part's last step, as a device module runs them on the device. */
static struct {
    const Config *dc;
    TransformerWeights bw;
    const MoEConfig *dmc;
    RunState st[DFCN];
    SpecBatchScratch sb, bsb;
    const float *taps;      /* the last end's taps (end_taps) */
    int wide, ctx_rows, blocks;
    int slot_rows[DFCN];    /* context rows each part slot got */
    float logits[DFCN * 16 * DFV];
    int drafts[DFCN * 16];
} g_odd;

static float *odd_end(DvPart *p) {
    float *out = dv_backend_cpu()->end(p);
    g_odd.taps = dv_backend_cpu()->end_taps(p);
    return out;
}

static int odd_ctx(DvPart *p, const int *rows, const int *pos, const int *slot, int n) {
    (void)p;
    static float t[16][2 * DFT];
    RunState *rs[16];
    if (!g_odd.taps || n > 16) return -1;
    for (int k = 0; k < n; k++) {
        memcpy(t[k], g_odd.taps + (size_t)rows[k] * g_odd.wide, (size_t)g_odd.wide * 4);
        rs[k] = &g_odd.st[slot[k]];
        if (slot[k] >= 0 && slot[k] < DFCN) g_odd.slot_rows[slot[k]]++;
    }
    g_odd.ctx_rows += n;
    return dflash_inject(&t[0][0], DFT, pos, rs, n, &g_odd.sb, g_odd.dc, &g_odd.bw, g_odd.dmc,
                         NULL) == TN_OK ? 0 : -1;
}

static int odd_block(DvPart *p, const int *anchor, const int *pos0, const int *slot,
                     const int *want, int nb, int *ids) {
    (void)p;
    RunState *rs[DFCN] = { NULL };
    const int bs = g_odd.bw.dflash->block_size;
    if (nb <= 0 || nb > DFCN) return -1;
    for (int b = 0; b < nb; b++) {
        rs[b] = &g_odd.st[slot[b]];
        run_state_kv_reserve(rs[b], g_odd.dc, pos0[b] + bs);
    }
    if (dflash_propose(anchor, pos0, want, rs, nb, &g_odd.bsb, g_odd.dc, &g_odd.bw, g_odd.dmc,
                       NULL, g_odd.logits, g_odd.drafts) != TN_OK)
        return -1;
    int o = 0;
    for (int b = 0; b < nb; b++)
        for (int j = 0; j < want[b]; j++) ids[o++] = g_odd.drafts[b * (bs - 1) + j];
    g_odd.blocks += nb;
    return o;
}

/* With every draft kept, a drafting step still loses to a depth-0 step once
 * it pays for the block pass: depth 0 has the best rate where both requests
 * drafted (2 drafting: bucket 1). */
static void dfc_check_slow(BatchCore *bc) {
    const long long prop = batch_core_spec_proposed(bc), acc = batch_core_spec_accepted(bc);
    const double *r = batch_core_spec_policy(bc, 0)->rate[1];
    int best = 0, tried = 0;
    for (int d = 1; d < DFB; d++) {
        tried += r[d] > 0;
        if (r[d] > r[best]) best = d;
    }
    printf("    a slow DFlash draft beside a CPU part: %lld drafts, %lld kept; tokens/s by depth "
           "%.0f %.0f %.0f %.0f\n", prop, acc, r[0], r[1], r[2], r[3]);
    TEST_ASSERT(prop > 0 && acc == prop, "a slow draft that is always right: every draft kept");
    TEST_ASSERT(tried > 0 && best == 0, "a slow draft beside a part: the spec policy settles at "
                                        "depth 0 (a step's time holds its block pass)");
}

/* Row 3-142: a DFlash draft on a CPU core without parts, paged as the
 * server's is, for a job a prefix-cache hit starts past its first rows.
 * A conversation's turn 1 is DFH_P prompt tokens, its turn 2 the same and
 * DFH_X more; conversations differ from their first token on. */
enum { DFH_P = 12, DFH_X = 4, DFH_T = 16 };
typedef struct {
    BatchCoreJob     job;
    GenerationParams gp;
    GenerationStats  st;
    atomic_int       ab;
    int              ids[DFH_P + DFH_X], pieces, done;
    char             text[DFCT * 4];
} DfhJob;

static void dfh_init(DfhJob *j, int conv, int turn, int max_tokens, int spec) {
    free(j->job.out);
    memset(j, 0, sizeof(*j));
    const int n = DFH_P + (turn > 1 ? DFH_X : 0);
    for (int p = 0; p < n; p++) j->ids[p] = 1 + (conv + 3 * p + (p >= DFH_P)) % (DFV - 1);
    gen_params_default(&j->gp);
    j->gp.prompt_ids = j->ids;
    j->gp.n_prompt_ids = n;
    j->gp.max_tokens = max_tokens;
    j->gp.ignore_eos = true;
    j->gp.sampler.temperature = 0.0f;
    j->gp.spec_tokens = spec;
    j->gp.stats = &j->st;
    j->job.prompt = "";
    j->job.gp = &j->gp;
    j->job.abort = &j->ab;
    j->job.use_cache = 1;
}

/* One iteration of bc: the pieces of the n jobs js, and which finished. */
static void dfh_iter(BatchCore *bc, DfhJob *const *js, int n) {
    batch_core_iterate(bc);
    for (int i = 0; i < n; i++) {
        BatchCoreJob *b = &js[i]->job;
        for (size_t p = 0; p < b->out_len; p += strlen(b->out + p) + 1, js[i]->pieces++)
            dfc_piece(b->out + p, js[i]->text);
        b->out_len = b->out_pieces = 0;
    }
    for (BatchCoreJob *d; (d = batch_core_take_done(bc)) != NULL;)
        for (int i = 0; i < n; i++) js[i]->done |= d == &js[i]->job;
}

/* Case 0: two conversations' turn 1 side by side, on slots 0 and 1, then
 * conversation 0's turn 2 alone, on its own slot, whose draft context its
 * turn 1 left. Case 1: conversation 1's turn 2 instead, which takes the
 * first idle slot, conversation 0's. Case 2: a turn 2 that starts while its
 * turn 1 (8 tokens) runs, from that job's blocks. Each turn 2 is the first
 * job its core runs alone, so the spec policy tries every depth on its
 * first steps: it must start past the hit, draft, and write the text it
 * writes without drafts. (Which drafts the toy model keeps is chance: the
 * copied rows are checked in test_dflash_draft_matches_reference.) */
static void dfc_cache_hits(LoadedModel *M, LoadedModel *Dm, Tokenizer *tok, ThreadPool *tp) {
    static const char *const what[3] = { "its own slot", "the other conversation's slot",
                                         "beside its running turn 1" };
    static DfhJob a1, b1, t2, plain;
    for (int c = 0; c < 3; c++) {
        PrefixCache pc;
        prefix_cache_init(&pc, M->state->max_seq_len);
        BatchCoreOptions o;
        memset(&o, 0, sizeof(o));
        o.n_slots = 2; o.max_batch_rows = 16; o.groups = 1; o.kv_block_size = 4;
        o.spec_tokens = DFB - 1;
        o.draft_cfg = &Dm->config; o.draft_w = &Dm->weights; o.draft_mc = &Dm->moe_config;
        BatchCore *bc = batch_core_create(&M->config, &M->weights, M->state, &pc, NULL,
                                          &M->moe_config, tok, tp, &o);
        TEST_ASSERT(bc != NULL, "a paged CPU batch core with a DFlash draft");
        if (!bc) { prefix_cache_free(&pc); continue; }
        DfhJob *js[3] = { &a1, &b1, &t2 };
        dfh_init(&a1, 0, 1, c < 2 ? DFH_T : 8, DFB - 1);
        dfh_init(&b1, 1, 1, DFH_T, DFB - 1);
        dfh_init(&t2, c == 1, 2, DFH_T, DFB - 1);
        batch_core_add(bc, &a1.job);
        if (c < 2) {
            batch_core_add(bc, &b1.job);
            for (int it = 0; !(a1.done && b1.done) && it < 10000; it++) dfh_iter(bc, js, 2);
        } else {
            b1.done = 1;
            for (int it = 0; a1.pieces == 0 && it < 10000; it++) dfh_iter(bc, js, 1);
            batch_core_add(bc, &t2.job);
            for (int it = 0; t2.pieces == 0 && it < 10000; it++) dfh_iter(bc, js, 3);
            TEST_ASSERT(!a1.done, "turn 1 still runs when turn 2 starts");
            for (int it = 0; !a1.done && it < 10000; it++) dfh_iter(bc, js, 3);
        }
        const long long p0 = batch_core_spec_proposed(bc), a0 = batch_core_spec_accepted(bc);
        if (c < 2) batch_core_add(bc, &t2.job);
        for (int it = 0; !t2.done && it < 10000; it++) dfh_iter(bc, js, 3);
        const long long prop = batch_core_spec_proposed(bc) - p0;
        const long long acc = batch_core_spec_accepted(bc) - a0;
        dfh_init(&plain, c == 1, 2, DFH_T, 0);
        plain.job.use_cache = 0;
        DfhJob *pj[1] = { &plain };
        batch_core_add(bc, &plain.job);
        for (int it = 0; !plain.done && it < 10000; it++) dfh_iter(bc, pj, 1);
        printf("    DFlash after a cache hit, on %s: %d cached, %lld drafts, %lld kept\n", what[c],
               t2.st.cached_tokens, prop, acc);
        TEST_ASSERT(a1.done && b1.done && t2.done && plain.done, "every request finishes");
        TEST_ASSERT(t2.st.cached_tokens >= DFH_P - 4, "turn 2 starts past a prefix-cache hit");
        TEST_ASSERT(prop > 0 && acc <= prop, "turn 2 drafts after the hit");
        TEST_ASSERT(strcmp(t2.text, plain.text) == 0, "turn 2 writes its text without drafts");
        batch_core_destroy(bc);
        prefix_cache_free(&pc);
    }
    DfhJob *all[4] = { &a1, &b1, &t2, &plain };
    for (int i = 0; i < 4; i++) {
        free(all[i]->job.out);
        all[i]->job.out = NULL;
    }
}

/* A DFlash draft on the CPU, one slot, a fresh core a run. Two prompts share DFRC_P tokens
 * (whole blocks, so the block cache keeps them). A job that does not draft (a request without
 * "speculative", or a warm-up) runs the first, then a drafting job the second: the first left
 * the draft's context of the shared tokens, so the second reuses them from the cache and
 * drafts, and writes the text it writes without the draft. */
enum { DFRC_P = 16, DFRC_T = 24 };

static int dfrc_job(BatchCore *bc, const int *ids, int n, int spec, char *text,
                    GenerationStats *st) {
    static GenerationParams gp;
    static BatchCoreJob job;
    static atomic_int ab;
    memset(&job, 0, sizeof(job));
    memset(st, 0, sizeof(*st));
    gen_params_default(&gp);
    gp.prompt_ids = ids;
    gp.n_prompt_ids = n;
    gp.max_tokens = DFRC_T;
    gp.ignore_eos = true;
    gp.sampler.temperature = 0.0f;
    gp.spec_tokens = spec;
    gp.stats = st;
    atomic_store(&ab, 0);
    job.prompt = "";
    job.gp = &gp;
    job.abort = &ab;
    job.use_cache = 1;
    text[0] = '\0';
    batch_core_add(bc, &job);
    int done = 0;
    for (int it = 0; it < 4000 && !done; it++) {
        batch_core_iterate(bc);
        for (size_t q = 0; q < job.out_len; q += strlen(job.out + q) + 1)
            dfc_piece(job.out + q, text);
        job.out_len = job.out_pieces = 0;
        done = batch_core_take_done(bc) != NULL;
    }
    free(job.out);
    return done;
}

static void dflash_after_plain(LoadedModel *M, LoadedModel *Dm, Tokenizer *tok, ThreadPool *tp) {
    enum { N = DFRC_P + 2 };
    static int ids[2][N];
    for (int q = 0; q < N; q++) ids[0][q] = ids[1][q] = 1 + (3 * q + 1) % (DFV - 1);
    ids[0][DFRC_P] = 1;
    ids[1][DFRC_P] = 2;
    static char text[2][DFCT * 4], scratch[DFCT * 4];
    int cached = 0, ok = 1;
    long long prop = 0;
    /* k 0: a core without the draft (the text to match); k 1: the second job drafts. */
    for (int k = 0; k < 2 && ok; k++) {
        static PrefixCache pc;
        prefix_cache_init(&pc, M->state->max_seq_len);
        BatchCoreOptions o;
        memset(&o, 0, sizeof(o));
        o.n_slots = 1; o.max_batch_rows = 16; o.groups = 1;
        o.spec_tokens = k ? DFB - 1 : 0;
        if (k) {
            o.draft_cfg = &Dm->config;
            o.draft_w = &Dm->weights;
            o.draft_mc = &Dm->moe_config;
        }
        BatchCore *bc = batch_core_create(&M->config, &M->weights, M->state, &pc, NULL,
                                          &M->moe_config, tok, tp, &o);
        GenerationStats st;
        ok = bc && dfrc_job(bc, ids[0], N, 0, scratch, &st);
        const long long p0 = ok ? batch_core_spec_proposed(bc) : 0;
        ok = ok && dfrc_job(bc, ids[1], N, o.spec_tokens, text[k], &st);
        cached = st.cached_tokens;
        prop = ok ? batch_core_spec_proposed(bc) - p0 : 0;
        if (bc) batch_core_destroy(bc);
        prefix_cache_free(&pc);
    }
    TEST_ASSERT(ok, "both cores' jobs finish");
    printf("    DFlash, a drafting job after a job that did not draft: %d cached, %lld drafts\n",
           cached, prop);
    TEST_ASSERT(ok && cached >= DFRC_P && prop > 0,
                "a drafting job after a job that did not draft reuses their shared prefix and "
                "drafts");
    TEST_ASSERT(ok && strcmp(text[1], text[0]) == 0,
                "and writes the text it writes without the draft");
}

static void dflash_beside_a_part(int slow) {
    /* The target: build_llama's shape at DFT wide, 3 layers (the draft taps
     * layers 1 and 2), an F32 file loaded as a server loads it. */
    D = DFT;
    GGUFHeader *th = build_llama("llama", 0);
    ((GGUFMeta *)gguf_meta_find(th, "llama.block_count"))->val.u32 = 3;
    static const char *const per[] = { "attn_norm.weight", "ffn_norm.weight", "attn_q.weight",
                                       "attn_k.weight", "attn_v.weight", "attn_output.weight",
                                       "ffn_gate.weight", "ffn_up.weight", "ffn_down.weight" };
    const int dims[9][2] = { { DFT, 0 }, { DFT, 0 }, { DFT, DFT }, { DFT, DFT / H * KVH },
                             { DFT, DFT / H * KVH }, { DFT, DFT }, { DFT, FF }, { DFT, FF },
                             { FF, DFT } };
    for (int l = 1; l < 3; l++)
        for (int i = 0; i < 9; i++) {
            char n[64];
            snprintf(n, sizeof(n), "blk.%d.%s", l, per[i]);
            tensor_f32(th, n, (uint64_t)dims[i][0], (uint64_t)dims[i][1]);
        }
    /* Distinct weights per layer, so the taps differ from layer to layer. */
    for (uint64_t i = 0; i < th->n_tensors; i++) {
        float *d = (float *)th->tensors[i].data;
        const uint64_t n = th->tensors[i].size_bytes / sizeof(float);
        for (uint64_t j = 0; j < n; j++)
            d[j] = 0.06f * (float)(((j + 5 * i) * 11 + i) % 13) - 0.33f +
                   (th->tensors[i].n_dims == 1 ? 1.0f : 0.0f);
    }
    g_df_ff = slow ? DFF_SLOW : DFFF;
    GGUFHeader *dh = build_dflash();
    g_df_ff = DFFF;
    if (slow) {
        GGUFTensor *tn = find_mut(th, "output_norm.weight");
        GGUFTensor *dn = find_mut(dh, "output_norm.weight");
        memset((float *)tn->data, 0, tn->size_bytes);
        memset((float *)dn->data, 0, dn->size_bytes);
    }
    const char *tpath = tn_test_tmp("dflash_target.gguf");
    const char *dpath = tn_test_tmp("dflash_draft.gguf");
    const int written = write_header(th, tpath) == 0 && write_header(dh, dpath) == 0;
    free_bufs();
    free(th);
    free(dh);
    D = 8;
    static LoadedModel M, Dm;
    memset(&M, 0, sizeof(M));
    memset(&Dm, 0, sizeof(Dm));
    ThreadPool *tp = threadpool_create(2);
    const int loaded = written && load_gguf_model(&M, tpath, false, 64, tp, false) == TN_OK &&
                       load_gguf_model(&Dm, dpath, false, 64, tp, false) == TN_OK;
    TEST_ASSERT(loaded && Dm.weights.dflash, "a 3-layer target and its DFlash draft load");
    const DvBackendOps *cpu = dv_backend_cpu();
    cpu_backend_set_pool(tp);
    char err[256] = "";
    DvDevice *dev = loaded ? cpu->open(0, err, sizeof(err)) : NULL;
    DvPartSpec spec = { 0, 3, DFCN, 64, 16, NULL, NULL, DV_ATTN_HEAD, NULL, 0, 0 };
    DvPart *part = dev ? cpu->part_create(dev, &M.config, &M.weights, &spec, err, sizeof(err))
                       : NULL;
    TEST_ASSERT(part != NULL, "the target as one CPU part");
    /* The part's taps of a prompt step are the batched forward's (layer 1's
     * and layer 2's inputs), in the order asked. */
    if (part) {
        const int tap[2] = { 2, 1 }, layer[2] = { 2, 1 };
        int t[DFCP], ps[DFCP], sl[DFCP];
        for (int i = 0; i < DFCP; i++) { t[i] = 1 + i % (DFV - 1); ps[i] = i; sl[i] = 0; }
        DvStep st = { DFCP, t, NULL, ps, sl, NULL, NULL, NULL, NULL, NULL };
        int fd = -1;
        int tok_ok = cpu->set_taps(part, tap, 2) == 0 && cpu->begin(part, &st, &fd) == 0 &&
                     cpu->end(part) != NULL;
        const float *got = tok_ok ? cpu->end_taps(part) : NULL;
        static float want[DFCP][2 * DFT];
        RunState s;
        SpecBatchScratch sb;
        memset(&s, 0, sizeof(s));
        memset(&sb, 0, sizeof(sb));
        RunState *rs[DFCP];
        for (int i = 0; i < DFCP; i++) rs[i] = &s;
        tok_ok = got && run_state_alloc_model(&s, &M.config, &M.moe_config, 64) == TN_OK &&
                 spec_batch_scratch_alloc(&sb, &M.config, DFCP) == TN_OK;
        if (tok_ok) {
            sw_init(&s.sw, 64, 0);
            sb.tap_layer = layer;
            sb.n_taps = 2;
            sb.tap_out = &want[0][0];
            tok_ok = transformer_forward_layers(t, NULL, ps, rs, DFCP, 0, 3, 0, NULL, &M.config,
                                                &M.weights, &sb, &M.moe_config, tp,
                                                NULL) == TN_OK;
            sb.tap_out = NULL;
        }
        TEST_ASSERT(tok_ok && memcmp(got, want, sizeof(want)) == 0,
                    "a CPU part's taps are the forward's inputs of the layers asked for");
        run_state_free_model(&s, &M.config, &M.moe_config);
        spec_batch_scratch_free(&sb);
        (void)cpu->set_taps(part, NULL, 0);
    }
    static Tokenizer tok;   /* the prompts are ids; one letter a token, so the text shows them */
    static char *letters[DFV] = { "a", "b", "c", "d", "e", "f" };
    memset(&tok, 0, sizeof(tok));
    tok.vocab = letters;
    tok.vocab_size = DFV;
    tok.bos_token_id = tok.eos_token_id = -1;
    static char plain[DFCN][DFCT * 4];
    DvBackendOps no_taps = *cpu, noted = *cpu, on_part = *cpu;
    no_taps.end_taps = NULL;
    on_part.end = odd_end;
    on_part.draft_ctx = odd_ctx;
    on_part.draft_block = odd_block;
    noted.begin = ov_begin;
    noted.end = ov_end;
    noted.end_taps = ov_end_taps;
    noted.set_taps = ov_set_taps;
    g_ov_tp = threadpool_create(2);
    for (int run = slow; part && run < (slow ? 2 : 6); run++) {
        /* Run 0 without drafts, 1 with the draft, 2 with the draft on a part
         * whose module lacks end_taps; slow: run 1 only. Runs 3 and 4: the
         * draft on a pool of its own beside a part that notes its
         * dispatches and its end_taps calls. Run 3's requests may draft
         * but the core proposes nothing (spec_tokens 0): the draft's
         * context pass of a decode step's rows runs while the next step is
         * on the part, and a prompt step's before the next step begins (it
         * would weigh on a decode step the policy learns from). Run 4's
         * requests do not draft (a request beside a GPU part that did not
         * ask): the draft costs nothing, no taps read and no
         * pass. Run 5: the draft on the part (draft_on_part: the module's
         * draft_ctx and draft_block, here the CPU's passes from the part's
         * taps): the text without drafts, and drafts kept; one request does
         * not draft and its slot gets no context rows (row 3-139). */
        static PrefixCache pc;
        prefix_cache_init(&pc, M.state->max_seq_len);
        const DvBackendOps *ops[1] = { run == 2 ? &no_taps : run == 5 ? &on_part
                                       : run >= 3 ? &noted : cpu };
        DvPart *const parts[1] = { part };
        BatchCoreOptions o;
        memset(&o, 0, sizeof(o));
        o.n_slots = DFCN; o.max_batch_rows = 16; o.groups = 1;
        o.ops = ops; o.part = parts; o.n_parts = 1;
        o.spec_tokens = run == 3 ? 0 : run ? DFB - 1 : 0;
        if (run) { o.draft_cfg = &Dm.config; o.draft_w = &Dm.weights; o.draft_mc = &Dm.moe_config; }
        if (run == 3 || run == 4) o.draft_tp = g_ov_tp;
        o.draft_on_part = run == 5;
        if (run == 5) {
            memset(&g_odd, 0, sizeof(g_odd));
            g_odd.dc = &Dm.config;
            g_odd.dmc = &Dm.moe_config;
            dflash_bind(&g_odd.bw, &Dm.weights, &M.weights);
            g_odd.wide = Dm.weights.dflash->n_taps * DFT;
            for (int i = 0; i < DFCN; i++) {
                (void)run_state_alloc_model(&g_odd.st[i], &Dm.config, &Dm.moe_config, 64);
                sw_init(&g_odd.st[i].sw, 64, 0);
            }
            (void)spec_batch_scratch_alloc(&g_odd.sb, &Dm.config, 16);
            (void)spec_batch_scratch_alloc(&g_odd.bsb, &Dm.config,
                                           DFCN * Dm.weights.dflash->block_size);
        }
        g_ov_live = 0;
        BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, &pc, NULL,
                                          &M.moe_config, &tok, tp, &o);
        TEST_ASSERT(bc != NULL, "a batch core over the part");
        if (!bc) { prefix_cache_free(&pc); continue; }
        g_ov_mark = -1;
        g_ov_gap = g_ov_pgap = g_ov_in = g_ov_taps = g_ov_set = g_ov_kept = 0;
        g_ov_live = 1;
        g_ov_prompt = 0;
        const int fin = dfc_run(bc, run == 4 ? 0 : run ? DFB - 1 : 0, run == 5 ? 0 : -1);
        const long long prop = batch_core_spec_proposed(bc), acc = batch_core_spec_accepted(bc);
        const char *why = batch_core_spec_note(bc);
        int same = 1;
        for (int i = 0; i < DFCN; i++) {
            if (run == 0) memcpy(plain[i], g_dfc_text[i], sizeof(plain[i]));
            else same &= strcmp(plain[i], g_dfc_text[i]) == 0;
        }
        if (run && !slow) printf("    DFlash beside a CPU part%s: %lld drafts, %lld kept\n",
                        run == 2 ? " without end_taps" : "", prop, acc);
        TEST_ASSERT_EQ(fin, DFCN, "every request finishes");
        if (slow) dfc_check_slow(bc);
        else if (run == 1) {
            TEST_ASSERT(same, "DFlash beside a part: the text without drafts");
            TEST_ASSERT(!why && acc > 0 && acc <= prop,
                        "DFlash beside a part: the part's taps reach the draft (drafts kept)");
        }
        if (run == 2)
            TEST_ASSERT(same && prop == 0 && why && strstr(why, "does not hand back"),
                        "a part without end_taps: no drafts, the reason, the same text");
        if (run == 3) {
            printf("    the draft's context pass: %lld dispatches during steps, %lld after a "
                   "decode step, %lld after a prompt step\n", g_ov_in, g_ov_gap, g_ov_pgap);
            TEST_ASSERT(same && g_ov_in > 0 && g_ov_gap == 0,
                        "a decode step's context pass runs while the next step is on the part");
            TEST_ASSERT(g_ov_pgap > 0, "a prompt step's context pass runs before the next step");
            TEST_ASSERT(g_ov_set == 1, "the part gets the draft's taps once, at the first step");
        }
        if (run == 5) {
            /* One request of DFCN does not draft: one slot gets no context rows. */
            int empty = 0;
            for (int i = 0; i < DFCN; i++) empty += g_odd.slot_rows[i] == 0;
            printf("    the draft on the part: %lld drafts, %lld kept; %d context rows, %d slot(s) "
                   "without any, %d blocks through its ops\n", prop, acc, g_odd.ctx_rows, empty,
                   g_odd.blocks);
            TEST_ASSERT(same && !why && acc > 0 && acc <= prop && g_odd.blocks > 0 &&
                            g_odd.ctx_rows > 0,
                        "the draft on the part: the text without drafts, drafts kept through "
                        "its ops");
            TEST_ASSERT(empty == 1,
                        "the draft on the part: no context rows for a request that does not "
                        "draft");
            for (int i = 0; i < DFCN; i++)
                run_state_free_model(&g_odd.st[i], &Dm.config, &Dm.moe_config);
            spec_batch_scratch_free(&g_odd.sb);
            spec_batch_scratch_free(&g_odd.bsb);
        }
        if (run == 4) {
            printf("    requests that do not draft: %lld taps set, %lld steps kept taps, %lld "
                   "end_taps, %lld draft dispatches\n", g_ov_set, g_ov_kept, g_ov_taps,
                   g_ov_in + g_ov_gap + g_ov_pgap);
            TEST_ASSERT(same && prop == 0 && g_ov_taps == 0 && g_ov_in + g_ov_gap + g_ov_pgap == 0,
                        "requests that do not draft: the draft reads no taps and runs no pass");
            TEST_ASSERT(g_ov_set == 0 && g_ov_kept == 0,
                        "requests that do not draft: the part records no taps");
        }
        batch_core_destroy(bc);
        prefix_cache_free(&pc);
    }
    if (loaded && !slow) dfc_cache_hits(&M, &Dm, &tok, tp);
    if (loaded && !slow) dflash_after_plain(&M, &Dm, &tok, tp);
    if (part) cpu->part_free(part);
    if (dev) cpu->close(dev);
    cpu_backend_set_pool(NULL);
    threadpool_destroy(g_ov_tp);
    g_ov_tp = NULL;
    if (Dm.state) loaded_model_free(&Dm);
    if (M.state) loaded_model_free(&M);
    threadpool_destroy(tp);
    unlink(tpath);
    unlink(dpath);
}

static void test_dflash_beside_a_part(void) { dflash_beside_a_part(0); }
static void test_dflash_slow_draft_beside_a_part(void) { dflash_beside_a_part(1); }

static void test_deepseek3_split_mla_matches_reference(void) {
    GGUFHeader *h = build_ds3_split();
    float ref[MV];
    ref_ds3_forward(h, 3, ref);
    float maxr = 0.0f;
    for (int v = 0; v < MV; v++) if (fabsf(ref[v]) > maxr) maxr = fabsf(ref[v]);
    Loaded L;
    int loaded = load(h, &L) == TN_OK;
    TEST_ASSERT(loaded && L.mc.mla_absorbed && L.mc.q_lora_rank == MQL && L.mc.v_head_dim == MVD &&
                    L.mc.qk_nope_head_dim == MNO,
                "split MLA layout with a query LoRA loads (key/value_length_mla read)");
    TEST_ASSERT(weights_gguf_last_unused_count() == 0, "every split-layout tensor is used");
    if (!loaded) { unload(&L, h); return; }
    RunState s, sm;
    TEST_ASSERT(run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK &&
                    run_state_alloc_model(&sm, &L.cfg, &L.mc, 8) == TN_OK,
                "absorbed MLA state");
    TEST_ASSERT(s.mla_kv_cache && !s.key_cache && !s.k_rope_cache,
                "the absorbed state holds the latent cache only");
    sw_init(&s.sw, 8, 0);
    sw_init(&sm.sw, 8, 0);
    float *lg = NULL;
    for (int pos = 0; pos < 3; pos++)
        lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
    float d1 = 0.0f;
    for (int v = 0; v < MV; v++) if (!(fabsf(lg[v] - ref[v]) <= d1)) d1 = fabsf(lg[v] - ref[v]);
    ThreadPool *tp = threadpool_create(2);
    SpecBatchScratch sb;
    float got[3][MV];
    const int toks[3] = { 1, 2, 3 }, pos3[3] = { 0, 1, 2 };
    RunState *st[3] = { &sm, &sm, &sm };
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &L.cfg, 3) == TN_OK &&
                    transformer_forward_multi(toks, pos3, st, 3, &L.cfg, &L.w, &sb, &L.mc, tp,
                                              (float *)got) == TN_OK,
                "3-row absorbed MLA step");
    float d3 = 0.0f;
    for (int v = 0; v < MV; v++)
        if (!(fabsf(got[2][v] - ref[v]) <= d3)) d3 = fabsf(got[2][v] - ref[v]);
    printf("  absorbed MLA vs reference: one row %.3g, 3 rows %.3g, of %.3g\n", (double)d1,
           (double)d3, (double)maxr);
    TEST_ASSERT(maxr > 0.0f && d1 < 1e-4f * maxr + 1e-6f, "token by token matches the reference");
    TEST_ASSERT(d3 < 1e-4f * maxr + 1e-6f, "a 3-row step on a pool matches the reference");
    /* ROADMAP 3.3: the latent rows in the batch core's block pool (2-position
     * blocks, out of order) give the contiguous cache's bits. */
    KvPool pool;
    KvPoolSpec ps = { 0, 4, 2, KV_TYPE_F32, NULL, 0 };
    KvPoolShape shape = { 0, 0, 0, 0 };
    kv_pool_shape_for(&L.cfg, &L.mc, &ps, &shape);
    static const int tab[4] = { 3, 0, 2, 1 };
    RunState sp;
    memset(&sp, 0, sizeof(sp));
    TEST_ASSERT(kv_pool_create_shaped(&pool, &L.cfg, &ps, &shape) == TN_OK && !pool.v &&
                    run_state_alloc_ex(&sp, &L.cfg, 8, true) == TN_OK &&
                    mla_run_state_alloc_ex(&sp, &L.cfg, &L.mc, 8, 0) == TN_OK && !sp.mla_kv_cache,
                "absorbed MLA state on a K-only block pool");
    TEST_ASSERT(kv_pool_bytes_per_pos(&pool) == (size_t)kv_strategy_bytes_per_token(&L.cfg, &L.mc),
                "the KV budget counts the pool's bytes per position");
    kv_pool_attach(&pool, &sp, tab);
    sw_init(&sp.sw, 8, 0);
    float gp[3][MV];
    TEST_ASSERT(transformer_forward_multi(toks, pos3, (RunState *[3]){ &sp, &sp, &sp }, 3, &L.cfg,
                                          &L.w, &sb, &L.mc, tp, (float *)gp) == TN_OK &&
                    memcmp(gp, got, sizeof(gp)) == 0,
                "paged: a 3-row step gives the contiguous cache's bits");
    memcpy(gp[0], transformer_forward(4, 3, &L.cfg, &L.w, &sp, &L.mc, NULL), sizeof(gp[0]));
    memcpy(gp[1], transformer_forward(4, 3, &L.cfg, &L.w, &sm, &L.mc, NULL), sizeof(gp[1]));
    TEST_ASSERT(memcmp(gp[0], gp[1], sizeof(gp[0])) == 0,
                "paged: the next token, crossing a block, gives the same bits");
    run_state_free_model(&sp, &L.cfg, &L.mc);
    kv_pool_free(&pool);
    spec_batch_scratch_free(&sb);
    threadpool_destroy(tp);
    run_state_free_model(&s, &L.cfg, &L.mc);
    run_state_free_model(&sm, &L.cfg, &L.mc);
    unload(&L, h);
}

/* The legacy layout of build_ds3_split()'s weights: k_b and v_b fused into
 * one attn_kv_b [lora, heads x (nope + v)] per layer as files written before
 * llama.cpp's converter split it (conversion/deepseek.py views kv_b as
 * [heads, nope + v, lora] and takes k_b^T, v_b from dim 1), no _mla keys,
 * key_length / value_length the per-head widths. type: F32, or BF16 (the
 * values made exact in BF16 in both headers first). */
static GGUFHeader *ds3_to_legacy(GGUFHeader *s, int type) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    memcpy(h, s, sizeof(*h));
    h->n_tensors = 0;
    for (uint64_t i = 0; i < s->n_tensors; i++)
        if (!strstr(s->tensors[i].name, "attn_k_b") && !strstr(s->tensors[i].name, "attn_v_b"))
            h->tensors[h->n_tensors++] = s->tensors[i];
    h->n_meta = 0;
    for (uint64_t i = 0; i < s->n_meta; i++)
        if (!strstr(s->meta[i].key, "_mla")) h->meta[h->n_meta++] = s->meta[i];
    set_meta(h, "attention.key_length", MNO + MRO);
    set_meta(h, "attention.value_length", MVD);
    for (int l = 0; l < MDS3_LAYERS; l++) {
        char n[64];
        snprintf(n, sizeof(n), "blk.%d.attn_kv_b.weight", l);
        tensor_f32(h, n, MLR, MH * (MNO + MVD));
        float *kv = (float *)find_mut(h, n)->data;
        snprintf(n, sizeof(n), "blk.%d.attn_k_b.weight", l);
        float *k_b = (float *)find_mut(s, n)->data;
        snprintf(n, sizeof(n), "blk.%d.attn_v_b.weight", l);
        float *v_b = (float *)find_mut(s, n)->data;
        for (int hh = 0; hh < MH; hh++) {
            float *head = kv + (size_t)hh * (MNO + MVD) * MLR;
            for (int d = 0; d < MNO; d++)
                for (int r = 0; r < MLR; r++)
                    head[d * MLR + r] = k_b[((size_t)hh * MLR + r) * MNO + d];
            memcpy(head + MNO * MLR, v_b + (size_t)hh * MVD * MLR, sizeof(float) * MVD * MLR);
        }
        snprintf(n, sizeof(n), "blk.%d.attn_kv_b.weight", l);
        if (type != GGUF_TYPE_BF16) continue;
        for (int i = 0; i < MH * (MNO + MVD) * MLR; i++) kv[i] = bf16_round(kv[i]);
        to_bf16_exact(h, n);
        /* The split header's k_b and v_b take the values the legacy file holds. */
        for (int hh = 0; hh < MH; hh++) {
            float *head = kv + (size_t)hh * (MNO + MVD) * MLR;
            for (int d = 0; d < MNO; d++)
                for (int r = 0; r < MLR; r++)
                    k_b[((size_t)hh * MLR + r) * MNO + d] = head[d * MLR + r];
            memcpy(v_b + (size_t)hh * MVD * MLR, head + MNO * MLR, sizeof(float) * MVD * MLR);
        }
    }
    return h;
}

/* A legacy attn_kv_b (with a query LoRA, as unsloth's DeepSeek-V3-0324
 * files) loads absorbed, split per head at load as llama.cpp's converter
 * splits it: F32 and BF16 give the split layout's logits on the same values,
 * with k_b and v_b in the file's type. A head's key and value rows swapped,
 * or k_b not transposed, change the logits. */
static void test_deepseek2_legacy_kv_b_split(void) {
    static const int types[2] = { GGUF_TYPE_F32, GGUF_TYPE_BF16 };
    static const int wtypes[2] = { WEIGHT_TYPE_F32, WEIGHT_TYPE_BF16 };
    for (int ti = 0; ti < 2; ti++) {
        GGUFHeader *s = build_ds3_split();
        GGUFHeader *h = ds3_to_legacy(s, types[ti]);
        float ref[MV], maxr = 0.0f, d = INFINITY;
        ref_ds3_forward(s, 3, ref);
        for (int v = 0; v < MV; v++) if (fabsf(ref[v]) > maxr) maxr = fabsf(ref[v]);
        Loaded L;
        const int loaded = load(h, &L) == TN_OK;
        TEST_ASSERT(loaded && L.mc.mla_absorbed && L.mc.q_lora_rank == MQL &&
                        L.mc.qk_nope_head_dim == MNO && L.mc.v_head_dim == MVD &&
                        L.w.mla_wk_b_type[1] == wtypes[ti] && L.w.mla_wv_b_type[1] == wtypes[ti],
                    "legacy attn_kv_b with a query LoRA loads absorbed, k_b/v_b in its type");
        TEST_ASSERT(weights_gguf_last_unused_count() == 0, "every legacy-layout tensor is used");
        RunState st;
        if (loaded && run_state_alloc_model(&st, &L.cfg, &L.mc, 8) == TN_OK) {
            sw_init(&st.sw, 8, 0);
            float *lg = NULL;
            for (int pos = 0; pos < 3; pos++)
                lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &st, &L.mc, NULL);
            d = 0.0f;
            for (int v = 0; lg && v < MV; v++)
                if (!(fabsf(lg[v] - ref[v]) <= d)) d = fabsf(lg[v] - ref[v]);
            run_state_free_model(&st, &L.cfg, &L.mc);
        }
        printf("  legacy kv_b split (%s) vs split reference: %.3g of %.3g\n",
               gguf_type_name((GGUFType)types[ti]), (double)d, (double)maxr);
        TEST_ASSERT(maxr > 0.0f && d < 1e-4f * maxr + 1e-6f,
                    "the split legacy attn_kv_b gives the split layout's logits");
        unload(&L, h);
        free(s);
    }
}

static void to_q8_0(GGUFHeader *h, const char *name);

/* A quantized legacy attn_kv_b with a query LoRA (Q8_0 here; unsloth's
 * DeepSeek-V3-0324 files hold Q4_K and others): v_b is the file's value
 * rows, byte for byte, head by head; k_b is llama.cpp's k_b =
 * kv_b.view(heads, nope + v, lora)[:, :nope, :]^T as F16, the file's values
 * to F16 rounding. build_ds2_shexp's attn_q becomes a LoRA of width 64. */
static void test_deepseek2_legacy_kv_b_split_q8_0(void) {
    enum { LR = 64, NO = 96, VD = 128, NH = 2, QL = 64 };
    float *wg, *wu, *wd;
    GGUFHeader *h = build_ds2_shexp(&wg, &wu, &wd);
    GGUFTensor *qt = find_mut(h, "blk.0.attn_q.weight");
    TEST_ASSERT(qt != NULL, "legacy kv_b: the fixture has blk.0.attn_q.weight");
    if (!qt) return;
    snprintf(qt->name, sizeof(qt->name), "%s", "blk.0.attn_q_b.weight");
    qt->dims[0] = QL;   /* [QL, 2 x 128]: the tensor's first values */
    qt->size_bytes = (size_t)QL * 2 * 128 * sizeof(float);
    tensor_f32(h, "blk.0.attn_q_a.weight", 256, QL);
    tensor_f32(h, "blk.0.attn_q_a_norm.weight", QL, 0);
    meta_arch_u32(h, "attention.q_lora_rank", QL);
    const float *kv = (const float *)find_mut(h, "blk.0.attn_kv_b.weight")->data;
    to_q8_0(h, "blk.0.attn_kv_b.weight");   /* kv now holds the values the Q8_0 rows decode to */
    /* The loader drops the tensor's pages once split (release_converted):
     * compare with a copy. */
    const GGUFTensor *kt = find_mut(h, "blk.0.attn_kv_b.weight");
    uint8_t *q = (uint8_t *)malloc(kt->size_bytes);
    g_bufs[g_nbufs++] = q;
    memcpy(q, kt->data, kt->size_bytes);
    Loaded L;
    const int loaded = load(h, &L) == TN_OK;
    const int split = loaded && L.mc.mla_absorbed && L.w.mla_wk_b_type[0] == WEIGHT_TYPE_F16 &&
                      L.w.mla_wv_b_type[0] == WEIGHT_TYPE_Q8_0;
    TEST_ASSERT(split, "a Q8_0 legacy attn_kv_b splits into an F16 k_b and a Q8_0 v_b");
    if (!split) { unload(&L, h); return; }
    const size_t rb = LR / 32 * 34;
    int v_same = 1;
    for (int hh = 0; hh < NH; hh++)
        v_same &= memcmp((const uint8_t *)L.w.mla_wv_b[0] + (size_t)hh * VD * rb,
                         q + ((size_t)hh * (NO + VD) + NO) * rb, (size_t)VD * rb) == 0;
    TEST_ASSERT(v_same, "v_b holds the file's value rows of each head");
    float row[NO], worst = 0.0f, scale = 0.0f;
    for (int hh = 0; hh < NH; hh++)
        for (int r = 0; r < LR; r++) {
            gguf_dequant(row, (const uint16_t *)L.w.mla_wk_b[0] + ((size_t)hh * LR + r) * NO,
                         GGUF_TYPE_F16, NO);
            for (int d = 0; d < NO; d++) {
                const float want = kv[((size_t)hh * (NO + VD) + d) * LR + r];
                if (!(fabsf(row[d] - want) <= worst)) worst = fabsf(row[d] - want);
                if (fabsf(want) > scale) scale = fabsf(want);
            }
        }
    printf("  F16 k_b vs the transposed key rows: max |diff| %.3g of %.3g\n", (double)worst,
           (double)scale);
    TEST_ASSERT(scale > 0.0f && worst <= scale / 1024.0f,
                "k_b is the transposed key rows of each head, within F16 rounding");
    unload(&L, h);
}

/* ── Llama 4 (2026-11-29) ────────────────────────────────────────────────
 * Two layers in miniature (dim 32, 2 heads of 16 over 1 KV head, F32): layer
 * 0 rotates, RMS-normalizes Q and K after RoPE and attends within its chunk,
 * with a dense FFN; layer 1 has no RoPE, full attention, temperature-tuned
 * queries and the MoE FFN (2 experts, top-1 on the raw logits, the sigmoid
 * weight on the expert's input, plus a shared expert). The chunk and the
 * temperature floor are set to 2 after loading so 4 positions cross both. */
enum { L4D = 32, L4H = 2, L4HD = 16, L4FF = 32, L4EF = 16, L4E = 2, L4V = 8, L4C = 2 };

static GGUFHeader *build_llama4(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "llama4");
    meta_arch_u32(h, "embedding_length", L4D);
    meta_arch_u32(h, "block_count", 2);
    meta_arch_u32(h, "attention.head_count", L4H);
    meta_arch_u32(h, "attention.head_count_kv", 1);
    meta_arch_u32(h, "feed_forward_length", L4FF);
    meta_arch_u32(h, "vocab_size", L4V);
    meta_arch_u32(h, "expert_count", L4E);
    meta_arch_u32(h, "expert_used_count", 1);
    meta_arch_u32(h, "expert_feed_forward_length", L4EF);
    meta_arch_u32(h, "interleave_moe_layer_step", 2);
    tensor_f32(h, "token_embd.weight", L4D, L4V);
    tensor_f32(h, "output_norm.weight", L4D, 0);
    char n[64];
#define L4T(l, suffix, a, b) \
    (snprintf(n, sizeof(n), "blk.%d." suffix, (l)), tensor_f32(h, n, (a), (b)))
    for (int l = 0; l < 2; l++) {
        L4T(l, "attn_norm.weight", L4D, 0);
        L4T(l, "ffn_norm.weight", L4D, 0);
        L4T(l, "attn_q.weight", L4D, L4H * L4HD);
        L4T(l, "attn_k.weight", L4D, L4HD);
        L4T(l, "attn_v.weight", L4D, L4HD);
        L4T(l, "attn_output.weight", L4H * L4HD, L4D);
    }
    L4T(0, "ffn_gate.weight", L4D, L4FF);
    L4T(0, "ffn_up.weight", L4D, L4FF);
    L4T(0, "ffn_down.weight", L4FF, L4D);
    L4T(1, "ffn_gate_inp.weight", L4D, L4E);
    L4T(1, "ffn_gate_shexp.weight", L4D, L4EF);
    L4T(1, "ffn_up_shexp.weight", L4D, L4EF);
    L4T(1, "ffn_down_shexp.weight", L4EF, L4D);
#undef L4T
    tensor_f32_3d(h, "blk.1.ffn_gate_exps.weight", L4D, L4EF, L4E);
    tensor_f32_3d(h, "blk.1.ffn_up_exps.weight", L4D, L4EF, L4E);
    tensor_f32_3d(h, "blk.1.ffn_down_exps.weight", L4EF, L4D, L4E);
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        GGUFTensor *t = &h->tensors[i];
        float *d = (float *)t->data;
        const int norm = strstr(t->name, "norm") != NULL;
        for (size_t j = 0; j < t->size_bytes / sizeof(float); j++)
            d[j] = norm ? 1.0f + 0.05f * (float)((j * 5 + i) % 7)
                        : 0.3f * sinf(0.41f * (float)j + 1.7f * (float)i);
    }
    return h;
}

static void ref_unit_rms(float *x, int n) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const float inv = 1.0f / sqrtf(ss / (float)n + 1e-5f);
    for (int i = 0; i < n; i++) x[i] *= inv;
}

/* SwiGLU of xb through one F32 expert (gate/up rows of din, down rows of hid). */
static void ref_swiglu(float *out, const float *xb, const float *g, const float *u,
                       const float *d, int din, int hid) {
    float a[L4FF], b[L4FF];
    ref_matvec(a, xb, g, din, hid);
    ref_matvec(b, xb, u, din, hid);
    for (int i = 0; i < hid; i++) a[i] = a[i] / (1.0f + expf(-a[i])) * b[i];
    ref_matvec(out, a, d, hid, din);
}

/* Layer l's tensor by suffix, each call with its own name buffer: ref_swiglu
 * takes three as arguments, and C leaves open how those evaluations interleave. */
static const float *l4_tensor(GGUFHeader *h, int l, const char *suffix) {
    char n[64];
    snprintf(n, sizeof(n), "blk.%d.%s", l, suffix);
    return tdata(h, n);
}

static void ref_llama4_forward(GGUFHeader *h, int n_pos, float *logits) {
    enum { MAXP = 4 };
    static float kc[2][MAXP][L4HD], vc[2][MAXP][L4HD];
    float x[L4D], xb[L4D], q[L4H * L4HD], o[L4H * L4HD], tmp[L4D], ex[L4D], xs[L4D];
#define L4W(l, suffix) l4_tensor(h, (l), suffix)
    for (int pos = 0; pos < n_pos; pos++) {
        for (int i = 0; i < L4D; i++) x[i] = tdata(h, "token_embd.weight")[(pos + 1) * L4D + i];
        for (int l = 0; l < 2; l++) {
            const int nope = l == 1;
            ref_rmsnorm(xb, x, L4W(l, "attn_norm.weight"), L4D);
            ref_matvec(q, xb, L4W(l, "attn_q.weight"), L4D, L4H * L4HD);
            ref_matvec(kc[l][pos], xb, L4W(l, "attn_k.weight"), L4D, L4HD);
            ref_matvec(vc[l][pos], xb, L4W(l, "attn_v.weight"), L4D, L4HD);
            if (nope) {
                const float t = logf(floorf((float)(pos + 1) / (float)L4C) + 1.0f) * 0.1f + 1.0f;
                for (int i = 0; i < L4H * L4HD; i++) q[i] *= t;
            } else {
                for (int r = 0; r <= L4H; r++) {   /* the heads of q, then k: NORM pairs */
                    float *v = r < L4H ? q + r * L4HD : kc[l][pos];
                    for (int i = 0; i < L4HD / 2; i++) {
                        float th = (float)pos / powf(10000.0f, (float)(2 * i) / (float)L4HD);
                        float c = cosf(th), sn = sinf(th), a = v[2 * i], b = v[2 * i + 1];
                        v[2 * i] = a * c - b * sn;
                        v[2 * i + 1] = a * sn + b * c;
                    }
                    ref_unit_rms(v, L4HD);
                }
            }
            const int t0 = nope ? 0 : pos - pos % L4C;
            for (int hh = 0; hh < L4H; hh++) {
                float att[MAXP], mx = -1e30f, sum = 0.0f;
                for (int t = t0; t <= pos; t++) {
                    float sc = 0.0f;
                    for (int i = 0; i < L4HD; i++) sc += q[hh * L4HD + i] * kc[l][t][i];
                    att[t] = sc / sqrtf((float)L4HD);
                    if (att[t] > mx) mx = att[t];
                }
                for (int t = t0; t <= pos; t++) { att[t] = expf(att[t] - mx); sum += att[t]; }
                for (int i = 0; i < L4HD; i++) {
                    float acc = 0.0f;
                    for (int t = t0; t <= pos; t++) acc += att[t] / sum * vc[l][t][i];
                    o[hh * L4HD + i] = acc;
                }
            }
            ref_matvec(tmp, o, L4W(l, "attn_output.weight"), L4H * L4HD, L4D);
            for (int i = 0; i < L4D; i++) x[i] += tmp[i];
            ref_rmsnorm(xb, x, L4W(l, "ffn_norm.weight"), L4D);
            if (!nope) {
                ref_swiglu(tmp, xb, L4W(0, "ffn_gate.weight"), L4W(0, "ffn_up.weight"),
                           L4W(0, "ffn_down.weight"), L4D, L4FF);
            } else {
                float lg[L4E];
                ref_matvec(lg, xb, L4W(1, "ffn_gate_inp.weight"), L4D, L4E);
                const int e = lg[1] > lg[0];
                const float wgt = 1.0f / (1.0f + expf(-lg[e]));
                for (int i = 0; i < L4D; i++) xs[i] = wgt * xb[i];
                ref_swiglu(ex, xs, L4W(1, "ffn_gate_exps.weight") + (size_t)e * L4EF * L4D,
                           L4W(1, "ffn_up_exps.weight") + (size_t)e * L4EF * L4D,
                           L4W(1, "ffn_down_exps.weight") + (size_t)e * L4D * L4EF, L4D, L4EF);
                ref_swiglu(tmp, xb, L4W(1, "ffn_gate_shexp.weight"), L4W(1, "ffn_up_shexp.weight"),
                           L4W(1, "ffn_down_shexp.weight"), L4D, L4EF);
                for (int i = 0; i < L4D; i++) tmp[i] += ex[i];
            }
            for (int i = 0; i < L4D; i++) x[i] += tmp[i];
        }
    }
#undef L4W
    ref_rmsnorm(xb, x, tdata(h, "output_norm.weight"), L4D);
    for (int v = 0; v < L4V; v++) {
        float acc = 0.0f;
        for (int i = 0; i < L4D; i++)
            acc += bf16_round(tdata(h, "token_embd.weight")[v * L4D + i]) * xb[i];
        logits[v] = acc;
    }
}

/* The llama4 loader's settings, and 4 tokens one by one and as one 4-row
 * step against the scalar reference: chunked attention, the QK norm after
 * RoPE, NoPE with the query temperature, interleaved experts weighted
 * before the FFN and the shared expert. Without the chunk, the
 * temperature, the QK norm or the input weighting the logits differ. */
static void test_llama4_matches_reference(void) {
    GGUFHeader *h = build_llama4();
    float ref[L4V];
    ref_llama4_forward(h, 4, ref);
    float maxr = 0.0f;
    for (int v = 0; v < L4V; v++) if (fabsf(ref[v]) > maxr) maxr = fabsf(ref[v]);
    Loaded L;
    const int loaded = load(h, &L) == TN_OK;
    TEST_ASSERT(loaded && L.cfg.nope_step == 4 && L.cfg.attn_chunk == 8192 && L.cfg.qk_l2_norm &&
                    L.mc.moe_layer_step == 2 && L.mc.weight_before_ffn &&
                    L.mc.expert_gating_func == MOE_GATING_LLAMA4 && L.mc.n_shared_experts == 1,
                "llama4 loads with Llama 4's attention and expert settings");
    TEST_ASSERT(weights_gguf_last_unused_count() == 0, "every llama4 tensor is used");
    if (!loaded) { unload(&L, h); return; }
    L.cfg.nope_step = 2;
    L.cfg.attn_chunk = L4C;
    L.cfg.attn_temp_floor = L4C;
    RunState s, sm;
    TEST_ASSERT(run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK &&
                    run_state_alloc_model(&sm, &L.cfg, &L.mc, 8) == TN_OK, "llama4 state");
    sw_init(&s.sw, 8, 0);
    sw_init(&sm.sw, 8, 0);
    const float *lg = NULL;
    for (int pos = 0; pos < 4; pos++)
        lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
    float d1 = 0.0f, d4 = 0.0f;
    for (int v = 0; v < L4V; v++) if (!(fabsf(lg[v] - ref[v]) <= d1)) d1 = fabsf(lg[v] - ref[v]);
    SpecBatchScratch sb;
    float got[4][L4V];
    const int toks[4] = { 1, 2, 3, 4 }, pos4[4] = { 0, 1, 2, 3 };
    RunState *st[4] = { &sm, &sm, &sm, &sm };
    ThreadPool *tp = threadpool_create(2);
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &L.cfg, 4) == TN_OK &&
                    transformer_forward_multi(toks, pos4, st, 4, &L.cfg, &L.w, &sb, &L.mc, tp,
                                              (float *)got) == TN_OK,
                "4-row llama4 step");
    for (int v = 0; v < L4V; v++)
        if (!(fabsf(got[3][v] - ref[v]) <= d4)) d4 = fabsf(got[3][v] - ref[v]);
    printf("  llama4 vs reference: one row %.3g, 4 rows %.3g, of %.3g\n", (double)d1, (double)d4,
           (double)maxr);
    TEST_ASSERT(maxr > 0.0f && d1 < 1e-4f * maxr + 1e-6f, "token by token matches the reference");
    TEST_ASSERT(d4 < 1e-4f * maxr + 1e-6f, "a 4-row step on a pool matches the reference");
    spec_batch_scratch_free(&sb);
    threadpool_destroy(tp);
    run_state_free_model(&s, &L.cfg, &L.mc);
    run_state_free_model(&sm, &L.cfg, &L.mc);
    unload(&L, h);
}

/* Llama 4's experts run only on the fused expert executor, which runs
 * Q4_0 and Q4_1 experts (what llama-quantize Q4_0 / Q4_1 write; refused at
 * load before 2026-12-03). The fixture's gate and up stacks quantized to
 * each type match a reference built from the same values dequantized; a
 * type the executor has no dot for (IQ2_XS here) is refused at load with
 * the tensor and the type. */
static void test_llama4_q4_experts(void) {
    static const int types[2] = { GGUF_TYPE_Q4_0, GGUF_TYPE_Q4_1 };
    static const char *const names[2] = { "blk.1.ffn_gate_exps.weight",
                                          "blk.1.ffn_up_exps.weight" };
    for (int c = 0; c < 2; c++) {
        GGUFHeader *h = build_llama4();
        GGUFHeader *href = build_llama4();
        for (int i = 0; i < 2; i++) {
            GGUFTensor *t = find_mut(h, names[i]);
            const size_t n = t->size_bytes / sizeof(float);
            const int64_t rows = (int64_t)(n / (size_t)L4D);
            const size_t qb = kq_row_size(types[c], L4D) * (size_t)rows;
            void *q = malloc(qb);
            g_bufs[g_nbufs++] = q;
            kq_quantize_rows(types[c], (const float *)t->data, q, rows, L4D, NULL);
            gguf_dequant((float *)find_mut(href, names[i])->data, q, types[c], n);
            t->type = (GGUFType)types[c];
            t->data = q;
            t->size_bytes = qb;
        }
        float ref[L4V];
        ref_llama4_forward(href, 4, ref);
        free(href);
        float maxr = 0.0f;
        for (int v = 0; v < L4V; v++) maxr = fmaxf(maxr, fabsf(ref[v]));
        Loaded L;
        const int loaded = load(h, &L) == TN_OK;
        TEST_ASSERT(loaded, c ? "llama4 with Q4_1 gate/up experts loads"
                              : "llama4 with Q4_0 gate/up experts loads");
        if (!loaded) { unload(&L, h); continue; }
        L.cfg.nope_step = 2;
        L.cfg.attn_chunk = L4C;
        L.cfg.attn_temp_floor = L4C;
        RunState s;
        float d = INFINITY;
        if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK) {
            sw_init(&s.sw, 8, 0);
            const float *lg = NULL;
            for (int pos = 0; pos < 4; pos++)
                lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
            d = 0.0f;
            for (int v = 0; lg && v < L4V; v++) d = fmaxf(d, fabsf(lg[v] - ref[v]));
            if (!lg) d = INFINITY;
            run_state_free_model(&s, &L.cfg, &L.mc);
        }
        char msg[128];
        snprintf(msg, sizeof(msg), "llama4 %s experts match the dequantized reference "
                 "(%.3g of %.3g)", c ? "Q4_1" : "Q4_0", (double)d, (double)maxr);
        /* The Q8_0 activations' rounding: the same bound as the Q8_0 fixtures. */
        TEST_ASSERT(maxr > 0.0f && d < 2e-2f * maxr, msg);
        unload(&L, h);
    }
    GGUFHeader *h = build_llama4();
    GGUFTensor *t = find_mut(h, "blk.1.ffn_gate_exps.weight");
    t->type = GGUF_TYPE_IQ2_XS;
    find_mut(h, "blk.1.ffn_up_exps.weight")->type = GGUF_TYPE_IQ2_XS;
    Loaded L;
    char out[512];
    TEST_ASSERT(load_capture(h, &L, out, sizeof(out)) == TN_ERR_UNSUPPORTED &&
                    strstr(out, "'blk.1.ffn_gate_exps.weight' has type IQ2_XS"),
                "a llama4 IQ2_XS expert stack is refused at load, named");
    unload(&L, h);
}

/* A Llama 4 layer the fused executor refuses at run time (here an expert
 * type the loader no longer lets through, set after loading) fails the
 * step: transformer_forward() returns NULL and a batched step returns
 * TN_ERR_UNSUPPORTED, instead of logits from a layer that added nothing. */
static void test_llama4_refused_layer_fails_the_step(void) {
    GGUFHeader *h = build_llama4();
    Loaded L;
    const int loaded = load(h, &L) == TN_OK;
    TEST_ASSERT(loaded, "llama4 fixture loads");
    if (!loaded) { unload(&L, h); return; }
    L.w.expert_w2_quant_per_layer[1] = GGUF_TYPE_IQ4_NL;
    RunState s;
    SpecBatchScratch sb;
    TEST_ASSERT(run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK &&
                    spec_batch_scratch_alloc(&sb, &L.cfg, 2) == TN_OK, "llama4 state");
    sw_init(&s.sw, 8, 0);
    TEST_ASSERT(transformer_forward(1, 0, &L.cfg, &L.w, &s, &L.mc, NULL) == NULL,
                "one token: the refused MoE layer fails the forward pass");
    float got[2][L4V];
    const int toks[2] = { 1, 2 }, pos2[2] = { 0, 1 };
    RunState *st[2] = { &s, &s };
    TEST_ASSERT(transformer_forward_multi(toks, pos2, st, 2, &L.cfg, &L.w, &sb, &L.mc, NULL,
                                          (float *)got) == TN_ERR_UNSUPPORTED,
                "two rows: the batched step returns TN_ERR_UNSUPPORTED");
    spec_batch_scratch_free(&sb);
    run_state_free_model(&s, &L.cfg, &L.mc);
    unload(&L, h);
}

static void test_mixtral_matches_reference(void) {
    int ran, ran0;
    float lg[V], maxr = 0.0f;
    GGUFHeader *h = build_mixtral(4, 2);
    ref_forward(h, D / H, 3, lg);
    free_bufs();
    free(h);
    for (int v = 0; v < V; v++) if (fabsf(lg[v]) > maxr) maxr = fabsf(lg[v]);
    float d = forward_vs_ref(build_mixtral(4, 2), D / H, 3, &ran);
    g_ref_renorm = 0;
    float d0 = forward_vs_ref(build_mixtral(4, 2), D / H, 3, &ran0);
    g_ref_renorm = 1;
    TEST_ASSERT(ran && maxr > 0.0f && d < 1e-4f * maxr,
                "Mixtral (4 experts, top-2) matches the scalar reference");
    TEST_ASSERT(ran0 && d0 > 1e-3f * maxr, "the reference without renormalization differs from it");
}

/* The Q and K norm weights of a MoE fixture: 3 + a ripple, so the scores are
 * sharp and the rotation shows in the logits (tensor_f32's +-0.1 makes the
 * attention near uniform, where RoPE changes nothing). */
static void sharp_qk_norms(GGUFHeader *h) {
    const char *n[2] = { "blk.0.attn_q_norm.weight", "blk.0.attn_k_norm.weight" };
    for (int i = 0; i < 2; i++) {
        GGUFTensor *t = find_mut(h, n[i]);
        for (size_t k = 0; k < t->size_bytes / sizeof(float); k++)
            ((float *)t->data)[k] = 3.0f + 0.3f * sinf(0.9f * (float)k + (float)i);
    }
}

/* OLMoE: the Mixtral fixture as olmoe, with OLMo 2's QK-norm over all of Q
 * and of K, NEOX rotation and the top-k softmax weights not renormalized
 * (llama.cpp olmoe.cpp), one token at a time. */
static void test_olmoe_matches_reference(void) {
    int ran;
    float lg[V], maxr = 0.0f;
    GGUFHeader *h = build_moe_arch("olmoe", 4, 2);
    tensor_f32(h, "blk.0.attn_q_norm.weight", (uint64_t)H * (D / H), 0);
    tensor_f32(h, "blk.0.attn_k_norm.weight", (uint64_t)KVH * (D / H), 0);
    sharp_qk_norms(h);
    g_ref_olmoe = 1;
    g_ref_renorm = 0;
    ref_forward(h, D / H, 3, lg);
    for (int v = 0; v < V; v++) if (fabsf(lg[v]) > maxr) maxr = fabsf(lg[v]);
    float d = forward_vs_ref(h, D / H, 3, &ran);
    g_ref_olmoe = 0;
    g_ref_renorm = 1;
    char msg[128];
    snprintf(msg, sizeof(msg),
             "OLMoE (4 experts, top-2) matches the scalar reference (%.3g of %.3g)", (double)d,
             (double)maxr);
    TEST_ASSERT(ran && maxr > 0.0f && d < 1e-4f * maxr, msg);
}

static void test_key_length_head_matches_reference(void) {
    /* Mistral-Nemo shape in miniature: head width 8, dim/n_heads 4. */
    int ran;
    float d = forward_vs_ref(build_llama("llama", 8), 8, 3, &ran);
    TEST_ASSERT(ran && d < 1e-4f, "key_length head width (8 != 8/2) matches the scalar reference");
}

/* Mistral 7B v0.1's sliding window (attention.sliding_window on a llama
 * file): every layer attends to its last 2 positions, one token at a time
 * (standard and tiled kernels) and as a batched prefill, against the
 * scalar reference; full attention differs from it at 5 positions. At dim
 * 32 (heads of 16) the prefill reaches the x86 tiled prompt attention,
 * which read every key from position 0 before 2026-12-04. */
static void check_llama_sliding_window(int dim) {
    enum { NP = 5 };
    D = dim;
    const int hd = D / H;
    GGUFHeader *h = build_llama("llama", 0);
    meta_arch_u32(h, "attention.sliding_window", 2);
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_OK && L.cfg.swa_window == 2 && config_layer_is_swa(&L.cfg, 0),
                "llama attention.sliding_window: every layer slides");
    float ref[V], full[V], maxr = 0.0f, dfull = 0.0f;
    g_ref_window = 2;
    ref_forward(h, hd, NP, ref);
    g_ref_window = 0;
    ref_forward(h, hd, NP, full);
    for (int v = 0; v < V; v++) {
        maxr = fmaxf(maxr, fabsf(ref[v]));
        dfull = fmaxf(dfull, fabsf(full[v] - ref[v]));
    }
    TEST_ASSERT(dfull > 1e-3f * maxr, "the window changes the reference's logits");
    L.cfg.seq_len = 8;
    for (int tiled = 0; tiled < 2; tiled++) {
        attn_kernel_configure(tiled ? ATTN_KERNEL_TILED : ATTN_KERNEL_STANDARD, 0, hd);
        RunState s;
        float d = INFINITY;
        if (run_state_alloc_model(&s, &L.cfg, &L.mc, L.cfg.seq_len) == TN_OK) {
            float *lg = NULL;
            for (int pos = 0; pos < NP; pos++)
                lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
            d = 0.0f;
            for (int v = 0; lg && v < V; v++) d = fmaxf(d, fabsf(lg[v] - ref[v]));
            if (!lg) d = INFINITY;
            run_state_free_model(&s, &L.cfg, &L.mc);
        }
        TEST_ASSERT(d < 1e-4f * maxr, tiled ? "windowed decode (tiled) matches the reference"
                                            : "windowed decode matches the reference");
    }
    attn_kernel_configure(ATTN_KERNEL_STANDARD, 0, hd);
    /* The same decode with its KV in a paged pool (the batch core's), in
     * blocks of 2 out of order, so the window starts mid-table. */
    {
        KvPool pool;
        static const int tab[4] = { 3, 0, 2, 1 };
        RunState s;
        float d = INFINITY;
        const KvPoolSpec ps4 = { 0, 4, 2, KV_TYPE_F32, NULL, 0 };
        if (kv_pool_create(&pool, &L.cfg, &ps4) == TN_OK) {
            if (run_state_alloc_ex(&s, &L.cfg, L.cfg.seq_len, true) == TN_OK) {
                sw_init(&s.sw, L.cfg.seq_len, 0);
                kv_pool_attach(&pool, &s, tab);
                float *lg = NULL;
                for (int pos = 0; pos < NP; pos++)
                    lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
                d = 0.0f;
                for (int v = 0; lg && v < V; v++) d = fmaxf(d, fabsf(lg[v] - ref[v]));
                if (!lg) d = INFINITY;
                run_state_free(&s);
            }
            kv_pool_free(&pool);
        }
        TEST_ASSERT(d < 1e-4f * maxr, "windowed decode on a paged KV pool matches the reference");
    }
    RunState s;
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    float d2 = INFINITY;
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, L.cfg.seq_len) == TN_OK &&
        spec_batch_scratch_alloc(&sb, &L.cfg, NP) == TN_OK) {
        int toks[NP] = { 1, 2, 3, 4, 5 }, pos[NP] = { 0, 1, 2, 3, 4 };
        RunState *st[NP] = { &s, &s, &s, &s, &s };
        unsigned char want[NP] = { 0, 0, 0, 0, 1 };
        float lg[V];
        if (transformer_forward_multi_ex(toks, pos, st, NP, want, &L.cfg, &L.w, &sb, &L.mc, NULL,
                                         lg) == TN_OK) {
            d2 = 0.0f;
            for (int v = 0; v < V; v++) d2 = fmaxf(d2, fabsf(lg[v] - ref[v]));
        }
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    spec_batch_scratch_free(&sb);
    TEST_ASSERT(d2 < 1e-4f * maxr, "windowed batched prefill matches the reference");
    unload(&L, h);
}

static void test_llama_sliding_window(void) {
    check_llama_sliding_window(8);
    check_llama_sliding_window(32);
    D = 8;
}

/* SmolLM3: every fourth layer (3, 7, ...) has no RoPE. The fixture's one
 * layer is made a NoPE layer (nope_step 1) and matches the reference
 * without rotation, one token at a time and batched. */
static void test_smollm3_nope_layers(void) {
    enum { NP = 4 };
    GGUFHeader *h = build_llama("smollm3", 0);
    /* Sharp attention scores, so the rotation shows in the logits. */
    const char *qk[2] = { "blk.0.attn_q.weight", "blk.0.attn_k.weight" };
    for (int i = 0; i < 2; i++) {
        GGUFTensor *t = find_mut(h, qk[i]);
        for (size_t k = 0; k < t->size_bytes / sizeof(float); k++) ((float *)t->data)[k] *= 30.0f;
    }
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_OK && L.cfg.nope_step == 4 && !config_layer_is_nope(&L.cfg, 2) &&
                config_layer_is_nope(&L.cfg, 3) && config_layer_is_nope(&L.cfg, 7),
                "smollm3 loads; layers 3, 7, ... have no RoPE");
    L.cfg.nope_step = 1;
    L.cfg.seq_len = 8;
    float ref[V], rot[V], maxr = 0.0f, drot = 0.0f, d1 = INFINITY, d2 = INFINITY;
    g_ref_nope = 1;
    ref_forward(h, D / H, NP, ref);
    g_ref_nope = 0;
    ref_forward(h, D / H, NP, rot);
    for (int v = 0; v < V; v++) {
        maxr = fmaxf(maxr, fabsf(ref[v]));
        drot = fmaxf(drot, fabsf(rot[v] - ref[v]));
    }
    TEST_ASSERT(drot > 1e-3f * maxr, "RoPE changes the reference's logits");
    RunState s;
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, L.cfg.seq_len) == TN_OK) {
        float *lg = NULL;
        for (int pos = 0; pos < NP; pos++)
            lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
        d1 = 0.0f;
        for (int v = 0; lg && v < V; v++) d1 = fmaxf(d1, fabsf(lg[v] - ref[v]));
        if (!lg) d1 = INFINITY;
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    TEST_ASSERT(d1 < 1e-4f * maxr, "a NoPE layer's decode matches the reference");
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, L.cfg.seq_len) == TN_OK &&
        spec_batch_scratch_alloc(&sb, &L.cfg, NP) == TN_OK) {
        int toks[NP] = { 1, 2, 3, 4 }, pos[NP] = { 0, 1, 2, 3 };
        RunState *st[NP] = { &s, &s, &s, &s };
        unsigned char want[NP] = { 0, 0, 0, 1 };
        float lg[V];
        if (transformer_forward_multi_ex(toks, pos, st, NP, want, &L.cfg, &L.w, &sb, &L.mc, NULL,
                                         lg) == TN_OK) {
            d2 = 0.0f;
            for (int v = 0; v < V; v++) d2 = fmaxf(d2, fabsf(lg[v] - ref[v]));
        }
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    spec_batch_scratch_free(&sb);
    TEST_ASSERT(d2 < 1e-4f * maxr, "a NoPE layer's batched prefill matches the reference");
    unload(&L, h);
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
    tensor_f32(h, "blk.0.attn_sub_norm.weight", D, 0);
    TEST_ASSERT(load(h, &L) == TN_ERR_UNSUPPORTED, "attn_sub_norm with a key_length head width refused");
    unload(&L, h);
}

/* A KV head count of 0 divided by zero in the attention; one that does not
 * divide the head count mapped heads past the KV cache. */
static void test_bad_kv_head_count_refused(void) {
    static const int kv[2] = { 0, 3 };
    for (int i = 0; i < 2; i++) {
        GGUFHeader *h = build_llama_heads("llama", 4, kv[i], 0);
        Config cfg;
        TEST_ASSERT(config_from_gguf(&cfg, h) == TN_ERR_INVALID_CONFIG,
                    kv[i] ? "head_count_kv 3 with 4 heads refused" : "head_count_kv 0 refused");
        free_bufs();
        free(h);
    }
}

/* ── head shapes past the wide-head attention's buffers ───────────────── */

/* The independent-head-width attention (qwen3moe_attention.c) runs in fixed
 * static buffers; a file past QWEN3MOE_MAX_* overflowed them. */
static void test_wide_head_limits(void) {
    static const struct { int heads, kv, hd; const char *what; } over[] = {
        { 2, 1, QWEN3MOE_MAX_HEAD_DIM + 1, "head width past QWEN3MOE_MAX_HEAD_DIM" },
        { QWEN3MOE_MAX_HEADS + 1, 1, 8, "head count past QWEN3MOE_MAX_HEADS" },
        { QWEN3MOE_MAX_HEADS, 1, 2 * QWEN3MOE_MAX_Q_WIDTH / QWEN3MOE_MAX_HEADS,
          "heads x width past QWEN3MOE_MAX_Q_WIDTH" },
        { 32, 32, QWEN3MOE_MAX_KV_WIDTH / 16, "KV heads x width past QWEN3MOE_MAX_KV_WIDTH" },
    };
    static const char *const archs[] = { "llama", "qwen3" };
    for (size_t a = 0; a < 2; a++) {
        for (size_t i = 0; i < sizeof(over) / sizeof(over[0]); i++) {
            GGUFHeader *h = build_llama_heads(archs[a], over[i].heads, over[i].kv, over[i].hd);
            Loaded L;
            char msg[128];
            snprintf(msg, sizeof(msg), "%s: %s refused", archs[a], over[i].what);
            TEST_ASSERT(load(h, &L) == TN_ERR_UNSUPPORTED, msg);
            unload(&L, h);
        }
    }

    /* At every limit at once: loads, and a forward pass stays inside the
     * buffers (ASan). dim >= n_heads, as in real models (RunState sizes its
     * generic buffers with dim / n_heads). */
    D = 2 * QWEN3MOE_MAX_HEADS;
    static const struct { int heads, kv, hd; } at[] = {
        { QWEN3MOE_MAX_Q_WIDTH / QWEN3MOE_MAX_HEAD_DIM,
          QWEN3MOE_MAX_KV_WIDTH / QWEN3MOE_MAX_HEAD_DIM, QWEN3MOE_MAX_HEAD_DIM },
        { QWEN3MOE_MAX_HEADS, QWEN3MOE_MAX_KV_WIDTH / (QWEN3MOE_MAX_Q_WIDTH / QWEN3MOE_MAX_HEADS),
          QWEN3MOE_MAX_Q_WIDTH / QWEN3MOE_MAX_HEADS },
    };
    for (size_t i = 0; i < sizeof(at) / sizeof(at[0]); i++) {
        GGUFHeader *h = build_llama_heads("llama", at[i].heads, at[i].kv, at[i].hd);
        Loaded L;
        RunState s;
        int ran = 0;
        int loaded = load(h, &L) == TN_OK;
        TEST_ASSERT(loaded, "head shape at the buffer limits loads");
        L.cfg.seq_len = 4;
        if (loaded && L.mc.has_qk_norm &&
            run_state_alloc_ex(&s, &L.cfg, L.cfg.seq_len, 1) == TN_OK) {
            if (qwen3moe_run_state_alloc(&s, &L.cfg, &L.mc, L.cfg.seq_len) == TN_OK) {
                float *lg = NULL;
                for (int pos = 0; pos < 2; pos++)
                    lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
                ran = lg && isfinite(lg[0]);
                qwen3moe_run_state_free(&s, &L.cfg);
            }
            run_state_free(&s);
        }
        TEST_ASSERT(ran, "forward pass at the buffer limits runs");
        unload(&L, h);
    }
    D = 8;
}

/* qwen3moe files run the same attention; the check applies to them too. */
static void test_qwen3moe_head_limits(void) {
    static const int hd[2] = { QWEN3MOE_MAX_HEAD_DIM + 1, QWEN3MOE_MAX_HEAD_DIM };
    for (int i = 0; i < 2; i++) {
        GGUFHeader *h = build_llama_heads("qwen3moe", 2, 1, hd[i]);
        meta_arch_u32(h, "expert_count", 2);
        meta_arch_u32(h, "expert_used_count", 1);
        meta_arch_u32(h, "expert_feed_forward_length", 4);
        Config cfg;
        MoEConfig mc;
        TEST_ASSERT(config_from_gguf(&cfg, h) == TN_OK, "qwen3moe config reads");
        TernaryError e = moe_config_from_gguf(&mc, h);
        if (i == 0) TEST_ASSERT(e == TN_ERR_UNSUPPORTED, "qwen3moe head width past the limit refused");
        else        TEST_ASSERT(e == TN_OK, "qwen3moe head width at the limit accepted");
        free_bufs();
        free(h);
    }
}

/* qwen35_attention.c has fixed static buffers too (Q35_MAX_*). The
 * Bonsai-27B shape is accepted; a shape past each bound is refused. */
static void test_qwen35_shape_limits(void) {
    /* heads, kv, key_length, groups, state, time_step_rank, inner, want_ok */
    static const struct { int h, kv, kl, g, st, tsr, inner, ok; const char *what; } c[] = {
        { 24, 4, 256, 16, 128, 48, 6144, 1, "Bonsai-27B shape accepted" },
        { 24, 4, 512, 16, 128, 48, 6144, 0, "2 x heads x width past Q35_MAX_Q_WIDTH refused" },
        { 24, 4, 256, 64, 128, 48, 6144, 0, "conv width past Q35_MAX_CONV_DIM refused" },
        { 24, 4, 256, 16, 128, 65, 8320, 0, "inner size past Q35_MAX_KV_WIDTH refused" },
        { 24, 4, 256, 16, Q35_MAX_HEAD_DIM + 1, 4, 4 * (Q35_MAX_HEAD_DIM + 1), 0,
          "ssm state past Q35_MAX_HEAD_DIM refused" },
        { 24, 4, 256, 16, 128, 47, 6144, 0, "time_step_rank x state != inner refused" },
    };
    for (size_t i = 0; i < sizeof(c) / sizeof(c[0]); i++) {
        GGUFHeader *h = build_llama_heads("qwen35", c[i].h, c[i].kv, 0);
        meta_arch_u32(h, "attention.key_length", (uint32_t)c[i].kl);
        meta_arch_u32(h, "ssm.group_count", (uint32_t)c[i].g);
        meta_arch_u32(h, "ssm.state_size", (uint32_t)c[i].st);
        meta_arch_u32(h, "ssm.time_step_rank", (uint32_t)c[i].tsr);
        meta_arch_u32(h, "ssm.inner_size", (uint32_t)c[i].inner);
        Config cfg;
        MoEConfig mc;
        TEST_ASSERT(config_from_gguf(&cfg, h) == TN_OK, "qwen35 config reads");
        TernaryError e = moe_config_from_gguf(&mc, h);
        TEST_ASSERT(c[i].ok ? e == TN_OK : e == TN_ERR_UNSUPPORTED, c[i].what);
        free_bufs();
        free(h);
    }
}

/* A tiny Qwen3.5 hybrid in F32 (layers 0-2 Gated DeltaNet, layer 3 full
 * attention). fused, as ggml-org's conversions: each Gated DeltaNet layer's
 * attn_qkv and attn_gate as one attn_qkv_gate, and ssm_beta and ssm_alpha
 * as one ssm_beta_alpha, a's rows first, and an MTP block 4 after the
 * trunk (nextn_predict_layers 1, two of its tensors here); the weights are
 * the same as in the separate file, so both give the same logits. */
enum { QD = 64, QH = 2, QKV = 1, QHD = 32, QFF = 64, QG = 2, QS = 16, QT = 2, QL = 4 };

/* A fixture value of element k of tensor `suffix` in `layer` (-1 for the
 * global tensors). */
static float q35_value(const char *suffix, int layer, size_t k) {
    unsigned hsh = 2166136261u;
    for (const char *c = suffix; *c; c++) hsh = (hsh ^ (unsigned char)*c) * 16777619u;
    hsh ^= (unsigned)(layer + 1) * 977u;
    return 0.05f * sinf(0.37f * (float)k + 0.001f * (float)(hsh % 10007u));
}

/* The qwen35 fixture with nt value heads (QT for the tests before
 * Qwen3-Next, which needs more value heads than q/k heads). */
static GGUFHeader *build_qwen35_nt(int fused, int nt);

static GGUFHeader *build_qwen35(int fused) { return build_qwen35_nt(fused, QT); }

static GGUFHeader *build_qwen35_nt(int fused, int nt) {
    const int key_dim = QG * QS, value_dim = nt * QS, conv_dim = 2 * key_dim + value_dim;
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "qwen35");
    meta_arch_u32(h, "embedding_length", QD);
    meta_arch_u32(h, "block_count", QL + (fused ? 1 : 0));
    if (fused) meta_arch_u32(h, "nextn_predict_layers", 1);
    meta_arch_u32(h, "attention.head_count", QH);
    meta_arch_u32(h, "attention.head_count_kv", QKV);
    meta_arch_u32(h, "feed_forward_length", QFF);
    meta_arch_u32(h, "vocab_size", V);
    meta_arch_u32(h, "attention.key_length", QHD);
    meta_arch_u32(h, "attention.value_length", QHD);
    meta_arch_u32(h, "rope.dimension_count", 16);
    meta_arch_u32(h, "ssm.conv_kernel", 4);
    meta_arch_u32(h, "ssm.state_size", QS);
    meta_arch_u32(h, "ssm.group_count", QG);
    meta_arch_u32(h, "ssm.time_step_rank", (uint32_t)nt);
    meta_arch_u32(h, "ssm.inner_size", value_dim);
    meta_arch_u32(h, "full_attention_interval", 4);
    tensor_f32(h, "token_embd.weight", QD, V);
    tensor_f32(h, "output_norm.weight", QD, 0);
    char n[96];
#define QT2(suffix, a, b) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tensor_f32(h, n, (a), (b)))
    for (int l = 0; l < QL; l++) {
        QT2("attn_norm.weight", QD, 0);
        QT2("post_attention_norm.weight", QD, 0);
        QT2("ffn_gate.weight", QD, QFF);
        QT2("ffn_up.weight", QD, QFF);
        QT2("ffn_down.weight", QFF, QD);
        if (l == 3) {
            QT2("attn_q.weight", QD, 2 * QH * QHD);
            QT2("attn_k.weight", QD, QKV * QHD);
            QT2("attn_v.weight", QD, QKV * QHD);
            QT2("attn_output.weight", QH * QHD, QD);
            QT2("attn_q_norm.weight", QHD, 0);
            QT2("attn_k_norm.weight", QHD, 0);
            continue;
        }
        if (fused) {
            QT2("attn_qkv_gate.weight", QD, conv_dim + value_dim);
            QT2("ssm_beta_alpha.weight", QD, 2 * nt);
        } else {
            QT2("attn_qkv.weight", QD, conv_dim);
            QT2("attn_gate.weight", QD, value_dim);
            QT2("ssm_beta.weight", QD, nt);
            QT2("ssm_alpha.weight", QD, nt);
        }
        QT2("ssm_conv1d.weight", 4, conv_dim);
        QT2("ssm_dt.bias", nt, 0);
        QT2("ssm_a", nt, 0);
        QT2("ssm_norm.weight", QS, 0);
        QT2("ssm_out.weight", value_dim, QD);
    }
    if (fused) {
        const int l = QL;
        QT2("attn_norm.weight", QD, 0);
        QT2("nextn.eh_proj.weight", 2 * QD, QD);
    }
#undef QT2
    /* Each value from its logical tensor, layer and index (q35_value), so
     * a fused tensor's rows hold the separate tensors' values in order. */
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        GGUFTensor *ts = &h->tensors[i];
        float *d = (float *)ts->data;
        const size_t n_el = ts->size_bytes / sizeof(float);
        int layer = -1;
        const char *a = ts->name, *b = NULL;
        size_t na = n_el;
        if (strncmp(ts->name, "blk.", 4) == 0) {
            layer = atoi(ts->name + 4);
            a = strchr(ts->name + 4, '.') + 1;
        }
        if (strcmp(a, "attn_qkv_gate.weight") == 0) {
            a = "attn_qkv.weight", b = "attn_gate.weight", na = (size_t)QD * conv_dim;
        } else if (strcmp(a, "ssm_beta_alpha.weight") == 0) {
            a = "ssm_beta.weight", b = "ssm_alpha.weight", na = (size_t)QD * nt;
        }
        const float base = strstr(ts->name, "norm") ? 1.0f : 0.0f;
        for (size_t k = 0; k < n_el; k++)
            d[k] = base + (k < na ? q35_value(a, layer, k) : q35_value(b, layer, k - na));
    }
    return h;
}

/* Qwen3.5 in a type other than PrismML Q2_0 (2026-11-29, B19): the F32
 * hybrid loads with every tensor used and runs through the dense
 * dispatch. A second sequence started at position 0 gives the first one's
 * logits: the conv history and the recurrent state start empty for each
 * sequence (they carried over before, so a second prompt or PPL chunk began
 * from the previous one's state). The fused layout (2026-12-02) loads with
 * every tensor used and gives the separate layout's logits. */
static void test_qwen35_any_type_and_state_reset(void) {
    float logits[2][V];
    for (int fused = 0; fused < 2; fused++) {
        GGUFHeader *h = build_qwen35(fused);
        Loaded L;
        const int loaded = load(h, &L) == TN_OK;
        TEST_ASSERT(loaded && !L.w.q35_is_q2_0_model && L.w.q35_ssm_type[4][0] == WEIGHT_TYPE_F32,
                    fused ? "a fused qwen35 file (attn_qkv_gate, ssm_beta_alpha) loads"
                          : "an F32 qwen35 file loads (not only PrismML Q2_0)");
        TEST_ASSERT(L.cfg.n_layers == QL && weights_gguf_last_unused_count() == (fused ? 2 : 0),
                    "the trunk's 4 layers run, every trunk tensor used (the MTP block's not)");
        if (!loaded) { unload(&L, h); return; }
        /* KV: only the full-attention layer (layer 3) has a cache; the
         * budget counts it alone, and committing rows commits that cache's. */
        TEST_ASSERT(kv_strategy_bytes_per_token(&L.cfg, &L.mc) == 1 * QKV * QHD * 4 * 2,
                    "KV budget counts the full-attention layer only");
        RunState s;
        L.cfg.seq_len = 8;
        TEST_ASSERT(run_state_alloc_ex(&s, &L.cfg, 8, true) == TN_OK &&
                        q35_run_state_alloc(&s, &L.cfg, &L.mc, 8) == TN_OK, "qwen35 state");
        TEST_ASSERT(s.q35_head_dim == QHD && s.q35_key_cache[3] && !s.q35_key_cache[0],
                    "K/V caches for the full-attention layer only");
        run_state_kv_reserve(&s, &L.cfg, 5);
        TEST_ASSERT(s.kv_committed == 5, "qwen35 KV rows are committed and counted");
        float first[V], second[V];
        for (int pass = 0; pass < 2; pass++) {
            sw_init(&s.sw, 8, 0);
            const float *lg = NULL;
            for (int pos = 0; pos < 3; pos++)
                lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
            memcpy(pass ? second : first, lg, sizeof(first));
        }
        int finite = 1;
        for (int v = 0; v < V; v++) finite &= isfinite(first[v]);
        TEST_ASSERT(finite && memcmp(first, second, sizeof(first)) == 0,
                    "a second sequence from position 0 gives the first one's logits");
        memcpy(logits[fused], first, sizeof(first));
        q35_run_state_free(&s, &L.cfg, &L.mc);
        run_state_free(&s);
        unload(&L, h);
    }
    float d = 0.0f, mx = 0.0f;
    for (int v = 0; v < V; v++) {
        d = fmaxf(d, fabsf(logits[0][v] - logits[1][v]));
        mx = fmaxf(mx, fabsf(logits[0][v]));
    }
    char msg[128];
    snprintf(msg, sizeof(msg),
             "fused and separate qwen35 layouts give the same logits (%.3g of %.3g)",
             (double)d, (double)mx);
    TEST_ASSERT(mx > 0.0f && d == 0.0f, msg);
}

/* Qwen3.5-MoE (qwen35moe): build_qwen35(0) with each layer's dense FFN
 * turned into 3 routed experts (top 2, renormalized) that are all the dense
 * FFN, so the routed sum is the dense FFN; with shared, also a shared
 * expert that is the dense FFN under a zero gate (sigmoid 0.5), so the FFN
 * is 1.5 times the dense one. Each runs as the qwen35 file whose down
 * projections are scaled by that, with every tensor used. Without the
 * renormalization the routed sum is p1 + p2 < 1 times the dense FFN;
 * without the gate the shared expert counts once. */
static GGUFHeader *build_qwen35moe_nt(int shared, int nt) {
    GGUFHeader *h = build_qwen35_nt(0, nt);
    snprintf(h->arch, sizeof(h->arch), "qwen35moe");
    for (uint64_t i = 0; i < h->n_meta; i++)
        if (strncmp(h->meta[i].key, "qwen35.", 7) == 0) {
            char k[GGUF_MAX_KEY_LEN];
            snprintf(k, sizeof(k), "qwen35moe.%s", h->meta[i].key + 7);
            snprintf(h->meta[i].key, sizeof(h->meta[i].key), "%s", k);
        }
    meta_arch_u32(h, "expert_count", 3);
    meta_arch_u32(h, "expert_used_count", 2);
    meta_arch_u32(h, "expert_feed_forward_length", QFF);
    if (shared) meta_arch_u32(h, "expert_shared_feed_forward_length", QFF);
    static const char *const from[3] = { "ffn_gate.weight", "ffn_up.weight",
                                          "ffn_down.weight" };
    static const char *const to[3] = { "ffn_gate_exps.weight", "ffn_up_exps.weight",
                                        "ffn_down_exps.weight" };
    static const char *const sh[3] = { "ffn_gate_shexp.weight", "ffn_up_shexp.weight",
                                        "ffn_down_shexp.weight" };
    char n[96];
    for (int l = 0; l < QL; l++) {
        for (int i = 0; i < 3; i++) {
            snprintf(n, sizeof(n), "blk.%d.%s", l, from[i]);
            GGUFTensor *t = find_mut(h, n);
            const size_t ne = t->size_bytes / sizeof(float);
            const float *src = (const float *)t->data;
            if (shared) {   /* h->tensors is a fixed array: t stays valid */
                snprintf(n, sizeof(n), "blk.%d.%s", l, sh[i]);
                tensor_f32(h, n, t->dims[0], t->dims[1]);
                memcpy((void *)find_mut(h, n)->data, src, ne * sizeof(float));
            }
            float *buf = (float *)malloc(3 * ne * sizeof(float));
            for (int e = 0; e < 3; e++) memcpy(buf + (size_t)e * ne, src, ne * sizeof(float));
            g_bufs[g_nbufs++] = buf;
            snprintf(t->name, sizeof(t->name), "blk.%d.%s", l, to[i]);
            t->data = buf;
            t->size_bytes = 3 * ne * sizeof(float);
            t->n_dims = 3;
            t->dims[2] = 3;
        }
        snprintf(n, sizeof(n), "blk.%d.ffn_gate_inp.weight", l);
        tensor_f32(h, n, QD, 3);
        if (shared) {
            snprintf(n, sizeof(n), "blk.%d.ffn_gate_inp_shexp.weight", l);
            tensor_f32(h, n, QD, 0);
            memset((void *)find_mut(h, n)->data, 0, QD * sizeof(float));
        }
    }
    return h;
}

/* Last logits of 3 tokens through the batched forward (rows 0-2, the last
 * wanted) on L's qwen35 state; 0 when it did not run. */
static int q35_rows_logits(Loaded *L, float *lg) {
    RunState s;
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    int ok = 0;
    L->cfg.seq_len = 8;
    if (run_state_alloc_ex(&s, &L->cfg, 8, true) == TN_OK) {
        if (q35_run_state_alloc(&s, &L->cfg, &L->mc, 8) == TN_OK &&
            spec_batch_scratch_alloc(&sb, &L->cfg, 3) == TN_OK) {
            int toks[3] = { 1, 2, 3 }, pos[3] = { 0, 1, 2 };
            RunState *st[3] = { &s, &s, &s };
            unsigned char want[3] = { 0, 0, 1 };
            ok = transformer_forward_multi_ex(toks, pos, st, 3, want, &L->cfg, &L->w, &sb, &L->mc,
                                              NULL, lg) == TN_OK;
            q35_run_state_free(&s, &L->cfg, &L->mc);
        }
        spec_batch_scratch_free(&sb);
        run_state_free(&s);
    }
    return ok;
}

/* Last logits of 3 tokens one at a time on L; 0 when it did not run. */
static int q35_decode_logits(Loaded *L, float *lg) {
    RunState s;
    int ok = 0;
    L->cfg.seq_len = 8;
    if (run_state_alloc_ex(&s, &L->cfg, 8, true) == TN_OK) {
        if (q35_run_state_alloc(&s, &L->cfg, &L->mc, 8) == TN_OK) {
            const float *o = NULL;
            for (int pos = 0; pos < 3; pos++)
                o = transformer_forward(pos + 1, pos, &L->cfg, &L->w, &s, &L->mc, NULL);
            if (o) memcpy(lg, o, V * sizeof(float));
            ok = o != NULL;
            q35_run_state_free(&s, &L->cfg, &L->mc);
        }
        run_state_free(&s);
    }
    return ok;
}

static void test_qwen35moe_matches_dense(void) {
    for (int shared = 0; shared < 2; shared++) {
        GGUFHeader *hd = build_qwen35(0);
        char n[96];
        for (int l = 0; l < QL; l++) {   /* the dense FFN times 1 or 1.5 */
            snprintf(n, sizeof(n), "blk.%d.ffn_down.weight", l);
            GGUFTensor *t = find_mut(hd, n);
            for (size_t k = 0; k < t->size_bytes / sizeof(float); k++)
                ((float *)t->data)[k] *= shared ? 1.5f : 1.0f;
        }
        Loaded Ld;
        float ref[V], dec[V], rows[V];
        const int dense_ok = load(hd, &Ld) == TN_OK && q35_decode_logits(&Ld, ref);
        unload(&Ld, hd);
        GGUFHeader *h = build_qwen35moe_nt(shared, QT);
        Loaded L;
        TernaryError le = load(h, &L);
        TEST_ASSERT(dense_ok, "the dense qwen35 reference runs");
        TEST_ASSERT(le == TN_OK && L.mc.is_moe && L.mc.has_linear_attn &&
                        L.mc.expert_weights_norm && L.mc.n_shared_experts == shared &&
                        weights_gguf_last_unused_count() == 0,
                    shared ? "qwen35moe with a shared expert loads, every tensor used"
                           : "qwen35moe loads (renormalized top 2 of 3), every tensor used");
        if (le != TN_OK) { unload(&L, h); continue; }
        float maxr = 0.0f, d1 = INFINITY, d2 = INFINITY;
        for (int v = 0; v < V; v++) maxr = fmaxf(maxr, fabsf(ref[v]));
        if (q35_decode_logits(&L, dec)) {
            d1 = 0.0f;
            for (int v = 0; v < V; v++) d1 = fmaxf(d1, fabsf(dec[v] - ref[v]));
        }
        if (q35_rows_logits(&L, rows)) {
            d2 = 0.0f;
            for (int v = 0; v < V; v++) d2 = fmaxf(d2, fabsf(rows[v] - ref[v]));
        }
        char msg[160];
        snprintf(msg, sizeof(msg), "qwen35moe%s decode matches the dense model (%.3g of %.3g)",
                 shared ? " (shared)" : "", (double)d1, (double)maxr);
        TEST_ASSERT(maxr > 0.0f && d1 <= 1e-4f * maxr, msg);
        snprintf(msg, sizeof(msg), "qwen35moe%s batched prefill matches the dense model (%.3g)",
                 shared ? " (shared)" : "", (double)d2);
        TEST_ASSERT(d2 <= 1e-4f * maxr, msg);
        unload(&L, h);
    }
}

/* Qwen3-Next (qwen3next): a q/k-head serves a block of n_v / n_k
 * v-heads (v-head j reads q/k-head j / r, r = 2 here), where Qwen3.5's
 * repeat is cyclic (j % n_k); and beta and alpha come as one ssm_ba
 * grouped by q/k-head, r beta rows then r alpha rows. With n_k 2 and n_v 4,
 * Qwen3-Next's v-head j is the qwen35moe fixture's v-head p[j] =
 * {0, 2, 1, 3} (both read q/k-head j / 2 = p[j] % 2), so the qwen35moe file
 * with every per-v-head tensor permuted by p, and beta and alpha
 * interleaved into ssm_ba, is the same model. */
enum { Q3N_T = 4 };
static const int k_q3n_perm[Q3N_T] = { 0, 2, 1, 3 };

/* Rows [off + p[j] * per, + per) of src into rows [off + j * per, + per) of
 * dst, for j < Q3N_T; a row is `row` floats, off and per count rows. */
static void q3n_permute_rows(float *dst, const float *src, int off, int per, int row) {
    for (int j = 0; j < Q3N_T; j++)
        memcpy(dst + ((size_t)off + (size_t)j * per) * row,
               src + ((size_t)off + (size_t)k_q3n_perm[j] * per) * row,
               (size_t)per * row * sizeof(float));
}

static GGUFHeader *build_qwen3next(void) {
    const int key_dim = QG * QS, value_dim = Q3N_T * QS;
    GGUFHeader *h = build_qwen35moe_nt(1, Q3N_T);
    snprintf(h->arch, sizeof(h->arch), "qwen3next");
    for (uint64_t i = 0; i < h->n_meta; i++)
        if (strncmp(h->meta[i].key, "qwen35moe.", 10) == 0) {
            char k[GGUF_MAX_KEY_LEN];
            snprintf(k, sizeof(k), "qwen3next.%s", h->meta[i].key + 10);
            snprintf(h->meta[i].key, sizeof(h->meta[i].key), "%s", k);
        }
    char n[96];
    for (int l = 0; l < QL; l++) {
        if (l == 3) continue;   /* the full-attention layer has no v-heads of its own */
        GGUFTensor *t;
        float *src, *dst;
        /* attn_qkv: q and k rows stay; the v rows ([QS] each, after 2 * key_dim). */
#define Q3N_TAKE(suffix) (snprintf(n, sizeof(n), "blk.%d." suffix, l), t = find_mut(h, n), \
                          src = (float *)malloc(t->size_bytes), \
                          memcpy(src, t->data, t->size_bytes), dst = (float *)t->data)
        Q3N_TAKE("attn_qkv.weight");
        q3n_permute_rows(dst, src, 2 * key_dim, QS, QD);
        free(src);
        Q3N_TAKE("attn_gate.weight");
        q3n_permute_rows(dst, src, 0, QS, QD);
        free(src);
        Q3N_TAKE("ssm_dt.bias");
        q3n_permute_rows(dst, src, 0, 1, 1);
        free(src);
        Q3N_TAKE("ssm_a");
        q3n_permute_rows(dst, src, 0, 1, 1);
        free(src);
        /* conv1d: [conv_k, conv_dim], a channel's taps contiguous; the v channels. */
        Q3N_TAKE("ssm_conv1d.weight");
        q3n_permute_rows(dst, src, 2 * key_dim, QS, 4);
        free(src);
        /* ssm_out: [value_dim, QD], row o's columns are the v-heads' outputs. */
        Q3N_TAKE("ssm_out.weight");
        for (int o = 0; o < QD; o++)
            q3n_permute_rows(dst + (size_t)o * value_dim, src + (size_t)o * value_dim, 0, QS, 1);
        free(src);
        /* ssm_beta and ssm_alpha ([QD, Q3N_T] each) into one ssm_ba [QD, 2 * Q3N_T],
         * per q/k-head g the r = 2 beta rows of v-heads 2g, 2g + 1, then their alphas. */
        snprintf(n, sizeof(n), "blk.%d.ssm_beta.weight", l);
        GGUFTensor *tb = find_mut(h, n);
        snprintf(n, sizeof(n), "blk.%d.ssm_alpha.weight", l);
        GGUFTensor *ta = find_mut(h, n);
        float *ba = (float *)malloc(2 * Q3N_T * QD * sizeof(float));
        g_bufs[g_nbufs++] = ba;
        for (int g = 0; g < QG; g++)
            for (int i = 0; i < Q3N_T / QG; i++) {
                const int j = g * (Q3N_T / QG) + i, pj = k_q3n_perm[j];
                memcpy(ba + (size_t)(g * Q3N_T + i) * QD,
                       (const float *)tb->data + (size_t)pj * QD, QD * sizeof(float));
                memcpy(ba + (size_t)(g * Q3N_T + Q3N_T / QG + i) * QD,
                       (const float *)ta->data + (size_t)pj * QD, QD * sizeof(float));
            }
        snprintf(tb->name, sizeof(tb->name), "blk.%d.ssm_ba.weight", l);
        tb->data = ba;
        tb->dims[1] = 2 * Q3N_T;
        tb->size_bytes = 2 * Q3N_T * QD * sizeof(float);
        snprintf(ta->name, sizeof(ta->name), "blk.%d.unused_alpha", l);
#undef Q3N_TAKE
    }
    return h;
}

/* The qwen3next file gives the qwen35moe file's logits, decoding and
 * batched; every tensor used but the renamed alpha. */
static void test_qwen3next_matches_qwen35moe(void) {
    float ref[V], dec[V], rows[V];
    GGUFHeader *hr = build_qwen35moe_nt(1, Q3N_T);
    Loaded Lr;
    const int ref_ok = load(hr, &Lr) == TN_OK && q35_decode_logits(&Lr, ref);
    unload(&Lr, hr);
    TEST_ASSERT(ref_ok, "the qwen35moe reference with 4 value heads runs");
    GGUFHeader *h = build_qwen3next();
    Loaded L;
    TernaryError le = load(h, &L);
    TEST_ASSERT(le == TN_OK && L.mc.q35_block_heads && L.mc.is_moe &&
                    weights_gguf_last_unused_count() == 3,
                "qwen3next loads (block heads, ssm_ba), all used but the 3 renamed alphas");
    if (le != TN_OK) { unload(&L, h); return; }
    float maxr = 0.0f, d1 = INFINITY, d2 = INFINITY;
    for (int v = 0; v < V; v++) maxr = fmaxf(maxr, fabsf(ref[v]));
    if (q35_decode_logits(&L, dec)) {
        d1 = 0.0f;
        for (int v = 0; v < V; v++) d1 = fmaxf(d1, fabsf(dec[v] - ref[v]));
    }
    if (q35_rows_logits(&L, rows)) {
        d2 = 0.0f;
        for (int v = 0; v < V; v++) d2 = fmaxf(d2, fabsf(rows[v] - ref[v]));
    }
    char msg[160];
    snprintf(msg, sizeof(msg), "qwen3next decode matches the permuted qwen35moe (%.3g of %.3g)",
             (double)d1, (double)maxr);
    TEST_ASSERT(maxr > 0.0f && d1 <= 1e-4f * maxr, msg);
    snprintf(msg, sizeof(msg), "qwen3next batched prefill matches the permuted qwen35moe (%.3g)",
             (double)d2);
    TEST_ASSERT(d2 <= 1e-4f * maxr, msg);
    unload(&L, h);
}

/* Writes h's metadata and F32 tensors as a GGUF file at path, for a test
 * that loads through load_gguf_model(). Returns 0 on success. */
static int write_header(const GGUFHeader *h, const char *path) {
    GgufWriter w;
    if (gw_init(&w, path) != 0) return -1;
    gw_kv_str(&w, "general.architecture", h->arch);
    for (uint64_t i = 0; i < h->n_meta; i++) gw_kv_copy(&w, &h->meta[i]);
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        const GGUFTensor *t = &h->tensors[i];
        gw_tensor(&w, t->name, t->n_dims, t->dims, (int)t->type, t->size_bytes);
    }
    gw_begin(&w);
    for (uint64_t i = 0; i < h->n_tensors; i++)
        gw_tensor_data(&w, h->tensors[i].data, h->tensors[i].size_bytes);
    return gw_finish(&w);
}

/* Writes h's tensors [t0, t1) as split k (0-based) of n of a gguf-split
 * file at path: split.no, split.count and split.tensors.count as
 * llama.cpp's gguf-split writes them (u16, u16, i32 in the first file), the
 * model metadata in the first split only. Returns 0 on success. */
static int write_split(const GGUFHeader *h, const char *path, int k, int n, uint64_t t0,
                       uint64_t t1) {
    GgufWriter w;
    if (gw_init(&w, path) != 0) return -1;
    if (k == 0) {
        gw_kv_str(&w, "general.architecture", h->arch);
        for (uint64_t i = 0; i < h->n_meta; i++) gw_kv_copy(&w, &h->meta[i]);
    }
    GGUFMeta m;
    memset(&m, 0, sizeof(m));
    m.val_type = GGUF_VAL_UINT16;
    snprintf(m.key, sizeof(m.key), "split.no");
    m.val.u16 = (uint16_t)k;
    gw_kv_copy(&w, &m);
    snprintf(m.key, sizeof(m.key), "split.count");
    m.val.u16 = (uint16_t)n;
    gw_kv_copy(&w, &m);
    gw_kv_i32(&w, "split.tensors.count", (int32_t)h->n_tensors);
    for (uint64_t i = t0; i < t1; i++) {
        const GGUFTensor *t = &h->tensors[i];
        gw_tensor(&w, t->name, t->n_dims, t->dims, (int)t->type, t->size_bytes);
    }
    gw_begin(&w);
    for (uint64_t i = t0; i < t1; i++)
        gw_tensor_data(&w, h->tensors[i].data, h->tensors[i].size_bytes);
    return gw_finish(&w);
}

/* A file's size in bytes, 0 when it cannot be read. */
static size_t file_bytes(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return 0;
    const long n = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    fclose(f);
    return n > 0 ? (size_t)n : 0;
}

/* A model in two gguf-split files (row 5-105: llama.cpp's -00001-of-00002
 * naming) loads from its first file with every tensor of both and gives
 * the one-file model's logits and its path's size counts both files; the
 * second file missing, or opening the second file, is refused with the
 * reason. */
static void test_split_gguf(void) {
    GGUFHeader *h = build_llama("llama", 0);
    const char *one = tn_test_tmp("split_one.gguf");
    char p1[512], p2[512];
    snprintf(p1, sizeof(p1), "%s", tn_test_tmp("split_m-00001-of-00002.gguf"));
    snprintf(p2, sizeof(p2), "%s", tn_test_tmp("split_m-00002-of-00002.gguf"));
    const uint64_t half = h->n_tensors / 2;
    const int written = write_header(h, one) == 0 && write_split(h, p1, 0, 2, 0, half) == 0 &&
                        write_split(h, p2, 1, 2, half, h->n_tensors) == 0;
    const uint64_t n_all = h->n_tensors;
    free_bufs();
    free(h);
    TEST_ASSERT(written, "one-file and two-split fixtures written");
    if (!written) return;
    static LoadedModel A, B;
    memset(&A, 0, sizeof(A));
    memset(&B, 0, sizeof(B));
    const int la = load_gguf_model(&A, one, false, 8, NULL, false) == TN_OK;
    const int lb = load_gguf_model(&B, p1, false, 8, NULL, false) == TN_OK;
    TEST_ASSERT(la && lb && B.gguf_hdr.n_tensors == n_all && src_model_n_files(B.src) == 2 &&
                    src_model_bytes(B.src) > src_model_bytes(A.src) / 2,
                "the split model loads from its first file with both files' tensors");
    float d = INFINITY;
    if (la && lb) {
        float ra[V];
        const float *lg = NULL;
        for (int pos = 0; pos < 3; pos++)
            lg = transformer_forward(pos + 1, pos, &A.config, &A.weights, A.state, &A.moe_config,
                                     NULL);
        memcpy(ra, lg, sizeof(ra));
        for (int pos = 0; pos < 3; pos++)
            lg = transformer_forward(pos + 1, pos, &B.config, &B.weights, B.state, &B.moe_config,
                                     NULL);
        d = 0.0f;
        for (int v = 0; v < V; v++) d = fmaxf(d, fabsf(lg[v] - ra[v]));
    }
    TEST_ASSERT(d == 0.0f, "the split model gives the one-file model's logits");
    /* Device sizing reads the model's bytes from its path (src_path_bytes):
     * a device with room for split 1 but not both must not fit it, as when
     * only the first file was counted (review w8-models8-3 F7). */
    const size_t s1 = file_bytes(p1), s2 = file_bytes(p2), all = src_path_bytes(p1);
    const double room = (double)s1 + (double)s2 / 2.0;
    TEST_ASSERT(s1 > 0 && s2 > 0 && all == s1 + s2 &&
                    placement_fit_positions(room, (double)s1, 0.0, 1, 256, 256) == 256 &&
                    placement_fit_positions(room, (double)all, 0.0, 1, 256, 256) == 0,
                "the split model's path counts both files: it does not fit room for split 1");
    if (la) loaded_model_free(&A);
    if (lb) loaded_model_free(&B);
    SrcModel *m = NULL;
    TEST_ASSERT(src_model_open(&m, p2) != TN_OK && !m, "the second split alone is refused");
    src_model_close(m);
    m = NULL;
    unlink(p2);
    TEST_ASSERT(src_model_open(&m, p1) != TN_OK && !m, "a split model missing a file is refused");
    src_model_close(m);
    unlink(p1);
    unlink(one);
}

static int ignore_piece(const char *piece, void *ud) {
    (void)piece; (void)ud;
    return 0;
}

/* A greedy, ignore_eos generation on M from token ids, through
 * generate_ex() as the CLI and the sequential server run it. */
static void q35_generate(LoadedModel *M, const int *ids, int n, int max_tokens,
                         GenerationStats *st) {
    static Tokenizer tok;   /* no vocabulary: the prompt is ids, pieces are empty */
    memset(&tok, 0, sizeof(tok));
    tok.bos_token_id = tok.eos_token_id = -1;
    GenerationParams gp;
    gen_params_default(&gp);
    gp.prompt_ids = ids;
    gp.n_prompt_ids = n;
    gp.max_tokens = max_tokens;
    gp.ignore_eos = true;
    gp.sampler.temperature = 0.0f;
    memset(st, 0, sizeof(*st));
    gp.stats = st;
    M->state->current_pos = 0;
    generate_ex(&M->config, &M->weights, M->state, &M->moe_config, &tok, NULL, "", &gp,
                ignore_piece, NULL);
}

/* Batched (two slots of a batch core): A (a 200-token prompt) generates
 * to the state's last position, about 100 steps in, while B (10 tokens,
 * 120 to generate) still decodes beside it. A ends `length` there and B
 * gets all its tokens. (2026-12-02 review: with the context left above
 * the state, A's row past the state failed the whole step, and B with
 * it.) */
static void q35_batched_at_the_cap(LoadedModel *M, const int *ids) {
    static Tokenizer tok;
    memset(&tok, 0, sizeof(tok));
    tok.bos_token_id = tok.eos_token_id = -1;
    static PrefixCache pc;
    prefix_cache_init(&pc, M->state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = 2; o.max_batch_rows = 16; o.groups = 1;
    BatchCore *bc = batch_core_create(&M->config, &M->weights, M->state, &pc, NULL,
                                      &M->moe_config, &tok, NULL, &o);
    TEST_ASSERT(bc != NULL, "qwen35 batch core with 2 slots");
    if (!bc) { prefix_cache_free(&pc); return; }
    static GenerationParams gp[2];
    static GenerationStats st[2];
    static BatchCoreJob jobs[2];
    static atomic_int ab[2];
    for (int i = 0; i < 2; i++) {
        memset(&jobs[i], 0, sizeof(jobs[i]));
        gen_params_default(&gp[i]);
        gp[i].prompt_ids = ids;
        gp[i].n_prompt_ids = i == 0 ? 200 : 10;
        gp[i].max_tokens = i == 0 ? 1000 : 120;
        gp[i].ignore_eos = true;
        gp[i].sampler.temperature = 0.0f;
        memset(&st[i], 0, sizeof(st[i]));
        gp[i].stats = &st[i];
        atomic_store(&ab[i], 0);
        jobs[i].prompt = "";
        jobs[i].gp = &gp[i];
        jobs[i].abort = &ab[i];
        batch_core_add(bc, &jobs[i]);
    }
    int finished = 0;
    for (int it = 0; finished < 2 && it < 10000; it++) {
        batch_core_iterate(bc);
        for (int i = 0; i < 2; i++) jobs[i].out_len = jobs[i].out_pieces = 0;
        while (batch_core_take_done(bc)) finished++;
    }
    for (int i = 0; i < 2; i++) free(jobs[i].out);
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
    TEST_ASSERT(finished == 2 && st[0].finish_reason == GEN_FINISH_LENGTH &&
                    st[0].completion_tokens == M->state->max_seq_len - 200 + 1,
                "batched: the sequence that reaches the state's end finishes `length` there");
    TEST_ASSERT(st[1].finish_reason == GEN_FINISH_LENGTH && st[1].completion_tokens == 120,
                "batched: the other sequence beside it gets all its tokens");
}

/* Qwen4 (qwen4exp, transformer/qwen4.h): the qwen35moe fixture with a
 * shared expert, its layer norms replaced by hyper-connections (4 streams,
 * low rank 4) and an n-gram embedding at layer 1. Two models are checked.
 *
 * Degenerate: every hc up and inject weight 0 and every gamma the qwen35
 * norm's, so each mixer reads sigmoid(0) = 1/2 of the RMS-normed stream and
 * each block adds 2 sigmoid(0) = 1 times its output to every stream: the
 * streams stay equal and the model is the qwen35moe file whose norms are
 * halved (the head's too), with the n-gram value 0. The Gated DeltaNet's
 * output projection is 0 in both (Qwen4 gates its norm with sigmoid(z),
 * Qwen3.5 with SiLU(z)). Its logits must match that file's, one row at a
 * time and in batched rows. With the gate projection 0 and the output
 * projection back, the DeltaNet adds sigmoid(0) = 1/2 of its normed
 * recurrence (SiLU(0) would add nothing), so the logits must move.
 *
 * Live: random hc weights and a live n-gram embedding. Rows and one row at
 * a time must agree; a second sequence from position 0 must repeat the
 * first (the predecessors and the conv history start empty); and the
 * n-gram rows must be the hash llama.cpp's set_input computes (the values
 * below are that formula's, worked in Python). */
static void meta_arch_i32_array(GGUFHeader *h, const char *suffix, const int32_t *v, int n);
enum { Q4HC = 4, Q4LR = 4, Q4NG = 3, Q4PG = 2, Q4NH = (Q4NG - 1) * Q4PG, Q4RD = 8, Q4PV = 7 };
/* The fixture's indexer: heads, key width, budget (cells), block size. */
enum { QSAH = 2, QSAD = 16, QSAK = 4, QSAR = 2 };

static void meta_arch_u64_array(GGUFHeader *h, const char *suffix, const uint64_t *v, int n) {
    const void *buf = meta_array_copy(v, (size_t)n * sizeof(uint64_t));
    GGUFMeta *m = &h->meta[h->n_meta++];
    memset(m, 0, sizeof(*m));
    snprintf(m->key, sizeof(m->key), "%s.%s", h->arch, suffix);
    m->val_type = GGUF_VAL_ARRAY;
    m->val.array.elem_type = GGUF_VAL_UINT64;
    m->val.array.count = (uint64_t)n;
    m->val.array.data = buf;
}

/* Fills tensor `name` of h with v times its fixture pattern, or with c
 * when v is 0. */
static void q4_fill(GGUFHeader *h, const char *name, float v, float c) {
    GGUFTensor *t = find_mut(h, name);
    float *d = (float *)t->data;
    for (size_t k = 0; k < t->size_bytes / sizeof(float); k++)
        d[k] = v != 0.0f ? v * q35_value(name, 0, k) : c;
}

/* A mixer's tensors: norm [hc * QD] (the qwen35 gamma `g` per stream; the
 * degenerate mixer's sigmoid(0) halves it), down [hc * QD][low_rank + inject * hc],
 * up [low_rank][hc * QD]. */
static void q4_mixer_tensors(GGUFHeader *h, const char *prefix, const float *g, int inject,
                             int live) {
    char n[96];
    snprintf(n, sizeof(n), "%s_norm.weight", prefix);
    tensor_f32(h, n, Q4HC * QD, 0);
    float *d = (float *)find_mut(h, n)->data;
    for (int s = 0; s < Q4HC; s++)
        for (int k = 0; k < QD; k++)
            d[s * QD + k] = live ? 1.0f + q35_value(n, s, (size_t)k) : g[k];
    snprintf(n, sizeof(n), inject ? "%s_down_inject.weight" : "%s_down.weight", prefix);
    tensor_f32(h, n, Q4HC * QD, Q4LR + (inject ? Q4HC : 0));
    q4_fill(h, n, 8.0f, 0.0f);
    if (!live && inject) {   /* the inject rows 0 */
        float *dd = (float *)find_mut(h, n)->data;
        memset(dd + (size_t)Q4LR * Q4HC * QD, 0, (size_t)Q4HC * Q4HC * QD * sizeof(float));
    }
    snprintf(n, sizeof(n), "%s_up.weight", prefix);
    tensor_f32(h, n, Q4LR, Q4HC * QD);
    q4_fill(h, n, live ? 20.0f : 0.0f, 0.0f);
}

/* The Gated DeltaNet layers' output (ssm_out) or gate (attn_gate)
 * projections set to 0. */
static void q4_zero_ssm(GGUFHeader *h, const char *what) {
    char n[96];
    for (int l = 0; l < QL; l++) {
        snprintf(n, sizeof(n), "blk.%d.%s.weight", l, what);
        if (find_mut(h, n)) q4_fill(h, n, 0.0f, 0.0f);
    }
}

/* live 0: the degenerate model (ssm_out 0); 1: live; 2: degenerate with
 * attn_gate 0 in place of ssm_out. */
static GGUFHeader *build_qwen4(int live) {
    GGUFHeader *h = build_qwen35moe_nt(1, QT);
    q4_zero_ssm(h, live == 2 ? "attn_gate" : live ? "none" : "ssm_out");
    if (live == 2) live = 0;
    snprintf(h->arch, sizeof(h->arch), "qwen4exp");
    for (uint64_t i = 0; i < h->n_meta; i++)
        if (strncmp(h->meta[i].key, "qwen35moe.", 10) == 0) {
            char k[GGUF_MAX_KEY_LEN];
            snprintf(k, sizeof(k), "qwen4exp.%s", h->meta[i].key + 10);
            snprintf(h->meta[i].key, sizeof(h->meta[i].key), "%s", k);
        }
    meta_arch_u32(h, "hyper_connection.count", Q4HC);
    meta_arch_u32(h, "hyper_connection.low_rank", Q4LR);
    /* The sparse attention's indexer at the full-attention layer 3, with a
     * budget of two blocks of two cells: it picks from position 5 on. */
    const int32_t ratios[QL] = { 0, 0, 0, QSAR };
    meta_arch_i32_array(h, "attention.compress_ratios", ratios, QL);
    meta_arch_u32(h, "attention.indexer.head_count", QSAH);
    meta_arch_u32(h, "attention.indexer.key_length", QSAD);
    meta_arch_u32(h, "attention.indexer.top_k", QSAK);
    tensor_f32(h, "blk.3.indexer.q_proj.weight", QD, QSAH * QSAD);
    q4_fill(h, "blk.3.indexer.q_proj.weight", 20.0f, 0.0f);
    tensor_f32(h, "blk.3.indexer.k_proj.weight", QD, QSAD);
    q4_fill(h, "blk.3.indexer.k_proj.weight", 20.0f, 0.0f);
    tensor_f32(h, "blk.3.indexer.q_norm.weight", QSAD, 0);
    q4_fill(h, "blk.3.indexer.q_norm.weight", 0.0f, 1.0f);
    tensor_f32(h, "blk.3.indexer.k_norm.weight", QSAD, 0);
    q4_fill(h, "blk.3.indexer.k_norm.weight", 0.0f, 1.0f);
    const int32_t ple_layer = 1;
    meta_arch_i32_array(h, "ple.layers", &ple_layer, 1);
    meta_arch_u32(h, "ple.ngram_size", Q4NG);
    meta_arch_u32(h, "ple.heads_per_ngram", Q4PG);
    meta_arch_u32(h, "ple.conv_kernel", 4);
    meta_arch_u32(h, "ple.eos_token_id", 5);
    meta_arch_u32(h, "embedding_length_per_layer_input", Q4RD);
    const uint64_t mult[Q4NG] = { 23703573157769ull, 20109073645365ull, 8052911324071ull };
    const uint64_t voc[Q4NH] = { 7, 5, 3, 2 }, off[Q4NH] = { 0, 7, 12, 15 };
    meta_arch_u64_array(h, "ple.layer_multipliers", mult, Q4NG);
    meta_arch_u64_array(h, "ple.head_offsets", off, Q4NH);
    meta_arch_u64_array(h, "ple.head_vocab_sizes", voc, Q4NH);
    /* The layer norms become the mixers' gammas: the norm tensors are
     * renamed out of the way so the file has none. */
    char n[96], p[64];
    for (int l = 0; l < QL; l++) {
        static const char *const nm[2] = { "attn_norm", "post_attention_norm" };
        static const char *const mx[2] = { "hc_attn", "hc_ffn" };
        for (int i = 0; i < 2; i++) {
            snprintf(n, sizeof(n), "blk.%d.%s.weight", l, nm[i]);
            GGUFTensor *t = find_mut(h, n);
            snprintf(p, sizeof(p), "blk.%d.%s", l, mx[i]);
            q4_mixer_tensors(h, p, (const float *)t->data, 1, live);
            snprintf(t->name, sizeof(t->name), "unused.%d.%d", l, i);
        }
    }
    GGUFTensor *on = find_mut(h, "output_norm.weight");
    q4_mixer_tensors(h, "output_hc", (const float *)on->data, 0, live);
    snprintf(on->name, sizeof(on->name), "unused.output_norm");
    tensor_f32(h, "per_layer_token_embd.weight", Q4RD, 17 + Q4PV);
    q4_fill(h, "per_layer_token_embd.weight", 20.0f, 0.0f);
    tensor_f32(h, "blk.1.ple_key.weight", Q4NH * Q4RD, Q4HC * QD);
    q4_fill(h, "blk.1.ple_key.weight", 20.0f, 0.0f);
    tensor_f32(h, "blk.1.ple_value.weight", Q4NH * Q4RD, QD);
    q4_fill(h, "blk.1.ple_value.weight", live ? 20.0f : 0.0f, 0.0f);
    static const char *const pn[3] = { "key", "query", "conv" };
    for (int i = 0; i < 3; i++) {
        snprintf(n, sizeof(n), "blk.1.ple_norm_%s.weight", pn[i]);
        tensor_f32(h, n, Q4HC * QD, 0);
        q4_fill(h, n, 0.0f, 1.0f);
    }
    tensor_f32(h, "blk.1.ple_conv1d.weight", 4, Q4HC * QD);
    q4_fill(h, "blk.1.ple_conv1d.weight", 20.0f, 0.0f);
    return h;
}

/* Logits after each of tokens[0..n) (n <= 16) one at a time (rows 0) or
 * as one batched call (rows 1, every row's logits), positions 0..n-1,
 * twice from position 0 when twice. 0 when it did not run. */
/* q4_logits' pool (NULL: everything inline). */
static ThreadPool *g_q4_tp;

static int q4_logits(Loaded *L, const int *tokens, int n, int rows, int twice, float *out) {
    RunState s;
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    int ok = 0;
    L->cfg.seq_len = 16;
    if (run_state_alloc_ex(&s, &L->cfg, 16, true) == TN_OK &&
        q35_run_state_alloc(&s, &L->cfg, &L->mc, 16) == TN_OK &&
        spec_batch_scratch_alloc(&sb, &L->cfg, n) == TN_OK) {
        ok = 1;
        for (int pass = 0; pass <= twice && ok; pass++) {
            sw_init(&s.sw, 16, 0);
            if (rows) {
                int pos[16];
                RunState *st[16];
                for (int k = 0; k < n; k++) { pos[k] = k; st[k] = &s; }
                ok = transformer_forward_multi_ex(tokens, pos, st, n, NULL, &L->cfg, &L->w, &sb,
                                                  &L->mc, g_q4_tp, out) == TN_OK;
                continue;
            }
            for (int k = 0; k < n && ok; k++) {
                const float *lg = transformer_forward(tokens[k], k, &L->cfg, &L->w, &s, &L->mc,
                                                      NULL);
                ok = lg != NULL;
                if (ok) memcpy(out + (size_t)k * V, lg, V * sizeof(float));
            }
        }
        q35_run_state_free(&s, &L->cfg, &L->mc);
    }
    spec_batch_scratch_free(&sb);
    run_state_free(&s);
    return ok;
}

static float q4_max_diff(const float *a, const float *b, int n, float *mx) {
    float d = 0.0f;
    for (int i = 0; i < n; i++) {
        d = fmaxf(d, fabsf(a[i] - b[i]));
        *mx = fmaxf(*mx, fabsf(b[i]));
    }
    return d;
}

/* Qwen4 drafts (ROADMAP 3.7): three rows at positions 3-5 after a decode
 * row at 2, armed in the state's rollback record and settled at keep 0..3,
 * leave the next row's logits as a state that ran only the kept rows (in
 * one rows call, as the verifier's step runs them) leaves them: the
 * layers' record and the n-gram embedding's both undo. Returns the largest
 * difference over the four keeps relative to the largest logit, or
 * INFINITY when a call failed. */
static float q4_rollback_diff(Loaded *L) {
    static const int toks[6] = { 1, 4, 2, 5, 3, 0 };   /* V = 6 tokens */
    float worst = 0.0f;
    L->cfg.seq_len = 8;
    for (int keep = 0; keep <= 3; keep++) {
        RunState a, b;
        SpecBatchScratch sb;
        memset(&sb, 0, sizeof(sb));
        float want[V], got[V], lg[4 * V];
        int ok = run_state_alloc_ex(&a, &L->cfg, 8, true) == TN_OK &&
                 q35_run_state_alloc(&a, &L->cfg, &L->mc, 8) == TN_OK &&
                 run_state_alloc_ex(&b, &L->cfg, 8, true) == TN_OK &&
                 q35_run_state_alloc(&b, &L->cfg, &L->mc, 8) == TN_OK &&
                 spec_batch_scratch_alloc(&sb, &L->cfg, 4) == TN_OK &&
                 q35_rollback_reserve(&b, &L->cfg, &L->mc, 4) == TN_OK &&
                 qwen4_rollback_reserve(&b, L->w.q4, &L->cfg) == TN_OK;
        sw_init(&a.sw, 8, 0);
        sw_init(&b.sw, 8, 0);
        int pos[4] = { 2, 3, 4, 5 };
        RunState *sa[4] = { &a, &a, &a, &a }, *st[4] = { &b, &b, &b, &b };
        for (int p = 0; ok && p < 2; p++)
            ok = transformer_forward(toks[p], p, &L->cfg, &L->w, &a, &L->mc, NULL) &&
                 transformer_forward(toks[p], p, &L->cfg, &L->w, &b, &L->mc, NULL);
        ok = ok && transformer_forward_multi_ex(toks + 2, pos, sa, keep + 1, NULL, &L->cfg, &L->w,
                                                &sb, &L->mc, NULL, lg) == TN_OK;
        ok = ok && q35_rollback_arm(&b, 3, 3) == 3 &&
             transformer_forward_multi_ex(toks + 2, pos, st, 4, NULL, &L->cfg, &L->w, &sb,
                                          &L->mc, NULL, lg) == TN_OK;
        if (ok) qwen35_rollback_settle(&b, &L->cfg, &L->mc, keep);
        const float *la = ok ? transformer_forward(2, 3 + keep, &L->cfg, &L->w, &a, &L->mc, NULL)
                             : NULL;
        if (la) memcpy(want, la, sizeof(want));
        const float *lb = la ? transformer_forward(2, 3 + keep, &L->cfg, &L->w, &b, &L->mc, NULL)
                             : NULL;
        if (lb) memcpy(got, lb, sizeof(got));
        float mx = 0.0f;
        const float d = lb ? q4_max_diff(want, got, V, &mx) : INFINITY;
        const float rel = lb && mx > 0.0f ? d / mx : INFINITY;
        if (rel > worst) worst = rel;
        q35_run_state_free(&a, &L->cfg, &L->mc);
        q35_run_state_free(&b, &L->cfg, &L->mc);
        spec_batch_scratch_free(&sb);
        run_state_free(&a);
        run_state_free(&b);
    }
    return worst;
}

/* Qwen4's sparse attention (transformer/qwen4_qsa.h) against a scalar
 * reference written from llama.cpp's build_qsa_sel and set_input_kpool: a
 * block's pooled key is the mean of its raw keys, normed and rotated at its
 * first cell; a query scores each complete block by its rectified head
 * dot products and keeps the QSAK / QSAR best (ties to the earlier block)
 * plus the incomplete tail. Raw keys go in at 13 positions and every
 * position's pick must be the reference's; then positions 6-9 are written
 * again with other keys, as a rejected draft's rows are, and the picks must
 * follow the new keys. A zero query ties every block: the earliest win. */
static void ref_rope_neox(float *v, int hd, int pos, float theta);

static int ref_qsa_pick(const float *raw, const float *q, int pos, int *sel) {
    const int nv = (pos + 1) / QSAR, n_top = QSAK / QSAR;
    float score[16], one[QSAD];
    for (int i = 0; i < QSAD; i++) one[i] = 1.0f;
    if (nv <= n_top) return 0;
    for (int b = 0; b < nv; b++) {
        float pk[QSAD] = { 0 };
        for (int m = 0; m < QSAR; m++)
            for (int i = 0; i < QSAD; i++) pk[i] += raw[(b * QSAR + m) * QSAD + i];
        for (int i = 0; i < QSAD; i++) pk[i] /= (float)QSAR;
        ref_rmsnorm(pk, pk, one, QSAD);
        ref_rope_neox(pk, QSAD, b * QSAR, 10000.0f);
        score[b] = 0.0f;
        for (int h = 0; h < QSAH; h++) {
            float d = 0.0f;
            for (int i = 0; i < QSAD; i++) d += q[h * QSAD + i] * pk[i];
            score[b] += fmaxf(d, 0.0f) / sqrtf((float)QSAD);
        }
    }
    int taken[16] = { 0 }, n = 0;
    for (int t = 0; t < n_top; t++) {
        int best = -1;
        for (int b = 0; b < nv; b++)
            if (!taken[b] && (best < 0 || score[b] > score[best])) best = b;
        taken[best] = 1;
    }
    for (int b = 0; b < nv; b++)
        for (int m = 0; taken[b] && m < QSAR; m++) sel[n++] = b * QSAR + m;
    for (int c = nv * QSAR; c <= pos; c++) sel[n++] = c;
    return n;
}

static void test_qwen4_sparse_attention_pick(void) {
    enum { P = 13 };
    Config cfg;
    MoEConfig mc;
    RunState s;
    memset(&cfg, 0, sizeof(cfg));
    memset(&mc, 0, sizeof(mc));
    memset(&s, 0, sizeof(s));
    cfg.n_layers = QL;
    mc.has_linear_attn = 1;
    mc.full_attention_interval = 4;
    mc.attn_rope_dim = QSAD;
    mc.qsa_heads = QSAH; mc.qsa_dim = QSAD; mc.qsa_top_k = QSAK; mc.qsa_ratio = QSAR;
    s.max_seq_len = 16;
    float freq[QSAD / 2], ones[QSAD], raw[P * QSAD], q[QSAH * QSAD], scratch[32];
    rope_precompute_freqs(freq, QSAD, 10000.0f);
    for (int i = 0; i < QSAD; i++) ones[i] = 1.0f;
    s.q35_rope_freq = freq;
    s.q4_qsa = (float *)calloc(qwen4_qsa_floats(&cfg, &mc, 16), sizeof(float));
    Qwen4Indexer ix;
    memset(&ix, 0, sizeof(ix));
    ix.k_norm = ones;
    for (int i = 0; i < P * QSAD; i++) raw[i] = q35_value("qsa_raw", 0, (size_t)i);
    for (int i = 0; i < QSAH * QSAD; i++) q[i] = q35_value("qsa_q", 0, (size_t)i);
    int bad = 0, sparse = 0;
    for (int round = 0; round < 3; round++) {
        /* Round 1 rewrites positions 6-9; round 2 asks with a zero query. */
        if (round == 1)
            for (int i = 6 * QSAD; i < 10 * QSAD; i++) raw[i] = q35_value("qsa_redo", 0, (size_t)i);
        if (round == 2) memset(q, 0, sizeof(q));
        for (int p = round == 1 ? 6 : 0; round < 2 && p < (round ? 10 : P); p++)
            qwen4_qsa_store(&s, &mc, &ix, 3, raw + p * QSAD, p, 1e-5f);
        for (int p = 0; p < P; p++) {
            int got[QSAK + QSAR], want[QSAK + QSAR];
            const int ng = qwen4_qsa_pick(&s, &mc, 3, q, p, scratch, got);
            const int nw = ref_qsa_pick(raw, q, p, want);
            sparse += ng > 0;
            bad += ng != nw || memcmp(got, want, (size_t)nw * sizeof(int)) != 0;
            if (round == 2 && p == 6) bad += ng != 5 || got[0] != 0 || got[3] != 3 || got[4] != 6;
        }
    }
    char msg[160];
    snprintf(msg, sizeof(msg), "sparse attention picks = the reference at 3 x 13 positions "
             "(%d differ, %d sparse)", bad, sparse);
    TEST_ASSERT(bad == 0 && sparse == 3 * (P - 5), msg);
    free(s.q4_qsa);
}

/* The indexer leaves the logits of positions below its budget bit for bit
 * those of the same file without an indexer (dense attention; the fixture
 * picks from position 5, nv = 3 blocks of 2 over a budget of 2), and moves
 * them from there on; rows and one row at a time agree past the budget. */
static void test_qwen4_sparse_matches_dense_below_budget(void) {
    enum { N = 9 };
    static const int toks[N] = { 1, 2, 3, 4, 0, 5, 2, 1, 3 };
    float lg[2][N * V], rows[N * V];
    int ok = 1;
    for (int with = 0; with < 2; with++) {
        GGUFHeader *h = build_qwen4(1);
        if (!with) {
            char k[96];
            snprintf(k, sizeof(k), "%s.attention.compress_ratios", h->arch);
            GGUFMeta *m = (GGUFMeta *)gguf_meta_find(h, k);
            memset((void *)(uintptr_t)m->val.array.data, 0, QL * sizeof(int32_t));
        }
        Loaded L;
        ok &= load(h, &L) == TN_OK && (L.mc.qsa_ratio == (with ? QSAR : 0));
        ok = ok && q4_logits(&L, toks, N, 0, 0, lg[with]) &&
             (!with || q4_logits(&L, toks, N, 1, 0, rows));
        unload(&L, h);
    }
    const size_t below = 5 * V * sizeof(float);
    float mx = 0.0f, dpast = 0.0f, drows = 0.0f;
    if (ok) {
        dpast = q4_max_diff(lg[1] + 5 * V, lg[0] + 5 * V, (N - 5) * V, &mx);
        drows = q4_max_diff(rows, lg[1], N * V, &mx);
    }
    char msg[200];
    snprintf(msg, sizeof(msg), "qwen4exp with an indexer: positions 0-4 bit-identical to dense, "
             "5-8 moved by %.3g, rows vs one row %.3g of %.3g", (double)dpast, (double)drows,
             (double)mx);
    TEST_ASSERT(ok && memcmp(lg[0], lg[1], below) == 0 && dpast > 1e-4f * mx &&
                    drows <= 1e-5f * mx, msg);
}

/* Qwen4's MTP sidecar (gguf_qwen4_mtp_view): a live qwen4exp fixture made
 * into the sidecar's shape (block_count QL + 1, nextn_predict_layers 1,
 * the full-attention layer QL - 1's tensors as blk.QL.*, the head mixer as
 * blk.QL.nextn.hc_head_*, the other layers' tensors dropped, the n-gram
 * embedding's metadata gone) loads as a one-layer full-attention Qwen4
 * with the block's eh_proj and norms, and its rows run; a trunk file is
 * left as it is. */
static void test_qwen4_mtp_sidecar(void) {
    GGUFHeader *h = build_qwen4(1);
    TEST_ASSERT(gguf_qwen4_mtp_view(h) == 0, "a trunk file is not an MTP block");
    char n[GGUF_MAX_KEY_LEN];
    const char *pre = "blk.3.";
    uint64_t w = 0;
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        GGUFTensor *x = &h->tensors[i];
        if ((strncmp(x->name, "blk.", 4) == 0 && strncmp(x->name, pre, strlen(pre)) != 0) ||
            strncmp(x->name, "unused.", 7) == 0 || strncmp(x->name, "per_layer_", 10) == 0)
            continue;
        if (strncmp(x->name, "output_hc_", 10) == 0)
            snprintf(n, sizeof(n), "blk.%d.nextn.hc_head_%s", QL, x->name + 10);
        else if (strncmp(x->name, pre, strlen(pre)) == 0)
            snprintf(n, sizeof(n), "blk.%d.%s", QL, x->name + strlen(pre));
        else
            snprintf(n, sizeof(n), "%s", x->name);
        h->tensors[w] = *x;
        snprintf(h->tensors[w].name, sizeof(h->tensors[w].name), "%s", n);
        w++;
    }
    h->n_tensors = w;
    for (uint64_t i = 0; i < h->n_meta; i++)
        if (strstr(h->meta[i].key, ".ple.")) snprintf(h->meta[i].key, GGUF_MAX_KEY_LEN, "x.%llu",
                                                      (unsigned long long)i);
    snprintf(n, sizeof(n), "%s.block_count", h->arch);
    GGUFMeta *bc = (GGUFMeta *)gguf_meta_find(h, n);
    TEST_ASSERT(bc != NULL, "the fixture has a block_count");
    if (bc) bc->val.u32 = QL + 1;
    meta_arch_u32(h, "nextn_predict_layers", 1);
    /* The sidecar's compress_ratios hold its one layer's (the real file's
     * [4]): the trunk's last entry. */
    snprintf(n, sizeof(n), "%s.attention.compress_ratios", h->arch);
    GGUFMeta *cr = (GGUFMeta *)gguf_meta_find(h, n);
    if (cr) {
        cr->val.array.data = (const char *)cr->val.array.data + (QL - 1) * sizeof(int32_t);
        cr->val.array.count = 1;
    }
    snprintf(n, sizeof(n), "blk.%d.nextn.eh_proj.weight", QL);
    tensor_f32(h, n, 2 * QD, QD);
    q4_fill(h, n, 20.0f, 0.0f);
    snprintf(n, sizeof(n), "blk.%d.nextn.enorm.weight", QL);
    tensor_f32(h, n, QD, 0);
    q4_fill(h, n, 0.0f, 1.0f);
    snprintf(n, sizeof(n), "blk.%d.nextn.hnorm.weight", QL);
    tensor_f32(h, n, Q4HC * QD, 0);
    q4_fill(h, n, 0.0f, 1.0f);
    TEST_ASSERT(gguf_qwen4_mtp_view(h) == 1, "the sidecar's header becomes a one-layer model");
    Loaded L;
    const TernaryError le = load(h, &L);
    char msg[200];
    snprintf(msg, sizeof(msg), "the MTP block loads: one full-attention layer with its indexer, "
             "eh_proj and its norms, nothing left unused (%d)", weights_gguf_last_unused_count());
    TEST_ASSERT(le == TN_OK && L.cfg.n_layers == 1 && L.w.q4 && L.w.q4->ple_layer < 0 &&
                    L.w.q4->mtp_eh && L.w.q4->mtp_enorm && L.w.q4->mtp_hnorm &&
                    L.mc.qsa_ratio == QSAR && L.w.q4->qsa && L.w.q4->qsa[0].k_proj &&
                    q35_layer_is_full_attn(&L.mc, 0) && weights_gguf_last_unused_count() == 0,
                msg);
    if (le == TN_OK) {
        RunState s;
        SpecBatchScratch sb;
        memset(&sb, 0, sizeof(sb));
        L.cfg.seq_len = 8;
        static float hin[2][Q4HC * QD], hout[2][Q4HC * QD];
        for (int i = 0; i < Q4HC * QD; i++) hin[0][i] = hin[1][i] = 0.01f * (float)(i % 7);
        int ok = run_state_alloc_ex(&s, &L.cfg, 8, true) == TN_OK &&
                 q35_run_state_alloc(&s, &L.cfg, &L.mc, 8) == TN_OK &&
                 spec_batch_scratch_alloc(&sb, &L.cfg, 2) == TN_OK;
        if (ok) {
            sw_init(&s.sw, 8, 0);
            const int toks[2] = { 1, 3 }, pos[2] = { 0, 1 };
            RunState *st[2] = { &s, &s };
            ok = qwen4_mtp_rows(toks, &hin[0][0], &hout[0][0], st, pos, 2, &sb, &L.cfg, &L.w,
                                &L.mc, NULL) == TN_OK;
            for (int i = 0; ok && i < 2 * QD; i++) ok = isfinite(sb.x[i]);
            ok = ok && memcmp(hin, hout, sizeof(hin)) != 0;
        }
        TEST_ASSERT(ok, "the MTP block's rows run: finite head inputs, streams of its own");
        q35_run_state_free(&s, &L.cfg, &L.mc);
        spec_batch_scratch_free(&sb);
        run_state_free(&s);
    }
    unload(&L, h);
}

static void test_qwen4_hyper_connections_and_ngrams(void) {
    const int toks[3] = { 1, 2, 3 };
    float ref[3 * V], one[3 * V], rows[3 * V];
    char msg[200];

    /* The reference: qwen35moe (shared) with its norms halved. */
    GGUFHeader *hr = build_qwen35moe_nt(1, QT);
    q4_zero_ssm(hr, "ssm_out");
    for (uint64_t i = 0; i < hr->n_tensors; i++) {
        GGUFTensor *t = &hr->tensors[i];
        if (!strstr(t->name, "attn_norm.weight") && !strstr(t->name, "post_attention_norm") &&
            strcmp(t->name, "output_norm.weight") != 0)
            continue;
        for (size_t k = 0; k < t->size_bytes / sizeof(float); k++) ((float *)t->data)[k] *= 0.5f;
    }
    Loaded Lr;
    const int ref_ok = load(hr, &Lr) == TN_OK && q4_logits(&Lr, toks, 3, 0, 0, ref);
    unload(&Lr, hr);
    TEST_ASSERT(ref_ok, "the qwen35moe reference with halved norms runs");

    float degen[3 * V];
    for (int live = 0; live < 3; live++) {
        GGUFHeader *h = build_qwen4(live);
        Loaded L;
        TernaryError le = load(h, &L);
        snprintf(msg, sizeof(msg), "qwen4exp (%s) loads: hc, the n-gram embedding at layer 1, "
                 "the file's context past the indexer budget (%d), unused: the 9 renamed norms "
                 "only", live == 1 ? "live" : "degenerate", L.cfg.seq_len);
        TEST_ASSERT(le == TN_OK && L.w.q4 && L.w.q4->ple_layer == 1 && L.cfg.seq_len == 4096 &&
                        !L.w.rms_final_weight && weights_gguf_last_unused_count() == 2 * QL + 1,
                    msg);
        if (le != TN_OK) { unload(&L, h); continue; }
        const int ok1 = q4_logits(&L, toks, 3, 0, 0, one);
        const int okr = q4_logits(&L, toks, 3, 1, 0, rows);
        float mx = 0.0f;
        if (live == 2) {
            const float dg = ok1 ? q4_max_diff(one, degen, 3 * V, &mx) : 0.0f;
            snprintf(msg, sizeof(msg), "the DeltaNet's sigmoid(0) gate passes half its normed "
                     "recurrence: the logits move by %.3g of %.3g", (double)dg, (double)mx);
            TEST_ASSERT(dg > 1e-3f * mx, msg);
        } else if (!live) {
            memcpy(degen, one, sizeof(degen));
            const float d1 = ok1 ? q4_max_diff(one, ref, 3 * V, &mx) : INFINITY;
            const float dr = okr ? q4_max_diff(rows + 2 * V, ref + 2 * V, V, &mx) : INFINITY;
            snprintf(msg, sizeof(msg), "degenerate qwen4exp = qwen35moe with halved norms: one "
                     "row %.3g, rows %.3g of %.3g", (double)d1, (double)dr, (double)mx);
            TEST_ASSERT(mx > 0.0f && d1 <= 1e-5f * mx && dr <= 1e-5f * mx, msg);
        } else {
            const float dr = ok1 && okr ? q4_max_diff(rows, one, 3 * V, &mx) : INFINITY;
            const float dref = ok1 ? q4_max_diff(one, ref, 3 * V, &mx) : 0.0f;
            snprintf(msg, sizeof(msg), "live qwen4exp: rows = one row at a time (%.3g of %.3g), "
                     "and differs from the reference (%.3g)", (double)dr, (double)mx,
                     (double)dref);
            TEST_ASSERT(mx > 0.0f && dr <= 1e-5f * mx && dref > 1e-2f * mx, msg);
            /* Token 3 after 2, 1; token 1 at the start (EOS in both slots);
             * token 2 after EOS (5) then 1: the EOS cuts the 3-gram. */
            static const int prev[3][2] = { { 2, 1 }, { -1, -1 }, { 5, 1 } };
            static const int tok[3] = { 3, 1, 2 };
            static const uint64_t want[3][Q4NH] = { { 5, 8, 14, 15 }, { 5, 8, 12, 16 },
                                                    { 5, 8, 13, 15 } };
            int hash_ok = 1;
            for (int c = 0; c < 3; c++) {
                uint64_t got[Q4NH];
                qwen4_ngram_rows(got, tok[c], prev[c], L.w.q4);
                hash_ok &= memcmp(got, want[c], sizeof(got)) == 0;
            }
            TEST_ASSERT(hash_ok, "the n-gram rows are llama.cpp's hash (2- and 3-grams, EOS and "
                                 "the sequence start cut the window)");
            float again[3 * V];
            const int ok2 = q4_logits(&L, toks, 3, 0, 1, again);
            TEST_ASSERT(ok2 && memcmp(again, one, sizeof(one)) == 0,
                        "a second sequence from position 0 repeats the first (n-gram state "
                        "cleared)");
            /* The rows' per-row steps (the mixers, the combines, the
             * DeltaNet's gated norm) on a pool: the same bits. */
            float pooled[3 * V];
            g_q4_tp = threadpool_create(3);
            const int okp = g_q4_tp && q4_logits(&L, toks, 3, 1, 0, pooled);
            threadpool_destroy(g_q4_tp);
            g_q4_tp = NULL;
            TEST_ASSERT(okp && memcmp(pooled, rows, sizeof(rows)) == 0,
                        "live qwen4exp: rows on a 3-thread pool = rows inline, bit for bit");
            const float rd = q4_rollback_diff(&L);
            snprintf(msg, sizeof(msg), "live qwen4exp: draft rows settled at 0-3 kept leave "
                     "the state of the kept rows alone (layers and n-gram embedding; %.3g of "
                     "the largest logit)", (double)rd);
            TEST_ASSERT(transformer_spec_rollback(&L.mc) && rd <= 1e-5f, msg);
        }
        unload(&L, h);
    }
}


/* Qwen3.5's context is the one the KV sizer picks (select_kv_strategy,
 * here --ctx-size 300 through kv_strategy_set_options), and the state holds
 * exactly that many positions: a prompt longer than it is refused, a
 * generation ends `length` at its end. (2026-12-02 review: the context
 * stayed 4096 above a smaller state, a 400-token prompt wrote past the KV
 * cache, ASan heap-buffer-overflow in q35_full_store.) */
static void test_qwen35_context_is_the_state(void) {
    enum { CAP = 300 };
    GGUFHeader *h = build_qwen35(0);
    const char *path = tn_test_tmp("qwen35_ctx.gguf");
    static LoadedModel M;
    memset(&M, 0, sizeof(M));
    KVStrategyOptions ko = { CAP, 0.0f, KV_TYPE_F32, NULL, 0 };
    kv_strategy_set_options(&ko);
    const int ok = write_header(h, path) == 0 &&
                   load_gguf_model(&M, path, true, 0, NULL, false) == TN_OK;
    kv_strategy_set_options(NULL);
    free_bufs();
    free(h);
    TEST_ASSERT(ok, "qwen35 file written and loaded with --ctx-size 300");
    if (!ok) { unlink(path); return; }
    TEST_ASSERT(M.state->max_seq_len == CAP && M.config.seq_len == CAP,
                "the sizer's 300-position context is the model's and its state's");
    static int ids[CAP + 100];
    for (int i = 0; i < CAP + 100; i++) ids[i] = 1 + i % (V - 1);
    GenerationStats st;
    q35_generate(&M, ids, 10, 1000, &st);
    TEST_ASSERT(st.finish_reason == GEN_FINISH_LENGTH && st.completion_tokens == CAP - 10 + 1,
                "a generation ends `length` at the state's last position");
    q35_generate(&M, ids, CAP + 100, 4, &st);
    TEST_ASSERT(st.finish_reason == GEN_FINISH_ERROR && st.prompt_tokens == 0 &&
                    st.completion_tokens == 0, "a 400-token prompt is refused");
    q35_batched_at_the_cap(&M, ids);
    loaded_model_free(&M);
    unlink(path);

    /* No fixed ceiling under the sizer: 2.4M positions of this shape (256
     * bytes each, 614 MB, lazily committed) are past the 600 MB the state
     * once kept to, and the state takes them when the sizer allows them. */
    enum { BIG = 2400000 };
    h = build_qwen35(0);
    meta_arch_u32(h, "context_length", BIG);
    memset(&M, 0, sizeof(M));
    ko.ctx_size = BIG;
    kv_strategy_set_options(&ko);
    const int ok2 = write_header(h, path) == 0 &&
                    load_gguf_model(&M, path, true, 0, NULL, false) == TN_OK;
    kv_strategy_set_options(NULL);
    free_bufs();
    free(h);
    if (ok2 && M.config.seq_len < BIG) {
        printf("  (skip: the sizer gives this host %d of %d positions)\n", M.config.seq_len, BIG);
    } else {
        char msg[160];
        snprintf(msg, sizeof(msg), "a 2.4M-position context past the old 600 MB ceiling: "
                 "state %d, context %d", ok2 ? M.state->max_seq_len : -1,
                 ok2 ? M.config.seq_len : -1);
        TEST_ASSERT(ok2 && M.state->max_seq_len == BIG, msg);
    }
    if (ok2) loaded_model_free(&M);
    unlink(path);
}

/* ── Q8_0 projections stay zero-copy ──────────────────────────────────── */

static uint16_t f32_to_f16(float f) {   /* round to nearest, normal range only */
    uint32_t u; memcpy(&u, &f, 4);
    uint32_t sign = (u >> 16) & 0x8000u, e = (u >> 23) & 0xFFu, m = u & 0x7FFFFFu;
    if (e < 113) return (uint16_t)sign;
    uint32_t h = sign | ((e - 112) << 10) | (m >> 13);
    if (m & 0x1000u) h++;
    return (uint16_t)h;
}

/* Re-encode an F32 tensor as F16. */
static void to_f16(GGUFHeader *h, const char *name) {
    GGUFTensor *t = find_mut(h, name);
    const float *f = (const float *)t->data;
    size_t n = t->size_bytes / sizeof(float);
    uint16_t *b = (uint16_t *)malloc(n * 2);
    g_bufs[g_nbufs++] = b;
    for (size_t i = 0; i < n; i++) b[i] = f32_to_f16(f[i]);
    t->type = GGUF_TYPE_F16;
    t->data = b;
    t->size_bytes = n * 2;
}

/* An F32 or F16 head widened to BF16 rounds to nearest even, not by
 * truncation (2026-12-03: truncated, mamba2-130m F32 scored +0.19% PPL
 * against llama.cpp and flipped greedy tokens). output.weight's first
 * values: 1 + 3 * 2^-9 has its low half above the midpoint and rounds up
 * to 1 + 2^-7 (0x3F81; truncated, 0x3F80); 1 + 2^-8 is a tie that stays at
 * the even 1.0. A tied F32 embedding and an F16 output round the same. */
/* An F16 router (ffn_gate_inp of Qwen1.5-MoE's F16 conversion) loads as
 * F32 with its F16 values, and routes as the F32 one: the router of
 * test_mixtral_loads_and_routes is exact in F16. It was refused ("must be
 * F32") before 2026-12-03. */
static void test_f16_router_loads(void) {
    GGUFHeader *h = build_mixtral(4, 2);
    float *router = (float *)find_mut(h, "blk.0.ffn_gate_inp.weight")->data;
    static const float c[4] = { 0.125f, 0.5f, -0.375f, 0.25f };
    for (int e = 0; e < 4; e++)
        for (int i = 0; i < D; i++) router[e * D + i] = c[e];
    to_f16(h, "blk.0.ffn_gate_inp.weight");
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_OK, "a Mixtral-shaped llama with an F16 router loads");
    if (!L.w.moe_gate_w || !L.w.moe_gate_w[0]) {
        TEST_ASSERT(0, "F16 router loaded");
        unload(&L, h);
        return;
    }
    const float *r = (const float *)L.w.moe_gate_w[0];
    int same = 1;
    for (int e = 0; e < 4; e++)
        for (int i = 0; i < D; i++) same &= r[e * D + i] == c[e];
    TEST_ASSERT(same, "the router is decoded to F32 with its F16 values");
    float x[8], scores[4], sel_sc[2];
    int sel[2];
    for (int i = 0; i < D; i++) x[i] = 1.0f;
    const MoERouterOpts o = { L.mc.expert_gating_func, L.mc.expert_weights_norm,
                              L.mc.expert_weights_scale, NULL, NULL, 0, 0 };
    moe_router_forward_opts(scores, sel, sel_sc, x, r, D, 4, 2, &o, NULL);
    TEST_ASSERT(sel[0] == 1 && sel[1] == 3, "the F16 router picks experts 1 and 3");
    unload(&L, h);
}

static void test_bf16_head_rounds_to_nearest(void) {
    for (int c = 0; c < 3; c++) {
        GGUFHeader *h = build_llama("llama", 0);
        const char *name = c == 1 ? "token_embd.weight" : "output.weight";
        if (c != 1) tensor_f32(h, "output.weight", D, V);
        float *f = (float *)find_mut(h, name)->data;
        f[0] = 1.0f + 3.0f / 512.0f;
        f[1] = 1.0f + 1.0f / 256.0f;
        if (c == 2) to_f16(h, name);
        Loaded L;
        const int loaded = load(h, &L) == TN_OK;
        const uint16_t *b = loaded ? (L.w.wcls ? L.w.wcls : L.w.token_embedding_table) : NULL;
        /* F16 holds 1 + 3 * 2^-9 exactly too, so the same words come out. */
        TEST_ASSERT(b && b[0] == 0x3F81 && b[1] == 0x3F80,
                    c == 0 ? "an F32 output head rounds to nearest even in BF16"
                    : c == 1 ? "a tied F32 embedding head rounds to nearest even in BF16"
                             : "an F16 output head rounds to nearest even in BF16");
        unload(&L, h);
    }
}

/* Re-encode an F32 tensor as Q8_0 and store the decoded values back into
 * its F32 buffer (the reference then uses exactly the quantized weights). */
static void to_q8_0(GGUFHeader *h, const char *name) {
    GGUFTensor *t = find_mut(h, name);
    float *f = (float *)t->data;
    size_t n = t->dims[0] * t->dims[1], nb = n / 32;
    uint8_t *q = (uint8_t *)malloc(nb * 34);
    g_bufs[g_nbufs++] = q;
    for (size_t b = 0; b < nb; b++) {
        float amax = 0.0f;
        for (int i = 0; i < 32; i++) if (fabsf(f[b * 32 + i]) > amax) amax = fabsf(f[b * 32 + i]);
        uint16_t dh = f32_to_f16(amax / 127.0f);
        memcpy(q + b * 34, &dh, 2);
        float d = 0.0f;
        {   /* decode the stored half */
            uint32_t e = (dh >> 10) & 0x1F, m = dh & 0x3FF, u = e ? (((e + 112) << 23) | (m << 13)) : 0;
            memcpy(&d, &u, 4);
        }
        for (int i = 0; i < 32; i++) {
            int v = d > 0.0f ? (int)lroundf(f[b * 32 + i] / d) : 0;
            if (v > 127) v = 127;
            if (v < -127) v = -127;
            q[b * 34 + 2 + i] = (uint8_t)(int8_t)v;
            f[b * 32 + i] = (float)v * d;
        }
    }
    /* the F32 copy stays in g_bufs for the reference; point the tensor at Q8_0 */
    t->type = GGUF_TYPE_Q8_0;
    t->data = q;
    t->size_bytes = nb * 34;
}

static void test_q8_0_projections_zero_copy(void) {
    D = 32;
    /* The GGUF rows: the 16-row form has a test of its own below. */
    setenv("DAVROS_Q8_R16", "0", 1);
    GGUFHeader *h = build_llama("llama", 0);
    static const char *const proj[] = { "blk.0.attn_q.weight", "blk.0.attn_k.weight",
                                         "blk.0.attn_v.weight", "blk.0.attn_output.weight",
                                         "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight" };
    const float *f32[6];
    for (int i = 0; i < 6; i++) { f32[i] = (const float *)find_mut(h, proj[i])->data; to_q8_0(h, proj[i]); }

    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_OK, "Q8_0 fixture loads");
    TEST_ASSERT(L.w.wq_type[0] == WEIGHT_TYPE_Q8_0 && L.w.w1_type[0] == WEIGHT_TYPE_Q8_0 &&
                L.w.wo_type[0] == WEIGHT_TYPE_Q8_0, "Q8_0 projections are kept as Q8_0");
    TEST_ASSERT(L.w.wq[0] == (const tn_i8 *)find_mut(h, proj[0])->data, "attn_q points into the file (zero-copy)");
    TEST_ASSERT(L.w.w2_type[0] == WEIGHT_TYPE_F32, "ffn_down (F32 in the file) stays F32");

    RunState s;
    float ref[32];
    float *lg = NULL;
    L.cfg.seq_len = 8;
    if (run_state_alloc_ex(&s, &L.cfg, L.cfg.seq_len, 0) == TN_OK) {
        for (int pos = 0; pos < 3; pos++) lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
        /* reference reads F32 data: point the tensors back at the decoded copies */
        for (int i = 0; i < 6; i++) find_mut(h, proj[i])->data = f32[i];
        ref_forward(h, D / H, 3, ref);
        float maxd = 0.0f, maxr = 0.0f;
        for (int v = 0; lg && v < V; v++) {
            float d = fabsf(lg[v] - ref[v]);
            if (!(d <= maxd)) maxd = isfinite(d) ? d : INFINITY;
            if (fabsf(ref[v]) > maxr) maxr = fabsf(ref[v]);
        }
        /* integer kernels quantize the activations to Q8_0 too (~0.4 % per element) */
        TEST_ASSERT(lg && maxd < 0.02f * maxr + 1e-3f, "Q8_0 forward matches the decoded-weight reference");
        run_state_free(&s);
    }
    unload(&L, h);
    unsetenv("DAVROS_Q8_R16");
    D = 8;
}

#if TN_POSIX
/* The Q8_0 fixture's logits after 3 tokens into out, its projections in
 * the 16-row form (r16) or as GGUF rows; *wq_type the type attn_q got.
 * Returns 0, or -1 when it did not load or run. */
static int q8_0_fixture_logits(int r16, float *out, int *wq_type) {
    static const char *const proj[] = { "blk.0.attn_q.weight", "blk.0.attn_k.weight",
                                         "blk.0.attn_v.weight", "blk.0.attn_output.weight",
                                         "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight" };
    if (r16) unsetenv("DAVROS_Q8_R16");
    else setenv("DAVROS_Q8_R16", "0", 1);
    GGUFHeader *h = build_llama("llama", 0);
    for (int i = 0; i < 6; i++) to_q8_0(h, proj[i]);
    Loaded L;
    int rc = -1;
    if (load(h, &L) == TN_OK) {
        *wq_type = L.w.wq_type[0];
        RunState s;
        L.cfg.seq_len = 8;
        if (run_state_alloc_ex(&s, &L.cfg, L.cfg.seq_len, 0) == TN_OK) {
            const float *lg = NULL;
            for (int pos = 0; pos < 3; pos++)
                lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
            if (lg) {
                memcpy(out, lg, V * sizeof(float));
                rc = 0;
            }
            run_state_free(&s);
        }
    }
    unload(&L, h);
    unsetenv("DAVROS_Q8_R16");
    return rc;
}

/* Maps a 4 KiB scratch file, read in at open, with DAVROS_TEST_FREE_RAM
 * standing in for the memory left: the room the repack's fit test
 * (mapped_file_resident, gguf_loader.c r16_fits) measures. The mapping
 * stays open for the process, as a model file would. */
static void map_with_room(const char *room) {
    const char *path = tn_test_tmp("tn_test_r16_room.bin");
    FILE *f = fopen(path, "wb");
    for (int i = 0; f && i < 4096; i++) fputc(i & 0xff, f);
    if (f) fclose(f);
    setenv("DAVROS_TEST_FREE_RAM", room, 1);
    static MappedFile mf;
    TEST_ASSERT(mapped_file_open(&mf, path) == TN_OK, "R16: scratch file mapped");
    unsetenv("DAVROS_TEST_FREE_RAM");
    mapped_file_read_in();
}

/* Runs fn in a child: the fit state is process-wide and, once a mapping
 * is open, moves only toward "does not fit". Returns its exit status. */
static int r16_in_child(void (*fn)(void)) {
    fflush(stdout);
    pid_t pid = fork();
    if (pid == 0) {
        tn_tests_failed = 0;
        fn();
        fflush(stdout);
        _exit(tn_tests_failed ? 1 : 0);
    }
    int st = 0;
    if (pid < 0 || waitpid(pid, &st, 0) != pid) return -1;
    return WIFEXITED(st) ? WEXITSTATUS(st) : -1;
}

/* A model that fits: the loader repacks the Q8_0 projections of 16k rows
 * (WEIGHT_TYPE_Q8_0_R16, 2026-12-01), and the forward pass gives the GGUF
 * rows' logits bit for bit. */
static void r16_fits_child(void) {
    map_with_room("1073741824");
    TEST_ASSERT(mapped_file_resident(), "R16: a file read in at open that fits is resident");
    float rows[V], r16[V];
    int t_rows = -1, t_r16 = -1;
    TEST_ASSERT(q8_0_fixture_logits(0, rows, &t_rows) == 0 && t_rows == WEIGHT_TYPE_Q8_0,
                "with DAVROS_Q8_R16=0 Q8_0 projections stay GGUF rows");
    TEST_ASSERT(q8_0_fixture_logits(1, r16, &t_r16) == 0 && t_r16 == WEIGHT_TYPE_Q8_0_R16,
                "Q8_0 projections of 16k rows are repacked to the 16-row form");
    TEST_ASSERT(memcmp(rows, r16, sizeof(rows)) == 0,
                "the 16-row form gives the GGUF rows' logits bit for bit");
}

/* Less memory left than the mappings (2026-12-02, review w8-cpuk-1 F1):
 * the repack would turn reclaimable file pages into an anonymous copy, so
 * the projections stay GGUF rows. */
static void r16_tight_child(void) {
    map_with_room("1024");
    TEST_ASSERT(!mapped_file_resident(), "R16: a file larger than the room is not resident");
    float out[V];
    int t = -1;
    TEST_ASSERT(q8_0_fixture_logits(1, out, &t) == 0 && t == WEIGHT_TYPE_Q8_0,
                "less free memory than the mappings: Q8_0 projections stay GGUF rows");
}

/* The model resident and within the hints' room, but its 16-row copies
 * not within 80% of the memory left at the realize (2026-12-02, review
 * w8-cpuk-2 F1: a no-swap cgroup a little above the file's size). The
 * fixture's six Q8_0 projections (q and o 32 x 32, k, v, gate, up 16 x 32)
 * take `need` bytes in the form: a room of need keeps GGUF rows, a room of
 * twice need repacks. */
static void r16_room_child(void) {
    map_with_room("1073741824");
    const size_t need = 2 * dv_q8_0_r16_bytes(D, D) + 4 * dv_q8_0_r16_bytes(D, 16);
    char room[32];
    float out[V];
    int t = -1;
    snprintf(room, sizeof(room), "%zu", need);
    setenv("DAVROS_TEST_FREE_RAM", room, 1);
    TEST_ASSERT(q8_0_fixture_logits(1, out, &t) == 0 && t == WEIGHT_TYPE_Q8_0,
                "the copies do not fit the memory left: Q8_0 projections stay GGUF rows");
    snprintf(room, sizeof(room), "%zu", 2 * need);
    setenv("DAVROS_TEST_FREE_RAM", room, 1);
    TEST_ASSERT(q8_0_fixture_logits(1, out, &t) == 0 && t == WEIGHT_TYPE_Q8_0_R16,
                "twice the copies' bytes left: the projections are repacked");
    unsetenv("DAVROS_TEST_FREE_RAM");
}

/* The copies fit, but would cut the KV sizing over a tier boundary (review w8-cpuk-3 F1):
 * select_kv_strategy gives the fixture (4096 positions) 1024 tokens above 2 GiB of room and
 * 512 at or below it, a cut below the floor of ex8_kv_ok's rule. Just above 2 GiB by less
 * than the copies' bytes the projections stay GGUF rows; above 2 GiB by twice them they are
 * repacked. */
static void r16_tier_child(void) {
    map_with_room("1073741824");
    const long long need = (long long)(2 * dv_q8_0_r16_bytes(D, D) +
                                       4 * dv_q8_0_r16_bytes(D, 16));
    const long long gib2 = 2LL * 1024 * 1024 * 1024;
    char room[32];
    float out[V];
    int t = -1;
    snprintf(room, sizeof(room), "%lld", gib2 + need / 2);
    setenv("DAVROS_TEST_FREE_RAM", room, 1);
    TEST_ASSERT(q8_0_fixture_logits(1, out, &t) == 0 && t == WEIGHT_TYPE_Q8_0,
                "the copies would cut the KV context to the next tier: GGUF rows kept");
    snprintf(room, sizeof(room), "%lld", gib2 + 2 * need);
    setenv("DAVROS_TEST_FREE_RAM", room, 1);
    TEST_ASSERT(q8_0_fixture_logits(1, out, &t) == 0 && t == WEIGHT_TYPE_Q8_0_R16,
                "the KV context is the same with the copies: the projections are repacked");
    unsetenv("DAVROS_TEST_FREE_RAM");
}

/* Deferred (--device): the projections stay rows until the caller
 * realizes the layers the CPU runs; then they are R16, with the same
 * logits as rows. */
static void r16_defer_child(void) {
    map_with_room("1073741824");
    static const char *const proj[] = { "blk.0.attn_q.weight", "blk.0.attn_k.weight",
                                         "blk.0.attn_v.weight", "blk.0.attn_output.weight",
                                         "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight" };
    float rows[V];
    int t_rows = -1;
    TEST_ASSERT(q8_0_fixture_logits(0, rows, &t_rows) == 0, "rows reference");
    GGUFHeader *h = build_llama("llama", 0);
    for (int i = 0; i < 6; i++) to_q8_0(h, proj[i]);
    Loaded L;
    weights_gguf_set_r16_defer(1);
    const TernaryError e = load(h, &L);
    weights_gguf_set_r16_defer(0);
    TEST_ASSERT(e == TN_OK && L.w.wq_type[0] == WEIGHT_TYPE_Q8_0,
                "deferred: Q8_0 projections load as GGUF rows");
    /* main.c copies the loader's header out of a scope that ends before
     * the realize: the store must not point into the header it read. */
    GGUFHeader *moved = (GGUFHeader *)malloc(sizeof(*h));
    TEST_ASSERT(moved != NULL, "header copy");
    if (!moved) return;
    memcpy(moved, h, sizeof(*h));
    memset(h->tensors, 0xa5, sizeof(h->tensors));
    TEST_ASSERT(weights_gguf_r16_realize(L.store, 1, 2) == 0 && L.w.wq_type[0] == WEIGHT_TYPE_Q8_0,
                "realizing other layers repacks none of layer 0's");
    TEST_ASSERT(weights_gguf_r16_realize(L.store, 0, 1) == 6 &&
                L.w.wq_type[0] == WEIGHT_TYPE_Q8_0_R16 && L.w.w1_type[0] == WEIGHT_TYPE_Q8_0_R16,
                "realizing layer 0 repacks its six Q8_0 projections");
    TEST_ASSERT(weights_gguf_r16_realize(L.store, 0, 1) == 0, "a second realize repacks nothing");
    RunState s;
    L.cfg.seq_len = 8;
    int same = 0;
    if (run_state_alloc_ex(&s, &L.cfg, L.cfg.seq_len, 0) == TN_OK) {
        const float *lg = NULL;
        for (int pos = 0; pos < 3; pos++)
            lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
        same = lg && memcmp(lg, rows, sizeof(rows)) == 0;
        run_state_free(&s);
    }
    TEST_ASSERT(same, "realized R16 gives the GGUF rows' logits bit for bit");
    unload(&L, moved);
    free(h);
}
#endif

/* Where the loader wants the 16-row form (tn_q8_0_r16_wanted: an AVX-512
 * VNNI host) it keeps Q8_0 projections in it where the model is resident
 * and fits; each case in a child process. */
static void test_q8_0_projections_r16(void) {
    if (!tn_q8_0_r16_wanted()) {
        printf("  (no AVX-512 VNNI R16 kernels here) skipped\n");
        return;
    }
#if TN_POSIX
    D = 32;
    TEST_ASSERT(r16_in_child(r16_fits_child) == 0, "R16 where the model fits (child)");
    TEST_ASSERT(r16_in_child(r16_tight_child) == 0, "no R16 where it does not fit (child)");
    TEST_ASSERT(r16_in_child(r16_room_child) == 0, "no R16 where its copies do not fit (child)");
    TEST_ASSERT(r16_in_child(r16_tier_child) == 0,
                "no R16 where its copies cut the KV context below the floor (child)");
    TEST_ASSERT(r16_in_child(r16_defer_child) == 0, "deferred R16 (child)");
    D = 8;
#endif
}

/* Re-encodes a stacked expert tensor ([columns, rows, experts]) as Q4_K. */
static void to_q4_k_exps(GGUFHeader *h, const char *name) {
    GGUFTensor *t = find_mut(h, name);
    const int64_t rows = (int64_t)(t->dims[1] * t->dims[2]), cols = (int64_t)t->dims[0];
    const size_t b = kq_row_size(GGUF_TYPE_Q4_K, cols) * (size_t)rows;
    uint8_t *q = (uint8_t *)malloc(b);
    g_bufs[g_nbufs++] = q;
    kq_quantize_rows(GGUF_TYPE_Q4_K, (const float *)t->data, q, rows, cols, NULL);
    t->type = GGUF_TYPE_Q4_K;
    t->data = q;
    t->size_bytes = b;
}

/* Row 4-69: the repacked forms follow what the open did, on every platform.
 * Two fixture files, a dense one with Q8_0 projections and a Mixtral-shaped
 * one with Q4_K experts, load through load_gguf_model. */
static const char *g_rp_q8, *g_rp_moe;

/* Loads both; *q8 the type attn_q got, *ex the routed experts'. 0, or -1
 * when one did not load. */
static int rp_load(int *q8, int *ex) {
    static LoadedModel M;
    int rc = 0;
    memset(&M, 0, sizeof(M));
    if (load_gguf_model(&M, g_rp_q8, false, 8, NULL, false) == TN_OK) {
        *q8 = M.weights.wq_type[0];
        loaded_model_free(&M);
    } else {
        rc = -1;
    }
    memset(&M, 0, sizeof(M));
    if (load_gguf_model(&M, g_rp_moe, false, 8, NULL, false) == TN_OK) {
        *ex = M.weights.expert_w13_quant_per_layer[0];
        loaded_model_free(&M);
    } else {
        rc = -1;
    }
    return rc;
}

/* Files that fit with populate on: resident (the loader's question; off
 * Linux their pages come in at mapped_file_read_in, after the load), and
 * each takes the form the CPU has kernels for (the rest of the loader's
 * rule: gguf_loader.c r16_wanted and ex8_defer_layer). */
static void rp_read_in(void) {
    int q8 = -1, ex = -1;
    TEST_ASSERT(rp_load(&q8, &ex) == 0, "read in: both fixtures load");
    TEST_ASSERT(mapped_file_resident(), "read in: files that fit are resident after the open");
    TEST_ASSERT(q8 == (tn_q8_0_r16_wanted() ? WEIGHT_TYPE_Q8_0_R16 : WEIGHT_TYPE_Q8_0),
                "read in: Q8_0 projections take the 16-row form where the CPU has it");
    TEST_ASSERT(ex == (tn_q4k_x8_has_simd() && moe_fused_enabled() ? TN_MOE_TYPE_Q4K_X8
                                                                   : GGUF_TYPE_Q4_K),
                "read in: Q4_K experts take the x8 form where the CPU has it");
}

/* The same files mapped with populate off (as --expert-stream maps): not
 * resident, GGUF rows. */
static void rp_lazy(void) {
    int q8 = -1, ex = -1;
    mapped_file_set_populate(0);
    TEST_ASSERT(rp_load(&q8, &ex) == 0, "not read in: both fixtures load");
    mapped_file_set_populate(1);
    TEST_ASSERT(!mapped_file_resident(), "not read in: the files are not resident");
    TEST_ASSERT(q8 == WEIGHT_TYPE_Q8_0, "not read in: Q8_0 projections stay GGUF rows");
    TEST_ASSERT(ex == GGUF_TYPE_Q4_K, "not read in: Q4_K experts stay GGUF rows");
}

static void test_repack_follows_read_in(void) {
    static const char *const proj[] = { "blk.0.attn_q.weight", "blk.0.attn_k.weight",
                                         "blk.0.attn_v.weight", "blk.0.attn_output.weight",
                                         "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight" };
    D = 32;
    GGUFHeader *h = build_llama("llama", 0);
    for (int i = 0; i < 6; i++) to_q8_0(h, proj[i]);
    g_rp_q8 = tn_test_tmp("repack_q8_0.gguf");
    TEST_ASSERT(write_header(h, g_rp_q8) == 0, "repack: Q8_0 fixture written");
    free_bufs();
    free(h);
    D = 256;
    h = build_moe_arch("llama", 4, 2);
    to_q4_k_exps(h, "blk.0.ffn_gate_exps.weight");
    to_q4_k_exps(h, "blk.0.ffn_up_exps.weight");
    g_rp_moe = tn_test_tmp("repack_q4_k_moe.gguf");
    TEST_ASSERT(write_header(h, g_rp_moe) == 0, "repack: Q4_K MoE fixture written");
    free_bufs();
    free(h);
    D = 8;
    setenv("DAVROS_TEST_FREE_RAM", "1073741824", 1);
    setenv("DAVROS_TEST_RECLAIM", "0", 1);
#if TN_POSIX
    TEST_ASSERT(r16_in_child(rp_read_in) == 0,
                "files read in at open take the repacked forms (child)");
    TEST_ASSERT(r16_in_child(rp_lazy) == 0, "files not read in keep GGUF rows (child)");
#else
    /* No fork: one process, in the only order the state allows. */
    rp_read_in();
    rp_lazy();
#endif
    unsetenv("DAVROS_TEST_FREE_RAM");
    unsetenv("DAVROS_TEST_RECLAIM");
    remove(g_rp_q8);
    remove(g_rp_moe);
}

/* Re-encode an F32 tensor as BF16 (truncated, as the reference reads it:
 * the decoded values are written back into its F32 buffer). */
static void to_bf16(GGUFHeader *h, const char *name) {
    GGUFTensor *t = find_mut(h, name);
    float *f = (float *)t->data;
    size_t n = t->size_bytes / sizeof(float);
    uint16_t *b = (uint16_t *)malloc(n * 2);
    g_bufs[g_nbufs++] = b;
    for (size_t i = 0; i < n; i++) {
        uint32_t u;
        f[i] = bf16_trunc(f[i] * 3.0f + 0.0123f);   /* low bits set before truncation */
        memcpy(&u, &f[i], 4);
        b[i] = (uint16_t)(u >> 16);
    }
    t->type = GGUF_TYPE_BF16;
    t->data = b;
    t->size_bytes = n * 2;
}

/* BF16 projections (2026-11-29): kept as BF16 in the file, not an F32 heap
 * copy, and the forward pass equals the scalar reference on the same
 * values. */
static void test_bf16_projections_zero_copy(void) {
    GGUFHeader *h = build_llama("llama", 0);
    static const char *const proj[] = { "blk.0.attn_q.weight", "blk.0.attn_k.weight",
                                         "blk.0.attn_v.weight", "blk.0.attn_output.weight",
                                         "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight",
                                         "blk.0.ffn_down.weight" };
    float *f32[7];
    for (int i = 0; i < 7; i++) { f32[i] = (float *)find_mut(h, proj[i])->data; to_bf16(h, proj[i]); }
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_OK, "BF16 fixture loads");
    TEST_ASSERT(L.w.wq_type[0] == WEIGHT_TYPE_BF16 && L.w.w2_type[0] == WEIGHT_TYPE_BF16 &&
                L.w.wo_type[0] == WEIGHT_TYPE_BF16, "BF16 projections are kept as BF16");
    TEST_ASSERT(L.w.w1[0] == (const tn_i8 *)find_mut(h, proj[4])->data,
                "ffn_gate points into the file (zero-copy)");
    RunState s;
    float ref[V], *lg = NULL;
    L.cfg.seq_len = 8;
    if (run_state_alloc_ex(&s, &L.cfg, L.cfg.seq_len, 0) == TN_OK) {
        for (int pos = 0; pos < 3; pos++)
            lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
        for (int i = 0; i < 7; i++) find_mut(h, proj[i])->data = f32[i];
        ref_forward(h, D / H, 3, ref);
        float maxd = 0.0f;
        for (int v = 0; lg && v < V; v++) {
            float d = fabsf(lg[v] - ref[v]);
            if (!(d <= maxd)) maxd = isfinite(d) ? d : INFINITY;
        }
        TEST_ASSERT(lg && maxd < 1e-4f, "BF16 forward matches the reference on the BF16 values");
        run_state_free(&s);
    }
    unload(&L, h);
}

#if defined(__FreeBSD__)
/* resident_pages() below, from mincore(): with vm.mincore_mapped at its
 * default of 1 it reports the pages this process's page table maps. */
static long resident_pages(const void *p, size_t n) {
    const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
    const uintptr_t lo = ((uintptr_t)p + pg - 1) / pg, hi = ((uintptr_t)p + n) / pg;
    if (hi <= lo) return 0;
    char *vec = (char *)malloc(hi - lo);
    long in = -1;
    if (vec && mincore((const void *)(lo * pg), (hi - lo) * pg, vec) == 0) {
        in = 0;
        for (uintptr_t v = 0; v < hi - lo; v++) in += (vec[v] & MINCORE_INCORE) != 0;
    }
    free(vec);
    return in;
}
#endif

#if defined(__linux__)
/* Resident whole pages inside [p, p + n) in this process's page table
 * (pagemap's present bit): mincore would also count the file's page-cache
 * pages that another mapping or the cache itself holds. The partial pages
 * at either end are not counted (mapped_file_release keeps them). -1 when
 * pagemap cannot be read. */
static long resident_pages(const void *p, size_t n) {
    FILE *f = fopen("/proc/self/pagemap", "rb");
    if (!f) return -1;
    const uintptr_t pg = (uintptr_t)sysconf(_SC_PAGESIZE);
    const uintptr_t lo = ((uintptr_t)p + pg - 1) / pg, hi = ((uintptr_t)p + n) / pg;
    long in = 0;
    for (uintptr_t v = lo; v < hi; v++) {
        uint64_t e = 0;
        if (fseek(f, (long)(v * sizeof(e)), SEEK_SET) != 0 || fread(&e, sizeof(e), 1, f) != 1) {
            in = -1;
            break;
        }
        in += (long)(e >> 63);
    }
    fclose(f);
    return in;
}
#endif

#if defined(__linux__) || defined(__FreeBSD__)
/* 5-161: the loader tells the KV sizer the file bytes a token reads from
 * the mapping (the true room leaves them out). The rows load publishes the
 * x8 load's mapped bytes plus the four projections the x8 load copied and
 * released; freeing either model takes its bytes back. In a child: the
 * loads must see the mapping hints off (map_with_room). */
static const char *g_x8_path;

static void x8_kv_count_child(void) {
    map_with_room("1073741824");
    if (!kv_strategy_counts_mapped()) {
        printf("  (the free count here leaves mapped pages out) skipped\n");
        return;
    }
    static LoadedModel M;
    const long long base = (long long)kv_strategy_mapped();
    /* A granule of one byte: the count is the tensors' bytes. */
    setenv("DAVROS_TEST_GRANULE", "1", 1);
    memset(&M, 0, sizeof(M));
    TEST_ASSERT(load_gguf_model(&M, g_x8_path, false, 8, NULL, false) == TN_OK, "x8 load");
    const long long x8_mapped = (long long)kv_strategy_mapped() - base;
    loaded_model_free(&M);
    TEST_ASSERT(kv_strategy_mapped() == base, "freeing the x8 model unpublishes its bytes");
    setenv("DAVROS_TEST_FREE_RAM", "150000", 1);   /* the copies do not fit: rows */
    memset(&M, 0, sizeof(M));
    TEST_ASSERT(load_gguf_model(&M, g_x8_path, false, 8, NULL, false) == TN_OK, "rows load");
    unsetenv("DAVROS_TEST_FREE_RAM");
    const long long rows_mapped = (long long)kv_strategy_mapped() - base;
    loaded_model_free(&M);
    printf("  mapped: rows %lld, x8 %lld\n", rows_mapped, x8_mapped);
    TEST_ASSERT(x8_mapped > 0 && rows_mapped == x8_mapped + 147456,
                "the rows load counts its four mapped projections, the x8 load none");
    TEST_ASSERT(kv_strategy_mapped() == base, "freeing the rows model unpublishes its bytes");
    /* 5-177: the OS holds a mapping resident in granules (2 MiB on Linux),
     * so the count is the granules the read tensors touch, each once. This
     * file's tensors all sit in its first 2 MiB. */
    setenv("DAVROS_TEST_GRANULE", "2097152", 1);
    memset(&M, 0, sizeof(M));
    TEST_ASSERT(load_gguf_model(&M, g_x8_path, false, 8, NULL, false) == TN_OK, "x8 load, 2 MiB");
    const long long x8_gr = (long long)kv_strategy_mapped() - base;
    loaded_model_free(&M);
    unsetenv("DAVROS_TEST_GRANULE");
    printf("  mapped at a 2 MiB granule: x8 %lld\n", x8_gr);
#if defined(__linux__)
    TEST_ASSERT(x8_gr == 2097152, "tensors that share a granule count it once");
#else
    /* The granules come from the table of mappings, which only Linux keeps
     * (mapped_file_offset): elsewhere the count is the tensors' bytes
     * whatever the granule, and FreeBSD's own is one page. */
    TEST_ASSERT(x8_gr == x8_mapped, "no table of mappings: the count is the tensors' bytes");
#endif
}

/* Row 5-255: the x8 expert repack's KV rule (gguf_loader.c ex8_kv_ok). A
 * Mixtral-shaped file of EX8T_NE Q4_K experts (2 used, 16 x 256 gate and
 * up), trained for 65536 tokens (or 2048: g_ex8_small), loads at a free
 * count of DAVROS_TEST_FREE_RAM with other models' mapped bytes published
 * so that the KV sizer's true room holds a chosen number of positions
 * without the copies; the copies (EX8T_NEED, less the mapped bytes they
 * release) take 2295 of its 1024-byte positions. */
#define EX8T_NE 512
#define EX8T_NEED (2LL * EX8T_NE * 16 * 144)
#define EX8T_SMALL 2048
static const char *g_ex8_path, *g_ex8_small;
static Config g_ex8_cfg;
static MoEConfig g_ex8_mc;
static long long g_ex8_rows_mapped;   /* the rows load's published bytes */
static long long g_ex8_last_mapped;   /* the last ex8_load's */
/* The last x8 ex8_load's sizing after the load, as select_kv_strategy()
 * and start_parallel give it from the free count less the copies: the
 * context and the pool of kv_strategy_slots() requests. */
static long long g_ex8_post_ctx, g_ex8_post_pool;
/* Row 5-289: the same loads of a dense Q8_0 file whose projections take
 * the 16-row form (test_r16_kv_rule): its path (g_ex8_path then holds
 * it), and the copies' bytes. NULL: the x8 experts' file. */
static const char *g_r16_path;
static long long g_r16_need;

/* Loads g_ex8_path at free_b bytes free with the true room holding pos
 * positions (0: no bound but the free count), deferred (the realize after
 * the load, as a --device CPU part) or not. Returns the routed experts'
 * type slot, the load's stdout in out. */
static int ex8_load(long long free_b, long long pos, int defer, char *out, size_t cap) {
    const char *path = g_r16_path ? g_r16_path
                     : g_ex8_cfg.seq_len == EX8T_SMALL ? g_ex8_small : g_ex8_path;
    const long long per = (long long)kv_strategy_bytes_per_token(&g_ex8_cfg, &g_ex8_mc);
    const long long scratch = (long long)spec_batch_scratch_bytes(&g_ex8_cfg, &g_ex8_mc, 128);
    const long long mine = defer ? 0 : g_ex8_rows_mapped;
    const long long fake = pos > 0 ? free_b - mine - scratch - pos * per - per / 2 : 0;
    char room[32];
    snprintf(room, sizeof(room), "%lld", free_b);
    setenv("DAVROS_TEST_FREE_RAM", room, 1);
    kv_strategy_add_mapped(fake);
    const long long base = (long long)kv_strategy_mapped();
    FILE *t = tmpfile();
    fflush(stdout);
    const int saved = dup(1);
    if (t) dup2(fileno(t), 1);
    static LoadedModel M;
    memset(&M, 0, sizeof(M));
    weights_gguf_set_r16_defer(defer);
    int type = -1;
    g_ex8_post_ctx = g_ex8_post_pool = 0;
    if (load_gguf_model(&M, path, false, 8, NULL, false) == TN_OK) {
        if (defer) (void)weights_gguf_r16_realize(M.gguf_store, 0, 1);
        type = g_r16_path ? M.weights.wq_type[0] : M.weights.expert_w13_quant_per_layer[0];
        g_ex8_last_mapped = (long long)kv_strategy_mapped() - base;
        if (type == (g_r16_path ? WEIGHT_TYPE_Q8_0_R16 : TN_MOE_TYPE_Q4K_X8)) {
            const long long left = free_b - (g_r16_path ? g_r16_need : EX8T_NEED);
            g_ex8_post_ctx = select_kv_strategy(&g_ex8_cfg, left, &g_ex8_mc).max_seq_len;
            const long long b = kv_strategy_budget_tokens(&g_ex8_cfg, &g_ex8_mc, left);
            const long long all = g_ex8_post_ctx * kv_strategy_slots();
            g_ex8_post_pool = b < g_ex8_post_ctx ? g_ex8_post_ctx : b > all ? all : b;
        }
        loaded_model_free(&M);
    }
    weights_gguf_set_r16_defer(0);
    fflush(stdout);
    dup2(saved, 1);
    close(saved);
    out[0] = '\0';
    if (t) {
        rewind(t);
        const size_t r = fread(out, 1, cap - 1, t);
        out[r] = '\0';
        fclose(t);
    }
    kv_strategy_add_mapped(-fake);
    unsetenv("DAVROS_TEST_FREE_RAM");
    return type;
}

/* Whether a kept x8 load's [GGUF] line in out predicted no more context
 * and pool than the sizing after the load gives (g_ex8_post_*): a
 * prediction above it would take the copies and leave the server below
 * the floor. The 16-row form's prediction measures the mapped bytes the
 * copies release (r16_freed), so there it must be the sizing itself
 * (g_pred_exact). 1 when out has no such line. */
static int g_pred_exact;
static int ex8_pred_ok(const char *out) {
    const char *l = strstr(out, " form: max context ");
    long long a = 0, b = 0, pa = 0, pb = 0;
    if (!l) return 1;
    if (sscanf(l, " form: max context %lld -> %lld tokens, pool %lld -> %lld", &a, &b, &pa,
               &pb) != 4)
        return 0;
    printf("  predicted context %lld pool %lld; after the load %lld, %lld\n", b, pb,
           g_ex8_post_ctx, g_ex8_post_pool);
    if (g_pred_exact) return b == g_ex8_post_ctx && pb == g_ex8_post_pool;
    return b <= g_ex8_post_ctx && pb <= g_ex8_post_pool;
}

/* The two fixtures: trained for 65536 tokens, or EX8T_SMALL. */
static void ex8_use_small(int small) { g_ex8_cfg.seq_len = small ? EX8T_SMALL : 65536; }

static void ex8_kv_rule_child(void) {
    map_with_room("1073741824");
    setenv("DAVROS_TEST_RECLAIM", "0", 1);
    const long long gib = 1024LL * 1024 * 1024, need = EX8T_NEED;
    static char out[16384];
    const int rows = GGUF_TYPE_Q4_K, x8 = TN_MOE_TYPE_Q4K_X8;
    /* The rows' mapped bytes, from a load whose copies do not fit the room. */
    TEST_ASSERT(ex8_load(need, 0, 0, out, sizeof(out)) == rows,
                "x8: rows where the copies do not fit");
    g_ex8_rows_mapped = g_ex8_last_mapped;
    /* Full F32 at 32 GiB and a little more, Quantized I8 below: the
     * context (the trained 65536) is the same in both tiers, so the label
     * alone is no reason to keep the rows; the line names both tiers. */
    TEST_ASSERT(ex8_load(32 * gib + need / 2, 0, 0, out, sizeof(out)) == x8 &&
                    strstr(out, "sizing tier Full F32 -> Quantized I8: kept") && ex8_pred_ok(out),
                "x8: the sizing tier's label changes at the same context: x8, both tiers printed");
    /* What the loader told the KV sizer, against the fixture: the x8 load
     * drops its two Q4_K slabs, of which a token reads 2 experts in EX8T_NE.
     * Every room of ex8_load() is set from the published count, so no other
     * case here can tell a loader that publishes nothing. */
    printf("  mapped: rows %lld, x8 %lld\n", g_ex8_rows_mapped, g_ex8_last_mapped);
    TEST_ASSERT(g_ex8_last_mapped > 0 &&
                    g_ex8_rows_mapped - g_ex8_last_mapped == need / EX8T_NE * 2,
                "x8: the rows load publishes the two slabs' top-2 share, the x8 load none of it");
    /* Quantized I8 at 8 GiB and a little more, a sliding window of 1024
     * below: the trained context would no longer fit. */
    TEST_ASSERT(ex8_load(8 * gib + need / 2, 0, 0, out, sizeof(out)) == rows &&
                    strstr(out, "Quantized I8, 65536 tokens (pool 65536) to Sliding Window I8, "
                                "1024") && strstr(out, "the trained context would no longer fit"),
                "x8: the copies would leave a sliding window of 1024: GGUF rows kept");
    TEST_ASSERT(ex8_load(16 * gib, 65536 + 1, 0, out, sizeof(out)) == rows &&
                    strstr(out, "the trained context would no longer fit"),
                "x8: the trained context fits only without the copies: GGUF rows kept");
    KVStrategyOptions ko = { 60000, 0.0f, KV_TYPE_F32, NULL, 0 };
    kv_strategy_set_options(&ko);
    TEST_ASSERT(ex8_load(16 * gib, 50000, 0, out, sizeof(out)) == rows &&
                    strstr(out, "the --ctx-size asked would be cut"),
                "x8: a --ctx-size the room already cuts is not cut further: GGUF rows kept");
    ko.ctx_size = 40000;
    kv_strategy_set_options(&ko);
    TEST_ASSERT(ex8_load(16 * gib, 50000, 0, out, sizeof(out)) == x8 &&
                    !strstr(out, "x8 form: max context"),
                "x8: a --ctx-size that fits with the copies: x8, the context unchanged");
    kv_strategy_set_options(NULL);
    TEST_ASSERT(ex8_load(16 * gib, 50000, 0, out, sizeof(out)) == x8 &&
                    strstr(out, "x8 form: max context 50000 -> ") && ex8_pred_ok(out),
                "x8: a RAM-bound context cut above the floor: x8, the cut printed");
    TEST_ASSERT(ex8_load(16 * gib, 32768 + 1, 0, out, sizeof(out)) == rows &&
                    strstr(out, "the cut falls below the floor"),
                "x8: a RAM-bound context cut below 32768 tokens: GGUF rows kept");
    /* The --parallel 4 pool (one context to four): a budget, cut by the
     * copies unless --ctx-size and --parallel both ask for its size. */
    kv_strategy_set_slots(4);
    TEST_ASSERT(ex8_load(16 * gib, 4 * 65536 + 1, 0, out, sizeof(out)) == x8 &&
                    strstr(out, "pool 262144 -> ") && ex8_pred_ok(out),
                "x8: --parallel 4 whole trained contexts, no --ctx-size: x8, the pool cut printed");
    ko.ctx_size = 40000;
    kv_strategy_set_options(&ko);
    TEST_ASSERT(ex8_load(16 * gib, 4 * 40000 + 1, 0, out, sizeof(out)) == rows &&
                    strstr(out, "the --ctx-size x --parallel asked would no longer fit"),
                "x8: --ctx-size 40000 --parallel 4 fit only without the copies: GGUF rows kept");
    TEST_ASSERT(ex8_load(16 * gib, 100000, 0, out, sizeof(out)) == x8 &&
                    strstr(out, "pool 100000 -> ") && ex8_pred_ok(out),
                "x8: --ctx-size 40000 --parallel 4 that never fit: x8 above half, the cut printed");
    kv_strategy_set_options(NULL);
    ex8_use_small(1);
    TEST_ASSERT(ex8_load(16 * gib, 4500, 0, out, sizeof(out)) == rows &&
                    strstr(out, "the pool would fall below half"),
                "x8: a --parallel 4 pool the copies would halve: GGUF rows kept");
    ex8_use_small(0);
    kv_strategy_set_slots(1);
    TEST_ASSERT(ex8_load(16 * gib, 50000, 1, out, sizeof(out)) == rows &&
                    strstr(out, "the KV cache was sized before the copies"),
                "x8: a deferred realize (sized from the rows) cuts nothing: GGUF rows kept");
    unsetenv("DAVROS_TEST_RECLAIM");
}

static void test_x8_experts_kv_rule(void) {
    if (!tn_q4k_x8_has_simd() || !kv_strategy_counts_mapped()) {
        printf("  (no SIMD x8 kernel, or the free count leaves mapped pages out) skipped\n");
        return;
    }
    static const char *const exps[2] = { "blk.0.ffn_gate_exps.weight",
                                         "blk.0.ffn_up_exps.weight" };
    D = 256;
    GGUFHeader *h = build_moe_arch("llama", EX8T_NE, 2);
    for (int i = 0; i < 2; i++) {
        GGUFTensor *t = find_mut(h, exps[i]);
        const int64_t rows = (int64_t)(t->dims[1] * t->dims[2]), cols = (int64_t)t->dims[0];
        const size_t b = kq_row_size(GGUF_TYPE_Q4_K, cols) * (size_t)rows;
        uint8_t *q = (uint8_t *)malloc(b);
        g_bufs[g_nbufs++] = q;
        kq_quantize_rows(GGUF_TYPE_Q4_K, (const float *)t->data, q, rows, cols, NULL);
        t->type = GGUF_TYPE_Q4_K;
        t->data = q;
        t->size_bytes = b;
    }
    const char *small = tn_test_tmp("x8_kv_rule_2k.gguf");
    set_meta(h, "context_length", EX8T_SMALL);
    TEST_ASSERT(write_header(h, small) == 0, "x8 KV fixture (2048 tokens) written");
    set_meta(h, "context_length", 65536);
    TEST_ASSERT(config_from_gguf(&g_ex8_cfg, h) == TN_OK &&
                    moe_config_from_gguf(&g_ex8_mc, h) == TN_OK &&
                    kv_strategy_bytes_per_token(&g_ex8_cfg, &g_ex8_mc) == 1024,
                "x8 KV fixture's config (1024 KV bytes a position)");
    const char *path = tn_test_tmp("x8_kv_rule.gguf");
    TEST_ASSERT(write_header(h, path) == 0, "x8 KV fixture written");
    g_ex8_path = path;
    g_ex8_small = small;
    TEST_ASSERT(r16_in_child(ex8_kv_rule_child) == 0,
                "the x8 experts' copies follow the KV rule (child)");
    unlink(path);
    unlink(small);
    free_bufs();
    free(h);
    D = 8;
}

/* Row 5-289: the 16-row form's cases of ex8_kv_ok's rule, on a dense
 * fixture whose six Q8_0 projections (attn_q and attn_output 256 x 256,
 * attn_k and attn_v 128 x 256, gate and up 16 x 256) take g_r16_need bytes
 * in the form, trained for 65536 tokens of 1024 bytes a position. Each
 * case is one of test_x8_experts_kv_rule's. */
static void r16_kv_rule_child(void) {
    map_with_room("1073741824");
    setenv("DAVROS_TEST_RECLAIM", "0", 1);
    const long long gib = 1024LL * 1024 * 1024, need = g_r16_need;
    static char out[16384];
    const int rows = WEIGHT_TYPE_Q8_0, r16 = WEIGHT_TYPE_Q8_0_R16;
    g_pred_exact = 1;
    TEST_ASSERT(ex8_load(need, 0, 0, out, sizeof(out)) == rows,
                "r16: rows where the copies do not fit");
    g_ex8_rows_mapped = g_ex8_last_mapped;
    TEST_ASSERT(ex8_load(32 * gib + need / 2, 0, 0, out, sizeof(out)) == r16 &&
                    strstr(out, "sizing tier Full F32 -> Quantized I8: kept") && ex8_pred_ok(out),
                "r16: the sizing tier's label changes at one context: R16, both tiers printed");
    TEST_ASSERT(ex8_load(8 * gib + need / 2, 0, 0, out, sizeof(out)) == rows &&
                    strstr(out, "the trained context would no longer fit"),
                "r16: the copies would leave a sliding window of 1024: GGUF rows kept");
#if defined(__FreeBSD__)
    /* Linux keeps a mapping resident in 2 MiB granules, and this fixture's
     * rows share one with tensors that stay: releasing them gives nothing
     * back, the copies cost their bytes and the rule decides (the cases
     * below). FreeBSD gives back each page a release drops, and its loader
     * counts the released rows as given back to the byte: the copies
     * replace the rows, the sizing after the load is the sizing before it,
     * and the rule has nothing to refuse. Each of those rooms takes the
     * form and prints no cut. */
    static const long long pos[4] = { 40000 + 1, 50000, 32768 + 1, 4 * 65536 + 1 };
    for (int i = 0; i < 4; i++) {
        kv_strategy_set_slots(i == 3 ? 4 : 1);
        TEST_ASSERT(ex8_load(16 * gib, pos[i], 0, out, sizeof(out)) == r16 &&
                        !strstr(out, " form: max context ") && !strstr(out, "rows kept"),
                    "r16: the copies give back the rows they replace: R16, nothing cut");
    }
#else
    KVStrategyOptions ko = { 40000, 0.0f, KV_TYPE_F32, NULL, 0 };
    kv_strategy_set_options(&ko);
    TEST_ASSERT(ex8_load(16 * gib, 40000 + 1, 0, out, sizeof(out)) == rows &&
                    strstr(out, "the --ctx-size asked would be cut"),
                "r16: an explicit --ctx-size is never cut: GGUF rows kept");
    kv_strategy_set_options(NULL);
    TEST_ASSERT(ex8_load(16 * gib, 50000, 0, out, sizeof(out)) == r16 &&
                    strstr(out, "16-row form: max context 50000 -> ") && ex8_pred_ok(out),
                "r16: a RAM-bound context cut above the floor: R16, the cut printed");
    TEST_ASSERT(ex8_load(16 * gib, 32768 + 1, 0, out, sizeof(out)) == rows &&
                    strstr(out, "the cut falls below the floor"),
                "r16: a RAM-bound context cut below 32768 tokens: GGUF rows kept");
    kv_strategy_set_slots(4);
    TEST_ASSERT(ex8_load(16 * gib, 4 * 65536 + 1, 0, out, sizeof(out)) == r16 &&
                    strstr(out, "pool 262144 -> ") && ex8_pred_ok(out),
                "r16: --parallel 4 trained contexts, no --ctx-size: R16, the pool cut printed");
    ko.ctx_size = 40000;
    kv_strategy_set_options(&ko);
    TEST_ASSERT(ex8_load(16 * gib, 4 * 40000 + 1, 0, out, sizeof(out)) == rows &&
                    strstr(out, "the --ctx-size x --parallel asked would no longer fit"),
                "r16: --ctx-size 40000 --parallel 4 fit only without the copies: GGUF rows kept");
#endif
    kv_strategy_set_options(NULL);
    kv_strategy_set_slots(1);
    TEST_ASSERT(ex8_load(16 * gib, 50000, 1, out, sizeof(out)) == rows &&
                    strstr(out, "the KV cache was sized before the copies"),
                "r16: a deferred realize (sized from the rows) cuts nothing: GGUF rows kept");
    unsetenv("DAVROS_TEST_RECLAIM");
}

static void test_r16_kv_rule(void) {
    if (!tn_q8_0_r16_ok() || !kv_strategy_counts_mapped()) {
        printf("  (no AVX-512 VNNI R16 kernels, or the free count leaves mapped pages out) "
               "skipped\n");
        return;
    }
    static const char *const proj[] = { "blk.0.attn_q.weight", "blk.0.attn_k.weight",
                                         "blk.0.attn_v.weight", "blk.0.attn_output.weight",
                                         "blk.0.ffn_gate.weight", "blk.0.ffn_up.weight" };
    D = 256;
    GGUFHeader *h = build_llama("llama", 0);
    for (int i = 0; i < 6; i++) to_q8_0(h, proj[i]);
    set_meta(h, "context_length", 65536);
    g_r16_need = (long long)(2 * dv_q8_0_r16_bytes(D, D) + 2 * dv_q8_0_r16_bytes(D, D / H) +
                             2 * dv_q8_0_r16_bytes(D, FF));
    TEST_ASSERT(config_from_gguf(&g_ex8_cfg, h) == TN_OK &&
                    moe_config_from_gguf(&g_ex8_mc, h) == TN_OK &&
                    kv_strategy_bytes_per_token(&g_ex8_cfg, &g_ex8_mc) == 1024,
                "r16 KV fixture's config (1024 KV bytes a position)");
    const char *path = tn_test_tmp("r16_kv_rule.gguf");
    TEST_ASSERT(write_header(h, path) == 0, "r16 KV fixture written");
    g_r16_path = path;
    TEST_ASSERT(r16_in_child(r16_kv_rule_child) == 0,
                "the 16-row copies follow the KV rule (child)");
    g_r16_path = NULL;
    unlink(path);
    free_bufs();
    free(h);
    D = 8;
}

/* Row 5-149: the loader repacks a Q4_K projection into the x8 form where
 * AVX2 runs it, and the file's pages of that projection leave the resident
 * set: Gemma 4 31B Q4_K_M held its 17.1 GiB file and 18.6 GiB of copies.
 * A file whose four attention projections are 256 x 256 Q4_K loads through
 * load_gguf_model (the FFN's 16-wide rows stay F32); each is repacked and
 * keeps none of its whole pages. */
static void test_q4k_x8_releases_file_pages(void) {
    if (!tn_q4k_x8_has_simd()) {
        printf("  (no SIMD x8 kernel here) skipped\n");
        return;
    }
    static const char *const proj[] = { "blk.0.attn_q.weight", "blk.0.attn_k.weight",
                                         "blk.0.attn_v.weight", "blk.0.attn_output.weight" };
    D = 256;
    GGUFHeader *h = build_llama_heads("llama", H, H, 0);
    for (int i = 0; i < 4; i++) {
        GGUFTensor *t = find_mut(h, proj[i]);
        const int64_t rows = (int64_t)t->dims[1], cols = (int64_t)t->dims[0];
        uint8_t *q = (uint8_t *)malloc(kq_row_size(GGUF_TYPE_Q4_K, cols) * (size_t)rows);
        g_bufs[g_nbufs++] = q;
        kq_quantize_rows(GGUF_TYPE_Q4_K, (const float *)t->data, q, rows, cols, NULL);
        t->type = GGUF_TYPE_Q4_K;
        t->data = q;
        t->size_bytes = kq_row_size(GGUF_TYPE_Q4_K, cols) * (size_t)rows;
    }
    const char *path = tn_test_tmp("q4k_x8_release.gguf");
    TEST_ASSERT(write_header(h, path) == 0, "Q4_K file written");
    static LoadedModel M;
    memset(&M, 0, sizeof(M));
    const int ok = load_gguf_model(&M, path, false, 8, NULL, false) == TN_OK;
    TEST_ASSERT(ok, "the Q4_K file loads");
    if (ok) {
        int x8 = 0, kept = 0;
        long held = 0;
        for (int i = 0; i < 4; i++) {
            const GGUFTensor *t = gguf_find_tensor(&M.gguf_hdr, proj[i]);
            const long r = t ? resident_pages(t->data, t->size_bytes) : -1;
            held += r > 0 ? r : 0;
            kept += r < 0;
        }
        const int t4[4] = { M.weights.wq_type[0], M.weights.wk_type[0], M.weights.wv_type[0],
                            M.weights.wo_type[0] };
        for (int i = 0; i < 4; i++) x8 += t4[i] == WEIGHT_TYPE_Q4K_X8;
        printf("  %d of 4 projections x8, %ld of their file pages resident\n", x8, held);
        TEST_ASSERT(x8 == 4, "every attention projection is repacked into the x8 form");
        TEST_ASSERT(kept == 0 && held == 0, "and none of their file pages stays resident");
        loaded_model_free(&M);
    }
    /* The four x8 copies (4 x 256 x 256 Q4_K: 147456 bytes) do not fit in
     * 80% of 150000 bytes of room: the projections stay GGUF rows. */
    setenv("DAVROS_TEST_FREE_RAM", "150000", 1);
    memset(&M, 0, sizeof(M));
    const int tight = load_gguf_model(&M, path, false, 8, NULL, false) == TN_OK;
    unsetenv("DAVROS_TEST_FREE_RAM");
    TEST_ASSERT(tight && M.weights.wq_type[0] == WEIGHT_TYPE_Q4K &&
                    M.weights.wo_type[0] == WEIGHT_TYPE_Q4K,
                "the x8 copies do not fit the memory left: Q4_K projections stay GGUF rows");
    if (tight) loaded_model_free(&M);
#if TN_POSIX
    g_x8_path = path;
    TEST_ASSERT(r16_in_child(x8_kv_count_child) == 0,
                "rows and x8 loads of one file count as one model for the KV sizer (child)");
#endif
    unlink(path);
    free_bufs();
    free(h);
    D = 8;
}
#endif

/* The MoE-family loaders keep a quantized embedding in the file and decode
 * the row a token needs (llama.cpp get_rows reads the same values), and
 * build no BF16 copy when output.weight is the head: Qwen3.5's 248320-row
 * tables were held as F32 and BF16 beside the file's. The rows equal the
 * Q8_0 values; the logits match the F32 reference on those values. */
static void test_moe_family_embedding_in_file(void) {
    GGUFHeader *h = build_ds3_split();
    tensor_f32(h, "output.weight", MD, MV);
    float *emb_f32 = (float *)find_mut(h, "token_embd.weight")->data;
    to_q8_0(h, "token_embd.weight");
    const void *emb_q = find_mut(h, "token_embd.weight")->data;
    Loaded L;
    const int loaded = load(h, &L) == TN_OK;
    TEST_ASSERT(loaded && L.w.embd_raw == emb_q && L.w.embd_raw_type == GGUF_TYPE_Q8_0 &&
                    !L.w.embd_f32 && !L.w.token_embedding_table && L.w.wcls,
                "Q8_0 embedding stays in the file, no F32 or BF16 copy beside output.weight");
    if (loaded) {
        float row[MD];
        transformer_embed_token(row, 3, &L.cfg, &L.w);
        TEST_ASSERT(memcmp(row, emb_f32 + 3 * MD, sizeof(row)) == 0,
                    "a token's row is the file's Q8_0 values");
    }
    unload(&L, h);
}

/* A BF16 attn_k_b / attn_v_b (a BF16 DeepSeek GGUF, or a checkpoint
 * converted on load) stays BF16 and is split per head like the other row
 * types: the absorbed path gives the reference's logits on the BF16 values. */
static void test_deepseek3_split_mla_bf16(void) {
    GGUFHeader *h = build_ds3_split();
    static const char *const stk[] = { "blk.0.attn_k_b.weight", "blk.0.attn_v_b.weight" };
    float *f32[2];
    for (int i = 0; i < 2; i++) { f32[i] = (float *)find_mut(h, stk[i])->data; to_bf16(h, stk[i]); }
    Loaded L;
    const int loaded = load(h, &L) == TN_OK;
    TEST_ASSERT(loaded && L.w.mla_wk_b_type[0] == WEIGHT_TYPE_BF16 &&
                    L.w.mla_wv_b_type[0] == WEIGHT_TYPE_BF16,
                "a BF16 split MLA layout loads with k_b and v_b kept as BF16");
    if (!loaded) { unload(&L, h); return; }
    RunState s;
    float *lg = NULL, ref[MV], maxr = 0.0f, d = 0.0f;
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK) {
        sw_init(&s.sw, 8, 0);
        for (int pos = 0; pos < 3; pos++)
            lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
        for (int i = 0; i < 2; i++) find_mut(h, stk[i])->data = f32[i];
        ref_ds3_forward(h, 3, ref);
        for (int v = 0; v < MV; v++) {
            if (fabsf(ref[v]) > maxr) maxr = fabsf(ref[v]);
            if (!(fabsf(lg[v] - ref[v]) <= d)) d = fabsf(lg[v] - ref[v]);
        }
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    TEST_ASSERT(lg && maxr > 0.0f && d < 1e-4f * maxr + 1e-6f,
                "BF16 absorbed MLA matches the reference on the BF16 values");
    unload(&L, h);
}

/* ── nemotron_h_moe (2026-11-17) ──────────────────────────────────────── */

/* An int32 array metadata entry; data in g_bufs. */
static void meta_arch_i32_array(GGUFHeader *h, const char *suffix, const int32_t *v, int n) {
    const void *buf = meta_array_copy(v, (size_t)n * sizeof(int32_t));
    GGUFMeta *m = &h->meta[h->n_meta++];
    memset(m, 0, sizeof(*m));
    snprintf(m->key, sizeof(m->key), "%s.%s", h->arch, suffix);
    m->val_type = GGUF_VAL_ARRAY;
    m->val.array.elem_type = GGUF_VAL_INT32;
    m->val.array.count = (uint64_t)n;
    m->val.array.data = buf;
}

/* Three layers: attention, Mamba-2, latent MoE (attention first, so a wrong
 * attention row reaches the recurrent state) (dim 256, so the IQ2-free
 * Q8_0 experts and latent projections have whole blocks). Every weight F32
 * except the experts and the latent projections and the head (Q8_0). */
#define NH_D 256
static GGUFHeader *build_nemotron(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "nemotron_h_moe");
    static const int32_t kv[3] = { 2, 0, 0 }, ff[3] = { 0, 0, 256 }, used[3] = { 0, 0, 2 };
    meta_arch_u32(h, "embedding_length", NH_D);
    meta_arch_u32(h, "block_count", 3);
    meta_arch_u32(h, "attention.head_count", 4);
    meta_arch_i32_array(h, "attention.head_count_kv", kv, 3);
    meta_arch_i32_array(h, "feed_forward_length", ff, 3);
    meta_arch_i32_array(h, "expert_feed_forward_length", ff, 3);
    meta_arch_i32_array(h, "expert_used_count", used, 3);
    meta_arch_u32(h, "attention.key_length", 64);
    meta_arch_u32(h, "ssm.conv_kernel", 4);
    meta_arch_u32(h, "ssm.inner_size", 512);
    meta_arch_u32(h, "ssm.state_size", 16);
    meta_arch_u32(h, "ssm.time_step_rank", 8);
    meta_arch_u32(h, "ssm.group_count", 2);
    meta_arch_u32(h, "expert_gating_func", 2);
    meta_arch_u32(h, "moe_latent_size", 256);
    meta_arch_u32(h, "vocab_size", V);
    tensor_f32(h, "token_embd.weight", NH_D, V);
    tensor_f32(h, "output.weight", NH_D, V);
    tensor_f32(h, "output_norm.weight", NH_D, 0);
    const int conv_dim = 512 + 2 * 2 * 16, d_in = 2 * 512 + 2 * 2 * 16 + 8;
    for (int l = 0; l < 3; l++) {
        char n[96];
        snprintf(n, sizeof(n), "blk.%d.attn_norm.weight", l); tensor_f32(h, n, NH_D, 0);
    }
    tensor_f32(h, "blk.1.ssm_in.weight", NH_D, d_in);
    tensor_f32(h, "blk.1.ssm_out.weight", 512, NH_D);
    tensor_f32(h, "blk.1.ssm_conv1d.weight", 4, conv_dim);
    tensor_f32(h, "blk.1.ssm_conv1d.bias", conv_dim, 0);
    tensor_f32(h, "blk.1.ssm_dt.bias", 8, 0);
    tensor_f32(h, "blk.1.ssm_a", 1, 8);
    tensor_f32(h, "blk.1.ssm_d", 1, 8);
    tensor_f32(h, "blk.1.ssm_norm.weight", 256, 2);
    tensor_f32(h, "blk.2.ffn_gate_inp.weight", NH_D, 4);
    tensor_f32(h, "blk.2.exp_probs_b.bias", 4, 0);
    tensor_f32(h, "blk.2.ffn_latent_down.weight", NH_D, 256);
    tensor_f32(h, "blk.2.ffn_latent_up.weight", 256, NH_D);
    tensor_f32_3d(h, "blk.2.ffn_up_exps.weight", 256, 256, 4);
    tensor_f32_3d(h, "blk.2.ffn_down_exps.weight", 256, 256, 4);
    tensor_f32(h, "blk.0.attn_q.weight", NH_D, 256);
    tensor_f32(h, "blk.0.attn_k.weight", NH_D, 128);
    tensor_f32(h, "blk.0.attn_v.weight", NH_D, 128);
    tensor_f32(h, "blk.0.attn_output.weight", 256, NH_D);
    static const char *const q8[] = { "output.weight", "token_embd.weight", "blk.2.ffn_latent_down.weight",
                                      "blk.2.ffn_latent_up.weight" };
    for (int i = 0; i < 4; i++) to_q8_0(h, q8[i]);
    /* stacked experts: Q8_0 of the [256, 256 * 4] view */
    static const char *const ex[] = { "blk.2.ffn_up_exps.weight", "blk.2.ffn_down_exps.weight" };
    for (int i = 0; i < 2; i++) {
        GGUFTensor *t = find_mut(h, ex[i]);
        t->n_dims = 2; t->dims[1] = 256 * 4;
        to_q8_0(h, ex[i]);
        t->n_dims = 3; t->dims[1] = 256; t->dims[2] = 4;
    }
    return h;
}

/* Nemotron-H rows of several sequences in one step equal each sequence
 * stepped alone (2026-12-02, ROADMAP 3.1). A and B decode one row each on
 * their own histories while C, whose state ran an earlier request,
 * prefills positions 0 and 1 in the same step; the slots' states hold one
 * row's scratch, as the batch core's do. The hidden states after the stack
 * are compared bit for bit (a row reading another sequence's KV or
 * recurrence, C's position 0 not resetting it, or C's second row not
 * seeing its first changes them), then one more single step on every
 * sequence: the states the rows call left are the ones stepping alone
 * leaves. Unpooled and on a 2-thread pool. A state's rows split by
 * another's, and a position that is not the next one, are refused. */
static void nemotron_multi_check(Loaded *L) {
    const Config *cfg = &L->cfg;
    ThreadPool *tp2 = threadpool_create(2);
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, cfg, 4) == TN_OK, "scratch for 4 rows");
    for (int pass = 0; pass < 2; pass++) {
        ThreadPool *tp = pass ? tp2 : NULL;
        RunState ref[3], mul[3];
        int ok = 1;
        for (int i = 0; i < 3; i++) {
            ok &= run_state_alloc_model(&ref[i], cfg, &L->mc, 8) == TN_OK &&
                  nemotron_h_state_alloc(&ref[i].nemo, L->w.nemo, cfg, 8, 1) == TN_OK;
            ok &= run_state_alloc_model(&mul[i], cfg, &L->mc, 8) == TN_OK &&
                  nemotron_h_state_alloc(&mul[i].nemo, L->w.nemo, cfg, 8, 1) == TN_OK;
        }
        TEST_ASSERT(ok, "Nemotron-H slot states");
        if (!ok) break;
        if (pass == 0) {
            run_state_kv_reserve(&mul[0], cfg, 5);
            TEST_ASSERT(mul[0].kv_committed == 5, "Nemotron-H KV rows are committed and counted");
        }
        /* histories: A = {1, 4, 2}, B = {3}, C = an earlier request {5, 1, 4} */
        const int ha[3] = { 1, 4, 2 }, hc[3] = { 5, 1, 4 };
        for (int side = 0; side < 2; side++) {
            RunState *st = side ? mul : ref;
            for (int p = 0; p < 3; p++)
                transformer_forward(ha[p], p, cfg, &L->w, &st[0], &L->mc, tp);
            transformer_forward(3, 0, cfg, &L->w, &st[1], &L->mc, tp);
            for (int p = 0; p < 3; p++)
                transformer_forward(hc[p], p, cfg, &L->w, &st[2], &L->mc, tp);
        }
        int tokens[4] = { 5, 0, 2, 3 }, pos[4] = { 3, 1, 0, 1 };
        const int seq[4] = { 0, 1, 2, 2 };
        float want[4][NH_D], got[4][NH_D];
        for (int k = 0; k < 4; k++) {
            transformer_forward(tokens[k], pos[k], cfg, &L->w, &ref[seq[k]], &L->mc, tp);
            memcpy(want[k], ref[seq[k]].x, sizeof(want[k]));
        }
        RunState *st[4] = { &mul[0], &mul[1], &mul[2], &mul[2] };
        TEST_ASSERT(transformer_forward_multi_rows(tokens, NULL, pos, st, 4, 0, NULL, cfg, &L->w,
                                                   &sb, &L->mc, tp, NULL) == TN_OK,
                    "Nemotron-H rows call");
        for (int k = 0; k < 4; k++) {
            memcpy(got[k], sb.x + (size_t)k * NH_D, sizeof(got[k]));
            tn_rmsnorm(got[k], got[k], L->w.rms_final_weight, NH_D, cfg->rms_norm_eps);
        }
        TEST_ASSERT(memcmp(got, want, sizeof(want)) == 0,
                    pass ? "Nemotron-H rows of 3 sequences == each stepped alone "
                           "(bits; 2-thread pool)"
                         : "Nemotron-H rows of 3 sequences == each stepped alone (bits)");
        int same = 1;
        for (int i = 0; i < 3; i++) {
            const int next = i == 0 ? 4 : 2;
            float a[V];
            memcpy(a, transformer_forward(1, next, cfg, &L->w, &ref[i], &L->mc, tp), sizeof(a));
            same &= memcmp(a, transformer_forward(1, next, cfg, &L->w, &mul[i], &L->mc, tp),
                           sizeof(a)) == 0;
        }
        TEST_ASSERT(same, "the rows call leaves every Nemotron-H state as stepping alone does");
        if (pass == 1) {
            int t3[3] = { 1, 2, 3 }, split[3] = { 5, 3, 6 }, gap[1] = { 7 };
            RunState *s3[3] = { &mul[0], &mul[1], &mul[0] };
            TEST_ASSERT(transformer_forward_multi_rows(t3, NULL, split, s3, 3, 0, NULL, cfg,
                                                       &L->w, &sb, &L->mc, tp, NULL) ==
                            TN_ERR_INVALID_ARGS,
                        "a state's rows split by another state's are refused");
            TEST_ASSERT(transformer_forward_multi_rows(t3, NULL, gap, s3, 1, 0, NULL, cfg, &L->w,
                                                       &sb, &L->mc, tp, NULL) ==
                            TN_ERR_INVALID_ARGS,
                        "a position that is not the next one is refused");
        }
        for (int i = 0; i < 3; i++) {
            run_state_free_model(&ref[i], cfg, &L->mc);
            run_state_free_model(&mul[i], cfg, &L->mc);
        }
    }
    spec_batch_scratch_free(&sb);
    threadpool_destroy(tp2);
}

/* Mamba-2 alone (llama.cpp mamba.cpp, LLM_ARCH_MAMBA2): two layers, each
 * x += mamba2(RMSNorm(x) * attn_norm), the Nemotron-H fixture's mixer shape
 * and no per-layer arrays (the converter writes head_count 0 and
 * feed_forward_length 0). The stack loads as two Mamba-2 layers with no KV,
 * and a 3-row prompt chunk ends on the logits of the token-by-token run. */
static void test_mamba2_alone(void) {
    int saved = D;
    D = NH_D;
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "mamba2");
    meta_arch_u32(h, "embedding_length", NH_D);
    meta_arch_u32(h, "block_count", 2);
    meta_arch_u32(h, "attention.head_count", 0);
    meta_arch_u32(h, "feed_forward_length", 0);
    meta_arch_u32(h, "ssm.conv_kernel", 4);
    meta_arch_u32(h, "ssm.inner_size", 512);
    meta_arch_u32(h, "ssm.state_size", 16);
    meta_arch_u32(h, "ssm.time_step_rank", 8);
    meta_arch_u32(h, "ssm.group_count", 2);
    meta_arch_u32(h, "vocab_size", V);
    tensor_f32(h, "token_embd.weight", NH_D, V);
    tensor_f32(h, "output_norm.weight", NH_D, 0);
    const int conv_dim = 512 + 2 * 2 * 16, d_in = 2 * 512 + 2 * 2 * 16 + 8;
    for (int l = 0; l < 2; l++) {
        char n[96];
#define M2T(suffix, a, b) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tensor_f32(h, n, a, b))
        M2T("attn_norm.weight", NH_D, 0);
        M2T("ssm_in.weight", NH_D, d_in);
        M2T("ssm_out.weight", 512, NH_D);
        M2T("ssm_conv1d.weight", 4, conv_dim);
        M2T("ssm_conv1d.bias", conv_dim, 0);
        M2T("ssm_dt.bias", 8, 0);
        M2T("ssm_a", 1, 8);
        M2T("ssm_d", 1, 8);
        M2T("ssm_norm.weight", 256, 2);
#undef M2T
    }
    to_q8_0(h, "token_embd.weight");   /* tied head: Q8_0, as the stack's head must be */
    Loaded L;
    TernaryError e = load(h, &L);
    TEST_ASSERT(e == TN_OK && weights_gguf_last_unused_count() == 0,
                "mamba2 fixture loads, every tensor used");
    if (e == TN_OK) {
        const NemotronHWeights *nw = L.w.nemo;
        TEST_ASSERT(L.mc.is_nemotron_h && nw && nw->n_ssm == 2 && nw->n_attn == 0 &&
                        nw->layers[0].kind == NEMO_MAMBA && nw->layers[1].kind == NEMO_MAMBA &&
                        L.mc.n_attn_layers == 0,
                    "mamba2: two Mamba-2 layers, no attention, no KV");
        RunState s;
        L.cfg.seq_len = 8;
        if (run_state_alloc_ex(&s, &L.cfg, 8, 1) == TN_OK &&
            nemotron_h_state_alloc(&s.nemo, L.w.nemo, &L.cfg, 8, 4) == TN_OK) {
            float l2[V], c2[V];
            (void)transformer_forward(1, 0, &L.cfg, &L.w, &s, &L.mc, NULL);
            (void)transformer_forward(2, 1, &L.cfg, &L.w, &s, &L.mc, NULL);
            memcpy(l2, transformer_forward(3, 2, &L.cfg, &L.w, &s, &L.mc, NULL), sizeof(l2));
            const int toks[3] = { 1, 2, 3 };
            TEST_ASSERT(transformer_forward_nemotron_rows(toks, 0, 3, &L.cfg, &L.w, &s, NULL, c2) ==
                            TN_OK, "mamba2 prompt chunk runs");
            int close = 1, finite = 1;
            for (int v = 0; v < V; v++) {
                close &= fabsf(c2[v] - l2[v]) <= 1e-4f * (1.0f + fabsf(l2[v]));
                finite &= isfinite(l2[v]);
            }
            TEST_ASSERT(finite && close, "mamba2 chunk's last-row logits == token by token");
            run_state_free(&s);
        }
    }
    unload(&L, h);
    D = saved;
}

/* Granite-4.0-H (granitehybrid, llama.cpp granite-hybrid.cpp): a Mamba-2
 * layer and an attention layer (head_count_kv [0, 2]), each followed by a
 * dense SwiGLU FFN, Granite's four scales, no RoPE. The stack loads with
 * those kinds, an FFN on both layers and the scales; the FFN and the
 * residual scale change the logits (each removed in turn differs), and a
 * 3-row chunk ends on the token-by-token logits. RoPE on and routed experts
 * are refused. */
static void meta_f32(GGUFHeader *h, const char *suffix, float v);
static GGUFHeader *build_granite_hybrid(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "granitehybrid");
    static const int32_t kv[2] = { 0, 2 };
    meta_arch_u32(h, "embedding_length", NH_D);
    meta_arch_u32(h, "block_count", 2);
    meta_arch_u32(h, "attention.head_count", 4);
    meta_arch_i32_array(h, "attention.head_count_kv", kv, 2);
    meta_arch_u32(h, "feed_forward_length", 128);
    meta_arch_u32(h, "ssm.conv_kernel", 4);
    meta_arch_u32(h, "ssm.inner_size", 512);
    meta_arch_u32(h, "ssm.state_size", 16);
    meta_arch_u32(h, "ssm.time_step_rank", 8);
    meta_arch_u32(h, "ssm.group_count", 2);
    meta_arch_u32(h, "vocab_size", V);
    meta_f32(h, "embedding_scale", 1.5f);
    meta_f32(h, "attention.scale", 0.1f);
    meta_f32(h, "residual_scale", 0.5f);
    meta_f32(h, "logit_scale", 4.0f);
    char k[96];
    snprintf(k, sizeof(k), "%s.rope.scaling.finetuned", h->arch);
    GGUFMeta *m = &h->meta[h->n_meta++];
    memset(m, 0, sizeof(*m));
    snprintf(m->key, sizeof(m->key), "%s", k);
    m->val_type = GGUF_VAL_BOOL;
    m->val.boolean = 0;
    tensor_f32(h, "token_embd.weight", NH_D, V);
    tensor_f32(h, "output_norm.weight", NH_D, 0);
    const int conv_dim = 512 + 2 * 2 * 16, d_in = 2 * 512 + 2 * 2 * 16 + 8;
    for (int l = 0; l < 2; l++) {
        char n[96];
#define GHT(suffix, a, b) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tensor_f32(h, n, a, b))
        GHT("attn_norm.weight", NH_D, 0);
        GHT("ffn_norm.weight", NH_D, 0);
        GHT("ffn_gate.weight", NH_D, 128);
        GHT("ffn_up.weight", NH_D, 128);
        GHT("ffn_down.weight", 128, NH_D);
#undef GHT
    }
    tensor_f32(h, "blk.0.ssm_in.weight", NH_D, d_in);
    tensor_f32(h, "blk.0.ssm_out.weight", 512, NH_D);
    tensor_f32(h, "blk.0.ssm_conv1d.weight", 4, conv_dim);
    tensor_f32(h, "blk.0.ssm_conv1d.bias", conv_dim, 0);
    tensor_f32(h, "blk.0.ssm_dt.bias", 8, 0);
    tensor_f32(h, "blk.0.ssm_a", 1, 8);
    tensor_f32(h, "blk.0.ssm_d", 1, 8);
    tensor_f32(h, "blk.0.ssm_norm.weight", 256, 2);
    tensor_f32(h, "blk.1.attn_q.weight", NH_D, 256);
    tensor_f32(h, "blk.1.attn_k.weight", NH_D, 128);
    tensor_f32(h, "blk.1.attn_v.weight", NH_D, 128);
    tensor_f32(h, "blk.1.attn_output.weight", 256, NH_D);
    to_q8_0(h, "token_embd.weight");
    return h;
}

/* The last-row logits of tokens 1, 2, 3 one at a time (decode) and as one
 * chunk; 0 when the state could not be made. */
static int granite_hybrid_run(Loaded *L, float *dec, float *chunk) {
    RunState s;
    L->cfg.seq_len = 8;
    if (run_state_alloc_ex(&s, &L->cfg, 8, 1) != TN_OK) return 0;
    if (nemotron_h_state_alloc(&s.nemo, L->w.nemo, &L->cfg, 8, 4) != TN_OK) {
        run_state_free(&s);
        return 0;
    }
    (void)transformer_forward(1, 0, &L->cfg, &L->w, &s, &L->mc, NULL);
    (void)transformer_forward(2, 1, &L->cfg, &L->w, &s, &L->mc, NULL);
    memcpy(dec, transformer_forward(3, 2, &L->cfg, &L->w, &s, &L->mc, NULL), V * sizeof(float));
    const int toks[3] = { 1, 2, 3 };
    const int ok = transformer_forward_nemotron_rows(toks, 0, 3, &L->cfg, &L->w, &s, NULL,
                                                     chunk) == TN_OK;
    run_state_free(&s);
    return ok;
}

static void test_granite_hybrid(void) {
    int saved = D;
    D = NH_D;
    GGUFHeader *h = build_granite_hybrid();
    Loaded L;
    TernaryError e = load(h, &L);
    TEST_ASSERT(e == TN_OK && weights_gguf_last_unused_count() == 0,
                "granitehybrid fixture loads, every tensor used");
    if (e == TN_OK) {
        const NemotronHWeights *nw = L.w.nemo;
        TEST_ASSERT(nw && nw->layers[0].kind == NEMO_MAMBA && nw->layers[1].kind == NEMO_ATTN &&
                        nw->layers[0].ffn.gate && nw->layers[1].ffn.gate &&
                        nw->layers[0].ffn.hidden == 128 && nw->residual_scale == 0.5f &&
                        nw->attn_scale == 0.1f && L.cfg.embd_scale == 1.5f &&
                        L.cfg.logit_scale == 0.25f,
                    "granitehybrid: Mamba-2 then attention, a dense FFN on each, the scales");
        float dec[V], chunk[V], base[V];
        const int ran = granite_hybrid_run(&L, dec, chunk);
        int close = 1, finite = 1;
        for (int v = 0; v < V; v++) {
            close &= fabsf(chunk[v] - dec[v]) <= 1e-4f * (1.0f + fabsf(dec[v]));
            finite &= isfinite(dec[v]);
        }
        TEST_ASSERT(ran && finite && close, "granitehybrid chunk's last-row logits == decode");
        memcpy(base, dec, sizeof(base));
        /* Each part changes the logits: without it the run differs. */
        NemoFfn keep = nw->layers[1].ffn;
        L.w.nemo->layers[1].ffn.gate = NULL;
        float d1 = 0.0f, d2 = 0.0f;
        if (granite_hybrid_run(&L, dec, chunk))
            for (int v = 0; v < V; v++) d1 = fmaxf(d1, fabsf(dec[v] - base[v]));
        L.w.nemo->layers[1].ffn = keep;
        L.w.nemo->residual_scale = 0.0f;
        if (granite_hybrid_run(&L, dec, chunk))
            for (int v = 0; v < V; v++) d2 = fmaxf(d2, fabsf(dec[v] - base[v]));
        L.w.nemo->residual_scale = 0.5f;
        float d3 = 0.0f;
        L.w.nemo->attn_scale = 0.0f;
        if (granite_hybrid_run(&L, dec, chunk))
            for (int v = 0; v < V; v++) d3 = fmaxf(d3, fabsf(dec[v] - base[v]));
        L.w.nemo->attn_scale = 0.1f;
        TEST_ASSERT(d1 > 1e-4f && d2 > 1e-4f && d3 > 1e-4f,
                    "granitehybrid: the FFN, the residual and the attention scale each change it");
    }
    unload(&L, h);
    /* RoPE on, and routed experts, are refused with the reason. */
    for (int c = 0; c < 2; c++) {
        h = build_granite_hybrid();
        if (c == 0) {
            for (uint64_t i = 0; i < h->n_meta; i++)
                if (h->meta[i].val_type == GGUF_VAL_BOOL) h->meta[i].val.boolean = 1;
        } else {
            meta_arch_u32(h, "expert_count", 4);
        }
        char why[512];
        e = load_capture(h, &L, why, sizeof(why));
        TEST_ASSERT(e == TN_ERR_UNSUPPORTED &&
                        strstr(why, c == 0 ? "RoPE" : "routed experts") != NULL,
                    c == 0 ? "granitehybrid with RoPE refused with the reason"
                           : "granitehybrid with routed experts refused with the reason");
        unload(&L, h);
    }
    D = saved;
}

/* Falcon-H1 (falcon-h1, llama.cpp falcon-h1.cpp): two layers, each with
 * attention (NEOX RoPE, GQA) and Mamba-2 on the same normed input, then a
 * dense SwiGLU FFN (its norm named blk.N.ffn_norm). Every layer loads as
 * NEMO_PARALLEL with both mixers, an FFN and RoPE frequencies; a 3-row
 * chunk ends on the token-by-token logits; without RoPE, without the
 * Mamba-2 half, and without the attention half the logits differ. */
static GGUFHeader *build_falcon_h1(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "falcon-h1");
    meta_arch_u32(h, "embedding_length", NH_D);
    meta_arch_u32(h, "block_count", 2);
    meta_arch_u32(h, "attention.head_count", 4);
    meta_arch_u32(h, "attention.head_count_kv", 2);
    meta_arch_u32(h, "attention.key_length", 64);
    meta_arch_u32(h, "attention.value_length", 64);
    meta_arch_u32(h, "feed_forward_length", 128);
    meta_arch_u32(h, "ssm.conv_kernel", 4);
    meta_arch_u32(h, "ssm.inner_size", 512);
    meta_arch_u32(h, "ssm.state_size", 16);
    meta_arch_u32(h, "ssm.time_step_rank", 8);
    meta_arch_u32(h, "ssm.group_count", 2);
    meta_arch_u32(h, "vocab_size", V);
    tensor_f32(h, "token_embd.weight", NH_D, V);
    tensor_f32(h, "output.weight", NH_D, V);
    tensor_f32(h, "output_norm.weight", NH_D, 0);
    const int conv_dim = 512 + 2 * 2 * 16, d_in = 2 * 512 + 2 * 2 * 16 + 8;
    for (int l = 0; l < 2; l++) {
        char n[96];
#define FHT(suffix, a, b) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tensor_f32(h, n, a, b))
        FHT("attn_norm.weight", NH_D, 0);
        FHT("ffn_norm", NH_D, 0);
        FHT("ffn_gate.weight", NH_D, 128);
        FHT("ffn_up.weight", NH_D, 128);
        FHT("ffn_down.weight", 128, NH_D);
        FHT("attn_q.weight", NH_D, 256);
        FHT("attn_k.weight", NH_D, 128);
        FHT("attn_v.weight", NH_D, 128);
        FHT("attn_output.weight", 256, NH_D);
        FHT("ssm_in.weight", NH_D, d_in);
        FHT("ssm_out.weight", 512, NH_D);
        FHT("ssm_conv1d.weight", 4, conv_dim);
        FHT("ssm_conv1d.bias", conv_dim, 0);
        FHT("ssm_dt.bias", 8, 0);
        FHT("ssm_a", 1, 8);
        FHT("ssm_d", 1, 8);
#undef FHT
    }
    to_q8_0(h, "token_embd.weight");
    to_q8_0(h, "output.weight");
    return h;
}

static void test_falcon_h1(void) {
    int saved = D;
    D = NH_D;
    GGUFHeader *h = build_falcon_h1();
    Loaded L;
    TernaryError e = load(h, &L);
    TEST_ASSERT(e == TN_OK && weights_gguf_last_unused_count() == 0,
                "falcon-h1 fixture loads, every tensor used");
    if (e == TN_OK) {
        NemotronHWeights *nw = L.w.nemo;
        TEST_ASSERT(nw && nw->layers[0].kind == NEMO_PARALLEL &&
                        nw->layers[1].kind == NEMO_PARALLEL && nw->n_attn == 2 && nw->n_ssm == 2 &&
                        nw->layers[0].ffn.gate && nw->rope_freq && nw->head_dim == 64,
                    "falcon-h1: attention and Mamba-2 in every layer, an FFN, RoPE");
        float dec[V], chunk[V], base[V];
        const int ran = granite_hybrid_run(&L, dec, chunk);
        int close = 1, finite = 1;
        for (int v = 0; v < V; v++) {
            close &= fabsf(chunk[v] - dec[v]) <= 1e-4f * (1.0f + fabsf(dec[v]));
            finite &= isfinite(dec[v]);
        }
        TEST_ASSERT(ran && finite && close, "falcon-h1 chunk's last-row logits == decode");
        memcpy(base, dec, sizeof(base));
        float d[3] = { 0.0f, 0.0f, 0.0f };
        for (int c = 0; c < 3; c++) {
            float *rf = nw->rope_freq;
            if (c == 0) nw->rope_freq = NULL;
            if (c == 1) nw->layers[1].kind = NEMO_ATTN;
            if (c == 2) nw->layers[1].kind = NEMO_MAMBA;
            if (granite_hybrid_run(&L, dec, chunk))
                for (int v = 0; v < V; v++) d[c] = fmaxf(d[c], fabsf(dec[v] - base[v]));
            nw->rope_freq = rf;
            nw->layers[1].kind = NEMO_PARALLEL;
        }
        TEST_ASSERT(d[0] > 1e-4f && d[1] > 1e-4f && d[2] > 1e-4f,
                    "falcon-h1: RoPE, the Mamba-2 half and the attention half each change it");
    }
    unload(&L, h);
    D = saved;
}

/* Zamba2 (zamba2, the names hf_config.c gives a Hugging Face directory):
 * a Mamba-2 layer, then a hybrid layer (head_count_kv [0, 2]) whose shared
 * block reads concat(x, embedding) through LoRA adapters, NEOX RoPE and a
 * GELU FFN, and adds its linear output into the layer's Mamba-2 input. It
 * loads as NEMO_MAMBA then NEMO_ZAMBA with the shared weights and the dt
 * floor; the token-by-token logits match a scalar reference of
 * transformers' Zamba2 (ref_zamba2) and a 3-row chunk ends on them; without
 * the shared block, without the dt floor and with the embedding half
 * zeroed the logits differ. */
static GGUFHeader *build_zamba2(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "zamba2");
    static const int32_t kv[2] = { 0, 2 };
    enum { ZH = 4, ZHD = 2 * NH_D / ZH, ZR = 8, ZF = 128 };
    meta_arch_u32(h, "embedding_length", NH_D);
    meta_arch_u32(h, "block_count", 2);
    meta_arch_u32(h, "attention.head_count", ZH);
    meta_arch_i32_array(h, "attention.head_count_kv", kv, 2);
    meta_arch_u32(h, "attention.key_length", ZHD);
    meta_arch_u32(h, "attention.value_length", ZHD);
    meta_arch_u32(h, "ssm.conv_kernel", 4);
    meta_arch_u32(h, "ssm.inner_size", 512);
    meta_arch_u32(h, "ssm.state_size", 16);
    meta_arch_u32(h, "ssm.time_step_rank", 8);
    meta_arch_u32(h, "ssm.group_count", 1);
    meta_f32(h, "ssm.dt_min", 0.5f);
    meta_arch_u32(h, "adapter_rank", ZR);
    meta_arch_u32(h, "vocab_size", V);
    tensor_f32(h, "token_embd.weight", NH_D, V);
    tensor_f32(h, "output_norm.weight", NH_D, 0);
    tensor_f32(h, "shared.attn_norm.weight", 2 * NH_D, 0);
    tensor_f32(h, "shared.ffn_norm.weight", NH_D, 0);
    tensor_f32(h, "shared.attn_q.weight", 2 * NH_D, ZH * ZHD);
    tensor_f32(h, "shared.attn_k.weight", 2 * NH_D, 2 * ZHD);
    tensor_f32(h, "shared.attn_v.weight", 2 * NH_D, 2 * ZHD);
    tensor_f32(h, "shared.attn_output.weight", ZH * ZHD, NH_D);
    tensor_f32(h, "shared.ffn_gate_up.weight", NH_D, 2 * ZF);
    tensor_f32(h, "shared.ffn_down.weight", ZF, NH_D);
    const int conv_dim = 512 + 2 * 16, d_in = 2 * 512 + 2 * 16 + 8;
    for (int l = 0; l < 2; l++) {
        char n[96];
#define ZT(suffix, a, b) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tensor_f32(h, n, a, b))
        ZT("attn_norm.weight", NH_D, 0);
        ZT("ssm_in.weight", NH_D, d_in);
        ZT("ssm_out.weight", 512, NH_D);
        ZT("ssm_conv1d.weight", 4, conv_dim);
        ZT("ssm_conv1d.bias", conv_dim, 0);
        ZT("ssm_dt.bias", 8, 0);
        ZT("ssm_a", 1, 8);
        ZT("ssm_d", 1, 8);
        ZT("ssm_norm.weight", 512, 0);
        if (l == 1) {
            ZT("zamba_linear.weight", NH_D, NH_D);
            ZT("zamba_q_lora_a.weight", 2 * NH_D, ZR);
            ZT("zamba_q_lora_b.weight", ZR, ZH * ZHD);
            ZT("zamba_k_lora_a.weight", 2 * NH_D, ZR);
            ZT("zamba_k_lora_b.weight", ZR, 2 * ZHD);
            ZT("zamba_v_lora_a.weight", 2 * NH_D, ZR);
            ZT("zamba_v_lora_b.weight", ZR, 2 * ZHD);
            ZT("zamba_gate_up_lora_a.weight", NH_D, ZR);
            ZT("zamba_gate_up_lora_b.weight", ZR, 2 * ZF);
        }
#undef ZT
    }
    /* A = -exp(A_log) is negative; the fixture's values straddle 0. The
     * embedding stays F32 (the tied head is its BF16 copy). */
    for (int l = 0; l < 2; l++) {
        char n[96];
        snprintf(n, sizeof(n), "blk.%d.ssm_a", l);
        float *a = (float *)find_mut(h, n)->data;
        for (int i = 0; i < 8; i++) a[i] = -0.5f - 0.1f * (float)i;
    }
    /* Norm weights near 1 and distinct per tensor, so a norm read from
     * the wrong tensor shows. */
    static const char *const norms[] = { "output_norm.weight", "shared.attn_norm.weight",
                                         "shared.ffn_norm.weight", "blk.0.attn_norm.weight",
                                         "blk.1.attn_norm.weight" };
    for (int k = 0; k < 5; k++) {
        GGUFTensor *t = find_mut(h, norms[k]);
        float *w = (float *)t->data;
        for (uint64_t i = 0; i < t->dims[0]; i++) w[i] = 1.0f + 0.05f * (float)((i * (k + 3)) % 7);
    }
    /* Q and K scaled down so the softmax over three positions spreads
     * (with the fill's weights one score dominates, and a change to Q or
     * to the rotation would not show). */
    static const char *const qk[] = { "shared.attn_q.weight", "shared.attn_k.weight",
                                      "blk.1.zamba_q_lora_b.weight",
                                      "blk.1.zamba_k_lora_b.weight" };
    for (int k = 0; k < 4; k++) {
        GGUFTensor *t = find_mut(h, qk[k]);
        float *w = (float *)t->data;
        for (uint64_t i = 0; i < t->dims[0] * t->dims[1]; i++) w[i] *= 0.1f;
    }
    /* The Q, K and V adapters' down matrices differ too. */
    static const char *const downs[] = { "blk.1.zamba_q_lora_a.weight",
                                         "blk.1.zamba_k_lora_a.weight",
                                         "blk.1.zamba_v_lora_a.weight" };
    for (int k = 0; k < 3; k++) {
        GGUFTensor *t = find_mut(h, downs[k]);
        float *w = (float *)t->data;
        for (uint64_t i = 0; i < t->dims[0] * t->dims[1]; i++)
            w[i] = 0.02f * (float)((i * (5 + 2 * k)) % 13) - 0.12f;
    }
    return h;
}

/* The fixture's F32 tensor by name. */
static const float *zt(GGUFHeader *h, const char *name) {
    const GGUFTensor *t = gguf_find_tensor(h, name);
    return t ? (const float *)t->data : NULL;
}

/* y[0..rows) = W x in double, W [rows][n] F32. */
static void zmv(double *y, const float *w, const double *x, int n, int rows) {
    for (int r = 0; r < rows; r++) {
        double a = 0.0;
        for (int i = 0; i < n; i++) a += (double)w[(size_t)r * n + i] * x[i];
        y[r] = a;
    }
}

static void zrms(double *x, const float *w, int n) {
    double ss = 0.0;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    const double inv = 1.0 / sqrt(ss / n + 1e-5);
    for (int i = 0; i < n; i++) x[i] *= inv * w[i];
}

/* The zamba2 fixture's last-row logits for tokens 1, 2, 3, as
 * transformers' Zamba2 computes them (modeling_zamba2.py), in double,
 * position by position: the Mamba-2 mixer with its dt floor, then the
 * hybrid layer's shared block (concat with the embedding, adapters on Q,
 * K, V and gate_up, rotate_half RoPE, scale (head_dim/2)^-1/2, GELU) whose
 * linear output joins the Mamba-2 input, residual x. */
static void ref_zamba2(GGUFHeader *h, float *logits) {
    enum { ZD = NH_D, ZH = 4, ZHD = 2 * NH_D / 4, ZKV = 2, ZR = 8, ZF = 128, ZI = 512,
           ZS = 16, ZNH = 8, ZC = 4, ZCD = 512 + 32, ZP = 2 * 512 + 32 + 8, NP = 3 };
    static double emb[NP][ZD], x[NP][ZD], kc[NP][ZKV][ZHD], vc[NP][ZKV][ZHD];
    static double conv_in[2][NP][ZCD], S[2][ZNH][ZI / ZNH][ZS];
    static float ef[V * ZD];
    const GGUFTensor *te = gguf_find_tensor(h, "token_embd.weight");
    gguf_dequant(ef, te->data, te->type, (size_t)V * ZD);
    memset(S, 0, sizeof(S));
    const double dt_min = 0.5;
    char n[96];
#define ZW(l, suffix) (snprintf(n, sizeof(n), "blk.%d." suffix, l), zt(h, n))
    for (int p = 0; p < NP; p++) {
        for (int i = 0; i < ZD; i++) x[p][i] = emb[p][i] = ef[(size_t)(p + 1) * ZD + i];
        for (int l = 0; l < 2; l++) {
            static double xin[ZD], proj[ZP], y[ZI], out[ZD];
            for (int i = 0; i < ZD; i++) xin[i] = x[p][i];
            if (l == 1) {
                /* The shared block on concat(x, e). */
                static double hc[2 * ZD], q[ZH * ZHD], k[ZKV * ZHD], v[ZKV * ZHD], mid[ZR];
                static double add[ZH * ZHD + 2 * ZF], a[ZH * ZHD], o[ZD], gu[2 * ZF], m[ZF];
                static double t[ZD];
                for (int i = 0; i < ZD; i++) { hc[i] = x[p][i]; hc[ZD + i] = emb[p][i]; }
                zrms(hc, zt(h, "shared.attn_norm.weight"), 2 * ZD);
                static const char *const qkv[3] = { "q", "k", "v" };
                double *dst[3] = { q, k, v };
                const int width[3] = { ZH * ZHD, ZKV * ZHD, ZKV * ZHD };
                for (int j = 0; j < 3; j++) {
                    char base[48];
                    snprintf(base, sizeof(base), "shared.attn_%s.weight", qkv[j]);
                    zmv(dst[j], zt(h, base), hc, 2 * ZD, width[j]);
                    snprintf(base, sizeof(base), "blk.1.zamba_%s_lora_a.weight", qkv[j]);
                    zmv(mid, zt(h, base), hc, 2 * ZD, ZR);
                    snprintf(base, sizeof(base), "blk.1.zamba_%s_lora_b.weight", qkv[j]);
                    zmv(add, zt(h, base), mid, ZR, width[j]);
                    for (int i = 0; i < width[j]; i++) dst[j][i] += add[i];
                }
                /* rotate_half RoPE over the whole head, theta 10000. */
                for (int hh = 0; hh < ZH + ZKV; hh++) {
                    double *vh = hh < ZH ? q + hh * ZHD : k + (hh - ZH) * ZHD;
                    for (int i = 0; i < ZHD / 2; i++) {
                        const double f = (double)p * pow(10000.0, -2.0 * i / ZHD);
                        const double c = cos(f), sn = sin(f), a0 = vh[i], a1 = vh[i + ZHD / 2];
                        vh[i] = a0 * c - a1 * sn;
                        vh[i + ZHD / 2] = a1 * c + a0 * sn;
                    }
                }
                for (int j = 0; j < ZKV; j++)
                    for (int i = 0; i < ZHD; i++) {
                        kc[p][j][i] = k[j * ZHD + i];
                        vc[p][j][i] = v[j * ZHD + i];
                    }
                for (int hh = 0; hh < ZH; hh++) {
                    const int kv = hh / (ZH / ZKV);
                    double sc[NP], mx = -1e300, sum = 0.0;
                    for (int t0 = 0; t0 <= p; t0++) {
                        double d = 0.0;
                        for (int i = 0; i < ZHD; i++) d += q[hh * ZHD + i] * kc[t0][kv][i];
                        sc[t0] = d / sqrt(ZHD / 2.0);
                        if (sc[t0] > mx) mx = sc[t0];
                    }
                    for (int t0 = 0; t0 <= p; t0++) sum += sc[t0] = exp(sc[t0] - mx);
                    for (int i = 0; i < ZHD; i++) {
                        double acc = 0.0;
                        for (int t0 = 0; t0 <= p; t0++) acc += sc[t0] / sum * vc[t0][kv][i];
                        a[hh * ZHD + i] = acc;
                    }
                }
                zmv(o, zt(h, "shared.attn_output.weight"), a, ZH * ZHD, ZD);
                zrms(o, zt(h, "shared.ffn_norm.weight"), ZD);
                zmv(gu, zt(h, "shared.ffn_gate_up.weight"), o, ZD, 2 * ZF);
                zmv(mid, ZW(1, "zamba_gate_up_lora_a.weight"), o, ZD, ZR);
                zmv(add, ZW(1, "zamba_gate_up_lora_b.weight"), mid, ZR, 2 * ZF);
                for (int i = 0; i < 2 * ZF; i++) gu[i] += add[i];
                for (int i = 0; i < ZF; i++)
                    m[i] = 0.5 * gu[i] * (1.0 + erf(gu[i] / sqrt(2.0))) * gu[ZF + i];
                zmv(o, zt(h, "shared.ffn_down.weight"), m, ZF, ZD);
                zmv(t, ZW(1, "zamba_linear.weight"), o, ZD, ZD);
                for (int i = 0; i < ZD; i++) xin[i] += t[i];
            }
            /* The Mamba-2 mixer on RMSNorm(xin), residual x. */
            zrms(xin, ZW(l, "attn_norm.weight"), ZD);
            zmv(proj, ZW(l, "ssm_in.weight"), xin, ZD, ZP);
            const float *cw = ZW(l, "ssm_conv1d.weight"), *cb = ZW(l, "ssm_conv1d.bias");
            const float *dtb = ZW(l, "ssm_dt.bias"), *A = ZW(l, "ssm_a"), *Dd = ZW(l, "ssm_d");
            for (int c = 0; c < ZCD; c++) conv_in[l][p][c] = proj[ZI + c];
            static double xbc[ZCD];
            for (int c = 0; c < ZCD; c++) {
                double acc = cb[c];
                for (int k2 = 0; k2 < ZC; k2++) {
                    const int qp = p - (ZC - 1) + k2;
                    if (qp >= 0) acc += (double)cw[c * ZC + k2] * conv_in[l][qp][c];
                }
                xbc[c] = acc / (1.0 + exp(-acc));
            }
            for (int hh = 0; hh < ZNH; hh++) {
                double dt = proj[2 * ZI + 32 + hh] + dtb[hh];
                dt = dt > 20.0 ? dt : log(1.0 + exp(dt));
                if (dt < dt_min) dt = dt_min;
                const double dA = exp(dt * A[hh]);
                for (int i = 0; i < ZI / ZNH; i++) {
                    const double xv = xbc[hh * (ZI / ZNH) + i];
                    double acc = 0.0;
                    for (int k2 = 0; k2 < ZS; k2++) {
                        S[l][hh][i][k2] = S[l][hh][i][k2] * dA + xbc[ZI + k2] * xv * dt;
                        acc += S[l][hh][i][k2] * xbc[ZI + ZS + k2];
                    }
                    const double z = proj[hh * (ZI / ZNH) + i];
                    y[hh * (ZI / ZNH) + i] = (acc + Dd[hh] * xv) * (z / (1.0 + exp(-z)));
                }
            }
            double ss = 0.0;
            for (int i = 0; i < ZI; i++) ss += y[i] * y[i];
            const float *nw = ZW(l, "ssm_norm.weight");
            for (int i = 0; i < ZI; i++) y[i] *= nw[i] / sqrt(ss / ZI + 1e-5);
            zmv(out, ZW(l, "ssm_out.weight"), y, ZI, ZD);
            for (int i = 0; i < ZD; i++) x[p][i] += out[i];
        }
    }
#undef ZW
    static double fin[ZD], lg[V];
    for (int i = 0; i < ZD; i++) fin[i] = x[NP - 1][i];
    zrms(fin, zt(h, "output_norm.weight"), ZD);
    for (int r = 0; r < V; r++) {
        double a = 0.0;
        for (int i = 0; i < ZD; i++) a += (double)bf16_round(ef[(size_t)r * ZD + i]) * fin[i];
        lg[r] = a;
    }
    for (int r = 0; r < V; r++) logits[r] = (float)lg[r];
}

static void test_zamba2(void) {
    int saved = D;
    D = NH_D;
    GGUFHeader *h = build_zamba2();
    Loaded L;
    TernaryError e = load(h, &L);
    char lm[128];
    snprintf(lm, sizeof(lm), "zamba2 fixture loads, every tensor used (e %d, unused %d)", (int)e,
             (int)weights_gguf_last_unused_count());
    TEST_ASSERT(e == TN_OK && weights_gguf_last_unused_count() == 0, lm);
    if (e == TN_OK) {
        NemotronHWeights *nw = L.w.nemo;
        NemoLayer *Z = &nw->layers[1];
        TEST_ASSERT(nw && nw->layers[0].kind == NEMO_MAMBA && Z->kind == NEMO_ZAMBA &&
                        nw->n_attn == 1 && nw->n_ssm == 2 && nw->rope_freq &&
                        nw->head_dim == 2 * NH_D / 4 && nw->zamba_hidden == 128 &&
                        nw->lora_rank == 8 && nw->ssm.dt_min == 0.5f &&
                        fabsf(nw->attn_scale - 1.0f / sqrtf(64.0f)) < 1e-6f,
                    "zamba2: Mamba-2 then the shared block, 2 dim heads, the dt floor");
        float dec[V], chunk[V], base[V];
        const int ran = granite_hybrid_run(&L, dec, chunk);
        int close = 1, finite = 1;
        for (int v = 0; v < V; v++) {
            close &= fabsf(chunk[v] - dec[v]) <= 1e-4f * (1.0f + fabsf(dec[v]));
            finite &= isfinite(dec[v]);
        }
        TEST_ASSERT(ran && finite && close, "zamba2 chunk's last-row logits == decode");
        float ref[V], dr = 0.0f, mr = 0.0f;
        ref_zamba2(h, ref);
        for (int v = 0; v < V; v++) {
            dr = fmaxf(dr, fabsf(dec[v] - ref[v]));
            mr = fmaxf(mr, fabsf(ref[v]));
        }
        snprintf(lm, sizeof(lm), "zamba2 matches the scalar reference (%.3g of %.3g)", (double)dr,
                 (double)mr);
        TEST_ASSERT(dr <= 1e-4f * (1.0f + mr), lm);
        memcpy(base, dec, sizeof(base));
        float d[3] = { 0.0f, 0.0f, 0.0f };
        for (int c = 0; c < 3; c++) {
            const float dt_min = nw->ssm.dt_min;
            const float *in_norm = Z->zamba.in_norm;
            static float half[2 * NH_D];
            if (c == 0) Z->kind = NEMO_MAMBA;
            if (c == 1) nw->ssm.dt_min = 0.0f;
            if (c == 2) {   /* the embedding half's norm weights zeroed */
                memcpy(half, in_norm, sizeof(half));
                memset(half + NH_D, 0, NH_D * sizeof(float));
                Z->zamba.in_norm = half;
            }
            if (granite_hybrid_run(&L, dec, chunk))
                for (int v = 0; v < V; v++) d[c] = fmaxf(d[c], fabsf(dec[v] - base[v]));
            Z->kind = NEMO_ZAMBA;
            nw->ssm.dt_min = dt_min;
            Z->zamba.in_norm = in_norm;
        }
        char msg[160];
        snprintf(msg, sizeof(msg), "zamba2: the shared block, the dt floor and the embedding half "
                 "each change it (%.2g %.2g %.2g)", (double)d[0], (double)d[1], (double)d[2]);
        TEST_ASSERT(d[0] > 1e-4f && d[1] > 1e-4f && d[2] > 1e-4f, msg);
    }
    unload(&L, h);
    D = saved;
}

/* Jamba (jamba, llama.cpp jamba.cpp): a Mamba-1 layer with the dt/B/C
 * RMSNorms and an attention layer (head_count_kv [0, 2], no RoPE), each
 * followed by a dense SwiGLU FFN; expert_count 1 (Jamba Reasoning 3B). The
 * Mamba-1 rows are checked against a scalar step-by-step reference of the
 * mixer (the conv, the scan, the norms, the gate); a 3-row chunk ends on
 * the token-by-token logits; without the dt/B/C norms the logits differ.
 * Routed experts (expert_count 16) are refused. */
enum { JD = NH_D, JDI = 64, JDS = 4, JDR = 8, JDC = 4 };
static GGUFHeader *build_jamba(int experts) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "jamba");
    static const int32_t kv[2] = { 0, 2 };
    meta_arch_u32(h, "embedding_length", JD);
    meta_arch_u32(h, "block_count", 2);
    meta_arch_u32(h, "attention.head_count", 4);
    meta_arch_i32_array(h, "attention.head_count_kv", kv, 2);
    meta_arch_u32(h, "feed_forward_length", 128);
    meta_arch_u32(h, "ssm.conv_kernel", JDC);
    meta_arch_u32(h, "ssm.inner_size", JDI);
    meta_arch_u32(h, "ssm.state_size", JDS);
    meta_arch_u32(h, "ssm.time_step_rank", JDR);
    meta_arch_u32(h, "expert_count", (uint32_t)experts);
    meta_arch_u32(h, "expert_used_count", 1);
    meta_arch_u32(h, "vocab_size", V);
    tensor_f32(h, "token_embd.weight", JD, V);
    tensor_f32(h, "output.weight", JD, V);
    tensor_f32(h, "output_norm.weight", JD, 0);
    for (int l = 0; l < 2; l++) {
        char n[96];
#define JT(suffix, a, b) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tensor_f32(h, n, a, b))
        JT("attn_norm.weight", JD, 0);
        JT("ffn_norm.weight", JD, 0);
        JT("ffn_gate.weight", JD, 128);
        JT("ffn_up.weight", JD, 128);
        JT("ffn_down.weight", 128, JD);
#undef JT
    }
    tensor_f32(h, "blk.0.ssm_in.weight", JD, 2 * JDI);
    tensor_f32(h, "blk.0.ssm_x.weight", JDI, JDR + 2 * JDS);
    tensor_f32(h, "blk.0.ssm_dt.weight", JDR, JDI);
    tensor_f32(h, "blk.0.ssm_dt.bias", JDI, 0);
    tensor_f32(h, "blk.0.ssm_out.weight", JDI, JD);
    tensor_f32(h, "blk.0.ssm_conv1d.weight", JDC, JDI);
    tensor_f32(h, "blk.0.ssm_conv1d.bias", JDI, 0);
    tensor_f32(h, "blk.0.ssm_a", JDS, JDI);
    tensor_f32(h, "blk.0.ssm_d", JDI, 0);
    tensor_f32(h, "blk.0.ssm_dt_norm.weight", JDR, 0);
    tensor_f32(h, "blk.0.ssm_b_norm.weight", JDS, 0);
    tensor_f32(h, "blk.0.ssm_c_norm.weight", JDS, 0);
    float *A = (float *)find_mut(h, "blk.0.ssm_a")->data;   /* negative, as -exp(A_log) */
    for (int i = 0; i < JDI * JDS; i++) A[i] = -0.5f - 0.1f * (float)(i % 7);
    /* Weights large enough for the mixer, and its norms, to show in the
     * logits (tensor_f32's values are within 0.1; the gated scan's output
     * is small, so ssm_out is large). */
    static const char *const big[] = { "blk.0.ssm_in.weight", "blk.0.ssm_x.weight",
                                        "blk.0.ssm_dt.weight", "blk.0.ssm_out.weight" };
    for (int b = 0; b < 4; b++) {
        GGUFTensor *t = find_mut(h, big[b]);
        for (size_t i = 0; i < t->size_bytes / sizeof(float); i++)
            ((float *)t->data)[i] = (b == 3 ? 40.0f : 0.6f) * sinf(0.9f * (float)i + (float)b);
    }
    tensor_f32(h, "blk.1.attn_q.weight", JD, 256);
    tensor_f32(h, "blk.1.attn_k.weight", JD, 128);
    tensor_f32(h, "blk.1.attn_v.weight", JD, 128);
    tensor_f32(h, "blk.1.attn_output.weight", 256, JD);
    to_q8_0(h, "token_embd.weight");
    to_q8_0(h, "output.weight");
    return h;
}

static float jm_silu(float v) { return v / (1.0f + expf(-v)); }

/* The Mamba-1 mixer of layer 0 for n rows of xn ([n][JD]) from a zero state,
 * step by step (llama.cpp build_mamba_layer with the dt/B/C norms). */
static void ref_jamba_mixer(GGUFHeader *h, const float *xn, int n, float *out) {
    float cst[JDI][JDC - 1], sst[JDI][JDS];
    memset(cst, 0, sizeof(cst));
    memset(sst, 0, sizeof(sst));
    for (int t = 0; t < n; t++) {
        float xz[2 * JDI], xc[JDI], xdb[JDR + 2 * JDS], dt[JDI], y[JDI];
        ref_matvec(xz, xn + (size_t)t * JD, tdata(h, "blk.0.ssm_in.weight"), JD, 2 * JDI);
        const float *cw = tdata(h, "blk.0.ssm_conv1d.weight");
        const float *cb = tdata(h, "blk.0.ssm_conv1d.bias");
        for (int c = 0; c < JDI; c++) {
            float acc = cb[c];
            for (int k = 0; k < JDC - 1; k++) acc += cw[c * JDC + k] * cst[c][k];
            acc += cw[c * JDC + JDC - 1] * xz[c];
            for (int k = 0; k < JDC - 2; k++) cst[c][k] = cst[c][k + 1];
            cst[c][JDC - 2] = xz[c];
            xc[c] = jm_silu(acc);
        }
        ref_matvec(xdb, xc, tdata(h, "blk.0.ssm_x.weight"), JDI, JDR + 2 * JDS);
        ref_rmsnorm(xdb, xdb, tdata(h, "blk.0.ssm_dt_norm.weight"), JDR);
        ref_rmsnorm(xdb + JDR, xdb + JDR, tdata(h, "blk.0.ssm_b_norm.weight"), JDS);
        ref_rmsnorm(xdb + JDR + JDS, xdb + JDR + JDS, tdata(h, "blk.0.ssm_c_norm.weight"), JDS);
        ref_matvec(dt, xdb, tdata(h, "blk.0.ssm_dt.weight"), JDR, JDI);
        const float *A = tdata(h, "blk.0.ssm_a"), *Dv = tdata(h, "blk.0.ssm_d");
        const float *dtb = tdata(h, "blk.0.ssm_dt.bias");
        for (int c = 0; c < JDI; c++) {
            const float v = dt[c] + dtb[c], d = v > 20.0f ? v : log1pf(expf(v));
            float yc = 0.0f;
            for (int k = 0; k < JDS; k++) {
                sst[c][k] = sst[c][k] * expf(d * A[c * JDS + k]) + d * xdb[JDR + k] * xc[c];
                yc += sst[c][k] * xdb[JDR + JDS + k];
            }
            y[c] = (yc + Dv[c] * xc[c]) * jm_silu(xz[JDI + c]);
        }
        ref_matvec(out + (size_t)t * JD, y, tdata(h, "blk.0.ssm_out.weight"), JDI, JD);
    }
}

static void test_jamba(void) {
    int saved = D;
    D = JD;
    GGUFHeader *h = build_jamba(1);
    Loaded L;
    TernaryError e = load(h, &L);
    TEST_ASSERT(e == TN_OK && weights_gguf_last_unused_count() == 0,
                "jamba fixture loads, every tensor used");
    if (e == TN_OK) {
        NemotronHWeights *nw = L.w.nemo;
        TEST_ASSERT(nw && nw->layers[0].kind == NEMO_MAMBA1 && nw->layers[1].kind == NEMO_ATTN &&
                        nw->n_ssm1 == 1 && nw->n_attn == 1 && nw->layers[0].ffn.gate &&
                        nw->layers[0].mamba1.dt_norm && !nw->rope_freq,
                    "jamba: Mamba-1 then attention, a dense FFN on each, the dt/B/C norms");
        /* The mixer on 3 rows against the scalar reference. */
        float xn[3 * JD], got[3 * JD], ref[3 * JD];
        for (int i = 0; i < 3 * JD; i++) xn[i] = 0.5f * sinf(0.37f * (float)i + 0.2f);
        float conv[JDI * (JDC - 1)], ssm[JDI * JDS];
        memset(conv, 0, sizeof(conv));
        memset(ssm, 0, sizeof(ssm));
        const Mamba1Run run = { 0, 3, conv, ssm };
        TernaryError me = mamba1_forward_runs(got, xn, 3, JD, &nw->layers[0].mamba1, &nw->ssm1,
                                              &run, 1, NULL);
        ref_jamba_mixer(h, xn, 3, ref);
        float d = 0.0f, mx = 0.0f;
        for (int i = 0; i < 3 * JD; i++) {
            d = fmaxf(d, fabsf(got[i] - ref[i]));
            mx = fmaxf(mx, fabsf(ref[i]));
        }
        char msg[128];
        snprintf(msg, sizeof(msg), "jamba Mamba-1 mixer matches the reference (%.3g of %.3g)",
                 (double)d, (double)mx);
        TEST_ASSERT(me == TN_OK && mx > 0.0f && d <= 1e-4f * mx, msg);
        float dec[V], chunk[V], base[V];
        const int ran = granite_hybrid_run(&L, dec, chunk);
        int close = 1, finite = 1;
        for (int v = 0; v < V; v++) {
            close &= fabsf(chunk[v] - dec[v]) <= 1e-4f * (1.0f + fabsf(dec[v]));
            finite &= isfinite(dec[v]);
        }
        TEST_ASSERT(ran && finite && close, "jamba chunk's last-row logits == decode");
        memcpy(base, dec, sizeof(base));
        Mamba1Layer keep = nw->layers[0].mamba1;
        nw->layers[0].mamba1.dt_norm = nw->layers[0].mamba1.b_norm = NULL;
        nw->layers[0].mamba1.c_norm = NULL;
        float dn = 0.0f;
        if (granite_hybrid_run(&L, dec, chunk))
            for (int v = 0; v < V; v++) dn = fmaxf(dn, fabsf(dec[v] - base[v]));
        nw->layers[0].mamba1 = keep;
        float bmx = 0.0f;
        for (int v = 0; v < V; v++) bmx = fmaxf(bmx, fabsf(base[v]));
        snprintf(msg, sizeof(msg), "jamba: the dt/B/C norms change the logits (%.3g of %.3g)",
                 (double)dn, (double)bmx);
        TEST_ASSERT(dn > 1e-3f * bmx, msg);
    }
    unload(&L, h);
    h = build_jamba(16);
    char why[512];
    e = load_capture(h, &L, why, sizeof(why));
    TEST_ASSERT(e == TN_ERR_UNSUPPORTED && strstr(why, "routed experts") != NULL,
                "jamba with 16 experts refused with the reason");
    unload(&L, h);
    D = saved;
}

/* LFM2 (lfm2, llama.cpp lfm2.cpp and lfm-base.cpp): a short-conv layer,
 * then an attention layer with per-head Q/K RMSNorms and NEOX RoPE, each
 * followed by a SwiGLU FFN; the final norm is token_embd_norm. LD wide, 4
 * heads of 16 (2 KV heads), 3 taps. */
enum { LD = NH_D, LH = 4, LKV = 2, LHD = NH_D / 4, LK = 3, LF = 128 };
static void ref_rope_neox(float *v, int hd, int pos, float theta);
/* LFM2-MoE (lfm2moe) variant of the fixture: layer 0 dense (the leading
 * block), layer 1 routed over LE experts, top LEK, with a selection bias
 * that changes the pick and a weights scale. */
enum { LE = 4, LEK = 2, LEF = 64 };
static int s_lfm2_moe;

static GGUFHeader *build_lfm2(int decision) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "%s", s_lfm2_moe ? "lfm2moe" : "lfm2");
    static const int32_t kv[2] = { 0, LKV };
    meta_arch_u32(h, "embedding_length", LD);
    meta_arch_u32(h, "block_count", 2);
    meta_arch_u32(h, "attention.head_count", LH);
    meta_arch_i32_array(h, "attention.head_count_kv", kv, 2);
    meta_arch_u32(h, "feed_forward_length", LF);
    meta_arch_u32(h, "shortconv.l_cache", LK);
    meta_arch_u32(h, "vocab_size", V);
    meta_f32(h, "rope.freq_base", 10000.0f);
    if (decision) meta_arch_u32(h, "decision.block_count", 1);
    tensor_f32(h, "token_embd.weight", LD, V);
    tensor_f32(h, "output.weight", LD, V);
    tensor_f32(h, "token_embd_norm.weight", LD, 0);
    if (s_lfm2_moe) {
        meta_arch_u32(h, "leading_dense_block_count", 1);
        meta_arch_u32(h, "expert_count", LE);
        meta_arch_u32(h, "expert_used_count", LEK);
        meta_arch_u32(h, "expert_feed_forward_length", LEF);
        meta_arch_u32(h, "expert_gating_func", 2);
        meta_f32(h, "expert_weights_scale", 1.5f);
    }
    for (int l = 0; l < 2; l++) {
        char n[96];
#define LT(suffix, a, b) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tensor_f32(h, n, a, b))
        LT("attn_norm.weight", LD, 0);
        LT("ffn_norm.weight", LD, 0);
        if (s_lfm2_moe && l == 1) {
            LT("ffn_gate_inp.weight", LD, LE);
            LT("exp_probs_b.bias", LE, 0);
            snprintf(n, sizeof(n), "blk.1.ffn_gate_exps.weight");
            tensor_f32_3d(h, n, LD, LEF, LE);
            snprintf(n, sizeof(n), "blk.1.ffn_up_exps.weight");
            tensor_f32_3d(h, n, LD, LEF, LE);
            snprintf(n, sizeof(n), "blk.1.ffn_down_exps.weight");
            tensor_f32_3d(h, n, LEF, LD, LE);
            continue;
        }
        LT("ffn_gate.weight", LD, LF);
        LT("ffn_up.weight", LD, LF);
        LT("ffn_down.weight", LF, LD);
#undef LT
    }
    tensor_f32(h, "blk.0.shortconv.in_proj.weight", LD, 3 * LD);
    tensor_f32(h, "blk.0.shortconv.out_proj.weight", LD, LD);
    tensor_f32(h, "blk.0.shortconv.conv.weight", LK, LD);
    tensor_f32(h, "blk.1.attn_q.weight", LD, LH * LHD);
    tensor_f32(h, "blk.1.attn_k.weight", LD, LKV * LHD);
    tensor_f32(h, "blk.1.attn_v.weight", LD, LKV * LHD);
    tensor_f32(h, "blk.1.attn_output.weight", LH * LHD, LD);
    tensor_f32(h, "blk.1.attn_q_norm.weight", LHD, 0);
    tensor_f32(h, "blk.1.attn_k_norm.weight", LHD, 0);
    /* Values that make each piece show in the logits: tensor_f32's are
     * within 0.1 and repeat every 11; the norms vary per element, the conv
     * and its projections are large. */
    if (s_lfm2_moe) {
        static const char *const rt[] = { "blk.1.ffn_gate_inp.weight", "blk.1.exp_probs_b.bias",
                                          "blk.1.ffn_gate_exps.weight", "blk.1.ffn_up_exps.weight",
                                          "blk.1.ffn_down_exps.weight" };
        /* Each expert's weights its own scale (expert e x (1 + e)), so a
         * different pick or weight shows in the logits. */
        for (int b = 0; b < 5; b++) {
            GGUFTensor *t = find_mut(h, rt[b]);
            const float a = b == 0 ? 0.4f : b == 1 ? 0.3f : b == 4 ? 40.0f : 1.5f;
            const size_t n = t->size_bytes / sizeof(float), per = b < 2 ? n : n / LE;
            for (size_t i = 0; i < n; i++)
                ((float *)t->data)[i] = a * (b < 2 ? 1.0f : (float)(1 + i / per)) *
                                        sinf(1.3f * (float)i + 0.9f * (float)b);
        }
        /* The bias puts expert LE - 1 in every row's pick; its weight stays
         * the unbiased probability's. */
        float *bias = (float *)find_mut(h, "blk.1.exp_probs_b.bias")->data;
        for (int e = 0; e < LE; e++) bias[e] = e == LE - 1 ? 2.0f : 0.0f;
    }
    static const char *const big[] = { "blk.0.shortconv.in_proj.weight",
                                        "blk.0.shortconv.out_proj.weight",
                                        "blk.0.shortconv.conv.weight", "blk.1.attn_q_norm.weight",
                                        "blk.1.attn_k_norm.weight", "blk.1.attn_q.weight",
                                        "blk.1.attn_k.weight" };
    for (int b = 0; b < 7; b++) {
        GGUFTensor *t = find_mut(h, big[b]);
        const float a = b < 2 ? 0.5f : b == 2 ? 1.5f : b < 5 ? 0.8f : 0.4f;
        for (size_t i = 0; i < t->size_bytes / sizeof(float); i++)
            ((float *)t->data)[i] = (b == 3 || b == 4 ? 1.0f : 0.0f) +
                                    a * sinf(0.7f * (float)i + 0.3f * (float)b);
    }
    return h;
}

/* Layer l's FFN on row x in place: x += down(SiLU(gate xn) * up xn), xn =
 * RMSNorm(x) * ffn_norm. */
static void ref_lfm2_ffn(GGUFHeader *h, int l, float *x) {
    char n[96];
    float xn[LD], g[LF], u[LF], o[LD];
#define LN(suffix) (snprintf(n, sizeof(n), "blk.%d." suffix, l), n)
    ref_rmsnorm(xn, x, tdata(h, LN("ffn_norm.weight")), LD);
    if (s_lfm2_moe && l == 1) {
        /* sigmoid router, top LEK by p + bias, p / sum * 1.5 (lfm-base.cpp). */
        float lg[LE], p[LE], sel[LE];
        ref_matvec(lg, xn, tdata(h, LN("ffn_gate_inp.weight")), LD, LE);
        for (int e = 0; e < LE; e++) {
            p[e] = 1.0f / (1.0f + expf(-lg[e]));
            sel[e] = p[e] + tdata(h, LN("exp_probs_b.bias"))[e];
        }
        int pick[LEK];
        for (int k = 0; k < LEK; k++) {
            int best = -1;
            for (int e = 0; e < LE; e++) {
                int used = 0;
                for (int j = 0; j < k; j++) used |= pick[j] == e;
                if (!used && (best < 0 || sel[e] > sel[best])) best = e;
            }
            pick[k] = best;
        }
        float sum = 0.0f;
        for (int k = 0; k < LEK; k++) sum += p[pick[k]];
        for (int k = 0; k < LEK; k++) {
            const int e = pick[k];
            float ge[LEF], ue[LEF], de[LD];
            ref_matvec(ge, xn, tdata(h, LN("ffn_gate_exps.weight")) + (size_t)e * LEF * LD, LD,
                       LEF);
            ref_matvec(ue, xn, tdata(h, LN("ffn_up_exps.weight")) + (size_t)e * LEF * LD, LD, LEF);
            for (int i = 0; i < LEF; i++) ge[i] = ge[i] / (1.0f + expf(-ge[i])) * ue[i];
            ref_matvec(de, ge, tdata(h, LN("ffn_down_exps.weight")) + (size_t)e * LD * LEF, LEF,
                       LD);
            for (int i = 0; i < LD; i++) x[i] += p[e] / sum * 1.5f * de[i];
        }
        return;
    }
    ref_matvec(g, xn, tdata(h, LN("ffn_gate.weight")), LD, LF);
    ref_matvec(u, xn, tdata(h, LN("ffn_up.weight")), LD, LF);
    for (int i = 0; i < LF; i++) g[i] = g[i] / (1.0f + expf(-g[i])) * u[i];
    ref_matvec(o, g, tdata(h, LN("ffn_down.weight")), LF, LD);
#undef LN
    for (int i = 0; i < LD; i++) x[i] += o[i];
}

/* Scalar LFM2 forward of tokens 1 .. n_pos (llama.cpp lfm2.cpp graph):
 * logits of the last. */
static void ref_lfm2(GGUFHeader *h, int n_pos, float *logits) {
    enum { NP = 8 };
    static float x[NP][LD], bx[NP][LD], K[NP][LKV * LHD], Vv[NP][LKV * LHD];
    const float *emb = tdata(h, "token_embd.weight");
    for (int t = 0; t < n_pos; t++) memcpy(x[t], emb + (size_t)(t + 1) * LD, sizeof(x[t]));
    /* Layer 0: the short convolution over the sequence, then the FFN. */
    for (int t = 0; t < n_pos; t++) {
        float xn[LD], bcx[3 * LD];
        ref_rmsnorm(xn, x[t], tdata(h, "blk.0.attn_norm.weight"), LD);
        ref_matvec(bcx, xn, tdata(h, "blk.0.shortconv.in_proj.weight"), LD, 3 * LD);
        for (int i = 0; i < LD; i++) bx[t][i] = bcx[i] * bcx[2 * LD + i];
        const float *cw = tdata(h, "blk.0.shortconv.conv.weight");
        float y[LD], o[LD];
        for (int i = 0; i < LD; i++) {
            float acc = 0.0f;
            for (int k = 0; k < LK; k++) {
                const int tt = t - (LK - 1) + k;
                if (tt >= 0) acc += cw[i * LK + k] * bx[tt][i];
            }
            y[i] = bcx[LD + i] * acc;
        }
        ref_matvec(o, y, tdata(h, "blk.0.shortconv.out_proj.weight"), LD, LD);
        for (int i = 0; i < LD; i++) x[t][i] += o[i];
        ref_lfm2_ffn(h, 0, x[t]);
    }
    /* Layer 1: attention (QK norms, NEOX RoPE, GQA, 1/sqrt), then the FFN. */
    float q[LH * LHD];
    for (int t = 0; t < n_pos; t++) {
        float xn[LD];
        ref_rmsnorm(xn, x[t], tdata(h, "blk.1.attn_norm.weight"), LD);
        ref_matvec(K[t], xn, tdata(h, "blk.1.attn_k.weight"), LD, LKV * LHD);
        ref_matvec(Vv[t], xn, tdata(h, "blk.1.attn_v.weight"), LD, LKV * LHD);
        for (int kh = 0; kh < LKV; kh++) {
            float *kr = K[t] + kh * LHD;
            ref_rmsnorm(kr, kr, tdata(h, "blk.1.attn_k_norm.weight"), LHD);
            ref_rope_neox(kr, LHD, t, 10000.0f);
        }
    }
    for (int t = 0; t < n_pos; t++) {
        float xn[LD], ao[LH * LHD], o[LD];
        ref_rmsnorm(xn, x[t], tdata(h, "blk.1.attn_norm.weight"), LD);
        ref_matvec(q, xn, tdata(h, "blk.1.attn_q.weight"), LD, LH * LHD);
        for (int hh = 0; hh < LH; hh++) {
            float *qh = q + hh * LHD;
            ref_rmsnorm(qh, qh, tdata(h, "blk.1.attn_q_norm.weight"), LHD);
            ref_rope_neox(qh, LHD, t, 10000.0f);
            const int kh = hh / (LH / LKV);
            float sc[NP], mx = -INFINITY, sum = 0.0f;
            for (int j = 0; j <= t; j++) {
                float d = 0.0f;
                for (int i = 0; i < LHD; i++) d += qh[i] * K[j][kh * LHD + i];
                sc[j] = d / sqrtf((float)LHD);
                if (sc[j] > mx) mx = sc[j];
            }
            for (int j = 0; j <= t; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
            for (int i = 0; i < LHD; i++) {
                float acc = 0.0f;
                for (int j = 0; j <= t; j++) acc += sc[j] / sum * Vv[j][kh * LHD + i];
                ao[hh * LHD + i] = acc;
            }
        }
        ref_matvec(o, ao, tdata(h, "blk.1.attn_output.weight"), LH * LHD, LD);
        for (int i = 0; i < LD; i++) x[t][i] += o[i];
        ref_lfm2_ffn(h, 1, x[t]);
    }
    float xn[LD];
    ref_rmsnorm(xn, x[n_pos - 1], tdata(h, "token_embd_norm.weight"), LD);
    const float *head = tdata(h, "output.weight");
    for (int v = 0; v < V; v++) {
        float acc = 0.0f;
        for (int i = 0; i < LD; i++) acc += bf16_round(head[v * LD + i]) * xn[i];
        logits[v] = acc;
    }
}

static void test_lfm2(void) {
    int saved = D;
    D = LD;
    GGUFHeader *h = build_lfm2(0);
    Loaded L;
    TernaryError e = load(h, &L);
    TEST_ASSERT(e == TN_OK && weights_gguf_last_unused_count() == 0,
                "lfm2 fixture loads, every tensor used");
    if (e == TN_OK) {
        const NemotronHWeights *nw = L.w.nemo;
        TEST_ASSERT(nw && nw->layers[0].kind == NEMO_SHORTCONV && nw->layers[1].kind == NEMO_ATTN &&
                        nw->n_conv == 1 && nw->conv_len == LK && nw->layers[1].attn.q_norm &&
                        nw->rope_freq && nw->layers[0].ffn.gate,
                    "lfm2: a short conv, then attention with QK norms and RoPE, an FFN on each");
        float ref[V], dec[V], chunk[V], mx = 0.0f, d1 = 0.0f, d2 = 0.0f;
        ref_lfm2(h, 3, ref);
        const int ran = granite_hybrid_run(&L, dec, chunk);
        for (int v = 0; v < V; v++) {
            mx = fmaxf(mx, fabsf(ref[v]));
            d1 = fmaxf(d1, fabsf(dec[v] - ref[v]));
            d2 = fmaxf(d2, fabsf(chunk[v] - ref[v]));
        }
        char msg[160];
        snprintf(msg, sizeof(msg), "lfm2 decode and prompt chunk match the reference (%.3g, %.3g "
                 "of %.3g)", (double)d1, (double)d2, (double)mx);
        TEST_ASSERT(ran && mx > 0.0f && d1 <= 1e-4f * mx + 1e-5f && d2 <= 1e-4f * mx + 1e-5f, msg);
    }
    unload(&L, h);
    h = build_lfm2(1);
    char why[512];
    e = load_capture(h, &L, why, sizeof(why));
    TEST_ASSERT(e == TN_ERR_UNSUPPORTED && strstr(why, "decision") != NULL,
                "an lfm2 decision model is refused with the reason");
    unload(&L, h);
    /* LFM2-MoE: the same layers, layer 1's FFN routed. */
    s_lfm2_moe = 1;
    h = build_lfm2(0);
    e = load(h, &L);
    TEST_ASSERT(e == TN_OK && weights_gguf_last_unused_count() == 0,
                "lfm2moe fixture loads, every tensor used");
    if (e == TN_OK) {
        const NemotronHWeights *nw = L.w.nemo;
        TEST_ASSERT(nw && nw->n_dense_lead == 1 && !nw->layers[0].ffn.router &&
                        nw->layers[1].ffn.router && nw->layers[1].ffn.n_expert == LE &&
                        nw->layers[1].ffn.top_k == LEK && nw->layers[1].ffn.w_scale == 1.5f,
                    "lfm2moe: a dense leading layer, then routed experts");
        float ref[V], dec[V], chunk[V], mx = 0.0f, d1 = 0.0f, d2 = 0.0f;
        ref_lfm2(h, 3, ref);
        const int ran = granite_hybrid_run(&L, dec, chunk);
        for (int v = 0; v < V; v++) {
            mx = fmaxf(mx, fabsf(ref[v]));
            d1 = fmaxf(d1, fabsf(dec[v] - ref[v]));
            d2 = fmaxf(d2, fabsf(chunk[v] - ref[v]));
        }
        char msg[160];
        snprintf(msg, sizeof(msg), "lfm2moe decode and prompt chunk match the reference (%.3g, "
                 "%.3g of %.3g)", (double)d1, (double)d2, (double)mx);
        TEST_ASSERT(ran && mx > 0.0f && d1 <= 1e-4f * mx + 1e-5f && d2 <= 1e-4f * mx + 1e-5f, msg);
    }
    unload(&L, h);
    s_lfm2_moe = 0;
    D = saved;
}

/* ── Inkling 2 (inkling2_loop, transformer/inkling2.h) ─────────────────
 * An 8-layer fixture with every piece live: sliding (window IW) and full
 * layers alternating, blocks of 2, the loop core [2, 6) (two blocks, so a
 * later pass's bank holds one) run twice, 4
 * experts top 2 with a selection bias, a padded vocabulary (IVP rows, IV
 * of them real) and the soft cap. ref_inkling recomputes every position
 * from scratch as llama.cpp's inkling2.cpp graph does. */
static void meta_arch_bool_array(GGUFHeader *h, const char *suffix, const uint8_t *v, int n);
enum { ID = 32, IHD = 8, IH = 4, IKV = 2, IR = 4, IX = 6, IW = 3, IB = 2, IK = 3, IE = 4,
       IEK = 2, IF = 32, IL = 8, IV = 6, IVP = 8, IRK = 4, ILS = 2, ILE = 6, INP = 2 };
#define INK_SLOTS (IL + (INP - 1) * (ILE - ILS))

/* tensor_f32 with values a * sin(0.7 i + salt) + bias. */
static void ink_t(GGUFHeader *h, const char *name, uint64_t ne0, uint64_t ne1, float a, float bias,
                  int salt) {
    tensor_f32(h, name, ne0, ne1);
    GGUFTensor *t = &h->tensors[h->n_tensors - 1];
    float *d = (float *)t->data;
    for (uint64_t k = 0; k < ne0 * (ne1 ? ne1 : 1); k++)
        d[k] = bias + a * sinf(0.7f * (float)k + 0.37f * (float)salt);
}

static GGUFHeader *build_inkling(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "inkling2_loop");
    static const int32_t heads[IL] = { IH, IH, IH, IH, IH, IH, IH, IH };
    static const int32_t kvh[IL] = { IKV, IKV, IKV, IKV, IKV, IKV, IKV, IKV };
    static const int32_t ff[IL] = { IF, IF, IF, IF, IF, IF, IF, IF };
    static const uint8_t swa[IL] = { 1, 0, 1, 0, 1, 0, 1, 0 };
    meta_arch_u32(h, "embedding_length", ID);
    meta_arch_u32(h, "block_count", IL);
    meta_arch_i32_array(h, "attention.head_count", heads, IL);
    meta_arch_i32_array(h, "attention.head_count_kv", kvh, IL);
    meta_arch_u32(h, "feed_forward_length", IF);
    meta_arch_i32_array(h, "expert_feed_forward_length", ff, IL);
    meta_arch_u32(h, "attention.key_length", IHD);
    meta_arch_u32(h, "attention.value_length", IHD);
    meta_arch_u32(h, "expert_count", IE);
    meta_arch_u32(h, "expert_used_count", IEK);
    meta_arch_u32(h, "vocab_size", IVP);
    meta_arch_u32(h, "vocab_size_unpadded", IV);
    meta_arch_u32(h, "attention.relative_length", IR);
    meta_arch_u32(h, "attention.relative_extent", IX);
    meta_arch_u32(h, "attention.sliding_window", IW);
    meta_arch_bool_array(h, "attention.sliding_window_pattern", swa, IL);
    meta_arch_u32(h, "attn_res.block_size", IB);
    meta_arch_u32(h, "shortconv.l_cache", IK);
    meta_arch_u32(h, "attention.log_scale_floor", 2);
    meta_arch_u32(h, "loop.start", ILS);
    meta_arch_u32(h, "loop.end", ILE);
    meta_arch_u32(h, "loop.count", INP);
    meta_arch_u32(h, "loop.gate_rank", IRK);
    meta_f32(h, "attention.layer_norm_rms_epsilon", 1e-6f);
    meta_f32(h, "attention.qk_clip", 2.5f);
    meta_f32(h, "attention.relative_clip", 1.5f);
    meta_f32(h, "attention.log_scale_alpha", 0.5f);
    meta_f32(h, "activation.situ_beta", 2.0f);
    meta_f32(h, "activation.situ_linear_beta", 3.0f);
    meta_f32(h, "expert_weights_scale", 2.0f);
    meta_f32(h, "final_logit_softcapping", 4.0f);
    int salt = 1;
    ink_t(h, "token_embd.weight", ID, IVP, 1.0f, 0.0f, salt++);
    ink_t(h, "token_embd_norm.weight", ID, 0, 0.3f, 1.0f, salt++);
    ink_t(h, "output.weight", ID, IVP, 0.5f, 0.0f, salt++);
    ink_t(h, "output_norm.weight", ID, 0, 0.3f, 1.0f, salt++);
    ink_t(h, "output_res_query.weight", ID, 0, 2.0f, 0.0f, salt++);
    for (int l = 0; l < IL; l++) {
        char n[96];
#define IT(suffix, a0, a1, amp, bias) (snprintf(n, sizeof(n), "blk.%d." suffix, l), \
                                       ink_t(h, n, a0, a1, amp, bias, salt++))
        const int ext = swa[l] ? IW : IX;
        IT("attn_q.weight", ID, IH * IHD, 0.4f, 0.0f);
        IT("attn_k.weight", ID, IKV * IHD, 0.4f, 0.0f);
        IT("attn_v.weight", ID, IKV * IHD, 0.4f, 0.0f);
        IT("attn_output.weight", IH * IHD, ID, 0.3f, 0.0f);
        IT("attn_gate.weight", ID, IH * IHD, 0.5f, 0.0f);
        IT("attn_q_clip.weight", IHD, IH, 0.5f, 1.0f);
        IT("attn_sink_proj.weight", ID, IH, 0.5f, 0.0f);
        IT("attn_rel.weight", ID, IR * IH, 0.5f, 0.0f);
        IT("attn_rel_bias.weight", IR, ext, 1.0f, 0.0f);
        IT("attn_rel_clip.weight", IR, IH, 0.5f, 1.0f);
        IT("attn_k_conv.weight", IK, IKV * IHD, 0.6f, 0.0f);
        IT("attn_v_conv.weight", IK, IKV * IHD, 0.6f, 0.0f);
        IT("attn_post_conv.weight", IK, ID, 0.6f, 0.0f);
        IT("ffn_post_conv.weight", IK, ID, 0.6f, 0.0f);
        if (swa[l]) {
            IT("attn_norm.weight", ID, 0, 0.3f, 1.0f);
        } else {
            IT("attn_q_inp_norm.weight", ID, 0, 0.3f, 1.0f);
            IT("attn_k_inp_norm.weight", ID, 0, 0.3f, 1.0f);
            IT("attn_v_inp_norm.weight", ID, 0, 0.3f, 1.0f);
            IT("attn_k_conv_proj.weight", ID, IK * IKV, 0.3f, 0.0f);
            IT("attn_v_conv_proj.weight", ID, IK * IKV, 0.3f, 0.0f);
        }
        if (l > 0) IT("attn_res_query.weight", ID, swa[l] ? 0 : 3, 2.0f, 0.0f);
        IT("ffn_res_query.weight", ID, 0, 2.0f, 0.0f);
        IT("ffn_norm.weight", ID, 0, 0.3f, 1.0f);
        IT("ffn_gate_inp.weight", ID, IE, 1.0f, 0.0f);
        IT("exp_probs_b.bias", IE, 0, 0.5f, 0.0f);
        snprintf(n, sizeof(n), "blk.%d.ffn_gate_up_exps.weight", l);
        tensor_f32_3d(h, n, ID, 2 * IF, IE);
        snprintf(n, sizeof(n), "blk.%d.ffn_down_exps.weight", l);
        tensor_f32_3d(h, n, IF, ID, IE);
        if (l >= ILS && l < ILE) {
            static const char *const kind[4] = { "q", "k", "v", "ffn" };
            for (int c = 0; c < 4; c++) {
                char sfx[64];
                snprintf(sfx, sizeof(sfx), "blk.%d.loop_%s_ctrl_down.weight", l, kind[c]);
                ink_t(h, sfx, 2 * ID, IRK, 0.5f, 0.0f, salt++);
                snprintf(sfx, sizeof(sfx), "blk.%d.loop_%s_ctrl_gain.weight", l, kind[c]);
                ink_t(h, sfx, IRK, ID, 0.8f, 0.0f, salt++);
                snprintf(sfx, sizeof(sfx), "blk.%d.loop_%s_ctrl_forget.weight", l, kind[c]);
                ink_t(h, sfx, IRK, ID, 0.8f, 0.0f, salt++);
            }
            IT("loop_msg_query.weight", ID, 4, 2.0f, 0.0f);
        }
#undef IT
    }
    return h;
}

/* ── the reference (scalar, every position recomputed) ── */

static float ink_rms0(float *o, const float *x, int n) {
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float sc = 1.0f / sqrtf((float)(ss / n) + 1e-6f);
    for (int i = 0; i < n; i++) o[i] = x[i] * sc;
    return sc;
}

static void ink_rmsg(float *o, const float *x, const float *g, int n) {
    ink_rms0(o, x, n);
    for (int i = 0; i < n; i++) o[i] *= g[i];
}

static void ink_clip(float *x, const float *g, int n, float t) {
    if (g) for (int i = 0; i < n; i++) x[i] *= g[i];
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)x[i] * x[i];
    const float nr = sqrtf((float)ss), sc = t / (nr > t ? nr : t);
    for (int i = 0; i < n; i++) x[i] *= sc;
}

/* The mix of states[0..ns) (raw, normed here) with query q. */
static void ink_mix(float *o, float (*st)[ID], int ns, const float *q) {
    float nst[16][ID], sc[16], mx = -INFINITY, sum = 0;
    for (int j = 0; j < ns; j++) {
        ink_rms0(nst[j], st[j], ID);
        sc[j] = 0;
        for (int i = 0; i < ID; i++) sc[j] += nst[j][i] * q[i];
        sc[j] /= sqrtf((float)ID);
        if (sc[j] > mx) mx = sc[j];
    }
    for (int j = 0; j < ns; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
    for (int i = 0; i < ID; i++) {
        o[i] = 0;
        for (int j = 0; j < ns; j++) o[i] += sc[j] / sum * nst[j][i];
    }
}

/* One controller: x += tanh(gain g) m - tanh(forget g) x. */
static void ink_ctrl(GGUFHeader *h, int l, const char *kind, float *x, const float *m) {
    char n[96];
    float cat[2 * ID], g[IRK], ga[ID], fo[ID];
    ink_rms0(cat, x, ID);
    ink_rms0(cat + ID, m, ID);
    snprintf(n, sizeof(n), "blk.%d.loop_%s_ctrl_down.weight", l, kind);
    ref_matvec(g, cat, tdata(h, n), 2 * ID, IRK);
    snprintf(n, sizeof(n), "blk.%d.loop_%s_ctrl_gain.weight", l, kind);
    ref_matvec(ga, g, tdata(h, n), IRK, ID);
    snprintf(n, sizeof(n), "blk.%d.loop_%s_ctrl_forget.weight", l, kind);
    ref_matvec(fo, g, tdata(h, n), IRK, ID);
    for (int i = 0; i < ID; i++) x[i] = x[i] - tanhf(fo[i]) * x[i] + tanhf(ga[i]) * m[i];
}

/* The causal conv with a residual of channel c over in[0..t] (rows of
 * stride), taps K, optional dynamic taps dyn[t][head][K]. */
static float ink_conv(const float *in, int stride, int t, int c, const float *w, const float *dyn,
                      int per_head, float norm) {
    float acc = 0, win[IK];
    for (int k = 0; k < IK; k++) {
        const int tt = t - (IK - 1) + k;
        win[k] = tt >= 0 ? in[(size_t)tt * stride + c] : 0.0f;
        acc += w[(size_t)c * IK + k] * win[k];
    }
    if (dyn)
        for (int lag = 0; lag < IK; lag++)
            acc += dyn[(c / per_head) * IK + lag] * win[IK - 1 - lag];
    return (win[IK - 1] + acc) / norm;
}

enum { INK_MAXP = 8 };
typedef struct {
    float x[INK_MAXP][ID];                /* the stream */
    float blocks[INK_MAXP][16][ID];       /* raw block states */
    int nb;
} InkRef;

static void ink_layer(GGUFHeader *h, int l, int n_pos, InkRef *S, float (*msg)[4][ID]) {
    static const uint8_t swa[IL] = { 1, 0, 1, 0, 1, 0, 1, 0 };
    char n[96];
#define LN(suffix) (snprintf(n, sizeof(n), "blk.%d." suffix, l), n)
    static float in[3][INK_MAXP][ID], q[INK_MAXP][IH * IHD], k[INK_MAXP][IKV * IHD],
        v[INK_MAXP][IKV * IHD];
    static float rr[INK_MAXP][IH * IR], sink[INK_MAXP][IH], gate[INK_MAXP][IH * IHD];
    static float kc[INK_MAXP][IKV * IK], vc[INK_MAXP][IKV * IK], kk[INK_MAXP][IKV * IHD],
        vv[INK_MAXP][IKV * IHD];
    static float ao[INK_MAXP][IH * IHD], o[INK_MAXP][ID], oc[INK_MAXP][ID];
    const float K2 = sqrtf((float)((swa[l] ? 1 : 2) * IK + 1)), K1 = sqrtf((float)(IK + 1));
    for (int t = 0; t < n_pos; t++) {
        float st[17][ID];
        for (int j = 0; j < S->nb; j++) memcpy(st[j], S->blocks[t][j], sizeof(st[j]));
        memcpy(st[S->nb], S->x[t], sizeof(st[0]));
        for (int j = 0; j < 3; j++) {
            if (l > 0)
                ink_mix(in[j][t], st, S->nb + 1,
                        tdata(h, LN("attn_res_query.weight")) + (swa[l] ? 0 : j) * ID);
            else memcpy(in[j][t], S->x[t], sizeof(in[j][t]));
            if (msg) ink_ctrl(h, l, j == 0 ? "q" : j == 1 ? "k" : "v", in[j][t], msg[t][j]);
            const char *g = swa[l] ? "attn_norm.weight" : j == 0 ? "attn_q_inp_norm.weight"
                          : j == 1 ? "attn_k_inp_norm.weight" : "attn_v_inp_norm.weight";
            snprintf(n, sizeof(n), "blk.%d.%s", l, g);
            ink_rmsg(in[j][t], in[j][t], tdata(h, n), ID);
        }
        ref_matvec(q[t], in[0][t], tdata(h, LN("attn_q.weight")), ID, IH * IHD);
        ref_matvec(k[t], in[1][t], tdata(h, LN("attn_k.weight")), ID, IKV * IHD);
        ref_matvec(v[t], in[2][t], tdata(h, LN("attn_v.weight")), ID, IKV * IHD);
        ref_matvec(rr[t], in[0][t], tdata(h, LN("attn_rel.weight")), ID, IH * IR);
        ref_matvec(sink[t], in[0][t], tdata(h, LN("attn_sink_proj.weight")), ID, IH);
        ref_matvec(gate[t], in[0][t], tdata(h, LN("attn_gate.weight")), ID, IH * IHD);
        if (!swa[l]) {
            ref_matvec(kc[t], in[1][t], tdata(h, LN("attn_k_conv_proj.weight")), ID, IKV * IK);
            ref_matvec(vc[t], in[2][t], tdata(h, LN("attn_v_conv_proj.weight")), ID, IKV * IK);
        }
    }
    for (int t = 0; t < n_pos; t++) {
        for (int c = 0; c < IKV * IHD; c++) {
            kk[t][c] = ink_conv(&k[0][0], IKV * IHD, t, c, tdata(h, LN("attn_k_conv.weight")),
                                swa[l] ? NULL : kc[t], IHD, K2);
            vv[t][c] = ink_conv(&v[0][0], IKV * IHD, t, c, tdata(h, LN("attn_v_conv.weight")),
                                swa[l] ? NULL : vc[t], IHD, K2);
        }
        const float p = (float)(t + 1) / 2.0f;
        const float tau = 1.0f + 0.5f * logf(p > 1.0f ? p : 1.0f);
        for (int hh = 0; hh < IH; hh++) {
            ink_clip(q[t] + hh * IHD, tdata(h, LN("attn_q_clip.weight")) + hh * IHD, IHD, 2.5f);
            ink_clip(rr[t] + hh * IR, tdata(h, LN("attn_rel_clip.weight")) + hh * IR, IR, 1.5f);
            if (!swa[l]) {
                for (int i = 0; i < IHD; i++) q[t][hh * IHD + i] *= tau;
                for (int i = 0; i < IR; i++) rr[t][hh * IR + i] *= tau;
            }
        }
        for (int hh = 0; hh < IKV; hh++) {
            ink_clip(kk[t] + hh * IHD, NULL, IHD, 2.5f);
            float tmp[IHD];
            double ss = 0;
            for (int i = 0; i < IHD; i++) ss += (double)vv[t][hh * IHD + i] * vv[t][hh * IHD + i];
            const float sc = 1.0f / sqrtf((float)(ss / IHD) + 1e-6f);
            for (int i = 0; i < IHD; i++) tmp[i] = vv[t][hh * IHD + i] * sc;
            memcpy(vv[t] + hh * IHD, tmp, sizeof(tmp));
        }
    }
    const int ext = swa[l] ? IW : IX;
    for (int t = 0; t < n_pos; t++) {
        for (int hh = 0; hh < IH; hh++) {
            const int kh = hh / (IH / IKV);
            const int lo = swa[l] && t - IW + 1 > 0 ? t - IW + 1 : 0;
            float sc[INK_MAXP], mx = 0.0f, sum = 1.0f;   /* the zero-logit sink */
            for (int j = lo; j <= t; j++) {
                float s = 0;
                for (int i = 0; i < IHD; i++) s += q[t][hh * IHD + i] * kk[j][kh * IHD + i];
                s = s / sqrtf((float)IHD) - sink[t][hh];
                const int d = t - j;
                if (d < ext)
                    for (int i = 0; i < IR; i++)
                        s += tdata(h, LN("attn_rel_bias.weight"))[d * IR + i] * rr[t][hh * IR + i];
                sc[j] = s;
                if (s > mx) mx = s;
            }
            sum = expf(0.0f - mx);
            for (int j = lo; j <= t; j++) { sc[j] = expf(sc[j] - mx); sum += sc[j]; }
            for (int i = 0; i < IHD; i++) {
                float a = 0;
                for (int j = lo; j <= t; j++) a += sc[j] * vv[j][kh * IHD + i];
                ao[t][hh * IHD + i] = a / sum / (1.0f + expf(-gate[t][hh * IHD + i]));
            }
        }
        ref_matvec(o[t], ao[t], tdata(h, LN("attn_output.weight")), IH * IHD, ID);
    }
    for (int t = 0; t < n_pos; t++)
        for (int c = 0; c < ID; c++)
            oc[t][c] = ink_conv(&o[0][0], ID, t, c, tdata(h, LN("attn_post_conv.weight")), NULL, 1,
                                K1);
    /* The block's start, then the MoE. */
    const int push = l % IB == 0;
    static float mo[INK_MAXP][ID], moc[INK_MAXP][ID];
    for (int t = 0; t < n_pos; t++) {
        if (push) {
            memcpy(S->blocks[t][S->nb], S->x[t], sizeof(S->x[t]));
            memcpy(S->x[t], oc[t], sizeof(oc[t]));
        } else {
            for (int i = 0; i < ID; i++) S->x[t][i] += oc[t][i];
        }
        float st[17][ID], xn[ID];
        const int nb = S->nb + push;
        for (int j = 0; j < nb; j++) memcpy(st[j], S->blocks[t][j], sizeof(st[j]));
        memcpy(st[nb], S->x[t], sizeof(st[0]));
        ink_mix(xn, st, nb + 1, tdata(h, LN("ffn_res_query.weight")));
        if (msg) ink_ctrl(h, l, "ffn", xn, msg[t][3]);
        ink_rmsg(xn, xn, tdata(h, LN("ffn_norm.weight")), ID);
        float lg[IE], pr[IE], sel[IE];
        ref_matvec(lg, xn, tdata(h, LN("ffn_gate_inp.weight")), ID, IE);
        for (int e = 0; e < IE; e++) {
            pr[e] = 1.0f / (1.0f + expf(-lg[e]));
            sel[e] = pr[e] + tdata(h, LN("exp_probs_b.bias"))[e];
        }
        int pick[IEK];
        for (int kq = 0; kq < IEK; kq++) {
            int best = -1;
            for (int e = 0; e < IE; e++) {
                int used = 0;
                for (int j = 0; j < kq; j++) used |= pick[j] == e;
                if (!used && (best < 0 || sel[e] > sel[best])) best = e;
            }
            pick[kq] = best;
        }
        float wsum = 0;
        for (int kq = 0; kq < IEK; kq++) wsum += pr[pick[kq]];
        memset(mo[t], 0, sizeof(mo[t]));
        for (int kq = 0; kq < IEK; kq++) {
            const int e = pick[kq];
            const float wgt = pr[e] / (wsum + 1e-20f) * 2.0f;
            const float *gu = tdata(h, LN("ffn_gate_up_exps.weight")) + (size_t)e * 2 * IF * ID;
            const float *dn = tdata(h, LN("ffn_down_exps.weight")) + (size_t)e * ID * IF;
            float g[2 * IF], hv[IF], dv[ID];
            ref_matvec(g, xn, gu, ID, 2 * IF);
            for (int i = 0; i < IF; i++)
                hv[i] = 2.0f * tanhf(g[i] / 2.0f) / (1.0f + expf(-g[i])) * 3.0f *
                        tanhf(g[IF + i] / 3.0f);
            ref_matvec(dv, hv, dn, IF, ID);
            for (int i = 0; i < ID; i++) mo[t][i] += wgt * dv[i];
        }
    }
    for (int t = 0; t < n_pos; t++)
        for (int c = 0; c < ID; c++)
            moc[t][c] = ink_conv(&mo[0][0], ID, t, c, tdata(h, LN("ffn_post_conv.weight")), NULL, 1,
                                 K1);
    for (int t = 0; t < n_pos; t++)
        for (int i = 0; i < ID; i++) S->x[t][i] += moc[t][i];
    S->nb += push;
#undef LN
}

/* Logits [n_pos][IV] of tokens tok[0..n_pos) from position 0. */
static void ref_inkling(GGUFHeader *h, const int *tok, int n_pos, float (*logits)[IV]) {
    static InkRef S, pre;
    static float bank[INK_MAXP][16][ID], bank_out[INK_MAXP][ID], msg[INK_MAXP][4][ID];
    memset(&S, 0, sizeof(S));
    /* The loader keeps the F32 embedding and widens the head to BF16. */
    for (int t = 0; t < n_pos; t++)
        ink_rmsg(S.x[t], tdata(h, "token_embd.weight") + (size_t)tok[t] * ID,
                 tdata(h, "token_embd_norm.weight"), ID);
    for (int l = 0; l < ILS; l++) ink_layer(h, l, n_pos, &S, NULL);
    pre = S;
    int nbank = 0;
    for (int pass = 0; pass < INP; pass++) {
        if (pass > 0) {
            nbank = S.nb - pre.nb - 1;
            for (int t = 0; t < n_pos; t++) {
                for (int j = 0; j < nbank; j++)
                    memcpy(bank[t][j], S.blocks[t][pre.nb + 1 + j], sizeof(bank[t][j]));
                memcpy(bank_out[t], S.x[t], sizeof(bank_out[t]));
            }
            S = pre;
        }
        for (int l = ILS; l < ILE; l++) {
            if (pass > 0) {
                char n[96];
                snprintf(n, sizeof(n), "blk.%d.loop_msg_query.weight", l);
                for (int t = 0; t < n_pos; t++) {
                    float st[17][ID];
                    for (int j = 0; j < nbank; j++) memcpy(st[j], bank[t][j], sizeof(st[j]));
                    memcpy(st[nbank], bank_out[t], sizeof(st[0]));
                    for (int c = 0; c < 4; c++)
                        ink_mix(msg[t][c], st, nbank + 1, tdata(h, n) + c * ID);
                }
            }
            ink_layer(h, l, n_pos, &S, pass > 0 ? msg : NULL);
        }
    }
    for (int l = ILE; l < IL; l++) ink_layer(h, l, n_pos, &S, NULL);
    for (int t = 0; t < n_pos; t++) {
        float st[17][ID], xo[ID], full[IVP];
        for (int j = 0; j < S.nb; j++) memcpy(st[j], S.blocks[t][j], sizeof(st[j]));
        memcpy(st[S.nb], S.x[t], sizeof(st[0]));
        ink_mix(xo, st, S.nb + 1, tdata(h, "output_res_query.weight"));
        ink_rmsg(xo, xo, tdata(h, "output_norm.weight"), ID);
        for (int v = 0; v < IV; v++) {
            full[v] = 0;
            for (int i = 0; i < ID; i++)
                full[v] += bf16_round(tdata(h, "output.weight")[v * ID + i]) * xo[i];
            logits[t][v] = 4.0f * tanhf(full[v] / 4.0f);
        }
    }
}

static void test_inkling2(void) {
    GGUFHeader *h = build_inkling();
    Loaded L;
    TernaryError e = load(h, &L);
    TEST_ASSERT(e == TN_OK && weights_gguf_last_unused_count() == 0,
                "inkling2_loop fixture loads, every tensor used");
    if (e != TN_OK) { unload(&L, h); return; }
    const InklingWeights *ink = L.w.nemo ? L.w.nemo->ink : NULL;
    TEST_ASSERT(ink && ink->n_slots == INK_SLOTS && L.cfg.vocab_size == IV &&
                    L.cfg.final_softcap == 4.0f && ink->layers[1].attn_res_q &&
                    !ink->layers[0].attn_res_q && ink->layers[2].ctrl[0].down,
                "inkling2: 12 layer visits, the unpadded vocabulary, the loop's controllers");
    enum { NP = 7 };
    static const int tok[NP] = { 1, 4, 2, 5, 0, 3, 1 };
    float want[NP][IV];
    ref_inkling(h, tok, NP, want);
    /* Decode one position at a time, then the same as one prompt chunk of
     * all rows, and as chunks of 3 + 4 rows. */
    RunState s;
    L.cfg.seq_len = NP + 1;
    int ok = run_state_alloc_ex(&s, &L.cfg, NP + 1, 1) == TN_OK &&
             nemotron_h_state_alloc(&s.nemo, L.w.nemo, &L.cfg, NP + 1, NP) == TN_OK;
    TEST_ASSERT(ok, "inkling2: a state");
    float dec[NP][IV], chunk[NP][IV], two[NP][IV], mx = 0, d1 = 0, d2 = 0, d3 = 0;
    for (int t = 0; ok && t < NP; t++)
        memcpy(dec[t], transformer_forward(tok[t], t, &L.cfg, &L.w, &s, &L.mc, NULL),
               sizeof(dec[t]));
    /* The chunk on a 2-thread pool: the convs and mixes split by channel
     * and row. */
    ThreadPool *tp2 = threadpool_create(2);
    ok = ok && tp2 && transformer_forward_nemotron_rows_ex(tok, 0, NP, 1, &L.cfg, &L.w, &s, tp2,
                                                           &chunk[0][0]) == TN_OK;
    if (tp2) threadpool_destroy(tp2);
    ok = ok &&
         transformer_forward_nemotron_rows_ex(tok, 0, 3, 1, &L.cfg, &L.w, &s, NULL, &two[0][0]) ==
             TN_OK &&
         transformer_forward_nemotron_rows_ex(tok + 3, 3, NP - 3, 1, &L.cfg, &L.w, &s, NULL,
                                              &two[3][0]) == TN_OK;
    for (int t = 0; t < NP; t++)
        for (int v = 0; v < IV; v++) {
            mx = fmaxf(mx, fabsf(want[t][v]));
            d1 = fmaxf(d1, fabsf(dec[t][v] - want[t][v]));
            d2 = fmaxf(d2, fabsf(chunk[t][v] - want[t][v]));
            d3 = fmaxf(d3, fabsf(two[t][v] - want[t][v]));
        }
    char msg[200];
    snprintf(msg, sizeof(msg), "inkling2 decode, one chunk (2 threads) and 3 + 4 rows match the "
             "reference at every position (%.3g, %.3g, %.3g of %.3g)", (double)d1, (double)d2,
             (double)d3, (double)mx);
    TEST_ASSERT(ok && mx > 0.5f && d1 <= 1e-4f * mx + 1e-5f && d2 <= 1e-4f * mx + 1e-5f &&
                    d3 <= 1e-4f * mx + 1e-5f, msg);
    /* Rows of two sequences in one call (A at positions 3-4 after its own
     * prompt, B from 0) give each its own bits. */
    RunState s2;
    ok = ok && run_state_alloc_ex(&s2, &L.cfg, NP + 1, 1) == TN_OK &&
         nemotron_h_state_alloc(&s2.nemo, L.w.nemo, &L.cfg, NP + 1, NP) == TN_OK;
    if (ok) {
        SpecBatchScratch sb;
        memset(&sb, 0, sizeof(sb));
        ok = spec_batch_scratch_alloc(&sb, &L.cfg, 4) == TN_OK &&
             transformer_forward_nemotron_rows_ex(tok, 0, 3, 1, &L.cfg, &L.w, &s, NULL,
                                                  &two[0][0]) == TN_OK;
        const int mt[4] = { tok[3], tok[4], tok[0], tok[1] }, mp[4] = { 3, 4, 0, 1 };
        RunState *ms[4] = { &s, &s, &s2, &s2 };
        float got[4][IV];
        ok = ok && transformer_forward_multi_rows(mt, NULL, mp, ms, 4, 1, NULL, &L.cfg, &L.w, &sb,
                                                  &L.mc, NULL, &got[0][0]) == TN_OK;
        float dm = 0;
        for (int v = 0; v < IV; v++) {
            dm = fmaxf(dm, fabsf(got[0][v] - want[3][v]));
            dm = fmaxf(dm, fabsf(got[1][v] - want[4][v]));
            dm = fmaxf(dm, fabsf(got[2][v] - want[0][v]));
            dm = fmaxf(dm, fabsf(got[3][v] - want[1][v]));
        }
        snprintf(msg, sizeof(msg), "inkling2 rows of two sequences in one call match the reference "
                 "(%.3g)", (double)dm);
        TEST_ASSERT(ok && dm <= 1e-4f * mx + 1e-5f, msg);
        spec_batch_scratch_free(&sb);
        run_state_free(&s2);
    }
    run_state_free(&s);
    /* A run past the sliding ring and the 64-row waves: 140 positions in
     * one chunk, then one at a time, each the same as the other at the
     * last positions. */
    enum { NL = 140 };
    static int lt[NL];
    for (int t = 0; t < NL; t++) lt[t] = (t * 7 + 3) % IV;
    RunState a, b;
    L.cfg.seq_len = NL + 1;
    ok = run_state_alloc_ex(&a, &L.cfg, NL + 1, 1) == TN_OK &&
         nemotron_h_state_alloc(&a.nemo, L.w.nemo, &L.cfg, NL + 1, NL) == TN_OK &&
         run_state_alloc_ex(&b, &L.cfg, NL + 1, 1) == TN_OK &&
         nemotron_h_state_alloc(&b.nemo, L.w.nemo, &L.cfg, NL + 1, NL) == TN_OK;
    static float lc[NL][IV];
    float ld[IV], dl = 0;
    ok = ok && transformer_forward_nemotron_rows_ex(lt, 0, NL, 1, &L.cfg, &L.w, &a, NULL,
                                                    &lc[0][0]) == TN_OK;
    for (int t = 0; ok && t < NL; t++) {
        memcpy(ld, transformer_forward(lt[t], t, &L.cfg, &L.w, &b, &L.mc, NULL), sizeof(ld));
        for (int v = 0; t >= NL - 8 && v < IV; v++) dl = fmaxf(dl, fabsf(ld[v] - lc[t][v]));
    }
    snprintf(msg, sizeof(msg), "inkling2: a 140-row chunk (3 waves, the ring wrapped) == decoding "
             "it (%.3g)", (double)dl);
    TEST_ASSERT(ok && dl <= 1e-4f * mx + 1e-5f, msg);
    run_state_free(&a);
    run_state_free(&b);
    unload(&L, h);
}

/* RWKV-7 (rwkv7, llama.cpp rwkv7.cpp): 2 layers, dim RD, heads of RHS,
 * LoRA ranks RR, FFN RF. */
enum { RD = 16, RHS = 8, RR = 4, RF = 32 };
static GGUFHeader *build_rwkv7(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "rwkv7");
    meta_arch_u32(h, "embedding_length", RD);
    meta_arch_u32(h, "block_count", 2);
    meta_arch_u32(h, "attention.head_count", 0);
    meta_arch_u32(h, "feed_forward_length", RF);
    meta_arch_u32(h, "wkv.head_size", RHS);
    meta_arch_u32(h, "attention.decay_lora_rank", RR);
    meta_arch_u32(h, "attention.iclr_lora_rank", RR);
    meta_arch_u32(h, "attention.value_residual_mix_lora_rank", RR);
    meta_arch_u32(h, "attention.gate_lora_rank", RR);
    meta_f32(h, "attention.layer_norm_epsilon", 1e-5f);
    meta_arch_u32(h, "vocab_size", V);
    tensor_f32(h, "token_embd.weight", RD, V);
    tensor_f32(h, "output.weight", RD, V);
    static const char *const vecs[] = { "token_embd_norm.weight", "token_embd_norm.bias",
                                         "output_norm.weight", "output_norm.bias" };
    for (int i = 0; i < 4; i++) tensor_f32(h, vecs[i], RD, 0);
    for (int l = 0; l < 2; l++) {
        char n[96];
#define RT(suffix, a, b) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tensor_f32(h, n, a, b))
        static const char *const lv[] = {
            "attn_norm.weight", "attn_norm.bias", "attn_norm_2.weight", "attn_norm_2.bias",
            "time_mix_w0.weight", "time_mix_a0.weight", "time_mix_v0.weight",
            "time_mix_k_k.weight", "time_mix_k_a.weight", "time_mix_r_k.weight",
            "time_mix_ln.weight", "time_mix_ln.bias", "channel_mix_lerp_k.weight" };
        for (int i = 0; i < 13; i++) {
            snprintf(n, sizeof(n), "blk.%d.%s", l, lv[i]);
            tensor_f32(h, n, RD, 0);
        }
        RT("time_mix_lerp_fused.weight", RD, 6);
        static const char *const sq[] = { "time_mix_receptance.weight", "time_mix_key.weight",
                                           "time_mix_value.weight", "time_mix_output.weight" };
        for (int i = 0; i < 4; i++) {
            snprintf(n, sizeof(n), "blk.%d.%s", l, sq[i]);
            tensor_f32(h, n, RD, RD);
        }
        static const char *const lo[] = { "time_mix_w", "time_mix_a", "time_mix_v", "time_mix_g" };
        for (int i = 0; i < 4; i++) {
            snprintf(n, sizeof(n), "blk.%d.%s1.weight", l, lo[i]);
            tensor_f32(h, n, RD, RR);
            snprintf(n, sizeof(n), "blk.%d.%s2.weight", l, lo[i]);
            tensor_f32(h, n, RR, RD);
        }
        RT("channel_mix_key.weight", RD, RF);
        RT("channel_mix_value.weight", RF, RD);
#undef RT
    }
    /* Values varied per tensor (tensor_f32's repeat every 11 and sit within
     * 0.1): norms near 1, the rest larger so every term shows. */
    for (uint64_t t = 0; t < h->n_tensors; t++) {
        GGUFTensor *g = &h->tensors[t];
        const int norm = strstr(g->name, "norm") != NULL || strstr(g->name, "_ln.weight") != NULL;
        const int bias = strstr(g->name, ".bias") != NULL;
        float *d = (float *)g->data;
        for (size_t i = 0; i < g->size_bytes / sizeof(float); i++)
            d[i] = (norm && !bias ? 1.0f : 0.0f) +
                   (norm ? 0.3f : 0.5f) * sinf(0.37f * (float)i + 0.71f * (float)t);
    }
    return h;
}

static float r7_sig(float v) { return 1.0f / (1.0f + expf(-v)); }

/* LayerNorm of x[n] with w and b at eps, as llama.cpp's ggml_norm + mul + add. */
static void r7_ln(float *o, const float *x, const float *w, const float *b, int n, float eps) {
    float m = 0.0f, v = 0.0f;
    for (int i = 0; i < n; i++) m += x[i];
    m /= (float)n;
    for (int i = 0; i < n; i++) v += (x[i] - m) * (x[i] - m);
    v /= (float)n;
    const float inv = 1.0f / sqrtf(v + eps);
    for (int i = 0; i < n; i++) o[i] = (x[i] - m) * inv * w[i] + b[i];
}

/* Scalar RWKV-7 forward of tokens 1 .. n_pos, written from llama.cpp's
 * rwkv7.cpp and rwkv7-base.cpp graphs and ggml's wkv7 kernel: logits of
 * the last. */
static void ref_rwkv7(GGUFHeader *h, int n_pos, float *logits) {
    float ap[2][RD], fp[2][RD], S[2][RD / RHS][RHS][RHS], x[RD], vfirst[RD];
    memset(ap, 0, sizeof(ap));
    memset(fp, 0, sizeof(fp));
    memset(S, 0, sizeof(S));
#define RW(suffix) l4_tensor(h, l, suffix)   /* several per call: not one shared buffer */
    for (int t = 0; t < n_pos; t++) {
        r7_ln(x, tdata(h, "token_embd.weight") + (size_t)(t + 1) * RD,
              tdata(h, "token_embd_norm.weight"), tdata(h, "token_embd_norm.bias"), RD, 1e-5f);
        for (int l = 0; l < 2; l++) {
            float a[RD], xx[6][RD], r[RD], w[RD], k[RD], v[RD], g[RD], aa[RD], kk[RD], y[RD];
            float lo[RR], tmp[RD], o[RD];
            r7_ln(a, x, RW("attn_norm.weight"), RW("attn_norm.bias"), RD, 1e-5f);
            const float *mu = RW("time_mix_lerp_fused.weight");
            for (int m = 0; m < 6; m++)
                for (int i = 0; i < RD; i++) xx[m][i] = a[i] + (ap[l][i] - a[i]) * mu[m * RD + i];
            memcpy(ap[l], a, sizeof(a));
            ref_matvec(r, xx[0], RW("time_mix_receptance.weight"), RD, RD);
            ref_matvec(lo, xx[1], RW("time_mix_w1.weight"), RD, RR);
            for (int i = 0; i < RR; i++) lo[i] = tanhf(lo[i]);
            ref_matvec(w, lo, RW("time_mix_w2.weight"), RR, RD);
            for (int i = 0; i < RD; i++)
                w[i] = expf(-0.606531f * r7_sig(w[i] + RW("time_mix_w0.weight")[i]));
            ref_matvec(k, xx[2], RW("time_mix_key.weight"), RD, RD);
            ref_matvec(v, xx[3], RW("time_mix_value.weight"), RD, RD);
            if (l == 0) {
                memcpy(vfirst, v, sizeof(v));
            } else {
                ref_matvec(lo, xx[3], RW("time_mix_v1.weight"), RD, RR);
                ref_matvec(tmp, lo, RW("time_mix_v2.weight"), RR, RD);
                for (int i = 0; i < RD; i++)
                    v[i] += (vfirst[i] - v[i]) * r7_sig(tmp[i] + RW("time_mix_v0.weight")[i]);
            }
            ref_matvec(lo, xx[5], RW("time_mix_g1.weight"), RD, RR);
            for (int i = 0; i < RR; i++) lo[i] = r7_sig(lo[i]);
            ref_matvec(g, lo, RW("time_mix_g2.weight"), RR, RD);
            ref_matvec(lo, xx[4], RW("time_mix_a1.weight"), RD, RR);
            ref_matvec(aa, lo, RW("time_mix_a2.weight"), RR, RD);
            for (int i = 0; i < RD; i++) aa[i] = r7_sig(aa[i] + RW("time_mix_a0.weight")[i]);
            for (int hh = 0; hh < RD / RHS; hh++) {
                float ss = 0.0f;
                for (int j = 0; j < RHS; j++) {
                    kk[hh * RHS + j] = k[hh * RHS + j] * RW("time_mix_k_k.weight")[hh * RHS + j];
                    ss += kk[hh * RHS + j] * kk[hh * RHS + j];
                }
                for (int j = 0; j < RHS; j++) kk[hh * RHS + j] /= fmaxf(sqrtf(ss), 1e-12f);
            }
            for (int i = 0; i < RD; i++) {   /* ggml: k + a * ka - ka, ka = k * k_a */
                const float ka = k[i] * RW("time_mix_k_a.weight")[i];
                k[i] = k[i] + aa[i] * ka - ka;
            }
            for (int hh = 0; hh < RD / RHS; hh++) {
                const int b0 = hh * RHS;
                for (int i = 0; i < RHS; i++) {
                    float sa = 0.0f, acc = 0.0f;
                    for (int j = 0; j < RHS; j++) sa += -kk[b0 + j] * S[l][hh][i][j];
                    for (int j = 0; j < RHS; j++) {
                        S[l][hh][i][j] = S[l][hh][i][j] * w[b0 + j] + v[b0 + i] * k[b0 + j] +
                                         sa * kk[b0 + j] * aa[b0 + j];
                        acc += S[l][hh][i][j] * r[b0 + j];
                    }
                    y[b0 + i] = acc;
                }
                r7_ln(y + b0, y + b0, RW("time_mix_ln.weight") + b0, RW("time_mix_ln.bias") + b0,
                      RHS, 64e-5f);
                float rk = 0.0f;
                for (int j = 0; j < RHS; j++)
                    rk += k[b0 + j] * r[b0 + j] * RW("time_mix_r_k.weight")[b0 + j];
                for (int i = 0; i < RHS; i++) y[b0 + i] = (y[b0 + i] + v[b0 + i] * rk) * g[b0 + i];
            }
            ref_matvec(o, y, RW("time_mix_output.weight"), RD, RD);
            for (int i = 0; i < RD; i++) x[i] += o[i];
            float f[RD], xk[RD], hid[RF];
            r7_ln(f, x, RW("attn_norm_2.weight"), RW("attn_norm_2.bias"), RD, 1e-5f);
            for (int i = 0; i < RD; i++)
                xk[i] = f[i] + (fp[l][i] - f[i]) * RW("channel_mix_lerp_k.weight")[i];
            memcpy(fp[l], f, sizeof(f));
            ref_matvec(hid, xk, RW("channel_mix_key.weight"), RD, RF);
            for (int i = 0; i < RF; i++) hid[i] = hid[i] > 0.0f ? hid[i] * hid[i] : 0.0f;
            ref_matvec(o, hid, RW("channel_mix_value.weight"), RF, RD);
            for (int i = 0; i < RD; i++) x[i] += o[i];
        }
    }
#undef RW
    float xo[RD];
    r7_ln(xo, x, tdata(h, "output_norm.weight"), tdata(h, "output_norm.bias"), RD, 1e-5f);
    const float *head = tdata(h, "output.weight");
    for (int v = 0; v < V; v++) {
        float acc = 0.0f;
        for (int i = 0; i < RD; i++) acc += bf16_round(head[v * RD + i]) * xo[i];
        logits[v] = acc;
    }
}

static void test_rwkv7(void) {
    int saved = D;
    D = RD;
    GGUFHeader *h = build_rwkv7();
    Loaded L;
    TernaryError e = load(h, &L);
    TEST_ASSERT(e == TN_OK && weights_gguf_last_unused_count() == 2,
                "rwkv7 fixture loads, every tensor used but layer 0's value-residual LoRA");
    if (e == TN_OK) {
        TEST_ASSERT(L.w.rwkv7 && L.mc.is_rwkv7 && moe_is_recurrent(&L.mc) &&
                        L.w.rwkv7->head_size == RHS && L.w.rwkv7->layers[1].v1 &&
                        !L.w.rwkv7->layers[0].v1,
                    "rwkv7: recurrent, heads of 8, the value residual from layer 1");
        float ref[V], mx = 0.0f, d = INFINITY;
        ref_rwkv7(h, 3, ref);
        RunState s;
        L.cfg.seq_len = 8;
        if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK) {
            if (rwkv7_state_alloc(&s.rwkv7, L.w.rwkv7) == TN_OK) {
                const float *lg = NULL;
                for (int pos = 0; pos < 3; pos++)
                    lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
                d = 0.0f;
                for (int v = 0; v < V; v++) {
                    mx = fmaxf(mx, fabsf(ref[v]));
                    d = fmaxf(d, fabsf(lg[v] - ref[v]));
                }
            }
            run_state_free_model(&s, &L.cfg, &L.mc);
        }
        char msg[128];
        snprintf(msg, sizeof(msg), "rwkv7 decode matches the reference (%.3g of %.3g)",
                 (double)d, (double)mx);
        TEST_ASSERT(mx > 0.0f && d <= 1e-4f * mx + 1e-5f, msg);
    }
    unload(&L, h);
    D = saved;
}

/* RWKV-6 (rwkv6, llama.cpp rwkv6.cpp): 2 layers of dim RD with heads of
 * RHS (as the RWKV-7 fixture), token-shift LoRA rank R6E (x 5), decay
 * LoRA rank RR, FFN RF, rescale_every_n_layers 1 (every layer's output is
 * halved: the first layer's halving shows in the second's input, where the
 * last one's would vanish in output_norm). */
enum { R6E = 2 };
static GGUFHeader *build_rwkv6(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "rwkv6");
    meta_arch_u32(h, "embedding_length", RD);
    meta_arch_u32(h, "block_count", 2);
    meta_arch_u32(h, "attention.head_count", 0);
    meta_arch_u32(h, "feed_forward_length", RF);
    meta_arch_u32(h, "wkv.head_size", RHS);
    meta_arch_u32(h, "time_mix_extra_dim", R6E);
    meta_arch_u32(h, "time_decay_extra_dim", RR);
    meta_arch_u32(h, "rescale_every_n_layers", 1);
    meta_f32(h, "attention.layer_norm_epsilon", 1e-5f);
    meta_arch_u32(h, "vocab_size", V);
    tensor_f32(h, "token_embd.weight", RD, V);
    tensor_f32(h, "output.weight", RD, V);
    static const char *const vecs[] = { "token_embd_norm.weight", "token_embd_norm.bias",
                                         "output_norm.weight", "output_norm.bias" };
    for (int i = 0; i < 4; i++) tensor_f32(h, vecs[i], RD, 0);
    for (int l = 0; l < 2; l++) {
        char n[96];
#define RT(suffix, a, b) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tensor_f32(h, n, a, b))
        static const char *const lv[] = {
            "attn_norm.weight", "attn_norm.bias", "attn_norm_2.weight", "attn_norm_2.bias",
            "time_mix_lerp_x.weight", "time_mix_decay.weight", "time_mix_ln.weight",
            "time_mix_ln.bias", "channel_mix_lerp_k.weight", "channel_mix_lerp_r.weight" };
        for (int i = 0; i < 10; i++) {
            snprintf(n, sizeof(n), "blk.%d.%s", l, lv[i]);
            tensor_f32(h, n, RD, 0);
        }
        RT("time_mix_lerp_fused.weight", RD, 5);
        RT("time_mix_first.weight", RHS, RD / RHS);
        static const char *const sq[] = { "time_mix_receptance.weight", "time_mix_key.weight",
                                           "time_mix_value.weight", "time_mix_gate.weight",
                                           "time_mix_output.weight",
                                           "channel_mix_receptance.weight" };
        for (int i = 0; i < 6; i++) {
            snprintf(n, sizeof(n), "blk.%d.%s", l, sq[i]);
            tensor_f32(h, n, RD, RD);
        }
        RT("time_mix_w1.weight", RD, 5 * R6E);
        RT("time_mix_w2.weight", R6E, (uint64_t)RD * 5);
        RT("time_mix_decay_w1.weight", RD, RR);
        RT("time_mix_decay_w2.weight", RR, RD);
        RT("channel_mix_key.weight", RD, RF);
        RT("channel_mix_value.weight", RF, RD);
#undef RT
    }
    for (uint64_t t = 0; t < h->n_tensors; t++) {
        GGUFTensor *g = &h->tensors[t];
        const int norm = strstr(g->name, "norm") != NULL || strstr(g->name, "_ln.weight") != NULL;
        const int bias = strstr(g->name, ".bias") != NULL;
        float *d = (float *)g->data;
        for (size_t i = 0; i < g->size_bytes / sizeof(float); i++)
            d[i] = (norm && !bias ? 1.0f : 0.0f) +
                   (norm ? 0.3f : 0.5f) * sinf(0.41f * (float)i + 0.67f * (float)t);
    }
    return h;
}

/* Scalar RWKV-6 forward of tokens 1 .. n_pos, written from llama.cpp's
 * rwkv6.cpp and rwkv6-base.cpp graphs and ggml's wkv6 kernel (S[i][j], i
 * the key channel): logits of the last. */
static void ref_rwkv6(GGUFHeader *h, int n_pos, float *logits) {
    float ap[2][RD], fp[2][RD], S[2][RD / RHS][RHS][RHS], x[RD];
    memset(ap, 0, sizeof(ap));
    memset(fp, 0, sizeof(fp));
    memset(S, 0, sizeof(S));
#define RW(suffix) l4_tensor(h, l, suffix)   /* several per call: not one shared buffer */
    for (int t = 0; t < n_pos; t++) {
        r7_ln(x, tdata(h, "token_embd.weight") + (size_t)(t + 1) * RD,
              tdata(h, "token_embd_norm.weight"), tdata(h, "token_embd_norm.bias"), RD, 1e-5f);
        for (int l = 0; l < 2; l++) {
            float a[RD], sx[RD], xxx[RD], lo[5 * R6E], xx[5][RD], r[RD], k[RD], v[RD], g[RD];
            float w[RD], dl[RR], y[RD], o[RD];
            r7_ln(a, x, RW("attn_norm.weight"), RW("attn_norm.bias"), RD, 1e-5f);
            for (int i = 0; i < RD; i++) sx[i] = ap[l][i] - a[i];
            for (int i = 0; i < RD; i++) xxx[i] = a[i] + sx[i] * RW("time_mix_lerp_x.weight")[i];
            ref_matvec(lo, xxx, RW("time_mix_w1.weight"), RD, 5 * R6E);
            for (int i = 0; i < 5 * R6E; i++) lo[i] = tanhf(lo[i]);
            const float *w2 = RW("time_mix_w2.weight"), *mu = RW("time_mix_lerp_fused.weight");
            for (int m = 0; m < 5; m++) {   /* w, k, v, r, g */
                float mm[RD];
                ref_matvec(mm, lo + m * R6E, w2 + (size_t)m * RD * R6E, R6E, RD);
                for (int i = 0; i < RD; i++) xx[m][i] = a[i] + sx[i] * (mm[i] + mu[m * RD + i]);
            }
            memcpy(ap[l], a, sizeof(a));
            ref_matvec(r, xx[3], RW("time_mix_receptance.weight"), RD, RD);
            ref_matvec(k, xx[1], RW("time_mix_key.weight"), RD, RD);
            ref_matvec(v, xx[2], RW("time_mix_value.weight"), RD, RD);
            ref_matvec(g, xx[4], RW("time_mix_gate.weight"), RD, RD);
            for (int i = 0; i < RD; i++) g[i] = g[i] * r7_sig(g[i]);
            ref_matvec(dl, xx[0], RW("time_mix_decay_w1.weight"), RD, RR);
            for (int i = 0; i < RR; i++) dl[i] = tanhf(dl[i]);
            ref_matvec(w, dl, RW("time_mix_decay_w2.weight"), RR, RD);
            for (int i = 0; i < RD; i++) w[i] = expf(-expf(w[i] + RW("time_mix_decay.weight")[i]));
            const float *u = RW("time_mix_first.weight");
            for (int hh = 0; hh < RD / RHS; hh++) {
                const int b0 = hh * RHS;
                for (int j = 0; j < RHS; j++) y[b0 + j] = 0.0f;
                for (int i = 0; i < RHS; i++)
                    for (int j = 0; j < RHS; j++) {
                        const float kv = k[b0 + i] * v[b0 + j];
                        y[b0 + j] += r[b0 + i] * (u[b0 + i] * kv + S[l][hh][i][j]);
                        S[l][hh][i][j] = S[l][hh][i][j] * w[b0 + i] + kv;
                    }
                r7_ln(y + b0, y + b0, RW("time_mix_ln.weight") + b0, RW("time_mix_ln.bias") + b0,
                      RHS, 64e-5f);
            }
            for (int i = 0; i < RD; i++) y[i] *= g[i];
            ref_matvec(o, y, RW("time_mix_output.weight"), RD, RD);
            for (int i = 0; i < RD; i++) x[i] += o[i];
            float f[RD], xk[RD], xr[RD], hid[RF], rr[RD];
            r7_ln(f, x, RW("attn_norm_2.weight"), RW("attn_norm_2.bias"), RD, 1e-5f);
            for (int i = 0; i < RD; i++) {
                xk[i] = f[i] + (fp[l][i] - f[i]) * RW("channel_mix_lerp_k.weight")[i];
                xr[i] = f[i] + (fp[l][i] - f[i]) * RW("channel_mix_lerp_r.weight")[i];
            }
            memcpy(fp[l], f, sizeof(f));
            ref_matvec(hid, xk, RW("channel_mix_key.weight"), RD, RF);
            for (int i = 0; i < RF; i++) hid[i] = hid[i] > 0.0f ? hid[i] * hid[i] : 0.0f;
            ref_matvec(o, hid, RW("channel_mix_value.weight"), RF, RD);
            ref_matvec(rr, xr, RW("channel_mix_receptance.weight"), RD, RD);
            for (int i = 0; i < RD; i++) x[i] += r7_sig(rr[i]) * o[i];
            for (int i = 0; i < RD; i++) x[i] *= 0.5f;   /* rescale_every_n_layers 1 */
        }
    }
#undef RW
    float xo[RD];
    r7_ln(xo, x, tdata(h, "output_norm.weight"), tdata(h, "output_norm.bias"), RD, 1e-5f);
    const float *head = tdata(h, "output.weight");
    for (int v = 0; v < V; v++) {
        float acc = 0.0f;
        for (int i = 0; i < RD; i++) acc += bf16_round(head[v * RD + i]) * xo[i];
        logits[v] = acc;
    }
}

/* RWKV-6 loads with every tensor used and decodes 3 tokens as the scalar
 * reference does; it was refused as an unknown architecture. */
static void test_rwkv6(void) {
    int saved = D;
    D = RD;
    GGUFHeader *h = build_rwkv6();
    Loaded L;
    TernaryError e = load(h, &L);
    TEST_ASSERT(e == TN_OK && weights_gguf_last_unused_count() == 0,
                "rwkv6 fixture loads, every tensor used");
    if (e == TN_OK) {
        TEST_ASSERT(L.w.rwkv7 && L.w.rwkv7->v6 && L.mc.is_rwkv7 && moe_is_recurrent(&L.mc) &&
                        L.w.rwkv7->v6->rescale_every == 1,
                    "rwkv6: on the RWKV stack, recurrent, rescaled every layer");
        float ref[V], mx = 0.0f, d = INFINITY;
        ref_rwkv6(h, 3, ref);
        RunState s;
        L.cfg.seq_len = 8;
        if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK) {
            if (rwkv7_state_alloc(&s.rwkv7, L.w.rwkv7) == TN_OK) {
                const float *lg = NULL;
                for (int pos = 0; pos < 3; pos++)
                    lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
                d = 0.0f;
                for (int v = 0; lg && v < V; v++) {
                    mx = fmaxf(mx, fabsf(ref[v]));
                    d = fmaxf(d, fabsf(lg[v] - ref[v]));
                }
                if (!lg) d = INFINITY;
            }
            run_state_free_model(&s, &L.cfg, &L.mc);
        }
        char msg[128];
        snprintf(msg, sizeof(msg), "rwkv6 decode matches the reference (%.3g of %.3g)",
                 (double)d, (double)mx);
        TEST_ASSERT(mx > 0.0f && d <= 1e-4f * mx + 1e-5f, msg);
    }
    unload(&L, h);
    D = saved;
}

static void test_nemotron_h_layer_kinds(void) {
    int saved = D;
    D = NH_D;
    GGUFHeader *h = build_nemotron();
    Loaded L;
    TernaryError e = load(h, &L);
    TEST_ASSERT(e == TN_OK, "nemotron_h_moe fixture loads");
    if (e == TN_OK) {
        const NemotronHWeights *nw = L.w.nemo;
        TEST_ASSERT(L.mc.is_nemotron_h && moe_is_recurrent(&L.mc), "recurrent hybrid model");
        TEST_ASSERT(nw && nw->layers[0].kind == NEMO_ATTN && nw->layers[1].kind == NEMO_MAMBA &&
                    nw->layers[2].kind == NEMO_MOE, "kinds from head_count_kv[l] / feed_forward_length[l]");
        TEST_ASSERT(nw && nw->n_attn == 1 && nw->n_ssm == 1 && nw->head_dim == 64 && nw->n_kv_heads == 2,
                    "one attention layer (2 KV heads of 64), one Mamba layer");
        TEST_ASSERT(nw && nw->layers[2].moe.n_expert == 4 && nw->layers[2].moe.top_k == 2 &&
                    nw->layers[2].moe.sel_bias && nw->layers[2].moe.ropts.gating_func == MOE_GATING_SIGMOID,
                    "MoE layer: experts from the router shape, top-k, bias, sigmoid");
        TEST_ASSERT(L.w.embd_raw && L.w.wcls_raw_type == GGUF_TYPE_Q8_0, "Q8_0 embedding and head in place");
        TEST_ASSERT(L.mc.n_attn_layers == 1 && kv_strategy_bytes_per_token(&L.cfg, &L.mc) == 1 * 2 * 64 * 4 * 2,
                    "KV budget counts the attention layer only");
        TEST_ASSERT(transformer_forward_multi_supported(&L.w, &L.mc),
                    "a batched multi-sequence path");
        nemotron_multi_check(&L);
        RunState s;
        L.cfg.seq_len = 8;
        if (run_state_alloc_ex(&s, &L.cfg, 8, 1) == TN_OK &&
            nemotron_h_state_alloc(&s.nemo, L.w.nemo, &L.cfg, 8, 4) == TN_OK) {
            const float *a = transformer_forward(1, 0, &L.cfg, &L.w, &s, &L.mc, NULL);
            int finite = 1;
            for (int v = 0; v < V; v++) finite &= isfinite(a[v]);
            TEST_ASSERT(finite, "one forward step gives finite logits");
            float l0[V], l1[V], c0[V], c1[V];
            memcpy(l0, transformer_forward(2, 1, &L.cfg, &L.w, &s, &L.mc, NULL), sizeof(l0));
            memcpy(l1, transformer_forward(3, 2, &L.cfg, &L.w, &s, &L.mc, NULL), sizeof(l1));
            /* the same three tokens as a 2-row chunk (its last row's logits) then one row */
            const int toks[2] = { 1, 2 };
            TEST_ASSERT(transformer_forward_nemotron_rows(toks, 0, 2, &L.cfg, &L.w, &s, NULL, c0) == TN_OK,
                        "prompt chunk runs");
            memcpy(c1, transformer_forward(3, 2, &L.cfg, &L.w, &s, &L.mc, NULL), sizeof(c1));
            int close = 1;
            for (int v = 0; v < V; v++) close &= fabsf(c0[v] - l0[v]) <= 1e-4f * (1.0f + fabsf(l0[v]));
            TEST_ASSERT(close, "chunk's last-row logits == token by token");
            TEST_ASSERT(memcmp(l1, c1, sizeof(l1)) == 0, "chunked prompt == token by token, bit for bit");
            TEST_ASSERT(transformer_forward_nemotron_rows(toks, 1, 2, &L.cfg, &L.w, &s, NULL, NULL) ==
                        TN_ERR_INVALID_ARGS, "a position that is not the next one is refused");
            /* perplexity through the row path == the per-token NLLs */
            const int ptoks[8] = { 1, 2, 3, 4, 5, 1, 2, 3 };
            double nll = 0;
            for (int j = 0; j < 7; j++) {
                const float *lg = transformer_forward(ptoks[j], j, &L.cfg, &L.w, &s, &L.mc, NULL);
                if (j >= 4) nll += ppl_token_nll(lg, V, ptoks[j + 1]);
            }
            PplOptions po = { 8, 0, -1, NULL };
            PplResult pr;
            TEST_ASSERT(perplexity_eval(ptoks, 8, &po, &L.cfg, &L.w, &s, &L.mc, NULL, NULL, NULL, &pr) == TN_OK &&
                        pr.n_scored == 3 && fabs(pr.mean_nll - nll / 3) < 1e-5,
                        "perplexity in 4-row chunks == token by token");
            run_state_free(&s);
        }
    }
    unload(&L, h);

    /* a router of another type is refused, with no leak (ASan) */
    h = build_nemotron();
    find_mut(h, "blk.2.ffn_gate_inp.weight")->type = GGUF_TYPE_F16;
    TEST_ASSERT(load(h, &L) == TN_ERR_INVALID_WEIGHTS, "an F16 router is refused");
    unload(&L, h);
    /* MoE without the latent projections is refused */
    h = build_nemotron();
    snprintf(find_mut(h, "blk.2.ffn_latent_down.weight")->name, GGUF_MAX_KEY_LEN, "blk.2.unused");
    TEST_ASSERT(load(h, &L) == TN_ERR_UNSUPPORTED, "non-latent Nemotron-H MoE is refused");
    unload(&L, h);
    /* Shape metadata whose products overflow an int is refused before any
     * arithmetic on it (review N5: UBSan saw the overflow, and a wrapped
     * width could match small tensors a crafted file supplies). */
    static const struct { const char *key; uint32_t v; const char *what; } huge[] = {
        { "ssm.inner_size", 1u << 30, "ssm.inner_size 2^30 is refused" },
        { "ssm.state_size", 1u << 29, "ssm.state_size 2^29 is refused" },
        { "attention.key_length", 1u << 29, "attention.key_length 2^29 is refused" },
        { "ssm.conv_kernel", 0x80000001u, "ssm.conv_kernel 0x80000001 is refused" },
        { "moe_latent_size", 1u << 30, "moe_latent_size 2^30 is refused" },
    };
    for (size_t i = 0; i < sizeof(huge) / sizeof(huge[0]); i++) {
        h = build_nemotron();
        char k[128];
        snprintf(k, sizeof(k), "%s.%s", h->arch, huge[i].key);
        for (uint64_t m = 0; m < h->n_meta; m++)
            if (strcmp(h->meta[m].key, k) == 0) h->meta[m].val.u32 = huge[i].v;
        TEST_ASSERT(load(h, &L) != TN_OK, huge[i].what);
        unload(&L, h);
    }
    D = saved;
}


/* ── Gemma 2 / Gemma 3 ─────────────────────────────────────────────────── */

#define GL 2      /* layers: 0 sliding, 1 global */
#define GHD 8     /* head width (key_length), dim/n_heads is 4 */
#define GWIN 2    /* sliding window */

static void meta_f32(GGUFHeader *h, const char *suffix, float v) {
    GGUFMeta *m = &h->meta[h->n_meta++];
    memset(m, 0, sizeof(*m));
    snprintf(m->key, sizeof(m->key), "%s.%s", h->arch, suffix);
    m->val_type = GGUF_VAL_FLOAT32;
    m->val.f32 = v;
}

/* GL-layer gemma/gemma2/gemma3 fixture, dim D (8), 2 heads of GHD, 1 KV
 * head, window GWIN on layer 0 only (pattern 2), soft-caps that bite on
 * these small values (Gemma 2), QK-norms and a second RoPE base (Gemma 3).
 * Gemma 1 has no post-norms; its file has no window or soft-cap keys. */
static GGUFHeader *build_gemma(const char *arch) {
    const int g3 = strcmp(arch, "gemma3") == 0, g1 = strcmp(arch, "gemma") == 0;
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "%s", arch);
    meta_arch_u32(h, "embedding_length", D);
    meta_arch_u32(h, "block_count", GL);
    meta_arch_u32(h, "attention.head_count", H);
    meta_arch_u32(h, "attention.head_count_kv", KVH);
    meta_arch_u32(h, "feed_forward_length", FF);
    meta_arch_u32(h, "attention.key_length", GHD);
    meta_arch_u32(h, "attention.value_length", GHD);
    if (!g1) {
        meta_arch_u32(h, "attention.sliding_window", GWIN);
        meta_arch_u32(h, "attention.sliding_window_pattern", 2);
    }
    if (g1) {
    } else if (g3) {
        meta_f32(h, "rope.freq_base", 1000000.0f);
        meta_f32(h, "rope.freq_base_swa", 10000.0f);
    } else {
        meta_f32(h, "attn_logit_softcapping", 0.05f);
        meta_f32(h, "final_logit_softcapping", 0.5f);
    }
    tensor_f32(h, "token_embd.weight", D, V);
    tensor_f32(h, "output_norm.weight", D, 0);
    for (int l = 0; l < GL; l++) {
        char n[64];
#define GT(suffix, a, b) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tensor_f32(h, n, a, b))
        GT("attn_norm.weight", D, 0);
        GT("ffn_norm.weight", D, 0);
        if (!g1) {
            GT("post_attention_norm.weight", D, 0);
            GT("post_ffw_norm.weight", D, 0);
        }
        GT("attn_q.weight", D, H * GHD);
        GT("attn_k.weight", D, KVH * GHD);
        GT("attn_v.weight", D, KVH * GHD);
        GT("attn_output.weight", H * GHD, D);
        GT("ffn_gate.weight", D, FF);
        GT("ffn_up.weight", D, FF);
        GT("ffn_down.weight", FF, D);
        if (g3) {
            GT("attn_q_norm.weight", GHD, 0);
            GT("attn_k_norm.weight", GHD, 0);
        }
#undef GT
    }
    /* Vary each layer's weights so a swapped layer cannot pass. */
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        GGUFTensor *ts = &h->tensors[i];
        float *d = (float *)ts->data;
        size_t n = ts->size_bytes / sizeof(float);
        float bias = strstr(ts->name, "norm") ? 1.0f : 0.0f;
        for (size_t k = 0; k < n; k++)
            d[k] = bias + 0.3f * sinf(0.7f * (float)k + 1.3f * (float)i);
    }
    return h;
}

static float ref_gelu(float x) {
    return 0.5f * x * (1.0f + tanhf(0.7978845608f * x * (1.0f + 0.044715f * x * x)));
}

static void ref_rope_neox(float *v, int hd, int pos, float theta) {
    for (int i = 0; i < hd / 2; i++) {
        float th = (float)pos / powf(theta, (float)(2 * i) / (float)hd);
        float c = cosf(th), sn = sinf(th), a = v[i], b = v[i + hd / 2];
        v[i] = a * c - b * sn;
        v[i + hd / 2] = a * sn + b * c;
    }
}

/* Scalar Gemma forward written from llama.cpp's gemma2.cpp / gemma3.cpp
 * graphs: embedding * sqrt(dim), per layer pre-norm, Q/K/V, (Gemma 3)
 * QK-norm, NEOX RoPE (Gemma 3 sliding layers base 10000, global 1e6),
 * scores * 1/sqrt(head) soft-capped (Gemma 2), causal plus window on
 * sliding layers, post-attention norm, residual, GeGLU FFN, post-FFN norm,
 * residual; output norm, tied BF16 head, final soft-cap (Gemma 2).
 * Gemma 1 (gemma.cpp) has no window, soft-caps or post-norms.
 * sinks (NULL = none) adds one logit per head to its softmax sum (GPT-OSS).
 * Logits of the last of n_pos tokens 1, 2, ... */
static void ref_gemma(GGUFHeader *h, int g3, int n_pos, const float *sinks, float *logits) {
    const int g1 = strcmp(h->arch, "gemma") == 0;
    enum { MAXP = 8 };
    static float kc[GL][MAXP][KVH * GHD], vc[GL][MAXP][KVH * GHD];
    float x[DMAX], xb[DMAX], q[H * GHD], o[H * GHD], fa[FF], fb[FF], tmp[DMAX];
    char n[64];
#define TD(suffix) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tdata(h, n))
    for (int pos = 0; pos < n_pos; pos++) {
        int tok = pos + 1;
        for (int i = 0; i < D; i++)
            x[i] = tdata(h, "token_embd.weight")[tok * D + i] * sqrtf((float)D);
        for (int l = 0; l < GL; l++) {
            const int swa = l == 0 && !g1;
            ref_rmsnorm(xb, x, TD("attn_norm.weight"), D);
            ref_matvec(q, xb, TD("attn_q.weight"), D, H * GHD);
            ref_matvec(kc[l][pos], xb, TD("attn_k.weight"), D, KVH * GHD);
            ref_matvec(vc[l][pos], xb, TD("attn_v.weight"), D, KVH * GHD);
            if (g3) {
                for (int hh = 0; hh < H; hh++)
                    ref_rmsnorm(q + hh * GHD, q + hh * GHD, TD("attn_q_norm.weight"), GHD);
                ref_rmsnorm(kc[l][pos], kc[l][pos], TD("attn_k_norm.weight"), GHD);
            }
            const float theta = g3 ? (swa ? 10000.0f : 1000000.0f) : 10000.0f;
            for (int hh = 0; hh < H; hh++) ref_rope_neox(q + hh * GHD, GHD, pos, theta);
            ref_rope_neox(kc[l][pos], GHD, pos, theta);
            const int t0 = swa && pos + 1 > GWIN ? pos + 1 - GWIN : 0;
            for (int hh = 0; hh < H; hh++) {
                float att[MAXP], mx = sinks ? sinks[hh] : -1e30f, sum = 0.0f;
                for (int tt = t0; tt <= pos; tt++) {
                    float sc = 0.0f;
                    for (int i = 0; i < GHD; i++) sc += q[hh * GHD + i] * kc[l][tt][i];
                    sc /= sqrtf((float)GHD);
                    if (!g3 && !g1) sc = 0.05f * tanhf(sc / 0.05f);
                    att[tt] = sc;
                    if (sc > mx) mx = sc;
                }
                if (sinks) sum = expf(sinks[hh] - mx);
                for (int tt = t0; tt <= pos; tt++) { att[tt] = expf(att[tt] - mx); sum += att[tt]; }
                for (int i = 0; i < GHD; i++) {
                    float acc = 0.0f;
                    for (int tt = t0; tt <= pos; tt++) acc += att[tt] / sum * vc[l][tt][i];
                    o[hh * GHD + i] = acc;
                }
            }
            ref_matvec(tmp, o, TD("attn_output.weight"), H * GHD, D);
            if (!g1) ref_rmsnorm(tmp, tmp, TD("post_attention_norm.weight"), D);
            for (int i = 0; i < D; i++) x[i] += tmp[i];
            ref_rmsnorm(xb, x, TD("ffn_norm.weight"), D);
            ref_matvec(fa, xb, TD("ffn_gate.weight"), D, FF);
            ref_matvec(fb, xb, TD("ffn_up.weight"), D, FF);
            for (int i = 0; i < FF; i++) fa[i] = ref_gelu(fa[i]) * fb[i];
            ref_matvec(tmp, fa, TD("ffn_down.weight"), FF, D);
            if (!g1) ref_rmsnorm(tmp, tmp, TD("post_ffw_norm.weight"), D);
            for (int i = 0; i < D; i++) x[i] += tmp[i];
        }
    }
#undef TD
    ref_rmsnorm(xb, x, tdata(h, "output_norm.weight"), D);
    for (int v = 0; v < V; v++) {
        float acc = 0.0f;
        for (int i = 0; i < D; i++)
            acc += bf16_round(tdata(h, "token_embd.weight")[v * D + i]) * xb[i];
        logits[v] = g3 || g1 ? acc : 0.5f * tanhf(acc / 0.5f);
    }
}

/* One Gemma fixture (arch) loads and matches the scalar reference over 5
 * tokens (past the window of 2) one token at a time, and the batched rows
 * path (prefill of all 5 in one call) gives the same last logits. With
 * sinks (one per head) every layer's softmax takes them, as GPT-OSS's
 * attn_sinks: one token at a time runs one head per item, the batched
 * prefill a whole KV group per item, so both must index the sinks by head. */
static void check_gemma(const char *arch, const float *sinks) {
    const int g3 = strcmp(arch, "gemma3") == 0, NP = 5;
    const char *tag = sinks ? " with sinks" : "";
    GGUFHeader *h = build_gemma(arch);
    Loaded L;
    char msg[128];
    snprintf(msg, sizeof(msg), "%s fixture loads, every tensor used", arch);
    TernaryError le = load(h, &L);
    TEST_ASSERT(le == TN_OK && weights_gguf_last_unused_count() == 0, msg);
    if (le != TN_OK) { unload(&L, h); return; }
    const int g1 = strcmp(arch, "gemma") == 0;
    TEST_ASSERT(L.cfg.act_type == 2 && L.mc.has_qk_norm && L.mc.attn_head_dim == GHD &&
                config_layer_is_swa(&L.cfg, 0) == !g1 && !config_layer_is_swa(&L.cfg, 1),
                "GeGLU, wide-head attention, layer 0 sliding (not Gemma 1) and layer 1 global");
    for (int l = 0; sinks && l < GL; l++) L.w.attn_sinks[l] = (float *)sinks;
    float ref[V], maxr = 0.0f, d1 = 0.0f, d2 = 0.0f;
    ref_gemma(h, g3, NP, sinks, ref);
    for (int v = 0; v < V; v++) if (fabsf(ref[v]) > maxr) maxr = fabsf(ref[v]);
    L.cfg.seq_len = 8;
    RunState s;
    int ran = 0;
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, L.cfg.seq_len) == TN_OK) {
        float *lg = NULL;
        for (int pos = 0; pos < NP; pos++)
            lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
        for (int v = 0; lg && v < V; v++) d1 = fmaxf(d1, fabsf(lg[v] - ref[v]));
        ran = lg != NULL;
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    snprintf(msg, sizeof(msg), "%s%s one token at a time matches the reference (%.3g of %.3g)",
             arch, tag, (double)d1, (double)maxr);
    TEST_ASSERT(ran && maxr > 0.0f && d1 <= 1e-4f * maxr + 1e-6f, msg);

    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    ran = 0;
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, L.cfg.seq_len) == TN_OK &&
        spec_batch_scratch_alloc(&sb, &L.cfg, NP) == TN_OK) {
        int toks[5] = { 1, 2, 3, 4, 5 }, pos[5] = { 0, 1, 2, 3, 4 };
        RunState *st[5] = { &s, &s, &s, &s, &s };
        unsigned char want[5] = { 0, 0, 0, 0, 1 };
        float lg[V];
        ran = transformer_forward_multi_ex(toks, pos, st, NP, want, &L.cfg, &L.w, &sb, &L.mc,
                                           NULL, lg) == TN_OK;
        for (int v = 0; ran && v < V; v++) d2 = fmaxf(d2, fabsf(lg[v] - ref[v]));
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    spec_batch_scratch_free(&sb);
    snprintf(msg, sizeof(msg), "%s%s batched prefill matches the reference (%.3g)", arch, tag,
             (double)d2);
    TEST_ASSERT(ran && d2 <= 1e-4f * maxr + 1e-6f, msg);
    for (int l = 0; sinks && l < GL; l++) L.w.attn_sinks[l] = NULL;
    unload(&L, h);
}

static void test_gemma_matches_reference(void) {
    check_gemma("gemma", NULL);
    check_gemma("gemma2", NULL);
    check_gemma("gemma3", NULL);
}

/* ── Gemma 4 ───────────────────────────────────────────────────────────── */

/* G4L layers: sliding (head G4S), global (head G4G), then two layers that
 * read layer 0's and layer 1's KV (shared_kv_layers 2); every other layer
 * global (pattern T, F); FFN widths G4F0 then G4F1 (an array); per-layer
 * embeddings of G4P values per layer; output scales; rope_freqs zeroing the
 * global layers' last rotary pair (proportional RoPE). Dim D (8), 2 heads,
 * 1 KV head, window GWIN, final soft-cap 0.5. */
enum { G4L = 4, G4S = 4, G4G = 8, G4F0 = 8, G4F1 = 16, G4P = 2 };

static void meta_arch_f32_array(GGUFHeader *h, const char *suffix, const float *v, int n) {
    const void *buf = meta_array_copy(v, (size_t)n * sizeof(float));
    GGUFMeta *m = &h->meta[h->n_meta++];
    memset(m, 0, sizeof(*m));
    snprintf(m->key, sizeof(m->key), "%s.%s", h->arch, suffix);
    m->val_type = GGUF_VAL_ARRAY;
    m->val.array.elem_type = GGUF_VAL_FLOAT32;
    m->val.array.count = (uint64_t)n;
    m->val.array.data = buf;
}

static void meta_arch_bool_array(GGUFHeader *h, const char *suffix, const uint8_t *v, int n) {
    uint8_t *buf = (uint8_t *)malloc((size_t)n);
    memcpy(buf, v, (size_t)n);
    g_bufs[g_nbufs++] = buf;
    GGUFMeta *m = &h->meta[h->n_meta++];
    memset(m, 0, sizeof(*m));
    snprintf(m->key, sizeof(m->key), "%s.%s", h->arch, suffix);
    m->val_type = GGUF_VAL_ARRAY;
    m->val.array.elem_type = GGUF_VAL_BOOL;
    m->val.array.count = (uint64_t)n;
    m->val.array.data = buf;
}

/* The Gemma 3n layout (gemma3n.h): G3NA AltUp streams, LAuReL of rank
 * G3NR, the gaussian top-k on layers 0 and 2, one head width (G4G) on
 * every layer, no rope_freqs and no layer_output_scale. */
enum { G3NA = 4, G3NR = 2 };
static int g_g3n;
static int g3n_sparse(int l) { return l % 2 == 0; }

static int g4_swa(int l) { return l % 2 == 0; }
static int g4_hd(int l) { return g4_swa(l) && !g_g3n ? G4S : G4G; }
static int g4_ff(int l) { return l < 2 ? G4F0 : G4F1; }
/* The 31B layout: head_count_kv per layer, H on the sliding layers and 1 on
 * the global ones, which have no attn_v (V is K's projection). */
static int g_g4_kv;
static int g4_kvh(int l) { return g_g4_kv && g4_swa(l) ? H : KVH; }
/* The 26B-A4B layout: every layer also routes G4NE experts of width G4E,
 * top G4K, beside its dense FFN, with fused ffn_gate_up_exps. */
enum { G4NE = 4, G4K = 2, G4E = 8 };
static int g_g4_moe;

static GGUFHeader *build_gemma4(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), g_g3n ? "gemma3n" : "gemma4");
    static const uint8_t pat[G4L] = { 1, 0, 1, 0 };
    static const int32_t ff[G4L] = { G4F0, G4F0, G4F1, G4F1 };
    meta_arch_u32(h, "embedding_length", D);
    meta_arch_u32(h, "block_count", G4L);
    meta_arch_u32(h, "attention.head_count", H);
    static const int32_t kvh[G4L] = { H, KVH, H, KVH };
    if (g_g4_kv) meta_arch_i32_array(h, "attention.head_count_kv", kvh, G4L);
    else         meta_arch_u32(h, "attention.head_count_kv", KVH);
    meta_arch_i32_array(h, "feed_forward_length", ff, G4L);
    meta_arch_u32(h, "attention.key_length", G4G);
    meta_arch_u32(h, "attention.value_length", G4G);
    if (!g_g3n) {
        meta_arch_u32(h, "attention.key_length_swa", G4S);
        meta_arch_u32(h, "attention.value_length_swa", G4S);
        meta_arch_u32(h, "rope.dimension_count", G4G);
        meta_arch_u32(h, "rope.dimension_count_swa", G4S);
    }
    meta_arch_u32(h, "attention.sliding_window", GWIN);
    meta_arch_bool_array(h, "attention.sliding_window_pattern", pat, G4L);
    if (g_g3n) {
        /* As the real E2B file: shared_kv_layers an F32, a -inf where a
         * layer has no sparsity. */
        static const float sp[G4L] = { 1.6448535f, -INFINITY, 1.6448535f, -INFINITY };
        meta_f32(h, "attention.shared_kv_layers", 2.0f);
        meta_arch_u32(h, "altup.num_inputs", G3NA);
        meta_arch_u32(h, "altup.active_idx", 0);
        meta_arch_f32_array(h, "activation_sparsity_scale", sp, G4L);
    } else {
        meta_arch_u32(h, "attention.shared_kv_layers", 2);
    }
    meta_arch_u32(h, "embedding_length_per_layer_input", G4P);
    meta_f32(h, "rope.freq_base", 1000000.0f);
    meta_f32(h, "rope.freq_base_swa", 10000.0f);
    if (!g_g3n) meta_f32(h, "final_logit_softcapping", 0.5f);   /* Gemma 3n: the default, 30 */
    if (g_g4_moe) {
        meta_arch_u32(h, "expert_count", G4NE);
        meta_arch_u32(h, "expert_used_count", G4K);
        meta_arch_u32(h, "expert_feed_forward_length", G4E);
    }
    tensor_f32(h, "token_embd.weight", D, V);
    tensor_f32(h, "output_norm.weight", D, 0);
    if (!g_g3n) tensor_f32(h, "rope_freqs.weight", G4G / 2, 0);
    if (g_g3n) {
        tensor_f32_3d(h, "altup_proj.weight", D, D, G3NA - 1);
        tensor_f32_3d(h, "altup_unembd_proj.weight", D, D, G3NA - 1);
    }
    tensor_f32(h, "per_layer_token_embd.weight", G4L * G4P, V);
    tensor_f32(h, "per_layer_model_proj.weight", D, G4L * G4P);
    tensor_f32(h, "per_layer_proj_norm.weight", G4P, 0);
    for (int l = 0; l < G4L; l++) {
        char n[64];
        const int hd = g4_hd(l);
#define GT(suffix, a, b) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tensor_f32(h, n, a, b))
        GT("attn_norm.weight", D, 0);
        GT("ffn_norm.weight", D, 0);
        GT("post_attention_norm.weight", D, 0);
        GT("post_ffw_norm.weight", D, 0);
        GT("attn_q.weight", D, H * hd);
        GT("attn_k.weight", D, g4_kvh(l) * hd);
        if (!g_g4_kv || g4_swa(l)) GT("attn_v.weight", D, g4_kvh(l) * hd);
        GT("attn_output.weight", H * hd, D);
        GT("attn_q_norm.weight", hd, 0);
        GT("attn_k_norm.weight", hd, 0);
        GT("ffn_gate.weight", D, g4_ff(l));
        GT("ffn_up.weight", D, g4_ff(l));
        GT("ffn_down.weight", g4_ff(l), D);
        if (g_g4_moe) {
            GT("ffn_gate_inp.weight", D, G4NE);
            GT("ffn_gate_inp.scale", D, 0);
            GT("ffn_down_exps.scale", G4NE, 0);
            GT("pre_ffw_norm_2.weight", D, 0);
            GT("post_ffw_norm_1.weight", D, 0);
            GT("post_ffw_norm_2.weight", D, 0);
            snprintf(n, sizeof(n), "blk.%d.ffn_gate_up_exps.weight", l);
            tensor_f32_3d(h, n, D, 2 * G4E, G4NE);
            snprintf(n, sizeof(n), "blk.%d.ffn_down_exps.weight", l);
            tensor_f32_3d(h, n, G4E, D, G4NE);
        }
        GT("inp_gate.weight", D, G4P);
        GT("proj.weight", G4P, D);
        GT("post_norm.weight", D, 0);
        if (g_g3n) {
            GT("altup_router.weight", D, G3NA);
            GT("altup_router_norm.weight", D, 0);
            GT("altup_predict_coef.weight", G3NA, G3NA * G3NA);
            GT("altup_correct_coef.weight", G3NA, G3NA);
            GT("altup_correct_scale.weight", D, 0);
            GT("laurel_l.weight", D, G3NR);
            GT("laurel_r.weight", G3NR, D);
            GT("laurel_post_norm.weight", D, 0);
        } else {
            GT("layer_output_scale.weight", 1, 0);
        }
#undef GT
    }
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        GGUFTensor *ts = &h->tensors[i];
        float *d = (float *)ts->data;
        size_t n = ts->size_bytes / sizeof(float);
        const int norm = strstr(ts->name, "norm") != NULL;
        for (size_t k = 0; k < n; k++)
            d[k] = (norm ? 1.0f : 0.0f) + 0.3f * sinf(0.7f * (float)k + 1.3f * (float)i);
        if (strstr(ts->name, "layer_output_scale")) d[0] = 0.5f + 0.1f * (float)i / 64.0f;
    }
    if (g_g3n) return h;
    /* Proportional RoPE: the global layers' last pair does not rotate. */
    float *rf = (float *)find_mut(h, "rope_freqs.weight")->data;
    for (int i = 0; i < G4G / 2; i++) rf[i] = i == G4G / 2 - 1 ? 1e30f : 1.0f;
    return h;
}

static void ref_rope_neox_ff(float *v, int hd, int pos, float theta, const float *ff) {
    for (int i = 0; i < hd / 2; i++) {
        float th = (float)pos / powf(theta, (float)(2 * i) / (float)hd) / (ff ? ff[i] : 1.0f);
        float c = cosf(th), sn = sinf(th), a = v[i], b = v[i + hd / 2];
        v[i] = a * c - b * sn;
        v[i + hd / 2] = a * sn + b * c;
    }
}

/* acc += post_ffw_norm_2 of Gemma 4 26B-A4B's routed experts on x (the
 * attention's output, llama.cpp gemma4.cpp): logits = gate_inp .
 * (unit_rms(x) * gate_inp.scale / sqrt(D)), softmax, the top G4K
 * renormalized and times ffn_down_exps.scale; expert e's gate rows then up
 * rows in ffn_gate_up_exps; GELU; the input pre_ffw_norm_2(x). */
static void ref_g4_experts(float *acc, const float *x, GGUFHeader *h, int l) {
    char n[64];
#define TD(suffix) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tdata(h, n))
    float rx[DMAX], x2[DMAX], lg[G4NE], out[DMAX] = { 0 }, hg[G4E], hu[G4E];
    memcpy(rx, x, sizeof(float) * (size_t)D);
    ref_unit_rms(rx, D);
    for (int i = 0; i < D; i++) rx[i] *= TD("ffn_gate_inp.scale")[i] / sqrtf((float)D);
    ref_matvec(lg, rx, TD("ffn_gate_inp.weight"), D, G4NE);
    float mx = lg[0], sum = 0.0f;
    for (int e = 1; e < G4NE; e++) mx = fmaxf(mx, lg[e]);
    for (int e = 0; e < G4NE; e++) { lg[e] = expf(lg[e] - mx); sum += lg[e]; }
    for (int e = 0; e < G4NE; e++) lg[e] /= sum;
    int pick[G4K];
    float wsum = 0.0f;
    for (int j = 0; j < G4K; j++) {
        int b = -1;
        for (int e = 0; e < G4NE; e++) {
            int used = 0;
            for (int q = 0; q < j; q++) used |= pick[q] == e;
            if (!used && (b < 0 || lg[e] > lg[b])) b = e;
        }
        pick[j] = b;
        wsum += lg[b];
    }
    ref_rmsnorm(x2, x, TD("pre_ffw_norm_2.weight"), D);
    for (int j = 0; j < G4K; j++) {
        const int e = pick[j];
        const float wt = lg[e] / wsum * TD("ffn_down_exps.scale")[e];
        const float *gu = TD("ffn_gate_up_exps.weight") + (size_t)e * 2 * G4E * D;
        ref_matvec(hg, x2, gu, D, G4E);
        ref_matvec(hu, x2, gu + (size_t)G4E * D, D, G4E);
        for (int i = 0; i < G4E; i++) hg[i] = ref_gelu(hg[i]) * hu[i];
        float d[DMAX];
        ref_matvec(d, hg, TD("ffn_down_exps.weight") + (size_t)e * D * G4E, G4E, D);
        for (int i = 0; i < D; i++) out[i] += wt * d[i];
    }
    ref_rmsnorm(out, out, TD("post_ffw_norm_2.weight"), D);
    for (int i = 0; i < D; i++) acc[i] += out[i];
#undef TD
}

/* Scalar Gemma 4 forward written from llama.cpp's gemma4.cpp: embedding *
 * sqrt(dim); per-layer inputs (token row * sqrt(P) + RMSNorm(proj(x_emb) /
 * sqrt(dim)) * proj_norm, over sqrt(2)); per layer pre-norm, Q (QK-norm,
 * RoPE with the layer's width and base; rope_freqs on the global layers),
 * K, V (V RMS-normed without a weight) only on layers with their own KV,
 * scores unscaled, window on sliding layers, post-attention norm,
 * residual, GeGLU FFN of the layer's width, post-FFN norm, residual, then
 * x += RMSNorm(proj(GELU(inp_gate x) * ple_l)) * post_norm, x *= scale;
 * output norm, tied head, final soft-cap. Logits of the last of n_pos
 * tokens 1, 2, ... */
/* v *= target / max(rms(v), sqrt(1e-5)) over D values (gemma3n.c). */
static float ref_rms(const float *v) {
    float ss = 0.0f;
    for (int i = 0; i < D; i++) ss += v[i] * v[i];
    return sqrtf(ss / (float)D);
}
static void ref_rescale(float *v, float target) {
    const float r = fmaxf(ref_rms(v), sqrtf(1e-5f));
    for (int i = 0; i < D; i++) v[i] *= target / r;
}

/* Gemma 3n's router modalities on x: tanh(router rmsnorm(x) / D). */
static void ref_g3n_router(float *m, const float *x, GGUFHeader *h, int l) {
    float t[DMAX];
    char n[64];
    snprintf(n, sizeof(n), "blk.%d.altup_router_norm.weight", l);
    ref_rmsnorm(t, x, tdata(h, n), D);
    for (int i = 0; i < D; i++) t[i] /= (float)D;
    snprintf(n, sizeof(n), "blk.%d.altup_router.weight", l);
    ref_matvec(m, t, tdata(h, n), D, G3NA);
    for (int i = 0; i < G3NA; i++) m[i] = tanhf(m[i]);
}

/* The gaussian top-k on n gate values: max(0, g - (mean + k * std)). */
static void ref_g3n_sparsify(float *g, int n, float k) {
    float mean = 0.0f, var = 0.0f;
    for (int i = 0; i < n; i++) mean += g[i];
    mean /= (float)n;
    for (int i = 0; i < n; i++) var += (g[i] - mean) * (g[i] - mean);
    const float cut = mean + k * sqrtf(var / (float)n);
    for (int i = 0; i < n; i++) g[i] = g[i] > cut ? g[i] - cut : 0.0f;
}

static void ref_gemma4(GGUFHeader *h, int n_pos, float *logits) {
    enum { MAXP = 8 };
    static float kc[G4L][MAXP][H * G4G], vc[G4L][MAXP][H * G4G];
    float x[DMAX], xb[DMAX], q[H * G4G], o[H * G4G], fa[G4F1], fb[G4F1], tmp[DMAX];
    float ple[G4L * G4P], pj[G4L * G4P], gate[G4P];
    /* Gemma 3n: the streams (s[0] is x while a layer runs), predictions. */
    float s[G3NA][DMAX], pred[G3NA][DMAX], lau[DMAX], low[G3NR], mod[G3NA];
    const float *rf = g_g3n ? NULL : tdata(h, "rope_freqs.weight");
    char n[64];
#define TD(suffix) (snprintf(n, sizeof(n), "blk.%d." suffix, l), tdata(h, n))
    for (int pos = 0; pos < n_pos; pos++) {
        int tok = pos + 1;
        for (int i = 0; i < D; i++)
            x[i] = tdata(h, "token_embd.weight")[tok * D + i] * sqrtf((float)D);
        ref_matvec(pj, x, tdata(h, "per_layer_model_proj.weight"), D, G4L * G4P);
        for (int l = 0; l < G4L; l++) {
            float *v = pj + l * G4P;
            for (int i = 0; i < G4P; i++) v[i] /= sqrtf((float)D);
            ref_rmsnorm(v, v, tdata(h, "per_layer_proj_norm.weight"), G4P);
        }
        for (int i = 0; i < G4L * G4P; i++)
            ple[i] = (tdata(h, "per_layer_token_embd.weight")[tok * G4L * G4P + i] *
                      sqrtf((float)G4P) + pj[i]) / sqrtf(2.0f);
        for (int j = 1; g_g3n && j < G3NA; j++) {
            ref_matvec(s[j], x, tdata(h, "altup_proj.weight") + (size_t)(j - 1) * D * D, D, D);
            ref_rescale(s[j], ref_rms(x));
        }
        for (int l = 0; l < G4L; l++) {
            const int swa = g4_swa(l), hd = g4_hd(l), src = l < 2 ? l : l - 2;
            if (g_g3n) {
                /* AltUp predict: pred_j = s_j + sum_i C[j][i] s_i. */
                float coef[G3NA * G3NA];
                memcpy(s[0], x, sizeof(float) * (size_t)D);
                ref_g3n_router(mod, x, h, l);
                ref_matvec(coef, mod, TD("altup_predict_coef.weight"), G3NA, G3NA * G3NA);
                for (int j = 0; j < G3NA; j++)
                    for (int d = 0; d < D; d++) {
                        float acc = s[j][d];
                        for (int i = 0; i < G3NA; i++) acc += coef[j * G3NA + i] * s[i][d];
                        pred[j][d] = acc;
                    }
                memcpy(x, pred[0], sizeof(float) * (size_t)D);
            }
            ref_rmsnorm(xb, x, TD("attn_norm.weight"), D);
            if (g_g3n) {
                /* LAuReL on the attention's normed input. */
                ref_matvec(low, xb, TD("laurel_l.weight"), D, G3NR);
                ref_matvec(lau, low, TD("laurel_r.weight"), G3NR, D);
                ref_rmsnorm(lau, lau, TD("laurel_post_norm.weight"), D);
                for (int i = 0; i < D; i++) lau[i] += xb[i];
            }
            ref_matvec(q, xb, TD("attn_q.weight"), D, H * hd);
            for (int hh = 0; hh < H; hh++) {
                ref_rmsnorm(q + hh * hd, q + hh * hd, TD("attn_q_norm.weight"), hd);
                ref_rope_neox_ff(q + hh * hd, hd, pos, swa ? 10000.0f : 1000000.0f,
                                 swa ? NULL : rf);
            }
            const int nkv = g4_kvh(l);
            if (l == src) {
                ref_matvec(kc[l][pos], xb, TD("attn_k.weight"), D, nkv * hd);
                if (find_mut(h, (snprintf(n, sizeof(n), "blk.%d.attn_v.weight", l), n)))
                    ref_matvec(vc[l][pos], xb, TD("attn_v.weight"), D, nkv * hd);
                else
                    memcpy(vc[l][pos], kc[l][pos], sizeof(float) * (size_t)(nkv * hd));
                for (int kh = 0; kh < nkv; kh++) {
                    float *kr = kc[l][pos] + kh * hd;
                    ref_rmsnorm(kr, kr, TD("attn_k_norm.weight"), hd);
                    ref_unit_rms(vc[l][pos] + kh * hd, hd);
                    ref_rope_neox_ff(kr, hd, pos, swa ? 10000.0f : 1000000.0f, swa ? NULL : rf);
                }
            }
            const int t0 = swa && pos + 1 > GWIN ? pos + 1 - GWIN : 0;
            for (int hh = 0; hh < H; hh++) {
                float att[MAXP], mx = -1e30f, sum = 0.0f;
                const int kh = hh / (H / nkv);
                for (int tt = t0; tt <= pos; tt++) {
                    float sc = 0.0f;
                    for (int i = 0; i < hd; i++) sc += q[hh * hd + i] * kc[src][tt][kh * hd + i];
                    att[tt] = sc;
                    if (sc > mx) mx = sc;
                }
                for (int tt = t0; tt <= pos; tt++) { att[tt] = expf(att[tt] - mx); sum += att[tt]; }
                for (int i = 0; i < hd; i++) {
                    float acc = 0.0f;
                    for (int tt = t0; tt <= pos; tt++)
                        acc += att[tt] / sum * vc[src][tt][kh * hd + i];
                    o[hh * hd + i] = acc;
                }
            }
            ref_matvec(tmp, o, TD("attn_output.weight"), H * hd, D);
            ref_rmsnorm(tmp, tmp, TD("post_attention_norm.weight"), D);
            for (int i = 0; i < D; i++) x[i] += tmp[i];
            for (int i = 0; g_g3n && i < D; i++) x[i] = (x[i] + lau[i]) / sqrtf(2.0f);
            const int ffw = g4_ff(l);
            ref_rmsnorm(xb, x, TD("ffn_norm.weight"), D);
            ref_matvec(fa, xb, TD("ffn_gate.weight"), D, ffw);
            ref_matvec(fb, xb, TD("ffn_up.weight"), D, ffw);
            if (g_g3n && g3n_sparse(l)) ref_g3n_sparsify(fa, ffw, 1.6448535f);
            for (int i = 0; i < ffw; i++) fa[i] = ref_gelu(fa[i]) * fb[i];
            ref_matvec(tmp, fa, TD("ffn_down.weight"), ffw, D);
            if (g_g4_moe) {
                ref_rmsnorm(tmp, tmp, TD("post_ffw_norm_1.weight"), D);
                ref_g4_experts(tmp, x, h, l);
            }
            ref_rmsnorm(tmp, tmp, TD("post_ffw_norm.weight"), D);
            for (int i = 0; i < D; i++) x[i] += tmp[i];
            if (g_g3n) {
                /* AltUp correct, then the per-layer embedding into s[1..]. */
                float cc[G3NA];
                ref_g3n_router(mod, x, h, l);
                ref_matvec(cc, mod, TD("altup_correct_coef.weight"), G3NA, G3NA);
                for (int j = 0; j < G3NA; j++)
                    for (int d = 0; d < D; d++)
                        s[j][d] = pred[j][d] + (cc[j] + 1.0f) * (x[d] - pred[0][d]);
                for (int i = 0; i < D; i++) tmp[i] = s[0][i] * TD("altup_correct_scale.weight")[i];
                ref_matvec(gate, tmp, TD("inp_gate.weight"), D, G4P);
                for (int i = 0; i < G4P; i++) gate[i] = ref_gelu(gate[i]) * ple[l * G4P + i];
                ref_matvec(tmp, gate, TD("proj.weight"), G4P, D);
                ref_rmsnorm(tmp, tmp, TD("post_norm.weight"), D);
                for (int j = 1; j < G3NA; j++)
                    for (int i = 0; i < D; i++) s[j][i] += tmp[i];
                memcpy(x, s[0], sizeof(float) * (size_t)D);
                continue;
            }
            ref_matvec(gate, x, TD("inp_gate.weight"), D, G4P);
            for (int i = 0; i < G4P; i++) gate[i] = ref_gelu(gate[i]) * ple[l * G4P + i];
            ref_matvec(tmp, gate, TD("proj.weight"), G4P, D);
            ref_rmsnorm(tmp, tmp, TD("post_norm.weight"), D);
            const float scale = TD("layer_output_scale.weight")[0];
            for (int i = 0; i < D; i++) x[i] = (x[i] + tmp[i]) * scale;
        }
    }
#undef TD
    /* Gemma 3n: the mean of stream 0 and the unembedded others. */
    for (int j = 1; g_g3n && j < G3NA; j++) {
        ref_matvec(tmp, s[j], tdata(h, "altup_unembd_proj.weight") + (size_t)(j - 1) * D * D, D, D);
        ref_rescale(tmp, ref_rms(s[0]));
        for (int i = 0; i < D; i++) x[i] += tmp[i];
    }
    for (int i = 0; g_g3n && i < D; i++) x[i] /= (float)G3NA;
    ref_rmsnorm(xb, x, tdata(h, "output_norm.weight"), D);
    for (int v = 0; v < V; v++) {
        float acc = 0.0f;
        const float *er = tdata(h, "token_embd.weight") + v * D;
        for (int i = 0; i < D; i++) acc += bf16_round(er[i]) * xb[i];
        const float cap = g_g3n ? 30.0f : 0.5f;
        logits[v] = cap * tanhf(acc / cap);
    }
}

/* Gemma 4 (dense, E2B-style, or with g_g4_kv 31B's per-layer KV heads and
 * V = K on the global layers): the fixture loads with every tensor used and
 * matches the scalar reference over 5 tokens one at a time, as one batched
 * prefill, and on a paged KV pool. */
static void gemma4_check(void) {
    const int NP = 5;
    float d4 = INFINITY;
    GGUFHeader *h = build_gemma4();
    Loaded L;
    TernaryError le = load(h, &L);
    TEST_ASSERT(le == TN_OK && weights_gguf_last_unused_count() == 0,
                "gemma4 fixture loads, every tensor used");
    if (le != TN_OK) { unload(&L, h); return; }
    TEST_ASSERT(L.cfg.kv_layers == 2 && config_kv_source(&L.cfg, 2) == 0 &&
                config_kv_source(&L.cfg, 3) == 1 && L.mc.attn_head_dim == G4G &&
                L.mc.attn_head_dim_swa == (g_g3n ? 0 : G4S) && L.w.ffn_dim &&
                L.w.ffn_dim[3] == G4F1 &&
                L.cfg.hidden_dim == G4F1 && L.cfg.ple_dim == G4P && L.cfg.v_norm,
                "gemma4: shared KV sources, head widths, FFN widths, per-layer embeddings");
    TEST_ASSERT(!g_g3n || (L.cfg.altup_n == G3NA && L.w.g3n && L.w.g3n->laurel_rank == G3NR &&
                           L.w.ffn_sparsity && L.w.ffn_sparsity[0] > 1.6f &&
                           isinf(L.w.ffn_sparsity[1])),
                "gemma3n: AltUp streams, LAuReL rank, sparsity on layers 0 and 2 only");
    TEST_ASSERT(L.cfg.final_softcap == (g_g3n ? 30.0f : 0.5f),
                "gemma4: final_logit_softcapping read; Gemma 3n's default 30 without the key");
    /* --fit-measure reruns a layer range, which Gemma 4's MoE FFN and Gemma
     * 3n's AltUp streams do not take. */
    TEST_ASSERT(fit_measure_supported(&(FitMeasureSource){ .w = &L.w, .mc = &L.mc }) ==
                    (!g_g3n && !g_g4_moe),
                "gemma4: --fit-measure takes the dense layouts, not MoE or Gemma 3n");
    TEST_ASSERT(g_g4_kv ? L.cfg.n_kv_heads == H && L.cfg.kv_heads_global == KVH &&
                              config_layer_kv_heads(&L.cfg, 1) == KVH && !L.w.wv[1] && L.w.wv[0]
                        : L.cfg.n_kv_heads == KVH && L.cfg.kv_heads_global == 0 && L.w.wv[1],
                "gemma4: KV heads per layer, attn_v only where the file has it");
    float ref[V], maxr = 0.0f, d1 = INFINITY, d2 = INFINITY;
    ref_gemma4(h, NP, ref);
    for (int v = 0; v < V; v++) maxr = fmaxf(maxr, fabsf(ref[v]));
    L.cfg.seq_len = 8;
    RunState s;
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, L.cfg.seq_len) == TN_OK) {
        float *lg = NULL;
        for (int pos = 0; pos < NP; pos++)
            lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
        if (lg) {
            d1 = 0.0f;
            for (int v = 0; v < V; v++) d1 = fmaxf(d1, fabsf(lg[v] - ref[v]));
        }
        /* A sliding layer's rows are its own width apart: layer 0's second
         * position starts G4S floats in, not at the global width. */
        int packed = 0;
        for (int i = G4S; !g_g3n && i < 2 * G4S; i++)
            packed |= s.qwen3moe_key_cache[0][i] != 0.0f;
        TEST_ASSERT(g_g3n || packed, "gemma4: the sliding layer's KV rows are its own head width");
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    char msg[128];
    snprintf(msg, sizeof(msg), "gemma4 one token at a time matches the reference (%.3g of %.3g)",
             (double)d1, (double)maxr);
    TEST_ASSERT(maxr > 0.0f && d1 <= 1e-4f * maxr + 1e-6f, msg);
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, L.cfg.seq_len) == TN_OK &&
        spec_batch_scratch_alloc(&sb, &L.cfg, NP) == TN_OK) {
        int toks[5] = { 1, 2, 3, 4, 5 }, pos[5] = { 0, 1, 2, 3, 4 };
        RunState *st[5] = { &s, &s, &s, &s, &s };
        unsigned char want[5] = { 0, 0, 0, 0, 1 };
        float lg[V], lgb[5 * V];
        /* Speculative decoding's verify pass: one sequence's rows, each with
         * logits; the last row's are the reference's. */
        if (transformer_forward_batch(toks, 0, NP, &L.cfg, &L.w, &s, &sb, &L.mc, NULL, lgb) ==
            TN_OK) {
            d4 = 0.0f;
            for (int v = 0; v < V; v++) d4 = fmaxf(d4, fabsf(lgb[(NP - 1) * V + v] - ref[v]));
        }
        /* Gemma 3n's AltUp streams run only over every layer in one call. */
        if (g_g3n) {
            TEST_ASSERT(transformer_forward_layers(toks, NULL, pos, st, NP, 0, 1, 0, want,
                                                   &L.cfg, &L.w, &sb, &L.mc, NULL,
                                                   NULL) == TN_ERR_UNSUPPORTED,
                        "gemma3n: layer 0 alone refuses the AltUp streams");
        }
        if (transformer_forward_multi_ex(toks, pos, st, NP, want, &L.cfg, &L.w, &sb, &L.mc, NULL,
                                         lg) == TN_OK) {
            d2 = 0.0f;
            for (int v = 0; v < V; v++) d2 = fmaxf(d2, fabsf(lg[v] - ref[v]));
        }
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    spec_batch_scratch_free(&sb);
    snprintf(msg, sizeof(msg), "gemma4 batched prefill matches the reference (%.3g)", (double)d2);
    TEST_ASSERT(d2 <= 1e-4f * maxr + 1e-6f, msg);
    snprintf(msg, sizeof(msg), "gemma4 transformer_forward_batch matches the reference (%.3g)",
             (double)d4);
    TEST_ASSERT(d4 <= 1e-4f * maxr + 1e-6f, msg);
    /* The paged KV pool (--parallel) holds rows for the layers that own a
     * cache only, each at its own KV heads and head width, as the KV budget
     * counts them, and a decode on it, as the batch core attaches a slot,
     * still matches. */
    KvPool pool;
    float d3 = INFINITY;
    static const int tab[4] = { 3, 0, 2, 1 };
    tn_i64 want_bytes = 0;
    for (int l = 0; l < L.cfg.kv_layers; l++) want_bytes += (tn_i64)g4_kvh(l) * g4_hd(l) * 4 * 2;
    snprintf(msg, sizeof(msg), "gemma4: KV bytes per position %lld, each layer's heads x width "
             "%lld", (long long)kv_strategy_bytes_per_token(&L.cfg, &L.mc), (long long)want_bytes);
    TEST_ASSERT(kv_strategy_bytes_per_token(&L.cfg, &L.mc) == want_bytes, msg);
    KvPoolSpec ps = { 0, 4, 2, KV_TYPE_F32, NULL, 0 };
    KvPoolShape shape = { 0, 0, 0, 0 };
    kv_pool_shape_for(&L.cfg, &L.mc, &ps, &shape);
    if (kv_pool_create_shaped(&pool, &L.cfg, &ps, &shape) == TN_OK) {
        TEST_ASSERT((tn_i64)kv_pool_bytes_per_pos(&pool) ==
                        kv_strategy_bytes_per_token(&L.cfg, &L.mc),
                    "gemma4: the KV pool's bytes per position equal the KV budget's");
        if (run_state_alloc_ex(&s, &L.cfg, L.cfg.seq_len, true) == TN_OK &&
            qwen3moe_run_state_alloc_ex(&s, &L.cfg, &L.mc, L.cfg.seq_len, 0) == TN_OK) {
            kv_pool_attach(&pool, &s, tab);
            float *lg = NULL;
            for (int pos = 0; pos < NP; pos++)
                lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
            d3 = 0.0f;
            for (int v = 0; lg && v < V; v++) d3 = fmaxf(d3, fabsf(lg[v] - ref[v]));
            if (!lg) d3 = INFINITY;
            run_state_free_model(&s, &L.cfg, &L.mc);
        }
        kv_pool_free(&pool);
    }
    snprintf(msg, sizeof(msg), "gemma4 decode on a paged KV pool matches the reference (%.3g)",
             (double)d3);
    TEST_ASSERT(d3 <= 1e-4f * maxr + 1e-6f, msg);
    unload(&L, h);
}

static void test_gemma4_matches_reference(void) {
    gemma4_check();
}

/* Gemma 4 31B's layout on the same fixture: 2 KV heads on the sliding
 * layers, 1 on the global ones, which take V from K's projection. */
/* Gemma 3n's layout on the same fixture (row 5-104): 4 AltUp streams
 * around each layer, LAuReL of rank 2, the gaussian top-k on layers 0 and
 * 2, shared_kv_layers written as an F32 as the converter does. */
static void test_gemma3n_matches_reference(void) {
    g_g3n = 1;
    gemma4_check();
    g_g3n = 0;
}

static void test_gemma4_kv_heads_per_layer(void) {
    g_g4_kv = 1;
    gemma4_check();
    g_g4_kv = 0;
}

/* Gemma 4 26B-A4B's layout on the same fixture, with 31B's KV heads too:
 * every layer routes the top 2 of 4 GELU experts (fused ffn_gate_up_exps,
 * per-expert output scales, the router on its own scaled norm) beside its
 * dense FFN, each branch post-normed. */
static void test_gemma4_moe_matches_reference(void) {
    g_g4_kv = g_g4_moe = 1;
    gemma4_check();
    g_g4_kv = g_g4_moe = 0;
}

/* A Gemma 4 file with experts but no router scale is refused with the
 * tensor's name, and so is a per-layer KV head count that is not one count
 * per layer kind (here a sliding layer with a different count). */
static void test_gemma4_variants_refused(void) {
    for (int c = 0; c < 2; c++) {
        g_g4_moe = c == 0;
        GGUFHeader *h = build_gemma4();
        g_g4_moe = 0;
        if (c == 0) {
            snprintf(find_mut(h, "blk.1.ffn_gate_inp.scale")->name, sizeof(h->tensors[0].name),
                     "unused");
        } else {
            static const int32_t kv[G4L] = { 2, 1, 1, 1 };
            for (uint64_t i = 0; i < h->n_meta; i++)
                if (strcmp(h->meta[i].key, "gemma4.attention.head_count_kv") == 0)
                    snprintf(h->meta[i].key, sizeof(h->meta[i].key), "unused");
            meta_arch_i32_array(h, "attention.head_count_kv", kv, G4L);
        }
        Loaded L;
        char msg[512];
        TernaryError e = load_capture(h, &L, msg, sizeof(msg));
        TEST_ASSERT(c == 0 ? e != TN_OK && strstr(msg, "blk.1.ffn_gate_inp.scale") != NULL
                           : e == TN_ERR_UNSUPPORTED && strstr(msg, "per-layer KV head count"),
                    c == 0 ? "gemma4 experts without a router scale refused, the tensor named"
                           : "gemma4 with two KV head counts among its sliding layers refused");
        unload(&L, h);
    }
}

/* Attention sinks, a different logit per head, on the Gemma 3 fixture. */
static void test_attention_sinks_per_head(void) {
    static const float sinks[H] = { 0.8f, -1.5f };
    check_gemma("gemma3", sinks);
}

/* ── Phi-3 ─────────────────────────────────────────────────────────────── */

#define PHD 8     /* head width: dim 8, one head */
#define PROT 4    /* rotated dims per head (partial rotary) */
#define PORIG 3   /* rope.scaling.original_context_length */

/* Granite: the llama fixture with Granite's four multipliers (embedding
 * 1.5, attention scale 0.4, residual 0.22, logits / 8) matches the
 * reference with them, one token at a time and batched; a file without
 * logit_scale is refused. ffn_down is scaled so the FFN's share of the
 * residual stream shows in the logits. */
static void test_granite_multipliers(void) {
    enum { NP = 4 };
    GGUFHeader *h = build_llama("granite", 0);
    GGUFTensor *fd = find_mut(h, "blk.0.ffn_down.weight");
    for (size_t k = 0; k < fd->size_bytes / sizeof(float); k++) ((float *)fd->data)[k] *= 20.0f;
    meta_f32(h, "embedding_scale", 1.5f);
    meta_f32(h, "attention.scale", 0.4f);
    meta_f32(h, "residual_scale", 0.22f);
    meta_f32(h, "logit_scale", 8.0f);
    Loaded L;
    TEST_ASSERT(load(h, &L) == TN_OK && L.cfg.embd_scale == 1.5f && L.cfg.attn_scale == 0.4f &&
                L.cfg.residual_scale == 0.22f && L.cfg.logit_scale == 0.125f,
                "granite loads with its multipliers");
    L.cfg.seq_len = 8;
    float ref[V], plain[V], maxr = 0.0f, dplain = 0.0f, d1 = INFINITY, d2 = INFINITY;
    ref_forward(h, D / H, NP, plain);
    g_ref_gr[0] = 1.5f, g_ref_gr[1] = 0.4f, g_ref_gr[2] = 0.22f, g_ref_gr[3] = 8.0f;
    ref_forward(h, D / H, NP, ref);
    memset(g_ref_gr, 0, sizeof(g_ref_gr));
    for (int v = 0; v < V; v++) {
        maxr = fmaxf(maxr, fabsf(ref[v]));
        dplain = fmaxf(dplain, fabsf(plain[v] - ref[v]));
    }
    TEST_ASSERT(dplain > 1e-2f * maxr, "the multipliers change the reference's logits");
    RunState s;
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, L.cfg.seq_len) == TN_OK) {
        float *lg = NULL;
        for (int pos = 0; pos < NP; pos++)
            lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
        d1 = 0.0f;
        for (int v = 0; lg && v < V; v++) d1 = fmaxf(d1, fabsf(lg[v] - ref[v]));
        if (!lg) d1 = INFINITY;
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    TEST_ASSERT(d1 < 1e-4f * maxr, "granite decode matches the reference");
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, L.cfg.seq_len) == TN_OK &&
        spec_batch_scratch_alloc(&sb, &L.cfg, NP) == TN_OK) {
        int toks[NP] = { 1, 2, 3, 4 }, pos[NP] = { 0, 1, 2, 3 };
        RunState *st[NP] = { &s, &s, &s, &s };
        unsigned char want[NP] = { 0, 0, 0, 1 };
        float lg[V];
        if (transformer_forward_multi_ex(toks, pos, st, NP, want, &L.cfg, &L.w, &sb, &L.mc, NULL,
                                         lg) == TN_OK) {
            d2 = 0.0f;
            for (int v = 0; v < V; v++) d2 = fmaxf(d2, fabsf(lg[v] - ref[v]));
        }
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    spec_batch_scratch_free(&sb);
    TEST_ASSERT(d2 < 1e-4f * maxr, "granite batched prefill matches the reference");
    unload(&L, h);
    h = build_llama("granite", 0);
    Config cfg;
    TEST_ASSERT(config_from_gguf(&cfg, h) == TN_ERR_INVALID_CONFIG,
                "granite without logit_scale is refused");
    free_bufs();
    free(h);
    h = build_llama("granite", 0);
    meta_f32(h, "logit_scale", 8.0f);
    tensor_f32(h, "blk.0.attn_output.bias", D, 0);
    TEST_ASSERT(config_from_gguf(&cfg, h) == TN_ERR_UNSUPPORTED,
                "granite with an attention-output bias is refused");
    free_bufs();
    free(h);
}

/* Qwen2-MoE: the Mixtral fixture as qwen2moe with Q/K/V biases, a shared
 * expert of sf rows scaled by sigmoid(ffn_gate_inp_shexp . x), and the
 * routed weights not renormalized (llama.cpp qwen2moe.cpp); one token at a
 * time and batched. Without the gate the reference differs. sf 2 FF is
 * wider than feed_forward_length, as Qwen2-57B-A14B's 20480 against 18944. */
static void check_qwen2moe(int sf) {
    const int NP = 3;
    GGUFHeader *h = build_moe_arch("qwen2moe", 4, 2);
    meta_arch_u32(h, "expert_feed_forward_length", FF);
    meta_arch_u32(h, "expert_shared_feed_forward_length", (uint32_t)sf);
    tensor_f32(h, "blk.0.attn_q.bias", D, 0);
    tensor_f32(h, "blk.0.attn_k.bias", KVH * (D / H), 0);
    tensor_f32(h, "blk.0.attn_v.bias", KVH * (D / H), 0);
    tensor_f32(h, "blk.0.ffn_gate_shexp.weight", D, (uint64_t)sf);
    tensor_f32(h, "blk.0.ffn_up_shexp.weight", D, (uint64_t)sf);
    tensor_f32(h, "blk.0.ffn_down_shexp.weight", (uint64_t)sf, D);
    tensor_f32(h, "blk.0.ffn_gate_inp_shexp.weight", D, 0);
    float *g = (float *)find_mut(h, "blk.0.ffn_gate_inp_shexp.weight")->data;
    for (int i = 0; i < D; i++) g[i] = 4.0f * sinf(1.7f * (float)i);
    /* A shared expert large enough for its gate to show in the logits. */
    GGUFTensor *sd = find_mut(h, "blk.0.ffn_down_shexp.weight");
    for (size_t k = 0; k < sd->size_bytes / sizeof(float); k++) ((float *)sd->data)[k] *= 40.0f;
    Loaded L;
    TernaryError le = load(h, &L);
    TEST_ASSERT(le == TN_OK && weights_gguf_last_unused_count() == 0 &&
                    L.cfg.hidden_dim == (sf > FF ? sf : FF),
                "qwen2moe fixture loads, every tensor used, the FFN buffers the widest");
    if (le != TN_OK) { unload(&L, h); return; }
    float ref[V], ungated[V], maxr = 0.0f, dg = 0.0f, d1 = INFINITY, d2 = INFINITY;
    g_ref_neox = 1;
    g_ref_renorm = 0;
    ref_forward(h, D / H, NP, ref);
    GGUFTensor *gt = find_mut(h, "blk.0.ffn_gate_inp_shexp.weight");
    snprintf(gt->name, sizeof(gt->name), "unused");
    ref_forward(h, D / H, NP, ungated);
    snprintf(gt->name, sizeof(gt->name), "blk.0.ffn_gate_inp_shexp.weight");
    g_ref_neox = 0;
    g_ref_renorm = 1;
    for (int v = 0; v < V; v++) {
        maxr = fmaxf(maxr, fabsf(ref[v]));
        dg = fmaxf(dg, fabsf(ungated[v] - ref[v]));
    }
    TEST_ASSERT(dg > 1e-3f * maxr, "the shared expert's gate changes the reference");
    L.cfg.seq_len = 8;
    RunState s;
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK) {
        float *lg = NULL;
        for (int pos = 0; pos < NP; pos++)
            lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
        d1 = 0.0f;
        for (int v = 0; lg && v < V; v++) d1 = fmaxf(d1, fabsf(lg[v] - ref[v]));
        if (!lg) d1 = INFINITY;
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    char msg[128];
    snprintf(msg, sizeof(msg), "qwen2moe (shared %d) matches the reference (%.3g of %.3g)", sf,
             (double)d1, (double)maxr);
    TEST_ASSERT(maxr > 0.0f && d1 < 1e-4f * maxr, msg);
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK &&
        spec_batch_scratch_alloc(&sb, &L.cfg, NP) == TN_OK) {
        int toks[3] = { 1, 2, 3 }, pos[3] = { 0, 1, 2 };
        RunState *st[3] = { &s, &s, &s };
        unsigned char want[3] = { 0, 0, 1 };
        float lg[V];
        if (transformer_forward_multi_ex(toks, pos, st, NP, want, &L.cfg, &L.w, &sb, &L.mc, NULL,
                                         lg) == TN_OK) {
            d2 = 0.0f;
            for (int v = 0; v < V; v++) d2 = fmaxf(d2, fabsf(lg[v] - ref[v]));
        }
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    spec_batch_scratch_free(&sb);
    snprintf(msg, sizeof(msg), "qwen2moe (shared %d) batched prefill matches the reference (%.3g)",
             sf, (double)d2);
    TEST_ASSERT(d2 < 1e-4f * maxr, msg);
    unload(&L, h);
}

static void test_qwen2moe_matches_reference(void) {
    check_qwen2moe(FF);
    check_qwen2moe(2 * FF);
}

/* MiniMax-M2: the Mixtral fixture as minimax-m2 in the real model's shape
 * (heads twice dim / head_count wide, so Q is twice dim, as 6144 against
 * 3072; half of each head rotated, 4 of 8 as 64 of 128, where NEOX pairs
 * differ from NORM's), with the full-width QK-norm (OLMoE's), sigmoid
 * gating with a selection bias (exp_probs_b) and renormalized picks
 * (llama.cpp minimax-m2.cpp), and an MTP block after the trunk
 * (nextn_predict_layers 1), which does not run. The bias is large enough
 * to change the picks: without it the reference differs. */
static void test_minimax_m2_matches_reference(void) {
    int ran;
    float lg[V], unb[V], maxr = 0.0f, dunb = 0.0f;
    enum { MHD = 8 };
    GGUFHeader *h = build_moe_arch_head("minimax-m2", 4, 2, MHD);
    meta_arch_u32(h, "expert_gating_func", MOE_GATING_SIGMOID);
    meta_arch_u32(h, "rope.dimension_count", (uint32_t)(MHD / 2));
    tensor_f32(h, "blk.0.attn_q_norm.weight", (uint64_t)H * MHD, 0);
    tensor_f32(h, "blk.0.attn_k_norm.weight", (uint64_t)KVH * MHD, 0);
    sharp_qk_norms(h);
    /* The MTP block: block 1 of 2, after the trunk. */
    for (uint64_t i = 0; i < h->n_meta; i++)
        if (strcmp(h->meta[i].key, "minimax-m2.block_count") == 0) h->meta[i].val.u32 = 2;
    meta_arch_u32(h, "nextn_predict_layers", 1);
    tensor_f32(h, "blk.1.attn_norm.weight", D, 0);
    tensor_f32(h, "blk.0.exp_probs_b.bias", 4, 0);
    float *b = (float *)find_mut(h, "blk.0.exp_probs_b.bias")->data;
    b[0] = 0.0f, b[1] = 0.5f, b[2] = -0.5f, b[3] = 1.0f;
    g_ref_olmoe = 1;
    g_ref_sigmoid = 1;
    g_ref_rot = MHD / 2;
    ref_forward(h, MHD, 3, lg);
    b[0] = b[1] = b[2] = b[3] = 0.0f;
    ref_forward(h, MHD, 3, unb);
    b[0] = 0.0f, b[1] = 0.5f, b[2] = -0.5f, b[3] = 1.0f;
    float full[V], dfull = 0.0f;
    g_ref_rot = 0;
    ref_forward(h, MHD, 3, full);
    g_ref_rot = MHD / 2;
    for (int v = 0; v < V; v++) {
        maxr = fmaxf(maxr, fabsf(lg[v]));
        dunb = fmaxf(dunb, fabsf(unb[v] - lg[v]));
        dfull = fmaxf(dfull, fabsf(full[v] - lg[v]));
    }
    Config cfg;
    TEST_ASSERT(config_from_gguf(&cfg, h) == TN_OK && cfg.n_layers == 1 &&
                    cfg.rope_dim == MHD / 2 &&
                cfg.qk_norm_full && cfg.rope_layout == ROPE_LAYOUT_NEOX,
                "minimax-m2: the trunk only, NEOX partial rotary of half the head, "
                "QK-norm over all heads");
    float d = forward_vs_ref(h, MHD, 3, &ran);
    g_ref_olmoe = 0;
    g_ref_sigmoid = 0;
    g_ref_rot = 0;
    TEST_ASSERT(dunb > 1e-3f * maxr, "the selection bias changes the reference's picks");
    char msg0[128];
    snprintf(msg0, sizeof(msg0), "the partial rotation changes the reference (%.3g of %.3g)",
             (double)dfull, (double)maxr);
    TEST_ASSERT(dfull > 1e-3f * maxr, msg0);
    char msg[128];
    snprintf(msg, sizeof(msg), "MiniMax-M2 matches the scalar reference (%.3g of %.3g)",
             (double)d, (double)maxr);
    TEST_ASSERT(ran && maxr > 0.0f && d < 1e-4f * maxr, msg);
}

/* PhiMoE (Phi-3.5-MoE): the Mixtral fixture as phimoe, as transformers'
 * modeling_phimoe.py: LayerNorms with biases, biases on Q/K/V, the
 * attention output and the classifier, NEOX rotation, and sparsemixer
 * routing; one token at a time and batched. llama.cpp's approximation
 * (RMSNorm plus the bias, a renormalized softmax top-2) differs. */
static void test_phimoe_matches_reference(void) {
    const int NP = 3;
    GGUFHeader *h = build_moe_arch("phimoe", 4, 2);
    static const char *const bias[] = { "blk.0.attn_norm.bias", "blk.0.ffn_norm.bias",
                                        "blk.0.attn_q.bias", "blk.0.attn_output.bias",
                                        "output_norm.bias" };
    for (size_t i = 0; i < sizeof(bias) / sizeof(bias[0]); i++) tensor_f32(h, bias[i], D, 0);
    tensor_f32(h, "blk.0.attn_k.bias", KVH * (D / H), 0);
    tensor_f32(h, "blk.0.attn_v.bias", KVH * (D / H), 0);
    tensor_f32(h, "output.weight", D, V);
    tensor_f32(h, "output.bias", V, 0);
    Loaded L;
    TernaryError le = load(h, &L);
    TEST_ASSERT(le == TN_OK && weights_gguf_last_unused_count() == 0,
                "phimoe fixture loads, every tensor used");
    if (le != TN_OK) { unload(&L, h); return; }
    float ref[V], approx[V], maxr = 0.0f, da = 0.0f, d1 = INFINITY, d2 = INFINITY;
    g_ref_neox = 1;
    ref_forward(h, D / H, NP, approx);
    g_ref_sparsemixer = g_ref_layernorm = 1;
    ref_forward(h, D / H, NP, ref);
    g_ref_sparsemixer = g_ref_layernorm = 0;
    g_ref_neox = 0;
    for (int v = 0; v < V; v++) {
        maxr = fmaxf(maxr, fabsf(ref[v]));
        da = fmaxf(da, fabsf(approx[v] - ref[v]));
    }
    TEST_ASSERT(L.cfg.layer_norm && L.mc.expert_gating_func == MOE_GATING_SPARSEMIXER &&
                    da > 1e-3f * maxr,
                "phimoe: LayerNorm and sparsemixer, which differ from llama.cpp's approximation");
    L.cfg.seq_len = 8;
    RunState s;
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK) {
        float *lg = NULL;
        for (int pos = 0; pos < NP; pos++)
            lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
        d1 = 0.0f;
        for (int v = 0; lg && v < V; v++) d1 = fmaxf(d1, fabsf(lg[v] - ref[v]));
        if (!lg) d1 = INFINITY;
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    char msg[128];
    snprintf(msg, sizeof(msg), "phimoe matches the reference (%.3g of %.3g)", (double)d1,
             (double)maxr);
    TEST_ASSERT(maxr > 0.0f && d1 < 1e-4f * maxr, msg);
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK &&
        spec_batch_scratch_alloc(&sb, &L.cfg, NP) == TN_OK) {
        int toks[3] = { 1, 2, 3 }, pos[3] = { 0, 1, 2 };
        RunState *st[3] = { &s, &s, &s };
        unsigned char want[3] = { 0, 0, 1 };
        float lg[V];
        if (transformer_forward_multi_ex(toks, pos, st, NP, want, &L.cfg, &L.w, &sb, &L.mc, NULL,
                                         lg) == TN_OK) {
            d2 = 0.0f;
            for (int v = 0; v < V; v++) d2 = fmaxf(d2, fabsf(lg[v] - ref[v]));
        }
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    spec_batch_scratch_free(&sb);
    snprintf(msg, sizeof(msg), "phimoe batched prefill matches the reference (%.3g)", (double)d2);
    TEST_ASSERT(d2 < 1e-4f * maxr, msg);
    unload(&L, h);
}

/* Granite-MoE: the Mixtral fixture as granitemoe with Granite's four
 * multipliers, against the reference with them (llama.cpp granite.cpp
 * routes it as Mixtral: softmax top-k renormalized), one token at a time. */
static void test_granitemoe_matches_reference(void) {
    int ran;
    float lg[V], maxr = 0.0f;
    GGUFHeader *h = build_moe_arch("granitemoe", 4, 2);
    meta_f32(h, "embedding_scale", 1.5f);
    meta_f32(h, "attention.scale", 0.4f);
    meta_f32(h, "residual_scale", 0.22f);
    meta_f32(h, "logit_scale", 8.0f);
    g_ref_gr[0] = 1.5f, g_ref_gr[1] = 0.4f, g_ref_gr[2] = 0.22f, g_ref_gr[3] = 8.0f;
    ref_forward(h, D / H, 3, lg);
    for (int v = 0; v < V; v++) if (fabsf(lg[v]) > maxr) maxr = fabsf(lg[v]);
    float d = forward_vs_ref(h, D / H, 3, &ran);
    memset(g_ref_gr, 0, sizeof(g_ref_gr));
    char msg[128];
    snprintf(msg, sizeof(msg), "Granite-MoE matches the scalar reference (%.3g of %.3g)",
             (double)d, (double)maxr);
    TEST_ASSERT(ran && maxr > 0.0f && d < 1e-4f * maxr, msg);
}

/* 1-layer phi3 fixture: dim D (8), one head of 8 and one KV head, wider
 * than its rotated part (PROT 4); fused attn_qkv
 * (Q, K, V rows) and ffn_up (gate rows, then up rows), short and long
 * LongRoPE factors, rope.scaling.attn_factor 1.25. */
static GGUFHeader *build_phi3(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "phi3");
    meta_arch_u32(h, "embedding_length", D);
    meta_arch_u32(h, "block_count", 1);
    meta_arch_u32(h, "attention.head_count", 1);
    meta_arch_u32(h, "attention.head_count_kv", 1);
    meta_arch_u32(h, "feed_forward_length", FF);
    meta_arch_u32(h, "rope.dimension_count", PROT);
    meta_arch_u32(h, "rope.scaling.original_context_length", PORIG);
    meta_f32(h, "rope.scaling.attn_factor", 1.25f);
    tensor_f32(h, "token_embd.weight", D, V);
    tensor_f32(h, "output_norm.weight", D, 0);
    tensor_f32(h, "blk.0.attn_norm.weight", D, 0);
    tensor_f32(h, "blk.0.ffn_norm.weight", D, 0);
    tensor_f32(h, "blk.0.attn_qkv.weight", D, 3 * PHD);
    tensor_f32(h, "blk.0.attn_output.weight", PHD, D);
    tensor_f32(h, "blk.0.ffn_up.weight", D, 2 * FF);
    tensor_f32(h, "blk.0.ffn_down.weight", FF, D);
    tensor_f32(h, "rope_factors_short.weight", PROT / 2, 0);
    tensor_f32(h, "rope_factors_long.weight", PROT / 2, 0);
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        GGUFTensor *ts = &h->tensors[i];
        float *d = (float *)ts->data;
        size_t n = ts->size_bytes / sizeof(float);
        int factors = strstr(ts->name, "rope_factors") != NULL;
        float bias = strstr(ts->name, "norm") ? 1.0f : 0.0f;
        for (size_t k = 0; k < n; k++)
            d[k] = factors ? (strstr(ts->name, "long") ? 4.0f + (float)k : 0.5f + (float)k)
                           : bias + 0.3f * sinf(0.7f * (float)k + 1.3f * (float)i);
    }
    return h;
}

/* Scalar Phi-3 forward from llama.cpp's phi3.cpp: rows 0..7 / 8..15 /
 * 16..23 of attn_qkv are Q, K, V; NEOX rotation of the first PROT dims with
 * base 10000 divided by the factor set (long when the context exceeds
 * PORIG), amplitude 1.25; SwiGLU of ffn_up's first FF rows (gate) and last
 * FF rows (up). Logits of the last of n_pos tokens 1, 2, ... */
static void ref_phi3(GGUFHeader *h, int n_pos, int long_ctx, float *logits) {
    enum { MAXP = 8 };
    float kc[MAXP][PHD], vc[MAXP][PHD], x[DMAX], xb[DMAX], q[PHD], o[PHD], fa[FF], fb[FF], tmp[DMAX];
    const float *qkv = tdata(h, "blk.0.attn_qkv.weight"), *up = tdata(h, "blk.0.ffn_up.weight");
    const float *ff = tdata(h, long_ctx ? "rope_factors_long.weight" : "rope_factors_short.weight");
    for (int pos = 0; pos < n_pos; pos++) {
        for (int i = 0; i < D; i++) x[i] = tdata(h, "token_embd.weight")[(pos + 1) * D + i];
        ref_rmsnorm(xb, x, tdata(h, "blk.0.attn_norm.weight"), D);
        ref_matvec(q, xb, qkv, D, PHD);
        ref_matvec(kc[pos], xb, qkv + PHD * D, D, PHD);
        ref_matvec(vc[pos], xb, qkv + 2 * PHD * D, D, PHD);
        for (int v = 0; v < 2; v++) {
            float *r = v ? kc[pos] : q;
            for (int i = 0; i < PROT / 2; i++) {
                float th = (float)pos / powf(10000.0f, (float)(2 * i) / (float)PROT) / ff[i];
                float c = cosf(th) * 1.25f, sn = sinf(th) * 1.25f, a = r[i], b = r[i + PROT / 2];
                r[i] = a * c - b * sn;
                r[i + PROT / 2] = a * sn + b * c;
            }
        }
        float att[MAXP], mx = -1e30f, sum = 0.0f;
        for (int tt = 0; tt <= pos; tt++) {
            float sc = 0.0f;
            for (int i = 0; i < PHD; i++) sc += q[i] * kc[tt][i];
            att[tt] = sc / sqrtf((float)PHD);
            if (att[tt] > mx) mx = att[tt];
        }
        for (int tt = 0; tt <= pos; tt++) { att[tt] = expf(att[tt] - mx); sum += att[tt]; }
        for (int i = 0; i < PHD; i++) {
            float acc = 0.0f;
            for (int tt = 0; tt <= pos; tt++) acc += att[tt] / sum * vc[tt][i];
            o[i] = acc;
        }
        ref_matvec(tmp, o, tdata(h, "blk.0.attn_output.weight"), PHD, D);
        for (int i = 0; i < D; i++) x[i] += tmp[i];
        ref_rmsnorm(xb, x, tdata(h, "blk.0.ffn_norm.weight"), D);
        ref_matvec(fa, xb, up, D, FF);
        ref_matvec(fb, xb, up + FF * D, D, FF);
        for (int i = 0; i < FF; i++) fa[i] = fa[i] / (1.0f + expf(-fa[i])) * fb[i];
        ref_matvec(tmp, fa, tdata(h, "blk.0.ffn_down.weight"), FF, D);
        for (int i = 0; i < D; i++) x[i] += tmp[i];
    }
    ref_rmsnorm(xb, x, tdata(h, "output_norm.weight"), D);
    for (int v = 0; v < V; v++) {
        float acc = 0.0f;
        for (int i = 0; i < D; i++)
            acc += bf16_round(tdata(h, "token_embd.weight")[v * D + i]) * xb[i];
        logits[v] = acc;
    }
}

/* Phi-3 matches the reference with a context of 3 (short factors) and of 8
 * (long factors: past the original 3), one token at a time and batched. */
static void test_phi3_matches_reference(void) {
    for (int lc = 0; lc < 2; lc++) {
        const int NP = 3, ctx = lc ? 8 : 3;
        GGUFHeader *h = build_phi3();
        Loaded L;
        TernaryError le = load(h, &L);
        TEST_ASSERT(le == TN_OK && weights_gguf_last_unused_count() == 0,
                    "phi3 fixture loads (fused QKV and gate+up), every tensor used");
        if (le != TN_OK) { unload(&L, h); continue; }
        TEST_ASSERT(L.cfg.rope_dim == PROT && L.cfg.rope_factors_long && L.mc.has_qk_norm,
                    "partial rotary, LongRoPE factors, wide-head attention");
        float ref[V], maxr = 0.0f, d1 = 0.0f, d2 = 0.0f;
        ref_phi3(h, NP, lc, ref);
        for (int v = 0; v < V; v++) if (fabsf(ref[v]) > maxr) maxr = fabsf(ref[v]);
        L.cfg.seq_len = ctx;
        RunState s;
        int ran = 0;
        if (run_state_alloc_model(&s, &L.cfg, &L.mc, ctx) == TN_OK) {
            float *lg = NULL;
            for (int pos = 0; pos < NP; pos++)
                lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
            for (int v = 0; lg && v < V; v++) d1 = fmaxf(d1, fabsf(lg[v] - ref[v]));
            ran = lg != NULL;
            run_state_free_model(&s, &L.cfg, &L.mc);
        }
        char msg[128];
        snprintf(msg, sizeof(msg), "phi3 ctx %d (%s factors) matches the reference (%.3g of %.3g)",
                 ctx, lc ? "long" : "short", (double)d1, (double)maxr);
        TEST_ASSERT(ran && maxr > 0.0f && d1 <= 1e-4f * maxr + 1e-6f, msg);
        SpecBatchScratch sb;
        memset(&sb, 0, sizeof(sb));
        ran = 0;
        if (run_state_alloc_model(&s, &L.cfg, &L.mc, ctx) == TN_OK &&
            spec_batch_scratch_alloc(&sb, &L.cfg, NP) == TN_OK) {
            int toks[3] = { 1, 2, 3 }, pos[3] = { 0, 1, 2 };
            RunState *st[3] = { &s, &s, &s };
            unsigned char want[3] = { 0, 0, 1 };
            float lg[V];
            ran = transformer_forward_multi_ex(toks, pos, st, NP, want, &L.cfg, &L.w, &sb, &L.mc,
                                               NULL, lg) == TN_OK;
            for (int v = 0; ran && v < V; v++) d2 = fmaxf(d2, fabsf(lg[v] - ref[v]));
            run_state_free_model(&s, &L.cfg, &L.mc);
        }
        spec_batch_scratch_free(&sb);
        TEST_ASSERT(ran && d2 <= 1e-4f * maxr + 1e-6f, "phi3 batched prefill matches the reference");
        unload(&L, h);
    }
}


/* 1-layer phi2 fixture: dim D (8), 2 heads of 4 (rotating PROT2 of them),
 * two KV heads, a gateless ffn_up/ffn_down with biases, LayerNorm biases on
 * attn_norm and output_norm, an output bias; Q/K/V as separate tensors
 * (current llama.cpp conversions) or one attn_qkv with its bias (older
 * ones). */
#define PROT2 2
static GGUFHeader *build_phi2(int fused) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    /* fused 2: Falcon, the same block (one LayerNorm for a parallel
     * attention and gateless GELU FFN) with a fused attn_qkv, a rotation
     * of the whole head, and no projection biases or output bias. */
    const int falcon = fused == 2;
    snprintf(h->arch, sizeof(h->arch), falcon ? "falcon" : "phi2");
    meta_arch_u32(h, "embedding_length", D);
    meta_arch_u32(h, "block_count", 1);
    meta_arch_u32(h, "attention.head_count", 2);
    meta_arch_u32(h, "attention.head_count_kv", 2);
    meta_arch_u32(h, "feed_forward_length", FF);
    if (!falcon) meta_arch_u32(h, "rope.dimension_count", PROT2);
    meta_f32(h, "attention.layer_norm_epsilon", 1e-5f);
    tensor_f32(h, "token_embd.weight", D, V);
    tensor_f32(h, "output_norm.weight", D, 0);
    tensor_f32(h, "output_norm.bias", D, 0);
    tensor_f32(h, "output.weight", D, V);
    if (!falcon) tensor_f32(h, "output.bias", V, 0);
    tensor_f32(h, "blk.0.attn_norm.weight", D, 0);
    tensor_f32(h, "blk.0.attn_norm.bias", D, 0);
    if (falcon) {
        tensor_f32(h, "blk.0.attn_qkv.weight", D, 3 * D);
    } else if (fused) {
        tensor_f32(h, "blk.0.attn_qkv.weight", D, 3 * D);
        tensor_f32(h, "blk.0.attn_qkv.bias", 3 * D, 0);
    } else {
        tensor_f32(h, "blk.0.attn_q.weight", D, D);
        tensor_f32(h, "blk.0.attn_k.weight", D, D);
        tensor_f32(h, "blk.0.attn_v.weight", D, D);
        tensor_f32(h, "blk.0.attn_q.bias", D, 0);
        tensor_f32(h, "blk.0.attn_k.bias", D, 0);
        tensor_f32(h, "blk.0.attn_v.bias", D, 0);
    }
    tensor_f32(h, "blk.0.attn_output.weight", D, D);
    tensor_f32(h, "blk.0.ffn_up.weight", D, FF);
    tensor_f32(h, "blk.0.ffn_down.weight", FF, D);
    if (!falcon) {
        tensor_f32(h, "blk.0.attn_output.bias", D, 0);
        tensor_f32(h, "blk.0.ffn_up.bias", FF, 0);
        tensor_f32(h, "blk.0.ffn_down.bias", D, 0);
    }
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        GGUFTensor *ts = &h->tensors[i];
        float *d = (float *)ts->data;
        float base = strstr(ts->name, "norm.weight") ? 1.0f : 0.0f;
        for (size_t k = 0; k < ts->size_bytes / sizeof(float); k++)
            d[k] = base + 0.3f * sinf(0.7f * (float)k + 1.3f * (float)i);
    }
    return h;
}

/* LayerNorm of n values, times w plus b. */
static void ref_layernorm(float *o, const float *x, const float *w, const float *b, int n) {
    double m = 0.0, v = 0.0;
    for (int i = 0; i < n; i++) m += x[i];
    m /= n;
    for (int i = 0; i < n; i++) v += (x[i] - m) * (x[i] - m);
    v /= n;
    for (int i = 0; i < n; i++) o[i] = (float)((x[i] - m) / sqrt(v + 1e-5)) * w[i] + b[i];
}

static void ref_block_norm(GGUFHeader *h, float *o, const float *x, const char *wn,
                           const char *bn) {
    if (g_ref_layernorm) {
        ref_layernorm(o, x, tdata(h, wn), tdata(h, bn), D);
        return;
    }
    ref_rmsnorm(o, x, tdata(h, wn), D);
    ref_add_bias(h, bn, o, D);
}

/* Scalar Phi-2 forward written from llama.cpp's phi2.cpp: LayerNorm, Q/K/V
 * with biases, NEOX rotation of the first PROT2 dims of each head (base
 * 10000), attention, output projection plus bias; the FFN (up plus bias,
 * GELU, down plus bias) reads the same normed input, and both outputs add
 * to the residual; final LayerNorm, classifier plus bias. Logits of the
 * last of n_pos tokens 1, 2, ... */
static void ref_phi2(GGUFHeader *h, int fused, int n_pos, float *logits) {
    enum { MAXP = 8, HD2 = 4 };
    const int falcon = fused == 2, rot = falcon ? HD2 : PROT2;
    static const float zero[4 * DMAX];   /* the biases Falcon has not */
#define PB(name) (falcon ? zero : tdata(h, name))
    float kc[MAXP][DMAX], vc[MAXP][DMAX], x[DMAX], xb[DMAX], q[DMAX], o[DMAX], a[DMAX];
    float f[FF], tmp[DMAX];
    const float *wq, *wk, *wv, *bq, *bk, *bv;
    if (fused) {
        wq = tdata(h, "blk.0.attn_qkv.weight");
        wk = wq + D * D;
        wv = wq + 2 * D * D;
        bq = PB("blk.0.attn_qkv.bias");
        bk = bq + D;
        bv = bq + 2 * D;
    } else {
        wq = tdata(h, "blk.0.attn_q.weight");
        wk = tdata(h, "blk.0.attn_k.weight");
        wv = tdata(h, "blk.0.attn_v.weight");
        bq = tdata(h, "blk.0.attn_q.bias");
        bk = tdata(h, "blk.0.attn_k.bias");
        bv = tdata(h, "blk.0.attn_v.bias");
    }
    for (int pos = 0; pos < n_pos; pos++) {
        for (int i = 0; i < D; i++) x[i] = tdata(h, "token_embd.weight")[(pos + 1) * D + i];
        ref_layernorm(xb, x, tdata(h, "blk.0.attn_norm.weight"), tdata(h, "blk.0.attn_norm.bias"),
                      D);
        ref_matvec(q, xb, wq, D, D);
        ref_matvec(kc[pos], xb, wk, D, D);
        ref_matvec(vc[pos], xb, wv, D, D);
        for (int i = 0; i < D; i++) {
            q[i] += bq[i];
            kc[pos][i] += bk[i];
            vc[pos][i] += bv[i];
        }
        for (int hh = 0; hh < 2; hh++) {
            for (int v = 0; v < 2; v++) {
                float *r = (v ? kc[pos] : q) + hh * HD2;
                for (int i = 0; i < rot / 2; i++) {
                    float th = (float)pos / powf(10000.0f, (float)(2 * i) / (float)rot);
                    float c = cosf(th), sn = sinf(th), p0 = r[i], p1 = r[i + rot / 2];
                    r[i] = p0 * c - p1 * sn;
                    r[i + rot / 2] = p0 * sn + p1 * c;
                }
            }
        }
        for (int hh = 0; hh < 2; hh++) {
            float att[MAXP], mx = -1e30f, sum = 0.0f;
            for (int tt = 0; tt <= pos; tt++) {
                float sc = 0.0f;
                for (int i = 0; i < HD2; i++) sc += q[hh * HD2 + i] * kc[tt][hh * HD2 + i];
                att[tt] = sc / sqrtf((float)HD2);
                if (att[tt] > mx) mx = att[tt];
            }
            for (int tt = 0; tt <= pos; tt++) { att[tt] = expf(att[tt] - mx); sum += att[tt]; }
            for (int i = 0; i < HD2; i++) {
                float acc = 0.0f;
                for (int tt = 0; tt <= pos; tt++) acc += att[tt] / sum * vc[tt][hh * HD2 + i];
                o[hh * HD2 + i] = acc;
            }
        }
        ref_matvec(a, o, tdata(h, "blk.0.attn_output.weight"), D, D);
        ref_matvec(f, xb, tdata(h, "blk.0.ffn_up.weight"), D, FF);
        for (int i = 0; i < FF; i++) {
            float u = f[i] + PB("blk.0.ffn_up.bias")[i];
            f[i] = 0.5f * u * (1.0f + tanhf(0.7978845608f * u * (1.0f + 0.044715f * u * u)));
        }
        ref_matvec(tmp, f, tdata(h, "blk.0.ffn_down.weight"), FF, D);
        for (int i = 0; i < D; i++)
            x[i] += a[i] + PB("blk.0.attn_output.bias")[i] + tmp[i] +
                    PB("blk.0.ffn_down.bias")[i];
    }
    ref_layernorm(xb, x, tdata(h, "output_norm.weight"), tdata(h, "output_norm.bias"), D);
    for (int v = 0; v < V; v++) {
        float acc = PB("output.bias")[v];
        for (int i = 0; i < D; i++) acc += bf16_round(tdata(h, "output.weight")[v * D + i]) * xb[i];
        logits[v] = acc;
    }
#undef PB
}

/* Phi-2, separate and fused Q/K/V, and Falcon match the reference one
 * token at a time and batched (prefill rows). */
static void test_phi2_matches_reference(void) {
    for (int fused = 0; fused < 3; fused++) {
        const int NP = 3;
        GGUFHeader *h = build_phi2(fused);
        Loaded L;
        TernaryError le = load(h, &L);
        TEST_ASSERT(le == TN_OK && weights_gguf_last_unused_count() == 0,
                    "phi2 fixture loads, every tensor used");
        if (le != TN_OK) { unload(&L, h); continue; }
        TEST_ASSERT(L.cfg.layer_norm && L.cfg.parallel_ffn &&
                    L.cfg.rope_dim == (fused == 2 ? 0 : PROT2) &&
                    L.cfg.act_type == 2 && L.mc.has_qk_norm && !L.w.w3[0],
                    "LayerNorm, parallel gateless GELU FFN, partial rotary (not Falcon's)");
        float ref[V], maxr = 0.0f, d1 = 0.0f, d2 = 0.0f;
        ref_phi2(h, fused, NP, ref);
        for (int v = 0; v < V; v++) if (fabsf(ref[v]) > maxr) maxr = fabsf(ref[v]);
        RunState s;
        int ran = 0;
        if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK) {
            float *lg = NULL;
            for (int pos = 0; pos < NP; pos++)
                lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
            for (int v = 0; lg && v < V; v++) d1 = fmaxf(d1, fabsf(lg[v] - ref[v]));
            ran = lg != NULL;
            run_state_free_model(&s, &L.cfg, &L.mc);
        }
        char msg[128];
        const char *what = fused == 2 ? "falcon" : fused ? "phi2 fused QKV" : "phi2 separate QKV";
        snprintf(msg, sizeof(msg), "%s matches the reference (%.3g of %.3g)", what, (double)d1,
                 (double)maxr);
        TEST_ASSERT(ran && maxr > 0.0f && d1 <= 1e-4f * maxr + 1e-6f, msg);
        SpecBatchScratch sb;
        memset(&sb, 0, sizeof(sb));
        ran = 0;
        if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK &&
            spec_batch_scratch_alloc(&sb, &L.cfg, NP) == TN_OK) {
            int toks[3] = { 1, 2, 3 }, pos[3] = { 0, 1, 2 };
            RunState *st[3] = { &s, &s, &s };
            unsigned char want[3] = { 0, 0, 1 };
            float lg[V];
            ran = transformer_forward_multi_ex(toks, pos, st, NP, want, &L.cfg, &L.w, &sb, &L.mc,
                                               NULL, lg) == TN_OK;
            for (int v = 0; ran && v < V; v++) d2 = fmaxf(d2, fabsf(lg[v] - ref[v]));
            run_state_free_model(&s, &L.cfg, &L.mc);
        }
        spec_batch_scratch_free(&sb);
        snprintf(msg, sizeof(msg), "%s batched prefill matches the reference (%.3g)", what,
                 (double)d2);
        TEST_ASSERT(ran && d2 <= 1e-4f * maxr + 1e-6f, msg);
        unload(&L, h);
    }
    /* Falcon-RW: the Falcon fixture with one of its projection biases. */
    GGUFHeader *h = build_phi2(2);
    tensor_f32(h, "blk.0.ffn_up.bias", FF, 0);
    Loaded L;
    char why[512];
    TernaryError e = load_capture(h, &L, why, sizeof(why));
    TEST_ASSERT(e == TN_ERR_UNSUPPORTED && strstr(why, "Falcon-RW") != NULL,
                "falcon with projection biases (Falcon-RW) refused with the reason");
    unload(&L, h);
}


/* 1-layer starcoder2 fixture: dim D (8), 2 heads of 4, one KV head (GQA),
 * LayerNorm with biases on attn_norm, ffn_norm and output_norm, biases on
 * Q/K/V and the attention output, a gateless ffn_up/ffn_down with biases,
 * the head tied to the embedding. */
static GGUFHeader *build_starcoder2(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "starcoder2");
    meta_arch_u32(h, "embedding_length", D);
    meta_arch_u32(h, "block_count", 1);
    meta_arch_u32(h, "attention.head_count", H);
    meta_arch_u32(h, "attention.head_count_kv", KVH);
    meta_arch_u32(h, "feed_forward_length", FF);
    meta_f32(h, "attention.layer_norm_epsilon", 1e-5f);
    const int kw = KVH * (D / H);
    tensor_f32(h, "token_embd.weight", D, V);
    tensor_f32(h, "output_norm.weight", D, 0);
    tensor_f32(h, "output_norm.bias", D, 0);
    tensor_f32(h, "blk.0.attn_norm.weight", D, 0);
    tensor_f32(h, "blk.0.attn_norm.bias", D, 0);
    tensor_f32(h, "blk.0.attn_q.weight", D, D);
    tensor_f32(h, "blk.0.attn_k.weight", D, (uint64_t)kw);
    tensor_f32(h, "blk.0.attn_v.weight", D, (uint64_t)kw);
    tensor_f32(h, "blk.0.attn_q.bias", D, 0);
    tensor_f32(h, "blk.0.attn_k.bias", (uint64_t)kw, 0);
    tensor_f32(h, "blk.0.attn_v.bias", (uint64_t)kw, 0);
    tensor_f32(h, "blk.0.attn_output.weight", D, D);
    tensor_f32(h, "blk.0.attn_output.bias", D, 0);
    tensor_f32(h, "blk.0.ffn_norm.weight", D, 0);
    tensor_f32(h, "blk.0.ffn_norm.bias", D, 0);
    tensor_f32(h, "blk.0.ffn_up.weight", D, FF);
    tensor_f32(h, "blk.0.ffn_up.bias", FF, 0);
    tensor_f32(h, "blk.0.ffn_down.weight", FF, D);
    tensor_f32(h, "blk.0.ffn_down.bias", D, 0);
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        GGUFTensor *ts = &h->tensors[i];
        float *d = (float *)ts->data;
        float base = strstr(ts->name, "norm.weight") ? 1.0f : 0.0f;
        for (size_t k = 0; k < ts->size_bytes / sizeof(float); k++)
            d[k] = base + 0.3f * sinf(0.7f * (float)k + 1.3f * (float)i);
    }
    return h;
}

/* Scalar StarCoder2 forward written from llama.cpp's starcoder2.cpp:
 * LayerNorm, Q/K/V with biases, NEOX rotation of the whole head (base
 * 10000), GQA attention, output projection plus bias, residual; LayerNorm,
 * up plus bias, GELU, down plus bias, residual; final LayerNorm, the tied
 * head. Logits of the last of n_pos tokens 1, 2, ... */
static void ref_starcoder2(GGUFHeader *h, int n_pos, float *logits) {
    enum { MAXP = 8 };
    float kc[MAXP][DMAX], vc[MAXP][DMAX], x[DMAX], xb[DMAX], q[DMAX], o[DMAX], a[DMAX];
    float f[FF], tmp[DMAX];
    const int HD = D / H, kw = KVH * HD;
    for (int pos = 0; pos < n_pos; pos++) {
        for (int i = 0; i < D; i++) x[i] = tdata(h, "token_embd.weight")[(pos + 1) * D + i];
        ref_layernorm(xb, x, tdata(h, "blk.0.attn_norm.weight"), tdata(h, "blk.0.attn_norm.bias"),
                      D);
        ref_matvec(q, xb, tdata(h, "blk.0.attn_q.weight"), D, D);
        ref_matvec(kc[pos], xb, tdata(h, "blk.0.attn_k.weight"), D, kw);
        ref_matvec(vc[pos], xb, tdata(h, "blk.0.attn_v.weight"), D, kw);
        for (int i = 0; i < D; i++) q[i] += tdata(h, "blk.0.attn_q.bias")[i];
        for (int i = 0; i < kw; i++) {
            kc[pos][i] += tdata(h, "blk.0.attn_k.bias")[i];
            vc[pos][i] += tdata(h, "blk.0.attn_v.bias")[i];
        }
        for (int hh = 0; hh < H + KVH; hh++) {
            float *r = hh < H ? q + hh * HD : kc[pos] + (hh - H) * HD;
            for (int i = 0; i < HD / 2; i++) {
                float th = (float)pos / powf(10000.0f, (float)(2 * i) / (float)HD);
                float c = cosf(th), sn = sinf(th), p0 = r[i], p1 = r[i + HD / 2];
                r[i] = p0 * c - p1 * sn;
                r[i + HD / 2] = p0 * sn + p1 * c;
            }
        }
        for (int hh = 0; hh < H; hh++) {
            const int kh = hh / (H / KVH);
            const int t0 = g_ref_window > 0 && pos >= g_ref_window ? pos - g_ref_window + 1 : 0;
            float att[MAXP], mx = -1e30f, sum = 0.0f;
            for (int tt = t0; tt <= pos; tt++) {
                float sc = 0.0f;
                for (int i = 0; i < HD; i++) sc += q[hh * HD + i] * kc[tt][kh * HD + i];
                att[tt] = sc / sqrtf((float)HD);
                if (att[tt] > mx) mx = att[tt];
            }
            for (int tt = t0; tt <= pos; tt++) { att[tt] = expf(att[tt] - mx); sum += att[tt]; }
            for (int i = 0; i < HD; i++) {
                float acc = 0.0f;
                for (int tt = t0; tt <= pos; tt++) acc += att[tt] / sum * vc[tt][kh * HD + i];
                o[hh * HD + i] = acc;
            }
        }
        ref_matvec(a, o, tdata(h, "blk.0.attn_output.weight"), D, D);
        for (int i = 0; i < D; i++) x[i] += a[i] + tdata(h, "blk.0.attn_output.bias")[i];
        ref_layernorm(xb, x, tdata(h, "blk.0.ffn_norm.weight"), tdata(h, "blk.0.ffn_norm.bias"), D);
        ref_matvec(f, xb, tdata(h, "blk.0.ffn_up.weight"), D, FF);
        for (int i = 0; i < FF; i++) {
            float u = f[i] + tdata(h, "blk.0.ffn_up.bias")[i];
            f[i] = 0.5f * u * (1.0f + tanhf(0.7978845608f * u * (1.0f + 0.044715f * u * u)));
        }
        ref_matvec(tmp, f, tdata(h, "blk.0.ffn_down.weight"), FF, D);
        for (int i = 0; i < D; i++) x[i] += tmp[i] + tdata(h, "blk.0.ffn_down.bias")[i];
    }
    ref_layernorm(xb, x, tdata(h, "output_norm.weight"), tdata(h, "output_norm.bias"), D);
    for (int v = 0; v < V; v++) {
        float acc = 0.0f;
        for (int i = 0; i < D; i++)
            acc += bf16_round(tdata(h, "token_embd.weight")[v * D + i]) * xb[i];
        logits[v] = acc;
    }
}

/* StarCoder2 matches the reference one token at a time and batched; with
 * attention.sliding_window (win > 0, as every bigcode checkpoint's 4096),
 * each position attends to its last win, and over 5 positions full
 * attention differs from that. */
static void check_starcoder2(int win) {
    const int NP = win > 0 ? 5 : 3;
    GGUFHeader *h = build_starcoder2();
    if (win > 0) meta_arch_u32(h, "attention.sliding_window", (uint32_t)win);
    Loaded L;
    TernaryError le = load(h, &L);
    TEST_ASSERT(le == TN_OK && weights_gguf_last_unused_count() == 0,
                "starcoder2 fixture loads, every tensor used");
    if (le != TN_OK) { unload(&L, h); return; }
    TEST_ASSERT(L.cfg.layer_norm && !L.cfg.parallel_ffn && L.cfg.act_type == 2 && !L.w.w3[0] &&
                L.cfg.rope_layout == ROPE_LAYOUT_NEOX,
                "LayerNorm, sequential gateless GELU FFN, NEOX rotation");
    TEST_ASSERT(L.cfg.swa_window == win && (win == 0 || config_layer_is_swa(&L.cfg, 0)),
                "starcoder2 attention.sliding_window: every layer slides");
    float ref[V], maxr = 0.0f, d1 = INFINITY, d2 = INFINITY;
    g_ref_window = win;
    ref_starcoder2(h, NP, ref);
    g_ref_window = 0;
    if (win > 0) {
        float full[V], dfull = 0.0f;
        ref_starcoder2(h, NP, full);
        for (int v = 0; v < V; v++) {
            maxr = fmaxf(maxr, fabsf(ref[v]));
            dfull = fmaxf(dfull, fabsf(full[v] - ref[v]));
        }
        TEST_ASSERT(dfull > 1e-3f * maxr, "the window changes starcoder2's reference");
    }
    for (int v = 0; v < V; v++) if (fabsf(ref[v]) > maxr) maxr = fabsf(ref[v]);
    L.cfg.seq_len = 8;
    RunState s;
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK) {
        float *lg = NULL;
        for (int pos = 0; pos < NP; pos++)
            lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
        d1 = 0.0f;
        for (int v = 0; lg && v < V; v++) d1 = fmaxf(d1, fabsf(lg[v] - ref[v]));
        if (!lg) d1 = INFINITY;
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    char msg[128];
    snprintf(msg, sizeof(msg), "starcoder2 (window %d) matches the reference (%.3g of %.3g)", win,
             (double)d1, (double)maxr);
    TEST_ASSERT(maxr > 0.0f && d1 <= 1e-4f * maxr + 1e-6f, msg);
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK &&
        spec_batch_scratch_alloc(&sb, &L.cfg, NP) == TN_OK) {
        int toks[5] = { 1, 2, 3, 4, 5 }, pos[5] = { 0, 1, 2, 3, 4 };
        RunState *st[5] = { &s, &s, &s, &s, &s };
        unsigned char want[5] = { 0 };
        want[NP - 1] = 1;
        float lg[V];
        if (transformer_forward_multi_ex(toks, pos, st, NP, want, &L.cfg, &L.w, &sb, &L.mc, NULL,
                                         lg) == TN_OK) {
            d2 = 0.0f;
            for (int v = 0; v < V; v++) d2 = fmaxf(d2, fabsf(lg[v] - ref[v]));
        }
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    spec_batch_scratch_free(&sb);
    snprintf(msg, sizeof(msg), "starcoder2 (window %d) batched prefill matches the reference "
             "(%.3g)", win, (double)d2);
    TEST_ASSERT(d2 <= 1e-4f * maxr + 1e-6f, msg);
    unload(&L, h);
}

static void test_starcoder2_matches_reference(void) {
    check_starcoder2(0);
    check_starcoder2(2);
}


/* 1-layer olmo2 fixture: dim D (8), 2 heads of 4, one KV head; no
 * attn_norm or ffn_norm, attn_q_norm over all of Q [D] and attn_k_norm
 * over all of K [KV width], post_attention_norm and post_ffw_norm, SwiGLU,
 * an output.weight. */
static GGUFHeader *build_olmo2(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "olmo2");
    meta_arch_u32(h, "embedding_length", D);
    meta_arch_u32(h, "block_count", 1);
    meta_arch_u32(h, "attention.head_count", H);
    meta_arch_u32(h, "attention.head_count_kv", KVH);
    meta_arch_u32(h, "feed_forward_length", FF);
    const int kw = KVH * (D / H);
    tensor_f32(h, "token_embd.weight", D, V);
    tensor_f32(h, "output_norm.weight", D, 0);
    tensor_f32(h, "output.weight", D, V);
    tensor_f32(h, "blk.0.attn_q.weight", D, D);
    tensor_f32(h, "blk.0.attn_k.weight", D, (uint64_t)kw);
    tensor_f32(h, "blk.0.attn_v.weight", D, (uint64_t)kw);
    tensor_f32(h, "blk.0.attn_q_norm.weight", D, 0);
    tensor_f32(h, "blk.0.attn_k_norm.weight", (uint64_t)kw, 0);
    tensor_f32(h, "blk.0.attn_output.weight", D, D);
    tensor_f32(h, "blk.0.post_attention_norm.weight", D, 0);
    tensor_f32(h, "blk.0.ffn_gate.weight", D, FF);
    tensor_f32(h, "blk.0.ffn_up.weight", D, FF);
    tensor_f32(h, "blk.0.ffn_down.weight", FF, D);
    tensor_f32(h, "blk.0.post_ffw_norm.weight", D, 0);
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        GGUFTensor *ts = &h->tensors[i];
        float *d = (float *)ts->data;
        float base = strstr(ts->name, "norm") ? 1.0f : 0.0f;
        for (size_t k = 0; k < ts->size_bytes / sizeof(float); k++)
            d[k] = base + 0.3f * sinf(0.7f * (float)k + 1.3f * (float)i);
    }
    return h;
}

/* Scalar OLMo2 forward written from llama.cpp's olmo2.cpp: Q/K/V from x
 * (no pre-norm), RMSNorm of all of Q and all of K, NEOX rotation of the
 * whole head (base 10000), GQA attention, output projection, post-norm,
 * residual; SwiGLU from that residual stream, post-norm, residual; final
 * RMSNorm, output.weight. Logits of the last of n_pos tokens 1, 2, ... */
static void ref_olmo2(GGUFHeader *h, int n_pos, float *logits) {
    enum { MAXP = 8 };
    float kc[MAXP][DMAX], vc[MAXP][DMAX], x[DMAX], q[DMAX], o[DMAX], a[DMAX];
    float fa[FF], fb[FF], tmp[DMAX];
    const int HD = D / H, kw = KVH * HD;
    for (int pos = 0; pos < n_pos; pos++) {
        for (int i = 0; i < D; i++) x[i] = tdata(h, "token_embd.weight")[(pos + 1) * D + i];
        ref_matvec(q, x, tdata(h, "blk.0.attn_q.weight"), D, D);
        ref_matvec(kc[pos], x, tdata(h, "blk.0.attn_k.weight"), D, kw);
        ref_matvec(vc[pos], x, tdata(h, "blk.0.attn_v.weight"), D, kw);
        ref_rmsnorm(q, q, tdata(h, "blk.0.attn_q_norm.weight"), D);
        ref_rmsnorm(kc[pos], kc[pos], tdata(h, "blk.0.attn_k_norm.weight"), kw);
        for (int hh = 0; hh < H + KVH; hh++) {
            float *r = hh < H ? q + hh * HD : kc[pos] + (hh - H) * HD;
            for (int i = 0; i < HD / 2; i++) {
                float th = (float)pos / powf(10000.0f, (float)(2 * i) / (float)HD);
                float c = cosf(th), sn = sinf(th), p0 = r[i], p1 = r[i + HD / 2];
                r[i] = p0 * c - p1 * sn;
                r[i + HD / 2] = p0 * sn + p1 * c;
            }
        }
        for (int hh = 0; hh < H; hh++) {
            const int kh = hh / (H / KVH);
            float att[MAXP], mx = -1e30f, sum = 0.0f;
            for (int tt = 0; tt <= pos; tt++) {
                float sc = 0.0f;
                for (int i = 0; i < HD; i++) sc += q[hh * HD + i] * kc[tt][kh * HD + i];
                att[tt] = sc / sqrtf((float)HD);
                if (att[tt] > mx) mx = att[tt];
            }
            for (int tt = 0; tt <= pos; tt++) { att[tt] = expf(att[tt] - mx); sum += att[tt]; }
            for (int i = 0; i < HD; i++) {
                float acc = 0.0f;
                for (int tt = 0; tt <= pos; tt++) acc += att[tt] / sum * vc[tt][kh * HD + i];
                o[hh * HD + i] = acc;
            }
        }
        ref_matvec(a, o, tdata(h, "blk.0.attn_output.weight"), D, D);
        ref_rmsnorm(a, a, tdata(h, "blk.0.post_attention_norm.weight"), D);
        for (int i = 0; i < D; i++) x[i] += a[i];
        ref_matvec(fa, x, tdata(h, "blk.0.ffn_gate.weight"), D, FF);
        ref_matvec(fb, x, tdata(h, "blk.0.ffn_up.weight"), D, FF);
        for (int i = 0; i < FF; i++) fa[i] = fa[i] / (1.0f + expf(-fa[i])) * fb[i];
        ref_matvec(tmp, fa, tdata(h, "blk.0.ffn_down.weight"), FF, D);
        ref_rmsnorm(tmp, tmp, tdata(h, "blk.0.post_ffw_norm.weight"), D);
        for (int i = 0; i < D; i++) x[i] += tmp[i];
    }
    ref_rmsnorm(x, x, tdata(h, "output_norm.weight"), D);
    for (int v = 0; v < V; v++) {
        float acc = 0.0f;
        for (int i = 0; i < D; i++) acc += bf16_round(tdata(h, "output.weight")[v * D + i]) * x[i];
        logits[v] = acc;
    }
}

/* OLMo2 matches the reference one token at a time and batched; a file
 * with OLMo 3's sliding window is refused. */
static void test_olmo2_matches_reference(void) {
    const int NP = 3;
    GGUFHeader *h = build_olmo2();
    Loaded L;
    TernaryError le = load(h, &L);
    TEST_ASSERT(le == TN_OK && weights_gguf_last_unused_count() == 0,
                "olmo2 fixture loads, every tensor used");
    if (le != TN_OK) { unload(&L, h); return; }
    TEST_ASSERT(L.cfg.qk_norm_full && !L.w.rms_att_weight[0] && !L.w.rms_ffn_weight[0] &&
                L.cfg.rope_layout == ROPE_LAYOUT_NEOX,
                "no pre-norms, QK-norm over all heads, NEOX rotation");
    float ref[V], maxr = 0.0f, d1 = INFINITY, d2 = INFINITY;
    ref_olmo2(h, NP, ref);
    for (int v = 0; v < V; v++) if (fabsf(ref[v]) > maxr) maxr = fabsf(ref[v]);
    L.cfg.seq_len = 8;
    RunState s;
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK) {
        float *lg = NULL;
        for (int pos = 0; pos < NP; pos++)
            lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
        d1 = 0.0f;
        for (int v = 0; lg && v < V; v++) d1 = fmaxf(d1, fabsf(lg[v] - ref[v]));
        if (!lg) d1 = INFINITY;
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    char msg[128];
    snprintf(msg, sizeof(msg), "olmo2 matches the reference (%.3g of %.3g)", (double)d1,
             (double)maxr);
    TEST_ASSERT(maxr > 0.0f && d1 <= 1e-4f * maxr + 1e-6f, msg);
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK &&
        spec_batch_scratch_alloc(&sb, &L.cfg, NP) == TN_OK) {
        int toks[3] = { 1, 2, 3 }, pos[3] = { 0, 1, 2 };
        RunState *st[3] = { &s, &s, &s };
        unsigned char want[3] = { 0, 0, 1 };
        float lg[V];
        if (transformer_forward_multi_ex(toks, pos, st, NP, want, &L.cfg, &L.w, &sb, &L.mc, NULL,
                                         lg) == TN_OK) {
            d2 = 0.0f;
            for (int v = 0; v < V; v++) d2 = fmaxf(d2, fabsf(lg[v] - ref[v]));
        }
        run_state_free_model(&s, &L.cfg, &L.mc);
    }
    spec_batch_scratch_free(&sb);
    snprintf(msg, sizeof(msg), "olmo2 batched prefill matches the reference (%.3g)", (double)d2);
    TEST_ASSERT(d2 <= 1e-4f * maxr + 1e-6f, msg);
    unload(&L, h);
    h = build_olmo2();
    meta_arch_u32(h, "attention.sliding_window", 4096);
    Config cfg;
    TEST_ASSERT(config_from_gguf(&cfg, h) == TN_ERR_UNSUPPORTED,
                "olmo2 with a sliding window (OLMo 3) is refused");
    free_bufs();
    free(h);
}


/* A command-r (layers 1) or cohere2 (layers 2, sliding_window_pattern 2:
 * layer 0 windowed over 2 positions with RoPE, layer 1 full and without
 * RoPE) fixture: dim D (8), 2 heads of 4, one KV head; LayerNorm without a
 * bias, a parallel SwiGLU FFN, the tied head, logit_scale 0.25. */
static GGUFHeader *build_cohere(int c2) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), c2 ? "cohere2" : "command-r");
    const int nl = c2 ? 2 : 1, kw = KVH * (D / H);
    meta_arch_u32(h, "embedding_length", D);
    meta_arch_u32(h, "block_count", (uint32_t)nl);
    meta_arch_u32(h, "attention.head_count", H);
    meta_arch_u32(h, "attention.head_count_kv", KVH);
    meta_arch_u32(h, "feed_forward_length", FF);
    meta_f32(h, "attention.layer_norm_epsilon", 1e-5f);
    meta_f32(h, "logit_scale", 0.25f);
    if (c2) {
        meta_arch_u32(h, "attention.sliding_window", 2);
        meta_arch_u32(h, "attention.sliding_window_pattern", 2);
    }
    tensor_f32(h, "token_embd.weight", D, V);
    tensor_f32(h, "output_norm.weight", D, 0);
    char n[64];
    for (int l = 0; l < nl; l++) {
#define CT(sfx, a, b) (snprintf(n, sizeof(n), "blk.%d." sfx, l), tensor_f32(h, n, (a), (b)))
        CT("attn_norm.weight", D, 0);
        CT("attn_q.weight", D, D);
        CT("attn_k.weight", D, (uint64_t)kw);
        CT("attn_v.weight", D, (uint64_t)kw);
        CT("attn_output.weight", D, D);
        CT("ffn_gate.weight", D, FF);
        CT("ffn_up.weight", D, FF);
        CT("ffn_down.weight", FF, D);
#undef CT
    }
    for (uint64_t i = 0; i < h->n_tensors; i++) {
        GGUFTensor *ts = &h->tensors[i];
        float *d = (float *)ts->data;
        const int qk = strstr(ts->name, "attn_q.") || strstr(ts->name, "attn_k.");
        float base = strstr(ts->name, "norm") ? 1.0f : 0.0f, amp = qk ? 3.0f : 0.3f;
        for (size_t k = 0; k < ts->size_bytes / sizeof(float); k++)
            d[k] = base + amp * sinf(0.7f * (float)k + 1.3f * (float)i);
    }
    return h;
}

/* Scalar Command-R / Cohere2 forward written from llama.cpp's command-r.cpp
 * and cohere2.cpp: per layer LayerNorm (no bias), Q/K/V, NORM rotation of
 * the whole head on the RoPE layers, attention over the window on the
 * windowed ones, output projection; SwiGLU of the same normed input; both
 * outputs added to the residual; final LayerNorm, the tied head, times
 * logit_scale. Logits of the last of n_pos tokens 1, 2, ... */
static void ref_cohere(GGUFHeader *h, int c2, int n_pos, float *logits) {
    enum { MAXP = 8, ML = 2 };
    static float kc[ML][MAXP][DMAX], vc[ML][MAXP][DMAX];
    float x[DMAX], xb[DMAX], q[DMAX], o[DMAX], a[DMAX], fa[FF], fb[FF], tmp[DMAX];
    static const float zero[DMAX];
    const int nl = c2 ? 2 : 1, HD = D / H, kw = KVH * HD;
    char n[64];
#define CW(l, sfx) (snprintf(n, sizeof(n), "blk.%d." sfx, (l)), tdata(h, n))
    for (int pos = 0; pos < n_pos; pos++) {
        for (int i = 0; i < D; i++) x[i] = tdata(h, "token_embd.weight")[(pos + 1) * D + i];
        for (int l = 0; l < nl; l++) {
            const int swa = c2 && l == 0, rope = !c2 || l == 0;
            ref_layernorm(xb, x, CW(l, "attn_norm.weight"), zero, D);
            ref_matvec(q, xb, CW(l, "attn_q.weight"), D, D);
            ref_matvec(kc[l][pos], xb, CW(l, "attn_k.weight"), D, kw);
            ref_matvec(vc[l][pos], xb, CW(l, "attn_v.weight"), D, kw);
            for (int hh = 0; rope && hh < H + KVH; hh++) {
                float *r = hh < H ? q + hh * HD : kc[l][pos] + (hh - H) * HD;
                for (int i = 0; i < HD / 2; i++) {
                    float th = (float)pos / powf(10000.0f, (float)(2 * i) / (float)HD);
                    float c = cosf(th), sn = sinf(th), p0 = r[2 * i], p1 = r[2 * i + 1];
                    r[2 * i] = p0 * c - p1 * sn;
                    r[2 * i + 1] = p0 * sn + p1 * c;
                }
            }
            const int t0 = swa && pos >= 2 ? pos - 1 : 0;
            for (int hh = 0; hh < H; hh++) {
                const int kh = hh / (H / KVH);
                float att[MAXP], mx = -1e30f, sum = 0.0f;
                for (int tt = t0; tt <= pos; tt++) {
                    float sc = 0.0f;
                    for (int i = 0; i < HD; i++) sc += q[hh * HD + i] * kc[l][tt][kh * HD + i];
                    att[tt] = sc / sqrtf((float)HD);
                    if (att[tt] > mx) mx = att[tt];
                }
                for (int tt = t0; tt <= pos; tt++) { att[tt] = expf(att[tt] - mx); sum += att[tt]; }
                for (int i = 0; i < HD; i++) {
                    float acc = 0.0f;
                    for (int tt = t0; tt <= pos; tt++)
                        acc += att[tt] / sum * vc[l][tt][kh * HD + i];
                    o[hh * HD + i] = acc;
                }
            }
            ref_matvec(a, o, CW(l, "attn_output.weight"), D, D);
            ref_matvec(fa, xb, CW(l, "ffn_gate.weight"), D, FF);
            ref_matvec(fb, xb, CW(l, "ffn_up.weight"), D, FF);
            for (int i = 0; i < FF; i++) fa[i] = fa[i] / (1.0f + expf(-fa[i])) * fb[i];
            ref_matvec(tmp, fa, CW(l, "ffn_down.weight"), FF, D);
            for (int i = 0; i < D; i++) x[i] += a[i] + tmp[i];
        }
    }
#undef CW
    ref_layernorm(xb, x, tdata(h, "output_norm.weight"), zero, D);
    for (int v = 0; v < V; v++) {
        float acc = 0.0f;
        for (int i = 0; i < D; i++)
            acc += bf16_round(tdata(h, "token_embd.weight")[v * D + i]) * xb[i];
        logits[v] = 0.25f * acc;
    }
}

/* Command-R and Cohere2 match the reference one token at a time and
 * batched; Cohere2's second layer has no RoPE and its first a window. */
static void test_cohere_matches_reference(void) {
    for (int c2 = 0; c2 < 2; c2++) {
        const int NP = 4;
        GGUFHeader *h = build_cohere(c2);
        Loaded L;
        TernaryError le = load(h, &L);
        TEST_ASSERT(le == TN_OK && weights_gguf_last_unused_count() == 0,
                    c2 ? "cohere2 fixture loads, every tensor used"
                       : "command-r fixture loads, every tensor used");
        if (le != TN_OK) { unload(&L, h); continue; }
        TEST_ASSERT(L.cfg.layer_norm && L.cfg.parallel_ffn && L.cfg.logit_scale == 0.25f &&
                    (!c2 || (config_layer_is_swa(&L.cfg, 0) && !config_layer_is_swa(&L.cfg, 1) &&
                             !config_layer_is_nope(&L.cfg, 0) && config_layer_is_nope(&L.cfg, 1))),
                    "LayerNorm, parallel SwiGLU, logit scale; cohere2: window and RoPE on layer 0");
        float ref[V], maxr = 0.0f, d1 = INFINITY, d2 = INFINITY;
        ref_cohere(h, c2, NP, ref);
        for (int v = 0; v < V; v++) if (fabsf(ref[v]) > maxr) maxr = fabsf(ref[v]);
        L.cfg.seq_len = 8;
        RunState s;
        if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK) {
            float *lg = NULL;
            for (int pos = 0; pos < NP; pos++)
                lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
            d1 = 0.0f;
            for (int v = 0; lg && v < V; v++) d1 = fmaxf(d1, fabsf(lg[v] - ref[v]));
            if (!lg) d1 = INFINITY;
            run_state_free_model(&s, &L.cfg, &L.mc);
        }
        char msg[128];
        snprintf(msg, sizeof(msg), "%s matches the reference (%.3g of %.3g)", h->arch, (double)d1,
                 (double)maxr);
        TEST_ASSERT(maxr > 0.0f && d1 <= 1e-4f * maxr + 1e-6f, msg);
        SpecBatchScratch sb;
        memset(&sb, 0, sizeof(sb));
        if (run_state_alloc_model(&s, &L.cfg, &L.mc, 8) == TN_OK &&
            spec_batch_scratch_alloc(&sb, &L.cfg, NP) == TN_OK) {
            int toks[4] = { 1, 2, 3, 4 }, pos[4] = { 0, 1, 2, 3 };
            RunState *st[4] = { &s, &s, &s, &s };
            unsigned char want[4] = { 0, 0, 0, 1 };
            float lg[V];
            if (transformer_forward_multi_ex(toks, pos, st, NP, want, &L.cfg, &L.w, &sb, &L.mc,
                                             NULL, lg) == TN_OK) {
                d2 = 0.0f;
                for (int v = 0; v < V; v++) d2 = fmaxf(d2, fabsf(lg[v] - ref[v]));
            }
            run_state_free_model(&s, &L.cfg, &L.mc);
        }
        spec_batch_scratch_free(&sb);
        snprintf(msg, sizeof(msg), "%s batched prefill matches the reference (%.3g)", h->arch,
                 (double)d2);
        TEST_ASSERT(d2 <= 1e-4f * maxr + 1e-6f, msg);
        unload(&L, h);
    }
}


/* ── BERT encoder ─────────────────────────────────────────────────────── */

#include "transformer/encoder.h"
#include "transformer/embed.h"

static void tensor_f32_fill(GGUFHeader *h, const char *name, uint64_t ne0, uint64_t ne1, float bias, int salt) {
    tensor_f32(h, name, ne0, ne1);
    GGUFTensor *ts = &h->tensors[h->n_tensors - 1];
    float *d = (float *)ts->data;
    for (uint64_t k = 0; k < ne0 * (ne1 ? ne1 : 1); k++) d[k] = bias + 0.3f * sinf(0.7f * (float)k + 1.1f * (float)salt);
}

/* 1-layer bert, dim 8, 2 heads, ffn 16, vocab 6, 8 positions; nomic: RoPE,
 * fused QKV and SwiGLU instead of position rows and GELU. */
static GGUFHeader *build_bert(int nomic) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "%s", nomic ? "nomic-bert" : "bert");
    meta_arch_u32(h, "embedding_length", D);
    meta_arch_u32(h, "block_count", 1);
    meta_arch_u32(h, "attention.head_count", H);
    meta_arch_u32(h, "feed_forward_length", FF);
    meta_arch_u32(h, "pooling_type", nomic ? ENC_POOL_MEAN : ENC_POOL_CLS);
    int s = 0;
    tensor_f32_fill(h, "token_embd.weight", D, V, 0.0f, s++);
    tensor_f32_fill(h, "token_types.weight", D, 2, 0.0f, s++);
    if (!nomic) tensor_f32_fill(h, "position_embd.weight", D, 8, 0.0f, s++);
    tensor_f32_fill(h, "token_embd_norm.weight", D, 0, 1.0f, s++);
    tensor_f32_fill(h, "token_embd_norm.bias", D, 0, 0.0f, s++);
    if (nomic) {
        tensor_f32_fill(h, "blk.0.attn_qkv.weight", D, 3 * D, 0.0f, s++);
        tensor_f32_fill(h, "blk.0.ffn_gate.weight", D, FF, 0.0f, s++);
    } else {
        const char *n[] = { "attn_q", "attn_k", "attn_v" };
        char b[64];
        for (int i = 0; i < 3; i++) {
            snprintf(b, sizeof(b), "blk.0.%s.weight", n[i]); tensor_f32_fill(h, b, D, D, 0.0f, s++);
            snprintf(b, sizeof(b), "blk.0.%s.bias", n[i]);   tensor_f32_fill(h, b, D, 0, 0.0f, s++);
        }
        tensor_f32_fill(h, "blk.0.attn_output.bias", D, 0, 0.0f, s++);
        tensor_f32_fill(h, "blk.0.ffn_up.bias", FF, 0, 0.0f, s++);
        tensor_f32_fill(h, "blk.0.ffn_down.bias", D, 0, 0.0f, s++);
    }
    tensor_f32_fill(h, "blk.0.attn_output.weight", D, D, 0.0f, s++);
    tensor_f32_fill(h, "blk.0.ffn_up.weight", D, FF, 0.0f, s++);
    tensor_f32_fill(h, "blk.0.ffn_down.weight", FF, D, 0.0f, s++);
    tensor_f32_fill(h, "blk.0.attn_output_norm.weight", D, 0, 1.0f, s++);
    tensor_f32_fill(h, "blk.0.attn_output_norm.bias", D, 0, 0.0f, s++);
    tensor_f32_fill(h, "blk.0.layer_output_norm.weight", D, 0, 1.0f, s++);
    tensor_f32_fill(h, "blk.0.layer_output_norm.bias", D, 0, 0.0f, s++);
    return h;
}

static void ref_ln(float *x, const float *w, const float *b, int n) {
    float m = 0, v = 0;
    for (int i = 0; i < n; i++) m += x[i];
    m /= n;
    for (int i = 0; i < n; i++) v += (x[i] - m) * (x[i] - m);
    v /= n;
    for (int i = 0; i < n; i++) x[i] = (x[i] - m) / sqrtf(v + 1e-12f) * w[i] + b[i];
}

static void ref_lin(float *o, const float *x, GGUFHeader *h, const char *w, const char *b, int n, int d, int row0) {
    ref_matvec(o, x, tdata(h, w) + (size_t)row0 * n, n, d);
    if (b && find_mut(h, b)) for (int i = 0; i < d; i++) o[i] += tdata(h, b)[i];
}

/* Scalar llama.cpp bert.cpp graph for tokens 1..n, pooled and L2-normed. */
static void ref_bert(GGUFHeader *h, int nomic, int n, float *out) {
    enum { MAXN = 6 };
    float x[MAXN][DMAX], q[MAXN][DMAX], k[MAXN][DMAX], v[MAXN][DMAX], o[MAXN][DMAX], t[DMAX], fu[FF], fg[FF];
    const int hd = D / H;
    for (int p = 0; p < n; p++) {
        for (int i = 0; i < D; i++)
            x[p][i] = tdata(h, "token_embd.weight")[(p + 1) * D + i] + tdata(h, "token_types.weight")[i] +
                      (nomic ? 0.0f : tdata(h, "position_embd.weight")[p * D + i]);
        ref_ln(x[p], tdata(h, "token_embd_norm.weight"), tdata(h, "token_embd_norm.bias"), D);
    }
    for (int p = 0; p < n; p++) {
        if (nomic) {
            ref_lin(q[p], x[p], h, "blk.0.attn_qkv.weight", NULL, D, D, 0);
            ref_lin(k[p], x[p], h, "blk.0.attn_qkv.weight", NULL, D, D, D);
            ref_lin(v[p], x[p], h, "blk.0.attn_qkv.weight", NULL, D, D, 2 * D);
            for (int hh = 0; hh < H; hh++) { ref_rope_neox(q[p] + hh * hd, hd, p, 10000.0f); ref_rope_neox(k[p] + hh * hd, hd, p, 10000.0f); }
        } else {
            ref_lin(q[p], x[p], h, "blk.0.attn_q.weight", "blk.0.attn_q.bias", D, D, 0);
            ref_lin(k[p], x[p], h, "blk.0.attn_k.weight", "blk.0.attn_k.bias", D, D, 0);
            ref_lin(v[p], x[p], h, "blk.0.attn_v.weight", "blk.0.attn_v.bias", D, D, 0);
        }
    }
    for (int p = 0; p < n; p++)
        for (int hh = 0; hh < H; hh++) {
            float a[MAXN], mx = -1e30f, sum = 0;
            for (int j = 0; j < n; j++) {
                float sc = 0;
                for (int i = 0; i < hd; i++) sc += q[p][hh * hd + i] * k[j][hh * hd + i];
                a[j] = sc / sqrtf((float)hd);
                if (a[j] > mx) mx = a[j];
            }
            for (int j = 0; j < n; j++) { a[j] = expf(a[j] - mx); sum += a[j]; }
            for (int i = 0; i < hd; i++) {
                float acc = 0;
                for (int j = 0; j < n; j++) acc += a[j] / sum * v[j][hh * hd + i];
                o[p][hh * hd + i] = acc;
            }
        }
    for (int p = 0; p < n; p++) {
        ref_lin(t, o[p], h, "blk.0.attn_output.weight", "blk.0.attn_output.bias", D, D, 0);
        for (int i = 0; i < D; i++) x[p][i] += t[i];
        ref_ln(x[p], tdata(h, "blk.0.attn_output_norm.weight"), tdata(h, "blk.0.attn_output_norm.bias"), D);
        ref_lin(fu, x[p], h, "blk.0.ffn_up.weight", "blk.0.ffn_up.bias", D, FF, 0);
        if (nomic) {
            ref_lin(fg, x[p], h, "blk.0.ffn_gate.weight", NULL, D, FF, 0);
            for (int i = 0; i < FF; i++) fu[i] *= fg[i] / (1.0f + expf(-fg[i]));
        } else {
            for (int i = 0; i < FF; i++) fu[i] = ref_gelu(fu[i]);
        }
        ref_lin(t, fu, h, "blk.0.ffn_down.weight", "blk.0.ffn_down.bias", FF, D, 0);
        for (int i = 0; i < D; i++) x[p][i] += t[i];
        ref_ln(x[p], tdata(h, "blk.0.layer_output_norm.weight"), tdata(h, "blk.0.layer_output_norm.bias"), D);
    }
    float ss = 0;
    for (int i = 0; i < D; i++) {
        float acc = 0;
        if (nomic) { for (int p = 0; p < n; p++) acc += x[p][i]; acc /= n; } else acc = x[0][i];
        out[i] = acc;
        ss += acc * acc;
    }
    for (int i = 0; i < D; i++) out[i] /= sqrtf(ss);
}

static void test_bert_encoder_matches_reference(void) {
    for (int nomic = 0; nomic < 2; nomic++) {
        GGUFHeader *h = build_bert(nomic);
        Loaded L;
        TernaryError le = load(h, &L);
        TEST_ASSERT(le == TN_OK && weights_gguf_last_unused_count() == 0 && L.cfg.is_encoder &&
                    embed_supported(&L.cfg, &L.w), nomic ? "nomic-bert fixture loads" : "bert fixture loads");
        if (le != TN_OK) { unload(&L, h); continue; }
        const int ids[5] = { 1, 2, 3, 4, 5 };
        float ref[8], got[8], d = 0.0f;
        ref_bert(h, nomic, 5, ref);
        TEST_ASSERT(embed_ids(&L.cfg, &L.w, &L.mc, NULL, ids, 5, got, NULL, NULL, NULL) == TN_OK, "encoder runs");
        for (int i = 0; i < D; i++) d = fmaxf(d, fabsf(got[i] - ref[i]));
        char msg[160];
        snprintf(msg, sizeof(msg), "%s embedding matches the reference (%.3g)", h->arch, (double)d);
        TEST_ASSERT(d < 1e-4f, msg);
        unload(&L, h);
    }
}

/* ── ModernBERT, its rank head and the laya decision head ───────────── */

#define MB_L    3      /* layers: 0 global, 1-2 windowed (pattern 3), or 2 + 1 decision block */
#define MB_WIN  2      /* sliding_window: a position sees +-1 */
#define MB_N    6      /* tokens */
#define MB_NMAX 72     /* tokens of the wide-head check: past one 64-key tile */

static void meta_str_set(GGUFHeader *h, const char *key, const char *v) {
    GGUFMeta *m = &h->meta[h->n_meta++];
    memset(m, 0, sizeof(*m));
    snprintf(m->key, sizeof(m->key), "%s", key);
    m->val_type = GGUF_VAL_STRING;
    m->val.string.str = (char *)v;
    m->val.string.len = strlen(v);
}

/* modern-bert, dim D, H heads, ffn FF, vocab V. decision: block MB_L-1
 * is a decision block (with biases, a 4*D ReLU FFN), plus token_types (3
 * rows) and the scorer; otherwise a rank head (cls, cls.norm, cls.output). */
static GGUFHeader *build_modern(int decision) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "modern-bert");
    meta_arch_u32(h, "embedding_length", D);
    meta_arch_u32(h, "block_count", MB_L);
    meta_arch_u32(h, "attention.head_count", H);
    if (decision) {
        /* As the converter writes a decision model: per layer, the head's 4 x dim last. */
        const int32_t ffl[MB_L] = { FF, FF, 4 * D };
        meta_arch_i32_array(h, "feed_forward_length", ffl, MB_L);
    } else {
        meta_arch_u32(h, "feed_forward_length", FF);
    }
    meta_arch_u32(h, "pooling_type", ENC_POOL_MEAN);
    meta_arch_u32(h, "attention.sliding_window", MB_WIN);
    meta_arch_u32(h, "attention.sliding_window_pattern", 3);
    meta_f32(h, "rope.freq_base", 160000.0f);
    meta_f32(h, "rope.freq_base_swa", 10000.0f);
    meta_f32(h, "attention.layer_norm_epsilon", 1e-5f);
    if (decision) {
        meta_arch_u32(h, "decision.block_count", 1);
        meta_arch_u32(h, "decision.max_head_tokens", 64);
        meta_u32(h, "tokenizer.ggml.mask_token_id", 4);
        meta_u32(h, "tokenizer.ggml.seperator_token_id", 5);
        meta_str_set(h, "modern-bert.decision.type", "laya");
        meta_str_set(h, "tokenizer.chat_template.systemone", "{{ state }}");
    }
    int s = 0;
    char b[64];
    tensor_f32_fill(h, "token_embd.weight", D, V, 0.0f, s++);
    tensor_f32_fill(h, "token_embd_norm.weight", D, 0, 1.0f, s++);
    tensor_f32_fill(h, "output_norm.weight", D, 0, 1.0f, s++);
    const int n_enc = decision ? MB_L - 1 : MB_L;
    for (int l = 0; l < n_enc; l++) {
        if (l) { snprintf(b, sizeof(b), "blk.%d.attn_norm.weight", l); tensor_f32_fill(h, b, D, 0, 1.0f, s++); }
        snprintf(b, sizeof(b), "blk.%d.attn_qkv.weight", l);    tensor_f32_fill(h, b, D, 3 * D, 0.0f, s++);
        snprintf(b, sizeof(b), "blk.%d.attn_output.weight", l); tensor_f32_fill(h, b, D, D, 0.0f, s++);
        snprintf(b, sizeof(b), "blk.%d.ffn_norm.weight", l);    tensor_f32_fill(h, b, D, 0, 1.0f, s++);
        snprintf(b, sizeof(b), "blk.%d.ffn_up.weight", l);      tensor_f32_fill(h, b, D, 2 * FF, 0.0f, s++);
        snprintf(b, sizeof(b), "blk.%d.ffn_down.weight", l);    tensor_f32_fill(h, b, FF, D, 0.0f, s++);
    }
    if (decision) {
        const int l = MB_L - 1;
        const char *nm[][3] = { { "attn_norm", "1", "0" }, { "ffn_norm", "1", "0" } };
        for (int i = 0; i < 2; i++) {
            snprintf(b, sizeof(b), "blk.%d.%s.weight", l, nm[i][0]); tensor_f32_fill(h, b, D, 0, 1.0f, s++);
            snprintf(b, sizeof(b), "blk.%d.%s.bias", l, nm[i][0]);   tensor_f32_fill(h, b, D, 0, 0.0f, s++);
        }
        struct { const char *n; int rows, cols; } P[] = {
            { "attn_qkv", 3 * D, D }, { "attn_output", D, D }, { "ffn_up", 4 * D, D }, { "ffn_down", D, 4 * D } };
        for (int i = 0; i < 4; i++) {
            snprintf(b, sizeof(b), "blk.%d.%s.weight", l, P[i].n); tensor_f32_fill(h, b, P[i].cols, P[i].rows, 0.0f, s++);
            snprintf(b, sizeof(b), "blk.%d.%s.bias", l, P[i].n);   tensor_f32_fill(h, b, P[i].rows, 0, 0.0f, s++);
        }
        tensor_f32_fill(h, "token_types.weight", D, 3, 0.0f, s++);
        tensor_f32_fill(h, "cls.norm.weight", D, 0, 1.0f, s++);
        tensor_f32_fill(h, "cls.norm.bias", D, 0, 0.0f, s++);
        tensor_f32_fill(h, "cls.bias", D, 0, 0.0f, s++);
        tensor_f32_fill(h, "cls.output.bias", 1, 0, 0.0f, s++);
    } else {
        tensor_f32_fill(h, "cls.norm.weight", D, 0, 1.0f, s++);
        tensor_f32_fill(h, "cls.output.bias", 1, 0, 0.0f, s++);
    }
    tensor_f32_fill(h, "cls.weight", D, D, 0.0f, s++);
    tensor_f32_fill(h, "cls.output.weight", D, 1, 0.0f, s++);
    return h;
}

static void mb_ln(float *x, const float *w, const float *b, int n) {
    float m = 0, v = 0;
    for (int i = 0; i < n; i++) m += x[i];
    m /= n;
    for (int i = 0; i < n; i++) v += (x[i] - m) * (x[i] - m);
    v /= n;
    for (int i = 0; i < n; i++) x[i] = (x[i] - m) / sqrtf(v + 1e-5f) * (w ? w[i] : 1.0f) + (b ? b[i] : 0.0f);
}

static const float *tdata_opt(GGUFHeader *h, const char *name) {
    GGUFTensor *t = find_mut(h, name);
    return t ? (const float *)t->data : NULL;
}

static float mb_gelu_erf(float v) { return 0.5f * v * (1.0f + erff(v / sqrtf(2.0f))); }

/* One pre-norm block l of llama.cpp modern-bert.cpp on x[n][D] (n <=
 * MB_NMAX): the encoder's (RoPE with the layer's base, window on l % 3 !=
 * 0, GeGLU) or the decision head's (biases, no RoPE, full attention,
 * ReLU). Its rows are static: MB_NMAX x DMAX floats each, too many for a
 * test thread's stack on every platform. */
static void ref_mb_block(GGUFHeader *h, int l, int dec, int n, float x[][DMAX]) {
    static float t[MB_NMAX][DMAX], q[MB_NMAX][DMAX], k[MB_NMAX][DMAX], v[MB_NMAX][DMAX],
        o[MB_NMAX][DMAX];
    float y[DMAX];
    const int hd = D / H, ff = dec ? 4 * D : FF, swa = !dec && l % 3 != 0;
    char nw[64], nb[64];
    float up[4 * DMAX];
    for (int p = 0; p < n; p++) {
        memcpy(t[p], x[p], sizeof(t[p]));
        snprintf(nw, sizeof(nw), "blk.%d.attn_norm.weight", l);
        snprintf(nb, sizeof(nb), "blk.%d.attn_norm.bias", l);
        if (tdata_opt(h, nw)) mb_ln(t[p], tdata(h, nw), tdata_opt(h, nb), D);
        snprintf(nw, sizeof(nw), "blk.%d.attn_qkv.weight", l);
        snprintf(nb, sizeof(nb), "blk.%d.attn_qkv.bias", l);
        ref_matvec(q[p], t[p], tdata(h, nw), D, D);
        ref_matvec(k[p], t[p], tdata(h, nw) + D * D, D, D);
        ref_matvec(v[p], t[p], tdata(h, nw) + 2 * D * D, D, D);
        for (int i = 0; dec && i < D; i++) {
            q[p][i] += tdata(h, nb)[i]; k[p][i] += tdata(h, nb)[D + i]; v[p][i] += tdata(h, nb)[2 * D + i];
        }
        for (int hh = 0; !dec && hh < H; hh++) {
            const float th = swa ? 10000.0f : 160000.0f;
            ref_rope_neox(q[p] + hh * hd, hd, p, th);
            ref_rope_neox(k[p] + hh * hd, hd, p, th);
        }
    }
    for (int p = 0; p < n; p++)
        for (int hh = 0; hh < H; hh++) {
            float a[MB_NMAX], mx = -1e30f, sum = 0;
            for (int j = 0; j < n; j++) {
                float sc = 0;
                for (int i = 0; i < hd; i++) sc += q[p][hh * hd + i] * k[j][hh * hd + i];
                a[j] = (swa && (j - p > MB_WIN / 2 || p - j > MB_WIN / 2)) ? -INFINITY : sc / sqrtf((float)hd);
                if (a[j] > mx) mx = a[j];
            }
            for (int j = 0; j < n; j++) { a[j] = expf(a[j] - mx); sum += a[j]; }
            for (int i = 0; i < hd; i++) {
                float acc = 0;
                for (int j = 0; j < n; j++) acc += a[j] / sum * v[j][hh * hd + i];
                o[p][hh * hd + i] = acc;
            }
        }
    for (int p = 0; p < n; p++) {
        snprintf(nw, sizeof(nw), "blk.%d.attn_output.weight", l);
        snprintf(nb, sizeof(nb), "blk.%d.attn_output.bias", l);
        ref_matvec(y, o[p], tdata(h, nw), D, D);
        for (int i = 0; i < D; i++) x[p][i] += y[i] + (dec ? tdata(h, nb)[i] : 0.0f);
        memcpy(t[p], x[p], sizeof(t[p]));
        snprintf(nw, sizeof(nw), "blk.%d.ffn_norm.weight", l);
        snprintf(nb, sizeof(nb), "blk.%d.ffn_norm.bias", l);
        mb_ln(t[p], tdata(h, nw), tdata_opt(h, nb), D);
        snprintf(nw, sizeof(nw), "blk.%d.ffn_up.weight", l);
        snprintf(nb, sizeof(nb), "blk.%d.ffn_up.bias", l);
        ref_matvec(up, t[p], tdata(h, nw), D, dec ? ff : 2 * ff);
        for (int i = 0; i < ff; i++)
            up[i] = dec ? fmaxf(up[i] + tdata(h, nb)[i], 0.0f) : mb_gelu_erf(up[i]) * up[ff + i];
        snprintf(nw, sizeof(nw), "blk.%d.ffn_down.weight", l);
        snprintf(nb, sizeof(nb), "blk.%d.ffn_down.bias", l);
        ref_matvec(y, up, tdata(h, nw), ff, D);
        for (int i = 0; i < D; i++) x[p][i] += y[i] + (dec ? tdata(h, nb)[i] : 0.0f);
    }
}

/* llama.cpp modern-bert.cpp for the n tokens p % V (p < n): x[] after
 * output_norm. */
static void ref_mb_hidden(GGUFHeader *h, int n_enc, int n, float x[][DMAX]) {
    for (int p = 0; p < n; p++) {
        memcpy(x[p], tdata(h, "token_embd.weight") + p % V * D, (size_t)D * sizeof(float));
        mb_ln(x[p], tdata(h, "token_embd_norm.weight"), NULL, D);
    }
    for (int l = 0; l < n_enc; l++) ref_mb_block(h, l, 0, n, x);
    for (int p = 0; p < n; p++) mb_ln(x[p], tdata(h, "output_norm.weight"), NULL, D);
}

/* The mean-pooled, L2-normalized embedding of the n tokens p % V against
 * the reference; returns the largest difference. */
static float mb_embed_diff(Loaded *L, GGUFHeader *h, int n) {
    static float x[MB_NMAX][DMAX];
    float ref[DMAX], got[DMAX], ss = 0, d = 0;
    int ids[MB_NMAX];
    for (int p = 0; p < n; p++) ids[p] = p % V;
    ref_mb_hidden(h, MB_L, n, x);
    for (int i = 0; i < D; i++) {
        ref[i] = 0;
        for (int p = 0; p < n; p++) ref[i] += x[p][i] / (float)n;
        ss += ref[i] * ref[i];
    }
    if (embed_ids(&L->cfg, &L->w, &L->mc, NULL, ids, n, got, NULL, NULL, NULL) != TN_OK)
        return INFINITY;
    for (int i = 0; i < D; i++) d = fmaxf(d, fabsf(got[i] - ref[i] / sqrtf(ss)));
    return d;
}

static void test_modern_bert_matches_reference(void) {
    const int ids[MB_N] = { 0, 1, 2, 3, 4, 5 };
    char msg[160];
    /* Step 1: the embedding (mean, L2) and the rank head. */
    GGUFHeader *h = build_modern(0);
    Loaded L;
    TernaryError le = load(h, &L);
    TEST_ASSERT(le == TN_OK && L.cfg.is_encoder && L.w.enc && L.w.enc->rank && !L.w.enc->decision &&
                weights_gguf_last_unused_count() == 0, "modern-bert fixture loads with a rank head");
    if (le == TN_OK) {
        float x[MB_N][DMAX], ref[DMAX];
        ref_mb_hidden(h, MB_L, MB_N, x);
        for (int i = 0; i < D; i++) {
            ref[i] = 0;
            for (int p = 0; p < MB_N; p++) ref[i] += x[p][i] / MB_N;
        }
        const float d = mb_embed_diff(&L, h, MB_N);
        snprintf(msg, sizeof(msg), "modern-bert embedding (windows, two RoPE bases) matches (%.3g)", (double)d);
        TEST_ASSERT(d < 1e-5f, msg);
        /* build_pooling RANK: mean, cls, GELU_erf, cls.norm (no bias), cls.output. */
        float hcls[DMAX], score = tdata(h, "cls.output.bias")[0], rs = 0;
        ref_matvec(hcls, ref, tdata(h, "cls.weight"), D, D);
        for (int i = 0; i < D; i++) hcls[i] = mb_gelu_erf(hcls[i]);
        mb_ln(hcls, tdata(h, "cls.norm.weight"), NULL, D);
        for (int i = 0; i < D; i++) score += hcls[i] * tdata(h, "cls.output.weight")[i];
        const EncSeq one = { ids, MB_N };
        TEST_ASSERT(encoder_rank(L.w.enc, &one, 1, &rs, NULL) == TN_OK, "rank runs");
        snprintf(msg, sizeof(msg), "rank score matches (%.6g vs %.6g)", (double)rs, (double)score);
        TEST_ASSERT(fabsf(rs - score) < 1e-5f, msg);
        /* Four sequences in one batch, one the fixture's: each attends
         * only to itself and gets the same bits as alone. The 70-token one
         * starts at row 3 and crosses a 64-key tile of the batch, so a key
         * tile grid laid from the batch's row 0 would group its keys
         * otherwise than alone. */
        const int ids2[3] = { 5, 4, 3 };
        int ids70[70];
        for (int k = 0; k < 70; k++) ids70[k] = (k * 5 + 1) % V;
        const EncSeq four[4] = { { ids2, 3 }, { ids70, 70 }, { ids, MB_N }, { ids2, 2 } };
        float r4[4], r1[4];
        int same = encoder_rank(L.w.enc, four, 4, r4, NULL) == TN_OK;
        for (int q = 0; same && q < 4; q++)
            same = encoder_rank(L.w.enc, &four[q], 1, &r1[q], NULL) == TN_OK &&
                   memcmp(&r1[q], &r4[q], sizeof(float)) == 0;
        TEST_ASSERT(same, "batched rank scores equal one sequence at a time, bit for bit");
        /* /v1/embeddings runs its inputs the same way. */
        const int *in4[4] = { ids2, ids70, ids, ids2 };
        const int len4[4] = { 3, 70, MB_N, 2 };
        /* e4 holds 4 rows of D floats back to back, as embed_ids_batch writes them. */
        float e4[4 * DMAX], e1[DMAX];
        same = embed_ids_batch(&L.cfg, &L.w, &L.mc, NULL, in4, len4, 4, e4, NULL, NULL, NULL, NULL) == TN_OK;
        for (int q = 0; same && q < 4; q++)
            same = embed_ids(&L.cfg, &L.w, &L.mc, NULL, in4[q], len4[q], e1, NULL, NULL, NULL) == TN_OK &&
                   memcmp(e1, e4 + (size_t)q * D, (size_t)D * sizeof(float)) == 0;
        TEST_ASSERT(same, "batched embeddings equal one input at a time, bit for bit");
    }
    unload(&L, h);

    /* Step 1b: heads 64 wide (dim 128) over 72 tokens, so attention runs
     * its 32-column P V tiles (enc_att_pv2) and fills both halves of a
     * 64-key tile and part of a second, against the reference. The 6-token
     * fixture above has 4-wide heads and never reaches them. */
    D = 128;
    h = build_modern(0);
    le = load(h, &L);
    TEST_ASSERT(le == TN_OK, "modern-bert fixture with 64-wide heads loads");
    if (le == TN_OK) {
        const float d = mb_embed_diff(&L, h, MB_NMAX);
        snprintf(msg, sizeof(msg), "64-wide heads, 72 tokens: the embedding matches (%.3g)",
                 (double)d);
        TEST_ASSERT(d < 1e-5f, msg);
    }
    unload(&L, h);
    D = 8;

    /* Step 2: the decision head, type 1, read at rows 2 and 5. */
    h = build_modern(1);
    le = load(h, &L);
    TEST_ASSERT(le == TN_OK && L.w.enc && L.w.enc->decision && L.w.enc->n_layers == MB_L - 1 &&
                weights_gguf_last_unused_count() == 0, "modern-bert decision fixture loads");
    if (le == TN_OK) {
        float x[MB_N][DMAX], ref[2], got[2], d = 0;
        const int rows[2] = { 2, 5 };
        ref_mb_hidden(h, MB_L - 1, MB_N, x);
        for (int p = 0; p < MB_N; p++)
            for (int i = 0; i < D; i++) x[p][i] += tdata(h, "token_types.weight")[D + i];
        ref_mb_block(h, MB_L - 1, 1, MB_N, x);
        for (int r = 0; r < 2; r++) {
            float t[DMAX], g[DMAX];
            memcpy(t, x[rows[r]], sizeof(t));
            mb_ln(t, tdata(h, "cls.norm.weight"), tdata(h, "cls.norm.bias"), D);
            ref_matvec(g, t, tdata(h, "cls.weight"), D, D);
            ref[r] = tdata(h, "cls.output.bias")[0];
            for (int i = 0; i < D; i++) ref[r] += mb_gelu_erf(g[i] + tdata(h, "cls.bias")[i]) * tdata(h, "cls.output.weight")[i];
        }
        /* The fixture's question between two others in one batch. */
        const int ids2[4] = { 3, 1, 4, 1 }, rows2[1] = { 3 };
        float o1[1], o2[1];
        const EncDecideSeq qs[3] = { { { ids2, 4 }, 0, rows2, 1, o1 }, { { ids, MB_N }, 1, rows, 2, got },
                                     { { ids2, 3 }, 2, rows2, 1, o2 } };
        TEST_ASSERT(encoder_decide(L.w.enc, &qs[1], 1, NULL) == TN_OK, "decide runs");
        for (int r = 0; r < 2; r++) d = fmaxf(d, fabsf(got[r] - ref[r]));
        snprintf(msg, sizeof(msg), "decision scores match the reference (%.3g)", (double)d);
        TEST_ASSERT(d < 1e-5f, msg);
        const EncDecideSeq q3[3] = { qs[0], qs[1], { { ids2, 3 }, 2, rows, 1, o2 } };
        d = 0;
        TEST_ASSERT(encoder_decide(L.w.enc, q3, 3, NULL) == TN_OK, "batched decide runs");
        for (int r = 0; r < 2; r++) d = fmaxf(d, fabsf(got[r] - ref[r]));
        snprintf(msg, sizeof(msg), "batched decision scores match the reference (%.3g)", (double)d);
        TEST_ASSERT(d < 1e-5f, msg);
        const EncDecideSeq bad = { { ids, MB_N }, 3, rows, 2, got };
        const EncSeq one = { ids, MB_N };
        TEST_ASSERT(encoder_decide(L.w.enc, &bad, 1, NULL) == TN_ERR_INVALID_ARGS &&
                    encoder_rank(L.w.enc, &one, 1, got, NULL) == TN_ERR_UNSUPPORTED,
                    "a bad question type and a missing rank head are refused");
    }
    unload(&L, h);

    /* Step 3: a decision file without the three token_types rows is refused. */
    h = build_modern(1);
    find_mut(h, "token_types.weight")->dims[1] = 2;
    find_mut(h, "token_types.weight")->size_bytes = 2 * (size_t)D * sizeof(float);
    TEST_ASSERT(load(h, &L) == TN_ERR_INVALID_WEIGHTS, "two token_types rows refused");
    unload(&L, h);

    /* Step 3b: fitted temperatures. A laya file (decision.max_len, from
     * convert_laya.sh) clamps them to laya's [0.5, 5]; without max_len
     * they stay as fitted, as llama.cpp uses them. */
    for (int laya = 0; laya < 2; laya++) {
        h = build_modern(1);
        meta_f32(h, "decision.temperature.choice.11", 0.1006f);
        meta_f32(h, "decision.temperature.score", 7.5f);
        meta_f32(h, "decision.temperature.noul", 1.25f);
        if (laya) meta_arch_u32(h, "decision.max_len", 512);
        le = load(h, &L);
        const EncDecisionHead *dh = le == TN_OK && L.w.enc ? L.w.enc->decision : NULL;
        TEST_ASSERT(dh && dh->n_temps == 3, "decision temperatures load");
        if (dh && dh->n_temps == 3) {
            const float want[2][3] = { { 0.1006f, 7.5f, 1.25f }, { 0.5f, 5.0f, 1.25f } };
            int same = 1;
            for (int i = 0; i < 3; i++) same &= dh->temp[i] == want[laya][i];
            TEST_ASSERT(same, laya ? "laya file: temperatures clamped to [0.5, 5]"
                                   : "no max_len: temperatures as fitted");
        }
        unload(&L, h);
    }

    /* Step 4: the mistakes of a hand-converted fine-tune are refused with
     * a message naming the cause: no decision.block_count (the head read
     * as an encoder block), or a fused QKV missing in a head block. */
    char out[512];
    h = build_modern(1);
    for (uint64_t i = 0; i < h->n_meta; i++)
        if (strcmp(h->meta[i].key, "modern-bert.decision.block_count") == 0)
            snprintf(h->meta[i].key, sizeof(h->meta[i].key), "modern-bert.unused");
    TEST_ASSERT(load_capture(h, &L, out, sizeof(out)) == TN_ERR_INVALID_WEIGHTS &&
                strstr(out, "decision.block_count missing"), "no decision.block_count: refused, named");
    unload(&L, h);
    h = build_modern(1);
    GGUFTensor *qkv = find_mut(h, "blk.2.attn_qkv.weight");
    snprintf(qkv->name, sizeof(qkv->name), "blk.2.attn_qkv_x.weight");
    TEST_ASSERT(load_capture(h, &L, out, sizeof(out)) == TN_ERR_INVALID_WEIGHTS &&
                strstr(out, "missing tensor 'blk.2.attn_qkv.weight'"), "no attn_qkv: refused, named");
    unload(&L, h);
}

/* neo-bert (chandar-lab/NeoBERT as llama.cpp's converter writes it), NB_L
 * layers, dim D, H heads, SwiGLU width FF, vocab V, CLS pooling: RMSNorm
 * before attention and the FFN, a fused attn_qkv whose rows are per head
 * [q_h | k_h | v_h] (NeoBERT's qkv view(heads, 3 hd).chunk(3)), RoPE on
 * (v[2i], v[2i+1]) pairs (its rotary.py's complex view), ffn_up = [gate;
 * up] (xformers' SwiGLU w12), a final enc.output_norm, no biases. */
enum { NB_L = 2, NB_N = 5 };

static GGUFHeader *build_neobert(void) {
    GGUFHeader *h = (GGUFHeader *)calloc(1, sizeof(GGUFHeader));
    h->version = 3;
    snprintf(h->arch, sizeof(h->arch), "neo-bert");
    meta_arch_u32(h, "embedding_length", D);
    meta_arch_u32(h, "block_count", NB_L);
    meta_arch_u32(h, "attention.head_count", H);
    meta_arch_u32(h, "feed_forward_length", FF);
    meta_arch_u32(h, "pooling_type", ENC_POOL_CLS);
    meta_f32(h, "rope.freq_base", 10000.0f);
    meta_f32(h, "attention.layer_norm_rms_epsilon", 1e-5f);
    int s = 0;
    char b[64];
    tensor_f32_fill(h, "token_embd.weight", D, V, 0.0f, s++);
    tensor_f32_fill(h, "enc.output_norm.weight", D, 0, 1.0f, s++);
    /* Each layer's tensors: name, columns, rows (0: a vector), fill. */
    static const struct { const char *n; int ne0, ne1; float fill; } T[] = {
        { "attn_norm", 0, 0, 1.0f }, { "attn_qkv", 0, 3, 0.0f }, { "attn_output", 0, 1, 0.0f },
        { "ffn_norm", 0, 0, 1.0f }, { "ffn_up", 0, -2, 0.0f }, { "ffn_down", 1, 1, 0.0f } };
    for (int l = 0; l < NB_L; l++)
        for (int i = 0; i < 6; i++) {
            const uint64_t ne0 = T[i].ne0 ? (uint64_t)FF : (uint64_t)D;
            const uint64_t ne1 = T[i].ne1 == -2 ? 2u * FF : (uint64_t)(T[i].ne1 * D);
            snprintf(b, sizeof(b), "blk.%d.%s.weight", l, T[i].n);
            tensor_f32_fill(h, b, ne0, ne1, T[i].fill, s++);
        }
    return h;
}

/* NeoBERT's forward as its model.py on the n tokens p % V, CLS row after
 * the final RMSNorm, L2-normalized, into out[D]. */
static void ref_neobert(GGUFHeader *h, int n, float *out) {
    static float x[NB_N][DMAX], q[NB_N][DMAX], k[NB_N][DMAX], v[NB_N][DMAX], o[NB_N][DMAX];
    float t[DMAX], y[DMAX], up[2 * FF];
    const int hd = D / H;
    char nb[64];
    for (int p = 0; p < n; p++)
        memcpy(x[p], tdata(h, "token_embd.weight") + p % V * D, (size_t)D * sizeof(float));
    for (int l = 0; l < NB_L; l++) {
        for (int p = 0; p < n; p++) {
            float qkv[3 * DMAX];
            snprintf(nb, sizeof(nb), "blk.%d.attn_norm.weight", l);
            ref_rmsnorm(t, x[p], tdata(h, nb), D);
            snprintf(nb, sizeof(nb), "blk.%d.attn_qkv.weight", l);
            ref_matvec(qkv, t, tdata(h, nb), D, 3 * D);
            for (int hh = 0; hh < H; hh++)
                for (int i = 0; i < hd; i++) {
                    q[p][hh * hd + i] = qkv[hh * 3 * hd + i];
                    k[p][hh * hd + i] = qkv[hh * 3 * hd + hd + i];
                    v[p][hh * hd + i] = qkv[hh * 3 * hd + 2 * hd + i];
                }
            for (int hh = 0; hh < H; hh++)
                for (int i = 0; i < hd / 2; i++) {
                    const float a = (float)p / powf(10000.0f, (float)(2 * i) / (float)hd);
                    const float c = cosf(a), sn = sinf(a);
                    float *qv = q[p] + hh * hd + 2 * i, *kv = k[p] + hh * hd + 2 * i;
                    const float q0 = qv[0], q1 = qv[1], k0 = kv[0], k1 = kv[1];
                    qv[0] = q0 * c - q1 * sn; qv[1] = q0 * sn + q1 * c;
                    kv[0] = k0 * c - k1 * sn; kv[1] = k0 * sn + k1 * c;
                }
        }
        for (int p = 0; p < n; p++)
            for (int hh = 0; hh < H; hh++) {
                float a[NB_N], mx = -1e30f, sum = 0.0f;
                for (int j = 0; j < n; j++) {
                    float sc = 0.0f;
                    for (int i = 0; i < hd; i++) sc += q[p][hh * hd + i] * k[j][hh * hd + i];
                    a[j] = sc / sqrtf((float)hd);
                    mx = fmaxf(mx, a[j]);
                }
                for (int j = 0; j < n; j++) { a[j] = expf(a[j] - mx); sum += a[j]; }
                for (int i = 0; i < hd; i++) {
                    float acc = 0.0f;
                    for (int j = 0; j < n; j++) acc += a[j] / sum * v[j][hh * hd + i];
                    o[p][hh * hd + i] = acc;
                }
            }
        for (int p = 0; p < n; p++) {
            snprintf(nb, sizeof(nb), "blk.%d.attn_output.weight", l);
            ref_matvec(y, o[p], tdata(h, nb), D, D);
            for (int i = 0; i < D; i++) x[p][i] += y[i];
            snprintf(nb, sizeof(nb), "blk.%d.ffn_norm.weight", l);
            ref_rmsnorm(t, x[p], tdata(h, nb), D);
            snprintf(nb, sizeof(nb), "blk.%d.ffn_up.weight", l);
            ref_matvec(up, t, tdata(h, nb), D, 2 * FF);
            for (int i = 0; i < FF; i++) up[i] = up[i] / (1.0f + expf(-up[i])) * up[FF + i];
            snprintf(nb, sizeof(nb), "blk.%d.ffn_down.weight", l);
            ref_matvec(y, up, tdata(h, nb), FF, D);
            for (int i = 0; i < D; i++) x[p][i] += y[i];
        }
    }
    ref_rmsnorm(out, x[0], tdata(h, "enc.output_norm.weight"), D);
    float ss = 0.0f;
    for (int i = 0; i < D; i++) ss += out[i] * out[i];
    for (int i = 0; i < D; i++) out[i] /= sqrtf(ss);
}

/* NeoBERT's embedding (CLS row, RMSNorm, per-head QKV, pair RoPE, SwiGLU)
 * matches the model's own forward; GPU encoders are not asked (CPU only). */
static void test_neobert_matches_reference(void) {
    GGUFHeader *h = build_neobert();
    Loaded L;
    char msg[160];
    TernaryError le = load(h, &L);
    TEST_ASSERT(le == TN_OK && L.cfg.is_encoder && L.w.enc && L.w.enc->rms && L.w.enc->rope_norm &&
                    weights_gguf_last_unused_count() == 0,
                "neo-bert fixture loads: RMSNorm, pair RoPE, every tensor used");
    if (le == TN_OK) {
        int ids[NB_N];
        float ref[DMAX], got[DMAX], d = 0.0f;
        for (int p = 0; p < NB_N; p++) ids[p] = p % V;
        ref_neobert(h, NB_N, ref);
        if (embed_ids(&L.cfg, &L.w, &L.mc, NULL, ids, NB_N, got, NULL, NULL, NULL) != TN_OK)
            d = INFINITY;
        for (int i = 0; d < INFINITY && i < D; i++) d = fmaxf(d, fabsf(got[i] - ref[i]));
        snprintf(msg, sizeof(msg), "neo-bert embedding matches NeoBERT's forward (%.3g)",
                 (double)d);
        TEST_ASSERT(d < 1e-5f, msg);
    }
    unload(&L, h);
}

/* ── Causal reranker (Qwen3-Reranker): qwen3 + pooling_type rank ────── */

/* A qwen3 fixture as llama.cpp's converter writes a Qwen3-Reranker:
 * pooling_type rank, cls.output = the LM head's rows of tokens 2 ("yes")
 * and 4 ("no") (BF16-rounded, as the tied head davros builds), and the
 * rerank template. */
static GGUFHeader *build_qwen3_reranker(void) {
    GGUFHeader *h = build_llama("qwen3", 0);
    meta_arch_u32(h, "pooling_type", ENC_POOL_RANK);
    meta_str_set(h, "tokenizer.chat_template.rerank", "Q: {query} D: {document}");
    tensor_f32(h, "cls.output.weight", D, 2);
    float *co = (float *)find_mut(h, "cls.output.weight")->data;
    const float *te = tdata(h, "token_embd.weight");
    for (int i = 0; i < D; i++) {
        co[i] = bf16_round(te[2 * D + i]);
        co[D + i] = bf16_round(te[4 * D + i]);
    }
    return h;
}

static void test_qwen3_reranker(void) {
    GGUFHeader *h = build_qwen3_reranker();
    Loaded L;
    RunState s;
    char msg[160];
    TernaryError le = load(h, &L);
    TEST_ASSERT(le == TN_OK && L.w.rank && L.w.rank->n_out == 2 && L.w.rank->softmax &&
                L.w.rank->tmpl && strcmp(L.w.rank->tmpl, "Q: {query} D: {document}") == 0 &&
                weights_gguf_last_unused_count() == 0 &&
                embed_rank_decoder_supported(&L.cfg, &L.w, &L.mc),
                "qwen3 reranker fixture loads with a rank head and its template");
    /* The score is p("yes") of the last position: the softmax of the
     * logits of tokens 2 and 4 the causal pass gives there. */
    L.cfg.seq_len = 8;
    if (le == TN_OK && run_state_alloc_ex(&s, &L.cfg, L.cfg.seq_len, 0) == TN_OK) {
        float *lg = NULL, got[2] = { 0 };
        for (int pos = 0; pos < 3; pos++)
            lg = transformer_forward(pos + 1, pos, &L.cfg, &L.w, &s, &L.mc, NULL);
        const float yes = lg ? lg[2] : 0, no = lg ? lg[4] : 0;
        const float want = 1.0f / (1.0f + expf(no - yes));
        const int ids[3] = { 1, 2, 3 };
        TernaryError re = embed_rank_decoder(&L.cfg, &L.w, &L.mc, &s, ids, 3, got, NULL, NULL,
                                             NULL);
        TEST_ASSERT(re == TN_OK, "the causal reranker runs");
        snprintf(msg, sizeof(msg), "rerank score is p(yes) of the last token (%.7g vs %.7g)",
                 (double)got[0], (double)want);
        TEST_ASSERT(lg && fabsf(got[0] - want) < 1e-4f && fabsf(got[0] + got[1] - 1.0f) < 1e-6f,
                    msg);
        run_state_free(&s);
    }
    unload(&L, h);

    /* Refusals: no template, or pooling_type rank on another decoder. */
    char out[512];
    h = build_qwen3_reranker();
    for (uint64_t i = 0; i < h->n_meta; i++)
        if (strcmp(h->meta[i].key, "tokenizer.chat_template.rerank") == 0)
            snprintf(h->meta[i].key, sizeof(h->meta[i].key), "tokenizer.unused");
    TEST_ASSERT(load_capture(h, &L, out, sizeof(out)) == TN_ERR_INVALID_CONFIG &&
                strstr(out, "tokenizer.chat_template.rerank"),
                "a reranker without its template: refused, named");
    unload(&L, h);
    h = build_llama("llama", 0);
    meta_arch_u32(h, "pooling_type", ENC_POOL_RANK);
    TEST_ASSERT(load_capture(h, &L, out, sizeof(out)) == TN_ERR_UNSUPPORTED &&
                strstr(out, "qwen3 only"), "pooling_type rank on llama: refused, named");
    unload(&L, h);
}

int main(void) {
    /* The free counts these cases size from are made up: this host's commit
     * bounds none of them. */
    setenv("DAVROS_TEST_COMMIT_GAP", "0", 1);
    tn_simd_init();
    /* First: its cases fork children that must open the process's first
     * mapping (the fit state is measured once), and later tests map files
     * through load_gguf_model(). */
    RUN_TEST(test_repack_follows_read_in);
    RUN_TEST(test_q8_0_projections_r16);
#if defined(__linux__) || defined(__FreeBSD__)
    RUN_TEST(test_q4k_x8_releases_file_pages);
    RUN_TEST(test_x8_experts_kv_rule);
    RUN_TEST(test_r16_kv_rule);
#endif
    RUN_TEST(test_llama_fixture_loads);
    RUN_TEST(test_wrong_projection_shape_fails);
    RUN_TEST(test_wrong_ffn_shape_fails);
    RUN_TEST(test_wrong_norm_size_fails);
    RUN_TEST(test_wrong_embedding_shape_fails);
    RUN_TEST(test_embedding_rows_past_vocab_load);
    RUN_TEST(test_missing_data_fails);
    RUN_TEST(test_k_quant_embedding_loads);
    RUN_TEST(test_owned_embedding_kept);
    RUN_TEST(test_unused_tensors_counted);
    RUN_TEST(test_rope_freqs_applied);
    RUN_TEST(test_rope_freqs_wrong_size_refused);
    RUN_TEST(test_supported_archs_load);
    RUN_TEST(test_unknown_arch_refused);
    RUN_TEST(test_dim_past_stack_buffers_refused);
    RUN_TEST(test_experts_in_other_archs_refused);
    RUN_TEST(test_mixtral_loads_and_routes);
    RUN_TEST(test_mixtral_unsupported_refused);
    RUN_TEST(test_mixtral_late_refusal_unwinds);
    RUN_TEST(test_deepseek2_split_layout_refused);
    RUN_TEST(test_deepseek2_legacy_accepted);
    RUN_TEST(test_deepseek2_expert_groups);
    RUN_TEST(test_moe_shape_limits);
    RUN_TEST(test_default_head_matches_reference);
    RUN_TEST(test_bf16_head_rounds_to_nearest);
    RUN_TEST(test_f16_router_loads);
    RUN_TEST(test_mixtral_matches_reference);
    RUN_TEST(test_olmoe_matches_reference);
    RUN_TEST(test_granitemoe_matches_reference);
    RUN_TEST(test_phimoe_matches_reference);
    RUN_TEST(test_minimax_m2_matches_reference);
    RUN_TEST(test_qwen2moe_matches_reference);
    RUN_TEST(test_mixtral_ffn_applies_each_expert);
    RUN_TEST(test_deepseek2_widened_shared_expert);
    RUN_TEST(test_deepseek2_bf16_attention_kept);
    RUN_TEST(test_deepseek3_split_mla_matches_reference);
    RUN_TEST(test_deepseek2_legacy_kv_b_split);
    RUN_TEST(test_deepseek2_legacy_kv_b_split_q8_0);
    RUN_TEST(test_llama4_matches_reference);
    RUN_TEST(test_llama4_q4_experts);
    RUN_TEST(test_llama4_refused_layer_fails_the_step);
    RUN_TEST(test_key_length_head_matches_reference);
    RUN_TEST(test_llama_sliding_window);
    RUN_TEST(test_head_mismatches_refused);
    RUN_TEST(test_bad_kv_head_count_refused);
    RUN_TEST(test_wide_head_limits);
    RUN_TEST(test_qwen3moe_head_limits);
    RUN_TEST(test_qwen35_shape_limits);
    RUN_TEST(test_qwen35_any_type_and_state_reset);
    RUN_TEST(test_qwen35moe_matches_dense);
    RUN_TEST(test_qwen3next_matches_qwen35moe);
    RUN_TEST(test_qwen4_hyper_connections_and_ngrams);
    RUN_TEST(test_qwen4_mtp_sidecar);
    RUN_TEST(test_qwen4_sparse_attention_pick);
    RUN_TEST(test_qwen4_sparse_matches_dense_below_budget);
    RUN_TEST(test_deepseek_nextn_view);
    RUN_TEST(test_dflash_draft_matches_reference);
    RUN_TEST(test_dflash_beside_a_part);
    RUN_TEST(test_dflash_slow_draft_beside_a_part);
    RUN_TEST(test_split_gguf);
    RUN_TEST(test_qwen35_context_is_the_state);
    RUN_TEST(test_q8_0_projections_zero_copy);
    RUN_TEST(test_bf16_projections_zero_copy);
    RUN_TEST(test_deepseek3_split_mla_bf16);
    RUN_TEST(test_moe_family_embedding_in_file);
    RUN_TEST(test_nemotron_h_layer_kinds);
    RUN_TEST(test_mamba2_alone);
    RUN_TEST(test_granite_hybrid);
    RUN_TEST(test_falcon_h1);
    RUN_TEST(test_zamba2);
    RUN_TEST(test_jamba);
    RUN_TEST(test_lfm2);
    RUN_TEST(test_inkling2);
    RUN_TEST(test_rwkv7);
    RUN_TEST(test_rwkv6);
    RUN_TEST(test_gemma_matches_reference);
    RUN_TEST(test_gemma4_matches_reference);
    RUN_TEST(test_gemma4_kv_heads_per_layer);
    RUN_TEST(test_gemma4_moe_matches_reference);
    RUN_TEST(test_gemma3n_matches_reference);
    RUN_TEST(test_gemma4_variants_refused);
    RUN_TEST(test_attention_sinks_per_head);
    RUN_TEST(test_phi3_matches_reference);
    RUN_TEST(test_phi2_matches_reference);
    RUN_TEST(test_smollm3_nope_layers);
    RUN_TEST(test_starcoder2_matches_reference);
    RUN_TEST(test_granite_multipliers);
    RUN_TEST(test_olmo2_matches_reference);
    RUN_TEST(test_cohere_matches_reference);
    RUN_TEST(test_bert_encoder_matches_reference);
    RUN_TEST(test_modern_bert_matches_reference);
    RUN_TEST(test_neobert_matches_reference);
    RUN_TEST(test_qwen3_reranker);
    TEST_SUMMARY();
}
