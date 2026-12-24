/*
 * test_forward_batch.c — Phase 18 (speculative decoding) Stage 2:
 * correctness of transformer_forward_batch() against N sequential
 * transformer_forward() calls fed the same token sequence (the
 * teacher-forcing property causal transformers guarantee).
 *
 * Covers the three batchable architecture families (dense/GQA, MLA,
 * Qwen3-MoE QK-norm) with tiny synthetic ternary-weighted models — proving
 * the write-phase/read-phase restructuring is correct, and that it
 * genuinely exercises the real Stage-1 batched kernels (not just the
 * sequential-fallback path), and Qwen3.5's hybrid rows against each
 * sequence stepped alone.
 */
#include "test_harness.h"
#include "core/config.h"
#include "core/run_state.h"
#include "core/weights.h"
#include "core/moe_config.h"
#include "core/moe_weights.h"
#include "core/unpack.h"
#include "math/simd_dispatch.h"
#include "speculative/spec_scratch.h"
#include "transformer/forward.h"
#include "core/lora.h"
#include "kv_cache/kv_pool.h"
#include "kv_cache/kv_quant_ops.h"
#include "kv_cache/kv_strategy.h"
#include "transformer/attention.h"
#include "transformer/qwen35_attention.h"
#include "transformer/attn_tiled.h"
#include "threading/thread_pool.h"
#include "math/act_rows.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>
#if defined(__linux__)
#include <sys/resource.h>
#endif

#define TOL 1e-3f

/* ── Shared fill helpers ──────────────────────────────────────────────── */

static void fill_ternary_i8(tn_i8 *buf, int count, unsigned seed) {
    for (int i = 0; i < count; i++) {
        seed = seed * 1103515245 + 12345;
        int r = (seed >> 16) % 3;
        buf[i] = (tn_i8)(r - 1);
    }
}

/* Packs a [rows][cols] ternary matrix (row-major) into 2-bit packed form. */
static tn_u8 *make_packed_ternary(int rows, int cols, unsigned seed) {
    size_t row_bytes = packed_bytes(cols);
    tn_u8 *packed = (tn_u8 *)calloc((size_t)rows * row_bytes, 1);
    tn_i8 *tmp = (tn_i8 *)malloc((size_t)rows * cols);
    fill_ternary_i8(tmp, rows * cols, seed);
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            pack_ternary(&packed[(size_t)i * row_bytes], j, tmp[i * cols + j]);
        }
    }
    free(tmp);
    return packed;
}

static void fill_pattern_bf16(tn_u16 *buf, size_t count, int seed) {
    for (size_t i = 0; i < count; i++) {
        int v = ((int)(i * 7 + (unsigned)seed * 13) % 3) - 1;
        float f = (float)v * 0.5f;
        uint32_t bits;
        memcpy(&bits, &f, sizeof(bits));
        buf[i] = (tn_u16)(bits >> 16);
    }
}

static void fill_ones(float *buf, int count) {
    for (int i = 0; i < count; i++) buf[i] = 1.0f;
}

/* ── Dense/GQA ternary synthetic model ───────────────────────────────── */

#define D_DIM 16
#define D_HIDDEN 32
#define D_LAYERS 1
#define D_HEADS 2
#define D_KV_HEADS 2
#define D_VOCAB 8
#define D_SEQ 16

/* The dense fixture at a given shape (dim, heads, KV heads, positions);
 * hidden is 2 * dim. */
typedef struct { int dim, heads, kv_heads, seq; } DenseShape;

static void build_dense_ternary_model_shape(Config *cfg, TransformerWeights *w, DenseShape sh) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = sh.dim;
    cfg->hidden_dim = 2 * sh.dim;
    cfg->n_layers = D_LAYERS;
    cfg->n_heads = sh.heads;
    cfg->n_kv_heads = sh.kv_heads;
    cfg->vocab_size = D_VOCAB;
    cfg->seq_len = sh.seq;
    cfg->rms_norm_eps = 1e-5f;
    cfg->rope_freq_scale = 1.0f;
    cfg->rope_theta = 10000.0f;
    cfg->rope_yarn_attn_factor = 1.0f;

    memset(w, 0, sizeof(*w));
    weights_alloc_pointers(w, cfg);
    w->layers_are_ternary = true;

    int kv_dim = config_kv_dim(cfg);

    w->token_embedding_table = (tn_u16 *)calloc((size_t)D_VOCAB * cfg->dim, sizeof(tn_u16));
    fill_pattern_bf16(w->token_embedding_table, (size_t)D_VOCAB * cfg->dim, 1);

    for (int l = 0; l < D_LAYERS; l++) {
        w->wq[l] = (tn_i8 *)make_packed_ternary(cfg->dim, cfg->dim, 100 + l);
        w->sq[l] = 1.0f;
        w->wk[l] = (tn_i8 *)make_packed_ternary(kv_dim, cfg->dim, 200 + l);
        w->sk[l] = 1.0f;
        w->wv[l] = (tn_i8 *)make_packed_ternary(kv_dim, cfg->dim, 300 + l);
        w->sv[l] = 1.0f;
        w->wo[l] = (tn_i8 *)make_packed_ternary(cfg->dim, cfg->dim, 400 + l);
        w->so[l] = 1.0f;

        w->w1[l] = (tn_i8 *)make_packed_ternary(cfg->hidden_dim, cfg->dim, 500 + l);
        w->s1[l] = 1.0f;
        w->w3[l] = (tn_i8 *)make_packed_ternary(cfg->hidden_dim, cfg->dim, 600 + l);
        w->s3[l] = 1.0f;
        w->w2[l] = (tn_i8 *)make_packed_ternary(cfg->dim, cfg->hidden_dim, 700 + l);
        w->s2[l] = 1.0f;

        w->rms_att_weight[l] = (float *)malloc((size_t)cfg->dim * sizeof(float));
        fill_ones(w->rms_att_weight[l], cfg->dim);
        w->rms_ffn_weight[l] = (float *)malloc((size_t)cfg->dim * sizeof(float));
        fill_ones(w->rms_ffn_weight[l], cfg->dim);
    }

    w->rms_final_weight = (float *)malloc((size_t)cfg->dim * sizeof(float));
    fill_ones(w->rms_final_weight, cfg->dim);

    w->wcls = (tn_u16 *)calloc((size_t)D_VOCAB * cfg->dim, sizeof(tn_u16));
    fill_pattern_bf16(w->wcls, (size_t)D_VOCAB * cfg->dim, 99);
}

static void build_dense_ternary_model(Config *cfg, TransformerWeights *w) {
    build_dense_ternary_model_shape(cfg, w, (DenseShape){ D_DIM, D_HEADS, D_KV_HEADS, D_SEQ });
}

static void free_dense_ternary_model(TransformerWeights *w) {
    free(w->token_embedding_table);
    for (int l = 0; l < D_LAYERS; l++) {
        free(w->wq[l]); free(w->wk[l]); free(w->wv[l]); free(w->wo[l]);
        free(w->w1[l]); free(w->w2[l]); free(w->w3[l]);
        free(w->rms_att_weight[l]); free(w->rms_ffn_weight[l]);
    }
    free(w->rms_final_weight);
    free(w->wcls);
    weights_free_pointers(w);
}

static void test_dense_batch_matches_sequential(void) {
    tn_simd_init();

    Config cfg;
    TransformerWeights w;
    build_dense_ternary_model(&cfg, &w);

    const int n_tokens = 3;
    int tokens[3] = {1, 4, 2};

    /* Sequential reference */
    RunState s_ref;
    TEST_ASSERT(run_state_alloc(&s_ref, &cfg, cfg.seq_len) == TN_OK, "ref run_state_alloc");
    sw_init(&s_ref.sw, cfg.seq_len, 0);
    float logits_ref[3][D_VOCAB];
    for (int k = 0; k < n_tokens; k++) {
        float *lg = transformer_forward(tokens[k], k, &cfg, &w, &s_ref, NULL, NULL);
        memcpy(logits_ref[k], lg, D_VOCAB * sizeof(float));
    }

    /* Batched */
    RunState s_batch;
    TEST_ASSERT(run_state_alloc(&s_batch, &cfg, cfg.seq_len) == TN_OK, "batch run_state_alloc");
    sw_init(&s_batch.sw, cfg.seq_len, 0);
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, n_tokens) == TN_OK, "spec_batch_scratch_alloc");

    /* Embed tokens directly into sb->x (transformer_forward_batch does this
     * internally too, but we need sb->x populated the same way the
     * sequential reference's s.x was via transformer_forward's own embed
     * step -- both paths call the same embed_token(), so just invoke the
     * batched function with the raw token IDs, matching its documented
     * contract). */
    float logits_batch[3][D_VOCAB];
    TernaryError err = transformer_forward_batch(tokens, 0, n_tokens, &cfg, &w,
                                                  &s_batch, &sb, NULL, NULL,
                                                  (float *)logits_batch);
    TEST_ASSERT(err == TN_OK, "transformer_forward_batch returns TN_OK for dense model");

    int all_match = 1;
    for (int k = 0; k < n_tokens; k++) {
        for (int i = 0; i < D_VOCAB; i++) {
            if (fabsf(logits_ref[k][i] - logits_batch[k][i]) > TOL) all_match = 0;
        }
    }
    TEST_ASSERT(all_match, "dense/GQA batched forward matches N sequential forward calls");

    spec_batch_scratch_free(&sb);
    run_state_free(&s_ref);
    run_state_free(&s_batch);
    free_dense_ternary_model(&w);
}

/* 2026-10-19: the batched verify pass ignored an active LoRA adapter, so
 * --lora with --draft-model verified against the base model. With every
 * target module set (q/k/v/o/gate/up/down), batched must equal sequential. */
static LoRAModule *lora_modules(int n_layers, int in, int out, int rank, unsigned seed) {
    LoRAModule *m = (LoRAModule *)calloc((size_t)n_layers, sizeof(LoRAModule));
    for (int l = 0; l < n_layers; l++) {
        float *A = (float *)malloc((size_t)rank * in * sizeof(float));
        float *B = (float *)malloc((size_t)out * rank * sizeof(float));
        for (int i = 0; i < rank * in; i++) A[i] = 0.05f * (float)((int)((seed + 7u * i) % 13u) - 6);
        for (int i = 0; i < out * rank; i++) B[i] = 0.05f * (float)((int)((seed + 5u * i) % 11u) - 5);
        m[l].A = A; m[l].B = B; m[l].rank = rank; m[l].scale = 2.0f;
    }
    return m;
}

static void lora_modules_free(LoRAModule *m, int n_layers) {
    for (int l = 0; l < n_layers; l++) { free((void *)m[l].A); free((void *)m[l].B); }
    free(m);
}

static void test_dense_batch_matches_sequential_with_lora(void) {
    tn_simd_init();
    Config cfg;
    TransformerWeights w;
    build_dense_ternary_model(&cfg, &w);
    int kv_dim = config_kv_dim(&cfg);
    LoRAWeights lora;
    memset(&lora, 0, sizeof(lora));
    lora.n_layers = cfg.n_layers; lora.rank = 2; lora.alpha = 4.0f;
    lora.dim = cfg.dim; lora.hidden_dim = cfg.hidden_dim;
    lora.q = lora_modules(cfg.n_layers, cfg.dim, cfg.dim, 2, 1);
    lora.k = lora_modules(cfg.n_layers, cfg.dim, kv_dim, 2, 2);
    lora.v = lora_modules(cfg.n_layers, cfg.dim, kv_dim, 2, 3);
    lora.o = lora_modules(cfg.n_layers, cfg.dim, cfg.dim, 2, 4);
    lora.gate = lora_modules(cfg.n_layers, cfg.dim, cfg.hidden_dim, 2, 5);
    lora.up = lora_modules(cfg.n_layers, cfg.dim, cfg.hidden_dim, 2, 6);
    lora.down = lora_modules(cfg.n_layers, cfg.hidden_dim, cfg.dim, 2, 7);

    const int n_tokens = 3;
    int tokens[3] = {1, 4, 2};
    RunState s_ref, s_base, s_batch;
    run_state_alloc(&s_ref, &cfg, cfg.seq_len);
    run_state_alloc(&s_base, &cfg, cfg.seq_len);
    run_state_alloc(&s_batch, &cfg, cfg.seq_len);
    sw_init(&s_ref.sw, cfg.seq_len, 0);
    sw_init(&s_base.sw, cfg.seq_len, 0);
    sw_init(&s_batch.sw, cfg.seq_len, 0);
    s_ref.active_lora = &lora;
    s_batch.active_lora = &lora;
    float ref[3][D_VOCAB], base[3][D_VOCAB], batch[3][D_VOCAB];
    for (int k = 0; k < n_tokens; k++) {
        memcpy(ref[k], transformer_forward(tokens[k], k, &cfg, &w, &s_ref, NULL, NULL), sizeof(ref[k]));
        memcpy(base[k], transformer_forward(tokens[k], k, &cfg, &w, &s_base, NULL, NULL), sizeof(base[k]));
    }
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, n_tokens) == TN_OK, "scratch");
    TEST_ASSERT(transformer_forward_batch(tokens, 0, n_tokens, &cfg, &w, &s_batch, &sb, NULL, NULL,
                                          (float *)batch) == TN_OK, "batched forward");
    int match = 1, differs = 0;
    for (int k = 0; k < n_tokens; k++)
        for (int i = 0; i < D_VOCAB; i++) {
            if (fabsf(ref[k][i] - batch[k][i]) > TOL) match = 0;
            if (fabsf(ref[k][i] - base[k][i]) > 1e-4f) differs = 1;
        }
    TEST_ASSERT(differs, "the adapter changes the sequential logits");
    TEST_ASSERT(match, "batched forward applies the same LoRA deltas as sequential");
    spec_batch_scratch_free(&sb);
    run_state_free(&s_ref); run_state_free(&s_base); run_state_free(&s_batch);
    lora_modules_free(lora.q, cfg.n_layers); lora_modules_free(lora.k, cfg.n_layers);
    lora_modules_free(lora.v, cfg.n_layers); lora_modules_free(lora.o, cfg.n_layers);
    lora_modules_free(lora.gate, cfg.n_layers); lora_modules_free(lora.up, cfg.n_layers);
    lora_modules_free(lora.down, cfg.n_layers);
    free_dense_ternary_model(&w);
}

/* Multi-LoRA (ROADMAP 3.8, 2026-11-21): one multi-sequence step whose rows
 * run two different adapters and the base model gives each row the logits
 * its sequence gets alone with its own adapter. */
static LoRAWeights test_lora(const Config *cfg, unsigned seed) {
    int kv_dim = config_kv_dim(cfg);
    LoRAWeights l;
    memset(&l, 0, sizeof(l));
    l.n_layers = cfg->n_layers; l.rank = 2; l.alpha = 4.0f; l.id = seed;
    l.dim = cfg->dim; l.hidden_dim = cfg->hidden_dim;
    l.q = lora_modules(cfg->n_layers, cfg->dim, cfg->dim, 2, seed + 1);
    l.v = lora_modules(cfg->n_layers, cfg->dim, kv_dim, 2, seed + 3);
    l.down = lora_modules(cfg->n_layers, cfg->hidden_dim, cfg->dim, 2, seed + 7);
    return l;
}

static void test_lora_free(LoRAWeights *l, int n_layers) {
    lora_modules_free(l->q, n_layers); lora_modules_free(l->v, n_layers);
    lora_modules_free(l->down, n_layers);
}

static void test_forward_multi_mixed_lora(void) {
    tn_simd_init();
    Config cfg;
    TransformerWeights w;
    build_dense_ternary_model(&cfg, &w);
    LoRAWeights la = test_lora(&cfg, 10), lb = test_lora(&cfg, 40);
    const LoRAWeights *row_l[4] = { &la, NULL, &lb, &la };
    int tokens[4] = {5, 6, 2, 7}, pos[4] = {0, 0, 0, 0};
    RunState ref[4], mul[4];
    float want[4][D_VOCAB], base[D_VOCAB];
    for (int i = 0; i < 4; i++) {
        run_state_alloc(&ref[i], &cfg, cfg.seq_len); sw_init(&ref[i].sw, cfg.seq_len, 0);
        run_state_alloc(&mul[i], &cfg, cfg.seq_len); sw_init(&mul[i].sw, cfg.seq_len, 0);
        ref[i].active_lora = mul[i].active_lora = row_l[i];
        memcpy(want[i], transformer_forward(tokens[i], 0, &cfg, &w, &ref[i], NULL, NULL), sizeof(want[i]));
    }
    ref[3].active_lora = &lb;   /* the same token under the other adapter differs */
    memcpy(base, transformer_forward(tokens[3], 0, &cfg, &w, &ref[3], NULL, NULL), sizeof(base));
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, 4) == TN_OK, "scratch for 4 rows");
    RunState *st[4] = {&mul[0], &mul[1], &mul[2], &mul[3]};
    float got[4][D_VOCAB];
    TEST_ASSERT(transformer_forward_multi(tokens, pos, st, 4, &cfg, &w, &sb, NULL, NULL,
                                          (float *)got) == TN_OK, "mixed-adapter step");
    int ok = 1, differs = 0;
    for (int k = 0; k < 4; k++)
        for (int i = 0; i < D_VOCAB; i++)
            if (fabsf(want[k][i] - got[k][i]) > TOL) ok = 0;
    for (int i = 0; i < D_VOCAB; i++) if (fabsf(base[i] - want[3][i]) > 1e-4f) differs = 1;
    TEST_ASSERT(differs, "two adapters give different logits for one token");
    TEST_ASSERT(ok, "each row gets its own adapter's logits in a mixed step");
    spec_batch_scratch_free(&sb);
    for (int i = 0; i < 4; i++) { run_state_free(&ref[i]); run_state_free(&mul[i]); }
    test_lora_free(&la, cfg.n_layers); test_lora_free(&lb, cfg.n_layers);
    free_dense_ternary_model(&w);
}

/* Phase 23 (2026-10-19): one multi-sequence step == per-sequence sequential
 * forwards. Sequences A and B continue their own histories with one decode
 * row each while C prefills two tokens in the same step (rows sharing a state). */
static void test_forward_multi_matches_sequential(void) {
    tn_simd_init();
    Config cfg;
    TransformerWeights w;
    build_dense_ternary_model(&cfg, &w);
    RunState ref[3], mul[3];
    for (int i = 0; i < 3; i++) {
        run_state_alloc(&ref[i], &cfg, cfg.seq_len); sw_init(&ref[i].sw, cfg.seq_len, 0);
        run_state_alloc(&mul[i], &cfg, cfg.seq_len); sw_init(&mul[i].sw, cfg.seq_len, 0);
    }
    /* histories: A = {1, 4, 2}, B = {3}, C = {} */
    const int ha[3] = {1, 4, 2};
    for (int p = 0; p < 3; p++) {
        transformer_forward(ha[p], p, &cfg, &w, &ref[0], NULL, NULL);
        transformer_forward(ha[p], p, &cfg, &w, &mul[0], NULL, NULL);
    }
    transformer_forward(3, 0, &cfg, &w, &ref[1], NULL, NULL);
    transformer_forward(3, 0, &cfg, &w, &mul[1], NULL, NULL);

    float want[4][D_VOCAB];
    memcpy(want[0], transformer_forward(5, 3, &cfg, &w, &ref[0], NULL, NULL), sizeof(want[0]));
    memcpy(want[1], transformer_forward(6, 1, &cfg, &w, &ref[1], NULL, NULL), sizeof(want[1]));
    memcpy(want[2], transformer_forward(2, 0, &cfg, &w, &ref[2], NULL, NULL), sizeof(want[2]));
    memcpy(want[3], transformer_forward(7, 1, &cfg, &w, &ref[2], NULL, NULL), sizeof(want[3]));

    int tokens[4] = {5, 6, 2, 7}, pos[4] = {3, 1, 0, 1};
    RunState *st[4] = {&mul[0], &mul[1], &mul[2], &mul[2]};
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, 4) == TN_OK, "scratch for 4 rows");
    float got[4][D_VOCAB];
    TEST_ASSERT(transformer_forward_multi(tokens, pos, st, 4, &cfg, &w, &sb, NULL, NULL,
                                          (float *)got) == TN_OK, "multi-sequence step");
    int ok = 1;
    for (int k = 0; k < 4; k++)
        for (int i = 0; i < D_VOCAB; i++)
            if (fabsf(want[k][i] - got[k][i]) > TOL) ok = 0;
    TEST_ASSERT(ok, "each row equals its own sequence's sequential forward");
    /* The next step must see what the multi step wrote into each cache. */
    float w2[D_VOCAB], g2[D_VOCAB];
    memcpy(w2, transformer_forward(1, 4, &cfg, &w, &ref[0], NULL, NULL), sizeof(w2));
    int t1 = 1, p1 = 4;
    RunState *s1 = &mul[0];
    transformer_forward_multi(&t1, &p1, &s1, 1, &cfg, &w, &sb, NULL, NULL, g2);
    int ok2 = 1;
    for (int i = 0; i < D_VOCAB; i++) if (fabsf(w2[i] - g2[i]) > TOL) ok2 = 0;
    TEST_ASSERT(ok2, "KV written by a multi step is reused by the next step");
    int bad_pos = 99;
    TEST_ASSERT(transformer_forward_multi(&t1, &bad_pos, &s1, 1, &cfg, &w, &sb, NULL, NULL, g2)
                == TN_ERR_INVALID_ARGS, "position past the context refused");
    /* A caller's stop (row 2-32): the pass ends at the next layer, before
     * the head, so the logits buffer is left as it was. */
    atomic_int stop = 1;
    sb.abort = &stop;
    for (int i = 0; i < D_VOCAB; i++) g2[i] = -7.0f;
    TEST_ASSERT(transformer_forward_multi(&t1, &p1, &s1, 1, &cfg, &w, &sb, NULL, NULL, g2)
                == TN_ERR_INVALID_ARGS && g2[0] == -7.0f, "a set stop flag ends the pass");
    sb.abort = NULL;
    spec_batch_scratch_free(&sb);
    for (int i = 0; i < 3; i++) { run_state_free(&ref[i]); run_state_free(&mul[i]); }
    free_dense_ternary_model(&w);
}

/* ROADMAP 3.18, row 3-59: the BF16 classifier (an F16, BF16 or F32 head,
 * or a tied embedding in a type with no quantized head kernel) gives a row
 * the same logits whether the row has its step to itself or shares it: the
 * one-row head (transformer_forward) against the batched one
 * (transformer_forward_layers with no layers) at 3 rows and at 9, on a
 * pool and without one. dim 93 holds an AVX-512 chain, an 8-lane step and
 * a tail, and a vocabulary of 37 ends past the kernel's last 4-token tile.
 * Every backend: both run parallel_matmul_bf16_tokens. */
static void test_bf16_head_one_row_matches_batch(void) {
    tn_simd_init();
    enum { DIM = 93, VOCAB = 37, NR = 9 };
    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim = DIM; cfg.hidden_dim = 2 * DIM; cfg.n_layers = 1;
    cfg.n_heads = 1; cfg.n_kv_heads = 1; cfg.vocab_size = VOCAB; cfg.seq_len = 4;
    cfg.rms_norm_eps = 1e-5f; cfg.rope_theta = 10000.0f; cfg.rope_freq_scale = 1.0f;
    RunState s;
    TEST_ASSERT(run_state_alloc(&s, &cfg, cfg.seq_len) == TN_OK, "one-row state");
    sw_init(&s.sw, cfg.seq_len, 0);
    cfg.n_layers = 0;   /* the head alone; the state was sized for one layer */
    TransformerWeights w;
    memset(&w, 0, sizeof(w));
    static float norm[DIM];
    for (int i = 0; i < DIM; i++) norm[i] = 0.75f + 0.01f * (float)(i % 13);
    w.rms_final_weight = norm;
    static tn_u16 cls[VOCAB * DIM];
    for (int i = 0; i < VOCAB * DIM; i++) {
        const float f = (float)((i * 37 + 11) % 61 - 30) / 17.0f;
        uint32_t u;
        memcpy(&u, &f, sizeof(u));
        cls[i] = (tn_u16)(u >> 16);
    }
    w.wcls = cls;
    static float x[NR][DIM];
    for (int k = 0; k < NR; k++)
        for (int i = 0; i < DIM; i++) x[k][i] = (float)((k * 131 + i * 29) % 97) / 41.0f - 1.1f;
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, NR) == TN_OK, "scratch for 9 rows");
    int pos[NR] = { 0 };
    RunState *st[NR];
    for (int k = 0; k < NR; k++) st[k] = &s;
    ThreadPool *pools[2] = { NULL, threadpool_create(3) };
    static const int rows[2] = { 3, NR };
    int ok = 1;
    for (int p = 0; p < 2; p++)
        for (int r = 0; r < 2; r++) {
            static float batch[NR][VOCAB];
            ok &= transformer_forward_layers(NULL, &x[0][0], pos, st, rows[r], 0, 0, 1, NULL,
                                             &cfg, &w, &sb, NULL, pools[p],
                                             &batch[0][0]) == TN_OK;
            for (int k = 0; k < rows[r]; k++) {
                memcpy(s.x, x[k], sizeof(x[k]));
                const float *one = transformer_forward(-1, 0, &cfg, &w, &s, NULL, pools[p]);
                ok &= one && memcmp(one, batch[k], sizeof(batch[k])) == 0;
            }
        }
    TEST_ASSERT(ok, "a row's BF16-head logits alone == in a 3- and a 9-row step (bits)");
    threadpool_destroy(pools[1]);
    spec_batch_scratch_free(&sb);
    run_state_free(&s);
}

/* The tiled read phase (2026-12-02): a step of prompt rows reads each K and
 * V row once for a block of rows, and must give each row the bits it gets
 * alone. GQA shape (8 heads on 2 KV heads, head_dim 16): A prefills 70
 * rows after a 30-token history (blocks of 64 and 6), B one decode row, C
 * 9 rows from 0; unpooled, on a 2-thread pool (a KV group per item) and on
 * a 5-thread one (8 items are too few: a head per item); and A's KV paged
 * through blocks out of order. A score scaled
 * twice, a row reading a later row's key, or a block's rows written to
 * another block's outputs change the logits. */
static void test_tiled_rows_match_one_row(void) {
    tn_simd_init();
    enum { NA = 70, HA = 30, NC = 9, NR = NA + 1 + NC };
    Config cfg;
    TransformerWeights w;
    build_dense_ternary_model_shape(&cfg, &w, (DenseShape){ 128, 8, 2, 128 });
    RunState ref[3], mul[3], one[3];
    RunState *all[3] = { ref, mul, one };
    for (int a = 0; a < 3; a++)
        for (int i = 0; i < 3; i++) {
            run_state_alloc(&all[a][i], &cfg, cfg.seq_len);
            sw_init(&all[a][i].sw, cfg.seq_len, 0);
        }
    for (int a = 0; a < 3; a++) {
        for (int p = 0; p < HA; p++)
            transformer_forward((p * 5 + 1) % D_VOCAB, p, &cfg, &w, &all[a][0], NULL, NULL);
        transformer_forward(3, 0, &cfg, &w, &all[a][1], NULL, NULL);
    }
    int tokens[NR], pos[NR];
    RunState *st[NR], *st1[NR];
    for (int k = 0; k < NR; k++) {
        const int seq = k < NA ? 0 : k == NA ? 1 : 2;
        tokens[k] = (k * 3 + 2) % D_VOCAB;
        pos[k] = seq == 0 ? HA + k : seq == 1 ? 1 : k - NA - 1;
        st[k] = &mul[seq];
        st1[k] = &one[seq];
    }
    /* The single-token path (attn_one_head, not the rows path) as the
     * reference within TOL: the ternary projections round differently. */
    static float want[NR][D_VOCAB], got[NR][D_VOCAB], got1[NR][D_VOCAB];
    for (int k = 0; k < NR; k++)
        memcpy(want[k], transformer_forward(tokens[k], pos[k], &cfg, &w,
                                            &ref[st[k] - mul], NULL, NULL), sizeof(want[k]));
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, NR) == TN_OK, "scratch for 80 rows");
    /* Paged: A's KV through a table of 8-position blocks out of order, so
     * the read phase's runs of rows end at block edges. */
    KvPool pool;
    const KvPoolSpec ps16 = { 0, 16, 8, KV_TYPE_F32, NULL, 0 };
    TEST_ASSERT(kv_pool_create(&pool, &cfg, &ps16) == TN_OK,
                "pool of 16 blocks of 8");
    static const int tab[16] = { 9, 2, 14, 0, 7, 11, 3, 15, 5, 12, 1, 8, 13, 4, 10, 6 };
    RunState pg;
    run_state_alloc_ex(&pg, &cfg, cfg.seq_len, true);
    sw_init(&pg.sw, cfg.seq_len, 0);
    kv_pool_attach(&pool, &pg, tab);
    for (int p = 0; p < HA; p++)
        transformer_forward((p * 5 + 1) % D_VOCAB, p, &cfg, &w, &pg, NULL, NULL);
    RunState *stp[NR];
    for (int k = 0; k < NR; k++) stp[k] = st[k] == &mul[0] ? &pg : st[k];
    static float gotp[NR][D_VOCAB];
    TEST_ASSERT(transformer_forward_multi(tokens, pos, stp, NR, &cfg, &w, &sb, NULL, NULL,
                                          (float *)gotp) == TN_OK, "paged 80-row step");
    ThreadPool *pools[3] = { NULL, threadpool_create(2), threadpool_create(5) };
    static const char *const what[3] = {
        "80 rows in one step == the rows one per step (bits)",
        "80 rows in one step == the rows one per step (bits; 2-thread pool)",
        "80 rows in one step == the rows one per step (bits; 5 threads, a head per item)" };
    const int min_ctx0 = attn_parallel_min_ctx_get();
    for (int pass = 0; pass < 3; pass++) {
        ThreadPool *tp = pools[pass];
        if (pass) attn_parallel_min_ctx_set(1);
        int ok = transformer_forward_multi(tokens, pos, st, NR, &cfg, &w, &sb, NULL, tp,
                                           (float *)got) == TN_OK;
        for (int k = 0; k < NR; k++)
            ok &= transformer_forward_multi(&tokens[k], &pos[k], &st1[k], 1, &cfg, &w, &sb, NULL,
                                            tp, got1[k]) == TN_OK;
        TEST_ASSERT(ok && memcmp(got, got1, sizeof(got)) == 0, what[pass]);
        int within = 1;
        for (int k = 0; k < NR; k++)
            for (int i = 0; i < D_VOCAB; i++)
                if (fabsf(want[k][i] - got[k][i]) > TOL) within = 0;
        TEST_ASSERT(within, "each of the 80 rows equals its single-token forward");
        if (pass == 0)
            TEST_ASSERT(memcmp(gotp, got, sizeof(got)) == 0,
                        "80 rows with A's KV paged == contiguous (bits)");
    }
    attn_parallel_min_ctx_set(min_ctx0);
    threadpool_destroy(pools[1]);
    threadpool_destroy(pools[2]);
    spec_batch_scratch_free(&sb);
    run_state_free(&pg);
    kv_pool_free(&pool);
    for (int a = 0; a < 3; a++)
        for (int i = 0; i < 3; i++) run_state_free(&all[a][i]);
    free_dense_ternary_model(&w);
}

/* A prompt chunk wide enough for the pooled row steps (math/act_rows.h's
 * gate: the norms, the q/k bias and RoPE, and one sequence's KV stores go
 * over the pool from 32k floats): 136 rows of one sequence at dim 512 and
 * kv_dim 256, after a 9-position history, in one step on 1, 2 and 5
 * threads == the rows one per step (where none of it pools), bit for bit,
 * logits and KV both, with an F32 and an 8-bit cache (the KV store's two
 * paths). */
static void test_pooled_rows_match_one_row(void) {
    tn_simd_init();
    enum { H = 9, NR = 136, DIM = 512, SEQ = 160 };
    Config cfg;
    TransformerWeights w;
    build_dense_ternary_model_shape(&cfg, &w, (DenseShape){ DIM, 8, 4, SEQ });
    const int kv_dim = config_kv_dim(&cfg);
    ThreadPool *pools[3] = { NULL, threadpool_create(2), threadpool_create(5) };
    TEST_ASSERT(tn_act_rows_pooled(pools[2], DIM, NR) && tn_act_rows_pooled(pools[2], kv_dim, NR),
                "the case crosses the pool gate");
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, NR) == TN_OK, "scratch for 136 rows");
    int tokens[NR], pos[NR];
    for (int k = 0; k < NR; k++) { tokens[k] = (k * 3 + 2) % D_VOCAB; pos[k] = H + k; }
    static float want[NR][D_VOCAB], got[NR][D_VOCAB];
    RunState one, mul;
    int ok = 1;
    for (int pass = 0; pass < 6; pass++) {
        KVStrategyOptions ko;
        memset(&ko, 0, sizeof(ko));
        ko.kv_type = pass < 3 ? KV_TYPE_F32 : KV_TYPE_I8;
        kv_strategy_set_options(&ko);
        RunState *both[2] = { &one, &mul };
        for (int i = 0; i < 2; i++) {
            run_state_alloc(both[i], &cfg, SEQ);
            sw_init(&both[i]->sw, SEQ, 0);
            for (int p = 0; p < H; p++)
                transformer_forward((p * 5 + 1) % D_VOCAB, p, &cfg, &w, both[i], NULL, NULL);
        }
        RunState *st[NR];
        for (int k = 0; k < NR; k++) st[k] = &mul;
        RunState *s1 = &one;
        for (int k = 0; k < NR; k++)
            ok &= transformer_forward_multi(&tokens[k], &pos[k], &s1, 1, &cfg, &w, &sb, NULL,
                                            NULL, want[k]) == TN_OK;
        ok &= transformer_forward_multi(tokens, pos, st, NR, &cfg, &w, &sb, NULL, pools[pass % 3],
                                        (float *)got) == TN_OK;
        ok &= memcmp(want, got, sizeof(got)) == 0;
        const size_t rows = (size_t)cfg.n_layers * cfg.n_kv_heads * SEQ;
        if (mul.kv_type == KV_TYPE_F32) {
            const size_t kv = rows * config_head_dim(&cfg) * sizeof(float);
            ok &= memcmp(one.key_cache, mul.key_cache, kv) == 0 &&
                  memcmp(one.value_cache, mul.value_cache, kv) == 0;
        } else {
            const size_t q = rows * (size_t)mul.kv_row_bytes;
            const size_t sc = rows * (size_t)mul.kv_row_scales * sizeof(float);
            ok &= pass >= 3 && memcmp(one.key_cache_q, mul.key_cache_q, q) == 0 &&
                  memcmp(one.value_cache_q, mul.value_cache_q, q) == 0 &&
                  memcmp(one.key_scale, mul.key_scale, sc) == 0 &&
                  memcmp(one.value_scale, mul.value_scale, sc) == 0;
        }
        run_state_free(&one);
        run_state_free(&mul);
    }
    kv_strategy_set_options(NULL);
    TEST_ASSERT(ok, "136 rows of one sequence pooled (1, 2, 5 threads; F32 and i8 KV) == "
                    "one per step (bits)");
    threadpool_destroy(pools[1]);
    threadpool_destroy(pools[2]);
    spec_batch_scratch_free(&sb);
    free_dense_ternary_model(&w);
}

/* The tiled prompt attention's block plan on every pool size up to 192
 * threads (a c7i.48xlarge): a head per item fills the pool (or makes the
 * most blocks of 8 rows), a whole group per item gives two items a thread
 * whenever one-row blocks would (else rows_read_tiled falls back to a head
 * per item, which reads K and V once a head: review w8-cpuk-5b, F5), and
 * the pool's scratch stays within 128 MiB unless a block is one row.
 * Qwen2.5-7B (28 heads, 7 a KV head, 128 wide) and SmolLM2-135M (9, 3,
 * 64), a 128- and a 37-row run, 1k and 32k positions. */
static void test_tile_rows_fill_the_pool(void) {
    static const int shape[2][3] = { { 28, 7, 128 }, { 9, 3, 64 } };
    static const int rows[2] = { 128, 37 }, pos[2] = { 1024, 32640 };
    int bad_items = 0, bad_group = 0, bad_bytes = 0;
    for (int m = 0; m < 2; m++)
        for (int n = 0; n < 2; n++)
            for (int p = 0; p < 2; p++)
                for (int t = 1; t <= 192; t++)
                    for (int g = 1; g <= shape[m][1]; g += shape[m][1] - 1) {
                        const int H = shape[m][0], hd = shape[m][2], nr = rows[n];
                        const size_t ld = (size_t)pos[p] + (size_t)nr + 16;
                        const int r = attention_tile_rows(ld, hd, g, H, nr, t);
                        const int items = (nr + r - 1) / r * (H / g);
                        const double bytes = (double)t * r * g * (double)(ld + 2 * hd) * 4;
                        if (g == 1 && items < t && items < H * (nr / 8)) bad_items++;
                        if (g > 1 && t > 1 && items < 2 * t && nr * (H / g) >= 2 * t)
                            bad_group++;
                        if (r > 1 && bytes > 128.0 * 1024 * 1024) bad_bytes++;
                    }
    TEST_ASSERT(bad_items == 0, "a head per item fills every pool up to 192 threads");
    TEST_ASSERT(bad_group == 0, "a group per item gives two items a thread where rows allow");
    TEST_ASSERT(bad_bytes == 0, "the prompt attention's scratch stays within 128 MiB a pool");
}


/* ROADMAP 3.3a (2026-11-17): attention through a block table gives the
 * same bits as the contiguous cache, single-token and multi-row, with the
 * tables' blocks out of order and interleaved between two sequences; F32
 * and --kv-type i8 rows. */
static void paged_matches_contiguous(int kv_type) {
    tn_simd_init();
    KVStrategyOptions ko;
    memset(&ko, 0, sizeof(ko));
    ko.kv_type = kv_type;
    kv_strategy_set_options(&ko);   /* the contiguous states' row format */
    Config cfg;
    TransformerWeights w;
    build_dense_ternary_model(&cfg, &w);
    KvPool pool;
    TEST_ASSERT(kv_pool_create(&pool, &cfg, &(KvPoolSpec){ 0, 8, 4, kv_type, NULL, 0 }) == TN_OK,
                "pool of 8 blocks of 4");
    static const int tab[2][4] = { { 6, 1, 3, 0 }, { 2, 7, 5, 4 } };
    RunState ref[2], pg[2];
    for (int i = 0; i < 2; i++) {
        run_state_alloc(&ref[i], &cfg, cfg.seq_len); sw_init(&ref[i].sw, cfg.seq_len, 0);
        run_state_alloc_ex(&pg[i], &cfg, cfg.seq_len, true); sw_init(&pg[i].sw, cfg.seq_len, 0);
        kv_pool_attach(&pool, &pg[i], tab[i]);
    }
    int same = 1;
    /* Single-token path: 6 positions each, crossing a block boundary. */
    for (int p = 0; p < 6; p++)
        for (int i = 0; i < 2; i++) {
            int t = (p * 3 + i) % D_VOCAB;
            float a[D_VOCAB], b[D_VOCAB];
            memcpy(a, transformer_forward(t, p, &cfg, &w, &ref[i], NULL, NULL), sizeof(a));
            memcpy(b, transformer_forward(t, p, &cfg, &w, &pg[i], NULL, NULL), sizeof(b));
            if (memcmp(a, b, sizeof(a)) != 0) same = 0;
        }
    TEST_ASSERT(same, "single-token forward through a block table: same bits");
    /* Row path: a 3-row chunk of sequence 0 and one row of sequence 1. */
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, 4) == TN_OK, "scratch for 4 rows");
    int tokens[4] = { 5, 6, 1, 2 }, pos[4] = { 6, 7, 8, 6 };
    RunState *sr[4] = { &ref[0], &ref[0], &ref[0], &ref[1] };
    RunState *sp[4] = { &pg[0], &pg[0], &pg[0], &pg[1] };
    float a[4][D_VOCAB], b[4][D_VOCAB];
    TEST_ASSERT(transformer_forward_multi(tokens, pos, sr, 4, &cfg, &w, &sb, NULL, NULL,
                                          (float *)a) == TN_OK, "contiguous multi step");
    TEST_ASSERT(transformer_forward_multi(tokens, pos, sp, 4, &cfg, &w, &sb, NULL, NULL,
                                          (float *)b) == TN_OK, "paged multi step");
    TEST_ASSERT(memcmp(a, b, sizeof(a)) == 0, "multi-row forward through block tables: same bits");
    spec_batch_scratch_free(&sb);
    for (int i = 0; i < 2; i++) { run_state_free(&ref[i]); run_state_free(&pg[i]); }
    kv_pool_free(&pool);
    free_dense_ternary_model(&w);
    kv_strategy_set_options(NULL);
}

static void test_paged_matches_contiguous(void) { paged_matches_contiguous(KV_TYPE_F32); }
static void test_paged_matches_contiguous_i8(void) { paged_matches_contiguous(KV_TYPE_I8); }

/* ── MLA ternary synthetic model ─────────────────────────────────────── */

#define M_DIM 16
#define M_HIDDEN 32
#define M_LAYERS 2
#define M_HEADS 2
#define M_KV_HEADS 2
#define M_NOPE 4
#define M_ROPE 4
#define M_LORA 6
#define M_VDIM 4
#define M_VOCAB 8
#define M_SEQ 16

static void build_mla_ternary_model(Config *cfg, TransformerWeights *w, MoEConfig *mc) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = M_DIM;
    cfg->hidden_dim = M_HIDDEN;
    cfg->n_layers = M_LAYERS;
    cfg->n_heads = M_HEADS;
    cfg->n_kv_heads = M_KV_HEADS;
    cfg->vocab_size = M_VOCAB;
    cfg->seq_len = M_SEQ;
    cfg->rms_norm_eps = 1e-5f;
    cfg->rope_freq_scale = 1.0f;
    cfg->rope_theta = 10000.0f;
    cfg->rope_yarn_attn_factor = 1.0f;

    moe_config_init_dense(mc);
    mc->has_mla = 1;
    mc->qk_nope_head_dim = M_NOPE;
    mc->qk_rope_head_dim = M_ROPE;
    mc->kv_lora_rank = M_LORA;
    mc->v_head_dim = M_VDIM;
    /* is_moe must be true for moe_weights_alloc() to allocate the mla_*
     * pointer arrays (see src/core/moe_weights.c) -- first_k_dense_replace
     * covers the one layer so ffn_forward_batch takes the dense path,
     * keeping this test focused on MLA *attention* batching alone. */
    mc->is_moe = true;
    mc->first_k_dense_replace = M_LAYERS;

    memset(w, 0, sizeof(*w));
    weights_alloc_pointers(w, cfg);
    TEST_ASSERT(moe_weights_alloc(w, cfg, mc) == TN_OK, "moe_weights_alloc (MLA arrays)");
    w->layers_are_ternary = true;

    const int q_rows = M_HEADS * (M_NOPE + M_ROPE);
    const int kva_rows = M_LORA + M_ROPE;
    const int kvb_rows = M_KV_HEADS * (M_NOPE + M_VDIM);

    w->token_embedding_table = (tn_u16 *)calloc((size_t)M_VOCAB * M_DIM, sizeof(tn_u16));
    fill_pattern_bf16(w->token_embedding_table, (size_t)M_VOCAB * M_DIM, 1);

    for (int l = 0; l < M_LAYERS; l++) {
        w->mla_wq[l]    = (tn_i8 *)make_packed_ternary(q_rows, M_DIM, 111 + l);
        w->mla_sq[l]    = 1.0f;
        w->mla_wkv_a[l] = (tn_i8 *)make_packed_ternary(kva_rows, M_DIM, 222 + l);
        w->mla_skv_a[l] = 1.0f;
        w->mla_wkv_b[l] = (tn_i8 *)make_packed_ternary(kvb_rows, M_LORA, 333 + l);
        w->mla_skv_b[l] = 1.0f;

        w->wo[l] = (tn_i8 *)make_packed_ternary(M_DIM, M_HEADS * M_VDIM, 444 + l);
        w->so[l] = 1.0f;

        /* Dense FFN (first_k_dense_replace covers this layer) */
        w->w1[l] = (tn_i8 *)make_packed_ternary(M_HIDDEN, M_DIM, 555 + l);
        w->s1[l] = 1.0f;
        w->w3[l] = (tn_i8 *)make_packed_ternary(M_HIDDEN, M_DIM, 666 + l);
        w->s3[l] = 1.0f;
        w->w2[l] = (tn_i8 *)make_packed_ternary(M_DIM, M_HIDDEN, 777 + l);
        w->s2[l] = 1.0f;

        w->rms_att_weight[l] = (float *)malloc(M_DIM * sizeof(float));
        fill_ones(w->rms_att_weight[l], M_DIM);
        w->rms_ffn_weight[l] = (float *)malloc(M_DIM * sizeof(float));
        fill_ones(w->rms_ffn_weight[l], M_DIM);
        w->rms_attn_sub_norm[l] = (float *)malloc(M_LORA * sizeof(float));
        fill_ones(w->rms_attn_sub_norm[l], M_LORA);
    }

    w->rms_final_weight = (float *)malloc(M_DIM * sizeof(float));
    fill_ones(w->rms_final_weight, M_DIM);

    w->wcls = (tn_u16 *)calloc((size_t)M_VOCAB * M_DIM, sizeof(tn_u16));
    fill_pattern_bf16(w->wcls, (size_t)M_VOCAB * M_DIM, 99);
}

static void free_mla_ternary_model(TransformerWeights *w, const MoEConfig *mc) {
    free(w->token_embedding_table);
    for (int l = 0; l < M_LAYERS; l++) {
        free(w->mla_wq[l]); free(w->mla_wkv_a[l]); free(w->mla_wkv_b[l]);
        free(w->wo[l]); free(w->w1[l]); free(w->w2[l]); free(w->w3[l]);
        free(w->rms_att_weight[l]); free(w->rms_ffn_weight[l]); free(w->rms_attn_sub_norm[l]);
    }
    free(w->rms_final_weight);
    free(w->wcls);
    moe_weights_free(w, mc);
    weights_free_pointers(w);
}

static void test_mla_batch_matches_sequential(void) {
    tn_simd_init();

    Config cfg;
    TransformerWeights w;
    MoEConfig mc;
    build_mla_ternary_model(&cfg, &w, &mc);

    const int n_tokens = 3;
    int tokens[3] = {1, 4, 2};

    RunState s_ref;
    TEST_ASSERT(run_state_alloc(&s_ref, &cfg, cfg.seq_len) == TN_OK, "MLA ref run_state_alloc");
    TEST_ASSERT(mla_run_state_alloc(&s_ref, &cfg, &mc, cfg.seq_len) == TN_OK, "MLA ref mla_run_state_alloc");
    sw_init(&s_ref.sw, cfg.seq_len, 0);
    float logits_ref[3][M_VOCAB];
    for (int k = 0; k < n_tokens; k++) {
        float *lg = transformer_forward(tokens[k], k, &cfg, &w, &s_ref, &mc, NULL);
        memcpy(logits_ref[k], lg, M_VOCAB * sizeof(float));
    }

    RunState s_batch;
    TEST_ASSERT(run_state_alloc(&s_batch, &cfg, cfg.seq_len) == TN_OK, "MLA batch run_state_alloc");
    TEST_ASSERT(mla_run_state_alloc(&s_batch, &cfg, &mc, cfg.seq_len) == TN_OK, "MLA batch mla_run_state_alloc");
    sw_init(&s_batch.sw, cfg.seq_len, 0);
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, n_tokens) == TN_OK, "MLA spec_batch_scratch_alloc");

    float logits_batch[3][M_VOCAB];
    TernaryError err = transformer_forward_batch(tokens, 0, n_tokens, &cfg, &w,
                                                  &s_batch, &sb, &mc, NULL,
                                                  (float *)logits_batch);
    TEST_ASSERT(err == TN_OK, "transformer_forward_batch returns TN_OK for MLA model");

    int all_match = 1;
    for (int k = 0; k < n_tokens; k++) {
        for (int i = 0; i < M_VOCAB; i++) {
            if (fabsf(logits_ref[k][i] - logits_batch[k][i]) > TOL) all_match = 0;
        }
    }
    TEST_ASSERT(all_match, "MLA batched forward matches N sequential forward calls");
    TEST_ASSERT(transformer_forward_multi_supported(&w, &mc), "MLA runs batched");

    spec_batch_scratch_free(&sb);
    mla_run_state_free(&s_ref, cfg.n_layers);
    run_state_free(&s_ref);
    mla_run_state_free(&s_batch, cfg.n_layers);
    run_state_free(&s_batch);
    free_mla_ternary_model(&w, &mc);
}

/* The split MLA layout under --kv-type i8 (2026-12-03): its forward writes
 * F32 rows through key_cache, so the state keeps an F32 cache whatever
 * --kv-type says, as kv_strategy_bytes_per_token counts it. A quantized
 * generic cache left key_cache NULL, and the first forward crashed. The
 * logits equal an F32 state's. */
static void test_mla_split_kv_type_i8(void) {
    tn_simd_init();
    Config cfg;
    TransformerWeights w;
    MoEConfig mc;
    build_mla_ternary_model(&cfg, &w, &mc);
    const int tokens[3] = {1, 4, 2};
    float want[3][M_VOCAB], got[3][M_VOCAB];
    for (int pass = 0; pass < 2; pass++) {
        KVStrategyOptions ko;
        memset(&ko, 0, sizeof(ko));
        ko.kv_type = pass ? KV_TYPE_I8 : KV_TYPE_F32;
        kv_strategy_set_options(&ko);
        RunState s;
        TEST_ASSERT(run_state_alloc_model(&s, &cfg, &mc, cfg.seq_len) == TN_OK,
                    "split MLA state");
        TEST_ASSERT(s.key_cache && s.value_cache && s.kv_type == KV_TYPE_F32,
                    "split MLA keeps an F32 cache whatever --kv-type says");
        sw_init(&s.sw, cfg.seq_len, 0);
        for (int k = 0; k < 3 && s.key_cache; k++)
            memcpy(pass ? got[k] : want[k],
                   transformer_forward(tokens[k], k, &cfg, &w, &s, &mc, NULL),
                   M_VOCAB * sizeof(float));
        run_state_free_model(&s, &cfg, &mc);
    }
    TEST_ASSERT(memcmp(want, got, sizeof(want)) == 0, "--kv-type i8 gives the F32 logits");
    kv_strategy_set_options(NULL);
    free_mla_ternary_model(&w, &mc);
}

/* Split-layout MLA on the batch core's block pool (2026-12-03, ROADMAP
 * 3.3): k_nope, v and the rope key (the pool's extra head) through two
 * scrambled block tables give the contiguous caches' bits, token by token
 * across a block boundary and in a multi-row step. A rope key written into
 * a model head's row, or read through the contiguous index, changes them. */
static void test_mla_paged_matches_contiguous(void) {
    tn_simd_init();
    Config cfg;
    TransformerWeights w;
    MoEConfig mc;
    build_mla_ternary_model(&cfg, &w, &mc);
    KvPool pool;
    KvPoolSpec ps = { 0, 8, 4, KV_TYPE_I8, NULL, 0 };
    KvPoolShape shape = { 0, 0, 0, 0 };
    kv_pool_shape_for(&cfg, &mc, &ps, &shape);
    TEST_ASSERT(ps.kv_type == KV_TYPE_F32 && shape.n_kv_heads == M_KV_HEADS + 1 &&
                    kv_pool_create_shaped(&pool, &cfg, &ps, &shape) == TN_OK,
                "F32 pool of 8 blocks of 4, a head more for the rope key");
    TEST_ASSERT_EQ((long long)kv_pool_bytes_per_pos(&pool),
                   (long long)kv_strategy_bytes_per_token(&cfg, &mc),
                   "the KV budget counts the pool's bytes per position");
    static const int tab[2][4] = { { 6, 1, 3, 0 }, { 2, 7, 5, 4 } };
    RunState ref[2], pg[2];
    for (int i = 0; i < 2; i++) {
        TEST_ASSERT(run_state_alloc_model(&ref[i], &cfg, &mc, cfg.seq_len) == TN_OK, "ref state");
        TEST_ASSERT(run_state_alloc_ex(&pg[i], &cfg, cfg.seq_len, true) == TN_OK &&
                    mla_run_state_alloc_ex(&pg[i], &cfg, &mc, cfg.seq_len, 0) == TN_OK &&
                    !pg[i].k_rope_cache,
                    "paged state without caches of its own");
        kv_pool_attach(&pool, &pg[i], tab[i]);
        sw_init(&ref[i].sw, cfg.seq_len, 0);
        sw_init(&pg[i].sw, cfg.seq_len, 0);
    }
    int same = 1;
    for (int p = 0; p < 6; p++)
        for (int i = 0; i < 2; i++) {
            int t = (p * 3 + i) % M_VOCAB;
            float a[M_VOCAB], b[M_VOCAB];
            memcpy(a, transformer_forward(t, p, &cfg, &w, &ref[i], &mc, NULL), sizeof(a));
            memcpy(b, transformer_forward(t, p, &cfg, &w, &pg[i], &mc, NULL), sizeof(b));
            if (memcmp(a, b, sizeof(a)) != 0) same = 0;
        }
    TEST_ASSERT(same, "MLA single-token forward through a block table: same bits");
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, 4) == TN_OK, "scratch for 4 rows");
    int tokens[4] = { 5, 0, 1, 2 }, pos[4] = { 6, 7, 8, 6 };
    RunState *sr[4] = { &ref[0], &ref[0], &ref[0], &ref[1] };
    RunState *sp[4] = { &pg[0], &pg[0], &pg[0], &pg[1] };
    float a[4][M_VOCAB], b[4][M_VOCAB];
    TEST_ASSERT(transformer_forward_multi(tokens, pos, sr, 4, &cfg, &w, &sb, &mc, NULL,
                                          (float *)a) == TN_OK, "contiguous MLA multi step");
    TEST_ASSERT(transformer_forward_multi(tokens, pos, sp, 4, &cfg, &w, &sb, &mc, NULL,
                                          (float *)b) == TN_OK, "paged MLA multi step");
    TEST_ASSERT(memcmp(a, b, sizeof(a)) == 0,
                "MLA multi-row forward through block tables: same bits");
    spec_batch_scratch_free(&sb);
    for (int i = 0; i < 2; i++) {
        run_state_free_model(&ref[i], &cfg, &mc);
        run_state_free_model(&pg[i], &cfg, &mc);
    }
    kv_pool_free(&pool);
    free_mla_ternary_model(&w, &mc);
}

/* MLA rows from several sequences in one step (2026-11-17, ROADMAP 3.1):
 * A and B decode one row each on their own histories while C prefills two
 * tokens in the same step. Against each sequence's own sequential forward
 * the fixture's ternary projections round differently (batched kernel), so
 * that comparison takes TOL; against the same rows one per call it is bits,
 * unpooled and on a 2-thread pool with the read phase pooled. A row that
 * reads states[0]'s cache, C's second row missing its first, or a head
 * scored into another thread's slice changes the logits. */
static void test_mla_multi_matches_sequential(void) {
    tn_simd_init();
    Config cfg;
    TransformerWeights w;
    MoEConfig mc;
    build_mla_ternary_model(&cfg, &w, &mc);
    enum { NS = 3 };
    RunState ref[NS], mul[NS], one[NS];
    RunState *all[3] = { ref, mul, one };
    for (int a = 0; a < 3; a++)
        for (int i = 0; i < NS; i++) {
            TEST_ASSERT(run_state_alloc_model(&all[a][i], &cfg, &mc, cfg.seq_len) == TN_OK,
                        "MLA state (run_state_alloc_model)");
            sw_init(&all[a][i].sw, cfg.seq_len, 0);
        }
    const int ha[3] = {1, 4, 2};
    for (int a = 0; a < 3; a++) {
        for (int p = 0; p < 3; p++) transformer_forward(ha[p], p, &cfg, &w, &all[a][0], &mc, NULL);
        transformer_forward(3, 0, &cfg, &w, &all[a][1], &mc, NULL);
    }
    float want[4][M_VOCAB];
    memcpy(want[0], transformer_forward(5, 3, &cfg, &w, &ref[0], &mc, NULL), sizeof(want[0]));
    memcpy(want[1], transformer_forward(0, 1, &cfg, &w, &ref[1], &mc, NULL), sizeof(want[1]));
    memcpy(want[2], transformer_forward(2, 0, &cfg, &w, &ref[2], &mc, NULL), sizeof(want[2]));
    memcpy(want[3], transformer_forward(6, 1, &cfg, &w, &ref[2], &mc, NULL), sizeof(want[3]));

    int tokens[4] = {5, 0, 2, 6}, pos[4] = {3, 1, 0, 1};
    RunState *st[4] = {&mul[0], &mul[1], &mul[2], &mul[2]};
    RunState *st1[4] = {&one[0], &one[1], &one[2], &one[2]};
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, 4) == TN_OK, "scratch for 4 rows");
    float got[4][M_VOCAB], got1[4][M_VOCAB];
    TEST_ASSERT(transformer_forward_multi(tokens, pos, st, 4, &cfg, &w, &sb, &mc, NULL,
                                          (float *)got) == TN_OK, "MLA multi-sequence step");
    int ok = 1;
    for (int k = 0; k < 4; k++)
        for (int i = 0; i < M_VOCAB; i++)
            if (fabsf(want[k][i] - got[k][i]) > TOL) ok = 0;
    TEST_ASSERT(ok, "each MLA row equals its own sequence's sequential forward");
    ThreadPool *tp2 = threadpool_create(2);
    const int min_ctx0 = attn_parallel_min_ctx_get();
    for (int pass = 0; pass < 2; pass++) {
        ThreadPool *tp = pass ? tp2 : NULL;
        if (pass) attn_parallel_min_ctx_set(1);
        float g4[4][M_VOCAB];
        int one_ok = transformer_forward_multi(tokens, pos, st, 4, &cfg, &w, &sb, &mc, tp,
                                               (float *)g4) == TN_OK;
        for (int k = 0; k < 4; k++)
            one_ok &= transformer_forward_multi(&tokens[k], &pos[k], &st1[k], 1, &cfg, &w, &sb,
                                                &mc, tp, got1[k]) == TN_OK;
        TEST_ASSERT(one_ok && memcmp(g4, got1, sizeof(g4)) == 0 && memcmp(g4, got, sizeof(g4)) == 0,
                    pass ? "a 4-row MLA step == the rows one per step (bits; 2-thread pool)"
                         : "a 4-row MLA step == the rows one per step (bits)");
    }
    attn_parallel_min_ctx_set(min_ctx0);
    threadpool_destroy(tp2);
    float w2[M_VOCAB], g2[M_VOCAB];
    memcpy(w2, transformer_forward(1, 4, &cfg, &w, &ref[0], &mc, NULL), sizeof(w2));
    memcpy(g2, transformer_forward(1, 4, &cfg, &w, &mul[0], &mc, NULL), sizeof(g2));
    int ok2 = 1;
    for (int i = 0; i < M_VOCAB; i++) if (fabsf(w2[i] - g2[i]) > TOL) ok2 = 0;
    TEST_ASSERT(ok2, "MLA KV a multi step wrote is what a later single-row step reads");
    spec_batch_scratch_free(&sb);
    for (int a = 0; a < 3; a++)
        for (int i = 0; i < NS; i++) run_state_free_model(&all[a][i], &cfg, &mc);
    free_mla_ternary_model(&w, &mc);
}

/* ── Qwen3-MoE (QK-norm) ternary synthetic model — attention only ──────── */

#define Q3_DIM 8
#define Q3_HIDDEN 8
#define Q3_LAYERS 1
#define Q3_HEADS 2
#define Q3_KV_HEADS 1
#define Q3_HEAD_DIM 8   /* wider than Q3_DIM / Q3_HEADS (4), as Qwen3-30B-A3B's heads are */
#define Q3_VOCAB 6
#define Q3_SEQ 16

static void build_qwen3moe_ternary_model(Config *cfg, TransformerWeights *w, MoEConfig *mc) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = Q3_DIM;
    cfg->hidden_dim = Q3_HIDDEN;
    cfg->n_layers = Q3_LAYERS;
    cfg->n_heads = Q3_HEADS;
    cfg->n_kv_heads = Q3_KV_HEADS;
    cfg->vocab_size = Q3_VOCAB;
    cfg->seq_len = Q3_SEQ;
    cfg->rms_norm_eps = 1e-5f;
    cfg->rope_freq_scale = 1.0f;
    cfg->rope_theta = 10000.0f;
    cfg->rope_yarn_attn_factor = 1.0f;

    moe_config_init_dense(mc);
    mc->has_qk_norm = 1;
    mc->attn_head_dim = Q3_HEAD_DIM;
    /* is_moe left false: dense FFN, keeping this test focused on
     * QK-norm attention batching alone (mirrors the MLA test's approach). */

    memset(w, 0, sizeof(*w));
    weights_alloc_pointers(w, cfg);
    w->layers_are_ternary = true;

    int q_width = Q3_HEADS * Q3_HEAD_DIM;
    int kv_width = Q3_KV_HEADS * Q3_HEAD_DIM;

    w->token_embedding_table = (tn_u16 *)calloc((size_t)Q3_VOCAB * Q3_DIM, sizeof(tn_u16));
    fill_pattern_bf16(w->token_embedding_table, (size_t)Q3_VOCAB * Q3_DIM, 1);

    for (int l = 0; l < Q3_LAYERS; l++) {
        w->wq[l] = (tn_i8 *)make_packed_ternary(q_width, Q3_DIM, 11 + l);
        w->sq[l] = 1.0f;
        w->wk[l] = (tn_i8 *)make_packed_ternary(kv_width, Q3_DIM, 22 + l);
        w->sk[l] = 1.0f;
        w->wv[l] = (tn_i8 *)make_packed_ternary(kv_width, Q3_DIM, 33 + l);
        w->sv[l] = 1.0f;
        w->wo[l] = (tn_i8 *)make_packed_ternary(Q3_DIM, q_width, 44 + l);
        w->so[l] = 1.0f;

        w->w1[l] = (tn_i8 *)make_packed_ternary(Q3_HIDDEN, Q3_DIM, 55 + l);
        w->s1[l] = 1.0f;
        w->w3[l] = (tn_i8 *)make_packed_ternary(Q3_HIDDEN, Q3_DIM, 66 + l);
        w->s3[l] = 1.0f;
        w->w2[l] = (tn_i8 *)make_packed_ternary(Q3_DIM, Q3_HIDDEN, 77 + l);
        w->s2[l] = 1.0f;

        w->rms_att_weight[l] = (float *)malloc(Q3_DIM * sizeof(float));
        fill_ones(w->rms_att_weight[l], Q3_DIM);
        w->rms_ffn_weight[l] = (float *)malloc(Q3_DIM * sizeof(float));
        fill_ones(w->rms_ffn_weight[l], Q3_DIM);

        w->qwen3moe_attn_q_norm[l] = (float *)malloc(Q3_HEAD_DIM * sizeof(float));
        fill_ones(w->qwen3moe_attn_q_norm[l], Q3_HEAD_DIM);
        w->qwen3moe_attn_k_norm[l] = (float *)malloc(Q3_HEAD_DIM * sizeof(float));
        fill_ones(w->qwen3moe_attn_k_norm[l], Q3_HEAD_DIM);
    }

    w->rms_final_weight = (float *)malloc(Q3_DIM * sizeof(float));
    fill_ones(w->rms_final_weight, Q3_DIM);

    w->wcls = (tn_u16 *)calloc((size_t)Q3_VOCAB * Q3_DIM, sizeof(tn_u16));
    fill_pattern_bf16(w->wcls, (size_t)Q3_VOCAB * Q3_DIM, 99);
}

static void free_qwen3moe_ternary_model(TransformerWeights *w) {
    free(w->token_embedding_table);
    for (int l = 0; l < Q3_LAYERS; l++) {
        free(w->wq[l]); free(w->wk[l]); free(w->wv[l]); free(w->wo[l]);
        free(w->w1[l]); free(w->w2[l]); free(w->w3[l]);
        free(w->rms_att_weight[l]); free(w->rms_ffn_weight[l]);
        free(w->qwen3moe_attn_q_norm[l]); free(w->qwen3moe_attn_k_norm[l]);
    }
    free(w->rms_final_weight);
    free(w->wcls);
    weights_free_pointers(w);
}

static void test_qwen3moe_batch_matches_sequential(void) {
    tn_simd_init();

    Config cfg;
    TransformerWeights w;
    MoEConfig mc;
    build_qwen3moe_ternary_model(&cfg, &w, &mc);

    const int n_tokens = 3;
    int tokens[3] = {1, 3, 2};

    RunState s_ref;
    TEST_ASSERT(run_state_alloc_ex(&s_ref, &cfg, cfg.seq_len, /*skip_kv_cache=*/true) == TN_OK,
                "Q3MoE ref run_state_alloc_ex");
    TEST_ASSERT(qwen3moe_run_state_alloc(&s_ref, &cfg, &mc, cfg.seq_len) == TN_OK,
                "Q3MoE ref qwen3moe_run_state_alloc");
    sw_init(&s_ref.sw, cfg.seq_len, 0);
    float logits_ref[3][Q3_VOCAB];
    for (int k = 0; k < n_tokens; k++) {
        float *lg = transformer_forward(tokens[k], k, &cfg, &w, &s_ref, &mc, NULL);
        memcpy(logits_ref[k], lg, Q3_VOCAB * sizeof(float));
    }

    RunState s_batch;
    TEST_ASSERT(run_state_alloc_ex(&s_batch, &cfg, cfg.seq_len, /*skip_kv_cache=*/true) == TN_OK,
                "Q3MoE batch run_state_alloc_ex");
    TEST_ASSERT(qwen3moe_run_state_alloc(&s_batch, &cfg, &mc, cfg.seq_len) == TN_OK,
                "Q3MoE batch qwen3moe_run_state_alloc");
    sw_init(&s_batch.sw, cfg.seq_len, 0);
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, n_tokens) == TN_OK, "Q3MoE spec_batch_scratch_alloc");

    float logits_batch[3][Q3_VOCAB];
    TernaryError err = transformer_forward_batch(tokens, 0, n_tokens, &cfg, &w,
                                                  &s_batch, &sb, &mc, NULL,
                                                  (float *)logits_batch);
    TEST_ASSERT(err == TN_OK, "transformer_forward_batch returns TN_OK for Qwen3-MoE model");

    int all_match = 1;
    for (int k = 0; k < n_tokens; k++) {
        for (int i = 0; i < Q3_VOCAB; i++) {
            if (fabsf(logits_ref[k][i] - logits_batch[k][i]) > TOL) all_match = 0;
        }
    }
    TEST_ASSERT(all_match, "Qwen3-MoE (QK-norm) batched forward matches N sequential forward calls");

    spec_batch_scratch_free(&sb);
    qwen3moe_run_state_free(&s_ref, &cfg);
    run_state_free(&s_ref);
    qwen3moe_run_state_free(&s_batch, &cfg);
    run_state_free(&s_batch);
    free_qwen3moe_ternary_model(&w);
}

#if defined(__linux__)
/* The wide-head attention's N-wide Q, K, V and output buffers stay in a
 * per-thread buffer between steps: allocated and freed per call, a long
 * prompt step's (tens of MB on Qwen3-30B-A3B) is a fresh mapping each time
 * (under make test's ASan always, under glibc when the free trims the
 * heap), and every layer of every pass faulted it in again. Here 2560 rows
 * make each buffer 80-160 KB; the third identical step (the same positions,
 * so the KV pages are the first step's) must take almost no new pages. */
static void test_qwen3moe_rows_scratch_kept(void) {
    tn_simd_init();
    Config cfg;
    TransformerWeights w;
    MoEConfig mc;
    build_qwen3moe_ternary_model(&cfg, &w, &mc);
    enum { N = 2560 };
    cfg.seq_len = N;
    RunState s;
    TEST_ASSERT(run_state_alloc_ex(&s, &cfg, N, /*skip_kv_cache=*/true) == TN_OK &&
                qwen3moe_run_state_alloc(&s, &cfg, &mc, N) == TN_OK, "Q3MoE run state");
    sw_init(&s.sw, N, 0);
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, N) == TN_OK, "Q3MoE scratch");
    int *tokens = (int *)malloc(N * sizeof(int));
    float *logits = (float *)malloc((size_t)N * Q3_VOCAB * sizeof(float));
    for (int k = 0; k < N; k++) tokens[k] = k % Q3_VOCAB;
    struct rusage r0, r1;
    int ok = 1;
    for (int i = 0; i < 3; i++) {
        if (i == 2) getrusage(RUSAGE_SELF, &r0);
        ok &= transformer_forward_batch(tokens, 0, N, &cfg, &w, &s, &sb, &mc, NULL,
                                        logits) == TN_OK;
    }
    getrusage(RUSAGE_SELF, &r1);
    const long took = r1.ru_minflt - r0.ru_minflt;
    printf("    third step: %ld minor faults\n", took);
    TEST_ASSERT(ok, "Q3MoE 2560-row steps run");
    TEST_ASSERT(took < 32, "Qwen3-MoE attention rows: a repeat step faults in no new scratch");
    free(tokens);
    free(logits);
    spec_batch_scratch_free(&sb);
    qwen3moe_run_state_free(&s, &cfg);
    run_state_free(&s);
    free_qwen3moe_ternary_model(&w);
}
#endif

/* Qwen3 QK-norm rows from several sequences in one step equal each
 * sequence's own sequential forward (2026-11-16, ROADMAP 3.1): A and B decode
 * one row each on their own histories while C prefills two tokens in the
 * same step. Each row must read its own state's wide-head cache and RoPE
 * table; a row reading states[0]'s cache, or C's second row not seeing its
 * first, changes the logits. */
static void test_qwen3moe_multi_matches_sequential(void) {
    tn_simd_init();
    Config cfg;
    TransformerWeights w;
    MoEConfig mc;
    build_qwen3moe_ternary_model(&cfg, &w, &mc);
    TEST_ASSERT(transformer_forward_multi_supported(&w, &mc), "QK-norm models run batched");
    RunState ref[3], mul[3];
    for (int i = 0; i < 3; i++) {
        TEST_ASSERT(run_state_alloc_model(&ref[i], &cfg, &mc, cfg.seq_len) == TN_OK, "ref state");
        TEST_ASSERT(run_state_alloc_model(&mul[i], &cfg, &mc, cfg.seq_len) == TN_OK, "multi state");
        sw_init(&ref[i].sw, cfg.seq_len, 0);
        sw_init(&mul[i].sw, cfg.seq_len, 0);
    }
    /* histories: A = {1, 4, 2}, B = {3}, C = {} */
    const int ha[3] = {1, 4, 2};
    for (int p = 0; p < 3; p++) {
        transformer_forward(ha[p], p, &cfg, &w, &ref[0], &mc, NULL);
        transformer_forward(ha[p], p, &cfg, &w, &mul[0], &mc, NULL);
    }
    transformer_forward(3, 0, &cfg, &w, &ref[1], &mc, NULL);
    transformer_forward(3, 0, &cfg, &w, &mul[1], &mc, NULL);

    float want[4][Q3_VOCAB];
    memcpy(want[0], transformer_forward(5, 3, &cfg, &w, &ref[0], &mc, NULL), sizeof(want[0]));
    memcpy(want[1], transformer_forward(0, 1, &cfg, &w, &ref[1], &mc, NULL), sizeof(want[1]));
    memcpy(want[2], transformer_forward(2, 0, &cfg, &w, &ref[2], &mc, NULL), sizeof(want[2]));
    memcpy(want[3], transformer_forward(4, 1, &cfg, &w, &ref[2], &mc, NULL), sizeof(want[3]));

    int tokens[4] = {5, 0, 2, 4}, pos[4] = {3, 1, 0, 1};
    RunState *st[4] = {&mul[0], &mul[1], &mul[2], &mul[2]};
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, 4) == TN_OK, "scratch for 4 rows");
    float got[4][Q3_VOCAB];
    TEST_ASSERT(transformer_forward_multi(tokens, pos, st, 4, &cfg, &w, &sb, &mc, NULL,
                                          (float *)got) == TN_OK, "QK-norm multi-sequence step");
    int ok = 1;
    for (int k = 0; k < 4; k++)
        for (int i = 0; i < Q3_VOCAB; i++)
            if (fabsf(want[k][i] - got[k][i]) > TOL) ok = 0;
    /* A tolerance, not bits: the fixture's ternary projections take the
     * batched kernel here and the single-token one in the reference, whose
     * sums round differently. e2e_parallel checks the text on a real model. */
    TEST_ASSERT(ok, "each QK-norm row equals its own sequence's sequential forward");
    /* The same four rows one per call, on states with the same histories:
     * the bits of the 4-row step. A one-row call reads the KV per head, the
     * 4-row call per KV group (both query heads of the fixture's one KV
     * head at once), so this holds the grouped read to the per-head one. */
    RunState one[3];
    for (int i = 0; i < 3; i++) {
        TEST_ASSERT(run_state_alloc_model(&one[i], &cfg, &mc, cfg.seq_len) == TN_OK, "one-row state");
        sw_init(&one[i].sw, cfg.seq_len, 0);
    }
    for (int p = 0; p < 3; p++) transformer_forward(ha[p], p, &cfg, &w, &one[0], &mc, NULL);
    transformer_forward(3, 0, &cfg, &w, &one[1], &mc, NULL);
    RunState *st1[4] = {&one[0], &one[1], &one[2], &one[2]};
    /* Pass 1 on a 2-thread pool with the read phase pooled from 1 position:
     * 4 rows x 1 KV group is 2 items per thread, so it reads by group, each
     * thread scoring into its own slice. Rewriting the same positions'
     * KV with the same values leaves the states as they were. */
    ThreadPool *tp2 = threadpool_create(2);
    const int min_ctx0 = attn_parallel_min_ctx_get();
    for (int pass = 0; pass < 2; pass++) {
        ThreadPool *tp = pass ? tp2 : NULL;
        if (pass) attn_parallel_min_ctx_set(1);
        float g4[4][Q3_VOCAB], got1[4][Q3_VOCAB];
        int one_ok = transformer_forward_multi(tokens, pos, st, 4, &cfg, &w, &sb, &mc, tp,
                                               (float *)g4) == TN_OK;
        for (int k = 0; k < 4; k++)
            one_ok &= transformer_forward_multi(&tokens[k], &pos[k], &st1[k], 1, &cfg, &w, &sb,
                                                &mc, tp, got1[k]) == TN_OK;
        TEST_ASSERT(one_ok && memcmp(g4, got1, sizeof(g4)) == 0 && memcmp(g4, got, sizeof(g4)) == 0,
                    pass ? "a 4-row QK-norm step == the rows one per step (bits; 2-thread pool)"
                         : "a 4-row QK-norm step == the rows one per step (bits; grouped KV read)");
    }
    attn_parallel_min_ctx_set(min_ctx0);
    threadpool_destroy(tp2);
    for (int i = 0; i < 3; i++) run_state_free_model(&one[i], &cfg, &mc);
    float w2[Q3_VOCAB], g2[Q3_VOCAB];
    memcpy(w2, transformer_forward(1, 4, &cfg, &w, &ref[0], &mc, NULL), sizeof(w2));
    memcpy(g2, transformer_forward(1, 4, &cfg, &w, &mul[0], &mc, NULL), sizeof(g2));
    int ok2 = 1;
    for (int i = 0; i < Q3_VOCAB; i++) if (fabsf(w2[i] - g2[i]) > TOL) ok2 = 0;
    TEST_ASSERT(ok2, "KV a multi step wrote is what a later single-row step reads");
    spec_batch_scratch_free(&sb);
    for (int i = 0; i < 3; i++) {
        run_state_free_model(&ref[i], &cfg, &mc);
        run_state_free_model(&mul[i], &cfg, &mc);
    }
    free_qwen3moe_ternary_model(&w);
}

/* Qwen3's wide-head cache on the KV pool (2026-11-17): a slot whose KV is
 * pool blocks of attn_head_dim F32 rows (out of order, two sequences
 * interleaved) gives the same bits as the per-layer wide-head cache,
 * single-token and multi-row. */
static void test_qwen3moe_paged_matches_contiguous(void) {
    tn_simd_init();
    Config cfg;
    TransformerWeights w;
    MoEConfig mc;
    build_qwen3moe_ternary_model(&cfg, &w, &mc);
    KvPool pool;
    const KvPoolSpec wide = { Q3_HEAD_DIM, 8, 4, KV_TYPE_F32, NULL, 0 };
    TEST_ASSERT(kv_pool_create(&pool, &cfg, &wide) == TN_OK,
                "pool of 8 blocks of 4, wide rows");
    static const int tab[2][4] = { { 6, 1, 3, 0 }, { 2, 7, 5, 4 } };
    RunState ref[2], pg[2];
    for (int i = 0; i < 2; i++) {
        TEST_ASSERT(run_state_alloc_model(&ref[i], &cfg, &mc, cfg.seq_len) == TN_OK, "ref state");
        TEST_ASSERT(run_state_alloc_ex(&pg[i], &cfg, cfg.seq_len, true) == TN_OK &&
                    qwen3moe_run_state_alloc_ex(&pg[i], &cfg, &mc, cfg.seq_len, 0) == TN_OK,
                    "paged state without a cache of its own");
        TEST_ASSERT(pg[i].qwen3moe_key_cache == NULL, "no per-layer wide-head cache");
        kv_pool_attach(&pool, &pg[i], tab[i]);
        sw_init(&ref[i].sw, cfg.seq_len, 0);
        sw_init(&pg[i].sw, cfg.seq_len, 0);
    }
    int same = 1;
    for (int p = 0; p < 6; p++)
        for (int i = 0; i < 2; i++) {
            int t = (p * 3 + i) % Q3_VOCAB;
            float a[Q3_VOCAB], b[Q3_VOCAB];
            memcpy(a, transformer_forward(t, p, &cfg, &w, &ref[i], &mc, NULL), sizeof(a));
            memcpy(b, transformer_forward(t, p, &cfg, &w, &pg[i], &mc, NULL), sizeof(b));
            if (memcmp(a, b, sizeof(a)) != 0) same = 0;
        }
    TEST_ASSERT(same, "QK-norm single-token forward through a block table: same bits");
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, 4) == TN_OK, "scratch for 4 rows");
    int tokens[4] = { 5, 0, 1, 2 }, pos[4] = { 6, 7, 8, 6 };
    RunState *sr[4] = { &ref[0], &ref[0], &ref[0], &ref[1] };
    RunState *sp[4] = { &pg[0], &pg[0], &pg[0], &pg[1] };
    float a[4][Q3_VOCAB], b[4][Q3_VOCAB];
    TEST_ASSERT(transformer_forward_multi(tokens, pos, sr, 4, &cfg, &w, &sb, &mc, NULL,
                                          (float *)a) == TN_OK, "contiguous QK-norm multi step");
    TEST_ASSERT(transformer_forward_multi(tokens, pos, sp, 4, &cfg, &w, &sb, &mc, NULL,
                                          (float *)b) == TN_OK, "paged QK-norm multi step");
    TEST_ASSERT(memcmp(a, b, sizeof(a)) == 0, "QK-norm multi-row forward through block tables: same bits");
    spec_batch_scratch_free(&sb);
    for (int i = 0; i < 2; i++) {
        run_state_free_model(&ref[i], &cfg, &mc);
        run_state_free_model(&pg[i], &cfg, &mc);
    }
    kv_pool_free(&pool);
    free_qwen3moe_ternary_model(&w);
}

/* ── Qwen3.5/3.6 hybrid (Gated DeltaNet + gated attention) ───────────── */

/* A tiny hybrid with F32 projections: layers 3 and 7 full attention, the
 * rest linear attention (full_attention_interval 4), a dense FFN. Two
 * full-attention layers, so a pool row's layer index is checked. The F32
 * batched kernel gives a row the one-row bits, so the rows path is held to
 * bits. */
enum { H_DIM = 32, H_HID = 48, H_LAYERS = 8, H_VOCAB = 10, H_SEQ = 16, H_HEADS = 2, H_KV = 1,
       H_HD = 16, H_G = 2, H_S = 8, H_T = 4 };
#define H_KEY (H_G * H_S)
#define H_VAL (H_T * H_S)
#define H_CONV (2 * H_KEY + H_VAL)

typedef struct { float *bufs[128]; int n; } HybridBufs;

static float *hb_rand(HybridBufs *b, size_t n, unsigned seed, float scale, float base) {
    float *p = (float *)malloc(n * sizeof(float));
    for (size_t i = 0; i < n; i++) {
        seed = seed * 1103515245u + 12345u;
        p[i] = base + scale * ((float)((seed >> 16) % 2001) / 1000.0f - 1.0f);
    }
    b->bufs[b->n++] = p;
    return p;
}

static void build_hybrid_model(Config *cfg, TransformerWeights *w, MoEConfig *mc, HybridBufs *b) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = H_DIM; cfg->hidden_dim = H_HID; cfg->n_layers = H_LAYERS;
    cfg->n_heads = H_HEADS; cfg->n_kv_heads = H_KV; cfg->vocab_size = H_VOCAB;
    cfg->seq_len = H_SEQ; cfg->rms_norm_eps = 1e-6f; cfg->rope_theta = 10000.0f;
    cfg->rope_freq_scale = 1.0f; cfg->rope_yarn_attn_factor = 1.0f;
    moe_config_init_dense(mc);
    mc->has_linear_attn = 1; mc->full_attention_interval = 4;
    mc->attn_head_dim = H_HD; mc->attn_rope_dim = 8;
    mc->ssm_conv_kernel = 4; mc->ssm_group_count = H_G; mc->ssm_state_size = H_S;
    mc->ssm_time_step_rank = H_T; mc->ssm_inner_size = H_VAL;
    memset(w, 0, sizeof(*w));
    weights_alloc_pointers(w, cfg);
    b->n = 0;
    unsigned sd = 7;
    for (int l = 0; l < H_LAYERS; l++) {
        w->rms_att_weight[l] = hb_rand(b, H_DIM, sd++, 0.1f, 1.0f);
        w->rms_ffn_weight[l] = hb_rand(b, H_DIM, sd++, 0.1f, 1.0f);
        w->w1[l] = (tn_i8 *)hb_rand(b, (size_t)H_HID * H_DIM, sd++, 0.3f, 0.0f);
        w->w3[l] = (tn_i8 *)hb_rand(b, (size_t)H_HID * H_DIM, sd++, 0.3f, 0.0f);
        w->w2[l] = (tn_i8 *)hb_rand(b, (size_t)H_DIM * H_HID, sd++, 0.3f, 0.0f);
        if (q35_layer_is_full_attn(mc, l)) {
            w->wq[l] = (tn_i8 *)hb_rand(b, (size_t)2 * H_HEADS * H_HD * H_DIM, sd++, 0.3f, 0.0f);
            w->wk[l] = (tn_i8 *)hb_rand(b, (size_t)H_KV * H_HD * H_DIM, sd++, 0.3f, 0.0f);
            w->wv[l] = (tn_i8 *)hb_rand(b, (size_t)H_KV * H_HD * H_DIM, sd++, 0.3f, 0.0f);
            w->wo[l] = (tn_i8 *)hb_rand(b, (size_t)H_DIM * H_HEADS * H_HD, sd++, 0.3f, 0.0f);
            w->q35_attn_q_norm[l] = hb_rand(b, H_HD, sd++, 0.1f, 1.0f);
            w->q35_attn_k_norm[l] = hb_rand(b, H_HD, sd++, 0.1f, 1.0f);
        } else {
            w->q35_ssm_qkv[l] = (tn_i8 *)hb_rand(b, (size_t)H_CONV * H_DIM, sd++, 0.3f, 0.0f);
            w->q35_ssm_gate[l] = (tn_i8 *)hb_rand(b, (size_t)H_VAL * H_DIM, sd++, 0.3f, 0.0f);
            w->q35_ssm_conv1d[l] = hb_rand(b, (size_t)4 * H_CONV, sd++, 0.5f, 0.0f);
            w->q35_ssm_dt_bias[l] = hb_rand(b, H_T, sd++, 0.5f, 0.0f);
            w->q35_ssm_a[l] = hb_rand(b, H_T, sd++, 0.3f, -1.0f);
            w->q35_ssm_alpha[l] = (tn_i8 *)hb_rand(b, (size_t)H_T * H_DIM, sd++, 0.3f, 0.0f);
            w->q35_ssm_beta[l] = (tn_i8 *)hb_rand(b, (size_t)H_T * H_DIM, sd++, 0.3f, 0.0f);
            w->q35_ssm_norm[l] = hb_rand(b, H_S, sd++, 0.1f, 1.0f);
            w->q35_ssm_out[l] = (tn_i8 *)hb_rand(b, (size_t)H_DIM * H_VAL, sd++, 0.3f, 0.0f);
        }
    }
    w->rms_final_weight = hb_rand(b, H_DIM, sd++, 0.1f, 1.0f);
    w->embd_f32 = hb_rand(b, (size_t)H_VOCAB * H_DIM, sd++, 1.0f, 0.0f);
    w->wcls = (tn_u16 *)calloc((size_t)H_VOCAB * H_DIM, sizeof(tn_u16));
    fill_pattern_bf16(w->wcls, (size_t)H_VOCAB * H_DIM, 5);
}

static void free_hybrid_model(TransformerWeights *w, HybridBufs *b) {
    for (int i = 0; i < b->n; i++) free(b->bufs[i]);
    free(w->wcls);
    weights_free_pointers(w);
}

/* Qwen3.5's full-attention K/V on the batch core's block pool (2026-12-03,
 * ROADMAP 3.3): the pool holds the full-attention layers only (layers 3
 * and 7 are its layers 0 and 1), and two sequences through scrambled block tables give the
 * contiguous caches' bits, token by token across a block and in a
 * multi-row step; the pool's bytes per position equal the KV budget's.
 * The linear-attention state stays each slot's own. */
static void test_qwen35_paged_matches_contiguous(void) {
    tn_simd_init();
    Config cfg;
    TransformerWeights w;
    MoEConfig mc;
    HybridBufs hb;
    build_hybrid_model(&cfg, &w, &mc, &hb);
    KvPool pool;
    KvPoolSpec ps = { 0, 8, 4, KV_TYPE_I8, NULL, 0 };
    KvPoolShape shape = { 0, 0, 0, 0 };
    kv_pool_shape_for(&cfg, &mc, &ps, &shape);
    TEST_ASSERT(ps.kv_type == KV_TYPE_F32 && ps.head_dim == H_HD && shape.n_layers == 2 &&
                    kv_pool_create_shaped(&pool, &cfg, &ps, &shape) == TN_OK,
                "F32 pool of the two full-attention layers");
    TEST_ASSERT_EQ((long long)kv_pool_bytes_per_pos(&pool),
                   (long long)kv_strategy_bytes_per_token(&cfg, &mc),
                   "the KV budget counts the pool's bytes per position");
    static const int tab[2][4] = { { 6, 1, 3, 0 }, { 2, 7, 5, 4 } };
    RunState ref[2], pg[2];
    for (int i = 0; i < 2; i++) {
        TEST_ASSERT(run_state_alloc_model(&ref[i], &cfg, &mc, cfg.seq_len) == TN_OK, "ref state");
        TEST_ASSERT(run_state_alloc_ex(&pg[i], &cfg, cfg.seq_len, true) == TN_OK &&
                    q35_run_state_alloc_ex(&pg[i], &cfg, &mc, cfg.seq_len, 0) == TN_OK &&
                    !pg[i].q35_key_cache[H_LAYERS - 1] && pg[i].q35_conv_state[0],
                    "paged state: its own linear state, no full-attention cache");
        kv_pool_attach(&pool, &pg[i], tab[i]);
        sw_init(&ref[i].sw, cfg.seq_len, 0);
        sw_init(&pg[i].sw, cfg.seq_len, 0);
    }
    int same = 1;
    for (int p = 0; p < 6; p++)
        for (int i = 0; i < 2; i++) {
            int t = (p * 3 + i) % H_VOCAB;
            float a[H_VOCAB], b[H_VOCAB];
            memcpy(a, transformer_forward(t, p, &cfg, &w, &ref[i], &mc, NULL), sizeof(a));
            memcpy(b, transformer_forward(t, p, &cfg, &w, &pg[i], &mc, NULL), sizeof(b));
            if (memcmp(a, b, sizeof(a)) != 0) same = 0;
        }
    TEST_ASSERT(same, "Qwen3.5 single-token forward through a block table: same bits");
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, 4) == TN_OK, "scratch for 4 rows");
    int tokens[4] = { 5, 0, 1, 2 }, pos[4] = { 6, 7, 8, 6 };
    RunState *sr[4] = { &ref[0], &ref[0], &ref[0], &ref[1] };
    RunState *sp[4] = { &pg[0], &pg[0], &pg[0], &pg[1] };
    float a[4][H_VOCAB], b[4][H_VOCAB];
    TEST_ASSERT(transformer_forward_multi(tokens, pos, sr, 4, &cfg, &w, &sb, &mc, NULL,
                                          (float *)a) == TN_OK, "contiguous Qwen3.5 multi step");
    TEST_ASSERT(transformer_forward_multi(tokens, pos, sp, 4, &cfg, &w, &sb, &mc, NULL,
                                          (float *)b) == TN_OK, "paged Qwen3.5 multi step");
    TEST_ASSERT(memcmp(a, b, sizeof(a)) == 0,
                "Qwen3.5 multi-row forward through block tables: same bits");
    spec_batch_scratch_free(&sb);
    for (int i = 0; i < 2; i++) {
        run_state_free_model(&ref[i], &cfg, &mc);
        run_state_free_model(&pg[i], &cfg, &mc);
    }
    kv_pool_free(&pool);
    free_hybrid_model(&w, &hb);
}

/* Qwen3.5 rows from several sequences in one step equal each sequence
 * stepped alone (2026-12-01, ROADMAP 3.1). A and B decode one row each on
 * their own histories while C, whose state ran an earlier request, prefills
 * positions 0 and 1 in the same step: a row reading another state's
 * recurrence or cache, C's position-0 row not clearing its state (C's
 * reference is a fresh state), or C's second row not seeing its first
 * changes the logits. The hidden states
 * after all eight layers are compared bit for bit (F32 projections), the
 * logits within TOL (the BF16 head's batched kernel rounds differently),
 * on no pool and on a 2-thread pool with the head loop pooled from 1
 * position. Then one more single step on every sequence: the states the
 * rows call left are the ones stepping alone leaves. */
static void test_qwen35_multi_matches_sequential(void) {
    tn_simd_init();
    Config cfg;
    TransformerWeights w;
    MoEConfig mc;
    HybridBufs hb;
    build_hybrid_model(&cfg, &w, &mc, &hb);
    TEST_ASSERT(transformer_forward_multi_supported(&w, &mc), "Qwen3.5 runs batched");
    ThreadPool *tp2 = threadpool_create(2);
    const int min_ctx0 = attn_parallel_min_ctx_get();
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, 4) == TN_OK, "scratch for 4 rows");
    for (int pass = 0; pass < 2; pass++) {
        ThreadPool *tp = pass ? tp2 : NULL;
        attn_parallel_min_ctx_set(pass ? 1 : min_ctx0);
        RunState ref[3], mul[3];
        for (int i = 0; i < 3; i++) {
            TEST_ASSERT(run_state_alloc_model(&ref[i], &cfg, &mc, cfg.seq_len) == TN_OK,
                        "ref state");
            TEST_ASSERT(run_state_alloc_model(&mul[i], &cfg, &mc, cfg.seq_len) == TN_OK,
                        "rows state");
            sw_init(&ref[i].sw, cfg.seq_len, 0);
            sw_init(&mul[i].sw, cfg.seq_len, 0);
        }
        /* histories: A = {1, 4, 2}, B = {3}, C = an earlier request {8, 9, 6}
         * on the rows side only: its reference is a fresh state, so a
         * reused state that keeps the earlier request's conv window or
         * recurrence fails the comparison. */
        const int ha[3] = {1, 4, 2}, hc[3] = {8, 9, 6};
        for (int side = 0; side < 2; side++) {
            RunState *st = side ? mul : ref;
            for (int p = 0; p < 3; p++) transformer_forward(ha[p], p, &cfg, &w, &st[0], &mc, tp);
            transformer_forward(3, 0, &cfg, &w, &st[1], &mc, tp);
            if (!side) continue;
            for (int p = 0; p < 3; p++) transformer_forward(hc[p], p, &cfg, &w, &st[2], &mc, tp);
            sw_init(&st[2].sw, cfg.seq_len, 0);
        }
        int tokens[4] = {5, 0, 2, 7}, pos[4] = {3, 1, 0, 1};
        const int seq[4] = {0, 1, 2, 2};
        float want[4][H_VOCAB], want_x[4][H_DIM];
        for (int k = 0; k < 4; k++) {
            memcpy(want[k], transformer_forward(tokens[k], pos[k], &cfg, &w, &ref[seq[k]], &mc, tp),
                   sizeof(want[k]));
        }
        /* The hidden states before the head: transformer_forward leaves the
         * final-normed row in s->x, the rows path in sb.x (head 0). */
        RunState *st[4] = {&mul[0], &mul[1], &mul[2], &mul[2]};
        RunState sx[3];
        for (int i = 0; i < 3; i++) {
            TEST_ASSERT(run_state_alloc_model(&sx[i], &cfg, &mc, cfg.seq_len) == TN_OK, "x state");
            sw_init(&sx[i].sw, cfg.seq_len, 0);
        }
        for (int p = 0; p < 3; p++) transformer_forward(ha[p], p, &cfg, &w, &sx[0], &mc, tp);
        transformer_forward(3, 0, &cfg, &w, &sx[1], &mc, tp);
        for (int k = 0; k < 4; k++) {
            transformer_forward(tokens[k], pos[k], &cfg, &w, &sx[seq[k]], &mc, tp);
            memcpy(want_x[k], sx[seq[k]].x, sizeof(want_x[k]));
        }
        TEST_ASSERT(transformer_forward_multi_rows(tokens, NULL, pos, st, 4, 0, NULL, &cfg, &w, &sb,
                                                   &mc, tp, NULL) == TN_OK, "rows call (no head)");
        float got_x[4][H_DIM];
        for (int k = 0; k < 4; k++) {
            memcpy(got_x[k], sb.x + (size_t)k * H_DIM, sizeof(got_x[k]));
            tn_rmsnorm(got_x[k], got_x[k], w.rms_final_weight, H_DIM, cfg.rms_norm_eps);
        }
        TEST_ASSERT(memcmp(got_x, want_x, sizeof(want_x)) == 0,
                    pass ? "Qwen3.5 rows of 3 sequences == each stepped alone (bits; 2-thread pool)"
                         : "Qwen3.5 rows of 3 sequences == each stepped alone (bits)");
        /* The same step again with the head, on states with the same
         * histories (the rows call above advanced mul): logits too. */
        for (int i = 0; i < 3; i++) run_state_free_model(&mul[i], &cfg, &mc);
        for (int i = 0; i < 3; i++) {
            TEST_ASSERT(run_state_alloc_model(&mul[i], &cfg, &mc, cfg.seq_len) == TN_OK,
                        "rows state");
            sw_init(&mul[i].sw, cfg.seq_len, 0);
        }
        for (int p = 0; p < 3; p++) transformer_forward(ha[p], p, &cfg, &w, &mul[0], &mc, tp);
        transformer_forward(3, 0, &cfg, &w, &mul[1], &mc, tp);
        for (int p = 0; p < 3; p++) transformer_forward(hc[p], p, &cfg, &w, &mul[2], &mc, tp);
        sw_init(&mul[2].sw, cfg.seq_len, 0);
        float got[4][H_VOCAB];
        TEST_ASSERT(transformer_forward_multi(tokens, pos, st, 4, &cfg, &w, &sb, &mc, tp,
                                              (float *)got) == TN_OK, "rows call");
        int ok = 1;
        for (int k = 0; k < 4; k++)
            for (int i = 0; i < H_VOCAB; i++)
                if (fabsf(want[k][i] - got[k][i]) > TOL) ok = 0;
        TEST_ASSERT(ok, "each Qwen3.5 row's logits equal its own sequence's sequential forward");
        int states_ok = 1;
        for (int i = 0; i < 3; i++) {
            const int next = i == 0 ? 4 : 2;
            float a[H_VOCAB];
            memcpy(a, transformer_forward(1, next, &cfg, &w, &ref[i], &mc, tp), sizeof(a));
            states_ok &= memcmp(a, transformer_forward(1, next, &cfg, &w, &mul[i], &mc, tp),
                                sizeof(a)) == 0;
        }
        TEST_ASSERT(states_ok, "the rows call leaves every Qwen3.5 state as stepping alone does");
        for (int i = 0; i < 3; i++) {
            run_state_free_model(&ref[i], &cfg, &mc);
            run_state_free_model(&mul[i], &cfg, &mc);
            run_state_free_model(&sx[i], &cfg, &mc);
        }
    }
    attn_parallel_min_ctx_set(min_ctx0);
    threadpool_destroy(tp2);
    spec_batch_scratch_free(&sb);
    /* The speculative verify pass still refuses the recurrence. */
    RunState s;
    TEST_ASSERT(run_state_alloc_model(&s, &cfg, &mc, cfg.seq_len) == TN_OK, "verify state");
    SpecBatchScratch vb;
    TEST_ASSERT(spec_batch_scratch_alloc(&vb, &cfg, 3) == TN_OK, "verify scratch");
    int vt[3] = {1, 2, 3};
    float vl[3][H_VOCAB];
    TEST_ASSERT(transformer_forward_batch(vt, 0, 3, &cfg, &w, &s, &vb, &mc, NULL, (float *)vl) ==
                    TN_ERR_UNSUPPORTED,
                "transformer_forward_batch refuses has_linear_attn models with TN_ERR_UNSUPPORTED");
    spec_batch_scratch_free(&vb);
    run_state_free_model(&s, &cfg, &mc);
    free_hybrid_model(&w, &hb);
}

/* Each linear-attention layer's conv history and recurrence of a and b:
 * equal bits. */
static int q35_states_equal(const RunState *a, const RunState *b, const MoEConfig *mc) {
    for (int l = 0; l < H_LAYERS; l++) {
        if (q35_layer_is_full_attn(mc, l)) continue;
        if (memcmp(a->q35_conv_state[l], b->q35_conv_state[l], 3 * H_CONV * sizeof(float)) ||
            memcmp(a->q35_recur_state[l], b->q35_recur_state[l],
                   (size_t)H_T * H_S * H_S * sizeof(float)))
            return 0;
    }
    return 1;
}

/* Speculative decoding on Qwen3.5 (ROADMAP 3.7): a step of a decode row and
 * three draft rows, the drafts armed in the state's rollback record, then
 * settled at keep = 0..3 kept, leaves the state (conv history and
 * recurrence, every linear layer) and the next token's logits with the
 * bits of a state that ran only the decode row and the kept drafts: the
 * drafts in one rows call (the verifier's step) and one row at a time (a
 * draft model's passes), with and without a pool. */
static void test_qwen35_rollback_matches_kept_rows(void) {
    tn_simd_init();
    Config cfg;
    TransformerWeights w;
    MoEConfig mc;
    HybridBufs hb;
    build_hybrid_model(&cfg, &w, &mc, &hb);
    ThreadPool *tp2 = threadpool_create(2);
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, 4) == TN_OK, "scratch for 4 rows");
    const int hist[3] = {1, 4, 2}, toks[4] = {5, 0, 7, 3}, pos[4] = {3, 4, 5, 6};
    int ok = 1, runs = 0;
    for (int mode = 0; mode < 4; mode++) {
        const int rows = mode & 1;
        ThreadPool *tp = mode & 2 ? tp2 : NULL;
        for (int keep = 0; keep <= 3; keep++) {
            RunState ref, rb;
            TEST_ASSERT(run_state_alloc_model(&ref, &cfg, &mc, cfg.seq_len) == TN_OK &&
                            run_state_alloc_model(&rb, &cfg, &mc, cfg.seq_len) == TN_OK,
                        "rollback states");
            sw_init(&ref.sw, cfg.seq_len, 0);
            sw_init(&rb.sw, cfg.seq_len, 0);
            for (int p = 0; p < 3; p++) {
                transformer_forward(hist[p], p, &cfg, &w, &ref, &mc, tp);
                transformer_forward(hist[p], p, &cfg, &w, &rb, &mc, tp);
            }
            for (int k = 0; k <= keep; k++)
                transformer_forward(toks[k], pos[k], &cfg, &w, &ref, &mc, tp);
            TEST_ASSERT(q35_rollback_reserve(&rb, &cfg, &mc, 4) == TN_OK, "reserve");
            TEST_ASSERT_EQ(q35_rollback_arm(&rb, 4, 3), 3, "arm three draft rows");
            if (rows) {
                RunState *st[4] = {&rb, &rb, &rb, &rb};
                float lg[4][H_VOCAB];
                TEST_ASSERT(transformer_forward_multi(toks, pos, st, 4, &cfg, &w, &sb, &mc, tp,
                                                      (float *)lg) == TN_OK, "the verify step");
            } else {
                for (int k = 0; k < 4; k++)
                    transformer_forward(toks[k], pos[k], &cfg, &w, &rb, &mc, tp);
            }
            qwen35_rollback_settle(&rb, &cfg, &mc, keep);
            ok &= q35_states_equal(&ref, &rb, &mc);
            float a[H_VOCAB];
            memcpy(a, transformer_forward(9, 4 + keep, &cfg, &w, &ref, &mc, tp), sizeof(a));
            ok &= memcmp(a, transformer_forward(9, 4 + keep, &cfg, &w, &rb, &mc, tp),
                         sizeof(a)) == 0;
            runs++;
            run_state_free_model(&ref, &cfg, &mc);
            run_state_free_model(&rb, &cfg, &mc);
        }
    }
    TEST_ASSERT(ok, "a settled Qwen3.5 state equals one that ran only the kept rows (bits; "
                    "rows and one row at a time, 0-3 kept)");
    TEST_ASSERT_EQ(runs, 16, "every case ran");
    TEST_ASSERT(transformer_spec_rollback(&mc), "Qwen3.5 can take drafts");
    spec_batch_scratch_free(&sb);
    threadpool_destroy(tp2);
    free_hybrid_model(&w, &hb);
}

int main(void) {
    /* Force the AVX2 (exact float32) dispatch tier, not VNNI: on a VNNI
     * capable host, tn_simd_init()'s default tier quantizes activations to
     * int8 internally for the ternary packed matmul (~1% error vs float32)
     * -- matches tests/test_batched_matmul.c's identical fix (see that
     * file's history) and tests/test_packed_weights.c's own precedent for
     * the same reason. The batched kernels under test here are always
     * plain float32 (no quantization), so the *reference* path
     * (transformer_forward(), which goes through the real SIMD dispatch)
     * must be pinned to a float32 tier too for a fair, tight-tolerance
     * comparison. */
    setenv("TN_FORCE_BACKEND", TN_ARCH_X86 ? "avx2" : "scalar", 1);

    RUN_TEST(test_dense_batch_matches_sequential);
    RUN_TEST(test_dense_batch_matches_sequential_with_lora);
    RUN_TEST(test_forward_multi_matches_sequential);
    RUN_TEST(test_bf16_head_one_row_matches_batch);
    RUN_TEST(test_tiled_rows_match_one_row);
    RUN_TEST(test_tile_rows_fill_the_pool);
    RUN_TEST(test_pooled_rows_match_one_row);
    RUN_TEST(test_forward_multi_mixed_lora);
    RUN_TEST(test_paged_matches_contiguous);
    RUN_TEST(test_paged_matches_contiguous_i8);
    RUN_TEST(test_mla_batch_matches_sequential);
    RUN_TEST(test_mla_split_kv_type_i8);
    RUN_TEST(test_mla_multi_matches_sequential);
    RUN_TEST(test_mla_paged_matches_contiguous);
    RUN_TEST(test_qwen3moe_batch_matches_sequential);
    RUN_TEST(test_qwen3moe_multi_matches_sequential);
    RUN_TEST(test_qwen3moe_paged_matches_contiguous);
#if defined(__linux__)
    RUN_TEST(test_qwen3moe_rows_scratch_kept);
#endif
    RUN_TEST(test_qwen35_multi_matches_sequential);
    RUN_TEST(test_qwen35_rollback_matches_kept_rows);
    RUN_TEST(test_qwen35_paged_matches_contiguous);
    TEST_SUMMARY();
}
