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
 * sequential-fallback path), plus a negative test for the documented
 * has_linear_attn refusal.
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
#include "transformer/attn_tiled.h"
#include "threading/thread_pool.h"

#include <stdlib.h>
#include <string.h>
#include <math.h>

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

static void build_dense_ternary_model(Config *cfg, TransformerWeights *w) {
    memset(cfg, 0, sizeof(*cfg));
    cfg->dim = D_DIM;
    cfg->hidden_dim = D_HIDDEN;
    cfg->n_layers = D_LAYERS;
    cfg->n_heads = D_HEADS;
    cfg->n_kv_heads = D_KV_HEADS;
    cfg->vocab_size = D_VOCAB;
    cfg->seq_len = D_SEQ;
    cfg->rms_norm_eps = 1e-5f;
    cfg->rope_freq_scale = 1.0f;
    cfg->rope_theta = 10000.0f;
    cfg->rope_yarn_attn_factor = 1.0f;

    memset(w, 0, sizeof(*w));
    weights_alloc_pointers(w, cfg);
    w->layers_are_ternary = true;

    int kv_dim = config_kv_dim(cfg);

    w->token_embedding_table = (tn_u16 *)calloc((size_t)D_VOCAB * D_DIM, sizeof(tn_u16));
    fill_pattern_bf16(w->token_embedding_table, (size_t)D_VOCAB * D_DIM, 1);

    for (int l = 0; l < D_LAYERS; l++) {
        w->wq[l] = (tn_i8 *)make_packed_ternary(D_DIM, D_DIM, 100 + l);
        w->sq[l] = 1.0f;
        w->wk[l] = (tn_i8 *)make_packed_ternary(kv_dim, D_DIM, 200 + l);
        w->sk[l] = 1.0f;
        w->wv[l] = (tn_i8 *)make_packed_ternary(kv_dim, D_DIM, 300 + l);
        w->sv[l] = 1.0f;
        w->wo[l] = (tn_i8 *)make_packed_ternary(D_DIM, D_DIM, 400 + l);
        w->so[l] = 1.0f;

        w->w1[l] = (tn_i8 *)make_packed_ternary(D_HIDDEN, D_DIM, 500 + l);
        w->s1[l] = 1.0f;
        w->w3[l] = (tn_i8 *)make_packed_ternary(D_HIDDEN, D_DIM, 600 + l);
        w->s3[l] = 1.0f;
        w->w2[l] = (tn_i8 *)make_packed_ternary(D_DIM, D_HIDDEN, 700 + l);
        w->s2[l] = 1.0f;

        w->rms_att_weight[l] = (float *)malloc(D_DIM * sizeof(float));
        fill_ones(w->rms_att_weight[l], D_DIM);
        w->rms_ffn_weight[l] = (float *)malloc(D_DIM * sizeof(float));
        fill_ones(w->rms_ffn_weight[l], D_DIM);
    }

    w->rms_final_weight = (float *)malloc(D_DIM * sizeof(float));
    fill_ones(w->rms_final_weight, D_DIM);

    w->wcls = (tn_u16 *)calloc((size_t)D_VOCAB * D_DIM, sizeof(tn_u16));
    fill_pattern_bf16(w->wcls, (size_t)D_VOCAB * D_DIM, 99);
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
    spec_batch_scratch_free(&sb);
    for (int i = 0; i < 3; i++) { run_state_free(&ref[i]); run_state_free(&mul[i]); }
    free_dense_ternary_model(&w);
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
    TEST_ASSERT(kv_pool_create(&pool, &cfg, &(KvPoolSpec){ 0, 8, 4, kv_type, NULL }) == TN_OK, "pool of 8 blocks of 4");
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
#define M_LAYERS 1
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
    TEST_ASSERT(kv_pool_create(&pool, &cfg, &(KvPoolSpec){ Q3_HEAD_DIM, 8, 4, KV_TYPE_F32, NULL }) == TN_OK,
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

/* ── Negative test: linear-attention (Qwen3.5/3.6 hybrid) refusal ──────── */

static void test_linear_attn_returns_unsupported(void) {
    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim = D_DIM; cfg.hidden_dim = D_HIDDEN; cfg.n_layers = 1;
    cfg.n_heads = D_HEADS; cfg.n_kv_heads = D_KV_HEADS; cfg.vocab_size = D_VOCAB;
    cfg.seq_len = D_SEQ; cfg.rms_norm_eps = 1e-5f; cfg.rope_freq_scale = 1.0f;

    MoEConfig mc;
    moe_config_init_dense(&mc);
    mc.has_linear_attn = 1;

    TransformerWeights w;
    build_dense_ternary_model(&cfg, &w); /* dims match; has_linear_attn is what's under test */

    RunState s;
    TEST_ASSERT(run_state_alloc(&s, &cfg, cfg.seq_len) == TN_OK, "linear-attn run_state_alloc");
    sw_init(&s.sw, cfg.seq_len, 0);
    SpecBatchScratch sb;
    TEST_ASSERT(spec_batch_scratch_alloc(&sb, &cfg, 3) == TN_OK, "linear-attn spec_batch_scratch_alloc");

    int tokens[3] = {1, 2, 3};
    float logits[3][D_VOCAB];
    TernaryError err = transformer_forward_batch(tokens, 0, 3, &cfg, &w, &s, &sb, &mc, NULL,
                                                  (float *)logits);
    TEST_ASSERT(err == TN_ERR_UNSUPPORTED,
                "transformer_forward_batch refuses has_linear_attn models with TN_ERR_UNSUPPORTED");

    spec_batch_scratch_free(&sb);
    run_state_free(&s);
    free_dense_ternary_model(&w);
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
    RUN_TEST(test_forward_multi_mixed_lora);
    RUN_TEST(test_paged_matches_contiguous);
    RUN_TEST(test_paged_matches_contiguous_i8);
    RUN_TEST(test_mla_batch_matches_sequential);
    RUN_TEST(test_mla_multi_matches_sequential);
    RUN_TEST(test_qwen3moe_batch_matches_sequential);
    RUN_TEST(test_qwen3moe_multi_matches_sequential);
    RUN_TEST(test_qwen3moe_paged_matches_contiguous);
    RUN_TEST(test_linear_attn_returns_unsupported);
    TEST_SUMMARY();
}
