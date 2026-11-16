/*
 * tests/test_forward_reentrant.c — two forward passes at once (ROADMAP 1.5,
 * 2026-11-15).
 *
 * Placement across CPU, GPU and NPU runs one forward pass per device thread
 * in one process, each on its own RunState over the same weights. Scratch
 * that lived in file-scope statics (activation quantization, MoE buffers,
 * attention scratch, top-p candidates) made such passes overwrite each
 * other. Here two threads, each with its own RunState and its own SIMD
 * pool, decode greedily from different prompts at the same time, three
 * rounds; every thread's tokens must equal the same decode run alone.
 *
 *   - the generic dense path on DAVROS_TEST_MODEL (models/smollm2.gguf when
 *     unset; CI's golden-output job also runs it on models/smollm2-q8_0.gguf,
 *     the model that reaches the Q8_0 activation kernels), skipped when the
 *     file is absent; it covers transformer_forward, the chunked
 *     transformer_forward_multi_ex prefill on both threads and top-p
 *     sampling;
 *   - Qwen3-MoE on an in-memory GGUF built like test_gguf_loader_qwen3moe.c's
 *     Q4_K-experts fixture: qwen3moe attention, the router and the fused
 *     expert FFN (moe_experts.c); then with F32 down experts, which the
 *     fused path does not take, so moe_ffn.c's batched Q4_K gate/up and the
 *     decoded down matrices run.
 *
 * Sampling takes about 1% of a decode step, so two decodes rarely sample at
 * the same moment; test_sampler_concurrent runs sample_top_p alone on two
 * threads to cover its buffer. Under TSan (make test-tsan) a shared buffer
 * also shows as a data race.
 */
#include "test_harness.h"
#include "cli/model_load.h"
#include "core/gguf_loader.h"
#include "core/gguf_reader.h"
#include "core/moe_config.h"
#include "core/moe_weights.h"
#include "core/run_state.h"
#include "math/simd_dispatch.h"
#include "sampling/rng.h"
#include "sampling/sampling.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/forward.h"

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N_GEN    32   /* tokens decoded per run */
#define N_ROUNDS 3
#define N_PROMPT_MAX 64
#define POOL_THREADS 2

/* ── One decode ─────────────────────────────────────────────────────────── */

/* Everything one decode needs; `state` and `tp` belong to the thread. */
typedef struct {
    const Config *cfg;
    const TransformerWeights *w;
    const MoEConfig *mc;
    RunState *state;
    ThreadPool *tp;
    const int *prompt;
    int n_prompt;
    int prefill_batched;    /* 1: prompt through transformer_forward_multi_ex */
    int out[2 * N_GEN];     /* the greedy tokens, then the top-p draws */
    int ok;                 /* the last decode ran to the end */
    int ref[2 * N_GEN];     /* the decode run alone */
    int bad_rounds;         /* concurrent rounds that differed from ref */
} Decode;

/* Prompt rows [0, n - 1) through the batched forward (only the KV cache is
 * filled); returns 0, or -1 when the model or the scratch does not allow it. */
static int prefill_batched(Decode *d) {
    int rows = d->n_prompt - 1;
    if (rows < 2 || !transformer_forward_multi_supported(d->w, d->mc)) return -1;
    SpecBatchScratch sb;
    memset(&sb, 0, sizeof(sb));
    if (spec_batch_scratch_alloc(&sb, d->cfg, rows) != TN_OK) return -1;
    int pos[N_PROMPT_MAX];
    RunState *st[N_PROMPT_MAX];
    unsigned char want[N_PROMPT_MAX];
    for (int k = 0; k < rows; k++) { pos[k] = k; st[k] = d->state; want[k] = 0; }
    float *logits = (float *)malloc((size_t)d->cfg->vocab_size * sizeof(float));
    int rc = logits && transformer_forward_multi_ex(d->prompt, pos, st, rows, want, d->cfg,
                                                    d->w, &sb, d->mc, d->tp, logits) == TN_OK ? 0 : -1;
    free(logits);
    spec_batch_scratch_free(&sb);
    return rc;
}

/* Greedy decode of N_GEN tokens from d->prompt on a fresh KV cache. Each
 * step's logits also go through sample_top_p (fixed seed) and its draw is
 * recorded in out[N_GEN + i], so the sampler's buffer is compared too; the
 * token fed back is always the argmax. */
static void decode(Decode *d) {
    RunState *s = d->state;
    s->current_pos = 0;
    sw_init(&s->sw, s->max_seq_len, 0);
    float *copy = (float *)malloc((size_t)d->cfg->vocab_size * sizeof(float));
    unsigned long long rng;
    rng_seed(&rng, 99);
    d->ok = copy != NULL;
    int first = 0;
    if (d->prefill_batched && prefill_batched(d) == 0) first = d->n_prompt - 1;
    float *logits = NULL;
    for (int p = first; d->ok && p < d->n_prompt; p++)
        logits = transformer_forward(d->prompt[p], p, d->cfg, d->w, s, d->mc, d->tp);
    for (int i = 0; d->ok && i < N_GEN; i++) {
        int next = sample_argmax(logits, d->cfg->vocab_size);
        memcpy(copy, logits, (size_t)d->cfg->vocab_size * sizeof(float));
        d->out[N_GEN + i] = sample_top_p(copy, d->cfg->vocab_size, 0.9f, &rng);
        d->out[i] = next;
        int pos = d->n_prompt + i;
        if (pos >= s->max_seq_len) { d->ok = 0; break; }
        logits = transformer_forward(next, pos, d->cfg, d->w, s, d->mc, d->tp);
    }
    free(copy);
}

static void *decode_thread(void *arg) {
    Decode *d = (Decode *)arg;
    for (int r = 0; r < N_ROUNDS; r++) {
        decode(d);
        if (!d->ok || memcmp(d->ref, d->out, sizeof(d->ref)) != 0) d->bad_rounds++;
    }
    return NULL;
}

/* Runs a[0] and a[1] alone, then N_ROUNDS times together on two threads;
 * every concurrent round must give the tokens of the run alone. */
static void check_concurrent(Decode a[2], const char *what) {
    for (int t = 0; t < 2; t++) {
        decode(&a[t]);
        TEST_ASSERT(a[t].ok, "decode alone ran");
        memcpy(a[t].ref, a[t].out, sizeof(a[t].ref));
        a[t].bad_rounds = 0;
    }
    /* Different outputs, so a pass that read the other thread's scratch
     * shows in the tokens. */
    TEST_ASSERT(memcmp(a[0].ref, a[1].ref, sizeof(a[0].ref)) != 0,
                "the two prompts decode to different tokens");
    pthread_t th[2];
    for (int t = 0; t < 2; t++)
        TEST_ASSERT(pthread_create(&th[t], NULL, decode_thread, &a[t]) == 0, "thread started");
    for (int t = 0; t < 2; t++) pthread_join(th[t], NULL);
    for (int t = 0; t < 2; t++) {
        if (a[t].bad_rounds) {
            printf("  %s: thread %d differed in %d of %d rounds\n    alone:", what, t,
                   a[t].bad_rounds, N_ROUNDS);
            for (int i = 0; i < 2 * N_GEN; i++) printf(" %d", a[t].ref[i]);
            printf("\n    last: ");
            for (int i = 0; i < 2 * N_GEN; i++) printf(" %d", a[t].out[i]);
            printf("\n");
        }
        TEST_ASSERT(a[t].bad_rounds == 0, what);
    }
}

/* ── Dense model from a file ────────────────────────────────────────────── */

static void test_dense_model(void) {
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path || !*path) path = "models/smollm2.gguf";
    FILE *f = fopen(path, "rb");
    if (!f) { printf("  (no model at %s; set DAVROS_TEST_MODEL) skipped\n", path); return; }
    fclose(f);

    ThreadPool *tp[2] = { threadpool_create(POOL_THREADS), threadpool_create(POOL_THREADS) };
    static LoadedModel M;
    static Tokenizer T;
    memset(&M, 0, sizeof(M));
    memset(&T, 0, sizeof(T));
    if (load_gguf_model(&M, path, true, 0, tp[0], false) != TN_OK ||
        tokenizer_load_from_gguf(&T, &M.gguf_hdr) != TN_OK) {
        printf("  (could not load %s) skipped\n", path);
        threadpool_destroy(tp[0]);
        threadpool_destroy(tp[1]);
        return;
    }
    static const char *const prompts[2] = {
        "The capital of France is",
        "Here is a short story about a dragon who learned to bake bread:",
    };
    int toks[2][N_PROMPT_MAX];
    RunState st[2];
    memset(st, 0, sizeof(st));
    Decode a[2];
    int max_seq = N_PROMPT_MAX + N_GEN + 1;
    int ok = 1;
    for (int t = 0; t < 2; t++) {
        int n = tokenizer_encode(&T, prompts[t], strlen(prompts[t]), toks[t], N_PROMPT_MAX);
        ok &= n > 2 && run_state_alloc(&st[t], &M.config, max_seq) == TN_OK;
        memset(&a[t], 0, sizeof(a[t]));
        a[t].cfg = &M.config; a[t].w = &M.weights; a[t].mc = &M.moe_config;
        a[t].state = &st[t]; a[t].tp = tp[t]; a[t].prompt = toks[t]; a[t].n_prompt = n;
        /* Both threads prefill batched: a buffer only the multi-token
         * kernels use (Q8_0 tokens, AMX packing) is shared only if both
         * threads reach it (review 2026-11-15: with one thread batched, two
         * planted statics there passed). */
        a[t].prefill_batched = 1;
    }
    TEST_ASSERT(ok, "dense: two RunStates on one model");
    if (ok) check_concurrent(a, "dense: concurrent decode equals decode alone");
    for (int t = 0; t < 2; t++) run_state_free(&st[t]);
    tokenizer_free(&T);
    loaded_model_free(&M);
    threadpool_destroy(tp[0]);
    threadpool_destroy(tp[1]);
}

/* ── Qwen3-MoE, synthetic ───────────────────────────────────────────────── */

/* Shape of test_gguf_loader_qwen3moe.c's Q4_K-experts fixture, with two
 * layers and a vocabulary large enough for the prompts to diverge. */
#define Q_DIM        512
#define Q_LAYERS     2
#define Q_HEADS      4
#define Q_KV_HEADS   2
#define Q_HEAD_DIM   32
#define Q_VOCAB      64
#define Q_EXPERTS    16
#define Q_TOPK       4
#define Q_EXP_HID    256
#define Q_SEQ        (N_PROMPT_MAX + N_GEN + 1)
#define Q_MAX_BUFS   64

static void *g_qbufs[Q_MAX_BUFS];
static int g_nqbufs;

static void add_meta_u32(GGUFHeader *h, const char *key, uint32_t v) {
    GGUFMeta *m = &h->meta[h->n_meta++];
    memset(m, 0, sizeof(*m));
    strncpy(m->key, key, GGUF_MAX_KEY_LEN - 1);
    m->val_type = GGUF_VAL_UINT32;
    m->val.u32 = v;
}

static void add_tensor(GGUFHeader *h, const char *name, int type, void *data, size_t bytes,
                       uint64_t d0, uint64_t d1) {
    GGUFTensor *t = &h->tensors[h->n_tensors++];
    memset(t, 0, sizeof(*t));
    strncpy(t->name, name, GGUF_MAX_KEY_LEN - 1);
    t->type = (GGUFType)type;
    t->data = data;
    t->size_bytes = bytes;
    t->n_dims = d1 ? 2 : 1;
    t->dims[0] = d0;
    t->dims[1] = d1;
    g_qbufs[g_nqbufs++] = data;
}

/* F32 tensor of n values from a fixed hash of (seed, index), in [-amp, amp]
 * around `bias`. */
static void add_f32(GGUFHeader *h, const char *name, uint64_t n, uint32_t seed, float bias,
                    float amp, uint64_t d0, uint64_t d1) {
    float *b = (float *)malloc(n * sizeof(float));
    for (uint64_t i = 0; i < n; i++) {
        uint32_t x = (uint32_t)i * 2654435761u ^ seed * 40503u;
        x ^= x >> 15; x *= 2246822519u; x ^= x >> 13;
        b[i] = bias + amp * ((float)(x & 0xffff) / 32768.0f - 1.0f);
    }
    add_tensor(h, name, GGUF_TYPE_F32, b, n * sizeof(float), d0, d1);
}

/* Q4_K stacked experts: valid super-blocks with varied scales and nibbles
 * (the bytes need not mean anything; the test compares runs). */
static void add_q4k_experts(GGUFHeader *h, const char *name, int rows, int cols, uint32_t seed) {
    size_t n_blocks = (size_t)Q_EXPERTS * (size_t)rows * (size_t)(cols / 256);
    uint8_t *b = (uint8_t *)malloc(n_blocks * 144);
    for (size_t k = 0; k < n_blocks; k++) {
        uint8_t *blk = b + k * 144;
        uint16_t d = 0x2000 + (uint16_t)((k * 7 + seed) % 512);     /* ~0.008 .. 0.03 */
        uint16_t dmin = 0x1c00 + (uint16_t)((k * 3 + seed) % 256);
        memcpy(blk, &d, 2);
        memcpy(blk + 2, &dmin, 2);
        for (int j = 0; j < 12; j++) blk[4 + j] = (uint8_t)((k * 5 + (size_t)j * 11 + seed) & 0x3f);
        for (int j = 0; j < 128; j++) blk[16 + j] = (uint8_t)((k * 13 + (size_t)j * 29 + seed) & 0xff);
    }
    add_tensor(h, name, GGUF_TYPE_Q4_K, b, n_blocks * 144, (uint64_t)cols,
               (uint64_t)rows * Q_EXPERTS);
}

static void build_qwen3moe(GGUFHeader *h, int down_f32) {
    memset(h, 0, sizeof(*h));
    h->version = 3;
    strncpy(h->arch, "qwen3moe", sizeof(h->arch) - 1);
    add_meta_u32(h, "qwen3moe.embedding_length", Q_DIM);
    add_meta_u32(h, "qwen3moe.block_count", Q_LAYERS);
    add_meta_u32(h, "qwen3moe.attention.head_count", Q_HEADS);
    add_meta_u32(h, "qwen3moe.attention.head_count_kv", Q_KV_HEADS);
    add_meta_u32(h, "qwen3moe.feed_forward_length", Q_DIM);
    add_meta_u32(h, "qwen3moe.expert_count", Q_EXPERTS);
    add_meta_u32(h, "qwen3moe.expert_used_count", Q_TOPK);
    add_meta_u32(h, "qwen3moe.expert_feed_forward_length", Q_EXP_HID);
    add_meta_u32(h, "qwen3moe.attention.key_length", Q_HEAD_DIM);
    add_meta_u32(h, "qwen3moe.context_length", Q_SEQ);
    add_f32(h, "token_embd.weight", (uint64_t)Q_VOCAB * Q_DIM, 1, 0.0f, 1.0f, Q_DIM, Q_VOCAB);
    add_f32(h, "output.weight", (uint64_t)Q_VOCAB * Q_DIM, 2, 0.0f, 0.1f, Q_DIM, Q_VOCAB);
    add_f32(h, "output_norm.weight", Q_DIM, 3, 1.0f, 0.1f, Q_DIM, 0);
    for (int l = 0; l < Q_LAYERS; l++) {
        char n[96];
        uint32_t s = 100u * (uint32_t)(l + 1);
#define NAME(suffix) (snprintf(n, sizeof(n), "blk.%d." suffix, l), n)
        add_f32(h, NAME("attn_norm.weight"), Q_DIM, s + 1, 1.0f, 0.1f, Q_DIM, 0);
        add_f32(h, NAME("ffn_norm.weight"), Q_DIM, s + 2, 1.0f, 0.1f, Q_DIM, 0);
        add_f32(h, NAME("attn_q_norm.weight"), Q_HEAD_DIM, s + 3, 1.0f, 0.1f, Q_HEAD_DIM, 0);
        add_f32(h, NAME("attn_k_norm.weight"), Q_HEAD_DIM, s + 4, 1.0f, 0.1f, Q_HEAD_DIM, 0);
        add_f32(h, NAME("attn_q.weight"), (uint64_t)Q_HEADS * Q_HEAD_DIM * Q_DIM, s + 5, 0.0f,
                0.05f, Q_DIM, Q_HEADS * Q_HEAD_DIM);
        add_f32(h, NAME("attn_k.weight"), (uint64_t)Q_KV_HEADS * Q_HEAD_DIM * Q_DIM, s + 6, 0.0f,
                0.05f, Q_DIM, Q_KV_HEADS * Q_HEAD_DIM);
        add_f32(h, NAME("attn_v.weight"), (uint64_t)Q_KV_HEADS * Q_HEAD_DIM * Q_DIM, s + 7, 0.0f,
                0.05f, Q_DIM, Q_KV_HEADS * Q_HEAD_DIM);
        add_f32(h, NAME("attn_output.weight"), (uint64_t)Q_DIM * Q_HEADS * Q_HEAD_DIM, s + 8,
                0.0f, 0.05f, Q_HEADS * Q_HEAD_DIM, Q_DIM);
        add_f32(h, NAME("ffn_gate_inp.weight"), (uint64_t)Q_DIM * Q_EXPERTS, s + 9, 0.0f, 0.5f,
                Q_DIM, Q_EXPERTS);
        add_q4k_experts(h, NAME("ffn_gate_exps.weight"), Q_EXP_HID, Q_DIM, s + 10);
        add_q4k_experts(h, NAME("ffn_up_exps.weight"), Q_EXP_HID, Q_DIM, s + 11);
        if (down_f32)
            add_f32(h, NAME("ffn_down_exps.weight"), (uint64_t)Q_EXPERTS * Q_DIM * Q_EXP_HID,
                    s + 12, 0.0f, 0.05f, Q_EXP_HID, (uint64_t)Q_DIM * Q_EXPERTS);
        else
            add_q4k_experts(h, NAME("ffn_down_exps.weight"), Q_DIM, Q_EXP_HID, s + 12);
#undef NAME
    }
}

static void check_qwen3moe(int down_f32, const char *what) {
    GGUFHeader *h = (GGUFHeader *)malloc(sizeof(GGUFHeader));
    build_qwen3moe(h, down_f32);
    Config cfg;
    MoEConfig mc;
    TransformerWeights w;
    GGUFWeightStore *store = NULL;
    memset(&w, 0, sizeof(w));
    int w_ok = 0, moe_ok = 0, loaded = 0;
    int ok = config_from_gguf(&cfg, h) == TN_OK && moe_config_from_gguf(&mc, h) == TN_OK &&
             mc.has_qk_norm && mc.is_moe;
    ok = ok && (w_ok = weights_alloc_pointers(&w, &cfg) == TN_OK);
    ok = ok && (moe_ok = moe_weights_alloc(&w, &cfg, &mc) == TN_OK);
    ok = ok && (loaded = weights_from_gguf(&w, &cfg, h, &store) == TN_OK);
    TEST_ASSERT(ok && w.expert_w13_quant_type == GGUF_TYPE_Q4_K, "qwen3moe fixture loads");

    ThreadPool *tp[2] = { threadpool_create(POOL_THREADS), threadpool_create(POOL_THREADS) };
    RunState st[2];
    memset(st, 0, sizeof(st));
    int prompts[2][N_PROMPT_MAX];
    Decode a[2];
    for (int t = 0; ok && t < 2; t++) {
        ok = run_state_alloc_ex(&st[t], &cfg, Q_SEQ, true) == TN_OK &&
             qwen3moe_run_state_alloc(&st[t], &cfg, &mc, Q_SEQ) == TN_OK;
        for (int i = 0; i < 8; i++) prompts[t][i] = (i * 7 + t * 29 + 3) % Q_VOCAB;
        memset(&a[t], 0, sizeof(a[t]));
        a[t].cfg = &cfg; a[t].w = &w; a[t].mc = &mc;
        a[t].state = &st[t]; a[t].tp = tp[t]; a[t].prompt = prompts[t]; a[t].n_prompt = 8;
    }
    TEST_ASSERT(ok, "qwen3moe: two RunStates");
    if (ok) check_concurrent(a, what);
    for (int t = 0; t < 2; t++) {
        qwen3moe_run_state_free(&st[t], &cfg);
        run_state_free(&st[t]);
    }
    threadpool_destroy(tp[0]);
    threadpool_destroy(tp[1]);
    if (store) weights_free_gguf(store);
    if (moe_ok) moe_weights_free(&w, &mc);
    if (w_ok) weights_free_pointers(&w);
    for (int i = 0; i < g_nqbufs; i++) free(g_qbufs[i]);
    g_nqbufs = 0;
    free(h);
    (void)loaded;
}

static void test_qwen3moe(void) {
    check_qwen3moe(0, "qwen3moe, fused experts: concurrent decode equals decode alone");
    check_qwen3moe(1, "qwen3moe, F32 down experts: concurrent decode equals decode alone");
}

/* ── Sampling alone ─────────────────────────────────────────────────────── */

#define S_VOCAB 49152
#define S_DRAWS 200

typedef struct {
    float logits[S_VOCAB];
    float work[S_VOCAB];
    int   ref[S_DRAWS], out[S_DRAWS];
    int   seed;
} SampleRun;

/* S_DRAWS top-p draws from fixed logits with a wide nucleus. */
static void *sample_thread(void *arg) {
    SampleRun *r = (SampleRun *)arg;
    unsigned long long rng;
    rng_seed(&rng, (unsigned long long)r->seed);
    for (int i = 0; i < S_DRAWS; i++) {
        memcpy(r->work, r->logits, sizeof(r->work));
        r->out[i] = sample_top_p(r->work, S_VOCAB, 0.95f, &rng);
    }
    return NULL;
}

static void test_sampler_concurrent(void) {
    static SampleRun r[2];
    for (int t = 0; t < 2; t++) {
        r[t].seed = 11 + t;
        for (int i = 0; i < S_VOCAB; i++) {
            uint32_t x = (uint32_t)i * 2654435761u ^ (uint32_t)(t + 1) * 97u;
            x ^= x >> 13;
            r[t].logits[i] = 4.0f * (float)(x & 0xfff) / 4096.0f;   /* thousands in the nucleus */
        }
        sample_thread(&r[t]);
        memcpy(r[t].ref, r[t].out, sizeof(r[t].ref));
    }
    pthread_t th[2];
    for (int t = 0; t < 2; t++)
        TEST_ASSERT(pthread_create(&th[t], NULL, sample_thread, &r[t]) == 0, "thread started");
    for (int t = 0; t < 2; t++) pthread_join(th[t], NULL);
    for (int t = 0; t < 2; t++)
        TEST_ASSERT(memcmp(r[t].ref, r[t].out, sizeof(r[t].ref)) == 0,
                    "top-p draws on two threads equal the draws alone");
}

int main(void) {
    printf("=== two forward passes at once ===\n");
    tn_simd_init();
    RUN_TEST(test_sampler_concurrent);
    RUN_TEST(test_dense_model);
    RUN_TEST(test_qwen3moe);
    TEST_SUMMARY();
}
