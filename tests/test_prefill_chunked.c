/*
 * tests/test_prefill_chunked.c — generate_ex prefills the prompt in chunks
 * through the batched forward (2026-11-10) and must produce exactly the text
 * of the token-by-token path. Needs a model: DAVROS_TEST_MODEL or
 * models/smollm2-q8_0.gguf (skipped when absent).
 *
 * The token-by-token reference is gen_session driven with
 * transformer_forward() per row, which is what generate_ex did before.
 * Prompts: short (no chunking: 1 row), longer than one chunk (128 rows),
 * an exact multiple of the chunk, greedy and seeded sampling.
 */
#include "test_harness.h"
#include "cli/model_load.h"
#include "math/simd_dispatch.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/forward.h"
#include "transformer/gen_session.h"
#include "transformer/generate.h"
#include "eval/perplexity.h"
#include "kv_cache/sliding_window.h"
#include <math.h>

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static LoadedModel M;
static Tokenizer T;
static ThreadPool *TP;

typedef struct { char text[8192]; size_t len; } Out;

static int collect(const char *piece, void *ud) {
    Out *o = (Out *)ud;
    size_t n = strlen(piece);
    if (o->len + n < sizeof(o->text)) { memcpy(o->text + o->len, piece, n + 1); o->len += n; }
    return 0;
}

static void token_by_token(const char *prompt, const GenerationParams *gp, Out *o) {
    GenSession g;
    M.state->current_pos = 0;
    if (gen_session_begin(&g, &M.config, &M.weights, M.state, &M.moe_config, &T, TP, prompt, gp,
                          collect, o) == 0) {
        int tok, pos;
        while (gen_session_input(&g, &tok, &pos))
            gen_session_consume(&g, transformer_forward(tok, pos, &M.config, &M.weights, M.state,
                                                        &M.moe_config, TP));
    }
    gen_session_end(&g);
}

static void compare(const char *name, const char *prompt, float temp) {
    GenerationParams gp;
    gen_params_default(&gp);
    gp.max_tokens = 24;
    gp.sampler.temperature = temp;
    gp.seed = 1234;
    gp.raw_prompt = true;               /* the prompt length is what we control */
    static Out a, b;
    memset(&a, 0, sizeof(a));
    memset(&b, 0, sizeof(b));
    token_by_token(prompt, &gp, &a);
    M.state->current_pos = 0;
    generate_ex(&M.config, &M.weights, M.state, &M.moe_config, &T, TP, prompt, &gp, collect, &b);
    int same = strcmp(a.text, b.text) == 0 && a.len > 0;
    if (!same) printf("  %s differs\n    one by one: %s\n    chunked:    %s\n", name, a.text, b.text);
    TEST_ASSERT(same, name);
}

static char *words(int n) {
    char *s = (char *)malloc((size_t)n * 8 + 32);
    strcpy(s, "Count:");
    for (int i = 0; i < n; i++) sprintf(s + strlen(s), " %d", i % 97);
    return s;
}

static void test_chunked_equals_token_by_token(void) {
    compare("short prompt, greedy", "The capital of France is", 0.0f);
    char *p300 = words(300), *p64 = words(64);
    compare("about 600 tokens (several chunks), greedy", p300, 0.0f);
    compare("about 600 tokens, seeded sampling", p300, 0.8f);
    compare("about 130 tokens (one chunk boundary), greedy", p64, 0.0f);
    free(p300);
    free(p64);
}

/* --perplexity runs each chunk's rows through the batched forward
 * (2026-11-19); its result must be the per-token NLL sum of the
 * token-by-token path, here recomputed with transformer_forward. */
static void test_perplexity_batched(void) {
    enum { N_CTX = 160, CHUNKS = 2 };   /* 159 rows: three passes, one partial */
    char *text = words(400);
    static int toks[4096];
    int n = tokenizer_encode(&T, text, strlen(text), toks, 4096);
    free(text);
    TEST_ASSERT(n >= N_CTX * CHUNKS, "enough tokens");
    double sum = 0.0;
    int scored = 0;
    for (int c = 0; c < CHUNKS; c++) {
        const int *ch = toks + c * N_CTX;
        sw_init(&M.state->sw, M.state->max_seq_len, 0);
        for (int j = 0; j < N_CTX - 1; j++) {
            const float *lg = transformer_forward(ch[j], j, &M.config, &M.weights, M.state, &M.moe_config, TP);
            if (j < N_CTX / 2) continue;
            sum += ppl_token_nll(lg, M.config.vocab_size, ch[j + 1]);
            scored++;
        }
    }
    PplOptions opt = { N_CTX, CHUNKS, -1, NULL };
    PplResult r;
    TEST_ASSERT(perplexity_eval(toks, n, &opt, &M.config, &M.weights, M.state, &M.moe_config, TP,
                                NULL, NULL, &r) == TN_OK, "perplexity runs");
    TEST_ASSERT_EQ(r.n_scored, scored, "the same rows scored");
    double ref = exp(sum / scored);
    if (fabs(r.ppl - ref) > 1e-4 * ref) printf("  batched %.6f, token by token %.6f\n", r.ppl, ref);
    TEST_ASSERT(fabs(r.ppl - ref) <= 1e-4 * ref, "batched PPL == token-by-token PPL");
}

int main(void) {
    printf("=== chunked prefill in generate_ex ===\n");
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path || !*path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    if (!f) { printf("  (no model at %s; set DAVROS_TEST_MODEL) skipped\n", path); TEST_SUMMARY(); }
    fclose(f);
    tn_simd_init();
    TP = threadpool_create(4);
    memset(&M, 0, sizeof(M));
    memset(&T, 0, sizeof(T));
    if (load_gguf_model(&M, path, true, 0, TP, false) != TN_OK || tokenizer_load_from_gguf(&T, &M.gguf_hdr) != TN_OK) {
        printf("  (could not load %s) skipped\n", path);
        threadpool_destroy(TP);
        TEST_SUMMARY();
    }
    RUN_TEST(test_chunked_equals_token_by_token);
    RUN_TEST(test_perplexity_batched);
    tokenizer_free(&T);
    loaded_model_free(&M);
    threadpool_destroy(TP);
    TEST_SUMMARY();
}
