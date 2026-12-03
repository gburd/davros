/*
 * tests/test_batch_core_pool.c - decoder embeddings as prompt-only rows of
 * the batch core (2026-12-03, ROADMAP 3.21). Needs a model:
 * DAVROS_TEST_MODEL or models/smollm2-q8_0.gguf (skipped when absent).
 *
 * A job with gp.pool_out runs its prompt and samples nothing; the batch core
 * adds each prompt row's final-norm hidden state into pool_out (the one
 * row for first or last pooling). Checked, for each pooling: such a job run
 * beside a generating job, then finished with embed_pool_finish(), gives
 * the vector embed_ids() gives for the same ids alone, and the generating
 * job's text equals its text run alone. A model without a pooling_type
 * gets each pooling forced on its Config: the rows are the same rows.
 */
#include "test_harness.h"
#include "cli/model_load.h"
#include "engine/batch_core.h"
#include "kv_cache/kv_strategy.h"
#include "math/simd_dispatch.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/embed.h"
#include "transformer/encoder.h"
#include "transformer/gen_params.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAX_TOK 16

static LoadedModel M;
static Tokenizer T;
static ThreadPool *TP;

/* Runs jobs[0..n) to the end in bc, the generating ones' text into text[i]. */
static void run_jobs(BatchCore *bc, BatchCoreJob *jobs, int n, char text[][512]) {
    for (int i = 0; i < n; i++) batch_core_add(bc, &jobs[i]);
    int finished = 0;
    while (finished < n) {
        batch_core_iterate(bc);
        for (int i = 0; i < n; i++) {
            BatchCoreJob *j = &jobs[i];
            size_t used = strlen(text[i]);
            for (size_t p = 0; p < j->out_len; p += strlen(j->out + p) + 1) {
                size_t k = strlen(j->out + p);
                if (used + k < 512) { memcpy(text[i] + used, j->out + p, k + 1); used += k; }
            }
            j->out_len = 0;
            j->out_pieces = 0;
        }
        while (batch_core_take_done(bc)) finished++;
    }
    for (int i = 0; i < n; i++) { free(jobs[i].out); jobs[i].out = NULL; jobs[i].out_cap = 0; }
}

/* A generating job (prompt, greedy) or, with pool, a prompt-only job of ids. */
static void job_init(BatchCoreJob *j, GenerationParams *gp, GenerationStats *st, atomic_int *ab,
                     const char *prompt, int *ids, int n_ids, float *pool, int pooling) {
    memset(j, 0, sizeof(*j));
    gen_params_default(gp);
    gp->max_tokens = MAX_TOK;
    gp->raw_prompt = true;
    gp->sampler.temperature = 0.0f;
    memset(st, 0, sizeof(*st));
    gp->stats = st;
    if (pool) {
        gp->prompt_ids = ids;
        gp->n_prompt_ids = n_ids;
        gp->max_tokens = 0;
        gp->pool_out = pool;
        gp->pool_mode = pooling;
        memset(pool, 0, (size_t)M.config.dim * sizeof(float));
    }
    atomic_store(ab, 0);
    j->prompt = prompt;
    j->gp = gp;
    j->abort = ab;
}

static float max_diff(const float *a, const float *b, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; i++) m = fmaxf(m, fabsf(a[i] - b[i]));
    return m;
}

int main(void) {
    tn_simd_init();
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    if (!f) { printf("  (no model at %s; set DAVROS_TEST_MODEL) skipped\n", path); TEST_SUMMARY(); }
    fclose(f);
    KVStrategyOptions ko;
    memset(&ko, 0, sizeof(ko));
    ko.ctx_size = 1024;
    kv_strategy_set_options(&ko);
    TP = threadpool_create(4);
    memset(&M, 0, sizeof(M));
    if (load_gguf_model(&M, path, true, 0, TP, false) != TN_OK ||
        tokenizer_load_from_gguf(&T, &M.gguf_hdr) != TN_OK || M.config.is_encoder ||
        moe_is_recurrent(&M.moe_config) || !batch_core_supported(&M.weights, &M.moe_config)) {
        printf("  (model %s not a batched decoder with a stateless KV) skipped\n", path);
        threadpool_destroy(TP);
        TEST_SUMMARY();
    }
    const int dim = M.config.dim;
    static const char text_in[] = "The lighthouse keeper lit the lantern as the storm rolled in "
                                  "over the harbour, and the fog bell rang across the rocks.";
    static int ids[256];
    const int n_ids = embed_tokenize(&M.config, &T, text_in, strlen(text_in), ids, 256);
    TEST_ASSERT(n_ids > 8, "the input tokenizes");
    static const char gen_prompt[] = "Once upon a time, in a village by the sea,";
    float *want = (float *)malloc((size_t)dim * sizeof(float));
    float *got = (float *)malloc((size_t)dim * sizeof(float));
    const int model_pooling = M.config.pooling;

    for (int paged = 0; paged < 2 && n_ids > 8; paged++) {
        PrefixCache pc;
        prefix_cache_init(&pc, M.state->max_seq_len);
        BatchCoreOptions o;
        memset(&o, 0, sizeof(o));
        o.n_slots = 2; o.max_batch_rows = 32; o.groups = 1;
        o.kv_block_size = paged ? 16 : -1;
        BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, &pc, NULL, &M.moe_config,
                                          &T, TP, &o);
        TEST_ASSERT(bc != NULL, "batch core with two slots");
        if (!bc) break;
        /* The generating job's text alone, for the check beside the pool job. */
        static BatchCoreJob jobs[2];
        static GenerationParams gp[2];
        static GenerationStats st[2];
        static atomic_int ab[2];
        static char alone[1][512], text[2][512];
        memset(alone, 0, sizeof(alone));
        job_init(&jobs[0], &gp[0], &st[0], &ab[0], gen_prompt, NULL, 0, NULL, 0);
        run_jobs(bc, jobs, 1, alone);
        for (int pooling = ENC_POOL_MEAN; pooling <= ENC_POOL_LAST; pooling++) {
            M.config.pooling = pooling;
            TEST_ASSERT(embed_ids(&M.config, &M.weights, &M.moe_config, M.state, ids, n_ids, want,
                                  TP, NULL, NULL) == TN_OK, "embed_ids alone");
            memset(text, 0, sizeof(text));
            job_init(&jobs[0], &gp[0], &st[0], &ab[0], gen_prompt, NULL, 0, NULL, 0);
            job_init(&jobs[1], &gp[1], &st[1], &ab[1], NULL, ids, n_ids, got, pooling);
            run_jobs(bc, jobs, 2, text);
            TEST_ASSERT(st[1].finish_reason == GEN_FINISH_STOP && text[1][0] == '\0',
                        "the prompt-only job stops after its prompt, with no text");
            embed_pool_finish(&M.config, got, n_ids);
            const float d = max_diff(want, got, dim);
            printf("  %s pooling %d: max |batched - embed_ids| = %.2e\n",
                   paged ? "paged" : "slots", pooling, (double)d);
            TEST_ASSERT(d < 1e-4f, "the pooled rows give embed_ids' vector");
            TEST_ASSERT(strcmp(text[0], alone[0]) == 0, "the generating job's text is unchanged");
        }
        M.config.pooling = model_pooling;
        batch_core_destroy(bc);
        prefix_cache_free(&pc);
    }
    free(want);
    free(got);
    tokenizer_free(&T);
    loaded_model_free(&M);
    threadpool_destroy(TP);
    TEST_SUMMARY();
}
