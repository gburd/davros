/*
 * tests/test_batch_core_slots.c — which slot batch_core gives a request
 * (2026-11-11). Needs a model: DAVROS_TEST_MODEL or models/smollm2-q8_0.gguf
 * (skipped when absent).
 *
 * The case that broke: prompts that share only a short head ("Request 1: ..."
 * vs "Request 2: ..."). The slot whose cache matched the most tokens always
 * won, so every request after the first went to the same slot (2 tokens in
 * common), overwrote its long prefix, and the other slots kept theirs unused:
 * repeating a prompt reused 2 tokens instead of all but the last.
 *
 * Checked: with as many slots as prompts, the second pass over the same
 * prompts reuses each one's whole prefix (all but the last token), and the
 * text is identical to the first pass.
 *
 * 2026-11-17 (ROADMAP 3.3b): the same with the slots' KV in the block pool
 * (the default), where a prompt reuses every full 16-token block it shares
 * with a finished request, whichever slot ran it: the second pass runs all
 * four at once, so each repeat lands on a slot another request just used.
 *
 * 2026-12-03: a recurrent model (Qwen3.5, Mamba, Nemotron-H) reuses no
 * prefix, since its state cannot be rewound, so only the text checks run for
 * it; a model the block pool does not take (Mamba, Nemotron-H) checks the
 * paged leg's reuse as contiguous slots'.
 */
#include "test_harness.h"
#include "cli/model_load.h"
#include "engine/batch_core.h"
#include "kv_cache/kv_strategy.h"
#include "math/simd_dispatch.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/gen_params.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 4
#define MAX_TOK 24   /* the cache then holds prompt + reply: a repeat matches only the prompt part */

static LoadedModel M;
static Tokenizer T;
static ThreadPool *TP;

static void run_pass(BatchCore *bc, char prompts[N][2048], GenerationParams *gp, GenerationStats *st,
                     BatchCoreJob *jobs, atomic_int *ab, char text[N][1024], int one_at_a_time) {
    for (int i = 0; i < N; i++) {
        memset(&jobs[i], 0, sizeof(jobs[i]));
        gen_params_default(&gp[i]);
        gp[i].max_tokens = MAX_TOK;
        gp[i].raw_prompt = true;
        gp[i].sampler.temperature = 0.0f;
        memset(&st[i], 0, sizeof(st[i]));
        gp[i].stats = &st[i];
        atomic_store(&ab[i], 0);
        jobs[i].prompt = prompts[i];
        jobs[i].gp = &gp[i];
        jobs[i].use_cache = 1;
        jobs[i].abort = &ab[i];
        text[i][0] = '\0';
    }
    int added = 0, finished = 0;
    while (finished < N) {
        /* one_at_a_time: each request starts after the previous one is done,
         * so every slot is free when it picks (the case that broke). */
        if (added < N && (!one_at_a_time || !batch_core_busy(bc))) batch_core_add(bc, &jobs[added++]);
        batch_core_iterate(bc);
        for (int i = 0; i < N; i++) {
            BatchCoreJob *j = &jobs[i];
            if (j->out_len) {
                size_t used = strlen(text[i]);
                for (size_t p = 0; p < j->out_len; p += strlen(j->out + p) + 1) {
                    size_t n = strlen(j->out + p);
                    if (used + n < 1024) { memcpy(text[i] + used, j->out + p, n + 1); used += n; }
                }
                j->out_len = 0;
                j->out_pieces = 0;
            }
        }
        while (batch_core_take_done(bc)) finished++;
    }
    for (int i = 0; i < N; i++) free(jobs[i].out);
}

int main(void) {
    tn_simd_init();
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    if (!f) { printf("  (no model at %s; set DAVROS_TEST_MODEL) skipped\n", path); TEST_SUMMARY(); }
    fclose(f);
    /* Each slot's whole context comes out of one pool: a large model's
     * full context in 4 slots would not fit in memory. */
    KVStrategyOptions ko;
    memset(&ko, 0, sizeof(ko));
    ko.ctx_size = 2048;
    kv_strategy_set_options(&ko);
    TP = threadpool_create(4);
    memset(&M, 0, sizeof(M));
    if (load_gguf_model(&M, path, true, 0, TP, false) != TN_OK ||
        tokenizer_load_from_gguf(&T, &M.gguf_hdr) != TN_OK ||
        !batch_core_supported(&M.weights, &M.moe_config)) {
        printf("  (model %s not usable for batching) skipped\n", path);
        threadpool_destroy(TP);
        TEST_SUMMARY();
    }
    const int reuse = !moe_is_recurrent(&M.moe_config);
    if (!reuse)
        printf("  (model %s is recurrent and reuses no prefix) reuse checks skipped\n", path);

    static char prompts[N][2048];
    static const char *const words[] = { "lighthouse", "keeper", "storm", "harbour", "lantern",
                                         "ship", "wave", "rock", "night", "tide", "fog", "bell" };
    unsigned seed = 7;
    for (int i = 0; i < N; i++) {
        /* Raw prompts behind a shared preamble of more than one 16-token
         * block: the head the prompts share is the test's, not the chat
         * template's (GigaChat's template adds a 1093-token system prompt,
         * DeepSeek's shares no full block). */
        int n = snprintf(prompts[i], sizeof(prompts[i]),
                         "Every request starts with this shared preamble, which runs past the "
                         "first block of the cache on any tokenizer. Request %d:", i);
        for (int w = 0; w < 120; w++) {
            seed = seed * 1103515245u + 12345u;
            n += snprintf(prompts[i] + n, sizeof(prompts[i]) - (size_t)n, " %s", words[(seed >> 16) % 12]);
        }
    }

    static PrefixCache pc;
    static char t0[N][1024];
    for (int paged = 0; paged < 2; paged++) {
        prefix_cache_init(&pc, M.state->max_seq_len);
        BatchCoreOptions o;
        memset(&o, 0, sizeof(o));
        o.n_slots = N; o.max_batch_rows = 64; o.groups = 1;
        o.kv_block_size = paged ? 16 : -1;
        const int blocks = batch_core_paged(&M.moe_config, &o);
        BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, &pc, NULL, &M.moe_config, &T, TP, &o);
        TEST_ASSERT(bc != NULL, "batch core with one slot per prompt");
        if (bc) {
            static GenerationParams gp[N];
            static GenerationStats st1[N], st2[N];
            static BatchCoreJob jobs[N];
            static atomic_int ab[N];
            static char t1[N][1024], t2[N][1024];
            run_pass(bc, prompts, gp, st1, jobs, ab, t1, 1);
            run_pass(bc, prompts, gp, st2, jobs, ab, t2, !paged);
            int reused = 1, same = 1;
            for (int i = 0; i < N; i++) {
                int want = blocks ? (st2[i].prompt_tokens - 1) / 16 * 16 : st2[i].prompt_tokens - 1;
                /* Paged, the first pass already shares the preamble's first
                 * block between the different prompts. */
                if (reuse && ((i == 0 && st1[i].cached_tokens != 0) ||
                              st2[i].cached_tokens < want ||
                              (blocks && i > 0 && st1[i].cached_tokens == 0))) {
                    printf("    request %d: %d then %d of %d prompt tokens reused\n", i,
                           st1[i].cached_tokens, st2[i].cached_tokens, st2[i].prompt_tokens);
                    reused = 0;
                }
                if (strcmp(t1[i], t2[i]) != 0) { printf("    request %d text differs\n", i); same = 0; }
                if (paged && strcmp(t0[i], t2[i]) != 0) { printf("    request %d paged text differs\n", i); same = 0; }
                if (!paged) memcpy(t0[i], t1[i], sizeof(t0[i]));
            }
            TEST_ASSERT(reused, blocks ? "paged: a repeated prompt reuses every full block, "
                                         "from any slot"
                                       : "a repeated prompt reuses its whole prefix when "
                                         "prompts share only a short head");
            TEST_ASSERT(same, paged ? "paged: text equals the contiguous slots' text, cached or not"
                                    : "text from cached prefixes == text computed fresh");
            batch_core_destroy(bc);
        }
        prefix_cache_free(&pc);
    }
    tokenizer_free(&T);
    loaded_model_free(&M);
    threadpool_destroy(TP);
    TEST_SUMMARY();
}
