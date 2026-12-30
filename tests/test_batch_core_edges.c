/*
 * tests/test_batch_core_edges.c - two edges of the batch core's paged KV
 * (ROADMAP 1.9). Needs a model: DAVROS_TEST_MODEL or
 * models/smollm2-q8_0.gguf (skipped when absent).
 *
 * Prompt lengths around one block: token-id prompts of one block less one,
 * one block and one block plus one (15, 16, 17; and 31, 32, 33) through the
 * block pool give the text the contiguous slots give, alone and all at
 * once, and a repeat reuses every full block before its last prompt row:
 * none of a 16-token prompt, 16 of a 17-token one.
 *
 * A request whose first sampled token ends it (its end token biased up),
 * in a step beside two that go on: it ends with no token and no text, the
 * two beside it give their text alone, and its slot serves the next
 * request.
 *
 * Pool accounting (ROADMAP 3.3): on a pool that holds two requests to
 * their ends under --admission reserve, the third of three sent at once
 * waits for room: batch_core_kv_waits counts it once, however many steps
 * it waits, none is preempted, the peak is what two held and never the
 * three's sum, and nothing is held when all have ended.
 *
 * A request alone with no block for its next row (row 3-171): it ends as
 * failed instead of being planned no row at every step, nothing stays
 * held, and the core serves the next request.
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

#define N 6
#define BS 16
#define MAX_TOK 12
#define CTX 128   /* 8 blocks: a core's pool holds one context at least */

static LoadedModel M;
static Tokenizer T;
static ThreadPool *TP;
static int g_ids[N][2 * BS + 1], g_n[N];
static GenerationParams g_gp[N];
static GenerationStats g_st[N];
static BatchCoreJob g_jobs[N];
static atomic_int g_ab[N];
static int g_use_cache = 1;
static long long g_held_max;   /* the most batch_core_kv_held() said after a step of run() */

/* Runs requests [0, n) of g_ids to the end in bc, one after the other or
 * all at once, their text into text[i] and their stats into g_st[i]. eos:
 * the request whose end token is biased up (-1: none). */
static void run(BatchCore *bc, int n, int at_once, int eos, char text[][512]) {
    static const float up[1] = { 1e4f };
    for (int i = 0; i < n; i++) {
        memset(&g_jobs[i], 0, sizeof(g_jobs[i]));
        gen_params_default(&g_gp[i]);
        g_gp[i].max_tokens = MAX_TOK;
        g_gp[i].raw_prompt = true;
        g_gp[i].sampler.temperature = 0.0f;
        g_gp[i].prompt_ids = g_ids[i];
        g_gp[i].n_prompt_ids = g_n[i];
        if (i == eos) {
            g_gp[i].bias_ids = &M.config.eos_token_id;
            g_gp[i].bias_vals = up;
            g_gp[i].n_bias = 1;
        }
        memset(&g_st[i], 0, sizeof(g_st[i]));
        g_gp[i].stats = &g_st[i];
        atomic_store(&g_ab[i], 0);
        g_jobs[i].gp = &g_gp[i];
        g_jobs[i].use_cache = g_use_cache;
        g_jobs[i].abort = &g_ab[i];
        text[i][0] = '\0';
    }
    int added = 0, finished = 0;
    while (finished < n) {
        while (added < n && (at_once || !batch_core_busy(bc))) {
            batch_core_add(bc, &g_jobs[added++]);
            if (!at_once) break;
        }
        batch_core_iterate(bc);
        if (batch_core_kv_held(bc) > g_held_max) g_held_max = batch_core_kv_held(bc);
        for (int i = 0; i < n; i++) {
            BatchCoreJob *j = &g_jobs[i];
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
    for (int i = 0; i < n; i++) free(g_jobs[i].out);
}

/* budget: the pool's positions (0: what kv_strategy gives); reserve:
 * --admission reserve. */
static BatchCore *core_ex(PrefixCache *pc, int paged, long long budget, int reserve) {
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = 3; o.max_batch_rows = 64; o.groups = 1;
    o.kv_block_size = paged ? BS : -1;
    o.kv_budget_tokens = budget;
    o.admission = reserve ? BATCH_CORE_ADMIT_RESERVE : BATCH_CORE_ADMIT_ESTIMATE;
    prefix_cache_init(pc, M.state->max_seq_len);
    return batch_core_create(&M.config, &M.weights, M.state, pc, NULL, &M.moe_config, &T, TP, &o);
}

static BatchCore *core(PrefixCache *pc, int paged) { return core_ex(pc, paged, 0, 0); }

/* Prompt lengths of k blocks less one, k blocks and k blocks plus one. */
static void block_edges(void) {
    static char flat[N][512], alone[N][512], mixed[N][512], again[N][512];
    static GenerationStats st_again[N];
    PrefixCache pc;
    BatchCore *bc = core(&pc, 0);
    TEST_ASSERT(bc != NULL, "block edges: a core with contiguous slots");
    if (bc) { run(bc, N, 0, -1, flat); batch_core_destroy(bc); }
    prefix_cache_free(&pc);
    bc = core(&pc, 1);
    TEST_ASSERT(bc != NULL && batch_core_kv_block(bc) == BS,
                "block edges: a core with a block pool");
    if (!bc) { prefix_cache_free(&pc); return; }
    run(bc, N, 0, -1, alone);
    run(bc, N, 0, -1, again);
    memcpy(st_again, g_st, sizeof(st_again));
    run(bc, N, 1, -1, mixed);
    for (int i = 0; i < N; i++) {
        char msg[160];
        const int n = g_n[i], want = (n - 1) / BS * BS;
        snprintf(msg, sizeof(msg), "block edges: %d prompt tokens through the pool give the "
                 "contiguous slots' text", n);
        TEST_ASSERT(flat[i][0] && strcmp(alone[i], flat[i]) == 0, msg);
        snprintf(msg, sizeof(msg), "block edges: %d prompt tokens: a repeat reuses %d (got %d) "
                 "and gives the same text", n, want, st_again[i].cached_tokens);
        TEST_ASSERT(st_again[i].cached_tokens == want && strcmp(again[i], flat[i]) == 0, msg);
        snprintf(msg, sizeof(msg), "block edges: %d prompt tokens beside the five others give "
                 "the same text", n);
        TEST_ASSERT(g_st[i].prompt_tokens == n && strcmp(mixed[i], flat[i]) == 0, msg);
    }
    TEST_ASSERT_EQ(batch_core_kv_committed(bc), 0, "block edges: every block back in the pool");
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
}

/* A request whose first sampled token is its end token, beside two that go on. */
static void first_token_ends(void) {
    static char alone[3][512], mixed[3][512], after[3][512];
    PrefixCache pc;
    BatchCore *bc = core(&pc, 1);
    TEST_ASSERT(bc != NULL, "first token ends: a core with a block pool");
    if (!bc) { prefix_cache_free(&pc); return; }
    run(bc, 3, 0, -1, alone);
    run(bc, 3, 1, 1, mixed);
    TEST_ASSERT(g_st[1].completion_tokens == 0 && g_st[1].hit_eos &&
                g_st[1].finish_reason == GEN_FINISH_STOP && mixed[1][0] == '\0',
                "first token ends: the request ends on its first sample with no token and no text");
    TEST_ASSERT(g_st[1].prompt_tokens == g_n[1], "first token ends: its whole prompt was counted");
    TEST_ASSERT(alone[0][0] && strcmp(mixed[0], alone[0]) == 0 && strcmp(mixed[2], alone[2]) == 0,
                "first token ends: the two requests beside it give their text alone");
    TEST_ASSERT(g_st[0].completion_tokens == MAX_TOK || g_st[0].hit_eos,
                "first token ends: a request beside it ran to its own end");
    /* Its slot and blocks serve the next requests. */
    run(bc, 3, 1, -1, after);
    TEST_ASSERT(strcmp(after[1], alone[1]) == 0 && strcmp(after[0], alone[0]) == 0,
                "first token ends: the same three afterwards give their text alone");
    TEST_ASSERT_EQ(batch_core_kv_committed(bc), 0,
                   "first token ends: every block back in the pool");
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
}

/* A request that waits for KV room moves the counter; the peak. */
static void pool_accounting(void) {
    static char alone[3][512], mixed[3][512];
    PrefixCache pc;
    /* Requests of 33, 32 and 31 prompt tokens and MAX_TOK more each: 3 blocks at their ends
     * (the last: 2 for its prompt). The pool, one context of 8 blocks, holds two of them to
     * their ends and not three. No prompt cache: every block a request holds is its own. */
    for (int i = 0; i < 3; i++) {
        g_n[i] = g_n[5 - i];
        memcpy(g_ids[i], g_ids[5 - i], sizeof(g_ids[i]));
    }
    g_use_cache = 0;
    BatchCore *bc = core_ex(&pc, 1, CTX, 1);
    TEST_ASSERT(bc != NULL && batch_core_kv_budget(bc) == CTX &&
                    batch_core_admission(bc) == BATCH_CORE_ADMIT_RESERVE,
                "pool accounting: a pool of 8 blocks under --admission reserve");
    if (!bc) { prefix_cache_free(&pc); return; }
    g_held_max = 0;
    run(bc, 3, 0, -1, alone);
    TEST_ASSERT_EQ(batch_core_kv_waits(bc), 0, "pool accounting: one at a time, none waits");
    TEST_ASSERT_EQ(batch_core_kv_peak(bc), 3 * BS,
                   "pool accounting: one request's peak is its 3 blocks");
    /* The count other threads read (row 3-175): a running request's blocks, none once it ended. */
    TEST_ASSERT_EQ(g_held_max, 3 * BS,
                   "pool accounting: the count noted between steps reaches them");
    TEST_ASSERT_EQ(batch_core_kv_held(bc), 0,
                   "pool accounting: the noted count is 0 when all ended");
    run(bc, 3, 1, -1, mixed);
    TEST_ASSERT_EQ(batch_core_kv_waits(bc), 1,
                   "pool accounting: of three at once the third waited for KV room, counted once");
    TEST_ASSERT_EQ(batch_core_preemptions(bc), 0, "pool accounting: none was preempted");
    const long long peak = batch_core_kv_peak(bc);
    TEST_ASSERT_EQ(peak, 6 * BS, "pool accounting: the peak is two requests' blocks, not three's");
    int same = 1;
    for (int i = 0; i < 3; i++) same &= alone[i][0] && strcmp(mixed[i], alone[i]) == 0;
    TEST_ASSERT(same, "pool accounting: each of the three gives its text alone");
    TEST_ASSERT_EQ(batch_core_kv_committed(bc), 0, "pool accounting: nothing held at the end");
    TEST_ASSERT_EQ(batch_core_kv_peak(bc), peak, "pool accounting: the peak stays when all ended");
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
    g_use_cache = 1;
}

/* A request alone whose next row has no block. A core's pool holds one
 * context (here 8 blocks), which is all a request may ask for, so the test
 * raises the config's context after the core was made: a prompt of one
 * context and one token more is then taken, and its position CTX would be
 * in a ninth block. */
static void lone_past_pool(void) {
    static char before[1][512], after[1][512];
    static int ids[CTX + 1];
    PrefixCache pc;
    BatchCore *bc = core_ex(&pc, 1, CTX, 0);
    TEST_ASSERT(bc != NULL && batch_core_kv_budget(bc) == CTX,
                "lone past the pool: a pool of 8 blocks");
    if (!bc) { prefix_cache_free(&pc); return; }
    run(bc, 1, 0, -1, before);
    for (int k = 0; k <= CTX; k++) ids[k] = g_ids[5][k % g_n[5]];
    BatchCoreJob job;
    GenerationParams gp;
    GenerationStats st;
    atomic_int ab;
    atomic_store(&ab, 0);
    memset(&job, 0, sizeof(job));
    memset(&st, 0, sizeof(st));
    gen_params_default(&gp);
    gp.max_tokens = MAX_TOK;
    gp.raw_prompt = true;
    gp.sampler.temperature = 0.0f;
    gp.prompt_ids = ids;
    gp.n_prompt_ids = CTX + 1;
    gp.stats = &st;
    job.gp = &gp;
    job.abort = &ab;
    M.config.seq_len = 2 * CTX;
    batch_core_add(bc, &job);
    /* Its 128 rows that have blocks take 2 steps of 64; the step after has none to plan. */
    int done = 0;
    for (int it = 0; it < 64 && !done; it++) {
        batch_core_iterate(bc);
        done = batch_core_take_done(bc) != NULL;
    }
    TEST_ASSERT(done, "lone past the pool: the request ends");
    TEST_ASSERT(done && st.finish_reason == GEN_FINISH_ERROR,
                "lone past the pool: it ends as failed");
    if (!done) {   /* still running: cancelled, so that the core can be freed */
        atomic_store(&ab, 1);
        batch_core_iterate(bc);
        (void)batch_core_take_done(bc);
    }
    M.config.seq_len = CTX;
    free(job.out);
    TEST_ASSERT_EQ(batch_core_kv_peak(bc), CTX, "lone past the pool: it held the pool's 8 blocks");
    TEST_ASSERT_EQ(batch_core_kv_committed(bc), 0, "lone past the pool: nothing held after it");
    run(bc, 1, 0, -1, after);
    TEST_ASSERT(before[0][0] && strcmp(after[0], before[0]) == 0,
                "lone past the pool: the next request gives its text");
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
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
    ko.ctx_size = CTX;
    kv_strategy_set_options(&ko);
    TP = threadpool_create(4);
    memset(&M, 0, sizeof(M));
    if (load_gguf_model(&M, path, true, 0, TP, false) != TN_OK ||
        tokenizer_load_from_gguf(&T, &M.gguf_hdr) != TN_OK || M.config.is_encoder ||
        moe_is_recurrent(&M.moe_config) || !batch_core_supported(&M.weights, &M.moe_config) ||
        M.config.eos_token_id < 0) {
        printf("  (model %s not a batched decoder with a stateless KV and an end token) skipped\n",
               path);
        threadpool_destroy(TP);
        TEST_SUMMARY();
    }
    /* Prompts of real text, cut to the lengths: each its own, so no request
     * finds another's blocks. */
    static const char *const text[N] = {
        "The lighthouse keeper lit the lantern as the storm rolled in over the harbour and the "
        "fog bell rang across the rocks while the last of the fishing boats came round the point "
        "with their lamps lit and their nets stowed for the night",
        "Every morning the baker opened the shop before the sun was up and set out the loaves "
        "and the small cakes on the long wooden counter, and by the time the first customers "
        "came down the hill the whole street smelled of warm bread",
        "A train crossed the long bridge at night in the rain while the river ran under it, "
        "brown and fast after a week of storms in the hills, and the passengers in the last "
        "carriage watched the lights of the town slide away behind them",
        "In the garden behind the old house the children found a small door in the wall, and "
        "behind it a path that nobody had walked for many years, which led down through the "
        "trees to a pond where the frogs sang every evening in the summer",
        "When the market closed the farmers loaded their carts and drove home along the valley "
        "road, talking about the weather and the price of apples and the new bridge that the "
        "council had promised to build before the winter floods came again",
        "Far out at sea the fishing boats turned for home as the light failed and the wind "
        "came round to the north, and on the quay the families stood waiting with their "
        "lanterns, counting the sails one by one as they came in past the bar",
    };
    static const int len[N] = { BS - 1, BS, BS + 1, 2 * BS - 1, 2 * BS, 2 * BS + 1 };
    int ok = 1;
    for (int i = 0; i < N; i++) {
        static int ids[256];
        const int n = tokenizer_encode(&T, text[i], strlen(text[i]), ids, 256);
        if (n < len[i]) ok = 0;
        g_n[i] = len[i];
        memcpy(g_ids[i], ids, (size_t)len[i] * sizeof(int));
    }
    TEST_ASSERT(ok, "each text tokenizes to its length or more");
    if (ok) {
        block_edges();
        first_token_ends();
        pool_accounting();
        lone_past_pool();
    }
    tokenizer_free(&T);
    loaded_model_free(&M);
    threadpool_destroy(TP);
    TEST_SUMMARY();
}
