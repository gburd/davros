/*
 * tests/test_batch_core_preempt.c — preemption by recompute in the batch
 * core (ROADMAP 3.3c, 2026-11-17). Needs a model: DAVROS_TEST_MODEL or
 * models/smollm2-q8_0.gguf (skipped when absent).
 *
 * Eight greedy requests at once on a block pool sized for about three of
 * them at their start (the context is cut to 256 positions, the pool's
 * floor; a request is about 60 prompt tokens and 64 generated ones). Running jobs outgrow the pool, so the
 * newest are preempted and recomputed. Checked, with the block cache on
 * (a resumed job takes its cached blocks back first) and off (it
 * recomputes everything): every request finishes, its text equals the
 * same request run alone on an unconstrained core, and preemptions
 * happened. Then (ROADMAP 3.6) the same eight with steps of at most 8 rows
 * and 3 sequences: the text is unchanged and no step is larger.
 *
 * 2026-11-17: seeded sampling (temperature 0.8, top-p 0.9, a seed per
 * request): the eight at once, whose sessions sample in parallel on the
 * SIMD pool, give each request's text alone. Two of them are in JSON
 * mode, one computes logprobs and one has a stop string, so the state
 * those keep per session is checked too (make test-tsan runs this file).
 *
 * Preemption order (review F1, 2026-11-17): an old request still reading
 * a 200-token prompt and a newer one decoding share a pool of 16 blocks.
 * Decode rows are planned first, so when the old request's prompt needs
 * a block the newer request already holds its row in the step. The newer
 * request must be the one preempted (its row taken back out of the step),
 * never the older one; both texts equal each request run alone.
 *
 * --admission reserve (2026-12-02): the eight on the same tight pool start
 * only as the pool holds each one's prompt and max_tokens; none is
 * preempted and the text is unchanged. Estimate on a recurrent model's
 * contiguous slots is refused by name.
 *
 * A preempted request waits ahead of one already staged (review F2): A
 * and B (100-token prompts, 40 tokens each) hold 14 of 16 blocks when C
 * (a 120-token prompt) comes, so C waits staged; at position 128 A's next
 * block preempts B. When A finishes, B must resume before C starts.
 */
#include "test_harness.h"
#include "backend/cpu_backend.h"
#include "cli/model_load.h"
#include "engine/batch_core.h"
#include "engine/spec_policy.h"
#include "kv_cache/kv_strategy.h"
#include "math/simd_dispatch.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/forward.h"
#include "transformer/gen_params.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 8
#define MAX_TOK 64
#define CTX 256

static LoadedModel M;
static Tokenizer T;
static ThreadPool *TP;
static char g_prompt[N][512];
static int g_peak_rows;          /* most rows any step ran */
static int g_peak_decode_rows;   /* most rows a step ran once every request decodes */
static int g_peak_mixed_over;    /* most rows a decode step ran past max(budget, decode rows + 1) */
static int g_peak_prompt_rows;   /* most rows a step of prompt rows only ran */
static int g_budget;             /* the next core()'s prefill_budget */
static int g_budget_run;         /* every request sums its logprobs (g_lp) */
static double g_lp[N];           /* each request's sum of logprobs, the last run() */

/* Runs jobs [0, n) of the prompts through bc, all added at once (alone: one
 * at a time), and collects their text. Returns how many finished. */
static float g_temp;   /* every request's temperature (0: greedy) */
static int g_spec;     /* every request's spec_tokens (0: no speculative decoding) */
static int g_max_tok = MAX_TOK;   /* every request's max_tokens */
static int g_mixed;    /* seeded run: requests 1 and 5 in JSON mode, 3 with logprobs, 6 a stop string */
static int run(BatchCore *bc, int use_cache, int alone, char text[N][2048]) {
    static GenerationParams gp[N];
    static GenerationStats st[N];
    static BatchCoreJob jobs[N];
    static atomic_int ab[N];
    for (int i = 0; i < N; i++) {
        memset(&jobs[i], 0, sizeof(jobs[i]));
        gen_params_default(&gp[i]);
        gp[i].max_tokens = g_max_tok;
        gp[i].ignore_eos = true;
        gp[i].sampler.temperature = g_temp;
        gp[i].sampler.top_p = 0.9f;
        gp[i].seed = 100 + i;
        gp[i].spec_tokens = g_spec;
        gp[i].compute_logprobs = g_budget_run;   /* the --prefill-budget checks compare them */
        if (g_mixed) {
            /* Each of these keeps per-session state that the pool's
             * threads must not share (the JSON FSM and its mask cache,
             * the logprob sums, the stop matcher). */
            gp[i].json_mode = (i == 1 || i == 5);
            gp[i].compute_logprobs = (i == 3);
            if (i == 6) { gp[i].stop[0] = "\n\n"; gp[i].n_stop = 1; gp[i].ignore_eos = false; }
        }
        memset(&st[i], 0, sizeof(st[i]));
        gp[i].stats = &st[i];
        atomic_store(&ab[i], 0);
        jobs[i].prompt = g_prompt[i];
        jobs[i].gp = &gp[i];
        jobs[i].use_cache = use_cache;
        jobs[i].abort = &ab[i];
        text[i][0] = '\0';
    }
    int added = 0, finished = 0;
    for (int it = 0; finished < N && it < 100000; it++) {
        while (added < N && (!alone || !batch_core_busy(bc))) {
            batch_core_add(bc, &jobs[added++]);
            if (alone) break;
        }
        batch_core_iterate(bc);
        int rows = batch_core_last_rows(bc, 0), all_decoding = 1;
        /* --prefill-budget: a step with decode rows runs at most the budget,
         * or its decode rows and one prompt row; a prompt-only step is free. */
        int dec = batch_core_last_decode_rows(bc, 0);
        int over = rows - (g_budget > dec + 1 ? g_budget : dec + 1);
        if (g_budget && dec > 0 && over > g_peak_mixed_over) g_peak_mixed_over = over;
        if (dec == 0 && rows > g_peak_prompt_rows) g_peak_prompt_rows = rows;
        if (rows > g_peak_rows) g_peak_rows = rows;
        for (int i = 0; i < N; i++) all_decoding &= text[i][0] != '\0';
        /* Every request past its prompt: the step's rows were decode rows,
         * one per sequence it served. */
        if (all_decoding && rows > g_peak_decode_rows) g_peak_decode_rows = rows;
        for (int i = 0; i < N; i++) {
            BatchCoreJob *j = &jobs[i];
            size_t used = strlen(text[i]);
            for (size_t p = 0; p < j->out_len; p += strlen(j->out + p) + 1) {
                size_t n = strlen(j->out + p);
                if (used + n < 2048) { memcpy(text[i] + used, j->out + p, n + 1); used += n; }
            }
            j->out_len = 0;
            j->out_pieces = 0;
        }
        BatchCoreJob *d;
        while ((d = batch_core_take_done(bc)) != NULL)
            if (d->gp->stats->finish_reason == GEN_FINISH_LENGTH ||
                (g_mixed && d->gp->stats->finish_reason == GEN_FINISH_STOP)) finished++;
            else { printf("    request %d ended with reason %d\n", (int)(d - jobs), d->gp->stats->finish_reason); finished = N + 1; }
    }
    for (int i = 0; i < N; i++) { free(jobs[i].out); g_lp[i] = st[i].sum_logprob; }
    return finished;
}

static int g_rows = 32, g_max_seqs, g_admission;
static const LoadedModel *g_draft;   /* the draft model of the next core(), or NULL */

static BatchCore *core(long long budget) {
    static PrefixCache pc;
    prefix_cache_free(&pc);
    prefix_cache_init(&pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = N; o.max_batch_rows = g_rows; o.groups = 1; o.kv_budget_tokens = budget;
    o.max_seqs = g_max_seqs;
    o.prefill_budget = g_budget;
    o.admission = g_admission;
    o.spec_tokens = 4;
    if (g_draft) { o.draft_cfg = &g_draft->config; o.draft_w = &g_draft->weights; o.draft_mc = &g_draft->moe_config; }
    return batch_core_create(&M.config, &M.weights, M.state, &pc, NULL, &M.moe_config, &T, TP, &o);
}

/* Speculative decoding (ROADMAP 3.7): with prompt-lookup drafts of up to
 * 4 tokens per step, each request's text equals its text without them,
 * greedy (each alone, gref) and seeded (sref, the eight at once without
 * drafts), on an unconstrained core and on the tight pool (drafts beside
 * preemption); and drafts were proposed and some accepted. The prompts
 * repeat themselves, so lookup finds continuations to propose. */
static void test_spec_ngram(char (*sref)[N][2048]) {
    /* A rejected draft row would advance a recurrent state the core cannot
     * undo (Mamba, Nemotron-H, RWKV-7), so it drafts nothing for those
     * models (BatchCore.spec_ok); Qwen3.5's and Qwen4's state steps back. */
    if (!transformer_spec_rollback(&M.moe_config)) {
        printf("  (recurrent model without a rollback: no speculative decoding) spec checks "
               "skipped\n");
        return;
    }
    static char save[N][512], gref[N][2048], got[N][2048];
    memcpy(save, g_prompt, sizeof(save));
    for (int i = 0; i < N; i++)
        snprintf(g_prompt[i], sizeof(g_prompt[i]),
                 "Copy this list %d times: red, green, blue, red, green, blue, red, green, blue.", i + 2);
    g_temp = 0.0f; g_mixed = 0; g_spec = 0;
    BatchCore *bc = core(0);
    TEST_ASSERT(bc != NULL, "spec: reference core");
    if (!bc) return;
    TEST_ASSERT_EQ(run(bc, 0, 1, gref), N, "spec: greedy reference, each alone");
    batch_core_destroy(bc);
    g_spec = 4;
    for (int tight = 0; tight < 2; tight++) {
        bc = core(tight ? CTX : 0);
        if (!bc) continue;
        TEST_ASSERT_EQ(run(bc, 1, 0, got), N, "spec: every greedy request finishes");
        int same = 1;
        for (int i = 0; i < N; i++)
            if (strcmp(gref[i], got[i]) != 0) {
                printf("    spec request %d differs:\n      plain: %.80s\n      spec: %.80s\n", i, gref[i], got[i]);
                same = 0;
            }
        long long prop = batch_core_spec_proposed(bc), acc = batch_core_spec_accepted(bc);
        printf("    spec greedy (%s pool): %lld drafts, %lld accepted, %lld preemptions\n",
               tight ? "tight" : "full", prop, acc, batch_core_preemptions(bc));
        TEST_ASSERT(same, tight ? "spec greedy text == plain text (tight pool)" : "spec greedy text == plain text");
        TEST_ASSERT(acc > 0 && acc <= prop, "spec: drafts were proposed and some accepted");
        TEST_ASSERT_EQ(batch_core_kv_committed(bc), 0, "spec: every block back in the pool");
        batch_core_destroy(bc);
    }
    /* A draft model (the model itself at a short context: its greedy
     * proposals are the greedy text, so nearly all are kept), on both
     * pools. */
    static LoadedModel D;
    if (load_gguf_model(&D, getenv("DAVROS_TEST_MODEL") ? getenv("DAVROS_TEST_MODEL") : "models/smollm2-q8_0.gguf",
                        false, CTX, TP, false) == TN_OK) {
        g_draft = &D;
        for (int tight = 0; tight < 2; tight++) {
            bc = core(tight ? CTX : 0);
            TEST_ASSERT(bc != NULL, "spec: core with a draft model");
            if (!bc) continue;
            TEST_ASSERT_EQ(run(bc, 1, 0, got), N, "spec draft: every greedy request finishes");
            int same = 1;
            for (int i = 0; i < N; i++) same &= strcmp(gref[i], got[i]) == 0;
            long long prop = batch_core_spec_proposed(bc), acc = batch_core_spec_accepted(bc);
            printf("    spec draft model (%s pool): %lld drafts, %lld accepted, %lld preemptions\n",
                   tight ? "tight" : "full", prop, acc, batch_core_preemptions(bc));
            TEST_ASSERT(same, tight ? "spec draft text == plain text (tight pool)" : "spec draft text == plain text");
            /* Not all: its argmax may be an EOS the requests mask (ignore_eos). */
            TEST_ASSERT(prop > 0 && acc * 10 >= prop * 8, "spec draft: the model as its own draft keeps >= 80%");
            batch_core_destroy(bc);
        }
        g_draft = NULL;
        loaded_model_free(&D);
    }
    /* Seeded sampling: the stories' prompts, as sref was made. */
    memcpy(g_prompt, save, sizeof(save));
    g_temp = 0.8f; g_mixed = 1;
    bc = core(0);
    if (bc) {
        TEST_ASSERT_EQ(run(bc, 0, 0, got), N, "spec: every seeded request finishes");
        int same = 1;
        for (int i = 0; i < N; i++) same &= strcmp((*sref)[i], got[i]) == 0;
        printf("    spec seeded: %lld drafts, %lld accepted\n", batch_core_spec_proposed(bc),
               batch_core_spec_accepted(bc));
        TEST_ASSERT(same, "spec seeded text == plain seeded text");
        batch_core_destroy(bc);
    }
    g_spec = 0; g_temp = 0.0f; g_mixed = 0;
}

/* A step that carries no draft row costs what a depth-0 step costs,
 * whatever depth it asked for, and the policy books it at depth 0. With 2
 * tokens each, a request alone has one decode step, its last, which has
 * no room for a draft (spec_room), while the policy asks depths 0..4 in
 * turn: every one of those steps belongs to depth 0. */
static void test_spec_no_draft_rows(void) {
    if (moe_is_recurrent(&M.moe_config)) return;
    static char got[N][2048];
    g_temp = 0.0f; g_mixed = 0; g_spec = 4; g_max_tok = 2;
    BatchCore *bc = core(0);
    TEST_ASSERT(bc != NULL, "spec no draft rows: core");
    if (bc) {
        TEST_ASSERT_EQ(run(bc, 0, 1, got), N, "spec no draft rows: every request finishes");
        TEST_ASSERT_EQ(batch_core_spec_proposed(bc), 0, "spec no draft rows: none planned");
        const SpecPolicy *p = batch_core_spec_policy(bc, 0);
        int deeper = 0;
        for (int d = 1; d <= SPEC_POLICY_MAX_DEPTH; d++) deeper += p->rate[0][d] > 0;
        printf("    spec no draft rows: %u steps at depth 0, %d depths above it measured\n",
               p->samples[0][0], deeper);
        TEST_ASSERT(deeper == 0 && p->samples[0][0] >= N,
                    "spec no draft rows: each request's step counts at depth 0");
        batch_core_destroy(bc);
    }
    g_spec = 0; g_max_tok = MAX_TOK;
}

/* Review F1: jobs P (an old one, a 200-token prompt) and E (newer, a
 * 1-token prompt and 200 tokens to generate) on 2 slots with 2 rows a
 * step. P prefills one row a step beside E's decode row, so the 16-block
 * pool runs dry when P's prompt needs its 9th block. Returns 1 when the
 * texts match the given ones (or fills them when ref), and says in
 * *pre_p / *pre_e whether each job was ever preempted. */
#define F1_PROMPT 200
static int f1_run(long long budget, char text[2][2048], int ref, int *pre_p, int *pre_e) {
    static int ids[F1_PROMPT], one_id = 1500;
    static PrefixCache pc;
    for (int i = 0; i < F1_PROMPT; i++) ids[i] = 100 + (i * 37) % 2000;
    prefix_cache_free(&pc);
    prefix_cache_init(&pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = 2; o.max_batch_rows = 2; o.groups = 1; o.kv_budget_tokens = budget;
    BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, &pc, NULL, &M.moe_config,
                                      &T, TP, &o);
    if (!bc) return 0;
    GenerationParams gp[2];
    GenerationStats st[2];
    BatchCoreJob jobs[2];
    atomic_int ab[2];
    char got[2][2048] = { "", "" };
    for (int i = 0; i < 2; i++) {
        memset(&jobs[i], 0, sizeof(jobs[i]));
        gen_params_default(&gp[i]);
        gp[i].ignore_eos = true;
        gp[i].sampler.temperature = 0.0f;
        gp[i].prompt_ids = i == 0 ? ids : &one_id;
        gp[i].n_prompt_ids = i == 0 ? F1_PROMPT : 1;
        gp[i].max_tokens = i == 0 ? 16 : 200;
        memset(&st[i], 0, sizeof(st[i]));
        gp[i].stats = &st[i];
        atomic_store(&ab[i], 0);
        jobs[i].prompt = "";
        jobs[i].gp = &gp[i];
        jobs[i].abort = &ab[i];
    }
    *pre_p = *pre_e = 0;
    int finished = 0;
    batch_core_add(bc, &jobs[0]);
    for (int it = 0; finished < 2 && it < 100000; it++) {
        if (it == 1) batch_core_add(bc, &jobs[1]);   /* E starts once P runs */
        batch_core_iterate(bc);
        /* A job that started and is in no group sits in the preempted queue. */
        if (jobs[0].g.started && atomic_load(&jobs[0].group) < 0) *pre_p = 1;
        if (jobs[1].g.started && atomic_load(&jobs[1].group) < 0) *pre_e = 1;
        for (int i = 0; i < 2; i++) {
            size_t used = strlen(got[i]);
            for (size_t p = 0; p < jobs[i].out_len; p += strlen(jobs[i].out + p) + 1) {
                size_t n = strlen(jobs[i].out + p);
                if (used + n < 2048) { memcpy(got[i] + used, jobs[i].out + p, n + 1); used += n; }
            }
            jobs[i].out_len = 0;
            jobs[i].out_pieces = 0;
        }
        while (batch_core_take_done(bc)) finished++;
    }
    for (int i = 0; i < 2; i++) free(jobs[i].out);
    batch_core_destroy(bc);
    if (finished != 2) return 0;
    if (ref) { memcpy(text, got, sizeof(got)); return 1; }
    return strcmp(text[0], got[0]) == 0 && strcmp(text[1], got[1]) == 0;
}

static void test_preempt_newest_even_if_planned(void) {
    static char ref[2][2048];
    int pre_p, pre_e;
    TEST_ASSERT(f1_run(0, ref, 1, &pre_p, &pre_e), "F1 reference: a pool for both whole contexts");
    TEST_ASSERT(!pre_p && !pre_e, "F1 reference: no preemption");
    TEST_ASSERT(f1_run(CTX, ref, 0, &pre_p, &pre_e), "F1: both finish on 16 blocks, text as alone");
    TEST_ASSERT(!pre_p, "F1: the older job, still in its prompt, is not preempted");
    TEST_ASSERT(pre_e, "F1: the newer job, already planned for the step, is");
}

/* Review F2: see the header. */
static void test_preempted_ahead_of_staged(void) {
    static int ids[3][120];
    static PrefixCache pc;
    for (int k = 0; k < 3; k++)
        for (int i = 0; i < 120; i++) ids[k][i] = 300 + (i * 53 + k * 7) % 2000;
    prefix_cache_free(&pc);
    prefix_cache_init(&pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = 3; o.max_batch_rows = 32; o.groups = 1; o.kv_budget_tokens = CTX;
    BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, &pc, NULL, &M.moe_config,
                                      &T, TP, &o);
    TEST_ASSERT(bc != NULL, "F2: core with 3 slots and 16 blocks");
    if (!bc) return;
    GenerationParams gp[3];
    GenerationStats st[3];
    BatchCoreJob jobs[3];
    atomic_int ab[3];
    for (int i = 0; i < 3; i++) {
        memset(&jobs[i], 0, sizeof(jobs[i]));
        gen_params_default(&gp[i]);
        gp[i].ignore_eos = true;
        gp[i].sampler.temperature = 0.0f;
        gp[i].prompt_ids = ids[i];
        gp[i].n_prompt_ids = i == 2 ? 120 : 100;
        gp[i].max_tokens = i == 2 ? 8 : 40;
        memset(&st[i], 0, sizeof(st[i]));
        gp[i].stats = &st[i];
        atomic_store(&ab[i], 0);
        jobs[i].prompt = "";
        jobs[i].gp = &gp[i];
        jobs[i].abort = &ab[i];
    }
    batch_core_add(bc, &jobs[0]);
    batch_core_add(bc, &jobs[1]);
    int finished = 0, b_preempted = 0, b_back = 0, c_staged = 0, c_first = 0;
    for (int it = 0; finished < 3 && it < 10000; it++) {
        if (it == 10) batch_core_add(bc, &jobs[2]);   /* A and B are past their prompts */
        batch_core_iterate(bc);
        if (!jobs[2].g.started && jobs[2].prepared) c_staged = 1;
        int b_running = atomic_load(&jobs[1].group) >= 0;
        if (b_preempted && b_running) b_back = 1;
        if (!b_running && jobs[1].g.started) b_preempted = 1;
        if (b_preempted && !b_back && jobs[2].g.started) c_first = 1;
        for (int i = 0; i < 3; i++) jobs[i].out_len = jobs[i].out_pieces = 0;
        while (batch_core_take_done(bc)) finished++;
    }
    for (int i = 0; i < 3; i++) free(jobs[i].out);
    batch_core_destroy(bc);
    TEST_ASSERT_EQ(finished, 3, "F2: every request finishes");
    TEST_ASSERT(c_staged && b_preempted, "F2: C waited staged and B was preempted");
    TEST_ASSERT(!c_first, "F2: the preempted request resumes before the staged one starts");
}

/* seq_arm and seq_settle that do nothing: what batch_core_spec_refusal looks for. */
/* set_taps of a fake part: records the last taps asked for (n 0, the taps
 * dropped again, keeps them). */
static int g_taps[8], g_taps_n;
static int fake_set_taps(DvPart *p, const int *tap, int n) {
    (void)p;
    if (n == 0) return 0;
    g_taps_n = n;
    for (int j = 0; j < n && j < 8; j++) g_taps[j] = tap[j];
    return 0;
}

static int fake_seq_arm(DvPart *p, int slot, int p0, int n) {
    (void)p; (void)slot; (void)p0; (void)n;
    return 0;
}
static int fake_seq_settle(DvPart *p, int slot, int keep) {
    (void)p; (void)slot; (void)keep;
    return 0;
}
/* A part that cannot undo (the Vulkan MoE split's) refuses even a disarm. */
static int fake_seq_arm_refuses(DvPart *p, int slot, int p0, int n) {
    (void)p; (void)slot; (void)p0; (void)n;
    return -1;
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
        tokenizer_load_from_gguf(&T, &M.gguf_hdr) != TN_OK ||
        !batch_core_supported(&M.weights, &M.moe_config)) {
        printf("  (model %s not usable for batching) skipped\n", path);
        threadpool_destroy(TP);
        TEST_SUMMARY();
    }
    TEST_ASSERT_EQ(M.state->max_seq_len, CTX, "context cut to 256 positions");
    for (int i = 0; i < N; i++)
        snprintf(g_prompt[i], sizeof(g_prompt[i]),
                 "Story %d. Write about a %s who finds a %s in the %s, and what happens next.", i,
                 (const char *[]){ "farmer", "pilot", "baker", "sailor" }[i % 4],
                 (const char *[]){ "key", "map", "coin", "letter" }[i / 2 % 4],
                 (const char *[]){ "attic", "forest" }[i / 4]);

    static char ref[N][2048], got[N][2048];
    BatchCore *bc = core(0);   /* every slot a whole context: never short of blocks */
    TEST_ASSERT(bc != NULL, "unconstrained core");
    if (bc) {
        TEST_ASSERT_EQ(run(bc, 0, 1, ref), N, "reference: each request alone");
        TEST_ASSERT_EQ(batch_core_preemptions(bc), 0, "reference: no preemption");
        batch_core_destroy(bc);
    }
    for (int use_cache = 0; use_cache < 2; use_cache++) {
        /* One context, 16 blocks of 16: room for the prompts of 3 of the 8
         * requests (4 blocks each, plus a block each spoken for), not for
         * the 8 blocks each grows into. */
        bc = core(CTX);
        TEST_ASSERT(bc != NULL, "core with a pool for about 3 requests");
        if (!bc) continue;
        TEST_ASSERT_EQ(run(bc, use_cache, 0, got), N, "every admitted request finishes");
        long long pre = batch_core_preemptions(bc);
        printf("    block cache %s: %lld preemptions\n", use_cache ? "on" : "off", pre);
        /* How often depends on the model's tokenizer and prompt lengths
         * (SmolLM2-135M: 4, DeepSeek-V2-Lite: 4, Qwen3.5-0.8B: 2). */
        TEST_ASSERT(pre >= 2, "running requests were preempted, several times");
        int same = 1;
        for (int i = 0; i < N; i++)
            if (strcmp(ref[i], got[i]) != 0) {
                printf("    request %d differs:\n      alone: %.80s\n      shared: %.80s\n", i, ref[i], got[i]);
                same = 0;
            }
        TEST_ASSERT(same, use_cache ? "text with preemption == text alone (block cache on)"
                                    : "text with preemption == text alone (full recompute)");
        TEST_ASSERT_EQ(batch_core_kv_committed(bc), 0, "every block back in the pool");
        batch_core_destroy(bc);
    }
    /* ROADMAP 3.6, --admission reserve: on the same pool a request starts
     * only when the pool holds its prompt and max_tokens beside every
     * running request's end, so none is preempted; the text is unchanged
     * and every request finishes. */
    g_admission = BATCH_CORE_ADMIT_RESERVE;
    bc = core(CTX);
    TEST_ASSERT(bc != NULL, "core with --admission reserve");
    if (bc) {
        TEST_ASSERT_EQ(batch_core_admission(bc), BATCH_CORE_ADMIT_RESERVE, "reserve in effect");
        TEST_ASSERT_EQ(run(bc, 1, 0, got), N, "reserve: every request finishes");
        TEST_ASSERT_EQ(batch_core_preemptions(bc), 0, "reserve: no request was preempted");
        int same = 1;
        for (int i = 0; i < N; i++) same &= strcmp(ref[i], got[i]) == 0;
        TEST_ASSERT(same, "reserve: text == text alone");
        TEST_ASSERT_EQ(batch_core_kv_committed(bc), 0, "reserve: every block back in the pool");
        batch_core_destroy(bc);
    }
    g_admission = BATCH_CORE_ADMIT_ESTIMATE;
    /* Estimate on contiguous slots is refused by name; reserve is not. */
    {
        BatchCoreOptions o;
        memset(&o, 0, sizeof(o));
        MoEConfig ssm;
        memset(&ssm, 0, sizeof(ssm));
        ssm.is_ssm = 1;
        o.admission = BATCH_CORE_ADMIT_ESTIMATE;
        const char *why = batch_core_admission_refusal(&ssm, &o);
        TEST_ASSERT(why && strstr(why, "recurrent") && strstr(why, "reserve"),
                    "estimate on a recurrent model is refused with the reason");
        TEST_ASSERT(batch_core_admission_refusal(&M.moe_config, &o) == NULL,
                    "estimate on a paged model is accepted");
        MoEConfig mla;
        memset(&mla, 0, sizeof(mla));
        mla.has_mla = 1;
        TEST_ASSERT(batch_core_paged(&mla, &o) && batch_core_admission_refusal(&mla, &o) == NULL,
                    "MLA pages its KV, so estimate is accepted (ROADMAP 3.3)");
        o.admission = BATCH_CORE_ADMIT_RESERVE;
        TEST_ASSERT(batch_core_admission_refusal(&ssm, &o) == NULL,
                    "reserve on a recurrent model is accepted");
        /* Row 5-215: a Qwen3.5 state on a device part undoes rejected draft rows through
         * the part's seq_arm and seq_settle: one part with both ops drafts; a module
         * without them, or a model over two parts, drafts nothing and says why. */
        MoEConfig q35;
        memset(&q35, 0, sizeof(q35));
        q35.has_linear_attn = 1;
        TEST_ASSERT(batch_core_spec_refusal(&q35, &o) == NULL,
                    "a recurrent model drafts on the CPU (its rollback record)");
        DvBackendOps undo = *dv_backend_cpu();
        const DvBackendOps *one[2] = { &undo, &undo };
        DvPart *const parts[2] = { NULL, NULL };   /* the fakes touch no part */
        o.ops = one;
        o.part = parts;
        o.n_parts = 1;
        why = batch_core_spec_refusal(&q35, &o);
        TEST_ASSERT(why && strstr(why, "undo"), "a recurrent model on a part without seq_arm "
                                                "drafts nothing, with the reason");
        undo.seq_arm = fake_seq_arm;
        undo.seq_settle = fake_seq_settle;
        TEST_ASSERT(batch_core_spec_refusal(&q35, &o) == NULL,
                    "a recurrent model on one part with seq_arm and seq_settle drafts");
        undo.seq_arm = fake_seq_arm_refuses;
        why = batch_core_spec_refusal(&q35, &o);
        TEST_ASSERT(why && strstr(why, "5-266"), "a recurrent model on a part that refuses "
                                                 "a disarm (the MoE split) drafts nothing, "
                                                 "with the reason");
        undo.seq_arm = fake_seq_arm;
        o.n_parts = 2;
        why = batch_core_spec_refusal(&q35, &o);
        TEST_ASSERT(why && strstr(why, "one part"), "a recurrent model over two parts drafts "
                                                    "nothing, with the reason");
        TEST_ASSERT(batch_core_spec_refusal(&M.moe_config, &o) == NULL,
                    "a dense model on device parts drafts");
        /* Rows 5-265, 3-113: an MTP or DFlash draft reads the model's hidden rows,
         * which a part hands back through set_taps and end_taps: one part with them
         * drafts (with the taps the draft names: a nextn layer's normed hidden), a
         * module without them or a model over two parts drafts nothing, with the
         * reason. */
        TransformerWeights mtp_w;
        struct NextnWeights nx;
        memset(&mtp_w, 0, sizeof(mtp_w));
        memset(&nx, 0, sizeof(nx));
        mtp_w.nextn = &nx;
        o.draft_cfg = &M.config;
        o.draft_w = &mtp_w;
        undo.set_taps = NULL;
        why = batch_core_spec_refusal(&M.moe_config, &o);
        TEST_ASSERT(why && strstr(why, "does not hand back"),
                    "an MTP draft on a part without set_taps drafts nothing, with the reason");
        undo.set_taps = fake_set_taps;
        g_taps_n = -1;
        o.n_parts = 1;
        TEST_ASSERT(batch_core_spec_refusal(&M.moe_config, &o) == NULL && g_taps_n == 1 &&
                        g_taps[0] == DV_TAP_NORM_OUT,
                    "an MTP draft on a part with set_taps drafts, its taps set");
        o.n_parts = 2;
        why = batch_core_spec_refusal(&M.moe_config, &o);
        TEST_ASSERT(why && strstr(why, "layer split"),
                    "an MTP draft over two parts drafts nothing, with the reason");
        o.draft_cfg = NULL;
        o.draft_w = NULL;
    }
    /* ROADMAP 3.6: --max-batched-tokens 8 and --max-seqs 3 bound every
     * step, and the text is still each request's alone. */
    g_rows = 8; g_max_seqs = 3; g_peak_rows = g_peak_decode_rows = 0;
    bc = core(0);
    TEST_ASSERT(bc != NULL, "core with 8 rows and 3 sequences per step");
    if (bc) {
        TEST_ASSERT_EQ(run(bc, 1, 0, got), N, "every request finishes with small steps");
        int same = 1;
        for (int i = 0; i < N; i++) same &= strcmp(ref[i], got[i]) == 0;
        TEST_ASSERT(same, "text with 8-row, 3-sequence steps == text alone");
        TEST_ASSERT(g_peak_rows <= 8, "no step ran more than --max-batched-tokens rows");
        TEST_ASSERT(g_peak_decode_rows > 0 && g_peak_decode_rows <= 3,
                    "a decode step served at most --max-seqs sequences");
        batch_core_destroy(bc);
    }
    /* --prefill-budget (row 3-52): long prompts beside replies. With a
     * budget of 12 rows on 32-row steps, a step with decode rows runs at
     * most 12 (or its decode rows and one prompt row), a step of prompt
     * rows only still runs 32, and each request's text and logprobs equal
     * its own without the budget, to the bit. */
    static char save[N][512], bref[N][2048];
    static double blp[N];
    memcpy(save, g_prompt, sizeof(save));
    /* Prompts of 4, 14 and 24 words of three tokens or so: with their 64
     * tokens each fits the 256-position context, and the long ones need
     * several chunks beside the replies. */
    for (int i = 0; i < N; i++) {
        size_t at = (size_t)snprintf(g_prompt[i], sizeof(g_prompt[i]), "Request %d.", i);
        for (int w = 0; w < 4 + 10 * (i % 3) && at + 20 < sizeof(g_prompt[i]); w++)
            at += (size_t)snprintf(g_prompt[i] + at, sizeof(g_prompt[i]) - at, " harbour lantern,");
    }
    g_rows = 32; g_max_seqs = 0; g_budget_run = 1;
    for (int b = 0; b < 2; b++) {
        g_budget = b ? 12 : 0;
        g_peak_mixed_over = 0; g_peak_prompt_rows = 0;
        bc = core(0);
        TEST_ASSERT(bc != NULL, b ? "core with a 12-row prefill budget" : "core without a budget");
        if (!bc) continue;
        TEST_ASSERT_EQ(run(bc, 0, 0, b ? got : bref), N, "prefill budget: every request finishes");
        if (b) {
            int same = 1;
            for (int i = 0; i < N; i++) same &= strcmp(bref[i], got[i]) == 0 && g_lp[i] == blp[i];
            printf("    prefill budget 12: decode steps at most %d rows past it, "
                   "prompt-only steps up to %d\n", g_peak_mixed_over, g_peak_prompt_rows);
            TEST_ASSERT(same, "prefill budget: each request's text and logprobs as without it");
            TEST_ASSERT(g_peak_mixed_over <= 0, "prefill budget: no decode step ran past it");
            TEST_ASSERT(g_peak_prompt_rows > 12, "prefill budget: a prompt-only step runs past it");
        } else {
            memcpy(blp, g_lp, sizeof(blp));
        }
        batch_core_destroy(bc);
    }
    memcpy(g_prompt, save, sizeof(save));
    g_budget = 0; g_budget_run = 0;
    /* Seeded sampling: each session's RNG stream and logits are its own,
     * whichever thread samples it. */
    g_rows = 32; g_max_seqs = 0; g_temp = 0.8f; g_mixed = 1;
    static char sref[N][2048];
    bc = core(0);
    TEST_ASSERT(bc != NULL, "core for seeded sampling");
    if (bc) {
        TEST_ASSERT_EQ(run(bc, 0, 1, sref), N, "seeded: each request alone");
        TEST_ASSERT_EQ(run(bc, 0, 0, got), N, "seeded: all eight at once");
        int same = 1, differs = 0;
        for (int i = 0; i < N; i++) {
            if (strcmp(sref[i], got[i]) != 0) {
                printf("    seeded request %d differs:\n      alone: %.80s\n      shared: %.80s\n", i, sref[i], got[i]);
                same = 0;
            }
            differs |= strcmp(sref[i], ref[i]) != 0;
        }
        TEST_ASSERT(same, "seeded text with eight at once == text alone");
        TEST_ASSERT(differs, "seeded text is sampled, not the greedy text");
        batch_core_destroy(bc);
    }
    test_spec_ngram(&sref);
    test_spec_no_draft_rows();
    test_preempt_newest_even_if_planned();
    test_preempted_ahead_of_staged();
    tokenizer_free(&T);
    loaded_model_free(&M);
    threadpool_destroy(TP);
    TEST_SUMMARY();
}
