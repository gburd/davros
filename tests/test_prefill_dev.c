/*
 * tests/test_prefill_dev.c: a prefill device beside the CPU in the batch
 * core (engine/prefill_dev.h, ROADMAP 5.7). Needs a model: DAVROS_TEST_MODEL
 * or models/smollm2-q8_0.gguf (skipped when absent).
 *
 * The device is a fake prefill part (the davros-openvino module's ops,
 * prefill_begin / prefill_end) that computes on the CPU: it reads the past
 * through kv_get into a RunState of its own, runs the chunk with
 * transformer_forward_multi_rows (head 0) and hands the chunk's K and V
 * back through kv_put. Its arithmetic is the CPU's, so the server's text
 * must not change at all; what is checked is the plumbing: the KV the
 * device writes into the host's RunState is the KV decode reads.
 *
 * Checked, greedy, four requests at once with prompts of about 150 tokens
 * and 24 tokens each, steps of 128 rows, chunks of 16 to 128 rows (the
 * second chunk of a prompt reads the first one's KV from the host):
 *   1. the text equals the batch core without a device, contiguous and
 *      paged KV (rows reach the device: its row counter);
 *   2. a device that declines every chunk (its graphs "not compiled"),
 *      or fails to start every one: the text is unchanged and the CPU ran
 *      every row (the declined counter counts the rows it ran, at most
 *      the prompts' rows);
 *   3. a device that drops its K and V (plants the bug the KV callbacks
 *      guard against): the text changes.
 *
 * Prefix reuse with a device (ROADMAP 5.7 review F2): a "skewed" fake
 * device scales the K and V it writes by 1 + 2^-4, so its KV differs from
 * the CPU's (more than an NPU's does: at 2^-6 case 5 no longer flips a
 * token with the rule removed), and a prefix-cache hit that moved rows
 * between the device and the CPU would change the text. One paged core
 * with the block cache serves several rounds; each must equal the same
 * prompts served cold on a fresh core:
 *   4. the same prompts twice (round 2 hits the cache);
 *   5. a short prompt sharing a long one's opening (under prefill_min_rows
 *      rows: it runs on the CPU and offers its blocks), then the long one;
 *      and one over the floor (its one partial chunk on the device
 *      registers the shared blocks first), then the long one twice: the
 *      second reuses a whole chunk through the short one's blocks;
 *   6. a device that declines every chunk (its graphs compiling), then the
 *      same prompts once it is ready;
 *   7. a CPU-only core reuses as much as before (its cached-token counts
 *      are not cut to chunk boundaries);
 *   8. a pool of one context for the four requests, so some are preempted
 *      and recompute their KV (their prompt rows on the device again):
 *      the text equals a cold device run's;
 *   9. a request cancelled while its chunk is the step's device chunk
 *      ends cancelled, and the others' text is unchanged;
 *  10. the device's floor is measured (row 5-47): a device whose chunk
 *      takes a second more than the CPU's prompt steps raises the floor
 *      from the 16 rows given to above a prompt tail, which then runs on
 *      the CPU; a CPU slower than that device lowers it below the 16;
 *      the text is unchanged. prefill_dev_floor() and prefill_dev_cost()
 *      themselves on known costs;
 *  11. a device whose begin hands the host its chunk's wait
 *      (DvHost.wait_offload, row 2-09), stepped as the engine steps the
 *      core (batch_core_run with may_fence: the step stays in flight
 *      until its wait returned) and by batch_core_iterate (the core
 *      waits): text unchanged, every wait run before its chunk's end.
 *  12. --placement auto (row 5-48, prefill_may_off): a device slower than
 *      the CPU turns off after its first chunk; the rest of the prompts
 *      run on the CPU, and a job admitted while it is off is the CPU's
 *      (its prompt reused block by block, under the CPU's key). While off
 *      the device is probed with one chunk whose rows the CPU then
 *      computes over the device's K and V; one that got faster comes back
 *      on and takes new jobs' chunks. --placement single
 *      keeps a slow device on. The text is unchanged throughout;
 *      prefill_dev_off() itself on known costs.
 */
#include "test_harness.h"
#include "backend/backend.h"
#include "cli/model_load.h"
#include "engine/batch_core.h"
#include "engine/prefill_dev.h"
#include "kv_cache/kv_strategy.h"
#include "math/simd_dispatch.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/forward.h"
#include "transformer/gen_params.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define N 4
#define MAX_TOK 24
#define CHUNK 128

static LoadedModel M;
static Tokenizer T;
static ThreadPool *TP;

/* ── The fake prefill part ───────────────────────────────────────────── */

enum { FAKE_OK = 0, FAKE_DECLINE = 1, FAKE_DROP_KV = 2, FAKE_SKEW = 3, FAKE_FAIL = 4,
       FAKE_SLOW = 5, FAKE_OFFLOAD = 6, FAKE_FAST = 7, FAKE_DEAR = 8 };

/* What FAKE_SKEW scales its K and V by: a power-of-two step, so the
 * device's rows differ from the CPU's by the same factor every run. */
#define SKEW (1.0f + 1.0f / 16.0f)

struct DvPart {
    int              mode;
    RunState         rs;    /* the device's own KV, filled from kv_get each chunk */
    SpecBatchScratch sb;
    DvPrefill        cur;
    float           *out, *buf;
    int              hd, n_kv;
    /* FAKE_OFFLOAD: begin hands the host the chunk's wait (fake_wait). */
    int              host_wait, waited, polls;
    int              ends, offloaded, early;   /* chunks ended; host waits; ends before the wait */
    int              begins;   /* chunks begun, probes included (case 12) */
    double           fwd_s;    /* the last chunk's forward pass on the CPU, seconds */
    long long        t_begin;  /* xtc_clock_mono() as the last chunk began */
};

/* FAKE_OFFLOAD's wait, run by the host: "still running" on every other
 * call, so a caller's slice loop runs, then done. */
static int fake_wait(void *arg, int64_t timeout_ns) {
    DvPart *p = (DvPart *)arg;
    (void)timeout_ns;
    if (++p->polls % 2) return 1;
    p->waited = 1;
    return 0;
}

static int fake_begin(DvPart *p, const DvPrefill *s) {
    p->t_begin = xtc_clock_mono();
    p->begins++;
    if (p->mode == FAKE_DECLINE) return 1;
    if (p->mode == FAKE_FAIL) return -1;
    /* FAKE_FAST computes nothing and hands back zero K and V at once:
     * right only for a probe, whose rows the CPU computes again (case 12;
     * a probe whose rows the job kept would change the text). */
    if (p->mode == FAKE_FAST) {
        p->cur = *s;
        return 0;
    }
    const Config *cfg = &M.config;
    const int L = cfg->n_layers, ms = p->rs.max_seq_len;
    /* The past, through the host's callback, into the device's own KV. */
    for (int l = 0; l < L && s->pos0 > 0; l++)
        for (int v = 0; v < 2; v++) {
            s->kv_get(s->ud, l, v, p->buf, ms);
            float *dst = v ? p->rs.value_cache : p->rs.key_cache;
            for (int h = 0; h < p->n_kv; h++)
                for (int t = 0; t < s->pos0; t++)
                    memcpy(dst + kv_row(&p->rs, l, h, t, p->n_kv) * p->hd,
                           p->buf + ((size_t)h * ms + t) * p->hd, (size_t)p->hd * sizeof(float));
        }
    int *pos = (int *)malloc((size_t)s->n * sizeof(int));
    RunState **st = (RunState **)malloc((size_t)s->n * sizeof(RunState *));
    for (int r = 0; r < s->n; r++) { pos[r] = s->pos0 + r; st[r] = &p->rs; }
    const long long f0 = xtc_clock_mono();
    TernaryError e = transformer_forward_multi_rows(NULL, s->x, pos, st, s->n, 0, NULL, cfg, &M.weights,
                                                    &p->sb, &M.moe_config, TP, NULL);
    p->fwd_s = (double)(xtc_clock_mono() - f0) * 1e-9;
    free(pos);
    free(st);
    if (e != TN_OK) return -1;
    memcpy(p->out, p->sb.x, (size_t)s->n * cfg->dim * sizeof(float));
    p->cur = *s;
    if (p->mode == FAKE_OFFLOAD) {
        p->waited = 0;
        p->host_wait = dv_backend_host()->wait_offload(fake_wait, p) == 0;
    }
    return 0;
}

static const float *fake_end(DvPart *p) {
    const DvPrefill *s = &p->cur;
    /* FAKE_SLOW: every chunk takes a second more, as a large fixed-shape
     * graph does whatever its rows (case 10). A real device's begin returns
     * at once; this one computes the chunk in fake_begin, inside the span
     * the core counts as its own rows (prefill_dev_end). So the second
     * comes on top of as long again as everything since fake_begin: the
     * chunk is then timed, not taken as a bound, however slow the host and
     * build (an -O0 ASan chunk alone can take over a second). */
    if (p->mode == FAKE_SLOW)
        (void)xtc_thrd_sleep_ns(xtc_clock_mono() - p->t_begin + 1000LL * 1000 * 1000);
    /* FAKE_DEAR: dearer than the CPU on any host and build, however
     * loaded: three times the chunk's own CPU forward pass more, and 0.2 s
     * (case 12). */
    if (p->mode == FAKE_DEAR)
        (void)xtc_thrd_sleep_ns((long long)(3e9 * p->fwd_s) + 200LL * 1000 * 1000);
    if (p->mode == FAKE_FAST) {
        memset(p->buf, 0, (size_t)p->n_kv * CHUNK * p->hd * sizeof(float));
        for (int l = 0; l < M.config.n_layers; l++)
            for (int v = 0; v < 2; v++) s->kv_put(s->ud, l, v, p->buf, CHUNK);
        return p->out;
    }
    const int L = M.config.n_layers;
    p->ends++;
    p->offloaded += p->host_wait;
    p->early += p->host_wait && !p->waited;
    for (int l = 0; l < L && p->mode != FAKE_DROP_KV; l++)
        for (int v = 0; v < 2; v++) {
            const float *src = v ? p->rs.value_cache : p->rs.key_cache;
            for (int h = 0; h < p->n_kv; h++)
                for (int r = 0; r < s->n; r++)
                    for (int i = 0; i < p->hd; i++)
                        p->buf[((size_t)h * CHUNK + r) * p->hd + i] =
                            src[kv_row(&p->rs, l, h, s->pos0 + r, p->n_kv) * p->hd + i] *
                            (p->mode == FAKE_SKEW ? SKEW : 1.0f);
            s->kv_put(s->ud, l, v, p->buf, CHUNK);
        }
    return p->out;
}

static DvBackendOps g_fake;

static DvPart *fake_part(int mode) {
    DvPart *p = (DvPart *)calloc(1, sizeof(*p));
    p->mode = mode;
    p->hd = M.config.dim / M.config.n_heads;
    p->n_kv = M.config.n_kv_heads;
    if (run_state_alloc(&p->rs, &M.config, M.state->max_seq_len) != TN_OK ||
        spec_batch_scratch_alloc(&p->sb, &M.config, CHUNK) != TN_OK)
        return NULL;
    sw_init(&p->rs.sw, p->rs.max_seq_len, 0);
    p->out = (float *)malloc((size_t)CHUNK * M.config.dim * sizeof(float));
    p->buf = (float *)malloc((size_t)p->n_kv * p->rs.max_seq_len * p->hd * sizeof(float));
    return p;
}

static void fake_free(DvPart *p) {
    run_state_free(&p->rs);
    spec_batch_scratch_free(&p->sb);
    free(p->out);
    free(p->buf);
    free(p);
}

/* ── Serving ─────────────────────────────────────────────────────────── */

/* A batch core of N slots, paged (KV blocks of 16, the block cache on) or
 * contiguous, with part as its prefill device (NULL: none). */
static long long g_budget;   /* the next core()'s kv_budget_tokens (0: no limit) */
static int g_cancel = -1;    /* run(): abort this job once its first device chunk began */
static int g_reason[N];      /* run(): each job's finish reason */
static int g_max_tok = MAX_TOK;   /* run(): tokens each job generates */
static double g_cpu_w, g_cpu_r;   /* the next core()'s CPU prompt line (0: not probed) */
/* run(): step the core as the engine does (batch_core_next, then
 * batch_core_run with may_fence 1, the returned wait run here before the
 * next run) instead of batch_core_iterate. g_fences counts the steps left
 * in flight, g_fence_bad those whose wait or collect was not as the
 * engine expects (no wait handed over, a failed wait, or no collect next). */
static int g_engine_runs;
static int g_fences, g_fence_bad;

static void step(BatchCore *bc) {
    if (!g_engine_runs) {
        batch_core_iterate(bc);
        return;
    }
    int collect = 0;
    if (batch_core_next(bc, 0, &collect) < 0) return;
    DvFence f;
    if (!batch_core_run(bc, 0, 0, 1, &f)) return;
    g_fences++;
    int ok = f.fd < 0 && f.fn && dv_fence_wait_any(&f, -1) == 0;
    if (!ok || batch_core_next(bc, 0, &collect) != 0 || !collect) g_fence_bad++;
}
static int g_may_off;             /* the next core()'s prefill_may_off (case 12) */
static unsigned long long g_kv_dev;   /* run(): each job's kv_dev, as the server sets it */
static int g_use_cache = 1;       /* run(): each job's use_cache */

static BatchCore *core(int paged, DvPart *part, PrefixCache *pc, int min_rows) {
    prefix_cache_init(pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = N; o.max_batch_rows = 128; o.groups = 1;
    o.kv_block_size = paged ? 16 : -1;
    o.kv_budget_tokens = g_budget;
    if (part) {
        o.prefill_ops = &g_fake;
        o.prefill_part = part;
        o.prefill_min_rows = min_rows;
        o.prefill_max_rows = CHUNK;
        o.prefill_cpu_w = g_cpu_w;
        o.prefill_cpu_r = g_cpu_r;
        o.prefill_may_off = g_may_off;
    }
    BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, pc, NULL, &M.moe_config, &T, TP, &o);
    TEST_ASSERT(bc != NULL, "batch core");
    return bc;
}

/* n prompts through bc, all at once, the prefix cache on; each one's text
 * into text and the prompt tokens it reused into cached (may be NULL). */
static void run(BatchCore *bc, int n, char prompts[][2048], char text[N][1024], int *cached, int *n_prompt) {
    static GenerationParams gp[N];
    static GenerationStats st[N];
    static BatchCoreJob jobs[N];
    static atomic_int ab[N];
    for (int i = 0; i < n; i++) {
        memset(&jobs[i], 0, sizeof(jobs[i]));
        gen_params_default(&gp[i]);
        gp[i].max_tokens = g_max_tok;
        gp[i].ignore_eos = g_max_tok > MAX_TOK;   /* case 8: every job runs its full length */
        gp[i].sampler.temperature = 0.0f;
        memset(&st[i], 0, sizeof(st[i]));
        gp[i].stats = &st[i];
        gp[i].kv_dev = g_kv_dev;
        atomic_store(&ab[i], 0);
        jobs[i].prompt = prompts[i];
        jobs[i].gp = &gp[i];
        jobs[i].abort = &ab[i];
        jobs[i].use_cache = g_use_cache;
        text[i][0] = '\0';
        batch_core_add(bc, &jobs[i]);
    }
    int finished = 0;
    long long rows0 = batch_core_prefill_rows(bc);
    for (int it = 0; finished < n && it < 10000; it++) {
        step(bc);
        if (g_cancel >= 0 && g_cancel < n && batch_core_prefill_rows(bc) > rows0) {
            atomic_store(&ab[g_cancel], 1);   /* the first device chunk ran: stop that job */
            g_cancel = -1;
        }
        for (int i = 0; i < n; i++) {
            BatchCoreJob *j = &jobs[i];
            size_t used = strlen(text[i]);
            for (size_t q = 0; q < j->out_len; q += strlen(j->out + q) + 1) {
                size_t k = strlen(j->out + q);
                if (used + k < 1024) { memcpy(text[i] + used, j->out + q, k + 1); used += k; }
            }
            j->out_len = 0;
            j->out_pieces = 0;
        }
        while (batch_core_take_done(bc)) finished++;
    }
    TEST_ASSERT(finished == n, "every request finishes");
    for (int i = 0; i < n; i++) {
        if (cached) cached[i] = st[i].cached_tokens;
        if (n_prompt) n_prompt[i] = st[i].prompt_tokens;
        g_reason[i] = st[i].finish_reason;
        free(jobs[i].out);
        jobs[i].out = NULL;
    }
}

/* The N prompts through a fresh core (paged or contiguous KV, with the
 * part or without); each one's text into text, the device's rows and
 * declined rows into *rows and *declined. */
static void serve(int paged, DvPart *part, char prompts[N][2048], char text[N][1024], long long *rows,
                  long long *declined) {
    static PrefixCache pc;
    BatchCore *bc = core(paged, part, &pc, 16);
    if (!bc) return;
    run(bc, N, prompts, text, NULL, NULL);
    *rows = batch_core_prefill_rows(bc);
    *declined = batch_core_prefill_declined(bc);
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
}

static int same(char a[N][1024], char b[N][1024]) {
    for (int i = 0; i < N; i++)
        if (strcmp(a[i], b[i]) != 0) return 0;
    return 1;
}

/* Cases 4-7 (the header), on paged cores with the device's floor at 32
 * rows (the server's PREFILL_MIN_ROWS_DEFAULT) unless said. cold: the prompts on a
 * fresh core with the same device, the text a cache hit must not change. */
static void test_reuse(char prompts[N][2048]) {
    static char cold[N][1024], warm[N][1024], cpu[N][1024];
    static PrefixCache pc;
    int cached[N], np[N];
    DvPart *p = fake_part(FAKE_SKEW);
    BatchCore *bc = core(1, p, &pc, 32);
    run(bc, N, prompts, cold, NULL, NULL);
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
    bc = core(1, NULL, &pc, 32);
    run(bc, N, prompts, cpu, NULL, NULL);
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
    TEST_ASSERT(!same(cold, cpu), "the skewed device's text differs from the CPU's (the check bites)");

    /* 4. The same prompts twice on one core: round 2 reuses whole chunks
     * only (prompt 0 owns its blocks: 128 of its prompt). */
    bc = core(1, p, &pc, 32);
    run(bc, N, prompts, warm, NULL, NULL);
    TEST_ASSERT(same(cold, warm), "skewed device, round 1 == cold");
    run(bc, N, prompts, warm, cached, np);
    int whole = cached[0] == (np[0] - 1) / CHUNK * CHUNK && cached[0] > 0;
    for (int i = 0; i < N; i++) whole &= cached[i] % CHUNK == 0;
    printf("  repeat: round 2 reused %d %d %d %d of %d %d %d %d prompt tokens\n", cached[0], cached[1],
           cached[2], cached[3], np[0], np[1], np[2], np[3]);
    TEST_ASSERT(whole, "skewed device, round 2 reuses whole chunks only");
    TEST_ASSERT(same(cold, warm), "skewed device, round 2 (cache hits) == cold");
    batch_core_destroy(bc);
    prefix_cache_free(&pc);

    /* 5. A short prompt that shares the long one's opening (its chat
     * template and first words) and is under the floor, so the CPU runs it
     * and offers its full blocks; then the long one: equal to the long one
     * alone. The floor is 64 here: the template alone is over 32 tokens. */
    static char shortp[N][2048], longp[N][2048], lone[N][1024], after[N][1024];
    snprintf(shortp[0], sizeof(shortp[0]), "%.100s", prompts[0]);
    memcpy(longp[0], prompts[0], sizeof(longp[0]));
    bc = core(1, p, &pc, 64);
    run(bc, 1, longp, lone, NULL, NULL);
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
    bc = core(1, p, &pc, 64);
    run(bc, 1, shortp, after, NULL, np);
    TEST_ASSERT(np[0] > 32 && np[0] < 64, "the short prompt fills two blocks and stays under the floor");
    run(bc, 1, longp, after, cached, NULL);
    printf("  short (%d tokens) then long: the long one reused %d tokens\n", np[0], cached[0]);
    TEST_ASSERT(strcmp(after[0], lone[0]) == 0, "a short request first does not change the long one's text");
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
    bc = core(1, p, &pc, 32);
    run(bc, 1, shortp, after, NULL, NULL);
    run(bc, 1, longp, after, NULL, NULL);
    run(bc, 1, longp, after, cached, np);
    printf("  short on the device, long, long again: reused %d of %d tokens\n", cached[0], np[0]);
    TEST_ASSERT(cached[0] == (np[0] - 1) / CHUNK * CHUNK, "the long one's chunk is cached past the short one's blocks");
    TEST_ASSERT(strcmp(after[0], lone[0]) == 0, "and reusing it keeps the long one's text");
    batch_core_destroy(bc);
    prefix_cache_free(&pc);

    /* 6. Every chunk declined (graphs compiling: the CPU runs the prompts),
     * then the device ready: the same prompts equal a cold device run. */
    bc = core(1, p, &pc, 32);
    p->mode = FAKE_DECLINE;
    run(bc, N, prompts, warm, NULL, NULL);
    TEST_ASSERT(same(warm, cpu), "declined: the CPU's text");
    p->mode = FAKE_SKEW;
    run(bc, N, prompts, warm, NULL, NULL);
    TEST_ASSERT(same(cold, warm), "declined, then ready: == a cold device run");
    batch_core_destroy(bc);
    prefix_cache_free(&pc);

    /* 7. Without a device, reuse is not cut to chunks: prompt 1 alone,
     * twice, reuses every full block before its last row. With the device,
     * the same run reuses one chunk. */
    static char one[N][2048];
    memcpy(one[0], prompts[1], sizeof(one[0]));
    for (int dev = 0; dev < 2; dev++) {
        bc = core(1, dev ? p : NULL, &pc, 32);
        run(bc, 1, one, warm, NULL, NULL);
        run(bc, 1, one, warm, cached, np);
        int want = dev ? (np[0] - 1) / CHUNK * CHUNK : (np[0] - 1) / 16 * 16;
        printf("  %s: prompt 1 again reused %d of %d tokens\n", dev ? "device" : "CPU only", cached[0], np[0]);
        TEST_ASSERT(cached[0] == want, dev ? "device: reuse cut to the chunk" : "CPU only: every full block reused");
        batch_core_destroy(bc);
        prefix_cache_free(&pc);
    }

    /* 8. Preemption: a pool of one context (512 positions, the smallest a
     * core takes) for four prompts of about 150 tokens that generate 160
     * each (end of text ignored): the running jobs outgrow it, the newest
     * is preempted and recomputes. The reference is the same prompts on a
     * core with room for all four. */
    static char big[N][1024], tight[N][1024];
    g_max_tok = 160;
    bc = core(1, p, &pc, 32);
    run(bc, N, prompts, big, NULL, NULL);
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
    g_budget = 1;
    bc = core(1, p, &pc, 32);
    run(bc, N, prompts, tight, NULL, NULL);
    long long pre = batch_core_preemptions(bc);
    printf("  one context (%d positions) for %d requests: %lld preemptions\n", M.state->max_seq_len, N,
           pre);
    TEST_ASSERT(pre > 0, "the tight pool preempts");
    TEST_ASSERT(same(big, tight), "preempted jobs: text == the unbounded core's");
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
    g_budget = 0;
    g_max_tok = MAX_TOK;

    /* 9. Cancel job 1 once the first device chunk ran: it ends cancelled
     * (or, if its prompt was the chunk, at the next boundary), the others
     * keep the cold text. */
    g_cancel = 1;
    bc = core(1, p, &pc, 32);
    run(bc, N, prompts, warm, NULL, NULL);
    int others = 1;
    for (int i = 0; i < N; i++) others &= i == 1 || strcmp(warm[i], cold[i]) == 0;
    TEST_ASSERT(g_reason[1] == GEN_FINISH_CANCELLED, "the cancelled job ends cancelled");
    TEST_ASSERT(others, "the other jobs' text is unchanged");
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
    g_cancel = -1;
    fake_free(p);
}

/* Case 10 (the header). */
static void test_floor(char prompts[N][2048], char base[N][1024]) {
    /* The rule on known costs: a 140 ms device chunk against a CPU of 5 ms
     * plus 1 ms a row breaks even at 135 rows; a cheap device stays at the
     * floor given, a dear one at the chunk; unknown costs keep the floor. */
    TEST_ASSERT(prefill_dev_floor(0.140, 0.005, 0.001, 16, 256) == 135, "floor: break-even rows");
    TEST_ASSERT(prefill_dev_floor(0.001, 0.005, 0.001, 16, 256) == 16, "floor: at least the given");
    TEST_ASSERT(prefill_dev_floor(9.000, 0.005, 0.001, 16, 256) == 256, "floor: at most the chunk");
    TEST_ASSERT(prefill_dev_floor(0.0, 0.005, 0.001, 16, 256) == 0 &&
                prefill_dev_floor(0.1, 0.005, 0.0, 16, 256) == 0, "floor: unknown costs keep it");
    /* The device's cost: a chunk collected late (the CPU's rows beside it
     * took longer) is an upper bound, which neither starts nor raises the
     * estimate but may lower it; a timed chunk averages in. */
    TEST_ASSERT(prefill_dev_cost(0.0, 0.5, 0) == 0.0, "device cost: a bound alone is no estimate");
    TEST_ASSERT(prefill_dev_cost(0.1, 0.5, 0) == 0.1, "device cost: a larger bound keeps it");
    TEST_ASSERT(prefill_dev_cost(0.1, 0.05, 0) < 0.1, "device cost: a smaller bound lowers it");
    TEST_ASSERT(prefill_dev_cost(0.0, 0.2, 1) == 0.2 && prefill_dev_cost(0.1, 0.2, 1) > 0.1,
                "device cost: a timed chunk starts and moves it");
    /* Served: the prompts' tails (prompt length mod CHUNK, 20 to 60 rows)
     * go to the device under the given floor of 16 until the costs are
     * known. A CPU of 1 ms plus 1 ms a row (as the start-up probe hands
     * it) against a device whose chunk takes a second more: the floor
     * rises to the chunk once the device's first chunk is timed. */
    static PrefixCache pc;
    static char got[N][1024];
    DvPart *p = fake_part(FAKE_SLOW);
    g_cpu_w = 0.001;
    g_cpu_r = 0.001;
    BatchCore *bc = core(1, p, &pc, 16);
    g_cpu_w = g_cpu_r = 0;
    if (!bc) return;
    run(bc, N, prompts, got, NULL, NULL);
    const int floor = batch_core_prefill_floor(bc);
    printf("  slow device: floor %d rows, the device ran %lld rows\n", floor,
           batch_core_prefill_rows(bc));
    TEST_ASSERT(floor > 60, "a slow device's floor rises above the prompts' tails");
    /* Each prompt is one full chunk and a tail; the device runs the full
     * chunks (4 x CHUNK) and, at most, tails begun before its first chunk
     * was timed (the floor of 16 had them run 618 rows here). */
    TEST_ASSERT(batch_core_prefill_rows(bc) <= 4 * CHUNK + 60, "the later tails ran on the CPU");
    TEST_ASSERT(same(base, got), "slow device: text unchanged");
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
    fake_free(p);
    /* The other way: a CPU of ten seconds a row (the start-up line handed
     * in) against the same device: the floor falls below the 16 given (a
     * row or two: the device's chunk would have to take 160 s to keep it);
     * the given floor is where it starts, not a bound. */
    p = fake_part(FAKE_SLOW);
    g_cpu_r = 10.0;
    bc = core(1, p, &pc, 16);
    g_cpu_r = 0;
    if (!bc) return;
    run(bc, N, prompts, got, NULL, NULL);
    printf("  slow CPU: floor %d rows\n", batch_core_prefill_floor(bc));
    TEST_ASSERT(batch_core_prefill_floor(bc) < 16, "a slow CPU's floor falls below the one given");
    TEST_ASSERT(same(base, got), "slow CPU: text unchanged");
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
    fake_free(p);
}

/* Case 12 (the header). */
static void test_off(char prompts[N][2048], char base[N][1024]) {
    /* The rule: off past the margin, back on only at or below the CPU's
     * cost, unknown costs keep the state. */
    TEST_ASSERT(prefill_dev_off(0.105, 0.100, 0) == 0 && prefill_dev_off(0.120, 0.100, 0) == 1,
                "off: only past the margin");
    TEST_ASSERT(prefill_dev_off(0.105, 0.100, 1) == 1 && prefill_dev_off(0.095, 0.100, 1) == 0,
                "back on: only at or below the CPU's cost");
    TEST_ASSERT(prefill_dev_off(0.0, 0.1, 1) == 1 && prefill_dev_off(0.1, 0.0, 0) == 0,
                "off: unknown costs keep the state");
    static PrefixCache pc;
    static char got[N][1024];
    /* Under auto, a device whose chunk takes a second more than the CPU's
     * step (1 ms + 1 ms a row, as the start-up probe hands it) turns off
     * after its first chunk; the rest of the prompts run on the CPU. The
     * jobs carry the server's device key, which a CPU job drops. */
    DvPart *p = fake_part(FAKE_DEAR);
    g_cpu_w = g_cpu_r = 0.001;
    g_may_off = 1;
    g_kv_dev = 7;
    BatchCore *bc = core(1, p, &pc, 16);
    if (!bc) return;
    run(bc, N, prompts, got, NULL, NULL);
    printf("  auto, slow device: off %d, the device ran %lld chunks, the CPU %lld\n",
           batch_core_prefill_off(bc), batch_core_prefill_chunks(bc, 0),
           batch_core_prefill_chunks(bc, 1));
    TEST_ASSERT(batch_core_prefill_off(bc), "auto: a device slower than the CPU turns off");
    TEST_ASSERT(batch_core_prefill_chunks(bc, 0) == 1,
                "auto: one chunk ran on it, the one that timed it");
    TEST_ASSERT(same(base, got), "auto, off: text unchanged");
    /* Jobs admitted while it is off are the CPU's: a prompt seen before
     * reuses every full block, not a chunk's multiple, and the device
     * runs no chunk of theirs. */
    static char one[N][2048];
    static int cached[N], np[N];
    memcpy(one[0], prompts[1], sizeof(one[0]));
    run(bc, 1, one, got, NULL, NULL);
    run(bc, 1, one, got, cached, np);
    printf("  off: prompt 1 again reused %d of %d tokens\n", cached[0], np[0]);
    TEST_ASSERT(cached[0] == (np[0] - 1) / 16 * 16,
                "off: a new job reuses every full block, as on the CPU");
    TEST_ASSERT(batch_core_prefill_chunks(bc, 0) == 1,
                "off: no chunk of a new job ran on the device");
    /* Probes: with the cache off every job runs its full prompt chunk, so
     * the CPU's chunks pass PREFILL_PROBE_CHUNKS and probes are due; the
     * CPU computes a probe's rows afterwards (FAKE_FAST hands back zero K
     * and V, and the text stays the CPU's). A device that got faster comes
     * back on: new jobs' chunks then run on it (FAKE_OK). */
    p->mode = FAKE_FAST;
    g_use_cache = 0;
    const int begins = p->begins;
    for (int r = 0; r < 12 && batch_core_prefill_off(bc); r++) {
        run(bc, N, prompts, got, NULL, NULL);
        TEST_ASSERT(same(base, got), "off, probed: text unchanged");
    }
    printf("  probes: %d chunks begun on the device, off %d\n", p->begins - begins,
           batch_core_prefill_off(bc));
    TEST_ASSERT(p->begins > begins, "off: the device is probed");
    TEST_ASSERT(!batch_core_prefill_off(bc), "a device faster than the CPU comes back");
    TEST_ASSERT(batch_core_prefill_chunks(bc, 0) == 1, "a probe is not a device chunk");
    p->mode = FAKE_OK;
    run(bc, N, prompts, got, NULL, NULL);
    TEST_ASSERT(batch_core_prefill_chunks(bc, 0) > 1,
                "back on: new jobs' chunks run on the device");
    TEST_ASSERT(same(base, got), "back on: text unchanged");
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
    /* --placement single: the same slow device keeps every chunk. */
    p->mode = FAKE_DEAR;
    g_may_off = 0;
    g_use_cache = 1;
    bc = core(1, p, &pc, 16);
    g_cpu_w = g_cpu_r = 0;
    g_kv_dev = 0;
    if (!bc) return;
    run(bc, N, prompts, got, NULL, NULL);
    TEST_ASSERT(!batch_core_prefill_off(bc) && batch_core_prefill_chunks(bc, 0) >= N,
                "single: a slow device is never off");
    batch_core_destroy(bc);
    prefix_cache_free(&pc);
    fake_free(p);
}

int main(void) {
    tn_simd_init();
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    if (!f) { printf("  (no model at %s; set DAVROS_TEST_MODEL) skipped\n", path); TEST_SUMMARY(); }
    fclose(f);
    /* A 512-position context: case 8's pool of one context is then smaller
     * than four requests of about 320 positions. */
    KVStrategyOptions ko;
    memset(&ko, 0, sizeof(ko));
    ko.ctx_size = 512;
    kv_strategy_set_options(&ko);
    TP = threadpool_create(4);
    memset(&M, 0, sizeof(M));
    if (load_gguf_model(&M, path, true, 512, TP, false) != TN_OK ||
        tokenizer_load_from_gguf(&T, &M.gguf_hdr) != TN_OK ||
        !batch_core_supported(&M.weights, &M.moe_config)) {
        printf("  (model %s not usable for batching) skipped\n", path);
        threadpool_destroy(TP);
        TEST_SUMMARY();
    }
    g_fake.size = sizeof(DvBackendOps);
    g_fake.abi = DV_BACKEND_ABI;
    g_fake.name = "fakeprefill";
    g_fake.prefill_begin = fake_begin;
    g_fake.prefill_end = fake_end;

    static char prompts[N][2048];
    static const char *const words[] = { "lighthouse", "keeper", "storm", "harbour", "lantern",
                                         "ship", "wave", "rock", "night", "tide", "fog", "bell" };
    unsigned seed = 11;
    for (int i = 0; i < N; i++) {
        int n = snprintf(prompts[i], sizeof(prompts[i]), "Story %d:", i);
        for (int w = 0; w < 110 + 7 * i; w++) {
            seed = seed * 1103515245u + 12345u;
            n += snprintf(prompts[i] + n, sizeof(prompts[i]) - (size_t)n, " %s", words[(seed >> 16) % 12]);
        }
    }

    static char base[N][1024], got[N][1024];
    long long rows = 0, declined = 0;
    for (int paged = 0; paged < 2; paged++) {
        serve(paged, NULL, prompts, base, &rows, &declined);
        DvPart *p = fake_part(FAKE_OK);
        serve(paged, p, prompts, got, &rows, &declined);
        fake_free(p);
        printf("  %s: the device ran %lld prompt rows\n", paged ? "paged" : "contiguous", rows);
        TEST_ASSERT(rows >= 2 * CHUNK, paged ? "paged: prompt chunks ran on the device"
                                           : "contiguous: prompt chunks ran on the device");
        TEST_ASSERT(same(base, got), paged ? "paged: text with the prefill device == the CPU's"
                                           : "contiguous: text with the prefill device == the CPU's");
    }
    DvPart *p = fake_part(FAKE_DECLINE);
    serve(1, p, prompts, got, &rows, &declined);
    fake_free(p);
    TEST_ASSERT(rows == 0 && declined > 0, "a device that declines runs no rows; the CPU runs them");
    TEST_ASSERT(same(base, got), "declined chunks: text unchanged");
    long long prompt_rows = 0;
    for (int i = 0; i < N; i++) prompt_rows += (long long)strlen(prompts[i]);   /* > tokens */
    TEST_ASSERT(declined <= prompt_rows, "the declined counter counts the rows the CPU ran");
    p = fake_part(FAKE_FAIL);
    serve(1, p, prompts, got, &rows, &declined);
    fake_free(p);
    TEST_ASSERT(rows == 0 && same(base, got), "a device that fails to start a chunk: the CPU runs it, text unchanged");
    p = fake_part(FAKE_DROP_KV);
    serve(1, p, prompts, got, &rows, &declined);
    fake_free(p);
    TEST_ASSERT(rows > 0 && !same(base, got), "a device that drops its KV changes the text (the check bites)");

    /* Case 11: a module that hands the host its chunk's wait
     * (DvHost.wait_offload), the core stepped as the engine steps it: each
     * chunk's step is left in flight once the CPU's rows are done, its wait
     * runs off the step (here, between runs), and the next run ends the
     * step. The text is the CPU's, and no chunk ends before its wait.
     * Stepped by batch_core_iterate instead (may_fence 0), the core waits
     * itself before the end. */
    for (int eng = 1; eng >= 0; eng--) {
        g_engine_runs = eng;
        g_fences = g_fence_bad = 0;
        p = fake_part(FAKE_OFFLOAD);
        serve(1, p, prompts, got, &rows, &declined);
        printf("  offload (%s): %d chunks, %d host waits, %d steps in flight\n",
               eng ? "engine runs" : "iterate", p->ends, p->offloaded, g_fences);
        TEST_ASSERT(rows >= 2 * CHUNK && same(base, got),
                    eng ? "offloaded wait, engine runs: chunks on the device, text == the CPU's"
                        : "offloaded wait, iterate: chunks on the device, text == the CPU's");
        TEST_ASSERT(p->ends > 0 && p->offloaded == p->ends && p->early == 0,
                    eng ? "engine runs: every chunk's wait went to the host and ran before its end"
                        : "iterate: every chunk's wait went to the host and ran before its end");
        if (eng)
            TEST_ASSERT(g_fences == p->ends && g_fence_bad == 0,
                        "engine runs: each chunk's step was left in flight and collected next");
        fake_free(p);
    }

    test_reuse(prompts);
    test_floor(prompts, base);
    test_off(prompts, base);

    tokenizer_free(&T);
    loaded_model_free(&M);
    threadpool_destroy(TP);
    TEST_SUMMARY();
}
