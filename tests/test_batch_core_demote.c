/*
 * tests/test_batch_core_demote.c - the batch core's demote ahead of
 * eviction (row 3-62) through a paged core and a real disk store. Needs a
 * model: DAVROS_TEST_MODEL or models/smollm2-q8_0.gguf (skipped when absent).
 *
 * The store's server and writer run as an app's children in a temp dir
 * (as tests/test_kv_disk.c's run_store_app); the core runs on a plain
 * thread, as the engine's device thread runs it. The pool holds one
 * 256-position context (16 blocks of 16) and a step runs up to 256 rows,
 * so a 200-token prompt runs in one step. A demote begun while a job runs
 * copies its first piece (64 positions) at that boundary and the rest at
 * later ones; each case starts one that way and checks the boundary after
 * (row 3-62's guards, review w8-batch2-6 F1):
 *
 *   (i) reuse: A (200 tokens, one generated) ends at the boundary that
 *   admits B (another 200-token prompt) and begins A's demote; B's prompt
 *   step takes every free block, A's included, so A's chain is evicted
 *   mid-copy. At a copy time of 0.3 ms a position (planted, as every rate
 *   here) the rest of the copy is made as
 *   the pool evicts the chain (its blocks still hold A's rows), so A is
 *   written, not missed (row 3-87). With copies timed at 1 ms a position
 *   the rest would take over 50 ms: it is not made, the chain is counted
 *   in the store's demote_missed (not put_drops), and at the next
 *   boundary the demote is cancelled (kv_pool_chain_live: the blocks hold
 *   B's rows now): lost, nothing written, no abandon counted, inflight 0.
 *
 *   (ii) taken back: C (one token, generating) runs beside A; A ends and
 *   its demote begins; A's prompt comes again, and its admission takes
 *   A's cached chain, last block included, so at that boundary the demote
 *   is abandoned (abandoned 1, nothing written, inflight 0).
 *
 *   (iii) after (ii), with every job done, the cached chain is demoted and
 *   written (done 1, the store's puts 1).
 *
 *   (iv) the gate: with the store's inflight at the demotes' share of
 *   inflight_cap a cached chain's demote is refused and counted; with a
 *   checkpoint waiting inside the share it is written (row 3-75).
 */
#include "test_harness.h"
#include "cli/model_load.h"
#include "engine/batch_core.h"
#include "kv_cache/kv_disk.h"
#include "kv_cache/kv_quant_ops.h"
#include "kv_cache/kv_strategy.h"
#include "kv_cache/kvstore.h"
#include "math/simd_dispatch.h"
#include "runtime/xtc_rt.h"
#include "threading/thread_pool.h"
#include "tokenizer/tokenizer_gguf.h"
#include "transformer/gen_params.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_fs.h>
#include <xtc_orc.h>
#include <xtc_proc.h>
#include <xtc_svr.h>

#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>   /* mkdtemp on macOS */

#define CTX 256
#define PROMPT 200

static LoadedModel M;
static Tokenizer T;
static ThreadPool *TP;
static char g_dir[512];
static KvStore g_ks;
static xtc_app_t *g_app;
static atomic_int g_done;
static int g_case;   /* 0: (i) slow; 1: (ii), (iii), (v); 2: the gate (iv); 3: idle end (vi);
                        4: (i) at a quick copy rate */

static void clear_dir(void) {
    xtc_fs_dir_t *dd = NULL;
    const char *e = NULL;
    char p[1100];
    if (xtc_fs_dir_open(g_dir, &dd) != XTC_OK) return;
    while (xtc_fs_dir_next(dd, &e) == XTC_OK && e)
        if (e[0] != '.' || strncmp(e, ".tmp-", 5) == 0) {
            snprintf(p, sizeof(p), "%s/%s", g_dir, e);
            remove(p);
        }
    xtc_fs_dir_close(dd);
}

/* A greedy job of PROMPT ids from seed (distinct seeds share no block)
 * generating one token, with the block cache on. */
static void job_init(BatchCoreJob *j, GenerationParams *gp, GenerationStats *st, atomic_int *ab,
                     int *ids, int seed) {
    for (int i = 0; i < PROMPT; i++) ids[i] = 100 + (i * 37 + seed * 101) % 2000;
    free(j->out);   /* a job run before (case (i) runs twice) */
    memset(j, 0, sizeof(*j));
    gen_params_default(gp);
    gp->ignore_eos = true;
    gp->sampler.temperature = 0.0f;
    gp->prompt_ids = ids;
    gp->n_prompt_ids = PROMPT;
    gp->max_tokens = 1;
    memset(st, 0, sizeof(*st));
    gp->stats = st;
    atomic_store(ab, 0);
    j->prompt = "";
    j->gp = gp;
    j->abort = ab;
    j->use_cache = 1;
}

/* Iterates bc until job j's session is done (it ends at the next boundary). */
static int step_until(BatchCore *bc, const BatchCoreJob *j) {
    for (int it = 0; it < 2000 && !j->g.done; it++) batch_core_iterate(bc);
    return j->g.done;
}

/* Iterates bc until it holds no job, then drains its done list. */
static void run_out(BatchCore *bc) {
    for (int it = 0; it < 4000 && batch_core_busy(bc); it++) batch_core_iterate(bc);
    while (batch_core_take_done(bc)) {}
}

static void sleep_ms(int ms) { (void)xtc_thrd_sleep_ns((int64_t)ms * 1000000LL); }

/* The most a wait for the store may take. Its writer syncs every checkpoint
 * to disk, and on a host busy writing (a build beside the test) one took
 * 20 s on FreeBSD's ZFS. The ceiling is eight times that: a wait that
 * reaches it met a store that stopped, not a slow disk, and says so. A
 * run's six waits at the ceiling still end inside `make test`'s
 * TEST_TIMEOUT, so the checks behind them report. */
#define STORE_WAIT_S 160

/* Waits until the store has settled puts checkpoints (each written or
 * dropped: the checks after the wait tell which) and holds at most
 * inflight bytes in flight, or until STORE_WAIT_S passed. */
static void store_wait(long long puts, long long inflight) {
    const int64_t give_up = xtc_clock_mono() + STORE_WAIT_S * 1000000000LL;
    while (atomic_load(&g_ks.puts) + atomic_load(&g_ks.put_drops) < puts ||
           atomic_load(&g_ks.inflight) > inflight) {
        if (xtc_clock_mono() >= give_up) {
            printf("  (the store did not settle in %d s: %lld written, %lld dropped, %lld bytes "
                   "in flight)\n", STORE_WAIT_S, (long long)atomic_load(&g_ks.puts),
                   (long long)atomic_load(&g_ks.put_drops),
                   (long long)atomic_load(&g_ks.inflight));
            return;
        }
        sleep_ms(2);
    }
}

static BatchCore *core(PrefixCache *pc) {
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = 2; o.max_batch_rows = CTX; o.groups = 1;
    o.kv_block_size = 16;
    o.kv_budget_tokens = CTX;
    prefix_cache_init(pc, M.state->max_seq_len);
    BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, pc, NULL, &M.moe_config,
                                      &T, TP, &o);
    if (bc && batch_core_demote_to(bc, &g_ks) != 0) { batch_core_destroy(bc); bc = NULL; }
    return bc;
}

/* The demote counters (batch_core_demotes) and the store's. */
typedef struct {
    long long done, abandoned, wasted, refused, lost, inflight, puts, drops, missed;
} Counts;
static Counts counts(const BatchCore *bc) {
    Counts c;
    BatchCoreDemotes dm;
    batch_core_demotes(bc, &dm);
    c.done = dm.done;
    c.abandoned = dm.abandoned;
    c.wasted = dm.wasted;
    c.refused = dm.refused;
    c.lost = dm.lost;
    c.inflight = atomic_load(&g_ks.inflight);
    c.puts = atomic_load(&g_ks.puts);
    c.drops = atomic_load(&g_ks.put_drops);
    c.missed = atomic_load(&g_ks.demote_missed);
    return c;
}

/* (i): a chain whose blocks another request takes mid-copy, the copy time a
 * position planted (batch_core_demote_set_rate holds it, whatever this
 * host's copies take): at 0.3 ms the rest after the first piece takes about
 * 38 ms and is made at eviction; slow, at 1 ms, it is too long to make. */
static void case_reuse(BatchCore *bc, int slow) {
    static BatchCoreJob jobs[2];
    static GenerationParams gp[2];
    static GenerationStats st[2];
    static atomic_int ab[2];
    static int ids[2][PROMPT];
    job_init(&jobs[0], &gp[0], &st[0], &ab[0], ids[0], 1);
    batch_core_add(bc, &jobs[0]);
    TEST_ASSERT(step_until(bc, &jobs[0]), "A runs its prompt");
    job_init(&jobs[1], &gp[1], &st[1], &ab[1], ids[1], 2);
    gp[1].max_tokens = 4;
    batch_core_add(bc, &jobs[1]);
    batch_core_demote_set_rate(bc, slow ? 1e-3 : 0.3e-3);
    batch_core_iterate(bc);   /* A ends, B starts, A's demote begins; B's prompt evicts it */
    Counts c = counts(bc);
    if (!slow) {
        TEST_ASSERT(c.done == 1 && c.missed == 0, "(i) the copy is finished as A is evicted");
        store_wait(1, 0);
        batch_core_iterate(bc);
        c = counts(bc);
        TEST_ASSERT(c.lost == 0 && c.puts == 1 && c.drops == 0 && c.inflight == 0,
                    "(i) A is written, not lost");
        run_out(bc);
        return;
    }
    TEST_ASSERT(c.inflight > 0, "(i) A's demote is under way");
    TEST_ASSERT_EQ((int)c.missed, 1, "(i) A's chain was evicted mid-copy (demote_missed)");
    batch_core_iterate(bc);   /* the boundary that finds A's blocks reused */
    c = counts(bc);
    TEST_ASSERT_EQ((int)c.abandoned, 0, "(i) the copy is cancelled, not counted as abandoned");
    TEST_ASSERT_EQ((int)c.lost, 1, "(i) but as lost (evicted mid-copy)");
    TEST_ASSERT(c.done == 0 && c.inflight == 0, "(i) nothing completes, its bytes go back");
    TEST_ASSERT(c.puts == 0 && c.drops == 0, "(i) nothing written, nothing counted dropped");
    run_out(bc);
}

/* (ii) and (iii): a chain its own prompt takes back mid-copy; then the
 * chain demoted once nothing interrupts it. */
static void case_taken_back(BatchCore *bc) {
    static BatchCoreJob jobs[3];
    static GenerationParams gp[3];
    static GenerationStats st[3];
    static atomic_int ab[3];
    static int ids[3][PROMPT];
    job_init(&jobs[2], &gp[2], &st[2], &ab[2], ids[2], 3);
    gp[2].n_prompt_ids = 1;
    gp[2].max_tokens = 10;   /* 11 positions: no full block of its own to demote */
    job_init(&jobs[0], &gp[0], &st[0], &ab[0], ids[0], 1);
    batch_core_add(bc, &jobs[2]);
    batch_core_add(bc, &jobs[0]);
    TEST_ASSERT(step_until(bc, &jobs[0]), "A runs its prompt beside C");
    batch_core_iterate(bc);   /* A ends; C runs on, so A's demote copies a first piece */
    Counts c = counts(bc);
    TEST_ASSERT(c.inflight > 0 && c.done == 0, "(ii) A's demote is under way");
    job_init(&jobs[1], &gp[1], &st[1], &ab[1], ids[1], 1);   /* A's prompt again */
    batch_core_add(bc, &jobs[1]);
    batch_core_iterate(bc);   /* its admission takes A's chain, then the demote looks */
    c = counts(bc);
    TEST_ASSERT_EQ((int)c.abandoned, 1, "(ii) a chain its request took back is abandoned");
    TEST_ASSERT_EQ((int)c.lost, 0, "(ii) and not counted lost");
    TEST_ASSERT(c.done == 0 && c.inflight == 0 && c.puts == 0,
                "(ii) nothing written, its bytes go back");
    run_out(bc);
    batch_core_iterate(bc);
    store_wait(1, 0);
    c = counts(bc);
    TEST_ASSERT(c.done == 1 && c.puts == 1, "(iii) the chain is demoted and written at last");
    TEST_ASSERT_EQ((int)c.drops, 0, "(iii) and nothing is counted dropped");

    /* (v), on this core: (i)'s situation (D ends at the boundary that
     * admits E, whose prompt step takes every free block, D's chain
     * included), with copies timed so a 20 ms piece is 64 positions and
     * D's 192-position chain three pieces. With a step that size seen (A's
     * prompt) the pieces would come too late: at 0.2 ms a position (38 ms
     * whole) D's chain is copied whole at that boundary and written, not
     * lost; at 0.6 ms (115 ms whole, over DEMOTE_PIECE_MAX_S) it goes in
     * pieces as before, and E's step takes it with the rest of the copy
     * still too long to make then (about 70 ms): lost (rows 3-76, 3-87). */
    static BatchCoreJob more[4];
    static GenerationParams mgp[4];
    static GenerationStats mst[4];
    static atomic_int mab[4];
    static int mids[4][PROMPT];
    for (int k = 0; k < 2; k++) {
        job_init(&more[2 * k], &mgp[2 * k], &mst[2 * k], &mab[2 * k], mids[2 * k], 4 + 2 * k);
        batch_core_add(bc, &more[2 * k]);
        TEST_ASSERT(step_until(bc, &more[2 * k]), "(v) D runs its prompt");
        job_init(&more[2 * k + 1], &mgp[2 * k + 1], &mst[2 * k + 1], &mab[2 * k + 1],
                 mids[2 * k + 1], 5 + 2 * k);
        mgp[2 * k + 1].max_tokens = 4;
        batch_core_add(bc, &more[2 * k + 1]);
        const Counts c0 = counts(bc);
        batch_core_demote_set_rate(bc, k == 0 ? 0.2e-3 : 0.6e-3);
        batch_core_iterate(bc);   /* D ends, E is admitted; D's copy whole, or a first piece */
        const Counts c1 = counts(bc);
        batch_core_iterate(bc);   /* the boundary that finds the blocks reused, if they were */
        const Counts c2 = counts(bc);
        if (k == 0)
            TEST_ASSERT(c1.done == c0.done + 1 && c2.lost == c0.lost,
                        "(v) at 38 ms whole it is copied whole at that boundary, not lost");
        else
            TEST_ASSERT(c1.done == c0.done && c2.lost == c0.lost + 1,
                        "(v) at 115 ms it goes in pieces, and E's step takes it: lost");
        run_out(bc);
        store_wait(0, 0);
    }
}

/* (iv): the gate. A's chain is cached with no job running; the store's
 * inflight stands in for a request's checkpoint waiting for the disk.
 * Within the demotes' share (inflight_cap / KVSTORE_DEMOTE_SHARE, less the
 * chain's bytes) the demote begins; past it, it is refused and counted;
 * once the disk is idle again it begins. */
static void case_gate(BatchCore *bc) {
    static BatchCoreJob job;
    static GenerationParams gp;
    static GenerationStats st;
    static atomic_int ab;
    static int ids[PROMPT];
    job_init(&job, &gp, &st, &ab, ids, 1);
    gp.max_tokens = 1;
    g_ks.inflight_cap = 64ULL << 20;   /* a 200-position SmolLM2 chain is about 7 MB */
    const long long share = (long long)(g_ks.inflight_cap / KVSTORE_DEMOTE_SHARE);
    atomic_store(&g_ks.inflight, share);   /* the share full: refused */
    batch_core_add(bc, &job);
    run_out(bc);
    batch_core_iterate(bc);
    batch_core_iterate(bc);   /* the same chain refused again: counted once */
    Counts c = counts(bc);
    TEST_ASSERT(c.refused == 1 && c.done == 0,
                "(iv) past the demotes' share: refused, counted once");
    atomic_store(&g_ks.inflight, 1 << 20);   /* 1 MB waiting: inside the share */
    batch_core_iterate(bc);
    c = counts(bc);
    TEST_ASSERT(c.done == 1, "(iv) a checkpoint waiting within the share: the demote runs");
    store_wait(1, 1 << 20);   /* the megabyte planted above stays in flight */
    atomic_fetch_sub(&g_ks.inflight, 1 << 20);
    c = counts(bc);
    TEST_ASSERT(c.puts == 1 && c.drops == 0, "(iv) and its checkpoint is written");
}

/* (vi): a demote under way when the last job ends. A ends beside C, so
 * its demote copies a first piece; C then finishes in the step after,
 * which ends the core's last job in finish_done, after that step's
 * boundary: the engine calls no boundary after it (nothing is busy), so
 * the copy must end there, written, holding no reservation. */
static void case_idle_end(BatchCore *bc) {
    static BatchCoreJob jobs[2];
    static GenerationParams gp[2];
    static GenerationStats st[2];
    static atomic_int ab[2];
    static int ids[2][PROMPT];
    job_init(&jobs[1], &gp[1], &st[1], &ab[1], ids[1], 3);
    gp[1].n_prompt_ids = 1;
    gp[1].max_tokens = 4;   /* C: past A's end by a few steps, no full block of its own */
    job_init(&jobs[0], &gp[0], &st[0], &ab[0], ids[0], 1);
    batch_core_add(bc, &jobs[1]);
    batch_core_add(bc, &jobs[0]);
    TEST_ASSERT(step_until(bc, &jobs[0]), "(vi) A runs its prompt beside C");
    batch_core_demote_set_rate(bc, 1e-3);   /* 20 positions a piece: A's copy spans steps */
    batch_core_iterate(bc);   /* A ends; C runs on; A's demote copies a first piece */
    Counts c = counts(bc);
    TEST_ASSERT(c.inflight > 0 && c.done == 0, "(vi) A's demote is under way beside C");
    for (int it = 0; it < 100 && batch_core_busy(bc); it++) batch_core_iterate(bc);
    while (batch_core_take_done(bc)) {}
    TEST_ASSERT(!batch_core_busy(bc), "(vi) C ended, the core holds no job");
    c = counts(bc);
    TEST_ASSERT(c.done == 1, "(vi) the copy under way ended with the last job");
    store_wait(0, 0);
    TEST_ASSERT(atomic_load(&g_ks.inflight) == 0 && atomic_load(&g_ks.puts) == 1,
                "(vi) written, and no reservation is left");
}

/* The driver thread: waits for the store's server and writer, runs case
 * g_case on a fresh core, then stops the app. */
static void *driver(void *arg) {
    (void)arg;
    xtc_pid_t pid;
    for (int i = 0; i < 2000 && (xtc_reg_get(g_ks.reg, "kvstore", &pid) != XTC_OK ||
                                 xtc_reg_get(g_ks.reg, KVSTORE_WRITER, &pid) != XTC_OK);
         i++)
        sleep_ms(5);
    static PrefixCache pc;
    BatchCore *bc = core(&pc);
    TEST_ASSERT(bc != NULL, "a paged core demoting to the store");
    if (bc) {
        if (g_case == 0) case_reuse(bc, 1);
        else if (g_case == 4) case_reuse(bc, 0);
        else if (g_case == 1) case_taken_back(bc);
        else if (g_case == 3) case_idle_end(bc);
        else case_gate(bc);
        batch_core_destroy(bc);
        prefix_cache_free(&pc);
    }
    atomic_store(&g_done, 1);
    xtc_app_drain_report_t rep = XTC_APP_DRAIN_REPORT_INIT;
    (void)xtc_app_shutdown(g_app, 5LL * 1000000000LL, 2LL * 1000000000LL, &rep);
    return NULL;
}

/* Runs the store's server and writer as an app beside the driver, case c. */
static void run_case(int c) {
    clear_dir();
    g_case = c;
    atomic_store(&g_done, 0);
    KvDiskModel m;
    kv_disk_model(&m, &M.config, 0, 0);
    kvstore_init(&g_ks, g_dir, 1ULL << 30, &m, 16);
    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    ao.no_tuning_check = 1;
    TEST_ASSERT(xtc_app_create(&ao, &g_app) == XTC_OK, "app");
    kvstore_prepare(&g_ks, xtc_app_registry(g_app));
    xtc_child_spec_t kids[2];
    (void)kvstore_child_specs(&g_ks, NULL, kids);
    TEST_ASSERT(xtc_app_start(g_app, kids, 2) == XTC_OK, "start");
    pthread_t th;
    pthread_create(&th, NULL, driver, NULL);
    (void)xtc_app_run(g_app);
    pthread_join(th, NULL);
    TEST_ASSERT(atomic_load(&g_done), "the driver finished");
    xtc_app_destroy(g_app);
    kvstore_fini(&g_ks);
    clear_dir();
}

int main(void) {
    /* A store cut off with a write pending leaves a leak, and LeakSanitizer's
     * exit flushes no buffer: the failed checks' lines would go with it. */
    setvbuf(stdout, NULL, _IONBF, 0);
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
        M.state->kv_type != KV_TYPE_F32) {
        printf("  (model %s not a batched decoder with F32 KV) skipped\n", path);
        threadpool_destroy(TP);
        TEST_SUMMARY();
    }
    snprintf(g_dir, sizeof(g_dir), "%s", tn_test_tmp("demote-XXXXXX"));
    if (!mkdtemp(g_dir)) { printf("mkdtemp failed\n"); return 1; }
    davros_rt_init();
    run_case(0);
    run_case(1);
    run_case(2);
    run_case(3);
    run_case(4);
    remove(g_dir);
    tokenizer_free(&T);
    loaded_model_free(&M);
    threadpool_destroy(TP);
    TEST_SUMMARY();
}
