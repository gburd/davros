/*
 * tests/test_engine.c — the libxtc engine proc (engine/engine.c, migration
 * P2, 2026-11-09). Ported from test_gen_queue.c, test_cancel.c and
 * test_batch_scheduler.c:
 *   - admission: strict FIFO by units, 429 when busy without a queue, a full
 *     queue, queue timeouts, whole-engine requests not starved, positions;
 *     --max-queued-tokens: 503 with a Retry-After while the prompt backlog
 *     is at the cap;
 *   - cancellation by id (queued and running), by job among jobs that share
 *     an id (the choices of an n > 1 request), on the request proc dying,
 *     and the sticky shutdown;
 *   - hand-backs to a full mailbox: eight jobs of one request finish while
 *     its 4-message mailbox is full, and each asks for at most a few ROOM
 *     messages while the request drains it;
 *   - with a model (DAVROS_TEST_MODEL or models/smollm2-q8_0.gguf, skipped
 *     when absent): batched requests give the same text as generate_ex, in
 *     greedy and seeded sampling, with a slot/KV budget smaller than the
 *     load, and a cancel stops only its own request;
 *   - the layer pipeline (ROADMAP 5.4): the model as two CPU parts, part 0
 *     on device 0's thread and part 1 on device 1's, two groups: 8
 *     concurrent greedy requests give the same text as with one group
 *     (the parts one after the other), and both device threads ran steps;
 *   - rows by speed (data mode): two whole-model CPU parts as two routes on
 *     two device threads, one probed 3x slower: 8 concurrent greedy
 *     requests give the one-group text, both routes serve requests, and
 *     the faster route takes more of them; again with the requests
 *     arriving 40 ms apart, so admission runs while the routes decode;
 *   - batch_core_reset (an engine restart) with one group's stage in
 *     flight on a fenced part: a request after it is still served;
 *   - batch_core_reset with --kv-disk-dir's KV I/O queued on the parts: a
 *     cold prompt's checkpoint read is dropped (not written, its bytes
 *     given back), and a disk load's dropped writes leave the slot fit
 *     for the next request;
 *   - data mode: a repeated prompt goes to the route whose slot holds its
 *     prefix when the routes are equally fast, and reuses it;
 *   - the pipeline's groups are rebalanced at a boundary: a group whose
 *     jobs ended takes some of the other's, and below pipe_min_jobs every
 *     job gathers in group 0.
 *
 * The engine and the "request" procs run on one xtc_app loop; exclusive jobs
 * use a fake runner (pieces on a timer) so the queue tests need no model.
 */
#include "test_harness.h"
#include "backend/cpu_backend.h"
#include "engine/engine.h"
#include "kv_cache/kvstore.h"
#include "runtime/xtc_rt.h"
#include "sampling/sampling.h"
#include "cli/model_load.h"
#include "speculative/spec_scratch.h"
#include "threading/thread_pool.h"
#include "transformer/forward.h"
#include "math/simd_dispatch.h"
#include "tokenizer/tokenizer_gguf.h"

#include <xtc.h>
#include <xtc_accel.h>
#include <xtc_app.h>
#include <xtc_proc.h>

#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>

/* ── Harness: an app with the engine proc and one driver proc ───────────── */

static EngineShared SH;
static xtc_app_t *APP;

typedef struct {
    EngineJob job;          /* first: EngineJob* == TestJob* */
    char      text[4096];
    size_t    len;
    int       pieces;
    int       done;         /* 1 DONE, 2 REJECTED */
    int       positions[8];
    int       n_positions;
    int       started;
    int       stop_after;   /* fake runner: pieces to emit */
} TestJob;

static void sleep_ms(int ms) {
    struct timespec ts = { ms / 1000, (long)(ms % 1000) * 1000000L };
    nanosleep(&ts, NULL);
}

/* ENGINE_JOB_ENCODER: run_exclusive calls, and jobs those calls ran. */
static int g_enc_calls, g_enc_seen;

/* Fake exclusive runner: emits job->stop_after pieces ("p0 p1 ...") 2 ms
 * apart, stopping early when cancelled. */
static void fake_exclusive(EngineJob *job, void *ud) {
    (void)ud;
    TestJob *t = (TestJob *)job;
    if (job->kind == ENGINE_JOB_ENCODER) {   /* the group runs in this one call */
        g_enc_calls++;
        for (EngineJob *r = job; r; r = r->ride) {
            g_enc_seen++;
            r->stats.finish_reason = GEN_FINISH_STOP;
        }
        sleep_ms(5);
        return;
    }
    job->stats.finish_reason = GEN_FINISH_LENGTH;
    for (int i = 0; i < t->stop_after; i++) {
        char piece[16];
        snprintf(piece, sizeof(piece), "p%d ", i);
        if (engine_job_piece(job, piece)) { job->stats.finish_reason = GEN_FINISH_CANCELLED; break; }
        job->stats.completion_tokens++;
        sleep_ms(2);
    }
}

static void tj_init(TestJob *t, EngineJobKind kind, const char *id, int pieces) {
    memset(t, 0, sizeof(*t));
    t->job.kind = kind;
    t->job.requester = xtc_self();
    snprintf(t->job.public_id, sizeof(t->job.public_id), "%s", id);
    gen_params_default(&t->job.gp);
    t->stop_after = pieces;
}

static int admit(TestJob *t) {
    return engine_admit(&SH, &t->job) == 0 ? XTC_OK : XTC_E_INVAL;
}

/* Processes one engine message for whichever TestJob it names. */
static void pump_one(int64_t timeout_ns) {
    void *msg = NULL;
    size_t sz = 0;
    if (xtc_recv(&msg, &sz, timeout_ns) != XTC_OK) return;
    uint8_t kind = sz ? ((uint8_t *)msg)[0] : 0;
    if (kind == ENGINE_PIECES) {
        /* pieces carry no job pointer: the driver uses one job per proc
         * when it needs text, see collect_proc. */
    } else if (kind == ENGINE_QUEUED || kind == ENGINE_STARTED || kind == ENGINE_DONE ||
               kind == ENGINE_REJECTED) {
        TestJob *t = (TestJob *)((EngineJobMsg *)msg)->job;
        if (kind == ENGINE_QUEUED && t->n_positions < 8)
            t->positions[t->n_positions++] = ((EngineQueuedMsg *)msg)->position;
        if (kind == ENGINE_STARTED) t->started = 1;
        if (kind == ENGINE_DONE) t->done = 1;
        if (kind == ENGINE_REJECTED) t->done = 2;
    }
    xtc_free(msg);
}

static void wait_done(TestJob **ts, int n, int64_t budget_ms) {
    int64_t end = xtc_clock_mono() + budget_ms * 1000000LL;
    for (;;) {
        int all = 1;
        for (int i = 0; i < n; i++) if (!ts[i]->done) all = 0;
        if (all || xtc_clock_mono() > end) return;
        pump_one(20LL * 1000000LL);
    }
}

static int cancel_by_id(const char *id) {
    EngineCancelMsg m;
    memset(&m, 0, sizeof(m));
    m.kind = ENGINE_CANCEL_BY_ID;
    m.reply_to = xtc_self();
    snprintf(m.public_id, sizeof(m.public_id), "%s", id);
    if (xtc_send(xtc_atomic_pid_load(&SH.pid), &m, sizeof(m)) != XTC_OK) return -1;
    for (int i = 0; i < 500; i++) {
        void *msg = NULL;
        size_t sz = 0;
        if (xtc_recv(&msg, &sz, 20LL * 1000000LL) != XTC_OK) continue;
        if (sz >= sizeof(EngineReplyMsg) && ((uint8_t *)msg)[0] == ENGINE_REPLY) {
            int ok = ((EngineReplyMsg *)msg)->ok;
            xtc_free(msg);
            return ok;
        }
        /* other traffic for jobs of this driver */
        uint8_t kind = ((uint8_t *)msg)[0];
        if (kind == ENGINE_DONE || kind == ENGINE_REJECTED || kind == ENGINE_STARTED || kind == ENGINE_QUEUED) {
            TestJob *t = (TestJob *)((EngineJobMsg *)msg)->job;
            if (kind == ENGINE_DONE) t->done = 1;
            if (kind == ENGINE_REJECTED) t->done = 2;
            if (kind == ENGINE_STARTED) t->started = 1;
        }
        xtc_free(msg);
    }
    return -1;
}

/* ENGINE_CANCEL naming t's job (no reply). */
static void cancel_job_msg(TestJob *t) {
    EngineCancelMsg m;
    memset(&m, 0, sizeof(m));
    m.kind = ENGINE_CANCEL;
    snprintf(m.public_id, sizeof(m.public_id), "%s", t->job.public_id);
    m.job = &t->job;
    (void)xtc_send(xtc_atomic_pid_load(&SH.pid), &m, sizeof(m));
}

/* ── Load or compute a device checkpoint (row 3-56 (b), no model) ─────── */

/* batch_core_kvio_pays on the shapes floki measured (RTX 3070 Ti, CUDA,
 * the server's default 512 rows a step). One prompt step measured, so no
 * slope: SmolLM2-1.7B's warm-up, 120 cold rows in 83 ms, then its
 * 740-position checkpoint, whose load (0.35 ms a position to read, 0.27
 * to write) costs 0.46 s and whose prompt computes in 0.15 s: computed
 * (bounds 0.17-0.51 s, a probe). Qwen2.5-7B's 4.5k prompt after one
 * 512-row step of 0.39 s: even the lower bound (3.46 s) is over its load
 * (0.77 s): loaded. With a line read, the line's estimate decides alone. */
static void kvio_pays_tests(void) {
    BatchCoreKvioCosts c;
    memset(&c, 0, sizeof(c));
    c.read_s = 0.00035;
    c.write_s = 0.00027;
    c.cap = 512;
    c.one_k = 120;
    c.one_t = 0.0832;
    double load, lo, hi;
    int r = batch_core_kvio_pays(&c, 3, 743, &load, &lo, &hi);
    TEST_ASSERT(r == -1 && lo < load && load < hi,
                "kv pays: after one cold 120-row step, a 740-position checkpoint the prompt"
                " computes faster than it loads: computed, as the probe");
    c.one_k = 512;
    c.one_t = 0.39;
    c.read_s = 0.00010;
    c.write_s = 0.00007;
    r = batch_core_kvio_pays(&c, 0, 4536, &load, &lo, &hi);
    TEST_ASSERT(r == 1 && lo > load,
                "kv pays: a 7B's 4.5k prompt after one 512-row step: even the lower bound"
                " exceeds the load: loaded");
    /* The bounds' order turns with the steps' rows against k: a prompt of
     * 60 rows after the 512-row step costs at most one step (0.39 s) and
     * at least 60 rows at its cost per row (0.046 s). */
    r = batch_core_kvio_pays(&c, 0, 60, &load, &lo, &hi);
    TEST_ASSERT(lo > 0.045 && lo < 0.047 && hi > 0.389 && hi < 0.391,
                "kv pays: below k rows, the bounds are rows t / k and one step's t");
    c.step_w = 0.025;
    c.row_r = 0.00012;
    c.read_s = 0.00035;
    c.write_s = 0.00027;
    r = batch_core_kvio_pays(&c, 3, 743, &load, &lo, &hi);
    TEST_ASSERT(r == 0 && lo == hi && lo < load, "kv pays: with the line read, it decides");
    c.read_s = 0;
    TEST_ASSERT(batch_core_kvio_pays(&c, 3, 743, &load, &lo, &hi) == 1,
                "kv pays: an unmeasured read loads, so it gets measured");
    /* Review w8-api8c-5 F5, floki's Vulkan: a 7B's 4.5k prompt after one
     * cold 121-row step of 0.1024 s, against a 0.93 s load. The lower
     * bound, 9 steps of 0.1024 s, sits just under the load and the upper
     * one is 3.84 s, so computing could lose 2.9 s and loading 0.01 s:
     * loaded. Computing whenever the bounds straddle the load computed it
     * there in 4.3 s against 1.0 s loaded. */
    memset(&c, 0, sizeof(c));
    c.read_s = 0.00012;
    c.write_s = 0.0000853;
    c.cap = 512;
    c.one_k = 121;
    c.one_t = 0.1024;
    r = batch_core_kvio_pays(&c, 3, 4536, &load, &lo, &hi);
    TEST_ASSERT(r == 1 && lo < load && load < hi,
                "kv pays: a 7B's 4.5k prompt after one cold 121-row step, its lower bound"
                " on the load: loaded, the smaller worst case");
}

/* ── Admission and cancellation (no model) ──────────────────────────────── */

static void queue_tests(void) {
    TestJob a, b, c, d;
    TestJob *all[4] = { &a, &b, &c, &d };

    /* Capacity 1, no queue: the second request is rejected 429. */
    SH.max_waiting = 0;
    tj_init(&a, ENGINE_JOB_EXCLUSIVE, "a", 40);
    tj_init(&b, ENGINE_JOB_EXCLUSIVE, "b", 1);
    admit(&a);
    for (int i = 0; i < 50 && !a.started; i++) pump_one(10LL * 1000000LL);
    admit(&b);
    wait_done(all, 2, 5000);
    TEST_ASSERT(a.done == 1, "first request runs");
    TEST_ASSERT(b.done == 2 && b.job.reject_status == 429, "busy + no queue -> 429");

    /* Queue of 2: FIFO order, positions reported, a third waiter is full. */
    SH.max_waiting = 2;
    tj_init(&a, ENGINE_JOB_EXCLUSIVE, "a", 30);
    tj_init(&b, ENGINE_JOB_EXCLUSIVE, "b", 1);
    tj_init(&c, ENGINE_JOB_EXCLUSIVE, "c", 1);
    tj_init(&d, ENGINE_JOB_EXCLUSIVE, "d", 1);
    admit(&a);
    for (int i = 0; i < 50 && !a.started; i++) pump_one(10LL * 1000000LL);
    admit(&b);
    admit(&c);
    admit(&d);
    wait_done(all, 4, 5000);
    TEST_ASSERT(a.done == 1 && b.done == 1 && c.done == 1, "queued requests all run");
    TEST_ASSERT(d.done == 2 && d.job.reject_status == 429 &&
                strstr(d.job.reject_why, "full") != NULL, "a full queue rejects with 429");
    TEST_ASSERT(b.n_positions >= 1 && b.positions[0] == 1, "first waiter told position 1");
    TEST_ASSERT(c.n_positions >= 1 && c.positions[0] == 2, "second waiter told position 2");

    /* Cancel by id: a queued request leaves at once; a running one stops. */
    tj_init(&a, ENGINE_JOB_EXCLUSIVE, "run-1", 400);
    tj_init(&b, ENGINE_JOB_EXCLUSIVE, "wait-1", 1);
    admit(&a);
    for (int i = 0; i < 50 && !a.started; i++) pump_one(10LL * 1000000LL);
    admit(&b);
    pump_one(20LL * 1000000LL);
    TEST_ASSERT_EQ(cancel_by_id("wait-1"), 1, "queued request matched by id");
    TEST_ASSERT_EQ(cancel_by_id("nope"), 0, "unknown id -> not matched");
    TEST_ASSERT_EQ(cancel_by_id("run-1"), 1, "running request matched by id");
    wait_done(all, 2, 5000);
    TEST_ASSERT(b.done == 1 && b.job.stats.finish_reason == GEN_FINISH_CANCELLED,
                "cancelled waiter is handed back as cancelled");
    TEST_ASSERT(a.done == 1 && a.job.stats.finish_reason == GEN_FINISH_CANCELLED &&
                a.job.stats.completion_tokens < 400, "running request stopped early");
    TEST_ASSERT_EQ(cancel_by_id("run-1"), 0, "finished id no longer matches");

    /* Cancel by job: three jobs share an id, one running and two queued.
     * A cancel naming a queued one takes it out at once; one naming the
     * running one stops it and leaves the other queued one alone. */
    tj_init(&a, ENGINE_JOB_EXCLUSIVE, "twin", 400);
    tj_init(&b, ENGINE_JOB_EXCLUSIVE, "twin", 3);
    tj_init(&c, ENGINE_JOB_EXCLUSIVE, "twin", 3);
    admit(&a);
    for (int i = 0; i < 50 && !a.started; i++) pump_one(10LL * 1000000LL);
    admit(&b);
    admit(&c);
    pump_one(20LL * 1000000LL);
    cancel_job_msg(&c);
    wait_done(&all[2], 1, 2000);
    TEST_ASSERT(c.done == 1 && c.job.stats.finish_reason == GEN_FINISH_CANCELLED && !a.done,
                "the queued job a cancel names leaves the queue while its twin runs");
    cancel_job_msg(&a);
    wait_done(all, 2, 5000);
    TEST_ASSERT(a.done == 1 && a.job.stats.finish_reason == GEN_FINISH_CANCELLED &&
                a.job.stats.completion_tokens < 400, "the running job a cancel names stops early");
    TEST_ASSERT(b.done == 1 && b.job.stats.finish_reason == GEN_FINISH_LENGTH &&
                b.job.stats.completion_tokens == 3, "its queued twin, not named, runs to the end");

    /* Queue timeout (1 s). */
    SH.queue_timeout_s = 1;
    tj_init(&a, ENGINE_JOB_EXCLUSIVE, "long", 1000);
    tj_init(&b, ENGINE_JOB_EXCLUSIVE, "late", 1);
    admit(&a);
    for (int i = 0; i < 50 && !a.started; i++) pump_one(10LL * 1000000LL);
    admit(&b);
    wait_done(&all[1], 1, 4000);
    TEST_ASSERT(b.done == 2 && b.job.reject_status == 429 &&
                strstr(b.job.reject_why, "Timed out") != NULL, "queue timeout -> 429");
    cancel_by_id("long");
    wait_done(all, 1, 5000);
    SH.queue_timeout_s = 120;
    TEST_ASSERT(atomic_load(&SH.in_use) == 0 && atomic_load(&SH.waiting) == 0, "engine idle afterwards");
}

/* ENGINE_JOB_ENCODER (ROADMAP 3.21): encoder jobs queued behind a running
 * job start together when it finishes, in one run_exclusive call that sees
 * them all (head and riders), and each gets its own STARTED and DONE; an
 * exclusive job behind them waits for the group, and an encoder job behind
 * that exclusive one starts a group of its own. */
static void encoder_group_test(void) {
    TestJob a, e[4], x, f;
    TestJob *all[7] = { &a, &e[0], &e[1], &e[2], &e[3], &x, &f };
    SH.max_waiting = 8;
    g_enc_calls = g_enc_seen = 0;
    tj_init(&a, ENGINE_JOB_EXCLUSIVE, "long", 30);
    admit(&a);
    for (int i = 0; i < 50 && !a.started; i++) pump_one(10LL * 1000000LL);
    char id[8];
    for (int i = 0; i < 4; i++) {
        snprintf(id, sizeof(id), "e%d", i);
        tj_init(&e[i], ENGINE_JOB_ENCODER, id, 0);
        admit(&e[i]);
    }
    tj_init(&x, ENGINE_JOB_EXCLUSIVE, "x", 1);
    admit(&x);
    tj_init(&f, ENGINE_JOB_ENCODER, "f", 0);
    admit(&f);
    wait_done(all, 7, 5000);
    int done = 1, started = 1;
    for (int i = 0; i < 7; i++) { done &= all[i]->done == 1; started &= all[i]->started; }
    TEST_ASSERT(done && started, "encoder group: every job STARTED and DONE");
    TEST_ASSERT_EQ(g_enc_calls, 2,
                   "encoder group: the four queued together ran in one call, f alone");
    TEST_ASSERT_EQ(g_enc_seen, 5, "encoder group: the calls saw every encoder job once");
    TEST_ASSERT(atomic_load(&SH.in_use) == 0 && atomic_load(&SH.waiting) == 0,
                "encoder group: engine idle afterwards");
}

/* --max-queued-tokens (ROADMAP 3.6): a request whose prompt would join a
 * prompt backlog at the cap is refused 503 with a Retry-After of 1 s
 * before any prompt has run (no rate measured yet) and a message that
 * names the numbers; the backlog shrinks as jobs finish, so a request after
 * them is served; requests without prompt_tokens are never counted. After
 * one job ran, Retry-After comes from the measured rate and stays within
 * 1..60 s. */
static void backlog_tests(void) {
    TestJob a, b, c;
    TestJob *all[3] = { &a, &b, &c };
    SH.max_waiting = 2;
    SH.max_queued_tokens = 100;
    /* a (60 tokens) runs, b (60) queues: 120 queued; c is refused. */
    tj_init(&a, ENGINE_JOB_EXCLUSIVE, "q-a", 30);
    tj_init(&b, ENGINE_JOB_EXCLUSIVE, "q-b", 1);
    tj_init(&c, ENGINE_JOB_EXCLUSIVE, "q-c", 1);
    a.job.prompt_tokens = b.job.prompt_tokens = c.job.prompt_tokens = 60;
    admit(&a);
    for (int i = 0; i < 50 && !a.started; i++) pump_one(10LL * 1000000LL);
    admit(&b);
    /* The engine publishes b's join on its own fiber: wait for it (a runs
     * 30 pieces of 2 ms, so it is still running), not one fixed pump. */
    for (int i = 0; i < 50 && atomic_load(&SH.queued_tokens) < 120 && !a.done; i++)
        pump_one(2LL * 1000000LL);
    TEST_ASSERT_EQ(atomic_load(&SH.queued_tokens), 120, "two requests' prompts in the backlog");
    admit(&c);
    wait_done(all, 3, 5000);
    TEST_ASSERT(a.done == 1 && b.done == 1, "the requests within the backlog run");
    TEST_ASSERT(c.done == 2 && c.job.reject_status == 503 && c.job.retry_after_s == 1 &&
                strstr(c.job.reject_why, "120 queued prompt tokens") &&
                strstr(c.job.reject_why, "--max-queued-tokens 100"),
                "a full backlog: 503, Retry-After 1 s before a rate, the numbers named");
    TEST_ASSERT_EQ(atomic_load(&SH.queued_tokens), 0, "the backlog empties as jobs finish");
    /* With a rate measured, a refusal's Retry-After is within 1..60 s. */
    tj_init(&a, ENGINE_JOB_EXCLUSIVE, "q-a2", 30);
    tj_init(&b, ENGINE_JOB_EXCLUSIVE, "q-b2", 1);
    tj_init(&c, ENGINE_JOB_EXCLUSIVE, "q-c2", 1);
    a.job.prompt_tokens = 10000000;
    c.job.prompt_tokens = 1;
    admit(&a);
    for (int i = 0; i < 50 && !a.started; i++) pump_one(10LL * 1000000LL);
    admit(&b);   /* no prompt_tokens: never counted or refused */
    admit(&c);
    wait_done(all, 3, 5000);
    TEST_ASSERT(a.done == 1 && b.done == 1, "a request without prompt_tokens is not refused");
    /* 10M queued tokens over the rate the first round measured (the fake
     * runner finishes 120 tokens of prompt in about 0.1 s) is hours: the
     * rate was measured (not the 1 s fallback), and the 60 s cap holds. */
    TEST_ASSERT(c.done == 2 && c.job.retry_after_s == 60,
                "Retry-After from the measured rate, capped at 60 s");
    printf("    backlog refusal: %s (Retry-After %d)\n", c.job.reject_why, c.job.retry_after_s);
    SH.max_queued_tokens = 0;
    TEST_ASSERT(atomic_load(&SH.in_use) == 0 && atomic_load(&SH.waiting) == 0 &&
                atomic_load(&SH.queued_tokens) == 0, "engine idle afterwards");
}

/* A request proc that dies while its job runs: the engine cancels and frees
 * the job (free_fn) without anyone to hand it back to. */
static atomic_int g_freed;
static void free_counting(EngineJob *job) { (void)job; atomic_fetch_add(&g_freed, 1); }
static TestJob g_orphan;

static void dying_request(void *arg) {
    (void)arg;
    tj_init(&g_orphan, ENGINE_JOB_EXCLUSIVE, "orphan", 1000);
    g_orphan.job.free_fn = free_counting;
    admit(&g_orphan);
    xtc_proc_sleep(30LL * 1000000LL);   /* job is running; now exit without waiting */
}

static void orphan_test(void) {
    xtc_pid_t pid;
    uint64_t ref;
    atomic_store(&g_freed, 0);
    TEST_ASSERT(xtc_proc_spawn_monitor(xtc_app_loop(APP), dying_request, NULL, NULL, &pid, &ref) == XTC_OK,
                "spawn a request that will die");
    for (int i = 0; i < 300 && atomic_load(&g_freed) == 0; i++) pump_one(10LL * 1000000LL);
    TEST_ASSERT_EQ(atomic_load(&g_freed), 1, "engine freed the dead request's job");
    TEST_ASSERT(atomic_load(&SH.in_use) == 0, "its unit came back");
}

/* Eight jobs of one request (the choices of an n = 8 request) finish while
 * its mailbox (cap 4) is full, so every hand-back waits for ROOM. Then the
 * request reads one message at a time. Each job holds at most one
 * notification, so the engine gets about two ROOM messages per job; review
 * F3 (2026-11-18): a ROOM reset every job of the requester, each failed
 * resend asked again, and 8 jobs drew 50-60. */
#define N_ROOM_JOBS 8
static TestJob g_room_job[N_ROOM_JOBS];
static atomic_int g_room_done;
static uint64_t g_room_recv0;

static uint64_t engine_recv_total(void) {
    xtc_mailbox_stats_t st = XTC_MAILBOX_STATS_INIT;
    (void)xtc_proc_mailbox_stats(xtc_atomic_pid_load(&SH.pid), &st);
    return st.recv_total;
}

static void full_mailbox_request(void *arg) {
    (void)arg;
    for (int i = 0; i < N_ROOM_JOBS; i++) {
        tj_init(&g_room_job[i], ENGINE_JOB_EXCLUSIVE, "choices", 2);
        admit(&g_room_job[i]);
    }
    /* Not reading until every job is finishing: QUEUED fills the mailbox. */
    int i = 0;
    do xtc_proc_sleep(5LL * 1000000LL);
    while (++i < 500 && (atomic_load(&SH.in_use) || atomic_load(&SH.waiting)));
    g_room_recv0 = engine_recv_total();
    while (atomic_load(&g_room_done) < N_ROOM_JOBS) {
        void *msg = NULL;
        size_t sz = 0;
        if (xtc_recv(&msg, &sz, 2000LL * 1000000LL) != XTC_OK) break;
        uint8_t kind = sz ? ((uint8_t *)msg)[0] : 0;
        if (kind == ENGINE_DONE || kind == ENGINE_REJECTED) atomic_fetch_add(&g_room_done, 1);
        xtc_free(msg);
        xtc_proc_sleep(1000000LL);   /* the engine handles its ROOMs */
    }
}

static void full_mailbox_test(void) {
    xtc_proc_opts_t po = XTC_PROC_OPTS_INIT;
    po.mailbox_cap = 4;
    xtc_pid_t pid;
    uint64_t ref;
    int saved_waiting = SH.max_waiting;
    SH.max_waiting = N_ROOM_JOBS;
    atomic_store(&g_room_done, 0);
    TEST_ASSERT(xtc_proc_spawn_monitor(xtc_app_loop(APP), full_mailbox_request, NULL, &po, &pid, &ref) == XTC_OK,
                "spawn a request with a 4-message mailbox");
    for (int i = 0; i < 1000; i++) {
        void *msg = NULL;
        size_t sz = 0;
        if (xtc_recv(&msg, &sz, 10LL * 1000000LL) != XTC_OK) continue;
        xtc_down_info_t di = XTC_DOWN_INFO_INIT;
        int down = xtc_down_info(msg, sz, &di) == XTC_OK && xtc_pid_eq(di.pid, pid);
        xtc_free(msg);
        if (down) break;
    }
    xtc_proc_sleep(50LL * 1000000LL);   /* ROOMs still outstanding fire on its exit */
    /* The rest of the engine's mail since: one DOWN per job's monitor. */
    uint64_t rooms = engine_recv_total() - g_room_recv0 - N_ROOM_JOBS;
    SH.max_waiting = saved_waiting;
    printf("  %d jobs to a full 4-message mailbox: %llu ROOM messages\n", N_ROOM_JOBS,
           (unsigned long long)rooms);
    TEST_ASSERT_EQ(atomic_load(&g_room_done), N_ROOM_JOBS, "every job handed back");
    TEST_ASSERT(rooms <= 3 * N_ROOM_JOBS, "at most a few ROOM messages per job");
    TEST_ASSERT(atomic_load(&SH.in_use) == 0 && atomic_load(&SH.waiting) == 0, "engine idle afterwards");
}

/* ENGINE_MEM_PRESSURE (what libxtc's PSI listener sends): the engine drops
 * its prompt-snapshot store, and only while the device is idle. */
static PromptStore g_ps;

static void pressure_test(void) {
    static Config cfg;
    static RunState rs;
    static float k[2 * 2 * 8 * 4], v[2 * 2 * 8 * 4];
    static PrefixCache pc;
    memset(&cfg, 0, sizeof(cfg));
    cfg.n_layers = 2; cfg.n_heads = 2; cfg.n_kv_heads = 2; cfg.dim = 8;
    memset(&rs, 0, sizeof(rs));
    rs.key_cache = k; rs.value_cache = v; rs.max_seq_len = 8;
    prefix_cache_init(&pc, 8);
    for (int p = 0; p < 4; p++) prefix_cache_set(&pc, p, 10 + p);
    prompt_store_save(&g_ps, &cfg, &rs, &pc);
    TEST_ASSERT_EQ(g_ps.n, 1, "a snapshot is stored");

    /* Busy device: the drop waits for the job to finish. */
    TestJob t;
    tj_init(&t, ENGINE_JOB_EXCLUSIVE, "busy", 30);
    admit(&t);
    for (int i = 0; i < 50 && !t.started; i++) pump_one(5LL * 1000000LL);
    uint8_t m = ENGINE_MEM_PRESSURE;
    TEST_ASSERT(xtc_send(xtc_atomic_pid_load(&SH.pid), &m, 1) == XTC_OK, "send pressure");
    pump_one(5LL * 1000000LL);
    /* 30 pieces x 2 ms: still running 5 ms after the message. */
    TEST_ASSERT(!t.done && g_ps.n == 1, "not dropped while the device runs a job");
    TestJob *ts[1] = { &t };
    wait_done(ts, 1, 5000);
    for (int i = 0; i < 50 && g_ps.n > 0; i++) pump_one(5LL * 1000000LL);
    TEST_ASSERT_EQ(g_ps.n, 0, "dropped once the device is idle");
    TEST_ASSERT_EQ(atomic_load(&SH.pressure_drops), 1, "counted once");
    prefix_cache_free(&pc);
}

/* ── Batched equivalence (needs a model) ────────────────────────────────── */

#define N_REQ 4
#define MAX_TOK 20
static LoadedModel M;
static Tokenizer T;
static ThreadPool *TP;
static int have_model;
static const char *PROMPTS[N_REQ] = {
    "What is the capital of France?",
    "Write one sentence about the sea.",
    "List three colours.",
    "Explain gravity to a child in one sentence.",
};

typedef struct { char text[4096]; size_t len; int pieces; int stop_after; } Out;

static int collect(const char *piece, void *ud) {
    Out *o = (Out *)ud;
    size_t n = strlen(piece);
    if (o->len + n < sizeof(o->text)) { memcpy(o->text + o->len, piece, n + 1); o->len += n; }
    o->pieces++;
    return 0;
}

static void params(GenerationParams *gp, int i, float temp) {
    gen_params_default(gp);
    gp->max_tokens = MAX_TOK;
    gp->sampler.temperature = temp;
    gp->seed = 100 + i;
}

static void sequential(float temp, Out *out) {
    for (int i = 0; i < N_REQ; i++) {
        GenerationParams gp;
        params(&gp, i, temp);
        memset(&out[i], 0, sizeof(out[i]));
        M.state->current_pos = 0;
        generate_ex(&M.config, &M.weights, M.state, &M.moe_config, &T, TP, PROMPTS[i], &gp,
                    collect, &out[i]);
    }
}

/* The most KV positions the engine had published (EngineShared.kv_committed,
 * what /load and /metrics show) when a request's pieces came: mid-run. A
 * plain variable: the request procs that write it and the driver that
 * reads it are procs of the app's one loop thread, which runs one at a time. */
static long long g_kv_seen;

/* One batched request per proc, so pieces map to their job. */
typedef struct {
    int i; float temp; int use_cache; int cancel_after;
    TestJob t; Out out; atomic_int finished;
} BatchReq;

static void batch_request(void *arg) {
    BatchReq *r = (BatchReq *)arg;
    char id[16];
    snprintf(id, sizeof(id), "b%d", r->i);
    tj_init(&r->t, ENGINE_JOB_BATCHED, id, 0);
    params(&r->t.job.gp, r->i, r->temp);
    r->t.job.prompt = PROMPTS[r->i];
    r->t.job.use_cache = r->use_cache;
    admit(&r->t);
    int sent_cancel = 0;
    while (!r->t.done) {
        void *msg = NULL;
        size_t sz = 0;
        /* The engine always answers; a queued request may wait a long time. */
        if (xtc_recv(&msg, &sz, -1) != XTC_OK) break;
        uint8_t kind = ((uint8_t *)msg)[0];
        if (kind == ENGINE_PIECES) {
            const char *p = (const char *)msg + 1, *end = (const char *)msg + sz;
            while (p < end) { collect(p, &r->out); p += strlen(p) + 1; }
            const long long kv = atomic_load(&SH.kv_committed);
            if (kv > g_kv_seen) g_kv_seen = kv;
            if (r->cancel_after && r->out.pieces >= r->cancel_after && !sent_cancel) {
                EngineCancelMsg m;
                memset(&m, 0, sizeof(m));
                m.kind = ENGINE_CANCEL;
                snprintf(m.public_id, sizeof(m.public_id), "%s", id);
                xtc_send(xtc_atomic_pid_load(&SH.pid), &m, sizeof(m));
                sent_cancel = 1;
            }
        } else if (kind == ENGINE_DONE) r->t.done = 1;
        else if (kind == ENGINE_REJECTED) r->t.done = 2;
        xtc_free(msg);
    }
    atomic_store(&r->finished, 1);
}

/* Waits for n request procs to finish. The bound is far above a loaded
 * sanitizer run (a busy 12-thread laptop under clang ASan took over 60 s for
 * one batch); past it the requests are reported and the test exits, because
 * the procs still waiting would keep xtc_app_run from ever returning. */
#define REQ_WAIT_NS (15LL * 60 * 1000000000LL)
static void wait_requests(BatchReq *req, int n, const char *what) {
    int64_t end = xtc_clock_mono() + REQ_WAIT_NS;
    for (;;) {
        int left = 0;
        for (int i = 0; i < n; i++) if (!atomic_load(&req[i].finished)) left++;
        if (!left) return;
        if (xtc_clock_mono() > end) {
            printf("  FAIL: %s: %d of %d requests unfinished after %lld s\n", what, left, n,
                   REQ_WAIT_NS / 1000000000LL);
            fflush(stdout);
            _exit(1);
        }
        xtc_proc_sleep(10LL * 1000000LL);
    }
}

static void run_batched(BatchReq *req, float temp, int use_cache, int cancel_req, int cancel_after) {
    for (int i = 0; i < N_REQ; i++) {
        memset(&req[i], 0, sizeof(req[i]));
        req[i].i = i; req[i].temp = temp; req[i].use_cache = use_cache;
        if (i == cancel_req) req[i].cancel_after = cancel_after;
        xtc_pid_t pid;
        xtc_proc_spawn(xtc_app_loop(APP), batch_request, &req[i], NULL, &pid);
    }
    wait_requests(req, N_REQ, "batched requests");
}

static int same(const Out *seq, const BatchReq *par, const char *what) {
    int ok = 1;
    for (int i = 0; i < N_REQ; i++)
        if (strcmp(seq[i].text, par[i].out.text) != 0) {
            printf("  %s: request %d differs\n    seq: %s\n    par: %s\n", what, i, seq[i].text, par[i].out.text);
            ok = 0;
        }
    return ok;
}

static void batched_tests(void) {
    static Out seq[N_REQ];
    static BatchReq par[N_REQ];
    g_kv_seen = 0;
    for (int t = 0; t < 2; t++) {
        float temp = t == 0 ? 0.0f : 0.8f;
        sequential(temp, seq);
        run_batched(par, temp, 0, -1, 0);
        TEST_ASSERT(same(seq, par, temp == 0.0f ? "greedy" : "seeded"),
                    temp == 0.0f ? "greedy: batched text == sequential text"
                                 : "seeded sampling: batched text == sequential text");
        int stats_ok = 1;
        for (int i = 0; i < N_REQ; i++)
            if (par[i].t.job.stats.completion_tokens <= 0 || par[i].t.job.stats.prompt_tokens <= 0) stats_ok = 0;
        TEST_ASSERT(stats_ok, "every request reports prompt/completion token counts");
    }
    /* Row 3-175: a device runs whenever jobs do, and the count was published
     * only while none ran, so it read 0 for as long as the engine was busy. */
    printf("  KV positions published while requests ran: at most %lld (budget %lld)\n", g_kv_seen,
           batch_core_kv_budget(SH.core));
    TEST_ASSERT(g_kv_seen > 0 && (batch_core_kv_block(SH.core) == 0 ||
                                  g_kv_seen <= batch_core_kv_budget(SH.core)),
                "the engine publishes the KV positions held while requests run");
    run_batched(par, 0.0f, 1, -1, 0);
    run_batched(par, 0.0f, 1, -1, 0);
    int cached = 0;
    for (int i = 0; i < N_REQ; i++) cached += par[i].t.job.stats.cached_tokens > 0;
    sequential(0.0f, seq);
    TEST_ASSERT(same(seq, par, "cached"), "with prefix cache: text unchanged");
    TEST_ASSERT(cached == N_REQ, "repeated prompts reuse their slot's cached prefix");

    run_batched(par, 0.0f, 0, 1, 3);
    TEST_ASSERT(par[1].t.job.stats.finish_reason == GEN_FINISH_CANCELLED && par[1].out.pieces < MAX_TOK,
                "a cancel stops its request early");
    TEST_ASSERT(strcmp(par[0].out.text, seq[0].text) == 0 && strcmp(par[2].out.text, seq[2].text) == 0,
                "other requests unaffected by the cancel");
}

/* ── Driver ─────────────────────────────────────────────────────────────── */

static int g_phase_rc;

/* ── Layer pipeline (needs a model) ─────────────────────────────────────── */

#define N_PIPE 8
#define PIPE_TOK 24
static char g_pipe_text[3][N_PIPE][4096];
static int g_pipe_run;              /* 0: one group, 1: the pipeline, 2: data mode */
static int g_pipe_n = N_PIPE;       /* requests pipeline_tests sends */
static int g_pipe_gap_ms;           /* > 0: request i arrives i x this late */

static void pipe_request(void *arg) {
    BatchReq *r = (BatchReq *)arg;
    char id[16];
    snprintf(id, sizeof(id), "p%d", r->i);
    tj_init(&r->t, ENGINE_JOB_BATCHED, id, 0);
    params(&r->t.job.gp, r->i, 0.0f);
    r->t.job.gp.max_tokens = PIPE_TOK;
    r->t.job.prompt = PROMPTS[r->i % N_REQ];
    if (g_pipe_gap_ms) xtc_proc_sleep((int64_t)r->i * g_pipe_gap_ms * 1000000LL);
    admit(&r->t);
    while (!r->t.done) {
        void *msg = NULL;
        size_t sz = 0;
        if (xtc_recv(&msg, &sz, -1) != XTC_OK) break;
        uint8_t kind = ((uint8_t *)msg)[0];
        if (kind == ENGINE_PIECES) {
            const char *p = (const char *)msg + 1, *end = (const char *)msg + sz;
            while (p < end) { collect(p, &r->out); p += strlen(p) + 1; }
        } else if (kind == ENGINE_DONE) r->t.done = 1;
        else if (kind == ENGINE_REJECTED) r->t.done = 2;
        xtc_free(msg);
    }
    atomic_store(&r->finished, 1);
}

static void pipeline_tests(void) {
    static BatchReq req[N_PIPE];
    for (int i = 0; i < g_pipe_n; i++) {
        memset(&req[i], 0, sizeof(req[i]));
        req[i].i = i;
        xtc_proc_spawn(xtc_app_loop(APP), pipe_request, &req[i], NULL, NULL);
    }
    wait_requests(req, g_pipe_n, "pipeline requests");
    int done = 1;
    for (int i = 0; i < g_pipe_n; i++) {
        done &= req[i].t.done == 1 && req[i].out.pieces > 0;
        snprintf(g_pipe_text[g_pipe_run][i], sizeof(g_pipe_text[0][0]), "%s", req[i].out.text);
    }
    TEST_ASSERT(done, g_pipe_run == 2 ? "data mode: 8 concurrent requests finish"
                      : g_pipe_run ? "pipeline: 8 concurrent requests finish" : "one group: 8 concurrent requests finish");
}

static void lost_tests(void);
static void prefill_tests(void);

static void driver(void *arg) {
    (void)arg;
    for (int i = 0; i < 200 && xtc_pid_is_none(xtc_atomic_pid_load(&SH.pid)); i++)
        xtc_proc_sleep(5LL * 1000000LL);
    if (g_phase_rc == 0) {
        RUN_TEST(queue_tests);
        RUN_TEST(encoder_group_test);
        RUN_TEST(backlog_tests);
        RUN_TEST(orphan_test);
        RUN_TEST(full_mailbox_test);
        RUN_TEST(pressure_test);
        RUN_TEST(kvio_pays_tests);
    } else if (g_phase_rc == 1) {
        RUN_TEST(batched_tests);
    } else if (g_phase_rc == 3) {
        RUN_TEST(lost_tests);
    } else if (g_phase_rc == 4) {
        RUN_TEST(prefill_tests);
    } else {
        RUN_TEST(pipeline_tests);
    }
    xtc_app_stop(APP);
}

static int g_run_loop;   /* run_app gives SH the app's loop (the GPU fence path) */

static void run_app(void) {
    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    ao.no_tuning_check = 1;
    xtc_child_spec_t kids[2] = { XTC_CHILD_SPEC_INIT, XTC_CHILD_SPEC_INIT };
    kids[0].name = "engine"; kids[0].fn = engine_main; kids[0].arg = &SH;
    kids[0].policy = XTC_RESTART_TEMPORARY; kids[0].mailbox_cap = 65536;
    kids[1].name = "driver"; kids[1].fn = driver; kids[1].arg = NULL;
    kids[1].policy = XTC_RESTART_TEMPORARY;
    TEST_ASSERT(xtc_app_create(&ao, &APP) == XTC_OK, "app");
    TEST_ASSERT(xtc_app_start(APP, kids, 2) == XTC_OK, "start");
    for (int d = 0; d < ENGINE_MAX_DEVICES; d++)
        if (SH.device[d]) device_worker_set_loop(SH.device[d], xtc_app_loop(APP));
    SH.loop = g_run_loop ? xtc_app_loop(APP) : NULL;
    xtc_app_run(APP);
    SH.loop = NULL;
    for (int d = 0; d < ENGINE_MAX_DEVICES; d++)
        if (SH.device[d]) device_worker_set_loop(SH.device[d], NULL);
    xtc_app_destroy(APP);
    APP = NULL;
}

/* ── Reset with a stage in flight (the engine restart's batch_core_reset) ── */

/* The CPU backend with a fence: begin runs the step, then returns the read
 * end of a pipe that is already readable, as a GPU's sync_file once the
 * step is done. The caller owns and closes it. */
static DvBackendOps g_fenced_ops;

static int fenced_begin(DvPart *p, const DvStep *s, int *fence_fd) {
    if (dv_backend_cpu()->begin(p, s, fence_fd) != 0) return -1;
    int fds[2];
    if (pipe(fds) != 0) return 0;       /* no fence: the step is done anyway */
    char one = 1;
    if (write(fds[1], &one, 1) != 1) { close(fds[0]); close(fds[1]); return 0; }
    close(fds[1]);
    *fence_fd = fds[0];
    return 0;
}

/* Runs every group's next device job in turn, as the engine's kick_device
 * does, closing each fence at once. Stops when nothing has work, or right
 * after group stop_g left a fenced stage in flight (returns 1 then). */
/* The engine's part of a disk KV read (start_fetches, fetch_main and
 * drain_loaded), inline: each job the core sent out for its checkpoint is
 * read and added back. Returns how many. */
static int pump_fetches(BatchCore *bc) {
    int n = 0;
    for (BatchCoreJob *j = batch_core_take_fetch(bc), *nx; j; j = nx, n++) {
        nx = j->next;
        batch_core_fetch(j->fetch);
        batch_core_readd(bc, j, j->fetch);
    }
    return n;
}

static int drive(BatchCore *bc, int stop_g, int max_rounds) {
    for (int round = 0; round < max_rounds; round++) {
        int ran = 0;
        for (int g = 0; g < batch_core_groups(bc); g++) {
            int collect = 0, d = batch_core_next(bc, g, &collect);
            if (d < 0) continue;
            ran = 1;
            DvFence f;
            if (batch_core_run(bc, g, d, 1, &f)) {
                close(f.fd);
                if (g == stop_g) return 1;
            }
        }
        if (!pump_fetches(bc) && !ran) return 0;
    }
    return 0;
}

static void core_job(BatchCoreJob *j, GenerationParams *gp, atomic_int *ab, int i) {
    memset(j, 0, sizeof(*j));
    params(gp, i, 0.0f);
    atomic_store(ab, 0);
    j->prompt = PROMPTS[i % N_REQ];
    j->gp = gp;
    j->abort = ab;
}

/* 2026-11-16 (review F1, reproduced on floki's RTX): an engine restart
 * while group 1's GPU stage was in flight left that part's holder set to
 * group 1 after batch_core_reset. The next request (group 0, alone) then
 * waited for the part forever: batch_core_next said no work, nothing ran,
 * and the server never answered again. Two parts as the pipeline has
 * them (part 1 fenced, on device 1), two requests (one per group), a
 * reset with group 1's stage on part 1 in flight, then one new request
 * must finish. */
static void reset_in_flight_test(DvPart *part[2], PrefixCache *pc) {
    g_fenced_ops = *dv_backend_cpu();
    g_fenced_ops.begin = fenced_begin;
    const DvBackendOps *ops[2] = { dv_backend_cpu(), &g_fenced_ops };
    static const int device[2] = { 0, 1 };
    prefix_cache_init(pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = N_PIPE; o.max_batch_rows = N_PIPE * 8; o.ops = ops; o.part = part; o.n_parts = 2;
    o.device = device; o.groups = 2;
    BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, pc, NULL, &M.moe_config, &T, TP, &o);
    TEST_ASSERT(bc != NULL, "reset: a pipeline core with a fenced last part");
    if (!bc) { prefix_cache_free(pc); return; }
    static BatchCoreJob job[3];
    static GenerationParams gp[3];
    static atomic_int ab[3];
    for (int i = 0; i < 2; i++) {
        core_job(&job[i], &gp[i], &ab[i], i);
        batch_core_add(bc, &job[i]);
    }
    TEST_ASSERT(drive(bc, 1, 400), "reset: group 1's stage on the fenced part is in flight");
    batch_core_reset(bc);   /* what finish_recovery does after a restart */
    core_job(&job[2], &gp[2], &ab[2], 2);
    batch_core_add(bc, &job[2]);
    (void)drive(bc, -1, 400);
    BatchCoreJob *done = batch_core_take_done(bc);
    TEST_ASSERT(done == &job[2] && job[2].out_pieces > 0,
                "reset: a request after the reset is served (no part left held)");
    for (int i = 0; i < 3; i++) free(job[i].out);
    batch_core_destroy(bc);
    prefix_cache_free(pc);
}

/* A last part's failed prompt chunk (row 5-159, 2026-12-06): a step
 * whose rows want no logits ends NULL whether it ran or not, and only
 * step_failed tells them apart. On arnold's UHD 630 i915 cancelled such a
 * chunk past its 20 s request timeout and the server answered 200 with
 * text from KV the chunk never wrote. A prompt longer than the step's 8
 * rows, the last part's first end failing: the job must end in error, and
 * the same prompt again must reuse none of it from the prefix cache. */
/* A prompt's last row on device parts (row 5-147): a device runs a
 * prompt's last row in its chunk's kernel (cu_model.c stage_meta), so the
 * engine never gives it a step of its own. A part that records each
 * step's first position and rows; one job alone, its prompt P tokens long
 * (taken from a first run), in steps of P - 1 rows: the prompt must not
 * end in a one-row step (P - 2 rows, then 2), and the text is the same. */
#define CUT_STEPS 64
static DvBackendOps g_cut_ops;
static atomic_int g_cut_n;
static int g_cut_pos[CUT_STEPS], g_cut_rows[CUT_STEPS];

static int cut_begin(DvPart *p, const DvStep *s, int *fence_fd) {
    int k = atomic_fetch_add(&g_cut_n, 1);
    if (k < CUT_STEPS) {
        g_cut_pos[k] = s->pos[0];
        g_cut_rows[k] = s->n;
    }
    return dv_backend_cpu()->begin(p, s, fence_fd);
}

/* Runs PROMPTS[0] alone on a two-part core of `rows`-row steps; its
 * pieces (NUL-separated) into out (cap bytes, *len of them), the prompt's
 * tokens returned (0: no run). */
static int cut_run(DvPart *part[2], PrefixCache *pc, int rows, char *out, size_t cap, size_t *len) {
    g_cut_ops = *dv_backend_cpu();
    g_cut_ops.begin = cut_begin;
    const DvBackendOps *ops[2] = { dv_backend_cpu(), &g_cut_ops };
    static const int device[2] = { 0, 1 };
    prefix_cache_init(pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = 1; o.max_batch_rows = rows; o.ops = ops; o.part = part; o.n_parts = 2;
    o.device = device; o.groups = 1;
    BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, pc, NULL, &M.moe_config, &T,
                                      TP, &o);
    TEST_ASSERT(bc != NULL, "last row: a two-part core");
    if (!bc) { prefix_cache_free(pc); return 0; }
    static BatchCoreJob job;
    static GenerationParams gp;
    static GenerationStats st;
    static atomic_int ab;
    core_job(&job, &gp, &ab, 0);
    memset(&st, 0, sizeof(st));
    gp.stats = &st;
    gp.max_tokens = 4;
    atomic_store(&g_cut_n, 0);
    batch_core_add(bc, &job);
    (void)drive(bc, -1, 400);
    TEST_ASSERT(batch_core_take_done(bc) == &job, "last row: the job finished");
    *len = job.out && job.out_len <= cap ? job.out_len : 0;
    if (*len) memcpy(out, job.out, *len);
    free(job.out);
    batch_core_destroy(bc);
    prefix_cache_free(pc);
    return st.prompt_tokens;
}

/* Greedy ids from the last part (row 5-193): a CPU part whose end_ids
 * returns, for each wanted row whose want was 2, the argmax of the logits
 * end returned (what a GPU module computes on the device), so a greedy
 * request's text is the same as without the op; with g_ids_plant set it
 * returns argmax + 1 instead, and the text must change (the session took
 * the id, not the logits). A request with a logit_bias must never be sent
 * a want of 2 (its sample writes the row), nor a request asking for
 * logprobs. With g_ids_eos set (1: ignore_eos, 2: min_tokens 3 with a
 * stop_token_ids entry) the part's end raises every wanted row's EOS logit
 * (and that stop id's, higher) above the rest, so each row's unmasked
 * argmax is a masked id; end_ids applies the step's DvStep.mask as a
 * device does (g_ids_plant 2: it does not). */
static DvBackendOps g_ids_ops;
static int g_ids_plant, g_ids_seen2, g_ids_n, g_ids_eos, g_ids_eog_won;
static int g_ids_stop[1];
static unsigned char g_ids_want[256];
static DvMask g_ids_mask[256];
static int g_ids_buf[256];
static float *g_ids_lg;   /* the CPU part's logits from the last end */

static int ids_begin(DvPart *p, const DvStep *s, int *fence_fd) {
    g_ids_n = 0;
    for (int r = 0; r < s->n; r++)
        if (!s->want || s->want[r]) {
            g_ids_want[g_ids_n] = s->want ? s->want[r] : 1;
            g_ids_seen2 += g_ids_want[g_ids_n] == 2;
            g_ids_mask[g_ids_n].n = 0;
            if (s->mask && g_ids_want[g_ids_n] == 2) g_ids_mask[g_ids_n] = s->mask[r];
            g_ids_n++;
        }
    return dv_backend_cpu()->begin(p, s, fence_fd);
}

static float *ids_end(DvPart *p) {
    const int V = M.config.vocab_size, eos = M.config.eos_token_id;
    g_ids_lg = dv_backend_cpu()->end(p);
    for (int i = 0; g_ids_lg && g_ids_eos && i < g_ids_n; i++) {
        g_ids_lg[(size_t)i * V + eos] = 1e4f;
        if (g_ids_eos == 2) g_ids_lg[(size_t)i * V + g_ids_stop[0]] = 2e4f;
    }
    return g_ids_lg;
}

static const int *ids_end_ids(DvPart *p) {
    (void)p;
    const float *lg = g_ids_lg;
    const int V = M.config.vocab_size;
    float *row = lg ? (float *)malloc((size_t)V * sizeof(float)) : NULL;
    if (!row) return NULL;
    for (int i = 0; i < g_ids_n; i++) {
        memcpy(row, lg + (size_t)i * V, (size_t)V * sizeof(float));
        for (int k = 0; g_ids_plant != 2 && k < g_ids_mask[i].n; k++)
            row[g_ids_mask[i].ids[k]] = -INFINITY;
        int id = sample_argmax(row, V);
        g_ids_eog_won += g_ids_want[i] == 2 && id != sample_argmax(lg + (size_t)i * V, V);
        g_ids_buf[i] = g_ids_want[i] == 2 ? (g_ids_plant == 1 ? (id + 1) % V : id) : -1;
    }
    free(row);
    return g_ids_buf;
}

/* One job of PROMPTS[0] on a two-part core whose last part has end_ids;
 * its text into out (cap bytes, *len of them). bias: a logit_bias entry. */
static void ids_run(DvPart *part[2], PrefixCache *pc, int bias, int lp, char *out, size_t cap,
                    size_t *len) {
    g_ids_ops = *dv_backend_cpu();
    g_ids_ops.begin = ids_begin;
    g_ids_ops.end = ids_end;
    g_ids_ops.end_ids = ids_end_ids;
    g_ids_ops.size = sizeof(DvBackendOps);
    const DvBackendOps *ops[2] = { dv_backend_cpu(), &g_ids_ops };
    static const int device[2] = { 0, 1 };
    prefix_cache_init(pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = 1; o.max_batch_rows = 64; o.ops = ops; o.part = part; o.n_parts = 2;
    o.device = device; o.groups = 1;
    BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, pc, NULL, &M.moe_config, &T,
                                      TP, &o);
    TEST_ASSERT(bc != NULL, "greedy ids: a two-part core");
    *len = 0;
    if (!bc) { prefix_cache_free(pc); return; }
    static BatchCoreJob job;
    static GenerationParams gp;
    static atomic_int ab;
    static int bias_id[1];
    static float bias_val[1];
    core_job(&job, &gp, &ab, 0);
    gp.max_tokens = 6;
    if (g_ids_eos == 1) gp.ignore_eos = 1;
    if (g_ids_eos == 2) {
        gp.min_tokens = 3;
        g_ids_stop[0] = (M.config.eos_token_id + 1) % M.config.vocab_size;
        gp.stop_token_ids = g_ids_stop;
        gp.n_stop_token_ids = 1;
    }
    if (bias) {
        bias_id[0] = 0; bias_val[0] = -1.0f;   /* writes the row: the host must sample it */
        gp.bias_ids = bias_id; gp.bias_vals = bias_val; gp.n_bias = 1;
    }
    static GenerationStats st;
    memset(&st, 0, sizeof(st));
    if (lp) { gp.compute_logprobs = 1; gp.stats = &st; }
    g_ids_seen2 = 0;
    batch_core_add(bc, &job);
    (void)drive(bc, -1, 400);
    TEST_ASSERT(batch_core_take_done(bc) == &job, "greedy ids: the job finished");
    *len = job.out && job.out_len <= cap ? job.out_len : 0;
    if (*len) memcpy(out, job.out, *len);
    free(job.out);
    batch_core_destroy(bc);
    prefix_cache_free(pc);
}

static void greedy_ids_test(DvPart *part[2], PrefixCache *pc) {
    char ref[512], got[512];
    size_t nr = 0, ng = 0;
    setenv("DAVROS_GREEDY_IDS", "0", 1);
    ids_run(part, pc, 0, 0, ref, sizeof(ref), &nr);
    const int off2 = g_ids_seen2;
    unsetenv("DAVROS_GREEDY_IDS");
    ids_run(part, pc, 0, 0, got, sizeof(got), &ng);
    const int on2 = g_ids_seen2;
    printf("  greedy ids: want-2 rows %d with the op off, %d on\n", off2, on2);
    TEST_ASSERT(off2 == 0 && on2 > 0,
                "greedy ids: greedy rows want 2 only where the last part has end_ids");
    TEST_ASSERT(nr > 0 && nr == ng && memcmp(ref, got, nr) == 0,
                "greedy ids: the device's ids give the logits' text");
    g_ids_plant = 1;
    ids_run(part, pc, 0, 0, got, sizeof(got), &ng);
    g_ids_plant = 0;
    TEST_ASSERT(!(nr == ng && memcmp(ref, got, nr) == 0),
                "greedy ids: the session samples the id it gets");
    ids_run(part, pc, 1, 0, got, sizeof(got), &ng);
    TEST_ASSERT(g_ids_seen2 == 0, "greedy ids: a request with logit_bias gets its logits");
    ids_run(part, pc, 0, 1, got, sizeof(got), &ng);
    TEST_ASSERT(g_ids_seen2 == 0, "greedy ids: a request asking for logprobs gets its logits");
}

/* ignore_eos, and min_tokens 3 with a stop_token_ids entry (row 5-193):
 * every wanted row's unmasked argmax is a masked id (ids_end), and the
 * session's EOS masks, sent as DvStep.mask, must give the device's pick
 * the host's masked argmax: the same text as the host's sampler, and a
 * different one when end_ids skips the mask. Under min_tokens the mask
 * holds for the first 3 tokens only, after which both paths pick the stop
 * id and end there. */
static void greedy_eos_test(DvPart *part[2], PrefixCache *pc) {
    char ref[512], got[512];
    size_t nr = 0, ng = 0;
    if (M.config.eos_token_id < 0 || M.config.eos_token_id >= M.config.vocab_size) {
        printf("  (no EOS id) greedy ids under EOS masks skipped\n");
        return;
    }
    for (int mode = 1; mode <= 2; mode++) {
        const char *what = mode == 1 ? "ignore_eos" : "min_tokens 3, a stop id";
        g_ids_eos = mode;
        setenv("DAVROS_GREEDY_IDS", "0", 1);
        ids_run(part, pc, 0, 0, ref, sizeof(ref), &nr);
        unsetenv("DAVROS_GREEDY_IDS");
        g_ids_eog_won = 0;
        ids_run(part, pc, 0, 0, got, sizeof(got), &ng);
        printf("  greedy ids, %s: want-2 rows %d, %d masked off their argmax; %zu/%zu bytes\n",
               what, g_ids_seen2, g_ids_eog_won, nr, ng);
        TEST_ASSERT(g_ids_seen2 > 0 && g_ids_eog_won > 0,
                    "greedy ids, EOS masks: masked rows on the device pass over the masked ids");
        TEST_ASSERT(nr > 0 && nr == ng && memcmp(ref, got, nr) == 0,
                    "greedy ids, EOS masks: the device's masked argmax gives the host's text");
        g_ids_plant = 2;
        ids_run(part, pc, 0, 0, got, sizeof(got), &ng);
        g_ids_plant = 0;
        TEST_ASSERT(!(nr == ng && memcmp(ref, got, nr) == 0),
                    "greedy ids, EOS masks: without the mask the EOS id changes the text");
    }
    g_ids_eos = 0;
}

static void last_row_test(DvPart *part[2], PrefixCache *pc) {
    char ref[512], cut[512];
    size_t nr = 0, nc = 0;
    const int P = cut_run(part, pc, 64, ref, sizeof(ref), &nr);
    if (P < 4 || P > 64) {
        printf("  (prompt of %d tokens) last-row cut skipped\n", P);
        return;
    }
    (void)cut_run(part, pc, P - 1, cut, sizeof(cut), &nc);
    int alone = 0, n = atomic_load(&g_cut_n);
    for (int k = 0; k < n && k < CUT_STEPS; k++)
        alone |= g_cut_rows[k] == 1 && g_cut_pos[k] == P - 1;
    printf("  last row: a %d-token prompt in %d-row steps: first steps %d and %d rows\n", P, P - 1,
           g_cut_rows[0], n > 1 ? g_cut_rows[1] : 0);
    TEST_ASSERT(!alone,
                "last row: a prompt's last row never runs in a step of its own on device parts");
    TEST_ASSERT(nr > 0 && nr == nc && memcmp(ref, cut, nr) == 0,
                "last row: the same text as in one step");
}

static DvBackendOps g_chunk_ops;
static atomic_int g_chunk_ends, g_chunk_fail;

static float *chunk_end(DvPart *p) {
    float *o = dv_backend_cpu()->end(p);
    int k = atomic_fetch_add(&g_chunk_ends, 1) + 1;
    atomic_store(&g_chunk_fail, k == 1);
    return k == 1 ? NULL : o;
}

static int chunk_step_failed(DvPart *p) {
    (void)p;
    return atomic_load(&g_chunk_fail);
}

static void chunk_fail_test(DvPart *part[2], PrefixCache *pc) {
    g_chunk_ops = *dv_backend_cpu();
    g_chunk_ops.end = chunk_end;
    g_chunk_ops.step_failed = chunk_step_failed;
    const DvBackendOps *ops[2] = { dv_backend_cpu(), &g_chunk_ops };
    static const int device[2] = { 0, 1 };
    prefix_cache_init(pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = 1; o.max_batch_rows = 8; o.ops = ops; o.part = part; o.n_parts = 2;
    o.device = device; o.groups = 1;
    BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, pc, NULL, &M.moe_config, &T,
                                      TP, &o);
    TEST_ASSERT(bc != NULL, "failed chunk: a two-part core of 8-row steps");
    if (!bc) { prefix_cache_free(pc); return; }
    static BatchCoreJob job[2];
    static GenerationParams gp[2];
    static GenerationStats st[2];
    static atomic_int ab[2];
    atomic_store(&g_chunk_ends, 0);
    for (int i = 0; i < 2; i++) {
        core_job(&job[i], &gp[i], &ab[i], 3);   /* PROMPTS[3]: more than 8 tokens */
        memset(&st[i], 0, sizeof(st[i]));
        gp[i].stats = &st[i];
        job[i].use_cache = 1;
        batch_core_add(bc, &job[i]);
        (void)drive(bc, -1, 400);
        TEST_ASSERT(batch_core_take_done(bc) == &job[i], "failed chunk: the job finished");
    }
    TEST_ASSERT(st[0].prompt_tokens > 8, "failed chunk: the prompt takes more than one step");
    TEST_ASSERT(st[0].finish_reason == GEN_FINISH_ERROR && job[0].out_pieces == 0,
                "failed chunk: the job ends in error, with no text");
    TEST_ASSERT(st[1].finish_reason != GEN_FINISH_ERROR && st[1].cached_tokens == 0,
                "failed chunk: the same prompt again reuses none of it from the prefix cache");
    for (int i = 0; i < 2; i++) free(job[i].out);
    batch_core_destroy(bc);
    prefix_cache_free(pc);
}

/* Pipeline groups rebalanced at a boundary (review F8, 2026-11-17).
 * start_job puts each job in the smaller group and it stayed there. Two
 * cases on the two-part pipeline, driven as the engine does:
 *   1. 8 jobs alternate between the groups (even ones in group 0); the
 *      even ones stop after 2 tokens, so group 0 runs empty while group 1
 *      still holds 4. Balanced, group 0 takes 2 of them and keeps
 *      stepping; before, it did no step after its own jobs ended.
 *   2. pipe_min_jobs 4: jobs 0-2 and 6 in group 0, 3-5 and 7 in group 1;
 *      only jobs 0 and 3 are long. Below 4 active jobs the pipeline does
 *      not pay, so group 1's last job moves to group 0 and group 1 stops
 *      stepping; before, both groups went on stepping one row each. */
static void rebalance_test(DvPart *part[2], PrefixCache *pc) {
    const DvBackendOps *ops[2] = { dv_backend_cpu(), dv_backend_cpu() };
    static const int device[2] = { 0, 1 };
    for (int c = 0; c < 2; c++) {
        prefix_cache_init(pc, M.state->max_seq_len);
        BatchCoreOptions o;
        memset(&o, 0, sizeof(o));
        o.n_slots = N_PIPE; o.max_batch_rows = N_PIPE * 8; o.ops = ops; o.part = part; o.n_parts = 2;
        o.device = device; o.groups = 2; o.pipe_min_jobs = c == 0 ? 0 : 4;
        BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, pc, NULL, &M.moe_config, &T, TP, &o);
        TEST_ASSERT(bc != NULL, "rebalance: a pipeline core");
        if (!bc) { prefix_cache_free(pc); return; }
        static BatchCoreJob job[N_PIPE];
        static GenerationParams gp[N_PIPE];
        static atomic_int ab[N_PIPE];
        for (int i = 0; i < N_PIPE; i++) {
            core_job(&job[i], &gp[i], &ab[i], i);
            int lng = c == 0 ? i % 2 == 1 : i == 0 || i == 3;
            gp[i].max_tokens = lng ? 24 : 2;
            gp[i].ignore_eos = true;
            batch_core_add(bc, &job[i]);
        }
        (void)drive(bc, -1, 4000);
        int done = 0;
        while (batch_core_take_done(bc)) done++;
        double secs;
        unsigned s0 = batch_core_steps(bc, 0, &secs), s1 = batch_core_steps(bc, 1, &secs);
        printf("  rebalance case %d: group 0 %u steps, group 1 %u\n", c + 1, s0, s1);
        TEST_ASSERT_EQ(done, N_PIPE, "rebalance: every job finishes");
        if (c == 0)
            TEST_ASSERT(s0 > 12, "rebalance: a group whose jobs ended takes half the other's and steps on");
        else
            TEST_ASSERT(s1 * 2 < s0, "rebalance: below pipe_min_jobs the jobs gather in group 0");
        for (int i = 0; i < N_PIPE; i++) free(job[i].out);
        batch_core_destroy(bc);
        prefix_cache_free(pc);
    }
}

/* Data mode's admission and the prefix cache (review F7, 2026-11-17): the
 * route was picked by speed alone, then the slot only inside it, so a
 * repeated prompt whose prefix sat in the other route's slot was computed
 * again. Two whole-model routes probed at the same speed (route 0 wins
 * the tie); a prompt is served on route 1 (route 0 full), both finish, and
 * the same prompt again must go to route 1 and reuse its prefix. */
static void data_prefix_test(DvPart *part[2], PrefixCache *pc) {
    const DvBackendOps *ops[2] = { dv_backend_cpu(), dv_backend_cpu() };
    static const int device[2] = { 0, 1 }, route_part[3] = { 0, 1, 2 }, route_slot[3] = { 0, 1, 2 };
    static const double t1[2] = { 0.010, 0.010 }, tn[2] = { 0.020, 0.020 };
    prefix_cache_init(pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = 2; o.max_batch_rows = 64; o.ops = ops; o.part = part; o.n_parts = 2;
    o.device = device; o.groups = 1;
    /* route_probe_rows 0: no measured step updates the step model, so
     * the routes stay as fast as their probe says (one step at a time
     * under ASan on a busy host measured them 1.7x apart). */
    o.routes = 2; o.route_part = route_part; o.route_slot = route_slot;
    o.route_t1 = t1; o.route_tn = tn; o.route_probe_rows = 0;
    BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, pc, NULL, &M.moe_config, &T, TP, &o);
    TEST_ASSERT(bc != NULL, "data prefix: a core with two equal one-slot routes");
    if (!bc) { prefix_cache_free(pc); return; }
    static BatchCoreJob job[3];
    static GenerationParams gp[3];
    static GenerationStats st[3];
    static atomic_int ab[3];
    for (int i = 0; i < 3; i++) {
        /* Jobs 0 and 2 the same prompt; job 1 another one, so it takes
         * route 0 first and job 0 lands on route 1. */
        core_job(&job[i], &gp[i], &ab[i], i == 1 ? 1 : 0);
        memset(&st[i], 0, sizeof(st[i]));
        gp[i].stats = &st[i];
        job[i].use_cache = 1;
    }
    batch_core_add(bc, &job[1]);
    batch_core_add(bc, &job[0]);
    (void)drive(bc, -1, 2000);
    int first = 0;
    while (batch_core_take_done(bc)) first++;
    TEST_ASSERT(first == 2 && batch_core_started(bc, 1) == 1, "data prefix: the prompt ran on route 1");
    batch_core_add(bc, &job[2]);
    (void)drive(bc, -1, 2000);
    TEST_ASSERT(batch_core_take_done(bc) == &job[2], "data prefix: the repeat finished");
    TEST_ASSERT(batch_core_started(bc, 1) == 2, "data prefix: the repeat went to the route holding its prefix");
    TEST_ASSERT(st[2].cached_tokens > 0, "data prefix: the repeat reused the cached prefix");
    /* On device parts a hit leaves two prompt rows: a lone last row would run
     * as a decode row there, on other kernels than its prompt step (row 5-290). */
    TEST_ASSERT_EQ(st[2].cached_tokens, st[2].prompt_tokens - 2,
                   "data prefix: on parts the repeat leaves its last two prompt rows");
    for (int i = 0; i < 3; i++) free(job[i].out);
    batch_core_destroy(bc);
    prefix_cache_free(pc);
}

/* cow_prefix_test's one request: n of ids (use_cache, max_tokens; filler: a job of other ids
 * added first, which takes the lowest free slot), run to the end. Returns its cached
 * positions; text gets its reply. */
static int cow_run(BatchCore *bc, const int *ids, int n, int use_cache, int max_tokens,
                   int filler, char *text, size_t cap) {
    static int other[20];
    static BatchCoreJob job[2];
    static GenerationParams gp[2];
    static GenerationStats st;
    static atomic_int ab[2];
    for (int i = 0; i < 20; i++) other[i] = 1500 + 3 * i;
    for (int j = filler ? 0 : 1; j < 2; j++) {
        core_job(&job[j], &gp[j], &ab[j], 0);
        job[j].prompt = NULL;
        job[j].use_cache = use_cache;
        gp[j].prompt_ids = j ? ids : other;
        gp[j].n_prompt_ids = j ? n : 20;
        gp[j].ignore_eos = 1;   /* a whole reply to compare, not its first token */
    }
    memset(&st, 0, sizeof(st));
    gp[1].stats = &st;
    gp[1].max_tokens = max_tokens;
    if (filler) batch_core_add(bc, &job[0]);
    batch_core_add(bc, &job[1]);
    (void)drive(bc, -1, 4000);
    while (batch_core_take_done(bc)) {}
    snprintf(text, cap, "%.*s", (int)job[1].out_len, job[1].out ? job[1].out : "");
    for (int j = filler ? 0 : 1; j < 2; j++) free(job[j].out);
    return st.cached_tokens;
}

/* cow_prefix_test's parts: the CPU's, with their copies of 15 rows counted (what a repeat of
 * its 33 ids needs; the filler's repeat copies fewer); the next step fails to begin when
 * g_cow.fail is set, and g_cow.cancel's flag is set as a step begins. */
static struct { int copies, fail; atomic_int *cancel; } g_cow;

static int cow_fake_copy(DvPart *p, int src, int dst, int n) {
    g_cow.copies += n == 15;
    return dv_backend_cpu()->kv_block_copy(p, src, dst, n);
}

static int cow_fake_begin(DvPart *p, const DvStep *s, int *fence_fd) {
    if (g_cow.cancel) atomic_store(g_cow.cancel, 1);
    if (g_cow.fail) {
        g_cow.fail = 0;
        return -1;
    }
    return dv_backend_cpu()->begin(p, s, fence_fd);
}

/* Row 3-184: a job that ends before every part has made its copy leaves no block for the slot's
 * next job to take back, since that block still holds another request's rows. ids (33 of
 * them, cached, cold their cold text) run twice on one slot, the first time cut short:
 * cancelled while it waits behind a prompt that fills the step (behind 1, so on slot 1), or
 * failed by part 0's step, so that part 1 never makes its copy. The second makes its own copy
 * on each part and gives the cold text. */
static void cow_unfilled(BatchCore *bc, const int *ids, const char *cold, int behind) {
    static BatchCoreJob job[2];
    static GenerationParams gp[2];
    static GenerationStats st;
    static atomic_int ab[2];
    static int other[150];
    char t[256];
    for (int i = 0; i < 150; i++) other[i] = 5200 + 13 * i;
    /* Never cached: its blocks are the next ones handed out, with its rows in them. */
    (void)cow_run(bc, other, 40, 0, 1, 0, t, sizeof(t));
    memset(&st, 0, sizeof(st));
    memset(&g_cow, 0, sizeof(g_cow));
    for (int j = behind ? 0 : 1; j < 2; j++) {
        core_job(&job[j], &gp[j], &ab[j], 0);
        job[j].prompt = NULL;
        job[j].use_cache = j;
        gp[j].prompt_ids = j ? ids : other;
        gp[j].n_prompt_ids = j ? 33 : 150;
        gp[j].max_tokens = 1;
        batch_core_add(bc, &job[j]);
    }
    gp[1].stats = &st;
    if (behind) g_cow.cancel = &ab[1];
    else g_cow.fail = 1;
    (void)drive(bc, -1, 4000);
    while (batch_core_take_done(bc)) {}
    for (int j = behind ? 0 : 1; j < 2; j++) free(job[j].out);
    const int made = g_cow.copies;
    TEST_ASSERT(st.finish_reason == (behind ? GEN_FINISH_CANCELLED : GEN_FINISH_ERROR) &&
                    made == !behind,
                "copy-on-write: a job ends before every part has made its copy");
    memset(&g_cow, 0, sizeof(g_cow));
    const int again = cow_run(bc, ids, 33, 1, MAX_TOK, behind, t, sizeof(t));
    printf("  copy-on-write, after a job %s: reused %d, %d copies, the %s text\n",
           behind ? "cancelled before its first step" : "that failed on part 0", again,
           g_cow.copies, strcmp(t, cold) == 0 ? "cold" : "WRONG");
    if (strcmp(t, cold) != 0) printf("    \"%.60s\" for \"%.60s\"\n", t, cold);
    TEST_ASSERT(again == 31 && g_cow.copies == 2,
                "copy-on-write: the slot's next job takes no block that was never filled");
    TEST_ASSERT(strcmp(t, cold) == 0, "copy-on-write: and gives the cold text");
}

/* Row 3-13, copy-on-write: one route over two paged CPU parts (kv_block_copy), three
 * slots; a paged core puts a job on the lowest free slot. A prompt of 33 ids leaves its
 * last two rows, so a repeat's match ends inside cached block 1: on another slot (behind a
 * filler) and on the first one, each reuses 31 positions, 15 of them a copy of block 1's
 * rows, and gives the cold text. 34 ids reuse 32, two whole blocks. A prompt that extends
 * the slot's last one (33 ids, one token generated, so its KV ends one row into block 2,
 * the slot's own) by four ids takes that block back: 33 reused. A last repeat of the 33
 * ids still gives the cold text: no copy wrote the cached block. */
static void cow_prefix_test(PrefixCache *pc) {
    const DvBackendOps *cpu = dv_backend_cpu();
    DvBackendOps fake = *cpu;
    fake.kv_block_copy = cow_fake_copy;
    fake.begin = cow_fake_begin;
    const DvBackendOps *ops[2] = { &fake, &fake };
    static const int device[2] = { 0, 0 };
    DvDevice *dev[2] = { NULL, NULL };
    DvPart *part[2] = { NULL, NULL };
    const int n = M.config.n_layers, k = n / 2, blocks = 3 * 256 / DV_KV_BLOCK;
    char err[256] = "";
    for (int i = 0; i < 2; i++) {
        DvPartSpec spec = { i == 0 ? 0 : k, i == 0 ? k : n, 3, 256, 64, NULL, NULL,
                            DV_ATTN_HEAD, NULL, blocks, 0 };
        dev[i] = cpu->open(0, err, sizeof(err));
        part[i] = dev[i] ? cpu->part_create(dev[i], &M.config, &M.weights, &spec, err, sizeof(err))
                         : NULL;
    }
    prefix_cache_init(pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = 3; o.max_batch_rows = 64; o.ops = ops; o.part = part; o.n_parts = 2;
    o.device = device; o.groups = 1;
    const int seq_len = M.config.seq_len;
    M.config.seq_len = 256;
    BatchCore *bc = part[0] && part[1] ? batch_core_create(&M.config, &M.weights, M.state, pc,
                                                           NULL, &M.moe_config, &T, TP, &o)
                                       : NULL;
    TEST_ASSERT(bc != NULL && batch_core_kv_block(bc) == DV_KV_BLOCK,
                "copy-on-write: a paged core on two CPU parts");
    static int ids[3][40];
    for (int i = 0; i < 40; i++) {
        ids[0][i] = 300 + 7 * i;
        ids[1][i] = 900 + 5 * i;
        ids[2][i] = 2100 + 3 * i;
    }
    static const int len[2] = { 33, 34 };
    char cold[256], cold33[256], t[256];
    int ok = bc != NULL;
    for (int c = 0; ok && c < 2; c++) {
        const int want = len[c] - 2;
        (void)cow_run(bc, ids[c], len[c], 0, MAX_TOK, 0, cold, sizeof(cold));
        if (c == 0) memcpy(cold33, cold, sizeof(cold));
        (void)cow_run(bc, ids[c], len[c], 1, MAX_TOK, 0, t, sizeof(t));   /* caches it */
        const int a = cow_run(bc, ids[c], len[c], 1, MAX_TOK, 1, t, sizeof(t));
        int same = strcmp(t, cold) == 0;
        const int b = cow_run(bc, ids[c], len[c], 1, MAX_TOK, 0, t, sizeof(t));
        same &= strcmp(t, cold) == 0;
        printf("  copy-on-write, %d ids: reused %d on another slot, %d on the first (want %d)\n",
               len[c], a, b, want);
        TEST_ASSERT(a == want && b == want,
                    "copy-on-write: a repeat reuses all but its two-row tail, on any slot");
        TEST_ASSERT(same, "copy-on-write: each repeat gives the cold text");
    }
    if (ok) {
        (void)cow_run(bc, ids[2], 37, 0, MAX_TOK, 0, cold, sizeof(cold));
        (void)cow_run(bc, ids[2], 33, 1, 1, 0, t, sizeof(t));
        const int own = cow_run(bc, ids[2], 37, 1, MAX_TOK, 0, t, sizeof(t));
        printf("  copy-on-write, its own last block: reused %d of 37 (want 33)\n", own);
        TEST_ASSERT(own == 33 && strcmp(t, cold) == 0,
                    "copy-on-write: a prompt extending the slot's last one takes its block back");
        const int last = cow_run(bc, ids[0], 33, 1, MAX_TOK, 1, t, sizeof(t));
        TEST_ASSERT(last == 31 && strcmp(t, cold33) == 0,
                    "copy-on-write: the cached block is as its first run left it");
        cow_unfilled(bc, ids[0], cold33, 1);
        cow_unfilled(bc, ids[0], cold33, 0);
        memset(&g_cow, 0, sizeof(g_cow));
    }
    TEST_ASSERT(bc && batch_core_kv_committed(bc) == 0,
                "copy-on-write: every block back in the pool (no copy source held)");
    TEST_ASSERT(bc && batch_core_cached_writes(bc) == 0,
                "copy-on-write: no step row wrote a cached block");
    batch_core_destroy(bc);
    M.config.seq_len = seq_len;
    prefix_cache_free(pc);
    for (int i = 0; i < 2; i++) {
        if (part[i]) cpu->part_free(part[i]);
        if (dev[i]) (cpu->close)(dev[i]);
    }
}

/* One greedy request of n of ids whose reply is n_reply times token fill (its bias outweighs
 * every logit), on core bc; behind: another request first, which takes the lowest free slot.
 * Returns the positions it took from cached KV. */
static int follow_run(BatchCore *bc, const int *ids, int n, int fill, int n_reply, int behind) {
    static int other[20];
    static BatchCoreJob job[2];
    static GenerationParams gp[2];
    static GenerationStats st;
    static atomic_int ab[2];
    static const float bias = 1000.0f;
    memset(&st, 0, sizeof(st));
    for (int i = 0; i < 20; i++) other[i] = 1500 + 3 * i;
    for (int j = behind ? 0 : 1; j < 2; j++) {
        core_job(&job[j], &gp[j], &ab[j], 0);
        job[j].prompt = NULL;
        job[j].use_cache = 1;
        gp[j].prompt_ids = j ? ids : other;
        gp[j].n_prompt_ids = j ? n : 20;
        gp[j].max_tokens = n_reply;
        gp[j].ignore_eos = 1;
        gp[j].bias_ids = &fill;
        gp[j].bias_vals = &bias;
        gp[j].n_bias = 1;
        if (j) gp[j].stats = &st;
        batch_core_add(bc, &job[j]);
    }
    (void)drive(bc, -1, 4000);
    while (batch_core_take_done(bc)) {}
    for (int j = behind ? 0 : 1; j < 2; j++) free(job[j].out);
    return st.cached_tokens;
}

/* Rows 3-164 and 3-172: on a part that keeps prompt rows only (dv_keeps_prompt_rows: here the
 * CPU's part under the name "cuda"), a later request takes only the rows a prompt computed with
 * no logits wanted. Turn 1 has 37 ids and a reply of 20, so its KV is 36 such rows, then the
 * prompt's last row and 19 of the reply. Turn 2 (turn 1, its reply, 5 ids) takes 36 on turn 1's
 * slot and the two whole blocks among them on another slot, where the CPU's own part gives 56
 * (every row) and 48. Turn 3 takes turn 2's prompt but its last row, the first reply included:
 * a reply is computed again once. The same in blocks and in whole contexts, whose slot keeps
 * its own rows only. A MoE split's part (host_experts) gives what the CPU's gives. */
static void prompt_rows_test(PrefixCache *pc) {
    const DvBackendOps *cpu = dv_backend_cpu();
    DvBackendOps cuda = *cpu;
    cuda.name = "cuda";
    enum { N1 = 37, REPLY = 20, N2 = N1 + REPLY + 5, N3 = N2 + REPLY + 5, FILL = 700 };
    static int ids[N3];
    for (int i = 0; i < N3; i++) ids[i] = 300 + 7 * i;
    for (int i = 0; i < REPLY; i++) ids[N1 + i] = ids[N2 + i] = FILL;
    const int seq_len = M.config.seq_len;
    M.config.seq_len = 256;
    for (int c = 0; c < 6; c++) {
        const int paged = c & 1, split = c >> 1 == 2, keeps = c >> 1 == 1;
        const int blocks = paged ? 2 * 256 / DV_KV_BLOCK : 0;
        const DvBackendOps *ops[1] = { c >> 1 ? &cuda : cpu };
        static const int device[1] = { 0 };
        char err[256] = "";
        DvPartSpec spec = { 0, M.config.n_layers, 2, 256, 64, NULL, NULL, DV_ATTN_HEAD, NULL,
                            blocks, 0 };
        DvDevice *dev = cpu->open(0, err, sizeof(err));
        DvPart *part = dev ? cpu->part_create(dev, &M.config, &M.weights, &spec, err, sizeof(err))
                           : NULL;
        for (int other = 0; part && other < 1 + paged; other++) {
            prefix_cache_init(pc, M.state->max_seq_len);
            BatchCoreOptions o;
            memset(&o, 0, sizeof(o));
            o.n_slots = 2; o.max_batch_rows = 64; o.ops = ops; o.part = &part; o.n_parts = 1;
            o.device = device; o.groups = 1; o.host_experts = split;
            BatchCore *bc = batch_core_create(&M.config, &M.weights, M.state, pc, NULL,
                                              &M.moe_config, &T, TP, &o);
            TEST_ASSERT(bc && (batch_core_kv_block(bc) > 0) == paged, "prompt rows: a core");
            if (!bc) break;
            const int t1 = follow_run(bc, ids, N1, FILL, REPLY, 0);
            const int t2 = follow_run(bc, ids, N2, FILL, REPLY, other);
            const int t3 = follow_run(bc, ids, N3, FILL, REPLY, 0);
            printf("  prompt rows, a %s part%s, %s, turn 2 on %s slot: cached %d, %d, %d\n",
                   ops[0]->name, split ? " of a MoE split" : "",
                   paged ? "blocks" : "whole contexts", other ? "another" : "its", t1, t2, t3);
            TEST_ASSERT_EQ(t2, keeps ? (other ? 32 : N1 - 1) : (other ? 48 : N1 + REPLY - 1),
                           "prompt rows: turn 2 takes the rows its part's rule allows");
            /* Turn 3 runs on the first slot; after a turn 2 on the other, whole blocks. */
            TEST_ASSERT_EQ(t3, keeps ? (other ? (N2 - 1) / DV_KV_BLOCK * DV_KV_BLOCK : N2 - 1)
                                     : (other ? (N2 + REPLY - 1) / DV_KV_BLOCK * DV_KV_BLOCK
                                              : N2 + REPLY - 1),
                           "prompt rows: turn 3 takes turn 2's prompt, the first reply included");
            batch_core_destroy(bc);
            prefix_cache_free(pc);
        }
        TEST_ASSERT(part != NULL, "prompt rows: a part");
        if (part) cpu->part_free(part);
        if (dev) (cpu->close)(dev);
    }
    M.config.seq_len = seq_len;
}

/* Row 5-274: sliding-window blocks. A fake of the CPU part that answers kv_blocks_swa and
 * checks, in each step's begin, what a device part with two block kinds would read: every
 * row's table_swa entry from its window's first block less DV_SWA_MARGIN up to its own is
 * a live id (in range, and in no other entry of its own or another sequence's table in the
 * same step), and entries below it may be -1. The CPU part itself keeps every layer in its
 * own blocks, so the text is the one-kind core's. */
#define SWA_WIN 32
static struct {
    int blocks;                       /* the sliding blocks the fake holds */
    long long steps, bad, released;   /* steps checked, rows that broke a rule, -1 entries seen */
    int max_held;                     /* the most sliding entries a row's sequence held */
} g_swa;

static int swa_fake_kv_blocks_swa(const DvPart *p) {
    (void)p;
    return g_swa.blocks;
}

static int swa_fake_begin(DvPart *p, const DvStep *s, int *fence_fd) {
    g_swa.steps++;
    for (int r = 0; s->table_swa && r < s->n; r++) {
        const int *t = s->table_swa[r], last = s->pos[r] / DV_KV_BLOCK;
        const int lo = s->pos[r] + 1 - SWA_WIN - DV_SWA_MARGIN;
        const int first = lo > 0 ? lo / DV_KV_BLOCK : 0;
        int held = 0;
        for (int i = 0; i <= last; i++) {
            held += t[i] >= 0;
            g_swa.released += i < first && t[i] < 0;
            if (i >= first && (t[i] < 0 || t[i] >= g_swa.blocks)) g_swa.bad++;
            for (int q = 0; i >= first && q < s->n; q++) {
                for (int j = 0; j <= s->pos[q] / DV_KV_BLOCK; j++)
                    if (s->table_swa[q][j] == t[i] && t[i] >= 0 &&
                        (s->table_swa[q] != t || j != i))
                        g_swa.bad++;
            }
        }
        if (held > g_swa.max_held) g_swa.max_held = held;
    }
    if (!s->table_swa) g_swa.bad++;
    return dv_backend_cpu()->begin(p, s, fence_fd);
}

/* N_REQ requests over one paged CPU part of every layer, with a window of SWA_WIN on every
 * other layer, run with the plain CPU ops, with the fake, and with the fake holding the
 * fewest sliding blocks a core takes (one more than a sequence keeps after a step, so the
 * sliding pool runs dry first and preempts): the greedy text is the same, every step's
 * sliding tables follow the rules above, entries behind the windows were given back, a
 * sequence held at most what it keeps and a step's rows, and at the end both pools are
 * empty. */
static void swa_blocks_test(PrefixCache *pc) {
    DvBackendOps fake = *dv_backend_cpu();
    fake.kv_blocks_swa = swa_fake_kv_blocks_swa;
    fake.begin = swa_fake_begin;
    const int n = M.config.n_layers, blocks = N_REQ * 256 / DV_KV_BLOCK;
    const int win = M.config.swa_window, pat = M.config.swa_pattern, seq_len = M.config.seq_len;
    M.config.swa_window = SWA_WIN;
    M.config.swa_pattern = 2;
    M.config.seq_len = 256;
    /* A sequence keeps swa_keep after a step and adds a step's rows (64) during it; the
     * dry pass's pool is the least a core takes. */
    const int keep = batch_core_swa_keep(SWA_WIN, 256), span = keep + 64 / DV_KV_BLOCK + 1;
    static char text[3][N_REQ][4096];
    long long left[3] = { -1, -1, -1 }, pre = 0;
    char err[256] = "";
    for (int k = 0; k < 3; k++) {
        const DvBackendOps *ops[1] = { k ? &fake : dv_backend_cpu() };
        g_swa.blocks = k == 1 ? blocks : keep + 1;
        static const int device[1] = { 0 };
        DvPartSpec spec = { 0, n, N_REQ, 256, 64, NULL, NULL, DV_ATTN_HEAD, NULL, blocks, 0 };
        DvDevice *dev = dv_backend_cpu()->open(0, err, sizeof(err));
        DvPart *part = dev ? dv_backend_cpu()->part_create(dev, &M.config, &M.weights, &spec, err,
                                                            sizeof(err))
                           : NULL;
        prefix_cache_init(pc, M.state->max_seq_len);
        BatchCoreOptions o;
        memset(&o, 0, sizeof(o));
        o.n_slots = N_REQ; o.max_batch_rows = 64; o.ops = ops; o.part = &part; o.n_parts = 1;
        o.device = device; o.groups = 1;
        TEST_ASSERT(batch_core_swa(&M.config, &o) == (k > 0),
                    "sliding blocks: on with the fake only");
        BatchCore *bc = part ? batch_core_create(&M.config, &M.weights, M.state, pc, NULL,
                                                 &M.moe_config, &T, TP, &o)
                             : NULL;
        TEST_ASSERT(bc != NULL, "sliding blocks: a paged core on one CPU part");
        static BatchCoreJob job[N_REQ];
        static GenerationParams gp[N_REQ];
        static atomic_int ab[N_REQ];
        for (int i = 0; bc && i < N_REQ; i++) {
            core_job(&job[i], &gp[i], &ab[i], i);
            job[i].use_cache = 1;   /* asked for; a core with sliding blocks serves none */
            gp[i].max_tokens = 140;
            gp[i].ignore_eos = 1;
            batch_core_add(bc, &job[i]);
        }
        if (bc) (void)drive(bc, -1, 20000);
        while (bc && batch_core_take_done(bc)) {}
        for (int i = 0; bc && i < N_REQ; i++) {
            snprintf(text[k][i], sizeof(text[k][i]), "%.*s", (int)job[i].out_len,
                     job[i].out ? job[i].out : "");
            free(job[i].out);
        }
        if (bc) left[k] = batch_core_kv_committed(bc) + batch_core_kv_committed_swa(bc);
        if (bc && k == 2) pre = batch_core_preemptions(bc);
        batch_core_destroy(bc);
        prefix_cache_free(pc);
        if (part) dv_backend_cpu()->part_free(part);
        if (dev) (dv_backend_cpu()->close)(dev);
    }
    int same = 1;
    for (int i = 0; i < N_REQ; i++)
        same &= text[0][i][0] && strcmp(text[0][i], text[1][i]) == 0 &&
                strcmp(text[0][i], text[2][i]) == 0;
    printf("  sliding blocks: %lld steps, %lld rows broke a rule, %lld entries given back, "
           "at most %d held (span %d), %lld preempted on %d sliding blocks, text %s\n",
           g_swa.steps, g_swa.bad, g_swa.released, g_swa.max_held, span, pre, keep + 1,
           same ? "same" : "differs");
    TEST_ASSERT(g_swa.steps > 0 && g_swa.bad == 0,
                "sliding blocks: every row's table_swa is live from its window less the margin");
    TEST_ASSERT(g_swa.released > 0, "sliding blocks: blocks behind the window were given back");
    TEST_ASSERT(g_swa.max_held <= span,
                "sliding blocks: a sequence holds at most what it keeps and a step's rows");
    TEST_ASSERT(same, "sliding blocks: greedy text == the one-kind core's, every request");
    TEST_ASSERT(pre > 0, "sliding blocks: a dry sliding pool preempts");
    TEST_ASSERT(left[0] == 0 && left[1] == 0 && left[2] == 0,
                "sliding blocks: both pools empty at the end");
    M.config.swa_window = win;
    M.config.swa_pattern = pat;
    M.config.seq_len = seq_len;
}

/* ── KV I/O queued at an engine restart (review w8-api8c-3 F9) ─────────── */

/* What kvio_reset_driver needs: the pipeline's two CPU parts, a prefix
 * record, and the disk store whose server runs on app. */
typedef struct {
    DvPart     **part;
    PrefixCache *pc;
    KvStore     *k;
    xtc_app_t   *app;
} KvioRun;

/* Runs group 0's device jobs one at a time, as drive does, until *ctr
 * reaches at_least (returns 1), or nothing has work or max_runs ran (0). */
static int run_until(BatchCore *bc, atomic_llong *ctr, long long at_least, int max_runs) {
    for (int i = 0; i < max_runs; i++) {
        int collect = 0, d = batch_core_next(bc, 0, &collect);
        if (pump_fetches(bc) && d < 0) continue;
        if (d < 0) return 0;
        DvFence f;
        if (batch_core_run(bc, 0, d, 1, &f)) close(f.fd);
        if (atomic_load(ctr) >= at_least) return 1;
    }
    return 0;
}

/* The two cases on a one-slot core with --kv-disk-dir over device parts.
 * A checkpoint read is queued on each part when a cold prompt's job ends
 * (never while it streams: row 3-56 (a)), and a disk load's writes when
 * its job starts; each runs before the part's next step. batch_core_reset
 * must drop what is queued: a read's checkpoint is not written and its
 * reserved bytes go back to the store, and a write's failure must not
 * leave the slot marked as holding a bad load for the request that comes
 * next. */
static void kvio_reset_cases(BatchCore *bc, KvStore *k) {
    static BatchCoreJob job[4];
    static GenerationParams gp[4];
    static GenerationStats st[4];
    static atomic_int ab[4];
    static const int prompt[4] = { 0, 1, 1, 2 };
    for (int i = 0; i < 4; i++) {
        core_job(&job[i], &gp[i], &ab[i], prompt[i]);
        memset(&st[i], 0, sizeof(st[i]));
        gp[i].stats = &st[i];
        gp[i].kv_store = k;
        job[i].use_cache = 1;
    }
    /* A cold prompt's checkpoint read waits for its job to end: none is
     * queued while it decodes (its first token is out by then). Then the
     * job ends with the read queued on both parts (its bytes reserved in
     * the store), and the reset. */
    batch_core_add(bc, &job[0]);
    int streamed = 0;
    for (int i = 0; i < 400 && !job[0].out_pieces; i++) {
        int collect = 0, d = batch_core_next(bc, 0, &collect);
        DvFence f;
        if (d < 0 && pump_fetches(bc)) continue;
        if (d < 0) break;
        if (batch_core_run(bc, 0, d, 1, &f)) close(f.fd);
        streamed = job[0].out_pieces > 0;
    }
    TEST_ASSERT(streamed && atomic_load(&k->inflight) == 0,
                "kv I/O: the first token is out with no checkpoint read queued ahead of it");
    TEST_ASSERT(run_until(bc, &k->inflight, 1, 400),
                "kv I/O reset: a cold prompt's checkpoint read is queued as its job ends");
    TEST_ASSERT(batch_core_take_done(bc) == &job[0], "kv I/O reset: the job had ended");
    batch_core_reset(bc);
    TEST_ASSERT_EQ((long long)atomic_load(&k->inflight), 0LL,
                   "kv I/O reset: the queued read is dropped and its bytes given back");
    /* Another prompt after it is served, and only its checkpoint is
     * written (the server releases the bytes once it has). */
    batch_core_add(bc, &job[1]);
    (void)drive(bc, -1, 2000);
    TEST_ASSERT(batch_core_take_done(bc) == &job[1] && st[1].finish_reason != GEN_FINISH_ERROR,
                "kv I/O reset: a request after the reset is served");
    for (int i = 0; i < 1000 && atomic_load(&k->inflight) > 0; i++) sleep_ms(10);
    TEST_ASSERT_EQ((long long)atomic_load(&k->puts), 1LL,
                   "kv I/O reset: only the later prompt's checkpoint is written");
    /* That prompt again with the slot's live prefix forgotten: its KV comes
     * from the disk, as writes queued on both parts, then the reset. */
    batch_core_reset_caches(bc);
    batch_core_add(bc, &job[2]);
    TEST_ASSERT(run_until(bc, &k->loads, 1, 400), "kv I/O reset: a disk load's writes are queued");
    batch_core_reset(bc);
    batch_core_add(bc, &job[3]);
    (void)drive(bc, -1, 2000);
    TEST_ASSERT(batch_core_take_done(bc) == &job[3] && job[3].out_pieces > 0 &&
                    st[3].finish_reason != GEN_FINISH_ERROR,
                "kv I/O reset: the next request on the slot is served (no failed load left on it)");
    for (int i = 0; i < 4; i++) free(job[i].out);
}

/* After a drive: 1 when the core still holds a job (the drive gave up on
 * it). The reset drops the jobs and their sessions, so nothing after it
 * adds a job the core still holds, which would tie the core's list into
 * a ring (row 1-123: the binary then spun for good). */
static int kvio_stuck(BatchCore *bc) {
    if (!batch_core_busy(bc)) return 0;
    batch_core_reset(bc);
    return 1;
}

/* A request that waits for the slot while its checkpoint read is queued
 * (row 3-162), on the one-slot core: job 0 ends with its prompt's read
 * queued on both parts, and job 1 is added before any run reads them. It
 * asks for no checkpoint, so it stays in the core (a job with one to look
 * for leaves for the store meanwhile). The boundary runs on part 1's
 * device and reads that part only: part 0's read, on the other device,
 * must run too, or the slot never takes job 1. With the pipeline's two
 * groups the boundary's run reads both parts (its lone group steps every
 * part on one thread). prompt: one no other case has checkpointed. */
static void kvio_wait_case(BatchCore *bc, KvStore *k, const char *prompt) {
    static BatchCoreJob job[2];
    static GenerationParams gp[2];
    static GenerationStats st[2];
    static atomic_int ab[2];
    for (int i = 0; i < 2; i++) {
        core_job(&job[i], &gp[i], &ab[i], 0);
        memset(&st[i], 0, sizeof(st[i]));
        gp[i].stats = &st[i];
        gp[i].max_tokens = 4;
    }
    job[0].prompt = prompt;
    job[0].use_cache = 1;
    gp[0].kv_store = k;
    /* The earlier cases' checkpoints are written first. */
    for (int i = 0; i < 1000 && atomic_load(&k->inflight) > 0; i++) sleep_ms(10);
    const long long puts0 = atomic_load(&k->puts);
    batch_core_add(bc, &job[0]);
    TEST_ASSERT(run_until(bc, &k->inflight, 1, 400) && batch_core_take_done(bc) == &job[0],
                "kv I/O wait: job 0 ends with its checkpoint read queued");
    batch_core_add(bc, &job[1]);
    (void)drive(bc, -1, 2000);
    const int served = batch_core_take_done(bc) == &job[1] && job[1].out_pieces > 0 &&
                       st[1].finish_reason != GEN_FINISH_ERROR;
    TEST_ASSERT(served, "kv I/O wait: a request waiting for the slot is served once the read"
                        " queued on each part's device has run");
    (void)kvio_stuck(bc);
    for (int i = 0; served && i < 1000 && atomic_load(&k->inflight) > 0; i++) sleep_ms(10);
    TEST_ASSERT_EQ((long long)(atomic_load(&k->puts) - puts0), 1LL,
                   "kv I/O wait: job 0's checkpoint is written");
    for (int i = 0; i < 2; i++) free(job[i].out);
}

/* A core destroyed with a checkpoint read still queued on its parts (row
 * 2-60): the read is dropped as batch_core_reset drops it, its bytes go
 * back to the store and nothing is written. Dropping it marks the read's
 * slot, so it must come before the slots are freed (ASan sees it if not).
 * Destroys bc. */
static void kvio_destroy_case(BatchCore *bc, KvStore *k) {
    static BatchCoreJob job;
    static GenerationParams gp;
    static GenerationStats st;
    static atomic_int ab;
    core_job(&job, &gp, &ab, 0);
    memset(&st, 0, sizeof(st));
    gp.stats = &st;
    gp.max_tokens = 4;
    gp.kv_store = k;
    job.use_cache = 1;
    job.prompt = "Name the smallest planet.";   /* in no other case's checkpoint */
    for (int i = 0; i < 1000 && atomic_load(&k->inflight) > 0; i++) sleep_ms(10);
    const long long puts0 = atomic_load(&k->puts);
    batch_core_add(bc, &job);
    TEST_ASSERT(run_until(bc, &k->inflight, 1, 400) && batch_core_take_done(bc) == &job,
                "kv I/O destroy: the job ends with its checkpoint read queued");
    batch_core_destroy(bc);
    TEST_ASSERT_EQ((long long)atomic_load(&k->inflight), 0LL,
                   "kv I/O destroy: the queued read is dropped and its bytes given back");
    TEST_ASSERT_EQ((long long)(atomic_load(&k->puts) - puts0), 0LL,
                   "kv I/O destroy: the dropped read's checkpoint is not written");
    free(job.out);
}

/* A checkpoint read while another job decodes (row 3-56 (a)): two slots,
 * job 0's prompt ends first while job 1 still runs, so its read is split
 * into pieces between job 1's steps, each a part's few milliseconds, and
 * the checkpoint is still written whole. Job 2 waits for job 0's slot
 * meanwhile and must not take it before the read is done: its prompt
 * would overwrite positions the read has not reached. So job 0's prompt
 * again, with the slots' live prefixes forgotten, loads that checkpoint
 * and answers as job 0 did. */
/* The KVIO_PROBE_EVERY of batch_core.c: every eighth load in a row it
 * would skip runs. */
enum { KVIO_PROBE_EVERY_TEST = 8 };

/* A fresh job on prompt, its checkpoint held, reading from store k. */
static void kvio_prep(BatchCoreJob *job, GenerationParams *gp, GenerationStats *st,
                      atomic_int *ab, KvStore *k, const char *prompt) {
    free(job->out);
    core_job(job, gp, ab, 3);
    memset(st, 0, sizeof(*st));
    gp->stats = st;
    gp->kv_store = k;
    gp->max_tokens = 4;
    job->use_cache = 1;
    job->prompt = prompt;
}

/* kvio_split_case's job 3 again: a fresh session on the same prompt, the
 * slots' live prefixes dropped, run to the end. */
static void kvio_rerun(BatchCore *bc, KvStore *k, BatchCoreJob *job, GenerationParams *gp,
                       GenerationStats *st, atomic_int *ab) {
    kvio_prep(job, gp, st, ab, k, job->prompt);
    batch_core_reset_caches(bc);
    batch_core_add(bc, job);
    (void)drive(bc, -1, 2000);
    (void)batch_core_take_done(bc);
    (void)kvio_stuck(bc);
}

/* The rates kvio_split_case's last load weighs, as if measured: 0.23 ms a
 * position to read and to write, and three prompt steps on a line of 25 ms
 * a step plus 0.06 ms a row: a cold 64 rows (twice the line's time), then
 * 40 rows and 16 rows. */
static void kvio_fit_steps(BatchCore *bc) {
    static const int rows[3] = { 64, 40, 16 };
    batch_core_kvio_set_rates(bc, 0.00023, 0.00023, 0.0, 0.0);
    for (int i = 0; i < 3; i++) {
        const double t = 0.025 + 0.00006 * rows[i];
        batch_core_kvio_note_prompt_step(bc, rows[i], i == 0 ? 2.0 * t : t);
    }
}

static void kvio_split_case(BatchCore *bc, KvStore *k) {
    static BatchCoreJob job[4];
    static GenerationParams gp[4];
    static GenerationStats st[4];
    static atomic_int ab[4];
    static char long_prompt[4096];
    long_prompt[0] = '\0';
    for (int i = 0; i < 16; i++)       /* ~190 tokens (the parts hold 256): several pieces */
        strcat(long_prompt, "The quick brown fox jumps over the lazy dog. ");
    for (int i = 0; i < 4; i++) {
        core_job(&job[i], &gp[i], &ab[i], i == 2 ? 0 : 3);
        memset(&st[i], 0, sizeof(st[i]));
        gp[i].stats = &st[i];
        gp[i].kv_store = k;
        job[i].use_cache = 1;
    }
    job[0].prompt = job[3].prompt = long_prompt;
    /* Job 2's own long prompt: in job 0's slot before its read is done, its
     * prompt rows would overwrite positions the read has yet to reach. */
    static char other_prompt[4096];
    other_prompt[0] = '\0';
    for (int i = 0; i < 16; i++) strcat(other_prompt, "A small red boat sails across the bay. ");
    job[2].prompt = other_prompt;
    batch_core_kvio_set_pos_rate(bc, 1.0);   /* reads in 16-position pieces */
    gp[0].max_tokens = gp[3].max_tokens = 4;   /* ends soon after its first token */
    /* Still decoding while job 0's read runs: 60 tokens whatever the build
     * (with EOS it stopped at 14 to 29, by compiler and CPU, and at 14 the
     * read was not done). */
    gp[1].max_tokens = 60;
    gp[1].ignore_eos = true;
    gp[2].kv_store = NULL;
    /* The earlier cases' checkpoints are written first (the server counts
     * a put once it has written it). */
    for (int i = 0; i < 1000 && atomic_load(&k->inflight) > 0; i++) sleep_ms(10);
    const long long puts0 = atomic_load(&k->puts), drops0 = atomic_load(&k->put_drops);
    const long long pieces0 = batch_core_kvio_pieces(bc), loads0 = atomic_load(&k->loads);
    batch_core_add(bc, &job[1]);
    batch_core_add(bc, &job[0]);
    /* Job 2 comes once job 0's read is queued (its bytes reserved), while
     * job 1 decodes: job 0's slot is the only free one. */
    TEST_ASSERT(run_until(bc, &k->inflight, 1, 2000), "kv I/O split: job 0's read is queued");
    batch_core_add(bc, &job[2]);
    (void)drive(bc, -1, 4000);
    int done = 0;
    while (batch_core_take_done(bc)) done++;
    TEST_ASSERT(done == 3 && st[1].finish_reason != GEN_FINISH_ERROR &&
                    st[2].finish_reason != GEN_FINISH_ERROR,
                "kv I/O split: the three jobs finish");
    if (kvio_stuck(bc)) {
        for (int i = 0; i < 4; i++) free(job[i].out);
        return;
    }
    TEST_ASSERT(batch_core_kvio_pieces(bc) - pieces0 >= 2,
                "kv I/O split: the read ran in pieces between the other job's steps");
    for (int i = 0; i < 1000 && atomic_load(&k->inflight) > 0; i++) sleep_ms(10);
    /* Jobs 0 and 1's checkpoints (job 1's runs whole once the core is idle). */
    const long long puts = atomic_load(&k->puts) - puts0;
    const long long drops = atomic_load(&k->put_drops) - drops0;
    if (puts != 2 || drops) printf("  kv I/O split: %lld written, %lld dropped\n", puts, drops);
    TEST_ASSERT(puts == 2 && drops == 0, "kv I/O split: the checkpoints are written whole");
    batch_core_reset_caches(bc);
    batch_core_add(bc, &job[3]);
    (void)drive(bc, -1, 2000);
    TEST_ASSERT(batch_core_take_done(bc) == &job[3] && atomic_load(&k->loads) > loads0 &&
                    job[3].out_len == job[0].out_len &&
                    memcmp(job[3].out, job[0].out, job[0].out_len) == 0,
                "kv I/O split: the split checkpoint loads and answers as its prompt did");
    (void)kvio_stuck(bc);
    /* Row 3-56 (b): rates that make the load dearer than its prompt rows
     * (a read of 1 s a position against 1 ms a row): the held checkpoint
     * is skipped before the store reads it, and the prompt computed gives
     * the same answer. Seven skips in a row, then the eighth loads (so a
     * rate measured on a slow moment is measured again). */
    batch_core_kvio_set_rates(bc, 1.0, 1.0, 0.0, 0.001);
    const long long loads1 = atomic_load(&k->loads), skips1 = batch_core_kv_disk_skips(bc);
    for (int i = 0; i < KVIO_PROBE_EVERY_TEST; i++) {
        free(job[3].out);
        core_job(&job[3], &gp[3], &ab[3], 3);
        memset(&st[3], 0, sizeof(st[3]));
        gp[3].stats = &st[3];
        gp[3].kv_store = k;
        gp[3].max_tokens = 4;
        job[3].use_cache = 1;
        job[3].prompt = long_prompt;
        batch_core_reset_caches(bc);
        batch_core_add(bc, &job[3]);
        (void)drive(bc, -1, 2000);
        const int same = batch_core_take_done(bc) == &job[3] &&
                         job[3].out_len == job[0].out_len &&
                         memcmp(job[3].out, job[0].out, job[0].out_len) == 0;
        (void)kvio_stuck(bc);
        if (i == 0)
            TEST_ASSERT(same && atomic_load(&k->loads) == loads1 &&
                            batch_core_kv_disk_skips(bc) == skips1 + 1,
                        "kv I/O: a load dearer than its prompt rows is skipped, same answer");
    }
    TEST_ASSERT(atomic_load(&k->loads) == loads1 + 1 &&
                    batch_core_kv_disk_skips(bc) == skips1 + KVIO_PROBE_EVERY_TEST - 1,
                "kv I/O: the eighth skip in a row loads, so the rates are measured again");
    /* The prompt steps' cost is a line, w a step plus r a row (row 3-56
     * (b) on floki: SmolLM2-1.7B on CUDA, 25 ms plus 0.12 ms a row), so a
     * device's first steps, small or run cold, price a row far above its
     * cost: priced by the average a row, the server there loaded a
     * 740-position checkpoint in 0.43 s that computes in 0.15 s
     * (kvio_pays_tests has the decision on those numbers). Here, through
     * the core at the test parts' size (64 rows a step) and this prompt's
     * ~190 positions, whose load costs 0.13 s: after a cold first step of
     * 64 rows, then 40 and 16, the line the core fits from the two warm
     * steps reads w and r back, 3 steps, 0.09 s, below the load, so the
     * prompt is computed. A slope reaching back to the cold step (row
     * 3-86) would price it at 0.17 s and load. */
    kvio_fit_steps(bc);
    const long long loads3 = atomic_load(&k->loads), skips3 = batch_core_kv_disk_skips(bc);
    kvio_rerun(bc, k, &job[3], &gp[3], &st[3], &ab[3]);
    TEST_ASSERT(atomic_load(&k->loads) == loads3 && batch_core_kv_disk_skips(bc) == skips3 + 1 &&
                    job[3].out_len == job[0].out_len &&
                    memcmp(job[3].out, job[0].out, job[0].out_len) == 0,
                "kv I/O: after a cold first prompt step, the steps' line prices the prompt"
                " below its load: computed, same answer");
    /* One prompt step measured, so no slope: the prompt's bounds (0.16 and
     * 0.6 s, from a cold 16 rows in 52 ms) hold its load (0.9 ms a
     * position to read and as much to write on each part: about 0.5 s),
     * nearer the upper, so computing risks less and it is computed once as
     * the probe. Two requests ask before the probe's steps are noted: the
     * first computes, the second loads (a probe a request would cost up to
     * 0.1 s each while the core runs no step of prompt rows only). */
    batch_core_kvio_set_rates(bc, 0.0009, 0.0009, 0.0, 0.0);
    batch_core_kvio_note_prompt_step(bc, 16, 0.0519);
    const long long loads4 = atomic_load(&k->loads), skips4 = batch_core_kv_disk_skips(bc);
    kvio_prep(&job[3], &gp[3], &st[3], &ab[3], k, long_prompt);
    kvio_prep(&job[1], &gp[1], &st[1], &ab[1], k, long_prompt);
    batch_core_reset_caches(bc);
    batch_core_add(bc, &job[3]);
    batch_core_add(bc, &job[1]);
    (void)drive(bc, -1, 4000);
    int both = 0;
    while (batch_core_take_done(bc)) both++;
    TEST_ASSERT(both == 2 && atomic_load(&k->loads) == loads4 + 1 &&
                    batch_core_kv_disk_skips(bc) == skips4 + 1 &&
                    job[3].out_len == job[0].out_len && job[1].out_len == job[0].out_len &&
                    memcmp(job[3].out, job[0].out, job[0].out_len) == 0 &&
                    memcmp(job[1].out, job[0].out, job[0].out_len) == 0,
                "kv I/O: one prompt step, a load between the bounds: one request computes as"
                " the probe, the next loads, same answers");
    for (int i = 0; i < 4; i++) free(job[i].out);
}

/* A plain thread, while the app's loop runs the store's server: waits for
 * the server, runs the cases on a core over the two parts, then drains
 * the app so xtc_app_run returns. */
static void *kvio_reset_driver(void *arg) {
    KvioRun *r = (KvioRun *)arg;
    xtc_pid_t pid;
    int up = 0;
    for (int i = 0; i < 500 && !up; i++) {
        up = xtc_reg_get(xtc_app_registry(r->app), "kvstore", &pid) == XTC_OK &&
             xtc_reg_get(xtc_app_registry(r->app), KVSTORE_WRITER, &pid) == XTC_OK;
        if (!up) sleep_ms(10);
    }
    TEST_ASSERT(up, "kv I/O reset: the store's server and its writer are up");
    const DvBackendOps *ops[2] = { dv_backend_cpu(), dv_backend_cpu() };
    static const int device[2] = { 0, 1 };
    prefix_cache_init(r->pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = 1; o.max_batch_rows = 64; o.ops = ops; o.part = r->part; o.n_parts = 2;
    o.device = device; o.groups = 1; o.kv_store = r->k;
    BatchCore *bc = up ? batch_core_create(&M.config, &M.weights, M.state, r->pc, NULL,
                                           &M.moe_config, &T, TP, &o)
                       : NULL;
    TEST_ASSERT(bc != NULL, "kv I/O reset: a core over the two parts with a disk store");
    if (bc) kvio_reset_cases(bc, r->k);
    if (bc) kvio_wait_case(bc, r->k, "Name the largest planet.");
    if (bc) kvio_destroy_case(bc, r->k);   /* destroys the core */
    prefix_cache_free(r->pc);
    /* The waiting request again on the pipeline's two groups. */
    prefix_cache_init(r->pc, M.state->max_seq_len);
    o.groups = 2;
    bc = up ? batch_core_create(&M.config, &M.weights, M.state, r->pc, NULL, &M.moe_config, &T,
                                TP, &o)
            : NULL;
    TEST_ASSERT(bc != NULL, "kv I/O wait: a one-slot pipeline over the parts");
    if (bc) kvio_wait_case(bc, r->k, "Which ocean is the largest?");
    batch_core_destroy(bc);
    prefix_cache_free(r->pc);
    o.groups = 1;
    /* Two slots for the split read. */
    prefix_cache_init(r->pc, M.state->max_seq_len);
    o.n_slots = 2;
    bc = up ? batch_core_create(&M.config, &M.weights, M.state, r->pc, NULL, &M.moe_config, &T,
                                TP, &o)
            : NULL;
    TEST_ASSERT(bc != NULL, "kv I/O split: a two-slot core over the parts");
    if (bc) kvio_split_case(bc, r->k);
    batch_core_destroy(bc);
    prefix_cache_free(r->pc);
    xtc_app_drain_report_t rep = XTC_APP_DRAIN_REPORT_INIT;
    (void)xtc_app_shutdown(r->app, 5LL * 1000000000LL, 2LL * 1000000000LL, &rep);
    return NULL;
}

/* batch_core_reset with KV I/O queued on the parts: the store's server as
 * the app's "kvstore" child (as cli_app.c starts it) on a scratch
 * directory, and the cases driven from a plain thread. */
static void kvio_reset_test(DvPart *part[2], PrefixCache *pc) {
    static KvStore k;
    char dir[512];
    snprintf(dir, sizeof(dir), "%s", tn_test_tmp("engine-kvio-XXXXXX"));
    KvioRun r = { part, pc, &k, NULL };
    xtc_app_opts_t ao = XTC_APP_OPTS_INIT;
    ao.no_tuning_check = 1;
    int ok = mkdtemp(dir) != NULL && xtc_app_create(&ao, &r.app) == XTC_OK;
    TEST_ASSERT(ok, "kv I/O reset: a scratch directory and an app");
    if (!ok) return;
    KvDiskModel m;
    kv_disk_model(&m, &M.config, 0x51, 0);
    (void)kvstore_init(&k, dir, 64ULL << 20, &m, 1);
    kvstore_prepare(&k, xtc_app_registry(r.app));
    /* The store's server and its writer (row 3-68), as cli_app.c starts them. */
    xtc_child_spec_t kid[2];
    (void)kvstore_child_specs(&k, NULL, kid);
    pthread_t t;
    ok = xtc_app_start(r.app, kid, 2) == XTC_OK &&
         pthread_create(&t, NULL, kvio_reset_driver, &r) == 0;
    TEST_ASSERT(ok, "kv I/O reset: the store's server and the driving thread start");
    if (ok) {
        (void)xtc_app_run(r.app);
        pthread_join(t, NULL);
    }
    xtc_app_destroy(r.app);
    kvstore_fini(&k);
    (void)tn_test_rmtree(dir);
}

/* The model as two CPU parts (layers [0, k) and [k, n)), each on its own
 * device thread; run 0 with one group, run 1 with the pipeline's two. */
/* Row 3-13: the two-part pipeline with paged parts. The parts hold kv_blocks blocks over
 * their layers and the core's pool hands out those ids (batch_core_paged), so the 8
 * requests' KV is in blocks the parts share; with blocks for fewer than the 8 requests
 * (each takes about 4), admission holds some back until others finish (or preempts).
 * Greedy text must equal one group's (fixed table) for every request. blocks: the parts'
 * count. */
static void paged_pipeline_test(ThreadPool *tp1, PrefixCache *pc, int blocks, const char *what) {
    const DvBackendOps *cpu = dv_backend_cpu();
    const DvBackendOps *ops[2] = { cpu, cpu };
    DvDevice *dev[2] = { NULL, NULL };
    DvPart *part[2] = { NULL, NULL };
    int device[2] = { 0, 1 }, n = M.config.n_layers, k = n / 2;
    char err[256] = "";
    for (int i = 0; i < 2; i++) {
        DvPartSpec spec = { i == 0 ? 0 : k, i == 0 ? k : n, N_PIPE, 256, N_PIPE * 8, NULL, NULL,
                            DV_ATTN_HEAD, NULL, blocks, 0 };
        cpu_backend_set_pool(i == 0 ? TP : tp1);
        dev[i] = cpu->open(0, err, sizeof(err));
        part[i] = dev[i] ? cpu->part_create(dev[i], &M.config, &M.weights, &spec, err, sizeof(err))
                         : NULL;
    }
    TEST_ASSERT(part[0] && part[1] && cpu->kv_blocks(part[0]) == blocks &&
                cpu->kv_blocks(part[1]) == blocks, "paged pipeline: two paged CPU parts");
    prefix_cache_init(pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = N_PIPE; o.max_batch_rows = N_PIPE * 8; o.ops = ops; o.part = part; o.n_parts = 2;
    o.device = device; o.groups = 2;
    TEST_ASSERT(batch_core_paged(&M.moe_config, &o), "paged pipeline: the core pages");
    /* The parts hold 256 positions a sequence, as device_setup's cfg->seq_len says. */
    const int seq_len = M.config.seq_len;
    M.config.seq_len = 256;
    memset(&SH, 0, sizeof(SH));
    SH.cfg = &M.config; SH.w = &M.weights; SH.mc = &M.moe_config; SH.tok = &T; SH.tp = TP;
    SH.slot0 = M.state; SH.slot0_cache = pc;
    SH.core = part[0] && part[1] ? batch_core_create(&M.config, &M.weights, M.state, pc, NULL,
                                                     &M.moe_config, &T, TP, &o) : NULL;
    SH.capacity = N_PIPE;
    SH.max_waiting = 16;
    SH.queue_timeout_s = 120;
    SH.run_exclusive = fake_exclusive;
    SH.device[0] = device_worker_start("cpu0");
    SH.device[1] = device_worker_start("gpu0");
    TEST_ASSERT(SH.core != NULL, "paged pipeline: batch core");
    if (SH.core) {
        TEST_ASSERT(batch_core_kv_block(SH.core) == DV_KV_BLOCK,
                    "paged pipeline: 16-position blocks");
        g_pipe_run = 2;
        g_phase_rc = 2;
        run_app();
        int same_text = 1;
        for (int i = 0; i < N_PIPE; i++)
            same_text &= strcmp(g_pipe_text[0][i], g_pipe_text[2][i]) == 0;
        const long long pre = batch_core_preemptions(SH.core);
        printf("  paged pipeline, %s: %s, %lld preempted\n", what,
               same_text ? "same text" : "text differs", pre);
        TEST_ASSERT(same_text, "paged pipeline: greedy text == one group's, every request");
        TEST_ASSERT_EQ(batch_core_kv_committed(SH.core), 0,
                       "paged pipeline: every block back in the pool");
    }
    for (int d = 0; d < 2; d++) device_worker_stop_join(SH.device[d]);
    engine_shared_fini(&SH);
    batch_core_destroy(SH.core);
    M.config.seq_len = seq_len;
    prefix_cache_free(pc);
    for (int i = 1; i >= 0; i--) {
        if (part[i]) cpu->part_free(part[i]);
        if (dev[i]) (cpu->close)(dev[i]);
    }
}

static void pipeline_phase(PrefixCache *pc) {
    const DvBackendOps *cpu = dv_backend_cpu();
    const DvBackendOps *ops[2] = { cpu, cpu };
    DvDevice *dev[2] = { NULL, NULL };
    DvPart *part[2] = { NULL, NULL };
    int device[2] = { 0, 1 }, n = M.config.n_layers, k = n / 2;
    char err[256] = "";
    /* A pool takes one dispatching thread at a time: part 1, on the other
     * device thread, gets its own. */
    ThreadPool *tp1 = threadpool_create(2);
    for (int i = 0; i < 2; i++) {
        DvPartSpec spec = { i == 0 ? 0 : k, i == 0 ? k : n, N_PIPE, 256, N_PIPE * 8, NULL, NULL,
                             DV_ATTN_HEAD, NULL, 0, 0 };
        cpu_backend_set_pool(i == 0 ? TP : tp1);
        dev[i] = cpu->open(0, err, sizeof(err));
        part[i] = dev[i] ? cpu->part_create(dev[i], &M.config, &M.weights, &spec, err, sizeof(err)) : NULL;
    }
    TEST_ASSERT(part[0] && part[1], "the model as two CPU parts");
    for (g_pipe_run = 0; part[0] && part[1] && g_pipe_run < 2; g_pipe_run++) {
        prefix_cache_init(pc, M.state->max_seq_len);
        BatchCoreOptions o;
        memset(&o, 0, sizeof(o));
        o.n_slots = N_PIPE; o.max_batch_rows = N_PIPE * 8; o.ops = ops; o.part = part; o.n_parts = 2;
        o.device = device; o.groups = g_pipe_run ? 2 : 1;
        memset(&SH, 0, sizeof(SH));
        SH.cfg = &M.config; SH.w = &M.weights; SH.mc = &M.moe_config; SH.tok = &T; SH.tp = TP;
        SH.slot0 = M.state; SH.slot0_cache = pc;
        SH.core = batch_core_create(&M.config, &M.weights, M.state, pc, NULL, &M.moe_config, &T, TP, &o);
        SH.capacity = N_PIPE;
        SH.max_waiting = 16;
        SH.queue_timeout_s = 120;
        SH.run_exclusive = fake_exclusive;
        SH.device[0] = device_worker_start("cpu0");
        SH.device[1] = device_worker_start("gpu0");
        TEST_ASSERT(SH.core != NULL, g_pipe_run ? "batch core with two groups" : "batch core with one group");
        if (SH.core) { g_phase_rc = 2; run_app(); }
        if (g_pipe_run == 1) {
            int64_t ns[2], jobs[2];
            for (int d = 0; d < 2; d++) device_worker_busy(SH.device[d], &ns[d], &jobs[d]);
            TEST_ASSERT(jobs[0] > 0 && jobs[1] > 0, "pipeline: both device threads ran steps");
            /* One request: a lone group runs both parts on gpu0's thread. */
            int64_t j0 = jobs[0];
            g_pipe_n = 1;
            run_app();
            g_pipe_n = N_PIPE;
            device_worker_busy(SH.device[0], &ns[0], &jobs[0]);
            TEST_ASSERT(jobs[0] == j0, "pipeline, one request: no stage hops to cpu0's thread");
            TEST_ASSERT(strcmp(g_pipe_text[1][0], g_pipe_text[0][0]) == 0, "pipeline, one request: same text");
        }
        for (int d = 0; d < 2; d++) device_worker_stop_join(SH.device[d]);
        engine_shared_fini(&SH);
        batch_core_destroy(SH.core);
        prefix_cache_free(pc);
    }
    int same_text = 1;
    for (int i = 0; i < N_PIPE; i++)
        if (strcmp(g_pipe_text[0][i], g_pipe_text[1][i]) != 0) {
            printf("  request %d differs\n    one group: %s\n    pipeline:  %s\n", i, g_pipe_text[0][i],
                   g_pipe_text[1][i]);
            same_text = 0;
        }
    TEST_ASSERT(same_text, "pipeline: greedy text == one group's, every request");
    if (part[0] && part[1]) reset_in_flight_test(part, pc);
    if (part[0] && part[1]) chunk_fail_test(part, pc);
    if (part[0] && part[1]) last_row_test(part, pc);
    if (part[0] && part[1]) greedy_ids_test(part, pc);
    if (part[0] && part[1]) greedy_eos_test(part, pc);
    if (part[0] && part[1]) rebalance_test(part, pc);
    if (part[0] && part[1]) kvio_reset_test(part, pc);
    for (int i = 1; i >= 0; i--) {
        if (part[i]) cpu->part_free(part[i]);
        if (dev[i]) (cpu->close)(dev[i]);
    }
    paged_pipeline_test(tp1, pc, N_PIPE * 256 / DV_KV_BLOCK, "every context's blocks");
    paged_pipeline_test(tp1, pc, 256 / DV_KV_BLOCK, "one context's blocks");
    cow_prefix_test(pc);
    prompt_rows_test(pc);
    swa_blocks_test(pc);

    /* Data mode: two whole-model parts, each a route with N_PIPE slots on
     * its own device thread; route 1 probed 3x slower than route 0. */
    for (int i = 0; i < 2; i++) {
        DvPartSpec spec = { 0, n, N_PIPE, 256, N_PIPE * 8, NULL, NULL, DV_ATTN_HEAD, NULL, 0, 0 };
        cpu_backend_set_pool(i == 0 ? TP : tp1);
        dev[i] = cpu->open(0, err, sizeof(err));
        part[i] = dev[i] ? cpu->part_create(dev[i], &M.config, &M.weights, &spec, err, sizeof(err)) : NULL;
    }
    TEST_ASSERT(part[0] && part[1], "the model twice, as two whole-model CPU parts");
    /* Run 1 staggers the arrivals (one every 40 ms): admissions then run
     * while the routes decode, so pick_route on one route's thread (and
     * the engine's) reads the step-time scales the other route's thread
     * updates (TSan: make test-tsan with test_engine). */
    for (int stagger = 0; part[0] && part[1] && stagger < 2; stagger++) {
        static const int route_part[3] = { 0, 1, 2 }, route_slot[3] = { 0, N_PIPE, 2 * N_PIPE };
        static const double t1[2] = { 0.010, 0.030 }, tn[2] = { 0.020, 0.060 };
        g_pipe_run = 2;
        g_pipe_gap_ms = stagger ? 40 : 0;
        prefix_cache_init(pc, M.state->max_seq_len);
        BatchCoreOptions o;
        memset(&o, 0, sizeof(o));
        o.n_slots = 2 * N_PIPE; o.max_batch_rows = N_PIPE * 8; o.ops = ops; o.part = part; o.n_parts = 2;
        o.device = device; o.groups = 1;
        o.routes = 2; o.route_part = route_part; o.route_slot = route_slot;
        o.route_t1 = t1; o.route_tn = tn; o.route_probe_rows = 8;
        memset(&SH, 0, sizeof(SH));
        SH.cfg = &M.config; SH.w = &M.weights; SH.mc = &M.moe_config; SH.tok = &T; SH.tp = TP;
        SH.slot0 = M.state; SH.slot0_cache = pc;
        SH.core = batch_core_create(&M.config, &M.weights, M.state, pc, NULL, &M.moe_config, &T, TP, &o);
        SH.capacity = N_PIPE;
        SH.max_waiting = 16;
        SH.queue_timeout_s = 120;
        SH.run_exclusive = fake_exclusive;
        SH.device[0] = device_worker_start("cpu0");
        SH.device[1] = device_worker_start("gpu0");
        TEST_ASSERT(SH.core != NULL, "batch core with two routes");
        if (SH.core) { g_phase_rc = 2; run_app(); }
        long long r0 = batch_core_started(SH.core, 0), r1 = batch_core_started(SH.core, 1);
        printf("  data mode%s: route 0 served %lld requests, route 1 %lld\n", stagger ? " (staggered)" : "",
               r0, r1);
        if (!stagger)
            TEST_ASSERT(r0 + r1 == N_PIPE && r0 > r1 && r1 > 0, "data mode: both routes serve, the faster one more");
        else
            TEST_ASSERT(r0 + r1 == N_PIPE, "data mode, staggered arrivals: every request is served");
        for (int d = 0; d < 2; d++) device_worker_stop_join(SH.device[d]);
        engine_shared_fini(&SH);
        batch_core_destroy(SH.core);
        prefix_cache_free(pc);
        same_text = 1;
        for (int i = 0; i < N_PIPE; i++)
            if (strcmp(g_pipe_text[0][i], g_pipe_text[2][i]) != 0) {
                printf("  request %d differs\n    one group: %s\n    data:      %s\n", i, g_pipe_text[0][i],
                       g_pipe_text[2][i]);
                same_text = 0;
            }
        TEST_ASSERT(same_text, stagger ? "data mode, staggered arrivals: greedy text == one group's"
                                       : "data mode: greedy text == one group's, every request");
    }
    g_pipe_gap_ms = 0;
    if (part[0] && part[1]) data_prefix_test(part, pc);
    for (int i = 1; i >= 0; i--) {
        if (part[i]) cpu->part_free(part[i]);
        if (dev[i]) (cpu->close)(dev[i]);
    }
    cpu_backend_set_pool(NULL);
    threadpool_destroy(tp1);
}

/* A fence that signals FENCE_LATE_MS after begin, as a GPU's sync_file
 * does once its step is done: a helper thread writes the pipe and closes
 * its end. Every reader waits for it before closing the read end (the
 * engine's waiter, dv_fence_wait), so the write never meets a closed pipe. */
#define FENCE_LATE_MS 50
static DvBackendOps g_late_ops;

static void *late_signal(void *arg) {
    int fd = (int)(intptr_t)arg;
    struct timespec ts = { 0, FENCE_LATE_MS * 1000000L };
    nanosleep(&ts, NULL);
    char one = 1;
    if (write(fd, &one, 1) != 1) { /* the reader is gone: nothing to wake */ }
    close(fd);
    return NULL;
}

static int late_begin(DvPart *p, const DvStep *s, int *fence_fd) {
    if (dv_backend_cpu()->begin(p, s, fence_fd) != 0) return -1;
    int fds[2];
    pthread_t th;
    if (pipe(fds) != 0) return 0;       /* no fence: the step is done anyway */
    if (pthread_create(&th, NULL, late_signal, (void *)(intptr_t)fds[1]) != 0) {
        close(fds[0]);
        close(fds[1]);
        return 0;
    }
    pthread_detach(th);
    *fence_fd = fds[0];
    return 0;
}

/* Three parts with 2 or 3 groups (ROADMAP 5.6, 2026-11-29: as many
 * groups as stages): every device thread runs steps, the last part's
 * stages go through the engine's fence waiter, every group steps, and the
 * greedy text is one group's. */
static void three_part_run(PrefixCache *pc, const DvBackendOps *const *ops, DvPart *const *part,
                           int groups) {
    const int device[3] = { 0, 1, 2 };
    prefix_cache_init(pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = N_PIPE; o.max_batch_rows = N_PIPE * 8; o.ops = ops; o.part = part; o.n_parts = 3;
    o.device = device; o.groups = groups;
    memset(&SH, 0, sizeof(SH));
    SH.cfg = &M.config; SH.w = &M.weights; SH.mc = &M.moe_config; SH.tok = &T; SH.tp = TP;
    SH.slot0 = M.state; SH.slot0_cache = pc;
    SH.core = batch_core_create(&M.config, &M.weights, M.state, pc, NULL, &M.moe_config, &T, TP,
                                &o);
    SH.capacity = N_PIPE;
    SH.max_waiting = 16;
    SH.queue_timeout_s = 120;
    SH.run_exclusive = fake_exclusive;
    for (int d = 0; d < 3; d++)
        SH.device[d] = device_worker_start(d ? (d == 1 ? "gpu0" : "gpu1") : "cpu0");
    TEST_ASSERT(SH.core != NULL && batch_core_groups(SH.core) == groups,
                "three parts: a pipeline core");
    g_pipe_run = 1;
    g_run_loop = 1;   /* the fence path: the engine's waiter parks on the last part's fences */
    if (SH.core) { g_phase_rc = 2; run_app(); }
    g_run_loop = 0;
    int64_t ns, jobs[3];
    for (int d = 0; d < 3; d++) device_worker_busy(SH.device[d], &ns, &jobs[d]);
    TEST_ASSERT(jobs[0] > 0 && jobs[1] > 0 && jobs[2] > 0,
                "three parts: every device thread ran steps");
    /* Without libxtc's accel support (davros builds it on Linux and
     * FreeBSD) the device thread waits for the fence itself. */
    if (xtc_accel_wait_fence(-1, 0) != XTC_E_NOSYS)
        TEST_ASSERT(atomic_load(&SH.fence_waits) > 0,
                    "three parts: the last part's stages went through the engine's fence waiter");
    int stepped = 0;
    for (int g = 0; SH.core && g < groups; g++) {
        double secs;
        unsigned st = batch_core_steps(SH.core, g, &secs);
        printf("  three parts, %d groups: group %d %u steps, %lld requests started\n", groups, g,
               st, batch_core_started(SH.core, g));
        stepped += st > 0;
    }
    TEST_ASSERT_EQ(stepped, groups, "three parts: every group stepped");
    for (int d = 0; d < 3; d++) device_worker_stop_join(SH.device[d]);
    engine_shared_fini(&SH);
    batch_core_destroy(SH.core);
    prefix_cache_free(pc);
    int same_text = 1;
    for (int i = 0; i < N_PIPE; i++) same_text &= strcmp(g_pipe_text[0][i], g_pipe_text[1][i]) == 0;
    TEST_ASSERT(same_text, "three parts: greedy text == one group's, every request");
}

/* Several GPUs in a row (ROADMAP 5.6, 2026-11-25): three parts, the last
 * two fenced (as two GPUs are) with fences that signal late, each on its
 * own device thread, run as the pipeline (2 and 3 groups) with the engine's fence
 * path. The engine holds one fence at a time, and with two fenced parts
 * one group's middle stage and the other's last would both be in flight:
 * batch_core_run must leave only the last part's stage for the engine (an
 * earlier one is waited for on its device thread), else
 * adopt_submitted_step asserts and the process aborts. Every request
 * finishes with the one-group text. */
static void three_part_phase(PrefixCache *pc) {
    const DvBackendOps *cpu = dv_backend_cpu();
    g_late_ops = *cpu;
    g_late_ops.begin = late_begin;
    const DvBackendOps *ops[3] = { cpu, &g_late_ops, &g_late_ops };
    DvDevice *dev[3] = { NULL, NULL, NULL };
    DvPart *part[3] = { NULL, NULL, NULL };
    ThreadPool *pools[3] = { TP, threadpool_create(2), threadpool_create(2) };
    int n = M.config.n_layers, b[4] = { 0, n / 3, 2 * n / 3, n };
    char err[256] = "";
    for (int i = 0; i < 3; i++) {
        DvPartSpec spec = { b[i], b[i + 1], N_PIPE, 256, N_PIPE * 8, NULL, NULL, DV_ATTN_HEAD,
                            NULL, 0, 0 };
        cpu_backend_set_pool(pools[i]);
        dev[i] = cpu->open(0, err, sizeof(err));
        part[i] = dev[i] ? cpu->part_create(dev[i], &M.config, &M.weights, &spec, err, sizeof(err)) : NULL;
    }
    TEST_ASSERT(part[0] && part[1] && part[2], "the model as three parts, the last two fenced");
    for (int groups = 2; part[0] && part[1] && part[2] && groups <= 3; groups++)
        three_part_run(pc, ops, part, groups);
    for (int i = 2; i >= 0; i--) {
        if (part[i]) cpu->part_free(part[i]);
        if (dev[i]) (cpu->close)(dev[i]);
    }
    cpu_backend_set_pool(NULL);
    threadpool_destroy(pools[1]);
    threadpool_destroy(pools[2]);
}

/* ── A prefill device's wait off the device thread (row 2-09) ────────────── */

/* A prefill part (the davros-openvino module's prefill_begin and
 * prefill_end) that computes the chunk on the CPU at begin, into a
 * RunState of its own, as tests/test_prefill_dev.c's does, and hands the
 * host the chunk's wait (DvHost.wait_offload), as the module does. The
 * wait records whether device thread cpu0 was idle while it ran: the
 * engine takes the wait to its waiter, so the device thread is free for
 * the chunk's duration. A part nobody took the wait from waits in end. */
#define PF_ROWS 32
#define PF_CTX 256    /* the fake device's own KV: the test's prompts are far shorter */
typedef struct {
    RunState         rs;
    SpecBatchScratch sb;
    DvPrefill        cur;
    float           *out, *buf;
    int              host_wait, polls;
    atomic_int       chunks, offloaded, waits, busy_waits;
} FakePf;

static int pf_wait(void *arg, int64_t timeout_ns) {
    FakePf *f = (FakePf *)arg;
    (void)timeout_ns;
    atomic_fetch_add(&f->waits, 1);
    if (!device_worker_idle(SH.device[0])) atomic_fetch_add(&f->busy_waits, 1);
    return ++f->polls % 2 ? 1 : 0;   /* "still running" once, then done */
}

static int pf_begin(DvPart *part, const DvPrefill *s) {
    FakePf *f = (FakePf *)(void *)part;
    const Config *cfg = &M.config;
    const int hd = cfg->dim / cfg->n_heads, n_kv = cfg->n_kv_heads, ms = f->rs.max_seq_len;
    if (s->pos0 + s->n > ms) return 1;   /* past the fake's own KV: the CPU's */
    for (int l = 0; l < cfg->n_layers && s->pos0 > 0; l++)
        for (int v = 0; v < 2; v++) {
            s->kv_get(s->ud, l, v, f->buf, ms);
            float *dst = v ? f->rs.value_cache : f->rs.key_cache;
            for (int h = 0; h < n_kv; h++)
                for (int t = 0; t < s->pos0; t++)
                    memcpy(dst + kv_row(&f->rs, l, h, t, n_kv) * hd,
                           f->buf + ((size_t)h * ms + t) * hd, (size_t)hd * sizeof(float));
        }
    int pos[PF_ROWS];
    RunState *st[PF_ROWS];
    for (int r = 0; r < s->n; r++) { pos[r] = s->pos0 + r; st[r] = &f->rs; }
    if (transformer_forward_multi_rows(NULL, s->x, pos, st, s->n, 0, NULL, cfg, &M.weights, &f->sb,
                                       &M.moe_config, TP, NULL) != TN_OK)
        return -1;
    memcpy(f->out, f->sb.x, (size_t)s->n * cfg->dim * sizeof(float));
    f->cur = *s;
    f->polls = 0;
    f->host_wait = dv_backend_host()->wait_offload(pf_wait, f) == 0;
    return 0;
}

static const float *pf_end(DvPart *part) {
    FakePf *f = (FakePf *)(void *)part;
    const Config *cfg = &M.config;
    const DvPrefill *s = &f->cur;
    const int hd = cfg->dim / cfg->n_heads, n_kv = cfg->n_kv_heads;
    atomic_fetch_add(&f->chunks, 1);
    if (f->host_wait) atomic_fetch_add(&f->offloaded, 1);
    else while (pf_wait(f, 0) == 1) {}
    for (int l = 0; l < cfg->n_layers; l++)
        for (int v = 0; v < 2; v++) {
            const float *src = v ? f->rs.value_cache : f->rs.key_cache;
            for (int h = 0; h < n_kv; h++)
                for (int r = 0; r < s->n; r++)
                    memcpy(f->buf + ((size_t)h * PF_ROWS + r) * hd,
                           src + kv_row(&f->rs, l, h, s->pos0 + r, n_kv) * hd,
                           (size_t)hd * sizeof(float));
            s->kv_put(s->ud, l, v, f->buf, PF_ROWS);
        }
    return f->out;
}

static FakePf g_pf;

/* Four requests through the engine with g_pf as the prefill device, the
 * fence path on (the app's loop): the text equals the sequential text,
 * chunks ran on the device, and every chunk's wait went to the engine's
 * waiter and ran while device thread cpu0 was idle. */
static void prefill_tests(void) {
    static Out seq[N_REQ];
    static BatchReq par[N_REQ];
    sequential(0.0f, seq);
    run_batched(par, 0.0f, 0, -1, 0);
    TEST_ASSERT(same(seq, par, "prefill device"),
                "prefill device: batched text == sequential text");
    int chunks = atomic_load(&g_pf.chunks), waits = atomic_load(&g_pf.waits);
    printf("  prefill device: %d chunks, %d taken by the host, %d wait calls, %d with cpu0 busy\n",
           chunks, atomic_load(&g_pf.offloaded), waits, atomic_load(&g_pf.busy_waits));
    TEST_ASSERT(chunks > 0 && batch_core_prefill_rows(SH.core) > 0,
                "prefill device: chunks ran on it");
    TEST_ASSERT(atomic_load(&g_pf.offloaded) == chunks,
                "prefill device: the host took every chunk's wait");
    TEST_ASSERT(waits >= 2 * chunks && atomic_load(&g_pf.busy_waits) == 0,
                "prefill device: every wait ran while the device thread was free");
    TEST_ASSERT(atomic_load(&SH.fence_waits) == 0,
                "prefill device: davros_gpu_fence_waits_total stays 0");
}

static void prefill_phase(PrefixCache *pc) {
    static DvBackendOps ops;
    memset(&ops, 0, sizeof(ops));
    ops.size = sizeof(ops);
    ops.abi = DV_BACKEND_ABI;
    ops.name = "fakeprefill";
    ops.prefill_begin = pf_begin;
    ops.prefill_end = pf_end;
    memset(&g_pf, 0, sizeof(g_pf));
    const int hd = M.config.dim / M.config.n_heads;
    int ok = run_state_alloc(&g_pf.rs, &M.config, PF_CTX) == TN_OK &&
             spec_batch_scratch_alloc(&g_pf.sb, &M.config, PF_ROWS) == TN_OK;
    if (ok) sw_init(&g_pf.rs.sw, g_pf.rs.max_seq_len, 0);
    g_pf.out = (float *)malloc((size_t)PF_ROWS * M.config.dim * sizeof(float));
    g_pf.buf = (float *)malloc((size_t)M.config.n_kv_heads * PF_CTX * hd * sizeof(float));
    TEST_ASSERT(ok && g_pf.out && g_pf.buf, "a fake prefill part");
    prefix_cache_init(pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = N_REQ; o.max_batch_rows = 64; o.groups = 1;
    o.prefill_ops = &ops; o.prefill_part = (DvPart *)(void *)&g_pf;
    o.prefill_min_rows = 4; o.prefill_max_rows = PF_ROWS;
    memset(&SH, 0, sizeof(SH));
    SH.cfg = &M.config; SH.w = &M.weights; SH.mc = &M.moe_config; SH.tok = &T; SH.tp = TP;
    SH.slot0 = M.state; SH.slot0_cache = pc;
    SH.core = ok ? batch_core_create(&M.config, &M.weights, M.state, pc, NULL, &M.moe_config, &T,
                                     TP, &o)
                 : NULL;
    SH.capacity = N_REQ;
    SH.max_waiting = 16;
    SH.queue_timeout_s = 120;
    SH.run_exclusive = fake_exclusive;
    SH.device[0] = device_worker_start("cpu0");
    TEST_ASSERT(SH.core != NULL, "a CPU batch core with a prefill device");
    g_run_loop = 1;
    if (SH.core) { g_phase_rc = 4; run_app(); }
    g_run_loop = 0;
    device_worker_stop_join(SH.device[0]);
    engine_shared_fini(&SH);
    batch_core_destroy(SH.core);
    prefix_cache_free(pc);
    run_state_free(&g_pf.rs);
    spec_batch_scratch_free(&g_pf.sb);
    free(g_pf.out);
    free(g_pf.buf);
}

/* ── A lost GPU device (row 5-132) ───────────────────────────────────────── */

/* The CPU backend whose g_fail_at-th end (counting from 1, 0: never) fails
 * as a GPU step does, with device_lost answering g_lost_answer; g_lost_asks
 * counts the questions (asked only after a failure). */
static DvBackendOps g_lost_ops;
static atomic_int g_ends, g_fail_at, g_lost_answer, g_lost_asks, g_on_lost;

static float *lost_end(DvPart *p) {
    float *o = dv_backend_cpu()->end(p);
    int k = atomic_fetch_add(&g_ends, 1) + 1;
    return k == atomic_load(&g_fail_at) ? NULL : o;
}

static int lost_device_lost(const DvPart *p) {
    (void)p;
    atomic_fetch_add(&g_lost_asks, 1);
    return atomic_load(&g_lost_answer);
}

/* lost_tests' two requests, and how many of them had their 503 when
 * on_lost ran: none may (--isolate-engine's engine process ends in
 * on_lost, and the server answers and keeps what it still holds). */
static BatchReq *g_lost_req;
static atomic_int g_lost_early;

static void lost_on_lost(EngineShared *sh) {
    (void)sh;
    atomic_fetch_add(&g_on_lost, 1);
    for (int i = 0; g_lost_req && i < 2; i++)
        if (g_lost_req[i].t.job.reject_status == 503) atomic_fetch_add(&g_lost_early, 1);
}

static void lost_tests(void) {
    static BatchReq req[2];
    g_lost_req = req;
    for (int i = 0; i < 2; i++) {
        memset(&req[i], 0, sizeof(req[i]));
        req[i].i = i;
        xtc_proc_spawn(xtc_app_loop(APP), pipe_request, &req[i], NULL, NULL);
    }
    wait_requests(req, 2, "requests on a part that fails");
    int lost = atomic_load(&g_lost_answer);
    if (lost) {
        int all_503 = 1;
        for (int i = 0; i < 2; i++)
            all_503 &= req[i].t.done == 2 && req[i].t.job.reject_status == 503 &&
                       strstr(req[i].t.job.reject_why, "lost; retry the request") != NULL;
        TEST_ASSERT(all_503, "a lost device: every running request gets the retryable 503");
        TEST_ASSERT(atomic_load(&g_on_lost) == 1, "a lost device: on_lost runs once");
        TEST_ASSERT(atomic_load(&g_lost_early) == 0,
                    "a lost device: on_lost runs before any request has its 503");
        /* After it: the engine refuses at once. */
        static BatchReq late;
        memset(&late, 0, sizeof(late));
        late.i = 2;
        xtc_proc_spawn(xtc_app_loop(APP), pipe_request, &late, NULL, NULL);
        wait_requests(&late, 1, "a request after the device was lost");
        TEST_ASSERT(late.t.done == 2 && late.t.job.reject_status == 503,
                    "a lost device: a later request gets the 503 too");
    } else {
        int failed = 0, done = 0;
        for (int i = 0; i < 2; i++) {
            failed += req[i].t.done == 1 && req[i].t.job.stats.finish_reason == GEN_FINISH_ERROR;
            done += req[i].t.done == 1;
        }
        TEST_ASSERT(done == 2 && failed >= 1,
                    "a step error: the step's requests finish with an error (the 500), no 503");
        TEST_ASSERT(atomic_load(&g_on_lost) == 0, "a step error: no on_lost");
        static BatchReq next;
        memset(&next, 0, sizeof(next));
        next.i = 3;
        xtc_proc_spawn(xtc_app_loop(APP), pipe_request, &next, NULL, NULL);
        wait_requests(&next, 1, "a request after a step error");
        TEST_ASSERT(next.t.done == 1 && next.t.job.stats.finish_reason != GEN_FINISH_ERROR &&
                    next.out.pieces > 0, "a step error: the next request is served");
    }
    TEST_ASSERT(atomic_load(&g_lost_asks) >= 1 && atomic_load(&g_lost_asks) <= 2,
                "device_lost is asked only after the failed step");
}

/* Two CPU parts, the second's g_fail_at-th step failing; lost: what its
 * device_lost answers. */
static void lost_run(PrefixCache *pc, const DvBackendOps *const *ops, DvPart *const *part,
                     int lost) {
    const int device[2] = { 0, 1 };
    prefix_cache_init(pc, M.state->max_seq_len);
    BatchCoreOptions o;
    memset(&o, 0, sizeof(o));
    o.n_slots = 2; o.max_batch_rows = 16; o.ops = ops; o.part = part; o.n_parts = 2;
    o.device = device; o.groups = 1;
    memset(&SH, 0, sizeof(SH));
    SH.cfg = &M.config; SH.w = &M.weights; SH.mc = &M.moe_config; SH.tok = &T; SH.tp = TP;
    SH.slot0 = M.state; SH.slot0_cache = pc;
    SH.core = batch_core_create(&M.config, &M.weights, M.state, pc, NULL, &M.moe_config, &T, TP,
                                &o);
    SH.capacity = 2;
    SH.max_waiting = 16;
    SH.queue_timeout_s = 120;
    SH.run_exclusive = fake_exclusive;
    SH.on_lost = lost_on_lost;
    SH.device[0] = device_worker_start("cpu0");
    SH.device[1] = device_worker_start("gpu0");
    atomic_store(&g_ends, 0);
    atomic_store(&g_fail_at, 3);   /* the prompt step and a decode step ran */
    atomic_store(&g_lost_answer, lost);
    atomic_store(&g_lost_asks, 0);
    atomic_store(&g_on_lost, 0);
    atomic_store(&g_lost_early, 0);
    TEST_ASSERT(SH.core != NULL, "a lost device: a two-part core");
    if (SH.core) { g_phase_rc = 3; run_app(); }
    for (int d = 0; d < 2; d++) device_worker_stop_join(SH.device[d]);
    engine_shared_fini(&SH);
    batch_core_destroy(SH.core);
    prefix_cache_free(pc);
}

static void lost_phase(PrefixCache *pc) {
    const DvBackendOps *cpu = dv_backend_cpu();
    g_lost_ops = *cpu;
    g_lost_ops.end = lost_end;
    g_lost_ops.device_lost = lost_device_lost;
    const DvBackendOps *ops[2] = { cpu, &g_lost_ops };
    DvDevice *dev[2] = { NULL, NULL };
    DvPart *part[2] = { NULL, NULL };
    ThreadPool *tp1 = threadpool_create(2);
    int n = M.config.n_layers, b[3] = { 0, n / 2, n };
    char err[256] = "";
    for (int i = 0; i < 2; i++) {
        DvPartSpec spec = { b[i], b[i + 1], 2, 256, 16, NULL, NULL, DV_ATTN_HEAD, NULL, 0, 0 };
        cpu_backend_set_pool(i == 0 ? TP : tp1);
        dev[i] = cpu->open(0, err, sizeof(err));
        part[i] = dev[i] ? cpu->part_create(dev[i], &M.config, &M.weights, &spec, err,
                                            sizeof(err))
                         : NULL;
    }
    TEST_ASSERT(part[0] && part[1], "the model as two CPU parts, the second failing");
    for (int lost = 0; part[0] && part[1] && lost < 2; lost++) lost_run(pc, ops, part, lost);
    for (int i = 1; i >= 0; i--) {
        if (part[i]) cpu->part_free(part[i]);
        if (dev[i]) (cpu->close)(dev[i]);
    }
    cpu_backend_set_pool(NULL);
    threadpool_destroy(tp1);
}

int main(void) {
    setvbuf(stdout, NULL, _IONBF, 0);
    printf("=== engine (libxtc) ===\n");
    davros_rt_init();
    memset(&SH, 0, sizeof(SH));
    SH.capacity = 1;
    SH.queue_timeout_s = 120;
    SH.run_exclusive = fake_exclusive;
    prompt_store_init(&g_ps, 1 << 20, 2);
    SH.pstore = &g_ps;
    SH.device[0] = device_worker_start("test");
    g_phase_rc = 0;
    run_app();
    device_worker_stop_join(SH.device[0]);
    engine_shared_fini(&SH);

    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path || !*path) path = "models/smollm2-q8_0.gguf";
    FILE *f = fopen(path, "rb");
    if (!f) printf("  (no model at %s; set DAVROS_TEST_MODEL) batched tests skipped\n", path);
    else {
        fclose(f);
        tn_simd_init();
        TP = threadpool_create(4);
        memset(&M, 0, sizeof(M));
        memset(&T, 0, sizeof(T));
        have_model = load_gguf_model(&M, path, true, 0, TP, false) == TN_OK &&
                     batch_core_supported(&M.weights, &M.moe_config) &&
                     tokenizer_load_from_gguf(&T, &M.gguf_hdr) == TN_OK;
        if (!have_model) printf("  (model %s not usable for batching) skipped\n", path);
        else {
            static PrefixCache pc;
            memset(&pc, 0, sizeof(pc));
            prefix_cache_init(&pc, M.state->max_seq_len);
            /* Two slots for four requests, small rows and a budget that
             * fits about one request: requests wait, idle slots give KV back. */
            BatchCoreOptions o;
            memset(&o, 0, sizeof(o));
            o.n_slots = 2; o.max_batch_rows = 8; o.kv_budget_tokens = 64; o.groups = 1;
            memset(&SH, 0, sizeof(SH));
            SH.cfg = &M.config; SH.w = &M.weights; SH.mc = &M.moe_config; SH.tok = &T; SH.tp = TP;
            SH.slot0 = M.state; SH.slot0_cache = &pc;
            SH.core = batch_core_create(&M.config, &M.weights, M.state, &pc, NULL, &M.moe_config, &T, TP, &o);
            SH.capacity = 2;
            SH.max_waiting = 16;
            /* Four requests on two slots: the last waits for a whole
             * request, which under ASan on a slow core (riscv64 at
             * rv64gc) passes 120 s.  Bounded by REQ_WAIT_NS instead. */
            SH.queue_timeout_s = (int)(REQ_WAIT_NS / 1000000000LL);
            SH.run_exclusive = fake_exclusive;
            SH.device[0] = device_worker_start("cpu0");
            TEST_ASSERT(SH.core != NULL, "batch core with 2 slots, 8-row steps, 64-token budget");
            if (SH.core) { g_phase_rc = 1; run_app(); }
            device_worker_stop_join(SH.device[0]);
            engine_shared_fini(&SH);
            batch_core_destroy(SH.core);
            prefix_cache_free(&pc);
            pipeline_phase(&pc);
            three_part_phase(&pc);
            lost_phase(&pc);
            prefill_phase(&pc);
        }
        if (T.vocab_size) tokenizer_free(&T);
        loaded_model_free(&M);
        threadpool_destroy(TP);
    }
    davros_rt_shutdown();
    TEST_SUMMARY();
}
