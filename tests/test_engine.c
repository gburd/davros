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
#include "runtime/xtc_rt.h"
#include "cli/model_load.h"
#include "threading/thread_pool.h"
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
        int down = xtc_down_decode_ex(msg, sz, &di) == XTC_OK && xtc_pid_eq(di.pid, pid);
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
    } else if (g_phase_rc == 1) {
        RUN_TEST(batched_tests);
    } else if (g_phase_rc == 3) {
        RUN_TEST(lost_tests);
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
        if (!ran) return 0;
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
    for (int i = 0; i < 3; i++) free(job[i].out);
    batch_core_destroy(bc);
    prefix_cache_free(pc);
}

/* The model as two CPU parts (layers [0, k) and [k, n)), each on its own
 * device thread; run 0 with one group, run 1 with the pipeline's two. */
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
                             DV_ATTN_HEAD };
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
    if (part[0] && part[1]) rebalance_test(part, pc);
    for (int i = 1; i >= 0; i--) {
        if (part[i]) cpu->part_free(part[i]);
        if (dev[i]) (cpu->close)(dev[i]);
    }

    /* Data mode: two whole-model parts, each a route with N_PIPE slots on
     * its own device thread; route 1 probed 3x slower than route 0. */
    for (int i = 0; i < 2; i++) {
        DvPartSpec spec = { 0, n, N_PIPE, 256, N_PIPE * 8, NULL, NULL, DV_ATTN_HEAD };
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
        DvPartSpec spec = { b[i], b[i + 1], N_PIPE, 256, N_PIPE * 8, NULL, NULL, DV_ATTN_HEAD };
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

static void lost_on_lost(EngineShared *sh) {
    (void)sh;
    atomic_fetch_add(&g_on_lost, 1);
}

static void lost_tests(void) {
    static BatchReq req[2];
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
        DvPartSpec spec = { b[i], b[i + 1], 2, 256, 16, NULL, NULL, DV_ATTN_HEAD };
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
        }
        if (T.vocab_size) tokenizer_free(&T);
        loaded_model_free(&M);
        threadpool_destroy(TP);
    }
    davros_rt_shutdown();
    TEST_SUMMARY();
}
