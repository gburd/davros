/*
 * engine/engine.c — see engine/engine.h.
 *
 * Every field of EngineShared below the "Published" line, every EngineJob
 * that is admitted, and the batch core are touched only by the engine proc,
 * except:
 *   - while a device job runs, the device thread owns the job(s) it runs (and
 *     the batch core); the engine only sets job->cancel;
 *   - engine_job_piece() runs on the device thread for exclusive jobs.
 * The device hand-off (mutex in device_worker_submit, then xtc_send of the
 * completion) orders the two sides.
 */
#include "core/log.h"
#include "engine/engine.h"
#include "runtime/rt_stats.h"

#include <xtc_accel.h>
#include <xtc_app.h>
#include <xtc_blocking.h>
#include <xtc_dump.h>
#include <xtc_inject.h>
#include <xtc_sim.h>

#include <unistd.h>

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "core/compat.h"

/* Planted bugs for the deterministic-simulation test (tests/dst_engine.c,
 * `make check-dst`): a build with -DDAVROS_DST_INJECT_BUG=n turns on bug n,
 * and the simulation must catch it within a bounded number of seeds. In
 * every other build each test below is the constant 0. */
#if defined(DAVROS_DST_INJECT_BUG)
#  define DAVROS_DST_BUG(n) ((DAVROS_DST_INJECT_BUG) == (n))
#else
#  define DAVROS_DST_BUG(n) 0
#endif
#define DST_BUG_GRANT_SKIPS_HEAD   1   /* grant() starts the second queued job before the first */
#define DST_BUG_CANCEL_NO_ANSWER   2   /* a cancelled queued job is never handed back */
#define DST_BUG_RESTART_DROPS_RUN  3   /* a restart forgets to answer running jobs */
#define DST_BUG_UNITS_LEAK         4   /* finishing a job does not return its units */
#define DST_BUG_GROUP_TWICE        5   /* a group is submitted while a device job runs it */
#define DST_BUG_FLUSH_RUNNING      6   /* pieces are taken from a group a device job runs */
#define DST_BUG_ROOM_IGNORED       8   /* a ROOM message does not resend the waiting hand-backs */
#define DST_BUG_FENCE_SKIPPED      9   /* a GPU stage in flight is collected without its fence */
#define DST_BUG_KICK_PER_CALL     10   /* kick_device rotates its first group per call, not per submit */
#define DST_BUG_PRIORITY_IGNORED  11   /* queue_push appends at the tail whatever the priority */
#define DST_BUG_TWO_GROUPS        12   /* kick_device tries groups 0 and 1 only (N groups, 5.6) */
#define DST_BUG_PROGRESS_IGNORED  13   /* the hang watchdog times an exclusive job from submit */
#define DST_BUG_LOAD_DROPPED      15   /* a checkpoint read is dropped: its job never re-added */

/* Decision sites (ROADMAP Stage 2.6, 2026-11-11). Each is an xtc_inject
 * point (tests attach a callback: a fault, a delay, a kill of this proc) and
 * an xtc_sim buggify site: under the deterministic simulation, a seeded
 * coin per run takes the pessimal branch, which is always legal here:
 *   davros.engine.admit    a request that could start now is queued instead
 *   davros.engine.grant    the queue is not granted on this pass (the next
 *                          message or deadline grants it)
 *   davros.engine.deliver  a finished job's hand-back is treated as a full
 *                          mailbox and resent on the ROOM message
 *   davros.engine.recover  a restart waits one more device-idle poll
 * A buggify decision holds for the whole run, so a site takes the pessimal
 * branch on every other reach (the engine must still make progress).
 * Outside simulation xtc_sim_buggify is 0 and the points cost one atomic
 * load each. */
static int decision_site(const char *name, unsigned *flip) {
    XTC_INJECTION_POINT(name);
    return XTC_SIM_BUGGIFY(name) && ((*flip)++ & 1u) == 0;
}

/* An unsent backlog above this cancels the job: the client is not reading. */
#define ENGINE_SLOW_CLIENT_BYTES (1u << 20)

/* How long engine_admit waits for room to send its wake (see there). */
#define ENGINE_ADMIT_WAIT_NS (1000LL * 1000 * 1000)
/* An engine_admit wait longer than this is counted (EngineShared.admit_waits). */
#define ENGINE_ADMIT_SLOW_NS (10LL * 1000 * 1000)
/* Encoder jobs that start together, at most (gather_riders). */
#define ENGINE_ENCODER_GROUP 64

/* Lives in EngineShared.state, so it survives an engine restart. */
/* A batch core job (device thread d): batch_core_run for group g. With
 * may_fence, a GPU stage it begins is left in flight and its fence comes
 * back in fence (in_flight 1); the engine reads cs after the DONE. */
typedef struct { BatchCore *core; int g, d, may_fence, in_flight; DvFence fence; } CoreSubmit;

typedef struct EngineState {
    EngineShared *sh;
    int           incarnation;     /* engine_main runs so far */
    int           recovering;      /* restarted; waiting for the device to go idle */
    int           lost;            /* a GPU device was lost: refuse everything (5-132) */
    void         *cur_msg;         /* being handled; freed by the next incarnation if we die */
    EngineJob    *jobs;            /* every admitted job (queued, running, finishing) */
    EngineJob    *q_head, *q_tail; /* queued jobs: by priority, FIFO within one */
    int           n_waiting;
    int           in_use;
    /* --max-queued-tokens: the prompt backlog (EngineJob.prompt_tokens of the
     * jobs with `backlog` set), and its measured drain rate: prompt tokens
     * that left it over the time it was not empty. */
    long long     backlog_tokens;
    long long     drained_tokens;
    int64_t       backlog_busy_ns, backlog_since;
    EngineJob    *exclusive;       /* granted exclusive job, NULL if none */
    EngineJob    *running_exclusive;
    /* Each device's job (EngineShared.device): one at a time per device. */
    struct {
        int       busy;            /* submitted; its DONE not handled yet */
        int       kind;            /* DJ_* */
        int       group;           /* DJ_CORE: the batch core group it runs */
        int64_t   since;           /* xtc_clock_mono at submit (hang watchdog) */
        uint64_t  tag;             /* ENGINE_TAG(seq, device) */
    } dev[ENGINE_MAX_DEVICES];
    int           grp_busy[BATCH_CORE_MAX_GROUPS];   /* a device job runs the batch core group */
    unsigned      kick_first;      /* kick_device: the group tried first (after the last submitted) */
    unsigned      grp_steps[BATCH_CORE_MAX_GROUPS];  /* the group's steps observed (metrics) */
    unsigned      pred_steps;      /* steps toward the auto prediction line (auto_mode) */
    double        pred_secs;       /* their seconds */
    int           hang_reported;
    int64_t       hang_due;        /* the hang deadline found past (check_hang), or 0 */
    int           hang_looks;      /* looks for its end taken since */
    size_t        hang_mail;       /* messages of the last look still to read */
    unsigned      bug_flip[4];     /* decision_site alternation (simulation only) */
    int           grant_skipped;   /* a decision site deferred grant(): retry at once */
    EngineJob    *admitting;       /* taken from sh->inbox, not yet admitted (drain_inbox) */
    int           pressure;        /* ENGINE_MEM_PRESSURE seen: drop the prompt store when idle */
    int           submit_failed;   /* the device refused work (busy, or a full queue): retry */
    xtc_pid_t     sync_to;         /* link_child: owed a sync_started() before the next step */
    uint32_t      sync_seq;        /* the last sync asked for */
    int           tag_seq;         /* sequence part of the last tag */
    int           core_jobs;       /* batched jobs handed to the core, not done */
    EngineJob    *core_pending;    /* granted batched jobs not yet added to the core */
    int           room_retry;      /* a hand-back could not ask for ROOM: retry on the next pass */
    int           shutdown;
    /* GPU fence path (EngineShared.loop): a device job that began a GPU
     * stage reports DONE with the stage in flight; the engine hands the
     * fence to the waiter proc; on ENGINE_FENCE_DONE the group's next
     * device job collects the stage (batch_core_next says where). One
     * fence at a time: only the last part's stage is left in flight (a
     * GPU part before it is waited for on its own device thread), and one
     * group's step holds a part at a time. */
    int           fence_pending;   /* a group's stage is in flight; fence valid */
    DvFence       fence;           /* owned here: released after the waiter is done with it */
    int           fence_sent;      /* the waiter has it */
    int           fence_group;     /* the group whose stage it is */
    int           fence_dev;       /* the device that began it */
    uint64_t      fence_tag;       /* that device job's tag (EngineFenceMsg.tag) */
    int64_t       fence_since;     /* that job's submit, or a late read of its DONE (watchdog) */
    xtc_pid_t     waiter;          /* fence waiter proc (this incarnation's), or none */
    uint64_t      fence_waits;     /* GPU steps whose completion came through a fence */
    /* Device idle with work waiting (davros_device_idle_with_work_*): set
     * when the engine finds the device idle while it has work for it, read
     * when it next submits. */
    int64_t       idle_since[ENGINE_MAX_DEVICES];   /* xtc_clock_mono, or 0 */
    /* Each device's core job, one at a time per device. Here, not in a
     * file-scope array, because every engine of --engines N has its own
     * cpu0. */
    CoreSubmit    core_submit[ENGINE_MAX_DEVICES];
    /* Batched jobs out for their checkpoint reads (batch_core_take_fetch),
     * linked by qnext, and the reads not yet delivered (fetch_main); the
     * shutdown waits for the reads. */
    EngineJob    *fetching;
    int           fetches_out;
    /* Jobs whose reads wait for room under the store's read_cap
     * (start_fetches), oldest first, linked by qnext. */
    EngineJob    *fetch_wait, *fetch_wait_tail;
} Engine;

/* A device job's tag: a sequence number and the device it ran on, so a
 * DeviceDone says which device finished. */
#define ENGINE_TAG(seq, dev)  (((uint64_t)(seq) << 5) | (uint64_t)(dev))
#define ENGINE_TAG_DEVICE(t)  ((int)((t) & 31u))

/* What a device job runs. */
enum { DJ_NONE = 0, DJ_EXCLUSIVE, DJ_CORE };

/* A fault while the job list or queue is half-linked cannot be unwound: the
 * next incarnation would walk a torn list. Inside these sections libxtc's
 * fault guard aborts the process instead of containing the fault. */
#define CRIT_BEGIN() xtc_proc_critical_enter()
#define CRIT_END()   xtc_proc_critical_leave()

/* ── Sending to requests ──────────────────────────────────────────────── */

static int send_job_msg(xtc_pid_t to, uint8_t kind, EngineJob *job) {
    EngineJobMsg m = { kind, job };
    return xtc_send(to, &m, sizeof(m));
}

/* Sends pending NUL-separated pieces as one ENGINE_PIECES message. On a full
 * mailbox the bytes stay buffered (the next flush retries). Returns the send
 * result (XTC_OK when nothing was pending). */
static int flush_pieces(const EngineJob *job, char **buf, size_t *len) {
    if (*len == 0) return XTC_OK;
    const size_t head = job->eng && job->eng->link_child ? 1 + sizeof(job->link_id) : 1;
    char *m = (char *)xtc_malloc(*len + head);
    if (!m) return XTC_E_NOMEM;
    m[0] = ENGINE_PIECES;
    if (head > 1) memcpy(m + 1, &job->link_id, sizeof(job->link_id));
    memcpy(m + head, *buf, *len);
    int rc = xtc_send_owned(job->requester, m, *len + head);
    if (rc != XTC_OK) { xtc_free(m); return rc; }
    *len = 0;
    return XTC_OK;
}

static int append(char **buf, size_t *len, size_t *cap, const char *data, size_t n) {
    if (*len + n > *cap) {
        size_t c = *cap ? *cap * 2 : 1024;
        while (c < *len + n) c *= 2;
        char *nb = (char *)realloc(*buf, c);
        if (!nb) return -1;
        *buf = nb;
        *cap = c;
    }
    memcpy(*buf + *len, data, n);
    *len += n;
    return 0;
}

int engine_job_piece(EngineJob *job, const char *piece) {
    if (atomic_load(&job->cancel)) return 1;
    if (!piece) return 0;
    if (append(&job->ex_out, &job->ex_len, &job->ex_cap, piece, strlen(piece) + 1) != 0 ||
        job->ex_len > ENGINE_SLOW_CLIENT_BYTES) {
        atomic_store(&job->cancel, 1);
        return 1;
    }
    (void)flush_pieces(job, &job->ex_out, &job->ex_len);
    return 0;
}

int engine_job_cancelled(EngineJob *job) { return atomic_load(&job->cancel) != 0; }

void engine_job_progress(EngineJob *job) {
    atomic_store(&job->progress_ns, (long long)xtc_clock_mono());
}

void engine_job_limit_run(EngineJob *job, int step_timeout_s) {
    job->run_deadline_ns = step_timeout_s > 0 ? xtc_clock_mono() + (int64_t)step_timeout_s * 500000000LL : 0;
}

int engine_job_should_stop(EngineJob *job) {
    if (atomic_load(&job->cancel)) return ENGINE_STOP_CANCELLED;
    if (job->run_deadline_ns && xtc_clock_mono() > job->run_deadline_ns) return ENGINE_STOP_DEADLINE;
    return 0;
}

/* ── Job list and queue ───────────────────────────────────────────────── */

static void list_push(Engine *e, EngineJob *job) {
    CRIT_BEGIN();
    job->next = e->jobs;
    e->jobs = job;
    CRIT_END();
}

static void list_remove(Engine *e, EngineJob *job) {
    CRIT_BEGIN();
    for (EngineJob **pp = &e->jobs; *pp; pp = &(*pp)->next)
        if (*pp == job) { *pp = job->next; job->next = NULL; break; }
    CRIT_END();
}

static void queue_remove(Engine *e, EngineJob *job) {
    CRIT_BEGIN();
    EngineJob *prev = NULL;
    for (EngineJob *it = e->q_head; it; prev = it, it = it->qnext) {
        if (it != job) continue;
        if (prev) prev->qnext = it->qnext; else e->q_head = it->qnext;
        if (e->q_tail == it) e->q_tail = prev;
        job->qnext = NULL;
        job->queued = 0;
        e->n_waiting--;
        break;
    }
    CRIT_END();
}

/* Queues job after every job of its priority or a lower value (vLLM's
 * order: a lower "priority" starts first), so the queue stays sorted and
 * FIFO within one priority. Requests that all leave priority at 0 queue as
 * a plain FIFO, walking nothing (the tail check). */
static void queue_push(Engine *e, EngineJob *job) {
    CRIT_BEGIN();
    job->queued = 1;
    job->qnext = NULL;
    EngineJob *prev = NULL;
    if (e->q_tail && (e->q_tail->priority <= job->priority || DAVROS_DST_BUG(DST_BUG_PRIORITY_IGNORED)))
        prev = e->q_tail;
    else
        for (EngineJob *it = e->q_head; it && it->priority <= job->priority; it = it->qnext) prev = it;
    job->qnext = prev ? prev->qnext : e->q_head;
    if (prev) prev->qnext = job; else e->q_head = job;
    if (!job->qnext) e->q_tail = job;
    e->n_waiting++;
    CRIT_END();
}

/* 1 when no device job runs and no GPU stage is in flight. */
static int device_quiet(const Engine *e) {
    for (int d = 0; d < ENGINE_MAX_DEVICES; d++)
        if (e->dev[d].busy) return 0;
    return !e->fence_pending;
}

static void publish(Engine *e) {
    atomic_store(&e->sh->recovering, e->recovering);
    atomic_store(&e->sh->in_use, e->in_use);
    atomic_store(&e->sh->waiting, e->n_waiting);
    atomic_store(&e->sh->queued_tokens, e->backlog_tokens);
    /* The positions the core holds: read off it while no device job runs,
     * else as its planning thread last noted them (a step old at most). A
     * device runs whenever jobs do, so the first alone would publish the
     * last idle count, 0, for as long as the engine is busy. */
    if (e->sh->core)
        atomic_store(&e->sh->kv_committed,
                     device_quiet(e) ? batch_core_kv_committed(e->sh->core)
                                     : batch_core_kv_held(e->sh->core));
}

/* The engine's piece buffer; released before the job leaves the engine. */
static void release_out(EngineJob *job) {
    free(job->ex_out);
    job->ex_out = NULL;
    job->ex_len = job->ex_cap = 0;
    free(job->core.out);
    job->core.out = NULL;
    job->core.out_len = job->core.out_cap = 0;
}

static void free_job(EngineJob *job) {
    release_out(job);
    if (job->free_fn) job->free_fn(job);
}

/* Delivers a finished job: remaining pieces first, then DONE / REJECTED,
 * after which the request owns it again. A full mailbox keeps it here for a
 * retry; a requester that no longer exists means the engine frees it.
 * Returns 1 when the job left the engine. */
static int deliver(Engine *e, EngineJob *job) {
    if (job->orphaned) { list_remove(e, job); free_job(job); return 1; }
    if (decision_site("davros.engine.deliver", &e->bug_flip[0])) return 0;   /* as if its mailbox were full */
    int rc = flush_pieces(job, &job->ex_out, &job->ex_len);
    if (rc == XTC_OK) {
        list_remove(e, job);
        /* Freed first: once DONE / REJECTED is sent, the request owns the job. */
        char *keep = job->ex_out; size_t kcap = job->ex_cap;
        char *keep_core = job->core.out; size_t kcc = job->core.out_cap;
        job->ex_out = NULL; job->ex_cap = 0;
        job->core.out = NULL; job->core.out_cap = 0;
        rc = send_job_msg(job->requester, job->hb_kind, job);
        if (rc == XTC_OK) { free(keep); free(keep_core); return 1; }
        job->ex_out = keep; job->ex_cap = kcap;
        job->core.out = keep_core; job->core.out_cap = kcc;
        list_push(e, job);                /* not delivered: keep it */
    }
    if (rc == XTC_E_AGAIN || rc == XTC_E_NOMEM) return 0;
    /* fallthrough: the requester is gone */
    list_remove(e, job);                  /* the request proc is gone */
    free_job(job);
    return 1;
}

/* Delivers a finished job, or asks libxtc for one ROOM message when its
 * requester's mailbox has room again (xtc_send_notify); on_room resends.
 * One notification per job at a time. A requester that died meanwhile is
 * XTC_E_INVAL here: its DOWN orphans the job, and deliver frees it then. */
static void deliver_or_wait(Engine *e, EngineJob *job) {
    if (deliver(e, job) || job->room_ref) return;
    int rc = xtc_send_notify(job->requester, &job->room_ref);
    if (rc != XTC_OK) job->room_ref = 0;
    if (rc != XTC_OK && rc != XTC_E_INVAL) e->room_retry = 1;   /* out of memory: poll for it */
}

/* ── The prompt backlog (--max-queued-tokens, ROADMAP 3.6) ──────────────
 * A job with prompt_tokens joins the backlog at admission and leaves it
 * once its prompt has run (backlog_leave: a batched job's session is past
 * its prompt, an exclusive job finished) or it leaves the engine. The time
 * the backlog is not empty is accumulated, so drained / busy time is the
 * rate prompts leave it, which a refusal's Retry-After is derived from. */

/* Accumulates the time the backlog was not empty up to now. */
static void backlog_tick(Engine *e, int64_t now) {
    if (e->backlog_tokens > 0 && e->backlog_since) e->backlog_busy_ns += now - e->backlog_since;
    e->backlog_since = now;
}

static void backlog_join(Engine *e, EngineJob *job) {
    if (job->prompt_tokens <= 0 || job->backlog) return;
    backlog_tick(e, xtc_clock_mono());
    job->backlog = 1;
    e->backlog_tokens += job->prompt_tokens;
}

/* drained: its prompt ran (counted towards the rate); else it left unrun.
 * NB: every way a job leaves the engine passes here (hand_back), so a job
 * is never counted twice, also when a restart admits it again. */
static void backlog_leave(Engine *e, EngineJob *job, int drained) {
    if (!job->backlog) return;
    backlog_tick(e, xtc_clock_mono());
    job->backlog = 0;
    e->backlog_tokens -= job->prompt_tokens;
    if (e->backlog_tokens < 0) e->backlog_tokens = 0;
    if (drained) e->drained_tokens += job->prompt_tokens;
}

/* Seconds until the backlog would have drained at the measured rate,
 * ceil(backlog / rate) within 1..60; 1 before anything drained. */
static int backlog_retry_after(const Engine *e) {
    if (e->drained_tokens <= 0 || e->backlog_busy_ns <= 0) return 1;
    double rate = (double)e->drained_tokens * 1e9 / (double)e->backlog_busy_ns;
    double s = (double)e->backlog_tokens / rate;
    return s < 1.0 ? 1 : s > 60.0 ? 60 : (int)(s + 0.999999);
}

/* The job is finished; hand it back to its request (now or on ROOM). */
static void hand_back(Engine *e, EngineJob *job, uint8_t kind) {
    backlog_leave(e, job, 0);   /* a job that leaves unrun (finish_job counts its own) */
    job->finishing = 1;
    job->hb_kind = kind;
    deliver_or_wait(e, job);
}

/* Resends the finished jobs of `pid` (every requester's with pid NONE)
 * whose hand-back is waiting for room. `ref` is the answered notification:
 * only the job that asked for it may ask again, and the requester's other
 * jobs keep theirs, so a request with several choices holds at most one
 * notification per choice (0: none answered, the out-of-memory poll). */
static void resend_finished(Engine *e, xtc_pid_t pid, uint64_t ref) {
    for (EngineJob *j = e->jobs; j; ) {
        EngineJob *nx = j->next;
        if (j->finishing && (xtc_pid_is_none(pid) || xtc_pid_eq(j->requester, pid))) {
            if (ref && j->room_ref == ref) j->room_ref = 0;
            deliver_or_wait(e, j);
        }
        j = nx;
    }
}

static void reject(Engine *e, EngineJob *job, int status, const char *why) {
    job->reject_status = status;
    job->reject_why = why;
    hand_back(e, job, ENGINE_REJECTED);
}

/* Refuses job with 503 when the prompt backlog is at --max-queued-tokens.
 * The message names the numbers the decision used, never the prompt.
 * Returns 1 when refused. */
static int backlog_refuse(Engine *e, EngineJob *job) {
    long long cap = e->sh->max_queued_tokens;
    if (cap <= 0 || job->prompt_tokens <= 0 || e->backlog_tokens < cap) return 0;
    int s = backlog_retry_after(e);
    double rate = e->backlog_busy_ns > 0
                ? (double)e->drained_tokens * 1e9 / (double)e->backlog_busy_ns : 0;
    snprintf(job->reject_buf, sizeof(job->reject_buf),
             "The prompt backlog is full (%lld queued prompt tokens, --max-queued-tokens %lld, "
             "about %.0f tokens/s); retry the request in %d s", e->backlog_tokens, cap, rate, s);
    job->retry_after_s = s;
    reject(e, job, 503, job->reject_buf);
    return 1;
}

static void report_positions(Engine *e) {
    int pos = 1;
    for (EngineJob *it = e->q_head; it; it = it->qnext, pos++) {
        if (it->last_position == pos) continue;
        it->last_position = pos;
        EngineQueuedMsg m = { ENGINE_QUEUED, it, pos };
        (void)xtc_send(it->requester, &m, sizeof(m));   /* informational */
    }
}

/* EngineJob.admit_seq and grant_seq, across incarnations; atomic because
 * the engines of --engines N share it (each engine's order stays monotonic). */
static atomic_llong g_job_seq;

/* An encoder job starts with the encoder jobs queued right behind it, at
 * most ENGINE_ENCODER_GROUP in all (ROADMAP 3.21): they leave the queue in
 * order, each is told STARTED, and they ride on head's run_exclusive call,
 * which runs their sequences in shared encoder passes. A rider holds no
 * units (head holds them all, as an exclusive job does) and finishes with
 * head's DONE. The queue's order is kept: the group is the queue's head. */
static void gather_riders(Engine *e, EngineJob *head) {
    EngineJob **tail = &head->ride;
    int n = 1;
    while (e->q_head && e->q_head->kind == ENGINE_JOB_ENCODER && n < ENGINE_ENCODER_GROUP) {
        EngineJob *r = e->q_head;
        queue_remove(e, r);
        r->started = 1;
        r->units = 0;
        r->grant_seq = atomic_fetch_add(&g_job_seq, 1) + 1;
        r->ride = NULL;
        (void)send_job_msg(r->requester, ENGINE_STARTED, r);
        if (e->sh->link_child) e->sync_to = r->requester;
        *tail = r;
        tail = &r->ride;
        n++;
    }
}

static void start_job(Engine *e, EngineJob *job) {
    job->started = 1;
    job->grant_seq = atomic_fetch_add(&g_job_seq, 1) + 1;
    e->in_use += job->units;
    (void)send_job_msg(job->requester, ENGINE_STARTED, job);
    if (e->sh->link_child) e->sync_to = job->requester;
    job->ride = NULL;
    if (job->kind == ENGINE_JOB_ENCODER) gather_riders(e, job);
    if (job->kind != ENGINE_JOB_BATCHED) {
        e->exclusive = job;
    } else {
        CRIT_BEGIN();
        job->core.next = NULL;
        job->qnext = e->core_pending;            /* reuse qnext: not queued any more */
        e->core_pending = job;
        CRIT_END();
    }
}

/* Grants units from the head of the queue, in order, while they fit. */
static void grant(Engine *e) {
    if (e->recovering) return;          /* the device still runs the old engine's work */
    if (e->q_head && decision_site("davros.engine.grant", &e->bug_flip[1])) {
        e->grant_skipped = 1;           /* the main loop grants on its next pass */
        return;
    }
    e->grant_skipped = 0;
    int changed = 0;
    while (e->q_head && e->in_use + e->q_head->units <= e->sh->capacity) {
        EngineJob *job = e->q_head;
        if (DAVROS_DST_BUG(DST_BUG_GRANT_SKIPS_HEAD) && job->qnext &&
            e->in_use + job->qnext->units <= e->sh->capacity)
            job = job->qnext;
        queue_remove(e, job);
        start_job(e, job);
        changed = 1;
    }
    if (changed) report_positions(e);
}

/* ── Device jobs ──────────────────────────────────────────────────────── */

static int dev_present(const EngineShared *sh, int d) { return sh->device[d] != NULL; }

static int dev_worker_idle(const EngineShared *sh, int d) { return device_worker_idle(sh->device[d]); }

/* DAVROS_FENCE_TRACE=1: per-step hop latencies of the fence path, summed
 * and printed every 256 steps (where the time goes). */
static struct {
    int on;                     /* -1 unknown */
    int64_t t_engine_got_done;  /* engine handled the device job's DONE */
    int64_t t_waiter_woke;      /* the waiter's fence wait returned */
    int64_t t_next_sub;         /* the next device job was submitted */
    int64_t sum[4], n;
} g_ft = { -1, 0, 0, 0, { 0 }, 0 };

static void ft_report(void) {
    if (++g_ft.n % 256) return;
    double k = 1e3 * (double)g_ft.n;
    DLOG_INFO("[fence-trace] {} steps, us per step: GPU wait {:.1}, fence -> engine {:.1}, "
              "engine -> next device job {:.1}, device job (collect + submit) incl. DONE -> engine {:.1}",
              (long long)g_ft.n, g_ft.sum[0] / k, g_ft.sum[1] / k, g_ft.sum[2] / k, g_ft.sum[3] / k);
}

/* Hands fn(arg) to device d as a job of `kind` (for DJ_CORE, of group g).
 * Returns 0, or -1 when the device refused it (submit_failed: the main
 * loop retries). */
static int dev_submit(Engine *e, int d, int kind, int g, void (*fn)(void *), void *arg) {
    EngineShared *sh = e->sh;
    uint64_t tag = ENGINE_TAG(e->tag_seq + 1, d);
    /* The submit time (the hang watchdog's start), read before the
     * hand-off: the device thread may run the job before the call returns
     * (tests/dst runs it there, at the davros.device.submitted point). */
    int64_t now = xtc_clock_mono();
    if (device_worker_submit(sh->device[d], fn, arg, xtc_self(), tag) != 0) {
        e->submit_failed = 1;
        return -1;
    }
    e->tag_seq++;
    e->dev[d].busy = 1;
    e->dev[d].kind = kind;
    e->dev[d].group = g;
    e->dev[d].since = now;
    e->dev[d].tag = tag;
    if (kind == DJ_CORE) e->grp_busy[g] = 1;
    if (g_ft.on > 0 && kind == DJ_CORE && d > 0) g_ft.t_next_sub = now;
    if (e->idle_since[d]) {
        /* The device sat idle with work waiting from idle_since to now: the
         * engine's own latency between a step's completion and the next
         * submit (message hops, collect, planning). */
        int64_t gap = now - e->idle_since[d];
        xtc_hist_record_value(davros_stats.idle_gap, (double)gap / 1e9);
        atomic_fetch_add(&sh->idle_with_work_ns[d], gap);
        e->idle_since[d] = 0;
    }
    return 0;
}

/* Called when a step's completion on device d reaches the engine: the
 * device is idle from `done_at` until its next submit, if there is work for
 * it (a queued or running request). The gap is recorded by dev_submit. */
static void note_device_done(Engine *e, int d, int64_t done_at) {
    int work = e->q_head || e->exclusive || e->core_pending || e->core_jobs > 0;
    e->idle_since[d] = work ? done_at : 0;
}

/* 1 when no device thread runs a job and no GPU stage is in flight: nothing
 * touches the model state. Asks the workers, not the engine's flags (a
 * restarted engine's flags may be its predecessor's). */
static int dev_idle(EngineShared *sh) {
    const Engine *e = sh->state;
    if (e && e->fence_pending) return 0;
    for (int d = 0; d < ENGINE_MAX_DEVICES; d++)
        if (dev_present(sh, d) && !dev_worker_idle(sh, d)) return 0;
    return 1;
}

static void dev_set_owner(EngineShared *sh, xtc_pid_t pid) {
    for (int d = 0; d < ENGINE_MAX_DEVICES; d++) device_worker_set_owner(sh->device[d], pid);
}

static void device_run_exclusive(void *arg) {
    EngineJob *job = (EngineJob *)arg;
    job->eng->run_exclusive(job, job->eng->run_exclusive_ud);
}


static void device_run_core(void *arg) {
    CoreSubmit *cs = (CoreSubmit *)arg;
    cs->in_flight = batch_core_run(cs->core, cs->g, cs->d, cs->may_fence, &cs->fence);
}

/* ── Fence waiter proc ────────────────────────────────────────────────── */

/* The slice of a module's wait (DvFence.fn) per xtc_blocking_run: the pool
 * call cannot be cancelled, so a kill of the waiter, or a shutdown, waits
 * at most this long for the pool thread to come back.
 *
 * Pool capacity: a slice holds one blocking-pool thread. An engine holds
 * one fence at a time (adopt_submitted_step), and only engine 0 can have
 * GPU parts or a prefill device (--engines N and the extra --serve-model
 * models are CPU-only),
 * so a process has at most one module wait in flight: one thread of a
 * pool that has max(4, CPUs) and grows to 64 when work queues
 * (xtc_blocking.h). No cap of its own. */
#define FENCE_SLICE_NS (100LL * 1000 * 1000)

/* One slice of a module's wait, on a blocking-pool thread. */
typedef struct { DvFence f; int64_t slice_ns; } FenceSlice;

static int fence_slice(void *arg) {
    FenceSlice *fs = (FenceSlice *)arg;
    return fs->f.fn(fs->f.arg, fs->slice_ns);
}

/* Waits for f with a limit of timeout_ns (-1: none) on this proc: an fd
 * parks it on the loop's poller (xtc_accel_wait_fence); a module's wait runs
 * on libxtc's blocking pool in FENCE_SLICE_NS slices, the proc parked
 * meanwhile. XTC_OK when the step is done, XTC_E_AGAIN at the limit, or
 * XTC_E_IO when the device failed it. */
static int wait_fence(const DvFence *f, int64_t timeout_ns) {
    if (!f->fn) return xtc_accel_wait_fence(f->fd, timeout_ns);
    int64_t end = timeout_ns < 0 ? -1 : xtc_clock_mono() + timeout_ns;
    for (;;) {
        FenceSlice fs = { *f, FENCE_SLICE_NS };
        if (end >= 0) {
            int64_t left = end - xtc_clock_mono();
            if (left <= 0) return XTC_E_AGAIN;
            if (left < fs.slice_ns) fs.slice_ns = left;
        }
        int r = 1;
        int rc = xtc_blocking_run(fence_slice, &fs, &r);
        if (rc != XTC_OK) return rc;
        if (r == 0) return XTC_OK;
        if (r < 0) return XTC_E_IO;
    }
}

/* Parks on one fence at a time: on a GPU's sync_file through the loop's
 * poller (xtc_accel_wait_fence), no OS thread held, visible in /debug/procs
 * as parked on an fd; or, for a device with no pollable completion, on the
 * module's wait run in libxtc's blocking pool (wait_fence). Reports to the
 * engine's current pid (EngineShared.pid), so a restarted engine gets it.
 * Exits on a non-fence message (the engine's shutdown). */
static void fence_waiter_main(void *arg) {
    EngineShared *sh = (EngineShared *)arg;
    for (;;) {
        void *msg = NULL;
        size_t sz = 0;
        if (xtc_recv(&msg, &sz, -1) != XTC_OK) return;
        EngineFenceMsg m;
        int ok = sz >= sizeof(m) && ((const uint8_t *)msg)[0] == ENGINE_FENCE_WAIT;
        if (ok) memcpy(&m, msg, sizeof(m));
        xtc_free(msg);
        if (!ok) return;
        m.kind = ENGINE_FENCE_DONE;   /* tag echoed */
        int64_t limit = sh->step_timeout_s > 0 ? (int64_t)sh->step_timeout_s * 1000000000LL : -1;
        m.rc = wait_fence(&m.fence, limit);
        if (g_ft.on > 0) g_ft.t_waiter_woke = xtc_clock_mono();
        /* Before the report: an engine killed with the report in its
         * mailbox loses it, and its successor reads this instead. Only a
         * signalled fence says the GPU is done with the stage. */
        atomic_store(m.rc == XTC_OK ? &sh->fence_signalled : &sh->fence_failed, m.tag);
        for (int tries = 0; tries < 100000; tries++) {
            int rc = xtc_send(engine_lookup(sh), &m, sizeof(m));
            if (rc == XTC_OK) break;
            (void)xtc_proc_sleep(1000000LL);   /* engine restarting, or its mailbox is full */
        }
    }
}

/* -1 unknown, 0 no, 1 yes: libxtc was built with accel support (fence waits
 * are XTC_E_NOSYS otherwise). Probed once with an invalid fd. */
static int g_accel_waits = -1;

static int fence_path(const EngineShared *sh) {
    if (!sh->loop || !sh->core) return 0;
    /* A CPU core leaves only a prefill device's chunk in flight, whose
     * wait is a module's (DvFence.fn, never an fd): no accel support needed. */
    if (!batch_core_gpu(sh->core)) return 1;
    if (g_accel_waits < 0) g_accel_waits = xtc_accel_wait_fence(-1, 0) != XTC_E_NOSYS;
    return g_accel_waits;
}

/* The fence waiter's registry name: "gpu-fence", or "<engine name>.gpu-fence"
 * for the extra engines of --engines N. */
static const char *fence_name(EngineShared *sh) {
    if (!sh->reg_name) return "gpu-fence";
    if (!sh->fence_name[0]) snprintf(sh->fence_name, sizeof(sh->fence_name), "%s.gpu-fence", sh->reg_name);
    return sh->fence_name;
}

/* Hands the pending fence to the waiter (spawned on first use and after it
 * died). Returns 0, or -1 when no waiter could be started: the caller then
 * waits for the fence on this proc (wait_fence parks the engine, which
 * stops serving its mailbox until the GPU is done). */
static int send_fence(Engine *e) {
    EngineShared *sh = e->sh;
    if (xtc_pid_is_none(e->waiter)) {
        xtc_proc_opts_t po = XTC_PROC_OPTS_INIT;
        po.name = "gpu-fence";
        po.sched_class = sh->sched_class;
        uint64_t ref;
        if (xtc_proc_spawn_monitor(sh->loop, fence_waiter_main, sh, &po, &e->waiter, &ref) != XTC_OK) {
            e->waiter = XTC_PID_NONE;
            return -1;
        }
        /* Not a supervised child, so not named by a supervisor: the app's
         * reaper drops the name when the waiter dies. */
        if (sh->reg) (void)xtc_reg_put(sh->reg, fence_name(sh), e->waiter, NULL, XTC_REG_MONITOR);
    }
    EngineFenceMsg m = { ENGINE_FENCE_WAIT, e->fence, e->fence_tag, 0 };
    if (xtc_send(e->waiter, &m, sizeof(m)) != XTC_OK) return -1;
    e->fence_sent = 1;
    return 0;
}

/* Device d's core job left a begun stage in e->core_submit[d] (fd,
 * in_flight). Take it into Engine state, which survives a restart. Called
 * first thing on the job's DONE, and by a restarted engine for a DONE its
 * predecessor died before handling: until then nobody owns the fence and
 * the GPU may still be running the step (2026-11-12, e2e_engine_restart on
 * the RTX 3070 Ti: recovery reset the core under a running step and the
 * next vkBeginCommandBuffer met a pending command buffer). Returns 1 if a
 * step was adopted. */
static int adopt_submitted_step(Engine *e, int d) {
    CoreSubmit *cs = &e->core_submit[d];
    if (!cs->in_flight) return 0;
    /* One fence at a time: only the last part fences (batch_core_run),
     * and one group's step holds a part at a time (batch_core part_held). */
    XTC_ASSERT_F(!e->fence_pending, "[engine] a second GPU stage in flight");
    CRIT_BEGIN();
    e->fence_pending = 1;
    e->fence_sent = 0;
    e->fence = cs->fence;
    e->fence_group = cs->g;
    e->fence_dev = d;
    e->fence_tag = e->dev[d].tag;
    /* Timed from the job's submit.  A limit that has passed already says
     * only that this engine read the DONE late: nobody has waited for the
     * stage yet, so it gets a limit from now.  A stage that hangs is then
     * reported one limit after this read, not after the submit. */
    const int64_t now = xtc_clock_mono(), limit = (int64_t)e->sh->step_timeout_s * 1000000000LL;
    e->fence_since = e->dev[d].since && now < e->dev[d].since + limit ? e->dev[d].since : now;
    cs->fence = (DvFence)DV_FENCE_NONE;
    cs->in_flight = 0;
    CRIT_END();
    return 1;
}

static void close_fence(Engine *e) {
    if (e->fence_pending && e->fence.fd >= 0) close(e->fence.fd);
    e->fence_pending = 0;
    e->fence_sent = 0;
    e->fence = (DvFence)DV_FENCE_NONE;
}

/* Granted batched jobs join the core in grant order (the list is LIFO).
 * batch_core_add takes them at any time. */
static void add_pending_to_core(Engine *e) {
    EngineShared *sh = e->sh;
    CRIT_BEGIN();
    EngineJob *rev = NULL;
    while (e->core_pending) {
        EngineJob *j = e->core_pending;
        e->core_pending = j->qnext;
        j->qnext = rev;
        rev = j;
    }
    for (EngineJob *j = rev; j; ) {
        EngineJob *nx = j->qnext;
        j->qnext = NULL;
        j->core.prompt = j->prompt;
        j->core.gp = &j->gp;
        j->core.use_cache = j->use_cache;
        j->core.abort = &j->cancel;
        batch_core_add(sh->core, &j->core);
        e->core_jobs++;
        j = nx;
    }
    CRIT_END();
}

/* How long the engine waits for the child's link to write a STARTED before
 * it runs the job anyway. */
#define SYNC_STARTED_NS (2LL * 1000 * 1000 * 1000)

/* The answer to this sync: one a timed-out sync left behind does not match. */
static int match_synced(const xtc_msg_info_t *msg, void *ud) {
    const EngineSyncMsg *m = (const EngineSyncMsg *)msg->data;
    return msg->data_size >= sizeof(*m) && m->kind == ENGINE_SYNCED &&
           m->seq == *(const uint32_t *)ud;
}

/* --isolate-engine's engine process: before a device step can run a job
 * started since the last step, wait until the child's link has written
 * that job's STARTED to the server. A step that ends this process (a
 * driver crash) then leaves the server knowing the job had started, so
 * the next engine process is not given it again (engine_link.c's
 * on_child_death). One round trip covers every job started since the last.
 * NB: the wait is bounded: a server that stops reading must not hold the
 * engine, and the job then runs as it did before. */
static void sync_started(Engine *e) {
    if (xtc_pid_is_none(e->sync_to)) return;
    const xtc_pid_t link = e->sync_to;
    e->sync_to = XTC_PID_NONE;
    EngineSyncMsg m;
    memset(&m, 0, sizeof(m));
    m.kind = ENGINE_SYNC;
    m.seq = ++e->sync_seq;
    m.reply_to = xtc_self();
    uint64_t mark = 0;
    void *r = NULL;
    size_t rs = 0;
    if (xtc_recv_mark(&mark) != XTC_OK || xtc_send(link, &m, sizeof(m)) != XTC_OK ||
        xtc_recv_match_info(mark, match_synced, &m.seq, &r, &rs, NULL, SYNC_STARTED_NS) != XTC_OK)
        DLOG_WARN("[engine] the server was not told of a started job before its first step");
    xtc_free(r);
}

/* Starts device jobs on every idle device that has work: the exclusive job
 * on cpu0, else each batch core group on the device it needs next (a
 * group's collect of a finished GPU stage before any group's new stage). */
static void kick_device(Engine *e) {
    EngineShared *sh = e->sh;
    e->submit_failed = 0;
    if (e->recovering) return;          /* the devices still run the old engine's work */
    sync_started(e);
    if (e->exclusive) {
        /* It takes every unit: it starts once no device touches the model
         * state (the batch core shares slot 0 with it). */
        if (!e->running_exclusive && device_quiet(e)) {
            /* Before the device thread can report: generate_ex stamps each
             * forward pass there (the hang watchdog's clock). */
            atomic_store(&e->exclusive->progress_ns, 0);
            e->exclusive->gp.progress = &e->exclusive->progress_ns;
            for (EngineJob *r = e->exclusive->ride; r; r = r->ride) {
                atomic_store(&r->progress_ns, 0);
                r->gp.progress = &r->progress_ns;
            }
            if (dev_submit(e, 0, DJ_EXCLUSIVE, -1, device_run_exclusive, e->exclusive) == 0)
                e->running_exclusive = e->exclusive;
        }
        return;
    }
    if (!sh->core) return;
    add_pending_to_core(e);
    int ng = batch_core_groups(sh->core);
    if (DAVROS_DST_BUG(DST_BUG_TWO_GROUPS) && ng > 2) ng = 2;
    /* The group tried first is the one after the last group submitted:
     * two groups that want the same idle device take turns. Always trying
     * group 0 first let a group whose run did nothing (its boundary
     * admitting no one: no free KV blocks) take the device on every pass
     * while the other group's stage waited for it forever (tests/dst seed
     * 0x94ef840526db133). Rotating once per call was not enough: a DONE
     * makes two calls (on_device_done, then the main loop), so the submit
     * kept landing on the call that tried group 0 first (seed
     * 0x8441b84bf696f904). */
    unsigned first = ng > 0 ? (DAVROS_DST_BUG(DST_BUG_KICK_PER_CALL) ? e->kick_first++ : e->kick_first) % (unsigned)ng
                            : 0;
    for (int pass = 0; pass < 2; pass++)
        for (int k = 0; k < ng; k++) {
            int g = (int)((first + (unsigned)k) % (unsigned)ng);
            if ((e->grp_busy[g] && !DAVROS_DST_BUG(DST_BUG_GROUP_TWICE)) ||
                (e->fence_pending && e->fence_group == g)) continue;
            int collect = 0, d = batch_core_next(sh->core, g, &collect);
            if (d < 0 || e->dev[d].busy || collect != (pass == 0)) continue;
            CoreSubmit *cs = &e->core_submit[d];
            cs->core = sh->core;
            cs->g = g;
            cs->d = d;
            cs->may_fence = fence_path(sh);
            cs->in_flight = 0;
            cs->fence = (DvFence)DV_FENCE_NONE;
            if (dev_submit(e, d, DJ_CORE, g, device_run_core, cs) == 0 && !DAVROS_DST_BUG(DST_BUG_KICK_PER_CALL))
                e->kick_first = (unsigned)g + 1;
        }
}

static EngineJob *job_of_core(BatchCoreJob *cj) {
    return (EngineJob *)((char *)cj - offsetof(EngineJob, core));
}

/* ── Checkpoint reads (ROADMAP 3.15) ──────────────────────────────────── */

/* A batched job's checkpoint read (batch_core_take_fetch), on a proc of its
 * own (fetch_main), so neither a device thread nor the engine waits for
 * the store. The job waits on e->fetching meanwhile. The finished read
 * comes back through sh->kv_loaded, a lock-free stack that outlives an
 * engine incarnation, and the engine adds the job back to the core with
 * it (drain_loaded). */
typedef struct EngineFetch {
    EngineShared       *sh;
    BatchCoreFetch     *f;
    struct EngineFetch *next;
} EngineFetch;

static void fetch_main(void *arg) {
    EngineFetch *ef = (EngineFetch *)arg;
    EngineShared *sh = ef->sh;
    batch_core_fetch(ef->f);
    uintptr_t head = atomic_load(&sh->kv_loaded);
    do ef->next = (EngineFetch *)head;
    while (!atomic_compare_exchange_weak(&sh->kv_loaded, &head, (uintptr_t)ef));
    /* As engine_admit's wake: an idle engine reads the stack only when a
     * message comes, and a restarted one reads it when it starts. */
    uint8_t wake = ENGINE_KV_LOADED;
    (void)xtc_send_wait(engine_lookup(sh), &wake, 1, ENGINE_ADMIT_WAIT_NS);
}

/* Starts the read of job j, charged against the store's read_cap. A job
 * whose read cannot start goes back without it and computes its whole
 * prompt.
 * shortcut: the read's proc is not monitored, so one that faulted would
 * leave its job waiting and its charge held; monitor it if the read ever
 * does more than the store call and a list push. */
static void start_fetch(Engine *e, EngineJob *j) {
    EngineShared *sh = e->sh;
    EngineFetch *ef = (EngineFetch *)calloc(1, sizeof(*ef));
    xtc_proc_opts_t po = XTC_PROC_OPTS_INIT;
    po.name = "kv-load";
    po.sched_class = sh->sched_class;
    if (ef) {
        ef->sh = sh;
        ef->f = j->core.fetch;
    }
    xtc_pid_t pid;
    if (ef && sh->loop && xtc_proc_spawn(sh->loop, fetch_main, ef, &po, &pid) == XTC_OK) {
        j->qnext = e->fetching;   /* qnext is free: the job is not queued */
        e->fetching = j;
        e->fetches_out++;
        return;
    }
    free(ef);
    batch_core_fetch_free(j->core.fetch);
    batch_core_readd(sh->core, &j->core, NULL);
}

/* Takes the jobs the core sent out for their checkpoint reads into
 * e->fetch_wait and starts the oldest ones' reads while their buffers fit
 * under the store's read_cap (batch_core_fetch_reserve): each read's
 * buffer lives until its job takes a slot, so a burst of loads would
 * otherwise hold one per --parallel slot at once (review w8-batch2-3 F3).
 * The rest wait, in order, for a charged read to be freed; the engine
 * tries again every iteration while any wait (engine_main). */
static void start_fetches(Engine *e) {
    EngineShared *sh = e->sh;
    CRIT_BEGIN();
    for (BatchCoreJob *cj = batch_core_take_fetch(sh->core), *nx; cj; cj = nx) {
        nx = cj->next;
        cj->next = NULL;
        EngineJob *j = job_of_core(cj);
        j->qnext = NULL;
        if (e->fetch_wait_tail) e->fetch_wait_tail->qnext = j; else e->fetch_wait = j;
        e->fetch_wait_tail = j;
    }
    /* A job whose client went needs no read: it goes back now, and the
     * core ends it at admission. */
    for (EngineJob **link = &e->fetch_wait, *prev = NULL; *link; ) {
        EngineJob *j = *link;
        if (!atomic_load(j->core.abort)) { prev = j; link = &j->qnext; continue; }
        *link = j->qnext;
        if (e->fetch_wait_tail == j) e->fetch_wait_tail = prev;
        j->qnext = NULL;
        batch_core_fetch_free(j->core.fetch);
        batch_core_readd(sh->core, &j->core, NULL);
    }
    while (e->fetch_wait && batch_core_fetch_reserve(e->fetch_wait->core.fetch) == 0) {
        EngineJob *j = e->fetch_wait;
        e->fetch_wait = j->qnext;
        if (!e->fetch_wait) e->fetch_wait_tail = NULL;
        j->qnext = NULL;
        start_fetch(e, j);
    }
    CRIT_END();
}

/* Adds each job whose read came back to the core with it. A read whose job
 * is not waiting for it any more (an engine restart failed the job) is
 * freed. */
static void drain_loaded(Engine *e) {
    EngineShared *sh = e->sh;
    CRIT_BEGIN();
    EngineFetch *ef = (EngineFetch *)atomic_exchange(&sh->kv_loaded, (uintptr_t)0);
    while (ef) {
        EngineFetch *nx = ef->next;
        EngineJob **link = &e->fetching;
        while (*link && (*link)->core.fetch != ef->f) link = &(*link)->qnext;
        EngineJob *j = *link;
        if (j) {
            *link = j->qnext;
            j->qnext = NULL;
        }
        e->fetches_out--;
        if (j && !DAVROS_DST_BUG(DST_BUG_LOAD_DROPPED)) batch_core_readd(sh->core, &j->core, ef->f);
        else batch_core_fetch_free(ef->f);
        free(ef);
        ef = nx;
    }
    CRIT_END();
}

/* Moves a batched job's new pieces to its send buffer and sends them;
 * cancels a job whose client is not reading. */
static void flush_job_pieces(EngineJob *j) {
    BatchCoreJob *cj = &j->core;
    if (cj->out_len) {
        if (append(&j->ex_out, &j->ex_len, &j->ex_cap, cj->out, cj->out_len) != 0)
            atomic_store(&j->cancel, 1);
        cj->out_len = 0;
        cj->out_pieces = 0;
    }
    if (!j->orphaned) (void)flush_pieces(j, &j->ex_out, &j->ex_len);
    if (j->ex_len > ENGINE_SLOW_CLIENT_BYTES) atomic_store(&j->cancel, 1);
}

/* Forwards pieces of every running batched job whose group no device job
 * runs (a running group's sessions are writing theirs). */
static void flush_core_pieces(Engine *e) {
    for (EngineJob *j = e->jobs; j; j = j->next) {
        if (j->kind != ENGINE_JOB_BATCHED || !j->started || j->finishing) continue;
        int g = atomic_load(&j->core.group);
        if (g < 0 || (e->grp_busy[g] && !DAVROS_DST_BUG(DST_BUG_FLUSH_RUNNING))) continue;   /* not started, or running */
        /* The group is between steps: its sessions may be read. */
        if (j->backlog && j->core.g.started && j->core.g.step >= j->core.g.n_prompt)
            backlog_leave(e, j, 1);
        flush_job_pieces(j);
    }
}

static void finish_job(Engine *e, EngineJob *job) {
    backlog_leave(e, job, job->stats.completion_tokens > 0);   /* a token: its prompt ran */
    if (!DAVROS_DST_BUG(DST_BUG_UNITS_LEAK) || job->units <= 1) e->in_use -= job->units;
    if (e->in_use < 0) e->in_use = 0;
    hand_back(e, job, ENGINE_DONE);
}

/* The served steps against --placement auto's predicted one: once, after
 * the first ENGINE_PRED_STEPS steps, a log line with both (a pick whose
 * served step misses its prediction shows in the log, not only in a
 * benchmark). The mean includes prompt steps, as the engine runs them. */
#define ENGINE_PRED_STEPS 64
static void note_pred_step(Engine *e, double secs) {
    const EngineShared *sh = e->sh;
    if (!sh->auto_mode || e->pred_steps >= ENGINE_PRED_STEPS) return;
    e->pred_secs += secs;
    if (++e->pred_steps < ENGINE_PRED_STEPS) return;
    double served = e->pred_secs / ENGINE_PRED_STEPS;
    DLOG_INFO("[placement] auto: {}: predicted {:.1} ms a step, served {:.1} ms over the first "
              "{} steps (x{:.2})", sh->auto_mode, sh->auto_pred_step * 1e3, served * 1e3,
              ENGINE_PRED_STEPS, sh->auto_pred_step > 0 ? served / sh->auto_pred_step : 0.0);
}

/* After a core job of group g: the step metrics when g completed a step,
 * pieces, and finished jobs (no device touches a job once it is done). */
static void collect_core(Engine *e, int g) {
    EngineShared *sh = e->sh;
    double secs = 0;
    unsigned steps = batch_core_steps(sh->core, g, &secs);
    if (steps != e->grp_steps[g]) {
        e->grp_steps[g] = steps;
        xtc_hist_record_value(davros_stats.step, secs);
        note_pred_step(e, secs);
        int rows = batch_core_last_rows(sh->core, g);
        if (rows > 0) xtc_hist_record_value(davros_stats.step_rows, rows);
        /* In the engine process the request's trace cannot read this
         * process's tail ring: each running job counts the step as
         * req_trace.c's walk would (every job running on the core). */
        for (EngineJob *j = sh->link_child ? e->jobs : NULL; j; j = j->next)
            if (j->kind == ENGINE_JOB_BATCHED && j->started && !j->finishing) {
                j->stats.trace_steps++;
                j->stats.trace_rows += rows > 0 ? rows : 0;
            }
    }
    flush_core_pieces(e);
    start_fetches(e);   /* jobs the boundary sent out for their checkpoints */
    if (sh->on_kv_events && device_quiet(e)) sh->on_kv_events(sh);   /* the pool is not stepping */
    for (;;) {
        CRIT_BEGIN();
        BatchCoreJob *cj = batch_core_take_done(sh->core);
        if (cj) e->core_jobs--;
        CRIT_END();
        if (!cj) break;
        EngineJob *job = job_of_core(cj);
        flush_job_pieces(job);
        finish_job(e, job);
    }
}

static void finish_recovery(Engine *e);

/* The 503 of every request a lost GPU device ends ("retry the request":
 * error_type calls it retryable). */
#define LOST_WHY "The GPU device was lost; retry the request"

/* A failed core step found its GPU device lost (batch_core_device_lost):
 * no step can succeed on it again, so the engine refuses everything from
 * here on. on_lost comes first: --isolate-engine's engine process ends in
 * it with every job still held, so the server answers the running ones
 * and keeps the queued ones for the next process. Where it returns (the
 * server in process: drain and exit 70), the queued jobs get the 503 now,
 * and the recovery path, run once every device is idle (this job's device
 * is: its DONE is here), gives it to the running ones (the failed step's
 * included, which would otherwise finish with a 500). */
static void device_lost(Engine *e) {
    EngineShared *sh = e->sh;
    e->lost = 1;
    atomic_store(&sh->lost, 1);
    if (sh->on_lost) sh->on_lost(sh);
    while (e->q_head) {
        EngineJob *j = e->q_head;
        queue_remove(e, j);
        reject(e, j, 503, LOST_WHY);
    }
    e->recovering = 1;
    if (dev_idle(sh)) finish_recovery(e);
}

static void on_fence_done(Engine *e, int rc);
static int64_t oldest_device_work(const Engine *e);
static int64_t hang_deadline(const Engine *e);
static void report_hang(Engine *e, int64_t deadline, int64_t now);

static void on_device_done(Engine *e, int d) {
    int kind = e->dev[d].kind, g = e->dev[d].group;
    int in_flight = kind == DJ_CORE && adopt_submitted_step(e, d);
    int64_t done_at = xtc_clock_mono();
    e->dev[d].busy = 0;
    e->dev[d].kind = DJ_NONE;
    e->dev[d].since = 0;
    if (kind == DJ_CORE) e->grp_busy[g] = 0;
    /* The hung work is over (an on_hang that returns: tests): a later hang
     * is reported again. */
    if (e->hang_reported && !oldest_device_work(e)) e->hang_reported = 0;
    if (g_ft.on < 0) { const char *v = getenv("DAVROS_FENCE_TRACE"); g_ft.on = v && v[0] == '1'; }
    if (g_ft.on > 0 && in_flight && g_ft.t_next_sub) {
        g_ft.t_engine_got_done = done_at;
        g_ft.sum[3] += done_at - g_ft.t_next_sub;
        g_ft.t_next_sub = 0;
    }
    XTC_INJECTION_POINT("davros.engine.device_done");   /* tests: fault here */
    if (e->recovering) {
        if (in_flight) {            /* a step went out after all: wait it out, then recover */
            (void)wait_fence(&e->fence, -1);
            close_fence(e);
        }
        if (dev_idle(e->sh)) finish_recovery(e);
        return;
    }
    if (kind == DJ_EXCLUSIVE) {
        EngineJob *job = e->running_exclusive;
        e->running_exclusive = NULL;
        e->exclusive = NULL;
        /* The job changed slot 0's KV (and the prompt store); no device
         * job runs now. */
        if (e->sh->on_kv_events) e->sh->on_kv_events(e->sh);
        /* Its riders finish with it; the list is read before any hand-back
         * (after DONE a job is its request's). */
        EngineJob *riders = job ? job->ride : NULL;
        if (job) finish_job(e, job);
        while (riders) {
            EngineJob *nx = riders->ride;
            finish_job(e, riders);
            riders = nx;
        }
    } else if (kind == DJ_CORE) {
        if (!e->lost && batch_core_device_lost(e->sh->core)) device_lost(e);
        else collect_core(e, g);
    }
    /* With a stage on the GPU, that device is not idle. */
    if (!in_flight) note_device_done(e, d, done_at);
    if (in_flight && DAVROS_DST_BUG(DST_BUG_FENCE_SKIPPED)) {
        on_fence_done(e, XTC_OK);
    } else if (in_flight) {
        /* The stage is on the GPU (adopted above): hand its fence to the
         * waiter. The group waits until on_fence_done. */
        int sent = send_fence(e);
        /* tests: fault here, with the GPU step in flight and the fence held */
        XTC_INJECTION_POINT("davros.engine.fence_sent");
        if (sent != 0) {   /* no waiter: park the engine itself on the fence */
            int rc = wait_fence(&e->fence, -1);
            if (g_ft.on > 0) g_ft.t_waiter_woke = xtc_clock_mono();
            on_fence_done(e, rc);
        }
    }
    grant(e);
    kick_device(e);
    publish(e);
}

/* The waiter saw the stage's fence signal, or gave up on it after a whole
 * --step-timeout, which is reported here as a hang: the group's next device
 * job collects the stage. */
static void on_fence_done(Engine *e, int rc) {
    if (rc != XTC_OK)
        DLOG_ERROR("[engine] waiting for the GPU fence failed ({}); collecting anyway", rc);
    int64_t now = xtc_clock_mono();
    /* The waiter gave the stage a whole --step-timeout: no end, a hang. */
    const int64_t due = hang_deadline(e);
    if (xtc_err_is_timeout(rc) && due && now >= due) report_hang(e, due, now);
    if (g_ft.on > 0 && g_ft.t_waiter_woke && g_ft.t_engine_got_done) {
        g_ft.sum[0] += g_ft.t_waiter_woke - g_ft.t_engine_got_done;
        g_ft.sum[1] += now - g_ft.t_waiter_woke;
    }
    if (batch_core_gpu(e->sh->core)) {   /* davros_gpu_fence_waits_total: GPU steps only */
        e->fence_waits++;
        atomic_fetch_add(&e->sh->fence_waits, 1);
    }
    int d = e->fence_dev;
    close_fence(e);
    if (e->recovering) {
        /* The GPU is done with the stage; the restart drops its rows. */
        if (dev_idle(e->sh)) finish_recovery(e);
        return;
    }
    note_device_done(e, d, now);   /* the GPU is done; idle until the collect's job */
    kick_device(e);
    if (g_ft.on > 0 && g_ft.t_next_sub) {
        g_ft.sum[2] += g_ft.t_next_sub - now;
        ft_report();
    }
}

/* ── Messages ─────────────────────────────────────────────────────────── */

static void on_admit(Engine *e, EngineJob *job) {
    EngineShared *sh = e->sh;
    for (EngineJob *j = e->jobs; j; j = j->next)
        if (j == job) {   /* a caller bug; re-linking it would corrupt the list */
            DLOG_ERROR("[engine] job {} admitted twice; ignored", job->public_id);
            return;
        }
    job->eng = sh;
    /* job->cancel is left as the request set it (zeroed with the job): a
     * cancel that arrived before this admission still counts. */
    job->queued = job->started = job->finishing = job->orphaned = 0;
    job->last_position = 0;
    job->room_ref = 0;
    job->ex_len = 0;
    job->gp.stats = &job->stats;
    job->units = job->kind == ENGINE_JOB_BATCHED && sh->core ? 1 : sh->capacity;
    if (job->kind == ENGINE_JOB_BATCHED && !sh->core) job->kind = ENGINE_JOB_EXCLUSIVE;
    list_push(e, job);
    job->retry_after_s = 0;
    if (e->shutdown) { reject(e, job, 503, "Server is shutting down"); return; }
    if (e->lost) { reject(e, job, 503, LOST_WHY); return; }
    if (backlog_refuse(e, job)) return;
    backlog_join(e, job);
    job->admit_seq = atomic_fetch_add(&g_job_seq, 1) + 1;
    uint64_t ref;
    (void)xtc_monitor(job->requester, &ref);   /* DOWN: the request proc died */

    int fits = !e->recovering && !e->q_head && e->in_use + job->units <= sh->capacity;
    /* A request that could start may be queued instead (it has room in the
     * queue); the grant after this message starts it. */
    int queue_it = fits && sh->max_waiting > e->n_waiting &&
                   decision_site("davros.engine.admit", &e->bug_flip[2]);
    if (fits && !queue_it) {
        start_job(e, job);
        return;
    }
    if (sh->max_waiting <= 0 || e->n_waiting >= sh->max_waiting) {
        if (e->recovering) reject(e, job, 503, "The engine is restarting; retry the request");
        else reject(e, job, 429, sh->max_waiting > 0 ? "Generation queue is full"
                                                    : "Another generation is already in flight");
        return;
    }
    job->deadline_ns = job->link_deadline_ns ? job->link_deadline_ns
                     : sh->queue_timeout_s > 0
                       ? xtc_clock_mono() + (int64_t)sh->queue_timeout_s * 1000000000LL : 0;
    queue_push(e, job);
    if (queue_it) e->grant_skipped = 1;   /* grant it on the next pass */
    report_positions(e);
}

/* The live job with public_id, and when job is set that very one: the id
 * must match too, so a stale pointer whose memory now holds another
 * request's job is never cancelled. */
static EngineJob *find_by_id(Engine *e, const char *public_id, const EngineJob *job) {
    for (EngineJob *j = e->jobs; j; j = j->next)
        if (!j->finishing && (!job || j == job) && strcmp(j->public_id, public_id) == 0) return j;
    return NULL;
}

/* Cancels a job wherever it is: queued (leaves now), or running (stops at its
 * next token; the device finishes it). */
static int cancel_job(Engine *e, EngineJob *job) {
    if (!job || job->finishing) return 0;
    atomic_store(&job->cancel, 1);
    if (job->queued) {
        queue_remove(e, job);
        job->stats.finish_reason = GEN_FINISH_CANCELLED;
        if (DAVROS_DST_BUG(DST_BUG_CANCEL_NO_ANSWER)) return 1;
        hand_back(e, job, ENGINE_DONE);
        grant(e);                 /* it may have held back smaller requests */
        report_positions(e);
    }
    return 1;
}

static void on_down(Engine *e, xtc_pid_t pid) {
    if (!xtc_pid_is_none(e->waiter) && xtc_pid_eq(pid, e->waiter)) {
        /* The fence waiter died (killed, or a contained fault). The fd is
         * still ours: start a new waiter and hand it the same fence. Its
         * name goes first: the reaper drops it on its own copy of this
         * DOWN, which may not have run yet. */
        if (e->sh->reg) (void)xtc_reg_del(e->sh->reg, fence_name(e->sh), pid);
        e->waiter = XTC_PID_NONE;
        if (e->fence_pending && e->fence_sent) {
            e->fence_sent = 0;
            if (send_fence(e) != 0) {
                (void)wait_fence(&e->fence, -1);
                on_fence_done(e, XTC_OK);
            }
        }
        return;
    }
    for (EngineJob *j = e->jobs; j; ) {
        EngineJob *nx = j->next;
        if (xtc_pid_eq(j->requester, pid)) {
            j->orphaned = 1;
            if (j->finishing) (void)deliver(e, j);   /* orphaned: freed */
            else cancel_job(e, j);
        }
        j = nx;
    }
}

static void expire_queue(Engine *e) {
    int64_t now = xtc_clock_mono();
    for (EngineJob *j = e->q_head; j; ) {
        EngineJob *nx = j->qnext;
        if (j->deadline_ns && now >= j->deadline_ns) {
            queue_remove(e, j);
            reject(e, j, 429, "Timed out waiting for the generation queue");
        }
        j = nx;
    }
    grant(e);
    report_positions(e);
}

static int64_t next_deadline(Engine *e) {
    int64_t d = 0;
    for (EngineJob *j = e->q_head; j; j = j->qnext)
        if (j->deadline_ns && (!d || j->deadline_ns < d)) d = j->deadline_ns;
    return d;
}

static void begin_shutdown(Engine *e) {
    e->shutdown = 1;
    atomic_store(&e->sh->shutdown, 1);
    while (e->q_head) {
        EngineJob *j = e->q_head;
        queue_remove(e, j);
        reject(e, j, 503, "Server is shutting down");
    }
    for (EngineJob *j = e->jobs; j; j = j->next) atomic_store(&j->cancel, 1);
}

static void handle(Engine *e, void *msg, size_t sz) {
    xtc_down_info_t di = XTC_DOWN_INFO_INIT;
    if (xtc_down_info(msg, sz, &di) == XTC_OK) { on_down(e, di.pid); return; }
    xtc_room_info_t room = XTC_ROOM_INFO_INIT;
    if (xtc_room_decode(msg, sz, &room) == XTC_OK) {
        if (!DAVROS_DST_BUG(DST_BUG_ROOM_IGNORED)) resend_finished(e, room.pid, room.ref);
        return;
    }
    if (xtc_app_is_shutdown_msg(msg, sz)) { begin_shutdown(e); return; }
    if (sz < 1) return;
    switch (((const uint8_t *)msg)[0]) {
    case DEVICE_MSG_DONE: {
        if (sz < sizeof(DeviceDone)) break;
        uint64_t tag = ((const DeviceDone *)msg)->tag;
        int d = ENGINE_TAG_DEVICE(tag);
        if (d < ENGINE_MAX_DEVICES && e->dev[d].busy && e->dev[d].tag == tag) on_device_done(e, d);
        break;
    }
    case ENGINE_FENCE_DONE:
        if (sz >= sizeof(EngineFenceMsg) && e->fence_pending && ((const EngineFenceMsg *)msg)->tag == e->fence_tag)
            on_fence_done(e, ((const EngineFenceMsg *)msg)->rc);
        break;
    case ENGINE_ADMIT:
        break;   /* a wake-up: the jobs are in sh->inbox, drained every iteration */
    case ENGINE_CANCEL:
    case ENGINE_CANCEL_BY_ID: {
        if (sz < sizeof(EngineCancelMsg)) break;
        const EngineCancelMsg *m = (const EngineCancelMsg *)msg;
        char id[sizeof(m->public_id)];
        memcpy(id, m->public_id, sizeof(id));
        id[sizeof(id) - 1] = '\0';
        int ok = cancel_job(e, find_by_id(e, id, m->kind == ENGINE_CANCEL ? m->job : NULL));
        if (m->kind == ENGINE_CANCEL_BY_ID) {
            if (ok) atomic_fetch_add(&e->sh->cancelled_total, 1);
            EngineReplyMsg r = { ENGINE_REPLY, ok };
            (void)xtc_send(m->reply_to, &r, sizeof(r));
        }
        break;
    }
    case ENGINE_CLEAR_CACHES: {
        if (sz < sizeof(EngineCancelMsg)) break;
        const EngineCancelMsg *m = (const EngineCancelMsg *)msg;
        /* Same rule as a whole-engine request that may not wait: only when
         * nothing holds or waits for the engine. */
        int ok = e->in_use == 0 && !e->q_head && device_quiet(e);
        if (ok) {
            prompt_store_clear(e->sh->pstore);
            prefix_cache_reset(e->sh->slot0_cache);
            batch_core_reset_caches(e->sh->core);
            if (e->sh->on_kv_events) e->sh->on_kv_events(e->sh);
        }
        EngineReplyMsg r = { ENGINE_REPLY, ok };
        (void)xtc_send(m->reply_to, &r, sizeof(r));
        break;
    }
    case ENGINE_MEM_PRESSURE:
        /* The host is stalling on memory (Linux PSI, via libxtc's
         * xtc_slab_pressure_listen): give back the prompt snapshots, the
         * largest memory the server can drop without failing a request.
         * The device thread writes the store, so it is cleared only while
         * the device is idle: now, or after the current step. */
        e->pressure = 1;
        break;
    case ENGINE_KV_LOADED:
        break;   /* a wake-up: the reads are in sh->kv_loaded, drained every iteration */
    case ENGINE_SYNCED:
        break;   /* sync_started gave up on it: late, and nothing waits for it */
    default:
        break;
    }
}

/* ── Hang watchdog (P3) ───────────────────────────────────────────────── */

/* A device job that never returns cannot be cancelled (it is a kernel or a
 * driver call), so the only recovery is a new process: say why, dump the
 * procs for the post-mortem, and exit so the service manager restarts us. */
void engine_default_on_hang(EngineShared *sh, int64_t ran_ns) {
    DLOG_ERROR("[engine] a device job has made no progress for {:.0} s (--step-timeout {}): "
               "the device is hung; exiting so the service manager can restart the server",
               (double)ran_ns / 1e9, sh->step_timeout_s);
    davros_log_flush();   /* _exit runs no atexit drain: the line must be out first */
    xtc_dump(STDERR_FILENO);
    _exit(70);   /* EX_SOFTWARE; atexit handlers could block on the hung device */
}

/* When device d's job last moved on: its submit, or for the running
 * exclusive job (one request's whole generation) its last progress report
 * when that is later, so the watchdog times a forward pass, not a request. */
static int64_t device_work_since(const Engine *e, int d) {
    int64_t since = e->dev[d].since;
    if (since && e->dev[d].kind == DJ_EXCLUSIVE && e->running_exclusive &&
        !DAVROS_DST_BUG(DST_BUG_PROGRESS_IGNORED)) {
        /* An encoder group's jobs report on their own jobs: any of them. */
        for (const EngineJob *j = e->running_exclusive; j;
             j = j->kind == ENGINE_JOB_ENCODER ? j->ride : NULL) {
            int64_t p = (int64_t)atomic_load(&j->progress_ns);
            if (p > since) since = p;
        }
    }
    return since;
}

/* The oldest device work's start (a GPU stage in flight included), or 0. */
static int64_t oldest_device_work(const Engine *e) {
    int64_t first = 0;
    for (int d = 0; d < ENGINE_MAX_DEVICES; d++) {
        int64_t s = e->dev[d].busy ? device_work_since(e, d) : 0;
        if (s && (!first || s < first)) first = s;
    }
    if (e->fence_pending && e->fence_since && (!first || e->fence_since < first)) first = e->fence_since;
    return first;
}

static int64_t hang_deadline(const Engine *e) {
    int64_t first = oldest_device_work(e);
    if (!first || e->hang_reported || e->sh->step_timeout_s <= 0) return 0;
    return first + (int64_t)e->sh->step_timeout_s * 1000000000LL;
}

static void report_hang(Engine *e, int64_t deadline, int64_t now) {
    e->hang_reported = 1;
    atomic_store(&e->sh->hung, 1);
    const int64_t ran = now - deadline + (int64_t)e->sh->step_timeout_s * 1000000000LL;
    if (e->sh->on_hang) e->sh->on_hang(e->sh, ran);
    else engine_default_on_hang(e->sh, ran);
}

/* Work past its deadline may have ended with the news of it unread, when
 * this engine was away (sync_started, a long mailbox).  So before a report
 * the engine looks twice: it parks for HANG_LOOK_NS, then reads the mail
 * queued at that moment.  The first look makes room in a full mailbox, and
 * a sender it had refused gets in before the second.  Mail that comes later
 * is not waited for, so traffic cannot hide a hang. */
#define HANG_LOOKS   2
#define HANG_LOOK_NS (5LL * 1000 * 1000)

/* Called once per pass of the main loop; took: its receive got a message. */
static void check_hang(Engine *e, int took) {
    const int64_t d = hang_deadline(e), now = xtc_clock_mono();
    if (!d || now < d) { e->hang_due = 0; return; }
    if (e->hang_due != d) {
        e->hang_due = d;
        e->hang_looks = 0;
        e->hang_mail = 0;
    } else if (e->hang_mail) {
        e->hang_mail = took ? e->hang_mail - 1 : 0;
    }
    if (e->hang_mail) return;
    if (e->hang_looks < HANG_LOOKS) {
        e->hang_looks++;
        (void)xtc_proc_sleep(HANG_LOOK_NS);
        xtc_mailbox_stats_t mb = XTC_MAILBOX_STATS_INIT;
        (void)xtc_proc_mailbox_stats(xtc_self(), &mb);
        e->hang_mail = mb.depth + mb.saved;
        return;   /* the deadline is asked for again: progress may have moved it */
    }
    report_hang(e, d, now);
}

/* ── Restart (P3) ─────────────────────────────────────────────────────── */

/* The tables are walked only after a restart; a cycle or a runaway list means
 * memory was corrupted, which no restart can repair. */
static void check_tables(Engine *e) {
    long n = 0;
    /* XTC_PANIC writes xtc_dump (loops, procs, mailboxes) before abort(). */
    for (EngineJob *j = e->jobs; j; j = j->next)
        XTC_ASSERT_F(++n <= (1L << 22), "[engine] job list corrupt (a cycle?)");
    n = 0;
    for (EngineJob *j = e->q_head; j; j = j->qnext)
        XTC_ASSERT_F(++n <= (1L << 22), "[engine] queue corrupt (a cycle?)");
}

/* A new incarnation found its predecessor's tables: take over the device,
 * re-monitor every requester, cancel what was running, and wait for the
 * device to go idle before touching any shared model state. */
static void begin_recovery(Engine *e) {
    EngineShared *sh = e->sh;
    check_tables(e);
    if (e->cur_msg) { xtc_free(e->cur_msg); e->cur_msg = NULL; }   /* the one we died handling */
    dev_set_owner(sh, xtc_self());
    int running = 0, queued = 0;
    for (EngineJob *j = e->jobs; j; j = j->next) {
        uint64_t ref;
        (void)xtc_monitor(j->requester, &ref);   /* the old engine's monitors died with it */
        if (j->started && !j->finishing) { atomic_store(&j->cancel, 1); running++; }
        if (j->queued) queued++;
        j->room_ref = 0;   /* asked by the old engine: its ROOM went to it */
    }
    /* Finished jobs not delivered: a ROOM the old engine asked for went to
     * it, and a kill inside hand_back may have left one never tried. */
    resend_finished(e, XTC_PID_NONE, 0);
    DLOG_WARN("[engine] restarted (incarnation {}): {} running request{} failed, {} queued kept",
              e->incarnation, running, running == 1 ? "" : "s", queued);
    e->recovering = 1;             /* nothing new goes to a device until all are idle */
    e->hang_due = 0;               /* its count was of the dead engine's mail */
    /* A device whose job finished while the predecessor died: its DONE
     * went to the dead engine. A core job may have left a GPU stage in
     * flight: adopt it here (the device thread is done with the job, so
     * e->core_submit is stable). A device still running keeps its flags:
     * its DONE comes here (set_owner above). */
    for (int d = 0; d < ENGINE_MAX_DEVICES; d++) {
        if (!dev_present(sh, d) || !e->dev[d].busy) continue;
        if (!dev_worker_idle(sh, d)) {
            if (!e->dev[d].since) e->dev[d].since = xtc_clock_mono();
            continue;
        }
        if (e->dev[d].kind == DJ_CORE) (void)adopt_submitted_step(e, d);
        e->dev[d].busy = 0;
    }
    /* The fence waiter outlives the engine (it is not linked to it): it
     * parks on fences and reports to the engine's name, now ours. Monitor
     * it again whether or not a stage is in flight now: the old engine's
     * monitor died with it, and without one a waiter killed later, with
     * a stage in flight, sends no DOWN, so nothing starts a new one and
     * the group never collects its stage (tests/dst seed
     * 0xf1ce27fb0ed664ae: the engine was killed between stages). A dead
     * waiter answers with an immediate DOWN, and on_down starts a new one
     * when a fence needs it.
     * A GPU stage was in flight. Not sent yet: send it now. Already
     * reported: the report died in the old engine's mailbox (tests/dst
     * seed 0x81af155174ccb26a waited for it forever). A signalled fence
     * means the GPU is done. A wait that timed out or failed says nothing
     * about the GPU, so the fence goes to a new waiter: this one is killed
     * and on_down sends it again. Its report may still be in its retry
     * loop: killed, it never sends; sent first, on_fence_done takes it as
     * the old engine would have, and the DOWN then finds no fence. */
    if (!xtc_pid_is_none(e->waiter)) {
        uint64_t ref;
        (void)xtc_monitor(e->waiter, &ref);
    }
    if (e->fence_pending && e->fence_sent && atomic_load(&sh->fence_signalled) == e->fence_tag) {
        close_fence(e);
    } else if (e->fence_pending) {
        if (e->fence_sent && atomic_load(&sh->fence_failed) == e->fence_tag && !xtc_pid_is_none(e->waiter))
            (void)xtc_exit_pid(e->waiter, 1);
        if (!e->fence_sent && send_fence(e) != 0) {
            (void)wait_fence(&e->fence, -1);
            close_fence(e);
        }
    }
    if (dev_idle(sh) && !decision_site("davros.engine.recover", &e->bug_flip[3])) finish_recovery(e);
}

/* The device is idle: nothing runs on the shared state any more. */
static void finish_recovery(Engine *e) {
    EngineShared *sh = e->sh;
    /* A core job whose DONE went to the dead engine may have left a GPU
     * stage in flight that nobody adopted: wait it out before the reset
     * frees its rows. */
    for (int d = 0; d < ENGINE_MAX_DEVICES; d++) {
        CoreSubmit *cs = &e->core_submit[d];
        if (!cs->in_flight) continue;
        (void)wait_fence(&cs->fence, -1);
        if (cs->fence.fd >= 0) close(cs->fence.fd);
        cs->fence = (DvFence)DV_FENCE_NONE;
        cs->in_flight = 0;
    }
    e->recovering = 0;
    for (int d = 0; d < ENGINE_MAX_DEVICES; d++) {
        e->dev[d].busy = 0;
        e->dev[d].kind = DJ_NONE;
        e->dev[d].since = 0;
    }
    memset(e->grp_busy, 0, sizeof(e->grp_busy));
    e->exclusive = e->running_exclusive = NULL;
    CRIT_BEGIN();
    e->core_pending = NULL;
    e->core_jobs = 0;
    /* Jobs out for their checkpoint reads go back without them, so the
     * reset ends their sessions; each read is freed when it comes back
     * (drain_loaded finds no job for it). */
    while (e->fetching) {
        EngineJob *j = e->fetching;
        e->fetching = j->qnext;
        j->qnext = NULL;
        batch_core_readd(sh->core, &j->core, NULL);
    }
    /* Those whose reads never started: their reads go here. */
    while (e->fetch_wait) {
        EngineJob *j = e->fetch_wait;
        e->fetch_wait = j->qnext;
        j->qnext = NULL;
        batch_core_fetch_free(j->core.fetch);
        batch_core_readd(sh->core, &j->core, NULL);
    }
    e->fetch_wait_tail = NULL;
    batch_core_reset(sh->core);    /* ends every session, empties the slots */
    if (sh->on_kv_events) sh->on_kv_events(sh);
    CRIT_END();
    /* Caches may hold a half-written prefix or snapshot. */
    prefix_cache_reset(sh->slot0_cache);
    prompt_store_clear(sh->pstore);
    if (sh->slot0) sh->slot0->current_pos = 0;
    e->in_use = 0;
    for (EngineJob *j = e->jobs; j; ) {
        EngineJob *nx = j->next;
        if (j->started && !j->finishing && !DAVROS_DST_BUG(DST_BUG_RESTART_DROPS_RUN)) {
            j->started = 0;
            release_out(j);
            reject(e, j, 503, e->lost ? LOST_WHY : "The engine restarted; retry the request");
        } else if (!j->started && !j->queued && !j->finishing) {
            /* 2026-11-11 (test_engine_restart call_dies_test, an injection
             * point holding the engine inside on_admit): the old engine died
             * after linking the job and before queueing or starting it.
             * Nothing would ever answer it. Admit it again, or free it if its
             * request is gone (tests/dst, yields at the decision sites). */
            list_remove(e, j);
            if (j->orphaned) free_job(j);
            else on_admit(e, j);
        }
        j = nx;
    }
    grant(e);
    report_positions(e);
    publish(e);
}

const char *engine_name(const EngineShared *sh) {
    return sh->reg_name ? sh->reg_name : "engine";
}

xtc_pid_t engine_lookup(EngineShared *sh) {
    xtc_pid_t p = XTC_PID_NONE;
    if (sh->reg && xtc_reg_get(sh->reg, engine_name(sh), &p) == XTC_OK) return p;
    /* No name: between incarnations (the supervisor dropped the dead
     * one's), or no app registry. The last published pid is then the dead
     * engine's, which callers already handle (a failed send, an immediate
     * DOWN from xtc_monitor). */
    return xtc_atomic_pid_load(&sh->pid);
}

int engine_admit(EngineShared *sh, EngineJob *job) {
    /* Refused only once the engine shut down (or never started in a server
     * without a registry). With no name registered the engine is between
     * incarnations: the successor drains the inbox when it starts. */
    if (atomic_load(&sh->shutdown) || (!sh->reg && xtc_pid_is_none(xtc_atomic_pid_load(&sh->pid))))
        return -1;
    uintptr_t head = atomic_load(&sh->inbox);
    do job->inbox_next = (EngineJob *)head;
    while (!atomic_compare_exchange_weak(&sh->inbox, &head, (uintptr_t)job));
    /* The wake must arrive: an idle engine blocks in xtc_recv and reads
     * the inbox only when a message comes. xtc_send may refuse with
     * XTC_E_AGAIN while the mailbox has room (libxtc's cap is a soft
     * limit; the simulator's proc.mbox.spurious_full does it on a seeded
     * coin), and the job then waited forever (tests/dst seed
     * 0x674de43e241bda38, DST_SHAPE=2x2). So wait for room, a bounded
     * while: a mailbox that stays full belongs to an engine that drains
     * the inbox after its next message anyway. A dead engine (XTC_E_INVAL
     * at once) leaves the job to its successor, which drains the inbox
     * when it starts. */
    uint8_t wake = ENGINE_ADMIT;
    const int64_t t0 = xtc_clock_mono();
    (void)xtc_send_wait(engine_lookup(sh), &wake, 1, ENGINE_ADMIT_WAIT_NS);
    /* A wait this long means the engine's mailbox was refusing sends: counted
     * (davros_engine_admit_waits_total), as it delays the admission. */
    if (xtc_clock_mono() - t0 > ENGINE_ADMIT_SLOW_NS) atomic_fetch_add(&sh->admit_waits, 1);
    return 0;
}

/* Takes every job pushed since the last call and admits them in push order.
 * The jobs taken but not yet admitted live in e->admitting (engine state,
 * which survives a restart), so a kill while one of them is being admitted
 * loses none: the next incarnation admits the rest. 2026-11-11, found by
 * tests/dst once the decision sites could park the engine: the list was a
 * local variable, and a kill inside on_admit dropped every job after the
 * current one; their requests waited forever. */
static void drain_inbox(Engine *e) {
    EngineJob *lifo = (EngineJob *)atomic_exchange(&e->sh->inbox, (uintptr_t)0);
    if (lifo) {
        EngineJob *fifo = NULL;
        while (lifo) {
            EngineJob *nx = lifo->inbox_next;
            lifo->inbox_next = fifo;
            fifo = lifo;
            lifo = nx;
        }
        CRIT_BEGIN();
        EngineJob **tail = &e->admitting;    /* append after any left by a dead incarnation */
        while (*tail) tail = &(*tail)->inbox_next;
        *tail = fifo;
        CRIT_END();
    }
    while (e->admitting) {
        EngineJob *job = e->admitting;
        CRIT_BEGIN();
        e->admitting = job->inbox_next;
        job->inbox_next = NULL;
        CRIT_END();
        on_admit(e, job);
    }
}

void engine_shared_fini(EngineShared *sh) {
    if (!sh) return;
    /* An engine killed while it handled a message (an app stop, a process
     * child's end) left it for a successor that never came. */
    if (sh->state && sh->state->cur_msg) xtc_free(sh->state->cur_msg);
    /* Reads that came back to an engine that never took them. */
    for (EngineFetch *ef = (EngineFetch *)atomic_exchange(&sh->kv_loaded, (uintptr_t)0); ef; ) {
        EngineFetch *nx = ef->next;
        batch_core_fetch_free(ef->f);
        free(ef);
        ef = nx;
    }
    if (sh->state && sh->state->fence.fd >= 0) close(sh->state->fence.fd);
    free(sh->state);
    sh->state = NULL;
}

typedef struct { uint64_t ref; } CallMatch;

/* The engine's reply, or the DOWN of the call's monitor. A DOWN counts only
 * when libxtc sent it (XTC_MSG_SYS): its layout is public, so a peer could
 * send the same bytes. */
static int match_call(const xtc_msg_info_t *msg, void *ud) {
    const CallMatch *cm = (const CallMatch *)ud;
    if (msg->data_size >= sizeof(EngineReplyMsg) && ((const uint8_t *)msg->data)[0] == ENGINE_REPLY)
        return 1;
    xtc_down_info_t di = XTC_DOWN_INFO_INIT;
    return (msg->flags & XTC_MSG_SYS) && xtc_down_info(msg->data, msg->data_size, &di) == XTC_OK &&
           di.ref == cm->ref;
}

/* 2026-11-11: the server's copy waited the full 5 s for a dead engine. The
 * monitor ends with the call (XTC_DEMONITOR_FLUSH), so a long-lived caller
 * collects no stale DOWN when the engine later dies. The receive starts at
 * a mark taken before the monitor and the send, so the wait never walks
 * the messages already queued for the caller (libxtc 2.3). */
int engine_call(EngineShared *sh, uint8_t kind, const char *id, int64_t timeout_ns) {
    EngineCancelMsg m;
    memset(&m, 0, sizeof(m));
    m.kind = kind;
    m.reply_to = xtc_self();
    if (id) snprintf(m.public_id, sizeof(m.public_id), "%s", id);
    xtc_pid_t eng = engine_lookup(sh);
    CallMatch cm = { 0 };
    uint64_t mark = 0;
    if (xtc_pid_is_none(eng) || xtc_recv_mark(&mark) != XTC_OK || xtc_monitor(eng, &cm.ref) != XTC_OK)
        return -1;
    void *r = NULL;
    size_t rs = 0;
    int ok = -1;
    if (xtc_send(eng, &m, sizeof(m)) == XTC_OK &&
        xtc_recv_match_info(mark, match_call, &cm, &r, &rs, NULL, timeout_ns) == XTC_OK &&
        rs >= sizeof(EngineReplyMsg) && ((uint8_t *)r)[0] == ENGINE_REPLY)
        ok = ((EngineReplyMsg *)r)->ok;
    xtc_free(r);
    (void)xtc_demonitor(cm.ref, XTC_DEMONITOR_FLUSH);
    return ok;
}

/* The registry wakes a waiter only for a live holder of the name, so a
 * waiter reads sh->shutdown itself, this often. */
#define RESTART_WAIT_SLICE_NS (100LL * 1000 * 1000)

/* Woken by the supervisor's naming of the next incarnation, not a timer.
 * A successor that dies before we monitor it answers with an immediate
 * DOWN; one that is already gone again is skipped. */
xtc_pid_t engine_wait_restart(EngineShared *sh, xtc_pid_t old, int64_t timeout_ns) {
    if (!sh->reg) return XTC_PID_NONE;
    int64_t end = xtc_clock_mono() + timeout_ns;
    xtc_pid_t not_pid = old;
    for (;;) {
        int64_t left = end - xtc_clock_mono();
        if (left < 0) left = 0;
        const int64_t slice = left < RESTART_WAIT_SLICE_NS ? left : RESTART_WAIT_SLICE_NS;
        xtc_pid_t p = XTC_PID_NONE;
        uint64_t ref;
        if (atomic_load(&sh->shutdown)) return XTC_PID_NONE;
        int rc = xtc_reg_whereis_wait(sh->reg, engine_name(sh), not_pid, slice, &p);
        if (xtc_err_is_timeout(rc) && slice < left) continue;
        if (rc != XTC_OK) return XTC_PID_NONE;
        if (xtc_monitor(p, &ref) == XTC_OK) return p;
        not_pid = p;
    }
}

void engine_main(void *arg) {
    EngineShared *sh = (EngineShared *)arg;
    if (!sh->state) {
        sh->state = (Engine *)calloc(1, sizeof(Engine));
        if (!sh->state) { DLOG_ERROR("[engine] out of memory"); return; }
        sh->state->sh = sh;
        sh->state->fence = (DvFence)DV_FENCE_NONE;
        sh->state->waiter = XTC_PID_NONE;
    }
    Engine *e = sh->state;
    xtc_atomic_pid_store(&sh->pid, xtc_self());
    if (e->incarnation++ > 0) begin_recovery(e);
    publish(e);
    for (;;) {
        drain_inbox(e);
        drain_loaded(e);
        if (e->fetch_wait && !e->recovering) start_fetches(e);   /* a charged read was freed? */
        if (e->shutdown && !e->jobs && !e->admitting && device_quiet(e) &&
            !atomic_load(&sh->inbox) && !e->fetches_out) {
            if (sh->on_drained) sh->on_drained(sh);
            break;
        }
        if (e->room_retry) { e->room_retry = 0; resend_finished(e, XTC_PID_NONE, 0); }
        if (e->grant_skipped) { grant(e); report_positions(e); }
        if (e->pressure && device_quiet(e)) {
            e->pressure = 0;
            if (sh->pstore && sh->pstore->n > 0) {
                DLOG_WARN("[engine] memory pressure: dropping {} prompt snapshots ({} MB)",
                          sh->pstore->n, sh->pstore->bytes_used >> 20);
                prompt_store_clear(sh->pstore);
                atomic_fetch_add(&sh->pressure_drops, 1);
            }
        }
        kick_device(e);
        publish(e);
        int64_t d = next_deadline(e), timeout = -1;
        if (d) {
            timeout = d - xtc_clock_mono();
            if (timeout < 0) timeout = 0;
        }
        if (e->room_retry && (timeout < 0 || timeout > 1000000LL)) timeout = 1000000LL;
        if (e->grant_skipped && (timeout < 0 || timeout > 1000000LL)) timeout = 1000000LL;
        /* Reads waiting for room: with --engines N the store's read_cap is
         * shared, and another engine's core frees a charge without telling
         * this one. */
        if (e->fetch_wait && (timeout < 0 || timeout > 1000000LL)) timeout = 1000000LL;
        /* 2026-11-11 (tests/dst, libxtc's proc.mbox.spurious_full buggify): a
         * refused submit was retried only when the next message arrived, so a
         * granted job with nothing else in flight waited forever. */
        if (e->submit_failed && (timeout < 0 || timeout > 1000000LL)) timeout = 1000000LL;
        /* Recovering: the device's DONE may have gone to the dead engine just
         * before set_owner, so also poll for idle. */
        if (e->recovering && (timeout < 0 || timeout > 5000000LL)) timeout = 5000000LL;
        int64_t hd = hang_deadline(e);
        if (hd) {
            int64_t ht = hd - xtc_clock_mono();
            if (ht < 0) ht = 0;
            if (timeout < 0 || ht < timeout) timeout = ht;
        }
        void *msg = NULL;
        size_t sz = 0;
        int rc = xtc_recv(&msg, &sz, timeout);
        if (rc == XTC_OK) {
            e->cur_msg = msg;
            handle(e, msg, sz);
            e->cur_msg = NULL;
            xtc_free(msg);
            drain_inbox(e);   /* an ENGINE_ADMIT wake-up: admit before the next wait */
            drain_loaded(e);
        }
        if (e->recovering && dev_idle(sh)) finish_recovery(e);
        check_hang(e, rc == XTC_OK);
        if (d && xtc_clock_mono() >= d) expire_queue(e);
    }
    if (!xtc_pid_is_none(e->waiter)) {
        uint8_t stop = ENGINE_ADMIT;            /* any non-fence message ends the waiter */
        (void)xtc_send(e->waiter, &stop, 1);
        e->waiter = XTC_PID_NONE;
    }
    xtc_atomic_pid_store(&sh->pid, XTC_PID_NONE);
    publish(e);
}

/* A killed or faulted engine never reaches the line above: its pid stays
 * published until the successor stores its own. */
