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
#include "engine/engine.h"

#include <xtc_app.h>

#include <stddef.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* An unsent backlog above this cancels the job: the client is not reading. */
#define ENGINE_SLOW_CLIENT_BYTES (1u << 20)

typedef struct {
    EngineShared *sh;
    EngineJob    *jobs;            /* every admitted job (queued, running, finishing) */
    EngineJob    *q_head, *q_tail; /* FIFO of queued jobs */
    int           n_waiting;
    int           in_use;
    EngineJob    *exclusive;       /* granted exclusive job, NULL if none */
    EngineJob    *running_exclusive;
    int           device_busy;
    uint64_t      device_tag;
    int           core_jobs;       /* batched jobs handed to the core, not done */
    EngineJob    *core_pending;    /* granted batched jobs not yet added to the core */
    int           n_undelivered;   /* finished jobs whose DONE/REJECTED is not delivered */
    int           shutdown;
} Engine;

/* ── Sending to requests ──────────────────────────────────────────────── */

static int send_job_msg(xtc_pid_t to, uint8_t kind, EngineJob *job) {
    EngineJobMsg m = { kind, job };
    return xtc_send(to, &m, sizeof(m));
}

/* Sends pending NUL-separated pieces as one ENGINE_PIECES message. On a full
 * mailbox the bytes stay buffered (the next flush retries). Returns the send
 * result (XTC_OK when nothing was pending). */
static int flush_pieces(xtc_pid_t to, char **buf, size_t *len) {
    if (*len == 0) return XTC_OK;
    char *m = (char *)xtc_malloc(*len + 1);
    if (!m) return XTC_E_NOMEM;
    m[0] = ENGINE_PIECES;
    memcpy(m + 1, *buf, *len);
    int rc = xtc_send_owned(to, m, *len + 1);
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
    (void)flush_pieces(job->requester, &job->ex_out, &job->ex_len);
    return 0;
}

int engine_job_cancelled(EngineJob *job) { return atomic_load(&job->cancel) != 0; }

/* ── Job list and queue ───────────────────────────────────────────────── */

static void list_remove(Engine *e, EngineJob *job) {
    for (EngineJob **pp = &e->jobs; *pp; pp = &(*pp)->next)
        if (*pp == job) { *pp = job->next; job->next = NULL; return; }
}

static void queue_remove(Engine *e, EngineJob *job) {
    EngineJob *prev = NULL;
    for (EngineJob *it = e->q_head; it; prev = it, it = it->qnext) {
        if (it != job) continue;
        if (prev) prev->qnext = it->qnext; else e->q_head = it->qnext;
        if (e->q_tail == it) e->q_tail = prev;
        job->qnext = NULL;
        job->queued = 0;
        e->n_waiting--;
        return;
    }
}

static void publish(Engine *e) {
    atomic_store(&e->sh->in_use, e->in_use);
    atomic_store(&e->sh->waiting, e->n_waiting);
    if (e->sh->core && !e->device_busy)
        atomic_store(&e->sh->kv_committed, batch_core_kv_committed(e->sh->core));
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
    int rc = flush_pieces(job->requester, &job->ex_out, &job->ex_len);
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
        job->next = e->jobs;              /* not delivered: keep it */
        e->jobs = job;
    }
    if (rc == XTC_E_AGAIN || rc == XTC_E_NOMEM) return 0;
    /* fallthrough: the requester is gone */
    list_remove(e, job);                  /* the request proc is gone */
    free_job(job);
    return 1;
}

/* The job is finished; hand it back to its request (now or on a retry). */
static void hand_back(Engine *e, EngineJob *job, uint8_t kind) {
    job->finishing = 1;
    job->hb_kind = kind;
    if (!deliver(e, job)) e->n_undelivered++;
}

static void retry_deliveries(Engine *e) {
    for (EngineJob *j = e->jobs; j && e->n_undelivered > 0; ) {
        EngineJob *nx = j->next;
        if (j->finishing && deliver(e, j)) e->n_undelivered--;
        j = nx;
    }
}

static void reject(Engine *e, EngineJob *job, int status, const char *why) {
    job->reject_status = status;
    job->reject_why = why;
    hand_back(e, job, ENGINE_REJECTED);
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

static void start_job(Engine *e, EngineJob *job) {
    job->started = 1;
    e->in_use += job->units;
    (void)send_job_msg(job->requester, ENGINE_STARTED, job);
    if (job->kind == ENGINE_JOB_EXCLUSIVE) {
        e->exclusive = job;
    } else {
        job->core.next = NULL;
        job->qnext = e->core_pending;            /* reuse qnext: not queued any more */
        e->core_pending = job;
    }
}

/* Grants units from the head of the queue, in order, while they fit. */
static void grant(Engine *e) {
    int changed = 0;
    while (e->q_head && e->in_use + e->q_head->units <= e->sh->capacity) {
        EngineJob *job = e->q_head;
        queue_remove(e, job);
        start_job(e, job);
        changed = 1;
    }
    if (changed) report_positions(e);
}

/* ── Device jobs ──────────────────────────────────────────────────────── */

static void device_run_exclusive(void *arg) {
    EngineJob *job = (EngineJob *)arg;
    job->eng->run_exclusive(job, job->eng->run_exclusive_ud);
}

static void device_run_core(void *arg) {
    batch_core_iterate((BatchCore *)arg);
}

/* Starts the next device job when the device is idle. */
static void kick_device(Engine *e) {
    if (e->device_busy) return;
    EngineShared *sh = e->sh;
    xtc_pid_t self = xtc_self();
    if (e->exclusive && !e->running_exclusive) {
        EngineJob *job = e->exclusive;
        if (device_worker_submit(sh->device, device_run_exclusive, job, self, ++e->device_tag) == 0) {
            e->running_exclusive = job;
            e->device_busy = 1;
        }
        return;
    }
    if (!sh->core) return;
    /* Granted batched jobs join the core in grant order (the list is LIFO). */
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
    if (!batch_core_busy(sh->core)) return;
    if (device_worker_submit(sh->device, device_run_core, sh->core, self, ++e->device_tag) == 0)
        e->device_busy = 1;
}

static EngineJob *job_of_core(BatchCoreJob *cj) {
    return (EngineJob *)((char *)cj - offsetof(EngineJob, core));
}

/* Forwards pieces of every running batched job; cancels jobs whose client is
 * not reading. Device idle. */
static void flush_core_pieces(Engine *e) {
    for (EngineJob *j = e->jobs; j; j = j->next) {
        if (j->kind != ENGINE_JOB_BATCHED || !j->started) continue;
        BatchCoreJob *cj = &j->core;
        if (cj->out_len) {
            if (append(&j->ex_out, &j->ex_len, &j->ex_cap, cj->out, cj->out_len) != 0)
                atomic_store(&j->cancel, 1);
            cj->out_len = 0;
            cj->out_pieces = 0;
        }
        if (!j->orphaned) (void)flush_pieces(j->requester, &j->ex_out, &j->ex_len);
        if (j->ex_len > ENGINE_SLOW_CLIENT_BYTES) atomic_store(&j->cancel, 1);
    }
}

static void finish_job(Engine *e, EngineJob *job) {
    e->in_use -= job->units;
    if (e->in_use < 0) e->in_use = 0;
    hand_back(e, job, ENGINE_DONE);
}

static void on_device_done(Engine *e) {
    e->device_busy = 0;
    if (e->running_exclusive) {
        EngineJob *job = e->running_exclusive;
        e->running_exclusive = NULL;
        e->exclusive = NULL;
        finish_job(e, job);
    } else if (e->sh->core) {
        flush_core_pieces(e);
        BatchCoreJob *cj;
        while ((cj = batch_core_take_done(e->sh->core)) != NULL) {
            e->core_jobs--;
            finish_job(e, job_of_core(cj));
        }
    }
    grant(e);
    publish(e);
}

/* ── Messages ─────────────────────────────────────────────────────────── */

static void on_admit(Engine *e, EngineJob *job) {
    EngineShared *sh = e->sh;
    for (EngineJob *j = e->jobs; j; j = j->next)
        if (j == job) {   /* a caller bug; re-linking it would corrupt the list */
            fprintf(stderr, "[engine] job %s admitted twice; ignored\n", job->public_id);
            return;
        }
    job->eng = sh;
    atomic_store(&job->cancel, 0);
    job->queued = job->started = job->finishing = job->orphaned = 0;
    job->last_position = 0;
    job->ex_len = 0;
    job->gp.stats = &job->stats;
    job->units = job->kind == ENGINE_JOB_BATCHED && sh->core ? 1 : sh->capacity;
    if (job->kind == ENGINE_JOB_BATCHED && !sh->core) job->kind = ENGINE_JOB_EXCLUSIVE;
    job->next = e->jobs;
    e->jobs = job;
    if (e->shutdown) { reject(e, job, 503, "Server is shutting down"); return; }
    uint64_t ref;
    (void)xtc_monitor(job->requester, &ref);   /* DOWN: the request proc died */

    if (!e->q_head && e->in_use + job->units <= sh->capacity) { start_job(e, job); return; }
    if (sh->max_waiting <= 0 || e->n_waiting >= sh->max_waiting) {
        reject(e, job, 429, sh->max_waiting > 0 ? "Generation queue is full"
                                               : "Another generation is already in flight");
        return;
    }
    job->queued = 1;
    job->qnext = NULL;
    job->deadline_ns = sh->queue_timeout_s > 0
                       ? xtc_clock_mono() + (int64_t)sh->queue_timeout_s * 1000000000LL : 0;
    if (e->q_tail) e->q_tail->qnext = job; else e->q_head = job;
    e->q_tail = job;
    e->n_waiting++;
    report_positions(e);
}

static EngineJob *find_by_id(Engine *e, const char *public_id) {
    for (EngineJob *j = e->jobs; j; j = j->next)
        if (!j->finishing && strcmp(j->public_id, public_id) == 0) return j;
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
        hand_back(e, job, ENGINE_DONE);
        grant(e);                 /* it may have held back smaller requests */
        report_positions(e);
    }
    return 1;
}

static void on_down(Engine *e, xtc_pid_t pid) {
    for (EngineJob *j = e->jobs; j; ) {
        EngineJob *nx = j->next;
        if (xtc_pid_eq(j->requester, pid)) {
            j->orphaned = 1;
            if (j->finishing) { if (deliver(e, j)) e->n_undelivered--; }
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
    if (xtc_down_decode_ex(msg, sz, &di) == XTC_OK) { on_down(e, di.pid); return; }
    if (xtc_app_is_shutdown_msg(msg, sz)) { begin_shutdown(e); return; }
    if (sz < 1) return;
    switch (((const uint8_t *)msg)[0]) {
    case DEVICE_MSG_DONE:
        if (sz >= sizeof(DeviceDone) && ((const DeviceDone *)msg)->tag == e->device_tag)
            on_device_done(e);
        break;
    case ENGINE_ADMIT:
        if (sz >= sizeof(EngineAdmitMsg)) on_admit(e, ((const EngineAdmitMsg *)msg)->job);
        break;
    case ENGINE_CANCEL:
    case ENGINE_CANCEL_BY_ID: {
        if (sz < sizeof(EngineCancelMsg)) break;
        const EngineCancelMsg *m = (const EngineCancelMsg *)msg;
        char id[sizeof(m->public_id)];
        memcpy(id, m->public_id, sizeof(id));
        id[sizeof(id) - 1] = '\0';
        int ok = cancel_job(e, find_by_id(e, id));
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
        int ok = e->in_use == 0 && !e->q_head && !e->device_busy;
        if (ok) {
            prompt_store_clear(e->sh->pstore);
            prefix_cache_reset(e->sh->slot0_cache);
            batch_core_reset_caches(e->sh->core);
        }
        EngineReplyMsg r = { ENGINE_REPLY, ok };
        (void)xtc_send(m->reply_to, &r, sizeof(r));
        break;
    }
    default:
        break;
    }
}

void engine_main(void *arg) {
    Engine e;
    memset(&e, 0, sizeof(e));
    e.sh = (EngineShared *)arg;
    xtc_atomic_pid_store(&e.sh->pid, xtc_self());
    publish(&e);
    for (;;) {
        if (e.shutdown && !e.jobs && !e.device_busy) break;
        retry_deliveries(&e);
        kick_device(&e);
        publish(&e);
        int64_t d = next_deadline(&e), timeout = -1;
        if (d) {
            timeout = d - xtc_clock_mono();
            if (timeout < 0) timeout = 0;
        }
        if (e.n_undelivered > 0 && (timeout < 0 || timeout > 2000000LL))
            timeout = 2000000LL;              /* a request's mailbox was full: retry soon */
        void *msg = NULL;
        size_t sz = 0;
        int rc = xtc_recv(&msg, &sz, timeout);
        if (rc == XTC_OK) {
            handle(&e, msg, sz);
            xtc_free(msg);
        }
        if (d && xtc_clock_mono() >= d) expire_queue(&e);
    }
    xtc_atomic_pid_store(&e.sh->pid, XTC_PID_NONE);
    publish(&e);
}
