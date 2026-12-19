/*
 * engine/engine_link.c: the engine's messages across a process boundary
 * (engine/engine_link.h). The parent's engine link first, then the
 * child's root and parent link, which share the record format.
 */
#include "engine/engine_link.h"

#include "core/log.h"

#include <xtc_app.h>
#include <xtc_proc.h>
#include <xtc_recovery.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* Planted bugs for tests/dst/engine.c's link runs (make check-dst-bugs). */
#ifdef DAVROS_DST_INJECT_BUG
#  define LINK_DST_BUG(n) ((DAVROS_DST_INJECT_BUG) == (n))
#else
#  define LINK_DST_BUG(n) 0
#endif
#define DST_BUG_LINK_READMIT_STARTED 24   /* a job the parent saw start goes to the next child */
#define DST_BUG_LINK_HELD_UNORDERED  25   /* held jobs go to the next child newest first */
#define DST_BUG_LINK_UNSTARTED_LOST  26   /* a child's death leaves its unstarted jobs in it */
#define DST_BUG_LINK_SNAPSHOT_KEPT   27   /* a child's death keeps its last snapshot */

#define EP_ALIGN 8u
#define EP_SLOW_CLIENT_BYTES (1u << 20)   /* as engine.c's ENGINE_SLOW_CLIENT_BYTES */
/* A frame the parent link sends holds at most this many bytes of records
 * (xtc_xproc's XTC_XPROC_MSG_MAX is 1 MiB; a record past it goes alone). */
#define EP_FRAME_SOFT_MAX (256u * 1024u)

#define RESTART_WHY  "The engine restarted; retry the request"
#define TWICE_WHY    "the engine process died twice while this request was queued"
#define RESTARTING_WHY "The engine is restarting; retry the request"

typedef struct {
    uint8_t  kind, eng;
    uint16_t pad;
    uint32_t len;
    uint64_t id;
} EpRec;

/* ── Records ──────────────────────────────────────────────────────────── */

typedef struct { unsigned char *p; size_t n, cap; } Buf;

static int buf_add(Buf *b, uint8_t kind, int eng, uint64_t id, const void *data, size_t n) {
    size_t pad = (EP_ALIGN - n % EP_ALIGN) % EP_ALIGN, need = sizeof(EpRec) + n + pad;
    if (n > UINT32_MAX) return -1;
    if (b->n + need > b->cap) {
        size_t c = b->cap ? b->cap : 4096;
        while (c < b->n + need) c *= 2;
        unsigned char *np = (unsigned char *)realloc(b->p, c);
        if (!np) return -1;
        b->p = np;
        b->cap = c;
    }
    EpRec r = { kind, (uint8_t)eng, 0, (uint32_t)n, id };
    memcpy(b->p + b->n, &r, sizeof(r));
    if (n) memcpy(b->p + b->n + sizeof(r), data, n);
    memset(b->p + b->n + sizeof(r) + n, 0, pad);
    b->n += need;
    return 0;
}

/* Walks the records of one frame: fn(rec, payload, ud) for each, in order.
 * Returns -1 on a malformed frame (what came before was handled). */
typedef void (*RecFn)(const EpRec *r, const unsigned char *payload, void *ud);

static int for_each_rec(const void *frame, size_t len, RecFn fn, void *ud) {
    const unsigned char *p = (const unsigned char *)frame;
    size_t off = 0;
    while (off < len) {
        EpRec r;
        if (len - off < sizeof(r)) return -1;
        memcpy(&r, p + off, sizeof(r));
        size_t pad = (EP_ALIGN - r.len % EP_ALIGN) % EP_ALIGN;
        if ((size_t)r.len + pad > len - off - sizeof(r)) return -1;
        fn(&r, p + off + sizeof(r), ud);
        off += sizeof(r) + r.len + pad;
    }
    return 0;
}

/* ── Snapshots ────────────────────────────────────────────────────────── */

void engine_snapshot_fill(const EngineShared *sh, EpEngineSnap *s) {
    memset(s, 0, sizeof(*s));
    s->in_use = atomic_load(&sh->in_use);
    s->waiting = atomic_load(&sh->waiting);
    s->capacity = sh->capacity;
    s->recovering = atomic_load(&sh->recovering);
    s->hung = atomic_load(&sh->hung);
    s->lost = atomic_load(&sh->lost);
    s->shutdown = atomic_load(&sh->shutdown);
    s->pressure_drops = atomic_load(&sh->pressure_drops);
    s->kv_committed = atomic_load(&sh->kv_committed);
    s->queued_tokens = atomic_load(&sh->queued_tokens);
    s->admit_waits = atomic_load(&sh->admit_waits);
    s->cancelled_total = atomic_load(&sh->cancelled_total);
    s->fence_waits = (int64_t)atomic_load(&sh->fence_waits);
    s->preemptions = batch_core_preemptions(sh->core);
    s->spec_proposed = batch_core_spec_proposed(sh->core);
    s->spec_accepted = batch_core_spec_accepted(sh->core);
    s->kv_disk_skips = batch_core_kv_disk_skips(sh->core);
    s->prefill_rows = batch_core_prefill_rows(sh->core);
    s->prefill_declined = batch_core_prefill_declined(sh->core);
    s->prefill_chunks[0] = batch_core_prefill_chunks(sh->core, 0);
    s->prefill_chunks[1] = batch_core_prefill_chunks(sh->core, 1);
    BatchCoreDemotes dm;
    memset(&dm, 0, sizeof(dm));
    batch_core_demotes(sh->core, &dm);
    s->demotes[0] = dm.done;
    s->demotes[1] = dm.abandoned;
    s->demotes[2] = dm.lost;
    s->demotes[3] = dm.wasted;
    s->demotes[4] = dm.refused;
    for (int d = 0; d < ENGINE_MAX_DEVICES; d++)
        s->idle_with_work_ns[d] = atomic_load(&sh->idle_with_work_ns[d]);
    s->n_groups = sh->core ? batch_core_groups(sh->core) : 0;
    if (s->n_groups > EP_MAX_GROUPS) s->n_groups = EP_MAX_GROUPS;
    for (int g = 0; g < s->n_groups; g++) s->started[g] = batch_core_started(sh->core, g);
}

void engine_counters(const EngineShared *sh, EpEngineSnap *out) {
    if (!sh->link) { engine_snapshot_fill(sh, out); return; }
    EpSnapshot snap;
    if (engine_link_snapshot(sh->link, &snap) == 0 && sh->link_index < snap.n_engines)
        *out = snap.eng[sh->link_index];
    else
        memset(out, 0, sizeof(*out));
}

int engine_link_snapshot(EngineLink *l, EpSnapshot *out) {
    for (int tries = 0; tries < 1000; tries++) {
        unsigned a = atomic_load(&l->snap_seq);
        if (a & 1) continue;
        memcpy(out, &l->snap, sizeof(*out));
        /* A zeroed snapshot (none yet, or the child died) has no engines. */
        if (atomic_load(&l->snap_seq) == a) return out->n_engines > 0 ? 0 : -1;
    }
    return -1;
}

/* The link proc is the only writer: an odd sequence while it writes. */
static void snap_store(EngineLink *l, const EpSnapshot *s) {
    atomic_fetch_add(&l->snap_seq, 1);
    if (s) memcpy(&l->snap, s, sizeof(l->snap));
    else memset(&l->snap, 0, sizeof(l->snap));
    atomic_fetch_add(&l->snap_seq, 1);
}

/* ── The parent's engine link ─────────────────────────────────────────── */

/* A job the link holds: it reuses the engine-owned fields of EngineJob as
 * the engine does (next: the link's job list; qnext: the held list;
 * admit_seq: the admission order; deadline_ns: the queue timeout while
 * held; started, queued, finishing, orphaned; ex_out: pieces a full
 * mailbox refused), plus link_id and link_deaths. */
typedef struct EngineLinkState {
    EngineJob *jobs;            /* every job the link holds, newest first */
    EngineJob *admitting;       /* taken from an inbox, not yet admitted (as engine.c) */
    long long  seq;             /* EngineJob.link_id and admit_seq */
    int        incarnation;
    int        hello;           /* the current child said hello */
    int        child_live;      /* a child was started and its death not yet handled */
    int        shutdown;        /* the app's drain began */
    int        capacity[EP_MAX_ENGINES];
    uint64_t   call_seq;
    /* A call in flight to the child (one at a time per caller): the tag
     * and who waits. */
    struct LinkCall { uint64_t tag; xtc_pid_t reply_to; } calls[32];
    int        n_calls;
    Buf        out;             /* records waiting for the sender */
    xtc_pid_t  sender;          /* the proc that writes the channel */
    xtc_pid_t  child;           /* where the child's frames and death come from */
    xtc_pid_t  self_pid;        /* this incarnation (the next drops its names) */
} EngineLinkState;

static EngineLinkState *link_state(EngineLink *l) {
    if (!l->state) l->state = (EngineLinkState *)calloc(1, sizeof(EngineLinkState));
    return l->state;
}

static int eng_index(const EngineLink *l, const EngineShared *sh) {
    for (int k = 0; k < l->n_eng; k++) if (l->eng[k] == sh) return k;
    return 0;
}

static EngineJob *find_job(EngineLinkState *s, uint64_t id) {
    for (EngineJob *j = s->jobs; j; j = j->next) if (j->link_id == id) return j;
    return NULL;
}

static void list_remove(EngineLinkState *s, EngineJob *job) {
    for (EngineJob **pp = &s->jobs; *pp; pp = &(*pp)->next)
        if (*pp == job) { *pp = job->next; job->next = NULL; return; }
}

/* A job's state in the link, in EngineJob's engine-owned fields: queued
 * 1 while the current child holds it (0: held here, for the next child),
 * started once the parent saw it start, finishing once answered. */
static int is_held(const EngineJob *j) { return !j->queued && !j->finishing; }

static int held_on(const EngineLinkState *s, const EngineShared *sh) {
    int n = 0;
    for (const EngineJob *j = s->jobs; j; j = j->next) n += j->eng == sh && is_held(j);
    return n;
}

/* What request procs and the server read without a message: each engine's
 * units held and requests waiting, as engine.c publishes them. */
static void publish(EngineLink *l) {
    EngineLinkState *s = l->state;
    int waiting[EP_MAX_ENGINES] = { 0 }, in_use[EP_MAX_ENGINES] = { 0 };
    long long held = 0;
    for (EngineJob *j = s->jobs; j; j = j->next) {
        if (j->finishing) continue;
        int k = eng_index(l, j->eng);
        if (j->started) in_use[k] += j->units;
        else waiting[k]++;
        held += is_held(j);
    }
    for (int k = 0; k < l->n_eng; k++) {
        atomic_store(&l->eng[k]->in_use, in_use[k]);
        atomic_store(&l->eng[k]->waiting, waiting[k]);
    }
    atomic_store(&l->held, held);
    atomic_store(&l->child_up, s->hello);
}

/* Copies a snapshot's engine state into the parent-side EngineShared the
 * server reads (in_use and waiting excepted: publish() counts those from
 * the link's own table, which is fresher). With s NULL (no child serves)
 * the engines read as recovering, as an engine reads while it restarts. */
static void publish_snapshot(EngineLink *l, const EpSnapshot *snap) {
    for (int k = 0; k < l->n_eng; k++) {
        EngineShared *sh = l->eng[k];
        EpEngineSnap z;
        memset(&z, 0, sizeof(z));
        const EpEngineSnap *e = snap && k < snap->n_engines ? &snap->eng[k] : &z;
        atomic_store(&sh->recovering, snap ? e->recovering : 1);
        atomic_store(&sh->hung, e->hung);
        atomic_store(&sh->lost, e->lost);
        atomic_store(&sh->pressure_drops, e->pressure_drops);
        atomic_store(&sh->kv_committed, e->kv_committed);
        atomic_store(&sh->queued_tokens, e->queued_tokens);
        atomic_store(&sh->admit_waits, e->admit_waits);
        atomic_store(&sh->cancelled_total, (int)e->cancelled_total);
        atomic_store(&sh->fence_waits, (unsigned long long)e->fence_waits);
        for (int d = 0; d < ENGINE_MAX_DEVICES; d++)
            atomic_store(&sh->idle_with_work_ns[d], e->idle_with_work_ns[d]);
        if (snap) sh->capacity = e->capacity;
    }
}


/* Queues a record for the sender. A record that cannot be queued (out of
 * memory) is lost: its job then waits for its queue timeout, or for the
 * child's death. */
static void out_add(EngineLinkState *s, uint8_t kind, int eng, uint64_t id, const void *p,
                    size_t n) {
    if (buf_add(&s->out, kind, eng, id, p, n) != 0)
        DLOG_ERROR("[engine-link] out of memory queueing a record for the engine process");
}

/* Hands the queued records to the sender as one message (a copy).
 * Refused (the sender's mailbox is full): kept, sent with the next. */
static void out_flush(EngineLinkState *s) {
    if (!s->out.n || xtc_pid_is_none(s->sender)) return;
    if (xtc_send(s->sender, s->out.p, s->out.n) == XTC_OK) s->out.n = 0;
}

/* The sender: writes every message it gets to the channel, in order, so
 * the link never parks on a full channel. Linked to the link: a channel
 * that broke ends both, and the link's end ends the sender. */
static void sender_main(void *arg) {
    const engine_link_ops_t *ops = (const engine_link_ops_t *)arg;
    for (;;) {
        void *m = NULL;
        size_t n = 0;
        if (xtc_recv(&m, &n, -1) != XTC_OK) continue;
        int rc = ops->send(ops->ud, m, n);
        xtc_free(m);
        if (rc != 0) { (void)xtc_exit_self(2); return; }
    }
}

/* Sends a job's pending pieces to its request; keeps them on a full
 * mailbox. */
static int flush_ex(EngineJob *job) {
    if (!job->ex_len) return XTC_OK;
    char *m = (char *)xtc_malloc(job->ex_len + 1);
    if (!m) return XTC_E_NOMEM;
    m[0] = ENGINE_PIECES;
    memcpy(m + 1, job->ex_out, job->ex_len);
    int rc = xtc_send_owned(job->requester, m, job->ex_len + 1);
    if (rc != XTC_OK) { xtc_free(m); return rc; }
    job->ex_len = 0;
    return XTC_OK;
}

static void free_ex(EngineJob *job) {
    free(job->ex_out);
    job->ex_out = NULL;
    job->ex_len = job->ex_cap = 0;
}

static void drop_job(EngineLinkState *s, EngineJob *job) {
    list_remove(s, job);
    free_ex(job);
    if (job->free_fn) job->free_fn(job);
}

/* Hands a finished job back: its pieces first, then DONE or REJECTED. On a
 * full mailbox it asks for one ROOM message and tries again then, as
 * engine.c's deliver does; a request proc that died means the link frees
 * the job. Returns 1 when the job left the link. */
static int deliver(EngineLinkState *s, EngineJob *job) {
    if (job->orphaned) { drop_job(s, job); return 1; }
    int rc = flush_ex(job);
    if (rc == XTC_OK) {
        list_remove(s, job);
        free_ex(job);
        EngineJobMsg m = { job->hb_kind, job };
        rc = xtc_send(job->requester, &m, sizeof(m));
        if (rc == XTC_OK) return 1;
        job->next = s->jobs;   /* not delivered: keep it */
        s->jobs = job;
    }
    if (rc == XTC_E_AGAIN || rc == XTC_E_NOMEM) {
        if (!job->room_ref && xtc_send_notify(job->requester, &job->room_ref) != XTC_OK)
            job->room_ref = 0;
        return 0;
    }
    drop_job(s, job);   /* the request proc is gone */
    return 1;
}

static void answer(EngineLinkState *s, EngineJob *job, uint8_t kind) {
    if (job->finishing) return;
    job->finishing = 1;
    job->queued = 0;
    job->hb_kind = kind;
    (void)deliver(s, job);
}

static void reject(EngineLinkState *s, EngineJob *job, int status, const char *why) {
    job->reject_status = status;
    job->reject_why = why;
    job->retry_after_s = 0;
    answer(s, job, ENGINE_REJECTED);
}

/* Sends a held job to the child: its spec, once. */
static void send_admit(EngineLink *l, EngineJob *job) {
    EngineLinkState *s = l->state;
    JobSpecRefs refs;
    memset(&refs, 0, sizeof(refs));
    if (l->ops->refs) l->ops->refs(l->ops->ud, job, &refs);
    unsigned char *spec = NULL;
    size_t n = 0;
    if (job_spec_write(job, &refs, &spec, &n) != 0) {
        reject(s, job, 500, "The request could not be sent to the engine process");
        return;
    }
    out_add(s, EP_ADMIT, eng_index(l, job->eng), job->link_id, spec, n);
    free(spec);
    job->queued = 1;
}

/* Sends every held job to the child, oldest first: the child's engine
 * orders them by priority, and within one priority by this order. */
static void send_held(EngineLink *l) {
    EngineLinkState *s = l->state;
    for (;;) {
        EngineJob *pick = NULL;
        for (EngineJob *j = s->jobs; j; j = j->next)
            if (is_held(j) && (!pick || (LINK_DST_BUG(DST_BUG_LINK_HELD_UNORDERED)
                                         ? j->link_id > pick->link_id
                                         : j->link_id < pick->link_id)))
                pick = j;
        if (!pick) break;
        send_admit(l, pick);
    }
}

/* The queue position a held job's client sees (a streaming client's
 * keep-alive, as the engine's own ENGINE_QUEUED). */
static void report_held(EngineLink *l) {
    EngineLinkState *s = l->state;
    for (EngineJob *j = s->jobs; j; j = j->next) {
        if (!is_held(j)) continue;
        int pos = 1;
        for (EngineJob *o = s->jobs; o; o = o->next)
            pos += o != j && o->eng == j->eng && is_held(o) && o->link_id < j->link_id;
        if (j->last_position == pos) continue;
        j->last_position = pos;
        EngineQueuedMsg m = { ENGINE_QUEUED, j, pos };
        (void)xtc_send(j->requester, &m, sizeof(m));
    }
}

/* Admits a job a request handed to one of the link's engines: held until
 * a child serves, else sent at once. */
static void on_admit(EngineLink *l, EngineJob *job) {
    EngineLinkState *s = l->state;
    for (EngineJob *j = s->jobs; j; j = j->next)
        if (j == job) {
            DLOG_ERROR("[engine-link] job {} admitted twice; ignored", job->public_id);
            return;
        }
    job->queued = job->started = job->finishing = job->orphaned = 0;
    job->last_position = 0;
    job->room_ref = 0;
    job->ex_len = 0;
    job->link_deaths = 0;
    job->link_id = (uint64_t)++s->seq;
    job->admit_seq = s->seq;
    /* The queue timeout counts from this admission, in every child. */
    job->link_deadline_ns = job->eng->queue_timeout_s > 0
        ? xtc_clock_mono() + (int64_t)job->eng->queue_timeout_s * 1000000000LL : 0;
    job->units = job->kind == ENGINE_JOB_BATCHED ? 1 : job->eng->capacity;   /* EP_STARTED says */
    job->next = s->jobs;
    s->jobs = job;
    uint64_t ref;
    (void)xtc_monitor(job->requester, &ref);   /* DOWN: the request proc died */
    if (s->shutdown) { reject(s, job, 503, "Server is shutting down"); return; }
    if (s->hello) { send_admit(l, job); return; }
    /* No child serves: held as a recovering engine queues. */
    EngineShared *sh = job->eng;
    if (sh->max_waiting <= 0 || held_on(s, sh) > sh->max_waiting) {
        reject(s, job, 503, RESTARTING_WHY);
        return;
    }
    report_held(l);
}

/* Takes every job pushed onto each engine's inbox and admits them in push
 * order. As in engine.c, the jobs taken live in the link's state until
 * admitted, so a link killed mid-way loses none. */
static void drain_inboxes(EngineLink *l) {
    EngineLinkState *s = l->state;
    for (int k = 0; k < l->n_eng; k++) {
        EngineShared *sh = l->eng[k];
        EngineJob *lifo = (EngineJob *)atomic_exchange(&sh->inbox, (uintptr_t)0);
        EngineJob *fifo = NULL;
        while (lifo) {
            EngineJob *nx = lifo->inbox_next;
            lifo->inbox_next = fifo;
            lifo->eng = sh;
            fifo = lifo;
            lifo = nx;
        }
        EngineJob **tail = &s->admitting;
        while (*tail) tail = &(*tail)->inbox_next;
        *tail = fifo;
    }
    while (s->admitting) {
        EngineJob *job = s->admitting;
        s->admitting = job->inbox_next;
        job->inbox_next = NULL;
        on_admit(l, job);
    }
}

/* A record from the child. */
typedef struct { EngineLink *l; int hello; } RecCtx;

static void on_pieces(EngineLinkState *s, EngineJob *job, const unsigned char *p, size_t n) {
    if (job->finishing) return;   /* answered */
    job->started = 1;   /* a piece follows STARTED, which may come from another sender */
    if (job->ex_len + n > EP_SLOW_CLIENT_BYTES) {
        /* A client that does not read: as engine.c, cancel its job. */
        out_add(s, EP_CANCEL, 0, job->link_id, NULL, 0);
        return;
    }
    if (job->ex_len + n > job->ex_cap) {
        size_t c = job->ex_cap ? job->ex_cap * 2 : 1024;
        while (c < job->ex_len + n) c *= 2;
        char *nb = (char *)realloc(job->ex_out, c);
        if (!nb) { out_add(s, EP_CANCEL, 0, job->link_id, NULL, 0); return; }
        job->ex_out = nb;
        job->ex_cap = c;
    }
    memcpy(job->ex_out + job->ex_len, p, n);
    job->ex_len += n;
    (void)flush_ex(job);
}

static void on_done(EngineLink *l, EngineJob *job, const unsigned char *p, size_t n) {
    if (n < sizeof(EpDone)) return;
    EpDone d;
    memcpy(&d, p, sizeof(d));
    if (l->ops->done) l->ops->done(l->ops->ud, job, &d);
    else {
        job->stats = d.stats;
        job->best_of_result = d.best_of_result;
        job->mcts_result = d.mcts_result;
    }
    answer(l->state, job, ENGINE_DONE);
}

static void on_rejected(EngineLinkState *s, EngineJob *job, const unsigned char *p, size_t n) {
    if (n < sizeof(EpRejected)) return;
    EpRejected r;
    memcpy(&r, p, sizeof(r));
    r.why[sizeof(r.why) - 1] = '\0';
    memcpy(job->reject_buf, r.why, sizeof(job->reject_buf) < sizeof(r.why)
                                   ? sizeof(job->reject_buf) : sizeof(r.why));
    job->reject_buf[sizeof(job->reject_buf) - 1] = '\0';
    job->reject_status = r.status;
    job->reject_why = job->reject_buf;
    job->retry_after_s = r.retry_after_s;
    answer(s, job, ENGINE_REJECTED);
}

static void on_reply(EngineLinkState *s, uint64_t tag, const unsigned char *p, size_t n) {
    EpReply r = { -1, 0 };
    if (n >= sizeof(r)) memcpy(&r, p, sizeof(r));
    for (int i = 0; i < s->n_calls; i++) {
        if (s->calls[i].tag != tag) continue;
        EngineReplyMsg m = { ENGINE_REPLY, r.ok };
        (void)xtc_send(s->calls[i].reply_to, &m, sizeof(m));
        s->calls[i] = s->calls[--s->n_calls];
        return;
    }
}

static void on_rec(const EpRec *r, const unsigned char *p, void *ud) {
    RecCtx *c = (RecCtx *)ud;
    EngineLinkState *s = c->l->state;
    if (r->kind == EP_HELLO) {
        EpHello h;
        memset(&h, 0, sizeof(h));
        memcpy(&h, p, r->len < sizeof(h) ? r->len : sizeof(h));
        if (h.protocol != EP_PROTOCOL) {
            DLOG_ERROR("[engine-link] the engine process speaks protocol {}, not {}",
                       (unsigned)h.protocol, EP_PROTOCOL);
            return;
        }
        /* Published before any snapshot that follows is stored: a reader
         * that sees a snapshot while child_up is 0 sees a dead child's. */
        c->hello = 1;
        atomic_store(&c->l->child_up, 1);
        return;
    }
    if (r->kind == EP_REPLY) { on_reply(s, r->id, p, r->len); return; }
    if (r->kind == EP_SNAPSHOT) {
        if (r->len < sizeof(EpSnapshot) || !atomic_load(&c->l->child_up)) return;
        EpSnapshot snap;
        memcpy(&snap, p, sizeof(snap));
        snap_store(c->l, &snap);
        publish_snapshot(c->l, &snap);
        return;
    }
    EngineJob *job = find_job(s, r->id);
    if (!job) return;   /* answered already (a cancel raced its end) */
    switch (r->kind) {
    case EP_QUEUED: {
        int32_t pos = 0;
        if (r->len >= sizeof(pos)) memcpy(&pos, p, sizeof(pos));
        if (job->finishing || pos == job->last_position) break;
        job->last_position = pos;
        EngineQueuedMsg m = { ENGINE_QUEUED, job, pos };
        (void)xtc_send(job->requester, &m, sizeof(m));
        break;
    }
    case EP_STARTED: {
        if (job->finishing) break;
        EpStarted st;
        if (r->len >= sizeof(st)) {
            memcpy(&st, p, sizeof(st));
            job->admit_seq = st.admit_seq;
            job->grant_seq = st.grant_seq;
            job->units = st.units;
        }
        job->started = 1;
        if (!job->orphaned) {
            EngineJobMsg m = { ENGINE_STARTED, job };
            (void)xtc_send(job->requester, &m, sizeof(m));
        }
        break;
    }
    case EP_PIECES: on_pieces(s, job, p, r->len); break;
    case EP_DONE: on_done(c->l, job, p, r->len); break;
    case EP_REJECTED: on_rejected(s, job, p, r->len); break;
    default: break;
    }
}

/* The child died; every frame it sent has been handled. A job the parent
 * saw start gets the 503 a restart gives; one that had not keeps its
 * place, unless it was in the child at two deaths in a row. */
static void on_child_death(EngineLink *l) {
    EngineLinkState *s = l->state;
    s->hello = 0;
    s->child_live = 0;
    s->n_calls = 0;   /* their callers' engine_call monitors see the link's DOWN */
    /* The dead child's state goes before child_up does, so a reader that
     * sees child_up 0 never finds it. */
    if (!LINK_DST_BUG(DST_BUG_LINK_SNAPSHOT_KEPT)) {
        snap_store(l, NULL);
        publish_snapshot(l, NULL);
    }
    atomic_store(&l->child_up, 0);
    atomic_fetch_add(&l->child_deaths, 1);
    EngineJob *next;
    for (EngineJob *j = s->jobs; j; j = next) {
        next = j->next;
        if (j->finishing) continue;
        if (j->orphaned) { drop_job(s, j); continue; }   /* its request is gone */
        if (j->started && !LINK_DST_BUG(DST_BUG_LINK_READMIT_STARTED)) {
            reject(s, j, 503, RESTART_WHY);
            continue;
        }
        if (j->queued && ++j->link_deaths >= 2) {
            reject(s, j, 503, TWICE_WHY);
            continue;
        }
        if (LINK_DST_BUG(DST_BUG_LINK_UNSTARTED_LOST) && j->queued) continue;
        j->queued = 0;      /* held for the next child */
        j->started = 0;
    }
}

static void cancel_job(EngineLink *l, EngineJob *job) {
    EngineLinkState *s = l->state;
    if (!job || job->finishing) return;
    if (is_held(job)) {
        job->stats.finish_reason = GEN_FINISH_CANCELLED;
        answer(s, job, ENGINE_DONE);
        report_held(l);
        return;
    }
    out_add(s, EP_CANCEL, eng_index(l, job->eng), job->link_id, NULL, 0);
}

static EngineJob *find_by_id(EngineLinkState *s, const char *id, const EngineJob *job) {
    for (EngineJob *j = s->jobs; j; j = j->next)
        if (!j->finishing && (!job || j == job) && strcmp(j->public_id, id) == 0) return j;
    return NULL;
}

/* ENGINE_CANCEL (a client left), ENGINE_CANCEL_BY_ID and
 * ENGINE_CLEAR_CACHES, as the engine takes them; the last two are calls
 * into the child, or answered here while no child serves. */
static void on_cancel_msg(EngineLink *l, const EngineCancelMsg *m) {
    EngineLinkState *s = l->state;
    char id[sizeof(m->public_id)];
    memcpy(id, m->public_id, sizeof(id));
    id[sizeof(id) - 1] = '\0';
    if (m->kind == ENGINE_CANCEL) { cancel_job(l, find_by_id(s, id, m->job)); return; }
    EngineJob *held = m->kind == ENGINE_CANCEL_BY_ID ? find_by_id(s, id, NULL) : NULL;
    if (held && is_held(held)) {
        cancel_job(l, held);
        EngineReplyMsg r = { ENGINE_REPLY, 1 };
        (void)xtc_send(m->reply_to, &r, sizeof(r));
        return;
    }
    if (!s->hello || s->n_calls >= (int)(sizeof(s->calls) / sizeof(s->calls[0]))) {
        EngineReplyMsg r = { ENGINE_REPLY, 0 };
        (void)xtc_send(m->reply_to, &r, sizeof(r));
        return;
    }
    EpCall c;
    memset(&c, 0, sizeof(c));
    c.kind = m->kind;
    memcpy(c.public_id, id, sizeof(c.public_id));
    c.timeout_ns = 4LL * 1000 * 1000 * 1000;
    uint64_t tag = ++s->call_seq;
    s->calls[s->n_calls].tag = tag;
    s->calls[s->n_calls].reply_to = m->reply_to;
    s->n_calls++;
    out_add(s, EP_CALL, 0, tag, &c, sizeof(c));
}

/* A request proc died: its jobs are orphans. One held here is freed now;
 * one in the child is cancelled and freed when its answer comes. */
static void on_requester_down(EngineLink *l, xtc_pid_t pid) {
    EngineLinkState *s = l->state;
    EngineJob *next;
    for (EngineJob *j = s->jobs; j; j = next) {
        next = j->next;
        if (!xtc_pid_eq(j->requester, pid) || j->orphaned) continue;
        j->orphaned = 1;
        if (j->finishing || is_held(j)) drop_job(s, j);
        else out_add(s, EP_CANCEL, eng_index(l, j->eng), j->link_id, NULL, 0);
    }
}

static void on_room(EngineLink *l, xtc_pid_t pid, uint64_t ref) {
    EngineLinkState *s = l->state;
    EngineJob *next;
    for (EngineJob *j = s->jobs; j; j = next) {
        next = j->next;
        if (!j->finishing || !xtc_pid_eq(j->requester, pid)) continue;
        if (ref && j->room_ref != ref) continue;
        j->room_ref = 0;
        (void)deliver(s, j);
    }
}

/* Held jobs past their queue timeout get the engine's 429. Returns the
 * next deadline, 0 for none. */
static int64_t expire_held(EngineLink *l) {
    EngineLinkState *s = l->state;
    int64_t now = xtc_clock_mono(), next_d = 0;
    EngineJob *next;
    int expired = 0;
    for (EngineJob *j = s->jobs; j; j = next) {
        next = j->next;
        if (!is_held(j) || !j->link_deadline_ns) continue;
        if (now >= j->link_deadline_ns) {
            reject(s, j, 429, "Timed out waiting for the generation queue");
            expired = 1;
        } else if (!next_d || j->link_deadline_ns < next_d) {
            next_d = j->link_deadline_ns;
        }
    }
    if (expired) report_held(l);
    return next_d;
}

/* The app's drain: no new jobs, held ones refused, the child told. */
static void begin_shutdown(EngineLink *l) {
    EngineLinkState *s = l->state;
    if (s->shutdown) return;
    s->shutdown = 1;
    for (int k = 0; k < l->n_eng; k++) atomic_store(&l->eng[k]->shutdown, 1);
    EngineJob *next;
    for (EngineJob *j = s->jobs; j; j = next) {
        next = j->next;
        if (is_held(j)) reject(s, j, 503, "Server is shutting down");
    }
    if (s->child_live) out_add(s, EP_SHUTDOWN, 0, 0, NULL, 0);
}

/* Names this incarnation under every engine's name but the first, which
 * the supervisor gives it (its child spec's reg_name), and publishes its
 * pid where engine_lookup() falls back to it. */
static void register_names(EngineLink *l, xtc_pid_t prev) {
    xtc_pid_t self = xtc_self();
    for (int k = 0; k < l->n_eng; k++) {
        xtc_atomic_pid_store(&l->eng[k]->pid, self);
        if (k == 0 || !l->reg) continue;
        if (!xtc_pid_is_none(prev)) (void)xtc_reg_del(l->reg, engine_name(l->eng[k]), prev);
        if (xtc_reg_put(l->reg, engine_name(l->eng[k]), self, NULL, XTC_REG_MONITOR) != XTC_OK)
            DLOG_ERROR("[engine-link] cannot register {}", engine_name(l->eng[k]));
    }
}

static int match_any(const xtc_msg_info_t *msg, void *ud) { (void)msg; (void)ud; return 1; }

/* One message: returns 1 when the link must end (the child is gone). */
static int link_handle(EngineLink *l, void *msg, size_t sz, const xtc_msg_info_t *info) {
    EngineLinkState *s = l->state;
    xtc_down_info_t di = XTC_DOWN_INFO_INIT;
    if (xtc_down_decode_ex(msg, sz, &di) == XTC_OK && (info->flags & XTC_MSG_SYS)) {
        if (xtc_pid_eq(di.pid, s->child)) { on_child_death(l); return 1; }
        if (xtc_pid_eq(di.pid, s->sender)) {
            s->sender = XTC_PID_NONE;   /* the channel broke: the child's death follows */
            l->ops->stop(l->ops->ud);
            return 0;
        }
        on_requester_down(l, di.pid);
        return 0;
    }
    xtc_room_info_t room = XTC_ROOM_INFO_INIT;
    if (xtc_room_decode(msg, sz, &room) == XTC_OK) { on_room(l, room.pid, room.ref); return 0; }
    if (xtc_app_is_shutdown_msg(msg, sz)) { begin_shutdown(l); return 0; }
    if (xtc_pid_eq(info->from, s->child)) {
        RecCtx c = { l, 0 };
        if (for_each_rec(msg, sz, on_rec, &c) != 0)
            DLOG_ERROR("[engine-link] a malformed frame from the engine process");
        if (c.hello && !s->hello) {
            s->hello = 1;
            send_held(l);
        }
        return 0;
    }
    if (sz >= sizeof(EngineCancelMsg)) {
        uint8_t k = ((const uint8_t *)msg)[0];
        if (k == ENGINE_CANCEL || k == ENGINE_CANCEL_BY_ID || k == ENGINE_CLEAR_CACHES)
            on_cancel_msg(l, (const EngineCancelMsg *)msg);
    }
    return 0;   /* ENGINE_ADMIT: a wake-up; the jobs are in the inboxes */
}

/* A new incarnation takes over its predecessor's table: a child whose
 * death the predecessor did not handle (the link itself was killed, and
 * its exit hook ended the child) is dead now; the predecessor's monitors
 * of the request procs died with it; answers waiting for room are sent
 * again. */
static void recover(EngineLink *l) {
    EngineLinkState *s = l->state;
    if (s->child_live) on_child_death(l);
    EngineJob *next;
    for (EngineJob *j = s->jobs; j; j = next) {
        next = j->next;
        uint64_t ref;
        if (!j->orphaned && xtc_monitor(j->requester, &ref) != XTC_OK) j->orphaned = 1;
        if (!j->finishing) continue;
        j->room_ref = 0;
        (void)deliver(s, j);
    }
}

/* Any end of an incarnation ends its sender and its child, so a killed
 * link never leaves a child running beside its successor's. */
static void link_at_exit(void *arg) {
    EngineLink *l = (EngineLink *)arg;
    EngineLinkState *s = l->state;
    if (!xtc_pid_is_none(s->sender)) (void)xtc_exit_pid(s->sender, 1);
    s->sender = XTC_PID_NONE;
    l->ops->stop(l->ops->ud);
}

void engine_link_main(void *arg) {
    EngineLink *l = (EngineLink *)arg;
    EngineLinkState *s = link_state(l);
    if (!s) { DLOG_ERROR("[engine-link] out of memory"); return; }
    xtc_pid_t prev = s->incarnation++ ? s->self_pid : XTC_PID_NONE;
    s->self_pid = xtc_self();
    register_names(l, prev);
    s->out.n = 0;   /* records for a dead child */
    s->hello = 0;
    s->sender = XTC_PID_NONE;
    publish_snapshot(l, NULL);   /* until the child's first snapshot */
    if (!xtc_pid_is_none(prev)) recover(l);
    if (xtc_proc_at_exit(link_at_exit, l) != XTC_OK ||
        xtc_proc_spawn_monitor(xtc_proc_loop(), sender_main, (void *)l->ops, NULL, &s->sender,
                               NULL) != XTC_OK) {
        DLOG_ERROR("[engine-link] cannot start the sender");
        (void)xtc_exit_self(3);
        return;
    }
    s->child = s->shutdown ? XTC_PID_NONE : l->ops->start(l->ops->ud);
    s->child_live = !xtc_pid_is_none(s->child);
    publish(l);
    if (!s->child_live && !s->shutdown) {
        DLOG_ERROR("[engine-link] the engine process did not start");
        (void)xtc_exit_self(4);
        return;
    }
    int ended = 0;
    while (!ended) {
        drain_inboxes(l);
        if (s->shutdown && !s->child_live && !s->jobs) break;
        int64_t d = expire_held(l), timeout = -1;
        out_flush(s);
        publish(l);
        if (d) timeout = d > xtc_clock_mono() ? d - xtc_clock_mono() : 0;
        if (s->out.n && (timeout < 0 || timeout > 1000000LL)) timeout = 1000000LL;
        void *msg = NULL;
        size_t sz = 0;
        xtc_msg_info_t info = XTC_MSG_INFO_INIT;
        if (xtc_recv_match_ex(0, match_any, NULL, &msg, &sz, &info, timeout) != XTC_OK) continue;
        ended = link_handle(l, msg, sz, &info);
        xtc_free(msg);
    }
    drain_inboxes(l);
    publish(l);
    /* After a drain the child ended cleanly and the link does too; any
     * other end of the child is a failure the supervisor restarts. */
    if (!s->shutdown) (void)xtc_exit_self(5);
}

void engine_link_fini(EngineLink *l) {
    if (!l || !l->state) return;
    free(l->state->out.p);
    free(l->state);
    l->state = NULL;
}

/* ── The child's root and parent link ─────────────────────────────────── */

/* A job the child holds, in its own table: the builder's job, the spec's
 * storage, and the parent's id. The root and the parent link run on one
 * loop and share the table, so a lookup by id needs no lock, and a piece
 * that arrives after the job's release finds nothing instead of a freed
 * job. */
typedef struct ChildJob {
    EngineJob       *job;
    JobSpecRead      rd;
    uint64_t         id;
    int              eng;
    struct ChildJob *next;
} ChildJob;

typedef struct EngineChildState {
    ChildJob *jobs;
    Buf       out;        /* the parent link's next frame */
    Buf       sending;    /* the frame a send is parked on */
    void     *cur_msg;    /* the frame the root handles; freed at fini if it died there */
    int       hello;      /* EP_HELLO sent */
} EngineChildState;

static ChildJob *child_find(EngineChildState *s, uint64_t id) {
    for (ChildJob *c = s->jobs; c; c = c->next) if (c->id == id) return c;
    return NULL;
}

static ChildJob *child_find_ptr(EngineChildState *s, const EngineJob *job) {
    for (ChildJob *c = s->jobs; c; c = c->next) if (c->job == job) return c;
    return NULL;
}

static void child_release(EngineChild *ch, ChildJob *c) {
    EngineChildState *s = ch->state;
    for (ChildJob **pp = &s->jobs; *pp; pp = &(*pp)->next)
        if (*pp == c) { *pp = c->next; break; }
    ch->ops->job_free(ch->ops->ud, c->job);
    job_spec_release(&c->rd);
    free(c);
}

static void child_admit(EngineChild *ch, const EpRec *r, const unsigned char *p) {
    EngineChildState *s = ch->state;
    if (r->eng >= ch->n_eng || child_find(s, r->id)) return;
    ChildJob *c = (ChildJob *)calloc(1, sizeof(*c));
    EngineJob spec;
    char err[100] = "";   /* fits EpRejected.why after the prefix below */
    if (!c || job_spec_read(p, r->len, &spec, &c->rd, err, sizeof(err)) != 0) {
        EpRejected rj;
        memset(&rj, 0, sizeof(rj));
        rj.status = 500;
        snprintf(rj.why, sizeof(rj.why), "the engine process could not read the request: %s",
                 c ? err : "out of memory");
        (void)buf_add(&s->out, EP_REJECTED, r->eng, r->id, &rj, sizeof(rj));
        free(c);
        return;
    }
    c->id = r->id;
    c->eng = r->eng;
    spec.link_id = r->id;
    c->job = ch->ops->build(ch->ops->ud, r->eng, &spec, &c->rd);
    if (!c->job) {
        EpRejected rj;
        memset(&rj, 0, sizeof(rj));
        rj.status = 500;
        snprintf(rj.why, sizeof(rj.why), "the engine process could not build the request");
        (void)buf_add(&s->out, EP_REJECTED, r->eng, r->id, &rj, sizeof(rj));
        job_spec_release(&c->rd);
        free(c);
        return;
    }
    c->job->link_id = r->id;
    c->job->requester = ch->link_pid;
    c->job->free_fn = NULL;   /* the child's table owns it */
    c->next = s->jobs;
    s->jobs = c;
    if (engine_admit(ch->eng[r->eng], c->job) != 0) {
        EpRejected rj;
        memset(&rj, 0, sizeof(rj));
        rj.status = 503;
        snprintf(rj.why, sizeof(rj.why), "Server is shutting down");
        (void)buf_add(&s->out, EP_REJECTED, r->eng, r->id, &rj, sizeof(rj));
        child_release(ch, c);
    }
}

/* A call: the engines answer on their own, so it runs in a proc of its
 * own, which sends its reply through the parent link. */
typedef struct { EngineChild *ch; uint64_t tag; EpCall call; } ChildCall;

static void child_call_main(void *arg) {
    ChildCall *cc = (ChildCall *)arg;
    int ok = cc->call.kind == ENGINE_CLEAR_CACHES ? 1 : 0, answered = 0;
    for (int k = 0; k < cc->ch->n_eng; k++) {
        int r = engine_call(cc->ch->eng[k], cc->call.kind, cc->call.public_id, cc->call.timeout_ns);
        if (r < 0) continue;
        answered = 1;
        if (cc->call.kind == ENGINE_CLEAR_CACHES) ok &= r;
        else ok |= r;
    }
    uint8_t m[sizeof(EpReply) + sizeof(uint64_t) + 1];
    EpReply rp = { answered ? ok : -1, 0 };
    m[0] = EP_REPLY;
    memcpy(m + 1, &cc->tag, sizeof(cc->tag));
    memcpy(m + 1 + sizeof(cc->tag), &rp, sizeof(rp));
    (void)xtc_send(cc->ch->link_pid, m, sizeof(m));
    free(cc);
}

typedef struct { EngineChild *ch; int shutdown; } ChildRecCtx;

static void child_on_rec(const EpRec *r, const unsigned char *p, void *ud) {
    ChildRecCtx *x = (ChildRecCtx *)ud;
    EngineChild *ch = x->ch;
    switch (r->kind) {
    case EP_ADMIT: child_admit(ch, r, p); break;
    case EP_CANCEL: {
        ChildJob *c = child_find(ch->state, r->id);
        if (!c) break;
        EngineCancelMsg m;
        memset(&m, 0, sizeof(m));
        m.kind = ENGINE_CANCEL;
        snprintf(m.public_id, sizeof(m.public_id), "%s", c->job->public_id);
        m.job = c->job;
        atomic_store(&c->job->cancel, 1);
        /* The flag stops a running job; a queued one needs the message, so
         * a full mailbox is waited out (the engine drains it). */
        (void)xtc_send_wait(engine_lookup(ch->eng[c->eng]), &m, sizeof(m), 1000LL * 1000 * 1000);
        break;
    }
    case EP_CALL: {
        ChildCall *cc = (ChildCall *)calloc(1, sizeof(*cc));
        if (!cc || r->len < sizeof(cc->call)) { free(cc); break; }
        cc->ch = ch;
        cc->tag = r->id;
        memcpy(&cc->call, p, sizeof(cc->call));
        cc->call.public_id[sizeof(cc->call.public_id) - 1] = '\0';
        if (xtc_proc_spawn(xtc_proc_loop(), child_call_main, cc, NULL, NULL) != XTC_OK) free(cc);
        break;
    }
    case EP_SHUTDOWN: x->shutdown = 1; break;
    default: break;
    }
}

/* Messages the root and the call procs send the parent link, besides the
 * engine's ENGINE_* ones. */
enum {
    PL_POKE = 0x01,   /* the shared out buffer has records: send them */
    PL_BYE,           /* the engines drained: send the rest and return */
    PL_HELLO,         /* EpHello follows */
    PL_SNAPSHOT,      /* EpSnapshot follows */
};

static void pl_rec(EngineChildState *s, uint8_t kind, int eng, uint64_t id, const void *p,
                   size_t n) {
    if (buf_add(&s->out, kind, eng, id, p, n) != 0)
        DLOG_ERROR("[engine-child] out of memory queueing a record for the server");
}

/* One engine message for some job; returns 1 at PL_BYE. */
static int pl_handle(EngineChild *ch, const uint8_t *m, size_t sz) {
    EngineChildState *s = ch->state;
    uint8_t kind = sz ? m[0] : 0;
    if (kind == PL_BYE) return 1;
    if (kind == PL_HELLO && sz >= 1 + sizeof(EpHello)) {
        pl_rec(s, EP_HELLO, 0, 0, m + 1, sizeof(EpHello));
        s->hello = 1;
        return 0;
    }
    if (kind == PL_SNAPSHOT && sz >= 1 + sizeof(EpSnapshot)) {
        pl_rec(s, EP_SNAPSHOT, 0, 0, m + 1, sizeof(EpSnapshot));
        return 0;
    }
    if (kind == EP_REPLY && sz >= 1 + sizeof(uint64_t) + sizeof(EpReply)) {
        uint64_t tag;
        memcpy(&tag, m + 1, sizeof(tag));
        pl_rec(s, EP_REPLY, 0, tag, m + 1 + sizeof(tag), sizeof(EpReply));
        return 0;
    }
    if (kind == ENGINE_PIECES && sz >= 1 + sizeof(uint64_t)) {
        uint64_t id;
        memcpy(&id, m + 1, sizeof(id));
        pl_rec(s, EP_PIECES, 0, id, m + 1 + sizeof(id), sz - 1 - sizeof(id));
        return 0;
    }
    if (kind == ENGINE_QUEUED && sz >= sizeof(EngineQueuedMsg)) {
        const EngineQueuedMsg *q = (const EngineQueuedMsg *)(const void *)m;
        ChildJob *qc = child_find_ptr(s, q->job);
        int32_t pos = q->position;
        if (qc) pl_rec(s, EP_QUEUED, qc->eng, qc->id, &pos, sizeof(pos));
        return 0;
    }
    if (sz < sizeof(EngineJobMsg)) return 0;
    /* The job is looked up before it is touched: a message about a job the
     * child released already finds nothing. */
    ChildJob *c = child_find_ptr(s, ((const EngineJobMsg *)(const void *)m)->job);
    if (!c) return 0;
    EngineJob *job = c->job;
    if (kind == ENGINE_STARTED) {
        EpStarted st = { job->admit_seq, job->grant_seq, job->units, 0 };
        pl_rec(s, EP_STARTED, c->eng, c->id, &st, sizeof(st));
        return 0;
    }
    if (kind != ENGINE_DONE && kind != ENGINE_REJECTED) return 0;
    /* The engine handed the job back: it is the child's to answer and free. */
    if (kind == ENGINE_DONE) {
        EpDone d;
        memset(&d, 0, sizeof(d));
        d.stats = job->stats;
        d.best_of_result = job->best_of_result;
        d.mcts_result = job->mcts_result;
        pl_rec(s, EP_DONE, c->eng, c->id, &d, sizeof(d));
    } else {
        EpRejected rj;
        memset(&rj, 0, sizeof(rj));
        rj.status = job->reject_status;
        rj.retry_after_s = job->retry_after_s;
        snprintf(rj.why, sizeof(rj.why), "%s", job->reject_why ? job->reject_why : "");
        pl_rec(s, EP_REJECTED, c->eng, c->id, &rj, sizeof(rj));
    }
    child_release(ch, c);
    return 0;
}

/* Sends what the shared buffer holds as one frame. The buffer is taken
 * first: the send may park, and the root may add records meanwhile. */
static int pl_send(EngineChild *ch) {
    EngineChildState *s = ch->state;
    if (!s->out.n) return 0;
    Buf b = s->sending;   /* swap: the old frame's buffer becomes the next out */
    s->sending = s->out;
    s->out = b;
    s->out.n = 0;
    int rc = ch->ops->send(ch->ops->ud, s->sending.p, s->sending.n);
    s->sending.n = 0;
    return rc;
}

void engine_child_link(void *arg) {
    EngineChild *ch = (EngineChild *)arg;
    EngineChildState *s = ch->state;
    int bye = 0;
    while (!bye) {
        void *m = NULL;
        size_t sz = 0;
        if (xtc_recv(&m, &sz, -1) != XTC_OK) continue;
        /* Everything the mailbox holds goes in one frame. */
        do {
            bye |= pl_handle(ch, (const uint8_t *)m, sz);
            xtc_free(m);
            m = NULL;
        } while (!bye && s->out.n < EP_FRAME_SOFT_MAX && xtc_recv(&m, &sz, 0) == XTC_OK);
        if (m) xtc_free(m);
        if (pl_send(ch) != 0) { (void)xtc_exit_self(2); return; }   /* the parent is gone */
    }
}

/* The child's snapshot proc: every EP_SNAPSHOT_NS while an engine holds
 * work or a state flag changed since the last, else once a second, the
 * engines' state to the parent link. It never waits for a step. */
static int snap_busy(const EpSnapshot *s) {
    for (int k = 0; k < s->n_engines; k++)
        if (s->eng[k].in_use || s->eng[k].waiting) return 1;
    return 0;
}

static int snap_flags_differ(const EpSnapshot *a, const EpSnapshot *b) {
    for (int k = 0; k < a->n_engines; k++) {
        const EpEngineSnap *x = &a->eng[k], *y = &b->eng[k];
        if (x->recovering != y->recovering || x->hung != y->hung || x->lost != y->lost ||
            x->shutdown != y->shutdown)
            return 1;
    }
    return 0;
}

static void child_snap_main(void *arg) {
    EngineChild *ch = (EngineChild *)arg;
    uint8_t m[1 + sizeof(EpSnapshot)];
    EpSnapshot prev, cur;
    memset(&prev, 0, sizeof(prev));
    int64_t last = 0;
    for (int32_t seq = 1;; seq++) {
        memset(&cur, 0, sizeof(cur));
        cur.n_engines = ch->n_eng;
        for (int k = 0; k < ch->n_eng; k++) engine_snapshot_fill(ch->eng[k], &cur.eng[k]);
        int64_t now = xtc_clock_mono();
        int due = snap_busy(&cur) || snap_busy(&prev) || snap_flags_differ(&cur, &prev) ||
                  now - last >= 10 * EP_SNAPSHOT_NS;
        if (due) {
            cur.sent_ns = now;
            cur.seq = seq;
            m[0] = PL_SNAPSHOT;
            memcpy(m + 1, &cur, sizeof(cur));
            if (xtc_send(ch->link_pid, m, sizeof(m)) == XTC_OK) {
                prev = cur;
                last = now;
            }
        }
        (void)xtc_proc_sleep(EP_SNAPSHOT_NS);
    }
}

void engine_child_root(void *arg) {
    EngineChild *ch = (EngineChild *)arg;
    if (!ch->state) ch->state = (EngineChildState *)calloc(1, sizeof(EngineChildState));
    if (!ch->state) { DLOG_ERROR("[engine-child] out of memory"); return; }
    EngineChildState *s = ch->state;
    /* The parent link is every job's requester, and linked: a link that
     * cannot reach the parent ends the child. */
    xtc_proc_opts_t po = XTC_PROC_OPTS_INIT;
    po.mailbox_cap = 65536;
    if (xtc_proc_spawn_link(xtc_proc_loop(), engine_child_link, ch, &po, &ch->link_pid) != XTC_OK) {
        DLOG_ERROR("[engine-child] cannot start the parent link");
        return;
    }
    uint8_t hello[1 + sizeof(EpHello)];
    EpHello h;
    memset(&h, 0, sizeof(h));
    h.protocol = EP_PROTOCOL;
    h.n_engines = ch->n_eng;
    for (int k = 0; k < ch->n_eng; k++) h.capacity[k] = ch->eng[k]->capacity;
    hello[0] = PL_HELLO;
    memcpy(hello + 1, &h, sizeof(h));
    (void)xtc_send_wait(ch->link_pid, hello, sizeof(hello), -1);
    /* Linked: the snapshots end with the root. */
    xtc_pid_t snap = XTC_PID_NONE;
    if (xtc_proc_spawn_link(xtc_proc_loop(), child_snap_main, ch, NULL, &snap) != XTC_OK)
        DLOG_WARN("[engine-child] no snapshot proc: the server's view of the engine stays empty");
    int shutdown = 0, drained_sent = 0;
    for (;;) {
        if (shutdown && !s->jobs) break;
        void *m = NULL;
        size_t sz = 0;
        if (xtc_recv(&m, &sz, shutdown ? 10LL * 1000 * 1000 : -1) != XTC_OK) continue;
        s->cur_msg = m;
        if (xtc_app_is_shutdown_msg(m, sz)) {
            shutdown = 1;
        } else {
            ChildRecCtx x = { ch, 0 };
            if (for_each_rec(m, sz, child_on_rec, &x) != 0)
                DLOG_ERROR("[engine-child] a malformed frame from the server");
            shutdown |= x.shutdown;
        }
        s->cur_msg = NULL;
        xtc_free(m);
        /* The drain request, as xtc_app sends it, may not be lost to a
         * full mailbox: wait for room (once per engine). */
        if (shutdown && !drained_sent) {
            drained_sent = 1;
            for (int k = 0; k < ch->n_eng; k++)
                (void)xtc_send_wait(engine_lookup(ch->eng[k]), XTC_APP_SHUTDOWN_MSG,
                                    sizeof(XTC_APP_SHUTDOWN_MSG), -1);
        }
        if (s->out.n) {
            uint8_t poke = PL_POKE;
            (void)xtc_send_wait(ch->link_pid, &poke, 1, -1);
        }
    }
    if (!xtc_pid_is_none(snap)) {
        (void)xtc_unlink(snap);
        (void)xtc_exit_pid(snap, 0);
    }
    /* Every job has been answered: the parent link sends what is left and
     * returns; the child ends after it. */
    uint64_t ref = 0;
    (void)xtc_monitor(ch->link_pid, &ref);
    uint8_t bye = PL_BYE;
    (void)xtc_send_wait(ch->link_pid, &bye, 1, -1);
    for (;;) {
        void *m = NULL;
        size_t sz = 0;
        if (xtc_recv(&m, &sz, -1) != XTC_OK) continue;
        xtc_down_info_t di = XTC_DOWN_INFO_INIT;
        int down = xtc_down_decode_ex(m, sz, &di) == XTC_OK && xtc_pid_eq(di.pid, ch->link_pid);
        xtc_free(m);
        if (down) break;
    }
}

void engine_child_fini(EngineChild *c) {
    if (!c || !c->state) return;
    while (c->state->jobs) child_release(c, c->state->jobs);
    free(c->state->out.p);
    free(c->state->sending.p);
    if (c->state->cur_msg) xtc_free(c->state->cur_msg);
    free(c->state);
    c->state = NULL;
}
