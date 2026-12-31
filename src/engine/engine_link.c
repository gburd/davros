/*
 * engine/engine_link.c: the engine's messages across a process boundary
 * (engine/engine_link.h). The parent's engine link first, then the
 * child's root and parent link, which share the record format.
 */
#include "engine/engine_link.h"

#include "core/log.h"
#include "kv_cache/kvstore.h"
#include "runtime/rt_stats.h"

#include <xtc_app.h>
#include <xtc_inject.h>
#include <xtc_proc.h>
#include <xtc_recovery.h>
#include <xtc_xproc.h>

#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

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
#define DST_BUG_LINK_REJECT_UNSTAMPED 28  /* a frame's first record is a REJECTED, not the stamp */

#define EP_ALIGN 8u
/* A frame longer than this crosses as EP_CHUNK records of this many bytes,
 * one per message, well under xtc_xproc's XTC_XPROC_MSG_MAX (1 MiB): a
 * long prompt's spec can reach API_MAX_BODY_BYTES. */
#define EP_CHUNK_BYTES (512u * 1024u)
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

/* A proc's text or state call to the link (engine_link_text,
 * engine_link_state), its body after it, and the answer the link sends
 * it: the bytes after the kind byte and the tag. LINK_TEXT_NONE answers a
 * call no child took or answered, at once (the caller returns NULL). */
#define LINK_TEXT_NONE 0x0C
#define LINK_TEXT_REQ 0x0E
#define LINK_TEXT_ANS 0x0F
typedef struct {
    uint8_t kind, what;
    uint8_t pad[6];
    xtc_pid_t reply_to;
    uint64_t tag;
} LinkTextReq;

/* A state call that succeeded, kept for every later child (the link's
 * replay list, in call order). */
typedef struct LinkReplay {
    uint8_t            what;
    size_t             n;
    struct LinkReplay *next;
    unsigned char      body[];
} LinkReplay;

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

/* Sends one frame through send(): as it is, or past EP_CHUNK_BYTES as
 * consecutive EP_CHUNK messages, each a record holding the next piece and
 * the frame's whole length. Each direction has one sender, so the pieces
 * arrive together and in order. Returns send()'s code. */
static int send_frame(int (*send)(void *, const void *, size_t), void *ud, const void *frame,
                      size_t len) {
    if (len <= EP_CHUNK_BYTES) return send(ud, frame, len);
    unsigned char *m = (unsigned char *)malloc(sizeof(EpRec) + EP_CHUNK_BYTES);
    if (!m) return -1;
    int rc = 0;
    for (size_t off = 0; rc == 0 && off < len; off += EP_CHUNK_BYTES) {
        size_t n = len - off < EP_CHUNK_BYTES ? len - off : EP_CHUNK_BYTES;
        size_t pad = (EP_ALIGN - n % EP_ALIGN) % EP_ALIGN;
        EpRec r = { EP_CHUNK, 0, 0, (uint32_t)n, (uint64_t)len };
        memcpy(m, &r, sizeof(r));
        memcpy(m + sizeof(r), (const unsigned char *)frame + off, n);
        memset(m + sizeof(r) + n, 0, pad);
        rc = send(ud, m, sizeof(r) + n + pad);
    }
    free(m);
    return rc;
}

/* Takes one received message: a whole frame (*frame = msg, 1), or a piece
 * of a chunked one, kept in *in until the last arrives (*frame = in->p,
 * 1; 0 before then). -1 on a malformed piece, which drops what was kept. */
static int frame_take(Buf *in, const void *msg, size_t sz, const void **frame, size_t *len) {
    EpRec r;
    memset(&r, 0, sizeof(r));
    if (sz >= sizeof(r)) memcpy(&r, msg, sizeof(r));
    if (r.kind != EP_CHUNK) {
        *frame = msg;
        *len = sz;
        return 1;
    }
    if ((size_t)r.len > sz - sizeof(r) || r.id > UINT32_MAX || in->n + r.len > r.id) {
        in->n = 0;
        return -1;
    }
    if (in->n + r.len > in->cap) {
        unsigned char *np = (unsigned char *)realloc(in->p, (size_t)r.id);
        if (!np) { in->n = 0; return -1; }
        in->p = np;
        in->cap = (size_t)r.id;
    }
    memcpy(in->p + in->n, (const unsigned char *)msg + sizeof(r), r.len);
    in->n += r.len;
    if (in->n < r.id) return 0;
    *frame = in->p;
    *len = in->n;
    in->n = 0;   /* the caller reads the frame before the next take */
    return 1;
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
    s->kv_waits = batch_core_kv_waits(sh->core);
    s->kv_peak = batch_core_kv_peak(sh->core);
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

typedef struct EpConfigOld { char *doc; struct EpConfigOld *next; } EpConfigOld;

char *engine_link_config(EngineLink *l) {
    const char *c = (const char *)atomic_load(&l->config_doc);
    return c ? strdup(c) : NULL;
}

typedef struct { uint64_t tag, ref; xtc_pid_t link; } TextMatch;

static int match_text(const xtc_msg_info_t *msg, void *ud) {
    const TextMatch *tm = (const TextMatch *)ud;
    const uint8_t *d = (const uint8_t *)msg->data;
    if (msg->data_size >= 1 + sizeof(uint64_t) &&
        (d[0] == LINK_TEXT_ANS || d[0] == LINK_TEXT_NONE)) {
        uint64_t tag;
        memcpy(&tag, d + 1, sizeof(tag));
        return tag == tm->tag;
    }
    xtc_down_info_t di = XTC_DOWN_INFO_INIT;
    return (msg->flags & XTC_MSG_SYS) &&
           xtc_down_info(msg->data, msg->data_size, &di) == XTC_OK &&
           xtc_pid_eq(di.pid, tm->link);
}

static atomic_ullong g_text_tag;

/* The link decides every call, child or none (link_handle() answers one
 * it cannot forward at once), so a call never waits on a child that is
 * gone. A state call waits out a restart of the link itself, within its
 * timeout; a text call asks only a link that runs now. */
static char *link_call(EngineLink *l, uint8_t what, const void *body, size_t n,
                       int64_t timeout_ns) {
    if (!l->n_eng) return NULL;
    const int64_t t0 = xtc_clock_mono();
    xtc_pid_t link = XTC_PID_NONE;
    EngineShared *sh = l->eng[0];
    /* After the app's drain no next link comes: none is waited for. */
    const int wait = what >= EP_STATE_FIRST && !atomic_load(&sh->shutdown);
    if (!sh->reg || xtc_reg_whereis_wait(sh->reg, engine_name(sh), XTC_PID_NONE,
                                         wait ? timeout_ns : XTC_NOWAIT, &link) != XTC_OK)
        link = xtc_atomic_pid_load(&sh->pid);
    timeout_ns -= xtc_clock_mono() - t0;
    TextMatch tm = { atomic_fetch_add(&g_text_tag, 1) + (1ULL << 62), 0, link };
    uint64_t mark = 0;
    unsigned char *qb = (unsigned char *)malloc(sizeof(LinkTextReq) + n);
    if (!qb) return NULL;
    if (timeout_ns <= 0 || xtc_pid_is_none(link) || xtc_recv_mark(&mark) != XTC_OK ||
        xtc_monitor(link, &tm.ref) != XTC_OK) {
        free(qb);
        return NULL;
    }
    LinkTextReq q;
    memset(&q, 0, sizeof(q));
    q.kind = LINK_TEXT_REQ;
    q.what = what;
    q.reply_to = xtc_self();
    q.tag = tm.tag;
    memcpy(qb, &q, sizeof(q));
    if (n) memcpy(qb + sizeof(q), body, n);
    void *r = NULL;
    size_t rs = 0;
    char *out = NULL;
    int sent = xtc_send_wait(link, qb, sizeof(q) + n, timeout_ns) == XTC_OK;
    free(qb);
    if (sent &&
        xtc_recv_match_info(mark, match_text, &tm, &r, &rs, NULL, timeout_ns) == XTC_OK &&
        rs >= 1 + sizeof(uint64_t) && ((uint8_t *)r)[0] == LINK_TEXT_ANS) {
        size_t n = rs - 1 - sizeof(uint64_t);
        out = (char *)malloc(n + 1);
        if (out) {
            memcpy(out, (char *)r + 1 + sizeof(uint64_t), n);
            out[n] = '\0';
        }
    }
    xtc_free(r);
    (void)xtc_demonitor(tm.ref, XTC_DEMONITOR_FLUSH);
    return out;
}

char *engine_link_text(EngineLink *l, uint8_t what, int64_t timeout_ns) {
    return link_call(l, what, NULL, 0, timeout_ns);
}

char *engine_link_state(EngineLink *l, uint8_t what, const void *body, size_t n,
                        int64_t timeout_ns) {
    if (what < EP_STATE_FIRST) return NULL;
    return link_call(l, what, body, n, timeout_ns);
}

/* On the link proc only. */
static void config_store(EngineLink *l, const unsigned char *p, size_t n) {
    char *c = (char *)malloc(n + 1);
    EpConfigOld *o = (EpConfigOld *)malloc(sizeof(*o));
    if (!c || !o) { free(c); free(o); return; }
    memcpy(c, p, n);
    c[n] = '\0';
    o->doc = (char *)atomic_exchange(&l->config_doc, (uintptr_t)c);
    o->next = l->config_old;
    l->config_old = o;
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
    struct LinkCall { uint64_t tag; xtc_pid_t reply_to; LinkReplay *state; } calls[32];
    int        n_calls;
    LinkReplay *replay;          /* state calls every new child runs first, in order */
    Buf        out;             /* records waiting for the sender */
    Buf        in;              /* a chunked frame from the child, as far as it came */
    xtc_pid_t  sender;          /* the proc that writes the channel */
    /* Each sender's arg (sender_main), one per incarnation, kept here
     * until engine_link_fini(): its exit hook runs after its function
     * returned (and maybe after the next sender started), and a proc the
     * loop's teardown frees runs none. */
    struct SenderCell *senders;
    xtc_pid_t  child;           /* where the child's frames and death come from */
    xtc_pid_t  self_pid;        /* this incarnation (the next drops its names) */
    int64_t    heard_ns;        /* the current child's last message (silence_due) */
    int64_t    stopped_ns;      /* when the link saw it stop sending, 0: it has not (stuck_due) */
} EngineLinkState;

static EngineLinkState *link_state(EngineLink *l) {
    if (!l->state) l->state = (EngineLinkState *)calloc(1, sizeof(EngineLinkState));
    return l->state;
}

static int eng_index(const EngineLink *l, const EngineShared *sh) {
    for (int k = 0; k < l->n_eng; k++) if (l->eng[k] == sh) return k;
    return 0;
}

/* A served model's engine joins (sh) or leaves (NULL) slot k. Its jobs
 * name it by index in their frames; one held while no child serves waits
 * for the next child like any other. A slot left empty stays in n_eng; the
 * loops below skip it. */
static void set_engine(EngineLink *l, int k, EngineShared *sh) {
    EngineShared *old = k < l->n_eng ? l->eng[k] : NULL;
    if (sh) {
        sh->link = l;
        sh->link_index = k;
        sh->reg = l->reg;
        xtc_atomic_pid_store(&sh->pid, xtc_self());
        if (l->reg && xtc_reg_put(l->reg, engine_name(sh), xtc_self(), NULL,
                                  XTC_REG_MONITOR) != XTC_OK)
            DLOG_ERROR("[engine-link] cannot register {}", engine_name(sh));
    } else if (old && l->reg) {
        (void)xtc_reg_del(l->reg, engine_name(old), xtc_self());
    }
    while (l->n_eng <= k) l->eng[l->n_eng++] = NULL;
    l->eng[k] = sh;
    while (l->n_eng > 0 && !l->eng[l->n_eng - 1]) l->n_eng--;
    if (old && old != sh && l->ops->left) l->ops->left(l->ops->ud, old);
}

/* Makes the served models' slots what the server asked (EngineLink.served):
 * at each incarnation's start, so a change made while no link ran is not
 * lost, and before each message, so a request admitted after its model's
 * load finds the slot taken. */
static void link_sync(EngineLink *l) {
    for (int k = EP_FIRST_SERVED; k < EP_MAX_ENGINES; k++) {
        EngineShared *want = (EngineShared *)atomic_load(&l->served[k]);
        if (want != (k < l->n_eng ? l->eng[k] : NULL)) set_engine(l, k, want);
    }
}

void engine_link_set_engine(EngineLink *l, int k, EngineShared *sh) {
    if (k < EP_FIRST_SERVED || k >= EP_MAX_ENGINES || !l->eng[0]) return;
    /* What engine_admit() and engine_lookup() read, before the request
     * that follows the load can admit: the link is the engine. The jobs
     * wait in sh's inbox until the link takes the slot (it drains every
     * engine's inbox after each message). */
    if (sh) {
        sh->link = l;
        sh->link_index = k;
        xtc_atomic_pid_store(&sh->pid, xtc_atomic_pid_load(&l->eng[0]->pid));
    }
    atomic_store(&l->served[k], (uintptr_t)sh);
    /* A wake-up only: lost (no link runs, or its mailbox is full), the
     * change waits for the next message or the next incarnation. */
    uint8_t wake = ENGINE_ADMIT;
    (void)xtc_send(engine_lookup(l->eng[0]), &wake, 1);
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
        if (!l->eng[k]) continue;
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
        if (!sh) continue;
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
 * that broke ends both, and the link's end ends the sender, possibly while
 * a send is parked, so the message it holds is freed by an exit hook (or,
 * when the loop's teardown frees the proc, by engine_link_fini()). */
typedef struct SenderCell {
    const engine_link_ops_t *ops;
    void                    *held;
    struct SenderCell       *next;
} SenderCell;

static void sender_free_held(void *arg) {
    SenderCell *c = (SenderCell *)arg;
    xtc_free(c->held);
    c->held = NULL;
}

static void sender_main(void *arg) {
    SenderCell *c = (SenderCell *)arg;
    const engine_link_ops_t *ops = c->ops;
    void **held = &c->held;
    if (xtc_proc_at_exit(sender_free_held, c) != XTC_OK) return;
    for (;;) {
        size_t n = 0;
        if (xtc_recv(held, &n, -1) != XTC_OK) continue;
        int rc = send_frame(ops->send, ops->ud, *held, n);
        xtc_free(*held);
        *held = NULL;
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
        if (!sh) continue;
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
typedef struct { EngineLink *l; int hello; int64_t sent_ns, pieces; } RecCtx;

static void on_pieces(EngineLinkState *s, EngineJob *job, const unsigned char *p, size_t n);

/* A frame of pieces arrived: its delay from the child's send, in the
 * server's davros_engine_delivery_seconds (mostly the libxtc shadow's
 * relay; see libxtc report 44). */
static void delivery_record(const RecCtx *c) {
    if (!c->sent_ns || !c->pieces) return;
    int64_t d = xtc_clock_mono() - c->sent_ns;
    if (d >= 0) xtc_hist_record_value(davros_stats.delivery, (double)d / 1e9);
}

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
    if (l->ops->done) l->ops->done(l->ops->ud, job, &d, p + sizeof(d), n - sizeof(d));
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

/* A child's text answer: to the proc that asked (its call slot names it). */
/* A state call that succeeded: onto the replay list, after taking off the
 * earlier calls of the same key it undoes or replaces (an unload drops the
 * load; a load drops an earlier load and unload of the name). */
static size_t key_len(const LinkReplay *r) {
    const void *z = memchr(r->body, 0, r->n);
    return z ? (size_t)((const unsigned char *)z - r->body) : r->n;
}

static int same_key(const LinkReplay *a, const LinkReplay *b) {
    const int lora = a->what <= EP_STATE_LORA_UNLOAD, lb = b->what <= EP_STATE_LORA_UNLOAD;
    return lora == lb && key_len(a) == key_len(b) && memcmp(a->body, b->body, key_len(a)) == 0;
}

static void replay_keep(EngineLinkState *s, LinkReplay *r) {
    int dropped = 0;
    for (LinkReplay **pp = &s->replay; *pp;) {
        if (same_key(*pp, r)) {
            LinkReplay *d = *pp;
            *pp = d->next;
            free(d);
            dropped = 1;
        } else {
            pp = &(*pp)->next;
        }
    }
    /* An unload of a name a replayed call loaded leaves nothing to replay.
     * One of a name the child's own arguments load (--serve-model, --lora)
     * is kept, so the next child unloads it too. */
    if ((r->what == EP_STATE_LORA_UNLOAD || r->what == EP_STATE_MODEL_UNLOAD) && dropped) {
        free(r);
        return;
    }
    LinkReplay **tail = &s->replay;
    while (*tail) tail = &(*tail)->next;
    r->next = NULL;
    *tail = r;
}

/* Sends the replay list to a child that just said hello, before any job. */
static void replay_send(EngineLinkState *s) {
    for (const LinkReplay *r = s->replay; r; r = r->next) {
        unsigned char *m = (unsigned char *)malloc(1 + r->n);
        if (!m) { DLOG_ERROR("[engine-link] out of memory replaying a load"); continue; }
        m[0] = r->what;
        memcpy(m + 1, r->body, r->n);
        out_add(s, EP_TEXT_CALL, 0, 0, m, 1 + r->n);   /* tag 0: no caller waits */
        free(m);
    }
}

/* Sends the call tag of to its answer: kind LINK_TEXT_ANS with the text
 * (n bytes), or LINK_TEXT_NONE with none. */
static void call_answer(xtc_pid_t to, uint8_t kind, uint64_t tag, const void *p, size_t n) {
    char *m = (char *)xtc_malloc(n + 1 + sizeof(tag));
    if (!m) return;
    m[0] = (char)kind;
    memcpy(m + 1, &tag, sizeof(tag));
    if (n) memcpy(m + 1 + sizeof(tag), p, n);
    if (xtc_send_owned(to, m, n + 1 + sizeof(tag)) != XTC_OK) xtc_free(m);
}

static void on_text(EngineLinkState *s, uint64_t tag, const unsigned char *p, size_t n) {
    for (int i = 0; i < s->n_calls; i++) {
        if (s->calls[i].tag != tag) continue;
        if (s->calls[i].state) {
            if (n > 0 && p[0] == '+') replay_keep(s, s->calls[i].state);
            else free(s->calls[i].state);
            s->calls[i].state = NULL;
        }
        call_answer(s->calls[i].reply_to, LINK_TEXT_ANS, tag, p, n);
        s->calls[i] = s->calls[--s->n_calls];
        return;
    }
}

static int is_unload(uint8_t what) {
    return what == EP_STATE_LORA_UNLOAD || what == EP_STATE_MODEL_UNLOAD;
}

/* An unload no child ran (none serves, or the one it went to died): done
 * by the replay list alone, since every later child runs that list before
 * its first request and so never has what the unload undoes (or unloads
 * it, for one its arguments load). Answered as done when answer is set. */
static void unload_by_replay(EngineLinkState *s, xtc_pid_t to, uint64_t tag, LinkReplay *st,
                             int answer) {
    replay_keep(s, st);
    if (answer) call_answer(to, LINK_TEXT_ANS, tag, "+", 1);
}

/* The child died with these calls unanswered: each unload is done by the
 * replay list, and answered when answer is set. Every other caller sees
 * the link's DOWN, which follows at once (the link ends with its child);
 * so did every caller of a link that was killed (answer 0). */
static void calls_end(EngineLinkState *s, int answer) {
    for (int i = 0; i < s->n_calls; i++) {
        LinkReplay *st = s->calls[i].state;
        if (!st || !is_unload(st->what)) continue;
        s->calls[i].state = NULL;
        unload_by_replay(s, s->calls[i].reply_to, s->calls[i].tag, st, answer);
    }
}

/* A proc's text or state call (LINK_TEXT_REQ). Every call is answered:
 * by the child, through on_text(), or here at once when no child said
 * hello (an unload by the replay list, anything else LINK_TEXT_NONE, which
 * a load's caller answers as a retry) or too many calls are in flight. */
static void on_call(EngineLinkState *s, const unsigned char *msg, size_t sz) {
    LinkTextReq q;
    memcpy(&q, msg, sizeof(q));
    const size_t n = sz - sizeof(q);
    LinkReplay *st = NULL;
    if (q.what >= EP_STATE_FIRST) {   /* kept until its answer says whether to replay it */
        st = (LinkReplay *)malloc(sizeof(*st) + n);
        if (!st) { call_answer(q.reply_to, LINK_TEXT_NONE, q.tag, NULL, 0); return; }
        st->what = q.what;
        st->n = n;
        st->next = NULL;
        memcpy(st->body, msg + sizeof(q), n);
    }
    if (!s->hello && st && is_unload(q.what)) {
        unload_by_replay(s, q.reply_to, q.tag, st, 1);
        return;
    }
    unsigned char *rec = s->hello && s->n_calls < (int)(sizeof(s->calls) / sizeof(s->calls[0]))
                             ? (unsigned char *)malloc(1 + n) : NULL;
    if (!rec) {
        free(st);
        call_answer(q.reply_to, LINK_TEXT_NONE, q.tag, NULL, 0);
        return;
    }
    rec[0] = q.what;
    memcpy(rec + 1, msg + sizeof(q), n);
    s->calls[s->n_calls].tag = q.tag;
    s->calls[s->n_calls].reply_to = q.reply_to;
    s->calls[s->n_calls].state = st;
    s->n_calls++;
    out_add(s, EP_TEXT_CALL, 0, q.tag, rec, 1 + n);
    free(rec);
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
        /* Each child sizes its KV pool from the memory free at its own
         * start, so the budget is stored at every hello, and ahead of
         * child_up: this child's snapshots, whose KV in use counts against
         * it, are dropped until then. */
        const int first = !atomic_load(&c->l->have_hello);
        const long long pool = (long long)h.kv_budget;
        const long long pool_was = atomic_load(&c->l->child_kv_budget);
        atomic_store(&c->l->child_kv_budget, pool);
        if (first) {
            c->l->hello = h;
            atomic_store(&c->l->have_hello, 1);
        } else if (pool != pool_was) {
            DLOG_INFO("[engine-link] the engine process's KV budget is {} tokens per engine, the "
                      "one before it had {}", pool, pool_was);
        }
        if (h.slots != c->l->hello.slots)
            DLOG_WARN("[engine-link] the engine process runs {} slots, its first ran {}", h.slots,
                      c->l->hello.slots);
        atomic_store(&c->l->child_slots, h.slots);
        /* Published before any snapshot that follows is stored: a reader
         * that sees a snapshot while child_up is 0 sees a dead child's. */
        c->hello = 1;
        atomic_store(&c->l->child_up, 1);
        return;
    }
    if (r->kind == EP_REPLY) { on_reply(s, r->id, p, r->len); return; }
    if (r->kind == EP_CONFIG) { config_store(c->l, p, r->len); return; }
    if (r->kind == EP_TEXT) { on_text(s, r->id, p, r->len); return; }
    if (r->kind == EP_SENT) {
        if (r->id) c->sent_ns = (int64_t)r->id;
        return;
    }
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
    case EP_PIECES: c->pieces++; on_pieces(s, job, p, r->len); break;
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
    s->stopped_ns = 0;
    s->in.n = 0;      /* a dead child's half-sent frame */
    for (int i = 0; i < s->n_calls; i++) free(s->calls[i].state);
    s->n_calls = 0;   /* their callers' engine_call monitors see the link's DOWN */
    /* The dead child's state goes before child_up does, so a reader that
     * sees child_up 0 never finds it. */
    if (!LINK_DST_BUG(DST_BUG_LINK_SNAPSHOT_KEPT)) {
        snap_store(l, NULL);
        publish_snapshot(l, NULL);
    }
    atomic_store(&l->child_up, 0);
    atomic_store(&l->child_silent, 0);
    atomic_fetch_add(&l->child_deaths, 1);
    /* The model did not load or the device did not open: the server's
     * start fails, as it does in process, instead of retrying. */
    if (!atomic_load(&l->have_hello)) atomic_store(&l->start_failed, 1);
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

/* The child's end of the channel closed (the transport's end notice): it
 * sends nothing more, and its DOWN follows once it is reaped, which after
 * a crash waits for its core. Until then no new job goes to it and /ready
 * is 503, as from its death on; the jobs it holds wait for the DOWN,
 * which answers them or gives them to the next child. */
static void on_child_ending(EngineLink *l) {
    EngineLinkState *s = l->state;
    /* Also before its hello: a child that faults while it loads the model
     * sends nothing more either. */
    if (!s->stopped_ns) s->stopped_ns = xtc_clock_mono();
    if (!s->hello) return;
    s->hello = 0;
    snap_store(l, NULL);
    publish_snapshot(l, NULL);
    atomic_store(&l->child_up, 0);
    if (!s->shutdown)
        DLOG_WARN("[engine-link] the engine process's channel ended: /ready is 503 until the "
                  "next one says hello");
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
    s->calls[s->n_calls].state = NULL;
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

/* The silence watch: when the current child, which said hello, is due to
 * have sent something (its snapshots come at least once a second), or 0
 * when there is nothing to watch. The link's receive waits until then.
 * NB: it is the only sign of a child that stops without ending its
 * channel: a stopped or wedged one, and one killed by a signal libxtc's
 * crash handler does not take (or with no handler, as under the
 * sanitizers), which keeps the channel open until its core is written. */
static int64_t silence_due(EngineLink *l) {
    const EngineLinkState *s = l->state;
    if (!l->silence_ns || !s->hello || !s->child_live || atomic_load(&l->child_silent)) return 0;
    return s->heard_ns + l->silence_ns;
}

/* A child past its due time is silent (child_silent, which /ready reads)
 * until its next message. Checked on every turn of the link's loop, so a
 * stream of other messages to the link does not hide it. */
static void silence_check(EngineLink *l) {
    const int64_t due = silence_due(l);
    if (!due || xtc_clock_mono() < due) return;
    atomic_store(&l->child_silent, 1);
    l->state->stopped_ns = xtc_clock_mono();
    DLOG_WARN("[engine-link] the engine process sent nothing for {} ms: /ready is 503 until it "
              "sends again or the next one says hello", (long long)(l->silence_ns / 1000000));
}

/* The stop watch: when a child the link saw stop (its channel ended, or it
 * went silent) is due to have been reaped, or 0 when there is nothing to
 * watch. A child that ends takes about a second from the end of its
 * channel; one that is still there after stuck_ns will not end by itself:
 * it is stopped, or wedged, or it faulted with the allocator's lock held
 * and libxtc's crash handler, which allocates, waits for that lock. */
static int64_t stuck_due(EngineLink *l) {
    const EngineLinkState *s = l->state;
    /* Not in a drain: the app's drain deadline ends the link, and with it
     * the child, anyway. */
    if (!l->stuck_ns || !s->stopped_ns || !s->child_live || s->shutdown) return 0;
    return s->stopped_ns + l->stuck_ns;
}

/* Ends a child past that time, unless it must be kept (ops->keep: its core
 * is being written, or it is in its exit), which is asked again a stuck_ns
 * later. Its DOWN follows, and the restart is the one every death gets. */
static void stuck_check(EngineLink *l) {
    EngineLinkState *s = l->state;
    const int64_t due = stuck_due(l);
    if (!due || xtc_clock_mono() < due) return;
    if (l->ops->keep && l->ops->keep(l->ops->ud)) {
        s->stopped_ns = xtc_clock_mono();
        return;
    }
    s->stopped_ns = 0;
    DLOG_ERROR("[engine-link] the engine process stopped {} ms ago and has not ended: ending it",
               (long long)(l->stuck_ns / 1000000));
    /* As link_at_exit(): the sender first, so that it is not inside a send
     * on the channel the stop frees. */
    if (!xtc_pid_is_none(s->sender)) (void)xtc_exit_pid(s->sender, 1);
    s->sender = XTC_PID_NONE;
    l->ops->stop(l->ops->ud);
}

/* The app's drain: no new jobs, held ones refused, the child told. */
static void begin_shutdown(EngineLink *l) {
    EngineLinkState *s = l->state;
    if (s->shutdown) return;
    s->shutdown = 1;
    for (int k = 0; k < l->n_eng; k++) if (l->eng[k]) atomic_store(&l->eng[k]->shutdown, 1);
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
        if (!l->eng[k]) continue;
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
    if (xtc_down_info(msg, sz, &di) == XTC_OK && (info->flags & XTC_MSG_SYS)) {
        if (xtc_pid_eq(di.pid, s->child)) {
            XTC_INJECTION_POINT("davros.link.child_down");   /* tests: a child reaped late */
            DLOG_WARN("[engine-link] the engine process ended (down kind {}, exit {}, signal {})",
                      (int)di.kind, di.exit_code, di.signal);
            calls_end(s, 1);
            on_child_death(l);
            return 1;
        }
        if (xtc_pid_eq(di.pid, s->sender)) {
            s->sender = XTC_PID_NONE;   /* the channel broke: the child's death follows */
            l->ops->stop(l->ops->ud);
            return 0;
        }
        on_requester_down(l, di.pid);
        return 0;
    }
    if ((info->flags & XTC_MSG_SYS) && xtc_pid_eq(info->from, s->child) &&
        xtc_xproc_end_info(msg, sz, NULL) == XTC_OK) {
        on_child_ending(l);
        return 0;
    }
    xtc_room_info_t room = XTC_ROOM_INFO_INIT;
    if (xtc_room_decode(msg, sz, &room) == XTC_OK) { on_room(l, room.pid, room.ref); return 0; }
    if (xtc_app_is_shutdown_msg(msg, sz)) { begin_shutdown(l); return 0; }
    if (xtc_pid_eq(info->from, s->child)) {
        s->heard_ns = xtc_clock_mono();
        s->stopped_ns = 0;
        if (atomic_exchange(&l->child_silent, 0))
            DLOG_INFO("[engine-link] the engine process sends again: /ready follows it");
        RecCtx c = { l, 0, 0, 0 };
        const void *frame = NULL;
        size_t len = 0;
        int got = frame_take(&s->in, msg, sz, &frame, &len);
        if (got <= 0) {
            if (got < 0) DLOG_ERROR("[engine-link] a malformed chunk from the engine process");
            return 0;
        }
        if (for_each_rec(frame, len, on_rec, &c) != 0)
            DLOG_ERROR("[engine-link] a malformed frame from the engine process");
        delivery_record(&c);
        if (c.hello && !s->hello) {
            s->hello = 1;
            replay_send(s);   /* before any job: a held request may name a replayed load */
            send_held(l);
        }
        return 0;
    }
    if (sz >= sizeof(LinkTextReq) && ((const uint8_t *)msg)[0] == LINK_TEXT_REQ) {
        on_call(s, (const unsigned char *)msg, sz);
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
    calls_end(s, 0);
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
 * link never leaves a child running beside its successor's. A child still
 * there when the drain's deadline ends the link takes the checkpoints it
 * was writing with it, and says nothing itself: its last snapshot has their
 * number, at most EP_SNAPSHOT_NS old from a child that runs. It can be one
 * too many: the write in progress may land before the child ends. */
static void link_at_exit(void *arg) {
    EngineLink *l = (EngineLink *)arg;
    EngineLinkState *s = l->state;
    if (s->shutdown && s->child_live && l->kv_dir)
        kvstore_warn_unwritten(l->snap.kv_unwritten, l->kv_dir);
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
    link_sync(l);
    s->out.n = 0;   /* records for a dead child */
    s->hello = 0;
    s->stopped_ns = 0;
    s->sender = XTC_PID_NONE;
    publish_snapshot(l, NULL);   /* until the child's first snapshot */
    if (!xtc_pid_is_none(prev)) recover(l);
    SenderCell *cell = (SenderCell *)calloc(1, sizeof(*cell));
    if (cell) {
        cell->ops = l->ops;
        cell->next = s->senders;
        s->senders = cell;
    }
    if (!cell || xtc_proc_at_exit(link_at_exit, l) != XTC_OK ||
        xtc_proc_spawn_monitor(xtc_proc_loop(), sender_main, cell, NULL, &s->sender,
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
        link_sync(l);
        drain_inboxes(l);
        if (s->shutdown && !s->child_live && !s->jobs) break;
        int64_t d = expire_held(l), timeout = -1;
        silence_check(l);
        stuck_check(l);
        int64_t quiet = silence_due(l);
        const int64_t stuck = stuck_due(l);
        if (stuck && (!quiet || stuck < quiet)) quiet = stuck;
        if (quiet && (!d || quiet < d)) d = quiet;
        out_flush(s);
        publish(l);
        if (d) timeout = d > xtc_clock_mono() ? d - xtc_clock_mono() : 0;
        if (s->out.n && (timeout < 0 || timeout > 1000000LL)) timeout = 1000000LL;
        void *msg = NULL;
        size_t sz = 0;
        xtc_msg_info_t info = XTC_MSG_INFO_INIT;
        if (xtc_recv_match_info(0, match_any, NULL, &msg, &sz, &info, timeout) != XTC_OK) continue;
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
    if (!l) return;
    free((char *)atomic_exchange(&l->config_doc, (uintptr_t)0));
    while (l->config_old) {
        EpConfigOld *o = l->config_old;
        l->config_old = o->next;
        free(o->doc);
        free(o);
    }
    if (!l->state) return;
    while (l->state->replay) {
        LinkReplay *r = l->state->replay;
        l->state->replay = r->next;
        free(r);
    }
    for (int i = 0; i < l->state->n_calls; i++) free(l->state->calls[i].state);
    while (l->state->senders) {   /* a sender freed with its loop may hold a frame */
        SenderCell *c = l->state->senders;
        l->state->senders = c->next;
        xtc_free(c->held);
        free(c);
    }
    free(l->state->out.p);
    free(l->state->in.p);
    free(l->state);
    l->state = NULL;
}

/* ── The child's root and parent link ─────────────────────────────────── */

void (*engine_child_hello_fill)(EpHello *h);
int (*engine_child_restarts)(void);
int (*engine_child_unwritten)(int *busy);
char *(*engine_child_config_json)(void);

/* A job the child holds, in its own table: the builder's job, the spec's
 * storage, and the parent's id. The root and the parent link run on one
 * loop and share the table, so a lookup by id needs no lock, and a piece
 * that arrives after the job's release finds nothing instead of a freed
 * job. */
typedef struct ChildJob {
    EngineJob       *job;
    void           (*free_fn)(EngineJob *);   /* the builder's, kept from the engine */
    JobSpecRead      rd;
    uint64_t         id;
    int              eng;
    struct ChildJob *next;
} ChildJob;

typedef struct EngineChildState {
    ChildJob *jobs;
    Buf       out;        /* the parent link's next frame */
    Buf       sending;    /* the frame a send is parked on */
    Buf       in;         /* a chunked frame from the server, as far as it came */
    void     *cur_msg;    /* the frame the root handles; freed at fini if it died there */
    int       hello;      /* EP_HELLO sent */
    /* The engines owed an ENGINE_SYNCED after the next frame is written
     * (engine.c's sync_started). An engine asks once and waits, so one
     * each; one past that goes unanswered and its engine's wait runs out. */
    EngineSyncMsg sync[EP_MAX_ENGINES];
    int       n_sync;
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
    c->job->free_fn = c->free_fn;
    ch->ops->job_free(ch->ops->ud, c->job);
    job_spec_release(&c->rd);
    free(c);
}

static void pl_rec(EngineChildState *s, uint8_t kind, int eng, uint64_t id, const void *p,
                   size_t n);

static void child_admit(EngineChild *ch, const EpRec *r, const unsigned char *p) {
    EngineChildState *s = ch->state;
    if (r->eng >= ch->n_eng || child_find(s, r->id)) return;
    if (!ch->eng[r->eng]) {   /* a served model unloaded here, or not loaded yet */
        EpRejected rj;
        memset(&rj, 0, sizeof(rj));
        rj.status = 503;
        snprintf(rj.why, sizeof(rj.why), "The model is not loaded in the engine process; retry");
        rj.retry_after_s = 1;
        pl_rec(s, EP_REJECTED, r->eng, r->id, &rj, sizeof(rj));
        return;
    }
    ChildJob *c = (ChildJob *)calloc(1, sizeof(*c));
    EngineJob spec;
    char err[100] = "";   /* fits EpRejected.why after the prefix below */
    if (!c || job_spec_read(p, r->len, &spec, &c->rd, err, sizeof(err)) != 0) {
        EpRejected rj;
        memset(&rj, 0, sizeof(rj));
        rj.status = 500;
        snprintf(rj.why, sizeof(rj.why), "the engine process could not read the request: %s",
                 c ? err : "out of memory");
        pl_rec(s, EP_REJECTED, r->eng, r->id, &rj, sizeof(rj));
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
        if (LINK_DST_BUG(DST_BUG_LINK_REJECT_UNSTAMPED))
            (void)buf_add(&s->out, EP_REJECTED, r->eng, r->id, &rj, sizeof(rj));
        else
            pl_rec(s, EP_REJECTED, r->eng, r->id, &rj, sizeof(rj));
        job_spec_release(&c->rd);
        free(c);
        return;
    }
    c->job->link_id = r->id;
    c->job->requester = ch->link_pid;
    c->free_fn = c->job->free_fn;
    c->job->free_fn = NULL;   /* the child's table owns it */
    c->next = s->jobs;
    s->jobs = c;
    if (engine_admit(ch->eng[r->eng], c->job) != 0) {
        EpRejected rj;
        memset(&rj, 0, sizeof(rj));
        rj.status = 503;
        snprintf(rj.why, sizeof(rj.why), "Server is shutting down");
        pl_rec(s, EP_REJECTED, r->eng, r->id, &rj, sizeof(rj));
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
        if (!cc->ch->eng[k]) continue;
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

/* Messages the root and the call procs send the parent link, besides the
 * engine's ENGINE_* ones. */
enum {
    PL_POKE = 0x01,   /* the shared out buffer has records: send them */
    PL_BYE,           /* the engines drained: send the rest and return */
    PL_HELLO,         /* EpHello follows */
    PL_SNAPSHOT,      /* EpSnapshot follows */
    PL_CONFIG,        /* the /v1/config document follows */
    PL_TEXT,          /* a text call's tag (8 bytes) and its answer follow (child_text_main) */
};

char *(*engine_child_text)(uint8_t what, const void *body, size_t n);

/* A text or state call: answered on a proc of its own, sent through the
 * parent link (PL_TEXT: the tag, then the text). The work may run on the
 * blocking pool; the root goes on meanwhile. A replayed state call (tag
 * 0) is answered to no one. */
typedef struct { EngineChild *ch; uint64_t tag; uint8_t what; size_t n; unsigned char body[]; }
    ChildText;

/* The engines' state now, less the send's own fields (sent_ns, seq). */
static void child_snap_fill(const EngineChild *ch, EpSnapshot *s) {
    memset(s, 0, sizeof(*s));
    s->n_engines = ch->n_eng;
    s->restarts = engine_child_restarts ? engine_child_restarts() : 0;
    s->kv_unwritten = engine_child_unwritten ? engine_child_unwritten(NULL) : 0;
    for (int k = 0; k < ch->n_eng; k++)
        if (ch->eng[k]) engine_snapshot_fill(ch->eng[k], &s->eng[k]);
}

/* Sends snapshot s to the parent link; returns 1 when it took it. */
static int child_snap_send(const EngineChild *ch, const EpSnapshot *s) {
    uint8_t m[1 + sizeof(EpSnapshot)];
    m[0] = PL_SNAPSHOT;
    memcpy(m + 1, s, sizeof(*s));
    return xtc_send(ch->link_pid, m, sizeof(m)) == XTC_OK;
}

static void child_text_main(void *arg) {
    ChildText *ct = (ChildText *)arg;
    const uint8_t what = ct->tag == 0 ? (uint8_t)(ct->what | EP_STATE_REPLAY) : ct->what;
    char *t = engine_child_text ? engine_child_text(what, ct->body, ct->n) : NULL;
    if (ct->tag == 0) {
        if (t && t[0] != '+')
            DLOG_ERROR("[engine-child] a load the server made earlier failed here: {}", t);
        free(t);
        free(ct);
        return;
    }
    /* The /metrics page goes out behind a snapshot of the same moment: the
     * server totals the engines' counters from its last snapshot, which
     * child_snap_main may have sent up to a second before the work that
     * the page already counts. */
    if (ct->what == EP_TEXT_METRICS) {
        EpSnapshot now;
        child_snap_fill(ct->ch, &now);
        now.sent_ns = xtc_clock_mono();
        (void)child_snap_send(ct->ch, &now);
    }
    size_t n = t ? strlen(t) : 0;
    char *m = (char *)malloc(1 + sizeof(ct->tag) + n);
    if (m) {
        m[0] = PL_TEXT;
        memcpy(m + 1, &ct->tag, sizeof(ct->tag));
        if (n) memcpy(m + 1 + sizeof(ct->tag), t, n);
        (void)xtc_send_wait(ct->ch->link_pid, m, 1 + sizeof(ct->tag) + n, 2000LL * 1000 * 1000);
        free(m);
    }
    free(t);
    free(ct);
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
    case EP_TEXT_CALL: {
        if (r->len < 1) break;
        ChildText *ct = (ChildText *)calloc(1, sizeof(*ct) + r->len - 1);
        if (!ct) break;
        ct->ch = ch;
        ct->tag = r->id;
        ct->what = p[0];
        ct->n = r->len - 1;
        memcpy(ct->body, p + 1, ct->n);
        if (ct->tag == 0 && ct->what >= EP_STATE_FIRST) {
            /* A replayed load runs before any job reaches the engines (they
             * admit in frame order), so a request that names it finds it. */
            child_text_main(ct);
            break;
        }
        if (xtc_proc_spawn(xtc_proc_loop(), child_text_main, ct, NULL, NULL) != XTC_OK) free(ct);
        break;
    }
    case EP_SHUTDOWN: x->shutdown = 1; break;
    default: break;
    }
}



static void pl_rec(EngineChildState *s, uint8_t kind, int eng, uint64_t id, const void *p,
                   size_t n) {
    if (!s->out.n && buf_add(&s->out, EP_SENT, 0, 0, NULL, 0) != 0) return;   /* pl_send fills it */
    if (buf_add(&s->out, kind, eng, id, p, n) != 0)
        DLOG_ERROR("[engine-child] out of memory queueing a record for the server");
}

/* One engine message for some job; returns 1 at PL_BYE. */
static int pl_handle(EngineChild *ch, const uint8_t *m, size_t sz) {
    EngineChildState *s = ch->state;
    uint8_t kind = sz ? m[0] : 0;
    if (kind == PL_BYE) return 1;
    if (kind == ENGINE_SYNC && sz >= sizeof(EngineSyncMsg)) {
        if (s->n_sync < EP_MAX_ENGINES) memcpy(&s->sync[s->n_sync++], m, sizeof(EngineSyncMsg));
        return 0;
    }
    if (kind == PL_HELLO && sz >= 1 + sizeof(EpHello)) {
        pl_rec(s, EP_HELLO, 0, 0, m + 1, sizeof(EpHello));
        s->hello = 1;
        return 0;
    }
    if (kind == PL_TEXT && sz >= 1 + sizeof(uint64_t)) {
        uint64_t tag;
        memcpy(&tag, m + 1, sizeof(tag));
        pl_rec(s, EP_TEXT, 0, tag, m + 1 + sizeof(tag), sz - 1 - sizeof(tag));
        return 0;
    }
    if (kind == PL_CONFIG) {
        pl_rec(s, EP_CONFIG, 0, 0, m + 1, sz - 1);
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
        void *out = NULL;
        size_t out_len = 0;
        if (ch->ops->output) ch->ops->output(ch->ops->ud, job, &out, &out_len);
        unsigned char *rec = out_len ? (unsigned char *)malloc(sizeof(d) + out_len) : NULL;
        if (rec) {
            memcpy(rec, &d, sizeof(d));
            memcpy(rec + sizeof(d), out, out_len);
            pl_rec(s, EP_DONE, c->eng, c->id, rec, sizeof(d) + out_len);
        } else {
            /* No outputs, or no memory for them: the server's reader
             * then finds none and fails the reply, not the process. */
            pl_rec(s, EP_DONE, c->eng, c->id, &d, sizeof(d));
        }
        free(rec);
        free(out);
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
    XTC_INJECTION_POINT("davros.link.child_flush");   /* tests: a frame written late */
    Buf b = s->sending;   /* swap: the old frame's buffer becomes the next out */
    s->sending = s->out;
    s->out = b;
    s->out.n = 0;
    /* The send time, for the server's delivery-delay histogram: one host,
     * one monotonic clock for both processes. Written over the frame's
     * reserved first record (pl_rec puts one at the start of each frame). */
    EpRec sent = { EP_SENT, 0, 0, 0, (uint64_t)xtc_clock_mono() };
    if (s->sending.n >= sizeof(sent)) memcpy(s->sending.p, &sent, sizeof(sent));
    int rc = send_frame(ch->ops->send, ch->ops->ud, s->sending.p, s->sending.n);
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
        /* Every record an asking engine sent before its ENGINE_SYNC is
         * written: it may run the step that could end this process. */
        for (int i = 0; i < s->n_sync; i++) {
            s->sync[i].kind = ENGINE_SYNCED;
            (void)xtc_send(s->sync[i].reply_to, &s->sync[i], sizeof(s->sync[i]));
        }
        s->n_sync = 0;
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
    if (a->restarts != b->restarts || a->kv_unwritten != b->kv_unwritten) return 1;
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
    EpSnapshot prev, cur;
    memset(&prev, 0, sizeof(prev));
    int64_t last = 0;
    for (int32_t seq = 1;; seq++) {
        child_snap_fill(ch, &cur);
        int64_t now = xtc_clock_mono();
        int due = snap_busy(&cur) || snap_busy(&prev) || snap_flags_differ(&cur, &prev) ||
                  now - last >= 10 * EP_SNAPSHOT_NS;
        if (due) {
            cur.sent_ns = now;
            cur.seq = seq;
            if (child_snap_send(ch, &cur)) {
                prev = cur;
                last = now;
            }
        }
        (void)xtc_proc_sleep(EP_SNAPSHOT_NS);
    }
}

/* 1 while an engine of the primary's has not returned from its drain or
 * the disk KV store has a checkpoint to write. */
static int child_draining(const EngineChild *ch) {
    for (int k = 0; k < ch->n_eng && k < EP_FIRST_SERVED; k++)
        if (ch->eng[k] && !xtc_pid_is_none(xtc_atomic_pid_load(&ch->eng[k]->pid))) return 1;
    int busy = 0;
    if (engine_child_unwritten) (void)engine_child_unwritten(&busy);
    return busy;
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
    for (int k = 0; k < ch->n_eng; k++) {
        h.capacity[k] = ch->eng[k] ? ch->eng[k]->capacity : 0;
        h.seq_len[k] = ch->eng[k] && ch->eng[k]->cfg ? ch->eng[k]->cfg->seq_len : 0;
    }
    if (engine_child_hello_fill) engine_child_hello_fill(&h);
    hello[0] = PL_HELLO;
    memcpy(hello + 1, &h, sizeof(h));
    (void)xtc_send_wait(ch->link_pid, hello, sizeof(hello), -1);
    char *cfg = engine_child_config_json ? engine_child_config_json() : NULL;
    if (cfg) {
        size_t n = strlen(cfg);
        char *m = (char *)malloc(n + 1);
        if (m) {
            m[0] = PL_CONFIG;
            memcpy(m + 1, cfg, n);
            (void)xtc_send_wait(ch->link_pid, m, n + 1, -1);
            free(m);
        }
        free(cfg);
    }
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
            const void *frame = NULL;
            size_t len = 0;
            int got = frame_take(&s->in, m, sz, &frame, &len);
            if (got < 0) DLOG_ERROR("[engine-child] a malformed chunk from the server");
            if (got > 0 && for_each_rec(frame, len, child_on_rec, &x) != 0)
                DLOG_ERROR("[engine-child] a malformed frame from the server");
            shutdown |= x.shutdown;
        }
        s->cur_msg = NULL;
        xtc_free(m);
        /* The drain request, as xtc_app sends it, may not be lost to a
         * full mailbox: wait for room (once per engine). */
        if (shutdown && !drained_sent) {
            drained_sent = 1;
            /* The primary's engines; a served model's the app's drain
             * stops (its supervisor's child). */
            for (int k = 0; k < ch->n_eng && k < EP_FIRST_SERVED; k++)
                if (ch->eng[k])
                    (void)xtc_send_wait(engine_lookup(ch->eng[k]), XTC_APP_SHUTDOWN_MSG,
                                        sizeof(XTC_APP_SHUTDOWN_MSG), -1);
        }
        if (s->out.n) {
            uint8_t poke = PL_POKE;
            (void)xtc_send_wait(ch->link_pid, &poke, 1, -1);
        }
    }
    /* The engines drained: wait (bounded, and the server's drain ends the
     * child sooner) for them to return and for the last checkpoints to be on
     * disk, so their app's stop finds nothing to cut. The snapshots go on
     * meanwhile: the server sees that the child runs, and how many
     * checkpoints it would lose. */
    for (int i = 0; i < 3000 && child_draining(ch); i++)
        (void)xtc_proc_sleep(10LL * 1000 * 1000);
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
        int down = xtc_down_info(m, sz, &di) == XTC_OK && xtc_pid_eq(di.pid, ch->link_pid);
        xtc_free(m);
        if (down) break;
    }
}

void engine_child_fini(EngineChild *c) {
    if (!c || !c->state) return;
    while (c->state->jobs) child_release(c, c->state->jobs);
    free(c->state->out.p);
    free(c->state->sending.p);
    free(c->state->in.p);
    if (c->state->cur_msg) xtc_free(c->state->cur_msg);
    free(c->state);
    c->state = NULL;
}
