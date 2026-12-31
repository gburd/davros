/*
 * kv_cache/kvstore.c — see kv_cache/kvstore.h.
 */
#include "kv_cache/kvstore.h"
#include "core/log.h"
#include "kv_cache/kv_quant_ops.h"
#include "kv_cache/kv_records.h"

#include <xtc.h>
#include <xtc_app.h>
#include <xtc_inject.h>
#include <xtc_proc.h>
#include <xtc_sync.h>

#include <stdlib.h>
#include <string.h>

/* Planted bugs for the store's deterministic-simulation test
 * (tests/dst/kvstore.c, `make check-dst-bugs`): a build with
 * -DDAVROS_DST_INJECT_BUG=n turns on bug n, which the sweep must catch.
 * In every other build each test below is the constant 0. */
#if defined(DAVROS_DST_INJECT_BUG)
#  define DAVROS_DST_BUG(n) ((DAVROS_DST_INJECT_BUG) == (n))
#else
#  define DAVROS_DST_BUG(n) 0
#endif
#define DST_BUG_STRAY_DONE      16   /* done_cast takes a 'D' from any sender (S1) */
#define DST_BUG_DOWN_KEEPS      17   /* the writer's DOWN leaves its writes pending (S4) */
#define DST_BUG_FAILED_IS_PUT   18   /* a failed write counts as a put (S1) */
#define DST_BUG_ABORT_LEAKS     21   /* kvstore_put_abort keeps the bytes (S2) */
#define DST_BUG_NO_CAST_DTOR    22   /* a 'P' or 'D' a dead server never saw is freed unread (S2) */

/* Requests (the first byte):
 *   'P' cast: KvDiskCkpt * (the server owns it), written when it adds
 *       enough to what the store holds (worth_writing); an
 *       xtc_svr_cast_dtor, so one the server never sees is put_lost's
 *   'L' call: KvLoadReq, reply KvLoadRep (the KV loaded, and the longest
 *       prefix held, which the caller's next write is judged against)
 *   'C' call: KvLoadReq, reply the longest prefix held (an int); the
 *       shutdown pass's puts ask it first
 *   'S' cast (one byte, from the writer): rescan and evict to the budget,
 *       for a dead predecessor's write that landed with no put_finish
 * Pointers travel in the messages: client and server share the process,
 * and every call waits for its reply (no timeout), so what a request
 * points at outlives its handling. */
typedef struct { char kind; KvDiskCkpt *c; KvKey key; } KvPutMsg;
typedef struct {
    char kind;
    uint64_t key;
    const int *tokens;
    int n, have, max;
    int (*pays)(void *ud, int have, int m);   /* 'L': KvFetch.pays */
    void *pays_ud;
} KvLoadReq;
typedef struct { int m, held; void *kv; } KvLoadRep;

/* A deferred 'C' reply: sent once no write is pending, so the shutdown
 * pass's ask still waits for the puts before it (review w8-batch2-3 F2). */
typedef struct KvAsk {
    struct KvAsk   *next;
    xtc_svr_call_t *call;
    uint64_t        key;
    const int      *tokens;
    int             n;
} KvAsk;

static void ckpt_free(KvDiskCkpt *c) {
    if (!c) return;
    free(c->tokens);
    free(c->kv);
    free(c);
}

/* A payload buffer of at least bytes for a put: the smallest kept one
 * that fits (its pages already faulted in), else a new one; *size the
 * bytes it holds. Any thread. */
static void *stage_take(KvStore *k, uint64_t bytes, uint64_t *size) {
    void *buf = NULL;
    *size = bytes;
    if (k->stage_mu && xtc_amutex_lock(k->stage_mu, -1) == XTC_OK) {
        int best = -1;
        for (int i = 0; i < KVSTORE_STAGE_MAX; i++)
            if (k->stage[i] && k->stage_sz[i] >= bytes &&
                (best < 0 || k->stage_sz[i] < k->stage_sz[best]))
                best = i;
        if (best >= 0) {
            buf = k->stage[best];
            *size = k->stage_sz[best];
            k->stage[best] = NULL;
            k->stage_bytes -= k->stage_sz[best];
            atomic_fetch_add(&k->stage_hits, 1);
        }
        (void)xtc_amutex_unlock(k->stage_mu);
    }
    return buf ? buf : malloc((size_t)bytes);
}

/* A written put's payload buffer of bytes, kept for stage_take while the
 * kept ones and the puts still waiting stay within inflight_cap together
 * (so keeping them never holds more memory than a burst of puts may),
 * else freed. A full set gives up its smallest for a larger one. Any
 * thread. The writer frees what is kept once the disk has been idle
 * KVSTORE_STAGE_IDLE_S (stage_drop). */
static void stage_give(KvStore *k, void *buf, uint64_t bytes) {
    if (!buf) return;
    void *out = NULL;
    if (k->stage_mu && xtc_amutex_lock(k->stage_mu, -1) == XTC_OK) {
        int slot = -1;   /* the first empty one, else the smallest */
        for (int i = 0; i < KVSTORE_STAGE_MAX && (slot < 0 || k->stage[slot]); i++)
            if (slot < 0 || !k->stage[i] || k->stage_sz[i] < k->stage_sz[slot]) slot = i;
        if (k->stage[slot] && k->stage_sz[slot] < bytes) {
            out = k->stage[slot];
            k->stage_bytes -= k->stage_sz[slot];
            k->stage[slot] = NULL;
        }
        const uint64_t waiting = (uint64_t)atomic_load(&k->inflight);
        if (!k->stage[slot] && k->stage_bytes + bytes + waiting <= k->inflight_cap) {
            k->stage[slot] = buf;
            k->stage_sz[slot] = bytes;
            k->stage_bytes += bytes;
            buf = NULL;
        }
        (void)xtc_amutex_unlock(k->stage_mu);
    }
    free(out);
    free(buf);
}

/* Frees every kept payload buffer: after a burst an idle server would
 * otherwise hold up to inflight_cap of them (row 3-77, review w8-batch2-6
 * F7). Any thread. Returns the bytes freed. */
static uint64_t stage_drop(KvStore *k) {
    void *out[KVSTORE_STAGE_MAX] = { NULL };
    uint64_t freed = 0;
    if (k->stage_mu && xtc_amutex_lock(k->stage_mu, -1) == XTC_OK) {
        for (int i = 0; i < KVSTORE_STAGE_MAX; i++) {
            out[i] = k->stage[i];
            k->stage[i] = NULL;
        }
        freed = k->stage_bytes;
        k->stage_bytes = 0;
        (void)xtc_amutex_unlock(k->stage_mu);
    }
    for (int i = 0; i < KVSTORE_STAGE_MAX; i++) free(out[i]);
    return freed;
}

/* A checkpoint the server is done with: its payload goes back to the
 * kept buffers. */
static void ckpt_done(KvStore *k, KvDiskCkpt *c) {
    if (!c) return;
    stage_give(k, c->kv, c->kv_bytes ? c->kv_bytes
                                     : (uint64_t)c->n_tokens * kv_disk_bytes_per_pos(&k->model));
    c->kv = NULL;
    ckpt_free(c);
}

static int64_t now_s(void) { return kv_disk_now_ns() / 1000000000LL; }

/* The KvKeys this process wrote checkpoints under, by kv_key. shortcut:
 * a list scanned linearly, at most KVSTORE_KEYS of them (the adapters and
 * salts one server sees); past that a key's checkpoints are not
 * published. Owned by the server proc. */
#define KVSTORE_KEYS 256
typedef struct KvStoreKeys {
    int      n;
    uint64_t kv_key[KVSTORE_KEYS];
    KvKey    key[KVSTORE_KEYS];
} KvStoreKeys;

static void keys_note(KvStore *k, uint64_t kv_key, KvKey key) {
    KvStoreKeys *t = k->keys;
    if (!t || !kv_key) return;
    for (int i = 0; i < t->n; i++) if (t->kv_key[i] == kv_key) return;
    if (t->n == KVSTORE_KEYS) return;
    t->kv_key[t->n] = kv_key;
    t->key[t->n++] = key;
}

static int keys_find(const KvStore *k, uint64_t kv_key, KvKey *out) {
    *out = (KvKey){ 0, 0, 0, 0 };
    if (!kv_key) return 1;
    for (int i = 0; k->keys && i < k->keys->n; i++)
        if (k->keys->kv_key[i] == kv_key) { *out = k->keys->key[i]; return 1; }
    return 0;
}

/* The checkpoints of the index, listed for kv_records_update_many. */
typedef struct {
    const KvStore *k;
    const int    **tok;
    int           *n;
    KvKey         *key;
    int            cnt, cap;
} EvList;

static void ev_entry(void *ud, const int *tokens, int n, uint64_t kv_key) {
    EvList *l = (EvList *)ud;
    KvKey key;
    if (l->cnt == l->cap || !keys_find(l->k, kv_key, &key)) return;
    l->tok[l->cnt] = tokens;
    l->n[l->cnt] = n;
    l->key[l->cnt++] = key;
}

/* --kv-events: publish what changed in the index since the last call. A
 * checkpoint is a record slot of its own; slots past the index's entries
 * are empty. shortcut: the tracker holds KVSTORE_EVENT_FILES slots; a
 * directory with more of this model's files publishes the first that
 * many the scan lists. */
#define KVSTORE_EVENT_FILES 1024

static void events_publish(KvStore *k) {
    if (!k->events || !k->disk || kv_disk_generation(k->disk) == k->events_gen) return;
    EvList l = { k, NULL, NULL, NULL, 0, KVSTORE_EVENT_FILES };
    l.tok = (const int **)calloc(KVSTORE_EVENT_FILES, sizeof(int *));
    l.n = (int *)calloc(KVSTORE_EVENT_FILES, sizeof(int));
    l.key = (KvKey *)calloc(KVSTORE_EVENT_FILES, sizeof(KvKey));
    if (l.tok && l.n && l.key) {
        kv_disk_each(k->disk, ev_entry, &l);
        /* The same checkpoints in another order (a rescan) move between
         * slots: update_many publishes only what came or went. */
        if (kv_records_update_many(k->events, 0, KVSTORE_EVENT_FILES, (const int *const *)l.tok,
                                   l.n, l.key, k->event_fn, k->event_ud) >= 0) {
            k->events_gen = kv_disk_generation(k->disk);
            k->event_commit(k->event_ud);
        }
    }
    free(l.tok);
    free(l.n);
    free(l.key);
}

static void publish(KvStore *k) {
    KvDiskStats st;
    kv_disk_stats(k->disk, &st);
    atomic_store(&k->entries, st.entries);
    atomic_store(&k->bytes, (long long)st.bytes);
    atomic_store(&k->evictions, st.evictions);
    atomic_store(&k->corrupt, st.corrupt);
}

static int on_init(void *state) {
    KvStore *k = (KvStore *)state;
    /* Masked, as every callback that reads the directory is: a kill inside
     * kv_disk_open's scan would lose the index it is building, which is not
     * yet in k->disk for the next init to close (row 3-116). */
    (void)xtc_mask_enter();
    kv_disk_close(k->disk);   /* a killed predecessor's index (it ran no terminate) */
    k->disk = NULL;
    k->engine_ref = 0;
    /* A dead predecessor's pending writes are the writer's to free
     * (write_one). The writer is found again at the next put. */
    k->pending = NULL;
    atomic_store(&k->n_pending, 0);
    /* Its deferred asks: a saved call outlives its server, and the reply
     * frees it. The caller either has left its call on the server's DOWN
     * (held_prefix then reads 0, and libxtc drops this late reply at the
     * caller's next call, xtc_svr(3)) or takes this reply of 0, the same
     * answer. No ask's tokens are read: their caller may have moved on. */
    while (k->asks) {
        KvAsk *a = k->asks;
        k->asks = a->next;
        const int held = 0;
        (void)xtc_svr_reply(a->call, &held, sizeof(held));
        free(a);
    }
    k->draining = 0;
    k->writer = XTC_PID_NONE;
    k->writer_ref = 0;
    k->events_gen = ~0ULL;   /* a new index: publish what differs from the old view */
    /* The bytes a dead predecessor had taken (its pending writes, which the
     * writer frees and never releases, write_one) are its to give back;
     * every other reservation (a put begun and not yet cast, a cast that
     * fails at the dead pid) stays its caller's (row 3-78), and a put
     * still queued in the dead mailbox is put_lost's (row 3-83). */
    atomic_fetch_sub(&k->inflight, (long long)k->held_bytes);
    k->held_bytes = 0;
    if (kv_disk_open(&k->disk, k->dir, k->budget, &k->model) != 0) {
        DLOG_ERROR("[kv-disk] cannot use {}: KV checkpoints are off", k->dir);
        k->disk = NULL;
    }
    /* A directory over the budget (one lowered since, or a dead
     * predecessor's write that landed late) is evicted to it now, on the
     * scan kv_disk_open has just made, not at the next put. */
    if (k->disk) kv_disk_settle(k->disk, 0, now_s());
    if (k->disk) publish(k);
    events_publish(k);
    (void)xtc_mask_leave();
    return XTC_OK;   /* a server without a directory answers every call with a miss */
}

static void on_terminate(void *state, int reason) {
    (void)reason;
    KvStore *k = (KvStore *)state;
    kv_disk_close(k->disk);
    k->disk = NULL;
}

/* A checkpoint to write. Masked: a kill waits for the rename. */
/* In the server: a checkpoint is worth a write when it adds at least
 * min_tokens positions to the longest prefix a checkpoint already holds;
 * a cold prompt's also only when that is a quarter of it, so a
 * conversation's checkpoint is rewritten each time it grows by a quarter,
 * not every turn (the rewrites cost O(conversation) in total). Asked here,
 * where the index is, so the caller's thread never waits for the answer. */
static int pending_held(const KvStore *k, uint64_t kv_key, const int *tokens, int n);

static int held_now(KvStore *k, uint64_t kv_key, const int *tokens, int n) {
    int id = -1;
    const int on_disk = k->disk ? kv_disk_match_tokens(k->disk, kv_key, tokens, n, n, &id) : 0;
    const int pending = pending_held(k, kv_key, tokens, n);
    return on_disk > pending ? on_disk : pending;
}

static int worth_writing(KvStore *k, const KvDiskCkpt *c) {
    /* A checkpoint the writer has yet to write counts as held, so a second
     * put of the same prompt meanwhile is not written twice. */
    return kvstore_worth(k, c->n_tokens, held_now(k, c->kv_key, c->tokens, c->n_tokens), c->reason);
}

int kvstore_worth(const KvStore *k, int n, int held, int reason) {
    const int fresh = n - held;
    return fresh >= k->min_tokens && !(reason == KV_DISK_COLD && fresh * 4 < n);
}

/* A write handed to the writer (row 3-68): the checkpoint (the server
 * still owns it; the writer only reads it), where it goes, and its number,
 * which the server assigns and the writer's 'D' names it by. */
typedef struct KvPending {
    struct KvPending *next;
    KvDiskCkpt       *c;
    KvDiskWrite       w;
    uint64_t          seq;
} KvPending;
typedef struct { char kind; KvPending *p; xtc_pid_t from; } KvWriteMsg;   /* 'W' to the writer */
/* 'D' back. The server names the write by seq and takes it only from its
 * writer, by the envelope's sender; p is for done_lost only (a server that
 * never sees the 'D' leaves the record to the writer). */
typedef struct { char kind; uint64_t seq; int ok; KvPending *p; } KvDoneMsg;

/* The longest prefix of tokens a pending write under kv_key holds. */
static int pending_held(const KvStore *k, uint64_t kv_key, const int *tokens, int n) {
    int best = 0;
    for (const KvPending *p = k->pending; p; p = p->next) {
        if (p->c->kv_key != kv_key || p->c->n_tokens < best) continue;
        int m = 0;
        const int lim = p->c->n_tokens < n ? p->c->n_tokens : n;
        while (m < lim && p->c->tokens[m] == tokens[m]) m++;
        if (m == p->c->n_tokens || m == n) best = m > best ? m : best;
    }
    return best;
}

/* Writes one checkpoint for the server that sent w and tells it how the
 * write went. Masked from the write through that word, so a kill waits
 * for both and the server's count is the disk's. A write whose server
 * has died is the writer's to free: a killed server runs no terminate,
 * and its successor starts with no pending list. A full server mailbox
 * (XTC_E_AGAIN: a burst of puts and lookups) is waited out: the server
 * drains it one message at a time and never waits on the writer, so room
 * comes (row 3-73). Any other failure to tell the server ends the writer,
 * whose DOWN makes the server drop what it handed over, and the
 * supervisor restarts it. A dead server's write is freed while still
 * masked: a kill that came during the write unwinds at the leave. Its
 * file may have landed, and no put_finish will rescan for it: the server
 * now registered (a successor, if one is up) is asked to settle (an 'S'),
 * and one not up yet settles at its init (row 3-81). */
/* A write whose server died before it took the 'D': the record and its
 * checkpoint are the writer's to free, and the server now registered (a
 * successor, if one is up) is asked to settle (an 'S'), as the file may
 * have landed with no put_finish (row 3-81). With wait (the writer, a
 * proc) a refused 'S' is sent again until it is queued or the successor
 * is gone, as the 'D' is: a successor whose init scan ran before the file
 * landed learns of it only from the 'S'. Without wait (a destructor, which
 * must not block) one try: its 'D' was queued after the file landed and so
 * before the server died, and the successor's init scan sees the file. */
static void write_orphaned(const KvStore *k, KvPending *p, int wait) {
    ckpt_free(p->c);
    free(p);
    xtc_pid_t srv;
    static const char settle = 'S';
    if (!k->reg || xtc_reg_get(k->reg, "kvstore", &srv) != XTC_OK) return;
    while (xtc_svr_cast(srv, &settle, 1) == XTC_E_AGAIN && wait) (void)xtc_proc_sleep(1000000LL);
}

/* A 'D' that no server callback saw (row 3-83): the server died with it
 * queued, so its write is orphaned as if the cast had been refused.
 * libxtc calls this exactly once per such cast, on whatever thread frees
 * it, with no libxtc lock held (xtc_svr(3)). ud: the KvStore. */
static void done_lost(void *msg, void *ud) {
    KvDoneMsg d;
    memcpy(&d, msg, sizeof(d));
    xtc_free(msg);
    if (d.p) write_orphaned((const KvStore *)ud, d.p, 0);   /* NULL: not the writer's 'D' */
}

static void write_one(const KvStore *k, const KvWriteMsg *w) {
    (void)xtc_mask_enter();
    XTC_INJECTION_POINT("davros.kvstore.write");   /* tests: a slow disk */
    const KvDoneMsg v = { 'D', w->p->seq, kv_disk_write(&w->p->w, w->p->c, now_s()) == 0,
                          w->p };
    int rc = XTC_E_NOMEM;
    for (;;) {
        KvDoneMsg *d = (KvDoneMsg *)xtc_malloc(sizeof(*d));
        if (!d) break;
        *d = v;
        rc = DAVROS_DST_BUG(DST_BUG_NO_CAST_DTOR)
                 ? xtc_svr_cast(w->from, d, sizeof(*d))
                 : xtc_svr_cast_dtor(w->from, d, sizeof(*d), done_lost, (void *)k);
        if (DAVROS_DST_BUG(DST_BUG_NO_CAST_DTOR) && rc == XTC_OK) xtc_free(d);
        if (rc == XTC_OK) break;
        xtc_free(d);
        if (rc != XTC_E_AGAIN) break;
        (void)xtc_proc_sleep(1000000LL);
    }
    if (rc == XTC_E_INVAL) write_orphaned(k, w->p, 1);   /* the server is dead */
    XTC_INJECTION_POINT("davros.kvstore.written");   /* tests: the write's end, told or not */
    (void)xtc_mask_leave();
    if (rc != XTC_OK && rc != XTC_E_INVAL) (void)xtc_exit_self(rc);
}

/* On the app's drain: monitors the server, so the writer ends after it
 * and the engine's shutdown checkpoints, which reach the server once the
 * drain has begun, still have a writer. Returns 0 when there is no
 * server to wait for. */
static int writer_drain(const KvStore *k, uint64_t *server_ref) {
    xtc_pid_t srv;
    return k->reg && xtc_reg_get(k->reg, "kvstore", &srv) == XTC_OK &&
           xtc_monitor(srv, server_ref) == XTC_OK;
}

/* The writer child's body (arg: the KvStore). It touches no index: each
 * 'W' is a checkpoint the server has made room for and named, written
 * whole under a temporary name and renamed into place (kv_disk_write).
 * After KVSTORE_STAGE_IDLE_S with no message and no write waiting it
 * frees the kept put buffers (stage_drop, under their own lock): a put
 * that was cancelled or not worth writing keeps one without waking the
 * writer, so the wait is a plain timeout. It ends on a kill, or after the
 * server once the app drains. */
void kvstore_writer_main(void *arg) {
    KvStore *k = (KvStore *)arg;
    uint64_t server_ref = 0;
    for (;;) {
        void *msg = NULL;
        size_t sz = 0;
        const int rc = xtc_recv(&msg, &sz, k->stage_idle_ns);
        if (xtc_err_is_timeout(rc)) {
            if (atomic_load(&k->inflight) == 0) (void)stage_drop(k);
            continue;
        }
        if (rc != XTC_OK) return;
        if (sz == sizeof(KvWriteMsg) && ((const char *)msg)[0] == 'W') {
            KvWriteMsg w;
            memcpy(&w, msg, sizeof(w));
            xtc_free(msg);
            write_one(k, &w);
            continue;
        }
        const int drain = xtc_app_is_shutdown_msg(msg, sz);
        xtc_down_info_t di = XTC_DOWN_INFO_INIT;
        const int down = !drain && xtc_down_info(msg, sz, &di) == XTC_OK;
        xtc_free(msg);
        if (drain && !writer_drain(k, &server_ref)) return;
        if (down && server_ref && di.ref == server_ref) return;
    }
}

/* The writer to hand a write to: the one the server monitors, else the
 * app's current KVSTORE_WRITER, monitored from here (its DOWN drops the
 * writes it holds). Returns 0, or -1 when the registry names none. */
static int writer_find(KvStore *k) {
    if (!xtc_pid_is_none(k->writer)) return 0;
    xtc_pid_t w;
    if (!k->reg || xtc_reg_get(k->reg, KVSTORE_WRITER, &w) != XTC_OK) return -1;
    if (xtc_monitor(w, &k->writer_ref) != XTC_OK) return -1;
    k->writer = w;
    k->no_writer_warned = 0;
    return 0;
}

/* Ends pending write p (unlinked by the caller): the index learns of it
 * (kv_disk_put_finish), the counters and the in-flight bytes follow. */
/* Releases bytes of a put this incarnation took (put_cast): from the
 * store's in-flight count and from what the server holds. Server proc. */
static void server_release(KvStore *k, uint64_t bytes) {
    k->held_bytes -= bytes;
    kvstore_release(k, bytes);
}

static void pending_end(KvStore *k, KvPending *p, int ok, int cause) {
    if (k->disk) kv_disk_put_finish(k->disk, &p->w, p->c, ok, now_s());
    const int put = ok || DAVROS_DST_BUG(DST_BUG_FAILED_IS_PUT);
    atomic_fetch_add(put ? &k->puts : &k->put_drops, 1);
    if (!put) atomic_fetch_add(&k->drops[cause], 1);
    server_release(k, (uint64_t)p->c->n_tokens * kv_disk_bytes_per_pos(&k->model));
    ckpt_done(k, p->c);
    free(p);
    atomic_fetch_sub(&k->n_pending, 1);
}

/* 1 when the server's mailbox holds nothing (queued or saved). Server proc. */
static int mailbox_empty(void) {
    xtc_mailbox_stats_t ms = XTC_MAILBOX_STATS_INIT;
    return xtc_proc_mailbox_stats(xtc_self(), &ms) == XTC_OK && ms.depth + ms.saved == 0;
}

/* With no write pending: the deferred 'C' replies, and a drain's stop.
 * The drain (draining: the engine is gone, so nothing new comes from it)
 * stops once the writes are done and the mailbox is empty, so every put
 * the engine sent before it went is handled first. */
static int pending_settled(KvStore *k) {
    if (atomic_load(&k->n_pending) > 0) return XTC_SVR_CONTINUE;
    while (k->asks) {
        KvAsk *a = k->asks;
        k->asks = a->next;
        int id = -1;
        int held = k->disk ? kv_disk_match_tokens(k->disk, a->key, a->tokens, a->n, a->n, &id) : 0;
        (void)xtc_svr_reply(a->call, &held, sizeof(held));
        free(a);
    }
    return k->draining && mailbox_empty() ? XTC_SVR_STOP : XTC_SVR_CONTINUE;
}

/* A put: when it adds enough, the index makes room and names its file,
 * and the writer writes it. Without a writer (none started, or between
 * its incarnations) it is dropped before the index makes room, so it
 * evicts nothing, and the first such drop since a writer was last found
 * is logged (row 3-74). */
static void put_cast(KvStore *k, KvDiskCkpt *c, KvKey key) {
    keys_note(k, c->kv_key, key);
    const uint64_t bytes = (uint64_t)c->n_tokens * kv_disk_bytes_per_pos(&k->model);
    k->held_bytes += bytes;   /* taken: the server releases it from here */
    if (!worth_writing(k, c)) {   /* adds too little: not written, not a drop */
        server_release(k, bytes);
        ckpt_done(k, c);
        return;
    }
    if (writer_find(k) != 0) {
        if (!k->no_writer_warned)
            DLOG_WARN("[kv-disk] no checkpoint writer (" KVSTORE_WRITER
                      "): checkpoints are dropped");
        k->no_writer_warned = 1;
        atomic_fetch_add(&k->put_drops, 1);
        atomic_fetch_add(&k->drops[KV_DROP_WRITER], 1);
        server_release(k, bytes);
        ckpt_done(k, c);
        return;
    }
    KvPending *p = (KvPending *)calloc(1, sizeof(*p));
    int prep = p && k->disk ? kv_disk_put_prepare(k->disk, c, now_s(), &p->w) : -1;
    if (prep == 0) {
        p->c = c;
        p->seq = ++k->write_seq;
        p->next = k->pending;
        k->pending = p;
        atomic_fetch_add(&k->n_pending, 1);
        KvWriteMsg w = { 'W', p, xtc_self() };
        if (xtc_send(k->writer, &w, sizeof(w)) == XTC_OK) return;
        k->pending = p->next;   /* the writer is gone (its DOWN follows) or full */
        pending_end(k, p, 0, KV_DROP_WRITER);
        return;
    }
    free(p);
    if (prep > 0) {   /* a checkpoint on disk already holds it */
        server_release(k, bytes);
        ckpt_done(k, c);
        return;
    }
    atomic_fetch_add(&k->put_drops, 1);   /* it does not fit the budget */
    atomic_fetch_add(&k->drops[KV_DROP_WRITE], 1);
    server_release(k, bytes);
    ckpt_done(k, c);
}

/* The writer's word on the pending write numbered d->seq, sent by from
 * (the envelope's sender, which no payload can claim). The 'D' names its
 * write by number, not by address, so one that names no pending write
 * (stale after the writer's DOWN dropped it) is a no-op and never frees a
 * record the writer may still read; and one from any proc but the writer
 * the server monitors is ignored. */
static void done_cast(KvStore *k, const KvDoneMsg *d, xtc_pid_t from) {
    if (!xtc_pid_eq(from, k->writer) && !DAVROS_DST_BUG(DST_BUG_STRAY_DONE)) return;
    for (KvPending **l = &k->pending; *l; l = &(*l)->next)
        if ((*l)->seq == d->seq) {
            KvPending *p = *l;
            *l = p->next;
            pending_end(k, p, d->ok, KV_DROP_WRITE);
            return;
        }
}

static int on_cast(void *state, const void *msg, size_t sz, const xtc_msg_info_t *info) {
    KvStore *k = (KvStore *)state;
    const char kind = sz ? ((const char *)msg)[0] : 0;
    (void)xtc_mask_enter();
    if (sz == 1 && kind == 'S') {   /* a dead predecessor's write landed */
        if (k->disk) kv_disk_settle(k->disk, 1, now_s());
    } else if (sz == sizeof(KvPutMsg) && kind == 'P') {
        KvPutMsg m;
        memcpy(&m, msg, sizeof(m));
        put_cast(k, m.c, m.key);
    } else if (sz == sizeof(KvDoneMsg) && kind == 'D') {
        KvDoneMsg d;
        memcpy(&d, msg, sizeof(d));
        done_cast(k, &d, info->from);
    }
    if (k->disk) publish(k);
    events_publish(k);
    const int rc = pending_settled(k);
    (void)xtc_mask_leave();
    return rc;
}

static int on_call(void *state, const void *req, size_t sz, xtc_svr_call_t *call) {
    KvStore *k = (KvStore *)state;
    const char kind = sz ? ((const char *)req)[0] : 0;
    (void)xtc_mask_enter();
    if (kind == 'L' && sz == sizeof(KvLoadReq)) {
        KvLoadReq r;
        memcpy(&r, req, sizeof(r));
        XTC_INJECTION_POINT("davros.kvstore.load");   /* tests: a slow store */
        KvLoadRep rep = { r.have, 0, NULL };
        int id = -1, m = k->disk ? kv_disk_match_tokens(k->disk, r.key, r.tokens, r.n, r.max, &id) : 0;
        if (m > r.have && (!r.pays || r.pays(r.pays_ud, r.have, m)) &&
            kv_disk_load(k->disk, id, m, &rep.kv, now_s()) == 0)
            rep.m = m;
        /* After the load: a checkpoint it dropped (a bad checksum, a file gone)
         * is not held, so this request's own checkpoint replaces it. A write
         * still pending counts as held, as for the server's own check
         * (worth_writing), so the engine does not copy it again (row 3-72);
         * only rep.m comes from the disk alone. */
        rep.held = held_now(k, r.key, r.tokens, r.n);
        if (k->disk) publish(k);
        events_publish(k);   /* a scan or a corrupt file's removal changes the index too */
        (void)xtc_svr_reply(call, &rep, sizeof(rep));
    } else if (kind == 'C' && sz == sizeof(KvLoadReq)) {
        KvLoadReq r;
        memcpy(&r, req, sizeof(r));
        /* Answered once the writes before it are done (pending_settled):
         * the caller waits in its call, so r's tokens outlive the wait. */
        KvAsk *a = atomic_load(&k->n_pending) > 0 ? (KvAsk *)calloc(1, sizeof(*a)) : NULL;
        if (a && (a->call = xtc_svr_call_save(call)) != NULL) {
            a->key = r.key;
            a->tokens = r.tokens;
            a->n = r.n;
            a->next = k->asks;
            k->asks = a;
            (void)xtc_mask_leave();
            return XTC_SVR_NOREPLY;
        }
        free(a);
        int id = -1;
        int held = k->disk ? kv_disk_match_tokens(k->disk, r.key, r.tokens, r.n, r.n, &id) : 0;
        (void)xtc_svr_reply(call, &held, sizeof(held));
    } else {
        (void)xtc_svr_reply(call, NULL, 0);
    }
    const int rc = pending_settled(k);
    (void)xtc_mask_leave();
    return rc;
}

/* The app's drain: the engine writes its shutdown checkpoints as it
 * stops, so stay until the engine is gone (its DOWN), then stop. Without
 * an engine, stop at once. */
static int info_step(KvStore *k, const void *msg, size_t sz) {
    if (xtc_app_is_shutdown_msg(msg, sz)) {
        xtc_pid_t eng;
        if (k->reg && xtc_reg_get(k->reg, "engine", &eng) == XTC_OK &&
            xtc_monitor(eng, &k->engine_ref) == XTC_OK)
            return XTC_SVR_CONTINUE;
        /* The engine is gone: what it sent is already in the mailbox. */
        k->draining = 1;
        return pending_settled(k);
    }
    xtc_down_info_t di = XTC_DOWN_INFO_INIT;
    if (xtc_down_info(msg, sz, &di) != XTC_OK) return pending_settled(k);
    if (k->writer_ref && di.ref == k->writer_ref) {
        /* The writer died: its writes are lost (a temp file it left is
         * removed at the next scan); a new one takes the next put. */
        DLOG_WARN("[kv-disk] the checkpoint writer exited ({}): {} writes dropped", di.reason,
                  atomic_load(&k->n_pending));
        k->writer = XTC_PID_NONE;
        k->writer_ref = 0;
        while (k->pending && !DAVROS_DST_BUG(DST_BUG_DOWN_KEEPS)) {
            KvPending *p = k->pending;
            k->pending = p->next;
            pending_end(k, p, 0, KV_DROP_WRITER);
        }
        return pending_settled(k);
    }
    if (k->engine_ref && di.ref == k->engine_ref) {
        k->engine_ref = 0;   /* what the engine sent before it went is ahead of its DOWN */
        k->draining = 1;
    }
    return pending_settled(k);
}

/* Masked as on_cast is: pending_settled can rescan the directory. */
static int on_info(void *state, const void *msg, size_t sz) {
    (void)xtc_mask_enter();
    const int rc = info_step((KvStore *)state, msg, sz);
    (void)xtc_mask_leave();
    return rc;
}

static const xtc_svr_callbacks_t g_cb = {
    .size = sizeof(xtc_svr_callbacks_t),
    .init = on_init,
    .handle_call = on_call,
    .handle_cast_info = on_cast,
    .handle_info = on_info,
    .terminate = on_terminate,
};

int kvstore_init(KvStore *k, const char *dir, uint64_t budget_bytes, const KvDiskModel *m,
                 int min_tokens) {
    memset(k, 0, sizeof(*k));
    if (dir && *dir) snprintf(k->dir, sizeof(k->dir), "%s", dir);
    k->budget = budget_bytes;
    if (m) k->model = *m;
    k->min_tokens = min_tokens > 0 ? min_tokens : 1;
    k->inflight_cap = KVSTORE_INFLIGHT_CAP;
    k->stage_idle_ns = KVSTORE_STAGE_IDLE_S * 1000000000LL;
    k->read_cap = KVSTORE_READ_CAP;
    if (kvstore_enabled(k) && xtc_amutex_create(&k->stage_mu) != XTC_OK) k->stage_mu = NULL;
    k->child.size = sizeof(k->child);
    k->child.cb = &g_cb;
    k->child.state = k;
    return 0;
}

int kvstore_enabled(const KvStore *k) { return k && k->dir[0] && k->budget > 0; }

int kvstore_unwritten(const KvStore *k, int *busy) {
    /* A put's bytes are in flight from before its cast until its write is
     * finished, so they are read first. */
    const int put = atomic_load(&k->inflight) != 0;
    const int n = atomic_load(&k->n_pending);
    if (busy) *busy = put || n > 0;
    return n;
}

void kvstore_warn_unwritten(int n, const char *dir) {
    if (n > 0)
        DLOG_WARN("[kv-disk] checkpoints waiting for the disk and not written before the stop: "
                  "{} (in {}); their conversations' caches will be recomputed", n, dir);
}

void kvstore_prepare(KvStore *k, xtc_reg_t *reg) { k->reg = reg; }

const char *const kvstore_drop_cause[KV_DROP_N] = { "cap", "write", "writer", "server", "busy" };

int kvstore_child_specs(KvStore *k, xtc_exec_class_t cls, xtc_child_spec_t out[2]) {
    const xtc_child_spec_t init = XTC_CHILD_SPEC_INIT;
    out[0] = init;
    out[0].name = out[0].reg_name = "kvstore";
    out[0].fn = xtc_svr_child_main;
    out[0].arg = &k->child;
    out[0].policy = XTC_RESTART_TRANSIENT;
    out[0].sched_class = cls;
    out[1] = out[0];
    out[1].name = out[1].reg_name = KVSTORE_WRITER;
    out[1].fn = kvstore_writer_main;
    out[1].arg = k;
    return 2;
}

static int server(KvStore *k, xtc_pid_t *pid) {
    return kvstore_enabled(k) && k->reg && xtc_reg_get(k->reg, "kvstore", pid) == XTC_OK;
}

/* Adds bytes to *used when the sum stays within cap, or when nothing was
 * used before (one is always taken). Returns 0, or -1 with *used as it was. */
static int cap_take(atomic_llong *used, uint64_t cap, uint64_t bytes) {
    long long before = atomic_fetch_add(used, (long long)bytes);
    if (before <= 0 || (uint64_t)before + bytes <= cap) return 0;
    atomic_fetch_sub(used, (long long)bytes);
    return -1;
}

int kvstore_reserve(KvStore *k, uint64_t bytes) {
    if (cap_take(&k->inflight, k->inflight_cap, bytes) == 0) return 0;
    atomic_fetch_add(&k->put_drops, 1);
    atomic_fetch_add(&k->drops[KV_DROP_CAP], 1);
    return -1;
}

void kvstore_release(KvStore *k, uint64_t bytes) { atomic_fetch_sub(&k->inflight, (long long)bytes); }

int kvstore_read_reserve(KvStore *k, uint64_t bytes) {
    return cap_take(&k->reading, k->read_cap, bytes);
}

void kvstore_read_release(KvStore *k, uint64_t bytes) {
    atomic_fetch_sub(&k->reading, (long long)bytes);
}

uint64_t kvstore_read_bytes(const KvStore *k, int max) {
    /* kv_disk_load reads whole chunks, up to the one holding position max. */
    const uint64_t pos = (uint64_t)(max + KV_DISK_CHUNK - 1) / KV_DISK_CHUNK * KV_DISK_CHUNK;
    return max > 0 ? pos * kv_disk_bytes_per_pos(&k->model) : 0;
}

/* A 'P' that no server callback saw (row 3-83): the server died with it
 * queued, or in hand before dispatch, or its loop was finalized. Its
 * checkpoint is the store's again: the bytes put_ckpt reserved go back to
 * inflight and it is freed, and it counts as a drop for a gone server.
 * libxtc calls this exactly once per such cast, on whatever thread frees
 * it, with no libxtc lock held, and it must not block (xtc_svr(3)), so the
 * payload is freed rather than kept (ckpt_done's stage lock can park). */
static void put_lost(void *msg, void *ud) {
    KvStore *k = (KvStore *)ud;
    KvPutMsg m;
    memcpy(&m, msg, sizeof(m));
    xtc_free(msg);
    kvstore_release(k, (uint64_t)m.c->n_tokens * kv_disk_bytes_per_pos(&k->model));
    ckpt_free(m.c);
    atomic_fetch_add(&k->put_drops, 1);
    atomic_fetch_add(&k->drops[KV_DROP_SERVER], 1);
}

/* Hands checkpoint c, whose bytes are reserved, to the server pid, which
 * owns it from here (writes it, frees it, releases the bytes), or, if the
 * server dies before it sees the cast, put_lost does. Returns 0, or -1
 * when it was not taken (c freed, bytes released). */
static int put_ckpt(KvStore *k, xtc_pid_t pid, KvDiskCkpt *c, KvKey key, uint64_t bytes) {
    KvPutMsg *m = (KvPutMsg *)xtc_malloc(sizeof(*m));
    int rc = XTC_E_NOMEM;
    if (m) {
        const KvPutMsg v = { 'P', c, key };
        *m = v;
        rc = DAVROS_DST_BUG(DST_BUG_NO_CAST_DTOR)
                 ? xtc_svr_cast(pid, m, sizeof(*m))
                 : xtc_svr_cast_dtor(pid, m, sizeof(*m), put_lost, k);
        if (DAVROS_DST_BUG(DST_BUG_NO_CAST_DTOR) && rc == XTC_OK) xtc_free(m);
        if (rc != XTC_OK) xtc_free(m);
    }
    if (rc != XTC_OK) {
        kvstore_release(k, bytes);
        ckpt_done(k, c);
        atomic_fetch_add(&k->put_drops, 1);
        atomic_fetch_add(&k->drops[rc == XTC_E_AGAIN ? KV_DROP_BUSY : KV_DROP_SERVER], 1);
        return -1;
    }
    return 0;
}

int kvstore_key(KvKey k, uint64_t *out) {
    *out = 0;
    if (k.steer) return -1;
    if (!k.lora && !k.salt && !k.dev) return 0;   /* the base model, unsalted, the CPU's: key 0 */
    uint64_t h = 0xcbf29ce484222325ULL;
    h = (h ^ k.lora) * 0x100000001b3ULL;
    h = (h ^ k.salt) * 0x100000001b3ULL;
    if (k.dev) h = (h ^ k.dev) * 0x100000001b3ULL;   /* absent: a CPU key keeps its old value */
    h ^= h >> 29;
    *out = h ? h : 1;
    return 0;
}

/* The longest prefix of tokens a checkpoint under key holds, asked of the
 * server pid. The call queues behind every put cast before it, so it
 * returns only once those are written and their bytes released: the caller
 * parks until then (a proc, never the device thread). No timeout: a live
 * server always replies, a full caller mailbox included (libxtc a3d44713,
 * report 41), and a dead one ends the call with its DOWN (row 3-80). */
static int held_prefix(xtc_pid_t pid, uint64_t key, const int *tokens, int n) {
    KvLoadReq r = { 'C', key, tokens, n, 0, n, NULL, NULL };
    void *rep = NULL;
    size_t sz = 0;
    int held = 0;
    if (xtc_svr_call(pid, &r, sizeof(r), &rep, &sz, -1) == XTC_OK && rep && sz == sizeof(int))
        memcpy(&held, rep, sizeof(held));
    xtc_free(rep);
    return held;
}

int kvstore_put_begin(KvStore *k, KvKey key, const int *tokens, int n, int reason,
                      KvDiskCkpt **out) {
    xtc_pid_t pid;
    uint64_t dk;
    *out = NULL;
    if (!tokens || !kvstore_enabled(k) || n < k->min_tokens || kvstore_key(key, &dk) != 0 ||
        !server(k, &pid))
        return -1;
    /* The shutdown pass (KV_DISK_SHUTDOWN, on the engine proc as it drains)
     * puts every cached conversation in a row, faster than the server can
     * take them, and may wait: it asks first, which both skips the copy of
     * a chain already on disk and waits until the puts before it are
     * written, so the pass never fills inflight_cap (review w8-batch2-3 F2). */
    if (reason == KV_DISK_SHUTDOWN && !kvstore_worth(k, n, held_prefix(pid, dk, tokens, n), reason))
        return 0;
    /* The server decides whether it adds enough to write (worth_writing),
     * so this thread never waits for it. A burst of cold prompts would
     * otherwise hold a heap copy of each one's KV until the disk catches up. */
    const uint64_t bytes = (uint64_t)n * kv_disk_bytes_per_pos(&k->model);
    if (kvstore_reserve(k, bytes) != 0) return -1;
    KvDiskCkpt *c = (KvDiskCkpt *)calloc(1, sizeof(*c));
    if (!c) { kvstore_release(k, bytes); return -1; }
    c->n_tokens = n;
    c->reason = reason;
    c->kv_key = dk;
    c->tokens = (int *)malloc((size_t)n * sizeof(int));
    c->kv = stage_take(k, bytes, &c->kv_bytes);
    if (!c->tokens || !c->kv) { ckpt_done(k, c); kvstore_release(k, bytes); return -1; }
    memcpy(c->tokens, tokens, (size_t)n * sizeof(int));
    *out = c;
    return 0;
}

void kvstore_put_gather(KvStore *k, KvDiskCkpt *c, const RunState *s, int from, int to) {
    const size_t bpp = kv_disk_bytes_per_pos(&k->model);
    kv_disk_gather(&k->model, s, from, to, (float *)((char *)c->kv + (size_t)from * bpp));
}

int kvstore_put_end(KvStore *k, KvDiskCkpt *c, KvKey key) {
    xtc_pid_t pid;
    if (!server(k, &pid)) {
        kvstore_put_abort(k, c);
        return -1;
    }
    return put_ckpt(k, pid, c, key, (uint64_t)c->n_tokens * kv_disk_bytes_per_pos(&k->model));
}

void kvstore_put_abort(KvStore *k, KvDiskCkpt *c) {
    if (!DAVROS_DST_BUG(DST_BUG_ABORT_LEAKS))
        kvstore_release(k, (uint64_t)c->n_tokens * kv_disk_bytes_per_pos(&k->model));
    ckpt_done(k, c);
}

int kvstore_put_state(KvStore *k, KvKey key, const RunState *s, const int *tokens, int n,
                      int reason) {
    if (!s || !s->key_cache || s->kv_type != KV_TYPE_F32 || k->model.kv_type != KV_DISK_F32)
        return -1;
    KvDiskCkpt *c;
    if (kvstore_put_begin(k, key, tokens, n, reason, &c) != 0) return -1;
    if (!c) return 0;
    kv_disk_gather(&k->model, s, 0, n, c->kv);
    return kvstore_put_end(k, c, key);
}

void kvstore_fetch(KvStore *k, KvFetch *f) {
    xtc_pid_t pid;
    uint64_t dk;
    f->kv = NULL;
    f->m = f->have;
    f->held = -1;
    if (!f->tokens || f->n < 2 || kvstore_key(f->key, &dk) != 0 || !server(k, &pid)) return;
    KvLoadReq r = { 'L', dk, f->tokens, f->n, f->have, f->max, f->pays, f->pays_ud };
    void *rep = NULL;
    size_t sz = 0;
    if (xtc_svr_call(pid, &r, sizeof(r), &rep, &sz, -1) == XTC_OK && rep && sz == sizeof(KvLoadRep)) {
        KvLoadRep l;
        memcpy(&l, rep, sizeof(l));
        f->held = l.held;
        if (l.kv && l.m > f->have) {
            f->kv = l.kv;
            f->m = l.m;
        } else {
            free(l.kv);
        }
    }
    xtc_free(rep);
}

void kvstore_place(KvStore *k, RunState *s, const float *kv, int have, int m) {
    /* Positions below have already hold these tokens' KV (and may be
     * blocks other sequences share): only the rest is copied. */
    const size_t per = kv_disk_bytes_per_pos(&k->model) / sizeof(float);
    kv_disk_scatter(&k->model, s, have, m, kv + (size_t)have * per);
    kvstore_note_load(k, m);
}

void kvstore_note_load(KvStore *k, int m) {
    atomic_fetch_add(&k->loads, 1);
    atomic_fetch_add(&k->load_tokens, m);
}

int kvstore_load(KvStore *k, KvKey key, RunState *s, const int *tokens, int n, int have, int max) {
    if (!s || !s->key_cache || k->model.kv_type != KV_DISK_F32 || n <= have + 1) return have;
    KvFetch f = { key, tokens, n, have, max, NULL, have, -1, NULL, NULL };
    kvstore_fetch(k, &f);
    if (f.kv) kvstore_place(k, s, f.kv, have, f.m);
    free(f.kv);
    return f.m;
}

int kvstore_events(KvStore *k, int block_size, KvPoolEventFn fn, void (*commit)(void *ud),
                   void *ud) {
    if (!kvstore_enabled(k) || !fn || !commit) return 0;
    k->events = kv_records_new(KVSTORE_EVENT_FILES, block_size);
    k->keys = (KvStoreKeys *)calloc(1, sizeof(KvStoreKeys));
    if (!k->events || !k->keys) {
        kv_records_free(k->events);
        free(k->keys);
        k->events = NULL;
        k->keys = NULL;
        return -1;
    }
    kv_records_no_clear(k->events);
    k->event_fn = fn;
    k->event_commit = commit;
    k->event_ud = ud;
    k->events_gen = 0;
    return 0;
}

void kvstore_fini(KvStore *k) {
    if (!k) return;
    /* The index is still open only when the server was ended without its
     * terminate, as the app's forced stop ends it: the writes it was still
     * waiting for went with it. */
    kvstore_warn_unwritten(kv_disk_unwritten(k->disk), k->dir);
    kv_disk_close(k->disk);
    k->disk = NULL;
    kv_records_free(k->events);
    k->events = NULL;
    free(k->keys);
    k->keys = NULL;
    for (int i = 0; i < KVSTORE_STAGE_MAX; i++) free(k->stage[i]);
    memset(k->stage, 0, sizeof(k->stage));
    k->stage_bytes = 0;
    if (k->stage_mu) xtc_amutex_destroy(k->stage_mu);
    k->stage_mu = NULL;
}
