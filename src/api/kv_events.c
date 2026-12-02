/*
 * api/kv_events.c — see api/kv_events.h.
 *
 * Three pieces under one mutex: the batch each engine is filling (between
 * kv_events_add and kv_events_commit), a ring of the newest committed
 * batches as SSE text, and per engine an open-addressing set of the block
 * hashes it holds (the snapshot), updated from the same events.
 */
#include "api/kv_events.h"
#include "api/json_write.h"

#include <xtc.h>
#include <xtc_proc.h>

#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* A block an engine holds: hash 0 is an empty slot, 1 a removed one (a
 * kv_pool_hash of exactly 0 or 1 is not tracked; 2^-63 per block). */
typedef struct { uint64_t hash, parent, lora; } Held;

typedef struct {
    Held    *t;
    size_t   cap, n, dead;
    JsonBuf  batch;       /* the "events" array being filled, without its brackets */
    const char *medium;   /* kv_events_set_medium's, "CPU" by default */
    int      n_batch;
    long long lost;       /* the pool's events_lost at the last commit */
} Engine;

typedef struct { long long seq; char *sse; size_t len; } Kept;

struct KvEvents {
    pthread_mutex_t mu;
    int        n_engines, block_size;
    Engine    *eng;              /* [n_engines + 1]: the last is KV_EVENTS_STORAGE */
    Kept       ring[KV_EVENTS_KEEP];
    int        head, n;          /* ring: oldest at head */
    size_t     kept_bytes;       /* sum of the ring's len */
    long long  base, seq;        /* the sequence before the first batch; the newest */
};

/* The hub mutex is shared by the engine proc and request procs. A fault
 * contained in a proc does not release a lock it held (xtc_proc.h), and a
 * mutex left locked would block the engine's loop thread for good; inside
 * a critical section libxtc's fault guard aborts the process instead, so
 * the server fails loudly rather than hangs. */
static void hub_lock(KvEvents *h) {
    xtc_proc_critical_enter();
    pthread_mutex_lock(&h->mu);
}

static void hub_unlock(KvEvents *h) {
    pthread_mutex_unlock(&h->mu);
    xtc_proc_critical_leave();
}

static size_t slot_of(uint64_t h, size_t cap) { return (size_t)(h ^ (h >> 29)) & (cap - 1); }

/* Rebuilds the table, dropping the removed slots, at a size taken from
 * the live count: at least four slots per block held, 1024 at least. So
 * under churn (blocks stored and evicted while the count held stays put)
 * the table stays proportional to the blocks held, not to the removals
 * ever seen, and so does the snapshot's walk under the mutex the engine
 * takes. */
static int held_rehash(Engine *e) {
    size_t cap = 1024;
    while (cap < 4 * (e->n + 1)) cap *= 2;
    Held *t = (Held *)calloc(cap, sizeof(Held));
    if (!t) return -1;
    for (size_t i = 0; i < e->cap; i++) {
        if (e->t[i].hash < 2) continue;
        size_t j = slot_of(e->t[i].hash, cap);
        while (t[j].hash) j = (j + 1) & (cap - 1);
        t[j] = e->t[i];
    }
    free(e->t);
    e->t = t;
    e->cap = cap;
    e->dead = 0;
    return 0;
}

/* Stores h (or updates it). The probe runs to the first empty slot, so a
 * hash already held past a removed slot is found and not entered twice;
 * the first removed slot on the way is reused only when h is absent. */
static void held_put(Engine *e, uint64_t h, uint64_t parent, uint64_t lora) {
    if (h < 2) return;
    if ((e->n + e->dead + 1) * 2 > e->cap && held_rehash(e) != 0) return;
    size_t j = slot_of(h, e->cap), reuse = e->cap;
    for (; e->t[j].hash && e->t[j].hash != h; j = (j + 1) & (e->cap - 1))
        if (e->t[j].hash == 1 && reuse == e->cap) reuse = j;
    if (e->t[j].hash != h) {
        e->n++;
        if (reuse != e->cap) {
            j = reuse;
            e->dead--;
        }
    }
    e->t[j] = (Held){ h, parent, lora };
}

static void held_del(Engine *e, uint64_t h) {
    if (h < 2 || !e->cap) return;
    for (size_t j = slot_of(h, e->cap); e->t[j].hash; j = (j + 1) & (e->cap - 1)) {
        if (e->t[j].hash != h) continue;
        e->t[j].hash = 1;
        e->n--;
        e->dead++;
        return;
    }
}

static void held_clear(Engine *e) {
    if (e->t) memset(e->t, 0, e->cap * sizeof(Held));
    e->n = e->dead = 0;
}

KvEvents *kv_events_new(int n_engines, int block_size, long long seq_base) {
    KvEvents *h = (KvEvents *)calloc(1, sizeof(*h));
    if (!h) return NULL;
    h->n_engines = n_engines > 0 ? n_engines : 1;
    h->eng = (Engine *)calloc((size_t)h->n_engines + 1, sizeof(Engine));
    if (!h->eng) { free(h); return NULL; }
    h->block_size = block_size;
    h->base = h->seq = seq_base > 0 ? seq_base : 0;
    for (int k = 0; k <= h->n_engines; k++) {
        jb_init(&h->eng[k].batch);
        h->eng[k].medium = k < h->n_engines ? "CPU" : "STORAGE";
    }
    pthread_mutex_init(&h->mu, NULL);
    return h;
}

/* engine's slot in h->eng (KV_EVENTS_STORAGE: the last), -1 for none. */
static int eng_index(const KvEvents *h, int engine) {
    if (engine == KV_EVENTS_STORAGE) return h->n_engines;
    return engine >= 0 && engine < h->n_engines ? engine : -1;
}

void kv_events_free(KvEvents *h) {
    if (!h) return;
    for (int k = 0; k <= h->n_engines; k++) {
        free(h->eng[k].t);
        jb_free(&h->eng[k].batch);
    }
    for (int i = 0; i < h->n; i++) free(h->ring[(h->head + i) % KV_EVENTS_KEEP].sse);
    pthread_mutex_destroy(&h->mu);
    free(h->eng);
    free(h);
}

void kv_events_set_medium(KvEvents *h, int engine, const char *medium) {
    if (!h || engine < 0 || engine >= h->n_engines || !medium) return;
    hub_lock(h);
    h->eng[engine].medium = medium;
    hub_unlock(h);
}

static void jb_u64(JsonBuf *jb, uint64_t v) {
    char t[24];
    snprintf(t, sizeof(t), "%llu", (unsigned long long)v);
    jb_raw(jb, t);
}

void kv_events_add(KvEvents *h, int engine, const KvPoolEvent *e, const int *tokens) {
    const int x = h ? eng_index(h, engine) : -1;
    if (x < 0) return;
    hub_lock(h);
    Engine *g = &h->eng[x];
    JsonBuf *jb = &g->batch;
    if (g->n_batch++) jb_raw(jb, ",");
    if (e->kind == KV_EVENT_STORED) {
        jb_raw(jb, "{\"type\":\"BlockStored\",\"block_hashes\":["); jb_u64(jb, e->hash);
        jb_raw(jb, "],\"parent_block_hash\":");
        if (e->parent_hash) jb_u64(jb, e->parent_hash); else jb_raw(jb, "null");
        jb_raw(jb, ",\"token_ids\":[");
        for (int i = 0; tokens && i < h->block_size; i++) {
            if (i) jb_raw(jb, ",");
            jb_int(jb, tokens[i]);
        }
        jb_raw(jb, "],\"block_size\":"); jb_int(jb, h->block_size);
        jb_raw(jb, ",\"lora_id\":");
        if (e->key.lora) jb_u64(jb, e->key.lora); else jb_raw(jb, "null");
        jb_raw(jb, ",\"medium\":"); jb_str(jb, g->medium);
        jb_raw(jb, ",\"lora_name\":null,\"session_id\":");
        jb_str(jb, e->session[0] ? e->session : NULL);
        jb_raw(jb, "}");
        held_put(g, e->hash, e->parent_hash, e->key.lora);
    } else if (e->kind == KV_EVENT_REMOVED) {
        jb_raw(jb, "{\"type\":\"BlockRemoved\",\"block_hashes\":["); jb_u64(jb, e->hash);
        jb_raw(jb, "],\"medium\":"); jb_str(jb, g->medium); jb_raw(jb, "}");
        held_del(g, e->hash);
    } else {
        jb_raw(jb, "{\"type\":\"AllBlocksCleared\"}");
        held_clear(g);
    }
    hub_unlock(h);
}

void kv_events_commit(KvEvents *h, int engine, long long lost) {
    const int x = h ? eng_index(h, engine) : -1;
    if (x < 0) return;
    hub_lock(h);
    Engine *g = &h->eng[x];
    int dropped = lost > g->lost;
    g->lost = lost;
    if (g->n_batch == 0 && !dropped) { hub_unlock(h); return; }
    char *events = jb_finish(&g->batch);
    jb_init(&g->batch);
    long long seq = ++h->seq;
    g->n_batch = 0;
    JsonBuf jb;
    jb_init(&jb);
    char head[64];
    snprintf(head, sizeof(head), "id: %lld\ndata: ", seq);
    jb_raw(&jb, head);
    jb_raw(&jb, "{\"seq\":"); jb_int(&jb, seq);
    /* Seconds with microseconds, as vLLM's time.time(): jb_num's %.6g
     * would round a Unix time to 10,000 s. */
    char ts[32];
    snprintf(ts, sizeof(ts), "%.6f", (double)xtc_clock_real() / 1e9);
    jb_raw(&jb, ",\"ts\":"); jb_raw(&jb, ts);
    jb_raw(&jb, ",\"data_parallel_rank\":"); jb_int(&jb, x < h->n_engines ? x : 0);
    /* The pool's own ring wrapped before the engine drained it: the
     * events in between are gone, and a router must re-read the snapshot. */
    if (dropped) jb_raw(&jb, ",\"lost\":true");
    jb_raw(&jb, ",\"events\":["); jb_raw(&jb, events ? events : "");
    jb_raw(&jb, "]}\n\n");
    free(events);
    char *sse = jb_finish(&jb);
    if (sse) {
        /* Kept: the newest KV_EVENTS_KEEP batches, fewer when their text
         * passes KV_EVENTS_KEEP_BYTES (big batches: long prompts, a large
         * --max-batched-tokens); a subscriber behind them gets the gap. */
        size_t len = strlen(sse);
        while (h->n > 0 && (h->n == KV_EVENTS_KEEP || h->kept_bytes + len > KV_EVENTS_KEEP_BYTES)) {
            h->kept_bytes -= h->ring[h->head].len;
            free(h->ring[h->head].sse);
            h->head = (h->head + 1) % KV_EVENTS_KEEP;
            h->n--;
        }
        h->ring[(h->head + h->n) % KV_EVENTS_KEEP] = (Kept){ seq, sse, len };
        h->n++;
        h->kept_bytes += len;
    }
    hub_unlock(h);
}

long long kv_events_seq(KvEvents *h) {
    if (!h) return 0;
    hub_lock(h);
    long long s = h->seq;
    hub_unlock(h);
    return s;
}

char *kv_events_since(KvEvents *h, long long since, size_t max_bytes, long long *next) {
    *next = since;
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "");
    hub_lock(h);
    if (since == 0) since = h->base;   /* from this process's first batch */
    long long oldest = h->n ? h->ring[h->head].seq : h->seq + 1;
    size_t gap_len = 0;
    /* Behind the kept ring, or a sequence this process never had: one from
     * an earlier process (below base) or ahead of the stream. */
    if (since > h->seq || (since < h->seq && since + 1 < oldest)) {
        /* The gap moves the subscriber up to the ring, so the next call
         * resumes there even when no batch fits after it in this one; its
         * bytes do not count against max_bytes, so one batch always does. */
        char gap[160];
        snprintf(gap, sizeof(gap), "event: gap\ndata: {\"since\":%lld,\"oldest\":%lld}\n\n",
                 since, oldest);
        jb_raw(&jb, gap);
        gap_len = jb.len;
        *next = since = oldest - 1;
    }
    for (int i = 0; i < h->n; i++) {
        const Kept *k = &h->ring[(h->head + i) % KV_EVENTS_KEEP];
        if (k->seq <= since) continue;
        if (max_bytes && jb.len > gap_len && jb.len - gap_len + k->len > max_bytes) break;
        jb_raw(&jb, k->sse);
        *next = k->seq;
    }
    hub_unlock(h);
    return jb_finish(&jb);
}

typedef struct { Engine *g; } Resync;

static void resync_block(void *ud, uint64_t hash, uint64_t parent_hash, KvKey key) {
    held_put(((Resync *)ud)->g, hash, parent_hash, key.lora);
}

void kv_events_resync(KvEvents *h, int engine, long long lost,
                      int (*each)(void *src, KvPoolBlockFn fn, void *ud), void *src) {
    if (!h || engine < 0 || engine >= h->n_engines || !each) return;
    hub_lock(h);
    Engine *g = &h->eng[engine];
    if (lost <= g->lost) { hub_unlock(h); return; }
    held_clear(g);
    Resync r = { g };
    (void)each(src, resync_block, &r);
    hub_unlock(h);
}

size_t kv_events_table_slots(KvEvents *h, int engine) {
    if (!h || engine < 0 || engine >= h->n_engines) return 0;
    hub_lock(h);
    size_t n = h->eng[engine].cap;
    hub_unlock(h);
    return n;
}

/* An engine's held blocks as [[hash, parent | null, lora | null], ...]. */
static void held_json(JsonBuf *jb, const Engine *g) {
    jb_raw(jb, "[");
    int any = 0;
    for (size_t i = 0; i < g->cap; i++) {
        const Held *b = &g->t[i];
        if (b->hash < 2) continue;
        if (any++) jb_raw(jb, ",");
        jb_raw(jb, "["); jb_u64(jb, b->hash); jb_raw(jb, ",");
        if (b->parent) jb_u64(jb, b->parent); else jb_raw(jb, "null");
        jb_raw(jb, ",");
        if (b->lora) jb_u64(jb, b->lora); else jb_raw(jb, "null");
        jb_raw(jb, "]");
    }
    jb_raw(jb, "]");
}

char *kv_events_snapshot(KvEvents *h) {
    JsonBuf jb;
    jb_init(&jb);
    hub_lock(h);
    jb_raw(&jb, "{\"seq\":"); jb_int(&jb, h->seq);
    jb_raw(&jb, ",\"block_size\":"); jb_int(&jb, h->block_size);
    jb_raw(&jb, ",\"engines\":[");
    for (int k = 0; k < h->n_engines; k++) {
        if (k) jb_raw(&jb, ",");
        jb_raw(&jb, "{\"engine\":"); jb_int(&jb, k);
        jb_raw(&jb, ",\"blocks\":");
        held_json(&jb, &h->eng[k]);
        jb_raw(&jb, "}");
    }
    jb_raw(&jb, "],\"storage\":");
    held_json(&jb, &h->eng[h->n_engines]);
    jb_raw(&jb, "}");
    hub_unlock(h);
    return jb_finish(&jb);
}
