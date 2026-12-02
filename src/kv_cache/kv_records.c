/*
 * kv_cache/kv_records.c — see kv_cache/kv_records.h.
 */
#include "kv_cache/kv_records.h"

#include <stdlib.h>
#include <string.h>

/* One published block of a slot's chain. */
typedef struct {
    uint64_t hash, parent;
    KvKey    key;
} RecBlock;

typedef struct {
    RecBlock *b;
    int       n, cap;
} RecChain;

/* Holders per hash: open addressing, hash 0 empty (a kv_pool_hash of 0 is
 * never published, as in api/kv_events.c), count 0 a removed slot. */
typedef struct {
    uint64_t hash;
    int      count;
} Holders;

struct KvRecords {
    int       n_records, block_size;
    RecChain *chain;
    Holders  *h;
    size_t    h_cap, h_used;   /* slots with a hash, live or removed */
    int       no_clear;        /* kv_records_no_clear: emptied slots remove their blocks */
};

KvRecords *kv_records_new(int n_records, int block_size) {
    if (n_records < 1 || block_size < 1) return NULL;
    KvRecords *r = (KvRecords *)calloc(1, sizeof(*r));
    if (!r) return NULL;
    r->n_records = n_records;
    r->block_size = block_size;
    r->chain = (RecChain *)calloc((size_t)n_records, sizeof(RecChain));
    r->h_cap = 1024;
    r->h = (Holders *)calloc(r->h_cap, sizeof(Holders));
    if (!r->chain || !r->h) { kv_records_free(r); return NULL; }
    return r;
}

void kv_records_free(KvRecords *r) {
    if (!r) return;
    for (int i = 0; r->chain && i < r->n_records; i++) free(r->chain[i].b);
    free(r->chain);
    free(r->h);
    free(r);
}

static size_t h_slot(uint64_t hash, size_t cap) {
    return (size_t)(hash ^ (hash >> 31)) & (cap - 1);
}

/* The holder count's slot for hash: its own, or the empty one ending its
 * probe. */
static Holders *h_find(Holders *t, size_t cap, uint64_t hash) {
    size_t j = h_slot(hash, cap);
    while (t[j].hash && t[j].hash != hash) j = (j + 1) & (cap - 1);
    return &t[j];
}

/* Room for one more hash: rebuilds the table, without the removed slots,
 * at four slots per live hash or more. Returns 0, or -1 out of memory. */
static int h_room(KvRecords *r) {
    if ((r->h_used + 1) * 2 <= r->h_cap) return 0;
    size_t live = 0;
    for (size_t j = 0; j < r->h_cap; j++) live += r->h[j].count > 0;
    size_t cap = 1024;
    while (cap < 4 * (live + 1)) cap *= 2;
    Holders *t = (Holders *)calloc(cap, sizeof(Holders));
    if (!t) return -1;
    for (size_t j = 0; j < r->h_cap; j++)
        if (r->h[j].count > 0) *h_find(t, cap, r->h[j].hash) = r->h[j];
    free(r->h);
    r->h = t;
    r->h_cap = cap;
    r->h_used = live;
    return 0;
}

/* One more holder of hash; 1 when it is the first. */
static int h_add(KvRecords *r, uint64_t hash) {
    Holders *s = h_find(r->h, r->h_cap, hash);
    if (!s->hash) { s->hash = hash; r->h_used++; }
    return s->count++ == 0;
}

/* One holder fewer; 1 when it was the last. */
static int h_drop(KvRecords *r, uint64_t hash) {
    Holders *s = h_find(r->h, r->h_cap, hash);
    return s->hash && s->count > 0 && --s->count == 0;
}

static void emit(KvPoolEventFn fn, void *ud, int kind, const RecBlock *b, const int *tokens) {
    KvPoolEvent e;
    memset(&e, 0, sizeof(e));
    e.kind = kind;
    e.hash = b->hash;
    e.parent_hash = b->parent;
    e.key = b->key;
    e.first_token = -1;
    fn(ud, &e, tokens);
}

/* rec's full blocks of tokens[0..n) under key into a heap array; *nb
 * blocks. NULL out of memory. */
static RecBlock *chain_of(const KvRecords *r, const int *tokens, int n, KvKey key, int *nb) {
    const int bs = r->block_size;
    *nb = n > 0 ? n / bs : 0;
    RecBlock *nw = (RecBlock *)malloc((size_t)(*nb > 0 ? *nb : 1) * sizeof(RecBlock));
    if (!nw) return NULL;
    uint64_t parent = 0;
    for (int k = 0; k < *nb; k++) {
        nw[k] = (RecBlock){ kv_pool_hash(parent, tokens + (size_t)k * bs, bs, key), parent, key };
        parent = nw[k].hash;
    }
    return nw;
}

/* The blocks of new chains nw[k] (nb[k] long, tokens tok[k]) for slots
 * first + k: step 1 counts every new block a slot did not publish (storing
 * the ones nobody held), step 2 drops every old block a slot no longer
 * holds (removing the ones nobody holds now), so a block that only moves
 * between slots publishes nothing. Then each slot's view is its new chain. */
static int apply(KvRecords *r, int first, int count, RecBlock **nw, const int *nb,
                 const int *const *tok, KvPoolEventFn fn, void *ud) {
    int *same = (int *)malloc((size_t)count * sizeof(int));
    if (!same) return -1;
    for (int k = 0; k < count; k++) {
        RecChain *c = &r->chain[first + k];
        int m = 0;
        while (m < nb[k] && m < c->n && c->b[m].hash == nw[k][m].hash) m++;
        same[k] = m;
        if (nb[k] > c->cap) {
            RecBlock *g = (RecBlock *)realloc(c->b, (size_t)nb[k] * sizeof(RecBlock));
            if (!g) { free(same); return -1; }
            c->b = g;
            c->cap = nb[k];
        }
    }
    int events = 0;
    for (int k = 0; k < count; k++)
        for (int j = same[k]; j < nb[k]; j++) {
            if (h_room(r) != 0) { free(same); return -1; }
            if (h_add(r, nw[k][j].hash)) {
                emit(fn, ud, KV_EVENT_STORED, &nw[k][j], tok[k] + (size_t)j * r->block_size);
                events++;
            }
        }
    for (int k = 0; k < count; k++) {
        RecChain *c = &r->chain[first + k];
        for (int j = c->n - 1; j >= same[k]; j--)
            if (h_drop(r, c->b[j].hash)) {
                emit(fn, ud, KV_EVENT_REMOVED, &c->b[j], NULL);
                events++;
            }
        memcpy(c->b + same[k], nw[k] + same[k], (size_t)(nb[k] - same[k]) * sizeof(RecBlock));
        c->n = nb[k];
    }
    free(same);
    return events;
}

/* 1 when, after slots [first, first + count) take new chains of nb[k]
 * blocks, no slot holds a block while one did before. */
static int empties_all(const KvRecords *r, int first, int count, const int *nb) {
    int held = 0;
    for (int i = 0; i < r->n_records; i++) {
        if (i >= first && i < first + count) {
            if (nb[i - first] > 0) return 0;
        } else if (r->chain[i].n > 0) {
            return 0;
        }
        held |= r->chain[i].n > 0;
    }
    return held;
}

int kv_records_update_many(KvRecords *r, int first, int count, const int *const *tokens,
                           const int *n, const KvKey *key, KvPoolEventFn fn, void *ud) {
    if (!r || first < 0 || count < 0 || first + count > r->n_records) return -1;
    if (count == 0) return 0;
    RecBlock **nw = (RecBlock **)calloc((size_t)count, sizeof(RecBlock *));
    int *nb = (int *)calloc((size_t)count, sizeof(int));
    int rc = nw && nb ? 0 : -1;
    for (int k = 0; rc == 0 && k < count; k++) {
        if (n[k] < 0 || (n[k] > 0 && !tokens[k])) rc = -1;
        else if (!(nw[k] = chain_of(r, tokens[k], n[k], key[k], &nb[k]))) rc = -1;
    }
    if (rc == 0 && !r->no_clear && empties_all(r, first, count, nb))
        rc = kv_records_clear(r, fn, ud);
    else if (rc == 0) rc = apply(r, first, count, nw, nb, tokens, fn, ud);
    for (int k = 0; nw && k < count; k++) free(nw[k]);
    free(nw);
    free(nb);
    return rc;
}

int kv_records_update(KvRecords *r, int i, const int *tokens, int n, KvKey key,
                      KvPoolEventFn fn, void *ud) {
    return kv_records_update_many(r, i, 1, &tokens, &n, &key, fn, ud);
}

void kv_records_no_clear(KvRecords *r) {
    if (r) r->no_clear = 1;
}

int kv_records_clear(KvRecords *r, KvPoolEventFn fn, void *ud) {
    if (!r) return 0;
    int any = 0;
    for (int i = 0; i < r->n_records; i++) {
        any |= r->chain[i].n > 0;
        r->chain[i].n = 0;
    }
    memset(r->h, 0, r->h_cap * sizeof(Holders));
    r->h_used = 0;
    if (!any) return 0;
    const RecBlock none = { 0, 0, { 0, 0, 0, 0 } };
    emit(fn, ud, KV_EVENT_CLEARED, &none, NULL);
    return 1;
}

int kv_records_each_block(const KvRecords *r, KvPoolBlockFn fn, void *ud) {
    if (!r) return 0;
    /* Each hash once: a block's first holder in slot order reports it. */
    Holders *seen = (Holders *)calloc(r->h_cap, sizeof(Holders));
    if (!seen) return -1;
    int n = 0;
    for (int i = 0; i < r->n_records; i++)
        for (int k = 0; k < r->chain[i].n; k++) {
            const RecBlock *b = &r->chain[i].b[k];
            Holders *s = h_find(seen, r->h_cap, b->hash);
            if (s->hash) continue;
            s->hash = b->hash;
            fn(ud, b->hash, b->parent, b->key);
            n++;
        }
    free(seen);
    return n;
}
