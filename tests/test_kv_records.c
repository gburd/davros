/*
 * tests/test_kv_records.c — KV block events for prefix records
 * (kv_cache/kv_records.h, ROADMAP 3.25): a record's full blocks are
 * published as the paged pool hashes them, an update publishes the
 * difference, a block two records hold is stored once and removed with
 * its last holder, and a clear is one AllBlocksCleared.
 */
#include "test_harness.h"
#include "kv_cache/kv_records.h"

#include <stdlib.h>
#include <string.h>

#define BS 4

typedef struct {
    int      n;
    int      kind[64];
    uint64_t hash[64], parent[64];
    int      tok0[64];   /* a stored event's first token */
} Seen;

static void on_event(void *ud, const KvPoolEvent *e, const int *tokens) {
    Seen *s = (Seen *)ud;
    if (s->n >= 64) return;
    s->kind[s->n] = e->kind;
    s->hash[s->n] = e->hash;
    s->parent[s->n] = e->parent_hash;
    s->tok0[s->n] = tokens ? tokens[0] : -1;
    s->n++;
}

static int count_kind(const Seen *s, int kind) {
    int k = 0;
    for (int i = 0; i < s->n; i++) k += s->kind[i] == kind;
    return k;
}

static void count_block(void *ud, uint64_t hash, uint64_t parent, KvKey key) {
    (void)hash; (void)parent; (void)key;
    (*(int *)ud)++;
}

static void test_record_published_as_pool_chain(void) {
    KvRecords *r = kv_records_new(2, BS);
    const int t[12] = { 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12 };
    const KvKey key = { 7, 0, 0, 0 };
    Seen s = { 0 };
    TEST_ASSERT(kv_records_update(r, 0, t, 10, key, on_event, &s) == 2, "10 tokens: 2 full blocks");
    const uint64_t h0 = kv_pool_hash(0, t, BS, key), h1 = kv_pool_hash(h0, t + BS, BS, key);
    TEST_ASSERT(s.n == 2 && s.kind[0] == KV_EVENT_STORED && s.hash[0] == h0 && s.parent[0] == 0 &&
                    s.hash[1] == h1 && s.parent[1] == h0 && s.tok0[0] == 1 && s.tok0[1] == 5,
                "stored in chain order, hashed as kv_pool_hash, with their tokens");
    memset(&s, 0, sizeof(s));
    TEST_ASSERT(kv_records_update(r, 0, t, 11, key, on_event, &s) == 0 && s.n == 0,
                "a longer last partial block publishes nothing");
    TEST_ASSERT(kv_records_update(r, 0, t, 12, key, on_event, &s) == 1 && s.hash[0] ==
                    kv_pool_hash(h1, t + 2 * BS, BS, key),
                "a third full block is stored, chained on the second");
    memset(&s, 0, sizeof(s));
    const int u[8] = { 1, 2, 3, 4, 9, 9, 9, 9 };
    TEST_ASSERT(kv_records_update(r, 0, u, 8, key, on_event, &s) == 3, "a new reply after block 0");
    TEST_ASSERT(s.kind[0] == KV_EVENT_STORED && s.parent[0] == h0 &&
                    s.kind[1] == KV_EVENT_REMOVED && s.kind[2] == KV_EVENT_REMOVED &&
                    s.hash[2] == h1,
                "the new block chains on the shared head; the old tail goes, deepest first");
    memset(&s, 0, sizeof(s));
    const KvKey other = { 8, 0, 0, 0 };
    TEST_ASSERT(kv_records_update(r, 0, u, 8, other, on_event, &s) == 4 &&
                    count_kind(&s, KV_EVENT_REMOVED) == 2 && count_kind(&s, KV_EVENT_STORED) == 2,
                "another KvKey (adapter) is another chain");
    memset(&s, 0, sizeof(s));
    const int w[4] = { 3, 3, 3, 3 };
    TEST_ASSERT(kv_records_update(r, 1, w, 4, key, on_event, &s) == 1, "slot 1 holds a block");
    memset(&s, 0, sizeof(s));
    TEST_ASSERT(kv_records_update(r, 0, NULL, 0, key, on_event, &s) == 2 &&
                    count_kind(&s, KV_EVENT_REMOVED) == 2,
                "an emptied record removes its blocks (slot 1 still holds one)");
    memset(&s, 0, sizeof(s));
    TEST_ASSERT(kv_records_update(r, 1, NULL, 0, key, on_event, &s) == 1 &&
                    s.kind[0] == KV_EVENT_CLEARED,
                "the last record emptied: one AllBlocksCleared");
    kv_records_free(r);

    /* A tracker that shares its rank with another tier (the disk store's
     * STORAGE) removes its blocks one by one instead. */
    r = kv_records_new(2, BS);
    kv_records_no_clear(r);
    TEST_ASSERT(kv_records_update(r, 0, t, 8, key, on_event, &s) == 2, "no_clear: 2 blocks");
    memset(&s, 0, sizeof(s));
    TEST_ASSERT(kv_records_update(r, 0, NULL, 0, key, on_event, &s) == 2 &&
                    count_kind(&s, KV_EVENT_REMOVED) == 2 && count_kind(&s, KV_EVENT_CLEARED) == 0,
                "no_clear: the last record emptied removes its blocks, no AllBlocksCleared");
    kv_records_free(r);
}

static void test_shared_block_published_once(void) {
    KvRecords *r = kv_records_new(3, BS);
    const int sys[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    int a[12], b[12];
    memcpy(a, sys, sizeof(sys));
    memcpy(b, sys, sizeof(sys));
    for (int i = 8; i < 12; i++) { a[i] = 100 + i; b[i] = 200 + i; }
    const KvKey key = { 0, 0, 0, 0 };
    Seen s = { 0 };
    TEST_ASSERT(kv_records_update(r, 0, a, 12, key, on_event, &s) == 3, "slot 0: 3 blocks");
    memset(&s, 0, sizeof(s));
    TEST_ASSERT(kv_records_update(r, 1, b, 12, key, on_event, &s) == 1 && s.tok0[0] == 208,
                "slot 1 shares the 2 system-prompt blocks: only its own third is stored");
    int n = 0;
    TEST_ASSERT(kv_records_each_block(r, count_block, &n) == 4 && n == 4,
                "the view holds 4 distinct blocks");
    memset(&s, 0, sizeof(s));
    TEST_ASSERT(kv_records_update(r, 0, NULL, 0, key, on_event, &s) == 1 &&
                    s.kind[0] == KV_EVENT_REMOVED,
                "slot 0 emptied: its own block goes, the shared ones stay (slot 1 holds them)");
    memset(&s, 0, sizeof(s));
    const int z[4] = { 9, 9, 9, 9 };
    TEST_ASSERT(kv_records_update(r, 2, z, 4, key, on_event, &s) == 1, "slot 2 holds a block");
    memset(&s, 0, sizeof(s));
    TEST_ASSERT(kv_records_update(r, 1, NULL, 0, key, on_event, &s) == 3,
                "the last holder emptied: the shared blocks go too");
    memset(&s, 0, sizeof(s));
    TEST_ASSERT(kv_records_update(r, 2, NULL, 0, key, on_event, &s) == 1, "slot 2 emptied");
    n = 0;
    TEST_ASSERT(kv_records_each_block(r, count_block, &n) == 0, "nothing held");
    kv_records_free(r);
}

static void test_clear_and_churn(void) {
    KvRecords *r = kv_records_new(2, BS);
    const KvKey key = { 0, 0, 0, 0 };
    Seen s = { 0 };
    TEST_ASSERT(kv_records_clear(r, on_event, &s) == 0 && s.n == 0, "clearing nothing is silent");
    /* Many distinct records through one slot: the holder table is rebuilt
     * as it fills and the view stays right. */
    int t[64];
    int ok = 1;
    for (int round = 0; round < 3000 && ok; round++) {
        for (int i = 0; i < 64; i++) t[i] = round * 64 + i;
        memset(&s, 0, sizeof(s));
        ok = kv_records_update(r, 0, t, 64, key, on_event, &s) >= 16;
    }
    int n = 0;
    TEST_ASSERT(ok && kv_records_each_block(r, count_block, &n) == 16,
                "3000 records through one slot: the view holds the last one's 16 blocks");
    memset(&s, 0, sizeof(s));
    TEST_ASSERT(kv_records_clear(r, on_event, &s) == 1 && s.kind[0] == KV_EVENT_CLEARED,
                "a clear is one AllBlocksCleared");
    n = 0;
    TEST_ASSERT(kv_records_each_block(r, count_block, &n) == 0, "and the view is empty");
    memset(&s, 0, sizeof(s));
    TEST_ASSERT(kv_records_update(r, 0, t, 8, key, on_event, &s) == 2,
                "after a clear a record is stored again");
    kv_records_free(r);
}

/* The prompt store moves an entry to another index when one before it
 * goes: updating every slot at once publishes the removal only. */
static void test_moved_record_publishes_nothing(void) {
    KvRecords *r = kv_records_new(3, BS);
    const KvKey key = { 0, 0, 0, 0 };
    int a[8], b[8];
    for (int i = 0; i < 8; i++) { a[i] = 10 + i; b[i] = 50 + i; }
    const int *t2[2] = { a, b };
    const int n2[2] = { 8, 8 };
    const KvKey k2[2] = { key, key };
    Seen s = { 0 };
    TEST_ASSERT(kv_records_update_many(r, 1, 2, t2, n2, k2, on_event, &s) == 4,
                "two entries stored");
    memset(&s, 0, sizeof(s));
    /* Entry a goes; b moves from slot 2 to slot 1. */
    const int *t3[2] = { b, NULL };
    const int n3[2] = { 8, 0 };
    TEST_ASSERT(kv_records_update_many(r, 1, 2, t3, n3, k2, on_event, &s) == 2 &&
                    count_kind(&s, KV_EVENT_REMOVED) == 2 && count_kind(&s, KV_EVENT_STORED) == 0,
                "only the removed entry's blocks go; the moved one's stay published");
    kv_records_free(r);
}

int main(void) {
    printf("=== KV block events for prefix records (kv_cache/kv_records) ===\n");
    RUN_TEST(test_record_published_as_pool_chain);
    RUN_TEST(test_shared_block_published_once);
    RUN_TEST(test_clear_and_churn);
    RUN_TEST(test_moved_record_publishes_nothing);
    TEST_SUMMARY();
}
