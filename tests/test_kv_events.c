/*
 * tests/test_kv_events.c — the KV block event hub (api/kv_events.h,
 * ROADMAP 3.25): batches in vLLM's KVEventBatch shape with one sequence
 * across engines, a subscriber resuming from a sequence, a gap event when
 * it fell behind the kept ring, the "lost" flag when an engine's pool ring
 * wrapped, and the snapshot of held blocks following stored, removed and
 * cleared events.
 */
#include "test_harness.h"
#include "api/kv_events.h"

#include <time.h>

static KvPoolEvent stored(uint64_t h, uint64_t parent, const char *session) {
    KvPoolEvent e;
    memset(&e, 0, sizeof(e));
    e.kind = KV_EVENT_STORED;
    e.hash = h;
    e.parent_hash = parent;
    e.key.lora = 0;
    if (session) snprintf(e.session, sizeof(e.session), "%s", session);
    return e;
}

static KvPoolEvent removed(uint64_t h) {
    KvPoolEvent e;
    memset(&e, 0, sizeof(e));
    e.kind = KV_EVENT_REMOVED;
    e.hash = h;
    return e;
}

static void batches_and_resume(void) {
    KvEvents *h = kv_events_new(2, 4, 0);
    TEST_ASSERT(h != NULL, "a hub for 2 engines");
    int tok[4] = { 11, 12, 13, 14 };
    KvPoolEvent a = stored(1000, 0, "conv-1"), b = stored(2000, 1000, NULL);
    kv_events_add(h, 0, &a, tok);
    kv_events_add(h, 0, &b, tok);
    kv_events_commit(h, 0, 0);
    KvPoolEvent r = removed(1000);
    kv_events_add(h, 1, &r, NULL);
    kv_events_commit(h, 1, 0);
    kv_events_commit(h, 1, 0);                 /* nothing new: no batch */
    TEST_ASSERT_EQ((int)kv_events_seq(h), 2, "two batches, one sequence across engines");
    long long next = 0;
    char *all = kv_events_since(h, 0, 0, &next);
    TEST_ASSERT(all && strstr(all, "id: 1\ndata: {\"seq\":1,") &&
                strstr(all, "\"data_parallel_rank\":0"),
                "batch 1 is an SSE event with its id and engine");
    TEST_ASSERT(all && strstr(all, "{\"type\":\"BlockStored\",\"block_hashes\":[1000],"
                                   "\"parent_block_hash\":null,\"token_ids\":[11,12,13,14],"
                                   "\"block_size\":4,\"lora_id\":null,\"medium\":\"CPU\","
                                   "\"lora_name\":null,\"session_id\":\"conv-1\"}"),
                "BlockStored in vLLM's fields, the session named");
    TEST_ASSERT(all && strstr(all, "\"parent_block_hash\":1000") &&
                strstr(all, "\"session_id\":null"),
                "the second block names its parent; no session is null");
    TEST_ASSERT(all && strstr(all, "id: 2\n") &&
                strstr(all, "{\"type\":\"BlockRemoved\",\"block_hashes\":[1000]"),
                "batch 2: engine 1's removal");
    TEST_ASSERT_EQ((int)next, 2, "read up to 2");
    const char *ts = all ? strstr(all, "\"ts\":") : NULL;
    double t = ts ? strtod(ts + 5, NULL) : 0;
    TEST_ASSERT(t > (double)time(NULL) - 2 && t < (double)time(NULL) + 2,
                "ts is the time in seconds, to the second");
    free(all);
    char *rest = kv_events_since(h, 1, 0, &next);
    TEST_ASSERT(rest && !strstr(rest, "id: 1\n") && strstr(rest, "id: 2\n"),
                "resuming from 1 gives only 2");
    free(rest);
    char *none = kv_events_since(h, 2, 0, &next);
    TEST_ASSERT(none && none[0] == '\0' && next == 2, "nothing after the newest");
    free(none);
    char *snap = kv_events_snapshot(h);
    TEST_ASSERT(snap &&
                strstr(snap, "{\"seq\":2,\"block_size\":4,\"engines\":"
                             "[{\"engine\":0,\"blocks\":[") &&
                strstr(snap, "[1000,null,null]") && strstr(snap, "[2000,1000,null]") &&
                strstr(snap, "{\"engine\":1,\"blocks\":[]}"),
                "the snapshot: engine 0 holds both blocks (1's removal was engine 1's), "
                "as of seq 2");
    free(snap);
    KvPoolEvent cl;
    memset(&cl, 0, sizeof(cl));
    cl.kind = KV_EVENT_CLEARED;
    kv_events_add(h, 0, &cl, NULL);
    kv_events_commit(h, 0, 0);
    snap = kv_events_snapshot(h);
    TEST_ASSERT(snap && strstr(snap, "{\"engine\":0,\"blocks\":[]}"),
                "AllBlocksCleared empties engine 0");
    free(snap);
    kv_events_free(h);
}

static void gap_and_lost(void) {
    KvEvents *h = kv_events_new(1, 4, 0);
    int tok[4] = { 1, 2, 3, 4 };
    for (int i = 0; i < KV_EVENTS_KEEP + 5; i++) {
        KvPoolEvent e = stored((uint64_t)(100 + i), 0, NULL);
        kv_events_add(h, 0, &e, tok);
        kv_events_commit(h, 0, 0);
    }
    long long next = 0;
    char *s = kv_events_since(h, 1, 0, &next);
    TEST_ASSERT(s && strncmp(s, "event: gap\ndata: {\"since\":1,\"oldest\":6}", 39) == 0,
                "a subscriber behind the kept ring gets a gap event first");
    TEST_ASSERT_EQ((int)next, KV_EVENTS_KEEP + 5, "then everything kept");
    free(s);
    s = kv_events_since(h, 0, 300, &next);
    TEST_ASSERT(s && next < KV_EVENTS_KEEP + 5 && next >= 6,
                "max_bytes stops early; the rest comes next time");
    free(s);
    kv_events_commit(h, 0, 7);                  /* the pool's ring dropped 7 events */
    s = kv_events_since(h, KV_EVENTS_KEEP + 5, 0, &next);
    TEST_ASSERT(s && strstr(s, "\"lost\":true") && strstr(s, "\"events\":[]"),
                "a wrapped pool ring is a batch that says lost");
    free(s);
    kv_events_free(h);
}

/* A resume id this hub never issued gets a gap, not a silent skip (review
 * C5): one from an earlier process (hub A's last id, given to hub B, which
 * started later and so numbers from a larger base), and one ahead of the
 * stream. Then the batches kept follow. */
static void foreign_ids_get_a_gap(void) {
    int tok[4] = { 1, 2, 3, 4 };
    KvEvents *a = kv_events_new(1, 4, 1000), *b = kv_events_new(1, 4, 5000);
    for (int i = 0; i < 3; i++) {
        KvPoolEvent e = stored((uint64_t)(100 + i), 0, NULL);
        kv_events_add(a, 0, &e, tok);
        kv_events_commit(a, 0, 0);
        kv_events_add(b, 0, &e, tok);
        kv_events_commit(b, 0, 0);
    }
    TEST_ASSERT(kv_events_seq(a) == 1003 && kv_events_seq(b) == 5003,
                "each hub numbers from its own base");
    long long next = 0;
    char *s = kv_events_since(b, kv_events_seq(a), 0, &next);
    TEST_ASSERT(s && strncmp(s, "event: gap\n", 11) == 0 && strstr(s, "id: 5001\n") && next == 5003,
                "an id from the earlier process: a gap, then everything kept");
    free(s);
    s = kv_events_since(b, kv_events_seq(b) + 5, 0, &next);
    TEST_ASSERT(s && strncmp(s, "event: gap\n", 11) == 0 && strstr(s, "id: 5001\n") && next == 5003,
                "an id ahead of the stream: the same");
    free(s);
    s = kv_events_since(b, 0, 0, &next);
    TEST_ASSERT(s && strncmp(s, "id: 5001\n", 9) == 0 && next == 5003,
                "since 0: everything kept, no gap");
    free(s);
    kv_events_free(a);
    kv_events_free(b);
}

/* A subscriber behind the ring whose oldest kept batch is bigger than one
 * write still moves: after the gap event the next call returns that batch
 * (review C6: it got the gap again and again with next unchanged). Batch 1
 * is pushed out of the ring; batch 2, the oldest kept, holds 8 blocks
 * (about 1.2 KB) and the write limit is 200 bytes. */
static void behind_ring_big_batch_advances(void) {
    KvEvents *h = kv_events_new(1, 4, 0);
    int tok[4] = { 1, 2, 3, 4 };
    for (int i = 0; i < KV_EVENTS_KEEP + 1; i++) {
        for (int b = 0; b < (i == 1 ? 8 : 1); b++) {
            KvPoolEvent e = stored((uint64_t)(100 + i * 10 + b), 0, NULL);
            kv_events_add(h, 0, &e, tok);
        }
        kv_events_commit(h, 0, 0);
    }
    long long next = 0;
    char *s = kv_events_since(h, 0, 200, &next);
    TEST_ASSERT(s && strncmp(s, "event: gap\n", 11) == 0, "the gap comes first");
    TEST_ASSERT(s && strstr(s, "id: 2\n") && !strstr(s, "id: 3\n") && next == 2,
                "then the big oldest batch, alone, and next moves to it");
    free(s);
    s = kv_events_since(h, next, 200, &next);
    TEST_ASSERT(s && strncmp(s, "id: 3\n", 6) == 0 && next == 3,
                "the next call goes on from there");
    free(s);
    kv_events_free(h);
}

/* A pool of two blocks stands in for the engine's (each_fake lists them). */
static int each_fake(void *src, KvPoolBlockFn fn, void *ud) {
    const uint64_t *held = (const uint64_t *)src;
    KvKey k;
    memset(&k, 0, sizeof(k));
    for (int i = 0; i < 2; i++) fn(ud, held[i], i ? held[0] : 0, k);
    return 2;
}

/* After the pool's ring wrapped, the hub's set is the pool's again (review
 * C1: it kept the blocks whose removal was dropped, and missed the ones
 * whose store was, for good). Here the hub saw 7 stored; the pool holds 8
 * and 9; a resync with lost unchanged does nothing. */
static void lost_resyncs_from_pool(void) {
    KvEvents *h = kv_events_new(1, 4, 0);
    int tok[4] = { 1, 2, 3, 4 };
    static const uint64_t pool[2] = { 8, 9 };
    KvPoolEvent e = stored(7, 0, NULL);
    kv_events_add(h, 0, &e, tok);
    kv_events_resync(h, 0, 0, each_fake, (void *)pool);
    kv_events_commit(h, 0, 0);
    char *snap = kv_events_snapshot(h);
    TEST_ASSERT(snap && strstr(snap, "\"blocks\":[[7,null,null]]}"),
                "nothing lost: the hub's own set");
    free(snap);
    kv_events_resync(h, 0, 3, each_fake, (void *)pool);
    kv_events_commit(h, 0, 3);
    snap = kv_events_snapshot(h);
    TEST_ASSERT(snap && !strstr(snap, "[7,") && strstr(snap, "[8,null,null]") &&
                strstr(snap, "[9,8,null]"),
                "events lost: the pool's blocks, with their parents");
    free(snap);
    long long next = 0;
    char *s = kv_events_since(h, 1, 0, &next);
    TEST_ASSERT(s && strstr(s, "\"lost\":true"), "and the batch says lost");
    free(s);
    kv_events_free(h);
}

/* The kept ring is bounded by its text as well as its count (review C7):
 * 1000 batches of about 40 KB each (10 blocks of 1024 token ids) keep
 * about 16 MiB, and a subscriber from the start gets the gap first. */
static void ring_bounded_by_bytes(void) {
    KvEvents *h = kv_events_new(1, 1024, 0);
    static int tok[1024];
    for (int i = 0; i < 1024; i++) tok[i] = 1000;
    for (int i = 0; i < 1000; i++) {
        for (int b = 0; b < 10; b++) {
            KvPoolEvent e = stored((uint64_t)(100 + i * 10 + b), 0, NULL);
            kv_events_add(h, 0, &e, tok);
        }
        kv_events_commit(h, 0, 0);
    }
    long long next = 0;
    char *s = kv_events_since(h, 0, 0, &next);
    size_t len = s ? strlen(s) : 0;
    TEST_ASSERT(s && strncmp(s, "event: gap\n", 11) == 0 && next == 1000,
                "the oldest went: a gap, then the rest");
    TEST_ASSERT(len <= KV_EVENTS_KEEP_BYTES + 200 && len > KV_EVENTS_KEEP_BYTES / 2,
                "what is kept is about KV_EVENTS_KEEP_BYTES");
    free(s);
    kv_events_free(h);
}

/* The snapshot's block set stays a set: a hash stored again after another
 * hash in its probe chain was removed is still one entry (review C8).
 * 2 and 1026 share a slot in a 1024-slot table. */
static void held_set_stays_a_set(void) {
    KvEvents *h = kv_events_new(1, 4, 0);
    int tok[4] = { 1, 2, 3, 4 };
    KvPoolEvent a = stored(2, 0, NULL), b = stored(1026, 0, NULL), ra = removed(2);
    kv_events_add(h, 0, &a, tok);
    kv_events_add(h, 0, &b, tok);
    kv_events_add(h, 0, &ra, NULL);
    kv_events_add(h, 0, &b, tok);
    kv_events_commit(h, 0, 0);
    char *snap = kv_events_snapshot(h);
    TEST_ASSERT(snap && strstr(snap, "\"blocks\":[[1026,null,null]]}"), "1026 is held once");
    free(snap);
    KvPoolEvent rb = removed(1026);
    kv_events_add(h, 0, &rb, NULL);
    kv_events_commit(h, 0, 0);
    snap = kv_events_snapshot(h);
    TEST_ASSERT(snap && strstr(snap, "\"blocks\":[]}"), "and one removal leaves none");
    free(snap);
    kv_events_free(h);
}

/* Churn: 100 blocks held while 200000 are stored and removed. The table
 * the snapshot walks stays sized to the 100, not to the removals (review
 * C4: it doubled with every table's worth of tombstones). */
static void held_table_under_churn(void) {
    KvEvents *h = kv_events_new(1, 4, 0);
    for (int i = 0; i < 200100; i++) {
        KvPoolEvent e = stored((uint64_t)(1000 + i), 0, NULL);
        kv_events_add(h, 0, &e, NULL);
        if (i < 100) continue;
        KvPoolEvent r = removed((uint64_t)(1000 + i - 100));
        kv_events_add(h, 0, &r, NULL);
        if (i % 4096 == 0) kv_events_commit(h, 0, 0);
    }
    kv_events_commit(h, 0, 0);
    TEST_ASSERT(kv_events_table_slots(h, 0) <= 1024, "the table holds 1024 slots for 100 blocks");
    char *snap = kv_events_snapshot(h);
    int n = 0;
    for (const char *p = snap ? strstr(snap, "[[") : NULL; p; p = strstr(p + 1, "],[")) n++;
    TEST_ASSERT_EQ(n, 100, "and the snapshot lists the 100");
    free(snap);
    kv_events_free(h);
}

/* An engine whose KV is on GPU parts names its tier "GPU", as vLLM's
 * MEDIUM_GPU; the other engines of the hub stay "CPU". */
static void medium_per_engine(void) {
    KvEvents *h = kv_events_new(2, 4, 0);
    kv_events_set_medium(h, 1, "GPU");
    int tok[4] = { 1, 2, 3, 4 };
    KvPoolEvent a = stored(10, 0, NULL), r = removed(20);
    kv_events_add(h, 0, &a, tok);
    kv_events_commit(h, 0, 0);
    kv_events_add(h, 1, &a, tok);
    kv_events_add(h, 1, &r, NULL);
    kv_events_commit(h, 1, 0);
    long long next = 0;
    char *all = kv_events_since(h, 0, 0, &next);
    const char *b2 = all ? strstr(all, "id: 2\n") : NULL;
    TEST_ASSERT(all && b2 && strstr(all, "\"medium\":\"CPU\"") < b2,
                "engine 0's blocks: medium CPU");
    static const char rm_gpu[] = "{\"type\":\"BlockRemoved\",\"block_hashes\":[20],"
                                 "\"medium\":\"GPU\"}";
    TEST_ASSERT(b2 && strstr(b2, "\"lora_id\":null,\"medium\":\"GPU\",") && strstr(b2, rm_gpu) &&
                    !strstr(b2, "\"CPU\""),
                "engine 1's stored and removed blocks: medium GPU");
    free(all);
    kv_events_free(h);
}

int main(void) {
    printf("=== KV block events (api/kv_events) ===\n");
    RUN_TEST(batches_and_resume);
    RUN_TEST(gap_and_lost);
    RUN_TEST(held_set_stays_a_set);
    RUN_TEST(behind_ring_big_batch_advances);
    RUN_TEST(foreign_ids_get_a_gap);
    RUN_TEST(lost_resyncs_from_pool);
    RUN_TEST(ring_bounded_by_bytes);
    RUN_TEST(held_table_under_churn);
    RUN_TEST(medium_per_engine);
    TEST_SUMMARY();
}
