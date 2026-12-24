/*
 * tests/test_kv_pool.c — the paged KV pool (kv_cache/kv_pool.h, ROADMAP
 * 3.3a): block alloc/free, reference counts, free-list order, out of
 * blocks, kv_row()'s walk through a block table, the walk over the
 * block cache's sequences (kv_pool_each_chain), and the block events.
 */
#include "test_harness.h"
#include "kv_cache/kv_pool.h"
#include "kv_cache/kv_quant_ops.h"
#include "core/run_state.h"

#include <stdint.h>
#include <string.h>

static Config small_cfg(void) {
    Config c;
    memset(&c, 0, sizeof(c));
    c.dim = 16; c.hidden_dim = 32; c.n_layers = 2; c.n_heads = 2; c.n_kv_heads = 2;
    c.vocab_size = 8; c.seq_len = 32;
    return c;
}

static const KvKey K0 = { 0, 0, 0, 0 };

static void test_alloc_free_refcount(void) {
    Config c = small_cfg();
    KvPool p;
    TEST_ASSERT(kv_pool_create(&p, &c, &(KvPoolSpec){ 0, 3, 4, KV_TYPE_F32, NULL, 0 }) == TN_OK,
                "pool of 3 blocks of 4");
    TEST_ASSERT_EQ(p.n_free, 3, "all blocks free");
    int a = kv_pool_alloc(&p), b = kv_pool_alloc(&p), d = kv_pool_alloc(&p);
    TEST_ASSERT(a == 0 && b == 1 && d == 2, "blocks handed out in id order");
    TEST_ASSERT_EQ(kv_pool_alloc(&p), -1, "out of blocks: -1");
    kv_pool_ref(&p, b);
    TEST_ASSERT_EQ(kv_pool_unref(&p, b), 1, "a shared block keeps one holder");
    TEST_ASSERT_EQ(p.n_free, 0, "a block still held is not free");
    TEST_ASSERT_EQ(kv_pool_unref(&p, b), 0, "last holder gone");
    TEST_ASSERT_EQ(kv_pool_unref(&p, a), 0, "a freed");
    TEST_ASSERT_EQ(p.n_free, 2, "two free");
    TEST_ASSERT_EQ(kv_pool_alloc(&p), a, "the last freed plain block goes first (its pages are warm)");
    TEST_ASSERT_EQ(kv_pool_alloc(&p), b, "then the one before");
    TEST_ASSERT_EQ(kv_pool_alloc(&p), -1, "out of blocks again");
    TEST_ASSERT_EQ(kv_pool_bytes_per_pos(&p), (size_t)2 * 2 * 2 * 8 * sizeof(float),
                   "bytes per position: K+V x layers x heads x head_dim");
    kv_pool_free(&p);
    const KvPoolSpec bad = { 0, 3, 6, KV_TYPE_F32, NULL, 0 };
    TEST_ASSERT(kv_pool_create(&p, &c, &bad) == TN_ERR_INVALID_ARGS,
                "a block size that is not a power of two is refused");
}

/* Every (layer, head, position) of a 3-block table maps to its own row
 * inside the block the table names, with one head's positions adjacent. */
static void test_table_walk(void) {
    Config c = small_cfg();
    KvPool p;
    TEST_ASSERT(kv_pool_create(&p, &c, &(KvPoolSpec){ 0, 5, 4, KV_TYPE_I8, NULL, 0 }) == TN_OK,
                "i8 pool");
    RunState s;
    memset(&s, 0, sizeof(s));
    s.max_seq_len = 12;
    static const int table[3] = { 4, 1, 3 };
    kv_pool_attach(&p, &s, table);
    TEST_ASSERT(s.kv_type == KV_TYPE_I8 && s.key_cache_q == p.kq && !s.key_cache,
                "an attached state uses the pool's quantized storage");
    static unsigned char seen[5 * 16];
    memset(seen, 0, sizeof(seen));
    int ok = 1;
    for (int l = 0; l < 2; l++)
        for (int h = 0; h < 2; h++)
            for (int pos = 0; pos < 12; pos++) {
                size_t r = kv_row(&s, l, h, pos, 2);
                size_t blk = r / p.rows_per_block, in = r % p.rows_per_block;
                if ((int)blk != table[pos / 4] || in != (size_t)((l * 2 + h) * 4 + pos % 4)) ok = 0;
                if (seen[r]++) ok = 0;
                if (pos % 4 && r != kv_row(&s, l, h, pos - 1, 2) + 1) ok = 0;
            }
    TEST_ASSERT(ok, "rows land in the table's block, distinct, a head's positions adjacent");
    s.kv_table = NULL;
    TEST_ASSERT_EQ(kv_row(&s, 1, 1, 5, 2), (size_t)KV_SCALE_IDX(1, 1, 5, 2, 12),
                   "without a table: the contiguous layout");
    kv_pool_free(&p);
}

/* A pool of another shape than cfg's (KvPoolSpec n_layers, n_kv_heads,
 * k_only): one row per layer and position (absorbed MLA's latent), K only,
 * sized and committed for that shape; a quantized K-only pool is refused. */
static void test_shape(void) {
    Config c = small_cfg();
    KvPool p;
    KvPoolSpec sp = { 12, 4, 4, KV_TYPE_F32, NULL, 0 };
    const KvPoolShape one_head = { 3, 1, 1, 0 };
    TEST_ASSERT(kv_pool_create_shaped(&p, &c, &sp, &one_head) == TN_OK,
                "pool of 3 layers x 1 head, K only");
    TEST_ASSERT(p.rows_per_block == 12 && p.k && !p.v && p.n_kv_heads == 1,
                "its rows per block, K storage, no V");
    TEST_ASSERT_EQ(kv_pool_bytes_per_pos(&p), (size_t)(3 * 12 * 4), "bytes per position: K only");
    RunState s;
    memset(&s, 0, sizeof(s));
    static const int table[2] = { 3, 0 };
    kv_pool_attach(&p, &s, table);
    int b = kv_pool_alloc(&p);
    float *row = s.key_cache + kv_row(&s, 2, 0, 7, p.n_kv_heads) * (size_t)p.head_dim;
    row[11] = 1.0f;   /* the last float of layer 2's row at position 7: block 0 */
    TEST_ASSERT(b == 0 && row + 12 == p.k + p.rows_per_block * 12,
                "layer 2's last position of block 0 ends the block");
    kv_pool_free(&p);
    sp.kv_type = KV_TYPE_I8;
    TEST_ASSERT(kv_pool_create_shaped(&p, &c, &sp, &one_head) == TN_ERR_INVALID_ARGS,
                "a quantized K-only pool is refused");
}

/* A pool with no storage (KvPoolSpec.no_storage: device parts hold the KV of its ids): no K
 * or V arrays, and handing out, referencing and giving back every block works as with
 * storage. */
static void test_no_storage(void) {
    Config c = small_cfg();
    KvPool p;
    KvPoolSpec sp = { 0, 4, 4, KV_TYPE_F32, NULL, 1 };
    TEST_ASSERT(kv_pool_create(&p, &c, &sp) == TN_OK, "a pool without storage");
    TEST_ASSERT(!p.k && !p.v && !p.kq && !p.vq, "no K or V arrays");
    int b[4];
    for (int i = 0; i < 4; i++) b[i] = kv_pool_alloc(&p);
    TEST_ASSERT(b[0] >= 0 && b[3] >= 0 && p.n_free == 0 && kv_pool_alloc(&p) < 0,
                "every block handed out, then none");
    for (int i = 0; i < 4; i++) (void)kv_pool_unref(&p, b[i]);
    TEST_ASSERT(p.n_free == 4 && kv_pool_alloc(&p) >= 0, "given back and handed out again");
    kv_pool_free(&p);
}

/* The block prefix cache: register, hit, a hash collision that must miss,
 * revival from the cached free list in LRU order, and eviction dropping a
 * block's registration and its children's. */
static void test_prefix_cache(void) {
    Config c = small_cfg();
    KvPool p;
    TEST_ASSERT(kv_pool_create(&p, &c, &(KvPoolSpec){ 0, 4, 4, KV_TYPE_F32, NULL, 0 }) == TN_OK,
                "pool of 4 blocks of 4");
    static const int t0[4] = { 1, 2, 3, 4 }, t1[4] = { 5, 6, 7, 8 }, t9[4] = { 9, 9, 9, 9 };
    uint64_t h0 = kv_pool_hash(0, t0, 4, K0), h1 = kv_pool_hash(h0, t1, 4, K0);
    TEST_ASSERT(h0 != h1 && h0 != kv_pool_hash(0, t0, 4, (KvKey){ 7, 0, 0, 0 }), "the hash covers tokens, parent and extra key");
    int a = kv_pool_alloc(&p), b = kv_pool_alloc(&p);
    kv_pool_register(&p, a, -1, h0, t0, K0);
    kv_pool_register(&p, b, a, h1, t1, K0);
    TEST_ASSERT_EQ(kv_pool_lookup(&p, -1, h0, t0, K0), a, "first block found");
    TEST_ASSERT_EQ(kv_pool_lookup(&p, a, h1, t1, K0), b, "second block found under its parent");
    TEST_ASSERT_EQ(kv_pool_lookup(&p, -1, h0, t0, (KvKey){ 1, 0, 0, 0 }), -1, "another adapter's key misses");
    TEST_ASSERT_EQ(kv_pool_lookup(&p, -1, h1, t1, K0), -1, "same tokens under another parent miss");
    /* A colliding hash with other tokens: registered beside, never returned
     * for the first key. */
    int d = kv_pool_alloc(&p);
    kv_pool_register(&p, d, -1, h0, t9, K0);
    TEST_ASSERT_EQ(kv_pool_lookup(&p, -1, h0, t0, K0), a, "a collision does not return the wrong block");
    TEST_ASSERT_EQ(kv_pool_lookup(&p, -1, h0, t9, K0), d, "the colliding key finds its own block");
    /* Freed: d first, then b, then a (a sequence frees its tail first). */
    kv_pool_unref(&p, d); kv_pool_unref(&p, b); kv_pool_unref(&p, a);
    TEST_ASSERT_EQ(p.n_list[1], 3, "freed registered blocks wait on the cached list");
    TEST_ASSERT_EQ(kv_pool_lookup(&p, -1, h0, t0, K0), a, "a freed block is still found");
    kv_pool_take(&p, a);
    TEST_ASSERT(p.ref[a] == 1 && p.n_list[1] == 2, "taking it revives it from the cached list");
    int e = kv_pool_alloc(&p);
    TEST_ASSERT(e != a && e != b && e != d, "a fresh block is used before a cached one");
    TEST_ASSERT_EQ(kv_pool_alloc(&p), d, "then the least recently freed cached block");
    TEST_ASSERT_EQ(kv_pool_lookup(&p, -1, h0, t9, K0), -1, "an evicted block is no longer found");
    kv_pool_unref(&p, a);
    TEST_ASSERT_EQ(kv_pool_alloc(&p), b, "b was freed before a: evicted next");
    TEST_ASSERT_EQ(kv_pool_alloc(&p), a, "then a");
    kv_pool_free(&p);
    /* keep_cached bounds the memory cached blocks hold: past it, the LRU
     * cached block is reused before a never-used block is touched. */
    TEST_ASSERT(kv_pool_create(&p, &c, &(KvPoolSpec){ 0, 4, 4, KV_TYPE_F32, NULL, 0 }) == TN_OK,
                "pool of 4 blocks");
    p.keep_cached = 1;
    a = kv_pool_alloc(&p); b = kv_pool_alloc(&p);
    kv_pool_register(&p, a, -1, h0, t0, K0);
    kv_pool_register(&p, b, a, h1, t1, K0);
    kv_pool_unref(&p, b); kv_pool_unref(&p, a);
    TEST_ASSERT_EQ(kv_pool_alloc(&p), b, "two cached, keep 1: the LRU cached block is reused");
    int fresh = kv_pool_alloc(&p);
    TEST_ASSERT(fresh != a && fresh != b, "one cached, keep 1: a never-used block");
    TEST_ASSERT_EQ(kv_pool_lookup(&p, -1, h0, t0, K0), a, "the kept block is still found");
    kv_pool_free(&p);
    /* A parent evicted and handed out again while its child is still held:
     * the child must not be found under the parent's new contents. */
    TEST_ASSERT(kv_pool_create(&p, &c, &(KvPoolSpec){ 0, 2, 4, KV_TYPE_F32, NULL, 0 }) == TN_OK,
                "pool of 2 blocks");
    a = kv_pool_alloc(&p); b = kv_pool_alloc(&p);
    kv_pool_register(&p, a, -1, h0, t0, K0);
    kv_pool_register(&p, b, a, h1, t1, K0);
    kv_pool_unref(&p, a);
    TEST_ASSERT_EQ(kv_pool_alloc(&p), a, "the parent is evicted and re-used");
    kv_pool_register(&p, a, -1, h0, t0, K0);   /* the same tokens again, recomputed */
    TEST_ASSERT_EQ(kv_pool_lookup(&p, a, h1, t1, K0), -1, "the old child is not found under the re-used parent");
    kv_pool_free(&p);
}

/* A block registered under one KvKey is found under that key only: each
 * of adapter, cache_salt and steering, alone or in pairs, misses. */
static void test_prefix_cache_kv_key(void) {
    Config c = small_cfg();
    KvPool p;
    TEST_ASSERT(kv_pool_create(&p, &c, &(KvPoolSpec){ 0, 4, 4, KV_TYPE_F32, NULL, 0 }) == TN_OK,
                "pool of 4 blocks");
    static const int t0[4] = { 1, 2, 3, 4 };
    const KvKey k = { 11, 22, 33, 0 };
    const KvKey other[] = { { 0, 22, 33, 0 }, { 11, 0, 33, 0 }, { 11, 22, 0, 0 },
                            { 12, 23, 33, 0 }, { 12, 22, 34, 0 }, { 11, 23, 34, 0 }, { 0, 0, 0, 0 },
                            { 11, 22, 33, 44 } };
    uint64_t h = kv_pool_hash(0, t0, 4, k);
    int a = kv_pool_alloc(&p);
    kv_pool_register(&p, a, -1, h, t0, k);
    TEST_ASSERT_EQ(kv_pool_lookup(&p, -1, h, t0, k), a, "found under its own key");
    for (size_t i = 0; i < sizeof(other) / sizeof(other[0]); i++) {
        TEST_ASSERT(kv_pool_hash(0, t0, 4, other[i]) != h, "the hash covers adapter, salt, steering and device");
        TEST_ASSERT_EQ(kv_pool_lookup(&p, -1, kv_pool_hash(0, t0, 4, other[i]), t0, other[i]), -1,
                       "another adapter, salt, steering or prefill device misses");
        TEST_ASSERT_EQ(kv_pool_lookup(&p, -1, h, t0, other[i]), -1, "even on an equal hash");
    }
    kv_pool_free(&p);
}

typedef struct { int n, len[4], first[4], last_tok[4]; } Chains;

static void note_chain(void *ud, const int *table, int n, const int *tokens, KvKey key) {
    (void)key;
    Chains *c = (Chains *)ud;
    if (c->n < 4) {
        c->len[c->n] = n;
        c->first[c->n] = table[0];
        c->last_tok[c->n] = tokens[n * 4 - 1];
    }
    c->n++;
}

/* Each cached sequence is visited once, in full: two sequences sharing a
 * first block give two chains, a prefix of a longer one none of its own,
 * and a child whose parent was handed out again is no chain. */
static void test_each_chain(void) {
    Config c = small_cfg();
    KvPool p;
    TEST_ASSERT(kv_pool_create(&p, &c, &(KvPoolSpec){ 0, 6, 4, KV_TYPE_F32, NULL, 0 }) == TN_OK,
                "pool of 6 blocks");
    static const int t0[4] = { 1, 2, 3, 4 }, t1[4] = { 5, 6, 7, 8 }, t2[4] = { 9, 10, 11, 12 };
    uint64_t h0 = kv_pool_hash(0, t0, 4, K0), h1 = kv_pool_hash(h0, t1, 4, K0);
    uint64_t h2 = kv_pool_hash(h0, t2, 4, K0);
    int a = kv_pool_alloc(&p), b = kv_pool_alloc(&p), d = kv_pool_alloc(&p);
    kv_pool_register(&p, a, -1, h0, t0, K0);
    kv_pool_register(&p, b, a, h1, t1, K0);
    kv_pool_register(&p, d, a, h2, t2, K0);
    kv_pool_unref(&p, b);   /* free but still cached: still a sequence */
    Chains ch;
    memset(&ch, 0, sizeof(ch));
    TEST_ASSERT_EQ(kv_pool_each_chain(&p, note_chain, &ch), 2, "a, a+b and a+d: two sequences");
    TEST_ASSERT(ch.len[0] == 2 && ch.len[1] == 2 && ch.first[0] == a && ch.first[1] == a,
                "each from the shared first block, two blocks long");
    TEST_ASSERT(ch.last_tok[0] + ch.last_tok[1] == 20 && ch.last_tok[0] != ch.last_tok[1],
                "with their own tokens (8 and 12)");
    kv_pool_unref(&p, d);
    kv_pool_unref(&p, a);
    p.keep_cached = 0;
    while (kv_pool_alloc(&p) != a) {}   /* a is handed out again: b and d lose their parent */
    memset(&ch, 0, sizeof(ch));
    TEST_ASSERT_EQ(kv_pool_each_chain(&p, note_chain, &ch), 0, "orphaned children are no sequence");
    kv_pool_free(&p);
}

/* Demote on eviction (row 3-62): a cached sequence goes to the evict
 * callback once, in full, when its first block is handed out again; the
 * rest of its blocks leaving pass nothing more, and a sequence still held
 * is never passed until it is freed and evicted. */
static void test_on_evict(void) {
    Config c = small_cfg();
    KvPool p;
    TEST_ASSERT(kv_pool_create(&p, &c, &(KvPoolSpec){ 0, 6, 4, KV_TYPE_F32, NULL, 0 }) == TN_OK,
                "pool of 6 blocks");
    static const int t0[4] = { 1, 2, 3, 4 }, t1[4] = { 5, 6, 7, 8 }, t2[4] = { 9, 10, 11, 12 };
    static const int t3[4] = { 13, 14, 15, 16 }, t4[4] = { 17, 18, 19, 20 };
    uint64_t h0 = kv_pool_hash(0, t0, 4, K0), h1 = kv_pool_hash(h0, t1, 4, K0);
    uint64_t h2 = kv_pool_hash(h1, t2, 4, K0), h3 = kv_pool_hash(0, t3, 4, K0);
    uint64_t h4 = kv_pool_hash(h3, t4, 4, K0);
    int a = kv_pool_alloc(&p), b = kv_pool_alloc(&p), d = kv_pool_alloc(&p);
    int x = kv_pool_alloc(&p), y = kv_pool_alloc(&p);
    kv_pool_register(&p, a, -1, h0, t0, K0);
    kv_pool_register(&p, b, a, h1, t1, K0);
    kv_pool_register(&p, d, b, h2, t2, K0);
    kv_pool_register(&p, x, -1, h3, t3, K0);
    kv_pool_register(&p, y, x, h4, t4, K0);
    kv_pool_unref(&p, d);   /* a+b+d freed tail first, as a finished job frees it */
    kv_pool_unref(&p, b);
    kv_pool_unref(&p, a);
    p.keep_cached = 0;
    Chains ch;
    memset(&ch, 0, sizeof(ch));
    TEST_ASSERT_EQ(kv_pool_on_evict(&p, note_chain, &ch), 0, "evict callback set");
    int got = 0;
    while (kv_pool_alloc(&p) >= 0) got++;
    TEST_ASSERT_EQ(got, 4, "the plain block and a, b and d are handed out");
    TEST_ASSERT_EQ(ch.n, 1, "a+b+d is passed once, x+y (held) not at all");
    TEST_ASSERT(ch.len[0] == 3 && ch.first[0] == a && ch.last_tok[0] == 12,
                "in full: from a, three blocks, ending at d's tokens");
    kv_pool_unref(&p, y);
    kv_pool_unref(&p, x);
    TEST_ASSERT(kv_pool_alloc(&p) >= 0, "x+y freed: a block of it is handed out");
    TEST_ASSERT(ch.n == 2 && ch.len[1] == 2 && ch.first[1] == x && ch.last_tok[1] == 20,
                "then x+y is passed, in full");
    kv_pool_free(&p);
}

/* Demote ahead (row 3-62): kv_pool_demote_next names the sequence the
 * pool evicts next and how many blocks come out first; a sequence marked
 * demoted is not passed when evicted, and a take of its last block counts
 * as a wasted write; kv_pool_chain_live sees a block handed out again. */
static void test_demote_next(void) {
    Config c = small_cfg();
    KvPool p;
    TEST_ASSERT(kv_pool_create(&p, &c, &(KvPoolSpec){ 0, 6, 4, KV_TYPE_F32, NULL, 0 }) == TN_OK,
                "pool of 6 blocks");
    static const int t0[4] = { 1, 2, 3, 4 }, t1[4] = { 5, 6, 7, 8 }, t3[4] = { 13, 14, 15, 16 };
    uint64_t h0 = kv_pool_hash(0, t0, 4, K0), h1 = kv_pool_hash(h0, t1, 4, K0);
    uint64_t h3 = kv_pool_hash(0, t3, 4, K0);
    int a = kv_pool_alloc(&p), b = kv_pool_alloc(&p), x = kv_pool_alloc(&p);
    kv_pool_register(&p, a, -1, h0, t0, K0);
    kv_pool_register(&p, b, a, h1, t1, K0);
    kv_pool_register(&p, x, -1, h3, t3, K0);
    kv_pool_unref(&p, b);   /* a+b first (older), then x */
    kv_pool_unref(&p, a);
    kv_pool_unref(&p, x);
    p.keep_cached = 0;
    Chains ch;
    memset(&ch, 0, sizeof(ch));
    int table[6], tokens[24], gen[6], dist = -1;
    KvKey key;
    TEST_ASSERT_EQ(kv_pool_demote_next(&p, table, tokens, &key, &dist), 0,
                   "nothing to demote before on_evict is set");
    TEST_ASSERT_EQ(kv_pool_on_evict(&p, note_chain, &ch), 0, "evict callback set");
    TEST_ASSERT_EQ(kv_pool_demote_next(&p, table, tokens, &key, &dist), 2, "a+b, two blocks");
    TEST_ASSERT(table[0] == a && table[1] == b && tokens[7] == 8 && dist == 0,
                "from a, its tokens, evicted by the next allocation (over keep_cached)");
    p.keep_cached = 3;
    (void)kv_pool_demote_next(&p, table, tokens, &key, &dist);
    TEST_ASSERT_EQ(dist, 3, "within keep_cached the three never-used blocks go first");
    p.keep_cached = 0;
    for (int i = 0; i < 2; i++) gen[i] = p.gen[table[i]];
    kv_pool_set_demoted(&p, table, 2, 1);
    TEST_ASSERT(kv_pool_demote_next(&p, table, tokens, &key, &dist) == 1 && table[0] == x &&
                dist == 2, "then x, behind a+b's two blocks");
    int ta = kv_pool_alloc(&p);
    TEST_ASSERT(ta == b || ta == a, "the next allocation evicts a block of a+b");
    TEST_ASSERT_EQ(ch.n, 0, "a demoted sequence is not passed when evicted");
    const int ab[2] = { a, b };
    TEST_ASSERT_EQ(kv_pool_chain_live(&p, ab, gen, 2), 0, "a+b is no longer live");
    kv_pool_unref(&p, ta);
    kv_pool_free(&p);

    TEST_ASSERT(kv_pool_create(&p, &c, &(KvPoolSpec){ 0, 4, 4, KV_TYPE_F32, NULL, 0 }) == TN_OK,
                "pool of 4 blocks");
    a = kv_pool_alloc(&p);
    b = kv_pool_alloc(&p);
    kv_pool_register(&p, a, -1, h0, t0, K0);
    kv_pool_register(&p, b, a, h1, t1, K0);
    kv_pool_unref(&p, b);
    kv_pool_unref(&p, a);
    TEST_ASSERT_EQ(kv_pool_on_evict(&p, note_chain, &ch), 0, "evict callback set");
    TEST_ASSERT_EQ(kv_pool_demote_next(&p, table, tokens, &key, &dist), 2, "a+b");
    for (int i = 0; i < 2; i++) gen[i] = p.gen[table[i]];
    TEST_ASSERT_EQ(kv_pool_chain_live(&p, table, gen, 2), 1, "live while cached");
    kv_pool_set_demoted(&p, table, 2, 1);
    kv_pool_take(&p, a);
    TEST_ASSERT_EQ(p.demote_wasted, 0, "a prefix hit is no wasted write");
    kv_pool_take(&p, b);
    TEST_ASSERT_EQ(p.demote_wasted, 1, "taking the demoted leaf again is");
    kv_pool_unref(&p, b);
    kv_pool_take(&p, b);
    TEST_ASSERT_EQ(p.demote_wasted, 1, "counted once");
    kv_pool_free(&p);
}

/* KV block events (ROADMAP 3.25): a registration is a stored event with the
 * parent's hash, the tokens and the session; handing a cached block out
 * again is a removed event; forget_all is one cleared event; a full ring
 * drops its oldest and counts it. */
typedef struct { int n; KvPoolEvent e[16]; int tok0[16]; } Seen;
static void seen_fn(void *ud, const KvPoolEvent *e, const int *tokens) {
    Seen *s = (Seen *)ud;
    if (s->n < 16) { s->e[s->n] = *e; s->tok0[s->n] = tokens ? tokens[0] : -1; s->n++; }
}

static void test_events(void) {
    Config c = small_cfg();
    KvPool p;
    TEST_ASSERT(kv_pool_create(&p, &c, &(KvPoolSpec){ 0, 2, 4, KV_TYPE_F32, NULL, 0 }) == TN_OK,
                "pool of 2 blocks");
    static const int t0[4] = { 1, 2, 3, 4 }, t1[4] = { 5, 6, 7, 8 };
    uint64_t h0 = kv_pool_hash(0, t0, 4, K0), h1 = kv_pool_hash(h0, t1, 4, K0);
    int a = kv_pool_alloc(&p), b = kv_pool_alloc(&p);
    kv_pool_register(&p, a, -1, h0, t0, K0);
    TEST_ASSERT_EQ(p.ev_n, 0, "events are off until enabled");
    TEST_ASSERT(kv_pool_events_enable(&p, 3) == 0, "enable a ring of 3");
    p.ev_session = "conv-7";
    kv_pool_register(&p, b, a, h1, t1, K0);
    Seen s;
    memset(&s, 0, sizeof(s));
    TEST_ASSERT_EQ(kv_pool_take_events(&p, seen_fn, &s), 1, "one stored event");
    TEST_ASSERT(s.e[0].kind == KV_EVENT_STORED && s.e[0].hash == h1 && s.e[0].parent_hash == h0 &&
                s.tok0[0] == 5 && strcmp(s.e[0].session, "conv-7") == 0,
                "stored: its hash, the parent's, its tokens and the session");
    TEST_ASSERT_EQ(kv_pool_take_events(&p, seen_fn, &s), 0, "taken once");
    kv_pool_unref(&p, b);
    kv_pool_unref(&p, a);
    TEST_ASSERT_EQ(p.ev_n, 0, "a freed block stays cached: no event");
    (void)kv_pool_alloc(&p);                    /* evicts the LRU cached block (b, freed first) */
    memset(&s, 0, sizeof(s));
    (void)kv_pool_take_events(&p, seen_fn, &s);
    TEST_ASSERT(s.n == 1 && s.e[0].kind == KV_EVENT_REMOVED && s.e[0].hash == h1,
                "eviction: removed h1");
    kv_pool_forget_all(&p);
    kv_pool_forget_all(&p);                     /* nothing cached: no second event */
    memset(&s, 0, sizeof(s));
    (void)kv_pool_take_events(&p, seen_fn, &s);
    TEST_ASSERT(s.n == 1 && s.e[0].kind == KV_EVENT_CLEARED, "forget_all: one cleared event");
    /* Four events into a ring of 3: the oldest is dropped and counted. */
    int x = kv_pool_alloc(&p);
    for (int i = 0; i < 4; i++) {
        int ti[4] = { 10 + i, 0, 0, 0 };
        kv_pool_register(&p, x, -1, kv_pool_hash(0, ti, 4, K0), ti, K0);
        kv_pool_forget_all(&p);                 /* stored + cleared each time: 8 events */
    }
    memset(&s, 0, sizeof(s));
    TEST_ASSERT_EQ(kv_pool_take_events(&p, seen_fn, &s), 3, "the ring keeps 3");
    TEST_ASSERT_EQ(p.events_lost, 5, "5 dropped and counted");
    TEST_ASSERT(s.e[2].kind == KV_EVENT_CLEARED && s.e[1].kind == KV_EVENT_STORED &&
                s.tok0[1] == 13, "the newest are kept, in order");
    kv_pool_free(&p);
}

/* Admit on second hit (kv_pool_admit_second): a block seen once is
 * evicted before any block seen twice, whichever was freed first; a hit
 * (take), a second sequence's twin registration, a recompute of an evicted
 * key (the filter remembers it) and a preempted job's block (keep) each
 * admit one. Without it, the same frees and allocs follow the one LRU. */
static void test_admit_second(void) {
    Config c = small_cfg();
    KvPool p;
    static const int t0[4] = { 1, 2, 3, 4 }, t1[4] = { 5, 6, 7, 8 }, t2[4] = { 9, 9, 9, 9 };
    uint64_t h0 = kv_pool_hash(0, t0, 4, K0), h1 = kv_pool_hash(0, t1, 4, K0);
    uint64_t h2 = kv_pool_hash(0, t2, 4, K0);
    for (int second = 0; second < 2; second++) {
        TEST_ASSERT(kv_pool_create(&p, &c, &(KvPoolSpec){ 0, 3, 4, KV_TYPE_F32, NULL, 0 }) == TN_OK,
                    "pool of 3 blocks");
        TEST_ASSERT(!second || kv_pool_admit_second(&p) == 0, "admit on second hit on");
        int a = kv_pool_alloc(&p), b = kv_pool_alloc(&p), d = kv_pool_alloc(&p);
        kv_pool_register(&p, a, -1, h0, t0, K0);
        kv_pool_register(&p, b, -1, h1, t1, K0);
        kv_pool_register(&p, d, -1, h2, t2, K0);
        kv_pool_unref(&p, a);
        kv_pool_take(&p, a);   /* a hit: a is seen twice */
        kv_pool_unref(&p, a);
        kv_pool_unref(&p, b);   /* b, then d, seen once; a freed first of the three */
        kv_pool_unref(&p, d);
        int first = kv_pool_alloc(&p);
        if (second) {
            TEST_ASSERT_EQ(first, b, "a block seen once goes before one seen twice");
            TEST_ASSERT_EQ(kv_pool_lookup(&p, -1, h0, t0, K0), a, "the block seen twice stays");
        } else {
            TEST_ASSERT_EQ(first, a, "without it: the least recently freed goes first");
        }
        kv_pool_free(&p);
    }
    /* A key computed again after its block was handed out is admitted: the
     * filter remembers the first registration. */
    TEST_ASSERT(kv_pool_create(&p, &c, &(KvPoolSpec){ 0, 2, 4, KV_TYPE_F32, NULL, 0 }) == TN_OK &&
                kv_pool_admit_second(&p) == 0, "pool of 2 blocks, admit on second hit");
    int a = kv_pool_alloc(&p), b = kv_pool_alloc(&p);
    kv_pool_register(&p, a, -1, h0, t0, K0);
    kv_pool_unref(&p, a);
    TEST_ASSERT_EQ(kv_pool_alloc(&p), a, "h0's block is handed out");
    TEST_ASSERT_EQ(kv_pool_lookup(&p, -1, h0, t0, K0), -1, "and h0 is no longer cached");
    kv_pool_register(&p, b, -1, h0, t0, K0);   /* computed again */
    kv_pool_register(&p, a, -1, h1, t1, K0);   /* a new key */
    kv_pool_unref(&p, b);
    kv_pool_unref(&p, a);
    TEST_ASSERT_EQ(kv_pool_alloc(&p), a, "the new key goes first, though freed after");
    TEST_ASSERT_EQ(kv_pool_lookup(&p, -1, h0, t0, K0), b, "the recomputed key stays");
    kv_pool_free(&p);
    /* A twin (another sequence registers the same key) admits the block;
     * keep admits a held block before it is freed. */
    TEST_ASSERT(kv_pool_create(&p, &c, &(KvPoolSpec){ 0, 4, 4, KV_TYPE_F32, NULL, 0 }) == TN_OK &&
                kv_pool_admit_second(&p) == 0, "pool of 4 blocks, admit on second hit");
    a = kv_pool_alloc(&p); b = kv_pool_alloc(&p);
    int d = kv_pool_alloc(&p), e = kv_pool_alloc(&p);
    kv_pool_register(&p, a, -1, h0, t0, K0);
    kv_pool_register(&p, b, -1, h0, t0, K0);   /* the twin: b stays private */
    kv_pool_register(&p, d, -1, h1, t1, K0);
    kv_pool_register(&p, e, -1, h2, t2, K0);
    kv_pool_keep(&p, e);
    kv_pool_unref(&p, a); kv_pool_unref(&p, e); kv_pool_unref(&p, d); kv_pool_unref(&p, b);
    TEST_ASSERT(p.n_list[2] == 1 && p.n_list[1] == 2, "one on probation (d), two admitted");
    TEST_ASSERT_EQ(kv_pool_alloc(&p), b, "the plain block first");
    TEST_ASSERT_EQ(kv_pool_alloc(&p), d, "then probation");
    TEST_ASSERT_EQ(kv_pool_alloc(&p), a, "then the LRU: the twin's block");
    TEST_ASSERT_EQ(kv_pool_alloc(&p), e, "and the kept block");
    kv_pool_free(&p);
}

int main(void) {
    RUN_TEST(test_alloc_free_refcount);
    RUN_TEST(test_table_walk);
    RUN_TEST(test_shape);
    RUN_TEST(test_no_storage);
    RUN_TEST(test_prefix_cache);
    RUN_TEST(test_prefix_cache_kv_key);
    RUN_TEST(test_each_chain);
    RUN_TEST(test_on_evict);
    RUN_TEST(test_demote_next);
    RUN_TEST(test_events);
    RUN_TEST(test_admit_second);
    TEST_SUMMARY();
}
