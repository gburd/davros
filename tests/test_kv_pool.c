/*
 * tests/test_kv_pool.c — the paged KV pool (kv_cache/kv_pool.h, ROADMAP
 * 3.3a): block alloc/free, reference counts, free-list order, out of
 * blocks, and kv_row()'s walk through a block table.
 */
#include "test_harness.h"
#include "kv_cache/kv_pool.h"
#include "kv_cache/kv_quant_ops.h"
#include "core/run_state.h"

#include <string.h>

static Config small_cfg(void) {
    Config c;
    memset(&c, 0, sizeof(c));
    c.dim = 16; c.hidden_dim = 32; c.n_layers = 2; c.n_heads = 2; c.n_kv_heads = 2;
    c.vocab_size = 8; c.seq_len = 32;
    return c;
}

static void test_alloc_free_refcount(void) {
    Config c = small_cfg();
    KvPool p;
    TEST_ASSERT(kv_pool_create(&p, &c, 3, 4, KV_TYPE_F32) == TN_OK, "pool of 3 blocks of 4");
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
    TEST_ASSERT_EQ(kv_pool_alloc(&p), b, "the oldest freed block goes first");
    TEST_ASSERT_EQ(kv_pool_alloc(&p), a, "then the next oldest");
    TEST_ASSERT_EQ(kv_pool_alloc(&p), -1, "out of blocks again");
    TEST_ASSERT_EQ(kv_pool_bytes_per_pos(&p), (size_t)2 * 2 * 2 * 8 * sizeof(float),
                   "bytes per position: K+V x layers x heads x head_dim");
    kv_pool_free(&p);
    TEST_ASSERT(kv_pool_create(&p, &c, 3, 6, KV_TYPE_F32) == TN_ERR_INVALID_ARGS,
                "a block size that is not a power of two is refused");
}

/* Every (layer, head, position) of a 3-block table maps to its own row
 * inside the block the table names, with one head's positions adjacent. */
static void test_table_walk(void) {
    Config c = small_cfg();
    KvPool p;
    TEST_ASSERT(kv_pool_create(&p, &c, 5, 4, KV_TYPE_I8) == TN_OK, "i8 pool");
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

int main(void) {
    RUN_TEST(test_alloc_free_refcount);
    RUN_TEST(test_table_walk);
    TEST_SUMMARY();
}
