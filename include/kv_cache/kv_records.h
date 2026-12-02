#ifndef DAVROS_KV_CACHE_KV_RECORDS_H
#define DAVROS_KV_CACHE_KV_RECORDS_H

/*
 * kv_cache/kv_records — KV block events for caches that are not the paged
 * pool (2026-12-02, ROADMAP 3.25): the contiguous KV of each batch-core
 * slot, the engine's own slot 0 (the sequential path, --parallel 1), and
 * the prompt store's snapshots. Each of those is a prefix record (tokens
 * and the KvKey they were computed under, kv_cache/prefix_cache.h).
 *
 * A router keys prefixes by chains of block hashes, so a record is
 * described as the chain of its full blocks of block_size tokens, hashed
 * as the paged pool hashes them (kv_pool_hash: the parent's hash, the
 * tokens and the KvKey; the first block's parent is 0). A record's last
 * partial block is left out, as the pool registers only full blocks.
 *
 * The tracker remembers, per record slot, the chain it last published.
 * kv_records_update compares a record's chain with it: the blocks past
 * the longest common head are removed (BlockRemoved, deepest first) and
 * the new ones stored (BlockStored, in order). Two records may hold the
 * same block (two slots with one system prompt): the tracker counts the
 * holders of each hash and publishes a block's BlockStored when its first
 * holder appears and its BlockRemoved when its last goes, so the stream
 * and the snapshot see each block once.
 *
 * Not thread-safe: one owner (the engine proc, between steps).
 */

#include "kv_cache/kv_key.h"
#include "kv_cache/kv_pool.h"

#include <stdint.h>

typedef struct KvRecords KvRecords;

/* A tracker for n_records record slots of block_size-token blocks; NULL
 * out of memory or a block_size below 1. */
KvRecords *kv_records_new(int n_records, int block_size);
void       kv_records_free(KvRecords *r);

/* Record slot i now holds tokens[0..n) computed under key (n 0: empty).
 * Calls fn for each event that makes the published view equal it: a
 * KvPoolEvent (kind, hash, parent_hash, key; session ""), and for a stored
 * one its block_size tokens. Returns the events, or -1 out of memory (the
 * slot then keeps its old view: a later update retries). */
int kv_records_update(KvRecords *r, int i, const int *tokens, int n, KvKey key,
                      KvPoolEventFn fn, void *ud);

/* Several slots at once, as kv_records_update of each, but every slot's
 * new blocks are counted before any slot's old ones are dropped, so a
 * record that moved from one slot to another (the prompt store moves its
 * entries when one is removed) publishes nothing. tokens[k], n[k], key[k]
 * are slot first + k's, for k in [0, count). When the update leaves no
 * slot of the tracker holding a block and some held one before (a cleared
 * cache, a restart), the events are one KV_EVENT_CLEARED, as a paged pool
 * reports its kv_pool_forget_all. Returns the events, or -1 out of memory
 * (the slots keep their old views). */
int kv_records_update_many(KvRecords *r, int first, int count, const int *const *tokens,
                           const int *n, const KvKey *key, KvPoolEventFn fn, void *ud);

/* From now on an update that empties every slot publishes each block's
 * BlockRemoved instead of one KV_EVENT_CLEARED. For a tier that shares its
 * data_parallel_rank with another (the disk store's STORAGE blocks are
 * rank 0, as engine 0's): vLLM's AllBlocksCleared carries no medium, so a
 * router would clear the other tier's blocks too. */
void kv_records_no_clear(KvRecords *r);

/* Every slot empty: one KV_EVENT_CLEARED event when anything was held. */
int kv_records_clear(KvRecords *r, KvPoolEventFn fn, void *ud);

/* Calls fn for every block a slot holds now (each hash once). Returns the
 * blocks. */
int kv_records_each_block(const KvRecords *r, KvPoolBlockFn fn, void *ud);

#endif /* DAVROS_KV_CACHE_KV_RECORDS_H */
