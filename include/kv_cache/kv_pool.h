#ifndef TN_KV_POOL_H
#define TN_KV_POOL_H

/*
 * kv_cache/kv_pool — a paged KV cache shared by every sequence (ROADMAP
 * Stage 3.3a, 2026-11-17).
 *
 * The pool holds n_blocks blocks of block_size positions of K and V for
 * every layer and KV head of the generic dense/GQA cache, as F32 or as
 * quantized rows (--kv-type i8/i4, the same row format as a contiguous
 * RunState). A sequence owns a block table (block ids, position p in
 * table[p / block_size]); a RunState attached to the pool
 * (kv_pool_attach) reads and writes its KV through that table, so the
 * attention code addresses a row with kv_row() whichever layout the state
 * has.
 *
 * Block layout: block b holds rows_per_block = n_layers x n_kv_heads x
 * block_size rows, ordered [layer][kv_head][position in block], so one
 * head's positions inside a block are contiguous, as in the contiguous
 * cache. Row r's F32 data is at k + r * head_dim; quantized data at
 * kq + r * row_bytes and its scales at ks + r * row_scales.
 *
 * Free blocks wait in one list, oldest freed first; kv_pool_alloc takes
 * the head. Each block has a reference count (kv_pool_ref / kv_pool_unref):
 * a block returns to the free list when its count drops to 0.
 *
 * Not thread-safe: the batch core's boundary owns the pool.
 */

#include "core/config.h"
#include "core/error.h"
#include "core/run_state.h"
#include <stddef.h>

typedef struct {
    int    n_blocks;
    int    block_size;       /* positions per block, a power of two */
    int    block_shift;      /* log2(block_size) */
    size_t rows_per_block;   /* n_layers * n_kv_heads * block_size */
    int    head_dim;
    int    kv_type;          /* KVCacheType */
    int    row_bytes, row_scales;   /* quantized row layout (kvq_row_layout) */
    size_t block_bytes;      /* bytes of one block in each of k/v (or kq/vq) */
    float *k, *v;            /* F32 storage, or NULL */
    tn_i8 *kq, *vq;          /* quantized storage, or NULL */
    float *ks, *vs;          /* quantized scales */
    int   *ref;              /* reference count per block */
    int   *prev, *next;      /* free list links (-1 ends), valid while ref == 0 */
    int    free_head, free_tail;
    int    n_free;
} KvPool;

/* Creates a pool of n_blocks blocks of block_size positions (a power of two)
 * for cfg's layers and KV heads, in kv_type storage (an i4 type the head
 * size cannot hold falls back to i8, as run_state_alloc does). Storage is
 * committed lazily: a block costs memory once it is used. */
TernaryError kv_pool_create(KvPool *p, const Config *cfg, int n_blocks, int block_size, int kv_type);
void kv_pool_free(KvPool *p);

/* Takes a free block (reference count 1, its pages committed), or -1 when
 * none is free. */
int  kv_pool_alloc(KvPool *p);
/* Another holder of block b (b must be held). */
void kv_pool_ref(KvPool *p, int b);
/* Drops one reference; at 0 the block goes to the free list's tail.
 * Returns the count left. */
int  kv_pool_unref(KvPool *p, int b);

/* Points s's KV at the pool through table (blocks for positions
 * [0, n * block_size) once table holds n ids; owned by the caller). s must
 * have no KV of its own (run_state_alloc_ex with skip_kv_cache). */
void kv_pool_attach(const KvPool *p, RunState *s, const int *table);

/* Bytes one position costs in the pool (K + V, all layers). */
size_t kv_pool_bytes_per_pos(const KvPool *p);

#endif /* TN_KV_POOL_H */
