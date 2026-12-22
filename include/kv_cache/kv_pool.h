#ifndef TN_KV_POOL_H
#define TN_KV_POOL_H

/*
 * kv_cache/kv_pool — a paged KV cache shared by every sequence (ROADMAP
 * Stage 3.3a, 2026-11-17).
 *
 * The pool holds n_blocks blocks of block_size positions of K and V for
 * every layer and KV head of the generic dense/GQA cache, as F32 or as
 * quantized rows (--kv-type i8/i4, the same row format as a contiguous
 * RunState), or of Qwen3's wide-head cache (F32 rows of attn_head_dim,
 * 2026-11-17), or, F32, of the caches the spec shapes (2026-12-03, ROADMAP
 * 3.3: Qwen3.5's full-attention layers, MLA's latent or its K/V and rope
 * key). A sequence owns a block table (block ids, position p in
 * table[p / block_size]); a RunState attached to the pool
 * (kv_pool_attach) reads and writes its KV through that table, so the
 * attention code addresses a row with kv_row() whichever layout the state
 * has.
 *
 * Block layout: block b holds rows_per_block = n_layers x n_kv_heads x
 * block_size rows (the spec's shape, else cfg's, whose n_layers is
 * Config.kv_layers when set), ordered [layer][kv_head][position in block],
 * so one head's positions inside a block are contiguous, as in the contiguous
 * cache. Row r's F32 data is at k + r * head_dim; quantized data at
 * kq + r * row_bytes and its scales at ks + r * row_scales. Gemma 4's wide
 * heads keep each layer's own KV heads at its own width instead, from
 * layer_off[layer] floats into the block (KvPoolShape.head_dim_swa).
 *
 * Each block has a reference count (kv_pool_ref / kv_pool_unref). A block
 * whose count drops to 0 is free: one that holds no registered prefix
 * (below) goes to the front of the plain free list, to be used again
 * first (its pages are warm); a registered one to the back of the cached
 * list, so cached blocks age in LRU order. kv_pool_alloc takes, in order:
 * a plain block that was used before; the least recently freed cached
 * block when more than keep_cached wait; a block never used (its pages
 * not yet committed); any cached block. So the pool's resident memory is
 * the most blocks ever in use at once plus keep_cached.
 *
 * Block prefix cache (ROADMAP 3.3b). A full block can be registered under
 * its key: the block before it in the sequence (and that block's
 * generation), its block_size token ids and the request's KvKey (adapter,
 * cache_salt, steering: kv_cache/kv_key.h). Lookup goes by a chained hash
 * of those (parent hash, tokens, KvKey), and a hit is checked against the
 * whole key, so a hash collision never returns another prefix's KV. A registered block
 * that is freed stays findable until kv_pool_alloc hands it out again
 * (oldest freed first: an LRU of cached blocks), when its registration and
 * its generation's children are dropped; kv_pool_take revives it.
 *
 * Admit on second hit (--prompt-cache-admit second, kv_pool_admit_second).
 * A registered block seen once (computed once, never read from the cache)
 * waits on its own probation list when freed, and every cached block on
 * it is handed out before any block of the LRU above. Its second sighting
 * admits it to the LRU: a hit (kv_pool_take), or a second computation of
 * the same key after it was handed out, which an xtc_bloom of the hashes
 * registered so far recognises. So a prefix many requests share stays
 * cached while one-off prompts pass through the pool.
 *
 * Not thread-safe: the batch core's boundary owns the pool.
 */

#include "core/config.h"
#include "core/error.h"
#include "core/moe_config.h"
#include "core/run_state.h"
#include "kv_cache/kv_key.h"
#include "memory/file_backed.h"
#include <stddef.h>
#include <stdint.h>

typedef struct {
    int    n_blocks;
    int    block_size;       /* positions per block, a power of two */
    int    block_shift;      /* log2(block_size) */
    size_t rows_per_block;   /* KV layers * n_kv_heads * block_size (per layer: the sum) */
    int    head_dim;
    int    n_kv_heads;       /* the row index's heads (kv_row's n_kv_heads) */
    /* F32: layer l's rows start layer_off[l] floats into a block, [kv_head]
     * [position in block], and a block holds layer_off[n_layers] floats.
     * Uniform rows: l x n_kv_heads x block_size x head_dim. Per-layer rows
     * (KvPoolShape.head_dim_swa, Config.kv_heads_global: Gemma 4): each
     * layer's own KV heads at its own head width, which kv_row() does not
     * address (the wide-head attention's q3_pool_row does). */
    size_t *layer_off;
    int    k_only;           /* no V storage (KvPoolShape.k_only) */
    int    kv_type;          /* KVCacheType */
    int    row_bytes, row_scales;   /* quantized row layout (kvq_row_layout) */
    size_t block_bytes;      /* bytes of one block in each of k/v (or kq/vq) */
    float *k, *v;            /* F32 storage, or NULL */
    tn_i8 *kq, *vq;          /* quantized storage, or NULL */
    float *ks, *vs;          /* quantized scales */
    int   *ref;              /* reference count per block */
    int   *prev, *next;      /* free list links (-1 ends), valid while ref == 0 */
    /* [0] plain free list, [1] cached free list (LRU), [2] cached blocks
     * on probation (seen once; kv_pool_admit_second) */
    int    head[3], tail[3];
    int    n_list[3];
    int    n_free;           /* n_list[0] + n_list[1] + n_list[2] */
    int    keep_cached;      /* cached free blocks kept before a never-used one is touched */
    unsigned char *touched;  /* per block: handed out at least once */
    /* Block prefix cache, per block: registered or not, its chained hash,
     * the key it was registered under, and a generation bumped each time
     * the block is handed out again (a child's key names its parent's). */
    unsigned char *cached;
    uint64_t *hash;
    KvKey    *key;
    int   *parent, *parent_gen, *gen;
    int   *tokens;           /* [n_blocks][block_size] */
    int   *hnext, *bucket;   /* hash chains: bucket[hash & mask] -> block -> hnext */
    unsigned mask;
    long long evictions;     /* cached blocks handed out again */
    long long allocs;        /* blocks handed out (kv_pool_alloc), cached or not */
    /* Admit on second hit, when seen is set: per block, 1 once its key
     * was seen twice; the hashes registered, forgotten after seen_cap. */
    unsigned char *admitted;
    struct xtc_bloom *seen;
    long long seen_n, seen_cap;
    /* KV block events (ROADMAP 3.25), when events is set: each block
     * registered, each registered block handed out again or forgotten, and
     * kv_pool_forget_all, in order, for an external KV router (vLLM's
     * BlockStored / BlockRemoved / AllBlocksCleared). The owner drains them
     * (kv_pool_take_events) before the ring wraps; one that is not drained
     * in time is counted in events_lost. */
    struct KvPoolEvent *events;
    int   *ev_tokens;        /* [ev_cap][block_size]: a stored event's tokens */
    const char *ev_session;  /* the session the owner registers blocks for (borrowed, NULL: none) */
    int    ev_cap, ev_head, ev_n;
    long long events_lost;
    FileBacked file;         /* the storage's mapping with --kv-offload, else unused */
    int    on_disk;          /* storage in `file`: blocks are not committed up front */
    /* Demote on eviction (kv_pool_on_evict, row 3-62): before a cached
     * block is handed out again, the chain ending at it goes to evict_fn
     * once; demoted marks the chain's blocks so evicting the rest of it
     * (a prefix of what went) copies nothing again. dm_*: scratch. */
    struct KvPoolEvict *evict;
    long long demote_wasted;  /* demoted chains whose last block was taken again */
} KvPool;

/* What kv_pool_create builds: n_blocks blocks of block_size positions (a
 * power of two), rows of head_dim floats (0: dim / n_heads; Qwen3's wide
 * heads give theirs), in kv_type storage (an i4 type the head size cannot
 * hold falls back to i8, as run_state_alloc does). */
typedef struct {
    int head_dim;
    int n_blocks;
    int block_size;
    int kv_type;
    /* --kv-offload: the storage is one disk-backed mapping in this
     * directory (memory/file_backed.h), so the pool may exceed RAM and the
     * page cache keeps the hot blocks; NULL: the heap. */
    const char *offload_dir;
    /* Block ids, refcounts and the prefix cache only: no K or V storage
     * (the batch core's pool with device parts, which hold the KV of
     * the same ids themselves). Nothing may attach a RunState to it. */
    int no_storage;
} KvPoolSpec;

/* The cache's shape when it is not cfg's n_layers x n_kv_heads of K and V
 * rows (a field 0: cfg's): Qwen3.5 keeps rows for its full-attention
 * layers only; absorbed MLA one latent row per layer and position (one
 * head, K only: value_cache stays NULL); split MLA one head more for its
 * shared rope key. K only needs F32 rows. head_dim_swa > 0 (or a cfg with
 * kv_heads_global) gives each layer its own rows: config_layer_kv_heads()
 * heads of config_layer_head_dim() floats, F32 only (Gemma 4). */
typedef struct {
    int n_layers, n_kv_heads, k_only, head_dim_swa;
} KvPoolShape;

/* Creates a pool for cfg's layers and KV heads as spec says. Storage is
 * committed lazily: a block costs memory once it is used. */
TernaryError kv_pool_create(KvPool *p, const Config *cfg, const KvPoolSpec *spec);
/* The same, of the given shape (NULL: cfg's). */
TernaryError kv_pool_create_shaped(KvPool *p, const Config *cfg, const KvPoolSpec *spec,
                                   const KvPoolShape *shape);

/* The row shape a model's cache takes in the pool, as its attention code
 * addresses it through kv_row(): cfg's layers and heads (spec and shape
 * unchanged) unless mc keeps another. Absorbed MLA: one F32 [latent |
 * rope key] row per layer and position, K only; split MLA: a head more
 * than the model, whose K row holds the shared rope key; Qwen3.5: F32
 * rows of attn_head_dim for the full-attention layers only; Gemma 4's
 * wide heads (attn_head_dim_swa or per-layer KV heads): per-layer rows. */
void kv_pool_shape_for(const Config *cfg, const MoEConfig *mc, KvPoolSpec *spec,
                       KvPoolShape *shape);
void kv_pool_free(KvPool *p);

/* Takes a free block (reference count 1, its pages committed), or -1 when
 * none is free. */
int  kv_pool_alloc(KvPool *p);
/* Another holder of block b (b must be held). */
void kv_pool_ref(KvPool *p, int b);
/* Drops one reference; at 0 the block goes to the free list's tail.
 * Returns the count left. */
int  kv_pool_unref(KvPool *p, int b);
/* kv_pool_unref, but a block left free and unregistered goes to the plain
 * free list's back, handed out after every other plain one (a slot's
 * partial last block, which its next job may take back: kv_pool_reclaim). */
int  kv_pool_unref_last(KvPool *p, int b);
/* Copies block src's rows into block dst (all of its positions: the rows
 * past those a copy-on-write needs are written before anything reads
 * them). A pool without storage copies nothing. */
void kv_pool_copy_block(KvPool *p, int src, int dst);

/* The chained hash of a block: its parent's hash (0 for the first block),
 * its n token ids and the KvKey. */
uint64_t kv_pool_hash(uint64_t parent_hash, const int *tokens, int n, KvKey key);

/* The registered block with this key (parent: the sequence's block before
 * it, -1 for the first; h: kv_pool_hash of the key), or -1. */
int  kv_pool_lookup(const KvPool *p, int parent, uint64_t h, const int *tokens, KvKey key);

/* Holds block b found by kv_pool_lookup: a free one leaves the free list
 * (reference count 1), a held one gains a holder. */
void kv_pool_take(KvPool *p, int b);

/* Registers full block b (held) under its key; a no-op when a block with
 * the same key is registered already (b then stays private). */
void kv_pool_register(KvPool *p, int b, int parent, uint64_t h, const int *tokens, KvKey key);

/* Drops every registration (the blocks stay as they are). */
void kv_pool_forget_all(KvPool *p);

/* Turns on admit on second hit (above). Call before the first block is
 * registered. The filter remembers four pools' worth of registrations at
 * a 1% false-positive rate, then starts over. Returns 0, or -1 out of
 * memory (the pool stays as it was). */
int  kv_pool_admit_second(KvPool *p);

/* Registered block b's key will be asked for again soon (a preempted job
 * comes back for it): with admit on second hit it ages in the LRU, not on
 * probation. A no-op for a block that is not registered. */
void kv_pool_keep(KvPool *p, int b);

/* Copy-on-write of a cached prefix that ends inside a block: the
 * registered child of parent (-1: a first block) under key whose tokens
 * begin with the most of tokens[0 .. n), n below block_size, or -1 when
 * none shares even one. *m: the tokens it shares. A child registered
 * under a stale parent generation does not count. */
int  kv_pool_longest_child(const KvPool *p, int parent, const int *tokens, int n, KvKey key,
                           int *m);

/* Takes back block b, which its last holder gave up at generation gen
 * unregistered (a sequence's partial last block): 1 when it is still free
 * at that generation and not registered (no other holder has had it since,
 * so its rows are as they were), now held (reference count 1); else 0. */
int  kv_pool_reclaim(KvPool *p, int b, int gen);

/* What kv_pool_each_chain hands its callback: one registered chain, the
 * block ids from the sequence's first block (table[0..n)), its n *
 * block_size token ids and the KvKey it was registered under. */
typedef void (*KvPoolChainFn)(void *ud, const int *table, int n, const int *tokens, KvKey key);

/* Calls fn once for each registered chain that no registered block
 * extends (each cached sequence, longest form), held or free. Returns the
 * chains visited, or -1 when out of memory. */
int  kv_pool_each_chain(const KvPool *p, KvPoolChainFn fn, void *ud);

/* Calls fn with the registered chain ending at a cached block (the block
 * cache's longest form of that sequence up to it) just before
 * kv_pool_alloc hands the block out again, once per chain, unless the
 * chain was demoted (kv_pool_set_demoted): the blocks of a chain passed
 * are not passed again until each is handed out. fn runs on the
 * allocating thread and must not allocate from the pool. Returns 0, or -1
 * out of memory. */
int  kv_pool_on_evict(KvPool *p, KvPoolChainFn fn, void *ud);

/* With kv_pool_on_evict set: the next chain to demote, the first cached
 * free block in eviction order that is not demoted (kv_pool_alloc takes
 * probation's head, then the LRU's) and whose chain is live, as
 * kv_pool_each_chain hands it (table, tokens, *key), and in *dist the
 * blocks kv_pool_alloc hands out before it reaches that block, as the
 * free lists stand now (blocks freed meanwhile may bring it closer).
 * Returns its length, or 0 when there is none. */
int  kv_pool_demote_next(const KvPool *p, int *table, int *tokens, KvKey *key, int *dist);

/* 1 when every block of table[0..n) is cached and still at generation
 * gen[i] (none handed out again since gen was read from p->gen). */
int  kv_pool_chain_live(const KvPool *p, const int *table, const int *gen, int n);

/* Marks chain table[0..n) demoted: on_evict passes none of its blocks.
 * written: it went to the disk store, and a kv_pool_take of its last
 * block counts in demote_wasted (written, then wanted again in memory). */
void kv_pool_set_demoted(KvPool *p, const int *table, int n, int written);

/* Points s's KV at the pool through table (blocks for positions
 * [0, n * block_size) once table holds n ids; owned by the caller). s must
 * have no KV of its own (run_state_alloc_ex with skip_kv_cache). */
void kv_pool_attach(const KvPool *p, RunState *s, const int *table);

/* A KV block event. Stored: block `hash` (kv_pool_hash) holds `tokens`
 * after `parent_hash` (0: the first block of a sequence) under `key`.
 * Removed: block `hash` is no longer cached. Cleared: every block was
 * dropped. */
typedef enum { KV_EVENT_STORED = 1, KV_EVENT_REMOVED, KV_EVENT_CLEARED } KvEventKind;
#define KV_EVENT_SESSION_MAX 128   /* a session_id's bytes kept, NUL included (the API's limit) */
typedef struct KvPoolEvent {
    int      kind;          /* KvEventKind */
    uint64_t hash, parent_hash;
    KvKey    key;
    char     session[KV_EVENT_SESSION_MAX];   /* stored: KvPool.ev_session then, "" for none */
    int      first_token;   /* index into the ring's token store, -1 for none */
} KvPoolEvent;

/* Turns block events on with room for cap of them (and their tokens), or
 * off with cap 0. Returns 0, or -1 out of memory (events stay off). */
int  kv_pool_events_enable(KvPool *p, int cap);

/* Calls fn for each event since the last call, oldest first (tokens:
 * block_size ids for a stored one, else NULL), and empties the ring.
 * Returns the events taken. */
typedef void (*KvPoolEventFn)(void *ud, const KvPoolEvent *e, const int *tokens);
int  kv_pool_take_events(KvPool *p, KvPoolEventFn fn, void *ud);

/* Calls fn for every registered block (held or free) with its hash, its
 * parent's hash (0 for a first block) and its key. Returns the blocks. */
typedef void (*KvPoolBlockFn)(void *ud, uint64_t hash, uint64_t parent_hash, KvKey key);
int  kv_pool_each_block(const KvPool *p, KvPoolBlockFn fn, void *ud);

/* Bytes one position costs in the pool (K + V, all layers). */
size_t kv_pool_bytes_per_pos(const KvPool *p);

#endif /* TN_KV_POOL_H */
