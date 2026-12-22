/*
 * kv_cache/kv_pool.c — see kv_cache/kv_pool.h.
 */
#include "kv_cache/kv_pool.h"
#include "core/log.h"
#include "kv_cache/kv_quant_ops.h"
#include "memory/aligned_alloc.h"
#include "memory/file_backed.h"
#include "memory/safe_alloc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <xtc.h>
#include <xtc_prob.h>

/* kv_pool_on_evict's state: the callback, a mark per block, and scratch
 * for one chain. A block's mark: 0 none; DM_PASSED its chain went to fn
 * (or a longer one holding it was demoted); DM_LEAF also the last block
 * of a demoted chain, so a hit on it is a wasted write (wasted). */
enum { DM_PASSED = 1, DM_LEAF = 2 };
struct KvPoolEvict {
    KvPoolChainFn  fn;
    void          *ud;
    unsigned char *demoted;   /* [n_blocks] */
    int           *table;     /* [n_blocks] */
    int           *tokens;    /* [n_blocks][block_size] */
};

static void kv_pool_evict_free(struct KvPoolEvict *ev) {
    if (!ev) return;
    free(ev->demoted);
    free(ev->table);
    free(ev->tokens);
    free(ev);
}

void kv_pool_free(KvPool *p) {
    if (!p) return;
    if (p->file.base) {
        file_backed_free(&p->file);   /* the storage arrays point into it */
    } else {
        tn_aligned_free(p->k);  tn_aligned_free(p->v);
        tn_aligned_free(p->kq); tn_aligned_free(p->vq);
        tn_aligned_free(p->ks); tn_aligned_free(p->vs);
    }
    free(p->ref); free(p->prev); free(p->next); free(p->touched);
    free(p->cached); free(p->hash); free(p->key);
    free(p->parent); free(p->parent_gen); free(p->gen);
    free(p->tokens); free(p->hnext); free(p->bucket);
    free(p->events); free(p->ev_tokens);
    free(p->admitted);
    free(p->layer_off);
    xtc_bloom_destroy(p->seen);
    kv_pool_evict_free(p->evict);
    memset(p, 0, sizeof(*p));
}

/* Bytes of one storage array of n_blocks x per_block, rounded up to the
 * SIMD alignment; 0 when it overflows or is absurd for RAM (on_disk 0). */
static size_t array_bytes(int n_blocks, size_t per_block, int on_disk) {
    size_t total;
    if (tn_size_mul_overflow((size_t)n_blocks, per_block, &total) ||
        (!on_disk && tn_alloc_too_large(total, 1)) || total > SIZE_MAX - TN_SIMD_ALIGN)
        return 0;
    return (total + (TN_SIMD_ALIGN - 1)) & ~(size_t)(TN_SIMD_ALIGN - 1);
}

/* The pool's storage: n arrays of the given sizes, each lazily zeroed, on
 * the heap, or carved from one file-backed mapping in dir (--kv-offload),
 * as run_state's kv_offload_carve does for a contiguous cache. */
static TernaryError pool_storage(KvPool *p, const char *dir, const size_t *sizes, void **out, int n) {
    if (!dir) {
        for (int i = 0; i < n; i++) {
            out[i] = tn_aligned_calloc(sizes[i], 1, TN_SIMD_ALIGN);
            if (!out[i]) return TN_ERR_OOM;
        }
        return TN_OK;
    }
    size_t total = 0;
    for (int i = 0; i < n; i++) {
        if (total + sizes[i] < total) return TN_ERR_OOM;
        total += sizes[i];
    }
    tn_i64 disk = file_backed_free_space(dir);
    if (disk >= 0 && (tn_i64)total > disk) {
        DLOG_ERROR("[kv-offload] the KV pool needs {:.1} GiB in {}, only {:.1} GiB free",
                   (double)total / 1073741824.0, dir, (double)disk / 1073741824.0);
        return TN_ERR_OOM;
    }
    TernaryError e = file_backed_alloc(&p->file, dir, total);
    if (e != TN_OK) return e;
    size_t off = 0;
    for (int i = 0; i < n; i++) {
        out[i] = (char *)p->file.base + off;
        off += sizes[i];
    }
    return TN_OK;
}

TernaryError kv_pool_create(KvPool *p, const Config *cfg, const KvPoolSpec *spec) {
    return kv_pool_create_shaped(p, cfg, spec, NULL);
}

void kv_pool_shape_for(const Config *cfg, const MoEConfig *mc, KvPoolSpec *spec,
                       KvPoolShape *shape) {
    if (mc && mc->has_qk_norm) {
        /* Wide heads: each layer's own KV heads at its own width (Gemma 4's
         * attn_head_dim_swa; q3_pool_row). */
        spec->kv_type = KV_TYPE_F32;
        spec->head_dim = mc->attn_head_dim;
        shape->head_dim_swa = mc->attn_head_dim_swa;
        return;
    }
    if (mc && mc->has_linear_attn) {
        /* Qwen3.5: F32 rows of attn_head_dim for its full-attention layers
         * (q35_k_row; the linear-attention state stays per slot). */
        spec->kv_type = KV_TYPE_F32;
        spec->head_dim = mc->attn_head_dim;
        shape->n_layers = q35_full_layers(mc, cfg->n_layers);
        return;
    }
    if (!mc || !mc->has_mla) return;
    spec->kv_type = KV_TYPE_F32;
    if (mc->mla_absorbed) {
        spec->head_dim = mc->kv_lora_rank + mc->qk_rope_head_dim;
        shape->n_kv_heads = 1;
        shape->k_only = 1;
    } else {
        /* The rope key takes a K/V row (mla_rope_row): rows of dim / n_heads
         * floats, or of the rope key's width when it is wider. */
        const int hd = config_head_dim(cfg);
        spec->head_dim = mc->qk_rope_head_dim > hd ? mc->qk_rope_head_dim : hd;
        shape->n_kv_heads = cfg->n_kv_heads + 1;
    }
}

TernaryError kv_pool_create_shaped(KvPool *p, const Config *cfg, const KvPoolSpec *spec,
                                   const KvPoolShape *shape) {
    memset(p, 0, sizeof(*p));
    const KvPoolShape cfg_shape = { 0, 0, 0, 0 };
    const KvPoolShape *sh = shape ? shape : &cfg_shape;
    if (!cfg || !spec || spec->head_dim < 0 || spec->n_blocks < 1 || spec->block_size < 1 ||
        (spec->block_size & (spec->block_size - 1)) || sh->n_layers < 0 || sh->n_kv_heads < 0 ||
        (sh->k_only && spec->kv_type != KV_TYPE_F32) ||
        (sh->head_dim_swa > 0 && (spec->kv_type != KV_TYPE_F32 || sh->n_kv_heads > 0)))
        return TN_ERR_INVALID_ARGS;
    const int n_blocks = spec->n_blocks, block_size = spec->block_size;
    /* Gemma 4's layers from kv_layers on read an earlier layer's rows
     * (config_kv_source), so only the first kv_layers have any. */
    const int cfg_layers = cfg->kv_layers > 0 ? cfg->kv_layers : cfg->n_layers;
    const int n_layers = sh->n_layers > 0 ? sh->n_layers : cfg_layers;
    const int n_heads = sh->n_kv_heads > 0 ? sh->n_kv_heads : cfg->n_kv_heads;
    int kv_type = spec->kv_type;
    int hd = spec->head_dim ? spec->head_dim : config_head_dim(cfg);
    p->n_blocks = n_blocks;
    p->block_size = block_size;
    while ((1 << p->block_shift) < block_size) p->block_shift++;
    p->rows_per_block = (size_t)n_layers * (size_t)n_heads * (size_t)block_size;
    p->head_dim = hd;
    p->n_kv_heads = n_heads;
    p->k_only = sh->k_only != 0;
    /* Step 1: the row format, as run_state_alloc_ex picks it. */
    if (kv_type != KV_TYPE_F32 &&
        kvq_row_layout((KVCacheType)kv_type, hd, &p->row_bytes, &p->row_scales) != 0) {
        kv_type = KV_TYPE_I8;
        kvq_row_layout(KV_TYPE_I8, hd, &p->row_bytes, &p->row_scales);
    }
    p->kv_type = kv_type;
    /* Step 2: where each layer's rows start in a block (F32), then the
     * storage, one array per K/V (and scales). */
    const int on_disk = spec->offload_dir != NULL, quant = kv_type != KV_TYPE_F32;
    if (!quant) {
        p->layer_off = (size_t *)calloc((size_t)n_layers + 1, sizeof(size_t));
        if (!p->layer_off) return TN_ERR_OOM;
        size_t rows = 0;
        for (int l = 0; l < n_layers; l++) {
            const int hl = sh->n_kv_heads > 0 ? n_heads : config_layer_kv_heads(cfg, l);
            const int wl = config_layer_head_dim(cfg, hd, sh->head_dim_swa, l);
            p->layer_off[l + 1] = p->layer_off[l] + (size_t)hl * (size_t)block_size * (size_t)wl;
            rows += (size_t)hl * (size_t)block_size;
        }
        p->rows_per_block = rows;
    }
    p->block_bytes = quant ? p->rows_per_block * (size_t)p->row_bytes
                           : p->layer_off[n_layers] * sizeof(float);
    size_t sc = p->rows_per_block * (size_t)p->row_scales * sizeof(float);
    size_t sizes[4] = { array_bytes(n_blocks, p->block_bytes, on_disk),
                        array_bytes(n_blocks, p->block_bytes, on_disk),
                        quant ? array_bytes(n_blocks, sc, on_disk) : 1,
                        quant ? array_bytes(n_blocks, sc, on_disk) : 1 };
    void *arr[4] = { NULL, NULL, NULL, NULL };
    const int n_arr = spec->no_storage ? 0 : quant ? 4 : p->k_only ? 1 : 2;
    TernaryError e = n_arr == 0 ? TN_OK
                   : sizes[0] && sizes[2] ? pool_storage(p, spec->offload_dir, sizes, arr, n_arr)
                                          : TN_ERR_OOM;
    p->on_disk = on_disk;
    if (quant) {
        p->kq = (tn_i8 *)arr[0]; p->vq = (tn_i8 *)arr[1];
        p->ks = (float *)arr[2]; p->vs = (float *)arr[3];
    } else {
        p->k = (float *)arr[0];  p->v = (float *)arr[1];
    }
    if (e != TN_OK) {   /* kv_pool_free releases what was allocated */
        kv_pool_free(p);
        return e;
    }
    /* Step 3: every block free, in id order. */
    size_t nb = (size_t)n_blocks;
    p->ref = (int *)calloc(nb, sizeof(int));
    p->touched = (unsigned char *)calloc(nb, 1);
    p->prev = (int *)malloc(nb * sizeof(int));
    p->next = (int *)malloc(nb * sizeof(int));
    /* Step 4: the prefix cache's per-block key and its hash chains. */
    unsigned n_bucket = 1;
    while (n_bucket < nb && n_bucket < (1u << 30)) n_bucket <<= 1;
    p->mask = n_bucket - 1;
    p->cached = (unsigned char *)calloc(nb, 1);
    p->hash = (uint64_t *)calloc(nb, sizeof(uint64_t));
    p->key = (KvKey *)calloc(nb, sizeof(KvKey));
    p->parent = (int *)calloc(nb, sizeof(int));
    p->parent_gen = (int *)calloc(nb, sizeof(int));
    p->gen = (int *)calloc(nb, sizeof(int));
    p->tokens = (int *)calloc(nb * (size_t)block_size, sizeof(int));
    p->hnext = (int *)malloc(nb * sizeof(int));
    p->bucket = (int *)malloc((size_t)n_bucket * sizeof(int));
    if (!p->ref || !p->touched || !p->prev || !p->next || !p->cached || !p->hash || !p->key ||
        !p->parent || !p->parent_gen || !p->gen || !p->tokens || !p->hnext || !p->bucket) {
        kv_pool_free(p);
        return TN_ERR_OOM;
    }
    for (unsigned i = 0; i < n_bucket; i++) p->bucket[i] = -1;
    for (int b = 0; b < n_blocks; b++) {
        p->prev[b] = b - 1;
        p->next[b] = b + 1 < n_blocks ? b + 1 : -1;
    }
    p->head[0] = 0;
    p->tail[0] = n_blocks - 1;
    p->head[1] = p->tail[1] = p->head[2] = p->tail[2] = -1;
    p->n_list[0] = p->n_free = n_blocks;
    p->keep_cached = n_blocks;
    return TN_OK;
}

/* The free list block b is on (b free): plain, the LRU, or probation. */
static int list_of(const KvPool *p, int b) {
    if (!p->cached[b]) return 0;
    return p->seen && !p->admitted[b] ? 2 : 1;
}

static void list_remove(KvPool *p, int l, int b) {
    if (p->prev[b] >= 0) p->next[p->prev[b]] = p->next[b]; else p->head[l] = p->next[b];
    if (p->next[b] >= 0) p->prev[p->next[b]] = p->prev[b]; else p->tail[l] = p->prev[b];
    p->prev[b] = p->next[b] = -1;
    p->n_list[l]--;
    p->n_free--;
}

static void list_push_back(KvPool *p, int l, int b) {
    p->prev[b] = p->tail[l];
    p->next[b] = -1;
    if (p->tail[l] >= 0) p->next[p->tail[l]] = b; else p->head[l] = b;
    p->tail[l] = b;
    p->n_list[l]++;
    p->n_free++;
}

static void list_push_front(KvPool *p, int l, int b) {
    p->next[b] = p->head[l];
    p->prev[b] = -1;
    if (p->head[l] >= 0) p->prev[p->head[l]] = b; else p->tail[l] = b;
    p->head[l] = b;
    p->n_list[l]++;
    p->n_free++;
}

/* Faults in block b's pages, so a decode step never takes first-touch
 * faults inside attention (as run_state_kv_reserve does for a slot). */
static void block_commit(KvPool *p, int b) {
    if (p->on_disk) return;   /* the page cache decides (as run_state_kv_reserve) */
    if (!p->k && !p->kq) return;   /* no storage (KvPoolSpec.no_storage) */
    size_t off = (size_t)b * p->block_bytes;
    if (p->k) {
        tn_mem_commit((char *)p->k + off, p->block_bytes);
        if (p->v) tn_mem_commit((char *)p->v + off, p->block_bytes);
        return;
    }
    size_t sc = p->rows_per_block * (size_t)p->row_scales * sizeof(float);
    tn_mem_commit(p->kq + off, p->block_bytes);
    tn_mem_commit(p->vq + off, p->block_bytes);
    tn_mem_commit((char *)p->ks + (size_t)b * sc, sc);
    tn_mem_commit((char *)p->vs + (size_t)b * sc, sc);
}

/* Appends an event (when events are on). A full ring drops its oldest
 * event, counted in events_lost; the stored event's tokens live in the
 * same ring slot. */
static void event_add(KvPool *p, int kind, int b) {
    if (!p->events) return;
    if (p->ev_n == p->ev_cap) {
        p->ev_head = (p->ev_head + 1) % p->ev_cap;
        p->ev_n--;
        p->events_lost++;
    }
    int i = (p->ev_head + p->ev_n++) % p->ev_cap;
    KvPoolEvent *e = &p->events[i];
    memset(e, 0, sizeof(*e));
    e->kind = kind;
    e->first_token = -1;
    if (kind == KV_EVENT_CLEARED) return;
    e->hash = p->hash[b];
    if (kind != KV_EVENT_STORED) return;
    int up = p->parent[b];
    e->parent_hash = up >= 0 ? p->hash[up] : 0;
    e->key = p->key[b];
    if (p->ev_session) snprintf(e->session, sizeof(e->session), "%s", p->ev_session);
    e->first_token = i * p->block_size;
    memcpy(p->ev_tokens + (size_t)e->first_token, p->tokens + (size_t)b * (size_t)p->block_size,
           (size_t)p->block_size * sizeof(int));
}

/* Takes block b out of its hash chain. */
static void unregister(KvPool *p, int b) {
    event_add(p, KV_EVENT_REMOVED, b);
    int *link = &p->bucket[p->hash[b] & p->mask];
    while (*link != b) link = &p->hnext[*link];
    *link = p->hnext[b];
    p->cached[b] = 0;
}

static int chain_of(const KvPool *p, int leaf, int *table, int *tokens);

/* Cached block b is about to be handed out again: the chain ending at it
 * goes to the evict callback, unless it was passed or demoted already (b,
 * then the blocks before it, leave in turn: the cached free list frees a
 * sequence's tail first). shortcut: a block evicted while a registered
 * block still extends it passes only the chain up to it; the longer one
 * goes stale with it (its link names b's old generation). */
static void demote(KvPool *p, int b) {
    struct KvPoolEvict *ev = p->evict;
    if (ev->demoted[b]) return;
    const int n = chain_of(p, b, ev->table, ev->tokens);
    if (n <= 0) return;
    ev->fn(ev->ud, ev->table, n, ev->tokens, p->key[b]);
    for (int i = 0; i < n; i++) ev->demoted[ev->table[i]] = DM_PASSED;
}

int kv_pool_alloc(KvPool *p) {
    int h = p->head[0];
    /* A cached block to evict comes off probation first. */
    int cached_l = p->n_list[2] ? 2 : 1;
    int n_cached = p->n_list[1] + p->n_list[2];
    int l = h >= 0 && (p->touched[h] || n_cached <= p->keep_cached) ? 0 : cached_l;
    if (p->n_list[l] == 0) l = l ? 0 : cached_l;
    int b = p->head[l];
    if (b < 0) return -1;
    list_remove(p, l, b);
    if (p->cached[b]) {
        if (p->evict) demote(p, b);
        unregister(p, b);
        p->evictions++;
    }
    if (p->evict) p->evict->demoted[b] = 0;
    p->allocs++;
    p->gen[b]++;               /* its old children no longer name it */
    p->ref[b] = 1;
    p->touched[b] = 1;
    block_commit(p, b);
    return b;
}

void kv_pool_ref(KvPool *p, int b) { p->ref[b]++; }

int kv_pool_unref(KvPool *p, int b) {
    if (--p->ref[b] > 0) return p->ref[b];
    int l = list_of(p, b);
    if (l) list_push_back(p, l, b);
    else list_push_front(p, 0, b);
    return 0;
}

int kv_pool_unref_last(KvPool *p, int b) {
    if (--p->ref[b] > 0) return p->ref[b];
    list_push_back(p, list_of(p, b), b);
    return 0;
}

void kv_pool_copy_block(KvPool *p, int src, int dst) {
    const size_t bb = p->block_bytes, s0 = (size_t)src * bb, d0 = (size_t)dst * bb;
    if (p->k) {
        memcpy((char *)p->k + d0, (const char *)p->k + s0, bb);
        if (p->v) memcpy((char *)p->v + d0, (const char *)p->v + s0, bb);
        return;
    }
    if (!p->kq) return;   /* no storage (KvPoolSpec.no_storage) */
    const size_t sc = p->rows_per_block * (size_t)p->row_scales * sizeof(float);
    memcpy(p->kq + d0, p->kq + s0, bb);
    memcpy(p->vq + d0, p->vq + s0, bb);
    memcpy((char *)p->ks + (size_t)dst * sc, (const char *)p->ks + (size_t)src * sc, sc);
    memcpy((char *)p->vs + (size_t)dst * sc, (const char *)p->vs + (size_t)src * sc, sc);
}

uint64_t kv_pool_hash(uint64_t parent_hash, const int *tokens, int n, KvKey key) {
    /* FNV-1a over the key's words, then a splitmix64 finish. */
    uint64_t h = 0xcbf29ce484222325ULL;
    h = (h ^ parent_hash) * 0x100000001b3ULL;
    h = (h ^ key.lora) * 0x100000001b3ULL;
    h = (h ^ key.salt) * 0x100000001b3ULL;
    h = (h ^ key.steer) * 0x100000001b3ULL;
    if (key.dev) h = (h ^ key.dev) * 0x100000001b3ULL;
    for (int i = 0; i < n; i++) h = (h ^ (uint64_t)(uint32_t)tokens[i]) * 0x100000001b3ULL;
    h ^= h >> 30; h *= 0xbf58476d1ce4e5b9ULL;
    h ^= h >> 27; h *= 0x94d049bb133111ebULL;
    return h ^ (h >> 31);
}

/* 1 when registered block b's key is (parent at its current generation,
 * tokens, key). */
static int key_equal(const KvPool *p, int b, int parent, const int *tokens, KvKey key) {
    if (p->parent[b] != parent || !kv_key_equal(p->key[b], key)) return 0;
    if (parent >= 0 && p->parent_gen[b] != p->gen[parent]) return 0;
    return memcmp(p->tokens + (size_t)b * (size_t)p->block_size, tokens,
                  (size_t)p->block_size * sizeof(int)) == 0;
}

int kv_pool_lookup(const KvPool *p, int parent, uint64_t h, const int *tokens, KvKey key) {
    for (int b = p->bucket[h & p->mask]; b >= 0; b = p->hnext[b])
        if (p->hash[b] == h && key_equal(p, b, parent, tokens, key)) return b;
    return -1;
}

/* Admit on second hit: registered block b was seen a second time, so it
 * ages in the LRU from now on (a free one moves off probation). */
static void admit(KvPool *p, int b) {
    if (!p->seen || p->admitted[b]) return;
    if (p->ref[b] == 0) list_remove(p, 2, b);
    p->admitted[b] = 1;
    if (p->ref[b] == 0) list_push_back(p, 1, b);
}

/* Admit on second hit, at a registration: whether hash h was registered
 * before (and since the filter last started over), remembering it now. */
static int seen_before(KvPool *p, uint64_t h) {
    if (xtc_bloom_maybe_contains(p->seen, &h, sizeof(h))) return 1;
    if (++p->seen_n > p->seen_cap) {
        /* Full: start over (a failed create keeps the old filter, which
         * then answers "seen" more often: closer to the plain LRU). */
        xtc_bloom_t *fresh = NULL;
        if (xtc_bloom_create((size_t)p->seen_cap, 0.01, &fresh) == XTC_OK) {
            xtc_bloom_destroy(p->seen);
            p->seen = fresh;
        }
        p->seen_n = 1;
    }
    xtc_bloom_add(p->seen, &h, sizeof(h));
    return 0;
}

void kv_pool_take(KvPool *p, int b) {
    if (p->evict && p->evict->demoted[b] == DM_LEAF) {   /* demoted, then wanted again */
        p->evict->demoted[b] = DM_PASSED;
        p->demote_wasted++;
    }
    if (p->ref[b] == 0) list_remove(p, list_of(p, b), b);
    p->ref[b]++;
    admit(p, b);   /* a hit */
}

void kv_pool_register(KvPool *p, int b, int parent, uint64_t h, const int *tokens, KvKey key) {
    if (p->cached[b]) return;
    int twin = kv_pool_lookup(p, parent, h, tokens, key);
    if (twin >= 0) {   /* another sequence computed the same block */
        admit(p, twin);
        return;
    }
    if (p->seen) p->admitted[b] = (unsigned char)seen_before(p, h);
    p->cached[b] = 1;
    p->hash[b] = h;
    p->key[b] = key;
    p->parent[b] = parent;
    p->parent_gen[b] = parent >= 0 ? p->gen[parent] : 0;
    memcpy(p->tokens + (size_t)b * (size_t)p->block_size, tokens, (size_t)p->block_size * sizeof(int));
    unsigned i = (unsigned)(h & p->mask);
    p->hnext[b] = p->bucket[i];
    p->bucket[i] = b;
    event_add(p, KV_EVENT_STORED, b);
}

void kv_pool_forget_all(KvPool *p) {
    int any = 0;
    for (int b = 0; p->events && b < p->n_blocks && !any; b++) any = p->cached[b];
    if (any) event_add(p, KV_EVENT_CLEARED, -1);
    for (int b = 0; b < p->n_blocks; b++) {
        if (!p->cached[b]) continue;
        if (p->ref[b] == 0) list_remove(p, list_of(p, b), b);
        p->cached[b] = 0;
        p->gen[b]++;
        if (p->ref[b] == 0) list_push_back(p, 0, b);   /* now a plain free block */
    }
    for (unsigned i = 0; i <= p->mask; i++) p->bucket[i] = -1;
}

int kv_pool_admit_second(KvPool *p) {
    if (p->seen) return 0;
    long long cap = 4LL * p->n_blocks;
    p->admitted = (unsigned char *)calloc((size_t)p->n_blocks, 1);
    if (!p->admitted || xtc_bloom_create((size_t)cap, 0.01, &p->seen) != XTC_OK) {
        free(p->admitted);
        p->admitted = NULL;
        p->seen = NULL;
        return -1;
    }
    p->seen_cap = cap;
    p->seen_n = 0;
    return 0;
}

void kv_pool_keep(KvPool *p, int b) {
    if (p->cached[b]) admit(p, b);
}

int kv_pool_longest_child(const KvPool *p, int parent, const int *tokens, int n, KvKey key,
                          int *m) {
    /* shortcut: a scan of every block, a few thousand compares at a hit's start; a child
     * list per block when pools of 100k+ blocks make it show. */
    int best = -1, most = 0;
    for (int b = 0; b < p->n_blocks && n > 0; b++) {
        if (!p->cached[b] || p->parent[b] != parent || !kv_key_equal(p->key[b], key)) continue;
        if (parent >= 0 && p->parent_gen[b] != p->gen[parent]) continue;
        const int *t = p->tokens + (size_t)b * (size_t)p->block_size;
        int k = 0;
        while (k < n && t[k] == tokens[k]) k++;
        if (k > most) { best = b; most = k; }
    }
    *m = most;
    return best;
}

int kv_pool_reclaim(KvPool *p, int b, int gen) {
    if (b < 0 || b >= p->n_blocks || p->ref[b] != 0 || p->cached[b] || p->gen[b] != gen) return 0;
    list_remove(p, 0, b);
    p->ref[b] = 1;
    return 1;
}

/* 1 when registered block b's parent link is live: no parent, or a
 * registered parent at the generation b was registered under. */
static int parent_live(const KvPool *p, int b) {
    int up = p->parent[b];
    return up < 0 || (p->cached[up] && p->parent_gen[b] == p->gen[up]);
}

/* Fills table[0..) with leaf's chain, first block first, and tokens with
 * its ids. Returns the chain's length, or 0 when a link is stale. */
static int chain_of(const KvPool *p, int leaf, int *table, int *tokens) {
    int n = 0;
    for (int b = leaf; b >= 0 && n < p->n_blocks; b = p->parent[b]) {
        if (!p->cached[b] || !parent_live(p, b)) return 0;
        table[n++] = b;
    }
    for (int i = 0; i < n / 2; i++) {
        int t = table[i];
        table[i] = table[n - 1 - i];
        table[n - 1 - i] = t;
    }
    const size_t bs = (size_t)p->block_size;
    for (int i = 0; i < n; i++)
        memcpy(tokens + (size_t)i * bs, p->tokens + (size_t)table[i] * bs, bs * sizeof(int));
    return n;
}

int kv_pool_each_chain(const KvPool *p, KvPoolChainFn fn, void *ud) {
    const size_t nb = (size_t)p->n_blocks;
    unsigned char *extended = (unsigned char *)calloc(nb, 1);
    int *table = (int *)malloc(nb * sizeof(int));
    int *tokens = (int *)malloc(nb * (size_t)p->block_size * sizeof(int));
    int visited = -1;
    if (extended && table && tokens) {
        /* A block some live registered block names as its parent is not
         * the end of a chain. */
        for (int b = 0; b < p->n_blocks; b++)
            if (p->cached[b] && p->parent[b] >= 0 && parent_live(p, b)) extended[p->parent[b]] = 1;
        visited = 0;
        for (int b = 0; b < p->n_blocks; b++) {
            if (!p->cached[b] || extended[b]) continue;
            int n = chain_of(p, b, table, tokens);
            if (n > 0) {
                fn(ud, table, n, tokens, p->key[b]);
                visited++;
            }
        }
    }
    free(extended);
    free(table);
    free(tokens);
    return visited;
}

void kv_pool_attach(const KvPool *p, RunState *s, const int *table) {
    s->kv_type = p->kv_type;
    s->kv_row_bytes = p->row_bytes;
    s->kv_row_scales = p->row_scales;
    s->key_cache = p->k;     s->value_cache = p->v;
    s->key_cache_q = p->kq;  s->value_cache_q = p->vq;
    s->key_scale = p->ks;    s->value_scale = p->vs;
    s->kv_table = table;
    s->kv_block_shift = p->block_shift;
    s->kv_layer_off = p->layer_off;
    s->kv_block_floats = p->kv_type == KV_TYPE_F32 ? p->block_bytes / sizeof(float) : 0;
    s->kv_rows_per_block = p->rows_per_block;
    s->kv_row_floats = p->head_dim;
}

int kv_pool_each_block(const KvPool *p, KvPoolBlockFn fn, void *ud) {
    int n = 0;
    for (int b = 0; b < p->n_blocks; b++) {
        if (!p->cached[b]) continue;
        int up = p->parent[b];
        fn(ud, p->hash[b], up >= 0 && parent_live(p, b) ? p->hash[up] : 0, p->key[b]);
        n++;
    }
    return n;
}

int kv_pool_events_enable(KvPool *p, int cap) {
    free(p->events);
    free(p->ev_tokens);
    p->events = NULL;
    p->ev_tokens = NULL;
    p->ev_cap = p->ev_head = p->ev_n = 0;
    if (cap <= 0) return 0;
    p->events = (KvPoolEvent *)calloc((size_t)cap, sizeof(KvPoolEvent));
    p->ev_tokens = (int *)calloc((size_t)cap * (size_t)p->block_size, sizeof(int));
    if (!p->events || !p->ev_tokens) {
        free(p->events);
        free(p->ev_tokens);
        p->events = NULL;
        p->ev_tokens = NULL;
        return -1;
    }
    p->ev_cap = cap;
    return 0;
}

int kv_pool_take_events(KvPool *p, KvPoolEventFn fn, void *ud) {
    int n = p->ev_n;
    for (int k = 0; k < n; k++) {
        const KvPoolEvent *e = &p->events[(p->ev_head + k) % p->ev_cap];
        fn(ud, e, e->first_token >= 0 ? p->ev_tokens + e->first_token : NULL);
    }
    p->ev_head = p->ev_n = 0;
    return n;
}

size_t kv_pool_bytes_per_pos(const KvPool *p) {
    if (p->kv_type == KV_TYPE_F32)
        return (p->k_only ? 1 : 2) * p->block_bytes / (size_t)p->block_size;
    const size_t row = (size_t)p->row_bytes + (size_t)p->row_scales * sizeof(float);
    return (p->k_only ? 1 : 2) * row * (p->rows_per_block / (size_t)p->block_size);
}

/* The first block in eviction order (kv_pool_alloc's: probation, then
 * the LRU, from its head) that is cached, free and not demoted, and
 * whose chain is live; *at its index in that order. */
static int demote_candidate(const KvPool *p, int *table, int *tokens, int *n, int *at) {
    const int lists[2] = { 2, 1 };
    *at = 0;
    for (int li = 0; li < 2; li++)
        for (int b = p->head[lists[li]]; b >= 0; b = p->next[b], (*at)++) {
            if (p->evict->demoted[b]) continue;
            *n = chain_of(p, b, table, tokens);
            if (*n > 0) return b;
        }
    return -1;
}

int kv_pool_demote_next(const KvPool *p, int *table, int *tokens, KvKey *key, int *dist) {
    int n = 0, at = 0;
    if (!p->evict) return 0;
    const int b = demote_candidate(p, table, tokens, &n, &at);
    if (b < 0) return 0;
    *key = p->key[b];
    /* kv_pool_alloc first takes list 0's used blocks (freed to its front),
     * then evicts while more blocks are cached than keep_cached, then takes
     * list 0's never-used ones, then evicts the rest. */
    int used = 0;
    for (int f = p->head[0]; f >= 0 && p->touched[f]; f = p->next[f]) used++;
    const int over = p->n_list[1] + p->n_list[2] - p->keep_cached;
    *dist = used + at + (at >= over ? p->n_list[0] - used : 0);
    return n;
}

int kv_pool_chain_live(const KvPool *p, const int *table, const int *gen, int n) {
    for (int i = 0; i < n; i++)
        if (p->gen[table[i]] != gen[i] || !p->cached[table[i]]) return 0;
    return 1;
}

void kv_pool_set_demoted(KvPool *p, const int *table, int n, int written) {
    if (!p->evict || n <= 0) return;
    for (int i = 0; i < n; i++)
        if (!p->evict->demoted[table[i]]) p->evict->demoted[table[i]] = DM_PASSED;
    if (written) p->evict->demoted[table[n - 1]] = DM_LEAF;
}

int kv_pool_on_evict(KvPool *p, KvPoolChainFn fn, void *ud) {
    const size_t nb = (size_t)p->n_blocks;
    struct KvPoolEvict *ev = (struct KvPoolEvict *)calloc(1, sizeof(*ev));
    if (ev) {
        ev->demoted = (unsigned char *)calloc(nb, 1);
        ev->table = (int *)malloc(nb * sizeof(int));
        ev->tokens = (int *)malloc(nb * (size_t)p->block_size * sizeof(int));
    }
    if (!ev || !ev->demoted || !ev->table || !ev->tokens) {
        kv_pool_evict_free(ev);
        return -1;
    }
    ev->fn = fn;
    ev->ud = ud;
    kv_pool_evict_free(p->evict);
    p->evict = ev;
    return 0;
}
