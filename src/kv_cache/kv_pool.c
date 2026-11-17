/*
 * kv_cache/kv_pool.c — see kv_cache/kv_pool.h.
 */
#include "kv_cache/kv_pool.h"
#include "kv_cache/kv_quant_ops.h"
#include "memory/aligned_alloc.h"
#include "memory/safe_alloc.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void kv_pool_free(KvPool *p) {
    if (!p) return;
    tn_aligned_free(p->k);  tn_aligned_free(p->v);
    tn_aligned_free(p->kq); tn_aligned_free(p->vq);
    tn_aligned_free(p->ks); tn_aligned_free(p->vs);
    free(p->ref); free(p->prev); free(p->next);
    memset(p, 0, sizeof(*p));
}

/* One storage array of n_blocks x per_block bytes, lazily zeroed. */
static void *pool_array(int n_blocks, size_t per_block, int *ok) {
    size_t total;
    if (tn_size_mul_overflow((size_t)n_blocks, per_block, &total) || tn_alloc_too_large(total, 1)) {
        *ok = 0;
        return NULL;
    }
    void *a = tn_aligned_calloc(total, 1, TN_SIMD_ALIGN);
    if (!a) *ok = 0;
    return a;
}

TernaryError kv_pool_create(KvPool *p, const Config *cfg, int n_blocks, int block_size, int kv_type) {
    memset(p, 0, sizeof(*p));
    if (!cfg || n_blocks < 1 || block_size < 1 || (block_size & (block_size - 1)))
        return TN_ERR_INVALID_ARGS;
    int hd = config_head_dim(cfg);
    p->n_blocks = n_blocks;
    p->block_size = block_size;
    while ((1 << p->block_shift) < block_size) p->block_shift++;
    p->rows_per_block = (size_t)cfg->n_layers * (size_t)cfg->n_kv_heads * (size_t)block_size;
    p->head_dim = hd;
    /* Step 1: the row format, as run_state_alloc_ex picks it. */
    if (kv_type != KV_TYPE_F32 &&
        kvq_row_layout((KVCacheType)kv_type, hd, &p->row_bytes, &p->row_scales) != 0) {
        kv_type = KV_TYPE_I8;
        kvq_row_layout(KV_TYPE_I8, hd, &p->row_bytes, &p->row_scales);
    }
    p->kv_type = kv_type;
    /* Step 2: the storage, one array per K/V (and scales). */
    int ok = 1;
    if (kv_type == KV_TYPE_F32) {
        p->block_bytes = p->rows_per_block * (size_t)hd * sizeof(float);
        p->k = (float *)pool_array(n_blocks, p->block_bytes, &ok);
        p->v = (float *)pool_array(n_blocks, p->block_bytes, &ok);
    } else {
        p->block_bytes = p->rows_per_block * (size_t)p->row_bytes;
        size_t sc = p->rows_per_block * (size_t)p->row_scales * sizeof(float);
        p->kq = (tn_i8 *)pool_array(n_blocks, p->block_bytes, &ok);
        p->vq = (tn_i8 *)pool_array(n_blocks, p->block_bytes, &ok);
        p->ks = (float *)pool_array(n_blocks, sc, &ok);
        p->vs = (float *)pool_array(n_blocks, sc, &ok);
    }
    /* Step 3: every block free, in id order. */
    p->ref = (int *)calloc((size_t)n_blocks, sizeof(int));
    p->prev = (int *)malloc((size_t)n_blocks * sizeof(int));
    p->next = (int *)malloc((size_t)n_blocks * sizeof(int));
    if (!ok || !p->ref || !p->prev || !p->next) {
        kv_pool_free(p);
        return TN_ERR_OOM;
    }
    for (int b = 0; b < n_blocks; b++) {
        p->prev[b] = b - 1;
        p->next[b] = b + 1 < n_blocks ? b + 1 : -1;
    }
    p->free_head = 0;
    p->free_tail = n_blocks - 1;
    p->n_free = n_blocks;
    return TN_OK;
}

static void free_list_remove(KvPool *p, int b) {
    if (p->prev[b] >= 0) p->next[p->prev[b]] = p->next[b]; else p->free_head = p->next[b];
    if (p->next[b] >= 0) p->prev[p->next[b]] = p->prev[b]; else p->free_tail = p->prev[b];
    p->prev[b] = p->next[b] = -1;
    p->n_free--;
}

static void free_list_append(KvPool *p, int b) {
    p->prev[b] = p->free_tail;
    p->next[b] = -1;
    if (p->free_tail >= 0) p->next[p->free_tail] = b; else p->free_head = b;
    p->free_tail = b;
    p->n_free++;
}

/* Faults in block b's pages, so a decode step never takes first-touch
 * faults inside attention (as run_state_kv_reserve does for a slot). */
static void block_commit(KvPool *p, int b) {
    size_t off = (size_t)b * p->block_bytes;
    if (p->k) {
        tn_mem_commit((char *)p->k + off, p->block_bytes);
        tn_mem_commit((char *)p->v + off, p->block_bytes);
        return;
    }
    size_t sc = p->rows_per_block * (size_t)p->row_scales * sizeof(float);
    tn_mem_commit(p->kq + off, p->block_bytes);
    tn_mem_commit(p->vq + off, p->block_bytes);
    tn_mem_commit((char *)p->ks + (size_t)b * sc, sc);
    tn_mem_commit((char *)p->vs + (size_t)b * sc, sc);
}

int kv_pool_alloc(KvPool *p) {
    int b = p->free_head;
    if (b < 0) return -1;
    free_list_remove(p, b);
    p->ref[b] = 1;
    block_commit(p, b);
    return b;
}

void kv_pool_ref(KvPool *p, int b) { p->ref[b]++; }

int kv_pool_unref(KvPool *p, int b) {
    if (--p->ref[b] == 0) free_list_append(p, b);
    return p->ref[b];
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
    s->kv_rows_per_block = p->rows_per_block;
}

size_t kv_pool_bytes_per_pos(const KvPool *p) {
    size_t row = p->kv_type == KV_TYPE_F32 ? (size_t)p->head_dim * sizeof(float)
                                           : (size_t)p->row_bytes + (size_t)p->row_scales * sizeof(float);
    return 2 * row * (p->rows_per_block / (size_t)p->block_size);
}
