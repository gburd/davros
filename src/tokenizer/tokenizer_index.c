#include "tokenizer/tokenizer_index.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static uint64_t hash_bytes(const char *s, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;   /* FNV-1a */
    for (size_t i = 0; i < n; i++) h = (h ^ (unsigned char)s[i]) * 0x100000001b3ull;
    return h;
}

static uint64_t hash_u64(uint64_t x) {   /* splitmix64 finalizer */
    x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull;
    x ^= x >> 27; x *= 0x94d049bb133111ebull;
    return x ^ (x >> 31);
}

/* Smallest power of two >= 2 * n (load factor <= 0.5). */
static size_t table_size(uint64_t n) {
    size_t sz = 16;
    while (sz < 2 * n) sz <<= 1;
    return sz;
}

TernaryError tn_tables_build_tokens(Tokenizer *t) {
    struct TnTokTables *tb = (struct TnTokTables *)calloc(1, sizeof(*tb));
    if (!tb) return TN_ERR_OOM;
    t->tables = tb;
    size_t sz = table_size((uint64_t)t->vocab_size);
    tb->tok_slot = (uint32_t *)calloc(sz, sizeof(uint32_t));
    tb->tok_len = (uint32_t *)malloc((size_t)t->vocab_size * sizeof(uint32_t) + 1);
    if (!tb->tok_slot || !tb->tok_len) return TN_ERR_OOM;
    tb->tok_mask = sz - 1;
    for (int i = 0; i < t->vocab_size; i++) {
        size_t len = t->vocab[i] ? strlen(t->vocab[i]) : 0;
        tb->tok_len[i] = (uint32_t)len;
        if (!t->vocab[i]) continue;
        size_t h = (size_t)hash_bytes(t->vocab[i], len) & tb->tok_mask;
        for (;; h = (h + 1) & tb->tok_mask) {
            uint32_t s = tb->tok_slot[h];
            if (s == 0) { tb->tok_slot[h] = (uint32_t)i + 1; break; }
            if (tb->tok_len[s - 1] == len && memcmp(t->vocab[s - 1], t->vocab[i], len) == 0) {
                tb->tok_slot[h] = (uint32_t)i + 1;   /* duplicate text: later id wins */
                break;
            }
        }
    }
    for (int b = 0; b < 256; b++) tb->byte_ids[b] = -1;
    return TN_OK;
}

int tn_token_lookup(const struct TnTokTables *tb, const Tokenizer *t, const char *s, size_t len) {
    size_t h = (size_t)hash_bytes(s, len) & tb->tok_mask;
    for (;; h = (h + 1) & tb->tok_mask) {
        uint32_t v = tb->tok_slot[h];
        if (v == 0) return -1;
        if (tb->tok_len[v - 1] == len && memcmp(t->vocab[v - 1], s, len) == 0) return (int)v - 1;
    }
}

static uint64_t merge_key(int l, int r) { return ((uint64_t)(uint32_t)(l + 1) << 32) | (uint32_t)(r + 1); }

TernaryError tn_tables_build_merges(Tokenizer *t, const void *merges, uint64_t n) {
    struct TnTokTables *tb = t->tables;
    size_t sz = table_size(n);
    tb->merge_key = (uint64_t *)calloc(sz, sizeof(uint64_t));
    tb->merge_rank = (int32_t *)malloc(sz * sizeof(int32_t));
    tb->merge_result = (int32_t *)malloc(sz * sizeof(int32_t));
    if (!tb->merge_key || !tb->merge_rank || !tb->merge_result) return TN_ERR_OOM;
    tb->merge_mask = sz - 1;
    char *cat = (char *)malloc((size_t)t->max_token_len * 2 + 1);
    if (!cat) return TN_ERR_OOM;
    const uint8_t *p = (const uint8_t *)merges;   /* GGUF string array: [u64 len][bytes] each */
    for (uint64_t rank = 0; rank < n && rank <= 0x7FFFFFFF; rank++) {
        uint64_t slen;
        memcpy(&slen, p, 8);
        const char *w = (const char *)p + 8;
        p += 8 + slen;
        /* llama.cpp: split at the first space after the first byte */
        const char *sp = slen > 1 ? (const char *)memchr(w + 1, ' ', (size_t)slen - 1) : NULL;
        if (!sp) continue;
        size_t la = (size_t)(sp - w), lb = (size_t)slen - la - 1;
        int l = tn_token_lookup(tb, t, w, la);
        int r = tn_token_lookup(tb, t, sp + 1, lb);
        if (l < 0 || r < 0) continue;   /* could never match a symbol */
        int res = -1;
        if (la + lb <= (size_t)t->max_token_len) {
            memcpy(cat, w, la);
            memcpy(cat + la, sp + 1, lb);
            res = tn_token_lookup(tb, t, cat, la + lb);
        }
        uint64_t key = merge_key(l, r);
        size_t h = (size_t)hash_u64(key) & tb->merge_mask;
        while (tb->merge_key[h] != 0 && tb->merge_key[h] != key) h = (h + 1) & tb->merge_mask;
        if (tb->merge_key[h] == 0) {   /* first (lowest) rank of a pair wins, as llama.cpp */
            tb->merge_key[h] = key;
            tb->merge_rank[h] = (int32_t)rank;
            tb->merge_result[h] = res;
            if (res < 0) tb->merge_partial = 1;
        }
    }
    free(cat);
    return TN_OK;
}

int tn_merge_rank(const struct TnTokTables *tb, int left, int right, int *result) {
    if (!tb->merge_key || left < 0 || right < 0) return -1;
    uint64_t key = merge_key(left, right);
    for (size_t h = (size_t)hash_u64(key) & tb->merge_mask;; h = (h + 1) & tb->merge_mask) {
        if (tb->merge_key[h] == 0) return -1;
        if (tb->merge_key[h] == key) { *result = tb->merge_result[h]; return tb->merge_rank[h]; }
    }
}

void tn_tables_build_bytes(Tokenizer *t) {
    struct TnTokTables *tb = t->tables;
    static const char hex[] = "0123456789ABCDEF";
    for (int b = 0; b < 256; b++) {
        int id = -1;
        if (t->vocab_type == TN_VOCAB_BPE && t->byte_encode) {
            char c = (char)b;
            id = tn_token_lookup(tb, t, &c, 1);
        } else {
            char h[6] = { '<', '0', 'x', hex[b >> 4], hex[b & 15], '>' };
            id = tn_token_lookup(tb, t, h, 6);
            if (id < 0 && t->vocab_type == TN_VOCAB_SPM) {   /* llama.cpp byte_to_token fallback */
                char c = (char)b;
                id = tn_token_lookup(tb, t, &c, 1);
            }
        }
        tb->byte_ids[b] = id;
    }
}

TernaryError tn_tables_build_specials(Tokenizer *t) {
    struct TnTokTables *tb = t->tables;
    int n = t->n_special;
    tb->spec_idx = (int *)malloc((size_t)n * sizeof(int) + 1);
    tb->spec_len = (uint32_t *)malloc((size_t)n * sizeof(uint32_t) + 1);
    if (!tb->spec_idx || !tb->spec_len) return TN_ERR_OOM;
    int count[257] = { 0 };
    for (int i = 0; i < n; i++) {
        tb->spec_len[i] = (uint32_t)strlen(t->special_tokens[i]);
        count[(unsigned char)t->special_tokens[i][0] + 1]++;
    }
    for (int b = 0; b < 256; b++) count[b + 1] += count[b];
    memcpy(tb->spec_start, count, sizeof(count));
    int fill[256];
    memcpy(fill, count, sizeof(fill));
    for (int i = 0; i < n; i++) tb->spec_idx[fill[(unsigned char)t->special_tokens[i][0]]++] = i;
    /* longest first within each bucket, so the first hit is the longest */
    for (int b = 0; b < 256; b++) {
        int *a = tb->spec_idx + tb->spec_start[b];
        int m = tb->spec_start[b + 1] - tb->spec_start[b];
        for (int i = 1; i < m; i++) {
            int k = a[i], j = i - 1;
            while (j >= 0 && tb->spec_len[a[j]] < tb->spec_len[k]) { a[j + 1] = a[j]; j--; }
            a[j + 1] = k;
        }
    }
    return TN_OK;
}

void tn_tables_free(struct TnTokTables *tb) {
    if (!tb) return;
    free(tb->tok_slot);
    free(tb->tok_len);
    free(tb->merge_key);
    free(tb->merge_rank);
    free(tb->merge_result);
    free(tb->spec_idx);
    free(tb->spec_len);
    free(tb->spec_rstrip);
    free(tb);
}
