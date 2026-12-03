/*
 * tokenizer_rwkv.c — the RWKV "world" tokenizer. See tokenizer_rwkv.h.
 */

#include "tokenizer/tokenizer_rwkv.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* The unescaped entries, one arena, and an open-addressing index of them
 * by their bytes (a later id with the same bytes wins, as llama.cpp's trie
 * insert overwrites). */
struct TnRwkv {
    char *bytes;          /* every entry's unescaped bytes, back to back */
    size_t *off;          /* [vocab_size] start of each entry in bytes */
    uint32_t *len;        /* [vocab_size] its length */
    uint32_t *slot;       /* [mask + 1] id + 1, 0 = empty */
    size_t mask;
    uint32_t max_len;     /* the longest entry, in bytes */
};

/* FNV-1a over s[0..n). */
static uint64_t rwkv_hash(const char *s, size_t n) {
    uint64_t h = 1469598103934665603ULL;
    for (size_t i = 0; i < n; i++) h = (h ^ (unsigned char)s[i]) * 1099511628211ULL;
    return h;
}

static int hex_val(char c) {
    return c >= 'a' ? c - 'a' + 10 : c >= 'A' ? c - 'A' + 10 : c - '0';
}

/* Unescapes s into out (room for strlen(s) bytes, the most it can take),
 * as llama.cpp's llama_unescape_rwkv_token. Returns the byte count. */
static size_t rwkv_unescape(const char *s, char *out) {
    size_t n = 0;
    for (const char *p = s; *p; p++) {
        if (*p != '\\' || !p[1]) { out[n++] = *p; continue; }
        p++;
        if (*p == 't') out[n++] = '\t';
        else if (*p == 'n') out[n++] = '\n';
        else if (*p == 'r') out[n++] = '\r';
        else if (*p == 'x' && p[1] && p[2]) {
            out[n++] = (char)(hex_val(p[1]) * 16 + hex_val(p[2]));
            p += 2;
        } else out[n++] = *p;
    }
    return n;
}

/* The id of the entry whose bytes are s[0..n), or -1. */
static int rwkv_find(const struct TnRwkv *r, const char *s, size_t n) {
    for (size_t h = (size_t)rwkv_hash(s, n) & r->mask;; h = (h + 1) & r->mask) {
        const uint32_t v = r->slot[h];
        if (v == 0) return -1;
        if (r->len[v - 1] == n && memcmp(r->bytes + r->off[v - 1], s, n) == 0) return (int)v - 1;
    }
}

TernaryError tn_rwkv_build(Tokenizer *t) {
    struct TnRwkv *r = (struct TnRwkv *)calloc(1, sizeof(*r));
    if (!r) return TN_ERR_OOM;
    t->rwkv = r;
    const int nv = t->vocab_size;
    /* Step 1: the arena, sized by the escaped texts (unescaping only
     * shortens), and each entry unescaped into it. */
    size_t total = 0;
    for (int i = 0; i < nv; i++) total += t->vocab[i] ? strlen(t->vocab[i]) : 0;
    size_t cap = 1;
    while (cap < (size_t)nv * 2) cap <<= 1;
    r->bytes = (char *)malloc(total + 1);
    r->off = (size_t *)calloc((size_t)nv, sizeof(size_t));
    r->len = (uint32_t *)calloc((size_t)nv, sizeof(uint32_t));
    r->slot = (uint32_t *)calloc(cap, sizeof(uint32_t));
    if (!r->bytes || !r->off || !r->len || !r->slot) return TN_ERR_OOM;
    r->mask = cap - 1;
    size_t at = 0;
    for (int i = 0; i < nv; i++) {
        r->off[i] = at;
        if (!t->vocab[i]) continue;
        r->len[i] = (uint32_t)rwkv_unescape(t->vocab[i], r->bytes + at);
        at += r->len[i];
        if (r->len[i] > r->max_len) r->max_len = r->len[i];
    }
    /* Step 2: the index; empty entries cannot match anything. */
    for (int i = 0; i < nv; i++) {
        if (r->len[i] == 0) continue;
        const char *s = r->bytes + r->off[i];
        for (size_t h = (size_t)rwkv_hash(s, r->len[i]) & r->mask;; h = (h + 1) & r->mask) {
            const uint32_t v = r->slot[h];
            if (v == 0 || (r->len[v - 1] == r->len[i] &&
                           memcmp(r->bytes + r->off[v - 1], s, r->len[i]) == 0)) {
                r->slot[h] = (uint32_t)i + 1;
                break;
            }
        }
    }
    return TN_OK;
}

int tn_rwkv_encode(const Tokenizer *t, const char *text, size_t len, int *ids, int room,
                   int *overflow) {
    const struct TnRwkv *r = t->rwkv;
    int n = 0;
    for (size_t pos = 0; pos < len;) {
        /* The longest entry that text[pos..] starts with, as llama.cpp's
         * trie walk finds it. */
        size_t m = len - pos < r->max_len ? len - pos : r->max_len;
        int id = -1;
        while (m > 0) {
            id = rwkv_find(r, text + pos, m);
            if (id >= 0) break;
            m--;
        }
        if (id < 0) {
            /* No entry starts with this byte: llama.cpp emits the unknown
             * token, which RWKV vocabularies leave unset; skip the byte
             * then. */
            if (t->unk_token_id >= 0) {
                if (n >= room) { *overflow = 1; return n; }
                ids[n++] = t->unk_token_id;
            }
            pos += 1;
            continue;
        }
        if (n >= room) { *overflow = 1; return n; }
        ids[n++] = id;
        pos += m;
    }
    return n;
}

const char *tn_rwkv_piece(const Tokenizer *t, int id, size_t *len) {
    const struct TnRwkv *r = t->rwkv;
    if (!r || id < 0 || id >= t->vocab_size) return NULL;
    *len = r->len[id];
    return r->bytes + r->off[id];
}

void tn_rwkv_free(struct TnRwkv *r) {
    if (!r) return;
    free(r->bytes);
    free(r->off);
    free(r->len);
    free(r->slot);
    free(r);
}
