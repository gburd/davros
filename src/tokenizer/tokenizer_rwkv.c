/*
 * tokenizer_rwkv.c — the RWKV "world" tokenizer. See tokenizer_rwkv.h.
 */

#include "tokenizer/tokenizer_rwkv.h"
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* The unescaped entries, one arena, and a byte trie of them. Node 0 is the
 * root; tok[n] is the id whose bytes spell the path to node n, or -1 (a
 * later id with the same bytes wins, as llama.cpp's trie insert
 * overwrites). The edges live in one open-addressing table keyed by
 * (parent node, byte), so a step down the trie costs one probe whatever
 * the node's fan-out. */
struct TnRwkv {
    char *bytes;          /* every entry's unescaped bytes, back to back */
    size_t *off;          /* [vocab_size] start of each entry in bytes */
    uint32_t *len;        /* [vocab_size] its length */
    int32_t *tok;         /* [tok_cap] token id ending at each node, or -1 */
    uint32_t n_nodes;
    uint32_t tok_cap;
    uint64_t *edge_key;   /* [mask + 1] parent << 8 | byte */
    uint32_t *edge_child; /* [mask + 1] child node, 0 = empty slot */
    size_t mask;
};

/* The slot to probe first for key in an edge table of mask + 1 slots. */
static size_t edge_home(uint64_t key, size_t mask) {
    return (size_t)((key * 0x9E3779B97F4A7C15ULL) >> 32) & mask;
}

/* The child of node by byte b, or 0 when there is none. */
static uint32_t rwkv_child(const struct TnRwkv *r, uint32_t node, unsigned char b) {
    const uint64_t key = (uint64_t)node << 8 | b;
    for (size_t h = edge_home(key, r->mask);; h = (h + 1) & r->mask) {
        if (r->edge_child[h] == 0) return 0;
        if (r->edge_key[h] == key) return r->edge_child[h];
    }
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

/* Doubles the edge table, rehashing every edge. Returns 0 on OOM (r is
 * unchanged then). */
static int rwkv_grow_edges(struct TnRwkv *r) {
    const size_t cap = (r->mask + 1) * 2;
    uint64_t *key = (uint64_t *)malloc(cap * sizeof(uint64_t));
    uint32_t *child = (uint32_t *)calloc(cap, sizeof(uint32_t));
    if (!key || !child) { free(key); free(child); return 0; }
    for (size_t i = 0; i <= r->mask; i++) {
        if (r->edge_child[i] == 0) continue;
        size_t h = edge_home(r->edge_key[i], cap - 1);
        while (child[h] != 0) h = (h + 1) & (cap - 1);
        key[h] = r->edge_key[i];
        child[h] = r->edge_child[i];
    }
    free(r->edge_key);
    free(r->edge_child);
    r->edge_key = key;
    r->edge_child = child;
    r->mask = cap - 1;
    return 1;
}

/* The child of node by byte b, made (as node r->n_nodes) when missing;
 * the edge table stays at most half full and tok grows with the nodes.
 * Returns 0 on OOM (0 is the root, never a child). */
static uint32_t rwkv_child_add(struct TnRwkv *r, uint32_t node, unsigned char b) {
    const uint32_t found = rwkv_child(r, node, b);
    if (found) return found;
    if ((size_t)r->n_nodes * 2 > r->mask && !rwkv_grow_edges(r)) return 0;
    if (r->n_nodes == r->tok_cap) {
        int32_t *tok = (int32_t *)realloc(r->tok, (size_t)r->tok_cap * 2 * sizeof(int32_t));
        if (!tok) return 0;
        r->tok = tok;
        r->tok_cap *= 2;
    }
    const uint64_t key = (uint64_t)node << 8 | b;
    size_t h = edge_home(key, r->mask);
    while (r->edge_child[h] != 0) h = (h + 1) & r->mask;
    const uint32_t child = r->n_nodes++;
    r->tok[child] = -1;
    r->edge_key[h] = key;
    r->edge_child[h] = child;
    return child;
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
    while (cap < (size_t)nv * 2 + 2) cap <<= 1;
    r->bytes = (char *)malloc(total + 1);
    r->off = (size_t *)calloc((size_t)nv, sizeof(size_t));
    r->len = (uint32_t *)calloc((size_t)nv, sizeof(uint32_t));
    r->edge_key = (uint64_t *)malloc(cap * sizeof(uint64_t));
    r->edge_child = (uint32_t *)calloc(cap, sizeof(uint32_t));
    r->tok_cap = 64;
    r->tok = (int32_t *)malloc(r->tok_cap * sizeof(int32_t));
    if (!r->bytes || !r->off || !r->len || !r->edge_key || !r->edge_child || !r->tok)
        return TN_ERR_OOM;
    r->mask = cap - 1;
    r->n_nodes = 1;
    r->tok[0] = -1;
    size_t at = 0;
    for (int i = 0; i < nv; i++) {
        r->off[i] = at;
        if (!t->vocab[i]) continue;
        r->len[i] = (uint32_t)rwkv_unescape(t->vocab[i], r->bytes + at);
        at += r->len[i];
    }
    /* Step 2: the trie, in id order so a later duplicate overwrites; an
     * empty entry marks no node, so it cannot match anything. */
    for (int i = 0; i < nv; i++) {
        if (r->len[i] == 0) continue;
        const unsigned char *s = (const unsigned char *)r->bytes + r->off[i];
        uint32_t node = 0;
        for (uint32_t k = 0; k < r->len[i]; k++) {
            node = rwkv_child_add(r, node, s[k]);
            if (node == 0) return TN_ERR_OOM;
        }
        r->tok[node] = i;
    }
    return TN_OK;
}

int tn_rwkv_encode(const Tokenizer *t, const char *text, size_t len, int *ids, int room,
                   int *overflow) {
    const struct TnRwkv *r = t->rwkv;
    const unsigned char *u = (const unsigned char *)text;
    int n = 0;
    for (size_t pos = 0; pos < len;) {
        /* The longest entry that text[pos..] starts with: walk down the
         * trie as far as the text goes, remembering the deepest node that
         * ends an entry, as llama.cpp's trie walk does. */
        size_t m = 0;
        int id = -1;
        uint32_t node = 0;
        for (size_t k = pos; k < len; k++) {
            node = rwkv_child(r, node, u[k]);
            if (node == 0) break;
            if (r->tok[node] >= 0) {
                id = r->tok[node];
                m = k + 1 - pos;
            }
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
    free(r->tok);
    free(r->edge_key);
    free(r->edge_child);
    free(r);
}
