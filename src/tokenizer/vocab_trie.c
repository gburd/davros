/*
 * tokenizer/vocab_trie.c — see tokenizer/vocab_trie.h.
 */
#include "tokenizer/vocab_trie.h"
#include <pthread.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* One trie node: the byte on the edge from its parent, its depth, the index
 * one past its subtree (depth-first order), and the first token whose text
 * ends here (tok_next chains tokens with the same text). */
typedef struct {
    uint32_t end;
    int32_t  tok;
    uint16_t depth;
    uint8_t  byte;
} TrieNode;

struct TnVocabTrie {
    TrieNode *nodes;
    uint32_t  n_nodes;
    int32_t  *tok_next;
    int       max_depth;
    int       n_tokens;
    unsigned long long serial;
};

static pthread_mutex_t g_trie_lock = PTHREAD_MUTEX_INITIALIZER;
static unsigned long long g_trie_serial;   /* under g_trie_lock */

/* A token's decoded text while building. */
typedef struct {
    const char *s;
    int         len;
    int         id;
} TrieEntry;

static int entry_cmp(const void *a, const void *b) {
    const TrieEntry *x = (const TrieEntry *)a, *y = (const TrieEntry *)b;
    int n = x->len < y->len ? x->len : y->len;
    int c = memcmp(x->s, y->s, (size_t)n);
    if (c) return c;
    if (x->len != y->len) return x->len < y->len ? -1 : 1;
    return x->id < y->id ? -1 : x->id > y->id;
}

/* Builds the trie from sorted texts: in sorted order a text shares its
 * longest common prefix with the one before it, so the nodes of its
 * remaining bytes come next in depth-first order. */
static TnVocabTrie *trie_from_sorted(const TrieEntry *e, int n, size_t total_bytes, int vocab) {
    TnVocabTrie *vt = (TnVocabTrie *)calloc(1, sizeof(*vt));
    if (!vt) return NULL;
    vt->nodes = (TrieNode *)malloc((total_bytes + 1) * sizeof(TrieNode));
    vt->tok_next = (int32_t *)malloc((size_t)(vocab > 0 ? vocab : 1) * sizeof(int32_t));
    if (!vt->nodes || !vt->tok_next) { vocab_trie_free(vt); return NULL; }
    for (int i = 0; i < vocab; i++) vt->tok_next[i] = -1;
    vt->n_tokens = vocab;
    uint32_t open[512];          /* node index per depth on the current path */
    uint32_t nn = 1;
    vt->nodes[0].depth = 0;
    vt->nodes[0].byte = 0;
    vt->nodes[0].tok = -1;
    open[0] = 0;
    int prev_len = 0;
    const char *prev = NULL;
    for (int k = 0; k < n; k++) {
        int l = 0;
        while (prev && l < prev_len && l < e[k].len && prev[l] == e[k].s[l]) l++;
        for (int d = prev_len; d > l; d--) vt->nodes[open[d]].end = nn;
        for (int d = l + 1; d <= e[k].len; d++) {
            TrieNode *nd = &vt->nodes[nn];
            nd->depth = (uint16_t)d;
            nd->byte = (uint8_t)e[k].s[d - 1];
            nd->tok = -1;
            open[d] = nn++;
        }
        /* Same text as the one before: chain the token onto that node. */
        TrieNode *leaf = &vt->nodes[open[e[k].len]];
        vt->tok_next[e[k].id] = leaf->tok;
        leaf->tok = e[k].id;
        if (e[k].len > vt->max_depth) vt->max_depth = e[k].len;
        prev = e[k].s;
        prev_len = e[k].len;
    }
    for (int d = prev_len; d >= 0; d--) vt->nodes[open[d]].end = nn;
    vt->n_nodes = nn;
    return vt;
}

static TnVocabTrie *trie_build(Tokenizer *t) {
    int vocab = t->vocab_size;
    TrieEntry *e = (TrieEntry *)malloc((size_t)(vocab > 0 ? vocab : 1) * sizeof(TrieEntry));
    size_t *off = (size_t *)malloc((size_t)(vocab > 0 ? vocab : 1) * sizeof(size_t));
    size_t cap = 1 << 16, used = 0;
    char *arena = (char *)malloc(cap);
    TnVocabTrie *vt = NULL;
    int n = 0;
    if (!e || !off || !arena) goto out;
    /* Decoded texts go into one arena first (it may move while growing);
     * the entries point into it once it is complete. */
    for (int id = 0; id < vocab; id++) {
        const char *piece = tokenizer_decode(t, -1, id);
        size_t len = strlen(piece);
        if (len == 0) continue;
        if (used + len > cap) {
            while (used + len > cap) cap *= 2;
            char *na = (char *)realloc(arena, cap);
            if (!na) goto out;
            arena = na;
        }
        memcpy(arena + used, piece, len);
        off[n] = used;
        e[n].len = (int)len;
        e[n].id = id;
        used += len;
        n++;
    }
    for (int k = 0; k < n; k++) e[k].s = arena + off[k];
    qsort(e, (size_t)n, sizeof(TrieEntry), entry_cmp);
    vt = trie_from_sorted(e, n, used, vocab);
out:
    free(e);
    free(off);
    free(arena);
    return vt;
}


const TnVocabTrie *tokenizer_vocab_trie(Tokenizer *t) {
    if (!t || !t->vocab) return NULL;
    pthread_mutex_lock(&g_trie_lock);
    if (!t->trie && (t->trie = trie_build(t)) != NULL) t->trie->serial = ++g_trie_serial;
    TnVocabTrie *vt = t->trie;
    pthread_mutex_unlock(&g_trie_lock);
    return vt;
}

void vocab_trie_walk(const TnVocabTrie *vt, const TnTrieVisitor *v, unsigned char *allowed) {
    int open = 0;   /* depths entered on the current path */
    for (uint32_t i = 1; i < vt->n_nodes;) {
        const TrieNode *nd = &vt->nodes[i];
        while (open >= nd->depth) {
            if (v->leave) v->leave(v->ctx, open);
            open--;
        }
        if (v->enter(v->ctx, nd->depth, nd->byte)) {
            open = nd->depth;
            for (int32_t tk = nd->tok; tk >= 0; tk = vt->tok_next[tk]) allowed[tk] = 1;
            i++;
        } else {
            i = nd->end;
        }
    }
    while (open > 0) {
        if (v->leave) v->leave(v->ctx, open);
        open--;
    }
}

int vocab_trie_max_depth(const TnVocabTrie *vt) {
    return vt ? vt->max_depth : 0;
}

int vocab_trie_n_tokens(const TnVocabTrie *vt) {
    return vt ? vt->n_tokens : 0;
}

unsigned long long vocab_trie_serial(const TnVocabTrie *vt) {
    return vt ? vt->serial : 0;
}

void vocab_trie_free(TnVocabTrie *vt) {
    if (!vt) return;
    free(vt->nodes);
    free(vt->tok_next);
    free(vt);
}
