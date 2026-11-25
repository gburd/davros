/*
 * tokenizer_ugm.c — the SentencePiece Unigram tokenizer (GGUF model "t5"),
 * a port of llama.cpp 7d7f028's llm_tokenizer_ugm and
 * llm_tokenizer_ugm_session (src/llama-vocab.cpp, MIT). See
 * include/tokenizer/tokenizer_ugm.h for what it does.
 *
 * The pieces live in a byte trie whose edges are one open-addressing hash
 * table keyed by (node, byte): 250k XLM-R pieces make about 780k nodes, and
 * a lookup per byte is one probe instead of llama.cpp's std::map walk. The
 * charsmap stays in its serialized form, an XOR-compressed compact double
 * array (Kanda 2018), walked as llama.cpp walks it.
 */
#include "tokenizer/tokenizer_ugm.h"
#include "tokenizer/tokenizer_index.h"
#include "tokenizer/unicode.h"
#include <float.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* GGUF token types (llama.cpp LLAMA_TOKEN_TYPE_*). */
enum { UGM_NORMAL = 1, UGM_USER_DEFINED = 4, UGM_UNUSED = 5 };

/* A byte trie: node 0 is the root; value[n] is the token id ending at node
 * n, or -1. Edges (node << 8 | byte) + 1 map to the child in key/child. */
typedef struct {
    uint32_t *key, *child;
    size_t    mask;      /* edge slots - 1 (power of two) */
    size_t    n_edges;
    int32_t  *value;
    uint32_t  n_nodes, cap_nodes;
} UgmTrie;

struct TnUgm {
    UgmTrie pieces;          /* NORMAL, USER_DEFINED and UNUSED tokens */
    UgmTrie user;            /* USER_DEFINED tokens (normalization keeps them as they are) */
    int has_user;
    uint32_t *xcda;          /* the charsmap's double array, NULL when there is none */
    size_t    xcda_n;
    char     *repl;          /* NUL-terminated replacement strings */
    size_t    repl_n;
    float     unk_score;     /* lowest NORMAL score - 10 */
    int       add_space_prefix, merge_spaces;
};

/* ── The trie ────────────────────────────────────────────────────────────── */

static size_t edge_hash(uint32_t k) {
    uint64_t x = k * 0x9E3779B97F4A7C15ull;
    return (size_t)(x >> 29);
}

static int trie_init(UgmTrie *tr) {
    memset(tr, 0, sizeof(*tr));
    tr->mask = 1023;
    tr->key = (uint32_t *)calloc(tr->mask + 1, sizeof(uint32_t));
    tr->child = (uint32_t *)malloc((tr->mask + 1) * sizeof(uint32_t));
    tr->cap_nodes = 1024;
    tr->value = (int32_t *)malloc(tr->cap_nodes * sizeof(int32_t));
    if (!tr->key || !tr->child || !tr->value) return -1;
    tr->n_nodes = 1;
    tr->value[0] = -1;
    return 0;
}

static void trie_free(UgmTrie *tr) {
    free(tr->key);
    free(tr->child);
    free(tr->value);
    memset(tr, 0, sizeof(*tr));
}

/* The child of node by byte b, or 0 (the root is never a child). */
static uint32_t trie_child(const UgmTrie *tr, uint32_t node, unsigned char b) {
    const uint32_t k = ((node << 8) | b) + 1;
    for (size_t h = edge_hash(k) & tr->mask;; h = (h + 1) & tr->mask) {
        if (tr->key[h] == k) return tr->child[h];
        if (tr->key[h] == 0) return 0;
    }
}

static void edge_put(uint32_t *key, uint32_t *child, size_t mask, uint32_t k, uint32_t c) {
    size_t h = edge_hash(k) & mask;
    while (key[h] != 0) h = (h + 1) & mask;
    key[h] = k;
    child[h] = c;
}

/* Doubles the edge table once it is half full. */
static int trie_grow_edges(UgmTrie *tr) {
    if (2 * (tr->n_edges + 1) <= tr->mask + 1) return 0;
    const size_t nm = 2 * (tr->mask + 1) - 1;
    uint32_t *nk = (uint32_t *)calloc(nm + 1, sizeof(uint32_t));
    uint32_t *nc = (uint32_t *)malloc((nm + 1) * sizeof(uint32_t));
    if (!nk || !nc) { free(nk); free(nc); return -1; }
    for (size_t i = 0; i <= tr->mask; i++)
        if (tr->key[i]) edge_put(nk, nc, nm, tr->key[i], tr->child[i]);
    free(tr->key);
    free(tr->child);
    tr->key = nk;
    tr->child = nc;
    tr->mask = nm;
    return 0;
}

/* Adds s[0..n) with value id (a later insert of the same text wins, as
 * llama.cpp's naive_trie::insert). Node ids must fit in 24 bits. */
static int trie_insert(UgmTrie *tr, const char *s, size_t n, int32_t id) {
    uint32_t node = 0;
    for (size_t i = 0; i < n; i++) {
        const unsigned char b = (unsigned char)s[i];
        uint32_t c = trie_child(tr, node, b);
        if (c == 0) {
            if (tr->n_nodes >= (1u << 24) - 1 || trie_grow_edges(tr)) return -1;
            if (tr->n_nodes == tr->cap_nodes) {
                int32_t *nv = (int32_t *)realloc(tr->value, 2 * (size_t)tr->cap_nodes * sizeof(int32_t));
                if (!nv) return -1;
                tr->value = nv;
                tr->cap_nodes *= 2;
            }
            c = tr->n_nodes++;
            tr->value[c] = -1;
            edge_put(tr->key, tr->child, tr->mask, ((node << 8) | b) + 1, c);
            tr->n_edges++;
        }
        node = c;
    }
    tr->value[node] = id;
    return 0;
}

/* ── Loading ─────────────────────────────────────────────────────────────── */

/* Token type of id from the GGUF array (memcpy: GGUF arrays are not
 * aligned), NORMAL when the file has none, as llama.cpp's default attr. */
static int32_t token_type(const char *tt, uint64_t n, int id) {
    int32_t v = UGM_NORMAL;
    if (tt && (uint64_t)id < n) memcpy(&v, tt + (size_t)id * sizeof(int32_t), sizeof(v));
    return v;
}

static int meta_bool(const GGUFHeader *hdr, const char *k, int dflt) {
    const GGUFMeta *m = gguf_meta_find(hdr, k);
    return m && m->val_type == GGUF_VAL_BOOL ? m->val.boolean != 0 : dflt;
}

/* The precompiled charsmap: a u32 byte count, that many bytes of double
 * array, then the replacement strings (llama.cpp's load checks). */
static TernaryError load_charsmap(struct TnUgm *u, const GGUFHeader *hdr) {
    GGUFValType et = GGUF_VAL_UINT8;
    const char *pc = (const char *)gguf_meta_array_data(hdr, "tokenizer.ggml.precompiled_charsmap", &et);
    const uint64_t n = gguf_meta_array_count(hdr, "tokenizer.ggml.precompiled_charsmap");
    if (!pc || n == 0) return TN_OK;
    if ((et != GGUF_VAL_UINT8 && et != GGUF_VAL_INT8) || n < sizeof(uint32_t)) {
        fprintf(stderr, "[gguf-tok] ERROR: tokenizer.ggml.precompiled_charsmap is malformed\n");
        return TN_ERR_INVALID_ARGS;
    }
    uint32_t blob;
    memcpy(&blob, pc, sizeof(blob));
    if ((uint64_t)blob + sizeof(uint32_t) >= n) {
        fprintf(stderr, "[gguf-tok] ERROR: tokenizer.ggml.precompiled_charsmap is shorter than its header says\n");
        return TN_ERR_INVALID_ARGS;
    }
    u->xcda_n = blob / sizeof(uint32_t);
    u->repl_n = (size_t)(n - sizeof(uint32_t) - blob);
    u->xcda = (uint32_t *)malloc(u->xcda_n * sizeof(uint32_t) + 1);
    u->repl = (char *)malloc(u->repl_n);
    if (!u->xcda || !u->repl) return TN_ERR_OOM;
    memcpy(u->xcda, pc + sizeof(uint32_t), u->xcda_n * sizeof(uint32_t));
    memcpy(u->repl, pc + sizeof(uint32_t) + blob, u->repl_n);
    return TN_OK;
}

TernaryError tn_ugm_build(Tokenizer *t, const GGUFHeader *hdr) {
    /* Step 1: the options. llama.cpp's UGM reads no metaspace scheme;
     * NFC normalization before the charsmap is not implemented here. */
    if (meta_bool(hdr, "tokenizer.ggml.normalizer.nfc", 0)) {
        fprintf(stderr, "[gguf-tok] ERROR: Unigram tokenizer with NFC normalization is not supported\n");
        return TN_ERR_UNSUPPORTED;
    }
    /* Every code point no piece covers becomes <unk>. */
    if (t->unk_token_id < 0) {
        fprintf(stderr, "[gguf-tok] ERROR: Unigram tokenizer without a valid tokenizer.ggml.unknown_token_id\n");
        return TN_ERR_INVALID_ARGS;
    }
    struct TnUgm *u = (struct TnUgm *)calloc(1, sizeof(*u));
    if (!u) return TN_ERR_OOM;
    t->ugm = u;
    u->add_space_prefix = meta_bool(hdr, "tokenizer.ggml.add_space_prefix", 0);
    u->merge_spaces = meta_bool(hdr, "tokenizer.ggml.remove_extra_whitespaces", 0);
    if (trie_init(&u->pieces) || trie_init(&u->user)) return TN_ERR_OOM;
    TernaryError e = load_charsmap(u, hdr);
    if (e != TN_OK) return e;

    /* Step 2: the pieces and the lowest normal score. */
    GGUFValType tt_elem = GGUF_VAL_INT32;
    const char *tt = (const char *)gguf_meta_array_data(hdr, "tokenizer.ggml.token_type", &tt_elem);
    const uint64_t tt_n = tt && (tt_elem == GGUF_VAL_INT32 || tt_elem == GGUF_VAL_UINT32)
                          ? gguf_meta_array_count(hdr, "tokenizer.ggml.token_type") : 0;
    if (!tt_n) tt = NULL;
    float min_score = FLT_MAX;
    for (int id = 0; id < t->vocab_size; id++) {
        const int32_t ty = token_type(tt, tt_n, id);
        const char *s = t->vocab[id];
        const size_t n = s ? strlen(s) : 0;
        if (ty == UGM_NORMAL && t->vocab_scores[id] < min_score) min_score = t->vocab_scores[id];
        if ((ty == UGM_NORMAL || ty == UGM_USER_DEFINED || ty == UGM_UNUSED) && n > 0 &&
            trie_insert(&u->pieces, s, n, id))
            return TN_ERR_OOM;
        if (ty == UGM_USER_DEFINED && n > 0) {
            u->has_user = 1;
            if (trie_insert(&u->user, s, n, id)) return TN_ERR_OOM;
        }
    }
    u->unk_score = min_score - 10.0f;
    return TN_OK;
}

void tn_ugm_free(struct TnUgm *u) {
    if (!u) return;
    trie_free(&u->pieces);
    trie_free(&u->user);
    free(u->xcda);
    free(u->repl);
    free(u);
}

/* ── Normalization ───────────────────────────────────────────────────────── */

typedef struct { char *b; size_t n, cap; } UgmBuf;

static int ubuf_put(UgmBuf *o, const char *s, size_t n) {
    if (o->n + n + 1 > o->cap) {
        size_t nc = o->cap ? o->cap : 256;
        while (nc < o->n + n + 1) nc *= 2;
        char *nb = (char *)realloc(o->b, nc);
        if (!nb) return -1;
        o->b = nb;
        o->cap = nc;
    }
    memcpy(o->b + o->n, s, n);
    o->n += n;
    return 0;
}

/* The bit-packed double-array node at i (llama.cpp xcda_array_view);
 * -1 when i is outside the array. */
static int xcda_node(const struct TnUgm *u, size_t i, uint32_t *node) {
    if (i >= u->xcda_n) return -1;
    *node = u->xcda[i];
    return 0;
}

static uint32_t xcda_base(uint32_t p) { return (p >> 10) << ((p & (1u << 9)) >> 6); }

/* Longest charsmap entry matching s[0..n): its length (0: none) and the
 * offset of its replacement in *off. -1 on an index outside the array. */
static int xcda_match(const struct TnUgm *u, const char *s, size_t n, size_t *len, size_t *off) {
    uint32_t p;
    *len = 0;
    if (!u->xcda_n) return 0;
    if (xcda_node(u, 0, &p)) return -1;
    size_t node = xcda_base(p);
    for (size_t i = 0; i < n; i++) {
        const unsigned char c = (unsigned char)s[i];
        if (c == 0) break;
        node ^= c;
        if (xcda_node(u, node, &p)) return -1;
        if ((p & ((1u << 31) | 0xFFu)) != c) break;
        const int leaf = (p >> 8) & 1;
        node ^= xcda_base(p);
        if (leaf) {
            if (xcda_node(u, node, &p)) return -1;
            *len = i + 1;
            *off = p & ((1u << 31) - 1);
        }
    }
    return 0;
}

/* Normalized form of the prefix of s[0..n) (n > 0): *out, *out_n and the
 * bytes it consumed (llama.cpp normalize_prefix). -1 on a bad charsmap. */
static int normalize_prefix(const struct TnUgm *u, const char *s, size_t n, const char **out, size_t *out_n,
                            size_t *used) {
    /* A user-defined token stays as it is. NB: as llama.cpp's
     * naive_trie::get_longest_prefix, the length is how far the walk got,
     * whether or not a token ends there; whole user-defined tokens never
     * get here (tokenizer_encode splits them off as specials), but a
     * prefix of one still skips the charsmap. */
    if (u->has_user) {
        size_t k = 0;
        for (uint32_t node = 0; k < n && (node = trie_child(&u->user, node, (unsigned char)s[k])) != 0;) k++;
        if (k > 0) { *out = s; *out_n = *used = k; return 0; }
    }
    size_t ml, off = 0;
    if (xcda_match(u, s, n, &ml, &off)) return -1;
    if (ml > 0) {
        if (off >= u->repl_n) return -1;
        const char *r = u->repl + off;
        const size_t rl = strnlen(r, u->repl_n - off);
        if (rl == u->repl_n - off) return -1;   /* unterminated */
        *out = r; *out_n = rl; *used = ml;
        return 0;
    }
    size_t adv;
    if (tn_utf8_decode(s, n, &adv) == TN_UNI_REPLACEMENT && adv == 1) {
        *out = "\xEF\xBF\xBD"; *out_n = 3; *used = 1;
        return 0;
    }
    *out = s; *out_n = *used = adv;
    return 0;
}

/* llama.cpp normalize(): the charsmap, then spaces as U+2581, one before
 * the first word (add_space_prefix) or before every word with runs and
 * the ends dropped (remove_extra_whitespaces). */
static int normalize(const struct TnUgm *u, const char *text, size_t len, UgmBuf *o) {
    static const char SP[] = "\xE2\x96\x81";
    int prepended = 0, in_word = 0;
    o->n = 0;
    for (size_t pos = 0; pos < len;) {
        const char *r;
        size_t rn, used;
        if (normalize_prefix(u, text + pos, len - pos, &r, &rn, &used)) return -1;
        for (size_t i = 0; i < rn; i++) {
            if (r[i] != ' ') {
                if (!in_word) {
                    in_word = 1;
                    if (((u->add_space_prefix && !prepended) || u->merge_spaces) && ubuf_put(o, SP, 3)) return -1;
                    prepended = 1;
                }
                if (ubuf_put(o, r + i, 1)) return -1;
            } else {
                in_word = 0;
                if (!u->merge_spaces && ubuf_put(o, SP, 3)) return -1;
            }
        }
        pos += used;
    }
    return 0;
}

/* ── The search ──────────────────────────────────────────────────────────── */

/* The best segmentation of text[0..end) so far: its last token, where that
 * token starts, and the summed score. */
typedef struct {
    int32_t id;
    uint32_t start;
    double score;
} UgmBest;

/* Viterbi over the normalized text (llama.cpp tokenize()): for each code
 * point start, every piece the trie finds there; a code point no piece
 * covers whole becomes <unk>. */
static void viterbi(const Tokenizer *t, const char *s, size_t n, UgmBest *best) {
    const struct TnUgm *u = t->ugm;
    const int unk = t->unk_token_id;
    for (size_t i = 0; i <= n; i++) best[i] = (UgmBest){ unk, 0, -DBL_MAX };
    best[0].score = 0.0;
    for (size_t i = 0; i < n;) {
        size_t cl = tn_utf8_len((unsigned char)s[i]);
        if (cl > n - i) cl = n - i;
        const double base = best[i].score;
        int whole = 0;
        uint32_t node = 0;
        for (size_t j = i; j < n && (node = trie_child(&u->pieces, node, (unsigned char)s[j])) != 0;) {
            j++;
            const int32_t id = u->pieces.value[node];
            if (id < 0) continue;
            if (j - i == cl) whole = 1;
            const double sc = base + (double)t->vocab_scores[id];
            if (sc > best[j].score) best[j] = (UgmBest){ id, (uint32_t)i, sc };
        }
        if (!whole) {
            const double sc = base + (double)u->unk_score;
            if (sc > best[i + cl].score) best[i + cl] = (UgmBest){ unk, (uint32_t)i, sc };
        }
        i += cl;
    }
}

int tn_ugm_encode(const Tokenizer *t, const char *text, size_t len, int *ids, int room, int *overflow) {
    UgmBuf nb = { NULL, 0, 0 };
    UgmBest *best = NULL;
    int32_t *rev = NULL;
    int rc = -1;
    if (normalize(t->ugm, text, len, &nb)) goto done;
    if (nb.n == 0) { rc = 0; goto done; }
    if (nb.n >= UINT32_MAX) goto done;
    best = (UgmBest *)malloc((nb.n + 1) * sizeof(UgmBest));
    rev = (int32_t *)malloc((nb.n + 1) * sizeof(int32_t));
    if (!best || !rev) goto done;
    viterbi(t, nb.b, nb.n, best);

    /* Backtrack from the end; consecutive <unk>s become one. */
    size_t k = 0;
    int prev_unk = 0;
    for (size_t at = nb.n;;) {
        const UgmBest *b = &best[at];
        const int is_unk = b->id == t->unk_token_id;
        if (!(prev_unk && is_unk)) rev[k++] = b->id;
        if (b->start == 0) break;
        prev_unk = is_unk;
        at = b->start;
    }
    rc = 0;
    while (k > 0) {
        if (rc == room) { *overflow = 1; break; }
        ids[rc++] = rev[--k];
    }
done:
    free(nb.b);
    free(best);
    free(rev);
    return rc;
}
