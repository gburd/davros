/*
 * sampling/gbnf.c — GBNF run time: pushdown stacks over the compiled rules
 * (see sampling/gbnf.h).
 *
 * The algorithm is llama.cpp's (src/llama-grammar.cpp: advance_stack,
 * match_char, match_partial_char, accept): a set of stacks of element
 * positions, each stack's top a character class (or the stack empty, which
 * means the grammar may end). What differs is the representation, chosen so
 * that a mask over the vocabulary trie is cheap:
 *
 *   - a stack is a node id: a node is (parent node, element index), interned
 *     in a hash table, node 0 the empty stack;
 *   - a set of stacks is a sorted array of node ids, interned as a numbered
 *     state;
 *   - the step (state, code point) -> state is cached: ASCII in a 128-entry
 *     table per state, everything else in one hash table.
 *
 * A trie walk then costs a table lookup per byte for states seen before.
 * When the caches pass half their limits, the next accept or mask rebuilds
 * them from the current state alone (compact()).
 */
#include "sampling/gbnf.h"
#include "core/sort.h"
#include "tokenizer/vocab_trie.h"
#include <xtc_blocking.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ST_DEAD (-1)   /* the empty stack set: nothing can follow */
#define ST_FAIL (-2)   /* a limit was hit */
#define ST_UNKNOWN (-3)

typedef struct {
    uint32_t parent;
    uint32_t elem;
} GbNode;

typedef struct {
    uint32_t off, n;      /* node ids at set_pool[off .. off + n) */
    uint32_t hash;
    int      can_end;     /* holds the empty stack */
    int32_t *ascii;       /* code point < 128 -> state, ST_UNKNOWN until computed */
    uint64_t *mask;       /* the tokens allowed here (bit per token), once computed */
    int32_t  canon;       /* the state whose mask this one shares (mask_key), ST_UNKNOWN */
} GbSet;

typedef struct {
    uint64_t key;         /* state << 21 | code point, + 1 (0 = empty slot) */
    int32_t  to;
} GbTrans;

/* A mask computed on the blocking pool (gbnf_state_prefetch). `pending`:
 * a mask is wanted for the current position and no thread has started it;
 * `walking`: a pool job is computing it and owns the whole state, so every
 * public call waits for it. A public call that finds the mask pending
 * claims it (clears `pending`) and walks on its own thread, so it never
 * waits for the pool's queue. A job that starts and finds nothing pending
 * does nothing. Each submitted job holds a reference (`refs`, with the
 * state's own), so the struct outlives a state freed while a claimed job
 * is still queued; the last reference frees it. `mask` holds the tokens
 * allowed at the current position while `valid` (cleared by an accept). */
typedef struct {
    pthread_mutex_t mu;
    pthread_cond_t  cv;
    GbnfState      *st;             /* NULL once the state is freed */
    int             refs;
    int             pending;
    int             walking;
    int             valid;
    const TnVocabTrie *vt;
    unsigned long long serial;    /* vocab_trie_serial(vt) */
    unsigned char  *mask;
    size_t          cap;
} GbPrefetch;

struct GbnfState {
    const GbnfGrammar *g;
    GbPrefetch *pf;                 /* NULL until the first prefetch */

    GbNode   *nodes;
    uint32_t  n_nodes, cap_nodes;
    uint32_t *node_hash;            /* node id + 1; 0 = empty */
    uint32_t  node_hash_cap;
    uint32_t *seen;                 /* per node: the advance generation that saw it */
    uint32_t  seen_gen;

    GbSet    *sets;
    uint32_t  n_sets, cap_sets;
    uint32_t *set_pool;
    uint32_t  pool_used, pool_cap;
    uint32_t *set_hash;             /* state + 1; 0 = empty */
    uint32_t  set_hash_cap;

    GbTrans  *trans;
    uint32_t  n_trans, trans_cap;

    uint32_t *todo, *out;           /* scratch for one step */
    uint32_t  cap_todo, cap_out, n_out;

    long long work;                 /* stack operations in this call */
    long long looks;                /* class lookups and node slots (GBNF_MAX_LOOKS) */
    unsigned long long work_done;   /* the earlier calls' (gbnf_state_work) */
    size_t    bytes;                /* heap bytes this state holds (charged to g_gbnf_bytes) */
    unsigned long long mask_trie;   /* vocab_trie_serial of the cached masks and canon */
    unsigned long long walks;       /* trie walks done (gbnf_state_walks) */
    size_t    mask_bytes;           /* bytes in the cached masks */
    size_t    mask_words;           /* 64-bit words per cached mask (the trie's tokens) */
    int32_t   cur;                  /* the current state */
    uint32_t  partial;              /* bits of an unfinished UTF-8 character */
    int       n_remain;             /* its bytes still to come */
    int       over;                 /* an allocation failed on the budget, not on malloc */
    int       failed;
    char      error[128];
};

static int set_fail(GbnfState *st, const char *why) {
    if (!st->failed) snprintf(st->error, sizeof(st->error), "%s", why);
    st->failed = 1;
    return ST_FAIL;
}

/* This call's work in stack operations, its looks by the share of their limit. */
static unsigned long long call_work(const GbnfState *st) {
    return (unsigned long long)(st->work + st->looks / (GBNF_MAX_LOOKS / GBNF_MAX_WORK));
}

/* Starts a call's work count; the earlier calls' stays in work_done. */
static void call_begin(GbnfState *st) {
    st->work_done += call_work(st);
    st->work = st->looks = 0;
}

/* ── Memory: one budget for every state in the process ──────────────────── */

static atomic_size_t g_gbnf_bytes;
static atomic_size_t g_gbnf_limit;   /* 0 = no limit */

void gbnf_memory_limit_set(size_t bytes) { atomic_store(&g_gbnf_limit, bytes); }
size_t gbnf_memory_used(void) { return atomic_load(&g_gbnf_bytes); }

/* Charges `more` bytes to the state and the budget; 0 when the budget
 * cannot take them (nothing charged). */
static int charge(GbnfState *st, size_t more) {
    size_t limit = atomic_load(&g_gbnf_limit);
    size_t now = atomic_fetch_add(&g_gbnf_bytes, more) + more;
    if (limit && now > limit) {
        atomic_fetch_sub(&g_gbnf_bytes, more);
        return 0;
    }
    st->bytes += more;
    return 1;
}

static void uncharge(GbnfState *st, size_t less) {
    st->bytes -= less;
    atomic_fetch_sub(&g_gbnf_bytes, less);
}

/* realloc of a buffer the state holds, from old_bytes to new_bytes,
 * charged to the budget. NULL (the buffer unchanged) when out of memory or
 * over the budget; st->over says which. */
static void *st_realloc(GbnfState *st, void *p, size_t old_bytes, size_t new_bytes) {
    if (new_bytes > old_bytes && !charge(st, new_bytes - old_bytes)) { st->over = 1; return NULL; }
    void *np = realloc(p, new_bytes ? new_bytes : 1);
    if (!np) {
        if (new_bytes > old_bytes) uncharge(st, new_bytes - old_bytes);
        return NULL;
    }
    if (new_bytes < old_bytes) uncharge(st, old_bytes - new_bytes);
    return np;
}

static void *st_calloc(GbnfState *st, size_t n, size_t size) {
    if (!charge(st, n * size)) { st->over = 1; return NULL; }
    void *p = calloc(n ? n : 1, size);
    if (!p) uncharge(st, n * size);
    return p;
}

static void st_free(GbnfState *st, void *p, size_t bytes) {
    if (!p) return;
    free(p);
    uncharge(st, bytes);
}

/* The reason a failed allocation gives: the budget, or memory itself. */
static const char *oom_why(GbnfState *st) {
    return st->over ? "the server's grammar memory is full (--grammar-memory-mb); retry the request" : "out of memory";
}

static int grow_st(GbnfState *st, void **p, uint32_t *cap, uint32_t need, size_t elem, uint32_t first) {
    if (need <= *cap) return 1;
    uint32_t c = *cap ? *cap : first;
    while (c < need) c *= 2;
    void *np = st_realloc(st, *p, (size_t)*cap * elem, (size_t)c * elem);
    if (!np) return 0;
    *p = np;
    *cap = c;
    return 1;
}
#define grow(p, cap, need, elem, first) grow_st(st, p, cap, need, elem, first)

static uint32_t mix(uint32_t h, uint32_t v) {
    h ^= v + 0x9e3779b9u + (h << 6) + (h >> 2);
    return h;
}

/* ── Stack nodes ────────────────────────────────────────────────────────── */

/* A node's slot hash. The chain of a repetition has regular (parent, elem)
 * pairs, which mix() leaves in runs of slots: `("a" | "b")?{400}*` probed
 * 195 slots a push. Only the block of 16 elements is hashed: a step over an
 * enum pushes neighbouring elements, which then share a cache line. */
static uint32_t node_slot(uint32_t parent, uint32_t elem) {
    const uint64_t block = ((uint64_t)parent << 32) | elem >> 4;
    return (uint32_t)((block * 0x9E3779B97F4A7C15ull) >> 32) << 4 | (elem & 15);
}

static int node_hash_grow(GbnfState *st) {
    uint32_t cap = st->node_hash_cap ? st->node_hash_cap * 2 : 1024;
    uint32_t *nh = (uint32_t *)st_calloc(st, cap, sizeof(uint32_t));
    if (!nh) return 0;
    for (uint32_t id = 1; id < st->n_nodes; id++) {
        uint32_t i = node_slot(st->nodes[id].parent, st->nodes[id].elem) & (cap - 1);
        while (nh[i]) i = (i + 1) & (cap - 1);
        nh[i] = id + 1;
    }
    st_free(st, st->node_hash, (size_t)st->node_hash_cap * sizeof(uint32_t));
    st->node_hash = nh;
    st->node_hash_cap = cap;
    return 1;
}

/* The stack `parent` with element `elem` pushed on top. */
static int32_t push_node(GbnfState *st, uint32_t parent, uint32_t elem) {
    if ((st->n_nodes + 1) * 2 > st->node_hash_cap && !node_hash_grow(st))
        return set_fail(st, oom_why(st));
    uint32_t i = node_slot(parent, elem) & (st->node_hash_cap - 1);
    for (; st->node_hash[i]; i = (i + 1) & (st->node_hash_cap - 1)) {
        st->looks++;
        const GbNode *nd = &st->nodes[st->node_hash[i] - 1];
        if (nd->parent == parent && nd->elem == elem) return (int32_t)(st->node_hash[i] - 1);
    }
    if (st->n_nodes >= GBNF_MAX_NODES) return set_fail(st, "grammar needs too many stack nodes");
    if (st->n_nodes == st->cap_nodes) {
        uint32_t old = st->cap_nodes;
        if (!grow((void **)&st->nodes, &st->cap_nodes, st->n_nodes + 1, sizeof(GbNode), 1024))
            return set_fail(st, oom_why(st));
        uint32_t *ns = (uint32_t *)st_realloc(st, st->seen, (size_t)old * sizeof(uint32_t),
                                              (size_t)st->cap_nodes * sizeof(uint32_t));
        if (!ns) return set_fail(st, oom_why(st));
        memset(ns + old, 0, (st->cap_nodes - old) * sizeof(uint32_t));
        st->seen = ns;
    }
    uint32_t id = st->n_nodes++;
    st->nodes[id].parent = parent;
    st->nodes[id].elem = elem;
    st->node_hash[i] = id + 1;
    return (int32_t)id;
}

/* ── Element helpers (llama.cpp's) ──────────────────────────────────────── */

static int is_end_of_seq(const GbElem *e) {
    return e->type == GB_END || e->type == GB_ALT;
}

/* A class of at most this many elements is scanned in order, which takes
 * less time than bisecting it. */
#define CLASS_SHORT 8

/* 1 when a class that spans [low, high] in part lists a character or range
 * of it; for a long class. */
static int class_bisect(const GbElem *e, uint32_t low, uint32_t high, long long *looks) {
    /* The last entry that starts at or before `high` decides: the earlier
     * ones end earlier. */
    const GbElem *a = e, *b = e + e->len;
    while (b - a > 1) {
        const GbElem *m = a + (b - a) / 2;
        if (m->type == GB_CHAR_RNG_UPPER) m++;   /* to the next entry's start */
        if (m == b) break;
        ++*looks;
        if (m->value <= high) a = m;
        else b = m;
    }
    ++*looks;
    return a[a[1].type == GB_CHAR_RNG_UPPER].value >= low;
}

/* 1 when the class at e lists a character or range that meets
 * [low, high]. Adds its cost to *looks (GBNF_MAX_LOOKS). */
static inline int class_lists(const GbElem *e, uint32_t low, uint32_t high, long long *looks) {
    const uint32_t len = e->len;
    if (len == 1) { ++*looks; return low <= e->value && e->value <= high; }
    if (len == 2) {
        /* A range, or a letter in both cases. An enum puts thousands of
         * them on the stacks and no branch on them can be predicted. */
        const uint32_t v = e[0].value, w = e[1].value;
        ++*looks;
        if (e[1].type == GB_CHAR_RNG_UPPER) return (v <= high) & (low <= w);
        return ((v <= high) & (low <= v)) | ((w <= high) & (low <= w));
    }
    /* Most characters fall outside most classes. */
    if (high < e->value || low > e[len - 1].value) { ++*looks; return 0; }
    if (len > CLASS_SHORT) {
        long long n = 0;   /* its own, so that the caller's count can stay in a register */
        const int hit = class_bisect(e, low, high, &n);
        *looks += n;
        return hit;
    }
    *looks += (len + 1) / 2;
    /* The first entry that reaches `low` decides: the later ones start
     * later. The last one reaches it. */
    for (;; e++) {
        const uint32_t start = e->value;
        if (e[1].type == GB_CHAR_RNG_UPPER) e++;
        if (e->value >= low) return start <= high;
    }
}

/* 1 when the class at e matches code point cp. */
static int match_char(const GbElem *e, uint32_t cp, long long *looks) {
    if (e->type == GB_CHAR_ANY) { ++*looks; return 1; }
    if (e->len == 1) { ++*looks; return (e->value == cp) == (e->type == GB_CHAR); }
    return class_lists(e, cp, cp, looks) == (e->type == GB_CHAR);
}

/* 1 when some completion of a partial UTF-8 character (bits `value`,
 * n_remain continuation bytes still to come) could match the class at e;
 * for [^...], when the class lists none of the completions. */
static int match_partial(const GbElem *e, uint32_t value, int n_remain, long long *looks) {
    if (n_remain < 0 || (n_remain == 1 && value < 2)) return 0;
    if (e->type == GB_CHAR_ANY) { ++*looks; return 1; }
    uint32_t low = value << (n_remain * 6);
    uint32_t high = low | ((1u << (n_remain * 6)) - 1);
    if (low == 0) low = n_remain == 2 ? 1u << 11 : n_remain == 3 ? 1u << 16 : low;
    return class_lists(e, low, high, looks) == (e->type == GB_CHAR);
}

/* ── Stack sets ─────────────────────────────────────────────────────────── */

static int add_out(GbnfState *st, uint32_t node) {
    if (st->n_out >= GBNF_MAX_STACKS) return set_fail(st, "grammar is too ambiguous (too many stacks)");
    if (!grow((void **)&st->out, &st->cap_out, st->n_out + 1, sizeof(uint32_t), 64))
        return set_fail(st, oom_why(st));
    st->out[st->n_out++] = node;
    return 0;
}

/* Expands `stack` until every stack's top is a character class (or it is
 * empty), adding those to st->out; st->seen dedups within one step. */
static int advance(GbnfState *st, uint32_t stack) {
    const GbElem *E = st->g->elems;
    uint32_t n_todo = 0;
    if (!grow((void **)&st->todo, &st->cap_todo, 1, sizeof(uint32_t), 64)) return set_fail(st, oom_why(st));
    st->todo[n_todo++] = stack;
    while (n_todo > 0) {
        uint32_t cur = st->todo[--n_todo];
        if (++st->work > GBNF_MAX_WORK) return set_fail(st, "grammar needs too much work per token");
        if (st->seen[cur] == st->seen_gen) continue;
        st->seen[cur] = st->seen_gen;
        if (cur == 0) { if (add_out(st, 0) < 0) return ST_FAIL; continue; }
        const GbElem *pos = &E[st->nodes[cur].elem];
        if (pos->type != GB_RULE_REF) { if (add_out(st, cur) < 0) return ST_FAIL; continue; }
        /* Pop the reference, push what follows it, then each alternative. */
        int32_t base = (int32_t)st->nodes[cur].parent;
        if (!is_end_of_seq(pos + 1)) base = push_node(st, (uint32_t)base, (uint32_t)(pos + 1 - E));
        if (base < 0) return ST_FAIL;
        const uint32_t *alts = st->g->alts;
        for (uint32_t a = st->g->alt_start[pos->value]; a < st->g->alt_start[pos->value + 1]; a++) {
            int32_t ns = is_end_of_seq(&E[alts[a]]) ? base : push_node(st, (uint32_t)base, alts[a]);
            if (ns < 0) return ST_FAIL;
            if (!grow((void **)&st->todo, &st->cap_todo, n_todo + 1, sizeof(uint32_t), 64))
                return set_fail(st, oom_why(st));
            st->todo[n_todo++] = (uint32_t)ns;
        }
    }
    return 0;
}

static int cmp_u32(const void *a, const void *b) {
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return x < y ? -1 : x > y;
}

static int set_hash_grow(GbnfState *st) {
    uint32_t cap = st->set_hash_cap ? st->set_hash_cap * 2 : 256;
    uint32_t *nh = (uint32_t *)st_calloc(st, cap, sizeof(uint32_t));
    if (!nh) return 0;
    for (uint32_t id = 0; id < st->n_sets; id++) {
        uint32_t i = st->sets[id].hash & (cap - 1);
        while (nh[i]) i = (i + 1) & (cap - 1);
        nh[i] = id + 1;
    }
    st_free(st, st->set_hash, (size_t)st->set_hash_cap * sizeof(uint32_t));
    st->set_hash = nh;
    st->set_hash_cap = cap;
    return 1;
}

/* Interns st->out (sorted, distinct) as a state. ST_DEAD when empty. */
static int32_t intern_out(GbnfState *st) {
    if (st->n_out == 0) return ST_DEAD;
    tn_sort(st->out, st->n_out, sizeof(uint32_t), cmp_u32);
    uint32_t h = st->n_out;
    for (uint32_t k = 0; k < st->n_out; k++) h = mix(h, st->out[k]);
    if ((st->n_sets + 1) * 2 > st->set_hash_cap && !set_hash_grow(st)) return set_fail(st, oom_why(st));
    uint32_t i = h & (st->set_hash_cap - 1);
    for (; st->set_hash[i]; i = (i + 1) & (st->set_hash_cap - 1)) {
        const GbSet *s = &st->sets[st->set_hash[i] - 1];
        if (s->hash == h && s->n == st->n_out &&
            memcmp(st->set_pool + s->off, st->out, st->n_out * sizeof(uint32_t)) == 0)
            return (int32_t)(st->set_hash[i] - 1);
    }
    if (st->n_sets >= GBNF_MAX_STATES) return set_fail(st, "grammar needs too many states");
    if (st->pool_used + st->n_out > GBNF_MAX_POOL) return set_fail(st, "grammar needs too many stacks");
    if (!grow((void **)&st->sets, &st->cap_sets, st->n_sets + 1, sizeof(GbSet), 64) ||
        !grow((void **)&st->set_pool, &st->pool_cap, st->pool_used + st->n_out, sizeof(uint32_t), 1024))
        return set_fail(st, oom_why(st));
    GbSet *s = &st->sets[st->n_sets];
    s->off = st->pool_used;
    s->n = st->n_out;
    s->hash = h;
    s->can_end = st->out[0] == 0;
    s->ascii = NULL;
    s->mask = NULL;
    s->canon = ST_UNKNOWN;
    memcpy(st->set_pool + s->off, st->out, st->n_out * sizeof(uint32_t));
    st->pool_used += st->n_out;
    st->set_hash[i] = st->n_sets + 1;
    return (int32_t)st->n_sets++;
}

/* Starts a step: no stacks out yet, nothing seen. */
static void step_begin(GbnfState *st) {
    st->n_out = 0;
    if (++st->seen_gen == 0) {   /* wrapped: clear the marks */
        memset(st->seen, 0, st->cap_nodes * sizeof(uint32_t));
        st->seen_gen = 1;
    }
}

/* The state after code point cp in state `from` (uncached). */
static int32_t compute_step(GbnfState *st, int32_t from, uint32_t cp) {
    const GbElem *E = st->g->elems;
    step_begin(st);
    /* In locals, which a grammar of thousands of stacks reads that often;
     * the list stays where it is until intern_out(). */
    const uint32_t *stacks = st->set_pool + st->sets[from].off;
    const uint32_t n = st->sets[from].n;
    long long looks = 0;
    for (uint32_t k = 0; k < n; k++) {
        const uint32_t node = stacks[k];
        if (node == 0) continue;
        const GbElem *top = &E[st->nodes[node].elem], *after = top + top->len;
        if (!match_char(top, cp, &looks)) continue;
        int32_t ns = (int32_t)st->nodes[node].parent;
        if (!is_end_of_seq(after)) ns = push_node(st, (uint32_t)ns, (uint32_t)(after - E));
        if (ns < 0 || advance(st, (uint32_t)ns) < 0) return ST_FAIL;
    }
    st->looks += looks;
    if (st->looks > GBNF_MAX_LOOKS) return set_fail(st, "grammar needs too much work per token");
    return intern_out(st);
}

static int trans_grow(GbnfState *st) {
    uint32_t cap = st->trans_cap ? st->trans_cap * 2 : 1024;
    GbTrans *nt = (GbTrans *)st_calloc(st, cap, sizeof(GbTrans));
    if (!nt) return 0;
    for (uint32_t i = 0; i < st->trans_cap; i++) {
        if (!st->trans[i].key) continue;
        uint32_t j = (uint32_t)(st->trans[i].key * 0x9E3779B97F4A7C15ull >> 40) & (cap - 1);
        while (nt[j].key) j = (j + 1) & (cap - 1);
        nt[j] = st->trans[i];
    }
    st_free(st, st->trans, (size_t)st->trans_cap * sizeof(GbTrans));
    st->trans = nt;
    st->trans_cap = cap;
    return 1;
}

/* The state after code point cp, cached. ST_DEAD or ST_FAIL otherwise. */
static int32_t step_cp(GbnfState *st, int32_t from, uint32_t cp) {
    if (cp < 128) {
        GbSet *s = &st->sets[from];
        if (!s->ascii) {
            s->ascii = (int32_t *)st_realloc(st, NULL, 0, 128 * sizeof(int32_t));
            if (!s->ascii) return set_fail(st, oom_why(st));
            for (int i = 0; i < 128; i++) s->ascii[i] = ST_UNKNOWN;
        }
        if (s->ascii[cp] != ST_UNKNOWN) return s->ascii[cp];
        int32_t to = compute_step(st, from, cp);
        if (to != ST_FAIL) st->sets[from].ascii[cp] = to;
        return to;
    }
    uint64_t key = (((uint64_t)from << 21) | cp) + 1;
    if ((st->n_trans + 1) * 2 > st->trans_cap && !trans_grow(st)) return set_fail(st, oom_why(st));
    uint32_t i = (uint32_t)(key * 0x9E3779B97F4A7C15ull >> 40) & (st->trans_cap - 1);
    for (; st->trans[i].key; i = (i + 1) & (st->trans_cap - 1))
        if (st->trans[i].key == key) return st->trans[i].to;
    if (st->n_trans >= GBNF_MAX_TRANS) return set_fail(st, "grammar needs too many transitions");
    int32_t to = compute_step(st, from, cp);   /* leaves the table alone: slot i stays free */
    if (to == ST_FAIL) return to;
    st->trans[i].key = key;
    st->trans[i].to = to;
    st->n_trans++;
    return to;
}

/* 1 when some stack of the state could take a completion of the partial
 * character, else 0; -1 when the call has looked at too much. */
static int partial_ok(GbnfState *st, int32_t state, uint32_t value, int n_remain) {
    const uint32_t *stacks = st->set_pool + st->sets[state].off;
    const uint32_t n = st->sets[state].n;
    long long looks = 0;
    int hit = 0;
    for (uint32_t k = 0; k < n && !hit; k++) {
        const uint32_t node = stacks[k];
        hit = node && match_partial(&st->g->elems[st->nodes[node].elem], value, n_remain, &looks);
    }
    st->looks += looks;
    if (st->looks > GBNF_MAX_LOOKS) {
        set_fail(st, "grammar needs too much work per token");
        return -1;
    }
    return hit;
}

/* One byte: (state, partial, n_remain) -> the next. Returns 1 accepted,
 * 0 rejected, -1 failed. */
typedef struct { int32_t state; uint32_t partial; int n_remain; } ByteState;

static int step_byte(GbnfState *st, const ByteState *in, unsigned char b, ByteState *out) {
    uint32_t cp;
    if (in->n_remain == 0) {
        if (b < 0x80) {
            cp = b;
        } else {
            /* A lead byte (C0/C1 and F5.. never start a valid character). */
            int len = (b >= 0xC2 && b <= 0xDF) ? 2 : (b & 0xF0) == 0xE0 ? 3 : (b >= 0xF0 && b <= 0xF4) ? 4 : 0;
            if (!len) return 0;
            out->state = in->state;
            out->partial = b & (0x7Fu >> len);
            out->n_remain = len - 1;
            return partial_ok(st, in->state, out->partial, out->n_remain);
        }
    } else {
        if ((b & 0xC0) != 0x80) return 0;
        uint32_t v = (in->partial << 6) | (b & 0x3Fu);
        if (in->n_remain > 1) {
            out->state = in->state;
            out->partial = v;
            out->n_remain = in->n_remain - 1;
            return partial_ok(st, in->state, v, out->n_remain);
        }
        cp = v;
    }
    int32_t to = step_cp(st, in->state, cp);
    if (to == ST_FAIL) return -1;
    if (to == ST_DEAD) return 0;
    out->state = to;
    out->partial = 0;
    out->n_remain = 0;
    return 1;
}

/* ── Compaction ─────────────────────────────────────────────────────────── */

/* Drops every cached mask (another trie, or the mask budget is spent). */
static void drop_masks(GbnfState *st) {
    for (uint32_t i = 0; i < st->n_sets; i++) {
        st_free(st, st->sets[i].mask, st->sets[i].mask ? st->mask_words * 8 : 0);
        st->sets[i].mask = NULL;
    }
    st->mask_bytes = 0;
}

/* The per-state tables of states [0, n). */
static void free_set_tables(GbnfState *st) {
    for (uint32_t i = 0; i < st->n_sets; i++) {
        st_free(st, st->sets[i].ascii, 128 * sizeof(int32_t));
        st_free(st, st->sets[i].mask, st->sets[i].mask ? st->mask_words * 8 : 0);
        st->sets[i].ascii = NULL;
        st->sets[i].mask = NULL;
    }
    st->mask_bytes = 0;
}

static void clear_caches(GbnfState *st) {
    free_set_tables(st);
    st->n_sets = 0;
    st->pool_used = 0;
    if (st->set_hash) memset(st->set_hash, 0, st->set_hash_cap * sizeof(uint32_t));
    st->n_trans = 0;
    if (st->trans) memset(st->trans, 0, st->trans_cap * sizeof(GbTrans));
    st->n_nodes = 1;                 /* node 0, the empty stack */
    if (st->node_hash) memset(st->node_hash, 0, st->node_hash_cap * sizeof(uint32_t));
    memset(st->seen, 0, st->cap_nodes * sizeof(uint32_t));
    st->seen_gen = 0;
}

/* Rebuilds the caches from the current state alone, once they pass half
 * their limits (a long generation keeps meeting new states). */
static int compact(GbnfState *st) {
    if (st->n_nodes < GBNF_MAX_NODES / 2 && st->n_sets < GBNF_MAX_STATES / 2 &&
        st->pool_used < GBNF_MAX_POOL / 2 && st->n_trans < GBNF_MAX_TRANS / 2)
        return 0;
    const GbSet *s = &st->sets[st->cur];
    uint32_t total = 0;
    for (uint32_t k = 0; k < s->n; k++)
        for (uint32_t nd = st->set_pool[s->off + k]; nd; nd = st->nodes[nd].parent) total++;
    /* Each stack as its element indexes, bottom first, after its length. */
    uint32_t *paths = (uint32_t *)malloc((total + s->n + 1) * sizeof(uint32_t));
    if (!paths) return set_fail(st, oom_why(st));
    uint32_t n_stacks = s->n, w = 0;
    for (uint32_t k = 0; k < n_stacks; k++) {
        uint32_t len = 0, nd = st->set_pool[st->sets[st->cur].off + k];
        for (uint32_t q = nd; q; q = st->nodes[q].parent) len++;
        paths[w++] = len;
        for (uint32_t q = nd, i = 0; q; q = st->nodes[q].parent, i++) paths[w + len - 1 - i] = st->nodes[q].elem;
        w += len;
    }
    clear_caches(st);
    step_begin(st);
    int rc = 0;
    for (uint32_t k = 0, r = 0; rc == 0 && k < n_stacks; k++) {
        uint32_t len = paths[r++];
        int32_t nd = 0;
        for (uint32_t i = 0; i < len && nd >= 0; i++) nd = push_node(st, (uint32_t)nd, paths[r + i]);
        r += len;
        rc = nd < 0 ? ST_FAIL : add_out(st, (uint32_t)nd);
    }
    free(paths);
    if (rc < 0) return ST_FAIL;
    st->cur = intern_out(st);
    return st->cur < 0 ? ST_FAIL : 0;
}

/* ── Public API ─────────────────────────────────────────────────────────── */

/* ── Masks on the blocking pool ─────────────────────────────────────────── */

/* Takes the state back from the prefetch: a mask not yet started is
 * claimed (the caller walks it itself if it needs it), one being walked is
 * waited for. Every public call starts here, so a pool job owns the whole
 * state while it walks. */
static void pf_wait(const GbnfState *st) {
    GbPrefetch *pf = st->pf;
    if (!pf) return;
    pthread_mutex_lock(&pf->mu);
    pf->pending = 0;
    while (pf->walking) pthread_cond_wait(&pf->cv, &pf->mu);
    pthread_mutex_unlock(&pf->mu);
}

/* Drops one reference; the last one frees the struct. */
static void pf_unref(GbPrefetch *pf) {
    pthread_mutex_lock(&pf->mu);
    int last = --pf->refs == 0;
    pthread_mutex_unlock(&pf->mu);
    if (!last) return;
    pthread_mutex_destroy(&pf->mu);
    pthread_cond_destroy(&pf->cv);
    free(pf);
}

/* The state lets go of its prefetch (after pf_wait): the mask is returned
 * to the budget now; the struct goes with the last queued job. */
static void pf_release(GbnfState *st) {
    GbPrefetch *pf = st->pf;
    if (!pf) return;
    st_free(st, pf->mask, pf->cap);
    pthread_mutex_lock(&pf->mu);
    pf->mask = NULL;
    pf->cap = 0;
    pf->st = NULL;
    pthread_mutex_unlock(&pf->mu);
    st->pf = NULL;
    pf_unref(pf);
}

static int mask_now(GbnfState *st, const TnVocabTrie *vt, unsigned char *allowed);

/* The pool job: the mask at the current position into pf->mask, unless a
 * public call claimed it first. A limit that fails the state fails it
 * here; the next call sees st->failed. */
static int prefetch_run(void *arg) {
    GbPrefetch *pf = (GbPrefetch *)arg;
    pthread_mutex_lock(&pf->mu);
    int mine = pf->pending;
    pf->pending = 0;
    /* A job whose mask was claimed (or taken by a later job) leaves
     * walking alone: another job may own the state. */
    if (mine) pf->walking = 1;
    pthread_mutex_unlock(&pf->mu);
    if (mine) {
        memset(pf->mask, 0, (size_t)vocab_trie_n_tokens(pf->vt));
        int rc = mask_now(pf->st, pf->vt, pf->mask);
        pthread_mutex_lock(&pf->mu);
        pf->valid = rc == 0;
        pf->walking = 0;
        pthread_cond_broadcast(&pf->cv);
        pthread_mutex_unlock(&pf->mu);
    }
    pf_unref(pf);
    return 0;
}

int gbnf_state_prefetch(GbnfState *st, const TnVocabTrie *vt) {
    pf_wait(st);
    if (st->failed || !vt) return -1;
    if (!st->pf) {
        GbPrefetch *pf = (GbPrefetch *)calloc(1, sizeof(*pf));
        if (!pf) return -1;
        if (pthread_mutex_init(&pf->mu, NULL) != 0) { free(pf); return -1; }
        if (pthread_cond_init(&pf->cv, NULL) != 0) { pthread_mutex_destroy(&pf->mu); free(pf); return -1; }
        pf->st = st;
        pf->refs = 1;   /* the state's */
        st->pf = pf;
    }
    GbPrefetch *pf = st->pf;
    if (pf->valid && pf->serial == vocab_trie_serial(vt)) return 0;
    size_t n = (size_t)vocab_trie_n_tokens(vt);
    if (pf->cap < n) {
        unsigned char *m = (unsigned char *)st_realloc(st, pf->mask, pf->cap, n);
        st->over = 0;   /* no prefetch: the next mask is walked on the caller's thread */
        if (!m) return -1;
        pf->mask = m;
        pf->cap = n;
    }
    pthread_mutex_lock(&pf->mu);
    pf->vt = vt;
    pf->serial = vocab_trie_serial(vt);
    pf->valid = 0;
    pf->pending = 1;
    pf->refs++;     /* the job's */
    pthread_mutex_unlock(&pf->mu);
    if (xtc_blocking_submit(prefetch_run, pf) != XTC_OK) {
        pthread_mutex_lock(&pf->mu);
        pf->pending = 0;
        pf->refs--;
        pthread_mutex_unlock(&pf->mu);
        return -1;
    }
    return 0;
}

GbnfState *gbnf_state_new(const GbnfGrammar *g, char *err, size_t err_size) {
    if (err && err_size) err[0] = '\0';
    GbnfState *st = (GbnfState *)calloc(1, sizeof(*st));
    if (!st || !g) { free(st); if (err && err_size) snprintf(err, err_size, "out of memory"); return NULL; }
    st->g = g;
    st->n_nodes = 1;
    if (!grow((void **)&st->nodes, &st->cap_nodes, 1, sizeof(GbNode), 1024) ||
        !(st->seen = (uint32_t *)st_calloc(st, st->cap_nodes, sizeof(uint32_t)))) {
        if (err && err_size) snprintf(err, err_size, "%s", oom_why(st));
        gbnf_state_free(st);
        return NULL;
    }
    st->nodes[0].parent = 0;
    st->nodes[0].elem = UINT32_MAX;
    /* One stack per alternative of root, expanded. */
    const GbElem *E = g->elems;
    step_begin(st);
    int rc = 0;
    for (uint32_t a = g->alt_start[g->root]; rc == 0 && a < g->alt_start[g->root + 1]; a++) {
        int32_t s = is_end_of_seq(&E[g->alts[a]]) ? 0 : push_node(st, 0, g->alts[a]);
        rc = s < 0 ? ST_FAIL : advance(st, (uint32_t)s);
    }
    st->cur = rc < 0 ? ST_FAIL : intern_out(st);
    if (st->cur < 0) {
        if (err && err_size) snprintf(err, err_size, "%s", st->failed ? st->error : "grammar matches nothing");
        gbnf_state_free(st);
        return NULL;
    }
    return st;
}

void gbnf_state_free(GbnfState *st) {
    if (!st) return;
    pf_wait(st);
    pf_release(st);
    free_set_tables(st);
    free(st->nodes);
    free(st->node_hash);
    free(st->seen);
    free(st->sets);
    free(st->set_pool);
    free(st->set_hash);
    free(st->trans);
    free(st->todo);
    free(st->out);
    /* Every buffer above was charged through st->bytes. */
    atomic_fetch_sub(&g_gbnf_bytes, st->bytes);
    free(st);
}

static int run_bytes(GbnfState *st, const char *bytes, size_t n, ByteState *bs) {
    bs->state = st->cur;
    bs->partial = st->partial;
    bs->n_remain = st->n_remain;
    for (size_t i = 0; i < n; i++) {
        ByteState next;
        int rc = step_byte(st, bs, (unsigned char)bytes[i], &next);
        if (rc <= 0) return rc;
        *bs = next;
    }
    return 1;
}

int gbnf_state_test(GbnfState *st, const char *bytes, size_t n) {
    pf_wait(st);
    if (st->failed || compact(st) < 0) return -1;
    call_begin(st);
    ByteState bs;
    return run_bytes(st, bytes, n, &bs);
}

int gbnf_state_accept(GbnfState *st, const char *bytes, size_t n) {
    pf_wait(st);
    if (st->failed || compact(st) < 0) return -1;
    call_begin(st);
    ByteState bs;
    int rc = run_bytes(st, bytes, n, &bs);
    if (rc <= 0) return -1;
    if (st->pf) st->pf->valid = 0;   /* a new position: the prefetched mask is stale */
    st->cur = bs.state;
    st->partial = bs.partial;
    st->n_remain = bs.n_remain;
    return 0;
}

int gbnf_state_can_end(const GbnfState *st) {
    pf_wait(st);
    return !st->failed && st->n_remain == 0 && st->sets[st->cur].can_end;
}

/* The trie walk keeps one ByteState per depth. */
typedef struct {
    GbnfState *st;
    ByteState *lv;
    int        failed;
} WalkCtx;

static int walk_enter(void *ctx, int depth, unsigned char byte) {
    WalkCtx *w = (WalkCtx *)ctx;
    if (w->failed) return 0;
    int rc = step_byte(w->st, &w->lv[depth - 1], byte, &w->lv[depth]);
    if (rc < 0) w->failed = 1;
    return rc > 0;
}

/* ── Mask cache ─────────────────────────────────────────────────────────── */

/* Element e with a bounded repetition chain's index clamped to d: a node
 * inside r_i (i > d) becomes the same node inside r_d (gbnf.h, rep_index;
 * the chain's rules have consecutive ids and the same layout). */
static uint32_t clamp_elem(const GbnfGrammar *g, uint32_t e, uint32_t d) {
    uint32_t r = g->elem_rule[e], i = g->rep_index[r];
    if (i <= d) return e;
    uint32_t rd = r - (i - d);
    return g->rule_start[rd] + (e - g->rule_start[r]);
}

static int needs_clamp(const GbnfState *st, uint32_t node, uint32_t d) {
    for (; node; node = st->nodes[node].parent)
        if (st->g->rep_index[st->g->elem_rule[st->nodes[node].elem]] > d) return 1;
    return 0;
}

/* The state `from` with every chain index above d clamped to d.
 *
 * A chain node at index i allows i more items once the one in progress
 * ends. Text of at most d bytes needs at most d non-empty items, and empty
 * ones can be left out, so a token of at most d bytes cannot tell index i
 * from index j when both are at least d: the two states allow the same
 * tokens. With d the trie's
 * depth, every position of a long bounded string (`char{0,1000}`) maps to
 * one state, whose mask is walked once. Returns the state, or ST_FAIL. */
static int32_t canon_state(GbnfState *st, int32_t from, uint32_t d) {
    const GbSet *s = &st->sets[from];
    int any = 0;
    for (uint32_t k = 0; k < s->n && !any; k++) any = needs_clamp(st, st->set_pool[s->off + k], d);
    if (!any) return from;
    uint32_t n_stacks = s->n, total = 0;
    for (uint32_t k = 0; k < n_stacks; k++)
        for (uint32_t nd = st->set_pool[s->off + k]; nd; nd = st->nodes[nd].parent) total++;
    /* The stacks' elements first, since the nodes link from the top down and
     * a stack is rebuilt from the bottom up; then each stack rebuilt with
     * its elements clamped. */
    uint32_t *path = (uint32_t *)malloc((total + n_stacks + 1) * sizeof(uint32_t));
    if (!path) return set_fail(st, oom_why(st));
    uint32_t w = 0;
    for (uint32_t k = 0; k < n_stacks; k++) {
        uint32_t len = 0, top = st->set_pool[st->sets[from].off + k];
        for (uint32_t q = top; q; q = st->nodes[q].parent) len++;
        path[w++] = len;
        uint32_t i = 0;
        for (uint32_t q = top; q; q = st->nodes[q].parent, i++)
            path[w + len - 1 - i] = clamp_elem(st->g, st->nodes[q].elem, d);
        w += len;
    }
    step_begin(st);
    int rc = 0;
    for (uint32_t k = 0, r = 0; rc == 0 && k < n_stacks; k++) {
        uint32_t len = path[r++];
        int32_t nd = 0;
        for (uint32_t i = 0; i < len && nd >= 0; i++) nd = push_node(st, (uint32_t)nd, path[r + i]);
        r += len;
        rc = nd < 0 ? ST_FAIL : add_out(st, (uint32_t)nd);
    }
    free(path);
    if (rc < 0) return ST_FAIL;
    /* Stacks that differed only above d are now equal: keep one of each. */
    tn_sort(st->out, st->n_out, sizeof(uint32_t), cmp_u32);
    uint32_t u = 0;
    for (uint32_t k = 0; k < st->n_out; k++)
        if (u == 0 || st->out[k] != st->out[u - 1]) st->out[u++] = st->out[k];
    st->n_out = u;
    int32_t c = intern_out(st);
    if (c >= 0) st->sets[c].canon = c;
    return c;
}

/* The state whose cached mask serves the current one (no half-done
 * character), computed once per state. A new trie drops every mask. */
static int32_t mask_key(GbnfState *st, const TnVocabTrie *vt) {
    if (st->mask_trie != vocab_trie_serial(vt)) {
        drop_masks(st);
        for (uint32_t i = 0; i < st->n_sets; i++) st->sets[i].canon = ST_UNKNOWN;
        st->mask_trie = vocab_trie_serial(vt);
        st->mask_words = ((size_t)vocab_trie_n_tokens(vt) + 63) / 64;
    }
    int32_t c = st->sets[st->cur].canon;
    if (c != ST_UNKNOWN) return c;
    if (!st->g->rep_index) c = st->cur;
    else {
        int depth = vocab_trie_max_depth(vt);
        c = canon_state(st, st->cur, depth > 1 ? (uint32_t)depth : 1u);
    }
    if (c >= 0) st->sets[st->cur].canon = c;
    return c;
}

/* At a state with no half-done character the mask depends on the state
 * alone, so it is kept per state as a bitset (XGrammar caches per state
 * too); a generation that returns to a state (inside a string, between
 * values) then costs one pass over the bitset instead of a trie walk. */
static int mask_from_cache(const GbnfState *st, int32_t key, const TnVocabTrie *vt, unsigned char *allowed) {
    const GbSet *s = &st->sets[key];
    if (!s->mask) return 0;
    int n = vocab_trie_n_tokens(vt);
    for (int w = 0; w * 64 < n; w++) {
        uint64_t bits = s->mask[w];
        if (bits == ~0ull && w * 64 + 64 <= n) { memset(allowed + w * 64, 1, 64); continue; }
        for (int b = 0; bits; b++, bits >>= 1)
            if (bits & 1) allowed[w * 64 + b] = 1;
    }
    return 1;
}

static void mask_to_cache(GbnfState *st, int32_t key, const TnVocabTrie *vt, const unsigned char *allowed) {
    int n = vocab_trie_n_tokens(vt);
    size_t words = st->mask_words;
    if (words * 8 > GBNF_MAX_MASK_BYTES) return;
    if (st->mask_bytes + words * 8 > GBNF_MAX_MASK_BYTES) drop_masks(st);   /* the budget is spent: start over */
    /* A cache, not state: over the server's budget the mask is just not
     * kept (and the flag that blames the budget is not left set). */
    uint64_t *m = (uint64_t *)st_calloc(st, words, sizeof(uint64_t));
    st->over = 0;
    if (!m) return;
    for (int i = 0; i < n; i++) if (allowed[i]) m[i / 64] |= 1ull << (i % 64);
    st->sets[key].mask = m;
    st->mask_bytes += words * 8;
}

int gbnf_state_allowed(GbnfState *st, const TnVocabTrie *vt, unsigned char *allowed) {
    pf_wait(st);
    if (st->failed) return -1;
    if (st->pf && st->pf->valid && st->pf->serial == vocab_trie_serial(vt)) {
        memcpy(allowed, st->pf->mask, (size_t)vocab_trie_n_tokens(vt));
        return 0;
    }
    return mask_now(st, vt, allowed);
}

/* The mask at the current position, on the calling thread. */
static int mask_now(GbnfState *st, const TnVocabTrie *vt, unsigned char *allowed) {
    if (st->failed || compact(st) < 0) return -1;
    call_begin(st);
    /* Between characters the walk starts from the state that keys the
     * cache, so its transitions are shared by every state it serves. */
    int32_t from = st->cur;
    if (st->n_remain == 0) {
        if ((from = mask_key(st, vt)) < 0) return -1;
        if (mask_from_cache(st, from, vt, allowed)) return 0;
    }
    int depth = vocab_trie_max_depth(vt);
    ByteState *lv = (ByteState *)malloc((size_t)(depth + 1) * sizeof(ByteState));
    if (!lv) { set_fail(st, oom_why(st)); return -1; }
    st->walks++;
    lv[0].state = from;
    lv[0].partial = st->partial;
    lv[0].n_remain = st->n_remain;
    WalkCtx w = { st, lv, 0 };
    TnTrieVisitor v = { walk_enter, NULL, &w };
    vocab_trie_walk(vt, &v, allowed);
    free(lv);
    if (w.failed) return -1;
    if (st->n_remain == 0) mask_to_cache(st, from, vt, allowed);
    return 0;
}

unsigned long long gbnf_state_work(const GbnfState *st) {
    pf_wait(st);
    return st->work_done + call_work(st);
}

unsigned long long gbnf_state_walks(const GbnfState *st) {
    pf_wait(st);
    return st->walks;
}

const char *gbnf_state_error(const GbnfState *st) {
    pf_wait(st);
    return st->failed ? st->error : "";
}
