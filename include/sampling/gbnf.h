#ifndef TN_GBNF_H
#define TN_GBNF_H

/*
 * sampling/gbnf — GBNF grammars (llama.cpp's grammar format) as token masks
 * (2026-11-16, ROADMAP Stage 3.5).
 *
 * gbnf_compile() parses the grammar text into rules: alternatives of
 * sequences of terminals (code points, ranges, negated ranges, ".") and rule
 * references; "*", "+", "?" and "{m,n}" expand into generated rules as
 * llama.cpp's parser does (src/llama-grammar.cpp). Token references
 * (<[id]>, <text>) are refused. A compiled grammar is immutable and may be
 * shared by several sessions.
 *
 * A GbnfState is one generation's position in the grammar: a set of
 * pushdown stacks (llama.cpp's llama_grammar_stacks) plus the bytes of an
 * unfinished UTF-8 character. Stacks are interned (a stack is a node with a
 * parent), stack sets are interned as numbered states, and the transition
 * (state, code point) -> state is cached, so a mask walk over the
 * vocabulary trie costs one table lookup per byte once the states it meets
 * have been seen. A state is owned by one session; it is not thread-safe.
 *
 * Limits (a grammar can come from a request): text GBNF_MAX_TEXT bytes,
 * GBNF_MAX_RULES rules, GBNF_MAX_ELEMS elements, parentheses nested
 * GBNF_MAX_NESTING deep, repetitions as llama.cpp's (2000). Left recursion
 * that leaves something to match after it is an error; a repeat of
 * something that can be empty (`("a"*)*`, `("a"?){0,200}`) is not, though
 * llama.cpp refuses it, and a chain of rule references may be as long as
 * the rule count allows (llama.cpp stops at 1000). At run time a
 * state holds at most GBNF_MAX_STACKS stacks, a session at most
 * GBNF_MAX_NODES stack nodes, GBNF_MAX_STATES states holding GBNF_MAX_POOL
 * stacks in all and GBNF_MAX_TRANS cached transitions (the caches are
 * rebuilt from the current state once one passes half its limit), and
 * GBNF_MAX_MASK_BYTES of cached token masks (dropped when full), plus one
 * prefetched mask of a byte per token: about 60 MB at most, and all states
 * together within gbnf_memory_limit_set(). One call does at most
 * GBNF_MAX_WORK stack operations and GBNF_MAX_LOOKS looks at classes and
 * at its table of stacks. Past a run-time limit the state fails
 * (gbnf_state_error) instead of growing.
 */

#include <stddef.h>
#include <stdint.h>

#define GBNF_MAX_TEXT    (1u << 20)
#define GBNF_MAX_RULES   (1u << 16)
#define GBNF_MAX_ELEMS   (1u << 20)
#define GBNF_MAX_NESTING 128
#define GBNF_MAX_STACKS  4096
#define GBNF_MAX_NODES   (1u << 19)
#define GBNF_MAX_STATES  (1u << 14)
#define GBNF_MAX_POOL    (1u << 22)
#define GBNF_MAX_TRANS   (1u << 18)
/* A stack operation takes 20 to 200 ns, so 2M of them bound a call near
 * 0.4 s. The worst grammars measured need 287k: tool calls in the formats
 * of MiniMax-M2 and Qwen3-Coder on Gemma 3's 262144 tokens (schemas,
 * regexes and llama.cpp's own grammars need fewer). At 20M, root ::=
 * .?**{2000}+ spent 1.3 s a call (row 3-118). */
#define GBNF_MAX_WORK    (2ll * 1000 * 1000)
/* The steps of finding characters in classes and stacks in the table of
 * them. A mask can take billions with few stack operations: 4096 stacks
 * whose class refuses 19 thousand characters. One takes 1 to 3 ns, so this
 * bounds them at 0.2 to 0.6 s. The grammars above need 2.8M. */
#define GBNF_MAX_LOOKS   (200ll * 1000 * 1000)
#define GBNF_MAX_MASK_BYTES (16u << 20)   /* per-state token masks kept (gbnf_state_allowed) */

/* Grammar elements, llama.cpp's llama_gretype. */
typedef enum {
    GB_END = 0,        /* end of a rule */
    GB_ALT,            /* start of another alternative */
    GB_RULE_REF,       /* value = rule id */
    GB_CHAR,           /* value = code point; starts a character class */
    GB_CHAR_NOT,       /* negated class ([^...]) */
    GB_CHAR_RNG_UPPER, /* makes the element before it a range up to value */
    GB_CHAR_ALT,       /* another code point of the class */
    GB_CHAR_ANY        /* "." */
} GbType;

/* A class is a GB_CHAR or GB_CHAR_NOT, then a GB_CHAR_ALT for each further
 * character, a GB_CHAR_RNG_UPPER after each one that opens a range. Its
 * characters and ranges ascend at both ends and no two of them touch, so
 * the matcher finds a character by bisection. */
typedef struct {
    uint32_t type : 8;    /* GbType */
    uint32_t len  : 24;   /* elements of the class that starts here, else 1 */
    uint32_t value;
} GbElem;

typedef struct GbnfGrammar {
    GbElem   *elems;       /* every rule's elements, each rule ending in GB_END */
    uint32_t  n_elems;
    uint32_t *rule_start;  /* rule id -> index of its first element */
    uint32_t  n_rules;
    uint32_t  root;        /* id of the rule named "root" */
    /* Rule r's alternatives are alts[alt_start[r] .. alt_start[r + 1]), each
     * the index of the alternative's first element (its GB_ALT or GB_END
     * when it is empty). The matcher expands a rule reference from this
     * list, so an expansion costs the rule's number of alternatives, not
     * their length. */
    uint32_t *alt_start;   /* [n_rules + 1] */
    uint32_t *alts;
    /* Bounded repetitions (S{m,n}, n - m >= 2) expand into a chain of rules
     * r_i ::= S r_(i-1) | (empty), with consecutive ids and the same
     * elements. rep_index[r] is i for r_i (i >= 1, room for i more S after
     * the one in progress), 0 for every other rule; elem_rule maps an
     * element to its rule. Both NULL when the grammar has no chain. */
    uint32_t *rep_index;
    uint32_t *elem_rule;
} GbnfGrammar;

/* Parses `text` (NUL-terminated GBNF). Returns the grammar, or NULL with a
 * reason ("line N: ...") in err when err_size > 0. */
GbnfGrammar *gbnf_compile(const char *text, char *err, size_t err_size);
void gbnf_free(GbnfGrammar *g);

typedef struct GbnfState GbnfState;
struct TnVocabTrie;

/* A session's state at the start of the grammar. NULL out of memory or when
 * the start already exceeds a limit (err says which). g must outlive it. */
GbnfState *gbnf_state_new(const GbnfGrammar *g, char *err, size_t err_size);
void gbnf_state_free(GbnfState *st);

/* 1 when `bytes` (n of them) can follow the current state, else 0; the
 * state does not change. -1 when a limit failed the state. */
int gbnf_state_test(GbnfState *st, const char *bytes, size_t n);

/* Advances by `bytes`. Returns 0, or -1 when they cannot follow (the state
 * is then unchanged) or a limit failed the state. */
int gbnf_state_accept(GbnfState *st, const char *bytes, size_t n);

/* 1 when the grammar may end here: one stack is empty and no UTF-8
 * character is half done. */
int gbnf_state_can_end(const GbnfState *st);

/* Sets allowed[id] = 1 for every token of the trie whose whole text can
 * follow the current state (allowed must start zeroed). The result is
 * cached per state, so a state met again costs one pass over a bitset.
 * States that differ only in how many items a repetition chain still
 * allows, all more than the longest token could use, share one cached
 * mask, so the positions inside a long bounded string cost one walk.
 * Returns 0, or -1 when a limit failed the state. */
int gbnf_state_allowed(GbnfState *st, const struct TnVocabTrie *vt, unsigned char *allowed);

/* One budget for the run-time memory of every GbnfState in the process
 * (the server's --grammar-memory-mb): a state that would pass it fails
 * with an error naming the budget (it says to retry the request: the
 * memory comes back when other requests end), and cached masks past it are
 * simply not kept. 0 = no limit (the default). */
void   gbnf_memory_limit_set(size_t bytes);
size_t gbnf_memory_used(void);

/* Starts computing the mask at the current position on libxtc's blocking
 * pool and returns at once; the next gbnf_state_allowed() at the same
 * position (same trie) copies it. Every call on the state waits for the
 * pool job first, so the state stays single-owner; an accept discards the
 * mask. Callable from any thread (the device thread starts one after each
 * sampled token, so the walk overlaps the next forward step). Returns 0,
 * or -1 when the state failed or nothing could be queued (the next
 * gbnf_state_allowed() then walks on its caller's thread). */
int gbnf_state_prefetch(GbnfState *st, const struct TnVocabTrie *vt);

/* Trie walks the state has done (masks not served from a cache). */
unsigned long long gbnf_state_walks(const GbnfState *st);

/* The work of every call so far, in stack operations (GBNF_MAX_WORK's unit). */
unsigned long long gbnf_state_work(const GbnfState *st);

/* Why the state failed ("" if it did not). */
const char *gbnf_state_error(const GbnfState *st);

#endif /* TN_GBNF_H */
