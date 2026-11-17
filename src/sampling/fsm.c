#include "sampling/fsm.h"
#include "memory/thread_buf.h"
#include "tokenizer/vocab_trie.h"
#include <string.h>

#define TN_GRAMMAR_MASK_SENTINEL (-1e30f)

void fsm_init(FSMState *fsm) {
    fsm->chat_stops = NULL;
    /* 2026-10-22: root mode -- output always starts with '{' or '[' and ends
     * at the matching bracket. The permissive any-value start let sampling at
     * high temperature open with a bare string ("{"...) and pad with
     * whitespace after the value until max_tokens. */
    json_grammar_init_root(&fsm->json);
}

static int is_eos_token(const FSMState *fsm, const Tokenizer *t, int token_id) {
    /* Includes chat-mode turn ends, so JSON mode cannot stop early on one. */
    return tokenizer_is_eog(t, token_id, fsm->chat_stops);
}

/* Feeds `piece` through a scratch copy of `base`, returning 1 if every
 * byte was accepted (never JSON_ST_INVALID). Does not mutate `base`. */
static int piece_is_acceptable(const JsonGrammarState *base, const char *piece) {
    /* A token that emits nothing never advances the document; allowing it
     * lets sampling idle until max_tokens (2026-10-22). */
    if (!piece || !*piece) return 0;
    JsonGrammarState g = *base; /* struct copy: plain fields + fixed array */
    for (const char *p = piece; *p; p++) {
        if (json_grammar_step(&g, *p) == JSON_ST_INVALID) return 0;
    }
    return 1;
}

static int eos_is_acceptable(const JsonGrammarState *base) {
    JsonGrammarState g = *base;
    json_grammar_finalize(&g);
    return json_grammar_is_complete(&g);
}

/* The trie walk's state: one working copy of the grammar, stepped forward
 * on enter and back on leave. */
typedef struct {
    JsonGrammarState g;
    JsonGrammarUndo *undo;      /* per depth */
} JsonWalk;

static int json_enter(void *ctx, int depth, unsigned char byte) {
    JsonWalk *w = (JsonWalk *)ctx;
    if (json_grammar_step_undo(&w->g, (char)byte, &w->undo[depth]) != JSON_ST_INVALID) return 1;
    json_grammar_undo(&w->g, &w->undo[depth]);
    return 0;
}

static void json_leave(void *ctx, int depth) {
    JsonWalk *w = (JsonWalk *)ctx;
    json_grammar_undo(&w->g, &w->undo[depth]);
}

/* The last trie walks of this thread, keyed by the whole grammar state:
 * inside a string or between values the state repeats from one step to the
 * next, so a hit replaces the walk by a copy. Exact (the key is the state
 * itself), so sessions interleaved on one device thread only share hits
 * they would compute the same way. */
#define FSM_MASK_CACHE 4

typedef struct {
    unsigned long long trie;   /* vocab_trie_serial; 0 = empty */
    int                n;
    JsonGrammarState   g;
    unsigned long long used;
} FsmMaskKey;

static TN_THREAD_LOCAL FsmMaskKey s_key[FSM_MASK_CACHE];
static TN_THREAD_LOCAL TnThreadBuf s_val[FSM_MASK_CACHE];
static TN_THREAD_LOCAL unsigned long long s_clock;

static int json_state_equal(const JsonGrammarState *a, const JsonGrammarState *b) {
    return a->state == b->state && a->sp == b->sp && a->root == b->root &&
           memcmp(a->stack, b->stack, (size_t)a->sp * sizeof(a->stack[0])) == 0;
}

/* allowed[0..n) for g, from the cache or a walk (stored for next time).
 * Returns 0, or -1 out of memory. */
static int trie_allowed(const TnVocabTrie *vt, const JsonGrammarState *g, unsigned char *allowed, int n) {
    static TN_THREAD_LOCAL TnThreadBuf s_undo;
    unsigned long long serial = vocab_trie_serial(vt);
    int victim = 0;
    for (int i = 0; i < FSM_MASK_CACHE; i++) {
        if (s_key[i].trie == serial && s_key[i].n == n && json_state_equal(&s_key[i].g, g)) {
            unsigned char *v = (unsigned char *)tn_thread_buf(&s_val[i], (size_t)n);
            if (!v) break;
            memcpy(allowed, v, (size_t)n);
            s_key[i].used = ++s_clock;
            return 0;
        }
        if (s_key[i].used < s_key[victim].used) victim = i;
    }
    JsonWalk *w = (JsonWalk *)tn_thread_buf(&s_undo, sizeof(JsonWalk) +
                                           (size_t)(vocab_trie_max_depth(vt) + 1) * sizeof(JsonGrammarUndo));
    if (!w) return -1;
    memset(allowed, 0, (size_t)n);
    w->g = *g;
    w->undo = (JsonGrammarUndo *)(w + 1);
    TnTrieVisitor v = { json_enter, json_leave, w };
    vocab_trie_walk(vt, &v, allowed);
    unsigned char *slot = (unsigned char *)tn_thread_buf(&s_val[victim], (size_t)n);
    s_key[victim].trie = 0;
    if (slot) {
        memcpy(slot, allowed, (size_t)n);
        s_key[victim].trie = serial;
        s_key[victim].n = n;
        s_key[victim].g = *g;
        s_key[victim].used = ++s_clock;
    }
    return 0;
}

/* The mask by one walk over the vocabulary trie (2026-11-16): a rejected
 * byte prunes every token sharing that prefix. Returns 0, or -1 when the
 * trie or scratch could not be had (the caller decodes token by token). */
static int mask_by_trie(const FSMState *fsm, Tokenizer *t, float *logits, int vocab_size, int eos_ok) {
    static TN_THREAD_LOCAL TnThreadBuf s_allowed;
    const TnVocabTrie *vt = tokenizer_vocab_trie(t);
    if (!vt) return -1;
    int n = vocab_size > t->vocab_size ? vocab_size : t->vocab_size;
    unsigned char *allowed = (unsigned char *)tn_thread_buf(&s_allowed, (size_t)n);
    if (!allowed || trie_allowed(vt, &fsm->json, allowed, n) != 0) return -1;
    /* End-of-generation tokens: allowed only where the document may end,
     * whatever their text. */
    if (t->eos_token_id >= 0 && t->eos_token_id < n) allowed[t->eos_token_id] = (unsigned char)eos_ok;
    for (int i = 0; i < t->n_eos; i++)
        if (t->eos_list[i] >= 0 && t->eos_list[i] < n) allowed[t->eos_list[i]] = (unsigned char)eos_ok;
    if (fsm->chat_stops)
        for (int i = 0; i < t->vocab_size; i++)
            if (fsm->chat_stops[i]) allowed[i] = (unsigned char)eos_ok;
    for (int i = 0; i < vocab_size; i++)
        if (!allowed[i]) logits[i] = TN_GRAMMAR_MASK_SENTINEL;
    return 0;
}

void fsm_compute_token_mask(const FSMState *fsm, Tokenizer *t, int prev_token,
                             float *logits, int vocab_size) {
    int eos_ok = eos_is_acceptable(&fsm->json);
    /* The trie holds each token's text decoded on its own; after BOS
     * tokenizer_decode strips a leading space, so that step decodes each
     * token as before. */
    int after_bos = t->bos_token_id >= 0 && prev_token == t->bos_token_id;
    if (!after_bos && mask_by_trie(fsm, t, logits, vocab_size, eos_ok) == 0) return;
    for (int token_id = 0; token_id < vocab_size; token_id++) {
        if (is_eos_token(fsm, t, token_id)) {
            if (!eos_ok) logits[token_id] = TN_GRAMMAR_MASK_SENTINEL;
            continue;
        }
        const char *piece = tokenizer_decode(t, prev_token, token_id);
        if (!piece_is_acceptable(&fsm->json, piece))
            logits[token_id] = TN_GRAMMAR_MASK_SENTINEL;
    }
}

void fsm_advance(FSMState *fsm, Tokenizer *t, int prev_token, int token_id) {
    if (is_eos_token(fsm, t, token_id)) return; /* terminates generation, not grammar-visible */
    const char *piece = tokenizer_decode(t, prev_token, token_id);
    for (const char *p = piece; *p; p++) {
        json_grammar_step(&fsm->json, *p);
    }
}
