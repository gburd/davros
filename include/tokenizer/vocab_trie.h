#ifndef TN_VOCAB_TRIE_H
#define TN_VOCAB_TRIE_H

/*
 * tokenizer/vocab_trie — the vocabulary as a byte trie, for grammar masks
 * (2026-11-16).
 *
 * Every token's text, decoded as tokenizer_decode(t, -1, id) gives it, is a
 * path from the root; tokens with the same text share a node. The nodes are
 * stored in depth-first order, each with the index one past its subtree, so
 * a walk that rejects a byte skips every token starting with that prefix in
 * one jump. A grammar mask walks the trie once per step (llama.cpp's
 * llama_grammar_reject_candidates does the same pruning per code point)
 * instead of decoding every token and feeding it through the grammar.
 *
 * Tokens whose text is empty (or starts with a NUL byte, which ends the
 * decoded string) are not in the trie: no grammar mask allows them.
 */

#include "tokenizer/tokenizer.h"

typedef struct TnVocabTrie TnVocabTrie;

/* A walk's grammar side. enter() steps the state at depth - 1 by `byte` into
 * the state at `depth` and returns 1 to descend, or 0 to skip the subtree
 * (and must then leave the state at depth - 1 as it was). leave() undoes a
 * successful enter(depth); it may be NULL when the visitor keeps one state
 * per depth. Depths start at 1 (the first byte of a token). */
typedef struct {
    int  (*enter)(void *ctx, int depth, unsigned char byte);
    void (*leave)(void *ctx, int depth);
    void  *ctx;
} TnTrieVisitor;

/* The trie of t's vocabulary, built on first use (once per Tokenizer, under
 * a lock, so concurrent sessions may call it) and freed by tokenizer_free().
 * NULL when out of memory. */
const TnVocabTrie *tokenizer_vocab_trie(Tokenizer *t);

/* Walks the trie: sets allowed[id] = 1 for every token all of whose bytes
 * the visitor accepted. allowed has t->vocab_size entries; others are left
 * untouched. */
void vocab_trie_walk(const TnVocabTrie *vt, const TnTrieVisitor *v, unsigned char *allowed);

/* The longest token text in bytes (the deepest depth a walk reaches). */
int vocab_trie_max_depth(const TnVocabTrie *vt);

/* The vocabulary size the trie was built for, and a number no other trie
 * built in this process has (a key for caches of walk results). */
int vocab_trie_n_tokens(const TnVocabTrie *vt);
unsigned long long vocab_trie_serial(const TnVocabTrie *vt);

void vocab_trie_free(TnVocabTrie *vt);

#endif /* TN_VOCAB_TRIE_H */
