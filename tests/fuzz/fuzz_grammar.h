/*
 * tests/fuzz/fuzz_grammar.h — the walk the grammar harnesses share
 * (fuzz_gbnf.c, fuzz_regex.c, fuzz_schema.c; row 1-21).
 *
 * A compiled grammar is exercised the way a constrained session uses it
 * (transformer/gen_session.c, sampling/constrained_sample.c): a state at
 * the start, a token mask over a small byte-level vocabulary, then bytes
 * fed one token at a time, each checked against the mask: a token the
 * mask allows must be accepted, and one it refuses must not be. The bytes
 * fed come from the input (after the grammar text), so the fuzzer steers
 * the walk into the grammar's deep states.
 */
#ifndef DAVROS_FUZZ_GRAMMAR_H
#define DAVROS_FUZZ_GRAMMAR_H

#include "api/grammar_ref.h"
#include "sampling/gbnf.h"
#include "tokenizer/tokenizer.h"
#include "tokenizer/vocab_trie.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

/* At most this many tokens are fed per input: each mask walks the trie. */
#define FUZZ_GRAMMAR_STEPS 64

/* A walk also ends once its calls have done this much work (stack
 * operations, GBNF_MAX_WORK's unit): one call is bounded, 64 steps of three
 * calls are not, and libFuzzer reports a unit over 10 s as a hang. The
 * seeds' longest walk does 24 thousand. */
#define FUZZ_GRAMMAR_WORK 500000ull

/* The grammar memory limit of the server's default (--grammar-memory-mb
 * 1024), under the 2 GB out-of-memory bound of a campaign. */
#define FUZZ_GRAMMAR_MEMORY ((size_t)1024 << 20)

/* Appends raw byte b as GPT-2 byte-level text (printable bytes are
 * themselves, the rest U+0100 and up, in byte order) to s at *o. */
static void fuzz_gpt2_byte(unsigned char b, char *s, size_t *o) {
    int printable = (b >= 33 && b <= 126) || (b >= 161 && b <= 172) || b >= 174;
    uint32_t cp = b;
    if (!printable) {
        uint32_t below = 0;
        for (unsigned k = 0; k < b; k++)
            below += !((k >= 33 && k <= 126) || (k >= 161 && k <= 172) || k >= 174);
        cp = 256u + below;
    }
    if (cp < 0x80) {
        s[(*o)++] = (char)cp;
    } else {
        s[(*o)++] = (char)(0xC0 | (cp >> 6));
        s[(*o)++] = (char)(0x80 | (cp & 0x3F));
    }
}

/* The vocabulary: every single byte, and a few multi-byte pieces that
 * cross JSON and UTF-8 boundaries, as GPT-2 byte-level BPE pieces
 * (tokenizer_decode maps them back to the bytes). Built once. */
static Tokenizer *fuzz_vocab(void) {
    static Tokenizer *t;
    static const char *const multi[] = { "\"", "{\"", "\":", "\",\"", "true", "null", "123",
                                         "\\u00", "\xC3\xA9", "\xE2\x82\xAC", "\xF0\x9F\x98\x80",
                                         "  ", "\n", "}]", "<tool_call>", "</think>" };
    if (t) return t;
    const int n_multi = (int)(sizeof(multi) / sizeof(multi[0]));
    t = (Tokenizer *)calloc(1, sizeof(Tokenizer));
    t->vocab_size = 256 + n_multi;
    t->vocab = (char **)calloc((size_t)t->vocab_size, sizeof(char *));
    for (int id = 0; id < t->vocab_size; id++) {
        char s[64];
        size_t o = 0;
        if (id < 256) {
            fuzz_gpt2_byte((unsigned char)id, s, &o);
        } else {
            for (const char *p = multi[id - 256]; *p; p++) fuzz_gpt2_byte((unsigned char)*p, s, &o);
        }
        s[o] = '\0';
        t->vocab[id] = strdup(s);
    }
    t->bos_token_id = -1;
    t->eos_token_id = -1;
    t->vocab_type = TN_VOCAB_BPE;
    t->byte_encode = 1;
    return t;
}

/* Walks g as a session would, feeding walk[0..n) one token per step
 * (each byte picks a token of the vocabulary). Aborts when the mask and
 * the state disagree. */
static void fuzz_grammar_walk(const GbnfGrammar *g, const uint8_t *walk, size_t n) {
    Tokenizer *t = fuzz_vocab();
    const TnVocabTrie *vt = tokenizer_vocab_trie(t);
    char err[256];
    GbnfState *st = gbnf_state_new(g, err, sizeof(err));
    if (!st) return;
    unsigned char *allowed = (unsigned char *)malloc((size_t)t->vocab_size);
    for (size_t i = 0; i < n && i < FUZZ_GRAMMAR_STEPS && allowed &&
                       gbnf_state_work(st) < FUZZ_GRAMMAR_WORK; i++) {
        memset(allowed, 0, (size_t)t->vocab_size);
        if (gbnf_state_allowed(st, vt, allowed) != 0) break;   /* a limit failed the state */
        if (gbnf_state_work(st) >= FUZZ_GRAMMAR_WORK) break;
        int id = walk[i] % t->vocab_size;
        const char *piece = tokenizer_decode(t, -1, id);
        size_t len = strlen(piece);
        int can = gbnf_state_test(st, piece, len);
        if (can < 0) break;
        if (len > 0 && can != (allowed[id] != 0)) abort();   /* mask and state disagree */
        if (!can) {
            /* Steer to the first allowed token instead, as sampling does. */
            int any = -1;
            for (int k = 0; k < t->vocab_size && any < 0; k++) if (allowed[k]) any = k;
            if (any < 0) break;
            piece = tokenizer_decode(t, -1, any);
            len = strlen(piece);
        }
        if (gbnf_state_accept(st, piece, len) != 0) break;
    }
    (void)gbnf_state_can_end(st);
    free(allowed);
    gbnf_state_free(st);
}

/* Splits an input at its first NUL byte: the text before it (a fresh
 * NUL-terminated heap copy) and the walk bytes after it. */
static char *fuzz_split(const uint8_t *data, size_t size, const uint8_t **walk, size_t *n_walk) {
    const uint8_t *nul = (const uint8_t *)memchr(data, 0, size);
    size_t len = nul ? (size_t)(nul - data) : size;
    char *text = (char *)malloc(len + 1);
    if (!text) return NULL;
    memcpy(text, data, len);
    text[len] = '\0';
    *walk = nul ? nul + 1 : data + size;
    *n_walk = nul ? size - len - 1 : 0;
    return text;
}

/* Runs a compiled grammar reference's walk and releases it. */
static void fuzz_grammar_ref_walk(GrammarRef *r, const uint8_t *walk, size_t n) {
    if (!r) return;
    fuzz_grammar_walk(r->grammar, walk, n);
    grammar_ref_release(r);
}

#endif /* DAVROS_FUZZ_GRAMMAR_H */
