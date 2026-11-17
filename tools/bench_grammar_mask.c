/*
 * bench_grammar_mask.c — time one grammar-mask step on a real vocabulary.
 *
 * Compares, in one binary on the same tokenizer, the JSON-mode mask as it
 * was (every token decoded and fed through a copy of the grammar state)
 * with fsm_compute_token_mask() (one walk over the vocabulary trie), and
 * times the GBNF mask for llama.cpp's json.gbnf at the same points. Both
 * JSON masks must agree; the program exits 1 if they do not.
 *
 * Then the case of the grammar review's F7: a JSON object of strings of
 * maxLength 1000 (char{0,1000}, as the json_schema converter writes it),
 * walked one token-sized step at a time through 200 positions of a value,
 * timing the mask on the calling thread (what the device thread waits for)
 * and counting the trie walks.
 *
 * Usage: build/tools/bench_grammar_mask <model.gguf> [reps]   (make bench-grammar)
 */
#include "sampling/fsm.h"
#include "sampling/gbnf.h"
#include "tokenizer/vocab_trie.h"
#include "tokenizer/tokenizer_gguf.h"
#include "core/gguf_reader.h"
#include "memory/mapped_file.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

static const char *JSON_GBNF =
    "root   ::= object\n"
    "value  ::= object | array | string | number | (\"true\" | \"false\" | \"null\") ws\n"
    "object ::= \"{\" ws ( string \":\" ws value (\",\" ws string \":\" ws value)* )? \"}\" ws\n"
    "array  ::= \"[\" ws ( value (\",\" ws value)* )? \"]\" ws\n"
    "string ::= \"\\\"\" ( [^\"\\\\\\x7F\\x00-\\x1F] | \"\\\\\" ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4}) )* \"\\\"\" ws\n"
    "number ::= (\"-\"? ([0-9] | [1-9] [0-9]{0,15})) (\".\" [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws\n"
    "ws ::= | \" \" | \"\\n\" [ \\t]{0,20}\n";

static double now_us(void) {
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1e6 + (double)ts.tv_nsec / 1e3;
}

/* The mask before 2026-11-16 (fsm.c), kept here as the baseline. */
static void mask_by_decode(const FSMState *fsm, Tokenizer *t, int prev, float *logits, int vocab) {
    JsonGrammarState f = fsm->json;
    json_grammar_finalize(&f);
    int eos_ok = json_grammar_is_complete(&f);
    for (int id = 0; id < vocab; id++) {
        if (tokenizer_is_eog(t, id, fsm->chat_stops)) {
            if (!eos_ok) logits[id] = -1e30f;
            continue;
        }
        const char *piece = tokenizer_decode(t, prev, id);
        int ok = piece[0] != '\0';
        JsonGrammarState g = fsm->json;
        for (const char *p = piece; ok && *p; p++) ok = json_grammar_step(&g, *p) != JSON_ST_INVALID;
        if (!ok) logits[id] = -1e30f;
    }
}

static unsigned char *allowed_or_null(unsigned char **p, int n) {
    if (!*p) *p = (unsigned char *)malloc((size_t)n);
    return *p;
}

/* F7: masks along a string value of maxLength 1000. */
static void bench_bounded(const TnVocabTrie *vt, int vocab, unsigned char *allowed) {
    static const char *G =
        "root ::= \"{\" space (p0 \",\" space)? p1 \"}\" space\n"
        "p0 ::= \"\\\"p0\\\"\" space \":\" space s\n"
        "p1 ::= \"\\\"p1\\\"\" space \":\" space s\n"
        "s ::= \"\\\"\" char{0,1000} \"\\\"\" space\n"
        "char ::= [^\"\\\\\\x7F\\x00-\\x1F] | [\\\\] ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4})\n"
        "space ::= | \" \" | \"\\n\" [ \\t]{0,20}\n";
    char err[256];
    GbnfGrammar *g = gbnf_compile(G, err, sizeof(err));
    GbnfState *st = g ? gbnf_state_new(g, err, sizeof(err)) : NULL;
    if (!st) { printf("bounded: %s\n", err); gbnf_free(g); return; }
    gbnf_state_accept(st, "{\"p0\": \"", 8);
    double total = 0, worst = 0;
    int steps = 200;
    for (int k = 0; k < steps; k++) {
        memset(allowed, 0, (size_t)vocab);
        double s0 = now_us();
        gbnf_state_allowed(st, vt, allowed);
        double dt = now_us() - s0;
        total += dt;
        if (dt > worst) worst = dt;
        gbnf_state_accept(st, k % 3 ? "ab" : " ", k % 3 ? 2 : 1);   /* token-sized steps */
    }
    printf("maxLength 1000 string, %d steps: %.1f us per mask on this thread (worst %.1f), %llu trie walks\n",
           steps, total / steps, worst, gbnf_state_walks(st));
    gbnf_state_free(st);
    gbnf_free(g);
}

int main(int argc, char **argv) {
    if (argc < 2) { fprintf(stderr, "usage: %s <model.gguf> [reps]\n", argv[0]); return 2; }
    int reps = argc > 2 ? atoi(argv[2]) : 30;
    MappedFile mf;
    GGUFHeader hdr;
    Tokenizer t;
    memset(&t, 0, sizeof(t));
    if (mapped_file_open(&mf, argv[1]) != TN_OK || gguf_read_header(&hdr, mf.data, mf.size) != TN_OK ||
        tokenizer_load_from_gguf(&t, &hdr) != TN_OK) {
        fprintf(stderr, "cannot load a tokenizer from %s\n", argv[1]);
        return 2;
    }
    double t0 = now_us();
    const TnVocabTrie *vt = tokenizer_vocab_trie(&t);
    printf("vocabulary %d tokens, trie built in %.1f ms\n", t.vocab_size, (now_us() - t0) / 1e3);
    GbnfGrammar *g = gbnf_compile(JSON_GBNF, NULL, 0);
    GbnfState *gs = g ? gbnf_state_new(g, NULL, 0) : NULL;
    if (!vt || !gs) { fprintf(stderr, "setup failed\n"); return 2; }

    /* Points of a document: before it, in a key, after a colon, in a long
     * string value, after a number. */
    static const char *doc = "{\"name\": \"a long string value with words in it\", \"n\": 12";
    static const int at[] = { 0, 3, 8, 20, 54 };
    float *a = (float *)malloc((size_t)t.vocab_size * sizeof(float));
    float *b = (float *)malloc((size_t)t.vocab_size * sizeof(float));
    unsigned char *allowed = (unsigned char *)malloc((size_t)t.vocab_size);
    int bad = 0, done = 0;
    /* Both masks cache per state: the first call at a point is a trie walk
     * ("first"), the repeats are cache hits ("again"), as when a
     * generation stays inside a string. */
    printf("%-18s %10s %10s %10s %10s %10s %8s\n", "point", "decode us", "trie 1st", "trie again",
           "gbnf 1st", "gbnf again", "allowed");
    for (size_t k = 0; k < sizeof(at) / sizeof(at[0]); k++) {
        FSMState fsm;
        fsm_init(&fsm);
        for (int i = 0; i < at[k]; i++) json_grammar_step(&fsm.json, doc[i]);
        if (gbnf_state_accept(gs, doc + done, (size_t)(at[k] - done)) != 0) { fprintf(stderr, "gbnf\n"); return 2; }
        done = at[k];
        int prev = 100;   /* any token but BOS */
        double td = 0, tt = 0, tg = 0, tt1 = 0, tg1 = 0;
        for (int r = 0; r < reps + 1; r++) {
            for (int i = 0; i < t.vocab_size; i++) a[i] = b[i] = 0.0f;
            double s0 = now_us();
            mask_by_decode(&fsm, &t, prev, a, t.vocab_size);
            double s1 = now_us();
            fsm_compute_token_mask(&fsm, &t, prev, b, t.vocab_size);
            double s2 = now_us();
            memset(allowed, 0, (size_t)t.vocab_size);
            gbnf_state_allowed(gs, vt, allowed);
            double s3 = now_us();
            if (r == 0) { tt1 = s2 - s1; tg1 = s3 - s2; continue; }
            td += s1 - s0; tt += s2 - s1; tg += s3 - s2;
        }
        int n_ok = 0;
        for (int i = 0; i < t.vocab_size; i++) {
            n_ok += b[i] > -1e29f;
            if ((a[i] > -1e29f) != (b[i] > -1e29f)) bad++;
        }
        char label[40];
        snprintf(label, sizeof(label), "after %d bytes", at[k]);
        printf("%-18s %10.1f %10.1f %10.1f %10.1f %10.1f %8d\n", label, td / reps, tt1, tt / reps, tg1,
               tg / reps, n_ok);
    }
    printf(bad ? "MISMATCH: %d tokens differ\n" : "decode and trie masks agree\n", bad);
    bench_bounded(vt, t.vocab_size, allowed_or_null(&allowed, t.vocab_size));
    free(a); free(b); free(allowed);
    gbnf_state_free(gs);
    gbnf_free(g);
    tokenizer_free(&t);
    gguf_header_free(&hdr);
    mapped_file_close(&mf);
    return bad ? 1 : 0;
}
