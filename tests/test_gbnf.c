/*
 * test_gbnf.c — GBNF grammars as token masks (sampling/gbnf.h), the
 * vocabulary trie (tokenizer/vocab_trie.h) and the JSON-mode mask that
 * walks it (sampling/fsm.h).
 *
 * The masks are checked against a brute-force decode of every token of a
 * small synthetic vocabulary: a token is allowed iff its whole text can
 * follow the grammar's current state. With DAVROS_TEST_MODEL set, the JSON
 * mask is also checked on the model's whole vocabulary along a document.
 */
#include "sampling/gbnf.h"
#include "sampling/fsm.h"
#include "tokenizer/vocab_trie.h"
#include "tokenizer/tokenizer_gguf.h"
#include "core/gguf_reader.h"
#include "memory/mapped_file.h"
#include "test_harness.h"
#include <xtc.h>
#include <xtc_blocking.h>
#include <xtc_runtime.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

/* ── Fixtures ───────────────────────────────────────────────────────────── */

/* A hand-built tokenizer over literal pieces (vocab_type 0 pieces decode as
 * themselves through the byte map: printable ASCII maps to itself, and
 * pieces are written as GPT-2 byte-level text where they are not). */
static Tokenizer *make_tokenizer(const char *const *pieces, int n, int eos) {
    Tokenizer *t = (Tokenizer *)calloc(1, sizeof(Tokenizer));
    t->vocab = (char **)calloc((size_t)n, sizeof(char *));
    for (int i = 0; i < n; i++) t->vocab[i] = strdup(pieces[i]);
    t->vocab_size = n;
    t->bos_token_id = -1;
    t->eos_token_id = eos;
    if (eos >= 0) { t->eos_list[0] = eos; t->n_eos = 1; }
    t->vocab_type = TN_VOCAB_BPE;
    t->byte_encode = 1;
    return t;
}

static void free_tokenizer(Tokenizer *t) {
    tokenizer_free(t);
    free(t);
}

static GbnfGrammar *compile_ok(const char *text) {
    char err[256];
    GbnfGrammar *g = gbnf_compile(text, err, sizeof(err));
    if (!g) printf("    compile error: %s\n", err);
    return g;
}

/* 1 when the grammar accepts the whole string and may end after it. */
static int matches(const GbnfGrammar *g, const char *s) {
    GbnfState *st = gbnf_state_new(g, NULL, 0);
    if (!st) return 0;
    int ok = gbnf_state_accept(st, s, strlen(s)) == 0 && gbnf_state_can_end(st);
    gbnf_state_free(st);
    return ok;
}

/* ── Parser ─────────────────────────────────────────────────────────────── */

static void test_parse_good(void) {
    static const char *good[] = {
        "root ::= \"a\"",
        "root ::= [a-z]+ (\",\" [a-z]+)*\n",
        "root ::= x{2,4} y{3} z{1,}\nx ::= \"x\"\ny ::= \"y\"\nz ::= \"z\"",
        "# comment\nroot ::= \"\\x41\\u00e9\\U0001F600\\n\\t\\\\\\\"\" [^\\]\\-] .\n",
        "root ::= a |\n  b\na ::= \"a\"\nb ::= \"b\"",
        "root ::= (\"a\" | \"b\")? \"c\"",
        "root ::= \"é\" [ぁ-ゟ]",
    };
    for (size_t i = 0; i < sizeof(good) / sizeof(good[0]); i++) {
        GbnfGrammar *g = compile_ok(good[i]);
        TEST_ASSERT(g != NULL, good[i]);
        gbnf_free(g);
    }
}

static void test_parse_bad(void) {
    static const char *bad[][2] = {
        { "root ::= \"a", "unexpected end" },
        { "root ::= [a-", "unexpected end" },
        { "root ::= foo", "undefined rule 'foo'" },
        { "a ::= \"a\"", "no 'root' rule" },
        { "root ::= (\"a\"", "expecting ')'" },
        { "root ::= \"a\" ::=", "expecting" },
        { "root ::= <think>", "token references" },
        { "root ::= <[12]>", "token references" },
        { "root ::= \"\\q\"", "unknown escape" },
        { "root ::= \"a\"{3,1}", "n >= m" },
        { "root ::= \"a\"{2001}", "repetitions" },
        { "root ::= *", "expecting an item" },
        { "root ::= \"a\" | root \"a\"", "left recursion" },
        { "root ::= asdf\nasdf ::= \"a\" | foo \"b\"\nfoo ::= \"c\" | empty asdf \"d\" | \"e\"\n"
          "empty ::= \"blah\" | ", "left recursion" },
        /* Empty only through another rule: llama.cpp's test misses this one. */
        { "root ::= e root \"a\" | \"b\"\ne ::= f\nf ::= ", "left recursion" },
        /* A cycle through a nullable rule that pushes on the way. */
        { "root ::= a \"x\"\na ::= b a \"y\" | \"z\"\nb ::= \"q\"?", "left recursion" },
        { "root ::= \"\\xZZ\"", "hex digits" },
        { "root ::= \"\xff\"", "invalid UTF-8" },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        char err[256];
        GbnfGrammar *g = gbnf_compile(bad[i][0], err, sizeof(err));
        TEST_ASSERT(g == NULL, bad[i][0]);
        TEST_ASSERT(g == NULL && strstr(err, bad[i][1]) != NULL, bad[i][1]);
        if (g == NULL && !strstr(err, bad[i][1])) printf("    got: %s\n", err);
        gbnf_free(g);
    }
}

static void test_parse_limits(void) {
    char err[256];
    /* Text size. */
    size_t big = GBNF_MAX_TEXT + 16;
    char *s = (char *)malloc(big + 1);
    memcpy(s, "root ::= \"", 10);
    memset(s + 10, 'a', big - 11);
    s[big - 1] = '"';
    s[big] = '\0';
    TEST_ASSERT(gbnf_compile(s, err, sizeof(err)) == NULL && strstr(err, "longer than"), "text size limit");
    free(s);
    /* Parenthesis nesting. */
    char nest[1024];
    size_t o = (size_t)snprintf(nest, sizeof(nest), "root ::= ");
    for (int i = 0; i < 200; i++) nest[o++] = '(';
    nest[o++] = '"'; nest[o++] = 'a'; nest[o++] = '"';
    for (int i = 0; i < 200; i++) nest[o++] = ')';
    nest[o] = '\0';
    TEST_ASSERT(gbnf_compile(nest, err, sizeof(err)) == NULL && strstr(err, "nested"), "nesting limit");
    /* Rule chains: llama.cpp refuses chain(1000) (its recursive check's
     * depth); the left-recursion check here keeps its own stack, so a
     * chain as long as the rule limit allows compiles and matches. */
    static const int chain_len[] = { 100, 1000, 20000 };
    for (size_t k = 0; k < sizeof(chain_len) / sizeof(chain_len[0]); k++) {
        const int n = chain_len[k];
        size_t cap = (size_t)n * 32 + 64;
        char *c = (char *)malloc(cap);
        size_t w = (size_t)snprintf(c, cap, "root ::= r0\n");
        for (int i = 0; i < n; i++) w += (size_t)snprintf(c + w, cap - w, "r%d ::= r%d\n", i, i + 1);
        snprintf(c + w, cap - w, "r%d ::= \"a\"\n", n);
        GbnfGrammar *g = gbnf_compile(c, err, sizeof(err));
        TEST_ASSERT(g != NULL && matches(g, "a") && !matches(g, "b"), "a long rule chain compiles");
        if (!g) printf("    chain(%d): %s\n", n, err);
        gbnf_free(g);
        free(c);
    }
    /* Repetition products: a group that made 101 rules, repeated 100 times. */
    GbnfGrammar *g = gbnf_compile("root ::= (\"a\"{0,100}){0,100}", err, sizeof(err));
    TEST_ASSERT(g == NULL && strstr(err, "expands"), "repetition product limit");
    gbnf_free(g);
}

/* ── Run time ───────────────────────────────────────────────────────────── */

static void test_match(void) {
    GbnfGrammar *g = compile_ok(
        "root ::= expr\nexpr ::= term (\"+\" term)*\nterm ::= number\nnumber ::= [0-9]+");
    TEST_ASSERT(g != NULL, "simple grammar compiles");
    if (!g) return;
    TEST_ASSERT(matches(g, "42"), "42");
    TEST_ASSERT(matches(g, "1+2+3+4+5"), "1+2+3+4+5");
    TEST_ASSERT(!matches(g, "+"), "+ rejected");
    TEST_ASSERT(!matches(g, "1+2+"), "1+2+ cannot end");
    TEST_ASSERT(!matches(g, "12a45"), "12a45 rejected");
    gbnf_free(g);

    g = compile_ok("root ::= \"a\"{2,3} \"b\"? [^x]");
    TEST_ASSERT(matches(g, "aac") && matches(g, "aaabc") && !matches(g, "ac") &&
                !matches(g, "aaaac") && !matches(g, "aax"), "{m,n}, ?, [^x]");
    gbnf_free(g);

    /* Multi-byte characters, also split across accept calls. */
    g = compile_ok("root ::= [ぁ-ゟ]+ \"é\"");
    TEST_ASSERT(matches(g, "あいé") && !matches(g, "aé"), "UTF-8 ranges");
    GbnfState *st = gbnf_state_new(g, NULL, 0);
    const char *s = "あé";
    TEST_ASSERT(gbnf_state_accept(st, s, 1) == 0, "first byte of あ accepted alone");
    TEST_ASSERT(!gbnf_state_can_end(st), "cannot end mid-character");
    TEST_ASSERT(gbnf_state_accept(st, s + 1, 2) == 0, "the rest of あ");
    TEST_ASSERT(gbnf_state_test(st, "\xe3", 1) == 1, "a lead byte that could start another kana");
    TEST_ASSERT(gbnf_state_test(st, "\xc4", 1) == 0, "a lead byte of U+0100..U+013F cannot");
    TEST_ASSERT(gbnf_state_test(st, "\xe3\x81\x81\xc3", 4) == 1, "kana then half of é");
    TEST_ASSERT(gbnf_state_accept(st, s + 3, 2) == 0 && gbnf_state_can_end(st), "é ends it");
    TEST_ASSERT(gbnf_state_test(st, "\xc3\xa9", 2) == 0, "é cannot follow é");
    gbnf_state_free(st);
    gbnf_free(g);

    /* llama.cpp's json.gbnf. */
    g = compile_ok(
        "root   ::= object\n"
        "value  ::= object | array | string | number | (\"true\" | \"false\" | \"null\") ws\n"
        "object ::=\n  \"{\" ws (\n            string \":\" ws value\n"
        "    (\",\" ws string \":\" ws value)*\n  )? \"}\" ws\n"
        "array  ::=\n  \"[\" ws (\n            value\n    (\",\" ws value)*\n  )? \"]\" ws\n"
        "string ::=\n  \"\\\"\" (\n    [^\"\\\\\\x7F\\x00-\\x1F] |\n"
        "    \"\\\\\" ([\"\\\\bfnrt] | \"u\" [0-9a-fA-F]{4}) # escapes\n  )* \"\\\"\" ws\n"
        "number ::= (\"-\"? ([0-9] | [1-9] [0-9]{0,15})) (\".\" [0-9]+)? ([eE] [-+]? [0-9] [1-9]{0,15})? ws\n"
        "ws ::= | \" \" | \"\\n\" [ \\t]{0,20}\n");
    TEST_ASSERT(g != NULL, "json.gbnf compiles");
    TEST_ASSERT(matches(g, "{\"a\": [1, 2.5e3, \"x\\u00e9\", {\"b\": null}], \"c\": true}"), "json.gbnf doc");
    TEST_ASSERT(!matches(g, "{\"a\": [1, 2,]}") && !matches(g, "{\"a\"}"), "json.gbnf rejects");
    gbnf_free(g);

    /* A repeat of something that can be empty: left recursion that pushes
     * nothing, which the run time expands (llama.cpp refuses it). */
    g = compile_ok("root ::= (\"a\"*)* \"b\" | (x | \"c\")+\nx ::= \"d\"?");
    TEST_ASSERT(g && matches(g, "b") && matches(g, "aaab") && matches(g, "ab") && matches(g, "") &&
                matches(g, "cdc") && !matches(g, "ba") && !matches(g, "e"), "nullable repeats");
    gbnf_free(g);
}

/* A grammar whose stacks multiply (every "a" may start any of 20 rules)
 * stops on a limit instead of growing without bound. */
static void test_runtime_limits(void) {
    char text[4096];
    size_t o = (size_t)snprintf(text, sizeof(text), "root ::= x*\nx ::= ");
    for (int i = 0; i < 12; i++) o += (size_t)snprintf(text + o, sizeof(text) - o, "%sa%d", i ? " | " : "", i);
    o += (size_t)snprintf(text + o, sizeof(text) - o, "\n");
    for (int i = 0; i < 12; i++)
        o += (size_t)snprintf(text + o, sizeof(text) - o, "a%d ::= \"a\" x* \"%c\"\n", i, 'b' + i);
    GbnfGrammar *g = compile_ok(text);
    TEST_ASSERT(g != NULL, "ambiguous grammar compiles");
    if (!g) return;
    GbnfState *st = gbnf_state_new(g, NULL, 0);
    int rc = 0;
    for (int i = 0; i < 2000 && rc == 0; i++) rc = gbnf_state_accept(st, "a", 1);
    TEST_ASSERT(rc == -1 && strstr(gbnf_state_error(st), "too") != NULL, "a stack limit fails the state");
    if (rc == -1) printf("    stopped with: %s\n", gbnf_state_error(st));
    gbnf_state_free(st);
    gbnf_free(g);
}

/* CPU seconds of a 200-step constrained walk (a mask, then one byte fed, as
 * a session does) of root ::= "<100 characters>"{reps}* . root "a": the
 * least of three runs. -1 when the grammar does not compile or a limit
 * fails the walk. */
static double long_alternative_walk(Tokenizer *t, int reps) {
    char text[256];
    int o = snprintf(text, sizeof(text), "root ::= \"a");
    for (int i = 0; i < 99; i++) text[o++] = 'o';
    snprintf(text + o, sizeof(text) - (size_t)o, "\"{%d}* . root \"a\"", reps);
    GbnfGrammar *g = gbnf_compile(text, NULL, 0);
    if (!g) return -1.0;
    double best = -1.0;
    for (int run = 0; run < 3; run++) {
        GbnfState *st = gbnf_state_new(g, NULL, 0);
        unsigned char allowed[94];
        int rc = st ? 0 : -1;
        const clock_t t0 = clock();
        for (int i = 0; i < 200 && rc == 0; i++)
            rc = gbnf_state_allowed(st, tokenizer_vocab_trie(t), allowed) != 0
                     ? -1 : gbnf_state_accept(st, "b", 1);
        const double s = (double)(clock() - t0) / CLOCKS_PER_SEC;
        gbnf_state_free(st);
        if (rc != 0) { best = -1.0; break; }
        if (best < 0.0 || s < best) best = s;
    }
    gbnf_free(g);
    return best;
}

/* A step's cost does not grow with the length of a rule's alternatives (row
 * 1-104): the repeat below is one alternative of 200 thousand elements,
 * which every expansion of its rule used to scan to its end (a 174-byte
 * grammar of this shape held a 47-token walk for 0.6 s, a libFuzzer slow
 * unit, kept as tests/fuzz/corpus/gbnf/crash-slow-long-alternative). The
 * same walk with 20 repeats is the measure: equal work per step, so the
 * times are equal up to noise; before, the long one took 100 times as long. */
static void test_long_alternative_cost(void) {
    char ascii[94][2];
    const char *pieces[94];
    for (int i = 0; i < 94; i++) {
        ascii[i][0] = (char)('!' + i);
        ascii[i][1] = '\0';
        pieces[i] = ascii[i];
    }
    Tokenizer *t = make_tokenizer(pieces, 94, -1);
    const double small = long_alternative_walk(t, 20), big = long_alternative_walk(t, 2000);
    printf("    200 steps: %.4f s with 20 repeats, %.4f s with 2000\n", small, big);
    TEST_ASSERT(small >= 0.0 && big >= 0.0, "the long-alternative grammars compile and walk");
    TEST_ASSERT(big <= 10.0 * small + 0.1,
                "a step costs the same whatever the length of a rule's alternatives");
    free_tokenizer(t);
}

/* One budget across states: a state that would pass it fails naming it,
 * and every byte comes back when the states are freed. */
static void test_memory_budget(void) {
    GbnfGrammar *g = compile_ok("root ::= [a-z]{0,1000}");
    if (!g) return;
    TEST_ASSERT(gbnf_memory_used() == 0, "no grammar memory held before");
    GbnfState *a = gbnf_state_new(g, NULL, 0);
    size_t one = gbnf_memory_used();
    TEST_ASSERT(a && one > 0, "a state is charged to the budget");
    for (int i = 0; a && i < 300; i++) (void)gbnf_state_accept(a, "x", 1);
    size_t grown = gbnf_memory_used();
    TEST_ASSERT(grown > one, "its caches are charged as they grow");
    gbnf_memory_limit_set(grown + one / 2);   /* room for half of a second state */
    char err[160];
    GbnfState *b = gbnf_state_new(g, err, sizeof(err));
    int rc = 0;
    for (int i = 0; b && rc == 0 && i < 300; i++) rc = gbnf_state_accept(b, "x", 1);
    const char *why = b ? gbnf_state_error(b) : err;
    TEST_ASSERT((!b || rc != 0) && strstr(why, "--grammar-memory-mb") != NULL,
                "a second state past the budget fails naming --grammar-memory-mb");
    printf("    second state: %s\n", why);
    TEST_ASSERT(gbnf_memory_used() <= grown + one / 2, "the budget holds");
    gbnf_state_free(b);
    gbnf_state_free(a);
    TEST_ASSERT(gbnf_memory_used() == 0, "every byte is returned when the states are freed");
    gbnf_memory_limit_set(0);
    gbnf_free(g);
}

/* ── Masks against brute force ──────────────────────────────────────────── */

static const char *const PIECES[] = {
    "{", "}", "\"", "a", "b", ":", "1", "0", ",", " ", "[", "]",
    "{\"", "\":", "ab", "Ġ\"", "true", "tr", "ue", "nul", "l", "-", ".", "e",
    "ĊĠĠ", "}}", "\"a\"", "12", "0.5", "Ã©", "Ã", "©", "é", "x", "+", "<eos>", "",
    "\\", "\\u00", "e9", "[\"", "\"]",
};
#define N_PIECES ((int)(sizeof(PIECES) / sizeof(PIECES[0])))

/* Every token's mask bit from the grammar state against a decode of every
 * token on its own, then again (the second comes from the per-state cache). */
static int check_mask_here(GbnfState *st, Tokenizer *t, const char *prefix, size_t at) {
    unsigned char allowed[N_PIECES];
    memset(allowed, 0, sizeof(allowed));
    TEST_ASSERT(gbnf_state_allowed(st, tokenizer_vocab_trie(t), allowed) == 0, "mask walk");
    int agree = 1;
    for (int id = 0; id < t->vocab_size; id++) {
        const char *piece = tokenizer_decode(t, -1, id);
        int want = piece[0] && gbnf_state_test(st, piece, strlen(piece)) == 1;
        if (want != allowed[id]) {
            agree = 0;
            printf("    prefix '%.*s' token %d '%s': trie %d, brute %d\n", (int)at, prefix, id, piece,
                   allowed[id], want);
        }
    }
    TEST_ASSERT(agree, "gbnf trie mask == brute-force decode");
    unsigned char again[N_PIECES];
    memset(again, 0, sizeof(again));
    TEST_ASSERT(gbnf_state_allowed(st, tokenizer_vocab_trie(t), again) == 0 &&
                memcmp(again, allowed, sizeof(again)) == 0, "the cached mask equals the walk");
    return agree;
}

/* The mask at every byte of `prefix`, through one state: a state that
 * masked at a character boundary, then accepted a lead byte, must not get
 * that boundary's cached mask back. With `prefetch`, each position's mask
 * is first started on the blocking pool, as the device thread does after
 * each sampled token, and must equal the walk all the same. */
static void check_gbnf_mask(const GbnfGrammar *g, Tokenizer *t, const char *prefix, int prefetch) {
    GbnfState *st = gbnf_state_new(g, NULL, 0);
    TEST_ASSERT(st != NULL, prefix);
    if (!st) return;
    size_t n = strlen(prefix);
    for (size_t i = 0; i <= n; i++) {
        if (prefetch)
            TEST_ASSERT(gbnf_state_prefetch(st, tokenizer_vocab_trie(t)) == 0, "prefetch queued");
        if (!check_mask_here(st, t, prefix, i)) break;
        if (i < n && gbnf_state_accept(st, prefix + i, 1) != 0) {
            TEST_ASSERT(0, prefix);
            break;
        }
    }
    gbnf_state_free(st);
}

static void test_gbnf_mask(void) {
    Tokenizer *t = make_tokenizer(PIECES, N_PIECES, 35);
    GbnfGrammar *g = compile_ok(
        "root ::= \"{\" ws (pair (\",\" ws pair)*)? \"}\"\n"
        "pair ::= \"\\\"\" [a-z]* \"\\\"\" \":\" ws val\n"
        "val ::= [0-9]+ (\".\" [0-9]+)? | \"true\" | \"null\" | \"\\\"\" [^\"]* \"\\\"\"\n"
        "ws ::= [ \\n]*\n");
    if (!g) { free_tokenizer(t); return; }
    static const char *prefixes[] = { "", "{", "{\"", "{\"ab", "{\"a\":", "{\"a\": 1", "{\"a\":\"\xc3",
                                      "{\"a\":tr", "{\"a\":1,", "{\"a\":1}", "{\"a\":\"\xc3\xa9x\xc3\xa9\"}" };
    for (int pf = 0; pf < 2; pf++)
        for (size_t i = 0; i < sizeof(prefixes) / sizeof(prefixes[0]); i++) check_gbnf_mask(g, t, prefixes[i], pf);
    gbnf_free(g);
    free_tokenizer(t);
}

/* Review F2: with the blocking pool's one thread held by another job, a
 * session's queued prefetch must not stall it. gbnf_state_allowed claims
 * the walk that has not started and does it itself, and freeing the state
 * does not wait for the queued job either. (The pool is pinned to one
 * thread in main, as DAVROS_BLOCKING_POOL=1 does in the server.) */
static atomic_int g_hold;   /* 1 while the pool's only thread is held */

static int hold_pool(void *arg) {
    (void)arg;
    atomic_store(&g_hold, 1);
    while (atomic_load(&g_hold) == 1) {
        struct timespec ts = { 0, 1000000 };
        nanosleep(&ts, NULL);
    }
    return 0;
}

/* Lets the held thread go after 2 s, so a session that does wait for the
 * pool fails the check below instead of hanging the test. */
static void *release_later(void *arg) {
    (void)arg;
    for (int i = 0; i < 2000 && atomic_load(&g_hold) != 2; i++) {
        struct timespec ts = { 0, 1000000 };
        nanosleep(&ts, NULL);
    }
    atomic_store(&g_hold, 2);
    return NULL;
}

static void test_prefetch_claimed_when_queued(void) {
    Tokenizer *t = make_tokenizer(PIECES, N_PIECES, 35);
    GbnfGrammar *g = compile_ok("root ::= \"{\" [a-z]* \"}\"\n");
    if (!g) { free_tokenizer(t); return; }
    atomic_store(&g_hold, 0);
    TEST_ASSERT(xtc_blocking_submit(hold_pool, NULL) == XTC_OK, "a job holds the pool's thread");
    for (int i = 0; i < 2000 && atomic_load(&g_hold) == 0; i++) {
        struct timespec ts = { 0, 1000000 };
        nanosleep(&ts, NULL);
    }
    pthread_t watchdog;
    TEST_ASSERT(pthread_create(&watchdog, NULL, release_later, NULL) == 0, "watchdog");
    GbnfState *st = gbnf_state_new(g, NULL, 0);
    const TnVocabTrie *vt = tokenizer_vocab_trie(t);
    unsigned char allowed[N_PIECES];
    memset(allowed, 0, sizeof(allowed));
    int64_t t0 = xtc_clock_mono();
    int ok = st && gbnf_state_prefetch(st, vt) == 0 && gbnf_state_allowed(st, vt, allowed) == 0 &&
             allowed[0] && !allowed[1] && gbnf_state_accept(st, "{", 1) == 0 && gbnf_state_prefetch(st, vt) == 0;
    gbnf_state_free(st);   /* its last prefetch is still queued behind hold_pool */
    int64_t t1 = xtc_clock_mono();
    int held = atomic_load(&g_hold) == 1;
    double ms = (double)(t1 - t0) / 1e6;
    TEST_ASSERT(ok && held, "the mask is walked inline and the state freed while the pool is held");
    printf("    with the pool held: %.1f ms\n", ms);
    atomic_store(&g_hold, 2);   /* the queued jobs run (and find nothing pending) */
    pthread_join(watchdog, NULL);
    gbnf_free(g);
    free_tokenizer(t);
}

/* Bounded repetitions (char{0,n}): the positions inside a long string
 * share one cached mask while more items remain than the longest token has
 * bytes, and every position's mask still equals brute force, the last few
 * before the bound included. */
static void test_gbnf_mask_bounded(void) {
    Tokenizer *t = make_tokenizer(PIECES, N_PIECES, 35);
    GbnfGrammar *g = compile_ok(
        "root ::= \"[\" (str (\",\" str){0,4})? \"]\"\n"
        "str ::= \"\\\"\" [a-z0-9 ]{0,30} \"\\\"\"\n");
    if (!g) { free_tokenizer(t); return; }
    for (int pf = 0; pf < 2; pf++) {
        check_gbnf_mask(g, t, "[\"abababababababab1212\",\"ab\"]", pf);
        check_gbnf_mask(g, t, "[\"ab ab ab ab ab ab ab ab ab ab\"]", pf);   /* exactly 30 */
    }
    GbnfState *st = gbnf_state_new(g, NULL, 0);
    unsigned char allowed[N_PIECES];
    int ok = st && gbnf_state_accept(st, "[\"", 2) == 0;
    for (int i = 0; ok && i < 20; i++) {
        memset(allowed, 0, sizeof(allowed));
        ok = gbnf_state_allowed(st, tokenizer_vocab_trie(t), allowed) == 0 &&
             gbnf_state_accept(st, i % 2 ? "b" : "a", 1) == 0;
    }
    TEST_ASSERT(ok, "20 masks along a bounded string");
    unsigned long long walks = st ? gbnf_state_walks(st) : 0;
    printf("    trie walks for 20 positions of [a-z0-9 ]{0,30}: %llu\n", walks);
    TEST_ASSERT(walks <= 3, "the positions of a long bounded string share a mask");
    gbnf_state_free(st);
    gbnf_free(g);
    free_tokenizer(t);
}

/* A grammar whose mask needs millions of stack operations a call (it took
 * 0.25 s a call under the old 20M bound, row 3-118) fails on the work limit. */
static void test_work_limit(void) {
    char ascii[94][2];
    const char *pieces[94];
    for (int i = 0; i < 94; i++) {
        ascii[i][0] = (char)('!' + i);
        ascii[i][1] = '\0';
        pieces[i] = ascii[i];
    }
    Tokenizer *t = make_tokenizer(pieces, 94, -1);
    GbnfGrammar *g = compile_ok("root ::= .?****{2000}+");
    GbnfState *st = g ? gbnf_state_new(g, NULL, 0) : NULL;
    unsigned char allowed[94];
    int rc = 0;
    for (int i = 0; st && i < 64 && rc == 0; i++)
        rc = gbnf_state_allowed(st, tokenizer_vocab_trie(t), allowed) != 0
                 ? -1 : gbnf_state_accept(st, "a", 1);
    TEST_ASSERT(st && rc == -1 && strstr(gbnf_state_error(st), "too much work per token"),
                "a grammar too costly per token fails on the work limit");
    gbnf_state_free(st);
    gbnf_free(g);
    free_tokenizer(t);
}

/* Walks for n masks along fill (repeated) under grammar text, prefetch
 * off; -1 when a mask or an accept fails. */
static long long walks_along(Tokenizer *t, const char *text, const char *fill, int n) {
    GbnfGrammar *g = compile_ok(text);
    GbnfState *st = g ? gbnf_state_new(g, NULL, 0) : NULL;
    unsigned char allowed[N_PIECES];
    int ok = st != NULL;
    for (int i = 0; ok && i < n; i++) {
        ok = gbnf_state_allowed(st, tokenizer_vocab_trie(t), allowed) == 0 &&
             gbnf_state_accept(st, fill + i % strlen(fill), 1) == 0;
    }
    long long walks = ok ? (long long)gbnf_state_walks(st) : -1;
    gbnf_state_free(st);
    gbnf_free(g);
    return walks;
}

/* Repeats of nullable items (review w8-api8-2, F1 and F2): one character or
 * nothing, repeated, is written empty-free, so the positions of
 * ([ab]?){1000} share one mask (the llama.cpp form holds a new set of chain
 * positions at each: 900 walks here, and on a real vocabulary (.?){1000}
 * fails on the work limit); a repeat of an item that still splits a text
 * several ways keeps the llama.cpp form, whose clamped state repeats, so
 * its masks share one walk too (empty-free, each position is new). */
static void test_gbnf_nullable_repeat_cost(void) {
    Tokenizer *t = make_tokenizer(PIECES, N_PIECES, 35);
    long long w1 = walks_along(t, "root ::= ([ab]?){1000}", "ab", 900);
    printf("    ([ab]?){1000}, 900 positions: %lld walks\n", w1);
    TEST_ASSERT(w1 >= 0 && w1 <= 4, "([ab]?){1000}: 900 characters, the positions share a mask");
    long long w2 = walks_along(t, "root ::= ([ab]* [ ]?){0,200}", "ab ab ", 250);
    printf("    ([ab]* [ ]?){0,200}, 250 positions: %lld walks\n", w2);
    TEST_ASSERT(w2 >= 0 && w2 <= 4, "([ab]* [ ]?){0,200}: the positions share a mask");
    free_tokenizer(t);
}

/* The JSON-mode mask (trie walk) against the per-token decode it replaced,
 * along a document. */
static void check_fsm_document(Tokenizer *t, const int *doc, int n, const char *what) {
    FSMState fsm;
    fsm_init(&fsm);
    int vocab = t->vocab_size;
    float *a = (float *)malloc((size_t)vocab * sizeof(float));
    int agree = 1;
    int prev = -1;
    for (int k = 0; k <= n && agree; k++) {
        for (int i = 0; i < vocab; i++) a[i] = 0.0f;
        fsm_compute_token_mask(&fsm, t, prev, a, vocab);
        /* Twice: the second comes from the per-state cache. */
        for (int i = 0; i < vocab; i++) a[i] = 0.0f;
        fsm_compute_token_mask(&fsm, t, prev, a, vocab);
        JsonGrammarState g0 = fsm.json;
        int eos_ok;
        {
            JsonGrammarState f = g0;
            json_grammar_finalize(&f);
            eos_ok = json_grammar_is_complete(&f);
        }
        for (int id = 0; id < vocab; id++) {
            int want;
            if (tokenizer_is_eog(t, id, NULL)) {
                want = eos_ok;
            } else {
                const char *piece = tokenizer_decode(t, prev, id);
                JsonGrammarState g = g0;
                want = piece[0] != '\0';
                for (const char *p = piece; want && *p; p++) want = json_grammar_step(&g, *p) != JSON_ST_INVALID;
            }
            if (want != (a[id] > -1e29f)) {
                agree = 0;
                printf("    %s step %d token %d: mask %d, brute %d\n", what, k, id, a[id] > -1e29f, want);
                break;
            }
        }
        if (k < n) { fsm_advance(&fsm, t, prev, doc[k]); prev = doc[k]; }
    }
    TEST_ASSERT(agree, what);
    free(a);
}

static void test_fsm_mask_small(void) {
    Tokenizer *t = make_tokenizer(PIECES, N_PIECES, 35);
    /* {"a": [1, true, "é"]} as tokens of the fixture: {" a ": space [ 1 ,
     * space true , space " Ã© "] } */
    int doc[] = { 12, 3, 13, 9, 10, 6, 8, 9, 16, 8, 9, 2, 29, 41, 1 };
    check_fsm_document(t, doc, (int)(sizeof(doc) / sizeof(doc[0])), "fsm trie mask == decode (fixture)");
    free_tokenizer(t);
}

/* With a model: the whole vocabulary, along a document, and the time per
 * mask (the brief: json_object must not get slower). */
static void test_fsm_mask_model(void) {
    const char *path = getenv("DAVROS_TEST_MODEL");
    if (!path || !*path) { printf("  (DAVROS_TEST_MODEL unset: model vocabulary skipped)\n"); return; }
    MappedFile mf;
    if (mapped_file_open(&mf, path) != TN_OK) { printf("  (cannot open %s: skipped)\n", path); return; }
    GGUFHeader hdr;
    Tokenizer t;
    memset(&t, 0, sizeof(t));
    if (gguf_read_header(&hdr, mf.data, mf.size) != TN_OK || tokenizer_load_from_gguf(&t, &hdr) != TN_OK) {
        printf("  (no tokenizer in %s: skipped)\n", path);
        mapped_file_close(&mf);
        return;
    }
    const char *text = "{\"name\": \"Zoë\", \"tags\": [\"a\", \"b\"], \"n\": -1.5e3, \"ok\": true}";
    int toks[256];
    int n = tokenizer_encode(&t, text, strlen(text), toks, 256);
    TEST_ASSERT(n > 0, "model tokenizer encodes the document");
    if (n > 0) check_fsm_document(&t, toks, n, "fsm trie mask == decode (model vocabulary)");

    FSMState fsm;
    fsm_init(&fsm);
    for (int k = 0; k < n && k < 6; k++) fsm_advance(&fsm, &t, k ? toks[k - 1] : -1, toks[k]);
    float *lg = (float *)malloc((size_t)t.vocab_size * sizeof(float));
    int64_t t0 = xtc_clock_mono();
    int reps = 50;
    for (int r = 0; r < reps; r++) fsm_compute_token_mask(&fsm, &t, toks[5], lg, t.vocab_size);
    double us = (double)(xtc_clock_mono() - t0) / 1e3 / reps;
    printf("  json_object mask, %d-token vocabulary, inside a string: %.1f us per step\n", t.vocab_size, us);
    free(lg);
    tokenizer_free(&t);
    gguf_header_free(&hdr);
    mapped_file_close(&mf);
}

int main(void) {
    printf("=== GBNF grammars and token masks ===\n");
    (void)xtc_runtime_set_blocking_threads(1);   /* test_prefetch_claimed_when_queued holds the one thread */
    RUN_TEST(test_parse_good);
    RUN_TEST(test_parse_bad);
    RUN_TEST(test_parse_limits);
    RUN_TEST(test_match);
    RUN_TEST(test_runtime_limits);
    RUN_TEST(test_work_limit);
    RUN_TEST(test_long_alternative_cost);
    RUN_TEST(test_memory_budget);
    RUN_TEST(test_gbnf_mask);
    RUN_TEST(test_gbnf_mask_bounded);
    RUN_TEST(test_gbnf_nullable_repeat_cost);
    RUN_TEST(test_prefetch_claimed_when_queued);
    RUN_TEST(test_fsm_mask_small);
    RUN_TEST(test_fsm_mask_model);
    xtc_blocking_shutdown();   /* the prefetch pool's threads, for the leak check */
    TEST_SUMMARY();
}
