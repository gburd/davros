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
#include "core/sort.h"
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

/* Feeds `piece` up to `steps` times under grammar `text`, a mask over the
 * 94 printable ASCII characters before each one. Returns the steps done; a
 * limit's message goes to why, the walk's work to *work. */
static int walk_piece(const char *text, const char *piece, int steps, char *why, size_t why_size,
                      unsigned long long *work) {
    char ascii[94][2];
    const char *pieces[94];
    for (int i = 0; i < 94; i++) {
        ascii[i][0] = (char)('!' + i);
        ascii[i][1] = '\0';
        pieces[i] = ascii[i];
    }
    Tokenizer *t = make_tokenizer(pieces, 94, -1);
    GbnfGrammar *g = compile_ok(text);
    GbnfState *st = g ? gbnf_state_new(g, NULL, 0) : NULL;
    unsigned char allowed[94];
    int done = 0;
    while (st && done < steps && gbnf_state_allowed(st, tokenizer_vocab_trie(t), allowed) == 0 &&
           gbnf_state_accept(st, piece, 1) == 0)
        done++;
    snprintf(why, why_size, "%s", st ? gbnf_state_error(st) : "no state");
    *work = st ? gbnf_state_work(st) : 0;
    gbnf_state_free(st);
    gbnf_free(g);
    free_tokenizer(t);
    return done;
}

/* A class's cost does not grow with its length (row 1-140): under twelve
 * '+' it is looked up in 4096 stacks for every character. Scanned from end
 * to end, a class of 3900 characters took 2.4 s a mask. */
static void test_long_class_cost(void) {
    static char text[48000];
    char why[160];
    unsigned long long small = 0, big = 0;
    int a = walk_piece("root ::= [a-z\\U00010000]++++++++++++", "a", 20, why, sizeof(why), &small);
    int o = snprintf(text, sizeof(text), "root ::= [a-z");
    for (int i = 0; i < 3900; i++)   /* every other one, so that no two make a range */
        o += snprintf(text + o, sizeof(text) - (size_t)o, "\\U%08X", 0x10000 + 2 * i);
    snprintf(text + o, sizeof(text) - (size_t)o, "]++++++++++++");
    int b = walk_piece(text, "a", 20, why, sizeof(why), &big);
    printf("    12 '+', 20 steps: work %llu with 2 ranges, %llu with 3901 %s\n", small, big, why);
    TEST_ASSERT(a == 20 && b == 20,
                "a class of 3900 characters under 12 '+' walks as a short one does");
    TEST_ASSERT(big <= 2 * small, "looking a character up costs about the same in a long class");
}

/* One entry of a class as the grammar's text has it: a character, or a
 * range (hi < lo for a reversed one). */
typedef struct { uint32_t lo, hi; int range; } ClassEntry;

/* The two class tests of the matcher before classes were kept in order: a
 * scan of every entry. */
static int ref_char(const ClassEntry *c, int n, int negated, uint32_t cp) {
    int found = 0;
    for (int i = 0; i < n; i++) found = found || (c[i].lo <= cp && cp <= c[i].hi);
    return found == !negated;
}

static int ref_partial(const ClassEntry *c, int n, int negated, uint32_t value, int n_remain) {
    if (n_remain == 1 && value < 2) return 0;
    uint32_t low = value << (n_remain * 6), high = low | ((1u << (n_remain * 6)) - 1);
    if (low == 0) low = n_remain == 2 ? 1u << 11 : n_remain == 3 ? 1u << 16 : low;
    for (int i = 0; i < n; i++)
        if (c[i].lo <= high && low <= c[i].hi) return !negated;
    return negated;
}

static uint32_t g_class_rng;
static uint32_t class_rnd(uint32_t n) {
    g_class_rng = g_class_rng * 1664525u + 1013904223u;
    return (uint32_t)(((uint64_t)g_class_rng * n) >> 32);
}

/* cp as UTF-8 in out[4]; returns the length. */
static int put_utf8(uint32_t cp, char *out) {
    if (cp < 0x80) { out[0] = (char)cp; return 1; }
    int n = cp < 0x800 ? 2 : cp < 0x10000 ? 3 : 4;
    for (int i = n - 1; i > 0; i--, cp >>= 6) out[i] = (char)(0x80 | (cp & 0x3F));
    out[0] = (char)((0xF00 >> n) | cp);
    return n;
}

/* Compares the matcher with the reference on cp and on each unfinished
 * prefix of it. The matcher takes a character byte by byte, so a prefix
 * that is refused refuses cp too. Returns the answers that differ. */
static int class_differs(GbnfState *st, const ClassEntry *c, int n, int negated, uint32_t cp) {
    char b[4];
    const int len = put_utf8(cp, b);
    int bad = 0, open = 1;
    for (int k = 1; k < len; k++) {
        open = open && ref_partial(c, n, negated, cp >> (6 * (len - k)), len - k);
        bad += (gbnf_state_test(st, b, (size_t)k) == 1) != open;
    }
    return bad + ((gbnf_state_test(st, b, (size_t)len) == 1) !=
                  (open && ref_char(c, n, negated, cp)));
}

/* Compiles the class and compares it at every entry's ends, one past them,
 * inside it (for a reversed range, between its ends), at 0, at 0x10FFFF and
 * at random characters. Returns the answers that differ, -1 when it does
 * not compile. */
static int check_class(const ClassEntry *c, int n, int negated) {
    char *text = (char *)malloc((size_t)n * 21 + 32), err[160] = "";
    int o = sprintf(text, "root ::= [%s", negated ? "^" : "");
    for (int i = 0; i < n; i++) {
        o += sprintf(text + o, "\\U%08X", (unsigned)c[i].lo);
        if (c[i].range) o += sprintf(text + o, "-\\U%08X", (unsigned)c[i].hi);
    }
    sprintf(text + o, "]");
    GbnfGrammar *g = gbnf_compile(text, err, sizeof(err));
    GbnfState *st = g ? gbnf_state_new(g, err, sizeof(err)) : NULL;
    int bad = st ? 0 : -1;
    for (int i = 0; st && i < n + 40; i++) {
        uint32_t at[6] = { 0, 0x10FFFF, class_rnd(0x110000), class_rnd(0x800), class_rnd(0x80), 0 };
        if (i < n) {
            at[0] = c[i].lo; at[1] = c[i].hi; at[2] = c[i].lo ? c[i].lo - 1 : 0;
            at[3] = c[i].hi + 1; at[4] = c[i].hi ? c[i].hi - 1 : 0;
            at[5] = c[i].lo / 2 + c[i].hi / 2;
        }
        for (int k = 0; k < 6; k++)
            if (at[k] <= 0x10FFFF) bad += class_differs(st, c, n, negated, at[k]);
    }
    if (bad) printf("    %d differ: %.90s\n", bad, st ? text : err);
    gbnf_state_free(st);
    gbnf_free(g);
    free(text);
    return bad;
}

/* The parser puts a class in order and merges its ranges, and the matcher
 * bisects it: every answer is a scan's of the class as it was written. */
static void test_class_order(void) {
    static const ClassEntry reversed[] = { { 0x4E10, 0x4E00, 1 } };
    static const ClassEntry beside[] = { { 'a', 'f', 1 }, { 'k', 'g', 1 }, { 'l', 'p', 1 },
                                         { 0xE9, 0xC0, 1 }, { 0xEA, 0xEA, 0 } };
    static const ClassEntry ends[] = { { 0x10FFFF, 0x10FFFF, 0 }, { 1, 5, 1 }, { 0, 0, 0 },
                                       { 0x10FFF0, 0x10FFFE, 1 } };
    /* A rule that fills its array: nothing past its end is read. */
    gbnf_free(compile_ok("root ::= \"abcdefghijklmno\""));
    /* What is left of a class, in elements. A range and a reversed one that
     * start alike are one range whichever comes first. */
    static const struct { const char *text; uint32_t len; } left[] = {
        { "root ::= [5-25-9]", 2 }, { "root ::= [5-95-2]", 2 }, { "root ::= [a-cd-f]", 2 },
        { "root ::= [ba]", 2 }, { "root ::= [aca]", 2 }, { "root ::= [a-ce-g]", 4 } };
    for (size_t i = 0; i < sizeof(left) / sizeof(left[0]); i++) {
        GbnfGrammar *g = compile_ok(left[i].text);
        TEST_ASSERT(g && g->elems[g->rule_start[g->root]].len == left[i].len, left[i].text);
        gbnf_free(g);
    }
    for (int neg = 0; neg < 2; neg++) {
        TEST_ASSERT(check_class(reversed, 1, neg) == 0, "a reversed range alone");
        TEST_ASSERT(check_class(beside, 5, neg) == 0,
                    "a reversed range beside others: no character between its ends matches");
        TEST_ASSERT(check_class(ends, 4, neg) == 0, "U+0000 and U+10FFFF, adjoining ranges");
    }
    static ClassEntry c[3000];
    int bad = 0, classes = 0;
    for (g_class_rng = 1; classes < 600; classes++) {
        const int n = classes % 100 == 99 ? 3000 : 1 + (int)class_rnd(12);
        /* A narrow span makes overlaps and duplicates; a wide one, gaps. */
        const uint32_t base = class_rnd(0x10FF00), span = class_rnd(3) ? 40 : 0x10FFFF - base;
        for (int i = 0; i < n; i++) {
            c[i].lo = c[i].hi = base + class_rnd(span + 1);
            c[i].range = class_rnd(2) == 0;   /* reversed about half the time */
            if (c[i].range) c[i].hi = base + class_rnd(span + 1);
        }
        bad += check_class(c, n, (int)class_rnd(2)) != 0;
    }
    printf("    %d random classes, %d with an answer that differs\n", classes, bad);
    TEST_ASSERT(bad == 0, "random classes: overlaps, duplicates, reversed ranges, negated");
}

/* A call that finds a character in no class takes no stack operation, so
 * its looks have a limit of their own: 2048 stacks of a class with an entry
 * either side of every character, beside one stack that takes them all. */
static void test_looks_limit(void) {
    enum { N = 20000 };
    static char text[8000], piece[N][5];
    static const char *pieces[N];
    static unsigned char allowed[N];
    for (int i = 0; i < N; i++) {
        piece[i][put_utf8(0x4E00 + (uint32_t)i, piece[i])] = '\0';
        pieces[i] = piece[i];
    }
    Tokenizer *t = make_tokenizer(pieces, N, -1);
    t->byte_encode = 0;   /* the pieces are UTF-8 as they stand */
    int o = snprintf(text, sizeof(text), "root ::= .+ | [a");
    for (int i = 0; i < 300; i++)
        o += snprintf(text + o, sizeof(text) - (size_t)o, "\\U%08X",
                      0x3000 + 2 * i + (i > 9) * 0x20000);
    snprintf(text + o, sizeof(text) - (size_t)o, "]+++++++++++");
    GbnfGrammar *g = compile_ok(text);
    GbnfState *st = g ? gbnf_state_new(g, NULL, 0) : NULL;
    int rc = st ? gbnf_state_accept(st, "aaaaaaaaaaaa", 12) : -1;
    TEST_ASSERT(rc == 0, "twelve characters reach 2048 stacks");
    rc = st ? gbnf_state_allowed(st, tokenizer_vocab_trie(t), allowed) : 0;
    TEST_ASSERT(rc != 0 && strstr(gbnf_state_error(st), "too much work per token"),
                "a mask that looks at every stack for 20000 characters fails on the work limit");
    gbnf_state_free(st);
    gbnf_free(g);
    free_tokenizer(t);
}

/* The same limit where no character has more than one byte: 2048 stacks
 * refuse each of 94 characters after every run of up to 120 'a'. */
static void test_looks_limit_ascii(void) {
    enum { RUNS = 120, N = RUNS * 94 };
    static char piece[N][RUNS + 2], text[8000];
    static const char *pieces[N];
    static unsigned char allowed[N];
    for (int i = 0; i < N; i++) {
        memset(piece[i], 'a', (size_t)(i / 94));
        piece[i][i / 94] = (char)('!' + i % 94);
        pieces[i] = piece[i];
    }
    Tokenizer *t = make_tokenizer(pieces, N, -1);
    int o = snprintf(text, sizeof(text), "root ::= .{0,1000} | [a\\x01");
    for (int i = 0; i < 600; i++)
        o += snprintf(text + o, sizeof(text) - (size_t)o, "\\U%08X", 0x3000 + 2 * i);
    snprintf(text + o, sizeof(text) - (size_t)o, "]+++++++++++");
    GbnfGrammar *g = compile_ok(text);
    GbnfState *st = g ? gbnf_state_new(g, NULL, 0) : NULL;
    TEST_ASSERT(st && gbnf_state_accept(st, "aaaaaaaaaaaa", 12) == 0, "2048 stacks");
    int rc = st ? gbnf_state_allowed(st, tokenizer_vocab_trie(t), allowed) : 0;
    TEST_ASSERT(rc != 0 && strstr(gbnf_state_error(st), "too much work per token"),
                "one-byte characters count towards the looks limit");
    gbnf_state_free(st);
    gbnf_free(g);
    free_tokenizer(t);
}

/* McIlroy's adversary ("A killer adversary for quicksort", 1999): it picks
 * the order of the elements while they are sorted, to cost a quicksort the
 * most. */
static struct { int *val, gas, solid, cand; long long compares; } g_adv;

static int adversary(const void *a, const void *b) {
    const int x = *(const int *)a, y = *(const int *)b;
    g_adv.compares++;
    if (g_adv.val[x] == g_adv.gas && g_adv.val[y] == g_adv.gas)
        g_adv.val[x == g_adv.cand ? x : y] = g_adv.solid++;
    if (g_adv.val[x] == g_adv.gas) g_adv.cand = x;
    else if (g_adv.val[y] == g_adv.gas) g_adv.cand = y;
    return (g_adv.val[x] > g_adv.val[y]) - (g_adv.val[x] < g_adv.val[y]);
}

typedef struct { int key, pos, pad; } SortItem;
static int by_key(const void *a, const void *b) {
    const int x = ((const SortItem *)a)->key, y = ((const SortItem *)b)->key;
    return (x > y) - (x < y);
}

/* tn_sort(): no order of the input makes it slow, and equal elements keep
 * their order. */
static void test_sort(void) {
    enum { N = 50000 };
    int *v = (int *)malloc(N * sizeof(int));
    g_adv.val = (int *)malloc(N * sizeof(int));
    for (int n = 2; n <= N; n *= 5) {
        int bits = 0;
        while ((1 << bits) < n) bits++;
        for (int i = 0; i < n; i++) { v[i] = i; g_adv.val[i] = n; }
        g_adv.gas = n;
        g_adv.solid = g_adv.cand = 0;
        g_adv.compares = 0;
        tn_sort(v, (size_t)n, sizeof(int), adversary);
        const long long most = (long long)n * (bits + 2);
        TEST_ASSERT(g_adv.compares <= most, "n * (log2(n) + 2) compares at most");
        for (int i = 0; i < n; i++) { v[i] = i; g_adv.val[i] = n - i; }
        g_adv.gas = -1;   /* the values stay as they are: descending */
        g_adv.compares = 0;
        tn_sort(v, (size_t)n, sizeof(int), adversary);
        TEST_ASSERT(g_adv.compares <= most && v[0] == n - 1, "and for a descending order");
    }
    int ok = 1;
    for (int n = 0; n < 300; n++) {
        SortItem it[300];
        for (int i = 0; i < n; i++) {
            it[i].key = (int)class_rnd(20);
            it[i].pos = i;
            it[i].pad = ~i;
        }
        tn_sort(it, (size_t)n, sizeof(SortItem), by_key);
        for (int i = 0; i < n; i++) ok &= it[i].pad == ~it[i].pos;
        for (int i = 1; i < n; i++)
            ok &= it[i - 1].key < it[i].key ||
                  (it[i - 1].key == it[i].key && it[i - 1].pos < it[i].pos);
    }
    TEST_ASSERT(ok, "sorted, equal elements in their order, at every length to 299");
    free(v);
    free(g_adv.val);
}

/* The node table's slots are spread (row 1-140): an optional group under
 * a count and a star holds 2403 stacks whose (parent, element) pairs are
 * regular. In runs of slots they took 195 probes a push at {400}, 5 s for
 * 43 steps. Probes count as work, so the walk's work bounds them. */
static void test_chain_node_slots(void) {
    char why[160];
    unsigned long long work = 0;
    int done = walk_piece("root ::= (\"a\" | \"b\")?{400}*.root \"a\"", "x", 40, why, sizeof(why),
                          &work);
    printf("    (\"a\" | \"b\")?{400}*: %d steps, work %llu %s\n", done, work, why);
    TEST_ASSERT(done == 40, "an optional group under {400}* walks 40 steps");
    TEST_ASSERT(work < 40ull * 1000 * 1000, "its pushes probe a few slots each");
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
    RUN_TEST(test_long_class_cost);
    RUN_TEST(test_class_order);
    RUN_TEST(test_looks_limit);
    RUN_TEST(test_looks_limit_ascii);
    RUN_TEST(test_sort);
    RUN_TEST(test_chain_node_slots);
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
