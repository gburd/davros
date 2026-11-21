/*
 * tests/test_unicode.c — tokenizer Unicode helpers (tokenizer/unicode.h):
 * category flags, lowercase, NFD first code point and UTF-8 decoding follow
 * llama.cpp (unicode.cpp / unicode-data.cpp), including how malformed UTF-8
 * becomes U+FFFD one byte at a time. Streamed text holds an incomplete
 * trailing character back (TnUtf8Hold), and the JSON writer never emits
 * invalid UTF-8.
 */
#include "test_harness.h"
#include "tokenizer/unicode.h"
#include "api/json_write.h"
#include <stdlib.h>
#include <string.h>

static void test_flags(void) {
    TEST_ASSERT(tn_uni_flags('a') & TN_UNI_LETTER, "a is a letter");
    TEST_ASSERT(tn_uni_flags('7') & TN_UNI_NUMBER, "7 is a number");
    TEST_ASSERT(tn_uni_flags('$') & TN_UNI_SYMBOL, "$ is a symbol");
    TEST_ASSERT(tn_uni_flags('!') & TN_UNI_PUNCT, "! is punctuation");
    TEST_ASSERT(tn_uni_flags(' ') & TN_UNI_WHITESPACE, "space is whitespace");
    TEST_ASSERT(tn_uni_flags(0x3000) & TN_UNI_WHITESPACE, "ideographic space");
    TEST_ASSERT(tn_uni_flags(0x0301) & TN_UNI_MARK, "combining acute is a mark");
    TEST_ASSERT(tn_uni_flags(0x4E2D) & TN_UNI_LETTER, "CJK ideograph is a letter");
    TEST_ASSERT(tn_uni_flags(0x0BE6) & TN_UNI_NUMBER, "Tamil digit zero is a number");
    TEST_ASSERT(tn_uni_flags(0x1F680) & TN_UNI_SYMBOL, "rocket emoji is a symbol");
    TEST_ASSERT(tn_uni_flags(0x200D) & TN_UNI_CONTROL, "ZWJ is a format control");
    TEST_ASSERT(tn_uni_flags(0x110000) == 0, "beyond U+10FFFF: no flags");
}

static void test_case_and_nfd(void) {
    TEST_ASSERT(tn_uni_tolower('Q') == 'q', "ASCII lowercase");
    TEST_ASSERT(tn_uni_tolower(0x00C9) == 0x00E9, "E acute");
    TEST_ASSERT(tn_uni_tolower(0x0411) == 0x0431, "Cyrillic Be");
    TEST_ASSERT(tn_uni_tolower(0x0130) == 0x0069, "dotted capital I: simple mapping");
    TEST_ASSERT(tn_uni_tolower(0x4E2D) == 0x4E2D, "no case");
    TEST_ASSERT(tn_uni_nfd_first(0x00E9) == 'e', "e acute -> e");
    TEST_ASSERT(tn_uni_nfd_first(0x1EA0) == 'A', "A dot below -> A");
    TEST_ASSERT(tn_uni_nfd_first('x') == 'x', "ASCII unchanged");
}

static void test_utf8(void) {
    size_t n;
    TEST_ASSERT(tn_utf8_decode("\xE4\xB8\xAD", 3, &n) == 0x4E2D && n == 3, "3-byte sequence");
    TEST_ASSERT(tn_utf8_decode("\xF0\x9F\x9A\x80", 4, &n) == 0x1F680 && n == 4, "4-byte sequence");
    TEST_ASSERT(tn_utf8_decode("\xE4\xB8", 2, &n) == TN_UNI_REPLACEMENT && n == 1, "truncated: one byte");
    TEST_ASSERT(tn_utf8_decode("\xC0\x80", 2, &n) == TN_UNI_REPLACEMENT && n == 1, "overlong: one byte");
    TEST_ASSERT(tn_utf8_decode("\x80", 1, &n) == TN_UNI_REPLACEMENT && n == 1, "stray continuation byte");
    TEST_ASSERT(tn_utf8_decode("\xF4\x90\x80\x80", 4, &n) == TN_UNI_REPLACEMENT, "above U+10FFFF");
    char b[4];
    TEST_ASSERT(tn_utf8_encode(0x1F680, b) == 4 && memcmp(b, "\xF0\x9F\x9A\x80", 4) == 0, "encode 4 bytes");
    TEST_ASSERT(tn_utf8_encode(0xE9, b) == 2 && memcmp(b, "\xC3\xA9", 2) == 0, "encode 2 bytes");
    TEST_ASSERT(tn_utf8_len(0xE4) == 3 && tn_utf8_len('a') == 1 && tn_utf8_len(0x80) == 1, "lead-byte length");
}

typedef struct { char out[256]; int calls; } Sink;

static int sink(const char *text, void *ud) {
    Sink *k = (Sink *)ud;
    strncat(k->out, text, sizeof(k->out) - strlen(k->out) - 1);
    k->calls++;
    return 0;
}

/* 1 when s is well-formed UTF-8 (tn_utf8_decode never gives U+FFFD for
 * bytes other than U+FFFD's own). */
static int valid_utf8(const char *s) {
    for (size_t n = strlen(s), i = 0; i < n;) {
        size_t adv;
        if (tn_utf8_decode(s + i, n - i, &adv) == TN_UNI_REPLACEMENT &&
            memcmp(s + i, "\xEF\xBF\xBD", 3) != 0) return 0;
        i += adv;
    }
    return 1;
}

/* Every split of "a<c>b" into two pieces, for a 2-, 3- and 4-byte <c>:
 * each emitted piece is valid UTF-8 and the pieces join to the input. */
static void test_hold_every_split(void) {
    const char *chars[] = { "\xC3\xA9", "\xE4\xB8\xAD", "\xF0\x9F\x98\x80" };
    int ok = 1;
    for (int c = 0; c < 3; c++) {
        char in[16];
        snprintf(in, sizeof(in), "a%sb", chars[c]);
        size_t len = strlen(in);
        for (size_t cut = 0; cut <= len; cut++) {
            for (size_t cut2 = cut; cut2 <= len; cut2++) {
                char p1[16], p2[16], p3[16];
                memcpy(p1, in, cut); p1[cut] = '\0';
                memcpy(p2, in + cut, cut2 - cut); p2[cut2 - cut] = '\0';
                snprintf(p3, sizeof(p3), "%s", in + cut2);
                TnUtf8Hold h;
                memset(&h, 0, sizeof(h));
                Sink k;
                memset(&k, 0, sizeof(k));
                const char *ps[3] = { p1, p2, p3 };
                for (int i = 0; i < 3; i++) {
                    char before[256];
                    snprintf(before, sizeof(before), "%s", k.out);
                    (void)tn_utf8_hold_emit(&h, ps[i], 0, sink, &k);
                    ok &= valid_utf8(k.out + strlen(before));
                }
                (void)tn_utf8_hold_emit(&h, NULL, 1, sink, &k);
                ok &= strcmp(k.out, in) == 0 && h.n == 0;
            }
        }
    }
    TEST_ASSERT(ok, "every two-cut split of 2/3/4-byte characters: valid pieces, same text");
}

static void test_hold_single_bytes(void) {
    const char *in = "\xF0\x9F\x8E\x89 \xE6\x9E\x9C";   /* party popper, space, CJK */
    TnUtf8Hold h;
    memset(&h, 0, sizeof(h));
    Sink k;
    memset(&k, 0, sizeof(k));
    for (const char *p = in; *p; p++) {
        char b[2] = { *p, '\0' };
        (void)tn_utf8_hold_emit(&h, b, 0, sink, &k);
    }
    (void)tn_utf8_hold_emit(&h, NULL, 1, sink, &k);
    TEST_ASSERT(strcmp(k.out, in) == 0 && k.calls == 3, "byte tokens: three whole characters out");
}

static void test_hold_invalid_and_tail(void) {
    TnUtf8Hold h;
    memset(&h, 0, sizeof(h));
    Sink k;
    memset(&k, 0, sizeof(k));
    /* A stray continuation byte is not held: it is U+FFFD at once. */
    (void)tn_utf8_hold_emit(&h, "x\x80y", 0, sink, &k);
    TEST_ASSERT(strcmp(k.out, "x\xEF\xBF\xBDy") == 0 && h.n == 0, "stray byte replaced, nothing held");
    /* A lead the next piece does not continue: U+FFFD, then the piece. */
    memset(&k, 0, sizeof(k));
    (void)tn_utf8_hold_emit(&h, "\xE4\xB8", 0, sink, &k);
    TEST_ASSERT(k.calls == 0 && h.n == 2, "partial character held");
    (void)tn_utf8_hold_emit(&h, "z", 0, sink, &k);
    TEST_ASSERT(strcmp(k.out, "\xEF\xBF\xBDz") == 0, "broken character becomes one U+FFFD");
    /* End of stream with a partial tail: one U+FFFD, never raw bytes. */
    memset(&k, 0, sizeof(k));
    (void)tn_utf8_hold_emit(&h, "ok\xF0\x9F\x98", 0, sink, &k);
    TEST_ASSERT(strcmp(k.out, "ok") == 0, "4-byte lead + 2 held");
    (void)tn_utf8_hold_emit(&h, NULL, 1, sink, &k);
    TEST_ASSERT(strcmp(k.out, "ok\xEF\xBF\xBD") == 0 && h.n == 0, "final flush: U+FFFD");
    TEST_ASSERT(tn_utf8_partial_tail("\xC0", 1) == 0 && tn_utf8_partial_tail("\xF5", 1) == 0,
                "C0/F5 can never start a character: not held");
}

static void test_json_backstop(void) {
    JsonBuf jb;
    jb_init(&jb);
    jb_str(&jb, "a\xF0\x9F\xE4\xB8\xAD\xC3");
    char *s = jb_finish(&jb);
    TEST_ASSERT(s && strcmp(s, "\"a\xEF\xBF\xBD\xE4\xB8\xAD\xEF\xBF\xBD\"") == 0,
                "jb_str replaces malformed UTF-8, keeps valid characters");
    free(s);
}

int main(void) {
    printf("=== Tokenizer Unicode helpers ===\n");
    RUN_TEST(test_flags);
    RUN_TEST(test_case_and_nfd);
    RUN_TEST(test_utf8);
    RUN_TEST(test_hold_every_split);
    RUN_TEST(test_hold_single_bytes);
    RUN_TEST(test_hold_invalid_and_tail);
    RUN_TEST(test_json_backstop);
    TEST_SUMMARY();
}
