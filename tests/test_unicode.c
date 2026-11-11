/*
 * tests/test_unicode.c — tokenizer Unicode helpers (tokenizer/unicode.h):
 * category flags, lowercase, NFD first code point and UTF-8 decoding follow
 * llama.cpp (unicode.cpp / unicode-data.cpp), including how malformed UTF-8
 * becomes U+FFFD one byte at a time.
 */
#include "test_harness.h"
#include "tokenizer/unicode.h"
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

int main(void) {
    printf("=== Tokenizer Unicode helpers ===\n");
    RUN_TEST(test_flags);
    RUN_TEST(test_case_and_nfd);
    RUN_TEST(test_utf8);
    TEST_SUMMARY();
}
