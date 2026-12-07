/*
 * tests/test_pretokenize.c — BPE pre-tokenization (tokenizer/pretokenize.c):
 * fragment boundaries for each llama.cpp pipeline (default, gpt2, llama3,
 * qwen2, smollm) on contractions, digits, punctuation, whitespace runs and
 * UTF-8, plus name mapping and capacity handling. Expected splits follow
 * llama.cpp's unicode_regex_split_custom_* behaviour.
 */
#include "test_harness.h"
#include "tokenizer/pretokenize.h"
#include <string.h>

/* Joins fragments with '|' for compact comparison. */
static const char *split(PretokType t, const char *s) {
    static char out[1024];
    size_t st[256], ln[256];
    int n = pretokenize(t, s, strlen(s), st, ln, 256);
    size_t k = 0;
    out[0] = '\0';
    for (int i = 0; i < n && k + 2 < sizeof(out); i++) {
        if (i) out[k++] = '|';
        memcpy(out + k, s + st[i], ln[i]);
        k += ln[i];
    }
    out[k] = '\0';
    return n < 0 ? "<error>" : out;
}

#define EXPECT(type, in, want) do { \
    const char *_g = split(type, in); \
    TEST_ASSERT(strcmp(_g, want) == 0, #type ": " #in); \
    if (strcmp(_g, want) != 0) printf("    got  [%s]\n    want [%s]\n", _g, want); \
} while (0)

static void test_gpt2(void) {
    EXPECT(PRETOK_GPT2, "I'm here", "I|'m| here");
    EXPECT(PRETOK_GPT2, "they'll go", "they|'ll| go");
    EXPECT(PRETOK_GPT2, "a  b", "a| | b");                 /* \s+(?!\S) keeps one space for the word */
    EXPECT(PRETOK_GPT2, "x 12345 y", "x| 12345| y");
    EXPECT(PRETOK_GPT2, "Hi!!  (ok)", "Hi|!!| | (|ok|)");
    EXPECT(PRETOK_GPT2, "?\n\nB", "?|\n|\n|B");
}

static void test_llama3(void) {
    EXPECT(PRETOK_LLAMA3, "?\n\nBIT", "?\n\n|BIT");          /* punctuation absorbs trailing newlines */
    EXPECT(PRETOK_LLAMA3, "x 12345", "x| |123|45");
    EXPECT(PRETOK_LLAMA3, "I'M here", "I|'M| here");        /* contractions case-insensitive */
    EXPECT(PRETOK_LLAMA3, "a\n\n  b", "a|\n\n| | b");
}

static void test_qwen2_smollm_default(void) {
    EXPECT(PRETOK_QWEN2, "x 123", "x| |1|2|3");              /* one digit per piece */
    EXPECT(PRETOK_SMOLLM, "x 123 y", "x| |1|2|3| y");
    EXPECT(PRETOK_DEFAULT, "What?\n\nBIT", "What|?|\n|\n|BIT");
    EXPECT(PRETOK_DEFAULT, "v 12345", "v| |123|45");
    EXPECT(PRETOK_DEFAULT, "a+=b", "a|+=|b");                /* [\p{P}$+<=>^~|]+ first */
}

static void test_utf8(void) {
    EXPECT(PRETOK_GPT2, "café naïve", "café| naïve");
    EXPECT(PRETOK_LLAMA3, "東京は首都", "東京は首都");
    EXPECT(PRETOK_GPT2, "a — b", "a| —| b");                 /* em dash is punctuation */
    EXPECT(PRETOK_GPT2, "go 🚀!", "go| 🚀!");                 /* symbol + punct share [^\s\p{L}\p{N}]+ */
    /* A truncated UTF-8 tail must not be split mid-sequence nor read past. */
    const char bad[] = { 'a', (char)0xE6, (char)0x9D, 0 };
    size_t st[8], ln[8];
    int n = pretokenize(PRETOK_GPT2, bad, 3, st, ln, 8);
    size_t total = 0;
    for (int i = 0; i < n; i++) total += ln[i];
    TEST_ASSERT(n > 0 && total == 3, "fragments cover malformed UTF-8 exactly");
}

/* Pipelines added 2026-11-10 (llama-vocab.cpp regex lists); each split was
 * checked against llama-tokenize on the matching ggml-vocab file. */
static void test_more_pipelines(void) {
    EXPECT(PRETOK_SMOLLM, "x 12 y", "x| |1|2| y");          /* starcoder, refact, command-r */
    EXPECT(PRETOK_FALCON, "a`b 1234", "a|`|b| |123|4");      /* backquote is a punctuation run; then [0-9]{3} */
    EXPECT(PRETOK_FALCON, "x 123456", "x| |123|456");
    EXPECT(PRETOK_QWEN35, "e\xCC\x81x 12", "e\xCC\x81x| |1|2"); /* combining mark joins the letters */
    EXPECT(PRETOK_QWEN2, "e\xCC\x81x", "e|\xCC\x81x");         /* the mark is the optional lead of "x" */
    EXPECT(PRETOK_NEWLINES, "a b\n\nc", "a b|\n\n|c");
    EXPECT(PRETOK_DEEPSEEK_LLM, "Hi there\n12", "Hi| there|\n|12");
    EXPECT(PRETOK_DEEPSEEK_LLM, "a  ", "a|  ");               /* \s+$ */
    EXPECT(PRETOK_DEEPSEEK_CODER, "if (x) 12", "if| (|x|)| |1|2");
    EXPECT(PRETOK_DEEPSEEK_CODER, "\xE4\xB8\xAD\xE6\x96\x87" "ab", "\xE4\xB8\xAD\xE6\x96\x87|ab");
}

static void test_api(void) {
    TEST_ASSERT_EQ(pretok_type_from_name(NULL), PRETOK_DEFAULT, "absent key -> default");
    TEST_ASSERT_EQ(pretok_type_from_name("smollm"), PRETOK_SMOLLM, "smollm");
    TEST_ASSERT_EQ(pretok_type_from_name("qwen2"), PRETOK_QWEN2, "qwen2");
    TEST_ASSERT_EQ(pretok_type_from_name("llama-bpe"), PRETOK_LLAMA3, "llama-bpe");
    TEST_ASSERT_EQ(pretok_type_from_name("olmo"), PRETOK_GPT2, "olmo");
    TEST_ASSERT_EQ(pretok_type_from_name("brand-new"), PRETOK_DEFAULT, "unknown -> default");
    int fl = 0;
    TEST_ASSERT(pretok_lookup("brand-new", &fl) == PRETOK_DEFAULT && (fl & PRETOK_F_UNKNOWN), "unknown is flagged");
    TEST_ASSERT(pretok_lookup("command-r", &fl) == PRETOK_SMOLLM && fl == 0, "command-r");
    TEST_ASSERT(pretok_lookup("deepseek-coder", &fl) == PRETOK_DEEPSEEK_CODER, "deepseek-coder");
    TEST_ASSERT(pretok_lookup("llama-bpe", &fl) == PRETOK_LLAMA3 &&
                (fl & PRETOK_F_IGNORE_MERGES) && (fl & PRETOK_F_ADD_BOS), "llama-bpe options");
    TEST_ASSERT(pretok_lookup("gemma4", &fl) == PRETOK_NEWLINES && (fl & PRETOK_F_SPM_STYLE), "gemma4");
    TEST_ASSERT(pretok_lookup(NULL, &fl) == PRETOK_DEFAULT && fl == 0, "absent key: default, no warning");
    size_t st[2], ln[2];
    TEST_ASSERT_EQ(pretokenize(PRETOK_GPT2, "a b c d", 7, st, ln, 2), -1, "too few slots -> -1");
    TEST_ASSERT_EQ(pretokenize(PRETOK_NONE, "a b", 3, st, ln, 2), 1, "none = one fragment");
    TEST_ASSERT_EQ(pretokenize(PRETOK_GPT2, "", 0, st, ln, 2), 0, "empty input");
}

/* TEKKEN (llama.cpp LLAMA_VOCAB_PRE_TYPE_TEKKEN, "pixtral"): a word is an
 * optional prefix char, then capitals then lower case, so camelCase splits;
 * digits one at a time; punctuation runs take trailing newlines and '/'. A
 * non-ASCII letter is both cases (llama.cpp matches on collapsed text). */
static void test_tekken(void) {
    EXPECT(PRETOK_TEKKEN, "HelloWorld iPhone", "Hello|World| i|Phone");
    EXPECT(PRETOK_TEKKEN, "XMLHttpRequest", "XMLHttp|Request");
    EXPECT(PRETOK_TEKKEN, "DON'T x", "DON|'T| x");
    EXPECT(PRETOK_TEKKEN, "x 12", "x| |1|2");
    EXPECT(PRETOK_TEKKEN, "a.\n/\nb", "a|.\n/\n|b");
    /* É is both cases: U*L+ backtracks to the lone É, then U+L* takes COLE */
    EXPECT(PRETOK_TEKKEN, "ÉCOLE école", "É|COLE| école");
    TEST_ASSERT(pretok_type_from_name("pixtral") == PRETOK_TEKKEN, "pixtral -> tekken");
}

/* GPT4O (llama.cpp LLAMA_VOCAB_PRE_TYPE_GPT4O, "gpt-4o"): TEKKEN's words
 * plus an English contraction suffix, digits in runs of up to three. */
static void test_gpt4o(void) {
    EXPECT(PRETOK_GPT4O, "DON'T we're", "DON'T| we're");
    EXPECT(PRETOK_GPT4O, "x 12345", "x| |123|45");
    EXPECT(PRETOK_GPT4O, "HelloWorld", "Hello|World");
    TEST_ASSERT(pretok_type_from_name("llama4") == PRETOK_GPT4O, "llama4 -> gpt-4o");
}

/* DEEPSEEK3_LLM ("deepseek-v3") and KIMI_K2 ("kimi-k2"); each split is
 * llama.cpp 7d7f028's unicode_regex_split on the same string. */
static void test_deepseek_v3_kimi_k2(void) {
    EXPECT(PRETOK_DEEPSEEK_V3, "x 12345 ab", "x| |123|45| ab");
    EXPECT(PRETOK_DEEPSEEK_V3, ".hidden a^b", ".hidden| a|^b");   /* ASCII punctuation leads */
    EXPECT(PRETOK_DEEPSEEK_V3, "#include <x.h>", "#include| <|x|.h|>");
    EXPECT(PRETOK_DEEPSEEK_V3, "$100 +5", "$|100| +|5");
    EXPECT(PRETOK_DEEPSEEK_V3, "a  b", "a| | b");
    EXPECT(PRETOK_DEEPSEEK_V3, "\xE6\x97\xA5\xE6\x9C\xAC\xE3\x81\xAE\xE3\x83\x86" "and",
           "\xE6\x97\xA5\xE6\x9C\xAC\xE3\x81\xAE\xE3\x83\x86" "|and");  /* CJK and kana run */
    EXPECT(PRETOK_DEEPSEEK_V3, "a\xE3\x81\xAE\xE3\x83\x86", "a|\xE3\x81\xAE\xE3\x83\x86");
    EXPECT(PRETOK_DEEPSEEK_V3, "e\xCC\x81x", "e\xCC\x81x");     /* a mark joins letters */
    EXPECT(PRETOK_KIMI_K2, "\xE4\xB8\xAD\xE6\x96\x87" "English\xE6\xB7\xB7",
           "\xE4\xB8\xAD\xE6\x96\x87" "|English|\xE6\xB7\xB7");      /* Han apart */
    EXPECT(PRETOK_KIMI_K2, "HelloWorld DON'T we're", "HelloWorld| DON'T| we're");
    EXPECT(PRETOK_KIMI_K2, "x 12345", "x| |123|45");
    EXPECT(PRETOK_KIMI_K2, "!!x", "!!|x");
    TEST_ASSERT(pretok_type_from_name("hunyuan-dense") == PRETOK_DEEPSEEK_V3, "hunyuan-dense");
    TEST_ASSERT(pretok_type_from_name("deepseek-v3") == PRETOK_DEEPSEEK_V3, "deepseek-v3");
    TEST_ASSERT(pretok_type_from_name("kimi-k2") == PRETOK_KIMI_K2, "kimi-k2");
}

int main(void) {
    printf("=== BPE Pre-tokenization Tests ===\n");
    RUN_TEST(test_tekken);
    RUN_TEST(test_gpt4o);
    RUN_TEST(test_deepseek_v3_kimi_k2);
    RUN_TEST(test_gpt2);
    RUN_TEST(test_llama3);
    RUN_TEST(test_qwen2_smollm_default);
    RUN_TEST(test_utf8);
    RUN_TEST(test_more_pipelines);
    RUN_TEST(test_api);
    TEST_SUMMARY();
}
