/*
 * tests/test_regex_gbnf.c — regex and choice lists as GBNF
 * (sampling/regex_gbnf.h, ROADMAP 3.23). Each pattern's grammar must
 * accept exactly the strings the pattern matches whole (checked through
 * the grammar engine itself: gbnf_compile, then gbnf_state_accept and
 * gbnf_state_can_end), and each unsupported feature must be refused with
 * its name.
 */
#include "test_harness.h"
#include "sampling/gbnf.h"
#include "sampling/regex_gbnf.h"
#include "api/grammar_ref.h"

/* 1 when grammar g accepts the whole of s. */
static int whole(const GbnfGrammar *g, const char *s) {
    char err[128];
    GbnfState *st = gbnf_state_new(g, err, sizeof(err));
    if (!st) return -1;
    int ok = gbnf_state_accept(st, s, strlen(s)) == 0 && gbnf_state_can_end(st);
    gbnf_state_free(st);
    return ok;
}

/* The pattern accepts every string in yes and none in no (NULL-ended). */
static void check(const char *pattern, const char *const *yes, const char *const *no) {
    char err[256], what[600];
    char *text = regex_to_gbnf(pattern, err, sizeof(err));
    snprintf(what, sizeof(what), "/%s/ converts (%s)", pattern, text ? "ok" : err);
    TEST_ASSERT(text != NULL, what);
    if (!text) return;
    GbnfGrammar *g = gbnf_compile(text, err, sizeof(err));
    snprintf(what, sizeof(what), "/%s/ compiles: %s (%s)", pattern, text, g ? "ok" : err);
    TEST_ASSERT(g != NULL, what);
    for (int i = 0; g && yes[i]; i++) {
        snprintf(what, sizeof(what), "/%s/ matches \"%s\"", pattern, yes[i]);
        TEST_ASSERT_EQ(whole(g, yes[i]), 1, what);
    }
    for (int i = 0; g && no[i]; i++) {
        snprintf(what, sizeof(what), "/%s/ does not match \"%s\"", pattern, no[i]);
        TEST_ASSERT_EQ(whole(g, no[i]), 0, what);
    }
    gbnf_free(g);
    free(text);
}

#define L(...) ((const char *const[]){ __VA_ARGS__, NULL })

static void regex_matches(void) {
    check("abc", L("abc"), L("ab", "abcd", ""));
    check("^a|b$", L("a", "b"), L("ab", ""));
    check("[0-9]{3}-[0-9]{4}", L("555-1234"), L("55-1234", "555-12345", "abc-defg"));
    check("\\d+(\\.\\d+)?", L("3", "3.14", "10.0"), L("3.", ".5", "x"));
    check("(?:yes|no)!?", L("yes", "no!", "no"), L("yesno", "maybe"));
    check("[^a-c]x", L("dx", "zx", "1x"), L("ax", "cx", "x"));
    check("\\w+@\\w+\\.com", L("me@site.com", "a_1@b2.com"), L("me@site.org", "@site.com"));
    check("a.c", L("abc", "a-c", "a\xc3\xa9" "c"), L("a\nc", "ac"));
    check("colou?r", L("color", "colour"), L("colouur"));
    check("x{2,}", L("xx", "xxxxx"), L("x", ""));
    check("x{0,2}y", L("y", "xy", "xxy"), L("xxxy"));
    check("\\(\\d\\)\\*", L("(4)*"), L("4*", "(4)"));
    check("[\\d.]+", L("1.2.3", "..."), L("", "a"));
    check("[]a]", L("]", "a"), L("b"));
    check("\\s?\\S", L(" x", "x"), L("  ", " "));
    check("\\x41\\u00e9", L("A\xc3\xa9"), L("Ae"));
    /* Python's octal escapes and its {,n}. */
    check("\\012|\\01x|[\\101]", L("\n", "\x01x", "A"), L("12", "\n12"));
    check("a{,2}b{,}", L("", "aa", "abbb"), L("aaa", "a{,2}"));
    check("[a\\-z]", L("a", "-", "z"), L("m"));
    check("[\\^a]", L("^", "a"), L("b"));
    check("[\\\\\"]x\\\\", L("\\x\\", "\"x\\"), L("ax\\"));
    check("a\\$", L("a$"), L("a"));
    /* Repeats of something that can be empty. */
    check("(a*)*", L("", "a", "aaa"), L("b", "ab"));
    check("(a|)+b", L("b", "aab"), L("", "a"));
    check("(?:a?b?)*c", L("c", "abbac"), L("", "abba"));
    check("(a{0,2}){2,}", L("", "aaaaa"), L("b"));
    /* More optional copies of a nullable item than the 128 the left
     * references were once chained to (review of 865c4751, finding 1). */
    check("(a?){0,200}", L("", "a", "aaaaaaaaaa"), L("b", "ab"));
    check("(a*){0,130}", L("", "aaa"), L("b"));
    check("(a|){2,200}", L("", "aa"), L("b"));
    check("(a?){3,140}", L("", "aaaa"), L("ba"));
    check("(\\w*,?){0,200}", L("", "ab,cd,", "x,,y"), L(" ", "a b"));
    check("(.?){0,1000}", L("", "anything at all"), L("a\nb"));
}

static void refused(const char *pattern, const char *want) {
    char err[256], what[300];
    char *text = regex_to_gbnf(pattern, err, sizeof(err));
    snprintf(what, sizeof(what), "/%s/ refused naming \"%s\" (got \"%s\")", pattern, want,
             text ? "accepted" : err);
    TEST_ASSERT(!text && strstr(err, want) != NULL, what);
    free(text);
}

static void regex_refusals(void) {
    refused("a(?=b)", "lookahead");
    refused("(?<=a)b", "lookbehind");
    refused("(?P<n>a)", "named group");
    refused("(?i)abc", "inline flags");
    refused("(a)\\1", "backreference");
    refused("\\bword\\b", "word boundary");
    refused("a*?", "lazy");
    refused("a++", "possessive");
    refused("a^b", "anchor");
    refused("\\p{L}", "Unicode property");
    refused("[[:alpha:]]", "class inside a class");
    refused("(ab", "unbalanced");
    refused("ab)", "unbalanced");
    refused("*a", "nothing to repeat");
    refused("[abc", "unterminated");
    refused("x{3,1}", "n < m");
    refused("x{5000}", "above 2000");
    refused("\\q", "escape \\q");
    refused("a{1}{2}", "quantifier on a quantifier");
    refused("\\400", "above \\377");
    char deep[2 * (REGEX_MAX_DEPTH + 1) + 2], *q = deep;
    for (int i = 0; i <= REGEX_MAX_DEPTH; i++) *q++ = '(';
    *q++ = 'a';
    for (int i = 0; i <= REGEX_MAX_DEPTH; i++) *q++ = ')';
    *q = '\0';
    refused(deep, "nested more than 64");
}

static void choices(void) {
    const char *list[] = { "positive", "negative", "say \"hi\"", "caf\xc3\xa9", "", "c\\d" };
    char err[128];
    char *text = choice_to_gbnf(list, 6, err, sizeof(err));
    TEST_ASSERT(text != NULL, "six choices convert");
    GbnfGrammar *g = text ? gbnf_compile(text, err, sizeof(err)) : NULL;
    TEST_ASSERT(g != NULL, "and compile");
    for (int i = 0; g && i < 6; i++)
        TEST_ASSERT_EQ(whole(g, list[i]), 1, "each choice is accepted");
    TEST_ASSERT(g && whole(g, "pos") == 0 && whole(g, "positive!") == 0 && whole(g, "neutral") == 0,
                "a prefix, a longer string and another word are not");
    gbnf_free(g);
    free(text);
    TEST_ASSERT(choice_to_gbnf(list, 0, err, sizeof(err)) == NULL && strstr(err, "1 to"),
                "an empty list is refused");
    /* A NUL inside a choice would cut it short as a C string. */
    GrammarRef *nul = grammar_ref_from_choices("[\"a\\u0000b\"]", err, sizeof(err));
    TEST_ASSERT(nul == NULL && strstr(err, "NUL"), "a choice holding NUL is refused");
    grammar_ref_release(nul);
}

int main(void) {
    printf("=== regex and choice as GBNF (sampling/regex_gbnf) ===\n");
    RUN_TEST(regex_matches);
    RUN_TEST(regex_refusals);
    RUN_TEST(choices);
    TEST_SUMMARY();
}
