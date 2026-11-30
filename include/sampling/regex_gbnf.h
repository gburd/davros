#ifndef TN_REGEX_GBNF_H
#define TN_REGEX_GBNF_H

/*
 * sampling/regex_gbnf — a regular expression, or a list of choices, as a
 * GBNF grammar (2026-11-29, ROADMAP 3.23), so vLLM's structured output
 * kinds `regex` and `choice` run on the grammar engine (sampling/gbnf.h)
 * with its per-state mask cache, as json_schema does.
 *
 * The regex is matched against the whole output, as vLLM's guided_regex
 * is (an optional leading ^ and trailing $ say the same). Supported: a
 * literal character (UTF-8), ".", character classes [...] and [^...] with
 * ranges, the escapes \d \D \w \W \s \S (ASCII, as Python's re.ASCII), \t
 * \n \r \f \v \xHH \uHHHH, octal \0, \0N, \0NN and \NNN, and an escaped
 * punctuation character, groups (...) and (?:...), alternation |, and the
 * greedy quantifiers * + ? {m} {m,} {m,n} {,n}. "." matches any character
 * but a newline.
 *
 * Refused with an error naming the feature (the server answers 400): lazy
 * and possessive quantifiers (*? +?), lookahead and lookbehind, named
 * groups, inline flags, backreferences (\1), word boundaries and anchors
 * inside the pattern (\b \B \A \Z, ^ or $ not at the ends), Unicode
 * properties (\p), and a class inside a class ([[:alpha:]]). Each of them
 * either needs a lookahead the masks do not have or means a set the
 * grammar engine cannot express the way the client means it.
 *
 * Limits: a pattern of REGEX_MAX_LEN bytes, groups nested REGEX_MAX_DEPTH
 * deep, counts up to the grammar's 2000 repetitions (gbnf.h's limits then
 * apply to the compiled grammar).
 */

#include <stddef.h>

#define REGEX_MAX_LEN   (64 * 1024)
#define REGEX_MAX_DEPTH 64
#define CHOICE_MAX      4096     /* choices in one list */

/* The pattern as GBNF text whose root matches exactly the strings the
 * pattern matches whole (heap; the caller frees it), or NULL with the
 * reason in err ("unsupported: lookahead (?=...) at offset 4", "unbalanced
 * parentheses"). */
char *regex_to_gbnf(const char *pattern, char *err, size_t err_size);

/* GBNF whose root is exactly one of the n strings (heap), or NULL with the
 * reason in err (no choices, too many, an empty one is fine). */
char *choice_to_gbnf(const char *const *choices, int n, char *err, size_t err_size);

#endif /* TN_REGEX_GBNF_H */
