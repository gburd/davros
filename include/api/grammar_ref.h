#ifndef TN_GRAMMAR_REF_H
#define TN_GRAMMAR_REF_H

/*
 * api/grammar_ref — a compiled grammar shared by the choices of one request
 * (2026-11-16). Each choice's job holds a reference; the jobs may be freed
 * by the request proc or by the engine (an orphaned job), so the count is
 * atomic.
 */

#include "sampling/gbnf.h"
#include <stdatomic.h>
#include <stddef.h>

typedef struct GrammarRef {
    atomic_int   refs;
    GbnfGrammar *grammar;
    char        *text;      /* the GBNF the grammar came from */
} GrammarRef;

/* Compiles GBNF text (taken: freed here on failure too). NULL with the
 * reason in err. */
GrammarRef *grammar_ref_from_gbnf(char *text, char *err, size_t err_size);

/* Parses a JSON schema (text), converts it and compiles the grammar. NULL
 * with the reason in err (the unsupported keyword, a JSON error, a grammar
 * limit). */
GrammarRef *grammar_ref_from_schema(const char *schema_json, char *err, size_t err_size);

/* A vLLM regex (sampling/regex_gbnf.h, matched whole) or a choice list
 * (choices_json: a JSON array of strings) as a compiled grammar. NULL with
 * the reason in err (the unsupported regex feature, a non-string choice). */
GrammarRef *grammar_ref_from_regex(const char *pattern, char *err, size_t err_size);
GrammarRef *grammar_ref_from_choices(const char *choices_json, char *err, size_t err_size);

GrammarRef *grammar_ref_retain(GrammarRef *r);
void grammar_ref_release(GrammarRef *r);   /* NULL is fine */

#endif /* TN_GRAMMAR_REF_H */
