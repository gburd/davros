/*
 * api/grammar_ref.c — see api/grammar_ref.h.
 */
#include "api/grammar_ref.h"
#include "api/json_schema.h"
#include "api/json_value.h"
#include "sampling/regex_gbnf.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

GrammarRef *grammar_ref_from_gbnf(char *text, char *err, size_t err_size) {
    if (!text) { if (err && err_size) snprintf(err, err_size, "out of memory"); return NULL; }
    GbnfGrammar *g = gbnf_compile(text, err, err_size);
    /* A grammar whose start already passes a run-time limit is refused
     * here, with its reason, not when a session starts. */
    GbnfState *probe = g ? gbnf_state_new(g, err, err_size) : NULL;
    if (g && !probe) { gbnf_free(g); g = NULL; }
    gbnf_state_free(probe);
    GrammarRef *r = g ? (GrammarRef *)calloc(1, sizeof(*r)) : NULL;
    if (!r) {
        if (g && err && err_size) snprintf(err, err_size, "out of memory");
        gbnf_free(g);
        free(text);
        return NULL;
    }
    atomic_init(&r->refs, 1);
    r->grammar = g;
    r->text = text;
    return r;
}

GrammarRef *grammar_ref_from_schema(const char *schema_json, char *err, size_t err_size) {
    char jerr[128];
    JsonValue *schema = json_value_parse(schema_json, strlen(schema_json), NULL, jerr, sizeof(jerr));
    if (!schema) {
        if (err && err_size) snprintf(err, err_size, "the schema is not valid JSON (%s)", jerr);
        return NULL;
    }
    char *text = json_schema_to_gbnf(schema, err, err_size);
    json_value_free(schema);
    if (!text) return NULL;
    return grammar_ref_from_gbnf(text, err, err_size);
}

GrammarRef *grammar_ref_from_regex(const char *pattern, char *err, size_t err_size) {
    char *text = regex_to_gbnf(pattern, err, err_size);
    return text ? grammar_ref_from_gbnf(text, err, err_size) : NULL;
}

GrammarRef *grammar_ref_from_choices(const char *choices_json, char *err, size_t err_size) {
    char jerr[128];
    JsonValue *v = json_value_parse(choices_json, strlen(choices_json), NULL, jerr, sizeof(jerr));
    const char **list = NULL;
    if (v && v->type == JV_ARR && v->n > 0)
        list = (const char **)calloc((size_t)v->n, sizeof(char *));
    int ok = list != NULL, nul = 0;
    for (int i = 0; ok && i < v->n; i++) {
        ok = v->v[i].type == JV_STR && !(nul = strlen(v->v[i].s) != v->v[i].len);
        list[i] = ok ? v->v[i].s : NULL;
    }
    char *text = ok ? choice_to_gbnf(list, v->n, err, err_size) : NULL;
    if (!ok && err && err_size) {
        const char *why = "choice must be an array of strings";
        if (nul) why = "choice strings cannot contain NUL";
        else if (v && v->type == JV_ARR && v->n == 0) why = "choice is an empty list";
        snprintf(err, err_size, "%s", why);
    }
    free(list);
    json_value_free(v);
    return text ? grammar_ref_from_gbnf(text, err, err_size) : NULL;
}

GrammarRef *grammar_ref_retain(GrammarRef *r) {
    if (r) atomic_fetch_add(&r->refs, 1);
    return r;
}

void grammar_ref_release(GrammarRef *r) {
    if (!r || atomic_fetch_sub(&r->refs, 1) != 1) return;
    gbnf_free(r->grammar);
    free(r->text);
    free(r);
}
