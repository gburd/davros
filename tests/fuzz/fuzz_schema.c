/*
 * tests/fuzz/fuzz_schema.c — the JSON schema to GBNF converter a request's
 * response_format json_schema (and guided_json) reaches (row 1-21).
 *
 * The input is the schema text, then optionally a NUL byte and the walk
 * bytes (fuzz_grammar.h). It goes through grammar_ref_from_schema(), what
 * http_server.c's pool_grammar() calls: json_value_parse(),
 * json_schema_to_gbnf() and the GBNF compiler on its output. A schema the
 * converter accepts whose grammar then fails to compile is a converter
 * bug, unless it failed on a size limit or on invalid UTF-8: the tree
 * parser keeps a string's bytes as sent, and the compiler refuses a
 * literal that is not UTF-8 (the request gets a 400 either way).
 */
#include "api/json_schema.h"
#include "api/json_value.h"

#include "fuzz_grammar.h"

#include <stdio.h>

#define FUZZ_NAME "schema"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    gbnf_memory_limit_set(FUZZ_GRAMMAR_MEMORY);
    const uint8_t *walk;
    size_t n_walk;
    char *text = fuzz_split(data, size, &walk, &n_walk);
    if (!text) return 0;
    char err[256];
    JsonValue *schema = json_value_parse(text, strlen(text), NULL, err, sizeof(err));
    char *gbnf = schema ? json_schema_to_gbnf(schema, err, sizeof(err)) : NULL;
    json_value_free(schema);
    if (gbnf) {
        GbnfGrammar *g = gbnf_compile(gbnf, err, sizeof(err));
        if (!g && !strstr(err, "more than") && !strstr(err, "invalid UTF-8")) {
            fprintf(stderr, "json_schema_to_gbnf wrote GBNF that does not compile: %s\n", err);
            abort();
        }
        gbnf_free(g);
        free(gbnf);
    }
    fuzz_grammar_ref_walk(grammar_ref_from_schema(text, err, sizeof(err)), walk, n_walk);
    free(text);
    return 0;
}

#include "fuzz_main.h"
