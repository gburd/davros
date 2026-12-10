/*
 * tests/fuzz/fuzz_regex.c — the regex and choice-list compilers a request's
 * guided_regex, guided_choice and structured_outputs reach (row 1-21).
 *
 * The input's first byte picks the compiler, then comes the pattern (or a
 * JSON choice list), then optionally a NUL byte and the walk bytes
 * (fuzz_grammar.h). Each goes through the grammar_ref constructor
 * http_server.c's pool_grammar() calls: regex_to_gbnf() or
 * choice_to_gbnf(), then the GBNF compiler on what it wrote, so a regex
 * the converter accepts but whose GBNF does not compile is found too.
 */
#include "sampling/regex_gbnf.h"

#include "fuzz_grammar.h"

#include <stdio.h>

#define FUZZ_NAME "regex"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 1) return 0;
    gbnf_memory_limit_set(FUZZ_GRAMMAR_MEMORY);
    const uint8_t *walk;
    size_t n_walk;
    char *text = fuzz_split(data + 1, size - 1, &walk, &n_walk);
    if (!text) return 0;
    char err[256];
    if (data[0] & 1) {
        fuzz_grammar_ref_walk(grammar_ref_from_choices(text, err, sizeof(err)), walk, n_walk);
    } else {
        /* The converter's own output must compile: a regex it accepts and
         * the GBNF compiler then refuses is a converter bug (but for a
         * size limit, or invalid UTF-8 copied from the pattern). */
        char *gbnf = regex_to_gbnf(text, err, sizeof(err));
        if (gbnf) {
            GbnfGrammar *g = gbnf_compile(gbnf, err, sizeof(err));
            if (!g && !strstr(err, "more than") && !strstr(err, "invalid UTF-8")) {
                fprintf(stderr, "regex_to_gbnf wrote GBNF that does not compile: %s\n", err);
                abort();
            }
            gbnf_free(g);
            free(gbnf);
        }
        fuzz_grammar_ref_walk(grammar_ref_from_regex(text, err, sizeof(err)), walk, n_walk);
    }
    free(text);
    return 0;
}

#include "fuzz_main.h"
