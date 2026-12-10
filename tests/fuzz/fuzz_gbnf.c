/*
 * tests/fuzz/fuzz_gbnf.c — the GBNF compiler and matcher a request's
 * "grammar" (and guided_grammar) reaches (row 1-21).
 *
 * The input is the grammar text, then optionally a NUL byte and the bytes
 * that pick the tokens of a constrained walk (fuzz_grammar.h). The text
 * goes through grammar_ref_from_gbnf(), what http_server.c's
 * pool_grammar() calls for it: gbnf_compile() and the probe session that
 * refuses a grammar whose start already passes a limit.
 */
#include "fuzz_grammar.h"

#define FUZZ_NAME "gbnf"

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    gbnf_memory_limit_set(FUZZ_GRAMMAR_MEMORY);
    const uint8_t *walk;
    size_t n_walk;
    char *text = fuzz_split(data, size, &walk, &n_walk);
    if (!text) return 0;
    char err[256];
    fuzz_grammar_ref_walk(grammar_ref_from_gbnf(text, err, sizeof(err)), walk, n_walk);
    return 0;
}

#include "fuzz_main.h"
