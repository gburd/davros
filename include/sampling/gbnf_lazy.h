#ifndef TN_GBNF_LAZY_H
#define TN_GBNF_LAZY_H

/*
 * sampling/gbnf_lazy — a grammar that applies only once the reply writes
 * its first bytes (2026-12-10, row 3-108: tool calls under tool_choice
 * auto, as llama.cpp's lazy grammars).
 *
 * The reply samples freely while a watcher looks for the trigger word in
 * its text (the format's call marker, such as "<tool_call>"). Where the
 * word appears, a GbnfState of the grammar is made and fed the text from
 * the word on, so the next token is constrained; once the grammar may end
 * (the call closed) the state is freed and the reply is free again, until
 * the word appears again.
 *
 * The word does not count inside a skipped span: a reasoning block at the
 * reply's start (or from the start when the prompt opened it), as
 * llama.cpp keeps a lazy grammar off while the reasoning budget is
 * active; or, with skip_anywhere, every span (harmony's message bodies,
 * so that only a header's recipient arms the call).
 *
 * Until the word appears the sampling is exactly the unconstrained one:
 * the watcher only reads the text.
 */

#include "sampling/gbnf.h"
#include <stddef.h>

/* What arms a lazy grammar. The strings are borrowed and must outlive the
 * generation (the callers pass string literals). */
typedef struct {
    const char *word;          /* the grammar's first bytes; NULL = not lazy */
    const char *skip_open;     /* a span the word does not count in (NULL: none) */
    const char *skip_close;
    int         skip_anywhere; /* every span, not only one at the reply's start */
    int         at_start;      /* the word counts only at the reply's start: after
                                  whitespace and the reasoning block (Llama 3, 4) */
    const char *lead;          /* at_start: may come just before the word, and is not
                                  the grammar's (Llama 4's <|python_start|>) */
    char        arm_at;        /* at_start: arm only once the word, a run of name
                                  characters [A-Za-z0-9_.-] and this byte are written
                                  (Llama 4's "[" name "("); 0 = at the word. Also
                                  ends alt's name */
    const char *alt;           /* not at_start: a second word, which arms once a name
                                  and arm_at follow it (Qwen3-Coder's "<function=" name
                                  ">"); the grammar refuses a name it does not offer */
} GbnfTrigger;

#define GBNF_LAZY_HOLD 64      /* bytes of text held to see a tag split over tokens */
#define GBNF_LAZY_SPAN 128     /* most bytes from the word to arm_at */

typedef struct {
    const GbnfTrigger *trig;
    int    mode;               /* where in the reply (gbnf_lazy.c) */
    int    skipped;            /* the reply's leading span was seen (it opens once) */
    int    led;                /* the lead was seen */
    char   buf[GBNF_LAZY_SPAN + GBNF_LAZY_HOLD * 2];
    size_t len;
} GbnfLazy;

/* Starts watching a reply. in_skip: the prompt opened the reasoning
 * block, so the reply starts inside it. */
void gbnf_lazy_init(GbnfLazy *lz, const GbnfTrigger *trig, int in_skip);

/* After each sampled token while unarmed (*st NULL), with its text: where
 * the word appears, *st becomes a new state of g fed the text from the
 * word on (and is freed again at once if that already ends the call).
 * Returns 0; 1 when the rest of the text after the word does not fit the
 * grammar (*st stays NULL and the watcher looks for the word again after
 * it: that call stays free text); -1 when a state could not be made or
 * failed a limit (*st NULL, the reason in err). */
int gbnf_lazy_feed(GbnfLazy *lz, const GbnfGrammar *g, GbnfState **st, const char *text, size_t n,
                   char *err, size_t err_size);

/* Before each sample while armed: once the call may end, *st is freed and
 * set NULL, and the reply is free text again. It runs before the sample,
 * where the sampler would wait for its mask walk (gbnf_state_prefetch)
 * anyway, rather than right after the token that ended the call, where it
 * would wait for the walk meant to overlap the next forward step. */
void gbnf_lazy_poll(GbnfLazy *lz, GbnfState **st);

#endif /* TN_GBNF_LAZY_H */
