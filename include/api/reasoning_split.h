#ifndef TN_REASONING_SPLIT_H
#define TN_REASONING_SPLIT_H

/*
 * api/reasoning_split — a reply's thinking as "reasoning_content"
 * (2026-11-17, ROADMAP 3.10; llama.cpp's --reasoning-format deepseek).
 *
 * Models that think in <think>...</think> (Qwen3, DeepSeek-R1 distills,
 * Nemotron) write the block first, then the answer. The splitter is fed the
 * reply piece by piece and hands out two texts: what is inside the block
 * (reasoning) and what follows it (content), each without the tags and
 * without the whitespace next to them. A reply that does not open with
 * <think> (after whitespace) is all content, unchanged. When the prompt
 * itself ends inside an open block (DeepSeek-R1's template writes
 * "<think>\n" after the assistant header), the reply starts in the
 * reasoning (think_prompt_open(), reasoning/thought_filter.h). Text that
 * might still be a tag or trailing whitespace is held until the next piece
 * tells; reason_split_finish() releases it.
 */

#include <stddef.h>

/* --reasoning-format: none leaves the block in the content; deepseek moves
 * it to reasoning_content (the default, as llama.cpp's auto does for these
 * templates). */
enum { REASONING_FORMAT_NONE = 0, REASONING_FORMAT_DEEPSEEK };
#define REASONING_BUDGET_MAX (1 << 24)   /* --reasoning-budget upper bound */

/* "none" | "deepseek" -> REASONING_FORMAT_*, or -1. */
int reasoning_format_parse(const char *s);
const char *reasoning_format_name(int f);

typedef struct {
    int    mode;              /* where in the reply (reasoning_split.c) */
    char  *hold;              /* text not yet given to either side */
    size_t hlen, hcap;
    char  *reason;            /* reasoning ready to send */
    size_t rlen, rcap;
    char  *content;           /* content ready to send */
    size_t clen, ccap;
    int    oom;
} ReasonSplit;

/* open: the prompt ended inside a <think> block. */
void reason_split_init(ReasonSplit *rs, int open);
void reason_split_feed(ReasonSplit *rs, const char *text, size_t n);
/* The end of the reply: held text goes to the side it was on. */
void reason_split_finish(ReasonSplit *rs);
/* Take the text ready on one side (heap, NULL when none); clears it. */
char *reason_split_take_reasoning(ReasonSplit *rs);
char *reason_split_take_content(ReasonSplit *rs);
void reason_split_free(ReasonSplit *rs);

#endif /* TN_REASONING_SPLIT_H */
