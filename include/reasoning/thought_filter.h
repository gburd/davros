#ifndef TN_THOUGHT_FILTER_H
#define TN_THOUGHT_FILTER_H

#include "core/platform.h"

/**
 * State machine for filtering hidden <think>...</think> reasoning tokens.
 *
 * Tokens within <think> tags are consumed (hidden from user output).
 * All other tokens pass through for display.
 */
typedef enum {
  FILTER_PASSTHROUGH,         /* Normal output mode */
  FILTER_BUFFERING_OPEN_TAG,  /* Accumulating partial "<think>" match */
  FILTER_THINKING,            /* Inside <think> block, consuming tokens */
  FILTER_BUFFERING_CLOSE_TAG, /* Accumulating partial "</think>" match */
  FILTER_OUTPUT               /* Past </think>, back to output mode */
} FilterState;

/**
 * Thought filter context.
 */
typedef struct {
  FilterState state;
  char tag_buffer[16];   /* Buffer for partial tag match */
  int tag_pos;           /* Current position in tag_buffer */
  int think_token_count; /* Number of tokens consumed during thinking */
} ThoughtFilter;

/**
 * Initialize the thought filter to passthrough mode.
 */
void thought_filter_init(ThoughtFilter *f);

/**
 * Process a single decoded token string through the filter.
 *
 * @param f               Filter state (modified in-place)
 * @param token_str       The decoded token string (null-terminated)
 * @param output_buf      Output buffer for text to display
 * @param output_buf_size Size of output_buf in bytes (must be >= 1)
 * @return                true if output_buf contains text to print,
 *                        false if the token was consumed (hidden thinking)
 */
bool thought_filter_process(ThoughtFilter *f, const char *token_str,
                            char *output_buf, size_t output_buf_size);

/**
 * Get the number of tokens consumed during <think> blocks.
 */
int thought_filter_think_count(const ThoughtFilter *f);

/**
 * Whether a rendered prompt ends inside a thinking block: its last opening
 * tag comes after its last closing tag and only whitespace follows. 0 when
 * it does not; THINK_OPEN_THINK for "<think>" (DeepSeek-R1's template opens
 * the block for the model, 2026-11-17); THINK_OPEN_CHANNEL for Gemma 4's
 * "<|channel>thought" (its template opens one after a tool result when
 * thinking is on, review w8-api8c-2 F2).
 */
#define THINK_OPEN_THINK   1
#define THINK_OPEN_CHANNEL 2
int think_prompt_open(const char *prompt);

#endif /* TN_THOUGHT_FILTER_H */
