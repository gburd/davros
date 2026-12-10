#ifndef TN_CHAT_TEMPLATE_H
#define TN_CHAT_TEMPLATE_H

/*
 * chat_template.h — Jinja2 renderer for LLM chat templates.
 *
 * Implemented in C++17 (src/tokenizer/chat_template.cpp) and exposed via
 * extern "C" so the rest of the C99 engine calls it as a plain C function.
 *
 * The template string is read from the GGUF file at tokenizer.chat_template
 * (or comes from --chat-template-file / a request) and is rendered the way
 * Hugging Face transformers renders it: Jinja2 with trim_blocks and
 * lstrip_blocks on, one trailing newline of the template dropped,
 * raise_exception() and strftime_now() available, and a tojson filter that
 * does not escape non-ASCII. Measured against llama.cpp's reference
 * templates (tests/test_chat_template_corpus.c).
 *
 * Supported Jinja2:
 *   {{ }} {% %} {# #} with -/+ whitespace control
 *   if/elif/else, for (tuple targets, `if` filter, else, loop.*), break,
 *   continue, set (also ns.attr and {% set x %}...{% endset %}), macro
 *   (positional, keyword and default parameters), {% filter %},
 *   {% generation %}
 *   literals: strings, ints, floats, lists, tuples, dicts, true/false/none
 *   operators: + - * / // % ** ~, comparisons (chained), in, not in, and,
 *     or, not, x if c else y, attribute/item access, slices
 *   globals: namespace, range, dict, raise_exception, strftime_now
 *   filters: abs capitalize count d default dictsort e escape first float
 *     from_json indent int items join last length list lower map max min
 *     reject rejectattr replace reverse round safe select selectattr sort
 *     string sum title tojson trim unique upper
 *   tests: boolean callable defined divisibleby eq equalto even false
 *     float ge gt in integer iterable le lower lt mapping ne none number
 *     odd sameas sequence string true undefined upper
 *   str methods: split rsplit strip lstrip rstrip startswith endswith
 *     replace lower upper title capitalize find rfind count format join
 *     splitlines isdigit isalpha isalnum isspace islower isupper
 *   list methods: append pop extend index count; dict: get items keys values
 * Not supported (fail with an error): the call, block, extends, include,
 *   import, raw and with tags; star arguments (*args, **kwargs); string % formatting, integers outside
 *   int64 (an overflow is an error, not a big integer).
 *
 * Limits (a template may come from a request; see SECTION 0 of the .cpp):
 * parser nesting 64, tree height 128, render frames 128, 100 000 render
 * steps (about 50 ms), 128 MiB of values built, 64 MiB per string, value
 * nesting 64 (no cycles), range() 65 536 items. Exceeding one fails the
 * render (NULL). Every reference template renders within them at the API
 * maximum of 64 messages of 64 KiB.
 */

#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

/*
 * Render a chat template over plain string messages.
 *
 *   tmpl                  — template string (NUL-terminated)
 *   roles[]               — role strings: "user", "assistant", "system", …
 *   contents[]            — message content strings (parallel to roles)
 *   n_messages            — number of messages
 *   bos_token_str         — BOS special-token string (e.g. "<｜begin▁of▁sentence｜>")
 *   eos_token_str         — EOS special-token string
 *   add_generation_prompt — 1 = append assistant generation prefix, 0 = don't
 *
 * Returns a malloc'd NUL-terminated string, or NULL on error; the error
 * ("line N: what") is printed to stderr as "[chat-template] ...".
 * Caller must free() the result.
 */
char *chat_template_apply(const char *tmpl,
                          const char * const *roles,
                          const char * const *contents,
                          int n_messages,
                          const char *bos_token_str,
                          const char *eos_token_str,
                          int add_generation_prompt);

/* chat_template_apply() with strftime_now() reading `now` (Unix seconds,
 * UTC; 0 = the current local time, as chat_template_apply()). */
char *chat_template_apply_at(const char *tmpl, const char * const *roles,
                             const char * const *contents, int n_messages,
                             const char *bos_token_str, const char *eos_token_str,
                             int add_generation_prompt, long long now);

/* chat_template_apply_at() that also leaves the reason for a NULL in err
 * (the template's own message, e.g. "line 17: 'undefined' has no method
 * 'items'"). */
char *chat_template_apply_err(const char *tmpl, const char * const *roles,
                              const char * const *contents, int n_messages,
                              const char *bos_token_str, const char *eos_token_str,
                              int add_generation_prompt, long long now, char *err,
                              size_t err_size);

/* Maps one string from the request (message text, tool definitions) to the
 * text the template sees, e.g. tokenizer_neutralize_control(). Returns a
 * malloc'd string, or NULL on out-of-memory. */
typedef char *(*chat_template_text_fn)(const char *text, void *ud);

typedef struct {
    /* JSON array of OpenAI-style messages: role, content (a string, null,
     * or a list of {"type": "text", "text": ...} parts), and optionally
     * tool_calls, tool_call_id, name, reasoning_content. Required. A message
     * with tool_calls and no (or null) content gets content "". */
    const char *messages_json;
    const char *tools_json;     /* JSON array of tools, or NULL: `tools` undefined */
    const char *extra_json;     /* JSON object of more variables (e.g.
                                   {"enable_thinking": false}), or NULL; it
                                   cannot replace the variables below */
    const char *bos_token;      /* NULL = "" */
    const char *eos_token;      /* NULL = "" */
    int add_generation_prompt;
    long long now;              /* strftime_now() time, Unix seconds UTC; 0 = current local time */
    chat_template_text_fn sanitize;   /* applied to every JSON string in messages
                                         and tools (keys too), or NULL */
    void *sanitize_ud;
} ChatTemplateInput;

/*
 * Render a chat template over structured messages and tools.
 *
 * If the template raises (raise_exception) and the conversation opens with
 * a system message, it is rendered once more with that message merged into
 * the next one ("system\nuser"), or dropped when it is the only message —
 * the fallback llama.cpp uses for templates without a system role.
 *
 * Returns a malloc'd NUL-terminated string, or NULL on error with the
 * reason ("line N: what", at most 255 bytes, control characters replaced)
 * written to err when err_size > 0. Nothing is printed. Caller must free().
 */
char *chat_template_render(const char *tmpl, const ChatTemplateInput *in,
                           char *err, size_t err_size);

#ifdef __cplusplus
}
#endif

#endif /* TN_CHAT_TEMPLATE_H */
