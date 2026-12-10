/*
 * tests/fuzz/fuzz_template.c — the Jinja chat template engine on template
 * text from a request ("chat_template", row 1-21).
 *
 * A request may carry its own template (allow_request_template is on by
 * default), so the template text is untrusted. The input is that text; it
 * is rendered by both entry points a generation uses
 * (transformer/gen_session.c): chat_template_apply_at() over a plain
 * conversation, and chat_template_render() over structured messages with
 * tools and extra variables, with the request's strings neutralised by a
 * callback as gen_session.c's is. The engine's limits (TN_JINJA_MAX_*)
 * must stop every render: a hang or a large allocation is a finding.
 */
#include "tokenizer/chat_template.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_NAME "template"

/* What gen_session.c's neutralize_cb does without a tokenizer: a copy. */
static char *copy_text(const char *text, void *ud) {
    (void)ud;
    size_t n = strlen(text);
    char *out = (char *)malloc(n + 1);
    if (out) memcpy(out, text, n + 1);
    return out;
}

static const char *const MESSAGES =
    "[{\"role\":\"system\",\"content\":\"You are helpful.\"},"
    "{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"What is the weather?\"}]},"
    "{\"role\":\"assistant\",\"content\":\"\",\"reasoning_content\":\"Look it up.\","
    "\"tool_calls\":[{\"id\":\"call00001\",\"type\":\"function\","
    "\"function\":{\"name\":\"get_weather\",\"arguments\":{\"location\":\"Paris\"}}}]},"
    "{\"role\":\"tool\",\"tool_call_id\":\"call00001\",\"name\":\"get_weather\","
    "\"content\":\"{\\\"temperature\\\": 21}\"},"
    "{\"role\":\"user\",\"content\":\"Thanks!\"}]";
static const char *const TOOLS =
    "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Weather\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"location\":{\"type\":\"string\"}},"
    "\"required\":[\"location\"]}}}]";

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    char *tmpl = (char *)malloc(size + 1);
    if (!tmpl) return 0;
    memcpy(tmpl, data, size);
    tmpl[size] = '\0';

    static const char *const roles[] = { "system", "user", "assistant", "user" };
    static const char *const contents[] = { "Be brief.", "Hi", "Hello!", "What is 2+2?" };
    char *out = chat_template_apply_at(tmpl, roles, contents, 4, "<s>", "</s>", 1, 1785067200LL);
    free(out);

    ChatTemplateInput in;
    memset(&in, 0, sizeof(in));
    in.messages_json = MESSAGES;
    in.tools_json = TOOLS;
    in.extra_json = "{\"enable_thinking\":true}";
    in.bos_token = "<s>";
    in.eos_token = "</s>";
    in.add_generation_prompt = 1;
    in.now = 1785067200LL;
    in.sanitize = copy_text;
    char err[256];
    out = chat_template_render(tmpl, &in, err, sizeof(err));
    free(out);
    free(tmpl);
    return 0;
}

#include "fuzz_main.h"
