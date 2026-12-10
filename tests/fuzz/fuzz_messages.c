/*
 * tests/fuzz/fuzz_messages.c — a request's messages and tools through the
 * request side of tool calling and a fixed chat template (row 1-21).
 *
 * The input's first byte picks one of the real templates of the tool-call
 * families (row 3-91, read from tests/assets); the rest is a
 * /v1/chat/completions body. It goes the way http_server.c's
 * chat_job_tools() and chat_job_tool_grammar() take it, then
 * gen_session.c's render_structured(): chat_request_parse(),
 * tools_normalize(), tool_messages_json(), tool_format_detect() on the
 * template, tool_grammar() and its compile for tool_choice required,
 * then chat_template_render() over the messages, tools and
 * chat_template_kwargs.
 */
#include "api/chat_request.h"
#include "api/grammar_ref.h"
#include "api/tool_calls.h"
#include "sampling/gbnf.h"
#include "tokenizer/chat_template.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_NAME "messages"

/* Templates are read once from tests/assets (the harness runs from the
 * repository root, as make test and make fuzz-run do). */
static const char *const TEMPLATE_FILES[] = {
    "tests/assets/chat_templates/NousResearch-Hermes-3-Llama-3.1-8B-tool_use.jinja",
    "tests/assets/chat_templates/Qwen3-Coder.jinja",
    "tests/assets/chat_templates/openai-gpt-oss-120b.jinja",
    "tests/assets/chat_templates/deepseek-ai-DeepSeek-V3.1.jinja",
    "tests/assets/chat_templates/Kimi-K2-Instruct.jinja",
    "tests/assets/chat_templates/GLM-4.6.jinja",
    "tests/assets/chat_templates/meta-llama-Llama-3.1-8B-Instruct.jinja",
    "tests/assets/chat_templates/Mistral-Small-3.2-24B-Instruct-2506.jinja",
    "tests/assets/chat_templates/google-gemma-4-31B-it.jinja",
    "tests/assets/chat_templates/Qwen-Qwen3-0.6B.jinja",
    "tests/assets/chat_templates/CohereForAI-c4ai-command-r7b-12-2024-tool_use.jinja",
    "tests/assets/chat_templates/ibm-granite-granite-3.3-2B-Instruct.jinja",
    "tests/assets/chat_templates/LFM2-8B-A1B.jinja",
    "tests/assets/chat_templates/MiniMax-M2.jinja",
    "tests/assets/chat_templates/GigaChat3.1-10B-A1.8B.jinja",
    "tests/assets/chat_templates/deepseek-ai-DeepSeek-V3.2.jinja",
    "tests/assets/tool_templates/Phi-4-mini-instruct.jinja",
    "tests/assets/tool_templates/Llama-4-Scout-17B-16E-Instruct.jinja",
};
#define N_TEMPLATES ((int)(sizeof(TEMPLATE_FILES) / sizeof(TEMPLATE_FILES[0])))

static char *read_text(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    char *s = n >= 0 ? (char *)malloc((size_t)n + 1) : NULL;
    if (s && fread(s, 1, (size_t)n, f) != (size_t)n) { free(s); s = NULL; }
    if (s) s[n] = '\0';
    fclose(f);
    return s;
}

static const char *template_at(int i) {
    static char *texts[N_TEMPLATES];
    static int loaded;
    if (!loaded) {
        for (int k = 0; k < N_TEMPLATES; k++) {
            texts[k] = read_text(TEMPLATE_FILES[k]);
            if (!texts[k]) {
                fprintf(stderr, "fuzz messages: cannot read %s (run from the repository root)\n",
                        TEMPLATE_FILES[k]);
                abort();
            }
        }
        loaded = 1;
    }
    return texts[i];
}

/* The tool_choice required grammar, compiled as chat_job_tool_grammar()
 * does. */
static void tool_choice_grammar(const ChatRequest *req, const char *tools, const char *tmpl) {
    if (req->tool_choice != TOOL_CHOICE_REQUIRED && req->tool_choice != TOOL_CHOICE_NAMED) return;
    const char *only = req->tool_choice == TOOL_CHOICE_NAMED ? req->tool_choice_name : NULL;
    if (only && !tools_have(tools, only)) return;
    int think = strstr(tmpl, "<think>") || strstr(tmpl, "<|channel>thought");
    char err[256];
    char *text = tool_grammar(tool_format_detect(tmpl, NULL), tools, only,
                              req->parallel_tool_calls && !only, think, err, sizeof(err));
    if (!text) return;
    grammar_ref_release(grammar_ref_from_gbnf(text, err, sizeof(err)));
}

/* The structured render gen_session.c's render_structured() runs. */
static void render(const char *tmpl, const char *messages, const char *tools, const char *kwargs) {
    ChatTemplateInput in;
    memset(&in, 0, sizeof(in));
    in.messages_json = messages;
    in.tools_json = tools;
    in.extra_json = kwargs;
    in.bos_token = "<s>";
    in.eos_token = "</s>";
    in.add_generation_prompt = 1;
    in.now = 1785067200LL;
    char err[256];
    free(chat_template_render(tmpl, &in, err, sizeof(err)));
}

/* The request side of a parsed body, as chat_job_tools() runs it. */
static void tool_request(const ChatRequest *req, const char *tmpl) {
    char err[256];
    char *tools = NULL;
    if (req->tools_json) {
        tools = tools_normalize(req->tools_json, req->tools_legacy, err, sizeof(err));
        if (!tools) return;
    }
    /* Phi-4-mini's template reads the tools from the system message, as
     * chat_job_tools() gives them. */
    const int phi4 = tools && tool_format_detect(tmpl, NULL) == TOOL_FMT_PHI4;
    const char *system_tools = phi4 ? tools : NULL;
    char *messages = tool_messages_json(req->messages_json ? req->messages_json : "[]", NULL,
                                        system_tools, err, sizeof(err));
    if (messages) {
        if (tools) tool_choice_grammar(req, tools, tmpl);
        render(tmpl, messages, tools, req->template_kwargs);
    }
    free(messages);
    free(tools);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 1) return 0;
    gbnf_memory_limit_set((size_t)1024 << 20);
    const char *tmpl = template_at(data[0] % N_TEMPLATES);
    char *body = (char *)malloc(size);
    if (!body) return 0;
    memcpy(body, data + 1, size - 1);
    body[size - 1] = '\0';
    ChatRequest req;
    chat_request_init(&req);
    if (chat_request_parse(body, &req) == TN_OK) tool_request(&req, tmpl);
    chat_request_free(&req);
    free(body);
    return 0;
}

#include "fuzz_main.h"
