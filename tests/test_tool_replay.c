/*
 * tests/test_tool_replay.c — exact tool-call replay (api/tool_replay.h,
 * ROADMAP 3.12): a kept turn replaces the assistant message that carries
 * exactly its calls and content, for its owner only; anything else is left
 * to the template.
 */
#include "test_harness.h"
#include "api/tool_replay.h"
#include "api/json_write.h"
#include "tokenizer/chat_template.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const char *RAW = "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n</tool_call>";

static void keep(const char *owner) {
    ToolCall c = { (char *)"abcdefghi", (char *)"get_weather", (char *)"{\"city\":\"Paris\"}" };
    tool_replay_put(owner, RAW, "", &c, 1);
}

static char *history(const char *id, const char *args, const char *content) {
    static char buf[1024];
    snprintf(buf, sizeof(buf),
             "[{\"role\":\"user\",\"content\":\"weather?\"},{\"role\":\"assistant\",\"content\":%s,"
             "\"tool_calls\":[{\"id\":\"%s\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
             "\"arguments\":%s}}]},{\"role\":\"tool\",\"tool_call_id\":\"%s\",\"content\":\"18C\"}]",
             content, id, args, id);
    return buf;
}

static void test_replay(void) {
    tool_replay_clear();
    keep("owner-a");
    int n = 0;
    /* The client sends the arguments back as a string, spaced its own way. */
    char *out = tool_replay_apply(history("abcdefghi", "\"{\\\"city\\\": \\\"Paris\\\"}\"", "null"), "owner-a", &n);
    TEST_ASSERT(out && n == 1, "the matching assistant turn is replayed");
    TEST_ASSERT(out && strstr(out, "\"content\":\"<tool_call>\\n{\\\"name\\\": \\\"get_weather\\\"") &&
                !strstr(out, "\"tool_calls\""), "as the sampled text, without its tool_calls");
    TEST_ASSERT(out && strstr(out, "\"role\":\"tool\""), "the other messages stay");
    free(out);
    out = tool_replay_apply(history("abcdefghi", "{\"city\":\"Paris\"}", "\"\""), "owner-a", &n);
    TEST_ASSERT(out && n == 1, "arguments as an object and content \"\" match too");
    free(out);
    struct { const char *id, *args, *content, *owner, *why; } miss[] = {
        { "zzzzzzzzz", "{\"city\":\"Paris\"}", "null", "owner-a", "another call id" },
        { "abcdefghi", "{\"city\":\"Lyon\"}", "null", "owner-a", "other arguments" },
        { "abcdefghi", "{\"city\":\"Paris\"}", "\"I will check.\"", "owner-a", "other content" },
        { "abcdefghi", "{\"city\":\"Paris\"}", "null", "owner-b", "another owner" },
    };
    for (size_t i = 0; i < sizeof(miss) / sizeof(miss[0]); i++) {
        out = tool_replay_apply(history(miss[i].id, miss[i].args, miss[i].content), miss[i].owner, &n);
        TEST_ASSERT(!out && n == 0, miss[i].why);
        free(out);
    }
    tool_replay_clear();
    out = tool_replay_apply(history("abcdefghi", "{\"city\":\"Paris\"}", "null"), "owner-a", &n);
    TEST_ASSERT(!out, "nothing after clear");
}

/* The template, not the replay, renders a turn that reasoned first. */
static void test_reasoning_not_kept(void) {
    tool_replay_clear();
    ToolCall c = { (char *)"abcdefghi", (char *)"get_weather", (char *)"{\"city\":\"Paris\"}" };
    char raw[256];
    snprintf(raw, sizeof(raw), "<think>\nThe user wants Paris.\n</think>\n\n%s", RAW);
    tool_replay_put("owner-a", raw, "", &c, 1);
    int n = 0;
    char *out = tool_replay_apply(history("abcdefghi", "{\"city\":\"Paris\"}", "null"), "owner-a", &n);
    TEST_ASSERT(!out && n == 0, "a turn with a <think> block is not replayed");
    free(out);
    tool_replay_clear();
}

/* The family's template renders a turn's parsed calls back as the text the
 * model wrote: the reply is parsed, its calls go back as the assistant
 * message's tool_calls (arguments as JSON objects, as tool_messages_json()
 * hands them to the template), and the rendered prompt must hold the
 * sampled calls byte for byte. Each case: a template, its format, the
 * sampled text, and the tools that type it. */
static char *slurp(const char *path) {
    FILE *f = fopen(path, "rb");
    if (!f) return NULL;
    char *b = NULL;
    long n = fseek(f, 0, SEEK_END) == 0 ? ftell(f) : -1;
    if (n >= 0 && fseek(f, 0, SEEK_SET) == 0 && (b = malloc((size_t)n + 1)) &&
        fread(b, 1, (size_t)n, f) != (size_t)n) {
        free(b);
        b = NULL;
    }
    if (b) b[n] = '\0';
    fclose(f);
    return b;
}

static char *render_calls(const char *tmpl, const ToolStream *ts, const char *tools) {
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "[{\"role\":\"user\",\"content\":\"weather?\"},{\"role\":\"assistant\",\"content\":"
                "\"\","
                "\"tool_calls\":[");
    for (int i = 0; i < ts->n_calls; i++) {
        jb_raw(&jb, i ? ",{\"id\":" : "{\"id\":");
        jb_str(&jb, ts->calls[i].id);
        jb_raw(&jb, ",\"type\":\"function\",\"function\":{\"name\":");
        jb_str(&jb, ts->calls[i].name);
        jb_raw(&jb, ",\"arguments\":");
        jb_raw(&jb, ts->calls[i].arguments);
        jb_raw(&jb, "}}");
    }
    jb_raw(&jb, "]},{\"role\":\"tool\",\"tool_call_id\":\"x\",\"content\":\"18C\"}]");
    char *msgs = jb_finish(&jb);
    ChatTemplateInput in;
    memset(&in, 0, sizeof(in));
    in.messages_json = msgs;
    in.tools_json = tools;
    in.add_generation_prompt = 1;
    char err[256];
    char *out = msgs ? chat_template_render(tmpl, &in, err, sizeof(err)) : NULL;
    if (!out) printf("    render: %s\n", msgs ? err : "out of memory");
    free(msgs);
    return out;
}

static void test_template_round_trip(void) {
    static const char *TYPED =
        "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{"
        "\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"},\"days\":{\"type\":"
        "\"integer\"},\"opts\":{\"type\":\"object\"}},\"required\":[\"city\"]}}}]";
    static const struct { const char *tmpl; ToolFormat f; const char *raw; } c[] = {
        { "tests/assets/chat_templates/Qwen-Qwen3-0.6B.jinja", TOOL_FMT_HERMES,
          "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\"}}\n"
          "</tool_call>" },
        /* Qwen3.5 writes a second call on its own line; Qwen4 back to back. */
        { "tests/assets/chat_templates/Qwen3.5-4B.jinja", TOOL_FMT_QWEN_XML,
          "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
          "<parameter=days>\n3\n</parameter>\n<parameter=opts>\n{\"metric\": true}\n</parameter>\n"
          "</function>\n</tool_call>\n<tool_call>\n<function=get_weather>\n<parameter=city>\n"
          "Lyon\n</parameter>\n</function>\n</tool_call>" },
        { "tests/assets/chat_templates/Qwen3-Coder.jinja", TOOL_FMT_QWEN_XML,
          "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
          "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call>" },
        { "tests/assets/tool_templates/Qwen4-35B-A3B.jinja", TOOL_FMT_QWEN_XML,
          "<tool_call>\n<function=get_weather>\n<parameter=city>\nParis\n</parameter>\n"
          "<parameter=days>\n3\n</parameter>\n</function>\n</tool_call><tool_call>\n"
          "<function=get_weather>\n<parameter=city>\n123\n</parameter>\n</function>\n"
          "</tool_call>" },
        /* Harmony: the template writes the recipient in the role header,
         * which the parser takes as the model's own channel-header form. */
        { "tests/assets/chat_templates/openai-gpt-oss-120b.jinja", TOOL_FMT_HARMONY,
          "<|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>"
          "{\"city\": \"Paris\", \"days\": 3}" },
        { "tests/assets/chat_templates/deepseek-ai-DeepSeek-V3.1.jinja", TOOL_FMT_DEEPSEEK,
          "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>"
          "{\"city\": \"Paris\", \"days\": 3}<｜tool▁call▁end｜><｜tool▁calls▁end｜>" },
        { "tests/assets/chat_templates/Kimi-K2-Instruct.jinja", TOOL_FMT_KIMI,
          "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0"
          "<|tool_call_argument_begin|>{\"city\": \"Paris\", \"days\": 3}<|tool_call_end|>"
          "<|tool_calls_section_end|>" },
        { "tests/assets/chat_templates/GLM-4.6.jinja", TOOL_FMT_GLM,
          "<tool_call>get_weather\n<arg_key>city</arg_key>\n<arg_value>Paris</arg_value>\n"
          "<arg_key>days</arg_key>\n<arg_value>3</arg_value>\n</tool_call>" },
        { "tests/assets/chat_templates/GLM-4.7-Flash.jinja", TOOL_FMT_GLM,
          "<tool_call>get_weather<arg_key>city</arg_key><arg_value>Paris</arg_value>"
          "<arg_key>days</arg_key><arg_value>3</arg_value></tool_call>" },
        { "tests/assets/chat_templates/CohereForAI-c4ai-command-r-plus-tool_use.jinja",
          TOOL_FMT_COMMAND_R,
          "Action:\n```json\n[\n    {\n        \"tool_name\": \"get_weather\",\n        "
          "\"parameters\": {\n            \"city\": \"Paris\",\n            \"days\": 3\n       "
          " }\n"
          "    }\n]```" },
        { "tests/assets/chat_templates/CohereForAI-c4ai-command-r7b-12-2024-tool_use.jinja",
          TOOL_FMT_COMMAND_R7B,
          "<|START_ACTION|>[\n    {\"tool_call_id\": \"0\", \"tool_name\": \"get_weather\", "
          "\"parameters\": {\"city\": \"Paris\", \"days\": 3}}\n]<|END_ACTION|>" },
        { "tests/assets/tool_templates/LFM2-1.2B.jinja", TOOL_FMT_LFM2,
          "<|tool_call_start|>[get_weather(city='Paris', days=3, opts={\"metric\": true})]"
          "<|tool_call_end|>" },
        { "tests/assets/chat_templates/LFM2.5-8B-A1B.jinja", TOOL_FMT_LFM2,
          "<|tool_call_start|>[get_weather(city='Paris', days=3)]<|tool_call_end|>" },
        /* Llama 4's template writes every value as a quoted string. */
        { "tests/assets/tool_templates/Llama-4-Scout-17B-16E-Instruct.jinja", TOOL_FMT_LLAMA4,
          "[get_weather(city=\"Paris\"), get_weather(city=\"Lyon\")]" },
        { "tests/assets/chat_templates/MiniMax-M2.jinja", TOOL_FMT_MINIMAX,
          "<minimax:tool_call>\n<invoke name=\"get_weather\">\n<parameter name=\"city\">Paris"
          "</parameter>\n<parameter name=\"days\">3</parameter>\n</invoke>\n</minimax:tool_call>" },
        { "tests/assets/chat_templates/GigaChat3-10B-A1.8B.jinja", TOOL_FMT_GIGACHAT,
          "<|message_sep|>\n\nfunction call<|role_sep|>\n{\"name\": \"get_weather\", "
          "\"arguments\": "
          "{\"city\": \"Paris\", \"days\": 3}}" },
        { "tests/assets/chat_templates/GigaChat3.1-10B-A1.8B.jinja", TOOL_FMT_GIGACHAT31,
          "<|function_call|>{\"name\": \"get_weather\", \"arguments\": {\"city\": \"Paris\", "
          "\"days\": 3}}" },
        /* DSML: a string as written (string="true"), the rest as tojson. */
        { "tests/assets/chat_templates/deepseek-ai-DeepSeek-V3.2.jinja", TOOL_FMT_DSML,
          "\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter "
          "name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" "
          "string=\"false\">3</｜DSML｜parameter>\n<｜DSML｜parameter name=\"opts\" string=\"false\">"
          "{\"metric\": true}</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜function_calls>" },
        { "tests/assets/chat_templates/deepseek-ai-DeepSeek-V4.jinja", TOOL_FMT_DSML4,
          "\n\n<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter "
          "name=\"city\" string=\"true\">Paris</｜DSML｜parameter>\n<｜DSML｜parameter name=\"days\" "
          "string=\"false\">3</｜DSML｜parameter>\n</｜DSML｜invoke>\n<｜DSML｜invoke "
          "name=\"get_weather\">\n<｜DSML｜parameter name=\"city\" string=\"true\">Lyon"
          "</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>" },
    };
    for (size_t i = 0; i < sizeof(c) / sizeof(c[0]); i++) {
        char *tmpl = slurp(c[i].tmpl);
        TEST_ASSERT(tmpl && tool_format_detect(tmpl, NULL) == c[i].f, c[i].tmpl);
        ToolStream ts;
        tool_stream_init(&ts, c[i].f, 3);
        (void)tool_stream_set_tools(&ts, TYPED);
        tool_stream_feed(&ts, c[i].raw, strlen(c[i].raw));
        tool_stream_finish(&ts);
        char *out = tmpl && ts.n_calls > 0 ? render_calls(tmpl, &ts, TYPED) : NULL;
        TEST_ASSERT(out && strstr(out, c[i].raw), "the template writes the parsed calls "
                                                  "back as sampled");
        if (out && !strstr(out, c[i].raw)) printf("    %s: rendered\n%s\n", c[i].tmpl, out);
        free(out);
        tool_stream_free(&ts);
        free(tmpl);
    }
}

static void test_bounded(void) {
    tool_replay_clear();
    keep("");
    char id[16];
    for (int i = 0; i < TOOL_REPLAY_MAX; i++) {
        snprintf(id, sizeof(id), "id%07d", i);
        ToolCall c = { id, (char *)"f", (char *)"{}" };
        tool_replay_put("", "x", "", &c, 1);
    }
    int n = 0;
    char *out = tool_replay_apply(history("abcdefghi", "{\"city\":\"Paris\"}", "null"), "", &n);
    TEST_ASSERT(!out, "the oldest turn is dropped past TOOL_REPLAY_MAX");
    free(out);
    tool_replay_clear();
}

/* Granite 3.3's and Phi-4-mini's templates write an assistant message's
 * content only, never its tool_calls: the call reaches the next prompt only
 * as the replayed text, which the template renders as written. */
static void check_content_only_replay(ToolFormat f, const char *raw, const char *tmpl_path,
                                      const char *turn, const char *label) {
    tool_replay_clear();
    ToolStream ts;
    tool_stream_init(&ts, f, 3);
    tool_stream_feed(&ts, raw, strlen(raw));
    tool_stream_finish(&ts);
    TEST_ASSERT(ts.n_calls == 1, label);
    tool_replay_put("", raw, "", ts.calls, ts.n_calls);
    char msgs[1024];
    snprintf(msgs, sizeof(msgs),
             "[{\"role\":\"user\",\"content\":\"weather?\"},{\"role\":\"assistant\","
             "\"content\":null,\"tool_calls\":[{\"id\":\"%s\",\"type\":\"function\","
             "\"function\":{\"name\":\"get_weather\",\"arguments\":%s}}]},{\"role\":\"tool\","
             "\"tool_call_id\":\"x\",\"content\":\"18C\"}]",
             ts.n_calls ? ts.calls[0].id : "", ts.n_calls ? ts.calls[0].arguments : "{}");
    int n = 0;
    char *replayed = tool_replay_apply(msgs, "", &n);
    char *tmpl = slurp(tmpl_path);
    ChatTemplateInput in;
    memset(&in, 0, sizeof(in));
    in.messages_json = replayed;
    in.add_generation_prompt = 1;
    char err[256];
    char *out = replayed && tmpl ? chat_template_render(tmpl, &in, err, sizeof(err)) : NULL;
    TEST_ASSERT(n == 1 && out && strstr(out, turn) && strstr(out, raw), label);
    free(out);
    free(tmpl);
    free(replayed);
    tool_stream_free(&ts);
    tool_replay_clear();
}

static void test_content_only_replay(void) {
    check_content_only_replay(TOOL_FMT_GRANITE,
                              "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": "
                              "{\"city\": \"Paris\"}}]",
                              "tests/assets/chat_templates/"
                              "ibm-granite-granite-3.3-2B-Instruct.jinja",
                              "<|start_of_role|>assistant<|end_of_role|>",
                              "granite: the replayed call renders as sampled");
    check_content_only_replay(TOOL_FMT_PHI4,
                              "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": "
                              "{\"city\": \"Paris\"}}]<|/tool_call|>",
                              "tests/assets/tool_templates/Phi-4-mini-instruct.jinja",
                              "<|assistant|><|tool_call|>", "phi4: the replayed call renders as "
                              "sampled");
}

/* Phi-4-mini's template shows the tools only from the system message's
 * "tools" text: tool_messages_json() puts them there, and the prompt holds
 * them in its card's form. */
static void test_phi4_system_tools(void) {
    static const char *TOOLS = "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\","
                               "\"parameters\":{\"type\":\"object\"}}}]";
    char err[256];
    char *msgs = tool_messages_json("[{\"role\":\"user\",\"content\":\"weather?\"}]", "Be brief.",
                                    TOOLS, err, sizeof(err));
    char *tmpl = slurp("tests/assets/tool_templates/Phi-4-mini-instruct.jinja");
    ChatTemplateInput in;
    memset(&in, 0, sizeof(in));
    in.messages_json = msgs;
    in.tools_json = TOOLS;
    in.add_generation_prompt = 1;
    char *out = msgs && tmpl ? chat_template_render(tmpl, &in, err, sizeof(err)) : NULL;
    TEST_ASSERT(out && strcmp(out, "<|system|>Be brief.<|tool|>[{\"name\": \"get_weather\", "
                                   "\"parameters\": {\"type\": \"object\"}}]<|/tool|><|end|>"
                                   "<|user|>weather?<|end|><|assistant|>") == 0,
                "phi4: the tools render in the system turn");
    if (out && !strstr(out, "<|tool|>")) printf("    got %s\n", out);
    free(out);
    free(tmpl);
    free(msgs);
}

int main(void) {
    printf("=== tool-call replay ===\n");
    RUN_TEST(test_replay);
    RUN_TEST(test_reasoning_not_kept);
    RUN_TEST(test_bounded);
    RUN_TEST(test_template_round_trip);
    RUN_TEST(test_content_only_replay);
    RUN_TEST(test_phi4_system_tools);
    TEST_SUMMARY();
}
