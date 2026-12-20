/*
 * test_tool_calls.c — tool-call formats (api/tool_calls.h): the reply
 * splitter for each family (whole, streamed byte by byte, malformed), tool
 * normalisation, history arguments, and the tool_choice grammars against
 * the text each family writes.
 */
#include "api/tool_calls.h"
#include "api/grammar_ref.h"
#include "api/json_value.h"
#include "sampling/gbnf.h"
#include "sampling/gbnf_lazy.h"
#include "sampling/sampling.h"
#include "transformer/gen_session.h"
#include "test_harness.h"

#include <xtc.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { const char *name, *args; } Want;

/* check_split()'s ToolStream.bare_calls (Qwen3-Coder's template). */
static int stream_bare_calls;

/* Feeds text whole (step 0) or `step` bytes at a time; returns the
 * content seen and checks the calls. tools: tool_stream_set_tools(). */
static void check_split(ToolFormat f, const char *tools, const char *text, size_t step,
                        const char *want_content, const Want *want, int n_want, const char *label) {
    ToolStream ts;
    tool_stream_init(&ts, f, 7);
    ts.bare_calls = stream_bare_calls;
    TEST_ASSERT(tool_stream_set_tools(&ts, tools) == 0, label);
    size_t n = strlen(text);
    char content[4096] = "";
    size_t clen = 0;
    for (size_t i = 0; i < n;) {
        size_t k = step ? (n - i < step ? n - i : step) : n;
        tool_stream_feed(&ts, text + i, k);
        i += k;
        char *c = tool_stream_take_content(&ts);
        if (c) { size_t l = strlen(c); memcpy(content + clen, c, l + 1); clen += l; free(c); }
    }
    tool_stream_finish(&ts);
    char *c = tool_stream_take_content(&ts);
    if (c) { size_t l = strlen(c); memcpy(content + clen, c, l + 1); clen += l; free(c); }
    int ok = strcmp(content, want_content) == 0 && ts.n_calls == n_want;
    for (int i = 0; ok && i < n_want; i++)
        ok = strcmp(ts.calls[i].name, want[i].name) == 0 && strcmp(ts.calls[i].arguments, want[i].args) == 0 &&
             (f == TOOL_FMT_KIMI ? ts.calls[i].id[0] != '\0' : strlen(ts.calls[i].id) == 9);
    TEST_ASSERT(ok, label);
    if (!ok) {
        printf("    [%s step %zu] content '%s' (want '%s'), %d calls (want %d)\n", label, step, content,
               want_content, ts.n_calls, n_want);
        for (int i = 0; i < ts.n_calls; i++) printf("      %s %s\n", ts.calls[i].name, ts.calls[i].arguments);
    }
    tool_stream_free(&ts);
}

static void check_tools_steps(ToolFormat f, const char *tools, const char *text,
                              const char *want_content, const Want *want, int n_want,
                              const char *label) {
    static const size_t steps[] = { 0, 1, 2, 3, 7 };
    for (size_t i = 0; i < sizeof(steps) / sizeof(steps[0]); i++)
        check_split(f, tools, text, steps[i], want_content, want, n_want, label);
}

static void check_all_steps(ToolFormat f, const char *text, const char *want_content,
                            const Want *want, int n_want, const char *label) {
    check_tools_steps(f, NULL, text, want_content, want, n_want, label);
}

static const Want W1[] = { { "get_weather", "{\"location\":\"Paris\",\"unit\":\"celsius\"}" } };
static const Want W2[] = { { "get_weather", "{\"location\":\"Paris\"}" }, { "get_time", "{\"tz\":\"CET\"}" } };

static void test_hermes(void) {
    check_all_steps(TOOL_FMT_HERMES,
                    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\", \"unit\": \"celsius\"}}\n</tool_call>",
                    "", W1, 1, "hermes: one call");
    check_all_steps(TOOL_FMT_HERMES,
                    "Let me check.\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}}\n</tool_call>\n"
                    "<tool_call>\n{\"name\": \"get_time\", \"arguments\": \"{\\\"tz\\\": \\\"CET\\\"}\"}\n</tool_call>",
                    "Let me check.\n\n", W2, 2, "hermes: content, two calls, string arguments");
    check_all_steps(TOOL_FMT_HERMES, "The answer is 4 < 5 and <tool is a word.",
                    "The answer is 4 < 5 and <tool is a word.", NULL, 0, "hermes: plain text with '<'");
    check_all_steps(TOOL_FMT_HERMES, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {broken}}\n</tool_call>",
                    "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {broken}}\n</tool_call>", NULL, 0,
                    "hermes: malformed call comes back as content");
    check_all_steps(TOOL_FMT_HERMES, "<tool_call>\n{\"name\": \"get_weather\", \"argu",
                    "<tool_call>\n{\"name\": \"get_weather\", \"argu", NULL, 0, "hermes: cut-off call is content");
}

static void test_llama3(void) {
    check_all_steps(TOOL_FMT_LLAMA3,
                    "{\"name\": \"get_weather\", \"parameters\": {\"location\": \"Paris\", \"unit\": \"celsius\"}}",
                    "", W1, 1, "llama3: JSON call");
    check_all_steps(TOOL_FMT_LLAMA3,
                    "{\"type\": \"function\", \"name\": \"get_weather\", \"parameters\": {\"location\": \"Paris\", \"unit\": \"celsius\"}}",
                    "", W1, 1, "llama3: JSON call with type");
    check_all_steps(TOOL_FMT_LLAMA3,
                    "<|python_tag|>{\"name\": \"get_weather\", \"parameters\": {\"location\": \"Paris\", \"unit\": \"celsius\"}}",
                    "", W1, 1, "llama3: python_tag + JSON");
    static const Want WB[] = { { "brave_search", "{\"query\":\"weather in Paris\",\"n\":3}" } };
    check_all_steps(TOOL_FMT_LLAMA3, "<|python_tag|>brave_search.call(query=\"weather in Paris\", n=3)", "", WB, 1,
                    "llama3: built-in tool call");
    check_all_steps(TOOL_FMT_LLAMA3,
                    "<|python_tag|>{\"type\": \"function\", \"function\": \"get_weather\", \"parameters\": "
                    "{\"location\": \"Paris\", \"unit\": \"celsius\"}}",
                    "", W1, 1, "llama3: the name as \"function\" (Llama 3.2 1B)");
    check_all_steps(TOOL_FMT_LLAMA3, "It is sunny in Paris.", "It is sunny in Paris.", NULL, 0, "llama3: plain answer");
    check_all_steps(TOOL_FMT_LLAMA3, "{\"weather\": \"sunny\"}", "{\"weather\": \"sunny\"}", NULL, 0,
                    "llama3: JSON that is not a call is content");
    check_all_steps(TOOL_FMT_LLAMA3, "{\"name\": \"get_weather\", \"parameters\": {", "{\"name\": \"get_weather\", \"parameters\": {",
                    NULL, 0, "llama3: malformed");
}

static void test_mistral(void) {
    check_all_steps(TOOL_FMT_MISTRAL,
                    "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}, \"id\": \"abcdef123\"}, "
                    "{\"name\": \"get_time\", \"arguments\": {\"tz\": \"CET\"}, \"id\": \"abcdef124\"}]",
                    "", W2, 2, "mistral: array of calls");
    check_all_steps(TOOL_FMT_MISTRAL, "Sure. [TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\", \"unit\": \"celsius\"}}]",
                    "Sure. ", W1, 1, "mistral: content before");
    check_all_steps(TOOL_FMT_MISTRAL, "[TOOL_CALLS][{\"nam", "[TOOL_CALLS][{\"nam", NULL, 0, "mistral: cut off");
    check_all_steps(TOOL_FMT_MISTRAL_ARGS,
                    "[TOOL_CALLS]get_weather[ARGS]{\"location\": \"Paris\"}[TOOL_CALLS]get_time[CALL_ID]123456789[ARGS]{\"tz\": \"CET\"}",
                    "", W2, 2, "mistral [ARGS]: two calls, one with an id");
    ToolStream ts;
    tool_stream_init(&ts, TOOL_FMT_MISTRAL_ARGS, 1);
    const char *t = "[TOOL_CALLS]get_time[CALL_ID]123456789[ARGS]{\"tz\": \"CET\"}";
    tool_stream_feed(&ts, t, strlen(t));
    tool_stream_finish(&ts);
    TEST_ASSERT(ts.n_calls == 1 && strcmp(ts.calls[0].id, "123456789") == 0, "mistral [CALL_ID] kept as the id");
    tool_stream_free(&ts);
}

/* Gemma 4 writes call:N{key:value} with bare keys and <|"|> strings. */
static void test_gemma4(void) {
    static const Want G[] = { { "get_weather", "{\"location\":\"Paris\",\"days\":[1,2.5],"
                                               "\"opts\":{\"metric\":true,\"x\":null}}" },
                              { "get_time", "{\"tz\":\"CET, \\\"summer\\\"\"}" } };
    check_all_steps(TOOL_FMT_GEMMA4,
                    "Checking.<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>,days:[1,2.5],"
                    "opts:{metric:true,x:null}}<tool_call|><|tool_call>call:get_time"
                    "{tz:<|\"|>CET, \"summer\"<|\"|>}<tool_call|>",
                    "Checking.", G, 2, "gemma4: content, then two calls");
    check_all_steps(TOOL_FMT_GEMMA4, "<|tool_call>call:f{a:<|\"|>x}<tool_call|>",
                    "<|tool_call>call:f{a:<|\"|>x}<tool_call|>", NULL, 0,
                    "gemma4: an unterminated string is content");
    check_all_steps(TOOL_FMT_GEMMA4, "<|tool_call>call:f{a:maybe}<tool_call|>",
                    "<|tool_call>call:f{a:maybe}<tool_call|>", NULL, 0,
                    "gemma4: a bare word is not a value");
}

/* Parameter schemas for the Qwen XML value types: count is an integer, flag
 * a boolean, opts an object, ids an array, either a union whose first type
 * is integer, label a string, and note has no type. */
static const char *QX_TOOLS =
    "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":{\"type\":\"obje"
    "ct\","
    "\"properties\":{\"location\":{\"type\":\"string\"},\"unit\":{\"type\":\"string\","
    "\"enum\":[\"celsius\",\"fahrenheit\"]}},\"required\":[\"location\"]}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"count\":{\"type\":\"integer\"},\"flag\":{\"type\":\"boolean\"},"
    "\"opts\":{\"type\":\"object\"},\"ids\":{\"type\":\"array\",\"items\":{\"type\":\"integer\"}},"
    "\"either\":{\"type\":[\"integer\",\"boolean\"]},\"any\":{\"anyOf\":[{\"type\":\"null\"},"
    "{\"type\":\"number\"}]},\"label\":{\"type\":\"string\"},\"note\":{}},"
    "\"required\":[\"count\",\"label\"]}}}]";

/* Qwen3.5/3.6, Qwen3-Coder and Qwen4 write <function=N> and <parameter=K>
 * inside <tool_call>, a newline around each value. Values are typed by the
 * tool's schema (SGLang's qwen4_detector.py _decode_value(), the first type
 * that fits), else text. */
static void test_qwen_xml(void) {
    static const Want Q2[] = { { "get_weather", "{\"location\":\"Paris\",\"unit\":\"celsius\"}" },
                               { "get_time", "{\"tz\":\"CET\"}" } };
    check_tools_steps(TOOL_FMT_QWEN_XML, QX_TOOLS,
                      "I will check.\n\n<tool_call>\n<function=get_weather>\n<parameter=location>\n"
                      "Paris\n"
                      "</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n"
                      "</tool_call>\n"
                      "<tool_call>\n<function=get_time>\n<parameter=tz>\nCET\n</parameter>\n"
                      "</function>\n"
                      "</tool_call>",
                      "I will check.\n\n\n", Q2, 2, "qwen-xml: content, then two calls");
    /* Typed by the schema: an integer (also from 3.0), a boolean, JSON object
     * and array; a type list tries integer, then boolean ("true" is true,
     * where the detector keeps the text: it tries only the first type); a
     * string keeps "123" and the text around it; an untyped value is text. */
    static const Want T[] = { { "f", "{\"count\":3,\"flag\":false,\"opts\":{\"a\":[1]},"
                                     "\"ids\":[1,2],"
                                     "\"either\":true,\"any\":2.5,\"label\":\" 123\\n x\","
                                     "\"note\":\"42\"}" } };
    check_tools_steps(TOOL_FMT_QWEN_XML, QX_TOOLS,
                      "<tool_call>\n<function=f>\n<parameter=count>\n3.0\n</parameter>\n"
                      "<parameter=flag>\nfalse\n</parameter>\n<parameter=opts>\n{\"a\": "
                      "[1]}\n</parameter>\n"
                      "<parameter=ids>\n[1, 2]\n</parameter>\n<parameter=either>\ntrue\n"
                      "</parameter>\n"
                      "<parameter=any>\n2.5\n</parameter>\n<parameter=label>\n 123\n x\n"
                      "</parameter>\n"
                      "<parameter=note>\n42\n</parameter>\n</function>\n</tool_call>",
                      "", T, 1, "qwen-xml: values typed by the schema");
    /* An integer "abc" stays the text (the tool can refuse it): the call
     * still parses. Without tools every value is text. */
    static const Want R[] = { { "f", "{\"count\":\"abc\",\"flag\":\"maybe\",\"label\":\"x\"}" } };
    check_tools_steps(TOOL_FMT_QWEN_XML, QX_TOOLS,
                      "<tool_call>\n<function=f>\n<parameter=count>\nabc\n</parameter>\n"
                      "<parameter=flag>\nmaybe\n</parameter>\n<parameter=label>\nx\n</parameter>\n"
                      "</function>\n</tool_call>", "", R, 1,
                      "qwen-xml: a value not of its type stays text");
    static const Want U[] = { { "f", "{\"count\":\"3\"}" } };
    check_all_steps(TOOL_FMT_QWEN_XML,
                    "<tool_call>\n<function=f>\n<parameter=count>\n3\n</parameter>\n</function>\n"
                    "</tool_call>",
                    "", U, 1, "qwen-xml: without tools a value is text");
    /* Malformed: no </function>, a parameter left open, no function name. */
    const char *bad[] = {
        "<tool_call>\n<function=f>\n<parameter=count>\n3\n</parameter>\n</tool_call>",
        "<tool_call>\n<function=f>\n<parameter=count>\n3\n</function>\n</tool_call>",
        "<tool_call>\n<function=>\n</function>\n</tool_call>",
        "<tool_call>\n{\"name\": \"f\", \"arguments\": {}}\n</tool_call>",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++)
        check_tools_steps(TOOL_FMT_QWEN_XML, QX_TOOLS, bad[i], bad[i], NULL, 0,
                          "qwen-xml: a malformed call stays content");
    check_all_steps(TOOL_FMT_QWEN_XML, "Use <function=x> in C++ <tool",
                    "Use <function=x> in C++ <tool",
                    NULL, 0, "qwen-xml: plain text with the markers' prefixes");
    /* Qwen3-Coder sometimes writes some text and then a call without
     * <tool_call> (the reply a user saw on thor): the full <function=N> of an
     * offered tool starts a call, and a </tool_call> after it goes with it.
     * "<function" alone and an unoffered name stay content, and so does all
     * of it without bare_calls (a template that thinks: Qwen3.5, Qwen4). */
    static const char QB_TOOLS[] =
        "[{\"type\":\"function\",\"function\":{\"name\":\"bash\",\"parameters\":"
        "{\"type\":\"object\",\"properties\":{\"command\":{\"type\":\"string\"}}}}}]";
    static const char BARE[] = "I'll list them.\n<function=bash>\n<parameter=command>\nls *.h\n"
                               "</parameter>\n</function>";
    static const char NOT_CALLS[] = "#include <functional>\n<function=notatool>\n"
                                    "<parameter=x>\n1\n</parameter>\n</function>\n";
    static const Want B[] = { { "bash", "{\"command\":\"ls *.h\"}" } };
    char text[256];
    snprintf(text, sizeof(text), "%s\n</tool_call>", BARE);
    stream_bare_calls = 1;
    check_tools_steps(TOOL_FMT_QWEN_XML, QB_TOOLS, text, "I'll list them.\n", B, 1,
                      "qwen-xml: a call without <tool_call>");
    check_tools_steps(TOOL_FMT_QWEN_XML, QB_TOOLS, BARE, "I'll list them.\n", B, 1,
                      "qwen-xml: a call without <tool_call> or </tool_call>");
    /* A value may hold "</function>" (code that writes the tag): the call ends
     * at the first "</function>" after which it reads (row 3-122). */
    static const Want BF[] = { { "bash", "{\"command\":\"echo '</function>'\"}" } };
    check_tools_steps(TOOL_FMT_QWEN_XML, QB_TOOLS,
                      "Tag it.\n<function=bash>\n<parameter=command>\necho '</function>'\n"
                      "</parameter>\n</function>\n</tool_call>",
                      "Tag it.\n", BF, 1, "qwen-xml: a bare call whose value holds </function>");
    check_tools_steps(TOOL_FMT_QWEN_XML, QB_TOOLS, NOT_CALLS, NOT_CALLS, NULL, 0,
                      "qwen-xml: <function and an unoffered name stay content");
    check_all_steps(TOOL_FMT_QWEN_XML, BARE, BARE, NULL, 0,
                    "qwen-xml: no bare calls without tools");
    check_tools_steps(TOOL_FMT_QWEN_XML, QB_TOOLS, "<function=bash>\n<parameter=command>\nls\n"
                      "</function>\n", "<function=bash>\n<parameter=command>\nls\n</function>\n",
                      NULL, 0, "qwen-xml: a malformed call without <tool_call> stays content");
    check_tools_steps(TOOL_FMT_QWEN_XML, QX_TOOLS, "<tool_call>\n<function=get_time>\n"
                      "<parameter=tz>\nCET\n</parameter>\n</function>\n</tool_call>", "",
                      Q2 + 1, 1, "qwen-xml: <tool_call> where bare calls are taken");
    stream_bare_calls = 0;
    check_tools_steps(TOOL_FMT_QWEN_XML, QB_TOOLS, text, text, NULL, 0,
                      "qwen-xml: no bare calls where the template thinks");
}

/* Harmony splits three ways: one run of a reply, fed `step` bytes at a time,
 * with or without keep_reasoning. */
typedef struct {
    const char *text, *content, *reason, *name, *args;
} HmCase;

static ToolFormat s_three_way = TOOL_FMT_HARMONY;   /* check_harmony's format */

static void check_harmony(const HmCase *c, int keep, int calls_off, size_t step,
                          const char *label) {
    ToolStream ts;
    tool_stream_init(&ts, s_three_way, 7);
    ts.keep_reasoning = keep;
    ts.calls_off = calls_off;
    char content[2048] = "", reason[2048] = "";
    size_t n = strlen(c->text);
    for (size_t i = 0; i <= n; i += step ? step : n + 1) {
        size_t k = step ? (n - i < step ? n - i : step) : n;
        if (i < n) tool_stream_feed(&ts, c->text + i, k);
        if (i + k >= n) tool_stream_finish(&ts);
        char *s = tool_stream_take_content(&ts);
        if (s) { strcat(content, s); free(s); }
        s = tool_stream_take_reasoning(&ts);
        if (s) { strcat(reason, s); free(s); }
        if (i + k >= n) break;
    }
    int want_call = c->name != NULL;
    int ok = strcmp(content, c->content) == 0 && strcmp(reason, c->reason) == 0 &&
             ts.n_calls == want_call &&
             (!want_call || (strcmp(ts.calls[0].name, c->name) == 0 &&
                             strcmp(ts.calls[0].arguments, c->args) == 0));
    TEST_ASSERT(ok, label);
    if (!ok)
        printf("    [%s step %zu] content '%s' (want '%s') reasoning '%s' (want '%s') %d calls\n",
               label, step, content, c->content, reason, c->reason, ts.n_calls);
    tool_stream_free(&ts);
}

static void check_harmony_steps(const HmCase *c, int keep, int calls_off, const char *label) {
    static const size_t steps[] = { 0, 1, 2, 3, 7 };
    for (size_t i = 0; i < sizeof(steps) / sizeof(steps[0]); i++)
        check_harmony(c, keep, calls_off, steps[i], label);
}

/* gpt-oss-20b's replies (the first one as sampled on arnold, h1.sh): the
 * prompt ends at <|start|>assistant, so the reply opens with its channel. */
static void test_harmony(void) {
    static const char *CALL =
        "<|channel|>analysis<|message|>We need to call get_weather.<|end|><|start|>assistant"
        "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>"
        "{\"city\":\"Paris\"}";
    static const HmCase call = { NULL, "", "We need to call get_weather.", "get_weather",
                                 "{\"city\":\"Paris\"}" };
    HmCase c = call;
    c.text = CALL;
    check_harmony_steps(&c, 1, 0, "harmony: analysis to reasoning, a commentary call");
    /* The recipient in the role header, as the template writes a call back. */
    c.text = "<|channel|>analysis<|message|>We need to call get_weather.<|end|>"
             "<|start|>assistant to=functions.get_weather<|channel|>commentary json<|message|>"
             "{\"city\": \"Paris\"}";
    check_harmony_steps(&c, 1, 0, "harmony: the recipient in the role header");
    static const HmCase fin = {
        "<|channel|>analysis<|message|>2+3 is 5.<|end|><|start|>assistant<|channel|>final"
        "<|message|>5", "5", "2+3 is 5.", NULL, NULL };
    check_harmony_steps(&fin, 1, 0, "harmony: analysis, then the final answer");
    /* A preamble on commentary is content; the stray commentary prefix
     * gpt-oss-20b writes is dropped (gpt-oss.cpp:76-78). */
    static const HmCase pre = {
        "<|channel|>commentary<|message|>Checking.<|end|><|start|>assistant<|channel|>commentary"
        "<|channel|>final<|message|>Sunny.", "Checking.Sunny.", "", NULL, NULL };
    check_harmony_steps(&pre, 1, 0, "harmony: a preamble and a stray commentary prefix");
    /* reasoning_format none: the analysis channel stays in the content as
     * written (llama.cpp's none, gpt-oss.cpp:83-86); the final's header goes. */
    static const HmCase raw = {
        "<|channel|>analysis<|message|>2+3 is 5.<|end|><|start|>assistant<|channel|>final"
        "<|message|>5", "<|channel|>analysis<|message|>2+3 is 5.<|end|>5", "", NULL, NULL };
    check_harmony_steps(&raw, 0, 0, "harmony: reasoning_format none keeps analysis raw");
    c.text = CALL;
    c.content = "<|channel|>analysis<|message|>We need to call get_weather.<|end|>";
    c.reason = "";
    check_harmony_steps(&c, 0, 0, "harmony: none still parses the call");
    /* Malformed arguments, and calls with no tools offered, come back as
     * the message as written. */
    static const HmCase bad = {
        "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{city: Paris}",
        "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{city: Paris}",
        "", NULL, NULL };
    check_harmony_steps(&bad, 1, 0, "harmony: malformed arguments are content");
    static const HmCase off = {
        "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{}",
        "<|channel|>commentary to=functions.get_weather <|constrain|>json<|message|>{}", "",
        NULL, NULL };
    check_harmony_steps(&off, 1, 1, "harmony: no tools offered, a call is content");
    /* A reply that is not harmony at all (a template forced on another
     * model) is all content. */
    static const HmCase plain = { "The answer is 5 < 6.", "The answer is 5 < 6.", "", NULL, NULL };
    check_harmony_steps(&plain, 1, 0, "harmony: plain text stays content");
}

/* DeepSeek V3.1 (N<｜tool▁sep｜>{json}) and V3 / R1 (function<｜tool▁sep｜>N
 * then a ```json fence), as their templates write a call. */
static void test_deepseek(void) {
    check_all_steps(TOOL_FMT_DEEPSEEK,
                    "Let me check.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather"
                    "<｜tool▁sep｜>{\"location\": \"Paris\"}<｜tool▁call▁end｜>"
                    "<｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{\"tz\": \"CET\"}"
                    "<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
                    "Let me check.", W2, 2, "deepseek v3.1: content, then two calls");
    check_all_steps(TOOL_FMT_DEEPSEEK,
                    "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>"
                    "get_weather\n```json\n{\"location\": \"Paris\", \"unit\": \"celsius\"}\n```"
                    "<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
                    "", W1, 1, "deepseek v3 / r1: the json fence");
    static const char *BAD = "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather"
                             "<｜tool▁sep｜>{\"location\": \"Paris\"}<｜tool▁call▁end｜>"
                             "<｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{tz}"
                             "<｜tool▁call▁end｜><｜tool▁calls▁end｜>";
    check_all_steps(TOOL_FMT_DEEPSEEK, BAD, BAD, NULL, 0,
                    "deepseek: a malformed call makes the section content");
    check_all_steps(TOOL_FMT_DEEPSEEK, "A <｜ plain reply.", "A <｜ plain reply.", NULL, 0,
                    "deepseek: plain text");
}

/* Kimi-K2: functions.N:I is the call's id, as its templates write it. */
static void test_kimi(void) {
    static const char *TWO =
        "I will check.<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0"
        "<|tool_call_argument_begin|>{\"location\": \"Paris\"}<|tool_call_end|>"
        "<|tool_call_begin|>functions.get_time:1<|tool_call_argument_begin|>{\"tz\": \"CET\"}"
        "<|tool_call_end|><|tool_calls_section_end|>";
    check_all_steps(TOOL_FMT_KIMI, TWO, "I will check.", W2, 2, "kimi: content, then two calls");
    ToolStream ts;
    tool_stream_init(&ts, TOOL_FMT_KIMI, 7);
    tool_stream_feed(&ts, TWO, strlen(TWO));
    tool_stream_finish(&ts);
    TEST_ASSERT(ts.n_calls == 2 && strcmp(ts.calls[0].id, "functions.get_weather:0") == 0 &&
                strcmp(ts.calls[1].id, "functions.get_time:1") == 0,
                "kimi: the call ids as written");
    tool_stream_free(&ts);
    static const char *BAD = "<|tool_calls_section_begin|><|tool_call_begin|>get_weather"
                             "<|tool_call_argument_begin|>{}<|tool_call_end|>"
                             "<|tool_calls_section_end|>";
    check_all_steps(TOOL_FMT_KIMI, BAD, BAD, NULL, 0, "kimi: an id without its index is content");
}

/* GLM-4.6 (newlines between the parts) and GLM-4.7 (none); values typed by
 * the schema as Qwen XML's. */
static void test_glm(void) {
    static const Want G[] = { { "get_weather", "{\"location\":\"Paris\",\"unit\":\"celsius\"}" },
                              { "f", "{\"count\":3,\"label\":\"a <b>\"}" } };
    check_tools_steps(TOOL_FMT_GLM, QX_TOOLS,
                      "Checking.\n<tool_call>get_weather\n<arg_key>location</arg_key>\n"
                      "<arg_value>Paris</arg_value>\n<arg_key>unit</arg_key>\n<arg_value>celsius"
                      "</arg_value>\n</tool_call><tool_call>f<arg_key>count</arg_key><arg_value>3"
                      "</arg_value><arg_key>label</arg_key><arg_value>a <b></arg_value>"
                      "</tool_call>",
                      "Checking.\n", G, 2, "glm: 4.6's and 4.7's layouts, typed values");
    static const char *NOVAL =
        "<tool_call>get_weather\n<arg_key>location</arg_key>Paris</tool_call>";
    check_all_steps(TOOL_FMT_GLM, NOVAL, NOVAL, NULL, 0, "glm: a key without its value is content");
}

/* Command-R+ (Action: and a ```json fence, as its template writes a call
 * back, :164-180) and Command-R7B (<|START_ACTION|>, with its tool_call_id). */
static void test_command_r(void) {
    check_all_steps(TOOL_FMT_COMMAND_R,
                    "I will look that up.\nAction:\n```json\n[\n    {\n        \"tool_name\": "
                    "\"get_weather\",\n        \"parameters\": {\"location\": \"Paris\"}\n    },\n"
                    "    {\n        \"tool_name\": \"get_time\",\n        \"parameters\": "
                    "{\"tz\": \"CET\"}\n    }\n]```",
                    "I will look that up.\n", W2, 2, "command-r: content, then two calls");
    check_all_steps(TOOL_FMT_COMMAND_R,
                    "Action:\n```json\n[{\"tool_name\": \"get_weather\", \"parameters\": "
                    "{\"location\": \"Paris\", \"unit\": \"celsius\"}}, {\"tool_name\": "
                    "\"directly-answer\", \"parameters\": {}}]\n```",
                    "", W1, 1, "command-r: the directly-answer pseudo-tool is dropped");
    static const char *DIRECT =
        "Action:\n```json\n[{\"tool_name\": \"directly-answer\", \"parameters\": {}}]\n```";
    check_all_steps(TOOL_FMT_COMMAND_R, DIRECT, DIRECT, NULL, 0,
                    "command-r: only directly-answer is not a call");
    static const Want WS[] = { { "get_weather", "{\"location\":\"a ``` b\"}" } };
    check_all_steps(TOOL_FMT_COMMAND_R,
                    "Action:\n```json\n[{\"tool_name\": \"get_weather\", \"parameters\": "
                    "{\"location\": \"a ``` b\"}}]\n```",
                    "", WS, 1, "command-r: a fence inside a string");
    check_all_steps(TOOL_FMT_COMMAND_R, "Action: none needed, it is sunny.",
                    "Action: none needed, it is sunny.", NULL, 0,
                    "command-r: Action: without the fence is content");
    static const char *BAD = "Action:\n```json\n[{\"name\": \"get_weather\"}]\n```";
    check_all_steps(TOOL_FMT_COMMAND_R, BAD, BAD, NULL, 0, "command-r: no tool_name is content");
    check_all_steps(TOOL_FMT_COMMAND_R7B,
                    "<|START_ACTION|>[\n    {\"tool_call_id\": \"0\", \"tool_name\": "
                    "\"get_weather\", "
                    "\"parameters\": {\"location\": \"Paris\"}},\n    {\"tool_call_id\": \"1\", "
                    "\"tool_name\": \"get_time\", \"parameters\": {\"tz\": "
                    "\"CET\"}}\n]<|END_ACTION|>",
                    "", W2, 2, "command-r7b: two calls");
    check_all_steps(TOOL_FMT_COMMAND_R7B,
                    "<|START_RESPONSE|>It is sunny, 21 <|C|>.<|END_RESPONSE|>",
                    "It is sunny, 21 <|C|>.", NULL, 0, "command-r7b: the answer's markers go");
    check_all_steps(TOOL_FMT_COMMAND_R7B, "<|START_TEXT|>Sunny.<|END_TEXT|>", "Sunny.", NULL, 0,
                    "command-r7b: Cohere2MoE's answer markers go");
    static const char *CUT = "<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": \"get";
    check_all_steps(TOOL_FMT_COMMAND_R7B, CUT, CUT, NULL, 0, "command-r7b: a cut-off call is "
        "content");
    ToolStream ts;
    tool_stream_init(&ts, TOOL_FMT_COMMAND_R7B, 7);
    ts.calls_off = 1;
    static const char *OFF = "<|START_ACTION|>[{\"tool_name\": \"f\", \"parameters\": "
        "{}}]<|END_ACTION|>";
    tool_stream_feed(&ts, OFF, strlen(OFF));
    tool_stream_finish(&ts);
    char *c = tool_stream_take_content(&ts);
    TEST_ASSERT(ts.n_calls == 0 && c && strcmp(c, OFF) == 0,
                "command-r7b: no tools offered, a call is content");
    free(c);
    tool_stream_free(&ts);
}

/* Granite 3.x: <|tool_call|> then a JSON list (granite-3.3-2B-Instruct's
 * instructions; vLLM's test_granite_tool_parser.py outputs). */
static void test_granite(void) {
    check_all_steps(TOOL_FMT_GRANITE,
                    "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": {\"location\": "
                    "\"Paris\", "
                    "\"unit\": \"celsius\"}}]", "", W1, 1, "granite: one call");
    check_all_steps(TOOL_FMT_GRANITE,
                    "Let me check.\n<|tool_call|> [\n  {\"name\": \"get_weather\", \"arguments\": "
                    "{\"location\": \"Paris\"}},\n  {\"name\": \"get_time\", \"arguments\": "
                    "{\"tz\": \"CET\"}}\n]", "Let me check.\n", W2, 2, "granite: content, two "
                    "calls");
    static const char *OBJ = "<|tool_call|> {\"name\": \"get_weather\", \"arguments\": {}}";
    check_all_steps(TOOL_FMT_GRANITE, OBJ, OBJ, NULL, 0, "granite: not a list is content");
    check_all_steps(TOOL_FMT_GRANITE, "It is <|sunny|> in Paris.", "It is <|sunny|> in Paris.",
                    NULL, 0, "granite: plain text");
}

/* Phi-4-mini: what Phi-4-mini-instruct Q4_K_M wrote for its card's prompt
 * (2026-12-10, temperature 0), one call and two. */
static void test_phi4(void) {
    check_all_steps(TOOL_FMT_PHI4,
                    "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": {\"location\": "
                    "\"Paris\", "
                    "\"unit\": \"celsius\"}}]<|/tool_call|>", "", W1, 1, "phi4: one call");
    check_all_steps(TOOL_FMT_PHI4,
                    "Let me check.<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": "
                    "{\"location\": \"Paris\"}}, {\"name\": \"get_time\", \"arguments\": {\"tz\": "
                    "\"CET\"}}]<|/tool_call|> Done.", "Let me check. Done.", W2, 2,
                    "phi4: content, two calls, text after");
    check_all_steps(TOOL_FMT_PHI4,
                    "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": {\"location\": "
                    "\"Paris\", "
                    "\"unit\": \"celsius\"}}]", "", W1, 1, "phi4: no close marker at the end");
    static const char *BAD = "<|tool_call|>[{\"name\": \"get_weather\"}, {\"arguments\": {}}]"
                             "<|/tool_call|>";
    check_all_steps(TOOL_FMT_PHI4, BAD, BAD, NULL, 0, "phi4: a nameless call is content");
}

/* LFM2 (the calls between <|tool_call_start|> and <|tool_call_end|>, values
 * as LFM2-1.2B's template writes them: strings quoted, the rest as
 * literals) and Llama 4 (the whole reply is the list). */
static void test_pythonic(void) {
    static const Want T[] = { { "f", "{\"s\":\"it's "
        "\\\"x\\\"\\n\",\"n\":-2.5,\"b\":true,\"z\":null,"
                                "\"l\":[1,\"a\"],\"d\":{\"k\":false}}" } };
    static const Want W3[] = { { "get_weather", "{\"location\":\"Paris\",\"unit\":\"celsius\"}" },
                               { "get_time", "{\"tz\":\"CET\"}" } };
    check_all_steps(TOOL_FMT_LFM2,
                    "Checking.<|tool_call_start|>[get_weather(location='Paris', unit=\"celsius\"), "
                    "get_time(tz='CET')]<|tool_call_end|>", "Checking.", W3, 2, "lfm2: content, "
                    "two calls");
    check_all_steps(TOOL_FMT_LFM2,
                    "<|tool_call_start|>[f(s='it\\'s \"x\"\\n', n=-2.5, b=True, z=None, l=[1, "
                    "'a'], "
                    "d={'k': false})]<|tool_call_end|>", "", T, 1, "lfm2: Python and JSON "
                    "literals");
    static const char *BAD = "<|tool_call_start|>[get_weather(Paris)]<|tool_call_end|>";
    check_all_steps(TOOL_FMT_LFM2, BAD, BAD, NULL, 0, "lfm2: a positional argument is content");
    static const Want E[] = { { "get_time", "{}" } };
    check_all_steps(TOOL_FMT_LLAMA4, " [get_time()]", "", E, 1, "llama4: a call without arguments");
    check_all_steps(TOOL_FMT_LLAMA4,
                    "<|python_start|>[get_weather(location=\"Paris\", unit=\"celsius\"), "
                    "get_time(tz=\"CET\")]<|python_end|>", "", W3, 2, "llama4: the python tags");
    check_all_steps(TOOL_FMT_LLAMA4, "[1, 2] are numbers.", "[1, 2] are numbers.", NULL, 0,
                    "llama4: a list that is not calls is content");
    check_all_steps(TOOL_FMT_LLAMA4, "It is sunny [see get_time()].",
                    "It is sunny [see get_time()].", NULL, 0, "llama4: text first is content");
}

/* MiniMax-M2: one section, calls as <invoke name="N">, values typed by the
 * schema as Qwen XML's (the layout its template writes, MiniMax-M2.jinja:104-120). */
static void test_minimax(void) {
    static const Want M[] = { { "get_weather", "{\"location\":\"Paris\",\"unit\":\"celsius\"}" },
                              { "f", "{\"count\":3,\"label\":\"a <b>\"}" } };
    check_tools_steps(TOOL_FMT_MINIMAX, QX_TOOLS,
                      "Checking.\n<minimax:tool_call>\n<invoke name=\"get_weather\">\n<parameter "
                      "name=\"location\">Paris</parameter>\n<parameter name=\"unit\">celsius"
                      "</parameter>\n</invoke>\n<invoke name=\"f\"><parameter name=\"count\">3"
                      "</parameter>\n<parameter name=\"label\">a <b></parameter>\n</invoke>\n"
                      "</minimax:tool_call>",
                      "Checking.\n", M, 2, "minimax: content, two typed calls in one section");
    static const char *BAD = "<minimax:tool_call>\n<invoke name=\"get_weather\"><parameter "
                             "name=\"location\">Paris</invoke>\n</minimax:tool_call>";
    check_all_steps(TOOL_FMT_MINIMAX, BAD, BAD, NULL, 0, "minimax: an unclosed parameter is "
        "content");
}

/* GigaChat3 (a "function call" message after the content's <|message_sep|>)
 * and GigaChat3.1 (<|function_call|>), as llama.cpp's test-chat.cpp:7400-7447 has them. */
static void test_gigachat(void) {
    static const char *C3 = "I will check.<|message_sep|>\n\nfunction call<|role_sep|>\n{\"name\": "
                            "\"get_weather\", \"arguments\": {\"location\": \"Paris\", "
                            "\"unit\": \"celsius\"}}";
    check_all_steps(TOOL_FMT_GIGACHAT, C3, "I will check.", W1, 1, "gigachat3: content, then "
        "the call");
    static const char *C31 = "I will check.<|function_call|>{\"name\": \"get_weather\", "
        "\"arguments\": "
                             "{\"location\": \"Paris\", \"unit\": \"celsius\"}}<|message_sep|>\n\n";
    check_all_steps(TOOL_FMT_GIGACHAT31, C31, "I will check.", W1, 1,
                    "gigachat3.1: content, then the call and the closing separator");
    static const char *BAD = "<|function_call|>{\"name\": \"get_weather\", \"arguments\": "
        "\"Paris\"}";
    check_all_steps(TOOL_FMT_GIGACHAT31, BAD, BAD, NULL, 0, "gigachat: string arguments that "
        "are not JSON");
    check_all_steps(TOOL_FMT_GIGACHAT, "Sunny, 21 C.", "Sunny, 21 C.", NULL, 0, "gigachat: "
        "plain text");
}

/* Inkling 2's message blocks, as its template writes them (the reply's
 * first header is in the prompt) and llama.cpp's inkling.cpp reads them;
 * the cases of llama.cpp's test-chat.cpp (6010-6070). */
static void test_inkling(void) {
#define IH "<|message_model|>"
#define IE "<|end_message|>"
#define ICALL "get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":" \
              "{\"location\":\"Paris\",\"unit\":\"celsius\"}}" IE
    static const char *A = "{\"location\":\"Paris\",\"unit\":\"celsius\"}";
    const HmCase text = { IH "<|content_text|>Hello, world!\nWhat's up?" IE
                          "<|content_model_end_sampling|>", "Hello, world!\nWhat's up?", "", NULL,
                          NULL };
    const HmCase think = { IH "<|content_thinking|>I'm thinking" IE IH
                           "<|content_text|>Sunny." IE, "Sunny.", "I'm thinking", NULL, NULL };
    const HmCase think_none = { think.text, "<|content_thinking|>I'm thinking" IE "Sunny.", "",
                                NULL, NULL };
    const HmCase call = { IH ICALL, "", "", "get_weather", A };
    const HmCase all = { IH "<|content_thinking|>I should call it" IE IH "<|content_text|>On it."
                         IE IH ICALL, "On it.", "I should call it", "get_weather", A };
    const HmCase cut = { IH "<|content_thinking|>I was still thinking", "",
                         "I was still thinking", NULL, NULL };
    const HmCase bare = { "<|content_text|>No header." IE, "No header.", "", NULL, NULL };
    const HmCase off = { IH ICALL, "get_weather<|content_invoke_tool_json|>{\"name\":"
                         "\"get_weather\",\"args\":{\"location\":\"Paris\",\"unit\":"
                         "\"celsius\"}}" IE, "", NULL, NULL };
    const HmCase bad = { IH "get_weather<|content_invoke_tool_json|>{\"name\":1}" IE,
                         "get_weather<|content_invoke_tool_json|>{\"name\":1}" IE, "", NULL,
                         NULL };
    const HmCase list = { IH "get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\","
                          "\"args\":[1]}" IE, "get_weather<|content_invoke_tool_json|>{\"name\":"
                          "\"get_weather\",\"args\":[1]}" IE, "", NULL, NULL };
    s_three_way = TOOL_FMT_INKLING;
    check_harmony_steps(&text, 1, 0, "inkling: a text block, then the end of sampling");
    check_harmony_steps(&think, 1, 0, "inkling: thinking to reasoning, then text");
    check_harmony_steps(&think_none, 0, 0, "inkling: thinking stays in the content, its markers "
                        "with it, without reasoning extraction");
    check_harmony_steps(&call, 1, 0, "inkling: a call");
    check_harmony_steps(&all, 1, 0, "inkling: thinking, text, then a call");
    check_harmony_steps(&cut, 1, 0, "inkling: cut off in thinking");
    check_harmony_steps(&bare, 1, 0, "inkling: a block without its header");
    check_harmony_steps(&off, 1, 1, "inkling: no tools offered, a call is content");
    check_harmony_steps(&bad, 1, 0, "inkling: a malformed call is content");
    check_harmony_steps(&list, 1, 0, "inkling: arguments that are not an object are content");
    s_three_way = TOOL_FMT_HARMONY;
#undef ICALL
#undef IE
#undef IH
}

/* DeepSeek V3.2 and V4's DSML, as their templates write a call
 * (DeepSeek-V3.2.jinja:84-101) and SGLang's deepseekv32_detector.py reads it. */
static void test_dsml(void) {
    static const Want D[] = { { "get_weather",
                                "{\"location\":\"Paris\",\"days\":3,\"opts\":{\"m\":true}}" },
                              { "get_time", "{\"tz\":\"CET\"}" } };
    check_all_steps(TOOL_FMT_DSML,
                    "Checking.\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n"
                    "<｜DSML｜parameter name=\"location\" string=\"true\">Paris</｜DSML｜parameter>\n"
                    "<｜DSML｜parameter name=\"days\" string=\"false\">3</｜DSML｜parameter>\n"
                    "<｜DSML｜parameter name=\"opts\" string=\"false\">{\"m\": "
                    "true}</｜DSML｜parameter>\n"
                    "</｜DSML｜invoke>\n<｜DSML｜invoke name=\"get_time\">\n{\"tz\": \"CET\"}\n"
                    "</｜DSML｜invoke>\n</｜DSML｜function_calls>",
                    "Checking.\n\n", D, 2, "dsml v3.2: typed parameters, then JSON arguments");
    static const Want V4[] = { { "get_time", "{}" },
                               { "get_weather", "{\"location\":\"Paris\"}" } };
    check_all_steps(TOOL_FMT_DSML4,
                    "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_time\"/>\n<｜DSML｜invoke "
                    "name=\"get_weather\">\n<｜DSML｜parameter name=\"location\" string=\"true\">"
                    "Paris</｜DSML｜parameter>\n</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
                    "", V4, 2, "dsml v4: a call without arguments, self-closed");
    static const char *BAD = "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n"
                             "<｜DSML｜parameter name=\"location\">Paris</｜DSML｜parameter>\n"
                             "</｜DSML｜invoke>\n</｜DSML｜function_calls>";
    check_all_steps(TOOL_FMT_DSML, BAD, BAD, NULL, 0, "dsml: a parameter without string= is "
        "content");
    /* string="true" keeps a value that reads as a number a string. */
    static const Want S[] = { { "get_weather", "{\"location\":\"123\"}" } };
    check_all_steps(TOOL_FMT_DSML,
                    "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n<｜DSML｜parameter "
                    "name=\"location\" string=\"true\">123</｜DSML｜parameter>\n</｜DSML｜invoke>\n"
                    "</｜DSML｜function_calls>", "", S, 1, "dsml: a string=true value stays a "
                    "string");
}

static void test_ids_and_json(void) {
    ToolStream ts;
    tool_stream_init(&ts, TOOL_FMT_HERMES, 99);
    const char *t = "<tool_call>{\"name\":\"a\",\"arguments\":{}}</tool_call><tool_call>{\"name\":\"b\",\"arguments\":{}}</tool_call>";
    tool_stream_feed(&ts, t, strlen(t));
    tool_stream_finish(&ts);
    TEST_ASSERT(ts.n_calls == 2 && strcmp(ts.calls[0].id, ts.calls[1].id) != 0, "distinct ids");
    char *j = tool_calls_json(ts.calls, 1, 2, 1);
    JsonValue *v = j ? json_value_parse(j, strlen(j), NULL, NULL, 0) : NULL;
    TEST_ASSERT(v && v->type == JV_ARR && v->n == 1 && json_value_get(&v->v[0], "index") &&
                strcmp(json_value_get(&v->v[0], "index")->s, "1") == 0 &&
                json_value_is_str(json_value_get(json_value_get(&v->v[0], "function"), "arguments"), "{}"),
                "delta JSON: index, arguments as a string");
    json_value_free(v);
    free(j);
    tool_stream_free(&ts);
}

static const char *TOOLS =
    "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Weather\","
    "\"parameters\":{\"type\":\"object\",\"properties\":{\"location\":{\"type\":\"string\"},"
    "\"unit\":{\"type\":\"string\",\"enum\":[\"celsius\",\"fahrenheit\"]}},\"required\":[\"location\"]}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"get_time\",\"parameters\":{\"type\":\"object\","
    "\"properties\":{\"tz\":{\"type\":\"string\"}},\"required\":[\"tz\"]}}}]";

static void test_normalize(void) {
    char err[256];
    char *n = tools_normalize(TOOLS, 0, err, sizeof(err));
    TEST_ASSERT(n && tools_have(n, "get_time") && !tools_have(n, "nope"), "tools normalise");
    free(n);
    n = tools_normalize("[{\"name\":\"f\",\"parameters\":{}}]", 1, err, sizeof(err));
    TEST_ASSERT(n && strstr(n, "\"type\":\"function\",\"function\":{\"name\":\"f\""), "legacy functions wrapped");
    free(n);
    static const char NOT_UTF8[] = "[{\"type\":\"function\",\"function\":{\"name\":\"f\","
                                   "\"parameters\":{\"enum\":[\"\xc0\xaf\"]}}}]";
    static const char *bad[] = {
        "{}", "[{\"type\":\"function\"}]", "[{\"type\":\"code\",\"function\":{\"name\":\"f\"}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"bad name\"}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\"}},{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":3}}]", "[",
        NOT_UTF8,
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        n = tools_normalize(bad[i], 0, err, sizeof(err));
        TEST_ASSERT(n == NULL && err[0], bad[i]);
        free(n);
    }
    char *m = tool_messages_json("[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":null,"
                                 "\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_time\","
                                 "\"arguments\":\"{\\\"tz\\\": \\\"CET\\\"}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"call_1\","
                                 "\"content\":\"12:00\"}]", "Be brief.", NULL, err, sizeof(err));
    TEST_ASSERT(m && strstr(m, "\"arguments\":{\"tz\":\"CET\"}") && strncmp(m, "[{\"role\":\"system\"", 17) == 0,
                "history: arguments become JSON, system prompt first");
    free(m);
    m = tool_messages_json("[{\"role\":\"assistant\",\"content\":\"5\","
                           "\"reasoning_content\":\"2+3\"},"
                           "{\"role\":\"assistant\",\"content\":\"6\",\"reasoning_content\":\"a\","
                           "\"thinking\":\"b\"},{\"role\":\"assistant\",\"content\":\"Checking.\","
                           "\"reasoning_content\":\"c\",\"tool_calls\":[{\"type\":\"function\","
                           "\"function\":{\"name\":\"f\",\"arguments\":\"{}\"}}]}]",
                           NULL, NULL, err, sizeof(err));
    TEST_ASSERT(m && strstr(m, "\"reasoning_content\":\"2+3\",\"thinking\":\"2+3\"}") &&
                strstr(m, "\"thinking\":\"b\"}") && !strstr(m, "\"thinking\":\"a\"") &&
                !strstr(m, "\"thinking\":\"c\""),
                "history: reasoning_content is also \"thinking\" (gpt-oss), unless that is set or "
                "the turn has content and calls");
    free(m);
    /* A tool_calls the template could not render is refused by name. */
    static const char *bad_hist[][2] = {
        { "[{\"role\":\"assistant\",\"tool_calls\":5}]", "messages[0].tool_calls must be an array" },
        { "[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"tool_calls\":[{\"function\":"
          "{\"arguments\":\"{}\"}}]}]", "messages[1].tool_calls[0] needs function.name" },
    };
    for (size_t i = 0; i < sizeof(bad_hist) / sizeof(bad_hist[0]); i++) {
        m = tool_messages_json(bad_hist[i][0], NULL, NULL, err, sizeof(err));
        TEST_ASSERT(m == NULL && strcmp(err, bad_hist[i][1]) == 0, bad_hist[i][0]);
        if (m || strcmp(err, bad_hist[i][1]) != 0) printf("    got %s\n", m ? m : err);
        free(m);
    }
    /* Phi-4-mini reads the tools as JSON text on the system message: the
     * function objects, spaced as its card's prompt shows them. */
    static const char *PHI_TOOLS = "[{\"type\":\"function\",\"function\":{\"name\":\"f\","
                                   "\"parameters\":{\"type\":\"object\"}}}]";
    static const char *PHI_TEXT = "\"tools\":\"[{\\\"name\\\": \\\"f\\\", \\\"parameters\\\": "
                                  "{\\\"type\\\": \\\"object\\\"}}]\"}";
    m = tool_messages_json("[{\"role\":\"system\",\"content\":\"Be brief.\"},"
                           "{\"role\":\"user\",\"content\":\"hi\"}]", NULL, PHI_TOOLS, err,
                           sizeof(err));
    const char *sys1 = m ? strstr(m, "\"role\":\"system\"") : NULL;
    TEST_ASSERT(sys1 && strstr(m, "\"content\":\"Be brief.\",") && strstr(m, PHI_TEXT) &&
                !strstr(sys1 + 1, "\"role\":\"system\""), "phi4: tools on the system message");
    free(m);
    m = tool_messages_json("[{\"role\":\"user\",\"content\":\"hi\"}]", NULL, PHI_TOOLS, err,
                           sizeof(err));
    static const char *NEW_SYS = "[{\"role\":\"system\",\"content\":\"\",";
    TEST_ASSERT(m && strncmp(m, NEW_SYS, strlen(NEW_SYS)) == 0 && strstr(m, PHI_TEXT),
                "phi4: a system message for the tools when there is none");
    free(m);
    m = tool_messages_json("[{\"role\":\"user\",\"content\":\"hi\"}]", NULL, NULL, err,
                           sizeof(err));
    TEST_ASSERT(m && !strstr(m, "system"), "no system message without tools for it");
    free(m);
    /* aya-23's GGUF tool_use template reads Cohere's legacy shape; the types
     * are the ones Command-R+'s template writes (json_to_python_type). */
    static const char *CO_TOOLS =
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"description\":\"Does f.\","
        "\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\","
        "\"description\":\"The city\"},\"days\":{\"type\":\"integer\"},\"tags\":{\"type\":"
        "\"array\",\"items\":{\"type\":\"array\",\"items\":{\"type\":\"number\"}}},\"opts\":"
        "{\"type\":\"object\",\"additionalProperties\":{\"type\":\"boolean\"}},\"any\":{},"
        "\"u\":{\"type\":[\"string\",\"null\"]}},\"required\":[\"city\",\"opts\"]}}},"
        "{\"type\":\"function\",\"function\":{\"name\":\"g\"}}]";
    m = tools_cohere_legacy(CO_TOOLS);
    TEST_ASSERT(m && strcmp(m, "[{\"name\":\"f\",\"description\":\"Does "
        "f.\",\"parameter_definitions\":{"
                               "\"city\":{\"description\":\"The "
                               "city\",\"type\":\"str\",\"required\":true},"
                               "\"days\":{\"description\":\"\","
                               "\"type\":\"int\",\"required\":false},"
                               "\"tags\":{\"description\":\"\",\"type\":\"List[List[float]]\","
                               "\"required\":false},\"opts\":{\"description\":\"\",\"type\":"
                               "\"Dict[str, "
                               "bool]\",\"required\":true},\"any\":{\"description\":\"\","
                               "\"type\":\"Any\",\"required\":false},\"u\":{\"description\":\"\","
                               "\"type\":\"Union[str,Any]\",\"required\":false}}},{\"name\":\"g\","
                               "\"description\":\"\",\"parameter_definitions\":{}}]") == 0,
                "cohere legacy: names, types as Command-R+ writes them, required from the schema");
    if (m && !strstr(m, "List[List[float]]")) printf("    got %s\n", m);
    free(m);
    TEST_ASSERT(tool_template_wants_cohere_tools("{% for k, v in "
        "tool.parameter_definitions.items() %}") &&
                !tool_template_wants_cohere_tools("{% if tool.function is defined %}"
                                                  "{{ tool.parameter_definitions }}") &&
                !tool_template_wants_cohere_tools("{{ tools }}"),
                "cohere legacy: only a template that reads parameter_definitions and never "
                "function");
}

/* The grammar for tool_choice must accept what each family writes, and
 * refuse other tools or free text. */
static int grammar_matches(const char *gbnf, const char *s) {
    char err[256];
    char *t = strdup(gbnf);
    GrammarRef *r = grammar_ref_from_gbnf(t, err, sizeof(err));
    if (!r) { printf("    grammar error: %s\n%s\n", err, gbnf); return -1; }
    GbnfState *st = gbnf_state_new(r->grammar, NULL, 0);
    int ok = st && gbnf_state_accept(st, s, strlen(s)) == 0 && gbnf_state_can_end(st);
    gbnf_state_free(st);
    grammar_ref_release(r);
    return ok;
}

/* Qwen XML's grammar takes the required parameters in any order, then
 * optional ones; a typed value must be of its type, text may hold anything
 * but "</parameter>"; a reasoning block may come first. */
static void test_qwen_xml_grammar(void) {
    char err[256];
    char *g = tool_grammar(TOOL_FMT_QWEN_XML, QX_TOOLS, "f", 0, 1, err, sizeof(err));
    TEST_ASSERT(g != NULL, "qwen-xml: a grammar for typed parameters");
    if (!g) { printf("    %s\n", err); return; }
    static const struct { const char *text; int ok; const char *label; } c[] = {
        { "<tool_call>\n<function=f>\n<parameter=label>\na <b> c\n</parameter>\n<parameter=count>\n"
          "3\n</parameter>\n<parameter=flag>\ntrue\n</parameter>\n</function>\n</tool_call>", 1,
          "qwen-xml grammar: required in any order, then optional, '<' in text" },
        { "<think>\nf, three.\n</think>\n\n<tool_call>\n<function=f>\n<parameter=count>\n3\n"
          "</parameter>\n<parameter=label>\nx\n</parameter>\n</function>\n</tool_call>", 1,
          "qwen-xml grammar: a reasoning block first" },
        { "<tool_call>\n<function=f>\n<parameter=count>\nthree\n</parameter>\n<parameter=label>\n"
          "x\n"
          "</parameter>\n</function>\n</tool_call>", 0,
          "qwen-xml grammar: an integer must be one" },
        { "<tool_call>\n<function=f>\n<parameter=count>\n3\n</parameter>\n</function>\n"
          "</tool_call>", 0,
          "qwen-xml grammar: a required parameter missing" },
        { "<tool_call>\n<function=f>\n<parameter=count>\n3\n</parameter>\n<parameter=label>\nx"
          "</parameter>y\n</parameter>\n</function>\n</tool_call>", 0,
          "qwen-xml grammar: text cannot hold </parameter>" },
    };
    for (size_t i = 0; i < sizeof(c) / sizeof(c[0]); i++)
        TEST_ASSERT(grammar_matches(g, c[i].text) == c[i].ok, c[i].label);
    free(g);
    g = tool_grammar(TOOL_FMT_QWEN_XML, TOOLS, NULL, 1, 0, err, sizeof(err));
    TEST_ASSERT(g && grammar_matches(g, "<tool_call>\n<function=get_weather>\n"
                                        "<parameter=location>\nParis\n"
                                        "</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n"
                                        "</function>\n"
                                        "</tool_call>\n<tool_call>\n<function=get_time>\n"
                                        "<parameter=tz>\nCET\n"
                                        "</parameter>\n</function>\n</tool_call>") == 1 &&
                grammar_matches(g, "<tool_call>\n<function=get_weather>\n<parameter=location>\n"
                                   "Paris\n"
                                   "</parameter>\n<parameter=unit>\nkelvin\n</parameter>\n"
                                   "</function>\n"
                                   "</tool_call>") == 0,
                "qwen-xml grammar: parallel calls, a string enum holds");
    /* Qwen4's template writes several calls back to back. */
    TEST_ASSERT(g && grammar_matches(g, "<tool_call>\n<function=get_time>\n<parameter=tz>\n"
                                        "CET\n</parameter>\n"
                                        "</function>\n</tool_call><tool_call>\n"
                                        "<function=get_time>\n"
                                        "<parameter=tz>\nUTC\n</parameter>\n</function>\n"
                                        "</tool_call>") == 1,
                "qwen-xml grammar: parallel calls back to back");
    free(g);
}

static void test_grammars(void) {
    char err[256];
    static const struct { ToolFormat f; const char *good, *other; } cases[] = {
        { TOOL_FMT_HERMES, "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}}\n</tool_call>",
          "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"CET\"}}\n</tool_call>" },
        { TOOL_FMT_LLAMA3, "{\"name\": \"get_weather\", \"parameters\": {\"location\": \"Paris\", \"unit\": \"celsius\"}}",
          "{\"name\": \"get_time\", \"parameters\": {\"tz\": \"CET\"}}" },
        { TOOL_FMT_MISTRAL, "[TOOL_CALLS][{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}}]",
          "[TOOL_CALLS][{\"name\": \"get_time\", \"arguments\": {\"tz\": \"CET\"}}]" },
        { TOOL_FMT_MISTRAL_ARGS, "[TOOL_CALLS]get_weather[ARGS]{\"location\": \"Paris\"}",
          "[TOOL_CALLS]get_time[ARGS]{\"tz\": \"CET\"}" },
        { TOOL_FMT_GEMMA4, "<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>,n:[1,{a:true}]}"
          "<tool_call|>", "<|tool_call>call:get_time{tz:<|\"|>CET<|\"|>}<tool_call|>" },
        { TOOL_FMT_QWEN_XML, "<tool_call>\n<function=get_weather>\n<parameter=location>\nParis\n"
          "</parameter>\n</function>\n</tool_call>", "<tool_call>\n<function=get_time>\n"
          "<parameter=tz>\nCET\n</parameter>\n</function>\n</tool_call>" },
        { TOOL_FMT_HARMONY, "<|channel|>commentary to=functions.get_weather <|constrain|>json"
          "<|message|>{\"location\": \"Paris\"}", "<|channel|>commentary to=functions.get_time json"
          "<|message|>{\"tz\": \"CET\"}" },
        { TOOL_FMT_DEEPSEEK, "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_weather<｜tool▁sep｜>"
          "{\"location\": \"Paris\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>",
          "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_time<｜tool▁sep｜>{\"tz\": \"CET\"}"
          "<｜tool▁call▁end｜><｜tool▁calls▁end｜>" },
        { TOOL_FMT_KIMI, "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_weather:0"
          "<|tool_call_argument_begin|>{\"location\": \"Paris\"}<|tool_call_end|>"
          "<|tool_calls_section_end|>", "<|tool_calls_section_begin|><|tool_call_begin|>"
          "functions.get_time:0<|tool_call_argument_begin|>{\"tz\": \"CET\"}<|tool_call_end|>"
          "<|tool_calls_section_end|>" },
        { TOOL_FMT_GLM, "<tool_call>get_weather\n<arg_key>location</arg_key>\n<arg_value>Paris"
          "</arg_value>\n</tool_call>", "<tool_call>get_time<arg_key>tz</arg_key><arg_value>CET"
          "</arg_value></tool_call>" },
        { TOOL_FMT_COMMAND_R, "Action:\n```json\n[{\"tool_name\": \"get_weather\", \"parameters\": "
          "{\"location\": \"Paris\"}}]\n```", "Action:\n```json\n[\n    {\"tool_name\": "
          "\"get_time\","
          " \"parameters\": {\"tz\": \"CET\"}}\n]\n```" },
        { TOOL_FMT_COMMAND_R7B, "<|START_ACTION|>[\n    {\"tool_call_id\": \"0\", \"tool_name\": "
          "\"get_weather\", \"parameters\": {\"location\": \"Paris\"}}\n]<|END_ACTION|>",
          "<|START_ACTION|>[{\"tool_name\": \"get_time\", \"parameters\": {\"tz\": \"CET\"}}]"
          "<|END_ACTION|>" },
        { TOOL_FMT_GRANITE, "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": "
          "{\"location\": \"Paris\"}}]", "<|tool_call|>[{\"name\": \"get_time\", \"arguments\": "
          "{\"tz\": \"CET\"}}]" },
        { TOOL_FMT_PHI4, "<|tool_call|>[{\"name\": \"get_weather\", \"arguments\": "
          "{\"location\": \"Paris\"}}]<|/tool_call|>", "<|tool_call|>[{\"name\": \"get_time\", "
          "\"arguments\": {\"tz\": \"CET\"}}]<|/tool_call|>" },
        { TOOL_FMT_LFM2, "<|tool_call_start|>[get_weather(location='Paris', unit=\"celsius\")]"
          "<|tool_call_end|>", "<|tool_call_start|>[get_time(tz='CET')]<|tool_call_end|>" },
        { TOOL_FMT_LLAMA4, "[get_weather(location=\"Paris\")]", "[get_time(tz=\"CET\")]" },
        { TOOL_FMT_MINIMAX, "<minimax:tool_call>\n<invoke name=\"get_weather\">\n<parameter "
          "name=\"location\">Paris</parameter>\n</invoke>\n</minimax:tool_call>",
          "<minimax:tool_call>\n<invoke name=\"get_time\">\n<parameter "
          "name=\"tz\">CET</parameter>\n"
          "</invoke>\n</minimax:tool_call>" },
        { TOOL_FMT_GIGACHAT, "<|message_sep|>\n\nfunction call<|role_sep|>\n{\"name\": "
            "\"get_weather\", "
          "\"arguments\": {\"location\": \"Paris\"}}", "<|message_sep|>\n\nfunction "
          "call<|role_sep|>\n"
          "{\"name\": \"get_time\", \"arguments\": {\"tz\": \"CET\"}}" },
        { TOOL_FMT_GIGACHAT31, "<|function_call|>{\"name\": \"get_weather\", \"arguments\": "
          "{\"location\": \"Paris\"}}", "<|function_call|>{\"name\": \"get_time\", \"arguments\": "
          "{\"tz\": \"CET\"}}" },
        { TOOL_FMT_DSML, "<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_weather\">\n"
          "<｜DSML｜parameter name=\"location\" string=\"true\">Paris</｜DSML｜parameter>\n"
          "</｜DSML｜invoke>\n</｜DSML｜function_calls>",
          "\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_time\">\n<｜DSML｜parameter "
          "name=\"tz\" string=\"true\">CET</｜DSML｜parameter>\n</｜DSML｜invoke>\n"
          "</｜DSML｜function_calls>" },
        { TOOL_FMT_DSML4, "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_weather\">\n"
          "<｜DSML｜parameter name=\"location\" string=\"true\">Paris</｜DSML｜parameter>\n"
          "</｜DSML｜invoke>\n</｜DSML｜tool_calls>",
          "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_time\">\n<｜DSML｜parameter "
          "name=\"tz\" string=\"true\">CET</｜DSML｜parameter>\n</｜DSML｜invoke>\n"
          "</｜DSML｜tool_calls>" },
        { TOOL_FMT_INKLING, "get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\","
          "\"args\":{\"location\":\"Paris\"}}<|end_message|>", "<|message_model|>get_time"
          "<|content_invoke_tool_json|>{\"name\": \"get_time\", \"args\": {\"tz\": \"CET\"}}"
          "<|end_message|>" },
    };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        char *any = tool_grammar(cases[i].f, TOOLS, NULL, 0, 0, err, sizeof(err));
        char *named = tool_grammar(cases[i].f, TOOLS, "get_weather", 0, 0, err, sizeof(err));
        TEST_ASSERT(any && named, tool_format_name(cases[i].f));
        if (!any || !named) { printf("    %s\n", err); free(any); free(named); continue; }
        TEST_ASSERT(grammar_matches(any, cases[i].good) == 1 && grammar_matches(any, cases[i].other) == 1,
                    "required: either tool");
        TEST_ASSERT(grammar_matches(named, cases[i].good) == 1 && grammar_matches(named, cases[i].other) == 0,
                    "named: only that tool");
        TEST_ASSERT(grammar_matches(any, "It is sunny.") == 0, "required: no free text");
        free(any);
        free(named);
    }
    char *par = tool_grammar(TOOL_FMT_HERMES, TOOLS, NULL, 1, 1, err, sizeof(err));
    TEST_ASSERT(par && grammar_matches(par, "<think>\nweather and time</think>\n\n"
                                       "<tool_call>\n{\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}}\n</tool_call>\n"
                                       "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"CET\"}}\n</tool_call>") == 1,
                "hermes: reasoning block and parallel calls");
    free(par);
    par = tool_grammar(TOOL_FMT_GEMMA4, TOOLS, NULL, 1, 1, err, sizeof(err));
    TEST_ASSERT(par && grammar_matches(par, "<|channel>thought\nParis, then the time.<channel|>"
                                       "<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>}"
                                       "<tool_call|><|tool_call>call:get_time{tz:<|\"|>CET<|\"|>}"
                                       "<tool_call|>") == 1,
                "gemma4: reasoning block and parallel calls");
    free(par);
    par = tool_grammar(TOOL_FMT_COMMAND_R7B, TOOLS, NULL, 1, 1, err, sizeof(err));
    TEST_ASSERT(par && grammar_matches(par, "<|START_THINKING|>Weather, then time.<|END_THINKING|>"
                                       "<|START_ACTION|>[{\"tool_call_id\": \"0\", \"tool_name\": "
                                       "\"get_weather\", \"parameters\": {\"location\": "
                                       "\"Paris\"}}, "
                                       "{\"tool_call_id\": \"1\", \"tool_name\": \"get_time\", "
                                       "\"parameters\": {\"tz\": \"CET\"}}]<|END_ACTION|>") == 1,
                "command-r7b: its thinking block and parallel calls");
    free(par);
    par = tool_grammar(TOOL_FMT_INKLING, TOOLS, NULL, 1, 1, err, sizeof(err));
    TEST_ASSERT(par && grammar_matches(par, "<|message_model|><|content_thinking|>Weather, then "
                                       "time.<|end_message|><|message_model|>get_weather"
                                       "<|content_invoke_tool_json|>{\"name\":\"get_weather\","
                                       "\"args\":{\"location\":\"Paris\"}}<|end_message|>"
                                       "<|message_model|>get_time<|content_invoke_tool_json|>"
                                       "{\"name\":\"get_time\",\"args\":{\"tz\":\"CET\"}}"
                                       "<|end_message|>") == 1,
                "inkling: its thinking block and parallel calls");
    free(par);
    test_qwen_xml_grammar();
    /* Harmony: analysis first, the recipient in either header; the call
     * is the last message (<|call|> ends the reply). */
    char *hm = tool_grammar(TOOL_FMT_HARMONY, TOOLS, NULL, 1, 0, err, sizeof(err));
    TEST_ASSERT(hm && grammar_matches(hm, "<|channel|>analysis<|message|>Paris: call it.<|end|>"
                                          "<|start|>assistant to=functions.get_weather"
                                          "<|channel|>commentary json<|message|>{\"location\": "
                                          "\"Paris\"}") == 1,
                "harmony: analysis, then the recipient in the role header");
    TEST_ASSERT(hm && grammar_matches(hm, "<|channel|>final<|message|>Sunny.") == 0 &&
                grammar_matches(hm, "<|channel|>analysis<|message|>a <|end|> b<|end|>"
                                    "<|start|>assistant<|channel|>commentary to=functions.get_time"
                                    "<|message|>{\"tz\": \"CET\"}") == 0,
                "harmony: no final answer, and analysis ends at its first <|end|>");
    free(hm);
    char *g4 = tool_grammar(TOOL_FMT_GEMMA4, TOOLS, NULL, 0, 0, err, sizeof(err));
    TEST_ASSERT(g4 && grammar_matches(g4, "<|tool_call>call:get_time{}<tool_call|>") == 0 &&
                grammar_matches(g4, "<|tool_call>call:get_weather{unit:<|\"|>celsius<|\"|>}"
                                    "<tool_call|>") == 0,
                "gemma4: a call without a required key is refused");
    TEST_ASSERT(g4 && grammar_matches(g4, "<|tool_call>call:get_weather{location:<|\"|>Paris<|\"|>,"
                                          "unit:<|\"|>celsius<|\"|>}<tool_call|>") == 1,
                "gemma4: other keys around the required ones");
    free(g4);
    char *bad = tool_grammar(TOOL_FMT_HERMES, TOOLS, "missing", 0, 0, err, sizeof(err));
    TEST_ASSERT(bad == NULL && strstr(err, "missing"), "named tool not in tools");
    free(bad);
    const char *pat = "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":{\"type\":\"object\","
                      "\"properties\":{\"a\":{\"type\":\"string\",\"pattern\":\"x\"}}}}}]";
    bad = tool_grammar(TOOL_FMT_HERMES, pat, NULL, 0, 0, err, sizeof(err));
    TEST_ASSERT(bad == NULL && strstr(err, "pattern"), "unsupported keyword in parameters is named");
    free(bad);
}

/* Feeds a whole reply `step` bytes at a time through the lazy grammar's
 * watcher, as gen_session does with tokens. Armed, the bytes go to the
 * state one at a time up to the call's end, as the mask admits only text
 * the grammar takes. Returns the times the grammar armed, -1 when an armed
 * state refused a byte, -2 when the reply ended inside a call. */
static int lazy_run(ToolFormat f, const char *tmpl, const char *reply, size_t step, int in_skip) {
    char err[256];
    char *text = tool_grammar_lazy(f, TOOLS, 1, tool_template_bare_calls(f, tmpl), err,
                                   sizeof(err));
    GrammarRef *r = text ? grammar_ref_from_gbnf(text, err, sizeof(err)) : NULL;
    if (!r) { printf("    %s: %s\n", tool_format_name(f), err); return -3; }
    GbnfTrigger trig = tool_grammar_trigger(f, tmpl);
    GbnfLazy lz;
    gbnf_lazy_init(&lz, &trig, in_skip);
    GbnfState *st = NULL;
    int arms = 0;
    for (size_t i = 0, n = strlen(reply); i < n && arms >= 0;) {
        gbnf_lazy_poll(&lz, &st);
        if (st) {
            if (gbnf_state_accept(st, reply + i, 1) != 0) arms = -1;
            i++;
            continue;
        }
        size_t k = n - i < step ? n - i : step;
        int rc = gbnf_lazy_feed(&lz, r->grammar, &st, reply + i, k, err, sizeof(err));
        if (rc < 0) arms = -1;
        else arms += st != NULL;
        i += k;
    }
    gbnf_lazy_poll(&lz, &st);
    if (st && arms >= 0) arms = -2;
    gbnf_state_free(st);
    grammar_ref_release(r);
    return arms;
}

/* Qwen3-Coder's template (bare_calls, row 3-119): the full <function=N>
 * of an offered tool arms the grammar as <tool_call> does, and the call
 * may end with or without </tool_call>. */
static void test_lazy_bare(void) {
    static const char *CODER = "<|im_start|>{{ tools }}";   /* no <think>: bare_calls */
    static const char *QWEN35 = "<|im_start|>{{ tools }}<think>";
    static const char CALL[] = "I'll check.\n<function=get_time>\n<parameter=tz>\nCET\n"
                               "</parameter>\n</function>";
    static const size_t steps[] = { 1, 3, 7 };
    char closed[256], two[512];
    snprintf(closed, sizeof(closed), "%s\n</tool_call> ok", CALL);
    snprintf(two, sizeof(two), "%s\n<tool_call>\n<function=get_weather>\n<parameter=location>\n"
             "Paris\n</parameter>\n</function>\n</tool_call>", closed);
    int ok = 1;
    for (size_t s = 0; s < sizeof(steps) / sizeof(steps[0]); s++) {
        ok &= lazy_run(TOOL_FMT_QWEN_XML, CODER, CALL, steps[s], 0) == 1;
        ok &= lazy_run(TOOL_FMT_QWEN_XML, CODER, closed, steps[s], 0) == 1;
        ok &= lazy_run(TOOL_FMT_QWEN_XML, CODER, two, steps[s], 0) == 2;
        ok &= lazy_run(TOOL_FMT_QWEN_XML, QWEN35, CALL, steps[s], 0) == 0;
    }
    TEST_ASSERT(ok, "qwen-xml bare: <function=N> arms, with or without </tool_call>");
    /* "<function" alone and an unoffered name never arm. */
    ok = 1;
    for (size_t s = 0; s < sizeof(steps) / sizeof(steps[0]); s++)
        ok &= lazy_run(TOOL_FMT_QWEN_XML, CODER, "#include <functional>\n<function=notatool>\n"
                       "<parameter=x>\n1\n</parameter>\n</function>\n", steps[s], 0) == 0;
    TEST_ASSERT(ok, "qwen-xml bare: <functional> and an unoffered name do not arm");
    /* bare_calls changes Qwen XML's grammar only. */
    char e2[256];
    ok = 1;
    for (int f = TOOL_FMT_HERMES; f <= TOOL_FMT_PHI4; f++) {
        if (f == TOOL_FMT_QWEN_XML) continue;
        char *a = tool_grammar_lazy((ToolFormat)f, TOOLS, 1, 0, e2, sizeof(e2));
        char *b = tool_grammar_lazy((ToolFormat)f, TOOLS, 1, 1, e2, sizeof(e2));
        ok &= (!a && !b) || (a && b && strcmp(a, b) == 0);
        free(a);
        free(b);
    }
    TEST_ASSERT(ok, "lazy grammars: bare_calls changes no other format's");
    GbnfTrigger t35 = tool_grammar_trigger(TOOL_FMT_QWEN_XML, QWEN35);
    TEST_ASSERT(t35.alt == NULL && strcmp(t35.word, "<tool_call>") == 0,
                "qwen-xml: a thinking template keeps the one <tool_call> word");
    /* Split in two pieces at every byte of the opener: the watcher holds
     * the partial tail and arms on the piece that completes it. */
    char err[256];
    char *text = tool_grammar_lazy(TOOL_FMT_QWEN_XML, TOOLS, 1, 1, err, sizeof(err));
    GrammarRef *r = text ? grammar_ref_from_gbnf(text, err, sizeof(err)) : NULL;
    TEST_ASSERT(r != NULL, "qwen-xml bare: the lazy grammar compiles");
    if (!r) return;
    GbnfTrigger trig = tool_grammar_trigger(TOOL_FMT_QWEN_XML, CODER);
    const size_t open_end = (size_t)(strstr(CALL, ">\n") + 1 - CALL);
    ok = 1;
    for (size_t k = 1; k < open_end; k++) {
        GbnfLazy lz;
        gbnf_lazy_init(&lz, &trig, 0);
        GbnfState *st = NULL;
        (void)gbnf_lazy_feed(&lz, r->grammar, &st, CALL, k, err, sizeof(err));
        ok &= st == NULL;
        (void)gbnf_lazy_feed(&lz, r->grammar, &st, CALL + k, open_end - k, err, sizeof(err));
        ok &= st != NULL && gbnf_state_accept(st, CALL + open_end, strlen(CALL + open_end)) == 0 &&
              gbnf_state_can_end(st);
        gbnf_state_free(st);
    }
    TEST_ASSERT(ok, "qwen-xml bare: an opener split at every byte arms");
    grammar_ref_release(r);
}

/* tool_choice auto (row 3-108): each format's call is constrained from
 * its marker to its end and the text around it is free; split over any
 * pieces the result is the same. */
static void test_lazy_grammars(void) {
    static const struct { ToolFormat f; const char *reply; int arms; } cases[] = {
        { TOOL_FMT_HERMES, "Let me look. <tool_call>\n{\"name\": \"get_time\", \"arguments\": "
          "{\"tz\": \"CET\"}}\n</tool_call>\n<tool_call>\n{\"name\": \"get_weather\", "
          "\"arguments\": {\"location\": \"Paris\"}}\n</tool_call> Done.", 2 },
        { TOOL_FMT_LLAMA3, "{\"name\": \"get_time\", \"parameters\": {\"tz\": \"CET\"}}", 1 },
        { TOOL_FMT_LLAMA3, "The {\"name\": x} form is JSON.", 0 },
        { TOOL_FMT_MISTRAL, "Sure.[TOOL_CALLS][{\"name\": \"get_time\", \"arguments\": {\"tz\": "
          "\"CET\"}}, {\"name\": \"get_weather\", \"arguments\": {\"location\": \"Paris\"}}]", 1 },
        { TOOL_FMT_MISTRAL_ARGS, "[TOOL_CALLS]get_time[ARGS]{\"tz\": \"CET\"}", 1 },
        { TOOL_FMT_GEMMA4, "Checking.<|tool_call>call:get_time{tz:<|\"|>CET<|\"|>}"
          "<tool_call|>", 1 },
        { TOOL_FMT_QWEN_XML, "<tool_call>\n<function=get_time>\n<parameter=tz>\nCET\n</parameter>\n"
          "</function>\n</tool_call> ok", 1 },
        /* A call without <tool_call> arms nothing where the template does
         * not take one (no bare_calls: Qwen3.5, Qwen4), and its dangling
         * </tool_call> does not stop the next call from arming. */
        { TOOL_FMT_QWEN_XML, "I'll check.\n<function=get_time>\n<parameter=tz>\nCET\n</parameter>\n"
          "</function>\n</tool_call>\n<tool_call>\n<function=get_time>\n<parameter=tz>\nCET\n"
          "</parameter>\n</function>\n</tool_call>", 1 },
        { TOOL_FMT_QWEN_XML, "I'll list them.\n<function=get_time>\n<parameter=tz>\nCET\n"
          "</parameter>\n</function>\n</tool_call>", 0 },
        { TOOL_FMT_GLM, "<tool_call>get_time<arg_key>tz</arg_key><arg_value>CET</arg_value>"
          "</tool_call>", 1 },
        { TOOL_FMT_DEEPSEEK, "Hm.<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>get_time<｜tool▁sep｜>"
          "{\"tz\": \"CET\"}<｜tool▁call▁end｜><｜tool▁calls▁end｜>", 1 },
        { TOOL_FMT_DEEPSEEK, "<｜tool▁calls▁begin｜><｜tool▁call▁begin｜>function<｜tool▁sep｜>get_time"
          "\n```json\n{\"tz\": \"CET\"}\n```<｜tool▁call▁end｜><｜tool▁calls▁end｜>", 1 },
        { TOOL_FMT_KIMI, "<|tool_calls_section_begin|><|tool_call_begin|>functions.get_time:0"
          "<|tool_call_argument_begin|>{\"tz\": \"CET\"}<|tool_call_end|>"
          "<|tool_calls_section_end|>", 1 },
        { TOOL_FMT_HARMONY, "<|channel|>analysis<|message|>Call to=functions.x here.<|end|>"
          "<|start|>assistant to=functions.get_time<|channel|>commentary json<|message|>"
          "{\"tz\": \"CET\"}", 1 },
        { TOOL_FMT_HARMONY, "<|channel|>commentary to=functions.get_time <|constrain|>json"
          "<|message|>"
          "{\"tz\": \"CET\"}", 1 },
        { TOOL_FMT_HARMONY, "<|channel|>final<|message|>It is 21 C.", 0 },
    };
    static const struct { ToolFormat f; const char *reply; int arms; } more[] = {
        { TOOL_FMT_COMMAND_R, "I will check.\nAction:\n```json\n[{\"tool_name\": \"get_time\", "
          "\"parameters\": {\"tz\": \"CET\"}}, {\"tool_name\": \"directly-answer\", "
          "\"parameters\": {}}]\n```", 1 },
        { TOOL_FMT_COMMAND_R, "Action: none needed, it is sunny.", 0 },
        { TOOL_FMT_COMMAND_R7B, "<|START_THINKING|>The time.<|END_THINKING|><|START_ACTION|>["
          "{\"tool_call_id\": \"0\", \"tool_name\": \"get_time\", \"parameters\": "
          "{\"tz\": \"CET\"}}]<|END_ACTION|>", 1 },
        { TOOL_FMT_GRANITE, "Sure. <|tool_call|>[{\"name\": \"get_time\", \"arguments\": "
          "{\"tz\": \"CET\"}}, {\"name\": \"get_weather\", \"arguments\": {\"location\": "
          "\"Paris\"}}]", 1 },
        { TOOL_FMT_PHI4, "<|tool_call|>[{\"name\": \"get_time\", \"arguments\": {\"tz\": "
          "\"CET\"}}]<|/tool_call|>", 1 },
        { TOOL_FMT_LFM2, "Checking. <|tool_call_start|>[get_time(tz='CET'), "
          "get_weather(location=\"Paris\")]<|tool_call_end|> Done.", 1 },
        { TOOL_FMT_LLAMA4, " [get_time(tz=\"CET\")]", 1 },
        { TOOL_FMT_LLAMA4, "<|python_start|>[get_time(tz=\"CET\")]<|python_end|>", 1 },
        { TOOL_FMT_LLAMA4, "[1, 2] are numbers.", 0 },
        { TOOL_FMT_LLAMA4, "It is sunny [see get_time()].", 0 },
        { TOOL_FMT_MINIMAX, "Let me see.<minimax:tool_call>\n<invoke name=\"get_time\">\n"
          "<parameter name=\"tz\">CET</parameter>\n</invoke>\n</minimax:tool_call>", 1 },
        { TOOL_FMT_GIGACHAT, "I will check.<|message_sep|>\n\nfunction call<|role_sep|>\n"
          "{\"name\": \"get_time\", \"arguments\": {\"tz\": \"CET\"}}", 1 },
        { TOOL_FMT_GIGACHAT31, "I will check.<|function_call|>{\"name\": \"get_time\", "
          "\"arguments\": {\"tz\": \"CET\"}}", 1 },
        { TOOL_FMT_DSML, "Checking.\n\n<｜DSML｜function_calls>\n<｜DSML｜invoke name=\"get_time\">\n"
          "<｜DSML｜parameter name=\"tz\" string=\"true\">CET</｜DSML｜parameter>\n"
          "</｜DSML｜invoke>\n</｜DSML｜function_calls>", 1 },
        { TOOL_FMT_DSML4, "<｜DSML｜tool_calls>\n<｜DSML｜invoke name=\"get_time\">\n"
          "<｜DSML｜parameter name=\"tz\" string=\"true\">CET</｜DSML｜parameter>\n"
          "</｜DSML｜invoke>\n</｜DSML｜tool_calls>", 1 },
        /* Every block after the first arms; a text block stays free. */
        { TOOL_FMT_INKLING, "<|content_thinking|>The time.<|end_message|><|message_model|>"
          "get_time<|content_invoke_tool_json|>{\"name\":\"get_time\",\"args\":{\"tz\":"
          "\"CET\"}}<|end_message|><|message_model|><|content_text|>Done.<|end_message|>", 2 },
    };
    static const size_t steps[] = { 1, 3, 7 };
    for (size_t i = 0; i < sizeof(cases) / sizeof(cases[0]); i++) {
        int ok = 1;
        for (size_t s = 0; s < sizeof(steps) / sizeof(steps[0]); s++)
            ok &= lazy_run(cases[i].f, NULL, cases[i].reply, steps[s], 0) == cases[i].arms;
        TEST_ASSERT(ok, tool_format_name(cases[i].f));
    }
    for (size_t i = 0; i < sizeof(more) / sizeof(more[0]); i++) {
        const char *tmpl = more[i].f == TOOL_FMT_COMMAND_R7B ? "<|START_THINKING|>" : NULL;
        int ok = 1;
        for (size_t s = 0; s < sizeof(steps) / sizeof(steps[0]); s++)
            ok &= lazy_run(more[i].f, tmpl, more[i].reply, steps[s], 0) == more[i].arms;
        TEST_ASSERT(ok, tool_format_name(more[i].f));
    }
    test_lazy_bare();
    /* A call written in the reasoning block is not armed; one after it is. */
    static const char *THINK = "<think>maybe <tool_call> here</think>\n<tool_call>\n{\"name\": "
                               "\"get_time\", \"arguments\": {\"tz\": \"CET\"}}\n</tool_call>";
    TEST_ASSERT(lazy_run(TOOL_FMT_HERMES, "<think>", THINK, 1, 0) == 1 &&
                lazy_run(TOOL_FMT_HERMES, "<think>", strstr(THINK, "maybe"), 2, 1) == 1,
                "hermes: not inside the reasoning block");
    /* Once the marker is written the call is constrained; text past it
     * that cannot start a call, in the same piece, leaves it free text. */
    TEST_ASSERT(lazy_run(TOOL_FMT_HERMES, NULL, "I write <tool_call> tags in docs.", 1, 0) == -1 &&
                lazy_run(TOOL_FMT_HERMES, NULL, "I write <tool_call> tags in docs.", 64, 0) == 0,
                "hermes: a marker not followed by a call");
    /* The watcher's cost per token of free text, against a decode step of
     * milliseconds: 4-byte pieces of a long text reply. */
    GbnfTrigger trig = tool_grammar_trigger(TOOL_FMT_HERMES, "<think>");
    GbnfLazy lz;
    gbnf_lazy_init(&lz, &trig, 0);
    GbnfState *st = NULL;
    const int pieces = 1000000;
    int64_t t0 = xtc_clock_mono();
    for (int i = 0; i < pieces; i++) (void)gbnf_lazy_feed(&lz, NULL, &st, "the ", 4, NULL, 0);
    double ns = (double)(xtc_clock_mono() - t0) / pieces;
    printf("    watcher: %.1f ns per 4-byte token of free text\n", ns);
    TEST_ASSERT(st == NULL, "watcher: free text never arms");
}

/* A scripted model for gen_session: a small vocabulary, and logits that
 * rank the tokens of `want` first (each step's next token of it, by
 * text), the tokens of `fallback` second and every other token last.
 * The P-12 reply (w9-agent trial, 2026-12-10): Qwen2.5-1.5B under
 * tool_choice auto copied its template's doubled braces into the call. */
static const char *const SCRIPT_VOCAB[] = {
    "<tool_call>", "</tool_call>", "\n", "{{", "{", "}}}}", "}}", "}", "\"name\"", ": ",
    "\"get_time\"", ", ", "\"arguments\"", "\"tz\"", "\"CET\"", "It is ", "21 C.",
    "<function=", "get_time", ">", "<parameter=", "zone", "tz", "CET", "</parameter>",
    "</function>", "<think>", "</think>", "<eos>",
};
#define SCRIPT_N ((int)(sizeof(SCRIPT_VOCAB) / sizeof(SCRIPT_VOCAB[0])))

typedef struct {
    ToolFormat fmt;                /* the lazy grammar's format; 0: Hermes */
    const char *tmpl;              /* its chat template (bare_calls), or NULL */
    const GbnfGrammar *own;        /* a constraint of the request's own instead, or NULL */
    int think_prompt;              /* the prompt ends by opening <think> */
    const char *want, *fallback;
    size_t at_want, at_fallback;   /* bytes of each written so far */
    char out[512];
    size_t len;
} Script;

static int script_emit(const char *piece, void *ud) {
    Script *s = (Script *)ud;
    size_t n = strlen(piece);
    if (s->len + n < sizeof(s->out)) { memcpy(s->out + s->len, piece, n); s->len += n; }
    s->out[s->len] = '\0';
    return 0;
}

/* The rank a script gives token id at this step: 2 when it continues
 * `want`, 1 when it continues `fallback`, 0 otherwise (EOS ends both). */
static float script_logit(const Script *s, int id) {
    const char *p = SCRIPT_VOCAB[id];
    size_t n = strlen(p);
    if (id == SCRIPT_N - 1) return s->want[s->at_want] ? 0.0f : 2.0f;
    if (strncmp(s->want + s->at_want, p, n) == 0) return 2.0f + (float)n / 100.0f;
    if (strncmp(s->fallback + s->at_fallback, p, n) == 0) return 1.0f + (float)n / 100.0f;
    return 0.0f;
}

/* Runs one reply through gen_session with the lazy grammar on (lazy) or
 * no grammar, greedy, and returns what it wrote in s->out. With ids, each
 * step gen_session_greedy_ok() allows takes the argmax as a device would
 * and hands only the id to gen_session_consume_id(), as the batch core
 * does (row 5-193); returns the steps that went that way. */
static int script_run(Script *s, Tokenizer *t, int lazy, int ids) {
    char err[256];
    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.vocab_size = SCRIPT_N;
    cfg.seq_len = 256;
    cfg.dim = cfg.n_heads = cfg.n_kv_heads = 1;
    cfg.eos_token_id = SCRIPT_N - 1;
    RunState rs;
    memset(&rs, 0, sizeof(rs));
    rs.max_seq_len = cfg.seq_len;
    GenerationParams gp;
    gen_params_default(&gp);
    gp.max_tokens = 64;
    gp.sampler.temperature = 0.0f;
    gp.seed = 1;
    gp.raw_prompt = true;
    static const int prompt[] = { 15, SCRIPT_N - 3 };
    gp.prompt_ids = prompt;
    gp.n_prompt_ids = s->think_prompt ? 2 : 1;
    gp.grammar = s->own;
    GrammarRef *r = NULL;
    if (lazy) {
        const ToolFormat f = s->fmt ? s->fmt : TOOL_FMT_HERMES;
        char *text = tool_grammar_lazy(f, TOOLS, 1, tool_template_bare_calls(f, s->tmpl), err,
                                       sizeof(err));
        r = grammar_ref_from_gbnf(text, err, sizeof(err));
        TEST_ASSERT(r != NULL, "lazy grammar compiles");
        if (!r) return 0;
        gp.grammar = r->grammar;
        gp.grammar_trigger = tool_grammar_trigger(f, s->tmpl);
    }
    s->len = 0;
    s->out[0] = '\0';
    s->at_want = s->at_fallback = 0;
    GenSession g;
    float lg[SCRIPT_N];
    int n_ids = 0;
    if (gen_session_begin(&g, &cfg, NULL, &rs, NULL, t, NULL, "", &gp, script_emit, s) == 0) {
        int tok, pos;
        while (gen_session_input(&g, &tok, &pos)) {
            /* The script follows what the reply wrote: the scores are
             * for the text after it, along each script as far as it
             * still agrees. */
            size_t w = strncmp(s->want, s->out, s->len) == 0 ? s->len : strlen(s->want);
            size_t f = strncmp(s->fallback, s->out, s->len) == 0 ? s->len : strlen(s->fallback);
            s->at_want = w < strlen(s->want) ? w : strlen(s->want);
            s->at_fallback = f < strlen(s->fallback) ? f : strlen(s->fallback);
            for (int i = 0; i < SCRIPT_N; i++) lg[i] = script_logit(s, i);
            if (ids && gen_session_greedy_ok(&g)) {
                n_ids++;
                gen_session_consume_id(&g, sample_argmax(lg, SCRIPT_N));
            } else {
                gen_session_consume(&g, lg);
            }
        }
    }
    gen_session_end(&g);
    grammar_ref_release(r);
    return n_ids;
}

static void test_lazy_session(void) {
    Tokenizer t;
    memset(&t, 0, sizeof(t));
    t.vocab = (char **)calloc(SCRIPT_N, sizeof(char *));
    for (int i = 0; i < SCRIPT_N; i++) t.vocab[i] = strdup(SCRIPT_VOCAB[i]);
    t.vocab_size = SCRIPT_N;
    t.bos_token_id = -1;
    t.eos_token_id = SCRIPT_N - 1;
    t.eos_list[0] = SCRIPT_N - 1;
    t.n_eos = 1;
    t.vocab_type = TN_VOCAB_BPE;
    Script s;
    memset(&s, 0, sizeof(s));
    s.want = "<tool_call>\n{{\"name\": \"get_time\", \"arguments\": {{\"tz\": \"CET\"}}}}\n"
             "</tool_call>";
    s.fallback = "<tool_call>\n{\"name\": \"get_time\", \"arguments\": {\"tz\": \"CET\"}}\n"
                 "</tool_call>";
    script_run(&s, &t, 0, 0);
    TEST_ASSERT(strcmp(s.out, s.want) == 0,
                "no grammar: the doubled braces as the model wrote them");
    script_run(&s, &t, 1, 0);
    ToolStream ts;
    tool_stream_init(&ts, TOOL_FMT_HERMES, 7);
    tool_stream_feed(&ts, s.out, s.len);
    tool_stream_finish(&ts);
    char *content = tool_stream_take_content(&ts);
    TEST_ASSERT(ts.n_calls == 1 && strcmp(ts.calls[0].name, "get_time") == 0 &&
                strcmp(ts.calls[0].arguments, "{\"tz\":\"CET\"}") == 0 && !content,
                "auto: the doubled-brace call comes out as a parsed call");
    if (ts.n_calls != 1) printf("    wrote: %s\n", s.out);
    free(content);
    tool_stream_free(&ts);
    /* A reply with no call: the same bytes with the grammar on and off. */
    s.want = "It is 21 C.";
    s.fallback = "";
    char off[sizeof(s.out)];
    script_run(&s, &t, 0, 0);
    memcpy(off, s.out, sizeof(off));
    script_run(&s, &t, 1, 0);
    TEST_ASSERT(strcmp(off, s.out) == 0 && strcmp(off, "It is 21 C.") == 0,
                "auto: a text reply is unchanged by the lazy grammar");
    /* With the device's argmax (row 5-193): the text before the call and
     * the marker's token go the id path, the watcher arms on that token,
     * and every step the grammar is armed for samples on the host under
     * it, so the reply is the host-only reply byte for byte. */
    s.want = "It is 21 C.\n<tool_call>\n{{\"name\": \"get_time\", \"arguments\": "
             "{{\"tz\": \"CET\"}}}}\n</tool_call>";
    s.fallback = "It is 21 C.\n<tool_call>\n{\"name\": \"get_time\", \"arguments\": "
                 "{\"tz\": \"CET\"}}\n</tool_call>";
    script_run(&s, &t, 1, 0);
    memcpy(off, s.out, sizeof(off));
    int n_ids = script_run(&s, &t, 1, 1);
    tool_stream_init(&ts, TOOL_FMT_HERMES, 7);
    tool_stream_feed(&ts, s.out, s.len);
    tool_stream_finish(&ts);
    content = tool_stream_take_content(&ts);
    TEST_ASSERT(n_ids >= 4 && strcmp(off, s.out) == 0 && ts.n_calls == 1 &&
                strcmp(ts.calls[0].arguments, "{\"tz\":\"CET\"}") == 0 && content &&
                strncmp(content, "It is 21 C.", 11) == 0,
                "auto, device argmax: the text takes ids, the armed call the grammar");
    if (ts.n_calls != 1) printf("    ids %d, wrote: %s\n", n_ids, s.out);
    free(content);
    tool_stream_free(&ts);
    /* The same with Qwen3-Coder's call without <tool_call> (row 3-119): the
     * step that takes the opener's ">" arms the grammar, which turns the
     * model's unoffered parameter into the schema's. */
    s.fmt = TOOL_FMT_QWEN_XML;
    s.tmpl = "<|im_start|>{{ tools }}";
    s.want = "It is 21 C.\n<function=get_time>\n<parameter=zone>\nCET\n</parameter>\n</function>";
    s.fallback = "It is 21 C.\n<function=get_time>\n<parameter=tz>\nCET\n</parameter>\n"
                 "</function>";
    script_run(&s, &t, 1, 0);
    memcpy(off, s.out, sizeof(off));
    n_ids = script_run(&s, &t, 1, 1);
    tool_stream_init(&ts, TOOL_FMT_QWEN_XML, 7);
    ts.bare_calls = 1;
    TEST_ASSERT(tool_stream_set_tools(&ts, TOOLS) == 0, "qwen-xml bare: tools set");
    tool_stream_feed(&ts, s.out, s.len);
    tool_stream_finish(&ts);
    content = tool_stream_take_content(&ts);
    TEST_ASSERT(n_ids >= 4 && strcmp(off, s.out) == 0 && ts.n_calls == 1 &&
                strcmp(ts.calls[0].arguments, "{\"tz\":\"CET\"}") == 0 && content &&
                strncmp(content, "It is 21 C.", 11) == 0,
                "auto, device argmax: a bare <function=N> call takes the grammar");
    if (ts.n_calls != 1) printf("    ids %d, wrote: %s\n", n_ids, s.out);
    free(content);
    tool_stream_free(&ts);
    /* A constraint of the request's own (here a choice) under a prompt that
     * opened <think>: the reply thinks freely, and the answer after
     * </think> is the constrained one. */
    char err[128];
    GrammarRef *own = grammar_ref_from_choices("[\"CET\", \"tz\"]", err, sizeof(err));
    TEST_ASSERT(own != NULL, "a choice compiles");
    memset(&s, 0, sizeof(s));
    s.own = own ? own->grammar : NULL;
    s.think_prompt = 1;
    s.want = "It is 21 C.</think>CET";
    s.fallback = "";
    script_run(&s, &t, 0, 0);
    TEST_ASSERT(strcmp(s.out, s.want) == 0,
                "a choice after the <think> the prompt opened: free reasoning, then the choice");
    if (strcmp(s.out, s.want) != 0) printf("    wrote: %s\n", s.out);
    grammar_ref_release(own);
    tokenizer_free(&t);
}

static void test_detect(void) {
    TEST_ASSERT(tool_format_detect("...<tool_call>\\n...", NULL) == TOOL_FMT_HERMES, "detect hermes");
    TEST_ASSERT(tool_format_detect("<|start_header_id|>{{ '\"parameters\": ' }}", NULL) == TOOL_FMT_LLAMA3,
                "detect llama3");
    TEST_ASSERT(tool_format_detect("[AVAILABLE_TOOLS][TOOL_CALLS][", NULL) == TOOL_FMT_MISTRAL, "detect mistral");
    TEST_ASSERT(tool_format_detect("[TOOL_CALLS]{{ name }}[ARGS]", NULL) == TOOL_FMT_MISTRAL_ARGS,
                "detect mistral args");
    TEST_ASSERT(tool_format_detect("{{- '<|tool_call>call:' + function['name'] + '{' -}}", NULL) ==
                TOOL_FMT_GEMMA4, "detect gemma4");
    /* Mistral-7B v0.3's GGUF template (bartowski) never reads tools. */
    TEST_ASSERT(!tool_template_reads_tools("{{ bos_token }}{% for message in messages %}[INST] "
                                           "{{ message['content'] }} [/INST]{% endfor %}"),
                "a template without tools");
    TEST_ASSERT(!tool_template_reads_tools("{{ toolset }} {{ my_tools }}") && !tool_template_reads_tools(NULL),
                "tools only as a word");
    TEST_ASSERT(tool_template_reads_tools("{%- if tools is not none %}") &&
                tool_template_reads_tools("{{ tools|tojson }}"), "a template that reads tools");
    /* The families' own templates: the Qwen XML ones, and Hermes JSON ones
     * that name <tool_call> but not <function=. */
    static const struct { const char *file; ToolFormat f; } fam[] = {
        { "tests/assets/chat_templates/Qwen3.5-4B.jinja", TOOL_FMT_QWEN_XML },
        { "tests/assets/chat_templates/Qwen3-Coder.jinja", TOOL_FMT_QWEN_XML },
        { "tests/assets/tool_templates/Qwen4-35B-A3B.jinja", TOOL_FMT_QWEN_XML },
        { "tests/assets/chat_templates/NVIDIA-Nemotron-3-Nano-30B-A3B-BF16.jinja",
          TOOL_FMT_QWEN_XML },
        { "tests/assets/chat_templates/StepFun3.5-Flash.jinja", TOOL_FMT_QWEN_XML },
        { "tests/assets/chat_templates/Qwen-Qwen3-0.6B.jinja", TOOL_FMT_HERMES },
        { "tests/assets/chat_templates/Qwen-Qwen2.5-7B-Instruct.jinja", TOOL_FMT_HERMES },
        { "tests/assets/chat_templates/ibm-granite-granite-4.0.jinja", TOOL_FMT_HERMES },
        { "tests/assets/chat_templates/openai-gpt-oss-120b.jinja", TOOL_FMT_HARMONY },
        { "tests/assets/chat_templates/deepseek-ai-DeepSeek-V3.1.jinja", TOOL_FMT_DEEPSEEK },
        { "tests/assets/chat_templates/deepseek-ai-DeepSeek-R1-Distill-Qwen-32B.jinja",
          TOOL_FMT_DEEPSEEK },
        { "tests/assets/chat_templates/Kimi-K2-Instruct.jinja", TOOL_FMT_KIMI },
        { "tests/assets/chat_templates/Kimi-K2-Thinking.jinja", TOOL_FMT_KIMI },
        { "tests/assets/chat_templates/GLM-4.6.jinja", TOOL_FMT_GLM },
        { "tests/assets/chat_templates/GLM-4.7-Flash.jinja", TOOL_FMT_GLM },
        { "tests/assets/chat_templates/CohereForAI-c4ai-command-r-plus-tool_use.jinja",
          TOOL_FMT_COMMAND_R },
        { "tests/assets/chat_templates/CohereForAI-c4ai-command-r7b-12-2024-tool_use.jinja",
          TOOL_FMT_COMMAND_R7B },
        { "tests/assets/chat_templates/Cohere2MoE.jinja", TOOL_FMT_COMMAND_R7B },
        { "tests/assets/chat_templates/ibm-granite-granite-3.3-2B-Instruct.jinja",
          TOOL_FMT_GRANITE },
        { "tests/assets/tool_templates/LFM2-1.2B.jinja", TOOL_FMT_LFM2 },
        { "tests/assets/chat_templates/LFM2-8B-A1B.jinja", TOOL_FMT_LFM2 },
        { "tests/assets/chat_templates/LFM2.5-8B-A1B.jinja", TOOL_FMT_LFM2 },
        { "tests/assets/chat_templates/LFM2.5-Instruct.jinja", TOOL_FMT_LFM2 },
        { "tests/assets/chat_templates/LFM3.jinja", TOOL_FMT_QWEN_XML },
        { "tests/assets/tool_templates/Llama-4-Scout-17B-16E-Instruct.jinja", TOOL_FMT_LLAMA4 },
        { "tests/assets/chat_templates/MiniMax-M2.jinja", TOOL_FMT_MINIMAX },
        { "tests/assets/chat_templates/GigaChat3-10B-A1.8B.jinja", TOOL_FMT_GIGACHAT },
        { "tests/assets/chat_templates/GigaChat3.1-10B-A1.8B.jinja", TOOL_FMT_GIGACHAT31 },
        { "tests/assets/chat_templates/deepseek-ai-DeepSeek-V3.2.jinja", TOOL_FMT_DSML },
        { "tests/assets/chat_templates/deepseek-ai-DeepSeek-V4.jinja", TOOL_FMT_DSML4 },
        { "tests/assets/chat_templates/deepseek-ai-DeepSeek-V4-Flash-0731.jinja", TOOL_FMT_DSML4 },
        { "tests/assets/tool_templates/Phi-4-mini-instruct.jinja", TOOL_FMT_PHI4 },
        { "tests/assets/tool_templates/Inkling-2-Mini.jinja", TOOL_FMT_INKLING },
    };
    for (size_t i = 0; i < sizeof(fam) / sizeof(fam[0]); i++) {
        FILE *f = fopen(fam[i].file, "rb");
        static char t[65536];
        size_t n = f ? fread(t, 1, sizeof(t) - 1, f) : 0;
        if (f) fclose(f);
        t[n] = '\0';
        TEST_ASSERT(n > 0 && tool_format_detect(t, NULL) == fam[i].f, fam[i].file);
        /* Only Qwen3-Coder's template (it never thinks) takes a bare call. */
        int coder = strstr(fam[i].file, "Qwen3-Coder") != NULL;
        TEST_ASSERT(tool_template_bare_calls(fam[i].f, t) == coder, fam[i].file);
    }
}

int main(void) {
    printf("=== tool calls ===\n");
    RUN_TEST(test_hermes);
    RUN_TEST(test_llama3);
    RUN_TEST(test_mistral);
    RUN_TEST(test_gemma4);
    RUN_TEST(test_qwen_xml);
    RUN_TEST(test_harmony);
    RUN_TEST(test_deepseek);
    RUN_TEST(test_kimi);
    RUN_TEST(test_glm);
    RUN_TEST(test_command_r);
    RUN_TEST(test_granite);
    RUN_TEST(test_phi4);
    RUN_TEST(test_pythonic);
    RUN_TEST(test_minimax);
    RUN_TEST(test_gigachat);
    RUN_TEST(test_dsml);
    RUN_TEST(test_inkling);
    RUN_TEST(test_ids_and_json);
    RUN_TEST(test_normalize);
    RUN_TEST(test_grammars);
    RUN_TEST(test_lazy_grammars);
    RUN_TEST(test_lazy_session);
    RUN_TEST(test_detect);
    TEST_SUMMARY();
}
