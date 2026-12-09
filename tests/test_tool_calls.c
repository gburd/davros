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
#include "test_harness.h"

#include <stdlib.h>
#include <string.h>

typedef struct { const char *name, *args; } Want;

/* Feeds text whole (step 0) or `step` bytes at a time; returns the
 * content seen and checks the calls. tools: tool_stream_set_tools(). */
static void check_split(ToolFormat f, const char *tools, const char *text, size_t step,
                        const char *want_content, const Want *want, int n_want, const char *label) {
    ToolStream ts;
    tool_stream_init(&ts, f, 7);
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
             strlen(ts.calls[i].id) == 9;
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
    static const char *bad[] = {
        "{}", "[{\"type\":\"function\"}]", "[{\"type\":\"code\",\"function\":{\"name\":\"f\"}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"bad name\"}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\"}},{\"type\":\"function\",\"function\":{\"name\":\"f\"}}]",
        "[{\"type\":\"function\",\"function\":{\"name\":\"f\",\"parameters\":3}}]", "[",
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        n = tools_normalize(bad[i], 0, err, sizeof(err));
        TEST_ASSERT(n == NULL && err[0], bad[i]);
        free(n);
    }
    char *m = tool_messages_json("[{\"role\":\"user\",\"content\":\"hi\"},{\"role\":\"assistant\",\"content\":null,"
                                 "\"tool_calls\":[{\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"get_time\","
                                 "\"arguments\":\"{\\\"tz\\\": \\\"CET\\\"}\"}}]},{\"role\":\"tool\",\"tool_call_id\":\"call_1\","
                                 "\"content\":\"12:00\"}]", "Be brief.", err, sizeof(err));
    TEST_ASSERT(m && strstr(m, "\"arguments\":{\"tz\":\"CET\"}") && strncmp(m, "[{\"role\":\"system\"", 17) == 0,
                "history: arguments become JSON, system prompt first");
    free(m);
    /* A tool_calls the template could not render is refused by name. */
    static const char *bad_hist[][2] = {
        { "[{\"role\":\"assistant\",\"tool_calls\":5}]", "messages[0].tool_calls must be an array" },
        { "[{\"role\":\"user\",\"content\":\"x\"},{\"role\":\"assistant\",\"tool_calls\":[{\"function\":"
          "{\"arguments\":\"{}\"}}]}]", "messages[1].tool_calls[0] needs function.name" },
    };
    for (size_t i = 0; i < sizeof(bad_hist) / sizeof(bad_hist[0]); i++) {
        m = tool_messages_json(bad_hist[i][0], NULL, err, sizeof(err));
        TEST_ASSERT(m == NULL && strcmp(err, bad_hist[i][1]) == 0, bad_hist[i][0]);
        if (m || strcmp(err, bad_hist[i][1]) != 0) printf("    got %s\n", m ? m : err);
        free(m);
    }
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
    test_qwen_xml_grammar();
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
    };
    for (size_t i = 0; i < sizeof(fam) / sizeof(fam[0]); i++) {
        FILE *f = fopen(fam[i].file, "rb");
        static char t[65536];
        size_t n = f ? fread(t, 1, sizeof(t) - 1, f) : 0;
        if (f) fclose(f);
        t[n] = '\0';
        TEST_ASSERT(n > 0 && tool_format_detect(t, NULL) == fam[i].f, fam[i].file);
    }
}

int main(void) {
    printf("=== tool calls ===\n");
    RUN_TEST(test_hermes);
    RUN_TEST(test_llama3);
    RUN_TEST(test_mistral);
    RUN_TEST(test_gemma4);
    RUN_TEST(test_qwen_xml);
    RUN_TEST(test_ids_and_json);
    RUN_TEST(test_normalize);
    RUN_TEST(test_grammars);
    RUN_TEST(test_detect);
    TEST_SUMMARY();
}
