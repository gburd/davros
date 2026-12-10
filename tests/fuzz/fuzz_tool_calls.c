/*
 * tests/fuzz/fuzz_tool_calls.c — the tool-call parsers that split a model's
 * reply into content, reasoning and calls (row 1-21).
 *
 * A reply is model output, and the model follows the request: a prompt
 * can make it write any text, so these parsers see untrusted bytes. The
 * input's first byte picks the format (every ToolFormat, TOOL_FMT_HERMES
 * to TOOL_FMT_PHI4: Hermes, Llama 3 with its <|python_tag|> calls, Mistral
 * in both forms, Gemma 4, Qwen XML, harmony, DeepSeek, Kimi, GLM,
 * Command-R, Granite, the pythonic LFM2 and Llama 4 forms, MiniMax,
 * GigaChat, DeepSeek's DSML and Phi-4); the second byte the piece size the
 * reply arrives in, whether reasoning is kept apart and whether calls are
 * off (harmony with no tools offered), as http_server.c sets a ToolStream
 * up. The rest is the reply. The reasoning splitter
 * (api/reasoning_split.h) gets the same reply.
 *
 * Checked: every call's arguments are JSON, the calls render as a JSON
 * array (tool_calls_json), and the content, reasoning and calls do not
 * depend on how the reply was split into pieces (test_tool_calls.c holds
 * the parsers to that for its cases).
 */
#include "api/json_value.h"
#include "api/reasoning_split.h"
#include "api/tool_calls.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_NAME "tool_calls"

/* The tools of the request; QWEN_XML and GLM type their values by them. */
static const char *const TOOLS =
    "[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"parameters\":"
    "{\"type\":\"object\",\"properties\":{\"location\":{\"type\":\"string\"},"
    "\"days\":{\"type\":\"integer\"},\"metric\":{\"type\":\"boolean\"},"
    "\"tags\":{\"type\":\"array\",\"items\":{\"type\":\"string\"}}}}}},"
    "{\"type\":\"function\",\"function\":{\"name\":\"search\",\"parameters\":"
    "{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}}}]";

typedef struct {
    char  *text;
    size_t len, cap;
} Acc;

static void acc_take(Acc *a, char *s) {
    if (!s) return;
    size_t n = strlen(s);
    if (a->len + n + 1 > a->cap) {
        a->cap = (a->len + n + 1) * 2;
        a->text = (char *)realloc(a->text, a->cap);
        if (!a->text) abort();
    }
    memcpy(a->text + a->len, s, n + 1);
    a->len += n;
    free(s);
}

/* Streams the reply through a ToolStream set up as http_server.c does,
 * `step` bytes a piece (0: whole). Returns a digest of what came out. */
static char *stream(ToolFormat f, int keep, int calls_off, const char *reply, size_t n,
                    size_t step) {
    ToolStream ts;
    tool_stream_init(&ts, f, 7);
    ts.keep_reasoning = keep;
    ts.calls_off = calls_off;
    if (tool_stream_set_tools(&ts, TOOLS) != 0) abort();
    Acc content = { 0 }, reason = { 0 };
    for (size_t i = 0; i < n;) {
        size_t k = step ? (n - i < step ? n - i : step) : n;
        tool_stream_feed(&ts, reply + i, k);
        i += k;
        acc_take(&reason, tool_stream_take_reasoning(&ts));
        acc_take(&content, tool_stream_take_content(&ts));
    }
    tool_stream_finish(&ts);
    acc_take(&reason, tool_stream_take_reasoning(&ts));
    acc_take(&content, tool_stream_take_content(&ts));
    for (int i = 0; i < ts.n_calls; i++) {
        const char *args = ts.calls[i].arguments;
        JsonValue *v = args ? json_value_parse(args, strlen(args), NULL, NULL, 0) : NULL;
        if (!v) {
            fprintf(stderr, "call %d (%s): arguments are not JSON\n", i, ts.calls[i].name);
            abort();
        }
        json_value_free(v);
    }
    char *calls = tool_calls_json(ts.calls, 0, ts.n_calls, 0);
    JsonValue *cv = calls ? json_value_parse(calls, strlen(calls), NULL, NULL, 0) : NULL;
    if (calls && !cv) abort();   /* tool_calls_json wrote text that is not JSON */
    json_value_free(cv);
    /* The ids are drawn from the seed in call order, so they compare too. */
    Acc all = { 0 };
    acc_take(&all, calls);
    acc_take(&all, strdup("\n--content--\n"));
    if (content.text) acc_take(&all, strdup(content.text));
    acc_take(&all, strdup("\n--reasoning--\n"));
    if (reason.text) acc_take(&all, strdup(reason.text));
    free(content.text);
    free(reason.text);
    tool_stream_free(&ts);
    return all.text;
}

/* The <think> splitter of reasoning_format deepseek. */
static void split_reasoning(const char *reply, size_t n, size_t step, int open) {
    ReasonSplit rs;
    reason_split_init(&rs, open);
    for (size_t i = 0; i < n;) {
        size_t k = step ? (n - i < step ? n - i : step) : n;
        reason_split_feed(&rs, reply + i, k);
        i += k;
        free(reason_split_take_reasoning(&rs));
        free(reason_split_take_content(&rs));
    }
    reason_split_finish(&rs);
    free(reason_split_take_reasoning(&rs));
    free(reason_split_take_content(&rs));
    reason_split_free(&rs);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    if (size < 2) return 0;
    const int n_formats = TOOL_FMT_PHI4 - TOOL_FMT_HERMES + 1;
    const ToolFormat f = (ToolFormat)(TOOL_FMT_HERMES + data[0] % n_formats);
    const size_t step = 1 + (data[1] & 15);
    const int keep = (data[1] >> 4) & 1;
    const int calls_off = f == TOOL_FMT_HARMONY && ((data[1] >> 5) & 1);
    /* A reply never holds a NUL byte: the engine hands text to the server
     * as NUL-terminated pieces (chat_out_pieces), so they are dropped. */
    char *reply = (char *)malloc(size - 1);
    if (!reply) return 0;
    size_t n = 0;
    for (size_t i = 2; i < size; i++)
        if (data[i]) reply[n++] = (char)data[i];
    reply[n] = '\0';
    char *whole = stream(f, keep, calls_off, reply, n, 0);
    char *split = stream(f, keep, calls_off, reply, n, step);
    if (strcmp(whole ? whole : "", split ? split : "") != 0) {
        fprintf(stderr, "format %s: the reply parses differently in pieces of %zu\n"
                        "--- whole:\n%.2000s\n--- in pieces:\n%.2000s\n",
                tool_format_name(f), step, whole ? whole : "", split ? split : "");
        abort();
    }
    free(whole);
    free(split);
    split_reasoning(reply, n, step, keep);
    free(reply);
    return 0;
}

#include "fuzz_main.h"
