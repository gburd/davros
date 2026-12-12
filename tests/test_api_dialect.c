/*
 * test_api_dialect.c — /v1/responses and /v1/messages on the chat path
 * (api/api_dialect.h): the request translations, the reply events in the
 * documented order, and the bounded store behind previous_response_id.
 */
#include "api/api_dialect.h"
#include "api/auth.h"
#include "api/json_value.h"
#include "api/tool_calls.h"
#include "test_harness.h"

#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static JsonValue *parse(const char *s) {
    return s ? json_value_parse(s, strlen(s), NULL, NULL, 0) : NULL;
}

/* The chat body's message `i` field `key` as a string, or "". */
static const char *msg_field(const JsonValue *chat, int i, const char *key) {
    const JsonValue *m = json_value_get(chat, "messages");
    if (!m || m->type != JV_ARR || i >= m->n) return "";
    const JsonValue *v = json_value_get(&m->v[i], key);
    return v && v->type == JV_STR ? v->s : "";
}

static void test_responses_request(void) {
    const char *param = NULL;
    char err[200], prev[64];
    int stream = 0, store = 0;
    char *chat = dialect_responses_to_chat(
        "{\"input\":[{\"role\":\"developer\",\"content\":\"Be brief.\"},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"input_text\",\"text\":\"Weather?\"}]},"
        "{\"type\":\"function_call\",\"call_id\":\"c1\",\"name\":\"w\",\"arguments\":\"{}\"},"
        "{\"type\":\"function_call_output\",\"call_id\":\"c1\",\"output\":\"sunny\"}],"
        "\"instructions\":\"You are davros.\",\"max_output_tokens\":7,\"stream\":true,"
        "\"tools\":[{\"type\":\"function\",\"name\":\"w\",\"parameters\":{\"type\":\"object\"},"
        "\"strict\":true}],\"tool_choice\":\"required\","
        "\"text\":{\"format\":{\"type\":\"json_object\"}},"
        "\"chat_template_kwargs\":{\"enable_thinking\":false},\"top_k\":5,\"speculative\":true,\"min_tokens\":1}",
        NULL, &stream, &store, prev, sizeof(prev), &param, err, sizeof(err));
    JsonValue *c = parse(chat);
    TEST_ASSERT(c != NULL, "responses: a chat body");
    TEST_ASSERT(stream && store && prev[0] == '\0', "responses: stream, store by default, no previous id");
    TEST_ASSERT(strcmp(msg_field(c, 0, "role"), "system") == 0 &&
                strcmp(msg_field(c, 0, "content"), "You are davros.") == 0, "instructions -> system first");
    TEST_ASSERT(strcmp(msg_field(c, 1, "role"), "system") == 0, "developer -> system");
    TEST_ASSERT(strcmp(msg_field(c, 2, "content"), "Weather?") == 0, "input_text parts -> content");
    const JsonValue *m = json_value_get(c, "messages");
    const JsonValue *calls = m && m->n > 3 ? json_value_get(&m->v[3], "tool_calls") : NULL;
    TEST_ASSERT(calls && calls->type == JV_ARR && calls->n == 1, "function_call -> an assistant tool call");
    TEST_ASSERT(strcmp(msg_field(c, 4, "role"), "tool") == 0 && strcmp(msg_field(c, 4, "tool_call_id"), "c1") == 0 &&
                strcmp(msg_field(c, 4, "content"), "sunny") == 0, "function_call_output -> a tool message");
    const JsonValue *mt = json_value_get(c, "max_tokens");
    TEST_ASSERT(mt && mt->type == JV_NUM && strcmp(mt->s, "7") == 0, "max_output_tokens -> max_tokens");
    const JsonValue *tools = json_value_get(c, "tools");
    TEST_ASSERT(tools && tools->n == 1 && json_value_is_str(json_value_get(json_value_get(&tools->v[0], "function"),
                                                                            "name"), "w"), "flat tool -> chat tool");
    char *ct = json_value_dump(tools);
    TEST_ASSERT(ct && tools_strict(ct), "a flat tool's strict -> the chat tool's (row 3-124)");
    free(ct);
    TEST_ASSERT(json_value_is_str(json_value_get(c, "tool_choice"), "required"), "tool_choice passes");
    TEST_ASSERT(json_value_is_str(json_value_get(json_value_get(c, "response_format"), "type"), "json_object"),
                "text.format -> response_format");
    TEST_ASSERT(json_value_get(c, "chat_template_kwargs") != NULL, "davros extensions pass through");
    TEST_ASSERT(json_value_get(c, "top_k") && json_value_get(c, "speculative") && json_value_get(c, "min_tokens"),
                "top_k, speculative and min_tokens pass through");
    json_value_free(c);
    free(chat);

    /* previous_response_id: the stored conversation first, without its system message. */
    chat = dialect_responses_to_chat("{\"input\":\"And now?\",\"previous_response_id\":\"resp-1\",\"store\":false}",
                                     "[{\"role\":\"system\",\"content\":\"old\"},{\"role\":\"user\",\"content\":\"Hi\"},"
                                     "{\"role\":\"assistant\",\"content\":\"Hello\"}]",
                                     &stream, &store, prev, sizeof(prev), &param, err, sizeof(err));
    c = parse(chat);
    TEST_ASSERT(c && !store && strcmp(prev, "resp-1") == 0, "previous id and store false read");
    TEST_ASSERT(strcmp(msg_field(c, 0, "content"), "Hi") == 0 && strcmp(msg_field(c, 1, "content"), "Hello") == 0 &&
                strcmp(msg_field(c, 2, "content"), "And now?") == 0, "stored turns, then the new input");
    json_value_free(c);
    free(chat);

    static const char *bad[][2] = {
        { "{\"max_output_tokens\":3}", "input" },
        { "{\"input\":5}", "input" },
        { "{\"input\":\"x\",\"tools\":[{\"type\":\"web_search\"}]}", "tools" },
        { "{\"input\":[{\"type\":\"image_generation_call\"}]}", "input" },
        { "{\"input\":\"x\",\"tool_choice\":\"sometimes\"}", "tool_choice" },
        { "not json", NULL },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        param = NULL;
        chat = dialect_responses_to_chat(bad[i][0], NULL, &stream, &store, prev, sizeof(prev), &param, err, sizeof(err));
        int ok = !chat && (bad[i][1] ? param && strcmp(param, bad[i][1]) == 0 : param == NULL);
        if (!ok) printf("    %s: param %s err %s\n", bad[i][0], param ? param : "(none)", err);
        TEST_ASSERT(ok, bad[i][0]);
        free(chat);
    }
}

static void test_messages_request(void) {
    const char *param = NULL;
    char err[200];
    int stream = 0;
    char *chat = dialect_messages_to_chat(
        "{\"max_tokens\":9,\"system\":[{\"type\":\"text\",\"text\":\"Sys.\"}],\"stop_sequences\":[\"END\"],"
        "\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},"
        "{\"role\":\"assistant\",\"content\":[{\"type\":\"text\",\"text\":\"Checking.\"},"
        "{\"type\":\"tool_use\",\"id\":\"tu1\",\"name\":\"w\",\"input\":{\"city\":\"Paris\"}}]},"
        "{\"role\":\"user\",\"content\":[{\"type\":\"tool_result\",\"tool_use_id\":\"tu1\","
        "\"content\":[{\"type\":\"text\",\"text\":\"sunny\"}]}]}],"
        "\"tools\":[{\"name\":\"w\",\"input_schema\":{\"type\":\"object\"}}],\"tool_choice\":{\"type\":\"tool\",\"name\":\"w\"},"
        "\"model\":\"base:alpha\",\"lora\":\"beta\",\"cache_salt\":\"t1\",\"priority\":-1,\"steering\":{\"vector\":null},"
        "\"speculative\":false,\"min_tokens\":2,\"logit_bias\":{\"5\":-100},\"stop_token_ids\":[7]}",
        &stream, &param, err, sizeof(err));
    JsonValue *c = parse(chat);
    TEST_ASSERT(c && !stream, "messages: a chat body");
    TEST_ASSERT(strcmp(msg_field(c, 0, "content"), "Sys.") == 0, "system blocks -> system message");
    TEST_ASSERT(strcmp(msg_field(c, 2, "content"), "Checking.") == 0, "text before a tool_use keeps its place");
    const JsonValue *m = json_value_get(c, "messages");
    const JsonValue *call = m && m->n > 3 ? json_value_get(&m->v[3], "tool_calls") : NULL;
    const JsonValue *fn = call && call->n ? json_value_get(&call->v[0], "function") : NULL;
    TEST_ASSERT(fn && json_value_is_str(json_value_get(fn, "arguments"), "{\"city\":\"Paris\"}"),
                "tool_use input -> arguments as JSON text");
    TEST_ASSERT(strcmp(msg_field(c, 4, "role"), "tool") == 0 && strcmp(msg_field(c, 4, "content"), "sunny") == 0,
                "tool_result -> a tool message");
    TEST_ASSERT(json_value_get(c, "stop") != NULL, "stop_sequences -> stop");
    TEST_ASSERT(json_value_is_str(json_value_get(c, "model"), "base:alpha") &&
                json_value_is_str(json_value_get(c, "lora"), "beta") &&
                json_value_is_str(json_value_get(c, "cache_salt"), "t1") &&
                json_value_get(c, "priority") && json_value_get(c, "steering"),
                "model, lora, cache_salt, priority and steering carry over");
    TEST_ASSERT(json_value_get(c, "speculative") && json_value_get(c, "min_tokens") &&
                json_value_get(c, "logit_bias") && json_value_get(c, "stop_token_ids"),
                "speculative, min_tokens, logit_bias and stop_token_ids carry over");
    const JsonValue *tc = json_value_get(c, "tool_choice");
    TEST_ASSERT(tc && json_value_is_str(json_value_get(json_value_get(tc, "function"), "name"), "w"),
                "tool_choice tool -> a named function");
    json_value_free(c);
    free(chat);
    chat = dialect_messages_to_chat("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}]}", &stream, &param, err,
                                    sizeof(err));
    TEST_ASSERT(!chat && param && strcmp(param, "max_tokens") == 0, "max_tokens is required");
    free(chat);
    chat = dialect_messages_to_chat("{\"max_tokens\":3,\"messages\":[{\"role\":\"system\",\"content\":\"x\"}]}",
                                    &stream, &param, err, sizeof(err));
    TEST_ASSERT(!chat && param && strcmp(param, "messages") == 0, "role system inside messages is refused");
    free(chat);
    /* count_tokens (row 3-109): the same body without max_tokens. */
    chat = dialect_count_tokens_to_chat("{\"messages\":[{\"role\":\"user\",\"content\":\"x\"}],"
                                        "\"stream\":true}", &param, err, sizeof(err));
    c = parse(chat);
    TEST_ASSERT(c && strcmp(msg_field(c, 0, "content"), "x") == 0 && !json_value_get(c, "stream"),
                "count_tokens: a chat body without max_tokens, never streamed");
    json_value_free(c);
    free(chat);
}

/* The "event: X" names of a stream, in order, as one comma-joined string;
 * also checks that each event's data type matches its name and that the
 * Responses sequence numbers count from 0. */
static void event_names(const char *sse, char *out, size_t n, int *seq_ok) {
    out[0] = '\0';
    *seq_ok = 1;
    int next_seq = 0;
    for (const char *p = strstr(sse, "event: "); p; p = strstr(p + 1, "event: ")) {
        const char *e = strchr(p, '\n');
        size_t len = (size_t)(e - p - 7);
        if (out[0]) strncat(out, ",", n - strlen(out) - 1);
        strncat(out, p + 7, len < n - strlen(out) - 1 ? len : n - strlen(out) - 1);
        const char *data = e + 1 + 6;   /* "data: " */
        const char *dend = strchr(data, '\n');
        JsonValue *v = json_value_parse(data, (size_t)(dend - data), NULL, NULL, 0);
        const JsonValue *t = json_value_get(v, "type");
        if (!t || t->type != JV_STR || strncmp(t->s, p + 7, len) != 0 || t->len != len) *seq_ok = 0;
        const JsonValue *sq = json_value_get(v, "sequence_number");
        if (sq && atoi(sq->s) != next_seq++) *seq_ok = 0;
        json_value_free(v);
    }
}

/* The JSON of one "data: " line starting at p. */
static JsonValue *parse_line(const char *p) {
    const char *e = strchr(p, '\n');
    return json_value_parse(p, e ? (size_t)(e - p) : strlen(p), NULL, NULL, 0);
}

/* Appends part (taken) to *acc. The parts are made one statement at a
 * time: as function arguments their order would be unspecified (gcc
 * evaluates right to left). */
static void append(char **acc, char *part) {
    size_t a = *acc ? strlen(*acc) : 0, b = part ? strlen(part) : 0;
    char *r = (char *)realloc(*acc, a + b + 1);
    if (!r) { free(part); return; }
    memcpy(r + a, part ? part : "", b + 1);
    *acc = r;
    free(part);
}

static void test_reply_events(void) {
    DialectInfo info = { DIALECT_RESPONSES, 1, "resp-x", "m", 1, NULL };
    DialectOut *d = dialect_out_new(&info);
    char *s = NULL;
    append(&s, dialect_out_reasoning(d, "think"));
    append(&s, dialect_out_text(d, "Hi"));
    append(&s, dialect_out_text(d, "!"));
    append(&s, dialect_out_tool_call(d, "c1", "w", "{\"a\":1}"));
    append(&s, dialect_out_end(d, "tool_calls", 5, 3, 0));
    char names[2048];
    int ok;
    event_names(s, names, sizeof(names), &ok);
    const char *want =
        "response.created,response.in_progress,response.output_item.added,response.reasoning_text.delta,"
        "response.reasoning_text.done,response.output_item.done,response.output_item.added,"
        "response.content_part.added,response.output_text.delta,response.output_text.delta,"
        "response.output_text.done,response.content_part.done,response.output_item.done,"
        "response.output_item.added,response.function_call_arguments.delta,response.function_call_arguments.done,"
        "response.output_item.done,response.completed";
    if (strcmp(names, want) != 0) printf("    got %s\n", names);
    TEST_ASSERT(strcmp(names, want) == 0 && ok, "responses: the documented event order, sequence numbers from 0");
    char *msgs = dialect_out_as_messages(d);
    JsonValue *mv = parse(msgs);
    TEST_ASSERT(mv && mv->n == 1 && json_value_is_str(json_value_get(&mv->v[0], "content"), "Hi!") &&
                json_value_get(&mv->v[0], "tool_calls"), "the reply as chat messages for the store");
    json_value_free(mv);
    free(msgs);
    free(s);
    dialect_out_free(d);

    info.dialect = DIALECT_MESSAGES;
    d = dialect_out_new(&info);
    s = NULL;
    append(&s, dialect_out_text(d, "Hi"));
    append(&s, dialect_out_tool_call(d, "tu1", "w", "{}"));
    append(&s, dialect_out_end(d, "tool_calls", 5, 3, 0));
    event_names(s, names, sizeof(names), &ok);
    want = "message_start,content_block_start,content_block_delta,content_block_stop,content_block_start,"
           "content_block_delta,content_block_stop,message_delta,message_stop";
    if (strcmp(names, want) != 0) printf("    got %s\n", names);
    TEST_ASSERT(strcmp(names, want) == 0 && ok, "messages: the documented event order");
    TEST_ASSERT(strstr(s, "\"stop_reason\":\"tool_use\"") != NULL, "tool_calls -> stop_reason tool_use");
    free(s);
    dialect_out_free(d);

    /* Whole bodies. */
    info.stream = 0;
    d = dialect_out_new(&info);
    TEST_ASSERT(dialect_out_text(d, "Hello") == NULL, "whole: nothing to send per part");
    s = dialect_out_end(d, "length", 4, 2, 1);
    JsonValue *v = parse(s);
    TEST_ASSERT(v && json_value_is_str(json_value_get(v, "stop_reason"), "max_tokens") &&
                json_value_get(v, "content")->n == 1, "messages whole: one text block, max_tokens");
    json_value_free(v);
    free(s);
    dialect_out_free(d);
}

/* Review F4: a stream that fails part way ends in its API's own error
 * events, never the chat path's "data: [DONE]". */
static void test_stream_errors(void) {
    DialectInfo info = { DIALECT_RESPONSES, 1, "resp-x", "m", 1, NULL };
    DialectOut *d = dialect_out_new(&info);
    char *s = NULL;
    append(&s, dialect_out_text(d, "Hi"));
    append(&s, dialect_out_error(d, "invalid_request_error", "response_format: too much work", "response_format"));
    char names[1024];
    int ok;
    event_names(s, names, sizeof(names), &ok);
    const char *want = "response.created,response.in_progress,response.output_item.added,"
                       "response.content_part.added,response.output_text.delta,error,response.failed";
    if (strcmp(names, want) != 0) printf("    got %s\n", names);
    TEST_ASSERT(strcmp(names, want) == 0 && ok, "responses: error then response.failed, sequence numbers in order");
    const char *ev = s ? strstr(s, "event: error\ndata: ") : NULL;
    JsonValue *v = ev ? parse_line(ev + 19) : NULL;
    TEST_ASSERT(v && json_value_is_str(json_value_get(v, "param"), "response_format") &&
                json_value_is_str(json_value_get(v, "code"), "server_error") &&
                strstr(json_value_get(v, "message")->s, "too much work"), "responses: the error names its param");
    json_value_free(v);
    const char *fe = s ? strstr(s, "event: response.failed\ndata: ") : NULL;
    v = fe ? parse_line(fe + 29) : NULL;
    const JsonValue *r = json_value_get(v, "response");
    TEST_ASSERT(r && json_value_is_str(json_value_get(r, "status"), "failed") &&
                json_value_get(json_value_get(r, "error"), "message"), "responses: the failed response carries the error");
    json_value_free(v);
    TEST_ASSERT(s && !strstr(s, "[DONE]") && !strstr(s, "data: {\"error\""), "responses: no chat error chunk, no [DONE]");
    free(s);
    dialect_out_free(d);

    info.dialect = DIALECT_MESSAGES;
    d = dialect_out_new(&info);
    s = NULL;
    append(&s, dialect_out_text(d, "Hi"));
    append(&s, dialect_out_error(d, "rate_limit_error", "grammar memory is full; retry the request", NULL));
    event_names(s, names, sizeof(names), &ok);
    want = "message_start,content_block_start,content_block_delta,error";
    if (strcmp(names, want) != 0) printf("    got %s\n", names);
    TEST_ASSERT(strcmp(names, want) == 0 && ok, "messages: the stream ends with event: error");
    ev = s ? strstr(s, "event: error\ndata: ") : NULL;
    v = ev ? parse_line(ev + 19) : NULL;
    TEST_ASSERT(v && json_value_is_str(json_value_get(v, "type"), "error") &&
                json_value_is_str(json_value_get(json_value_get(v, "error"), "type"), "overloaded_error") &&
                json_value_get(json_value_get(v, "error"), "message"),
                "messages: {type: error, error: {type, message}}, a retryable one as overloaded_error");
    json_value_free(v);
    TEST_ASSERT(s && !strstr(s, "[DONE]"), "messages: no [DONE]");
    free(s);
    dialect_out_free(d);
}

static void test_store(void) {
    resp_store_clear();
    char id[32];
    for (int i = 0; i < RESP_STORE_MAX + 10; i++) {
        snprintf(id, sizeof(id), "resp-%d", i);
        resp_store_put(id, NULL, "[]", NULL);
    }
    char *first = resp_store_get("resp-0", NULL), *kept = resp_store_get("resp-10", ""), *last = NULL;
    snprintf(id, sizeof(id), "resp-%d", RESP_STORE_MAX + 9);
    last = resp_store_get(id, NULL);
    TEST_ASSERT(!first && kept && last, "the store keeps the newest RESP_STORE_MAX, oldest dropped");
    free(first); free(kept); free(last);
    /* The byte bound: two halves fit, a third pushes the oldest out. */
    size_t half = RESP_STORE_MAX_BYTES / 2 - 16;
    char *big = (char *)malloc(half + 1);
    memset(big, 'x', half);
    big[half] = '\0';
    resp_store_clear();
    resp_store_put("a", NULL, big, NULL);
    resp_store_put("b", NULL, big, NULL);
    resp_store_put("c", NULL, big, NULL);
    char *a = resp_store_get("a", NULL), *b = resp_store_get("b", NULL), *c = resp_store_get("c", NULL);
    TEST_ASSERT(!a && b && c, "the store stays under RESP_STORE_MAX_BYTES");
    free(a); free(b); free(c);
    free(big);
    resp_store_clear();
}

/* Review F1: a stored conversation is read back only under the API key
 * that stored it; another key's request (or one without a key) gets
 * nothing, as for an unknown id. */
static void test_store_owner(void) {
    AuthConfig auth;
    memset(&auth, 0, sizeof(auth));
    auth.api_key = "k1";
    char k1[65], k2[65], none[65];
    auth_request_owner(&auth, "Bearer k1", k1);
    auth_request_owner(&auth, "Bearer k2", k2);
    auth_request_owner(&auth, NULL, none);
    TEST_ASSERT(strlen(k1) == 64 && strcmp(k1, k2) != 0 && none[0] == '\0', "two keys, two owners");
    auth.api_key = NULL;
    auth_request_owner(&auth, "Bearer k1", none);
    TEST_ASSERT(none[0] == '\0', "no server key: every request owns \"\"");
    resp_store_clear();
    resp_store_put("resp-a", k1, "[{\"role\":\"user\",\"content\":\"secret\"}]", "{\"id\":\"resp-a\"}");
    char *mine = resp_store_get("resp-a", k1), *theirs = resp_store_get("resp-a", k2);
    char *anon = resp_store_get("resp-a", NULL);
    TEST_ASSERT(mine && strstr(mine, "secret"), "the storing key reads its conversation");
    TEST_ASSERT(!theirs && !anon, "another key, or none, does not");
    free(mine); free(theirs); free(anon);
    /* GET /v1/responses/{id}: the response object, under the same owner rule. */
    char *r1 = resp_store_get_response("resp-a", k1), *r2 = resp_store_get_response("resp-a", k2);
    TEST_ASSERT(r1 && strcmp(r1, "{\"id\":\"resp-a\"}") == 0 && !r2, "the response object, to its owner only");
    free(r1); free(r2);
    resp_store_clear();
}

/* Ollama /api/chat: messages with an assistant's tool call and its result
 * named by tool_name, tools, options, format, think, the model's tag. */
static void test_ollama_chat_request(void) {
    const char *param = NULL;
    char err[200];
    OllamaReq oq;
    char *chat = dialect_ollama_to_chat(
        "{\"model\":\"qwen3:latest\",\"messages\":[{\"role\":\"user\",\"content\":\"Weather?\"},"
        "{\"role\":\"assistant\",\"content\":\"\",\"thinking\":\"hmm\",\"tool_calls\":"
        "[{\"function\":{\"name\":\"w\",\"arguments\":{\"city\":\"Oslo\"}}}]},"
        "{\"role\":\"tool\",\"content\":\"cold\",\"tool_name\":\"w\"}],"
        "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"w\","
        "\"parameters\":{\"type\":\"object\"}}}],"
        "\"options\":{\"num_predict\":7,\"temperature\":0,\"top_k\":3,\"seed\":42,"
        "\"stop\":[\"x\"],\"repeat_penalty\":1.1,\"num_ctx\":4096,\"num_gpu\":1},"
        "\"format\":\"json\",\"think\":false,\"keep_alive\":\"5m\"}",
        0, &oq, &param, err, sizeof(err));
    JsonValue *c = parse(chat);
    TEST_ASSERT(c != NULL, "ollama chat: a chat body");
    TEST_ASSERT(oq.stream && !oq.ping && strcmp(oq.model, "qwen3:latest") == 0,
                "streams by default; the model as named");
    TEST_ASSERT(json_value_is_str(json_value_get(c, "model"), "qwen3"), ":latest is the bare name");
    const JsonValue *m = json_value_get(c, "messages");
    const JsonValue *calls = m && m->n > 1 ? json_value_get(&m->v[1], "tool_calls") : NULL;
    const JsonValue *call = calls && calls->n == 1 ? &calls->v[0] : NULL;
    const JsonValue *fn = json_value_get(call, "function");
    TEST_ASSERT(json_value_is_str(json_value_get(fn, "arguments"), "{\"city\":\"Oslo\"}") &&
                json_value_is_str(json_value_get(call, "id"), "call_1_0"),
                "a call's object arguments as JSON text, with an id");
    TEST_ASSERT(strcmp(msg_field(c, 1, "reasoning_content"), "hmm") == 0,
                "thinking -> reasoning_content");
    TEST_ASSERT(strcmp(msg_field(c, 2, "tool_call_id"), "call_1_0") == 0,
                "tool_name finds the call it answers");
    TEST_ASSERT(json_value_get(c, "tools") != NULL, "tools as sent");
    const JsonValue *mt = json_value_get(c, "max_tokens");
    TEST_ASSERT(mt && strcmp(mt->s, "7") == 0 && json_value_get(c, "repetition_penalty") &&
                json_value_get(c, "top_k") && json_value_get(c, "seed") &&
                json_value_get(c, "stop") && !json_value_get(c, "num_ctx"),
                "options: num_predict -> max_tokens, the samplers, runtime ones dropped");
    const JsonValue *rf = json_value_get(c, "response_format");
    TEST_ASSERT(json_value_is_str(json_value_get(rf, "type"), "json_object"),
                "format json -> json_object");
    const JsonValue *kw = json_value_get(c, "chat_template_kwargs");
    const JsonValue *rb = json_value_get(c, "reasoning_budget_tokens");
    TEST_ASSERT(kw && json_value_get(kw, "enable_thinking") && rb && strcmp(rb->s, "0") == 0,
                "think false: enable_thinking false and no reasoning budget");
    const JsonValue *st = json_value_get(c, "stream");
    TEST_ASSERT(st && st->b, "stream on the chat body");
    json_value_free(c);
    free(chat);

    /* A schema format, negative num_predict, a think level, stream off. */
    chat = dialect_ollama_to_chat("{\"model\":\"m\",\"messages\":[{\"role\":\"user\","
                                  "\"content\":\"x\"}],\"format\":{\"type\":\"object\"},"
                                  "\"options\":{\"num_predict\":-1},\"think\":\"high\","
                                  "\"stream\":false}", 0, &oq, &param, err, sizeof(err));
    c = parse(chat);
    rf = json_value_get(c, "response_format");
    TEST_ASSERT(json_value_is_str(json_value_get(rf, "type"), "json_schema") &&
                json_value_get(json_value_get(rf, "json_schema"), "schema"),
                "format schema -> json_schema");
    mt = json_value_get(c, "max_tokens");
    TEST_ASSERT(mt && strcmp(mt->s, "0") == 0,
                "num_predict -1: the context's limit (max_tokens 0)");
    kw = json_value_get(c, "chat_template_kwargs");
    TEST_ASSERT(json_value_is_str(json_value_get(kw, "reasoning_effort"), "high") &&
                json_value_is_str(json_value_get(c, "reasoning_format"), "deepseek"),
                "think level -> reasoning_effort");
    TEST_ASSERT(!oq.stream && !json_value_get(c, "stream"), "stream false");
    json_value_free(c);
    free(chat);

    /* No messages: a load. */
    chat = dialect_ollama_to_chat("{\"model\":\"m\"}", 0, &oq, &param, err, sizeof(err));
    TEST_ASSERT(chat && oq.ping, "no messages: a load");
    free(chat);
}

/* Ollama /api/generate: system and prompt as messages; raw as a
 * completions body; the refused fields. */
static void test_ollama_generate_request(void) {
    const char *param = NULL;
    char err[200];
    OllamaReq oq;
    char *chat = dialect_ollama_to_chat("{\"model\":\"m\",\"prompt\":\"Hi\","
                                        "\"system\":\"Be brief.\"}", 1, &oq, &param, err,
                                        sizeof(err));
    JsonValue *c = parse(chat);
    TEST_ASSERT(c && strcmp(msg_field(c, 0, "role"), "system") == 0 &&
                strcmp(msg_field(c, 1, "content"), "Hi") == 0,
                "generate: system then the prompt as the user's message");
    json_value_free(c);
    free(chat);
    chat = dialect_ollama_to_chat("{\"model\":\"m\",\"prompt\":\"<s>Hi\",\"raw\":true}", 1, &oq,
                                  &param, err, sizeof(err));
    c = parse(chat);
    TEST_ASSERT(oq.raw && json_value_is_str(json_value_get(c, "prompt"), "<s>Hi") &&
                !json_value_get(c, "messages"), "raw: a completions body of the prompt as is");
    json_value_free(c);
    free(chat);
    chat = dialect_ollama_to_chat("{\"model\":\"m\",\"prompt\":\"\"}", 1, &oq, &param, err,
                                  sizeof(err));
    TEST_ASSERT(chat && oq.ping, "an empty prompt: a load");
    free(chat);
    static const char *const bad[][2] = {
        { "{\"prompt\":\"x\",\"images\":[\"aGk=\"]}", "images" },
        { "{\"prompt\":\"x\",\"suffix\":\"y\"}", "suffix" },
        { "{\"prompt\":\"x\",\"template\":\"{{ .Prompt }}\"}", "template" },
        { "{\"prompt\":\"x\",\"context\":[1,2]}", "context" },
        { "{\"prompt\":\"x\",\"options\":{\"typical_p\":0.5}}", "options" },
        { "{\"prompt\":\"x\",\"think\":\"lots\"}", "think" },
        { "{\"prompt\":\"x\",\"format\":\"yaml\"}", "format" },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        param = NULL;
        chat = dialect_ollama_to_chat(bad[i][0], 1, &oq, &param, err, sizeof(err));
        char label[96];
        snprintf(label, sizeof(label), "refused with param %s", bad[i][1]);
        TEST_ASSERT(!chat && param && strcmp(param, bad[i][1]) == 0, label);
        free(chat);
    }
    param = NULL;
    chat = dialect_ollama_to_chat("{\"messages\":[{\"role\":\"user\",\"content\":\"x\","
                                  "\"images\":[\"aGk=\"]}]}", 0, &oq, &param, err, sizeof(err));
    TEST_ASSERT(!chat && param && strcmp(param, "messages") == 0 && strstr(err, "images"),
                "chat: a message's images refused");
    free(chat);
}

/* A string member of v is s, and a boolean member is b. */
static int is_str(const JsonValue *v, const char *key, const char *s) {
    return json_value_is_str(json_value_get(v, key), s);
}

static int is_bool(const JsonValue *v, const char *key, int b) {
    const JsonValue *m = json_value_get(v, key);
    return m && m->type == JV_BOOL && m->b == b;
}

/* A number member of v, as sent, is s. */
static int is_num(const JsonValue *v, const char *key, const char *s) {
    const JsonValue *m = json_value_get(v, key);
    return m && m->type == JV_NUM && strcmp(m->s, s) == 0;
}

/* Ollama replies: NDJSON lines, one JSON object each, done last with the
 * counts and durations; unstreamed, one object with the whole reply. */
static void test_ollama_reply(void) {
    DialectInfo info = { DIALECT_OLLAMA_CHAT, 1, "chatcmpl-x", "qwen3:latest", 1, NULL };
    DialectOut *d = dialect_out_new(&info);
    char *s = NULL;
    TEST_ASSERT(dialect_out_begin(d) == NULL, "NDJSON has no opening events");
    append(&s, dialect_out_reasoning(d, "hm"));
    append(&s, dialect_out_text(d, "Hi"));
    append(&s, dialect_out_tool_call(d, "c1", "w", "{\"a\":1}"));
    dialect_out_timing(d, 3000, 1000, 2000);
    append(&s, dialect_out_end(d, "tool_calls", 5, 3, 2));
    int lines = 0, all_json = 1;
    JsonValue *last = NULL, *first = NULL, *call = NULL;
    for (char *p = s, *nl; p && *p; p = nl + 1) {
        nl = strchr(p, '\n');
        if (!nl) { all_json = 0; break; }
        JsonValue *v = json_value_parse(p, (size_t)(nl - p), NULL, NULL, 0);
        all_json &= v != NULL;
        lines++;
        if (lines == 1) first = v;
        else if (lines == 3) call = v;
        else { json_value_free(last); last = v; }
    }
    TEST_ASSERT(lines == 4 && all_json, "four lines, each one JSON object ending in a newline");
    const JsonValue *fm = json_value_get(first, "message");
    TEST_ASSERT(is_str(fm, "thinking", "hm") && is_bool(first, "done", 0) &&
                is_str(first, "model", "qwen3:latest"),
                "thinking as message.thinking, done false, the model as named");
    const JsonValue *tc = json_value_get(json_value_get(call, "message"), "tool_calls");
    const JsonValue *f0 = tc && tc->n == 1 ? json_value_get(&tc->v[0], "function") : NULL;
    const JsonValue *args = json_value_get(f0, "arguments");
    TEST_ASSERT(args && args->type == JV_OBJ, "a call's arguments as an object");
    TEST_ASSERT(is_bool(last, "done", 1) && is_str(last, "done_reason", "stop"),
                "the last line: done, stop after a call");
    TEST_ASSERT(is_num(last, "prompt_eval_count", "5") && is_num(last, "eval_count", "3") &&
                is_num(last, "total_duration", "3000") && is_num(last, "eval_duration", "2000") &&
                is_num(last, "prompt_eval_cached_count", "2") && json_value_get(last, "created_at"),
                "counts, durations in ns, created_at");
    json_value_free(first); json_value_free(call); json_value_free(last);
    free(s);
    char *ev = dialect_out_error(d, "server_error", "boom", NULL);
    TEST_ASSERT(ev && strcmp(ev, "{\"error\":\"boom\"}\n") == 0,
                "a mid-stream error: an error line");
    free(ev);
    dialect_out_free(d);

    DialectInfo whole = { DIALECT_OLLAMA_GENERATE, 0, "chatcmpl-y", "m", 1, NULL };
    d = dialect_out_new(&whole);
    TEST_ASSERT(dialect_out_text(d, "Par") == NULL && dialect_out_text(d, "is") == NULL,
                "unstreamed: no lines");
    char *body = dialect_out_end(d, "length", 4, 2, 0);
    JsonValue *b = parse(body);
    TEST_ASSERT(is_str(b, "response", "Paris") && is_str(b, "done_reason", "length") &&
                body[strlen(body) - 1] == '}', "generate unstreamed: the whole response, length");
    json_value_free(b);
    free(body);
    dialect_out_free(d);
    char *ping = dialect_ollama_ping(1, "m", "load");
    b = parse(ping);
    TEST_ASSERT(is_str(b, "done_reason", "load") && is_str(b, "response", ""), "a load's reply");
    json_value_free(b);
    free(ping);
    char at[48];
    dialect_ollama_time(1765372801123456789LL, at, sizeof(at));
    TEST_ASSERT(strcmp(at, "2025-12-10T13:20:01.123456789Z") == 0,
                "created_at: RFC 3339 UTC with nanoseconds");
}

int main(void) {
    printf("=== /v1/responses and /v1/messages ===\n");
    RUN_TEST(test_responses_request);
    RUN_TEST(test_messages_request);
    RUN_TEST(test_reply_events);
    RUN_TEST(test_stream_errors);
    RUN_TEST(test_store);
    RUN_TEST(test_store_owner);
    printf("=== Ollama /api/chat and /api/generate ===\n");
    RUN_TEST(test_ollama_chat_request);
    RUN_TEST(test_ollama_generate_request);
    RUN_TEST(test_ollama_reply);
    TEST_SUMMARY();
}
