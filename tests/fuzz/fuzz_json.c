/*
 * tests/fuzz/fuzz_json.c — the JSON parsers a request body goes through
 * (row 1-21).
 *
 * The input is one request body, NUL-terminated as read_request() leaves
 * it. It is parsed by every parser http_server.c runs on a body:
 *   - chat_request_parse(), the /v1/chat/completions and /v1/completions
 *     body parser (api/json_parse.c);
 *   - json_value_parse(), the tree parser for schemas, tools and the
 *     dialect bodies, and json_value_dump() of what it built, which must
 *     parse back to the same text;
 *   - the top-level field readers (api/json_fields.h) /v1/completions and
 *     the small endpoints use;
 *   - the /v1/messages and /v1/responses translations to a chat body
 *     (api/api_dialect.h), Ollama's /api/chat, /api/generate and
 *     /api/embed translations (row 1-41: the Ollama routes take no API
 *     key), and the chat parser on what they return.
 */
#include "api/api_dialect.h"
#include "api/chat_request.h"
#include "api/json_fields.h"
#include "api/json_value.h"
#include "api/ollama_api.h"

#include <stdint.h>
#include <stdlib.h>
#include <string.h>

#define FUZZ_NAME "json"

static void parse_chat(const char *body) {
    ChatRequest req;
    chat_request_init(&req);
    (void)chat_request_parse(body, &req);
    chat_request_free(&req);
}

/* The tree parser, and a dump that must read back as itself. */
static void parse_tree(const char *body, size_t len) {
    char err[128];
    JsonValue *v = json_value_parse(body, len, NULL, err, sizeof(err));
    if (!v) return;
    char *once = json_value_dump(v);
    json_value_keep_last(v);
    json_value_free(v);
    if (!once) return;
    JsonValue *back = json_value_parse(once, strlen(once), NULL, err, sizeof(err));
    if (!back) abort();   /* a dump the parser refuses */
    char *twice = json_value_dump(back);
    if (twice && strcmp(once, twice) != 0) abort();   /* the dump is not a fixed point */
    free(twice);
    json_value_free(back);
    free(once);
}

static void parse_fields(const char *body) {
    char *s = json_field_string(body, "prompt");
    free(s);
    double d;
    int b;
    (void)json_field_number(body, "temperature", &d);
    (void)json_field_bool(body, "echo", &b);
    s = json_field_number_text(body, "value");
    free(s);
    char *list[8];
    int n = json_field_string_list(body, "prompt", list, 8);
    for (int i = 0; i < n; i++) free(list[i]);
    long long ints[16];
    (void)json_field_int_list(body, "tokens", ints, 16);
    int *ids[8], lens[8];
    n = json_field_token_prompts(body, "prompt", ids, lens, 8);
    for (int i = 0; i < n; i++) free(ids[i]);
}

static void parse_dialects(const char *body) {
    char err[256], prev[128];
    const char *param = NULL;
    int stream = 0, store = 0;
    char *chat = dialect_messages_to_chat(body, &stream, &param, err, sizeof(err));
    if (chat) { parse_chat(chat); free(chat); }
    chat = dialect_responses_to_chat(body, NULL, &stream, &store, prev, sizeof(prev), &param, err,
                                     sizeof(err));
    if (chat) { parse_chat(chat); free(chat); }
    /* A continued conversation: the stored messages go before the new input. */
    chat = dialect_responses_to_chat(body, "[{\"role\":\"user\",\"content\":\"hi\"}]", &stream,
                                     &store, prev, sizeof(prev), &param, err, sizeof(err));
    if (chat) { parse_chat(chat); free(chat); }
    for (int generate = 0; generate < 2; generate++) {
        OllamaReq oq;
        chat = dialect_ollama_to_chat(body, generate, &oq, &param, err, sizeof(err));
        if (chat) { parse_chat(chat); free(chat); }
    }
    char model[128];
    chat = ollama_embed_to_openai(body, model, sizeof(model), &param, err, sizeof(err));
    free(chat);
}

int LLVMFuzzerTestOneInput(const uint8_t *data, size_t size) {
    char *body = (char *)malloc(size + 1);
    if (!body) return 0;
    memcpy(body, data, size);
    body[size] = '\0';
    parse_chat(body);
    parse_tree(body, size);
    parse_fields(body);
    parse_dialects(body);
    free(body);
    return 0;
}

#include "fuzz_main.h"
