/*
 * api/api_dialect.c — see api/api_dialect.h.
 *
 * Request mapping (the fields davros honours; others are ignored, as a chat
 * request ignores unknown keys):
 *
 *   Responses  input (a string, or a list of items: messages with string or
 *              input_text content, function_call and function_call_output
 *              items), instructions -> a system message, tools (flat
 *              {"type":"function","name","description","parameters"}) ->
 *              chat tools, tool_choice, max_output_tokens -> max_tokens,
 *              temperature, top_p, top_k, parallel_tool_calls, seed, stream,
 *              store, previous_response_id, text.format
 *              json_schema/json_object -> response_format.
 *   Messages   system (a string or text blocks), messages (string content or
 *              blocks: text, tool_use, tool_result), tools ({name,
 *              description, input_schema}), tool_choice (auto, any, tool,
 *              none), max_tokens, temperature, top_p, top_k, stop_sequences,
 *              seed, thinking, stream.
 *   Both       the chat route's davros extensions (copy_extensions).
 */
#include "api/api_dialect.h"
#include "api/json_value.h"
#include "api/json_write.h"
#include <pthread.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

/* ── Request side ───────────────────────────────────────────────────────── */

static int fail(char *err, size_t n, const char **param, const char *p, const char *why) {
    if (err && n) snprintf(err, n, "%s", why);
    if (param) *param = p;
    return -1;
}

/* Copies a numeric or boolean member as it was sent, under a new name. */
static void copy_member(JsonBuf *jb, const JsonValue *req, const char *from, const char *to) {
    const JsonValue *v = json_value_get(req, from);
    if (!v || v->type == JV_NULL) return;
    char *t = json_value_dump(v);
    if (!t) { jb->err = 1; return; }
    jb_raw(jb, ","); jb_key(jb, to); jb_raw(jb, t);
    free(t);
}

/* Fields that mean the same on every endpoint: "model" and "lora" (which
 * pick the LoRA adapter, api_lora_resolve), template variables, the
 * reasoning controls, the sampling, decoding and search fields neither
 * API names (davros's and vLLM's extensions), and the scheduling and cache
 * keys. chat_request_parse reads each once, so each is validated as on
 * /v1/chat/completions: none is dropped. Not here: "n" (neither API has
 * choices; refused) and "response_format" (Responses maps text.format to
 * it). */
static void copy_extensions(JsonBuf *jb, const JsonValue *req) {
    static const char *const keys[] = {
        "model", "lora",
        "chat_template_kwargs", "reasoning_format", "reasoning_budget_tokens", "thinking_budget_tokens",
        "min_p", "repetition_penalty", "repeat_penalty", "presence_penalty", "frequency_penalty",
        "repeat_last_n", "penalty_last_n", "logit_bias", "stop_token_ids", "min_tokens", "ignore_eos",
        "speculative", "watermark", "best_of", "mcts", "cache_prompt",
        "priority", "cache_salt", "steering", "session_id",
        "structured_outputs", "guided_regex", "guided_choice", "guided_grammar", "guided_json",
    };
    for (size_t i = 0; i < sizeof(keys) / sizeof(keys[0]); i++) copy_member(jb, req, keys[i], keys[i]);
}

/* Text of a content value: a string, or the text of its text blocks
 * (type text / input_text / output_text), joined. NULL when it has none of
 * those (an empty string is text). */
static char *content_text(const JsonValue *c) {
    if (!c) return NULL;
    if (c->type == JV_STR) return strdup(c->s);
    if (c->type != JV_ARR) return NULL;
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "");
    int any = 0;
    for (int i = 0; i < c->n; i++) {
        const JsonValue *b = &c->v[i];
        const JsonValue *t = json_value_get(b, "type");
        const JsonValue *tx = json_value_get(b, "text");
        if (!tx || tx->type != JV_STR) continue;
        if (!(json_value_is_str(t, "text") || json_value_is_str(t, "input_text") ||
              json_value_is_str(t, "output_text")))
            continue;
        jb_raw(&jb, tx->s);
        any = 1;
    }
    char *s = jb_finish(&jb);
    if (!any) { free(s); return NULL; }
    return s;
}

static void msg_text(JsonBuf *jb, int *n, const char *role, const char *text) {
    jb_raw(jb, *n ? ",{" : "{");
    jb_key(jb, "role"); jb_str(jb, role);
    jb_raw(jb, ","); jb_key(jb, "content"); jb_str(jb, text);
    jb_raw(jb, "}");
    (*n)++;
}

/* An assistant message with one tool call; arguments is JSON text. */
static void msg_call(JsonBuf *jb, int *n, const char *id, const char *name, const char *arguments) {
    jb_raw(jb, *n ? ",{" : "{");
    jb_raw(jb, "\"role\":\"assistant\",\"content\":null,\"tool_calls\":[{");
    jb_key(jb, "id"); jb_str(jb, id);
    jb_raw(jb, ",\"type\":\"function\",\"function\":{");
    jb_key(jb, "name"); jb_str(jb, name);
    jb_raw(jb, ","); jb_key(jb, "arguments"); jb_str(jb, arguments);
    jb_raw(jb, "}}]}");
    (*n)++;
}

static void msg_tool_result(JsonBuf *jb, int *n, const char *id, const char *content) {
    jb_raw(jb, *n ? ",{" : "{");
    jb_raw(jb, "\"role\":\"tool\",");
    jb_key(jb, "tool_call_id"); jb_str(jb, id);
    jb_raw(jb, ","); jb_key(jb, "content"); jb_str(jb, content);
    jb_raw(jb, "}");
    (*n)++;
}

/* A string member, or "". */
static const char *str_of(const JsonValue *o, const char *key) {
    const JsonValue *v = json_value_get(o, key);
    return v && v->type == JV_STR ? v->s : "";
}

/* A tool's parameters as JSON text ({} when absent). Heap. */
static char *schema_text(const JsonValue *s) {
    return s && s->type == JV_OBJ ? json_value_dump(s) : strdup("{\"type\":\"object\",\"properties\":{}}");
}

/* tools in the chat form, from flat Responses tools (name at the top) or
 * Anthropic tools (input_schema). 0, or -1 with err. */
static int map_tools(JsonBuf *jb, const JsonValue *tools, int anthropic, const char **param, char *err,
                     size_t err_size) {
    if (!tools || tools->type == JV_NULL) return 0;
    if (tools->type != JV_ARR) return fail(err, err_size, param, "tools", "tools must be an array");
    if (tools->n == 0) return 0;
    jb_raw(jb, ",\"tools\":[");
    for (int i = 0; i < tools->n; i++) {
        const JsonValue *t = &tools->v[i];
        const JsonValue *type = json_value_get(t, "type");
        if (!anthropic && !json_value_is_str(type, "function"))
            return fail(err, err_size, param, "tools", "only function tools are supported");
        if (anthropic && type && !json_value_is_str(type, "custom"))
            return fail(err, err_size, param, "tools", "only client tools (name, input_schema) are supported");
        const JsonValue *name = json_value_get(t, "name");
        if (!name || name->type != JV_STR) return fail(err, err_size, param, "tools", "each tool needs a name");
        char *ps = schema_text(json_value_get(t, anthropic ? "input_schema" : "parameters"));
        if (!ps) return fail(err, err_size, param, "tools", "out of memory");
        jb_raw(jb, i ? ",{" : "{");
        jb_raw(jb, "\"type\":\"function\",\"function\":{");
        jb_key(jb, "name"); jb_str(jb, name->s);
        const JsonValue *desc = json_value_get(t, "description");
        if (desc && desc->type == JV_STR) { jb_raw(jb, ","); jb_key(jb, "description"); jb_str(jb, desc->s); }
        jb_raw(jb, ","); jb_key(jb, "parameters"); jb_raw(jb, ps);
        jb_raw(jb, "}}");
        free(ps);
    }
    jb_raw(jb, "]");
    return 0;
}

/* tool_choice: Responses "auto" | "none" | "required" | {"type":"function",
 * "name"}; Anthropic {"type": "auto" | "any" | "none" | "tool", "name"}. */
static int map_tool_choice(JsonBuf *jb, const JsonValue *tc, int anthropic, const char **param, char *err,
                           size_t err_size) {
    if (!tc || tc->type == JV_NULL) return 0;
    const char *mode = NULL, *name = NULL;
    if (!anthropic && tc->type == JV_STR) {
        mode = tc->s;
    } else if (tc->type == JV_OBJ) {
        const char *type = str_of(tc, "type");
        if (!anthropic && strcmp(type, "function") == 0) name = str_of(tc, "name");
        else if (anthropic && strcmp(type, "tool") == 0) name = str_of(tc, "name");
        else if (anthropic && strcmp(type, "any") == 0) mode = "required";
        else if (anthropic && (strcmp(type, "auto") == 0 || strcmp(type, "none") == 0)) mode = type;
    }
    if (name && name[0]) {
        jb_raw(jb, ",\"tool_choice\":{\"type\":\"function\",\"function\":{");
        jb_key(jb, "name"); jb_str(jb, name);
        jb_raw(jb, "}}");
        return 0;
    }
    if (!mode || !(strcmp(mode, "auto") == 0 || strcmp(mode, "none") == 0 || strcmp(mode, "required") == 0))
        return fail(err, err_size, param, "tool_choice", "tool_choice is not one davros supports");
    jb_raw(jb, ",\"tool_choice\":"); jb_str(jb, mode);
    return 0;
}

/* One Responses input item as chat messages. 0, or -1 with err. */
static int map_input_item(JsonBuf *jb, int *n, const JsonValue *it, const char **param, char *err,
                          size_t err_size) {
    const char *type = str_of(it, "type");
    if (strcmp(type, "function_call") == 0) {
        const char *id = str_of(it, "call_id");
        msg_call(jb, n, id[0] ? id : str_of(it, "id"), str_of(it, "name"), str_of(it, "arguments"));
        return 0;
    }
    if (strcmp(type, "function_call_output") == 0) {
        const JsonValue *out = json_value_get(it, "output");
        char *text = out && out->type == JV_STR ? strdup(out->s) : content_text(out);
        if (!text) return fail(err, err_size, param, "input", "function_call_output needs an output");
        msg_tool_result(jb, n, str_of(it, "call_id"), text);
        free(text);
        return 0;
    }
    if (strcmp(type, "reasoning") == 0) return 0;   /* earlier thinking is not fed back */
    if (type[0] && strcmp(type, "message") != 0)
        return fail(err, err_size, param, "input", "input items may be messages, function_call or "
                                                   "function_call_output");
    const char *role = str_of(it, "role");
    if (strcmp(role, "developer") == 0) role = "system";
    if (!(strcmp(role, "user") == 0 || strcmp(role, "assistant") == 0 || strcmp(role, "system") == 0))
        return fail(err, err_size, param, "input", "a message's role must be user, assistant, system or developer");
    char *text = content_text(json_value_get(it, "content"));
    if (!text) return fail(err, err_size, param, "input", "a message needs text content");
    msg_text(jb, n, role, text);
    free(text);
    return 0;
}

/* text.format (Responses): json_schema {name, schema, strict} or
 * json_object, as chat's response_format. */
static int map_text_format(JsonBuf *jb, const JsonValue *text, const char **param, char *err, size_t err_size) {
    const JsonValue *f = json_value_get(text, "format");
    if (!f || f->type == JV_NULL) return 0;
    const char *type = str_of(f, "type");
    if (strcmp(type, "text") == 0) return 0;
    if (strcmp(type, "json_object") == 0) { jb_raw(jb, ",\"response_format\":{\"type\":\"json_object\"}"); return 0; }
    if (strcmp(type, "json_schema") != 0)
        return fail(err, err_size, param, "text", "text.format must be text, json_object or json_schema");
    char *schema = json_value_dump(json_value_get(f, "schema"));
    if (!schema) return fail(err, err_size, param, "text", "out of memory");
    jb_raw(jb, ",\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{");
    jb_key(jb, "name"); jb_str(jb, str_of(f, "name")[0] ? str_of(f, "name") : "schema");
    jb_raw(jb, ","); jb_key(jb, "schema"); jb_raw(jb, schema);
    jb_raw(jb, "}}");
    free(schema);
    return 0;
}

char *dialect_responses_to_chat(const char *body, const char *prev_messages, int *stream, int *store,
                                char *prev_id, size_t prev_id_size,
                                const char **param, char *err, size_t err_size) {
    char perr[128];
    JsonValue *req = json_value_parse(body, strlen(body), NULL, perr, sizeof(perr));
    if (!req || req->type != JV_OBJ) {
        json_value_free(req);
        fail(err, err_size, param, NULL, "Invalid JSON in request body");
        return NULL;
    }
    const JsonValue *s = json_value_get(req, "stream");
    *stream = s && s->type == JV_BOOL && s->b;
    const JsonValue *st = json_value_get(req, "store");
    *store = !(st && st->type == JV_BOOL && !st->b);
    snprintf(prev_id, prev_id_size, "%s", str_of(req, "previous_response_id"));
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"messages\":[");
    int n = 0, rc = 0;
    const char *instr = str_of(req, "instructions");
    if (instr[0]) msg_text(&jb, &n, "system", instr);
    /* The stored conversation goes first, without its old system message
     * (instructions are not carried over, as OpenAI documents). */
    JsonValue *prev = prev_messages ? json_value_parse(prev_messages, strlen(prev_messages), NULL, NULL, 0) : NULL;
    for (int i = 0; prev && prev->type == JV_ARR && i < prev->n; i++) {
        if (json_value_is_str(json_value_get(&prev->v[i], "role"), "system")) continue;
        char *t = json_value_dump(&prev->v[i]);
        if (!t) { rc = -1; break; }
        jb_raw(&jb, n++ ? "," : ""); jb_raw(&jb, t);
        free(t);
    }
    json_value_free(prev);
    const JsonValue *input = json_value_get(req, "input");
    if (!input || input->type == JV_NULL) rc = fail(err, err_size, param, "input", "input is required");
    else if (input->type == JV_STR) msg_text(&jb, &n, "user", input->s);
    else if (input->type != JV_ARR) rc = fail(err, err_size, param, "input", "input must be a string or an array");
    for (int i = 0; rc == 0 && input && input->type == JV_ARR && i < input->n; i++)
        rc = map_input_item(&jb, &n, &input->v[i], param, err, err_size);
    jb_raw(&jb, "]");
    if (rc == 0) rc = map_tools(&jb, json_value_get(req, "tools"), 0, param, err, err_size);
    if (rc == 0) rc = map_tool_choice(&jb, json_value_get(req, "tool_choice"), 0, param, err, err_size);
    if (rc == 0) rc = map_text_format(&jb, json_value_get(req, "text"), param, err, err_size);
    copy_member(&jb, req, "max_output_tokens", "max_tokens");
    copy_member(&jb, req, "temperature", "temperature");
    copy_member(&jb, req, "top_p", "top_p");
    copy_member(&jb, req, "top_k", "top_k");
    copy_member(&jb, req, "parallel_tool_calls", "parallel_tool_calls");
    copy_member(&jb, req, "seed", "seed");
    copy_extensions(&jb, req);
    jb_raw(&jb, *stream ? ",\"stream\":true}" : "}");
    json_value_free(req);
    char *out = jb_finish(&jb);
    if (rc != 0) { free(out); return NULL; }
    if (!out) fail(err, err_size, param, NULL, "out of memory");
    return out;
}

/* One Anthropic message (string content or blocks) as chat messages. */
static int map_anthropic_message(JsonBuf *jb, int *n, const JsonValue *m, const char **param, char *err,
                                 size_t err_size) {
    const char *role = str_of(m, "role");
    if (!(strcmp(role, "user") == 0 || strcmp(role, "assistant") == 0))
        return fail(err, err_size, param, "messages", "a message's role must be user or assistant");
    const JsonValue *c = json_value_get(m, "content");
    if (c && c->type == JV_STR) { msg_text(jb, n, role, c->s); return 0; }
    if (!c || c->type != JV_ARR) return fail(err, err_size, param, "messages", "content must be a string or blocks");
    /* Text blocks join into one message; tool_use and tool_result blocks
     * become their own messages, in order. */
    JsonBuf text;
    jb_init(&text);
    jb_raw(&text, "");
    int have_text = 0;
    for (int i = 0; i < c->n; i++) {
        const JsonValue *b = &c->v[i];
        const char *type = str_of(b, "type");
        if (strcmp(type, "text") == 0) { jb_raw(&text, str_of(b, "text")); have_text = 1; continue; }
        if (strcmp(type, "thinking") == 0 || strcmp(type, "redacted_thinking") == 0) continue;
        if (have_text) {
            char *t = jb_finish(&text);
            if (t) msg_text(jb, n, role, t);
            free(t);
            jb_init(&text);
            jb_raw(&text, "");
            have_text = 0;
        }
        if (strcmp(type, "tool_use") == 0) {
            char *args = json_value_dump(json_value_get(b, "input"));
            msg_call(jb, n, str_of(b, "id"), str_of(b, "name"), args ? args : "{}");
            free(args);
        } else if (strcmp(type, "tool_result") == 0) {
            const JsonValue *rc = json_value_get(b, "content");
            char *t = content_text(rc);
            msg_tool_result(jb, n, str_of(b, "tool_use_id"), t ? t : "");
            free(t);
        } else {
            jb_free(&text);
            return fail(err, err_size, param, "messages", "content blocks may be text, tool_use or tool_result");
        }
    }
    char *t = jb_finish(&text);
    if (t && have_text) msg_text(jb, n, role, t);
    free(t);
    return 0;
}

/* Anthropic "thinking": {"type": "enabled", "budget_tokens": N} is the
 * reasoning budget (N thinking tokens, then "</think>" is forced);
 * {"type": "disabled"} a budget of 0. A davros reasoning_budget_tokens in
 * the same body comes later in the chat body and wins. */
static int map_thinking(JsonBuf *jb, const JsonValue *req, const char **param, char *err, size_t err_size) {
    const JsonValue *t = json_value_get(req, "thinking");
    if (!t || t->type == JV_NULL) return 0;
    const char *type = str_of(t, "type");
    if (t->type != JV_OBJ || !(strcmp(type, "enabled") == 0 || strcmp(type, "disabled") == 0))
        return fail(err, err_size, param, "thinking", "thinking must be {\"type\": \"enabled\", "
                    "\"budget_tokens\": N} or {\"type\": \"disabled\"}");
    if (strcmp(type, "disabled") == 0) { jb_raw(jb, ",\"reasoning_budget_tokens\":0"); return 0; }
    const JsonValue *b = json_value_get(t, "budget_tokens");
    if (!b || b->type != JV_NUM || atof(b->s) < 0 || atof(b->s) > 16777216)
        return fail(err, err_size, param, "thinking", "thinking.budget_tokens must be 0..16777216");
    jb_raw(jb, ",\"reasoning_budget_tokens\":"); jb_int(jb, (long long)atof(b->s));
    return 0;
}

char *dialect_messages_to_chat(const char *body, int *stream, const char **param, char *err, size_t err_size) {
    JsonValue *req = json_value_parse(body, strlen(body), NULL, NULL, 0);
    if (!req || req->type != JV_OBJ) {
        json_value_free(req);
        fail(err, err_size, param, NULL, "Invalid JSON in request body");
        return NULL;
    }
    const JsonValue *s = json_value_get(req, "stream");
    *stream = s && s->type == JV_BOOL && s->b;
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "{\"messages\":[");
    int n = 0, rc = 0;
    char *sys = content_text(json_value_get(req, "system"));
    if (sys && sys[0]) msg_text(&jb, &n, "system", sys);
    free(sys);
    const JsonValue *msgs = json_value_get(req, "messages");
    if (!msgs || msgs->type != JV_ARR || msgs->n == 0)
        rc = fail(err, err_size, param, "messages", "messages must be a non-empty array");
    for (int i = 0; rc == 0 && i < msgs->n; i++)
        rc = map_anthropic_message(&jb, &n, &msgs->v[i], param, err, err_size);
    jb_raw(&jb, "]");
    const JsonValue *mt = json_value_get(req, "max_tokens");
    if (rc == 0 && (!mt || mt->type != JV_NUM))
        rc = fail(err, err_size, param, "max_tokens", "max_tokens is required");
    if (rc == 0) rc = map_tools(&jb, json_value_get(req, "tools"), 1, param, err, err_size);
    if (rc == 0) rc = map_tool_choice(&jb, json_value_get(req, "tool_choice"), 1, param, err, err_size);
    copy_member(&jb, req, "max_tokens", "max_tokens");
    copy_member(&jb, req, "temperature", "temperature");
    copy_member(&jb, req, "top_p", "top_p");
    copy_member(&jb, req, "top_k", "top_k");
    copy_member(&jb, req, "stop_sequences", "stop");
    copy_member(&jb, req, "seed", "seed");
    if (rc == 0) rc = map_thinking(&jb, req, param, err, err_size);
    copy_extensions(&jb, req);
    jb_raw(&jb, *stream ? ",\"stream\":true}" : "}");
    json_value_free(req);
    char *out = jb_finish(&jb);
    if (rc != 0) { free(out); return NULL; }
    if (!out) fail(err, err_size, param, NULL, "out of memory");
    return out;
}

char *dialect_join_arrays(const char *a, const char *b) {
    JsonValue *x = json_value_parse(a, strlen(a), NULL, NULL, 0);
    JsonValue *y = json_value_parse(b, strlen(b), NULL, NULL, 0);
    JsonBuf jb;
    jb_init(&jb);
    jb_raw(&jb, "[");
    int n = 0;
    const JsonValue *both[2] = { x, y };
    for (int k = 0; k < 2; k++)
        for (int i = 0; both[k] && both[k]->type == JV_ARR && i < both[k]->n; i++) {
            char *t = json_value_dump(&both[k]->v[i]);
            if (!t) { jb.err = 1; break; }
            jb_raw(&jb, n++ ? "," : ""); jb_raw(&jb, t);
            free(t);
        }
    jb_raw(&jb, "]");
    json_value_free(x);
    json_value_free(y);
    return jb_finish(&jb);
}

/* ── Reply side ─────────────────────────────────────────────────────────── */

/* The reply's output, kept for the whole body, the final events and the
 * store: one reasoning item, one message, the calls in order. */
typedef struct {
    char *call_id, *name, *arguments;
} DCall;

struct DialectOut {
    DialectInfo info;
    char        id[64], model[128], previous[64];
    JsonBuf     reason, text;      /* the reasoning and text so far */
    int         have_reason, have_text;
    DCall      *calls;
    int         n_calls, cap_calls;
    int         seq;               /* Responses: sequence_number of the next event */
    int         open_kind;         /* the item/block streaming now: 0 none, 1 reasoning, 2 text */
    int         n_items;           /* items (Responses) or blocks (Messages) opened */
    int         begun;             /* streaming: the opening events went out */
    int         oom;
    const char *err_code, *err_msg;   /* Responses: the error of a failed response (resp_object) */
};

DialectOut *dialect_out_new(const DialectInfo *info) {
    DialectOut *d = (DialectOut *)calloc(1, sizeof(*d));
    if (!d) return NULL;
    d->info = *info;
    snprintf(d->id, sizeof(d->id), "%s", info->id ? info->id : "");
    snprintf(d->model, sizeof(d->model), "%s", info->model ? info->model : "local");
    snprintf(d->previous, sizeof(d->previous), "%s", info->previous_id ? info->previous_id : "");
    d->info.id = d->id;
    d->info.model = d->model;
    d->info.previous_id = d->previous[0] ? d->previous : NULL;
    jb_init(&d->reason);
    jb_init(&d->text);
    jb_raw(&d->reason, "");
    jb_raw(&d->text, "");
    return d;
}

void dialect_out_free(DialectOut *d) {
    if (!d) return;
    jb_free(&d->reason);
    jb_free(&d->text);
    for (int i = 0; i < d->n_calls; i++) {
        free(d->calls[i].call_id);
        free(d->calls[i].name);
        free(d->calls[i].arguments);
    }
    free(d->calls);
    free(d);
}

/* An SSE event: "event: <name>\ndata: <json>\n\n" appended to out. */
static void sse(JsonBuf *out, const char *name, const char *json) {
    jb_raw(out, "event: "); jb_raw(out, name);
    jb_raw(out, "\ndata: "); jb_raw(out, json);
    jb_raw(out, "\n\n");
}

/* Item ids: the response id with a suffix per item. */
static void item_id(const DialectOut *d, char *buf, size_t n, const char *kind, int index) {
    snprintf(buf, n, "%s_%s%d", kind, d->id, index);
}

/* ---- Responses ---- */

static void resp_event_head(JsonBuf *e, DialectOut *d, const char *type) {
    jb_raw(e, "{"); jb_key(e, "type"); jb_str(e, type);
    jb_raw(e, ","); jb_key(e, "sequence_number"); jb_int(e, d->seq++);
}

static void resp_reasoning_item(JsonBuf *e, const DialectOut *d, const char *status, const char *text) {
    char iid[96];
    item_id(d, iid, sizeof(iid), "rs", 0);
    jb_raw(e, "{\"type\":\"reasoning\","); jb_key(e, "id"); jb_str(e, iid);
    jb_raw(e, ",\"summary\":[]");
    if (text) { jb_raw(e, ",\"content\":[{\"type\":\"reasoning_text\","); jb_key(e, "text"); jb_str(e, text); jb_raw(e, "}]"); }
    jb_raw(e, ","); jb_key(e, "status"); jb_str(e, status);
    jb_raw(e, "}");
}

static void resp_message_item(JsonBuf *e, const DialectOut *d, const char *status, const char *text) {
    char iid[96];
    item_id(d, iid, sizeof(iid), "msg", 0);
    jb_raw(e, "{\"type\":\"message\","); jb_key(e, "id"); jb_str(e, iid);
    jb_raw(e, ",\"role\":\"assistant\","); jb_key(e, "status"); jb_str(e, status);
    jb_raw(e, ",\"content\":[");
    if (text) {
        jb_raw(e, "{\"type\":\"output_text\",\"annotations\":[],\"logprobs\":[],");
        jb_key(e, "text"); jb_str(e, text); jb_raw(e, "}");
    }
    jb_raw(e, "]}");
}

static void resp_call_item(JsonBuf *e, const DialectOut *d, int k, const char *status) {
    char iid[96];
    item_id(d, iid, sizeof(iid), "fc", k);
    jb_raw(e, "{\"type\":\"function_call\","); jb_key(e, "id"); jb_str(e, iid);
    jb_raw(e, ","); jb_key(e, "call_id"); jb_str(e, d->calls[k].call_id);
    jb_raw(e, ","); jb_key(e, "name"); jb_str(e, d->calls[k].name);
    jb_raw(e, ","); jb_key(e, "arguments"); jb_str(e, d->calls[k].arguments);
    jb_raw(e, ","); jb_key(e, "status"); jb_str(e, status);
    jb_raw(e, "}");
}

/* The response object. status "in_progress" (no output yet) or final. */
static void resp_object(JsonBuf *e, DialectOut *d, const char *status, const char *incomplete,
                        int pt, int ct, int cached) {
    jb_raw(e, "{"); jb_key(e, "id"); jb_str(e, d->id);
    jb_raw(e, ",\"object\":\"response\","); jb_key(e, "created_at"); jb_int(e, d->info.created);
    jb_raw(e, ","); jb_key(e, "model"); jb_str(e, d->model);
    jb_raw(e, ","); jb_key(e, "status"); jb_str(e, status);
    if (d->err_code) {
        jb_raw(e, ",\"error\":{"); jb_key(e, "code"); jb_str(e, d->err_code);
        jb_raw(e, ","); jb_key(e, "message"); jb_str(e, d->err_msg);
        jb_raw(e, "},\"incomplete_details\":");
    } else {
        jb_raw(e, ",\"error\":null,\"incomplete_details\":");
    }
    if (incomplete) { jb_raw(e, "{"); jb_key(e, "reason"); jb_str(e, incomplete); jb_raw(e, "}"); }
    else jb_raw(e, "null");
    jb_raw(e, ",\"instructions\":null,\"metadata\":{},\"parallel_tool_calls\":true,\"tool_choice\":\"auto\","
              "\"tools\":[],\"temperature\":null,\"top_p\":null,");
    jb_key(e, "previous_response_id"); jb_str(e, d->info.previous_id);
    jb_raw(e, ",\"output\":[");
    int n = 0;
    if (strcmp(status, "in_progress") != 0) {
        const char *done = strcmp(status, "completed") == 0 ? "completed" : "incomplete";
        if (d->have_reason) { resp_reasoning_item(e, d, done, d->reason.buf); n++; }
        if (d->have_text || d->n_calls == 0) {
            if (n++) jb_raw(e, ",");
            resp_message_item(e, d, done, d->text.buf ? d->text.buf : "");
        }
        for (int k = 0; k < d->n_calls; k++) { if (n++) jb_raw(e, ","); resp_call_item(e, d, k, "completed"); }
    }
    jb_raw(e, "]");
    if (strcmp(status, "in_progress") != 0) {
        jb_raw(e, ",\"usage\":{"); jb_key(e, "input_tokens"); jb_int(e, pt);
        jb_raw(e, ",\"input_tokens_details\":{"); jb_key(e, "cached_tokens"); jb_int(e, cached);
        jb_raw(e, "},"); jb_key(e, "output_tokens"); jb_int(e, ct);
        jb_raw(e, ",\"output_tokens_details\":{\"reasoning_tokens\":0},");
        jb_key(e, "total_tokens"); jb_int(e, pt + ct);
        jb_raw(e, "}");
    } else {
        jb_raw(e, ",\"usage\":null");
    }
    jb_raw(e, "}");
}

static void resp_close_open(JsonBuf *out, DialectOut *d) {
    char iid[96];
    if (d->open_kind == 1) {
        item_id(d, iid, sizeof(iid), "rs", 0);
        JsonBuf e; jb_init(&e);
        resp_event_head(&e, d, "response.reasoning_text.done");
        jb_raw(&e, ","); jb_key(&e, "item_id"); jb_str(&e, iid);
        jb_raw(&e, ",\"output_index\":"); jb_int(&e, d->n_items - 1);
        jb_raw(&e, ",\"content_index\":0,"); jb_key(&e, "text"); jb_str(&e, d->reason.buf); jb_raw(&e, "}");
        char *t = jb_finish(&e); if (t) sse(out, "response.reasoning_text.done", t); free(t);
        jb_init(&e);
        resp_event_head(&e, d, "response.output_item.done");
        jb_raw(&e, ",\"output_index\":"); jb_int(&e, d->n_items - 1);
        jb_raw(&e, ",\"item\":"); resp_reasoning_item(&e, d, "completed", d->reason.buf); jb_raw(&e, "}");
        t = jb_finish(&e); if (t) sse(out, "response.output_item.done", t); free(t);
    } else if (d->open_kind == 2) {
        item_id(d, iid, sizeof(iid), "msg", 0);
        JsonBuf e; jb_init(&e);
        resp_event_head(&e, d, "response.output_text.done");
        jb_raw(&e, ","); jb_key(&e, "item_id"); jb_str(&e, iid);
        jb_raw(&e, ",\"output_index\":"); jb_int(&e, d->n_items - 1);
        jb_raw(&e, ",\"content_index\":0,\"logprobs\":[],"); jb_key(&e, "text"); jb_str(&e, d->text.buf); jb_raw(&e, "}");
        char *t = jb_finish(&e); if (t) sse(out, "response.output_text.done", t); free(t);
        jb_init(&e);
        resp_event_head(&e, d, "response.content_part.done");
        jb_raw(&e, ","); jb_key(&e, "item_id"); jb_str(&e, iid);
        jb_raw(&e, ",\"output_index\":"); jb_int(&e, d->n_items - 1);
        jb_raw(&e, ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"annotations\":[],\"logprobs\":[],");
        jb_key(&e, "text"); jb_str(&e, d->text.buf); jb_raw(&e, "}}");
        t = jb_finish(&e); if (t) sse(out, "response.content_part.done", t); free(t);
        jb_init(&e);
        resp_event_head(&e, d, "response.output_item.done");
        jb_raw(&e, ",\"output_index\":"); jb_int(&e, d->n_items - 1);
        jb_raw(&e, ",\"item\":"); resp_message_item(&e, d, "completed", d->text.buf); jb_raw(&e, "}");
        t = jb_finish(&e); if (t) sse(out, "response.output_item.done", t); free(t);
    }
    d->open_kind = 0;
}

/* Opens the reasoning item (kind 1) or the message item with its text part
 * (kind 2), closing the other first. */
static void resp_open(JsonBuf *out, DialectOut *d, int kind) {
    if (d->open_kind == kind) return;
    resp_close_open(out, d);
    JsonBuf e; jb_init(&e);
    resp_event_head(&e, d, "response.output_item.added");
    jb_raw(&e, ",\"output_index\":"); jb_int(&e, d->n_items);
    jb_raw(&e, ",\"item\":");
    if (kind == 1) resp_reasoning_item(&e, d, "in_progress", NULL);
    else resp_message_item(&e, d, "in_progress", NULL);
    jb_raw(&e, "}");
    char *t = jb_finish(&e); if (t) sse(out, "response.output_item.added", t); free(t);
    if (kind == 2) {
        char iid[96];
        item_id(d, iid, sizeof(iid), "msg", 0);
        jb_init(&e);
        resp_event_head(&e, d, "response.content_part.added");
        jb_raw(&e, ","); jb_key(&e, "item_id"); jb_str(&e, iid);
        jb_raw(&e, ",\"output_index\":"); jb_int(&e, d->n_items);
        jb_raw(&e, ",\"content_index\":0,\"part\":{\"type\":\"output_text\",\"annotations\":[],\"logprobs\":[],\"text\":\"\"}}");
        t = jb_finish(&e); if (t) sse(out, "response.content_part.added", t); free(t);
    }
    d->n_items++;
    d->open_kind = kind;
}

static char *resp_delta(DialectOut *d, int kind, const char *text) {
    JsonBuf out; jb_init(&out); jb_raw(&out, "");
    resp_open(&out, d, kind);
    char iid[96];
    item_id(d, iid, sizeof(iid), kind == 1 ? "rs" : "msg", 0);
    const char *type = kind == 1 ? "response.reasoning_text.delta" : "response.output_text.delta";
    JsonBuf e; jb_init(&e);
    resp_event_head(&e, d, type);
    jb_raw(&e, ","); jb_key(&e, "item_id"); jb_str(&e, iid);
    jb_raw(&e, ",\"output_index\":"); jb_int(&e, d->n_items - 1);
    jb_raw(&e, ",\"content_index\":0,");
    if (kind == 2) jb_raw(&e, "\"logprobs\":[],");
    jb_key(&e, "delta"); jb_str(&e, text); jb_raw(&e, "}");
    char *t = jb_finish(&e); if (t) sse(&out, type, t); free(t);
    return jb_finish(&out);
}

static char *resp_call_events(DialectOut *d, int k) {
    JsonBuf out; jb_init(&out); jb_raw(&out, "");
    resp_close_open(&out, d);
    int oi = d->n_items++;
    char iid[96];
    item_id(d, iid, sizeof(iid), "fc", k);
    JsonBuf e; jb_init(&e);
    resp_event_head(&e, d, "response.output_item.added");
    jb_raw(&e, ",\"output_index\":"); jb_int(&e, oi);
    jb_raw(&e, ",\"item\":"); resp_call_item(&e, d, k, "in_progress"); jb_raw(&e, "}");
    char *t = jb_finish(&e); if (t) sse(&out, "response.output_item.added", t); free(t);
    jb_init(&e);
    resp_event_head(&e, d, "response.function_call_arguments.delta");
    jb_raw(&e, ","); jb_key(&e, "item_id"); jb_str(&e, iid);
    jb_raw(&e, ",\"output_index\":"); jb_int(&e, oi);
    jb_raw(&e, ","); jb_key(&e, "delta"); jb_str(&e, d->calls[k].arguments); jb_raw(&e, "}");
    t = jb_finish(&e); if (t) sse(&out, "response.function_call_arguments.delta", t); free(t);
    jb_init(&e);
    resp_event_head(&e, d, "response.function_call_arguments.done");
    jb_raw(&e, ","); jb_key(&e, "item_id"); jb_str(&e, iid);
    jb_raw(&e, ",\"output_index\":"); jb_int(&e, oi);
    jb_raw(&e, ","); jb_key(&e, "arguments"); jb_str(&e, d->calls[k].arguments); jb_raw(&e, "}");
    t = jb_finish(&e); if (t) sse(&out, "response.function_call_arguments.done", t); free(t);
    jb_init(&e);
    resp_event_head(&e, d, "response.output_item.done");
    jb_raw(&e, ",\"output_index\":"); jb_int(&e, oi);
    jb_raw(&e, ",\"item\":"); resp_call_item(&e, d, k, "completed"); jb_raw(&e, "}");
    t = jb_finish(&e); if (t) sse(&out, "response.output_item.done", t); free(t);
    return jb_finish(&out);
}

/* ---- Messages ---- */

static const char *stop_reason(const char *finish) {
    if (strcmp(finish, "length") == 0) return "max_tokens";
    if (strcmp(finish, "tool_calls") == 0) return "tool_use";
    return "end_turn";
}

static void msg_close_open(JsonBuf *out, DialectOut *d) {
    if (!d->open_kind) return;
    JsonBuf e; jb_init(&e);
    jb_raw(&e, "{\"type\":\"content_block_stop\",\"index\":"); jb_int(&e, d->n_items - 1); jb_raw(&e, "}");
    char *t = jb_finish(&e); if (t) sse(out, "content_block_stop", t); free(t);
    d->open_kind = 0;
}

static char *msg_delta(DialectOut *d, int kind, const char *text) {
    JsonBuf out; jb_init(&out); jb_raw(&out, "");
    if (d->open_kind != kind) {
        msg_close_open(&out, d);
        JsonBuf e; jb_init(&e);
        jb_raw(&e, "{\"type\":\"content_block_start\",\"index\":"); jb_int(&e, d->n_items);
        jb_raw(&e, kind == 1 ? ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\",\"signature\":\"\"}}"
                             : ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}");
        char *t = jb_finish(&e); if (t) sse(&out, "content_block_start", t); free(t);
        d->n_items++;
        d->open_kind = kind;
    }
    JsonBuf e; jb_init(&e);
    jb_raw(&e, "{\"type\":\"content_block_delta\",\"index\":"); jb_int(&e, d->n_items - 1);
    jb_raw(&e, kind == 1 ? ",\"delta\":{\"type\":\"thinking_delta\"," : ",\"delta\":{\"type\":\"text_delta\",");
    jb_key(&e, kind == 1 ? "thinking" : "text"); jb_str(&e, text); jb_raw(&e, "}}");
    char *t = jb_finish(&e); if (t) sse(&out, "content_block_delta", t); free(t);
    return jb_finish(&out);
}

static char *msg_call_events(DialectOut *d, int k) {
    JsonBuf out; jb_init(&out); jb_raw(&out, "");
    msg_close_open(&out, d);
    int index = d->n_items++;
    JsonBuf e; jb_init(&e);
    jb_raw(&e, "{\"type\":\"content_block_start\",\"index\":"); jb_int(&e, index);
    jb_raw(&e, ",\"content_block\":{\"type\":\"tool_use\","); jb_key(&e, "id"); jb_str(&e, d->calls[k].call_id);
    jb_raw(&e, ","); jb_key(&e, "name"); jb_str(&e, d->calls[k].name); jb_raw(&e, ",\"input\":{}}}");
    char *t = jb_finish(&e); if (t) sse(&out, "content_block_start", t); free(t);
    jb_init(&e);
    jb_raw(&e, "{\"type\":\"content_block_delta\",\"index\":"); jb_int(&e, index);
    jb_raw(&e, ",\"delta\":{\"type\":\"input_json_delta\","); jb_key(&e, "partial_json");
    jb_str(&e, d->calls[k].arguments); jb_raw(&e, "}}");
    t = jb_finish(&e); if (t) sse(&out, "content_block_delta", t); free(t);
    jb_init(&e);
    jb_raw(&e, "{\"type\":\"content_block_stop\",\"index\":"); jb_int(&e, index); jb_raw(&e, "}");
    t = jb_finish(&e); if (t) sse(&out, "content_block_stop", t); free(t);
    return jb_finish(&out);
}

/* The message object (whole body, or message_start's with no content). */
static void msg_object(JsonBuf *e, const DialectOut *d, int with_content, const char *finish, int pt, int ct,
                       int cached) {
    jb_raw(e, "{"); jb_key(e, "id"); jb_str(e, d->id);
    jb_raw(e, ",\"type\":\"message\",\"role\":\"assistant\","); jb_key(e, "model"); jb_str(e, d->model);
    jb_raw(e, ",\"content\":[");
    int n = 0;
    if (with_content) {
        if (d->have_reason) {
            jb_raw(e, "{\"type\":\"thinking\",\"signature\":\"\","); jb_key(e, "thinking"); jb_str(e, d->reason.buf);
            jb_raw(e, "}");
            n++;
        }
        if (d->have_text || d->n_calls == 0) {
            if (n++) jb_raw(e, ",");
            jb_raw(e, "{\"type\":\"text\","); jb_key(e, "text"); jb_str(e, d->text.buf ? d->text.buf : ""); jb_raw(e, "}");
        }
        for (int k = 0; k < d->n_calls; k++) {
            if (n++) jb_raw(e, ",");
            jb_raw(e, "{\"type\":\"tool_use\","); jb_key(e, "id"); jb_str(e, d->calls[k].call_id);
            jb_raw(e, ","); jb_key(e, "name"); jb_str(e, d->calls[k].name);
            jb_raw(e, ",\"input\":"); jb_raw(e, d->calls[k].arguments[0] ? d->calls[k].arguments : "{}");
            jb_raw(e, "}");
        }
    }
    jb_raw(e, "],\"stop_reason\":");
    if (finish) jb_str(e, stop_reason(finish)); else jb_raw(e, "null");
    jb_raw(e, ",\"stop_sequence\":null,\"usage\":{"); jb_key(e, "input_tokens"); jb_int(e, pt);
    jb_raw(e, ","); jb_key(e, "output_tokens"); jb_int(e, ct);
    jb_raw(e, ","); jb_key(e, "cache_read_input_tokens"); jb_int(e, cached);
    jb_raw(e, ",\"cache_creation_input_tokens\":0}}");
}

/* ---- Common ---- */

char *dialect_out_begin(DialectOut *d) {
    if (d->begun) return NULL;
    d->begun = 1;
    JsonBuf out; jb_init(&out); jb_raw(&out, "");
    JsonBuf e; jb_init(&e);
    if (d->info.dialect == DIALECT_RESPONSES) {
        const char *names[2] = { "response.created", "response.in_progress" };
        for (int k = 0; k < 2; k++) {
            jb_init(&e);
            resp_event_head(&e, d, names[k]);
            jb_raw(&e, ",\"response\":"); resp_object(&e, d, "in_progress", NULL, 0, 0, 0); jb_raw(&e, "}");
            char *t = jb_finish(&e); if (t) sse(&out, names[k], t); free(t);
        }
    } else {
        jb_raw(&e, "{\"type\":\"message_start\",\"message\":"); msg_object(&e, d, 0, NULL, 0, 0, 0); jb_raw(&e, "}");
        char *t = jb_finish(&e); if (t) sse(&out, "message_start", t); free(t);
    }
    return jb_finish(&out);
}

/* A streamed part's events after the reply's opening ones, if those have
 * not gone out yet (sequence numbers follow the order sent). */
static char *after_begin(DialectOut *d, char *(*part)(DialectOut *, int, const char *), int kind,
                         const char *text) {
    char *head = dialect_out_begin(d);
    char *body = part(d, kind, text);
    if (!head) return body;
    JsonBuf jb; jb_init(&jb);
    jb_raw(&jb, head);
    if (body) jb_raw(&jb, body);
    free(head);
    free(body);
    return jb_finish(&jb);
}

static char *call_events(DialectOut *d, int k, const char *unused) {
    (void)unused;
    return d->info.dialect == DIALECT_RESPONSES ? resp_call_events(d, k) : msg_call_events(d, k);
}

static char *text_events(DialectOut *d, int kind, const char *text) {
    return d->info.dialect == DIALECT_RESPONSES ? resp_delta(d, kind, text) : msg_delta(d, kind, text);
}

static char *add_text(DialectOut *d, int kind, const char *text) {
    if (!text || !text[0]) return NULL;
    JsonBuf *acc = kind == 1 ? &d->reason : &d->text;
    jb_raw(acc, text);
    if (kind == 1) d->have_reason = 1; else d->have_text = 1;
    if (acc->err) d->oom = 1;
    if (!d->info.stream) return NULL;
    return after_begin(d, text_events, kind, text);
}

char *dialect_out_reasoning(DialectOut *d, const char *text) { return add_text(d, 1, text); }
char *dialect_out_text(DialectOut *d, const char *text) { return add_text(d, 2, text); }

char *dialect_out_tool_call(DialectOut *d, const char *call_id, const char *name, const char *arguments) {
    if (d->n_calls == d->cap_calls) {
        int cap = d->cap_calls ? d->cap_calls * 2 : 4;
        DCall *nc = (DCall *)realloc(d->calls, (size_t)cap * sizeof(DCall));
        if (!nc) { d->oom = 1; return NULL; }
        d->calls = nc;
        d->cap_calls = cap;
    }
    DCall *c = &d->calls[d->n_calls];
    c->call_id = strdup(call_id ? call_id : "");
    c->name = strdup(name ? name : "");
    c->arguments = strdup(arguments ? arguments : "{}");
    if (!c->call_id || !c->name || !c->arguments) {
        free(c->call_id); free(c->name); free(c->arguments);
        d->oom = 1;
        return NULL;
    }
    int k = d->n_calls++;
    if (!d->info.stream) return NULL;
    return after_begin(d, call_events, k, NULL);
}

char *dialect_out_response_json(DialectOut *d, const char *finish, int pt, int ct, int cached) {
    if (!finish) finish = "stop";
    int incomplete = strcmp(finish, "length") == 0;
    JsonBuf out;
    jb_init(&out);
    resp_object(&out, d, incomplete ? "incomplete" : "completed", incomplete ? "max_output_tokens" : NULL,
                pt, ct, cached);
    return jb_finish(&out);
}

char *dialect_out_end(DialectOut *d, const char *finish, int pt, int ct, int cached) {
    if (!finish) finish = "stop";
    JsonBuf out; jb_init(&out); jb_raw(&out, "");
    char *head = d->info.stream ? dialect_out_begin(d) : NULL;
    if (head) { jb_raw(&out, head); free(head); }
    int incomplete = strcmp(finish, "length") == 0;
    if (d->info.dialect == DIALECT_RESPONSES) {
        const char *status = incomplete ? "incomplete" : "completed";
        if (!d->info.stream) {
            resp_object(&out, d, status, incomplete ? "max_output_tokens" : NULL, pt, ct, cached);
            return jb_finish(&out);
        }
        /* A reply with no text still gets its (empty) message item, as the
         * whole body has one. */
        if (!d->have_text && d->n_calls == 0) resp_open(&out, d, 2);
        resp_close_open(&out, d);
        const char *ev = incomplete ? "response.incomplete" : "response.completed";
        JsonBuf e; jb_init(&e);
        resp_event_head(&e, d, ev);
        jb_raw(&e, ",\"response\":"); resp_object(&e, d, status, incomplete ? "max_output_tokens" : NULL, pt, ct, cached);
        jb_raw(&e, "}");
        char *t = jb_finish(&e); if (t) sse(&out, ev, t); free(t);
        return jb_finish(&out);
    }
    if (!d->info.stream) {
        msg_object(&out, d, 1, finish, pt, ct, cached);
        return jb_finish(&out);
    }
    if (!d->have_text && !d->have_reason && d->n_calls == 0) {
        char *t = msg_delta(d, 2, "");
        if (t) jb_raw(&out, t);
        free(t);
    }
    msg_close_open(&out, d);
    JsonBuf e; jb_init(&e);
    jb_raw(&e, "{\"type\":\"message_delta\",\"delta\":{"); jb_key(&e, "stop_reason"); jb_str(&e, stop_reason(finish));
    jb_raw(&e, ",\"stop_sequence\":null},\"usage\":{"); jb_key(&e, "output_tokens"); jb_int(&e, ct); jb_raw(&e, "}}");
    char *t = jb_finish(&e); if (t) sse(&out, "message_delta", t); free(t);
    sse(&out, "message_stop", "{\"type\":\"message_stop\"}");
    return jb_finish(&out);
}

char *dialect_out_error(DialectOut *d, const char *type, const char *message, const char *param) {
    JsonBuf out; jb_init(&out); jb_raw(&out, "");
    JsonBuf e; jb_init(&e);
    if (d->info.dialect == DIALECT_RESPONSES) {
        /* The error event, then the response itself, failed with it. */
        const char *code = strcmp(type, "rate_limit_error") == 0 ? "rate_limit_exceeded" : "server_error";
        resp_event_head(&e, d, "error");
        jb_raw(&e, ","); jb_key(&e, "code"); jb_str(&e, code);
        jb_raw(&e, ","); jb_key(&e, "message"); jb_str(&e, message);
        jb_raw(&e, ","); jb_key(&e, "param"); jb_str(&e, param);
        jb_raw(&e, "}");
        char *t = jb_finish(&e); if (t) sse(&out, "error", t); free(t);
        d->err_code = code;
        d->err_msg = message;
        jb_init(&e);
        resp_event_head(&e, d, "response.failed");
        jb_raw(&e, ",\"response\":"); resp_object(&e, d, "failed", NULL, 0, 0, 0); jb_raw(&e, "}");
        d->err_code = d->err_msg = NULL;
        t = jb_finish(&e); if (t) sse(&out, "response.failed", t); free(t);
        return jb_finish(&out);
    }
    /* Anthropic's error types: a request the client must change, an
     * overloaded server (retry), or the server's own failure. */
    const char *atype = strcmp(type, "invalid_request_error") == 0 ? "invalid_request_error"
                      : strcmp(type, "rate_limit_error") == 0 || strcmp(type, "engine_restarted") == 0
                          ? "overloaded_error" : "api_error";
    jb_raw(&e, "{\"type\":\"error\",\"error\":{"); jb_key(&e, "type"); jb_str(&e, atype);
    jb_raw(&e, ","); jb_key(&e, "message"); jb_str(&e, message); jb_raw(&e, "}}");
    char *t = jb_finish(&e); if (t) sse(&out, "error", t); free(t);
    return jb_finish(&out);
}

char *dialect_out_as_messages(const DialectOut *d) {
    JsonBuf jb; jb_init(&jb);
    jb_raw(&jb, "[{\"role\":\"assistant\",\"content\":");
    if (d->have_text || d->n_calls == 0) jb_str(&jb, d->text.buf ? d->text.buf : ""); else jb_raw(&jb, "null");
    if (d->n_calls > 0) {
        jb_raw(&jb, ",\"tool_calls\":[");
        for (int k = 0; k < d->n_calls; k++) {
            jb_raw(&jb, k ? ",{" : "{");
            jb_key(&jb, "id"); jb_str(&jb, d->calls[k].call_id);
            jb_raw(&jb, ",\"type\":\"function\",\"function\":{"); jb_key(&jb, "name"); jb_str(&jb, d->calls[k].name);
            jb_raw(&jb, ","); jb_key(&jb, "arguments"); jb_str(&jb, d->calls[k].arguments); jb_raw(&jb, "}}");
        }
        jb_raw(&jb, "]");
    }
    jb_raw(&jb, "}]");
    return d->oom ? (jb_free(&jb), NULL) : jb_finish(&jb);
}

/* ── The response store ─────────────────────────────────────────────────── */

typedef struct {
    char   id[64];
    char   owner[65];             /* auth_request_owner of the request that stored it */
    char  *messages;
    char  *response;              /* the response object, or NULL */
    size_t bytes;
} StoreEntry;

static pthread_mutex_t g_store_mu = PTHREAD_MUTEX_INITIALIZER;
static StoreEntry      g_store[RESP_STORE_MAX];   /* a ring, oldest at g_store_head */
static int             g_store_head, g_store_n;
static size_t          g_store_bytes;

static void store_drop_oldest(void) {
    StoreEntry *e = &g_store[g_store_head];
    g_store_bytes -= e->bytes;
    free(e->messages);
    free(e->response);
    memset(e, 0, sizeof(*e));
    g_store_head = (g_store_head + 1) % RESP_STORE_MAX;
    g_store_n--;
}

void resp_store_put(const char *id, const char *owner, const char *messages_json, const char *response_json) {
    size_t bytes = strlen(messages_json) + 1 + (response_json ? strlen(response_json) + 1 : 0);
    if (bytes > RESP_STORE_MAX_BYTES) return;   /* one conversation larger than the store: not kept */
    char *copy = strdup(messages_json), *resp = response_json ? strdup(response_json) : NULL;
    if (!copy || (response_json && !resp)) { free(copy); free(resp); return; }
    pthread_mutex_lock(&g_store_mu);
    while (g_store_n > 0 && (g_store_n == RESP_STORE_MAX || g_store_bytes + bytes > RESP_STORE_MAX_BYTES))
        store_drop_oldest();
    StoreEntry *e = &g_store[(g_store_head + g_store_n) % RESP_STORE_MAX];
    snprintf(e->id, sizeof(e->id), "%s", id);
    snprintf(e->owner, sizeof(e->owner), "%s", owner ? owner : "");
    e->messages = copy;
    e->response = resp;
    e->bytes = bytes;
    g_store_bytes += bytes;
    g_store_n++;
    pthread_mutex_unlock(&g_store_mu);
}

/* A copy of the entry's messages (what 0) or response (what 1). */
static char *store_get(const char *id, const char *owner, int what) {
    char *out = NULL;
    if (!owner) owner = "";
    pthread_mutex_lock(&g_store_mu);
    for (int k = 0; k < g_store_n; k++) {
        const StoreEntry *e = &g_store[(g_store_head + k) % RESP_STORE_MAX];
        if (strcmp(e->id, id) != 0 || strcmp(e->owner, owner) != 0) continue;
        const char *s = what ? e->response : e->messages;
        out = s ? strdup(s) : NULL;
        break;
    }
    pthread_mutex_unlock(&g_store_mu);
    return out;
}

char *resp_store_get(const char *id, const char *owner) { return store_get(id, owner, 0); }

char *resp_store_get_response(const char *id, const char *owner) { return store_get(id, owner, 1); }

void resp_store_clear(void) {
    pthread_mutex_lock(&g_store_mu);
    while (g_store_n > 0) store_drop_oldest();
    g_store_head = 0;
    pthread_mutex_unlock(&g_store_mu);
}
