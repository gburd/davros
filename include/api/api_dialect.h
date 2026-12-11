#ifndef TN_API_DIALECT_H
#define TN_API_DIALECT_H

/*
 * api/api_dialect — OpenAI Responses (POST /v1/responses) and Anthropic
 * Messages (POST /v1/messages) on top of the chat path (2026-11-17,
 * ROADMAP 3.12).
 *
 * Request side: each body is translated to a /v1/chat/completions body
 * (messages, tools, tool_choice, sampling fields), which then runs as any
 * chat request. Reply side: DialectOut turns the chat path's pieces of a
 * reply (reasoning, text, tool calls, the finish) into the endpoint's own
 * shape: a whole JSON object, or the documented sequence of SSE events
 * (Responses: response.created .. response.completed with sequence_number;
 * Messages: message_start, content_block_start/delta/stop, message_delta,
 * message_stop).
 *
 * Responses' previous_response_id needs the earlier turns: a bounded store
 * keeps each finished response's conversation (the chat messages it was
 * given plus its own output) under its id, oldest dropped first. The id is
 * the only secret between clients that share a server (128 random bits,
 * http_server.c make_id), and each entry is readable only with the API key
 * that stored it (auth_request_owner).
 *
 * Ollama's native routes (POST /api/chat and /api/generate, row 3-98) run
 * the same way: dialect_ollama_to_chat translates the body, and DialectOut
 * writes the reply as Ollama's NDJSON (one JSON object a line, "done": true
 * on the last, with its counts and durations), or one object unstreamed.
 */

#include <stddef.h>
#include <stdint.h>

enum {
    DIALECT_CHAT = 0, DIALECT_RESPONSES, DIALECT_MESSAGES,
    DIALECT_OLLAMA_CHAT, DIALECT_OLLAMA_GENERATE
};

/* 1 for the Ollama dialects. */
int dialect_is_ollama(int dialect);

#define RESP_STORE_MAX       256          /* stored responses (previous_response_id) */
#define RESP_STORE_MAX_BYTES (64u << 20)  /* their conversations, in all */

/* Translates a Responses body to a chat body (heap, NULL with the reason
 * in err; *param names the field). prev_messages: the stored conversation
 * of previous_response_id (a JSON array), or NULL. On success *stream and
 * *store say what the request asked for, and *prev_id gets its
 * previous_response_id ("" when none) so the caller can look it up first:
 * call with prev_messages NULL to learn the id, then again with them. */
char *dialect_responses_to_chat(const char *body, const char *prev_messages, int *stream, int *store,
                                char *prev_id, size_t prev_id_size,
                                const char **param, char *err, size_t err_size);

/* Translates a Messages body to a chat body (heap, NULL with the reason in
 * err; *param names the field). */
char *dialect_messages_to_chat(const char *body, int *stream, const char **param, char *err, size_t err_size);

/* The same for a /v1/messages/count_tokens body (row 3-109): the
 * Messages body without max_tokens; stream does not apply. */
char *dialect_count_tokens_to_chat(const char *body, const char **param, char *err,
                                   size_t err_size);

/* One reply being written in a dialect. The caller feeds it the reply's
 * parts in order and writes what each call returns (heap text, NULL when
 * nothing is due). */
typedef struct DialectOut DialectOut;

typedef struct {
    int         dialect;           /* DIALECT_RESPONSES / DIALECT_MESSAGES */
    int         stream;
    const char *id;                /* the response or message id */
    const char *model;
    long long   created;
    const char *previous_id;       /* Responses: previous_response_id, or NULL */
} DialectInfo;

DialectOut *dialect_out_new(const DialectInfo *info);
void dialect_out_free(DialectOut *d);

/* Streaming: the events that open the reply. The part and end calls below
 * put them first themselves when they have not gone out; NULL once sent. */
char *dialect_out_begin(DialectOut *d);
/* A piece of reasoning or text, as it arrives. */
char *dialect_out_reasoning(DialectOut *d, const char *text);
char *dialect_out_text(DialectOut *d, const char *text);
/* A complete tool call. */
char *dialect_out_tool_call(DialectOut *d, const char *call_id, const char *name, const char *arguments);
/* The end: finish is the chat finish_reason ("stop", "length",
 * "tool_calls", ...). Streaming: the closing events; whole: the body. */
char *dialect_out_end(DialectOut *d, const char *finish, int prompt_tokens, int completion_tokens,
                      int cached_tokens);
/* Streaming: the events that end a reply that failed after its stream
 * began, in the endpoint's shape (no "[DONE]": neither API has one).
 * Responses: "error" then "response.failed"; Messages: "error" with
 * {"type":"error","error":{type, message}}. type is the chat path's error
 * type (invalid_request_error, rate_limit_error, engine_restarted,
 * server_error); param names the field at fault, or NULL. */
char *dialect_out_error(DialectOut *d, const char *type, const char *message, const char *param);
/* Responses: the reply's output items as chat messages (a JSON array of
 * one assistant message, with tool_calls when it called tools), for the
 * store. Heap, NULL out of memory. */
char *dialect_out_as_messages(const DialectOut *d);

/* Responses: the finished response object (as GET /v1/responses/{id}
 * returns it, also after a stream), with the finish and usage of
 * dialect_out_end. Heap, NULL out of memory. */
char *dialect_out_response_json(DialectOut *d, const char *finish, int prompt_tokens, int completion_tokens,
                                int cached_tokens);

/* The store for previous_response_id and GET /v1/responses/{id}.
 * Thread-safe. owner: the auth_request_owner() of the request ("" or NULL
 * when the server has no API key). response_json may be NULL. */
void  resp_store_put(const char *id, const char *owner, const char *messages_json, const char *response_json);
/* A heap copy of the conversation stored under id by owner, or NULL (no
 * such id, or another key's). */
char *resp_store_get(const char *id, const char *owner);
/* A heap copy of the response object stored under id by owner, or NULL. */
char *resp_store_get_response(const char *id, const char *owner);
void  resp_store_clear(void);

/* Joins two JSON arrays of messages into one (heap, NULL out of memory). */
char *dialect_join_arrays(const char *a, const char *b);

/* ── Ollama ─────────────────────────────────────────────────────────────── */

/* What an Ollama body asked for beside the chat body it becomes. */
typedef struct {
    int  stream;      /* Ollama streams unless "stream": false */
    int  ping;        /* no messages (chat) or an empty prompt (generate): load, run nothing */
    int  raw;         /* /api/generate "raw": the body is a /v1/completions body */
    char model[128];  /* the model as named, which every reply line repeats */
} OllamaReq;

/* Translates an /api/chat (generate 0) or /api/generate (generate 1) body
 * to a /v1/chat/completions body, or with "raw" a /v1/completions body
 * (heap; NULL with the reason in err and the field in *param). Options
 * davros has map to its fields; the runtime options of a model load
 * (num_ctx, num_gpu, ...) are accepted and ignored; images, suffix,
 * template, context, logprobs and typical_p other than 1 are refused. */
char *dialect_ollama_to_chat(const char *body, int generate, OllamaReq *oq, const char **param,
                             char *err, size_t err_size);

/* The durations of the reply's last line, in nanoseconds: the request's
 * time in all, its prompt's evaluation and its generation. Before
 * dialect_out_end. */
void dialect_out_timing(DialectOut *d, int64_t total_ns, int64_t prompt_ns, int64_t eval_ns);

/* The reply to an Ollama request with nothing to run (OllamaReq.ping):
 * {"model", "created_at", "done": true, "done_reason": reason} and an
 * empty message or response. Heap, NULL out of memory. */
char *dialect_ollama_ping(int generate, const char *model, const char *reason);

/* unix_ns (xtc_clock_real) as RFC 3339 UTC with nanoseconds
 * ("2026-12-10T13:20:01.123456789Z"), Ollama's timestamps. */
void dialect_ollama_time(int64_t unix_ns, char *buf, size_t size);

#endif /* TN_API_DIALECT_H */
