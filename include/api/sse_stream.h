#ifndef TN_SSE_STREAM_H
#define TN_SSE_STREAM_H

/*
 * api/sse_stream — the JSON bodies of POST /v1/chat/completions and
 * POST /v1/completions, whole or as streamed chunks, in OpenAI's shapes
 * (checked against vLLM's protocol models, vllm/entrypoints/openai/
 * {chat_completion,completion}/protocol.py):
 *
 *   chat, whole      {"id","object":"chat.completion","created","model",
 *                     "choices":[{"index","message":{"role","content","tool_calls"?},
 *                                 "logprobs","finish_reason"}],"usage"}
 *   chat, chunk      {"object":"chat.completion.chunk", ...
 *                     "choices":[{"index","delta":{"content"},"logprobs","finish_reason"}]}
 *   completion       {"object":"text_completion", ...
 *                     "choices":[{"index","text","logprobs","finish_reason"}]}
 *
 * A chunk with no choices and a usage object is the stream's usage chunk.
 * Log-probabilities come from the generation as LogprobList rows (below)
 * and are written as chat's {"content":[{"token","logprob","bytes",
 * "top_logprobs"}]} or the legacy completions {"tokens","token_logprobs",
 * "top_logprobs","text_offset"}.
 */

#include "tokenizer/tokenizer.h"
#include <stddef.h>

/* One (token id, log-probability) pair. lp is NAN for a token that has no
 * log-probability (the first prompt token of an echo). */
typedef struct { int id; float lp; } LpPair;

/* Log-probability rows, one per token: the token itself, then `stride - 1`
 * alternatives, most likely first (id -1 pads a row with fewer). */
typedef struct {
    int     stride;
    int     n, cap;
    LpPair *v;
} LogprobList;

/* Parses one GenSession logprob record "id lp[ id lp]..." (gen_params.h,
 * without its 2-byte header) and appends it as a row. stride must be set.
 * Returns 0, or -1 on a malformed record or out of memory. */
int  lp_list_add_record(LogprobList *l, const char *rec);
void lp_list_free(LogprobList *l);

/* One choice in a body. */
typedef struct {
    int                index;
    const char        *text;          /* message content / delta / completion text; NULL = none */
    const char        *finish_reason; /* NULL = null */
    /* Chat: the message's (or delta's) tool_calls, a JSON array as text
     * (tool_calls_json); NULL = none. A whole message with tool calls and
     * no text has content null. */
    const char        *tool_calls;
    /* Chat: the message's reasoning_content (NULL or "": none), or a
     * chunk's delta.reasoning_content (NULL: none). */
    const char        *reasoning;
    const LogprobList *lp;            /* NULL = "logprobs": null */
    int                lp_from, lp_to; /* rows of lp in this body */
    /* Completions: text_offset of row lp_from; advanced past the rows
     * written, so a stream's offsets continue across chunks. */
    long              *text_offset;
} RespChoice;

/* llama.cpp's "timings" object, next to the usage: the prompt tokens run
 * (not those reused from the cache) and the ms from the request's start on
 * the engine to its first token, then the tokens after the first and the ms
 * they took. */
typedef struct {
    int    prompt_n, cache_n, predicted_n;
    double prompt_ms, predicted_ms;
} RespTimings;

typedef struct {
    const char       *id;            /* "chatcmpl-..." / "cmpl-..." */
    const char       *model;
    long long         created;
    int               completions;   /* text_completion shape */
    int               chunk;         /* a streamed chunk (chat: delta, chunk object) */
    const Tokenizer  *tok;           /* token text for logprobs */
    const RespChoice *choices;
    int               n_choices;
    int               with_usage;
    int               sse;           /* wrap as one SSE event: "data: " ... "\n\n" */
    int               prompt_tokens, completion_tokens, cached_tokens;
    const RespTimings *timings;      /* with the usage; NULL = none */
} RespDesc;

/* The body as a heap string (caller frees), or NULL out of memory. */
char *resp_json(const RespDesc *d);

#endif /* TN_SSE_STREAM_H */
