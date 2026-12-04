#ifndef TN_TOOL_REPLAY_H
#define TN_TOOL_REPLAY_H

/*
 * api/tool_replay — exact tool-call replay (ROADMAP 3.12, ds4 §4.11,
 * 2026-11-21).
 *
 * A chat template re-renders an assistant turn's tool calls from their
 * JSON (tojson), which need not give the bytes the model sampled (key
 * order, spaces, the text around the call). The next request's prompt then
 * differs from the KV the reply left in the cache, and its prefix is
 * computed again. So when a reply makes tool calls, the server keeps the
 * text it sampled for that turn under the calls' ids; when a later
 * request's history holds an assistant message with exactly those calls
 * (the same ids, names, arguments and content), that message is rendered
 * as the sampled text, and the prompt continues the cached KV byte for byte.
 *
 * A message is replaced only for the API key (owner) that made the reply
 * (without --api-key every client is owner ""), and only by text sampled
 * for it: the calls and content the client was given, plus whatever the tool
 * parser left out of them (the text around a call's markup). A turn whose
 * text holds a reasoning block (`</think>`) is not kept: templates differ
 * on earlier reasoning (Qwen3 renders it only after the last user turn and
 * only when the client sends it back; DeepSeek drops it), so the template
 * renders such a turn; so does a Gemma 4 turn (the server does not keep
 * it: its template writes the tool results inside the model turn, through
 * the turn's tool_calls). The store is a ring of TOOL_REPLAY_MAX turns and
 * TOOL_REPLAY_MAX_BYTES, oldest dropped first. Thread-safe.
 */

#include "api/tool_calls.h"

#define TOOL_REPLAY_MAX       1024
#define TOOL_REPLAY_MAX_BYTES (16u << 20)

/* Keeps one assistant turn: the text sampled (raw), the content the client
 * was given, and its calls (ids, names, compact arguments). Does nothing
 * when raw holds a reasoning block. */
void tool_replay_put(const char *owner, const char *raw, const char *content, const ToolCall *calls, int n);

/* The messages (a JSON array) with every assistant message that matches a
 * kept turn of owner rendered as that turn's text: {"role": "assistant",
 * "content": raw}. Returns a heap copy and sets *n_replayed, or NULL when
 * nothing matched (or the text is not a JSON array). */
char *tool_replay_apply(const char *messages_json, const char *owner, int *n_replayed);

void tool_replay_clear(void);

#endif /* TN_TOOL_REPLAY_H */
