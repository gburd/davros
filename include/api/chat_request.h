#ifndef TN_CHAT_REQUEST_H
#define TN_CHAT_REQUEST_H

/*
 * Phase 21 — OpenAI-Compatible API Layer
 *
 * Data structures for chat completion requests and responses.
 * Matches the OpenAI /v1/chat/completions schema.
 */

#include "reasoning/mcts_options.h"
#include <stdbool.h>
#include "core/error.h"

#define CHAT_MAX_MESSAGES   64
#define CHAT_MAX_ROLE_LEN   32
#define CHAT_MAX_CONTENT    65536   /* 64 KiB per message */
#define CHAT_MAX_MODEL_LEN  128
#define CHAT_MAX_STOP       8       /* == GEN_MAX_STOP */
#define CHAT_MAX_TEMPLATE   65536   /* per-request "chat_template" cap (2026-10-19) */
#define CHAT_MAX_LOGIT_BIAS 300     /* "logit_bias" entries (OpenAI's limit) */
#define CHAT_MAX_STOP_IDS   128     /* "stop_token_ids" (vLLM's MAX_NUM_STOP_TOKEN_IDS) */

/* ChatRequest.set_mask bits: which optional fields the client sent. */
enum {
    CHAT_SET_TEMPERATURE   = 1u << 0,
    CHAT_SET_TOP_P         = 1u << 1,
    CHAT_SET_MAX_TOKENS    = 1u << 2,
    CHAT_SET_TOP_K         = 1u << 3,
    CHAT_SET_MIN_P         = 1u << 4,
    CHAT_SET_REP_PENALTY   = 1u << 5,
    CHAT_SET_PRES_PENALTY  = 1u << 6,
    CHAT_SET_FREQ_PENALTY  = 1u << 7,
    CHAT_SET_PENALTY_N     = 1u << 8,
    CHAT_SET_SEED          = 1u << 9,
    CHAT_SET_STOP          = 1u << 10,
    CHAT_SET_WATERMARK     = 1u << 11,
    CHAT_SET_WM_GAMMA      = 1u << 12,
    CHAT_SET_WM_DELTA      = 1u << 13,
    CHAT_SET_JSON_MODE     = 1u << 14,
    CHAT_SET_CACHE_PROMPT  = 1u << 15,
    CHAT_SET_BEST_OF       = 1u << 16,
    CHAT_SET_IGNORE_EOS    = 1u << 17,
    CHAT_SET_CHAT_TEMPLATE = 1u << 18,
    CHAT_SET_MCTS          = 1u << 19,
    CHAT_SET_MIN_TOKENS    = 1u << 20,
    CHAT_SET_SPECULATIVE   = 1u << 21
};

/* "tool_choice" / "function_call". */
enum { TOOL_CHOICE_DEFAULT = 0, TOOL_CHOICE_NONE, TOOL_CHOICE_AUTO, TOOL_CHOICE_REQUIRED,
       TOOL_CHOICE_NAMED };

/* ── Single chat message ─────────────────────────────────────────────────── */
typedef struct {
    char role[CHAT_MAX_ROLE_LEN];       /* "system" | "user" | "assistant" */
    char *content;                      /* Heap-allocated, NULL-terminated  */
    /* Phase 22.2: set when `content` was the OpenAI "content parts" array
     * form (text + image_url) rather than a plain string — carries the
     * image's data: URL (heap-allocated, NULL-terminated). NULL for
     * ordinary text-only messages. */
    char *image_data_url;
} ChatMessage;

enum { GUIDED_NONE = 0, GUIDED_REGEX, GUIDED_CHOICE, GUIDED_GRAMMAR };

/* ── Parsed request from POST /v1/chat/completions ──────────────────────── */
typedef struct {
    char          model[CHAT_MAX_MODEL_LEN];
    /* "lora": the LoRA adapter's name ("": none named; the "model" field
     * may name one too, api_lora_resolve). */
    char          lora[CHAT_MAX_MODEL_LEN];
    ChatMessage   messages[CHAT_MAX_MESSAGES];
    int           num_messages;
    float         temperature;          /* default 1.0  */
    float         top_p;                /* default 1.0  */
    int           max_tokens;           /* default 512  */
    bool          stream;               /* default false */
    /* Phase 20: OpenAI-style `"response_format": {"type": "json_object"}`
     * (grammar-masked to any syntactically valid JSON; json_schema below). */
    bool          json_mode;            /* default false */

    /* Extended sampling / generation fields. Each is honored only when its
     * CHAT_SET_* bit is set in `set_mask` — absent fields fall back to the
     * server-side defaults (CLI flags), see api/request_params.h. */
    unsigned      set_mask;
    int           top_k;
    float         min_p;
    float         repetition_penalty;   /* "repetition_penalty" or "repeat_penalty" */
    float         presence_penalty;
    float         frequency_penalty;
    int           penalty_last_n;       /* "penalty_last_n" or "repeat_last_n" */
    long long     seed;
    char         *stop[CHAT_MAX_STOP];  /* heap strings; "stop": "x" or ["x","y"] */
    int           n_stop;
    /* Phase 33: "watermark": {"enabled": bool, "key": str, "gamma": n, "delta": n} */
    bool          watermark_enabled;
    char         *watermark_key;        /* heap; NULL = use the server's key */
    float         watermark_gamma;
    float         watermark_delta;
    /* Phase 21.5: "cache_prompt": false forces a full prefill for this request. */
    bool          cache_prompt;
    /* Phase 30: "best_of": N candidates, return the most likely one. */
    int           best_of;
    /* "ignore_eos": true keeps generating to max_tokens (llama.cpp server name). */
    bool          ignore_eos;
    /* "chat_template": Jinja template replacing the model's for this request
     * (heap; NULL = server's). Ignored when the server runs
     * --no-request-template. */
    char         *chat_template;
    /* Phase 30: "mcts": N (simulations) or {"simulations", "expand",
     * "max_depth", "step_tokens", "c", "temperature"}; 0 fields = server's. */
    MctsOptions   mcts;
    /* "stream_options": {"include_usage": bool}. true: a stream ends with
     * a usage chunk with no choices; false: the usage rides on the last
     * finish_reason chunk. */
    bool          include_usage;
    /* 2026-11-10: the first OpenAI field the request sets to something this
     * server cannot honour (tools, response_format json_schema, unknown
     * stream_options keys), or NULL.
     * The server answers 400 naming it instead of ignoring it. Unknown keys
     * are not recorded here: they stay ignored. Static strings. */
    const char   *unsupported;      /* the field ("param" in the error) */
    const char   *unsupported_why;  /* the message */
    /* The first field whose value is out of range or of the wrong type
     * (400 invalid_request_error naming it), or NULL. Static strings. */
    const char   *invalid;
    const char   *invalid_why;
    /* "logprobs": chat sends a boolean, /v1/completions an integer N (top N
     * alternatives); which one the endpoint accepts is checked by the
     * server. logprobs_kind 0 = absent or null, 1 = boolean, 2 = number. */
    int           logprobs_kind;
    int           logprobs_value;
    int           top_logprobs;     /* chat "top_logprobs" (0 when absent) */
    /* "logit_bias": {"<token id>": bias, ...}; biases clamped to [-100, 100].
     * Ids are checked against the vocabulary by the server. Heap arrays. */
    int          *bias_ids;
    float        *bias_vals;
    int           n_bias;
    /* "stop_token_ids": [id, ...] (heap), checked like bias_ids. */
    int          *stop_ids;
    int           n_stop_ids;
    int           min_tokens;       /* "min_tokens" (CHAT_SET_MIN_TOKENS) */
    int           priority;         /* "priority": admission order, lower first (vLLM); 0 */
    /* "cache_salt" (vLLM): a hash of it joins the prefix-cache key, so only
     * requests with the same salt share cached KV; 0 = no salt. */
    unsigned long long cache_salt;
    /* "session_id" (vLLM): the conversation or agent session the request
     * belongs to, "" when absent (the X-Session-ID header may set it; the
     * body wins). KV block events name it; --engines routes by it. */
    char          session_id[128];
    /* "steering": {"vector", "scale", "mode", "layers": [a, b]} (ROADMAP
     * 3.16): one of the server's --control-vector files by name, in place of
     * the default; "vector": null or absent = no steering. has_steering 0:
     * the server's default applies. */
    int           has_steering;
    char          steer_vector[64];
    float         steer_scale;     /* 1 when absent */
    int           steer_project;   /* "mode": "project" (ds4) instead of "add" */
    int           steer_l0, steer_l1;  /* -1 = the server's range */
    bool          speculative;      /* "speculative" (CHAT_SET_SPECULATIVE): prompt-lookup drafts */
    /* "response_format": {"type": "json_schema", "json_schema": {"name",
     * "schema", "strict"}}: the schema as sent (heap JSON text), or NULL.
     * The server compiles it to a grammar before admission. */
    char         *json_schema;
    /* vLLM's structured outputs besides a schema: "structured_outputs":
     * {"regex" | "choice" | "grammar" | "json": ...}, or the older
     * top-level "guided_regex", "guided_choice", "guided_grammar",
     * "guided_json". guided_kind GUIDED_*; guided_text the regex, the
     * GBNF, or the choice list as JSON text (heap). A "json" value goes
     * to json_schema. Two constraints in one request are invalid. */
    int           guided_kind;
    char         *guided_text;
    int           n_constraints;    /* response_format / structured_outputs / guided_* kinds seen */
    /* The field that gave the constraint ("param" in a 400), static. */
    const char   *constraint_param;
    /* "tools" (or the legacy "functions", tools_legacy 1): the array as
     * sent (heap JSON text), NULL when absent or empty. */
    char         *tools_json;
    int           tools_legacy;
    int           tool_choice;          /* TOOL_CHOICE_* */
    char          tool_choice_name[65]; /* TOOL_CHOICE_NAMED */
    bool          parallel_tool_calls;  /* default true */
    /* "messages" as sent (heap JSON text), for templates that render tool
     * calls and tool results; has_tool_turns when one message carries
     * tool_calls or has role "tool". */
    char         *messages_json;
    bool          has_tool_turns;
    int           n;                /* "n": choices (default 1; the server caps it at --max-n) */
    /* "chat_template_kwargs": an object of variables for the template (e.g.
     * {"enable_thinking": false}), as sent (heap JSON text), or NULL. */
    char         *template_kwargs;
    /* "reasoning_format": REASONING_FORMAT_* (reasoning_split.h), -1 = the
     * server's; "reasoning_budget_tokens" (or "thinking_budget_tokens"):
     * -2 = the server's, -1 = no limit, else thinking tokens. */
    int           reasoning_format;
    int           reasoning_budget;
} ChatRequest;

/* ── Lifecycle ───────────────────────────────────────────────────────────── */

/* Initialise a ChatRequest to safe defaults. Must be called before
 * chat_request_parse() to ensure consistent starting state. */
void chat_request_init(ChatRequest *req);

/* Release heap-allocated message content fields. Safe to call on a
 * zero-initialised or partially-parsed struct. */
void chat_request_free(ChatRequest *req);

/* Parse a JSON request body (NUL-terminated) into *req.
 * req must have been initialised with chat_request_init() first.
 * Returns TN_OK on success or TN_ERR_JSON_PARSE / TN_ERR_INVALID_ARGS. */
TernaryError chat_request_parse(const char *json_body, ChatRequest *req);

#endif /* TN_CHAT_REQUEST_H */
