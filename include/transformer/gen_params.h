#ifndef TN_GEN_PARAMS_H
#define TN_GEN_PARAMS_H

/*
 * gen_params.h — every per-request generation knob in one value.
 *
 * Filled from CLI flags (main.c), from server-side defaults + the JSON
 * request (src/api/), or from the web UI (which only talks to the API).
 * Nothing here is a compile-time constant: defaults are documented in
 * gen_params_default() and every field is overridable per request.
 */

#include <stdatomic.h>
#include <stdbool.h>
#include "sampling/sampler_chain.h"
#include "sampling/gbnf_lazy.h"
#include "sampling/watermark.h"
#include "kv_cache/prefix_cache.h"
#include "kv_cache/prompt_store.h"
#include "transformer/steering.h"

#define GEN_MAX_STOP 8

typedef enum {
    GEN_FINISH_STOP = 0,  /* EOS or a stop sequence */
    GEN_FINISH_LENGTH,    /* max_tokens or context length reached */
    GEN_FINISH_CANCELLED, /* the token callback asked to stop */
    GEN_FINISH_ERROR      /* template/tokenization failure, nothing generated */
} GenFinishReason;

/* Filled by generate_ex() when GenerationParams.stats is non-NULL. */
typedef struct {
    int             prompt_tokens;
    int             completion_tokens;
    int             cached_tokens;  /* prompt tokens reused from the prefix cache */
    GenFinishReason finish_reason;
    double          tokens_per_sec; /* 0 when fewer than 2 tokens */
    /* Sum of log p(token) over emitted tokens under the raw model
     * distribution; only filled when GenerationParams.compute_logprobs. */
    double          sum_logprob;
    bool            hit_eos;        /* ended on an end-of-generation token (vs a stop string) */
    /* Why finish_reason is GEN_FINISH_ERROR when the request's grammar
     * caused it (a grammar limit, gbnf_state_error); "" otherwise. */
    char            grammar_error[128];
    /* Why the chat template failed to render the prompt (its own message,
     * e.g. "line 17: 'undefined' has no method 'items'"); "" otherwise. */
    char            template_error[160];
    /* --isolate-engine's request traces (api/req_trace.c): the engine's
     * batched steps while the job ran and their rows, counted in the
     * engine process, where the steps' trace records are. */
    long long       trace_steps, trace_rows;
} GenerationStats;

/* "stop" | "length" | "cancelled" | "error" — OpenAI finish_reason strings. */
const char *gen_finish_reason_str(GenFinishReason r);

typedef struct {
    int             max_tokens;
    SamplerSettings sampler;
    long long       seed;          /* < 0 = time-based (non-reproducible) */
    bool            json_mode;     /* Phase 20 grammar-constrained JSON   */
    /* A compiled GBNF grammar the output must match (response_format
     * json_schema, tool calls); NULL = none. Borrowed and shared: each
     * session keeps its own state in it. Overrides json_mode. */
    const struct GbnfGrammar *grammar;
    /* The grammar is tool_grammar()'s with an optional reasoning block
     * first: when the prompt opened <think>, the grammar starts past it. */
    bool            grammar_think;
    /* trigger.word set: the grammar is lazy (tool_grammar_lazy(), row
     * 3-108): it applies from each place the reply writes the word until
     * it may end (sampling/gbnf_lazy.h), and the reply is free elsewhere. */
    GbnfTrigger     grammar_trigger;
    bool            ignore_eos;    /* --ignore-eos / "ignore_eos": EOS logits masked, so
                                      generation runs to max_tokens (benchmarks) */
    bool            raw_prompt;    /* --raw-prompt: feed the prompt verbatim (BOS + text),
                                      skipping the model's embedded chat template */
    WatermarkConfig watermark;     /* Phase 33, disabled by default        */

    /* Conversation for chat-template models. When n_messages > 0 the GGUF
     * chat template renders this whole history (system/user/assistant
     * turns) instead of the single `prompt` argument. Borrowed pointers. */
    const char *const *roles;
    const char *const *contents;
    int                n_messages;
    /* The conversation as OpenAI messages JSON (tool_calls, role "tool")
     * and the tools to offer (JSON array), rendered through the template's
     * structured input (chat_template_render). messages_json replaces
     * roles/contents when set. Borrowed; NULL = unused. */
    const char        *messages_json;
    const char        *tools_json;
    /* More template variables (a JSON object, the API's
     * "chat_template_kwargs", e.g. {"enable_thinking": false}); rendering
     * then goes through the structured input. Borrowed; NULL = none. */
    const char        *template_kwargs;
    /* strftime_now()'s time for the chat template, Unix seconds UTC (0 =
     * the current local time). --eval-vectors sets a fixture's "now" so
     * the prompt renders the day the reference was recorded. */
    long long          template_now;
    /* Thinking tokens allowed inside a <think> block before the session
     * writes "</think>" itself and the answer begins (-1 = no limit). The
     * block is the one the reply opens with, or the one the prompt left
     * open (DeepSeek-R1). gen_params_default sets -1. */
    int                reasoning_budget;

    /* Optional system prompt, prepended as a "system" turn when the
     * template path renders a single prompt (ignored if `roles` already
     * starts with a system message). Borrowed. */
    const char *system_prompt;

    /* Jinja chat template overriding the tokenizer's for this call (an API
     * request's "chat_template"); NULL = tok->chat_template. Borrowed. */
    const char *chat_template;

    /* Text the assistant turn already starts with: appended after the
     * rendered template (or the raw prompt) so generation continues it —
     * Phase 30 MCTS extends a partial reasoning path this way. Borrowed. */
    const char *assistant_prefix;

    /* OpenAI-style stop strings (borrowed). */
    const char *stop[GEN_MAX_STOP];
    int         n_stop;

    /* "logit_bias": bias_vals[i] is added to token bias_ids[i]'s logit before
     * sampling (after the raw copy logprobs read). Borrowed. */
    const int   *bias_ids;
    const float *bias_vals;
    int          n_bias;
    /* "stop_token_ids": generation ends on any of these, as on EOS (the token
     * is not emitted). Borrowed. */
    const int   *stop_token_ids;
    int          n_stop_token_ids;
    /* "min_tokens": until this many tokens are generated, end-of-generation
     * tokens and stop_token_ids cannot be sampled and stop strings are not
     * matched (they are searched for in the text after these tokens). */
    int          min_tokens;

    /* Phase 21.5: KV prefix reuse across calls on the same RunState. NULL =
     * disabled (always recompute the whole prompt). Owned by the caller
     * (the API server keeps one per RunState). */
    PrefixCache *prefix_cache;
    /* Phase 26: multi-entry snapshot store consulted when the live prefix
     * cache matches less than a stored sequence. Requires prefix_cache. */
    PromptStore *prompt_store;
    /* "cache_salt" key (0 = none): cached KV written under another salt is
     * not reused (KvKey.salt, gen_params_kv_key). */
    unsigned long long cache_salt;
    /* "session_id" (vLLM; or the X-Session-ID header): the conversation the
     * request belongs to, for KV block events (a stored block names it) and
     * for routing between engines. Borrowed (the request's), "" = none. */
    const char *session_id;
    /* The server's prefill device (--device openvino; 0 = none): prompt K/V
     * it computed is cached under this key (KvKey.dev), so a CPU-only server
     * never reads it from the disk store and the reverse. */
    unsigned long long kv_dev;
    /* Activation steering for this generation (the server's default or the
     * request's "steering"); v NULL = none. The session puts it on its
     * RunState for its rows; KV computed under one steering is not reused
     * under another (KvKey.steer). */
    SteerUse    steer;

    /* The LoRA adapter this request runs (multi-LoRA serving, ROADMAP 3.8),
     * or NULL for the base model. Borrowed: the server holds a reference
     * for the request's life (engine/lora_registry.h). The server's batch
     * core and exclusive jobs copy it to RunState.active_lora; the CLI
     * sets active_lora itself, and the REPL puts the same adapter here so
     * its caches key by it (KvKey.lora). */
    const struct LoRAWeights *lora;
    /* ROADMAP 3.15: the disk KV checkpoint store (NULL: none). Consulted
     * where prompt_store would be (F32 generic KV, prefix_cache set): a
     * token prefix longer than the caches' loads K/V from disk, and a cold
     * prefill writes a checkpoint once the prompt is computed. */
    struct KvStore *kv_store;

    /* Phase 30: accumulate GenerationStats.sum_logprob (costs one logits
     * copy + log-sum-exp per generated token; off by default). */
    bool compute_logprobs;

    /* Callback framing for readers that multiplex streams (the API server).
     * Non-zero: every piece the callback gets starts with a kind byte and
     * this tag: "T<tag>" + text, or "L<tag>" + a logprob record (below).
     * 0: plain text pieces, as always. When the prompt ends inside a
     * <think> block, "R<tag>" comes once before the first generated token
     * (the reply starts in the reasoning). */
    unsigned char piece_tag;
    /* OpenAI "logprobs" (needs piece_tag): before each generated token's
     * text the callback gets "L<tag>id lp[ id lp]...": the token and its
     * log-probability under the raw logits (before logit_bias, penalties and
     * temperature: vLLM's raw_logprobs), then the top_logprobs (0..
     * LOGPROB_TOP_MAX) most likely tokens, most likely first. */
    bool token_logprobs;
    int  top_logprobs;
    /* "echo" (needs piece_tag): after the prompt is processed and before the
     * first generated token, the callback gets "E<tag>" + the prompt's text
     * (raw prompts only). With token_logprobs too, one "L<tag>" record per
     * prompt token first: its log-probability given the tokens before it,
     * the first one "id nan" (it has none). Prompt log-probabilities need
     * every prompt row's logits: callers feeding rows must hand them to
     * gen_session_consume (gen_session_needs_logits says so). */
    bool echo;

    /* A prompt given as token ids (the API's token-id prompts): fed as they
     * are, no template and no BOS added; `prompt` is then ignored. Borrowed. */
    const int *prompt_ids;
    int        n_prompt_ids;

    /* Prompt only (2026-12-03, ROADMAP 3.21/5.9: decoder embeddings and
     * causal rerank beside generation in the batch core): pool_out set,
     * the session runs its prompt rows and samples nothing; the batch core
     * writes each prompt row's final-norm hidden state it needs to
     * pool_out (cfg->dim floats): their sum over the rows (pool_mode
     * ENC_POOL_MEAN; the caller divides), the first row (ENC_POOL_CLS) or
     * the last (ENC_POOL_LAST, and ENC_POOL_RANK: a causal reranker's
     * pair, whose rank head the caller applies). Borrowed. */
    float     *pool_out;
    int        pool_mode;

    /* Speculative decoding in the batch core (ROADMAP 3.7): draft tokens
     * proposed per step after the decode row (prompt lookup, engine/
     * spec_ngram.h), each kept only when it is the token the session
     * samples there, so the text is the same as without them. 0: off
     * (gen_params_default); generate_ex ignores it. */
    int spec_tokens;

    /* Optional out-param: token counts + why generation ended. */
    GenerationStats *stats;

    /* Non-NULL: generate_ex() stops (GEN_FINISH_CANCELLED) once it reads
     * non-zero, checked before every forward pass, prefill chunks included,
     * where no token callback runs. Borrowed (an engine job's cancel flag). */
    const atomic_int *abort;

    /* Non-NULL: generate_ex() stores xtc_clock_mono() here after every
     * forward pass (a prompt chunk or one token), so the engine's hang
     * watchdog can tell a long generation from a hung one (EngineJob
     * progress_ns). Borrowed. */
    atomic_llong *progress;
} GenerationParams;

/* max_tokens 256, neutral sampler (sampler_settings_default), random seed,
 * no JSON mode, watermark disabled, no messages/system prompt/stop strings. */
void gen_params_default(GenerationParams *gp);

/* The KvKey of gp's generation: its adapter, cache_salt, steering and the
 * server's prefill device. The
 * one place that maps request inputs to the KV caches' key. */
KvKey gen_params_kv_key(const GenerationParams *gp);

#endif /* TN_GEN_PARAMS_H */
