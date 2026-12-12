/*
 * Phase 22 — src/api/openapi.c
 * See include/api/openapi.h for responsibility.
 */

#include "api/openapi.h"

#include <pthread.h>
#include <stdlib.h>
#include <string.h>

static const char OPENAPI_JSON_1[] =
"{"
  "\"openapi\":\"3.0.0\","
  "\"info\":{\"title\":\"davros API\",\"version\":\"1.0.0\","
    "\"description\":\"OpenAI-compatible local inference API.\"},"
  "\"paths\":{"
    "\"/v1/models\":{\"get\":{\"summary\":\"List available models (with context length, layer/dim metadata, a vision flag and the source kind: gguf or safetensors)\","
      "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/v1/config\":{\"get\":{\"summary\":\"Server generation defaults, valid ranges and feature flags (drives the web UI)\","
      "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/v1/chat/completions\":{\"post\":{\"summary\":\"Create a chat completion\","
      "\"description\":\"Supports streaming (SSE) and non-streaming modes. Optional fields (server defaults apply when omitted): "
        "temperature, top_p, top_k, min_p, max_tokens, repetition_penalty, presence_penalty, frequency_penalty, "
        "penalty_last_n, seed, stop (string or array), response_format {type: json_object} or {type: json_schema, json_schema: {name, schema, strict}} (the output matches the schema: type, properties, required, additionalProperties, items, minItems, maxItems, enum, const, anyOf, oneOf, minLength, maxLength, format date/time/date-time/uuid, $ref to $defs; any other keyword is answered 400 naming it), "
        "structured_outputs {regex|choice|grammar|json} or guided_* (vLLM; one per request), "
        "watermark {enabled, key, gamma, delta}, cache_prompt (reuse the KV prefix shared with the previous request; default on), best_of (N candidates, the most likely is returned; scores in the best_of response object), ignore_eos, mcts (N simulations or {simulations, expand, max_depth, step_tokens, c, temperature}: step-level tree search, capped by --mcts-max; stats in the mcts response object), chat_template (Jinja template replacing the model's for this request, max 64 KiB; GET /v1/config chat_template shows the active one; ignored with --no-request-template), chat_template_kwargs (variables for the template, e.g. {enable_thinking: false}; 400 with --no-request-template), stream_options {include_usage}. logprobs (true) and top_logprobs (0..20): per-token log-probabilities under the raw logits in choices[].logprobs.content. logit_bias {token id: -100..100} (max 300), stop_token_ids (max 128, end like EOS: the stop token is not in the text, the usage or the logprobs), min_tokens (no EOS, stop ids or stop strings before N tokens). speculative (true/false; default from --spec): with --parallel, draft tokens from the request's own text (prompt lookup) and keep those the model chooses; the text is the same either way. n (1..--max-n): choices sampled with seed + index. tools (or legacy functions) and tool_choice (none, auto, required, {type: function, function: {name}}; legacy function_call), parallel_tool_calls: the tools go to the model's chat template; calls come back in choices[].message.tool_calls (streamed: delta.tool_calls) with finish_reason tool_calls, parsed in the template's format (Qwen <tool_call>, Llama 3 JSON and <|python_tag|>, Mistral [TOOL_CALLS]); required and a named function constrain the reply to a call with arguments that match the tool's parameters schema. Assistant tool_calls and role tool messages in the history render through the template. Unknown fields are ignored. priority (lower starts first when requests queue, FIFO within one; default 0; no aging, any client may set it), cache_salt (a string: only requests with the same salt reuse each other's cached prompt KV). Responses report usage (incl. prompt_tokens_details.cached_tokens), timings (llama.cpp: prompt_n, prompt_ms, predicted_n, predicted_ms, cache_n, per-second rates) and finish_reason (stop|length|cancelled|tool_calls).\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Invalid request, or a field this server does not support (error.param)\"},"
        "\"401\":{\"description\":\"Unauthorized\"},\"429\":{\"description\":\"Another generation is in flight\"},"
        "\"503\":{\"description\":\"Shutting down, or the engine restarted (error.retryable)\"}}}},"
"";   /* C99 caps one literal at 4095 characters; the document is three (joined below). */

static const char OPENAPI_JSON_2[] =
    "\"/tokenize\":{\"post\":{\"summary\":\"Tokenize text (vLLM shape): {prompt, add_special_tokens (default true: BOS when the model adds one), return_token_strs} -> {count, max_model_len, tokens, token_strs}\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Missing prompt\"}}}},"
    "\"/detokenize\":{\"post\":{\"summary\":\"Turn token ids back into text (vLLM shape): {tokens} -> {prompt}\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Not an array of ids, or an id outside the vocabulary\"}}}},"
    "\"/v1/completions\":{\"post\":{\"summary\":\"Create a text completion\","
      "\"description\":\"prompt is fed as it is, without the chat template. "
        "Same sampling fields and limits as /v1/chat/completions; stream gives text_completion chunks, usage on the last finish_reason chunk; "
        "with stream_options.include_usage, in a usage chunk with no choices after it instead (chat streams too). logprobs N (0..20): tokens, token_logprobs, top_logprobs (top N plus the chosen token), text_offset. prompt may also be several strings, token ids or arrays of token ids (one choice each, times n; at most 64). echo: the text starts with the prompt; with logprobs, prompt tokens get log-probabilities (the first null); max_tokens 0 with echo returns the prompt alone. Not supported (400 naming the field): suffix.\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Invalid or unsupported field (error.param)\"},"
        "\"429\":{\"description\":\"Busy\"},\"503\":{\"description\":\"Shutting down, or the engine restarted\"}}}},"
    "\"/v1/chat/completions/cancel\":{\"post\":{\"summary\":\"Cancel an in-flight generation\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"404\":{\"description\":\"No matching in-flight request\"}}}},"
    "\"/v1/watermark/detect\":{\"post\":{\"summary\":\"Score text for the output watermark\","
      "\"description\":\"Body: {text, key?, gamma?, z_threshold?}. Returns tokens_scored, green_tokens, z_score, watermarked.\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Missing text\"}}}},"
    "\"/v1/prompt_cache\":{\"get\":{\"summary\":\"Prompt-cache snapshot stats (entries, bytes, hits, misses, evictions)\","
      "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/v1/prompt_cache/clear\":{\"post\":{\"summary\":\"Drop all cached prompt snapshots\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"429\":{\"description\":\"A generation is in flight\"}}}},"
    "\"/v1/config/defaults\":{\"post\":{\"summary\":\"Save one server default to the davros config file, applied at the next start. Body {key, value} or {key, unset:true}; key is a /v1/config defaults name (or ui_title). Needs Content-Type application/json; disabled by --no-config-write\","
      "\"responses\":{\"200\":{\"description\":\"Saved (applies, overridden_by)\"},\"400\":{\"description\":\"Unknown key or invalid value\"},\"403\":{\"description\":\"Saving disabled, no config location, or cross-site request\"}}}},"
    "\"/v1/update\":{\"get\":{\"summary\":\"Update-check state (status, current, latest, url, release_notes_url, changelog_url, settings); notify only\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"503\":{\"description\":\"Update checker restarting\"}}}},"
    "\"/v1/update/check\":{\"post\":{\"summary\":\"Re-check for a newer release now (rate-limited; disabled by --no-update-check)\","
      "\"responses\":{\"200\":{\"description\":\"Current state; checking=true when a check started — poll GET /v1/update\"}}}},"
    "\"/health\":{\"get\":{\"summary\":\"Liveness check\","
      "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/ready\":{\"get\":{\"summary\":\"Readiness of --model's engines\","
      "\"responses\":{\"200\":{\"description\":\"Ready\"},\"503\":{\"description\":\"Engine restarting or server draining\"}}}},"
    "\"/load\":{\"get\":{\"summary\":\"Load for a balancer (--model's engines; served models: models_running, models_waiting); ?max_waiting=N\","
      "\"responses\":{\"200\":{\"description\":\"status ok\"},\"503\":{\"description\":\"busy (more than max_waiting wait, or the queue is full) or unavailable\"}}}},"
    "\"/metrics\":{\"get\":{\"summary\":\"Prometheus metrics (engine families: --model's)\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"404\":{\"description\":\"Disabled (no --metrics)\"}}}},"
    "\"/docs\":{\"get\":{\"summary\":\"This documentation page\","
      "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/\":{\"get\":{\"summary\":\"Web chat UI\","
      "\"responses\":{\"200\":{\"description\":\"OK\"}}}}"
  "}"
"}";

static const char OPENAPI_DOCS_HTML[] =
"<!doctype html><html><head><meta charset=\"utf-8\">"
"<title>davros API docs</title>"
"<style>"
"body{font-family:ui-monospace,Menlo,Consolas,monospace;max-width:760px;margin:2rem auto;padding:0 1rem;"
"background:#0b0d12;color:#e6e8ee}"
"h1{font-size:1.3rem}"
"code{color:#8fd0ff}"
".route{border:1px solid #2a2f3a;border-radius:8px;padding:.75rem 1rem;margin:.6rem 0}"
".method{display:inline-block;font-weight:bold;padding:.1rem .5rem;border-radius:4px;margin-right:.5rem}"
".get{background:#173a2e;color:#7ee2a8}.post{background:#2e2417;color:#f0b869}"
"</style></head><body>"
"<h1>davros API</h1>"
"<p>OpenAPI description: <a href=\"/openapi.json\" style=\"color:#8fd0ff\">/openapi.json</a></p>"
"<div id=\"routes\"></div>"
"<script>"
"fetch('/openapi.json').then(r=>r.json()).then(spec=>{"
"const el=document.getElementById('routes');"
"for(const path in spec.paths){"
"for(const method in spec.paths[path]){"
"const op=spec.paths[path][method];"
"const div=document.createElement('div');div.className='route';"
"div.innerHTML='<span class=\"method '+method+'\">'+method.toUpperCase()+'</span>'"
"+'<code>'+path+'</code><div>'+(op.summary||'')+'</div>';"
"el.appendChild(div);"
"}}"
"}).catch(()=>{document.getElementById('routes').textContent='Failed to load /openapi.json';});"
"</script>"
"</body></html>";

/* More paths, between parts 1 and 2 (each part stays under C99's limit of 4095). */
static const char OPENAPI_JSON_3[] =
    "\"/v1/lora\":{\"get\":{\"summary\":\"Loaded LoRA adapters: {object: list, data: [{id, default, sha256}]}; a request picks one by model <model>:<id>, <id>, or field lora\","
      "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/v1/lora/load\":{\"post\":{\"summary\":\"Load a .lora.bin adapter: {name, path, replace?},"
    " path a file name in --lora-dir; replace: true swaps a loaded adapter of that name"
    " (requests running on it finish with it)\","
      "\"responses\":{\"200\":{\"description\":\"Loaded\"},"
      "\"400\":{\"description\":\"Bad name or path, or the file does not fit the model\"},"
      "\"403\":{\"description\":\"No --lora-dir\"},"
      "\"404\":{\"description\":\"replace: no adapter of that name is loaded\"},"
      "\"409\":{\"description\":\"Name taken, --lora-max reached, or no adapters here"
      " (--device)\"}}}},"
    "\"/v1/lora/unload\":{\"post\":{\"summary\":\"Remove an adapter: {name}; requests running it finish with it\","
      "\"responses\":{\"200\":{\"description\":\"Removed\"},\"404\":{\"description\":\"No such adapter\"},\"409\":{\"description\":\"Loaded at startup (--lora)\"}}}},"
    "\"/v1/models/load\":{\"post\":{\"summary\":\"Serve another model: {name, path?, draft?, "
      "device?, ngl?, placement?, ctx_size?, replace?}, path a file or Hugging Face directory in "
      "--models-dir (default <name>.gguf, else the directory <name>); draft a GGUF there of the "
      "same vocabulary, its draft model; device, ngl and placement as --device, --gpu-layers and "
      "--placement (default: the CPU); ctx_size its context (default --ctx-size, else sized to "
      "the free RAM and --models-memory-mb, at most its trained length); replace swaps a loaded "
      "one. Behind --api-key only, like "
      "chat: every key holder may load, swap and unload\","
      "\"responses\":{\"200\":{\"description\":\"Loaded\"},"
      "\"400\":{\"description\":\"Bad name or path\"},"
      "\"403\":{\"description\":\"No --models-dir\"},"
      "\"404\":{\"description\":\"No such file, or one model only\"},"
      "\"409\":{\"description\":\"Name taken, or over --models-memory-mb\"},"
      "\"422\":{\"description\":\"Not a model the batched server runs, or a device the host "
      "lacks or that cannot hold it\"}}}},"
    "\"/v1/models/unload\":{\"post\":{\"summary\":\"Stop serving a model: {name}; requests running it finish with it\","
      "\"responses\":{\"200\":{\"description\":\"Removed\"},\"404\":{\"description\":\"No such model\"}}}},"
    "\"/v1/embeddings\":{\"post\":{\"summary\":\"Embeddings (OpenAI shape): {input: string, strings or token ids, encoding_format float|base64, dimensions} -> {object list, data [{index, embedding}], usage}\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Bad input, encoding_format or dimensions\"},\"501\":{\"description\":\"The model has no embedding output\"}}}},"
    "\"/v1/rerank\":{\"post\":{\"summary\":\"Rerank (llama.cpp / Jina / Cohere shape; also /rerank, /v1/reranking, /reranking): {query, documents (strings or {text}), top_n} -> {model, object list, usage, results [{index, relevance_score}]} highest first; TEI shape with texts and return_text -> [{index, score, text?}]\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Bad query, documents or top_n\"},\"501\":{\"description\":\"The model has no classifier head\"}}}},"
    "\"/v1/systemone\":{\"post\":{\"summary\":\"TypeSafe System One on a decision model (laya): {state, questions {id: {type choice|score|noul, instructions, criteria}}} -> {model, answers {id: {type, choice|score|noul, probabilities, legend, confidence}}, usage {input_tokens, output_tokens 0}}\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Invalid request (llama.cpp's messages)\"},\"501\":{\"description\":\"Not a decision model, or images\"}}}},"
    "\"/v1/systemone/batch\":{\"post\":{\"summary\":\"System One over several states "
      "(laya-serve's shape): {states [state, ...] (at most 64), questions} -> "
      "{results [{model, answers, usage}, ...] in order, total_usage}; one job, "
      "--encoder-max-tokens counts every state's questions (400 over it); a state or question "
      "over 50000 characters 413\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},"
      "\"400\":{\"description\":\"Invalid request; a state's own error names it (states[i])\"},"
      "\"501\":{\"description\":\"Not a decision model, or images\"}}}},"
"";

/* The paths after part 3, also between parts 1 and 2. */
static const char OPENAPI_JSON_4[] =
    "\"/v1/responses\":{\"post\":{\"summary\":\"OpenAI Responses: input (string or items), instructions, tools, tool_choice, "
      "max_output_tokens, text.format, previous_response_id (the last 256 stored responses), stream (response.* events)\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Invalid request (error.param)\"}}}},"
    "\"/v1/responses/{id}\":{\"get\":{\"summary\":\"A stored response (store, the default), as it finished\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"404\":{\"description\":\"Unknown, dropped, or another API key's\"}}}},"
    "\"/v1/messages\":{\"post\":{\"summary\":\"Anthropic Messages: system, messages (text, tool_use, tool_result blocks), "
      "tools, tool_choice, max_tokens (required), stop_sequences, thinking {type enabled, budget_tokens} or {type disabled}, stream (message_start .. message_stop events)\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},\"400\":{\"description\":\"Invalid request (error.param)\"}}}},"
    "\"/v1/messages/count_tokens\":{\"post\":{\"summary\":\"Anthropic token counting: "
      "the Messages body without max_tokens; input_tokens, the prompt tokens /v1/messages "
      "reports for the same body\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},"
      "\"400\":{\"description\":\"Invalid request (error.param)\"}}}},"
    "\"/api/chat\":{\"post\":{\"summary\":\"Ollama chat: model, messages (tool_calls, "
      "tool_name), tools, format (json or a schema), "
      "options (num_predict, temperature, top_k, top_p, min_p, seed, stop, penalties), think, "
      "keep_alive, stream (NDJSON, the default)\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},"
      "\"400\":{\"description\":\"Invalid request ({error})\"}}}},"
    "\"/api/generate\":{\"post\":{\"summary\":\"Ollama generate: model, prompt, system, raw, "
      "format, options, think, stream (NDJSON)\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},"
      "\"400\":{\"description\":\"Invalid request ({error})\"}}}},"
    "\"/api/embed\":{\"post\":{\"summary\":\"Ollama embeddings: model, input (string or list), "
      "dimensions\","
      "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/api/tags\":{\"get\":{\"summary\":\"Ollama: the models a request may name (--model, "
      "--serve-model, --models-dir)\","
      "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/api/show\":{\"post\":{\"summary\":\"Ollama: a model's details, GGUF metadata, "
      "template and capabilities\","
      "\"responses\":{\"200\":{\"description\":\"OK\"},"
      "\"404\":{\"description\":\"No such model\"}}}},"
    "\"/api/ps\":{\"get\":{\"summary\":\"Ollama: the loaded models\","
      "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
    "\"/api/version\":{\"get\":{\"summary\":\"Ollama: the API version followed, and davros's\","
      "\"responses\":{\"200\":{\"description\":\"OK\"}}}},"
"";

static char *g_openapi;
static pthread_once_t g_openapi_once = PTHREAD_ONCE_INIT;

static void openapi_join(void) {
    size_t a = strlen(OPENAPI_JSON_1), b = strlen(OPENAPI_JSON_3), d = strlen(OPENAPI_JSON_4);
    size_t c = strlen(OPENAPI_JSON_2);
    g_openapi = (char *)malloc(a + b + d + c + 1);
    if (!g_openapi) return;
    memcpy(g_openapi, OPENAPI_JSON_1, a);
    memcpy(g_openapi + a, OPENAPI_JSON_3, b);
    memcpy(g_openapi + a + b, OPENAPI_JSON_4, d);
    memcpy(g_openapi + a + b + d, OPENAPI_JSON_2, c + 1);
}

/* Built once, kept for the process lifetime. NULL only if out of memory. */
const char *openapi_json(void) {
    pthread_once(&g_openapi_once, openapi_join);
    return g_openapi;
}
const char *openapi_docs_html(void) { return OPENAPI_DOCS_HTML; }
