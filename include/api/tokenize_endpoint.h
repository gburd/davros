#ifndef DAVROS_API_TOKENIZE_ENDPOINT_H
#define DAVROS_API_TOKENIZE_ENDPOINT_H

/*
 * tokenize_endpoint — POST /tokenize and POST /detokenize (2026-11-10,
 * ROADMAP Stage 3.0), in vLLM's request and response shapes; `vllm bench
 * serve` uses them to align prompts with the server's tokenizer.
 *
 * /tokenize   {"prompt": "...", "add_special_tokens": bool (default true),
 *              "return_token_strs": bool}
 *          -> {"count": N, "max_model_len": L, "tokens": [...],
 *              "token_strs": [...] (when asked)}
 *             add_special_tokens adds BOS when the model's tokenizer does
 *             (tokenizer.ggml.add_bos_token), as a /v1/completions prompt gets.
 * /detokenize {"tokens": [...]} -> {"prompt": "..."}; ids outside the
 *             vocabulary answer 400.
 *
 * Read-only on the tokenizer; the server runs both on the blocking pool.
 */

#include "api/api_server.h"

/* Return a heap JSON body (caller frees) and set *status (200/400/500). */
char *api_tokenize(const ApiContext *ctx, const char *json_body, int *status);
char *api_detokenize(const ApiContext *ctx, const char *json_body, int *status);

#endif /* DAVROS_API_TOKENIZE_ENDPOINT_H */
