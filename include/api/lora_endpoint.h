#ifndef DAVROS_API_LORA_ENDPOINT_H
#define DAVROS_API_LORA_ENDPOINT_H

/*
 * lora_endpoint — multi-LoRA serving on the API side (ROADMAP 3.8,
 * 2026-11-21).
 *
 * A request picks its adapter by name, as vLLM does: "model": "<name>" or
 * "<served model>:<name>", or a "lora": "<name>" field. "model" equal to the
 * served model's id (/v1/models) runs the base model, as in vLLM. Any other
 * "model" that names no adapter ("local", "gpt-4o", ...) runs the default
 * adapter, if any: OpenAI clients send whatever model string they were
 * configured with. A "lora" name that is not loaded is a 404.
 *
 * POST /v1/lora/load   {"name": "...", "path": "<file>"}: loads a .lora.bin
 *                      file from --lora-dir (a bare file name: no '/', no
 *                      ".."); 403 without --lora-dir. Runs on the blocking
 *                      pool (the file can be large).
 * POST /v1/lora/unload {"name": "..."}: requests running it finish with it.
 *                      Adapters loaded at startup (--lora) stay: 409.
 * --lora-max N caps the adapters loaded at once (startup and run time); a
 * load past it answers 409. Every file comes from --lora-dir, which the
 * operator fills, so N times the largest file there bounds the memory.
 * GET  /v1/lora        {"object":"list","data":[{"id","default","sha256"}...]}:
 *                      sha256 is the file's, what KV caches key the adapter by
 */

#include "api/api_server.h"
#include "api/chat_request.h"

/* The adapter req runs: *out gets a reference (NULL: the base model) the
 * caller releases with lora_registry_release. Returns 0, or 404 with *why. */
int api_lora_resolve(ApiContext *ctx, const ChatRequest *req, const LoRAWeights **out,
                     const char **why);

/* The endpoints: a heap JSON body (caller frees), *status set. */
char *api_lora_load(ApiContext *ctx, const char *body, int *status);
char *api_lora_unload(ApiContext *ctx, const char *body, int *status);
char *api_lora_list(ApiContext *ctx);

#endif /* DAVROS_API_LORA_ENDPOINT_H */
