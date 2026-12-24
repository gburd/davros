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
 * POST /v1/lora/load   {"name": "...", "path": "<file>", "model"?}: loads a
 *                      .lora.bin file from --lora-dir (a bare file name: no
 *                      '/', no ".."); 403 without --lora-dir. Runs on the
 *                      blocking pool (the file can be large). "model"
 *                      names a served model (api/served_model.h) to load
 *                      it for; absent or the primary's id: the primary.
 *                      Another name is a 404.
 * POST /v1/lora/unload {"name": "...", "model"?}: requests running it
 *                      finish with it. Adapters loaded at startup (--lora)
 *                      stay: 409.
 * --lora-max N caps the adapters loaded at once (startup and run time); a
 * load past it answers 409. Every file comes from --lora-dir, which the
 * operator fills, so N times the largest file there bounds the memory.
 * GET  /v1/lora        {"object":"list","data":[{"id","model","default",
 *                      "sha256"}...]}: model is the one the adapter runs
 *                      on; sha256 is the file's, what KV caches key the
 *                      adapter by. A served model's adapters go when it
 *                      is unloaded.
 */

#include "api/api_server.h"
#include "api/chat_request.h"

/* The adapter req runs on the model whose adapters r holds and whose id
 * requests name it by: *out gets a reference (NULL: the base model) the
 * caller releases with lora_registry_release. Returns 0, or 404 with *why. */
int api_lora_resolve(LoraRegistry *r, const char *model_id, const ChatRequest *req,
                     const LoRAWeights **out, const char **why);

/* The endpoints: a heap JSON body (caller frees), *status set. */
char *api_lora_load(ApiContext *ctx, const char *body, int *status);
char *api_lora_unload(ApiContext *ctx, const char *body, int *status);
char *api_lora_list(ApiContext *ctx);
/* --isolate-engine: after a load or unload answered status, has the engine
 * process make the same change (from a proc: it waits for the answer).
 * Returns status, or 500 when the engine process refused a load, 503 when
 * no engine process answered it (one is restarting); the server's registry
 * then drops the load as well. */
int api_lora_engine_follow(ApiContext *ctx, const char *body, int load, int status);

#endif /* DAVROS_API_LORA_ENDPOINT_H */
