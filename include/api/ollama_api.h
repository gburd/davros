#ifndef TN_API_OLLAMA_API_H
#define TN_API_OLLAMA_API_H

/*
 * api/ollama_api — the replies of Ollama's model routes (row 3-98), from
 * what davros serves: GET /api/tags (the models a request may name: the
 * primary, the --serve-model and loaded models, and the files in
 * --models-dir), POST /api/show (one model's details and GGUF metadata),
 * GET /api/ps (the models loaded now), GET /api/version, and /api/embed's
 * body and reply as /v1/embeddings ones. /api/chat and /api/generate run
 * on the chat path (api_dialect.h).
 *
 * Shapes follow Ollama's docs/api.md at v0.40.21 and its api/types.go
 * (ListModelResponse, ShowResponse, ProcessModelResponse, EmbedResponse).
 * A model's "digest" is a SHA-256 of its path, size and modification time,
 * not of its bytes (hashing a model file per listing would read
 * gigabytes); it changes when the file does, which is what clients key
 * caches on. A --models-dir file that is not loaded is described by its
 * file alone (empty details and model_info): reading its metadata would
 * map the whole file, and a show does not load a model.
 */

#include "api/api_server.h"

#include <stddef.h>
#include <stdint.h>

/* The Ollama release whose API these routes follow (GET /api/version). */
#define OLLAMA_API_VERSION "0.40.21"

/* GET /api/tags (loaded_only 0) or GET /api/ps (1): {"models": [...]}.
 * Heap, NULL out of memory. Blocking (it lists --models-dir): run it on
 * the blocking pool. */
char *ollama_models_json(ApiContext *ctx, int loaded_only);

/* POST /api/show for the model a request naming it would run: details,
 * model_info (the GGUF's metadata; arrays only when verbose), template,
 * parameters, capabilities. Heap with *status 200, or an {"error"} body
 * with *status 404 (no such model) or 500. */
char *ollama_show_json(ApiContext *ctx, const char *name, int verbose, int *status);

/* GET /api/version: {"version": OLLAMA_API_VERSION, "davros": davros}. Heap. */
char *ollama_version_json(const char *davros);

/* POST /api/embed's body as a /v1/embeddings body: "input" (a string or a
 * list of strings) and "dimensions"; "truncate", "options" and
 * "keep_alive" are accepted. Images and audio are refused. *model gets
 * the request's model. Heap, or NULL with why and *param. */
char *ollama_embed_to_openai(const char *body, char *model, size_t model_size, const char **param,
                             char *why, size_t why_size);

/* POST /api/embed's reply from a /v1/embeddings reply (api_embeddings_reply's):
 * {"model", "embeddings": [[...]], "total_duration", "load_duration",
 * "prompt_eval_count"}. NULL when openai is not one. Heap. */
char *ollama_embed_json(const char *openai, const char *model, int64_t total_ns);

#endif /* TN_API_OLLAMA_API_H */
