#ifndef DAVROS_API_EMBEDDINGS_H
#define DAVROS_API_EMBEDDINGS_H

/*
 * embeddings — POST /v1/embeddings (2026-11-20), OpenAI's shape:
 *
 *   {"input": "text" | ["text", ...] | [id, ...] | [[id, ...], ...],
 *    "model": ignored, "encoding_format": "float" (default) | "base64",
 *    "dimensions": N (keep the first N, renormalized; Matryoshka models)}
 *   -> {"object": "list", "data": [{"object": "embedding", "index": i,
 *       "embedding": [...] | "<base64 of little-endian float32>"}],
 *       "model": "...", "usage": {"prompt_tokens": n, "total_tokens": n}}
 *
 * The request is parsed and tokenized on the request proc; all inputs then
 * run as one exclusive engine job on the device thread (the model's
 * RunState and thread pool are the job's), and the reply is built back on
 * the request proc. A client that hangs up cancels the job between inputs.
 */

#include "api/api_server.h"
#include "engine/engine.h"

/* Inputs of one request, at most. */
#define EMBED_MAX_INPUTS 2048

/* Tokens of one request, all inputs together, at most: this, or the
 * context when that is longer (one input may always fill the context).
 * The job holds the engine while it runs; this bounds how long. */
#define EMBED_MAX_TOKENS 65536

typedef struct EmbedJob EmbedJob;

/* Parses body into a job for the engine. NULL with *status / *why / *param
 * set (400 for a bad request, 501 when the model has no embedding output, 500). */
EmbedJob *api_embeddings_parse(const ApiContext *ctx, const char *body, size_t len,
                               int *status, const char **why, const char **param);

EngineJob *api_embeddings_job(EmbedJob *ej);

/* 1 when job is an embeddings job (run_exclusive dispatches on it). */
int api_embeddings_is_job(const EngineJob *job);

/* Device thread: computes every input's vector. */
void api_embeddings_run(EngineJob *job, ApiContext *ctx);
/* Device thread: the same for n embeddings jobs that started together
 * (ENGINE_JOB_ENCODER), their inputs sharing encoder passes. */
void api_embeddings_run_group(EngineJob *const *jobs, int n, ApiContext *ctx);

/* The reply body once the job is DONE (heap), *status 200, or an error
 * body with *status 400/500. */
char *api_embeddings_reply(const ApiContext *ctx, EmbedJob *ej, int *status);

void api_embeddings_free(EmbedJob *ej);

/* 1 when a decoder model's embeddings run in the batch core beside
 * generation (--parallel N > 1 on the CPU), one prompt-only job per input
 * (api_embeddings_rows), instead of as one exclusive job. */
int api_embeddings_batched(const ApiContext *ctx);

/* 1 when engine 0's batch core runs prompt-only rows (gp.pool_out) beside
 * generation: it has a core and no device parts, in this process or (under
 * --isolate-engine) in the engine process, whose hello said so. */
int api_engine_pools_rows(const ApiContext *ctx);

/* The per-input ENGINE_JOB_BATCHED jobs of ej (ej keeps them; n of them),
 * each pooling its input's rows into its vector. NULL out of memory. The
 * caller frees the returned list (not the jobs). */
EngineJob **api_embeddings_rows(EmbedJob *ej, int *n);

/* After every row job finished (ok) or the request failed (!ok): the
 * vectors' mean and normalization, and ej's error for the reply. */
void api_embeddings_rows_done(const ApiContext *ctx, EmbedJob *ej, int ok);

/* --isolate-engine (api/job_wire.h). The server writes a job's inputs
 * (wire_in); the engine process builds its job from them (from_wire: NULL
 * when they are malformed or memory runs out) and, once it ran, writes its
 * result (wire_out), which the server reads into its own job (take_out:
 * -1 when malformed). */
struct JobWire;
struct JobWireRd;
void api_embeddings_wire_in(const EmbedJob *ej, struct JobWire *w);
EngineJob *api_embeddings_from_wire(const ApiContext *ctx, struct JobWireRd *r);
void api_embeddings_wire_out(const EngineJob *job, struct JobWire *w);
int api_embeddings_take_out(EngineJob *job, struct JobWireRd *r);

#endif /* DAVROS_API_EMBEDDINGS_H */
