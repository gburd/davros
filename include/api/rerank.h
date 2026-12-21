#ifndef DAVROS_API_RERANK_H
#define DAVROS_API_RERANK_H

/*
 * rerank — POST /v1/rerank (also /rerank, /v1/reranking, /reranking),
 * 2026-11-24, ROADMAP 3.22: cross-encoder rerankers on the encoder path
 * (a bert / modern-bert GGUF with a classifier head, e.g.
 * gte-reranker-modernbert-base), as llama.cpp's server answers it:
 *
 *   Jina / Cohere: {"query": "...", "documents": ["...", ...], "top_n": k}
 *     -> {"model": "...", "object": "list",
 *         "usage": {"prompt_tokens": n, "total_tokens": n},
 *         "results": [{"index": i, "relevance_score": s}, ...]}
 *   TEI: {"query": "...", "texts": ["...", ...], "return_text": bool}
 *     -> [{"index": i, "score": s, "text"?: "..."}, ...]
 *
 * Results are sorted by score, highest first, and cut to top_n. A
 * document may also be an object {"text": "..." | ["...", ...]}; images
 * are refused. Each pair is [BOS] query [EOS] ([SEP]) document [EOS] (the
 * vocab's add_bos / add_eos / add_sep), its score the first output of the
 * rank head, unnormalized, as llama.cpp returns it.
 */

#include "api/api_server.h"
#include "engine/engine.h"

/* Documents of one request, at most. */
#define RERANK_MAX_DOCUMENTS 1024

typedef struct RerankJob RerankJob;

/* 1 when the model serves /v1/rerank (an encoder with a rank head). */
int api_rerank_supported(const ApiContext *ctx);

/* Parses body into a job for the engine. NULL with *status / *why set
 * (400 for a bad request, 501 when the model has no rank head, 500). */
RerankJob *api_rerank_parse(const ApiContext *ctx, const char *body, size_t len, int *status,
                            const char **why);

EngineJob *api_rerank_job(RerankJob *rj);

/* 1 when job is a rerank job (run_exclusive dispatches on it). */
int api_rerank_is_job(const EngineJob *job);

/* Device thread: scores every pair. */
void api_rerank_run(EngineJob *job, ApiContext *ctx);
/* Device thread: n encoder rerank jobs that started together
 * (ENGINE_JOB_ENCODER), their pairs sharing encoder passes. */
void api_rerank_run_group(EngineJob *const *jobs, int n, ApiContext *ctx);

/* The reply body once the job is DONE (heap), *status 200 or 500. */
char *api_rerank_reply(const ApiContext *ctx, RerankJob *rj, int *status);

void api_rerank_free(RerankJob *rj);

/* 1 when a causal reranker's pairs run in the batch core beside generation
 * (--parallel N > 1 on the CPU), one prompt-only job per document. */
int api_rerank_batched(const ApiContext *ctx);

/* The per-document ENGINE_JOB_BATCHED jobs of rj (rj keeps them; n of
 * them), each pooling its pair's last row. NULL out of memory. The caller
 * frees the returned list (not the jobs). */
EngineJob **api_rerank_rows(const ApiContext *ctx, RerankJob *rj, int *n);

/* After every document job finished: the rank head over each pooled row,
 * the scores, and rj's error for the reply. */
void api_rerank_rows_done(const ApiContext *ctx, RerankJob *rj);

/* --isolate-engine: a job's inputs and result as bytes, as
 * api_embeddings_wire_in() and its siblings (api/embeddings.h). */
struct JobWire;
struct JobWireRd;
void api_rerank_wire_in(const RerankJob *rj, struct JobWire *w);
EngineJob *api_rerank_from_wire(const ApiContext *ctx, struct JobWireRd *r);
void api_rerank_wire_out(const EngineJob *job, struct JobWire *w);
int api_rerank_take_out(EngineJob *job, struct JobWireRd *r);

#endif /* DAVROS_API_RERANK_H */
