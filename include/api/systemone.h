#ifndef DAVROS_API_SYSTEMONE_H
#define DAVROS_API_SYSTEMONE_H

/*
 * systemone — POST /v1/systemone (2026-11-24, ROADMAP 3.21): the TypeSafe
 * System One API on a laya decision model, as llama.cpp's server answers
 * it (tools/server/server-decision.cpp, the laya parts):
 *
 *   {"state": text | object | array,
 *    "questions": {"<id>": {"type": "choice" | "score" | "noul",
 *                           "instructions": text | object | array,
 *                           "criteria": {option: description | null}   (choice)
 *                                     | [level, ...]  2 to 10          (score)
 *                                     | {"true": d, "false": d}        (noul, optional)}}}
 *   -> {"model": "...", "answers": {"<id>": {"type": ..., ...}},
 *       "usage": {"input_tokens": n, "output_tokens": 0}}
 *
 * Each question renders the model's "systemone" template ([CLS] type
 * question: instructions [SEP] ([MASK] option)* [SEP] state [SEP]), is
 * cut to the head's token budget the way the model was trained, and runs
 * through the encoder and the decision head once (encoder_decide). The
 * scores at the [MASK] markers are softmaxed with the fitted temperature;
 * choice gets the best option and confidence, score the expected level,
 * noul the probability of true.
 *
 * The request is parsed, rendered and tokenized on the blocking pool; all
 * questions run as one exclusive engine job on the device thread; the
 * reply is built back on the request proc. Images (files, images) are not
 * supported by laya and are refused with 501.
 *
 * POST /v1/systemone/batch (2026-11-29, laya-serve's route of that name)
 * takes "states": [state, ...] (at most 64) in place of "state", asks
 * every state the same questions in one job (the questions of several
 * states share encoder passes), and answers
 *   {"results": [{"model", "answers", "usage"}, ...] (one per state, in
 *    order), "total_usage": {"input_tokens": n, "output_tokens": 0}}.
 * --encoder-max-tokens bounds all the states' questions together. More
 * than 64 states or questions, or a state or a question over 50000
 * characters, gets 413, as laya-serve answers its own limits.
 */

#include "api/api_server.h"
#include "engine/engine.h"

/* Questions of one request, at most (each is one forward pass). */
#define SYSTEMONE_MAX_QUESTIONS 64
/* Options of one choice question, at most (llama.cpp's laya limit). */
#define SYSTEMONE_MAX_OPTIONS 255
/* States of one /v1/systemone/batch request, at most (laya-serve's limit). */
#define SYSTEMONE_MAX_STATES 64
/* Characters (code points) of one /v1/systemone/batch state, at most:
 * laya-serve's MAX_STATE_CHARS, a string state's own, an object's or
 * array's as compact JSON. One question (its object as compact JSON) is
 * held to the same: every state renders and tokenizes every question in
 * full before the head's budget cuts it. laya-serve bounds its questions
 * only by its 2 MiB body. */
#define SYSTEMONE_MAX_STATE_CHARS    50000
#define SYSTEMONE_MAX_QUESTION_CHARS 50000

typedef struct SystemOneJob SystemOneJob;

/* 1 when the model serves /v1/systemone (a decision model). */
int api_systemone_supported(const ApiContext *ctx);

typedef struct {
    int   batch;              /* a /v1/systemone/batch body */
    int (*stop)(void *arg);   /* polled before each prompt: 1 = give up (NULL: never) */
    void *stop_arg;
} SystemOneParseOpts;

/* Parses body into a job for the engine. NULL with *status / *why set
 * (400 for a bad request, 413 for a batch over a count or a state or
 * question over its character cap, 501 when the model is not a decision model or the
 * request has images, 503 when o->stop said stop, 500). The rendering
 * stops at the first prompt that takes the request past
 * --encoder-max-tokens. */
SystemOneJob *api_systemone_parse(const ApiContext *ctx, const char *body, size_t len,
                                  const SystemOneParseOpts *o, int *status, const char **why);

EngineJob *api_systemone_job(SystemOneJob *sj);

/* laya's cut of one question's prompt (fill_task_laya and laya
 * build_sequence, systemone.c laya_cut), for tests: *ids (heap, *n ids,
 * [cls] question [sep] ([marker] option)* [sep] state [sep]) is replaced
 * by the cut prompt, markers[0..n_opt) get the option rows. left: the
 * state is a list (cut from its start). Returns 0, 1 when an option marker
 * falls past d->max_len, or -1 when the prompt does not have that layout
 * (*ids then unchanged). */
struct EncDecisionHead;
int api_systemone_laya_cut(int **ids, int *n, int n_opt, int *markers,
                           const struct EncDecisionHead *d, int left);

/* 1 when job is a systemone job (run_exclusive dispatches on it). */
int api_systemone_is_job(const EngineJob *job);

/* Device thread: runs every question through the decision head. */
void api_systemone_run(EngineJob *job, ApiContext *ctx);
/* Device thread: n systemone jobs that started together (ENGINE_JOB_ENCODER),
 * their questions sharing encoder passes. */
void api_systemone_run_group(EngineJob *const *jobs, int n, ApiContext *ctx);

/* The reply body once the job is DONE (heap), *status 200 or 500. */
char *api_systemone_reply(const ApiContext *ctx, SystemOneJob *sj, int *status);

void api_systemone_free(SystemOneJob *sj);

/* --isolate-engine: a job's inputs and result as bytes, as
 * api_embeddings_wire_in() and its siblings (api/embeddings.h). */
struct JobWire;
struct JobWireRd;
void api_systemone_wire_in(const SystemOneJob *sj, struct JobWire *w);
EngineJob *api_systemone_from_wire(const ApiContext *ctx, struct JobWireRd *r);
void api_systemone_wire_out(const EngineJob *job, struct JobWire *w);
int api_systemone_take_out(EngineJob *job, struct JobWireRd *r);

#endif /* DAVROS_API_SYSTEMONE_H */
