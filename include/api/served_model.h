#ifndef DAVROS_API_SERVED_MODEL_H
#define DAVROS_API_SERVED_MODEL_H

/*
 * api/served_model — models a server serves beside its primary one
 * (multi-model serving and hot swap, ROADMAP 2.13 / 3.14).
 *
 * A served model is a GGUF file loaded with its own tokenizer, one CPU
 * batch core of --parallel slots (KV for one context per slot, at most the
 * model's trained context), a device thread and an engine proc. The
 * engine is a dynamic TRANSIENT child of the app's supervisor
 * (xtc_sup_add_child), named "model.<name>.<seq>" in the app registry, so
 * it restarts on its own after a crash and a swap's new engine never
 * shares a name with the one it replaces.
 *
 * The models live in ApiContext.models (engine/model_registry.h); these
 * are its loader callbacks. A request takes a reference with
 * model_registry_acquire and holds it until its last job is freed, so a
 * model is unloaded (served_model_unload, after the registry's RCU grace
 * period) only when no request runs on it. Unload never waits for the
 * engine (which runs on the app's loop): it sends the engine the app's
 * shutdown message and parks the model on ApiContext.models_retired; the
 * engine's clean DOWN (served_model_engine_down) marks it, and
 * served_models_collect (the keeper's sweep, or a load waiting for room)
 * joins its device thread, frees the weights and gives the registry its
 * bytes back. Every model load, unload and reclaim runs off the loop, on
 * the blocking pool or on main.
 *
 * Each served model has its own LoRA adapters (LoraRegistry of its
 * shape): POST /v1/lora/load {"model": "<served>", ...} loads one from
 * --lora-dir for it, and a request to it names one with "lora" (or
 * "model": "<served>:<adapter>").
 *
 * The server's --control-vector files load again at each served model's
 * width when they fit it (layers and dim): a request's "steering" names
 * one, as on the primary. A served model runs no default steering (the
 * files were chosen for the primary).
 *
 * Limits, each refused with a clear message: the model must be one the
 * batch core serves (batch_core_supported) and runs on the CPU, with
 * --parallel 2 or more; requests to it run without images, and its draft
 * model is the one ,draft= or "draft" named (not --draft-model, the
 * primary's). best_of, mcts and echo with logprobs run exclusive on
 * its slot 0 (run_exclusive reads the model from the job's engine);
 * prompt-lookup drafts (--spec ngram, "speculative") run on its core.
 */

#include "api/api_server.h"
#include "api/json_write.h"
#include "core/config.h"
#include "core/moe_config.h"
#include "core/weights.h"
#include "engine/engine.h"
#include "engine/model_registry.h"
#include "tokenizer/tokenizer.h"

typedef struct ServedModel ServedModel;

/* What the request path reads of a model: the primary's fields or a
 * served model's. */
typedef struct {
    const Config             *cfg;
    const TransformerWeights *w;
    const MoEConfig          *mc;
    Tokenizer                *tok;
    EngineShared             *engine;
    const char               *id;     /* the name requests use (the primary's model id) */
    LoraRegistry             *loras;  /* the model's adapters (its own shape) */
    const SteerSet           *steer;  /* --control-vector files at its width, or NULL */
} ModelView;

/* The registry's loader for ctx (ud = ctx). The memory cost a load reports
 * is the GGUF file's size plus the KV it allocated. */
ModelLoaderOps served_model_ops(ApiContext *ctx);

/* The view of the model a registry entry holds. */
ModelView served_model_view(const ModelEntry *e);

/* The adapters of the served model called name, with a reference to it
 * in *ref (release with model_registry_release), or NULL when no served
 * model has that name. */
LoraRegistry *served_model_loras(ApiContext *ctx, const char *name, ModelEntry **ref);

/* Starts the model's engine under the app's supervisor. From a proc on
 * the app's loop (xtc_sup_add_child awaits the supervisor). Returns 0, or
 * -1 (the model then answers 503 until it is unloaded). Idempotent. */
int served_model_start(ApiContext *ctx, const ModelEntry *e);

/* Loads DIR/<name>.gguf (--models-dir) under name, or path when given
 * (POST /v1/models/load: a bare file name in DIR), with the draft model
 * draft (a bare file name in DIR; NULL: none). Blocking: call it on the
 * blocking pool. Returns 0 (loaded, or loaded already), or an HTTP status
 * with why: 403 without --models-dir, 400 for a bad name or file, 404 for a
 * missing file, 409 for a name that is loaded or a model that does not fit
 * the memory budget, 422 for a file the server cannot run (or a draft of
 * another vocabulary). */
int api_models_load_named(ApiContext *ctx, const char *name, const char *file, const char *draft,
                          char *why, size_t why_cap);

/* The endpoints, as heap JSON bodies (caller frees) with *status set:
 * POST /v1/models/load {"name", "path"?, "draft"?, "replace"?} and
 * POST /v1/models/unload {"name"}. Load runs on the blocking pool. */
char *api_models_load(ApiContext *ctx, const char *body, int *status);
char *api_models_unload(ApiContext *ctx, const char *body, int *status);

/* /v1/models entries for the served models: ",{...}" each, appended to
 * jb. */
void served_models_list(ApiContext *ctx, JsonBuf *jb);

/* Slots in use and requests waiting over every served model's engine
 * (GET /load). */
void served_models_load(ApiContext *ctx, int *running, int *waiting);

/* Draft tokens proposed and accepted over every served model's batch core
 * (/metrics' davros_spec_*_total, beside the primary's engines). */
void served_models_spec(ApiContext *ctx, long long *proposed, long long *accepted);

/* --keep-alive: unloads run-time models idle that long, then frees what
 * unloads retired (model_registry_reclaim, served_models_collect). On the
 * blocking pool. */
void served_models_sweep(ApiContext *ctx);

/* The registry name of the models-keeper proc, which the sweep runs on
 * (http_server.c); a served engine's clean DOWN wakes it. */
#define SERVED_MODELS_KEEPER "models-keeper"

/* The supervisor's on_child_down for a served model's engine (spec.arg is
 * engine_arg): clean = it returned (its unload's stop). Must not park. */
void served_model_engine_down(ApiContext *ctx, void *engine_arg, int clean);

/* Frees every retired model whose engine has stopped. Off the loop. ud is
 * the ApiContext. Returns whether the server still runs. */
int served_models_collect(void *ud);

/* Before the app's loop is freed: no served model's device thread or
 * engine state refers to it or its registry any more. */
void served_models_detach(ApiContext *ctx);

/* After the app is gone: frees every model, retired or loaded, and the
 * registry. */
void served_models_fini(ApiContext *ctx);

#endif /* DAVROS_API_SERVED_MODEL_H */
