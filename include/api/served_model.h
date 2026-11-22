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
 * period) only when no request runs on it: unload stops the engine, joins
 * its device thread and frees the weights.
 *
 * Limits, each refused with a clear message: the model must be one the
 * batch core serves (batch_core_supported) and runs on the CPU, with
 * --parallel 2 or more; requests to it run batched only (no best_of,
 * mcts, images or echo with logprobs) and without LoRA adapters,
 * steering or draft models.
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
} ModelView;

/* The registry's loader for ctx (ud = ctx). The memory cost a load reports
 * is the GGUF file's size plus the KV it allocated. */
ModelLoaderOps served_model_ops(ApiContext *ctx);

/* The view of the model a registry entry holds. */
ModelView served_model_view(const ModelEntry *e);

/* Starts the model's engine under the app's supervisor. From a proc on
 * the app's loop (xtc_sup_add_child awaits the supervisor). Returns 0, or
 * -1 (the model then answers 503 until it is unloaded). Idempotent. */
int served_model_start(ApiContext *ctx, const ModelEntry *e);

/* Loads DIR/<name>.gguf (--models-dir) under name, or path when given
 * (POST /v1/models/load: a bare file name in DIR). Blocking: call it on
 * the blocking pool. Returns 0 (loaded, or loaded already), or an HTTP
 * status with why: 403 without --models-dir, 400 for a bad name or file,
 * 404 for a missing file, 409 for a name that is loaded or a model that
 * does not fit the memory budget, 422 for a file the server cannot run. */
int api_models_load_named(ApiContext *ctx, const char *name, const char *file, char *why, size_t why_cap);

/* The endpoints, as heap JSON bodies (caller frees) with *status set:
 * POST /v1/models/load {"name", "path"?, "replace"?} and
 * POST /v1/models/unload {"name"}. Load runs on the blocking pool. */
char *api_models_load(ApiContext *ctx, const char *body, int *status);
char *api_models_unload(ApiContext *ctx, const char *body, int *status);

/* /v1/models entries for the served models: ",{...}" each, appended to
 * jb. */
void served_models_list(ApiContext *ctx, JsonBuf *jb);

/* --keep-alive: unloads run-time models idle that long, then frees what
 * unloads retired (model_registry_reclaim). On the blocking pool. */
void served_models_sweep(ApiContext *ctx);

/* Before the app's loop is freed: no served model's device thread or
 * engine state refers to it or its registry any more. */
void served_models_detach(ApiContext *ctx);

#endif /* DAVROS_API_SERVED_MODEL_H */
