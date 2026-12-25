#ifndef DAVROS_API_SERVED_MODEL_H
#define DAVROS_API_SERVED_MODEL_H

/*
 * api/served_model — models a server serves beside its primary one
 * (multi-model serving and hot swap, ROADMAP 2.13 / 3.14).
 *
 * A served model is a GGUF file loaded with its own tokenizer, one batch
 * core of --parallel slots (KV for one context per slot, at most the
 * model's trained context), its device threads and an engine proc. The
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
 * It runs on the CPU unless its load names a device (,device=, ,ngl=,
 * ,placement= on --serve-model; "device", "ngl", "placement" in POST
 * /v1/models/load; a --models-dir model loaded by name stays on the CPU):
 * then it has device parts of its own, placed by device_setup as the
 * primary's are, against what the device has free once the primary and
 * the models placed before it took theirs, and stepped on device threads
 * of its own ("model<N>.gpu<k>"), so its steps queue behind no other
 * model's. Unloading it frees its parts and their device memory once its
 * engine stops (so an eviction for --models-memory-mb frees them before
 * the load that needed the room). A load naming a device the host lacks
 * is refused before the file is read.
 *
 * Limits, each refused with a clear message: the model must be one the
 * batch core serves (batch_core_supported), with --parallel 2 or more;
 * requests to it run without images, and its draft model is the one
 * ,draft= or "draft" named (not --draft-model, the primary's), refused
 * beside a CPU part of its own. On a device: no LoRA adapters, no
 * --control-vector steering, no openvino. best_of, mcts and echo with
 * logprobs run exclusive on its slot 0 (run_exclusive reads the model
 * from the job's engine); prompt-lookup drafts (--spec
 * ngram, "speculative") run on its core.
 */

#include "api/api_server.h"
#include "api/json_write.h"
#include "core/config.h"
#include "core/gguf_reader.h"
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

/* The device parts device_setup left on ctx (n_parts > 0) as a batch
 * core's options for `want` slots: o's ops, parts, devices (filling
 * ctx->part_device: 0 cpu0, 1 + k gpu<k>), groups and data mode's routes,
 * whose two arrays are route[0..5] (caller storage). kv_budget_tokens 0 (the
 * parts' KV was sized when they were made). The primary's start_parallel
 * and each served model with a device use it. */
void api_parts_options(ApiContext *ctx, int want, BatchCoreOptions *o, int route[6]);

/* The registry's loader for ctx (ud = ctx). The memory cost a load reports
 * is the GGUF file's size plus the KV it allocated. */
ModelLoaderOps served_model_ops(ApiContext *ctx);

/* The view of the model a registry entry holds. */
ModelView served_model_view(const ModelEntry *e);

/* The adapters of the served model called name, with a reference to it
 * in *ref (release with model_registry_release), or NULL when no served
 * model has that name. */
LoraRegistry *served_model_loras(ApiContext *ctx, const char *name, ModelEntry **ref);

/* A served model's file and GGUF metadata (NULL for a Hugging Face
 * directory), for the Ollama routes (api/ollama_api.h). Valid while e is
 * held. */
const char *served_model_path(const ModelEntry *e);

/* --isolate-engine. The link index of e's engine (0: none). The server's
 * --serve-model shells joining the link before it runs; the engine
 * process's run-time load (model k at path, its engine started and in the
 * link: 0, or -1 with why) and unload (0 when done or replaced since, -1
 * when not loaded). */
int served_model_link_k(const ModelEntry *e);
int served_models_link(ApiContext *ctx, struct EngineLink *l);
/* The server's --serve-model shells take the contexts the engine process
 * gave their models (EpHello.seq_len, by link index), as the primary does. */
void served_models_take_ctx(ApiContext *ctx, const int32_t *seq_len);
int served_model_child_load(ApiContext *ctx, const char *name, int k, const char *path,
                            const ModelLoadSpec *spec, long long *bytes, int *got_ctx,
                            int *trained, char *why, size_t why_cap);
int served_model_child_unload(ApiContext *ctx, const char *name, int k);
/* The engine process's registry name of a run-time load (served_model_child_load). */
void served_model_child_key(const char *name, int k, char *key, size_t cap);
const GGUFHeader *served_model_header(const ModelEntry *e);

/* Starts the model's engine under the app's supervisor. From a proc on
 * the app's loop (xtc_sup_add_child awaits the supervisor). Returns 0, or
 * -1 (the model then answers 503 until it is unloaded). Idempotent. */
int served_model_start(ApiContext *ctx, const ModelEntry *e);

/* Loads DIR/<name>.gguf (--models-dir) under name, or path when given
 * (POST /v1/models/load: a bare file name in DIR), with the draft model
 * and the device spec asks for (NULL: neither, the CPU; its draft a bare
 * file name in DIR). Blocking: call it on the blocking pool. Returns 0 (loaded,
 * or loaded already), or an HTTP status with why: 403 without
 * --models-dir, 400 for a bad name, file or spec, 404 for a missing file,
 * 409 for a name that is loaded or a model that does not fit the memory
 * budget, 422 for a file the server cannot run (a draft of another
 * vocabulary, a device the host lacks or that cannot hold it), 503 when an
 * unloaded model's memory on its device is not back yet (retry after
 * SERVED_RETRY_AFTER_S seconds). */
int api_models_load_named(ApiContext *ctx, const char *name, const char *file,
                          const ModelLoadSpec *spec, char *why, size_t why_cap);

/* The Retry-After, in seconds, of a load refused with 503 because an
 * unloaded model's memory on its device was not back in time. */
#define SERVED_RETRY_AFTER_S 5

/* Checks spec's device fields as --device, --gpu-layers and --placement
 * check theirs (ngl and placement need a device other than cpu). 0, or -1
 * with why. */
int served_model_spec_check(const ModelLoadSpec *spec, char *why, size_t why_cap);

/* The endpoints, as heap JSON bodies (caller frees) with *status set:
 * POST /v1/models/load {"name", "path"?, "draft"?, "device"?, "ngl"?,
 * "placement"?, "replace"?} and POST /v1/models/unload {"name"}. Load runs
 * on the blocking pool. */
char *api_models_load(ApiContext *ctx, const char *body, int *status);
char *api_models_unload(ApiContext *ctx, const char *body, int *status);

/* /v1/models entries for the served models: ",{...}" each, appended to
 * jb. */
void served_models_list(ApiContext *ctx, JsonBuf *jb);

/* /v1/config's features.models.served: [{"id", "device", "parts"}] for
 * each loaded served model (its device as its load named it, "cpu"
 * without one; parts 0: the CPU path). [] without served models, and
 * always in the engine process: the server keeps the registry and splices
 * its own list into the engine process's document (api_config_json). */
void served_models_config(ApiContext *ctx, JsonBuf *jb);

/* The engine process's answer to EP_TEXT_SERVED (malloc'd, or NULL): a
 * line per served model, "<link index>\t<parts>\t", then its /v1/models
 * device fields. The server's shells open no device, so the two lists
 * above take these for the models whose engines run there. */
char *served_models_child_text(ApiContext *ctx);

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
