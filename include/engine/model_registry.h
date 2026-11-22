#ifndef DAVROS_ENGINE_MODEL_REGISTRY_H
#define DAVROS_ENGINE_MODEL_REGISTRY_H

/*
 * engine/model_registry — the models one server serves, by name (multi-model
 * serving and hot swap, ROADMAP 2.13 / 3.14, 2026-11-21).
 *
 * Each entry is a loaded model under a name, with what it costs in memory.
 * What a "model" is belongs to the caller: the registry holds an opaque
 * pointer that ModelLoaderOps.load made and ModelLoaderOps.unload frees (the
 * server's loader maps a GGUF file and builds its engine; tests use fakes).
 *
 * Readers and writers:
 *   - Lookups (request fibers, any thread) take no lock. The name table is
 *     published through an atomic pointer and read inside an xtc_rcu
 *     read-side; a lookup takes a reference on the entry only while its
 *     count is above zero, and the reference keeps the model loaded for as
 *     long as the request runs.
 *   - Loads, unloads and swaps are serialised on one xtc_amutex. A writer
 *     builds a new table, publishes it, and hands the old one to
 *     xtc_rcu_retire. An entry leaves the table holding the table's
 *     reference; when the last reference goes, the entry is retired the
 *     same way, so a reader that found it in an old table never touches
 *     freed memory, and the model is unloaded only after the grace period.
 *   - Retired objects are freed by model_registry_reclaim(), which waits for
 *     two grace periods (xtc_rcu frees a retirement two epochs later), one
 *     caller at a time (see model_registry_reclaim in the .c). It
 *     spins until readers leave, so the server calls it off the loop (the
 *     blocking pool); loads call it themselves before they give up on the
 *     memory budget. NB: xtc_rcu has no grace-period callback, so a model
 *     whose last holder lets go after its unload stays mapped until the next
 *     reclaim: the server must call it after releases too (its keep-alive
 *     sweep does).
 *
 * Memory budget: budget_bytes (0: none) bounds the sum of the loaded
 * models' costs, counted until a model is actually unloaded (a deferred
 * unload counts until model_registry_unloaded). A load that would exceed
 * it first unloads idle models (no request holding them, not pinned),
 * least recently used first, and waits up to 10 s for deferred unloads to
 * finish (calling ModelLoaderOps.collect); if that is not enough, it is
 * refused. NB: that wait sleeps the calling thread, so a load that may
 * evict runs off the loop; on a proc it does not wait at all, since a
 * deferred unload may need the loop to finish.
 */

#include <stdatomic.h>
#include <stddef.h>
#include <stdint.h>

#define MODEL_NAME_MAX 128

typedef struct {
    /* Loads the model at path and sets *bytes to its memory cost; NULL on
     * failure, with why. Called on the writer's thread without the
     * registry's table lock held by readers (they never wait for it). */
    void *(*load)(void *ud, const char *path, size_t *bytes, char *why, size_t why_cap);
    /* Frees what load made, or starts freeing it: MODEL_UNLOAD_DONE when
     * it is gone, MODEL_UNLOAD_DEFERRED when the loader frees it later
     * and then calls model_registry_unloaded with its cost (the bytes stay
     * counted until then). Called from model_registry_reclaim (or fini),
     * after every reader has left. NB: a model the registry never
     * published (a load refused after its load callback) must be freed at
     * once (MODEL_UNLOAD_DONE): nothing was started for it. */
    int   (*unload)(void *ud, void *model);
    /* Optional: the cost load would report, before loading (e.g. the file
     * size), so the budget is checked before the work. 0: unknown. */
    size_t (*estimate)(void *ud, const char *path);
    /* Optional: finishes the deferred unloads that can finish now (each
     * calls model_registry_unloaded). A load waiting for room calls it
     * while it waits, off the loop, under the writers' lock; 0 means the
     * rest never will (the server is stopping): stop waiting. */
    int   (*collect)(void *ud);
    void  *ud;
} ModelLoaderOps;

typedef struct ModelEntry ModelEntry;
struct ModelTable;

typedef struct {
    ModelLoaderOps ops;
    size_t         budget_bytes;
    struct xtc_amutex *wmu;          /* writers */
    struct xtc_amutex *rmu;          /* model_registry_reclaim: one caller at a time */
    atomic_uintptr_t table;          /* struct ModelTable *, published (the -std=c99 build has no _Atomic(T *)) */
    atomic_llong   used_bytes;       /* loaded models' costs, until each is unloaded */
    atomic_llong   pending_bytes;    /* of those, models whose deferred unload has not finished */
    atomic_llong   loads, unloads, evictions;
} ModelRegistry;

enum {
    MODEL_REG_PINNED  = 1u << 0,   /* never evicted for the budget */
    MODEL_REG_REPLACE = 1u << 1    /* a loaded model of this name is swapped out */
};

enum { MODEL_UNLOAD_DONE = 0, MODEL_UNLOAD_DEFERRED = 1 };

enum {
    MODEL_REG_OK = 0,
    MODEL_REG_E_LOAD = -1,         /* the loader failed (why says how) */
    MODEL_REG_E_NAME = -2,         /* not a valid name */
    MODEL_REG_E_TAKEN = -3,        /* the name is loaded and MODEL_REG_REPLACE was not given */
    MODEL_REG_E_BUDGET = -4,       /* does not fit in budget_bytes even after evictions */
    MODEL_REG_E_NOMEM = -5
};

/* One loaded model as listed: its name, cost, the requests holding it, when
 * one last took it (xtc_clock_mono ns), and whether it is pinned. */
typedef struct {
    char      name[MODEL_NAME_MAX];
    size_t    bytes;
    int       active;
    int64_t   last_used_ns;
    int       pinned;
} ModelInfo;

/* Returns 0, or MODEL_REG_E_NOMEM. ops is copied. */
int  model_registry_init(ModelRegistry *r, const ModelLoaderOps *ops, size_t budget_bytes);
/* Unloads every model. No request may hold one, no thread may be reading. */
void model_registry_fini(ModelRegistry *r);

/* Loads path under name (1..MODEL_NAME_MAX-1 bytes, no '/', no control
 * characters). flags: MODEL_REG_*. With MODEL_REG_REPLACE an existing model
 * of that name keeps serving the requests that hold it, and new lookups get
 * the new one. Returns MODEL_REG_OK or a MODEL_REG_E_* code (why set). */
int  model_registry_load(ModelRegistry *r, const char *name, const char *path, unsigned flags,
                         char *why, size_t why_cap);
/* Takes name out of the table; requests holding it finish with it. Returns
 * 0, or -1 when no model has that name. */
int  model_registry_unload(ModelRegistry *r, const char *name);
/* Unloads models no request has taken for keep_alive_ns (and not pinned),
 * as of now_ns. Returns how many it took out. */
int  model_registry_expire(ModelRegistry *r, int64_t now_ns, int64_t keep_alive_ns);

/* A reference to the model called name, or NULL. Lock-free; any thread or
 * fiber. Release it with model_registry_release. */
ModelEntry *model_registry_acquire(ModelRegistry *r, const char *name);
void        model_registry_release(ModelEntry *e);
void       *model_registry_model(const ModelEntry *e);
const char *model_registry_entry_name(const ModelEntry *e);

/* A deferred unload (MODEL_UNLOAD_DEFERRED) finished: its bytes are free.
 * Any thread. */
void model_registry_unloaded(ModelRegistry *r, size_t bytes);

/* Frees what earlier unloads, swaps and releases retired: waits for two
 * xtc_rcu grace periods. Blocks while a reader is inside a lookup. */
void model_registry_reclaim(ModelRegistry *r);

/* Up to max loaded models into out, in load order. Returns how many. */
int  model_registry_list(ModelRegistry *r, ModelInfo *out, int max);

#endif /* DAVROS_ENGINE_MODEL_REGISTRY_H */
