#ifndef DAVROS_ENGINE_BATCH_CORE_H
#define DAVROS_ENGINE_BATCH_CORE_H

/*
 * engine/batch_core — the --parallel N iteration-level scheduler (Phase 23
 * stage 2b), without threads (2026-11-09, libxtc migration P2).
 *
 * N slots, each a RunState (own KV cache) plus its own prefix cache. Each
 * batch_core_iterate() admits waiting jobs that fit (prompt preparation,
 * slot pick by longest cached prefix, KV budget with idle-slot eviction),
 * runs one transformer_forward_multi_ex() pass over every active job (decode
 * rows first, then prompt chunks), and moves finished jobs to the done list.
 * Jobs run the same GenSession code as generate_ex(), so text is identical to
 * sequential serving.
 *
 * Threading: the engine proc owns the core but never touches it while the
 * device worker runs an iteration; iterate runs only on the device thread.
 * Between iterations (device idle, ordered by the hand-off) the engine adds
 * jobs, reads pieces and done jobs, and may reset caches.
 */

#include "backend/backend.h"
#include "transformer/gen_session.h"
#include "kv_cache/prefix_cache.h"
#include "kv_cache/prompt_store.h"
#include <stdatomic.h>

typedef struct {
    int       n_slots;           /* concurrent requests (>= 2 to be useful) */
    int       max_batch_rows;    /* rows per forward pass (decode + prefill chunk) */
    long long kv_budget_tokens;  /* positions all slots may hold together; 0 = no limit */
    /* Device parts (backend/backend.h, 2026-11-15), in layer order: when
     * n_parts > 0 every step runs part 0 .. n_parts - 1, each feeding its
     * hidden states to the next, and the last part's logits go to the
     * sessions. Each part keeps the KV of its layers, one region per slot
     * (created with n_slots slots and max_batch_rows rows). Prompt
     * snapshots (PromptStore) are not used: they copy host KV. The arrays
     * must outlive the core. n_parts 0: the CPU forward pass directly. */
    const DvBackendOps *const *ops;
    DvPart *const *part;
    int       n_parts;
} BatchCoreOptions;

typedef struct BatchCoreJob {
    /* Set by the engine before batch_core_add; read-only afterwards. */
    const char             *prompt;
    const GenerationParams *gp;
    int                     use_cache;
    atomic_int             *abort;  /* non-zero: stop at the next step (cancel, client gone) */
    /* Pieces generated since the engine last took them: NUL-separated. Written
     * on the device thread, read and cleared by the engine between iterations. */
    char   *out;
    size_t  out_len, out_cap;
    int     out_pieces;
    int     out_oom;
    /* Core-private. */
    GenSession g;
    int        prepared;
    struct BatchCoreJob *next;
} BatchCoreJob;

typedef struct BatchCore BatchCore;

/* 1 when this model can be served batched. */
int batch_core_supported(const TransformerWeights *w, const MoEConfig *mc);

/* Slot 0 is slot0 / slot0_cache (shared with the engine's exclusive path,
 * which may only use them while the core is empty); slots 1..n-1 are
 * allocated here. pstore (may be NULL) holds prompt snapshots for all slots.
 * Returns NULL on failure (logged). */
BatchCore *batch_core_create(const Config *cfg, const TransformerWeights *w,
                             RunState *slot0, PrefixCache *slot0_cache,
                             PromptStore *pstore, const MoEConfig *mc,
                             Tokenizer *tok, ThreadPool *tp, const BatchCoreOptions *opt);
void batch_core_destroy(BatchCore *bc);

/* Queues a job (FIFO). Engine side, device idle. */
void batch_core_add(BatchCore *bc, BatchCoreJob *job);

/* One iteration (device thread). */
void batch_core_iterate(BatchCore *bc);

/* The same iteration, stopping after the last part's step is begun
 * (2026-11-12). Returns 1 with the step in flight: *fence_fd is a pollable
 * fd (a GPU's sync_file) that becomes readable when the device is done,
 * owned by the caller, and the caller then calls batch_core_complete
 * (device thread) before anything else touches the core. Returns 0 when
 * the iteration completed (no parts, no step, or the step already
 * finished); *fence_fd is -1. */
int  batch_core_iterate_async(BatchCore *bc, int *fence_fd);
void batch_core_complete(BatchCore *bc);
int  batch_core_pending(const BatchCore *bc);   /* a step awaits batch_core_complete */
int  batch_core_gpu(const BatchCore *bc);       /* the core steps on device parts */

/* 1 while any job is queued, staged or running. */
int batch_core_busy(const BatchCore *bc);

/* Next finished job (its stats are filled), or NULL. Engine side. */
BatchCoreJob *batch_core_take_done(BatchCore *bc);

/* Forget every slot's cached prefix. Only while the core is empty. */
void batch_core_reset_caches(BatchCore *bc);

/* After an engine restart, device idle: ends every session in the core
 * (without saving prompt snapshots), drops all queued, staged, running and
 * done jobs from it, and resets every slot's prefix cache and position. The
 * caller owns those jobs and answers them. */
void batch_core_reset(BatchCore *bc);

/* Rows (tokens) the last batch_core_iterate ran through the forward pass;
 * 0 when it ran none. Engine side, device idle. */
int batch_core_last_rows(const BatchCore *bc);

/* Positions held by all slots, and the budget. */
long long batch_core_kv_committed(const BatchCore *bc);
long long batch_core_kv_budget(const BatchCore *bc);

#endif /* DAVROS_ENGINE_BATCH_CORE_H */
