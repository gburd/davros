#ifndef DAVROS_ENGINE_LORA_REGISTRY_H
#define DAVROS_ENGINE_LORA_REGISTRY_H

/*
 * engine/lora_registry — the server's named LoRA adapters (multi-LoRA
 * serving, ROADMAP 3.8, 2026-11-21).
 *
 * Adapters are loaded at startup (--lora name=path, repeatable) or at run
 * time (POST /v1/lora/load), and each request picks one by name. A request
 * holds a reference from the moment it resolves its adapter until its job
 * is freed, so the weights stay valid for every forward pass the job runs
 * (the device thread reads them through RunState.active_lora).
 *
 * Readers and writers (ROADMAP 2.13, hot swap through xtc_rcu):
 *   - Lookups (request fibers, any thread) take no lock. The adapters are
 *     an immutable table published through an atomic pointer and read
 *     inside a read side of the registry's own xtc_rcu domain; a lookup
 *     takes a reference only while the entry's count is above zero.
 *   - Loads, unloads and swaps are serialised on one xtc_amutex, never
 *     held across a file read. A writer builds the next table, publishes
 *     it and retires the old one. An entry leaves the table holding the
 *     table's reference; when the last reference goes, the entry is
 *     retired too, so a reader that found it in an old table never touches
 *     freed memory.
 *   - Retired tables and entries are freed by libxtc's reclaimer thread
 *     (xtc_rcu_domain_retire_async) once every reader has left, never on a
 *     reader's thread or the server loop: a rank-64 adapter on a 7B model
 *     is hundreds of MB of arrays.
 * A swap (LORA_REG_REPLACE) puts the new adapter under the name in one
 * publish: requests that hold the old one finish with it, and the next
 * lookup gets the new one.
 *
 * One adapter may be the default: requests that name none run it (a bare
 * `--lora path`, as before multi-LoRA). All functions are safe from any
 * thread or fiber.
 */

#include "core/config.h"
#include "core/lora.h"
#include "core/moe_config.h"
#include <stdatomic.h>
#include <stddef.h>

#define LORA_NAME_MAX 64

typedef struct LoraEntry LoraEntry;
struct LoraTable;

typedef struct {
    /* The base model's shape every adapter must match (lora_load_ex). */
    int dim, q_dim, kv_dim, hidden_dim, n_layers;
    struct xtc_amutex *wmu;    /* writers */
    struct rcu_state  *rcu;    /* the registry's xtc_rcu domain (xtc_rcu_domain_t) */
    atomic_uintptr_t   table;  /* struct LoraTable *, published */
    int                max;    /* adapters loaded at once (--lora-max); 0: no cap */
    atomic_uintptr_t   refuse; /* const char *: why this server takes no adapter, or 0 */
} LoraRegistry;

/* The base model's LoRA shape: Qwen3 (QK-norm path) has head_dim from GGUF
 * key_length, so its Q is n_heads*head_dim wide, not dim (Phase 19-B,
 * 2026-10-19). */
void lora_registry_shape(const Config *p, const MoEConfig *mc, int *q_dim, int *kv_dim);

/* Sets the base model's shape; no adapters. Returns 0, or -1 when the
 * lock, the rcu domain or the empty table cannot be made. */
int  lora_registry_init(LoraRegistry *r, int dim, int q_dim, int kv_dim, int hidden_dim,
                        int n_layers);
/* Frees every adapter, waiting for the reclaimer to free what was
 * retired. No request may hold one, no thread may be in a lookup. Safe on
 * a zeroed registry. */
void lora_registry_fini(LoraRegistry *r);

/* From now on every load is refused with why (a static string): the
 * server runs the model where adapters are not applied (device parts, an
 * architecture without the LoRA path). Startup and POST /v1/lora/load
 * both load through lora_registry_load, so both are refused alike. */
void lora_registry_refuse(LoraRegistry *r, const char *why);

enum {
    LORA_REG_DEFAULT = 1u << 0,   /* requests that name no adapter run it */
    LORA_REG_PINNED  = 1u << 1,   /* lora_registry_unload refuses it (startup adapters) */
    LORA_REG_REPLACE = 1u << 2    /* swap out a loaded adapter of that name */
};

/* Loads path under name (1..LORA_NAME_MAX-1 bytes of [A-Za-z0-9._-]);
 * flags: LORA_REG_*. With LORA_REG_REPLACE a loaded adapter of that name
 * is swapped for the new one (which keeps its default and pinned marks
 * and counts in its place against max); without it, or when there is
 * none, the name must be free. Returns 0, -1 when the file cannot be
 * loaded or does not fit the base model, -2 for a bad name, -3 when the
 * name is taken, -4 when the registry refuses adapters
 * (lora_registry_refuse), -5 when max adapters are loaded, -6 when
 * LORA_REG_REPLACE names an adapter that is not loaded, -7 out of
 * memory. why (when not NULL) gets a message. */
int  lora_registry_load(LoraRegistry *r, const char *name, const char *path, unsigned flags,
                        char *why, size_t why_cap);
/* Removes name; its weights go when the last reference does. Returns 0,
 * -1 when no adapter has that name, -2 when it is pinned. */
int  lora_registry_unload(LoraRegistry *r, const char *name);

/* A reference to the adapter called name (NULL name: the default), or
 * NULL when there is none. Lock-free. Release it with
 * lora_registry_release. */
const LoRAWeights *lora_registry_acquire(LoraRegistry *r, const char *name);
void lora_registry_release(LoraRegistry *r, const LoRAWeights *w);

/* Adapters loaded now. */
int  lora_registry_count(LoraRegistry *r);
/* Name of the i-th loaded adapter (0 <= i < count) into buf, whether it
 * is the default, and (sha256 not NULL) its file's SHA-256 in hex.
 * Returns 0, or -1 past the end. */
int  lora_registry_name(LoraRegistry *r, int i, char *buf, size_t cap, int *is_default,
                        char sha256[65]);

/* The name an adapter w (from lora_registry_acquire, still held) is
 * loaded under. */
const char *lora_registry_name_of(const LoRAWeights *w);

#endif /* DAVROS_ENGINE_LORA_REGISTRY_H */
