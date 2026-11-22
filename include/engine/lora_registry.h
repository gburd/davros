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
 * (the device thread reads them through RunState.active_lora). Unloading
 * takes the name away at once (no new request finds it) and frees the
 * weights when the last request holding them lets go: on the blocking pool
 * when that happens on a libxtc proc, so the server loop never frees
 * hundreds of MB.
 *
 * One adapter may be the default: requests that name none run it (a bare
 * `--lora path`, as before multi-LoRA). All functions are safe from any
 * thread or fiber; the lock is an xtc_amutex held only for list updates
 * (never across a file read).
 */

#include "core/lora.h"
#include <stddef.h>

#define LORA_NAME_MAX 64

typedef struct LoraEntry LoraEntry;

typedef struct {
    /* The base model's shape every adapter must match (lora_load_ex). */
    int dim, q_dim, kv_dim, hidden_dim, n_layers;
    struct xtc_amutex *mu;
    LoraEntry *list;           /* loaded, findable by name */
    LoraEntry *def;            /* the default adapter, or NULL */
    int        n;              /* entries in list */
    int        max;            /* adapters loaded at once (--lora-max); 0: no cap */
    const char *refuse;        /* why this server takes no adapter (lora_registry_refuse), or NULL */
} LoraRegistry;

/* Sets the base model's shape; no adapters. Returns 0, or -1 when the
 * lock cannot be created. */
int  lora_registry_init(LoraRegistry *r, int dim, int q_dim, int kv_dim, int hidden_dim,
                        int n_layers);
/* Frees every adapter. No request may hold one. Safe on a zeroed registry. */
void lora_registry_fini(LoraRegistry *r);

/* From now on every load is refused with why (a static string): the
 * server runs the model where adapters are not applied (device parts, an
 * architecture without the LoRA path). Startup and POST /v1/lora/load
 * both load through lora_registry_load, so both are refused alike. */
void lora_registry_refuse(LoraRegistry *r, const char *why);

enum {
    LORA_REG_DEFAULT = 1u << 0,   /* requests that name no adapter run it */
    LORA_REG_PINNED  = 1u << 1    /* lora_registry_unload refuses it (startup adapters) */
};

/* Loads path under name (1..LORA_NAME_MAX-1 bytes of [A-Za-z0-9._-]);
 * flags: LORA_REG_*. Returns 0, -1 when the file
 * cannot be loaded or does not fit the base model, -2 for a bad name, -3
 * when the name is taken, -4 when the registry refuses adapters
 * (lora_registry_refuse), -5 when max adapters are loaded. why (when not
 * NULL) gets a message. */
int  lora_registry_load(LoraRegistry *r, const char *name, const char *path, unsigned flags,
                        char *why, size_t why_cap);
/* Removes name; its weights go when the last reference does. Returns 0,
 * -1 when no adapter has that name, -2 when it is pinned. */
int  lora_registry_unload(LoraRegistry *r, const char *name);

/* A reference to the adapter called name (NULL name: the default), or
 * NULL when there is none. Release it with lora_registry_release. */
const LoRAWeights *lora_registry_acquire(LoraRegistry *r, const char *name);
void lora_registry_release(LoraRegistry *r, const LoRAWeights *w);

/* Adapters loaded now. */
int  lora_registry_count(LoraRegistry *r);
/* Name of the i-th loaded adapter (0 <= i < count) into buf, whether it
 * is the default, and (sha256 not NULL) its file's SHA-256 in hex.
 * Returns 0, or -1 past the end. */
int  lora_registry_name(LoraRegistry *r, int i, char *buf, size_t cap, int *is_default,
                        char sha256[65]);

#endif /* DAVROS_ENGINE_LORA_REGISTRY_H */
