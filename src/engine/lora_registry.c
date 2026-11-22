/*
 * engine/lora_registry.c — see engine/lora_registry.h.
 */
#include "engine/lora_registry.h"

#include <xtc.h>
#include <xtc_blocking.h>
#include <xtc_proc.h>
#include <xtc_sync.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct LoraEntry {
    LoRAWeights w;              /* first: a LoRAWeights * is its entry */
    char        name[LORA_NAME_MAX];
    int         refs;           /* requests holding it, + 1 while listed */
    int         pinned;         /* LORA_REG_PINNED: never unloaded */
    LoraEntry  *next;
};

static void lock(LoraRegistry *r) { (void)xtc_amutex_lock(r->mu, -1); }
static void unlock(LoraRegistry *r) { (void)xtc_amutex_unlock(r->mu); }

static void entry_free(LoraEntry *e) {
    lora_free(&e->w);
    free(e);
}

static int entry_free_job(void *p) {
    entry_free((LoraEntry *)p);
    return 0;
}

/* Frees an entry nothing references. On a libxtc proc (the server loop)
 * the free goes to the blocking pool: a rank-64 adapter on a 7B model is
 * hundreds of MB of arrays. Off a loop, or when the pool refuses it, it is
 * freed here. */
static void entry_drop(LoraEntry *e) {
    if (!xtc_pid_is_none(xtc_self()) && xtc_blocking_submit(entry_free_job, e) == XTC_OK) return;
    entry_free(e);
}

/* Drops one reference (under the lock); returns the entry when that was
 * the last, for the caller to free outside the lock. */
static LoraEntry *unref_locked(LoraEntry *e) {
    return --e->refs == 0 ? e : NULL;
}

int lora_registry_init(LoraRegistry *r, int dim, int q_dim, int kv_dim, int hidden_dim,
                       int n_layers) {
    memset(r, 0, sizeof(*r));
    r->dim = dim; r->q_dim = q_dim; r->kv_dim = kv_dim;
    r->hidden_dim = hidden_dim; r->n_layers = n_layers;
    return xtc_amutex_create(&r->mu) == XTC_OK ? 0 : -1;
}

void lora_registry_fini(LoraRegistry *r) {
    if (!r) return;
    for (LoraEntry *e = r->list, *nx; e; e = nx) {
        nx = e->next;
        entry_free(e);
    }
    if (r->mu) xtc_amutex_destroy(r->mu);
    memset(r, 0, sizeof(*r));
}

static int name_ok(const char *name) {
    size_t n = name ? strlen(name) : 0;
    if (n == 0 || n >= LORA_NAME_MAX) return 0;
    for (size_t i = 0; i < n; i++) {
        char c = name[i];
        int ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
                 c == '.' || c == '_' || c == '-';
        if (!ok) return 0;
    }
    return 1;
}

static LoraEntry *find_locked(LoraRegistry *r, const char *name) {
    for (LoraEntry *e = r->list; e; e = e->next)
        if (strcmp(e->name, name) == 0) return e;
    return NULL;
}

void lora_registry_refuse(LoraRegistry *r, const char *why) {
    lock(r);
    r->refuse = why;
    unlock(r);
}

/* Under the lock: why the next adapter would exceed r->max, or 0. */
static int full_locked(LoraRegistry *r, char *why, size_t why_cap) {
    if (r->max <= 0 || r->n < r->max) return 0;
    snprintf(why, why_cap, "%d LoRA adapters are loaded, the most --lora-max allows; unload one "
             "first", r->n);
    return 1;
}

int lora_registry_load(LoraRegistry *r, const char *name, const char *path, unsigned flags,
                       char *why, size_t why_cap) {
    char dummy[8];
    if (!why) { why = dummy; why_cap = sizeof(dummy); }
    lock(r);
    const char *refuse = r->refuse;
    unlock(r);
    if (refuse) { snprintf(why, why_cap, "%s", refuse); return -4; }
    if (!name_ok(name)) {
        snprintf(why, why_cap, "adapter names are 1-%d characters of letters, digits, '.', '_' "
                 "and '-'", LORA_NAME_MAX - 1);
        return -2;
    }
    /* Step 1: refuse a taken name or a full registry before reading the file. */
    lock(r);
    int taken = find_locked(r, name) != NULL;
    int full = !taken && full_locked(r, why, why_cap);
    unlock(r);
    if (taken) { snprintf(why, why_cap, "an adapter named %s is already loaded", name); return -3; }
    if (full) return -5;

    /* Step 2: read it, outside the lock (it can be hundreds of MB). */
    LoraEntry *e = (LoraEntry *)calloc(1, sizeof(*e));
    if (!e) { snprintf(why, why_cap, "out of memory"); return -1; }
    if (lora_load_ex(&e->w, path, r->dim, r->q_dim, r->kv_dim, r->hidden_dim, r->n_layers) != TN_OK) {
        free(e);
        snprintf(why, why_cap, "could not load the adapter (not a .lora.bin file for this model; "
                 "the server log says why)");
        return -1;
    }
    snprintf(e->name, sizeof(e->name), "%s", name);
    e->refs = 1;
    e->pinned = (flags & LORA_REG_PINNED) != 0;

    /* Step 3: publish it, unless a concurrent load took the name or the
     * last free place. */
    lock(r);
    int rc = find_locked(r, name) ? -3 : full_locked(r, why, why_cap) ? -5 : 0;
    if (rc != 0) {
        unlock(r);
        entry_free(e);
        if (rc == -3) snprintf(why, why_cap, "an adapter named %s is already loaded", name);
        return rc;
    }
    e->next = r->list;
    r->list = e;
    r->n++;
    if (flags & LORA_REG_DEFAULT) r->def = e;
    unlock(r);
    return 0;
}

int lora_registry_unload(LoraRegistry *r, const char *name) {
    if (!name) return -1;
    LoraEntry *gone = NULL;
    lock(r);
    for (LoraEntry **pp = &r->list; *pp; pp = &(*pp)->next) {
        LoraEntry *e = *pp;
        if (strcmp(e->name, name) != 0) continue;
        if (e->pinned) { unlock(r); return -2; }
        *pp = e->next;
        r->n--;
        if (r->def == e) r->def = NULL;
        gone = unref_locked(e);
        unlock(r);
        if (gone) entry_drop(gone);
        return 0;
    }
    unlock(r);
    return -1;
}

const LoRAWeights *lora_registry_acquire(LoraRegistry *r, const char *name) {
    if (!r || !r->mu) return NULL;
    lock(r);
    LoraEntry *e = name ? find_locked(r, name) : r->def;
    if (e) e->refs++;
    unlock(r);
    return e ? &e->w : NULL;
}

void lora_registry_release(LoraRegistry *r, const LoRAWeights *w) {
    if (!r || !w) return;
    LoraEntry *e = (LoraEntry *)(void *)w;   /* w is the entry's first member */
    lock(r);
    LoraEntry *gone = unref_locked(e);
    unlock(r);
    if (gone) entry_drop(gone);
}

int lora_registry_count(LoraRegistry *r) {
    if (!r || !r->mu) return 0;
    lock(r);
    int n = r->n;
    unlock(r);
    return n;
}

int lora_registry_name(LoraRegistry *r, int i, char *buf, size_t cap, int *is_default,
                       char sha256[65]) {
    if (!r || !r->mu) return -1;
    lock(r);
    LoraEntry *e = r->list;
    for (int k = 0; e && k < i; k++) e = e->next;
    if (e) {
        snprintf(buf, cap, "%s", e->name);
        if (is_default) *is_default = e == r->def;
        if (sha256) memcpy(sha256, e->w.sha256, 65);
    }
    unlock(r);
    return e ? 0 : -1;
}
