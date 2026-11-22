/*
 * engine/model_registry.c — see engine/model_registry.h.
 */
#include "engine/model_registry.h"

#include <xtc.h>
#include <xtc_proc.h>
#include <xtc_rcu.h>
#include <xtc_sync.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

struct ModelEntry {
    ModelRegistry *r;
    char           name[MODEL_NAME_MAX];
    void          *model;
    size_t         bytes;
    int            pinned;
    atomic_int     refs;           /* the table's (while listed) + one per holder */
    atomic_llong   last_used_ns;
};

/* An immutable snapshot of the loaded models. A writer never edits a
 * published table: it builds the next one and retires this one. */
typedef struct ModelTable {
    int         n;
    ModelEntry *e[];
} ModelTable;

static ModelTable *table_get(ModelRegistry *r) {
    return (ModelTable *)atomic_load(&r->table);
}

static ModelTable *table_new(int n) {
    ModelTable *t = (ModelTable *)calloc(1, sizeof(*t) + (size_t)(n > 0 ? n : 1) * sizeof(ModelEntry *));
    if (t) t->n = n;
    return t;
}

/* xtc_rcu callbacks: run once no reader can still see the object. */
static void table_free_cb(void *p) { free(p); }

/* Unloads model: its bytes leave used_bytes now, or move to pending_bytes
 * until the loader's model_registry_unloaded. */
static void unload_model(ModelRegistry *r, void *model, size_t bytes) {
    if (r->ops.unload(r->ops.ud, model) == MODEL_UNLOAD_DEFERRED) {
        atomic_fetch_add(&r->pending_bytes, (long long)bytes);
        return;
    }
    atomic_fetch_sub(&r->used_bytes, (long long)bytes);
    atomic_fetch_add(&r->unloads, 1);
}

void model_registry_unloaded(ModelRegistry *r, size_t bytes) {
    atomic_fetch_sub(&r->used_bytes, (long long)bytes);
    atomic_fetch_sub(&r->pending_bytes, (long long)bytes);
    atomic_fetch_add(&r->unloads, 1);
}

/* A model load made that was never published (no request saw it, its
 * engine never started): the loader frees it at once. */
static void unload_unpublished(ModelRegistry *r, ModelEntry *e) {
    (void)r->ops.unload(r->ops.ud, e->model);
    atomic_fetch_sub(&r->used_bytes, (long long)e->bytes);
    free(e);
}

static void entry_free_cb(void *p) {
    ModelEntry *e = (ModelEntry *)p;
    unload_model(e->r, e->model, e->bytes);
    free(e);
}

/* Drops one reference; the last one retires the entry. */
static void entry_unref(ModelEntry *e) {
    if (atomic_fetch_sub(&e->refs, 1) == 1) xtc_rcu_retire(e, entry_free_cb);
}

/* Publishes t (under wmu) and retires the table it replaces. */
static void table_publish(ModelRegistry *r, ModelTable *t) {
    ModelTable *old = (ModelTable *)atomic_exchange(&r->table, (uintptr_t)t);
    if (old) xtc_rcu_retire(old, table_free_cb);
}

static int find(const ModelTable *t, const char *name) {
    for (int i = 0; t && i < t->n; i++)
        if (strcmp(t->e[i]->name, name) == 0) return i;
    return -1;
}

/* The table without entry i (under wmu): published, and the entry's table
 * reference dropped after, so a reader that sees it at refs 0 finds the new
 * table when it looks again. Returns 0, or -1 out of memory. */
static int table_remove(ModelRegistry *r, int i) {
    ModelTable *t = table_get(r);
    ModelTable *n = table_new(t->n - 1);
    if (!n) return -1;
    for (int k = 0, j = 0; k < t->n; k++)
        if (k != i) n->e[j++] = t->e[k];
    ModelEntry *gone = t->e[i];
    table_publish(r, n);
    entry_unref(gone);
    return 0;
}

/* Under wmu: takes idle entry i (only the table's reference) out of the
 * table and retires it. The table's reference is claimed first (refs 1 ->
 * 0), which a lookup can no longer undo: a request that took the model
 * since the caller looked keeps it, and this returns 0 so the caller picks
 * another. Returns 1 when taken out, 0 when busy, -1 out of memory. */
static int table_evict(ModelRegistry *r, int i) {
    ModelTable *t = table_get(r);
    ModelTable *n = table_new(t->n - 1);
    if (!n) return -1;
    ModelEntry *e = t->e[i];
    int one = 1;
    if (!atomic_compare_exchange_strong(&e->refs, &one, 0)) {
        free(n);
        return 0;
    }
    for (int k = 0, j = 0; k < t->n; k++)
        if (k != i) n->e[j++] = t->e[k];
    table_publish(r, n);
    xtc_rcu_retire(e, entry_free_cb);
    return 1;
}

int model_registry_init(ModelRegistry *r, const ModelLoaderOps *ops, size_t budget_bytes) {
    memset(r, 0, sizeof(*r));
    r->ops = *ops;
    r->budget_bytes = budget_bytes;
    ModelTable *t = table_new(0);
    if (!t || xtc_rcu_init() != XTC_OK || xtc_amutex_create(&r->wmu) != XTC_OK ||
        xtc_amutex_create(&r->rmu) != XTC_OK) {
        if (r->wmu) xtc_amutex_destroy(r->wmu);
        free(t);
        return MODEL_REG_E_NOMEM;
    }
    t->n = 0;
    atomic_store(&r->table, (uintptr_t)t);
    return MODEL_REG_OK;
}

void model_registry_fini(ModelRegistry *r) {
    if (!r || !r->wmu) return;
    ModelTable *t = table_get(r);
    while (t && t->n > 0) {
        (void)table_remove(r, t->n - 1);
        t = table_get(r);
    }
    model_registry_reclaim(r);
    free((void *)atomic_exchange(&r->table, (uintptr_t)0));
    xtc_amutex_destroy(r->wmu);
    xtc_amutex_destroy(r->rmu);
    r->wmu = NULL;
    r->rmu = NULL;
}

void model_registry_reclaim(ModelRegistry *r) {
    /* NB: xtc_rcu_synchronize advances the epoch with a plain load and
     * store (libxtc src/ptc/rcu.c, reported to libxtc as report 22), so two
     * callers at once can lose an advance or move the epoch back, and then
     * free a bucket a reader in the newer epoch still uses. make_room calls
     * this under wmu and the server's keep-alive sweep without it: rmu
     * makes every caller take turns. xtc_rcu frees what was retired at
     * epoch E once the epoch reaches E + 2, so two grace periods free
     * everything retired before this call. */
    (void)xtc_amutex_lock(r->rmu, -1);
    xtc_rcu_synchronize();
    xtc_rcu_synchronize();
    (void)xtc_amutex_unlock(r->rmu);
}

ModelEntry *model_registry_acquire(ModelRegistry *r, const char *name) {
    if (!r || !name) return NULL;
    ModelEntry *got = NULL;
    xtc_rcu_read_lock();
    for (;;) {
        const ModelTable *t = table_get(r);
        int i = find(t, name);
        if (i < 0) break;
        ModelEntry *e = t->e[i];
        int c = atomic_load(&e->refs);
        while (c > 0 && !atomic_compare_exchange_weak(&e->refs, &c, c + 1)) {}
        if (c > 0) { got = e; break; }
        /* Removed under us (refs reached 0): its table is no longer the
         * published one, and the new one has the replacement, if any. */
        if (table_get(r) == t) break;
    }
    xtc_rcu_read_unlock();
    if (got) atomic_store(&got->last_used_ns, (long long)xtc_clock_mono());
    return got;
}

void model_registry_release(ModelEntry *e) {
    if (!e) return;
    atomic_store(&e->last_used_ns, (long long)xtc_clock_mono());
    entry_unref(e);
}

void *model_registry_model(const ModelEntry *e) { return e ? e->model : NULL; }
const char *model_registry_entry_name(const ModelEntry *e) { return e ? e->name : NULL; }

static int name_ok(const char *name) {
    size_t n = name ? strlen(name) : 0;
    if (n == 0 || n >= MODEL_NAME_MAX) return 0;
    for (size_t i = 0; i < n; i++)
        if ((unsigned char)name[i] < 0x20 || name[i] == '/' || name[i] == '\\' || name[i] == 0x7f) return 0;
    return 1;
}

/* Under wmu: the idle (no holder, not pinned) model used longest ago,
 * other than `keep`, or -1. */
static int lru_idle(const ModelTable *t, int keep) {
    int v = -1;
    for (int i = 0; i < t->n; i++) {
        const ModelEntry *e = t->e[i];
        if (i == keep || e->pinned || atomic_load(&e->refs) != 1) continue;
        if (v < 0 || atomic_load(&e->last_used_ns) < atomic_load(&t->e[v]->last_used_ns)) v = i;
    }
    return v;
}

/* Waits (up to 10 s) for a deferred unload to give its bytes back.
 * Returns 1 when some did, 0 when none is pending, none finished, or the
 * caller is a proc (a deferred unload may need its loop to finish). */
static int wait_pending(ModelRegistry *r) {
    long long p0 = atomic_load(&r->pending_bytes);
    if (p0 <= 0 || !xtc_pid_is_none(xtc_self())) return 0;
    for (int i = 0; i < 10000; i++) {
        int more = r->ops.collect ? r->ops.collect(r->ops.ud) : 1;
        if (atomic_load(&r->pending_bytes) < p0) return 1;
        if (!more) return 0;
        struct timespec ts = { 0, 1000 * 1000 };
        nanosleep(&ts, NULL);
    }
    return 0;
}

/* Under wmu: unloads idle models, least recently used first, until `need`
 * more bytes fit in the budget. keep_name: a model not to evict (the one a
 * swap replaces: it serves until the new one is up), or NULL. Returns 1
 * when they fit. */
static int make_room(ModelRegistry *r, size_t need, const char *keep_name) {
    if (r->budget_bytes == 0) return 1;
    for (;;) {
        long long used = atomic_load(&r->used_bytes), pend = atomic_load(&r->pending_bytes);
        if ((size_t)used + need <= r->budget_bytes) return 1;
        /* Enough is on its way out (deferred unloads): wait for it rather
         * than evict more. */
        if (pend > 0 && (size_t)(used - pend) + need <= r->budget_bytes) {
            if (wait_pending(r)) continue;
            return 0;
        }
        ModelTable *t = table_get(r);
        int v = lru_idle(t, keep_name ? find(t, keep_name) : -1);
        if (v < 0) {
            /* Models already out of the table may still wait for their
             * grace period, or for a deferred unload to finish: free or
             * wait for them and look once more. */
            model_registry_reclaim(r);
            if (atomic_load(&r->used_bytes) == used && atomic_load(&r->pending_bytes) == pend &&
                !wait_pending(r))
                return 0;
            continue;
        }
        int got = table_evict(r, v);
        if (got < 0) return 0;
        if (got == 0) continue;   /* a request took it: look again */
        atomic_fetch_add(&r->evictions, 1);
        model_registry_reclaim(r);
    }
}

/* Under wmu: publishes e (replacing the model at index old, or appended
 * when old < 0). Returns 0, or -1 out of memory. */
static int table_put(ModelRegistry *r, ModelEntry *e, int old) {
    ModelTable *t = table_get(r);
    ModelTable *n = table_new(old >= 0 ? t->n : t->n + 1);
    if (!n) return -1;
    for (int k = 0; k < t->n; k++) n->e[k] = t->e[k];
    ModelEntry *gone = old >= 0 ? t->e[old] : NULL;
    n->e[old >= 0 ? old : t->n] = e;
    table_publish(r, n);
    if (gone) entry_unref(gone);
    return 0;
}

int model_registry_load(ModelRegistry *r, const char *name, const char *path, unsigned flags,
                        char *why, size_t why_cap) {
    char dummy[8];
    if (!why) { why = dummy; why_cap = sizeof(dummy); }
    why[0] = '\0';
    if (!name_ok(name)) {
        snprintf(why, why_cap, "model names are 1-%d characters, no '/' or control characters",
                 MODEL_NAME_MAX - 1);
        return MODEL_REG_E_NAME;
    }
    (void)xtc_amutex_lock(r->wmu, -1);
    int rc = MODEL_REG_OK;
    int replace = (flags & MODEL_REG_REPLACE) != 0;
    /* Step 1: the name, and room for the model by its estimate. A swap
     * keeps the old model loaded (it serves its requests) until the new one
     * is up, so the budget must hold both for a while. */
    if (find(table_get(r), name) >= 0 && !replace) {
        snprintf(why, why_cap, "a model named %s is loaded", name);
        rc = MODEL_REG_E_TAKEN;
        goto out;
    }
    size_t est = r->ops.estimate ? r->ops.estimate(r->ops.ud, path) : 0;
    if (!make_room(r, est, name)) {
        snprintf(why, why_cap, "not enough room in the model memory budget (%zu MiB) for %s",
                 r->budget_bytes >> 20, name);
        rc = MODEL_REG_E_BUDGET;
        goto out;
    }
    /* Step 2: load it, then check its real cost. */
    ModelEntry *e = (ModelEntry *)calloc(1, sizeof(*e));
    if (!e) { rc = MODEL_REG_E_NOMEM; goto out; }
    e->model = r->ops.load(r->ops.ud, path, &e->bytes, why, why_cap);
    if (!e->model) {
        free(e);
        if (!why[0]) snprintf(why, why_cap, "could not load %s", path);
        rc = MODEL_REG_E_LOAD;
        goto out;
    }
    atomic_fetch_add(&r->used_bytes, (long long)e->bytes);
    if (e->bytes > est && !make_room(r, 0, name)) {
        unload_unpublished(r, e);
        snprintf(why, why_cap, "not enough room in the model memory budget (%zu MiB) for %s",
                 r->budget_bytes >> 20, name);
        rc = MODEL_REG_E_BUDGET;
        goto out;
    }
    /* Step 3: publish it. */
    e->r = r;
    snprintf(e->name, sizeof(e->name), "%s", name);
    e->pinned = (flags & MODEL_REG_PINNED) != 0;
    atomic_init(&e->refs, 1);
    atomic_init(&e->last_used_ns, (long long)xtc_clock_mono());
    if (table_put(r, e, find(table_get(r), name)) != 0) {
        unload_unpublished(r, e);
        rc = MODEL_REG_E_NOMEM;
        goto out;
    }
    atomic_fetch_add(&r->loads, 1);
out:
    (void)xtc_amutex_unlock(r->wmu);
    return rc;
}

int model_registry_unload(ModelRegistry *r, const char *name) {
    if (!name) return -1;
    (void)xtc_amutex_lock(r->wmu, -1);
    int i = find(table_get(r), name);
    int rc = i >= 0 ? table_remove(r, i) : -1;
    (void)xtc_amutex_unlock(r->wmu);
    return rc;
}

int model_registry_expire(ModelRegistry *r, int64_t now_ns, int64_t keep_alive_ns) {
    int n = 0;
    (void)xtc_amutex_lock(r->wmu, -1);
    for (int i = 0; i < table_get(r)->n;) {
        const ModelEntry *e = table_get(r)->e[i];
        if (!e->pinned && atomic_load(&e->refs) == 1 &&
            now_ns - atomic_load(&e->last_used_ns) >= keep_alive_ns && table_evict(r, i) == 1) {
            n++;
            continue;
        }
        i++;
    }
    (void)xtc_amutex_unlock(r->wmu);
    return n;
}

int model_registry_list(ModelRegistry *r, ModelInfo *out, int max) {
    int n = 0;
    xtc_rcu_read_lock();
    const ModelTable *t = table_get(r);
    for (int i = 0; t && i < t->n && n < max; i++) {
        const ModelEntry *e = t->e[i];
        ModelInfo *m = &out[n++];
        snprintf(m->name, sizeof(m->name), "%s", e->name);
        m->bytes = e->bytes;
        int refs = atomic_load(&e->refs);
        m->active = refs > 1 ? refs - 1 : 0;
        m->last_used_ns = atomic_load(&e->last_used_ns);
        m->pinned = e->pinned;
    }
    xtc_rcu_read_unlock();
    return n;
}
