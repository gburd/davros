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

struct ModelEntry {
    ModelRegistry *r;
    ModelEntry    *next_freed;     /* on r->freed once its grace period passed */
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

/* xtc_rcu free functions: run on libxtc's reclaimer thread once no
 * reader can still see the object (or in model_registry_fini). */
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

/* An entry whose grace period passed: onto r->freed (a lock-free stack),
 * for model_registry_reclaim to unload on its caller's thread. The
 * loader's unload joins device threads and frees gigabytes; it does not
 * run on libxtc's reclaimer thread. */
static void entry_free_cb(void *p) {
    ModelEntry *e = (ModelEntry *)p;
    ModelRegistry *r = e->r;
    uintptr_t head = atomic_load(&r->freed);
    do e->next_freed = (ModelEntry *)head;
    while (!atomic_compare_exchange_weak(&r->freed, &head, (uintptr_t)e));
    if (atomic_fetch_sub(&r->retiring, 1) == 1) (void)xtc_notify_signal(r->freed_note);
}

/* Hands p to libxtc's reclaimer. One it cannot take (65,536 pending, or
 * out of memory) waits on the domain's synchronous list, which the next
 * model_registry_reclaim frees. */
static void retire(ModelRegistry *r, void *p, xtc_rcu_free_fn fn) {
    if (xtc_rcu_domain_retire_async(r->rcu, p, fn) != XTC_OK) xtc_rcu_domain_retire(r->rcu, p, fn);
}

/* Drops one reference; the last one retires the entry. */
static void entry_unref(ModelEntry *e) {
    if (atomic_fetch_sub(&e->refs, 1) != 1) return;
    atomic_fetch_add(&e->r->retiring, 1);
    retire(e->r, e, entry_free_cb);
}

/* Publishes t (under wmu) and retires the table it replaces. */
static void table_publish(ModelRegistry *r, ModelTable *t) {
    ModelTable *old = (ModelTable *)atomic_exchange(&r->table, (uintptr_t)t);
    if (old) retire(r, old, table_free_cb);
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
    atomic_fetch_add(&r->retiring, 1);
    retire(r, e, entry_free_cb);
    return 1;
}

static void unload_freed(ModelRegistry *r);

int model_registry_init(ModelRegistry *r, const ModelLoaderOps *ops, size_t budget_bytes) {
    memset(r, 0, sizeof(*r));
    r->ops = *ops;
    r->budget_bytes = budget_bytes;
    ModelTable *t = table_new(0);
    if (!t || xtc_amutex_create(&r->wmu) != XTC_OK ||
        xtc_notify_create(NULL, &r->freed_note) != XTC_OK ||
        xtc_rcu_domain_create(&r->rcu) != XTC_OK) {
        if (r->wmu) xtc_amutex_destroy(r->wmu);
        if (r->freed_note) xtc_notify_destroy(r->freed_note);
        free(t);
        memset(r, 0, sizeof(*r));
        return MODEL_REG_E_NOMEM;
    }
    t->n = 0;
    atomic_store(&r->table, (uintptr_t)t);
    return MODEL_REG_OK;
}

void model_registry_fini(ModelRegistry *r) {
    if (!r || !r->wmu) return;
    ModelTable *t = (ModelTable *)atomic_exchange(&r->table, (uintptr_t)0);
    for (int i = 0; t && i < t->n; i++) entry_unref(t->e[i]);
    if (t) retire(r, t, table_free_cb);
    /* The destroy drains every retirement of the domain (async ones too)
     * before it returns; then the entries it freed are unloaded here. */
    (void)xtc_rcu_domain_destroy(r->rcu);
    r->rcu = NULL;
    unload_freed(r);
    xtc_notify_destroy(r->freed_note);
    r->freed_note = NULL;
    xtc_amutex_destroy(r->wmu);
    r->wmu = NULL;
}

/* Unloads every entry on r->freed, on the caller's thread. */
static void unload_freed(ModelRegistry *r) {
    ModelEntry *e = (ModelEntry *)atomic_exchange(&r->freed, (uintptr_t)0);
    while (e) {
        ModelEntry *nx = e->next_freed;
        unload_model(r, e->model, e->bytes);
        free(e);
        e = nx;
    }
}

void model_registry_reclaim(ModelRegistry *r) {
    /* The entries retired before this call are freed by libxtc's
     * reclaimer once their grace period ends: wait for that (a grace
     * period; a reader holds a read side only for a table lookup), then
     * unload them here. A synchronize of the domain first frees what the
     * reclaimer could not take (retire's fallback). Since libxtc 2.4 two
     * synchronizers at once each advance the epoch (report 22), so
     * callers need no turn-taking. */
    xtc_rcu_domain_synchronize(r->rcu);
    xtc_rcu_domain_synchronize(r->rcu);
    /* The last free signals freed_note; a stored signal from an earlier
     * round only costs one more look. */
    const int64_t deadline = xtc_clock_mono() + 10LL * 1000 * 1000 * 1000;
    while (atomic_load(&r->retiring) > 0) {
        int64_t left = deadline - xtc_clock_mono();
        if (left <= 0) break;
        (void)xtc_notify_wait(r->freed_note, left < 100 * 1000 * 1000 ? left : 100 * 1000 * 1000);
    }
    unload_freed(r);
}

ModelEntry *model_registry_acquire(ModelRegistry *r, const char *name) {
    if (!r || !name || !r->wmu) return NULL;
    ModelEntry *got = NULL;
    xtc_rcu_domain_read_lock(r->rcu);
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
    xtc_rcu_domain_read_unlock(r->rcu);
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
        (void)xtc_thrd_sleep_ns(1000 * 1000);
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

int model_registry_load(ModelRegistry *r, const char *name, const char *path,
                        const ModelLoadSpec *spec, unsigned flags, char *why, size_t why_cap) {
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
    size_t est = r->ops.estimate ? r->ops.estimate(r->ops.ud, path, spec) : 0;
    if (!make_room(r, est, name)) {
        snprintf(why, why_cap, "not enough room in the model memory budget (%zu MiB) for %s",
                 r->budget_bytes >> 20, name);
        rc = MODEL_REG_E_BUDGET;
        goto out;
    }
    /* Step 2: load it, then check its real cost. */
    ModelEntry *e = (ModelEntry *)calloc(1, sizeof(*e));
    if (!e) { rc = MODEL_REG_E_NOMEM; goto out; }
    e->model = r->ops.load(r->ops.ud, path, spec, &e->bytes, why, why_cap);
    if (!e->model) {
        rc = e->bytes == MODEL_LOAD_RETRY ? MODEL_REG_E_RETRY
           : e->bytes == MODEL_LOAD_NO_ROOM ? MODEL_REG_E_BUDGET : MODEL_REG_E_LOAD;
        free(e);
        if (!why[0]) snprintf(why, why_cap, "could not load %s", path);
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

int model_registry_room(ModelRegistry *r, const char *keep_name, size_t *room) {
    if (r->budget_bytes == 0) return -1;
    long long kept = 0;
    xtc_rcu_domain_read_lock(r->rcu);
    const ModelTable *t = table_get(r);
    for (int i = 0; t && i < t->n; i++) {
        const ModelEntry *e = t->e[i];
        if (e->pinned || (keep_name && strcmp(e->name, keep_name) == 0))
            kept += (long long)e->bytes;
    }
    xtc_rcu_domain_read_unlock(r->rcu);
    *room = (size_t)kept < r->budget_bytes ? r->budget_bytes - (size_t)kept : 0;
    return 0;
}

int model_registry_list(ModelRegistry *r, ModelInfo *out, int max) {
    int n = 0;
    if (!r->wmu) return 0;
    xtc_rcu_domain_read_lock(r->rcu);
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
    xtc_rcu_domain_read_unlock(r->rcu);
    return n;
}
