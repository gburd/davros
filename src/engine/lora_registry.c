/*
 * engine/lora_registry.c — see engine/lora_registry.h.
 */
#include "engine/lora_registry.h"

#include <xtc.h>
#include <xtc_rcu.h>
#include <xtc_sync.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

struct LoraEntry {
    LoRAWeights w;              /* first: a LoRAWeights * is its entry */
    LoraRegistry *r;            /* for the retire's domain */
    char        name[LORA_NAME_MAX];
    atomic_int  refs;           /* the table's (while listed) + one per holder */
    int         pinned;         /* LORA_REG_PINNED: never unloaded */
};

/* An immutable snapshot of the loaded adapters, newest first. A writer
 * never edits a published table: it builds the next one and retires this
 * one. def is one of e[] or NULL. */
typedef struct LoraTable {
    int        n;
    LoraEntry *def;
    LoraEntry *e[];
} LoraTable;

static LoraTable *table_get(const LoraRegistry *r) {
    return (LoraTable *)atomic_load(&r->table);
}

static LoraTable *table_new(int n) {
    size_t slots = (size_t)(n > 0 ? n : 1);
    LoraTable *t = (LoraTable *)calloc(1, sizeof(*t) + slots * sizeof(LoraEntry *));
    if (t) t->n = n;
    return t;
}

/* xtc_rcu free functions: run on libxtc's reclaimer thread once no reader
 * can still see the object (or in lora_registry_fini). */
static void table_free_cb(void *p) { free(p); }

static void entry_free_cb(void *p) {
    LoraEntry *e = (LoraEntry *)p;
    lora_free(&e->w);
    free(e);
}

/* Hands p to the reclaimer. A retirement it cannot record (65,536 pending,
 * or out of memory) waits on the domain's synchronous list instead, which
 * the next lora_registry_fini (or a later writer's synchronize) frees. */
static void retire(LoraRegistry *r, void *p, xtc_rcu_free_fn fn) {
    if (xtc_rcu_domain_retire_async(r->rcu, p, fn) != XTC_OK) xtc_rcu_domain_retire(r->rcu, p, fn);
}

/* Drops one reference; the last one retires the entry. */
static void entry_unref(LoraEntry *e) {
    if (atomic_fetch_sub(&e->refs, 1) == 1) retire(e->r, e, entry_free_cb);
}

/* Under wmu: publishes t and retires the table it replaces. */
static void table_publish(LoraRegistry *r, LoraTable *t) {
    LoraTable *old = (LoraTable *)atomic_exchange(&r->table, (uintptr_t)t);
    if (old) retire(r, old, table_free_cb);
}

static int find(const LoraTable *t, const char *name) {
    for (int i = 0; t && i < t->n; i++)
        if (strcmp(t->e[i]->name, name) == 0) return i;
    return -1;
}

void lora_registry_shape(const Config *p, const MoEConfig *mc, int *q_dim, int *kv_dim) {
    int lhd = (mc && mc->has_qk_norm && mc->attn_head_dim > 0) ? mc->attn_head_dim : 0;
    *q_dim = lhd ? p->n_heads * lhd : p->dim;
    *kv_dim = lhd ? p->n_kv_heads * lhd : config_kv_dim(p);
}

int lora_registry_init(LoraRegistry *r, int dim, int q_dim, int kv_dim, int hidden_dim,
                       int n_layers) {
    memset(r, 0, sizeof(*r));
    r->dim = dim; r->q_dim = q_dim; r->kv_dim = kv_dim;
    r->hidden_dim = hidden_dim; r->n_layers = n_layers;
    LoraTable *t = table_new(0);
    if (!t || xtc_amutex_create(&r->wmu) != XTC_OK || xtc_rcu_domain_create(&r->rcu) != XTC_OK) {
        if (r->wmu) xtc_amutex_destroy(r->wmu);
        free(t);
        memset(r, 0, sizeof(*r));
        return -1;
    }
    t->n = 0;
    atomic_store(&r->table, (uintptr_t)t);
    return 0;
}

void lora_registry_fini(LoraRegistry *r) {
    if (!r || !r->wmu) return;
    /* Every entry loses the table's reference (no request holds one, so
     * each is retired), then the domain's destroy drains every retirement. */
    LoraTable *t = (LoraTable *)atomic_exchange(&r->table, (uintptr_t)0);
    for (int i = 0; t && i < t->n; i++) entry_unref(t->e[i]);
    if (t) retire(r, t, table_free_cb);
    (void)xtc_rcu_domain_destroy(r->rcu);
    xtc_amutex_destroy(r->wmu);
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

void lora_registry_refuse(LoraRegistry *r, const char *why) {
    atomic_store(&r->refuse, (uintptr_t)why);
}

/* Why the next adapter would exceed r->max in table t, or 0. */
static int full(const LoraRegistry *r, const LoraTable *t, char *why, size_t why_cap) {
    if (r->max <= 0 || t->n < r->max) return 0;
    snprintf(why, why_cap, "%d LoRA adapters are loaded, the most --lora-max allows; unload one "
             "first", t->n);
    return 1;
}

/* Whether name can take a new adapter in table t (-3 taken, -5 full, -6 a
 * swap with nothing to swap, 0 yes), why set on a refusal. */
static int place_for(const LoraRegistry *r, const LoraTable *t, const char *name, int replace,
                     char *why, size_t why_cap) {
    int i = find(t, name);
    if (replace && i < 0) {
        snprintf(why, why_cap, "no adapter named %s is loaded to replace", name);
        return -6;
    }
    if (!replace && i >= 0) {
        snprintf(why, why_cap, "an adapter named %s is already loaded", name);
        return -3;
    }
    return !replace && full(r, t, why, why_cap) ? -5 : 0;
}

/* Under wmu: the table with e in place of the adapter called e->name (a
 * swap, e taking its marks) or added first. Returns 0, or -7. */
static int table_put(LoraRegistry *r, LoraEntry *e, int is_default) {
    LoraTable *t = table_get(r);
    int i = find(t, e->name);
    LoraTable *n = table_new(i >= 0 ? t->n : t->n + 1);
    if (!n) return -7;
    LoraEntry *gone = i >= 0 ? t->e[i] : NULL;
    if (gone) {
        memcpy(n->e, t->e, (size_t)t->n * sizeof(LoraEntry *));
        n->e[i] = e;
        e->pinned = e->pinned || gone->pinned;
        n->def = t->def == gone ? e : t->def;
    } else {
        n->e[0] = e;
        memcpy(n->e + 1, t->e, (size_t)t->n * sizeof(LoraEntry *));
        n->def = t->def;
    }
    if (is_default) n->def = e;
    table_publish(r, n);
    if (gone) entry_unref(gone);   /* after the publish: a new lookup finds e */
    return 0;
}

int lora_registry_load(LoraRegistry *r, const char *name, const char *path, unsigned flags,
                       char *why, size_t why_cap) {
    char dummy[8];
    if (!why) { why = dummy; why_cap = sizeof(dummy); }
    const char *refuse = (const char *)atomic_load(&r->refuse);
    if (refuse) { snprintf(why, why_cap, "%s", refuse); return -4; }
    if (!name_ok(name)) {
        snprintf(why, why_cap, "adapter names are 1-%d characters of letters, digits, '.', '_' "
                 "and '-'", LORA_NAME_MAX - 1);
        return -2;
    }
    const int replace = (flags & LORA_REG_REPLACE) != 0;
    /* Step 1: refuse a taken name, a missing one to swap or a full
     * registry before reading the file. */
    xtc_rcu_domain_read_lock(r->rcu);
    int rc = place_for(r, table_get(r), name, replace, why, why_cap);
    xtc_rcu_domain_read_unlock(r->rcu);
    if (rc != 0) return rc;

    /* Step 2: read it, holding no lock (it can be hundreds of MB). */
    LoraEntry *e = (LoraEntry *)calloc(1, sizeof(*e));
    if (!e) { snprintf(why, why_cap, "out of memory"); return -7; }
    if (lora_load_ex(&e->w, path, r->dim, r->q_dim, r->kv_dim, r->hidden_dim, r->n_layers) != TN_OK) {
        free(e);
        snprintf(why, why_cap, "could not load the adapter (not a .lora.bin file for this model; "
                 "the server log says why)");
        return -1;
    }
    e->r = r;
    snprintf(e->name, sizeof(e->name), "%s", name);
    atomic_init(&e->refs, 1);
    e->pinned = (flags & LORA_REG_PINNED) != 0;

    /* Step 3: publish it, unless a concurrent writer changed the answer
     * meanwhile (took the name, the last place, or the adapter to swap). */
    (void)xtc_amutex_lock(r->wmu, -1);
    rc = place_for(r, table_get(r), name, replace, why, why_cap);
    if (rc == 0) rc = table_put(r, e, (flags & LORA_REG_DEFAULT) != 0);
    (void)xtc_amutex_unlock(r->wmu);
    if (rc != 0) {
        if (rc == -7) snprintf(why, why_cap, "out of memory");
        entry_free_cb(e);   /* never published */
    }
    return rc;
}

int lora_registry_unload(LoraRegistry *r, const char *name) {
    if (!name || !r->wmu) return -1;
    (void)xtc_amutex_lock(r->wmu, -1);
    LoraTable *t = table_get(r);
    int i = find(t, name), rc = i < 0 ? -1 : t->e[i]->pinned ? -2 : 0;
    LoraTable *n = rc == 0 ? table_new(t->n - 1) : NULL;
    if (rc == 0 && !n) rc = -7;
    if (rc == 0) {
        LoraEntry *gone = t->e[i];
        for (int k = 0, j = 0; k < t->n; k++)
            if (k != i) n->e[j++] = t->e[k];
        n->def = t->def == gone ? NULL : t->def;
        table_publish(r, n);
        entry_unref(gone);   /* its weights go with the last holder */
    }
    (void)xtc_amutex_unlock(r->wmu);
    return rc;
}

const LoRAWeights *lora_registry_acquire(LoraRegistry *r, const char *name) {
    if (!r || !r->wmu) return NULL;
    LoraEntry *got = NULL;
    xtc_rcu_domain_read_lock(r->rcu);
    for (;;) {
        const LoraTable *t = table_get(r);
        int i = name ? find(t, name) : -1;
        LoraEntry *e = name ? (i >= 0 ? t->e[i] : NULL) : t->def;
        if (!e) break;
        int c = atomic_load(&e->refs);
        while (c > 0 && !atomic_compare_exchange_weak(&e->refs, &c, c + 1)) {}
        if (c > 0) { got = e; break; }
        /* Unloaded or swapped under us (refs reached 0): its table is no
         * longer the published one, and the new one has the replacement. */
        if (table_get(r) == t) break;
    }
    xtc_rcu_domain_read_unlock(r->rcu);
    return got ? &got->w : NULL;
}

void lora_registry_release(LoraRegistry *r, const LoRAWeights *w) {
    (void)r;
    if (!w) return;
    entry_unref((LoraEntry *)(void *)w);   /* w is the entry's first member */
}

int lora_registry_count(LoraRegistry *r) {
    if (!r || !r->wmu) return 0;
    xtc_rcu_domain_read_lock(r->rcu);
    int n = table_get(r)->n;
    xtc_rcu_domain_read_unlock(r->rcu);
    return n;
}

const char *lora_registry_name_of(const LoRAWeights *w) {
    /* w is the entry's first member. */
    return w ? ((const LoraEntry *)(const void *)w)->name : NULL;
}

int lora_registry_name(LoraRegistry *r, int i, char *buf, size_t cap, int *is_default,
                       char sha256[65]) {
    if (!r || !r->wmu || i < 0) return -1;
    xtc_rcu_domain_read_lock(r->rcu);
    const LoraTable *t = table_get(r);
    const LoraEntry *e = i < t->n ? t->e[i] : NULL;
    if (e) {
        snprintf(buf, cap, "%s", e->name);
        if (is_default) *is_default = e == t->def;
        if (sha256) memcpy(sha256, e->w.sha256, 65);
    }
    xtc_rcu_domain_read_unlock(r->rcu);
    return e ? 0 : -1;
}
