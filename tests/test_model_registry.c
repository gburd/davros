/**
 * test_model_registry.c — engine/model_registry (multi-model serving and hot
 * swap, 2026-11-21): names, the memory budget with LRU eviction and pinning,
 * unload and swap while a request holds the model (unloaded only after it
 * lets go and a grace period passes), keep-alive expiry, and readers on
 * several threads during repeated swaps never see an unloaded model.
 *
 * The loader is a fake: a "model" is a small struct whose cost is parsed
 * from the path ("m:<bytes>"). Unloaded models are poisoned and kept until
 * the end, so a reader that touched one after its unload is caught.
 */
#include "engine/model_registry.h"
#include "test_harness.h"

#include <xtc_rcu.h>
#include <pthread.h>
#include <sched.h>
#include <stdatomic.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>

#define LIVE 0x11115u
#define DEAD 0xdeadu

typedef struct FakeModel {
    atomic_uint       magic;
    char              path[64];
    struct FakeModel *next_dead;
} FakeModel;

static atomic_int g_live;
static FakeModel *g_dead;
static pthread_mutex_t g_dead_mu = PTHREAD_MUTEX_INITIALIZER;

static void *fake_load(void *ud, const char *path, const ModelLoadSpec *spec, size_t *bytes,
                       char *why, size_t cap) {
    (void)ud;
    (void)spec;
    unsigned long n = 0;
    if (strcmp(path, "noroom") == 0) {   /* a loader that found the budget too small */
        snprintf(why, cap, "budget too small");
        *bytes = MODEL_LOAD_NO_ROOM;
        return NULL;
    }
    if (sscanf(path, "m:%lu", &n) != 1) { snprintf(why, cap, "no such file"); return NULL; }
    FakeModel *m = (FakeModel *)calloc(1, sizeof(*m));
    atomic_init(&m->magic, LIVE);
    snprintf(m->path, sizeof(m->path), "%s", path);
    *bytes = n;
    atomic_fetch_add(&g_live, 1);
    return m;
}

/* The thread the last unload ran on: the loader's unload joins device
 * threads, so it must run on model_registry_reclaim's caller, never on
 * libxtc's rcu reclaimer thread. */
static pthread_t g_unload_thread;

static int fake_unload(void *ud, void *p) {
    (void)ud;
    g_unload_thread = pthread_self();
    FakeModel *m = (FakeModel *)p;
    atomic_store(&m->magic, DEAD);
    pthread_mutex_lock(&g_dead_mu);
    m->next_dead = g_dead;
    g_dead = m;
    pthread_mutex_unlock(&g_dead_mu);
    atomic_fetch_sub(&g_live, 1);
    return MODEL_UNLOAD_DONE;
}

static void free_dead(void) {
    while (g_dead) { FakeModel *n = g_dead->next_dead; free(g_dead); g_dead = n; }
}

static const ModelLoaderOps k_ops = { fake_load, fake_unload, NULL, NULL, NULL };

static FakeModel *fm(ModelEntry *e) { return (FakeModel *)model_registry_model(e); }

static void test_names_and_unload_while_held(void) {
    ModelRegistry r;
    TEST_ASSERT(model_registry_init(&r, &k_ops, 0) == MODEL_REG_OK, "init");
    char why[160];
    TEST_ASSERT(model_registry_load(&r, "a", "m:10", NULL, 0,
                                    why, sizeof(why)) == MODEL_REG_OK, "load a");
    TEST_ASSERT(model_registry_load(&r, "b", "m:20", NULL, 0,
                                    why, sizeof(why)) == MODEL_REG_OK, "load b");
    TEST_ASSERT(model_registry_load(&r, "a", "m:10", NULL, 0,
                                    why, sizeof(why)) == MODEL_REG_E_TAKEN, "taken");
    TEST_ASSERT(model_registry_load(&r, "x/y", "m:1", NULL, 0,
                                    why, sizeof(why)) == MODEL_REG_E_NAME, "bad name");
    TEST_ASSERT(model_registry_load(&r, "c", "nofile", NULL, 0,
                                    why, sizeof(why)) == MODEL_REG_E_LOAD, "load error");
    TEST_ASSERT(atomic_load(&r.used_bytes) == 30, "30 bytes in use");

    ModelEntry *a = model_registry_acquire(&r, "a");
    TEST_ASSERT(a && strcmp(fm(a)->path, "m:10") == 0, "acquire a");
    TEST_ASSERT(model_registry_acquire(&r, "zz") == NULL, "unknown name");
    ModelInfo li[4];
    TEST_ASSERT(model_registry_list(&r, li, 4) == 2 && li[0].active == 1 && li[1].active == 0, "list states");

    TEST_ASSERT(model_registry_unload(&r, "a") == 0, "unload a while held");
    TEST_ASSERT(model_registry_acquire(&r, "a") == NULL, "a gone by name");
    model_registry_reclaim(&r);
    TEST_ASSERT(atomic_load(&fm(a)->magic) == LIVE && atomic_load(&g_live) == 2,
                "a stays loaded while a request holds it");
    model_registry_release(a);
    struct timespec ts = { 0, 50L * 1000000L };
    nanosleep(&ts, NULL);   /* the rcu reclaimer frees the entry meanwhile */
    TEST_ASSERT(atomic_load(&g_live) == 2, "not unloaded until a reclaim");
    g_unload_thread = (pthread_t)0;
    model_registry_reclaim(&r);
    TEST_ASSERT(atomic_load(&g_live) == 1 && atomic_load(&r.used_bytes) == 20,
                "a unloaded after the release and a grace period");
    TEST_ASSERT(pthread_equal(g_unload_thread, pthread_self()),
                "the unload ran on the reclaim's caller");
    TEST_ASSERT(model_registry_unload(&r, "a") == -1, "second unload: not found");
    model_registry_fini(&r);
    TEST_ASSERT(atomic_load(&g_live) == 0, "fini unloads everything");
}

static void test_budget_lru_pinned(void) {
    ModelRegistry r;
    TEST_ASSERT(model_registry_init(&r, &k_ops, 100) == MODEL_REG_OK, "init with budget 100");
    char why[160];
    TEST_ASSERT(model_registry_load(&r, "p", "m:40", NULL, MODEL_REG_PINNED,
                                    why, sizeof(why)) == 0, "pinned p");
    TEST_ASSERT(model_registry_load(&r, "a", "m:30", NULL, 0, why, sizeof(why)) == 0, "a");
    TEST_ASSERT(model_registry_load(&r, "b", "m:30", NULL, 0, why, sizeof(why)) == 0, "b");
    model_registry_release(model_registry_acquire(&r, "a"));   /* a used after b: b is the LRU */
    TEST_ASSERT(model_registry_load(&r, "c", "m:30", NULL, 0,
                                    why, sizeof(why)) == 0, "c evicts one");
    ModelEntry *b = model_registry_acquire(&r, "b"), *a = model_registry_acquire(&r, "a");
    TEST_ASSERT(!b && a, "the least recently used (b) went, a stayed");
    TEST_ASSERT(atomic_load(&r.used_bytes) <= 100 && atomic_load(&r.evictions) == 1, "within budget");
    /* a held, p pinned: only c may go; 60 does not fit even then. */
    TEST_ASSERT(model_registry_load(&r, "d", "m:60", NULL, 0,
                                    why, sizeof(why)) == MODEL_REG_E_BUDGET,
                "too big while the others are held or pinned: refused");
    ModelEntry *p = model_registry_acquire(&r, "p");
    TEST_ASSERT(p != NULL, "pinned model never evicted");
    model_registry_release(p);
    model_registry_release(a);
    TEST_ASSERT(model_registry_load(&r, "d", "m:60", NULL, 0,
                                    why, sizeof(why)) == 0, "fits once a is idle");
    TEST_ASSERT(atomic_load(&r.used_bytes) <= 100, "within budget after eviction");
    model_registry_fini(&r);
    TEST_ASSERT(atomic_load(&g_live) == 0, "all unloaded");
}

static void test_swap_and_expire(void) {
    ModelRegistry r;
    TEST_ASSERT(model_registry_init(&r, &k_ops, 0) == MODEL_REG_OK, "init");
    char why[160];
    TEST_ASSERT(model_registry_load(&r, "m", "m:1", NULL, 0, why, sizeof(why)) == 0, "load m v1");
    ModelEntry *old = model_registry_acquire(&r, "m");
    TEST_ASSERT(model_registry_load(&r, "m", "m:2", NULL, MODEL_REG_REPLACE,
                                    why, sizeof(why)) == 0, "swap to v2");
    ModelEntry *nw = model_registry_acquire(&r, "m");
    TEST_ASSERT(strcmp(fm(old)->path, "m:1") == 0 && strcmp(fm(nw)->path, "m:2") == 0,
                "the holder keeps v1, new lookups get v2");
    model_registry_release(old);
    model_registry_reclaim(&r);
    TEST_ASSERT(atomic_load(&g_live) == 1, "v1 unloaded after its last holder");
    model_registry_release(nw);

    int64_t t0 = xtc_clock_mono();
    TEST_ASSERT(model_registry_expire(&r, t0, 60LL * 1000000000) == 0, "used just now: kept");
    TEST_ASSERT(model_registry_expire(&r, t0 + 61LL * 1000000000, 60LL * 1000000000) == 1,
                "idle past keep-alive: expired");
    model_registry_reclaim(&r);
    TEST_ASSERT(atomic_load(&g_live) == 0, "expired model unloaded");
    model_registry_fini(&r);
}

/* Readers on several threads take and drop the model while a writer swaps
 * it and reclaims; a held model must always be live. */
typedef struct { ModelRegistry *r; atomic_int *stop, *in; int bad, got; } ReaderArg;

static void *reader(void *p) {
    ReaderArg *a = (ReaderArg *)p;
    while (!atomic_load(a->stop)) {
        ModelEntry *e = model_registry_acquire(a->r, "m");
        if (!e) continue;
        if (a->got++ == 0) atomic_fetch_add(a->in, 1);
        for (int k = 0; k < 50; k++)
            if (atomic_load(&fm(e)->magic) != LIVE) a->bad++;
        model_registry_release(e);
    }
    return NULL;
}

static void test_swap_under_readers(void) {
    ModelRegistry r;
    TEST_ASSERT(model_registry_init(&r, &k_ops, 0) == MODEL_REG_OK, "init");
    char why[160];
    TEST_ASSERT(model_registry_load(&r, "m", "m:1", NULL, 0, why, sizeof(why)) == 0, "load m");
    atomic_int stop, in;
    atomic_init(&stop, 0);
    atomic_init(&in, 0);
    enum { NR = 4 };
    pthread_t th[NR];
    ReaderArg ra[NR];
    for (int i = 0; i < NR; i++) {
        ra[i] = (ReaderArg){ &r, &stop, &in, 0, 0 };
        pthread_create(&th[i], NULL, reader, &ra[i]);
    }
    /* The swaps race the readers only once every reader holds the model
     * now and then: thread start is slow on Windows, where all 300 swaps
     * once finished before a reader ran. */
    while (atomic_load(&in) < NR) sched_yield();
    for (int i = 0; i < 300; i++) {
        char path[32];
        snprintf(path, sizeof(path), "m:%d", 2 + i);
        (void)model_registry_load(&r, "m", path, NULL, MODEL_REG_REPLACE, why, sizeof(why));
        if (i % 10 == 9) model_registry_reclaim(&r);
    }
    atomic_store(&stop, 1);
    int bad = 0, got = 0;
    for (int i = 0; i < NR; i++) { pthread_join(th[i], NULL); bad += ra[i].bad; got += ra[i].got; }
    model_registry_reclaim(&r);
    TEST_ASSERT(got > 0, "readers took the model");
    TEST_ASSERT(bad == 0, "no reader saw an unloaded model during 300 swaps");
    TEST_ASSERT(atomic_load(&g_live) == 1, "every swapped-out model was unloaded");
    model_registry_fini(&r);
    TEST_ASSERT(atomic_load(&g_live) == 0, "all unloaded");
}

/* Readers keep taking and dropping a and b while loads of c each need
 * exactly one of them evicted. A reader that takes the chosen model after
 * the writer picked it must not make the writer evict the other one too
 * (the taken model's bytes stay counted until its holder lets go). */
typedef struct { ModelRegistry *r; atomic_int *stop; } HammerArg;

static void *hammer(void *p) {
    HammerArg *a = (HammerArg *)p;
    unsigned k = 0;
    while (!atomic_load(a->stop)) {
        ModelEntry *e = model_registry_acquire(a->r, (k++ & 1) ? "a" : "b");
        model_registry_release(e);
    }
    return NULL;
}

static void test_evict_under_readers(void) {
    ModelRegistry r;
    TEST_ASSERT(model_registry_init(&r, &k_ops, 20) == MODEL_REG_OK, "init with room for two");
    char why[160];
    atomic_int stop;
    atomic_init(&stop, 0);
    enum { NR = 3, ROUNDS = 2000 };
    pthread_t th[NR];
    HammerArg ha = { &r, &stop };
    int extra = 0, refused = 0;
    TEST_ASSERT(model_registry_load(&r, "a", "m:10", NULL, 0, why, sizeof(why)) == 0 &&
                model_registry_load(&r, "b", "m:10", NULL, 0, why, sizeof(why)) == 0, "a and b");
    for (int i = 0; i < NR; i++) pthread_create(&th[i], NULL, hammer, &ha);
    for (int i = 0; i < ROUNDS; i++) {
        long long ev = atomic_load(&r.evictions);
        if (model_registry_load(&r, "c", "m:10", NULL, 0, why, sizeof(why)) != 0) {
            refused++;
            continue;
        }
        if (atomic_load(&r.evictions) - ev > 1) extra++;
        /* Put the evicted one back (c goes first to make room). */
        (void)model_registry_unload(&r, "c");
        model_registry_reclaim(&r);
        (void)model_registry_load(&r, "a", "m:10", NULL, 0, why, sizeof(why));
        (void)model_registry_load(&r, "b", "m:10", NULL, 0, why, sizeof(why));
    }
    atomic_store(&stop, 1);
    for (int i = 0; i < NR; i++) pthread_join(th[i], NULL);
    if (extra || refused) printf("    %d loads evicted two, %d refused\n", extra, refused);
    TEST_ASSERT(extra == 0, "a load that needs one eviction never makes two");
    model_registry_fini(&r);
}

/* Four threads reclaim at once (the server's keep-alive sweep and a load's
 * make_room). Each reclaim advances the registry's xtc_rcu domain twice; a
 * lost advance (two synchronizers' load + store interleaved, libxtc report
 * 22, fixed in 2.4) shows as a shortfall, and a reader in the newer epoch
 * could then have its objects freed under it. */
typedef struct { ModelRegistry *r; int n; } ReclaimArg;

static void *reclaimer(void *p) {
    ReclaimArg *a = (ReclaimArg *)p;
    for (int i = 0; i < a->n; i++) model_registry_reclaim(a->r);
    return NULL;
}

static void test_concurrent_reclaim(void) {
    ModelRegistry r;
    TEST_ASSERT(model_registry_init(&r, &k_ops, 0) == MODEL_REG_OK, "init");
    enum { NT = 4, N = 20000 };
    uint64_t e0 = xtc_rcu_domain_current_epoch(r.rcu);
    pthread_t th[NT];
    ReclaimArg ra = { &r, N };
    for (int i = 0; i < NT; i++) pthread_create(&th[i], NULL, reclaimer, &ra);
    for (int i = 0; i < NT; i++) pthread_join(th[i], NULL);
    uint64_t adv = xtc_rcu_domain_current_epoch(r.rcu) - e0;
    if (adv != 2ull * NT * N) printf("    epoch advanced %llu, expected %llu\n",
                                     (unsigned long long)adv, 2ull * NT * N);
    TEST_ASSERT(adv == 2ull * NT * N, "every reclaim's two epoch advances happened");
    model_registry_fini(&r);
}

/* A loader whose unload finishes later (the server's: the engine must
 * stop first): the bytes stay counted until model_registry_unloaded, so a
 * load that needs them waits for collect, and is refused when it never
 * frees them. */
static int g_deferred_pending;
static void *g_deferred_model;

static int deferred_unload(void *ud, void *p) {
    (void)ud;
    if (g_deferred_pending) return fake_unload(NULL, p);   /* one at a time; the rest at once */
    g_deferred_pending = 1;
    g_deferred_model = p;
    return MODEL_UNLOAD_DEFERRED;
}

static int deferred_collect(void *ud) {
    ModelRegistry *r = (ModelRegistry *)ud;
    if (!g_deferred_pending || !r) return 0;   /* r NULL: it never frees */
    g_deferred_pending = 0;
    (void)fake_unload(NULL, g_deferred_model);
    model_registry_unloaded(r, 30);
    return 1;
}

static void test_deferred_unload(void) {
    ModelRegistry r;
    ModelLoaderOps ops = { fake_load, deferred_unload, NULL, deferred_collect, NULL };
    TEST_ASSERT(model_registry_init(&r, &ops, 50) == MODEL_REG_OK, "init with room for one");
    r.ops.ud = &r;
    char why[160];
    TEST_ASSERT(model_registry_load(&r, "a", "m:30", NULL, 0, why, sizeof(why)) == 0, "a");
    TEST_ASSERT(model_registry_load(&r, "b", "m:30", NULL, 0, why, sizeof(why)) == 0, "b evicts a");
    TEST_ASSERT(atomic_load(&r.used_bytes) == 30 && atomic_load(&r.pending_bytes) == 0,
                "a's bytes counted until its deferred unload finished");
    TEST_ASSERT(atomic_load(&r.evictions) == 1 && atomic_load(&g_live) == 1, "one eviction, a freed");
    /* Now collect never frees: the next load must not overcommit. */
    r.ops.ud = NULL;
    TEST_ASSERT(model_registry_load(&r, "c", "m:30", NULL, 0,
                                    why, sizeof(why)) == MODEL_REG_E_BUDGET,
                "refused while the evicted model's bytes are not back");
    TEST_ASSERT(atomic_load(&r.used_bytes) == 30 && atomic_load(&r.pending_bytes) == 30,
                "b's bytes still counted, as pending");
    r.ops.ud = &r;
    TEST_ASSERT(model_registry_load(&r, "c", "m:30", NULL, 0,
                                    why, sizeof(why)) == 0, "fits once b is freed");
    r.ops.unload = fake_unload;
    model_registry_fini(&r);
    TEST_ASSERT(atomic_load(&g_live) == 0, "all unloaded");

    /* A load refused after its load callback (its real cost, 60, is past
     * the budget; there is no estimate) whose unload defers (a shell the
     * engine link still holds): its bytes stay counted, as pending, until
     * the loader's model_registry_unloaded. */
    TEST_ASSERT(model_registry_init(&r, &ops, 50) == MODEL_REG_OK, "init again");
    r.ops.ud = &r;
    g_deferred_pending = 0;
    TEST_ASSERT(model_registry_load(&r, "d", "m:60", NULL, 0, why, sizeof(why)) ==
                    MODEL_REG_E_BUDGET, "refused after its load");
    TEST_ASSERT(atomic_load(&r.used_bytes) == 60 && atomic_load(&r.pending_bytes) == 60,
                "a refused load's deferred unload keeps its bytes counted");
    g_deferred_pending = 0;
    (void)fake_unload(NULL, g_deferred_model);
    model_registry_unloaded(&r, 60);
    TEST_ASSERT(atomic_load(&r.used_bytes) == 0 && atomic_load(&r.pending_bytes) == 0,
                "and they go back with the loader's unloaded");
    r.ops.unload = fake_unload;
    model_registry_fini(&r);
    TEST_ASSERT(atomic_load(&g_live) == 0, "all unloaded");
}

/* model_registry_room: the budget less the pinned models and the one a
 * swap keeps, whatever requests hold now (row 3-125, a served model's KV
 * sized against it); a loader's MODEL_LOAD_NO_ROOM is the budget's 409. */
static void test_room(void) {
    ModelRegistry r;
    size_t room = 7;
    TEST_ASSERT(model_registry_init(&r, &k_ops, 0) == MODEL_REG_OK, "init without a budget");
    TEST_ASSERT(model_registry_room(&r, NULL, &room) == -1 && room == 7,
                "no budget: no room asked");
    model_registry_fini(&r);
    TEST_ASSERT(model_registry_init(&r, &k_ops, 100) == MODEL_REG_OK, "init with budget 100");
    char why[160];
    TEST_ASSERT(model_registry_load(&r, "p", "m:40", NULL, MODEL_REG_PINNED, why,
                                    sizeof(why)) == 0 &&
                    model_registry_load(&r, "a", "m:30", NULL, 0, why, sizeof(why)) == 0,
                "p, a");
    ModelEntry *a = model_registry_acquire(&r, "a");
    TEST_ASSERT(model_registry_room(&r, NULL, &room) == 0 && room == 60,
                "a held by a request still counts as room (60)");
    TEST_ASSERT(model_registry_room(&r, "a", &room) == 0 && room == 30, "a swap keeps a (30)");
    model_registry_release(a);
    TEST_ASSERT(model_registry_load(&r, "b", "noroom", NULL, 0, why, sizeof(why)) ==
                    MODEL_REG_E_BUDGET && strcmp(why, "budget too small") == 0,
                "the loader's no-room is the budget's refusal, with its reason");
    model_registry_fini(&r);
}

int main(void) {
    RUN_TEST(test_names_and_unload_while_held);
    RUN_TEST(test_budget_lru_pinned);
    RUN_TEST(test_swap_and_expire);
    RUN_TEST(test_swap_under_readers);
    RUN_TEST(test_evict_under_readers);
    RUN_TEST(test_concurrent_reclaim);
    RUN_TEST(test_deferred_unload);
    RUN_TEST(test_room);
    free_dead();
    TEST_SUMMARY();
}
