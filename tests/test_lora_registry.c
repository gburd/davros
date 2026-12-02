/**
 * test_lora_registry.c — engine/lora_registry (multi-LoRA serving, 2026-11-21):
 * named adapters, the default, refused names and shapes, an unload or a
 * swap while a request holds the adapter (the weights stay until it lets
 * go), and swaps while other threads read it (ROADMAP 2.13, xtc_rcu).
 */
#include "engine/lora_registry.h"
#include "test_harness.h"

#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* A rank-1 adapter with only the Q target, every value 0 (F16 zero). */
static void write_adapter(const char *path, int n_layers, int dim, int hidden) {
    FILE *f = fopen(path, "wb");
    if (!f) { TEST_ASSERT(0, "write the adapter file"); return; }
    uint32_t hdr[16];
    memset(hdr, 0, sizeof(hdr));
    float alpha = 1.0f;
    hdr[0] = 0x41524F4Cu; hdr[1] = 1; hdr[2] = (uint32_t)n_layers; hdr[3] = 1;
    memcpy(&hdr[4], &alpha, 4);
    hdr[5] = (uint32_t)dim; hdr[6] = (uint32_t)hidden; hdr[7] = 1u << LORA_TARGET_Q;
    hdr[8] = (uint32_t)dim; hdr[9] = (uint32_t)dim;
    fwrite(hdr, sizeof(hdr), 1, f);
    uint16_t z = 0;
    for (int l = 0; l < n_layers; l++)
        for (int i = 0; i < 2 * dim; i++) fwrite(&z, 2, 1, f);   /* A [1 x dim], B [dim x 1] */
    fclose(f);
}

static void test_registry(void) {
    char a[512], b[512];
    snprintf(a, sizeof(a), "%s", tn_test_tmp("davros-lora-a-XXXXXX"));
    snprintf(b, sizeof(b), "%s", tn_test_tmp("davros-lora-b-XXXXXX"));
    int fa = mkstemp(a), fb = mkstemp(b);
    TEST_ASSERT(fa >= 0 && fb >= 0, "temp files");
    close(fa); close(fb);
    write_adapter(a, 2, 8, 16);
    write_adapter(b, 3, 8, 16);   /* another model's shape */

    LoraRegistry r;
    TEST_ASSERT(lora_registry_init(&r, 8, 8, 8, 16, 2) == 0, "init");
    TEST_ASSERT(lora_registry_acquire(&r, NULL) == NULL, "no default before a load");
    char why[160];
    TEST_ASSERT(lora_registry_load(&r, "sql", a, 0, why, sizeof(why)) == 0, "load sql");
    TEST_ASSERT(lora_registry_load(&r, "sql", a, 0, why, sizeof(why)) == -3, "taken name refused");
    TEST_ASSERT(lora_registry_load(&r, "bad/name", a, 0, why, sizeof(why)) == -2, "bad name refused");
    TEST_ASSERT(lora_registry_load(&r, "other", b, 0, why, sizeof(why)) == -1, "wrong shape refused");
    TEST_ASSERT(lora_registry_load(&r, "chat", a, LORA_REG_DEFAULT, why, sizeof(why)) == 0,
                "load chat as default");
    TEST_ASSERT(lora_registry_count(&r) == 2, "two adapters");

    const LoRAWeights *sql = lora_registry_acquire(&r, "sql");
    const LoRAWeights *def = lora_registry_acquire(&r, NULL);
    TEST_ASSERT(sql && def && sql != def && sql->id == def->id,
                "one file under two names: two adapters, one content id (their KV is shared)");
    TEST_ASSERT(lora_registry_acquire(&r, "missing") == NULL, "unknown name");

    /* Unload while held: the name goes now, the weights when released. */
    TEST_ASSERT(lora_registry_unload(&r, "sql") == 0, "unload sql");
    TEST_ASSERT(lora_registry_acquire(&r, "sql") == NULL, "gone by name");
    TEST_ASSERT(sql->q && sql->q[1].rank == 1, "held weights still readable");
    lora_registry_release(&r, sql);
    TEST_ASSERT(lora_registry_unload(&r, "sql") == -1, "second unload: not found");

    TEST_ASSERT(lora_registry_unload(&r, "chat") == 0, "unload the default");
    TEST_ASSERT(lora_registry_acquire(&r, NULL) == NULL, "no default after its unload");
    lora_registry_release(&r, def);
    TEST_ASSERT(lora_registry_count(&r) == 0, "empty");

    /* --lora-max: a load past the cap is refused; a pinned (startup)
     * adapter cannot be unloaded and counts against the cap. */
    r.max = 2;
    TEST_ASSERT(lora_registry_load(&r, "boot", a, LORA_REG_DEFAULT | LORA_REG_PINNED, why,
                                   sizeof(why)) == 0, "pinned default");
    TEST_ASSERT(lora_registry_load(&r, "x1", a, 0, why, sizeof(why)) == 0, "second of two");
    TEST_ASSERT(lora_registry_load(&r, "x2", a, 0, why, sizeof(why)) == -5, "third refused at max 2");
    TEST_ASSERT(lora_registry_unload(&r, "boot") == -2, "pinned adapter stays");
    const LoRAWeights *still = lora_registry_acquire(&r, NULL);
    TEST_ASSERT(still != NULL, "the pinned default still serves");
    lora_registry_release(&r, still);
    TEST_ASSERT(lora_registry_unload(&r, "x1") == 0, "unpinned unload");
    TEST_ASSERT(lora_registry_load(&r, "x2", a, 0, why, sizeof(why)) == 0, "room again after an unload");

    /* A swap: the name gets the new weights in one publish; a request
     * holding the old ones keeps them until it lets go; the default and
     * pinned marks stay with the name. */
    const LoRAWeights *old = lora_registry_acquire(&r, "x2");
    TEST_ASSERT(lora_registry_load(&r, "x2", a, LORA_REG_REPLACE, why, sizeof(why)) == 0,
                "swap x2 at max 2 (a swap takes no new place)");
    const LoRAWeights *fresh = lora_registry_acquire(&r, "x2");
    TEST_ASSERT(old && fresh && fresh != old, "a new lookup gets the new adapter");
    TEST_ASSERT(old->q && old->q[1].rank == 1, "the holder's old weights are still readable");
    lora_registry_release(&r, old);
    lora_registry_release(&r, fresh);
    TEST_ASSERT(lora_registry_load(&r, "boot", a, LORA_REG_REPLACE, why, sizeof(why)) == 0,
                "swap the pinned default");
    const LoRAWeights *d2 = lora_registry_acquire(&r, NULL);
    TEST_ASSERT(d2 && d2 != still, "the swapped adapter is still the default");
    lora_registry_release(&r, d2);
    TEST_ASSERT(lora_registry_unload(&r, "boot") == -2, "and still pinned");
    TEST_ASSERT(lora_registry_load(&r, "nope", a, LORA_REG_REPLACE, why, sizeof(why)) == -6,
                "a swap of an adapter that is not loaded is refused");
    TEST_ASSERT(lora_registry_load(&r, "x2", b, LORA_REG_REPLACE, why, sizeof(why)) == -1,
                "a swap to a file that does not fit keeps the old adapter");
    TEST_ASSERT(lora_registry_count(&r) == 2, "still two adapters");

    /* A server whose forward passes apply no adapter refuses every load. */
    lora_registry_refuse(&r, "runs on a GPU");
    TEST_ASSERT(lora_registry_load(&r, "late", a, 0, why, sizeof(why)) == -4 &&
                strcmp(why, "runs on a GPU") == 0, "refused registry: load refused with its reason");
    TEST_ASSERT(lora_registry_count(&r) == 2, "nothing loaded after a refusal");
    lora_registry_fini(&r);
    unlink(a); unlink(b);
}

/* Readers on other threads acquire the adapter, read its weights and
 * release it while the main thread swaps it 30000 times and unloads and
 * reloads it: a reader never sees freed weights (ASan, the debug build),
 * and every lookup finds the name or, between an unload and a reload,
 * nothing. A race test: with the grace period taken out (tables freed at
 * retire) it failed 100 of 100 runs on a c7i (gcc, ASan), against 8 of 10
 * at 3000 swaps; a host with fewer cores than readers may see fewer. */
typedef struct {
    LoraRegistry *r;
    atomic_int   *stop;
    long long     reads, misses, bad;
} SwapReader;

static void *swap_reader(void *p) {
    SwapReader *a = (SwapReader *)p;
    while (!atomic_load(a->stop)) {
        const LoRAWeights *w = lora_registry_acquire(a->r, "hot");
        if (!w) { a->misses++; continue; }
        /* The values are F16 zeros: a freed array reads garbage, or ASan stops. */
        if (!w->q || w->q[1].rank != 1 || w->n_layers != 2 || w->q[1].A[0] != 0.0f) a->bad++;
        a->reads++;
        lora_registry_release(a->r, w);
    }
    return NULL;
}

static void test_swap_under_readers(void) {
    char a[512];
    snprintf(a, sizeof(a), "%s", tn_test_tmp("davros-lora-s-XXXXXX"));
    int fa = mkstemp(a);
    TEST_ASSERT(fa >= 0, "temp file");
    close(fa);
    write_adapter(a, 2, 8, 16);
    LoraRegistry r;
    TEST_ASSERT(lora_registry_init(&r, 8, 8, 8, 16, 2) == 0, "init");
    char why[160];
    TEST_ASSERT(lora_registry_load(&r, "hot", a, 0, why, sizeof(why)) == 0, "load hot");
    atomic_int stop;
    atomic_init(&stop, 0);
    enum { NR = 3, SWAPS = 30000 };
    pthread_t th[NR];
    SwapReader ra[NR];
    for (int i = 0; i < NR; i++) {
        ra[i] = (SwapReader){ &r, &stop, 0, 0, 0 };
        pthread_create(&th[i], NULL, swap_reader, &ra[i]);
    }
    int swaps = 0;
    for (int i = 0; i < SWAPS; i++) {
        swaps += lora_registry_load(&r, "hot", a, LORA_REG_REPLACE, why, sizeof(why)) == 0;
        if (i % 5000 == 4999) {
            (void)lora_registry_unload(&r, "hot");
            (void)lora_registry_load(&r, "hot", a, 0, why, sizeof(why));
        }
    }
    atomic_store(&stop, 1);
    long long reads = 0, bad = 0;
    for (int i = 0; i < NR; i++) {
        pthread_join(th[i], NULL);
        reads += ra[i].reads;
        bad += ra[i].bad;
    }
    printf("    %d swaps, %lld reads\n", swaps, reads);
    TEST_ASSERT_EQ(swaps, (int)SWAPS, "every swap went through");
    TEST_ASSERT(reads > 0 && bad == 0, "readers saw whole adapters only");
    lora_registry_fini(&r);
    unlink(a);
}

int main(void) {
    RUN_TEST(test_registry);
    RUN_TEST(test_swap_under_readers);
    TEST_SUMMARY();
}
