/**
 * test_lora_registry.c — engine/lora_registry (multi-LoRA serving, 2026-11-21):
 * named adapters, the default, refused names and shapes, and an unload while
 * a request holds the adapter (the weights stay until it lets go).
 */
#include "engine/lora_registry.h"
#include "test_harness.h"

#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

/* A rank-1 adapter with only the Q target, every value 0 (F16 zero). */
static void write_adapter(const char *path, int n_layers, int dim, int hidden) {
    FILE *f = fopen(path, "wb");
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
    const char *tmp = getenv("TMPDIR");
    char a[512], b[512];
    snprintf(a, sizeof(a), "%s/davros-lora-a-XXXXXX", tmp && tmp[0] ? tmp : "/tmp");
    snprintf(b, sizeof(b), "%s/davros-lora-b-XXXXXX", tmp && tmp[0] ? tmp : "/tmp");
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

    /* A server whose forward passes apply no adapter refuses every load. */
    lora_registry_refuse(&r, "runs on a GPU");
    TEST_ASSERT(lora_registry_load(&r, "late", a, 0, why, sizeof(why)) == -4 &&
                strcmp(why, "runs on a GPU") == 0, "refused registry: load refused with its reason");
    TEST_ASSERT(lora_registry_count(&r) == 2, "nothing loaded after a refusal");
    lora_registry_fini(&r);
    unlink(a); unlink(b);
}

int main(void) {
    RUN_TEST(test_registry);
    TEST_SUMMARY();
}
