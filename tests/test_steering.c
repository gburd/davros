/*
 * tests/test_steering.c — activation steering (transformer/steering.h,
 * ROADMAP 3.16): loading llama.cpp control-vector GGUFs, the add and
 * project forms, scale 0 and other layers leaving rows untouched, and the
 * files refused at load.
 */
#include "test_harness.h"
#include "transformer/steering.h"
#include "transformer/gen_params.h"
#include "core/lora.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DIM 4
#define LAYERS 3

/* The directory the test writes its control vectors in: a fresh one under
 * $TMPDIR, so the test runs from any working directory (make test, ctest). */
static char g_dir[256];

/* g_dir/name in a static buffer (one path in use at a time per slot). */
static const char *tmp_path(int slot, const char *name) {
    static char paths[3][320];
    snprintf(paths[slot], sizeof(paths[slot]), "%s/%s", g_dir, name);
    return paths[slot];
}

/* A control-vector GGUF: one F32 tensor per (name, values) pair. */
typedef struct { const char *name; float v[DIM]; uint64_t dims; uint32_t type; } Dir;

static void put(FILE *f, const void *p, size_t n) { (void)fwrite(p, 1, n, f); }
static void put_u32(FILE *f, uint32_t v) { put(f, &v, 4); }
static void put_u64(FILE *f, uint64_t v) { put(f, &v, 8); }
static void put_str(FILE *f, const char *s) { put_u64(f, strlen(s)); put(f, s, strlen(s)); }
static void pad(FILE *f) { while (ftell(f) % 32) fputc(0, f); }

static int write_cvec(const char *path, const Dir *d, int n) {
    FILE *f = fopen(path, "wb");
    if (!f) return -1;
    put(f, "GGUF", 4);
    put_u32(f, 3);
    put_u64(f, (uint64_t)n);
    put_u64(f, 1);
    put_str(f, "general.architecture");
    put_u32(f, 8);
    put_str(f, "controlvector");
    for (int i = 0; i < n; i++) {
        put_str(f, d[i].name);
        put_u32(f, 1);
        put_u64(f, d[i].dims ? d[i].dims : DIM);
        put_u32(f, d[i].type);
        put_u64(f, (uint64_t)i * 32);   /* each tensor's 16 bytes padded to 32 */
    }
    pad(f);
    for (int i = 0; i < n; i++) {
        put(f, d[i].v, sizeof(d[i].v));
        pad(f);
    }
    return fclose(f);
}

static void test_add_and_project(void) {
    /* direction.1 and direction.2: after layers 1 and 2 (0-based); two
     * tensors for layer 2 add up. */
    Dir d[3] = { { "direction.1", { 1, 0, 0, 0 }, 0, 0 }, { "direction.2", { 0, 2, 0, 0 }, 0, 0 },
                 { "direction.2", { 0, 1, 0, 0 }, 0, 0 } };
    TEST_ASSERT_EQ(write_cvec(tmp_path(0, "cvec_a.gguf"), d, 3), 0, "write the control vector");
    SteerVec v;
    TEST_ASSERT_EQ(steer_vec_load(&v, tmp_path(0, "cvec_a.gguf"), LAYERS, DIM), TN_OK, "load it");
    TEST_ASSERT(strcmp(v.name, "cvec_a") == 0, "named after the file");
    TEST_ASSERT(!v.has[0] && v.has[1] && v.has[2], "rows after layers 1 and 2 only");
    TEST_ASSERT_FLOAT_EQ(v.v[2 * DIM + 1], 3.0f, 1e-6f, "two directions for one layer add up");

    float y[2 * DIM] = { 1, 2, 3, 4, -1, -2, -3, -4 };
    float y0[2 * DIM];
    memcpy(y0, y, sizeof(y));
    SteerUse u = { &v, 0.5f, STEER_ADD, 0, LAYERS - 1 };
    steer_apply(&u, 0, y, 2);
    TEST_ASSERT(memcmp(y, y0, sizeof(y)) == 0, "a layer without a direction leaves the rows bit for bit");
    steer_apply(&u, 1, y, 2);
    TEST_ASSERT_FLOAT_EQ(y[0], 1.5f, 1e-6f, "add: y += scale * d (row 0)");
    TEST_ASSERT_FLOAT_EQ(y[DIM], -0.5f, 1e-6f, "add: y += scale * d (row 1)");

    memcpy(y, y0, sizeof(y));
    u.mode = STEER_PROJECT;
    u.scale = 1.0f;
    steer_apply(&u, 2, y, 2);   /* d = (0, 3, 0, 0): removes y's second component */
    TEST_ASSERT_FLOAT_EQ(y[1], 0.0f, 1e-6f, "project at scale 1 removes the component along d");
    TEST_ASSERT_FLOAT_EQ(y[0], 1.0f, 1e-6f, "and leaves the others");

    memcpy(y, y0, sizeof(y));
    u.scale = 0.0f;
    steer_apply(&u, 2, y, 2);
    TEST_ASSERT(memcmp(y, y0, sizeof(y)) == 0, "scale 0 leaves the rows bit for bit");
    u.scale = 1.0f;
    u.l0 = u.l1 = 1;
    steer_apply(&u, 2, y, 2);
    TEST_ASSERT(memcmp(y, y0, sizeof(y)) == 0, "a layer outside the range leaves the rows");
    TEST_ASSERT(steer_use_key(&u) != 0, "a steering has a cache key");
    u.scale = 0.0f;
    TEST_ASSERT_EQ(steer_use_key(&u), 0ULL, "scale 0 has none (shares the unsteered cache)");
    /* The KV caches' key keeps adapter, salt and steering in their own
     * fields: none can cancel another (they were XORed into one word). */
    GenerationParams gp;
    gen_params_default(&gp);
    LoRAWeights lw;
    memset(&lw, 0, sizeof(lw));
    lw.id = 5;
    u.scale = 1.0f;
    gp.lora = &lw; gp.cache_salt = 7; gp.steer = u;
    KvKey k = gen_params_kv_key(&gp);
    TEST_ASSERT(k.lora == 5 && k.salt == 7 && k.steer == steer_use_key(&u), "kv key: adapter, salt, steering");
    gp.cache_salt = 7 ^ steer_use_key(&u); gp.steer.v = NULL;
    TEST_ASSERT(!kv_key_equal(gen_params_kv_key(&gp), k), "a salt equal to salt ^ steering is another key");
    steer_vec_free(&v);
}

static void test_set(void) {
    Dir a[1] = { { "direction.1", { 1, 0, 0, 0 }, 0, 0 } };
    Dir b[1] = { { "direction.1", { 0, 1, 0, 0 }, 0, 0 } };
    TEST_ASSERT_EQ(write_cvec(tmp_path(0, "cvec_s.gguf"), a, 1), 0, "write a");
    TEST_ASSERT_EQ(write_cvec(tmp_path(1, "cvec_t.gguf"), b, 1), 0, "write b");
    const char *paths[3] = { tmp_path(0, "cvec_s.gguf"), tmp_path(1, "cvec_t.gguf"), tmp_path(0, "cvec_s.gguf") };
    const float scales[3] = { 2.0f, -1.0f, 1.0f };
    SteerSet set;
    TEST_ASSERT_EQ(steer_set_load(&set, paths, scales, 3, LAYERS, DIM, 0, -1), TN_OK, "load three");
    TEST_ASSERT(steer_set_find(&set, "cvec_s") && steer_set_find(&set, "cvec_s#02") &&
                steer_set_find(&set, "cvec_t"), "names are unique");
    TEST_ASSERT_FLOAT_EQ(set.sum.v[DIM + 0], 3.0f, 1e-6f, "the default is the scaled sum");
    TEST_ASSERT_FLOAT_EQ(set.sum.v[DIM + 1], -1.0f, 1e-6f, "with negative scales");
    SteerUse u = steer_set_default(&set);
    TEST_ASSERT(u.v == &set.sum && u.scale == 1.0f && u.l1 == LAYERS - 1, "default use");
    steer_set_free(&set);
}

static void test_refused(void) {
    struct { Dir d; const char *what; } bad[] = {
        { { "direction.0", { 0 }, 0, 0 }, "layer index 0" },
        { { "direction.4", { 0 }, 0, 0 }, "a layer past the model" },
        { { "other.1", { 0 }, 0, 0 }, "a tensor that is not direction.N" },
        { { "direction.1", { 0 }, 3, 0 }, "the wrong width" },
        { { "direction.1", { 0 }, 0, 1 }, "an F16 tensor" },
    };
    for (size_t i = 0; i < sizeof(bad) / sizeof(bad[0]); i++) {
        TEST_ASSERT_EQ(write_cvec(tmp_path(2, "cvec_bad.gguf"), &bad[i].d, 1), 0, "write");
        SteerVec v;
        TEST_ASSERT(steer_vec_load(&v, tmp_path(2, "cvec_bad.gguf"), LAYERS, DIM) != TN_OK, bad[i].what);
    }
    SteerVec v;
    TEST_ASSERT(steer_vec_load(&v, tmp_path(2, "no_such_cvec.gguf"), LAYERS, DIM) != TN_OK, "a missing file");
}

int main(void) {
    printf("=== activation steering ===\n");
    const char *tmp = getenv("TMPDIR");
    snprintf(g_dir, sizeof(g_dir), "%s/davros_steering_XXXXXX", tmp && *tmp ? tmp : "/tmp");
    if (!mkdtemp(g_dir)) {
        printf("  FAIL: mkdtemp %s\n", g_dir);
        return 1;
    }
    RUN_TEST(test_add_and_project);
    RUN_TEST(test_set);
    RUN_TEST(test_refused);
    TEST_SUMMARY();
}
