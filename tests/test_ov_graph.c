/* test_ov_graph: the OpenVINO module's graph builder (src/ov/ov_graph.c) on a
 * synthetic one-layer model, with no OpenVINO runtime. ov_graph_supported()
 * and ov_graph_build() must agree: whenever the first accepts a model, the
 * second reads every projection. Each type the graph converts through the
 * host's dequantizer gets its own model (every projection of that type), and
 * so do the types it rejects. */
#include "test_harness.h"
#include "core/gguf_quant.h"
#include "core/gguf_reader.h"
#include "core/weights.h"
#include "ov/ov_cache.h"
#include "ov/ov_graph.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

enum { DIM = 256, HIDDEN = 512, HEADS = 4, KV_HEADS = 2 };

/* One projection of N rows of K weights of GGUF type q, zeroed: zero
 * blocks decode to zeros in every type, which is all the builder needs. */
static void *zero_projection(int q, int N, int K) {
    const size_t rb = gguf_row_bytes((GGUFType)q, (size_t)K);
    return calloc((size_t)N, rb ? rb : 4 * (size_t)K);
}

/* Builds the model whose seven projections are all loader type t (GGUF
 * type q) and returns 1 when supported and build agree; *supported says
 * whether ov_graph_supported() accepted it. */
static int supported_implies_built(int t, int q, int *supported) {
    Config cfg;
    TransformerWeights w;
    memset(&cfg, 0, sizeof(cfg));
    memset(&w, 0, sizeof(w));
    cfg.dim = DIM;
    cfg.hidden_dim = HIDDEN;
    cfg.n_layers = 1;
    cfg.n_heads = HEADS;
    cfg.n_kv_heads = KV_HEADS;
    cfg.rope_freq_scale = 1.0f;
    cfg.rope_yarn_attn_factor = 1.0f;
    const int hd = DIM / HEADS, kvd = KV_HEADS * hd;
    float norm[DIM];
    for (int i = 0; i < DIM; i++) norm[i] = 1.0f;
    float *att = norm, *ffn = norm;
    int types[7] = { t, t, t, t, t, t, t };
    tn_i8 *p[7] = {
        zero_projection(q, DIM, DIM), zero_projection(q, kvd, DIM), zero_projection(q, kvd, DIM),
        zero_projection(q, DIM, DIM), zero_projection(q, HIDDEN, DIM),
        zero_projection(q, DIM, HIDDEN), zero_projection(q, HIDDEN, DIM),
    };
    w.wq = &p[0]; w.wk = &p[1]; w.wv = &p[2]; w.wo = &p[3];
    w.w1 = &p[4]; w.w2 = &p[5]; w.w3 = &p[6];
    w.wq_type = &types[0]; w.wk_type = &types[1]; w.wv_type = &types[2];
    w.wo_type = &types[3]; w.w1_type = &types[4]; w.w2_type = &types[5];
    w.w3_type = &types[6];
    w.rms_att_weight = &att;
    w.rms_ffn_weight = &ffn;

    const char *why = ov_graph_supported(&cfg, &w, NULL);
    *supported = why == NULL;
    static OvIr ir;
    memset(&ir, 0, sizeof(ir));
    char err[160] = "";
    const int rc = ov_graph_build(&ir, &cfg, &w, 4, 0, gguf_dequant, err, sizeof(err));
    ovir_free(&ir);
    for (int i = 0; i < 7; i++) free(p[i]);
    if (why) return rc != 0;   /* refused up front: the build refuses too */
    if (rc != 0) printf("  type %d accepted, then the build failed: %s\n", t, err);
    return rc == 0;
}

/* Every projection type the graph converts through the host's dequantizer
 * (review w8-cpuk-4 F1: the IQ types were accepted, then failed to build). */
static void test_converted_types_build(void) {
    static const int types[][2] = {
        { WEIGHT_TYPE_Q8_0, GGUF_TYPE_Q8_0 },   { WEIGHT_TYPE_F16, GGUF_TYPE_F16 },
        { WEIGHT_TYPE_Q4K, GGUF_TYPE_Q4_K },    { WEIGHT_TYPE_Q6K, GGUF_TYPE_Q6_K },
        { WEIGHT_TYPE_Q5K, GGUF_TYPE_Q5_K },    { WEIGHT_TYPE_Q2K, GGUF_TYPE_Q2_K },
        { WEIGHT_TYPE_IQ4XS, GGUF_TYPE_IQ4_XS }, { WEIGHT_TYPE_IQ4NL, GGUF_TYPE_IQ4_NL },
        { WEIGHT_TYPE_IQ2XS, GGUF_TYPE_IQ2_XS }, { WEIGHT_TYPE_IQ2S, GGUF_TYPE_IQ2_S },
        { WEIGHT_TYPE_IQ3XXS, GGUF_TYPE_IQ3_XXS }, { WEIGHT_TYPE_IQ3S, GGUF_TYPE_IQ3_S },
        { WEIGHT_TYPE_IQ1M, GGUF_TYPE_IQ1_M }, { WEIGHT_TYPE_IQ2XXS, GGUF_TYPE_IQ2_XXS },
        { WEIGHT_TYPE_IQ1S, GGUF_TYPE_IQ1_S },
    };
    for (size_t i = 0; i < sizeof(types) / sizeof(types[0]); i++) {
        int supported = 0;
        TEST_ASSERT(supported_implies_built(types[i][0], types[i][1], &supported),
                    "supported => the graph builds");
        TEST_ASSERT(supported, "the type is one the graph converts");
    }
}

/* A type the graph cannot read is refused by ov_graph_supported(). */
static void test_unread_types_refused(void) {
    int supported = 1;
    TEST_ASSERT(supported_implies_built(WEIGHT_TYPE_TRELLIS, GGUF_TYPE_F32, &supported),
                "trellis: supported and build agree");
    TEST_ASSERT(!supported, "trellis projections are refused");
    supported = 1;
    TEST_ASSERT(supported_implies_built(WEIGHT_TYPE_Q2_0, GGUF_TYPE_F32, &supported),
                "Q2_0: supported and build agree");
    TEST_ASSERT(!supported, "Q2_0 projections are refused");
}

/* A file of `bytes` zeros at dir/name. */
static void put_file(const char *dir, const char *name, size_t bytes) {
    char path[600];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "wb");
    for (size_t i = 0; f && i < bytes; i++) fputc(0, f);
    if (f) fclose(f);
}

static int file_there(const char *dir, const char *name) {
    char path[600];
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    FILE *f = fopen(path, "rb");
    if (f) fclose(f);
    return f != NULL;
}

/* The graph cache's cap (row 5-50): ov_cache_evict() removes the least
 * recently used .ovblob files first, down to the cap; a kept file stays
 * even when it is the oldest; a file not named as a graph stays. Three
 * graphs of 100 bytes, used a, b, c in that order (1.1 s apart: some file
 * systems keep whole seconds), then a used again. */
static void test_cache_cap(void) {
    const char *dir = tn_test_tmp("ov_cache_test");
    (void)tn_test_rmtree(dir);
    (void)xtc_fs_mkdir(dir);
    const char *a = "000000000000000a-000000000000000a.ovblob";
    const char *b = "000000000000000b-000000000000000b.ovblob";
    const char *c = "000000000000000c-000000000000000c.ovblob";
    char path[600];
    put_file(dir, "notes.txt", 1000);
    put_file(dir, a, 100);
    (void)xtc_thrd_sleep_ns(1100000000LL);
    put_file(dir, b, 100);
    (void)xtc_thrd_sleep_ns(1100000000LL);
    put_file(dir, c, 100);
    (void)xtc_thrd_sleep_ns(1100000000LL);
    snprintf(path, sizeof(path), "%s/%s", dir, a);
    ov_cache_touch(path);
    TEST_ASSERT(ov_cache_blob_name(a) && !ov_cache_blob_name("notes.txt") &&
                !ov_cache_blob_name("000000000000000a-000000000000000a.ovblob.12.tmp"),
                "only the module's graph files are cache files");
    TEST_ASSERT(ov_cache_evict(dir, 300, NULL, 0) == 300 && file_there(dir, b),
                "under the cap nothing goes");
    TEST_ASSERT(ov_cache_evict(dir, 200, NULL, 0) == 200 && !file_there(dir, b) &&
                file_there(dir, a) && file_there(dir, c),
                "the least recently used graph goes first");
    const char *keep[] = { c };
    TEST_ASSERT(ov_cache_evict(dir, 50, keep, 1) == 100 && file_there(dir, c) &&
                !file_there(dir, a),
                "a graph in use stays though it is the least recently used, and past the cap");
    TEST_ASSERT(file_there(dir, "notes.txt"), "a file that is not a graph stays");
    (void)tn_test_rmtree(dir);
}

int main(void) {
    RUN_TEST(test_converted_types_build);
    RUN_TEST(test_unread_types_refused);
    RUN_TEST(test_cache_cap);
    TEST_SUMMARY();
}
