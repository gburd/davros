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
#include "math/rope.h"
#include "ov/ov_graph.h"
#include <math.h>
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

/* What a model of supported_implies_built() has beside a Llama layer:
 * Q, K, V and O biases (Qwen2), Qwen3's per-head QK-norm, YaRN RoPE. */
enum { WITH_BIAS = 1, WITH_QK_NORM = 2, WITH_YARN = 4 };
static int g_with;     /* the next model's WITH_ flags */
static int g_nodes;    /* the last graph's node count */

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
    float bias[DIM] = { 0 }, *bq = bias, *bk = bias, *bv = bias, *bo = bias;
    float *qn = norm, *kn = norm;
    if (g_with & WITH_BIAS) { w.bq = &bq; w.bk = &bk; w.bv = &bv; w.bo = &bo; }
    if (g_with & WITH_QK_NORM) { w.q35_attn_q_norm = &qn; w.q35_attn_k_norm = &kn; }
    if (g_with & WITH_YARN) {
        cfg.rope_theta = 1000000.0f;
        cfg.rope_freq_scale = 0.25f;
        cfg.rope_yarn_ext_factor = 1.0f;
        cfg.rope_yarn_beta_fast = 32.0f;
        cfg.rope_yarn_beta_slow = 1.0f;
        cfg.rope_orig_ctx_len = 32768;
    }

    const char *why = ov_graph_supported(&cfg, &w, NULL);
    *supported = why == NULL;
    static OvIr ir;
    memset(&ir, 0, sizeof(ir));
    char err[160] = "";
    const int rc = ov_graph_build(&ir, &cfg, &w, 4, 0, gguf_dequant, err, sizeof(err));
    g_nodes = ir.n_nodes;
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

/* Row 5-49: Qwen2's biases, Qwen3's QK-norm and YaRN RoPE are in the
 * graph. Each is accepted and builds, and adds exactly its ops to the
 * plain model's graph: per bias an Add and its Const (4 biases); per
 * QK-norm (Q and K) a reshape to one row per head (Const, Reshape), the
 * RMSNorm (Multiply, Const, ReduceMean, Const, Add, Sqrt, Divide, Const,
 * Multiply) and the reshape back. YaRN changes only the host's RoPE tables,
 * so its graph equals the plain one; the tables are math/rope.c's:
 * ov_graph_rope() against apply_rope_ex() on one head. */
static void test_qwen_features(void) {
    int supported = 0, plain;
    g_with = 0;
    TEST_ASSERT(supported_implies_built(WEIGHT_TYPE_Q8_0, GGUF_TYPE_Q8_0, &supported) && supported,
                "plain: builds");
    plain = g_nodes;
    const int with[3] = { WITH_BIAS, WITH_QK_NORM, WITH_YARN }, adds[3] = { 4 * 2, 2 * 13, 0 };
    const char *name[3] = { "biases", "QK-norm", "YaRN" };
    for (int i = 0; i < 3; i++) {
        char msg[96];
        g_with = with[i];
        supported = 0;
        snprintf(msg, sizeof(msg), "%s: accepted and built", name[i]);
        TEST_ASSERT(supported_implies_built(WEIGHT_TYPE_Q8_0, GGUF_TYPE_Q8_0, &supported) &&
                    supported, msg);
        snprintf(msg, sizeof(msg), "%s: the graph has the plain one's nodes plus %d", name[i],
                 adds[i]);
        TEST_ASSERT(g_nodes == plain + adds[i], msg);
    }
    g_with = 0;
    /* YaRN's tables against the CPU's rotation of one row of one head. */
    Config cfg;
    memset(&cfg, 0, sizeof(cfg));
    cfg.dim = DIM; cfg.n_heads = HEADS; cfg.n_kv_heads = KV_HEADS;
    cfg.rope_layout = ROPE_LAYOUT_NEOX; cfg.rope_theta = 1000000.0f;
    cfg.rope_freq_scale = 0.25f; cfg.rope_yarn_ext_factor = 1.0f; cfg.rope_yarn_attn_factor = 0.9f;
    cfg.rope_yarn_beta_fast = 32.0f; cfg.rope_yarn_beta_slow = 1.0f; cfg.rope_orig_ctx_len = 32768;
    enum { HD = DIM / HEADS };
    float freq[HD / 2], corr[2], cq[HEADS * HD], sq[HEADS * HD];
    float ck[KV_HEADS * HD], sk[KV_HEADS * HD];
    float q[HEADS * HD], k[KV_HEADS * HD], x[HD];
    rope_precompute_freqs(freq, HD, cfg.rope_theta);
    rope_yarn_corr(corr, HD, cfg.rope_theta, cfg.rope_orig_ctx_len, 32.0f, 1.0f);
    int same = 1;
    for (int pos = 0; pos < 100000; pos += 4999) {
        for (int i = 0; i < HD; i++) x[i] = 0.25f + 0.01f * (float)i;
        for (int h = 0; h < HEADS; h++) memcpy(q + h * HD, x, sizeof(x));
        for (int h = 0; h < KV_HEADS; h++) memcpy(k + h * HD, x, sizeof(x));
        apply_rope_ex(q, k, freq, HD, pos, HEADS, KV_HEADS, cfg.rope_freq_scale,
                      cfg.rope_yarn_ext_factor, cfg.rope_yarn_attn_factor, corr, ROPE_LAYOUT_NEOX);
        ov_graph_rope(&cfg, freq, 1, pos, 1, cq, sq, ck, sk);
        /* The graph's rope(): x * cos + (x R) * sin, NEOX's R as rope_rot() makes it. */
        for (int i = 0; i < HD && same; i++) {
            float xr = i < HD / 2 ? -x[i + HD / 2] : x[i - HD / 2];
            float y = x[i] * cq[i] + xr * sq[i];
            same = fabsf(y - q[i]) <= 1e-6f * (1.0f + fabsf(q[i]));
        }
    }
    TEST_ASSERT(same, "YaRN: the graph's RoPE tables rotate as math/rope.c does");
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
    RUN_TEST(test_qwen_features);
    RUN_TEST(test_cache_cap);
    TEST_SUMMARY();
}
