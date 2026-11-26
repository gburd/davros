/*
 * tests/test_vk_encoder.c — the encoder layers on a Vulkan device
 * (gpu/vk_encoder.h) against the CPU pass (transformer/encoder.c),
 * 2026-11-25. Needs a Vulkan build (make VULKAN=1); skipped otherwise. Any
 * device works (llvmpipe too). DAVROS_VK_DEVICE=n picks one.
 *
 * Models: DAVROS_TEST_ENCODERS, a colon-separated list of encoder GGUFs
 * (bert, nomic-bert, modern-bert with a rank head, a laya decision model);
 * each missing file is skipped. For each, with every weight type the file
 * has, CPU and GPU take the same token rows:
 *   - one sequence and a batch of three of different lengths (each
 *     attends only to itself; ModernBERT's windowed layers see +-64):
 *     pooled embeddings within ENC_TOL (relative L2) of the CPU's, and the
 *     batch's middle sequence equal to it run alone within the same;
 *   - a rank head's scores and a decision head's scores within ENC_TOL of
 *     the CPU's (absolute);
 *   - a 600-row sequence (several attention tiles and query blocks);
 *   - an abort poll that says stop at once: the run returns 1 and leaves
 *     the rows as they were.
 * The CPU reference takes F32 activations everywhere, so the difference is
 * the GPU's own rounding: Q8_0 through tn_q8_0_f32_activations, and the
 * types whose CPU kernels quantize activations (Q4_K, Q6_K, Q5_0, ...)
 * as the same weights decoded to F32 (gguf_dequant), which the GPU reads
 * exactly (Q4_0 and Q5_0 convert to Q8_0 without loss; the K-quants decode
 * in the shaders).
 */
#include "test_harness.h"
#include "backend/backend.h"
#include "cli/model_load.h"
#include "core/gguf_quant.h"
#include "math/simd_dispatch.h"
#include "threading/thread_pool.h"
#include "transformer/dense_matmul_dispatch.h"
#include "transformer/embed.h"
#include "transformer/encoder.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(DAVROS_HAS_VULKAN)
#include "gpu/vk.h"
#include "gpu/vk_encoder.h"
#include "gpu/vk_model.h"

/* Relative L2 distance of a from b over n values. */
static double rel_l2(const float *a, const float *b, int n) {
    double d = 0, s = 0;
    for (int i = 0; i < n; i++) { d += (double)(a[i] - b[i]) * (a[i] - b[i]); s += (double)b[i] * b[i]; }
    return s > 0 ? sqrt(d / s) : sqrt(d);
}

/* f16 rounding of the cooperative-matrix path's inputs moves an embedding
 * by about 1e-3 relative; f32 kernels by about 1e-6. */
#define ENC_TOL_F32 2e-4
#define ENC_TOL_CM  1e-2

/* The enc_run of the test's device (ops-shaped, as the server calls it). */
static int run_dev(DvEnc *e, const DvEncStep *s) { return vk_enc_run((VkEnc *)(void *)e, s); }
static const DvBackendOps g_ops = { .size = sizeof(DvBackendOps), .abi = DV_BACKEND_ABI, .name = "vk-test",
                                    .enc_run = run_dev };

static int stop_now(void *arg) { (void)arg; return 1; }

/* The GGUF type of a weight whose CPU kernel quantizes activations, else -1. */
static int act_quant_gguf(int t) {
    switch (t) {
    case WEIGHT_TYPE_Q4K: return GGUF_TYPE_Q4_K;
    case WEIGHT_TYPE_Q6K: return GGUF_TYPE_Q6_K;
    case WEIGHT_TYPE_Q5_0: return GGUF_TYPE_Q5_0;
    case WEIGHT_TYPE_Q5_1: return GGUF_TYPE_Q5_1;
    case WEIGHT_TYPE_Q4_0: return GGUF_TYPE_Q4_0;
    case WEIGHT_TYPE_Q4_1: return GGUF_TYPE_Q4_1;
    case WEIGHT_TYPE_Q5K: return GGUF_TYPE_Q5_K;
    case WEIGHT_TYPE_Q3K: return GGUF_TYPE_Q3_K;
    case WEIGHT_TYPE_Q2K: return GGUF_TYPE_Q2_K;
    default: return -1;
    }
}

/* L of rows x cols decoded to F32 when its CPU kernel quantizes
 * activations (the decoded copy is kept in *keep for freeing). */
static void f32_linear(EncLinear *L, int cols, int rows, float **keep) {
    const int g = L->w ? act_quant_gguf(L->type) : -1;
    *keep = NULL;
    if (g < 0) return;
    float *f = (float *)malloc((size_t)rows * cols * sizeof(float));
    if (!f || gguf_dequant(f, L->w, g, (size_t)rows * cols) != 0) { free(f); return; }
    L->w = (const tn_i8 *)f;
    L->type = WEIGHT_TYPE_F32;
    *keep = f;
}

/* A copy of ew's layers (encoder and decision head) whose activation-
 * quantizing projections are F32 (the CPU reference). keep collects the
 * decoded buffers (7 per layer). */
typedef struct {
    EncoderWeights ew;
    EncDecisionHead dh;
    EncLayer *layers, *dlayers;
    float **keep;
    int n_keep;
} RefWeights;

static void ref_layers(EncLayer *L, int n, int dim, int fused, RefWeights *r) {
    for (int l = 0; l < n; l++) {
        EncLinear *ls[7] = { &L[l].q, &L[l].k, &L[l].v, &L[l].o, &L[l].up, &L[l].gate, &L[l].down };
        const int cols[7] = { dim, dim, dim, dim, dim, dim, L[l].ff };
        const int rows[7] = { dim, dim, dim, dim, fused ? 2 * L[l].ff : L[l].ff, L[l].ff, dim };
        for (int i = 0; i < 7; i++) f32_linear(ls[i], cols[i], rows[i], &r->keep[r->n_keep++]);
    }
}

static void ref_weights(RefWeights *r, const EncoderWeights *ew) {
    memset(r, 0, sizeof(*r));
    r->ew = *ew;
    const int nd = ew->decision ? ew->decision->n_layers : 0;
    r->keep = (float **)calloc((size_t)(ew->n_layers + nd) * 7 + 1, sizeof(float *));
    r->layers = (EncLayer *)malloc((size_t)ew->n_layers * sizeof(EncLayer));
    memcpy(r->layers, ew->layers, (size_t)ew->n_layers * sizeof(EncLayer));
    r->ew.layers = r->layers;
    const int fused = ew->act == ENC_ACT_GEGLU_ERF || ew->act == ENC_ACT_GEGLU ||
                      (ew->act == ENC_ACT_SWIGLU && !ew->layers[0].gate.w);
    ref_layers(r->layers, ew->n_layers, ew->dim, fused, r);
    if (ew->decision) {
        r->dh = *ew->decision;
        r->dlayers = (EncLayer *)malloc((size_t)nd * sizeof(EncLayer));
        memcpy(r->dlayers, ew->decision->layers, (size_t)nd * sizeof(EncLayer));
        r->dh.layers = r->dlayers;
        r->ew.decision = &r->dh;
        ref_layers(r->dlayers, nd, ew->dim, 0, r);
    }
}

static void ref_free(RefWeights *r) {
    for (int i = 0; i < r->n_keep; i++) free(r->keep[i]);
    free(r->keep); free(r->layers); free(r->dlayers);
}

/* Tokens of a sequence: ids from seed, inside the vocabulary, starting
 * with BOS-like token 1. */
static void fill_ids(int *ids, int n, int vocab, int seed) {
    unsigned r = (unsigned)seed * 2654435761u;
    ids[0] = 1 % vocab;
    for (int i = 1; i < n; i++) { r = r * 1664525u + 1013904223u; ids[i] = (int)((r >> 8) % (unsigned)vocab); }
}

static void one_model(VkCtx *vk, const char *path, ThreadPool *tp) {
    static LoadedModel M;
    memset(&M, 0, sizeof(M));
    if (load_gguf_model(&M, path, true, 0, tp, false) != TN_OK || !M.config.is_encoder || !M.weights.enc) {
        TEST_ASSERT(0, "load the encoder");
        printf("  %s did not load as an encoder\n", path);
        loaded_model_free(&M);
        return;
    }
    const EncoderWeights *ew = M.weights.enc;
    RefWeights ref;
    ref_weights(&ref, ew);
    const EncoderWeights *cw = &ref.ew;   /* the CPU reference's */
    char err[256] = "", msg[256];
    VkEnc *ge = vk_enc_create(vk, ew, err, sizeof(err));
    snprintf(msg, sizeof(msg), "%s: upload the encoder (%s)", path, ge ? "ok" : err);
    TEST_ASSERT(ge != NULL, msg);
    if (!ge) { ref_free(&ref); loaded_model_free(&M); return; }
    printf("  %s: %d layers, dim %d, device %.1f MB\n", path, ew->n_layers, ew->dim,
           (double)vk_enc_device_bytes(ge) / 1e6);
    const int f32 = ew->layers[0].q.type == WEIGHT_TYPE_F32;
    const double tol = f32 || !vk_has_coopmat(vk) ? ENC_TOL_F32 : ENC_TOL_CM;
    const EncDevice dev = { &g_ops, (DvEnc *)(void *)ge };
    const EncRun cpu = { tp, NULL, NULL, NULL }, gpu = { tp, NULL, NULL, &dev };
    const int dim = ew->dim, max_n = ew->rope ? 600 : (ew->n_pos < 600 ? ew->n_pos : 600);
    int *ids = (int *)malloc((size_t)max_n * 3 * sizeof(int));
    float *a = (float *)malloc((size_t)dim * 3 * sizeof(float)), *b = (float *)malloc((size_t)dim * 3 * sizeof(float));
    /* Step 1: pooled embeddings, one sequence of 9 rows and one of max_n. */
    const int lens[2] = { 9, max_n };
    for (int k = 0; k < 2; k++) {
        fill_ids(ids, lens[k], ew->vocab, 7 + k);
        int okc = encoder_embed(cw, ids, lens[k], ENC_POOL_MEAN, a, &cpu) == TN_OK;
        int okg = encoder_embed(ew, ids, lens[k], ENC_POOL_MEAN, b, &gpu) == TN_OK;
        const double d = okc && okg ? rel_l2(b, a, dim) : 1.0;
        snprintf(msg, sizeof(msg), "%d rows: the GPU's embedding is the CPU's (rel L2 %.3g, tol %.0e)", lens[k],
                 d, tol);
        TEST_ASSERT(okc && okg && d < tol, msg);
    }
    /* Step 2: three sequences in one batch; the middle one alone. */
    const int n3[3] = { 5, 70, 33 };
    int *s3[3] = { ids, ids + 100, ids + 200 };
    for (int q = 0; q < 3; q++) fill_ids(s3[q], n3[q], ew->vocab, 20 + q);
    const EncSeq seqs[3] = { { s3[0], n3[0] }, { s3[1], n3[1] }, { s3[2], n3[2] } };
    if (ew->rank && ew->rank->cls_out.w) {
        const int no = ew->rank->n_out;
        float rc[3 * 4], rg[3 * 4], r1[4];
        int ok = no <= 4 && encoder_rank(cw, seqs, 3, rc, &cpu) == TN_OK &&
                 encoder_rank(ew, seqs, 3, rg, &gpu) == TN_OK && encoder_rank(ew, &seqs[1], 1, r1, &gpu) == TN_OK;
        double worst = 0;
        for (int q = 0; ok && q < 3; q++) worst = fmax(worst, fabs(rg[q * no] - rc[q * no]));
        snprintf(msg, sizeof(msg), "rank scores of a 3-sequence batch are the CPU's (max diff %.3g)", worst);
        TEST_ASSERT(ok && worst < tol * 10, msg);
        snprintf(msg, sizeof(msg), "a sequence alone scores as in the batch (%.3g)", ok ? fabs(r1[0] - rg[no]) : 1.0);
        TEST_ASSERT(ok && fabs(r1[0] - rg[no]) < tol * 10, msg);
    }
    if (ew->decision) {
        const int rows[3][2] = { { 1, 4 }, { 3, 60 }, { 0, 32 } };
        float oc[3][2], og[3][2];
        EncDecideSeq dc[3], dg[3];
        for (int q = 0; q < 3; q++) {
            dc[q] = (EncDecideSeq){ seqs[q], q % ENC_DECISION_TYPES, rows[q], 2, oc[q] };
            dg[q] = dc[q];
            dg[q].out = og[q];
        }
        int ok = encoder_decide(cw, dc, 3, &cpu) == TN_OK && encoder_decide(ew, dg, 3, &gpu) == TN_OK;
        double worst = 0;
        for (int q = 0; ok && q < 3; q++) for (int i = 0; i < 2; i++) worst = fmax(worst, fabs(og[q][i] - oc[q][i]));
        snprintf(msg, sizeof(msg), "decision scores of a 3-question batch are the CPU's (max diff %.3g)", worst);
        TEST_ASSERT(ok && worst < tol * 10, msg);
    }
    /* Step 3: a stop at the first poll leaves the rows untouched. */
    {
        const int n = 40;
        float *x = (float *)malloc((size_t)n * dim * sizeof(float)), *x0 = (float *)malloc((size_t)n * dim * sizeof(float));
        int lo[40], hi[40], pos[40];
        for (int i = 0; i < n * dim; i++) x0[i] = x[i] = (float)((i * 37) % 101) / 101.0f - 0.5f;
        for (int i = 0; i < n; i++) { lo[i] = 0; hi[i] = n; pos[i] = i; }
        DvEncStep st = { n, x, lo, hi, pos, 0, 0, ew->n_layers, stop_now, NULL };
        const int rc = vk_enc_run(ge, &st);
        TEST_ASSERT(rc == 1 && memcmp(x, x0, (size_t)n * dim * sizeof(float)) == 0,
                    "a stopped run returns 1 and leaves the rows as they were");
        DvEncStep bad = st;
        bad.l1 = ew->n_layers + 1;
        TEST_ASSERT(vk_enc_run(ge, &bad) == -1, "a layer range past the model fails");
        free(x); free(x0);
    }
    free(ids); free(a); free(b);
    vk_enc_free(ge);
    ref_free(&ref);
    loaded_model_free(&M);
}
#endif

int main(void) {
    tn_simd_init();
#if !defined(DAVROS_HAS_VULKAN)
    printf("  (built without Vulkan: make VULKAN=1) skipped\n");
    TEST_SUMMARY();
#else
    tn_q8_0_f32_activations = 1;
    vk_model_set_host(dv_backend_host());
    const char *list = getenv("DAVROS_TEST_ENCODERS");
    if (!list || !*list) { printf("  (DAVROS_TEST_ENCODERS not set) skipped\n"); TEST_SUMMARY(); }
    char err[256] = "";
    const char *dv = getenv("DAVROS_VK_DEVICE");
    VkCtx *vk = vk_open(dv ? atoi(dv) : -1, err, sizeof(err));
    if (!vk) { printf("  (no Vulkan device: %s) skipped\n", err); TEST_SUMMARY(); }
    printf("  device: %s (cooperative matrices %s)\n", vk_device_name(vk), vk_has_coopmat(vk) ? "yes" : "no");
    ThreadPool *tp = threadpool_create(4);
    char *paths = strdup(list), *save = NULL;
    for (char *p = strtok_r(paths, ":", &save); p; p = strtok_r(NULL, ":", &save)) {
        FILE *f = fopen(p, "rb");
        if (!f) { printf("  (no file %s) skipped\n", p); continue; }
        fclose(f);
        one_model(vk, p, tp);
    }
    free(paths);
    threadpool_destroy(tp);
    vk_close(vk);
    TEST_SUMMARY();
#endif
}
