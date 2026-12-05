/*
 * tests/test_enc_device.c — an encoder's layers on a GPU through its
 * backend module's enc_* ops (backend/backend.h) against the CPU pass
 * (transformer/encoder.c), 2026-11-25. DAVROS_TEST_ENC_DEVICE names the
 * device as --device does (default vulkan; vulkan:1, cuda, cuda:0, ...);
 * the module is found as the server finds it (DAVROS_BACKEND_PATH, e.g.
 * $PWD/build). Skipped without the module, a device or models.
 *
 * Models: DAVROS_TEST_ENCODERS, a colon-separated list of encoder GGUFs
 * (bert, nomic-bert, modern-bert with a rank head, a laya decision model);
 * each missing file is skipped. For each, with every weight type the file
 * has, CPU and GPU take the same token rows:
 *   - one sequence and a batch of three of different lengths (each
 *     attends only to itself; ModernBERT's windowed layers see +-64):
 *     pooled embeddings within ENC_TOL (relative L2) of the CPU's, and
 *     each sequence of the batch run alone equal to it bit for bit (a
 *     server pass coalesces requests, row 3-54), its rank scores too;
 *   - a rank head's scores and a decision head's scores within ENC_TOL of
 *     the CPU's (absolute);
 *   - a 600-row sequence (several attention tiles and query blocks);
 *   - an abort poll that says stop at once: the run returns 1 and leaves
 *     the rows as they were;
 *   - a run whose scratch allocation fails (DAVROS_TEST_ENC_OOM, which on
 *     CUDA also leaves the runtime's last error set, as a real out of
 *     memory does) runs on the CPU instead and gives the CPU's embedding
 *     (2026-12-03), and the 9-row run after it, on the device again, too.
 * Tolerances: 2e-4 relative for a file whose projections are all F32
 * (every device keeps them in f32), and for the others, which a device
 * may run on f16 inputs (cooperative matrices, cuBLAS), three times what
 * that rounding alone costs the most sensitive file tested: laya's
 * typed-decisions F16 (28 layers, activations past 1000). On the CPU its
 * F16 file and its F32 file give the same embedding bit for bit, and
 * rounding every projection input to f16 moves the 9-row one by 6.8e-3
 * (600 rows: 1.7e-4), so ENC_TOL_F16 is 2e-2. Measured devices: CUDA on
 * f16 inputs 1.1e-2 from the CPU, Vulkan on f32 1.8e-5 (row 5-125).
 * Scores take 2e-3 and 1e-1, absolute.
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


/* Relative L2 distance of a from b over n values. */
static double rel_l2(const float *a, const float *b, int n) {
    double d = 0, s = 0;
    for (int i = 0; i < n; i++) { d += (double)(a[i] - b[i]) * (a[i] - b[i]); s += (double)b[i] * b[i]; }
    return s > 0 ? sqrt(d / s) : sqrt(d);
}

/* The CUDA runtime maps device memory where ASan's shadow gap is; without
 * this every cudaMalloc fails ("out of memory"), as in test_cu_model.c. */
const char *__asan_default_options(void);
const char *__asan_default_options(void) { return "protect_shadow_gap=0"; }

#define ENC_TOL_F32 2e-4
#define ENC_TOL_F16 2e-2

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

/* Whether every projection of the encoder and its decision head is F32 (a
 * quantized file may hold some as F32: the loader decodes a fused attn_qkv
 * of a K-quant type to F32, and its other projections stay quantized). */
static int all_f32(const EncoderWeights *ew) {
    const int nd = ew->decision ? ew->decision->n_layers : 0;
    for (int l = 0; l < ew->n_layers + nd; l++) {
        const EncLayer *L = l < ew->n_layers ? &ew->layers[l]
                                             : &ew->decision->layers[l - ew->n_layers];
        const EncLinear *ls[7] = { &L->q, &L->k, &L->v, &L->o, &L->up, &L->gate, &L->down };
        for (int i = 0; i < 7; i++)
            if (ls[i]->w && ls[i]->type != WEIGHT_TYPE_F32) return 0;
    }
    return 1;
}

static void one_model(const DvBackendOps *ops, DvDevice *dv, const char *path, ThreadPool *tp) {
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
    DvEnc *ge = ops->enc_create(dv, ew, err, sizeof(err));
    TEST_ASSERT(ge != NULL, "upload the encoder");
    if (!ge) { printf("  %s: %s\n", path, err); ref_free(&ref); loaded_model_free(&M); return; }
    printf("  %s: %d layers, dim %d, device %.1f MB\n", path, ew->n_layers, ew->dim,
           (double)ops->enc_memory(ge) / 1e6);
    const double tol = all_f32(ew) ? ENC_TOL_F32 : ENC_TOL_F16;
    const double score_tol = all_f32(ew) ? 2e-3 : 1e-1;
    const EncDevice dev = { ops, ge };
    const EncRun cpu = { tp, NULL, NULL, NULL, NULL }, gpu = { tp, NULL, NULL, &dev, NULL };
    const int dim = ew->dim, max_n = ew->rope ? 600 : (ew->n_pos < 600 ? ew->n_pos : 600);
    int *ids = (int *)malloc((size_t)max_n * 3 * sizeof(int));
    float *a = (float *)malloc((size_t)dim * 3 * sizeof(float)), *b = (float *)malloc((size_t)dim * 3 * sizeof(float));
    /* Step 1: pooled embeddings, one sequence of 9 rows and one of max_n. */
    const int lens[2] = { 9, max_n };
    const size_t mem0 = ops->enc_memory(ge);   /* the weights, before any scratch */
    size_t mem_big = 0;
    for (int k = 0; k < 2; k++) {
        fill_ids(ids, lens[k], ew->vocab, 7 + k);
        int okc = encoder_embed(cw, ids, lens[k], ENC_POOL_MEAN, a, &cpu) == TN_OK;
        int okg = encoder_embed(ew, ids, lens[k], ENC_POOL_MEAN, b, &gpu) == TN_OK;
        const double d = okc && okg ? rel_l2(b, a, dim) : 1.0;
        snprintf(msg, sizeof(msg), "%d rows: the GPU's embedding is the CPU's (rel L2 %.3g, tol %.0e)", lens[k],
                 d, tol);
        TEST_ASSERT(okc && okg && d < tol, msg);
        if (k == 1) mem_big = ops->enc_memory(ge);
    }
    /* Step 1a (row 5-90): enc_scratch_bytes is what the max_n-row run's scratch took. */
    if (dv_op_has(ops, enc_scratch_bytes)) {
        const size_t want = ops->enc_scratch_bytes(ge, max_n);
        snprintf(msg, sizeof(msg), "enc_scratch_bytes(%d) %zu is the run's scratch %zu", max_n,
                 want, mem_big - mem0);
        TEST_ASSERT(want > 0 && mem_big - mem0 == want, msg);
    }
    /* Step 1b (row 5-90): after the max_n-row run, a 9-row run gives most of that scratch
     * back (it keeps what 9 rows need). */
    if (max_n >= 64) {
        fill_ids(ids, 9, ew->vocab, 11);
        TEST_ASSERT(encoder_embed(ew, ids, 9, ENC_POOL_MEAN, b, &gpu) == TN_OK, "9 rows after it");
        const size_t mem_small = ops->enc_memory(ge);
        snprintf(msg, sizeof(msg), "device memory: weights %.1f MB, after %d rows %.1f MB, after 9 "
                 "rows %.1f MB", (double)mem0 / 1e6, max_n, (double)mem_big / 1e6,
                 (double)mem_small / 1e6);
        TEST_ASSERT(mem_big > mem0 && mem_small - mem0 < (mem_big - mem0) / 8, msg);
    }
    /* Step 2: three sequences in one batch; the middle one alone. */
    const int n3[3] = { 5, 70, 33 };
    int *s3[3] = { ids, ids + 100, ids + 200 };
    for (int q = 0; q < 3; q++) fill_ids(s3[q], n3[q], ew->vocab, 20 + q);
    const EncSeq seqs[3] = { { s3[0], n3[0] }, { s3[1], n3[1] }, { s3[2], n3[2] } };
    /* Each sequence alone pools to the bits it gets in the batch (row 3-54: the server
     * coalesces concurrent requests into one pass, and a reply must equal the request
     * alone). The batch puts the 70-row sequence at row 5 and the 33-row one at row 75,
     * off any 16-row block of the step, and their rows past the 16 and 64 rows at which
     * a kernel picked by the pass's size would change. */
    {
        float *pb = (float *)malloc((size_t)dim * 3 * sizeof(float));
        int same = 0, ok = pb && encoder_embed_seqs(ew, seqs, 3, ENC_POOL_MEAN, pb, &gpu) == TN_OK;
        for (int q = 0; ok && q < 3; q++)
            same += encoder_embed_seqs(ew, &seqs[q], 1, ENC_POOL_MEAN, a, &gpu) == TN_OK &&
                    memcmp(a, pb + (size_t)q * dim, (size_t)dim * sizeof(float)) == 0;
        snprintf(msg, sizeof(msg), "each sequence alone pools to its bits in the batch (%d of 3)",
                 same);
        TEST_ASSERT(ok && same == 3, msg);
        free(pb);
    }
    if (ew->rank && ew->rank->cls_out.w) {
        const int no = ew->rank->n_out;
        float rc[3 * 4], rg[3 * 4], r1[4];
        int ok = no <= 4 && encoder_rank(cw, seqs, 3, rc, &cpu) == TN_OK &&
                 encoder_rank(ew, seqs, 3, rg, &gpu) == TN_OK && encoder_rank(ew, &seqs[1], 1, r1, &gpu) == TN_OK;
        double worst = 0;
        for (int q = 0; ok && q < 3; q++) worst = fmax(worst, fabs(rg[q * no] - rc[q * no]));
        snprintf(msg, sizeof(msg), "rank scores of a 3-sequence batch are the CPU's (max diff %.3g)", worst);
        TEST_ASSERT(ok && worst < score_tol, msg);
        snprintf(msg, sizeof(msg), "a sequence alone scores as in the batch, bit for bit (%.3g)",
                 ok ? fabs(r1[0] - rg[no]) : 1.0);
        TEST_ASSERT(ok && memcmp(r1, rg + no, (size_t)no * sizeof(float)) == 0, msg);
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
        TEST_ASSERT(ok && worst < score_tol, msg);
    }
    /* Step 3: a stop at the first poll leaves the rows untouched. */
    {
        const int n = 40;
        float *x = (float *)malloc((size_t)n * dim * sizeof(float)), *x0 = (float *)malloc((size_t)n * dim * sizeof(float));
        int lo[40], hi[40], pos[40];
        for (int i = 0; i < n * dim; i++) x0[i] = x[i] = (float)((i * 37) % 101) / 101.0f - 0.5f;
        for (int i = 0; i < n; i++) { lo[i] = 0; hi[i] = n; pos[i] = i; }
        DvEncStep st = { n, x, lo, hi, pos, 0, 0, ew->n_layers, stop_now, NULL };
        const int rc = ops->enc_run(ge, &st);
        TEST_ASSERT(rc == 1 && memcmp(x, x0, (size_t)n * dim * sizeof(float)) == 0,
                    "a stopped run returns 1 and leaves the rows as they were");
        DvEncStep bad = st;
        bad.l1 = ew->n_layers + 1;
        TEST_ASSERT(ops->enc_run(ge, &bad) == -1, "a layer range past the model fails");
        free(x); free(x0);
    }
    /* Step 4: a failed allocation runs the request on the CPU, and does not
     * fail the runs after it. */
    fill_ids(ids, 9, ew->vocab, 7);
    {
        /* The fallback runs the file's own weights on the CPU (ew, not the F32 reference
         * cw, which a K-quant file's CPU path differs from by more than tol): the same
         * result as the CPU on ew, up to the thread split's rounding. */
        setenv("DAVROS_TEST_ENC_OOM", "1", 1);
        int okg = encoder_embed(ew, ids, 9, ENC_POOL_MEAN, b, &gpu) == TN_OK;
        unsetenv("DAVROS_TEST_ENC_OOM");
        int okc = encoder_embed(ew, ids, 9, ENC_POOL_MEAN, a, &cpu) == TN_OK;
        const double d = okc && okg ? rel_l2(b, a, dim) : 1.0;
        snprintf(msg, sizeof(msg), "a run whose device scratch cannot be allocated runs on the "
                 "CPU (rel L2 %.3g against the CPU on the same weights)", d);
        TEST_ASSERT(okc && okg && d < ENC_TOL_F32, msg);
    }
    {
        int okc = encoder_embed(cw, ids, 9, ENC_POOL_MEAN, a, &cpu) == TN_OK;
        int okg = encoder_embed(ew, ids, 9, ENC_POOL_MEAN, b, &gpu) == TN_OK;
        const double d = okc && okg ? rel_l2(b, a, dim) : 1.0;
        snprintf(msg, sizeof(msg), "after it, 9 rows give the CPU's embedding again (rel L2 %.3g)", d);
        TEST_ASSERT(okc && okg && d < tol, msg);
    }
    free(ids); free(a); free(b);
    ops->enc_free(ge);
    ref_free(&ref);
    loaded_model_free(&M);
}

int main(void) {
    tn_simd_init();
    tn_q8_0_f32_activations = 1;
    const char *list = getenv("DAVROS_TEST_ENCODERS");
    if (!list || !*list) { printf("  (DAVROS_TEST_ENCODERS not set) skipped\n"); TEST_SUMMARY(); }
    const char *want = getenv("DAVROS_TEST_ENC_DEVICE");
    char name[32] = "vulkan", err[512] = "";
    int index = -1;
    if (want && *want) {
        const char *colon = strchr(want, ':');
        size_t n = colon ? (size_t)(colon - want) : strlen(want);
        snprintf(name, sizeof(name), "%.*s", (int)(n < sizeof(name) ? n : sizeof(name) - 1), want);
        if (colon) index = atoi(colon + 1);
    }
    const DvBackendOps *ops = dv_backend_load(name, err, sizeof(err));
    if (!ops) { printf("  (no %s module: %s) skipped\n", name, err); TEST_SUMMARY(); }
    TEST_ASSERT(dv_op_has(ops, enc_create) && dv_op_has(ops, enc_run) && dv_op_has(ops, enc_free) &&
                dv_op_has(ops, enc_memory), "the module has the encoder ops");
    if (!dv_op_has(ops, enc_create)) TEST_SUMMARY();
    DvDevice *dv = ops->open(index, err, sizeof(err));
    if (!dv) { printf("  (no %s device: %s) skipped\n", name, err); TEST_SUMMARY(); }
    printf("  device: %s\n", ops->device_name(dv));
    ThreadPool *tp = threadpool_create(4);
    char *paths = strdup(list), *save = NULL;
    for (char *p = strtok_r(paths, ":", &save); p; p = strtok_r(NULL, ":", &save)) {
        FILE *f = fopen(p, "rb");
        if (!f) { printf("  (no file %s) skipped\n", p); continue; }
        fclose(f);
        one_model(ops, dv, p, tp);
    }
    free(paths);
    threadpool_destroy(tp);
    (ops->close)(dv);
    TEST_SUMMARY();
}
